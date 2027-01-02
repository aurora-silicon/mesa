/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify Gen9 compressed resource metadata initialization in Gallium aurora:
 *
 * 1. Freshly allocated Gen9 (G15/G16/G17P) compressed resources initialize
 *    their contiguous metadata region [metadata_offset_B .. size_B) to
 *    ail_subtile_uncompressed_mode(layout.format) (0x1f/0x3f/0x7f/0xff),
 *    never leaving 0x00 metadata that Gen9 hardware decodes as #FF00FF on
 *    4-byte formats, while leaving the body zeroed.
 * 2. Recycled BOs from agx_bo_cache carrying stale non-zero body bytes (0xA5)
 *    and stale 0x00 or foreign-format metadata bytes are zeroed in the body
 *    and re-initialized to the new format's uncompressed subtile mode on both
 *    resource creation and discard shadowing, while fresh kernel BOs avoid
 *    redundant CPU body zeroing.
 * 3. Partial scissored FBO draws without clear and after invalidate_resource()
 *    keep valid uncompressed metadata on untouched tiles without batch reject.
 * 4. Gen10 (M5/G18G), AGX2 (M1/M2), and uncompressed resources keep their
 *    existing untouched allocation behavior.
 * 5. A failed BO mmap during creation degrades safely without crashing.
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/layout/layout.h"
#include "aurora/lib/agx_chip.h"
#include "drm-uapi/drm_fourcc.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/cache_ops.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

static bool
bytes_all_eq(const uint8_t *buf, size_t len, uint8_t expected)
{
   for (size_t i = 0; i < len; ++i) {
      if (buf[i] != expected)
         return false;
   }
   return true;
}

static struct pipe_resource *
create_tex(struct pipe_screen *screen, enum pipe_texture_target target,
           enum pipe_format format, unsigned w, unsigned h, unsigned d,
           unsigned array_size, unsigned last_level, unsigned samples,
           unsigned bind, const uint64_t *modifiers, int modifier_count)
{
   struct pipe_resource templ = {
      .target = target,
      .format = format,
      .width0 = w,
      .height0 = h,
      .depth0 = d,
      .array_size = array_size,
      .last_level = last_level,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = bind,
   };
   struct pipe_resource *res =
      modifiers ? screen->resource_create_with_modifiers(
                     screen, &templ, modifiers, modifier_count)
                : screen->resource_create(screen, &templ);
   return res;
}

static void
check_fresh_metadata(struct pipe_screen *screen, const struct agx_device *dev,
                     struct pipe_resource *res, bool expect_gen9_init)
{
   CHECK(res != NULL);
   struct agx_resource *rsrc = agx_resource(res);
   CHECK(rsrc->bo != NULL);

   if (!rsrc->layout.compressed) {
      CHECK(rsrc->layout.metadata_offset_B == 0);
      return;
   }

   CHECK(rsrc->layout.metadata_offset_B > 0);
   CHECK(rsrc->layout.size_B > rsrc->layout.metadata_offset_B);
   CHECK(rsrc->layout.size_B <= rsrc->bo->size);

   const size_t body_size = (size_t)rsrc->layout.metadata_offset_B;
   const size_t meta_size =
      (size_t)(rsrc->layout.size_B - rsrc->layout.metadata_offset_B);
   const uint8_t expected_meta =
      expect_gen9_init ? ail_subtile_uncompressed_mode(rsrc->layout.format) : 0;

   if (!expect_gen9_init) {
      /* Non-Gen9 chips must not eagerly mmap freshly allocated compressed BOs
       * just to initialize metadata. */
      CHECK(rsrc->bo->_map == NULL);
   }

   const uint8_t *map = agx_bo_map(rsrc->bo);
   CHECK(map != NULL);
   CHECK(bytes_all_eq(map, body_size, 0x00));
   CHECK(bytes_all_eq(map + body_size, meta_size, expected_meta));
   if (expect_gen9_init)
      CHECK(expected_meta != 0x00);
}

static void
check_fresh_shapes(struct pipe_screen *screen, const struct agx_device *dev,
                   bool is_gen9)
{
   /* Hold all test resources live until the end of this check. The BO of a
    * freed one goes to the BO cache, and the next shape could get it back,
    * mapped and written, instead of a new one. */
   struct pipe_resource *live[32] = {0};
   unsigned nr_live = 0;

   agx_bo_cache_evict_all((struct agx_device *)dev);

   const enum pipe_format color_fmts[] = {
      PIPE_FORMAT_R8_UNORM,           /* 1B -> 0x1f */
      PIPE_FORMAT_R16_FLOAT,          /* 2B -> 0x3f */
      PIPE_FORMAT_R8G8B8A8_UNORM,     /* 4B -> 0x7f */
      PIPE_FORMAT_B8G8R8A8_UNORM,     /* 4B -> 0x7f */
      PIPE_FORMAT_R16G16B16A16_FLOAT, /* 8B -> 0xff */
      PIPE_FORMAT_R32G32B32A32_FLOAT, /* 16B -> 0xff */
   };

   for (unsigned i = 0; i < ARRAY_SIZE(color_fmts); ++i) {
      struct pipe_resource *res = create_tex(
         screen, PIPE_TEXTURE_2D, color_fmts[i], 64, 64, 1, 1, 0, 1,
         PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
      CHECK(res != NULL);
      if (is_gen9)
         CHECK(agx_resource(res)->layout.compressed);
      check_fresh_metadata(screen, dev, res, is_gen9);
      CHECK(nr_live < ARRAY_SIZE(live));
      live[nr_live++] = res;
   }

   /* Depth formats (Z16_UNORM -> 0x3f, Z32_FLOAT -> 0x7f). */
   const enum pipe_format depth_fmts[] = {
      PIPE_FORMAT_Z16_UNORM,
      PIPE_FORMAT_Z32_FLOAT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(depth_fmts); ++i) {
      struct pipe_resource *res = create_tex(
         screen, PIPE_TEXTURE_2D, depth_fmts[i], 64, 64, 1, 1, 0, 1,
         PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL, NULL, 0);
      CHECK(res != NULL);
      if (is_gen9 && agx_chip_gen9_depth_compression(dev->chip))
         CHECK(agx_resource(res)->layout.compressed);
      check_fresh_metadata(screen, dev, res, is_gen9);
      CHECK(nr_live < ARRAY_SIZE(live));
      live[nr_live++] = res;
   }

   /* Mipmapped 2D (64x64, levels 0..6: levels 0..2 compressed). */
   struct pipe_resource *mip = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 6, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(mip != NULL);
   if (is_gen9)
      CHECK(agx_resource(mip)->layout.compressed);
   check_fresh_metadata(screen, dev, mip, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = mip;

   /* 2D array (64x64x4). */
   struct pipe_resource *arr = create_tex(
      screen, PIPE_TEXTURE_2D_ARRAY, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 4,
      0, 1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(arr != NULL);
   if (is_gen9)
      CHECK(agx_resource(arr)->layout.compressed);
   check_fresh_metadata(screen, dev, arr, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = arr;

   /* 3D volume (64x64x4). */
   struct pipe_resource *vol = create_tex(
      screen, PIPE_TEXTURE_3D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 4, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(vol != NULL);
   if (is_gen9)
      CHECK(agx_resource(vol)->layout.compressed);
   check_fresh_metadata(screen, dev, vol, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = vol;

   /* 4x MSAA 2D (64x64). */
   struct pipe_resource *msaa = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 4,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(msaa != NULL);
   if (is_gen9)
      CHECK(agx_resource(msaa)->layout.compressed);
   check_fresh_metadata(screen, dev, msaa, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = msaa;

   /* Compressed Interchange (DRM_FORMAT_MOD_APPLE_INTERCHANGE). */
   if (agx_gallium_interchange_supported(dev->chip,
                                         PIPE_FORMAT_B8G8R8A8_UNORM)) {
      const uint64_t ix_mod = DRM_FORMAT_MOD_APPLE_INTERCHANGE;
      struct pipe_resource *ix = create_tex(
         screen, PIPE_TEXTURE_2D, PIPE_FORMAT_B8G8R8A8_UNORM, 96, 48, 1, 1, 0,
         1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SCANOUT,
         &ix_mod, 1);
      CHECK(ix != NULL);
      CHECK(agx_resource(ix)->layout.tiling == AIL_TILING_INTERCHANGE);
      CHECK(agx_resource(ix)->layout.compressed);
      check_fresh_metadata(screen, dev, ix, is_gen9);
      CHECK(nr_live < ARRAY_SIZE(live));
      live[nr_live++] = ix;
   }

   /* Uncompressed textures (shader image binding & sub-16px) stay untouched. */
   struct pipe_resource *uncomp = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SHADER_IMAGE,
      NULL, 0);
   CHECK(uncomp != NULL);
   CHECK(!agx_resource(uncomp)->layout.compressed);
   CHECK(agx_resource(uncomp)->bo->_map == NULL);
   const uint8_t *umap = agx_bo_map(agx_resource(uncomp)->bo);
   CHECK(umap != NULL);
   CHECK(bytes_all_eq(umap, agx_resource(uncomp)->bo->size, 0x00));
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = uncomp;

   /* Writeback-mapped compressed texture (PIPE_RESOURCE_FLAG_MAP_COHERENT)
    * exercises the cache-flush path too. */
   struct pipe_resource wb_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      .flags = PIPE_RESOURCE_FLAG_MAP_COHERENT,
   };
   struct pipe_resource *wb = screen->resource_create(screen, &wb_templ);
   CHECK(wb != NULL);
   CHECK(agx_resource(wb)->bo->flags & AGX_BO_WRITEBACK);
   check_fresh_metadata(screen, dev, wb, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = wb;

   for (unsigned i = 0; i < nr_live; ++i)
      pipe_resource_reference(&live[i], NULL);
}

static void
check_recycled_bo_metadata(struct pipe_screen *screen, struct agx_device *dev)
{
   /* Test poisoning a cached BO with both stale non-zero body bytes (0xA5) and
    * stale metadata bytes (0x00 magenta case, 0x1f from R8, 0xaa garbage),
    * then verifying reuse zeroes [0 .. metadata_offset_B) and re-initializes
    * metadata to 0x7f (RGBA8). */
   const uint8_t poisons[] = {0x00, 0x1f, 0xaa, 0xff};

   for (unsigned p = 0; p < ARRAY_SIZE(poisons); ++p) {
      agx_bo_cache_evict_all(dev);

      struct pipe_resource *first = create_tex(
         screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0,
         1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
      CHECK(first != NULL);
      struct agx_resource *r1 = agx_resource(first);
      CHECK(r1->layout.compressed);
      const uint32_t handle1 = r1->bo->handle;
      const uint64_t meta_off = r1->layout.metadata_offset_B;
      const size_t meta_size = (size_t)(r1->layout.size_B - meta_off);

      uint8_t *map1 = agx_bo_map(r1->bo);
      CHECK(map1 != NULL);
      memset(map1, 0xa5, (size_t)meta_off);
      memset(map1 + meta_off, poisons[p], meta_size);
      pipe_resource_reference(&first, NULL);

      /* Immediate reallocation of the same size/flags must hit agx_bo_cache,
       * zero the stale body bytes, and overwrite the poisoned metadata with
       * AIL_COMP_UNCOMPRESSED_4. */
      struct pipe_resource *second = create_tex(
         screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0,
         1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
      CHECK(second != NULL);
      struct agx_resource *r2 = agx_resource(second);
      CHECK(r2->layout.compressed);
      CHECK(r2->bo->handle == handle1);
      const uint8_t *map2 = agx_bo_map(r2->bo);
      CHECK(map2 != NULL);
      CHECK(bytes_all_eq(map2, (size_t)r2->layout.metadata_offset_B, 0x00));
      CHECK(bytes_all_eq(map2 + r2->layout.metadata_offset_B,
                         (size_t)(r2->layout.size_B - r2->layout.metadata_offset_B),
                         AIL_COMP_UNCOMPRESSED_4));
      pipe_resource_reference(&second, NULL);
   }

   /* Writeback-mapped recycled BO must also clear stale body bytes and
    * re-initialize metadata. */
   {
      agx_bo_cache_evict_all(dev);
      struct pipe_resource wb_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         .flags = PIPE_RESOURCE_FLAG_MAP_COHERENT,
      };
      struct pipe_resource *wb1 = screen->resource_create(screen, &wb_templ);
      CHECK(wb1 != NULL);
      struct agx_resource *r1 = agx_resource(wb1);
      CHECK(r1->layout.compressed);
      CHECK(r1->bo->flags & AGX_BO_WRITEBACK);
      const uint32_t handle1 = r1->bo->handle;
      uint8_t *map1 = agx_bo_map(r1->bo);
      CHECK(map1 != NULL);
      memset(map1, 0xa5, (size_t)r1->layout.metadata_offset_B);
      memset(map1 + r1->layout.metadata_offset_B, 0x00,
             (size_t)(r1->layout.size_B - r1->layout.metadata_offset_B));
      pipe_resource_reference(&wb1, NULL);

      struct pipe_resource *wb2 = screen->resource_create(screen, &wb_templ);
      CHECK(wb2 != NULL);
      struct agx_resource *r2 = agx_resource(wb2);
      CHECK(r2->layout.compressed);
      CHECK(r2->bo->handle == handle1);
      const uint8_t *map2 = agx_bo_map(r2->bo);
      CHECK(map2 != NULL);
      CHECK(bytes_all_eq(map2, (size_t)r2->layout.metadata_offset_B, 0x00));
      CHECK(bytes_all_eq(map2 + r2->layout.metadata_offset_B,
                         (size_t)(r2->layout.size_B - r2->layout.metadata_offset_B),
                         AIL_COMP_UNCOMPRESSED_4));
      pipe_resource_reference(&wb2, NULL);
   }

   /* Cross-format BO cache reuse: R8_UNORM (128x128) -> RGBA8 (64x64) with
    * poisoned body bytes. */
   agx_bo_cache_evict_all(dev);
   struct pipe_resource *r8 = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8_UNORM, 128, 128, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(r8 != NULL);
   struct agx_resource *r8_res = agx_resource(r8);
   CHECK(r8_res->layout.compressed);
   const uint32_t r8_handle = r8_res->bo->handle;
   const size_t r8_bo_size = r8_res->bo->size;
   uint8_t *r8_map = agx_bo_map(r8_res->bo);
   CHECK(r8_map != NULL);
   CHECK(bytes_all_eq(r8_map + r8_res->layout.metadata_offset_B,
                      (size_t)(r8_res->layout.size_B -
                               r8_res->layout.metadata_offset_B),
                      AIL_COMP_UNCOMPRESSED_1));
   memset(r8_map, 0xa5, (size_t)r8_res->layout.metadata_offset_B);
   pipe_resource_reference(&r8, NULL);

   struct pipe_resource *rgba8 = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(rgba8 != NULL);
   struct agx_resource *rgba8_res = agx_resource(rgba8);
   CHECK(rgba8_res->layout.compressed);
   if (rgba8_res->bo->size == r8_bo_size)
      CHECK(rgba8_res->bo->handle == r8_handle);
   const uint8_t *rgba8_map = agx_bo_map(rgba8_res->bo);
   CHECK(rgba8_map != NULL);
   CHECK(bytes_all_eq(rgba8_map, (size_t)rgba8_res->layout.metadata_offset_B,
                      0x00));
   CHECK(bytes_all_eq(rgba8_map + rgba8_res->layout.metadata_offset_B,
                      (size_t)(rgba8_res->layout.size_B -
                               rgba8_res->layout.metadata_offset_B),
                      AIL_COMP_UNCOMPRESSED_4));
   const size_t comp_bo_size = rgba8_res->bo->size;
   CHECK((rgba8_res->bo->flags & AGX_BO_ZERO_ON_REUSE) == 0);
   pipe_resource_reference(&rgba8, NULL);

   /* Bidirectional cache reuse between ordinary uncompressed resources
    * (allocated without AGX_BO_ZERO_ON_REUSE) and Gen9 compressed resources:
    * 1) Freed poisoned uncompressed BO -> Gen9 compressed texture reuses the
    *    same BO with zeroed body and 0x7f uncompressed metadata.
    * 2) Freed poisoned Gen9 compressed BO -> uncompressed resource reuses the
    *    same BO without redundant CPU zeroing. */
   {
      agx_bo_cache_evict_all(dev);

      struct pipe_resource *uncomp = pipe_buffer_create(
         screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, comp_bo_size);
      CHECK(uncomp != NULL);
      struct agx_resource *ures = agx_resource(uncomp);
      CHECK(!ures->layout.compressed);
      CHECK(ures->bo->size == comp_bo_size);
      CHECK((ures->bo->flags & AGX_BO_ZERO_ON_REUSE) == 0);
      const uint32_t shared_handle = ures->bo->handle;
      uint8_t *umap = agx_bo_map(ures->bo);
      CHECK(umap != NULL);
      memset(umap, 0xa5, comp_bo_size);
      pipe_resource_reference(&uncomp, NULL);

      struct pipe_resource *comp = create_tex(
         screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0,
         1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
      CHECK(comp != NULL);
      struct agx_resource *cres = agx_resource(comp);
      CHECK(cres->layout.compressed);
      CHECK(cres->bo->handle == shared_handle);
      CHECK((cres->bo->flags & AGX_BO_ZERO_ON_REUSE) == 0);
      uint8_t *cmap = agx_bo_map(cres->bo);
      CHECK(cmap != NULL);
      CHECK(bytes_all_eq(cmap, (size_t)cres->layout.metadata_offset_B, 0x00));
      CHECK(bytes_all_eq(cmap + cres->layout.metadata_offset_B,
                         (size_t)(cres->layout.size_B -
                                  cres->layout.metadata_offset_B),
                         AIL_COMP_UNCOMPRESSED_4));

      memset(cmap, 0x5a, comp_bo_size);
      pipe_resource_reference(&comp, NULL);

      struct pipe_resource *uncomp2 = pipe_buffer_create(
         screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, comp_bo_size);
      CHECK(uncomp2 != NULL);
      struct agx_resource *ures2 = agx_resource(uncomp2);
      CHECK(!ures2->layout.compressed);
      CHECK(ures2->bo->handle == shared_handle);
      CHECK((ures2->bo->flags & AGX_BO_ZERO_ON_REUSE) == 0);
      const uint8_t *umap2 = agx_bo_map(ures2->bo);
      CHECK(umap2 != NULL);
      CHECK(bytes_all_eq(umap2, comp_bo_size, 0x5a));
      pipe_resource_reference(&uncomp2, NULL);
      agx_bo_cache_evict_all(dev);
   }
}

static struct agx_bo *(*real_bo_alloc)(struct agx_device *dev, size_t size,
                                       size_t align, enum agx_bo_flags flags,
                                       struct agx_va *va);

static struct agx_bo *
sentinel_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                  enum agx_bo_flags flags, struct agx_va *va)
{
   CHECK((flags & AGX_BO_ZERO_ON_REUSE) == 0);
   struct agx_bo *bo = real_bo_alloc(dev, size, align, flags, va);
   if (bo) {
      uint8_t *map = agx_bo_map(bo);
      if (map) {
         map[0] = 0x5a;
         if ((bo->flags & AGX_BO_WRITEBACK) && util_has_cache_ops())
            util_flush_range(map, 1);
      }
   }
   return bo;
}

static void
check_fresh_bo_skips_body_zero(struct pipe_screen *screen,
                               struct agx_device *dev)
{
   /* Fresh kernel BOs are already zeroed by the kernel; verify userspace only
    * zeroes recycled cached BOs and does not perform redundant body zeroing on
    * a cache miss. */
   agx_bo_cache_evict_all(dev);

   real_bo_alloc = dev->ops.bo_alloc;
   dev->ops.bo_alloc = sentinel_bo_alloc;
   struct pipe_resource *fresh = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   dev->ops.bo_alloc = real_bo_alloc;
   real_bo_alloc = NULL;

   CHECK(fresh != NULL);
   struct agx_resource *r1 = agx_resource(fresh);
   CHECK(r1->layout.compressed);
   const uint32_t handle1 = r1->bo->handle;
   const uint64_t meta_off = r1->layout.metadata_offset_B;
   const size_t meta_size = (size_t)(r1->layout.size_B - meta_off);

   uint8_t *map1 = agx_bo_map(r1->bo);
   CHECK(map1 != NULL);
   CHECK(map1[0] == 0x5a);
   CHECK(bytes_all_eq(map1 + meta_off, meta_size, AIL_COMP_UNCOMPRESSED_4));

   /* Poison body and metadata, return to cache, and confirm reuse zeroes the
    * entire body while re-initializing metadata. */
   memset(map1, 0xa5, (size_t)meta_off);
   memset(map1 + meta_off, 0x00, meta_size);
   pipe_resource_reference(&fresh, NULL);

   struct pipe_resource *reused = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(reused != NULL);
   struct agx_resource *r2 = agx_resource(reused);
   CHECK(r2->layout.compressed);
   CHECK(r2->bo->handle == handle1);
   const uint8_t *map2 = agx_bo_map(r2->bo);
   CHECK(map2 != NULL);
   CHECK(bytes_all_eq(map2, (size_t)r2->layout.metadata_offset_B, 0x00));
   CHECK(bytes_all_eq(map2 + r2->layout.metadata_offset_B,
                      (size_t)(r2->layout.size_B - r2->layout.metadata_offset_B),
                      AIL_COMP_UNCOMPRESSED_4));
   pipe_resource_reference(&reused, NULL);
   agx_bo_cache_evict_all(dev);
}

static void
check_discard_shadow_recycled_bo(struct pipe_screen *screen,
                                 struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct agx_device *dev = agx_device(screen);

   /* Mipmapped 64x64 RGBA8 has compressed top mips (0..2) and uncompressed
    * tail mips (3..6). Mapping level 3 with PIPE_MAP_DISCARD_WHOLE_RESOURCE
    * while an active batch reads the resource enters agx_shadow(..., false). */
   agx_bo_cache_evict_all(dev);

   struct pipe_resource *tex = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 6, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(tex != NULL);
   struct agx_resource *rsrc = agx_resource(tex);
   if (!rsrc->layout.compressed ||
       ail_is_level_logically_compressed(&rsrc->layout, 3)) {
      pipe_resource_reference(&tex, NULL);
      return;
   }

   /* Attach tex to an active batch before seeding the BO cache so batch pool
    * initialization cannot reuse the seeded BO from the shared cache. */
   agx_resource_set_valid(rsrc, 3);
   struct agx_batch *batch = agx_get_batch(ctx);
   agx_batch_reads(batch, rsrc);

   /* Seed the BO cache with a matching poisoned compressed BO. */
   struct pipe_resource *seed = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 6, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(seed != NULL);
   struct agx_resource *sres = agx_resource(seed);
   const uint32_t seed_handle = sres->bo->handle;
   uint8_t *smap = agx_bo_map(sres->bo);
   CHECK(smap != NULL);
   memset(smap, 0xa5, (size_t)sres->layout.metadata_offset_B);
   memset(smap + sres->layout.metadata_offset_B, 0x00,
          (size_t)(sres->layout.size_B - sres->layout.metadata_offset_B));
   pipe_resource_reference(&seed, NULL);

   struct pipe_box box8 = {.width = 8, .height = 8, .depth = 1};
   struct pipe_transfer *xfer = NULL;
   void *tmap = pipe->texture_map(pipe, tex, 3,
                                  PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE,
                                  &box8, &xfer);
   CHECK(tmap != NULL && xfer != NULL);
   CHECK(rsrc->bo->handle == seed_handle);

   const uint8_t *new_map = agx_bo_map(rsrc->bo);
   CHECK(new_map != NULL);
   CHECK(bytes_all_eq(new_map, (size_t)rsrc->layout.metadata_offset_B, 0x00));
   CHECK(bytes_all_eq(new_map + rsrc->layout.metadata_offset_B,
                      (size_t)(rsrc->layout.size_B -
                               rsrc->layout.metadata_offset_B),
                      AIL_COMP_UNCOMPRESSED_4));
   pipe->texture_unmap(pipe, xfer);

   /* Follow with a copy-shadow (needs_copy=true, which promotes to WRITEBACK
    * without AGX_BO_ZERO_ON_REUSE) and confirm it reuses a freed WRITEBACK
    * Gen9 compressed BO from the shared cache. Then follow with another
    * discard-shadow (needs_copy=false) to confirm it still re-enables
    * AGX_BO_ZERO_ON_REUSE and zeroes a recycled WRITEBACK compressed BO. */
   struct pipe_resource wb_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 6,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      .flags = PIPE_RESOURCE_FLAG_MAP_COHERENT,
   };
   struct pipe_resource *wb_copy_seed = screen->resource_create(screen, &wb_templ);
   CHECK(wb_copy_seed != NULL);
   struct agx_resource *wb_copy_sres = agx_resource(wb_copy_seed);
   CHECK(wb_copy_sres->layout.compressed);
   CHECK(wb_copy_sres->bo->flags & AGX_BO_WRITEBACK);
   CHECK((wb_copy_sres->bo->flags & AGX_BO_ZERO_ON_REUSE) == 0);
   const uint32_t wb_copy_handle = wb_copy_sres->bo->handle;
   pipe_resource_reference(&wb_copy_seed, NULL);

   agx_batch_reads(batch, rsrc);
   tmap = pipe->texture_map(pipe, tex, 3, PIPE_MAP_WRITE, &box8, &xfer);
   CHECK(tmap != NULL && xfer != NULL);
   CHECK(rsrc->bo->flags & AGX_BO_WRITEBACK);
   CHECK((rsrc->bo->flags & AGX_BO_ZERO_ON_REUSE) == 0);
   CHECK(rsrc->bo->handle == wb_copy_handle);
   pipe->texture_unmap(pipe, xfer);

   struct pipe_resource *wb_seed = screen->resource_create(screen, &wb_templ);
   CHECK(wb_seed != NULL);
   struct agx_resource *wb_sres = agx_resource(wb_seed);
   const uint32_t wb_seed_handle = wb_sres->bo->handle;
   uint8_t *wb_smap = agx_bo_map(wb_sres->bo);
   CHECK(wb_smap != NULL);
   memset(wb_smap, 0xa5, (size_t)wb_sres->layout.metadata_offset_B);
   memset(wb_smap + wb_sres->layout.metadata_offset_B, 0x00,
          (size_t)(wb_sres->layout.size_B - wb_sres->layout.metadata_offset_B));
   pipe_resource_reference(&wb_seed, NULL);

   agx_batch_reads(batch, rsrc);
   tmap = pipe->texture_map(pipe, tex, 3,
                            PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE,
                            &box8, &xfer);
   CHECK(tmap != NULL && xfer != NULL);
   CHECK(rsrc->bo->handle == wb_seed_handle);

   new_map = agx_bo_map(rsrc->bo);
   CHECK(new_map != NULL);
   CHECK(bytes_all_eq(new_map, (size_t)rsrc->layout.metadata_offset_B, 0x00));
   CHECK(bytes_all_eq(new_map + rsrc->layout.metadata_offset_B,
                      (size_t)(rsrc->layout.size_B -
                               rsrc->layout.metadata_offset_B),
                      AIL_COMP_UNCOMPRESSED_4));
   pipe->texture_unmap(pipe, xfer);

   agx_sync_all(ctx, "discard shadow test");
   pipe_resource_reference(&tex, NULL);
   agx_bo_cache_evict_all(dev);
}

static void
check_partial_fbo_and_invalidate(struct pipe_screen *screen,
                                 struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct agx_device *dev = agx_device(screen);

   agx_bo_cache_evict_all(dev);

   struct pipe_resource *tex = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(tex != NULL);
   struct agx_resource *rsrc = agx_resource(tex);
   CHECK(rsrc->layout.compressed);
   CHECK(!agx_resource_valid(rsrc, 0));

   const size_t meta_size =
      (size_t)(rsrc->layout.size_B - rsrc->layout.metadata_offset_B);
   const uint8_t *map = agx_bo_map(rsrc->bo);
   CHECK(map != NULL);
   CHECK(bytes_all_eq(map + rsrc->layout.metadata_offset_B, meta_size,
                      AIL_COMP_UNCOMPRESSED_4));

   /* Minimal vertex/fragment pipeline for a scissored 16x16 FBO draw. */
   const float verts[3][8] = {
      {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
      { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
      {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
   };
   struct pipe_resource *vbo = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
   CHECK(vbo != NULL);
   pipe_buffer_write(pipe, vbo, 0, sizeof(verts), verts);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
   pipe->set_vertex_buffers(pipe, 1, &vb);

   struct pipe_vertex_element ve[2] = {
      {.src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
      {.src_offset = 16, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
       .src_stride = 32},
   };
   void *velems = pipe->create_vertex_elements_state(pipe, 2, ve);
   CHECK(velems != NULL);
   pipe->bind_vertex_elements_state(pipe, velems);

   const enum tgsi_semantic sems[] = {TGSI_SEMANTIC_POSITION,
                                      TGSI_SEMANTIC_GENERIC};
   const unsigned idxs[] = {0, 0};
   void *vs = util_make_vertex_passthrough_shader(pipe, 2, sems, idxs, false);
   void *fs = util_make_fragment_cloneinput_shader(
      pipe, 1, TGSI_SEMANTIC_GENERIC, TGSI_INTERPOLATE_PERSPECTIVE);
   CHECK(vs != NULL && fs != NULL);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct pipe_blend_state blend = {0};
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   void *blend_st = pipe->create_blend_state(pipe, &blend);
   CHECK(blend_st != NULL);
   pipe->bind_blend_state(pipe, blend_st);

   struct pipe_depth_stencil_alpha_state zsa = {0};
   void *zsa_st = pipe->create_depth_stencil_alpha_state(pipe, &zsa);
   CHECK(zsa_st != NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, zsa_st);

   struct pipe_rasterizer_state rast = {
      .half_pixel_center = 1,
      .bottom_edge_rule = 1,
      .scissor = 1,
      .depth_clip_near = 1,
      .depth_clip_far = 1,
   };
   void *rast_st = pipe->create_rasterizer_state(pipe, &rast);
   CHECK(rast_st != NULL);
   pipe->bind_rasterizer_state(pipe, rast_st);
   pipe->set_sample_mask(pipe, ~0u);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_scissor_state scissor = {
      .minx = 0,
      .miny = 0,
      .maxx = 16,
      .maxy = 16,
   };
   pipe->set_scissor_states(pipe, 0, 1, &scissor);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = tex, .format = tex->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   /* Case E: partial scissored FBO draw without glClear. */
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);

   struct agx_batch *batch = agx_writer_get(ctx, rsrc->bo->handle);
   CHECK(batch != NULL);
   CHECK(!batch->native_rejected);
   CHECK(batch->clear == 0);
   CHECK((batch->load & PIPE_CLEAR_COLOR0) == 0);
   CHECK((batch->resolve & PIPE_CLEAR_COLOR0) != 0);
   CHECK(agx_resource_valid(rsrc, 0));

   pipe->flush(pipe, NULL, 0);
   CHECK(bytes_all_eq(map + rsrc->layout.metadata_offset_B, meta_size,
                      AIL_COMP_UNCOMPRESSED_4));

   /* Case F: invalidate_resource followed by a partial scissored FBO draw. */
   pipe->invalidate_resource(pipe, tex);
   CHECK(!agx_resource_valid(rsrc, 0));
   CHECK(bytes_all_eq(map + rsrc->layout.metadata_offset_B, meta_size,
                      AIL_COMP_UNCOMPRESSED_4));

   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
   batch = agx_writer_get(ctx, rsrc->bo->handle);
   CHECK(batch != NULL);
   CHECK(!batch->native_rejected);
   CHECK(batch->clear == 0);
   CHECK((batch->load & PIPE_CLEAR_COLOR0) == 0);
   CHECK((batch->resolve & PIPE_CLEAR_COLOR0) != 0);
   pipe->flush(pipe, NULL, 0);
   CHECK(bytes_all_eq(map + rsrc->layout.metadata_offset_B, meta_size,
                      AIL_COMP_UNCOMPRESSED_4));

   /* A writable array shared between contexts may later be sampled as a
    * cube. Native AGX3 has no compressed cube descriptor. */
   if (agx_chip_native_agx3(dev->chip)) {
      struct pipe_context *other = screen->context_create(screen, NULL, 0);
      CHECK(other != NULL);
      struct pipe_resource *array = create_tex(
         screen, PIPE_TEXTURE_2D_ARRAY, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64,
         1, 6, 0, 1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
      CHECK(array != NULL);
      struct agx_resource *r = agx_resource(array);
      CHECK(r->layout.compressed);
      struct agx_bo *bo = r->bo;
      const struct pipe_image_view image = {
         .resource = array,
         .format = array->format,
         .access = PIPE_IMAGE_ACCESS_WRITE,
         .shader_access = PIPE_IMAGE_ACCESS_WRITE,
         .u.tex.last_layer = 5,
      };
      other->set_shader_images(other, MESA_SHADER_COMPUTE, 0, 1, 0, &image);
      other->set_shader_images(other, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
      CHECK(agx_resource_decompresses_in_place(r));

      struct pipe_sampler_view templ = {
         .target = PIPE_TEXTURE_CUBE,
         .format = array->format,
         .u.tex.last_layer = 5,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
      };
      struct pipe_sampler_view *view =
         pipe->create_sampler_view(pipe, array, &templ);
      CHECK(view != NULL);
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);
      struct pipe_sampler_state sampler = {0};
      void *state = pipe->create_sampler_state(pipe, &sampler);
      CHECK(state != NULL);
      pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 1, &state);
      void *cube_fs = util_make_fragment_tex_shader(
         pipe, TGSI_TEXTURE_CUBE, TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT,
         false, true);
      CHECK(cube_fs != NULL);
      pipe->bind_fs_state(pipe, cube_fs);
      pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
      batch = agx_writer_get(ctx, rsrc->bo->handle);
      CHECK(batch != NULL);
      CHECK(!batch->native_rejected);
      CHECK(r->bo == bo);
      pipe->flush(pipe, NULL, 0);
      pipe->bind_fs_state(pipe, NULL);
      pipe->delete_fs_state(pipe, cube_fs);
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
      pipe_sampler_view_reference(&view, NULL);
      void *empty = NULL;
      pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 1, &empty);
      pipe->delete_sampler_state(pipe, state);
      pipe_resource_reference(&array, NULL);
      other->destroy(other);
   }

   struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->bind_blend_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->set_vertex_buffers(pipe, 0, NULL);
   pipe->delete_rasterizer_state(pipe, rast_st);
   pipe->delete_depth_stencil_alpha_state(pipe, zsa_st);
   pipe->delete_blend_state(pipe, blend_st);
   pipe->delete_fs_state(pipe, fs);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_vertex_elements_state(pipe, velems);
   pipe_resource_reference(&vbo, NULL);
   pipe_resource_reference(&tex, NULL);
}

static void
fail_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *addr, size_t len)
{
   (void)dev;
   (void)addr;
   (void)len;
   bo->_map = NULL;
}

static void
check_null_mmap_safety(struct pipe_screen *screen, struct agx_device *dev)
{
   agx_bo_cache_evict_all(dev);

   void (*saved_mmap)(struct agx_device *, struct agx_bo *, void *, size_t) =
      dev->ops.bo_mmap;
   dev->ops.bo_mmap = fail_bo_mmap;

   struct pipe_resource *res = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   dev->ops.bo_mmap = saved_mmap;

   CHECK(res != NULL);
   CHECK(agx_resource(res)->layout.compressed);
   pipe_resource_reference(&res, NULL);
   agx_bo_cache_evict_all(dev);
}

static void
check_upload_compression_gate(struct pipe_screen *screen,
                              struct agx_device *dev,
                              struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   const bool classic =
      agx_chip_submission_model(dev->chip) == AGX_SUBMISSION_MODEL_CLASSIC;
   const unsigned below_w = classic ? 1024 : 512;
   const unsigned below_h = classic ? 1023 : 255;
   const unsigned at_w = classic ? 1024 : 512;
   const unsigned at_h = classic ? 1024 : 256;

   /* 1. Small SAMPLER_VIEW-only glyph/icon caches (130x130 R8, 256x256 RGBA8,
    *    and 1 row below the PBE crossover) must stay uncompressed GPU_TILED
    *    so texture_subdata() takes direct CPU twiddling with zero staging BOs
    *    and zero 3D blit batches. */
   const struct {
      enum pipe_format fmt;
      unsigned w, h;
      unsigned bind;
      enum pipe_resource_usage usage;
      bool expect_compressed;
   } cases[] = {
      /* Glyph-cache pattern: 130x130 R8 upload-only -> plain GPU_TILED. */
      {PIPE_FORMAT_R8_UNORM, 130, 130, PIPE_BIND_SAMPLER_VIEW,
       PIPE_USAGE_DEFAULT, false},
      /* Small RGBA8 upload-only atlas -> plain GPU_TILED. */
      {PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256, PIPE_BIND_SAMPLER_VIEW,
       PIPE_USAGE_DEFAULT, false},
      /* 1 row below cutoff -> plain GPU_TILED. */
      {PIPE_FORMAT_R8G8B8A8_UNORM, below_w, below_h, PIPE_BIND_SAMPLER_VIEW,
       PIPE_USAGE_DEFAULT, false},
      /* DYNAMIC and STREAM upload caches stay plain even with RENDER_TARGET
       * or above the size cutoff. */
      {PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256, PIPE_BIND_SAMPLER_VIEW,
       PIPE_USAGE_DYNAMIC, false},
      {PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256,
       PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, PIPE_USAGE_DYNAMIC,
       false},
      {PIPE_FORMAT_R8G8B8A8_UNORM, at_w, at_h,
       PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, PIPE_USAGE_STREAM,
       false},
      /* Contrasting non-regressing cases:
       *  - Static SAMPLER_VIEW-only at/above cutoff -> stays compressed.
       *  - Small DEFAULT RENDER_TARGET FBOs -> stay compressed. */
      {PIPE_FORMAT_R8G8B8A8_UNORM, at_w, at_h, PIPE_BIND_SAMPLER_VIEW,
       PIPE_USAGE_DEFAULT, true},
      {PIPE_FORMAT_R8G8B8A8_UNORM, at_w, at_h, PIPE_BIND_SAMPLER_VIEW,
       PIPE_USAGE_IMMUTABLE, true},
      {PIPE_FORMAT_R8_UNORM, 130, 130,
       PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, PIPE_USAGE_DEFAULT,
       true},
      {PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256,
       PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, PIPE_USAGE_DEFAULT,
       true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = cases[i].fmt,
         .width0 = cases[i].w,
         .height0 = cases[i].h,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = cases[i].usage,
         .bind = cases[i].bind,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      const uint64_t want_mod = cases[i].expect_compressed
                                   ? DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED
                                   : DRM_FORMAT_MOD_APPLE_GPU_TILED;
      if (rsrc->layout.compressed != cases[i].expect_compressed ||
          rsrc->modifier != want_mod) {
         fprintf(stderr,
                 "upload compression gate case %u (%s %ux%u bind=%#x usage=%u "
                 "chip=%s): compressed=%d mod=%#llx (want %d %#llx)\n",
                 i, util_format_name(cases[i].fmt), cases[i].w, cases[i].h,
                 cases[i].bind, cases[i].usage, agx_chip_name(dev->chip),
                 rsrc->layout.compressed, (unsigned long long)rsrc->modifier,
                 cases[i].expect_compressed, (unsigned long long)want_mod);
         exit(1);
      }

      /* Stress repeated sub-rect uploads on uncompressed glyph/dynamic cases
       * and verify direct CPU twiddle creates zero GPU blit batches. */
      if (!cases[i].expect_compressed) {
         pipe->flush(pipe, NULL, 0);
         const unsigned cpp = util_format_get_blocksize(cases[i].fmt);
         uint8_t tile[16 * 16 * 4];
         memset(tile, 0x5a, sizeof(tile));
         for (unsigned k = 0; k < 64; ++k) {
            struct pipe_box box = {
               .x = (int)((k % 8) * 16),
               .y = (int)((k / 8) * 16),
               .z = 0,
               .width = 16,
               .height = 16,
               .depth = 1,
            };
            pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile,
                                  16 * cpp, 0);
            CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
            CHECK(ctx->batch == NULL);
         }
         CHECK(agx_resource_valid(rsrc, 0));
      } else if (i == 6) {
         /* Verify large static SAMPLER_VIEW-only compressed texture still
          * uploads cleanly via staging blit without batch rejection. */
         pipe->flush(pipe, NULL, 0);
         uint8_t tile[16 * 16 * 4];
         memset(tile, 0x3c, sizeof(tile));
         struct pipe_box box = {.x = 0, .y = 0, .width = 16, .height = 16, .depth = 1};
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile,
                               16 * 4, 0);
         CHECK(agx_writer_get(ctx, rsrc->bo->handle) != NULL);
         pipe->flush(pipe, NULL, 0);
      }
      pipe_resource_reference(&res, NULL);
   }

   /* Behavior-based small-upload decompression tests (real GL st/mesa shape:
    * PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW, PIPE_USAGE_DEFAULT):
    *
    * 1. Real GL 130x130 R8 glyph cache (16.5 KiB) + 64 partial texture_subdata:
    *    - starts compressed (since RENDER_TARGET is set by st/mesa),
    *    - upload #1 (k=0) marks level 0 valid (subdata_uploads stays 0),
    *    - repeat uploads k=1..23 increment subdata_uploads 1..23 and stay
    *      compressed (staging blits, rendered_to stays false),
    *    - repeat upload k=24 hits threshold (24), transitions permanently to
    *      uncompressed GPU_TILED and takes direct CPU twiddle,
    *    - remaining uploads k=25..63 take direct CPU twiddle (0 staging blits).
    */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 130,
         .height0 = 130,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);
      CHECK(!rsrc->rendered_to);

      pipe->flush(pipe, NULL, 0);
      uint8_t tile[16 * 16];
      memset(tile, 0x7e, sizeof(tile));
      struct agx_bo *decompressed_bo = NULL;
      for (unsigned k = 0; k < 64; ++k) {
         struct pipe_box box = {
            .x = (int)((k % 8) * 16),
            .y = (int)((k / 8) * 16),
            .z = 0,
            .width = 16,
            .height = 16,
            .depth = 1,
         };
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile, 16, 0);
         if (k < 24) {
            /* Uploads k=0..23: still compressed (staging blits). */
            CHECK(rsrc->layout.compressed);
            CHECK(!rsrc->rendered_to);
            CHECK(rsrc->subdata_uploads == k);
            CHECK(agx_writer_get(ctx, rsrc->bo->handle) != NULL);
            pipe->flush(pipe, NULL, 0);
         } else {
            /* Uploads k=24..63: uncompressed GPU_TILED, 0 staging blits! */
            CHECK(!rsrc->layout.compressed);
            CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED);
            CHECK(!rsrc->rendered_to);
            CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
            CHECK(ctx->batch == NULL);
            if (k == 24)
               decompressed_bo = rsrc->bo;
            else
               CHECK(rsrc->bo == decompressed_bo);
         }
      }
      CHECK(agx_resource_valid(rsrc, 0));

      /* Contrasting #2: Upload/render oscillation — render to the now-
       * uncompressed glyph texture, then do 10 more sub-rect uploads. Must
       * stay uncompressed cleanly with zero BO swap / thrash and 0 blits. */
      struct pipe_framebuffer_state fb = {
         .width = 130,
         .height = 130,
         .layers = 1,
         .samples = 1,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = res, .format = PIPE_FORMAT_R8_UNORM},
      };
      pipe->set_framebuffer_state(pipe, &fb);
      CHECK(rsrc->rendered_to);
      const union pipe_color_union clear_col = {.f = {0.5f, 0.0f, 0.0f, 1.0f}};
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &clear_col, 0.0, 0);
      pipe->flush(pipe, NULL, 0);
      struct pipe_framebuffer_state empty_fb = {0};
      pipe->set_framebuffer_state(pipe, &empty_fb);
      CHECK(!rsrc->layout.compressed);
      CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED);
      CHECK(rsrc->bo == decompressed_bo);

      for (unsigned k = 0; k < 10; ++k) {
         struct pipe_box box = {
            .x = (int)((k % 8) * 16),
            .y = 0,
            .z = 0,
            .width = 16,
            .height = 16,
            .depth = 1,
         };
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile, 16, 0);
         CHECK(!rsrc->layout.compressed);
         CHECK(rsrc->bo == decompressed_bo);
         CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
         CHECK(ctx->batch == NULL);
      }
      pipe_resource_reference(&res, NULL);
   }

   /* 1b. 512x512 R8 glyph atlas (256 KiB <= 256 KiB) also transitions after 24
    *     repeat uploads on both classic and dual-submission Gen9 chips. */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 512,
         .height0 = 512,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      pipe->flush(pipe, NULL, 0);
      uint8_t tile[16 * 16];
      memset(tile, 0x5c, sizeof(tile));
      for (unsigned k = 0; k < 32; ++k) {
         struct pipe_box box = {
            .x = (int)((k % 16) * 16),
            .y = (int)((k / 16) * 16),
            .z = 0,
            .width = 16,
            .height = 16,
            .depth = 1,
         };
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile, 16, 0);
         if (k < 24) {
            CHECK(rsrc->layout.compressed);
            pipe->flush(pipe, NULL, 0);
         } else {
            CHECK(!rsrc->layout.compressed);
            CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
            CHECK(ctx->batch == NULL);
         }
      }
      pipe_resource_reference(&res, NULL);
   }

   /* 2. Same real GL 130x130 R8 glyph cache via texture_map(PIPE_MAP_WRITE)
    *    (format-converting glTexSubImage2D slow path). */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 130,
         .height0 = 130,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);

      pipe->flush(pipe, NULL, 0);
      for (unsigned k = 0; k < 32; ++k) {
         struct pipe_box box = {
            .x = (int)((k % 8) * 16),
            .y = (int)((k / 8) * 16),
            .z = 0,
            .width = 16,
            .height = 16,
            .depth = 1,
         };
         struct pipe_transfer *xfer = NULL;
         uint8_t *ptr = pipe->texture_map(
            pipe, res, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &box, &xfer);
         CHECK(ptr != NULL && xfer != NULL);
         memset(ptr, 0x33, (size_t)xfer->stride * 16);
         pipe->texture_unmap(pipe, xfer);
         if (k < 24) {
            CHECK(rsrc->layout.compressed);
            CHECK(!rsrc->rendered_to);
            CHECK(agx_writer_get(ctx, rsrc->bo->handle) != NULL);
            pipe->flush(pipe, NULL, 0);
         } else {
            CHECK(!rsrc->layout.compressed);
            CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED);
            CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
            CHECK(ctx->batch == NULL);
         }
      }
      pipe_resource_reference(&res, NULL);
   }

   /* 3. Contrasting #1: 256x256 RGBA8 FBO (rendered_to == true) taking 64
    *    uploads MUST stay GPU_TILED_COMPRESSED throughout! */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 256,
         .height0 = 256,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);

      struct pipe_framebuffer_state fb = {
         .width = 256,
         .height = 256,
         .layers = 1,
         .samples = 1,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = res, .format = PIPE_FORMAT_R8G8B8A8_UNORM},
      };
      pipe->set_framebuffer_state(pipe, &fb);
      CHECK(rsrc->rendered_to);
      struct pipe_framebuffer_state empty_fb = {0};
      pipe->set_framebuffer_state(pipe, &empty_fb);

      uint8_t tile[16 * 16 * 4];
      memset(tile, 0xaa, sizeof(tile));
      for (unsigned k = 0; k < 64; ++k) {
         struct pipe_box box = {
            .x = (int)((k % 8) * 16),
            .y = (int)((k / 8) * 16),
            .z = 0,
            .width = 16,
            .height = 16,
            .depth = 1,
         };
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile, 16 * 4,
                               0);
         CHECK(rsrc->layout.compressed);
         CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);
      }
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&res, NULL);
   }

   /* 4. Contrasting #3: Textures exceeding the 256 KiB byte cap (512x256 RGBA8
    *    = 512 KiB, 512x512 RGBA8 = 1 MiB, 1000x1000 RGBA8 = 4 MB, 1000x1000
    *    RGBA16F = 8 MB, and at_w x at_h) MUST stay GPU_TILED_COMPRESSED even
    *    after 32 repeat uploads! */
   {
      const struct {
         enum pipe_format fmt;
         unsigned w, h;
      } big_cases[] = {
         {PIPE_FORMAT_R8G8B8A8_UNORM, 512, 512},
         {PIPE_FORMAT_R8G8B8A8_UNORM, 1000, 1000},
         {PIPE_FORMAT_R16G16B16A16_FLOAT, 1000, 1000},
         {PIPE_FORMAT_R8G8B8A8_UNORM, at_w, at_h},
      };
      uint8_t tile[16 * 16 * 8];
      memset(tile, 0x22, sizeof(tile));
      for (unsigned bc = 0; bc < ARRAY_SIZE(big_cases); ++bc) {
         struct pipe_resource templ = {
            .target = PIPE_TEXTURE_2D,
            .format = big_cases[bc].fmt,
            .width0 = big_cases[bc].w,
            .height0 = big_cases[bc].h,
            .depth0 = 1,
            .array_size = 1,
            .nr_samples = 1,
            .nr_storage_samples = 1,
            .usage = PIPE_USAGE_DEFAULT,
            .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         };
         struct pipe_resource *res = screen->resource_create(screen, &templ);
         CHECK(res != NULL);
         struct agx_resource *rsrc = agx_resource(res);
         CHECK(rsrc->layout.compressed);
         struct agx_bo *orig_bo = rsrc->bo;
         const unsigned cpp = util_format_get_blocksize(big_cases[bc].fmt);
         for (unsigned k = 0; k < 32; ++k) {
            struct pipe_box box = {
               .x = (int)((k % 8) * 16),
               .y = (int)((k / 8) * 16),
               .z = 0,
               .width = 16,
               .height = 16,
               .depth = 1,
            };
            pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile,
                                  16 * cpp, 0);
            CHECK(rsrc->layout.compressed);
            CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);
            CHECK(rsrc->bo == orig_bo);
         }
         pipe->flush(pipe, NULL, 0);
         pipe_resource_reference(&res, NULL);
      }
   }

   /* 4b. Contrasting #4: 2-strip and 4-strip static 256x256 RGBA8 texture loads
    *     must stay GPU_TILED_COMPRESSED (subdata_uploads < 24) with zero BO
    *     swaps! */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 256,
         .height0 = 256,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      uint8_t *strip_buf = calloc(256 * 128, 4);
      CHECK(strip_buf != NULL);
      const unsigned strip_counts[] = {2, 4};
      for (unsigned sc = 0; sc < ARRAY_SIZE(strip_counts); ++sc) {
         struct pipe_resource *res = screen->resource_create(screen, &templ);
         CHECK(res != NULL);
         struct agx_resource *rsrc = agx_resource(res);
         struct agx_bo *orig_bo = rsrc->bo;
         const unsigned n = strip_counts[sc];
         const unsigned sh = 256 / n;
         for (unsigned s = 0; s < n; ++s) {
            struct pipe_box box = {
               .x = 0,
               .y = (int)(s * sh),
               .z = 0,
               .width = 256,
               .height = (int)sh,
               .depth = 1,
            };
            pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, strip_buf,
                                  256 * 4, 0);
         }
         CHECK(rsrc->layout.compressed);
         CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);
         CHECK(rsrc->bo == orig_bo);
         CHECK(rsrc->subdata_uploads == n - 1);
         pipe->flush(pipe, NULL, 0);
         pipe_resource_reference(&res, NULL);
      }
      free(strip_buf);
   }

   /* 4c. Contrasting #5: PIPE_MAP_UNSYNCHRONIZED writes must neither increment
    *     subdata_uploads nor trigger decompression via texture_subdata or
    *     texture_map. */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 130,
         .height0 = 130,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      struct agx_bo *orig_bo = rsrc->bo;
      uint8_t tile[16 * 16];
      memset(tile, 0x11, sizeof(tile));
      struct pipe_box box = {.x = 0, .y = 0, .width = 16, .height = 16, .depth = 1};
      /* Initial synchronized upload marks level 0 valid. */
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile, 16, 0);
      pipe->flush(pipe, NULL, 0);
      CHECK(agx_resource_valid(rsrc, 0) && rsrc->subdata_uploads == 0);

      for (unsigned k = 0; k < 32; ++k) {
         pipe->texture_subdata(pipe, res, 0,
                               PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED, &box,
                               tile, 16, 0);
         struct pipe_transfer *xfer = NULL;
         uint8_t *ptr = pipe->texture_map(
            pipe, res, 0,
            PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED | PIPE_MAP_DISCARD_RANGE,
            &box, &xfer);
         CHECK(ptr != NULL && xfer != NULL);
         memset(ptr, 0x22, (size_t)xfer->stride * 16);
         pipe->texture_unmap(pipe, xfer);
      }
      CHECK(rsrc->layout.compressed);
      CHECK(rsrc->bo == orig_bo);
      CHECK(rsrc->subdata_uploads == 0);
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&res, NULL);
   }

   /* 4d. Contrasting #6 (Cross-context BO swap regression): when Context A
    *     records an unsubmitted upload and Context B performs 32+ uploads on
    *     the same small texture, Context B MUST NOT swap rsrc->bo so Context
    *     A's pending writer entry stays valid and A's draw cannot miss its
    *     upload. Even after Context B is destroyed, the texture created while
    *     two contexts existed must stay tainted (never swap), while a newly
    *     created single-context texture works normally again. */
   {
      struct pipe_context *pipe_b = screen->context_create(screen, NULL, 0);
      CHECK(pipe_b != NULL);
      CHECK(p_atomic_read(&screen->num_contexts) == 2);

      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 130,
         .height0 = 130,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;

      uint8_t tile[16 * 16];
      memset(tile, 0x99, sizeof(tile));
      struct pipe_box box_a = {.x = 0, .y = 0, .width = 16, .height = 16, .depth = 1};
      struct pipe_box box_b = {.x = 16, .y = 0, .width = 16, .height = 16, .depth = 1};

      /* Context A records an upload and leaves it UNSUBMITTED. */
      pipe->flush(pipe, NULL, 0);
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box_a, tile, 16, 0);
      CHECK(agx_resource_valid(rsrc, 0));
      CHECK(agx_writer_get(ctx, orig_bo->handle) != NULL);

      /* Binding a writable image in B must not orphan A's pending blit. */
      const struct pipe_image_view image = {
         .resource = res,
         .format = templ.format,
         .access = PIPE_IMAGE_ACCESS_WRITE,
         .shader_access = PIPE_IMAGE_ACCESS_WRITE,
      };
      pipe_b->set_shader_images(pipe_b, MESA_SHADER_COMPUTE, 0, 1, 0, &image);
      CHECK(rsrc->bo == orig_bo);
      CHECK(agx_writer_get(ctx, rsrc->bo->handle) != NULL);
      pipe_b->set_shader_images(pipe_b, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);

      /* Context B performs 32 uploads -> must NOT swap rsrc->bo! */
      for (unsigned k = 0; k < 32; ++k) {
         pipe_b->texture_subdata(pipe_b, res, 0, PIPE_MAP_WRITE, &box_b, tile,
                                 16, 0);
         CHECK(rsrc->layout.compressed);
         CHECK(rsrc->bo == orig_bo);
         CHECK(agx_writer_get(ctx, orig_bo->handle) != NULL);
      }
      pipe_b->flush(pipe_b, NULL, 0);
      pipe->flush(pipe, NULL, 0);

      /* Destroy Context B -> num_contexts returns to 1, but context_seq has
       * advanced since res was created, so res stays compressed and never
       * swaps even after 32 more uploads on Context A. */
      pipe_b->destroy(pipe_b);
      CHECK(p_atomic_read(&screen->num_contexts) == 1);
      for (unsigned k = 0; k < 32; ++k) {
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box_a, tile, 16,
                               0);
         CHECK(rsrc->layout.compressed);
         CHECK(rsrc->bo == orig_bo);
      }
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&res, NULL);

      /* A fresh texture allocated after returning to single-context mode gets
       * the current context_seq and transitions cleanly at upload #25. */
      struct pipe_resource *fresh = screen->resource_create(screen, &templ);
      CHECK(fresh != NULL);
      struct agx_resource *frsrc = agx_resource(fresh);
      CHECK(frsrc->layout.compressed);
      for (unsigned k = 0; k < 26; ++k) {
         pipe->texture_subdata(pipe, fresh, 0, PIPE_MAP_WRITE, &box_a, tile, 16,
                               0);
         if (k < 24) {
            CHECK(frsrc->layout.compressed);
            pipe->flush(pipe, NULL, 0);
         } else {
            CHECK(!frsrc->layout.compressed);
         }
      }
      pipe_resource_reference(&fresh, NULL);
   }

   /* 5. Mipmapped 256x256 RGBA8 texture (256 KiB <= 256 KiB): uploading each
    *    mip level 0..last_level once must NOT count as a repeat upload
    *    (subdata_uploads stays 0 and texture stays GPU_TILED_COMPRESSED);
    *    subsequent repeated sub-rect uploads to level 0 must stay compressed
    *    until the 24th repeat write, then convert once to uncompressed
    *    GPU_TILED and stay uncompressed with 0 staging blits. */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 256,
         .height0 = 256,
         .depth0 = 1,
         .array_size = 1,
         .last_level = 8,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);
      CHECK(rsrc->subdata_uploads == 0);

      uint8_t *mip_buf = calloc(256 * 256, 4);
      CHECK(mip_buf != NULL);
      memset(mip_buf, 0x44, 256 * 256 * 4);

      pipe->flush(pipe, NULL, 0);
      for (unsigned lvl = 0; lvl <= templ.last_level; ++lvl) {
         unsigned w = u_minify(templ.width0, lvl);
         unsigned h = u_minify(templ.height0, lvl);
         struct pipe_box box = {
            .x = 0,
            .y = 0,
            .z = 0,
            .width = (int)w,
            .height = (int)h,
            .depth = 1,
         };
         pipe->texture_subdata(pipe, res, lvl, PIPE_MAP_WRITE, &box, mip_buf,
                               w * 4, 0);
         CHECK(rsrc->subdata_uploads == 0);
         CHECK(rsrc->layout.compressed);
         CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);
      }
      pipe->flush(pipe, NULL, 0);
      free(mip_buf);

      uint8_t tile[16 * 16 * 4];
      memset(tile, 0x66, sizeof(tile));
      struct agx_bo *decompressed_bo = NULL;
      for (unsigned k = 0; k < 32; ++k) {
         struct pipe_box box = {
            .x = (int)((k % 8) * 16),
            .y = (int)((k / 8) * 16),
            .z = 0,
            .width = 16,
            .height = 16,
            .depth = 1,
         };
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, tile, 16 * 4,
                               0);
         if (k < 23) {
            CHECK(rsrc->layout.compressed);
            CHECK(rsrc->subdata_uploads == k + 1);
            pipe->flush(pipe, NULL, 0);
         } else {
            CHECK(!rsrc->layout.compressed);
            CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED);
            CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
            CHECK(ctx->batch == NULL);
            if (k == 23)
               decompressed_bo = rsrc->bo;
            else
               CHECK(rsrc->bo == decompressed_bo);
         }
      }
      pipe_resource_reference(&res, NULL);
   }

   /* 9. Converted texture + second context created afterwards + unsignalled
    *    server wait (glWaitSync) with an unrelated submission in between:
    *    uploads via BOTH texture_subdata and texture_map must keep using the
    *    GPU staging blit (leaving the BO's CPU memory untouched until the
    *    fence signals), and resume direct CPU twiddle once the fence signals.
    */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 256,
         .height0 = 256,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      CHECK(!rsrc->upload_uncompressed);

      /* Full upload + 24 partial uploads on sole context A -> converts T. */
      uint8_t *full = malloc(256u * 256u * 4u);
      CHECK(full != NULL);
      memset(full, 0x11, 256u * 256u * 4u);
      struct pipe_box full_box = {.width = 256, .height = 256, .depth = 1};
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &full_box, full,
                            256 * 4, 0);
      pipe->flush(pipe, NULL, 0);
      free(full);

      uint8_t tile[16 * 16 * 4];
      memset(tile, 0x22, sizeof(tile));
      struct pipe_box patch_box = {.width = 16, .height = 16, .depth = 1};
      for (unsigned k = 0; k < 24; ++k) {
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &patch_box, tile,
                               16 * 4, 0);
         if (k < 23)
            pipe->flush(pipe, NULL, 0);
      }
      CHECK(!rsrc->layout.compressed);
      CHECK(rsrc->upload_uncompressed);
      pipe->flush(pipe, NULL, 0);

      /* Seed the converted BO with sentinel 0x11 so any premature CPU write
       * while the server wait is unsignalled is detected immediately. */
      uint8_t *bo_mem = agx_bo_map(rsrc->bo);
      CHECK(bo_mem != NULL);
      memset(bo_mem, 0x11, rsrc->bo->size);

      /* (0) Single-context with pending swapchain acquire fence: no foreign
       *     context has existed since T was created, so direct CPU twiddle
       *     must stay active (0 staging blits) and ctx->in_sync_fd stays open. */
      {
         int single_acq[2];
         CHECK(pipe2(single_acq, 0) == 0);
         CHECK(ctx->in_sync_fd == -1);
         ctx->in_sync_fd = single_acq[0];

         memset(tile, 0x55, sizeof(tile));
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &patch_box, tile,
                               16 * 4, 0);
         CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
         CHECK(ctx->in_sync_fd == single_acq[0]);
         bool saw_55 = false;
         for (size_t b = 0; b < rsrc->bo->size; ++b) {
            if (bo_mem[b] == 0x55) {
               saw_55 = true;
               break;
            }
         }
         CHECK(saw_55);
         ctx->in_sync_fd = -1;
         close(single_acq[0]);
         close(single_acq[1]);
         memset(bo_mem, 0x11, rsrc->bo->size);
      }

      /* Create context B AFTER T was converted. */
      struct pipe_context *pipe_b = screen->context_create(screen, NULL, 0);
      CHECK(pipe_b != NULL);

      /* Simulate glWaitSync(fenceB) on context A via an unsignalled pipe fd. */
      int acquire[2];
      CHECK(pipe2(acquire, 0) == 0);
      CHECK(ctx->in_sync_fd == -1);
      ctx->in_sync_fd = acquire[0];

      /* Submit an unrelated GPU batch on context A between glWaitSync and the
       * texture upload; ctx->in_sync_fd must remain open and pending. */
      struct pipe_resource aux_templ = templ;
      aux_templ.width0 = 64;
      aux_templ.height0 = 64;
      struct pipe_resource *aux = screen->resource_create(screen, &aux_templ);
      CHECK(aux != NULL);
      struct pipe_framebuffer_state aux_fb = {
         .width = 64,
         .height = 64,
         .layers = 1,
         .samples = 1,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = aux, .format = PIPE_FORMAT_R8G8B8A8_UNORM},
      };
      const union pipe_color_union aux_clear = {.f = {0.2f, 0.3f, 0.4f, 1.0f}};
      pipe->set_framebuffer_state(pipe, &aux_fb);
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &aux_clear, 0.0, 0);
      pipe->flush(pipe, NULL, 0);
      struct pipe_framebuffer_state zero_fb = {0};
      pipe->set_framebuffer_state(pipe, &zero_fb);
      pipe_resource_reference(&aux, NULL);
      CHECK(ctx->in_sync_fd == acquire[0]);

      /* (a) texture_subdata while server wait is unsignalled: must take GPU
       *     staging blit and leave T's BO untouched on CPU. */
      memset(tile, 0xaa, sizeof(tile));
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &patch_box, tile,
                            16 * 4, 0);
      CHECK(agx_writer_get(ctx, rsrc->bo->handle) != NULL);
      for (size_t b = 0; b < 64; ++b)
         CHECK(bo_mem[b] == 0x11);
      pipe->flush(pipe, NULL, 0);
      CHECK(ctx->in_sync_fd == acquire[0]);

      /* (b) texture_map while server wait is unsignalled: must also take GPU
       *     staging blit and leave T's BO untouched on CPU. */
      struct pipe_transfer *xfer = NULL;
      uint8_t *mapped = pipe->texture_map(
         pipe, res, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &patch_box,
         &xfer);
      CHECK(mapped != NULL && xfer != NULL);
      memset(mapped, 0xbb, 16 * 4);
      pipe->texture_unmap(pipe, xfer);
      CHECK(agx_writer_get(ctx, rsrc->bo->handle) != NULL);
      for (size_t b = 0; b < 64; ++b)
         CHECK(bo_mem[b] == 0x11);
      pipe->flush(pipe, NULL, 0);
      CHECK(ctx->in_sync_fd == acquire[0]);

      /* (c) Creation-time DYNAMIC texture (skipped from compression at
       *     creation) must also carry upload_uncompressed and route through
       *     GPU staging blit while context B exists and wait is pending. */
      struct pipe_resource dyn_templ = templ;
      dyn_templ.usage = PIPE_USAGE_DYNAMIC;
      struct pipe_resource *dyn_res =
         screen->resource_create(screen, &dyn_templ);
      CHECK(dyn_res != NULL);
      struct agx_resource *dyn_rsrc = agx_resource(dyn_res);
      CHECK(!dyn_rsrc->layout.compressed);
      CHECK(dyn_rsrc->upload_uncompressed);
      uint8_t *dyn_mem = agx_bo_map(dyn_rsrc->bo);
      CHECK(dyn_mem != NULL);
      memset(dyn_mem, 0x33, dyn_rsrc->bo->size);
      memset(tile, 0xdd, sizeof(tile));
      pipe->texture_subdata(pipe, dyn_res, 0, PIPE_MAP_WRITE, &patch_box, tile,
                            16 * 4, 0);
      CHECK(agx_writer_get(ctx, dyn_rsrc->bo->handle) != NULL);
      for (size_t b = 0; b < 64; ++b)
         CHECK(dyn_mem[b] == 0x33);
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&dyn_res, NULL);

      /* (d) Signal the server wait: direct CPU twiddle fast path must resume
       *     immediately (0 staging blits) and update T's BO in place. */
      uint8_t sig = 1;
      CHECK(write(acquire[1], &sig, 1) == 1);
      memset(tile, 0xcc, sizeof(tile));
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &patch_box, tile,
                            16 * 4, 0);
      CHECK(ctx->in_sync_fd == -1);
      CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
      bool saw_cc = false;
      for (size_t b = 0; b < rsrc->bo->size; ++b) {
         if (bo_mem[b] == 0xcc) {
            saw_cc = true;
            break;
         }
      }
      CHECK(saw_cc);

      close(acquire[1]);
      pipe_b->destroy(pipe_b);
      pipe_resource_reference(&res, NULL);
   }
}

static void
check_fresh_small_full_upload_in_place(struct pipe_screen *screen,
                                       struct agx_device *dev)
{
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe != NULL);
   struct agx_context *ctx = agx_context(pipe);

   /* Open a second context to mirror multi-context compositors (KWin +
    * QtQuick) where screen->num_contexts >= 2. */
   struct pipe_context *pipe_b = screen->context_create(screen, NULL, 0);
   CHECK(pipe_b != NULL);
   CHECK(p_atomic_read(&screen->num_contexts) == 2);

   /* 1. Fresh small private 2D colour textures (<= 256 KiB, last_level == 0)
    *    convert in place inside their existing BO on first full-level
    *    texture_subdata with 0 BO swaps, 0 staging blits, and exact pixel
    *    round-trip. */
   const struct {
      enum pipe_format fmt;
      unsigned w, h;
      bool use_map;
   } fast_cases[] = {
      {PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, false},
      {PIPE_FORMAT_R8G8B8A8_UNORM, 144, 144, false},
      {PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256, false},
      {PIPE_FORMAT_R8_UNORM, 130, 130, false},
      {PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(fast_cases); ++i) {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = fast_cases[i].fmt,
         .width0 = fast_cases[i].w,
         .height0 = fast_cases[i].h,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);
      struct agx_bo *orig_bo = rsrc->bo;

      const unsigned cpp = util_format_get_blocksize(fast_cases[i].fmt);
      const unsigned stride = fast_cases[i].w * cpp;
      const size_t bytes = (size_t)stride * fast_cases[i].h;
      uint8_t *src = malloc(bytes);
      uint8_t *dst = calloc(1, bytes);
      CHECK(src != NULL && dst != NULL);
      for (size_t b = 0; b < bytes; ++b)
         src[b] = (uint8_t)((b * 37u + i * 13u + 7u) & 0xffu);

      struct pipe_box full_box = {
         .width = (int)fast_cases[i].w,
         .height = (int)fast_cases[i].h,
         .depth = 1,
      };

      pipe->flush(pipe, NULL, 0);
      if (fast_cases[i].use_map) {
         struct pipe_transfer *xfer = NULL;
         uint8_t *ptr = pipe->texture_map(
            pipe, res, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &full_box,
            &xfer);
         CHECK(ptr != NULL && xfer != NULL);
         for (unsigned y = 0; y < fast_cases[i].h; ++y)
            memcpy(ptr + (size_t)y * xfer->stride, src + (size_t)y * stride,
                   stride);
         pipe->texture_unmap(pipe, xfer);
      } else {
         pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &full_box, src,
                               stride, 0);
      }

      CHECK(!rsrc->layout.compressed);
      CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED);
      CHECK(rsrc->bo == orig_bo);
      CHECK(rsrc->upload_uncompressed);
      CHECK(agx_resource_valid(rsrc, 0));
      CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
      CHECK(ctx->batch == NULL);

      /* Verify twiddled pixels stored directly in orig_bo match src. */
      uint8_t *bo_map = agx_bo_map(rsrc->bo);
      CHECK(bo_map != NULL);
      ail_detile(bo_map, dst, &rsrc->layout, 0, stride, 0, 0, fast_cases[i].w,
                 fast_cases[i].h);
      CHECK(memcmp(src, dst, bytes) == 0);

      free(src);
      free(dst);
      pipe_resource_reference(&res, NULL);
   }

   /* 2. Even with an unrelated unsignalled server wait (compositor waiting on
    *    a client fence), a brand-new never-bound texture takes direct CPU
    *    twiddle on its first full upload, while a subsequent upload while the
    *    wait is still unsignalled conservatively routes through staging blit. */
   {
      int acq[2];
      CHECK(pipe2(acq, 0) == 0);
      CHECK(ctx->in_sync_fd == -1);
      ctx->in_sync_fd = acq[0];

      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;

      uint8_t *buf = malloc(64u * 64u * 4u);
      CHECK(buf != NULL);
      memset(buf, 0x42, 64u * 64u * 4u);
      struct pipe_box full_box = {.width = 64, .height = 64, .depth = 1};
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &full_box, buf,
                            64 * 4, 0);
      CHECK(!rsrc->layout.compressed);
      CHECK(rsrc->bo == orig_bo);
      CHECK(rsrc->upload_uncompressed);
      CHECK(agx_writer_get(ctx, rsrc->bo->handle) == NULL);
      CHECK(ctx->in_sync_fd == acq[0]);

      /* Second upload while server wait is still pending -> staging blit. */
      struct pipe_box patch_box = {.width = 16, .height = 16, .depth = 1};
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &patch_box, buf,
                            16 * 4, 0);
      CHECK(agx_writer_get(ctx, rsrc->bo->handle) != NULL);
      pipe->flush(pipe, NULL, 0);

      ctx->in_sync_fd = -1;
      close(acq[0]);
      close(acq[1]);
      free(buf);
      pipe_resource_reference(&res, NULL);
   }

   /* 3. Contrasting safety gates: textures that were already observed
    *    (sampler view created, resource_get_param queried, or FBO-bound),
    *    exceed 256 KiB (512x256 RGBA8), have mipmaps, or receive a partial or
    *    unsynchronized upload MUST stay compressed. */
   {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      uint8_t *buf64 = calloc(64 * 64, 4);
      CHECK(buf64 != NULL);
      struct pipe_box full64 = {.width = 64, .height = 64, .depth = 1};

      /* (a) Sampler view created on foreign context before first upload. */
      struct pipe_resource *sv_res = screen->resource_create(screen, &templ);
      CHECK(sv_res != NULL);
      struct pipe_sampler_view sv_tmpl = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .target = PIPE_TEXTURE_2D,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
      };
      struct pipe_sampler_view *sv =
         pipe_b->create_sampler_view(pipe_b, sv_res, &sv_tmpl);
      CHECK(sv != NULL);
      pipe->texture_subdata(pipe, sv_res, 0, PIPE_MAP_WRITE, &full64, buf64,
                            64 * 4, 0);
      CHECK(agx_resource(sv_res)->layout.compressed);
      pipe->flush(pipe, NULL, 0);
      pipe_sampler_view_reference(&sv, NULL);
      pipe_resource_reference(&sv_res, NULL);

      /* (b) Layout/modifier queried via resource_get_param before upload. */
      struct pipe_resource *param_res = screen->resource_create(screen, &templ);
      CHECK(param_res != NULL);
      uint64_t mod_val = 0;
      CHECK(screen->resource_get_param(screen, pipe, param_res, 0, 0, 0,
                                       PIPE_RESOURCE_PARAM_MODIFIER, 0,
                                       &mod_val));
      CHECK(mod_val == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED);
      pipe->texture_subdata(pipe, param_res, 0, PIPE_MAP_WRITE, &full64, buf64,
                            64 * 4, 0);
      CHECK(agx_resource(param_res)->layout.compressed);
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&param_res, NULL);

      /* (c) Partial box upload stays compressed. */
      struct pipe_resource *part_res = screen->resource_create(screen, &templ);
      CHECK(part_res != NULL);
      struct pipe_box box16 = {.width = 16, .height = 16, .depth = 1};
      pipe->texture_subdata(pipe, part_res, 0, PIPE_MAP_WRITE, &box16, buf64,
                            16 * 4, 0);
      CHECK(agx_resource(part_res)->layout.compressed);
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&part_res, NULL);

      /* (d) Unsynchronized full upload stays compressed. */
      struct pipe_resource *unsync_res = screen->resource_create(screen, &templ);
      CHECK(unsync_res != NULL);
      pipe->texture_subdata(pipe, unsync_res, 0,
                            PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED, &full64,
                            buf64, 64 * 4, 0);
      CHECK(agx_resource(unsync_res)->layout.compressed);
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&unsync_res, NULL);

      /* (e) Mipmapped small texture stays compressed. */
      struct pipe_resource mip_templ = templ;
      mip_templ.last_level = 6;
      struct pipe_resource *mip_res =
         screen->resource_create(screen, &mip_templ);
      CHECK(mip_res != NULL);
      pipe->texture_subdata(pipe, mip_res, 0, PIPE_MAP_WRITE, &full64, buf64,
                            64 * 4, 0);
      CHECK(agx_resource(mip_res)->layout.compressed);
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&mip_res, NULL);

      /* (f) > 256 KiB texture (512x256 RGBA8 = 512 KiB) stays compressed. */
      struct pipe_resource big_templ = templ;
      big_templ.width0 = 512;
      big_templ.height0 = 256;
      struct pipe_resource *big_res =
         screen->resource_create(screen, &big_templ);
      CHECK(big_res != NULL);
      uint8_t *big_buf = calloc(512 * 256, 4);
      CHECK(big_buf != NULL);
      struct pipe_box full_big = {.width = 512, .height = 256, .depth = 1};
      pipe->texture_subdata(pipe, big_res, 0, PIPE_MAP_WRITE, &full_big,
                            big_buf, 512 * 4, 0);
      CHECK(agx_resource(big_res)->layout.compressed);
      pipe->flush(pipe, NULL, 0);
      free(big_buf);
      pipe_resource_reference(&big_res, NULL);

      /* (g) Non-discarding texture_map(PIPE_MAP_WRITE) stays compressed. */
      struct pipe_resource *nodisc_res = screen->resource_create(screen, &templ);
      CHECK(nodisc_res != NULL);
      struct pipe_transfer *nd_xfer = NULL;
      void *nd_ptr = pipe->texture_map(pipe, nodisc_res, 0, PIPE_MAP_WRITE,
                                       &full64, &nd_xfer);
      CHECK(nd_ptr != NULL && nd_xfer != NULL);
      memset(nd_ptr, 0, (size_t)nd_xfer->stride * 64);
      pipe->texture_unmap(pipe, nd_xfer);
      CHECK(agx_resource(nodisc_res)->layout.compressed);
      pipe->flush(pipe, NULL, 0);
      pipe_resource_reference(&nodisc_res, NULL);

      free(buf64);
   }

   pipe_b->destroy(pipe_b);
   pipe->destroy(pipe);
   agx_bo_cache_evict_all(dev);
}

/* On AGX2, Gen9, M5, and G18G (with G18_COMPUTE_RESOURCES), any cross-context
 * decompression trigger (writable shader image, incompatible sampler/RT format,
 * or spilled MRT target) on a private compressed colour texture in a
 * multi-context share group must keep rsrc->bo in place so another context's
 * unsubmitted upload stays reachable in its writer table (issue #3528), while a
 * single-context bind still reallocates uncompressed.
 */
static void
check_cross_context_image_decompress(struct pipe_screen *screen,
                                     struct agx_device *dev)
{
   struct pipe_context *a = screen->context_create(screen, NULL, 0);
   CHECK(a != NULL);
   struct agx_context *ctx_a = agx_context(a);
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 512,
      .height0 = 512,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   const struct pipe_box box = {.width = 16, .height = 16, .depth = 1};
   uint8_t tile[16 * 16 * 4];
   memset(tile, 0x5a, sizeof(tile));

   /* 1. Single-context contrast: a private compressed texture bound as a
    *    writable image with num_contexts == 1 still reallocates uncompressed.
    */
   {
      CHECK(p_atomic_read(&screen->num_contexts) == 1);
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;

      const struct pipe_image_view image = {
         .resource = res,
         .format = templ.format,
         .access = PIPE_IMAGE_ACCESS_WRITE,
         .shader_access = PIPE_IMAGE_ACCESS_WRITE,
      };
      a->set_shader_images(a, MESA_SHADER_COMPUTE, 0, 1, 0, &image);
      CHECK(!rsrc->layout.compressed);
      CHECK(rsrc->layout.writeable_image);
      CHECK(rsrc->bo != orig_bo);
      a->set_shader_images(a, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
      a->flush(a, NULL, 0);
      pipe_resource_reference(&res, NULL);
   }

   /* 2. Context A uploads without flushing; Context B (created after A's
    *    upload) binds the texture as a writable shader image. rsrc->bo must
    *    stay intact so A's pending writer stays keyed by rsrc->bo->handle.
    */
   {
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;

      a->texture_subdata(a, res, 0, PIPE_MAP_WRITE, &box, tile, 16 * 4, 0);
      CHECK(agx_writer_get(ctx_a, orig_bo->handle) != NULL);

      struct pipe_context *b = screen->context_create(screen, NULL, 0);
      CHECK(b != NULL);
      CHECK(p_atomic_read(&screen->num_contexts) == 2);

      const struct pipe_image_view image = {
         .resource = res,
         .format = templ.format,
         .access = PIPE_IMAGE_ACCESS_WRITE,
         .shader_access = PIPE_IMAGE_ACCESS_WRITE,
      };
      b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 1, 0, &image);
      CHECK(rsrc->bo == orig_bo);
      CHECK(agx_resource_decompresses_in_place(rsrc));
      CHECK(agx_writer_get(ctx_a, rsrc->bo->handle) != NULL);
      b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
      b->flush(b, NULL, 0);
      a->flush(a, NULL, 0);

      /* Rendering to the same texture through an incompatible channel-class
       * view after cross_context_image is set must decompress in place without
       * dropping the batch or swapping rsrc->bo.
       */
      const struct pipe_framebuffer_state fb = {
         .width = 512,
         .height = 512,
         .layers = 1,
         .samples = 1,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = res, .format = PIPE_FORMAT_R32_UINT},
      };
      const union pipe_color_union clear = {.ui = {0x12345678u}};
      a->set_framebuffer_state(a, &fb);
      a->clear(a, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &clear, 0, 0);
      struct agx_batch *batch = agx_writer_get(ctx_a, orig_bo->handle);
      CHECK(batch != NULL);
      CHECK(!batch->native_rejected);
      CHECK(batch->feedback & PIPE_CLEAR_COLOR0);
      CHECK(rsrc->bo == orig_bo);
      const struct pipe_framebuffer_state no_fb = {0};
      a->set_framebuffer_state(a, &no_fb);
      a->flush(a, NULL, 0);

      b->destroy(b);
      pipe_resource_reference(&res, NULL);
   }

   /* 2b. Cross-context incompatible sampler view (agx_legalize_compression):
    *     Context A queues an unsubmitted upload; Context B binds an R32_UINT
    *     sampler view of the compressed RGBA8 texture. rsrc->bo must stay
    *     intact, desc_generation must bump, and A's pending writer must remain
    *     reachable.
    */
   {
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;
      const uint64_t orig_gen = p_atomic_read(&rsrc->desc_generation);

      a->texture_subdata(a, res, 0, PIPE_MAP_WRITE, &box, tile, 16 * 4, 0);
      CHECK(agx_writer_get(ctx_a, orig_bo->handle) != NULL);

      struct pipe_context *b = screen->context_create(screen, NULL, 0);
      CHECK(b != NULL);
      struct pipe_sampler_view sv_tmpl = {
         .format = PIPE_FORMAT_R32_UINT,
         .target = PIPE_TEXTURE_2D,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
      };
      struct pipe_sampler_view *sv = b->create_sampler_view(b, res, &sv_tmpl);
      CHECK(sv != NULL);
      b->set_sampler_views(b, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv);

      CHECK(rsrc->bo == orig_bo);
      CHECK(agx_resource_decompresses_in_place(rsrc));
      CHECK(p_atomic_read(&rsrc->desc_generation) > orig_gen);
      CHECK(agx_writer_get(ctx_a, rsrc->bo->handle) != NULL);

      b->set_sampler_views(b, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
      pipe_sampler_view_reference(&sv, NULL);
      b->flush(b, NULL, 0);
      a->flush(a, NULL, 0);
      b->destroy(b);
      pipe_resource_reference(&res, NULL);
   }

   /* 2c. Cross-context incompatible render target (agx_legalize_render_compression):
    *     Context A queues an unsubmitted upload; Context B binds the texture
    *     as an R32_UINT framebuffer attachment. rsrc->bo must stay intact and
    *     Context B's clear must decompress in place without batch rejection.
    */
   {
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;

      a->texture_subdata(a, res, 0, PIPE_MAP_WRITE, &box, tile, 16 * 4, 0);
      CHECK(agx_writer_get(ctx_a, orig_bo->handle) != NULL);

      struct pipe_context *b = screen->context_create(screen, NULL, 0);
      CHECK(b != NULL);
      const struct pipe_framebuffer_state fb = {
         .width = 512,
         .height = 512,
         .layers = 1,
         .samples = 1,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = res, .format = PIPE_FORMAT_R32_UINT},
      };
      const union pipe_color_union clear = {.ui = {0xdeadbeefu}};
      b->set_framebuffer_state(b, &fb);
      CHECK(rsrc->bo == orig_bo);
      CHECK(agx_resource_decompresses_in_place(rsrc));
      CHECK(agx_writer_get(ctx_a, rsrc->bo->handle) != NULL);

      b->clear(b, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &clear, 0, 0);
      struct agx_batch *bbatch = agx_writer_get(agx_context(b), orig_bo->handle);
      CHECK(bbatch != NULL);
      CHECK(!bbatch->native_rejected);
      CHECK(bbatch->feedback & PIPE_CLEAR_COLOR0);
      CHECK(rsrc->bo == orig_bo);
      /* Verify both partial-reload (background load) and EOT store tile
       * programs pack cleanly with uncompressed descriptors (G18G/M5). */
      bbatch->load |= PIPE_CLEAR_COLOR0;
      bbatch->clear &= ~PIPE_CLEAR_COLOR0;
      agx_build_bg_eot(bbatch, false, false);
      CHECK(!bbatch->native_rejected);
      agx_build_bg_eot(bbatch, true, false);
      CHECK(!bbatch->native_rejected);

      const struct pipe_framebuffer_state no_fb = {0};
      b->set_framebuffer_state(b, &no_fb);
      b->flush(b, NULL, 0);
      a->flush(a, NULL, 0);
      b->destroy(b);
      pipe_resource_reference(&res, NULL);
   }

   /* 2d. Cross-context spilled MRT render target (agx_set_framebuffer_state +
    *     agx_batch_init_state): on AGX3, binding a compressed private texture
    *     as a spilling MRT attachment from Context B while Context A holds an
    *     unsubmitted upload must keep rsrc->bo intact and decompress in place
    *     in agx_batch_init_state() without tripping the pre-decompress assert.
    *     Gen9 keeps 8x1x up to 128 B/px resident (use 2x MSAA); G18G keeps
    *     non-layered 8x1x mixed layouts resident up to 128 B/px (use a
    *     2-layer 2D array so layered rendering uses the 64 B/px budget and
    *     spills RT7).
    */
   if (agx_chip_agx3_path(dev->chip)) {
      const bool g18 = agx_chip_is_agx3d(dev->chip);
      const unsigned samples = agx_chip_native_agx3(dev->chip) ? 2 : 1;
      const unsigned layers = g18 ? 2 : 1;
      struct pipe_resource spill_templ = templ;
      spill_templ.nr_samples = samples;
      spill_templ.nr_storage_samples = samples;
      if (g18) {
         spill_templ.target = PIPE_TEXTURE_2D_ARRAY;
         spill_templ.array_size = layers;
         spill_templ.width0 = 128;
         spill_templ.height0 = 128;
      }

      struct pipe_resource *res = screen->resource_create(screen, &spill_templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;

      const struct pipe_resource rt_f32 = {
         .target = g18 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .width0 = spill_templ.width0,
         .height0 = spill_templ.height0,
         .depth0 = 1,
         .array_size = layers,
         .nr_samples = samples,
         .nr_storage_samples = samples,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *fillers[7];
      for (unsigned i = 0; i < ARRAY_SIZE(fillers); ++i) {
         fillers[i] = screen->resource_create(screen, &rt_f32);
         CHECK(fillers[i] != NULL);
      }

      if (samples == 1) {
         a->texture_subdata(a, res, 0, PIPE_MAP_WRITE, &box, tile, 16 * 4, 0);
      } else {
         const struct pipe_framebuffer_state clear_fb = {
            .width = spill_templ.width0,
            .height = spill_templ.height0,
            .layers = layers,
            .samples = samples,
            .nr_cbufs = 1,
            .cbufs[0] = {.texture = res,
                         .format = spill_templ.format,
                         .last_layer = layers - 1},
         };
         const union pipe_color_union c = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};
         a->set_framebuffer_state(a, &clear_fb);
         a->clear(a, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &c, 0, 0);
         const struct pipe_framebuffer_state no_fb_a = {0};
         a->set_framebuffer_state(a, &no_fb_a);
      }
      CHECK(agx_writer_get(ctx_a, orig_bo->handle) != NULL);

      struct pipe_context *b = screen->context_create(screen, NULL, 0);
      CHECK(b != NULL);
      struct pipe_framebuffer_state fb = {
         .width = spill_templ.width0,
         .height = spill_templ.height0,
         .layers = layers,
         .samples = samples,
         .nr_cbufs = 8,
      };
      for (unsigned i = 0; i < 7; ++i)
         fb.cbufs[i] = (struct pipe_surface){.texture = fillers[i],
                                             .format = fillers[i]->format,
                                             .last_layer = layers - 1};
      fb.cbufs[7] = (struct pipe_surface){.texture = res,
                                          .format = spill_templ.format,
                                          .last_layer = layers - 1};
      b->set_framebuffer_state(b, &fb);
      CHECK(rsrc->bo == orig_bo);
      CHECK(agx_resource_decompresses_in_place(rsrc));
      CHECK(agx_writer_get(ctx_a, rsrc->bo->handle) != NULL);

      /* Exercise agx_batch_init_state() on the 8-MRT spilling framebuffer so
       * the cross-context spilled target actually takes the in-place
       * decompression + feedback path instead of tripping the pre-decompress
       * assert. Calling agx_get_batch() directly also covers M5, where
       * b->clear() splits MRT clears into single-attachment passes. */
      struct agx_batch *bbatch = agx_get_batch(agx_context(b));
      CHECK(bbatch != NULL);
      agx_batch_init_state(bbatch);
      CHECK(agx_tilebuffer_spills(&bbatch->tilebuffer_layout));
      CHECK(bbatch->tilebuffer_layout.spilled[7]);
      CHECK(!bbatch->native_rejected);
      CHECK(bbatch->feedback & (PIPE_CLEAR_COLOR0 << 7));
      CHECK(rsrc->bo == orig_bo);
      const union pipe_color_union mrt_clear = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
      b->clear(b, PIPE_CLEAR_COLOR0 << 7, 0xf, 0, NULL, &mrt_clear, 0, 0);
      CHECK(rsrc->bo == orig_bo);

      const struct pipe_framebuffer_state no_fb = {0};
      b->set_framebuffer_state(b, &no_fb);
      b->flush(b, NULL, 0);
      a->flush(a, NULL, 0);
      b->destroy(b);
      for (unsigned i = 0; i < ARRAY_SIZE(fillers); ++i)
         pipe_resource_reference(&fillers[i], NULL);
      pipe_resource_reference(&res, NULL);
   }

   /* 2e. Gen9 cross-context compressed cube view (agx_set_sampler_views +
    *     agx_upload_textures): a format-compatible cube view of a compressed
    *     6-layer 2D array must pin in-place decompression, keep rsrc->bo
    *     intact, and pack an uncompressed Gen9 cube descriptor without
    *     rejecting the batch.
    */
   if (agx_chip_native_agx3(dev->chip)) {
      const struct pipe_resource arr_templ = {
         .target = PIPE_TEXTURE_2D_ARRAY,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 128, .height0 = 128, .depth0 = 1, .array_size = 6,
         .nr_samples = 1, .nr_storage_samples = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *res = screen->resource_create(screen, &arr_templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;

      a->texture_subdata(a, res, 0, PIPE_MAP_WRITE, &box, tile, 16 * 4, 0);
      CHECK(agx_writer_get(ctx_a, orig_bo->handle) != NULL);

      struct pipe_context *b = screen->context_create(screen, NULL, 0);
      CHECK(b != NULL);
      struct pipe_sampler_view cv_tmpl = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .target = PIPE_TEXTURE_CUBE,
         .u.tex.first_layer = 0,
         .u.tex.last_layer = 5,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
      };
      struct pipe_sampler_view *cv = b->create_sampler_view(b, res, &cv_tmpl);
      CHECK(cv != NULL);
      b->set_sampler_views(b, MESA_SHADER_FRAGMENT, 0, 1, 0, &cv);
      CHECK(rsrc->bo == orig_bo);
      CHECK(agx_resource_decompresses_in_place(rsrc));
      CHECK(agx_writer_get(ctx_a, orig_bo->handle) != NULL);

      /* Draw on Context B sampling the Gen9 cube view so agx_upload_textures()
       * exercises tex_no_compress, dispatches agx_decompress_shared_view(),
       * and packs an uncompressed Gen9 cube descriptor without rejecting. */
      struct pipe_resource out_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
         .nr_samples = 1, .nr_storage_samples = 1,
         .bind = PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *out = screen->resource_create(screen, &out_templ);
      CHECK(out != NULL);

      const float verts[3][8] = {
         {-1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
         { 3.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
         {-1.0f,  3.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
      };
      struct pipe_resource *vbo = pipe_buffer_create(
         screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
      CHECK(vbo != NULL);
      pipe_buffer_write(b, vbo, 0, sizeof(verts), verts);
      struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
      b->set_vertex_buffers(b, 1, &vb);
      struct pipe_vertex_element ve[2] = {
         {.src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
         {.src_offset = 16, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
          .src_stride = 32},
      };
      void *velems = b->create_vertex_elements_state(b, 2, ve);
      b->bind_vertex_elements_state(b, velems);

      const enum tgsi_semantic sems[] = {TGSI_SEMANTIC_POSITION,
                                         TGSI_SEMANTIC_GENERIC};
      const unsigned idxs[] = {0, 0};
      void *vs = util_make_vertex_passthrough_shader(b, 2, sems, idxs, false);
      void *fs = util_make_fragment_tex_shader(
         b, TGSI_TEXTURE_CUBE, TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT,
         false, true);
      CHECK(vs != NULL && fs != NULL);
      b->bind_vs_state(b, vs);
      b->bind_fs_state(b, fs);

      struct pipe_sampler_state samp = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
         .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
      };
      void *samp_st = b->create_sampler_state(b, &samp);
      b->bind_sampler_states(b, MESA_SHADER_FRAGMENT, 0, 1, &samp_st);

      struct pipe_blend_state blend = {0};
      blend.rt[0].colormask = PIPE_MASK_RGBA;
      void *blend_st = b->create_blend_state(b, &blend);
      b->bind_blend_state(b, blend_st);

      struct pipe_depth_stencil_alpha_state zsa = {0};
      void *zsa_st = b->create_depth_stencil_alpha_state(b, &zsa);
      b->bind_depth_stencil_alpha_state(b, zsa_st);

      struct pipe_rasterizer_state rast = {
         .half_pixel_center = 1,
         .bottom_edge_rule = 1,
         .depth_clip_near = 1,
         .depth_clip_far = 1,
      };
      void *rast_st = b->create_rasterizer_state(b, &rast);
      b->bind_rasterizer_state(b, rast_st);
      b->set_sample_mask(b, ~0u);

      struct pipe_viewport_state vp = {
         .scale = {32.0f, 32.0f, 0.5f},
         .translate = {32.0f, 32.0f, 0.5f},
      };
      b->set_viewport_states(b, 0, 1, &vp);

      struct pipe_framebuffer_state cfb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = out, .format = out->format},
      };
      b->set_framebuffer_state(b, &cfb);

      struct pipe_draw_info dinfo = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias drange = {.count = 3};
      b->draw_vbo(b, &dinfo, 0, NULL, &drange, 1);

      struct agx_batch *cbatch = agx_writer_get(agx_context(b),
                                                agx_resource(out)->bo->handle);
      CHECK(cbatch != NULL);
      CHECK(!cbatch->native_rejected);
      CHECK(cbatch->cdm.bo != NULL);
      CHECK(rsrc->bo == orig_bo);

      const struct pipe_framebuffer_state no_cfb = {0};
      b->set_framebuffer_state(b, &no_cfb);
      b->set_sampler_views(b, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
      b->bind_sampler_states(b, MESA_SHADER_FRAGMENT, 0, 0, NULL);
      b->bind_vs_state(b, NULL);
      b->bind_fs_state(b, NULL);
      b->bind_vertex_elements_state(b, NULL);
      b->bind_blend_state(b, NULL);
      b->bind_depth_stencil_alpha_state(b, NULL);
      b->bind_rasterizer_state(b, NULL);
      b->set_vertex_buffers(b, 0, NULL);
      b->delete_vs_state(b, vs);
      b->delete_fs_state(b, fs);
      b->delete_sampler_state(b, samp_st);
      b->delete_vertex_elements_state(b, velems);
      b->delete_blend_state(b, blend_st);
      b->delete_depth_stencil_alpha_state(b, zsa_st);
      b->delete_rasterizer_state(b, rast_st);
      pipe_resource_reference(&vbo, NULL);
      pipe_resource_reference(&out, NULL);
      pipe_sampler_view_reference(&cv, NULL);
      b->flush(b, NULL, 0);
      a->flush(a, NULL, 0);
      b->destroy(b);
      pipe_resource_reference(&res, NULL);
   }

   /* 2f. Cross-context pinned resource must not swap rsrc->bo in agx_shadow()
    *     and must cleanly promote to PIPE_BIND_SHARED in agx_flush_resource()
    *     without tripping transition_resource()'s assert.
    */
   {
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res != NULL);
      struct agx_resource *rsrc = agx_resource(res);
      CHECK(rsrc->layout.compressed);
      struct agx_bo *orig_bo = rsrc->bo;

      struct pipe_context *b = screen->context_create(screen, NULL, 0);
      CHECK(b != NULL);
      const struct pipe_image_view img = {
         .resource = res,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .access = PIPE_IMAGE_ACCESS_WRITE,
         .shader_access = PIPE_IMAGE_ACCESS_WRITE,
      };
      b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 1, 0, &img);
      CHECK(rsrc->bo == orig_bo);
      CHECK(p_atomic_read(&rsrc->cross_context_image));
      b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);

      /* Full-resource discard transfer on a busy resource attempts agx_shadow(). */
      a->texture_subdata(a, res, 0, PIPE_MAP_WRITE, &box, tile, 16 * 4, 0);
      struct pipe_box full_box = {.width = 512, .height = 512, .depth = 1};
      struct pipe_transfer *xfer = NULL;
      void *map = a->texture_map(
         a, res, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE, &full_box,
         &xfer);
      if (map)
         a->texture_unmap(a, xfer);
      CHECK(rsrc->bo == orig_bo);

      /* flush_resource() must promote cleanly to shareable without asserting. */
      a->flush(a, NULL, 0);
      b->flush_resource(b, res);
      CHECK(res->bind & PIPE_BIND_SHARED);
      CHECK(rsrc->bo->flags & AGX_BO_SHAREABLE);

      b->flush(b, NULL, 0);
      b->destroy(b);
      pipe_resource_reference(&res, NULL);
   }

   /* 2g. Multi-context private depth and depth-stencil feedback loops:
    *     attaching and sampling a compressed depth image while a second
    *     context exists on the screen must still decompress by copying to
    *     uncompressed via transition_resource() on all generations (including
    *     AGX2) rather than pinning cross_context_image, avoiding both the
    *     Z32_FLOAT_S8X24 agx_pack_texture_internal() assert and compressed
    *     ZLS stores racing a sampling draw on Z32_FLOAT / Z16_UNORM.
    */
   {
      static const enum pipe_format depth_fmts[] = {
         PIPE_FORMAT_Z32_FLOAT,
         PIPE_FORMAT_Z16_UNORM,
         PIPE_FORMAT_Z32_FLOAT_S8X24_UINT,
      };
      struct pipe_context *b = screen->context_create(screen, NULL, 0);
      CHECK(b != NULL);

      const float verts[3][8] = {
         {-1.0f, -1.0f, 0.5f, 1.0f, 0.5f, 0.5f, 0.0f, 1.0f},
         { 3.0f, -1.0f, 0.5f, 1.0f, 0.5f, 0.5f, 0.0f, 1.0f},
         {-1.0f,  3.0f, 0.5f, 1.0f, 0.5f, 0.5f, 0.0f, 1.0f},
      };
      struct pipe_resource *vbo = pipe_buffer_create(
         screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
      CHECK(vbo != NULL);
      pipe_buffer_write(b, vbo, 0, sizeof(verts), verts);
      struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
      b->set_vertex_buffers(b, 1, &vb);
      struct pipe_vertex_element ve[2] = {
         {.src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
         {.src_offset = 16, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
          .src_stride = 32},
      };
      void *velems = b->create_vertex_elements_state(b, 2, ve);
      b->bind_vertex_elements_state(b, velems);

      const enum tgsi_semantic sems[] = {TGSI_SEMANTIC_POSITION,
                                         TGSI_SEMANTIC_GENERIC};
      const unsigned idxs[] = {0, 0};
      void *vs = util_make_vertex_passthrough_shader(b, 2, sems, idxs, false);
      void *fs = util_make_fragment_tex_shader(
         b, TGSI_TEXTURE_2D, TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT,
         false, true);
      CHECK(vs != NULL && fs != NULL);
      b->bind_vs_state(b, vs);
      b->bind_fs_state(b, fs);

      struct pipe_sampler_state samp = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
         .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
      };
      void *samp_st = b->create_sampler_state(b, &samp);
      b->bind_sampler_states(b, MESA_SHADER_FRAGMENT, 0, 1, &samp_st);

      struct pipe_blend_state blend = {0};
      blend.rt[0].colormask = PIPE_MASK_RGBA;
      void *blend_st = b->create_blend_state(b, &blend);
      b->bind_blend_state(b, blend_st);

      struct pipe_rasterizer_state rast = {
         .half_pixel_center = 1,
         .bottom_edge_rule = 1,
         .depth_clip_near = 1,
         .depth_clip_far = 1,
      };
      void *rast_st = b->create_rasterizer_state(b, &rast);
      b->bind_rasterizer_state(b, rast_st);
      b->set_sample_mask(b, ~0u);

      struct pipe_viewport_state vp = {
         .scale = {128.0f, 128.0f, 0.5f},
         .translate = {128.0f, 128.0f, 0.5f},
      };
      b->set_viewport_states(b, 0, 1, &vp);

      struct pipe_resource color_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 256, .height0 = 256, .depth0 = 1, .array_size = 1,
         .nr_samples = 1, .nr_storage_samples = 1,
         .bind = PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *color = screen->resource_create(screen, &color_templ);
      CHECK(color != NULL);

      for (unsigned fi = 0; fi < ARRAY_SIZE(depth_fmts); ++fi) {
         const enum pipe_format dfmt = depth_fmts[fi];
         for (unsigned writemask = 0; writemask < 2; ++writemask) {
            struct pipe_resource dtempl = {
               .target = PIPE_TEXTURE_2D,
               .format = dfmt,
               .width0 = 256, .height0 = 256, .depth0 = 1, .array_size = 1,
               .nr_samples = 1, .nr_storage_samples = 1,
               .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL,
            };
            struct pipe_resource *dres = screen->resource_create(screen, &dtempl);
            CHECK(dres != NULL);
            struct agx_resource *drsrc = agx_resource(dres);
            if (!drsrc->layout.compressed) {
               pipe_resource_reference(&dres, NULL);
               continue;
            }
            CHECK(!agx_resource_can_decompress_in_place(drsrc));

            struct pipe_depth_stencil_alpha_state zsa = {
               .depth_enabled = 1,
               .depth_writemask = writemask,
               .depth_func = PIPE_FUNC_ALWAYS,
            };
            void *zsa_st = b->create_depth_stencil_alpha_state(b, &zsa);
            b->bind_depth_stencil_alpha_state(b, zsa_st);

            struct pipe_framebuffer_state dfb = {
               .width = 256, .height = 256, .layers = 1, .nr_cbufs = 1,
               .cbufs[0] = {.texture = color, .format = color->format},
               .zsbuf = {.texture = dres, .format = dfmt},
            };
            b->set_framebuffer_state(b, &dfb);
            b->clear(b, PIPE_CLEAR_DEPTHSTENCIL, 0, 0, NULL, NULL, 1.0, 0);

            struct pipe_sampler_view dv_tmpl = {
               .format = dfmt,
               .target = PIPE_TEXTURE_2D,
               .swizzle_r = PIPE_SWIZZLE_X,
               .swizzle_g = PIPE_SWIZZLE_X,
               .swizzle_b = PIPE_SWIZZLE_X,
               .swizzle_a = PIPE_SWIZZLE_1,
            };
            struct pipe_sampler_view *dv = b->create_sampler_view(b, dres, &dv_tmpl);
            CHECK(dv != NULL);
            b->set_sampler_views(b, MESA_SHADER_FRAGMENT, 0, 1, 0, &dv);

            struct pipe_draw_info dinfo = {
               .mode = MESA_PRIM_TRIANGLES,
               .instance_count = 1,
            };
            struct pipe_draw_start_count_bias drange = {.count = 3};
            b->draw_vbo(b, &dinfo, 0, NULL, &drange, 1);

            /* Private depth/stencil must copy to uncompressed rather than
             * staying compressed under cross_context_image. */
            CHECK(!drsrc->layout.compressed);
            CHECK(!p_atomic_read(&drsrc->cross_context_image));
            CHECK(!agx_resource_decompresses_in_place(drsrc));

            const struct pipe_framebuffer_state no_dfb = {0};
            b->set_framebuffer_state(b, &no_dfb);
            b->set_sampler_views(b, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
            b->bind_depth_stencil_alpha_state(b, NULL);
            b->delete_depth_stencil_alpha_state(b, zsa_st);
            pipe_sampler_view_reference(&dv, NULL);
            b->flush(b, NULL, 0);
            pipe_resource_reference(&dres, NULL);
         }
      }

      b->bind_sampler_states(b, MESA_SHADER_FRAGMENT, 0, 0, NULL);
      b->bind_vs_state(b, NULL);
      b->bind_fs_state(b, NULL);
      b->bind_vertex_elements_state(b, NULL);
      b->bind_blend_state(b, NULL);
      b->bind_rasterizer_state(b, NULL);
      b->set_vertex_buffers(b, 0, NULL);
      b->delete_vs_state(b, vs);
      b->delete_fs_state(b, fs);
      b->delete_sampler_state(b, samp_st);
      b->delete_vertex_elements_state(b, velems);
      b->delete_blend_state(b, blend_st);
      b->delete_rasterizer_state(b, rast_st);
      pipe_resource_reference(&color, NULL);
      pipe_resource_reference(&vbo, NULL);
      b->destroy(b);
   }

   /* 3. Gen10 (M5 and G18G) multi-shape coverage (mipmapped 2D, 16-byte
    *    RGBA32F, 2D array, single-level 3D, G18G texture_state & feature-gate
    *    checks, plus M5 4x MSAA RGBA8_UNORM rendered as RGBA8_UINT).
    */
   if (agx_chip_g17_m5(dev->chip) || agx_chip_is_agx3d(dev->chip)) {
      struct pipe_context *b = screen->context_create(screen, NULL, 0);
      CHECK(b != NULL);

      const struct pipe_resource shapes[] = {
         {
            .target = PIPE_TEXTURE_2D,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 256, .height0 = 256, .depth0 = 1, .array_size = 1,
            .last_level = 3, .nr_samples = 1, .nr_storage_samples = 1,
            .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         },
         {
            .target = PIPE_TEXTURE_2D,
            .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
            .width0 = 128, .height0 = 128, .depth0 = 1, .array_size = 1,
            .nr_samples = 1, .nr_storage_samples = 1,
            .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         },
         {
            .target = PIPE_TEXTURE_2D_ARRAY,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 128, .height0 = 128, .depth0 = 1, .array_size = 2,
            .nr_samples = 1, .nr_storage_samples = 1,
            .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         },
         {
            .target = PIPE_TEXTURE_3D,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 64, .height0 = 64, .depth0 = 2, .array_size = 1,
            .nr_samples = 1, .nr_storage_samples = 1,
            .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         },
      };

      for (unsigned i = 0; i < ARRAY_SIZE(shapes); ++i) {
         struct pipe_resource *res = screen->resource_create(screen, &shapes[i]);
         CHECK(res != NULL);
         struct agx_resource *rsrc = agx_resource(res);
         CHECK(rsrc->layout.compressed);
         struct agx_bo *orig_bo = rsrc->bo;
         const unsigned target_level = shapes[i].last_level ? 2 : 0;
         const unsigned target_layer =
            shapes[i].target == PIPE_TEXTURE_2D ? 0 : 1;

         const struct pipe_image_view image = {
            .resource = res,
            .format = shapes[i].format,
            .access = PIPE_IMAGE_ACCESS_WRITE,
            .shader_access = PIPE_IMAGE_ACCESS_WRITE,
            .u.tex.level = target_level,
            .u.tex.first_layer = target_layer,
            .u.tex.last_layer = target_layer,
         };
         b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 1, 0, &image);
         CHECK(rsrc->bo == orig_bo);
         CHECK(agx_resource_decompresses_in_place(rsrc));

         /* Verify nonzero mip/layer in-place decompression dispatches cleanly
          * via libagx_agx3_decompress without rejecting the batch. */
         CHECK(ail_is_level_logically_compressed(&rsrc->layout, target_level));
         struct agx_batch *dbatch = agx_get_compute_batch(agx_context(b));
         CHECK(dbatch != NULL);
         struct pipe_surface dsurf = {
            .texture = res,
            .format = shapes[i].format,
            .level = target_level,
            .first_layer = target_layer,
            .last_layer = target_layer,
         };
         agx_decompress_inplace(dbatch, &dsurf,
                                "Gen10 cross-context multi-shape test");
         CHECK(!dbatch->native_rejected);
         CHECK(dbatch->cdm.bo != NULL);
         if (agx_chip_is_agx3d(dev->chip)) {
            CHECK(dbatch->cdm_dispatch.size > 0);
            struct agx_cdm_dispatch *d = util_dynarray_top_ptr(
               &dbatch->cdm_dispatch, struct agx_cdm_dispatch);
            CHECK(d->texture_state);
         }
         b->flush(b, NULL, 0);

         b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
         pipe_resource_reference(&res, NULL);
      }

      /* Multi-level 3D textures are rejected by the Gen9/M5 in-place colour
       * decompress kernel; agx_resource_decompresses_in_place() must return
       * false so they are never routed into agx_native_descriptor_reject_batch.
       */
      {
         const struct pipe_resource tex3d_mip_templ = {
            .target = PIPE_TEXTURE_3D,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 64, .height0 = 64, .depth0 = 4, .array_size = 1,
            .last_level = 2, .nr_samples = 1, .nr_storage_samples = 1,
            .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         };
         struct pipe_resource *tex3d_mip =
            screen->resource_create(screen, &tex3d_mip_templ);
         CHECK(tex3d_mip != NULL);
         struct agx_resource *r3d = agx_resource(tex3d_mip);
         CHECK(!agx_resource_decompresses_in_place(r3d));
         /* Even if a synthetic compressed multi-level 3D layout were marked
          * cross_context_image, agx_resource_decompresses_in_place() must
          * refuse it. */
         struct agx_resource synth = *r3d;
         synth.layout.compressed = true;
         synth.layout.tiling = AIL_TILING_GPU;
         synth.layout.levels = 3;
         p_atomic_set(&synth.cross_context_image, 1);
         CHECK(!agx_resource_decompresses_in_place(&synth));
         pipe_resource_reference(&tex3d_mip, NULL);
      }

      /* Feedback-loop draw targeting an uncompressed mip tail (and a
       * compressed mip level) of a cross_context_image-pinned 256x256 RGBA8
       * mipmapped texture on M5: sampling level 4 while rendering to level 5
       * (8x8, below the 16x16 compression threshold) must NOT reject the
       * batch; rendering to compressed level 4 must decompress in place.
       */
      {
         const struct pipe_resource mip_templ = {
            .target = PIPE_TEXTURE_2D,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 256, .height0 = 256, .depth0 = 1, .array_size = 1,
            .last_level = 8, .nr_samples = 1, .nr_storage_samples = 1,
            .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         };
         struct pipe_resource *mip = screen->resource_create(screen, &mip_templ);
         CHECK(mip != NULL);
         struct agx_resource *mr = agx_resource(mip);
         CHECK(mr->layout.compressed);
         CHECK(ail_is_level_logically_compressed(&mr->layout, 4));
         CHECK(!ail_is_level_logically_compressed(&mr->layout, 5));
         struct agx_bo *mip_bo = mr->bo;

         const struct pipe_image_view mip_img = {
            .resource = mip,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .access = PIPE_IMAGE_ACCESS_WRITE,
            .shader_access = PIPE_IMAGE_ACCESS_WRITE,
         };
         b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 1, 0, &mip_img);
         CHECK(mr->bo == mip_bo);
         CHECK(agx_resource_decompresses_in_place(mr));
         b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);

         const float verts[3][8] = {
            {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f},
            { 3.0f, -1.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f},
            {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 2.0f, 0.0f, 1.0f},
         };
         struct pipe_resource *vbo = pipe_buffer_create(
            screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
         CHECK(vbo != NULL);
         pipe_buffer_write(a, vbo, 0, sizeof(verts), verts);
         struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
         a->set_vertex_buffers(a, 1, &vb);

         struct pipe_vertex_element ve[2] = {
            {.src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
            {.src_offset = 16, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
             .src_stride = 32},
         };
         void *velems = a->create_vertex_elements_state(a, 2, ve);
         CHECK(velems != NULL);
         a->bind_vertex_elements_state(a, velems);

         const enum tgsi_semantic sems[] = {TGSI_SEMANTIC_POSITION,
                                            TGSI_SEMANTIC_GENERIC};
         const unsigned idxs[] = {0, 0};
         void *vs = util_make_vertex_passthrough_shader(a, 2, sems, idxs, false);
         void *fs = util_make_fragment_tex_shader(
            a, TGSI_TEXTURE_2D, TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT,
            false, false);
         CHECK(vs != NULL && fs != NULL);
         a->bind_vs_state(a, vs);
         a->bind_fs_state(a, fs);

         struct pipe_blend_state blend = {0};
         blend.rt[0].colormask = PIPE_MASK_RGBA;
         void *blend_st = a->create_blend_state(a, &blend);
         CHECK(blend_st != NULL);
         a->bind_blend_state(a, blend_st);

         struct pipe_depth_stencil_alpha_state zsa = {0};
         void *zsa_st = a->create_depth_stencil_alpha_state(a, &zsa);
         CHECK(zsa_st != NULL);
         a->bind_depth_stencil_alpha_state(a, zsa_st);

         struct pipe_rasterizer_state rast = {
            .half_pixel_center = 1,
            .bottom_edge_rule = 1,
            .depth_clip_near = 1,
            .depth_clip_far = 1,
         };
         void *rast_st = a->create_rasterizer_state(a, &rast);
         CHECK(rast_st != NULL);
         a->bind_rasterizer_state(a, rast_st);
         a->set_sample_mask(a, ~0u);

         struct pipe_sampler_state samp = {0};
         void *samp_st = a->create_sampler_state(a, &samp);
         CHECK(samp_st != NULL);
         a->bind_sampler_states(a, MESA_SHADER_FRAGMENT, 0, 1, &samp_st);

         /* Case A: sample compressed level 4, draw to uncompressed level 5 (8x8). */
         struct pipe_sampler_view sv_tmpl = {
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .target = PIPE_TEXTURE_2D,
            .u.tex = {.first_level = 4, .last_level = 4},
            .swizzle_r = PIPE_SWIZZLE_X,
            .swizzle_g = PIPE_SWIZZLE_Y,
            .swizzle_b = PIPE_SWIZZLE_Z,
            .swizzle_a = PIPE_SWIZZLE_W,
         };
         struct pipe_sampler_view *sv4 =
            a->create_sampler_view(a, mip, &sv_tmpl);
         CHECK(sv4 != NULL);
         a->set_sampler_views(a, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv4);

         struct pipe_viewport_state vp5 = {
            .scale = {4.0f, 4.0f, 0.5f},
            .translate = {4.0f, 4.0f, 0.5f},
         };
         a->set_viewport_states(a, 0, 1, &vp5);
         const struct pipe_framebuffer_state fb5 = {
            .width = 8, .height = 8, .layers = 1, .samples = 1,
            .nr_cbufs = 1,
            .cbufs[0] = {.texture = mip, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                         .level = 5},
         };
         a->set_framebuffer_state(a, &fb5);

         struct pipe_draw_info info = {
            .mode = MESA_PRIM_TRIANGLES,
            .instance_count = 1,
         };
         struct pipe_draw_start_count_bias range = {.count = 3};
         a->draw_vbo(a, &info, 0, NULL, &range, 1);

         struct agx_batch *fb_batch = agx_writer_get(ctx_a, mip_bo->handle);
         CHECK(fb_batch != NULL);
         CHECK(!fb_batch->native_rejected);
         CHECK(fb_batch->feedback & PIPE_CLEAR_COLOR0);
         CHECK(fb_batch->cdm.bo == NULL);
         CHECK(mr->bo == mip_bo);
         agx_build_bg_eot(fb_batch, true, false);
         CHECK(!fb_batch->native_rejected);
         a->flush(a, NULL, 0);

         /* Case B: sample level 3, draw to compressed level 4 (16x16). */
         sv_tmpl.u.tex.first_level = 3;
         sv_tmpl.u.tex.last_level = 3;
         struct pipe_sampler_view *sv3 =
            a->create_sampler_view(a, mip, &sv_tmpl);
         CHECK(sv3 != NULL);
         a->set_sampler_views(a, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv3);

         struct pipe_viewport_state vp4 = {
            .scale = {8.0f, 8.0f, 0.5f},
            .translate = {8.0f, 8.0f, 0.5f},
         };
         a->set_viewport_states(a, 0, 1, &vp4);
         const struct pipe_framebuffer_state fb4 = {
            .width = 16, .height = 16, .layers = 1, .samples = 1,
            .nr_cbufs = 1,
            .cbufs[0] = {.texture = mip, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                         .level = 4},
         };
         a->set_framebuffer_state(a, &fb4);
         a->draw_vbo(a, &info, 0, NULL, &range, 1);

         fb_batch = agx_writer_get(ctx_a, mip_bo->handle);
         CHECK(fb_batch != NULL);
         CHECK(!fb_batch->native_rejected);
         CHECK(fb_batch->feedback & PIPE_CLEAR_COLOR0);
         CHECK(fb_batch->cdm.bo != NULL);
         CHECK(mr->bo == mip_bo);
         agx_build_bg_eot(fb_batch, true, false);
         CHECK(!fb_batch->native_rejected);

         const struct pipe_framebuffer_state no_fb = {0};
         a->set_framebuffer_state(a, &no_fb);
         a->set_sampler_views(a, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
         a->bind_sampler_states(a, MESA_SHADER_FRAGMENT, 0, 0, NULL);
         a->set_vertex_buffers(a, 0, NULL);
         a->bind_vs_state(a, NULL);
         a->bind_fs_state(a, NULL);
         a->bind_blend_state(a, NULL);
         a->bind_depth_stencil_alpha_state(a, NULL);
         a->bind_rasterizer_state(a, NULL);
         a->bind_vertex_elements_state(a, NULL);
         a->flush(a, NULL, 0);

         pipe_sampler_view_reference(&sv4, NULL);
         pipe_sampler_view_reference(&sv3, NULL);
         a->delete_sampler_state(a, samp_st);
         a->delete_rasterizer_state(a, rast_st);
         a->delete_depth_stencil_alpha_state(a, zsa_st);
         a->delete_blend_state(a, blend_st);
         a->delete_fs_state(a, fs);
         a->delete_vs_state(a, vs);
         a->delete_vertex_elements_state(a, velems);
         pipe_resource_reference(&vbo, NULL);
         pipe_resource_reference(&mip, NULL);
      }

      /* 4x MSAA RGBA8_UNORM pinned by cross_context_image, then rendered as
       * RGBA8_UINT (same channel class, but unsupported by compressed Gen10
       * MSAA PBE). Must decompress in place and keep the batch valid.
       * (G18G keeps MSAA colour uncompressed.)
       */
      if (agx_chip_g17_m5(dev->chip)) {
         const struct pipe_resource msaa_templ = {
            .target = PIPE_TEXTURE_2D,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
            .nr_samples = 4, .nr_storage_samples = 4,
            .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
         };
         struct pipe_resource *msaa = screen->resource_create(screen, &msaa_templ);
         CHECK(msaa != NULL);
         struct agx_resource *mrsrc = agx_resource(msaa);
         CHECK(mrsrc->layout.compressed);
         struct agx_bo *mbo = mrsrc->bo;

         const struct pipe_image_view mimg = {
            .resource = msaa,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .access = PIPE_IMAGE_ACCESS_WRITE,
            .shader_access = PIPE_IMAGE_ACCESS_WRITE,
         };
         b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 1, 0, &mimg);
         CHECK(mrsrc->bo == mbo);
         CHECK(agx_resource_decompresses_in_place(mrsrc));
         b->set_shader_images(b, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);

         const struct pipe_framebuffer_state mfb = {
            .width = 64, .height = 64, .layers = 1, .samples = 4,
            .nr_cbufs = 1,
            .cbufs[0] = {.texture = msaa, .format = PIPE_FORMAT_R8G8B8A8_UINT},
         };
         const union pipe_color_union clear = {.ui = {1, 2, 3, 4}};
         a->set_framebuffer_state(a, &mfb);
         a->clear(a, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &clear, 0, 0);
         struct agx_batch *mbatch = agx_writer_get(ctx_a, mbo->handle);
         CHECK(mbatch != NULL);
         CHECK(!mbatch->native_rejected);
         CHECK(mbatch->feedback & PIPE_CLEAR_COLOR0);
         CHECK(mrsrc->bo == mbo);
         agx_build_bg_eot(mbatch, true, false);
         CHECK(!mbatch->native_rejected);
         const struct pipe_framebuffer_state no_fb = {0};
         a->set_framebuffer_state(a, &no_fb);
         a->flush(a, NULL, 0);
         pipe_resource_reference(&msaa, NULL);
      }

      /* G18G shared GPU-tiled compressed imports:
       * - With DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES: decompress in place
       *   with dispatch->texture_state = true without swapping rsrc->bo.
       * - Without DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES: agx_decompress()
       *   must refuse reallocation (never tripping transition_resource()'s
       *   PIPE_BIND_SHARED assert) and agx_set_shader_images() must not assert.
       */
      if (agx_chip_is_agx3d(dev->chip)) {
         struct pipe_resource *res = screen->resource_create(screen, &templ);
         CHECK(res != NULL);
         struct agx_resource *rsrc = agx_resource(res);
         CHECK(rsrc->layout.compressed);
         struct agx_bo *orig_bo = rsrc->bo;
         rsrc->base.b.bind |= PIPE_BIND_SHARED;
         rsrc->base.is_shared = true;

         /* With G18_COMPUTE_RESOURCES: in-place decompress works on shared import. */
         CHECK(agx_resource_can_decompress_in_place(rsrc));
         CHECK(agx_resource_decompresses_in_place(rsrc));
         agx_decompress(ctx_a, rsrc, "G18G shared import decompress");
         CHECK(rsrc->bo == orig_bo);
         struct agx_batch *sbatch = agx_get_compute_batch(ctx_a);
         CHECK(sbatch != NULL);
         struct pipe_surface ssurf = {
            .texture = res,
            .format = templ.format,
            .level = 0,
            .first_layer = 0,
            .last_layer = 0,
         };
         agx_decompress_inplace(sbatch, &ssurf, "G18G shared import inplace");
         CHECK(!sbatch->native_rejected);
         CHECK(sbatch->cdm.bo != NULL);
         CHECK(sbatch->cdm_dispatch.size > 0);
         struct agx_cdm_dispatch *sd = util_dynarray_top_ptr(
            &sbatch->cdm_dispatch, struct agx_cdm_dispatch);
         CHECK(sd->texture_state);
         a->flush(a, NULL, 0);

         /* Without G18_COMPUTE_RESOURCES: refuse cleanly without asserting or swapping BO. */
         const uint64_t saved_features = dev->params.features;
         dev->params.features &= ~DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
         CHECK(!agx_resource_can_decompress_in_place(rsrc));
         CHECK(!agx_resource_decompresses_in_place(rsrc));
         CHECK(!agx_precomp_launchable(ctx_a, LIBAGX_AGX3_DECOMPRESS_0));
         agx_decompress(ctx_a, rsrc, "G18G pre-feature shared import");
         CHECK(rsrc->bo == orig_bo);
         const struct pipe_image_view simg = {
            .resource = res,
            .format = templ.format,
            .access = PIPE_IMAGE_ACCESS_WRITE,
            .shader_access = PIPE_IMAGE_ACCESS_WRITE,
         };
         a->set_shader_images(a, MESA_SHADER_COMPUTE, 0, 1, 0, &simg);
         CHECK(rsrc->bo == orig_bo);
         a->set_shader_images(a, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
         dev->params.features = saved_features;
         pipe_resource_reference(&res, NULL);
      }

      b->flush(b, NULL, 0);
      b->destroy(b);
   }

   a->destroy(a);
   agx_bo_cache_evict_all(dev);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };

   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);

   struct agx_device *dev = agx_device(screen);
   const bool is_gen9 =
      agx_chip_descriptor_generation(dev->chip) == AGX_DESCRIPTOR_GENERATION_9;

   check_fresh_shapes(screen, dev, is_gen9);

   if (is_gen9) {
      check_recycled_bo_metadata(screen, dev);
      check_fresh_bo_skips_body_zero(screen, dev);
      check_null_mmap_safety(screen, dev);

      struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
      CHECK(pipe != NULL);
      check_partial_fbo_and_invalidate(screen, pipe);
      check_discard_shadow_recycled_bo(screen, pipe);
      check_upload_compression_gate(screen, dev, pipe);
      pipe->destroy(pipe);
   }

   check_fresh_small_full_upload_in_place(screen, dev);

   if (agx_gallium_shared_compression_supported(
          agx_chip_descriptor_generation(dev->chip)) ||
       agx_gallium_shared_color_decompress_supported(dev->chip)) {
      check_cross_context_image_decompress(screen, dev);
   } else if (agx_chip_is_agx3d(dev->chip)) {
      /* Exercise both with and without DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES
       * regardless of whether the shim env enabled it by default. */
      const uint64_t saved_features = dev->params.features;
      dev->params.features |= DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
      check_cross_context_image_decompress(screen, dev);
      dev->params.features = saved_features;
   }

   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
