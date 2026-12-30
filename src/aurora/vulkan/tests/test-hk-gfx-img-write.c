/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Storage images that fragment shaders write: what descriptor sets and push
 * descriptors record of them, what a draw makes of that, and whether a compute
 * stream that touches none of a render's images waits for it.
 */
#include "../hk_cmd_draw.c"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "util/ralloc.h"

#define CHECK(x) do { ++checks; if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #x); exit(1); \
} } while (0)

static unsigned checks;

enum { A, B, C, D, E, NUM_IMAGES };

struct fixture {
   struct vk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_image image[NUM_IMAGES];
   struct hk_image_view view[NUM_IMAGES];
   uint64_t bloom[NUM_IMAGES];
   struct hk_descriptor_set_layout *layout;
   struct hk_api_shader *vs, *fs;
   void *mem;
};

enum { SAMPLED, STORAGE, STORAGE_CS, TEXEL, NUM_BINDINGS };

static const VkDescriptorType binding_types[NUM_BINDINGS] = {
   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
};

static VkDevice
device(struct fixture *f)
{
   return hk_device_to_handle(&f->dev);
}

static struct fixture *
fixture_new(enum agx_chip chip)
{
   void *mem = ralloc_context(NULL);
   struct fixture *f = rzalloc(mem, struct fixture);
   f->mem = mem;
   vk_object_base_init(NULL, &f->instance.base, VK_OBJECT_TYPE_INSTANCE);
   list_inithead(&f->instance.debug_utils.callbacks);
   list_inithead(&f->instance.debug_report.callbacks);
   f->pdev.vk.instance = &f->instance;
   f->pdev.dev.chip = chip;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   f->dev.load_hazard_frag = true;
   f->dev.image_va_alias_gen = 7;
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   simple_mtx_init(&f->dev.image_va_binds_lock, mtx_plain);
   u_rwlock_init(&f->dev.host_alias.patch_lock);
   u_rwlock_init(&f->dev.descriptor_buffers.lock);
   list_inithead(&f->dev.descriptor_buffers.list);
   vk_object_base_init(&f->dev.vk, &f->pool.vk.base,
                       VK_OBJECT_TYPE_COMMAND_POOL);
   f->pool.vk.alloc = f->dev.vk.alloc;
   list_inithead(&f->pool.free_cs);

   for (unsigned i = 0; i < NUM_IMAGES; ++i) {
      struct hk_image *img = &f->image[i];
      vk_object_base_init(&f->dev.vk, &img->vk.base, VK_OBJECT_TYPE_IMAGE);
      img->vk.image_type = VK_IMAGE_TYPE_2D;
      img->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img->vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      img->plane_count = 1;
      img->planes[0].addr = 0x30000000ull + 0x1000000ull * i;
      img->va_bind_tracked = true;
      struct hk_image_view *iv = &f->view[i];
      vk_object_base_init(&f->dev.vk, &iv->vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
      iv->vk.image = &img->vk;
      iv->vk.format = img->vk.format;
      iv->plane_count = 1;
      f->bloom[i] = hk_sync_image_bloom(img->planes[0].addr);
      for (unsigned j = 0; j < i; ++j)
         CHECK(!(f->bloom[i] & f->bloom[j]));
   }

   VkDescriptorSetLayoutBinding bindings[NUM_BINDINGS];
   for (unsigned i = 0; i < NUM_BINDINGS; ++i) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = binding_types[i],
         .descriptorCount = 1,
         .stageFlags = i == STORAGE_CS ? VK_SHADER_STAGE_COMPUTE_BIT
                       : i == SAMPLED  ? VK_SHADER_STAGE_FRAGMENT_BIT |
                                           VK_SHADER_STAGE_COMPUTE_BIT
                                       : VK_SHADER_STAGE_FRAGMENT_BIT,
      };
   }
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = NUM_BINDINGS,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout handle;
   CHECK(hk_CreateDescriptorSetLayout(device(f), &info, NULL, &handle) ==
         VK_SUCCESS);
   f->layout = hk_descriptor_set_layout_from_handle(handle);

   f->vs = rzalloc_size(mem, sizeof(struct hk_api_shader) +
                                HK_VS_VARIANTS * sizeof(struct hk_shader));
   f->vs->vk.stage = MESA_SHADER_VERTEX;
   f->vs->variants[HK_VS_VARIANT_HW].info.stage = MESA_SHADER_VERTEX;
   f->fs = rzalloc_size(mem, sizeof(struct hk_api_shader) +
                                sizeof(struct hk_shader));
   f->fs->vk.stage = MESA_SHADER_FRAGMENT;
   struct hk_shader *fs = hk_only_variant(f->fs);
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->info.writes_external_memory = true;
   fs->info.writes_optimal_images_only = true;
   fs->info.writes_img_dims = HK_IMG_DIM_2D;
   fs->info.img_write_sets_mask = BITFIELD_BIT(0);
   return f;
}

static void
fixture_free(struct fixture *f)
{
   vk_descriptor_set_layout_unref(&f->dev.vk, &f->layout->vk);
   ralloc_free(f->mem);
}

static struct hk_descriptor_set *
set_new(struct fixture *f)
{
   struct hk_descriptor_set *set = rzalloc(f->mem, struct hk_descriptor_set);
   vk_object_base_init(&f->dev.vk, &set->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set->layout = f->layout;
   set->size = 1024;
   set->mapped_ptr = rzalloc_size(f->mem, set->size);
   return set;
}

static VkWriteDescriptorSet
image_write(struct fixture *f, struct hk_descriptor_set *set, unsigned binding,
            unsigned image)
{
   VkDescriptorImageInfo *info = rzalloc(f->mem, VkDescriptorImageInfo);
   info->imageView = hk_image_view_to_handle(&f->view[image]);
   info->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   return (VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set ? hk_descriptor_set_to_handle(set) : VK_NULL_HANDLE,
      .dstBinding = binding,
      .descriptorCount = 1,
      .descriptorType = binding_types[binding],
      .pImageInfo = info,
   };
}

static void
set_image(struct fixture *f, struct hk_descriptor_set *set, unsigned binding,
          unsigned image)
{
   const VkWriteDescriptorSet w = image_write(f, set, binding, image);
   hk_UpdateDescriptorSets(device(f), 1, &w, 0, NULL);
}

static void
copy_binding(struct fixture *f, struct hk_descriptor_set *src,
             struct hk_descriptor_set *dst, unsigned binding)
{
   const VkCopyDescriptorSet copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(src),
      .srcBinding = binding,
      .dstSet = hk_descriptor_set_to_handle(dst),
      .dstBinding = binding,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(device(f), 0, NULL, 1, &copy);
}

static struct hk_cmd_buffer *
cmd_new(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = rzalloc(f->mem, struct hk_cmd_buffer);
   vk_object_base_init(&f->dev.vk, &cmd->vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = &f->pool.vk;
   list_inithead(&cmd->control_streams);
   util_dynarray_init(&cmd->sync_pass_records, cmd);
   hk_sync_reset(cmd);
   cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = f->vs;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs;
   return cmd;
}

static void
bind_gfx(struct hk_cmd_buffer *cmd, unsigned index,
         struct hk_descriptor_set *set)
{
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   desc->sets[index] = set;
   desc->bound_sets_mask |= BITFIELD_BIT(index);
   ++desc->non_dynbuf_generation;
}

static struct hk_cs *
stream(struct fixture *f, struct hk_cmd_buffer *cmd, bool compute)
{
   struct hk_cs *cs = rzalloc(f->mem, struct hk_cs);
   cs->cmd = cmd;
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   list_addtail(&cs->node, &cmd->control_streams);
   struct hk_cs *slot = cs;
   hk_sync_stream_created(cmd, cs, &slot, compute);
   return cs;
}

static struct hk_cs *
begin_pass(struct fixture *f, struct hk_cmd_buffer *cmd, unsigned att)
{
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = f->bloom[att];
   return stream(f, cmd, false);
}

/* What every draw does with the images and memory it uses. */
static void
draw(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_shader *vs = hk_bound_hw_vs(gfx), *fs = hk_bound_fs(cmd);
   hk_note_gfx_read_images(cmd, cs, vs, fs, false);
   cs->m5_shader_writes_memory |=
      vs->info.writes_external_memory || fs->info.writes_external_memory;
   hk_m5_note_render_resources(cmd, cs);
}

static void
test_descriptor_sets(enum agx_chip chip)
{
   struct fixture *f = fixture_new(chip);
   struct hk_descriptor_set *set = set_new(f);
   CHECK(!set->gfx_storage_img_bloom && !set->gfx_storage_img_unsafe);

   /* Neither an image only sampled nor one only compute can write counts. */
   set_image(f, set, SAMPLED, A);
   set_image(f, set, STORAGE_CS, C);
   CHECK(set->gfx_storage_img_bloom == 0 && !set->gfx_storage_img_unsafe);
   set_image(f, set, STORAGE, B);
   CHECK(set->gfx_storage_img_bloom == f->bloom[B]);
   CHECK(set->gfx_storage_img_alias_state == HK_VS_IMG_ALIAS_NONE);
   CHECK(!set->gfx_storage_img_unsafe);
   /* What was there before may be in use by a draw recorded already. */
   set_image(f, set, STORAGE, D);
   CHECK(set->gfx_storage_img_bloom == (f->bloom[B] | f->bloom[D]));

   struct hk_descriptor_set *copy = set_new(f);
   copy_binding(f, set, copy, SAMPLED);
   CHECK(copy->gfx_storage_img_bloom == 0 && !copy->gfx_storage_img_unsafe);
   copy_binding(f, set, copy, STORAGE);
   CHECK(copy->gfx_storage_img_bloom == set->gfx_storage_img_bloom);
   CHECK(!copy->gfx_storage_img_unsafe);

   /* An ALIAS_BIT image that overlaps nothing holds for this generation. */
   f->image[B].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   set = set_new(f);
   set_image(f, set, STORAGE, B);
   CHECK(set->gfx_storage_img_bloom == f->bloom[B]);
   CHECK(set->gfx_storage_img_alias_state == 8 && !set->gfx_storage_img_unsafe);
   copy = set_new(f);
   copy_binding(f, set, copy, STORAGE);
   CHECK(copy->gfx_storage_img_alias_state == 8);
   CHECK(copy->gfx_storage_img_bloom == f->bloom[B]);
   /* A sampled ALIAS_BIT image says nothing about the storage images. */
   set = set_new(f);
   set_image(f, set, SAMPLED, B);
   CHECK(set->gfx_storage_img_alias_state == HK_VS_IMG_ALIAS_NONE);
   /* Two generations in one set are no generation. */
   set = set_new(f);
   set_image(f, set, STORAGE, B);
   f->dev.image_va_alias_gen = 8;
   set_image(f, set, STORAGE, B);
   CHECK(set->gfx_storage_img_unsafe ||
         set->gfx_storage_img_alias_state == HK_VS_IMG_ALIAS_UNSAFE);
   f->dev.image_va_alias_gen = 7;

   for (unsigned i = 0; i < 6; ++i) {
      f->image[B].vk.create_flags = 0;
      f->image[C] = f->image[B];
      if (i == 0)
         f->image[C].has_va_alias = 1;
      else if (i == 1) {
         f->image[C].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         f->image[C].va_bind_tracked = false;
      } else if (i == 2)
         f->image[C].alias_fd = true;
      else if (i == 3)
         f->image[C].vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      else if (i == 4)
         f->image[C].vk.external_handle_types =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      else
         f->image[C].planes[0].addr = 0;
      set = set_new(f);
      set_image(f, set, STORAGE, C);
      CHECK(set->gfx_storage_img_unsafe);
      copy = set_new(f);
      copy_binding(f, set, copy, STORAGE);
      CHECK(copy->gfx_storage_img_unsafe);
   }

   /* A texel buffer names no image. */
   set = set_new(f);
   struct hk_buffer *buffer = rzalloc(f->mem, struct hk_buffer);
   vk_object_base_init(&f->dev.vk, &buffer->vk.base, VK_OBJECT_TYPE_BUFFER);
   struct hk_buffer_view *view = rzalloc(f->mem, struct hk_buffer_view);
   vk_object_base_init(&f->dev.vk, &view->vk.base, VK_OBJECT_TYPE_BUFFER_VIEW);
   view->vk.buffer = &buffer->vk;
   const VkBufferView bv = hk_buffer_view_to_handle(view);
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(set),
      .dstBinding = TEXEL,
      .descriptorCount = 1,
      .descriptorType = binding_types[TEXEL],
      .pTexelBufferView = &bv,
   };
   hk_UpdateDescriptorSets(device(f), 1, &w, 0, NULL);
   CHECK(set->gfx_storage_img_unsafe);
   fixture_free(f);
}

static void
test_push_descriptors(enum agx_chip chip)
{
   struct fixture *f = fixture_new(chip);
   struct hk_push_descriptor_set *push =
      rzalloc(f->mem, struct hk_push_descriptor_set);
   VkWriteDescriptorSet w[NUM_BINDINGS] = {
      image_write(f, NULL, SAMPLED, A),
      image_write(f, NULL, STORAGE, B),
      image_write(f, NULL, STORAGE_CS, C),
   };
   CHECK(hk_push_descriptor_set_update(push, f->layout, 3, w));
   CHECK(push->gfx_storage_img_bloom == f->bloom[B]);
   CHECK(!push->gfx_storage_img_unsafe);
   CHECK(push->gfx_storage_img_alias_state == HK_VS_IMG_ALIAS_NONE);

   /* A partial push keeps what the rest of the set may still hold. */
   w[1] = image_write(f, NULL, STORAGE, D);
   CHECK(hk_push_descriptor_set_update(push, f->layout, 1, &w[1]));
   CHECK((push->gfx_storage_img_bloom & f->bloom[D]) &&
         !push->gfx_storage_img_unsafe);

   f->image[B].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   push = rzalloc(f->mem, struct hk_push_descriptor_set);
   w[1] = image_write(f, NULL, STORAGE, B);
   CHECK(hk_push_descriptor_set_update(push, f->layout, 1, &w[1]));
   CHECK(push->gfx_storage_img_alias_state == 8);
   CHECK(push->gfx_storage_img_bloom == f->bloom[B]);

   f->image[B].has_va_alias = 1;
   push = rzalloc(f->mem, struct hk_push_descriptor_set);
   CHECK(hk_push_descriptor_set_update(push, f->layout, 1, &w[1]));
   CHECK(push->gfx_storage_img_unsafe);
   /* And the mark stays until every binding is written again. */
   w[0] = image_write(f, NULL, SAMPLED, A);
   CHECK(hk_push_descriptor_set_update(push, f->layout, 1, &w[0]));
   CHECK(push->gfx_storage_img_unsafe);

   /* Draws find the images in the push set. */
   f->image[B].has_va_alias = 0;
   push = rzalloc(f->mem, struct hk_push_descriptor_set);
   CHECK(hk_push_descriptor_set_update(push, f->layout, 1, &w[1]));
   struct hk_cmd_buffer *cmd = cmd_new(f);
   cmd->state.gfx.descriptors.push[0] = push;
   cmd->state.gfx.descriptors.push_active = BITFIELD_BIT(0);
   const struct hk_shader *fs = hk_bound_fs(cmd);
   CHECK(hk_gfx_fs_image_write_bloom(cmd, fs) == f->bloom[B]);
   CHECK(cmd->sync.used_alias_att_bloom && cmd->sync.alias_att_bloom_gen == 7);
   f->dev.image_va_alias_gen = 8;
   CHECK(hk_gfx_fs_image_write_bloom(cmd, fs) == UINT64_MAX);
   cmd->state.gfx.descriptors.push[0] = NULL;
   CHECK(hk_gfx_fs_image_write_bloom(cmd, fs) == UINT64_MAX);
   fixture_free(f);
}

/* A push that replaces all of a mutable binding leaves nothing of what it
 * held; one that replaces a part, or names no descriptors, leaves it all. */
static void
test_push_mutable(enum agx_chip chip)
{
   struct fixture *f = fixture_new(chip);
   static const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   };
   const VkMutableDescriptorTypeListEXT list = {
      .descriptorTypeCount = ARRAY_SIZE(types),
      .pDescriptorTypes = types,
   };
   const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = 1,
      .pMutableDescriptorTypeLists = &list,
   };
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
      .descriptorCount = 2,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &mutable_info,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout handle;
   CHECK(hk_CreateDescriptorSetLayout(device(f), &info, NULL, &handle) ==
         VK_SUCCESS);
   struct hk_descriptor_set_layout *layout =
      hk_descriptor_set_layout_from_handle(handle);

   const VkDescriptorImageInfo images[] = {
      {.imageView = hk_image_view_to_handle(&f->view[B])},
      {.imageView = hk_image_view_to_handle(&f->view[C])},
      {.imageView = hk_image_view_to_handle(&f->view[D])},
   };
   struct hk_buffer *buffer = rzalloc(f->mem, struct hk_buffer);
   vk_object_base_init(&f->dev.vk, &buffer->vk.base, VK_OBJECT_TYPE_BUFFER);
   buffer->vk.device_address = 0x40000000;
   buffer->vk.size = 256;
   const VkDescriptorBufferInfo buffers[] = {
      {.buffer = hk_buffer_to_handle(buffer), .range = 256},
      {.buffer = hk_buffer_to_handle(buffer), .range = 256},
   };
   VkWriteDescriptorSet stores = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = images,
   };
   VkWriteDescriptorSet ubos = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = buffers,
   };
   const uint64_t both = f->bloom[B] | f->bloom[C];
   struct hk_push_descriptor_set *push =
      rzalloc(f->mem, struct hk_push_descriptor_set);
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &stores));
   CHECK(push->gfx_storage_img_bloom == both && !push->gfx_storage_img_unsafe);
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &ubos));
   CHECK(push->gfx_storage_img_bloom == both);
   ubos.descriptorCount = 2;
   ubos.pBufferInfo = NULL;
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &ubos));
   CHECK(push->gfx_storage_img_bloom == both);
   ubos.pBufferInfo = buffers;
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &ubos));
   CHECK(push->gfx_storage_img_bloom == 0 && !push->gfx_storage_img_unsafe);

   /* What replaces it counts, and an unknown image goes with the rest. */
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &stores));
   stores.pImageInfo = &images[1];
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &stores));
   CHECK(push->gfx_storage_img_bloom == (f->bloom[C] | f->bloom[D]));
   f->image[D].has_va_alias = 1;
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &stores));
   CHECK(push->gfx_storage_img_unsafe);
   stores.descriptorCount = 1;
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &stores));
   CHECK(push->gfx_storage_img_unsafe);
   CHECK(hk_push_descriptor_set_update(push, layout, 1, &ubos));
   CHECK(push->gfx_storage_img_bloom == 0 && !push->gfx_storage_img_unsafe);
   vk_descriptor_set_layout_unref(&f->dev.vk, &layout->vk);
   fixture_free(f);
}

static void
test_shader_writes(enum agx_chip chip)
{
   struct fixture *f = fixture_new(chip);
   struct hk_descriptor_set *set = set_new(f), *other = set_new(f);
   set_image(f, set, STORAGE, B);
   set_image(f, other, STORAGE, C);
   struct hk_shader *fs = hk_only_variant(f->fs);
   const struct hk_shader_info info = fs->info;

   for (unsigned i = 0; i < 16; ++i) {
      struct hk_cmd_buffer *cmd = cmd_new(f);
      struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
      bind_gfx(cmd, 0, set);
      bind_gfx(cmd, 1, other);
      fs->info = info;
      uint64_t want = UINT64_MAX;
      struct hk_descriptor_set_layout uab = *f->layout;
      struct hk_descriptor_set tmp = *set;
      switch (i) {
      case 0: want = f->bloom[B]; break;
      case 1:
         fs->info.img_write_sets_mask = BITFIELD_BIT(1);
         want = f->bloom[C];
         break;
      case 2:
         fs->info.img_write_sets_mask = BITFIELD_MASK(2);
         want = f->bloom[B] | f->bloom[C];
         break;
      case 3: /* Sets not known: all of them. */
         fs->info.img_write_sets_mask = 0;
         want = f->bloom[B] | f->bloom[C];
         break;
      case 4: fs->info.writes_optimal_images_only = false; break;
      case 5: fs->info.writes_img_dims = 0; break;
      case 6: fs->info.writes_texel_buffers = true; break;
      case 7: cmd->in_meta = true; break;
      case 8: cmd->state.generated.active = true; break;
      case 9: desc->buffer_active = 1; break;
      case 10: fs->info.img_write_sets_mask = BITFIELD_BIT(2); break;
      case 11: /* The set the shader writes through holds no image. */
         tmp.gfx_storage_img_bloom = 0;
         desc->sets[0] = &tmp;
         break;
      case 12:
         uab.has_uab_gfx_images = true;
         tmp.layout = &uab;
         desc->sets[0] = &tmp;
         break;
      case 13:
         tmp.gfx_storage_img_unsafe = true;
         desc->sets[0] = &tmp;
         break;
      case 14: /* Written for an earlier generation. */
         tmp.gfx_storage_img_alias_state = 7;
         desc->sets[0] = &tmp;
         break;
      case 15: desc->sets[0] = NULL; break;
      }
      const uint64_t got = hk_gfx_fs_image_write_bloom(cmd, fs);
      if (got != want)
         fprintf(stderr, "case %u: %" PRIx64 " not %" PRIx64 "\n", i, got,
                 want);
      CHECK(got == want);
   }
   fs->info = info;
   fixture_free(f);
}

static void
test_draws(enum agx_chip chip)
{
   struct fixture *f = fixture_new(chip);
   struct hk_descriptor_set *set_b = set_new(f), *set_c = set_new(f);
   set_image(f, set_b, STORAGE, B);
   set_image(f, set_c, STORAGE, C);
   struct hk_shader *fs = hk_only_variant(f->fs);
   struct hk_shader *vs = &f->vs->variants[HK_VS_VARIANT_HW];

   for (unsigned i = 0; i < 9; ++i) {
      struct hk_cmd_buffer *cmd = cmd_new(f);
      struct hk_cs *cs = begin_pass(f, cmd, A);
      CHECK(cs->sync.gfx_img_write_bloom == 0);
      CHECK(!(cs->sync.kind & HK_SYNC_GFX_MEM));
      uint64_t want = f->bloom[B] | f->bloom[C];

      /* A draw without stores, one with, one without, one with another set. */
      fs->info.writes_external_memory = false;
      draw(cmd, cs);
      CHECK(cs->sync.gfx_img_write_bloom == 0);
      CHECK(!(cs->sync.kind & HK_SYNC_GFX_MEM));
      fs->info.writes_external_memory = true;
      if (i == 1) {
         /* Memory another path wrote, before anything was known. */
         hk_sync_note_memory_write(cmd, cs);
         want = UINT64_MAX;
      }
      bind_gfx(cmd, 0, set_b);
      draw(cmd, cs);
      CHECK(cs->sync.kind & HK_SYNC_GFX_MEM);
      CHECK(cs->sync.gfx_img_write_bloom ==
            (i == 1 ? UINT64_MAX : f->bloom[B]));
      fs->info.writes_external_memory = false;
      draw(cmd, cs);
      CHECK(cs->sync.gfx_img_write_bloom ==
            (i == 1 ? UINT64_MAX : f->bloom[B]));
      fs->info.writes_external_memory = true;
      if (i == 2) {
         hk_sync_note_memory_write(cmd, cs);
         want = UINT64_MAX;
      }
      bind_gfx(cmd, 0, set_c);
      draw(cmd, cs);

      /* Everything a draw can do that is not an image write. */
      if (i == 3) {
         vs->info.writes_external_memory = true;
      } else if (i == 4) {
         cmd->state.gfx.xfb_enabled = true;
      } else if (i == 5) {
         cmd->state.gfx.render.m5_attachments_reach_memory = true;
      } else if (i == 6) {
         fs->info.writes_optimal_images_only = false;
      } else if (i == 7) {
         cmd->in_meta = true;
      }
      if (i >= 3 && i < 8)
         want = UINT64_MAX;
      draw(cmd, cs);
      vs->info.writes_external_memory = false;
      fs->info.writes_optimal_images_only = true;
      if (hk_sync_gfx_img_writes(&cs->sync) != want)
         fprintf(stderr, "chip %u case %u: %" PRIx64 " not %" PRIx64 "\n",
                 chip, i, cs->sync.gfx_img_write_bloom, want);
      CHECK(hk_sync_gfx_img_writes(&cs->sync) == want);
      /* Nothing makes it known again. */
      if (want == UINT64_MAX) {
         cmd->in_meta = false;
         cmd->state.gfx.xfb_enabled = false;
         cmd->state.gfx.render.m5_attachments_reach_memory = false;
         draw(cmd, cs);
         CHECK(cs->sync.gfx_img_write_bloom == UINT64_MAX);
      }
   }

   /* A shader that samples through a set that is not bound (1), bound without
    * any image on record (2), or neither, next to one that has some. */
   fs->info.writes_external_memory = false;
   fs->info.reads_images = true;
   struct hk_descriptor_set *set_d = set_new(f);
   set_image(f, set_d, SAMPLED, D);
   for (unsigned i = 0; i < 3; ++i) {
      for (unsigned with = 0; with < 2; ++with) {
         struct hk_cmd_buffer *cmd = cmd_new(f);
         struct hk_cs *cs = begin_pass(f, cmd, A);
         fs->info.img_read_sets_mask =
            (with ? BITFIELD_BIT(0) : 0) | BITFIELD_BIT(1);
         bind_gfx(cmd, 0, set_d);
         if (i != 1)
            bind_gfx(cmd, 1, i == 2 ? set_new(f) : set_d);
         draw(cmd, cs);
         CHECK(cs->sync.gfx_img_write_bloom == (i ? UINT64_MAX : 0));
         if (with || !i)
            CHECK(cs->sync.read_img_bloom == f->bloom[D]);
      }
   }
   fixture_free(f);
}

/* A buffer or non-ALIAS_BIT image bound over a previously tracked image whose
 * descriptors have no generation. */
static void
test_late_buffer(enum agx_chip chip)
{
   for (unsigned i = 0; i < 9; ++i) {
      struct fixture *f = fixture_new(chip);
      struct hk_device_memory *mem = rzalloc(f->mem, struct hk_device_memory);
      for (unsigned j = 0; j < 2; ++j) {
         f->image[j].planes[0].mem = mem;
         f->image[j].planes[0].bo_offset_B = j * 0x10000;
         f->image[j].planes[0].layout.size_B = 0x10000;
      }
      f->image[A].vk.create_flags =
         (i == 1 || i == 6) ? VK_IMAGE_CREATE_ALIAS_BIT : 0;
      hk_sync_note_image_bind(&f->dev, &f->image[A], mem);
      const uint64_t gen = f->dev.image_va_alias_gen;
      CHECK(!f->dev.had_late_buffer_image_alias);
      CHECK(!f->dev.had_late_non_alias_image_alias);
      struct hk_buffer *buf = rzalloc(f->mem, struct hk_buffer);
      buf->vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf->vk.size = 0x1000;
      bool want_buf = false;
      bool want_non_alias = false;
      if (i < 2) {
         /* Both non-ALIAS_BIT and ALIAS_BIT tracked images must raise
          * had_late_buffer_image_alias when a buffer aliases them, because
          * compute_render_images() caches tracked_alias_mask while
          * has_buf_va_alias == 0. */
         hk_sync_note_buffer_va_bind(&f->dev, buf, mem, 0);
         want_buf = true;
         CHECK(f->dev.image_va_alias_gen != gen);
         CHECK(f->image[A].has_va_alias);
         CHECK(f->image[A].has_buf_va_alias);
      } else if (i == 2) {
         hk_sync_note_buffer_va_bind(&f->dev, buf, mem, 0x20000);
         CHECK(!f->image[A].has_va_alias);
      } else if (i == 3) {
         /* A buffer whose range is not known may be anywhere. */
         buf->vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
         hk_sync_note_buffer_va_bind(&f->dev, buf, mem, 0x20000);
         want_buf = true;
      } else if (i == 4) {
         hk_sync_note_memory_va_alias_all_ex(&f->dev, mem, true);
         want_buf = true;
      } else if (i == 5) {
         /* Buffer first: the image starts out with an alias, and so do its
          * descriptors. */
         hk_sync_note_buffer_va_bind(&f->dev, buf, mem, 0x10000);
         hk_sync_note_image_bind(&f->dev, &f->image[B], mem);
         CHECK(f->image[B].has_va_alias && !f->image[A].has_va_alias);
         CHECK(f->image[B].has_buf_va_alias && !f->image[A].has_buf_va_alias);
         struct hk_descriptor_set *set = set_new(f);
         set_image(f, set, STORAGE, B);
         CHECK(set->gfx_storage_img_unsafe);
      } else if (i == 6) {
         /* ALIAS_BIT image already aliased by another ALIAS_BIT image
          * (has_va_alias == 1, has_buf_va_alias == 0) must still raise
          * had_late_buffer_image_alias when a buffer later overlaps it. */
         f->image[B].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         f->image[B].planes[0].bo_offset_B = 0;
         hk_sync_note_image_bind(&f->dev, &f->image[B], mem);
         CHECK(f->image[A].has_va_alias && !f->image[A].has_buf_va_alias);
         CHECK(!f->dev.had_late_buffer_image_alias);
         CHECK(!f->dev.had_late_non_alias_image_alias);
         hk_sync_note_buffer_va_bind(&f->dev, buf, mem, 0);
         CHECK(f->image[A].has_buf_va_alias);
         want_buf = true;
      } else if (i == 7) {
         /* Non-ALIAS_BIT image overlapped by a second image flips
          * has_va_alias 0 -> 1 and must set had_late_non_alias_image_alias. */
         f->image[B].planes[0].bo_offset_B = 0;
         hk_sync_note_image_bind(&f->dev, &f->image[B], mem);
         CHECK(f->image[A].has_va_alias && !f->image[A].has_buf_va_alias);
         want_non_alias = true;
      } else {
         /* Ineligible image on same memory poisons non-ALIAS_BIT tracked image
          * and must set had_late_non_alias_image_alias. */
         f->image[B].vk.tiling = VK_IMAGE_TILING_LINEAR;
         hk_sync_note_image_bind(&f->dev, &f->image[B], mem);
         CHECK(f->image[A].has_va_alias);
         want_non_alias = true;
      }
      CHECK(f->dev.had_late_buffer_image_alias == want_buf);
      CHECK(f->dev.had_late_non_alias_image_alias == want_non_alias);
      fixture_free(f);
   }
}

/* Tracked image-only VA alias disjointness and 2D/non-2D dimension-bucketed
 * blooms strictly for compute_render_images(). */
static void
test_tracked_alias_and_dim_split(enum agx_chip chip)
{
   enum {
      TRACKED_ALIAS_2D_SKIP,
      STORAGE_ONLY_TRACKED_ALIAS_SKIP,
      NEG_BUF_VA_ALIAS,
      NEG_LATE_BUF_ON_ALIAS_BIT,
      NEG_LATE_NON_ALIAS_IMG,
      NEG_CS_ALIASED_IMG,
      SHARED_SET_2D_VS_3D_SKIP,
      SHARED_SET_3D_VS_3D_CONFLICT,
      SHARED_SET_READ_DISJOINT_3D_SKIP,
      SHARED_SET_READ_STORAGE_3D_CONFLICT,
      SHARED_SET_2D_VIEW_OF_3D_CONFLICT,
      CROSS_DIM_COLLISION_SKIP,
      CROSS_DIM_COLLISION_WITH_TYPE_ALIAS_BLOCK,
      NUM_CASES,
   };

   for (unsigned c = 0; c < NUM_CASES; ++c) {
      struct fixture *f = fixture_new(chip);

      /* Shared VK_SHADER_STAGE_ALL layout with 2 sampled + 2 storage slots. */
      const VkDescriptorSetLayoutBinding sbindings[2] = {
         {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = 2,
            .stageFlags = VK_SHADER_STAGE_ALL,
         },
         {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 2,
            .stageFlags = VK_SHADER_STAGE_ALL,
         },
      };
      const VkDescriptorSetLayoutCreateInfo linfo = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = sbindings,
      };
      VkDescriptorSetLayout shandle;
      CHECK(hk_CreateDescriptorSetLayout(device(f), &linfo, NULL, &shandle) ==
            VK_SUCCESS);
      struct hk_descriptor_set_layout *slayout =
         hk_descriptor_set_layout_from_handle(shandle);

      /* Configure image types and alias states:
       * A, B, D: 2D images (graphics)
       * C, E: 3D images (compute / disjoint 3D atlas) */
      f->image[C].vk.image_type = VK_IMAGE_TYPE_3D;
      f->view[C].vk.view_type = VK_IMAGE_VIEW_TYPE_3D;
      f->image[E].vk.image_type = VK_IMAGE_TYPE_3D;
      f->view[E].vk.view_type = VK_IMAGE_VIEW_TYPE_3D;
      f->view[A].vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      f->view[B].vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      f->view[D].vk.view_type = VK_IMAGE_VIEW_TYPE_2D;

      if (c == CROSS_DIM_COLLISION_SKIP ||
          c == CROSS_DIM_COLLISION_WITH_TYPE_ALIAS_BLOCK) {
         /* Force 3D image E to hash to the exact same bloom bit as 2D att A. */
         uint64_t addr = 0x50000000ull;
         while (hk_sync_image_bloom(addr) != f->bloom[A])
            addr += 0x10000ull;
         f->image[E].planes[0].addr = addr;
         f->bloom[E] = hk_sync_image_bloom(addr);
         CHECK(f->bloom[E] == f->bloom[A]);
      }

      if (c == TRACKED_ALIAS_2D_SKIP || c == STORAGE_ONLY_TRACKED_ALIAS_SKIP ||
          c == NEG_BUF_VA_ALIAS || c == NEG_LATE_BUF_ON_ALIAS_BIT ||
          c == NEG_LATE_NON_ALIAS_IMG || c == SHARED_SET_2D_VS_3D_SKIP ||
          c == SHARED_SET_READ_DISJOINT_3D_SKIP) {
         /* Tracked intra-device 2D TexturePool alias (has_va_alias=1,
          * va_bind_tracked=1, has_buf_va_alias=0). */
         f->image[A].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         f->image[A].has_va_alias = 1;
         f->image[B].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         f->image[B].has_va_alias = 1;
         f->image[D].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         f->image[D].has_va_alias = 1;
      }
      if (c == NEG_BUF_VA_ALIAS)
         f->image[B].has_buf_va_alias = 1;
      if (c == NEG_CS_ALIASED_IMG)
         f->image[E].has_va_alias = 1;
      if (c == SHARED_SET_2D_VIEW_OF_3D_CONFLICT)
         f->view[E].vk.view_type = VK_IMAGE_VIEW_TYPE_2D;

      struct hk_descriptor_set *shared =
         rzalloc(f->mem, struct hk_descriptor_set);
      vk_object_base_init(&f->dev.vk, &shared->base,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
      shared->layout = slayout;
      shared->size = 2048;
      shared->mapped_ptr = rzalloc_size(f->mem, shared->size);

      const VkDescriptorImageInfo sampled_infos[2] = {
         {.imageView = hk_image_view_to_handle(&f->view[D]),
          .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
         {.imageView = hk_image_view_to_handle(
             &f->view[c == SHARED_SET_2D_VIEW_OF_3D_CONFLICT ? E : C]),
          .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      };
      const VkDescriptorImageInfo storage_infos[2] = {
         {.imageView = hk_image_view_to_handle(&f->view[B]),
          .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
         {.imageView = hk_image_view_to_handle(&f->view[E]),
          .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
      };
      const VkWriteDescriptorSet writes[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = hk_descriptor_set_to_handle(shared),
            .dstBinding = 0,
            .descriptorCount = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = sampled_infos,
         },
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = hk_descriptor_set_to_handle(shared),
            .dstBinding = 1,
            .descriptorCount = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = storage_infos,
         },
      };
      hk_UpdateDescriptorSets(device(f), 2, writes, 0, NULL);

      struct hk_cmd_buffer *cmd = cmd_new(f);
      struct hk_shader *fs = hk_only_variant(f->fs);
      fs->info.reads_images = true;
      fs->info.reads_storage_images =
         c == SHARED_SET_READ_STORAGE_3D_CONFLICT;
      fs->info.reads_img_dims =
         (c == SHARED_SET_READ_DISJOINT_3D_SKIP ||
          c == SHARED_SET_READ_STORAGE_3D_CONFLICT)
            ? (HK_IMG_DIM_2D | HK_IMG_DIM_3D)
            : HK_IMG_DIM_2D;
      fs->info.writes_img_dims =
         c == SHARED_SET_3D_VS_3D_CONFLICT ? HK_IMG_DIM_3D : HK_IMG_DIM_2D;
      fs->info.img_read_sets_mask = BITFIELD_BIT(0);
      fs->info.img_write_sets_mask = BITFIELD_BIT(0);
      fs->info.writes_optimal_images_only = true;
      bind_gfx(cmd, 0, shared);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom = 0;
      cmd->state.gfx.render.att_img_dims = 0;
      cmd->state.gfx.render.att_dim = (struct hk_sync_img_dim_bloom){0};
      cmd->state.gfx.render.att_dim_valid = true;
      if (c != STORAGE_ONLY_TRACKED_ALIAS_SKIP)
         hk_render_note_att_image(cmd, &cmd->state.gfx.render, &f->image[A].vk);
      struct hk_cs *r = stream(f, cmd, false);
      draw(cmd, r);
      hk_sync_end_rendering(cmd, false);

      if (c == TRACKED_ALIAS_2D_SKIP) {
         /* Legacy blooms stay UINT64_MAX (zero blast radius outside
          * compute_render_images()), while dim blooms track disjointness. */
         CHECK(r->sync.att_bloom == UINT64_MAX);
         CHECK(r->sync.gfx_img_write_bloom == UINT64_MAX);
         CHECK(r->sync.read_img_bloom == UINT64_MAX);
         CHECK(!r->sync.att_dim.unsafe && r->sync.att_dim.tracked_alias);
         CHECK(!r->sync.gfx_img_write_dim.unsafe &&
               r->sync.gfx_img_write_dim.tracked_alias);
         CHECK(!r->sync.read_img_dim.unsafe &&
               r->sync.read_img_dim.tracked_alias);
      }

      const VkMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask =
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &barrier,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);

      struct hk_shader cs_shader = {
         .info = {
            .stage = MESA_SHADER_COMPUTE,
            .reads_images = true,
            .writes_images = true,
            .writes_optimal_images_only = true,
            .reads_img_dims = HK_IMG_DIM_3D,
            .writes_img_dims = HK_IMG_DIM_3D,
            .img_read_sets_mask = BITFIELD_BIT(0),
            .img_write_sets_mask = BITFIELD_BIT(0),
         },
      };
      cmd->state.cs.descriptors.sets[0] = shared;
      cmd->state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      struct hk_cs *cs = stream(f, cmd, true);
      cs->stats.cmds = 1;
      cs->sync.cdm_pure_opt_img_cmds = cs->sync.cdm_img_access_cmds = 1;
      cs->sync.cdm_write_img_dims = HK_IMG_DIM_3D;
      uint64_t acc_dim[HK_SYNC_IMG_BUCKETS] = {0, 0};
      uint64_t wr_dim[HK_SYNC_IMG_BUCKETS] = {0, 0};
      const bool dim_ok = hk_cs_compute_image_blooms_dim(
         cmd, &cs_shader, true, true, acc_dim, wr_dim);
      if (dim_ok && (wr_dim[0] | wr_dim[1])) {
         cs->sync.cdm_img_dim_cmds = 1;
         cs->sync.cdm_write_img_dim[0] = wr_dim[0];
         cs->sync.cdm_write_img_dim[1] = wr_dim[1];
         cs->sync.cdm_access_img_dim[0] = acc_dim[0];
         cs->sync.cdm_access_img_dim[1] = acc_dim[1];
      } else {
         cs->sync.cdm_img_dim_poisoned = true;
      }

      if (c == NEG_LATE_BUF_ON_ALIAS_BIT) {
         struct hk_device_memory *mem =
            rzalloc(f->mem, struct hk_device_memory);
         struct hk_image extra = f->image[A];
         extra.has_va_alias = 0;
         extra.has_buf_va_alias = 0;
         extra.planes[0].mem = mem;
         extra.planes[0].bo_offset_B = 0;
         extra.planes[0].layout.size_B = 0x10000;
         hk_sync_note_image_bind(&f->dev, &extra, mem);
         struct hk_buffer *buf = rzalloc(f->mem, struct hk_buffer);
         buf->vk.base.type = VK_OBJECT_TYPE_BUFFER;
         buf->vk.size = 0x1000;
         hk_sync_note_buffer_va_bind(&f->dev, buf, mem, 0);
         CHECK(f->dev.had_late_buffer_image_alias);
      } else if (c == NEG_LATE_NON_ALIAS_IMG) {
         struct hk_device_memory *mem =
            rzalloc(f->mem, struct hk_device_memory);
         struct hk_image i0 = f->image[C], i1 = f->image[C];
         i0.vk.create_flags = 0;
         i1.vk.create_flags = 0;
         i0.planes[0].mem = i1.planes[0].mem = mem;
         i0.planes[0].bo_offset_B = i1.planes[0].bo_offset_B = 0;
         i0.planes[0].layout.size_B = i1.planes[0].layout.size_B = 0x10000;
         hk_sync_note_image_bind(&f->dev, &i0, mem);
         hk_sync_note_image_bind(&f->dev, &i1, mem);
         CHECK(f->dev.had_late_non_alias_image_alias);
      } else if (c == CROSS_DIM_COLLISION_WITH_TYPE_ALIAS_BLOCK) {
         f->dev.had_cross_type_image_alias = 1;
      }

      struct hk_queue *q = rzalloc(f->mem, struct hk_queue);
      q->sync.exact_prior = true;
      q->sync.compute_ta_barriers = true;
      q->sync.load_hazard_frag = true;
      q->drm.timeline_value = 1;
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, NULL));

      const bool want_skip = c == TRACKED_ALIAS_2D_SKIP ||
                             c == STORAGE_ONLY_TRACKED_ALIAS_SKIP ||
                             c == SHARED_SET_2D_VS_3D_SKIP ||
                             c == SHARED_SET_READ_DISJOINT_3D_SKIP ||
                             c == CROSS_DIM_COLLISION_SKIP;
      const uint16_t wait = cs->sync.resolved.barrier[HK_SYNC_VDM];
      if ((wait == DRM_ASAHI_BARRIER_NONE) != want_skip)
         fprintf(stderr, "chip %u dim/alias case %u: wait %u (want_skip=%d)\n",
                 chip, c, wait, want_skip);
      CHECK(wait == (want_skip ? DRM_ASAHI_BARRIER_NONE : 1));

      vk_descriptor_set_layout_unref(&f->dev.vk, &slayout->vk);
      fixture_free(f);
   }
}

/* Draws, a barrier over everything and a dispatch through to submission. */
static void
test_submit(enum agx_chip chip)
{
   enum { DISJOINT, ALIAS_BIT, RAW, WAW, WAR, ATTACHMENT, STALE, STALE_GEN,
          LATE_BUFFER, UNKNOWN, NUM_CASES };
   for (unsigned i = 0; i < NUM_CASES; ++i) {
      struct fixture *f = fixture_new(chip);
      if (i == ALIAS_BIT || i == STALE)
         f->image[B].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      struct hk_descriptor_set *gfx = set_new(f), *cs_set = set_new(f);
      set_image(f, gfx, SAMPLED, D);
      set_image(f, gfx, STORAGE, B);
      set_image(f, cs_set, SAMPLED, i == RAW ? B : i == ATTACHMENT ? A : C);
      set_image(f, cs_set, STORAGE_CS, i == WAW ? B : i == WAR ? D : E);

      struct hk_cmd_buffer *cmd = cmd_new(f);
      struct hk_shader *fs = hk_only_variant(f->fs);
      fs->info.reads_images = true;
      fs->info.img_read_sets_mask = BITFIELD_BIT(0);
      fs->info.writes_optimal_images_only = i != UNKNOWN;
      bind_gfx(cmd, 0, gfx);
      struct hk_cs *r = begin_pass(f, cmd, A);
      draw(cmd, r);
      draw(cmd, r);
      hk_sync_end_rendering(cmd, false);
      CHECK(r->sync.read_img_bloom == (f->bloom[D] | f->bloom[B]) ||
            r->sync.read_img_bloom == f->bloom[D]);

      const VkMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask =
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &barrier,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);

      struct hk_shader shader = {.info.stage = MESA_SHADER_COMPUTE};
      cmd->state.cs.descriptors.sets[0] = cs_set;
      cmd->state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      struct hk_cs *c = stream(f, cmd, true);
      c->stats.cmds = 1;
      c->sync.cdm_pure_opt_img_cmds = c->sync.cdm_img_access_cmds = 1;
      c->sync.cdm_write_img_dims = HK_IMG_DIM_2D;
      hk_cs_compute_image_blooms(cmd, &shader, NULL, true, true,
                                 &c->sync.cdm_img_access_bloom,
                                 &c->sync.cdm_write_img_bloom);
      CHECK(c->sync.cdm_write_img_bloom != UINT64_MAX);
      if (i == STALE || i == STALE_GEN)
         __atomic_add_fetch(&f->dev.image_va_alias_gen, 1, __ATOMIC_SEQ_CST);
      else if (i == LATE_BUFFER)
         f->dev.had_late_buffer_image_alias = 1;

      struct hk_queue *q = rzalloc(f->mem, struct hk_queue);
      q->sync.exact_prior = true;
      q->sync.compute_ta_barriers = true;
      q->sync.load_hazard_frag = true;
      q->drm.timeline_value = 1;
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, NULL));
      /* Without ALIAS_BIT images the generation does not matter: a buffer
       * bound over them raises the flag, an image bound over them is itself
       * unknown wherever it is used. */
      const bool skip = i == DISJOINT || i == ALIAS_BIT || i == STALE_GEN;
      const uint16_t wait = c->sync.resolved.barrier[HK_SYNC_VDM];
      if ((wait == DRM_ASAHI_BARRIER_NONE) != skip)
         fprintf(stderr, "chip %u case %u: wait %u\n", chip, i, wait);
      CHECK(wait == (skip ? DRM_ASAHI_BARRIER_NONE : 1));
      fixture_free(f);
   }
}

int
main(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      test_descriptor_sets(chips[i]);
      test_push_descriptors(chips[i]);
      test_push_mutable(chips[i]);
      test_shader_writes(chips[i]);
      test_draws(chips[i]);
      test_late_buffer(chips[i]);
      test_tracked_alias_and_dim_split(chips[i]);
      test_submit(chips[i]);
   }
   printf("%u checks passed\n", checks);
   return 0;
}
