/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Mutable images that start out compressed (hk_agx3b_storage_decomp.c): what a
 * submission decompresses, and between which streams, when an incompatible view
 * demotes an image before, while or after the work that wrote it compressed is
 * recorded.
 *
 * A submission is written down as its command buffers, separated by "|", each
 * with the names of its streams. A test names the streams of the application in
 * lower case: w and u write a target compressed and uncompressed, s stores to
 * images in compute, r reads. A stream of the driver is named after its
 * launches, with the letter of the memory they write: D decompresses, R resets
 * the metadata, C is a fast clear and Z a fill. */
#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/lib/agx_chip.h"
#include "hk_agx3b_compression.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "libagx.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"

#define FLUSH_MEMORY_RECORD 0x6000157cu

/* Memory of one letter each. */
#define SLOT_BASE UINT64_C(0x9800000000)
#define SLOT_STEP UINT64_C(0x10000000)

#define USAGE_RT                                                               \
   (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |         \
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
#define MUTABLE VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
#define ALIAS   VK_IMAGE_CREATE_ALIAS_BIT
#define RGBA16F VK_FORMAT_R16G16B16A16_SFLOAT

struct rec_stream {
   struct hk_cs cs;
   char name[32];
   /* More than hk_ensure_cs_has_space() keeps free. */
   uint32_t words[0x400];
};

/* A command buffer whose streams a test opens itself. */
struct rec_cmd {
   struct hk_cmd_buffer cmd;
   struct rec_stream streams[12];
   unsigned stream_count;
   uint8_t upload[0x4000];
};

struct fixture {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   VkDevice device;
   struct hk_g17p_storage_dev_state *st;
   struct agx_va sampler_va;
   struct agx_bo sampler_bo;
   uint8_t sampled_heap[256 * 32];
   struct vk_command_pool pool;
   struct hk_queue queue;
   uint64_t timeline;
   struct hk_device_memory mem;
   struct rec_cmd *cmds[64];
   unsigned cmd_count;
   bool fail_pool;
};

/* The fixture that the device entrypoints below belong to. */
static struct fixture *f;

static struct rec_stream *
stream_of(const struct hk_cs *cs)
{
   /* The slices that a split submission runs are copies of the streams. */
   return (struct rec_stream *)((uint8_t *)cs->start -
                                offsetof(struct rec_stream, words));
}

static struct hk_cs *
open_stream(struct rec_cmd *r, enum hk_cs_type type, const char *name)
{
   if (r->cmd.current_cs.cs)
      hk_cmd_buffer_end_compute(&r->cmd);

   assert(r->stream_count < ARRAY_SIZE(r->streams));
   struct rec_stream *s = &r->streams[r->stream_count++];
   snprintf(s->name, sizeof(s->name), "%s", name);
   s->cs.cmd = &r->cmd;
   s->cs.type = type;
   s->cs.start = s->cs.current = s->words;
   s->cs.end = s->words + ARRAY_SIZE(s->words);
   s->cs.stats.cmds = 1;
   list_addtail(&s->cs.node, &r->cmd.control_streams);
   return &s->cs;
}

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   struct rec_cmd *r = container_of(cmd, struct rec_cmd, cmd);
   assert(!(barrier & (AGX_PREGFX | AGX_POSTGFX)));
   if (!cmd->current_cs.cs)
      cmd->current_cs.cs = open_stream(r, HK_CS_CDM, "");
   struct hk_cs *cs = cmd->current_cs.cs;

   char code;
   uint64_t addr;
   if (idx == LIBAGX_AGX3_DECOMPRESS(0, 0)) {
      code = 'D';
      addr = ((struct libagx_agx3_decompress_args *)data)->metadata;
   } else if (idx == LIBAGX_AGX3_RESET_COMPRESSION_METADATA(0, 0)) {
      code = 'R';
      addr =
         ((struct libagx_agx3_reset_compression_metadata_args *)data)->metadata;
   } else if (idx == LIBAGX_RESET_COMPRESSION_METADATA(0) ||
              idx == LIBAGX_RESET_COMPRESSION_METADATA(1)) {
      code = 'R';
      addr = ((struct libagx_reset_compression_metadata_args *)data)->metadata;
   } else if (idx == LIBAGX_FILL_UINT4) {
      code = 'Z';
      addr = ((struct libagx_fill_uint4_args *)data)->address;
   } else {
      assert(data_size == sizeof(struct libagx_fast_clear_args));
      code = 'C';
      addr = ((struct libagx_fast_clear_args *)data)->meta;
   }

   char *name = stream_of(cs)->name;
   const size_t len = strlen(name);
   snprintf(name + len, sizeof(stream_of(cs)->name) - len, "%c%c", code,
            (char)('a' + (addr - SLOT_BASE) / SLOT_STEP));

   uint32_t *words = cs->current;
   words[0] = 0xa5a5a5a5u;
   words[1] = 0x60000160u;
   cs->current = &words[2];
   cs->weak_barrier_end = cs->current;
   cs->strong_flush_end = NULL;
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end =
      (barrier & AGX_BARRIER_OVERLAP) ? cs->current : NULL;
   if (len)
      cs->stats.cmds++;
}

static struct rec_cmd *
new_cmd(void)
{
   struct rec_cmd *r = calloc(1, sizeof(*r));
   assert(r && f->cmd_count < ARRAY_SIZE(f->cmds));
   f->cmds[f->cmd_count++] = r;

   vk_object_base_init(&f->dev.vk, &r->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   r->cmd.vk.pool = &f->pool;
   r->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&r->cmd.control_streams);
   list_inithead(&r->cmd.uploader.main.bos);
   r->cmd.uploader.main.map = r->upload;
   r->cmd.uploader.main.capacity = sizeof(r->upload);
   r->cmd.uploader.main.base = UINT64_C(0x30000000);
   hk_g17p_storage_cmd_init(&r->cmd.g17p_storage);
   hk_mutable_cmd_note_begin(&r->cmd);
   return r;
}

static void
free_cmd(struct rec_cmd *r)
{
   hk_g17p_storage_cmd_fini(&r->cmd.g17p_storage);
   vk_object_base_finish(&r->cmd.vk.base);
   free(r);
}

static VKAPI_ATTR VkResult VKAPI_CALL
prep_CreateCommandPool(VkDevice device, const VkCommandPoolCreateInfo *info,
                       const VkAllocationCallbacks *alloc, VkCommandPool *pool)
{
   if (f->fail_pool)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   *pool = vk_command_pool_to_handle(&f->pool);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
prep_DestroyCommandPool(VkDevice device, VkCommandPool pool,
                        const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR VkResult VKAPI_CALL
prep_AllocateCommandBuffers(VkDevice device,
                            const VkCommandBufferAllocateInfo *info,
                            VkCommandBuffer *cbs)
{
   assert(info->commandBufferCount == 1);
   cbs[0] = hk_cmd_buffer_to_handle(&new_cmd()->cmd);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
prep_BeginCommandBuffer(VkCommandBuffer cb,
                        const VkCommandBufferBeginInfo *info)
{
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
prep_EndCommandBuffer(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   return VK_SUCCESS;
}

static void
begin(enum agx_chip chip)
{
   f = calloc(1, sizeof(*f));
   assert(f);

   vk_object_base_init(NULL, &f->instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->instance.vk.base.client_visible = true;
   list_inithead(&f->instance.vk.debug_utils.callbacks);
   list_inithead(&f->instance.vk.debug_report.callbacks);
   f->pdev.vk.instance = &f->instance.vk;
   f->pdev.dev.chip = chip;

   struct hk_device *dev = &f->dev;
   dev->vk.physical = &f->pdev.vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = chip;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &f->pool.base, VK_OBJECT_TYPE_COMMAND_POOL);
   f->device = hk_device_to_handle(dev);
   f->sampler_va.addr = UINT64_C(0x90000000);
   f->sampler_bo.va = &f->sampler_va;
   dev->samplers.table.bo = &f->sampler_bo;

   hk_g17p_storage_decomp_device_init(dev, chip);
   f->st = &dev->g17p_storage_decomp;
   assert(f->st->mutable_enabled);
   simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);

   const uint32_t entries = ARRAY_SIZE(f->sampled_heap) / 32;
   simple_mtx_init(&dev->sampled_images.mutex, mtx_plain);
   dev->sampled_images.desc_size = 32;
   dev->sampled_images.alloc = entries;
   dev->sampled_images.max_alloc = entries;
   dev->sampled_images.next_desc = 1;
   dev->sampled_images.map = f->sampled_heap;
   dev->sampled_images.available.word_count = DIV_ROUND_UP(entries, 64u);
   dev->sampled_images.available.words =
      calloc(dev->sampled_images.available.word_count,
             sizeof(*dev->sampled_images.available.words));
   assert(dev->sampled_images.available.words);

   struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   disp->CreateCommandPool = prep_CreateCommandPool;
   disp->DestroyCommandPool = prep_DestroyCommandPool;
   disp->AllocateCommandBuffers = prep_AllocateCommandBuffers;
   disp->BeginCommandBuffer = prep_BeginCommandBuffer;
   disp->EndCommandBuffer = prep_EndCommandBuffer;
   hk_g17p_storage_queue_init(dev, &f->queue, false);
}

static void
end(void)
{
   struct hk_device *dev = &f->dev;

   f->queue.drm.signalled_value = f->timeline;
   hk_g17p_storage_queue_finish(dev, &f->queue);
   for (unsigned i = 0; i < f->cmd_count; ++i)
      free_cmd(f->cmds[i]);

   /* Every image is gone, and so is all that was known about them. */
   assert(p_atomic_read(&f->st->mutable_demoted_count) == 0);
   assert(p_atomic_read(&f->st->mutable_pending_count) == 0);
   assert(p_atomic_read(&f->st->mutable_demoted_comp_storage_count) == 0);
   assert(p_atomic_read(&f->st->mutable_bind_count) == 0);

   free(dev->sampled_images.available.words);
   free(dev->sampled_images.replay.words);
   simple_mtx_destroy(&dev->sampled_images.mutex);
   simple_mtx_destroy(&dev->image_va_binds_lock);
   hk_g17p_storage_decomp_device_finish(dev);
   vk_object_base_finish(&f->pool.base);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&f->instance.vk.base);
   free(f);
   f = NULL;
}

/* A bound image on the memory of `slot`. */
static struct hk_image *
new_image_ex(unsigned slot, VkFormat format, VkImageCreateFlags flags,
             VkImageUsageFlags usage, const void *pnext)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = pnext,
      .flags = flags,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {256, 256, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   VkImage handle = VK_NULL_HANDLE;
   assert(hk_CreateImage(f->device, &info, NULL, &handle) == VK_SUCCESS);

   struct hk_image *image = hk_image_from_handle(handle);
   struct hk_image_plane *plane = &image->planes[0];
   assert(plane->layout.compressed && image->mutable_demotable);
   assert(plane->layout.size_B <= SLOT_STEP);
   plane->mem = &f->mem;
   plane->bo_offset_B = slot * SLOT_STEP;
   plane->addr = SLOT_BASE + plane->bo_offset_B;

   /* As hk_BindImageMemory2(). */
   const uint64_t lo = plane->bo_offset_B, hi = lo + plane->layout.size_B;
   if (f->st->enabled)
      hk_g17p_storage_note_image_bind(&f->dev, &f->mem, image, lo, hi);
   hk_mutable_note_image_bind(&f->dev, &f->mem, image, lo, hi);
   return image;
}

static struct hk_image *
new_image(unsigned slot)
{
   return new_image_ex(slot, RGBA16F, MUTABLE | ALIAS, USAGE_RT, NULL);
}

static void
free_image(struct hk_image *image)
{
   hk_DestroyImage(f->device, hk_image_to_handle(image), NULL);
}

static VkImageView
new_view(struct hk_image *image, VkFormat format, VkImageUsageFlags usage)
{
   const VkImageViewUsageCreateInfo view_usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = usage,
   };
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &view_usage,
      .image = hk_image_to_handle(image),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view = VK_NULL_HANDLE;
   assert(hk_CreateImageView(f->device, &info, NULL, &view) == VK_SUCCESS);
   return view;
}

static void
free_view(VkImageView view)
{
   hk_DestroyImageView(f->device, view, NULL);
}

/* As the application does it: with a view that reinterprets the texels. */
static void
demote(struct hk_image *image)
{
   const bool rgba8 = vk_format_get_blocksize(image->vk.format) == 4;
   free_view(new_view(image, rgba8 ? VK_FORMAT_R32_UINT : VK_FORMAT_R32G32_UINT,
                      VK_IMAGE_USAGE_SAMPLED_BIT));
   assert(hk_image_mutable_is_demoted(image));
}

/* A render pass that stores the image. */
static struct hk_cs *
render(struct rec_cmd *r, struct hk_image *image)
{
   struct hk_cmd_buffer *cmd = &r->cmd;
   hk_mutable_cmd_sync_gen(cmd);

   const bool uncompressed = hk_image_mutable_is_demoted(image);
   struct hk_cs *cs = open_stream(r, HK_CS_VDM, uncompressed ? "u" : "w");
   struct hk_image_view view = {
      .vk.image = &image->vk,
      .vk.level_count = 1,
      .vk.layer_count = 1,
   };
   struct hk_rendering_state state = {
      .layer_count = 1,
      .color_att_count = 1,
      .active_color_mask = BITFIELD_BIT(0),
      .color_att[0] =
         {
            .iview = &view,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .g17p_uncompressed_eot = uncompressed,
         },
   };
   cmd->current_cs.gfx = cs;
   hk_g17p_storage_mark_render_dirty(cmd, &state, false);
   cmd->current_cs.gfx = NULL;
   return cs;
}

/* A dispatch that stores to images, or only reads. */
static struct hk_cs *
dispatch(struct rec_cmd *r, bool stores)
{
   struct hk_cmd_buffer *cmd = &r->cmd;
   hk_mutable_cmd_sync_gen(cmd);

   if (cmd->current_cs.cs) {
      cmd->current_cs.cs->stats.cmds++;
      strcat(stream_of(cmd->current_cs.cs)->name, stores ? "s" : "r");
   } else {
      cmd->current_cs.cs = open_stream(r, HK_CS_CDM, stores ? "s" : "r");
   }
   if (stores && f->st->mutable_storage_pbe)
      hk_mutable_cmd_note_write(cmd, cmd->current_cs.cs, NULL);
   return cmd->current_cs.cs;
}

static void
read_in_pass(struct rec_cmd *r)
{
   hk_mutable_cmd_sync_gen(&r->cmd);
   open_stream(r, HK_CS_VDM, "r");
}

static VkImageMemoryBarrier2
image_barrier(struct hk_image *image, VkImageLayout old_layout,
              VkImageLayout new_layout)
{
   return (VkImageMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .image = hk_image_to_handle(image),
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
}

static void
barrier(struct rec_cmd *r, const VkDependencyInfo *dep)
{
   uint16_t dst_kinds = 0;
   hk_g17p_storage_cmd_note_barrier(&r->cmd, dep);
   if (brl_discard_init_prepare(&r->cmd, dep, 0, &dst_kinds))
      brl_discard_init_record(&r->cmd, dep, dst_kinds);
   assert(!vk_command_buffer_has_error(&r->cmd.vk));
}

static void
transition(struct rec_cmd *r, struct hk_image *image, VkImageLayout old_layout,
           VkImageLayout new_layout)
{
   const VkImageMemoryBarrier2 bar =
      image_barrier(image, old_layout, new_layout);
   barrier(r, &(VkDependencyInfo){
                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                 .imageMemoryBarrierCount = 1,
                 .pImageMemoryBarriers = &bar,
              });
}

/* From a colour attachment to a texture. */
static void
to_texture(struct rec_cmd *r, struct hk_image *image)
{
   transition(r, image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

static void
memory_barrier(struct rec_cmd *r)
{
   const VkMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   barrier(r, &(VkDependencyInfo){
                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                 .memoryBarrierCount = 1,
                 .pMemoryBarriers = &bar,
              });
}

static void
describe(const struct vk_queue_submit *submit, char *out, size_t size)
{
   size_t len = 0;
   out[0] = '\0';
   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      const struct hk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
      if (i)
         len += snprintf(out + len, size - len, " |");
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         const char *name = stream_of(cs)->name;
         len += snprintf(out + len, size - len, len ? " %s" : "%s", name);
         /* The metadata has to leave the caches of M5 before the next stream
          * can read it. */
         if (name[0] == 'D' && agx_chip_g17_m5(f->dev.dev.chip))
            assert(((uint32_t *)cs->current)[-1] == FLUSH_MEMORY_RECORD);
      }
   }
   assert(len < size);
}

struct submission {
   struct vk_command_buffer *cbs[4];
   struct vk_queue_submit submit;
   struct vk_queue_submit *effective;
   struct hk_g17p_storage_submit_ctx ctx;
};

static VkResult
prepare(struct submission *s, struct rec_cmd *a, struct rec_cmd *b)
{
   memset(s, 0, sizeof(*s));
   s->submit.command_buffers = s->cbs;
   s->cbs[s->submit.command_buffer_count++] = &a->cmd.vk;
   if (b)
      s->cbs[s->submit.command_buffer_count++] = &b->cmd.vk;
   if (a->cmd.current_cs.cs)
      hk_cmd_buffer_end_compute(&a->cmd);
   if (b && b->cmd.current_cs.cs)
      hk_cmd_buffer_end_compute(&b->cmd);
   return hk_g17p_storage_submit_prepare(&f->dev, &f->queue, &s->submit,
                                         &s->ctx, &s->effective);
}

static void
expect_submit2(struct rec_cmd *a, struct rec_cmd *b, const char *expected)
{
   struct submission s;
   assert(prepare(&s, a, b) == VK_SUCCESS);

   char got[256];
   describe(s.effective, got, sizeof(got));
   if (strcmp(got, expected)) {
      fprintf(stderr, "%s: submitted \"%s\", want \"%s\"\n",
              agx_chip_name(f->dev.dev.chip), got, expected);
      assert(!"wrong submission");
   }
   hk_g17p_storage_submit_retire(&f->dev, &f->queue, &s.ctx, VK_SUCCESS,
                                 ++f->timeline);
}

static void
expect_submit(struct rec_cmd *r, const char *expected)
{
   expect_submit2(r, NULL, expected);
}

/* A submission that has nothing to decompress runs as it is, and finds that
 * out without the device-wide lock. */
static void
expect_untouched(struct rec_cmd *r)
{
   struct submission s;
   const uint64_t submits = p_atomic_read(&f->st->stats.submits);

   simple_mtx_lock(&f->st->lock);
   s.cbs[0] = &r->cmd.vk;
   s.submit = (struct vk_queue_submit){
      .command_buffer_count = 1,
      .command_buffers = s.cbs,
   };
   assert(!hk_mutable_submit_needs_work(f->st, &s.submit));
   /* The storage state of Gen9 has reasons of its own to take it. */
   if (f->st->enabled)
      simple_mtx_unlock(&f->st->lock);
   assert(prepare(&s, r, NULL) == VK_SUCCESS);
   if (!f->st->enabled)
      simple_mtx_unlock(&f->st->lock);

   assert(s.effective == &s.submit);
   if (!f->st->enabled)
      assert(p_atomic_read(&f->st->stats.submits) == submits);
   hk_g17p_storage_submit_retire(&f->dev, &f->queue, &s.ctx, VK_SUCCESS,
                                 ++f->timeline);
}

/* A pass writes the image compressed, a barrier follows, another pass reads it.
 * The view that demotes the image comes at any time around that. */
static void
test_demotion_in_command_buffer(enum agx_chip chip)
{
   begin(chip);
   struct hk_image *image = new_image(0);
   struct rec_cmd *a = new_cmd();
   render(a, image);
   to_texture(a, image);
   read_in_pass(a);
   assert(a->stream_count == 2 && "nothing is recorded for the barrier");

   /* It stays compressed: nothing to do. */
   expect_submit(a, "w r");
   expect_untouched(a);

   /* The reader may sample through the new view, for instance with a descriptor
    * that is updated after bind. The image is also left compressed by the
    * submissions before this one. */
   demote(image);
   expect_submit(a, "Da | w | Da | r");
   /* The stream writes it compressed again every time it runs. */
   expect_submit(a, "w | Da | r");
   expect_submit2(a, a, "w | Da | r | w | Da | r");

   /* What is recorded from now on writes it uncompressed and costs nothing. */
   struct rec_cmd *b = new_cmd();
   render(b, image);
   to_texture(b, image);
   read_in_pass(b);
   expect_submit(b, "u r");
   expect_untouched(b);

   /* Writing at the end of the command buffer cuts nothing. */
   struct rec_cmd *c = new_cmd();
   struct hk_image *other = new_image(1);
   render(c, other);
   demote(other);
   expect_submit(c, "Db | w | Db");
   expect_untouched(b);

   free_image(other);
   free_image(image);
   end();
}

/* The image is demoted in the middle of the recording. */
static void
test_demotion_while_recording(enum agx_chip chip)
{
   begin(chip);
   struct hk_image *image = new_image(0);
   struct rec_cmd *a = new_cmd();
   render(a, image);
   demote(image);
   /* Loads what the first pass wrote, and stores it uncompressed: the
    * decompression between the two may not see this store. */
   render(a, image);
   to_texture(a, image);
   read_in_pass(a);
   expect_submit(a, "Da | w | Da | u r");
   expect_submit(a, "w | Da | u r");

   /* Several images, demoted at different times. */
   struct hk_image *second = new_image(1), *third = new_image(2);
   struct rec_cmd *b = new_cmd();
   render(b, second);
   render(b, third);
   demote(second);
   render(b, third);
   read_in_pass(b);
   demote(third);
   expect_submit(b, "DbDc | w | Db | w | Dc | w | Dc | r");
   expect_submit(b, "w | Db | w | Dc | w | Dc | r");

   free_image(third);
   free_image(second);
   free_image(image);
   end();
}

static void
test_demotion_after_submit(enum agx_chip chip)
{
   begin(chip);
   struct hk_image *image = new_image(0);
   struct rec_cmd *writer = new_cmd();
   render(writer, image);
   expect_submit(writer, "w");
   demote(image);

   struct rec_cmd *reader = new_cmd();
   read_in_pass(reader);

   /* A submission that fails before the decompression leaves it to the next. */
   f->fail_pool = true;
   struct submission s;
   for (unsigned i = 0; i < 2; ++i) {
      assert(p_atomic_read(&image->mutable_needs_decompress) == 1);
      assert(prepare(&s, reader, NULL) == VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(p_atomic_read(&f->st->mutable_pending_count) == 1);
   }
   f->fail_pool = false;
   expect_submit(reader, "Da | r");
   assert(p_atomic_read(&image->mutable_needs_decompress) == 0);
   expect_untouched(reader);

   /* So does one that the kernel refuses. */
   expect_submit(writer, "w | Da");
   assert(prepare(&s, writer, NULL) == VK_SUCCESS);
   hk_g17p_storage_submit_retire(&f->dev, &f->queue, &s.ctx,
                                 VK_ERROR_DEVICE_LOST, 0);
   assert(p_atomic_read(&image->mutable_needs_decompress) == 1);
   assert(p_atomic_read(&f->st->mutable_pending_count) == 1);

   /* An image that no work can have written needs none at all. */
   struct hk_image *unused = new_image(1);
   demote(unused);
   assert(p_atomic_read(&unused->mutable_needs_decompress) == 0);

   free_image(unused);
   free_image(image);
   end();
}

static void
get_storage_descriptor(VkImageView view, uint8_t out[HK_MAX_DESCRIPTOR_SIZE])
{
   const VkDescriptorImageInfo image_info = {
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDescriptorGetInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &image_info,
   };
   memset(out, 0xaa, HK_MAX_DESCRIPTOR_SIZE);
   hk_GetDescriptorEXT(f->device, &info, HK_MAX_DESCRIPTOR_SIZE, out);
}

/* Gen10 storage shaders write compressed tiles through the descriptors that
 * were written before the demotion, whenever they run. */
static void
test_storage_descriptors(enum agx_chip chip)
{
   const VkImageUsageFlags usage = USAGE_RT | VK_IMAGE_USAGE_STORAGE_BIT;
   uint8_t compressed[HK_MAX_DESCRIPTOR_SIZE], late[HK_MAX_DESCRIPTOR_SIZE],
      fresh[HK_MAX_DESCRIPTOR_SIZE];

   begin(chip);
   assert(f->st->mutable_storage_pbe);
   struct hk_image *image =
      new_image_ex(0, RGBA16F, MUTABLE | ALIAS, usage, NULL);
   VkImageView view =
      new_view(image, VK_FORMAT_R16G16B16A16_UINT, VK_IMAGE_USAGE_STORAGE_BIT);
   /* A view alone writes nothing. */
   assert(p_atomic_read(&image->mutable_comp_storage_desc) == 0);
   get_storage_descriptor(view, compressed);
   assert(p_atomic_read(&image->mutable_comp_storage_desc) == 1);
   get_storage_descriptor(view, late);
   assert(!memcmp(compressed, late, sizeof(late)));

   struct rec_cmd *a = new_cmd();
   struct hk_cs *cs = dispatch(a, true);
   memory_barrier(a);
   assert(a->cmd.current_cs.cs == cs && "no split while it is compressed");
   dispatch(a, false);
   read_in_pass(a);
   expect_untouched(a);

   demote(image);
   assert(p_atomic_read(&f->st->mutable_demoted_comp_storage_count) == 1);
   expect_submit(a, "Da | sr | Da | r");
   expect_submit(a, "sr | Da | r");

   /* A descriptor that is written now stores uncompressed tiles, also with the
    * view from before the demotion. */
   get_storage_descriptor(view, late);
   VkImageView fresh_view =
      new_view(image, VK_FORMAT_R16G16B16A16_UINT, VK_IMAGE_USAGE_STORAGE_BIT);
   get_storage_descriptor(fresh_view, fresh);
   assert(memcmp(compressed + 32, late + 32, 32));
   assert(!memcmp(fresh + 32, late + 32, 32));

   /* Old descriptors can still be bound, so what waits for a storing dispatch
    * gets a stream of its own, with the decompression in between. */
   struct rec_cmd *b = new_cmd();
   cs = dispatch(b, true);
   memory_barrier(b);
   assert(!b->cmd.current_cs.cs && cs->g17p_storage_no_merge);
   cs = dispatch(b, false);
   memory_barrier(b);
   assert(b->cmd.current_cs.cs == cs && "this one stored nothing");
   dispatch(b, true);
   expect_submit(b, "s | Da | rs | Da");
   expect_submit(b, "s | Da | rs | Da");

   /* Work that stores to no image is left alone. */
   struct rec_cmd *c = new_cmd();
   dispatch(c, false);
   memory_barrier(c);
   dispatch(c, false);
   expect_untouched(c);

   /* A descriptor of an image that was demoted before counts for nothing. */
   struct hk_image *plain =
      new_image_ex(1, RGBA16F, MUTABLE | ALIAS, usage, NULL);
   VkImageView plain_view =
      new_view(plain, VK_FORMAT_R16G16B16A16_UINT, VK_IMAGE_USAGE_STORAGE_BIT);
   demote(plain);
   get_storage_descriptor(plain_view, late);
   assert(p_atomic_read(&plain->mutable_comp_storage_desc) == 0);
   free_view(plain_view);
   free_image(plain);

   free_view(fresh_view);
   free_view(view);
   free_image(image);
   expect_untouched(b);
   end();
}

/* The compute streams from before a demotion stay apart from the later ones,
 * for the submission to decompress between them. */
static void
test_streams_split_at_demotion(enum agx_chip chip)
{
   begin(chip);
   struct hk_image *image = new_image(0);
   struct rec_cmd *a = new_cmd();
   struct hk_cs *first = dispatch(a, false);
   /* A transfer wrote it in this stream. */
   assert(hk_mutable_op_begin(&a->cmd, image, NULL));
   hk_mutable_op_end(&a->cmd, true, image);
   assert(!first->g17p_storage_no_merge);

   demote(image);
   struct hk_cs *second = dispatch(a, false);
   assert(second != first && first->g17p_storage_no_merge);
   assert(dispatch(a, false) == second);
   expect_submit(a, "Da | r | Da | rr");
   free_image(image);
   end();
}

/* Images that share the memory and read each other's tiles demote together,
 * whatever their formats list. */
static void
test_siblings(enum agx_chip chip)
{
   const VkFormat formats[] = {RGBA16F, VK_FORMAT_R16G16B16A16_UINT};
   const VkImageFormatListCreateInfo list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      .viewFormatCount = ARRAY_SIZE(formats),
      .pViewFormats = formats,
   };

   begin(chip);
   struct hk_image *lazy = new_image(0);
   struct hk_image *listed =
      new_image_ex(0, RGBA16F, MUTABLE | ALIAS, USAGE_RT, &list);
   struct hk_image *fixed = new_image_ex(0, RGBA16F, ALIAS, USAGE_RT, NULL);
   struct hk_image *other = new_image_ex(0, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                                         MUTABLE | ALIAS, USAGE_RT, NULL);
   struct hk_image *elsewhere = new_image(1);
   assert(!listed->mutable_lazy_uncomp && !fixed->mutable_lazy_uncomp);

   /* Written through one of them, demoted through another. */
   struct rec_cmd *a = new_cmd();
   render(a, fixed);
   to_texture(a, fixed);
   read_in_pass(a);
   /* The stream that wrote it is gone from this command buffer. */
   struct rec_cmd *gone = new_cmd();
   hk_mutable_cmd_note_write(&gone->cmd, NULL, fixed);
   read_in_pass(gone);
   demote(lazy);
   assert(hk_image_mutable_is_demoted(listed));
   assert(hk_image_mutable_is_demoted(fixed));
   assert(!hk_image_mutable_is_demoted(other));
   assert(!hk_image_mutable_is_demoted(elsewhere));
   assert(p_atomic_read(&f->st->mutable_demoted_count) == 3);
   assert(p_atomic_read(&f->st->mutable_pending_count) == 3);

   /* One decompression serves them all. */
   expect_submit(a, "Da | w | Da | r");
   assert(p_atomic_read(&f->st->mutable_pending_count) == 0);

   /* A write whose stream is gone leaves the decompression to the next
    * submission. Whichever image goes first, the others stay marked. */
   expect_submit(gone, "r");
   assert(p_atomic_read(&f->st->mutable_pending_count) == 3);
   free_image(fixed);
   assert(p_atomic_read(&f->st->mutable_pending_count) == 2);
   struct rec_cmd *b = new_cmd();
   read_in_pass(b);
   expect_submit(b, "Da | r");
   expect_untouched(b);

   /* A failed submission marks all of them again. */
   gone->cmd.g17p_storage.mutable_writes.size = 0;
   hk_mutable_cmd_note_write(&gone->cmd, NULL, lazy);
   expect_submit(gone, "r");
   f->fail_pool = true;
   f->queue.g17p_storage.pool = VK_NULL_HANDLE;
   struct submission s;
   assert(prepare(&s, b, NULL) == VK_ERROR_OUT_OF_HOST_MEMORY);
   f->fail_pool = false;
   assert(p_atomic_read(&lazy->mutable_needs_decompress) == 1);
   assert(p_atomic_read(&listed->mutable_needs_decompress) == 1);
   free_image(lazy);
   expect_submit(b, "Da | r");

   /* One that is bound later starts out like the others. */
   struct hk_image *late = new_image(0);
   assert(hk_image_mutable_is_demoted(late));
   assert(p_atomic_read(&late->mutable_needs_decompress) == 0);
   free_image(late);
   assert(p_atomic_read(&f->st->mutable_demoted_count) == 1);

   /* sRGB and UNORM are the same tiles too. */
   struct hk_image *unorm = new_image_ex(2, VK_FORMAT_R8G8B8A8_UNORM,
                                         MUTABLE | ALIAS, USAGE_RT, NULL);
   struct hk_image *srgb =
      new_image_ex(2, VK_FORMAT_R8G8B8A8_SRGB, MUTABLE | ALIAS, USAGE_RT, NULL);
   struct rec_cmd *c = new_cmd();
   render(c, unorm);
   to_texture(c, unorm);
   read_in_pass(c);
   demote(srgb);
   assert(hk_image_mutable_is_demoted(unorm));
   expect_submit(c, "Dc | w | Dc | r");

   free_image(srgb);
   free_image(unorm);
   free_image(elsewhere);
   free_image(other);
   free_image(listed);
   end();
}

/* Freed memory: nothing may touch it, even if the images live on. */
static void
test_forget_memory(enum agx_chip chip)
{
   begin(chip);
   struct hk_image *image = new_image(0), *sibling = new_image(0),
                   *compressed = new_image(1);
   struct rec_cmd *a = new_cmd(), *b = new_cmd();
   render(a, image);
   read_in_pass(b);
   expect_submit(a, "w");
   demote(sibling);
   assert(p_atomic_read(&f->st->mutable_pending_count) == 2);
   assert(p_atomic_read(&f->st->mutable_bind_count) == 3);

   struct hk_device_memory other = {0};
   hk_g17p_storage_dev_forget_memory(&f->dev, &other);
   assert(p_atomic_read(&f->st->mutable_pending_count) == 2);

   hk_g17p_storage_dev_forget_memory(&f->dev, &f->mem);
   assert(p_atomic_read(&f->st->mutable_demoted_count) == 0);
   assert(p_atomic_read(&f->st->mutable_pending_count) == 0);
   assert(p_atomic_read(&f->st->mutable_bind_count) == 0);
   assert(p_atomic_read(&compressed->mutable_mem_bind_count) == 0);
   expect_untouched(b);
   expect_submit(a, "w");

   free_image(compressed);
   free_image(sibling);
   free_image(image);
   end();
}

/* A demoted image that has to read as zero, or whose metadata old descriptors
 * still read. */
static void
test_initial_layouts(enum agx_chip chip)
{
   begin(chip);
   const bool zero_reads_zero = hk_chip_zeroed_compression_reads_zero(chip);
   struct hk_image *image = new_image(0);

   /* While it is compressed, zeroed metadata has to read as zero. */
   struct rec_cmd *a = new_cmd();
   transition(a, image, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
              VK_IMAGE_LAYOUT_GENERAL);
   read_in_pass(a);
   expect_submit(a, zero_reads_zero ? "r" : "Ca r");

   demote(image);
   struct rec_cmd *b = new_cmd();
   transition(b, image, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
              VK_IMAGE_LAYOUT_GENERAL);
   read_in_pass(b);
   expect_submit(b, "Da | RaZa r");
   expect_untouched(b);

   /* The previous contents do not matter, the metadata does. */
   struct rec_cmd *c = new_cmd();
   transition(c, image, VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   render(c, image);
   expect_submit(c, "Ra u");

   /* Any other transition keeps the tiles, and nothing is left to do. */
   struct rec_cmd *d = new_cmd();
   to_texture(d, image);
   assert(d->stream_count == 0);
   free_image(image);

   /* A view on another thread demotes the image between the two passes that the
    * driver makes over the barrier. */
   if (!zero_reads_zero) {
      image = new_image(1);
      struct rec_cmd *e = new_cmd();
      const VkImageMemoryBarrier2 bar = image_barrier(
         image, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT, VK_IMAGE_LAYOUT_GENERAL);
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      uint16_t dst_kinds = 0;
      hk_g17p_storage_cmd_note_barrier(&e->cmd, &dep);
      assert(brl_discard_init_prepare(&e->cmd, &dep, 0, &dst_kinds));
      demote(image);
      brl_discard_init_record(&e->cmd, &dep, dst_kinds);
      read_in_pass(e);
      expect_submit(e, "Db | Cb | Db | r");
      free_image(image);
   }
   end();
}

/* A stream that the submission decompresses behind must not store the image
 * uncompressed as well, so passes and folded copies do not join it. */
static void
test_nothing_joins_a_compressed_writer(enum agx_chip chip)
{
   begin(chip);
   struct hk_image *image = new_image(0), *other = new_image(1);
   VkImageView view = new_view(
      image, RGBA16F,
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
   VkImageView other_view = new_view(
      other, RGBA16F,
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
   VkRenderingAttachmentInfo atts[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = other_view,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .layerCount = 1,
      .colorAttachmentCount = ARRAY_SIZE(atts),
      .pColorAttachments = atts,
   };

   struct rec_cmd *a = new_cmd();
   struct hk_cs *writer = render(a, image);
   struct hk_cs *next = render(a, other);
   assert(!hk_mutable_cmd_wrote_in(&a->cmd, writer, image));
   assert(!hk_mutable_pass_merge_blocked(&a->cmd, writer, &info));

   demote(image);
   assert(hk_mutable_cmd_wrote_in(&a->cmd, writer, image));
   assert(!hk_mutable_cmd_wrote_in(&a->cmd, next, image));
   assert(!hk_mutable_cmd_wrote_in(&a->cmd, next, other));
   assert(hk_mutable_pass_merge_blocked(&a->cmd, writer, &info));
   assert(!hk_mutable_pass_merge_blocked(&a->cmd, next, &info));

   /* As a resolve target too. */
   atts[1].imageView = other_view;
   assert(!hk_mutable_pass_merge_blocked(&a->cmd, writer, &info));
   atts[1].resolveImageView = view;
   assert(!hk_mutable_pass_merge_blocked(&a->cmd, writer, &info));
   atts[1].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
   assert(hk_mutable_pass_merge_blocked(&a->cmd, writer, &info));

   free_view(other_view);
   free_view(view);
   free_image(other);
   free_image(image);
   end();
}

/* Recording can move the commands of a stream into another one, and drop a
 * stream. The writes follow. */
static void
test_streams_move(enum agx_chip chip)
{
   begin(chip);
   struct hk_image *image = new_image(0);
   struct rec_cmd *a = new_cmd();
   struct hk_cs *into = open_stream(a, HK_CS_VDM, "m");
   struct hk_cs *from = render(a, image);
   read_in_pass(a);
   hk_mutable_cmd_move_cs(&a->cmd.g17p_storage, from, into);
   list_del(&from->node);
   demote(image);
   expect_submit(a, "Da | m | Da | r");

   /* Where the write was is not known any more. */
   hk_g17p_storage_cmd_forget_cs(&a->cmd.g17p_storage, into);
   expect_submit(a, "m r");
   assert(p_atomic_read(&image->mutable_needs_decompress) == 1);
   expect_submit(a, "Da | m r");
   free_image(image);
   end();
}

static void *
demote_thread(void *image)
{
   demote(image);
   return NULL;
}

/* A transfer looks at the image more than once while it records. */
static void
test_demotion_waits_for_transfer(enum agx_chip chip)
{
   begin(chip);
   struct hk_image *image = new_image(0), *src = new_image(1);
   struct rec_cmd *a = new_cmd();
   assert(!hk_mutable_op_begin(&a->cmd, NULL, NULL));
   assert(hk_mutable_op_begin(&a->cmd, src, image));
   /* A transfer can be made of others. */
   assert(hk_mutable_op_begin(&a->cmd, image, NULL));

   pthread_t thread;
   assert(!pthread_create(&thread, NULL, demote_thread, image));
   usleep(20 * 1000);
   assert(!hk_image_mutable_is_demoted(image));
   open_stream(a, HK_CS_VDM, "w");
   hk_mutable_op_end(&a->cmd, true, NULL);
   usleep(20 * 1000);
   assert(!hk_image_mutable_is_demoted(image));
   hk_mutable_op_end(&a->cmd, true, image);
   assert(!pthread_join(thread, NULL));

   read_in_pass(a);
   expect_submit(a, "Da | w | Da | r");

   /* One that starts now writes it uncompressed. */
   struct rec_cmd *b = new_cmd();
   assert(hk_mutable_op_begin(&b->cmd, src, image));
   open_stream(b, HK_CS_VDM, "u");
   hk_mutable_op_end(&b->cmd, true, image);
   expect_untouched(b);
   free_image(src);
   free_image(image);
   end();
}

static uint32_t threads_done, threads_submissions;

static void *
lifetime_thread(void *arg)
{
   const unsigned slot = (uintptr_t)arg;
   for (unsigned i = 0; i < 400; ++i) {
      struct hk_image *a = new_image(slot), *b = new_image(slot);
      /* As a command buffer that is done by now. */
      p_atomic_set(&a->mutable_comp_used, 1);
      demote(i & 1 ? a : b);
      assert(hk_image_mutable_is_demoted(a) && hk_image_mutable_is_demoted(b));
      /* At least one whole submission meets them. */
      const uint32_t before = p_atomic_read(&threads_submissions);
      while (i == 0 && p_atomic_read(&threads_submissions) - before < 2)
         usleep(100);
      struct hk_image *c = new_image(slot);
      assert(hk_image_mutable_is_demoted(c));
      free_image(a);
      free_image(c);
      free_image(b);
      struct hk_device_memory other = {0};
      hk_g17p_storage_dev_forget_memory(&f->dev, &other);
   }
   p_atomic_inc(&threads_done);
   return NULL;
}

/* Images come, demote and go while another thread records and submits. */
static void
test_threads(enum agx_chip chip)
{
   begin(chip);
   f->fail_pool = true;
   struct hk_image *image = new_image(0);
   struct rec_cmd *a = new_cmd();
   p_atomic_set(&threads_done, 0);
   p_atomic_set(&threads_submissions, 0);

   pthread_t threads[2];
   for (uintptr_t i = 0; i < ARRAY_SIZE(threads); ++i)
      assert(
         !pthread_create(&threads[i], NULL, lifetime_thread, (void *)(i + 1)));

   unsigned failed = 0;
   while (p_atomic_read(&threads_done) != ARRAY_SIZE(threads)) {
      struct submission s;
      hk_g17p_storage_cmd_reset(&a->cmd.g17p_storage);
      list_inithead(&a->cmd.control_streams);
      memset(a->streams, 0, sizeof(a->streams));
      a->stream_count = 0;
      hk_mutable_cmd_note_begin(&a->cmd);
      render(a, image);
      dispatch(a, true);
      memory_barrier(a);
      read_in_pass(a);
      failed += prepare(&s, a, NULL) != VK_SUCCESS;
      hk_g17p_storage_submit_retire(&f->dev, &f->queue, &s.ctx, VK_SUCCESS,
                                    ++f->timeline);
      p_atomic_set(&f->queue.drm.signalled_value, f->timeline);
      p_atomic_inc(&threads_submissions);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(threads); ++i)
      assert(!pthread_join(threads[i], NULL));
   assert(failed && "no submission met a demoted image");
   assert(p_atomic_read(&f->st->mutable_demoted_count) == 0);

   demote(image);
   f->fail_pool = false;
   expect_submit(a, "Da | w | Da | s r");
   free_image(image);
   end();
}

int
main(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G17S, AGX_CHIP_G17G,
                                         AGX_CHIP_G15S, AGX_CHIP_G17P};

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i];
      test_demotion_in_command_buffer(chip);
      test_demotion_while_recording(chip);
      test_demotion_after_submit(chip);
      if (hk_chip_supports_compressed_storage_pbe(chip))
         test_storage_descriptors(chip);
      test_streams_split_at_demotion(chip);
      test_siblings(chip);
      test_forget_memory(chip);
      test_initial_layouts(chip);
      test_nothing_joins_a_compressed_writer(chip);
      test_streams_move(chip);
      test_demotion_waits_for_transfer(chip);
      test_threads(chip);
   }
   puts("hk_mutable_compression: ok");
   return 0;
}
