/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A render pass that decompresses a spilled colour flushes the metadata that
 * wrote (run under the no-op DRM shim, one run per M5 chip it has).
 *
 * A colour that doesn't fit in the tile is stored by shaders, so the start of
 * the pass decompresses it in place. M5 does that for 2x and 4x RGBA16F with a
 * program of its own, libagx_m5_decompress_rgba16f(). It writes the metadata
 * with global stores, and only a barrier with FLUSH_MEMORY makes those visible
 * to the texture unit. On one die the launch overlaps and has no such barrier,
 * so the stream has to remember the write until one follows.
 *
 * The driver keeps compressed multisampled colours of M5 in the tile
 * (hk_resident_attachments()), and today they always fit, so this program is a
 * fallback that an application does not reach. Check that first. Then take the
 * preference away from the tile layout, begin the same passes through the API,
 * and look at the stream in front of them: right after the launch, and after
 * the pass ended.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>

static const char *context = "setup";

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define SIZE 256

/* The CDM barrier of M5 with FLUSH_MEMORY. */
#define M5_MEMORY_FLUSH 0x6000157cu

/* Four colours of 16 bytes a sample fill the smallest 4x tile of M5. Wider ones
 * are placed first, so the last colour is the one that spills. */
#define WIDE_COLORS 4
#define COLORS      (WIDE_COLORS + 1)

static bool force_spill;

struct agx_tilebuffer_layout __real_agx_build_tilebuffer_layout_resident(
   const enum pipe_format *formats, uint8_t nr_cbufs, uint8_t nr_samples,
   bool layered, uint8_t max_sample_size_B, uint32_t max_bytes_per_tile,
   uint16_t max_samples_per_tile, uint8_t resident_mask);

struct agx_tilebuffer_layout __wrap_agx_build_tilebuffer_layout_resident(
   const enum pipe_format *formats, uint8_t nr_cbufs, uint8_t nr_samples,
   bool layered, uint8_t max_sample_size_B, uint32_t max_bytes_per_tile,
   uint16_t max_samples_per_tile, uint8_t resident_mask);

struct agx_tilebuffer_layout
__wrap_agx_build_tilebuffer_layout_resident(
   const enum pipe_format *formats, uint8_t nr_cbufs, uint8_t nr_samples,
   bool layered, uint8_t max_sample_size_B, uint32_t max_bytes_per_tile,
   uint16_t max_samples_per_tile, uint8_t resident_mask)
{
   if (force_spill) {
      /* Room for the wide colours only, at 2x as well as at 4x. */
      max_bytes_per_tile = 16 * 16 * nr_samples * WIDE_COLORS * 16;
      resident_mask = 0;
   }
   return __real_agx_build_tilebuffer_layout_resident(
      formats, nr_cbufs, nr_samples, layered, max_sample_size_B,
      max_bytes_per_tile, max_samples_per_tile, resident_mask);
}

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct target
create_target(VkFormat format, VkSampleCountFlagBits samples)
{
   struct target t;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &t.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &t.memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, t.image, t.memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &t.view) == VK_SUCCESS);
   return t;
}

static void
destroy_target(struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

static void
check_pass(VkCommandPool pool, VkSampleCountFlagBits samples,
           VkAttachmentLoadOp load)
{
   struct target targets[COLORS];
   VkRenderingAttachmentInfo atts[COLORS];
   for (unsigned i = 0; i < COLORS; ++i) {
      targets[i] =
         create_target(i < WIDE_COLORS ? VK_FORMAT_R32G32B32A32_SFLOAT
                                       : VK_FORMAT_R16G16B16A16_SFLOAT,
                       samples);
      atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = targets[i].view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = load,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }

   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo cb_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cb_info, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = COLORS,
      .pColorAttachments = atts,
   };
   PROC(CmdBeginRendering)(cb, &info);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));

   VK_FROM_HANDLE(hk_image, image, targets[WIDE_COLORS].image);
   const struct agx_tilebuffer_layout *tib = &cmd->state.gfx.render.tilebuffer;
   CHECK(ail_is_level_logically_compressed(&image->planes[0].layout, 0));
   CHECK(tib->spilled[WIDE_COLORS] == force_spill);

   struct hk_cs *pre = cmd->current_cs.pre_gfx;
   if (force_spill) {
      /* Only this colour spills: the launch is that of the M5 program. */
      for (unsigned i = 0; i < WIDE_COLORS; ++i)
         CHECK(!tib->spilled[i]);
      CHECK(pre && pre->stats.cmds == 1);
      /* It overlaps on one die, and leaves the flush to the stream. On two dies
       * it does not, and its own barrier has memory scope. */
      const bool flushed = dev->dev.chip == AGX_CHIP_G17D;
      CHECK((pre->current == pre->memory_flush_end) == flushed);
      CHECK(pre->has_unflushed_metadata_write == !flushed);
      CHECK(hk_cs_needs_memory_flush(pre) == !flushed);
   } else {
      CHECK(!pre || !pre->has_unflushed_metadata_write);
   }

   PROC(CmdEndRendering)(cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));

   if (force_spill) {
      /* Nothing else is in the stream, so the flush comes for the metadata. */
      CHECK(!pre->has_unflushed_metadata_write);
      CHECK(pre->memory_flush_end);
      CHECK(((const uint32_t *)pre->memory_flush_end)[-1] == M5_MEMORY_FLUSH);
   }
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   for (unsigned i = 0; i < COLORS; ++i)
      destroy_target(&targets[i]);
}

int
main(void)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(((PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance"))(
            &instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   CHECK(agx_chip_g17_m5(dev->dev.chip));

   VkCommandPool pool;
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   static const struct {
      const char *name;
      VkAttachmentLoadOp op;
   } loads[] = {
      {"load", VK_ATTACHMENT_LOAD_OP_LOAD},
      {"clear", VK_ATTACHMENT_LOAD_OP_CLEAR},
      {"any", VK_ATTACHMENT_LOAD_OP_DONT_CARE},
   };
   for (unsigned forced = 0; forced < 2; ++forced) {
      force_spill = forced;
      for (unsigned samples = 2; samples <= 4; samples *= 2) {
         for (unsigned i = 0; i < ARRAY_SIZE(loads); ++i) {
            char name[64];
            snprintf(name, sizeof(name), "%s %ux %s%s",
                     agx_chip_name(dev->dev.chip), samples, loads[i].name,
                     forced ? " spilled" : "");
            context = name;
            check_pass(pool, samples, loads[i].op);
            printf("%s: pass\n", name);
         }
      }
   }

   context = "teardown";
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
