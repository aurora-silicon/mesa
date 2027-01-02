/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * What a barrier records behind a render whose shaders stored to memory, while
 * that memory may have a second GPU address (run under the no-op DRM shim, one
 * run per chip).
 *
 * The end of a render leaves such stores in a cache. They can reach memory
 * after a later write through the other address and then replace it for good,
 * so on chips where a flush reaches them
 * (agx_chip_cdm_flush_reaches_render_stores()) a compute command with a launch
 * and the memory-scoped flush has to run between the two
 * (hk_flush_render_stores()).
 *
 * Record a render, a barrier and later work through the API. Check that this
 * command is there, that it waits for the render, and that the later work waits
 * for it. Check also that a barrier records nothing at all without a second
 * address, without a store, and on the chips where the flush does not help.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "hk_render_stores_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>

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

static const char *context = "setup";
static bool failed;

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

#define SIZE   256
#define FORMAT VK_FORMAT_R32_UINT
#define BYTES  (SIZE * SIZE * 4)

#define FRAG    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
#define VERT    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
#define COMPUTE VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
#define XFER    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
#define ALL     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
#define HOST    VK_PIPELINE_STAGE_2_HOST_BIT
#define STORE   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
#define LOAD    VK_ACCESS_2_SHADER_STORAGE_READ_BIT

/* The memory of BUFFER_A, and the second address of it while there is one. */
enum { BUFFER_A, BUFFER_B, NUM_BUFFERS };
static VkBuffer buffers[NUM_BUFFERS];
static VkDescriptorSet sets[NUM_BUFFERS];
static VkDeviceMemory buffer_memory;

/* TARGET is drawn to. Barriers name STORAGE, which no command uses. */
enum { TARGET, STORAGE, NUM_IMAGES };
static VkImage images[NUM_IMAGES];
static VkDeviceMemory image_memory[NUM_IMAGES];
static VkImageView target_view;

static VkCommandPool pool;
static VkPipelineLayout layout;
static VkEvent event;

enum draws { PLAIN, FRAG_STORES, VERT_STORES, NUM_DRAWS };
static VkPipeline draws[NUM_DRAWS], dispatch_pipeline;

/* A second address: a buffer for capture and replay, which maps the memory at
 * an address of its own. */
static void
set_alias(bool alias)
{
   if (!alias) {
      PROC(DestroyBuffer)(device, buffers[BUFFER_B], NULL);
      buffers[BUFFER_B] = VK_NULL_HANDLE;
   } else {
      const VkBufferCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .flags = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
         .size = BYTES,
         .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      };
      CHECK(PROC(CreateBuffer)(device, &info, NULL, &buffers[BUFFER_B]) ==
            VK_SUCCESS);
      CHECK(PROC(BindBufferMemory)(device, buffers[BUFFER_B], buffer_memory,
                                   0) == VK_SUCCESS);
      const VkDescriptorBufferInfo range = {buffers[BUFFER_B], 0,
                                            VK_WHOLE_SIZE};
      const VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = sets[BUFFER_B],
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &range,
      };
      PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   }
   CHECK(p_atomic_read(&dev->va_alias_resources) == (alias ? 1 : 0));
}

static VkCommandBuffer
begin(void)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   return cb;
}

static void
finish(VkCommandBuffer cb)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static void
bind(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipeline pipeline)
{
   const unsigned buffer = buffers[BUFFER_B] ? BUFFER_B : BUFFER_A;
   PROC(CmdBindPipeline)(cb, point, pipeline);
   PROC(CmdBindDescriptorSets)(cb, point, layout, 0, 1, &sets[buffer], 0, NULL);
}

static void
begin_render(VkCommandBuffer cb, VkRenderingFlags flags)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = target_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = flags,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

static void
draw(VkCommandBuffer cb, enum draws what)
{
   bind(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, draws[what]);
   /* The driver may run a small pass of up to HK_FS2CS_MAX_TRIS triangles as a
    * dispatch. Nine instances keep it a render. */
   PROC(CmdDraw)(cb, 3, 9, 0, 0);
}

static void
render(VkCommandBuffer cb, enum draws what, VkRenderingFlags flags)
{
   begin_render(cb, flags);
   draw(cb, what);
   PROC(CmdEndRendering)(cb);
}

static void
dispatch(VkCommandBuffer cb)
{
   bind(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dispatch_pipeline);
   PROC(CmdDispatch)(cb, SIZE * SIZE / 64, 1, 1);
}

/* DISCARD is an image barrier with a transition from UNDEFINED. */
enum kind { MEMORY, BUFFER, IMAGE, DISCARD };

/* A dependency with one barrier. */
struct dep {
   enum kind kind;
   VkPipelineStageFlags2 src;
   VkAccessFlags2 src_access;
   VkPipelineStageFlags2 dst;
   VkAccessFlags2 dst_access;
};

enum record { BARRIER, SET_EVENT, WAIT_EVENT };

static void
depend(VkCommandBuffer cb, const struct dep *d, enum record record)
{
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = d->src,
      .srcAccessMask = d->src_access,
      .dstStageMask = d->dst,
      .dstAccessMask = d->dst_access,
   };
   const VkBufferMemoryBarrier2 buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = d->src,
      .srcAccessMask = d->src_access,
      .dstStageMask = d->dst,
      .dstAccessMask = d->dst_access,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffers[BUFFER_A],
      .size = VK_WHOLE_SIZE,
   };
   const VkImageMemoryBarrier2 image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = d->src,
      .srcAccessMask = d->src_access,
      .dstStageMask = d->dst,
      .dstAccessMask = d->dst_access,
      .oldLayout = d->kind == DISCARD ? VK_IMAGE_LAYOUT_UNDEFINED
                                      : VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = images[STORAGE],
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = d->kind == MEMORY,
      .pMemoryBarriers = &memory,
      .bufferMemoryBarrierCount = d->kind == BUFFER,
      .pBufferMemoryBarriers = &buffer,
      .imageMemoryBarrierCount = d->kind == IMAGE || d->kind == DISCARD,
      .pImageMemoryBarriers = &image,
   };
   switch (record) {
   case BARRIER:
      PROC(CmdPipelineBarrier2)(cb, &info);
      break;
   case SET_EVENT:
      PROC(CmdSetEvent2)(cb, event, &info);
      break;
   case WAIT_EVENT:
      PROC(CmdWaitEvents2)(cb, 1, &event, &info);
      break;
   }
}

/* What the compute streams of a command buffer hold. */
struct totals {
   unsigned streams, launches, flushes;
};

static struct totals
totals(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   struct totals t = {0};
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM) {
         t.streams++;
         t.launches += cs->stats.cmds;
         t.flushes += cs->stats.flushes;
      }
   }
   return t;
}

static bool
same(struct totals a, struct totals b)
{
   return a.streams == b.streams && a.launches == b.launches &&
          a.flushes == b.flushes;
}

static struct hk_cs *
last_render(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   list_for_each_entry_rev(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         return cs;
   }
   return NULL;
}

static bool
waits_for(const struct hk_sync_dep dep[HK_SYNC_NUM_SQ], const struct hk_cs *cs)
{
   const struct hk_cs *cut =
      dep[cs->type == HK_CS_CDM ? HK_SYNC_CDM : HK_SYNC_VDM].cut;
   return cut && cut->sync.seq >= cs->sync.seq;
}

/* The stream that ends, by now, in a launch and the flush that reaches the
 * stores of `render`. */
static struct hk_cs *
flush_after(VkCommandBuffer cb, const struct hk_cs *render)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   struct hk_cs *cs = cmd->current_cs.cs;
   if (!cs || !cs->stats.cmds || !waits_for(cs->sync.dep, render))
      return NULL;
   /* A flush alone hangs the M4: a launch comes before it. */
   return cs->current == (hk_cdm_memory_scope_form(dev) ? cs->memory_flush_end
                                                        : cs->strong_flush_end)
             ? cs
             : NULL;
}

static void
report(bool ok, const char *what)
{
   printf("%s %s: %s\n", ok ? "ok  " : "FAIL", context, what);
   failed |= !ok;
}

/* Record a dependency that must (not) come with a flush for the stores of
 * `render`, and return the stream of that flush. */
static struct hk_cs *
check_depend(VkCommandBuffer cb, const struct dep *d, enum record record,
             const struct hk_cs *render, bool flush, const char *what)
{
   const struct totals before = totals(cb);
   depend(cb, d, record);
   const struct totals after = totals(cb);

   struct hk_cs *cs = NULL;
   bool ok;
   if (flush) {
      cs = flush_after(cb, render);
      /* Only this one launch, and at most one more record. */
      ok = cs && after.launches <= before.launches + 1 &&
           after.streams <= before.streams + 1;
   } else {
      ok = same(before, after);
   }
   printf("%s %s: %s: %u streams, %u launches, %u flushes added; %s\n",
          ok ? "ok  " : "FAIL", context, what, after.streams - before.streams,
          after.launches - before.launches, after.flushes - before.flushes,
          flush ? "expected a launch and a flush after the render"
                : "expected nothing");
   failed |= !ok;
   return ok ? cs : NULL;
}

enum next { DISPATCH, FILL, RENDER_FRAG, RENDER_VERT };

/* Record later work, which must come after the flush. */
static void
check_next(VkCommandBuffer cb, enum next next, const struct hk_cs *flush)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const void *flushed = flush ? flush->current : NULL;
   const uint32_t cmds = flush ? flush->stats.cmds : 0;
   const struct hk_cs *cs;
   bool ok = true;

   switch (next) {
   case DISPATCH:
   case FILL:
      if (next == DISPATCH) {
         dispatch(cb);
      } else {
         PROC(CmdFillBuffer)(
            cb, buffers[buffers[BUFFER_B] ? BUFFER_B : BUFFER_A], 0, BYTES, 5);
         hk_copy_pending_drain(cmd);
      }
      cs = cmd->current_cs.cs;
      CHECK(cs && cs->stats.cmds);
      if (flush) {
         /* Behind the flush in its stream, or in one that waits for it. */
         ok = cs == flush ? cs->stats.cmds > cmds && cs->current != flushed
                          : waits_for(cs->sync.dep, flush);
      }
      break;
   case RENDER_FRAG:
   case RENDER_VERT:
      render(cb, next == RENDER_FRAG ? FRAG_STORES : VERT_STORES, 0);
      cs = last_render(cb);
      CHECK(cs && cs->stats.cmds);
      if (flush) {
         ok = waits_for(cs->sync.dep, flush) &&
              (next == RENDER_FRAG || waits_for(cs->sync.dep_ta, flush));
      }
      break;
   default:
      UNREACHABLE("no such work");
   }
   if (flush)
      report(ok, "the later work waits for the flush");
}

struct test {
   const char *name;
   enum draws first;
   struct dep dep;
   enum next next;
   /* On chips where a flush reaches the stores, with a second address. */
   bool flush;
};

static const struct test tests[] = {
   {"fragment stores, dispatch",
    FRAG_STORES,
    {MEMORY, FRAG, STORE, COMPUTE, STORE},
    DISPATCH,
    true},
   {"vertex stores, dispatch",
    VERT_STORES,
    {MEMORY, VERT, STORE, COMPUTE, STORE},
    DISPATCH,
    true},
   {"fragment stores, fill",
    FRAG_STORES,
    {MEMORY, FRAG, STORE, XFER, VK_ACCESS_2_TRANSFER_WRITE_BIT},
    FILL,
    true},
   {"fragment stores, fragment stores",
    FRAG_STORES,
    {MEMORY, FRAG, STORE, FRAG, STORE},
    RENDER_FRAG,
    true},
   {"fragment stores, vertex stores",
    FRAG_STORES,
    {MEMORY, FRAG, STORE, VERT, STORE},
    RENDER_VERT,
    true},
   {"vertex stores, fragment stores",
    VERT_STORES,
    {MEMORY, VERT, STORE, FRAG, STORE},
    RENDER_FRAG,
    true},
   {"fragment stores, dispatch that reads",
    FRAG_STORES,
    {MEMORY, FRAG, STORE, COMPUTE, LOAD},
    DISPATCH,
    true},
   {"fragment stores, buffer barrier, dispatch",
    FRAG_STORES,
    {BUFFER, FRAG, STORE, COMPUTE, STORE},
    DISPATCH,
    true},
   {"fragment stores, image barrier, dispatch",
    FRAG_STORES,
    {IMAGE, FRAG, STORE, COMPUTE, STORE},
    DISPATCH,
    true},
   {"fragment stores, image barrier, fragment stores",
    FRAG_STORES,
    {IMAGE, FRAG, STORE, FRAG, STORE},
    RENDER_FRAG,
    true},
   {"fragment stores, full barrier, dispatch",
    FRAG_STORES,
    {MEMORY, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, ALL,
     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
    DISPATCH,
    true},

   /* Nothing was stored, or the barrier does not cover it or its later use. */
   {"no stores, dispatch",
    PLAIN,
    {MEMORY, FRAG, STORE, COMPUTE, STORE},
    DISPATCH,
    false},
   {"no stores, fragment stores",
    PLAIN,
    {MEMORY, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, FRAG, STORE},
    RENDER_FRAG,
    false},
   {"fragment stores, barrier after compute work",
    FRAG_STORES,
    {MEMORY, COMPUTE, STORE, COMPUTE, STORE},
    DISPATCH,
    false},
   {"fragment stores, execution barrier",
    FRAG_STORES,
    {MEMORY, FRAG, 0, COMPUTE, 0},
    DISPATCH,
    false},
};

/* A render, a barrier and later work in one command buffer. A second barrier
 * then finds nothing left to flush. */
static void
check(const struct test *t, bool alias, bool reaches)
{
   VkCommandBuffer cb = begin();
   render(cb, t->first, 0);
   const struct hk_cs *first = last_render(cb);
   CHECK(first && first->stats.cmds);

   const bool flush = t->flush && alias && reaches;
   const bool drain = t->flush && alias &&
                      agx_chip_render_stores_need_host_drain(dev->dev.chip);
   struct hk_cs *cs =
      check_depend(cb, &t->dep, BARRIER, first, flush, "barrier");
   if (cs)
      check_depend(cb, &t->dep, BARRIER, first, false, "the barrier again");
   report(first->drain_render_stores_after == drain,
          drain ? "render marked for host drain"
                : "render not marked for host drain");
   check_next(cb, t->next, cs);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const bool expect_flag =
      agx_chip_render_stores_need_host_drain(dev->dev.chip) && alias &&
      (t->first != PLAIN || t->next == RENDER_FRAG || t->next == RENDER_VERT);
   report(!!(cmd->submit_flags & HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN) ==
             expect_flag,
          expect_flag ? "submit flag records render store drain"
                      : "submit flag stays clear without aliased render store");
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

/* An aliasing barrier names no later access. The next barrier does, and may
 * itself name neither the stores nor the render. One with no source at all
 * still has to make the later work wait for the flush. */
static void
check_chain(bool alias, bool reaches)
{
   static const struct dep aliasing = {MEMORY, FRAG, STORE, ALL, 0};
   static const struct {
      const char *name;
      struct dep dep;
      enum next next;
   } second[] = {
      {"aliasing barrier, then one with the access",
       {MEMORY, ALL, 0, COMPUTE, STORE},
       DISPATCH},
      {"aliasing barrier, then a discard, dispatch",
       {DISCARD, VK_PIPELINE_STAGE_2_NONE, 0, COMPUTE, STORE},
       DISPATCH},
      {"aliasing barrier, then a discard, fragment stores",
       {DISCARD, VK_PIPELINE_STAGE_2_NONE, 0, FRAG, STORE},
       RENDER_FRAG},
      {"aliasing barrier, then a discard, vertex stores",
       {DISCARD, VK_PIPELINE_STAGE_2_NONE, 0, VERT, STORE},
       RENDER_VERT},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(second); ++i) {
      context = second[i].name;
      VkCommandBuffer cb = begin();
      render(cb, FRAG_STORES, 0);
      const struct hk_cs *first = last_render(cb);
      const bool drain =
         alias && agx_chip_render_stores_need_host_drain(dev->dev.chip);
      check_depend(cb, &aliasing, BARRIER, first, false, "aliasing barrier");
      report(!first->drain_render_stores_after,
             "aliasing barrier alone does not mark host drain");
      struct hk_cs *cs = check_depend(cb, &second[i].dep, BARRIER, first,
                                      alias && reaches, "second barrier");
      report(first->drain_render_stores_after == drain,
             drain ? "second barrier marks host drain"
                   : "second barrier leaves host drain clear");
      check_next(cb, second[i].next, cs);
      finish(cb);
   }
}

static void
check_events(bool alias, bool reaches)
{
   static const struct dep dep = {MEMORY, FRAG, STORE, COMPUTE, STORE};

   context = "event";
   VkCommandBuffer cb = begin();
   render(cb, FRAG_STORES, 0);
   const struct hk_cs *first = last_render(cb);
   depend(cb, &dep, SET_EVENT);
   struct hk_cs *cs =
      check_depend(cb, &dep, WAIT_EVENT, first, alias && reaches,
                   "wait for the event");
   const bool drain =
      alias && agx_chip_render_stores_need_host_drain(dev->dev.chip);
   report(first->drain_render_stores_after == drain,
          drain ? "event wait marks host drain"
                : "event wait leaves host drain clear");
   check_next(cb, DISPATCH, cs);
   finish(cb);
}

/* An open compute stream can take the flush only once it waits for the
 * render. */
static void
check_open_stream(bool alias, bool reaches)
{
   static const struct dep dep = {MEMORY, FRAG, STORE, COMPUTE, STORE};

   context = "unrelated dispatch between render and barrier";
   VkCommandBuffer cb = begin();
   render(cb, FRAG_STORES, 0);
   const struct hk_cs *first = last_render(cb);
   dispatch(cb);

   if (alias && reaches) {
      depend(cb, &dep, BARRIER);
      struct hk_cs *cs = flush_after(cb, first);
      report(cs, "a launch and a flush after the render");
      check_next(cb, DISPATCH, cs);
   } else {
      const unsigned launches = totals(cb).launches;
      depend(cb, &dep, BARRIER);
      report(totals(cb).launches == launches, "no launch added");
   }
   finish(cb);
}

/* The later work is in another command buffer, with the barrier in either: the
 * first one ends with the flush. */
static void
check_split(bool alias, bool reaches, bool barrier_first)
{
   static const struct dep dep = {MEMORY, FRAG, STORE, COMPUTE, STORE};
   const bool flush = alias && reaches;

   context = barrier_first ? "barrier, next command buffer"
                           : "next command buffer, barrier";
   VkCommandBuffer cbs[2] = {begin()};
   render(cbs[0], FRAG_STORES, 0);
   if (barrier_first) {
      check_depend(cbs[0], &dep, BARRIER, last_render(cbs[0]), flush,
                   "barrier");
   }
   CHECK(PROC(EndCommandBuffer)(cbs[0]) == VK_SUCCESS);

   const struct totals t = totals(cbs[0]);
   printf("     %u streams, %u launches, %u flushes in the first\n", t.streams,
          t.launches, t.flushes);
   report(flush ? t.streams == 1 && t.launches == 1 && t.flushes >= 1
                : t.streams == 0,
          flush ? "the first command buffer ends with a launch and a flush"
                : "the first command buffer has no compute work");
   const bool drain =
      alias && agx_chip_render_stores_need_host_drain(dev->dev.chip);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd0, cbs[0]);
   report(last_render(cbs[0])->drain_render_stores_after == drain &&
             !!(cmd0->submit_flags & HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN) ==
                drain,
          drain ? "the first command buffer marks host drain"
                : "the first command buffer leaves host drain clear");

   cbs[1] = begin();
   if (!barrier_first)
      check_depend(cbs[1], &dep, BARRIER, NULL, false, "barrier");
   dispatch(cbs[1]);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cbs[1]);
   const struct hk_cs *cs = cmd->current_cs.cs;
   CHECK(cs && cs->stats.cmds == 1);
   /* The flush is of every kind, so a wait for earlier renders covers it. */
   if (!barrier_first) {
      report((cs->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_GFX) &&
                (cs->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_GFX),
             "the later work waits for earlier command buffers");
   }
   finish(cbs[1]);
   PROC(FreeCommandBuffers)(device, pool, 1, &cbs[0]);
}

/* No work may come between two parts of a suspended render, so the command
 * buffer that resumes it takes the flush, whatever that part draws. */
static void
check_suspended(bool alias, bool reaches)
{
   static const struct dep dep = {MEMORY, FRAG, STORE, COMPUTE, STORE};

   context = "suspended render";
   VkCommandBuffer cbs[2] = {begin()};
   render(cbs[0], FRAG_STORES, VK_RENDERING_SUSPENDING_BIT);
   CHECK(PROC(EndCommandBuffer)(cbs[0]) == VK_SUCCESS);
   report(totals(cbs[0]).streams == 0, "no compute work after the first part");
   report(!last_render(cbs[0])->drain_render_stores_after,
          "no host drain after the suspended part");

   cbs[1] = begin();
   render(cbs[1], PLAIN, VK_RENDERING_RESUMING_BIT);
   const struct hk_cs *resumed = last_render(cbs[1]);
   struct hk_cs *cs =
      check_depend(cbs[1], &dep, BARRIER, resumed, alias && reaches,
                   "barrier after the second part");
   const bool drain =
      alias && agx_chip_render_stores_need_host_drain(dev->dev.chip);
   report(resumed->drain_render_stores_after == drain,
          drain ? "resumed render marks host drain"
                : "resumed render leaves host drain clear");
   check_next(cbs[1], DISPATCH, cs);
   finish(cbs[1]);
   PROC(FreeCommandBuffers)(device, pool, 1, &cbs[0]);

   /* Both parts in one: the end of it is no longer within the render. */
   context = "suspended and resumed render";
   VkCommandBuffer cb = begin();
   render(cb, FRAG_STORES, VK_RENDERING_SUSPENDING_BIT);
   render(cb, PLAIN, VK_RENDERING_RESUMING_BIT);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   const bool flush = alias && reaches;
   report(totals(cb).launches == (flush ? 1 : 0),
          flush ? "a launch at the end" : "no launch at the end");
   report(last_render(cb)->drain_render_stores_after == drain,
          drain ? "host drain marked at the end"
                : "no host drain at the end");
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

/* A barrier for the host alone records nothing for the stores, and neither does
 * one within the render. The end of the command buffer still does. */
static void
check_kept(bool alias, bool reaches, bool in_render)
{
   static const struct dep host = {MEMORY, FRAG, STORE, HOST,
                                   VK_ACCESS_2_HOST_READ_BIT};
   static const struct dep self = {MEMORY, FRAG, STORE, FRAG, STORE};

   /* The A18 Pro and M5 flush for the host at the end of a submission. */
   context = in_render ? "barrier within the render" : "barrier for the host";
   VkCommandBuffer cb = begin();
   if (in_render) {
      begin_render(cb, 0);
      draw(cb, FRAG_STORES);
      depend(cb, &self, BARRIER);
      draw(cb, PLAIN);
      PROC(CmdEndRendering)(cb);
      report(totals(cb).launches == 0, "no launch within the render");
   } else {
      render(cb, FRAG_STORES, 0);
      check_depend(cb, &host, BARRIER, last_render(cb), false, "barrier");
   }
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   const bool flush = alias && reaches;
   report(totals(cb).launches == (flush ? 1 : 0),
          flush ? "a launch at the end" : "no launch at the end");
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

/* What a recording noted is gone with it. */
static void
check_reset(bool alias)
{
   static const struct dep dep = {MEMORY, FRAG, STORE, COMPUTE, STORE};

   context = "command buffer reset";
   VkCommandBuffer cb = begin();
   render(cb, FRAG_STORES, 0);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   check_depend(cb, &dep, BARRIER, NULL, false,
                alias ? "barrier, second address" : "barrier");
   finish(cb);
}

/* Exercise the Gen17+ host-drain submission path end to end through
 * vkQueueSubmit() under the no-op DRM shim:
 * - intra-CB drain cut splits chunks and waits on the render chunk's point;
 * - an open compute stream before the render is closed so the post-barrier
 *   dispatch lands after the render's drain cut;
 * - a trailing render without signals arms queue->drm.render_stores_drain_point
 *   and the following submit drains and clears it;
 * - a trailing render with a signal drains eagerly before signalling. */
static void
check_host_drain_submit(bool alias)
{
   if (!agx_chip_render_stores_need_host_drain(dev->dev.chip) ||
       agx_chip_is_agx3d(dev->dev.chip))
      return;

   static const struct dep dep = {MEMORY, FRAG, STORE, COMPUTE, STORE};
   VkQueue vk_q;
   PROC(GetDeviceQueue)(device, 0, 0, &vk_q);
   VK_FROM_HANDLE(vk_queue, vq, vk_q);
   struct hk_queue *q = container_of(vq, struct hk_queue, vk);

   VkFence fence;
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   CHECK(PROC(CreateFence)(device, &fence_info, NULL, &fence) == VK_SUCCESS);

   /* 1. Prior dispatch -> render(FRAG_STORES) -> barrier -> dispatch. */
   context = "host drain submit, open stream before render";
   VkCommandBuffer cb = begin();
   dispatch(cb);
   render(cb, FRAG_STORES, 0);
   const struct hk_cs *vdm = last_render(cb);
   depend(cb, &dep, BARRIER);
   dispatch(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   if (alias) {
      report(vdm->drain_render_stores_after, "render marked for drain");
      const struct hk_cs *tail =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      report(tail->type == HK_CS_CDM && tail->sync.seq > vdm->sync.seq,
             "post-barrier dispatch placed in a stream after the render");
   }
   const uint64_t pt0 = q->drm.timeline_value;
   const VkSubmitInfo sub1 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   CHECK(PROC(QueueSubmit)(vk_q, 1, &sub1, fence) == VK_SUCCESS);
   CHECK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX) ==
         VK_SUCCESS);
   CHECK(PROC(ResetFences)(device, 1, &fence) == VK_SUCCESS);
   if (alias) {
      /* Intra-CB drain cut splits into 2 chunks (2 timeline points). */
      report(q->drm.timeline_value >= pt0 + 2,
             "intra-CB drain split submission into separate chunks");
      report(q->drm.render_stores_drain_point == 0,
             "no trailing drain point left after post-barrier dispatch");
   }
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);

   /* 2. Trailing render with no signal arms render_stores_drain_point; next
    * submit drains and clears it. */
   context = "host drain submit, cross-submit lazy drain";
   VkCommandBuffer cb_a = begin();
   render(cb_a, FRAG_STORES, 0);
   CHECK(PROC(EndCommandBuffer)(cb_a) == VK_SUCCESS);
   const VkSubmitInfo sub_a = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb_a,
   };
   CHECK(PROC(QueueSubmit)(vk_q, 1, &sub_a, VK_NULL_HANDLE) == VK_SUCCESS);
   report((q->drm.render_stores_drain_point != 0) == alias,
          alias ? "trailing render armed lazy drain point"
                : "no drain point without alias");

   VkCommandBuffer cb_b = begin();
   dispatch(cb_b);
   CHECK(PROC(EndCommandBuffer)(cb_b) == VK_SUCCESS);
   const VkSubmitInfo sub_b = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb_b,
   };
   CHECK(PROC(QueueSubmit)(vk_q, 1, &sub_b, fence) == VK_SUCCESS);
   CHECK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX) ==
         VK_SUCCESS);
   CHECK(PROC(ResetFences)(device, 1, &fence) == VK_SUCCESS);
   report(q->drm.render_stores_drain_point == 0,
          "subsequent submit cleared lazy drain point");

   /* 3. Trailing render with a signal drains eagerly before signalling. */
   context = "host drain submit, trailing render with signal";
   CHECK(PROC(QueueSubmit)(vk_q, 1, &sub_a, fence) == VK_SUCCESS);
   CHECK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX) ==
         VK_SUCCESS);
   CHECK(PROC(ResetFences)(device, 1, &fence) == VK_SUCCESS);
   report(q->drm.render_stores_drain_point == 0,
          "signalling submit drained eagerly");

   /* 4. Unordered dispatch after a render without a barrier must not split
    * inside the CB; EndCommandBuffer() marks only the tail stream. */
   context = "host drain submit, unordered dispatch without barrier";
   VkCommandBuffer cb_unord = begin();
   render(cb_unord, FRAG_STORES, 0);
   const struct hk_cs *unord_vdm = last_render(cb_unord);
   dispatch(cb_unord);
   CHECK(PROC(EndCommandBuffer)(cb_unord) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd_unord, cb_unord);
   const struct hk_cs *unord_tail =
      list_last_entry(&cmd_unord->control_streams, struct hk_cs, node);
   report(!unord_vdm->drain_render_stores_after,
          "unordered post-render dispatch does not split the render");
   report(unord_tail->type == HK_CS_CDM &&
             unord_tail->drain_render_stores_after == alias,
          alias ? "CB tail stream carries trailing drain"
                : "CB tail stream stays clear without alias");
   const uint64_t pt_unord = q->drm.timeline_value;
   const VkSubmitInfo sub_unord = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb_unord,
   };
   CHECK(PROC(QueueSubmit)(vk_q, 1, &sub_unord, fence) == VK_SUCCESS);
   CHECK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX) ==
         VK_SUCCESS);
   CHECK(PROC(ResetFences)(device, 1, &fence) == VK_SUCCESS);
   report(q->drm.timeline_value == pt_unord + 1,
          "unordered CB stays in a single submission chunk");
   PROC(FreeCommandBuffers)(device, pool, 1, &cb_unord);

   PROC(FreeCommandBuffers)(device, pool, 1, &cb_a);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb_b);
   PROC(DestroyFence)(device, fence, NULL);
}

/* On Gen17+ host-drain chips, a render with shader stores plus an occlusion
 * query whose post_gfx availability stream is deferred and stamped/dropped at
 * EndCommandBuffer() must still preserve drain_render_stores_after and
 * HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN on the surviving stream. */
static void
check_host_drain_oq_end(bool alias)
{
   if (!agx_chip_render_stores_need_host_drain(dev->dev.chip))
      return;

   VkQueryPool qp;
   const VkQueryPoolCreateInfo qp_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_OCCLUSION,
      .queryCount = 2,
   };
   CHECK(PROC(CreateQueryPool)(device, &qp_info, NULL, &qp) == VK_SUCCESS);

   /* 1. Render with shader stores + OQ ending the CB (open post_gfx deferred
    *    and dropped by hk_resolve_deferred_oq_available() -> HK_OQ_STAMPED). */
   context = "host drain end-of-CB with deferred OQ availability";
   VkCommandBuffer cb = begin();
   PROC(CmdResetQueryPool)(cb, qp, 0, 2);
   begin_render(cb, 0);
   PROC(CmdBeginQuery)(cb, qp, 0, 0);
   draw(cb, FRAG_STORES);
   PROC(CmdEndQuery)(cb, qp, 0);
   PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   unsigned marked = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->drain_render_stores_after)
         marked++;
   }
   report(marked == (alias ? 1u : 0u),
          alias ? "surviving stream keeps drain_render_stores_after after OQ drop"
                : "no stream marked without alias");
   report(!!(cmd->submit_flags & HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN) == alias,
          alias ? "submit_flags keeps HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN"
                : "submit_flags stays clear without alias");
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);

   /* 2. Render with shader stores + already-deferred OQ stream at CB tail
    *    (closed via a prior post_gfx flush before EndCommandBuffer). */
   context = "host drain end-of-CB with already-deferred OQ tail";
   VkCommandBuffer cb2 = begin();
   PROC(CmdResetQueryPool)(cb2, qp, 0, 2);
   begin_render(cb2, 0);
   PROC(CmdBeginQuery)(cb2, qp, 0, 0);
   draw(cb2, FRAG_STORES);
   PROC(CmdEndQuery)(cb2, qp, 0);
   PROC(CmdEndRendering)(cb2);
   /* Force post_gfx to close and mark oq_avail_deferred before EndCommandBuffer. */
   VK_FROM_HANDLE(hk_cmd_buffer, cmd2, cb2);
   if (cmd2->state.oq_pending_render)
      hk_flush_oq_pending(cmd2);
   if (cmd2->current_cs.post_gfx)
      hk_cmd_buffer_end_compute_internal(cmd2, &cmd2->current_cs.post_gfx);
   CHECK(PROC(EndCommandBuffer)(cb2) == VK_SUCCESS);
   marked = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd2->control_streams, node) {
      if (cs->drain_render_stores_after)
         marked++;
   }
   report(marked == (alias ? 1u : 0u),
          alias ? "surviving stream keeps drain_render_stores_after after deferred OQ tail drop"
                : "no stream marked without alias (deferred tail)");
   report(!!(cmd2->submit_flags & HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN) == alias,
          alias ? "submit_flags keeps HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN (deferred tail)"
                : "submit_flags stays clear without alias (deferred tail)");
   PROC(FreeCommandBuffers)(device, pool, 1, &cb2);

   PROC(DestroyQueryPool)(device, qp, NULL);
}

/* Submitting a previously render-packed reusable CB alongside a CB carrying
 * HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN must still restore the reusable CB's
 * patched VDM_STREAM_LINK tail (and rebased tables) instead of skipping
 * hk_render_pack_runs() completely. */
static void
check_host_drain_rpack_tail_restore(bool alias)
{
   if (!agx_chip_render_stores_need_host_drain(dev->dev.chip) ||
       agx_chip_is_agx3d(dev->dev.chip) || !alias)
      return;

   context = "host drain restores previously render-packed reusable CB";
   VkQueue vk_q;
   PROC(GetDeviceQueue)(device, 0, 0, &vk_q);
   VK_FROM_HANDLE(vk_queue, vq, vk_q);
   struct hk_queue *q = container_of(vq, struct hk_queue, vk);

   VkCommandBuffer cb_a = begin();
   render(cb_a, PLAIN, 0);
   CHECK(PROC(EndCommandBuffer)(cb_a) == VK_SUCCESS);

   VkCommandBuffer cb_b = begin();
   render(cb_b, PLAIN, 0);
   CHECK(PROC(EndCommandBuffer)(cb_b) == VK_SUCCESS);

   VkCommandBuffer cb_drain = begin();
   render(cb_drain, FRAG_STORES, 0);
   CHECK(PROC(EndCommandBuffer)(cb_drain) == VK_SUCCESS);

   VK_FROM_HANDLE(hk_cmd_buffer, cmd_a, cb_a);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd_b, cb_b);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd_drain, cb_drain);
   CHECK(cmd_drain->submit_flags & HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN);

   /* 1. Direct hk_render_pack_runs() check: pack [cb_a, cb_b], then submit
    *    [cb_a, cb_drain] and verify cb_a's linked tail is restored. */
   struct vk_command_buffer *pair1[2] = {&cmd_a->vk, &cmd_b->vk};
   struct vk_queue_submit sub1 = {
      .command_buffers = pair1,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff1 = {0};
   const bool packed1 = hk_render_pack_runs(dev, q, &sub1, &eff1);
   report(packed1 && cmd_a->render_pack.linked != 0,
          "reusable cb_a render-packed with cb_b");

   struct vk_command_buffer *pair2[2] = {&cmd_a->vk, &cmd_drain->vk};
   struct vk_queue_submit sub2 = {
      .command_buffers = pair2,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff2 = {0};
   const bool packed2 = hk_render_pack_runs(dev, q, &sub2, &eff2);
   report(!packed2 && cmd_a->render_pack.linked == 0 &&
             !cmd_a->render_pack.has_rebased_tables,
          "hk_render_pack_runs skips packing with drain CB and restores cb_a tail");

   /* 2. End-to-end vkQueueSubmit() check: re-pack [cb_a, cb_b] via submit,
    *    then submit [cb_a, cb_drain] and verify may_rpack invokes restore. */
   const VkCommandBuffer vk_pair1[2] = {cb_a, cb_b};
   const VkSubmitInfo vk_sub1 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 2,
      .pCommandBuffers = vk_pair1,
   };
   CHECK(PROC(QueueSubmit)(vk_q, 1, &vk_sub1, VK_NULL_HANDLE) == VK_SUCCESS);
   report(cmd_a->render_pack.linked != 0,
          "vkQueueSubmit render-packed reusable cb_a");

   const VkCommandBuffer vk_pair2[2] = {cb_a, cb_drain};
   const VkSubmitInfo vk_sub2 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 2,
      .pCommandBuffers = vk_pair2,
   };
   CHECK(PROC(QueueSubmit)(vk_q, 1, &vk_sub2, VK_NULL_HANDLE) == VK_SUCCESS);
   report(cmd_a->render_pack.linked == 0 &&
             !cmd_a->render_pack.has_rebased_tables,
          "vkQueueSubmit with drain CB restores cb_a tail");
   CHECK(PROC(QueueWaitIdle)(vk_q) == VK_SUCCESS);

   PROC(FreeCommandBuffers)(device, pool, 1, &cb_a);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb_b);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb_drain);
}

/* Evicted deferred-clear VDM coalescing must never recycle a VDM marked with
 * drain_render_stores_after (which would silently drop the drain marker). */
static void
check_host_drain_evicted_deferred_clear(bool alias)
{
   if (!agx_chip_render_stores_need_host_drain(dev->dev.chip))
      return;

   context = alias ? "evicted deferred-clear VDM keeps drain_render_stores_after"
                   : "evicted deferred-clear VDM control coalesces when unmarked";

   VkImage clear_img2;
   const VkImageCreateInfo img_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   CHECK(PROC(CreateImage)(device, &img_info, NULL, &clear_img2) == VK_SUCCESS);
   VkMemoryRequirements mem_req;
   PROC(GetImageMemoryRequirements)(device, clear_img2, &mem_req);
   VkDeviceMemory clear_mem2;
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mem_req.size,
      .memoryTypeIndex = 0,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc_info, NULL, &clear_mem2) ==
         VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, clear_img2, clear_mem2, 0) == VK_SUCCESS);

   VkImageView clear_view2;
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = clear_img2,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange =
         {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
   };
   CHECK(PROC(CreateImageView)(device, &view_info, NULL, &clear_view2) ==
         VK_SUCCESS);

   VkCommandBuffer cb = begin();
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   VK_FROM_HANDLE(hk_image, target_img, images[TARGET]);
   VK_FROM_HANDLE(hk_image, clear_hk_img2, clear_img2);

   const VkImageView views[2] = {target_view, clear_view2};
   struct hk_image *const imgs[2] = {target_img, clear_hk_img2};
   struct hk_cs *vdms[2] = {NULL, NULL};
   for (unsigned i = 0; i < 2; ++i) {
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = views[i],
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rinfo = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea.extent = {SIZE, SIZE},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &rinfo);
      PROC(CmdEndRendering)(cb);
      vdms[i] = list_last_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(vdms[i] && vdms[i]->type == HK_CS_VDM && vdms[i]->stats.cmds == 0);
   }

   /* Move both empty clear-only VDMs into evicted_carry_clears[] (clearing
    * deferred_clear_count as eviction does) so EndCommandBuffer() exercises
    * hk_coalesce_evicted_deferred_clears(). */
   CHECK(vdms[0] != vdms[1]);
   cmd->state.deferred_clear_count = 0;
   cmd->state.evicted_carry_clear_count = 0;
   for (unsigned i = 0; i < 2; ++i) {
      cmd->state.evicted_carry_clears[cmd->state.evicted_carry_clear_count++] =
         (struct hk_deferred_clear){
            .image = imgs[i],
            .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
            .base_mip_level = 0,
            .base_array_layer = 0,
            .vdm_cs = vdms[i],
            .from_gfx = true,
            .non_att_visible = true,
         };
   }
   if (alias)
      vdms[0]->drain_render_stores_after = true;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   unsigned vdm_count = 0, marked = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         vdm_count++;
      if (cs->drain_render_stores_after)
         marked++;
   }
   if (alias) {
      report(vdm_count == 2 && marked == 1 &&
                (cmd->submit_flags & HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN),
             "marked evicted deferred-clear VDM not coalesced and keeps drain flag");
   } else {
      report(vdm_count == 1 && marked == 0,
             "unmarked evicted deferred-clear VDMs coalesce into one VDM");
   }

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyImageView)(device, clear_view2, NULL);
   PROC(DestroyImage)(device, clear_img2, NULL);
   PROC(FreeMemory)(device, clear_mem2, NULL);
}

/* Verify that on Gen17+ host-drain chips:
 * 1. A CDM upload (vkCmdCopyBufferToImage2) to a sparse_ro_only image after a
 *    render pass with shader stores takes ZERO host drains and ZERO submit
 *    splits when alias_live == 0 (even if sparse_ro_img_alias_live > 0).
 * 2. A VDM stream tagged with sparse_ro_vdm_drain submits as a single chunk
 *    when sparse_ro_img_alias_live == 0 and splits/drains only once
 *    sparse_ro_img_alias_live > 0. */
static void
check_host_drain_sparse_ro_xfer(bool alias)
{
   if (alias || !agx_chip_render_stores_need_host_drain(dev->dev.chip) ||
       agx_chip_is_agx3d(dev->dev.chip) || !dev->host_alias.dynamic)
      return;

   VkQueue vk_q;
   PROC(GetDeviceQueue)(device, 0, 0, &vk_q);
   VK_FROM_HANDLE(vk_queue, vq, vk_q);
   struct hk_queue *q = container_of(vq, struct hk_queue, vk);

   VkImage sparse_ro_img = VK_NULL_HANDLE;
   const VkImageCreateInfo img_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   CHECK(PROC(CreateImage)(device, &img_info, NULL, &sparse_ro_img) ==
         VK_SUCCESS);
   VK_FROM_HANDLE(hk_image, hk_ro_img, sparse_ro_img);
   CHECK(hk_image_is_sparse_ro_only(hk_ro_img));

   VkFence fence;
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   CHECK(PROC(CreateFence)(device, &fence_info, NULL, &fence) == VK_SUCCESS);

   context = "host drain: sparse_ro_only CDM upload after render stores";
   p_atomic_set(&dev->sparse_ro_img_alias_live, 1);
   VkCommandBuffer cb = begin();
   render(cb, FRAG_STORES, 0);
   const struct hk_cs *vdm = last_render(cb);
   const VkBufferImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {16, 16, 1},
   };
   const VkCopyBufferToImageInfo2 copy_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = buffers[BUFFER_A],
      .dstImage = sparse_ro_img,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   PROC(CmdCopyBufferToImage2)(cb, &copy_info);
   dispatch(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   report(!vdm->drain_render_stores_after && !vdm->sparse_ro_vdm_drain,
          "sparse_ro_only CDM upload leaves prior render unmarked");
   report(!(cmd->submit_flags & (HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN |
                                 HK_CMD_SUBMIT_HAS_SPARSE_RO_VDM_DRAIN)),
          "sparse_ro_only CDM upload leaves drain submit flags clear");

   const uint64_t pt0 = q->drm.timeline_value;
   const VkSubmitInfo sub = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   CHECK(PROC(QueueSubmit)(vk_q, 1, &sub, fence) == VK_SUCCESS);
   CHECK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX) ==
         VK_SUCCESS);
   CHECK(PROC(ResetFences)(device, 1, &fence) == VK_SUCCESS);
   report(q->drm.timeline_value == pt0 + 1,
          "sparse_ro_only CDM upload submits as one chunk without host drain");
   p_atomic_set(&dev->sparse_ro_img_alias_live, 0);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);

   /* 2. Submit-time gating of sparse_ro_vdm_drain on sparse_ro_img_alias_live. */
   context = "host drain: sparse_ro_vdm_drain submit-time gating";
   cb = begin();
   render(cb, PLAIN, 0);
   struct hk_cs *ro_vdm = (struct hk_cs *)last_render(cb);
   ro_vdm->sparse_ro_vdm_drain = true;
   dispatch(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   cmd = hk_cmd_buffer_from_handle(cb);
   report((cmd->submit_flags & HK_CMD_SUBMIT_HAS_SPARSE_RO_VDM_DRAIN) != 0 &&
             (cmd->submit_flags & HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN) == 0,
          "sparse_ro_vdm_drain recorded in dedicated submit flag");

   const uint64_t pt1 = q->drm.timeline_value;
   CHECK(PROC(QueueSubmit)(vk_q, 1, &sub, fence) == VK_SUCCESS);
   CHECK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX) ==
         VK_SUCCESS);
   CHECK(PROC(ResetFences)(device, 1, &fence) == VK_SUCCESS);
   report(q->drm.timeline_value == pt1 + 1,
          "sparse_ro_vdm_drain does not split when sparse_ro_img_alias_live == 0");

   p_atomic_set(&dev->sparse_ro_img_alias_live, 1);
   const uint64_t pt2 = q->drm.timeline_value;
   CHECK(PROC(QueueSubmit)(vk_q, 1, &sub, fence) == VK_SUCCESS);
   CHECK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX) ==
         VK_SUCCESS);
   CHECK(PROC(ResetFences)(device, 1, &fence) == VK_SUCCESS);
   report(q->drm.timeline_value >= pt2 + 2,
          "sparse_ro_vdm_drain splits and drains when sparse_ro_img_alias_live > 0");
   p_atomic_set(&dev->sparse_ro_img_alias_live, 0);

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyFence)(device, fence, NULL);
   PROC(DestroyImage)(device, sparse_ro_img, NULL);
}

static void
check_all(bool alias, bool reaches)
{
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      context = tests[i].name;
      check(&tests[i], alias, reaches);
   }
   check_chain(alias, reaches);
   check_events(alias, reaches);
   check_open_stream(alias, reaches);
   check_split(alias, reaches, true);
   check_split(alias, reaches, false);
   check_suspended(alias, reaches);
   check_kept(alias, reaches, false);
   check_kept(alias, reaches, true);
   check_reset(alias);
   check_host_drain_submit(alias);
   check_host_drain_sparse_ro_xfer(alias);
   check_host_drain_oq_end(alias);
   check_host_drain_rpack_tail_restore(alias);
   check_host_drain_evicted_deferred_clear(alias);
}

static VkShaderModule
shader_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return module;
}
#define MODULE(name) shader_module(name, sizeof(name))

static VkPipeline
draw_pipeline(VkShaderModule vs, VkShaderModule fs)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *req, bool address)
{
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = address ? &flags : NULL,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &memory) == VK_SUCCESS);
   return memory;
}

struct agx2_patch_race_arg {
   struct hk_device *dev;
   struct vk_command_buffer *cmds[2];
   uint32_t *go;
};

static void *
agx2_patch_race_worker(void *arg)
{
   struct agx2_patch_race_arg *a = arg;
   while (!__atomic_load_n(a->go, __ATOMIC_ACQUIRE))
      ;
   hk_submit_patch_sparse_sites(a->dev, a->cmds, 2);
   return NULL;
}

/* End-to-end AGX2 check: pure-SSBO compute-to-compute barriers emit 0x170/0x1ff
 * when no VA-aliasing resource lives, upgrade to 0xfffff while a capture-and-
 * replay buffer lives (even though sparse_used == 0), upgrade pre-recorded CBs
 * at submit time with sparse_patched idempotence, eagerly upgrade host-event
 * wait CBs at vkEndCommandBuffer, stay safe across 1 -> 0 -> 1 pack-cache
 * transitions and concurrent simultaneous-use patch-vs-pack races, and return
 * new CBs to 0x170/0x1ff once the aliasing buffer is destroyed (0 -> 1 -> 0). */
static void
check_agx2_dispatch_alias_barriers(void)
{
   if (agx_chip_command_stream_generation(dev->dev.chip) !=
       AGX_CS_GENERATION_AGX2)
      return;

   context = "agx2 dispatch va_alias barriers";
   const uint32_t weak_word =
      AGX_CDM_BARRIER_SSBO_WORD | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
   const uint32_t strong_word = 0x1ffu | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
   const uint32_t full_word =
      AGX_CDM_BARRIER_FULL_WORD | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
   const struct dep ssbo = {MEMORY, COMPUTE, STORE, COMPUTE, LOAD | STORE};

   CHECK(p_atomic_read(&dev->sparse_used) == 0);
   CHECK(p_atomic_read(&dev->va_alias_resources) == 0);

   /* 1. Baseline without VA alias: pure-SSBO barrier emits 0x170, tail 0x1ff. */
   VkCommandBuffer cb_pre = begin();
   dispatch(cb_pre);
   depend(cb_pre, &ssbo, BARRIER);
   dispatch(cb_pre);
   CHECK(PROC(EndCommandBuffer)(cb_pre) == VK_SUCCESS);

   struct hk_cmd_buffer *cmd_pre = hk_cmd_buffer_from_handle(cb_pre);
   CHECK(cmd_pre->sparse_sites.size >= 2 * sizeof(struct hk_sparse_site));
   CHECK(p_atomic_read(&cmd_pre->sparse_patched) == 0);
   CHECK((cmd_pre->submit_flags & HK_CMD_SUBMIT_HAS_SPARSE_SITES) != 0);
   CHECK((cmd_pre->submit_flags & HK_CMD_SUBMIT_HAS_SIM_SPARSE_SITES) == 0);
   bool saw_weak = false, saw_strong = false;
   util_dynarray_foreach(&cmd_pre->sparse_sites, struct hk_sparse_site, s) {
      saw_weak |= *s->word == weak_word;
      saw_strong |= *s->word == strong_word;
      CHECK(*s->word == weak_word || *s->word == strong_word);
   }
   CHECK(saw_weak && saw_strong);

   /* 1b. Simultaneous-use CB recorded without VA alias keeps reduced 0x170 /
    *     0x1ff barriers (no eager downgrade) and sets HAS_SIM_SPARSE_SITES so
    *     multi-queue submit packing synchronizes with concurrent patching. */
   VkCommandBuffer cb_sim;
   const VkCommandBufferAllocateInfo sim_alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &sim_alloc, &cb_sim) ==
         VK_SUCCESS);
   const VkCommandBufferBeginInfo sim_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
   };
   CHECK(PROC(BeginCommandBuffer)(cb_sim, &sim_begin) == VK_SUCCESS);
   dispatch(cb_sim);
   depend(cb_sim, &ssbo, BARRIER);
   dispatch(cb_sim);
   CHECK(PROC(EndCommandBuffer)(cb_sim) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd_sim = hk_cmd_buffer_from_handle(cb_sim);
   CHECK(cmd_sim->sparse_sites.size >= 2 * sizeof(struct hk_sparse_site));
   CHECK(p_atomic_read(&cmd_sim->sparse_patched) == 0);
   CHECK((cmd_sim->submit_flags & HK_CMD_SUBMIT_HAS_SPARSE_SITES) != 0);
   CHECK((cmd_sim->submit_flags & HK_CMD_SUBMIT_HAS_SIM_SPARSE_SITES) != 0);
   saw_weak = false;
   saw_strong = false;
   util_dynarray_foreach(&cmd_sim->sparse_sites, struct hk_sparse_site, s) {
      saw_weak |= *s->word == weak_word;
      saw_strong |= *s->word == strong_word;
      CHECK(*s->word == weak_word || *s->word == strong_word);
   }
   CHECK(saw_weak && saw_strong);

   /* 2. Host-event wait CB recorded while va_alias_resources == 0 eagerly
    *    upgrades sparse_sites at vkEndCommandBuffer because dev->may_alias_memory
    *    is true (capture-and-replay enabled on this device). */
   VkEvent host_ev;
   const VkEventCreateInfo host_ev_info = {
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
   };
   CHECK(PROC(CreateEvent)(device, &host_ev_info, NULL, &host_ev) ==
         VK_SUCCESS);
   VkCommandBuffer cb_host = begin();
   const VkMemoryBarrier2 host_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = HOST,
      .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
      .dstStageMask = COMPUTE,
      .dstAccessMask = LOAD,
   };
   const VkDependencyInfo host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &host_mb,
   };
   PROC(CmdWaitEvents2)(cb_host, 1, &host_ev, &host_dep);
   dispatch(cb_host);
   depend(cb_host, &ssbo, BARRIER);
   dispatch(cb_host);
   CHECK(PROC(EndCommandBuffer)(cb_host) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd_host = hk_cmd_buffer_from_handle(cb_host);
   CHECK(cmd_host->state.alias_host_wait);
   CHECK(p_atomic_read(&cmd_host->sparse_patched) == 1);
   CHECK(!(cmd_host->submit_flags &
           (HK_CMD_SUBMIT_HAS_SPARSE_SITES |
            HK_CMD_SUBMIT_HAS_SIM_SPARSE_SITES)));
   util_dynarray_foreach(&cmd_host->sparse_sites, struct hk_sparse_site, s)
      CHECK(*s->word == full_word);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb_host);
   PROC(DestroyEvent)(device, host_ev, NULL);

   /* 3. Create real capture-and-replay buffer -> va_alias_resources == 1,
    *    sparse_used still 0. */
   set_alias(true);
   CHECK(p_atomic_read(&dev->sparse_used) == 0);
   CHECK(p_atomic_read(&dev->va_alias_resources) == 1);

   /* 3a. Newly recorded CB emits 0xfffff directly with zero sparse_sites. */
   VkCommandBuffer cb_alias = begin();
   dispatch(cb_alias);
   depend(cb_alias, &ssbo, BARRIER);
   dispatch(cb_alias);
   CHECK(PROC(EndCommandBuffer)(cb_alias) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd_alias = hk_cmd_buffer_from_handle(cb_alias);
   CHECK(cmd_alias->sparse_sites.size == 0);
   unsigned found_full = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd_alias->control_streams, node) {
      if (cs->type != HK_CS_CDM)
         continue;
      const uint32_t *p = cs->start;
      const uint32_t *end = cs->current;
      for (; p < end; ++p) {
         CHECK(*p != weak_word);
         CHECK(*p != strong_word);
         if (*p == full_word)
            found_full++;
      }
   }
   CHECK(found_full >= 2);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb_alias);

   /* 3b. Pre-recorded CBs (including simultaneous-use, multi-CB packed submit)
    *     submitted now are patched in place to 0xfffff, a second submission
    *     leaves pack_gen unchanged, and submitting them again across a
    *     1 -> 0 -> 1 alias cycle keeps every site patched without pack_gen
    *     churn. */
   VkQueue q;
   PROC(GetDeviceQueue)(device, 0, 0, &q);
   VkCommandBuffer pre_pair[2] = {cb_pre, cb_sim};
   const VkSubmitInfo sub = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 2,
      .pCommandBuffers = pre_pair,
   };
   CHECK(PROC(QueueSubmit)(q, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(q) == VK_SUCCESS);
   util_dynarray_foreach(&cmd_pre->sparse_sites, struct hk_sparse_site, s)
      CHECK(*s->word == full_word);
   util_dynarray_foreach(&cmd_sim->sparse_sites, struct hk_sparse_site, s)
      CHECK(*s->word == full_word);
   CHECK(p_atomic_read(&cmd_pre->sparse_patched) == 1);
   CHECK(p_atomic_read(&cmd_sim->sparse_patched) == 1);
   const uint64_t gen_after_patch = p_atomic_read(&cmd_pre->pack_gen);
   const uint64_t sim_gen_after_patch = p_atomic_read(&cmd_sim->pack_gen);
   CHECK(PROC(QueueSubmit)(q, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(q) == VK_SUCCESS);
   CHECK(p_atomic_read(&cmd_pre->pack_gen) == gen_after_patch);
   CHECK(p_atomic_read(&cmd_sim->pack_gen) == sim_gen_after_patch);

   /* 1 -> 0 -> 1 pack-cache transition with already-patched CBs. */
   set_alias(false);
   CHECK(PROC(QueueSubmit)(q, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(q) == VK_SUCCESS);
   set_alias(true);
   CHECK(PROC(QueueSubmit)(q, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(q) == VK_SUCCESS);
   CHECK(p_atomic_read(&cmd_pre->pack_gen) == gen_after_patch);
   CHECK(p_atomic_read(&cmd_sim->pack_gen) == sim_gen_after_patch);
   util_dynarray_foreach(&cmd_pre->sparse_sites, struct hk_sparse_site, s)
      CHECK(*s->word == full_word);
   util_dynarray_foreach(&cmd_sim->sparse_sites, struct hk_sparse_site, s)
      CHECK(*s->word == full_word);
   PROC(FreeCommandBuffers)(device, pool, 2, pre_pair);

   /* 4. Contrasting negative control (0 -> 1 -> 0): destroy capture-and-replay
    *    buffer; sparse_used stays 0 and new CBs return to 0x170 / 0x1ff. */
   set_alias(false);
   CHECK(p_atomic_read(&dev->sparse_used) == 0);
   CHECK(p_atomic_read(&dev->va_alias_resources) == 0);

   VkCommandBuffer cb_after = begin();
   dispatch(cb_after);
   depend(cb_after, &ssbo, BARRIER);
   dispatch(cb_after);
   CHECK(PROC(EndCommandBuffer)(cb_after) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd_after = hk_cmd_buffer_from_handle(cb_after);
   CHECK(cmd_after->sparse_sites.size >= 2 * sizeof(struct hk_sparse_site));
   saw_weak = false;
   saw_strong = false;
   util_dynarray_foreach(&cmd_after->sparse_sites, struct hk_sparse_site, s) {
      saw_weak |= *s->word == weak_word;
      saw_strong |= *s->word == strong_word;
      CHECK(*s->word == weak_word || *s->word == strong_word);
   }
   CHECK(saw_weak && saw_strong);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb_after);

   /* 5. Concurrent patch-vs-pack stress smoke test on simultaneous-use CB pairs
    *    (exercises the concurrent u_rwlock_wrlock/u_rwlock_rdlock submit path;
    *    race detection requires TSAN). */
   for (unsigned round = 0; round < 16; ++round) {
      VkCommandBuffer pair[2];
      const VkCommandBufferAllocateInfo pair_alloc = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 2,
      };
      CHECK(PROC(AllocateCommandBuffers)(device, &pair_alloc, pair) ==
            VK_SUCCESS);
      for (unsigned k = 0; k < 2; ++k) {
         CHECK(PROC(BeginCommandBuffer)(pair[k], &sim_begin) == VK_SUCCESS);
         dispatch(pair[k]);
         depend(pair[k], &ssbo, BARRIER);
         dispatch(pair[k]);
         CHECK(PROC(EndCommandBuffer)(pair[k]) == VK_SUCCESS);
      }
      struct hk_cmd_buffer *c0 = hk_cmd_buffer_from_handle(pair[0]);
      struct hk_cmd_buffer *c1 = hk_cmd_buffer_from_handle(pair[1]);
      uint32_t go = 0;
      struct agx2_patch_race_arg rarg = {
         .dev = dev,
         .cmds = {&c0->vk, &c1->vk},
         .go = &go,
      };
      pthread_t tid;
      CHECK(pthread_create(&tid, NULL, agx2_patch_race_worker, &rarg) == 0);
      const VkSubmitInfo rsub = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 2,
         .pCommandBuffers = pair,
      };
      __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
      CHECK(PROC(QueueSubmit)(q, 1, &rsub, VK_NULL_HANDLE) == VK_SUCCESS);
      CHECK(pthread_join(tid, NULL) == 0);
      CHECK(PROC(QueueWaitIdle)(q) == VK_SUCCESS);
      CHECK(p_atomic_read(&c0->sparse_patched) == 1);
      CHECK(p_atomic_read(&c1->sparse_patched) == 1);
      util_dynarray_foreach(&c0->sparse_sites, struct hk_sparse_site, s)
         CHECK(*s->word == full_word);
      util_dynarray_foreach(&c1->sparse_sites, struct hk_sparse_site, s)
         CHECK(*s->word == full_word);
      PROC(FreeCommandBuffers)(device, pool, 2, pair);
   }
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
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
   VkPhysicalDeviceBufferDeviceAddressFeaturesEXT bda = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT,
      .bufferDeviceAddress = VK_TRUE,
      .bufferDeviceAddressCaptureReplay = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &bda,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const char *const extension = VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
   VkPhysicalDeviceFeatures supported = {0};
   IPROC(GetPhysicalDeviceFeatures)(pdev, &supported);
   VkPhysicalDeviceFeatures enabled = {
      .vertexPipelineStoresAndAtomics = VK_TRUE,
      .fragmentStoresAndAtomics = VK_TRUE,
      .sparseBinding = supported.sparseBinding,
      .sparseResidencyImage2D = supported.sparseResidencyImage2D,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
      .pEnabledFeatures = &enabled,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   const VkEventCreateInfo event_info = {
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
      .flags = VK_EVENT_CREATE_DEVICE_ONLY_BIT,
   };
   CHECK(PROC(CreateEvent)(device, &event_info, NULL, &event) == VK_SUCCESS);

   VkMemoryRequirements req;
   for (unsigned i = 0; i < NUM_IMAGES; ++i) {
      const VkImageCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = FORMAT,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = i == TARGET ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                              : VK_IMAGE_USAGE_STORAGE_BIT,
      };
      CHECK(PROC(CreateImage)(device, &info, NULL, &images[i]) == VK_SUCCESS);
      PROC(GetImageMemoryRequirements)(device, images[i], &req);
      image_memory[i] = allocate(&req, false);
      CHECK(PROC(BindImageMemory)(device, images[i], image_memory[i], 0) ==
            VK_SUCCESS);
   }
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = images[TARGET],
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view_info, NULL, &target_view) ==
         VK_SUCCESS);

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = BYTES,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffers[BUFFER_A]) ==
         VK_SUCCESS);
   PROC(GetBufferMemoryRequirements)(device, buffers[BUFFER_A], &req);
   /* Room for the alignment of BUFFER_B. */
   req.size = align64(req.size, 65536);
   buffer_memory = allocate(&req, true);
   CHECK(PROC(BindBufferMemory)(device, buffers[BUFFER_A], buffer_memory, 0) ==
         VK_SUCCESS);

   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout set_layout;
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &set_layout) == VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                           NUM_BUFFERS};
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = NUM_BUFFERS,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool set_pool;
   CHECK(PROC(CreateDescriptorPool)(device, &set_pool_info, NULL, &set_pool) ==
         VK_SUCCESS);
   for (unsigned i = 0; i < NUM_BUFFERS; ++i) {
      const VkDescriptorSetAllocateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = set_pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout,
      };
      CHECK(PROC(AllocateDescriptorSets)(device, &info, &sets[i]) ==
            VK_SUCCESS);
   }
   const VkDescriptorBufferInfo range = {buffers[BUFFER_A], 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[BUFFER_A],
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &range,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);

   const VkShaderModule modules[] = {
      MODULE(hk_render_stores_vert),
      MODULE(hk_render_stores_frag),
      MODULE(hk_render_stores_vert_writes),
      MODULE(hk_render_stores_frag_writes),
      MODULE(hk_render_stores_comp),
   };
   draws[PLAIN] = draw_pipeline(modules[0], modules[1]);
   draws[FRAG_STORES] = draw_pipeline(modules[0], modules[3]);
   draws[VERT_STORES] = draw_pipeline(modules[2], modules[1]);
   const VkComputePipelineCreateInfo compute_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = modules[4],
            .pName = "main",
         },
      .layout = layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &compute_info,
                                      NULL, &dispatch_pipeline) == VK_SUCCESS);

   const enum agx_chip chip = dev->dev.chip;
   const bool reaches = agx_chip_cdm_flush_reaches_render_stores(chip);
   printf("%s: a flush %s what a render's shaders stored\n",
          agx_chip_name(chip), reaches ? "reaches" : "does not reach");
   for (unsigned alias = 0; alias < 2; ++alias) {
      printf("%s\n", alias ? "With a second address" : "With one address");
      if (alias)
         set_alias(true);
      check_all(alias, reaches);
   }
   context = "teardown";
   set_alias(false);
   check_agx2_dispatch_alias_barriers();

   PROC(DestroyPipeline)(device, dispatch_pipeline, NULL);
   for (unsigned i = 0; i < NUM_DRAWS; ++i)
      PROC(DestroyPipeline)(device, draws[i], NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(modules); ++i)
      PROC(DestroyShaderModule)(device, modules[i], NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyBuffer)(device, buffers[BUFFER_A], NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyImageView)(device, target_view, NULL);
   for (unsigned i = 0; i < NUM_IMAGES; ++i) {
      PROC(DestroyImage)(device, images[i], NULL);
      PROC(FreeMemory)(device, image_memory[i], NULL);
   }
   PROC(DestroyEvent)(device, event, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
