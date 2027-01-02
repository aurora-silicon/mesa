/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include <stdlib.h>
#include <string.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/u_inlines.h"
#include "util/u_upload_mgr.h"

namespace {

struct mock_resource {
   struct pipe_resource base;
   uint8_t *data;
   bool destroyed;
};

struct mock_transfer {
   struct pipe_transfer base;
};

struct mock_state {
   struct pipe_screen screen;
   struct pipe_context pipe;

   bool fail_resource_create;
   bool fail_buffer_map;

   unsigned resource_creates;
   unsigned resource_destroys;
   unsigned resource_releases;
   unsigned buffer_maps;
   unsigned buffer_unmaps;

   unsigned set_cb_calls;
   mesa_shader_stage last_cb_stage;
   unsigned last_cb_index;
   bool last_cb_was_null;
   struct pipe_constant_buffer last_cb;
};

static struct mock_state *
screen_state(struct pipe_screen *screen)
{
   return (struct mock_state *)screen;
}

static struct mock_state *
pipe_state(struct pipe_context *pipe)
{
   return screen_state(pipe->screen);
}

static struct pipe_resource *
mock_resource_create(struct pipe_screen *screen,
                     const struct pipe_resource *templ)
{
   struct mock_state *st = screen_state(screen);
   st->resource_creates++;

   if (st->fail_resource_create)
      return NULL;

   struct mock_resource *res = (struct mock_resource *)calloc(1, sizeof(*res));
   if (!res)
      return NULL;

   res->base = *templ;
   pipe_reference_init(&res->base.reference, 1);
   res->base.screen = screen;
   res->data = (uint8_t *)calloc(1, templ->width0);
   if (!res->data) {
      free(res);
      return NULL;
   }
   return &res->base;
}

static void
mock_resource_destroy(struct pipe_screen *screen, struct pipe_resource *pres)
{
   struct mock_state *st = screen_state(screen);
   struct mock_resource *res = (struct mock_resource *)pres;
   st->resource_destroys++;
   res->destroyed = true;
   free(res->data);
   free(res);
}

static void
mock_resource_release(struct pipe_context *pipe, struct pipe_resource *pres)
{
   struct mock_state *st = pipe_state(pipe);
   st->resource_releases++;
   pipe_resource_reference(&pres, NULL);
}

static void *
mock_buffer_map(struct pipe_context *pipe, struct pipe_resource *pres,
                unsigned level, unsigned usage, const struct pipe_box *box,
                struct pipe_transfer **out_transfer)
{
   struct mock_state *st = pipe_state(pipe);
   struct mock_resource *res = (struct mock_resource *)pres;
   st->buffer_maps++;

   if (st->fail_buffer_map) {
      *out_transfer = NULL;
      return NULL;
   }

   struct mock_transfer *xfer = (struct mock_transfer *)calloc(1, sizeof(*xfer));
   if (!xfer) {
      *out_transfer = NULL;
      return NULL;
   }
   xfer->base.resource = pres;
   xfer->base.level = level;
   xfer->base.usage = (enum pipe_map_flags)usage;
   xfer->base.box = *box;
   *out_transfer = &xfer->base;
   return res->data + box->x;
}

static void
mock_transfer_flush_region(struct pipe_context *pipe,
                           struct pipe_transfer *transfer,
                           const struct pipe_box *box)
{
}

static void
mock_buffer_unmap(struct pipe_context *pipe, struct pipe_transfer *transfer)
{
   struct mock_state *st = pipe_state(pipe);
   st->buffer_unmaps++;
   free(transfer);
}

static void
mock_set_constant_buffer(struct pipe_context *pipe, mesa_shader_stage stage,
                         uint index, const struct pipe_constant_buffer *cb)
{
   struct mock_state *st = pipe_state(pipe);
   st->set_cb_calls++;
   st->last_cb_stage = stage;
   st->last_cb_index = index;
   if (cb) {
      st->last_cb_was_null = false;
      st->last_cb = *cb;
   } else {
      st->last_cb_was_null = true;
      memset(&st->last_cb, 0, sizeof(st->last_cb));
   }
}

class u_upload_mgr_test : public ::testing::Test {
protected:
   void SetUp() override
   {
      st = (struct mock_state *)calloc(1, sizeof(*st));
      ASSERT_NE(st, nullptr);

      struct pipe_caps *caps = const_cast<struct pipe_caps *>(&st->screen.caps);
      caps->prefer_real_buffer_in_constbuf0 = true;
      caps->constant_buffer_offset_alignment = 64;
      st->screen.resource_create = mock_resource_create;
      st->screen.resource_destroy = mock_resource_destroy;

      st->pipe.screen = &st->screen;
      st->pipe.resource_release = mock_resource_release;
      st->pipe.buffer_map = mock_buffer_map;
      st->pipe.buffer_unmap = mock_buffer_unmap;
      st->pipe.transfer_flush_region = mock_transfer_flush_region;
      st->pipe.set_constant_buffer = mock_set_constant_buffer;
      st->pipe.const_uploader = u_upload_create(&st->pipe, 4096,
                                                PIPE_BIND_CONSTANT_BUFFER,
                                                PIPE_USAGE_STREAM, 0);
      ASSERT_NE(st->pipe.const_uploader, nullptr);
   }

   void TearDown() override
   {
      u_upload_destroy(st->pipe.const_uploader);
      EXPECT_EQ(st->resource_creates - failed_creates, st->resource_destroys);
      free(st);
   }

   struct mock_state *st = nullptr;
   unsigned failed_creates = 0;
};

TEST_F(u_upload_mgr_test, pipe_upload_constant_buffer0_success)
{
   const float clear_color[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
   struct pipe_constant_buffer cb = {};
   cb.user_buffer = clear_color;
   cb.buffer_size = sizeof(clear_color);

   struct pipe_resource *releasebuf = NULL;
   EXPECT_TRUE(pipe_upload_constant_buffer0(&st->pipe, MESA_SHADER_FRAGMENT,
                                            &cb, &releasebuf));
   EXPECT_EQ(releasebuf, nullptr);
   EXPECT_EQ(st->set_cb_calls, 1u);
   EXPECT_EQ(st->last_cb_stage, MESA_SHADER_FRAGMENT);
   EXPECT_EQ(st->last_cb_index, 0u);
   EXPECT_FALSE(st->last_cb_was_null);
   ASSERT_NE(st->last_cb.buffer, nullptr);
   EXPECT_EQ(st->last_cb.user_buffer, nullptr);
   EXPECT_EQ(st->last_cb.buffer_size, sizeof(clear_color));

   struct mock_resource *res = (struct mock_resource *)st->last_cb.buffer;
   EXPECT_EQ(memcmp(res->data + st->last_cb.buffer_offset,
                    clear_color, sizeof(clear_color)), 0);
}

TEST_F(u_upload_mgr_test, pipe_upload_constant_buffer0_oom)
{
   const float clear_color[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
   struct pipe_constant_buffer cb = {};
   cb.user_buffer = clear_color;
   cb.buffer_size = sizeof(clear_color);

   st->fail_resource_create = true;
   failed_creates = 1;

   struct pipe_resource *releasebuf = (struct pipe_resource *)0x1;
   EXPECT_FALSE(pipe_upload_constant_buffer0(&st->pipe, MESA_SHADER_FRAGMENT,
                                             &cb, &releasebuf));
   EXPECT_EQ(releasebuf, nullptr);
   EXPECT_EQ(st->set_cb_calls, 1u);
   EXPECT_EQ(st->last_cb_stage, MESA_SHADER_FRAGMENT);
   EXPECT_EQ(st->last_cb_index, 0u);
   EXPECT_TRUE(st->last_cb_was_null);
}

TEST_F(u_upload_mgr_test, pipe_upload_constant_buffer0_map_failure)
{
   const float clear_color[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
   struct pipe_constant_buffer cb = {};
   cb.user_buffer = clear_color;
   cb.buffer_size = sizeof(clear_color);

   st->fail_buffer_map = true;

   struct pipe_resource *releasebuf = NULL;
   EXPECT_FALSE(pipe_upload_constant_buffer0(&st->pipe, MESA_SHADER_FRAGMENT,
                                             &cb, &releasebuf));
   EXPECT_EQ(releasebuf, nullptr);
   EXPECT_EQ(st->set_cb_calls, 1u);
   EXPECT_TRUE(st->last_cb_was_null);
   EXPECT_EQ(st->resource_creates, 1u);
   EXPECT_EQ(st->resource_destroys, 1u);
}

TEST_F(u_upload_mgr_test, pipe_upload_constant_buffer0_user_buffer_path)
{
   struct pipe_caps *caps = const_cast<struct pipe_caps *>(&st->screen.caps);
   caps->prefer_real_buffer_in_constbuf0 = false;

   const float clear_color[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
   struct pipe_constant_buffer cb = {};
   cb.user_buffer = clear_color;
   cb.buffer_size = sizeof(clear_color);

   struct pipe_resource *releasebuf = NULL;
   EXPECT_TRUE(pipe_upload_constant_buffer0(&st->pipe, MESA_SHADER_VERTEX,
                                            &cb, &releasebuf));
   EXPECT_EQ(st->resource_creates, 0u);
   EXPECT_EQ(st->set_cb_calls, 1u);
   EXPECT_EQ(st->last_cb_stage, MESA_SHADER_VERTEX);
   EXPECT_FALSE(st->last_cb_was_null);
   EXPECT_EQ(st->last_cb.user_buffer, clear_color);
}

TEST_F(u_upload_mgr_test, u_upload_alloc_oom_rollover_releases_old_buffer)
{
   unsigned offset = 0;
   struct pipe_resource *outbuf = NULL;
   struct pipe_resource *releasebuf = NULL;
   void *ptr = NULL;

   /* Fill the initial 4096-byte upload buffer. */
   u_upload_alloc(st->pipe.const_uploader, 0, 4096, 64,
                  &offset, &outbuf, &releasebuf, &ptr);
   ASSERT_NE(ptr, nullptr);
   ASSERT_NE(outbuf, nullptr);
   EXPECT_EQ(releasebuf, nullptr);
   EXPECT_EQ(st->resource_creates, 1u);
   EXPECT_EQ(st->resource_destroys, 0u);

   /* Next allocation triggers rollover while GPU memory is exhausted. */
   st->fail_resource_create = true;
   failed_creates = 1;
   u_upload_alloc(st->pipe.const_uploader, 0, 16, 64,
                  &offset, &outbuf, &releasebuf, &ptr);
   EXPECT_EQ(ptr, nullptr);
   EXPECT_EQ(outbuf, nullptr);
   EXPECT_EQ(offset, ~0u);
   EXPECT_EQ(releasebuf, nullptr);
   /* The superseded upload buffer must be released, not leaked. */
   EXPECT_EQ(st->resource_releases, 1u);
   EXPECT_EQ(st->resource_destroys, 1u);

   /* Recovery once memory becomes available again. */
   st->fail_resource_create = false;
   u_upload_alloc(st->pipe.const_uploader, 0, 16, 64,
                  &offset, &outbuf, &releasebuf, &ptr);
   ASSERT_NE(ptr, nullptr);
   ASSERT_NE(outbuf, nullptr);
   EXPECT_EQ(releasebuf, nullptr);
   EXPECT_EQ(offset, 0u);
}

TEST_F(u_upload_mgr_test, u_upload_alloc_remap_failure_clears_outbuf)
{
   unsigned offset = 0;
   struct pipe_resource *outbuf = NULL;
   struct pipe_resource *releasebuf = NULL;
   void *ptr = NULL;

   u_upload_alloc(st->pipe.const_uploader, 0, 64, 64,
                  &offset, &outbuf, &releasebuf, &ptr);
   ASSERT_NE(ptr, nullptr);
   ASSERT_NE(outbuf, nullptr);
   u_upload_unmap(st->pipe.const_uploader);

   /* Remap failure on the existing buffer must clear outbuf and ptr. */
   st->fail_buffer_map = true;
   u_upload_alloc(st->pipe.const_uploader, 0, 64, 64,
                  &offset, &outbuf, &releasebuf, &ptr);
   EXPECT_EQ(ptr, nullptr);
   EXPECT_EQ(outbuf, nullptr);
   EXPECT_EQ(offset, ~0u);
   EXPECT_EQ(releasebuf, nullptr);

   /* Recovery once mapping succeeds again. */
   st->fail_buffer_map = false;
   u_upload_alloc(st->pipe.const_uploader, 0, 64, 64,
                  &offset, &outbuf, &releasebuf, &ptr);
   ASSERT_NE(ptr, nullptr);
   ASSERT_NE(outbuf, nullptr);
}

} /* namespace */
