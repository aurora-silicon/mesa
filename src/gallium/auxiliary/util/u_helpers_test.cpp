/* SPDX-License-Identifier: MIT */

#include "util/macros.h"
#include "util/u_helpers.h"
#include <gtest/gtest.h>

TEST(util_image_view_target, resource_and_binding)
{
   static const struct {
      const char *name;
      enum pipe_texture_target resource;
      bool single_layer, array;
      enum pipe_texture_target expected;
   } cases[] = {
      {"1D", PIPE_TEXTURE_1D, true, false, PIPE_TEXTURE_1D},
      {"1D, array view", PIPE_TEXTURE_1D, false, true, PIPE_TEXTURE_1D_ARRAY},
      {"1D array, one layer", PIPE_TEXTURE_1D_ARRAY, true, false, PIPE_TEXTURE_1D},
      {"1D array, layered", PIPE_TEXTURE_1D_ARRAY, false, true, PIPE_TEXTURE_1D_ARRAY},
      {"2D", PIPE_TEXTURE_2D, true, false, PIPE_TEXTURE_2D},
      {"2D, neither flag set", PIPE_TEXTURE_2D, false, false, PIPE_TEXTURE_2D},
      {"2D, array view", PIPE_TEXTURE_2D, false, true, PIPE_TEXTURE_2D_ARRAY},
      {"2D array, one layer", PIPE_TEXTURE_2D_ARRAY, true, false, PIPE_TEXTURE_2D},
      {"2D array, layered", PIPE_TEXTURE_2D_ARRAY, false, true, PIPE_TEXTURE_2D_ARRAY},
      {"2D array, neither flag set", PIPE_TEXTURE_2D_ARRAY, false, false, PIPE_TEXTURE_2D_ARRAY},
      {"rectangle", PIPE_TEXTURE_RECT, true, false, PIPE_TEXTURE_RECT},
      {"3D, one slice", PIPE_TEXTURE_3D, true, false, PIPE_TEXTURE_2D},
      {"3D, layered", PIPE_TEXTURE_3D, false, false, PIPE_TEXTURE_3D},
      {"cube, one face", PIPE_TEXTURE_CUBE, true, false, PIPE_TEXTURE_2D},
      {"cube, layered", PIPE_TEXTURE_CUBE, false, false, PIPE_TEXTURE_CUBE},
      {"cube, array view", PIPE_TEXTURE_CUBE, false, true, PIPE_TEXTURE_2D_ARRAY},
      {"cube array, one face", PIPE_TEXTURE_CUBE_ARRAY, true, false, PIPE_TEXTURE_2D},
      {"cube array, layered", PIPE_TEXTURE_CUBE_ARRAY, false, false, PIPE_TEXTURE_CUBE_ARRAY},
      {"cube array, array view", PIPE_TEXTURE_CUBE_ARRAY, false, true, PIPE_TEXTURE_2D_ARRAY},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct pipe_resource resource = {};
      struct pipe_image_view view = {};

      resource.target = cases[i].resource;
      view.resource = &resource;
      view.u.tex.single_layer_view = cases[i].single_layer;
      view.u.tex.is_array_view = cases[i].array;

      EXPECT_EQ(util_image_view_target(&view), cases[i].expected) << cases[i].name;
      EXPECT_EQ(util_image_to_sampler_view(&view).target, cases[i].expected) << cases[i].name;
   }
}
