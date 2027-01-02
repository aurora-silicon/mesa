/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "varying-glsl-link.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "main/mtypes.h"
#include "pipe/p_screen.h"
#include "util/u_math.h"
#include "ir.h"
#include "gl_nir_linker.h"
#include "glsl_parser_extras.h"
#include "builtin_functions.h"
#include "linker_util.h"
#include "standalone_scaffolding.h"

static void
append_fmt(char *buf, size_t size, size_t *pos, const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   int n = vsnprintf(buf + *pos, size - *pos, fmt, ap);
   va_end(ap);
   if (n < 0 || (size_t)n >= size - *pos) {
      fprintf(stderr, "varying-glsl-link: shader buffer overflow\n");
      exit(1);
   }
   *pos += (size_t)n;
}

bool
agx_test_glsl_link_vec4_varyings(struct pipe_screen *screen,
                                 unsigned vec4_count, bool es3,
                                 unsigned expected_cap, char *info_log,
                                 size_t info_log_size)
{
   char vs_src[8192];
   char fs_src[8192];
   size_t vs_pos = 0;
   size_t fs_pos = 0;

   if (es3) {
      append_fmt(vs_src, sizeof(vs_src), &vs_pos,
                 "#version 300 es\n"
                 "precision highp float;\n"
                 "uniform vec4 u_seed;\n");
      for (unsigned i = 0; i < vec4_count; ++i)
         append_fmt(vs_src, sizeof(vs_src), &vs_pos, "out vec4 v%u;\n", i);
      append_fmt(vs_src, sizeof(vs_src), &vs_pos,
                 "void main() {\n"
                 "  gl_Position = vec4(float(gl_VertexID), 0.0, 0.0, 1.0);\n");
      for (unsigned i = 0; i < vec4_count; ++i)
         append_fmt(vs_src, sizeof(vs_src), &vs_pos,
                    "  v%u = u_seed + vec4(%u.0);\n", i, i);
      append_fmt(vs_src, sizeof(vs_src), &vs_pos, "}\n");

      append_fmt(fs_src, sizeof(fs_src), &fs_pos,
                 "#version 300 es\n"
                 "precision highp float;\n");
      for (unsigned i = 0; i < vec4_count; ++i)
         append_fmt(fs_src, sizeof(fs_src), &fs_pos, "in vec4 v%u;\n", i);
      append_fmt(fs_src, sizeof(fs_src), &fs_pos,
                 "out vec4 o_color;\n"
                 "void main() {\n"
                 "  vec4 s = vec4(0.0);\n");
      for (unsigned i = 0; i < vec4_count; ++i)
         append_fmt(fs_src, sizeof(fs_src), &fs_pos, "  s += v%u;\n", i);
      append_fmt(fs_src, sizeof(fs_src), &fs_pos, "  o_color = s;\n}\n");
   } else {
      append_fmt(vs_src, sizeof(vs_src), &vs_pos,
                 "#version 100\n"
                 "precision highp float;\n"
                 "attribute vec4 a_pos;\n"
                 "uniform vec4 u_seed;\n");
      for (unsigned i = 0; i < vec4_count; ++i)
         append_fmt(vs_src, sizeof(vs_src), &vs_pos, "varying vec4 v%u;\n", i);
      append_fmt(vs_src, sizeof(vs_src), &vs_pos,
                 "void main() {\n"
                 "  float cap_lo[gl_MaxVaryingVectors - %u];\n"
                 "  float cap_hi[%u - gl_MaxVaryingVectors];\n"
                 "  cap_lo[0] = 0.0; cap_hi[0] = 0.0;\n"
                 "  gl_Position = a_pos + vec4(cap_lo[0] + cap_hi[0]);\n",
                 expected_cap - 1, expected_cap + 1);
      for (unsigned i = 0; i < vec4_count; ++i)
         append_fmt(vs_src, sizeof(vs_src), &vs_pos,
                    "  v%u = u_seed + vec4(%u.0);\n", i, i);
      append_fmt(vs_src, sizeof(vs_src), &vs_pos, "}\n");

      append_fmt(fs_src, sizeof(fs_src), &fs_pos,
                 "#version 100\n"
                 "precision highp float;\n");
      for (unsigned i = 0; i < vec4_count; ++i)
         append_fmt(fs_src, sizeof(fs_src), &fs_pos, "varying vec4 v%u;\n", i);
      append_fmt(fs_src, sizeof(fs_src), &fs_pos,
                 "void main() {\n"
                 "  vec4 s = vec4(0.0);\n");
      for (unsigned i = 0; i < vec4_count; ++i)
         append_fmt(fs_src, sizeof(fs_src), &fs_pos, "  s += v%u;\n", i);
      append_fmt(fs_src, sizeof(fs_src), &fs_pos, "  gl_FragColor = s;\n}\n");
   }

   struct gl_context *ctx = (struct gl_context *)calloc(1, sizeof(*ctx));
   if (!ctx) {
      fprintf(stderr, "varying-glsl-link: OOM\n");
      exit(1);
   }

   glsl_type_singleton_init_or_ref();
   initialize_context_to_defaults(ctx, API_OPENGLES2);
   free(ctx->screen);
   ctx->screen = screen;

   ctx->Version = es3 ? 32 : 20;
   ctx->Const.GLSLVersion = es3 ? 320 : 100;
   ctx->Const.GLSLTessLevelsAsInputs = screen->caps.glsl_tess_levels_as_inputs;
   ctx->Const.MaxUserAssignableUniformLocations = 1024;
   ctx->Const.MaxVarying = MIN2(screen->caps.max_varyings, MAX_VARYING);
   ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents =
      screen->shader_caps[MESA_SHADER_VERTEX].max_outputs * 4;
   ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxInputComponents =
      screen->shader_caps[MESA_SHADER_FRAGMENT].max_inputs * 4;
   ctx->Const.Program[MESA_SHADER_VERTEX].MaxCombinedUniformComponents =
      128 * 4;
   ctx->Const.Program[MESA_SHADER_FRAGMENT].MaxCombinedUniformComponents =
      16 * 4;

   _mesa_glsl_builtin_functions_init_or_ref();

   struct gl_shader_program *prog = standalone_create_shader_program();
   prog->IsES = true;
   struct gl_shader *vs =
      standalone_add_shader_source(ctx, prog, GL_VERTEX_SHADER, vs_src);
   struct gl_shader *fs =
      standalone_add_shader_source(ctx, prog, GL_FRAGMENT_SHADER, fs_src);

   _mesa_glsl_compile_shader(ctx, vs, NULL, false, false, true);
   _mesa_glsl_compile_shader(ctx, fs, NULL, false, false, true);
   if (vs->CompileStatus != COMPILE_SUCCESS ||
       fs->CompileStatus != COMPILE_SUCCESS) {
      fprintf(stderr, "GLSL compile failed (vec4=%u, es3=%d):\nVS: %s\nFS: %s\n",
              vec4_count, es3, vs->InfoLog ? vs->InfoLog : "",
              fs->InfoLog ? fs->InfoLog : "");
      exit(1);
   }

   _mesa_clear_shader_program_data(ctx, prog);
   prog->data->LinkStatus = LINKING_SUCCESS;
   link_shaders_init(ctx, prog);
   gl_nir_link_glsl(ctx, prog);

   const bool linked = prog->data->LinkStatus == LINKING_SUCCESS;
   if (info_log && info_log_size > 0) {
      snprintf(info_log, info_log_size, "%s",
               prog->data->InfoLog ? prog->data->InfoLog : "");
   }

   standalone_destroy_shader_program(prog);
   ctx->screen = NULL;
   free(ctx);
   _mesa_glsl_builtin_functions_decref();
   glsl_type_singleton_decref();
   return linked;
}
