/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Regression reproducers for two OOM hazards in pipe_upload_constant_buffer0()
 * and u_upload_alloc_buffer() (aurora-silicon/mesa#4908):
 *
 * 1. uvbuf-uaf: draw 1 (glDrawArrays with two client arrays) uploads slot 0
 *    into a fresh stream_uploader slab and hits rollover OOM on slot 1, freeing
 *    slot 0's slab while u_vbuf still holds an unreferenced pointer to it.
 *    Draw 2 (glDrawElements with far-apart indices, triggering unroll_indices
 *    without rebinding arrays) hands that freed slab to set_vertex_buffers().
 * 2. pbo-compute: a compute shader with default uniforms runs, then a
 *    MESA_COMPUTE_PBO=1 readback hits OOM in pipe_upload_constant_buffer0(),
 *    unbinding compute cb0 without invalidating ST_NEW_CS_CONSTANTS. Once
 *    memory returns, dispatching the same compute shader without changing
 *    uniforms drops the batch with GL_UNKNOWN_CONTEXT_RESET.
 *
 * usage: asahi-upload-oom-repro <uvbuf-uaf|pbo-compute>
 */
#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glext.h>
#include <xf86drm.h>
#include "drm-uapi/asahi_drm.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

#define EGL_FUNC(t, n)                                                         \
   t n = (t)dlsym(egl, #n);                                                    \
   CHECK(n)

#define LOAD_GL(n)                                                             \
   __typeof__(&n) p_##n = (__typeof__(&n))eglGetProcAddress(#n);               \
   CHECK(p_##n)

#define UPLOAD_SIZE (1024u * 1024u)

static atomic_bool refuse_big;
static atomic_uint refused, submits;

int
drmIoctl(int fd, unsigned long request, void *arg)
{
   if (request == DRM_IOCTL_ASAHI_GEM_CREATE && refuse_big &&
       ((struct drm_asahi_gem_create *)arg)->size >= UPLOAD_SIZE) {
      refused++;
      errno = ENOMEM;
      return -1;
   }

   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   submits += request == DRM_IOCTL_ASAHI_SUBMIT && !ret;
   return ret;
}

static void
run_uvbuf_uaf(PFNEGLGETPROCADDRESSPROC eglGetProcAddress)
{
   LOAD_GL(glGetString);
   LOAD_GL(glGetError);
   LOAD_GL(glCreateShader);
   LOAD_GL(glShaderSource);
   LOAD_GL(glCompileShader);
   LOAD_GL(glGetShaderiv);
   LOAD_GL(glCreateProgram);
   LOAD_GL(glAttachShader);
   LOAD_GL(glLinkProgram);
   LOAD_GL(glGetProgramiv);
   LOAD_GL(glUseProgram);
   LOAD_GL(glGenTextures);
   LOAD_GL(glBindTexture);
   LOAD_GL(glTexStorage2D);
   LOAD_GL(glGenFramebuffers);
   LOAD_GL(glBindFramebuffer);
   LOAD_GL(glFramebufferTexture2D);
   LOAD_GL(glEnableVertexAttribArray);
   LOAD_GL(glVertexAttribPointer);
   LOAD_GL(glDrawArrays);
   LOAD_GL(glDrawElements);
   LOAD_GL(glFinish);

   const char *renderer = (const char *)p_glGetString(GL_RENDERER);
   CHECK(renderer && strstr(renderer, "Apple"));

   const char *vs_src =
      "#version 330 compatibility\n"
      "layout(location = 0) in vec4 a0;\n"
      "layout(location = 1) in vec4 a1;\n"
      "out vec4 vcol;\n"
      "void main() { gl_Position = a0; vcol = a1; }\n";
   const char *fs_src =
      "#version 330 compatibility\n"
      "in vec4 vcol; out vec4 ocol;\n"
      "void main() { ocol = vcol; }\n";
   GLuint vs = p_glCreateShader(GL_VERTEX_SHADER);
   p_glShaderSource(vs, 1, &vs_src, NULL);
   p_glCompileShader(vs);
   GLuint fs = p_glCreateShader(GL_FRAGMENT_SHADER);
   p_glShaderSource(fs, 1, &fs_src, NULL);
   p_glCompileShader(fs);
   GLuint prog = p_glCreateProgram();
   p_glAttachShader(prog, vs);
   p_glAttachShader(prog, fs);
   p_glLinkProgram(prog);
   GLint ok = 0;
   p_glGetProgramiv(prog, GL_LINK_STATUS, &ok);
   CHECK(ok);
   p_glUseProgram(prog);

   GLuint tex, fbo;
   p_glGenTextures(1, &tex);
   p_glBindTexture(GL_TEXTURE_2D, tex);
   p_glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 64, 64);
   p_glGenFramebuffers(1, &fbo);
   p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                            tex, 0);

   uint8_t *arr0 = calloc(700, 16);
   uint8_t *arr1 = calloc(700, 2048);
   CHECK(arr0 && arr1);

   p_glEnableVertexAttribArray(0);
   p_glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 16, arr0);
   p_glEnableVertexAttribArray(1);
   p_glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 2048, arr1);
   CHECK(p_glGetError() == GL_NO_ERROR);

   /* Draw 1: slot 0 gets a fresh 64 KiB slab, slot 1 (1.2 MiB) fails rollover. */
   refused = 0;
   refuse_big = true;
   p_glDrawArrays(GL_TRIANGLES, 0, 600);
   p_glFinish();
   refuse_big = false;
   CHECK(refused > 0);

   /* Reclaim freed struct agx_resource with zeroed memory (refcount == 0). */
   void *spray[16384];
   int n = 0;
   for (size_t sz = 128; sz <= 1024; sz += 16) {
      for (int k = 0; k < 16 && n < 16384; k++)
         spray[n++] = calloc(1, sz);
   }

   /* Draw 2: far-apart indices trigger unroll_indices without rebinding arrays. */
   const unsigned before = submits;
   const GLuint idx[3] = {0, 1, 600};
   p_glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, idx);
   p_glFinish();
   CHECK(submits > before);

   for (int i = 0; i < n; i++)
      free(spray[i]);
   free(arr0);
   free(arr1);
   printf("PASS uvbuf-uaf: %u refused, submits=%u\n", (unsigned)refused,
          (unsigned)submits);
}

static void
run_pbo_compute(PFNEGLGETPROCADDRESSPROC eglGetProcAddress)
{
   LOAD_GL(glGetString);
   LOAD_GL(glGetError);
   LOAD_GL(glGetGraphicsResetStatus);
   LOAD_GL(glCreateShader);
   LOAD_GL(glShaderSource);
   LOAD_GL(glCompileShader);
   LOAD_GL(glGetShaderiv);
   LOAD_GL(glCreateProgram);
   LOAD_GL(glAttachShader);
   LOAD_GL(glLinkProgram);
   LOAD_GL(glGetProgramiv);
   LOAD_GL(glUseProgram);
   LOAD_GL(glGetUniformLocation);
   LOAD_GL(glUniform1uiv);
   LOAD_GL(glGenBuffers);
   LOAD_GL(glBindBuffer);
   LOAD_GL(glBufferData);
   LOAD_GL(glBindBufferBase);
   LOAD_GL(glDispatchCompute);
   LOAD_GL(glGenTextures);
   LOAD_GL(glBindTexture);
   LOAD_GL(glTexStorage2D);
   LOAD_GL(glGenFramebuffers);
   LOAD_GL(glBindFramebuffer);
   LOAD_GL(glFramebufferTexture2D);
   LOAD_GL(glReadPixels);
   LOAD_GL(glFinish);

   const char *renderer = (const char *)p_glGetString(GL_RENDERER);
   CHECK(renderer && strstr(renderer, "Apple"));

   const char *cs_src =
      "#version 430 compatibility\n"
      "layout(local_size_x = 1) in;\n"
      "uniform uint u_vals[16];\n"
      "layout(std430, binding = 0) buffer Out { uint outv[]; };\n"
      "void main() {\n"
      "   uint i = gl_GlobalInvocationID.x & 15u;\n"
      "   outv[i] = u_vals[i] + u_vals[(i + 1u) & 15u];\n"
      "}\n";
   GLuint sh = p_glCreateShader(GL_COMPUTE_SHADER);
   p_glShaderSource(sh, 1, &cs_src, NULL);
   p_glCompileShader(sh);
   GLint ok = 0;
   p_glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
   CHECK(ok);
   GLuint prog = p_glCreateProgram();
   p_glAttachShader(prog, sh);
   p_glLinkProgram(prog);
   p_glGetProgramiv(prog, GL_LINK_STATUS, &ok);
   CHECK(ok);
   p_glUseProgram(prog);

   GLuint vals[16];
   for (unsigned i = 0; i < 16; i++)
      vals[i] = 0x100u + i;
   GLint loc = p_glGetUniformLocation(prog, "u_vals");
   CHECK(loc >= 0);

   GLuint ssbo;
   p_glGenBuffers(1, &ssbo);
   p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
   p_glBufferData(GL_SHADER_STORAGE_BUFFER, 64, NULL, GL_DYNAMIC_COPY);

   GLuint tex, fbo;
   p_glGenTextures(1, &tex);
   p_glBindTexture(GL_TEXTURE_2D, tex);
   p_glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);
   p_glGenFramebuffers(1, &fbo);
   p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                            tex, 0);

   /* Warm up compute PBO shader before refusing allocations. */
   uint8_t pix[16 * 16 * 4];
   p_glReadPixels(0, 0, 16, 16, GL_BGRA, GL_UNSIGNED_BYTE, pix);
   p_glFinish();

   refused = 0;
   unsigned iters = 0;
   for (; iters < 30000 && !refused; iters++) {
      vals[0] = 0x100u + iters;
      p_glUniform1uiv(loc, 16, vals);
      p_glDispatchCompute(1, 1, 1);
      refuse_big = true;
      p_glReadPixels(0, 0, 16, 16, GL_BGRA, GL_UNSIGNED_BYTE, pix);
      refuse_big = false;
      CHECK(p_glGetError() == GL_NO_ERROR);
   }
   p_glFinish();
   CHECK(refused > 0);
   CHECK(p_glGetGraphicsResetStatus() == GL_NO_ERROR);

   /* Dispatch again with memory back and no uniform update. */
   const unsigned before = submits;
   p_glDispatchCompute(1, 1, 1);
   p_glFinish();
   const GLenum reset = p_glGetGraphicsResetStatus();
   CHECK(submits > before);
   CHECK(reset == GL_NO_ERROR);
   printf("PASS pbo-compute: iters=%u refused=%u submits_delta=%u reset=0x%x\n",
          iters, (unsigned)refused, (unsigned)submits - before, reset);
}

int
main(int argc, char **argv)
{
   CHECK(argc == 2);
   const bool uvbuf = !strcmp(argv[1], "uvbuf-uaf");
   const bool pbo = !strcmp(argv[1], "pbo-compute");
   CHECK(uvbuf || pbo);

   void *egl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
   CHECK(egl);
   EGL_FUNC(PFNEGLGETPROCADDRESSPROC, eglGetProcAddress);
   EGL_FUNC(PFNEGLGETPLATFORMDISPLAYPROC, eglGetPlatformDisplay);
   EGL_FUNC(PFNEGLINITIALIZEPROC, eglInitialize);
   EGL_FUNC(PFNEGLBINDAPIPROC, eglBindAPI);
   EGL_FUNC(PFNEGLCREATECONTEXTPROC, eglCreateContext);
   EGL_FUNC(PFNEGLMAKECURRENTPROC, eglMakeCurrent);

   EGLDisplay display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                              EGL_DEFAULT_DISPLAY, NULL);
   CHECK(eglInitialize(display, NULL, NULL));
   CHECK(eglBindAPI(EGL_OPENGL_API));
   const EGLint attribs[] = {
      EGL_CONTEXT_MAJOR_VERSION, 4,
      EGL_CONTEXT_MINOR_VERSION, 3,
      EGL_CONTEXT_OPENGL_PROFILE_MASK,
      EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT,
      EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY,
      EGL_LOSE_CONTEXT_ON_RESET,
      EGL_NONE,
   };
   EGLContext context =
      eglCreateContext(display, NULL, EGL_NO_CONTEXT, attribs);
   CHECK(context != EGL_NO_CONTEXT);
   CHECK(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context));

   if (uvbuf)
      run_uvbuf_uaf(eglGetProcAddress);
   else
      run_pbo_compute(eglGetProcAddress);

   return EXIT_SUCCESS;
}
