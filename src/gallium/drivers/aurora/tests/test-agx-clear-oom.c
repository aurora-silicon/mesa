/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* st/mesa draws a scissored clear, and a pixel transfer with a PBO, as a quad
 * and uploads the constants of its shader. Without GPU memory for them the
 * operation is lost with GL_OUT_OF_MEMORY, or done another way, and the program
 * goes on (pipe_upload_constant_buffer0).
 *
 * Under the no-op DRM shim, let the kernel refuse every new upload buffer and
 * repeat the operation until the one in use is full. Smaller allocations still
 * work, so nothing else in the driver runs out first. With memory again, it has
 * to work again.
 *
 * usage: asahi-clear-oom <clear|upload>
 */
#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <xf86drm.h>
#include "drm-uapi/asahi_drm.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

#define EGL_FUNC(type, name)                                                   \
   type name = (type)dlsym(egl, #name);                                        \
   CHECK(name)

#define GL_FUNC(type, name)                                                    \
   type name = (type)eglGetProcAddress(#name);                                 \
   CHECK(name)

/* More than fit into the upload buffers, at 64 bytes of constants each. */
#define REPEATS 20000

/* The size of the driver's upload buffers */
#define UPLOAD_SIZE (1024 * 1024)

static atomic_bool refuse;
static atomic_uint refused, submits;

/* The driver's calls land here: the executable exports it. */
int
drmIoctl(int fd, unsigned long request, void *arg)
{
   if (request == DRM_IOCTL_ASAHI_GEM_CREATE && refuse &&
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

int
main(int argc, char **argv)
{
   CHECK(argc == 2);
   const bool upload = !strcmp(argv[1], "upload");
   CHECK(upload || !strcmp(argv[1], "clear"));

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
   CHECK(eglBindAPI(EGL_OPENGL_ES_API));
   const EGLint attribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
   EGLContext context =
      eglCreateContext(display, NULL, EGL_NO_CONTEXT, attribs);
   CHECK(context != EGL_NO_CONTEXT);
   CHECK(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context));

   GL_FUNC(PFNGLGETSTRINGPROC, glGetString);
   GL_FUNC(PFNGLGETERRORPROC, glGetError);
   GL_FUNC(PFNGLGENTEXTURESPROC, glGenTextures);
   GL_FUNC(PFNGLBINDTEXTUREPROC, glBindTexture);
   GL_FUNC(PFNGLTEXSTORAGE2DPROC, glTexStorage2D);
   GL_FUNC(PFNGLTEXSUBIMAGE2DPROC, glTexSubImage2D);
   GL_FUNC(PFNGLGENBUFFERSPROC, glGenBuffers);
   GL_FUNC(PFNGLBINDBUFFERPROC, glBindBuffer);
   GL_FUNC(PFNGLBUFFERDATAPROC, glBufferData);
   GL_FUNC(PFNGLGENFRAMEBUFFERSPROC, glGenFramebuffers);
   GL_FUNC(PFNGLBINDFRAMEBUFFERPROC, glBindFramebuffer);
   GL_FUNC(PFNGLFRAMEBUFFERTEXTURE2DPROC, glFramebufferTexture2D);
   GL_FUNC(PFNGLCHECKFRAMEBUFFERSTATUSPROC, glCheckFramebufferStatus);
   GL_FUNC(PFNGLENABLEPROC, glEnable);
   GL_FUNC(PFNGLSCISSORPROC, glScissor);
   GL_FUNC(PFNGLCLEARBUFFERFVPROC, glClearBufferfv);
   GL_FUNC(PFNGLFINISHPROC, glFinish);

   /* The test proves nothing on another driver. */
   const char *renderer = (const char *)glGetString(GL_RENDERER);
   CHECK(renderer && strstr(renderer, "Apple"));

   GLuint texture, framebuffer, pbo;
   glGenTextures(1, &texture);
   glBindTexture(GL_TEXTURE_2D, texture);
   glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 256, 256);
   glGenFramebuffers(1, &framebuffer);
   glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                          texture, 0);
   CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   glGenBuffers(1, &pbo);
   glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
   glBufferData(GL_PIXEL_UNPACK_BUFFER, 64 * 64 * 4, NULL, GL_STATIC_DRAW);
   glEnable(GL_SCISSOR_TEST);
   glScissor(16, 16, 64, 64);

   unsigned out_of_memory = 0;
   for (unsigned pass = 0; pass < 3; ++pass) {
      refuse = pass == 1;
      const unsigned before = submits;

      for (unsigned i = 0; i < (refuse ? REPEATS : 1); ++i) {
         if (upload) {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 16, 16, 64, 64, GL_RGBA,
                            GL_UNSIGNED_BYTE, NULL);
         } else {
            const GLfloat color[] = {0.25f, 0.5f, 0.75f, 1.0f};
            glClearBufferfv(GL_COLOR, 0, color);
         }
         const GLenum error = glGetError();
         CHECK(error == GL_NO_ERROR || (refuse && error == GL_OUT_OF_MEMORY));
         out_of_memory += error != GL_NO_ERROR;
      }
      glFinish();
      CHECK(refuse || submits > before);
   }
   CHECK(refused);
   CHECK(upload || out_of_memory);

   printf("PASS %s: %u allocations refused, %u errors\n", argv[1],
          (unsigned)refused, out_of_memory);
   return EXIT_SUCCESS;
}
