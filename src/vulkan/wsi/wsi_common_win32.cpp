/*
 * Copyright © 2015 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "util/cnd_monotonic.h"
#include "util/os_time.h"
#include "util/u_debug.h"
#include "util/timespec.h"
#include "util/u_thread.h"
#include "vk_format.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_util.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"

#include <dxgi1_4.h>
#include <dxgi1_5.h>
#include <dxgi1_6.h>
#include <d3d11.h>
#include <d3d11_4.h>
#include <directx/d3d12.h>
#include <dxguids/dxguids.h>

#include <dcomp.h>

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wint-to-pointer-cast"      // warning: cast to pointer from integer of different size
#endif

struct wsi_win32;

struct wsi_win32 {
   struct wsi_interface                     base;

   struct wsi_device *wsi;

   const VkAllocationCallbacks *alloc;
   VkPhysicalDevice physical_device;
   struct {
      IDXGIFactory4 *factory;
      IDCompositionDevice *dcomp;
   } dxgi;
   struct {
      mtx_t lock;
      bool lock_init;
      bool init_failed;
      bool allow_tearing;
      bool single_fifo_ordered;
      bool is_aurora_agx;
      uint32_t dev_gen;
      uint32_t max_frame_latency;
      HMODULE d3d11_mod;
      HMODULE dxgi_mod;
      HMODULE d3dcompiler_mod;
      ID3D11Device *dev;
      ID3D11Device5 *dev5;
      ID3D11DeviceContext *ctx;
      ID3D11DeviceContext4 *ctx4;
      IDXGIFactory4 *factory;
      bool blit_init_tried;
      bool blit_ready;
      ID3D11VertexShader *blit_vs;
      ID3D11PixelShader *blit_ps;
      ID3D11RasterizerState *blit_rs;
      ID3D11BlendState *blit_bs;
      ID3D11DepthStencilState *blit_ds;
   } d3d11;
};

enum wsi_win32_image_state {
   WSI_IMAGE_IDLE,
   WSI_IMAGE_DRAWING,
   WSI_IMAGE_QUEUED,
};

struct wsi_win32_image {
   struct wsi_image base;
   enum wsi_win32_image_state state;
   struct wsi_win32_swapchain *chain;
   struct {
      ID3D12Resource *swapchain_res;
   } dxgi;
   struct {
      ID3D11Texture2D *shared_tex;
      ID3D11ShaderResourceView *shared_srv;
      ID3D11Query *copy_query;
      bool copy_pending;
      uint64_t copy_done_val;
   } d3d11;
   struct {
      HDC dc;
      HBITMAP bmp;
      int bmp_row_pitch;
      void *ppvBits;
   } sw;
};

struct wsi_win32_surface {
   VkIcdSurfaceWin32 base;

   /* The first time a swapchain is created against this surface, a DComp
    * target/visual will be created for it and that swapchain will be bound.
    * When a new swapchain is created, we delay changing the visual's content
    * until that swapchain has completed its first present once, otherwise the
    * window will flash white. When the currently-bound swapchain is destroyed,
    * the visual's content is unset.
    */
   IDCompositionTarget *target;
   IDCompositionVisual *visual;
   struct wsi_win32_swapchain *current_swapchain;
};

struct wsi_win32_swapchain {
   struct wsi_swapchain         base;
   IDXGISwapChain3            *dxgi;
   struct {
      bool active;
      bool allow_tearing;
      bool is_child_wnd;
      bool retry_swapchain;
      bool present_err_logged;
      bool needs_format_blit;
      bool gpu_sync_err_logged;
      uint32_t dev_gen;
      DXGI_FORMAT src_format;
      DXGI_FORMAT format;
      IDXGISwapChain1 *swapchain;
      HWND swapchain_hwnd;
      struct wsi_win32_swapchain *next_global;
      bool destroying;
      bool present_stopping;
      uint32_t global_pins;
      ID3D11Texture2D *headless_target;
      struct {
         ID3D11Texture2D *tex;
         ID3D11RenderTargetView *rtv;
      } rtv_cache[8];
      uint32_t rtv_cache_count;
      ID3D11Fence *vk_fence;
      uint64_t vk_fence_id;
      ID3D11Fence *copy_done_fence;
      HANDLE copy_done_event;
      HANDLE present_wait_event;
      uint64_t copy_fence_seq;
      bool present_thread_active;
      bool present_stop;
      thrd_t present_thread;
      mtx_t present_mutex;
      cnd_t present_cond;
      uint32_t present_queue[16];
      uint64_t present_id_queue[16];
      bool present_sync_valid_queue[16];
      VkQueue present_queue_vk[16];
      uint64_t present_fence_id_queue[16];
      uint64_t present_wait_val_queue[16];
      uint32_t present_head;
      uint32_t present_count;
      uint64_t completed_present_id;
      struct u_cnd_monotonic present_wait_cond;
      bool present_wait_cond_init;
      VkResult last_present_result;
      bool has_hdr_metadata;
      DXGI_HDR_METADATA_HDR10 hdr_metadata;
   } d3d11;
   VkColorSpaceKHR             color_space;
   struct wsi_win32           *wsi;
   wsi_win32_surface          *surface;
   mtx_t                      acquire_mutex;
   struct u_cnd_monotonic     acquire_cond;
   uint32_t                   next_acquire_idx;
   uint64_t                     flip_sequence;
   VkResult                     status;
   VkExtent2D                 extent;
   bool                       sw_rb_swap;
   HWND wnd;
   HDC chain_dc;
   struct wsi_win32_image     images[0];
};

VKAPI_ATTR VkBool32 VKAPI_CALL
wsi_GetPhysicalDeviceWin32PresentationSupportKHR(VkPhysicalDevice physicalDevice,
                                                 uint32_t queueFamilyIndex)
{
   VK_FROM_HANDLE(vk_physical_device, pdevice, physicalDevice);
   struct wsi_device *wsi_device = pdevice->wsi_device;
   return (wsi_device->queue_supports_blit & BITFIELD64_BIT(queueFamilyIndex)) != 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
wsi_CreateWin32SurfaceKHR(VkInstance _instance,
                          const VkWin32SurfaceCreateInfoKHR *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkSurfaceKHR *pSurface)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   wsi_win32_surface *surface;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR);

   surface = (wsi_win32_surface *)vk_zalloc2(&instance->alloc, pAllocator, sizeof(*surface), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   if (surface == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   surface->base.base.platform = VK_ICD_WSI_PLATFORM_WIN32;

   surface->base.hinstance = pCreateInfo->hinstance;
   surface->base.hwnd = pCreateInfo->hwnd;

   *pSurface = VkIcdSurfaceBase_to_handle(&surface->base.base);

   return VK_SUCCESS;
}

void
wsi_win32_surface_destroy(VkIcdSurfaceBase *icd_surface, VkInstance _instance,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   wsi_win32_surface *surface = (wsi_win32_surface *)icd_surface;
   if (surface->visual)
      surface->visual->Release();
   if (surface->target)
      surface->target->Release();
   vk_free2(&instance->alloc, pAllocator, icd_surface);
}

static VkResult
wsi_win32_surface_get_support(VkIcdSurfaceBase *surface,
                              struct wsi_device *wsi_device,
                              uint32_t queueFamilyIndex,
                              VkBool32* pSupported)
{
   *pSupported = true;

   return VK_SUCCESS;
}

static bool wsi_win32_d3d11_usable(const struct wsi_device *wsi_device);

static VkResult
wsi_win32_surface_get_capabilities(VkIcdSurfaceBase *surf,
                                   struct wsi_device *wsi_device,
                                   VkSurfaceCapabilities2KHR* caps)
{
   VkIcdSurfaceWin32 *surface = (VkIcdSurfaceWin32 *)surf;

   RECT win_rect;
   if (!GetClientRect(surface->hwnd, &win_rect))
      return VK_ERROR_SURFACE_LOST_KHR;

   caps->surfaceCapabilities.minImageCount = 1;

   if (!wsi_device->sw && wsi_device->win32.get_d3d12_command_queue) {
      /* DXGI doesn't support random presenting order (images need to
       * be presented in the order they were acquired), so we can't
       * expose more than two image per swapchain.
       */
      caps->surfaceCapabilities.minImageCount = caps->surfaceCapabilities.maxImageCount = 2;
   } else if (wsi_win32_d3d11_usable(wsi_device)) {
      /* D3D11/DXGI hardware presentation copies per-image shared staging
       * textures into the FLIP_DISCARD swapchain, so 2..8 images (including
       * triple-buffered MAILBOX) are supported with zero CPU readback.
       */
      caps->surfaceCapabilities.minImageCount = 2;
      caps->surfaceCapabilities.maxImageCount = 8;
   } else {
      caps->surfaceCapabilities.minImageCount = 1;
      /* Software callbacke, there is no real maximum */
      caps->surfaceCapabilities.maxImageCount = 0;
   }

   caps->surfaceCapabilities.currentExtent = {
      (uint32_t)win_rect.right - (uint32_t)win_rect.left,
      (uint32_t)win_rect.bottom - (uint32_t)win_rect.top
   };
   caps->surfaceCapabilities.minImageExtent = { 1u, 1u };
   caps->surfaceCapabilities.maxImageExtent = {
      wsi_device->maxImageDimension2D,
      wsi_device->maxImageDimension2D,
   };

   caps->surfaceCapabilities.supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.maxImageArrayLayers = 1;

   caps->surfaceCapabilities.supportedCompositeAlpha =
      VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR |
      VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR |
      VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR;

   VkImageUsageFlags image_usage = wsi_caps_get_image_usage();

   VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
   if (pdevice->supported_extensions.EXT_attachment_feedback_loop_layout)
      image_usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   VkImageUsageFlags2CreateInfoKHR *usage2 =
      vk_find_struct(caps->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
   if (usage2) {
      usage2->usage = image_usage;
   } else {
      caps->surfaceCapabilities.supportedUsageFlags = image_usage;
   }

   return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_get_capabilities2(VkIcdSurfaceBase *surface,
                                    struct wsi_device *wsi_device,
                                    const void *info_next,
                                    VkSurfaceCapabilities2KHR* caps)
{
   assert(caps->sType == VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR);

   const VkSurfacePresentModeKHR *present_mode =
      (const VkSurfacePresentModeKHR *)vk_find_struct_const(info_next, SURFACE_PRESENT_MODE_KHR);

   VkResult result =
      wsi_win32_surface_get_capabilities(surface, wsi_device,
                                         caps);

   vk_foreach_struct(sType, ext, caps->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR: {
         VkSurfaceProtectedCapabilitiesKHR *protected_cap = (VkSurfaceProtectedCapabilitiesKHR *)ext;
         protected_cap->supportsProtected = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR: {
         /* Unsupported. */
         VkSurfacePresentScalingCapabilitiesEXT *scaling =
            (VkSurfacePresentScalingCapabilitiesEXT *)ext;
         scaling->supportedPresentScaling = 0;
         scaling->supportedPresentGravityX = 0;
         scaling->supportedPresentGravityY = 0;
         scaling->minScaledImageExtent = caps->surfaceCapabilities.minImageExtent;
         scaling->maxScaledImageExtent = caps->surfaceCapabilities.maxImageExtent;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR: {
         VkSurfacePresentModeCompatibilityKHR *compat =
            (VkSurfacePresentModeCompatibilityKHR *)ext;
         if (wsi_win32_d3d11_usable(wsi_device)) {
            /* Our D3D11/DXGI FLIP_DISCARD + ALLOW_TEARING swapchain implements
             * set_present_mode dynamically with zero swapchain recreation. */
            static const VkPresentModeKHR dxgi_modes[] = {
               VK_PRESENT_MODE_IMMEDIATE_KHR,
               VK_PRESENT_MODE_MAILBOX_KHR,
               VK_PRESENT_MODE_FIFO_KHR,
            };
            if (compat->pPresentModes) {
               uint32_t n = MIN2(compat->presentModeCount, (uint32_t)ARRAY_SIZE(dxgi_modes));
               for (uint32_t i = 0; i < n; i++)
                  compat->pPresentModes[i] = dxgi_modes[i];
               compat->presentModeCount = n;
            } else {
               compat->presentModeCount = ARRAY_SIZE(dxgi_modes);
            }
            break;
         }
         /* Unsupported, just report the input present mode. */
         if (compat->pPresentModes) {
            if (compat->presentModeCount) {
               assert(present_mode);
               compat->pPresentModes[0] = present_mode->presentMode;
               compat->presentModeCount = 1;
            }
         } else {
            if (!present_mode)
               wsi_common_vk_warn_once("Use of VkSurfacePresentModeCompatibilityKHR "
                                       "without a VkSurfacePresentModeKHR set. This is an "
                                       "application bug.\n");
            compat->presentModeCount = 1;
         }
         break;
      }

      case VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT: {
         VkPresentTimingSurfaceCapabilitiesEXT *wait = (VkPresentTimingSurfaceCapabilitiesEXT *)ext;

         wait->presentStageQueries = 0;
         wait->presentTimingSupported = VK_FALSE;
         wait->presentAtAbsoluteTimeSupported = VK_FALSE;
         wait->presentAtRelativeTimeSupported = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SWAPCHAIN_FLAGS_SURFACE_CAPABILITIES_EXT: {
         VkSwapchainFlagsSurfaceCapabilitiesEXT *surface_caps = (VkSwapchainFlagsSurfaceCapabilitiesEXT*)ext;
         VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);

         if (pdevice->supported_extensions.EXT_multisampled_render_to_swapchain)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT;
         if (pdevice->supported_extensions.KHR_bind_memory2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_id2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_wait2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_swapchain_mutable_format)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
         if (pdevice->supported_extensions.EXT_present_timing)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
         if (pdevice->supported_extensions.KHR_swapchain_maintenance1 ||
             pdevice->supported_extensions.EXT_swapchain_maintenance1)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_DEFERRED_MEMORY_ALLOCATION_BIT_EXT;
      }
      break;

      default:
         /* Ignored */
         break;
      }
   }

   return result;
}


static const struct {
   VkFormat     format;
} available_surface_formats[] = {
   { VK_FORMAT_B8G8R8A8_UNORM },
   { VK_FORMAT_R8G8B8A8_UNORM },
   { VK_FORMAT_B8G8R8A8_SRGB },
   { VK_FORMAT_R8G8B8A8_SRGB },
};


static void
get_sorted_vk_formats(struct wsi_device *wsi_device, VkFormat *sorted_formats)
{
   for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++)
      sorted_formats[i] = available_surface_formats[i].format;

   if (wsi_device->force_bgra8_unorm_first) {
      for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++) {
         if (sorted_formats[i] == VK_FORMAT_B8G8R8A8_UNORM) {
            sorted_formats[i] = sorted_formats[0];
            sorted_formats[0] = VK_FORMAT_B8G8R8A8_UNORM;
            break;
         }
      }
   }
}

static bool wsi_win32_trace_enabled(void);
static void wsi_win32_diag_log(const char *fmt, ...);

struct wsi_win32_hdr_caps {
   bool hdr10;
   bool scrgb;
};

static bool
wsi_win32_is_hdr_color_space(VkColorSpaceKHR cs)
{
   return cs == VK_COLOR_SPACE_HDR10_ST2084_EXT ||
          cs == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
}

static DXGI_COLOR_SPACE_TYPE
wsi_win32_vk_to_dxgi_color_space(VkColorSpaceKHR cs)
{
   switch (cs) {
   case VK_COLOR_SPACE_HDR10_ST2084_EXT:
      return DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
   case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
      return DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
   case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR:
   default:
      return DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
   }
}

static void
wsi_win32_apply_swapchain_colorspace_dxgi(IDXGISwapChain1 *sc1,
                                          VkColorSpaceKHR vk_cs)
{
   if (!sc1)
      return;
   IDXGISwapChain3 *sc3 = NULL;
   if (FAILED(sc1->QueryInterface(IID_PPV_ARGS(&sc3))) || !sc3)
      return;

   const DXGI_COLOR_SPACE_TYPE dxgi_cs = wsi_win32_vk_to_dxgi_color_space(vk_cs);
   UINT support = 0;
   HRESULT chr = sc3->CheckColorSpaceSupport(dxgi_cs, &support);
   if (SUCCEEDED(chr) &&
       (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) {
      HRESULT shr = sc3->SetColorSpace1(dxgi_cs);
      if (wsi_win32_trace_enabled()) {
         wsi_win32_diag_log("dxgi SetColorSpace1 cs=%u (vk=%d) hr=0x%08lx\n",
                            (unsigned)dxgi_cs, (int)vk_cs, (unsigned long)shr);
      }
   } else if (wsi_win32_is_hdr_color_space(vk_cs) && wsi_win32_trace_enabled()) {
      wsi_win32_diag_log("dxgi CheckColorSpaceSupport cs=%u unsupported hr=0x%08lx flags=0x%x\n",
                         (unsigned)dxgi_cs, (unsigned long)chr, (unsigned)support);
   }
   sc3->Release();
}

static void
wsi_win32_apply_hdr_metadata_dxgi(IDXGISwapChain1 *sc1,
                                  bool has_metadata,
                                  const DXGI_HDR_METADATA_HDR10 *md)
{
   if (!sc1)
      return;
   IDXGISwapChain4 *sc4 = NULL;
   if (FAILED(sc1->QueryInterface(IID_PPV_ARGS(&sc4))) || !sc4)
      return;

   HRESULT hr;
   if (has_metadata && md) {
      DXGI_HDR_METADATA_HDR10 copy = *md;
      hr = sc4->SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, sizeof(copy), &copy);
   } else {
      hr = sc4->SetHDRMetaData(DXGI_HDR_METADATA_TYPE_NONE, 0, NULL);
   }
   if (wsi_win32_trace_enabled()) {
      wsi_win32_diag_log("dxgi SetHDRMetaData has=%d hr=0x%08lx\n",
                         (int)has_metadata, (unsigned long)hr);
   }
   sc4->Release();
}

static void
wsi_win32_adapter_check_output_hdr(IDXGIAdapter *adapter,
                                   HMONITOR hmon,
                                   bool *matched_mon,
                                   bool *output_is_hdr,
                                   bool *saw_any,
                                   bool *first_is_hdr)
{
   if (!adapter || *matched_mon)
      return;
   IDXGIOutput *out = NULL;
   for (UINT i = 0; adapter->EnumOutputs(i, &out) != DXGI_ERROR_NOT_FOUND; i++) {
      if (!out)
         continue;
      IDXGIOutput6 *out6 = NULL;
      if (SUCCEEDED(out->QueryInterface(IID_PPV_ARGS(&out6))) && out6) {
         DXGI_OUTPUT_DESC1 desc = {};
         if (SUCCEEDED(out6->GetDesc1(&desc))) {
            const bool is_hdr =
               (desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
            if (!*saw_any) {
               *saw_any = true;
               *first_is_hdr = is_hdr;
            }
            if (hmon && desc.Monitor == hmon) {
               *matched_mon = true;
               *output_is_hdr = is_hdr;
            }
         }
         out6->Release();
      }
      out->Release();
      out = NULL;
      if (*matched_mon)
         break;
   }
}

static struct wsi_win32_hdr_caps
wsi_win32_query_hdr_support(VkIcdSurfaceBase *icd_surface,
                            struct wsi_device *wsi_device)
{
   struct wsi_win32_hdr_caps caps = { false, false };

   VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
   if (!pdevice || !pdevice->instance->enabled_extensions.EXT_swapchain_colorspace)
      return caps;
   if (!debug_get_bool_option("MESA_VK_WSI_HDR", true))
      return caps;

   struct wsi_win32 *wsi =
      (struct wsi_win32 *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];
   if (!wsi)
      return caps;

   IDXGIAdapter *adapter = NULL;
   IDXGIFactory4 *factory = NULL;
   bool fmt_hdr10 = false;
   bool fmt_scrgb = false;

   if (!wsi_device->sw && wsi_device->win32.get_d3d12_command_queue) {
      factory = wsi->dxgi.factory;
      if (factory) {
         factory->AddRef();
         LUID luid;
         memcpy(&luid, wsi_device->win32.luid, sizeof(luid));
         factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
         fmt_hdr10 = true;
         fmt_scrgb = true;
      }
   } else if (wsi_win32_d3d11_usable(wsi_device)) {
      mtx_lock(&wsi->d3d11.lock);
      if (wsi->d3d11.dev && wsi->d3d11.factory) {
         const UINT req = D3D11_FORMAT_SUPPORT_DISPLAY |
                          D3D11_FORMAT_SUPPORT_RENDER_TARGET;
         UINT sup10 = 0, sup16 = 0;
         if (SUCCEEDED(wsi->d3d11.dev->CheckFormatSupport(
                DXGI_FORMAT_R10G10B10A2_UNORM, &sup10)))
            fmt_hdr10 = ((sup10 & req) == req);
         if (SUCCEEDED(wsi->d3d11.dev->CheckFormatSupport(
                DXGI_FORMAT_R16G16B16A16_FLOAT, &sup16)))
            fmt_scrgb = ((sup16 & req) == req);

         factory = wsi->d3d11.factory;
         factory->AddRef();

         IDXGIDevice *dxgi_dev = NULL;
         if (SUCCEEDED(wsi->d3d11.dev->QueryInterface(IID_PPV_ARGS(&dxgi_dev))) &&
             dxgi_dev) {
            dxgi_dev->GetAdapter(&adapter);
            dxgi_dev->Release();
         }
      }
      mtx_unlock(&wsi->d3d11.lock);
   }

   if ((!fmt_hdr10 && !fmt_scrgb) || (!adapter && !factory)) {
      if (adapter)
         adapter->Release();
      if (factory)
         factory->Release();
      return caps;
   }

   VkIcdSurfaceWin32 *win32_surface = (VkIcdSurfaceWin32 *)icd_surface;
   HMONITOR hmon = NULL;
   if (win32_surface && win32_surface->hwnd && IsWindow(win32_surface->hwnd))
      hmon = MonitorFromWindow(win32_surface->hwnd, MONITOR_DEFAULTTONEAREST);

   bool matched_mon = false;
   bool output_is_hdr = false;
   bool saw_any = false;
   bool first_is_hdr = false;

   wsi_win32_adapter_check_output_hdr(adapter, hmon, &matched_mon,
                                      &output_is_hdr, &saw_any, &first_is_hdr);
   if (!matched_mon && factory) {
      IDXGIAdapter1 *ad1 = NULL;
      for (UINT ai = 0; factory->EnumAdapters1(ai, &ad1) != DXGI_ERROR_NOT_FOUND; ai++) {
         if (ad1) {
            wsi_win32_adapter_check_output_hdr(ad1, hmon, &matched_mon,
                                               &output_is_hdr, &saw_any,
                                               &first_is_hdr);
            ad1->Release();
            ad1 = NULL;
         }
         if (matched_mon)
            break;
      }
   }

   if (adapter)
      adapter->Release();
   if (factory)
      factory->Release();

   /* Only expose HDR formats when the target output actively reports HDR
    * (PQ/BT.2020); SDR displays and headless sessions strictly stay SDR. */
   const bool display_hdr = matched_mon ? output_is_hdr
                                        : (saw_any ? first_is_hdr : false);
   if (display_hdr) {
      caps.hdr10 = fmt_hdr10;
      caps.scrgb = fmt_scrgb;
   }
   return caps;
}

static VkResult
wsi_win32_surface_get_formats(VkIcdSurfaceBase *icd_surface,
                              struct wsi_device *wsi_device,
                              uint32_t* pSurfaceFormatCount,
                              VkSurfaceFormatKHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device, sorted_formats);
   const bool bgra_only = debug_get_bool_option("MESA_VK_WSI_BGRA_ONLY", false);

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats); i++) {
      if (bgra_only &&
          sorted_formats[i] != VK_FORMAT_B8G8R8A8_UNORM &&
          sorted_formats[i] != VK_FORMAT_B8G8R8A8_SRGB)
         continue;
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
         f->format = sorted_formats[i];
         f->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
   }

   if (!bgra_only) {
      const struct wsi_win32_hdr_caps hdr =
         wsi_win32_query_hdr_support(icd_surface, wsi_device);
      if (hdr.hdr10) {
         vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
            f->format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            f->colorSpace = VK_COLOR_SPACE_HDR10_ST2084_EXT;
         }
      }
      if (hdr.scrgb) {
         vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
            f->format = VK_FORMAT_R16G16B16A16_SFLOAT;
            f->colorSpace = VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
         }
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_win32_surface_get_formats2(VkIcdSurfaceBase *icd_surface,
                               struct wsi_device *wsi_device,
                               const void *info_next,
                               uint32_t* pSurfaceFormatCount,
                               VkSurfaceFormat2KHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device, sorted_formats);
   const bool bgra_only = debug_get_bool_option("MESA_VK_WSI_BGRA_ONLY", false);

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats); i++) {
      if (bgra_only &&
          sorted_formats[i] != VK_FORMAT_B8G8R8A8_UNORM &&
          sorted_formats[i] != VK_FORMAT_B8G8R8A8_SRGB)
         continue;
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
         assert(f->sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR);
         f->surfaceFormat.format = sorted_formats[i];
         f->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
   }

   if (!bgra_only) {
      const struct wsi_win32_hdr_caps hdr =
         wsi_win32_query_hdr_support(icd_surface, wsi_device);
      if (hdr.hdr10) {
         vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
            assert(f->sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR);
            f->surfaceFormat.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            f->surfaceFormat.colorSpace = VK_COLOR_SPACE_HDR10_ST2084_EXT;
         }
      }
      if (hdr.scrgb) {
         vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
            assert(f->sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR);
            f->surfaceFormat.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            f->surfaceFormat.colorSpace = VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
         }
      }
   }

   return vk_outarray_status(&out);
}

static const VkPresentModeKHR present_modes_gdi[] = {
   VK_PRESENT_MODE_FIFO_KHR,
};
static const VkPresentModeKHR present_modes_dxgi[] = {
   VK_PRESENT_MODE_IMMEDIATE_KHR,
   VK_PRESENT_MODE_MAILBOX_KHR,
   VK_PRESENT_MODE_FIFO_KHR,
};

static VkResult
wsi_win32_surface_get_present_modes(VkIcdSurfaceBase *surface,
                                    struct wsi_device *wsi_device,
                                    uint32_t* pPresentModeCount,
                                    VkPresentModeKHR* pPresentModes)
{
   const VkPresentModeKHR *array;
   size_t array_size;
   if (wsi_device->sw ||
       (!wsi_device->win32.get_d3d12_command_queue &&
        !wsi_win32_d3d11_usable(wsi_device))) {
      array = present_modes_gdi;
      array_size = ARRAY_SIZE(present_modes_gdi);
   } else {
      array = present_modes_dxgi;
      array_size = ARRAY_SIZE(present_modes_dxgi);
   }

   if (pPresentModes == NULL) {
      *pPresentModeCount = array_size;
      return VK_SUCCESS;
   }

   *pPresentModeCount = MIN2(*pPresentModeCount, array_size);
   typed_memcpy(pPresentModes, array, *pPresentModeCount);

   if (*pPresentModeCount < array_size)
      return VK_INCOMPLETE;
   else
      return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_get_present_rectangles(VkIcdSurfaceBase *surface,
                                      struct wsi_device *wsi_device,
                                      uint32_t* pRectCount,
                                      VkRect2D* pRects)
{
   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, pRects, pRectCount);

   vk_outarray_append_typed(VkRect2D, &out, rect) {
      /* We don't know a size so just return the usual "I don't know." */
      *rect = {
         { 0, 0 },
         { UINT32_MAX, UINT32_MAX },
      };
   }

   return vk_outarray_status(&out);
}

static DXGI_FORMAT
wsi_win32_vk_to_dxgi_format(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      return DXGI_FORMAT_B8G8R8A8_UNORM;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
      return DXGI_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return DXGI_FORMAT_R10G10B10A2_UNORM;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return DXGI_FORMAT_R16G16B16A16_FLOAT;
   default:
      return DXGI_FORMAT_B8G8R8A8_UNORM;
   }
}

static uint32_t
wsi_win32_d3d11_compute_latency(uint32_t image_count, VkPresentModeKHR mode)
{
   static int env_cached = -1;
   if (env_cached < 0) {
      const char *v = getenv("MESA_VK_WSI_D3D11_MAX_LATENCY");
      if (v && v[0]) {
         long parsed = strtol(v, NULL, 10);
         env_cached = (parsed >= 1 && parsed <= 16) ? (int)parsed : 0;
      } else {
         env_cached = 0;
      }
   }
   if (env_cached > 0)
      return (uint32_t)env_cached;

   const uint32_t imgs = MAX2(image_count, 1u);
   if (mode == VK_PRESENT_MODE_IMMEDIATE_KHR ||
       mode == VK_PRESENT_MODE_MAILBOX_KHR)
      return MIN2(imgs, 2u);
   return MIN2(imgs, 3u);
}

static void
wsi_win32_d3d11_set_max_latency_locked(struct wsi_win32 *wsi, uint32_t latency)
{
   if (!wsi || !wsi->d3d11.dev || latency == 0u ||
       wsi->d3d11.max_frame_latency == latency)
      return;
   IDXGIDevice1 *dxgi_dev1 = NULL;
   if (SUCCEEDED(wsi->d3d11.dev->QueryInterface(IID_PPV_ARGS(&dxgi_dev1))) &&
       dxgi_dev1) {
      if (SUCCEEDED(dxgi_dev1->SetMaximumFrameLatency(latency)))
         wsi->d3d11.max_frame_latency = latency;
      dxgi_dev1->Release();
   }
}

static void
wsi_win32_d3d11_release_blit_pipeline_locked(struct wsi_win32 *wsi)
{
   if (wsi->d3d11.blit_ds) {
      wsi->d3d11.blit_ds->Release();
      wsi->d3d11.blit_ds = NULL;
   }
   if (wsi->d3d11.blit_bs) {
      wsi->d3d11.blit_bs->Release();
      wsi->d3d11.blit_bs = NULL;
   }
   if (wsi->d3d11.blit_rs) {
      wsi->d3d11.blit_rs->Release();
      wsi->d3d11.blit_rs = NULL;
   }
   if (wsi->d3d11.blit_ps) {
      wsi->d3d11.blit_ps->Release();
      wsi->d3d11.blit_ps = NULL;
   }
   if (wsi->d3d11.blit_vs) {
      wsi->d3d11.blit_vs->Release();
      wsi->d3d11.blit_vs = NULL;
   }
   wsi->d3d11.blit_init_tried = false;
   wsi->d3d11.blit_ready = false;
}

#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif

static HMODULE
wsi_win32_load_system32_dll(const char *dll_name)
{
   char sysdir[MAX_PATH];
   UINT len = GetSystemDirectoryA(sysdir, sizeof(sysdir));
   if (len > 0 && len < sizeof(sysdir)) {
      char fullpath[MAX_PATH + 64];
      int n = snprintf(fullpath, sizeof(fullpath), "%s\\%s", sysdir, dll_name);
      if (n > 0 && (size_t)n < sizeof(fullpath)) {
         HMODULE mod = LoadLibraryExA(fullpath, NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
         if (!mod)
            mod = LoadLibraryA(fullpath);
         if (mod)
            return mod;
      }
   }
   HMODULE mod = LoadLibraryExA(dll_name, NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
   return mod ? mod : LoadLibraryA(dll_name);
}

static bool
wsi_win32_d3d11_ensure_blit_pipeline_locked(struct wsi_win32 *wsi)
{
   if (wsi->d3d11.blit_ready)
      return true;
   if (wsi->d3d11.blit_init_tried || !wsi->d3d11.dev)
      return false;
   wsi->d3d11.blit_init_tried = true;

   if (!wsi->d3d11.d3dcompiler_mod) {
      wsi->d3d11.d3dcompiler_mod = wsi_win32_load_system32_dll("d3dcompiler_47.dll");
      if (!wsi->d3d11.d3dcompiler_mod)
         wsi->d3d11.d3dcompiler_mod = LoadLibraryA("d3dcompiler_47.dll");
   }
   if (!wsi->d3d11.d3dcompiler_mod)
      return false;

   typedef HRESULT (WINAPI *PFN_D3DCOMPILE)(
      LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO *, ID3DInclude *,
      LPCSTR, LPCSTR, UINT, UINT, ID3DBlob **, ID3DBlob **);
   PFN_D3DCOMPILE compile_fn =
      (PFN_D3DCOMPILE)GetProcAddress(wsi->d3d11.d3dcompiler_mod, "D3DCompile");
   if (!compile_fn)
      return false;

   static const char vs_src[] =
      "float4 main(uint id : SV_VertexID) : SV_Position {\n"
      "   float2 p = float2((id == 2) ? 3.0f : -1.0f, (id == 1) ? -3.0f : 1.0f);\n"
      "   return float4(p, 0.0f, 1.0f);\n"
      "}\n";
   static const char ps_src[] =
      "Texture2D<float4> srcTex : register(t0);\n"
      "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
      "   return srcTex.Load(int3((int)pos.x, (int)pos.y, 0));\n"
      "}\n";

   ID3DBlob *vs_blob = NULL, *ps_blob = NULL;
   HRESULT hr = compile_fn(vs_src, sizeof(vs_src) - 1, "wsi_vs", NULL, NULL,
                           "main", "vs_4_0", 0, 0, &vs_blob, NULL);
   if (SUCCEEDED(hr) && vs_blob) {
      hr = compile_fn(ps_src, sizeof(ps_src) - 1, "wsi_ps", NULL, NULL,
                      "main", "ps_4_0", 0, 0, &ps_blob, NULL);
   }
   if (SUCCEEDED(hr) && vs_blob && ps_blob) {
      hr = wsi->d3d11.dev->CreateVertexShader(
         vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), NULL,
         &wsi->d3d11.blit_vs);
   }
   if (SUCCEEDED(hr) && wsi->d3d11.blit_vs) {
      hr = wsi->d3d11.dev->CreatePixelShader(
         ps_blob->GetBufferPointer(), ps_blob->GetBufferSize(), NULL,
         &wsi->d3d11.blit_ps);
   }
   if (vs_blob) vs_blob->Release();
   if (ps_blob) ps_blob->Release();

   if (SUCCEEDED(hr)) {
      D3D11_RASTERIZER_DESC rd = {};
      rd.FillMode = D3D11_FILL_SOLID;
      rd.CullMode = D3D11_CULL_NONE;
      rd.DepthClipEnable = FALSE;
      hr = wsi->d3d11.dev->CreateRasterizerState(&rd, &wsi->d3d11.blit_rs);
   }
   if (SUCCEEDED(hr)) {
      D3D11_BLEND_DESC bd = {};
      bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
      hr = wsi->d3d11.dev->CreateBlendState(&bd, &wsi->d3d11.blit_bs);
   }
   if (SUCCEEDED(hr)) {
      D3D11_DEPTH_STENCIL_DESC dd = {};
      dd.DepthEnable = FALSE;
      dd.StencilEnable = FALSE;
      hr = wsi->d3d11.dev->CreateDepthStencilState(&dd, &wsi->d3d11.blit_ds);
   }
   if (SUCCEEDED(hr) && wsi->d3d11.blit_vs && wsi->d3d11.blit_ps &&
       wsi->d3d11.blit_rs && wsi->d3d11.blit_bs && wsi->d3d11.blit_ds) {
      wsi->d3d11.blit_ready = true;
      return true;
   }
   wsi_win32_d3d11_release_blit_pipeline_locked(wsi);
   wsi->d3d11.blit_init_tried = true;
   return false;
}

static void
wsi_win32_d3d11_clear_rtv_cache_locked(struct wsi_win32_swapchain *chain)
{
   if (!chain)
      return;
   for (uint32_t i = 0; i < chain->d3d11.rtv_cache_count; i++) {
      if (chain->d3d11.rtv_cache[i].rtv)
         chain->d3d11.rtv_cache[i].rtv->Release();
      chain->d3d11.rtv_cache[i].tex = NULL;
      chain->d3d11.rtv_cache[i].rtv = NULL;
   }
   chain->d3d11.rtv_cache_count = 0;
}

static bool
wsi_win32_d3d11_blit_rgba_to_bgra_locked(struct wsi_win32 *wsi,
                                         struct wsi_win32_swapchain *chain,
                                         ID3D11Texture2D *dst,
                                         ID3D11ShaderResourceView *src_srv,
                                         uint32_t width, uint32_t height)
{
   if (!wsi->d3d11.blit_ready || !wsi->d3d11.dev || !wsi->d3d11.ctx ||
       !dst || !src_srv)
      return false;

   ID3D11RenderTargetView *rtv = NULL;
   bool cached = false;
   if (chain) {
      for (uint32_t i = 0; i < chain->d3d11.rtv_cache_count; i++) {
         if (chain->d3d11.rtv_cache[i].tex == dst &&
             chain->d3d11.rtv_cache[i].rtv != NULL) {
            rtv = chain->d3d11.rtv_cache[i].rtv;
            cached = true;
            break;
         }
      }
   }
   if (!rtv) {
      HRESULT hr = wsi->d3d11.dev->CreateRenderTargetView(dst, NULL, &rtv);
      if (FAILED(hr) || !rtv)
         return false;
      if (chain) {
         if (chain->d3d11.rtv_cache_count >= ARRAY_SIZE(chain->d3d11.rtv_cache))
            wsi_win32_d3d11_clear_rtv_cache_locked(chain);
         uint32_t slot = chain->d3d11.rtv_cache_count++;
         chain->d3d11.rtv_cache[slot].tex = dst;
         chain->d3d11.rtv_cache[slot].rtv = rtv;
         cached = true;
      }
   }

   ID3D11DeviceContext *ctx = wsi->d3d11.ctx;
   D3D11_VIEWPORT vp = {};
   vp.TopLeftX = 0.0f;
   vp.TopLeftY = 0.0f;
   vp.Width = (FLOAT)width;
   vp.Height = (FLOAT)height;
   vp.MinDepth = 0.0f;
   vp.MaxDepth = 1.0f;
   static const FLOAT blend_factor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

   ctx->OMSetRenderTargets(1, &rtv, NULL);
   ctx->RSSetViewports(1, &vp);
   ctx->RSSetState(wsi->d3d11.blit_rs);
   ctx->OMSetBlendState(wsi->d3d11.blit_bs, blend_factor, 0xffffffffu);
   ctx->OMSetDepthStencilState(wsi->d3d11.blit_ds, 0);
   ctx->IASetInputLayout(NULL);
   ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
   ctx->VSSetShader(wsi->d3d11.blit_vs, NULL, 0);
   ctx->PSSetShader(wsi->d3d11.blit_ps, NULL, 0);
   ctx->PSSetShaderResources(0, 1, &src_srv);
   ctx->Draw(3, 0);

   ID3D11ShaderResourceView *null_srv = NULL;
   ID3D11RenderTargetView *null_rtv = NULL;
   ctx->PSSetShaderResources(0, 1, &null_srv);
   ctx->OMSetRenderTargets(1, &null_rtv, NULL);
   if (!cached)
      rtv->Release();
   return true;
}

static bool
wsi_win32_d3d11_create_device_locked(struct wsi_win32 *wsi)
{
   HMODULE d3d11_mod = wsi->d3d11.d3d11_mod;
   bool owns_mod = false;
   if (!d3d11_mod) {
      d3d11_mod = wsi_win32_load_system32_dll("d3d11.dll");
      if (!d3d11_mod) {
         if (wsi_win32_trace_enabled())
            wsi_win32_diag_log("d3d11 init: LoadLibraryEx(System32\\d3d11.dll) failed err=%lu\n",
                               (unsigned long)GetLastError());
         wsi->d3d11.init_failed = true;
         return false;
      }
      owns_mod = true;
   }

   typedef HRESULT (WINAPI *PFN_D3D11_CREATE_DEVICE)(
      IDXGIAdapter *, D3D_DRIVER_TYPE, HMODULE, UINT,
      const D3D_FEATURE_LEVEL *, UINT, UINT,
      ID3D11Device **, D3D_FEATURE_LEVEL *, ID3D11DeviceContext **);
   PFN_D3D11_CREATE_DEVICE create_device =
      (PFN_D3D11_CREATE_DEVICE)GetProcAddress(d3d11_mod, "D3D11CreateDevice");
   if (!create_device) {
      if (owns_mod)
         FreeLibrary(d3d11_mod);
      wsi->d3d11.init_failed = true;
      return false;
   }

   static const D3D_FEATURE_LEVEL fls[] = {
      D3D_FEATURE_LEVEL_11_1,
      D3D_FEATURE_LEVEL_11_0,
      D3D_FEATURE_LEVEL_10_1,
      D3D_FEATURE_LEVEL_10_0,
   };
   /* The swapchain textures are created on this D3D11 device and imported
    * into the Vulkan device through their KMT handles, which only works when
    * both are the same adapter. D3D11CreateDevice(NULL, HARDWARE) picks the
    * default adapter, which on a system whose GPU is render-only (no D3D11
    * driver of its own) is the Microsoft Basic Render Driver: every import
    * then fails and swapchain creation fails with it. Use the DXGI adapter
    * whose LUID is the Vulkan device's, and fall back to the GDI path when
    * there is none or it has no D3D11 device.
    *
    * Always load dxgi.dll and d3d11.dll by full System32 path so drop-in
    * application wrappers (vkd3d-proton, DXVK, AuroraDxgi) next to the
    * executable cannot hijack WSI's internal hardware presentation device. */
   HMODULE dxgi_mod = wsi->d3d11.dxgi_mod;
   bool owns_dxgi = false;
   IDXGIAdapter1 *match = NULL;
   UINT match_vendor_id = 0u;
   const struct wsi_device *wsi_device = wsi->wsi;
   if (wsi_device->win32.luid_valid) {
      typedef HRESULT (WINAPI *PFN_CREATE_DXGI_FACTORY1)(REFIID, void **);
      if (!dxgi_mod) {
         dxgi_mod = wsi_win32_load_system32_dll("dxgi.dll");
         if (dxgi_mod)
            owns_dxgi = true;
      }
      PFN_CREATE_DXGI_FACTORY1 create_factory1 = dxgi_mod ?
         (PFN_CREATE_DXGI_FACTORY1)GetProcAddress(dxgi_mod, "CreateDXGIFactory1") : NULL;
      IDXGIFactory1 *f1 = NULL;
      if (create_factory1 && SUCCEEDED(create_factory1(IID_PPV_ARGS(&f1))) && f1) {
         IDXGIAdapter1 *a = NULL;
         for (UINT i = 0; f1->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; i++) {
            DXGI_ADAPTER_DESC1 desc;
            if (SUCCEEDED(a->GetDesc1(&desc)) &&
                memcmp(&desc.AdapterLuid, wsi_device->win32.luid,
                       sizeof(desc.AdapterLuid)) == 0) {
               match = a;
               match_vendor_id = desc.VendorId;
               break;
            }
            a->Release();
         }
         f1->Release();
      }
   }
   if (!match) {
      if (wsi_win32_trace_enabled())
         wsi_win32_diag_log("d3d11 init: no DXGI adapter matched Vulkan LUID (dxgi_mod=%p)\n",
                            (void *)dxgi_mod);
      if (owns_dxgi)
         FreeLibrary(dxgi_mod);
      if (owns_mod)
         FreeLibrary(d3d11_mod);
      wsi->d3d11.init_failed = true;
      return false;
   }

   ID3D11Device *dev = NULL;
   ID3D11DeviceContext *ctx = NULL;
   HRESULT hr = create_device(match, D3D_DRIVER_TYPE_UNKNOWN, NULL,
                              D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                              fls, ARRAY_SIZE(fls), D3D11_SDK_VERSION,
                              &dev, NULL, &ctx);
   match->Release();
   if (FAILED(hr) || !dev || !ctx) {
      if (wsi_win32_trace_enabled())
         wsi_win32_diag_log("d3d11 init: D3D11CreateDevice failed hr=0x%08lx vid=0x%x\n",
                            (unsigned long)hr, (unsigned)match_vendor_id);
      if (ctx) ctx->Release();
      if (dev) dev->Release();
      if (owns_dxgi)
         FreeLibrary(dxgi_mod);
      if (owns_mod)
         FreeLibrary(d3d11_mod);
      wsi->d3d11.init_failed = true;
      return false;
   }

   IDXGIDevice *dxgi_dev = NULL;
   IDXGIAdapter *adapter = NULL;
   IDXGIFactory4 *factory = NULL;
   BOOL allow_tearing = FALSE;
   uint32_t init_latency =
      wsi_win32_d3d11_compute_latency(3u, VK_PRESENT_MODE_FIFO_KHR);

   if (SUCCEEDED(dev->QueryInterface(IID_PPV_ARGS(&dxgi_dev))) &&
       SUCCEEDED(dxgi_dev->GetAdapter(&adapter)) &&
       SUCCEEDED(adapter->GetParent(IID_PPV_ARGS(&factory)))) {
      IDXGIDevice1 *dxgi_dev1 = NULL;
      if (SUCCEEDED(dxgi_dev->QueryInterface(IID_PPV_ARGS(&dxgi_dev1)))) {
         if (SUCCEEDED(dxgi_dev1->SetMaximumFrameLatency(init_latency)))
            wsi->d3d11.max_frame_latency = init_latency;
         dxgi_dev1->Release();
      }
      IDXGIFactory5 *factory5 = NULL;
      if (SUCCEEDED(factory->QueryInterface(IID_PPV_ARGS(&factory5)))) {
         BOOL tearing = FALSE;
         if (SUCCEEDED(factory5->CheckFeatureSupport(
                DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing)))) {
            allow_tearing = tearing;
         }
         factory5->Release();
      }
   }

   if (adapter) adapter->Release();
   if (dxgi_dev) dxgi_dev->Release();

   if (!factory) {
      ctx->Release();
      dev->Release();
      if (owns_dxgi)
         FreeLibrary(dxgi_mod);
      if (owns_mod)
         FreeLibrary(d3d11_mod);
      wsi->d3d11.init_failed = true;
      return false;
   }

   wsi->d3d11.d3d11_mod = d3d11_mod;
   wsi->d3d11.dxgi_mod = dxgi_mod;
   wsi->d3d11.dev = dev;
   wsi->d3d11.ctx = ctx;
   wsi->d3d11.factory = factory;
   wsi->d3d11.allow_tearing = (allow_tearing != FALSE);
   /* Apple Silicon Aurora WDDM reports VendorId 0x41525541 ("AURA"), 0x106B
    * (Apple Inc.), or legacy synthetic 0x10005. All execute D3D11 and Vulkan
    * submissions on a single ordered Node 0 FIFO with cross-device hardware
    * barriers. */
   wsi->d3d11.is_aurora_agx =
      (match_vendor_id == 0x41525541u || match_vendor_id == 0x106Bu ||
       match_vendor_id == 0x10005u);
   wsi->d3d11.single_fifo_ordered = wsi->d3d11.is_aurora_agx;
   wsi->d3d11.dev5 = NULL;
   wsi->d3d11.ctx4 = NULL;
   HRESULT hr5 = dev->QueryInterface(IID_PPV_ARGS(&wsi->d3d11.dev5));
   HRESULT hr4 = ctx->QueryInterface(IID_PPV_ARGS(&wsi->d3d11.ctx4));
   if (FAILED(hr5) || FAILED(hr4) || !wsi->d3d11.dev5 || !wsi->d3d11.ctx4) {
      if (wsi->d3d11.dev5) { wsi->d3d11.dev5->Release(); wsi->d3d11.dev5 = NULL; }
      if (wsi->d3d11.ctx4) { wsi->d3d11.ctx4->Release(); wsi->d3d11.ctx4 = NULL; }
   }
   wsi->d3d11.dev_gen++;
   wsi->d3d11.init_failed = false;
   if (wsi_win32_trace_enabled()) {
      wsi_win32_diag_log("d3d11 vid=0x%x dev5=%d ctx4=%d tearing=%d fifo=%d\n",
                         (unsigned)match_vendor_id,
                         wsi->d3d11.dev5 != NULL ? 1 : 0,
                         wsi->d3d11.ctx4 != NULL ? 1 : 0,
                         (int)wsi->d3d11.allow_tearing,
                         (int)wsi->d3d11.single_fifo_ordered);
   }
   return true;
}

static bool
wsi_win32_d3d11_recreate_device_locked(struct wsi_win32 *wsi, HRESULT reason)
{
   wsi_win32_diag_log("d3d11 device removed (reason=0x%08lx gen=%u), recreating WSI device\n",
                      (unsigned long)reason, wsi->d3d11.dev_gen);
   wsi_win32_d3d11_release_blit_pipeline_locked(wsi);
   if (wsi->d3d11.ctx4) {
      wsi->d3d11.ctx4->Release();
      wsi->d3d11.ctx4 = NULL;
   }
   if (wsi->d3d11.dev5) {
      wsi->d3d11.dev5->Release();
      wsi->d3d11.dev5 = NULL;
   }
   if (wsi->d3d11.factory) {
      wsi->d3d11.factory->Release();
      wsi->d3d11.factory = NULL;
   }
   if (wsi->d3d11.ctx) {
      wsi->d3d11.ctx->Release();
      wsi->d3d11.ctx = NULL;
   }
   if (wsi->d3d11.dev) {
      wsi->d3d11.dev->Release();
      wsi->d3d11.dev = NULL;
   }
   wsi->d3d11.max_frame_latency = 0u;
   wsi->d3d11.init_failed = false;
   return wsi_win32_d3d11_create_device_locked(wsi);
}

static bool
wsi_win32_d3d11_ensure_device(struct wsi_win32 *wsi)
{
   if (!wsi || !wsi->d3d11.lock_init)
      return false;

   mtx_lock(&wsi->d3d11.lock);
   if (wsi->d3d11.dev && wsi->d3d11.ctx && wsi->d3d11.factory) {
      HRESULT rr = wsi->d3d11.dev->GetDeviceRemovedReason();
      if (SUCCEEDED(rr)) {
         mtx_unlock(&wsi->d3d11.lock);
         return true;
      }
      bool ok = wsi_win32_d3d11_recreate_device_locked(wsi, rr);
      mtx_unlock(&wsi->d3d11.lock);
      return ok;
   }
   if (wsi->d3d11.init_failed) {
      mtx_unlock(&wsi->d3d11.lock);
      return false;
   }

   bool ok = wsi_win32_d3d11_create_device_locked(wsi);
   mtx_unlock(&wsi->d3d11.lock);
   return ok;
}

/* Whether this device presents through the D3D11/DXGI path: asked for by
 * the driver, and a D3D11 device exists on the Vulkan device's own adapter.
 * Otherwise the GDI path presents, and the surface queries report its limits. */
static bool
wsi_win32_d3d11_usable(const struct wsi_device *wsi_device)
{
   if (wsi_device->sw || !wsi_device->win32.use_d3d11_dxgi)
      return false;
   struct wsi_win32 *wsi =
      (struct wsi_win32 *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];
   return wsi_win32_d3d11_ensure_device(wsi);
}

static bool
wsi_win32_d3d11_is_linear_shared(void)
{
   /* Match the layout of the D3D11 driver that backed the shared texture:
    * - Triton/DXVK allocates MISC_SHARED textures with GPU-tiled OPTIMAL layout
    *   (uncompressed, matching this Vulkan driver's OPTIMAL image).
    * - Mesa's native Gallium AuroraD3D11 UMD allocates MISC_SHARED 2D textures
    *   LINEAR (16/128-byte aligned pitch, 64 KiB aligned size) — even when
    *   packaged under the legacy AuroraD3D11Triton_{arm64,ec}.dll filenames.
    * Auto-detect native AuroraD3D11 via its AuroraD3D11IsLinearShared export
    * (with module-name fallback for older native AuroraD3D11.dll builds), while
    * keeping MESA_VK_WSI_D3D11_LINEAR_SHARED as an explicit 0/1 override. */
   bool native_aurora_d3d11 = false;
   if (GetModuleHandleA("dxvk_d3d11.dll") == NULL) {
      static const char *const kAuroraMods[] = {
         "AuroraD3D11Triton_arm64.dll",
         "AuroraD3D11Triton_ec.dll",
         "AuroraD3D11Triton_x86.dll",
         "AuroraD3D11Triton.dll",
         "AuroraD3D11_arm64.dll",
         "AuroraD3D11_ec.dll",
         "AuroraD3D11_x86.dll",
         "AuroraD3D11.dll",
      };
      typedef BOOL (WINAPI *PFN_AuroraD3D11IsLinearShared)(void);
      typedef BOOL (WINAPI *PFN_AuroraD3D11SupportsTiledShared)(void);
      bool tiled_shared_supported = false;
      for (unsigned i = 0; i < ARRAY_SIZE(kAuroraMods); i++) {
         HMODULE mod = GetModuleHandleA(kAuroraMods[i]);
         if (!mod)
            continue;
         /* Only allow tiled shared swapchains when the active AuroraD3D11 UMD +
          * AppleAgxWddm stack explicitly advertises tiled MISC_SHARED support;
          * otherwise preserve the linear DWM/DirectFlip scanout contract. */
         PFN_AuroraD3D11SupportsTiledShared tiled_fn =
            (PFN_AuroraD3D11SupportsTiledShared)GetProcAddress(
               mod, "AuroraD3D11SupportsTiledShared");
         if (tiled_fn && tiled_fn()) {
            tiled_shared_supported = true;
            native_aurora_d3d11 = false;
            break;
         }
         PFN_AuroraD3D11IsLinearShared fn =
            (PFN_AuroraD3D11IsLinearShared)GetProcAddress(
               mod, "AuroraD3D11IsLinearShared");
         if (fn && fn()) {
            native_aurora_d3d11 = true;
            break;
         }
      }
      if (!tiled_shared_supported && !native_aurora_d3d11 &&
          GetModuleHandleA("AuroraD3D11Triton.dll") == NULL &&
          GetModuleHandleA("AuroraD3D11Triton_arm64.dll") == NULL &&
          GetModuleHandleA("AuroraD3D11Triton_ec.dll") == NULL &&
          GetModuleHandleA("AuroraD3D11Triton_x86.dll") == NULL &&
          (GetModuleHandleA("AuroraD3D11.dll") != NULL ||
           GetModuleHandleA("AuroraD3D11_arm64.dll") != NULL ||
           GetModuleHandleA("AuroraD3D11_ec.dll") != NULL ||
           GetModuleHandleA("AuroraD3D11_x86.dll") != NULL)) {
         native_aurora_d3d11 = true;
      }
   }
   return debug_get_bool_option("MESA_VK_WSI_D3D11_LINEAR_SHARED",
                                native_aurora_d3d11);
}

static uint32_t
wsi_win32_d3d11_linear_row_pitch(VkFormat format, uint32_t width)
{
   const uint32_t bpp = vk_format_get_blocksize(format);
   const uint32_t raw_pitch = width * bpp;
   /* Match AuroraD3D11 aurora_agxw_alloc_pitch_bpp(): whenever raw row pitch
    * is not 16-byte aligned (for any bpp, including 8-Bpp scRGB R16G16B16A16F
    * at odd widths), round up to 128 bytes. */
   return ((raw_pitch & 15u) != 0u)
             ? ((raw_pitch + 127u) & ~127u) : raw_pitch;
}

static VkResult
wsi_create_d3d11_image_mem(const struct wsi_swapchain *drv_chain,
                           const struct wsi_image_info *info,
                           struct wsi_image *image)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   const struct wsi_device *wsi = chain->base.wsi;
   struct wsi_win32 *wsi_win = chain->wsi;
   struct wsi_win32_image *win32_image =
      container_of(image, struct wsi_win32_image, base);

   assert(chain->base.blit.type != WSI_SWAPCHAIN_BUFFER_BLIT);

   const uint32_t width = info->create.extent.width;
   const uint32_t height = info->create.extent.height;

   D3D11_TEXTURE2D_DESC td = {};
   td.Width = width;
   td.Height = height;
   td.MipLevels = 1;
   td.ArraySize = 1;
   td.Format = chain->d3d11.src_format;
   td.SampleDesc.Count = 1;
   td.Usage = D3D11_USAGE_DEFAULT;
   td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
   td.MiscFlags = D3D11_RESOURCE_MISC_SHARED;

   HANDLE kmt_handle = NULL;
   HRESULT hr = E_FAIL;
   mtx_lock(&wsi_win->d3d11.lock);
   if (wsi_win->d3d11.dev) {
      hr = wsi_win->d3d11.dev->CreateTexture2D(
         &td, NULL, &win32_image->d3d11.shared_tex);
   }
   if (SUCCEEDED(hr) && win32_image->d3d11.shared_tex) {
      IDXGIResource *dxgi_res = NULL;
      hr = win32_image->d3d11.shared_tex->QueryInterface(IID_PPV_ARGS(&dxgi_res));
      if (SUCCEEDED(hr) && dxgi_res) {
         hr = dxgi_res->GetSharedHandle(&kmt_handle);
         dxgi_res->Release();
      }
      if (SUCCEEDED(hr) && chain->d3d11.needs_format_blit) {
         wsi_win->d3d11.dev->CreateShaderResourceView(
            win32_image->d3d11.shared_tex, NULL, &win32_image->d3d11.shared_srv);
      }
      if (SUCCEEDED(hr)) {
         D3D11_QUERY_DESC qd = {};
         qd.Query = D3D11_QUERY_EVENT;
         wsi_win->d3d11.dev->CreateQuery(&qd, &win32_image->d3d11.copy_query);
      }
   }
   mtx_unlock(&wsi_win->d3d11.lock);

   if (FAILED(hr) || !win32_image->d3d11.shared_tex || !kmt_handle)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT) {
      VkMemoryRequirements reqs = {};
      wsi->GetImageMemoryRequirements(chain->base.device, image->image, &reqs);

      VkImportMemoryWin32HandleInfoKHR import_info = {
         VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
         nullptr,
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
         kmt_handle,
         nullptr,
      };
      VkMemoryDedicatedAllocateInfo dedicated_info = {
         VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
         &import_info,
         image->image,
         VK_NULL_HANDLE,
      };
      VkMemoryAllocateInfo alloc_info = {
         VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         &dedicated_info,
         reqs.size,
         info->select_image_memory_type(wsi, reqs.memoryTypeBits),
      };

      return wsi->AllocateMemory(chain->base.device, &alloc_info,
                                 &chain->base.alloc, &image->memory);
   }

   const bool linear_shared = wsi_win32_d3d11_is_linear_shared();
   const uint32_t row_pitch =
      linear_shared ? wsi_win32_d3d11_linear_row_pitch(info->create.format, width) : 0u;

   VkExternalMemoryImageCreateInfo ext_mem = {
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      nullptr,
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
   };
   struct wsi_image_create_info blit_wsi = {
      VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA,
      &ext_mem,
      false,
      false,
      row_pitch,
   };
   VkImageCreateInfo blit_create = info->create;
   blit_create.pNext = &blit_wsi;
   /* The internal WSI blit destination is bound to its own dedicated
    * allocation and never exposed to the application, so strip ALIAS_BIT
    * (from wsi_configure_image) to avoid triggering conservative write-set
    * fallbacks in drivers that treat aliased transfer targets as ambiguous. */
   blit_create.flags &= ~(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                          VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
                          VK_IMAGE_CREATE_ALIAS_BIT);
   blit_create.tiling =
      linear_shared ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
   blit_create.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   blit_create.initialLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

   VkResult result = wsi->CreateImage(chain->base.device, &blit_create,
                                      &chain->base.alloc, &image->blit.image);
   if (result != VK_SUCCESS)
      return result;

   VkMemoryRequirements blit_reqs = {};
   wsi->GetImageMemoryRequirements(chain->base.device, image->blit.image, &blit_reqs);

   VkImportMemoryWin32HandleInfoKHR import_info = {
      VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
      nullptr,
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
      kmt_handle,
      nullptr,
   };
   VkMemoryDedicatedAllocateInfo blit_dedicated = {
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      &import_info,
      image->blit.image,
      VK_NULL_HANDLE,
   };
   VkMemoryAllocateInfo blit_alloc = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      &blit_dedicated,
      blit_reqs.size,
      info->select_blit_dst_memory_type(wsi, blit_reqs.memoryTypeBits),
   };

   result = wsi->AllocateMemory(chain->base.device, &blit_alloc,
                                &chain->base.alloc, &image->blit.memory);
   if (result != VK_SUCCESS)
      return result;

   result = wsi->BindImageMemory(chain->base.device, image->blit.image,
                                 image->blit.memory, 0);
   if (result != VK_SUCCESS)
      return result;

   VkMemoryRequirements reqs = {};
   wsi->GetImageMemoryRequirements(chain->base.device, image->image, &reqs);

   const VkMemoryDedicatedAllocateInfo memory_dedicated_info = {
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      nullptr,
      image->image,
      VK_NULL_HANDLE,
   };
   const VkMemoryAllocateInfo memory_info = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      &memory_dedicated_info,
      reqs.size,
      info->select_image_memory_type(wsi, reqs.memoryTypeBits),
   };

   return wsi->AllocateMemory(chain->base.device, &memory_info,
                              &chain->base.alloc, &image->memory);
}

static VkResult
wsi_create_dxgi_image_mem(const struct wsi_swapchain *drv_chain,
                          const struct wsi_image_info *info,
                          struct wsi_image *image)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   const struct wsi_device *wsi = chain->base.wsi;

   assert(chain->base.blit.type != WSI_SWAPCHAIN_BUFFER_BLIT);

   struct wsi_win32_image *win32_image =
      container_of(image, struct wsi_win32_image, base);
   uint32_t image_idx =
      ((uintptr_t)win32_image - (uintptr_t)chain->images) /
      sizeof(*win32_image);
   if (FAILED(chain->dxgi->GetBuffer(image_idx,
                                     IID_PPV_ARGS(&win32_image->dxgi.swapchain_res))))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   VkResult result =
      wsi->win32.create_image_memory(chain->base.device,
                                     win32_image->dxgi.swapchain_res,
                                     &chain->base.alloc,
                                     chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT ?
                                     &image->memory : &image->blit.memory);
   if (result != VK_SUCCESS)
      return result;

   if (chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT)
      return VK_SUCCESS;

   struct wsi_image_create_info blit_wsi = {
      VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA,
      nullptr,
      info->wsi.scanout,
      false,
   };
   const VkImageUsageFlags2CreateInfoKHR blit_usage2 = {
      VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR,
      &blit_wsi,
      (info->usage2.usage & ~VK_IMAGE_USAGE_2_STORAGE_BIT_KHR) |
         VK_IMAGE_USAGE_2_TRANSFER_DST_BIT_KHR,
   };

   VkImageCreateInfo create = info->create;

   create.pNext = &blit_usage2;
   create.flags &= ~(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                     VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
                     VK_IMAGE_CREATE_ALIAS_BIT);
   create.usage = (create.usage & ~VK_IMAGE_USAGE_STORAGE_BIT) |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (chain->base.blit.queue) {
      create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      create.queueFamilyIndexCount = 0;
      create.pQueueFamilyIndices = nullptr;
   }
   create.initialLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

   result = wsi->CreateImage(chain->base.device, &create,
                             &chain->base.alloc, &image->blit.image);
   if (result != VK_SUCCESS)
      return result;

   result = wsi->BindImageMemory(chain->base.device, image->blit.image,
                                 image->blit.memory, 0);
   if (result != VK_SUCCESS)
      return result;

   VkMemoryRequirements reqs;
   wsi->GetImageMemoryRequirements(chain->base.device, image->image, &reqs);

   const VkMemoryDedicatedAllocateInfo memory_dedicated_info = {
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      nullptr,
      image->image,
      VK_NULL_HANDLE,
   };
   const VkMemoryAllocateInfo memory_info = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      &memory_dedicated_info,
      reqs.size,
      info->select_image_memory_type(wsi, reqs.memoryTypeBits),
   };

   return wsi->AllocateMemory(chain->base.device, &memory_info,
                              &chain->base.alloc, &image->memory);
}

enum wsi_swapchain_blit_type
wsi_dxgi_image_needs_blit(const struct wsi_device *wsi,
                          const struct wsi_dxgi_image_params *params,
                          VkDevice device)
{
   if (wsi->win32.use_d3d11_dxgi) {
      if (params->storage_image)
         return WSI_SWAPCHAIN_IMAGE_BLIT;
      if (!debug_get_bool_option("MESA_VK_WSI_D3D11_DIRECT", true))
         return WSI_SWAPCHAIN_IMAGE_BLIT;
      return WSI_SWAPCHAIN_NO_BLIT;
   }
   if (wsi->win32.requires_blits && wsi->win32.requires_blits(device))
      return WSI_SWAPCHAIN_IMAGE_BLIT;
   else if (params->storage_image)
      return WSI_SWAPCHAIN_IMAGE_BLIT;
   return WSI_SWAPCHAIN_NO_BLIT;
}

VkResult
wsi_dxgi_configure_image(const struct wsi_swapchain *chain,
                         const VkSwapchainCreateInfoKHR *pCreateInfo,
                         const struct wsi_dxgi_image_params *params,
                         struct wsi_image_info *info)
{
   const bool d3d11_direct =
      chain->wsi->win32.use_d3d11_dxgi &&
      chain->blit.type == WSI_SWAPCHAIN_NO_BLIT;
   const VkExternalMemoryHandleTypeFlags handle_types =
      d3d11_direct ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT : 0;

   VkResult result =
      wsi_configure_image(chain, pCreateInfo, handle_types, info);
   if (result != VK_SUCCESS)
      return result;

   info->create_mem = chain->wsi->win32.use_d3d11_dxgi ?
      wsi_create_d3d11_image_mem : wsi_create_dxgi_image_mem;

   /* Keep ALIAS_BIT from wsi_configure_image: applications can create
    * another image backed by swapchain memory even without split-instance
    * bind regions. Only the private blit destinations may clear it. */

   if (d3d11_direct) {
      const bool linear_shared = wsi_win32_d3d11_is_linear_shared();
      info->create.tiling =
         linear_shared ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
      if (linear_shared) {
         info->wsi.explicit_linear_stride_B =
            wsi_win32_d3d11_linear_row_pitch(pCreateInfo->imageFormat,
                                             pCreateInfo->imageExtent.width);
      }
      info->select_image_memory_type = wsi_select_device_memory_type;
   } else if (chain->blit.type != WSI_SWAPCHAIN_NO_BLIT) {
      wsi_configure_image_blit_image(chain, info);
      info->select_image_memory_type = wsi_select_device_memory_type;
      info->select_blit_dst_memory_type = wsi_select_device_memory_type;
   }

   return VK_SUCCESS;
}

static VkResult
wsi_win32_image_init(VkDevice device_h,
                     struct wsi_win32_swapchain *chain,
                     const VkSwapchainCreateInfoKHR *create_info,
                     const VkAllocationCallbacks *allocator,
                     struct wsi_win32_image *image)
{
   VkResult result = wsi_create_image(&chain->base, &chain->base.image_info,
                                      &image->base);
   if (result != VK_SUCCESS)
      return result;

   if (!chain->wnd) {
      VkIcdSurfaceWin32 *win32_surface = (VkIcdSurfaceWin32 *)create_info->surface;
      chain->wnd = win32_surface->hwnd;
   }
   image->chain = chain;

   if (chain->dxgi || chain->d3d11.active)
      return VK_SUCCESS;

   chain->chain_dc = GetDC(chain->wnd);
   image->sw.dc = CreateCompatibleDC(chain->chain_dc);
   HBITMAP bmp = NULL;

   BITMAPINFO info = {};
   info.bmiHeader.biSize = sizeof(BITMAPINFO);
   info.bmiHeader.biWidth = create_info->imageExtent.width;
   info.bmiHeader.biHeight = -create_info->imageExtent.height;
   info.bmiHeader.biPlanes = 1;
   info.bmiHeader.biBitCount = 32;
   info.bmiHeader.biCompression = BI_RGB;

   bmp = CreateDIBSection(image->sw.dc, &info, DIB_RGB_COLORS, &image->sw.ppvBits, NULL, 0);
   assert(bmp && image->sw.ppvBits);

   SelectObject(image->sw.dc, bmp);

   BITMAP header;
   int status = GetObject(bmp, sizeof(BITMAP), &header);
   (void)status;
   image->sw.bmp_row_pitch = header.bmWidthBytes;
   image->sw.bmp = bmp;

   return VK_SUCCESS;
}

static void
wsi_win32_image_finish(struct wsi_win32_swapchain *chain,
                       const VkAllocationCallbacks *allocator,
                       struct wsi_win32_image *image)
{
   if (image->dxgi.swapchain_res)
      image->dxgi.swapchain_res->Release();

   if (image->sw.dc)
      DeleteDC(image->sw.dc);
   if(image->sw.bmp)
      DeleteObject(image->sw.bmp);
   wsi_destroy_image(&chain->base, &image->base);

   if (image->d3d11.copy_query || image->d3d11.shared_srv || image->d3d11.shared_tex) {
      struct wsi_win32 *wsi_win = chain->wsi;
      if (wsi_win && wsi_win->d3d11.lock_init)
         mtx_lock(&wsi_win->d3d11.lock);
      if (image->d3d11.copy_query) {
         image->d3d11.copy_query->Release();
         image->d3d11.copy_query = NULL;
      }
      if (image->d3d11.shared_srv) {
         image->d3d11.shared_srv->Release();
         image->d3d11.shared_srv = NULL;
      }
      if (image->d3d11.shared_tex) {
         image->d3d11.shared_tex->Release();
         image->d3d11.shared_tex = NULL;
      }
      image->d3d11.copy_pending = false;
      image->d3d11.copy_done_val = 0;
      if (wsi_win && wsi_win->d3d11.lock_init)
         mtx_unlock(&wsi_win->d3d11.lock);
   }
}

static SRWLOCK g_wsi_d3d11_global_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE g_wsi_d3d11_global_cv = CONDITION_VARIABLE_INIT;
static struct wsi_win32_swapchain *g_wsi_d3d11_swapchains = NULL;
static volatile LONG g_wsi_diag_lines = 0;

static bool
wsi_win32_trace_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *v = getenv("AGX_WSI_TRACE");
      cached = (v && v[0] && v[0] != '0') ? 1 : 0;
   }
   return cached != 0;
}

static void
wsi_win32_diag_log(const char *fmt, ...)
{
   if (!wsi_win32_trace_enabled())
      return;
   if (InterlockedIncrement(&g_wsi_diag_lines) > 256)
      return;
   char buf[512];
   int off = snprintf(buf, sizeof(buf), "[pid=%lu tid=%lu] ",
                      (unsigned long)GetCurrentProcessId(),
                      (unsigned long)GetCurrentThreadId());
   if (off < 0 || (size_t)off >= sizeof(buf))
      return;
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(buf + off, sizeof(buf) - (size_t)off, fmt, ap);
   va_end(ap);
   OutputDebugStringA(buf);
   const char *trace_file = getenv("AGX_WSI_TRACE_FILE");
   if (trace_file && trace_file[0]) {
      FILE *f = fopen(trace_file, "a");
      if (f) {
         fputs(buf, f);
         fclose(f);
      }
   }
}

static void
wsi_win32_d3d11_stop_present_thread(struct wsi_win32_swapchain *chain);

static VkResult
wsi_win32_swapchain_destroy(struct wsi_swapchain *drv_chain,
                            const VkAllocationCallbacks *allocator)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *) drv_chain;

   /* Mark destroying, unlink from the process-global registry, and wait for
    * any concurrent swapchain creator that pinned this chain to finish
    * draining its present thread before we stop/free it. Marking destroying
    * before stopping the thread also prevents attached_on_retry from
    * re-inserting this chain onto g_wsi_d3d11_swapchains. */
   AcquireSRWLockExclusive(&g_wsi_d3d11_global_lock);
   chain->d3d11.destroying = true;
   {
      struct wsi_win32_swapchain **pp = &g_wsi_d3d11_swapchains;
      while (*pp) {
         if (*pp == chain) {
            *pp = chain->d3d11.next_global;
            chain->d3d11.next_global = NULL;
            break;
         }
         pp = &(*pp)->d3d11.next_global;
      }
   }
   while (chain->d3d11.global_pins > 0) {
      SleepConditionVariableSRW(&g_wsi_d3d11_global_cv,
                                &g_wsi_d3d11_global_lock, INFINITE, 0);
   }
   ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);

   wsi_win32_d3d11_stop_present_thread(chain);

   for (uint32_t i = 0; i < chain->base.image_count; i++)
      wsi_win32_image_finish(chain, allocator, &chain->images[i]);

   if (chain->chain_dc) {
      ReleaseDC(chain->wnd, chain->chain_dc);
      chain->chain_dc = NULL;
   }

   if (chain->surface->current_swapchain == chain)
      chain->surface->current_swapchain = NULL;

   if (chain->dxgi)
      chain->dxgi->Release();

   if (chain->d3d11.active || chain->d3d11.swapchain || chain->d3d11.headless_target ||
       chain->d3d11.vk_fence || chain->d3d11.copy_done_fence) {
      struct wsi_win32 *wsi_win = chain->wsi;
      if (wsi_win && wsi_win->d3d11.lock_init)
         mtx_lock(&wsi_win->d3d11.lock);
      if (chain->d3d11.vk_fence) {
         chain->d3d11.vk_fence->Release();
         chain->d3d11.vk_fence = NULL;
         chain->d3d11.vk_fence_id = 0;
      }
      if (chain->d3d11.copy_done_fence) {
         chain->d3d11.copy_done_fence->Release();
         chain->d3d11.copy_done_fence = NULL;
      }
      wsi_win32_d3d11_clear_rtv_cache_locked(chain);
      if (chain->d3d11.swapchain) {
         chain->d3d11.swapchain->Release();
         chain->d3d11.swapchain = NULL;
         chain->d3d11.swapchain_hwnd = NULL;
         if (wsi_win && wsi_win->d3d11.ctx) {
            wsi_win->d3d11.ctx->ClearState();
            wsi_win->d3d11.ctx->Flush();
         }
      }
      if (chain->d3d11.headless_target) {
         chain->d3d11.headless_target->Release();
         chain->d3d11.headless_target = NULL;
      }
      if (wsi_win && wsi_win->d3d11.lock_init)
         mtx_unlock(&wsi_win->d3d11.lock);
   }
   if (chain->d3d11.copy_done_event) {
      CloseHandle(chain->d3d11.copy_done_event);
      chain->d3d11.copy_done_event = NULL;
   }
   if (chain->d3d11.present_wait_event) {
      CloseHandle(chain->d3d11.present_wait_event);
      chain->d3d11.present_wait_event = NULL;
   }

   wsi_swapchain_finish(&chain->base);

   u_cnd_monotonic_destroy(&chain->acquire_cond);
   mtx_destroy(&chain->acquire_mutex);

   vk_free(allocator, chain);
   return VK_SUCCESS;
}

static struct wsi_image *
wsi_win32_get_wsi_image(struct wsi_swapchain *drv_chain,
                        uint32_t image_index)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *) drv_chain;

   return &chain->images[image_index].base;
}

static void
wsi_win32_set_image_idle(struct wsi_win32_swapchain *chain,
                         struct wsi_win32_image *image)
{
   if (!chain->dxgi)
      mtx_lock(&chain->acquire_mutex);

   image->state = WSI_IMAGE_IDLE;

   if (!chain->dxgi) {
      u_cnd_monotonic_broadcast(&chain->acquire_cond);
      mtx_unlock(&chain->acquire_mutex);
   }
}

static VkResult
wsi_win32_release_images(struct wsi_swapchain *drv_chain,
                         uint32_t count, const uint32_t *indices)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *)drv_chain;

   if (chain->status == VK_ERROR_SURFACE_LOST_KHR)
      return chain->status;

   for (uint32_t i = 0; i < count; i++) {
      uint32_t index = indices[i];
      assert(index < chain->base.image_count);
      assert(chain->images[index].state == WSI_IMAGE_DRAWING);
      wsi_win32_set_image_idle(chain, &chain->images[index]);
   }

   return VK_SUCCESS;
}

static bool
wsi_win32_find_idle_image(struct wsi_win32_swapchain *chain,
                          uint32_t *out_image_index)
{
   const uint32_t count = chain->base.image_count;
   if (count == 0)
      return false;

   uint32_t start = chain->next_acquire_idx % count;
   if (chain->d3d11.active) {
      /* Prefer an idle image whose D3D11 staging copy has already retired so
       * acquire avoids stalling on an in-flight copy when another image is
       * immediately reusable. */
      struct wsi_win32 *wsi_win = chain->wsi;
      for (uint32_t k = 0; k < count; k++) {
         uint32_t i = (start + k) % count;
         if (chain->images[i].state != WSI_IMAGE_IDLE)
            continue;
         if (chain->d3d11.copy_done_fence &&
             chain->images[i].d3d11.copy_done_val > 0) {
            if (chain->d3d11.copy_done_fence->GetCompletedValue() >=
                chain->images[i].d3d11.copy_done_val) {
               chain->images[i].d3d11.copy_done_val = 0;
               *out_image_index = i;
               chain->images[i].state = WSI_IMAGE_DRAWING;
               chain->next_acquire_idx = (i + 1) % count;
               return true;
            }
            continue;
         }
         if (!chain->images[i].d3d11.copy_pending ||
             !chain->images[i].d3d11.copy_query) {
            *out_image_index = i;
            chain->images[i].state = WSI_IMAGE_DRAWING;
            chain->next_acquire_idx = (i + 1) % count;
            return true;
         }
         BOOL done = FALSE;
         HRESULT qhr = S_FALSE;
         mtx_lock(&wsi_win->d3d11.lock);
         if (wsi_win->d3d11.ctx &&
             chain->d3d11.dev_gen == wsi_win->d3d11.dev_gen) {
            qhr = wsi_win->d3d11.ctx->GetData(
               chain->images[i].d3d11.copy_query, &done, sizeof(done),
               D3D11_ASYNC_GETDATA_DONOTFLUSH);
         } else {
            qhr = S_OK;
         }
         mtx_unlock(&wsi_win->d3d11.lock);
         if (qhr != S_FALSE) {
            chain->images[i].d3d11.copy_pending = false;
            *out_image_index = i;
            chain->images[i].state = WSI_IMAGE_DRAWING;
            chain->next_acquire_idx = (i + 1) % count;
            return true;
         }
      }
   }
   for (uint32_t k = 0; k < count; k++) {
      uint32_t i = (start + k) % count;
      if (chain->images[i].state == WSI_IMAGE_IDLE) {
         *out_image_index = i;
         chain->images[i].state = WSI_IMAGE_DRAWING;
         chain->next_acquire_idx = (i + 1) % count;
         return true;
      }
   }
   return false;
}

static VkResult
wsi_win32_acquire_idle_cpu_image_locked(struct wsi_win32_swapchain *chain,
                                        const VkAcquireNextImageInfoKHR *info,
                                        uint32_t *out_image_index)
{
   if (wsi_win32_find_idle_image(chain, out_image_index))
      return VK_SUCCESS;

   if (info->timeout == 0)
      return VK_NOT_READY;

   if (info->timeout == UINT64_MAX) {
      do {
         int ret = u_cnd_monotonic_wait(&chain->acquire_cond, &chain->acquire_mutex);
         if (ret != thrd_success)
            return VK_ERROR_OUT_OF_DATE_KHR;
      } while (!wsi_win32_find_idle_image(chain, out_image_index));
      return VK_SUCCESS;
   }

   const uint64_t abs_timeout = os_time_get_absolute_timeout(info->timeout);
   struct timespec abs_timespec;
   timespec_from_nsec(&abs_timespec, abs_timeout);
   do {
      int ret = u_cnd_monotonic_timedwait(
         &chain->acquire_cond, &chain->acquire_mutex, &abs_timespec);
      if (ret == thrd_timedout)
         return VK_TIMEOUT;
      else if (ret != thrd_success)
         return VK_ERROR_OUT_OF_DATE_KHR;
   } while (!wsi_win32_find_idle_image(chain, out_image_index));

   return VK_SUCCESS;
}

static inline VkResult
wsi_win32_acquire_idle_cpu_image(struct wsi_win32_swapchain *chain,
                                 const VkAcquireNextImageInfoKHR *info,
                                 uint32_t *out_image_index)
{
   mtx_lock(&chain->acquire_mutex);
   VkResult result = wsi_win32_acquire_idle_cpu_image_locked(chain, info,
                                                             out_image_index);
   mtx_unlock(&chain->acquire_mutex);
   return result;
}

static VkResult
wsi_win32_acquire_next_image(struct wsi_swapchain *drv_chain,
                             const VkAcquireNextImageInfoKHR *info,
                             uint32_t *image_index)
{
   struct wsi_win32_swapchain *chain =
      (struct wsi_win32_swapchain *)drv_chain;

   /* Bail early if the swapchain is broken */
   if (chain->status != VK_SUCCESS)
      return chain->status;

   /* acquire timeout has to be explicitly handled for sw / d3d11 wsi */
   if (!chain->dxgi) {
      VkResult res = wsi_win32_acquire_idle_cpu_image(chain, info, image_index);
      if (res == VK_SUCCESS && chain->d3d11.active) {
         struct wsi_win32_image *img = &chain->images[*image_index];
         if (chain->d3d11.copy_done_fence && img->d3d11.copy_done_val > 0) {
            const uint64_t need = img->d3d11.copy_done_val;
            if (chain->d3d11.copy_done_fence->GetCompletedValue() < need) {
               if (chain->d3d11.copy_done_event) {
                  ResetEvent(chain->d3d11.copy_done_event);
                  if (SUCCEEDED(chain->d3d11.copy_done_fence->SetEventOnCompletion(
                         need, chain->d3d11.copy_done_event))) {
                     WaitForSingleObject(chain->d3d11.copy_done_event, 500);
                  }
               }
            }
            img->d3d11.copy_done_val = 0;
         } else if (!chain->wsi->d3d11.single_fifo_ordered &&
                    img->d3d11.copy_pending && img->d3d11.copy_query) {
            struct wsi_win32 *wsi_win = chain->wsi;
            HRESULT qhr = S_OK;
            BOOL done = FALSE;
            mtx_lock(&wsi_win->d3d11.lock);
            if (wsi_win->d3d11.ctx && chain->d3d11.dev_gen == wsi_win->d3d11.dev_gen) {
               qhr = wsi_win->d3d11.ctx->GetData(
                  img->d3d11.copy_query, &done, sizeof(done),
                  D3D11_ASYNC_GETDATA_DONOTFLUSH);
               if (qhr == S_FALSE)
                  wsi_win->d3d11.ctx->Flush();
            }
            mtx_unlock(&wsi_win->d3d11.lock);

            if (qhr == S_FALSE) {
               LARGE_INTEGER qpc_freq = {}, t0 = {}, now = {};
               bool has_qpc = QueryPerformanceFrequency(&qpc_freq) && qpc_freq.QuadPart > 0;
               if (has_qpc)
                  QueryPerformanceCounter(&t0);
               LONGLONG spin_budget = has_qpc ? (qpc_freq.QuadPart * 2000ll) / 1000000ll : 0;
               LONGLONG max_wait = has_qpc ? (qpc_freq.QuadPart * 500ll) / 1000ll : 0;
               HANDLE hr_timer = NULL;
               bool hr_timer_tried = false;
               for (unsigned iter = 0; qhr == S_FALSE; iter++) {
                  if (has_qpc) {
                     QueryPerformanceCounter(&now);
                     LONGLONG elapsed = now.QuadPart - t0.QuadPart;
                     if (elapsed >= max_wait)
                        break;
                     if (elapsed < spin_budget) {
                        if (iter < 64u) {
                           for (unsigned k = 0; k < 16u; k++)
                              YieldProcessor();
                        } else {
                           SwitchToThread();
                        }
                     } else {
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002u
#endif
                        if (!hr_timer_tried) {
                           hr_timer_tried = true;
                           hr_timer = CreateWaitableTimerExW(
                              NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                              TIMER_ALL_ACCESS);
                        }
                        if (hr_timer != NULL) {
                           LARGE_INTEGER due;
                           due.QuadPart = -2000ll; /* 200 us high-res wait instead of 15.6 ms Sleep(1) */
                           if (SetWaitableTimer(hr_timer, &due, 0, NULL, NULL, FALSE))
                              WaitForSingleObject(hr_timer, 1);
                           else
                              SwitchToThread();
                        } else {
                           Sleep(1);
                        }
                     }
                  } else {
                     if (iter >= 640u)
                        break;
                     if (iter < 64u)
                        YieldProcessor();
                     else if (iter < 128u)
                        SwitchToThread();
                     else
                        Sleep(1);
                  }
                  mtx_lock(&wsi_win->d3d11.lock);
                  if (wsi_win->d3d11.ctx &&
                      chain->d3d11.dev_gen == wsi_win->d3d11.dev_gen &&
                      img->d3d11.copy_query) {
                     qhr = wsi_win->d3d11.ctx->GetData(
                        img->d3d11.copy_query, &done, sizeof(done),
                        D3D11_ASYNC_GETDATA_DONOTFLUSH);
                  } else {
                     qhr = S_OK;
                  }
                  mtx_unlock(&wsi_win->d3d11.lock);
               }
               if (hr_timer != NULL)
                  CloseHandle(hr_timer);
            }
            img->d3d11.copy_pending = false;
         }
      }
      return res;
   }

   if (wsi_win32_find_idle_image(chain, image_index))
      return VK_SUCCESS;

   assert(chain->dxgi);
   uint32_t index = chain->dxgi->GetCurrentBackBufferIndex();
   if (chain->images[index].state == WSI_IMAGE_DRAWING) {
      index = (index + 1) % chain->base.image_count;
      assert(chain->images[index].state == WSI_IMAGE_QUEUED);
   }
   if (chain->wsi->wsi->WaitForFences(chain->base.device, 1,
                                      &chain->base.fences[index],
                                      false, info->timeout) != VK_SUCCESS)
      return VK_TIMEOUT;

   *image_index = index;
   chain->images[index].state = WSI_IMAGE_DRAWING;
   return VK_SUCCESS;
}

static VkResult
wsi_win32_queue_present_dxgi(struct wsi_win32_swapchain *chain,
                             struct wsi_win32_image *image,
                             const VkPresentRegionKHR *damage)
{
   uint32_t rect_count = damage ? damage->rectangleCount : 0;
   STACK_ARRAY(RECT, rects, rect_count);

   for (uint32_t r = 0; r < rect_count; r++) {
      rects[r].left = damage->pRectangles[r].offset.x;
      rects[r].top = damage->pRectangles[r].offset.y;
      rects[r].right = damage->pRectangles[r].offset.x + damage->pRectangles[r].extent.width;
      rects[r].bottom = damage->pRectangles[r].offset.y + damage->pRectangles[r].extent.height;
   }

   DXGI_PRESENT_PARAMETERS params = {
      rect_count,
      rects,
   };

   image->state = WSI_IMAGE_QUEUED;
   UINT sync_interval = chain->base.present_mode == VK_PRESENT_MODE_FIFO_KHR ? 1 : 0;
   UINT present_flags = chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR ?
      DXGI_PRESENT_ALLOW_TEARING : 0;

   HRESULT hres = chain->dxgi->Present1(sync_interval, present_flags, &params);
   switch (hres) {
   case DXGI_ERROR_DEVICE_REMOVED: return VK_ERROR_DEVICE_LOST;
   case E_OUTOFMEMORY: return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   default:
      if (FAILED(hres))
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      break;
   }

   if (chain->surface->current_swapchain != chain) {
      chain->surface->visual->SetContent(chain->dxgi);
      chain->wsi->dxgi.dcomp->Commit();
      chain->surface->current_swapchain = chain;
   }

   /* Mark the other image idle */
   chain->status = VK_SUCCESS;
   return VK_SUCCESS;
}

static VkResult
wsi_win32_d3d11_present_one(struct wsi_win32_swapchain *chain,
                            uint32_t image_index,
                            uint64_t present_id,
                            bool has_gpu_sync,
                            VkQueue sync_queue,
                            uint64_t sync_fence_id,
                            uint64_t sync_wait_val)
{
   struct wsi_win32_image *image = &chain->images[image_index];
   const struct wsi_device *wsi = chain->base.wsi;
   struct wsi_win32 *wsi_win = chain->wsi;

   const bool try_gpu_sync =
      has_gpu_sync &&
      wsi->win32.get_present_sync != NULL &&
      wsi_win->d3d11.dev5 != NULL &&
      wsi_win->d3d11.ctx4 != NULL &&
      chain->d3d11.copy_done_fence != NULL &&
      debug_get_bool_option("MESA_VK_WSI_D3D11_GPU_SYNC", true);

   bool used_gpu_sync = false;
   if (try_gpu_sync) {
      mtx_lock(&wsi_win->d3d11.lock);
      if (wsi_win->d3d11.dev5 && wsi_win->d3d11.ctx4 &&
          chain->d3d11.dev_gen == wsi_win->d3d11.dev_gen) {
         if (sync_wait_val == 0) {
            used_gpu_sync = true;
         } else {
            if (!chain->d3d11.vk_fence ||
                chain->d3d11.vk_fence_id != sync_fence_id) {
               if (chain->d3d11.vk_fence) {
                  chain->d3d11.vk_fence->Release();
                  chain->d3d11.vk_fence = NULL;
                  chain->d3d11.vk_fence_id = 0;
               }
               void *nt_handle = NULL;
               uint64_t tmp_id = 0, tmp_val = 0;
               if (wsi->win32.get_present_sync(chain->base.device, sync_queue,
                                               0, NULL, &tmp_id, &tmp_val,
                                               &nt_handle) &&
                   nt_handle != NULL) {
                  HRESULT ohr = wsi_win->d3d11.dev5->OpenSharedFence(
                     (HANDLE)nt_handle, IID_PPV_ARGS(&chain->d3d11.vk_fence));
                  CloseHandle((HANDLE)nt_handle);
                  if (SUCCEEDED(ohr) && chain->d3d11.vk_fence) {
                     chain->d3d11.vk_fence_id = sync_fence_id;
                     if (wsi_win32_trace_enabled()) {
                        wsi_win32_diag_log("d3d11 OpenSharedFence OK fid=0x%llx\n",
                                           (unsigned long long)sync_fence_id);
                     }
                  } else if (!chain->d3d11.gpu_sync_err_logged) {
                     chain->d3d11.gpu_sync_err_logged = true;
                     wsi_win32_diag_log("d3d11 OpenSharedFence FAILED hr=0x%08lx\n",
                                        (unsigned long)ohr);
                  }
               }
            }
            if (chain->d3d11.vk_fence) {
               /* Do not call vk_fence->GetCompletedValue() on a D3DKMT-shared
                * fence opened via OpenSharedFence (d3d11.dll can leave its CPU
                * VA unmapped on WDDM 2.1); Vulkan already checked ctx->fence_cpu
                * before passing sync_wait_val > 0. */
               HRESULT whr = wsi_win->d3d11.ctx4->Wait(
                  chain->d3d11.vk_fence, sync_wait_val);
               if (SUCCEEDED(whr)) {
                  used_gpu_sync = true;
               } else if (!chain->d3d11.gpu_sync_err_logged) {
                  chain->d3d11.gpu_sync_err_logged = true;
                  wsi_win32_diag_log("d3d11 ctx4->Wait FAILED hr=0x%08lx\n",
                                     (unsigned long)whr);
               }
            }
         }
      }
      if (!used_gpu_sync)
         mtx_unlock(&wsi_win->d3d11.lock);
   }

   if (!used_gpu_sync) {
      VkResult wait_res = wsi->WaitForFences(chain->base.device, 1,
                                             &chain->base.fences[image_index],
                                             VK_TRUE, UINT64_MAX);
      if (wait_res != VK_SUCCESS) {
         wsi_win32_set_image_idle(chain, image);
         if (wait_res == VK_ERROR_DEVICE_LOST)
            chain->status = wait_res;
         if (chain->d3d11.present_wait_cond_init && present_id) {
            mtx_lock(&chain->d3d11.present_mutex);
            if (present_id > chain->d3d11.completed_present_id)
               chain->d3d11.completed_present_id = present_id;
            u_cnd_monotonic_broadcast(&chain->d3d11.present_wait_cond);
            mtx_unlock(&chain->d3d11.present_mutex);
         }
         return wait_res;
      }
      mtx_lock(&wsi_win->d3d11.lock);
   }

   VkResult ret = VK_SUCCESS;

   if (!wsi_win->d3d11.dev || !wsi_win->d3d11.ctx ||
       chain->d3d11.dev_gen != wsi_win->d3d11.dev_gen) {
      mtx_unlock(&wsi_win->d3d11.lock);
      wsi_win32_set_image_idle(chain, image);
      if (chain->d3d11.present_wait_cond_init && present_id) {
         mtx_lock(&chain->d3d11.present_mutex);
         if (present_id > chain->d3d11.completed_present_id)
            chain->d3d11.completed_present_id = present_id;
         u_cnd_monotonic_broadcast(&chain->d3d11.present_wait_cond);
         mtx_unlock(&chain->d3d11.present_mutex);
      }
      return VK_ERROR_OUT_OF_DATE_KHR;
   }

   /* If initial CreateSwapChainForHwnd transiently failed on a live window
    * (e.g. while minimized or during an MDI switch), retry attaching a real
    * flip-model swapchain once the window is visible with non-zero extent. */
   bool attached_on_retry = false;
   if (!chain->d3d11.swapchain && chain->d3d11.retry_swapchain &&
       chain->wnd && IsWindow(chain->wnd) && IsWindowVisible(chain->wnd)) {
      RECT r = {};
      if (GetClientRect(chain->wnd, &r) &&
          r.right > r.left && r.bottom > r.top) {
         DXGI_SWAP_CHAIN_DESC1 scd = {};
         scd.Width = chain->extent.width;
         scd.Height = chain->extent.height;
         scd.Format = chain->d3d11.format;
         scd.Stereo = FALSE;
         scd.SampleDesc.Count = 1;
         scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
         scd.BufferCount = MAX2(MIN2(chain->base.image_count + 1u, 8u), 4u);
         scd.Scaling = DXGI_SCALING_STRETCH;
         scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
         scd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
         scd.Flags = (!chain->d3d11.is_child_wnd && chain->d3d11.allow_tearing)
                        ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;
         HRESULT rhr = wsi_win->d3d11.factory->CreateSwapChainForHwnd(
            wsi_win->d3d11.dev, chain->wnd, &scd, NULL, NULL,
            &chain->d3d11.swapchain);
         if (FAILED(rhr) && scd.Flags) {
            scd.Flags = 0u;
            chain->d3d11.allow_tearing = false;
            rhr = wsi_win->d3d11.factory->CreateSwapChainForHwnd(
               wsi_win->d3d11.dev, chain->wnd, &scd, NULL, NULL,
               &chain->d3d11.swapchain);
         }
         if (FAILED(rhr)) {
            scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
            scd.BufferCount = 2u;
            scd.Flags = 0u;
            chain->d3d11.allow_tearing = false;
            rhr = wsi_win->d3d11.factory->CreateSwapChainForHwnd(
               wsi_win->d3d11.dev, chain->wnd, &scd, NULL, NULL,
               &chain->d3d11.swapchain);
         }
         if (SUCCEEDED(rhr) && chain->d3d11.swapchain) {
            chain->d3d11.swapchain_hwnd = chain->wnd;
            chain->d3d11.retry_swapchain = false;
            attached_on_retry = true;
            if (chain->d3d11.headless_target) {
               wsi_win32_d3d11_clear_rtv_cache_locked(chain);
               chain->d3d11.headless_target->Release();
               chain->d3d11.headless_target = NULL;
            }
            wsi_win->d3d11.factory->MakeWindowAssociation(
               chain->wnd, DXGI_MWA_NO_ALT_ENTER);
            wsi_win32_d3d11_set_max_latency_locked(
               wsi_win, wsi_win32_d3d11_compute_latency(chain->base.image_count,
                                                        chain->base.present_mode));
            wsi_win32_apply_swapchain_colorspace_dxgi(
               chain->d3d11.swapchain, chain->color_space);
            if (chain->d3d11.has_hdr_metadata &&
                wsi_win32_is_hdr_color_space(chain->color_space)) {
               wsi_win32_apply_hdr_metadata_dxgi(
                  chain->d3d11.swapchain, true, &chain->d3d11.hdr_metadata);
            }
            wsi_win32_diag_log("d3d11 retry CreateSwapChainForHwnd OK hwnd=%p %ux%u\n",
                               (void *)chain->wnd, scd.Width, scd.Height);
         }
      }
   }

   ID3D11Texture2D *dst = NULL;
   HRESULT hr = S_OK;
   if (chain->d3d11.swapchain) {
      hr = chain->d3d11.swapchain->GetBuffer(0, IID_PPV_ARGS(&dst));
   } else if (chain->d3d11.headless_target) {
      dst = chain->d3d11.headless_target;
      dst->AddRef();
   }

   uint64_t copy_sig_val = 0;
   if (SUCCEEDED(hr) && dst && image->d3d11.shared_tex) {
      if (chain->d3d11.needs_format_blit && image->d3d11.shared_srv) {
         wsi_win32_d3d11_blit_rgba_to_bgra_locked(
            wsi_win, chain, dst, image->d3d11.shared_srv,
            chain->extent.width, chain->extent.height);
      } else {
         wsi_win->d3d11.ctx->CopyResource(dst, image->d3d11.shared_tex);
      }
      if (used_gpu_sync && wsi_win->d3d11.ctx4 && chain->d3d11.copy_done_fence) {
         copy_sig_val = ++chain->d3d11.copy_fence_seq;
         if (SUCCEEDED(wsi_win->d3d11.ctx4->Signal(chain->d3d11.copy_done_fence,
                                                   copy_sig_val))) {
            image->d3d11.copy_done_val = copy_sig_val;
         } else {
            copy_sig_val = 0;
         }
      } else if (!wsi_win->d3d11.single_fifo_ordered && image->d3d11.copy_query) {
         wsi_win->d3d11.ctx->End(image->d3d11.copy_query);
         image->d3d11.copy_pending = true;
      }
      dst->Release();
   } else if (dst) {
      dst->Release();
   }

   const bool had_swapchain = chain->d3d11.swapchain != NULL;
   if (had_swapchain) {
      UINT sync_interval =
         chain->base.present_mode == VK_PRESENT_MODE_FIFO_KHR ? 1u : 0u;
      UINT present_flags = 0u;
      if (chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR &&
          chain->d3d11.allow_tearing && !chain->d3d11.is_child_wnd) {
         present_flags |= DXGI_PRESENT_ALLOW_TEARING;
      }
      hr = chain->d3d11.swapchain->Present(sync_interval, present_flags);
      if (wsi_win->d3d11.single_fifo_ordered &&
          (FAILED(hr) || hr == DXGI_STATUS_OCCLUDED))
         wsi_win->d3d11.ctx->Flush();
      if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
         HRESULT reason = wsi_win->d3d11.dev
            ? wsi_win->d3d11.dev->GetDeviceRemovedReason() : hr;
         if (!chain->d3d11.present_err_logged) {
            chain->d3d11.present_err_logged = true;
            wsi_win32_diag_log("d3d11 Present DEVICE_REMOVED hr=0x%08lx reason=0x%08lx hwnd=%p %ux%u\n",
                               (unsigned long)hr, (unsigned long)reason,
                               (void *)chain->wnd,
                               chain->extent.width, chain->extent.height);
         }
         /* Vulkan itself completed its fence above, so request swapchain
          * recreation (which will recreate the WSI D3D11 device cleanly)
          * rather than permanently killing the Zink swapchain. */
         ret = VK_ERROR_OUT_OF_DATE_KHR;
      } else if (FAILED(hr)) {
         if (!chain->d3d11.present_err_logged) {
            chain->d3d11.present_err_logged = true;
            wsi_win32_diag_log("d3d11 Present FAILED hr=0x%08lx hwnd=%p %ux%u sync=%u flags=0x%x\n",
                               (unsigned long)hr, (void *)chain->wnd,
                               chain->extent.width, chain->extent.height,
                               sync_interval, present_flags);
         }
         ret = VK_SUBOPTIMAL_KHR;
      }
   } else {
      wsi_win->d3d11.ctx->Flush();
   }

   mtx_unlock(&wsi_win->d3d11.lock);

   if (attached_on_retry) {
      AcquireSRWLockExclusive(&g_wsi_d3d11_global_lock);
      if (!chain->d3d11.destroying) {
         bool found = false;
         for (struct wsi_win32_swapchain *it = g_wsi_d3d11_swapchains; it;
              it = it->d3d11.next_global) {
            if (it == chain) {
               found = true;
               break;
            }
         }
         if (!found) {
            chain->d3d11.next_global = g_wsi_d3d11_swapchains;
            g_wsi_d3d11_swapchains = chain;
         }
      }
      ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);
   }

   if (ret == VK_SUCCESS && (had_swapchain || chain->d3d11.retry_swapchain) && chain->wnd) {
      RECT rc = {};
      if (GetClientRect(chain->wnd, &rc)) {
         uint32_t w = (uint32_t)(rc.right - rc.left);
         uint32_t h = (uint32_t)(rc.bottom - rc.top);
         if (w > 0 && h > 0 &&
             (w != chain->extent.width || h != chain->extent.height)) {
            ret = VK_SUBOPTIMAL_KHR;
         }
      }
   }

   wsi_win32_set_image_idle(chain, image);
   chain->status = (ret == VK_ERROR_DEVICE_LOST) ? ret : VK_SUCCESS;
   if (chain->d3d11.present_wait_cond_init && present_id) {
      if (used_gpu_sync && copy_sig_val > 0 && chain->d3d11.copy_done_fence &&
          chain->d3d11.copy_done_fence->GetCompletedValue() < copy_sig_val &&
          chain->d3d11.present_wait_event) {
         ResetEvent(chain->d3d11.present_wait_event);
         if (SUCCEEDED(chain->d3d11.copy_done_fence->SetEventOnCompletion(
                copy_sig_val, chain->d3d11.present_wait_event))) {
            WaitForSingleObject(chain->d3d11.present_wait_event, 500);
         }
      }
      mtx_lock(&chain->d3d11.present_mutex);
      if (present_id > chain->d3d11.completed_present_id)
         chain->d3d11.completed_present_id = present_id;
      u_cnd_monotonic_broadcast(&chain->d3d11.present_wait_cond);
      mtx_unlock(&chain->d3d11.present_mutex);
   }
   return ret;
}

static int
wsi_win32_d3d11_present_thread_main(void *arg)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)arg;

   for (;;) {
      mtx_lock(&chain->d3d11.present_mutex);
      while (chain->d3d11.present_count == 0 && !chain->d3d11.present_stop)
         cnd_wait(&chain->d3d11.present_cond, &chain->d3d11.present_mutex);
      if (chain->d3d11.present_count == 0 && chain->d3d11.present_stop) {
         mtx_unlock(&chain->d3d11.present_mutex);
         break;
      }
      uint32_t idx = chain->d3d11.present_queue[chain->d3d11.present_head];
      uint64_t pid = chain->d3d11.present_id_queue[chain->d3d11.present_head];
      bool sync_ok = chain->d3d11.present_sync_valid_queue[chain->d3d11.present_head];
      VkQueue sync_q = chain->d3d11.present_queue_vk[chain->d3d11.present_head];
      uint64_t sync_fid = chain->d3d11.present_fence_id_queue[chain->d3d11.present_head];
      uint64_t sync_wval = chain->d3d11.present_wait_val_queue[chain->d3d11.present_head];
      chain->d3d11.present_head = (chain->d3d11.present_head + 1u) % 16u;
      chain->d3d11.present_count--;
      cnd_broadcast(&chain->d3d11.present_cond);
      mtx_unlock(&chain->d3d11.present_mutex);

      VkResult ret = wsi_win32_d3d11_present_one(
         chain, idx, pid, sync_ok, sync_q, sync_fid, sync_wval);
      if (ret != VK_SUCCESS) {
         mtx_lock(&chain->d3d11.present_mutex);
         if (chain->d3d11.last_present_result == VK_SUCCESS ||
             ret == VK_ERROR_DEVICE_LOST)
            chain->d3d11.last_present_result = ret;
         if (chain->d3d11.present_wait_cond_init)
            u_cnd_monotonic_broadcast(&chain->d3d11.present_wait_cond);
         mtx_unlock(&chain->d3d11.present_mutex);
      }
   }
   return 0;
}

static void
wsi_win32_d3d11_stop_present_thread(struct wsi_win32_swapchain *chain)
{
   if (!chain || !chain->d3d11.present_thread_active)
      return;
   mtx_lock(&chain->d3d11.present_mutex);
   chain->d3d11.present_stop = true;
   cnd_broadcast(&chain->d3d11.present_cond);
   if (chain->d3d11.present_wait_cond_init)
      u_cnd_monotonic_broadcast(&chain->d3d11.present_wait_cond);
   mtx_unlock(&chain->d3d11.present_mutex);
   thrd_join(chain->d3d11.present_thread, NULL);
   AcquireSRWLockExclusive(&g_wsi_d3d11_global_lock);
   chain->d3d11.present_thread_active = false;
   ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);
   if (chain->d3d11.present_wait_cond_init) {
      u_cnd_monotonic_destroy(&chain->d3d11.present_wait_cond);
      chain->d3d11.present_wait_cond_init = false;
   }
   cnd_destroy(&chain->d3d11.present_cond);
   mtx_destroy(&chain->d3d11.present_mutex);
}

static VkResult
wsi_win32_queue_present_d3d11(struct wsi_win32_swapchain *chain,
                              uint32_t image_index,
                              uint64_t present_id,
                              struct wsi_win32_image *image,
                              const VkPresentRegionKHR *damage)
{
   (void)damage;
   const bool sync_ok = chain->base.win32_present_sync.valid;
   const VkQueue sync_q = chain->base.win32_present_sync.queue;
   const uint64_t sync_fid = chain->base.win32_present_sync.fence_id;
   const uint64_t sync_wval = chain->base.win32_present_sync.wait_val;
   chain->base.win32_present_sync.valid = false;

   if (!chain->d3d11.present_thread_active)
      return wsi_win32_d3d11_present_one(chain, image_index, present_id,
                                         sync_ok, sync_q, sync_fid, sync_wval);

   mtx_lock(&chain->acquire_mutex);
   image->state = WSI_IMAGE_QUEUED;
   mtx_unlock(&chain->acquire_mutex);

   mtx_lock(&chain->d3d11.present_mutex);
   while (chain->d3d11.present_count >= 16u)
      cnd_wait(&chain->d3d11.present_cond, &chain->d3d11.present_mutex);
   uint32_t tail = (chain->d3d11.present_head + chain->d3d11.present_count) % 16u;
   chain->d3d11.present_queue[tail] = image_index;
   chain->d3d11.present_id_queue[tail] = present_id;
   chain->d3d11.present_sync_valid_queue[tail] = sync_ok;
   chain->d3d11.present_queue_vk[tail] = sync_q;
   chain->d3d11.present_fence_id_queue[tail] = sync_fid;
   chain->d3d11.present_wait_val_queue[tail] = sync_wval;
   chain->d3d11.present_count++;
   VkResult ret = chain->d3d11.last_present_result;
   if (ret == VK_SUBOPTIMAL_KHR)
      chain->d3d11.last_present_result = VK_SUCCESS;
   cnd_signal(&chain->d3d11.present_cond);
   mtx_unlock(&chain->d3d11.present_mutex);
   return ret;
}

static VkResult
wsi_win32_wait_for_present(struct wsi_swapchain *wsi_chain,
                           uint64_t waitValue,
                           uint64_t timeout)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)wsi_chain;
   if (chain->d3d11.active && chain->d3d11.present_thread_active &&
       chain->d3d11.present_wait_cond_init) {
      mtx_lock(&chain->d3d11.present_mutex);
      VkResult res = VK_SUCCESS;
      if (chain->d3d11.completed_present_id < waitValue) {
         if (timeout == 0) {
            res = VK_TIMEOUT;
         } else if (timeout == UINT64_MAX) {
            while (chain->d3d11.completed_present_id < waitValue &&
                   !chain->d3d11.present_stop &&
                   chain->d3d11.last_present_result != VK_ERROR_DEVICE_LOST) {
               int r = u_cnd_monotonic_wait(&chain->d3d11.present_wait_cond,
                                            &chain->d3d11.present_mutex);
               if (r != thrd_success) {
                  res = VK_ERROR_OUT_OF_DATE_KHR;
                  break;
               }
            }
         } else {
            const uint64_t abs_timeout = os_time_get_absolute_timeout(timeout);
            struct timespec abs_ts;
            timespec_from_nsec(&abs_ts, abs_timeout);
            while (chain->d3d11.completed_present_id < waitValue &&
                   !chain->d3d11.present_stop &&
                   chain->d3d11.last_present_result != VK_ERROR_DEVICE_LOST) {
               int r = u_cnd_monotonic_timedwait(&chain->d3d11.present_wait_cond,
                                                 &chain->d3d11.present_mutex,
                                                 &abs_ts);
               if (r == thrd_timedout) {
                  res = VK_TIMEOUT;
                  break;
               } else if (r != thrd_success) {
                  res = VK_ERROR_OUT_OF_DATE_KHR;
                  break;
               }
            }
         }
      }
      if (chain->d3d11.last_present_result == VK_ERROR_DEVICE_LOST)
         res = VK_ERROR_DEVICE_LOST;
      mtx_unlock(&chain->d3d11.present_mutex);
      return res;
   }
   return wsi_swapchain_wait_for_present_semaphore(
      wsi_chain, waitValue, timeout);
}

static VkResult
wsi_win32_queue_present(struct wsi_swapchain *drv_chain,
                        uint32_t image_index,
                        uint64_t present_id,
                        const VkPresentRegionKHR *damage)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *) drv_chain;
   assert(image_index < chain->base.image_count);
   struct wsi_win32_image *image = &chain->images[image_index];

   assert(image->state == WSI_IMAGE_DRAWING);

   if (chain->dxgi)
      return wsi_win32_queue_present_dxgi(chain, image, damage);

   if (chain->d3d11.active)
      return wsi_win32_queue_present_d3d11(chain, image_index, present_id, image, damage);

   char *ptr = (char *)image->base.cpu_map;
   char *dptr = (char *)image->sw.ppvBits;

   if (chain->sw_rb_swap) {
      for (unsigned h = 0; h < chain->extent.height; h++) {
         const uint32_t *src = (const uint32_t *)ptr;
         uint32_t *dst = (uint32_t *)dptr;
         for (unsigned w = 0; w < chain->extent.width; w++) {
            uint32_t px = src[w];
            dst[w] = (px & 0xff00ff00u) | ((px & 0x00ff0000u) >> 16) |
                     ((px & 0x000000ffu) << 16);
         }
         dptr += image->sw.bmp_row_pitch;
         ptr += image->base.row_pitches[0];
      }
   } else {
      for (unsigned h = 0; h < chain->extent.height; h++) {
         memcpy(dptr, ptr, chain->extent.width * 4);
         dptr += image->sw.bmp_row_pitch;
         ptr += image->base.row_pitches[0];
      }
   }
   if (chain->chain_dc && image->sw.dc) {
      StretchBlt(chain->chain_dc, 0, 0, chain->extent.width, chain->extent.height,
                 image->sw.dc, 0, 0, chain->extent.width, chain->extent.height, SRCCOPY);
   }

   wsi_win32_set_image_idle(chain, image);

   return chain->status;
}

static VkResult
wsi_win32_surface_create_swapchain_dxgi(
   wsi_win32_surface *surface,
   VkDevice device,
   struct wsi_win32 *wsi,
   const VkSwapchainCreateInfoKHR *create_info,
   struct wsi_win32_swapchain *chain)
{
   IDXGIFactory4 *factory = wsi->dxgi.factory;
   ID3D12CommandQueue *queue =
      (ID3D12CommandQueue *)wsi->wsi->win32.get_d3d12_command_queue(device);

   DXGI_ALPHA_MODE alpha_mode;
   switch (create_info->compositeAlpha) {
   case VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_IGNORE;
      break;
   case VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_PREMULTIPLIED;
      break;
   case VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR:
      alpha_mode = DXGI_ALPHA_MODE_STRAIGHT;
      break;
   default:
      alpha_mode = DXGI_ALPHA_MODE_UNSPECIFIED;
      break;
   }

   DXGI_SWAP_CHAIN_DESC1 desc = {
      create_info->imageExtent.width,
      create_info->imageExtent.height,
      wsi_win32_vk_to_dxgi_format(create_info->imageFormat),
      create_info->imageArrayLayers > 1,  // Stereo
      { 1 },                              // SampleDesc
      0,                                  // Usage (filled in below)
      create_info->minImageCount,
      DXGI_SCALING_STRETCH,
      DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
      alpha_mode,
      chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR ?
         DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u
   };

   const VkImageUsageFlags2KHR image_usage = vk_swapchain_usage_flags(create_info);

   if (image_usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
      desc.BufferUsage |= DXGI_USAGE_SHADER_INPUT;

   if (image_usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
      desc.BufferUsage |= DXGI_USAGE_RENDER_TARGET_OUTPUT;

   IDXGISwapChain1 *swapchain1;
   if (FAILED(factory->CreateSwapChainForComposition(queue, &desc, NULL, &swapchain1)) ||
       FAILED(swapchain1->QueryInterface(&chain->dxgi)))
      return VK_ERROR_INITIALIZATION_FAILED;

   wsi_win32_apply_swapchain_colorspace_dxgi(swapchain1, chain->color_space);
   swapchain1->Release();

   if (!surface->target &&
       FAILED(wsi->dxgi.dcomp->CreateTargetForHwnd(surface->base.hwnd, false, &surface->target)))
      return VK_ERROR_INITIALIZATION_FAILED;

   if (!surface->visual) {
      if (FAILED(wsi->dxgi.dcomp->CreateVisual(&surface->visual)) ||
          FAILED(surface->target->SetRoot(surface->visual)) ||
          FAILED(surface->visual->SetContent(chain->dxgi)) ||
          FAILED(wsi->dxgi.dcomp->Commit()))
         return VK_ERROR_INITIALIZATION_FAILED;

      surface->current_swapchain = chain;
   }
   return VK_SUCCESS;
}

static uint16_t
wsi_win32_clamp_u16_scaled(float v, float scale, uint16_t max_val)
{
   if (!isfinite(v) || v <= 0.0f)
      return 0u;
   double s = (double)v * (double)scale + 0.5;
   if (s >= (double)max_val)
      return max_val;
   return (uint16_t)s;
}

static uint32_t
wsi_win32_clamp_u32_scaled(float v, float scale, uint32_t max_val)
{
   if (!isfinite(v) || v <= 0.0f)
      return 0u;
   double s = (double)v * (double)scale + 0.5;
   if (s >= (double)max_val)
      return max_val;
   return (uint32_t)s;
}

static void
wsi_win32_swapchain_set_hdr_metadata(struct wsi_swapchain *drv_chain,
                                     const VkHdrMetadataEXT *pMetadata)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   if (!chain || !pMetadata)
      return;

   DXGI_HDR_METADATA_HDR10 md = {};
   md.RedPrimary[0] =
      wsi_win32_clamp_u16_scaled(pMetadata->displayPrimaryRed.x, 50000.0f, 50000u);
   md.RedPrimary[1] =
      wsi_win32_clamp_u16_scaled(pMetadata->displayPrimaryRed.y, 50000.0f, 50000u);
   md.GreenPrimary[0] =
      wsi_win32_clamp_u16_scaled(pMetadata->displayPrimaryGreen.x, 50000.0f, 50000u);
   md.GreenPrimary[1] =
      wsi_win32_clamp_u16_scaled(pMetadata->displayPrimaryGreen.y, 50000.0f, 50000u);
   md.BluePrimary[0] =
      wsi_win32_clamp_u16_scaled(pMetadata->displayPrimaryBlue.x, 50000.0f, 50000u);
   md.BluePrimary[1] =
      wsi_win32_clamp_u16_scaled(pMetadata->displayPrimaryBlue.y, 50000.0f, 50000u);
   md.WhitePoint[0] =
      wsi_win32_clamp_u16_scaled(pMetadata->whitePoint.x, 50000.0f, 50000u);
   md.WhitePoint[1] =
      wsi_win32_clamp_u16_scaled(pMetadata->whitePoint.y, 50000.0f, 50000u);
   md.MaxMasteringLuminance =
      wsi_win32_clamp_u32_scaled(pMetadata->maxLuminance, 1.0f, 65535u);
   md.MinMasteringLuminance =
      wsi_win32_clamp_u32_scaled(pMetadata->minLuminance, 10000.0f, 65535u);
   md.MaxContentLightLevel =
      wsi_win32_clamp_u16_scaled(pMetadata->maxContentLightLevel, 1.0f, 65535u);
   md.MaxFrameAverageLightLevel =
      wsi_win32_clamp_u16_scaled(pMetadata->maxFrameAverageLightLevel, 1.0f, 65535u);

   if (chain->dxgi) {
      if (wsi_win32_is_hdr_color_space(chain->color_space))
         wsi_win32_apply_hdr_metadata_dxgi(chain->dxgi, true, &md);
      return;
   }

   if (chain->d3d11.active && chain->wsi && chain->wsi->d3d11.lock_init) {
      mtx_lock(&chain->wsi->d3d11.lock);
      chain->d3d11.hdr_metadata = md;
      chain->d3d11.has_hdr_metadata = true;
      if (chain->d3d11.swapchain &&
          wsi_win32_is_hdr_color_space(chain->color_space)) {
         wsi_win32_apply_hdr_metadata_dxgi(chain->d3d11.swapchain, true, &md);
      }
      mtx_unlock(&chain->wsi->d3d11.lock);
   }
}

static void
wsi_win32_d3d11_set_present_mode(struct wsi_swapchain *drv_chain,
                                 VkPresentModeKHR mode)
{
   struct wsi_win32_swapchain *chain = (struct wsi_win32_swapchain *)drv_chain;
   drv_chain->present_mode = mode;
   if (chain->wsi && chain->wsi->d3d11.lock_init) {
      uint32_t latency =
         wsi_win32_d3d11_compute_latency(chain->base.image_count, mode);
      mtx_lock(&chain->wsi->d3d11.lock);
      wsi_win32_d3d11_set_max_latency_locked(chain->wsi, latency);
      mtx_unlock(&chain->wsi->d3d11.lock);
   }
}

static VkResult
wsi_win32_surface_create_swapchain_d3d11(
   wsi_win32_surface *surface,
   VkDevice device,
   struct wsi_win32 *wsi,
   const VkSwapchainCreateInfoKHR *create_info,
   struct wsi_win32_swapchain *chain)
{
   const HWND hwnd = surface->base.hwnd;
   const bool valid_hwnd = hwnd && IsWindow(hwnd);
   const LONG_PTR wnd_style = valid_hwnd ? GetWindowLongPtr(hwnd, GWL_STYLE) : 0;
   const bool is_child_wnd = valid_hwnd && ((wnd_style & WS_CHILD) != 0);

   chain->d3d11.active = true;
   chain->d3d11.src_format = wsi_win32_vk_to_dxgi_format(create_info->imageFormat);
   chain->d3d11.format = chain->d3d11.src_format;
   chain->d3d11.needs_format_blit = false;
   if (wsi->d3d11.is_aurora_agx && !is_child_wnd &&
       chain->d3d11.src_format == DXGI_FORMAT_R8G8B8A8_UNORM &&
       debug_get_bool_option("MESA_VK_WSI_D3D11_BGRA_PROMOTE", true)) {
      mtx_lock(&wsi->d3d11.lock);
      bool ok = wsi_win32_d3d11_ensure_blit_pipeline_locked(wsi);
      mtx_unlock(&wsi->d3d11.lock);
      if (ok) {
         chain->d3d11.format = DXGI_FORMAT_B8G8R8A8_UNORM;
         chain->d3d11.needs_format_blit = true;
      }
   }
   chain->d3d11.is_child_wnd = is_child_wnd;
   chain->d3d11.allow_tearing =
      !is_child_wnd && wsi->d3d11.allow_tearing;
   chain->base.set_present_mode = wsi_win32_d3d11_set_present_mode;

   DXGI_SWAP_CHAIN_DESC1 scd = {};
   scd.Width = MAX2(create_info->imageExtent.width, 1u);
   scd.Height = MAX2(create_info->imageExtent.height, 1u);
   scd.Format = chain->d3d11.format;
   scd.Stereo = FALSE;
   scd.SampleDesc.Count = 1;
   scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
   scd.BufferCount = MAX2(MIN2(create_info->minImageCount + 1u, 8u), 4u);
   scd.Scaling = DXGI_SCALING_STRETCH;
   scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
   scd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
   scd.Flags = chain->d3d11.allow_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;

   /* Drain oldSwapchain's async present thread and any OTHER swapchain bound
    * to this HWND across all VkInstances in this process before touching
    * IDXGISwapChain1 ownership. Route old_chain and every matching swapchain
    * through the same present_stopping / global_pins protocol under
    * g_wsi_d3d11_global_lock so concurrent swapchain creators or destroys
    * never stop the same thread in parallel or free it while stopping. */
   struct wsi_win32_swapchain *old_chain = NULL;
   if (create_info->oldSwapchain != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(wsi_swapchain, old_base, create_info->oldSwapchain);
      old_chain = (struct wsi_win32_swapchain *)old_base;
   }

   if (old_chain || hwnd) {
      for (;;) {
         struct wsi_win32_swapchain *to_stop = NULL;
         bool wait_other_stopper = false;
         AcquireSRWLockExclusive(&g_wsi_d3d11_global_lock);
         if (old_chain && old_chain != chain && !old_chain->d3d11.destroying) {
            if (old_chain->d3d11.present_stopping) {
               wait_other_stopper = true;
            } else if (old_chain->d3d11.present_thread_active) {
               old_chain->d3d11.present_stopping = true;
               old_chain->d3d11.global_pins++;
               to_stop = old_chain;
            }
         }
         if (!to_stop && !wait_other_stopper && hwnd) {
            for (struct wsi_win32_swapchain *it = g_wsi_d3d11_swapchains; it;
                 it = it->d3d11.next_global) {
               if (it == chain || it->wnd != hwnd || it->d3d11.destroying)
                  continue;
               if (it->d3d11.present_stopping) {
                  wait_other_stopper = true;
                  break;
               }
               if (it->d3d11.present_thread_active) {
                  it->d3d11.present_stopping = true;
                  it->d3d11.global_pins++;
                  to_stop = it;
                  break;
               }
            }
         }
         if (wait_other_stopper) {
            SleepConditionVariableSRW(&g_wsi_d3d11_global_cv,
                                      &g_wsi_d3d11_global_lock, INFINITE, 0);
            ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);
            continue;
         }
         ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);
         if (!to_stop)
            break;
         wsi_win32_d3d11_stop_present_thread(to_stop);
         AcquireSRWLockExclusive(&g_wsi_d3d11_global_lock);
         to_stop->d3d11.present_stopping = false;
         to_stop->d3d11.global_pins--;
         WakeAllConditionVariable(&g_wsi_d3d11_global_cv);
         ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);
      }
   }

   /* Detach existing IDXGISwapChain1s on this HWND across the process.
    * Lock order is always g_wsi_d3d11_global_lock -> one wsi->d3d11.lock.
    * First detach foreign-device swapchains, then lock our own wsi->d3d11.lock
    * before stealing/releasing same-device swapchains so synchronous child
    * presents cannot race with swapchain transfer. */
   IDXGISwapChain1 *reused_sc = NULL;
   bool detached_other_same_dev = false;
   AcquireSRWLockExclusive(&g_wsi_d3d11_global_lock);
   if (old_chain && old_chain->wsi != wsi && old_chain->wnd == hwnd) {
      struct wsi_win32 *ow = old_chain->wsi;
      if (ow && ow->d3d11.lock_init)
         mtx_lock(&ow->d3d11.lock);
      if (old_chain->d3d11.swapchain && old_chain->d3d11.swapchain_hwnd == hwnd) {
         wsi_win32_d3d11_clear_rtv_cache_locked(old_chain);
         old_chain->d3d11.swapchain->Release();
         old_chain->d3d11.swapchain = NULL;
         old_chain->d3d11.swapchain_hwnd = NULL;
         if (ow && ow->d3d11.ctx) {
            ow->d3d11.ctx->ClearState();
            ow->d3d11.ctx->Flush();
         }
      }
      if (ow && ow->d3d11.lock_init)
         mtx_unlock(&ow->d3d11.lock);
   }
   for (struct wsi_win32_swapchain *it = g_wsi_d3d11_swapchains; it;
        it = it->d3d11.next_global) {
      if (it == chain || it->wsi == wsi || it->wnd != hwnd)
         continue;
      struct wsi_win32 *ow = it->wsi;
      if (ow && ow->d3d11.lock_init)
         mtx_lock(&ow->d3d11.lock);
      if (it->d3d11.swapchain && it->d3d11.swapchain_hwnd == hwnd) {
         wsi_win32_d3d11_clear_rtv_cache_locked(it);
         it->d3d11.swapchain->Release();
         it->d3d11.swapchain = NULL;
         it->d3d11.swapchain_hwnd = NULL;
         if (ow && ow->d3d11.ctx) {
            ow->d3d11.ctx->ClearState();
            ow->d3d11.ctx->Flush();
         }
      }
      if (ow && ow->d3d11.lock_init)
         mtx_unlock(&ow->d3d11.lock);
   }

   mtx_lock(&wsi->d3d11.lock);
   if (wsi->d3d11.dev) {
      HRESULT rr = wsi->d3d11.dev->GetDeviceRemovedReason();
      if (FAILED(rr))
         wsi_win32_d3d11_recreate_device_locked(wsi, rr);
   }
   if (old_chain && old_chain->wsi == wsi && old_chain->d3d11.swapchain &&
       old_chain->d3d11.swapchain_hwnd == hwnd) {
      wsi_win32_d3d11_clear_rtv_cache_locked(old_chain);
      if (old_chain->d3d11.dev_gen == wsi->d3d11.dev_gen) {
         reused_sc = old_chain->d3d11.swapchain;
      } else {
         old_chain->d3d11.swapchain->Release();
         detached_other_same_dev = true;
      }
      old_chain->d3d11.swapchain = NULL;
      old_chain->d3d11.swapchain_hwnd = NULL;
   }
   for (struct wsi_win32_swapchain *it = g_wsi_d3d11_swapchains; it;
        it = it->d3d11.next_global) {
      if (it == chain || it->wsi != wsi || !it->d3d11.swapchain ||
          it->d3d11.swapchain_hwnd != hwnd)
         continue;
      if (!reused_sc && it->d3d11.dev_gen == wsi->d3d11.dev_gen) {
         wsi_win32_d3d11_clear_rtv_cache_locked(it);
         reused_sc = it->d3d11.swapchain;
         it->d3d11.swapchain = NULL;
         it->d3d11.swapchain_hwnd = NULL;
      } else {
         wsi_win32_d3d11_clear_rtv_cache_locked(it);
         it->d3d11.swapchain->Release();
         it->d3d11.swapchain = NULL;
         it->d3d11.swapchain_hwnd = NULL;
         detached_other_same_dev = true;
      }
   }
   ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);
   HRESULT hr = E_FAIL;
   bool reused_ok = false;
   if (reused_sc && wsi->d3d11.dev && wsi->d3d11.ctx) {
      wsi->d3d11.ctx->ClearState();
      wsi->d3d11.ctx->Flush();
      hr = reused_sc->ResizeBuffers(scd.BufferCount, scd.Width, scd.Height,
                                    scd.Format, scd.Flags);
      if (FAILED(hr) && scd.Flags) {
         scd.Flags = 0u;
         chain->d3d11.allow_tearing = false;
         hr = reused_sc->ResizeBuffers(scd.BufferCount, scd.Width, scd.Height,
                                       scd.Format, 0u);
      }
      HRESULT post_rr = wsi->d3d11.dev->GetDeviceRemovedReason();
      if (SUCCEEDED(hr) && SUCCEEDED(post_rr)) {
         chain->d3d11.swapchain = reused_sc;
         reused_ok = true;
         if (wsi_win32_trace_enabled()) {
            wsi_win32_diag_log("d3d11 ResizeBuffers OK hwnd=%p %ux%u child=%d\n",
                               (void *)hwnd, scd.Width, scd.Height, (int)is_child_wnd);
         }
      } else {
         wsi_win32_diag_log("d3d11 ResizeBuffers FAILED hr=0x%08lx reason=0x%08lx hwnd=%p %ux%u child=%d, recreating\n",
                            (unsigned long)hr, (unsigned long)post_rr,
                            (void *)hwnd, scd.Width, scd.Height,
                            (int)is_child_wnd);
         reused_sc->Release();
         reused_sc = NULL;
         if (FAILED(post_rr)) {
            wsi_win32_d3d11_recreate_device_locked(wsi, post_rr);
         } else {
            wsi->d3d11.ctx->ClearState();
            wsi->d3d11.ctx->Flush();
         }
      }
   } else if (detached_other_same_dev && wsi->d3d11.ctx) {
      wsi->d3d11.ctx->ClearState();
      wsi->d3d11.ctx->Flush();
   }

   if (!chain->d3d11.swapchain && wsi->d3d11.dev && wsi->d3d11.factory) {
      for (int attempt = 0; attempt < 2 && !chain->d3d11.swapchain; attempt++) {
         hr = wsi->d3d11.factory->CreateSwapChainForHwnd(
            wsi->d3d11.dev, hwnd, &scd, NULL, NULL,
            &chain->d3d11.swapchain);
         if (FAILED(hr) && (scd.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING)) {
            scd.Flags = 0u;
            chain->d3d11.allow_tearing = false;
            hr = wsi->d3d11.factory->CreateSwapChainForHwnd(
               wsi->d3d11.dev, hwnd, &scd, NULL, NULL,
               &chain->d3d11.swapchain);
         }
         if (FAILED(hr) &&
             (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) &&
             attempt == 0) {
            HRESULT rr = wsi->d3d11.dev->GetDeviceRemovedReason();
            if (!wsi_win32_d3d11_recreate_device_locked(wsi, FAILED(rr) ? rr : hr))
               break;
            continue;
         }
         if (FAILED(hr) && valid_hwnd) {
            /* Try FLIP_SEQUENTIAL before giving up on a real window. Never fall
             * back to legacy BitBlt DXGI_SWAP_EFFECT_DISCARD, which aurora_dxgi.c
             * intentionally skips when no DWM redirection dst is bound. */
            HRESULT hr_flip_discard = hr;
            scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
            scd.BufferCount = 2u;
            scd.Flags = 0u;
            chain->d3d11.allow_tearing = false;
            hr = wsi->d3d11.factory->CreateSwapChainForHwnd(
               wsi->d3d11.dev, hwnd, &scd, NULL, NULL,
               &chain->d3d11.swapchain);
            if (FAILED(hr)) {
               HRESULT rr = wsi->d3d11.dev ? wsi->d3d11.dev->GetDeviceRemovedReason() : S_OK;
               wsi_win32_diag_log(
                  "d3d11 CreateSwapChainForHwnd FAILED hwnd=%p %ux%u child=%d style=0x%lx flip_discard=0x%08lx flip_seq=0x%08lx reason=0x%08lx\n",
                  (void *)hwnd, scd.Width, scd.Height, (int)is_child_wnd,
                  (unsigned long)wnd_style, (unsigned long)hr_flip_discard,
                  (unsigned long)hr, (unsigned long)rr);
            }
         }
         break;
      }
   }

   chain->d3d11.dev_gen = wsi->d3d11.dev_gen;
   if (wsi->d3d11.dev5 && wsi->d3d11.ctx4) {
      if (SUCCEEDED(wsi->d3d11.dev5->CreateFence(
             0, D3D11_FENCE_FLAG_NONE,
             IID_PPV_ARGS(&chain->d3d11.copy_done_fence)))) {
         chain->d3d11.copy_done_event = CreateEventW(NULL, TRUE, FALSE, NULL);
         chain->d3d11.present_wait_event = CreateEventW(NULL, TRUE, FALSE, NULL);
         if (!chain->d3d11.copy_done_event || !chain->d3d11.present_wait_event) {
            if (chain->d3d11.copy_done_event) {
               CloseHandle(chain->d3d11.copy_done_event);
               chain->d3d11.copy_done_event = NULL;
            }
            if (chain->d3d11.present_wait_event) {
               CloseHandle(chain->d3d11.present_wait_event);
               chain->d3d11.present_wait_event = NULL;
            }
            chain->d3d11.copy_done_fence->Release();
            chain->d3d11.copy_done_fence = NULL;
         }
      }
   }
   if (SUCCEEDED(hr) && chain->d3d11.swapchain) {
      chain->d3d11.swapchain_hwnd = hwnd;
      chain->d3d11.retry_swapchain = false;
      wsi->d3d11.factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
      wsi_win32_d3d11_set_max_latency_locked(
         wsi, wsi_win32_d3d11_compute_latency(create_info->minImageCount,
                                              chain->base.present_mode));
      wsi_win32_apply_swapchain_colorspace_dxgi(
         chain->d3d11.swapchain, chain->color_space);
      if (reused_ok && !wsi_win32_is_hdr_color_space(chain->color_space)) {
         wsi_win32_apply_hdr_metadata_dxgi(chain->d3d11.swapchain, false, NULL);
      }
      if (!reused_ok && wsi_win32_trace_enabled()) {
         wsi_win32_diag_log("d3d11 CreateSwapChainForHwnd OK hwnd=%p %ux%u srcFmt=%u scFmt=%u blit=%d gpuFence=%d imgs=%u bufs=%u mode=%u tear=%d flags=0x%x child=%d effect=%u\n",
                            (void *)hwnd, scd.Width, scd.Height,
                            (unsigned)chain->d3d11.src_format,
                            (unsigned)scd.Format,
                            (int)chain->d3d11.needs_format_blit,
                            chain->d3d11.copy_done_fence != NULL ? 1 : 0,
                            (unsigned)create_info->minImageCount,
                            (unsigned)scd.BufferCount,
                            (unsigned)chain->base.present_mode,
                            (int)chain->d3d11.allow_tearing,
                            (unsigned)scd.Flags,
                            (int)is_child_wnd,
                            (unsigned)scd.SwapEffect);
      }
   } else {
      /* Headless / Session 0 fallback: keep full hardware GPU Vulkan -> KMT
       * shared texture -> D3D11 CopyResource pipeline into an offscreen target,
       * and allow retry on Present if this is a live window. */
      chain->d3d11.swapchain = NULL;
      chain->d3d11.swapchain_hwnd = NULL;
      chain->d3d11.retry_swapchain = valid_hwnd;
      if (wsi->d3d11.dev) {
         D3D11_TEXTURE2D_DESC td = {};
         td.Width = scd.Width;
         td.Height = scd.Height;
         td.MipLevels = 1;
         td.ArraySize = 1;
         td.Format = chain->d3d11.format;
         td.SampleDesc.Count = 1;
         td.Usage = D3D11_USAGE_DEFAULT;
         td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
         wsi->d3d11.dev->CreateTexture2D(&td, NULL, &chain->d3d11.headless_target);
      }
   }
   mtx_unlock(&wsi->d3d11.lock);

   if (chain->d3d11.swapchain) {
      AcquireSRWLockExclusive(&g_wsi_d3d11_global_lock);
      chain->d3d11.next_global = g_wsi_d3d11_swapchains;
      g_wsi_d3d11_swapchains = chain;
      ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);
   }

   return VK_SUCCESS;
}

static VkResult
wsi_win32_surface_create_swapchain(
   VkIcdSurfaceBase *icd_surface,
   VkDevice device,
   struct wsi_device *wsi_device,
   const VkSwapchainCreateInfoKHR *create_info,
   const VkAllocationCallbacks *allocator,
   struct wsi_swapchain **swapchain_out)
{
   wsi_win32_surface *surface = (wsi_win32_surface *)icd_surface;
   struct wsi_win32 *wsi =
      (struct wsi_win32 *) wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];

   assert(create_info->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);

   const unsigned num_images = create_info->minImageCount;
   struct wsi_win32_swapchain *chain;
   size_t size = sizeof(*chain) + num_images * sizeof(chain->images[0]);

   chain = (wsi_win32_swapchain *)vk_zalloc(allocator, size,
                     8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   if (chain == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   int ret = mtx_init(&chain->acquire_mutex, mtx_plain);
   if (ret != thrd_success) {
      vk_free(allocator, chain);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   ret = u_cnd_monotonic_init(&chain->acquire_cond);
   if (ret != thrd_success) {
      mtx_destroy(&chain->acquire_mutex);
      vk_free(allocator, chain);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   const VkImageUsageFlags2KHR image_usage = vk_swapchain_usage_flags(create_info);

   struct wsi_dxgi_image_params dxgi_image_params = {
      { WSI_IMAGE_TYPE_DXGI },
   };
   dxgi_image_params.storage_image = (image_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;

   struct wsi_cpu_image_params cpu_image_params = {
      { WSI_IMAGE_TYPE_CPU },
   };

   bool supports_dxgi = wsi->dxgi.factory &&
                        wsi->dxgi.dcomp &&
                        wsi->wsi->win32.get_d3d12_command_queue;
   bool supports_d3d11 = !supports_dxgi &&
                         !wsi_device->sw &&
                         wsi_device->win32.use_d3d11_dxgi &&
                         wsi_win32_d3d11_ensure_device(wsi);
   struct wsi_base_image_params *image_params = (supports_dxgi || supports_d3d11) ?
      &dxgi_image_params.base : &cpu_image_params.base;

   VkResult result = wsi_swapchain_init(wsi_device, &chain->base, device,
                                        create_info, image_params,
                                        allocator);
   if (result != VK_SUCCESS) {
      u_cnd_monotonic_destroy(&chain->acquire_cond);
      mtx_destroy(&chain->acquire_mutex);
      vk_free(allocator, chain);
      return result;
   }

   chain->base.destroy = wsi_win32_swapchain_destroy;
   chain->base.get_wsi_image = wsi_win32_get_wsi_image;
   chain->base.acquire_next_image = wsi_win32_acquire_next_image;
   chain->base.release_images = wsi_win32_release_images;
   chain->base.queue_present = wsi_win32_queue_present;
   chain->base.wait_for_present = wsi_win32_wait_for_present;
   chain->base.wait_for_present2 = wsi_win32_wait_for_present;
   chain->base.set_hdr_metadata = wsi_win32_swapchain_set_hdr_metadata;
   chain->base.present_mode = wsi_swapchain_get_present_mode(wsi_device, create_info);
   chain->color_space = create_info->imageColorSpace;
   chain->extent = create_info->imageExtent;
   chain->sw_rb_swap =
      create_info->imageFormat == VK_FORMAT_R8G8B8A8_UNORM ||
      create_info->imageFormat == VK_FORMAT_R8G8B8A8_SRGB;

   chain->wsi = wsi;
   chain->status = VK_SUCCESS;

   chain->surface = surface;
   chain->wnd = surface->base.hwnd;

   if (supports_dxgi) {
      result = wsi_win32_surface_create_swapchain_dxgi(surface, device, wsi, create_info, chain);
      if (result != VK_SUCCESS)
         goto fail;
   } else if (supports_d3d11) {
      result = wsi_win32_surface_create_swapchain_d3d11(surface, device, wsi, create_info, chain);
      if (result != VK_SUCCESS)
         goto fail;
   }

   for (uint32_t image = 0; image < num_images; image++) {
      result = wsi_win32_image_init(device, chain,
                                    create_info, allocator,
                                    &chain->images[image]);
      if (result != VK_SUCCESS)
         goto fail;

      chain->base.image_count++;
   }

   if (chain->d3d11.active && chain->base.image_count >= 2u &&
       !chain->d3d11.is_child_wnd) {
      chain->d3d11.last_present_result = VK_SUCCESS;
      if (mtx_init(&chain->d3d11.present_mutex, mtx_plain) == thrd_success) {
         if (cnd_init(&chain->d3d11.present_cond) == thrd_success) {
            chain->d3d11.present_wait_cond_init =
               (u_cnd_monotonic_init(&chain->d3d11.present_wait_cond) == thrd_success);
            if (thrd_create(&chain->d3d11.present_thread,
                            wsi_win32_d3d11_present_thread_main,
                            chain) == thrd_success) {
               AcquireSRWLockExclusive(&g_wsi_d3d11_global_lock);
               chain->d3d11.present_thread_active = true;
               ReleaseSRWLockExclusive(&g_wsi_d3d11_global_lock);
            } else {
               if (chain->d3d11.present_wait_cond_init) {
                  u_cnd_monotonic_destroy(&chain->d3d11.present_wait_cond);
                  chain->d3d11.present_wait_cond_init = false;
               }
               cnd_destroy(&chain->d3d11.present_cond);
               mtx_destroy(&chain->d3d11.present_mutex);
            }
         } else {
            mtx_destroy(&chain->d3d11.present_mutex);
         }
      }
   }

   *swapchain_out = &chain->base;

   return VK_SUCCESS;

fail:
   if (surface->visual) {
      surface->visual->SetContent(NULL);
      surface->current_swapchain = NULL;
      wsi->dxgi.dcomp->Commit();
   }
   wsi_win32_swapchain_destroy(&chain->base, allocator);
   return result;
}

static IDXGIFactory4 *
dxgi_get_factory(bool debug)
{
   HMODULE dxgi_mod = wsi_win32_load_system32_dll("dxgi.dll");
   if (!dxgi_mod) {
      return NULL;
   }

   typedef HRESULT(WINAPI *PFN_CREATE_DXGI_FACTORY2)(UINT flags, REFIID riid, void **ppFactory);
   PFN_CREATE_DXGI_FACTORY2 CreateDXGIFactory2;

   CreateDXGIFactory2 = (PFN_CREATE_DXGI_FACTORY2)GetProcAddress(dxgi_mod, "CreateDXGIFactory2");
   if (!CreateDXGIFactory2) {
      return NULL;
   }

   UINT flags = 0;
   if (debug)
      flags |= DXGI_CREATE_FACTORY_DEBUG;

   IDXGIFactory4 *factory;
   HRESULT hr = CreateDXGIFactory2(flags, IID_PPV_ARGS(&factory));
   if (FAILED(hr)) {
      return NULL;
   }

   return factory;
}

static IDCompositionDevice *
dcomp_get_device()
{
   HMODULE dcomp_mod = wsi_win32_load_system32_dll("dcomp.dll");
   if (!dcomp_mod) {
      return NULL;
   }

   typedef HRESULT (STDAPICALLTYPE *PFN_DCOMP_CREATE_DEVICE)(IDXGIDevice *, REFIID, void **);
   PFN_DCOMP_CREATE_DEVICE DCompositionCreateDevice;

   DCompositionCreateDevice = (PFN_DCOMP_CREATE_DEVICE)GetProcAddress(dcomp_mod, "DCompositionCreateDevice");
   if (!DCompositionCreateDevice) {
      return NULL;
   }

   IDCompositionDevice *device;
   HRESULT hr = DCompositionCreateDevice(NULL, IID_PPV_ARGS(&device));
   if (FAILED(hr)) {
      return NULL;
   }

   return device;
}

VkResult
wsi_win32_init_wsi(struct wsi_device *wsi_device,
                   const VkAllocationCallbacks *alloc,
                   VkPhysicalDevice physical_device)
{
   struct wsi_win32 *wsi;
   VkResult result;

   wsi = (wsi_win32 *)vk_zalloc(alloc, sizeof(*wsi), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!wsi) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   wsi->physical_device = physical_device;
   wsi->alloc = alloc;
   wsi->wsi = wsi_device;

   if (mtx_init(&wsi->d3d11.lock, mtx_plain) == thrd_success)
      wsi->d3d11.lock_init = true;

   if (!wsi_device->sw && !wsi_device->win32.use_d3d11_dxgi) {
      wsi->dxgi.factory = dxgi_get_factory(WSI_DEBUG & WSI_DEBUG_DXGI);
      if (!wsi->dxgi.factory) {
         if (wsi->d3d11.lock_init)
            mtx_destroy(&wsi->d3d11.lock);
         vk_free(alloc, wsi);
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail;
      }
      wsi->dxgi.dcomp = dcomp_get_device();
      if (!wsi->dxgi.dcomp) {
         wsi->dxgi.factory->Release();
         if (wsi->d3d11.lock_init)
            mtx_destroy(&wsi->d3d11.lock);
         vk_free(alloc, wsi);
         result = VK_ERROR_INITIALIZATION_FAILED;
         goto fail;
      }
   }

   wsi->base.get_support = wsi_win32_surface_get_support;
   wsi->base.get_capabilities2 = wsi_win32_surface_get_capabilities2;
   wsi->base.get_formats = wsi_win32_surface_get_formats;
   wsi->base.get_formats2 = wsi_win32_surface_get_formats2;
   wsi->base.get_present_modes = wsi_win32_surface_get_present_modes;
   wsi->base.get_present_rectangles = wsi_win32_surface_get_present_rectangles;
   wsi->base.create_swapchain = wsi_win32_surface_create_swapchain;

   wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32] = &wsi->base;

   return VK_SUCCESS;

fail:
   wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32] = NULL;

   return result;
}

void
wsi_win32_finish_wsi(struct wsi_device *wsi_device,
                  const VkAllocationCallbacks *alloc)
{
   struct wsi_win32 *wsi =
      (struct wsi_win32 *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_WIN32];
   if (!wsi)
      return;

   wsi_win32_d3d11_release_blit_pipeline_locked(wsi);
   if (wsi->d3d11.ctx4)
      wsi->d3d11.ctx4->Release();
   if (wsi->d3d11.dev5)
      wsi->d3d11.dev5->Release();
   if (wsi->d3d11.factory)
      wsi->d3d11.factory->Release();
   if (wsi->d3d11.ctx)
      wsi->d3d11.ctx->Release();
   if (wsi->d3d11.dev)
      wsi->d3d11.dev->Release();
   if (wsi->d3d11.d3dcompiler_mod)
      FreeLibrary(wsi->d3d11.d3dcompiler_mod);
   if (wsi->d3d11.dxgi_mod)
      FreeLibrary(wsi->d3d11.dxgi_mod);
   if (wsi->d3d11.d3d11_mod)
      FreeLibrary(wsi->d3d11.d3d11_mod);
   if (wsi->d3d11.lock_init)
      mtx_destroy(&wsi->d3d11.lock);

   if (wsi->dxgi.factory)
      wsi->dxgi.factory->Release();
   if (wsi->dxgi.dcomp)
      wsi->dxgi.dcomp->Release();

   vk_free(alloc, wsi);
}
