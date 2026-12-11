/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_instance.h"

#include "hk_entrypoints.h"
#include "hk_physical_device.h"

#include "vulkan/wsi/wsi_common.h"

#include "util/build_id.h"
#include "hk_drirc.h"
#include "util/u_debug.h"
#include "util/driconf.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#ifdef _WIN32
#include <string.h>
#include "git_sha1.h" /* SS2.2 row P8: PACKAGE_VERSION / MESA_GIT_SHA1 */
#endif

VKAPI_ATTR VkResult VKAPI_CALL
hk_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   uint32_t version_override = vk_get_version_override();
   *pApiVersion = version_override ? version_override
                                   : VK_MAKE_VERSION(1, 4, VK_HEADER_VERSION);

   return VK_SUCCESS;
}

static const struct vk_instance_extension_table instance_extensions = {
#ifdef HK_USE_WSI_PLATFORM
   .KHR_get_surface_capabilities2 = true,
   .KHR_surface = true,
   .KHR_surface_maintenance1 = true,
   .KHR_surface_protected_capabilities = true,
   .EXT_surface_maintenance1 = true,
   .EXT_swapchain_colorspace = true,
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_XRANDR_EXT
   .EXT_acquire_xlib_display = true,
#endif
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .KHR_display = true,
   .KHR_get_display_properties2 = true,
   .EXT_direct_mode_display = true,
   .EXT_display_surface_counter = true,
   .EXT_acquire_drm_display = true,
#endif
#ifdef HK_WSI_WIN32
   /* honeykrisp-h1-execution.md SS4 item 2: the GDI/CPU present path
    * (wsi_common_win32.cpp, upstream-shipped already, SS4 header). */
   .KHR_win32_surface = true,
#endif
#ifndef HK_WSI_WIN32
   .EXT_headless_surface = true,
#endif
   .KHR_device_group_creation = true,
   .KHR_external_fence_capabilities = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_get_physical_device_properties2 = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
};

VKAPI_ATTR VkResult VKAPI_CALL
hk_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                        uint32_t *pPropertyCount,
                                        VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(
      &instance_extensions, pPropertyCount, pProperties);
}

#ifdef _WIN32
/*
 * Windows builds have no expat and no regex, so driconf uses its static table
 * (driconf_static.h, which does contain 00-hk-defaults.conf) with regexec()
 * stubbed to REG_NOMATCH: every engine_name_match / application_name_match
 * rule in that file silently never applies. Re-apply exactly those rules
 * here. The patterns are plain alternations, which REG_EXTENDED matches
 * unanchored, i.e. as substrings. An option set explicitly in the
 * environment keeps its value. Keep in sync with 00-hk-defaults.conf.
 */
static bool
hk_win_name_matches(const char *name, const char *const *alternatives,
                    unsigned count)
{
   for (unsigned i = 0; name && i < count; ++i) {
      if (strstr(name, alternatives[i]))
         return true;
   }
   return false;
}

static void
hk_win_engine_default(bool *option, const char *env_name)
{
   if (getenv(env_name) == NULL)
      *option = true;
}

static void
hk_apply_windows_drirc_rules(struct hk_instance *instance)
{
   const char *engine = instance->vk.app_info.engine_name;
   const char *app = instance->vk.app_info.app_name;
   static const char *const dxvk_or_vkd3d[] = {"DXVK", "vkd3d"};
   static const char *const vkd3d[] = {"vkd3d"};
   static const char *const csgo[] = {"csgo"};
   static const char *const aurora_d3d12[] = {"AuroraD3D12"};

   if (hk_win_name_matches(engine, dxvk_or_vkd3d, ARRAY_SIZE(dxvk_or_vkd3d))) {
      hk_win_engine_default(&instance->drirc.misc.disable_border_emulation,
                            "hk_disable_border_emulation");
      hk_win_engine_default(
         &instance->drirc.misc.enable_vertex_pipeline_stores_atomics,
         "hk_enable_vertex_pipeline_stores_atomics");
      hk_win_engine_default(&instance->drirc.misc.report_honeykrisp_driver_id,
                            "hk_report_honeykrisp_driver_id");
      hk_win_engine_default(&instance->drirc.misc.d3d_nearest_mip,
                            "hk_d3d_nearest_mip");
   }

   if (hk_win_name_matches(engine, vkd3d, ARRAY_SIZE(vkd3d))) {
      hk_win_engine_default(&instance->drirc.misc.fake_minmax,
                            "hk_fake_minmax");
      hk_win_engine_default(&instance->drirc.misc.sparse_strict_residency,
                            "hk_sparse_strict_residency");
      hk_win_engine_default(&instance->drirc.misc.image_view_min_lod,
                            "hk_image_view_min_lod");
   }

   if (hk_win_name_matches(engine, aurora_d3d12, ARRAY_SIZE(aurora_d3d12))) {
      hk_win_engine_default(&instance->drirc.misc.d3d_nearest_mip,
                            "hk_d3d_nearest_mip");
      hk_win_engine_default(&instance->drirc.misc.image_view_min_lod,
                            "hk_image_view_min_lod");
   }

   if (hk_win_name_matches(app, csgo, ARRAY_SIZE(csgo))) {
      hk_win_engine_default(&instance->drirc.misc.mutable_format_srgb_pair,
                            "hk_mutable_format_srgb_pair");
   }

   if (app && strcmp(app, "ggml-vulkan") == 0) {
      hk_win_engine_default(&instance->drirc.misc.report_honeykrisp_driver_id,
                            "hk_report_honeykrisp_driver_id");
   }
}
#endif

static void
hk_init_dri_options(struct hk_instance *instance)
{
   hk_parse_dri_options(&instance->drirc,
                        &(driConfigFileParseParams) {
                           .driverName = "hk",
                           .applicationName = instance->vk.app_info.app_name,
                           .applicationVersion = instance->vk.app_info.app_version,
                           .engineName = instance->vk.app_info.engine_name,
                           .engineVersion = instance->vk.app_info.engine_version,
                        });
#ifdef _WIN32
   hk_apply_windows_drirc_rules(instance);
#endif
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkInstance *pInstance)
{
   struct hk_instance *instance;
   VkResult result;

   if (pAllocator == NULL)
      pAllocator = vk_default_allocator();

   instance = vk_alloc(pAllocator, sizeof(*instance), 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(&dispatch_table,
                                               &hk_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_instance_entrypoints, false);

   result = vk_instance_init(&instance->vk, &instance_extensions,
                             &dispatch_table, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   hk_init_dri_options(instance);

   /*
    * honeykrisp-h1-execution.md SS4 item 4: `enumerate` is consulted
    * before the drm-node walk (VERIFIED vk_instance.c:445-457) -- Windows
    * has no DRM render nodes to walk, so install the enumerate callback
    * instead of try_create_for_drm rather than alongside it (leaving
    * try_create_for_drm NULL keeps enumerate_drm_physical_devices_locked's
    * drmGetDevices2() call unreached on Windows, VERIFIED
    * vk_instance.c:454-460 only takes that branch when
    * try_create_for_drm is non-NULL).
    */
#ifdef _WIN32
   instance->vk.physical_devices.enumerate = hk_enumerate_physical_devices_win;
#else
   instance->vk.physical_devices.try_create_for_drm =
      hk_create_drm_physical_device;
#endif
   instance->vk.physical_devices.destroy = hk_physical_device_destroy;

#ifdef _WIN32
   /*
    * honeykrisp-h1-execution.md SS2.2 row P8: build_id_find_nhdr_for_addr
    * only understands ELF/Mach-O note sections (VERIFIED
    * src/util/build_id.c has only DETECT_OS_APPLE/ELF paths) -- PE has no
    * build-id note, so this would always fail on Windows. Derive
    * driver_build_sha the same way agx_get_driver_uuid() derives the
    * driver UUID (agx_device.c) instead: BLAKE3(PACKAGE_VERSION
    * MESA_GIT_SHA1). Good enough for a disk-cache/pipeline-cache key (its
    * only consumer), doesn't need to be a real build-id.
    */
   {
      const char *driver_id = PACKAGE_VERSION MESA_GIT_SHA1;
      blake3_hasher blake3_ctx;
      _mesa_blake3_init(&blake3_ctx);
      _mesa_blake3_update(&blake3_ctx, driver_id, strlen(driver_id));
      static_assert(sizeof(instance->driver_build_sha) == BLAKE3_KEY_LEN);
      _mesa_blake3_final(&blake3_ctx, instance->driver_build_sha);
   }
#else
   const struct build_id_note *note =
      build_id_find_nhdr_for_addr(hk_CreateInstance);
   if (!note) {
      result = vk_errorf(NULL, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to find build-id");
      goto fail_init;
   }

   unsigned build_id_len = build_id_length(note);
   if (build_id_len < BUILD_ID_EXPECTED_HASH_LENGTH) {
      result = vk_errorf(NULL, VK_ERROR_INITIALIZATION_FAILED,
                         "build-id too short.  It needs to be a SHA");
      goto fail_init;
   }

   static_assert(sizeof(instance->driver_build_sha) == BLAKE3_KEY_LEN);
   copy_build_id_to_sha1(instance->driver_build_sha, note);
#endif

   *pInstance = hk_instance_to_handle(instance);
   return VK_SUCCESS;

fail_init:
   vk_instance_finish(&instance->vk);
fail_alloc:
   vk_free(pAllocator, instance);

   return result;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyInstance(VkInstance _instance,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_instance, instance, _instance);

   if (!instance)
      return;

   driDestroyOptionCache(&instance->drirc.options);
   driDestroyOptionInfo(&instance->drirc.available_options);

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
hk_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(hk_instance, instance, _instance);
   return vk_instance_get_proc_addr(&instance->vk, &hk_instance_entrypoints,
                                    pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return hk_GetInstanceProcAddr(instance, pName);
}
