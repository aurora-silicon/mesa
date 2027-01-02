/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native D3D11 / WDDM 2.0 Adapter & Device lifecycle, Caps, DeviceFuncs
 * table installation, in-process Gallium Asahi runtime bridge, and active
 * display-adapter driver-key admission gate.
 */
#include "aurora_d3d11.h"
#include "compiler/glsl_types.h"
#include "util/os_time.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

_Static_assert(offsetof(D3DDDI_DEVICECALLBACKS, pfnDeallocate2Cb) == 46 * sizeof(void *),
               "D3DDDI_DEVICECALLBACKS layout must match agxw_ddi_devicecallbacks");
_Static_assert(sizeof(struct aurora_gpu_bridge_v4) == (sizeof(void *) == 8 ? 64 : 36),
               "aurora_gpu_bridge_v4 size must match AuroraGpuBridge v4");
_Static_assert(offsetof(D3D11DDI_CORELAYER_DEVICECALLBACKS, pfnPerformAmortizedProcessingCb) ==
               offsetof(D3DWDDM2_0DDI_CORELAYER_DEVICECALLBACKS, pfnPerformAmortizedProcessingCb),
               "pfnPerformAmortizedProcessingCb offset must match across D3D11 and WDDM 2.0");

/* =========================================================================
 * Driver-Key Admission Gate & Diagnostics Log
 * Mirrors core/agxw_agreement.h section 5 (active display adapter Class key).
 * Discovers the active AppleAgxWddm PnP instance dynamically so all Apple
 * Silicon boards share one generic path without hardcoded ACPI HWIDs.
 * ========================================================================= */
#define AURORA_DISPLAY_CLASS_KEY L"SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}"
#define AURORA_CLASS_ROOT        L"SYSTEM\\CurrentControlSet\\Control\\Class\\"
#define AURORA_ENUM_ROOT         L"SYSTEM\\CurrentControlSet\\Enum\\"
#define AURORA_SERVICE_ENUM_KEY  L"SYSTEM\\CurrentControlSet\\Services\\AppleAgxWddm\\Enum"

static INIT_ONCE g_gate_once = INIT_ONCE_STATIC_INIT;
static bool g_gate_key_open = false;
static bool g_native_command_lists = false;
static bool g_sw_umd = false;
static bool g_sw_test = false;
static bool g_sw_all = false;
static bool g_sw_present = false;
static bool g_kmd_gate_valid = false;
static bool g_kmd_sw_umd = false;
static bool g_kmd_sw_test = false;
static bool g_kmd_sw_all = false;
static bool g_kmd_sw_present = false;
static bool g_adapter_identity_seen = false;
static WCHAR g_log_path[MAX_PATH];
static bool g_verbose_log = false;
static SRWLOCK g_log_lock = SRWLOCK_INIT;
static volatile LONG g_log_lines = 0;
static volatile LONG g_err_log_lines = 0;
#define AURORA_LOG_LINE_CAP 4000
#define AURORA_ERR_LOG_CAP  500

static bool
read_reg_switch(HKEY key, const WCHAR *name)
{
   DWORD val = 0, type = 0, sz = sizeof(val);
   LONG st = RegQueryValueExW(key, name, NULL, &type, (BYTE *)&val, &sz);
   return (st == ERROR_SUCCESS && type == REG_DWORD && sz == 4u &&
           val == AURORA_AGXW_SWITCH_ON);
}

static bool
wstr_contains_ci(const WCHAR *haystack, const WCHAR *needle)
{
   size_t nlen = wcslen(needle);
   if (nlen == 0)
      return true;
   for (const WCHAR *p = haystack; *p != L'\0'; ++p) {
      size_t i = 0;
      for (; i < nlen && p[i] != L'\0'; ++i) {
         WCHAR a = p[i], b = needle[i];
         if (a >= L'A' && a <= L'Z') a = (WCHAR)(a + (L'a' - L'A'));
         if (b >= L'A' && b <= L'Z') b = (WCHAR)(b + (L'a' - L'A'));
         if (a != b)
            break;
      }
      if (i == nlen)
         return true;
   }
   return false;
}

static HKEY
open_class_key_from_enum_instance(const WCHAR *instance_id)
{
   WCHAR enum_path[256] = {0}, drv[96] = {0}, class_path[256] = {0};
   if (!instance_id || instance_id[0] == L'\0' ||
       wcslen(AURORA_ENUM_ROOT) + wcslen(instance_id) >= ARRAY_SIZE(enum_path))
      return NULL;

   wcscpy(enum_path, AURORA_ENUM_ROOT);
   wcscat(enum_path, instance_id);

   HKEY enum_key = NULL;
   if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, enum_path, 0, KEY_QUERY_VALUE,
                     &enum_key) != ERROR_SUCCESS)
      return NULL;

   DWORD sz = sizeof(drv);
   LONG st = RegGetValueW(enum_key, NULL, L"Driver", RRF_RT_REG_SZ, NULL,
                          drv, &sz);
   RegCloseKey(enum_key);
   if (st != ERROR_SUCCESS || drv[0] != L'{' || wcschr(drv, L'\\') == NULL ||
       wcslen(AURORA_CLASS_ROOT) + wcslen(drv) >= ARRAY_SIZE(class_path))
      return NULL;

   wcscpy(class_path, AURORA_CLASS_ROOT);
   wcscat(class_path, drv);

   HKEY class_key = NULL;
   if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, class_path, 0, KEY_QUERY_VALUE,
                     &class_key) != ERROR_SUCCESS)
      return NULL;
   return class_key;
}

static HKEY
open_active_display_class_key(void)
{
   /* 1. Fast path: resolve active PnP instance from the unified AppleAgxWddm
    *    service Enum key (works for any ACPI HWID without hardcoding boards). */
   HKEY svc_enum = NULL;
   if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, AURORA_SERVICE_ENUM_KEY, 0,
                     KEY_QUERY_VALUE, &svc_enum) == ERROR_SUCCESS) {
      WCHAR inst[160] = {0};
      DWORD sz = sizeof(inst);
      LONG st = RegGetValueW(svc_enum, NULL, L"0", RRF_RT_REG_SZ, NULL,
                             inst, &sz);
      RegCloseKey(svc_enum);
      if (st == ERROR_SUCCESS && inst[0] != L'\0') {
         HKEY key = open_class_key_from_enum_instance(inst);
         if (key != NULL)
            return key;
      }
   }

   /* 2. Fallback: scan Display class subkeys (0000, 0001, ...) for an Aurora
    *    adapter key, preferring one with active admission switches. */
   HKEY cls = NULL;
   if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, AURORA_DISPLAY_CLASS_KEY, 0,
                     KEY_ENUMERATE_SUB_KEYS, &cls) != ERROR_SUCCESS)
      return NULL;

   HKEY fallback = NULL;
   for (DWORD idx = 0; idx < 64u; ++idx) {
      WCHAR subname[32] = {0};
      DWORD nlen = ARRAY_SIZE(subname);
      LONG st = RegEnumKeyExW(cls, idx, subname, &nlen, NULL, NULL, NULL, NULL);
      if (st == ERROR_NO_MORE_ITEMS)
         break;
      if (st != ERROR_SUCCESS || nlen != 4u ||
          subname[0] < L'0' || subname[0] > L'9')
         continue;

      HKEY sub = NULL;
      if (RegOpenKeyExW(cls, subname, 0, KEY_QUERY_VALUE, &sub) != ERROR_SUCCESS)
         continue;

      if (read_reg_switch(sub, L"AgxwFirstDrawUmd") ||
          read_reg_switch(sub, L"AgxwFirstDrawAll") ||
          read_reg_switch(sub, L"AgxwFirstDrawTest")) {
         if (fallback != NULL)
            RegCloseKey(fallback);
         RegCloseKey(cls);
         return sub;
      }

      if (fallback == NULL) {
         WCHAR match_id[128] = {0};
         DWORD msz = sizeof(match_id);
         if (RegGetValueW(sub, NULL, L"MatchingDeviceId", RRF_RT_REG_SZ, NULL,
                          match_id, &msz) == ERROR_SUCCESS &&
             (wstr_contains_ci(match_id, L"acpi\\aura") ||
              wstr_contains_ci(match_id, L"acpi\\ntas0024"))) {
            fallback = sub;
            continue;
         }
      }
      RegCloseKey(sub);
   }

   RegCloseKey(cls);
   return fallback;
}

static BOOL CALLBACK
gate_init_once(PINIT_ONCE once, PVOID param, PVOID *ctx)
{
   (void)once; (void)param; (void)ctx;
   /* Capture once per process so GetCaps and CreateDevice always agree.
    * Keep runtime emulation for the desktop while validating native replay. */
   WCHAR value[2];
   g_native_command_lists =
      GetEnvironmentVariableW(L"AURORA_D3D11_NATIVE_COMMAND_LISTS", value,
                              ARRAY_SIZE(value)) == 1 && value[0] == L'1';

   HKEY key = open_active_display_class_key();
   if (key == NULL)
      return TRUE;

   g_gate_key_open = true;
   g_sw_umd     = read_reg_switch(key, L"AgxwFirstDrawUmd");
   g_sw_test    = read_reg_switch(key, L"AgxwFirstDrawTest");
   g_sw_all     = read_reg_switch(key, L"AgxwFirstDrawAll");
   g_sw_present = read_reg_switch(key, L"AgxwFirstDrawPresent");

   DWORD lsz = sizeof(g_log_path);
   if (RegGetValueW(key, NULL, L"AgxwFirstDrawLog", RRF_RT_REG_SZ, NULL,
                    g_log_path, &lsz) != ERROR_SUCCESS)
      g_log_path[0] = L'\0';

   WCHAR vbuf[8] = {0};
   DWORD vn = GetEnvironmentVariableW(L"AURORA_VERBOSE_LOG", vbuf, ARRAY_SIZE(vbuf));
   g_verbose_log = (vn > 0 && vbuf[0] != L'\0' && vbuf[0] != L'0');

   RegCloseKey(key);
   return TRUE;
}

static void
gate_ensure_loaded(void)
{
   InitOnceExecuteOnce(&g_gate_once, gate_init_once, NULL, NULL);
}

DWORD
aurora_gate_reg_dword(const WCHAR *name, DWORD dflt)
{
   HKEY key = open_active_display_class_key();
   if (key == NULL)
      return dflt;
   DWORD val = 0, type = 0, sz = sizeof(val);
   LONG st = RegQueryValueExW(key, name, NULL, &type, (BYTE *)&val, &sz);
   RegCloseKey(key);
   return (st == ERROR_SUCCESS && type == REG_DWORD && sz == 4u) ? val : dflt;
}

static bool
wstr_basename_ieq(const WCHAR *path, size_t len, const char *ascii_name)
{
   size_t start = 0;
   for (size_t i = 0; i < len; ++i) {
      if (path[i] == L'\\' || path[i] == L'/')
         start = i + 1;
   }
   size_t n = strlen(ascii_name);
   if (len - start != n)
      return false;
   for (size_t i = 0; i < n; ++i) {
      WCHAR a = path[start + i];
      WCHAR b = (WCHAR)(unsigned char)ascii_name[i];
      if (a >= L'A' && a <= L'Z') a = (WCHAR)(a + (L'a' - L'A'));
      if (b >= L'A' && b <= L'Z') b = (WCHAR)(b + (L'a' - L'A'));
      if (a != b)
         return false;
   }
   return true;
}

static bool
gate_admit_current_process(const struct aurora_adapter *adapter)
{
   bool sw_umd, sw_test, sw_all;

   if (adapter && adapter->identity_valid &&
       (adapter->identity.features & AURORA_AGXW_FEAT_GATE_POLICY)) {
      sw_umd  = (adapter->identity.features & AURORA_AGXW_FEAT_D3D11_UMD) != 0;
      sw_test = (adapter->identity.features & AURORA_AGXW_FEAT_D3D11_TEST) != 0;
      sw_all  = (adapter->identity.features & AURORA_AGXW_FEAT_D3D11_ALL) != 0;
   } else if (g_kmd_gate_valid) {
      sw_umd  = g_kmd_sw_umd;
      sw_test = g_kmd_sw_test;
      sw_all  = g_kmd_sw_all;
   } else {
      gate_ensure_loaded();
      if (g_gate_key_open) {
         sw_umd  = g_sw_umd;
         sw_test = g_sw_test;
         sw_all  = g_sw_all;
      } else if ((adapter && adapter->identity_valid) || g_adapter_identity_seen) {
         /* Sandboxed AppContainer/UWP/WinUI3 processes cannot open HKLM
          * Services\AppleAgxWddm\Enum or Display class subkeys (ERROR_ACCESS_DENIED),
          * yet D3DKMTQueryAdapterInfo already proved the live AppleAgxWddm KMD.
          * Admit on the native GPU instead of forcing software D3D10Warp.dll. */
         sw_umd = true;
         sw_test = true;
         sw_all = true;
      } else {
         return false;
      }
   }

   WCHAR img[MAX_PATH] = {0};
   DWORD len = GetModuleFileNameW(NULL, img, ARRAY_SIZE(img));
   if (len == 0 || len >= ARRAY_SIZE(img))
      return false;

   if (wstr_basename_ieq(img, len, "aurora-offscreen-test.exe") ||
       wstr_basename_ieq(img, len, "aurora-gears-test.exe") ||
       wstr_basename_ieq(img, len, "d2dtext-probe.exe")) {
      return sw_test || sw_all;
   }
   if (wstr_basename_ieq(img, len, "dwm.exe")) {
      return sw_umd;
   }
   return sw_all;
}

bool
aurora_gate_present_real(void)
{
   if (g_kmd_gate_valid)
      return g_kmd_sw_present;
   gate_ensure_loaded();
   if (g_gate_key_open)
      return g_sw_present;
   return g_adapter_identity_seen;
}

static void
aurora_log_v(bool is_err, const char *fmt, va_list ap)
{
   gate_ensure_loaded();
   if (g_log_path[0] == L'\0')
      return;
   if (!is_err && !g_verbose_log)
      return;
   if (is_err) {
      if (InterlockedIncrement(&g_err_log_lines) > AURORA_ERR_LOG_CAP)
         return;
   } else {
      if (InterlockedIncrement(&g_log_lines) > AURORA_LOG_LINE_CAP)
         return;
   }

   char buf[1024];
   DWORD pid = GetCurrentProcessId();
   DWORD tid = GetCurrentThreadId();
   int prefix = snprintf(buf, sizeof(buf), "[native-d3d11 pid=%lu tid=%lu] ",
                         (unsigned long)pid, (unsigned long)tid);
   if (prefix < 0 || (size_t)prefix >= sizeof(buf))
      return;

   int n = vsnprintf(buf + prefix, sizeof(buf) - (size_t)prefix - 2u, fmt, ap);
   if (n < 0)
      return;
   size_t total = (size_t)prefix + (size_t)n;
   if (total >= sizeof(buf) - 2u)
      total = sizeof(buf) - 2u;
   buf[total++] = '\r';
   buf[total++] = '\n';

   AcquireSRWLockExclusive(&g_log_lock);
   HANDLE h = CreateFileW(g_log_path, FILE_APPEND_DATA,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h != INVALID_HANDLE_VALUE) {
      DWORD written = 0;
      WriteFile(h, buf, (DWORD)total, &written, NULL);
      CloseHandle(h);
   }
   ReleaseSRWLockExclusive(&g_log_lock);
}

void
aurora_log(const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   aurora_log_v(false, fmt, ap);
   va_end(ap);
}

void
aurora_log_err(const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   aurora_log_v(true, fmt, ap);
   va_end(ap);
}

void
aurora_set_error_at(struct aurora_device *dev, HRESULT hr,
                    const char *func, int line)
{
   if (hr != DXGI_DDI_ERR_WASSTILLDRAWING) {
      aurora_log_err("SetError(%s:%d) hr=0x%08lx",
                     func ? func : "?", line, (unsigned long)hr);
   }
   if (dev && dev->um_callbacks && dev->um_callbacks->pfnSetErrorCb)
      dev->um_callbacks->pfnSetErrorCb(dev->hRTCoreLayer, hr);
}

void
aurora_flush_and_wait(struct aurora_device *dev)
{
   if (!dev || !dev->pctx || !dev->screen)
      return;
   struct pipe_fence_handle *fence = NULL;
   aurora_flush_locked(dev, &fence);
   bool waited = false;
   if (fence) {
      waited = dev->screen->fence_finish(dev->screen, NULL, fence,
                                         OS_TIMEOUT_INFINITE);
      dev->screen->fence_reference(dev->screen, &fence, NULL);
   }
   if (waited)
      aurora_release_submit_fences_locked(dev, true);
   else
      aurora_poll_completed_submits_locked(dev);
}

/* Signal d3d11.dll's immediate-context amortized processing hook so the
 * runtime drains deferred object destructions (e.g., unbound UAVs/views and
 * their backing textures) on WDDM 2.0+ / D3D11 (where pfnPresentCb /
 * pfnSubmitCommandCb no longer trigger amortized processing automatically).
 * MUST ONLY be invoked from immediate-context DDI calls with NO locks held. */
void
aurora_perform_amortized_processing(struct aurora_device *dev)
{
   if (!dev || !dev->hRTCoreLayer.handle)
      return;
   dev->amortized_ops = 0u;
   PFND3D11DDI_PERFORM_AMORTIZED_PROCESSING_CB cb =
      dev->wddm20_um_callbacks
         ? dev->wddm20_um_callbacks->pfnPerformAmortizedProcessingCb
         : (dev->um_callbacks
               ? dev->um_callbacks->pfnPerformAmortizedProcessingCb
               : NULL);
   if (cb)
      cb(dev->hRTCoreLayer);
}

/* =========================================================================
 * Stable In-Process Bridge Pool (process-lifetime storage for alive/in_flight)
 * ========================================================================= */
#define AURORA_MAX_BRIDGE_SLOTS 32
static SRWLOCK g_bridge_pool_lock = SRWLOCK_INIT;
static struct aurora_bridge_slot g_bridge_pool[AURORA_MAX_BRIDGE_SLOTS];

bool
aurora_device_has_registered_render_ctx(struct aurora_device *dev)
{
   if (!dev || !dev->bridge_slot)
      return false;
   AcquireSRWLockShared(&g_bridge_pool_lock);
   bool has = (dev->bridge_slot->render_hctx != NULL);
   ReleaseSRWLockShared(&g_bridge_pool_lock);
   return has;
}

static HANDLE
aurora_device_render_hctx(struct aurora_device *dev)
{
   if (!dev || !dev->bridge_slot)
      return NULL;
   HANDLE hctx = NULL;
   AcquireSRWLockShared(&g_bridge_pool_lock);
   hctx = dev->bridge_slot->render_hctx;
   ReleaseSRWLockShared(&g_bridge_pool_lock);
   if (!hctx && dev->pctx) {
      (void)agx_context_ensure_queue(dev->pctx);
      AcquireSRWLockShared(&g_bridge_pool_lock);
      hctx = dev->bridge_slot->render_hctx;
      ReleaseSRWLockShared(&g_bridge_pool_lock);
   }
   return hctx;
}

static HRESULT APIENTRY CALLBACK
aurora_bridge_create_context_virtual_cb(
   HANDLE hRTDevice, D3DDDICB_CREATECONTEXTVIRTUAL *pData)
{
   if (!pData)
      return E_INVALIDARG;

   D3D10DDI_HRTCORELAYER hRTCoreLayer = { NULL };
   PFND3DWDDM2_0DDI_CREATECONTEXTVIRTUAL_CB wddm20_cb = NULL;
   PFND3DDDI_CREATECONTEXTVIRTUALCB raw_kt_cb = NULL;
   bool allow_render_reg = false;
   int slot_idx = -1;

   AcquireSRWLockShared(&g_bridge_pool_lock);
   for (unsigned i = 0; i < AURORA_MAX_BRIDGE_SLOTS; ++i) {
      if (g_bridge_pool[i].in_use &&
          g_bridge_pool[i].bridge.hRTDevice == hRTDevice) {
         slot_idx = (int)i;
         hRTCoreLayer = g_bridge_pool[i].hRTCoreLayer;
         wddm20_cb = g_bridge_pool[i].wddm20_create_ctx_virtual_cb;
         raw_kt_cb = g_bridge_pool[i].raw_kt_create_ctx_virtual_cb;
         allow_render_reg = g_bridge_pool[i].allow_wddm20_render_ctx;
         break;
      }
   }
   ReleaseSRWLockShared(&g_bridge_pool_lock);

   /* Route the real Gallium Asahi render queue (created after screen init,
    * without VA_INTERLOCK) through the WDDM 2.0 core-layer callback so
    * d3d11.dll registers our GPU render hContext for WDDM 2.2+ shared-fence
    * Signal/Wait, and record render_hctx for WDDM 2.1 Acquire/ReleaseResource
    * sync-token callbacks. Screen-init probe queues and VA-interlock helper
    * contexts stay on raw KT callbacks. */
   bool is_render_queue = false;
   if (allow_render_reg && pData->pPrivateDriverData &&
       pData->PrivateDriverDataSize >= sizeof(struct aurora_agxw_context_private)) {
      const struct aurora_agxw_context_private *priv =
         (const struct aurora_agxw_context_private *)pData->pPrivateDriverData;
      is_render_queue =
         ((priv->flags & AURORA_AGXW_CONTEXT_FLAG_VA_INTERLOCK) == 0u);
   }

   HRESULT hr;
   if (is_render_queue && wddm20_cb != NULL) {
      D3DWDDM2_0DDICB_CREATECONTEXTVIRTUAL cc20;
      memset(&cc20, 0, sizeof(cc20));
      cc20.NodeOrdinal = pData->NodeOrdinal;
      cc20.EngineAffinity = pData->EngineAffinity;
      cc20.Flags = pData->Flags;
      cc20.ContextTypeFlags = D3DWDDM2_0DDI_CONTEXTTYPE_3D |
                              D3DWDDM2_0DDI_CONTEXTTYPE_COMPUTE |
                              D3DWDDM2_0DDI_CONTEXTTYPE_COPY;
      cc20.pPrivateDriverData = pData->pPrivateDriverData;
      cc20.PrivateDriverDataSize = pData->PrivateDriverDataSize;
      hr = wddm20_cb(hRTCoreLayer, &cc20);
      if (SUCCEEDED(hr))
         pData->hContext = cc20.hContext;
      aurora_log("render-context(WDDM2.0): hr=0x%08lx hCtx=%p",
                 (unsigned long)hr, SUCCEEDED(hr) ? (void *)cc20.hContext : NULL);
   } else {
      if (!raw_kt_cb)
         return E_FAIL;
      hr = raw_kt_cb(hRTDevice, pData);
   }

   if (is_render_queue && SUCCEEDED(hr) && slot_idx >= 0) {
      AcquireSRWLockExclusive(&g_bridge_pool_lock);
      if (g_bridge_pool[slot_idx].in_use &&
          g_bridge_pool[slot_idx].bridge.hRTDevice == hRTDevice &&
          g_bridge_pool[slot_idx].render_hctx == NULL) {
         g_bridge_pool[slot_idx].render_hctx = pData->hContext;
         g_bridge_pool[slot_idx].allow_wddm20_render_ctx = false;
      }
      ReleaseSRWLockExclusive(&g_bridge_pool_lock);
   }

   return hr;
}

static struct aurora_bridge_slot *
aurora_bridge_slot_alloc(struct aurora_device *dev)
{
   AcquireSRWLockExclusive(&g_bridge_pool_lock);
   struct aurora_bridge_slot *slot = NULL;
   for (unsigned i = 0; i < AURORA_MAX_BRIDGE_SLOTS; ++i) {
      if (!g_bridge_pool[i].in_use) {
         slot = &g_bridge_pool[i];
         slot->in_use = true;
         LONG gen = InterlockedIncrement(&slot->alive);
         slot->in_flight = 0;
         slot->callbacks_copy = dev->kt_callbacks;
         slot->hRTCoreLayer = dev->hRTCoreLayer;
         slot->raw_kt_create_ctx_virtual_cb =
            dev->kt_callbacks.pfnCreateContextVirtualCb;
         slot->wddm20_create_ctx_virtual_cb =
            (dev->wddm20_um_callbacks &&
             dev->wddm20_um_callbacks->pfnCreateContextVirtualCb)
               ? dev->wddm20_um_callbacks->pfnCreateContextVirtualCb
               : NULL;
         slot->render_hctx = NULL;
         slot->allow_wddm20_render_ctx = false;
         if (slot->raw_kt_create_ctx_virtual_cb != NULL) {
            slot->callbacks_copy.pfnCreateContextVirtualCb =
               aurora_bridge_create_context_virtual_cb;
         }
         slot->bridge.struct_size = sizeof(slot->bridge);
         slot->bridge.abi_version = AURORA_GPU_BRIDGE_ABI_VERSION;
         slot->bridge.callbacks = &slot->callbacks_copy;
         slot->bridge.hRTDevice = dev->hRTDevice.handle;
         slot->bridge.alive = &slot->alive;
         slot->bridge.alive_value = (unsigned long)gen;
         slot->bridge.in_flight = &slot->in_flight;
         slot->bridge.hRTAdapter = dev->adapter->hRTAdapter.handle;
         slot->bridge.query_adapter_info = (const void *)dev->adapter->query_adapter_info;
         break;
      }
   }
   ReleaseSRWLockExclusive(&g_bridge_pool_lock);
   return slot;
}

static void
aurora_bridge_slot_release(struct aurora_bridge_slot *slot)
{
   if (!slot)
      return;
   /* Revoke first, then wait for any in-flight callback to drain. */
   InterlockedIncrement(&slot->alive);
   for (unsigned spin = 0; spin < 5000u; ++spin) {
      if (InterlockedCompareExchange(&slot->in_flight, 0, 0) == 0)
         break;
      Sleep(1);
   }
   AcquireSRWLockExclusive(&g_bridge_pool_lock);
   slot->render_hctx = NULL;
   slot->allow_wddm20_render_ctx = false;
   slot->in_use = false;
   ReleaseSRWLockExclusive(&g_bridge_pool_lock);
}

/* =========================================================================
 * Lazy VM-Only Present Context (mirrors compat/tritonPresent.c)
 * ========================================================================= */
void
aurora_ensure_present_context(struct aurora_device *dev)
{
   if (!dev || dev->hKMContext != NULL ||
       !dev->kt_callbacks.pfnCreateContextVirtualCb)
      return;

   if (dev->locks_init)
      EnterCriticalSection(&dev->km_ctx_lock);

   if (dev->hKMContext == NULL) {
      struct aurora_agxw_context_private priv;
      memset(&priv, 0, sizeof(priv));
      priv.version = AURORA_AGXW_CONTEXT_PRIVATE_VERSION;
      priv.struct_size = sizeof(priv);
      priv.priority = AURORA_AGXW_PRIORITY_MEDIUM;
      priv.flags = AURORA_AGXW_CONTEXT_FLAG_VA_INTERLOCK;
      priv.usc_exec_base =
         (dev->adapter && dev->adapter->identity_valid &&
          dev->adapter->identity.gpu_generation >= 15u)
            ? AURORA_AGXW_42BIT_USC_EXEC_BASE
            : AURORA_AGXW_VM_USER_START;

      D3DDDICB_CREATECONTEXTVIRTUAL cc;
      memset(&cc, 0, sizeof(cc));
      cc.NodeOrdinal = 0u;
      cc.EngineAffinity = 1u;
      cc.pPrivateDriverData = &priv;
      cc.PrivateDriverDataSize = sizeof(priv);

      HRESULT hr = dev->kt_callbacks.pfnCreateContextVirtualCb(
         dev->hRTDevice.handle, &cc);
      aurora_log("present-context: usc_base=0x%llx hr=0x%08lx hCtx=%p",
                 (unsigned long long)priv.usc_exec_base, (unsigned long)hr,
                 SUCCEEDED(hr) ? (void *)cc.hContext : NULL);
      if (SUCCEEDED(hr))
         dev->hKMContext = cc.hContext;
   }

   if (dev->locks_init)
      LeaveCriticalSection(&dev->km_ctx_lock);
}

/* =========================================================================
 * Diagnostic / No-Op DDI Helpers
 * ========================================================================= */
static void APIENTRY
aurora_SetTextFilterSize(D3D10DDI_HDEVICE hDevice, UINT Width, UINT Height)
{
   (void)hDevice; (void)Width; (void)Height;
}

static void APIENTRY
aurora_SetMarker(D3D10DDI_HDEVICE hDevice)
{
   (void)hDevice;
}

static void APIENTRY
aurora_SetMarkerMode(D3D10DDI_HDEVICE hDevice, D3DWDDM1_3DDI_MARKER_TYPE Type,
                     UINT Flags)
{
   (void)hDevice; (void)Type; (void)Flags;
}

static void APIENTRY
aurora_SetHardwareProtection(D3D10DDI_HDEVICE hDevice,
                             D3D10DDI_HRESOURCE hRes, BOOL Protected)
{
   (void)hDevice; (void)hRes; (void)Protected;
}

static void APIENTRY
aurora_SetHardwareProtectionState(D3D10DDI_HDEVICE hDevice, BOOL Protected)
{
   (void)hDevice; (void)Protected;
}

static void APIENTRY
aurora_AcquireResource(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hRes,
                       HANDLE hSync)
{
   (void)hRes;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   /* DWM is a pure consumer mid-frame across N composited surfaces: keep its
    * Wave-5 single-pass optimization by flushing only already-submitted Wave-C
    * deferred D3DKMT commands so we do not split one fullscreen backbuffer
    * render pass into N store+reload passes. Every other process (notably
    * Chromium/Edge GPU processes where ANGLE and dcomp.dll share one D3D11
    * device as both producer and compositor) can draw to surface A and then
    * AcquireResource(B) before ReleaseResource(A); flush active Gallium work
    * first so WAIT(B) can never be placed ahead of A's unsubmitted batch and
    * deadlock render_hctx in VidSch WAIT state. */
   if (dev->is_dwm)
      agx_context_flush_deferred(dev->pctx);
   else
      aurora_flush_locked(dev, NULL);
   HANDLE render_hctx = aurora_device_render_hctx(dev);
   HRESULT hr = E_FAIL;
   if (hSync && render_hctx &&
       dev->interface_version >= D3DWDDM2_1_DDI_INTERFACE_VERSION &&
       dev->kt_callbacks.pfnAcquireResourceCb) {
      D3DDDICB_SYNCTOKEN tok;
      memset(&tok, 0, sizeof(tok));
      tok.hSyncToken = hSync;
      tok.BroadcastContextCount = 1u;
      tok.BroadcastContextArray = &render_hctx;
      hr = dev->kt_callbacks.pfnAcquireResourceCb(dev->hRTDevice.handle, &tok);
   }
   if (FAILED(hr)) {
      aurora_log_err("AcquireResource fallback CPU wait: hSync=%p hCtx=%p hr=0x%08lx",
                     hSync, render_hctx, (unsigned long)hr);
      aurora_flush_and_wait(dev);
   }
   aurora_unlock(dev);
}

static void APIENTRY
aurora_ReleaseResource(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hRes,
                       HANDLE hSync)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   struct aurora_resource *res = (struct aurora_resource *)hRes.pDrvPrivate;
   aurora_lock(dev);
   if (res)
      aurora_flush_pending_clears_for_res_locked(dev, res);
   aurora_flush_locked(dev, NULL);
   HANDLE render_hctx = aurora_device_render_hctx(dev);
   HRESULT hr = E_FAIL;
   if (hSync && render_hctx &&
       dev->interface_version >= D3DWDDM2_1_DDI_INTERFACE_VERSION &&
       dev->kt_callbacks.pfnReleaseResourceCb) {
      D3DDDICB_SYNCTOKEN tok;
      memset(&tok, 0, sizeof(tok));
      tok.hSyncToken = hSync;
      tok.BroadcastContextCount = 1u;
      tok.BroadcastContextArray = &render_hctx;
      hr = dev->kt_callbacks.pfnReleaseResourceCb(dev->hRTDevice.handle, &tok);
   }
   if (FAILED(hr)) {
      aurora_log_err("ReleaseResource fallback CPU wait: hSync=%p hCtx=%p hr=0x%08lx",
                     hSync, render_hctx, (unsigned long)hr);
      aurora_flush_and_wait(dev);
   }
   aurora_unlock(dev);
}

#define AURORA_DEFINE_SHADER_WITH_IFACES(ST, STAGE, BIND)                 \
void APIENTRY aurora_##ST##SetShaderWithIfaces(                           \
   D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader,                    \
   UINT NumClassInstances, const UINT *pInterfaceIds,                     \
   const D3D11DDIARG_POINTERDATA *pPointerData)                           \
{                                                                         \
   (void)pPointerData;                                                    \
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate; \
   if (dev)                                                               \
      aurora_set_stage_ifaces(dev, STAGE, NumClassInstances,              \
                              pInterfaceIds);                             \
   BIND(hDevice, hShader);                                                \
}
AURORA_DEFINE_SHADER_WITH_IFACES(Ps, AURORA_STAGE_PS, aurora_PsSetShader)
AURORA_DEFINE_SHADER_WITH_IFACES(Vs, AURORA_STAGE_VS, aurora_VsSetShader)
AURORA_DEFINE_SHADER_WITH_IFACES(Gs, AURORA_STAGE_GS, aurora_GsSetShader)
AURORA_DEFINE_SHADER_WITH_IFACES(Hs, AURORA_STAGE_HS, aurora_HsSetShader)
AURORA_DEFINE_SHADER_WITH_IFACES(Ds, AURORA_STAGE_DS, aurora_DsSetShader)
AURORA_DEFINE_SHADER_WITH_IFACES(Cs, AURORA_STAGE_CS, aurora_CsSetShader)
#undef AURORA_DEFINE_SHADER_WITH_IFACES

static void APIENTRY
aurora_RelocateD3D11(D3D10DDI_HDEVICE hDevice, D3D11DDI_DEVICEFUNCS *pFuncs)
{ (void)hDevice; (void)pFuncs; }
static void APIENTRY
aurora_RelocateD3D11_1(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_DEVICEFUNCS *pFuncs)
{ (void)hDevice; (void)pFuncs; }
static void APIENTRY
aurora_RelocateWDDM1_3(D3D10DDI_HDEVICE hDevice, D3DWDDM1_3DDI_DEVICEFUNCS *pFuncs)
{ (void)hDevice; (void)pFuncs; }
static void APIENTRY
aurora_RelocateWDDM2_0(D3D10DDI_HDEVICE hDevice, D3DWDDM2_0DDI_DEVICEFUNCS *pFuncs)
{ (void)hDevice; (void)pFuncs; }
static void APIENTRY
aurora_RelocateWDDM2_1(D3D10DDI_HDEVICE hDevice, D3DWDDM2_1DDI_DEVICEFUNCS *pFuncs)
{ (void)hDevice; (void)pFuncs; }

/* aurora_RetrieveSubObject is implemented in aurora_video.c */

/* =========================================================================
 * Device Teardown
 * ========================================================================= */
static void APIENTRY
aurora_DestroyDevice(D3D10DDI_HDEVICE hDevice)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev)
      return;

   aurora_log("DestroyDevice begin dev=%p", (void *)dev);

   aurora_lock(dev);
   if (dev->pctx) {
      aurora_flush_and_wait(dev);
      aurora_release_submit_fences_locked(dev, true);
      if (dev->last_flush_fence && dev->screen)
         dev->screen->fence_reference(dev->screen, &dev->last_flush_fence, NULL);
      /* Release any bound constant buffers / vertex buffers. */
      for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
         for (unsigned i = 0; i < AURORA_MAX_CBS; ++i)
            pipe_resource_reference(&dev->cbs[st][i].buffer, NULL);
      }
      for (unsigned i = 0; i < AURORA_MAX_VBS; ++i)
         pipe_resource_reference(&dev->vbs[i].buffer.resource, NULL);

      for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; ++i)
         pipe_so_target_reference(&dev->so_targets[i], NULL);
      dev->num_so_targets = 0u;

      if (dev->active_velems_cso)
         dev->pctx->delete_vertex_elements_state(dev->pctx, dev->active_velems_cso);
      if (dev->empty_velems_cso)
         dev->pctx->delete_vertex_elements_state(dev->pctx, dev->empty_velems_cso);
      if (dev->default_blend_cso)
         dev->pctx->delete_blend_state(dev->pctx, dev->default_blend_cso);
      if (dev->default_dsa_cso)
         dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, dev->default_dsa_cso);
      for (unsigned i = 0; i < 3; ++i) {
         if (dev->default_dsa_ro_cso[i])
            dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, dev->default_dsa_ro_cso[i]);
      }
      if (dev->no_depth_dsa_cso)
         dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, dev->no_depth_dsa_cso);
      if (dev->default_rast_cso)
         dev->pctx->delete_rasterizer_state(dev->pctx, dev->default_rast_cso);
      if (dev->so_discard_rast_cso)
         dev->pctx->delete_rasterizer_state(dev->pctx, dev->so_discard_rast_cso);
      if (dev->dummy_fs_cso)
         dev->pctx->delete_fs_state(dev->pctx, dev->dummy_fs_cso);
      if (dev->default_sampler_cso)
         dev->pctx->delete_sampler_state(dev->pctx, dev->default_sampler_cso);
      if (dev->clear_vs_cso)
         dev->pctx->delete_vs_state(dev->pctx, dev->clear_vs_cso);
      if (dev->clear_fs_cso)
         dev->pctx->delete_fs_state(dev->pctx, dev->clear_fs_cso);
      if (dev->clear_blend_cso)
         dev->pctx->delete_blend_state(dev->pctx, dev->clear_blend_cso);
      if (dev->clear_dsa_cso)
         dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, dev->clear_dsa_cso);
      if (dev->clear_dsv_vs_cso)
         dev->pctx->delete_vs_state(dev->pctx, dev->clear_dsv_vs_cso);
      if (dev->clear_dsv_dsa_cso)
         dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, dev->clear_dsv_dsa_cso);
      if (dev->clear_rast_cso)
         dev->pctx->delete_rasterizer_state(dev->pctx, dev->clear_rast_cso);
      if (dev->vp_vs_cso)
         dev->pctx->delete_vs_state(dev->pctx, dev->vp_vs_cso);
      if (dev->vp_yuv_to_rgb_fs_cso)
         dev->pctx->delete_fs_state(dev->pctx, dev->vp_yuv_to_rgb_fs_cso);
      if (dev->vp_yuv_to_rgb_hdr_fs_cso)
         dev->pctx->delete_fs_state(dev->pctx, dev->vp_yuv_to_rgb_hdr_fs_cso);
      if (dev->vp_rgb_to_yuv_fs_cso)
         dev->pctx->delete_fs_state(dev->pctx, dev->vp_rgb_to_yuv_fs_cso);
      if (dev->vp_copy_fs_cso)
         dev->pctx->delete_fs_state(dev->pctx, dev->vp_copy_fs_cso);
      if (dev->vp_clear_fs_cso)
         dev->pctx->delete_fs_state(dev->pctx, dev->vp_clear_fs_cso);
      if (dev->vp_blend_cso)
         dev->pctx->delete_blend_state(dev->pctx, dev->vp_blend_cso);
      if (dev->vp_dsa_cso)
         dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, dev->vp_dsa_cso);
      if (dev->vp_rast_cso)
         dev->pctx->delete_rasterizer_state(dev->pctx, dev->vp_rast_cso);
      if (dev->vp_linear_sampler_cso)
         dev->pctx->delete_sampler_state(dev->pctx, dev->vp_linear_sampler_cso);

      dev->pctx->destroy(dev->pctx);
      dev->pctx = NULL;
   }

   /* Tear down the lazy present kernel context before destroying screen/bridge. */
   if (dev->hKMContext && dev->kt_callbacks.pfnDestroyContextCb) {
      D3DDDICB_DESTROYCONTEXT dc;
      memset(&dc, 0, sizeof(dc));
      dc.hContext = dev->hKMContext;
      if (dev->locks_init)
         EnterCriticalSection(&dev->km_ctx_lock);
      dev->kt_callbacks.pfnDestroyContextCb(dev->hRTDevice.handle, &dc);
      dev->hKMContext = NULL;
      if (dev->locks_init)
         LeaveCriticalSection(&dev->km_ctx_lock);
   }

   /* Destroy Gallium Asahi screen BEFORE retiring bridge so D3DKMT frees
    * (BOs, syncobjs, GPU VA leases) succeed cleanly! */
   if (dev->screen) {
      dev->screen->destroy(dev->screen);
      dev->screen = NULL;
   }

   if (dev->bridge_slot) {
      aurora_bridge_slot_release(dev->bridge_slot);
      dev->bridge_slot = NULL;
   }

   aurora_unlock(dev);
   if (dev->locks_init) {
      DeleteCriticalSection(&dev->lock);
      DeleteCriticalSection(&dev->shader_lock);
      DeleteCriticalSection(&dev->km_ctx_lock);
      dev->locks_init = false;
   }
   dev->adapter = NULL;
   glsl_type_singleton_decref();
   aurora_log("DestroyDevice done");
}

/* =========================================================================
 * Device Function Table Population (D3D11_0 -> 11_1 -> WDDM1_3 -> WDDM2_0/2_1)
 * ========================================================================= */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-function-type"

static void
fill_d3d11_funcs(D3D11DDI_DEVICEFUNCS *p, bool has_build2)
{
   gate_ensure_loaded();
   const bool native_lists = has_build2 && g_native_command_lists;

   p->pfnDefaultConstantBufferUpdateSubresourceUP = aurora_ResourceUpdateSubresourceUP;
   p->pfnVsSetConstantBuffers                     = aurora_VsSetConstantBuffers10;
   p->pfnPsSetShaderResources                     = aurora_PsSetShaderResources;
   p->pfnPsSetShader                              = aurora_PsSetShader;
   p->pfnPsSetSamplers                            = aurora_PsSetSamplers;
   p->pfnVsSetShader                              = aurora_VsSetShader;
   p->pfnDrawIndexed                              = aurora_DrawIndexed;
   p->pfnDraw                                     = aurora_Draw;
   p->pfnDynamicIABufferMapNoOverwrite            = aurora_ResourceMap;
   p->pfnDynamicIABufferUnmap                     = aurora_ResourceUnmap;
   p->pfnDynamicConstantBufferMapDiscard          = aurora_ResourceMap;
   p->pfnDynamicIABufferMapDiscard                = aurora_ResourceMap;
   p->pfnDynamicConstantBufferUnmap               = aurora_ResourceUnmap;
   p->pfnPsSetConstantBuffers                     = aurora_PsSetConstantBuffers10;
   p->pfnIaSetInputLayout                         = aurora_IaSetInputLayout;
   p->pfnIaSetVertexBuffers                       = aurora_IaSetVertexBuffers;
   p->pfnIaSetIndexBuffer                         = aurora_IaSetIndexBuffer;

   p->pfnDrawIndexedInstanced                     = aurora_DrawIndexedInstanced;
   p->pfnDrawInstanced                            = aurora_DrawInstanced;
   p->pfnDynamicResourceMapDiscard                = aurora_ResourceMap;
   p->pfnDynamicResourceUnmap                     = aurora_ResourceUnmap;
   p->pfnGsSetConstantBuffers                     = aurora_GsSetConstantBuffers10;
   p->pfnGsSetShader                              = aurora_GsSetShader;
   p->pfnIaSetTopology                            = aurora_IaSetTopology;
   p->pfnStagingResourceMap                       = aurora_ResourceMap;
   p->pfnStagingResourceUnmap                     = aurora_ResourceUnmap;
   p->pfnVsSetShaderResources                     = aurora_VsSetShaderResources;
   p->pfnVsSetSamplers                            = aurora_VsSetSamplers;
   p->pfnGsSetShaderResources                     = aurora_GsSetShaderResources;
   p->pfnGsSetSamplers                            = aurora_GsSetSamplers;
   p->pfnSetRenderTargets                         = aurora_SetRenderTargets;
   p->pfnShaderResourceViewReadAfterWriteHazard   = aurora_SRVReadAfterWriteHazard;
   p->pfnResourceReadAfterWriteHazard             = aurora_ResourceReadAfterWriteHazard;
   p->pfnSetBlendState                            = aurora_SetBlendState;
   p->pfnSetDepthStencilState                     = aurora_SetDepthStencilState;
   p->pfnSetRasterizerState                       = aurora_SetRasterizerState;
   p->pfnQueryEnd                                 = aurora_QueryEnd;
   p->pfnQueryBegin                               = aurora_QueryBegin;
   p->pfnResourceCopyRegion                       = aurora_ResourceCopyRegion;
   p->pfnResourceUpdateSubresourceUP              = aurora_ResourceUpdateSubresourceUP;
   p->pfnSoSetTargets                             = aurora_SoSetTargets;
   p->pfnDrawAuto                                 = aurora_DrawAuto;
   p->pfnSetViewports                             = aurora_SetViewports;
   p->pfnSetScissorRects                          = aurora_SetScissorRects;
   p->pfnClearRenderTargetView                    = aurora_ClearRenderTargetView;
   p->pfnClearDepthStencilView                    = aurora_ClearDepthStencilView;
   p->pfnSetPredication                           = aurora_SetPredication;
   p->pfnQueryGetData                             = aurora_QueryGetData;
   p->pfnFlush                                    = aurora_Flush;
   p->pfnGenMips                                  = aurora_GenerateMips;
   p->pfnResourceCopy                             = aurora_ResourceCopy;
   p->pfnResourceResolveSubresource               = aurora_ResourceResolveSubresource;

   p->pfnResourceMap                              = aurora_ResourceMap;
   p->pfnResourceUnmap                            = aurora_ResourceUnmap;
   p->pfnResourceIsStagingBusy                    = aurora_ResourceIsStagingBusy;
   p->pfnRelocateDeviceFuncs                      = aurora_RelocateD3D11;
   p->pfnCalcPrivateResourceSize                  = aurora_CalcPrivateResourceSize;
   p->pfnCalcPrivateOpenedResourceSize            = aurora_CalcPrivateOpenedResourceSize;
   p->pfnCreateResource                           = aurora_CreateResource;
   p->pfnOpenResource                             = aurora_OpenResource;
   p->pfnDestroyResource                          = aurora_DestroyResource;
   p->pfnCalcPrivateShaderResourceViewSize        = aurora_CalcPrivateSRVSize;
   p->pfnCreateShaderResourceView                 = aurora_CreateSRV;
   p->pfnDestroyShaderResourceView                = aurora_DestroySRV;
   p->pfnCalcPrivateRenderTargetViewSize          = aurora_CalcPrivateRTVSize;
   p->pfnCreateRenderTargetView                   = aurora_CreateRTV;
   p->pfnDestroyRenderTargetView                  = aurora_DestroyRTV;
   p->pfnCalcPrivateDepthStencilViewSize          = aurora_CalcPrivateDSVSize;
   p->pfnCreateDepthStencilView                   = aurora_CreateDSV;
   p->pfnDestroyDepthStencilView                  = aurora_DestroyDSV;
   p->pfnCalcPrivateElementLayoutSize             = aurora_CalcPrivateElementLayoutSize;
   p->pfnCreateElementLayout                      = aurora_CreateElementLayout;
   p->pfnDestroyElementLayout                     = aurora_DestroyElementLayout;
   p->pfnCalcPrivateBlendStateSize                = aurora_CalcPrivateBlendStateSize_10;
   p->pfnCreateBlendState                         = aurora_CreateBlendState_10;
   p->pfnDestroyBlendState                        = aurora_DestroyBlendState;
   p->pfnCalcPrivateDepthStencilStateSize         = aurora_CalcPrivateDepthStencilStateSize;
   p->pfnCreateDepthStencilState                  = aurora_CreateDepthStencilState;
   p->pfnDestroyDepthStencilState                 = aurora_DestroyDepthStencilState;
   p->pfnCalcPrivateRasterizerStateSize           = aurora_CalcPrivateRasterizerStateSize_10;
   p->pfnCreateRasterizerState                    = aurora_CreateRasterizerState_10;
   p->pfnDestroyRasterizerState                   = aurora_DestroyRasterizerState;
   p->pfnCalcPrivateShaderSize                    = (PFND3D10DDI_CALCPRIVATESHADERSIZE)aurora_CalcPrivateShaderSize;
   p->pfnCreateVertexShader                       = (PFND3D10DDI_CREATEVERTEXSHADER)aurora_CreateVertexShader;
   p->pfnCreateGeometryShader                     = (PFND3D10DDI_CREATEGEOMETRYSHADER)aurora_CreateGeometryShader;
   p->pfnCreatePixelShader                        = (PFND3D10DDI_CREATEPIXELSHADER)aurora_CreatePixelShader;
   p->pfnCalcPrivateGeometryShaderWithStreamOutput = (PFND3D11DDI_CALCPRIVATEGEOMETRYSHADERWITHSTREAMOUTPUT)aurora_CalcPrivateGSWithSOSize;
   p->pfnCreateGeometryShaderWithStreamOutput     = (PFND3D11DDI_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT)aurora_CreateGSWithSO;
   p->pfnDestroyShader                            = aurora_DestroyShader;
   p->pfnCalcPrivateSamplerSize                   = aurora_CalcPrivateSamplerSize;
   p->pfnCreateSampler                            = aurora_CreateSampler;
   p->pfnDestroySampler                           = aurora_DestroySampler;
   p->pfnCalcPrivateQuerySize                     = aurora_CalcPrivateQuerySize;
   p->pfnCreateQuery                              = aurora_CreateQuery;
   p->pfnDestroyQuery                             = aurora_DestroyQuery;

   p->pfnCheckFormatSupport                       = aurora_CheckFormatSupport;
   p->pfnCheckMultisampleQualityLevels            = aurora_CheckMultisampleQualityLevels;
   p->pfnCheckCounterInfo                         = aurora_CheckCounterInfo;
   p->pfnCheckCounter                             = aurora_CheckCounter;
   p->pfnDestroyDevice                            = aurora_DestroyDevice;
   p->pfnSetTextFilterSize                        = aurora_SetTextFilterSize;
   p->pfnResourceConvert                          = aurora_ResourceConvert;
   p->pfnResourceConvertRegion                    = aurora_ResourceConvertRegion;

   p->pfnDrawIndexedInstancedIndirect             = aurora_DrawIndexedInstancedIndirect;
   p->pfnDrawInstancedIndirect                    = aurora_DrawInstancedIndirect;
   /* Only expose command-list callbacks on Build-2+ tables matching
    * D3D11DDICAPS_COMMANDLISTS_BUILD_2; pre-Build-2 D3D11.0 callers keep
    * optional slots NULL and never write past pfnCopyStructureCount. */
   p->pfnCommandListExecute                       = native_lists ? aurora_CommandListExecute : NULL;
   p->pfnHsSetShaderResources                     = aurora_HsSetShaderResources;
   p->pfnHsSetShader                              = aurora_HsSetShader;
   p->pfnHsSetSamplers                            = aurora_HsSetSamplers;
   p->pfnHsSetConstantBuffers                     = aurora_HsSetConstantBuffers10;
   p->pfnDsSetShaderResources                     = aurora_DsSetShaderResources;
   p->pfnDsSetShader                              = aurora_DsSetShader;
   p->pfnDsSetSamplers                            = aurora_DsSetSamplers;
   p->pfnDsSetConstantBuffers                     = aurora_DsSetConstantBuffers10;
   p->pfnCreateHullShader                         = (PFND3D11DDI_CREATEHULLSHADER)aurora_CreateHullShader;
   p->pfnCreateDomainShader                       = (PFND3D11DDI_CREATEDOMAINSHADER)aurora_CreateDomainShader;
   p->pfnCheckDeferredContextHandleSizes          = native_lists ? aurora_CheckDeferredContextHandleSizes : NULL;
   p->pfnCalcDeferredContextHandleSize            = native_lists ? aurora_CalcDeferredContextHandleSize : NULL;
   p->pfnCalcPrivateDeferredContextSize           = native_lists ? aurora_CalcPrivateDeferredContextSize : NULL;
   p->pfnCreateDeferredContext                    = native_lists ? aurora_CreateDeferredContext : NULL;
   p->pfnAbandonCommandList                       = native_lists ? aurora_IcAbandonCommandList : NULL;
   p->pfnCalcPrivateCommandListSize               = native_lists ? aurora_CalcPrivateCommandListSize : NULL;
   p->pfnCreateCommandList                        = native_lists ? aurora_CreateCommandList : NULL;
   p->pfnDestroyCommandList                       = native_lists ? aurora_DestroyCommandList : NULL;
   p->pfnCalcPrivateTessellationShaderSize        = (PFND3D11DDI_CALCPRIVATETESSELLATIONSHADERSIZE)aurora_CalcPrivateTessShaderSize;
   p->pfnPsSetShaderWithIfaces                    = aurora_PsSetShaderWithIfaces;
   p->pfnVsSetShaderWithIfaces                    = aurora_VsSetShaderWithIfaces;
   p->pfnGsSetShaderWithIfaces                    = aurora_GsSetShaderWithIfaces;
   p->pfnHsSetShaderWithIfaces                    = aurora_HsSetShaderWithIfaces;
   p->pfnDsSetShaderWithIfaces                    = aurora_DsSetShaderWithIfaces;
   p->pfnCsSetShaderWithIfaces                    = aurora_CsSetShaderWithIfaces;
   p->pfnCreateComputeShader                      = aurora_CreateComputeShader;
   p->pfnCsSetShader                              = aurora_CsSetShader;
   p->pfnCsSetShaderResources                     = aurora_CsSetShaderResources;
   p->pfnCsSetSamplers                            = aurora_CsSetSamplers;
   p->pfnCsSetConstantBuffers                     = aurora_CsSetConstantBuffers10;
   p->pfnCalcPrivateUnorderedAccessViewSize       = aurora_CalcPrivateUAVSize;
   p->pfnCreateUnorderedAccessView                = aurora_CreateUAV;
   p->pfnDestroyUnorderedAccessView               = aurora_DestroyUAV;
   p->pfnClearUnorderedAccessViewUint             = aurora_ClearUAVUint;
   p->pfnClearUnorderedAccessViewFloat            = aurora_ClearUAVFloat;
   p->pfnCsSetUnorderedAccessViews                = aurora_CsSetUAVs;
   p->pfnDispatch                                 = aurora_Dispatch;
   p->pfnDispatchIndirect                         = aurora_DispatchIndirect;
   p->pfnSetResourceMinLOD                        = aurora_SetResourceMinLOD;
   p->pfnCopyStructureCount                       = aurora_CopyStructureCount;
   /* Pre-build-2 tables end before the four recycle slots.
    * Per WDK (d3d10umddi.h), pfnRecycleCommandList is DC-only. */
   if (has_build2) {
      p->pfnRecycleCommandList                    = NULL;
      p->pfnRecycleCreateCommandList              = native_lists ? aurora_RecycleCreateCommandList : NULL;
      p->pfnRecycleCreateDeferredContext          = native_lists ? aurora_RecycleCreateDeferredContext : NULL;
      p->pfnRecycleDestroyCommandList             = native_lists ? aurora_RecycleDestroyCommandList : NULL;
   }
}

static void
fill_d3d11_1_funcs(D3D11_1DDI_DEVICEFUNCS *p)
{
   fill_d3d11_funcs((D3D11DDI_DEVICEFUNCS *)p, true);
   p->pfnDefaultConstantBufferUpdateSubresourceUP = aurora_ResourceUpdateSubresourceUP_11_1;
   p->pfnVsSetConstantBuffers                     = aurora_VsSetConstantBuffers11_1;
   p->pfnPsSetConstantBuffers                     = aurora_PsSetConstantBuffers11_1;
   p->pfnGsSetConstantBuffers                     = aurora_GsSetConstantBuffers11_1;
   p->pfnHsSetConstantBuffers                     = aurora_HsSetConstantBuffers11_1;
   p->pfnDsSetConstantBuffers                     = aurora_DsSetConstantBuffers11_1;
   p->pfnCsSetConstantBuffers                     = aurora_CsSetConstantBuffers11_1;
   p->pfnResourceCopyRegion                       = aurora_ResourceCopyRegion_11_1;
   p->pfnResourceConvertRegion                    = aurora_ResourceConvertRegion_11_1;
   p->pfnResourceUpdateSubresourceUP              = aurora_ResourceUpdateSubresourceUP_11_1;
   p->pfnFlush                                    = aurora_Flush11_1;
   p->pfnCalcPrivateBlendStateSize                = aurora_CalcPrivateBlendStateSize_11_1;
   p->pfnCreateBlendState                         = aurora_CreateBlendState_11_1;
   p->pfnCalcPrivateRasterizerStateSize           = aurora_CalcPrivateRasterizerStateSize_11_1;
   p->pfnCreateRasterizerState                    = aurora_CreateRasterizerState_11_1;
   p->pfnCalcPrivateShaderSize                    = (PFND3D11_1DDI_CALCPRIVATESHADERSIZE)aurora_CalcPrivateShaderSize;
   p->pfnCreateVertexShader                       = (PFND3D11_1DDI_CREATEVERTEXSHADER)aurora_CreateVertexShader;
   p->pfnCreateGeometryShader                     = (PFND3D11_1DDI_CREATEGEOMETRYSHADER)aurora_CreateGeometryShader;
   p->pfnCreatePixelShader                        = (PFND3D11_1DDI_CREATEPIXELSHADER)aurora_CreatePixelShader;
   p->pfnCalcPrivateGeometryShaderWithStreamOutput = (PFND3D11_1DDI_CALCPRIVATEGEOMETRYSHADERWITHSTREAMOUTPUT)aurora_CalcPrivateGSWithSOSize;
   p->pfnCreateGeometryShaderWithStreamOutput     = (PFND3D11_1DDI_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT)aurora_CreateGSWithSO;
   p->pfnCreateHullShader                         = (PFND3D11_1DDI_CREATEHULLSHADER)aurora_CreateHullShader;
   p->pfnCreateDomainShader                       = (PFND3D11_1DDI_CREATEDOMAINSHADER)aurora_CreateDomainShader;
   p->pfnCalcPrivateTessellationShaderSize        = (PFND3D11_1DDI_CALCPRIVATETESSELLATIONSHADERSIZE)aurora_CalcPrivateTessShaderSize;
   p->pfnDiscard                                  = aurora_Discard;
   p->pfnAssignDebugBinary                        = aurora_AssignDebugBinary;
   p->pfnDynamicConstantBufferMapNoOverwrite      = aurora_ResourceMap;
   p->pfnRelocateDeviceFuncs                      = aurora_RelocateD3D11_1;
   p->pfnCheckDirectFlipSupport                   = aurora_CheckDirectFlipSupport;
   p->pfnClearView                                = aurora_ClearView;
}

static void
fill_wddm1_3_funcs(D3DWDDM1_3DDI_DEVICEFUNCS *p)
{
   fill_d3d11_1_funcs((D3D11_1DDI_DEVICEFUNCS *)p);
   p->pfnRelocateDeviceFuncs           = aurora_RelocateWDDM1_3;
   p->pfnCheckMultisampleQualityLevels = aurora_CheckMultisampleQualityLevels_1_3;
   p->pfnUpdateTileMappings            = aurora_UpdateTileMappings;
   p->pfnCopyTileMappings              = aurora_CopyTileMappings;
   p->pfnCopyTiles                     = aurora_CopyTiles;
   p->pfnUpdateTiles                   = aurora_UpdateTiles;
   p->pfnTiledResourceBarrier          = aurora_TiledResourceBarrier;
   p->pfnGetMipPacking                 = aurora_GetMipPacking;
   p->pfnResizeTilePool                = aurora_ResizeTilePool;
   p->pfnSetMarker                     = aurora_SetMarker;
   p->pfnSetMarkerMode                 = aurora_SetMarkerMode;
}

static void
fill_wddm2_0_funcs(D3DWDDM2_0DDI_DEVICEFUNCS *p)
{
   fill_wddm1_3_funcs((D3DWDDM1_3DDI_DEVICEFUNCS *)p);
   p->pfnRelocateDeviceFuncs                = aurora_RelocateWDDM2_0;
   p->pfnCalcPrivateShaderResourceViewSize  = aurora_CalcPrivateSRVSize_WDDM2_0;
   p->pfnCreateShaderResourceView           = aurora_CreateSRV_WDDM2_0;
   p->pfnCalcPrivateRenderTargetViewSize    = aurora_CalcPrivateRTVSize_WDDM2_0;
   p->pfnCreateRenderTargetView             = aurora_CreateRTV_WDDM2_0;
   p->pfnCalcPrivateRasterizerStateSize     = aurora_CalcPrivateRasterizerStateSize_WDDM2_0;
   p->pfnCreateRasterizerState              = aurora_CreateRasterizerState_WDDM2_0;
   p->pfnCalcPrivateQuerySize               = aurora_CalcPrivateQuerySize_WDDM2_0;
   p->pfnCreateQuery                        = aurora_CreateQuery_WDDM2_0;
   p->pfnCalcPrivateUnorderedAccessViewSize = aurora_CalcPrivateUAVSize_WDDM2_0;
   p->pfnCreateUnorderedAccessView          = aurora_CreateUAV_WDDM2_0;
   p->pfnFlush                              = aurora_Flush_WDDM2_0;
   p->pfnSetHardwareProtection              = aurora_SetHardwareProtection;
   p->pfnGetResourceLayout                  = aurora_GetResourceLayout;
   p->pfnRetrieveShaderComment              = aurora_RetrieveShaderComment;
   p->pfnSetHardwareProtectionState         = aurora_SetHardwareProtectionState;
}

static void
fill_wddm2_1_funcs(D3DWDDM2_1DDI_DEVICEFUNCS *p)
{
   fill_wddm2_0_funcs((D3DWDDM2_0DDI_DEVICEFUNCS *)p);
   p->pfnRelocateDeviceFuncs = aurora_RelocateWDDM2_1;
   p->pfnAcquireResource     = (PFND3DWDDM2_1DDI_SYNC_TOKEN)aurora_AcquireResource;
   p->pfnReleaseResource     = (PFND3DWDDM2_1DDI_SYNC_TOKEN)aurora_ReleaseResource;
}

#pragma GCC diagnostic pop

/* =========================================================================
 * Adapter DDI Callbacks & OpenAdapter10 / OpenAdapter10_2 Exports
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_CalcPrivateDeviceSize(D3D10DDI_HADAPTER hAdapter,
                             const D3D10DDIARG_CALCPRIVATEDEVICESIZE *pArgs)
{
   (void)hAdapter; (void)pArgs;
   return sizeof(struct aurora_device);
}

static HRESULT APIENTRY
aurora_CreateDevice(D3D10DDI_HADAPTER hAdapter,
                    D3D10DDIARG_CREATEDEVICE *pArgs)
{
   struct aurora_adapter *adapter = (struct aurora_adapter *)hAdapter.pDrvPrivate;
   if (!gate_admit_current_process(adapter))
      return DXGI_ERROR_UNSUPPORTED;

   if (!adapter || !pArgs || !pArgs->hDrvDevice.pDrvPrivate || !pArgs->pKTCallbacks)
      return E_INVALIDARG;

   struct aurora_device *dev = (struct aurora_device *)pArgs->hDrvDevice.pDrvPrivate;
   memset(dev, 0, sizeof(*dev));

   aurora_log("CreateDevice: iface=0x%08x ver=0x%08x flags=0x%08x",
              pArgs->Interface, pArgs->Version, pArgs->Flags);

   bool has_build2 = (pArgs->Interface != D3D11_0_DDI_INTERFACE_VERSION) ||
                     (((pArgs->Version >> 16) & 0xffffu) >= 2u);

   switch (pArgs->Interface) {
   case D3D11_0_DDI_INTERFACE_VERSION:
      fill_d3d11_funcs(pArgs->p11DeviceFuncs, has_build2);
      break;
   case D3D11_1_DDI_INTERFACE_VERSION:
      fill_d3d11_1_funcs(pArgs->p11_1DeviceFuncs);
      break;
   case D3DWDDM1_3_DDI_INTERFACE_VERSION:
      fill_wddm1_3_funcs(pArgs->pWDDM1_3DeviceFuncs);
      break;
   case D3DWDDM2_0_DDI_INTERFACE_VERSION:
      fill_wddm2_0_funcs(pArgs->pWDDM2_0DeviceFuncs);
      break;
   case D3DWDDM2_1_DDI_INTERFACE_VERSION:
      fill_wddm2_1_funcs(pArgs->pWDDM2_1DeviceFuncs);
      break;
   default:
      aurora_log("CreateDevice: unsupported interface 0x%08x", pArgs->Interface);
      return E_FAIL;
   }

   if (pArgs->ppfnRetrieveSubObject)
      *pArgs->ppfnRetrieveSubObject = aurora_RetrieveSubObject;

   dev->adapter = adapter;
   dev->hRTDevice = pArgs->hRTDevice;
   dev->hRTCoreLayer = pArgs->hRTCoreLayer;
   dev->interface_version = pArgs->Interface;
   dev->has_cl_build2 = has_build2;
   dev->kt_callbacks = *pArgs->pKTCallbacks;
   dev->um_callbacks = pArgs->p11UMCallbacks;
   if (pArgs->Interface == D3DWDDM2_0_DDI_INTERFACE_VERSION ||
       pArgs->Interface == D3DWDDM2_1_DDI_INTERFACE_VERSION) {
      dev->wddm20_um_callbacks = pArgs->pWDDM2_0UMCallbacks;
   }
   dev->sample_mask = 0xffffffffu;
   dev->pipe_prim = MESA_PRIM_TRIANGLES;
   {
      WCHAR img[MAX_PATH];
      DWORD len = GetModuleFileNameW(NULL, img, ARRAY_SIZE(img));
      dev->is_dwm = (len > 0 && len < ARRAY_SIZE(img) &&
                     wstr_basename_ieq(img, len, "dwm.exe"));
   }

   /* Find the matching Apple AGX WDDM adapter LUID via D3DKMT. */
   struct agx_d3dkmt_adapter_desc adapters[8];
   uint32_t adapter_count = 0;
   if (!agx_d3dkmt_enumerate_adapters_ex(adapters, ARRAY_SIZE(adapters),
                                         &adapter_count) ||
       adapter_count == 0) {
      aurora_log("CreateDevice: agx_d3dkmt_enumerate_adapters_ex found 0 adapters");
      return DXGI_ERROR_UNSUPPORTED;
   }

   /* Reserve stable process-lifetime bridge slot and open Gallium Asahi
    * directly on the runtime's own D3DKMT device (zero DXVK, zero Vulkan!). */
   glsl_type_singleton_init_or_ref();
   dev->bridge_slot = aurora_bridge_slot_alloc(dev);
   if (!dev->bridge_slot) {
      glsl_type_singleton_decref();
      aurora_log("CreateDevice: bridge slot pool exhausted");
      return E_OUTOFMEMORY;
   }

   dev->screen = NULL;
   uint32_t try_count = adapter_count < ARRAY_SIZE(adapters)
                           ? adapter_count
                           : (uint32_t)ARRAY_SIZE(adapters);
   uint32_t matched_count = 0;
   for (uint32_t i = 0; i < try_count && !dev->screen; ++i) {
      if (!agx_d3dkmt_adapter_matches_luid_or_identity(
             &adapters[i], adapter->luid_valid, adapter->luid,
             adapter->identity_valid, adapter->identity.chip_id,
             adapter->identity.gpu_generation,
             adapter->identity.gpu_variant,
             adapter->identity.gpu_revision))
         continue;
      matched_count++;
      dev->screen =
         agx_screen_create_d3dkmt(&adapters[i].luid, &dev->bridge_slot->bridge);
   }
   if (!dev->screen) {
      if ((adapter->luid_valid || adapter->identity_valid) &&
          matched_count == 0) {
         aurora_log_err("CreateDevice: no D3DKMT adapter matches runtime "
                        "luid=%08x:%08x(valid=%d) chip=0x%04x gen=%u "
                        "var=0x%02x rev=0x%02x",
                        (unsigned)adapter->luid.HighPart,
                        (unsigned)adapter->luid.LowPart,
                        adapter->luid_valid ? 1 : 0,
                        adapter->identity.chip_id,
                        adapter->identity.gpu_generation,
                        adapter->identity.gpu_variant,
                        adapter->identity.gpu_revision);
      } else {
         aurora_log("CreateDevice: agx_screen_create_d3dkmt failed");
      }
      aurora_bridge_slot_release(dev->bridge_slot);
      dev->bridge_slot = NULL;
      glsl_type_singleton_decref();
      return ((adapter->luid_valid || adapter->identity_valid) &&
              matched_count == 0)
                ? DXGI_ERROR_UNSUPPORTED
                : E_FAIL;
   }

   /* Before the first context: the context prewarms its batch BOs into the
    * cache, and the stale floor decides whether they survive idle periods. */
   aurora_perfstats_init();
   aurora_perfstats_tune_screen(dev->screen);

   dev->pctx = dev->screen->context_create(dev->screen, NULL,
                                           PIPE_CONTEXT_ROBUST_BUFFER_ACCESS);
   if (!dev->pctx) {
      aurora_log("CreateDevice: screen->context_create failed");
      dev->screen->destroy(dev->screen);
      dev->screen = NULL;
      aurora_bridge_slot_release(dev->bridge_slot);
      dev->bridge_slot = NULL;
      glsl_type_singleton_decref();
      return E_FAIL;
   }

   /* Eagerly bind the Gallium render queue during CreateDevice (after screen
    * init's probe queue has already been created and destroyed) so d3d11.dll
    * owns the exact 3D hContext before the first Wait/Signal/Acquire/Release. */
   AcquireSRWLockExclusive(&g_bridge_pool_lock);
   dev->bridge_slot->allow_wddm20_render_ctx = true;
   ReleaseSRWLockExclusive(&g_bridge_pool_lock);
   if (dev->wddm20_um_callbacks &&
       dev->wddm20_um_callbacks->pfnCreateContextVirtualCb) {
      (void)agx_context_ensure_queue(dev->pctx);
   }

   InitializeCriticalSection(&dev->lock);
   InitializeCriticalSection(&dev->shader_lock);
   InitializeCriticalSection(&dev->km_ctx_lock);
   dev->locks_init = true;

   /* Eagerly create and bind D3D11 default CSOs so Gallium Asahi's ctx->blend,
    * ctx->zs, ctx->rast, and ctx->attributes are NEVER NULL at draw time. */
   {
      struct pipe_blend_state bdef;
      memset(&bdef, 0, sizeof(bdef));
      bdef.max_rt = AURORA_MAX_RTVS - 1u;
      bdef.rt[0].colormask = PIPE_MASK_RGBA;
      dev->default_blend_cso = dev->pctx->create_blend_state(dev->pctx, &bdef);
      aurora_bind_blend_locked(dev, dev->default_blend_cso);

      struct pipe_depth_stencil_alpha_state ddef;
      memset(&ddef, 0, sizeof(ddef));
      ddef.depth_enabled = 1;
      ddef.depth_writemask = 1;
      ddef.depth_func = PIPE_FUNC_LESS;
      dev->default_dsa_cso =
         dev->pctx->create_depth_stencil_alpha_state(dev->pctx, &ddef);

      struct pipe_depth_stencil_alpha_state dnone;
      memset(&dnone, 0, sizeof(dnone));
      dev->no_depth_dsa_cso =
         dev->pctx->create_depth_stencil_alpha_state(dev->pctx, &dnone);
      /* Start with depth disabled until a DSV is bound (G17G rejects
       * depth_enabled=1 when fb.zsbuf.texture == NULL). */
      aurora_bind_dsa_locked(dev, dev->no_depth_dsa_cso);

      struct pipe_rasterizer_state rdef;
      memset(&rdef, 0, sizeof(rdef));
      rdef.flatshade_first = 1;
      rdef.clip_halfz = 1;
      rdef.half_pixel_center = 1;
      rdef.depth_clip_near = 1;
      rdef.depth_clip_far = 1;
      rdef.cull_face = PIPE_FACE_BACK;
      rdef.fill_front = PIPE_POLYGON_MODE_FILL;
      rdef.fill_back = PIPE_POLYGON_MODE_FILL;
      /* In D3D11 triangles always multisample and honor SampleMask when the
       * bound RTV has SampleCount > 1; MultisampleEnable only affects lines. */
      rdef.multisample = 1;
      rdef.line_width = 1.0f;
      rdef.point_size = 1.0f;
      dev->default_rast_cso = dev->pctx->create_rasterizer_state(dev->pctx, &rdef);
      aurora_bind_rast_locked(dev, dev->default_rast_cso);

      dev->empty_velems_cso = dev->pctx->create_vertex_elements_state(dev->pctx, 0, NULL);
      aurora_bind_velems_locked(dev, dev->empty_velems_cso);
      dev->pctx->set_sample_mask(dev->pctx, dev->sample_mask);
   }

   /* Wire DXGI 1.0..1.5 callbacks + capture pfnPresentCb / pfnPresentMpoCb. */
   aurora_install_dxgi_funcs(dev, pArgs);

   /* A browser's GPU process can't open the decoder any more once it has given
    * up the rights it started with. */
   aurora_video_preopen_avd();

   aurora_log("CreateDevice: SUCCESS native Gallium Asahi screen=%p pctx=%p (no DXVK/Vulkan)",
              (void *)dev->screen, (void *)dev->pctx);
   return S_OK;
}

static HRESULT APIENTRY
aurora_CloseAdapter(D3D10DDI_HADAPTER hAdapter)
{
   struct aurora_adapter *adapter = (struct aurora_adapter *)hAdapter.pDrvPrivate;
   if (adapter)
      HeapFree(GetProcessHeap(), 0, adapter);
   return S_OK;
}

static HRESULT APIENTRY
aurora_GetSupportedVersions(D3D10DDI_HADAPTER hAdapter, UINT32 *puEntries,
                            UINT64 *pSupportedDDIInterfaceVersions)
{
   (void)hAdapter;
   static const UINT64 kVersions[] = {
      D3DWDDM2_1_DDI_SUPPORTED,
      D3DWDDM2_0_DDI_SUPPORTED,
      D3DWDDM1_3_DDI_SUPPORTED,
      D3D11_1_DDI_SUPPORTED,
      D3D11_0_DDI_SUPPORTED,
   };
   const UINT32 kCount = ARRAY_SIZE(kVersions);
   if (!puEntries)
      return E_INVALIDARG;
   if (!pSupportedDDIInterfaceVersions) {
      *puEntries = kCount;
      return S_OK;
   }
   if (*puEntries < kCount) {
      *puEntries = kCount;
      return E_OUTOFMEMORY;
   }
   for (UINT32 i = 0; i < kCount; ++i)
      pSupportedDDIInterfaceVersions[i] = kVersions[i];
   *puEntries = kCount;
   return S_OK;
}

static HRESULT APIENTRY
aurora_GetCaps(D3D10DDI_HADAPTER hAdapter, const D3D10_2DDIARG_GETCAPS *pArgs)
{
   struct aurora_adapter *adapter =
      (struct aurora_adapter *)hAdapter.pDrvPrivate;
   const bool has_identity = adapter && adapter->identity_valid;
   const uint32_t gpu_gen = has_identity ? adapter->identity.gpu_generation : 0u;

   if (!pArgs || !pArgs->pData || !pArgs->DataSize)
      return S_OK;
   ZeroMemory(pArgs->pData, pArgs->DataSize);

   switch (pArgs->Type) {
   case D3D11DDICAPS_THREADING: {
      if (pArgs->DataSize >= sizeof(D3D11DDI_THREADING_CAPS)) {
         D3D11DDI_THREADING_CAPS *c = (D3D11DDI_THREADING_CAPS *)pArgs->pData;
         gate_ensure_loaded();
         c->Caps = D3D11DDICAPS_FREETHREADED;
         if (g_native_command_lists)
            c->Caps |= D3D11DDICAPS_COMMANDLISTS_BUILD_2;
      }
      break;
   }
   case D3D11DDICAPS_SHADER: {
      if (pArgs->DataSize >= sizeof(D3D11DDI_SHADER_CAPS)) {
         D3D11DDI_SHADER_CAPS *c = (D3D11DDI_SHADER_CAPS *)pArgs->pData;
         c->Caps = D3D11DDICAPS_SHADER_COMPUTE_PLUS_RAW_AND_STRUCTURED_BUFFERS_IN_SHADER_4_X |
                   D3D11DDICAPS_SHADER_DOUBLES |
                   D3D11DDICAPS_SHADER_SPECIFIED_STENCIL_REF |
                   D3D11DDICAPS_SHADER_TYPED_UAV_LOAD_ADDITIONAL_FORMATS |
                   D3D11DDICAPS_SHADER_ROVS;
      }
      break;
   }
   case D3D11_1DDICAPS_D3D11_OPTIONS: {
      if (pArgs->DataSize >= sizeof(D3D11_1DDI_D3D11_OPTIONS_DATA)) {
         D3D11_1DDI_D3D11_OPTIONS_DATA *c =
            (D3D11_1DDI_D3D11_OPTIONS_DATA *)pArgs->pData;
         c->OutputMergerLogicOp = TRUE;
         c->AssignDebugBinarySupport = FALSE;
      }
      break;
   }
   case D3DWDDM1_3DDICAPS_D3D11_OPTIONS1: {
      if (pArgs->DataSize >= sizeof(D3DWDDM1_3DDI_D3D11_OPTIONS_DATA1)) {
         D3DWDDM1_3DDI_D3D11_OPTIONS_DATA1 *c =
            (D3DWDDM1_3DDI_D3D11_OPTIONS_DATA1 *)pArgs->pData;
         /* Tiled resource DDI entry points are currently no-op stubs; report
          * no tiled resource tier so apps do not issue dropped tile maps. */
         c->TiledResourcesSupportFlags = 0u;
      }
      break;
   }
   case D3DWDDM2_0DDICAPS_D3D11_OPTIONS2: {
      if (pArgs->DataSize >= sizeof(D3DWDDM2_0DDI_D3D11_OPTIONS2_DATA)) {
         D3DWDDM2_0DDI_D3D11_OPTIONS2_DATA *c =
            (D3DWDDM2_0DDI_D3D11_OPTIONS2_DATA *)pArgs->pData;
         c->ConservativeRasterizationTier =
            D3DWDDM2_0DDI_CONSERVATIVE_RASTERIZATION_NOT_SUPPORTED;
      }
      break;
   }
   case D3D11_1DDICAPS_ARCHITECTURE_INFO: {
      if (pArgs->DataSize >= sizeof(D3D11_1DDI_ARCHITECTURE_INFO_DATA)) {
         D3D11_1DDI_ARCHITECTURE_INFO_DATA *c =
            (D3D11_1DDI_ARCHITECTURE_INFO_DATA *)pArgs->pData;
         c->TileBasedDeferredRenderer = TRUE;
      }
      break;
   }
   case D3D11_1DDICAPS_SHADER_MIN_PRECISION_SUPPORT: {
      if (pArgs->DataSize >= sizeof(D3D11_DDI_SHADER_MIN_PRECISION_SUPPORT_DATA)) {
         D3D11_DDI_SHADER_MIN_PRECISION_SUPPORT_DATA *c =
            (D3D11_DDI_SHADER_MIN_PRECISION_SUPPORT_DATA *)pArgs->pData;
         /* G18G forces AGX_DBG_NO16 (caps->fp16 = false) in agx_pipe.c. */
         const UINT min_prec = (has_identity && gpu_gen >= 18u)
                                  ? 0u
                                  : D3D11_DDI_SHADER_MIN_PRECISION_16_BIT;
         c->PixelShaderMinPrecision = min_prec;
         c->AllOtherStagesMinPrecision = min_prec;
      }
      break;
   }
   case D3D11DDICAPS_3DPIPELINESUPPORT: {
      if (pArgs->DataSize >= sizeof(D3D11DDI_3DPIPELINESUPPORT_CAPS)) {
         D3D11DDI_3DPIPELINESUPPORT_CAPS *c =
            (D3D11DDI_3DPIPELINESUPPORT_CAPS *)pArgs->pData;
         c->Caps =
            D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11_1DDI_3DPIPELINELEVEL_9_1) |
            D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11_1DDI_3DPIPELINELEVEL_9_2) |
            D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11_1DDI_3DPIPELINELEVEL_9_3) |
            D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11DDI_3DPIPELINELEVEL_10_0) |
            D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11DDI_3DPIPELINELEVEL_10_1) |
            D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11DDI_3DPIPELINELEVEL_11_0) |
            D3D11DDI_ENCODE_3DPIPELINESUPPORT_CAP(D3D11_1DDI_3DPIPELINELEVEL_11_1);
      }
      break;
   }
   case D3DWDDM2_0DDICAPS_D3D11_OPTIONS3: {
      if (pArgs->DataSize >= sizeof(D3DWDDM2_0DDI_D3D11_OPTIONS3_DATA)) {
         D3DWDDM2_0DDI_D3D11_OPTIONS3_DATA *c =
            (D3DWDDM2_0DDI_D3D11_OPTIONS3_DATA *)pArgs->pData;
         c->VPAndRTArrayIndexFromAnyShaderFeedingRasterizer = TRUE;
      }
      break;
   }
   case D3DWDDM2_0DDICAPS_MEMORY_ARCHITECTURE: {
      if (pArgs->DataSize >= sizeof(D3DWDDM2_0DDI_MEMORY_ARCHITECTURE_CAPS)) {
         D3DWDDM2_0DDI_MEMORY_ARCHITECTURE_CAPS *c =
            (D3DWDDM2_0DDI_MEMORY_ARCHITECTURE_CAPS *)pArgs->pData;
         c->UMA = TRUE;
         c->CacheCoherent = FALSE;
      }
      break;
   }
   case D3DWDDM2_0DDICAPS_GPUVA_CAPS: {
      if (pArgs->DataSize >= sizeof(D3DWDDM2_0DDI_GPUVA_CAPS_DATA)) {
         D3DWDDM2_0DDI_GPUVA_CAPS_DATA *c =
            (D3DWDDM2_0DDI_GPUVA_CAPS_DATA *)pArgs->pData;
         c->MaxGPUVirtualAddressBitsPerResource =
            agx_d3dkmt_d3d11_gpuva_bits(has_identity, gpu_gen);
      }
      break;
   }
   default:
      break;
   }
   return S_OK;
}

static struct aurora_adapter *
adapter_create_common(D3D10DDIARG_OPENADAPTER *pOpenData)
{
   struct aurora_adapter *adapter = (struct aurora_adapter *)
      HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(*adapter));
   if (!adapter)
      return NULL;

   adapter->hRTAdapter = pOpenData->hRTAdapter;
   adapter->query_adapter_info =
      pOpenData->pAdapterCallbacks ? pOpenData->pAdapterCallbacks->pfnQueryAdapterInfoCb : NULL;

   if (adapter->query_adapter_info && adapter->hRTAdapter.handle) {
      D3DDDICB_QUERYADAPTERINFO q;
      memset(&q, 0, sizeof(q));
      q.pPrivateDriverData = &adapter->identity;
      q.PrivateDriverDataSize = sizeof(adapter->identity);
      HRESULT hr = adapter->query_adapter_info(adapter->hRTAdapter.handle, &q);
      if (SUCCEEDED(hr) &&
          adapter->identity.magic == AURORA_AGXW_ADAPTER_IDENTITY_MAGIC &&
          adapter->identity.version == AURORA_AGXW_ADAPTER_IDENTITY_VERSION &&
          adapter->identity.struct_size == sizeof(adapter->identity)) {
         adapter->identity_valid = true;
         g_adapter_identity_seen = true;
         struct agx_d3dkmt_adapter_desc descs[8];
         uint32_t desc_count = 0;
         if (agx_d3dkmt_enumerate_adapters_ex(descs, ARRAY_SIZE(descs),
                                              &desc_count)) {
            uint32_t n = desc_count < ARRAY_SIZE(descs)
                            ? desc_count
                            : (uint32_t)ARRAY_SIZE(descs);
            adapter->luid_valid = agx_d3dkmt_resolve_unique_adapter_luid(
               descs, n, adapter->identity.chip_id,
               adapter->identity.gpu_generation,
               adapter->identity.gpu_variant,
               adapter->identity.gpu_revision, &adapter->luid);
         }
         if (adapter->identity.features & AURORA_AGXW_FEAT_GATE_POLICY) {
            g_kmd_sw_umd     = (adapter->identity.features & AURORA_AGXW_FEAT_D3D11_UMD) != 0;
            g_kmd_sw_all     = (adapter->identity.features & AURORA_AGXW_FEAT_D3D11_ALL) != 0;
            g_kmd_sw_present = (adapter->identity.features & AURORA_AGXW_FEAT_D3D11_PRESENT) != 0;
            g_kmd_sw_test    = (adapter->identity.features & AURORA_AGXW_FEAT_D3D11_TEST) != 0;
            g_kmd_gate_valid = true;
         }
      }
   }
   pOpenData->hAdapter.pDrvPrivate = adapter;
   return adapter;
}

__declspec(dllexport) HRESULT APIENTRY OpenAdapter10_2(D3D10DDIARG_OPENADAPTER *pOpenData);
__declspec(dllexport) HRESULT APIENTRY OpenAdapter10(D3D10DDIARG_OPENADAPTER *pOpenData);
__declspec(dllexport) BOOL APIENTRY AuroraD3D11IsLinearShared(void);

__declspec(dllexport) BOOL APIENTRY
AuroraD3D11IsLinearShared(void)
{
   return TRUE;
}

__declspec(dllexport) HRESULT APIENTRY
OpenAdapter10_2(D3D10DDIARG_OPENADAPTER *pOpenData)
{
   if (!pOpenData || !pOpenData->pAdapterFuncs_2)
      return E_INVALIDARG;
   if (!adapter_create_common(pOpenData))
      return E_OUTOFMEMORY;

   D3D10_2DDI_ADAPTERFUNCS *p = pOpenData->pAdapterFuncs_2;
   p->pfnCalcPrivateDeviceSize = aurora_CalcPrivateDeviceSize;
   p->pfnCreateDevice          = aurora_CreateDevice;
   p->pfnCloseAdapter          = aurora_CloseAdapter;
   p->pfnGetSupportedVersions  = aurora_GetSupportedVersions;
   p->pfnGetCaps               = aurora_GetCaps;
   return S_OK;
}

__declspec(dllexport) HRESULT APIENTRY
OpenAdapter10(D3D10DDIARG_OPENADAPTER *pOpenData)
{
   if (!pOpenData || !pOpenData->pAdapterFuncs)
      return E_INVALIDARG;
   if (!adapter_create_common(pOpenData))
      return E_OUTOFMEMORY;

   D3D10DDI_ADAPTERFUNCS *p = pOpenData->pAdapterFuncs;
   p->pfnCalcPrivateDeviceSize = aurora_CalcPrivateDeviceSize;
   p->pfnCreateDevice          = aurora_CreateDevice;
   p->pfnCloseAdapter          = aurora_CloseAdapter;
   return S_OK;
}
