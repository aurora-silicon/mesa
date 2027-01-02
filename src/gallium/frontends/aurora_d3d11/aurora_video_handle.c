/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Who holds \\.\AppleAvd open, and for how long.
 *
 * Windows can only update or restart a driver when nobody has its device open.
 * So a program opens the decoder when it decodes, and closes it afterwards.
 *
 * The GPU process of a browser can't do that. It starts with rights that are
 * only lent to its first thread, creates its D3D11 device, and gives them up
 * (LowerToken) before it handles anything from the web; from then on it can't
 * open the decoder. Such a process keeps one handle from the beginning. It
 * closes that handle when Windows asks to take the device away, unless a video
 * is being decoded with it.
 */
#include "aurora_d3d11.h"
#include "aurora_video_handle.h"
#include "aurora/lib/agx_d3dkmt_core.h"

#include <cfgmgr32.h>
#include <string.h>

/* Held by the one thread that takes a handle to keep. The callback must not
 * take it: CM_Unregister_Notification waits for the callback. */
static SRWLOCK g_keep_lock = SRWLOCK_INIT;
static HCMNOTIFICATION g_notification;

static SRWLOCK g_kept_lock = SRWLOCK_INIT; /* the next seven */
static HANDLE g_kept = INVALID_HANDLE_VALUE;
static unsigned g_kept_users;
static bool g_kept_gone; /* the device has been removed */
static bool g_kept_watched; /* CM removal notification registered for g_kept */
static bool g_caps_cached;
static ULONGLONG g_caps_cached_ms;
static AURORA_AVD_CAPS_OUT g_cached_caps;

#define AURORA_AVD_CAPS_TTL_MS 5000ULL

static bool
read_ready_caps(HANDLE h, AURORA_AVD_CAPS_OUT *caps)
{
   DWORD br = 0;

   memset(caps, 0, sizeof(*caps));
   return DeviceIoControl(h, IOCTL_AVD_GET_CAPS, NULL, 0, caps, sizeof(*caps),
                          &br, NULL) &&
          br >= sizeof(*caps) &&
          agx_d3dkmt_avd_caps_ready(caps->Ready, caps->QfwActive, caps->Quirks);
}

static HANDLE
open_ready(AURORA_AVD_CAPS_OUT *caps)
{
   HANDLE h = CreateFileA(AURORA_AVD_USER_PATH, GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);

   if (h != INVALID_HANDLE_VALUE && !read_ready_caps(h, caps)) {
      CloseHandle(h);
      h = INVALID_HANDLE_VALUE;
   }
   return h;
}

static DWORD CALLBACK
device_event(HCMNOTIFICATION notification, PVOID context,
             CM_NOTIFY_ACTION action, PCM_NOTIFY_EVENT_DATA data, DWORD size)
{
   HANDLE h = INVALID_HANDLE_VALUE;
   bool busy;

   (void)notification; (void)context; (void)data; (void)size;
   if (action != CM_NOTIFY_ACTION_DEVICEQUERYREMOVE &&
       action != CM_NOTIFY_ACTION_DEVICEREMOVEPENDING &&
       action != CM_NOTIFY_ACTION_DEVICEREMOVECOMPLETE)
      return ERROR_SUCCESS;

   AcquireSRWLockExclusive(&g_kept_lock);
   g_caps_cached = false;
   g_kept_watched = false;
   busy = g_kept_users != 0;
   if (!busy) {
      h = g_kept;
      g_kept = INVALID_HANDLE_VALUE;
   } else if (action != CM_NOTIFY_ACTION_DEVICEQUERYREMOVE) {
      g_kept_gone = true; /* the last decoder closes it */
   }
   ReleaseSRWLockExclusive(&g_kept_lock);

   if (h != INVALID_HANDLE_VALUE)
      CloseHandle(h);
   aurora_log("AppleAvd event %d: %s", (int)action, busy ? "in use" : "closed");
   return busy && action == CM_NOTIFY_ACTION_DEVICEQUERYREMOVE
             ? ERROR_CANCELLED : ERROR_SUCCESS;
}

/* Without it the handle stays open and the driver can't be updated while this
 * process runs; decoding works all the same. */
static void
watch_device(HANDLE h)
{
   CM_NOTIFY_FILTER filter = {
      .cbSize = sizeof(filter),
      .FilterType = CM_NOTIFY_FILTER_TYPE_DEVICEHANDLE,
      .u.DeviceHandle.hTarget = h,
   };
   HMODULE self;

   /* Windows calls device_event() for as long as the process lives. */
   if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_PIN,
                           (LPCWSTR)(void *)device_event, &self))
      return;
   CONFIGRET cr = CM_Register_Notification(&filter, NULL, device_event,
                                           &g_notification);
   if (cr != CR_SUCCESS) {
      g_notification = NULL;
      aurora_log_err("AppleAvd: no removal notification (%lu)", cr);
   }
}

/* Lent rights go away again, and with them the way to open the decoder. */
static bool
thread_has_lent_rights(void)
{
   HANDLE token;

   if (!OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &token))
      return GetLastError() != ERROR_NO_TOKEN;
   CloseHandle(token);
   return true;
}

void
aurora_video_preopen_avd(void)
{
   AURORA_AVD_CAPS_OUT caps;
   bool have;

   if (!thread_has_lent_rights())
      return;

   AcquireSRWLockExclusive(&g_keep_lock);
   AcquireSRWLockShared(&g_kept_lock);
   have = g_kept != INVALID_HANDLE_VALUE;
   ReleaseSRWLockShared(&g_kept_lock);
   if (!have) {
      /* The registration belongs to the device that has gone. */
      if (g_notification != NULL)
         CM_Unregister_Notification(g_notification);
      g_notification = NULL;

      HANDLE h = open_ready(&caps);
      if (h != INVALID_HANDLE_VALUE) {
         AcquireSRWLockExclusive(&g_kept_lock);
         g_kept = h;
         g_kept_gone = false;
         g_kept_watched = false;
         g_cached_caps = caps;
         g_caps_cached = true;
         g_caps_cached_ms = GetTickCount64();
         ReleaseSRWLockExclusive(&g_kept_lock);
         watch_device(h);
         AcquireSRWLockExclusive(&g_kept_lock);
         if (g_kept == h && !g_kept_gone)
            g_kept_watched = (g_notification != NULL);
         ReleaseSRWLockExclusive(&g_kept_lock);
      }
   }
   ReleaseSRWLockExclusive(&g_keep_lock);
}

HANDLE
aurora_avd_open(AURORA_AVD_CAPS_OUT *caps, bool *shared)
{
   HANDLE h = open_ready(caps);

   *shared = false;
   if (h != INVALID_HANDLE_VALUE) {
      AcquireSRWLockExclusive(&g_kept_lock);
      if (!g_kept_gone) {
         g_cached_caps = *caps;
         g_caps_cached = true;
         g_caps_cached_ms = GetTickCount64();
      }
      ReleaseSRWLockExclusive(&g_kept_lock);
      return h;
   }

   AcquireSRWLockExclusive(&g_kept_lock);
   if (g_kept != INVALID_HANDLE_VALUE && !g_kept_gone) {
      h = g_kept;
      g_kept_users++;
      *shared = true;
   }
   ReleaseSRWLockExclusive(&g_kept_lock);

   if (*shared) {
      if (!read_ready_caps(h, caps)) {
         AcquireSRWLockExclusive(&g_kept_lock);
         g_caps_cached = false;
         ReleaseSRWLockExclusive(&g_kept_lock);
         aurora_avd_close(h, true);
         *shared = false;
         h = INVALID_HANDLE_VALUE;
      } else {
         AcquireSRWLockExclusive(&g_kept_lock);
         if (!g_kept_gone) {
            g_cached_caps = *caps;
            g_caps_cached = true;
            g_caps_cached_ms = GetTickCount64();
         }
         ReleaseSRWLockExclusive(&g_kept_lock);
      }
   } else {
      AcquireSRWLockExclusive(&g_kept_lock);
      g_caps_cached = false;
      ReleaseSRWLockExclusive(&g_kept_lock);
   }
   return h;
}

bool
aurora_avd_probe_caps(AURORA_AVD_CAPS_OUT *caps)
{
   if (!caps)
      return false;

   AcquireSRWLockShared(&g_kept_lock);
   if (g_caps_cached && !g_kept_gone) {
      bool valid = (g_kept != INVALID_HANDLE_VALUE && g_kept_watched) ||
                   ((GetTickCount64() - g_caps_cached_ms) < AURORA_AVD_CAPS_TTL_MS);
      if (valid) {
         *caps = g_cached_caps;
         ReleaseSRWLockShared(&g_kept_lock);
         return true;
      }
   }
   ReleaseSRWLockShared(&g_kept_lock);

   bool shared = false;
   HANDLE h = aurora_avd_open(caps, &shared);
   if (h == INVALID_HANDLE_VALUE)
      return false;
   aurora_avd_close(h, shared);
   return true;
}

void
aurora_avd_close(HANDLE handle, bool shared)
{
   if (handle == INVALID_HANDLE_VALUE)
      return;
   if (shared) {
      handle = INVALID_HANDLE_VALUE;
      AcquireSRWLockExclusive(&g_kept_lock);
      if (--g_kept_users == 0 && g_kept_gone) {
         handle = g_kept;
         g_kept = INVALID_HANDLE_VALUE;
         g_kept_watched = false;
      }
      ReleaseSRWLockExclusive(&g_kept_lock);
   }
   if (handle != INVALID_HANDLE_VALUE)
      CloseHandle(handle);
}
