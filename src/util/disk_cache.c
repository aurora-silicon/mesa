/*
 * Copyright © 2014 Intel Corporation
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

#ifdef ENABLE_SHADER_CACHE

#include "util/detect_os.h"

#if DETECT_OS_WINDOWS

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "util/compress.h"
#include "util/crc32.h"
#include "util/hash_table.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_queue.h"
#include "disk_cache.h"

#define WIN_DB_MAGIC              0x32445341u /* "ASD2" */
#define WIN_DB_VERSION            2u
#define WIN_DB_NUM_SHARDS         8u
#define WIN_DB_FLAG_COMPRESSED    (1u << 0)
#define WIN_CACHE_DEFAULT_SIZE    (UINT64_C(1) << 30) /* 1 GiB */
#define WIN_CACHE_MIN_SIZE        (UINT64_C(256) * 1024u)
#define WIN_CACHE_MAX_ENTRY_BYTES (16u * 1024u * 1024u)

struct win_db_file_header {
   uint32_t magic;
   uint32_t version;
   uint64_t uuid;
};

struct win_db_idx_entry {
   cache_key key;
   uint64_t db_offset;
   uint64_t atime_ns;
   uint32_t db_record_size;
   uint32_t entry_crc;
};

struct win_db_data_header {
   uint32_t magic;
   uint32_t flags;
   uint32_t driver_blob_size;
   uint32_t uncompressed_size;
   uint32_t stored_size;
   uint32_t payload_crc32;
   cache_key key;
};

struct win_db_mem_entry {
   cache_key key;
   uint64_t db_offset;
   uint64_t idx_offset;
   uint64_t atime_ns;
   uint32_t db_record_size;
   bool evicted;
};

struct win_db_shard {
   SRWLOCK lock;
   HANDLE h_idx;
   HANDLE h_db;
   uint64_t uuid;
   uint64_t loaded_idx_offset;
   uint64_t cached_db_size;
   uint64_t last_sync_tick_ms;
   void *mem_ctx;
   struct hash_table *index_ht;
};

struct disk_cache {
   WCHAR root_dir[MAX_PATH];
   bool has_disk;
   uint64_t max_size;
   SRWLOCK queue_lock;
   struct util_queue cache_queue;
   bool queue_init;
   SRWLOCK in_flight_lock;
   struct hash_table *in_flight_table;
   struct win_db_shard shards[WIN_DB_NUM_SHARDS];
   uint8_t *driver_keys_blob;
   size_t driver_keys_blob_size;
   disk_cache_put_cb blob_put_cb;
   disk_cache_get_cb blob_get_cb;
};

struct win_put_job {
   struct disk_cache *cache;
   cache_key key;
   void *data;
   size_t size;
   bool free_data;
   bool cancelled;
};

static uint32_t
win_cache_key_hash(const void *key)
{
   uint32_t h;
   memcpy(&h, key, sizeof(h));
   return h;
}

static bool
win_cache_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(cache_key)) == 0;
}

static bool
win_cache_key_is_zero(const cache_key key)
{
   for (size_t i = 0; i < sizeof(cache_key); ++i) {
      if (key[i] != 0)
         return false;
   }
   return true;
}

static uint32_t
win_idx_entry_crc(const struct win_db_idx_entry *e)
{
   return util_hash_crc32(e, offsetof(struct win_db_idx_entry, entry_crc));
}

static uint64_t
win_db_generate_uuid(void)
{
   static volatile LONG64 seq = 0;
   uint64_t n = (uint64_t)InterlockedIncrement64(&seq);
   uint64_t t = (uint64_t)os_time_get_nano();
   uint64_t pid = (uint64_t)GetCurrentProcessId();
   uint64_t u = t ^ (pid << 32) ^ (n * UINT64_C(0x9e3779b97f4a7c15));
   return u ? u : 1u;
}

static bool
win_cache_disabled(void)
{
   const char *v = getenv("MESA_SHADER_CACHE_DISABLE");
   if (v && (strcmp(v, "1") == 0 || strcmp(v, "true") == 0 || strcmp(v, "TRUE") == 0))
      return true;
   v = getenv("MESA_GLSL_CACHE_DISABLE");
   if (v && (strcmp(v, "1") == 0 || strcmp(v, "true") == 0 || strcmp(v, "TRUE") == 0))
      return true;
   return false;
}

static uint64_t
win_parse_max_size(uint64_t default_size)
{
   const char *s = getenv("MESA_SHADER_CACHE_MAX_SIZE");
   if (!s || !s[0])
      s = getenv("MESA_GLSL_CACHE_MAX_SIZE");
#ifdef MESA_SHADER_CACHE_MAX_SIZE
   if (!s || !s[0])
      s = MESA_SHADER_CACHE_MAX_SIZE;
#endif
   uint64_t max_size = 0;
   if (s && s[0]) {
      char *end = NULL;
      unsigned long long val = strtoull(s, &end, 10);
      if (end != s && val > 0) {
         uint64_t mult;
         switch (*end) {
         case 'K':
         case 'k':
            mult = UINT64_C(1024);
            break;
         case 'M':
         case 'm':
            mult = UINT64_C(1024) * 1024u;
            break;
         case '\0':
         case 'G':
         case 'g':
         default:
            mult = UINT64_C(1024) * 1024u * 1024u;
            break;
         }
         if (val > UINT64_MAX / mult)
            max_size = UINT64_MAX;
         else
            max_size = (uint64_t)val * mult;
      }
   }
   if (max_size == 0)
      max_size = default_size ? default_size : WIN_CACHE_DEFAULT_SIZE;
   if (max_size < WIN_CACHE_MIN_SIZE)
      max_size = WIN_CACHE_MIN_SIZE;
   return max_size;
}

static PSECURITY_DESCRIPTOR
win_create_shared_dir_sd(void)
{
   typedef BOOL (WINAPI *pfn_convert_sddl_t)(LPCWSTR, DWORD, PSECURITY_DESCRIPTOR *, PULONG);
   HMODULE adv = GetModuleHandleW(L"advapi32.dll");
   if (!adv)
      adv = LoadLibraryW(L"advapi32.dll");
   if (!adv)
      return NULL;
   pfn_convert_sddl_t conv =
      (pfn_convert_sddl_t)(void *)GetProcAddress(adv, "ConvertStringSecurityDescriptorToSecurityDescriptorW");
   if (!conv)
      return NULL;
   /* Grant SYSTEM, Administrators, Authenticated Users, ALL APPLICATION
    * PACKAGES (AC / UWP / WinUI 3), and ALL RESTRICTED APPLICATION PACKAGES
    * (LPAC / Chromium / Edge GPU sandbox) inherited full access so sandboxed
    * processes share the ProgramData shader cache with DWM. */
   PSECURITY_DESCRIPTOR sd = NULL;
   if (!conv(L"D:(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;AU)(A;OICI;FA;;;AC)(A;OICI;FA;;;S-1-15-2-2)",
             1 /* SDDL_REVISION_1 */, &sd, NULL))
      return NULL;
   return sd;
}

static void
win_apply_shared_dir_dacl(const WCHAR *dir, PSECURITY_DESCRIPTOR sd)
{
   if (!dir || !sd)
      return;
   typedef BOOL (WINAPI *pfn_get_sd_dacl_t)(PSECURITY_DESCRIPTOR, LPBOOL, PACL *, LPBOOL);
   typedef BOOL (WINAPI *pfn_str_to_sid_t)(LPCWSTR, PSID *);
   typedef DWORD (WINAPI *pfn_get_named_sec_t)(LPCWSTR, DWORD, SECURITY_INFORMATION, PSID *, PSID *, PACL *, PACL *, PSECURITY_DESCRIPTOR *);
   typedef DWORD (WINAPI *pfn_set_named_sec_t)(LPWSTR, DWORD, SECURITY_INFORMATION, PSID, PSID, PACL, PACL);
   typedef BOOL (WINAPI *pfn_get_acl_info_t)(PACL, LPVOID, DWORD, ACL_INFORMATION_CLASS);
   typedef BOOL (WINAPI *pfn_get_ace_t)(PACL, DWORD, LPVOID *);
   typedef BOOL (WINAPI *pfn_equal_sid_t)(PSID, PSID);

   HMODULE adv = GetModuleHandleW(L"advapi32.dll");
   if (!adv)
      adv = LoadLibraryW(L"advapi32.dll");
   if (!adv)
      return;

   pfn_get_sd_dacl_t get_sd_dacl =
      (pfn_get_sd_dacl_t)(void *)GetProcAddress(adv, "GetSecurityDescriptorDacl");
   pfn_set_named_sec_t set_named =
      (pfn_set_named_sec_t)(void *)GetProcAddress(adv, "SetNamedSecurityInfoW");
   if (!get_sd_dacl || !set_named)
      return;

   /* Avoid re-walking the cache tree on every launch when the leaf directory's
    * DACL already carries an inheritable LPAC (S-1-15-2-2) allow ACE. */
   pfn_get_named_sec_t get_named =
      (pfn_get_named_sec_t)(void *)GetProcAddress(adv, "GetNamedSecurityInfoW");
   pfn_str_to_sid_t str_to_sid =
      (pfn_str_to_sid_t)(void *)GetProcAddress(adv, "ConvertStringSidToSidW");
   pfn_get_acl_info_t get_acl_info =
      (pfn_get_acl_info_t)(void *)GetProcAddress(adv, "GetAclInformation");
   pfn_get_ace_t get_ace =
      (pfn_get_ace_t)(void *)GetProcAddress(adv, "GetAce");
   pfn_equal_sid_t equal_sid =
      (pfn_equal_sid_t)(void *)GetProcAddress(adv, "EqualSid");

   if (get_named && str_to_sid && get_acl_info && get_ace && equal_sid) {
      PSID lpac_sid = NULL;
      if (str_to_sid(L"S-1-15-2-2", &lpac_sid) && lpac_sid) {
         PACL cur_dacl = NULL;
         PSECURITY_DESCRIPTOR cur_sd = NULL;
         bool has_lpac = false;
         if (get_named(dir, 1 /* SE_FILE_OBJECT */, DACL_SECURITY_INFORMATION,
                       NULL, NULL, &cur_dacl, NULL, &cur_sd) == ERROR_SUCCESS &&
             cur_dacl) {
            ACL_SIZE_INFORMATION info;
            if (get_acl_info(cur_dacl, &info, sizeof(info), AclSizeInformation)) {
               for (DWORD i = 0; i < info.AceCount; ++i) {
                  LPVOID ace = NULL;
                  if (!get_ace(cur_dacl, i, &ace) || !ace)
                     continue;
                  ACE_HEADER *hdr = (ACE_HEADER *)ace;
                  if (hdr->AceType == ACCESS_ALLOWED_ACE_TYPE &&
                      (hdr->AceFlags & (OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE)) ==
                         (OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE)) {
                     ACCESS_ALLOWED_ACE *allow = (ACCESS_ALLOWED_ACE *)ace;
                     if (equal_sid((PSID)&allow->SidStart, lpac_sid)) {
                        has_lpac = true;
                        break;
                     }
                  }
               }
            }
         }
         if (cur_sd)
            LocalFree(cur_sd);
         LocalFree(lpac_sid);
         if (has_lpac)
            return;
      }
   }

   BOOL dacl_present = FALSE;
   BOOL dacl_defaulted = FALSE;
   PACL new_dacl = NULL;
   if (!get_sd_dacl(sd, &dacl_present, &new_dacl, &dacl_defaulted) ||
       !dacl_present || !new_dacl)
      return;

   WCHAR mut_dir[MAX_PATH];
   size_t len = wcslen(dir);
   if (len == 0 || len >= MAX_PATH)
      return;
   memcpy(mut_dir, dir, (len + 1) * sizeof(WCHAR));
   /* SetNamedSecurityInfoW propagates inheritable (OICI) ACEs to existing
    * child 00..ff bucket directories and cache files on upgraded installs. */
   (void)set_named(mut_dir, 1 /* SE_FILE_OBJECT */, DACL_SECURITY_INFORMATION,
                   NULL, NULL, new_dacl, NULL);
}

static bool
win_mkdir_recursive_sa(const WCHAR *dir, LPSECURITY_ATTRIBUTES sa)
{
   WCHAR tmp[MAX_PATH];
   size_t len = wcslen(dir);
   if (len == 0 || len >= MAX_PATH)
      return false;
   memcpy(tmp, dir, (len + 1) * sizeof(WCHAR));
   for (size_t i = 0; i < len; ++i) {
      if (tmp[i] == L'/')
         tmp[i] = L'\\';
   }
   for (size_t i = 3; i < len; ++i) {
      if (tmp[i] == L'\\') {
         tmp[i] = L'\0';
         CreateDirectoryW(tmp, sa);
         tmp[i] = L'\\';
      }
   }
   if (CreateDirectoryW(tmp, sa))
      return true;
   DWORD err = GetLastError();
   if (err == ERROR_ALREADY_EXISTS) {
      DWORD attr = GetFileAttributesW(tmp);
      if ((attr != INVALID_FILE_ATTRIBUTES) && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
         /* Only update the leaf cache directory DACL (never parent system dirs
          * like C:\ProgramData). */
         if (sa && sa->lpSecurityDescriptor)
            win_apply_shared_dir_dacl(tmp, sa->lpSecurityDescriptor);
         return true;
      }
   }
   return false;
}

static bool
win_dir_writable_ex(const WCHAR *dir, bool shared_appcontainer,
                    HANDLE *out_shard0_idx)
{
   if (out_shard0_idx)
      *out_shard0_idx = INVALID_HANDLE_VALUE;
   PSECURITY_DESCRIPTOR sd = shared_appcontainer ? win_create_shared_dir_sd() : NULL;
   SECURITY_ATTRIBUTES sa;
   LPSECURITY_ATTRIBUTES psa = NULL;
   if (sd) {
      sa.nLength = sizeof(sa);
      sa.lpSecurityDescriptor = sd;
      sa.bInheritHandle = FALSE;
      psa = &sa;
   }
   bool created = win_mkdir_recursive_sa(dir, psa);
   if (sd)
      LocalFree(sd);
   if (!created)
      return false;

   /* Open the persistent shard-0 index directly instead of creating and
    * deleting a transient .probe_* file on every process init, eliminating
    * NTFS/Defender churn while still validating real write access under
    * AppContainer/LPAC sandboxes. */
   WCHAR idx0[MAX_PATH];
   int n = _snwprintf(idx0, MAX_PATH, L"%ls\\aurora_cache_0.idx", dir);
   if (n <= 0 || n >= MAX_PATH)
      return false;
   HANDLE h = CreateFileW(idx0, GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h == INVALID_HANDLE_VALUE)
      return false;
   if (out_shard0_idx)
      *out_shard0_idx = h;
   else
      CloseHandle(h);
   return true;
}

static bool
win_dir_writable(const WCHAR *dir, HANDLE *out_shard0_idx)
{
   return win_dir_writable_ex(dir, false, out_shard0_idx);
}

static bool
win_pick_cache_dir(WCHAR out[MAX_PATH], const char *custom_name,
                   HANDLE *out_shard0_idx)
{
   const WCHAR *leaf = L"AuroraShaderCache";
   WCHAR custom_w[96];
   if (custom_name && custom_name[0]) {
      int cn = MultiByteToWideChar(CP_UTF8, 0, custom_name, -1, custom_w, 96);
      if (cn > 1)
         leaf = custom_w;
   }

   WCHAR env_dir[MAX_PATH];
   DWORD n = GetEnvironmentVariableW(L"MESA_SHADER_CACHE_DIR", env_dir, MAX_PATH);
   if (n > 0 && n < MAX_PATH - 40) {
      if (win_dir_writable(env_dir, out_shard0_idx)) {
         wcscpy(out, env_dir);
         return true;
      }
   }

   /* Prefer %LOCALAPPDATA% for normal user apps; fall back to
    * C:\ProgramData\AuroraSilicon\<leaf> for system/DWM and AppContainer apps
    * (with ALL APPLICATION PACKAGES ACL so UWP/WinUI 3 share the cache), and
    * finally to GetTempPathW() which Windows automatically redirects to
    * Packages\<PFN>\AC\Temp inside AppContainers. */
   n = GetEnvironmentVariableW(L"LOCALAPPDATA", env_dir, MAX_PATH);
   if (n > 0 && n < MAX_PATH - 64) {
      WCHAR cand[MAX_PATH];
      int wn = _snwprintf(cand, MAX_PATH, L"%ls\\%ls", env_dir, leaf);
      if (wn > 0 && wn < MAX_PATH - 80 && win_dir_writable(cand, out_shard0_idx)) {
         wcscpy(out, cand);
         return true;
      }
   }

   WCHAR progdata[MAX_PATH];
   n = GetEnvironmentVariableW(L"ProgramData", progdata, MAX_PATH);
   if (n > 0 && n < MAX_PATH - 80) {
      WCHAR cand[MAX_PATH];
      int wn = _snwprintf(cand, MAX_PATH, L"%ls\\AuroraSilicon\\%ls", progdata, leaf);
      if (wn > 0 && wn < MAX_PATH - 80 &&
          win_dir_writable_ex(cand, true, out_shard0_idx)) {
         wcscpy(out, cand);
         return true;
      }
   }

   if (win_dir_writable_ex(L"C:\\ProgramData\\AuroraSilicon\\ShaderCache",
                           true, out_shard0_idx)) {
      wcscpy(out, L"C:\\ProgramData\\AuroraSilicon\\ShaderCache");
      return true;
   }

   WCHAR temp_dir[MAX_PATH];
   n = GetTempPathW(MAX_PATH, temp_dir);
   if (n > 0 && n < MAX_PATH - 80) {
      while (n > 0 && (temp_dir[n - 1] == L'\\' || temp_dir[n - 1] == L'/'))
         temp_dir[--n] = L'\0';
      WCHAR cand[MAX_PATH];
      int wn = _snwprintf(cand, MAX_PATH, L"%ls\\%ls", temp_dir, leaf);
      if (wn > 0 && wn < MAX_PATH - 80 && win_dir_writable(cand, out_shard0_idx)) {
         wcscpy(out, cand);
         return true;
      }
   }
   return false;
}

static bool
win_file_seek(HANDLE h, uint64_t offset)
{
   LARGE_INTEGER li;
   li.QuadPart = (LONGLONG)offset;
   return SetFilePointerEx(h, li, NULL, FILE_BEGIN) != 0;
}

static bool
win_file_size(HANDLE h, uint64_t *out_size)
{
   LARGE_INTEGER li;
   if (!GetFileSizeEx(h, &li) || li.QuadPart < 0)
      return false;
   *out_size = (uint64_t)li.QuadPart;
   return true;
}

static bool
win_file_truncate(HANDLE h, uint64_t size)
{
   return win_file_seek(h, size) && SetEndOfFile(h) != 0;
}

static bool
win_file_lock(HANDLE h, bool exclusive)
{
   OVERLAPPED ov;
   memset(&ov, 0, sizeof(ov));
   return LockFileEx(h, exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0u,
                     0u, MAXDWORD, MAXDWORD, &ov) != 0;
}

static void
win_file_unlock(HANDLE h)
{
   OVERLAPPED ov;
   memset(&ov, 0, sizeof(ov));
   (void)UnlockFileEx(h, 0u, MAXDWORD, MAXDWORD, &ov);
}

static bool
win_write_all(HANDLE h, const void *buf, size_t size)
{
   const uint8_t *p = (const uint8_t *)buf;
   while (size > 0) {
      DWORD chunk = (size > 0x40000000u) ? 0x40000000u : (DWORD)size;
      DWORD written = 0;
      if (!WriteFile(h, p, chunk, &written, NULL) || written == 0)
         return false;
      p += written;
      size -= written;
   }
   return true;
}

static bool
win_read_all(HANDLE h, void *buf, size_t size)
{
   uint8_t *p = (uint8_t *)buf;
   while (size > 0) {
      DWORD chunk = (size > 0x40000000u) ? 0x40000000u : (DWORD)size;
      DWORD got = 0;
      if (!ReadFile(h, p, chunk, &got, NULL) || got == 0)
         return false;
      p += got;
      size -= got;
   }
   return true;
}

static void
win_db_shard_clear_index_locked(struct win_db_shard *shard)
{
   if (shard->index_ht)
      _mesa_hash_table_clear(shard->index_ht, NULL);
   if (shard->mem_ctx) {
      ralloc_free(shard->mem_ctx);
      shard->mem_ctx = NULL;
   }
   shard->loaded_idx_offset = sizeof(struct win_db_file_header);
   shard->cached_db_size = 0;
   shard->last_sync_tick_ms = 0;
}

static bool
win_db_shard_ensure_handles_locked(struct disk_cache *cache, unsigned shard_idx)
{
   struct win_db_shard *shard = &cache->shards[shard_idx];
   if (shard->h_idx == INVALID_HANDLE_VALUE) {
      WCHAR path[MAX_PATH];
      int n = _snwprintf(path, MAX_PATH, L"%ls\\aurora_cache_%u.idx",
                         cache->root_dir, shard_idx);
      if (n <= 0 || n >= MAX_PATH)
         return false;
      shard->h_idx = CreateFileW(path, GENERIC_READ | GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                 NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
      if (shard->h_idx == INVALID_HANDLE_VALUE)
         return false;
   }
   if (shard->h_db == INVALID_HANDLE_VALUE) {
      WCHAR path[MAX_PATH];
      int n = _snwprintf(path, MAX_PATH, L"%ls\\aurora_cache_%u.db",
                         cache->root_dir, shard_idx);
      if (n <= 0 || n >= MAX_PATH)
         return false;
      shard->h_db = CreateFileW(path, GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
      if (shard->h_db == INVALID_HANDLE_VALUE)
         return false;
   }
   if (!shard->index_ht) {
      shard->index_ht = _mesa_hash_table_create(NULL, win_cache_key_hash,
                                                win_cache_key_equal);
      if (!shard->index_ht)
         return false;
   }
   return true;
}

static bool
win_db_write_header(HANDLE h, uint64_t uuid, bool truncate)
{
   struct win_db_file_header hdr = {
      .magic = WIN_DB_MAGIC,
      .version = WIN_DB_VERSION,
      .uuid = uuid,
   };
   if (!win_file_seek(h, 0) || !win_write_all(h, &hdr, sizeof(hdr)))
      return false;
   if (truncate && !win_file_truncate(h, sizeof(hdr)))
      return false;
   return true;
}

static bool
win_db_read_header(HANDLE h, struct win_db_file_header *hdr)
{
   if (!win_file_seek(h, 0) || !win_read_all(h, hdr, sizeof(*hdr)))
      return false;
   return hdr->magic == WIN_DB_MAGIC &&
          hdr->version == WIN_DB_VERSION &&
          hdr->uuid != 0u;
}

static bool
win_db_shard_reset_locked(struct win_db_shard *shard)
{
   uint64_t new_uuid = win_db_generate_uuid();
   win_db_shard_clear_index_locked(shard);
   shard->uuid = 0;
   if (!win_db_write_header(shard->h_db, new_uuid, true) ||
       !win_db_write_header(shard->h_idx, new_uuid, true))
      return false;
   shard->uuid = new_uuid;
   shard->loaded_idx_offset = sizeof(struct win_db_file_header);
   return true;
}

static bool
win_db_shard_load_entries_locked(struct win_db_shard *shard,
                                 uint64_t idx_size, uint64_t db_size,
                                 bool full_reload)
{
   if (full_reload)
      win_db_shard_clear_index_locked(shard);

   if (!shard->mem_ctx) {
      shard->mem_ctx = ralloc_context(NULL);
      if (!shard->mem_ctx)
         return false;
   }

   if (idx_size < shard->loaded_idx_offset)
      return false;

   uint64_t remaining = idx_size - shard->loaded_idx_offset;
   uint64_t count = remaining / sizeof(struct win_db_idx_entry);
   if (count == 0)
      return true;

   if (!win_file_seek(shard->h_idx, shard->loaded_idx_offset))
      return false;

   struct win_db_idx_entry batch[256];
   uint64_t cur_off = shard->loaded_idx_offset;
   while (count > 0) {
      uint64_t n = count > 256u ? 256u : count;
      if (!win_read_all(shard->h_idx, batch, (size_t)(n * sizeof(batch[0]))))
         return false;
      for (uint64_t i = 0; i < n; ++i) {
         const struct win_db_idx_entry *e = &batch[i];
         if (e->entry_crc != win_idx_entry_crc(e))
            return false;
         if (e->db_record_size == 0 ||
             e->db_offset < sizeof(struct win_db_file_header) ||
             e->db_offset > db_size ||
             e->db_record_size > db_size - e->db_offset)
            return false;

         if (!win_cache_key_is_zero(e->key)) {
            struct win_db_mem_entry *me =
               ralloc(shard->mem_ctx, struct win_db_mem_entry);
            if (!me)
               return false;
            memcpy(me->key, e->key, sizeof(cache_key));
            me->db_offset = e->db_offset;
            me->idx_offset = cur_off;
            me->atime_ns = e->atime_ns;
            me->db_record_size = e->db_record_size;
            me->evicted = false;
            _mesa_hash_table_insert(shard->index_ht, me->key, me);
         }
         cur_off += sizeof(struct win_db_idx_entry);
      }
      count -= n;
   }
   shard->loaded_idx_offset = cur_off;
   return true;
}

static bool
win_db_shard_sync_locked(struct win_db_shard *shard, bool exclusive,
                         uint64_t *out_db_size, uint64_t *out_idx_size)
{
   uint64_t db_size = 0, idx_size = 0;
   if (!win_file_size(shard->h_db, &db_size) ||
       !win_file_size(shard->h_idx, &idx_size))
      return false;

   struct win_db_file_header db_hdr, idx_hdr;
   bool headers_ok =
      db_size >= sizeof(db_hdr) &&
      idx_size >= sizeof(idx_hdr) &&
      win_db_read_header(shard->h_db, &db_hdr) &&
      win_db_read_header(shard->h_idx, &idx_hdr) &&
      db_hdr.uuid == idx_hdr.uuid;

   if (!headers_ok) {
      if (!exclusive)
         return false;
      if (!win_db_shard_reset_locked(shard))
         return false;
      if (out_db_size)
         *out_db_size = sizeof(struct win_db_file_header);
      if (out_idx_size)
         *out_idx_size = sizeof(struct win_db_file_header);
      return true;
   }

   bool full_reload = (shard->uuid != idx_hdr.uuid) ||
                      (idx_size < shard->loaded_idx_offset);
   if (full_reload)
      shard->uuid = idx_hdr.uuid;

   /* Trim any trailing partial index record left by a crashed writer. */
   uint64_t tail_rem = (idx_size - sizeof(idx_hdr)) % sizeof(struct win_db_idx_entry);
   if (tail_rem != 0) {
      idx_size -= tail_rem;
      if (exclusive)
         (void)win_file_truncate(shard->h_idx, idx_size);
   }

   if (!win_db_shard_load_entries_locked(shard, idx_size, db_size, full_reload)) {
      if (!exclusive)
         return false;
      if (!win_db_shard_reset_locked(shard))
         return false;
      db_size = sizeof(struct win_db_file_header);
      idx_size = sizeof(struct win_db_file_header);
   }

   shard->cached_db_size = db_size;
   shard->last_sync_tick_ms = GetTickCount64();
   if (out_db_size)
      *out_db_size = db_size;
   if (out_idx_size)
      *out_idx_size = idx_size;
   return true;
}

static int
win_db_cmp_lru(const void *a, const void *b)
{
   const struct win_db_mem_entry *ea = *(const struct win_db_mem_entry *const *)a;
   const struct win_db_mem_entry *eb = *(const struct win_db_mem_entry *const *)b;
   if (ea->atime_ns < eb->atime_ns)
      return -1;
   if (ea->atime_ns > eb->atime_ns)
      return 1;
   return 0;
}

static int
win_db_cmp_offset(const void *a, const void *b)
{
   const struct win_db_mem_entry *ea = *(const struct win_db_mem_entry *const *)a;
   const struct win_db_mem_entry *eb = *(const struct win_db_mem_entry *const *)b;
   if (ea->db_offset < eb->db_offset)
      return -1;
   if (ea->db_offset > eb->db_offset)
      return 1;
   return 0;
}

static bool
win_db_shard_compact_locked(struct win_db_shard *shard,
                            uint64_t shard_max_size,
                            uint64_t need_bytes,
                            uint64_t *out_db_size)
{
   uint64_t db_size = 0, idx_size = 0;
   if (!win_file_size(shard->h_db, &db_size) ||
       !win_file_size(shard->h_idx, &idx_size)) {
      if (!win_db_shard_reset_locked(shard))
         return false;
      *out_db_size = sizeof(struct win_db_file_header);
      return true;
   }

   /* Reload the full index so tombstones written by other processes are
    * excluded, while preserving in-process LRU atime updates from recent
    * disk_cache_get() hits. */
   struct hash_table *old_ht = shard->index_ht;
   void *old_ctx = shard->mem_ctx;
   struct hash_table *new_ht =
      _mesa_hash_table_create(NULL, win_cache_key_hash, win_cache_key_equal);
   if (!new_ht)
      return false;
   shard->index_ht = new_ht;
   shard->mem_ctx = NULL;
   shard->loaded_idx_offset = sizeof(struct win_db_file_header);

   if (!win_db_shard_load_entries_locked(shard, idx_size, db_size, false)) {
      if (old_ht)
         _mesa_hash_table_destroy(old_ht, NULL);
      if (old_ctx)
         ralloc_free(old_ctx);
      if (!win_db_shard_reset_locked(shard))
         return false;
      *out_db_size = sizeof(struct win_db_file_header);
      return true;
   }

   if (old_ht) {
      hash_table_foreach(shard->index_ht, he) {
         struct win_db_mem_entry *me = (struct win_db_mem_entry *)he->data;
         struct hash_entry *ohe = _mesa_hash_table_search(old_ht, me->key);
         if (ohe) {
            const struct win_db_mem_entry *ome =
               (const struct win_db_mem_entry *)ohe->data;
            if (ome->atime_ns > me->atime_ns)
               me->atime_ns = ome->atime_ns;
         }
      }
      _mesa_hash_table_destroy(old_ht, NULL);
   }
   if (old_ctx)
      ralloc_free(old_ctx);

   uint32_t num_entries = _mesa_hash_table_num_entries(shard->index_ht);
   if (num_entries == 0) {
      if (!win_db_shard_reset_locked(shard))
         return false;
      *out_db_size = sizeof(struct win_db_file_header);
      return true;
   }

   struct win_db_mem_entry **entries =
      (struct win_db_mem_entry **)malloc(num_entries * sizeof(*entries));
   if (!entries)
      return false;

   uint32_t i = 0;
   uint64_t live_bytes = 0;
   uint32_t max_rec = 0;
   hash_table_foreach(shard->index_ht, he) {
      struct win_db_mem_entry *me = (struct win_db_mem_entry *)he->data;
      me->evicted = false;
      entries[i++] = me;
      live_bytes += me->db_record_size;
      if (me->db_record_size > max_rec)
         max_rec = me->db_record_size;
   }
   num_entries = i;

   /* Target freeing at least 1/3 of shard_max_size (or need_bytes) so
    * compaction amortizes to O(1) per entry. */
   uint64_t target_limit = shard_max_size - (shard_max_size / 3u);
   if (shard_max_size > need_bytes + sizeof(struct win_db_file_header)) {
      uint64_t fit_limit = shard_max_size - need_bytes - sizeof(struct win_db_file_header);
      if (fit_limit < target_limit)
         target_limit = fit_limit;
   } else {
      target_limit = 0;
   }

   qsort(entries, num_entries, sizeof(*entries), win_db_cmp_lru);
   uint64_t keep_bytes = live_bytes;
   for (i = 0; i < num_entries && keep_bytes > target_limit; ++i) {
      entries[i]->evicted = true;
      keep_bytes -= entries[i]->db_record_size;
   }

   qsort(entries, num_entries, sizeof(*entries), win_db_cmp_offset);

   uint8_t *copy_buf = max_rec ? (uint8_t *)malloc(max_rec) : NULL;
   if (max_rec && !copy_buf) {
      free(entries);
      return false;
   }

   /* Invalidate headers (uuid = 0) before in-place compaction so any crash
    * mid-compaction auto-repairs cleanly on next access. */
   if (!win_db_write_header(shard->h_db, 0u, false) ||
       !win_db_write_header(shard->h_idx, 0u, false)) {
      free(copy_buf);
      free(entries);
      if (!win_db_shard_reset_locked(shard))
         return false;
      *out_db_size = sizeof(struct win_db_file_header);
      return true;
   }

   uint64_t write_db_off = sizeof(struct win_db_file_header);
   uint64_t write_idx_off = sizeof(struct win_db_file_header);
   bool ok = true;

   for (i = 0; i < num_entries; ++i) {
      struct win_db_mem_entry *me = entries[i];
      if (me->evicted)
         continue;
      if (me->db_offset < write_db_off) {
         ok = false;
         break;
      }
      if (me->db_offset != write_db_off) {
         if (!win_file_seek(shard->h_db, me->db_offset) ||
             !win_read_all(shard->h_db, copy_buf, me->db_record_size) ||
             !win_file_seek(shard->h_db, write_db_off) ||
             !win_write_all(shard->h_db, copy_buf, me->db_record_size)) {
            ok = false;
            break;
         }
      }

      struct win_db_idx_entry ie;
      memcpy(ie.key, me->key, sizeof(cache_key));
      ie.db_offset = write_db_off;
      ie.atime_ns = me->atime_ns;
      ie.db_record_size = me->db_record_size;
      ie.entry_crc = win_idx_entry_crc(&ie);
      if (!win_file_seek(shard->h_idx, write_idx_off) ||
          !win_write_all(shard->h_idx, &ie, sizeof(ie))) {
         ok = false;
         break;
      }

      write_db_off += me->db_record_size;
      write_idx_off += sizeof(ie);
   }

   free(copy_buf);
   free(entries);

   if (ok) {
      ok = win_file_truncate(shard->h_db, write_db_off) &&
           win_file_truncate(shard->h_idx, write_idx_off);
   }

   if (ok) {
      uint64_t new_uuid = win_db_generate_uuid();
      ok = win_db_write_header(shard->h_db, new_uuid, false) &&
           win_db_write_header(shard->h_idx, new_uuid, false);
      if (ok) {
         shard->uuid = new_uuid;
         if (!win_db_shard_load_entries_locked(shard, write_idx_off, write_db_off, true))
            ok = false;
      }
   }

   if (!ok) {
      if (!win_db_shard_reset_locked(shard))
         return false;
      write_db_off = sizeof(struct win_db_file_header);
   }

   *out_db_size = write_db_off;
   return true;
}

static void
win_in_flight_add(struct disk_cache *cache, struct win_put_job *j)
{
   if (cache->blob_put_cb || !j->data || j->size == 0)
      return;
   AcquireSRWLockExclusive(&cache->in_flight_lock);
   if (!cache->in_flight_table) {
      cache->in_flight_table =
         _mesa_hash_table_create(NULL, win_cache_key_hash, win_cache_key_equal);
   }
   if (cache->in_flight_table) {
      struct hash_entry *he = _mesa_hash_table_search(cache->in_flight_table, j->key);
      if (he) {
         struct win_put_job *prev = (struct win_put_job *)he->data;
         p_atomic_set(&prev->cancelled, true);
      }
      _mesa_hash_table_insert(cache->in_flight_table, j->key, j);
   }
   ReleaseSRWLockExclusive(&cache->in_flight_lock);
}

static void
win_in_flight_remove_job(struct disk_cache *cache, struct win_put_job *j)
{
   AcquireSRWLockExclusive(&cache->in_flight_lock);
   if (cache->in_flight_table) {
      struct hash_entry *he = _mesa_hash_table_search(cache->in_flight_table, j->key);
      if (he && he->data == j)
         _mesa_hash_table_remove(cache->in_flight_table, he);
   }
   ReleaseSRWLockExclusive(&cache->in_flight_lock);
}

static void
win_in_flight_remove_key(struct disk_cache *cache, const cache_key key)
{
   AcquireSRWLockExclusive(&cache->in_flight_lock);
   if (cache->in_flight_table) {
      struct hash_entry *he = _mesa_hash_table_search(cache->in_flight_table, key);
      if (he) {
         struct win_put_job *j = (struct win_put_job *)he->data;
         p_atomic_set(&j->cancelled, true);
         _mesa_hash_table_remove(cache->in_flight_table, he);
      }
   }
   ReleaseSRWLockExclusive(&cache->in_flight_lock);
}

static void *
win_in_flight_get(struct disk_cache *cache, const cache_key key, size_t *size)
{
   void *buf = NULL;
   AcquireSRWLockShared(&cache->in_flight_lock);
   if (cache->in_flight_table) {
      struct hash_entry *he = _mesa_hash_table_search(cache->in_flight_table, key);
      if (he) {
         struct win_put_job *j = (struct win_put_job *)he->data;
         buf = malloc(j->size);
         if (buf) {
            memcpy(buf, j->data, j->size);
            if (size)
               *size = j->size;
         }
      }
   }
   ReleaseSRWLockShared(&cache->in_flight_lock);
   return buf;
}

static bool
win_in_flight_has_key(struct disk_cache *cache, const cache_key key)
{
   bool found = false;
   AcquireSRWLockShared(&cache->in_flight_lock);
   if (cache->in_flight_table)
      found = _mesa_hash_table_search(cache->in_flight_table, key) != NULL;
   ReleaseSRWLockShared(&cache->in_flight_lock);
   return found;
}

static void
win_cache_put_exec(void *job, void *gdata, int thread_index)
{
   (void)gdata;
   (void)thread_index;
   struct win_put_job *j = (struct win_put_job *)job;
   struct disk_cache *cache = j->cache;

   if (p_atomic_read(&j->cancelled))
      return;

   if (cache->blob_put_cb) {
      cache->blob_put_cb(j->key, CACHE_KEY_SIZE, j->data, (signed long)j->size);
      return;
   }
   if (!cache->has_disk || j->size == 0 || j->size > WIN_CACHE_MAX_ENTRY_BYTES)
      return;

   /* Compress payload outside the shard lock so writer threads scale cleanly. */
   const void *stored_ptr = j->data;
   size_t stored_size = j->size;
   uint32_t flags = 0u;
   uint8_t *compressed = NULL;

#ifdef HAVE_COMPRESSION
   if (j->size >= 64u) {
      size_t max_buf = util_compress_max_compressed_len(j->size);
      compressed = (uint8_t *)malloc(max_buf);
      if (compressed) {
         size_t csz = util_compress_deflate((const uint8_t *)j->data, j->size,
                                            compressed, max_buf);
         if (csz > 0 && csz < j->size) {
            stored_ptr = compressed;
            stored_size = csz;
            flags |= WIN_DB_FLAG_COMPRESSED;
         } else {
            free(compressed);
            compressed = NULL;
         }
      }
   }
#endif

   struct win_db_data_header dhdr;
   dhdr.magic = WIN_DB_MAGIC;
   dhdr.flags = flags;
   dhdr.driver_blob_size = (uint32_t)cache->driver_keys_blob_size;
   dhdr.uncompressed_size = (uint32_t)j->size;
   dhdr.stored_size = (uint32_t)stored_size;
   dhdr.payload_crc32 = util_hash_crc32(stored_ptr, stored_size);
   memcpy(dhdr.key, j->key, sizeof(cache_key));

   uint64_t record_size = sizeof(dhdr) + cache->driver_keys_blob_size + stored_size;
   uint64_t shard_max = cache->max_size / WIN_DB_NUM_SHARDS;
   if (record_size > UINT32_MAX ||
       sizeof(struct win_db_file_header) + record_size > shard_max) {
      free(compressed);
      return;
   }

   unsigned shard_idx = j->key[0] & (WIN_DB_NUM_SHARDS - 1u);
   struct win_db_shard *shard = &cache->shards[shard_idx];

   AcquireSRWLockExclusive(&shard->lock);
   if (p_atomic_read(&j->cancelled) ||
       !win_db_shard_ensure_handles_locked(cache, shard_idx)) {
      ReleaseSRWLockExclusive(&shard->lock);
      free(compressed);
      return;
   }

   if (!win_file_lock(shard->h_idx, true)) {
      ReleaseSRWLockExclusive(&shard->lock);
      free(compressed);
      return;
   }

   uint64_t db_size = 0, idx_size = 0;
   if (!win_db_shard_sync_locked(shard, true, &db_size, &idx_size))
      goto out_unlock;

   /* If an entry with this key already exists (e.g. Borealis Tier-1 reopt
    * replacing a Tier-0 binary under the same key), tombstone the old slot
    * before appending the updated record (matching POSIX atomic rename). */
   struct hash_entry *existing = _mesa_hash_table_search(shard->index_ht, j->key);
   if (existing) {
      struct win_db_mem_entry *old_me = (struct win_db_mem_entry *)existing->data;
      struct win_db_idx_entry tomb;
      memset(&tomb, 0, sizeof(tomb));
      tomb.db_offset = old_me->db_offset;
      tomb.db_record_size = old_me->db_record_size;
      tomb.entry_crc = win_idx_entry_crc(&tomb);
      if (win_file_seek(shard->h_idx, old_me->idx_offset))
         (void)win_write_all(shard->h_idx, &tomb, sizeof(tomb));
      uint32_t zero_magic = 0u;
      if (win_file_seek(shard->h_db, old_me->db_offset))
         (void)win_write_all(shard->h_db, &zero_magic, sizeof(zero_magic));
      _mesa_hash_table_remove(shard->index_ht, existing);
   }

   if (db_size + record_size > shard_max) {
      if (!win_db_shard_compact_locked(shard, shard_max, record_size, &db_size))
         goto out_unlock;
      if (!win_file_size(shard->h_idx, &idx_size))
         goto out_unlock;
      if (db_size + record_size > shard_max)
         goto out_unlock;
   }

   /* Write data record first, then append fixed-size CRC'd index entry last
    * so a mid-write crash leaves no dangling index reference. */
   if (!win_file_seek(shard->h_db, db_size) ||
       !win_write_all(shard->h_db, &dhdr, sizeof(dhdr)) ||
       (cache->driver_keys_blob_size > 0 &&
        !win_write_all(shard->h_db, cache->driver_keys_blob,
                       cache->driver_keys_blob_size)) ||
       !win_write_all(shard->h_db, stored_ptr, stored_size)) {
      (void)win_file_truncate(shard->h_db, db_size);
      goto out_unlock;
   }

   struct win_db_idx_entry ie;
   memcpy(ie.key, j->key, sizeof(cache_key));
   ie.db_offset = db_size;
   ie.atime_ns = (uint64_t)os_time_get_nano();
   ie.db_record_size = (uint32_t)record_size;
   ie.entry_crc = win_idx_entry_crc(&ie);

   if (!win_file_seek(shard->h_idx, idx_size) ||
       !win_write_all(shard->h_idx, &ie, sizeof(ie))) {
      (void)win_file_truncate(shard->h_idx, idx_size);
      (void)win_file_truncate(shard->h_db, db_size);
      goto out_unlock;
   }

   if (!shard->mem_ctx)
      shard->mem_ctx = ralloc_context(NULL);
   if (shard->mem_ctx) {
      struct win_db_mem_entry *me =
         ralloc(shard->mem_ctx, struct win_db_mem_entry);
      if (me) {
         memcpy(me->key, ie.key, sizeof(cache_key));
         me->db_offset = ie.db_offset;
         me->idx_offset = idx_size;
         me->atime_ns = ie.atime_ns;
         me->db_record_size = ie.db_record_size;
         me->evicted = false;
         _mesa_hash_table_insert(shard->index_ht, me->key, me);
      }
   }
   shard->loaded_idx_offset = idx_size + sizeof(ie);
   shard->cached_db_size = db_size + record_size;
   shard->last_sync_tick_ms = GetTickCount64();

out_unlock:
   win_file_unlock(shard->h_idx);
   ReleaseSRWLockExclusive(&shard->lock);
   free(compressed);
}

static void
win_cache_put_cleanup(void *job, void *gdata, int thread_index)
{
   (void)gdata;
   (void)thread_index;
   struct win_put_job *j = (struct win_put_job *)job;
   win_in_flight_remove_job(j->cache, j);
   if (j->free_data)
      free(j->data);
   free(j);
}

static bool
win_cache_ensure_queue(struct disk_cache *cache)
{
   if (p_atomic_read(&cache->queue_init))
      return true;
   AcquireSRWLockExclusive(&cache->queue_lock);
   if (!p_atomic_read(&cache->queue_init)) {
      /* Do not set UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY on cache_queue:
       * win_cache_put_exec() and shard compaction hold shard->lock exclusively
       * against foreground PSO disk_cache_get() calls, so lower-priority worker
       * threads can cause priority-inversion stalls on map load. */
      bool ok = util_queue_init(&cache->cache_queue, "disk$", 64, 2,
                                UTIL_QUEUE_INIT_RESIZE_IF_FULL,
                                NULL);
      if (ok)
         p_atomic_set(&cache->queue_init, true);
   }
   bool ok = p_atomic_read(&cache->queue_init);
   ReleaseSRWLockExclusive(&cache->queue_lock);
   return ok;
}

static struct disk_cache *
win_disk_cache_create_internal(const char *gpu_name, const char *driver_id,
                               uint64_t driver_flags,
                               const char *cache_dir_name,
                               uint64_t default_size)
{
   if (win_cache_disabled())
      return NULL;

   struct disk_cache *cache = rzalloc(NULL, struct disk_cache);
   if (!cache)
      return NULL;
   InitializeSRWLock(&cache->queue_lock);
   InitializeSRWLock(&cache->in_flight_lock);
   for (unsigned s = 0; s < WIN_DB_NUM_SHARDS; ++s) {
      InitializeSRWLock(&cache->shards[s].lock);
      cache->shards[s].h_idx = INVALID_HANDLE_VALUE;
      cache->shards[s].h_db = INVALID_HANDLE_VALUE;
      cache->shards[s].loaded_idx_offset = sizeof(struct win_db_file_header);
   }

   cache->max_size = win_parse_max_size(default_size);

   const char *gpu = gpu_name ? gpu_name : "";
   const char *drv = driver_id ? driver_id : "";
   size_t gpu_sz = strlen(gpu) + 1;
   size_t drv_sz = strlen(drv) + 1;
   uint8_t ver = WIN_DB_VERSION;
   uint8_t ptr_sz = (uint8_t)sizeof(void *);
   size_t blob_sz = sizeof(ver) + sizeof(ptr_sz) + gpu_sz + drv_sz + sizeof(driver_flags);
   cache->driver_keys_blob = ralloc_size(cache, blob_sz);
   if (!cache->driver_keys_blob) {
      ralloc_free(cache);
      return NULL;
   }
   uint8_t *p = cache->driver_keys_blob;
   *p++ = ver;
   *p++ = ptr_sz;
   memcpy(p, gpu, gpu_sz); p += gpu_sz;
   memcpy(p, drv, drv_sz); p += drv_sz;
   memcpy(p, &driver_flags, sizeof(driver_flags));
   cache->driver_keys_blob_size = blob_sz;

   HANDLE shard0_idx = INVALID_HANDLE_VALUE;
   cache->has_disk = win_pick_cache_dir(cache->root_dir, cache_dir_name, &shard0_idx);
   if (cache->has_disk && shard0_idx != INVALID_HANDLE_VALUE)
      cache->shards[0].h_idx = shard0_idx;
   else if (shard0_idx != INVALID_HANDLE_VALUE)
      CloseHandle(shard0_idx);

   /* Defer cache_queue thread creation until the first disk_cache_put() so
    * read-only tools (e.g. vulkaninfo / furmark --vkinfo) spawn zero extra
    * threads that could race DLL_PROCESS_DETACH on abrupt process exit. */
   return cache;
}

struct disk_cache *
disk_cache_create_custom(const char *gpu_name, const char *driver_id,
                         uint64_t driver_flags, const char *cache_dir_name,
                         uint32_t max_size)
{
   return win_disk_cache_create_internal(gpu_name, driver_id, driver_flags,
                                         cache_dir_name,
                                         max_size ? (uint64_t)max_size : WIN_CACHE_DEFAULT_SIZE);
}

struct disk_cache *
disk_cache_create(const char *gpu_name, const char *driver_id,
                  uint64_t driver_flags)
{
   return win_disk_cache_create_internal(gpu_name, driver_id, driver_flags,
                                         NULL, WIN_CACHE_DEFAULT_SIZE);
}

struct disk_cache *
disk_cache_create_with_default_size(const char *gpu_name, const char *driver_id,
                                    uint64_t driver_flags, uint64_t default_size)
{
   return win_disk_cache_create_internal(gpu_name, driver_id, driver_flags,
                                         NULL,
                                         default_size ? default_size : WIN_CACHE_DEFAULT_SIZE);
}

void
disk_cache_destroy(struct disk_cache *cache)
{
   if (!cache)
      return;
   if (cache->queue_init) {
      util_queue_finish(&cache->cache_queue);
      util_queue_destroy(&cache->cache_queue);
      cache->queue_init = false;
   }
   AcquireSRWLockExclusive(&cache->in_flight_lock);
   if (cache->in_flight_table) {
      _mesa_hash_table_destroy(cache->in_flight_table, NULL);
      cache->in_flight_table = NULL;
   }
   ReleaseSRWLockExclusive(&cache->in_flight_lock);

   for (unsigned s = 0; s < WIN_DB_NUM_SHARDS; ++s) {
      struct win_db_shard *shard = &cache->shards[s];
      AcquireSRWLockExclusive(&shard->lock);
      if (shard->index_ht) {
         _mesa_hash_table_destroy(shard->index_ht, NULL);
         shard->index_ht = NULL;
      }
      if (shard->mem_ctx) {
         ralloc_free(shard->mem_ctx);
         shard->mem_ctx = NULL;
      }
      if (shard->h_db != INVALID_HANDLE_VALUE) {
         CloseHandle(shard->h_db);
         shard->h_db = INVALID_HANDLE_VALUE;
      }
      if (shard->h_idx != INVALID_HANDLE_VALUE) {
         CloseHandle(shard->h_idx);
         shard->h_idx = INVALID_HANDLE_VALUE;
      }
      ReleaseSRWLockExclusive(&shard->lock);
   }
   ralloc_free(cache);
}

void
disk_cache_wait_for_idle(struct disk_cache *cache)
{
   if (cache && cache->queue_init)
      util_queue_finish(&cache->cache_queue);
}

void
disk_cache_remove(struct disk_cache *cache, const cache_key key)
{
   if (!cache)
      return;
   win_in_flight_remove_key(cache, key);
   if (!cache->has_disk)
      return;

   unsigned shard_idx = key[0] & (WIN_DB_NUM_SHARDS - 1u);
   struct win_db_shard *shard = &cache->shards[shard_idx];

   AcquireSRWLockExclusive(&shard->lock);
   if (!win_db_shard_ensure_handles_locked(cache, shard_idx) ||
       !win_file_lock(shard->h_idx, true)) {
      ReleaseSRWLockExclusive(&shard->lock);
      return;
   }

   if (win_db_shard_sync_locked(shard, true, NULL, NULL)) {
      struct hash_entry *he = _mesa_hash_table_search(shard->index_ht, key);
      if (he) {
         struct win_db_mem_entry *me = (struct win_db_mem_entry *)he->data;
         /* Write an all-zero tombstone in .idx and clear the 4-byte magic in
          * .db so other processes with a cached index entry immediately see a
          * miss without forcing a full index reload. */
         struct win_db_idx_entry tomb;
         memset(&tomb, 0, sizeof(tomb));
         tomb.db_offset = me->db_offset;
         tomb.db_record_size = me->db_record_size;
         tomb.entry_crc = win_idx_entry_crc(&tomb);
         if (win_file_seek(shard->h_idx, me->idx_offset))
            (void)win_write_all(shard->h_idx, &tomb, sizeof(tomb));
         uint32_t zero_magic = 0u;
         if (win_file_seek(shard->h_db, me->db_offset))
            (void)win_write_all(shard->h_db, &zero_magic, sizeof(zero_magic));
         _mesa_hash_table_remove(shard->index_ht, he);
      }
   }

   win_file_unlock(shard->h_idx);
   ReleaseSRWLockExclusive(&shard->lock);
}

static void
win_cache_put_common(struct disk_cache *cache, const cache_key key,
                     void *data, size_t size, bool take_ownership)
{
   if (!cache || !data || size == 0 || (!cache->has_disk && !cache->blob_put_cb)) {
      if (take_ownership)
         free(data);
      return;
   }
   if (!win_cache_ensure_queue(cache)) {
      if (take_ownership)
         free(data);
      return;
   }
   struct win_put_job *j = (struct win_put_job *)malloc(
      sizeof(*j) + (take_ownership ? 0 : size));
   if (!j) {
      if (take_ownership)
         free(data);
      return;
   }
   j->cache = cache;
   memcpy(j->key, key, CACHE_KEY_SIZE);
   j->size = size;
   j->cancelled = false;
   if (take_ownership) {
      j->data = data;
      j->free_data = true;
   } else {
      j->data = (void *)(j + 1);
      memcpy(j->data, data, size);
      j->free_data = false;
   }
   win_in_flight_add(cache, j);
   util_queue_add_job(&cache->cache_queue, j, NULL,
                      win_cache_put_exec, win_cache_put_cleanup, size);
}

void
disk_cache_put(struct disk_cache *cache, const cache_key key,
               const void *data, size_t size,
               struct cache_item_metadata *cache_item_metadata)
{
   (void)cache_item_metadata;
   win_cache_put_common(cache, key, (void *)data, size, false);
}

void
disk_cache_put_nocopy(struct disk_cache *cache, const cache_key key,
                      void *data, size_t size,
                      struct cache_item_metadata *cache_item_metadata)
{
   (void)cache_item_metadata;
   win_cache_put_common(cache, key, data, size, true);
}

void *
disk_cache_get(struct disk_cache *cache, const cache_key key, size_t *size)
{
   if (size)
      *size = 0;
   if (!cache)
      return NULL;

   if (cache->blob_get_cb) {
      signed long sz = cache->blob_get_cb(key, CACHE_KEY_SIZE, NULL, 0);
      if (sz <= 0 || (size_t)sz > WIN_CACHE_MAX_ENTRY_BYTES)
         return NULL;
      void *buf = malloc((size_t)sz);
      if (!buf)
         return NULL;
      if (cache->blob_get_cb(key, CACHE_KEY_SIZE, buf, sz) != sz) {
         free(buf);
         return NULL;
      }
      if (size)
         *size = (size_t)sz;
      return buf;
   }

   /* Fast RAM hit for entries still queued on the async disk$ writer queue. */
   void *in_flight = win_in_flight_get(cache, key, size);
   if (in_flight)
      return in_flight;

   if (!cache->has_disk)
      return NULL;

   unsigned shard_idx = key[0] & (WIN_DB_NUM_SHARDS - 1u);
   struct win_db_shard *shard = &cache->shards[shard_idx];
   void *result = NULL;
   uint32_t out_uncomp_size = 0;

   /* Fast shared-lock miss check when this shard's in-RAM index was synced
    * within the last 5 s: intra-process puts update shard->index_ht directly
    * (and queued puts hit in_flight_table above), so parallel PSO compile
    * threads can take misses in ~50 ns with zero exclusive lock contention
    * and zero LockFileEx / GetFileSizeEx / ReadFile syscalls. */
   AcquireSRWLockShared(&shard->lock);
   const uint64_t shared_now_ms = GetTickCount64();
   if (shard->index_ht != NULL && shard->uuid != 0 &&
       shared_now_ms >= shard->last_sync_tick_ms &&
       (shared_now_ms - shard->last_sync_tick_ms) < 5000u) {
      if (!_mesa_hash_table_search(shard->index_ht, key)) {
         ReleaseSRWLockShared(&shard->lock);
         return NULL;
      }
   }
   ReleaseSRWLockShared(&shard->lock);

   AcquireSRWLockExclusive(&shard->lock);
   if (!win_db_shard_ensure_handles_locked(cache, shard_idx) ||
       !win_file_lock(shard->h_idx, false)) {
      ReleaseSRWLockExclusive(&shard->lock);
      return NULL;
   }

   uint64_t db_size = 0, idx_size = 0;
   bool synced_this_call = false;
   const uint64_t excl_now_ms = GetTickCount64();
   if (shard->index_ht != NULL && shard->uuid != 0 &&
       excl_now_ms >= shard->last_sync_tick_ms &&
       (excl_now_ms - shard->last_sync_tick_ms) < 5000u) {
      db_size = shard->cached_db_size;
   } else {
      if (!win_db_shard_sync_locked(shard, false, &db_size, &idx_size))
         goto out_unlock;
      synced_this_call = true;
   }

retry_lookup:;
   struct hash_entry *he = _mesa_hash_table_search(shard->index_ht, key);
   if (!he)
      goto out_unlock;

   struct win_db_mem_entry *me = (struct win_db_mem_entry *)he->data;
   if (me->db_offset + me->db_record_size > db_size ||
       me->db_record_size < sizeof(struct win_db_data_header)) {
      if (!synced_this_call) {
         synced_this_call = true;
         if (win_db_shard_sync_locked(shard, false, &db_size, &idx_size))
            goto retry_lookup;
         goto out_unlock;
      }
      _mesa_hash_table_remove(shard->index_ht, he);
      goto out_unlock;
   }

   struct win_db_data_header dhdr;
   if (!win_file_seek(shard->h_db, me->db_offset) ||
       !win_read_all(shard->h_db, &dhdr, sizeof(dhdr)) ||
       dhdr.magic != WIN_DB_MAGIC ||
       memcmp(dhdr.key, key, sizeof(cache_key)) != 0 ||
       dhdr.driver_blob_size != cache->driver_keys_blob_size ||
       dhdr.uncompressed_size == 0 ||
       dhdr.uncompressed_size > WIN_CACHE_MAX_ENTRY_BYTES ||
       dhdr.stored_size == 0 ||
       dhdr.stored_size > WIN_CACHE_MAX_ENTRY_BYTES ||
       (uint64_t)sizeof(dhdr) + dhdr.driver_blob_size + dhdr.stored_size != me->db_record_size) {
      if (!synced_this_call) {
         synced_this_call = true;
         if (win_db_shard_sync_locked(shard, false, &db_size, &idx_size))
            goto retry_lookup;
         goto out_unlock;
      }
      /* Tombstoned or invalidated entry: drop stale in-memory entry. */
      _mesa_hash_table_remove(shard->index_ht, he);
      goto out_unlock;
   }

   if (dhdr.driver_blob_size > 0) {
      uint8_t stack_blob[256];
      uint8_t *blob_buf = (dhdr.driver_blob_size <= sizeof(stack_blob))
                             ? stack_blob
                             : (uint8_t *)malloc(dhdr.driver_blob_size);
      if (!blob_buf)
         goto out_unlock;
      bool blob_ok = win_read_all(shard->h_db, blob_buf, dhdr.driver_blob_size) &&
                     memcmp(blob_buf, cache->driver_keys_blob, dhdr.driver_blob_size) == 0;
      if (blob_buf != stack_blob)
         free(blob_buf);
      if (!blob_ok)
         goto out_unlock;
   }

   uint8_t *stored_buf = (uint8_t *)malloc(dhdr.stored_size);
   if (!stored_buf)
      goto out_unlock;

   bool read_ok = win_read_all(shard->h_db, stored_buf, dhdr.stored_size) &&
                  util_hash_crc32(stored_buf, dhdr.stored_size) == dhdr.payload_crc32;
   if (!read_ok) {
      free(stored_buf);
      goto out_unlock;
   }

   me->atime_ns = (uint64_t)os_time_get_nano();

   /* Release file and shard locks before inflating on CPU. */
   win_file_unlock(shard->h_idx);
   ReleaseSRWLockExclusive(&shard->lock);

   if (dhdr.flags & WIN_DB_FLAG_COMPRESSED) {
#ifdef HAVE_COMPRESSION
      uint8_t *uncomp = (uint8_t *)malloc(dhdr.uncompressed_size);
      if (uncomp &&
          util_compress_inflate(stored_buf, dhdr.stored_size,
                                uncomp, dhdr.uncompressed_size)) {
         result = uncomp;
         out_uncomp_size = dhdr.uncompressed_size;
      } else {
         free(uncomp);
      }
#endif
      free(stored_buf);
   } else {
      if (dhdr.stored_size == dhdr.uncompressed_size) {
         result = stored_buf;
         out_uncomp_size = dhdr.uncompressed_size;
      } else {
         free(stored_buf);
      }
   }

   if (result && size)
      *size = out_uncomp_size;
   return result;

out_unlock:
   win_file_unlock(shard->h_idx);
   ReleaseSRWLockExclusive(&shard->lock);
   return NULL;
}

void
disk_cache_put_key(struct disk_cache *cache, const cache_key key)
{
   static const uint8_t marker = 1u;
   disk_cache_put(cache, key, &marker, sizeof(marker), NULL);
}

bool
disk_cache_has_key(struct disk_cache *cache, const cache_key key)
{
   if (!cache)
      return false;
   if (cache->blob_get_cb) {
      uint8_t marker = 0;
      return cache->blob_get_cb(key, CACHE_KEY_SIZE, &marker, sizeof(marker)) > 0;
   }
   if (win_in_flight_has_key(cache, key))
      return true;
   if (!cache->has_disk)
      return false;

   unsigned shard_idx = key[0] & (WIN_DB_NUM_SHARDS - 1u);
   struct win_db_shard *shard = &cache->shards[shard_idx];
   bool found = false;

   AcquireSRWLockExclusive(&shard->lock);
   if (win_db_shard_ensure_handles_locked(cache, shard_idx) &&
       win_file_lock(shard->h_idx, false)) {
      uint64_t db_size = 0, idx_size = 0;
      if (win_db_shard_sync_locked(shard, false, &db_size, &idx_size)) {
         struct hash_entry *he = _mesa_hash_table_search(shard->index_ht, key);
         if (he) {
            struct win_db_mem_entry *me = (struct win_db_mem_entry *)he->data;
            uint32_t magic = 0;
            if (me->db_offset + sizeof(magic) <= db_size &&
                win_file_seek(shard->h_db, me->db_offset) &&
                win_read_all(shard->h_db, &magic, sizeof(magic)) &&
                magic == WIN_DB_MAGIC) {
               found = true;
            } else {
               _mesa_hash_table_remove(shard->index_ht, he);
            }
         }
      }
      win_file_unlock(shard->h_idx);
   }
   ReleaseSRWLockExclusive(&shard->lock);
   return found;
}

void
disk_cache_compute_key(struct disk_cache *cache, const void *data, size_t size,
                       cache_key key)
{
   blake3_hasher ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, cache->driver_keys_blob,
                       cache->driver_keys_blob_size);
   _mesa_blake3_update(&ctx, data, size);
   _mesa_blake3_final(&ctx, key);
}

void
disk_cache_set_callbacks(struct disk_cache *cache, disk_cache_put_cb put,
                         disk_cache_get_cb get)
{
   if (!cache)
      return;
   cache->blob_put_cb = put;
   cache->blob_get_cb = get;
   win_cache_ensure_queue(cache);
}

#else /* !DETECT_OS_WINDOWS */

#include <ctype.h>
#include <ftw.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <errno.h>
#include <dirent.h>
#include <inttypes.h>

#include "util/compress.h"
#include "util/crc32.h"
#include "util/hash_table.h"
#include "util/u_debug.h"
#include "util/rand_xor.h"
#include "util/u_atomic.h"
#include "util/mesa-blake3.h"
#include "util/perf/cpu_trace.h"
#include "util/ralloc.h"
#include "util/compiler.h"
#include "util/log.h"

#include "disk_cache.h"
#include "disk_cache_os.h"

/* The cache version should be bumped whenever a change is made to the
 * structure of cache entries or the index. This will give any 3rd party
 * applications reading the cache entries a chance to adjust to the changes.
 *
 * - The cache version is checked internally when reading a cache entry. If we
 *   ever have a mismatch we are in big trouble as this means we had a cache
 *   collision. In case of such an event please check the skys for giant
 *   asteroids and that the entire Mesa team hasn't been eaten by wolves.
 *
 * - There is no strict requirement that cache versions be backwards
 *   compatible but effort should be taken to limit disruption where possible.
 */
#define CACHE_VERSION 1

#define DRV_KEY_CPY(_dst, _src, _src_size) \
do {                                       \
   memcpy(_dst, _src, _src_size);          \
   _dst += _src_size;                      \
} while (0);

static uint32_t
disk_cache_key_hash(const void *key)
{
   uint32_t h;
   memcpy(&h, key, sizeof(h));
   return h;
}

static bool
disk_cache_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(cache_key)) == 0;
}

static void
disk_cache_in_flight_init(struct disk_cache *cache)
{
   simple_mtx_init(&cache->in_flight_lock, mtx_plain);
   cache->in_flight_lock_initialized = true;
}

static void
disk_cache_in_flight_fini(struct disk_cache *cache)
{
   if (!cache->in_flight_lock_initialized)
      return;

   simple_mtx_lock(&cache->in_flight_lock);
   if (cache->in_flight_table) {
      _mesa_hash_table_destroy(cache->in_flight_table, NULL);
      cache->in_flight_table = NULL;
   }
   simple_mtx_unlock(&cache->in_flight_lock);
   simple_mtx_destroy(&cache->in_flight_lock);
   cache->in_flight_lock_initialized = false;
}

static void
disk_cache_in_flight_add(struct disk_cache *cache,
                         struct disk_cache_put_job *dc_job)
{
   if (!cache->in_flight_lock_initialized || cache->blob_put_cb ||
       !dc_job->data || dc_job->size == 0)
      return;

   simple_mtx_lock(&cache->in_flight_lock);
   if (!cache->in_flight_table) {
      cache->in_flight_table =
         _mesa_hash_table_create(NULL, disk_cache_key_hash,
                                 disk_cache_key_equal);
   }
   if (cache->in_flight_table) {
      struct hash_entry *he =
         _mesa_hash_table_search(cache->in_flight_table, dc_job->key);
      if (he) {
         struct disk_cache_put_job *prev = he->data;
         p_atomic_set(&prev->cancelled, true);
      }
      _mesa_hash_table_insert(cache->in_flight_table, dc_job->key, dc_job);
   }
   simple_mtx_unlock(&cache->in_flight_lock);
}

static void
disk_cache_in_flight_remove_job(struct disk_cache *cache,
                                struct disk_cache_put_job *dc_job)
{
   if (!cache->in_flight_lock_initialized)
      return;

   simple_mtx_lock(&cache->in_flight_lock);
   if (cache->in_flight_table) {
      struct hash_entry *he =
         _mesa_hash_table_search(cache->in_flight_table, dc_job->key);
      if (he && he->data == dc_job)
         _mesa_hash_table_remove(cache->in_flight_table, he);
   }
   simple_mtx_unlock(&cache->in_flight_lock);
}

static void
disk_cache_in_flight_remove_key(struct disk_cache *cache, const cache_key key)
{
   if (!cache->in_flight_lock_initialized)
      return;

   simple_mtx_lock(&cache->in_flight_lock);
   if (cache->in_flight_table) {
      struct hash_entry *he =
         _mesa_hash_table_search(cache->in_flight_table, key);
      if (he) {
         struct disk_cache_put_job *dc_job = he->data;
         p_atomic_set(&dc_job->cancelled, true);
         _mesa_hash_table_remove(cache->in_flight_table, he);
      }
   }
   simple_mtx_unlock(&cache->in_flight_lock);
}

static void *
disk_cache_in_flight_get(struct disk_cache *cache, const cache_key key,
                         size_t *size)
{
   if (!cache->in_flight_lock_initialized || cache->blob_get_cb)
      return NULL;

   void *buf = NULL;
   simple_mtx_lock(&cache->in_flight_lock);
   if (cache->in_flight_table) {
      struct hash_entry *he =
         _mesa_hash_table_search(cache->in_flight_table, key);
      if (he) {
         struct disk_cache_put_job *dc_job = he->data;
         buf = malloc(dc_job->size);
         if (buf) {
            memcpy(buf, dc_job->data, dc_job->size);
            if (size)
               *size = dc_job->size;
         }
      }
   }
   simple_mtx_unlock(&cache->in_flight_lock);
   return buf;
}

static bool
disk_cache_init_queue(struct disk_cache *cache)
{
   if (util_queue_is_initialized(&cache->cache_queue))
      return true;

   /* 4 threads were chosen below because just about all modern CPUs currently
    * available that run Mesa have *at least* 4 cores. For these CPUs allowing
    * more threads can result in the queue being processed faster, thus
    * avoiding excessive memory use due to a backlog of cache entrys building
    * up in the queue. Since we set the UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY
    * flag this should have little negative impact on low core systems.
    *
    * The queue will resize automatically when it's full, so adding new jobs
    * doesn't stall.
    */
   return util_queue_init(&cache->cache_queue, "disk$", 32, 4,
                          UTIL_QUEUE_INIT_RESIZE_IF_FULL |
                          UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY |
                          UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY, NULL);
}

static struct disk_cache *
disk_cache_type_create(const char *gpu_name,
                       const char *driver_id,
                       const char *cache_dir_name,
                       uint64_t driver_flags,
                       enum disk_cache_type cache_type,
                       uint64_t max_size)
{
   void *local;
   struct disk_cache *cache = NULL;

   uint8_t cache_version = CACHE_VERSION;
   size_t cv_size = sizeof(cache_version);

   /* A ralloc context for transient data during this invocation. */
   local = ralloc_context(NULL);
   if (local == NULL)
      goto fail;

   cache = rzalloc(NULL, struct disk_cache);
   if (cache == NULL)
      goto fail;

   /* Assume failure. */
   cache->path_init_failed = true;
   cache->type = DISK_CACHE_NONE;

   if (!disk_cache_enabled())
      goto path_fail;

   const char *path =
      disk_cache_generate_cache_dir(local, gpu_name, driver_id, cache_dir_name, cache_type, true);
   if (!path)
      goto path_fail;

   cache->path = ralloc_strdup(cache, path);
   if (cache->path == NULL)
      goto path_fail;

   /* Cache tests that want to have a disabled cache compression are using
    * the "make_check_uncompressed" for the driver_id name.  Hence here we
    * disable disk cache compression when mesa's build tests require it.
    */
   if (strcmp(driver_id, "make_check_uncompressed") == 0)
      cache->compression_disabled = true;

   if (cache_type == DISK_CACHE_SINGLE_FILE) {
      if (!disk_cache_load_cache_index_foz(local, cache))
         goto path_fail;
   } else if (cache_type == DISK_CACHE_DATABASE) {
      if (!disk_cache_db_load_cache_index(local, cache))
         goto path_fail;
   }

   if (!os_get_option("MESA_SHADER_CACHE_DIR") && !os_get_option("MESA_GLSL_CACHE_DIR"))
      disk_cache_touch_cache_user_marker(cache->path);

   cache->type = cache_type;

   cache->stats.enabled = debug_get_bool_option("MESA_SHADER_CACHE_SHOW_STATS",
                                                false);

   if (!disk_cache_mmap_cache_index(local, cache))
      goto path_fail;

   cache->max_size = max_size;

   if (cache->type == DISK_CACHE_DATABASE)
      mesa_cache_db_multipart_set_size_limit(&cache->cache_db, cache->max_size);
   else if (cache->type == DISK_CACHE_MULTI_FILE && !disk_cache_size_is_valid(cache))
      disk_cache_recompute_size(cache);

   if (!disk_cache_init_queue(cache))
      goto fail;

   disk_cache_in_flight_init(cache);

   cache->path_init_failed = false;

 path_fail:

   cache->driver_keys_blob_size = cv_size;

   /* Create driver id keys */
   size_t id_size = strlen(driver_id) + 1;
   size_t gpu_name_size = strlen(gpu_name) + 1;
   cache->driver_keys_blob_size += id_size;
   cache->driver_keys_blob_size += gpu_name_size;

   /* We sometimes store entire structs that contains a pointers in the cache,
    * use pointer size as a key to avoid hard to debug issues.
    */
   uint8_t ptr_size = sizeof(void *);
   size_t ptr_size_size = sizeof(ptr_size);
   cache->driver_keys_blob_size += ptr_size_size;

   size_t driver_flags_size = sizeof(driver_flags);
   cache->driver_keys_blob_size += driver_flags_size;

   cache->driver_keys_blob =
      ralloc_size(cache, cache->driver_keys_blob_size);
   if (!cache->driver_keys_blob)
      goto fail;

   uint8_t *drv_key_blob = cache->driver_keys_blob;
   DRV_KEY_CPY(drv_key_blob, &cache_version, cv_size)
   DRV_KEY_CPY(drv_key_blob, driver_id, id_size)
   DRV_KEY_CPY(drv_key_blob, gpu_name, gpu_name_size)
   DRV_KEY_CPY(drv_key_blob, &ptr_size, ptr_size_size)
   DRV_KEY_CPY(drv_key_blob, &driver_flags, driver_flags_size)

   /* Seed our rand function */
   s_rand_xorshift128plus(cache->seed_xorshift128plus, true);

   ralloc_free(local);

   return cache;

 fail:
   if (cache)
      disk_cache_in_flight_fini(cache);
   ralloc_free(cache);
   ralloc_free(local);

   return NULL;
}

struct disk_cache *
disk_cache_create(const char *gpu_name, const char *driver_id,
                  uint64_t driver_flags)
{
   return disk_cache_create_with_default_size(gpu_name, driver_id, driver_flags,
                                              UINT64_C(1) << 30);
}

struct disk_cache *
disk_cache_create_with_default_size(const char *gpu_name, const char *driver_id,
                                    uint64_t driver_flags, uint64_t default_size)
{
   enum disk_cache_type cache_type;
   struct disk_cache *cache;
   uint64_t max_size = 0;
   const char *max_size_str;

   if (debug_get_bool_option("MESA_DISK_CACHE_SINGLE_FILE", false)) {
      cache_type = DISK_CACHE_SINGLE_FILE;
   } else if (debug_get_bool_option("MESA_DISK_CACHE_DATABASE", false)) {
      cache_type = DISK_CACHE_DATABASE;
      /* Since switching the default cache to <mesa_shader_cache_db>, remove the
       * old cache folder if it hasn't been modified for more than 7 days.
       */
      if (!os_get_option("MESA_SHADER_CACHE_DIR") && !os_get_option("MESA_GLSL_CACHE_DIR") &&
          disk_cache_enabled())
         disk_cache_delete_old_cache();
   } else if (debug_get_bool_option("MESA_DISK_CACHE_MULTI_FILE", true)) {
      cache_type = DISK_CACHE_MULTI_FILE;
   } else {
      return NULL;
   }

   max_size_str = os_get_option("MESA_SHADER_CACHE_MAX_SIZE");

   if (!max_size_str) {
      max_size_str = os_get_option("MESA_GLSL_CACHE_MAX_SIZE");
      if (max_size_str)
         fprintf(stderr,
                 "*** MESA_GLSL_CACHE_MAX_SIZE is deprecated; "
                 "use MESA_SHADER_CACHE_MAX_SIZE instead ***\n");
   }

#ifdef MESA_SHADER_CACHE_MAX_SIZE
   if (!max_size_str) {
      max_size_str = MESA_SHADER_CACHE_MAX_SIZE;
   }
#endif

   if (max_size_str) {
      char *end;
      max_size = strtoul(max_size_str, &end, 10);
      if (end == max_size_str) {
         max_size = 0;
      } else {
         switch (*end) {
         case 'K':
         case 'k':
            max_size *= 1024;
            break;
         case 'M':
         case 'm':
            max_size *= 1024*1024;
            break;
         case '\0':
         case 'G':
         case 'g':
         default:
            max_size *= 1024*1024*1024;
            break;
         }
      }
   }

   if (max_size == 0)
      max_size = default_size;

   /* Create main writable cache. */
   cache = disk_cache_type_create(gpu_name, driver_id, NULL, driver_flags,
                                  cache_type, max_size);
   if (!cache)
      return NULL;

   /* If MESA_DISK_CACHE_SINGLE_FILE is unset and MESA_DISK_CACHE_COMBINE_RW_WITH_RO_FOZ
    * is set, then enable additional Fossilize RO caches together with the RW
    * cache.  At first we will check cache entry presence in the RO caches and
    * if entry isn't found there, then we'll fall back to the RW cache.
    */
   if (cache_type != DISK_CACHE_SINGLE_FILE && !cache->path_init_failed &&
       debug_get_bool_option("MESA_DISK_CACHE_COMBINE_RW_WITH_RO_FOZ", false)) {

      /* Create read-only cache used for sharing prebuilt shaders.
       * If cache entry will be found in this cache, then the main cache
       * will be bypassed.
       */
      cache->foz_ro_cache = disk_cache_type_create(gpu_name, driver_id, NULL,
                                                   driver_flags,
                                                   DISK_CACHE_SINGLE_FILE,
                                                   max_size);
   }

   return cache;
}

struct disk_cache *
disk_cache_create_custom(const char *gpu_name, const char *driver_id,
                         uint64_t driver_flags, const char *cache_dir_name,
                         uint32_t max_size)
{
   return disk_cache_type_create(gpu_name, driver_id, cache_dir_name, 0,
                                 DISK_CACHE_DATABASE, max_size);
}

void
disk_cache_destroy(struct disk_cache *cache)
{
   if (unlikely(cache && cache->stats.enabled)) {
      mesa_logi("disk shader cache:  hits = %u, misses = %u\n",
                cache->stats.hits,
                cache->stats.misses);
   }

   if (cache && util_queue_is_initialized(&cache->cache_queue)) {
      util_queue_finish(&cache->cache_queue);
      util_queue_destroy(&cache->cache_queue);

      if (cache->foz_ro_cache)
         disk_cache_destroy(cache->foz_ro_cache);

      if (cache->type == DISK_CACHE_SINGLE_FILE)
         foz_destroy(&cache->foz_db);

      if (cache->type == DISK_CACHE_DATABASE)
         mesa_cache_db_multipart_close(&cache->cache_db);

      disk_cache_destroy_mmap(cache);
   }

   if (cache)
      disk_cache_in_flight_fini(cache);

   ralloc_free(cache);
}

void
disk_cache_wait_for_idle(struct disk_cache *cache)
{
   util_queue_finish(&cache->cache_queue);
}

void
disk_cache_remove(struct disk_cache *cache, const cache_key key)
{
   disk_cache_in_flight_remove_key(cache, key);

   if (cache->type == DISK_CACHE_DATABASE) {
      mesa_cache_db_multipart_entry_remove(&cache->cache_db, key);
      return;
   }

   char *filename = disk_cache_get_cache_filename(cache, key);
   if (filename == NULL) {
      return;
   }

   disk_cache_evict_item(cache, filename);
}

static struct disk_cache_put_job *
create_put_job(struct disk_cache *cache, const cache_key key,
               void *data, size_t size,
               struct cache_item_metadata *cache_item_metadata,
               bool take_ownership)
{
   struct disk_cache_put_job *dc_job = (struct disk_cache_put_job *)
      malloc(sizeof(struct disk_cache_put_job) + (take_ownership ? 0 : size));

   if (dc_job) {
      dc_job->cache = cache;
      memcpy(dc_job->key, key, sizeof(cache_key));
      if (take_ownership) {
         dc_job->data = data;
      } else {
         dc_job->data = dc_job + 1;
         memcpy(dc_job->data, data, size);
      }
      dc_job->size = size;
      dc_job->cancelled = false;

      /* Copy the cache item metadata */
      if (cache_item_metadata) {
         dc_job->cache_item_metadata.type = cache_item_metadata->type;
         if (cache_item_metadata->type == CACHE_ITEM_TYPE_GLSL) {
            dc_job->cache_item_metadata.num_keys =
               cache_item_metadata->num_keys;
            dc_job->cache_item_metadata.keys = (cache_key *)
               malloc(cache_item_metadata->num_keys * sizeof(cache_key));

            if (!dc_job->cache_item_metadata.keys)
               goto fail;

            memcpy(dc_job->cache_item_metadata.keys,
                   cache_item_metadata->keys,
                   sizeof(cache_key) * cache_item_metadata->num_keys);
         }
      } else {
         dc_job->cache_item_metadata.type = CACHE_ITEM_TYPE_UNKNOWN;
         dc_job->cache_item_metadata.keys = NULL;
      }
   }

   return dc_job;

fail:
   free(dc_job);

   return NULL;
}

static void
destroy_put_job(void *job, void *gdata, int thread_index)
{
   if (job) {
      struct disk_cache_put_job *dc_job = (struct disk_cache_put_job *) job;
      disk_cache_in_flight_remove_job(dc_job->cache, dc_job);
      free(dc_job->cache_item_metadata.keys);
      free(job);
   }
}

static void
destroy_put_job_nocopy(void *job, void *gdata, int thread_index)
{
   if (job) {
      struct disk_cache_put_job *dc_job = (struct disk_cache_put_job *) job;
      void *data = dc_job->data;
      destroy_put_job(job, gdata, thread_index);
      free(data);
   }
}

static void
blob_put_compressed(struct disk_cache *cache, const cache_key key,
         const void *data, size_t size);

static void
cache_put(void *job, void *gdata, int thread_index)
{
   assert(job);

   unsigned i = 0;
   char *filename = NULL;
   struct disk_cache_put_job *dc_job = (struct disk_cache_put_job *) job;

   if (p_atomic_read(&dc_job->cancelled))
      return;

   if (dc_job->cache->blob_put_cb) {
      blob_put_compressed(dc_job->cache, dc_job->key, dc_job->data, dc_job->size);
   } else if (dc_job->cache->type == DISK_CACHE_SINGLE_FILE) {
      disk_cache_write_item_to_disk_foz(dc_job);
   } else if (dc_job->cache->type == DISK_CACHE_DATABASE) {
      disk_cache_db_write_item_to_disk(dc_job);
   } else if (dc_job->cache->type == DISK_CACHE_MULTI_FILE) {
      filename = disk_cache_get_cache_filename(dc_job->cache, dc_job->key);
      if (filename == NULL)
         goto done;

      /* If the cache is too large, evict something else first. */
      while (p_atomic_read_relaxed(&dc_job->cache->size->value) + dc_job->size > dc_job->cache->max_size &&
             i < 8) {
         if (!disk_cache_size_is_valid(dc_job->cache) ||
             !disk_cache_evict_lru_item(dc_job->cache)) {
            disk_cache_recompute_size(dc_job->cache);
         }
         i++;
      }

      disk_cache_write_item_to_disk(dc_job, filename);

done:
      free(filename);
   }
}

struct blob_cache_entry {
   uint32_t uncompressed_size;
   uint8_t compressed_data[];
};

static void
blob_put_compressed(struct disk_cache *cache, const cache_key key,
         const void *data, size_t size)
{
   MESA_TRACE_FUNC();

   size_t max_buf = util_compress_max_compressed_len(size);
   struct blob_cache_entry *entry = malloc(max_buf + sizeof(*entry));
   if (!entry)
      goto out;

   entry->uncompressed_size = size;

   size_t compressed_size =
         util_compress_deflate(data, size, entry->compressed_data, max_buf);
   if (!compressed_size)
      goto out;

   unsigned entry_size = compressed_size + sizeof(*entry);
   // The curly brackets are here to only trace the blob_put_cb call
   {
      MESA_TRACE_SCOPE("blob_put");
      cache->blob_put_cb(key, CACHE_KEY_SIZE, entry, entry_size);
   }

out:
   free(entry);
}

static void *
blob_get_compressed(struct disk_cache *cache, const cache_key key,
                    size_t *size)
{
   MESA_TRACE_FUNC();

   /* This is what Android EGL defines as the maxValueSize in egl_cache_t
    * class implementation.
    */
   const signed long max_blob_size = 64 * 1024;
   struct blob_cache_entry *entry = malloc(max_blob_size);
   if (!entry)
      return NULL;

   signed long entry_size;
   // The curly brackets are here to only trace the blob_get_cb call
   {
      MESA_TRACE_SCOPE("blob_get");
      entry_size = cache->blob_get_cb(key, CACHE_KEY_SIZE, entry, max_blob_size);
   }

   if (!entry_size) {
      free(entry);
      return NULL;
   }

   void *data = malloc(entry->uncompressed_size);
   if (!data) {
      free(entry);
      return NULL;
   }

   unsigned compressed_size = entry_size - sizeof(*entry);
   bool ret = util_compress_inflate(entry->compressed_data, compressed_size,
                                    data, entry->uncompressed_size);
   if (!ret) {
      free(data);
      free(entry);
      return NULL;
   }

   if (size)
      *size = entry->uncompressed_size;

   free(entry);

   return data;
}

void
disk_cache_put(struct disk_cache *cache, const cache_key key,
               const void *data, size_t size,
               struct cache_item_metadata *cache_item_metadata)
{
   if (!util_queue_is_initialized(&cache->cache_queue))
      return;

   struct disk_cache_put_job *dc_job =
      create_put_job(cache, key, (void*)data, size, cache_item_metadata, false);

   if (dc_job) {
      disk_cache_in_flight_add(cache, dc_job);
      util_queue_fence_init(&dc_job->fence);
      util_queue_add_job(&cache->cache_queue, dc_job, &dc_job->fence,
                         cache_put, destroy_put_job, dc_job->size);
   }
}

void
disk_cache_put_nocopy(struct disk_cache *cache, const cache_key key,
                      void *data, size_t size,
                      struct cache_item_metadata *cache_item_metadata)
{
   if (!util_queue_is_initialized(&cache->cache_queue)) {
      free(data);
      return;
   }

   struct disk_cache_put_job *dc_job =
      create_put_job(cache, key, data, size, cache_item_metadata, true);

   if (dc_job) {
      disk_cache_in_flight_add(cache, dc_job);
      util_queue_fence_init(&dc_job->fence);
      util_queue_add_job(&cache->cache_queue, dc_job, &dc_job->fence,
                         cache_put, destroy_put_job_nocopy, dc_job->size);
   } else {
      free(data);
   }
}

void *
disk_cache_get(struct disk_cache *cache, const cache_key key, size_t *size)
{
   void *buf = NULL;

   if (size)
      *size = 0;

   if (cache->foz_ro_cache)
      buf = disk_cache_load_item_foz(cache->foz_ro_cache, key, size);

   if (!buf) {
      if (cache->blob_get_cb) {
         buf = blob_get_compressed(cache, key, size);
      } else {
         buf = disk_cache_in_flight_get(cache, key, size);
         if (!buf) {
            if (cache->type == DISK_CACHE_SINGLE_FILE) {
               buf = disk_cache_load_item_foz(cache, key, size);
            } else if (cache->type == DISK_CACHE_DATABASE) {
               buf = disk_cache_db_load_item(cache, key, size);
            } else if (cache->type == DISK_CACHE_MULTI_FILE) {
               char *filename = disk_cache_get_cache_filename(cache, key);
               if (filename)
                  buf = disk_cache_load_item(cache, filename, size);
            }
         }
      }
   }

   if (unlikely(cache->stats.enabled)) {
      if (buf)
         p_atomic_inc(&cache->stats.hits);
      else
         p_atomic_inc(&cache->stats.misses);
   }

   return buf;
}

void
disk_cache_put_key(struct disk_cache *cache, const cache_key key)
{
   const uint32_t *key_chunk = (const uint32_t *) key;
   int i = CPU_TO_LE32(*key_chunk) & CACHE_INDEX_KEY_MASK;
   unsigned char *entry;

   if (cache->blob_put_cb) {
      cache->blob_put_cb(key, CACHE_KEY_SIZE, key_chunk, sizeof(uint32_t));
      return;
   }

   if (cache->path_init_failed)
      return;

   entry = &cache->stored_keys[i * CACHE_KEY_SIZE];

   memcpy(entry, key, CACHE_KEY_SIZE);
}

/* This function lets us test whether a given key was previously
 * stored in the cache with disk_cache_put_key(). The implement is
 * efficient by not using syscalls or hitting the disk. It's not
 * race-free, but the races are benign. If we race with someone else
 * calling disk_cache_put_key, then that's just an extra cache miss and an
 * extra recompile.
 */
bool
disk_cache_has_key(struct disk_cache *cache, const cache_key key)
{
   const uint32_t *key_chunk = (const uint32_t *) key;
   int i = CPU_TO_LE32(*key_chunk) & CACHE_INDEX_KEY_MASK;
   unsigned char *entry;

   if (cache->blob_get_cb) {
      uint32_t blob;
      return cache->blob_get_cb(key, CACHE_KEY_SIZE, &blob, sizeof(uint32_t));
   }

   if (cache->path_init_failed)
      return false;

   entry = &cache->stored_keys[i * CACHE_KEY_SIZE];

   return memcmp(entry, key, CACHE_KEY_SIZE) == 0;
}

void
disk_cache_compute_key(struct disk_cache *cache, const void *data, size_t size,
                       cache_key key)
{
   blake3_hasher ctx;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, cache->driver_keys_blob,
                     cache->driver_keys_blob_size);
   _mesa_blake3_update(&ctx, data, size);
   _mesa_blake3_final(&ctx, key);
}

void
disk_cache_set_callbacks(struct disk_cache *cache, disk_cache_put_cb put,
                         disk_cache_get_cb get)
{
   cache->blob_put_cb = put;
   cache->blob_get_cb = get;
   disk_cache_init_queue(cache);
}

#endif /* !DETECT_OS_WINDOWS */

#endif /* ENABLE_SHADER_CACHE */
