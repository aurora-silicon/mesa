/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include "hk_memory_budget.h"
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/socket.h>
#include <sys/un.h>
#endif

static void
write_bytes(const char *path, const void *data, size_t len)
{
   FILE *file = fopen(path, "wb");
   assert(file);
   assert(fwrite(data, 1, len, file) == len);
   assert(!fclose(file));
}

static void
write_file(const char *path, const char *value)
{
   write_bytes(path, value, strlen(value));
}

static void
make_temp_dir(char *buf, size_t size)
{
   const char *tmp = getenv("TMPDIR");
   if (!tmp || !tmp[0])
      tmp = "/tmp";
   int n = snprintf(buf, size, "%s/hk-memory-budget-XXXXXX", tmp);
   assert(n > 0 && (size_t)n < size);
   assert(mkdtemp(buf));
}

static int
check_null_guards(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], mnt_dir[640], max_path[700], cur_path[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(mnt_dir, sizeof(mnt_dir), "%s/cg", temp);
   snprintf(max_path, sizeof(max_path), "%s/memory.max", mnt_dir);
   snprintf(cur_path, sizeof(cur_path), "%s/memory.current", mnt_dir);
   assert(!mkdir(mnt_dir, 0700));
   write_file(cg_path, "0::/\n");
   char mountinfo[1024];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - cgroup2 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   write_file(max_path, "4096\n");
   write_file(cur_path, "1024\n");

   uint64_t avail = UINT64_C(0xdeadbeefcafebabe);
   if (hk_get_cgroup_memory_available(NULL, mi_path, &avail) ||
       avail != UINT64_C(0xdeadbeefcafebabe)) {
      fprintf(stderr, "FAIL: NULL proc_cgroup accepted or mutated output\n");
      return 1;
   }
   if (hk_get_cgroup_memory_available(cg_path, NULL, &avail) ||
       avail != UINT64_C(0xdeadbeefcafebabe)) {
      fprintf(stderr, "FAIL: NULL proc_mountinfo accepted or mutated output\n");
      return 1;
   }
   if (hk_get_cgroup_memory_available(cg_path, mi_path, NULL)) {
      fprintf(stderr, "FAIL: NULL available output accepted\n");
      return 1;
   }

   /* Positive control: valid arguments still succeed. */
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != 3072) {
      fprintf(stderr, "FAIL: valid cgroup query failed (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   assert(!unlink(max_path));
   assert(!unlink(cur_path));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(mnt_dir));
   assert(!rmdir(temp));
   return 0;
}

static int
check_octal_unescape_bounds(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], grp_dir[640], sub_dir[640], dot_dir[640];
   char p1[700], p2[700], p3[700], p4[700], p5[700], p6[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(grp_dir, sizeof(grp_dir), "%s/group", temp);
   snprintf(sub_dir, sizeof(sub_dir), "%s/group/sub", temp);
   snprintf(dot_dir, sizeof(dot_dir), "%s/v1.2", temp);
   assert(!mkdir(grp_dir, 0700));
   assert(!mkdir(sub_dir, 0700));
   assert(!mkdir(dot_dir, 0700));
   snprintf(p1, sizeof(p1), "%s/memory.max", grp_dir);
   snprintf(p2, sizeof(p2), "%s/memory.current", grp_dir);
   snprintf(p3, sizeof(p3), "%s/memory.max", sub_dir);
   snprintf(p4, sizeof(p4), "%s/memory.current", sub_dir);
   snprintf(p5, sizeof(p5), "%s/memory.max", dot_dir);
   snprintf(p6, sizeof(p6), "%s/memory.current", dot_dir);
   write_file(p1, "1000\n");
   write_file(p2, "200\n");
   write_file(p3, "2000\n");
   write_file(p4, "500\n");
   write_file(p5, "3000\n");
   write_file(p6, "1000\n");
   write_file(cg_path, "0::/\n");

   char mountinfo[1024];
   uint64_t avail = 99;

   /* \000 in mount path must be rejected instead of NUL-truncating to grp_dir. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s\\000ignored rw - cgroup2 cgroup rw\n", grp_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: \\000 NUL-truncation in mount accepted\n");
      return 1;
   }

   /* \400 (=256) wraps to NUL on narrowing to char; must be rejected. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s\\400ignored rw - cgroup2 cgroup rw\n", grp_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: \\400 overflow-to-NUL in mount accepted\n");
      return 1;
   }

   /* \457 (=303) wraps modulo 256 to '/' (0x2f); must be rejected. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s\\457sub rw - cgroup2 cgroup rw\n", grp_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: \\457 overflow-to-slash in mount accepted\n");
      return 1;
   }

   /* \000 in root field must not truncate "/\000other" to "/". */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 /\\000other %s rw - cgroup2 cgroup rw\n", grp_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: \\000 NUL-truncation in root accepted\n");
      return 1;
   }

   /* Escaped ".." traversal in mount must be rejected. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s/\\056\\056/group rw - cgroup2 cgroup rw\n", sub_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: escaped .. traversal in mount accepted\n");
      return 1;
   }

   /* Positive control: valid octal escape (\056 -> '.') in normal name succeeds. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s/v1\\0562 rw - cgroup2 cgroup rw\n", temp);
   write_file(mi_path, mountinfo);
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != 2000) {
      fprintf(stderr, "FAIL: valid \\056 octal escape rejected (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   assert(!unlink(p1));
   assert(!unlink(p2));
   assert(!unlink(p3));
   assert(!unlink(p4));
   assert(!unlink(p5));
   assert(!unlink(p6));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(sub_dir));
   assert(!rmdir(grp_dir));
   assert(!rmdir(dot_dir));
   assert(!rmdir(temp));
   return 0;
}

static int
check_counter_truncation(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], mnt_dir[640], max_path[700], cur_path[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(mnt_dir, sizeof(mnt_dir), "%s/cg", temp);
   snprintf(max_path, sizeof(max_path), "%s/memory.max", mnt_dir);
   snprintf(cur_path, sizeof(cur_path), "%s/memory.current", mnt_dir);
   assert(!mkdir(mnt_dir, 0700));
   write_file(cg_path, "0::/\n");
   char mountinfo[1024];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - cgroup2 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   write_file(cur_path, "10\n");

   /* 60 leading zeroes + "100" + "garbage\n": fgets(text, 64) stops right before
    * "garbage", falsely parsing 100! */
   const char *overlong =
      "000000000000000000000000000000000000000000000000000000000000100garbage\n";
   write_file(max_path, overlong);
   uint64_t avail = 77;
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 77) {
      fprintf(stderr, "FAIL: overlong >63-byte counter accepted (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   /* Embedded NUL inside counter file must be rejected. */
   const char nul_counter[] = "100\0garbage\n";
   write_bytes(max_path, nul_counter, sizeof(nul_counter) - 1);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 77) {
      fprintf(stderr, "FAIL: embedded-NUL counter accepted\n");
      return 1;
   }

   /* Multi-line corrupted counter file must be rejected. */
   write_file(max_path, "100\n200\n");
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 77) {
      fprintf(stderr, "FAIL: multi-line counter accepted\n");
      return 1;
   }

   /* Positive controls: UINT64_MAX boundary and counter without trailing LF. */
   write_file(max_path, "18446744073709551615\n");
   write_file(cur_path, "15\n");
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != UINT64_MAX - 15) {
      fprintf(stderr, "FAIL: UINT64_MAX counter rejected (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   write_file(max_path, "100");
   write_file(cur_path, "25");
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != 75) {
      fprintf(stderr, "FAIL: no-newline counter rejected (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   assert(!unlink(max_path));
   assert(!unlink(cur_path));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(mnt_dir));
   assert(!rmdir(temp));
   return 0;
}

static int
check_mountinfo_separator(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], mnt_dir[640], max_path[700], cur_path[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(mnt_dir, sizeof(mnt_dir), "%s/fake", temp);
   snprintf(max_path, sizeof(max_path), "%s/memory.max", mnt_dir);
   snprintf(cur_path, sizeof(cur_path), "%s/memory.current", mnt_dir);
   assert(!mkdir(mnt_dir, 0700));
   write_file(cg_path, "0::/\n");
   write_file(max_path, "500\n");
   write_file(cur_path, "100\n");

   /* Non-cgroup2 mount (tmpfs) containing " - cgroup2 " in super options must
    * not be misclassified as cgroup2. */
   char mountinfo[1024];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - tmpfs tmpfs rw,opt=x - cgroup2 y\n", mnt_dir);
   write_file(mi_path, mountinfo);
   uint64_t avail = 55;
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 55) {
      fprintf(stderr, "FAIL: spoofed tmpfs line with ' - cgroup2 ' accepted\n");
      return 1;
   }

   /* Non-exact fstype prefix must be rejected. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - cgroup20 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 55) {
      fprintf(stderr, "FAIL: cgroup20 fstype accepted\n");
      return 1;
   }

   /* Positive control: real cgroup2 with optional fields and trailing slash. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s/ rw shared:1 master:2 - cgroup2 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != 400) {
      fprintf(stderr, "FAIL: valid cgroup2 with optional fields failed (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   assert(!unlink(max_path));
   assert(!unlink(cur_path));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(mnt_dir));
   assert(!rmdir(temp));
   return 0;
}


static int
check_cgroup_hierarchy_cache(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], mnt_dir[640], leaf_dir[640], leaf2_dir[640];
   char max_path[700], cur_path[700], max2_path[700], cur2_path[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(mnt_dir, sizeof(mnt_dir), "%s/cg", temp);
   snprintf(leaf_dir, sizeof(leaf_dir), "%s/cg/a", temp);
   snprintf(leaf2_dir, sizeof(leaf2_dir), "%s/cg/b", temp);
   snprintf(max_path, sizeof(max_path), "%s/memory.max", leaf_dir);
   snprintf(cur_path, sizeof(cur_path), "%s/memory.current", leaf_dir);
   snprintf(max2_path, sizeof(max2_path), "%s/memory.max", leaf2_dir);
   snprintf(cur2_path, sizeof(cur2_path), "%s/memory.current", leaf2_dir);

   assert(!mkdir(mnt_dir, 0700));
   assert(!mkdir(leaf_dir, 0700));
   assert(!mkdir(leaf2_dir, 0700));
   write_file(cg_path, "0::/a\n");
   char mountinfo[1024];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - cgroup2 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   write_file(max_path, "4096\n");
   write_file(cur_path, "1024\n");
   write_file(max2_path, "8192\n");
   write_file(cur2_path, "512\n");

   struct hk_cgroup_memory_cache *cache = calloc(1, sizeof(*cache));
   assert(cache);

   int64_t now = INT64_C(1000000000);
   uint64_t avail = 0;

   /* Initial lookup populates cache. */
   assert(hk_get_cgroup_memory_available_cached(cache, cg_path, mi_path, now,
                                                &avail));
   assert(avail == 3072);
   assert(cache->valid && !cache->overflow && cache->count == 1);

   /* Within TTL, /proc files are NOT re-opened (remove them to prove it),
    * while live memory.current updates are still reflected immediately. */
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   write_file(cur_path, "2048\n");
   now += HK_CGROUP_HIERARCHY_CACHE_TTL_NS - 1;
   assert(hk_get_cgroup_memory_available_cached(cache, cg_path, mi_path, now,
                                                &avail));
   assert(avail == 2048);

   /* Unlimited hierarchy stays cached (returns false without touching proc). */
   write_file(max_path, "max\n");
   avail = 99;
   assert(!hk_get_cgroup_memory_available_cached(cache, cg_path, mi_path, now,
                                                 &avail));
   assert(avail == 99);
   write_file(max_path, "4096\n");

   /* After TTL expires, proc files are re-parsed and pick up migration to /b. */
   write_file(cg_path, "0::/b\n");
   write_file(mi_path, mountinfo);
   now += 1;
   assert(hk_get_cgroup_memory_available_cached(cache, cg_path, mi_path, now,
                                                &avail));
   assert(avail == 7680);

   /* If the cached leaf directory vanishes before TTL expiry, cache invalidates
    * immediately and re-resolves from proc files. */
   assert(!unlink(max2_path));
   assert(!unlink(cur2_path));
   assert(!rmdir(leaf2_dir));
   write_file(cg_path, "0::/a\n");
   now += 1000;
   assert(hk_get_cgroup_memory_available_cached(cache, cg_path, mi_path, now,
                                                &avail));
   assert(avail == 2048);

   /* Zero matching cgroup2 mounts stays cached until TTL expires. */
   write_file(mi_path, "1 0 0:1 / /tmp rw - tmpfs tmpfs rw\n");
   now += HK_CGROUP_HIERARCHY_CACHE_TTL_NS;
   avail = 77;
   assert(!hk_get_cgroup_memory_available_cached(cache, cg_path, mi_path, now,
                                                 &avail));
   assert(avail == 77 && cache->valid && cache->count == 0);
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   now += 1000;
   assert(!hk_get_cgroup_memory_available_cached(cache, cg_path, mi_path, now,
                                                 &avail));

   /* More than HK_CGROUP_CACHE_MAX_MOUNTS matching mounts marks overflow and
    * falls back to uncached reads without dropping any mount. */
   char big_mi[4096];
   size_t off = 0;
   for (unsigned i = 0; i < HK_CGROUP_CACHE_MAX_MOUNTS + 1; i++) {
      int n = snprintf(big_mi + off, sizeof(big_mi) - off,
                       "%u 0 0:1 / %s rw - cgroup2 cgroup rw\n", i + 1,
                       mnt_dir);
      assert(n > 0 && (size_t)n < sizeof(big_mi) - off);
      off += (size_t)n;
   }
   write_file(cg_path, "0::/a\n");
   write_file(mi_path, big_mi);
   now += HK_CGROUP_HIERARCHY_CACHE_TTL_NS;
   assert(hk_get_cgroup_memory_available_cached(cache, cg_path, mi_path, now,
                                                &avail));
   assert(avail == 2048);
   assert(cache->overflow && !cache->valid);

   free(cache);
   assert(!unlink(max_path));
   assert(!unlink(cur_path));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(leaf_dir));
   assert(!rmdir(mnt_dir));
   assert(!rmdir(temp));
   return 0;
}

static int
check_evictable_anon_memory(void)
{
   const uint64_t mib = UINT64_C(1) << 20;
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char meminfo_path[640], status_path[640], missing_path[640];
   snprintf(meminfo_path, sizeof(meminfo_path), "%s/meminfo", temp);
   snprintf(status_path, sizeof(status_path), "%s/status", temp);
   snprintf(missing_path, sizeof(missing_path), "%s/missing", temp);

   /* NULL pointer guards must fail closed without mutating output. */
   uint64_t out = UINT64_C(0xdeadbeefcafebabe);
   assert(!hk_get_evictable_anon_memory(NULL, status_path, &out));
   assert(out == UINT64_C(0xdeadbeefcafebabe));
   assert(!hk_get_evictable_anon_memory(meminfo_path, status_path, NULL));
   assert(!hk_get_evictable_anon_memory(missing_path, NULL, &out));
   assert(out == UINT64_C(0xdeadbeefcafebabe));

#ifdef __linux__
   /* Live Linux /proc/meminfo + /proc/self/status sanity. */
   uint64_t live_anon = UINT64_MAX;
   assert(hk_get_evictable_anon_memory("/proc/meminfo", "/proc/self/status",
                                       &live_anon));
   assert(live_anon != UINT64_MAX);
#endif

   /* End-to-end pinned-anon counterexample:
    * 7470 MiB RAM (hard_floor = 58.36 MiB, full_floor = 116.72 MiB),
    * MemAvailable = 120 MiB, SwapFree = 2474 MiB, Active(anon)+Inactive(anon)
    * = 600 MiB, VmPin = 500 MiB -> evictable_anon = 100 MiB -> swap_credit =
    * 50 MiB ONLY (NOT 1237 MiB from occupied_ram!). Unevictable/Mlocked lines
    * are excluded just like Linux NR_ACTIVE_ANON + NR_INACTIVE_ANON. */
   write_file(meminfo_path,
              "MemTotal:        7649280 kB\n"
              "MemAvailable:     122880 kB\n"
              "Active(anon):     409600 kB\n"
              "Inactive(anon):   204800 kB\n"
              "Unevictable:     3072000 kB\n"
              "Mlocked:          102400 kB\n");
   write_file(status_path,
              "Name:\thl2_linux\n"
              "VmLck:\t  102400 kB\n"
              "VmPin:\t  512000 kB\n"
              "VmRSS:\t 4000000 kB\n");
   assert(hk_get_evictable_anon_memory(meminfo_path, status_path, &out));
   assert(out == 100 * mib);
   assert(hk_effective_available_memory(120 * mib, 0, 2474 * mib, out,
                                        7470 * mib) == 170 * mib);
   assert(!hk_system_memory_budget_allows(mib, 120 * mib, 0, 2474 * mib, out,
                                          7470 * mib));

   /* NULL proc_status skips VmPin subtraction (600 MiB raw evictable anon). */
   assert(hk_get_evictable_anon_memory(meminfo_path, NULL, &out));
   assert(out == 600 * mib);

   /* VmPin > Active(anon) + Inactive(anon) saturates cleanly to 0. */
   write_file(status_path, "VmPin:\t  700000 kB");
   assert(hk_get_evictable_anon_memory(meminfo_path, status_path, &out));
   assert(out == 0);

   /* EOF without trailing newline in both files parses cleanly. */
   write_file(meminfo_path, "Active(anon): 10 kB\nInactive(anon): 22 kB");
   write_file(status_path, "VmPin:\t 2 kB");
   assert(hk_get_evictable_anon_memory(meminfo_path, status_path, &out));
   assert(out == 30 * UINT64_C(1024));

   /* Missing proc_status when non-NULL fails closed without mutating output. */
   out = 77;
   assert(!hk_get_evictable_anon_memory(meminfo_path, missing_path, &out));
   assert(out == 77);

   /* Missing required fields fail closed. */
   write_file(meminfo_path, "Active(anon): 100 kB\n");
   assert(!hk_get_evictable_anon_memory(meminfo_path, NULL, &out) && out == 77);
   write_file(meminfo_path, "Inactive(anon): 100 kB\n");
   assert(!hk_get_evictable_anon_memory(meminfo_path, NULL, &out) && out == 77);
   write_file(meminfo_path, "Active(anon): 100 kB\nInactive(anon): 50 kB\n");
   write_file(status_path, "Name:\ttest\nVmLck:\t0 kB\n");
   assert(!hk_get_evictable_anon_memory(meminfo_path, status_path, &out) &&
          out == 77);

   /* Malformed, duplicate, bad-unit, negative, overflow, and NUL inputs all
    * fail closed without mutating output. */
   const char *bad_meminfos[] = {
      "Active(anon): -1 kB\nInactive(anon): 10 kB\n",
      "Active(anon): 10 MB\nInactive(anon): 10 kB\n",
      "Active(anon): 10 kB extra\nInactive(anon): 10 kB\n",
      "Active(anon): 10 kB\nActive(anon): 20 kB\nInactive(anon): 10 kB\n",
      "Active(anon): 10 kB\nInactive(anon): 10 kB\nInactive(anon): 20 kB\n",
      "Active(anon): 18014398509481984 kB\nInactive(anon): 0 kB\n",
      "Active(anon): 10000000000000000 kB\nInactive(anon): 10000000000000000 kB\n",
      "Active(anon): 10kB\nInactive(anon): 10 kB\n",
   };
   for (unsigned i = 0; i < sizeof(bad_meminfos) / sizeof(bad_meminfos[0]); i++) {
      write_file(meminfo_path, bad_meminfos[i]);
      assert(!hk_get_evictable_anon_memory(meminfo_path, NULL, &out) &&
             out == 77);
   }

   /* Embedded NUL in meminfo or status fails closed. */
   const char nul_meminfo[] =
      "Active(anon): 10 kB\nInactive(anon): 10 kB\0garbage\n";
   write_bytes(meminfo_path, nul_meminfo, sizeof(nul_meminfo) - 1);
   assert(!hk_get_evictable_anon_memory(meminfo_path, NULL, &out) && out == 77);

   write_file(meminfo_path, "Active(anon): 100 kB\nInactive(anon): 50 kB\n");
   const char *bad_statuses[] = {
      "VmPin:\t -1 kB\n",
      "VmPin:\t 10 MB\n",
      "VmPin:\t 10 kB extra\n",
      "VmPin:\t 10 kB\nVmPin:\t 20 kB\n",
      "VmPin:\t 18014398509481984 kB\n",
   };
   for (unsigned i = 0; i < sizeof(bad_statuses) / sizeof(bad_statuses[0]); i++) {
      write_file(status_path, bad_statuses[i]);
      assert(!hk_get_evictable_anon_memory(meminfo_path, status_path, &out) &&
             out == 77);
   }
   const char nul_status[] = "VmPin:\t 0 kB\0garbage\n";
   write_bytes(status_path, nul_status, sizeof(nul_status) - 1);
   assert(!hk_get_evictable_anon_memory(meminfo_path, status_path, &out) &&
          out == 77);

   assert(!unlink(meminfo_path));
   assert(!unlink(status_path));
   assert(!rmdir(temp));
   return 0;
}

static int
check_swap_memory_budget(void)
{
   const uint64_t mib = UINT64_C(1) << 20;
   const uint64_t gib = UINT64_C(1) << 30;

   /* Null pointer guard and live Linux query sanity. */
   assert(!hk_get_total_swap_memory(NULL));
   uint64_t live_ram = UINT64_MAX, live_swap = UINT64_MAX;
   assert(!hk_get_free_memory(NULL, &live_swap));
   assert(!hk_get_free_memory(&live_ram, NULL));
#ifdef __linux__
   uint64_t live_total_swap = UINT64_MAX;
   assert(hk_get_total_swap_memory(&live_total_swap));
   assert(hk_get_free_memory(&live_ram, &live_swap));
   assert(live_ram != UINT64_MAX);
   assert(live_swap <= live_total_swap);
#else
   assert(!hk_get_free_memory(&live_ram, &live_swap));
#endif

   /* Reserve is max(1 GiB, 2% of total RAM). */
   assert(hk_memory_reserve_for_total(0) == gib);
   assert(hk_memory_reserve_for_total(8 * gib) == gib);
   assert(hk_memory_reserve_for_total(50 * gib) == gib);
   assert(hk_memory_reserve_for_total(64 * gib) == (64 * gib) / 50);
   assert(hk_memory_reserve_for_total(128 * gib) == (128 * gib) / 50);
   assert(hk_memory_reserve_for_total(UINT64_MAX) == UINT64_MAX / 50);

   /* Swapless host (swap_free == 0): exact preservation of RAM-only checks. */
   assert(hk_effective_available_memory(768 * mib, 0, 0, 8 * gib, 16 * gib) ==
          768 * mib);
   assert(!hk_system_memory_budget_allows(mib, gib, 0, 0, 8 * gib, 16 * gib));
   assert(!hk_system_memory_budget_allows(64 * mib, gib + 64 * mib - 1, 0, 0,
                                          8 * gib, 16 * gib));
   assert(hk_system_memory_budget_allows(64 * mib, gib + 64 * mib, 0, 0,
                                         8 * gib, 16 * gib));

   /* Allocations below 1 MiB always pass, even with zero RAM and zero swap. */
   assert(hk_system_memory_budget_allows(0, 0, 0, 0, 0, 16 * gib));
   assert(hk_system_memory_budget_allows(HK_MEMORY_CHECK_MIN - 1, 0, 0, 0, 0,
                                         16 * gib));
   assert(!hk_system_memory_budget_allows(HK_MEMORY_CHECK_MIN, 0, 0, 0, 0,
                                          16 * gib));

   /* Kernel-aligned hard floor min(total_ram / 128, 256 MiB) and full floor
    * 2 * hard_floor across RAM tiers (0 when total_ram < 128 -> zero credit). */
   assert(hk_memory_swap_hard_floor_for_total(0) == 0);
   assert(hk_memory_swap_full_floor_for_total(0) == 0);
   assert(hk_memory_swap_hard_floor_for_total(127) == 0);
   assert(hk_memory_swap_full_floor_for_total(127) == 0);
   assert(hk_memory_swap_hard_floor_for_total(128) == 1);
   assert(hk_memory_swap_full_floor_for_total(128) == 2);
   assert(hk_memory_swap_hard_floor_for_total(gib) == 8 * mib);
   assert(hk_memory_swap_full_floor_for_total(gib) == 16 * mib);
   assert(hk_memory_swap_hard_floor_for_total(7473 * mib) ==
          (7473 * mib) / 128);
   assert(hk_memory_swap_full_floor_for_total(7473 * mib) ==
          ((7473 * mib) / 128) * 2);
   assert(hk_memory_swap_hard_floor_for_total(7680 * mib) == 60 * mib);
   assert(hk_memory_swap_full_floor_for_total(7680 * mib) == 120 * mib);
   assert(hk_memory_swap_hard_floor_for_total(8 * gib) == 64 * mib);
   assert(hk_memory_swap_full_floor_for_total(8 * gib) == 128 * mib);
   assert(hk_memory_swap_hard_floor_for_total(16 * gib) == 128 * mib);
   assert(hk_memory_swap_full_floor_for_total(16 * gib) == 256 * mib);
   assert(hk_memory_swap_hard_floor_for_total(24 * gib) == 192 * mib);
   assert(hk_memory_swap_full_floor_for_total(24 * gib) == 384 * mib);
   assert(hk_memory_swap_hard_floor_for_total(32 * gib) == 256 * mib);
   assert(hk_memory_swap_full_floor_for_total(32 * gib) == 512 * mib);
   assert(hk_memory_swap_hard_floor_for_total(128 * gib) == 256 * mib);
   assert(hk_memory_swap_full_floor_for_total(128 * gib) == 512 * mib);
   assert(hk_memory_swap_hard_floor_for_total(UINT64_MAX) == 256 * mib);
   assert(hk_memory_swap_full_floor_for_total(UINT64_MAX) == 512 * mib);

   /* Swap / RAM-backed zram active with sufficient evictable anon:
    * credits half (50%) of min(SwapFree, evictable_anon), matching
    * drm/aurora SWAP_CREDIT_DIV = 2. */
   assert(hk_effective_available_memory(768 * mib, 0, 6 * gib, 8 * gib,
                                        16 * gib) == 768 * mib + 3 * gib);
   assert(hk_system_memory_budget_allows(256 * mib, 768 * mib, 0, 6 * gib,
                                         8 * gib, 16 * gib));
   assert(hk_system_memory_budget_allows(2 * gib + 768 * mib, 768 * mib, 0,
                                         6 * gib, 8 * gib, 16 * gib));
   assert(!hk_system_memory_budget_allows(2 * gib + 768 * mib + 1, 768 * mib, 0,
                                          6 * gib, 8 * gib, 16 * gib));

   /* Zero or small evictable_anon strictly bounds swap credit even when
    * SwapFree and occupied RAM are huge. */
   assert(hk_effective_available_memory(768 * mib, 0, 6 * gib, 0, 16 * gib) ==
          768 * mib);
   assert(!hk_system_memory_budget_allows(mib, 768 * mib, 0, 6 * gib, 0,
                                          16 * gib));
   assert(hk_effective_available_memory(768 * mib, 0, 6 * gib, 1024 * mib,
                                        16 * gib) == 768 * mib + 512 * mib);
   assert(hk_system_memory_budget_allows(256 * mib, 768 * mib, 0, 6 * gib,
                                         1024 * mib, 16 * gib));
   assert(!hk_system_memory_budget_allows(256 * mib + 1, 768 * mib, 0, 6 * gib,
                                          1024 * mib, 16 * gib));

   /* Nearly exhausted swap still enforces the 1 GiB reserve. */
   assert(hk_effective_available_memory(700 * mib, 0, 640 * mib, 8 * gib,
                                        16 * gib) == 1020 * mib);
   assert(!hk_system_memory_budget_allows(mib, 700 * mib, 0, 640 * mib, 8 * gib,
                                          16 * gib));
   assert(hk_effective_available_memory(700 * mib, 0, 1024 * mib, 8 * gib,
                                        16 * gib) == 1212 * mib);
   assert(hk_system_memory_budget_allows(188 * mib, 700 * mib, 0, 1024 * mib,
                                         8 * gib, 16 * gib));
   assert(!hk_system_memory_budget_allows(188 * mib + 1, 700 * mib, 0,
                                          1024 * mib, 8 * gib, 16 * gib));

   /* Oversized swap and oversized synthetic evictable_anon (e.g. 64 GiB on
    * 16 GiB RAM) remain capped at half of currently occupied physical RAM so
    * effective availability never exceeds total physical RAM. */
   const uint64_t occ_16g = 16 * gib - 512 * mib;
   const uint64_t eff_big_swap =
      hk_effective_available_memory(512 * mib, 0, 64 * gib, 64 * gib, 16 * gib);
   assert(eff_big_swap == 512 * mib + occ_16g / 2);
   assert(eff_big_swap <= 16 * gib);
   assert(hk_system_memory_budget_allows(eff_big_swap - gib, 512 * mib, 0,
                                         64 * gib, 64 * gib, 16 * gib));
   assert(!hk_system_memory_budget_allows(eff_big_swap - gib + 1, 512 * mib, 0,
                                          64 * gib, 64 * gib, 16 * gib));

   /* 8 GiB UMA system (7473 MiB usable RAM on MacBook Neo) with dynamic swap:
    * hard floor = 7473 MiB / 128 (~58.38 MiB), full floor = ~116.77 MiB. */
   const uint64_t ram_neo = 7473 * mib;
   const uint64_t hard_floor_neo = hk_memory_swap_hard_floor_for_total(ram_neo);
   const uint64_t full_floor_neo = hk_memory_swap_full_floor_for_total(ram_neo);
   const uint64_t hard_floor_16g = hk_memory_swap_hard_floor_for_total(16 * gib);
   const uint64_t full_floor_16g = hk_memory_swap_full_floor_for_total(16 * gib);
   assert(full_floor_neo == hard_floor_neo * 2);
   assert(hard_floor_16g == 128 * mib);
   assert(full_floor_16g == 256 * mib);

   /* Normal paging at/above full_floor with abundant evictable anon: forward
    * progress with 2474-4813 MiB swap. */
   assert(hk_effective_available_memory(full_floor_neo, 0, 2474 * mib,
                                        4813 * mib, ram_neo) ==
          full_floor_neo + 1237 * mib);
   assert(hk_effective_available_memory(120 * mib, 0, 2474 * mib, 4813 * mib,
                                        ram_neo) == 120 * mib + 1237 * mib);
   assert(hk_system_memory_budget_allows(256 * mib, 120 * mib, 0, 2474 * mib,
                                         4813 * mib, ram_neo));
   assert(hk_system_memory_budget_allows(512 * mib, 120 * mib, 0, 4813 * mib,
                                         4813 * mib, ram_neo));
   assert(!hk_system_memory_budget_allows(mib, 120 * mib, 0, gib, 4813 * mib,
                                          ram_neo));

   /* Single-client pinned-anon counterexample: client = 3735 MiB (RAM = 7470
    * MiB, floor = 58.36 MiB), MemAvailable = 120 MiB, SwapFree = 2474 MiB,
    * anon = 600 MiB, self VmPin = 500 MiB -> evictable_anon = 100 MiB ->
    * credit = 50 MiB ONLY. */
   assert(hk_effective_available_memory(120 * mib, 0, 2474 * mib, 100 * mib,
                                        7470 * mib) == 120 * mib + 50 * mib);
   assert(!hk_system_memory_budget_allows(mib, 120 * mib, 0, 2474 * mib,
                                          100 * mib, 7470 * mib));

   /* Multi-client counterexample documenting heuristic scope (NOT a
    * conservative multi-client lower bound or full kernel admission parity):
    * RAM = 7470 MiB, MemAvailable = 120 MiB, SwapFree = 2474 MiB,
    * Active(anon) + Inactive(anon) = 3000 MiB, self VmPin = 0, while another
    * client holds 2900 MiB of DMA-pinned GEM_USERPTR pages invisible to this
    * process's /proc/self/status. Userspace heuristic computes credit = 1237
    * MiB, eff = 1357 MiB (reserve = 1024 MiB -> allows up to 333 MiB), whereas
    * the kernel shared device ledger sees evictable_anon = 100 MiB -> credit =
    * 50 MiB, eff = 170 MiB < 233.44 MiB + 64 MiB and remains authoritative. */
   {
      const uint64_t ram_mc = 7470 * mib;
      const uint64_t avail_mc = 120 * mib;
      const uint64_t swap_mc = 2474 * mib;
      const uint64_t anon_mc = 3000 * mib;
      const uint64_t self_pin_mc = 0;
      const uint64_t other_client_dma_pins = 2900 * mib;
      const uint64_t reserve_mc = hk_memory_reserve_for_total(ram_mc);
      const uint64_t userspace_evictable = anon_mc - self_pin_mc;
      const uint64_t userspace_eff = hk_effective_available_memory(
         avail_mc, 0, swap_mc, userspace_evictable, ram_mc);
      const uint64_t userspace_credit = userspace_eff - avail_mc;
      const uint64_t kernel_evictable = anon_mc - other_client_dma_pins;
      const uint64_t kernel_credit =
         (swap_mc < kernel_evictable ? swap_mc : kernel_evictable) / 2;
      const uint64_t kernel_eff = avail_mc + kernel_credit;
      const uint64_t kernel_min_headroom = (ram_mc / 32) + 64 * mib;

      assert(reserve_mc == 1024 * mib);
      assert(userspace_credit == 1237 * mib);
      assert(userspace_eff == 1357 * mib);
      assert(hk_system_memory_budget_allows(64 * mib, avail_mc, 0, swap_mc,
                                            userspace_evictable, ram_mc));
      assert(kernel_credit == 50 * mib);
      assert(kernel_eff == 170 * mib);
      assert(kernel_eff < kernel_min_headroom);
      assert(userspace_eff > kernel_eff);
   }

   /* Transient dip inside [hard_floor_neo, full_floor_neo] with 4813 MiB free
    * swap and 4813 MiB evictable anon: smooth concave taper retains bounded
    * headroom at 96 MiB for forward progress while rejecting oversized spikes
    * and refusing near the cliff. */
   const uint64_t neo_taper_eff = hk_effective_available_memory(
      96 * mib, 0, 4813 * mib, 4813 * mib, ram_neo);
   assert(neo_taper_eff > gib + 1100 * mib && neo_taper_eff < gib + 1250 * mib);
   assert(hk_system_memory_budget_allows(64 * mib, 96 * mib, 0, 4813 * mib,
                                         4813 * mib, ram_neo));
   assert(!hk_system_memory_budget_allows(2 * gib, 96 * mib, 0, 4813 * mib,
                                          4813 * mib, ram_neo));
   /* Deep dip near kernel cliff (64 MiB) or exhausted swap refuses early. */
   assert(!hk_system_memory_budget_allows(mib, 64 * mib, 0, 2474 * mib,
                                          4813 * mib, ram_neo));
   assert(!hk_system_memory_budget_allows(mib, 96 * mib, 0, gib, 4813 * mib,
                                          ram_neo));
   assert(!hk_system_memory_budget_allows(mib, 96 * mib, 0, 0, 4813 * mib,
                                          ram_neo));

   /* Negative fixtures at/below kernel cliff (including exact live MacBook Neo
    * HL2 RTX OOM state: MemAvailable=4.6 MiB, SwapFree=4813 MiB, 53.5 MiB req):
    * withhold all swap credit even when gigabytes of swap and MemFree remain. */
   assert(hk_effective_available_memory(4710400, 68 * mib, 4813 * mib,
                                        4813 * mib, ram_neo) == 4710400);
   assert(!hk_system_memory_budget_allows(54 * mib, 4710400, 68 * mib,
                                          4813 * mib, 4813 * mib, ram_neo));
   assert(!hk_system_memory_budget_allows(mib, hard_floor_neo, 128 * mib,
                                          8 * gib, 4813 * mib, ram_neo));
   assert(!hk_system_memory_budget_allows(mib, hard_floor_neo - 1, 128 * mib,
                                          8 * gib, 4813 * mib, ram_neo));

   assert(hk_effective_available_memory(hard_floor_16g, 0, 16 * gib, 16 * gib,
                                        16 * gib) == hard_floor_16g);
   assert(hk_effective_available_memory(hard_floor_16g - 1, 256 * mib, 16 * gib,
                                        16 * gib, 16 * gib) ==
          hard_floor_16g - 1);
   assert(hk_effective_available_memory(hard_floor_16g - 1, 256 * mib,
                                        UINT64_MAX, UINT64_MAX, 16 * gib) ==
          hard_floor_16g - 1);
   assert(!hk_system_memory_budget_allows(mib, hard_floor_16g, 256 * mib,
                                          16 * gib, 16 * gib, 16 * gib));
   assert(!hk_system_memory_budget_allows(mib, hard_floor_16g - 1, 256 * mib,
                                          16 * gib, 16 * gib, 16 * gib));
   assert(hk_system_memory_budget_allows(HK_MEMORY_CHECK_MIN - 1,
                                         hard_floor_16g - 1, 0, 16 * gib,
                                         16 * gib, 16 * gib));
   /* Exact taper midpoint on 16 GiB (192 MiB = halfway between 128 and 256 MiB):
    * 1 - (1/2)^2 = 3/4 of full 3 GiB swap credit = 2304 MiB. */
   assert(hk_effective_available_memory(192 * mib, 0, 6 * gib, 8 * gib,
                                        16 * gib) == 192 * mib + 2304 * mib);
   assert(hk_system_memory_budget_allows(gib, 192 * mib, 0, 6 * gib, 8 * gib,
                                         16 * gib));
   /* At the full-credit floor (256 MiB), full 50% swap credit applies cleanly. */
   assert(hk_effective_available_memory(full_floor_16g, 0, 6 * gib, 8 * gib,
                                        16 * gib) == full_floor_16g + 3 * gib);
   assert(hk_system_memory_budget_allows(256 * mib, full_floor_16g, 0, 6 * gib,
                                         8 * gib, 16 * gib));

   /* At >= 32 GiB RAM, hard floor caps at 256 MiB and full floor at 512 MiB
    * (matching drm/aurora SWAP_PHYSICAL_FLOOR_MAX = 256 MiB), while reserve
    * still scales at 2% of total RAM above 50 GiB. */
   const uint64_t hard_floor_128g =
      hk_memory_swap_hard_floor_for_total(128 * gib);
   const uint64_t full_floor_128g =
      hk_memory_swap_full_floor_for_total(128 * gib);
   assert(hard_floor_128g == 256 * mib);
   assert(full_floor_128g == 512 * mib);
   assert(hk_effective_available_memory(hard_floor_128g, 0, 64 * gib, 64 * gib,
                                        128 * gib) == hard_floor_128g);
   assert(hk_effective_available_memory(hard_floor_128g - 1, 512 * mib,
                                        64 * gib, 64 * gib, 128 * gib) ==
          hard_floor_128g - 1);
   assert(!hk_system_memory_budget_allows(mib, hard_floor_128g - 1, 512 * mib,
                                          64 * gib, 64 * gib, 128 * gib));
   const uint64_t mid_128g =
      hard_floor_128g + (full_floor_128g - hard_floor_128g) / 2;
   assert(hk_effective_available_memory(mid_128g, 0, 48 * gib, 64 * gib,
                                        128 * gib) == mid_128g + 18 * gib);
   assert(hk_effective_available_memory(full_floor_128g, 0, 48 * gib, 64 * gib,
                                        128 * gib) ==
          full_floor_128g + 24 * gib);
   assert(hk_system_memory_budget_allows(gib, full_floor_128g, 0, 48 * gib,
                                         64 * gib, 128 * gib));

   /* Unknown total_ram == 0 and tiny total_ram (< 128) fail closed with ZERO
    * swap credit; also verify overflow, underflow, and avail > total. */
   assert(hk_effective_available_memory(512 * mib, 0, 6 * gib, 6 * gib, 0) ==
          512 * mib);
   assert(hk_effective_available_memory(96 * mib, 0, UINT64_MAX, UINT64_MAX,
                                        0) == 96 * mib);
   assert(hk_effective_available_memory(64 * mib, 0, UINT64_MAX, UINT64_MAX,
                                        0) == 64 * mib);
   assert(!hk_system_memory_budget_allows(mib, 512 * mib, 0, 6 * gib, 6 * gib,
                                          0));
   assert(hk_effective_available_memory(32, 0, 64, 64, 64) == 32);
   assert(hk_effective_available_memory(2, 0, 128, 128, 128) == 2 + 63);
   assert(hk_effective_available_memory(1, 0, 128, 128, 128) == 1);
   assert(hk_effective_available_memory(UINT64_MAX, 0, UINT64_MAX, UINT64_MAX,
                                        0) == UINT64_MAX);
   assert(hk_effective_available_memory(UINT64_MAX - 10, 0, UINT64_MAX,
                                        UINT64_MAX, 0) == UINT64_MAX - 10);
   assert(hk_effective_available_memory(64 * gib, 0, 16 * gib, 16 * gib,
                                        32 * gib) == 64 * gib);
   assert(hk_effective_available_memory(UINT64_MAX, 0, UINT64_MAX, UINT64_MAX,
                                        UINT64_MAX) == UINT64_MAX);
   assert(!hk_system_memory_budget_allows(UINT64_MAX, UINT64_MAX, 0, UINT64_MAX,
                                          UINT64_MAX, 0));
   assert(!hk_system_memory_budget_allows(UINT64_MAX, UINT64_MAX, 0, UINT64_MAX,
                                          UINT64_MAX, UINT64_MAX));

   /* Global monotonicity, continuity, and strict userspace <= kernel invariant
    * across RAM tiers and evictable_anon levels (for matched evictable_anon =
    * active+inactive - pinned; external processes' GEM_USERPTR pins remain
    * enforced by the kernel ledger). */
   const uint64_t ram_tiers[] = {
      gib, ram_neo, 8 * gib, 16 * gib, 32 * gib, 128 * gib,
   };
   const uint64_t anon_levels[] = {
      0, 100 * mib, 1024 * mib, 16 * gib,
   };
   for (unsigned t = 0; t < sizeof(ram_tiers) / sizeof(ram_tiers[0]); t++) {
      const uint64_t ram = ram_tiers[t];
      const uint64_t kfloor = (ram / 128) < (256 * mib) ? (ram / 128) : (256 * mib);
      const uint64_t sweep_end = kfloor * 2 + 32 * mib;
      for (unsigned ai = 0; ai < sizeof(anon_levels) / sizeof(anon_levels[0]);
           ai++) {
         const uint64_t anon = anon_levels[ai];
         uint64_t prev = 0;
         for (uint64_t a = 0; a <= sweep_end; a += mib) {
            const uint64_t swap = 8 * gib;
            const uint64_t eff =
               hk_effective_available_memory(a, 256 * mib, swap, anon, ram);
            const uint64_t kswap = swap < anon ? swap : anon;
            const uint64_t k_eff = a + (a >= kfloor ? kswap / 2 : 0);
            assert(eff >= prev);
            assert(eff >= a);
            assert(eff <= ram);
            assert(eff <= k_eff);
            prev = eff;
         }
      }
      /* 1-byte boundary continuity/monotonicity around hard_floor and full_floor. */
      const uint64_t edges[] = { kfloor, kfloor * 2 };
      for (unsigned e = 0; e < 2; e++) {
         if (edges[e] < 4)
            continue;
         uint64_t p = 0;
         for (uint64_t a = edges[e] - 4; a <= edges[e] + 4; a++) {
            const uint64_t eff = hk_effective_available_memory(
               a, 256 * mib, 16 * gib, 16 * gib, ram);
            assert(eff >= p);
            p = eff;
         }
      }
   }

   /* Fine 256 KiB step continuity across Neo [0, 144 MiB] with 4813 MiB swap. */
   uint64_t prev = 0;
   for (uint64_t a = 0; a <= 144 * mib; a += mib / 4) {
      const uint64_t eff = hk_effective_available_memory(
         a, 0, 4813 * mib, 4813 * mib, ram_neo);
      assert(eff >= prev);
      assert(eff >= a);
      assert(eff <= ram_neo);
      if (a > 0)
         assert(eff - prev <= 32 * mib);
      prev = eff;
   }
   prev = 0;
   for (uint64_t a = 0; a <= 16 * gib; a += 256 * mib) {
      const uint64_t eff =
         hk_effective_available_memory(a, 0, 16 * gib, 16 * gib, 16 * gib);
      assert(eff >= prev);
      assert(eff >= a);
      assert(eff <= 16 * gib);
      prev = eff;
   }
   prev = 0;
   for (uint64_t s = 0; s <= 32 * gib; s += 2 * gib) {
      const uint64_t eff =
         hk_effective_available_memory(192 * mib, 0, s, 16 * gib, 16 * gib);
      assert(eff >= prev);
      assert(eff <= 16 * gib);
      prev = eff;
   }
   prev = 0;
   for (uint64_t anon = 0; anon <= 32 * gib; anon += 2 * gib) {
      const uint64_t eff =
         hk_effective_available_memory(192 * mib, 0, 16 * gib, anon, 16 * gib);
      assert(eff >= prev);
      assert(eff <= 16 * gib);
      prev = eff;
   }

   return 0;
}

static void
check_swap_physical_floor(void)
{
   const uint64_t mib = UINT64_C(1) << 20;
   const uint64_t total = 8192 * mib;
   const uint64_t reserve = hk_memory_reserve_for_total(total);
   const uint64_t hard_floor = hk_memory_swap_hard_floor_for_total(total);
   const uint64_t full_floor = hk_memory_swap_full_floor_for_total(total);
   const uint64_t swap = 2677 * mib;
   const uint64_t anon = 4096 * mib;
   const uint64_t credit = swap / 2;

   assert(hard_floor == 64 * mib);
   assert(full_floor == 128 * mib);

   /* Negative fixture: pinned shmem BOs can leave MemFree elevated (e.g.
    * 68-256 MiB) while MemAvailable drops to or below hard_floor (64 MiB).
    * Because drm/aurora withholds swap_credit whenever si_mem_available() <
    * RAM/128, userspace MUST NOT let MemFree override MemAvailable below
    * hard_floor. */
   for (uint64_t avail = 0; avail <= hard_floor; avail += 8 * mib) {
      assert(hk_effective_available_memory(avail, 68 * mib, swap, anon,
                                           total) == avail);
      assert(hk_effective_available_memory(avail, 256 * mib, swap, anon,
                                           total) == avail);
      assert(hk_effective_available_memory(avail, 256 * mib, UINT64_MAX,
                                           UINT64_MAX, total) == avail);
      assert(!hk_system_memory_budget_allows(mib, avail, 256 * mib, swap, anon,
                                             total));
   }

   /* Above hard_floor, taper depends strictly on MemAvailable: midpoint
    * (96 MiB) withholds 1/4 of credit; full_floor (128 MiB) restores full 50%
    * credit and admits allocations cleanly (recovery / forward progress). */
   assert(hk_effective_available_memory(96 * mib, 0, swap, anon, total) ==
          96 * mib + credit - credit / 4);
   assert(hk_effective_available_memory(96 * mib, 256 * mib, swap, anon,
                                        total) ==
          96 * mib + credit - credit / 4);
   const uint64_t eff_full =
      hk_effective_available_memory(full_floor, 0, swap, anon, total);
   assert(eff_full == full_floor + credit);
   assert(eff_full > reserve);
   assert(hk_system_memory_budget_allows(eff_full - reserve, full_floor, 0,
                                         swap, anon, total));
   assert(!hk_system_memory_budget_allows(eff_full - reserve + 1, full_floor,
                                          0, swap, anon, total));

   /* Monotonicity across avail_ram, free_ram, swap_free, and evictable_anon
    * through both floors and the occupied-RAM cap. */
   const uint64_t step = 1024 * mib;
   for (uint64_t a = 0; a <= full_floor + 16 * mib; a += 16 * mib) {
      for (uint64_t f = 0; f <= full_floor + 16 * mib; f += 64 * mib) {
         for (uint64_t s = 0; s <= total; s += step) {
            for (uint64_t e = 0; e <= total; e += step) {
               const uint64_t eff =
                  hk_effective_available_memory(a, f, s, e, total);
               assert(hk_effective_available_memory(a + 16 * mib, f, s, e,
                                                    total) >= eff);
               assert(hk_effective_available_memory(a, f + 64 * mib, s, e,
                                                    total) >= eff);
               assert(hk_effective_available_memory(a, f, s + step, e,
                                                    total) >= eff);
               assert(hk_effective_available_memory(a, f, s, e + step,
                                                    total) >= eff);
            }
         }
      }
   }
}

static int
check_dynamic_swap_daemon(void)
{
   /* Malformed / NULL / abstract / relative / traversal / overlong paths. */
   assert(!hk_dynamic_swap_daemon_active(NULL, NULL));
   assert(!hk_dynamic_swap_daemon_active("", NULL));
   assert(!hk_dynamic_swap_daemon_active("@/run/aurora-pagerd/status.sock", NULL));
   assert(!hk_dynamic_swap_daemon_active("relative/status.sock", NULL));
   assert(!hk_dynamic_swap_daemon_active("/..", NULL));
   assert(!hk_dynamic_swap_daemon_active("/run/..", NULL));
   assert(!hk_dynamic_swap_daemon_active("/run/../etc/passwd", NULL));
   char overlong[256];
   overlong[0] = '/';
   memset(overlong + 1, 'a', sizeof(overlong) - 2);
   overlong[sizeof(overlong) - 1] = '\0';
   assert(!hk_dynamic_swap_daemon_active(overlong, NULL));

#ifdef __linux__
   /* Keep the socket path short so sockaddr_un::sun_path (108 bytes) never
    * overflows even when TMPDIR is deeply nested. */
   char dir[] = "/tmp/hk-dyn-XXXXXX";
   assert(mkdtemp(dir));

   char sock_path[96];
   char dgram_path[96];
   char reg_path[96];
   char unix_path[96];
   snprintf(sock_path, sizeof(sock_path), "%s/status.sock", dir);
   snprintf(dgram_path, sizeof(dgram_path), "%s/dgram.sock", dir);
   snprintf(reg_path, sizeof(reg_path), "%s/regular", dir);
   snprintf(unix_path, sizeof(unix_path), "%s/proc_net_unix", dir);

   /* Missing socket and missing/empty /proc/net/unix -> inactive (swapless). */
   assert(!hk_dynamic_swap_daemon_active(sock_path, NULL));
   assert(!hk_dynamic_swap_daemon_active(sock_path, unix_path));
   write_file(unix_path,
              "Num       RefCount Protocol Flags    Type St Inode Path\n");
   assert(!hk_dynamic_swap_daemon_active(sock_path, unix_path));

   /* Regular file at socket_path -> inactive (ECONNREFUSED / ENOTSOCK). */
   write_file(reg_path, "not a socket\n");
   assert(!hk_dynamic_swap_daemon_active(reg_path, unix_path));

   /* Bound SOCK_DGRAM socket -> inactive (EPROTOTYPE), even with a spoofed
    * /proc/net/unix entry. */
   int dgram = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
   assert(dgram >= 0);
   struct sockaddr_un daddr;
   memset(&daddr, 0, sizeof(daddr));
   daddr.sun_family = AF_UNIX;
   assert(strlen(dgram_path) < sizeof(daddr.sun_path));
   memcpy(daddr.sun_path, dgram_path, strlen(dgram_path) + 1);
   assert(bind(dgram, (const struct sockaddr *)&daddr, sizeof(daddr)) == 0);
   char fake_unix[2048];
   snprintf(fake_unix, sizeof(fake_unix),
            "Num       RefCount Protocol Flags    Type St Inode Path\n"
            "0000000000000001: 00000002 00000000 00010000 0001 01 12340 %s\n",
            dgram_path);
   write_file(unix_path, fake_unix);
   assert(!hk_dynamic_swap_daemon_active(dgram_path, unix_path));
   assert(close(dgram) == 0);
   assert(!unlink(dgram_path));

   /* Bound-but-not-listening AF_UNIX SOCK_STREAM socket -> inactive
    * (ECONNREFUSED). */
   int srv = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
   assert(srv >= 0);
   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   addr.sun_family = AF_UNIX;
   assert(strlen(sock_path) < sizeof(addr.sun_path));
   memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1);
   assert(bind(srv, (const struct sockaddr *)&addr, sizeof(addr)) == 0);
   assert(!hk_dynamic_swap_daemon_active(sock_path, NULL));

   /* Live listening AF_UNIX SOCK_STREAM socket -> active even with NULL
    * proc_net_unix (direct non-blocking connect returns 0). */
   assert(listen(srv, 1) == 0);
   assert(hk_dynamic_swap_daemon_active(sock_path, NULL));

   /* Fill the listen backlog without calling accept() so non-blocking
    * connect() returns EAGAIN -> still active! */
   int backlog_fds[16];
   unsigned backlog_count = 0;
   bool saw_eagain = false;
   while (backlog_count < sizeof(backlog_fds) / sizeof(backlog_fds[0])) {
      int c = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
      assert(c >= 0);
      if (connect(c, (const struct sockaddr *)&addr, sizeof(addr)) == 0) {
         backlog_fds[backlog_count++] = c;
      } else {
         int err = errno;
         close(c);
         assert(err == EAGAIN);
         saw_eagain = true;
         break;
      }
   }
   assert(saw_eagain);
   assert(hk_dynamic_swap_daemon_active(sock_path, NULL));
   for (unsigned i = 0; i < backlog_count; i++)
      assert(close(backlog_fds[i]) == 0);

   /* Permission-denied socket (EACCES) falls back to /proc/net/unix and
    * matches both a synthetic table and the live kernel /proc/net/unix. */
   snprintf(fake_unix, sizeof(fake_unix),
            "Num       RefCount Protocol Flags    Type St Inode Path\n"
            "0000000000000001: 00000002 00000000 00010000 0001 01 12345 %s\n",
            sock_path);
   write_file(unix_path, fake_unix);
   if (geteuid() != 0) {
      assert(chmod(sock_path, 0) == 0);
      if (access(sock_path, W_OK) != 0 && errno == EACCES) {
         assert(!hk_dynamic_swap_daemon_active(sock_path, NULL));
         assert(hk_dynamic_swap_daemon_active(sock_path, unix_path));
         if (access(HK_PROC_NET_UNIX_PATH, R_OK) == 0)
            assert(hk_dynamic_swap_daemon_active(sock_path,
                                                 HK_PROC_NET_UNIX_PATH));
      }
      assert(chmod(sock_path, 0600) == 0);
   }

   /* Stale socket left behind after daemon exit -> inactive (ECONNREFUSED),
    * even if a synthetic proc_net_unix claims otherwise. */
   assert(close(srv) == 0);
   assert(!hk_dynamic_swap_daemon_active(sock_path, unix_path));
   assert(!unlink(sock_path));

   /* Sandboxed / mount-namespaced host fallback (socket_path returns ENOENT
    * inside container, while shared network namespace exposes the live host
    * listener in /proc/net/unix): reject non-listening, wrong type/state/
    * protocol, abstract sockets, prefix/suffix/whitespace mismatches, IPv4
    * lines, and malformed hex prefixes. */
   snprintf(fake_unix, sizeof(fake_unix),
            "Num       RefCount Protocol Flags    Type St Inode Path\n"
            "0000000000000001: 00000003 00000000 00000000 0001 03  1000 %s\n"
            "0000000000000002: 00000002 00000000 00000000 0001 01  1001 %s\n"
            "0000000000000003: 00000002 00000000 00010000 0001 04  1002 %s\n"
            "0000000000000004: 00000002 00000000 00010000 0002 01  1003 %s\n"
            "0000000000000005: 00000002 00000001 00010000 0001 01  1004 %s\n"
            "0000000000000006: 00000002 00000000 00010000 0001 01  1005 @%s\n"
            "0000000000000007: 00000002 00000000 00010000 0001 01  1006 %s2\n"
            "0000000000000008: 00000002 00000000 00010000 0001 01  1007 /tmp%s\n"
            "0000000000000009: 00000002 00000000 00010000 0001 01  1008 %s \n"
            "000000000000000a: 00000002 00000000 00010000 0001 01  1009  %s\n"
            "000000000000000b: 00000002 00000000 00010000 0001 01  1010\n"
            "   0: 0100007F:0035 00000000:0000 0A 00000000:00000000 00:00000000 00000000 0 0 1011 %s\n"
            "not_hex: 00000002 00000000 00010000 0001 01  1012 %s\n",
            sock_path, sock_path, sock_path, sock_path, sock_path, sock_path,
            sock_path, sock_path, sock_path, sock_path, sock_path, sock_path);
   write_file(unix_path, fake_unix);
   assert(!hk_dynamic_swap_daemon_active(sock_path, unix_path));

   /* Embedded NUL byte line must be ignored. */
   char nul_unix[512];
   int n1 = snprintf(
      nul_unix, sizeof(nul_unix),
      "Num       RefCount Protocol Flags    Type St Inode Path\n"
      "0000000000000001: 00000002 00000000 00010000 0001 01  1006 %s",
      sock_path);
   assert(n1 > 0 && (size_t)n1 + 2 < sizeof(nul_unix));
   nul_unix[n1] = '\0';
   nul_unix[n1 + 1] = '\n';
   write_bytes(unix_path, nul_unix, (size_t)n1 + 2);
   assert(!hk_dynamic_swap_daemon_active(sock_path, unix_path));

   /* Realistic /proc/net/unix table containing the exact live listener. */
   snprintf(fake_unix, sizeof(fake_unix),
            "Num       RefCount Protocol Flags    Type St Inode Path\n"
            "00000000f47cf158: 00000003 00000000 00000000 0001 03 23556 /tmp/x\n"
            "000000009108dd23: 00000002 00000000 00010000 0001 01   420 %s\n",
            sock_path);
   write_file(unix_path, fake_unix);
   assert(hk_dynamic_swap_daemon_active(sock_path, unix_path));

   /* Exact live listener on final line without trailing newline also matches. */
   snprintf(fake_unix, sizeof(fake_unix),
            "Num       RefCount Protocol Flags    Type St Inode Path\n"
            "000000009108dd23: 00000002 00000000 00010000 0001 01   420 %s",
            sock_path);
   write_file(unix_path, fake_unix);
   assert(hk_dynamic_swap_daemon_active(sock_path, unix_path));

   assert(!unlink(reg_path));
   assert(!unlink(unix_path));
   assert(!rmdir(dir));
#endif

   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-null-guards"))
         return check_null_guards();
      if (!strcmp(argv[1], "--check-octal-unescape-bounds"))
         return check_octal_unescape_bounds();
      if (!strcmp(argv[1], "--check-counter-truncation"))
         return check_counter_truncation();
      if (!strcmp(argv[1], "--check-mountinfo-separator"))
         return check_mountinfo_separator();
      fprintf(stderr, "unknown check: %s\n", argv[1]);
      return 2;
   }

   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   assert(!chdir(temp));
   assert(!mkdir("group mount", 0700));
   assert(!mkdir("group mount/parent", 0700));
   assert(!mkdir("group mount/parent/leaf", 0700));
   write_file("cgroup", "0::/parent/leaf\n");
   char mountinfo[4096];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s/group\\040mount rw - cgroup2 cgroup rw\n", temp);
   write_file("mountinfo", mountinfo);
   write_file("group mount/parent/memory.max", "2147483648\n");
   write_file("group mount/parent/memory.current", "1073741824\n");
   write_file("group mount/parent/leaf/memory.max", "max\n");
   write_file("group mount/parent/leaf/memory.current", "536870912\n");
   uint64_t available = 42;
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == UINT64_C(1073741824));

   /* The leaf is unlimited; the ancestor counts sibling charges too. */
   write_file("group mount/parent/memory.current", "2147483648\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == 0);
   write_file("group mount/parent/memory.current", "2147483649\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == 0);

   write_file("group mount/parent/memory.current", "1073741824\n");
   write_file("group mount/parent/leaf/memory.max", "805306368\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == UINT64_C(268435456));

   /* A subtree mount's root is stripped from the process's cgroup path. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 /outside %s/group\\040mount rw - cgroup2 cgroup rw\n", temp);
   write_file("mountinfo", mountinfo);
   write_file("cgroup", "0::/outside/parent/leaf\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == UINT64_C(268435456));
   write_file("cgroup", "0::/outside-other/parent/leaf\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));

   write_file("cgroup", "0::/outside\n");
   write_file("group mount/memory.max", "100\n");
   write_file("group mount/memory.current", "75\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == 25);
   write_file("group mount/memory.max", "max\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   write_file("group mount/memory.max", "18446744073709551616\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   write_file("group mount/memory.max", "-1\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   write_file("group mount/memory.max", "100garbage\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(!hk_get_cgroup_memory_available("missing", "mountinfo", &available));
   write_file("cgroup", "0::/../outside\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   write_file("cgroup", "2:memory:/outside\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));

   const char *files[] = {"cgroup", "mountinfo", "group mount/memory.max",
      "group mount/memory.current", "group mount/parent/memory.max",
      "group mount/parent/memory.current", "group mount/parent/leaf/memory.max",
      "group mount/parent/leaf/memory.current"};
   for (unsigned i = 0; i < sizeof(files) / sizeof(files[0]); ++i)
      assert(!unlink(files[i]));
   assert(!rmdir("group mount/parent/leaf"));
   assert(!rmdir("group mount/parent"));
   assert(!rmdir("group mount"));
   assert(!chdir("/"));
   assert(!rmdir(temp));
   assert(check_null_guards() == 0);
   assert(check_octal_unescape_bounds() == 0);
   assert(check_counter_truncation() == 0);
   assert(check_mountinfo_separator() == 0);
   assert(check_cgroup_hierarchy_cache() == 0);
   assert(check_evictable_anon_memory() == 0);
   assert(check_swap_memory_budget() == 0);
   check_swap_physical_floor();
   assert(check_dynamic_swap_daemon() == 0);
   puts("PASS: cgroup memory headroom, swap/zram budget math, dynamic swap daemon, and malformed input");
   return 0;
}
