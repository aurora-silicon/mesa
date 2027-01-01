/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_memory_budget.h"
#include "util/macros.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/socket.h>
#include <sys/sysinfo.h>
#include <sys/un.h>
#endif

/* mountinfo escapes whitespace and backslashes with octal sequences. */
static bool
unescape(char *s)
{
   if (!s)
      return false;

   char *out = s;
   while (*s) {
      if (s[0] == '\\' && s[1] >= '0' && s[1] <= '7' &&
          s[2] >= '0' && s[2] <= '7' && s[3] >= '0' && s[3] <= '7') {
         const unsigned val = (unsigned)(s[1] - '0') * 64u +
                              (unsigned)(s[2] - '0') * 8u +
                              (unsigned)(s[3] - '0');
         if (val == 0 || val > 255u)
            return false;
         *out++ = (char)(unsigned char)val;
         s += 4;
      } else {
         *out++ = *s++;
      }
   }
   *out = 0;
   return true;
}

static bool
path_is_safe_absolute(const char *path)
{
   if (!path || path[0] != '/')
      return false;

   const size_t len = strlen(path);
   if (strstr(path, "/../") || !strcmp(path, "/..") ||
       (len >= 3 && !strcmp(path + len - 3, "/..")))
      return false;

   return true;
}

enum counter_state {
   COUNTER_INVALID,
   COUNTER_ABSENT,
   COUNTER_NUMBER,
   COUNTER_NUMBER_UNTERMINATED,
   COUNTER_UNLIMITED,
};

static enum counter_state
read_counter_state(const char *directory, const char *name, uint64_t *value)
{
   if (!directory || !name || !value)
      return COUNTER_INVALID;

#ifdef HK_MEMORY_BUDGET_TEST_READ_OBSERVER
   hk_memory_budget_test_observe_read(directory, name, true);
#endif

   char path[PATH_MAX];
   const int n = !strcmp(directory, "/")
                    ? snprintf(path, sizeof(path), "/%s", name)
                    : snprintf(path, sizeof(path), "%s/%s", directory, name);
   if (n < 0 || (size_t)n >= sizeof(path))
      return COUNTER_INVALID;

   FILE *file = fopen(path, "re");
   if (!file)
      return errno == ENOENT ? COUNTER_ABSENT : COUNTER_INVALID;

   char text[64];
   const size_t got = fread(text, 1, sizeof(text) - 1, file);
   const bool overflow =
      got == sizeof(text) - 1 && fgetc(file) != EOF;
   const bool io_err = ferror(file) != 0;
   fclose(file);
   if (io_err || overflow || got == 0 || memchr(text, '\0', got) != NULL)
      return COUNTER_INVALID;
   text[got] = 0;

   if (got == 4 && !memcmp(text, "max\n", 4))
      return COUNTER_UNLIMITED;
   if (text[0] < '0' || text[0] > '9')
      return COUNTER_INVALID;

   errno = 0;
   char *end = NULL;
   unsigned long long result = strtoull(text, &end, 10);
   if (errno || end == text)
      return COUNTER_INVALID;
   if (end != text + got && !(*end == '\n' && end + 1 == text + got))
      return COUNTER_INVALID;
   *value = (uint64_t)result;
   return end == text + got ? COUNTER_NUMBER_UNTERMINATED : COUNTER_NUMBER;
}

/* Preserve legacy raw-headroom parsing (including bare numeric files).
 * Reclaim credit always uses the stricter state reader instead. */
static bool
read_counter(const char *directory, const char *name, uint64_t *value)
{
   enum counter_state state = read_counter_state(directory, name, value);
   return state == COUNTER_NUMBER || state == COUNTER_NUMBER_UNTERMINATED;
}

static bool
read_strict_counter(const char *directory, const char *name, uint64_t *value)
{
   return read_counter_state(directory, name, value) == COUNTER_NUMBER;
}

static bool
build_hierarchy_path(const char *mount, const char *relative,
                     char path[PATH_MAX], size_t *root_len_out,
                     size_t *path_len_out)
{
   if (!mount || !relative || mount[0] != '/')
      return false;

   size_t root_len = strlen(mount);
   while (root_len > 1 && mount[root_len - 1] == '/')
      root_len--;
   if (root_len >= PATH_MAX)
      return false;

   const int n =
      (root_len == 1 && relative[0] == '/')
         ? snprintf(path, PATH_MAX, "%s", relative)
         : snprintf(path, PATH_MAX, "%.*s%s", (int)root_len, mount,
                    relative);
   if (n < 0 || (size_t)n >= PATH_MAX)
      return false;

   size_t path_len = (size_t)n;
   while (path_len > root_len && path[path_len - 1] == '/')
      path[--path_len] = 0;

   *root_len_out = root_len;
   *path_len_out = path_len;
   return true;
}

static bool
leaf_dir_exists(const char *mount, const char *relative)
{
   char path[PATH_MAX];
   size_t root_len, path_len;
   if (!build_hierarchy_path(mount, relative, path, &root_len, &path_len))
      return false;
   return access(path, F_OK) == 0;
}

/* Flat-keyed cgroup files are extensible; require known keys exactly once
 * and ignore unknown keys. Any malformed relevant data forfeits credit. */
static bool
read_named_counters(const char *directory, const char *name,
                    const char *const *keys, unsigned count,
                    unsigned required, uint64_t *values, unsigned *seen_out)
{
   if (!count || count >= sizeof(unsigned) * CHAR_BIT)
      return false;
   char path[PATH_MAX];
   const int n = snprintf(path, sizeof(path), "%s%s%s", directory,
                          !strcmp(directory, "/") ? "" : "/", name);
   if (n < 0 || (size_t)n >= sizeof(path))
      return false;
   FILE *file = fopen(path, "re");
   if (!file)
      return false;

   unsigned seen = 0;
   char *line = NULL;
   size_t capacity = 0;
   ssize_t got;
   while ((got = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)got) != NULL ||
          got == 0 || line[got - 1] != '\n')
         goto invalid;
      char *space = strchr(line, ' ');
      if (!space)
         goto invalid;
      *space = 0;
      for (unsigned i = 0; i < count; ++i) {
         if (strcmp(line, keys[i]))
            continue;
         if ((seen & (1u << i)) || space[1] < '0' || space[1] > '9')
            goto invalid;
         errno = 0;
         char *end;
         unsigned long long value = strtoull(space + 1, &end, 10);
         if (errno || end == space + 1 ||
             !(*end == '\n' && end + 1 == line + got))
            goto invalid;
         values[i] = value;
         seen |= 1u << i;
         break;
      }
   }
   if (ferror(file) || !feof(file) || (seen & required) != required)
      goto invalid;

   free(line);
   fclose(file);
   if (seen_out)
      *seen_out = seen;
#ifdef HK_MEMORY_BUDGET_TEST_READ_OBSERVER
   hk_memory_budget_test_observe_read(directory, name, false);
#endif
   return true;

invalid:
   free(line);
   fclose(file);
   return false;
}

/* memory.stat is hierarchical. A process may occupy a non-leaf cgroup
 * when domain controllers are disabled for descendants, and threaded
 * domains also account for their subtree. Only credit an unambiguous,
 * normal domain leaf with no live or dying descendant charges. */
static bool
normal_domain_leaf(const char *directory)
{
   char path[PATH_MAX];
   const int n = snprintf(path, sizeof(path), "%s%s%s", directory,
                          !strcmp(directory, "/") ? "" : "/", "cgroup.type");
   if (n < 0 || (size_t)n >= sizeof(path))
      return false;
   FILE *file = fopen(path, "re");
   if (!file)
      return false;
   char text[16];
   size_t got = fread(text, 1, sizeof(text), file);
   bool domain = !ferror(file) && feof(file) && got == 7 &&
                 !memcmp(text, "domain\n", 7);
   fclose(file);
   if (!domain)
      return false;

   const char *keys[] = {
      "nr_descendants", "nr_dying_descendants",
      "nr_subsys_memory", "nr_dying_subsys_memory",
   };
   uint64_t values[ARRAY_SIZE(keys)] = {0};
   unsigned seen;
   if (!read_named_counters(directory, "cgroup.stat", keys, ARRAY_SIZE(keys),
                            3u, values, &seen) || values[0] || values[1])
      return false;
   /* Kernel versions with subsystem counts expose both. If present, also
    * exclude a disabled memory controller and dying memory csses. */
   return !(seen & 12u) ||
          ((seen & 12u) == 12u && values[2] == 1 && values[3] == 0);
}

/* Estimate own clean inactive file pages, not a reclaim guarantee. Bracket
 * the hierarchical stat with leaf identity and charge samples; reject
 * inconsistent counters or any observed charge change. */
static uint64_t
inactive_file_credit(const char *directory, uint64_t *leaf_current)
{
   uint64_t before, after;
   if (!normal_domain_leaf(directory) ||
       !read_strict_counter(directory, "memory.current", &before))
      return 0;

   const char *keys[] = {
      "inactive_file", "file", "shmem", "file_dirty", "file_writeback",
      "file_mapped",
   };
   uint64_t values[ARRAY_SIZE(keys)] = {0};
   if (!read_named_counters(directory, "memory.stat", keys, ARRAY_SIZE(keys),
                            (1u << ARRAY_SIZE(keys)) - 1, values, NULL) ||
       !read_strict_counter(directory, "memory.current", &after) ||
       before != after || !normal_domain_leaf(directory))
      return 0;

   *leaf_current = before;
   if (values[1] > *leaf_current || values[0] > values[1] ||
       values[2] > values[1])
      return 0;

   /* Exclude dirty, writeback, mapped and shmem pages conservatively.
    * Subtract sequentially rather than summing potentially huge counters. */
   uint64_t credit = MIN2(values[0], values[1] - values[2]);
   for (unsigned i = 3; i < ARRAY_SIZE(keys); ++i)
      credit -= MIN2(credit, values[i]);
   return credit;
}

/* Ascend a resolved mount without escaping its root. */
static void
parent_path(char path[PATH_MAX], size_t root_len, size_t *path_len)
{
   char *slash = strrchr(path, '/');
   if (!slash || (size_t)(slash - path) < root_len) {
      path[root_len] = 0;
      *path_len = root_len;
   } else {
      *slash = 0;
      *path_len = (size_t)(slash - path);
   }
}

static bool
read_process_cgroup(const char *proc_cgroup, char group[PATH_MAX], bool strict)
{
   FILE *file = fopen(proc_cgroup, "re");
   if (!file)
      return false;
   group[0] = 0;
   char *line = NULL;
   size_t capacity = 0;
   ssize_t nread;
   bool invalid = false;
   while ((nread = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)nread) != NULL) {
         if (strict)
            invalid = true;
         continue;
      }
      if (strncmp(line, "0::/", 4))
         continue;
      size_t length = strcspn(line + 3, "\n");
      if (length >= PATH_MAX ||
          (strict && (group[0] || line[nread - 1] != '\n'))) {
         invalid = true;
         break;
      }
      memcpy(group, line + 3, length);
      group[length] = 0;
      if (!strict)
         break;
   }
   if (strict && (ferror(file) || !feof(file)))
      invalid = true;
   free(line);
   fclose(file);
   return !invalid && path_is_safe_absolute(group);
}

/* Only the real controller root omits memory.current, memory.max and
 * cgroup.type. A subtree mount or an unknown namespace boundary does not
 * establish all enclosing limits or protections, so no reclaim credit. */
/* The raw walk remains unbounded by this optional credit-only limit. */
#define HK_CGROUP_CREDIT_MAX_LEVELS 256u
struct cgroup_credit_sample {
   uint64_t max, current;
   enum counter_state max_state;
};

struct cgroup_credit_walk {
   unsigned count;
   struct cgroup_credit_sample samples[HK_CGROUP_CREDIT_MAX_LEVELS];
};

static bool
strict_hierarchy(const char *mount, const char *relative, bool root_mount,
                 uint64_t credit, uint64_t leaf_current,
                 struct cgroup_credit_walk *walk, uint64_t *available)
{
   if (!root_mount)
      return false;

   char path[PATH_MAX];
   size_t root_len, path_len;
   if (!build_hierarchy_path(mount, relative, path, &root_len, &path_len))
      return false;

   bool limited = false, leaf = true;
   unsigned index = 0;
   uint64_t remaining = UINT64_MAX, descendant = leaf_current;
   for (;;) {
      uint64_t max = 0, current, protect;
      enum counter_state mx = read_counter_state(path, "memory.max", &max);
      enum counter_state cur =
         read_counter_state(path, "memory.current", &current);
      if (path_len == root_len) {
         if (mx != COUNTER_ABSENT || cur != COUNTER_ABSENT ||
             read_counter_state(path, "cgroup.type", &protect) != COUNTER_ABSENT)
            return false;
         break;
      }
      if ((mx != COUNTER_NUMBER && mx != COUNTER_UNLIMITED) ||
          cur != COUNTER_NUMBER)
         return false;

      /* Even memory.low is treated as protected for admission. Missing or
       * malformed protection counters do not mean zero. */
      if (!read_strict_counter(path, "memory.min", &protect) || protect ||
          !read_strict_counter(path, "memory.low", &protect) || protect)
         return false;
      if (current < descendant || (credit && leaf && current != leaf_current))
         return false;
      descendant = current;
      if (index >= HK_CGROUP_CREDIT_MAX_LEVELS)
         return false;
      struct cgroup_credit_sample *sample = &walk->samples[index++];
      if (!credit) {
         *sample = (struct cgroup_credit_sample){max, current, mx};
      } else {
         if (index > walk->count || sample->max_state != mx ||
             (leaf && sample->current != leaf_current))
            return false;
         /* Bracket all enclosing limits across the stat sample. Sibling
          * reclaim must not enlarge the estimate while a new charge or
          * lowered limit must shrink it. */
         max = MIN2(max, sample->max);
         current = MAX2(current, sample->current);
      }
      leaf = false;
      if (mx == COUNTER_NUMBER) {
         current -= MIN2(current, credit);
         remaining = MIN2(remaining, current < max ? max - current : 0);
         limited = true;
      }
      parent_path(path, root_len, &path_len);
   }
   if (credit && index != walk->count)
      return false;
   if (!credit)
      walk->count = index;
   if (limited)
      *available = remaining;
   return limited;
}

static bool
available_in_hierarchy(const char *mount, const char *relative, bool root_mount,
                       const char *proc_cgroup, const char *expected_group,
                       bool allow_credit, bool *membership_changed,
                       uint64_t *raw_available,
                       uint64_t *available)
{
   if (!available)
      return false;

   char path[PATH_MAX];
   size_t root_len, path_len;
   if (!build_hierarchy_path(mount, relative, path, &root_len, &path_len))
      return false;

   /* Preserve the original raw path and its handling of missing counters.
    * Only positive credit is subject to the stricter full hierarchy walk. */
   bool limited = false;
   uint64_t remaining = UINT64_MAX;
   for (;;) {
      uint64_t max, current;
      if (read_counter(path, "memory.max", &max) &&
          read_counter(path, "memory.current", &current)) {
         remaining = MIN2(remaining, current < max ? max - current : 0);
         limited = true;
      }
      if (path_len <= root_len)
         break;
      parent_path(path, root_len, &path_len);
   }
   if (!limited)
      return false;
   *raw_available = *available = remaining;
   if (!allow_credit || *membership_changed)
      return true;

   /* Do not touch memory.stat or proc membership on unlimited, protected,
    * malformed or non-leaf hierarchies. Check all levels before rstat. */
   uint64_t strict_raw;
   struct cgroup_credit_walk walk;
   if (!strict_hierarchy(mount, relative, root_mount, 0, 0, &walk, &strict_raw) ||
       !build_hierarchy_path(mount, relative, path, &root_len, &path_len) ||
       !normal_domain_leaf(path))
      return true;

   char group[PATH_MAX];
   if (!read_process_cgroup(proc_cgroup, group, true))
      return true;
   if (strcmp(group, expected_group)) {
      *membership_changed = true;
      return true;
   }

   uint64_t leaf_current;
   uint64_t credit = inactive_file_credit(path, &leaf_current);
   if (!credit)
      return true;

   uint64_t credited, after;
   /* Sample the leaf again after ALL strict ancestor counters. If its charge
    * decreased (or increased), the accumulated credit can include pages
    * already reclaimed into an ancestor's free count. Discard it. Equal
    * total-size replacement remains inherently racy; this is an estimate. */
   if (!strict_hierarchy(mount, relative, root_mount, credit, leaf_current,
                         &walk, &credited) ||
       !read_strict_counter(path, "memory.current", &after) ||
       after != leaf_current || !normal_domain_leaf(path) ||
       !read_process_cgroup(proc_cgroup, group, true))
      return true;
   if (strcmp(group, expected_group)) {
      *membership_changed = true;
      return true;
   }

   if (credited > strict_raw && credited > *available)
      *available = credited;
   return true;
}

static int64_t
monotonic_time_ns(void)
{
   struct timespec ts;
   if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
      return 0;
   return (int64_t)ts.tv_sec * INT64_C(1000000000) + (int64_t)ts.tv_nsec;
}

static bool
get_cgroup_memory_available_cached_impl(struct hk_cgroup_memory_cache *cache,
                                        const char *proc_cgroup,
                                        const char *proc_mountinfo,
                                        int64_t now_ns,
                                        uint64_t *available,
                                        bool allow_credit)
{
   if (!proc_cgroup || !proc_mountinfo || !available)
      return false;

   /* Fast path: reuse resolved cgroup v2 mount/relative pairs within the
    * hierarchy TTL so raw callers skip re-parsing procfs. Reclaim-credit
    * candidates verify the live cgroup path, and either a changed path or
    * vanished cached leaf causes immediate re-resolution. */
   if (cache && cache->valid && !cache->overflow &&
       now_ns >= cache->resolved_ns &&
       now_ns - cache->resolved_ns < HK_CGROUP_HIERARCHY_CACHE_TTL_NS) {
      bool stale = false;
      bool limited = false, credited_any = false;
      uint64_t remaining = UINT64_MAX, raw_remaining = UINT64_MAX;
      for (unsigned i = 0; i < cache->count; i++) {
         if (!leaf_dir_exists(cache->entries[i].mount,
                              cache->entries[i].relative)) {
            stale = true;
            break;
         }
         uint64_t free_bytes, raw_bytes;
         bool membership_changed = false;
         if (available_in_hierarchy(cache->entries[i].mount,
                                    cache->entries[i].relative,
                                    cache->entries[i].root_mount,
                                    proc_cgroup, cache->group,
                                    allow_credit, &membership_changed,
                                    &raw_bytes,
                                    &free_bytes)) {
            remaining = MIN2(remaining, free_bytes);
            raw_remaining = MIN2(raw_remaining, raw_bytes);
            credited_any |= free_bytes > raw_bytes;
            limited = true;
         }
         if (membership_changed) {
            stale = true;
            break;
         }
      }
      if (!stale && credited_any) {
         char live_group[PATH_MAX];
         if (!read_process_cgroup(proc_cgroup, live_group, true))
            remaining = raw_remaining;
         else if (strcmp(live_group, cache->group))
            stale = true;
      }
      if (!stale) {
         if (limited)
            *available = remaining;
         return limited;
      }
      cache->valid = false;
   }

   if (cache) {
      cache->valid = false;
      cache->overflow = false;
      cache->count = 0;
   }

   char group[PATH_MAX] = {0};
   if (!read_process_cgroup(proc_cgroup, group, false))
      return false;
   if (cache)
      memcpy(cache->group, group, strlen(group) + 1);

   char *line = NULL;
   size_t capacity = 0;
   ssize_t nread;
   FILE *file = fopen(proc_mountinfo, "re");
   if (!file) {
      free(line);
      return false;
   }

   bool limited = false, membership_changed = false, credited_any = false;
   uint64_t remaining = UINT64_MAX, raw_remaining = UINT64_MAX;
   while ((nread = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)nread) != NULL)
         continue;

      char *save = NULL;
      char *root = NULL, *mount = NULL, *fstype = NULL;
      unsigned field = 0;
      bool saw_sep = false;
      for (char *token = strtok_r(line, " \n", &save); token;
           token = strtok_r(NULL, " \n", &save)) {
         ++field;
         if (field == 4) {
            root = token;
         } else if (field == 5) {
            mount = token;
         } else if (field >= 7) {
            if (!saw_sep) {
               if (!strcmp(token, "-"))
                  saw_sep = true;
            } else {
               fstype = token;
               break;
            }
         }
      }
      if (!root || !mount || !fstype || strcmp(fstype, "cgroup2") != 0)
         continue;
      if (!unescape(root) || !unescape(mount) ||
          !path_is_safe_absolute(root) || !path_is_safe_absolute(mount))
         continue;

      size_t root_len = strlen(root);
      while (root_len > 1 && root[root_len - 1] == '/')
         root[--root_len] = 0;

      const bool root_mount = !strcmp(root, "/");
      const char *relative;
      if (root_mount) {
         relative = group;
      } else if (!strncmp(group, root, root_len) &&
                 (group[root_len] == '/' || group[root_len] == 0)) {
         relative = group + root_len;
      } else {
         continue;
      }

      if (cache && !cache->overflow) {
         const size_t mount_len = strlen(mount);
         const size_t rel_len = strlen(relative);
         if (cache->count < HK_CGROUP_CACHE_MAX_MOUNTS &&
             mount_len < PATH_MAX && rel_len < PATH_MAX) {
            struct hk_cgroup_mount_entry *entry =
               &cache->entries[cache->count++];
            memcpy(entry->mount, mount, mount_len + 1);
            memcpy(entry->relative, relative, rel_len + 1);
            entry->root_mount = root_mount;
         } else {
            cache->overflow = true;
         }
      }

      uint64_t free_bytes, raw_bytes;
      if (available_in_hierarchy(mount, relative, root_mount,
                                 proc_cgroup, group, allow_credit,
                                 &membership_changed, &raw_bytes, &free_bytes)) {
         remaining = MIN2(remaining, free_bytes);
         raw_remaining = MIN2(raw_remaining, raw_bytes);
         credited_any |= free_bytes > raw_bytes;
         limited = true;
      }
   }
   free(line);
   fclose(file);

   /* Multiple mount entries can make their own credit decisions. Recheck
    * the group once more before returning any aggregate positive credit. */
   if (credited_any && !membership_changed) {
      char live_group[PATH_MAX];
      if (!read_process_cgroup(proc_cgroup, live_group, true))
         remaining = raw_remaining;
      else if (strcmp(live_group, group))
         membership_changed = true;
   }
   if (membership_changed) {
      /* The group changed during a fresh walk, too. Resolve raw headroom
       * against the current membership instead of returning an old path's
       * raw or credited result. The raw-only retry is bounded and keeps
       * legacy missing/unlimited semantics. */
      if (cache)
         cache->valid = false;
      return get_cgroup_memory_available_cached_impl(
         cache, proc_cgroup, proc_mountinfo, now_ns, available, false);
   }
   if (cache && !cache->overflow) {
      cache->resolved_ns = now_ns;
      cache->valid = true;
   }

   if (limited)
      *available = remaining;
   return limited;
}

bool
hk_get_cgroup_memory_available_cached(struct hk_cgroup_memory_cache *cache,
                                      const char *proc_cgroup,
                                      const char *proc_mountinfo,
                                      int64_t now_ns,
                                      uint64_t *available)
{
   return get_cgroup_memory_available_cached_impl(
      cache, proc_cgroup, proc_mountinfo, now_ns, available, true);
}

bool
hk_get_cgroup_memory_available(const char *proc_cgroup,
                               const char *proc_mountinfo,
                               uint64_t *available)
{
   if (!proc_cgroup || !proc_mountinfo || !available)
      return false;

   /* Only engage the process-wide hierarchy cache for the real procfs paths;
    * synthetic paths used by unit tests overwrite files in place and expect
    * stateless reads unless they opt into hk_get_cgroup_memory_available_cached. */
   if (!strcmp(proc_cgroup, "/proc/self/cgroup") &&
       !strcmp(proc_mountinfo, "/proc/self/mountinfo")) {
      static pthread_mutex_t cgroup_cache_lock = PTHREAD_MUTEX_INITIALIZER;
      static struct hk_cgroup_memory_cache cgroup_cache;
      const int64_t now_ns = monotonic_time_ns();
      pthread_mutex_lock(&cgroup_cache_lock);
      const bool ok = hk_get_cgroup_memory_available_cached(
         &cgroup_cache, proc_cgroup, proc_mountinfo, now_ns, available);
      pthread_mutex_unlock(&cgroup_cache_lock);
      return ok;
   }

   return hk_get_cgroup_memory_available_cached(NULL, proc_cgroup,
                                                proc_mountinfo, 0, available);
}

#ifdef __linux__
static uint64_t
sysinfo_bytes(uint64_t count, unsigned int mem_unit)
{
   const uint64_t unit = mem_unit ? mem_unit : 1;
   return count > UINT64_MAX / unit ? UINT64_MAX : count * unit;
}
#endif

bool
hk_get_total_swap_memory(uint64_t *swap_total)
{
   if (!swap_total)
      return false;

#ifdef __linux__
   struct sysinfo info;
   if (sysinfo(&info) != 0)
      return false;

   *swap_total = sysinfo_bytes(info.totalswap, info.mem_unit);
   return true;
#else
   return false;
#endif
}

bool
hk_get_free_memory(uint64_t *free_ram, uint64_t *swap_free)
{
   if (!free_ram || !swap_free)
      return false;

#ifdef __linux__
   struct sysinfo info;
   if (sysinfo(&info) != 0)
      return false;

   /* Linux exports these same counters as MemFree and SwapFree in meminfo. */
   *free_ram = sysinfo_bytes(info.freeram, info.mem_unit);
   *swap_free = sysinfo_bytes(info.freeswap, info.mem_unit);
   return true;
#else
   return false;
#endif
}

#ifdef __linux__
static bool
proc_net_unix_has_listener(const char *proc_net_unix, const char *socket_path)
{
   if (!proc_net_unix || !path_is_safe_absolute(socket_path))
      return false;

   FILE *file = fopen(proc_net_unix, "re");
   if (!file)
      return false;

   const size_t want_len = strlen(socket_path);
   bool found = false;
   char *line = NULL;
   size_t capacity = 0;
   ssize_t nread;
   while ((nread = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)nread) != NULL)
         continue;

      /* Linux net/unix/af_unix.c unix_seq_show():
       *   Num: RefCount Protocol Flags Type St Inode [Path]
       * Listening SOCK_STREAM sockets carry __SO_ACCEPTCON (0x00010000) in
       * Flags, Protocol == 00000000, Type == 0001 (SOCK_STREAM), and
       * St == 01 (SS_UNCONNECTED). */
      char *p = line;
      while (*p == ' ' || *p == '\t')
         p++;
      char *colon = strchr(p, ':');
      if (!colon || colon == p)
         continue;
      bool valid_num = true;
      for (const char *h = p; h < colon; h++) {
         const char c = *h;
         if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
               (c >= 'A' && c <= 'F'))) {
            valid_num = false;
            break;
         }
      }
      if (!valid_num)
         continue;
      p = colon + 1;

      unsigned long refcount, protocol, flags, type, state;
      unsigned long long inode;
      int consumed = 0;
      if (sscanf(p, " %lx %lx %lx %lx %lx %llu%n",
                 &refcount, &protocol, &flags, &type, &state,
                 &inode, &consumed) != 6)
         continue;

      if (consumed <= 0 || protocol != 0ul ||
          !(flags & 0x00010000ul) || type != 1ul || state != 1ul)
         continue;

      p += consumed;
      if (*p != ' ')
         continue;
      p++;

      size_t path_len = (size_t)nread - (size_t)(p - line);
      if (path_len > 0 && p[path_len - 1] == '\n')
         path_len--;
      if (path_len == want_len && memcmp(p, socket_path, want_len) == 0) {
         found = true;
         break;
      }
   }

   free(line);
   fclose(file);
   return found;
}
#endif

bool
hk_dynamic_swap_daemon_active(const char *socket_path,
                              const char *proc_net_unix)
{
#ifdef __linux__
   if (!path_is_safe_absolute(socket_path))
      return false;

   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   addr.sun_family = AF_UNIX;
   const size_t len = strlen(socket_path);
   if (len == 0 || len >= sizeof(addr.sun_path))
      return false;
   memcpy(addr.sun_path, socket_path, len + 1);

   const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
   if (fd >= 0) {
      int ret;
      do {
         ret = connect(fd, (const struct sockaddr *)&addr, sizeof(addr));
      } while (ret < 0 && errno == EINTR);
      const int err = ret == 0 ? 0 : errno;
      close(fd);

      if (ret == 0 || err == EINPROGRESS || err == EAGAIN)
         return true;

      /* The socket path is reachable in this mount namespace and the kernel
       * confirmed nobody is listening on it (stale socket or non-socket). */
      if (err == ECONNREFUSED || err == ENOTSOCK || err == EPROTOTYPE)
         return false;

      /* Fall back to /proc/net/unix only when the runtime path is hidden or
       * blocked by a mount/MAC sandbox. */
      if (err != ENOENT && err != ENOTDIR && err != EACCES && err != EPERM)
         return false;
   }

   return proc_net_unix_has_listener(proc_net_unix, socket_path);
#else
   (void)socket_path;
   (void)proc_net_unix;
   return false;
#endif
}

uint64_t
hk_memory_reserve_for_total(uint64_t total_ram)
{
   const uint64_t pct = total_ram / 50;
   return pct > HK_MEMORY_RESERVE_MIN ? pct : HK_MEMORY_RESERVE_MIN;
}

static uint64_t
two_thirds_u64(uint64_t x)
{
   return (x / 3) * 2 + ((x % 3) * 2) / 3;
}

/* Compute floor(a * b / d) without 64-bit overflow for 0 <= b <= d, d > 0. */
static uint64_t
mul_div_u64(uint64_t a, uint64_t b, uint64_t d)
{
#ifdef __SIZEOF_INT128__
   return (uint64_t)(((__uint128_t)a * b) / d);
#else
   const uint64_t q = a / d;
   const uint64_t r = a % d;
   uint64_t res = q * b;

   uint64_t rem = 0;
   uint64_t frac = 0;
   for (int bit = 63; bit >= 0; bit--) {
      frac <<= 1;
      if (rem >= d - rem) {
         rem -= (d - rem);
         frac += 1;
      } else {
         rem <<= 1;
      }
      if ((b >> bit) & 1u) {
         if (rem >= d - r) {
            rem -= (d - r);
            frac += 1;
         } else {
            rem += r;
         }
      }
   }
   return res + frac;
#endif
}

uint64_t
hk_effective_available_memory(uint64_t avail_ram, uint64_t free_ram,
                              uint64_t swap_free, uint64_t total_ram)
{
   const uint64_t reserve = hk_memory_reserve_for_total(total_ram);
   const uint64_t full_floor = reserve / HK_MEMORY_PHYSICAL_FLOOR_DIV;
   const uint64_t hard_floor = reserve / HK_MEMORY_PHYSICAL_HARD_FLOOR_DIV;

   /* When pinned shmem BOs leave little reclaimable memory, subtracting
    * kernel reserves can drive MemAvailable to zero despite free pages.
    * Use MemFree only for the taper so we never budget those reserves. */
   const uint64_t phys_floor_ram = MAX2(avail_ram, free_ram);
   if (swap_free == 0 || phys_floor_ram <= hard_floor)
      return avail_ram;

   uint64_t swap_credit = two_thirds_u64(swap_free);
   if (total_ram > 0) {
      const uint64_t occupied =
         total_ram > avail_ram ? total_ram - avail_ram : 0;
      const uint64_t max_credit = two_thirds_u64(occupied);
      if (swap_credit > max_credit)
         swap_credit = max_credit;
   }

   if (phys_floor_ram < full_floor) {
      /* Withhold (rem / span)^2 of the credit. Two mul_div_u64() steps
       * keep the taper monotonic without overflowing. */
      const uint64_t span = full_floor - hard_floor;
      const uint64_t rem = full_floor - phys_floor_ram;
      const uint64_t withheld =
         mul_div_u64(mul_div_u64(swap_credit, rem, span), rem, span);
      swap_credit -= withheld;
   }

   return avail_ram > UINT64_MAX - swap_credit ? UINT64_MAX
                                               : avail_ram + swap_credit;
}

bool
hk_system_memory_budget_allows(uint64_t alloc_size, uint64_t avail_ram,
                               uint64_t free_ram, uint64_t swap_free,
                               uint64_t total_ram)
{
   if (alloc_size < HK_MEMORY_CHECK_MIN)
      return true;

   const uint64_t reserve = hk_memory_reserve_for_total(total_ram);
   const uint64_t effective =
      hk_effective_available_memory(avail_ram, free_ram, swap_free, total_ram);
   return effective >= reserve && alloc_size <= effective - reserve;
}
