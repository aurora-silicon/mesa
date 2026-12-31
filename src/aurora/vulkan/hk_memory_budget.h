/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

/* Reserve max(1 GiB, 2% of RAM) of system memory for the kernel and desktop.
 * Refuse allocations of 1 MiB or more that would dip below this reserve.
 *
 * Single-client userspace swap-credit heuristic modeled on drm/aurora's
 * Ledger::swap_physical_floor() and Ledger::swap_credit():
 * - Hard physical MemAvailable floor: min(total_ram / 128, 256 MiB).
 *   When total_ram == 0 (unknown), hard_floor == 0, or MemAvailable <=
 *   hard_floor, withhold all swap credit (fail closed) so VK_EXT_memory_budget
 *   and userspace admission track the kernel's MemAvailable cutoff instead of
 *   overriding it with MemFree.
 * - Full-credit floor: 2 * hard_floor. Between hard_floor and full_floor,
 *   apply a continuous concave taper so budget pressure ramps monotonically
 *   ahead of the kernel cutoff.
 * - Swap credit ratio: at most 50% (1/2) of min(swap_free, evictable_anon,
 *   occupied_ram), matching drm/aurora's SWAP_CREDIT_DIV = 2 with
 *   evictable_anon = Active(anon) + Inactive(anon) minus self VmPin.
 *
 * Scope limitation: this is a single-client userspace heuristic, NOT a
 * conservative multi-client lower bound or complete kernel admission parity.
 * /proc/self/status VmPin only accounts for the calling process's pinned pages
 * and cannot observe other clients' DMA-pinned GEM_USERPTR reservations or the
 * kernel's shared device ledger. The kernel GEM admission path remains the
 * authoritative gate across clients.
 */
#define HK_MEMORY_RESERVE_MIN        (UINT64_C(1) << 30)
#define HK_MEMORY_CHECK_MIN          (UINT64_C(1) << 20)
#define HK_MEMORY_SWAP_FLOOR_RAM_DIV 128u
#define HK_MEMORY_SWAP_FLOOR_MAX     (UINT64_C(256) << 20)
#define HK_MEMORY_SWAP_TAPER_MULT    2u
#define HK_MEMORY_SWAP_CREDIT_DIV    2u

/* Runtime status socket exposed while aurora-pagerd.service is active, and
 * Linux's Unix-domain socket table used as a fallback when a mount-namespaced
 * sandbox hides /run/aurora-pagerd. */
#define HK_DYNAMIC_SWAP_SOCKET_PATH "/run/aurora-pagerd/status.sock"
#define HK_PROC_NET_UNIX_PATH       "/proc/net/unix"

/* Cache resolved cgroup v2 hierarchy mounts for 1 s so frequent budget
 * queries skip re-parsing /proc/self/cgroup and /proc/self/mountinfo
 * (kernel show_mountinfo) while still reading live memory.max /
 * memory.current counters.
 */
#define HK_CGROUP_HIERARCHY_CACHE_TTL_NS (INT64_C(1000) * 1000 * 1000)
#define HK_CGROUP_CACHE_MAX_MOUNTS       4u

struct hk_cgroup_mount_entry {
   char mount[PATH_MAX];
   char relative[PATH_MAX];
};

struct hk_cgroup_memory_cache {
   bool valid;
   bool overflow;
   int64_t resolved_ns;
   unsigned count;
   struct hk_cgroup_mount_entry entries[HK_CGROUP_CACHE_MAX_MOUNTS];
};

/* Return the smallest remaining hard memory limit in the calling process's
 * cgroup v2 ancestry. The proc paths are arguments so host tests can use a
 * synthetic hierarchy without changing the host's cgroups. */
bool hk_get_cgroup_memory_available(const char *proc_cgroup,
                                  const char *proc_mountinfo,
                                  uint64_t *available);

/* Like hk_get_cgroup_memory_available(), using caller-owned hierarchy cache
 * state and an explicit monotonic timestamp now_ns (in nanoseconds). */
bool hk_get_cgroup_memory_available_cached(struct hk_cgroup_memory_cache *cache,
                                           const char *proc_cgroup,
                                           const char *proc_mountinfo,
                                           int64_t now_ns,
                                           uint64_t *available);

/* Query SwapTotal or a single sample of MemFree and SwapFree, in bytes. */
bool hk_get_total_swap_memory(uint64_t *swap_total);
bool hk_get_free_memory(uint64_t *free_ram, uint64_t *swap_free);

/* Query evictable anonymous memory in bytes:
 *   saturating_sub(Active(anon) + Inactive(anon), self VmPin)
 * parsed from proc_meminfo (e.g. "/proc/meminfo") and optional proc_status
 * (e.g. "/proc/self/status"; pass NULL to skip VmPin subtraction).
 *
 * Matches drm/aurora's NR_ACTIVE_ANON + NR_INACTIVE_ANON ledger input (which
 * excludes Unevictable / Mlocked / pinned GPU shmem BOs) minus this process's
 * own VmPin pages. Fails closed (returns false without mutating output) if
 * proc_meminfo is unreadable, malformed, or missing Active(anon)/Inactive(anon),
 * or if proc_status is non-NULL and unreadable, malformed, or missing VmPin.
 *
 * Note: /proc/self/status VmPin accounts only for this process's pinned pages;
 * DMA-pinned GEM_USERPTR reservations held by other processes on the device
 * ledger remain invisible to userspace and are enforced by the kernel. */
bool hk_get_evictable_anon_memory(const char *proc_meminfo,
                                  const char *proc_status,
                                  uint64_t *evictable_anon);

/* Return whether a dynamic on-demand swap daemon (such as aurora-pagerd) is
 * actively listening on socket_path, falling back to proc_net_unix when
 * socket_path is hidden or blocked inside a sandbox. The paths are arguments
 * so host unit tests can exercise live/stale sockets and synthetic socket
 * tables without touching /run. */
bool hk_dynamic_swap_daemon_active(const char *socket_path,
                                   const char *proc_net_unix);

/* Compute the free-memory reserve max(1 GiB, 2% of RAM) for total_ram bytes. */
uint64_t hk_memory_reserve_for_total(uint64_t total_ram);

/* Compute the hard physical MemAvailable floor below which swap credit is
 * withheld: min(total_ram / 128, 256 MiB), matching drm/aurora's
 * Ledger::swap_physical_floor(). Returns 0 when total_ram < 128. */
uint64_t hk_memory_swap_hard_floor_for_total(uint64_t total_ram);

/* Compute the physical MemAvailable level at which full swap credit applies
 * (2 * hk_memory_swap_hard_floor_for_total(total_ram)). */
uint64_t hk_memory_swap_full_floor_for_total(uint64_t total_ram);

/* Compute effective available memory for UMA GPU budgeting and admission.
 * Add at most half (50%) of min(swap_free, evictable_anon, occupied_ram) to
 * MemAvailable, smoothly tapering credit to zero between full_floor and
 * hard_floor based strictly on MemAvailable. Fails closed with zero swap
 * credit when total_ram == 0, hard_floor == 0, swap_free == 0,
 * evictable_anon == 0, or avail_ram <= hard_floor. free_ram is ignored because
 * drm/aurora gates swap_credit() on si_mem_available() alone. */
uint64_t hk_effective_available_memory(uint64_t avail_ram, uint64_t free_ram,
                                       uint64_t swap_free,
                                       uint64_t evictable_anon,
                                       uint64_t total_ram);

/* Pure admission helper for hk_system_memory_fits(): returns whether a new
 * GPU allocation of alloc_size bytes fits while keeping the reserve margin. */
bool hk_system_memory_budget_allows(uint64_t alloc_size, uint64_t avail_ram,
                                    uint64_t free_ram, uint64_t swap_free,
                                    uint64_t evictable_anon,
                                    uint64_t total_ram);
