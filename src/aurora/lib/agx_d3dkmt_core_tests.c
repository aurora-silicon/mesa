/*
 * Copyright 2026 the Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Host tests for agx_d3dkmt_core.c. Never built by meson; compiled and run
 * natively (macOS/Linux, no Windows, no GPU, no miniport) by
 * gpu/honeykrisp-port/tests/run-host-tests.sh.
 *
 * These cover exactly the four places where an AGX concept and a WDDM concept
 * do not line up, because those are the places a wrong answer is silent:
 * handle spaces, VM_BIND expansion, binary-syncobj epochs, and absolute ->
 * relative timeout conversion. Everything else in the winsys is a D3DKMT call
 * whose behaviour cannot be known until the miniport exists.
 */

#include "agx_d3dkmt_core.h"
#include "agx_primary_write.h"

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

static int failures;
static int checks;

#define CHECK(cond)                                                            \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

#define CHECK_EQ(a, b)                                                         \
   do {                                                                        \
      checks++;                                                                \
      uint64_t _a = (uint64_t)(a), _b = (uint64_t)(b);                         \
      if (_a != _b) {                                                          \
         fprintf(stderr,                                                       \
                 "FAIL %s:%d: %s == %s (%" PRIu64 " vs %" PRIu64 ")\n",        \
                 __FILE__, __LINE__, #a, #b, _a, _b);                          \
         failures++;                                                           \
      }                                                                        \
   } while (0)

/* ------------------------------------------------------------------------ */
static void
test_handle_pool_is_dense(void)
{
   struct agx_d3dkmt_handle_pool pool;
   agx_d3dkmt_pool_init(&pool);

   /* D3DKMT handles are large and sparse: dxgkrnl packs a table index and an
    * instance counter into one UINT. Feed the pool values shaped like real
    * ones and require that the dense handles it returns stay small, because
    * agx_device.c:835 / agx_bo.c:245 iterate 0..max_handle and
    * agx_lookup_bo() ALLOCATES a sparse-array node for every index. */
   static const agx_kmt_handle kmt[] = {
      0x40000001u, 0x40000002u, 0x80001234u, 0xC0FFEE01u, 0x7FFFFFF0u,
   };
   uint32_t dense[5];

   for (unsigned i = 0; i < 5; ++i) {
      dense[i] = agx_d3dkmt_pool_alloc(&pool, kmt[i]);
      CHECK(dense[i] != 0);
      CHECK(dense[i] <= 5);
      CHECK_EQ(agx_d3dkmt_pool_get(&pool, dense[i]), kmt[i]);
   }

   /* Handle 0 must never be handed out: agx_bo_bind() uses it as "no BO". */
   for (unsigned i = 0; i < 5; ++i)
      CHECK(dense[i] != 0);
   CHECK_EQ(agx_d3dkmt_pool_get(&pool, 0), 0);

   /* Release returns the D3DKMT handle, which is what ops.bo_free() needs
    * AFTER agx_bo_free() has already zeroed struct agx_bo. */
   CHECK_EQ(agx_d3dkmt_pool_release(&pool, dense[2]), 0x80001234u);
   CHECK_EQ(agx_d3dkmt_pool_get(&pool, dense[2]), 0);
   CHECK_EQ(agx_d3dkmt_pool_release(&pool, dense[2]), 0);

   /* And the dense handle is reused, so max_handle tracks live BOs. */
   uint32_t again = agx_d3dkmt_pool_alloc(&pool, 0xAAAAAAAAu);
   CHECK_EQ(again, dense[2]);
   CHECK_EQ(agx_d3dkmt_pool_get(&pool, again), 0xAAAAAAAAu);

   /* A zero D3DKMT handle is not a valid allocation. */
   CHECK_EQ(agx_d3dkmt_pool_alloc(&pool, 0), 0);

   /* Resource/global-handle identity survives agx_bo's memset and is returned
    * atomically with the allocation owner. KMT is explicitly non-owning: it
    * is metadata, while hResource is the object DestroyAllocation2 closes. */
   struct agx_d3dkmt_allocation_record shared = {
      .allocation = 0x4000abcdu,
      .resource = 0x5000abcdu,
      .global_share = 0x6000abcdu,
      .external_type = AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT,
   };
   uint32_t shared_dense = agx_d3dkmt_pool_alloc_record(&pool, &shared);
   CHECK(shared_dense != 0);
   struct agx_d3dkmt_allocation_record got;
   CHECK(agx_d3dkmt_pool_get_record(&pool, shared_dense, &got));
   CHECK_EQ(got.allocation, shared.allocation);
   CHECK_EQ(got.resource, shared.resource);
   CHECK_EQ(got.global_share, shared.global_share);
   CHECK_EQ(got.external_type, shared.external_type);
   memset(&got, 0, sizeof(got));
   CHECK(agx_d3dkmt_pool_release_record(&pool, shared_dense, &got));
   CHECK_EQ(got.resource, shared.resource);
   CHECK(!agx_d3dkmt_pool_get_record(&pool, shared_dense, &got));

   shared.resource = 0;
   CHECK_EQ(agx_d3dkmt_pool_alloc_record(&pool, &shared), 0);
   shared.resource = 0x5000abcdu;
   shared.global_share = 0;
   CHECK_EQ(agx_d3dkmt_pool_alloc_record(&pool, &shared), 0);

   /* A tagged local import borrows a process-local allocation. It has no
    * resource/global-share owner in this winsys and must preserve that
    * lifetime bit through the dense-handle pool. */
   const uintptr_t tagged =
      (uintptr_t)(AGX_D3DKMT_LOCAL_ALLOCATION_TAG | UINT64_C(0x40001234));
   CHECK(agx_d3dkmt_is_local_allocation_handle(tagged));
   CHECK_EQ(agx_d3dkmt_local_allocation_handle(tagged), 0x40001234u);
   CHECK(!agx_d3dkmt_is_local_allocation_handle(0x40001234u));
   CHECK_EQ(agx_d3dkmt_local_allocation_handle(
               (uintptr_t)AGX_D3DKMT_LOCAL_ALLOCATION_TAG), 0);

   struct agx_d3dkmt_allocation_record borrowed = {
      .allocation = agx_d3dkmt_local_allocation_handle(tagged),
      .external_type = AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT,
      .borrowed = true,
   };
   uint32_t borrowed_dense = agx_d3dkmt_pool_alloc_record(&pool, &borrowed);
   CHECK(borrowed_dense != 0);
   memset(&got, 0, sizeof(got));
   CHECK(agx_d3dkmt_pool_release_record(&pool, borrowed_dense, &got));
   CHECK_EQ(got.allocation, borrowed.allocation);
   CHECK_EQ(got.external_type, borrowed.external_type);
   CHECK(got.borrowed);

   borrowed.resource = 1;
   CHECK_EQ(agx_d3dkmt_pool_alloc_record(&pool, &borrowed), 0);
   borrowed.resource = 0;
   borrowed.global_share = 1;
   CHECK_EQ(agx_d3dkmt_pool_alloc_record(&pool, &borrowed), 0);
   borrowed.global_share = 0;
   borrowed.external_type = AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32;
   CHECK_EQ(agx_d3dkmt_pool_alloc_record(&pool, &borrowed), 0);

   /* Churn: 4000 create/destroy cycles must not grow the dense space. */
   for (unsigned i = 0; i < 4000; ++i) {
      uint32_t h = agx_d3dkmt_pool_alloc(&pool, 0x40000000u + i);
      CHECK(h <= 6);
      CHECK_EQ(agx_d3dkmt_pool_release(&pool, h), 0x40000000u + i);
   }

   agx_d3dkmt_pool_finish(&pool);
}

static void
test_cpu_visible_executable_flags(void)
{
   CHECK_EQ(agx_d3dkmt_cpu_visible_flags(0), 0);
   CHECK_EQ(agx_d3dkmt_cpu_visible_flags(AGX_D3DKMT_BO_WRITEBACK),
            AGX_D3DKMT_BO_WRITEBACK);
   CHECK_EQ(agx_d3dkmt_cpu_visible_flags(AGX_D3DKMT_BO_EXEC),
            AGX_D3DKMT_BO_EXEC | AGX_D3DKMT_BO_WRITEBACK);
   CHECK_EQ(agx_d3dkmt_cpu_visible_flags(AGX_D3DKMT_BO_EXEC |
                                         AGX_D3DKMT_BO_LOW_VA),
            AGX_D3DKMT_BO_EXEC | AGX_D3DKMT_BO_LOW_VA |
               AGX_D3DKMT_BO_WRITEBACK);
}

/* ------------------------------------------------------------------------ */
static void
test_bind_plain(void)
{
   struct agx_d3dkmt_policy policy = agx_d3dkmt_policy_default();
   struct agx_kmt_updategpuva_op ops[8];
   uint32_t n = 0;

   struct agx_d3dkmt_bind rw = {
      .flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE,
      .kmt_handle = 0x40000007u,
      .offset = AGX_D3DKMT_PAGE_SIZE,
      .range = 4 * AGX_D3DKMT_PAGE_SIZE,
      .addr = 0x1000000000ull,
   };

   CHECK_EQ(agx_d3dkmt_translate_binds(&rw, 1, &policy, ops, 8, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(n, 1);
   CHECK_EQ(ops[0].OperationType, AGX_KMT_UPDATEGPUVA_MAP_PROTECT);
   CHECK_EQ(ops[0].MapProtect.BaseAddress, 0x1000000000ull);
   CHECK_EQ(ops[0].MapProtect.SizeInBytes, 4 * AGX_D3DKMT_PAGE_SIZE);
   CHECK_EQ(ops[0].MapProtect.hAllocation, 0x40000007u);
   CHECK_EQ(ops[0].MapProtect.AllocationOffsetInBytes, AGX_D3DKMT_PAGE_SIZE);
   CHECK_EQ(ops[0].MapProtect.AllocationSizeInBytes, 4 * AGX_D3DKMT_PAGE_SIZE);
   CHECK(ops[0].MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE);
   /* Execute is NOT unconditional: it is derived from the USC window, which
    * this policy does not have (CONTRACT.md SS3.3, SS4.7). */
   CHECK(!(ops[0].MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_EXECUTE));
   CHECK_EQ(ops[0].MapProtect.DriverProtection, 0);

   /* READ without WRITE is read-only: WDDM has no Read bit, so the absence
    * of Write is the whole encoding. */
   struct agx_d3dkmt_bind ro = rw;
   ro.flags = AGX_D3DKMT_BIND_READ;
   CHECK_EQ(agx_d3dkmt_translate_binds(&ro, 1, &policy, ops, 8, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(n, 1);
   CHECK(!(ops[0].MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE));
}

static void
test_bind_unbind(void)
{
   struct agx_d3dkmt_policy policy = agx_d3dkmt_policy_default();
   struct agx_kmt_updategpuva_op ops[4];
   uint32_t n = 0;

   /* UNBIND carries no handle (asahi_drm.h: "@handle: GEM object to bind
    * (except for UNBIND)"), so a zero handle must be accepted here and
    * rejected everywhere else. */
   struct agx_d3dkmt_bind unbind = {
      .flags = AGX_D3DKMT_BIND_UNBIND,
      .kmt_handle = 0,
      .range = 2 * AGX_D3DKMT_PAGE_SIZE,
      .addr = 0x1800000000ull,
   };

   CHECK_EQ(agx_d3dkmt_translate_binds(&unbind, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(n, 1);
   CHECK_EQ(ops[0].OperationType, AGX_KMT_UPDATEGPUVA_UNMAP);
   CHECK_EQ(ops[0].Unmap.BaseAddress, 0x1800000000ull);
   CHECK_EQ(ops[0].Unmap.SizeInBytes, 2 * AGX_D3DKMT_PAGE_SIZE);
   CHECK_EQ(ops[0].Unmap.Protection.Value, AGX_KMT_GPUVA_PROT_NOACCESS);

   struct agx_d3dkmt_bind no_handle = {
      .flags = AGX_D3DKMT_BIND_READ,
      .kmt_handle = 0,
      .range = AGX_D3DKMT_PAGE_SIZE,
      .addr = 0x1800000000ull,
   };
   CHECK_EQ(agx_d3dkmt_translate_binds(&no_handle, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_ERR_INVAL);
}

static void
test_bind_alignment_is_rejected(void)
{
   struct agx_d3dkmt_policy policy = agx_d3dkmt_policy_default();
   struct agx_kmt_updategpuva_op ops[4];
   uint32_t n = 0;

   struct agx_d3dkmt_bind base = {
      .flags = AGX_D3DKMT_BIND_READ,
      .kmt_handle = 1,
      .offset = 0,
      .range = AGX_D3DKMT_PAGE_SIZE,
      .addr = 0x1400000000ull,
   };

   struct agx_d3dkmt_bind bad;

   bad = base;
   bad.range = 0;
   CHECK_EQ(agx_d3dkmt_translate_binds(&bad, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_ERR_INVAL);

   bad = base;
   bad.range = 4096; /* 4 KiB is a WDDM page, not an AGX page */
   CHECK_EQ(agx_d3dkmt_translate_binds(&bad, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_ERR_INVAL);

   bad = base;
   bad.addr = base.addr + 4096;
   CHECK_EQ(agx_d3dkmt_translate_binds(&bad, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_ERR_INVAL);

   bad = base;
   bad.offset = 4096;
   CHECK_EQ(agx_d3dkmt_translate_binds(&bad, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_ERR_INVAL);
}

static void
test_bind_single_page_is_one_op(void)
{
   struct agx_d3dkmt_policy policy = agx_d3dkmt_policy_default();
   struct agx_kmt_updategpuva_op ops[4];
   uint32_t n = 0;

   /*
    * CONTRACT.md SS4.7: BIND_SINGLE_PAGE is a DriverProtection bit, so a
    * 1 GiB sparse scratch bind (hk_bind_scratch(), hk_buffer.c:81-99) is ONE
    * page-table operation. Getting this wrong is not a correctness bug but a
    * 65536x one, so it is worth a test.
    */
   struct agx_d3dkmt_bind sp = {
      .flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE |
               AGX_D3DKMT_BIND_SINGLE_PAGE,
      .kmt_handle = 0x40000009u,
      .offset = 2 * AGXW_PAGE_SIZE,
      .range = 1ull << 30,
      .addr = 0x1000000000ull,
   };

   CHECK_EQ(agx_d3dkmt_translate_binds(&sp, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(n, 1);
   CHECK_EQ(ops[0].OperationType, AGX_KMT_UPDATEGPUVA_MAP_PROTECT);
   CHECK_EQ(ops[0].MapProtect.BaseAddress, sp.addr);
   CHECK_EQ(ops[0].MapProtect.SizeInBytes, 1ull << 30);
   /* The aliased source is a single page at `offset`, not the whole range. */
   CHECK_EQ(ops[0].MapProtect.AllocationOffsetInBytes, 2 * AGXW_PAGE_SIZE);
   CHECK_EQ(ops[0].MapProtect.AllocationSizeInBytes, AGXW_PAGE_SIZE);
   CHECK(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_SINGLE_PAGE);

   /* And a plain bind must NOT set it. */
   sp.flags &= ~(uint32_t)AGX_D3DKMT_BIND_SINGLE_PAGE;
   sp.range = 4 * AGXW_PAGE_SIZE;
   CHECK_EQ(agx_d3dkmt_translate_binds(&sp, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK(!(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_SINGLE_PAGE));
   CHECK_EQ(ops[0].MapProtect.AllocationSizeInBytes, 4 * AGXW_PAGE_SIZE);
}

static void
test_bind_write_only_and_usc(void)
{
   struct agx_d3dkmt_policy policy = agx_d3dkmt_policy_default();
   struct agx_kmt_updategpuva_op ops[4];
   uint32_t n = 0;

   policy.usc_base = 0x100000000ull; /* 4 GiB */
   policy.usc_size = 0x100000000ull; /* 4 GiB window */

   /* Write without read: WDDM has no encoding, so it rides in
    * DriverProtection (CONTRACT.md SS4.7). */
   struct agx_d3dkmt_bind wo = {
      .flags = AGX_D3DKMT_BIND_WRITE,
      .kmt_handle = 5,
      .range = AGXW_PAGE_SIZE,
      .addr = 0x1000000000ull,
   };
   CHECK_EQ(agx_d3dkmt_translate_binds(&wo, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK(ops[0].MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE);
   CHECK(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_WRITE_ONLY);
   /* Not in the USC window: no Execute. */
   CHECK(!(ops[0].MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_EXECUTE));
   CHECK(!(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_USC));

   /* Read+write is not write-only. */
   wo.flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE;
   CHECK_EQ(agx_d3dkmt_translate_binds(&wo, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK(!(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_WRITE_ONLY));

   /*
    * Inside the USC window the bind becomes executable. This is the whole of
    * AGX_BO_EXEC's expression under the contract: a bind op carries no
    * execute bit, so the address is the only signal (CONTRACT.md SS3.3).
    */
   struct agx_d3dkmt_bind usc = {
      .flags = AGX_D3DKMT_BIND_READ,
      .kmt_handle = 6,
      .range = 2 * AGXW_PAGE_SIZE,
      .addr = policy.usc_base,
   };
   CHECK_EQ(agx_d3dkmt_translate_binds(&usc, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK(ops[0].MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_EXECUTE);
   CHECK(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_USC);

   /* A generic RW BO becomes RX after placement in the USC VA window. */
   usc.flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE;
   CHECK_EQ(agx_d3dkmt_translate_binds(&usc, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK(ops[0].MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_EXECUTE);
   CHECK(!(ops[0].MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE));
   CHECK(!(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_WRITE_ONLY));
   usc.flags = AGX_D3DKMT_BIND_READ;

   /* Last page of the window is still inside it. */
   usc.addr = policy.usc_base + policy.usc_size - AGXW_PAGE_SIZE;
   usc.range = AGXW_PAGE_SIZE;
   CHECK_EQ(agx_d3dkmt_translate_binds(&usc, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_USC);

   /* One page past it is not, and a range straddling the end is not. */
   usc.addr = policy.usc_base + policy.usc_size;
   CHECK_EQ(agx_d3dkmt_translate_binds(&usc, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK(!(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_USC));

   usc.addr = policy.usc_base + policy.usc_size - AGXW_PAGE_SIZE;
   usc.range = 2 * AGXW_PAGE_SIZE;
   CHECK_EQ(agx_d3dkmt_translate_binds(&usc, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);
   CHECK(!(ops[0].MapProtect.DriverProtection & AGXW_VAPROT_USC));
}

static void
test_conservative_write_set_excludes_usc(void)
{
   struct agx_d3dkmt_policy policy = agx_d3dkmt_policy_default();
   CHECK_EQ(agxw_va_layout_from_params(15u, AGXW_VM_USER_START,
                                       AGXW_J813_VA_LIMIT, AGXW_PAGE_SIZE,
                                       &policy.layout),
            0);
   policy.usc_base = UINT64_C(0x10000000000);
   policy.usc_size = UINT64_C(0x10000000000);

   const uint64_t main_va = UINT64_C(0x20000000000);
   const uint64_t lazy_twin_usc_va = UINT64_C(0x100fd190000);
   const uint64_t vdir_hole_va = UINT64_C(0x10040000000);
   const uint64_t bo_size = 0x20000; /* 128 KiB (HK_CMD_BO_SIZE) */

   /* Range predicate matches translate_binds() W^X classification, including
    * the writable 32 MiB Gen1 RT vertex directory hole. */
   CHECK(agx_d3dkmt_range_in_usc(&policy, lazy_twin_usc_va, bo_size));
   CHECK(!agx_d3dkmt_range_in_usc(&policy, lazy_twin_usc_va, 0));
   CHECK(!agx_d3dkmt_range_in_usc(&policy, vdir_hole_va, 0x2000000));
   CHECK(agx_d3dkmt_range_in_usc(&policy, vdir_hole_va + 0x2000000,
                                 AGXW_PAGE_SIZE));
   CHECK(!agx_d3dkmt_range_in_usc(&policy, main_va, bo_size));
   CHECK(!agx_d3dkmt_range_in_usc(NULL, lazy_twin_usc_va, bo_size));

   /* Cross-check: translate_binds() strips PROT_WRITE on lazy_twin_usc_va, so
    * a generic RW AGX_BO_LOW_VA BO without READONLY/EXEC must be excluded from
    * conservative write sets to avoid KMD STATUS_ACCESS_DENIED. */
   struct agx_d3dkmt_bind b = {
      .flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE,
      .kmt_handle = 7,
      .range = bo_size,
      .addr = lazy_twin_usc_va,
   };
   struct agx_kmt_updategpuva_op op;
   uint32_t n = 0;
   CHECK_EQ(agx_d3dkmt_translate_binds(&b, 1, &policy, &op, 1, &n),
            AGX_D3DKMT_OK);
   CHECK(!(op.MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE));
   CHECK(!agx_d3dkmt_bo_is_conservative_writable(
      &policy, AGX_D3DKMT_BO_LOW_VA, true, lazy_twin_usc_va, bo_size));
   CHECK(!agx_d3dkmt_bo_is_conservative_writable(
      &policy, AGX_D3DKMT_BO_LOW_VA | AGX_D3DKMT_BO_WRITEBACK, true,
      lazy_twin_usc_va, bo_size));

   /* Gen1 RT vertex directory hole stays GPU-writable in translate_binds() and
    * remains eligible if mapped RW. */
   b.addr = vdir_hole_va;
   CHECK_EQ(agx_d3dkmt_translate_binds(&b, 1, &policy, &op, 1, &n),
            AGX_D3DKMT_OK);
   CHECK(op.MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE);
   CHECK(agx_d3dkmt_bo_is_conservative_writable(&policy, 0, true, vdir_hole_va,
                                                bo_size));

   /* Main-heap BO eligibility: mapped or shared/shareable/external-mapped only,
    * and never PRIMARY/NO_CPU_MAP/READONLY/EXEC/EXPLICIT_CPU_SYNC/
    * NO_CONSERVATIVE_WRITE. */
   CHECK(agx_d3dkmt_bo_is_conservative_writable(&policy, 0, true, main_va,
                                                bo_size));
   CHECK(!agx_d3dkmt_bo_is_conservative_writable(&policy, 0, false, main_va,
                                                 bo_size));
   CHECK(agx_d3dkmt_bo_is_conservative_writable(
      &policy, AGX_D3DKMT_BO_SHARED, false, main_va, bo_size));
   CHECK(agx_d3dkmt_bo_is_conservative_writable(
      &policy, AGX_D3DKMT_BO_SHAREABLE, false, main_va, bo_size));
   CHECK(agx_d3dkmt_bo_is_conservative_writable(
      &policy, AGX_D3DKMT_BO_EXTERNAL_CPU_MAP, false, main_va, bo_size));

   static const uint32_t excluded_flags[] = {
      AGX_D3DKMT_BO_PRIMARY,
      AGX_D3DKMT_BO_NO_CPU_MAP,
      AGX_D3DKMT_BO_READONLY,
      AGX_D3DKMT_BO_EXEC,
      AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC,
      AGX_D3DKMT_BO_NO_CONSERVATIVE_WRITE,
   };
   for (unsigned i = 0; i < sizeof(excluded_flags) / sizeof(excluded_flags[0]);
        ++i) {
      CHECK(!agx_d3dkmt_bo_is_conservative_writable(
         &policy, excluded_flags[i], true, main_va, bo_size));
   }
   CHECK(!agx_d3dkmt_bo_is_conservative_writable(NULL, 0, true, main_va,
                                                 bo_size));
   CHECK(!agx_d3dkmt_bo_is_conservative_writable(&policy, 0, true, main_va, 0));
}

static void
test_production_bind_policy_guard(void)
{
   struct agx_d3dkmt_policy runtime = agx_d3dkmt_policy_default();
   struct agx_d3dkmt_policy immutable;
   struct agx_kmt_updategpuva_op op;
   uint32_t n = 0;

   runtime.usc_base = AGX_D3DKMT_USC_MIN_BASE;
   runtime.usc_size = AGX_D3DKMT_USC_SIZE;
   CHECK_EQ(agx_d3dkmt_bind_policy(runtime.usc_base, AGX_D3DKMT_USC_SIZE,
                                   &runtime, &immutable),
            AGX_D3DKMT_OK);
   CHECK_EQ(immutable.usc_base, AGX_D3DKMT_USC_MIN_BASE);
   CHECK_EQ(immutable.usc_size, AGX_D3DKMT_USC_SIZE);

   /* This is the exact production zero-page envelope after Windows pads the
    * native 16 KiB request to one 64 KiB VidMm page. */
   struct agx_d3dkmt_bind zero = {
      .flags = AGX_D3DKMT_BIND_READ,
      .kmt_handle = 7,
      .range = AGX_D3DKMT_RESERVATION_GRANULARITY,
      .addr = UINT64_C(0x100000000),
   };
   CHECK_EQ(agx_d3dkmt_translate_binds(&zero, 1, &immutable, &op, 1, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(n, 1);
   CHECK_EQ(op.MapProtect.DriverProtection, 0);
   CHECK_EQ(op.MapProtect.Protection.Value, 0);
   CHECK_EQ(agx_d3dkmt_validate_translated_binds(
               &zero, 1, &immutable, &op, 1),
            AGX_D3DKMT_OK);

   /* Reproduce the impossible callback shape from the 0x10e/0xb capture.
    * It must die in userspace before D3DKMTUpdateGpuVirtualAddress. */
   op.MapProtect.DriverProtection = AGXW_VAPROT_USC;
   CHECK_EQ(agx_d3dkmt_validate_translated_binds(
               &zero, 1, &immutable, &op, 1),
            AGX_D3DKMT_ERR_INVAL);
   op.MapProtect.Protection.Value = AGX_KMT_GPUVA_PROT_EXECUTE;
   CHECK_EQ(agx_d3dkmt_validate_translated_binds(
               &zero, 1, &immutable, &op, 1),
            AGX_D3DKMT_ERR_INVAL);

   /* A corrupt winsys policy cannot move the executable window onto the
    * fixed zero page, even if its base and size are internally consistent. */
   struct agx_d3dkmt_policy corrupt = runtime;
   corrupt.usc_base = UINT64_C(0x100000000);
   CHECK_EQ(agx_d3dkmt_bind_policy(corrupt.usc_base, AGX_D3DKMT_USC_SIZE,
                                   &corrupt, &immutable),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_bind_policy(runtime.usc_base, AGX_D3DKMT_USC_SIZE,
                                   &corrupt, &immutable),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_bind_policy(runtime.usc_base + AGXW_PAGE_SIZE,
                                   AGX_D3DKMT_USC_SIZE, &runtime, &immutable),
            AGX_D3DKMT_ERR_INVAL);

   /* Invalid or mismatched USC window sizes must fail closed. */
   CHECK_EQ(agx_d3dkmt_bind_policy(runtime.usc_base, 0, &runtime, &immutable),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_bind_policy(runtime.usc_base,
                                   AGX_D3DKMT_USC_SIZE +
                                      AGX_D3DKMT_RESERVATION_GRANULARITY,
                                   &runtime, &immutable),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_bind_policy(runtime.usc_base, AGXW_PAGE_SIZE,
                                   &runtime, &immutable),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_bind_policy(runtime.usc_base, AGX_D3DKMT_USC_SIZE / 2,
                                   &runtime, &immutable),
            AGX_D3DKMT_ERR_INVAL);

   /* The first legal production USC mapping remains RX and passes the final
    * operation-array validation. */
   struct agx_d3dkmt_bind usc = {
      .flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE,
      .kmt_handle = 8,
      .range = AGX_D3DKMT_RESERVATION_GRANULARITY,
      .addr = runtime.usc_base,
   };
   CHECK_EQ(agx_d3dkmt_bind_policy(runtime.usc_base, AGX_D3DKMT_USC_SIZE,
                                   &runtime, &immutable),
            AGX_D3DKMT_OK);
   CHECK_EQ(agx_d3dkmt_translate_binds(&usc, 1, &immutable, &op, 1, &n),
            AGX_D3DKMT_OK);
   CHECK(op.MapProtect.DriverProtection & AGXW_VAPROT_USC);
   CHECK(op.MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_EXECUTE);
   CHECK(!(op.MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE));
   CHECK_EQ(agx_d3dkmt_validate_translated_binds(
               &usc, 1, &immutable, &op, 1),
            AGX_D3DKMT_OK);

   /* Base M3 (T8122, G15G) uses a 2 GiB USC window at [2^40, 2^40 + 2 GiB)
    * because the kernel runtime reserves the upper half.  Verify both policy
    * validation and boundary classification for the 2 GiB window. */
   const uint64_t t8122_usc_base = UINT64_C(0x10000000000);
   const uint64_t t8122_usc_size = UINT64_C(0x80000000);
   struct agx_d3dkmt_policy t8122 = agx_d3dkmt_policy_default();
   CHECK_EQ(agxw_va_layout_from_params_ex(15u, 'G', UINT64_C(0x100000000),
                                          UINT64_C(0x11000000000),
                                          UINT64_C(0x40000000), &t8122.layout),
            0);
   t8122.usc_base = t8122_usc_base;
   t8122.usc_size = t8122_usc_size;

   /* Mismatch against 4 GiB must fail, while matching 2 GiB succeeds. */
   CHECK_EQ(agx_d3dkmt_bind_policy(t8122_usc_base, AGX_D3DKMT_USC_SIZE,
                                   &t8122, &immutable),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_bind_policy(t8122_usc_base, t8122_usc_size,
                                   &t8122, &immutable),
            AGX_D3DKMT_OK);
   CHECK_EQ(immutable.usc_base, t8122_usc_base);
   CHECK_EQ(immutable.usc_size, t8122_usc_size);

   /* Zero-page bind succeeds under the 2 GiB policy as non-executable. */
   CHECK_EQ(agx_d3dkmt_translate_binds(&zero, 1, &immutable, &op, 1, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(op.MapProtect.DriverProtection, 0);
   CHECK_EQ(op.MapProtect.Protection.Value, 0);
   CHECK_EQ(agx_d3dkmt_validate_translated_binds(
               &zero, 1, &immutable, &op, 1),
            AGX_D3DKMT_OK);

   /* Last page inside the 2 GiB USC window gets RX + AGXW_VAPROT_USC. */
   struct agx_d3dkmt_bind t8122_last_usc = {
      .flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE,
      .kmt_handle = 9,
      .range = AGX_D3DKMT_RESERVATION_GRANULARITY,
      .addr = t8122_usc_base + t8122_usc_size -
              AGX_D3DKMT_RESERVATION_GRANULARITY,
   };
   CHECK_EQ(agx_d3dkmt_translate_binds(&t8122_last_usc, 1, &immutable,
                                       &op, 1, &n),
            AGX_D3DKMT_OK);
   CHECK(op.MapProtect.DriverProtection & AGXW_VAPROT_USC);
   CHECK(op.MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_EXECUTE);
   CHECK(!(op.MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE));
   CHECK_EQ(agx_d3dkmt_validate_translated_binds(
               &t8122_last_usc, 1, &immutable, &op, 1),
            AGX_D3DKMT_OK);

   /* First page past the 2 GiB boundary is outside the USC window. */
   struct agx_d3dkmt_bind t8122_past_usc = {
      .flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE,
      .kmt_handle = 10,
      .range = AGX_D3DKMT_RESERVATION_GRANULARITY,
      .addr = t8122_usc_base + t8122_usc_size,
   };
   CHECK_EQ(agx_d3dkmt_translate_binds(&t8122_past_usc, 1, &immutable,
                                       &op, 1, &n),
            AGX_D3DKMT_OK);
   CHECK(!(op.MapProtect.DriverProtection & AGXW_VAPROT_USC));
   CHECK(!(op.MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_EXECUTE));
   CHECK(op.MapProtect.Protection.Value & AGX_KMT_GPUVA_PROT_WRITE);
   CHECK_EQ(agx_d3dkmt_validate_translated_binds(
               &t8122_past_usc, 1, &immutable, &op, 1),
            AGX_D3DKMT_OK);
}

static void
test_bind_rejects_kernel_carveout(void)
{
   struct agx_d3dkmt_policy policy = agx_d3dkmt_policy_default();
   struct agx_kmt_updategpuva_op ops[4];
   uint32_t n = 0;

   /*
    * CONTRACT.md SS4.2: a single 16 KiB kernel/firmware page sits in the
    * MIDDLE of the user VA window. Code that treats [vm_start, vm_end) as one
    * unbroken range is wrong; this is the test that says so.
    */
   struct agx_d3dkmt_bind on_it = {
      .flags = AGX_D3DKMT_BIND_READ,
      .kmt_handle = 1,
      .range = AGXW_PAGE_SIZE,
      .addr = AGXW_VM_KERNEL_CARVEOUT_BASE,
   };
   CHECK_EQ(agx_d3dkmt_translate_binds(&on_it, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_ERR_INVAL);

   /* Straddling it from below. */
   struct agx_d3dkmt_bind straddle = on_it;
   straddle.addr = AGXW_VM_KERNEL_CARVEOUT_BASE - AGXW_PAGE_SIZE;
   straddle.range = 4 * AGXW_PAGE_SIZE;
   CHECK_EQ(agx_d3dkmt_translate_binds(&straddle, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_ERR_INVAL);

   /* Immediately below and immediately above are both fine. */
   struct agx_d3dkmt_bind below = on_it;
   below.addr = AGXW_VM_KERNEL_CARVEOUT_BASE - AGXW_PAGE_SIZE;
   CHECK_EQ(agx_d3dkmt_translate_binds(&below, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);

   struct agx_d3dkmt_bind above = on_it;
   above.addr = AGXW_VM_KERNEL_CARVEOUT_BASE + AGXW_VM_KERNEL_CARVEOUT_SIZE;
   CHECK_EQ(agx_d3dkmt_translate_binds(&above, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_OK);

   /* Outside the user window entirely. */
   struct agx_d3dkmt_bind low = on_it;
   low.addr = 0;
   CHECK_EQ(agx_d3dkmt_translate_binds(&low, 1, &policy, ops, 4, &n),
            AGX_D3DKMT_ERR_INVAL);
}

static void
test_va_split_carveout(void)
{
   struct agx_d3dkmt_va_range r[2];
   const uint64_t cb = AGXW_VM_KERNEL_CARVEOUT_BASE;
   const uint64_t cs = AGXW_VM_KERNEL_CARVEOUT_SIZE;
   const uint64_t gran = AGX_D3DKMT_RESERVATION_GRANULARITY;

   /* The 16 KiB AGX lower bound is rounded inward to WDDM's 64 KiB ABI. */
   CHECK_EQ(agx_d3dkmt_va_split_carveout(AGXW_VM_USER_START, cb - AGXW_VM_USER_START, r), 1);
   CHECK_EQ(r[0].base, gran);
   CHECK_EQ(r[0].size, cb - gran);

   /* A sub-64 KiB range cannot be reserved through D3DKMT. */
   CHECK_EQ(agx_d3dkmt_va_split_carveout(cb + cs, AGXW_PAGE_SIZE, r), 0);

   /* Spanning it omits the complete 64 KiB block containing the carve-out. */
   uint64_t base = cb - gran;
   uint64_t size = 3 * gran;
   CHECK_EQ(agx_d3dkmt_va_split_carveout(base, size, r), 2);
   CHECK_EQ(r[0].base, base);
   CHECK_EQ(r[0].size, gran);
   CHECK_EQ(r[1].base, cb + gran);
   CHECK_EQ(r[1].size, gran);
   CHECK_EQ(r[0].size + r[1].size + gran, size);

   /* Ending exactly at the block and starting exactly after it are legal. */
   CHECK_EQ(agx_d3dkmt_va_split_carveout(cb - gran, gran, r), 1);
   CHECK_EQ(agx_d3dkmt_va_split_carveout(cb + gran, gran, r), 1);

   /* Exactly the carve-out block: nothing reservable. */
   CHECK_EQ(agx_d3dkmt_va_split_carveout(cb, gran, r), 0);

   /* Starting on it and extending above: one aligned range above. */
   CHECK_EQ(agx_d3dkmt_va_split_carveout(cb, 2 * gran, r), 1);
   CHECK_EQ(r[0].base, cb + gran);
   CHECK_EQ(r[0].size, gran);

   CHECK_EQ(agx_d3dkmt_va_split_carveout(cb, 0, r), 0);

   /* The whole user window becomes two legal WDDM reservations. */
   CHECK_EQ(agx_d3dkmt_va_split_carveout(AGXW_VM_USER_START,
                                         AGXW_VM_USER_END - AGXW_VM_USER_START,
                                         r),
            2);
   CHECK_EQ(r[0].base % gran, 0);
   CHECK_EQ(r[0].size % gran, 0);
   CHECK_EQ(r[1].base % gran, 0);
   CHECK_EQ(r[1].size % gran, 0);
   CHECK_EQ(r[0].base, gran);
   CHECK_EQ(r[1].base, cb + gran);

   CHECK_EQ(agx_d3dkmt_va_split_carveout(UINT64_MAX - gran + 1, gran,
                                         r),
            0);
}

static void
test_bind_sizing_and_overflow(void)
{
   struct agx_d3dkmt_policy policy = agx_d3dkmt_policy_default();
   struct agx_kmt_updategpuva_op ops[2];
   uint32_t n = 0;

   /* Batching: hk_queue.c submits whole arrays of binds in one VM_BIND, and
    * CONTRACT.md SS4.4 wants that preserved as one UpdateGpuVirtualAddress
    * call for its atomicity. One AGX bind is one WDDM operation. */
   struct agx_d3dkmt_bind batch[3] = {
      {.flags = AGX_D3DKMT_BIND_READ,
       .kmt_handle = 1,
       .range = AGX_D3DKMT_PAGE_SIZE,
       .addr = 0x1600000000ull},
      {.flags = AGX_D3DKMT_BIND_UNBIND,
       .range = AGX_D3DKMT_PAGE_SIZE,
       .addr = 0x1600004000ull},
      {.flags = AGX_D3DKMT_BIND_READ | AGX_D3DKMT_BIND_WRITE,
       .kmt_handle = 2,
       .range = AGX_D3DKMT_PAGE_SIZE,
       .addr = 0x1600008000ull},
   };

   /* Sizing pass. */
   CHECK_EQ(agx_d3dkmt_translate_binds(batch, 3, &policy, NULL, 0, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(n, 3);

   /* Too small a buffer reports the requirement instead of overrunning. */
   unsigned char canary[sizeof(ops)];
   memset(ops, 0xAB, sizeof(ops));
   memset(canary, 0xAB, sizeof(canary));
   CHECK_EQ(agx_d3dkmt_translate_binds(batch, 3, &policy, ops, 2, &n),
            AGX_D3DKMT_ERR_NOSPACE);
   CHECK_EQ(n, 3);
   CHECK_EQ(memcmp(ops, canary, sizeof(ops)), 0);

   struct agx_kmt_updategpuva_op big[8];
   CHECK_EQ(agx_d3dkmt_translate_binds(batch, 3, &policy, big, 8, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(n, 3);
   CHECK_EQ(big[0].OperationType, AGX_KMT_UPDATEGPUVA_MAP_PROTECT);
   CHECK_EQ(big[1].OperationType, AGX_KMT_UPDATEGPUVA_UNMAP);
   CHECK_EQ(big[2].OperationType, AGX_KMT_UPDATEGPUVA_MAP_PROTECT);

   /* One bad bind in a batch fails the whole batch: VM_BIND is atomic and a
    * partially-applied page-table update is worse than none. */
   batch[1].range = 4096;
   CHECK_EQ(agx_d3dkmt_translate_binds(batch, 3, &policy, big, 8, &n),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(n, 0);

   CHECK_EQ(agx_d3dkmt_translate_binds(NULL, 0, &policy, big, 8, &n),
            AGX_D3DKMT_OK);
   CHECK_EQ(n, 0);
}

/* ------------------------------------------------------------------------ */
static void
test_binary_sync_epoch(void)
{
   struct agx_d3dkmt_sync_table t;
   agx_d3dkmt_sync_table_init(&t);

   /* Model the kernel's CPU-visible fence storage (Q5). */
   volatile uint64_t fence = 0;

   uint32_t h = agx_d3dkmt_sync_table_add(&t, 0x40000011u, &fence, 0);
   CHECK(h != 0);
   struct agx_d3dkmt_sync *s = agx_d3dkmt_sync_table_get(&t, h);
   CHECK(s != NULL);

   /* Fresh syncobj is unsignalled: waiting wants 1, nothing has reached it. */
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s), 1);
   CHECK_EQ(agx_d3dkmt_sync_current(s), 0);

   bool skip = true;
   CHECK_EQ(agx_d3dkmt_binary_signal_value(s, &skip), 1);
   CHECK(!skip);

   /* The winsys performs the signal and records it. */
   s->last_request = 1;
   fence = 1;
   CHECK_EQ(agx_d3dkmt_sync_current(s), 1);

   /* Signalling an already-signalled binary syncobj is legal in DRM and must
    * NOT become a fence rewind here. */
   CHECK_EQ(agx_d3dkmt_binary_signal_value(s, &skip), 1);
   CHECK(skip);

   /* Reset: the fence cannot go backwards, so the epoch moves forwards. */
   s->base = agx_d3dkmt_binary_reset_base(s);
   CHECK_EQ(s->base, 1);
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s), 2);
   CHECK_EQ(agx_d3dkmt_binary_signal_value(s, &skip), 2);
   CHECK(!skip);

   /* And the fence value really did not move. */
   CHECK_EQ(fence, 1);

   /* Signal/reset round trips must keep working indefinitely. */
   for (unsigned i = 0; i < 100; ++i) {
      bool sk = true;
      uint64_t v = agx_d3dkmt_binary_signal_value(s, &sk);
      CHECK(!sk);
      s->last_request = v;
      fence = v;
      CHECK(agx_d3dkmt_sync_current(s) >= agx_d3dkmt_binary_wait_value(s));
      s->base = agx_d3dkmt_binary_reset_base(s);
      CHECK(agx_d3dkmt_sync_current(s) < agx_d3dkmt_binary_wait_value(s));
   }

   /* Timeline use of the same object never touches base, so point N is
    * fence value N exactly. */
   uint32_t h2 = agx_d3dkmt_sync_table_add(&t, 0x40000012u, NULL, 0);
   struct agx_d3dkmt_sync *s2 = agx_d3dkmt_sync_table_get(&t, h2);
   CHECK_EQ(s2->base, 0);
   s2->last_request = 42;
   CHECK_EQ(agx_d3dkmt_sync_current(s2), 42);

   /* Without a CPU mapping, query() reports what we asked for. Documented
    * degradation, not silent: this is the Q5 fallback. */
   CHECK(s2->cpu_va == NULL);

   /* DRM transfer point zero is the binary payload, not monitored-fence
    * value zero.  QueueWaitIdle depends on this exact timeline->binary
    * conversion: signalling zero would leave its fresh binary wait stuck on
    * base + 1 forever.  The inverse conversion protects binary queue waits. */
   uint64_t src_value = 0, dst_value = 0;
   agx_d3dkmt_sync_transfer_values(s2, s, 42, 0, &src_value, &dst_value);
   CHECK_EQ(src_value, 42);
   CHECK_EQ(dst_value, agx_d3dkmt_binary_signal_value(s, NULL));
   agx_d3dkmt_sync_transfer_values(s, s2, 0, 43, &src_value, &dst_value);
   CHECK_EQ(src_value, agx_d3dkmt_binary_wait_value(s));
   CHECK_EQ(dst_value, 43);
   agx_d3dkmt_sync_transfer_values(s2, s2, 7, 9, &src_value, &dst_value);
   CHECK_EQ(src_value, 7);
   CHECK_EQ(dst_value, 9);

   CHECK_EQ(agx_d3dkmt_sync_table_remove(&t, h), 0x40000011u);
   CHECK(agx_d3dkmt_sync_table_get(&t, h) == NULL);
   CHECK_EQ(agx_d3dkmt_sync_table_remove(&t, h), 0);
   CHECK_EQ(agx_d3dkmt_sync_table_add(&t, 0x40000013u, NULL, 0), h);

   agx_d3dkmt_sync_table_finish(&t);
}

static void
test_shared_binary_sync_move(void)
{
   struct agx_d3dkmt_sync_table t;
   agx_d3dkmt_sync_table_init(&t);

   volatile uint64_t shared_fence = 0;
   volatile uint64_t shared_fence_b = 0;
   volatile uint64_t priv_fence_1 = 0;
   volatile uint64_t priv_fence_2 = 0;
   volatile uint64_t priv_fence_3 = 0;

   const agx_kmt_handle k_shared = 0x50000001u;
   const agx_kmt_handle k_shared_b = 0x50000002u;
   const agx_kmt_handle k_priv_1 = 0x40000101u;
   const agx_kmt_handle k_priv_2 = 0x40000102u;
   const agx_kmt_handle k_priv_3 = 0x40000103u;

   struct agx_d3dkmt_sync_move_result res;

   /* FM1: Invalid / missing handles fail closed without mutating anything. */
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(NULL, 1, 2, false, &res),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, 1, 2, false, NULL),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, 0, 1, false, &res),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, 1, 2, false, &res),
            AGX_D3DKMT_ERR_INVAL);

   uint32_t h_shared = agx_d3dkmt_sync_table_add(&t, k_shared, &shared_fence, 0);
   uint32_t h_tmp1 = agx_d3dkmt_sync_table_add(&t, k_priv_1, &priv_fence_1, 0);
   CHECK(h_shared != 0 && h_tmp1 != 0);

   struct agx_d3dkmt_sync *s_shared = agx_d3dkmt_sync_table_get(&t, h_shared);
   s_shared->shared = true;
   s_shared->last_request = 1;
   s_shared->submitted = 1;
   s_shared->last_signal_ctx = 0x1234u;
   s_shared->last_signal_val = 1;

   /* FM2: Forward move from shared binary semaphore into private temporary
    * aliases dst onto k_shared at epoch 0 (wait=1), resets src to base=1,
    * clears last_signal_ctx, and retires dst's old private kmt for pooling. */
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, h_tmp1, h_shared, false, &res),
            AGX_D3DKMT_OK);
   CHECK(!res.need_transfer);
   CHECK_EQ(res.retired_kmt, k_priv_1);
   CHECK(res.retired_cpu_va == &priv_fence_1);
   CHECK(!res.retired_shared);
   CHECK(!agx_d3dkmt_sync_table_kmt_in_use(&t, k_priv_1));
   CHECK(agx_d3dkmt_sync_table_kmt_in_use(&t, k_shared));

   struct agx_d3dkmt_sync *s_tmp1 = agx_d3dkmt_sync_table_get(&t, h_tmp1);
   s_shared = agx_d3dkmt_sync_table_get(&t, h_shared);
   CHECK_EQ(s_tmp1->kmt, k_shared);
   CHECK(s_tmp1->cpu_va == &shared_fence);
   CHECK(s_tmp1->shared);
   CHECK_EQ(s_tmp1->base, 0);
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s_tmp1), 1);
   CHECK_EQ(s_tmp1->last_request, 1);
   CHECK_EQ(s_tmp1->submitted, 1);
   CHECK_EQ(s_tmp1->last_signal_ctx, 0);
   CHECK_EQ(s_shared->kmt, k_shared);
   CHECK_EQ(s_shared->base, 1);
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s_shared), 2);
   bool skip = true;
   CHECK_EQ(agx_d3dkmt_binary_signal_value(s_shared, &skip), 2);
   CHECK(!skip);

   /* FM6: Restore move on submit rejection (dst = shared_sem, src = tmp1)
    * recognizes matching kmt, restores base=0 without transfer or retire. */
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, h_shared, h_tmp1, true, &res),
            AGX_D3DKMT_OK);
   CHECK(!res.need_transfer);
   CHECK_EQ(res.retired_kmt, 0);
   CHECK_EQ(s_shared->kmt, k_shared);
   CHECK_EQ(s_shared->base, 0);
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s_shared), 1);
   CHECK_EQ(s_tmp1->base, 1);

   /* Removing the restored temporary must leave k_shared live in h_shared. */
   CHECK_EQ(agx_d3dkmt_sync_table_remove(&t, h_tmp1), k_shared);
   CHECK(agx_d3dkmt_sync_table_kmt_in_use(&t, k_shared));

   /* FM3: Cross-process signal ahead of local last_request: dst waits on 1
    * (already satisfied by *cpu_va == 5), src resets past 5 to base=5. */
   shared_fence = 5;
   s_shared->last_request = 0;
   s_shared->submitted = 0;
   h_tmp1 = agx_d3dkmt_sync_table_add(&t, k_priv_1, &priv_fence_1, 0);
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, h_tmp1, h_shared, false, &res),
            AGX_D3DKMT_OK);
   s_tmp1 = agx_d3dkmt_sync_table_get(&t, h_tmp1);
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s_tmp1), 1);
   CHECK_EQ(s_shared->base, 5);
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s_shared), 6);

   /* FM4: Re-signaling src after move targets 6; moving into tmp2 leaves tmp1
    * at wait=1, tmp2 at wait=6, and src reset at base=6. */
   s_shared->last_request = 6;
   s_shared->submitted = 6;
   uint32_t h_tmp2 = agx_d3dkmt_sync_table_add(&t, k_priv_2, &priv_fence_2, 0);
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, h_tmp2, h_shared, false, &res),
            AGX_D3DKMT_OK);
   CHECK_EQ(res.retired_kmt, k_priv_2);
   struct agx_d3dkmt_sync *s_tmp2 = agx_d3dkmt_sync_table_get(&t, h_tmp2);
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s_tmp1), 1);
   CHECK_EQ(agx_d3dkmt_binary_wait_value(s_tmp2), 6);
   CHECK_EQ(s_shared->base, 6);

   /* FM7: Move between two distinct shared syncobjs requests GPU transfer and
    * preserves dst's kernel handle untouched. */
   uint32_t h_shared_b =
      agx_d3dkmt_sync_table_add(&t, k_shared_b, &shared_fence_b, 0);
   struct agx_d3dkmt_sync *s_shared_b =
      agx_d3dkmt_sync_table_get(&t, h_shared_b);
   s_shared_b->shared = true;
   CHECK_EQ(
      agx_d3dkmt_sync_table_move_binary(&t, h_shared_b, h_shared, true, &res),
      AGX_D3DKMT_OK);
   CHECK(res.need_transfer);
   CHECK_EQ(res.retired_kmt, 0);
   CHECK_EQ(s_shared_b->kmt, k_shared_b);
   CHECK_EQ(s_shared->base, 6);

   /* FM8: Self-move is a clean no-op. */
   CHECK_EQ(
      agx_d3dkmt_sync_table_move_binary(&t, h_shared, h_shared, true, &res),
      AGX_D3DKMT_OK);
   CHECK(!res.need_transfer);
   CHECK_EQ(res.retired_kmt, 0);
   CHECK_EQ(s_shared->base, 6);

   /* FM5 & FM9: Destroying src while aliases exist keeps k_shared alive;
    * overwriting an alias while another alias exists does not retire k_shared;
    * overwriting the LAST alias retires k_shared with retired_shared=true. */
   CHECK_EQ(agx_d3dkmt_sync_table_remove(&t, h_shared), k_shared);
   CHECK(agx_d3dkmt_sync_table_kmt_in_use(&t, k_shared));

   /* FM10: Unsignaled shared binary syncobj still advances src->base past wait. */
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, h_tmp1, h_shared_b, false, &res),
            AGX_D3DKMT_OK);
   CHECK(!res.need_transfer);
   CHECK_EQ(res.retired_kmt, 0); /* h_tmp2 still holds k_shared */
   CHECK(agx_d3dkmt_sync_table_kmt_in_use(&t, k_shared));
   CHECK_EQ(agx_d3dkmt_binary_wait_value(agx_d3dkmt_sync_table_get(&t, h_tmp1)), 1);
   CHECK_EQ(agx_d3dkmt_sync_table_get(&t, h_shared_b)->base, 1);

   /* Now h_tmp2 is the sole remaining holder of k_shared: overwriting h_tmp2
    * must retire k_shared with retired_shared == true (never pooled). */
   uint32_t h_tmp3 = agx_d3dkmt_sync_table_add(&t, k_priv_3, &priv_fence_3, 0);
   CHECK_EQ(agx_d3dkmt_sync_table_move_binary(&t, h_tmp2, h_tmp3, false, &res),
            AGX_D3DKMT_OK);
   CHECK_EQ(res.retired_kmt, k_shared);
   CHECK(res.retired_shared);
   CHECK(!agx_d3dkmt_sync_table_kmt_in_use(&t, k_shared));

   /* Removing the last holder of k_shared_b releases it too. */
   CHECK_EQ(agx_d3dkmt_sync_table_remove(&t, h_shared_b), k_shared_b);
   CHECK(agx_d3dkmt_sync_table_kmt_in_use(&t, k_shared_b));
   CHECK_EQ(agx_d3dkmt_sync_table_remove(&t, h_tmp1), k_shared_b);
   CHECK(!agx_d3dkmt_sync_table_kmt_in_use(&t, k_shared_b));

   agx_d3dkmt_sync_table_finish(&t);
}

static void
test_sync_current_takes_the_max(void)
{
   struct agx_d3dkmt_sync s;
   volatile uint64_t fence = 7;

   memset(&s, 0, sizeof(s));
   s.kmt = 1;
   s.cpu_va = &fence;

   /* Kernel ahead of us (e.g. a shared fence another process signalled). */
   s.last_request = 3;
   CHECK_EQ(agx_d3dkmt_sync_current(&s), 7);
   CHECK_EQ(agx_d3dkmt_sync_completed(&s), 7);

   /* Us ahead of the kernel (a submitted-but-not-retired signal). Taking the
    * max is what stops signal() from issuing a rewinding duplicate, while
    * query(0) must report only the retired hardware fence value. */
   s.last_request = 11;
   CHECK_EQ(agx_d3dkmt_sync_current(&s), 11);
   CHECK_EQ(agx_d3dkmt_sync_completed(&s), 7);

   /* Without a CPU fence mapping, completed falls back to last_request. */
   s.cpu_va = NULL;
   CHECK_EQ(agx_d3dkmt_sync_completed(&s), 11);
}

/* ------------------------------------------------------------------------ */
static void
test_timeout_conversion(void)
{
   const int64_t now = 1000ll * 1000 * 1000 * 100; /* 100 s */

   /* INT64_MAX is DRM's "wait forever". */
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(INT64_MAX, now), AGX_D3DKMT_INFINITE);

   /* A deadline already in the past is a poll, not a hang. */
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(now, now), 0);
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(now - 1, now), 0);
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(0, now), 0);

   /* Exact conversion. */
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(now + 5000000, now), 5);

   /* Sub-millisecond deadlines round UP: rounding down would turn a real
    * wait into a zero-length poll and spin. */
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(now + 1, now), 1);
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(now + 999999, now), 1);
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(now + 1000001, now), 2);

   /* A long-but-finite deadline must never be reported as INFINITE. */
   int64_t huge = now + (int64_t)5000000 * 1000000000ll;
   CHECK_EQ(agx_d3dkmt_timeout_to_ms(huge, now), AGX_D3DKMT_INFINITE - 1);
   CHECK(agx_d3dkmt_timeout_to_ms(INT64_MAX - 1, now) != AGX_D3DKMT_INFINITE);
}

static void
test_first_signaled(void)
{
   const uint64_t current[4] = {0, 5, 9, 100};
   const uint64_t wanted[4] = {1, 9, 9, 1};

   CHECK_EQ(agx_d3dkmt_first_signaled(current, wanted, 4), 2);
   CHECK_EQ(agx_d3dkmt_first_signaled(current, wanted, 2), UINT32_MAX);
   CHECK_EQ(agx_d3dkmt_first_signaled(current, wanted, 0), UINT32_MAX);

   const uint64_t all_short[2] = {0, 0};
   const uint64_t all_want[2] = {1, 1};
   CHECK_EQ(agx_d3dkmt_first_signaled(all_short, all_want, 2), UINT32_MAX);
}

static void
test_cpu_wait_probe(void)
{
   volatile uint64_t fence[3] = {4, 9, 2};
   const volatile uint64_t *current[3] = {&fence[0], &fence[1], &fence[2]};
   const uint64_t wanted[3] = {5, 9, 3};
   uint32_t first = UINT32_MAX;

   CHECK_EQ(agx_d3dkmt_cpu_wait_probe(current, wanted, 3, true, &first),
            AGX_D3DKMT_CPU_WAIT_SATISFIED);
   CHECK_EQ(first, 1);
   CHECK_EQ(agx_d3dkmt_cpu_wait_probe(current, wanted, 3, false, &first),
            AGX_D3DKMT_CPU_WAIT_PENDING);

   fence[0] = 5;
   fence[2] = 3;
   first = UINT32_MAX;
   CHECK_EQ(agx_d3dkmt_cpu_wait_probe(current, wanted, 3, false, &first),
            AGX_D3DKMT_CPU_WAIT_SATISFIED);
   CHECK_EQ(first, 0);

   const volatile uint64_t *missing[1] = {NULL};
   const volatile uint64_t *missing_after_pending[2] = {&fence[0], NULL};
   const uint64_t one[1] = {1};
   const uint64_t two[2] = {UINT64_MAX, 1};
   CHECK_EQ(agx_d3dkmt_cpu_wait_probe(NULL, one, 1, true, NULL),
            AGX_D3DKMT_CPU_WAIT_INVALID);
   CHECK_EQ(agx_d3dkmt_cpu_wait_probe(missing, one, 1, true, NULL),
            AGX_D3DKMT_CPU_WAIT_INVALID);
   CHECK_EQ(agx_d3dkmt_cpu_wait_probe(missing_after_pending, two, 2, false,
                                      NULL),
            AGX_D3DKMT_CPU_WAIT_INVALID);
   CHECK_EQ(agx_d3dkmt_cpu_wait_probe(current, NULL, 1, true, NULL),
            AGX_D3DKMT_CPU_WAIT_INVALID);
   CHECK_EQ(agx_d3dkmt_cpu_wait_probe(current, wanted, 0, true, NULL),
            AGX_D3DKMT_CPU_WAIT_INVALID);
}

struct cpu_wait_worker {
   atomic_bool *start;
   bool failed;
   unsigned seed;
};

static void *
cpu_wait_worker(void *data)
{
   struct cpu_wait_worker *worker = data;
   while (!atomic_load_explicit(worker->start, memory_order_acquire))
      sched_yield();

   for (unsigned iteration = 0; iteration < 20000; ++iteration) {
      volatile uint64_t fence[3] = {
         worker->seed + iteration,
         worker->seed + iteration + 2,
         worker->seed + iteration + 1,
      };
      const volatile uint64_t *current[3] = {
         &fence[0], &fence[1], &fence[2],
      };
      const uint64_t wanted[3] = {
         worker->seed + iteration + 1,
         worker->seed + iteration + 2,
         worker->seed + iteration + 2,
      };
      uint32_t first = UINT32_MAX;

      if (agx_d3dkmt_cpu_wait_probe(current, wanted, 3, true, &first) !=
             AGX_D3DKMT_CPU_WAIT_SATISFIED ||
          first != 1 ||
          agx_d3dkmt_cpu_wait_probe(current, wanted, 3, false, NULL) !=
             AGX_D3DKMT_CPU_WAIT_PENDING) {
         worker->failed = true;
         return NULL;
      }

      fence[0] = wanted[0];
      fence[2] = wanted[2];
      if (agx_d3dkmt_cpu_wait_probe(current, wanted, 3, false, &first) !=
             AGX_D3DKMT_CPU_WAIT_SATISFIED ||
          first != 0) {
         worker->failed = true;
         return NULL;
      }
   }

   return NULL;
}

static void
test_cpu_wait_probe_is_reentrant(void)
{
   enum { THREAD_COUNT = 8 };
   pthread_t threads[THREAD_COUNT];
   struct cpu_wait_worker workers[THREAD_COUNT];
   atomic_bool start = ATOMIC_VAR_INIT(false);
   unsigned created = 0;

   for (unsigned i = 0; i < THREAD_COUNT; ++i) {
      workers[i] = (struct cpu_wait_worker){
         .start = &start,
         .seed = i * 100000,
      };
      if (pthread_create(&threads[i], NULL, cpu_wait_worker, &workers[i]) != 0)
         break;
      created++;
   }

   CHECK_EQ(created, THREAD_COUNT);
   atomic_store_explicit(&start, true, memory_order_release);
   for (unsigned i = 0; i < created; ++i) {
      CHECK_EQ(pthread_join(threads[i], NULL), 0);
      CHECK(!workers[i].failed);
   }
}

/* ------------------------------------------------------------------------ */
static void
test_identity_parsing(void)
{
   struct agx_d3dkmt_policy policy;
   struct agxw_adapter_identity out;
   struct agxw_adapter_identity id = {
      .magic = AGXW_ADAPTER_IDENTITY_MAGIC,
      .version = AGXW_ADAPTER_IDENTITY_VERSION,
      .struct_size = sizeof(struct agxw_adapter_identity),
      .chip_id = AGXW_J414S_CHIP_ID,
      .gpu_generation = AGXW_J414S_GPU_GENERATION,
      .gpu_variant = AGXW_J414S_GPU_VARIANT,
      .gpu_revision = AGXW_J414S_GPU_REVISION,
      .contract_version = AGXW_CONTRACT_VERSION,
      .params_blob_size = AGX_D3DKMT_PARAMS_GLOBAL_SIZE,
   };

   CHECK_EQ(agx_d3dkmt_parse_identity(&id, sizeof(id), &policy, &out),
            AGX_D3DKMT_OK);
   CHECK_EQ(out.chip_id, 0x6020u);
   CHECK_EQ(out.gpu_variant, 'S');
   CHECK_EQ(policy.node_ordinal, AGXW_NODE_3D);
   CHECK(policy.needs_residency);

   /*
    * A foreign vendor's UMDRIVERPRIVATE blob must be rejected, not misparsed.
    * This is the entire adapter discriminator: CONTRACT.md SS2.3 rules out
    * VendorId/DeviceId on an ACPI-enumerated adapter with no PCI config
    * space, so if this check is wrong Honeykrisp claims someone else's GPU.
    */
   struct agxw_adapter_identity bad = id;
   bad.magic = 0x12345678u;
   CHECK_EQ(agx_d3dkmt_parse_identity(&bad, sizeof(bad), &policy, &out),
            AGX_D3DKMT_ERR_INVAL);

   /* Contract skew in either direction is a hard failure. */
   bad = id;
   bad.contract_version = AGXW_CONTRACT_VERSION + 1;
   CHECK_EQ(agx_d3dkmt_parse_identity(&bad, sizeof(bad), &policy, &out),
            AGX_D3DKMT_ERR_INVAL);

   bad = id;
   bad.version = AGXW_ADAPTER_IDENTITY_VERSION + 1;
   CHECK_EQ(agx_d3dkmt_parse_identity(&bad, sizeof(bad), &policy, &out),
            AGX_D3DKMT_ERR_INVAL);

   /* A params blob we would mis-size is a hard failure too. That includes
    * the 592-byte G13/G14 layout: it has no USC/HAL generation, so a G17
    * driver fed it would pick its code generator from zeroes. */
   bad = id;
   bad.params_blob_size = 512;
   CHECK_EQ(agx_d3dkmt_parse_identity(&bad, sizeof(bad), &policy, &out),
            AGX_D3DKMT_ERR_INVAL);
   bad.params_blob_size = AGXW_PARAMS_GLOBAL_SIZE;
   CHECK_EQ(agx_d3dkmt_parse_identity(&bad, sizeof(bad), &policy, &out),
            AGX_D3DKMT_ERR_INVAL);

   /* The J813 (M5) adapter is recognised by the same blob shape. */
   struct agxw_adapter_identity m5 = id;
   m5.chip_id = 0x8142;
   m5.gpu_generation = 17;
   m5.gpu_variant = 'G';
   m5.gpu_revision = 0;
   CHECK_EQ(agx_d3dkmt_parse_identity(&m5, sizeof(m5), &policy, &out),
            AGX_D3DKMT_OK);
   CHECK_EQ(out.gpu_generation, 17u);

   /* GET_PARAMS must describe that same adapter. */
   CHECK(agx_d3dkmt_params_match_identity(&m5, 0x8142, 17, 'G', 0));
   CHECK(!agx_d3dkmt_params_match_identity(&m5, 0x8142, 14, 'G', 0));
   CHECK(!agx_d3dkmt_params_match_identity(&m5, 0x6020, 17, 'G', 0));
   CHECK(!agx_d3dkmt_params_match_identity(&m5, 0x8142, 17, 'S', 0));
   CHECK(!agx_d3dkmt_params_match_identity(&m5, 0x8142, 17, 'G', 0x10));
   CHECK(!agx_d3dkmt_params_match_identity(NULL, 0x8142, 17, 'G', 0));

   /* Width is asserted, never inferred. */
   CHECK_EQ(agx_d3dkmt_parse_identity(&id, sizeof(id) - 1, &policy, &out),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_parse_identity(&id, 0, &policy, &out),
            AGX_D3DKMT_ERR_INVAL);

   bad = id;
   bad.struct_size = sizeof(bad) + 8;
   CHECK_EQ(agx_d3dkmt_parse_identity(&bad, sizeof(bad), &policy, &out),
            AGX_D3DKMT_ERR_INVAL);
}

static void
test_alloc_flags(void)
{
   /*
    * CONTRACT.md SS3.3: LOW_VA and EXEC must NOT appear in the allocation
    * blob. They are a VA-placement property and a mapping-protection property
    * respectively -- true on Linux too, where drm_asahi_gem_flags has exactly
    * WRITEBACK and VM_PRIVATE. Putting them here would have been wrong in a
    * way that surfaced late.
    */
   uint32_t exec = agx_d3dkmt_agxw_alloc_flags(AGX_D3DKMT_BO_EXEC |
                                               AGX_D3DKMT_BO_LOW_VA);
   CHECK_EQ(exec & ~(uint32_t)(AGXW_ALLOC_VM_PRIVATE), 0);

   CHECK(agx_d3dkmt_agxw_alloc_flags(AGX_D3DKMT_BO_WRITEBACK) &
         AGXW_ALLOC_WRITEBACK);
   CHECK(!(agx_d3dkmt_agxw_alloc_flags(0) & AGXW_ALLOC_WRITEBACK));
   CHECK(agx_d3dkmt_agxw_alloc_flags(AGX_D3DKMT_BO_SHAREABLE |
                                     AGX_D3DKMT_BO_SCANOUT_DONOR) ==
         (AGXW_ALLOC_SHAREABLE | AGXW_ALLOC_SCANOUT_DONOR));
   CHECK(!(agx_d3dkmt_agxw_alloc_flags(AGX_D3DKMT_BO_SHAREABLE) &
           AGXW_ALLOC_SCANOUT_DONOR));

   /* Shareable and VM-private are mutually exclusive by contract. */
   uint32_t shared = agx_d3dkmt_agxw_alloc_flags(AGX_D3DKMT_BO_SHARED);
   CHECK(shared & AGXW_ALLOC_VM_PRIVATE);
   CHECK(!(shared & AGXW_ALLOC_SHAREABLE));
   CHECK(!(agx_d3dkmt_create_flags(AGX_D3DKMT_BO_SHARED) &
           AGX_KMT_CREATEALLOC_CREATERESOURCE));

   uint32_t shareable = agx_d3dkmt_agxw_alloc_flags(AGX_D3DKMT_BO_SHAREABLE);
   CHECK(shareable & AGXW_ALLOC_SHAREABLE);
   CHECK(!(shareable & AGXW_ALLOC_VM_PRIVATE));

   uint32_t priv = agx_d3dkmt_agxw_alloc_flags(AGX_D3DKMT_BO_WRITEBACK);
   CHECK(priv & AGXW_ALLOC_VM_PRIVATE);
   CHECK(!(priv & AGXW_ALLOC_SHAREABLE));

   /* Nothing outside the contract's flag set is ever produced. */
   for (uint32_t f = 0; f < 64; ++f) {
      CHECK_EQ(agx_d3dkmt_agxw_alloc_flags(f) & ~(uint32_t)AGXW_ALLOC_FLAGS_ALL,
               0);
   }

   /* And the blob the miniport will validate must actually validate. */
   struct agxw_alloc_private alloc = {
      .version = AGXW_ALLOC_PRIVATE_VERSION,
      .struct_size = sizeof(struct agxw_alloc_private),
      .size = 4 * AGXW_PAGE_SIZE,
      .flags = agx_d3dkmt_agxw_alloc_flags(AGX_D3DKMT_BO_WRITEBACK),
      .align_log2 = AGXW_PAGE_BITS,
   };
   CHECK_EQ(agxw_alloc_private_validate(&alloc, sizeof(alloc)), 0);
   CHECK_EQ(sizeof(alloc), AGXW_ALLOC_PRIVATE_SIZE);

   /* D3DKMT-side creation flags. */
   uint32_t cf =
      agx_d3dkmt_create_flags(AGX_D3DKMT_BO_SHAREABLE);
   CHECK(cf & AGX_KMT_CREATEALLOC_CREATERESOURCE);
   CHECK(cf & AGX_KMT_CREATEALLOC_CREATESHARED);
   /* NT-handle sharing, not the legacy global handle: a global shared handle
    * cannot be duplicated into another process the way
    * VK_KHR_external_memory_win32 and D3D11.1 shared NT handles require. */
   CHECK(cf & AGX_KMT_CREATEALLOC_NTSECURITYSHARING);
   CHECK(!(agx_d3dkmt_create_flags(0) & AGX_KMT_CREATEALLOC_CREATESHARED));

   uint32_t kmt = agx_d3dkmt_create_flags_external(
      AGX_D3DKMT_BO_SHARED,
      AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT);
   CHECK(kmt & AGX_KMT_CREATEALLOC_CREATERESOURCE);
   CHECK(kmt & AGX_KMT_CREATEALLOC_CREATESHARED);
   CHECK(!(kmt & AGX_KMT_CREATEALLOC_NTSECURITYSHARING));

   /* ExistingSysMem is refused by the miniport (CONTRACT.md SS3.6) because
    * AGX BOs must be 16 KiB physically chunked. Never request it. */
   CHECK(!(agx_d3dkmt_create_flags(0xFFFFFFFFu) &
           AGX_KMT_CREATEALLOC_EXISTINGSYSMEM));
}

static void
test_read_range_canonicalization(void)
{
   struct agxw_submit_read_range ranges[4] = {0};
   uint32_t count = 0;

   /* The submit ABI describes native-page ranges. A byte-exact DMA payload
    * must therefore be represented by its containing staging allocation. */
   CHECK_EQ(agx_d3dkmt_read_range_add(
               ranges, &count, 4, 0x1500000000ull, 0x100),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(count, 0);

   CHECK_EQ(agx_d3dkmt_read_range_add(
               ranges, &count, 4, 0x1500040000ull, 0x4000),
            AGX_D3DKMT_OK);
   CHECK_EQ(agx_d3dkmt_read_range_add(
               ranges, &count, 4, 0x1500000000ull, 0x4000),
            AGX_D3DKMT_OK);
   CHECK_EQ(count, 2);
   CHECK_EQ(ranges[0].gpu_va, 0x1500000000ull);

   /* Adjacent executable-pool slices coalesce into one native range. */
   CHECK_EQ(agx_d3dkmt_read_range_add(
               ranges, &count, 4, 0x1500004000ull, 0x3c000),
            AGX_D3DKMT_OK);
   CHECK_EQ(count, 1);
   CHECK_EQ(ranges[0].length, 0x44000);

   CHECK(agx_d3dkmt_read_range_add(
            ranges, &count, 4, UINT64_MAX - 1, 4) != AGX_D3DKMT_OK);

   count = 0;
   for (uint32_t i = 0; i < 4; i++)
      CHECK_EQ(agx_d3dkmt_read_range_add(
                  ranges, &count, 4,
                  0x1600000000ull + (uint64_t)i * 0x8000, 0x4000),
               AGX_D3DKMT_OK);
   CHECK_EQ(agx_d3dkmt_read_range_add(
               ranges, &count, 4, 0x1700000000ull, 0x4000),
            AGX_D3DKMT_ERR_NOSPACE);
}

/* Round 3, A: which BOs a submit's read list names. Version 3 keeps the
 * complete coherency declaration (staging, CPU-mapped, shared); version 6
 * names only shared and shareable BOs (the kernel's J813 path uses the read
 * list for standard primaries only, and those are always shareable). */
static void
test_read_set_selection_by_contract(void)
{
   /* v3: unchanged. */
   CHECK(agx_d3dkmt_read_set_names_staging(false));
   CHECK(agx_d3dkmt_read_set_names_bo(false, true, false));   /* mapped, private */
   CHECK(agx_d3dkmt_read_set_names_bo(false, false, true));   /* shared, unmapped */
   CHECK(agx_d3dkmt_read_set_names_bo(false, true, true));
   CHECK(!agx_d3dkmt_read_set_names_bo(false, false, false)); /* private, unmapped */
   /* v6: shared or shareable only; no staging, no mapped pools. */
   CHECK(!agx_d3dkmt_read_set_names_staging(true));
   CHECK(!agx_d3dkmt_read_set_names_bo(true, true, false));
   CHECK(agx_d3dkmt_read_set_names_bo(true, false, true));
   CHECK(agx_d3dkmt_read_set_names_bo(true, true, true));
   CHECK(!agx_d3dkmt_read_set_names_bo(true, false, false));
}

/* Round 3, A3: a v6 record with no read range and one write range is legal
 * for the shared validator (the kernel runs the same code). */
static void
test_v6_blob_without_reads(void)
{
   struct {
      struct agxw_submit_private_v6 h;
      struct agxw_submit_read_range w[1];
   } b;
   memset(&b, 0, sizeof(b));
   b.h.base.version = AGXW_SUBMIT_PRIVATE_VERSION_V6;
   b.h.base.struct_size = sizeof(b.h);
   b.h.base.flags = AGXW_SUBMIT_READ_SET_COMPLETE |
                    AGXW_SUBMIT_PRIMARY_WRITE_SET_COMPLETE;
   b.h.read_range_count = 0;
   b.h.primary_write_range_count = 1;
   b.w[0] = (struct agxw_submit_read_range){0x1500000000ull, 0x4000};
   CHECK_EQ(agxw_submit_private_validate(&b.h.base, (uint32_t)sizeof(b)), 0);
   CHECK(agxw_submit_private_validate(&b.h.base, (uint32_t)sizeof(b) - 1) != 0);
}

/* Round 3, B: the primary-write set's private-helper rule and its causes. */
static void
test_primary_write_private_and_causes(void)
{
   struct agx_primary_write_set s;

   /* B(i): a helper write proven to land in a never-shared driver BO is
    * observed, declares nothing and does not mark the set incomplete. */
   memset(&s, 0, sizeof(s));
   agx_primary_write_note_private(&s, true);
   CHECK(s.observed);
   CHECK(!s.incomplete);
   CHECK_EQ(s.count, 0);
   CHECK_EQ(s.causes, 0);

   /* A helper write whose destination is not proven refuses, by name. */
   memset(&s, 0, sizeof(s));
   agx_primary_write_note_private(&s, false);
   CHECK(s.incomplete);
   CHECK_EQ(s.causes, AGX_PRIMARY_WRITE_CAUSE_HELPER_UNPROVEN);

   /* B(ii): a refusal records its cause; merging keeps every cause. */
   struct agx_primary_write_set a, b;
   memset(&a, 0, sizeof(a));
   memset(&b, 0, sizeof(b));
   agx_primary_write_refuse(&a, AGX_PRIMARY_WRITE_CAUSE_COMPUTE_NO_SCOPE);
   agx_primary_write_refuse(&b, AGX_PRIMARY_WRITE_CAUSE_SHADER_WRITES);
   agx_primary_write_merge(&a, &b);
   CHECK(a.incomplete && a.observed);
   CHECK_EQ(a.causes, AGX_PRIMARY_WRITE_CAUSE_COMPUTE_NO_SCOPE |
                         AGX_PRIMARY_WRITE_CAUSE_SHADER_WRITES);

   /* More than 20 disjoint ranges: incomplete, cause RANGES. */
   memset(&s, 0, sizeof(s));
   for (uint32_t i = 0; i < AGX_PRIMARY_WRITE_RANGES + 1; i++)
      agx_primary_write_add(&s, 0x1500000000ull + (uint64_t)i * 0x10000, 0x4000);
   CHECK(s.incomplete);
   CHECK_EQ(s.causes, AGX_PRIMARY_WRITE_CAUSE_RANGES);
   CHECK_EQ(s.count, AGX_PRIMARY_WRITE_RANGES);

   /* A bad range: incomplete, cause RANGES. Touching ranges merge. */
   memset(&s, 0, sizeof(s));
   agx_primary_write_add(&s, 0, 0x4000);
   CHECK_EQ(s.causes, AGX_PRIMARY_WRITE_CAUSE_RANGES);
   memset(&s, 0, sizeof(s));
   agx_primary_write_add(&s, 0x1500004000ull, 0x4000);
   agx_primary_write_add(&s, 0x1500000000ull, 0x4000);
   CHECK_EQ(s.count, 1);
   CHECK_EQ(s.ranges[0].address, 0x1500000000ull);
   CHECK_EQ(s.ranges[0].size, 0x8000);
   CHECK(!s.incomplete);

   /* Boot 186 regression: suballocated unaligned DXVK staging/render spans
    * must round outward to 16 KiB pages so Contract Rule G1 passes. */
   memset(&s, 0, sizeof(s));
   agx_primary_write_add(&s, 0x1500000100ull, 0x4000);
   CHECK(!s.incomplete);
   CHECK_EQ(s.count, 1);
   CHECK_EQ(s.ranges[0].address, 0x1500000000ull);
   CHECK_EQ(s.ranges[0].size, 0x8000);

   memset(&s, 0, sizeof(s));
   agx_primary_write_add(&s, 0x1500000100ull, 0x40000);
   CHECK(!s.incomplete);
   CHECK_EQ(s.count, 1);
   CHECK_EQ(s.ranges[0].address, 0x1500000000ull);
   CHECK_EQ(s.ranges[0].size, 0x44000);

   /* Two unaligned writes in the same page coalesce to one aligned page. */
   memset(&s, 0, sizeof(s));
   agx_primary_write_add(&s, 0x1500000010ull, 0x10);
   agx_primary_write_add(&s, 0x1500000100ull, 0x100);
   CHECK(!s.incomplete);
   CHECK_EQ(s.count, 1);
   CHECK_EQ(s.ranges[0].address, 0x1500000000ull);
   CHECK_EQ(s.ranges[0].size, 0x4000);

   /* Sub-page address < 0x4000 refuses (aligned_start == 0). */
   memset(&s, 0, sizeof(s));
   agx_primary_write_add(&s, 0x100, 0x40);
   CHECK(s.incomplete);
   CHECK_EQ(s.causes, AGX_PRIMARY_WRITE_CAUSE_RANGES);

   /* Every cause has a name for the log line. */
   CHECK(strcmp(agx_primary_write_cause_name(AGX_PRIMARY_WRITE_CAUSE_HELPER_UNPROVEN),
                "helper-unproven") == 0);
   CHECK(strcmp(agx_primary_write_cause_name(AGX_PRIMARY_WRITE_CAUSE_NOT_OBSERVED),
                "not-observed") == 0);
   CHECK(strcmp(agx_primary_write_cause_name(1u << 31), "unknown") == 0);
}

/* Tight destination byte bounds for hk_CmdCopyImageToBuffer2: a small copy
 * into a large DXVK slab must cover only the written region, never the full
 * slab (which would blow the v6 16,384-page validator cap). */
static void
test_copy_image_to_buffer_bounds(void)
{
   const uint64_t slab = UINT64_C(256) << 20; /* 256 MiB DXVK slab */
   uint64_t lo = 0, hi = 0;

   /* Tightly packed 256x256 RGBA8 at offset 1 MiB inside a 256 MiB slab. */
   CHECK(agx_copy_image_to_buffer_bounds(
      UINT64_C(1) << 20, 0, 0, 256, 256, 1, 1, 1, 1, 1, 4, slab, &lo, &hi));
   CHECK_EQ(lo, UINT64_C(1) << 20);
   CHECK_EQ(hi, (UINT64_C(1) << 20) + 256u * 256u * 4u);

   /* Padded row length (128) and image height (64) across 3 layers of a
    * 100x50 RGBA8 image: last row and last layer do not require trailing pad. */
   CHECK(agx_copy_image_to_buffer_bounds(
      4096, 128, 64, 100, 50, 1, 3, 1, 1, 1, 4, slab, &lo, &hi));
   CHECK_EQ(lo, 4096u);
   CHECK_EQ(hi, 4096u + 2u * (64u * 128u * 4u) + 49u * (128u * 4u) + 100u * 4u);

   /* 3D image (depth = 4, layer_count = 1) with 4x4 BC7 (16 B/block) and
    * non-block-aligned 2x2 mip. */
   CHECK(agx_copy_image_to_buffer_bounds(
      512, 8, 8, 2, 2, 4, 1, 4, 4, 1, 16, slab, &lo, &hi));
   CHECK_EQ(lo, 512u);
   /* row_stride = 2*16 = 32, slice_stride = 2*32 = 64, 3 extra slices + 16 B. */
   CHECK_EQ(hi, 512u + 3u * 64u + 16u);

   /* Single-aspect stencil (1 B/texel) and 3-byte RGB. */
   CHECK(agx_copy_image_to_buffer_bounds(
      16, 0, 0, 17, 3, 1, 1, 1, 1, 1, 1, slab, &lo, &hi));
   CHECK_EQ(lo, 16u);
   CHECK_EQ(hi, 16u + 51u);
   CHECK(agx_copy_image_to_buffer_bounds(
      0, 0, 0, 10, 5, 1, 1, 1, 1, 1, 3, slab, &lo, &hi));
   CHECK_EQ(lo, 0u);
   CHECK_EQ(hi, 150u);

   /* Overflowing stride/extent clamps cleanly to buffer_size. */
   CHECK(agx_copy_image_to_buffer_bounds(
      1024, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, 1,
      1, 1, 1, 16, slab, &lo, &hi));
   CHECK_EQ(lo, 1024u);
   CHECK_EQ(hi, slab);

   /* Region exceeding buffer_size clamps hi to buffer_size. */
   CHECK(agx_copy_image_to_buffer_bounds(
      slab - 64, 0, 0, 64, 64, 1, 1, 1, 1, 1, 4, slab, &lo, &hi));
   CHECK_EQ(lo, slab - 64);
   CHECK_EQ(hi, slab);

   /* Empty regions or offset at/past end return false. */
   CHECK(!agx_copy_image_to_buffer_bounds(
      0, 0, 0, 0, 16, 1, 1, 1, 1, 1, 4, slab, &lo, &hi));
   CHECK(!agx_copy_image_to_buffer_bounds(
      0, 0, 0, 16, 0, 1, 1, 1, 1, 1, 4, slab, &lo, &hi));
   CHECK(!agx_copy_image_to_buffer_bounds(
      0, 0, 0, 16, 16, 0, 1, 1, 1, 1, 4, slab, &lo, &hi));
   CHECK(!agx_copy_image_to_buffer_bounds(
      0, 0, 0, 16, 16, 1, 0, 1, 1, 1, 4, slab, &lo, &hi));
   CHECK(!agx_copy_image_to_buffer_bounds(
      slab, 0, 0, 16, 16, 1, 1, 1, 1, 1, 4, slab, &lo, &hi));
   CHECK(!agx_copy_image_to_buffer_bounds(
      0, 0, 0, 16, 16, 1, 1, 1, 1, 1, 4, 0, &lo, &hi));
}

static void
test_contract_blobs_we_emit(void)
{
   /* Every blob this port hands the kernel must pass the kernel's own
    * validator. Running the miniport's validators here -- rather than a
    * private copy of the rules -- is the point of agxw_contract.c being
    * WDK-free. */
   struct agxw_context_private ctx = {
      .version = AGXW_CONTEXT_PRIVATE_VERSION,
      .struct_size = sizeof(struct agxw_context_private),
      .priority = AGXW_PRIORITY_MEDIUM,
      .usc_exec_base = 0x100000000ull,
   };
   CHECK_EQ(agxw_context_private_validate(&ctx, sizeof(ctx), 0x100000000ull,
                                          0x100000000ull),
            0);

   struct {
      struct agxw_submit_private_v3 header;
      struct agxw_submit_read_range ranges[1];
   } submit = {
      .header = {
         .base = {
            .version = AGXW_SUBMIT_PRIVATE_VERSION_V3,
            .struct_size = sizeof(struct agxw_submit_private_v3),
            .flags = AGXW_SUBMIT_READ_SET_COMPLETE,
         },
         .read_range_count = 1,
      },
      .ranges = {{0x1500000000ull, 0x4000}},
   };
   CHECK_EQ(agxw_submit_private_validate(&submit.header.base,
                                          sizeof(submit)), 0);

   /* A non-zero in_sync_count is rejected: AppleAgxGpu's submit path refuses
    * it (submit.c:629-630) and this front end inherits the gap, so input
    * dependencies go through WaitForSynchronizationObjectFromGpu instead. */
   submit.header.base.in_sync_count = 1;
   CHECK(agxw_submit_private_validate(&submit.header.base,
                                      sizeof(submit)) != 0);

   struct {
      struct agxw_escape_header hdr;
      uint8_t payload[AGXW_PARAMS_GLOBAL_SIZE];
   } esc = {
      .hdr =
         {
            .magic = AGXW_ESCAPE_MAGIC,
            .version = AGXW_ESCAPE_VERSION,
            .op = AGXW_ESC_GET_PARAMS,
            .payload_size = AGXW_PARAMS_GLOBAL_SIZE,
         },
   };
   uint32_t required = 0;
   CHECK_EQ(agxw_escape_validate(&esc.hdr, sizeof(esc), &required), 0);
   CHECK_EQ(required, AGXW_PARAMS_GLOBAL_SIZE);

   struct {
      struct agxw_escape_header hdr;
      uint8_t payload[AGXW_GET_TIME_SIZE];
   } t = {
      .hdr =
         {
            .magic = AGXW_ESCAPE_MAGIC,
            .version = AGXW_ESCAPE_VERSION,
            .op = AGXW_ESC_GET_TIME,
            .payload_size = AGXW_GET_TIME_SIZE,
         },
   };
   CHECK_EQ(agxw_escape_validate(&t.hdr, sizeof(t), &required), 0);
   CHECK_EQ(required, AGXW_GET_TIME_SIZE);
}

/*
 * A shared resource's allocation blob is written by the SHARER. Its size must
 * never size an import on its own: only a size the KMD's allocation confirms
 * may reach the BO, its CPU lock range and its GPU VA range.
 */
static void
test_import_size_is_kmd_bounded(void)
{
   const uint32_t allocation = 0x40000123u;
   const uint32_t shared_wc = AGXW_ALLOC_SHAREABLE;
   const struct agxw_alloc_private blob = {
      .version = AGXW_ALLOC_PRIVATE_VERSION,
      .struct_size = sizeof(struct agxw_alloc_private),
      .size = 0x30000u,
      .flags = shared_wc,
      .align_log2 = 16,
   };
   const struct agx_d3dkmt_allocation_info kmd = {
      .version = AGX_D3DKMT_ALLOCATION_INFO_VERSION,
      .struct_size = sizeof(struct agx_d3dkmt_allocation_info),
      .allocation = allocation,
      .flags = shared_wc,
      .requested_size = 0x30000u,
      .allocation_size = 0x30000u,
   };
   uint64_t size = 0;

   /* The one-allocation shape the KMD planned is accepted as is. */
   CHECK_EQ(agx_d3dkmt_import_size(&blob, &kmd, allocation, &size),
            AGX_D3DKMT_OK);
   CHECK_EQ(size, 0x30000u);

   /* A sharer-inflated size is refused, even within the 64 KiB round-up the
    * KMD applied, and even when it is still page aligned. */
   struct agxw_alloc_private inflated = blob;
   inflated.size = 0x40000u;
   size = 7;
   CHECK_EQ(agx_d3dkmt_import_size(&inflated, &kmd, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(size, 7);
   inflated.size = UINT64_MAX;
   CHECK_EQ(agx_d3dkmt_import_size(&inflated, &kmd, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   inflated.size = 0x30001u;
   CHECK_EQ(agx_d3dkmt_import_size(&inflated, &kmd, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);

   /* Exact means exact: a shrunken claim or a different cache class is a
    * different blob from the one the KMD planned. */
   struct agxw_alloc_private changed = blob;
   changed.size = 0x10000u;
   CHECK_EQ(agx_d3dkmt_import_size(&changed, &kmd, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   changed = blob;
   changed.flags |= AGXW_ALLOC_WRITEBACK;
   CHECK_EQ(agx_d3dkmt_import_size(&changed, &kmd, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);

   /* No KMD reply, a reply for another handle, or a reply in an unknown
    * layout is missing data: fail closed. */
   CHECK_EQ(agx_d3dkmt_import_size(&blob, NULL, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   const struct agx_d3dkmt_allocation_info zero = {0};
   CHECK_EQ(agx_d3dkmt_import_size(&blob, &zero, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   struct agx_d3dkmt_allocation_info bad = kmd;
   bad.allocation = allocation + 1;
   CHECK_EQ(agx_d3dkmt_import_size(&blob, &bad, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   bad = kmd;
   bad.version++;
   CHECK_EQ(agx_d3dkmt_import_size(&blob, &bad, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   bad = kmd;
   bad.struct_size = 24;
   CHECK_EQ(agx_d3dkmt_import_size(&blob, &bad, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);

   /* A reply the KMD could not have produced is not trusted either. */
   bad = kmd;
   bad.allocation_size = 0x34000u; /* not 64 KiB granular */
   CHECK_EQ(agx_d3dkmt_import_size(&blob, &bad, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   bad = kmd;
   bad.requested_size = bad.allocation_size + 1;
   CHECK_EQ(agx_d3dkmt_import_size(&blob, &bad, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   bad = kmd;
   bad.flags = AGXW_ALLOC_VM_PRIVATE;
   changed = blob;
   changed.flags = AGXW_ALLOC_VM_PRIVATE;
   CHECK_EQ(agx_d3dkmt_import_size(&changed, &bad, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);

   /* A KMD round-up covers a smaller exact claim; the BO takes the claim at
    * native-page granularity, never the KMD's padding. */
   struct agx_d3dkmt_allocation_info rounded = kmd;
   rounded.requested_size = 0x24000u;
   rounded.allocation_size = 0x30000u;
   changed = blob;
   changed.size = 0x24000u;
   CHECK_EQ(agx_d3dkmt_import_size(&changed, &rounded, allocation, &size),
            AGX_D3DKMT_OK);
   CHECK_EQ(size, 0x24000u);

   /* Borrowed local allocations: the application's allocationSize must fit. */
   CHECK_EQ(agx_d3dkmt_borrowed_import_size(0x30000u, &kmd, allocation, &size),
            AGX_D3DKMT_OK);
   CHECK_EQ(size, 0x30000u);
   CHECK_EQ(agx_d3dkmt_borrowed_import_size(0x2c001u, &kmd, allocation, &size),
            AGX_D3DKMT_OK);
   CHECK_EQ(size, 0x30000u);
   CHECK_EQ(agx_d3dkmt_borrowed_import_size(0x30001u, &kmd, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_borrowed_import_size(0, &kmd, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_borrowed_import_size(0x10000u, NULL, allocation, &size),
            AGX_D3DKMT_ERR_INVAL);
}

/* ------------------------------------------------------------------------ */
/*
 * VM_STATUS (pending KMD side). A G17 submit the KMD refuses inside its DDI
 * still lets dxgkrnl retire the packet and run the signal queued behind it,
 * so the application's fence signals. The KMD side to come keeps the refusal
 * as a sticky per-device error, answers it through AGX_D3DKMT_ESC_VM_STATUS
 * on the device and advertises AGX_D3DKMT_G17_FEATURE_VM_STATUS. This fake
 * KMD does exactly that; with the bit cleared it is today's 0.19.17.0 KMD,
 * whose escape validator refuses op 3.
 */
#define MODEL_VK_SUCCESS            0
#define MODEL_VK_ERROR_DEVICE_LOST (-4) /* VkResult VK_ERROR_DEVICE_LOST */

struct fake_g17_kmd {
   uint64_t features;  /* GET_PARAMS features word */
   int32_t sticky;     /* the device's sticky submit error */
   int32_t reply_status; /* escape header status the KMD answers with */
   uint32_t device;    /* the device handle the winsys opened */
   unsigned escapes;
   uint32_t last_device;
};

static int
fake_g17_kmd_escape(void *ctx, uint32_t device, void *blob, uint32_t size)
{
   struct fake_g17_kmd *kmd = ctx;
   kmd->escapes++;
   kmd->last_device = device;

   struct agxw_escape_header hdr;
   if (size < sizeof(hdr))
      return -EINVAL;
   memcpy(&hdr, blob, sizeof(hdr));
   /* The KMD side adds op 3 with exactly this payload, answered for the
    * device the escape names. Without the bit it is today's KMD. */
   const bool vm_status =
      (kmd->features & AGX_D3DKMT_G17_FEATURE_VM_STATUS) &&
      hdr.magic == AGXW_ESCAPE_MAGIC && hdr.version == AGXW_ESCAPE_VERSION &&
      hdr.op == AGX_D3DKMT_ESC_VM_STATUS && hdr.reserved == 0 &&
      hdr.payload_size == sizeof(struct agx_d3dkmt_vm_status) &&
      size == sizeof(struct agx_d3dkmt_vm_status_escape);
   if (!vm_status || device == 0 || device != kmd->device)
      return -EINVAL; /* STATUS_INVALID_PARAMETER from the thunk */

   struct agx_d3dkmt_vm_status status;
   memcpy(&status, (uint8_t *)blob + sizeof(hdr), sizeof(status));
   status.error = kmd->sticky;
   hdr.status = kmd->reply_status;
   memcpy((uint8_t *)blob + sizeof(hdr), &status, sizeof(status));
   memcpy(blob, &hdr, sizeof(hdr));
   return 0;
}

static int
fake_g17_winsys_escape(void *ctx, void *blob, uint32_t size)
{
   struct fake_g17_kmd *kmd = ctx;
   return fake_g17_kmd_escape(kmd, kmd->device, blob, size);
}

/*
 * One vkWaitForFences on a fence the refused submit's queued signal wrote:
 * the winsys CPU wait (agx_sync_d3dkmt.c d3dkmt_wait_common, whose decision
 * is agx_d3dkmt_cpu_wait_probe), then vk_fence.c:287-289 calls
 * hk_check_status, whose D3DKMT branch is hk_device.c:532-546: query
 * GET_PARAMS group VM_STATUS only when the published features carry the
 * bit; a failed query or a nonzero error loses the device. The query goes
 * through agx_d3dkmt_query_vm_status, the function d3dkmt_simple_ioctl
 * routes it to.
 */
static int
model_wait_for_fence(uint64_t published, struct fake_g17_kmd *kmd,
                     const volatile uint64_t *fence, uint64_t value)
{
   const volatile uint64_t *current[1] = {fence};
   const uint64_t wanted[1] = {value};
   if (agx_d3dkmt_cpu_wait_probe(current, wanted, 1, false, NULL) !=
       AGX_D3DKMT_CPU_WAIT_SATISFIED)
      return 1; /* would block: not this scenario */

   if (!(published & AGX_D3DKMT_G17_FEATURE_VM_STATUS))
      return MODEL_VK_SUCCESS;
   struct agx_d3dkmt_vm_status status = {.vm_id = 1};
   if (agx_d3dkmt_query_vm_status(published, AGX_D3DKMT_PARAM_GROUP_VM_STATUS,
                                  sizeof(status), &status,
                                  fake_g17_winsys_escape, kmd) != 0)
      return MODEL_VK_ERROR_DEVICE_LOST;
   return status.error ? MODEL_VK_ERROR_DEVICE_LOST : MODEL_VK_SUCCESS;
}

static void
test_vm_status_refused_then_signalled(void)
{
   const uint64_t soft_faults = UINT64_C(1) << 0;
   const uint64_t mirror = UINT64_C(1) << 11;

   /* Published features: base mask on non-G17, plus G17 compute/VM_STATUS
    * bits when a G17 KMD advertises them. */
   for (unsigned bit = 0; bit < 64; ++bit) {
      const uint64_t kmd = UINT64_C(1) << bit;
      CHECK_EQ(agx_d3dkmt_published_features(kmd, false),
               kmd & AGX_D3DKMT_SUPPORTED_FEATURES);
      CHECK_EQ(agx_d3dkmt_published_features(kmd, true),
               kmd & (AGX_D3DKMT_SUPPORTED_FEATURES |
                      AGX_D3DKMT_G17_SUPPORTED_FEATURES));
   }
   CHECK_EQ(agx_d3dkmt_published_features(UINT64_MAX, true),
            AGX_D3DKMT_SUPPORTED_FEATURES | AGX_D3DKMT_G17_SUPPORTED_FEATURES);
   CHECK_EQ(agx_d3dkmt_published_features(soft_faults | mirror, true),
            soft_faults);

   for (unsigned advertised = 0; advertised < 2; ++advertised) {
      struct fake_g17_kmd kmd = {
         .features = soft_faults |
                     (advertised ? AGX_D3DKMT_G17_FEATURE_VM_STATUS : 0),
         .device = 0x40000a42u,
      };
      const uint64_t published =
         agx_d3dkmt_published_features(kmd.features, true);
      CHECK_EQ(published, kmd.features);

      /* Fence N = 7 of the render context. */
      volatile uint64_t fence = 6;
      CHECK_EQ(model_wait_for_fence(published, &kmd, &fence, 7), 1);

      /* The KMD refuses the submit in its DDI and records the refusal;
       * dxgkrnl retires packet 7 anyway and runs the queued signal. */
      kmd.sticky = -5; /* -EIO */
      fence = 7;

      const int result = model_wait_for_fence(published, &kmd, &fence, 7);
      if (advertised) {
         CHECK_EQ(result, MODEL_VK_ERROR_DEVICE_LOST);
         CHECK_EQ(kmd.escapes, 1);
         CHECK_EQ(kmd.last_device, kmd.device);
      } else {
         /* Today's behaviour: the wait succeeds, nothing is asked. */
         CHECK_EQ(result, MODEL_VK_SUCCESS);
         CHECK_EQ(kmd.escapes, 0);
         struct agx_d3dkmt_vm_status status = {.vm_id = 1};
         CHECK_EQ(agx_d3dkmt_query_vm_status(published,
                                             AGX_D3DKMT_PARAM_GROUP_VM_STATUS,
                                             sizeof(status), &status,
                                             fake_g17_winsys_escape, &kmd),
                  AGX_D3DKMT_ERR_INVAL);
         CHECK_EQ(kmd.escapes, 0);
      }
   }

   /* With the bit and no refusal the wait is a plain success. */
   struct fake_g17_kmd clean = {
      .features = soft_faults | AGX_D3DKMT_G17_FEATURE_VM_STATUS,
      .device = 7,
   };
   volatile uint64_t fence = 3;
   CHECK_EQ(model_wait_for_fence(clean.features, &clean, &fence, 3),
            MODEL_VK_SUCCESS);
   CHECK_EQ(clean.escapes, 1);

   /* A KMD that answers with an error status, or a thunk that fails, loses
    * the device (hk_check_status: "VM status query failed"). */
   clean.reply_status = -19; /* -ENODEV */
   CHECK_EQ(model_wait_for_fence(clean.features, &clean, &fence, 3),
            MODEL_VK_ERROR_DEVICE_LOST);
   clean.reply_status = 0;
   clean.device = 0; /* the escape now names the wrong device */
   struct agx_d3dkmt_vm_status status = {.vm_id = 1};
   CHECK(agx_d3dkmt_query_vm_status(clean.features,
                                    AGX_D3DKMT_PARAM_GROUP_VM_STATUS,
                                    sizeof(status), &status,
                                    fake_g17_winsys_escape, &clean) < 0);

   /* The request shape the winsys checks before any escape. */
   clean.device = 7;
   const unsigned before = clean.escapes;
   CHECK_EQ(agx_d3dkmt_query_vm_status(clean.features,
                                       AGX_D3DKMT_PARAM_GROUP_VM_STATUS + 1,
                                       sizeof(status), &status,
                                       fake_g17_winsys_escape, &clean),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_query_vm_status(clean.features,
                                       AGX_D3DKMT_PARAM_GROUP_VM_STATUS,
                                       sizeof(status) - 4, &status,
                                       fake_g17_winsys_escape, &clean),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(agx_d3dkmt_query_vm_status(clean.features,
                                       AGX_D3DKMT_PARAM_GROUP_VM_STATUS,
                                       sizeof(status), NULL,
                                       fake_g17_winsys_escape, &clean),
            AGX_D3DKMT_ERR_INVAL);
   CHECK_EQ(clean.escapes, before);

   /* The blob: zeroed, header set, vm_id carried, 16-byte payload. */
   struct agx_d3dkmt_vm_status_escape esc;
   memset(&esc, 0xa5, sizeof(esc));
   agx_d3dkmt_vm_status_escape_init(&esc, 42);
   CHECK_EQ(esc.hdr.magic, AGXW_ESCAPE_MAGIC);
   CHECK_EQ(esc.hdr.version, AGXW_ESCAPE_VERSION);
   CHECK_EQ(esc.hdr.op, AGX_D3DKMT_ESC_VM_STATUS);
   CHECK_EQ(esc.hdr.payload_size, 16);
   CHECK_EQ(esc.hdr.status, 0);
   CHECK_EQ(esc.hdr.reserved, 0);
   CHECK_EQ(esc.status.vm_id, 42);
   CHECK_EQ(esc.status.flags, 0);
   CHECK_EQ(esc.status.error, 0);
   CHECK_EQ(esc.status.pad, 0);
   CHECK_EQ(sizeof(esc), sizeof(struct agxw_escape_header) + 16);

   /* Escape numbering: VM_STATUS is op 3, the pending allocation query op 4.
    * Up to p2 the allocation query was op 3 as well (32-byte payload). The
    * KMD validator requires each op's exact payload size: whenever it
    * accepts this 16-byte VM_STATUS blob it must refuse a 32-byte op-3 query
    * from such a DLL. Today it refuses all three. */
   CHECK_EQ(AGX_D3DKMT_ESC_VM_STATUS, 3);
   CHECK_EQ(AGX_D3DKMT_ESC_QUERY_ALLOCATION, 4);
   uint32_t required = 0;
   const int vm_ok =
      agxw_escape_validate(&esc.hdr, (uint32_t)sizeof(esc), &required);
   struct {
      struct agxw_escape_header hdr;
      struct agx_d3dkmt_allocation_info info;
   } query = {
      .hdr = {.magic = AGXW_ESCAPE_MAGIC, .version = AGXW_ESCAPE_VERSION,
              .op = 3, /* as p2 sends it */
              .payload_size = sizeof(struct agx_d3dkmt_allocation_info)},
   };
   uint32_t query_required = 0;
   const int old_query_ok = agxw_escape_validate(
      &query.hdr, (uint32_t)sizeof(query), &query_required);
   CHECK(vm_ok != 0 || (required == 16 && old_query_ok != 0));
   query.hdr.op = AGX_D3DKMT_ESC_QUERY_ALLOCATION;
   const int query_ok = agxw_escape_validate(
      &query.hdr, (uint32_t)sizeof(query), &query_required);
   CHECK(query_ok != 0 || query_required == sizeof(query.info));
   CHECK(sizeof(struct agx_d3dkmt_vm_status) !=
         sizeof(struct agx_d3dkmt_allocation_info));
}

static void
test_adapter_identity_and_pdev_selection(void)
{
   /* FM1: Zeroed/incomplete identities must never falsely match. */
   struct agx_d3dkmt_adapter_desc zero_desc = {0};
   CHECK(!agx_d3dkmt_adapter_identity_matches(&zero_desc, 0, 0, 0, 0));
   CHECK(!agx_d3dkmt_adapter_identity_matches(NULL, 0x6031u, 15u, 'C', 0x10u));

   struct agx_d3dkmt_adapter_desc m3_max = {
      .luid = {.LowPart = 0x1111u, .HighPart = 0},
      .chip_id = 0x6031u,
      .gpu_generation = 15u,
      .gpu_variant = 'C',
      .gpu_revision = 0x10u,
   };
   CHECK(agx_d3dkmt_adapter_identity_matches(&m3_max, 0x6031u, 15u, 'C', 0x10u));
   /* FM2: Partial matches (variant/revision/gen/chip mismatch) must reject. */
   CHECK(!agx_d3dkmt_adapter_identity_matches(&m3_max, 0x6031u, 15u, 'S', 0x10u));
   CHECK(!agx_d3dkmt_adapter_identity_matches(&m3_max, 0x6031u, 15u, 'C', 0x20u));
   CHECK(!agx_d3dkmt_adapter_identity_matches(&m3_max, 0x6031u, 16u, 'C', 0x10u));
   CHECK(!agx_d3dkmt_adapter_identity_matches(&m3_max, 0x6030u, 15u, 'C', 0x10u));
   CHECK(!agx_d3dkmt_adapter_identity_matches(&m3_max, 0u, 15u, 'C', 0x10u));
   CHECK(!agx_d3dkmt_adapter_identity_matches(&m3_max, 0x6031u, 0u, 'C', 0x10u));

   /* FM3/FM4/FM5/FM6: D3D12 pds[8] selection prefers d3dkmt, matches full
    * identity across 8 slots, and fails closed when has_identity matches none. */
   struct agx_d3dkmt_pdev_candidate cands[8] = {
      {.is_d3dkmt = false, .chip_id = 0x8152u, .gpu_generation = 18u, .gpu_variant = 'G', .gpu_revision = 0x00u},
      {.is_d3dkmt = true,  .chip_id = 0x6050u, .gpu_generation = 17u, .gpu_variant = 'S', .gpu_revision = 0x00u},
      {.is_d3dkmt = true,  .chip_id = 0x6050u, .gpu_generation = 17u, .gpu_variant = 'C', .gpu_revision = 0x00u},
      {.is_d3dkmt = true,  .chip_id = 0x6050u, .gpu_generation = 17u, .gpu_variant = 'C', .gpu_revision = 0x10u},
      {.is_d3dkmt = true,  .chip_id = 0x8152u, .gpu_generation = 18u, .gpu_variant = 'G', .gpu_revision = 0x00u},
      {.is_d3dkmt = true,  .chip_id = 0x8142u, .gpu_generation = 17u, .gpu_variant = 'G', .gpu_revision = 0x00u},
      {.is_d3dkmt = true,  .chip_id = 0x6031u, .gpu_generation = 15u, .gpu_variant = 'C', .gpu_revision = 0x10u},
      {.is_d3dkmt = true,  .chip_id = 0x8132u, .gpu_generation = 16u, .gpu_variant = 'G', .gpu_revision = 0x00u},
   };

   /* FM3: Same identity in slot 0 (non-d3dkmt) and slot 4 (d3dkmt) -> pick slot 4! */
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x8152u, 18u, 'G', 0x00u), 4);
   /* If only non-d3dkmt matches full identity, still select it. */
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 2, true, 0x8152u, 18u, 'G', 0x00u), 0);

   /* FM2: Same chip_id (0x6050) distinguished by variant and revision. */
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x6050u, 17u, 'S', 0x00u), 1);
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x6050u, 17u, 'C', 0x00u), 2);
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x6050u, 17u, 'C', 0x10u), 3);

   /* FM6: Candidates past old 4-slot cap (slots 5, 6, 7). */
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x8142u, 17u, 'G', 0x00u), 5);
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x6031u, 15u, 'C', 0x10u), 6);
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x8132u, 16u, 'G', 0x00u), 7);

   /* FM4: has_identity == true with no match -> fail closed (-1), never pds[0]! */
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x6020u, 14u, 'S', 0x10u), -1);
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0x6050u, 17u, 'C', 0x20u), -1);
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, true, 0u, 0u, 0u, 0u), -1);

   /* FM5: has_identity == false -> prefer first d3dkmt (slot 1), else slot 0. */
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 8, false, 0u, 0u, 0u, 0u), 1);
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 1, false, 0u, 0u, 0u, 0u), 0);
   CHECK_EQ(agx_d3dkmt_select_pdev(cands, 0, false, 0u, 0u, 0u, 0u), -1);
   CHECK_EQ(agx_d3dkmt_select_pdev(NULL, 4, false, 0u, 0u, 0u, 0u), -1);
}

static void
test_d3d11_gpuva_bits_per_gen(void)
{
   /* FM7: Unknown/missing identity fails safe to 36 bits. */
   CHECK_EQ(agx_d3dkmt_d3d11_gpuva_bits(false, 17u), 36u);
   CHECK_EQ(agx_d3dkmt_d3d11_gpuva_bits(true, 0u), 36u);
   /* FM8: 39-bit G13/G14 adapters get 36 bits per resource. */
   CHECK_EQ(agx_d3dkmt_d3d11_gpuva_bits(true, 13u), 36u);
   CHECK_EQ(agx_d3dkmt_d3d11_gpuva_bits(true, 14u), 36u);
   /* FM9: 42-bit AGX3+ adapters (G15..G18) get 39 bits per resource. */
   CHECK_EQ(agx_d3dkmt_d3d11_gpuva_bits(true, 15u), 39u);
   CHECK_EQ(agx_d3dkmt_d3d11_gpuva_bits(true, 16u), 39u);
   CHECK_EQ(agx_d3dkmt_d3d11_gpuva_bits(true, 17u), 39u);
   CHECK_EQ(agx_d3dkmt_d3d11_gpuva_bits(true, 18u), 39u);
}

static void
test_d3d12_mesh_and_dxr_gating(void)
{
   const uint64_t f_mesh_out = AGX_D3DKMT_G17_FEATURE_RENDER_MESH_OUTPUT;
   const uint64_t f_rres_v2 = AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES_V2;
   const uint64_t f_task_mesh = AGX_D3DKMT_G17_FEATURE_TASK_MESH_STORAGE;
   const uint64_t f_all = f_mesh_out | f_rres_v2 | f_task_mesh;

   /* FM10: Missing identity must fail closed regardless of passed gen/features. */
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(false, 15u, 'C', f_all));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(false, 0u, 0u, f_all));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(false, true, 15u, 'C'));

   /* FM11: AGX2 (G13/G14) never supports mesh or DXR. */
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 13u, 'G', f_all));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 14u, 'S', f_all));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 13u, 'G'));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 14u, 'S'));

   /* FM12: Native G15 (G15G/G15S/G15C) supports mesh; DXR only when env is on.
    * Non-native G15P / G15D are refused. */
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 15u, 'G', 0u));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 15u, 'S', 0u));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 15u, 'C', 0u));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 15u, 'P', f_all));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 15u, 'D', f_all));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 15u, 'C'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 15u, 'S'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 15u, 'G'));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, false, 15u, 'C'));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 15u, 'P'));

   /* FM13: G16 requires RENDER_MESH_OUTPUT; DXR admitted pre-device for G/S/C
    * (refined post-device from Borealis RT extensions). */
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 16u, 'G', 0u));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 16u, 'G', f_rres_v2 | f_task_mesh));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 16u, 'G', f_mesh_out));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 16u, 'S', f_mesh_out));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 16u, 'C', f_mesh_out));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 16u, 'G'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 16u, 'S'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 16u, 'C'));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, false, 16u, 'G'));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 16u, 'P'));

   /* FM14: G17P requires RENDER_MESH_OUTPUT; M5 (G17G/S/C/D) requires BOTH
    * RENDER_RESOURCES_V2 and TASK_MESH_STORAGE. Cross-gen DXR admitted
    * pre-device for G17P and M5 (G/S/C/D), refined post-device by Borealis. */
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'P', 0u));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'P', f_mesh_out));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'G', 0u));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'G', f_mesh_out));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'G', f_rres_v2));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'G', f_task_mesh));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'G', f_rres_v2 | f_task_mesh));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'S', f_rres_v2 | f_task_mesh));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'C', f_rres_v2 | f_task_mesh));
   CHECK(agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'D', f_rres_v2 | f_task_mesh));
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 17u, 'A', f_all));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 17u, 'P'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 17u, 'G'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 17u, 'S'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 17u, 'C'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 17u, 'D'));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 17u, 'A'));

   /* FM15: G18+ (M6) keeps mesh gated off until AGX3D native mesh lowering
    * lands in Borealis; DXR is admitted pre-device for G/S/C/D. */
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(true, 18u, 'G', f_all));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 18u, 'G'));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 18u, 'C'));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, false, 18u, 'G'));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device(true, true, 18u, 'A'));
}

static void
test_d3d12_sample_positions_gating(void)
{
   const uint64_t f_sl = AGX_D3DKMT_G17_FEATURE_G18_SAMPLE_LOCATIONS;
   const uint64_t f_other_g18 =
      AGX_D3DKMT_G17_FEATURE_G18_GRAPHICS_SCRATCH |
      AGX_D3DKMT_G17_FEATURE_G18_NATIVE_TILE_SAMPLES |
      AGX_D3DKMT_G17_FEATURE_G18_COMPUTE_RESOURCES |
      AGX_D3DKMT_G17_FEATURE_G18_LAYERED_MSAA_48B |
      AGX_D3DKMT_G17_FEATURE_G18_PARTIAL_DEPTH_STORE |
      AGX_D3DKMT_G17_FEATURE_G18_GRAPHICS_SCRATCH_WIDE;

   /* FM16: Missing or zeroed adapter identity fails closed. */
   CHECK(!agx_d3dkmt_d3d12_sample_positions_supported(false, 15u, f_sl));
   CHECK(!agx_d3dkmt_d3d12_sample_positions_supported(false, 18u, f_sl));
   CHECK(!agx_d3dkmt_d3d12_sample_positions_supported(true, 0u, f_sl));

   /* FM17: Pre-G18 adapters (G13..G17) unconditionally support Tier 1 even
    * when G18_SAMPLE_LOCATIONS is clear. */
   CHECK(agx_d3dkmt_d3d12_sample_positions_supported(true, 13u, 0u));
   CHECK(agx_d3dkmt_d3d12_sample_positions_supported(true, 14u, 0u));
   CHECK(agx_d3dkmt_d3d12_sample_positions_supported(true, 15u, 0u));
   CHECK(agx_d3dkmt_d3d12_sample_positions_supported(true, 16u, 0u));
   CHECK(agx_d3dkmt_d3d12_sample_positions_supported(true, 17u, 0u));

   /* FM18: G18+ (M6) without G18_SAMPLE_LOCATIONS stays gated off even if
    * every other G18 feature bit is advertised. */
   CHECK(!agx_d3dkmt_d3d12_sample_positions_supported(true, 18u, 0u));
   CHECK(!agx_d3dkmt_d3d12_sample_positions_supported(true, 18u, f_other_g18));
   CHECK(!agx_d3dkmt_d3d12_sample_positions_supported(true, 19u, f_other_g18));

   /* FM19: G18+ with G18_SAMPLE_LOCATIONS advertises Tier 1. */
   CHECK(agx_d3dkmt_d3d12_sample_positions_supported(true, 18u, f_sl));
   CHECK(agx_d3dkmt_d3d12_sample_positions_supported(true, 18u,
                                                     f_other_g18 | f_sl));
   CHECK(agx_d3dkmt_d3d12_sample_positions_supported(true, 19u, f_sl));
}

static void
test_write_watch_and_granular_sync(void)
{
   /* Native WDDM WriteWatch admission rules. */
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      64u * 1024u, AGX_D3DKMT_BO_WRITEBACK, AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(agx_d3dkmt_bo_wants_write_watch(
      256u * 1024u, AGX_D3DKMT_BO_WRITEBACK, AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      512u * 1024u, 0u, AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(agx_d3dkmt_bo_wants_write_watch(
      1024u * 1024u, 0u, AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(agx_d3dkmt_bo_wants_write_watch(
      256u * 1024u * 1024u, 0u, AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   /* Shared, shareable, primary, non-CPU-map, explicit-sync, readonly, exec,
    * no-ambient-read, GPU-cached, or external allocations must opt out. */
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_SHARED, AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_SHAREABLE,
      AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_PRIMARY, AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_NO_CPU_MAP,
      AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC,
      AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_READONLY,
      AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_EXEC, AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_NO_AMBIENT_CPU_READ,
      AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_GPU_CACHED,
      AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_EXTERNAL_CPU_MAP,
      AGX_D3DKMT_EXTERNAL_MEMORY_NONE));
   CHECK(!agx_d3dkmt_bo_wants_write_watch(
      4u * 1024u * 1024u, AGX_D3DKMT_BO_WRITEBACK | AGX_D3DKMT_BO_EXTERNAL_CPU_MAP,
      AGX_D3DKMT_EXTERNAL_MEMORY_NONE));

   /* Granular shadow-sync submit flag selection & legacy fallback. */
   CHECK_EQ(AGXW_IDENTITY_FEAT_DIRECT_WB_COHERENT, UINT64_C(1) << 55);
   CHECK_EQ(AGXW_IDENTITY_FEAT_KMD_WB_OVERFLOW_CLEAN, UINT64_C(1) << 56);
   CHECK_EQ(AGXW_IDENTITY_FEAT_GRANULAR_SHADOW_SYNC, UINT64_C(1) << 57);
   CHECK_EQ(AGXW_IDENTITY_FEAT_DIRECT_WB_CLEAN, UINT64_C(1) << 58);
   CHECK_EQ((AGXW_IDENTITY_FEAT_DIRECT_WB_COHERENT |
             AGXW_IDENTITY_FEAT_KMD_WB_OVERFLOW_CLEAN) &
               (AGXW_IDENTITY_FEAT_GRANULAR_SHADOW_SYNC |
                AGXW_IDENTITY_FEAT_DIRECT_WB_CLEAN |
                AGXW_IDENTITY_FEAT_D3D11_TEST |
                AGXW_IDENTITY_FEAT_D3D11_PRESENT |
                AGXW_IDENTITY_FEAT_D3D11_ALL |
                AGXW_IDENTITY_FEAT_D3D11_UMD |
                AGXW_IDENTITY_FEAT_GATE_POLICY),
            0u);
   CHECK(agx_d3dkmt_submit_sync_flags(false, false, false, false) == 0u);
   CHECK(agx_d3dkmt_submit_sync_flags(true, false, false, false) == 0u);
   CHECK(agx_d3dkmt_submit_sync_flags(false, false, false, true) ==
         AGXW_SUBMIT_SYNC_EXPLICIT_CPU_SHADOWS);
   CHECK(agx_d3dkmt_submit_sync_flags(true, false, false, true) ==
         AGXW_SUBMIT_SYNC_WC_SHADOWS);
   CHECK(agx_d3dkmt_submit_sync_flags(true, false, true, false) ==
         AGXW_SUBMIT_SYNC_WB_SHADOWS);
   CHECK(agx_d3dkmt_submit_sync_flags(true, true, false, false) ==
         AGXW_SUBMIT_SYNC_EXPLICIT_ONLY);
   CHECK(agx_d3dkmt_submit_sync_flags(true, true, false, true) ==
         (AGXW_SUBMIT_SYNC_EXPLICIT_ONLY | AGXW_SUBMIT_SYNC_WC_SHADOWS));

   /* 4 KiB -> 16 KiB UAT coalescing (unsorted, same-UAT-page dedup,
    * adjacent UAT merge, out-of-bounds ignore, capacity fold). */
   const uintptr_t base = (uintptr_t)0x10000000u;
   void *addrs[] = {
      (void *)(base + 0x25000u), /* UAT page 0x24000..0x28000 */
      (void *)(base + 0x1000u),  /* UAT page 0x00000..0x04000 */
      (void *)(base + 0x3000u),  /* same UAT page 0x00000..0x04000 */
      (void *)(base + 0x4000u),  /* adjacent UAT page 0x04000..0x08000 -> merge! */
      (void *)(base - 0x1000u),  /* below base: ignored */
      (void *)(base + 0x40000u), /* at bo_size: ignored */
   };
   struct agx_d3dkmt_ww_span spans[4];
   size_t n = agx_d3dkmt_coalesce_write_watch_pages(
      base, 0x40000u, 4096u, addrs, sizeof(addrs) / sizeof(addrs[0]), spans, 4u);
   CHECK(n == 2u);
   CHECK(spans[0].offset == 0x0u && spans[0].length == 0x8000u);
   CHECK(spans[1].offset == 0x24000u && spans[1].length == 0x4000u);

   /* Capacity fold: 3 disjoint UAT spans into cap=2 folds tail conservatively. */
   void *addrs2[] = {
      (void *)(base + 0x00000u),
      (void *)(base + 0x10000u),
      (void *)(base + 0x30000u),
   };
   n = agx_d3dkmt_coalesce_write_watch_pages(
      base, 0x40000u, 4096u, addrs2, 3u, spans, 2u);
   CHECK(n == 2u);
   CHECK(spans[0].offset == 0x0u && spans[0].length == 0x4000u);
   CHECK(spans[1].offset == 0x10000u && spans[1].length == 0x24000u);
}

static void
test_triton_bridge_module_probe_order(void)
{
   const char *names[4] = {0};
   size_t n;

   /* FM-B1/FM-B3: Base module first (preserving classic single-DLL Triton),
    * followed by the active build architecture's suffixed DLL before
    * cross-arch fallbacks. */
   n = agx_d3dkmt_bridge_module_names(AGX_D3DKMT_BRIDGE_ARCH_ARM64,
                                      "AuroraD3D11Triton.dll", names);
   CHECK_EQ(n, 4u);
   CHECK(strcmp(names[0], "AuroraD3D11Triton.dll") == 0);
   CHECK(strcmp(names[1], "AuroraD3D11Triton_arm64.dll") == 0);
   CHECK(strcmp(names[2], "AuroraD3D11Triton_ec.dll") == 0);
   CHECK(strcmp(names[3], "AuroraD3D11Triton_x86.dll") == 0);

   n = agx_d3dkmt_bridge_module_names(AGX_D3DKMT_BRIDGE_ARCH_ARM64EC,
                                      "AuroraD3D11Triton.dll", names);
   CHECK_EQ(n, 4u);
   CHECK(strcmp(names[0], "AuroraD3D11Triton.dll") == 0);
   CHECK(strcmp(names[1], "AuroraD3D11Triton_ec.dll") == 0);
   CHECK(strcmp(names[2], "AuroraD3D11Triton_arm64.dll") == 0);
   CHECK(strcmp(names[3], "AuroraD3D11Triton_x86.dll") == 0);

   n = agx_d3dkmt_bridge_module_names(AGX_D3DKMT_BRIDGE_ARCH_X86,
                                      "AuroraD3D11Triton.dll", names);
   CHECK_EQ(n, 4u);
   CHECK(strcmp(names[0], "AuroraD3D11Triton.dll") == 0);
   CHECK(strcmp(names[1], "AuroraD3D11Triton_x86.dll") == 0);
   CHECK(strcmp(names[2], "AuroraD3D11Triton_ec.dll") == 0);
   CHECK(strcmp(names[3], "AuroraD3D11Triton_arm64.dll") == 0);

   /* NULL base falls back to canonical AuroraD3D11Triton.dll; NULL out is 0. */
   n = agx_d3dkmt_bridge_module_names(AGX_D3DKMT_BRIDGE_ARCH_OTHER, NULL, names);
   CHECK_EQ(n, 4u);
   CHECK(strcmp(names[0], "AuroraD3D11Triton.dll") == 0);
   CHECK_EQ(agx_d3dkmt_bridge_module_names(AGX_D3DKMT_BRIDGE_ARCH_ARM64,
                                           "AuroraD3D11Triton.dll", NULL),
            0u);
}

static void
test_luid_adapter_and_pdev_selection(void)
{
   /* Two adapters with identical chip/gen/var/rev but distinct LUIDs. */
   struct agx_d3dkmt_adapter_desc descs[3] = {
      {.luid = {0x1001u, 0}, .chip_id = 0x8142u, .gpu_generation = 17u, .gpu_variant = 'G', .gpu_revision = 0x00u},
      {.luid = {0x2002u, 0}, .chip_id = 0x8142u, .gpu_generation = 17u, .gpu_variant = 'G', .gpu_revision = 0x00u},
      {.luid = {0x3003u, 1}, .chip_id = 0x8152u, .gpu_generation = 18u, .gpu_variant = 'G', .gpu_revision = 0x00u},
   };
   struct agx_kmt_luid resolved = {0, 0};

   /* Unique identity match resolves exact LUID. */
   CHECK(agx_d3dkmt_resolve_unique_adapter_luid(
      descs, 3u, 0x8152u, 18u, 'G', 0x00u, &resolved));
   CHECK_EQ(resolved.LowPart, 0x3003u);
   CHECK_EQ((uint32_t)resolved.HighPart, 1u);

   /* Ambiguous (duplicate identity) must NOT guess an LUID. */
   CHECK(!agx_d3dkmt_resolve_unique_adapter_luid(
      descs, 3u, 0x8142u, 17u, 'G', 0x00u, &resolved));
   /* Missing identity must fail closed. */
   CHECK(!agx_d3dkmt_resolve_unique_adapter_luid(
      descs, 3u, 0x6031u, 15u, 'C', 0x10u, &resolved));
   CHECK(!agx_d3dkmt_resolve_unique_adapter_luid(
      NULL, 3u, 0x8152u, 18u, 'G', 0x00u, &resolved));

   /* FM-E2: D3D11 LUID-or-identity matcher discriminates identical-chip adapters
    * by LUID when has_luid is true, and enforces identity cross-check. */
   CHECK(!agx_d3dkmt_adapter_matches_luid_or_identity(
      &descs[0], true, (struct agx_kmt_luid){0x2002u, 0},
      true, 0x8142u, 17u, 'G', 0x00u));
   CHECK(agx_d3dkmt_adapter_matches_luid_or_identity(
      &descs[1], true, (struct agx_kmt_luid){0x2002u, 0},
      true, 0x8142u, 17u, 'G', 0x00u));
   /* Matching LUID with mismatched identity fails closed. */
   CHECK(!agx_d3dkmt_adapter_matches_luid_or_identity(
      &descs[1], true, (struct agx_kmt_luid){0x2002u, 0},
      true, 0x8152u, 18u, 'G', 0x00u));
   /* LUID-only match when has_identity is false succeeds on exact LUID. */
   CHECK(agx_d3dkmt_adapter_matches_luid_or_identity(
      &descs[2], true, (struct agx_kmt_luid){0x3003u, 1},
      false, 0u, 0u, 0u, 0u));
   /* Neither LUID nor identity admits any non-NULL adapter descriptor. */
   CHECK(agx_d3dkmt_adapter_matches_luid_or_identity(
      &descs[0], false, (struct agx_kmt_luid){0, 0},
      false, 0u, 0u, 0u, 0u));
   CHECK(!agx_d3dkmt_adapter_matches_luid_or_identity(
      NULL, false, (struct agx_kmt_luid){0, 0},
      false, 0u, 0u, 0u, 0u));

   /* FM-D1/FM-D2: D3D12 pdev selection disambiguates identical-chip pdevs by
    * exact LUID, prefers is_d3dkmt, and fails closed on missing LUID. */
   struct agx_d3dkmt_pdev_candidate cands[4] = {
      {.is_d3dkmt = true,  .has_luid = true, .luid = {0x1001u, 0}, .chip_id = 0x8142u, .gpu_generation = 17u, .gpu_variant = 'G', .gpu_revision = 0x00u},
      {.is_d3dkmt = false, .has_luid = true, .luid = {0x2002u, 0}, .chip_id = 0x8142u, .gpu_generation = 17u, .gpu_variant = 'G', .gpu_revision = 0x00u},
      {.is_d3dkmt = true,  .has_luid = true, .luid = {0x2002u, 0}, .chip_id = 0x8142u, .gpu_generation = 17u, .gpu_variant = 'G', .gpu_revision = 0x00u},
      {.is_d3dkmt = true,  .has_luid = true, .luid = {0x3003u, 1}, .chip_id = 0x8152u, .gpu_generation = 18u, .gpu_variant = 'G', .gpu_revision = 0x00u},
   };
   CHECK_EQ(agx_d3dkmt_select_pdev_luid(
      cands, 4u, true, (struct agx_kmt_luid){0x2002u, 0},
      true, 0x8142u, 17u, 'G', 0x00u), 2);
   CHECK_EQ(agx_d3dkmt_select_pdev_luid(
      cands, 4u, true, (struct agx_kmt_luid){0x1001u, 0},
      true, 0x8142u, 17u, 'G', 0x00u), 0);
   /* LUID match without identity check still picks exact LUID. */
   CHECK_EQ(agx_d3dkmt_select_pdev_luid(
      cands, 4u, true, (struct agx_kmt_luid){0x3003u, 1},
      false, 0u, 0u, 0u, 0u), 3);
   /* Missing LUID fails closed (-1), never falls back to pds[0]! */
   CHECK_EQ(agx_d3dkmt_select_pdev_luid(
      cands, 4u, true, (struct agx_kmt_luid){0x9999u, 0},
      true, 0x8142u, 17u, 'G', 0x00u), -1);
   /* LUID match with conflicting identity tuple fails closed (-1). */
   CHECK_EQ(agx_d3dkmt_select_pdev_luid(
      cands, 4u, true, (struct agx_kmt_luid){0x3003u, 1},
      true, 0x8142u, 17u, 'G', 0x00u), -1);
}

static void
test_d3d12_dxr_kmd_feature_gating(void)
{
   const uint64_t f_gen1_rt =
      AGX_D3DKMT_G17_FEATURE_EXACT_PRIOR_BARRIERS |
      AGX_D3DKMT_G17_FEATURE_RENDER_RAY_QUERY;
   const uint64_t f_gen1_rq_res =
      AGX_D3DKMT_G17_FEATURE_RAY_QUERY_RESOURCES |
      AGX_D3DKMT_G17_FEATURE_COMPUTE_RESOURCES |
      AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES |
      AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES_V2 |
      AGX_D3DKMT_G17_FEATURE_EXACT_PRIOR_BARRIERS;
   const uint64_t f_comp_res = AGX_D3DKMT_G17_FEATURE_COMPUTE_RESOURCES;

   /* FM-D5: M1/M2 (G13/G14) never advertise DXR. */
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(
      true, true, 13u, 'G', f_gen1_rt | f_comp_res));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(
      true, true, 14u, 'C', f_gen1_rt | f_comp_res));

   /* G15 (M3 G/S/C) has software fallback on Win32, so kmd_features=0 works. */
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 15u, 'G', 0u));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 15u, 'S', 0u));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 15u, 'C', 0u));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, false, 15u, 'C', f_gen1_rt));

   /* G16 (M4 G/S/C) and G17P require GEN1 RT kernel features (no Win32 SW RT). */
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 16u, 'G', 0u));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(
      true, true, 16u, 'G', AGX_D3DKMT_G17_FEATURE_RENDER_RAY_QUERY));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 16u, 'G', f_gen1_rt));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 16u, 'S', f_gen1_rt));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 16u, 'C', f_gen1_rq_res));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 17u, 'P', 0u));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 17u, 'P', f_gen1_rt));

   /* M5 (G17G/S/C/D) requires COMPUTE_RESOURCES (matching hk_m5_rt_supported). */
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 17u, 'G', 0u));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 17u, 'G', f_comp_res));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 17u, 'S', f_comp_res));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 17u, 'C', f_comp_res));
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 17u, 'D', f_comp_res));

   /* M6 (G18G) exposes RT pipeline unconditionally via AGX3D path. */
   CHECK(agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, true, 18u, 'G', 0u));
   CHECK(!agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(true, false, 18u, 'G', 0u));

   /* FM-D6: Unadmitted G16 variant rejected for mesh even with RENDER_MESH_OUTPUT. */
   CHECK(!agx_d3dkmt_d3d12_mesh_supported_pre_device(
      true, 16u, 'A', AGX_D3DKMT_G17_FEATURE_RENDER_MESH_OUTPUT));
}

static void
test_avd_hw_version_and_caps_ready(void)
{
   /* FM-E3: Pre-Rev4 AVD (M1/M2) uses START_REV1 (bit 8); Rev 4+ (M3/M4/M5/M6)
    * and legacy HwVersion==0 use START_REV4 (bit 9). */
   CHECK_EQ(agx_d3dkmt_avd_exec_start_flag(0x00010000u), AGX_AVD_OP_EXEC_START_REV1);
   CHECK_EQ(agx_d3dkmt_avd_exec_start_flag(0x00020010u), AGX_AVD_OP_EXEC_START_REV1);
   CHECK_EQ(agx_d3dkmt_avd_exec_start_flag(0x00030000u), AGX_AVD_OP_EXEC_START_REV1);
   CHECK_EQ(agx_d3dkmt_avd_exec_start_flag(0x00040000u), AGX_AVD_OP_EXEC_START_REV4);
   CHECK_EQ(agx_d3dkmt_avd_exec_start_flag(0x00040020u), AGX_AVD_OP_EXEC_START_REV4);
   CHECK_EQ(agx_d3dkmt_avd_exec_start_flag(0x00040030u), AGX_AVD_OP_EXEC_START_REV4);
   CHECK_EQ(agx_d3dkmt_avd_exec_start_flag(0x00050000u), AGX_AVD_OP_EXEC_START_REV4);
   CHECK_EQ(agx_d3dkmt_avd_exec_start_flag(0u), AGX_AVD_OP_EXEC_START_REV4);

   /* FM-E4: Ready requires Ready!=0 AND (QfwActive!=0 OR DIRECT_HOST quirk). */
   CHECK(!agx_d3dkmt_avd_caps_ready(0u, 1u, 0u));
   CHECK(!agx_d3dkmt_avd_caps_ready(0u, 0u, AGX_AVD_QUIRK_DIRECT_HOST));
   CHECK(!agx_d3dkmt_avd_caps_ready(1u, 0u, 0u));
   CHECK(agx_d3dkmt_avd_caps_ready(1u, 1u, 0u));
   CHECK(agx_d3dkmt_avd_caps_ready(1u, 0u, AGX_AVD_QUIRK_DIRECT_HOST));
   CHECK(agx_d3dkmt_avd_caps_ready(1u, 1u, AGX_AVD_QUIRK_DIRECT_HOST));
}

int
main(void)
{
   test_handle_pool_is_dense();
   test_cpu_visible_executable_flags();
   test_bind_plain();
   test_bind_unbind();
   test_bind_alignment_is_rejected();
   test_bind_single_page_is_one_op();
   test_bind_write_only_and_usc();
   test_conservative_write_set_excludes_usc();
   test_production_bind_policy_guard();
   test_bind_rejects_kernel_carveout();
   test_va_split_carveout();
   test_bind_sizing_and_overflow();
   test_binary_sync_epoch();
   test_shared_binary_sync_move();
   test_sync_current_takes_the_max();
   test_timeout_conversion();
   test_first_signaled();
   test_cpu_wait_probe();
   test_cpu_wait_probe_is_reentrant();
   test_identity_parsing();
   test_alloc_flags();
   test_read_range_canonicalization();
   test_read_set_selection_by_contract();
   test_v6_blob_without_reads();
   test_primary_write_private_and_causes();
   test_copy_image_to_buffer_bounds();
   test_contract_blobs_we_emit();
   test_import_size_is_kmd_bounded();
   test_vm_status_refused_then_signalled();
   test_adapter_identity_and_pdev_selection();
   test_d3d11_gpuva_bits_per_gen();
   test_d3d12_mesh_and_dxr_gating();
   test_d3d12_sample_positions_gating();
   test_write_watch_and_granular_sync();
   test_triton_bridge_module_probe_order();
   test_luid_adapter_and_pdev_selection();
   test_d3d12_dxr_kmd_feature_gating();
   test_avd_hw_version_and_caps_ready();

   if (failures) {
      fprintf(stderr, "agx_d3dkmt_core: %d/%d checks FAILED\n", failures,
              checks);
      return 1;
   }

   printf("agx_d3dkmt_core: %d checks passed\n", checks);
   return 0;
}
