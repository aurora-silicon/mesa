/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 raytracing state objects (DXR pipelines and collections) on
 * Honeykrisp's VK_KHR_ray_tracing_pipeline.
 *
 * Shader identifiers.  A D3D12 shader identifier is the 32-byte Vulkan
 * shader-group handle.  Honeykrisp's handle is a device-unique 32-bit group
 * number followed by zeroes, and with shader-group-handle capture/replay the
 * pipeline creator chooses that number.  Every general shader (ray
 * generation, miss, callable) and every hit group gets a process-unique
 * number where it is defined (a collection, a pipeline or an
 * AddToStateObject addition), and every VkPipeline that later links it
 * replays the same number.  So identifiers exist before any VkPipeline does
 * (collections have none), are byte-identical in every pipeline that links
 * a collection, and survive AddToStateObject.  The identifier storage is
 * refcounted and shared, so the returned pointers are identical as well.
 *
 * Shader tables.  Honeykrisp's handle size (32), handle alignment (32) and
 * base alignment (64) equal D3D12's identifier size, record alignment and
 * table alignment, and in both APIs the shader record directly follows the
 * handle, so DispatchRays hands the application's tables to
 * vkCmdTraceRaysKHR by address, untranslated.
 *
 * Local root signatures.  dxil-spirv lays local root arguments out in the
 * ShaderRecordBufferKHR block exactly as D3D12 lays them out after the
 * identifier (constants 4-byte aligned, descriptors and tables 8-byte
 * aligned).  Local root CBV/SRV/UAV are read as raw addresses from the
 * record.  Local descriptor tables index the bound descriptor heap: a GPU
 * descriptor handle is heap base | index * 128 with a zero low word, so
 * dxil-spirv's (low word >> 7) is the heap index, and the resource is
 * fetched through the same direct-heap bindings SM 6.6 ResourceDescriptorHeap
 * uses.  Local static samplers become immutable samplers.
 *
 * Global root signatures.  All shaders of a pipeline share one descriptor
 * set layout and push-constant range, built by the remappers ordinary PSOs
 * use (aurora_d3d12_shader_remap_binding), so the command list binds them
 * with aurora_d3d12_cmdlist_bind_rt_resources() from the compute root
 * arguments.  Shaders may name different global root signatures (DXR 1.1);
 * each is compiled against its own and the one bound at DispatchRays decides.
 *
 * Collections keep their parsed definitions (library bytecode, exports, hit
 * groups, resolved associations) and are compiled when a pipeline links
 * them.  AddToStateObject rebuilds the whole pipeline from the parent's
 * definitions plus the additions.
 *
 * Limits.  Honeykrisp unrolls recursion into one megakernel and reports
 * maxRayRecursionDepth 3 on G15; deeper MaxTraceRecursionDepth requests are
 * clamped (applications commonly declare more than they trace).  Pipeline
 * stack size is static scratch in the megakernel, so SetPipelineStackSize
 * is recorded and reported back but changes nothing.  DispatchRays inside
 * bundles is not recorded.
 */

#include "aurora_d3d12.h"

#if !defined(AURORA_D3D12_HAVE_DXIL_SPIRV) || !AURORA_D3D12_HAVE_DXIL_SPIRV
#error "AuroraD3D12 requires dxil-spirv (-Daurora-d3d12-dxil-spirv-inc and -Daurora-d3d12-dxil-spirv-libdir)"
#endif
#include <dxil_spirv_c.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define RT_ALL_STAGES                                                         \
   (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |         \
    VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |       \
    VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)

#define RT_IDENT_SIZE 32u

/* Bindings this file adds itself (local static samplers) use this table
 * offset so the shared remappers never coalesce with them; their root
 * parameter index is UINT32_MAX, which the descriptor materializer skips. */
#define RT_LOCAL_SAMPLER_TABLE_OFFSET (UINT32_MAX - 1u)

/* =========================================================================
 * Refcounted pieces shared between collections, pipelines and additions
 * ========================================================================= */
struct rt_blob {
   volatile LONG ref;
   size_t size;
   bool is_raw_dxil;
   uint8_t data[];
};

struct rt_ident {
   volatile LONG ref;
   uint32_t handle;
   uint64_t bytes[RT_IDENT_SIZE / sizeof(uint64_t)];
};

static volatile LONG g_rt_next_handle;

static struct rt_blob *
rt_blob_create(const void *data, size_t size, bool is_raw_dxil)
{
   struct rt_blob *b = (struct rt_blob *)malloc(sizeof(*b) + size);
   if (!b)
      return NULL;
   b->ref = 1;
   b->size = size;
   b->is_raw_dxil = is_raw_dxil;
   memcpy(b->data, data, size);
   return b;
}

static struct rt_blob *
rt_blob_ref(struct rt_blob *b)
{
   if (b)
      InterlockedIncrement(&b->ref);
   return b;
}

static void
rt_blob_unref(struct rt_blob *b)
{
   if (b && InterlockedDecrement(&b->ref) == 0)
      free(b);
}

static struct rt_ident *
rt_ident_create(void)
{
   struct rt_ident *id = (struct rt_ident *)calloc(1, sizeof(*id));
   if (!id)
      return NULL;
   id->ref = 1;
   uint32_t h = (uint32_t)InterlockedIncrement(&g_rt_next_handle);
   if (h == 0)
      h = (uint32_t)InterlockedIncrement(&g_rt_next_handle);
   id->handle = h;
   /* Honeykrisp's layout: little-endian group number, then zeroes. */
   uint8_t *bytes = (uint8_t *)id->bytes;
   bytes[0] = (uint8_t)(h >> 0);
   bytes[1] = (uint8_t)(h >> 8);
   bytes[2] = (uint8_t)(h >> 16);
   bytes[3] = (uint8_t)(h >> 24);
   return id;
}

static struct rt_ident *
rt_ident_ref(struct rt_ident *id)
{
   if (id)
      InterlockedIncrement(&id->ref);
   return id;
}

static void
rt_ident_unref(struct rt_ident *id)
{
   if (id && InterlockedDecrement(&id->ref) == 0)
      free(id);
}

/* =========================================================================
 * State object definitions
 * ========================================================================= */
struct rt_shader {
   WCHAR *name;                  /* D3D12 export name */
   char *entry;                  /* function name inside the library */
   struct rt_blob *lib;
   VkShaderStageFlagBits stage;
   struct aurora_d3d12_rootsig *local_rs;
   struct aurora_d3d12_rootsig *global_rs; /* NULL: the state object's */
   bool has_local_assoc;
   /* The runtime's summary flags this export unresolved (a collection that
    * defers dependencies to the pipeline): no identifier in this object. */
   bool unresolved;
   struct rt_ident *ident;       /* general shaders only */
};

struct rt_hit_group {
   WCHAR *name;
   D3D12DDI_HIT_GROUP_TYPE type;
   WCHAR *ahit;
   WCHAR *chit;
   WCHAR *isec;
   struct aurora_d3d12_rootsig *local_rs; /* association made on the group */
   struct rt_ident *ident;
};

/* One VkPipeline group of a linked pipeline. */
struct rt_group {
   struct rt_ident *ident;       /* borrowed from the shader / hit group */
   uint32_t shader;              /* general: rt_shader index */
   uint32_t hit_group;           /* hit group: rt_hit_group index */
   bool is_hit_group;
   uint32_t stack_general;
   uint32_t stack_chit;
   uint32_t stack_ahit;
   uint32_t stack_isec;
};

struct rt_local_sampler {
   uint32_t binding;
   VkSampler sampler;
};

struct aurora_d3d12_state_object {
   struct aurora_d3d12_device *dev;
   D3D12DDI_STATE_OBJECT_TYPE type;
   uint32_t so_flags;

   struct rt_shader *shaders;
   uint32_t num_shaders;
   uint32_t cap_shaders;
   struct rt_hit_group *hit_groups;
   uint32_t num_hit_groups;
   uint32_t cap_hit_groups;

   struct aurora_d3d12_rootsig *global_rs;
   struct aurora_d3d12_rootsig *only_local_rs; /* default association fallback */
   uint32_t num_local_rs_subobjects;
   bool had_summary;
   uint32_t max_payload;
   uint32_t max_attribs;
   uint32_t max_recursion;
   uint32_t pipeline_flags;

   /* Linked executable (RAYTRACING_PIPELINE only). */
   struct aurora_d3d12_pso *pso;
   VkPipeline pipeline;
   struct rt_group *groups;
   uint32_t num_groups;
   struct rt_local_sampler *local_samplers;
   uint32_t num_local_samplers;
   uint32_t default_stack_size;
   uint32_t pipeline_stack_size;
   bool stack_size_set;
};

/* =========================================================================
 * Small helpers
 * ========================================================================= */
static WCHAR *
rt_wcsdup(const WCHAR *s)
{
   if (!s)
      return NULL;
   size_t n = wcslen(s);
   WCHAR *d = (WCHAR *)malloc((n + 1) * sizeof(WCHAR));
   if (d)
      memcpy(d, s, (n + 1) * sizeof(WCHAR));
   return d;
}

static WCHAR *
rt_utf8_to_wide(const char *s)
{
   if (!s)
      return NULL;
   int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
   if (n <= 0)
      return NULL;
   WCHAR *d = (WCHAR *)malloc((size_t)n * sizeof(WCHAR));
   if (d && MultiByteToWideChar(CP_UTF8, 0, s, -1, d, n) <= 0) {
      free(d);
      d = NULL;
   }
   return d;
}

static char *
rt_wide_to_utf8(const WCHAR *s)
{
   if (!s)
      return NULL;
   int n = WideCharToMultiByte(CP_UTF8, 0, s, -1, NULL, 0, NULL, NULL);
   if (n <= 0)
      return NULL;
   char *d = (char *)malloc((size_t)n);
   if (d && WideCharToMultiByte(CP_UTF8, 0, s, -1, d, n, NULL, NULL) <= 0) {
      free(d);
      d = NULL;
   }
   return d;
}

static char *
rt_strdup(const char *s)
{
   if (!s)
      return NULL;
   size_t n = strlen(s) + 1;
   char *d = (char *)malloc(n);
   if (d)
      memcpy(d, s, n);
   return d;
}

static bool
rt_name_eq(const WCHAR *a, const WCHAR *b)
{
   return a && b && wcscmp(a, b) == 0;
}

/* Extract bytecode from a D3D12 DDI DXIL library pointer: either a full
 * 'DXBC' container (size at offset 24) or a raw DXIL program header (code[2]
 * == 'DXIL', bitcode at (uint8_t *)&code[2] + code[4], length code[5]). */
static bool
rt_extract_library_code(const void *code, const void **out_data,
                        size_t *out_size, bool *out_is_raw_dxil)
{
   if (!code)
      return false;
   const uint8_t *p = (const uint8_t *)code;
   if (p[0] == 'D' && p[1] == 'X' && p[2] == 'B' && p[3] == 'C') {
      uint32_t size;
      memcpy(&size, p + 24, sizeof(size));
      if (size < 32u)
         return false;
      *out_data = code;
      *out_size = size;
      *out_is_raw_dxil = false;
      return true;
   }
   uint32_t hdr[6];
   memcpy(hdr, p, sizeof(hdr));
   if (hdr[2] == 0x4C495844u /* 'DXIL' */ && hdr[5] >= 4u) {
      *out_data = p + 8u + hdr[4];
      *out_size = hdr[5];
      *out_is_raw_dxil = true;
      return true;
   }
   return false;
}

static VkShaderStageFlagBits
rt_vk_stage(dxil_spv_shader_stage s)
{
   switch (s) {
   case DXIL_SPV_STAGE_RAY_GENERATION: return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
   case DXIL_SPV_STAGE_MISS: return VK_SHADER_STAGE_MISS_BIT_KHR;
   case DXIL_SPV_STAGE_CLOSEST_HIT: return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
   case DXIL_SPV_STAGE_ANY_HIT: return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
   case DXIL_SPV_STAGE_INTERSECTION: return VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
   case DXIL_SPV_STAGE_CALLABLE: return VK_SHADER_STAGE_CALLABLE_BIT_KHR;
   default: return (VkShaderStageFlagBits)0;
   }
}

static bool
rt_stage_is_general(VkShaderStageFlagBits s)
{
   return s == VK_SHADER_STAGE_RAYGEN_BIT_KHR ||
          s == VK_SHADER_STAGE_MISS_BIT_KHR ||
          s == VK_SHADER_STAGE_CALLABLE_BIT_KHR;
}

static bool
rt_grow(void **arr, uint32_t *cap, uint32_t need, size_t elem)
{
   if (need <= *cap)
      return true;
   uint32_t ncap = *cap ? *cap * 2u : 8u;
   while (ncap < need)
      ncap *= 2u;
   void *n = realloc(*arr, (size_t)ncap * elem);
   if (!n)
      return false;
   memset((uint8_t *)n + (size_t)*cap * elem, 0, (size_t)(ncap - *cap) * elem);
   *arr = n;
   *cap = ncap;
   return true;
}

static int32_t
rt_find_shader(const struct aurora_d3d12_state_object *so, const WCHAR *name)
{
   for (uint32_t i = 0; i < so->num_shaders; i++)
      if (rt_name_eq(so->shaders[i].name, name))
         return (int32_t)i;
   return -1;
}

static int32_t
rt_find_hit_group(const struct aurora_d3d12_state_object *so,
                  const WCHAR *name)
{
   for (uint32_t i = 0; i < so->num_hit_groups; i++)
      if (rt_name_eq(so->hit_groups[i].name, name))
         return (int32_t)i;
   return -1;
}

/* =========================================================================
 * Definition storage
 * ========================================================================= */
static struct rt_shader *
rt_push_shader(struct aurora_d3d12_state_object *so)
{
   if (!rt_grow((void **)&so->shaders, &so->cap_shaders, so->num_shaders + 1,
                sizeof(*so->shaders)))
      return NULL;
   struct rt_shader *s = &so->shaders[so->num_shaders++];
   memset(s, 0, sizeof(*s));
   return s;
}

static struct rt_hit_group *
rt_push_hit_group(struct aurora_d3d12_state_object *so)
{
   if (!rt_grow((void **)&so->hit_groups, &so->cap_hit_groups,
                so->num_hit_groups + 1, sizeof(*so->hit_groups)))
      return NULL;
   struct rt_hit_group *g = &so->hit_groups[so->num_hit_groups++];
   memset(g, 0, sizeof(*g));
   return g;
}

static void
rt_shader_fini(struct rt_shader *s)
{
   free(s->name);
   free(s->entry);
   rt_blob_unref(s->lib);
   rt_ident_unref(s->ident);
   memset(s, 0, sizeof(*s));
}

static void
rt_hit_group_fini(struct rt_hit_group *g)
{
   free(g->name);
   free(g->ahit);
   free(g->chit);
   free(g->isec);
   rt_ident_unref(g->ident);
   memset(g, 0, sizeof(*g));
}

/* Copies a definition from another state object under `name`.  The
 * identifier is shared when the export keeps its name. */
static bool
rt_import_shader(struct aurora_d3d12_state_object *so,
                 const struct aurora_d3d12_state_object *src_so,
                 const struct rt_shader *src, const WCHAR *name)
{
   struct rt_shader *s = rt_push_shader(so);
   if (!s)
      return false;
   s->name = rt_wcsdup(name);
   s->entry = rt_strdup(src->entry);
   s->lib = rt_blob_ref(src->lib);
   s->stage = src->stage;
   s->local_rs = src->local_rs;
   s->global_rs = src->global_rs ? src->global_rs : src_so->global_rs;
   s->has_local_assoc = src->has_local_assoc;
   if (src->ident)
      s->ident = rt_name_eq(name, src->name) ? rt_ident_ref(src->ident)
                                             : rt_ident_create();
   return s->name && s->entry && (!src->ident || s->ident);
}

static bool
rt_import_hit_group(struct aurora_d3d12_state_object *so,
                    const struct rt_hit_group *src, const WCHAR *name)
{
   struct rt_hit_group *g = rt_push_hit_group(so);
   if (!g)
      return false;
   g->name = rt_wcsdup(name);
   g->type = src->type;
   g->ahit = rt_wcsdup(src->ahit);
   g->chit = rt_wcsdup(src->chit);
   g->isec = rt_wcsdup(src->isec);
   g->local_rs = src->local_rs;
   g->ident = rt_name_eq(name, src->name) ? rt_ident_ref(src->ident)
                                          : rt_ident_create();
   return g->name && g->ident;
}

static void
rt_merge_config(struct aurora_d3d12_state_object *so,
                const struct aurora_d3d12_state_object *src)
{
   if (!so->global_rs)
      so->global_rs = src->global_rs;
   if (src->max_payload > so->max_payload)
      so->max_payload = src->max_payload;
   if (src->max_attribs > so->max_attribs)
      so->max_attribs = src->max_attribs;
   if (src->max_recursion > so->max_recursion)
      so->max_recursion = src->max_recursion;
   so->pipeline_flags |= src->pipeline_flags;
}

/* =========================================================================
 * Subobject parsing
 * ========================================================================= */
static HRESULT
rt_add_library(struct aurora_d3d12_state_object *so,
               const D3D12DDI_DXIL_LIBRARY_DESC_0054 *d)
{
   const void *code_ptr = NULL;
   size_t size = 0;
   bool is_raw_dxil = false;
   if (!d || !rt_extract_library_code(d->pDXILLibrary, &code_ptr, &size,
                                      &is_raw_dxil)) {
      if (d && d->pDXILLibrary) {
         const uint32_t *w = (const uint32_t *)d->pDXILLibrary;
         aurora_d3d12_log("RT: DXIL library without a DXBC or DXIL header: "
                          "%08x %08x %08x %08x %08x %08x",
                          w[0], w[1], w[2], w[3], w[4], w[5]);
      } else {
         aurora_d3d12_log("RT: DXIL library NULL");
      }
      return E_INVALIDARG;
   }
   struct rt_blob *lib = rt_blob_create(code_ptr, size, is_raw_dxil);
   if (!lib)
      return E_OUTOFMEMORY;

   HRESULT hr = S_OK;
   dxil_spv_begin_thread_allocator_context();
   dxil_spv_parsed_blob blob = NULL;
   dxil_spv_result pr = lib->is_raw_dxil
      ? dxil_spv_parse_dxil(lib->data, lib->size, &blob)
      : dxil_spv_parse_dxil_blob(lib->data, lib->size, &blob);
   if (pr != DXIL_SPV_SUCCESS || !blob) {
      aurora_d3d12_log("RT: failed to parse DXIL library (%zu bytes, raw=%d, r=%d)",
                       size, is_raw_dxil ? 1 : 0, (int)pr);
      dxil_spv_end_thread_allocator_context();
      rt_blob_unref(lib);
      return E_INVALIDARG;
   }

   unsigned count = 0;
   dxil_spv_parsed_blob_get_num_entry_points(blob, &count);

   if (d->NumExports && d->pExports) {
      for (UINT i = 0; i < d->NumExports && SUCCEEDED(hr); i++) {
         const D3D12DDI_EXPORT_DESC_0054 *e = &d->pExports[i];
         const WCHAR *src = e->ExportToRename ? e->ExportToRename : e->Name;
         char *src_a = rt_wide_to_utf8(src);
         if (!src_a || !e->Name) {
            free(src_a);
            hr = E_OUTOFMEMORY;
            break;
         }
         /* Prefer the mangled name: it is unique inside the library. */
         const char *entry = src_a;
         for (unsigned k = 0; k < count; k++) {
            const char *mangled = NULL, *demangled = NULL;
            dxil_spv_parsed_blob_get_entry_point_name(blob, k, &mangled);
            dxil_spv_parsed_blob_get_entry_point_demangled_name(blob, k, &demangled);
            if ((demangled && strcmp(demangled, src_a) == 0) ||
                (mangled && strcmp(mangled, src_a) == 0)) {
               entry = mangled ? mangled : src_a;
               break;
            }
         }
         VkShaderStageFlagBits stage = rt_vk_stage(
            dxil_spv_parsed_blob_get_shader_stage_for_entry(blob, entry));
         if (!stage) {
            /* An export may name a DXIL subobject or a non-shader library
             * function; neither is a pipeline stage. */
            aurora_d3d12_log("RT: export '%s' is not a raytracing shader; ignored",
                             src_a);
            free(src_a);
            continue;
         }
         struct rt_shader *s = rt_push_shader(so);
         if (!s) {
            free(src_a);
            hr = E_OUTOFMEMORY;
            break;
         }
         s->name = rt_wcsdup(e->Name);
         s->entry = rt_strdup(entry);
         s->lib = rt_blob_ref(lib);
         s->stage = stage;
         if (rt_stage_is_general(stage))
            s->ident = rt_ident_create();
         if (!s->name || !s->entry || (rt_stage_is_general(stage) && !s->ident))
            hr = E_OUTOFMEMORY;
         free(src_a);
      }
   } else {
      for (unsigned k = 0; k < count && SUCCEEDED(hr); k++) {
         const char *mangled = NULL, *demangled = NULL;
         dxil_spv_parsed_blob_get_entry_point_name(blob, k, &mangled);
         dxil_spv_parsed_blob_get_entry_point_demangled_name(blob, k, &demangled);
         if (!mangled)
            continue;
         VkShaderStageFlagBits stage = rt_vk_stage(
            dxil_spv_parsed_blob_get_shader_stage_for_entry(blob, mangled));
         if (!stage)
            continue;
         struct rt_shader *s = rt_push_shader(so);
         if (!s) {
            hr = E_OUTOFMEMORY;
            break;
         }
         s->name = rt_utf8_to_wide(demangled ? demangled : mangled);
         s->entry = rt_strdup(mangled);
         s->lib = rt_blob_ref(lib);
         s->stage = stage;
         if (rt_stage_is_general(stage))
            s->ident = rt_ident_create();
         if (!s->name || !s->entry || (rt_stage_is_general(stage) && !s->ident))
            hr = E_OUTOFMEMORY;
      }
   }

   dxil_spv_parsed_blob_free(blob);
   dxil_spv_end_thread_allocator_context();
   rt_blob_unref(lib);
   return hr;
}

static HRESULT
rt_add_hit_group(struct aurora_d3d12_state_object *so,
                 const D3D12DDI_HIT_GROUP_DESC_0054 *d)
{
   if (!d || !d->HitGroupExport)
      return E_INVALIDARG;
   struct rt_hit_group *g = rt_push_hit_group(so);
   if (!g)
      return E_OUTOFMEMORY;
   g->name = rt_wcsdup(d->HitGroupExport);
   g->type = d->Type;
   g->ahit = rt_wcsdup(d->AnyHitShaderImport);
   g->chit = rt_wcsdup(d->ClosestHitShaderImport);
   g->isec = rt_wcsdup(d->IntersectionShaderImport);
   g->ident = rt_ident_create();
   return (g->name && g->ident) ? S_OK : E_OUTOFMEMORY;
}

/* Brings a hit group's component shaders along when a collection export
 * list names the group but not its shaders. */
static bool
rt_import_hit_group_deps(struct aurora_d3d12_state_object *so,
                         const struct aurora_d3d12_state_object *col,
                         const struct rt_hit_group *g)
{
   const WCHAR *deps[3] = { g->ahit, g->chit, g->isec };
   for (unsigned i = 0; i < 3; i++) {
      if (!deps[i] || rt_find_shader(so, deps[i]) >= 0)
         continue;
      int32_t si = rt_find_shader(col, deps[i]);
      if (si >= 0 && !rt_import_shader(so, col, &col->shaders[si], deps[i]))
         return false;
   }
   return true;
}

static HRESULT
rt_add_collection(struct aurora_d3d12_state_object *so,
                  const D3D12DDI_EXISTING_COLLECTION_DESC_0054 *d)
{
   const struct aurora_d3d12_state_object *col =
      d ? (const struct aurora_d3d12_state_object *)
             d->hExistingCollection.pDrvPrivate
        : NULL;
   if (!col)
      return E_INVALIDARG;

   if (!d->NumExports || !d->pExports) {
      for (uint32_t i = 0; i < col->num_shaders; i++)
         if (!rt_import_shader(so, col, &col->shaders[i], col->shaders[i].name))
            return E_OUTOFMEMORY;
      for (uint32_t i = 0; i < col->num_hit_groups; i++)
         if (!rt_import_hit_group(so, &col->hit_groups[i],
                                  col->hit_groups[i].name))
            return E_OUTOFMEMORY;
   } else {
      for (UINT i = 0; i < d->NumExports; i++) {
         const D3D12DDI_EXPORT_DESC_0054 *e = &d->pExports[i];
         const WCHAR *src = e->ExportToRename ? e->ExportToRename : e->Name;
         int32_t si = rt_find_shader(col, src);
         if (si >= 0) {
            if (!rt_import_shader(so, col, &col->shaders[si], e->Name))
               return E_OUTOFMEMORY;
            continue;
         }
         int32_t gi = rt_find_hit_group(col, src);
         if (gi >= 0) {
            if (!rt_import_hit_group(so, &col->hit_groups[gi], e->Name) ||
                !rt_import_hit_group_deps(so, col, &col->hit_groups[gi]))
               return E_OUTOFMEMORY;
            continue;
         }
         aurora_d3d12_log("RT: collection has no export named as requested");
      }
   }
   rt_merge_config(so, col);
   return S_OK;
}

/* A summary node names an export by its unmangled export name or by the
 * mangled function name. */
static int32_t
rt_find_summary_shader(const struct aurora_d3d12_state_object *so,
                       const WCHAR *unmangled, const WCHAR *mangled)
{
   int32_t si = rt_find_shader(so, unmangled);
   if (si < 0 && mangled) {
      char *m = rt_wide_to_utf8(mangled);
      for (uint32_t i = 0; m && i < so->num_shaders; i++) {
         if (so->shaders[i].entry && strcmp(so->shaders[i].entry, m) == 0) {
            si = (int32_t)i;
            break;
         }
      }
      free(m);
   }
   return si;
}

static void
rt_apply_assoc(struct aurora_d3d12_state_object *so, const WCHAR *unmangled,
               const WCHAR *mangled, const D3D12DDI_STATE_SUBOBJECT_0054 *sub)
{
   if (!sub || !sub->pDesc)
      return;

   int32_t si = rt_find_summary_shader(so, unmangled, mangled);
   int32_t gi = si < 0 ? rt_find_hit_group(so, unmangled) : -1;

   switch (sub->Type) {
   case D3D12DDI_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE: {
      struct aurora_d3d12_rootsig *rs = (struct aurora_d3d12_rootsig *)
         ((const D3D12DDI_LOCAL_ROOT_SIGNATURE_0054 *)sub->pDesc)
            ->hLocalRootSignature.pDrvPrivate;
      if (si >= 0) {
         so->shaders[si].local_rs = rs;
         so->shaders[si].has_local_assoc = true;
      } else if (gi >= 0) {
         so->hit_groups[gi].local_rs = rs;
      }
      break;
   }
   case D3D12DDI_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE: {
      struct aurora_d3d12_rootsig *rs = (struct aurora_d3d12_rootsig *)
         ((const D3D12DDI_GLOBAL_ROOT_SIGNATURE_0054 *)sub->pDesc)
            ->hGlobalRootSignature.pDrvPrivate;
      if (si >= 0)
         so->shaders[si].global_rs = rs;
      if (!so->global_rs)
         so->global_rs = rs;
      break;
   }
   /* Configs are pipeline-wide; one reached only through an association
    * (e.g. embedded in a DXIL library) still raises the limits. */
   case D3D12DDI_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG: {
      const D3D12DDI_RAYTRACING_SHADER_CONFIG_0054 *c = sub->pDesc;
      if (c->MaxPayloadSizeInBytes > so->max_payload)
         so->max_payload = c->MaxPayloadSizeInBytes;
      if (c->MaxAttributeSizeInBytes > so->max_attribs)
         so->max_attribs = c->MaxAttributeSizeInBytes;
      break;
   }
   case D3D12DDI_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG: {
      const D3D12DDI_RAYTRACING_PIPELINE_CONFIG_0054 *c = sub->pDesc;
      if (c->MaxTraceRecursionDepth > so->max_recursion)
         so->max_recursion = c->MaxTraceRecursionDepth;
      if (so->dev && so->dev->ddi_version >= D3D12DDI_SUPPORTED_0075)
         so->pipeline_flags |= (uint32_t)
            ((const D3D12DDI_RAYTRACING_PIPELINE_CONFIG_0075 *)sub->pDesc)->Flags;
      break;
   }
   default:
      break;
   }
}

static void
rt_apply_summary(struct aurora_d3d12_state_object *so,
                 const D3D12DDI_FUNCTION_SUMMARY_0054 *sum)
{
   if (!sum || !sum->pSummaries)
      return;
   so->had_summary = true;
   for (UINT i = 0; i < sum->NumExportedFunctions; i++) {
      const D3D12DDI_FUNCTION_SUMMARY_NODE_0054 *n = &sum->pSummaries[i];
      if (n->Flags != D3D12DDI_EXPORT_SUMMARY_FLAG_NONE &&
          (so->so_flags &
           D3D12DDI_STATE_OBJECT_FLAG_ALLOW_LOCAL_DEPENDENCIES_ON_EXTERNAL_DEFINITIONS)) {
         int32_t si = rt_find_summary_shader(so, n->ExportNameUnmangled,
                                             n->ExportNameMangled);
         if (si >= 0)
            so->shaders[si].unresolved = true;
      }
      if (!n->ppAssociatedSubobjects)
         continue;
      for (UINT k = 0; k < n->NumAssociatedSubobjects; k++)
         rt_apply_assoc(so, n->ExportNameUnmangled, n->ExportNameMangled,
                        n->ppAssociatedSubobjects[k]);
   }
}

static HRESULT
rt_parse_subobjects(struct aurora_d3d12_state_object *so, UINT count,
                    const D3D12DDI_STATE_SUBOBJECT_0054 *subs)
{
   HRESULT hr = S_OK;
   uint32_t first_shader = so->num_shaders;

   /* This list's own global root signature is the default for its shaders,
    * even when an EXISTING_COLLECTION (which brings its own) comes first. */
   for (UINT i = 0; i < count && !so->global_rs; i++) {
      if (subs[i].Type == D3D12DDI_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE &&
          subs[i].pDesc)
         so->global_rs = (struct aurora_d3d12_rootsig *)
            ((const D3D12DDI_GLOBAL_ROOT_SIGNATURE_0054 *)subs[i].pDesc)
               ->hGlobalRootSignature.pDrvPrivate;
   }

   for (UINT i = 0; i < count && SUCCEEDED(hr); i++) {
      const D3D12DDI_STATE_SUBOBJECT_0054 *sub = &subs[i];
      switch (sub->Type) {
      case D3D12DDI_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG:
         if (sub->pDesc)
            so->so_flags |= (uint32_t)
               ((const D3D12DDI_STATE_OBJECT_CONFIG_0054 *)sub->pDesc)->Flags;
         break;
      case D3D12DDI_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE:
         if (sub->pDesc && !so->global_rs)
            so->global_rs = (struct aurora_d3d12_rootsig *)
               ((const D3D12DDI_GLOBAL_ROOT_SIGNATURE_0054 *)sub->pDesc)
                  ->hGlobalRootSignature.pDrvPrivate;
         break;
      case D3D12DDI_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE:
         if (sub->pDesc) {
            so->num_local_rs_subobjects++;
            so->only_local_rs = (struct aurora_d3d12_rootsig *)
               ((const D3D12DDI_LOCAL_ROOT_SIGNATURE_0054 *)sub->pDesc)
                  ->hLocalRootSignature.pDrvPrivate;
         }
         break;
      case D3D12DDI_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY:
         hr = rt_add_library(so, (const D3D12DDI_DXIL_LIBRARY_DESC_0054 *)sub->pDesc);
         break;
      case D3D12DDI_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION:
         hr = rt_add_collection(
            so, (const D3D12DDI_EXISTING_COLLECTION_DESC_0054 *)sub->pDesc);
         break;
      case D3D12DDI_STATE_SUBOBJECT_TYPE_HIT_GROUP:
         hr = rt_add_hit_group(so, (const D3D12DDI_HIT_GROUP_DESC_0054 *)sub->pDesc);
         break;
      case D3D12DDI_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG:
         if (sub->pDesc) {
            const D3D12DDI_RAYTRACING_SHADER_CONFIG_0054 *c = sub->pDesc;
            if (c->MaxPayloadSizeInBytes > so->max_payload)
               so->max_payload = c->MaxPayloadSizeInBytes;
            if (c->MaxAttributeSizeInBytes > so->max_attribs)
               so->max_attribs = c->MaxAttributeSizeInBytes;
         }
         break;
      case D3D12DDI_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG:
         if (sub->pDesc) {
            /* _0054 and _0075 share the leading depth; _0075 adds flags. */
            const D3D12DDI_RAYTRACING_PIPELINE_CONFIG_0054 *c = sub->pDesc;
            if (c->MaxTraceRecursionDepth > so->max_recursion)
               so->max_recursion = c->MaxTraceRecursionDepth;
            if (so->dev && so->dev->ddi_version >= D3D12DDI_SUPPORTED_0075)
               so->pipeline_flags |= (uint32_t)
                  ((const D3D12DDI_RAYTRACING_PIPELINE_CONFIG_0075 *)sub->pDesc)
                     ->Flags;
         }
         break;
      default:
         /* NODE_MASK and anything the runtime resolves for us. */
         break;
      }
   }
   if (FAILED(hr))
      return hr;

   /* Associations resolved by the runtime, after every export exists. */
   for (UINT i = 0; i < count; i++) {
      if (subs[i].Type == D3D12DDI_STATE_SUBOBJECT_TYPE_SHADER_EXPORT_SUMMARY)
         rt_apply_summary(so, (const D3D12DDI_FUNCTION_SUMMARY_0054 *)subs[i].pDesc);
   }

   /* Without a summary, a lone local root signature is the default
    * association of this subobject list's own shaders. */
   if (!so->had_summary && so->num_local_rs_subobjects == 1) {
      for (uint32_t i = first_shader; i < so->num_shaders; i++) {
         if (!so->shaders[i].has_local_assoc) {
            so->shaders[i].local_rs = so->only_local_rs;
            so->shaders[i].has_local_assoc = true;
         }
      }
   }
   return S_OK;
}

/* =========================================================================
 * Compilation
 * ========================================================================= */
struct rt_remap_ctx {
   struct aurora_d3d12_state_object *so;
   struct aurora_d3d12_pso *pso;
   const struct aurora_d3d12_rootsig *global_rs;
   const struct aurora_d3d12_rootsig *local_rs;
   VkShaderStageFlags stage;
   bool failed;
};

static bool
rt_local_table_has(const struct aurora_d3d12_rootsig *lrs,
                   D3D12DDI_DESCRIPTOR_RANGE_TYPE type, uint32_t space,
                   uint32_t reg)
{
   if (!lrs)
      return false;
   for (uint32_t p = 0; p < lrs->num_params; p++) {
      const struct aurora_d3d12_root_param *rp = &lrs->params[p];
      if (rp->type != D3D12DDI_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
         continue;
      for (uint32_t r = 0; r < rp->num_ranges; r++) {
         const D3D12DDI_DESCRIPTOR_RANGE_0013 *rng = &rp->ranges[r];
         if (rng->RangeType == type && rng->RegisterSpace == space &&
             reg >= rng->BaseShaderRegister &&
             (rng->NumDescriptors == UINT32_MAX ||
              reg - rng->BaseShaderRegister < rng->NumDescriptors))
            return true;
      }
   }
   return false;
}

/* A binding in a local descriptor table is fetched from the bound heap:
 * the shared remappers do that for ResourceDescriptorHeap bindings, which
 * they recognise by the (~0, ~0) register. */
static dxil_spv_d3d_binding
rt_heap_binding(struct rt_remap_ctx *c, const dxil_spv_d3d_binding *d3d,
                D3D12DDI_DESCRIPTOR_RANGE_TYPE type)
{
   dxil_spv_d3d_binding b = *d3d;
   if (rt_local_table_has(c->local_rs, type, d3d->register_space,
                          d3d->register_index)) {
      b.register_space = UINT32_MAX;
      b.register_index = UINT32_MAX;
   }
   return b;
}

static dxil_spv_bool
rt_remap_cbv(void *ud, const dxil_spv_d3d_binding *d3d,
             dxil_spv_cbv_vulkan_binding *vk)
{
   struct rt_remap_ctx *c = (struct rt_remap_ctx *)ud;
   dxil_spv_d3d_binding b = rt_heap_binding(c, d3d, D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV);
   return aurora_d3d12_shader_remap_binding(c->pso, c->global_rs, c->stage,
                                            AURORA_RT_REMAP_CBV, &b, vk)
             ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
}

static dxil_spv_bool
rt_remap_srv(void *ud, const dxil_spv_d3d_binding *d3d,
             dxil_spv_srv_vulkan_binding *vk)
{
   struct rt_remap_ctx *c = (struct rt_remap_ctx *)ud;
   dxil_spv_d3d_binding b = rt_heap_binding(c, d3d, D3D12DDI_DESCRIPTOR_RANGE_TYPE_SRV);
   return aurora_d3d12_shader_remap_binding(c->pso, c->global_rs, c->stage,
                                            AURORA_RT_REMAP_SRV, &b, vk)
             ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
}

static dxil_spv_bool
rt_remap_uav(void *ud, const dxil_spv_uav_d3d_binding *d3d,
             dxil_spv_uav_vulkan_binding *vk)
{
   struct rt_remap_ctx *c = (struct rt_remap_ctx *)ud;
   dxil_spv_uav_d3d_binding b = *d3d;
   b.d3d_binding = rt_heap_binding(c, &d3d->d3d_binding,
                                   D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV);
   return aurora_d3d12_shader_remap_binding(c->pso, c->global_rs, c->stage,
                                            AURORA_RT_REMAP_UAV, &b, vk)
             ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
}

/* Local static samplers: one immutable-sampler binding per distinct
 * sampler object.  The binding's root parameter index is UINT32_MAX, which
 * the descriptor materializer skips, so it is never written. */
static bool
rt_local_static_sampler(struct rt_remap_ctx *c, const dxil_spv_d3d_binding *d3d,
                        dxil_spv_vulkan_binding *vk)
{
   const struct aurora_d3d12_rootsig *lrs = c->local_rs;
   if (!lrs || !lrs->static_samplers || !lrs->static_vk_samplers)
      return false;
   int32_t idx = -1;
   for (uint32_t i = 0; i < lrs->num_static_samplers; i++) {
      if (lrs->static_samplers[i].RegisterSpace == d3d->register_space &&
          lrs->static_samplers[i].ShaderRegister == d3d->register_index) {
         idx = (int32_t)i;
         break;
      }
   }
   if (idx < 0)
      return false;
   VkSampler smp = lrs->static_vk_samplers[idx];
   struct aurora_d3d12_state_object *so = c->so;
   struct aurora_d3d12_pso *pso = c->pso;

   uint32_t binding = UINT32_MAX;
   for (uint32_t i = 0; i < so->num_local_samplers; i++) {
      if (so->local_samplers[i].sampler == smp) {
         binding = so->local_samplers[i].binding;
         break;
      }
   }
   if (binding == UINT32_MAX) {
      if (pso->num_bindings >= AURORA_D3D12_MAX_PSO_BINDINGS || !smp) {
         c->failed = true;
         return false;
      }
      struct rt_local_sampler *arr = (struct rt_local_sampler *)realloc(
         so->local_samplers,
         (so->num_local_samplers + 1) * sizeof(*so->local_samplers));
      if (!arr) {
         c->failed = true;
         return false;
      }
      so->local_samplers = arr;
      binding = pso->num_bindings;
      struct aurora_d3d12_pso_binding *b = &pso->bindings[pso->num_bindings++];
      memset(b, 0, sizeof(*b));
      b->vk_binding = binding;
      b->vk_type = VK_DESCRIPTOR_TYPE_SAMPLER;
      b->count = 1;
      b->root_param_idx = UINT32_MAX;
      b->table_offset = RT_LOCAL_SAMPLER_TABLE_OFFSET;
      b->static_sampler_idx = -1;
      b->reg_space = d3d->register_space;
      b->reg_index = d3d->register_index;
      b->range_type = D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER;
      b->stages = RT_ALL_STAGES;
      so->local_samplers[so->num_local_samplers].binding = binding;
      so->local_samplers[so->num_local_samplers].sampler = smp;
      so->num_local_samplers++;
   }
   memset(vk, 0, sizeof(*vk));
   vk->set = 0;
   vk->binding = binding;
   vk->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   return true;
}

static dxil_spv_bool
rt_remap_sampler(void *ud, const dxil_spv_d3d_binding *d3d,
                 dxil_spv_vulkan_binding *vk)
{
   struct rt_remap_ctx *c = (struct rt_remap_ctx *)ud;
   if (rt_local_static_sampler(c, d3d, vk))
      return DXIL_SPV_TRUE;
   if (c->failed)
      return DXIL_SPV_FALSE;
   dxil_spv_d3d_binding b =
      rt_heap_binding(c, d3d, D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER);
   return aurora_d3d12_shader_remap_binding(c->pso, c->global_rs, c->stage,
                                            AURORA_RT_REMAP_SAMPLER, &b, vk)
             ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
}

static dxil_spv_resource_class
rt_range_class(D3D12DDI_DESCRIPTOR_RANGE_TYPE t)
{
   switch (t) {
   case D3D12DDI_DESCRIPTOR_RANGE_TYPE_SRV: return DXIL_SPV_RESOURCE_CLASS_SRV;
   case D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV: return DXIL_SPV_RESOURCE_CLASS_UAV;
   case D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV: return DXIL_SPV_RESOURCE_CLASS_CBV;
   default: return DXIL_SPV_RESOURCE_CLASS_SAMPLER;
   }
}

/* Declares the shader record layout: one entry per local root parameter,
 * in parameter order, as D3D12 lays the record out. */
static bool
rt_declare_local_root_signature(dxil_spv_converter conv,
                                const struct aurora_d3d12_rootsig *lrs)
{
   if (!lrs)
      return true;
   for (uint32_t p = 0; p < lrs->num_params; p++) {
      const struct aurora_d3d12_root_param *rp = &lrs->params[p];
      switch (rp->type) {
      case D3D12DDI_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS:
         dxil_spv_converter_add_local_root_constants(
            conv, rp->register_space, rp->shader_register, rp->num_32bit_values);
         break;
      case D3D12DDI_ROOT_PARAMETER_TYPE_CBV:
         dxil_spv_converter_add_local_root_descriptor(
            conv, DXIL_SPV_RESOURCE_CLASS_CBV, rp->register_space,
            rp->shader_register);
         break;
      case D3D12DDI_ROOT_PARAMETER_TYPE_SRV:
         dxil_spv_converter_add_local_root_descriptor(
            conv, DXIL_SPV_RESOURCE_CLASS_SRV, rp->register_space,
            rp->shader_register);
         break;
      case D3D12DDI_ROOT_PARAMETER_TYPE_UAV:
         dxil_spv_converter_add_local_root_descriptor(
            conv, DXIL_SPV_RESOURCE_CLASS_UAV, rp->register_space,
            rp->shader_register);
         break;
      case D3D12DDI_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: {
         if (dxil_spv_converter_begin_local_root_descriptor_table(conv) !=
             DXIL_SPV_SUCCESS)
            return false;
         uint32_t running = 0;
         for (uint32_t r = 0; r < rp->num_ranges; r++) {
            const D3D12DDI_DESCRIPTOR_RANGE_0013 *rng = &rp->ranges[r];
            uint32_t off = rng->OffsetInDescriptorsFromTableStart == UINT32_MAX
                              ? running
                              : rng->OffsetInDescriptorsFromTableStart;
            dxil_spv_converter_add_local_root_descriptor_table(
               conv, rt_range_class(rng->RangeType), rng->RegisterSpace,
               rng->BaseShaderRegister, rng->NumDescriptors, off);
            running = rng->NumDescriptors == UINT32_MAX
                         ? off + 1u : off + rng->NumDescriptors;
         }
         if (rp->num_ranges == 0) {
            /* Keeps the 8-byte table slot in the record layout. */
            dxil_spv_converter_add_local_root_descriptor_table(
               conv, DXIL_SPV_RESOURCE_CLASS_UAV, UINT32_MAX, 0, 0, 0);
         }
         if (dxil_spv_converter_end_local_root_descriptor_table(conv) !=
             DXIL_SPV_SUCCESS)
            return false;
         break;
      }
      default:
         return false;
      }
   }
   return true;
}

static void
rt_add_options(struct aurora_d3d12_device *dev, dxil_spv_converter conv)
{
   const struct aurora_d3d12_vk_caps *caps = &dev->vk_caps;

   dxil_spv_option_scalar_block_layout opt_scalar = {
      .base = { DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT },
      .supported = caps->scalar_block_layout ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
      .supports_per_component_robustness = DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_scalar.base);

   dxil_spv_option_typed_uav_read_without_format opt_uav_rw = {
      .base = { DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT },
      .supported = caps->storage_image_read_without_format ? DXIL_SPV_TRUE
                                                          : DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_uav_rw.base);

   dxil_spv_option_ssbo_alignment opt_ssbo_align = {
      .base = { DXIL_SPV_OPTION_SSBO_ALIGNMENT },
      .alignment = 1,
   };
   dxil_spv_converter_add_option(conv, &opt_ssbo_align.base);

   /* Local root CBV/SRV/UAVs are read from the shader record as
    * PhysicalStorageBuffer pointers; without this option dxil-spirv keeps
    * the Logical addressing model and the module is invalid.  UAV counters
    * are SSBO bindings here, which this option leaves alone. */
   dxil_spv_option_physical_storage_buffer opt_psb = {
      .base = { DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER },
      .enable = caps->buffer_device_address ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_psb.base);

   /* Local descriptor tables: heap index = (handle low word) >> 7. */
   dxil_spv_option_sbt_descriptor_size_log2 opt_sbt = {
      .base = { DXIL_SPV_OPTION_SBT_DESCRIPTOR_SIZE_LOG2 },
      .size_log2_srv_uav_cbv = 7,
      .size_log2_sampler = 7,
   };
   _Static_assert(AURORA_D3D12_DESCRIPTOR_SIZE == (1u << 7),
                  "SBT descriptor size log2 assumes 128-byte descriptors");
   dxil_spv_converter_add_option(conv, &opt_sbt.base);

   dxil_spv_option_shader_ray_tracing_primitive_culling opt_cull = {
      .base = { DXIL_SPV_OPTION_SHADER_RAY_TRACING_PRIMITIVE_CULLING },
      .supported = DXIL_SPV_TRUE,
   };
   dxil_spv_converter_add_option(conv, &opt_cull.base);

   if (caps->shader_float16 && caps->shader_int16) {
      dxil_spv_option_min_precision_native_16bit opt_16 = {
         .base = { DXIL_SPV_OPTION_MIN_PRECISION_NATIVE_16BIT },
         .enabled = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_16.base);
   }

   if (caps->ext_float_controls2) {
      dxil_spv_options_float_controls_2 opt_fc2 = {
         .base = { DXIL_SPV_OPTION_FLOAT_CONTROLS_2 },
         .supported = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_fc2.base);
   }

   if (caps->ext_int_dot_product) {
      dxil_spv_option_shader_i8_dot opt_dot = {
         .base = { DXIL_SPV_OPTION_SHADER_I8_DOT },
         .supported = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_dot.base);
   }

   dxil_spv_option_denorm_preserve_support opt_denorm = {
      .base = { DXIL_SPV_OPTION_DENORM_PRESERVE_SUPPORT },
      .supports_float16_denorm_preserve =
         caps->shader_float16 ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
      .supports_float64_denorm_preserve = DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_denorm.base);

   if (caps->subgroup_size > 0) {
      dxil_spv_option_subgroup_properties opt_sg = {
         .base = { DXIL_SPV_OPTION_SUBGROUP_PROPERTIES },
         .minimum_size = caps->subgroup_size,
         .maximum_size = caps->subgroup_size,
      };
      dxil_spv_converter_add_option(conv, &opt_sg.base);
   }
}

/* Compiles one export.  `out_entry` receives the SPIR-V entry point name. */
static VkShaderModule
rt_compile_shader(struct aurora_d3d12_state_object *so,
                  const struct rt_shader *s,
                  const struct aurora_d3d12_rootsig *global_rs,
                  char **out_entry)
{
   struct aurora_d3d12_device *dev = so->dev;
   *out_entry = NULL;

   dxil_spv_begin_thread_allocator_context();
   dxil_spv_set_thread_log_callback(NULL, NULL);

   dxil_spv_parsed_blob blob = NULL;
   dxil_spv_result pr = s->lib->is_raw_dxil
      ? dxil_spv_parse_dxil(s->lib->data, s->lib->size, &blob)
      : dxil_spv_parse_dxil_blob(s->lib->data, s->lib->size, &blob);
   if (pr != DXIL_SPV_SUCCESS || !blob) {
      dxil_spv_end_thread_allocator_context();
      return VK_NULL_HANDLE;
   }
   dxil_spv_converter conv = NULL;
   if (dxil_spv_create_converter(blob, &conv) != DXIL_SPV_SUCCESS || !conv) {
      dxil_spv_parsed_blob_free(blob);
      dxil_spv_end_thread_allocator_context();
      return VK_NULL_HANDLE;
   }

   struct rt_remap_ctx rctx = {
      .so = so,
      .pso = so->pso,
      .global_rs = global_rs,
      .local_rs = s->local_rs,
      .stage = s->stage,
   };
   dxil_spv_converter_set_entry_point(conv, s->entry);
   dxil_spv_converter_set_cbv_remapper(conv, rt_remap_cbv, &rctx);
   dxil_spv_converter_set_srv_remapper(conv, rt_remap_srv, &rctx);
   dxil_spv_converter_set_uav_remapper(conv, rt_remap_uav, &rctx);
   dxil_spv_converter_set_sampler_remapper(conv, rt_remap_sampler, &rctx);
   if (global_rs && global_rs->push_constant_bytes > 0)
      dxil_spv_converter_set_root_constant_word_count(
         conv, global_rs->push_constant_bytes / 4u);

   VkShaderModule mod = VK_NULL_HANDLE;
   if (!rt_declare_local_root_signature(conv, s->local_rs)) {
      aurora_d3d12_log("RT: local root signature of '%s' not expressible",
                       s->entry);
      goto out;
   }
   rt_add_options(dev, conv);

   dxil_spv_result r = dxil_spv_converter_run(conv);
   if (r != DXIL_SPV_SUCCESS || rctx.failed) {
      aurora_d3d12_log("RT: dxil-spirv failed on '%s' (r=%d)", s->entry, (int)r);
      goto out;
   }

   dxil_spv_compiled_spirv spv = { 0 };
   /* dxil-spirv names the SPIR-V entry point "main" whatever the DXIL
    * export is called (get_compiled_entry_point gives the DXIL name). */
   const char *spv_entry = "main";
   if (dxil_spv_converter_get_compiled_spirv(conv, &spv) != DXIL_SPV_SUCCESS ||
       !spv.data || spv.size < 20)
      goto out;

   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv.size,
      .pCode = (const uint32_t *)spv.data,
   };
   VkResult vr = dev->vkt->CreateShaderModule(dev->vk_device, &smci, NULL, &mod);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("RT: CreateShaderModule vr=%d for '%s'", (int)vr, s->entry);
      mod = VK_NULL_HANDLE;
      goto out;
   }
   *out_entry = rt_strdup(spv_entry);
   if (!*out_entry) {
      dev->vkt->DestroyShaderModule(dev->vk_device, mod, NULL);
      mod = VK_NULL_HANDLE;
   }

out:
   dxil_spv_converter_free(conv);
   dxil_spv_parsed_blob_free(blob);
   dxil_spv_end_thread_allocator_context();
   return mod;
}

/* Mirrors build_pso_layout() in aurora_d3d12_shader.c (the command list's
 * descriptor allocation depends on it), with raytracing stages and local
 * static samplers as immutable samplers. */
static bool
rt_build_layout(struct aurora_d3d12_state_object *so)
{
   struct aurora_d3d12_device *dev = so->dev;
   struct aurora_d3d12_pso *pso = so->pso;
   VkDescriptorSetLayoutBinding vkb[AURORA_D3D12_MAX_PSO_BINDINGS];
   VkDescriptorBindingFlags bflags[AURORA_D3D12_MAX_PSO_BINDINGS];
   bool use_uab = dev->vk_caps.descriptor_indexing;

   pso->set0_binding_count = pso->num_bindings;
   pso->set0_root_param_mask = UINT64_MAX;
   pso->set0_uses_cbv_heap = true;
   pso->set0_uses_sampler_heap = true;
   pso->num_bindless_sets = 0;

   for (uint32_t i = 0; i < pso->num_bindings; i++) {
      pso->bindings[i].vk_set = 0;
      vkb[i].binding = pso->bindings[i].vk_binding;
      vkb[i].descriptorType = pso->bindings[i].vk_type;
      vkb[i].descriptorCount = pso->bindings[i].count;
      vkb[i].stageFlags = RT_ALL_STAGES;
      vkb[i].pImmutableSamplers = NULL;
      for (uint32_t k = 0; k < so->num_local_samplers; k++) {
         if (so->local_samplers[k].binding == pso->bindings[i].vk_binding)
            vkb[i].pImmutableSamplers = &so->local_samplers[k].sampler;
      }
      bflags[i] = 0;
      if (use_uab) {
         bflags[i] = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                     VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
         if (i == pso->num_bindings - 1 && pso->bindings[i].is_unbounded)
            bflags[i] |= VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
      }
   }

   VkDescriptorSetLayoutBindingFlagsCreateInfo bf_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = pso->num_bindings,
      .pBindingFlags = pso->num_bindings ? bflags : NULL,
   };
   VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = (use_uab && pso->num_bindings > 0) ? &bf_ci : NULL,
      .flags = use_uab ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0,
      .bindingCount = pso->num_bindings,
      .pBindings = pso->num_bindings ? vkb : NULL,
   };
   if (dev->vkt->CreateDescriptorSetLayout(dev->vk_device, &dsl_ci, NULL,
                                           &pso->vk_dsl) != VK_SUCCESS)
      return false;

   VkPushConstantRange pcr = {
      .stageFlags = RT_ALL_STAGES,
      .offset = 0,
      .size = pso->push_constant_bytes,
   };
   VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &pso->vk_dsl,
      .pushConstantRangeCount = pso->push_constant_bytes ? 1u : 0u,
      .pPushConstantRanges = pso->push_constant_bytes ? &pcr : NULL,
   };
   return dev->vkt->CreatePipelineLayout(dev->vk_device, &pl_ci, NULL,
                                         &pso->vk_layout) == VK_SUCCESS;
}

static void
rt_unlink(struct aurora_d3d12_state_object *so)
{
   struct aurora_d3d12_device *dev = so->dev;
   if (dev && dev->vkt) {
      if (so->pipeline)
         dev->vkt->DestroyPipeline(dev->vk_device, so->pipeline, NULL);
      if (so->pso && so->pso->vk_layout)
         dev->vkt->DestroyPipelineLayout(dev->vk_device, so->pso->vk_layout, NULL);
      if (so->pso && so->pso->vk_dsl)
         dev->vkt->DestroyDescriptorSetLayout(dev->vk_device, so->pso->vk_dsl,
                                              NULL);
   }
   so->pipeline = VK_NULL_HANDLE;
   free(so->pso);
   so->pso = NULL;
   free(so->groups);
   so->groups = NULL;
   so->num_groups = 0;
   free(so->local_samplers);
   so->local_samplers = NULL;
   so->num_local_samplers = 0;
}

static uint32_t
rt_max_recursion(struct aurora_d3d12_device *dev)
{
   VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
   };
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &rtp,
   };
   struct hk_physical_device *hk_pdev =
      hk_physical_device_from_handle(dev->vk_pdev);
   hk_pdev->vk.dispatch_table.GetPhysicalDeviceProperties2(dev->vk_pdev, &p2);
   return rtp.maxRayRecursionDepth ? rtp.maxRayRecursionDepth : 1u;
}

static uint32_t
rt_max_u32(uint32_t a, uint32_t b)
{
   return a > b ? a : b;
}

/* Compiles every reachable shader and creates the VkPipeline. */
static HRESULT
rt_link(struct aurora_d3d12_state_object *so)
{
   struct aurora_d3d12_device *dev = so->dev;
   if (!dev || !dev->hk_ready || !dev->vk_caps.ext_ray_tracing_pipeline)
      return E_NOTIMPL;

   HRESULT hr = E_FAIL;
   uint32_t ns = so->num_shaders;
   uint32_t ng_max = ns + so->num_hit_groups;
   int32_t *stage_of = (int32_t *)malloc((ns ? ns : 1) * sizeof(int32_t));
   VkPipelineShaderStageCreateInfo *stages =
      (VkPipelineShaderStageCreateInfo *)calloc(ns ? ns : 1, sizeof(*stages));
   char **entries = (char **)calloc(ns ? ns : 1, sizeof(char *));
   VkRayTracingShaderGroupCreateInfoKHR *vgroups =
      (VkRayTracingShaderGroupCreateInfoKHR *)calloc(ng_max ? ng_max : 1,
                                                     sizeof(*vgroups));
   so->groups = (struct rt_group *)calloc(ng_max ? ng_max : 1, sizeof(*so->groups));
   so->pso = (struct aurora_d3d12_pso *)calloc(1, sizeof(*so->pso));
   uint32_t num_stages = 0;
   if (!stage_of || !stages || !entries || !vgroups || !so->groups || !so->pso) {
      hr = E_OUTOFMEMORY;
      goto out;
   }
   for (uint32_t i = 0; i < ns; i++)
      stage_of[i] = -1;

   struct aurora_d3d12_pso *pso = so->pso;
   pso->dev = dev;
   pso->rootsig = so->global_rs;
   InitializeSRWLock(&pso->variant_lock);

   /* Groups: general shaders first, then hit groups. */
   uint32_t ng = 0;
   for (uint32_t i = 0; i < ns; i++) {
      if (!rt_stage_is_general(so->shaders[i].stage) || !so->shaders[i].ident)
         continue;
      so->groups[ng].ident = so->shaders[i].ident;
      so->groups[ng].shader = i;
      so->groups[ng].is_hit_group = false;
      stage_of[i] = 0; /* reachable */
      ng++;
   }
   for (uint32_t i = 0; i < so->num_hit_groups; i++) {
      const struct rt_hit_group *g = &so->hit_groups[i];
      const WCHAR *names[3] = { g->chit, g->ahit, g->isec };
      const VkShaderStageFlagBits want[3] = {
         VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
         VK_SHADER_STAGE_INTERSECTION_BIT_KHR,
      };
      bool ok = true;
      for (unsigned k = 0; k < 3; k++) {
         if (!names[k])
            continue;
         int32_t si = rt_find_shader(so, names[k]);
         if (si < 0 || so->shaders[si].stage != want[k]) {
            ok = false;
            break;
         }
         stage_of[si] = 0;
         /* An association made on the hit group reaches its shaders. */
         if (!so->shaders[si].has_local_assoc && g->local_rs)
            so->shaders[si].local_rs = g->local_rs;
      }
      if (!ok) {
         aurora_d3d12_log("RT: hit group %u names a missing or mistyped shader", i);
         hr = E_INVALIDARG;
         goto out;
      }
      so->groups[ng].ident = g->ident;
      so->groups[ng].hit_group = i;
      so->groups[ng].is_hit_group = true;
      ng++;
   }
   so->num_groups = ng;
   if (ng == 0) {
      aurora_d3d12_log("RT: pipeline has no shader groups");
      hr = E_INVALIDARG;
      goto out;
   }

   /* Push constants cover the largest global root signature in use. */
   for (uint32_t i = 0; i < ns; i++) {
      const struct aurora_d3d12_rootsig *grs =
         so->shaders[i].global_rs ? so->shaders[i].global_rs : so->global_rs;
      if (stage_of[i] >= 0 && grs)
         pso->push_constant_bytes =
            rt_max_u32(pso->push_constant_bytes, grs->push_constant_bytes);
   }

   /* Compile reachable shaders. */
   for (uint32_t i = 0; i < ns; i++) {
      if (stage_of[i] < 0)
         continue;
      const struct rt_shader *s = &so->shaders[i];
      const struct aurora_d3d12_rootsig *grs =
         s->global_rs ? s->global_rs : so->global_rs;
      VkShaderModule mod = rt_compile_shader(so, s, grs, &entries[num_stages]);
      if (!mod) {
         hr = E_FAIL;
         goto out;
      }
      stages[num_stages] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = s->stage,
         .module = mod,
         .pName = entries[num_stages],
      };
      stage_of[i] = (int32_t)num_stages++;
   }

   for (uint32_t i = 0; i < ng; i++) {
      VkRayTracingShaderGroupCreateInfoKHR *vg = &vgroups[i];
      vg->sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
      vg->generalShader = VK_SHADER_UNUSED_KHR;
      vg->closestHitShader = VK_SHADER_UNUSED_KHR;
      vg->anyHitShader = VK_SHADER_UNUSED_KHR;
      vg->intersectionShader = VK_SHADER_UNUSED_KHR;
      vg->pShaderGroupCaptureReplayHandle = so->groups[i].ident->bytes;
      if (!so->groups[i].is_hit_group) {
         vg->type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
         vg->generalShader = (uint32_t)stage_of[so->groups[i].shader];
      } else {
         const struct rt_hit_group *g = &so->hit_groups[so->groups[i].hit_group];
         vg->type = g->type == D3D12DDI_HIT_GROUP_TYPE_PROCEDURAL_PRIMITIVE
                       ? VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR
                       : VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
         if (g->chit)
            vg->closestHitShader = (uint32_t)stage_of[rt_find_shader(so, g->chit)];
         if (g->ahit)
            vg->anyHitShader = (uint32_t)stage_of[rt_find_shader(so, g->ahit)];
         if (g->isec)
            vg->intersectionShader = (uint32_t)stage_of[rt_find_shader(so, g->isec)];
      }
   }

   if (!rt_build_layout(so)) {
      hr = E_OUTOFMEMORY;
      goto out;
   }

   uint32_t dev_max_depth = rt_max_recursion(dev);
   uint32_t depth = so->max_recursion;
   if (depth > dev_max_depth) {
      aurora_d3d12_log("RT: MaxTraceRecursionDepth %u clamped to %u",
                       depth, dev_max_depth);
      depth = dev_max_depth;
   }

   VkPipelineCreateFlags flags =
      VK_PIPELINE_CREATE_RAY_TRACING_SHADER_GROUP_HANDLE_CAPTURE_REPLAY_BIT_KHR;
   if (so->pipeline_flags & D3D12DDI_RAYTRACING_PIPELINE_FLAG_SKIP_TRIANGLES)
      flags |= VK_PIPELINE_CREATE_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR;
   if (so->pipeline_flags & D3D12DDI_RAYTRACING_PIPELINE_FLAG_SKIP_PROCEDURAL_PRIMITIVES)
      flags |= VK_PIPELINE_CREATE_RAY_TRACING_SKIP_AABBS_BIT_KHR;

   VkRayTracingPipelineCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .flags = flags,
      .stageCount = num_stages,
      .pStages = stages,
      .groupCount = ng,
      .pGroups = vgroups,
      .maxPipelineRayRecursionDepth = depth,
      .layout = pso->vk_layout,
   };
   VkResult vr = dev->vkt->CreateRayTracingPipelinesKHR(
      dev->vk_device, VK_NULL_HANDLE, dev->pipeline_cache, 1, &ci, NULL,
      &so->pipeline);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("RT: CreateRayTracingPipelines vr=%d (stages=%u groups=%u)",
                       (int)vr, num_stages, ng);
      so->pipeline = VK_NULL_HANDLE;
      hr = vr == VK_ERROR_OUT_OF_HOST_MEMORY ? E_OUTOFMEMORY : E_FAIL;
      goto out;
   }

   /* The handles must be the replayed identifiers; anything else would
    * break every shader table the application writes. */
   for (uint32_t i = 0; i < ng; i++) {
      uint64_t h[RT_IDENT_SIZE / sizeof(uint64_t)];
      if (dev->vkt->GetRayTracingShaderGroupHandlesKHR(
             dev->vk_device, so->pipeline, i, 1, sizeof(h), h) != VK_SUCCESS ||
          memcmp(h, so->groups[i].ident->bytes, RT_IDENT_SIZE) != 0) {
         aurora_d3d12_log("RT: group %u handle does not match its identifier", i);
         hr = E_FAIL;
         goto out;
      }
   }

   /* Stack sizes, and the D3D12/Vulkan default pipeline stack size. */
   uint32_t rgs = 0, chs = 0, ms = 0, is = 0, ahs = 0, cs = 0;
   for (uint32_t i = 0; i < ng; i++) {
      struct rt_group *g = &so->groups[i];
      if (!g->is_hit_group) {
         g->stack_general = (uint32_t)dev->vkt->GetRayTracingShaderGroupStackSizeKHR(
            dev->vk_device, so->pipeline, i, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
         switch (so->shaders[g->shader].stage) {
         case VK_SHADER_STAGE_RAYGEN_BIT_KHR: rgs = rt_max_u32(rgs, g->stack_general); break;
         case VK_SHADER_STAGE_MISS_BIT_KHR: ms = rt_max_u32(ms, g->stack_general); break;
         default: cs = rt_max_u32(cs, g->stack_general); break;
         }
      } else {
         const struct rt_hit_group *hg = &so->hit_groups[g->hit_group];
         if (hg->chit)
            g->stack_chit = (uint32_t)dev->vkt->GetRayTracingShaderGroupStackSizeKHR(
               dev->vk_device, so->pipeline, i, VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR);
         if (hg->ahit)
            g->stack_ahit = (uint32_t)dev->vkt->GetRayTracingShaderGroupStackSizeKHR(
               dev->vk_device, so->pipeline, i, VK_SHADER_GROUP_SHADER_ANY_HIT_KHR);
         if (hg->isec)
            g->stack_isec = (uint32_t)dev->vkt->GetRayTracingShaderGroupStackSizeKHR(
               dev->vk_device, so->pipeline, i, VK_SHADER_GROUP_SHADER_INTERSECTION_KHR);
         chs = rt_max_u32(chs, g->stack_chit);
         ahs = rt_max_u32(ahs, g->stack_ahit);
         is = rt_max_u32(is, g->stack_isec);
      }
   }
   uint32_t d = so->max_recursion;
   so->default_stack_size =
      rgs + rt_max_u32(rt_max_u32(chs, ms), is + ahs) * (d < 1 ? d : 1u) +
      rt_max_u32(chs, ms) * (d > 1 ? d - 1u : 0u) + 2u * cs;

   aurora_d3d12_log("RT: linked pipeline: %u stages, %u groups, depth %u, "
                    "%u bindings, %u push bytes",
                    num_stages, ng, depth, pso->num_bindings,
                    pso->push_constant_bytes);
   hr = S_OK;

out:
   for (uint32_t i = 0; i < num_stages; i++) {
      if (stages[i].module)
         dev->vkt->DestroyShaderModule(dev->vk_device, stages[i].module, NULL);
      free(entries[i]);
   }
   free(stage_of);
   free(stages);
   free(entries);
   free(vgroups);
   if (FAILED(hr))
      rt_unlink(so);
   return hr;
}

/* =========================================================================
 * State object lifetime
 * ========================================================================= */
static void
rt_so_free(struct aurora_d3d12_state_object *so)
{
   if (!so)
      return;
   rt_unlink(so);
   for (uint32_t i = 0; i < so->num_shaders; i++)
      rt_shader_fini(&so->shaders[i]);
   for (uint32_t i = 0; i < so->num_hit_groups; i++)
      rt_hit_group_fini(&so->hit_groups[i]);
   free(so->shaders);
   free(so->hit_groups);
   so->shaders = NULL;
   so->hit_groups = NULL;
   so->num_shaders = so->num_hit_groups = 0;
   so->cap_shaders = so->cap_hit_groups = 0;
}

static HRESULT
rt_so_finish(struct aurora_d3d12_state_object *so)
{
   if (so->type == D3D12DDI_STATE_OBJECT_TYPE_COLLECTION)
      return S_OK;
   if (so->type != D3D12DDI_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE) {
      aurora_d3d12_log("RT: state object type %u not supported", (unsigned)so->type);
      return E_NOTIMPL;
   }
   return rt_link(so);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateStateObjectSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATE_STATE_OBJECT_0054 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_state_object);
}

static HRESULT APIENTRY
aurora_d3d12_CreateStateObject(D3D12DDI_HDEVICE hDevice,
                               CONST D3D12DDIARG_CREATE_STATE_OBJECT_0054 *pArgs,
                               D3D12DDI_HSTATEOBJECT_0054 hSO,
                               D3D12DDI_HRTSTATEOBJECT_0054 hRTSO)
{
   (void)hRTSO;
   struct aurora_d3d12_state_object *so =
      (struct aurora_d3d12_state_object *)hSO.pDrvPrivate;
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!so || !pArgs)
      return E_INVALIDARG;
   memset(so, 0, sizeof(*so));
   so->dev = dev;
   so->type = pArgs->Type;

   HRESULT hr = rt_parse_subobjects(so, pArgs->NumSubobjects, pArgs->pSubobjects);
   if (SUCCEEDED(hr))
      hr = rt_so_finish(so);
   if (FAILED(hr)) {
      aurora_d3d12_log("RT: CreateStateObject type=%u failed hr=0x%08lx",
                       (unsigned)pArgs->Type, (unsigned long)hr);
      rt_so_free(so);
   }
   return hr;
}

static VOID APIENTRY
aurora_d3d12_DestroyStateObject(D3D12DDI_HDEVICE hDevice,
                                D3D12DDI_HSTATEOBJECT_0054 hSO)
{
   (void)hDevice;
   rt_so_free((struct aurora_d3d12_state_object *)hSO.pDrvPrivate);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateAddToStateObjectSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_ADD_TO_STATE_OBJECT_0072 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_state_object);
}

static HRESULT APIENTRY
aurora_d3d12_AddToStateObject(D3D12DDI_HDEVICE hDevice,
                              CONST D3D12DDIARG_ADD_TO_STATE_OBJECT_0072 *pArgs,
                              D3D12DDI_HSTATEOBJECT_0054 hSO,
                              D3D12DDI_HRTSTATEOBJECT_0054 hRTSO)
{
   (void)hRTSO;
   struct aurora_d3d12_state_object *so =
      (struct aurora_d3d12_state_object *)hSO.pDrvPrivate;
   const struct aurora_d3d12_state_object *parent =
      pArgs ? (const struct aurora_d3d12_state_object *)
                 pArgs->StateObjectToGrowFrom.pDrvPrivate
            : NULL;
   if (!so || !pArgs || !parent)
      return E_INVALIDARG;
   memset(so, 0, sizeof(*so));
   so->dev = (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   so->type = pArgs->Type;
   so->so_flags = parent->so_flags;

   /* The parent's definitions first, sharing identifiers, so every
    * identifier the parent handed out stays valid in the new object. */
   HRESULT hr = S_OK;
   for (uint32_t i = 0; i < parent->num_shaders && SUCCEEDED(hr); i++)
      if (!rt_import_shader(so, parent, &parent->shaders[i],
                            parent->shaders[i].name))
         hr = E_OUTOFMEMORY;
   for (uint32_t i = 0; i < parent->num_hit_groups && SUCCEEDED(hr); i++)
      if (!rt_import_hit_group(so, &parent->hit_groups[i],
                               parent->hit_groups[i].name))
         hr = E_OUTOFMEMORY;
   if (SUCCEEDED(hr)) {
      rt_merge_config(so, parent);
      hr = rt_parse_subobjects(so, pArgs->NumSubobjects, pArgs->pSubobjects);
   }
   if (SUCCEEDED(hr))
      hr = rt_so_finish(so);
   if (FAILED(hr)) {
      aurora_d3d12_log("RT: AddToStateObject failed hr=0x%08lx", (unsigned long)hr);
      rt_so_free(so);
   }
   return hr;
}

/* =========================================================================
 * State object properties
 * ========================================================================= */
static void *APIENTRY
aurora_d3d12_GetShaderIdentifier(D3D12DDI_HSTATEOBJECT_0054 hSO,
                                 LPCWSTR pExportName)
{
   struct aurora_d3d12_state_object *so =
      (struct aurora_d3d12_state_object *)hSO.pDrvPrivate;
   if (!so || !pExportName)
      return NULL;
   /* A collection gives no identifier for an export whose dependencies the
    * runtime reports unresolved; the pipeline that resolves them does, and
    * an export that had one keeps the same identifier there. */
   bool collection = so->type == D3D12DDI_STATE_OBJECT_TYPE_COLLECTION;
   int32_t si = rt_find_shader(so, pExportName);
   if (si >= 0) {
      const struct rt_shader *s = &so->shaders[si];
      if (!s->ident || (collection && s->unresolved))
         return NULL;
      return (void *)s->ident->bytes;
   }
   int32_t gi = rt_find_hit_group(so, pExportName);
   if (gi < 0)
      return NULL;
   const struct rt_hit_group *hg = &so->hit_groups[gi];
   if (collection) {
      const WCHAR *members[3] = { hg->ahit, hg->chit, hg->isec };
      for (unsigned m = 0; m < 3; m++) {
         int32_t ms = members[m] ? rt_find_shader(so, members[m]) : -1;
         if (ms >= 0 && so->shaders[ms].unresolved)
            return NULL;
      }
   }
   return (void *)hg->ident->bytes;
}

static UINT APIENTRY
aurora_d3d12_GetShaderStackSize(D3D12DDI_HSTATEOBJECT_0054 hSO,
                                LPCWSTR pExportName)
{
   struct aurora_d3d12_state_object *so =
      (struct aurora_d3d12_state_object *)hSO.pDrvPrivate;
   if (!so || !pExportName)
      return UINT32_MAX;

   /* "group::closesthit" / "::anyhit" / "::intersection" name one shader
    * of a hit group. */
   const WCHAR *sep = wcsstr(pExportName, L"::");
   if (sep) {
      size_t n = (size_t)(sep - pExportName);
      WCHAR *group = (WCHAR *)malloc((n + 1) * sizeof(WCHAR));
      if (!group)
         return UINT32_MAX;
      memcpy(group, pExportName, n * sizeof(WCHAR));
      group[n] = 0;
      int32_t gi = rt_find_hit_group(so, group);
      free(group);
      if (gi < 0)
         return UINT32_MAX;
      const WCHAR *what = sep + 2;
      const struct rt_hit_group *hg = &so->hit_groups[gi];
      for (uint32_t i = 0; i < so->num_groups; i++) {
         const struct rt_group *g = &so->groups[i];
         if (!g->is_hit_group || g->hit_group != (uint32_t)gi)
            continue;
         if (wcscmp(what, L"closesthit") == 0)
            return hg->chit ? g->stack_chit : UINT32_MAX;
         if (wcscmp(what, L"anyhit") == 0)
            return hg->ahit ? g->stack_ahit : UINT32_MAX;
         if (wcscmp(what, L"intersection") == 0)
            return hg->isec ? g->stack_isec : UINT32_MAX;
         return UINT32_MAX;
      }
      /* A collection has not been linked: nothing is measured yet. */
      return 0;
   }

   int32_t si = rt_find_shader(so, pExportName);
   if (si < 0)
      return UINT32_MAX;
   for (uint32_t i = 0; i < so->num_groups; i++) {
      if (!so->groups[i].is_hit_group && so->groups[i].shader == (uint32_t)si)
         return so->groups[i].stack_general;
   }
   return 0;
}

static UINT APIENTRY
aurora_d3d12_GetPipelineStackSize(D3D12DDI_HSTATEOBJECT_0054 hSO)
{
   struct aurora_d3d12_state_object *so =
      (struct aurora_d3d12_state_object *)hSO.pDrvPrivate;
   if (!so)
      return 0;
   return so->stack_size_set ? so->pipeline_stack_size : so->default_stack_size;
}

static void APIENTRY
aurora_d3d12_SetPipelineStackSize(D3D12DDI_HSTATEOBJECT_0054 hSO, UINT size)
{
   struct aurora_d3d12_state_object *so =
      (struct aurora_d3d12_state_object *)hSO.pDrvPrivate;
   if (!so)
      return;
   /* Honeykrisp's stack is static scratch sized for the declared depth. */
   so->pipeline_stack_size = size;
   so->stack_size_set = true;
}

/* =========================================================================
 * Command list
 * ========================================================================= */
void
aurora_d3d12_rt_set_pso1(struct aurora_d3d12_cmdlist *cmd,
                         struct aurora_d3d12_state_object *so)
{
   if (cmd)
      cmd->state_obj = so;
}

static VOID APIENTRY
aurora_d3d12_SetPipelineState1(D3D12DDI_HCOMMANDLIST hCmd,
                               D3D12DDI_HSTATEOBJECT_0054 hSO)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd)
      return;
   struct aurora_d3d12_state_object *so =
      (struct aurora_d3d12_state_object *)hSO.pDrvPrivate;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      if (cmd->bundle_op_count == cmd->bundle_op_cap) {
         uint32_t ncap = cmd->bundle_op_cap ? cmd->bundle_op_cap * 2u : 32u;
         struct aurora_d3d12_bundle_op *arr =
            (struct aurora_d3d12_bundle_op *)realloc(cmd->bundle_ops,
                                                     ncap * sizeof(*arr));
         if (!arr)
            return;
         cmd->bundle_ops = arr;
         cmd->bundle_op_cap = ncap;
      }
      struct aurora_d3d12_bundle_op *op = &cmd->bundle_ops[cmd->bundle_op_count++];
      memset(op, 0, sizeof(*op));
      op->kind = AURORA_BOP_SET_PSO1;
      op->pso1.so = so;
      return;
   }
   aurora_d3d12_rt_set_pso1(cmd, so);
}

static VkStridedDeviceAddressRegionKHR
rt_region(D3D12DDI_GPU_VIRTUAL_ADDRESS va, UINT64 size, UINT64 stride)
{
   VkStridedDeviceAddressRegionKHR r = { 0 };
   if (va && size) {
      r.deviceAddress = va;
      r.size = size;
      r.stride = stride;
   }
   return r;
}

/* Ends the render pass and binds the pipeline set by SetPipelineState1 and
 * the compute root arguments.  False (logged once) without a linked
 * raytracing pipeline. */
static bool
rt_begin_trace(struct aurora_d3d12_cmdlist *cmd)
{
   struct aurora_d3d12_state_object *so = cmd->state_obj;
   if (!cmd->vk_cmd || !cmd->dev || !cmd->dev->hk_ready || !so ||
       !so->pipeline || !so->pso) {
      static volatile LONG warned;
      if (InterlockedExchange(&warned, 1) == 0)
         aurora_d3d12_log("RT: DispatchRays without a linked raytracing pipeline");
      return false;
   }
   aurora_d3d12_cmdlist_end_render_pass(cmd);
   cmd->dev->vkt->CmdBindPipeline(cmd->vk_cmd,
                                  VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                  so->pipeline);
   aurora_d3d12_cmdlist_bind_rt_resources(cmd, so->pso, NULL);
   return true;
}

/* ExecuteIndirect with a DISPATCH_RAYS command signature (called from
 * aurora_d3d12_cmdlist.c).  The D3D12 argument record and
 * VkTraceRaysIndirectCommand2KHR have the same layout, so each command's
 * arguments are read by the GPU in place.  A count buffer is not read:
 * MaxCount commands run, as on the indirect compute dispatch path. */
_Static_assert(offsetof(D3D12DDIARG_DISPATCH_RAYS_0054, MissShaderTable) ==
               offsetof(VkTraceRaysIndirectCommand2KHR, missShaderBindingTableAddress),
               "D3D12 dispatch-rays arguments must match Vulkan's");
_Static_assert(offsetof(D3D12DDIARG_DISPATCH_RAYS_0054, HitGroupTable) ==
               offsetof(VkTraceRaysIndirectCommand2KHR, hitShaderBindingTableAddress),
               "D3D12 dispatch-rays arguments must match Vulkan's");
_Static_assert(offsetof(D3D12DDIARG_DISPATCH_RAYS_0054, CallableShaderTable) ==
               offsetof(VkTraceRaysIndirectCommand2KHR, callableShaderBindingTableAddress),
               "D3D12 dispatch-rays arguments must match Vulkan's");
_Static_assert(offsetof(D3D12DDIARG_DISPATCH_RAYS_0054, Width) ==
               offsetof(VkTraceRaysIndirectCommand2KHR, width),
               "D3D12 dispatch-rays arguments must match Vulkan's");

void
aurora_d3d12_rt_execute_indirect(struct aurora_d3d12_cmdlist *cmd,
                                 uint64_t args_va, uint32_t max_count,
                                 uint32_t stride, bool has_count_buffer)
{
   if (!cmd || !args_va || !max_count)
      return;
   if (!cmd->dev || !cmd->dev->vk_caps.ext_rt_maintenance1) {
      static volatile LONG warned_ext;
      if (InterlockedExchange(&warned_ext, 1) == 0)
         aurora_d3d12_log("RT: indirect DispatchRays needs "
                          "VK_KHR_ray_tracing_maintenance1; dropped");
      return;
   }
   if (has_count_buffer && max_count > 1) {
      static volatile LONG warned_count;
      if (InterlockedExchange(&warned_count, 1) == 0)
         aurora_d3d12_log("RT: indirect DispatchRays count buffer not read; "
                          "running MaxCount=%u commands", max_count);
   }
   if (!rt_begin_trace(cmd))
      return;
   for (uint32_t i = 0; i < max_count; i++)
      cmd->dev->vkt->CmdTraceRaysIndirect2KHR(cmd->vk_cmd,
                                              args_va + (uint64_t)i * stride);
   cmd->has_commands = true;
}

void
aurora_d3d12_rt_dispatch_rays(struct aurora_d3d12_cmdlist *cmd,
                              const D3D12DDIARG_DISPATCH_RAYS_0054 *pArgs)
{
   if (!cmd || !pArgs)
      return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      static volatile LONG warned_bundle;
      if (InterlockedExchange(&warned_bundle, 1) == 0)
         aurora_d3d12_log("RT: DispatchRays in a bundle is not recorded");
      return;
   }
   if (!pArgs->Width || !pArgs->Height || !pArgs->Depth)
      return;
   /* D3D12_RAYTRACING_MAX_RAY_GENERATION_SHADER_THREADS (1 << 30):
    * drop out-of-spec huge launches so they do not hang/TDR the GPU
    * (test_raytracing_huge_dispatch). */
   const uint64_t max_threads = UINT64_C(1) << 30;
   const uint64_t wh = (uint64_t)pArgs->Width * (uint64_t)pArgs->Height;
   if (wh > max_threads || wh * (uint64_t)pArgs->Depth > max_threads)
      return;
   if (!rt_begin_trace(cmd))
      return;
   struct aurora_d3d12_device *dev = cmd->dev;

   /* D3D12 tables use Vulkan's layout (32-byte handle, then the record), so
    * they are passed by address. */
   VkStridedDeviceAddressRegionKHR rg =
      rt_region(pArgs->RayGenerationShaderRecord.StartAddress,
                pArgs->RayGenerationShaderRecord.SizeInBytes,
                pArgs->RayGenerationShaderRecord.SizeInBytes);
   VkStridedDeviceAddressRegionKHR miss =
      rt_region(pArgs->MissShaderTable.StartAddress,
                pArgs->MissShaderTable.SizeInBytes,
                pArgs->MissShaderTable.StrideInBytes);
   VkStridedDeviceAddressRegionKHR hit =
      rt_region(pArgs->HitGroupTable.StartAddress,
                pArgs->HitGroupTable.SizeInBytes,
                pArgs->HitGroupTable.StrideInBytes);
   VkStridedDeviceAddressRegionKHR call =
      rt_region(pArgs->CallableShaderTable.StartAddress,
                pArgs->CallableShaderTable.SizeInBytes,
                pArgs->CallableShaderTable.StrideInBytes);

   dev->vkt->CmdTraceRaysKHR(cmd->vk_cmd, &rg, &miss, &hit, &call,
                             pArgs->Width, pArgs->Height, pArgs->Depth);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_DispatchRays(D3D12DDI_HCOMMANDLIST hCmd,
                          CONST D3D12DDIARG_DISPATCH_RAYS_0054 *pArgs)
{
   aurora_d3d12_rt_dispatch_rays(
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate, pArgs);
}

/* =========================================================================
 * Table fill (called from aurora_d3d12_rt.c)
 * ========================================================================= */
void
aurora_d3d12_rt_pipeline_fill_device_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f)
{
   f->pfnCalcPrivateStateObjectSize = aurora_d3d12_CalcPrivateStateObjectSize;
   f->pfnCreateStateObject = aurora_d3d12_CreateStateObject;
   f->pfnDestroyStateObject = aurora_d3d12_DestroyStateObject;
   f->pfnGetShaderIdentifier = aurora_d3d12_GetShaderIdentifier;
   f->pfnGetShaderStackSize = aurora_d3d12_GetShaderStackSize;
   f->pfnGetPipelineStackSize = aurora_d3d12_GetPipelineStackSize;
   f->pfnSetPipelineStackSize = aurora_d3d12_SetPipelineStackSize;
}

#define RT_FILL_DEVICE_0072(f) do { \
   (f)->pfnCalcPrivateStateObjectSize = aurora_d3d12_CalcPrivateStateObjectSize; \
   (f)->pfnCreateStateObject = aurora_d3d12_CreateStateObject; \
   (f)->pfnDestroyStateObject = aurora_d3d12_DestroyStateObject; \
   (f)->pfnGetShaderIdentifier = aurora_d3d12_GetShaderIdentifier; \
   (f)->pfnGetShaderStackSize = aurora_d3d12_GetShaderStackSize; \
   (f)->pfnGetPipelineStackSize = aurora_d3d12_GetPipelineStackSize; \
   (f)->pfnSetPipelineStackSize = aurora_d3d12_SetPipelineStackSize; \
   (f)->pfnCalcPrivateAddToStateObjectSize = \
      aurora_d3d12_CalcPrivateAddToStateObjectSize; \
   (f)->pfnAddToStateObject = aurora_d3d12_AddToStateObject; \
} while (0)

void
aurora_d3d12_rt_pipeline_fill_device_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f)
{
   RT_FILL_DEVICE_0072(f);
}

void
aurora_d3d12_rt_pipeline_fill_device_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f)
{
   RT_FILL_DEVICE_0072(f);
}

void
aurora_d3d12_rt_pipeline_fill_cmdlist_0054(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *f)
{
   f->pfnSetPipelineState1 = aurora_d3d12_SetPipelineState1;
   f->pfnDispatchRays = aurora_d3d12_DispatchRays;
}

void
aurora_d3d12_rt_pipeline_fill_cmdlist_0074(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *f)
{
   f->pfnSetPipelineState1 = aurora_d3d12_SetPipelineState1;
   f->pfnDispatchRays = aurora_d3d12_DispatchRays;
}

void
aurora_d3d12_rt_pipeline_fill_cmdlist_0094(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *f)
{
   f->pfnSetPipelineState1 = aurora_d3d12_SetPipelineState1;
   f->pfnDispatchRays = aurora_d3d12_DispatchRays;
}
