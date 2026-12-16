/* Apple-compiled, monolithic shaders. The optional static rows are generated
 * from one chip's inspected compiler output; compiler responses name their
 * own chip. Never infer the ABI from code size. */
#include "hk_isim.h"
#include "hk_isim_generated.h"
#include "hk_isim_dynamic.h"
#include "hk_isim_dynamic_link.h"
#include "hk_isim_compute_abi.h"
#include "hk_isim_tiles.h"
#include "util/format/u_format.h"
#include "util/log.h"

/* hk_isim_generated.h is generated per chip, and its static rows import only
 * on its ISIM_CHIP (isim_import_pair()). A build for one chip names that chip
 * in hk_isim_target.h, written by the build beside the generated header and
 * untracked like it ("#define ISIM_TARGET_CHIP AGX_CHIP_G17P"): a header
 * generated for any other chip then fails the build. */
#if __has_include("hk_isim_target.h")
#include "hk_isim_target.h"
_Static_assert(ISIM_CHIP == ISIM_TARGET_CHIP,
               "hk_isim_generated.h was generated for another chip than "
               "hk_isim_target.h names");
#endif
#define ISIM_STRINGIFY_(x) #x
#define ISIM_STRINGIFY(x) ISIM_STRINGIFY_(x)
/* The static rows' chip, named in the binary for auditing a driver against
 * the device it ships for: strings libvulkan_aurora.so | grep isim-chip. */
PUBLIC extern const char isim_static_rows_chip[];
PUBLIC const char isim_static_rows_chip[] = "isim-chip " ISIM_STRINGIFY(ISIM_CHIP);

/* Published rows are immutable for the lifetime of this ICD. Reserve
 * independent IDs for compiler responses, deduplicated across devices. */
#define ISIM_DYNAMIC_FIRST 32768
static_assert(ARRAY_SIZE(recipes) < ISIM_DYNAMIC_FIRST, "native recipe ids");
struct isim_extra {
   struct isim_recipe recipe;
   enum agx_chip chip;
   /* Linkage blob: version 2 is at most 7 + 2 * (32 + 4) bytes. */
   uint8_t link[96], len;
};
static struct isim_extra isim_extra_rows[1024];
static unsigned isim_extra_count;
static simple_mtx_t isim_extra_lock = SIMPLE_MTX_INITIALIZER;

/* The compiler target that produced a response, as its blob names it. */
static const char *
isim_chip_name(enum agx_chip chip)
{
   switch (chip) {
   case AGX_CHIP_G15S: return "g15s";
   case AGX_CHIP_G16G: return "g16g";
   case AGX_CHIP_G17P: return "g17p";
   case AGX_CHIP_G17S: return "g17s";
   default: return NULL;
   }
}

/* Compiler responses carry their own target, so any device of a supported
 * chip can import them. Only the static rows are bound to ISIM_CHIP. */
static unsigned
isim_register_extra(enum agx_chip device_chip, const uint8_t *data, size_t len)
{
   const char *chip = isim_chip_name(device_chip);
   if (!chip || !data || len < 13)
      return 0;
   uint32_t n;
   memcpy(&n, data + 4, sizeof(n));
   struct isim_extra row = {.chip = device_chip};
   if (memcmp(data, chip, 4) || n > len - 13 || len - 8 - n > sizeof(row.link) ||
       !isim_decode_recipe(&row.recipe, data + 8, n))
      return 0;
   row.len = len - 8 - n;
   memcpy(row.link, data + 8 + n, row.len);
   simple_mtx_lock(&isim_extra_lock);
   unsigned i;
   for (i = 0; i < isim_extra_count; i++) {
      if (!memcmp(&row, &isim_extra_rows[i], sizeof(row)))
         break;
   }
   if (i == isim_extra_count && i < ARRAY_SIZE(isim_extra_rows))
      isim_extra_rows[isim_extra_count++] = row;
   simple_mtx_unlock(&isim_extra_lock);
   return i < ARRAY_SIZE(isim_extra_rows) ? ISIM_DYNAMIC_FIRST + i : 0;
}

const struct isim_recipe *
isim_recipe_for(unsigned id)
{
   if (id >= ISIM_DYNAMIC_FIRST && id - ISIM_DYNAMIC_FIRST < ARRAY_SIZE(isim_extra_rows))
      return &isim_extra_rows[id - ISIM_DYNAMIC_FIRST].recipe;
   return id && id <= ARRAY_SIZE(recipes) ? &recipes[id - 1] : NULL;
}

/* Record FUNCTIONS: write each linked function's address, the image address
 * plus its offset, into the relocated immediates of the constant program and
 * main, in the upload and in the copy later links read. The worker left the
 * offset in each low half and 0 in each high half: check that first, so a
 * patch never lands on anything else. */
static bool
isim_link_functions(struct hk_shader *s, const struct isim_functions *f)
{
   uint8_t *map = s->bo ? agx_bo_map(s->bo) : NULL;
   const uint64_t base = map ? hk_shader_code_va(s) : 0;
   const uint32_t size = s->b.info.binary_size;
   uint8_t *code = (uint8_t *)s->b.binary;
   if (!base || !code || size != s->code_size || (base >> 32) != ((base + size - 1) >> 32))
      return false;
   for (unsigned i = 0; i < f->npatch; i++) {
      const struct isim_function_patch *e = &f->patches[i];
      const uint8_t *bits = f->bits[e->bitmap];
      uint32_t old = 0;
      for (unsigned b = 0; b < 32; b++)
         old |= (uint32_t)((code[e->at + bits[b] / 8] >> (bits[b] % 8)) & 1) << b;
      if (old != (e->high ? 0 : f->offsets[e->index]))
         return false;
   }
   for (unsigned i = 0; i < f->npatch; i++) {
      const struct isim_function_patch *e = &f->patches[i];
      const uint8_t *bits = f->bits[e->bitmap];
      const uint32_t value = e->high ? (uint32_t)(base >> 32)
                                     : (uint32_t)(base + f->offsets[e->index]);
      for (unsigned b = 0; b < 32; b++) {
         uint8_t *byte = &code[e->at + bits[b] / 8];
         const uint8_t bit = 1u << (bits[b] % 8);
         *byte = (value >> b) & 1 ? (*byte | bit) : (*byte & ~bit);
      }
   }
   if (code != map + s->bo_offset)
      memcpy(map + s->bo_offset, code, size);
   return true;
}

/* Whether the pass holds Apple's slot for attachment rt at its own slot's
 * offset. Equal footprints do. So does R8 or R8G8 sRGB: the pass keeps it in
 * a 4-byte SRGBA8 slot of encoded sRGB bytes, channel c at byte c, and
 * Apple keeps the 1 or 2 channels in a slot of that many bytes, which its
 * code fills with the same encoded bytes (LLDCOL/LSTCOL move raw bytes and
 * Apple's code encodes and decodes sRGB itself, as for RGBA8 and BGRA8 sRGB,
 * whose 4-byte slots match and are pixel-exact on all four chips). Apple's
 * slot is then the first bytes of the pass's, and the relocator keeps every
 * access inside Apple's size. */
static bool
isim_tile_slot_holds(const struct agx_tilebuffer_layout *tib, unsigned rt,
                     unsigned apple_size)
{
   const enum pipe_format f = tib->logical_format[rt];
   if (f == PIPE_FORMAT_NONE || tib->spilled[rt])
      return false;
   if (agx_tilebuffer_format_size_B(f) == apple_size)
      return true;
   return (f == PIPE_FORMAT_R8_SRGB || f == PIPE_FORMAT_R8G8_SRGB) &&
          apple_size == util_format_get_nr_components(f) &&
          agx_tilebuffer_physical_format(tib, rt) ==
             (enum pipe_format)AIL_ISA_FORMAT_SRGBA8 &&
          agx_tilebuffer_format_size_B(f) == 4;
}

int
isim_link_tiles(const struct hk_shader *s, const struct agx_fs_epilog_key *key,
                struct agx_shader_part *part)
{
   const unsigned id = s->info.isim_recipe;
   const struct isim_recipe *r = isim_recipe_for(id);
   if (r && !r->apple_tiles)
      return 0;
   if (!r || s->info.stage != MESA_SHADER_FRAGMENT || !s->b.binary ||
       s->b.info.main_offset > s->b.info.binary_size ||
       s->b.info.main_size > s->b.info.binary_size - s->b.info.main_offset)
      return -1;
   const enum agx_chip chip = id >= ISIM_DYNAMIC_FIRST
      ? isim_extra_rows[id - ISIM_DYNAMIC_FIRST].chip : ISIM_CHIP;

   /* Record TILES: TARGETS holds Apple's slots, which the code reaches. */
   const struct agx_tilebuffer_layout tib = agx_fs_epilog_tilebuffer_layout(key);
   struct isim_tile_map map = {.count = r->rt_count};
   bool apple = false, moved = false;
   for (unsigned rt = 0; rt < r->rt_count; ++rt) {
      map.from[rt] = r->tile_offsets[rt];
      map.size[rt] = r->tile_sizes[rt];
      map.to[rt] = -1;
      if (!map.size[rt])
         continue;
      apple = true;
      if (isim_tile_slot_holds(&tib, rt, map.size[rt]))
         map.to[rt] = agx_tilebuffer_offset_B(&tib, rt);
      moved |= map.to[rt] != map.from[rt];
   }
   if (!apple || !moved)
      return 0;

   uint8_t *code = malloc(s->b.info.binary_size);
   if (!code)
      return -1;
   memcpy(code, s->b.binary, s->b.info.binary_size);
   const int accesses = isim_relocate_tiles(chip == AGX_CHIP_G17S,
                                            code + s->b.info.main_offset,
                                            s->b.info.main_size, &map);
   if (accesses < 0) {
      const unsigned rt = -2 - accesses;
      if (accesses == -1)
         mesa_loge("isim: recipe %u: a colour tile access reaches no attachment", id);
      else if (map.to[rt] < 0)
         mesa_loge("isim: recipe %u: the pass has no %u-byte tilebuffer slot for "
                   "attachment %u (%s%s)", id, map.size[rt], rt,
                   util_format_short_name(tib.logical_format[rt]),
                   tib.spilled[rt] ? ", spilled" : "");
      else
         mesa_loge("isim: recipe %u: an access runs past attachment %u's %u-byte slot",
                   id, rt, map.size[rt]);
      free(code);
      return -1;
   }
   *part = s->b;
   part->binary = code;
   return 1;
}

/* mesh_link: the row's link blob is a mesh pipeline's (isim_mesh_link()),
 * which shares version 2 with the generic linkage blob but not its layout. */
static VkResult
isim_compiled_stage_linked(struct hk_device *dev, struct hk_shader *s,
                           unsigned id, bool fs, const void *text,
                           const uint8_t *digest, bool mesh_link)
{
   const struct isim_recipe *r = isim_recipe_for(id);
   const struct isim_stage *p = &r->stages[fs];
   const mesa_shader_stage stage = fs ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
   const bool packed = r->packed && !fs;
   struct isim_vertex vertex;
   if (!isim_decode_vertex(r, &vertex))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const bool bounded = !fs && vertex.guard;
   VkResult result = hk_init_link_ht(s, stage);
   if (result != VK_SUCCESS)
      return result;

   size_t size = p->size;
   if (!size || p->entry >= size || p->pre_size > p->entry ||
       !p->gprs || p->gprs > 256 || p->uniforms > 512 ||
       (bounded && (packed || vertex.guard >= size - p->entry)))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   s->b.binary = malloc(size + (packed || bounded ? AGX3_ISEL_MAX_LENGTH : 0));
   if (!s->b.binary)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   memcpy(s->b.binary, text, size);
   if (packed) {
      /* VfxU10 has the same r0 vertex ID and 48-byte fetch as Vfx. */
      uint8_t *code = s->b.binary;
      const uint8_t rld[] = {0x0c, 0xdd, 0x10, 0x06};
      if (p->entry || size < 16 || memcmp(code, rld, 4))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      const struct agx3_isel_desc guard = {
         .cmp1_uniform = true, .cmp1 = 4, .cond = AGX3_ISEL_ICOND_ULT,
         .false_kind = AGX3_ISEL_IMMEDIATE, .wait_mask = 1,
         .explicit_hints = true, .dest_cache = true,
      };
      uint8_t op[AGX3_ISEL_MAX_LENGTH], len;
      if (!agx3_isel_encode(agx_chip_isa_encoding(dev->dev.chip), &guard, op, &len))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      memmove(code + 4 + len, code + 4, size - 4);
      memcpy(code + 4, op, len);
      size += len;
   }
   if (bounded) {
      /* Apple's stage_in fetch is unchecked. Right after the shader reads its
       * vertex ID, select 0 for an ID at or past the element count every
       * fetched PerVertex buffer holds (load 248), even on GPU-written
       * indices. The worker checked that no branch crosses this point. */
      const struct agx3_isel_desc guard = {
         .dest = vertex.reg, .cmp0 = vertex.reg, .sel_true = vertex.reg,
         .cmp1_uniform = true, .cmp1 = vertex.clamp, .cond = AGX3_ISEL_ICOND_ULT,
         .false_kind = AGX3_ISEL_IMMEDIATE, .wait_mask = 1u << (vertex.slot - 1),
         .explicit_hints = true, .dest_cache = true,
      };
      uint8_t op[AGX3_ISEL_MAX_LENGTH], len;
      if (!agx3_isel_encode(agx_chip_isa_encoding(dev->dev.chip), &guard, op, &len))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      uint8_t *at = (uint8_t *)s->b.binary + p->entry + vertex.guard;
      memmove(at + len, at, size - p->entry - vertex.guard);
      memcpy(at, op, len);
      size += len;
   }
   s->code_ptr = s->b.binary;
   s->code_size = size;
   struct hk_api_shader *obj = container_of(s, struct hk_api_shader, variants[0]);
   vk_shader_init_cache_obj(&dev->vk, &obj->vk, digest, sizeof(blake3_hash));
   s->info.isim_monolithic = true;
   s->info.isim_recipe = id;
   s->info.isim_xgc = fs && r->release == 0x2f0;
   s->info.isim_owns_pixel = fs && (r->flags & ISIM_RECIPE_OWNS_PIXEL);
   s->info.stage = stage;
   s->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   s->info.agx3_root_reads = HK_ROOT_READS_VERTEX_INPUT | HK_ROOT_READS_PUSH |
                             HK_ROOT_READS_ADDRESS;
   s->info.agx3_push_read_dwords = UINT64_MAX;
   s->info.reads_external_memory = true;
   bool heap = false; /* bindless textures are in no texture mask */
   for (unsigned j = 0; j < p->ptr_count && j < ARRAY_SIZE(p->pointers); j++)
      heap |= p->pointers[j] == ISIM_POINTER_TEXTURE_HEAP;
   s->info.reads_images = p->textures != 0 || heap;
   struct agx_shader_info *i = &s->b.info;
   *i = (struct agx_shader_info){
      .stage = stage, .nr_gprs = p->gprs, .scratch_size = p->scratch,
      .binary_size = size, .main_size = size - p->entry, .main_offset = p->entry,
      .agx3_staging_known = true, .agx3_staging_halfs = p->staging,
      .agx3_root_uniform_usage_valid = true, .push_count = p->uniforms,
   };
   if (p->pre_size) {
      /* Inputs from half 64 on: record PREAMBLE, and a linked fragment's
       * record FUNCTIONS. */
      static_assert(ARRAY_SIZE(p->live_high) + 1 == AGX3_CPROG_INPUT_WORDS, "preamble input words");
      uint64_t inputs[AGX3_CPROG_INPUT_WORDS] = {p->live};
      for (unsigned w = 1; w < AGX3_CPROG_INPUT_WORDS; w++)
         inputs[w] = p->live_high[w - 1];
      if (fs)
         inputs[1] |= r->functions.live_high;
      bool live = false;
      for (unsigned w = 0; w < AGX3_CPROG_INPUT_WORDS; w++)
         live |= inputs[w] != 0;
      if (!agx3_cprog_inputs_init(inputs, &i->agx3_preamble_inputs))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      i->has_preamble = true;
      i->preamble_size = p->pre_size;
      i->nr_preamble_gprs = p->pre_gprs;
      i->agx3_preamble_staging_known = true;
      i->agx3_preamble_staging_halfs = p->pre_staging;
      i->agx3_preamble_uniform_inputs = i->agx3_preamble_tps_inputs = live;
      i->preamble_scratch_size = MAX2(p->pre_scratch, i->agx3_preamble_inputs.storage_bytes);
      if (!hk_g17p_native_cprog_qualified(i))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   if (id >= ISIM_DYNAMIC_FIRST) {
      const struct isim_extra *row = &isim_extra_rows[id - ISIM_DYNAMIC_FIRST];
      if (!(mesh_link ? isim_mesh_link(s, fs, row->link, row->len)
                      : isim_dynamic_link(s, fs, row->link, row->len)))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   } else {
      isim_linkage(s, id, fs);
   }
   if (fs) {
      s->info.fs.g17p_samples = r->samples;
      /* (d) Apple's fragment writes depth and stencil itself (DEPTHF), after
       * clamping a depth to the viewport range (ISIM_LOAD_DEPTH_RANGE). */
      s->info.fs.epilog_key.write_z = !!(r->flags & ISIM_RECIPE_WRITES_DEPTH);
      s->info.fs.epilog_key.write_s = !!(r->flags & ISIM_RECIPE_WRITES_STENCIL);
      /* Its alpha-to-coverage is a coverage update in the program itself. */
      s->info.fs.a2c_in_main = !!(r->flags & ISIM_RECIPE_ALPHA_TO_COVERAGE);
      i->depth_layout = (r->flags & ISIM_RECIPE_WRITES_DEPTH) ? FRAG_DEPTH_LAYOUT_ANY
                                                             : FRAG_DEPTH_LAYOUT_UNCHANGED;
      for (unsigned j = 0; j < p->ptr_count; j++)
         s->info.isim_depth_range |= p->pointers[j] == ISIM_LOAD_DEPTH_RANGE;
      /* Loader partitions come from Apple's release mask; the written
       * attachments (classes) may differ (read-only [[color(n)]],
       * raster_order_group). */
      if (r->flags & ISIM_RECIPE_OWNS_PIXEL) {
         /* (q) Release 0: the loader releases no colour partition, so the
          * fragment orders all three (its gate wait takes every class). */
         i->agx3_colour_link.colour_classes = 7u;
      } else if (r->classes) {
         i->agx3_colour_link.colour_classes = isim_release_partitions(r->release);
         if (!i->agx3_colour_link.colour_classes)
            return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      } else {
         i->agx3_colour_link.colour_classes = 0;
      }
      i->color_rts_written = r->classes;
      s->info.fs.epilog_key.loc_written = r->classes;
      i->outputs = (uint64_t)r->classes << FRAG_RESULT_DATA0;
      i->reads_tib = true;
      /* Class 0 belongs to shaders with coverage writes. Xgc also owns class 1. */
      i->writes_sample_mask = !(r->release & 1);
      /* A fragment that stores to device buffers makes the draw write
       * memory (barriers, render packing). Its tests run where Apple's depth
       * mode puts them: late (ANY) unless the recipe keeps them early
       * (UNCHANGED, ISIM_RECIPE_EARLY_TESTS), as for a fragment that stores
       * nothing, so that only fragments that pass store. */
      const bool late_stores = (r->flags & ISIM_RECIPE_WRITES_MEMORY) &&
                               !(r->flags & ISIM_RECIPE_EARLY_TESTS);
      if (r->flags & ISIM_RECIPE_WRITES_MEMORY) {
         s->info.fs.writes_memory = late_stores;
         s->info.writes_external_memory = true;
      }
      i->early_fragment_tests = !i->writes_sample_mask && !late_stores;
      i->needs_quad_derivatives = i->disable_tri_merging = p->textures != 0;
      i->g17p_sampled_fragment = p->textures && dev->dev.chip != AGX_CHIP_G17S;
   } else {
      /* The layer is 0 unless Metal's vertex program writes it. */
      s->info.default_layer_zero = !(s->b.info.outputs & VARYING_BIT_LAYER);
      for (unsigned j = 0; j < p->ptr_count; j++)
         i->uses_base_param |= p->pointers[j] == 45;
      for (unsigned j = 0; j < p->load_count; j++)
         i->uses_base_param |= p->loads[j].binding == 45;
      struct hk_agx3_g17p_vertex_compile_info info;
      hk_g17p_vertex_compile_info_init(s, i->has_preamble, &info);
      if (!hk_agx3_g17p_vertex_program_info(dev->dev.chip, &info, &s->agx3_vdm_state_update))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   result = hk_upload_shader(dev, s);
   if (result == VK_SUCCESS && fs && r->functions.count &&
       !isim_link_functions(s, &r->functions))
      result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   s->compiled = result == VK_SUCCESS;
   return result;
}

/* The address of each linked function of an imported fragment (record
 * FUNCTIONS), in request order: the entry a visible function table holds. */
PUBLIC VkResult
isim_shader_functions(VkShaderEXT shader, uint32_t count, uint64_t *out);

PUBLIC VkResult
isim_shader_functions(VkShaderEXT shader, uint32_t count, uint64_t *out)
{
   struct vk_shader *v = vk_shader_from_handle(shader);
   if (!v || v->ops != &hk_shader_ops || v->stage != MESA_SHADER_FRAGMENT || !out)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const struct hk_shader *s = &container_of(v, struct hk_api_shader, vk)->variants[0];
   const struct isim_recipe *r =
      s->info.isim_monolithic ? isim_recipe_for(s->info.isim_recipe) : NULL;
   if (!r || !s->compiled || !s->bo || !r->functions.count || count != r->functions.count)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   for (unsigned i = 0; i < count; i++)
      out[i] = hk_shader_code_va(s) + r->functions.offsets[i];
   return VK_SUCCESS;
}

static VkResult
isim_compiled_stage(struct hk_device *dev, struct hk_shader *s, unsigned id,
                    bool fs, const void *text, const uint8_t *digest)
{
   return isim_compiled_stage_linked(dev, s, id, fs, text, digest, false);
}

static VkResult
isim_import_pair(VkDevice device, const void *vs, size_t vs_size,
                 const void *fs, size_t fs_size, VkShaderEXT *out, unsigned id)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   const struct isim_recipe *r = isim_recipe_for(id);
   const enum agx_chip chip = id >= ISIM_DYNAMIC_FIRST
      ? isim_extra_rows[id - ISIM_DYNAMIC_FIRST].chip : ISIM_CHIP;
   /* A fragment stage exists exactly when the recipe has a pixel release; it
    * may write no colour slot (isim_decode_core()). */
   if (!r || dev->dev.chip != chip || dev->vk.shader_ops != &hk_device_shader_ops ||
       !out || !vs || (isim_recipe_fragment(r) && !fs) || vs_size != r->stages[0].size || fs_size != r->stages[1].size)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   const unsigned count = isim_recipe_fragment(r) ? 2 : 1;
   blake3_hash digests[2];
   for (unsigned i = 0; i < count; ++i) {
      char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_compute(i ? fs : vs, i ? fs_size : vs_size, digests[i]);
      _mesa_blake3_format(hex, digests[i]);
      if (strcmp(hex, r->stages[i].digest))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   struct hk_api_shader *obj[2] = {NULL, NULL};
   for (unsigned i = 0; i < count; ++i) {
      const mesa_shader_stage stage = i ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
      obj[i] = vk_shader_zalloc(&dev->vk, &hk_shader_ops, stage, NULL,
                                hk_api_shader_size(stage, 0));
      VkResult result = obj[i] ? isim_compiled_stage(dev, &obj[i]->variants[0], id,
                                                      i, i ? fs : vs, digests[i])
                               : VK_ERROR_OUT_OF_HOST_MEMORY;
      if (result != VK_SUCCESS) {
         for (unsigned j = 0; j <= i; ++j)
            if (obj[j])
               hk_api_shader_destroy(&dev->vk, &obj[j]->vk, NULL);
         return result;
      }
   }
   out[0] = vk_shader_to_handle(&obj[0]->vk);
   out[1] = obj[1] ? vk_shader_to_handle(&obj[1]->vk) : VK_NULL_HANDLE;
   return VK_SUCCESS;
}

PUBLIC VkResult
isim_import_compiled(VkDevice device, const void *vs, size_t vs_size,
                     const void *fs, size_t fs_size, VkShaderEXT *out, unsigned id);

PUBLIC VkResult
isim_import_compiled(VkDevice device, const void *vs, size_t vs_size,
                     const void *fs, size_t fs_size, VkShaderEXT *out, unsigned id)
{
   if (id >= ISIM_DYNAMIC_FIRST)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   return isim_import_pair(device, vs, vs_size, fs, fs_size, out, id);
}

/* The recipe containers, ISR2 record tags (hex) and linkage blob versions
 * past 1 (L<n>) this driver decodes and honours. The runtime frames this string after every native compile request,
 * so a worker answers only in a form this driver takes, or refuses by name.
 * Add a tag here in the commit that teaches isim_decode_recipe to honour it. */
#define ISIM_RECIPE_ACCEPT "ISR1 ISR2 01 03 10 11 12 13 20 21 30 31 38 39 L2 FZ FW FD RC UL LD VA PO SW"
static const char isim_recipe_accept_text[] =
   "isim-accept " ISIM_RECIPE_ACCEPT " " ISIM_COMPUTE_ACCEPT;

PUBLIC const char *
isim_recipe_accept(void);

PUBLIC const char *
isim_recipe_accept(void)
{
   return isim_recipe_accept_text + sizeof("isim-accept ") - 1;
}

PUBLIC VkResult
isim_import_dynamic(VkDevice device, const void *vs, size_t vs_size,
                    const void *fs, size_t fs_size, VkShaderEXT *out,
                    const uint8_t *data, size_t len);

PUBLIC VkResult
isim_import_dynamic(VkDevice device, const void *vs, size_t vs_size,
                    const void *fs, size_t fs_size, VkShaderEXT *out,
                    const uint8_t *data, size_t len)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   return isim_import_pair(device, vs, vs_size, fs, fs_size, out,
                           dev ? isim_register_extra(dev->dev.chip, data, len) : 0);
}
