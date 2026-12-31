/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Standalone offline replay tool for captured pre-backend binary NIR shaders
 * (.nir.bin + .key.bin). Compiles each captured shader through
 * agx_compile_shader_nir() and emits deterministic stats + binary SHA-256.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_debug.h"
#include "aurora/compiler/agx_nir_replay_format.h"
#include "aurora/lib/agx_chip.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/macros.h"
#include "util/ralloc.h"

/* Minimal self-contained FIPS 180-4 SHA-256 so the tool needs no external lib. */
static const uint32_t sha256_k[64] = {
   0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
   0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
   0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
   0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
   0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
   0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
   0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
   0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
   0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
   0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
   0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static inline uint32_t
rotr32(uint32_t x, unsigned n)
{
   return (x >> n) | (x << (32u - n));
}

static void
sha256_transform(uint32_t state[8], const uint8_t block[64])
{
   uint32_t w[64];
   for (unsigned i = 0; i < 16; ++i) {
      w[i] = ((uint32_t)block[i * 4] << 24) |
             ((uint32_t)block[i * 4 + 1] << 16) |
             ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
   }
   for (unsigned i = 16; i < 64; ++i) {
      uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
   }

   uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
   uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

   for (unsigned i = 0; i < 64; ++i) {
      uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + S1 + ch + sha256_k[i] + w[i];
      uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
   }

   state[0] += a;
   state[1] += b;
   state[2] += c;
   state[3] += d;
   state[4] += e;
   state[5] += f;
   state[6] += g;
   state[7] += h;
}

static void
sha256_compute(const uint8_t *data, size_t len, uint8_t out[32])
{
   uint32_t state[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
   };
   uint8_t buf[64];
   size_t off = 0;

   while (len - off >= 64) {
      sha256_transform(state, data + off);
      off += 64;
   }

   size_t rem = len - off;
   if (rem)
      memcpy(buf, data + off, rem);
   buf[rem++] = 0x80u;

   if (rem > 56) {
      memset(buf + rem, 0, 64 - rem);
      sha256_transform(state, buf);
      rem = 0;
   }
   memset(buf + rem, 0, 56 - rem);

   uint64_t bit_len = (uint64_t)len * 8u;
   for (unsigned i = 0; i < 8; ++i)
      buf[56 + i] = (uint8_t)(bit_len >> (56u - i * 8u));
   sha256_transform(state, buf);

   for (unsigned i = 0; i < 8; ++i) {
      out[i * 4] = (uint8_t)(state[i] >> 24);
      out[i * 4 + 1] = (uint8_t)(state[i] >> 16);
      out[i * 4 + 2] = (uint8_t)(state[i] >> 8);
      out[i * 4 + 3] = (uint8_t)(state[i]);
   }
}

static uint8_t *
read_entire_file(const char *path, size_t *size_out)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      fprintf(stderr, "agx_nir_replay: cannot open %s: %s\n", path,
              strerror(errno));
      return NULL;
   }
   if (fseek(f, 0, SEEK_END) != 0) {
      fclose(f);
      return NULL;
   }
   long sz = ftell(f);
   if (sz <= 0) {
      fclose(f);
      fprintf(stderr, "agx_nir_replay: empty or invalid file %s\n", path);
      return NULL;
   }
   rewind(f);

   uint8_t *buf = malloc((size_t)sz);
   if (!buf) {
      fclose(f);
      return NULL;
   }
   if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
      free(buf);
      fclose(f);
      fprintf(stderr, "agx_nir_replay: short read on %s\n", path);
      return NULL;
   }
   fclose(f);
   *size_out = (size_t)sz;
   return buf;
}

static bool
parse_chip_name(const char *name, enum agx_chip *out)
{
   if (!strcmp(name, "g13g")) { *out = AGX_CHIP_G13G; return true; }
   if (!strcmp(name, "g13x")) { *out = AGX_CHIP_G13X; return true; }
   if (!strcmp(name, "g14g")) { *out = AGX_CHIP_G14G; return true; }
   if (!strcmp(name, "g14x")) { *out = AGX_CHIP_G14X; return true; }
   if (!strcmp(name, "g15g")) { *out = AGX_CHIP_G15G; return true; }
   if (!strcmp(name, "g15s")) { *out = AGX_CHIP_G15S; return true; }
   if (!strcmp(name, "g15c")) { *out = AGX_CHIP_G15C; return true; }
   if (!strcmp(name, "g15d")) { *out = AGX_CHIP_G15D; return true; }
   if (!strcmp(name, "g16g")) { *out = AGX_CHIP_G16G; return true; }
   if (!strcmp(name, "g16s")) { *out = AGX_CHIP_G16S; return true; }
   if (!strcmp(name, "g16c")) { *out = AGX_CHIP_G16C; return true; }
   if (!strcmp(name, "g17p")) { *out = AGX_CHIP_G17P; return true; }
   if (!strcmp(name, "g17g")) { *out = AGX_CHIP_G17G; return true; }
   if (!strcmp(name, "g17s")) { *out = AGX_CHIP_G17S; return true; }
   if (!strcmp(name, "g17c")) { *out = AGX_CHIP_G17C; return true; }
   if (!strcmp(name, "g17d")) { *out = AGX_CHIP_G17D; return true; }
   if (!strcmp(name, "g18g")) { *out = AGX_CHIP_G18G; return true; }
   return false;
}

static bool
derive_key_path(const char *nir_path, char *out, size_t cap)
{
   const size_t len = strlen(nir_path);
   if (len >= 8 && !strcmp(nir_path + len - 8, ".nir.bin")) {
      int n = snprintf(out, cap, "%.*s.key.bin", (int)(len - 8), nir_path);
      return n > 0 && (size_t)n < cap;
   }
   int n = snprintf(out, cap, "%s.key.bin", nir_path);
   return n > 0 && (size_t)n < cap;
}

static void
format_short_name(const char *path, char *out, size_t cap)
{
   const char *base = strrchr(path, '/');
   base = base ? base + 1 : path;
   size_t len = strlen(base);
   if (len >= 8 && !strcmp(base + len - 8, ".nir.bin"))
      len -= 8;
   if (len >= 3 && !strncmp(base, "cs-", 3)) {
      base += 3;
      len -= 3;
   }
   if (len >= cap)
      len = cap - 1;
   memcpy(out, base, len);
   out[len] = '\0';
}

static void
usage(void)
{
   fprintf(stderr,
           "usage: agx_nir_replay [--key <path>] [--chip <g15s|g16g|g17p|g17g|g17s|g18g>]\n"
           "                      [--fast-compile | --no-fast-compile] <shader.nir.bin> [...]\n"
           "  Obeys AGX_MESA_DEBUG (e.g. nosched, nopreamble, shaderdb).\n");
}

int
main(int argc, char **argv)
{
   const char *explicit_key_path = NULL;
   enum agx_chip fallback_chip = AGX_CHIP_G15S;
   bool has_fallback_chip = false;
   int fast_compile_override = -1; /* -1 = keep key, 0 = force off, 1 = force on */

   const char *inputs[256];
   unsigned nr_inputs = 0;

   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--key") && i + 1 < argc) {
         explicit_key_path = argv[++i];
      } else if (!strcmp(argv[i], "--chip") && i + 1 < argc) {
         if (!parse_chip_name(argv[++i], &fallback_chip)) {
            fprintf(stderr, "agx_nir_replay: unknown chip '%s'\n", argv[i]);
            return 2;
         }
         has_fallback_chip = true;
      } else if (!strcmp(argv[i], "--fast-compile")) {
         fast_compile_override = 1;
      } else if (!strcmp(argv[i], "--no-fast-compile")) {
         fast_compile_override = 0;
      } else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
         usage();
         return 0;
      } else if (argv[i][0] == '-') {
         fprintf(stderr, "agx_nir_replay: unknown option '%s'\n", argv[i]);
         usage();
         return 2;
      } else {
         if (nr_inputs >= ARRAY_SIZE(inputs)) {
            fprintf(stderr, "agx_nir_replay: too many inputs\n");
            return 2;
         }
         inputs[nr_inputs++] = argv[i];
      }
   }

   if (nr_inputs == 0) {
      usage();
      return 2;
   }

   glsl_type_singleton_init_or_ref();
   int exit_code = 0;

   for (unsigned idx = 0; idx < nr_inputs; ++idx) {
      const char *nir_path = inputs[idx];
      size_t nir_size = 0;
      uint8_t *nir_bytes = read_entire_file(nir_path, &nir_size);
      if (!nir_bytes) {
         exit_code = 1;
         continue;
      }

      struct agx_shader_key key;
      memset(&key, 0, sizeof(key));
      bool loaded_key = false;

      char derived_key[1024];
      const char *key_path = explicit_key_path;
      if (!key_path && derive_key_path(nir_path, derived_key, sizeof(derived_key))) {
         FILE *probe = fopen(derived_key, "rb");
         if (probe) {
            fclose(probe);
            key_path = derived_key;
         }
      }

      if (key_path) {
         size_t key_size = 0;
         uint8_t *key_bytes = read_entire_file(key_path, &key_size);
         if (!key_bytes) {
            free(nir_bytes);
            exit_code = 1;
            continue;
         }
         if (key_size != sizeof(struct agx_nir_replay_key_file)) {
            fprintf(stderr,
                    "agx_nir_replay: %s size mismatch (%zu != %zu)\n",
                    key_path, key_size, sizeof(struct agx_nir_replay_key_file));
            free(key_bytes);
            free(nir_bytes);
            exit_code = 1;
            continue;
         }
         struct agx_nir_replay_key_file kf;
         memcpy(&kf, key_bytes, sizeof(kf));
         free(key_bytes);
         if (kf.magic != AGX_NIR_REPLAY_KEY_MAGIC ||
             kf.version != AGX_NIR_REPLAY_KEY_VERSION ||
             kf.key_size != sizeof(struct agx_shader_key)) {
            fprintf(stderr,
                    "agx_nir_replay: invalid key header in %s (magic=0x%08x ver=%u ksz=%u)\n",
                    key_path, kf.magic, kf.version, kf.key_size);
            free(nir_bytes);
            exit_code = 1;
            continue;
         }
         key = kf.key;
         loaded_key = true;
      } else {
         agx_device_key_set_target(&key.dev, fallback_chip);
         key.has_scratch = true;
         key.optional_spills = true;
         key.promote_constants = true;
         key.promote_textures = true;
      }

      if (has_fallback_chip && loaded_key)
         agx_device_key_set_target(&key.dev, fallback_chip);

      /* Never dereference host pointers from a captured key file. */
      key.g17p_rodata_hint = NULL;
      key.fs_varyings_hint = NULL;

      if (fast_compile_override == 1)
         key.fast_compile = true;
      else if (fast_compile_override == 0)
         key.fast_compile = false;

      struct blob_reader reader;
      blob_reader_init(&reader, nir_bytes, nir_size);
      nir_shader *nir = nir_deserialize(NULL, &agx_nir_options, &reader);
      free(nir_bytes);

      if (!nir || reader.overrun) {
         fprintf(stderr, "agx_nir_replay: failed to deserialize %s\n", nir_path);
         ralloc_free(nir);
         exit_code = 1;
         continue;
      }
      nir->options = agx_get_nir_options(key.dev.encoding, nir->info.stage);

      struct agx_shader_part out;
      memset(&out, 0, sizeof(out));
      bool ok = agx_compile_shader_nir(nir, &key, &out);

      char name[128];
      format_short_name(nir_path, name, sizeof(name));

      if (!ok) {
         fprintf(stderr, "agx_nir_replay: compile failed for %s: %s\n",
                 nir_path,
                 agx_last_compile_refusal()[0] ? agx_last_compile_refusal()
                                               : "unknown refusal");
         free(out.binary);
         ralloc_free(nir);
         exit_code = 1;
         continue;
      }

      uint8_t digest[32];
      sha256_compute((const uint8_t *)(out.binary ? out.binary : ""),
                     out.info.binary_size, digest);
      char sha_hex[65];
      for (unsigned b = 0; b < 32; ++b)
         snprintf(sha_hex + b * 2, 3, "%02x", digest[b]);

      const struct agx_shader_info *info = &out.info;
      const struct agx2_stats *st = &info->stats;
      const unsigned gprs = st->gprs ? st->gprs : info->nr_gprs;
      const unsigned threads =
         st->threads
            ? st->threads
            : (gprs ? agx_occupancy_for_register_count(gprs).max_threads : 0u);
      const unsigned spills = st->spills + st->fills;
      const unsigned scratch = MAX2(st->scratch, info->scratch_size);
      const unsigned carriers = st->carriers + info->folded_waits;

      printf("cs=%s i=%u g=%u t=%u sp=%u sc=%u loop_sp=%u inner_sp=%u "
             "loads=%u carriers=%u cf_drains=%u loop_cf=%u bin_sha256=%s\n",
             name, st->instrs, gprs, threads, spills, scratch,
             info->loop_ra_spill_ops, info->innermost_loop_ra_spill_ops,
             info->device_loads, carriers, st->cf_drains, st->loop_cf_drains,
             sha_hex);
      fflush(stdout);

      free(out.binary);
      ralloc_free(nir);
   }

   glsl_type_singleton_decref();
   return exit_code;
}
