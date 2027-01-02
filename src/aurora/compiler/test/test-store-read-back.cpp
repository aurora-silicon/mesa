/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * AGX3B compute stores write around L1 (stdev f75=1) unless the shader reads
 * the memory back with plain loads. Compile whole shaders and read f75 off the
 * stores of the binary.
 */

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_chip.h"
}

#include <gtest/gtest.h>
#include <functional>
#include <vector>

namespace {

struct Stores {
   int plain = 0, around_l1 = 0;
   bool operator==(const Stores &o) const
   {
      return plain == o.plain && around_l1 == o.around_l1;
   }
};

std::ostream &
operator<<(std::ostream &os, const Stores &s)
{
   return os << s.plain << " plain, " << s.around_l1 << " around L1";
}

constexpr Stores plain{1, 0}, around_l1{0, 1};

class StoreReadBack : public testing::Test {
 protected:
   StoreReadBack() { glsl_type_singleton_init_or_ref(); }
   ~StoreReadBack() { glsl_type_singleton_decref(); }

   enum agx_chip chip = AGX_CHIP_G17P;
   enum agx_isa_encoding encoding = AGX_ISA_ENCODING_AGX3B;
   enum u_tristate multi_die = U_TRISTATE_NO;
   bool driver_kernel = false, graphics_kernel = false, internal = false;

   nir_builder b;

   /* Two buffers, as 64-bit addresses in uniforms. Each call loads the uniform
    * anew, like the accesses of different blocks do after preamble lowering. */
   nir_def *buffer(int i) { return nir_load_preamble(&b, 1, 64, .base = 4 * i); }

   nir_def *address(int buf, nir_def *index, unsigned bytes)
   {
      return nir_iadd(&b, buffer(buf),
                      nir_u2u64(&b, nir_imul_imm(&b, index, bytes)));
   }

   nir_def *load(int buf, nir_def *index, unsigned bits, unsigned comps = 1,
                 unsigned access = 0)
   {
      return nir_load_global(&b, comps, bits, address(buf, index, comps * bits / 8),
                             .access = (enum gl_access_qualifier)access,
                             .align_mul = bits / 8);
   }

   void store(int buf, nir_def *index, nir_def *value, unsigned access = 0)
   {
      const unsigned bytes = value->bit_size / 8;
      nir_store_global(&b, value, address(buf, index, value->num_components * bytes),
                       .access = (enum gl_access_qualifier)access,
                       .align_mul = bytes);
   }

   std::vector<uint8_t> binary(const std::function<void(nir_def *id)> &body)
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "store read back");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.internal = internal;
      body(nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
      if (encoding == AGX_ISA_ENCODING_AGX3B)
         agx_preprocess_nir_native(b.shader, chip);
      else
         agx_preprocess_nir_for_encoding(b.shader, encoding);

      struct agx_shader_key key = {};
      key.dev.chip = chip;
      key.dev.encoding = encoding;
      key.dev.needs_g13x_coherency = multi_die;
      key.driver_kernel = driver_kernel;
      key.graphics_kernel = graphics_kernel;
      key.reserved_preamble = 8;
      key.no_preamble = true;

      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part) && part.binary);
      const uint8_t *code = (const uint8_t *)part.binary;
      std::vector<uint8_t> out(code, code + (code ? part.info.binary_size : 0));
      free(part.binary);
      ralloc_free(b.shader);
      return out;
   }

   Stores compile(const std::function<void(nir_def *id)> &body)
   {
      const bool agx3b = encoding == AGX_ISA_ENCODING_AGX3B;
      const std::vector<uint8_t> code = binary(body);

      Stores out;
      for (size_t off = 0; off < code.size();) {
         const signed n = (agx3b ? agx3b_instr_length : agx3c_instr_length)(
            &code[off], code.size() - off, NULL);
         if (n <= 0) {
            ADD_FAILURE() << "undecodable at " << off;
            break;
         }
         uint64_t f[AGX3_MAX_FIELDS];
         if (agx3_decode(agx3b ? &agx3b_table : &agx3c_table, &code[off], n,
                         AGX3_MN_stdev, f) >= 0)
            ++(f[75] ? out.around_l1 : out.plain);
         off += n;
      }
      return out;
   }

   /* dst[id + 1] = src[id >> 1], the shape of an LZ77 match copy for dst == src */
   Stores copy(unsigned bits, unsigned comps, int src, int dst,
               unsigned load_access = 0, unsigned store_access = 0)
   {
      return compile([&](nir_def *id) {
         nir_def *v = load(src, nir_ushr_imm(&b, id, 1), bits, comps, load_access);
         store(dst, nir_iadd_imm(&b, id, 1), v, store_access);
      });
   }

   /* buffer[id] += 1 */
   Stores update(unsigned comps, unsigned load_access = 0, unsigned store_access = 0)
   {
      return compile([&](nir_def *id) {
         nir_def *v = load(0, id, 32, comps, load_access);
         store(0, id, nir_iadd_imm(&b, v, 1), store_access);
      });
   }
};

TEST_F(StoreReadBack, SubWordMatchCopyStaysInL1)
{
   for (auto c : {AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      SCOPED_TRACE((int)c);
      chip = c;
      EXPECT_EQ(copy(8, 1, 0, 0), plain);
      EXPECT_EQ(copy(16, 1, 0, 0), plain);
   }
}

TEST_F(StoreReadBack, FoundAcrossBlocksAndInEitherOrder)
{
   EXPECT_EQ(compile([&](nir_def *id) {
                store(0, id, nir_u2u8(&b, id));
                nir_push_if(&b, nir_ilt_imm(&b, id, 77));
                store(1, id, nir_u2u32(&b, load(0, nir_iadd_imm(&b, id, 9), 8)));
                nir_pop_if(&b, NULL);
             }),
             (Stores{1, 1}));
}

TEST_F(StoreReadBack, StreamedOutputGoesAroundL1)
{
   for (unsigned bits : {8, 16, 32}) {
      SCOPED_TRACE(bits);
      EXPECT_EQ(copy(bits, 1, 1, 0), around_l1);
   }
   EXPECT_EQ(copy(32, 4, 1, 0), around_l1);
   EXPECT_EQ(compile([&](nir_def *id) { store(0, id, nir_vec4(&b, id, id, id, id)); }),
             around_l1);
}

/* One buffer, but the store streams to elements other than those read. */
TEST_F(StoreReadBack, WordStoreToAnotherElementGoesAroundL1)
{
   EXPECT_EQ(copy(32, 1, 0, 0), around_l1);
   EXPECT_EQ(copy(32, 4, 0, 0), around_l1);
}

TEST_F(StoreReadBack, WordUpdateInPlaceStaysInL1)
{
   for (unsigned comps : {1, 2, 4}) {
      SCOPED_TRACE(comps);
      EXPECT_EQ(update(comps), plain);
      EXPECT_EQ(update(comps, ACCESS_COHERENT, 0), around_l1);
      EXPECT_EQ(update(comps, 0, ACCESS_COHERENT), around_l1);
   }

   /* Half-Life 2 RTX's radiance cache stores each word under its own bounds
    * check, some of it after others. */
   EXPECT_EQ(compile([&](nir_def *id) {
                nir_def *v = load(0, id, 32, 4);
                for (unsigned c = 0; c < 4; c++) {
                   nir_push_if(&b, nir_ilt_imm(&b, id, 100 + c));
                   nir_store_global(&b, nir_iadd_imm(&b, nir_channel(&b, v, c), 1),
                                    nir_iadd_imm(&b, address(0, id, 16), 4 * c),
                                    .align_mul = 4);
                   nir_pop_if(&b, NULL);
                }
             }),
             (Stores{4, 0}));
}

TEST_F(StoreReadBack, WordLoadMustDominateTheStore)
{
   EXPECT_EQ(compile([&](nir_def *id) {
                store(0, id, nir_imul(&b, id, id));
                store(1, id, load(0, id, 32));
             }),
             (Stores{0, 2}));
   EXPECT_EQ(compile([&](nir_def *id) {
                nir_push_if(&b, nir_ilt_imm(&b, id, 77));
                store(1, id, load(0, id, 32));
                nir_push_else(&b, NULL);
                store(0, id, id);
                nir_pop_if(&b, NULL);
             }),
             (Stores{0, 2}));
}

TEST_F(StoreReadBack, ExplicitStreamingStoresGoAroundL1)
{
   /* Read the even bytes and write the odd bytes of the same buffer. The
    * base matches, but the destination bytes are never read. */
   auto interleave = [&](unsigned access) {
      return compile([&](nir_def *id) {
         nir_def *even = nir_ishl_imm(&b, id, 1);
         nir_def *v = load(0, even, 8);
         store(0, nir_iadd_imm(&b, even, 1), v, access);
      });
   };
   EXPECT_EQ(interleave(0), plain);
   EXPECT_EQ(interleave(ACCESS_NON_READABLE), around_l1);
   EXPECT_EQ(interleave(ACCESS_NON_TEMPORAL), around_l1);

   /* Even an exact in-place update can request no cache retention. */
   EXPECT_EQ(update(1), plain);
   EXPECT_EQ(update(1, 0, ACCESS_NON_TEMPORAL), around_l1);
}

TEST_F(StoreReadBack, CoherentAccessGoesAroundL1)
{
   for (unsigned access : {ACCESS_COHERENT, ACCESS_VOLATILE, ACCESS_ATOMIC}) {
      SCOPED_TRACE(access);
      EXPECT_EQ(copy(8, 1, 0, 0, 0, access), around_l1);
      EXPECT_EQ(copy(16, 1, 0, 0, 0, access), around_l1);
      /* A coherent load does not read from L1 either. */
      EXPECT_EQ(copy(8, 1, 0, 0, access, 0), around_l1);
   }
}

TEST_F(StoreReadBack, MultiDieGoesAroundL1)
{
   multi_die = U_TRISTATE_YES;
   EXPECT_EQ(copy(8, 1, 0, 0), around_l1);
   EXPECT_EQ(copy(16, 1, 0, 0), around_l1);
   EXPECT_EQ(update(4), around_l1);
}

/* Hardware other than the shader cores reads the output of these. */
TEST_F(StoreReadBack, DriverAndGraphicsKernelsGoAroundL1)
{
   for (bool *kind : {&driver_kernel, &graphics_kernel, &internal}) {
      *kind = true;
      EXPECT_EQ(copy(8, 1, 0, 0), around_l1);
      EXPECT_EQ(update(1), around_l1);
      *kind = false;
   }
   EXPECT_EQ(update(1), plain);
}

/* Only the AGX3B encoding has the rule. The chip alone does not say so: a key
 * may pair a native AGX3 chip with another encoding. */
TEST_F(StoreReadBack, OtherEncodingsDoNotLookForLoads)
{
   encoding = AGX_ISA_ENCODING_AGX3C;
   EXPECT_EQ(copy(8, 1, 0, 0), around_l1);
   EXPECT_EQ(copy(16, 1, 0, 0), around_l1);
   for (unsigned comps : {1, 4})
      EXPECT_EQ(update(comps), around_l1);

   chip = AGX_CHIP_G17S;
   for (int src : {0, 1})
      EXPECT_EQ(copy(8, 1, src, 0), plain);
}

/* The bytes in memory count, not the lanes of the SSA def: a load may unpack
 * them to wider lanes. */
TEST_F(StoreReadBack, LoadCoversOnlyItsBytesInMemory)
{
   const struct {
      enum pipe_format format;
      unsigned comps, bits, bytes;
   } loads[] = {
      {PIPE_FORMAT_R32_UINT, 1, 32, 4},
      {PIPE_FORMAT_R32_UINT, 3, 32, 12},
      {PIPE_FORMAT_R32_UINT, 4, 32, 16},
      {PIPE_FORMAT_R16_UINT, 4, 16, 8},
      {PIPE_FORMAT_R8_UINT, 4, 8, 4},
      {PIPE_FORMAT_R8_UNORM, 4, 32, 4},
      {PIPE_FORMAT_R16_UNORM, 4, 32, 8},
      {PIPE_FORMAT_R10G10B10A2_UNORM, 4, 32, 4},
      {PIPE_FORMAT_R11G11B10_FLOAT, 3, 32, 4},
   };

   for (const auto &l : loads) {
      for (unsigned offset = 0; offset <= 16; offset += 4) {
         SCOPED_TRACE(testing::Message() << l.comps << " x " << l.bits
                                         << " bits of format " << (int)l.format
                                         << ", store at +" << offset);
         EXPECT_EQ(compile([&](nir_def *id) {
                      nir_def *index = nir_ishl_imm(&b, id, 5);
                      nir_def *v = nir_load_agx(&b, l.comps, l.bits, buffer(0), index,
                                                .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                                .format = l.format);
                      nir_def *x = id;
                      for (unsigned c = 0; c < l.comps; c++)
                         x = nir_ixor(&b, nir_imul_imm(&b, x, 77),
                                      nir_u2u32(&b, nir_channel(&b, v, c)));
                      nir_store_agx(&b, x, buffer(0), index,
                                    .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                                                  offset << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                                    .format = PIPE_FORMAT_R32_UINT);
                   }),
                   offset < l.bytes ? plain : around_l1);
      }
   }
}

} // namespace
