/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Decoded ISC1 compute recipe (tests/metal/native/compute.py), shared by the
 * import (hk_isim_compute.h) and the launch tables (hk_isim_compute_ranges.h).
 * A registered recipe is immutable for the lifetime of the ICD.
 */
#pragma once

#include <stdint.h>

/* The compute container and the ISC1 forms past it that isim_decode_compute
 * honours, appended to isim_recipe_accept (ISR2.md, "Version handshake"):
 * CH the texture heap (sources 42, 43 and 46 and ImageHeapIndex constants),
 * CB those sources and the sampler heap (47) as one index space, the Metal
 * heaps of set 1 (hk_isim_heaps.h): a kernel may read them through resource
 * IDs from argument buffers, with no ImageHeapIndex constant for a texture
 * it uses, and write through 43 with no texture mask,
 * CS the stage-in region (source 40 with ISIM_CS_FLAG_STAGE_IN), CA a
 * stage-in layout's bind stride (ISIM_CS_ATTRIBUTE_STRIDE constants), CR the
 * dynamic library call record (source 61, ISIM_CS_CALL_RECORD), RT a GEN1
 * ray-tracing kernel (ISIM_CS_FLAG_RAY_TRACING, header rt_driver_bytes), CI a
 * kernel with an imageblock (ISIM_CS_FLAG_IMAGEBLOCK), CU more than 16
 * uniform ranges, the pointer table included (ISIM_CS_MAX_RANGES), CT an
 * imageblock kernel with threadgroup memory (static or arguments). The worker
 * answers only in these forms, or refuses by name (compute.check_accepted).
 * Add a form here in the commit that teaches isim_decode_compute it. */
#define ISIM_COMPUTE_ACCEPT "ISC1 CH CB CS CA CR RT CF CI CU CT"

/* Pointer-table sources the driver fills, besides Metal buffer slots 0..30. */
enum isim_compute_source {
   ISIM_CS_GRID_A = 35,   /* uint3 multiplied by GRID_B: threads per grid */
   ISIM_CS_GRID_B = 36,
   ISIM_CS_DIVIDE = 37,   /* {m, s} per threads-per-threadgroup value */
   ISIM_CS_STAGE_IN = 40, /* the stage-in region: origin[3], size[3] */
   ISIM_CS_HEAP_TEXTURES = 42, /* Metal texture heap (hk_isim_heaps.h) */
   ISIM_CS_HEAP_IMAGES = 43,   /* Metal image (PBE) heap */
   ISIM_CS_TEXTURES = 44, /* dense texture descriptors */
   ISIM_CS_IMAGES = 45,   /* dense PBE descriptors, same indices */
   ISIM_CS_HEAP_INFO = 46,     /* Metal heap info words */
   ISIM_CS_HEAP_SAMPLERS = 47, /* Metal sampler heap */
   ISIM_CS_SAMPLERS = 48, /* bound samplers, then constexpr samplers */
   /* Ray tracing (ISIM_CS_FLAG_RAY_TRACING), Apple's own driver slots: */
   ISIM_CS_RT_REQUEST = 50, /* 8 bytes at the runtime's request word */
   ISIM_CS_RT_SCALAR = 62,  /* 4 bytes: 0 in the captured runtime */
   /* Function call context of a kernel with linked functions (ISF1). The
    * constant program loads table k's index from the word of table k's
    * buffer (the slot source, value k), its base from directory[k], and main
    * reads entry i at that base + 256 + 8 * i. */
   ISIM_CS_DIRECTORY = 51,
   ISIM_CS_TABLE_0 = 46,
   ISIM_CS_TABLE_1 = 47,
   ISIM_CS_TABLE_2 = 49,
   /* A kernel that calls dynamic library functions: the call context record.
    * With the context flag (uniform source 62) zero, only the constant
    * program reads it, 4 bytes at +20 that main then ignores (compute.py). */
   ISIM_CS_CALL_RECORD = 61,
};

enum isim_compute_range_kind {
   ISIM_CS_RANGE_CONSTANTS = 0, /* driver constant block */
   ISIM_CS_RANGE_LOAD = 5,      /* source address plus offset */
   ISIM_CS_RANGE_LITERAL = 6,
};

#define ISIM_CS_LOCAL_ARGUMENT_OFFSET 43 /* ConstantType */
/* ConstantType: a texture slot's heap index, the texture's position in the
 * recipe. Slot 255 stands for Apple's index 0x400000, which nothing reads. */
#define ISIM_CS_IMAGE_HEAP_INDEX 93
#define ISIM_CS_HEAP_EXTRA 255
#define ISIM_CS_ACCESS_READ 1
#define ISIM_CS_ACCESS_WRITE 2
#define ISIM_CS_ACCESS_BOUNDS 4 /* buffers */
/* Buffers: a stage-in layout of dynamic stride (MTLBufferLayoutStrideDynamic)
 * fetches from it, at the bind stride (attributeStride) the runtime pushes
 * after the region: one word per such buffer, in buffer order. */
#define ISIM_CS_ACCESS_STRIDE 8
/* ConstantType: that stride, of the buffer whose slot is the index. */
#define ISIM_CS_ATTRIBUTE_STRIDE 131
/* Textures: written through the heap, by atomics or its PBE table. */
#define ISIM_CS_ACCESS_HEAP_WRITE 4
#define ISIM_CS_FLAG_WRITES 1
#define ISIM_CS_FLAG_MATRIX 2
#define ISIM_CS_FLAG_WRITES_IMAGES 4
#define ISIM_CS_FLAG_READS_IMAGES 8
/* Reads the stage-in region (ISIM_CS_STAGE_IN), which the runtime pushes
 * after the resource words as two uvec4: the origin and the size, each with
 * a zero w. An origin w of ISIM_CS_STAGE_IN_INDIRECT is an indirect region
 * (setStageInRegionWithIndirectBuffer:): its first two words are the GPU
 * address of the six words, which the GPU reads at launch. */
#define ISIM_CS_FLAG_STAGE_IN 16
#define ISIM_CS_STAGE_IN_INDIRECT 1
#define ISIM_CS_STAGE_IN_BYTES 24
#define ISIM_CS_STAGE_IN_WORDS 4
/* A GEN1 ray-tracing kernel: its pointer table starts with the runtime
 * words (hk_gen1_rq_apple_words()); a buffer slot whose address is a
 * 16 KiB-aligned acceleration structure holds its GEN1 id. */
#define ISIM_CS_FLAG_RAY_TRACING 32
#define ISIM_CS_RT_TABLE_BYTES 168
#define ISIM_CS_RT_COMPACT_BYTES 88
#define ISIM_CS_RT_PRIMITIVE_BYTES 72 /* primitive intersector */
#define ISIM_CS_RT_INSTANCE_BYTES 92 /* static instance intersector */
#define ISIM_CS_RT_DRIVER_BYTES 304 /* GEN1 candidate allocation */
#define ISIM_CS_RT_QUERY_BYTES 276 /* primitive intersection_query */
/* A kernel with linked functions: an ISF1 trailer follows the recipe. */
#define ISIM_CS_FLAG_LINKED 64
/* G17S (AGX3C, RIA3): GPU_LD_MD field 27 of Apple's intersector<> kernels.
 * Static instances use section 10. Queries (244) have no supported queue. */
#define ISIM_CS_RT_M5_COMPACT_BYTES 40
#define ISIM_CS_RT_M5_DRIVER_BYTES 72
/* A kernel with an imageblock (GPU_METADATA field 19): the byte after the
 * threadgroup list is its sample size (GPU_ARCH_LD_MD field 0), 1 to
 * ISIM_CS_MAX_IMAGEBLOCK_SAMPLE bytes. Its lstcol/lldcol address the block
 * by explicit coordinates, as Borealis' own imageblock kernels do, so the
 * launch describes it the same way (agx_shader_info.imageblock_stride: one
 * sample in a 32x32 layout, 32 KiB at most). Threadgroup memory beside it
 * (CT) is laid out as for any kernel: Apple's compiler addresses it with or
 * without a block alike (static memory from 0, arguments by
 * LOCAL_ARGUMENT_OFFSET), and the block has storage of its own. */
#define ISIM_CS_FLAG_IMAGEBLOCK 128
#define ISIM_CS_MAX_IMAGEBLOCK_SAMPLE 32
#define ISIM_CS_MAX_WORDS 32 /* 64-bit push words: the 256-byte window */
/* Uniform ranges, the pointer table included: every one a launch can carry
 * (HK_G17P_COMPUTE_MAX_RANGES, the patch plan's bound; CU). */
#define ISIM_CS_MAX_RANGES 28
#define ISIM_CS_MAX_SAMPLERS 32
#define ISIM_CS_MAX_POINTERS 48
#define ISIM_CS_LIVE_WORDS 8
#define ISIM_CS_MAX_TABLES 3
#define ISIM_CS_MAX_FUNCTIONS 64
#define ISIM_CS_MAX_PATCHES 64
#define ISIM_CS_TABLE_BIAS 256
#define ISIM_CS_PATCH_HIGH_INDEX 0xff
#define ISIM_CS_MAX_CONSTANTS 64

struct isim_compute_resource {
   uint8_t slot, access;
};

struct isim_compute_pointer {
   uint8_t source, flags;
   uint16_t offset; /* bytes from the table start */
};

struct isim_compute_range {
   uint8_t kind, source;
   uint16_t start, count; /* halves */
   uint32_t offset;       /* bytes; a literal's offset into literals */
};

/* A relocated 32-bit immediate in the body (main onwards): the low half of
 * function index's address, or the high half shared by every function. */
struct isim_compute_patch {
   uint32_t at; /* bytes from main */
   uint8_t high, index;
   uint8_t bits[32]; /* bit k of the value sits at instruction bit bits[k] */
};

struct isim_compute_constant {
   uint8_t type, index;
   uint16_t offset; /* bytes into the driver constant block */
};

struct isim_compute {
   uint8_t digest[32];
   /* The code runs main at entry and a constant program of pre_size bytes,
    * if any, at 0. hk links only the bytes from entry on, so the functions
    * main calls follow it (the worker moves them there). */
   uint32_t size, entry, pre_size, scratch, pre_scratch, shared;
   uint16_t gprs, staging, pre_gprs, pre_staging, uniforms, max_threads;
   uint16_t table_start, table_bytes, block_bytes, literal_bytes;
   uint16_t rt_driver_bytes; /* SCS driver bytes per thread the kernel needs */
   uint8_t imageblock; /* ISIM_CS_FLAG_IMAGEBLOCK: sample bytes */
   uint8_t flags, nbuf, ntex, nsmp, nword, nlive, nptr, nrange, nconst, ntg;
   uint8_t nbounds, nstrides, words; /* derived: bounds, stride and push words */
   struct isim_compute_resource buffers[31], textures[ISIM_CS_MAX_WORDS];
   uint8_t samplers[16];
   uint64_t constexprs[16];
   uint64_t live[ISIM_CS_LIVE_WORDS];
   struct isim_compute_pointer pointers[ISIM_CS_MAX_POINTERS];
   struct isim_compute_range ranges[ISIM_CS_MAX_RANGES];
   struct isim_compute_constant constants[ISIM_CS_MAX_CONSTANTS];
   uint8_t threadgroups[31];
   uint8_t literals[1024];
   /* Variant: each dynamic threadgroup argument's byte offset, by index. */
   uint32_t tg_offset[31];
   uint32_t shared_total;
   /* Linked functions (ISF1): table arguments' buffer slots, ascending,
    * callee offsets from main and the immediates to relocate. */
   uint8_t ntables, npatch;
   uint16_t nfunc;
   uint8_t tables[ISIM_CS_MAX_TABLES];
   uint32_t functions[ISIM_CS_MAX_FUNCTIONS];
   struct isim_compute_patch patches[ISIM_CS_MAX_PATCHES];
};

/* Table index k of a function call context slot, or -1. */
static inline int
isim_cs_table_slot(unsigned source)
{
   return source == ISIM_CS_TABLE_0 ? 0 : source == ISIM_CS_TABLE_1 ? 1 :
          source == ISIM_CS_TABLE_2 ? 2 : -1;
}

static inline const struct isim_compute_resource *
isim_cs_buffer(const struct isim_compute *c, unsigned slot)
{
   for (unsigned i = 0; i < c->nbuf; i++) {
      if (c->buffers[i].slot == slot)
         return &c->buffers[i];
   }
   return NULL;
}

/* The registered recipe of an imported compute shader, or NULL. */
const struct isim_compute *isim_compute_for(unsigned id);
