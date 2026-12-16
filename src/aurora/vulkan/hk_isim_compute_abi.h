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

/* Pointer-table sources the driver fills, besides Metal buffer slots 0..30. */
enum isim_compute_source {
   ISIM_CS_GRID_A = 35,   /* uint3 multiplied by GRID_B: threads per grid */
   ISIM_CS_GRID_B = 36,
   ISIM_CS_DIVIDE = 37,   /* {m, s} per threads-per-threadgroup value */
   ISIM_CS_HEAP_TEXTURES = 42, /* texture descriptors at each heap index */
   ISIM_CS_HEAP_IMAGES = 43,   /* PBE descriptors at each heap index */
   ISIM_CS_HEAP_INFO = 46,     /* one 64-bit word at each heap index */
   ISIM_CS_TEXTURES = 44, /* dense texture descriptors */
   ISIM_CS_IMAGES = 45,   /* dense PBE descriptors, same indices */
   ISIM_CS_SAMPLERS = 48, /* bound samplers, then constexpr samplers */
   /* Ray tracing (ISIM_CS_FLAG_RAY_TRACING), Apple's own driver slots: */
   ISIM_CS_RT_REQUEST = 50, /* 8 bytes at the runtime's request word */
   ISIM_CS_RT_SCALAR = 62,  /* 4 bytes: 0 in the captured runtime */
   /* Function call context of a kernel with linked functions (ISF1). The
    * constant program loads table k's base from directory[slot k] and main
    * reads entry i at that base + 256 + 8 * i. */
   ISIM_CS_DIRECTORY = 43,
   ISIM_CS_TABLE_0 = 46,
   ISIM_CS_TABLE_1 = 47,
   ISIM_CS_TABLE_2 = 49,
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
/* Textures: written through the heap, by atomics or its PBE table. */
#define ISIM_CS_ACCESS_HEAP_WRITE 4
#define ISIM_CS_FLAG_WRITES 1
#define ISIM_CS_FLAG_MATRIX 2
#define ISIM_CS_FLAG_WRITES_IMAGES 4
#define ISIM_CS_FLAG_READS_IMAGES 8
/* A GEN1 ray-tracing kernel: its pointer table starts with the runtime
 * words (hk_gen1_rq_apple_words()); a buffer slot whose address is a
 * 16 KiB-aligned acceleration structure holds its GEN1 id. */
#define ISIM_CS_FLAG_RAY_TRACING 16
#define ISIM_CS_RT_TABLE_BYTES 168
#define ISIM_CS_RT_DRIVER_BYTES 88 /* the compact SCS layout's */
#define ISIM_CS_MAX_WORDS 32 /* 64-bit push words: the 256-byte window */
#define ISIM_CS_MAX_RANGES 16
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
   uint8_t flags, nbuf, ntex, nsmp, nword, nlive, nptr, nrange, nconst, ntg;
   uint8_t nbounds, words; /* derived: bounds words, push words */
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
