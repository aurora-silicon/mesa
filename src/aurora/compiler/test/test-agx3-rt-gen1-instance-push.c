/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the bounds test of the gen1 instance push program on the CPU, from its
 * op table, and compare it with the same test done in double precision.
 *
 * The program enters an instance when the object-space ray passes the bounds
 * of its geometry. The triangles behind them are tested watertightly, so the
 * bounds must be too: a ray that passes the bounds moved outward by the error
 * of the triangle test has to enter, or a hit on an edge is lost. A ray that
 * misses them by many times that error must not enter.
 *
 * The rest of the program reads two more results of these ops: the larger of
 * the x and y direction, and the error itself.
 *
 * The check is checked by giving the program constants that move the bounds
 * too little and too far. Both must be reported.
 */

#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "agx3_rt_gen1_instance_push.h"
#include "agx3_rt_gen1_instance_push_ops.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define OPS agx3_rt_gen1_instance_push_ops

/* Rays of each kind */
#define NUM_RAYS 40000u

/* Where the program keeps its values, in 16-bit register halves. */
static const uint8_t reg_origin[3] = {10, 14, 0};
static const uint8_t reg_dir[3] = {12, 16, 2};
static const uint8_t reg_lo[3] = {42, 28, 30};
static const uint8_t reg_hi[3] = {32, 34, 62};
#define REG_T_MIN     46
#define REG_T_MAX     4
#define REG_LONGER_XY 24
#define REG_ERROR     36
#define REG_ENTER     38

/* Dwords of the constants */
#define CONST_OUTWARD 0

struct machine {
   uint16_t half[256];
   uint32_t constants[28];
   uint32_t random;
};

struct ray {
   float origin[3], dir[3], lo[3], hi[3], t_min, t_max;
};

enum scene {
   SCENE_INSIDE, /* aimed at a point in the box */
   SCENE_EDGE,   /* aimed at a face, an edge or a corner */
   SCENE_FLAT,   /* the same, on a box without thickness */
   SCENE_AXIS,   /* the same, with some directions +0 or -0 */
   SCENE_POINT,  /* the box is one point, and the ray starts there */
   SCENE_PAST,   /* aimed near the box */
   NUM_SCENES,
};

static uint32_t
next_random(uint32_t *state)
{
   *state ^= *state << 13;
   *state ^= *state >> 17;
   *state ^= *state << 5;
   return *state;
}

static double
uniform(uint32_t *state, double lo, double hi)
{
   return lo + (hi - lo) * (next_random(state) / 4294967296.0);
}

static uint64_t
field(const struct agx3_rt_gen1_native_op *op, unsigned id)
{
   for (unsigned i = 0; i < op->nfields; ++i) {
      if (op->fields[i].field == id)
         return op->fields[i].value;
   }
   return 0;
}

/* An operand is a block of fields: immediate, register, uniform, ..., class at
 * 8, size at 9, absolute value at 13, negate at 14. */
static bool
read_bits(const struct machine *m, const struct agx3_rt_gen1_native_op *op,
          unsigned block, uint32_t *value)
{
   const unsigned size = field(op, block + 9);
   switch (field(op, block + 8)) {
   case 0:
   case 1:
      *value = field(op, block);
      return true;
   case 2: {
      const unsigned r = field(op, block + 1);
      *value = m->half[r] | (size == 2 ? (uint32_t)m->half[r + 1] << 16 : 0);
      return size == 1 || size == 2;
   }
   case 3: {
      const unsigned u = field(op, block + 2);
      if (u < 8 || (u - 8) / 2 >= ARRAY_SIZE(m->constants) || u % 2)
         return false;
      *value = m->constants[(u - 8) / 2];
      return size == 2;
   }
   default:
      return false;
   }
}

static bool
read_float(const struct machine *m, const struct agx3_rt_gen1_native_op *op,
           unsigned block, float *value)
{
   uint32_t bits;
   const unsigned class = field(op, block + 8);
   if ((class != 2 && class != 3) || field(op, block + 9) != 2 ||
       !read_bits(m, op, block, &bits))
      return false;
   *value = uif(bits);
   if (field(op, block + 13))
      *value = fabsf(*value);
   if (field(op, block + 14))
      *value = -*value;
   return true;
}

static void
write_reg(struct machine *m, unsigned r, unsigned size, uint32_t value)
{
   m->half[r] = value;
   if (size == 2)
      m->half[r + 1] = value >> 16;
}

static bool
step(struct machine *m, const struct agx3_rt_gen1_native_op *op)
{
   float a, b, c;
   switch (op->name) {
   case AGX3_MN_f32rcp: {
      if (!read_float(m, op, 17, &a))
         return false;
      /* The hardware may be off by one in the last place. */
      uint32_t bits = fui(1.0f / a);
      if (isfinite(uif(bits)) && uif(bits) != 0.0f)
         bits += (int)(next_random(&m->random) % 3) - 1;
      write_reg(m, field(op, 2), field(op, 10), bits);
      return true;
   }
   case AGX3_MN_f32add:
      if (!read_float(m, op, 17, &a) || !read_float(m, op, 34, &b))
         return false;
      write_reg(m, field(op, 2), field(op, 10), fui(a + b));
      return true;
   case AGX3_MN_f32mul:
      if (!read_float(m, op, 17, &a) || !read_float(m, op, 34, &b))
         return false;
      write_reg(m, field(op, 2), field(op, 10), fui(a * b));
      return true;
   case AGX3_MN_f32fma:
      if (!read_float(m, op, 17, &a) || !read_float(m, op, 34, &b) ||
          !read_float(m, op, 51, &c))
         return false;
      write_reg(m, field(op, 2), field(op, 10), fui(fmaf(a, b, c)));
      return true;
   case AGX3_MN_fsel: {
      uint32_t if_true, if_false;
      bool pass;
      if (field(op, 0) || !read_float(m, op, 34, &a) ||
          !read_float(m, op, 51, &b) || !read_bits(m, op, 68, &if_true) ||
          !read_bits(m, op, 85, &if_false))
         return false;
      switch (field(op, 110)) {
      case 1:
         pass = a < b;
         break;
      case 2:
         pass = a > b;
         break;
      case 3:
         pass = a < b || isnan(b);
         break;
      case 6:
         pass = a <= b;
         break;
      case 7:
         pass = a > b || isnan(b);
         break;
      default:
         return false;
      }
      write_reg(m, field(op, 3), field(op, 11), pass ? if_true : if_false);
      return true;
   }
   default:
      return false;
   }
}

/* The bounds test begins with the reciprocal of the object-space direction
 * immediately after the empty-box branch. */
static bool
find_bounds_test(unsigned *first, unsigned *end)
{
   for (unsigned i = 0; i + 1 < ARRAY_SIZE(OPS); ++i) {
      if (OPS[i].name == AGX3_MN_bn && OPS[i].target != UINT32_MAX &&
          OPS[i + 1].name == AGX3_MN_f32rcp) {
         *first = i + 1;
         *end = OPS[i].target;
         return *end > *first && *end < ARRAY_SIZE(OPS);
      }
   }
   return false;
}

static struct ray
make_ray(enum scene scene, uint32_t *random)
{
   struct ray ray;
   double target[3], dir[3], length = 0;
   const double size = pow(10, uniform(random, -2, 3));
   const double away = pow(10, uniform(random, -2, 4));
   const unsigned thin = next_random(random) % 3;

   for (unsigned i = 0; i < 3; ++i) {
      const double center = uniform(random, -1, 1) * away;
      double half = size * uniform(random, 0.1, 1);
      if (scene == SCENE_POINT || (scene == SCENE_FLAT && i == thin))
         half = 0;
      ray.lo[i] = center - half;
      ray.hi[i] = center + half;

      double at = uniform(random, 0, 1);
      if (scene != SCENE_INSIDE && scene != SCENE_PAST) {
         const unsigned side = next_random(random) % 3;
         at = side == 2 ? at : side;
      } else if (scene == SCENE_PAST) {
         at = uniform(random, -2, 3);
      }
      target[i] = ray.lo[i] + at * ((double)ray.hi[i] - ray.lo[i]);

      dir[i] = uniform(random, -1, 1);
      if ((scene == SCENE_AXIS || scene == SCENE_POINT) && i != thin &&
          next_random(random) % 2)
         dir[i] = next_random(random) % 2 ? 0.0 : -0.0;
      length += dir[i] * dir[i];
   }

   const double scale = pow(10, uniform(random, -2, 2)) / sqrt(length);
   const double distance =
      scene == SCENE_POINT ? 0 : pow(10, uniform(random, -3, 4)) / scale;
   for (unsigned i = 0; i < 3; ++i) {
      ray.dir[i] = dir[i] * scale;
      ray.origin[i] = target[i] - ray.dir[i] * distance;
   }
   ray.t_min = next_random(random) % 2 ? 0 : distance * uniform(random, 0, 1.2);
   ray.t_max = next_random(random) % 2
                  ? INFINITY
                  : ray.t_min + distance * uniform(random, 0, 2);
   return ray;
}

/* The error of the watertight triangle test: 5 * 2^-24 times the extent of the
 * box around the ray origin on the longest axis of the ray, plus the larger
 * one of the other two. */
static double
triangle_error(const struct ray *ray)
{
   double extent[3];
   unsigned k = 0;
   for (unsigned i = 0; i < 3; ++i) {
      extent[i] = MAX2(fabs((double)ray->lo[i] - ray->origin[i]),
                       fabs((double)ray->hi[i] - ray->origin[i]));
      if (fabsf(ray->dir[i]) > fabsf(ray->dir[k]))
         k = i;
   }
   return 5 * 0x1p-24 *
          (extent[k] + MAX2(extent[(k + 1) % 3], extent[(k + 2) % 3]));
}

static bool
passes(const struct ray *ray, double outward)
{
   double near = ray->t_min, far = ray->t_max;
   for (unsigned i = 0; i < 3; ++i) {
      const double lo = (double)ray->lo[i] - ray->origin[i] - outward;
      const double hi = (double)ray->hi[i] - ray->origin[i] + outward;
      if (ray->dir[i] == 0) {
         if (lo > 0 || hi < 0)
            return false;
         continue;
      }
      const double a = lo / ray->dir[i], b = hi / ray->dir[i];
      near = MAX2(near, MIN2(a, b));
      far = MIN2(far, MAX2(a, b));
   }
   return near <= far;
}

struct counts {
   unsigned lost, entered_far, wrong_dir, wrong_error, entered, passed;
};

static bool
run(uint32_t outward, struct counts *counts)
{
   const uint8_t *data;
   size_t length;
   unsigned first, end;
   struct machine m = {.random = 0x2545f491};
   uint32_t random = 0x9e3779b9;

   *counts = (struct counts){0};
   agx3_rt_gen1_instance_push_constants(&data, &length);
   if (length != sizeof(m.constants) || !find_bounds_test(&first, &end))
      return false;
   memcpy(m.constants, data, length);
   if (outward)
      m.constants[CONST_OUTWARD] = outward;

   for (unsigned n = 0; n < NUM_SCENES * NUM_RAYS; ++n) {
      const struct ray ray = make_ray(n / NUM_RAYS, &random);
      memset(m.half, 0, sizeof(m.half));
      for (unsigned i = 0; i < 3; ++i) {
         write_reg(&m, reg_origin[i], 2, fui(ray.origin[i]));
         write_reg(&m, reg_dir[i], 2, fui(ray.dir[i]));
         write_reg(&m, reg_lo[i], 2, fui(ray.lo[i]));
         write_reg(&m, reg_hi[i], 2, fui(ray.hi[i]));
      }
      write_reg(&m, REG_T_MIN, 2, fui(ray.t_min));
      write_reg(&m, REG_T_MAX, 2, fui(ray.t_max));

      for (unsigned i = first; i < end; ++i) {
         if (!step(&m, &OPS[i])) {
            fprintf(stderr, "op %u: this test does not know it\n", i);
            return false;
         }
      }

      const bool enter = m.half[REG_ENTER];
      const float longer =
         uif(m.half[REG_LONGER_XY] | (uint32_t)m.half[REG_LONGER_XY + 1] << 16);
      const float error =
         uif(m.half[REG_ERROR] | (uint32_t)m.half[REG_ERROR + 1] << 16);
      const double exact = triangle_error(&ray);

      /* A part in 10^9 is for the rounding of the reference. */
      const bool must_enter = passes(&ray, exact * (1 - 1e-9));
      counts->passed += must_enter;
      counts->entered += enter;
      counts->lost += must_enter && !enter;
      counts->entered_far += enter && !passes(&ray, exact * 8);
      counts->wrong_dir +=
         fui(longer) !=
         fui(fabsf(ray.dir[0]) < fabsf(ray.dir[1]) ? ray.dir[1] : ray.dir[0]);
      counts->wrong_error +=
         !(error >= exact * (1 - 1e-9) && error <= exact * (1 + 0x1p-20));
   }
   return true;
}

static uint32_t
crc32_update(uint32_t crc, const void *data, size_t len)
{
   const uint8_t *p = data;
   crc = ~crc;
   for (size_t i = 0; i < len; ++i) {
      crc ^= p[i];
      for (unsigned b = 0; b < 8; ++b)
         crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
   }
   return ~crc;
}

static uint32_t
read_reg32(const struct machine *m, unsigned r)
{
   return m->half[r] | ((uint32_t)m->half[r + 1] << 16);
}

/* Verify that cull_mask rejection runs after only the first instance lddev
 * (off=4) and before the remaining 5 lddevs and all 18 transform FMAs/MULs,
 * and produces bit-exact results for uniform and divergent 32-lane groups. */
static bool
check_early_cull_mask(void)
{
   unsigned early_cndst = UINT32_MAX, early_skip_rej = UINT32_MAX;
   unsigned early_cndef = UINT32_MAX, early_skip_body = UINT32_MAX;
   unsigned bounds_first = 0, bounds_end = 0;
   unsigned late_cndst = UINT32_MAX, late_cndef = UINT32_MAX;
   unsigned lddevs_before = 0, lddevs_after = 0, fmas_before = 0, fmas_after = 0;

   if (!find_bounds_test(&bounds_first, &bounds_end))
      return false;

   for (unsigned i = 0; i < bounds_first; ++i) {
      if (OPS[i].name == AGX3_MN_cndst && early_cndst == UINT32_MAX) {
         early_cndst = i;
         early_skip_rej = i + 1;
      } else if (OPS[i].name == AGX3_MN_cndef && early_cndef == UINT32_MAX) {
         early_cndef = i;
         early_skip_body = i + 1;
      }
   }
   if (early_cndst == UINT32_MAX || early_cndef == UINT32_MAX ||
       early_skip_rej >= bounds_first || early_skip_body >= bounds_first ||
       OPS[early_skip_rej].name != AGX3_MN_bn ||
       OPS[early_skip_rej].target != early_cndef ||
       OPS[early_skip_body].name != AGX3_MN_bn ||
       OPS[early_skip_body].target >= ARRAY_SIZE(OPS) ||
       OPS[OPS[early_skip_body].target].name != AGX3_MN_cndend) {
      fprintf(stderr, "early cull_mask control-flow structure not found\n");
      return false;
   }

   for (unsigned i = 0; i < bounds_first; ++i) {
      if (OPS[i].name == AGX3_MN_lddev) {
         if (i < early_cndst)
            ++lddevs_before;
         else
            ++lddevs_after;
      } else if (OPS[i].name == AGX3_MN_f32fma || OPS[i].name == AGX3_MN_f32mul) {
         if (i < early_cndst)
            ++fmas_before;
         else
            ++fmas_after;
      }
   }
   if (lddevs_before != 1 || lddevs_after != 5 || fmas_before != 0 ||
       fmas_after != 18) {
      fprintf(stderr,
              "unexpected op placement around early cull_mask: lddev %u/%u, "
              "fma+mul %u/%u\n",
              lddevs_before, lddevs_after, fmas_before, fmas_after);
      return false;
   }

   for (unsigned i = bounds_end; i < ARRAY_SIZE(OPS); ++i) {
      if (OPS[i].name == AGX3_MN_cndst && late_cndst == UINT32_MAX)
         late_cndst = i;
      else if (OPS[i].name == AGX3_MN_cndef && late_cndef == UINT32_MAX) {
         late_cndef = i;
         break;
      }
   }
   if (late_cndst == UINT32_MAX || late_cndef == UINT32_MAX ||
       late_cndef + 1 >= ARRAY_SIZE(OPS) ||
       OPS[late_cndef + 1].name != AGX3_MN_bn) {
      fprintf(stderr, "late rejection control-flow structure not found\n");
      return false;
   }
   const unsigned enter_entry = late_cndef + 2;

   /* Simulate 32-lane SIMD groups from the first lddev through enter_entry. */
   const uint8_t *data;
   size_t length;
   agx3_rt_gen1_instance_push_constants(&data, &length);
   if (length != sizeof(((struct machine *)0)->constants))
      return false;

   /* Include CP2077 masks (0x54, 0x81, 0x57, 0x07), edge masks (0x00, 0xFF),
    * single-bit masks, and garbage upper 24 bits in both instance word & ray mask. */
   static const uint32_t inst_masks[] = {
      0x00u, 0x01u, 0x02u, 0x04u, 0x08u, 0x10u, 0x20u, 0x40u, 0x80u,
      0x54u, 0x81u, 0x57u, 0x07u, 0x2au, 0xabu, 0xffu,
      0xdeadbe00u, 0xdeadbe54u, 0x12345681u, 0xffffff00u,
   };
   static const uint32_t ray_masks[] = {
      0x00u, 0x01u, 0x04u, 0x54u, 0x81u, 0x57u, 0x07u, 0xabu, 0xffu,
      0xfeedfa00u, 0xfeedfa54u, 0xabcdef81u,
   };

   uint32_t rng = 0x13579bdfu;
   uint32_t sim_crc = 0, ref_crc = 0;

   /* Test 3 group patterns: all-culled, all-passing, and mixed divergent. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      for (unsigned group = 0; group < 128; ++group) {
         struct machine lane[32];
         uint32_t nest[32] = {0};
         bool flag[32] = {false};
         uint32_t inst_hdr[32][21];
         uint32_t world_ray[32][8];
         uint32_t q_flags[32];
         float q_tmin[32];
         uint32_t q_cull[32];
         bool lane_rejected_store[32] = {false};
         uint32_t lane_rejected_val[32] = {0};
         bool lane_entered[32] = {false};
         bool ref_enter[32] = {false};
         float ref_orig[32][3], ref_dir[32][3];

         for (unsigned l = 0; l < 32; ++l) {
            memset(&lane[l], 0, sizeof(lane[l]));
            memcpy(lane[l].constants, data, length);
            lane[l].random = 0x2545f491u ^ (group * 37u + l);

            uint32_t im, rm;
            if (mode == 0) {
               im = inst_masks[(group + l) % ARRAY_SIZE(inst_masks)];
               /* Force disjoint low 8 bits (keep upper bits noisy). */
               rm = ((~im) & 0xffu) | ((next_random(&rng) & 0xffffff00u));
               if ((im & 0xffu) == 0xffu)
                  rm &= ~0xffu;
            } else if (mode == 1) {
               im = 0x54u | (next_random(&rng) & 0xffffff00u);
               rm = 0x54u | (next_random(&rng) & 0xffffff00u);
            } else {
               im = inst_masks[next_random(&rng) % ARRAY_SIZE(inst_masks)];
               rm = ray_masks[next_random(&rng) % ARRAY_SIZE(ray_masks)];
            }
            q_cull[l] = rm;
            q_flags[l] = 0;

            /* Build 3x4 world->object transform + AABB in inst_hdr (offset 4..84 -> dwords 0..20). */
            float mat[12];
            for (unsigned k = 0; k < 12; ++k)
               mat[k] = (float)uniform(&rng, -2.0, 2.0);
            /* Make diagonal dominant so rays transform cleanly. */
            mat[0] = 1.0f + 0.1f * (float)(l & 3);
            mat[4] = 1.0f;
            mat[8] = 1.0f;

            /* Instance header dwords starting at byte offset 4:
             * [0]=r18, [1]=r20, [2]=r22(mask), [3]=r24(M00)
             * [4]=r82(M10), [5]=r84(M20), [6]=r86(M01), [7]=r88(M11)
             * [8]=r64(M21), [9]=r66(M02), [10]=r68(M12), [11]=r70(M22)
             * [12]=r36(Tx), [13]=r38(Ty), [14]=r40(Tz), [15]=r42(lo.x)
             * [16]=r28(lo.y), [17]=r30(lo.z), [18]=r32(hi.x), [19]=r34(hi.y)
             * [20]=r62(hi.z)
             */
            inst_hdr[l][0] = 0x1000u + l;
            inst_hdr[l][1] = 0x2000u + l;
            inst_hdr[l][2] = im;
            inst_hdr[l][3] = fui(mat[0]);   /* M00 -> r24 */
            inst_hdr[l][4] = fui(mat[1]);   /* M10 -> r82 */
            inst_hdr[l][5] = fui(mat[2]);   /* M20 -> r84 */
            inst_hdr[l][6] = fui(mat[3]);   /* M01 -> r86 */
            inst_hdr[l][7] = fui(mat[4]);   /* M11 -> r88 */
            inst_hdr[l][8] = fui(mat[5]);   /* M21 -> r64 */
            inst_hdr[l][9] = fui(mat[6]);   /* M02 -> r66 */
            inst_hdr[l][10] = fui(mat[7]);  /* M12 -> r68 */
            inst_hdr[l][11] = fui(mat[8]);  /* M22 -> r70 */
            inst_hdr[l][12] = fui(mat[9]);  /* Tx  -> r36 */
            inst_hdr[l][13] = fui(mat[10]); /* Ty  -> r38 */
            inst_hdr[l][14] = fui(mat[11]); /* Tz  -> r40 */

            const bool empty_box = (mode == 2 && (l % 7 == 0));
            const float lo[3] = {
               empty_box ? 5.0f : -1.0f,
               -1.0f,
               -1.0f,
            };
            const float hi[3] = {
               empty_box ? -5.0f : 1.0f,
               1.0f,
               1.0f,
            };
            inst_hdr[l][15] = fui(lo[0]);
            inst_hdr[l][16] = fui(lo[1]);
            inst_hdr[l][17] = fui(lo[2]);
            inst_hdr[l][18] = fui(hi[0]);
            inst_hdr[l][19] = fui(hi[1]);
            inst_hdr[l][20] = fui(hi[2]);

            const bool aim_hit = (l % 3 != 0);
            float wo[3] = {
               aim_hit ? -mat[9] : 50.0f,
               aim_hit ? -mat[10] : 50.0f,
               aim_hit ? -mat[11] - 5.0f : 50.0f,
            };
            float wd[3] = {0.0f, 0.0f, 1.0f};
            q_tmin[l] = 0.0f;
            float tmax = 100.0f;

            /* World ray SCS: off=0 -> r74(ox), r76(dx), r78(oy), r80(dy);
             * off=16 -> r0(oz), r2(dz), r4(tmax), r6(extra). */
            world_ray[l][0] = fui(wo[0]);
            world_ray[l][1] = fui(wd[0]);
            world_ray[l][2] = fui(wo[1]);
            world_ray[l][3] = fui(wd[1]);
            world_ray[l][4] = fui(wo[2]);
            world_ray[l][5] = fui(wd[2]);
            world_ray[l][6] = fui(tmax);
            world_ray[l][7] = 0;

            /* Pre-populate h8 (ray index), r26, r58, r52, r54, r60 (ray_cull_mask). */
            lane[l].half[8] = l;
            write_reg(&lane[l], 26, 2, 0x10u);
            write_reg(&lane[l], 58, 2, 0x20u);
            write_reg(&lane[l], 52, 2, l);
            write_reg(&lane[l], 54, 2, 0x40u);
            write_reg(&lane[l], 60, 2, q_cull[l]);

            /* Exact reference object-space transform matching ops [24..41]. */
            ref_orig[l][0] = fmaf(wo[2], mat[6], fmaf(wo[1], mat[3], fmaf(wo[0], mat[0], mat[9])));
            ref_orig[l][1] = fmaf(wo[2], mat[7], fmaf(wo[1], mat[4], fmaf(wo[0], mat[1], mat[10])));
            ref_orig[l][2] = fmaf(wo[2], mat[8], fmaf(wo[1], mat[5], fmaf(wo[0], mat[2], mat[11])));
            ref_dir[l][0] = fmaf(wd[2], mat[6], fmaf(wd[1], mat[3], wd[0] * mat[0]));
            ref_dir[l][1] = fmaf(wd[2], mat[7], fmaf(wd[1], mat[4], wd[0] * mat[1]));
            ref_dir[l][2] = fmaf(wd[2], mat[8], fmaf(wd[1], mat[5], wd[0] * mat[2]));

            const bool mask_ok = ((im & 0xffu) & rm) != 0;
            const bool box_empty = lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2];
            struct ray r = {
               .origin = {ref_orig[l][0], ref_orig[l][1], ref_orig[l][2]},
               .dir = {ref_dir[l][0], ref_dir[l][1], ref_dir[l][2]},
               .lo = {lo[0], lo[1], lo[2]},
               .hi = {hi[0], hi[1], hi[2]},
               .t_min = q_tmin[l],
               .t_max = tmax,
            };
            ref_enter[l] = mask_ok && !box_empty && passes(&r, 4.0 * triangle_error(&r));
         }

         unsigned exec_lddev = 0, exec_fma = 0, exec_early_stscs = 0;

         /* Execute from first lddev ([14]) through enter_entry (or outer cndend). */
         unsigned pc = 0;
         while (pc < ARRAY_SIZE(OPS) && OPS[pc].name != AGX3_MN_lddev)
            ++pc;
         while (pc < ARRAY_SIZE(OPS)) {
            if (pc == enter_entry) {
               for (unsigned l = 0; l < 32; ++l)
                  if (nest[l] == 0)
                     lane_entered[l] = true;
               break;
            }
            const struct agx3_rt_gen1_native_op *op = &OPS[pc];
            if (op->name == AGX3_MN_end || op->name == AGX3_MN_barrier)
               break;

            /* Control flow ops operate across all 32 lanes. */
            if (op->name == AGX3_MN_cndst) {
               const bool inv = field(op, 0) != 0;
               const uint32_t d = field(op, 12);
               for (unsigned l = 0; l < 32; ++l) {
                  if (nest[l] == 0) {
                     if (!(flag[l] ^ inv))
                        nest[l] = d;
                  } else {
                     nest[l] += d;
                  }
               }
               ++pc;
               continue;
            }
            if (op->name == AGX3_MN_cndef) {
               for (unsigned l = 0; l < 32; ++l) {
                  if (nest[l] == 0)
                     nest[l] = 1;
                  else if (nest[l] == 1)
                     nest[l] = 0;
               }
               ++pc;
               continue;
            }
            if (op->name == AGX3_MN_cndend) {
               const uint32_t d = field(op, 10);
               for (unsigned l = 0; l < 32; ++l)
                  nest[l] = nest[l] > d ? nest[l] - d : 0;
               ++pc;
               continue;
            }
            if (op->name == AGX3_MN_bn) {
               bool any = false;
               for (unsigned l = 0; l < 32; ++l)
                  any |= (nest[l] == 0);
               pc = any ? pc + 1 : op->target;
               continue;
            }

            if (op->name == AGX3_MN_lddev)
               ++exec_lddev;
            else if ((op->name == AGX3_MN_f32fma || op->name == AGX3_MN_f32mul) &&
                     pc < bounds_first)
               ++exec_fma;
            else if (op->name == AGX3_MN_stscs && pc < early_cndef)
               ++exec_early_stscs;

            for (unsigned l = 0; l < 32; ++l) {
               if (nest[l] != 0)
                  continue;
               struct machine *m = &lane[l];
               switch (op->name) {
               case AGX3_MN_lddev: {
                  const unsigned dst = field(op, 2);
                  const unsigned off = field(op, 76);
                  const unsigned mask = field(op, 73);
                  const unsigned base = (off - 4) / 4;
                  for (unsigned c = 0; c < 4; ++c) {
                     if (mask & (1u << c))
                        write_reg(m, dst + 2 * c, 2, inst_hdr[l][base + c]);
                  }
                  break;
               }
               case AGX3_MN_ldscs: {
                  const unsigned dst = field(op, 2);
                  const unsigned off = field(op, 71);
                  const unsigned mask = field(op, 68);
                  if (mask == 15 && off == 0) {
                     for (unsigned c = 0; c < 4; ++c)
                        write_reg(m, dst + 2 * c, 2, world_ray[l][c]);
                  } else if (mask == 15 && off == 16) {
                     for (unsigned c = 0; c < 4; ++c)
                        write_reg(m, dst + 2 * c, 2, world_ray[l][4 + c]);
                  } else if (mask == 3 && off == 0) {
                     write_reg(m, dst, 2, q_flags[l]);
                     write_reg(m, dst + 2, 2, fui(q_tmin[l]));
                  } else {
                     fprintf(stderr, "unexpected ldscs at op %u\n", pc);
                     return false;
                  }
                  break;
               }
               case AGX3_MN_stscs:
                  lane_rejected_store[l] = true;
                  lane_rejected_val[l] = read_reg32(m, field(op, 2));
                  break;
               case AGX3_MN_bit_and: {
                  uint32_t a, b;
                  if (!read_bits(m, op, 15, &a) || !read_bits(m, op, 29, &b)) {
                     fprintf(stderr, "bit_and decode failed at op %u\n", pc);
                     return false;
                  }
                  write_reg(m, field(op, 2), field(op, 10), a & b);
                  break;
               }
               case AGX3_MN_iadd: {
                  uint32_t a;
                  if (!read_bits(m, op, 15, &a))
                     return false;
                  /* u15.h is a constant offset; simulate with 0x100u. */
                  write_reg(m, field(op, 2), field(op, 10), a + 0x100u);
                  break;
               }
               case AGX3_MN_imadd:
                  /* r56 = h8 * 32; only used as SCS index which we model directly. */
                  write_reg(m, field(op, 2), field(op, 10), (uint32_t)m->half[8] * 32u);
                  break;
               case AGX3_MN_clr:
                  write_reg(m, field(op, 2), field(op, 10), 0);
                  break;
               case AGX3_MN_icmp: {
                  uint32_t a, b;
                  if (!read_bits(m, op, 1, &a) || !read_bits(m, op, 16, &b)) {
                     fprintf(stderr, "icmp decode failed at op %u\n", pc);
                     return false;
                  }
                  bool eq = (a == b);
                  if (field(op, 30))
                     eq = !eq;
                  flag[l] = eq;
                  break;
               }
               case AGX3_MN_fsel:
                  if (field(op, 0) == 2 && field(op, 31) == 1) {
                     float a, b;
                     uint32_t if_true, if_false;
                     if (!read_float(m, op, 34, &a) || !read_float(m, op, 51, &b) ||
                         !read_bits(m, op, 68, &if_true) ||
                         !read_bits(m, op, 85, &if_false))
                        return false;
                     flag[l] = ((a > b) ? if_true : if_false) != 0;
                  } else if (!step(m, op)) {
                     fprintf(stderr, "fsel step failed at op %u\n", pc);
                     return false;
                  }
                  break;
               default:
                  if (!step(m, op)) {
                     fprintf(stderr, "unhandled op %u (%u) in early cull_mask sim\n",
                             pc, op->name);
                     return false;
                  }
                  break;
               }
            }
            ++pc;
         }

         /* Check fast-path skip guarantees. */
         if (mode == 0 && (exec_lddev != 1 || exec_fma != 0 || exec_early_stscs != 1)) {
            fprintf(stderr,
                    "all-culled group did not skip: lddev=%u fma=%u early_stscs=%u\n",
                    exec_lddev, exec_fma, exec_early_stscs);
            return false;
         }
         if (mode == 1 && (exec_lddev != 6 || exec_fma != 18 || exec_early_stscs != 0)) {
            fprintf(stderr,
                    "all-passing group did not skip reject store: lddev=%u fma=%u early_stscs=%u\n",
                    exec_lddev, exec_fma, exec_early_stscs);
            return false;
         }

         for (unsigned l = 0; l < 32; ++l) {
            if (lane_entered[l] != ref_enter[l] ||
                lane_rejected_store[l] == lane_entered[l]) {
               fprintf(stderr,
                       "lane decision mismatch (mode=%u group=%u lane=%u): "
                       "entered=%d ref=%d rej_store=%d\n",
                       mode, group, l, lane_entered[l], ref_enter[l],
                       lane_rejected_store[l]);
               return false;
            }
            if (lane_rejected_store[l] && lane_rejected_val[l] != l + 0x100u) {
               fprintf(stderr, "wrong rejection SCS payload: 0x%x != 0x%x\n",
                       lane_rejected_val[l], l + 0x100u);
               return false;
            }
            if (lane_entered[l]) {
               /* Verify bit-exact object-space ray transform order for passing lanes. */
               for (unsigned a = 0; a < 3; ++a) {
                  uint32_t got_o = read_reg32(&lane[l], reg_origin[a]);
                  uint32_t got_d = read_reg32(&lane[l], reg_dir[a]);
                  if (got_o != fui(ref_orig[l][a]) || got_d != fui(ref_dir[l][a])) {
                     fprintf(stderr,
                             "transform mismatch (mode=%u group=%u lane=%u axis=%u)\n",
                             mode, group, l, a);
                     return false;
                  }
               }
            }
            uint32_t sim_word = (lane_entered[l] ? 1u : 0u) |
                                (lane_rejected_store[l] ? 2u : 0u) |
                                ((lane_rejected_val[l] & 0xffffu) << 16);
            uint32_t ref_word = (ref_enter[l] ? 1u : 0u) |
                                (!ref_enter[l] ? 2u : 0u) |
                                ((!ref_enter[l] ? ((l + 0x100u) & 0xffffu) : 0u) << 16);
            sim_crc = crc32_update(sim_crc, &sim_word, sizeof(sim_word));
            ref_crc = crc32_update(ref_crc, &ref_word, sizeof(ref_word));
         }
      }
   }

   if (sim_crc != ref_crc) {
      fprintf(stderr, "early cull_mask CRC32 mismatch: sim=0x%08x ref=0x%08x\n",
              sim_crc, ref_crc);
      return false;
   }
   printf("early cull_mask: 384 groups (12288 lanes, uniform+divergent) CRC32=0x%08x PASS\n",
          sim_crc);
   return true;
}

int
main(void)
{
   struct counts c;
   bool ok = true;

   if (!check_early_cull_mask())
      ok = false;

   if (!run(0, &c)) {
      fprintf(stderr, "the bounds test did not run\n");
      return 1;
   }
   printf("%u rays: %u pass the exact test, %u enter\n", NUM_SCENES * NUM_RAYS,
          c.passed, c.entered);
   if (c.lost || c.entered_far || c.wrong_dir || c.wrong_error) {
      fprintf(stderr,
              "%u rays do not enter though they pass, %u enter though they "
              "miss by far, %u wrong directions, %u wrong errors\n",
              c.lost, c.entered_far, c.wrong_dir, c.wrong_error);
      ok = false;
   }

   if (!run(fui(0.5f), &c) || !c.lost) {
      fprintf(stderr, "bounds moved too little were not reported\n");
      ok = false;
   }
   if (!run(fui(32.0f), &c) || !c.entered_far) {
      fprintf(stderr, "bounds moved too far were not reported\n");
      ok = false;
   }

   printf("agx3_rt_gen1_instance_push: %s\n", ok ? "PASS" : "FAIL");
   return ok ? 0 : 1;
}
