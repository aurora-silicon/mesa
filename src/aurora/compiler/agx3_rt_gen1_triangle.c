#include "agx3_rt_gen1_triangle.h"
#include "agx3_binder.h"
#include "agx3_alu_core.h"
#include "agx3_isel_core.h"
#include "agx3_cf_core.h"
#include "agx3_pack.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define CAPACITY 16384u
#include "agx3_rt_gen1_triangle_ops.h"
#define TRI_COUNT (sizeof(agx3_rt_gen1_triangle_ops)/sizeof(agx3_rt_gen1_triangle_ops[0]))
struct stream {uint8_t bytes[CAPACITY];size_t size;bool ok;};
static void append(struct stream *s,const uint8_t *bytes,unsigned n,const char *name,int original){(void)name;(void)original;if(!n||n>16||s->size+n>CAPACITY){s->ok=false;return;}memcpy(s->bytes+s->size,bytes,n);s->size+=n;}
/* Fail the stream (s->ok = false) and return from the emitting function */
#define RT_ENSURE(x) do { if (!(x)) { s->ok = false; return; } } while (0)
static void fsel(struct stream *s,unsigned dest,unsigned a,unsigned b,unsigned cond,unsigned t,bool ti,unsigned f,bool fi,bool absolute,const char *name){
 struct agx3_fsel_desc d={.dest=dest,.dest_16=true,.dest_cache=true,.cmp0=a,.cmp1=b,.cmp0_abs=absolute,.sel0_kind=ti?AGX3_FSEL_SEL_IMMEDIATE:AGX3_FSEL_SEL_REGISTER,.sel1_kind=fi?AGX3_FSEL_SEL_IMMEDIATE:AGX3_FSEL_SEL_REGISTER,.sel0=t,.sel1=f,.sel_16=true,.condition=cond};
 uint8_t bytes[AGX3_ALU_MAX_LENGTH],n;RT_ENSURE(agx3_alu_fcmp_select(AGX_ISA_ENCODING_AGX3B,&d,bytes,&n));append(s,bytes,n,name,-1);
}
static void isel(struct stream *s,unsigned dest,unsigned a,unsigned b,bool narrow,unsigned t,bool ti,unsigned f,bool fi,const char *name){
 struct agx3_isel_desc d={.dest=dest,.dest_16=true,.cmp0=a,.cmp1=b,.cond=AGX3_ISEL_ICOND_EQ,.cmp1_immediate=true,.cmp_16=narrow,.explicit_hints=true,.dest_cache=true,.true_kind=ti?AGX3_ISEL_IMMEDIATE:AGX3_ISEL_REGISTER,.false_kind=fi?AGX3_ISEL_IMMEDIATE:AGX3_ISEL_REGISTER,.sel_true=t,.sel_false=f};
 uint8_t bytes[AGX3_ISEL_MAX_LENGTH],n;RT_ENSURE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3B,&d,bytes,&n));append(s,bytes,n,name,-1);
}
static void imm16(struct stream *s,unsigned dest,unsigned value,const char *name){
 const struct agx3_field_kv fields[]={{2,dest},{9,2},{10,1},{14,value}};
 uint8_t bytes[16],n;RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B,AGX3_MN_ldimm,1,fields,4,NULL,0,bytes,&n));append(s,bytes,n,name,-1);
}
static void imm32(struct stream *s,unsigned dest,uint32_t value,const char *name){struct agx3_encoded_ldimm i;RT_ENSURE(agx3_pack_ldimm_u32(AGX_ISA_ENCODING_AGX3B,dest,value,&i));append(s,i.bytes,i.length,name,-1);}
static void bitreg(struct stream *s,enum agx3_alu_op op,unsigned dest,unsigned a,unsigned b,const char *name){const uint16_t src[]={a,b};const enum agx3_alu_hint hints[]={AGX3_ALU_HINT_NONE,AGX3_ALU_HINT_NONE};uint8_t bytes[16],n;RT_ENSURE(agx3_alu_bit_reg16(AGX_ISA_ENCODING_AGX3B,op,dest,src,hints,0,bytes,&n));append(s,bytes,n,name,-1);}
static void bitimm(struct stream *s,unsigned dest,unsigned a,unsigned mask,const char *name){uint8_t bytes[16],n;RT_ENSURE(mask<=255);RT_ENSURE(agx3_alu_bit_imm(AGX_ISA_ENCODING_AGX3B,AGX3_ALU_BAND,true,dest,a,mask,AGX3_ALU_HINT_NONE,0,bytes,&n));append(s,bytes,n,name,-1);}
static void setflag(struct stream *s,unsigned flag,const char *name){imm16(s,98,flag,name);isel(s,98,97,0,true,0,true,98,false,name);bitreg(s,AGX3_ALU_BOR,96,96,98,name);}
static void edge(struct stream *s,unsigned ax,unsigned ay,unsigned bx,unsigned by,unsigned flag){
 fsel(s,97,by,ay,1,1,true,0,true,false,"edge-dy-negative");
 fsel(s,97,bx,ax,0,97,false,0,true,false,"edge-vertical");
 fsel(s,97,bx,ax,1,1,true,97,false,false,"edge-dx-negative");setflag(s,flag,"edge-eligible");
}
static void vertex(struct stream *s,unsigned ax,unsigned bx,unsigned cx,unsigned flag){fsel(s,97,bx,ax,6,1,true,0,true,false,"vertex-left-inclusive");fsel(s,97,cx,ax,2,97,false,0,true,false,"vertex-right-exclusive");setflag(s,flag,"vertex-eligible");}
static void zero_factor(struct stream *s,unsigned a,unsigned b,unsigned flag){
 uint8_t bytes[16],n;
 RT_ENSURE(agx3_alu_shift_imm32(AGX_ISA_ENCODING_AGX3B,true,98,a,1,AGX3_ALU_HINT_NONE,true,0,bytes,&n));append(s,bytes,n,"factor-a-bitwise-abs-zero",-1);
 isel(s,97,98,0,false,1,true,0,true,"factor-a-zero");
 RT_ENSURE(agx3_alu_shift_imm32(AGX_ISA_ENCODING_AGX3B,true,98,b,1,AGX3_ALU_HINT_NONE,true,0,bytes,&n));append(s,bytes,n,"factor-b-bitwise-abs-zero",-1);
 isel(s,97,98,0,false,1,true,97,false,"factor-b-zero");setflag(s,flag,"zero-factor-proof");
}
static void subnormal_coordinate(struct stream *s,unsigned coordinate){
 uint8_t bytes[16],n;RT_ENSURE(agx3_alu_shift_imm32(AGX_ISA_ENCODING_AGX3B,true,98,coordinate,1,AGX3_ALU_HINT_NONE,true,0,bytes,&n));append(s,bytes,n,"coordinate-absolute-bits",-1);
 isel(s,97,98,0,false,0,true,1,true,"coordinate-bitwise-nonzero");
 RT_ENSURE(agx3_alu_shift_imm32(AGX_ISA_ENCODING_AGX3B,false,98,98,24,AGX3_ALU_HINT_NONE,true,0,bytes,&n));append(s,bytes,n,"coordinate-exponent",-1);
 isel(s,97,98,0,false,97,false,0,true,"coordinate-is-subnormal");setflag(s,32768,"preserve-native-subnormal-coordinate");
}
/* Edge and vertex ownership of the record's triangle A = (v0, v1, v2), or
 * of triangle B = (v2, v1, v3), whose projected vertex v3 occupies v0's
 * registers when B is tested. B's edges run the other way round: an edge
 * shared with a neighbour has opposite directions in the two triangles, so
 * exactly one of them owns it. Projected coordinates: v0/v3 (0, 18),
 * v1 (14, 2), v2 (4, 22). */
static void prepare_policy(struct stream *s,bool second){
 imm16(s,96,0,"ownership-state-init");
 subnormal_coordinate(s,0);subnormal_coordinate(s,18);subnormal_coordinate(s,14);subnormal_coordinate(s,2);subnormal_coordinate(s,4);subnormal_coordinate(s,22);
 if(!second){edge(s,14,2,4,22,8);edge(s,4,22,0,18,16);edge(s,0,18,14,2,32);
  vertex(s,0,14,4,64);vertex(s,14,4,0,128);vertex(s,4,0,14,256);}
 else{edge(s,4,22,14,2,8);edge(s,0,18,4,22,16);edge(s,14,2,0,18,32);
  vertex(s,0,4,14,64);vertex(s,14,0,4,128);vertex(s,4,14,0,256);}
 zero_factor(s,2,4,512);zero_factor(s,22,14,1024);zero_factor(s,22,0,2048);zero_factor(s,18,4,4096);zero_factor(s,18,14,8192);zero_factor(s,2,0,16384);
}
static void finite_product(struct stream *s,unsigned product){
 uint8_t bytes[16],n;RT_ENSURE(agx3_alu_shift_imm32(AGX_ISA_ENCODING_AGX3B,false,98,product,23,AGX3_ALU_HINT_NONE,true,0,bytes,&n));append(s,bytes,n,"product-exponent",-1);
 bitimm(s,98,98,255,"product-exponent-mask");isel(s,97,98,255,true,0,true,97,false,"finite-product-range");
}
static void residual_zero(struct stream *s,unsigned p0,unsigned p1,unsigned q0,unsigned q1,unsigned flag,unsigned proof0,unsigned proof1){
 fsel(s,97,p0,p1,0,1,true,0,true,false,"rounded-products-equal");
 fsel(s,97,q0,q1,0,97,false,0,true,false,"product-residuals-equal");setflag(s,flag,"exact-zero-edge");
 imm32(s,98,UINT32_C(0x18800000),"residual-safe-product-threshold");
 fsel(s,97,p0,98,5,1,true,0,true,true,"product-a-normal-residual-range");
 fsel(s,99,p1,98,5,1,true,0,true,true,"product-b-normal-residual-range");
 imm16(s,98,proof0,"factor-a-proof-mask");bitreg(s,AGX3_ALU_BAND,98,96,98,"factor-a-proof");isel(s,97,98,0,true,97,false,1,true,"product-a-safe-or-zero-factor");
 imm16(s,98,proof1,"factor-b-proof-mask");bitreg(s,AGX3_ALU_BAND,98,96,98,"factor-b-proof");isel(s,99,98,0,true,99,false,1,true,"product-b-safe-or-zero-factor");
 bitreg(s,AGX3_ALU_BAND,97,97,99,"both-products-qualified");finite_product(s,p0);finite_product(s,p1);
 imm16(s,98,flag,"exact-edge-mask");bitreg(s,AGX3_ALU_BAND,98,96,98,"exact-edge-test");isel(s,97,97,0,true,98,false,0,true,"unsafe-exact-edge");setflag(s,32768,"preserve-native-unsafe-edge");
}
static void finish_policy(struct stream *s,unsigned valid){
 isel(s,99,valid,0,true,0,true,1,true,"save-native-valid");
 bitimm(s,97,96,9,"u-zero-and-eligible");isel(s,97,97,9,true,1,true,0,true,"u-owned");
 bitimm(s,98,96,18,"v-zero-and-eligible");isel(s,97,98,18,true,1,true,97,false,"v-owned-or-u");
 bitimm(s,98,96,36,"w-zero-and-eligible");isel(s,97,98,36,true,1,true,97,false,"w-owned-or-uv");
 bitimm(s,98,96,7,"zero-edge-mask");isel(s,97,98,0,true,1,true,97,false,"no-zero-edge-preserves-native");bitreg(s,AGX3_ALU_BAND,valid,valid,97,"edge-owner-valid");
 bitimm(s,97,96,7,"vertex-zero-mask");
 bitimm(s,98,96,64,"vertex-a-owner");isel(s,98,97,6,true,98,false,1,true,"vertex-a-only-on-vw-zero");isel(s,valid,98,0,true,0,true,valid,false,"vertex-a-valid");
 bitimm(s,98,96,128,"vertex-b-owner");isel(s,98,97,5,true,98,false,1,true,"vertex-b-only-on-uw-zero");isel(s,valid,98,0,true,0,true,valid,false,"vertex-b-valid");
 imm16(s,98,256,"vertex-c-mask");bitreg(s,AGX3_ALU_BAND,98,96,98,"vertex-c-owner");isel(s,98,97,3,true,98,false,1,true,"vertex-c-only-on-uv-zero");isel(s,valid,98,0,true,0,true,valid,false,"vertex-c-valid");
 imm16(s,98,32768,"unsafe-edge-mask");bitreg(s,AGX3_ALU_BAND,98,96,98,"unsafe-edge-test");isel(s,valid,98,0,true,valid,false,99,false,"qualified-policy-or-native");isel(s,valid,97,7,true,99,false,valid,false,"degenerate-projection-preserves-native");
}
static void fmul(struct stream *s,unsigned dest,unsigned a,unsigned b,const char *name){
 const uint16_t src[3]={a,b,0};const enum agx3_alu_hint hints[3]={AGX3_ALU_HINT_NONE,AGX3_ALU_HINT_NONE,AGX3_ALU_HINT_NONE};
 uint8_t bytes[AGX3_ALU_MAX_LENGTH],n;RT_ENSURE(agx3_alu_float_reg(AGX_ISA_ENCODING_AGX3B,AGX3_ALU_FMUL,dest,src,hints,0,bytes,&n));append(s,bytes,n,name,-1);
}
static void ffma(struct stream *s,unsigned dest,unsigned a,unsigned b,unsigned c,const char *name){
 const uint16_t src[3]={a,b,c};const enum agx3_alu_hint hints[3]={AGX3_ALU_HINT_NONE,AGX3_ALU_HINT_NONE,AGX3_ALU_HINT_NONE};
 uint8_t bytes[AGX3_ALU_MAX_LENGTH],n;RT_ENSURE(agx3_alu_float_reg(AGX_ISA_ENCODING_AGX3B,AGX3_ALU_FMA,dest,src,hints,0,bytes,&n));append(s,bytes,n,name,-1);
}
/* Rounded product a * b in p and its exact residual a * b - p in q. */
static void two_product(struct stream *s,unsigned p,unsigned q,unsigned a,unsigned b){
 fmul(s,p,a,b,"product");fmul(s,q,p,92,"negated-product");ffma(s,q,a,b,q,"product-residual");
}
/* Triangle B's exact path forms the products of its own edges v2-v3 and
 * v1-v3 but not of the edge v1-v2 it shares with A; form those first, in
 * registers that hold nothing here (84..93), while the projected coordinates
 * are intact. */
static void prepare_second(struct stream *s){
 prepare_policy(s,true);
 imm32(s,92,UINT32_C(0xbf800000),"negative-one");
 two_product(s,84,86,2,4);two_product(s,88,90,22,14);
 residual_zero(s,84,88,86,90,1,512,1024);
}
/* B's validity (16) when one of its edge functions is exactly zero. The
 * native B test applies its own edge rule there, which disagrees with A's
 * policy and leaves holes along the edges B shares, so decide from the
 * policy alone: B owns an edge or vertex point by the ownership rules, and
 * a point on one edge lies on B when its other two edge functions agree in
 * sign (U 66, V' 44, W' 6 from the native B test). Unsafe products and a
 * degenerate projection keep the native result, as for A. */
static void owned(struct stream *s,unsigned mask,unsigned owner,const char *name){
 if(owner<=255)bitimm(s,98,96,owner,name);else{imm16(s,98,owner,name);bitreg(s,AGX3_ALU_BAND,98,96,98,name);}
 isel(s,98,98,0,true,0,true,1,true,name);isel(s,16,97,mask,true,98,false,16,false,name);
}
static void finish_second(struct stream *s){
 isel(s,99,16,0,true,0,true,1,true,"save-native-valid");
 bitimm(s,97,96,7,"zero-edge-mask");
 imm32(s,92,0,"zero");
 fsel(s,98,66,92,1,1,true,0,true,false,"u-negative");
 fsel(s,94,6,92,1,1,true,0,true,false,"w-negative");bitreg(s,AGX3_ALU_BXOR,94,98,94,"u-w-disagree");
 fsel(s,95,44,92,1,1,true,0,true,false,"v-negative");bitreg(s,AGX3_ALU_BXOR,95,98,95,"u-v-disagree");
 bitimm(s,98,96,16,"v-edge-eligible");isel(s,98,98,0,true,0,true,1,true,"v-edge-owner");isel(s,98,94,0,true,98,false,0,true,"v-edge-point-on-b");isel(s,16,97,2,true,98,false,16,false,"v-edge-valid");
 bitimm(s,98,96,32,"w-edge-eligible");isel(s,98,98,0,true,0,true,1,true,"w-edge-owner");isel(s,98,95,0,true,98,false,0,true,"w-edge-point-on-b");isel(s,16,97,4,true,98,false,16,false,"w-edge-valid");
 bitreg(s,AGX3_ALU_BXOR,94,94,95,"v-w-disagree");
 bitimm(s,98,96,8,"u-edge-eligible");isel(s,98,98,0,true,0,true,1,true,"u-edge-owner");isel(s,98,94,0,true,98,false,0,true,"u-edge-point-on-b");isel(s,16,97,1,true,98,false,16,false,"u-edge-valid");
 owned(s,6,64,"vertex-v3");owned(s,5,128,"vertex-v1");owned(s,3,256,"vertex-v2");
 /* U rounds to zero but is not exactly zero: its exact sign is that of the
  * residual difference (84/88 products, 86/90 residuals, see
  * prepare_second); the native B test does not form it. B holds the point
  * when that sign agrees with V' and W'. */
 fsel(s,95,86,90,1,1,true,0,true,false,"u-exact-negative");
 fsel(s,94,44,92,1,1,true,0,true,false,"v-negative-again");bitreg(s,AGX3_ALU_BXOR,95,95,94,"u-v-disagree-exact");
 fsel(s,98,6,92,1,1,true,0,true,false,"w-negative-again");bitreg(s,AGX3_ALU_BXOR,94,94,98,"v-w-disagree");
 bitreg(s,AGX3_ALU_BOR,95,95,94,"exact-u-outside");isel(s,95,95,0,true,1,true,0,true,"exact-u-inside");
 fsel(s,98,84,88,0,1,true,0,true,false,"u-rounds-to-zero");fsel(s,94,86,90,0,0,true,1,true,false,"u-not-exactly-zero");
 bitreg(s,AGX3_ALU_BAND,98,98,94,"u-sign-from-residuals");isel(s,98,97,0,true,98,false,0,true,"no-exact-zero-edge");
 isel(s,16,98,0,true,16,false,95,false,"exact-u-valid");
 imm16(s,98,32768,"unsafe-edge-mask");bitreg(s,AGX3_ALU_BAND,98,96,98,"unsafe-edge-test");isel(s,16,98,0,true,16,false,99,false,"qualified-policy-or-native");isel(s,16,97,7,true,99,false,16,false,"degenerate-projection-preserves-native");
}
/* Compact 88 B/thread Profile 1 omits the 6528-byte candidate control + queue
 * region [1792..8319], shifting the instance pointers from 8960/9152 down to
 * 2432/2624. It also drops the candidate-queue enqueue/full-check blocks so
 * non-opaque triangles under COMMIT_OPAQUE are cleanly ignored without touching
 * the instance mask at 1792.
 *
 * Omitting the non-opaque enqueue arm (ops 267..444) also removes the
 * scoreboard waits on that path for the asynchronous SCS loads issued at ops
 * 157 (slot 2 -> r18) and 158 (slot 3 -> r74), which are consumed right after
 * the merge at ops 447/452/453. Replace op 445 (clr r19, exclusive to the
 * non-opaque arm; op 266 branches into the out-of-line non-opaque block only
 * when a non-opaque lane is active) with a 16-bit `r19 = r19 & 0` carrying
 * wait mask 0x3f so r18/r74 are drained before op 447 without adding
 * instructions to the opaque fast path.
 *
 * Only the queue full check and its if/else frame (ops 461..471 and 481)
 * are queue handling. Keep ops 472..480: op 458 loads the default leaf
 * action 0x4000, op 473 selects its replacement and ops 474..480
 * conditionally update the hit word at query offset 260. Skipping them
 * left every finished leaf at 0x4000, and traversal measurably ended at
 * the first leaf it finished. */
#define AGX3B_GEN1_COMPACT_SCS_DELTA 6528u

#define TRI_EXACT_A_BRANCH           64u
#define TRI_EXACT_A_FIRST            65u
#define TRI_EXACT_A_RES0             70u
#define TRI_EXACT_A_RES1             77u
#define TRI_EXACT_A_RES2             80u
#define TRI_EXACT_A_LAST             100u
#define TRI_HOT_B_FIRST              101u
#define TRI_EXACT_B_BRANCH           119u
#define TRI_EXACT_B_FIRST            120u
#define TRI_EXACT_B_RES0             129u
#define TRI_EXACT_B_RES1             132u
#define TRI_EXACT_B_LAST             155u
#define TRI_HOT_POST_FIRST           156u
#define TRI_NONOPQ_BRANCH            266u
#define TRI_NONOPQ_FIRST             267u
#define TRI_NONOPQ_LAST              445u
#define TRI_TAIL_FIRST               446u
#define TRI_COMPACT_OMIT_QUEUE_FIRST 461u
#define TRI_COMPACT_OMIT_QUEUE_LAST  471u
#define TRI_COMPACT_OMIT_END         481u
#define TRI_END_OP                   489u

static bool
agx3b_triangle_compact_skip(unsigned j)
{
   return (j >= TRI_NONOPQ_FIRST && j < TRI_NONOPQ_LAST) ||
          (j >= TRI_COMPACT_OMIT_QUEUE_FIRST &&
           j <= TRI_COMPACT_OMIT_QUEUE_LAST) ||
          j == TRI_COMPACT_OMIT_END;
}

static bool
is_cold_split_branch(unsigned j)
{
   return j == TRI_EXACT_A_BRANCH || j == TRI_EXACT_B_BRANCH ||
          j == TRI_NONOPQ_BRANCH;
}

static void
emit_table_op(struct stream *s, unsigned j, bool compact, size_t *positions)
{
   const struct agx3_rt_gen1_native_op *op = &agx3_rt_gen1_triangle_ops[j];
   positions[j] = s->size;
   uint8_t bytes[16], n;
   if (op->target != UINT32_MAX) {
      RT_ENSURE(agx3_cf_branch(AGX_ISA_ENCODING_AGX3B, op->name == AGX3_MN_bn,
                               bytes, &n));
   } else if (compact && (op->name == AGX3_MN_ldscs || op->name == AGX3_MN_stscs)) {
      struct agx3_field_kv fields[48];
      RT_ENSURE(op->nfields <= 48);
      memcpy(fields, op->fields, op->nfields * sizeof(fields[0]));
      for (unsigned k = 0; k < op->nfields; k++) {
         if (fields[k].field == 71 &&
             (fields[k].value == 8960 || fields[k].value == 8964 ||
              fields[k].value == 9152 || fields[k].value == 9156))
            fields[k].value -= AGX3B_GEN1_COMPACT_SCS_DELTA;
      }
      RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B, op->name, op->ep,
                                  fields, op->nfields, NULL, 0, bytes, &n));
   } else {
      RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B, op->name, op->ep,
                                  op->fields, op->nfields, NULL, 0, bytes, &n));
   }
   RT_ENSURE(n == op->size);
   append(s, bytes, n, agx3_mnemonic_name(op->name), op->offset);
}

static void
emit_branch_b(struct stream *s, size_t *at_out, const char *name)
{
   uint8_t bytes[16], n;
   *at_out = s->size;
   RT_ENSURE(agx3_cf_branch(AGX_ISA_ENCODING_AGX3B, false, bytes, &n));
   RT_ENSURE(n == AGX3_CF_BRANCH_LENGTH);
   append(s, bytes, n, name, -1);
}

static void
emit_end(struct stream *s)
{
   uint8_t bytes[16], n;
   RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B, AGX3_MN_end, 0, NULL, 0,
                               NULL, 0, bytes, &n));
   append(s, bytes, n, "end", -1);
}

/* Emit the hot opaque fast path contiguously first (falling straight through
 * the three cold-path guards via `b` when no lane takes the cold path), and
 * place the two exact-edge tie-breakers and the non-opaque enqueue block out
 * of line after the main `end` to keep the hot working set compact in I-cache. */
static void body(struct stream *s, bool corrected, bool compact)
{
   size_t positions[TRI_COUNT];
   size_t cold_exact_a_pos, cold_exact_b_pos, cold_nonopq_pos;
   size_t ret_exact_a_at, ret_exact_b_at, ret_nonopq_at;

   /* Hot stream: triangle A fast path -> B fast path -> post/commit -> tail. */
   for (unsigned j = 0; j < TRI_EXACT_A_BRANCH; j++)
      emit_table_op(s, j, compact, positions);
   emit_branch_b(s, &positions[TRI_EXACT_A_BRANCH], "b-cold-exact-a");

   for (unsigned j = TRI_HOT_B_FIRST; j < TRI_EXACT_B_BRANCH; j++)
      emit_table_op(s, j, compact, positions);
   emit_branch_b(s, &positions[TRI_EXACT_B_BRANCH], "b-cold-exact-b");

   for (unsigned j = TRI_HOT_POST_FIRST; j < TRI_NONOPQ_BRANCH; j++)
      emit_table_op(s, j, compact, positions);
   emit_branch_b(s, &positions[TRI_NONOPQ_BRANCH], "b-cold-nonopq");

   for (unsigned j = TRI_TAIL_FIRST; j < TRI_COUNT; j++) {
      positions[j] = s->size;
      if (compact && agx3b_triangle_compact_skip(j))
         continue;
      emit_table_op(s, j, compact, positions);
   }

   /* Cold block 1: exact-edge tie-breaker for triangle A. */
   cold_exact_a_pos = s->size;
   if (corrected)
      prepare_policy(s, false);
   for (unsigned j = TRI_EXACT_A_FIRST; j <= TRI_EXACT_A_LAST; j++) {
      emit_table_op(s, j, compact, positions);
      if (corrected) {
         switch (j) {
         case TRI_EXACT_A_RES0:
            residual_zero(s, 72, 10, 76, 78, 1, 512, 1024);
            break;
         case TRI_EXACT_A_RES1:
            residual_zero(s, 80, 82, 84, 86, 2, 2048, 4096);
            break;
         case TRI_EXACT_A_RES2:
            residual_zero(s, 88, 18, 90, 92, 4, 8192, 16384);
            break;
         case TRI_EXACT_A_LAST:
            finish_policy(s, 72);
            break;
         default:
            break;
         }
      }
   }
   emit_branch_b(s, &ret_exact_a_at, "b-return-exact-a");
   emit_end(s);

   /* Cold block 2: exact-edge tie-breaker for triangle B. */
   cold_exact_b_pos = s->size;
   if (corrected)
      prepare_second(s);
   for (unsigned j = TRI_EXACT_B_FIRST; j <= TRI_EXACT_B_LAST; j++) {
      emit_table_op(s, j, compact, positions);
      if (corrected) {
         switch (j) {
         case TRI_EXACT_B_RES0:
            /* Triangle B: edge v2-v3 (products 38/16, residuals 24/4), edge
             * v1-v3 (76/14, residuals 48/2), then its validity, which the
             * native code leaves in 16. */
            residual_zero(s, 38, 16, 24, 4, 2, 2048, 4096);
            break;
         case TRI_EXACT_B_RES1:
            residual_zero(s, 76, 14, 48, 2, 4, 8192, 16384);
            break;
         case TRI_EXACT_B_LAST:
            finish_second(s);
            break;
         default:
            break;
         }
      }
   }
   emit_branch_b(s, &ret_exact_b_at, "b-return-exact-b");
   emit_end(s);

   /* Cold block 3: non-opaque candidate enqueue (or compact scoreboard drain). */
   cold_nonopq_pos = s->size;
   if (compact) {
      uint8_t bytes[16], n;
      positions[TRI_NONOPQ_LAST] = s->size;
      RT_ENSURE(agx3_alu_bit_imm(AGX_ISA_ENCODING_AGX3B, AGX3_ALU_BAND, true,
                                 19, 19, 0, AGX3_ALU_HINT_NONE, 0x3f, bytes,
                                 &n));
      append(s, bytes, n, "compact-drain-scoreboard", -1);
   } else {
      for (unsigned j = TRI_NONOPQ_FIRST; j <= TRI_NONOPQ_LAST; j++)
         emit_table_op(s, j, compact, positions);
   }
   emit_branch_b(s, &ret_nonopq_at, "b-return-nonopq");
   emit_end(s);

   /* Patch hot->cold guards, cold->hot returns, and internal table branches. */
   RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B, false,
                                  s->bytes + positions[TRI_EXACT_A_BRANCH],
                                  (int64_t)cold_exact_a_pos -
                                     (int64_t)positions[TRI_EXACT_A_BRANCH]));
   RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B, false,
                                  s->bytes + positions[TRI_EXACT_B_BRANCH],
                                  (int64_t)cold_exact_b_pos -
                                     (int64_t)positions[TRI_EXACT_B_BRANCH]));
   RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B, false,
                                  s->bytes + positions[TRI_NONOPQ_BRANCH],
                                  (int64_t)cold_nonopq_pos -
                                     (int64_t)positions[TRI_NONOPQ_BRANCH]));
   RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B, false,
                                  s->bytes + ret_exact_a_at,
                                  (int64_t)positions[TRI_HOT_B_FIRST] -
                                     (int64_t)ret_exact_a_at));
   RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B, false,
                                  s->bytes + ret_exact_b_at,
                                  (int64_t)positions[TRI_HOT_POST_FIRST] -
                                     (int64_t)ret_exact_b_at));
   RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B, false,
                                  s->bytes + ret_nonopq_at,
                                  (int64_t)positions[TRI_TAIL_FIRST] -
                                     (int64_t)ret_nonopq_at));

   for (unsigned j = 0; j < TRI_COUNT; j++) {
      if (is_cold_split_branch(j))
         continue;
      if (compact && agx3b_triangle_compact_skip(j))
         continue;
      const struct agx3_rt_gen1_native_op *op = &agx3_rt_gen1_triangle_ops[j];
      if (op->target != UINT32_MAX) {
         RT_ENSURE(!compact || !agx3b_triangle_compact_skip(op->target));
         size_t at = positions[j], target = positions[op->target];
         RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B,
                                        op->name == AGX3_MN_bn,
                                        s->bytes + at,
                                        (int64_t)target - (int64_t)at));
      }
   }
}
#undef RT_ENSURE
static bool
triangle_body_generate(bool compact, uint8_t *out, size_t capacity, size_t *length)
{
   static const uint8_t prefix[4] = {0x0e, 0, 0, 0};
   struct stream s = {.ok = true};
   body(&s, true, compact);
   if (!s.ok || 64 + s.size > capacity) return false;
   memset(out, 0, 64);
   memcpy(out, prefix, sizeof(prefix));
   for (unsigned i = 2; i < 32; ++i) out[2 * i] = 0x06;
   memcpy(out + 64, s.bytes, s.size);
   *length = 64 + s.size;
   return true;
}
bool
agx3_rt_gen1_triangle_body_generate(uint8_t *out, size_t capacity, size_t *length)
{
   return triangle_body_generate(false, out, capacity, length);
}
bool
agx3b_rt_gen1_compact_triangle_body_generate(uint8_t *out, size_t capacity, size_t *length)
{
   return triangle_body_generate(true, out, capacity, length);
}
/* Dword n of the constants is uniform u(4 + 2n) of the program. What a triangle
 * is tested for by its own state, one of each pair, is a mask in dwords
 *   0, 1    the ray's cull bit for a triangle whose edge functions add up to a
 *           negative or a positive number (the leaf's second triangle, which
 *           runs the other way round, has them swapped)
 *   3, 4    the control word's SkipTriangles and cull bit for a triangle that
 *           is not opaque, and for one that is
 * and dword 2 is the distance of a triangle the ray does not hit, +infinity.
 * See test/test-agx3-rt-gen1-triangle.c. */
static const uint8_t triangle_constants[40] = {0x00,0x00,0x04,0x00,0x00,0x00,0x08,0x00,0x00,0x00,0x80,0x7f,0x00,0x00,0x04,0x40,0x00,0x00,0x02,0x40,0xe0,0x0f,0xff,0x0f,0x00,0x02,0x00,0x80,0x00,0x28,0x00,0x40,0x00,0xc0,0x00,0x20,0x00,0x10,0x00,0x01};
void
agx3_rt_gen1_triangle_constants(const uint8_t **data, size_t *length)
{
   *data = triangle_constants;
   *length = sizeof(triangle_constants);
}
