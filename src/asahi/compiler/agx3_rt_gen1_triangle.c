#include "agx3_rt_gen1_triangle.h"
#include "agx3_binder.h"
#include "agx3_alu_core.h"
#include "agx3_isel_core.h"
#include "agx3_cf_core.h"
#include "agx3_pack.h"
#include "agx3_rt_gen1_stall.h"
#include "agx3_atomic_core.h"
#include "agx3_mem_core.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#define CAPACITY 65536u
#include "agx3_rt_gen1_triangle_ops.h"
#define TRI_COUNT (sizeof(agx3_rt_gen1_triangle_ops)/sizeof(agx3_rt_gen1_triangle_ops[0]))
/* np = size without stall pads; map = (np, padded start incl. its pad) per instruction, for the fixed-displacement branch. */
struct stream {uint8_t bytes[CAPACITY];size_t size;bool ok;size_t np;unsigned nmap;uint32_t map_np[8192],map_at[8192];};
static void raw(struct stream *s,const uint8_t *bytes,unsigned n){if(n>16||s->size+n>CAPACITY){s->ok=false;return;}memcpy(s->bytes+s->size,bytes,n);s->size+=n;}
/* G15G stall pad (agx3_rt_gen1_stall.h) in front of an instruction waiting on mask. */
static void stall(struct stream *s,uint16_t mask){uint8_t pad[8];if(s->nmap>=8192){s->ok=false;return;}s->map_np[s->nmap]=s->np;s->map_at[s->nmap++]=s->size;raw(s,pad,agx3_rt_gen1_stall_pad(mask,pad));}
/* Helper instructions carry no waits: padded only in ALL mode. */
static void append(struct stream *s,const uint8_t *bytes,unsigned n,const char *name,int original){(void)name;(void)original;if(!n){s->ok=false;return;}stall(s,0);raw(s,bytes,n);s->np+=n;}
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
 * registers the rest of the body never reads (84..93), while the projected
 * coordinates are intact. */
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
static bool force_accept;
/* EXPERIMENT (RT-HVTRACE, HK_RT_G15_LEAFPTR): bytes added to the candidate
 * pointer's every use, 0 = off (byte-identical body). The G15G unit hands the
 * program the leaf's quantized triangle block (BLAS child slot 0: header 6 |
 * qexp.z << 8 | qbase.x, agx3_leaf.comp) where the G17P unit hands it the
 * full-precision triangle record that follows it (+0x40 for the first record
 * of a one-block leaf). The pointer is h30:h33 (op 12/13/16) and is read only
 * by the lddevs at ops 21, 22, 23, 167, 212, 247 and 257 (h30 is rewritten
 * at op 289; op 464's base is another value), so the offset goes into their
 * byte immediates (f76) instead of a new instruction. */
static unsigned leafptr_off;
void
agx3_rt_gen1_triangle_set_leafptr(unsigned bytes)
{
   leafptr_off = bytes;
}
static bool leafptr_op(unsigned j){return j==21||j==22||j==23||j==167||j==212||j==247||j==257;}
/* EXPERIMENT (RT-HVTRACE, HK_RT_TRI_MARK): device VA of a 16-byte debug
 * counter block, 0 = off (the body is then byte-identical to the unmarked
 * one). When set, every lane that enters the body does an atomic add of 1 to
 * u32[0], and every lane that reaches the final `end` adds 1 to u32[1]. The
 * address and the value are immediates (ldimm), so the marker depends on no
 * input the RT unit passes. Scratch registers: h40..h43 (base pair) and
 * h62..h63 (value). At entry the native body writes them (ops 2, 5, 7:
 * imadd h42, imadd h40, iadd h62, 32-bit) in straight-line code before any
 * instruction reads them; at `end` nothing runs afterwards. */
static uint64_t mark_va;
void
agx3_rt_gen1_triangle_set_mark(uint64_t va)
{
   mark_va = va;
}
static void mark(struct stream *s,uint64_t va,const char *name){
 imm32(s,40,(uint32_t)va,name);imm32(s,42,(uint32_t)(va>>32),name);imm32(s,62,1,name);
 const struct agx3_device_atomic_desc d={.op=AGX3_ATOMIC_ADD,.value=62,.base_kind=AGX3_ATOMIC_BASE_REGISTER,.base=40,.index_kind=AGX3_ATOMIC_INDEX_IMMEDIATE,.index=0,.byte_offset=0};
 uint8_t bytes[AGX3_ATOMIC_MAX_LENGTH],n;RT_ENSURE(agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3B,&d,bytes,&n));append(s,bytes,n,name,-1);
}
/* EXPERIMENT (RT-HVTRACE, HK_RT_TRI_MARK=2): register snapshot into the
 * mark BO (layout AGX3_RT_GEN1_TRI_SNAP_* in agx3_rt_gen1_triangle.h), on
 * top of the =1 counters. Dumps of h0..h99 (13 stdev, 4 x 32-bit each) at
 * entry, before op 12 (after the first SCS loads, waiting on every slot),
 * before op 167 (after the A/B triangle tests and the policy, waiting on
 * every slot) and before the final `end`; after every stscs, the stored
 * value (same width and component mask) and its index/base registers.
 * The address is rematerialised (ldimm lo/hi) into a quad of registers that
 * is dead at that point by the conservative liveness of
 * work/rt-hvtrace/tools/tri_liveness.py (reads over-approximated, kills
 * under-approximated, cnd* regions never kill, policy reads included); h0/h1
 * (cnd nesting) are never written. Snapshot code takes no stall map entry and
 * no native position, so the fixed-displacement backward branch is remapped
 * around it (also with stall pads off). Every invocation writes the same
 * records: run one ray (rqlane RQLANE_ONE=1). */
static bool snap;
void
agx3_rt_gen1_triangle_set_snapshot(bool on)
{
   snap = on;
}
static const struct {unsigned op,quad;} snap_stores[AGX3_RT_GEN1_TRI_SNAP_STORES]={
 {346,84},{353,84},{374,84},{375,84},{376,84},{377,84},{381,84},{386,84},{392,84},{395,84},{396,84},{402,84},{423,84},{424,84},
 {425,84},{426,84},{430,84},{435,84},{441,84},{444,84},{445,84},{568,84},{569,84},{577,84},{615,24},{624,16},{630,12}};
bool
agx3_rt_gen1_triangle_snapshot_store(unsigned k, unsigned *op, unsigned *imm, unsigned *data)
{
   if (k >= AGX3_RT_GEN1_TRI_SNAP_STORES) return false;
   const struct agx3_rt_gen1_native_op *o = &agx3_rt_gen1_triangle_ops[snap_stores[k].op];
   *op = snap_stores[k].op; *imm = 0; *data = 0;
   for (unsigned i = 0; i < o->nfields; ++i) {
      if (o->fields[i].field == 71) *imm = (unsigned)o->fields[i].value;
      if (o->fields[i].field == 2) *data = (unsigned)o->fields[i].value;
   }
   return true;
}
static void emit(struct stream *s,uint16_t wait,const uint8_t *bytes,unsigned n){uint8_t pad[8];raw(s,pad,agx3_rt_gen1_stall_pad(wait,pad));raw(s,bytes,n);}
static void eimm32(struct stream *s,unsigned dest,uint32_t value){struct agx3_encoded_ldimm i;RT_ENSURE(agx3_pack_ldimm_u32(AGX_ISA_ENCODING_AGX3B,dest,value,&i));emit(s,0,i.bytes,i.length);}
static void sbase(struct stream *s,unsigned quad,uint64_t va){eimm32(s,quad,(uint32_t)va);eimm32(s,quad+2,(uint32_t)(va>>32));}
static void sstore(struct stream *s,unsigned data,enum agx3_mem_width w,unsigned mask,unsigned quad,int off,uint16_t wait){
 const struct agx3_mem_desc d={.data=data,.width=w,.mask=mask,.base=quad,.idx_kind=AGX3_MEM_IDX_IMM,.byte_off=off,.wait_mask=wait};
 uint8_t bytes[AGX3_MEM_MAX_LENGTH],n;RT_ENSURE(agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3B,&d,bytes,&n));emit(s,wait,bytes,n);
}
static void sdump(struct stream *s,unsigned quad,unsigned region,uint16_t wait){
 sbase(s,quad,mark_va+region);
 for(unsigned k=0;k<13;k++)sstore(s,8*k,AGX3_MEM_W32,k<12?15:3,quad,16*k,k?0:wait);
}
static void srecord(struct stream *s,const struct agx3_rt_gen1_native_op *op,unsigned k){
 unsigned data=0,w=2,mask=1,idx=UINT32_MAX,base=UINT32_MAX,ka=1,kb=1;
 for(unsigned i=0;i<op->nfields;++i){const unsigned f=op->fields[i].field,v=(unsigned)op->fields[i].value;
  if(f==2)data=v;if(f==10)w=v;if(f==68)mask=v;if(f==16)idx=v;if(f==31)base=v;if(f==23)ka=v;if(f==38)kb=v;}
 const unsigned quad=snap_stores[k].quad;
 sbase(s,quad,mark_va+AGX3_RT_GEN1_TRI_SNAP_STORE0+32*k);
 sstore(s,data,w==1?AGX3_MEM_W16:AGX3_MEM_W32,mask,quad,0,0);
 if(ka==2&&idx!=UINT32_MAX)sstore(s,idx,AGX3_MEM_W32,1,quad,16,0);
 if(kb==2&&base!=UINT32_MAX)sstore(s,base,AGX3_MEM_W32,1,quad,20,0);
}
/* EXPERIMENT (RT-HVTRACE, HK_RT_TRI_MARK=3/4): sweeps at body entry, before
 * the =1 entry marker, into the mark BO (AGX3_RT_GEN1_TRI_SWEEP_* offsets).
 * =3: SCS words with the body's own two SCS load forms, base and index
 * registers 0 and a byte immediate: form A = op 10 (no f70; the body reads
 * [SR57 * 0x200 + 196] with it), 16 bytes a load over
 * AGX3_RT_GEN1_TRI_SWEEP_SCS_A_BYTES; form B = op 12 (f70 = 2; the body
 * reads its vertex pointer at [SR57 * 0x200 + SR7 + 64] with it) over
 * AGX3_RT_GEN1_TRI_SWEEP_SCS_B_BYTES. =4: rld of every special register
 * 0..AGX3_RT_GEN1_TRI_SWEEP_SRS-1 the composer encodes, 16-bit, like op 0.
 * One load at a time into h4..h11 (slot 1), stored after waiting on it;
 * index/base in h12/h14, BO address in h40..h43. The touched registers are
 * zeroed afterwards: the =2 rows read h0..h99 = 0 at entry on G17P and G15G
 * (the =1 marker then rewrites h40..h43 as before). Ranges fit the 16 KiB
 * slot with RULE pads. */
static unsigned sweep;
void
agx3_rt_gen1_triangle_set_sweep(unsigned mode)
{
   sweep = mode;
}
static void ssweep(struct stream *s){
 sbase(s,40,mark_va);eimm32(s,12,0);eimm32(s,14,0);
 if(sweep==3){
  for(unsigned form=0;form<2;form++){
   const struct agx3_rt_gen1_native_op *op=&agx3_rt_gen1_triangle_ops[form?12:10];
   const unsigned bytes=form?AGX3_RT_GEN1_TRI_SWEEP_SCS_B_BYTES:AGX3_RT_GEN1_TRI_SWEEP_SCS_A_BYTES;
   const unsigned region=form?AGX3_RT_GEN1_TRI_SWEEP_SCS_B:AGX3_RT_GEN1_TRI_SWEEP_SCS_A;
   for(unsigned off=0;off<bytes;off+=16){
    const struct agx3_field_kv ov[]={{2,4},{10,2},{12,1},{16,12},{31,14},{68,15},{71,off}};
    uint8_t b[16],n;RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B,AGX3_MN_ldscs,op->ep,op->fields,op->nfields,ov,7,b,&n));emit(s,0,b,n);
    sstore(s,4,AGX3_MEM_W32,15,40,(int)(region+off),1);
   }
  }
 }else if(sweep==4){
  for(unsigned sr=0;sr<AGX3_RT_GEN1_TRI_SWEEP_SRS;sr++){
   const struct agx3_field_kv f[]={{2,4},{9,2},{10,1},{12,1},{21,sr},{23,7},{24,1},{38,1}};
   uint8_t b[16],n;if(!agx3_bind_compose(AGX_ISA_ENCODING_AGX3B,AGX3_MN_rld,0,f,8,NULL,0,b,&n))continue;emit(s,0,b,n);
   sstore(s,4,AGX3_MEM_W16,1,40,(int)(AGX3_RT_GEN1_TRI_SWEEP_SR+2*sr),1);
  }
 }
 for(unsigned r=4;r<=14;r+=2)eimm32(s,r,0);
}
/* EXPERIMENT (RT-HVTRACE, HK_RT_TRI_MARK=5): at body entry, recompute the
 * candidate pointer the body loads (ops 0, 2, 6, 10, 12, 13 with renamed
 * registers: h4 = SR57, h6 = SR7, h8 = h4 * u11, h12 = SCS[h8 + h6 + 64]
 * (op 12 form), h14 = SCS[0 + h8 + 196] (op 10 form, 16-bit, h15 cleared
 * like op 16 clears h33)), store h4..h15 to AGX3_RT_GEN1_TRI_PTR_REGS, then
 * lddev 256 bytes from pointer - 0x80 (16 x 16 bytes) to
 * AGX3_RT_GEN1_TRI_PTR_MEM. Touched registers are zeroed afterwards, as for
 * =3/=4. */
static void eop(struct stream *s,unsigned idx,const struct agx3_field_kv *ov,unsigned n,uint16_t wait){
 const struct agx3_rt_gen1_native_op *op=&agx3_rt_gen1_triangle_ops[idx];uint8_t b[16],len;
 RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B,op->name,op->ep,op->fields,op->nfields,ov,n,b,&len));emit(s,wait,b,len);
}
static void sptr(struct stream *s){
 sbase(s,40,mark_va);eimm32(s,16,0);
 {const struct agx3_field_kv ov[]={{2,4}};eop(s,0,ov,1,0);}                               /* rld SR57 -> h4, slot 1 */
 {const struct agx3_field_kv ov[]={{2,6},{12,2}};eop(s,6,ov,2,0);}                        /* rld SR7 -> h6, slot 2 */
 {const struct agx3_field_kv ov[]={{2,8},{16,4}};eop(s,2,ov,2,1);}                        /* imadd h8 = h4 * u11, waits slot 1 */
 {const struct agx3_field_kv ov[]={{2,12},{16,6},{31,8},{12,3},{61,1}};eop(s,12,ov,5,2);} /* op 12 form, waits slot 2 */
 {const struct agx3_field_kv ov[]={{2,14},{16,8},{31,16},{12,4}};eop(s,10,ov,4,0);}       /* op 10 form */
 sstore(s,4,AGX3_MEM_W32,15,40,AGX3_RT_GEN1_TRI_PTR_REGS,0x3f);
 sstore(s,12,AGX3_MEM_W32,3,40,AGX3_RT_GEN1_TRI_PTR_REGS+16,0);
 {const struct agx3_field_kv f[]={{2,15},{9,2},{10,1},{14,0}};uint8_t b[16],n;
  RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B,AGX3_MN_ldimm,1,f,4,NULL,0,b,&n));emit(s,0,b,n);}
 for(unsigned k=0;k<16;k++){
  const struct agx3_mem_desc d={.data=16,.width=AGX3_MEM_W32,.mask=15,.base=12,.idx_kind=AGX3_MEM_IDX_IMM,.byte_off=(int)(16*k)-0x80,.slot=1};
  uint8_t b[AGX3_MEM_MAX_LENGTH],n;RT_ENSURE(agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B,&d,b,&n));emit(s,0,b,n);
  sstore(s,16,AGX3_MEM_W32,15,40,(int)(AGX3_RT_GEN1_TRI_PTR_MEM+16*k),1);
 }
 for(unsigned r=4;r<=22;r+=2)eimm32(s,r,0);
}
static void body(struct stream *s,bool corrected){
 size_t positions[TRI_COUNT],at[TRI_COUNT],at_np[TRI_COUNT];
 const bool snapping=snap&&mark_va;unsigned nrec=0;
 if(snapping)sdump(s,40,AGX3_RT_GEN1_TRI_SNAP_ENTRY,0);
 if(mark_va&&(sweep==3||sweep==4))ssweep(s);
 if(mark_va&&sweep==5)sptr(s);
 if(mark_va)mark(s,mark_va,"experiment-mark-entry");
 for(unsigned j=0;j<TRI_COUNT;j++){
  const struct agx3_rt_gen1_native_op *op=&agx3_rt_gen1_triangle_ops[j];positions[j]=s->size;
  if(snapping&&j==12)sdump(s,28,AGX3_RT_GEN1_TRI_SNAP_OP12,0x3f);
  if(snapping&&j==167)sdump(s,88,AGX3_RT_GEN1_TRI_SNAP_OP167,0x3f);
  if(snapping&&op->name==AGX3_MN_end)sdump(s,40,AGX3_RT_GEN1_TRI_SNAP_EXIT,0x3f);
  /* After positions[j]: a branch to `end` also passes the exit marker. */
  if(mark_va&&op->name==AGX3_MN_end)mark(s,mark_va+4,"experiment-mark-exit");
  if(corrected&&op->offset==620)prepare_policy(s,false);
  if(corrected&&op->offset==1096)prepare_second(s);
  uint8_t bytes[16],n;
  if(op->target!=UINT32_MAX)RT_ENSURE(agx3_cf_branch(AGX_ISA_ENCODING_AGX3B,true,bytes,&n));
  else if(leafptr_off&&leafptr_op(j)){
   unsigned off=0;for(unsigned i=0;i<op->nfields;++i)if(op->fields[i].field==76)off=(unsigned)op->fields[i].value;
   RT_ENSURE(op->name==AGX3_MN_lddev&&off+leafptr_off<0x8000);
   const struct agx3_field_kv ov[]={{76,off+leafptr_off}};
   RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B,op->name,op->ep,op->fields,op->nfields,ov,1,bytes,&n));
  }
  else RT_ENSURE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B,op->name,op->ep,op->fields,op->nfields,NULL,0,bytes,&n));
  RT_ENSURE(n==op->size);stall(s,op->target!=UINT32_MAX?0:agx3_rt_gen1_fields_wait(op->name,op->ep,op->fields,op->nfields));at[j]=s->size;at_np[j]=s->np;raw(s,bytes,n);s->np+=n;
  if(corrected){switch(op->offset){case 648:residual_zero(s,72,10,76,78,1,512,1024);break;case 700:residual_zero(s,80,82,84,86,2,2048,4096);break;case 722:residual_zero(s,88,18,90,92,4,8192,16384);break;case 908:finish_policy(s,72);if(force_accept)imm16(s,72,1,"experiment-force-accept-a");break;
   /* Triangle B: edge v2-v3 (products 38/16, residuals 24/4), edge v1-v3
    * (76/14, residuals 48/2), then its validity, which the native code
    * leaves in 16. */
   case 1148:residual_zero(s,38,16,24,4,2,2048,4096);break;case 1170:residual_zero(s,76,14,48,2,4,8192,16384);break;case 1390:finish_second(s);if(force_accept)imm16(s,16,1,"experiment-force-accept-b");break;default:break;}}
  if(snapping&&op->name==AGX3_MN_stscs){RT_ENSURE(nrec<AGX3_RT_GEN1_TRI_SNAP_STORES&&snap_stores[nrec].op==j);srecord(s,op,nrec);nrec++;}
 }
 RT_ENSURE(!snapping||nrec==AGX3_RT_GEN1_TRI_SNAP_STORES);
 for(unsigned j=0;j<TRI_COUNT;j++)if(agx3_rt_gen1_triangle_ops[j].target!=UINT32_MAX){size_t at_=at[j],target=positions[agx3_rt_gen1_triangle_ops[j].target];RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B,true,s->bytes+at_,(int64_t)target-(int64_t)at_));}
 /* A branch with a fixed displacement (no op target) keeps the target it has without pads. */
 if(agx3_rt_gen1_get_stall_mode()!=AGX_STALLS_OFF||snapping)for(unsigned j=0;j<TRI_COUNT;j++){const struct agx3_rt_gen1_native_op *op=&agx3_rt_gen1_triangle_ops[j];
  if(op->target!=UINT32_MAX||(op->name!=AGX3_MN_b&&op->name!=AGX3_MN_bn))continue;
  RT_ENSURE(op->nfields==1&&op->fields[0].field==0);int64_t d=(int64_t)(op->fields[0].value<<16)>>16;int64_t t=(int64_t)at_np[j]+d;size_t to=SIZE_MAX;
  for(unsigned k=0;k<s->nmap;k++)if((int64_t)s->map_np[k]==t){to=s->map_at[k];break;}
  RT_ENSURE(to!=SIZE_MAX);uint8_t blank[16],bn;const bool is_bn=op->name==AGX3_MN_bn;RT_ENSURE(agx3_cf_branch(AGX_ISA_ENCODING_AGX3B,is_bn,blank,&bn)&&bn==op->size);memcpy(s->bytes+at[j],blank,bn);
  RT_ENSURE(agx3_cf_patch_branch(AGX_ISA_ENCODING_AGX3B,is_bn,s->bytes+at[j],(int64_t)to-(int64_t)at[j]));}
}
#undef RT_ENSURE
bool
agx3_rt_gen1_triangle_body_generate(uint8_t *out, size_t capacity, size_t *length)
{
   static const uint8_t prefix[4] = {0x0e, 0, 0, 0};
   static __thread struct stream s;
   memset(&s, 0, sizeof(s));
   s.ok = true;
   /* EXPERIMENT (RT-HVTRACE): HK_RT_TRI_POLICY=off emits the triangle body
    * without the edge/vertex ownership policy patches; =accept forces the
    * A and B valid flags to 1 after the policy (does the unit reach us?). */
   const char *pol = getenv("HK_RT_TRI_POLICY");
   force_accept = pol && !strcmp(pol, "accept");
   body(&s, !(pol && !strcmp(pol, "off")));
   if (!s.ok || 64 + s.size > capacity) return false;
   memset(out, 0, 64);
   memcpy(out, prefix, sizeof(prefix));
   for (unsigned i = 2; i < 32; ++i) out[2 * i] = 0x06;
   memcpy(out + 64, s.bytes, s.size);
   *length = 64 + s.size;
   return true;
}
static const uint8_t triangle_constants[92] = {0x00,0x00,0x00,0x40,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x3f,0x00,0x01,0x00,0x02,0x00,0x00,0x40,0x00,0xff,0xff,0xff,0xbf,0x01,0x08,0x01,0x10,0x00,0x20,0x00,0x80,0x00,0x00,0xe0,0x01,0x00,0x00,0xc0,0x7f,0x00,0x00,0x00,0x80,0x00,0x00,0x00,0xc0,0xff,0xff,0xff,0xe0,0xe0,0x0f,0xff,0x0f,0x00,0x10,0x01,0x18,0x01,0x20,0x00,0x28,0x01,0x28,0x00,0x40,0x00,0xc0,0x00,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x20,0x00,0x01,0x00,0x80,0x7f,0xff,0xff,0xff,0x7f,0xff,0xff,0x1f,0xfe};
void
agx3_rt_gen1_triangle_constants(const uint8_t **data, size_t *length)
{
   *data = triangle_constants;
   *length = sizeof(triangle_constants);
}
