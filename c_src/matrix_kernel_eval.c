//
// Emulate Matrix kernel languge
// 

#include <stdio.h>
#include <stdlib.h>
#include <memory.h>
#include "matrix_types.h"
#include "matrix_kernel.h"

#define op_nop(x) (x)
#define op_neg(x) (-(x))
#define op_inv(x) (1.0/(x))
#define op_add(x,y) ((x)+(y))
#define op_sub(x,y) ((x)-(y))
#define op_mul(x,y) ((x)*(y))
#define op_bnot(x) (~(x))
#define op_bor(x,y) ((x)|(y))
#define op_band(x,y) ((x)&(y))
#define op_bxor(x,y) ((x)^(y))
#define op_cmpeq(x,y) (-((x)==(y)))
#define op_cmplt(x,y) (-((x)<(y)))
#define op_cmple(x,y) (-((x)<=(y)))
#define op_cmpne(x,y) (-((x)!=(y)))
#define op_cmpgt(x,y) (-((x)>(y)))
#define op_cmpge(x,y) (-((x)>=(y)))
#define op_sll(x,y) ((x)<<(y))
#define op_srl(x,y) ((x)>>(y))
#define op_sra(x,y) ((x)>>(y))

#define FRdimm12(fld,d,imm12,op) r[d].fld = op(imm12)
#define FRdi8(fld,d,i,imm,op) r[d].fld = op(r[i].fld,(imm))
#define FRd8i(fld,d,imm,i,op) r[d].fld = op((imm),r[i].fld)
#define FRdi(fld,d,i,op) r[d].fld = op(r[i].fld)
#define FRdij(fld,d,i,j,op) r[d].fld = op(r[i].fld,r[j].fld)
#define FFRdi(ifld,ofld,d,i,op) r[d].ofld = op(r[i].ifld)
#define FFRdij(ifld,ofld,d,i,j,op) r[d].ofld = op(r[i].ifld,r[j].ifld)
#define FFRdi8(ifld,ofld,d,i,imm,op) r[d].ofld = op(r[i].ifld,(imm))

#define FVdi(fld,d,i,op)        v[d].fld = op(v[i].fld)
#define FVdij(fld,d,i,j,op)     v[d].fld = op(v[i].fld,v[j].fld)
#define FFVdi(ifld,ofld,d,i,op) v[d].ofld = op(v[i].ifld)
#define FFVdij(ifld,ofld,d,i,j,op) v[d].ofld = op(v[i].ifld,v[j].ifld)

#define TFRdi(t,d,i,op) do {					\
	switch((t)) {						\
	case UINT8:   FRdi(u8,(d),(i),op); break;		\
	case UINT16:  FRdi(u16,(d),(i),op); break;		\
	case UINT32:  FRdi(u32,(d),(i),op); break;		\
	case UINT64:  FRdi(u64,(d),(i),op); break;		\
	case INT8:    FRdi(i8,(d),(i),op); break;		\
	case INT16:   FRdi(i16,(d),(i),op); break;		\
	case INT32:   FRdi(i32,(d),(i),op); break;		\
	case INT64:   FRdi(i64,(d),(i),op); break;		\
	case FLOAT16: FRdi(f16,(d),(i),op); break;		\
	case FLOAT32: FRdi(f32,(d),(i),op); break;		\
	case FLOAT64: FRdi(f64,(d),(i),op); break;		\
	default: break;						\
	}							\
    } while(0)

// MOVi

#define TFRdimm12(t,d,imm12,op) do {				\
	switch((t)) {						\
	case UINT8:   FRdimm12(u8,(d),(imm12),op); break;		\
	case UINT16:  FRdimm12(u16,(d),(imm12),op); break;		\
	case UINT32:  FRdimm12(u32,(d),(imm12),op); break;		\
	case UINT64:  FRdimm12(u64,(d),(imm12),op); break;		\
	case INT8:    FRdimm12(i8,(d),(imm12),op); break;		\
	case INT16:   FRdimm12(i16,(d),(imm12),op); break;		\
	case INT32:   FRdimm12(i32,(d),(imm12),op); break;		\
	case INT64:   FRdimm12(i64,(d),(imm12),op); break;		\
	case FLOAT16: FRdimm12(f16,(d),(imm12),op); break;		\
	case FLOAT32: FRdimm12(f32,(d),(imm12),op); break;		\
	case FLOAT64: FRdimm12(f64,(d),(imm12),op); break;		\
	default: break;						\
	}							\
    } while(0)

// SLLI / ADDI / SUBI
#define TFRdi8(t,d,i,imm,op) do {				\
	switch((t)) {						\
	case UINT8:   FRdi8(u8,(d),(i),(imm),op); break;	\
	case UINT16:  FRdi8(u16,(d),(i),(imm),op); break;	\
	case UINT32:  FRdi8(u32,(d),(i),(imm),op); break;	\
	case UINT64:  FRdi8(u64,(d),(i),(imm),op); break;	\
	case INT8:    FRdi8(i8,(d),(i),(imm),op); break;	\
	case INT16:   FRdi8(i16,(d),(i),(imm),op); break;	\
	case INT32:   FRdi8(i32,(d),(i),(imm),op); break;	\
	case INT64:   FRdi8(i64,(d),(i),(imm),op); break;	\
	default: break;						\
	}							\
    } while(0)

#define TFRd8i(t,d,imm,i,op) do {				\
	switch((t)) {						\
	case UINT8:   FRd8i(u8,(d),(imm),(i),op); break;	\
	case UINT16:  FRd8i(u16,(d),(imm),(i),op); break;	\
	case UINT32:  FRd8i(u32,(d),(imm),(i),op); break;	\
	case UINT64:  FRd8i(u64,(d),(imm),(i),op); break;	\
	case INT8:    FRd8i(i8,(d),(imm),(i),op); break;	\
	case INT16:   FRd8i(i16,(d),(imm),(i),op); break;	\
	case INT32:   FRd8i(i32,(d),(imm),(i),op); break;	\
	case INT64:   FRd8i(i64,(d),(imm),(i),op); break;	\
	default: break;						\
	}							\
    } while(0)

// SLL/SRL (logical)
#define TUFURdij(t,d,i,j,op) do {					\
    switch((t)) {							\
    case UINT8:   FRdij(u8,(d),(i),(j),op); break;			\
    case UINT16:  FRdij(u16,(d),(i),(j),op); break;			\
    case UINT32:  FRdij(u32,(d),(i),(j),op); break;			\
    case UINT64:  FRdij(u64,(d),(i),(j),op); break;			\
    case INT8:    FRdij(u8,(d),(i),(j),op); break;			\
    case INT16:   FRdij(u16,(d),(i),(j),op); break;			\
    case INT32:   FRdij(u32,(d),(i),(j),op); break;			\
    case INT64:   FRdij(u64,(d),(i),(j),op); break;			\
    default: break;							\
    }									\
    } while(0)

// SRA
#define TIFIRdij(t,d,i,j,op) do {					\
    switch((t)) {							\
    case UINT8:   FRdij(i8,(d),(i),(j),op); break;			\
    case UINT16:  FRdij(i16,(d),(i),(j),op); break;			\
    case UINT32:  FRdij(i32,(d),(i),(j),op); break;			\
    case UINT64:  FRdij(i64,(d),(i),(j),op); break;			\
    case INT8:    FRdij(i8,(d),(i),(j),op); break;			\
    case INT16:   FRdij(i16,(d),(i),(j),op); break;			\
    case INT32:   FRdij(i32,(d),(i),(j),op); break;			\
    case INT64:   FRdij(i64,(d),(i),(j),op); break;			\
    default: break;							\
    }									\
    } while(0)

// SRLI
#define TFURdi8(t,d,i,imm,op) do {				\
	switch((t)) {						\
	case UINT8:   FRdi8(u8,(d),(i),(imm),op); break;	\
	case UINT16:  FRdi8(u16,(d),(i),(imm),op); break;		\
	case UINT32:  FRdi8(u32,(d),(i),(imm),op); break;		\
	case UINT64:  FRdi8(u64,(d),(i),(imm),op); break;		\
	case INT8:    FRdi8(u8,(d),(i),(imm),op); break;		\
	case INT16:   FRdi8(u16,(d),(i),(imm),op); break;		\
	case INT32:   FRdi8(u32,(d),(i),(imm),op); break;		\
	case INT64:   FRdi8(u64,(d),(i),(imm),op); break;		\
	default: break;						\
	}							\
    } while(0)

// SRA
#define TFIRdi8(t,d,i,imm,op) do {					\
	switch((t)) {							\
	case UINT8:   FRdi8(i8,(d),(i),(imm),op); break;		\
	case UINT16:  FRdi8(i16,(d),(i),(imm),op); break;		\
	case UINT32:  FRdi8(i32,(d),(i),(imm),op); break;		\
	case UINT64:  FRdi8(i64,(d),(i),(imm),op); break;		\
	case INT8:    FRdi8(i8,(d),(i),(imm),op); break;		\
	case INT16:   FRdi8(i16,(d),(i),(imm),op); break;		\
	case INT32:   FRdi8(i32,(d),(i),(imm),op); break;		\
	case INT64:   FRdi8(i64,(d),(i),(imm),op); break;		\
	default: break;							\
	}								\
    } while(0)

// ADD / SUB / MUL 
#define TFRdij(t,d,i,j,op) do {					\
	switch((t)) {						\
	case UINT8:   FRdij(u8,(d),(i),(j),op); break;		\
	case UINT16:  FRdij(u16,(d),(i),(j),op); break;		\
	case UINT32:  FRdij(u32,(d),(i),(j),op); break;		\
	case UINT64:  FRdij(u64,(d),(i),(j),op); break;		\
	case INT8:    FRdij(i8,(d),(i),(j),op); break;		\
	case INT16:   FRdij(i16,(d),(i),(j),op); break;		\
	case INT32:   FRdij(i32,(d),(i),(j),op); break;		\
	case INT64:   FRdij(i64,(d),(i),(j),op); break;		\
	case FLOAT8:  FRdij(f8,(d),(i),(j),op); break;		\
	case FLOAT16: FRdij(f16,(d),(i),(j),op); break;		\
	case FLOAT32: FRdij(f32,(d),(i),(j),op); break;		\
	case FLOAT64: FRdij(f64,(d),(i),(j),op); break;		\
	default: break;						\
	}							\
    } while(0)

// BNOT 
#define TFURdi(t,d,i,op) do {					\
	switch((t)) {						\
	case UINT8:   FRdi(u8,(d),(i),op); break;		\
	case UINT16:  FRdi(u16,(d),(i),op); break;		\
	case UINT32:  FRdi(u32,(d),(i),op); break;		\
	case UINT64:  FRdi(u64,(d),(i),op); break;		\
	case INT8:    FRdi(u8,(d),(i),op); break;		\
	case INT16:   FRdi(u16,(d),(i),op); break;		\
	case INT32:   FRdi(u32,(d),(i),op); break;		\
	case INT64:   FRdi(u64,(d),(i),op); break;		\
	case FLOAT16: FRdi(u16,(d),(i),op); break;		\
	case FLOAT32: FRdi(u32,(d),(i),op); break;		\
	case FLOAT64: FRdi(u64,(d),(i),op); break;		\
	default: break;						\
	}							\
    } while(0)

// BOR / BAND / BXOR
#define TFURdij(t,d,i,j,op) do {				\
    switch((t)) {						\
    case UINT8:   FRdij(u8,(d),(i),(j),op); break;		\
    case UINT16:  FRdij(u16,(d),(i),(j),op); break;		\
    case UINT32:  FRdij(u32,(d),(i),(j),op); break;		\
    case UINT64:  FRdij(u64,(d),(i),(j),op); break;		\
    case INT8:    FRdij(u8,(d),(i),(j),op); break;		\
    case INT16:   FRdij(u16,(d),(i),(j),op); break;		\
    case INT32:   FRdij(u32,(d),(i),(j),op); break;		\
    case INT64:   FRdij(u64,(d),(i),(j),op); break;		\
    case FLOAT16: FRdij(u16,(d),(i),(j),op); break;		\
    case FLOAT32: FRdij(u32,(d),(i),(j),op); break;		\
    case FLOAT64: FRdij(u64,(d),(i),(j),op); break;		\
    default: break;						\
    }								\
  } while(0)

// CMPLT / CMPLE / CMPEQ
#define TFIRdij(t,d,i,j,op) do {					\
	switch((t)) {							\
	case UINT8:   FFRdij(u8,i8,(d),(i),(j),op); break;		\
	case UINT16:  FFRdij(u16,i16,(d),(i),(j),op); break;		\
	case UINT32:  FFRdij(u32,i32,(d),(i),(j),op); break;		\
	case UINT64:  FFRdij(u64,i64,(d),(i),(j),op); break;		\
	case INT8:    FFRdij(i8,i8,(d),(i),(j),op); break;		\
	case INT16:   FFRdij(i16,i16,(d),(i),(j),op); break;		\
	case INT32:   FFRdij(i32,i32,(d),(i),(j),op); break;		\
	case INT64:   FFRdij(i64,i64,(d),(i),(j),op); break;		\
	case FLOAT16: FFRdij(f16,i16,(d),(i),(j),op); break;		\
	case FLOAT32: FFRdij(f32,i32,(d),(i),(j),op); break;		\
	case FLOAT64: FFRdij(f64,i64,(d),(i),(j),op); break;		\
	default: break;							\
	}								\
    } while(0)

// CMPxxI
#define srx_di8(t,d,i,imm,op) do {					\
	switch((t)) {							\
	case UINT8:   FFRdi8(u8,i8,(d),(i),((uint8_t)(imm)),op); break; \
	case UINT16:  FFRdi8(u16,i16,(d),(i),((uint16_t)(imm)),op); break; \
	case UINT32:  FFRdi8(u32,i32,(d),(i),((uint32_t)(imm)),op); break; \
	case UINT64:  FFRdi8(u64,i64,(d),(i),((uint64_t)(imm)),op); break; \
	case INT8:    FFRdi8(i8,i8,(d),(i),(imm),op); break;		\
	case INT16:   FFRdi8(i16,i16,(d),(i),(imm),op); break;		\
	case INT32:   FFRdi8(i32,i32,(d),(i),(imm),op); break;		\
	case INT64:   FFRdi8(i64,i64,(d),(i),(imm),op); break;		\
	case FLOAT16: FFRdi8(f16,i16,(d),(i),(imm),op); break;		\
	case FLOAT32: FFRdi8(f32,i32,(d),(i),(imm),op); break;		\
	case FLOAT64: FFRdi8(f64,i64,(d),(i),(imm),op); break;		\
	default: break;							\
	}								\
    } while(0)

#define KFVdimm12(fld,d,imm12,op) do {			\
	unsigned int k;					\
	for (k=0; k<VSIZE/sizeof(v[0].fld[0]);k++)	\
	    v[d].fld[k] = op(imm12);			\
    } while(0)

#define KFVdi8(fld,d,i,imm,op) do {			\
	unsigned int k;					\
	for (k=0; k<VSIZE/sizeof(v[0].fld[0]);k++)	\
	    v[d].fld[k] = op(v[i].fld[k],(imm));	\
    } while(0)

#define KFVd8i(fld,d,imm,i,op) do {			\
	unsigned int k;					\
	for (k=0; k<VSIZE/sizeof(v[0].fld[0]);k++)	\
	    v[d].fld[k] = op((imm),v[i].fld[k]);	\
    } while(0)

#define KFVdi(fld,d,i,op) do {				\
	unsigned int k;					\
	for (k=0; k<VSIZE/sizeof(v[0].fld[0]);k++)	\
	    v[d].fld[k] = op(v[i].fld[k]);		\
    } while(0)

#define KFVdij(fld,d,i,j,op) do {			\
	unsigned int k;					\
	for (k=0; k<VSIZE/sizeof(v[0].fld[0]);k++)	\
	    v[d].fld[k] = op(v[i].fld[k],v[j].fld[k]);	\
    } while(0)

#define KFFVdi(ifld,ofld,d,i,op) do {			\
	unsigned int k;					\
	for (k=0; k<VSIZE/sizeof(v[0].ofld[0]);k++)	\
	    v[d].ofld[k] = op(v[i].ifld[k]);		\
  } while(0)

#define KFFVdij(ifld,ofld,d,i,j,op) do {			\
	unsigned int k;						\
	for (k=0; k<VSIZE/sizeof(v[0].ofld[0]);k++)		\
	    v[d].ofld[k] = op(v[i].ifld[k],v[j].ifld[k]);	\
    } while(0)

#define KFFVdi8(ifld,ofld,d,i,imm,op) do {			\
	unsigned int k;						\
	for (k=0; k<VSIZE/sizeof(v[0].ofld[0]);k++)		\
	    v[d].ofld[k] = op((int)v[i].ifld[k],(imm));		\
    } while(0)

// vx - all types
// vi - integers
// vs - siged
// vu - unsiged
// vf - float
// svx - all types return signed integer (compare etc)
//
// VSLL/VSRL/VSRA
#define vi_dij(t,d,i,j,op) do {					\
    switch((t)) {							\
    case UINT8:   KFVdij(vu8,(d),(i),(j),op); break;			\
    case UINT16:  KFVdij(vu16,(d),(i),(j),op); break;			\
    case UINT32:  KFVdij(vu32,(d),(i),(j),op); break;			\
    case UINT64:  KFVdij(vu64,(d),(i),(j),op); break;			\
    case INT8:    KFVdij(vi8,(d),(i),(j),op); break;			\
    case INT16:   KFVdij(vi16,(d),(i),(j),op); break;			\
    case INT32:   KFVdij(vi32,(d),(i),(j),op); break;			\
    case INT64:   KFVdij(vi64,(d),(i),(j),op); break;			\
    default: break;							\
    }									\
    } while(0)

// VMOV/VNEG/
#define vx_di(t,d,i,op) do {					\
    switch((t)) {						\
    case UINT8:   KFVdi(vu8,(d),(i),op); break;			\
    case UINT16:  KFVdi(vu16,(d),(i),op); break;		\
    case UINT32:  KFVdi(vu32,(d),(i),op); break;		\
    case UINT64:  KFVdi(vu64,(d),(i),op); break;		\
    case INT8:    KFVdi(vi8,(d),(i),op); break;			\
    case INT16:   KFVdi(vi16,(d),(i),op); break;		\
    case INT32:   KFVdi(vi32,(d),(i),op); break;		\
    case INT64:   KFVdi(vi64,(d),(i),op); break;		\
    case FLOAT16: KFVdi(vf16,(d),(i),op); break;		\
    case FLOAT32: KFVdi(vf32,(d),(i),op); break;		\
    case FLOAT64: KFVdi(vf64,(d),(i),op); break;		\
    default: break;						\
    }								\
  } while(0)

// VADD/VSUB/VRSUB/VMUL
#define vx_dij(t,d,i,j,op) do {					\
    switch((t)) {						\
    case UINT8:   KFVdij(vu8,(d),(i),(j),op); break;		\
    case UINT16:  KFVdij(vu16,(d),(i),(j),op); break;		\
    case UINT32:  KFVdij(vu32,(d),(i),(j),op); break;		\
    case UINT64:  KFVdij(vu64,(d),(i),(j),op); break;		\
    case INT8:    KFVdij(vi8,(d),(i),(j),op); break;		\
    case INT16:   KFVdij(vi16,(d),(i),(j),op); break;		\
    case INT32:   KFVdij(vi32,(d),(i),(j),op); break;		\
    case INT64:   KFVdij(vi64,(d),(i),(j),op); break;		\
    case FLOAT16: KFVdij(vf16,(d),(i),(j),op); break;		\
    case FLOAT32: KFVdij(vf32,(d),(i),(j),op); break;		\
    case FLOAT64: KFVdij(vf64,(d),(i),(j),op); break;		\
    default: break;						\
    }								\
  } while(0)

// VMOVI
#define TKVdimm12(t,d,imm12,op) do {					\
	switch((t)) {							\
	case UINT8:   KFVdimm12(vu8,(d),(imm12),op); break;		\
	case UINT16:  KFVdimm12(vu16,(d),(imm12),op); break;		\
	case UINT32:  KFVdimm12(vu32,(d),(imm12),op); break;		\
	case UINT64:  KFVdimm12(vu64,(d),(imm12),op); break;		\
	case INT8:    KFVdimm12(vi8,(d),(imm12),op); break;		\
	case INT16:   KFVdimm12(vi16,(d),(imm12),op); break;		\
	case INT32:   KFVdimm12(vi32,(d),(imm12),op); break;		\
	case INT64:   KFVdimm12(vi64,(d),(imm12),op); break;		\
	case FLOAT32: KFVdimm12(vf32,(d),(imm12),op); break;		\
	case FLOAT64: KFVdimm12(vf64,(d),(imm12),op); break;		\
	default: break;							\
	}								\
    } while(0)



// VBANDI / VBORI / VBXORI / VSLLI
#define vi_di8(t,d,i,imm,op) do {					\
	switch((t)) {							\
	case UINT8:   KFVdi8(vu8,(d),(i),(imm),op); break;		\
	case UINT16:  KFVdi8(vu16,(d),(i),(imm),op); break;		\
	case UINT32:  KFVdi8(vu32,(d),(i),(imm),op); break;		\
	case UINT64:  KFVdi8(vu64,(d),(i),(imm),op); break;		\
	case INT8:    KFVdi8(vi8,(d),(i),(imm),op); break;		\
	case INT16:   KFVdi8(vi16,(d),(i),(imm),op); break;		\
	case INT32:   KFVdi8(vi32,(d),(i),(imm),op); break;		\
	case INT64:   KFVdi8(vi64,(d),(i),(imm),op); break;		\
	case FLOAT32: KFVdi8(vu32,(d),(i),(imm),op); break;		\
	case FLOAT64: KFVdi8(vu64,(d),(i),(imm),op); break;		\
	default: break;							\
	}								\
    } while(0)

// VADDI / VSUBI / VMULI 
#define vx_di8(t,d,i,imm,op) do {					\
	switch((t)) {							\
	case UINT8:   KFVdi8(vu8,(d),(i),(imm),op); break;		\
	case UINT16:  KFVdi8(vu16,(d),(i),(imm),op); break;		\
	case UINT32:  KFVdi8(vu32,(d),(i),(imm),op); break;		\
	case UINT64:  KFVdi8(vu64,(d),(i),(imm),op); break;		\
	case INT8:    KFVdi8(vi8,(d),(i),(imm),op); break;		\
	case INT16:   KFVdi8(vi16,(d),(i),(imm),op); break;		\
	case INT32:   KFVdi8(vi32,(d),(i),(imm),op); break;		\
	case INT64:   KFVdi8(vi64,(d),(i),(imm),op); break;		\
	case FLOAT32: KFVdi8(vf32,(d),(i),(imm),op); break;		\
	case FLOAT64: KFVdi8(vf64,(d),(i),(imm),op); break;		\
	default: break;							\
	}								\
    } while(0)

// VRSUBI
#define vx_d8i(t,d,imm,i,op) do {					\
	switch((t)) {							\
	case UINT8:   KFVd8i(vu8,(d),(imm),(i),op); break;		\
	case UINT16:  KFVd8i(vu16,(d),(imm),(i),op); break;		\
	case UINT32:  KFVd8i(vu32,(d),(imm),(i),op); break;		\
	case UINT64:  KFVd8i(vu64,(d),(imm),(i),op); break;		\
	case INT8:    KFVd8i(vi8,(d),(imm),(i),op); break;		\
	case INT16:   KFVd8i(vi16,(d),(imm),(i),op); break;		\
	case INT32:   KFVd8i(vi32,(d),(imm),(i),op); break;		\
	case INT64:   KFVd8i(vi64,(d),(imm),(i),op); break;		\
	case FLOAT32: KFVd8i(vf32,(d),(imm),(i),op); break;		\
	case FLOAT64: KFVd8i(vf64,(d),(imm),(i),op); break;		\
	default: break;							\
	}								\
    } while(0)

// VSRLI
#define TKUVdi8(t,d,i,imm,op) do { 				\
	switch((t)) {						\
	case UINT8:   KFVdi8(vu8,(d),(i),(imm),op); break;		\
	case UINT16:  KFVdi8(vu16,(d),(i),(imm),op); break;		\
	case UINT32:  KFVdi8(vu32,(d),(i),(imm),op); break;		\
	case UINT64:  KFVdi8(vu64,(d),(i),(imm),op); break;		\
	case INT8:    KFVdi8(vu8,(d),(i),(imm),op); break;		\
	case INT16:   KFVdi8(vu16,(d),(i),(imm),op); break;		\
	case INT32:   KFVdi8(vu32,(d),(i),(imm),op); break;		\
	case INT64:   KFVdi8(vu64,(d),(i),(imm),op); break;		\
	default: break;							\
	}								\
    } while(0)

// VSRAI
#define TKIVdi8(t,d,i,imm,op) do { 				\
	switch((t)) {						\
	case UINT8:   KFVdi8(vi8,(d),(i),(imm),op); break;		\
	case UINT16:  KFVdi8(vi16,(d),(i),(imm),op); break;		\
	case UINT32:  KFVdi8(vi32,(d),(i),(imm),op); break;		\
	case UINT64:  KFVdi8(vi64,(d),(i),(imm),op); break;		\
	case INT8:    KFVdi8(vi8,(d),(i),(imm),op); break;		\
	case INT16:   KFVdi8(vi16,(d),(i),(imm),op); break;		\
	case INT32:   KFVdi8(vi32,(d),(i),(imm),op); break;		\
	case INT64:   KFVdi8(vi64,(d),(i),(imm),op); break;		\
	default: break;							\
	}								\
    } while(0)

// VCMPx
#define svx_dij(t,d,i,j,op) do {				\
    switch((t)) {						\
    case UINT8:   KFFVdij(vu8,vi8,(d),(i),(j),op); break;	\
    case UINT16:  KFFVdij(vu16,vi16,(d),(i),(j),op); break;	\
    case UINT32:  KFFVdij(vu32,vi32,(d),(i),(j),op); break;	\
    case UINT64:  KFFVdij(vu64,vi64,(d),(i),(j),op); break;	\
    case INT8:    KFFVdij(vi8,vi8,(d),(i),(j),op); break;	\
    case INT16:   KFFVdij(vi16,vi16,(d),(i),(j),op); break;	\
    case INT32:   KFFVdij(vi32,vi32,(d),(i),(j),op); break;	\
    case INT64:   KFFVdij(vi64,vi64,(d),(i),(j),op); break;	\
    case FLOAT16: KFFVdij(vf16,vi16,(d),(i),(j),op); break;	\
    case FLOAT32: KFFVdij(vf32,vi32,(d),(i),(j),op); break;	\
    case FLOAT64: KFFVdij(vf64,vi64,(d),(i),(j),op); break;	\
    default: break;						\
    }								\
  } while(0)

// VCMPxxI
#define svx_di8(t,d,i,imm,op) do {				\
    switch((t)) {						\
    case UINT8:   KFFVdi8(vu8,vi8,(d),(i),(imm),op); break;	\
    case UINT16:  KFFVdi8(vu16,vi16,(d),(i),(imm),op); break;	\
    case UINT32:  KFFVdi8(vu32,vi32,(d),(i),(imm),op); break;	\
    case UINT64:  KFFVdi8(vu64,vi64,(d),(i),(imm),op); break;	\
    case INT8:    KFFVdi8(vi8,vi8,(d),(i),(imm),op); break;	\
    case INT16:   KFFVdi8(vi16,vi16,(d),(i),(imm),op); break;	\
    case INT32:   KFFVdi8(vi32,vi32,(d),(i),(imm),op); break;	\
    case INT64:   KFFVdi8(vi64,vi64,(d),(i),(imm),op); break;	\
    case FLOAT16: KFFVdi8(vf16,vi16,(d),(i),(imm),op); break;	\
    case FLOAT32: KFFVdi8(vf32,vi32,(d),(i),(imm),op); break;	\
    case FLOAT64: KFFVdi8(vf64,vi64,(d),(i),(imm),op); break;	\
    default: break;						\
    }								\
  } while(0)

extern unary_op_t fun_neg_ops[];
extern unary_op_t fun_reciprocal_ops[];

extern unary_vop_t vfun_neg_ops[];
extern unary_vop_t vfun_reciprocal_ops[];

extern binary_op_t fun_add_ops[];
extern binary_op_t fun_sub_ops[];
extern binary_op_t fun_times_ops[];

extern binary_op_t fun_lt_ops[];
extern binary_op_t fun_lte_ops[];
extern binary_op_t fun_gt_ops[];
extern binary_op_t fun_gte_ops[];
extern binary_op_t fun_eq_ops[];
extern binary_op_t fun_ne_ops[];

extern binary_vop_t vfun_add_ops[];
extern binary_vop_t vfun_sub_ops[];
extern binary_vop_t vfun_times_ops[];

extern binary_vop_t vfun_lt_ops[];
extern binary_vop_t vfun_lte_ops[];
extern binary_vop_t vfun_gt_ops[];
extern binary_vop_t vfun_gte_ops[];
extern binary_vop_t vfun_eq_ops[];
extern binary_vop_t vfun_ne_ops[];


static void set_imm(matrix_type_t t, scalar0_t* vp, int8_t val)
{
    switch(t) {
    case UINT8:   vp->u8 = val; break;
    case INT8:    vp->i8 = val; break;
    case UINT16:  vp->u16 = val; break;
    case INT16:   vp->i16 = val; break;
    case UINT32:  vp->u32 = val; break;
    case INT32:   vp->i32 = val; break;
    case UINT64:  vp->u64 = val; break;
    case INT64:   vp->i64 = val; break;
    case FLOAT32: vp->f32 = val; break;
    case FLOAT64: vp->f64 = val; break;
    default: break;
    }
}

// splat data into dst vector
static void vset_imm(matrix_type_t t, vscalar0_t* vp, int8_t val)
{
    switch(t) {
    case INT8: {
	int8_t iv = val;
	vint8_t v = vint8_t_const(iv);
	vp->wi8 = v;
	break;
    }
    case INT16: {
	int16_t iv = val;
	vint16_t v = vint16_t_const(iv);
	vp->wi16 = v;
	break;
    }
    case INT32: {
	int32_t iv = val;
	vint32_t v = vint32_t_const(iv);
	vp->wi32 = v;
	break;
    }
    case INT64: {
	int64_t iv = val;
	vint64_t v = vint64_t_const(iv);
	vp->wi64 = v;
	break;
    }
    case UINT8: {
	uint8_t uv = val;
	vuint8_t v = vuint8_t_const(uv);
	vp->wu8 = v;
	break;
    }
    case UINT16: {
	uint16_t uv = val;
	vuint16_t v = vuint16_t_const(uv);
	vp->wu16 = v;
	break;
    }
    case UINT32: {
	uint32_t uv = val;
	vuint32_t v = vuint32_t_const(uv);
	vp->wu32 = v;
	break;
    }
    case UINT64: {
	uint64_t uv = val;
	vuint64_t v = vuint64_t_const(uv);
	vp->wu64 = v;
	break;
    }
    case FLOAT8: {
	float8_t fv = val;
	vfloat8_t v = vfloat8_t_const(fv);
	vp->wf8 = v;
	break;
    }		
    case FLOAT16: {
	float16_t fv = val;
	vfloat16_t v = vfloat16_t_const(fv);
	vp->wf16 = v;
	break;
    }	
    case FLOAT32: {
	float32_t fv = val;
	vfloat32_t v = vfloat32_t_const(fv);
	vp->wf32 = v;
	break;
    }
    case FLOAT64: {
	float64_t fv = val;
	vfloat64_t v = vfloat64_t_const(fv);
	vp->wf64 = v; 
	break;
    }
    default:
	break;
    }
}

static void emu_mov(uint8_t type, scalar0_t r[16], int d, int i)
{
    TFRdi(type,d,i,op_nop);
}

static void emu_movi(uint8_t type, scalar0_t r[16], int d, int16_t imm12)
{
    TFRdimm12(type,d,imm12,op_nop);
}

static void emu_vmov(uint8_t type, vscalar0_t v[16], int d, int i)
{
    vx_di(type,d,i,op_nop);
}

static void emu_vmovi(uint8_t type, vscalar0_t v[16], int d, int imm12)
{
    TKVdimm12(type,d,imm12,op_nop);
}

static void emu_inv(uint8_t type, scalar0_t r[16], int i, int d)
{
    switch(type) {
    case FLOAT16: break;
    case FLOAT32: FRdi(f32,d,i,op_inv); break;
    case FLOAT64: FRdi(f64,d,i,op_inv); break;
    default: break;
    }
}

static void emu_vinv(uint8_t type, vscalar0_t v[16], int d, int i)
{
    switch(type) {
    case FLOAT16: break;
    case FLOAT32: KFVdi(vf32,d,i,op_inv); break;
    case FLOAT64: KFVdi(vf64,d,i,op_inv); break;
    default: break;
    }
}

static void emu_neg(uint8_t t, scalar0_t r[16], int d, int i)
{
    // TFRdi(t,d,i,op_neg);
    (*fun_neg_ops[t])(&r[i],&r[d]);
}

static void emu_vneg(uint8_t t, vscalar0_t v[16], int d, int i)
{
#ifdef USE_VECTOR
    (*vfun_neg_ops[t])(&v[i],&v[d]);
#else
    vx_di(t,d,i,op_neg);
#endif
}


static void emu_bnot(uint8_t type, scalar0_t r[16], int d, int i)
{
    TFURdi(type,d,i,op_bnot);
}

static void emu_vbnot(uint8_t type, vscalar0_t v[16], int d, int i)
{
    (void) type;
    KFFVdi(vu64,vu64,d,i,op_bnot);
}

static void emu_add(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFRdij(t,d,i,j,op_add);
    (*fun_add_ops[t])(&r[i],&r[j],&r[d]);
}

static void emu_addi(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // TFRdi8(type,d,i,imm,op_add);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_add_ops[t])(&r[i],&val,&r[d]);    
}

static void emu_vadd(uint8_t t, vscalar0_t v[16], int d, int i, int j)
{
#ifdef USE_VECTOR
    (*vfun_add_ops[t])(&v[i],&v[j],&v[d]);
#else
    vx_dij(t,d,i,j,op_add);
#endif
}

static void emu_vaddi(uint8_t t, vscalar0_t v[16], int d, int i, int8_t imm)
{
#ifdef USE_VECTOR
    vscalar0_t val;
    vset_imm(t, &val, imm);    
    (*vfun_add_ops[t])(&v[i],&val,&v[d]);
#else
    vx_di8(type,d,i,imm,op_add);    
#endif
}


static void emu_sub(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFRdij(t,d,i,j,op_sub);
    (*fun_sub_ops[t])(&r[i],&r[j],&r[d]);    
}

static void emu_subi(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // TFRdi8(t,d,i,imm,op_sub);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_sub_ops[t])(&r[i],&val,&r[d]);
}

static void emu_vsub(uint8_t t, vscalar0_t v[16], int d, int i, int j)
{
#ifdef USE_VECTOR
    (*vfun_sub_ops[t])(&v[i],&v[j],&v[d]);
#else
    vx_dij(t,d,i,j,op_sub);    
#endif    

}

static void emu_vsubi(uint8_t t, vscalar0_t v[16], int d, int i, int8_t imm)
{
#ifdef USE_VECTOR
    vscalar0_t val;
    vset_imm(t, &val, imm);
    (*vfun_sub_ops[t])(&v[i],&val,&v[d]);
#else    
    vx_di8(t,d,i,imm,op_sub);
#endif
}

// Reverse subtract

static void emu_rsub(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFRdij(t,d,j,i,op_sub);
    (*fun_sub_ops[t])(&r[j],&r[i],&r[d]);        
}

static void emu_rsubi(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // TFRd8i(t,d,imm,i,op_sub);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_sub_ops[t])(&val,&r[i],&r[d]);    
}

static void emu_vrsub(uint8_t t, vscalar0_t v[16], int d, int i, int j)
{
#ifdef USE_VECTOR
    (*vfun_sub_ops[t])(&v[j],&v[i],&v[d]);
#else
    vx_dij(t,d,j,i,op_sub);    
#endif        
}

static void emu_vrsubi(uint8_t t, vscalar0_t v[16], int d, int i, int8_t imm)
{
#ifdef USE_VECTOR
    vscalar0_t val;
    vset_imm(t, &val, imm);
    (*vfun_sub_ops[t])(&val,&v[i],&v[d]);
#else
    vx_d8i(t,d,imm,i,op_sub);    
#endif    
}

static void emu_mul(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFRdij(t,d,i,j,op_mul);
    (*fun_times_ops[t])(&r[i],&r[j],&r[d]);
}

static void emu_muli(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // TFRdi8(t,d,i,imm,op_mul);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_times_ops[t])(&r[i],&val,&r[d]);        
}

static void emu_vmul(uint8_t t, vscalar0_t v[16], int d, int i, int j)
{
#ifdef USE_VECTOR
    (*vfun_times_ops[t])(&v[i],&v[j],&v[d]);
#else
    vx_dij(t,d,i,j,op_mul); 
#endif    

}

static void emu_vmuli(uint8_t t, vscalar0_t v[16], int d, int i, int8_t imm)
{
#ifdef USE_VECTOR
    vscalar0_t val;
    vset_imm(t, &val, imm);    
    (*vfun_times_ops[t])(&v[i],&val,&v[d]);
#else
    vx_di8(t,d,i,imm,op_mul);     
#endif    

}

static void emu_sll(uint8_t type, scalar0_t r[16], int d, int i, int j)
{
    TUFURdij(type,d,i,j,op_sll);
}

static void emu_slli(uint8_t type, scalar0_t r[16], int d, int i, int8_t imm)
{
    TFIRdi8(type,d,i,imm,op_sll);
    // TFRdi8(type,d,i,imm,op_sll);
}

static void emu_vsll(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    vi_dij(type,d,i,j,op_sll); 
}

static void emu_vslli(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{
    vi_di8(type,d,i,imm,op_sll);    
}

static void emu_srl(uint8_t type, scalar0_t r[16], int d, int i, int j)
{
    TUFURdij(type,d,i,j,op_srl);   
}

static void emu_srli(uint8_t type, scalar0_t r[16], int d, int i, int8_t imm)
{
    TFURdi8(type,d,i,imm,op_srl);
}

static void emu_vsrl(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    vi_dij(type,d,i,j,op_srl); 
}

static void emu_vsrli(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{
    TKUVdi8(type,d,i,imm,op_srl);
}

static void emu_sra(uint8_t type, scalar0_t r[16], int d, int i, int j)
{    
    TIFIRdij(type,d,i,j,op_sra);
}

static void emu_srai(uint8_t type, scalar0_t r[16], int d, int i, int8_t imm)
{
    TFIRdi8(type,d,i,imm,op_sra);
}

static void emu_vsra(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    vi_dij(type,d,i,j,op_sra);     
}

static void emu_vsrai(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{
    TKIVdi8(type,d,i,imm,op_sra);
}

static void emu_bor(uint8_t type, scalar0_t r[16], int d, int i, int j)
{
    TFURdij(type,d,i,j,op_bor);
}


static void emu_band(uint8_t type, scalar0_t r[16], int d, int i, int j)
{
    TFURdij(type,d,i,j,op_band);
}

static void emu_bandi(uint8_t type, scalar0_t r[16], int d, int i, int8_t imm)
{
    TFRdi8(type,d,i,imm,op_band);
}

static void emu_vband(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    (void) type;
    KFFVdij(vu64,vu64,d,i,j,op_band);    
}

static void emu_vbandi(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{
    vi_di8(type,d,i,imm,op_band);    
}

static void emu_bori(uint8_t type, scalar0_t r[16], int d, int i, int8_t imm)
{
    TFRdi8(type,d,i,imm,op_bor);
}

static void emu_vbor(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    (void) type;
    KFFVdij(vu64,vu64,d,i,j,op_bor);
}

static void emu_vbori(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{
    vi_di8(type,d,i,imm,op_bor);    
}

static void emu_bxor(uint8_t type, scalar0_t r[16], int d, int i, int j)
{
    TFURdij(type,d,i,j,op_bxor);
}

static void emu_bxori(uint8_t type, scalar0_t r[16], int d, int i, int8_t imm)
{
    TFRdi8(type,d,i,imm,op_bxor);
}

static void emu_vbxor(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    (void) type;
    KFFVdij(vu64,vu64,d,i,j,op_bxor);
}

static void emu_vbxori(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{
    vi_di8(type,d,i,imm,op_bxor);    
}

static void emu_cmplt(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFIRdij(t,d,i,j,op_cmplt);
    (*fun_lt_ops[t])(&r[i],&r[j],&r[d]);
}

static void emu_cmplti(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // srx_di8(t,d,i,imm,op_cmplt);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_lt_ops[t])(&r[i],&val,&r[d]);
}

static void emu_vcmplt(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{    
    svx_dij(type,d,i,j,op_cmplt); 
}

static void emu_vcmplti(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{    
    svx_di8(type,d,i,imm,op_cmplt); 
}

static void emu_cmple(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFIRdij(t,d,i,j,op_cmple);
    (*fun_lte_ops[t])(&r[i],&r[j],&r[d]);    
}

static void emu_cmplei(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // srx_di8(type,d,i,imm,op_cmple);    
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_lte_ops[t])(&r[i],&val,&r[d]);
}

static void emu_vcmple(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    svx_dij(type,d,i,j,op_cmple); 
}

static void emu_vcmplei(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{    
    svx_di8(type,d,i,imm,op_cmple); 
}

static void emu_cmpeq(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFIRdij(t,d,i,j,op_cmpeq);
    (*fun_eq_ops[t])(&r[i],&r[j],&r[d]);        
}

static void emu_cmpeqi(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // srx_di8(t,d,i,imm,op_cmpeq);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_eq_ops[t])(&r[i],&val,&r[d]);
}

static void emu_vcmpeq(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    svx_dij(type,d,i,j,op_cmpeq); 
}

static void emu_vcmpeqi(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{    
    svx_di8(type,d,i,imm,op_cmpeq); 
}

static void emu_cmpgt(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFIRdij(t,d,i,j,op_cmpgt);
    (*fun_gt_ops[t])(&r[i],&r[j],&r[d]);        
}

static void emu_cmpgti(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // srx_di8(t,d,i,imm,op_cmpgt);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_gt_ops[t])(&r[i],&val,&r[d]);    
}

static void emu_vcmpgt(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{    
    svx_dij(type,d,i,j,op_cmpgt); 
}

static void emu_vcmpgti(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{    
    svx_di8(type,d,i,imm,op_cmpgt); 
}

static void emu_cmpge(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFIRdij(t,d,i,j,op_cmpge);
    (*fun_gte_ops[t])(&r[i],&r[j],&r[d]);            
}

static void emu_cmpgei(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // srx_di8(t,d,i,imm,op_cmpge);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_gte_ops[t])(&r[i],&val,&r[d]);    
}

static void emu_vcmpge(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    svx_dij(type,d,i,j,op_cmpge); 
}

static void emu_vcmpgei(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{    
    svx_di8(type,d,i,imm,op_cmpge); 
}

static void emu_cmpne(uint8_t t, scalar0_t r[16], int d, int i, int j)
{
    // TFIRdij(t,d,i,j,op_cmpne);
    (*fun_ne_ops[t])(&r[i],&r[j],&r[d]);
}

static void emu_cmpnei(uint8_t t, scalar0_t r[16], int d, int i, int8_t imm)
{
    // srx_di8(t,d,i,imm,op_cmpne);
    scalar0_t val;
    set_imm(t, &val, imm);
    (*fun_ne_ops[t])(&r[i],&val,&r[d]);    
}

static void emu_vcmpne(uint8_t type, vscalar0_t v[16], int d, int i, int j)
{
    svx_dij(type,d,i,j,op_cmpne); 
}

static void emu_vcmpnei(uint8_t type, vscalar0_t v[16], int d, int i, int8_t imm)
{    
    svx_di8(type,d,i,imm,op_cmpne); 
}


static int eval_cond(matrix_type_t t, scalar0_t v)
{
    switch(t) {
    case UINT8:  return v.u8;
    case INT8:   return v.i8;
    case UINT16: return v.u16;
    case INT16:  return v.i16;
    case UINT32: return v.u32;
    case INT32:  return v.i32;
    case UINT64: return v.u64;
    case INT64:  return v.i64;
    case FLOAT32: return v.i32;
    case FLOAT64: return v.i64;
    default: return 0;
    }
}

void eval_prog(instr_t* prog, int use_vector,
	       void* arg[], matrix_type_t typ[],
	       uint8_t mem[])
{
    scalar0_t r[16];
#ifdef USE_VECTOR
    vscalar0_t v[16];
#else
    scalar0_t v[16];
#endif
    matrix_type_t t;
    unsigned op;
    int ri, rj, rd;
    int pc = 0;

next:
    op = prog[pc].op;
    t  = prog[pc].type;
    ri = prog[pc].ri;
    rj = prog[pc].rj;
    rd = prog[pc].rd;

    switch(t & 0xf0) {
    case 0x00: break;
    case 0x20: t = typ[t & 0xf]; break;
    default: break;
    }

    if (!use_vector)
	op &= ~OP_VEC;

    switch(op) {
    case OP_NOP:  break;
    case OP_LD:
	memcpy(&r[rd],arg[ri],get_scalar_size(t));
	break;	
    case OP_LDI:
	emu_movi(t, r, rd, prog[pc].imm12);
	break;
    case OP_LDM:
	memcpy(&r[rd],&mem[ri*get_scalar_size(t)],
	       get_scalar_size(t));
	break;
    case OP_LDX:
	memcpy(&r[rd],&mem[r[ri].u32*get_scalar_size(t)],
	       get_scalar_size(t));
	break;
    case OP_LDY:
	memcpy(&r[rd],r[ri].ptr,get_scalar_size(t));
	break;
	
    case OP_VLD:
	memcpy(&v[rd],arg[ri],sizeof(vector_t));
	break;
    case OP_VLDY:
	memcpy(&v[rd],r[ri].ptr,sizeof(vector_t));
	break;	
	
    case OP_VLDI:
	emu_vmovi(t, v, rd, prog[pc].imm12);
	break;
	
    case OP_ST:
	memcpy(arg[ri], &r[rd], get_scalar_size(t));
	break;
    case OP_STM:
	memcpy(&mem[ri*get_scalar_size(t)], &r[rd],
	       get_scalar_size(t));
	break;
    case OP_STX:
	memcpy(&mem[r[ri].u32*get_scalar_size(t)], &r[rd],
	       get_scalar_size(t));
	break;
    case OP_STY:
	memcpy(r[ri].ptr, &r[rd], get_scalar_size(t));
	break;	
	
    case OP_VST:
	memcpy(arg[ri],&v[rd],sizeof(vector_t));
	break;
    case OP_VSTY:
	memcpy(r[ri].ptr,&v[rd],sizeof(vector_t));
	break;	
    case OP_VSTM:
	memcpy(&mem[ri*sizeof(vector_t)],&v[rd],sizeof(vector_t));
	break;
    case OP_VSTX: // FIXME: check that index register is ri! not vi
	memcpy(&mem[r[ri].u32*sizeof(vector_t)],&v[rd],sizeof(vector_t));
	break;		

    case OP_MOV: emu_mov(t, r, rd, ri); break;
    case OP_VMOV: emu_vmov(t, v, rd, ri); break;	
	
    case OP_NEG:  emu_neg(t, r, rd, ri); break;
    case OP_VNEG: emu_vneg(t, v, rd, ri); break;

    case OP_BNOT: emu_bnot(t, r, rd, ri); break;
    case OP_VBNOT: emu_vbnot(t, v, rd, ri); break;

    case OP_INV:  emu_inv(t, r, rd, ri); break;	
    case OP_VINV: emu_vinv(t, v, rd, ri); break;			

    case OP_ADD: emu_add(t, r, rd, ri, rj); break;
    case OP_ADDI: emu_addi(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VADD: emu_vadd(t, v, rd, ri, rj); break;
    case OP_VADDI: emu_vaddi(t, v, rd, ri, prog[pc].imm8); break;

    case OP_SUB: emu_sub(t, r, rd, ri, rj); break;
    case OP_SUBI: emu_subi(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VSUB: emu_vsub(t, v, rd, ri, rj); break;
    case OP_VSUBI: emu_vsubi(t, v, rd, ri, prog[pc].imm8); break;

    case OP_RSUB: emu_rsub(t, r, rd, ri, rj); break;
    case OP_RSUBI: emu_rsubi(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VRSUB: emu_vrsub(t, v, rd, ri, rj); break;
    case OP_VRSUBI: emu_vrsubi(t, v, rd, ri, prog[pc].imm8); break;	
	
    case OP_MUL: emu_mul(t, r, rd, ri, rj); break;
    case OP_MULI: emu_muli(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VMUL: emu_vmul(t, v, rd, ri, rj); break;
    case OP_VMULI: emu_vmuli(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_SLL: emu_sll(t, r, rd, ri, rj); break;
    case OP_SLLI: emu_slli(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VSLL: emu_vsll(t, v, rd, ri, rj); break;
    case OP_VSLLI: emu_vslli(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_SRL: emu_srl(t, r, rd, ri, rj); break;
    case OP_SRLI: emu_srli(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VSRL: emu_vsrl(t, v, rd, ri, rj); break;	
    case OP_VSRLI: emu_vsrli(t, v, rd, ri, prog[pc].imm8); break;		

    case OP_SRA: emu_sra(t, r, rd, ri, rj); break;
    case OP_SRAI: emu_srai(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VSRA: emu_vsra(t, v, rd, ri, rj); break;	
    case OP_VSRAI: emu_vsrai(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_BOR: emu_bor(t, r, rd, ri, rj); break;
    case OP_BORI: emu_bori(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VBOR: emu_vbor(t, v, rd, ri, rj); break;
    case OP_VBORI: emu_vbori(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_BAND: emu_band(t, r, rd, ri, rj); break;
    case OP_BANDI: emu_bandi(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VBAND: emu_vband(t, v, rd, ri, rj); break;
    case OP_VBANDI: emu_vbandi(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_BXOR: emu_bxor(t, r, rd, ri, rj); break;
    case OP_BXORI: emu_bxori(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VBXOR: emu_vbxor(t, v, rd, ri, rj); break;
    case OP_VBXORI: emu_vbxori(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_CMPLT: emu_cmplt(t, r, rd, ri, rj); break;
    case OP_CMPLTI: emu_cmplti(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VCMPLT: emu_vcmplt(t, v, rd, ri, rj); break;
    case OP_VCMPLTI: emu_vcmplti(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_CMPLE: emu_cmple(t, r, rd, ri, rj); break;
    case OP_CMPLEI: emu_cmplei(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VCMPLE: emu_vcmple(t, v, rd, ri, rj); break;
    case OP_VCMPLEI: emu_vcmplei(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_CMPEQ: emu_cmpeq(t, r, rd, ri, rj); break;
    case OP_CMPEQI: emu_cmpeqi(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VCMPEQ: emu_vcmpeq(t, v, rd, ri, rj); break;
    case OP_VCMPEQI: emu_vcmpeqi(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_CMPGT: emu_cmpgt(t, r, rd, ri, rj); break;
    case OP_CMPGTI: emu_cmpgti(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VCMPGT: emu_vcmpgt(t, v, rd, ri, rj); break;
    case OP_VCMPGTI: emu_vcmpgti(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_CMPGE: emu_cmpge(t, r, rd, ri, rj); break;
    case OP_CMPGEI: emu_cmpgei(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VCMPGE: emu_vcmpge(t, v, rd, ri, rj); break;
    case OP_VCMPGEI: emu_vcmpgei(t, v, rd, ri, prog[pc].imm8); break;
	
    case OP_CMPNE: emu_cmpne(t, r, rd, ri, rj); break;
    case OP_CMPNEI: emu_cmpnei(t, r, rd, ri, prog[pc].imm8); break;
    case OP_VCMPNE: emu_vcmpne(t, v, rd, ri, rj); break;
    case OP_VCMPNEI: emu_vcmpnei(t, v, rd, ri, prog[pc].imm8); break;

    case OP_JMP:
	pc = (pc+1) + prog[pc].imm12;
	goto next;
	
    case OP_JNZ:
	if (eval_cond(t, r[rd])) {
	    pc = (pc+1) + prog[pc].imm12;
	    goto next;
	}
	break;
    case OP_JZ:
	if (!eval_cond(t, r[rd])) {
	    pc = (pc+1) + prog[pc].imm12;
	    goto next;
	}
	break;

    case OP_RET: return;
    case OP_VRET: return;
	
    default:
	fprintf(stdout, "op %s not implemented\r\n",
		asm_opname(op));
	break;	
    }
    pc++;
    goto next;
}
