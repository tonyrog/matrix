#ifndef __MATRIX_KERNEL_H__
#define __MATRIX_KERNEL_H__

#define OP_VEC   0x80  // vector version of operation
#define OP_IMM   0x40  // Rj is replaced with imm8 / imm12 (mov)
#define OP_BIN   0x20  // binary operation / else unary
#define OP_MASK  0x3F  // BIN+1..31

#define    OP_NOP    0
#define    OP_VNOP   (OP_NOP|OP_VEC)

#define    OP_RET    1
#define    OP_VRET   (OP_RET|OP_VEC)

#define    OP_MOV    2
#define    OP_VMOV   (OP_MOV|OP_VEC)

#define    OP_NEG    3
#define    OP_VNEG   (OP_NEG|OP_VEC)

#define    OP_BNOT   4
#define    OP_VBNOT  (OP_BNOT|OP_VEC)

#define    OP_INV    5
#define    OP_VINV   (OP_INV|OP_VEC)

#define    OP_LD     6                 // ld rd, in(i)
#define    OP_LDI    (OP_LD|OP_IMM)    // ld rd, imm12

#define    OP_VLD    (OP_LD|OP_VEC)    // ld vd, in(i)
#define    OP_VLDI   (OP_VLD|OP_IMM)   // vld rd, imm12

#define    OP_LDM    7                 // ldm rd, mem[i]
#define    OP_VLDM   (OP_LDM|OP_VEC)   // ldm vd, mem[i]

#define    OP_LDX    8                 // ldx rd, mem[ri]
#define    OP_VLDX   (OP_LDX|OP_VEC)   // ldx vd, mem[ri]

#define    OP_LDY    9                 // ldy rd, [ri]
#define    OP_VLDY   (OP_LDY|OP_VEC)   // ldy vd, [ri]

#define    OP_STM    10                // stm rd, mem[i]
#define    OP_VSTM   (OP_STM|OP_VEC)   // stm vd, mem(i)

#define    OP_ST     11                // st rd, out(i)
#define    OP_VST    (OP_ST|OP_VEC)    // st rd, out(i)

#define    OP_STX    12                // stx rd, mem[ri]
#define    OP_VSTX    (OP_STX|OP_VEC)  // stx vd, mem[ri]

#define    OP_STY    13                // sty rd, [ri]
#define    OP_VSTY   (OP_STY|OP_VEC)   // sty vd, [ri]

#define    OP_JMP    (14|OP_IMM)   // imm12 (relative)
#define    OP_JNZ    (15|OP_IMM)   // imm12 (relative)
#define    OP_JZ     (16|OP_IMM)   // imm12 (relative)

#define    OP_ADD   (OP_BIN|1)
#define    OP_VADD  (OP_ADD|OP_VEC)
#define    OP_ADDI  (OP_ADD|OP_IMM)
#define    OP_VADDI (OP_VADD|OP_IMM)

#define    OP_SUB   (OP_BIN|2)
#define    OP_VSUB  (OP_SUB|OP_VEC)
#define    OP_SUBI  (OP_SUB|OP_IMM)
#define    OP_VSUBI (OP_VSUB|OP_IMM)

#define    OP_MUL   (OP_BIN|3)
#define    OP_VMUL  (OP_MUL|OP_VEC)
#define    OP_MULI  (OP_MUL|OP_IMM)
#define    OP_VMULI (OP_VMUL|OP_IMM)

#define    OP_SLL   (OP_BIN|4)   
#define    OP_VSLL  (OP_SLL|OP_VEC)
#define    OP_SLLI  (OP_SLL|OP_IMM)   
#define    OP_VSLLI (OP_VSLL|OP_IMM)

#define    OP_SRL   (OP_BIN|5)   
#define    OP_VSRL  (OP_SRL|OP_VEC)
#define    OP_SRLI  (OP_SRL|OP_IMM)   
#define    OP_VSRLI (OP_VSRL|OP_IMM)

#define    OP_SRA   (OP_BIN|6)
#define    OP_VSRA  (OP_SRA|OP_VEC)
#define    OP_SRAI  (OP_SRA|OP_IMM)   
#define    OP_VSRAI (OP_VSRA|OP_IMM)

#define    OP_BAND  (OP_BIN|7)
#define    OP_VBAND (OP_BAND|OP_VEC)
#define    OP_BANDI (OP_BAND|OP_IMM)   
#define    OP_VBANDI (OP_VBAND|OP_IMM)

#define    OP_BOR   (OP_BIN|8)   
#define    OP_VBOR  (OP_BOR|OP_VEC)
#define    OP_BORI  (OP_BOR|OP_IMM)   
#define    OP_VBORI (OP_VBOR|OP_IMM)

#define    OP_BXOR  (OP_BIN|9)
#define    OP_VBXOR (OP_BXOR|OP_VEC)
#define    OP_BXORI  (OP_BXOR|OP_IMM)   
#define    OP_VBXORI (OP_VBXOR|OP_IMM)

#define    OP_CMPLT (OP_BIN|10)
#define    OP_VCMPLT (OP_CMPLT|OP_VEC)
#define    OP_CMPLTI (OP_CMPLT|OP_IMM)   
#define    OP_VCMPLTI (OP_VCMPLT|OP_IMM)

#define    OP_CMPLE (OP_BIN|11)
#define    OP_VCMPLE (OP_CMPLE|OP_VEC)
#define    OP_CMPLEI (OP_CMPLE|OP_IMM)   
#define    OP_VCMPLEI (OP_VCMPLE|OP_IMM)

#define    OP_CMPEQ (OP_BIN|12)
#define    OP_VCMPEQ (OP_CMPEQ|OP_VEC)
#define    OP_CMPEQI (OP_CMPEQ|OP_IMM)   
#define    OP_VCMPEQI (OP_VCMPEQ|OP_IMM)

#define    OP_CMPGT (OP_BIN|13)
#define    OP_VCMPGT (OP_CMPGT|OP_VEC)
#define    OP_CMPGTI (OP_CMPGT|OP_IMM)   
#define    OP_VCMPGTI (OP_VCMPGT|OP_IMM)

#define    OP_CMPGE (OP_BIN|14)
#define    OP_VCMPGE (OP_CMPGE|OP_VEC)
#define    OP_CMPGEI (OP_CMPGE|OP_IMM)   
#define    OP_VCMPGEI (OP_VCMPGE|OP_IMM)

#define    OP_CMPNE (OP_BIN|15)
#define    OP_VCMPNE (OP_CMPNE|OP_VEC)
#define    OP_CMPNEI (OP_CMPNE|OP_IMM)   
#define    OP_VCMPNEI (OP_VCMPNE|OP_IMM)

// Reverse Subtract
#define    OP_RSUB   (OP_BIN|16)
#define    OP_VRSUB  (OP_RSUB|OP_VEC)
#define    OP_RSUBI   (OP_RSUB|OP_IMM)
#define    OP_VRSUBI  (OP_VRSUB|OP_IMM)

// base_type: 0 => UINT
// base_type: 1 => INT
// base_type: 2 => FLOAT01 (?use me)
// base_type: 3 => FLOAT

// index = 0 (plain type)
// index = 1 ityp(i)
// index = 2 ityp(o)

typedef struct {
    unsigned op:8;   // BIN|VEC|IMM <op>
    unsigned type:8; // type <<index:3,base_exp_size:3,base_type:2>>
    unsigned rd:4;   // dst  r<d> | v<d> (return, cond jump)
    union {
	struct {
	    unsigned ri:4;   // src1 r<i> | v<i> | a<i>
	    union {
		struct {
		    unsigned rj:4;   // src2 r<j> | v<j>
		    unsigned pad:4;
		};
		int8_t imm8;    // add,sub,sll,srl,sla
	    };
	};
	int imm12:12;  // jmp,jnz,jz relative offset
    };
} instr_t;

extern void eval_prog(instr_t* prog, int use_vector,
		      void* arg[], matrix_type_t typ[],
		      uint8_t mem[]);
extern void print_op(FILE* fout, instr_t* ip);

extern void print_program(instr_t* prog, unsigned len);
extern const char* asm_opname(uint8_t op);
extern const char* asm_typename(uint8_t type);
extern const char* asm_regname(uint8_t op, uint8_t r);

#endif
