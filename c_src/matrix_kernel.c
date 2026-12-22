/*
 *  Matrix kernel language C utils
 */

#include <stdio.h>
#include "matrix_types.h"
#include "matrix_kernel.h"

const char* asm_opname(uint8_t op)
{
    switch((op & OP_VEC) | (op & OP_MASK)) {
    case OP_NOP:   return "nop";
    case OP_VNOP:  return "nop";	
	
    case OP_RET:   return "ret";
    case OP_VRET:  return "vret";
	
    case OP_JMP:   return "jmp";
    case OP_JNZ:   return "jnz";
    case OP_JZ:    return "jz";

    case OP_VMOV:  return "vmov";
	
    case OP_NEG:   return "neg";	
    case OP_VNEG:  return "vneg";
    case OP_BNOT:  return "bnot";	
    case OP_VBNOT:  return "vbnot";
	
    case OP_INV:   return "inv";	
    case OP_VINV:  return "vinv";

    case OP_LD:   return "ld";
    case OP_LDI:   return "ldi";
    case OP_VLD:   return "vld";
    case OP_VLDI:  return "vldi";

    case OP_LDM:   return "ldm";
    case OP_VLDM:   return "vldm";

    case OP_LDX:   return "ldx";
    case OP_VLDX:   return "vldx";

    case OP_LDY:   return "ldy";
    case OP_VLDY:   return "vldy";		

    case OP_ST:   return "st";
    case OP_VST:   return "vst";

    case OP_STM:   return "stm";
    case OP_VSTM:   return "vstm";

    case OP_STX:   return "stx";
    case OP_VSTX:   return "vstx";
	
    case OP_STY:   return "sty";
    case OP_VSTY:   return "vsty";				

    case OP_MOV:   return "mov";
	
    case OP_ADD:   return "add";
    case OP_VADD:  return "vadd";
    case OP_ADDI:   return "addi";
    case OP_VADDI:  return "vaddi";		
	
    case OP_SUB:   return "sub";
    case OP_VSUB:  return "vsub";
    case OP_SUBI:   return "subi";
    case OP_VSUBI:  return "vsubi";	

    case OP_RSUB:   return "rsub";
    case OP_VRSUB:  return "vrsub";
    case OP_RSUBI:   return "rsubi";
    case OP_VRSUBI:  return "vrsubi";	

    case OP_MUL:   return "mul";
    case OP_VMUL:  return "vmul";
    case OP_MULI:   return "muli";
    case OP_VMULI:  return "vmuli";	
	
    case OP_SLL:   return "sll";
    case OP_VSLL:  return "vsll";
    case OP_SLLI:   return "slli";
    case OP_VSLLI:  return "vslli";		

    case OP_SRL:   return "srl";	
    case OP_VSRL:  return "vsrl";
    case OP_SRLI:   return "srli";	
    case OP_VSRLI:  return "vsrli";		

    case OP_SRA:   return "sra";
    case OP_VSRA:   return "vsra";
    case OP_SRAI:   return "srai";
    case OP_VSRAI:   return "vsrai";		

    case OP_BAND:  return "band";
    case OP_VBAND:  return "vband";
    case OP_BANDI:  return "bandi";
    case OP_VBANDI:  return "vbandi";	
	
    case OP_BOR:   return "bor";
    case OP_VBOR:  return "vbor";
    case OP_BORI:   return "bori";
    case OP_VBORI:  return "vbori";	
	
    case OP_BXOR:  return "bxor";
    case OP_VBXOR:  return "vbxor";
    case OP_BXORI:  return "bxori";
    case OP_VBXORI:  return "vbxori";	

    case OP_CMPLT: return "lt";
    case OP_VCMPLT:  return "vlt";
    case OP_CMPLTI: return "lti";
    case OP_VCMPLTI:  return "vlti";	
	
    case OP_CMPLE: return "le";
    case OP_VCMPLE:  return "vle";
    case OP_CMPLEI: return "lei";
    case OP_VCMPLEI:  return "vlei";	

    case OP_CMPEQ: return "eq";	
    case OP_VCMPEQ:  return "veq";
    case OP_CMPEQI: return "eqi";	
    case OP_VCMPEQI:  return "veqi";	

    case OP_CMPGT: return "gt";	
    case OP_VCMPGT:  return "vt";
    case OP_CMPGTI: return "gti";	
    case OP_VCMPGTI:  return "vti";	
	
    case OP_CMPGE: return "ge";
    case OP_VCMPGE:  return "vge";
    case OP_CMPGEI: return "gei";
    case OP_VCMPGEI:  return "vgei";	
	
    case OP_CMPNE: return "ne";
    case OP_VCMPNE:  return "vne";
    case OP_CMPNEI: return "nei";
    case OP_VCMPNEI:  return "vnei";	

    default: return "?????";
    }
}

const char* asm_typename(uint8_t type)
{
    switch(type) {
    case UINT8:  return "u8"; 
    case UINT16: return "u16"; 
    case UINT32: return "u32"; 
    case UINT64: return "u64";
    case UINT128: return "u128"; 	
    case INT8:   return "i8"; 
    case INT16:  return "i16"; 
    case INT32:  return "i32";  
    case INT64:  return "i64";
    case INT128:  return "i128";
    case FLOAT8: return "f8"; 	
    case FLOAT16: return "f16"; 
    case FLOAT32: return "f32"; 
    case FLOAT64: return "f64";

    case TYP(0): return "typ(0)";
    case TYP(1): return "typ(1)";
    case TYP(2): return "typ(2)";
    case TYP(3): return "typ(3)";	
    case TYP(4): return "typ(4)";
    case TYP(5): return "typ(5)";
    case TYP(6): return "typ(6)";
    case TYP(7): return "typ(7)";
    case TYP(8): return "typ(8)";
    case TYP(9): return "typ(9)";
    case TYP(10): return "typ(10)";
    case TYP(11): return "typ(11)";
    case TYP(12): return "typ(12)";
    case TYP(13): return "typ(13)";
    case TYP(14): return "typ(14)";
    case TYP(15): return "typ(15)";

    default:
	return "??";
    }
}

const char* asm_regname(uint8_t op, uint8_t r)
{
    if (op & OP_VEC) {
	switch(r) {
	case 0: return "v0";
	case 1: return "v1";
	case 2: return "v2";
	case 3: return "v3";
	case 4: return "v4";
	case 5: return "v5";
	case 6: return "v6";
	case 7: return "v7";
	case 8: return "v8";
	case 9: return "v9";
	case 10: return "v10";
	case 11: return "v11";
	case 12: return "v12";
	case 13: return "v13";
	case 14: return "v14";
	case 15: return "v15";
	default: return "v?";
	}
    }
    else {
	switch(r) {
	case 0: return "r0";
	case 1: return "r1";
	case 2: return "r2";
	case 3: return "r3";
	case 4: return "r4";
	case 5: return "r5";
	case 6: return "r6";
	case 7: return "r7";
	case 8: return "r8";
	case 9: return "r9";
	case 10: return "r10";
	case 11: return "r11";
	case 12: return "r12";
	case 13: return "r13";
	case 14: return "r14";
	case 15: return "r15";
	default: return "r?";
	}
    }
}

void print_op(FILE* fout, instr_t* ip)
{
    matrix_type_t t;
    unsigned op;
    int ri, rj, rd;
    
    op = ip->op;
    t = ip->type;
    rd = ip->rd;	
    ri = ip->ri;
    rj = ip->rj;
    
    switch(op & OP_MASK) {
    case OP_LD:
	fprintf(fout,"%s %s %s,in(%d)",
		asm_opname(op),
		asm_typename(t),
		asm_regname(op, rd),
		ri);
	break;
    case OP_LDM:
	fprintf(fout,"%s %s %s,mem(%d)",
		asm_opname(op),
		asm_typename(t),
		asm_regname(op, rd),
		ri);
	break;
	
    case OP_LDX:
	fprintf(fout,"%s %s %s,mem(r%d)",
		asm_opname(op),
		asm_typename(t),
		asm_regname(op, rd),
		ri);
	break;
    case OP_LDY:
	fprintf(fout,"%s %s %s,*(r%d)",
		asm_opname(op),
		asm_typename(t),
		asm_regname(op, rd),
		ri);
	break;	
    case OP_ST:
	fprintf(fout,"%s %s %s,out(%d)",
		asm_opname(op),
		asm_typename(t),
		asm_regname(op, rd),
		ri);
	break;
    case OP_STM:
	fprintf(fout,"%s %s %s,mem(%d)",
		asm_opname(op),
		asm_typename(t),
		asm_regname(op, rd),
		ri);
	break;	    
    case OP_STX:
	fprintf(fout,"%s %s %s,mem(r%d)",
		asm_opname(op),
		asm_typename(t),
		asm_regname(op, rd),
		ri);
	break;
    case OP_STY:
	fprintf(fout,"%s %s %s,*(r%d)",
		asm_opname(op),
		asm_typename(t),
		asm_regname(op, rd),
		ri);
	break;	
    default:
	if (op & OP_BIN) {
	    if (op & OP_IMM)
		fprintf(fout, "%s %s %s, %s, %d",
			asm_opname(op),
			asm_typename(t),
			asm_regname(op, rd),
			asm_regname(op, ri),
			ip->imm8);
	    else
		fprintf(fout, "%s %s %s, %s, %s",
			asm_opname(op),
			asm_typename(t),
			asm_regname(op, rd),
			asm_regname(op, ri),
			asm_regname(op, rj));
	}
	else {
	    if (op & OP_IMM) {
		fprintf(fout,"%s %s %s, %d",
			asm_opname(op),
			asm_typename(t),
			asm_regname(op, rd),
			ip->imm12);
	    }
	    else
		fprintf(fout,"%s %s %s, %s",
			asm_opname(op),
			asm_typename(t),
			asm_regname(op, rd),
			asm_regname(op, ri));
	}
	break;
    }
}

void print_program(instr_t* prog, unsigned len)
{
    int pc; 

    for (pc = 0; pc < (int) len; pc++) {
	fprintf(stdout, "%04d: ", pc);
	print_op(stdout, &prog[pc]);
	fprintf(stdout, "\r\n");
    }
}
