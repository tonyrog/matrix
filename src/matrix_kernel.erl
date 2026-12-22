%%% @author Tony Rogvall <tony@rogvall.se>
%%% @copyright (C) 2023, Tony Rogvall
%%% @doc
%%%    Matrix kernel utilities
%%% @end
%%% Created : 26 Feb 2023 by Tony Rogvall <tony@rogvall.se>

-module(matrix_kernel).

-export([validate/1]).
-export([validate/2]).
-export([validate_file/1]).

-compile(export_all).

-type aop1() :: neg | inv.
-type bop1() :: 'bnot'.
-type op1()  :: mov | ret | ld | st | aop1() | bop1().

-type aop2() :: add | sub | mul | sll | srl | sra.
-type cop2() :: gt | ge | lt | le | eq | ne.
-type bop2() ::  'band' | 'bor' | 'bxor'.
-type op2()  :: aop2() | bop2() | cop2().

-type vaop1() :: vneg | vinv.
-type vbop1() :: vbnot.
-type vop1()  :: vmov | vret | vaop1() | vbop1().

-type vaop2() :: vadd | vsub | vmul | vsll | vsrl | vsra.
-type vcop2() :: vlt | vle | veq.
-type vbop2() :: vband | vbor | vbxor. 
-type vop2()  :: vaop2() | vbop2() | vcop2().

-type iop1() :: op1() | vop1().
-type iop2() :: op2() | vop2().

-type int_t()    :: i8|i16|i32|i64|i128.
-type uint_t()   :: u8|u16|u32|u64|u128.
-type float_t()  :: f16|f32|f64.
-type typ() :: int_t() | uint_t() | float_t().

-type rreg() :: {'r', 0..15}.
-type vreg() :: {'v', 0..15}.
-type arg()  :: {'a', 0..15}.
-type reg()  :: rreg() | vreg().
-type imm12() :: integer().
-type imm8()  :: integer().  %% fixme: add float somehow
-type sreg()  :: reg() | arg() | imm8().
-type dreg()  :: reg().

-type inst1() :: {iop1(),typ(),dreg(),sreg()}.
-type inst2() :: {iop2(),typ(),dreg(),sreg(),sreg()}.
-type jump()  :: {jmp, imm12()} |
		 {jz, typ(), reg(), imm12()} |
		 {jnz, typ(), reg(), imm12()}.

-type inst() :: inst1() | inst2() | jump().

-export_type([inst/0]).

-spec validate_file(Filename::string()) ->
	  {ok, Prog1::[inst()]} |
	  {error, [{integer(),inst()}]}.

validate_file(Filename) ->	  
    case file:consult(Filename) of
	{ok,Prog} ->
	    validate(Prog);
	Error ->
	    Error
    end.

-spec validate(Prog::[inst()]) ->
	  {ok, Prog1::[inst()]} |
	  {error, [{integer(),inst()}]}.

validate(Prog) ->
    validate(Prog, 0).

validate(Prog,Addr) ->
    validate_(Prog, [], Addr, [], #{}).

validate_([{alias, Name, Value}|Is], Js, Addr, Err, Sym) ->
    validate_(Is, Js, Addr, Err, Sym#{ Name =>  Value});
validate_([I={label,L}|Is], Js, Addr, Err, Sym) ->
    case maps:find(L, Sym) of
	{ok, _} ->
	    io:format("~w: ~p : multiple definitions\n", [Addr, I]),
	    validate_(Is, Js, Addr, [{Addr,I}|Err], Sym);
	error ->
	    validate_(Is, Js, Addr, Err, Sym#{ L => Addr })
    end;
validate_([I|Is], Js, Addr, Err, Sym) ->
    case valid_inst(I,Addr,Sym) of
	false ->
	    io:format("~w: ~p : invalid instruction\n", [Addr, I]),
	    validate_(Is, Js, Addr+1, [{Addr,I}|Err], Sym);
	Inst ->
	    validate_(Is, [Inst|Js], Addr+1, Err, Sym)
    end;
validate_([], Js, _Addr, [], Sym) ->
    resolve_labels(Js, [], [], Sym);
validate_([], _Js, _Addr, Err, _Sym) ->
    {error, lists:reverse(Err)}.

valid_inst({jmp, L}, Addr,_Sym) ->
    case valid_label(L) of
	true -> {jmp, {Addr,L}};
	false -> false
    end;
valid_inst({jz, Type0, Ri0, L}, Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Ri   = lookup_alias(Ri0, Sym),
    case valid_type(Type) and valid_reg(jz,Ri) and valid_label(L) of
	true -> {jz, type(Type), reg(Ri), {Addr,L}};
	false -> false
    end;
valid_inst({jnz, Type0, Ri0, L}, Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Ri   = lookup_alias(Ri0, Sym),
    case valid_type(Type) and valid_reg(jnz,Ri) and valid_label(L) of
	true -> {jnz, type(Type), reg(Ri), {Addr,L}};
	false -> false
    end;
valid_inst({ret, Type0, Ri0}, _Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Ri   = lookup_alias(Ri0, Sym),
    case valid_type(Type) and valid_reg(ret,Ri) of
	true -> {ret, type(Type), reg(Ri)};
	false -> false
    end;
valid_inst(ret, _Addr, _Sym) ->
    {ret, type(word), {r,0}};
valid_inst({vret, Type0, Ri0}, _Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Ri   = lookup_alias(Ri0, Sym),
    case valid_type(Type) and valid_reg(vret,Ri) of
	true -> {vret, type(Type), reg(Ri)};
	false -> false
    end;
valid_inst(vret, _Addr, _Sym) ->
    {vret, type(word), {v,0}};

valid_inst({ld, Type0, Rd0, Arg0}, _Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Rd   = lookup_alias(Rd0, Sym),
    Arg = lookup_alias(Arg0, Sym),
    io:format("ld: Type=~w->~w,Rd=~w->~w,Arg=~w->~w\n", 
	      [Type0,Type,Rd0,Rd,Arg0,Arg]),
    case valid_type(Type) and valid_reg(ld,Rd) of
	true ->
	    case Arg of
		{arg,I} when is_integer(I), I>=0, I=<15 ->
		    {ld, type(Type), reg(Rd), {arg,I}};
		{mem,I} when is_integer(I), I>=0, I=<15 ->
		    {ldm, type(Type), reg(Rd), {mem,I}};
		{mem,Ri} ->
		    case valid_reg(ld,Ri) of
			true ->
			    {ldx, type(Type), reg(Rd), reg(Ri)};
			false ->
			    false
		    end;
		{Ri} -> %% indirect register (fixme add offset?)
		    case valid_reg(ld,Ri) of
			true ->
			    {ldy, type(Type), reg(Rd), reg(Ri)};
			false ->
			    false
		    end;
		_ ->
		    false
	    end;
	false ->
	    false
    end;

valid_inst({vld, Type0, Rd0, Arg0}, _Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Rd   = lookup_alias(Rd0, Sym),
    Arg  = lookup_alias(Arg0, Sym),
    io:format("vld: Type=~w->~w,Rd=~w->~w,Arg=~w->~w\n", 
	      [Type0,Type,Rd0,Rd,Arg0,Arg]),
    case valid_type(Type) and valid_reg(vld,Rd) of
	true ->
	    case Arg of
		{arg,I} when is_integer(I), I>=0, I=<15 ->
		    {vld, type(Type), reg(Rd), {arg,I}};
		{mem,I} when is_integer(I), I>=0, I=<15 ->
		    {vldm, type(Type), reg(Rd), {mem,I}};

		{mem,Ri} ->
		    case valid_reg(ld,Ri) of
			true ->
			    {vldx, type(Type), reg(Rd), {mem,reg(Ri)}};
			false ->
			    false
		    end;
		{Ri} -> %% fixme: add Rj as offset and imm?
		    case valid_reg(ld,Ri) of
			true ->
			    {vldy, type(Type), reg(Rd), reg(Ri)};
			false ->
			    false
		    end;
		_ ->
		    false
	    end;	    
	false -> false
    end;

valid_inst({st, Type0, Rd0, Arg0}, _Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Rd   = lookup_alias(Rd0, Sym),
    Arg = lookup_alias(Arg0, Sym),
    io:format("st: Type=~w->~w,Rd=~w->~w,Arg=~w->~w\n", 
	      [Type0,Type,Rd0,Rd,Arg0,Arg]),
    case valid_type(Type) and valid_reg(st,Rd) of
	true ->
	    case Arg of
		{arg,I} when is_integer(I), I>=0, I=<15 ->
		    {st, type(Type), reg(Rd), {arg,I}};
		{mem,I} when is_integer(I), I>=0, I=<15 ->
		    {stm, type(Type), reg(Rd), {mem,I}};
		{Ri} ->
		    case valid_reg(st,Ri) of
			true ->
			    {stx, Type, reg(Rd), reg(Ri)};
			false ->
			    false
		    end;
		_ ->
		    false
	    end;
	false -> false
    end;

valid_inst({vst, Type0, Rd0, Arg0}, _Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Rd   = lookup_alias(Rd0, Sym),
    Arg = lookup_alias(Arg0, Sym),
    io:format("vst: Type=~w->~w,Rd=~w->~w,Arg=~w->~w\n", 
	      [Type0,Type,Rd0,Rd,Arg0,Arg]),
    case valid_type(Type) and valid_reg(vst,Rd) of
	true ->
	    case Arg of
		{arg,I} when is_integer(I), I>=0, I=<15 ->
		    {vst, type(Type), reg(Rd), I};
		{mem,I} when is_integer(I), I>=0, I=<15 ->
		    {vstm, type(Type), reg(Rd), I};
		{arg,Ri} ->
		    case valid_reg(st,Ri) of
			true ->
			    {vsty, type(Type), reg(Rd), reg(Ri)};
			false ->
			    false
		    end;
		{Ri} ->
		    case valid_reg(st,Ri) of
			true ->
			    {vstx, type(Type), reg(Rd), reg(Ri)};
			false ->
			    false
		    end;
		_ ->
		    false
	    end;
	false -> false
    end;

valid_inst({Op1, Type0, Rd0, Ri0}, _Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Rd   = lookup_alias(Rd0, Sym),
    Ri   = lookup_alias(Ri0, Sym),
    case valid_op1(Op1) and valid_type(Type) and valid_reg(Op1, Rd) of
	true ->
	    case valid_imm12(Ri) of
		true ->
		    {Op1, type(Type), reg(Rd), imm12(Ri)};
		false ->
		    case valid_reg(Op1, Ri) of
			true ->
			    {Op1, type(Type), reg(Rd), reg(Ri)};
			false ->
			    false
		    end
	    end;
	false -> false
    end;    


valid_inst({Op2, Type0, Rd0, Ri0, Rj0}, _Addr, Sym) ->
    Type = lookup_alias(Type0, Sym),
    Rd   = lookup_alias(Rd0, Sym),
    Ri   = lookup_alias(Ri0, Sym),
    Rj   = lookup_alias(Rj0, Sym),
    case valid_op2(Op2) and valid_type(Type) and valid_reg(Op2,Rd) of
	true ->
	    case {valid_reg(Op2,Ri),valid_reg(Op2,Rj),
		  valid_imm8(Ri),valid_imm8(Rj)} of
		{true, true, false, false} ->
		    {Op2,type(Type),reg(Rd),reg(Ri),reg(Rj)};
		{true, false, false, true} ->
		    {Op2,type(Type),reg(Rd),reg(Ri),imm8(Rj)};
		{false, true, true, true} ->
		    case Op2 of
			sub ->
			    {rsub,type(Type),reg(Rd),reg(Rj),imm8(Ri)};
			_ ->
			    {Op2,type(Type),reg(Rd),reg(Ri),imm8(Rj)}
		    end;
		_ ->
		    false
	    end;
	false -> 
	    false
    end;
valid_inst(_I, _Addr, _Sym) ->
    false.

lookup_alias(Name, Sym) ->
    case maps:find(Name, Sym) of
	{ok, Value} -> Value;
	error ->
	    case Name of
		{mem,Reg} -> {mem,lookup_alias(Reg,Sym)};
		{arg,Reg} -> {arg,lookup_alias(Reg,Sym)};
		{typ,I}   -> {typ,lookup_alias(I,Sym)};
		{sizeof,T} -> {sizeof,lookup_alias(T,Sym)};
		{Reg} -> {lookup_alias(Reg,Sym)};
		_ when is_atom(Name) -> Name;
		_ when is_integer(Name) -> Name
	    end
    end.

resolve_labels([{jmp, {Src,L}}|Is], Js, Err, Sym) ->
    case maps:find(L, Sym) of
	{ok,Dst} ->
	    Rel = rel(Src,Dst),
	    case valid_imm12(Rel) of
		false ->
		    io:format("~w: jump to ~s too long\n", [Src, L]),
		    resolve_labels(Is, Js, [{Src,L}|Err], Sym);
		true ->
		    resolve_labels(Is, [{jmp, Rel}|Js], Err, Sym)
	    end;
	error ->
	    io:format("~w: label ~s unresolved\n", [Src, L]),
	    resolve_labels(Is, Js, [{Src,L}|Err], Sym)
    end;
resolve_labels([{jz,Type,Ri,{Src,L}}|Is], Js, Err, Sym) ->
    case maps:find(L, Sym) of
	{ok,Dst} ->
	    Rel = rel(Src,Dst),
	    case valid_imm12(Rel) of
		false ->
		    io:format("~w: jump to ~s too long\n", [Src, L]),
		    resolve_labels(Is, Js, [{Src,L}|Err], Sym);
		true ->
		    resolve_labels(Is, [{jz,type(Type),Ri,Rel}|Js], Err, Sym)
	    end;
	error ->
	    io:format("~w: label ~s unresolved\n", [Src, L]),
	    resolve_labels(Is, Js, [{Src,L}|Err], Sym)
    end;
resolve_labels([{jnz,Type,Ri,{Src,L}}|Is], Js, Err, Sym) ->
    case maps:find(L, Sym) of
	{ok,Dst} ->
	    Rel = rel(Src,Dst),
	    case valid_imm12(Rel) of
		false ->
		    io:format("~w: jump to ~s too long\n", [Src, L]),
		    resolve_labels(Is, Js, [{Src,L}|Err], Sym);
		true ->
		    resolve_labels(Is, [{jnz,type(Type),Ri,Rel}|Js], Err, Sym)
	    end;
	error ->
	    io:format("~w: Src : label ~s unresolved\n", [Src, L]),
	    resolve_labels(Is, Js, [{Src,L}|Err], Sym)
    end;
resolve_labels([I|Is], Js, Err, Sym) ->
    resolve_labels(Is, [I|Js], Err, Sym);
resolve_labels([], Js, [], _Sym) ->
    {ok, Js};
resolve_labels([], _Js, Err, _Sym) ->
    {error, Err}.

rel(Src, Dst) ->
    Dst - (Src+1).

valid_type(i8) -> true;
valid_type(i16) -> true;
valid_type(i32) -> true;
valid_type(i64) -> true;
valid_type(i128) -> true;
valid_type(u8) -> true;
valid_type(u16) -> true;
valid_type(u32) -> true;
valid_type(u64) -> true;
valid_type(u128) -> true;
valid_type(f16) -> true;
valid_type(f32) -> true;
valid_type(f64) -> true;
valid_type(ptr) -> true;
valid_type(ptr32) -> true;
valid_type(word) -> true;
valid_type(word32) -> true;
valid_type({typ,I}) when I>=0, I=<15 -> true;
valid_type(_) -> false.

type(ptr32) -> u32;
type(ptr) ->
    case erlang:system_info(wordsize) of
	4 -> u32;
	8 -> u64
    end;
type(word32) -> i32;
type(word) ->
    case erlang:system_info(wordsize) of
	4 -> i32;
	8 -> i64
    end;
type(T) -> T.

valid_op1(Op1) ->
    case op1_(Op1) of
	r -> true;
	v -> true;
	_ -> false
    end.

op1_(jmp) -> n;
op1_(jz)  -> r;
op1_(jnz) -> r;
op1_(ret) -> r;
op1_(ld) -> r;
op1_(st) -> r;
op1_(mov) -> r;
op1_(neg) -> r;
op1_(inv) -> r;
op1_('bnot') -> r;

op1_(vret) -> v;
op1_(vld) -> v;
op1_(vst) -> v;
op1_(vmov) -> v;
op1_(vneg) -> v;
op1_(vinv) -> v;
op1_(vbnot) -> v;
op1_(_) -> false.

valid_op2(Op2) ->
    case op2_(Op2) of
	r -> true;
	v -> true;
	_ -> false
    end.

op2_(add) -> r;
op2_(sub) -> r;
op2_(mul) -> r;
op2_(sll) -> r;
op2_(srl) -> r;
op2_(sra) -> r;
op2_('band') -> r;
op2_('bor')  -> r;
op2_('bxor') -> r;
op2_(lt)    -> r;
op2_(le)    -> r;
op2_(gt)    -> r;
op2_(ge)    -> r;
op2_(eq)    -> r;
op2_(ne)    -> r;

op2_(vadd) -> v;
op2_(vsub) -> v;
op2_(vmul) -> v;
op2_(vsll) -> v;
op2_(vsrl) -> v;
op2_(vsra) -> v;
op2_(vband) -> v;
op2_(vbor)  -> v;
op2_(vbxor) -> v;
op2_(vlt)    -> v;
op2_(vle)    -> v;
op2_(vgt)    -> v;
op2_(vge)    -> v;
op2_(veq)    -> v;
op2_(vne)    -> v;
op2_(_)     -> false.

reg_type(Op) ->
    case op1_(Op) of
	false -> op2_(Op);
	Type -> Type
    end.

valid_reg(Op,Reg) ->
    case {reg_type(Op),reg(Reg)} of
	{r,{r,I}} when  I >= 0, I =< 15 -> true;
	{v,{v,I}} when  I >= 0, I =< 15 -> true;
	_ -> false
    end.

reg(r0) -> {r,0};
reg(r1) -> {r,1};
reg(r2) -> {r,2};
reg(r3) -> {r,3};
reg(r4) -> {r,4};
reg(r5) -> {r,5};
reg(r6) -> {r,6};
reg(r7) -> {r,7};
reg(r8) -> {r,8};
reg(r9) -> {r,9};
reg(r10) -> {r,10};
reg(r11) -> {r,11};
reg(r12) -> {r,12};
reg(r13) -> {r,13};
reg(r14) -> {r,14};
reg(r15) -> {r,15};
reg({r,I}) when is_integer(I) -> {r,I};
reg(v0) -> {v,0};
reg(v1) -> {v,1};
reg(v2) -> {v,2};
reg(v3) -> {v,3};
reg(v4) -> {v,4};
reg(v5) -> {v,5};
reg(v6) -> {v,6};
reg(v7) -> {v,7};
reg(v8) -> {v,8};
reg(v9) -> {v,9};
reg(v10) -> {v,10};
reg(v11) -> {v,11};
reg(v12) -> {v,12};
reg(v13) -> {v,13};
reg(v14) -> {v,14};
reg(v15) -> {v,15};
reg({v,I}) when is_integer(I) -> {v,I};
reg(_) -> false.
    
arg(a0) -> {arg,0};
arg(a1) -> {arg,1};
arg(a2) -> {arg,2};
arg(a3) -> {arg,3};
arg(a4) -> {arg,4};
arg(a5) -> {arg,5};
arg(a6) -> {arg,6};
arg(a7) -> {arg,7};
arg(a8) -> {arg,8};
arg(a9) -> {arg,9};
arg(a10) -> {arg,10};
arg(a11) -> {arg,11};
arg(a12) -> {arg,12};
arg(a13) -> {arg,13};
arg(a14) -> {arg,14};
arg(a15) -> {arg,15};
arg({arg,I}) when is_integer(I) -> {arg,I};
arg(_) -> false.


imm8(true) -> -1;
imm8(false) -> 0;
imm8(I)  when is_integer(I), I < 128, I >= -128 -> I.
    
valid_imm8(true) -> true;
valid_imm8(false) -> true;
valid_imm8(I) when is_integer(I), I < 128, I >= -128 -> true;
valid_imm8(_) ->  false.

imm12(true) -> -1;
imm12(false) -> 0;
imm12(I)  when is_integer(I), I < 2048, I >= -2048 -> I.

valid_imm12(true) -> true;
valid_imm12(false) -> true;
valid_imm12(I) when is_integer(I), I < 2048, I >= -2048 -> true;
valid_imm12(_) ->  false.

valid_label(L) when is_atom(L) -> true;
valid_label(_) -> false.
