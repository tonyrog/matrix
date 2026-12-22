%%% @author Tony Rogvall <tony@rogvall.se>
%%% @copyright (C) 2025, Tony Rogvall
%%% @doc
%%%    4 dimensional vector operations
%%% @end
%%% Created : 14 Jan 2025 by Tony Rogvall <tony@rogvall.se>

-module(vecf).

-compile({no_auto_import, [element/2, setelement/3]}).
-compile({no_auto_import, [min/2, max/2]}).
-export([new/1, new/3, new/4,
	 zero/0,
	 one/0, 
	 uniform/0, 
	 element/2,setelement/3,
	 is_vector/1
	]).

-export([add/2,
	 subtract/2,
	 multiply/2, 
	 divide/2, 
	 invert/1, invert/2,
	 negate/1,
	 dot/2,
	 cross/2,
	 normalize/1,
	 len/1, len2/1,
	 manhattan/2,
	 distance/2, distance2/2,
	 min/2, min/1, minarg/1,
	 max/2, max/1, maxarg/1
	]).
-export([add/1]).
-export([to_tuple/1, to_list/1]).
-export([print/1,print/2,print/3]).
-export([format/1,format/2,format/3]).

-include_lib("matrix/include/matrix.hrl").

-type vec4f() :: matrix:matrix(). %% 1x4 (?ERAY_TYPE)
-export_type([vec4f/0]).
-define(ELEM_TYPE, float32).
-define(BIN_ELEM(X), ?float32(X)).
-define(COLUMN_MAJOR, false).  %% not row major


-define(EPS, 1.0e-6).  %% small number

-define(ELEMENTS(X,Y,Z,W), [[X],[Y],[Z],[W]]).

-define(TEST, true).
-export([test/0]).

-spec new(X::scalar(),Y::scalar(),Z::scalar(),W::scalar()) -> vec4f().
new(X,Y,Z,W) -> 
    matrix:create(1, 4, ?ELEM_TYPE, ?COLUMN_MAJOR,
		  <<?BIN_ELEM(X),
		    ?BIN_ELEM(Y),
		    ?BIN_ELEM(Z),
		    ?BIN_ELEM(W)>>).

-spec new(X::scalar(),Y::scalar(),Z::scalar()) -> vec4f().
new(X,Y,Z) -> 
    matrix:create(1, 4, ?ELEM_TYPE, ?COLUMN_MAJOR,
		  <<?BIN_ELEM(X),
		    ?BIN_ELEM(Y),
		    ?BIN_ELEM(Z),
		    ?BIN_ELEM(0)>>).

-spec new(A::scalar()) -> vec4f();
	 (A::tuple()) -> vec4f();
	 (A::[scalar]) -> vec4f().
new(A) when is_number(A) ->
    new(A,A,A);
new({X,Y,Z,W}) -> new(X,Y,Z,W);
new([X,Y,Z,W]) -> new(X,Y,Z,W);
new({X,Y,Z})   -> new(X,Y,Z);
new([X,Y,Z])   -> new(X,Y,Z).


-spec zero() -> vec4f().
zero() -> new(0,0,0).

-spec one() -> vec4f().
one()  -> new(1,1,1).

-spec uniform() -> vec4f().
uniform() -> 
    matrix:uniform(1, 4, ?ELEM_TYPE, false).

-spec element(I::integer(), Vec::vec4f()) -> scalar().
element(I, Vec) ->
    matrix:element(I, 1, Vec).

%% DESTRUCTIVE
-spec setelement(I::integer(), Vec::vec4f(), E::scalar()) -> vec4f().
setelement(I, Vec, E) ->
    matrix:setelement(I, 1, Vec, E).

-spec is_vector(A::term()) -> boolean().
is_vector(A) ->
    matrix:signature(A) =:= {4,1,?ELEM_TYPE}.

-spec to_tuple(A::vec4f()) -> tuple().
to_tuple(A) ->
    <<?BIN_ELEM(X),?BIN_ELEM(Y),?BIN_ELEM(Z),?BIN_ELEM(W)>> = matrix:data(A),
    {X,Y,Z,W}.

-spec to_list(A::vec4f()) -> [scalar()].
to_list(A) ->
    <<?BIN_ELEM(X),?BIN_ELEM(Y),?BIN_ELEM(Z),?BIN_ELEM(W)>> = matrix:data(A),
    [X,Y,Z,W].

print(A) ->
    matrix:print(A).
print(A,Prec) ->
    matrix:print(A,Prec).
print(A,Prec,BENS) ->
    matrix:print(A,Prec,BENS).

format(A) ->
    matrix:format(A).
format(A,Prec) ->
    matrix:format(A,Prec).
format(A,Prec,BENS) ->
    matrix:format(A,Prec,BENS).

add([]) -> zero();
add([A]) -> A;
add([A|As]) -> add(A,add(As)).
    
add(A, B) -> matrix:add(A, B).

subtract(A, B) -> matrix:subtract(A, B).

multiply(A, B) -> matrix:times(A, B).

divide(A, B) -> matrix:divide(A, B).

invert(A) ->
    invert(A, ?EPS).

invert(A,Eps) ->
    [Ax,Ay,Az|_] = to_list(A),
    new(if abs(Ax) < Eps -> 0; true -> 1/Ax end,
	if abs(Ay) < Eps -> 0; true -> 1/Ay end,
	if abs(Az) < Eps -> 0; true -> 1/Az end).
%% matrix:reciprocal(A).

negate(A) -> matrix:negate(A).

%% fixme: accelerated code exist in matrix but is not accessible, yet?
%% or ktimes?
dot(A, B) -> 
    matrix:mulsum(A, B).

%% fixme: 
cross(A, B) ->
    ?ELEMENTS(Ax,Ay,Az,_) = matrix:data(A),
    ?ELEMENTS(Bx,By,Bz,_) = matrix:data(B),
    new(Ay*Bz-Az*By, Az*Bx-Ax*Bz, Ax*By-Ay*Bx).

%% ( ai / len(A) )
normalize(A) ->
    N = len(A),
    matrix:scale(1/N, A).

%% SQRT SUM ai^2
len(A) ->
    math:sqrt(len2(A)).

len2(A) ->
    %% can not use matrix:mulsum here since W may not be zero
    ?ELEMENTS(Ax,Ay,Az,_) = matrix:data(A),
    Ax*Ax + Ay*Ay + Az*Az.

distance2(A,B) ->
    len2(subtract(B, A)).

distance(A,B) ->
    math:sqrt(distance2(A,B)).

%% SUM | bi - ai |
manhattan(A,B) ->
    D = subtract(A, B),  
    matrix:sum(matrix:abs(D)).

minarg(A) -> {_,J} = matrix:argmin(A), J.

min(A,B) -> min_(A,B).
min_(A,B) -> matrix:minimum(A,B).

maxarg(A) -> {_,J} = matrix:argmax(A), J.

max(A,B) -> max_(A,B).
max_(A,B) -> matrix:maximum(A,B).

min([A|As]) -> min_list(As,A);
min(At) when is_tuple(At) -> min_tuple(At, 2, erlang:element(1,At)).
    
min_list([B|Bs],A) -> min_list(Bs,min_(B,A));
min_list([],A) -> A.

min_tuple(At,I,A) when I =< tuple_size(At) -> 
    min_tuple(At,I+1,min_(erlang:element(I,At),A));
min_tuple(_At,_I,A) -> A.

max([A|As]) -> max_list_(As,A);
max(At) when is_tuple(At) -> max_tuple_(At, 2, erlang:element(1,At)).

max_list_([B|Bs],A) -> max_list_(Bs,max_(B,A));
max_list_([],A) -> A.

max_tuple_(At,I,A) when I =< tuple_size(At) -> 
    max_tuple_(At,I+1,max_(erlang:element(I,At),A));
max_tuple_(_At,_I,A) -> A.

-ifdef(TEST).

-include("test.hrl").

test() ->
    test_new(),
    test_arith(),
    test_vec(),
    ok.

test_vec() ->
    A = vecf:new(3,-3,1),    
    B = vecf:new(4,9,2),
    I = dot(A,B),
    ?assert_eq(I,3*4-3*9+1*2),
    J = cross(A,B),
    ?assert_eq(to_list(J),[-15,-2,39,0]),
    L2 = len2(A),
    ?assert_eq(L2,3*3+3*3+1*1),
    L = len(A),
    ?assert_eq(L,math:sqrt(L2)),
    K = normalize(A),
    ?assert_eq(to_list(K),[3/L,-3/L, 1/L, 0]),
    M = manhattan(A,B),
    ?assert_eq(M, abs(3-4) + abs(-3-9) + abs(1-2)),
    Z = zero(),
    ?assert_eq(to_list(Z),[0,0,0,0]),
    O = one(),
    ?assert_eq(to_list(O),[1,1,1,0]),
    U = uniform(),
    [true,true,true,true] = [is_number(Ui) || Ui <- to_list(U)],
    A2 = element(2,A),
    ?assert_eq(A2,-3),
    ?assert(is_vector(A)),
    D2 = distance2(A,B),
    ?assert_eq(D2, (4-3)*(4-3) + (9-(-3))*(9-(-3)) + (2-1)*(2-1)),
    D = distance(A,B),
    ?assert_eq(D, math:sqrt(D2)),
    ?assert_eq(minarg(A),2),
    ?assert_eq(maxarg(A),1),
    MIN = min(A,B),
    ?assert_eq(to_list(MIN),[3,-3,1,0]),
    MAX = max(A,B),
    ?assert_eq(to_list(MAX),[4,9,2,0]),
    %% destructive update last test
    AA = setelement(2,A,42),
    ?assert_eq(to_list(AA),[3,42,1,0]),
    ok.

test_arith() ->
    A = new(2,5,7),
    B = new(1,3,5),
    C = add(A,B),
    ?assert_eq(to_list(C),[3,8,12,0]),
    D = subtract(A,B),
    ?assert_eq(to_list(D),[1,2,2,0]),
    E = multiply(A,B),
    ?assert_eq(to_list(E),[2,15,35,0]),
    F = divide(A,B),
    ?assert_eq(to_list(F),[2,5/3,7/5,0]),
    G = invert(A),
    ?assert_eq(to_list(G),[1/2,1/5,1/7,0]),
    H = negate(A),
    ?assert_eq(to_list(H),[-2,-5,-7,0]),
    ok.
    
test_new() ->
    A = new(1,2,3),
    ?assert_eq(to_list(A),[1,2,3,0]),
    B = new(1,2,3,4),
    ?assert_eq(to_list(B),[1,2,3,4]),
    C = new({1,2,3}),
    ?assert_eq(to_list(C),[1,2,3,0]),
    D = new({1,2,3,4}),
    ?assert_eq(to_list(D),[1,2,3,4]),
    E = new([1,2,3]),
    ?assert_eq(to_list(E),[1,2,3,0]),
    F = new([1,2,3,4]),
    ?assert_eq(to_list(F),[1,2,3,4]),
    G = new(1),
    ?assert_eq(to_list(G),[1,1,1,0]),
    ok.

-endif.
