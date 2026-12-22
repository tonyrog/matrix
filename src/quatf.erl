%%% @author Tony Rogvall <tony@rogvall.se>
%%% @copyright (C) 2013, Tony Rogvall
%%% @doc
%%%     Quaternion used for 3D rotaion purposes
%%%     represented with vecf (x,y,z,w)
%%% @end
%%% Created :  6 Sep 2013 by Tony Rogvall <tony@rogvall.se>

-module(quatf).

-compile({no_auto_import, [length/1]}).
-export([zero/0, one/0]).
-export([new/4, new/2]).
-export([length/1, magnitude/1]).
-export([negate/1]).
-export([conjugate/1, invert/1]).
-export([add/2, subtract/2]).
-export([multiply/2]).
-export([divide/2]).
-export([normalize/1]).
-export([to_axis_angle/1]).
-export([to_mat/1, from_mat/1]).
-export([rotate/2, passive_rotate/2]).
-export([to_euler/1]).
-export([from_euler/3, from_euler/1]).

-define(TEST, true).
-export([test/0]).

-type vecf() :: vecf:vec4f().
-type matf() :: matf:mat44f().
-type quatf() :: vecf:vec4f().

-export_type([quatf/0]).

-define(EPS, 1.0e-6).  %% small number

-spec zero() -> quatf().
zero() -> vecf:new(0, 0, 0, 0).

-spec one() -> quatf().
one() -> vecf:new(0, 0, 0, 1).

%% create axis-angle quaternion
-spec new(A::number()) -> quatf().
new(A) when is_number(A) ->
    vecf:new(0,0,0,A).

%% create axis-angle quaternion
-spec new({X::number(),Y::number(),Z::number()}, A::number()) -> quatf();
	 (V::vecf(), A::number()) -> quatf().

new({X,Y,Z}, A) when is_number(A) ->
    new(X,Y,Z,A);
new(V, A) when is_number(A) ->
    [X,Y,Z,_] = vecf:to_list(V),
    new(X,Y,Z,A).

%% create axis-angle quaternion
-spec new(X::number(),Y::number(),Z::number(),A::number()) -> quatf().
new(X,Y,Z,A) when is_number(X), is_number(Y), is_number(Z), is_number(A) ->
    S2 = math:sin(A/2),
    vecf:new(X*S2, Y*S2, Z*S2, math:cos(A/2)).

-spec normalize(Q::quatf()) -> quatf().
normalize(Q) ->
    N2 = norm2_(Q),
    if N2 > 0 ->
	    Li = 1/math:sqrt(N2),
	    vecf:multiply(Li, Q);
       true ->
	    Q
    end.

-spec length(Q::quatf()) -> number().
length(Q) ->
    math:sqrt(norm2_(Q)).

-spec magnitude(Q::quatf()) -> number().
magnitude(Q) ->
    length(Q).

%% X*X + Y*Y + Z*Z + W*W
norm2_(Q) ->
    matrix:mulsum(Q, Q).

-spec conjugate(Q::quatf()) -> quatf().
conjugate(Q) ->
    [X,Y,Z,W] = vecf:to_list(Q),
    new(-X,-Y,-Z,W).

-spec invert(Q::quatf()) -> quatf().
%% Q*Q' = 1
%% assume |Q| = 1 (normalize)
invert(Q) ->
    conjugate(Q).  %% divide by norm2_(Q) if not normalized

-spec negate(Q::quatf()) -> quatf().
negate(Q) ->
    vecf:negate(Q).

-spec add(A::quatf(),B::quatf()) -> quatf().
add(Q, W) when is_number(W) ->
    vecf:add(Q, new(W));
add(W, Q) when is_number(W) ->
    vecf:add(new(W),Q);
add(Q1,Q2) ->
    vecf:add(Q1,Q2).

-spec subtract(A::quatf(),B::quatf()) -> quatf().

subtract(Q, W) when is_number(W) ->
    vecf:subtract(Q, new(W));
subtract(W, Q) when is_number(W) ->
    vecf:subtract(new(W),Q);
subtract(Q1,Q2) ->
    vecf:add(Q1,Q2).

-spec multiply(A::quatf(),B::quatf()) -> quatf().

multiply(Q,W) when is_number(W) ->
    vecf:multiply(W, Q);
multiply(W,Q) when is_number(W) ->
    vecf:multiply(Q, W);
multiply(A,B) ->
    [Ax,Ay,Az,Aw] = vecf:to_list(A),
    [Bx,By,Bz,Bw] = vecf:to_list(B),
    vecf:new(Aw*Bx + Ax*Bw + Ay*Bz - Az*By,
	     Aw*By + Ay*Bw + Az*Bx - Ax*Bz,
	     Aw*Bz + Az*Bw + Ax*By - Ay*Bx,
	     Aw*Bw - Ax*Bx - Ay*By - Az*Bz).

-spec divide(A::quatf(),B::quatf()) -> quatf().
divide(Q,W) when is_number(W), W =/= 0 ->
    vecf:multiply(1/W, Q);
divide(Q1,Q2) ->
    N2 = norm2_(Q2),
    [X1,Y1,Z1,W1] = vecf:to_list(Q1),
    [X2,Y2,Z2,W2] = vecf:to_list(Q2),
    vecf:new((X1*W2 - W1*X2 + Y1*Z2 - Z1*Y2) / N2,
	     (Y1*W2 - W1*Y2 + Z1*X2 - X1*Z2) / N2,
	     (Z1*W2 - W1*Z2 + X1*Y2 - Y1*X2) / N2,
	     (W1*W2 + X1*X2 + Y1*Y2 + Z1*Z2) / N2).

%% convert quaternion to axis-angle
-spec to_axis_angle(Q::quatf()) -> 
	  {X::number(),Y::number(),Z::number(),number()}.
to_axis_angle(Q) ->
    [X,Y,Z,W] = vecf:to_list(Q),
    A = 2*math:acos(W),
    S = math:sqrt(1-W*W),
    if S < ?EPS ->
	    {1,0,0,0};
       true ->
	    {X/S,Y/S,Z/S,A}
    end.

%% @doc
%%   Convert quaternion Q to a 4x4 transformation matrix
%% @end
-spec to_mat(Q::quatf()) -> matf().
to_mat(Q) ->
    [X,Y,Z,W] = vecf:to_list(Q),
    %% WW = W*W, 
    XX = X*X, YY = Y*Y, ZZ = Z*Z,
    XY = X*Y, XZ = X*Z, YZ = Y*Z,
    WX = W*X, WY = W*Y, WZ = W*Z,
    matf:new(1-2*(YY+ZZ), 2.0*(XY-WZ), 2*(XZ+WY),
	     2*(XY+WZ),   1-2*(XX+ZZ), 2*(YZ-WX),
	     2*(XZ-WY),   2*(YZ-WX),   1 - 2*(XX+YY)).
%%    matf:new(WW+XX-YY-ZZ, 2.0*(XY-WZ), 2*(XZ+WY),
%%	     2*(XY+WZ),   WW-XX+YY-ZZ, 2*(YZ-WX),
%%	     2*(XZ-WY),   2*(YZ-WX),   WW-XX-YY+ZZ).

-spec from_mat(M::matf()) -> quatf().
from_mat(M) ->
    [R11,R12,R13,_,
     R21,R22,R23,_,
     R31,R32,R33,_,
     _, _, _, _] = matrix:to_list(M),
    %% Hmm this does give correct solution when q0 = max(q0,q1,q2,q3)
    S = math:sqrt(1.0 + R11 + R22 + R33) / 2.0,
    X = (R32 - R23) / (4.0*S),
    Y = (R13 - R31) / (4.0*S),
    Z = (R21 - R12) / (4.0*S),
    W = S,
    new(X,Y,Z,W).
    

%% Active rotation of vector P by quaternion Q 
%% Rotate P with respect to coordinate system defined by Q
%% Assume P.w = 0!

-spec rotate(Q::quatf(),P::vecf()) -> vecf().
rotate(Q,P)  ->
    multiply(multiply(invert(Q),P),Q).

%% Active rotation of vector P by quaternion Q 
%% Coordinate system is rotated with respect to the point
%% Assume P.w = 0!
-spec passive_rotate(Q::quatf(),P::vecf()) -> vecf().
passive_rotate(Q, P)  ->
    multiply(multiply(Q,P),invert(Q)).


%% Convert quaternion to euler angles
-spec to_euler(Q::quatf()) -> {Roll::number(),Pitch::number(),Yaw::number()}.
to_euler(Q) ->
    %% [Q0,Q1,Q2,Q2] = [W,X,Y,Z]
    [Q1,Q2,Q3,Q0] = vecf:to_list(Q),
    R11 = Q0*Q0 + Q1*Q1 - Q2*Q2 - Q3*Q3,
    R21 = 2*(Q0*Q3 + Q1*Q2),
    R31 = 2*(Q0*Q2 - Q1*Q3),
    R32 = 2*(Q0*Q1 + Q2*Q3),
    R33 = Q0*Q0 - Q1*Q1 - Q2*Q2 + Q3*Q3,
    Roll  = math:atan2(R32, R33),  %% U
    Pitch = math:asin(R31),        %% V
    Yaw   = math:atan2(R21, R11),  %% W
    {Roll,Pitch,Yaw}.

-spec from_euler({Roll::number(),Pitch::number(),Yaw::number()}) -> quatf().
from_euler({Roll,Pitch,Yaw}) ->
    from_euler(Roll,Pitch,Yaw).
    
-spec from_euler(Roll::number(),Pitch::number(),Yaw::number()) -> quatf().
from_euler(Roll,Pitch,Yaw) ->  %% U,V,W
    C1 = math:cos(Roll/2),
    S1 = math:sin(Roll/2),
    C2 = math:cos(Pitch/2),
    S2 = math:sin(Pitch/2),
    C3 = math:cos(Yaw/2),
    S3 = math:sin(Yaw/2),
    new(S1*C2*C3 - C1*S2*S3,
	C1*S2*C3 + C1*S2*S3,
	C1*C2*S3 - S1*S2*C3,
	C1*C2*C3 + S1*S2*S3).

-ifdef(TEST).

-include("test.hrl").

test() ->
    P = vecf:new(1,1,0),
    matrix:print(P),
    %% M1 = matf:rotate(math:pi()/2, 1, 0 , 0),
    M1 = matf:rotate(0, 1, 0, 0),
    matrix:print(M1),
    %% Q1 = new(1,0,0,0),
    %% P1 = rotate(Q1, P),
    P1 = matf:multiply(M1, P),
    io:format("P1 ~p~n", [vecf:to_tuple(P1)]),

    ?assert_eq(vecf:to_list(P1), [1,1,0,0]),

    Q2 = new(1,0,0,math:pi()/2),
    P2 = rotate(Q2, P),
    io:format("P2 ~p~n", [vecf:to_tuple(P2)]),
    ?assert_eq(vecf:to_list(P2), [1,0,-1,0]),

    ok.

-endif.
