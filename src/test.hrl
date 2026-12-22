-ifndef(TEST_HRL).
-define(TEST_HRL, true).

-define(TEST_EPS, 1.0e-6).  %% small number

compare(A, A) -> true;
compare([A|As],[B|Bs]) ->
    compare(A,B) andalso compare(As,Bs);
compare(At,Bt) when is_tuple(At), is_tuple(Bt) ->
    compare(tuple_to_list(At),tuple_to_list(Bt));
compare(A,B) when is_number(A), is_number(B) -> abs(A-B) < ?TEST_EPS;
compare(_A,_B) -> false.

-define(assert(A), case (A) of
		       false -> throw({assert,(A)});
		       true -> ok
		   end).
-define(assert_eq(A,B), case compare((A),(B)) of
			    false -> throw({assert,(A),(B)});
			    true -> ok
			end).

-endif.
