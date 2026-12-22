#@BEGIN-C_SRC-DEFAULT-RULES@
ERL=$(shell readlink -f `which erl`)
ERL_TOP=$(ERL:%/bin/erl=%)
OS=$(shell uname -s)
MACHINE := $(shell uname -m)
CFLAGS=-MMD -MP -MF .$<.d -I$(ERL_TOP)/usr/include
#@END-C_SRC-DEFAULT-RULES@

CXX=g++

APP=matrix
CFLAGS+= -Wall -Wextra -Wswitch-enum -Wswitch-default -fno-common -O2

CFLAGS+= -DUSE_VECTOR

ifeq ($(MACHINE), i386)
	CFLAGS += -msse2
endif

ifeq ($(MACHINE), i686)
	CFLAGS += -msse2
endif

ifeq ($(MACHINE), x86_64)
	CFLAGS += -msse3
	CXXFLAGS+= -msse3
endif

# raspberry pi
ifeq ($(MACHINE), armv7l)
	CFLAGS += -mfpu=neon -mfloat-abi=softfp -flax-vector-conversions
	CXXFLAGS += -mfpu=neon -mfloat-abi=softfp -flax-vector-conversions
endif

CXXFLAGS+= -Wall -Wextra -Wswitch-enum -Wswitch-default -fno-common -g #-O2

LDFLAGS+=-shared

ifneq (, $(findstring Darwin,$(OS)))
CFLAGS += -bundle
LDFLAGS += -undefined dynamic_lookup
endif

OBJS = $(APP)_nif.o erl_nif_big.o matrix_kernel_eval.o matrix_kernel.o
LIBS =
KLIBS = -lasmjit

all: ../priv/$(APP)_nif.so

kernel: ../priv/kernel

../priv/$(APP)_nif.so: $(OBJS)
	$(CC) $(LDFLAGS) $(OBJS) $(LIBS) -o $@

matrix_kernel.o:	matrix_kernel.h matrix_types.h
matrix_nif.o:	erl_nif_big.h matrix_types.h rw_op.i
erl_nif_big.o:	erl_nif_big.h
matrix_kernel_eval.o: matrix_types.h matrix_kernel.h


%.o:	%.c
	$(CC) $(CFLAGS) -c -fPIC $<

%.o:	%.cpp
	$(CXX) $(CXXFLAGS) -c -fPIC $<

clean:
	rm -f $(OBJS) ../priv/$(APP)_nif.so .*.d

.%.d:	;

-include .*.d
