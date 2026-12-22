#include <complex.h>

#define CMP_CGT(a, b) \
    (cabs((a)) > cabs((b)))
#define CMP_CLT(a, b) \
    (cabs((a))<cabs((b)))
#define CCMP(a,b) (((opts)&OPT_DESCEND) ? CMP_CGT((a),(b)) : CMP_CLT((a),(b)))

#define cop64_min(x,y)  (cabs((x)) < cabs((y))?(x):(y))
#define cop128_min(x,y)  (cabs((x)) < cabs((y))?(x):(y))

#define cop64_max(x,y)  (cabs((y)) < cabs((x))?(x):(y))
#define cop128_max(x,y) (cabs((y)) < cabs((x))?(x):(y))

COMPLEX64 = 8,
COMPLEX128 = 9,

typedef float complex complex64_t;
typedef double complex complex128_t;

#define complex64_t_zero CMPLXF(0.0,0.0)
#define complex128_t_zero CMPLX(0.0,0.0)

typedef complex64_t  vcomplex64_t;
typedef complex128_t vcomplex128_t;

#define vcomplex64_t_const(a)  (a)
#define vcomplex128_t_const(a) (a)

typedef float32_t vcomplex64_t __attribute__ ((vector_size (VSIZE)));
typedef float64_t vcomplex128_t __attribute__ ((vector_size (VSIZE)));

#define vcomplex64_t_const(a) {crealf((a)),cimagf((a)),crealf((a)),cimagf((a))}
#define vcomplex128_t_const(a) {creal((a)),cimag((a))}

#define vcomplex64_t_const(a) {crealf((a)),cimagf((a)),\
	                       crealf((a)),cimagf((a)),\
                               crealf((a)),cimagf((a)),\
	                       crealf((a)),cimagf((a))}
#define vcomplex128_t_const(a) {creal((a)),cimag((a)),\
	                        creal((a)),cimag((a))}

#define vcomplex64_t_zero vcomplex64_t_const(CMPLXF(0.0,0.0))
#define vcomplex128_t_zero vcomplex128_t_const(CMPLX(0.0,0.0))

#define COMPLEX64_TYPE  (1 << COMPLEX64)
#define COMPLEX128_TYPE (1 << COMPLEX128)
#define COMPLEX_TYPES (COMPLEX64_TYPE|COMPLEX128_TYPE)

#define IS_COMPLEX_TYPE(t)   ( ((1<<(t)) & COMPLEX_TYPES) != 0 )

#ifdef __clang__
static inline vcomplex64_t vcop64_mul(vcomplex64_t x, vcomplex64_t y)
{
    vcomplex64_t a, b, c, d;
    vcomplex64_t r1,r2;

    a = x;
#if VSIZE == 16
    b = __builtin_shufflevector(y, y, 1, 1, 3, 3);
    c = __builtin_shufflevector(y, y, 0, 0, 2, 2);
    d = __builtin_shufflevector(x, x, 1, 0, 3, 2);
#elif VSIZE == 32
    b = __builtin_shufflevector(y, y, 1, 1, 3, 3, 5, 5, 7, 7);
    c = __builtin_shufflevector(y, y, 0, 0, 2, 2, 4, 4, 6, 6);
    d = __builtin_shufflevector(x, x, 1, 0, 3, 2, 5, 4, 7, 6);
#endif
    r1 = a*c;
    r2 = b*d;
    return addsub_32(r1,r2);
}
#else // gcc 
static inline vcomplex64_t vcop64_mul(vcomplex64_t x, vcomplex64_t y)
{
    vcomplex64_t a, b, c, d;
    vcomplex64_t r1,r2;
#if VSIZE == 16
    vint32_t m1133 = {1,1,3,3};
    vint32_t m0022 = {0,0,2,2};
    vint32_t m1032 = {1,0,3,2};
#elif VSIZE == 32
    vint32_t m1133 = {1,1,3,3,5,5,7,7};
    vint32_t m0022 = {0,0,2,2,4,4,6,6};
    vint32_t m1032 = {1,0,3,2,5,4,7,6};    
#endif
    a = x;
    b = __builtin_shuffle(y, m1133);
    c = __builtin_shuffle(y, m0022);
    d = __builtin_shuffle(x, m1032);
    r1 = a*c;
    r2 = b*d;
    return addsub_32(r1,r2);
}
#endif

#ifdef __clang__
static inline vcomplex128_t vcop128_mul(vcomplex128_t x,vcomplex128_t y)
{
    vcomplex128_t a, b, c, d;
    vcomplex128_t r1,r2;

    a = x;
#if VSIZE == 16
    b = __builtin_shufflevector(y, y, 1, 1);
    c = __builtin_shufflevector(y, y, 0, 0);
    d = __builtin_shufflevector(x, x, 1, 0);
#elif VSIZE == 32
    b = __builtin_shufflevector(y, y, 1, 1, 3, 3);
    c = __builtin_shufflevector(y, y, 0, 0, 2, 2);
    d = __builtin_shufflevector(x, x, 1, 0, 3, 2);
#endif
    r1 = a*c;
    r2 = b*d;
    return addsub_64(r1,r2);
}
#else
static inline vcomplex128_t vcop128_mul(vcomplex128_t x,vcomplex128_t y)
{
    vcomplex128_t a, b, c, d;
    vcomplex128_t r1,r2;
#if VSIZE == 16
    vint64_t m11 = {1,1};
    vint64_t m00 = {0,0};
    vint64_t m10 = {1,0};
#elif VSIZE == 32
    vint64_t m11 = {1,1,3,3};
    vint64_t m00 = {0,0,2,2};
    vint64_t m10 = {1,0,3,2};
#endif
    a = x;
    b = __builtin_shuffle(y, m11);
    c = __builtin_shuffle(y, m00);
    d = __builtin_shuffle(x, m10);
    r1 = a*c;
    r2 = b*d;
    return addsub_64(r1,r2);
}
#endif


static inline vcomplex64_t vcop64_add(vcomplex64_t x, vcomplex64_t y)
{
    return x+y;
}

static inline vcomplex64_t vcop64_sub(vcomplex64_t x, vcomplex64_t y)
{
    return x-y;
}

static inline complex64_t vcop64_velement(vcomplex64_t x, int i)
{
#if VSIZE == 1
    return x;
#else
    return CMPLXF(x[2*i], x[2*i+1]);
#endif
}

#if 0
static inline void vcop64_vsetelement(vcomplex64_t* xp, int i, complex64_t v)
{
#if VSIZE == 1
    *xp = v;
#else
    (*xp)[2*i] = crealf(v);
    (*xp)[2*i+1] = cimagf(v);
#endif
}
#endif

static inline vcomplex64_t vcop64_neg(vcomplex64_t x)
{
    return -x;
}

static inline vcomplex64_t vcop64_reciprocal(vcomplex64_t x)
{
    return 1/x;
}

static inline vint64_t vcop64_eq(vcomplex64_t a, vcomplex64_t b)
{
    return (a == b);
}

// use cabs to compare comlex
static inline vint64_t vcop64_lt(vcomplex64_t a, vcomplex64_t b)
{
    return (a < b);
}

static inline vint64_t vcop64_lte(vcomplex64_t a, vcomplex64_t b)
{
    return (a <= b);
}

static inline vcomplex128_t vcop128_add(vcomplex128_t x, vcomplex128_t y)
{
    return x+y;
}

static inline vcomplex128_t vcop128_sub(vcomplex128_t x,
					   vcomplex128_t y)
{
    return x-y;
}

static inline vcomplex128_t vcop128_neg(vcomplex128_t x)
{
    return -x;
}

static inline vcomplex128_t vcop128_reciprocal(vcomplex128_t x)
{
    return 1/x;
}

static inline vint64_t vcop128_eq(vcomplex128_t a, vcomplex128_t b)
{
    return (a == b);
}

static inline vint64_t vcop128_lt(vcomplex128_t a, vcomplex128_t b)
{
    return (a < b);
}

static inline vint64_t vcop128_lte(vcomplex128_t a, vcomplex128_t b)
{
    return (a <= b);
}

static inline complex128_t vcop128_velement(vcomplex128_t x, int i)
{
#if VSIZE == 1
    return x;
#else
    return CMPLX(x[2*i], x[2*i+1]);
#endif
}

#if 0
static inline void vcop128_vsetelement(vcomplex128_t* xp, int i,
				       complex128_t v)
{
#if VSIZE == 1
    *xp = v;
#else
    (*xp)[2*i]   = creal(v);
    (*xp)[2*i+1] = cimag(v);
#endif
}
#endif


static int is_complex(matrix_type_t type)
{
    return (type >= COMPLEX64) && (type <= COMPLEX128);
}

static complex128_t read_complex128(matrix_type_t type, byte_t* ptr)
{
    return (read_complex128_func[type])(ptr);
}

static void write_complex128(matrix_type_t type, byte_t* ptr, complex128_t v)
{
    (write_complex128_func[type])(ptr, v);
}

read_term:
    case COMPLEX64:
	return enif_make_tuple2(env,
				enif_make_double(env, ((float32_t*)ptr)[0]),
				enif_make_double(env, ((float32_t*)ptr)[1]));
    case COMPLEX128:
	return enif_make_tuple2(env,
				enif_make_double(env, ((float64_t*)ptr)[0]),
				enif_make_double(env, ((float64_t*)ptr)[1]));

// use cabs to compare comlex
complex128_t complex128_max(complex128_t a, complex128_t b)
{
    return (cabs(a) > cabs(b)) ? a : b;
}


// use cabs to compare comlex
complex128_t complex128_min(complex128_t a, complex128_t b)
{
    return (cabs(a) < cabs(b)) ? a : b;
}

int cmp_gt_complex128(complex128_t a, complex128_t b)
{
    return (cabs(a) > cabs(b));
}

int cmp_lt_complex128(complex128_t a, complex128_t b)
{
    return (cabs(a) < cabs(b));
}

#define cop_sigmoid(z)    (1.0/(1.0 + cexp(-(z))))

static inline complex128_t cop_sigmoid_prime(complex128_t z)
{
    complex128_t z1 = cop_sigmoid(z);
    return z1*(1-z1);
}

static inline complex128_t cop_sigmoid_prime1(complex128_t x)
{
    return x*(1-x);
}

static inline complex128_t cop_rectifier(complex128_t a)
{
    float64_t ar = creal(a);
    float64_t ai = cimag(a);
    return CMPLX(ar>0.0?ar:0.0,ai>0.0?ai:0.0);    
}

complex64_t uniform_c64(rand_alg_t a)
{
    rand_state_t* sp = get_tsd_rand_state(a);
    float32_t x = uniform_32_(sp);
    float32_t r = uniform_32_(sp);
    complex64_t y = CMPLXF(r*cosf(x*M_PI),r*sinf(x*M_PI));
    return y;
}

complex128_t uniform_c128(rand_alg_t a)
{
    rand_state_t* sp = get_tsd_rand_state(a);
    float64_t x = uniform_64_(sp);
    float64_t r = uniform_64_(sp);
    complex128_t y = CMPLX(r*cos(x*M_PI),r*sin(x*M_PI));
    return y;
}
complex64_t normal_c64(rand_alg_t a, float32_t m, float32_t s)
{
    rand_state_t* sp = get_tsd_rand_state(a);
    float32_t n1, n2;
    n1 = normal_32_(sp, m, s, &n2);
    complex64_t r = CMPLXF(n1,n2);
    r *= sqrtf(s/2.0);
    return r;
}

complex128_t normal_c128(rand_alg_t a, float64_t m, float64_t s)
{
    rand_state_t* sp = get_tsd_rand_state(a);
    float64_t n1, n2;
    n1 = normal_64_(sp, m, s, &n2);
    complex128_t r = CMPLX(n1,n2);
    r *= sqrt(s/2.0);
    return r;
}

#define cop_neg(x)        (-(x))  // non vector complex negate
#define cop_reciprocal(x) (1/(x))  // non vector complex invert
#define cop64_add(x,y)  ((x)+(y))
#define cop128_add(x,y) ((x)+(y))
#define cop64_sub(x,y)  ((x)-(y))
#define cop128_sub(x,y) ((x)-(y))
#define cop64_mul(x,y)  ((x)*(y))
#define cop128_mul(x,y) ((x)*(y))

int64_t cop64_eq(complex64_t a, complex64_t b)
{
    return (a == b) ? 0 : -1;
}

int64_t cop64_lt(complex64_t a, complex64_t b)
{
    return (cabs(a) < cabs(b)) ? 0 : -1;
}

int64_t cop64_lte(complex128_t a, complex128_t b)
{
    return (cabs(a) <= cabs(b)) ? 0 : -1;
}

int128_t cop128_eq(complex128_t a, complex128_t b)
{
    int64_t t = op_ieq(a,b);
    int128_t r = {t,t};
    return r;
}

int128_t cop128_lt(complex128_t a, complex128_t b)
{
    int64_t t = -(cabs(a) < cabs(b));
    int128_t r = {t,t};
    return r;
}

int128_t cop128_lte(complex128_t a, complex128_t b)
{
    int64_t t = -(cabs(a) <= cabs(b));
    int128_t r = {t,t};
    return r;
}


// Complex unary functions

static complex128_t sigmoid_complex128(complex128_t a)
{
    return cop_sigmoid(a);
}

static complex128_t sigmoid_prime_complex128(complex128_t a)
{
    return cop_sigmoid_prime(a);
}

static complex128_t sigmoid_prime1_complex128(complex128_t a)
{
    return a*(1.0-a);
}

static complex128_t softplus_complex128(complex128_t a)
{
    return clog(1.0+cexp(a));
}

static complex128_t softplus_prime_complex128(complex128_t a)
{
    return cop_sigmoid(a);
}

static complex128_t relu_complex128(complex128_t a)
{
    float64_t ar = creal(a);
    float64_t ai = cimag(a);
    return CMPLX(ar>0.0?ar:0.0,ai>0.0?ai:0.0);
}

static complex128_t relu_prime_complex128(complex128_t a)
{
    float64_t ar = creal(a);
    float64_t ai = cimag(a);
    return CMPLX(ar>0.0?1.0:0.0,ai>0?1.0:0.0);
}

static complex128_t leaky_relu_complex128(complex128_t a)
{
    float64_t ar = creal(a);
    float64_t ai = cimag(a);
    return CMPLX(ar>0.0?ar:0.1*ar,ai>0.0?ai:0.1*ai);
}

static complex128_t leaky_relu_prime_complex128(complex128_t a)
{
    float64_t ar = creal(a);
    float64_t ai = cimag(a);
    return CMPLX(ar>0.0?1.0:0.1,ai>0.0?1.0:0.1);
}

static complex128_t exp_complex128(complex128_t a)
{
    return cexp(a);
}

static complex128_t tanh_complex128(complex128_t a)
{
    return ctanh(a);
}

static complex128_t tanh_prime_complex128(complex128_t a)
{
    complex128_t th = ctanh(a);
    return 1.0-th*th;
}

static complex128_t tanh_prime1_complex128(complex128_t a)
{
    return 1.0-a*a;
}

static complex128_t negate_complex128(complex128_t a)
{
    return -a;
}

static complex128_t copy_complex128(complex128_t a)
{
    return a;
}

static complex128_t uniform_complex128(complex128_t a)
{
    UNUSED(a);
    return uniform_c128(MATRIX_RAND_ALG);
}

static complex128_t normal_complex128(complex128_t a)
{
    UNUSED(a);
    return normal_c128(MATRIX_RAND_ALG,0.0,1.0);
}

static complex128_t zero_complex128(complex128_t a)
{
    UNUSED(a);
    return CMPLX(0.0,0.0);
}

static complex128_t one_complex128(complex128_t a)
{
    UNUSED(a);
    return CMPLX(1.0,0.0);
}

static complex128_t reciprocal_complex128(complex128_t a)
{
    return 1.0/a;
}

static complex128_t sqrt_complex128(complex128_t a)
{
    return csqrt(a);
}

static complex128_t (*unaryop_complex128[NUM_UNARYOP])(complex128_t) = {
    [ZERO] = zero_complex128,
    [ONE]  = one_complex128,
    [COPY] = copy_complex128,
    [NEGATE] = negate_complex128,
    [SIGMOID] = sigmoid_complex128,
    [SIGMOID_PRIME] = sigmoid_prime_complex128,
    [SIGMOID_PRIME1] = sigmoid_prime1_complex128,
    [SOFTPLUS] = softplus_complex128,
    [SOFTPLUS_PRIME] = softplus_prime_complex128,
    [RELU] = relu_complex128,
    [RELU_PRIME] = relu_prime_complex128,
    [LEAKY_RELU] = leaky_relu_complex128,
    [LEAKY_RELU_PRIME] = leaky_relu_prime_complex128,
    [TANH] = tanh_complex128,
    [TANH_PRIME] = tanh_prime_complex128,
    [TANH_PRIME1] = tanh_prime1_complex128,
    [EXP] = exp_complex128,
    [UNIFORM] = uniform_complex128,
    [NORMAL] = normal_complex128,
    [RECIPROCAL] = reciprocal_complex128,
    [SQRT] = sqrt_complex128,
};

apply1:
    else if (is_complex(ct)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	complex128_t (*opf)(complex128_t) = unaryop_complex128[func];
	for (i=0; i<n; i++) {
	    byte_t* ap1 = ap;
	    byte_t* cp1 = cp;
	    for (j = 0; j < m; j++) {
		complex128_t a = read_af(ap1);
		complex128_t c = opf(a);
		ap1 += av;
		write_cf(cp1, c);
		cp1 += cv;
	    }
	    ap += au;
	    cp += cu;
	}
    }


// complex128 operation add/sub/mul
static complex128_t add_complex128(complex128_t a, complex128_t b)
{
    return op_add(a,b);
}

static complex128_t sub_complex128(complex128_t a, complex128_t b)
{
    return op_sub(a,b);
}

static complex128_t mul_complex128(complex128_t a, complex128_t b)
{
    return op_mul(a,b);
}

static complex128_t min_complex128(complex128_t a, complex128_t b)
{
    return cmp_lt_complex128(a,b) ? a : b;
}

static complex128_t max_complex128(complex128_t a, complex128_t b)
{
    return cmp_gt_complex128(a,b) ? a : b;
}

static complex128_t div_complex128(complex128_t a, complex128_t b)
{
    return op_div(a,b);
}

static complex128_t rem_complex128(complex128_t a, complex128_t b)
{
    complex128_t x = op_div(a, b);
    complex128_t z;
    x = CMPLX(round(creal(x)), round(cimag(x)));
    z = x*b;
    return op_sub(a,z);
}

static complex128_t (*binop_complex128[NUM_BINOP])(complex128_t,complex128_t)={
    [ADD] = add_complex128,
    [SUB] = sub_complex128,
    [MUL] = mul_complex128,
    [MIN] = min_complex128,
    [MAX] = max_complex128,
    [DIV] = div_complex128,
    [REM] = rem_complex128,
};

// complex128 operation eq/lt/lte
static int128_t eq_complex128(complex128_t a, complex128_t b)
{
    int64_t t = op_eq(a,b);
    int128_t r = {t, t};
    return r;
}

static int128_t lt_complex128(complex128_t a, complex128_t b)
{
    int64_t t = CMP_CLT(a,b);
    int128_t r = {t, t};
    return r;
}

static int128_t lte_complex128(complex128_t a, complex128_t b)
{
    int64_t t = op_eq(a,b) || CMP_CLT(a,b);
    int128_t r = {t, t};
    return r;
}

static int128_t (*cmpop_complex128[NUM_CMPOP])(complex128_t,complex128_t)={
    [EQ] = eq_complex128,
    [LT] = lt_complex128,
    [LTE] = lte_complex128,
};

apply2:
    else if (is_complex(t)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	complex128_t (*read_bf)(byte_t*) = read_complex128_func[bt];
	void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	complex128_t (*opf)(complex128_t,complex128_t)=binop_complex128[func];
	while(n--) {
	    byte_t* ap1 = ap;
	    byte_t* bp1 = bp;
	    byte_t* cp1 = cp;
	    size_t m1 = m;
	    while(m1--) {
		complex128_t a = read_af(ap1);
		complex128_t b = read_bf(bp1);
		complex128_t c = opf(a, b);
		ap1 += av;
		bp1 += bv;
		write_cf(cp1, c);
		cp1 += cv;
	    }
	    ap += au;
	    bp += bu;
	    cp += cu;
	}
    }

compare2:
    else if (is_complex(t)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	complex128_t (*read_bf)(byte_t*) = read_complex128_func[bt];
	void (*write_cf)(byte_t*, int64_t) = write_int64_func[ct];
	int128_t (*opf)(complex128_t,complex128_t)=cmpop_complex128[func];
	while(n--) {
	    byte_t* ap1 = ap;
	    byte_t* bp1 = bp;
	    byte_t* cp1 = cp;
	    size_t m1 = m;
	    while(m1--) {
		complex128_t a = read_af(ap1);
		complex128_t b = read_bf(bp1);
		int128_t c = opf(a, b);
		ap1 += av;
		bp1 += bv;
		write_cf(cp1, c.lo);
		cp1 += cv;
	    }
	    ap += au;
	    bp += bu;
	    cp += cu;
	}
    }

argmax:

    else if (is_complex(at)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	while(m--) {
	    byte_t* ap1 = ap;
	    size_t  n1 = n-1;
	    int32_t i = 1;
	    int32_t max_i = 1;
	    complex128_t max_v = read_af(ap1);

	    ap1 += au;
	    while(n1--) {
		complex128_t v = read_af(ap1);
		ap1 += au;
		i++;
		if (CMP_CGT(v,max_v)) { max_v = v; max_i = i; }
	    }
	    *cp = max_i;
	    cp += cv;
	    ap += av;

	}
    }

argmax_0:
    else if (is_complex(at)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	complex128_t max_v = read_af(ap);  // initialize
	int32_t i, j;

	for (i = 1; i <= (int32_t)n; i++) {
	    byte_t* ap1 = ap;
	    for (j = 1; j <= (int32_t)m; j++) {
		complex128_t v = read_af(ap1);
		ap1 += av;
		if (CMP_CGT(v,max_v)) { max_v = v; max_i = i; max_j = j; }
	    }
	    ap += au;
	}
    }

argmin:
    else if (is_complex(at)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	while(m--) {
	    byte_t* ap1 = ap;
	    size_t  n1 = n-1;
	    int32_t i = 1;
	    int32_t min_i = 1;
	    complex128_t min_v = read_af(ap1);

	    ap1 += au;
	    while(n1--) {
		complex128_t v = read_af(ap1);
		ap1 += au;
		i++;
		if (CMP_CLT(v,min_v)) { min_v = v; min_i = i; }
	    }
	    *cp = min_i;
	    cp += cv;
	    ap += av;

	}
    }


argmin_0:
    else if (is_complex(at)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	complex128_t min_v = read_af(ap);  // initialize
	int32_t i, j;

	for (i = 1; i <= (int32_t)n; i++) {
	    byte_t* ap1 = ap;
	    for (j = 1; j <= (int32_t)m; j++) {
		complex128_t v = read_af(ap1);
		ap1 += av;
		if (CMP_CLT(v,min_v)) { min_v = v; min_i = i; min_j = j; }
	    }
	    ap += au;
	}
    }


t_max:
    else if (is_complex(ct)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	complex128_t max_v = read_af(ap);
	while(m--) {
	    byte_t* ap1 = ap;
	    size_t  n1 = n;
	    if (cv) {
		max_v = read_af(ap1);
		ap1 += au;
		n1--;
	    }
	    while(n1--) {
		complex128_t v = read_af(ap1);
		ap1 += au;
		if (CMP_CGT(v, max_v)) { max_v = v; }
	    }
	    write_cf(cp, max_v);
	    cp += cv;
	    ap += av;
	}
    }

t_min:
    else if (is_complex(ct)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	complex128_t min_v = read_af(ap);
	while(m--) {
	    byte_t* ap1 = ap;
	    size_t  n1 = n;
	    if (cv) {
		min_v = read_af(ap1);
		ap1 += au;
		n1--;
	    }
	    while(n1--) {
		complex128_t v = read_af(ap1);
		ap1 += au;
		if (CMP_CLT(v,min_v)) { min_v = v; }
	    }
	    write_cf(cp, min_v);
	    cp += cv;
	    ap += av;
	}
    }

t_sum:    else if (is_complex(ct)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	complex128_t sum_v = CMPLX(0.0,0.0);
	while(m--) {
	    byte_t* ap1 = ap;
	    size_t  n1 = n;
	    if (cv) {
		sum_v = read_af(ap1);
		ap1 += au;
		n1--;
	    }
	    while(n1--) {
		complex128_t v = read_af(ap1);
		ap1 += au;
		sum_v = op_add(v, sum_v);
	    }
	    write_cf(cp, sum_v);
	    cp += cv;
	    ap += av;
	}
    }

mutiply:
	else if (is_complex(ct)) {
	    complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	    complex128_t (*read_bf)(byte_t*) = read_complex128_func[bt];
	    void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	    while(an--) {
		byte_t* cp1 = cp;
		size_t m = bm;
		bp = bp0;
		while(m--) {
		    complex128_t sum =  CMPLX(0.0,0.0);
		    byte_t* bp1 = bp;
		    byte_t* ap1 = ap;
		    size_t  k = am;
		    while(k--) {
			complex128_t a = read_af(ap1);
			complex128_t b = read_bf(bp1);
			complex128_t c = op_mul(a,b);
			sum = op_add(sum, c);
			ap1 += av;
			bp1 += bu;
		    }
		    write_cf(cp1, sum);
		    cp1 += cv;
		    bp += bv;
		}
		ap += au;
		cp += cu;
	    }
	}

multiply_t:
	else if (is_complex(ct)) {
	    complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	    complex128_t (*read_bf)(byte_t*) = read_complex128_func[bt];
	    void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	    while(an--) {
		byte_t* cp1 = cp;
		size_t n = bn;
		bp = bp0;
		while(n--) {
		    complex128_t sum = CMPLX(0.0,0.0);
		    byte_t* ap1 = ap;
		    byte_t* bp1 = bp;
		    size_t k = bm;
		    while(k--) {
			complex128_t a = read_af(ap1);
			complex128_t b = read_bf(bp1);
			complex128_t c = op_mul(a,b);
			sum = op_add(sum, c);
			ap1 += av;
			bp1 += bv;
		    }
		    write_cf(cp1, sum);
		    cp1 += cv;
		    bp += bu;
		}
		ap += au;
		cp += cu;
	    }
	}

kmultiply:
	else if (is_complex(ct)) {
	    complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	    complex128_t (*read_bf)(byte_t*) = read_complex128_func[bt];
	    complex128_t (*read_cf)(byte_t*) = read_complex128_func[ct];
	    void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	    while(km--) {
		int32_t i = *kp - 1;
		if ((i >= 0) && (i < (int)an)) {
		    size_t m = bm;
		    byte_t* cp1 = cp + cu*i;
		    byte_t* ap1 = ap + au*i;
		    byte_t* bp1 = bp;		    
		    while(m--) {
			complex128_t sum = read_cf(cp1);
			byte_t* bp2 = bp1;
			byte_t* ap2 = ap1;
			size_t  k = am;
			while(k--) {
			    complex128_t a = read_af(ap2);
			    complex128_t b = read_bf(bp2);
			    complex128_t c = op_mul(a,b);
			    sum = op_add(sum, c);
			    ap2 += av;
			    bp2 += bu;
			}
			write_cf(cp1, sum);
			cp1 += cv;
			bp += bv;
		    }
		}
		kp += kv;
	    }
	}


kmultiply_t:
	else if (is_complex(ct)) {
	    complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	    complex128_t (*read_bf)(byte_t*) = read_complex128_func[bt];
	    complex128_t (*read_cf)(byte_t*) = read_complex128_func[ct];
	    void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	    while(km--) {
		int32_t i = *kp - 1;
		if ((i >= 0) && (i < (int)an)) {
		    byte_t* cp1 = cp + cu*i;
		    byte_t* ap1 = ap + au*i;
		    byte_t* bp1 = bp;
		    size_t n = bn;
		    while(n--) {
			complex128_t sum = read_cf(cp1);
			byte_t* ap2 = ap1;
			byte_t* bp2 = bp1;
			size_t k = bm;
			while(k--) {
			    complex128_t a = read_af(ap2);
			    complex128_t b = read_bf(bp2);
			    complex128_t c = op_mul(a,b);
			    sum = op_add(sum, c);
			    ap2 += av;
			    bp2 += bv;
			}
			write_cf(cp1, sum);
			cp1 += cv;
			bp += bu;
		    }
		}
		kp += kv;
	    }
	}

tile:
    else if (is_complex(ct)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	while(n--) {
	    byte_t* ap1;
	    byte_t* cp1 = cp;
	    size_t aj = 0;
	    size_t m = cm;
	    unsigned int rv = repeat_v;

	    if (ai >= an) {
		if (repeat_h==1) return;
		if (repeat_h!=0) repeat_h--;
		ai = 0;
		ap = ap0;
	    }

	    ap1 = ap;
	    while(m--) { // copy row
		complex128_t value;
		if (aj >= am) {
		    if (rv==1) break;
		    if (rv!=0) rv--;
		    aj = 0;
		    ap1 = ap;
		}
		value = read_af(ap1);
		write_cf(cp1, value);
		cp1 += cv;
		ap1 += av;
		aj++;
	    }
	    ap += au;
	    cp += cu;
	    ai++;
	}
    }

fill:
    else if (is_complex(ct)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	void (*write_cf)(byte_t*, complex128_t) = write_complex128_func[ct];
	while(n--) {
	    byte_t* cp1 = cp;
	    size_t m = cm;

	    while(m--) {
		complex128_t value;
		if (aj >= am) { aj = 0; ai++; ap += au; ap1 = ap; }
		if (ai >= an) { ai = 0; ap = ap0; ap1 = ap; }
		value = read_af(ap1);
		write_cf(cp1, value);
		cp1 += cv;
		ap1 += av;
		aj++;
	    }
	    cp += cu;
	}
    }

static int get_complex(ErlNifEnv* env, ERL_NIF_TERM arg, complex128_t* cmplx)
{
    int arity;
    const ERL_NIF_TERM* elems;
    ErlNifSInt64 ival;
    float64_t    real;
    float64_t    imag;

    if (!enif_get_tuple(env, arg, &arity, &elems) || (arity != 2))
	return 0;

    if (enif_get_int64(env, elems[0], &ival))
	real = ival;
    else if (!enif_get_double(env, elems[0], &real))
	return 0;

    if (enif_get_int64(env, elems[1], &ival))
	imag = ival;
    else if (!enif_get_double(env, elems[1], &imag))
	return 0;
    *cmplx = CMPLX(real, imag);
    return 1;
}

get_scalar:
    complex128_t cv;

    else if (get_complex(env, arg, &cv)) {
	if (coerce && !is_complex(type))
	    type = combine_type(type, COMPLEX128);
	write_complex128(type, sp->data, cv);
    }

// partition around a pivot element high -> low !!!
static int topk_partition_c(complex128_t* ap, int* ip, int l, int h)
{
    complex128_t p = ap[l];
    int i = l-1;
    int j = h+1;

    while(1) {
	do { i++; } while(cmp_gt_complex128(ap[i], p));
	do { j--; } while(cmp_lt_complex128(ap[j], p));
	if (i >= j) return j;
	swap_array_elem(ap, i, j);
	swap_array_elem(ip, i, j);
    }
    return -1;
}

topk:
    else if (is_complex(at)) {
	complex128_t value[m];
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	for (i = 0; i < (int)m; i++) {
	    index[i] = i;
	    value[i] = read_af(ap);
	    ap += au;
	}
	l = 0;
	h = m-1;
	while((ki > 0) && (ki < (int)m)) {
	    int nl;
	    p = topk_partition_c(value,index,l,h);
	    nl = (p-l)+1;
	    if (nl == ki) break;
	    else if (nl > ki) h = p;
	    else { // p < k
		l = p+1;
		ki -= nl;
	    }
	}
    }

mulsum:
    else if (is_complex(ct)) {
	complex128_t sum = CMPLX(0.0,0.0);
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	complex128_t (*read_bf)(byte_t*) = read_complex128_func[bt];
	while(n--) {
	    byte_t* ap1 = ap;
	    byte_t* bp1 = bp;
	    size_t m1 = m;
	    while(m1--) {
		complex128_t a = read_af(ap1);
		complex128_t b = read_bf(bp1);
		complex128_t c;
		ap1 += av;
		bp1 += bv;
		c = op_mul(a,b);
		sum = op_add(sum, c);
	    }
	    ap += au;
	    bp += bu;
	}
	if (square_root) sum = csqrt(sum);
	write_complex128(ct, cp, sum);
    }

mmax:
    else if (is_complex(ct)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[at];
	complex128_t mx = read_af(ap);
	while(n--) {
	    byte_t* ap1 = ap;
	    size_t m1 = m;
	    while(m1--) {
		complex128_t a = read_af(ap1);
		ap1 += av;
		mx = complex128_max(mx, a);
	    }
	    ap += au;
	}
	write_complex128(ct, cp, mx);
    }

matrix_identity:
    else if (is_complex(type))
	write_complex128(type, one.data, CMPLX(1.0,0.0));

sort_data:
    else if (is_complex(et)) {
	complex128_t (*read_af)(byte_t*) = read_complex128_func[et];
	// sort row/column from ptr ... ptr+n
	while(en-- > 1) {
	    complex128_t v0 = read_af(ep);
	    byte_t* ep1 = ep + eub;
	    byte_t* ap1;
	    byte_t* ep0 = ep;
	    int k = 0;
	    int k0 = 0;
	    for (k=0; k<en;k++) {	    
		complex128_t v = read_af(ep1);
		if (CCMP(v,v0)) { v0=v; ep0=ep1; k0=k; }
		ep1 += eub;
	    }
	    ap1 = ap + ((au == 1) ? size_of_array(at,k0) : aub*k0);
	    swap_data(at, ap, ap1, av, m);
	    if (!overlap) swap_elem(et, ep, ep0);	    
	    ep += eub;
	    ap += aub;
	}
    }

raw_op.i:

static int64_t read_int64_complex64(byte_t* ptr)
{
    return (int64_t) crealf(*((complex64_t*)ptr));
}

static int64_t read_int64_complex128(byte_t* ptr)
{
    return (int64_t) creal(*((complex128_t*)ptr));
}

static float64_t read_float64_complex64(byte_t* ptr)
{
    return (float64_t) crealf(*((complex64_t*)ptr));
}

static float64_t read_float64_complex128(byte_t* ptr)
{
    return (float64_t) creal(*((complex128_t*)ptr));
}

static complex128_t read_complex128_int8(byte_t* ptr)
{
    return CMPLX(*((int8_t*)ptr),0.0);
}

static complex128_t read_complex128_int16(byte_t* ptr)
{
    return CMPLX(*((int16_t*)ptr),0.0);
}

static complex128_t read_complex128_int32(byte_t* ptr)
{
    return CMPLX(*((int32_t*)ptr),0.0);
}

static complex128_t read_complex128_int64(byte_t* ptr)
{
    return CMPLX(*((int64_t*)ptr),0.0);
}

static complex128_t read_complex128_float32(byte_t* ptr)
{
    return CMPLX(*((float32_t*)ptr),0.0);
}

static complex128_t read_complex128_float64(byte_t* ptr)
{
    return CMPLX(*((float64_t*)ptr),0.0);
}

static complex128_t read_complex128_complex64(byte_t* ptr)
{
    return (complex128_t) *((complex64_t*)ptr);
}

static complex128_t read_complex128_complex128(byte_t* ptr)
{
    return (complex128_t) *((complex128_t*)ptr);
}

static void write_int64_complex64(byte_t* ptr, int64_t v)
{
    *((complex64_t*)ptr) = CMPLXF((float32_t) v, 0.0);
}

static void write_int64_complex128(byte_t* ptr, int64_t v)
{
    *((complex128_t*)ptr) = CMPLX((float64_t) v, 0.0);
}

static void write_float64_complex64(byte_t* ptr, float64_t v)
{
    *((complex64_t*)ptr) = CMPLXF((float32_t) v, 0.0);
}

static void write_float64_complex128(byte_t* ptr, float64_t v)
{
    *((complex128_t*)ptr) = CMPLX((float64_t) v, 0.0);
}

static void write_complex128_int8(byte_t* ptr, complex128_t v)
{
      *((int8_t*)ptr) = (int8_t) creal(v);
}

static void write_complex128_int16(byte_t* ptr, complex128_t v)
{
      *((int16_t*)ptr) = (int16_t) creal(v);
}

static void write_complex128_int32(byte_t* ptr, complex128_t v)
{
      *((int32_t*)ptr) = (int32_t) creal(v);
}

static void write_complex128_int64(byte_t* ptr, complex128_t v)
{
      *((int64_t*)ptr) = (int64_t) creal(v);
}

static void write_complex128_float32(byte_t* ptr, complex128_t v)
{
      *((float32_t*)ptr) = (float32_t) creal(v);
}

static void write_complex128_float64(byte_t* ptr, complex128_t v)
{
      *((float64_t*)ptr) = (float64_t) creal(v);
}

static void write_complex128_complex64(byte_t* ptr, complex128_t v)
{
  *((complex64_t*)ptr) = (complex64_t) v;
}

static void write_complex128_complex128(byte_t* ptr, complex128_t v)
{
    *((complex128_t*)ptr) = (complex128_t) v;
}
