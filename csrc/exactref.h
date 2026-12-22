/* Declarations shared by exactref's C units (internal). */
#ifndef EXACTREF_H
#define EXACTREF_H

#include <stddef.h>
#include <stdint.h>

#include "words.h"

/* Error codes: 0 is success. */
#define EXACTREF_NOMEM 1
#define EXACTREF_OVERFLOW 2      /* an exponent beyond 2**62 in magnitude */
#define EXACTREF_ZERO_DIVISION 3
#define EXACTREF_DOMAIN 4        /* the square root of a negative number */
#define EXACTREF_LOG_DOMAIN 5    /* the logarithm of a number that is not positive */
#define EXACTREF_INTERNAL 6      /* a check that cannot fail failed */
#define EXACTREF_FORMAT_BITS 7   /* a format with fewer than 2 exponent bits or 1 mantissa bit */
#define EXACTREF_FORMAT_BYTES 8  /* a format whose elements are not whole bytes */
#define EXACTREF_FORMAT_RANGE 9  /* a format whose values reach beyond 2**+-EXACT_LIMIT */
#define EXACTREF_INT_OVERFLOW 10  /* an integer result outside its format, with the overflow mode 'error' */
#define EXACTREF_FORMAT_SIZE 11  /* a format whose elements are wider than 64 bits */
#define EXACTREF_NEAREST 12      /* an accumulator's rounding that is not to nearest (_rounding.nearest_accumulator) */
#define EXACTREF_FFT_PRIMES 13   /* fewer 62-bit primes p = 1 mod a transform's order than its exact pass needs */
#define EXACTREF_UNDECIDED 14    /* a transcendental value not separated from a rounding boundary within the precision cap */

/* Exact values are stored with magnitudes between 2**-EXACT_LIMIT and 2**EXACT_LIMIT; every
   format lies inside that range. */
#define EXACT_LIMIT ((int64_t)1 << 20)

/* system.c */
int physical_cores(void);
size_t fenv_size(void);
int fenv_save(unsigned char *out);
int fenv_reset(void);
int fenv_restore(const unsigned char *in);

/* natural.c: little-endian arrays of 64-bit words */
uint64_t nat_add(uint64_t *r, const uint64_t *a, const uint64_t *b, size_t n, uint64_t carry);
uint64_t nat_sub(uint64_t *r, const uint64_t *a, const uint64_t *b, size_t n, uint64_t borrow);
uint64_t nat_add_word(uint64_t *a, uint64_t w, size_t n);
uint64_t nat_sub_word(uint64_t *a, uint64_t w, size_t n);
uint64_t nat_shr(uint64_t *r, const uint64_t *a, size_t n, int shift, uint64_t high);
uint64_t nat_shl(uint64_t *r, const uint64_t *a, size_t n, int shift);
uint64_t nat_mul_word(uint64_t *r, const uint64_t *a, size_t n, uint64_t b, uint64_t l);
uint64_t nat_addmul_word(uint64_t *r, const uint64_t *a, size_t n, uint64_t b);
uint64_t nat_submul_word(uint64_t *r, const uint64_t *a, size_t n, uint64_t b);
void nat_mul(uint64_t *r, const uint64_t *a, size_t na, const uint64_t *b, size_t nb);
uint64_t nat_div_word(uint64_t *q, const uint64_t *a, size_t n, uint64_t b);
int nat_cmp(const uint64_t *a, const uint64_t *b, size_t n);
void nat_divrem_norm(uint64_t *q, uint64_t *a, size_t na, const uint64_t *b, size_t nb);
uint64_t nat_sqrtrem(uint64_t *s, uint64_t *a, size_t n, uint64_t *tmp);

/* bigfloat.c: signed integers of any size, and dyadics m * 2**e */
#define BIG_INLINE 8
typedef struct {
    uint64_t *w; /* magnitude, little-endian: n words with w[n - 1] != 0, or n == 0 for zero */
    size_t n, cap;
    int neg;
    uint64_t small[BIG_INLINE]; /* w's storage up to BIG_INLINE words; never copy a bigint by value */
} bigint;

typedef struct { /* m 2**e; a zero is always 0 2**0, so no zero carries an exponent that arithmetic could move */
    bigint m;
    int64_t e;
} dyad;

void big_init(bigint *b);
void big_free(bigint *b);
int64_t big_bits(const bigint *b);
int big_reserve(bigint *b, size_t cap);
void big_trim(bigint *b);
int big_set_word(bigint *b, uint64_t v, int neg);
int big_set_si(bigint *b, int64_t v);
int big_add(bigint *r, const bigint *a, const bigint *b);
int big_mul(bigint *r, const bigint *a, const bigint *b);
int big_shl(bigint *r, const bigint *a, int64_t s);
int big_shr(bigint *r, const bigint *a, int64_t s, int up);
int big_div_word(bigint *r, const bigint *a, uint64_t d, int up);
int big_div(bigint *q, const bigint *a, const bigint *b, int up);
int big_copy(bigint *r, const bigint *a);
int big_divmod(bigint *q, int *exact, const bigint *a, const bigint *b);
int big_cmp_mag(const bigint *a, const bigint *b);
int big_isqrt(bigint *s, int *exact, const bigint *a);
/* A read-only view of a's magnitude: shares a's words, and is never freed or grown. */
static inline bigint big_magnitude(const bigint *a) {
    bigint v = *a;
    v.neg = 0;
    return v;
}
int big_bit(const bigint *a, int64_t k);
int big_low_nonzero(const bigint *a, int64_t k);
int big_is_ones(const bigint *a, int64_t k);
int big_low(bigint *r, const bigint *a, int64_t k);
int big_set_bit(bigint *r, int64_t k);
int64_t big_trailing(const bigint *a);
void dyad_init(dyad *x);
void dyad_free(dyad *x);
int dyad_rnd(dyad *r, const dyad *x, int64_t p, int up);
int dyad_add(dyad *r, const dyad *x, const dyad *y, int64_t p, int up);
int dyad_mul(dyad *r, const dyad *x, const dyad *y, int64_t p, int up);
int dyad_times(dyad *r, const dyad *x, int64_t count, int64_t w);
int dyad_add_exact(dyad *r, const dyad *x, const dyad *y);
int dyad_mul_exact(dyad *r, const dyad *x, const dyad *y);
int dyad_div(dyad *r, const dyad *x, const dyad *y, int64_t p, int up);
int dyad_sqrt(dyad *r, const dyad *x, int64_t p, int up);
int dyad_power(dyad *r, const dyad *x, int64_t n, int64_t p, int up);
int dyad_to_fixed(bigint *r, const dyad *x, int64_t bits, int up);
int dyad_copy(dyad *r, const dyad *x);
int dyad_from_big(dyad *r, const bigint *m, int64_t e);
/* *v = a read-only view of m 2**e, owning no words (never freed, used while m is); a zero m gives 0 2**0 */
static inline void dyad_view(dyad *v, const bigint *m, int64_t e) {
    v->m = *m;
    v->e = m->n ? e : 0;
}
int dyad_shift(dyad *x, int64_t s);
int dyad_neg(dyad *r, const dyad *x);
int dyad_abs(dyad *r, const dyad *x);
int dyad_set_si(dyad *r, int64_t v, int64_t e);
int dyad_sign(const dyad *x);
int dyad_cmp(const dyad *x, const dyad *y);
int dyad_ratio(dyad *r, int64_t num, int64_t den, int64_t p, int up);
int64_t top_bit(const dyad *x);
const dyad *dmax(const dyad *x, const dyad *y);
const dyad *dmin(const dyad *x, const dyad *y);
int sub_dir(dyad *r, const dyad *x, const dyad *y, int64_t p, int up);
int ends_magnitude(dyad *r, const dyad *lo, const dyad *hi);
/* an interval of dyadics, each end rounded outward */
typedef struct {
    dyad lo, hi;
} ivl;
void ivl_init(ivl *x);
void ivl_free(ivl *x);
int ivl_copy(ivl *r, const ivl *x);
int ivl_point(ivl *r, const dyad *x);
int ivl_add(ivl *r, const ivl *x, const ivl *y, int64_t p);
int ivl_sub(ivl *r, const ivl *x, const ivl *y, int64_t p);
int ivl_mul(ivl *r, const ivl *x, const ivl *y, int64_t p);
int ivl_div(ivl *r, const ivl *x, const ivl *y, int64_t p);
int ivl_max(ivl *r, const ivl *x, const ivl *y);
int ivl_abs(ivl *r, const ivl *x);
int widen_by(ivl *x, const dyad *r, int64_t w);
/* two's-complement integers of n words */
void mw_neg(uint64_t *x, int n);
int mw_zero(const uint64_t *x, int n);
void mw_extend(uint64_t *r, int n, const uint64_t *x, int m);
void mw_add(uint64_t *x, const uint64_t *y, int n);
void mw_add_abs(uint64_t *x, const uint64_t *y, int n, uint64_t *tmp);
void mw_mul(uint64_t *r, int n, const uint64_t *a, int na, const uint64_t *b, int nb, uint64_t *tmp);
void mw_add_ends(uint64_t *st, int n, const uint64_t *lo, const uint64_t *hi, int na, const uint64_t *x, int nx, uint64_t *tmp);
void mw_shr(uint64_t *x, int n, int64_t s, int up);
int mw_from_dyad_need(uint64_t *r, int n, const dyad *x, int64_t u, int up, int64_t bits, int64_t *need);
int mw_from_dyad(uint64_t *r, int n, const dyad *x, int64_t u, int up);
int mw_to_big(bigint *r, const uint64_t *x, int n, uint64_t *tmp);
int mw_to_dyad(dyad *r, const uint64_t *x, int n, int64_t e, uint64_t *tmp);
int mw_words(int64_t bits);

/* matrices.c: interval matrices, midpoint-radius, and their exponential (matrix_exp.md, The enclosure) */
#define MAT_LIMB 53        /* bits per limb of a midpoint */
#define MAT_LIMBS_MAX 160  /* limbs: 8480 bits, past the reference's cap with its extra bits */
#define MEXP_TILE_ROWS 16  /* rows per tile of an exponential's phase */
#define MEXP_SMALL 16      /* matrices up to this size run whole exponentials per tile */
#define MEXP_GROUP 64      /* matrices per tile of those */
#define MEXP_BOX_SCALE 10 /* with radii, the scaled matrix's norm at most 2**-10 (matrix_exp.md, The algorithm) */
#define MAT_BANDS 64       /* a banded line's bands at most (matrix_exp.md, Products) */
typedef struct {           /* an upper bound m * 2**e: m in [2**31, 2**32), or m = 0 for 0 */
    uint64_t m;
    int64_t e;
} ub;

ub ub_make(uint64_t m, int64_t e);
ub ub_add(ub a, ub b);
ub ub_mul(ub a, ub b);
ub ub_div_word(ub a, uint64_t k);
ub ub_shift(ub a, int64_t s);
int ub_le(ub a, ub b);
int ub_to_dyad(dyad *r, ub a);
int ub_of_dyad(ub *r, const dyad *x);
ub ub_hypot(ub a, ub b);

typedef struct {
    size_t rows, cols;
    int L, parts;          /* limbs per midpoint; 1 real, 2 complex (the real, then the imaginary plane) */
    int64_t *d;            /* parts x rows x cols midpoints of L limbs */
    int64_t *e;            /* their exponents (of limb 0's unit) */
    ub *r;                 /* their radii */
    ub *rd;                /* complex: per entry its disk radius, bounding its error's modulus (NULL for real) */
} imat;

typedef struct {           /* a factor's rows (or columns), each on one exponent or banded (matrix_exp.md, Products) */
    size_t lines, len;
    int L, S, parts, Q;    /* S = L + 1 limbs per entry */
    int64_t *x;            /* lines x len x parts entries of S limbs */
    uint64_t *q, *rq;      /* |x| and the radius, Q bits within the entry's bands (exponents U and UR less LB band) */
    uint64_t *qm, *rd;     /* complex: per entry its modulus and disk radius likewise */
    unsigned char *bv, *br; /* per entry its value's and its radius's band */
    unsigned char *lost;   /* whether the entry was truncated */
    int64_t *E, *U, *UR;   /* per line: band 0's exponents */
    unsigned char *banded, *bvmax, *brmax; /* per line: banded, its largest bands */
    unsigned char *zr;     /* per line: no entry has a radius */
} imat_lines;

void imat_clear(imat *M);
int imat_init(imat *M, size_t rows, size_t cols, int L, int parts);
void imat_free(imat *M);
int imat_set(imat *M, int part, size_t i, size_t j, const dyad *mid, const dyad *rad);
int imat_ends(dyad *lo, dyad *hi, const imat *M, int part, size_t i, size_t j);
int imat_ends_round(dyad *lo, dyad *hi, const imat *M, int part, size_t i, size_t j, int64_t p);
int imat_mid(dyad *mid, const imat *M, int part, size_t i, size_t j);
void imat_lines_clear(imat_lines *F);
int imat_lines_init(imat_lines *F, size_t lines, size_t len, int L, int parts);
void imat_lines_free(imat_lines *F);
void imat_lines_prepare(imat_lines *F, const imat *M, int by_cols, size_t l0, size_t l1);
int imat_product_fits(size_t n, int L, int parts);
void imat_product_rows(imat *C, const imat_lines *A, const imat_lines *B, size_t i0, size_t i1);
int imat_mul(imat *C, const imat *X, const imat *Y);
void imat_copy_block(imat *dst, size_t dr, size_t dc, const imat *src, size_t sr, size_t sc, size_t rows, size_t cols, int h, int neg);
void imat_add(imat *C, const imat *A, const imat *B, int s);
void imat_points(imat *M);
int imat_relimbed(imat *R, const imat *M, int L2);
int imat_magnitudes(ub *r, const imat *M);
int imat_adjoint(imat *H, const imat *M);
int imat_product(imat *C, const imat *X, const imat *Y);
int imat_tri_inverse(imat *W, const imat *L);
int imat_tri_inverse_bound(ub *Z, int *ok, const imat *L, const imat *W, const ub *box);
int ub_matmul(ub *C, const ub *X, int xt, const ub *Y, int yt, size_t n);

typedef struct {
    int kind, arg;
} mexp_op;

typedef struct {           /* exp of one interval matrix, as phases of row tiles */
    size_t n, words;
    int L, parts, bounded, past, N, q, S; /* bounded: the kernel runs it; past: its norm bound reaches 2**60 */
    int64_t s;
    ub tail;               /* the Taylor remainder's bound */
    imat *pw;              /* B**1 .. B**q */
    imat m[2];             /* the running result S (m[S]) and the other product */
    imat_lines rows, cols;
    int64_t *c, *ec;       /* 1/k!, k = 0 .. N, as interval scalars */
    ub *rc;
    uint64_t *reach;       /* the closure of the pattern, n rows of `words` bits */
    mexp_op *ops;
    size_t nops, cap;
} mexp;

void mexp_clear(mexp *x);
void mexp_free(mexp *x);
int mexp_init(mexp *x, const imat *A, int *bounded);
size_t mexp_tiles(const mexp *x, size_t k);
void mexp_run(mexp *x, size_t k, size_t t);
void mexp_done(mexp *x, size_t k);
void mexp_run_all(mexp *x);
const imat *mexp_result(const mexp *x);
size_t mexp_products(const mexp *x);

typedef struct {           /* exponentials of a batch of matrices */
    size_t count, n;
    int L, parts, whole, started;
    imat *in, *out;        /* per matrix: the input, then the result */
    unsigned char *ok;     /* per matrix: whether it has a result (else no bound) */
    mexp cur;              /* larger matrices: the one in progress (mi), at phase k */
    size_t mi, k;
} mexp_batch;

void mexp_batch_free(mexp_batch *b);
int mexp_batch_init(mexp_batch *b, size_t count, size_t n, int L, int parts);
int mexp_batch_next(mexp_batch *b, size_t *tiles);
int mexp_batch_tile(mexp_batch *b, size_t t);

/* rational.c: exact fractions, reduced, the denominator positive (adapted from imath) */
typedef struct {
    bigint num, den;
} rat;

int big_gcd(bigint *r, const bigint *a, const bigint *b);
void rat_init(rat *x);
void rat_free(rat *x);
int rat_set(rat *x, const bigint *num, const bigint *den);
int rat_copy(rat *r, const rat *a);
int rat_add(rat *r, const rat *a, const rat *b);
int rat_mul(rat *r, const rat *a, const rat *b);
int rat_neg(rat *r, const rat *a);
int rat_inv(rat *r, const rat *a);
int rat_div(rat *r, const rat *a, const rat *b);
int rat_set_dyad(rat *x, const bigint *m, int64_t e);
int rat_set_si(rat *x, int64_t v);
int rat_is_zero(const rat *a);

typedef struct {           /* sum c[k] x**k, k < len: len 0 for 0, else c[len - 1] != 0 */
    rat *c;
    size_t len, cap;
} rpoly;

void rpoly_init(rpoly *p);
void rpoly_free(rpoly *p);
int rpoly_copy(rpoly *r, const rpoly *a);
int rpoly_set_term(rpoly *p, const rat *c, size_t k);
int rpoly_add(rpoly *r, const rpoly *a, const rpoly *b);
int rpoly_mul(rpoly *r, const rpoly *a, const rpoly *b);

typedef struct {           /* sum c[k] x**k with integer coefficients, k < len: len 0 for 0, else c[len - 1] != 0 */
    bigint *c;
    size_t len, cap;
} ipoly;

void ipoly_init(ipoly *p);
void ipoly_free(ipoly *p);
void ipoly_trim(ipoly *p);
int ipoly_zero(ipoly *p, size_t len);
int ipoly_copy(ipoly *r, const ipoly *a);
int ipoly_set_term(ipoly *p, const bigint *c, size_t k);
int ipoly_add(ipoly *r, const ipoly *a, const ipoly *b);
int ipoly_sub(ipoly *r, const ipoly *a, const ipoly *b);
int ipoly_mul(ipoly *r, const ipoly *a, const ipoly *b);
int ipoly_scale(ipoly *r, const ipoly *a, const bigint *c);
int ipoly_divrem_monic(ipoly *q, ipoly *r, const ipoly *a, const ipoly *g);
int ipoly_squarefree(ipoly *factors, size_t *count, const ipoly *f);
uint64_t mod_mul(uint64_t a, uint64_t b, uint64_t p);
uint64_t mod_pow(uint64_t a, uint64_t e, uint64_t p);
uint64_t big_mod(const bigint *a, uint64_t p);
int word_prime(uint64_t n);

/* functions.c: enclosures of ln 2, exp, log, pi, cos and sin (foundations.md, Lemmas Q, X, W, W3, Y, M and Z) */
int ln2_bounds(dyad *lo, dyad *hi, int64_t p);
int exp_bounds(dyad *lo, dyad *hi, bigint *n, const dyad *x, int64_t p);
int log_bounds(dyad *lo, dyad *hi, const bigint *m, const bigint *e, int64_t p);
int pi_bounds(dyad *lo, dyad *hi, int64_t p);
int cos_sin_bounds(dyad *c, dyad *s, const dyad *x, int64_t p);
int cos_sin_range(dyad *c, dyad *s, const dyad *lo, const dyad *hi, int64_t p);
int atan2_bounds(dyad *lo, dyad *hi, const dyad *b, const dyad *a, int64_t p);
int atan2_range(dyad *lo, dyad *hi, const dyad *a_lo, const dyad *a_hi, const dyad *b_lo, const dyad *b_hi, int64_t p);
int exp_end(dyad *r, const dyad *x, int64_t p, int up);
int exp_clamped(dyad *r, const dyad *x, int64_t p, int up);
int expm1_bounds(dyad *lo, dyad *hi, const dyad *x, int64_t p);
int log_end(dyad *r, const dyad *x, int64_t p, int up);
void exp_small(uint64_t *m, int64_t *e, uint64_t r, int64_t s, int up);
void exp_small3(uint64_t *m, int64_t *e, const uint64_t *r, int64_t s, int up);
int exp_near_one(dyad *r, int *ok, const dyad *x, int64_t p, int up);

/* formats.c: the rules of formats.py's definitions. Codes follow formats.py's orders: rounding
   modes as formats.Rounding lists them, float overflow modes as FLOAT_OVERFLOW, integer ones as
   INT_OVERFLOW, special-value schemes as _SPECIALS, value kinds as values._KINDS. */
#define ROUND_NEAREST_EVEN 0
#define ROUND_NEAREST_AWAY 1
#define ROUND_TOWARD_ZERO 2
#define ROUND_TOWARD_POSITIVE 3
#define ROUND_TOWARD_NEGATIVE 4

#define OVERFLOW_IEEE 0
#define OVERFLOW_SATURATE 1
#define OVERFLOW_NAN 2

#define INT_OVERFLOW_ERROR 0
#define INT_OVERFLOW_WRAP 1
#define INT_OVERFLOW_SATURATE 2

#define SPECIAL_IEEE 0
#define SPECIAL_FN 1
#define SPECIAL_FNUZ 2

#define VALUE_FINITE 0
#define VALUE_INFINITE 1
#define VALUE_NAN 2

/* floatfmt_special's encodings */
#define ENCODING_ZERO 0
#define ENCODING_INFINITY 1
#define ENCODING_NAN 2
#define ENCODING_MAX_FINITE 3

typedef struct {
    int64_t exp_bits, man_bits, bias, emin, emax, max_exp_field;
    int special;
    const bigint *nan[2]; /* the NaN encodings by sign when the definition gives them, else NULL */
} floatfmt;

int floatfmt_set(floatfmt *f, int64_t exp_bits, int64_t man_bits, int special, const int64_t *bias, int whole_bytes);
int floatfmt_copy(floatfmt *f, bigint own[2], const floatfmt *g);
int floatfmt_same(const floatfmt *f, const floatfmt *g);
int floatfmt_special(bigint *bits, const floatfmt *f, int which, int neg);
int floatfmt_decode(int *kind, int *neg, bigint *sig, int64_t *exp, const floatfmt *f, const bigint *bits);
void floatfmt_decode_word(int *kind, int *neg, uint64_t *sig, int64_t *exp, const floatfmt *f, uint64_t bits);
int floatfmt_encode(bigint *bits, const floatfmt *f, int kind, int neg, const bigint *a, int64_t e, int rnd, int ovf);
int encode_dyad(bigint *bits, const floatfmt *f, const dyad *x, int rnd, int ovf);
int floatfmt_encode_ratio(bigint *bits, const floatfmt *f, int neg, const bigint *a, const bigint *b, int rnd, int ovf);
int floatfmt_threshold(dyad *theta, dyad *largest, const floatfmt *f);
int intfmt_range(bigint *lo, bigint *hi, int64_t itemsize, int is_signed);
int intfmt_decode(bigint *v, const bigint *bits, int64_t itemsize, int is_signed);
int intfmt_encode(bigint *bits, int *fits, const bigint *v, int64_t itemsize, int is_signed, int ovf);
int round_integer(bigint *n, const bigint *num, const bigint *den, int rnd);

/* reading.c: arrays' elements as integers, and the parts of arrays' elements as values */
typedef struct {
    int is_int, is_signed; /* an integer format of itemsize bytes, else the float format f */
    int64_t itemsize;
    floatfmt f;
} partfmt;

typedef struct {
    int kind, neg; /* a VALUE_ kind and the sign */
    dyad v;        /* a finite value */
} value;

size_t part_size(const partfmt *p);
int bytes_load(bigint *b, const unsigned char *s, size_t n, int big_endian);
void bytes_store(unsigned char *s, size_t n, const bigint *b);
int part_read(value *x, const partfmt *p, const unsigned char *data, size_t i, int big_endian);
int part_write(unsigned char *data, size_t i, const partfmt *p, const value *x);
/* arrays' elements as Python scalars' encodings and as truth values (_array.py) */
uint64_t part_bits(const partfmt *p, const unsigned char *data, size_t i, int big_endian);
int part_float64(uint64_t *w, const floatfmt *f, const floatfmt *f64, int held, uint64_t bits);
int elements_nonzero(const partfmt *p, const unsigned char *data, size_t n, size_t components, int big_endian, int every);

/* The read kernel (reading.c): an operand's values as integers at one main exponent, values
   below the main range and non-finite ones flagged in place. */
#define READ_BLOCK 8 /* terms per summary block: the finest the product kernels use */
typedef struct {
    int64_t exponent, width;         /* the main exponent, and the largest unflagged slot's bits */
    size_t rows, cols, blocks;       /* blocks: READ_BLOCK-term blocks per row */
    uint64_t *slots;                 /* rows x cols: an integer (two's complement), or a flagged value's encoding */
    uint64_t *slots_hi;              /* with a main range above 62 bits: each integer's high word (NULL otherwise) */
    uint64_t *flagged;               /* a bit per slot */
    unsigned char *summary;          /* rows x blocks: 1 where the block holds a flagged slot */
    unsigned char *special_rows;     /* rows: 1 where the row holds NaN or an infinity */
    size_t flagged_count;
    partfmt pf;                      /* the values' format, an integer or a float one (its NaN encodings not kept) */
    floatfmt f;                      /* the float format (pf's) */
    unsigned char *flagged_rows;     /* rows: 1 where the row holds a flagged slot */
    int64_t *low, *top;              /* rows: over the row's finite nonzero values, the exponent of the lowest set bit and
                                        the least t with every magnitude below 2**t (both 0 when there is none) */
    uint64_t *negzero;               /* a bit per slot: a zero with the sign bit */
    uint64_t *max_sig;               /* rows: the largest finite magnitude, max_sig * 2**max_exp (max_sig odd; 0 when none) */
    int64_t *max_exp;
    uint64_t *absent;                /* a bit per slot of a coefficient operand: the coefficient rule leaves its term out (NULL: none) */
    int parts;                       /* 2 for an operand of a complex output part (operand_parts): its terms alternate two pairings of parts */
} operand;

void operand_init(operand *x);
void operand_free(operand *x);
int read_operand(operand *x, const partfmt *p, const unsigned char *data, int big_endian, size_t rows, size_t cols, size_t row_step,
                 size_t col_step, size_t inner, size_t outer_step, int64_t main_bits);
int operand_alloc(operand *x, const partfmt *p, size_t rows, size_t cols, int64_t main_bits, int any, int64_t top);
void operand_rows_top(int *any, int64_t *top, const partfmt *p, const unsigned char *data, int big_endian, size_t cols, size_t row_step, size_t col_step,
                      size_t inner, size_t outer_step, size_t r0, size_t r1);
void operand_fill(operand *x, const partfmt *p, const unsigned char *data, int big_endian, size_t row_step, size_t col_step, size_t inner, size_t outer_step,
                  size_t r0, size_t r1, int64_t *width, size_t *flagged);
int read_operand_given(operand *x, const partfmt *p, const unsigned char *data, int big_endian, size_t rows, size_t cols, size_t row_step,
                       size_t col_step, size_t inner, size_t outer_step, int64_t main_bits, const int64_t *given_top);
int scan_flagged(int64_t top, int64_t low, int any, int nonfinite, int64_t main_bits);
void scan_operand(int64_t *top, int64_t *low, int *any, int *nonfinite, const partfmt *p, const unsigned char *data, int big_endian, size_t rows,
                  size_t cols, size_t row_step, size_t col_step, size_t inner, size_t outer_step);
void element_decode(int *kind, int *neg, uint64_t *sig, int64_t *e, const partfmt *p, uint64_t bits);
int operand_parts(operand *re, operand *im, const operand *b, int coefficients);

/* operands.c: earlier results as operands, and formats holding others */
int part_radius(value *r, const value *x, const int64_t *emin);
int64_t flush_emin(const floatfmt *moved, int64_t compute_emin);
int64_t part_flush_emin(const partfmt *moved, int64_t compute_emin);
int part_marks(int flags, const value *v, const value *low, const value *tol);
int part_covers(const value *o, const value *lo, const value *hi, int flags);
int format_holds(int *holds, const partfmt *f, const partfmt *g);
void binary_holding(int64_t *exp_bits, int64_t *man_bits, int64_t bits, int64_t low, int64_t high);

typedef struct {                               /* one result's bounds for widest_run */
    const unsigned char *tol, *low, *high;     /* the tolerance (f64 parts), low and high (the parts' format) */
    int tol_big, low_big, high_big;
    const unsigned char *flags;                /* a byte per element */
} bounds_view;

int part_checks_run(unsigned char *out, int covers, const partfmt *p, const partfmt *f64, const unsigned char *a, int a_big, const unsigned char *lo,
                    int lo_big, const unsigned char *third, int third_big, const unsigned char *flags, int components, size_t k0, size_t k1);
int radius_parts_run(unsigned char *dst, const partfmt *p, const unsigned char *values, int values_big, const partfmt *f64, const unsigned char *radii,
                     int radii_big, const int64_t *emin, const int64_t *exact_emin, size_t k0, size_t k1);
int conversion_gaps_run(unsigned char *radii, unsigned char *flags, int *any, const partfmt *ip, const unsigned char *data, int big_endian,
                        const partfmt *fp, const partfmt *through, const partfmt *f64, size_t k0, size_t k1);
int widest_run(unsigned char *tol_out, unsigned char *low_out, unsigned char *high_out, unsigned char *flag_out, const partfmt *p, const partfmt *f64,
               const unsigned char *center, int center_big, const bounds_view *found, size_t n, int components, size_t k0, size_t k1, int hold, int meet);

typedef struct {             /* an earlier result's values and radii packed at one exponent (radius_packed) */
    partfmt p, f64;          /* the values' and the radii's formats (decoded only: no NaN encodings) */
    const unsigned char *values, *radii;
    int values_big, radii_big, has_emin;
    size_t vsize, rsize;     /* their parts' bytes */
    int64_t emin;            /* with has_emin: a flush to zero below 2**emin (part_radius) */
    unsigned char *ov, *orad, *ou; /* per element from base: the value and the radius (16 bytes each), whether the radius bounds nothing */
    size_t base;             /* the first element the outputs hold */
    int64_t e0;              /* the exponent, from rpack_fold */
} rpack;

typedef struct {             /* pass 1 over a range of elements */
    int any;
    int64_t e0, top;
} rpack_part_scan;

void rpack_init(rpack *x);
int rpack_scan(rpack_part_scan *s, const rpack *x, size_t i0, size_t i1);
void rpack_fold(rpack *x, const rpack_part_scan *parts, size_t n);
int rpack_fill(const rpack *x, size_t i0, size_t i1);

/* entries.c: exact values in ExactArray's storage (exact.py), and deciding roundings */
#define ENTRY_WIDTH 24
#define ENTRY_BITS 128 /* the midpoint's significand bits */
typedef struct {
    unsigned char flag;              /* the kind and the radius code */
    unsigned char mid[ENTRY_WIDTH]; /* the midpoint: a 128-bit significand and the word 2 e + sign */
} entry;

int entry_value(entry *x, int kind, int neg, const bigint *a, int64_t e);
int entry_ratio(entry *x, int neg, const bigint *num, const bigint *den);
void entries_conjugate(unsigned char *mids, const unsigned char *flags, size_t count);
int entry_interval(entry *x, int *wide, const dyad *lo, const dyad *hi);
int entry_read(int *kind, int *neg, bigint *m, int64_t *e, bigint *rm, int64_t *re, int *out_of_range, const entry *x);
int entry_bounds(dyad *lo, dyad *hi, int *none, const entry *x);
int decide_rounding(bigint *bits, entry *x, int *none, const floatfmt *f, int rnd, int ovf, const dyad *lo, const dyad *hi, int last);
int interval_rounding(bigint *bits, entry *x, int *none, const floatfmt *f, int rnd, int ovf, const dyad *lo, const dyad *hi);
int unit_rounding(bigint *bits, entry *x, int *none, const floatfmt *f, int rnd, int ovf, const dyad *lo, const dyad *hi, int neg);
int switch_point(dyad *b, int *none, const floatfmt *f, int rnd, int ovf, const dyad *lo, const dyad *hi);
int offset_rounding(bigint *bits, entry *x, int *none, const floatfmt *f, int rnd, int ovf, const dyad *clo, const dyad *chi,
                    const dyad *olo, const dyad *ohi, int64_t p, int last);

/* errors.c: Lemma 1's error units and its bound at a boundary, and Lemma 2's growth terms */
int error_units(dyad *rel, dyad *abs, const floatfmt *f, int rnd, int64_t ulps_num, int64_t ulps_den, int flush);
int growth_terms(dyad *gamma, dyad *constant, dyad *largest, int *bounded, const floatfmt *f, int rnd, int64_t depth,
                 int64_t roundings, int64_t w, int flush);
int growth_up(dyad *g, const dyad *r, int64_t d, int64_t w);
/* How a sum's terms enter it (any_order_counts, sum_bounds_init, product_bounds_run; gemm's beta c, gemm_c_terms): each
   rounded to the format on its own; each a value of the format, so none is rounded (foundations.md, Lemma U); or each an
   exact value that the model does not round and the format need not hold, so that an addition that takes one has an
   absolute part (add's terms with a unit alpha, add.md; gemm's beta c with a unit beta, gemm.md) */
#define TERMS_ROUNDED 0
#define TERMS_HELD 1
#define TERMS_EXACT 2
void any_order_counts(int64_t *depth, int64_t *roundings, int64_t n, int flush, int exact_terms);
/* Lemma 1 at a boundary: a rounding or function boundary's setting (boundaries.RoundTo; absent: !active), its units,
   and its bound with the format's range */
typedef struct {
    int active, rnd, flush;          /* flush: the setting's own (Lemma 1's flushing case without the option) */
    floatfmt f;
    int64_t ulps_num, ulps_den;
} round_to;

typedef struct {
    dyad ulps;               /* c ulps, at Lemma 1's top bit */
    int64_t emin, mantissa;
    int active, flush;       /* the boundary is set; Lemma 1's flushing case applies (exp_ulps) */
} round_units;

typedef struct {             /* Lemma 1 at a boundary with its range (foundations.md, Lemma 1) */
    int active, has_threshold, flush; /* flush: a result below 2**emin may be zero */
    dyad ulps, largest, threshold;
    int64_t emin, mantissa;
} round_bound;

int units_of(dyad *rel, dyad *abs, dyad *largest, const round_to *r, int flush);
int rnd_of(round_units *t, const round_to *r, int flush);
int boundary_error(dyad *err, const round_units *b, const dyad *high, const dyad *low);
void lean_init(round_bound *l);
void lean_free(round_bound *l);
int lean_of(round_bound *l, const round_to *r, int flush);
int grid_end(dyad *x, int64_t emin, int64_t mantissa, int up);
int lean_ends(dyad *lo, dyad *hi, int *unbounded, const round_bound *b, int64_t w);
int lean_ivl(ivl *x, const round_bound *b, int64_t w, int *unb);
/* a library function within some ulps of an exact value: the values it may return, and the bounds' shared steps */
typedef int (*library_cmp)(int *sign, const void *v, const bigint *a, const bigint *b);
int library_values(value *lowest, value *highest, int *over, library_cmp cmp, const void *v, const dyad *pt, int exact, const floatfmt *compute,
                   int64_t ulps_num, int64_t ulps_den);
int library_boundaries(round_bound *lib, round_bound *half, const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den);
int lean_or_left(ivl *x, const round_bound *b, int64_t w, int *unb);
int stored_radius(value *rad, int *unbounded, int *possible, const value *x, const unsigned char *radii, int radii_big, const unsigned char *marks,
                  size_t i, const partfmt *f64p, int64_t emin, int flush);
int nonfinite_reference(bigint *tol, int *found, const value *ref, const floatfmt *f64);
int clip_at_zero(bigint *tol, bigint *low, const bigint *high, const bigint *ref, const floatfmt *out, const floatfmt *f64);
int lean_overflows(const round_bound *b, const dyad *mag);
int lean_error(dyad *err, const dyad *lo, const dyad *hi, const round_bound *b, int *unb);

/* finish.c: the final rounding of outputs (Lemma 3). The flags of an output's non-finite values,
   as Bounds stores them; FLAG_ANY (no bound) only in what may reach a rounding. */
#define FLAG_PLUS_INF 1
#define FLAG_MINUS_INF 2
#define FLAG_NAN 4
#define FLAG_ALL 7
#define FLAG_ANY 8

int final_bounds(bigint *tol, bigint *low, bigint *high, int *flags, const floatfmt *out, const floatfmt *f64, int rnd, int ovf, int flush, int64_t compute_emin,
                 const dyad *x_lo, const dyad *x_hi, const bigint *reference, int64_t w, int possible);
int final_bounds_each(bigint *tol, bigint *low, bigint *high, int *flags, const floatfmt *out, const floatfmt *f64, int rnd, int ovf, int flush,
                      int64_t compute_emin, const dyad *x_lo, const dyad *x_hi, const bigint *reference, int64_t w, int possible);
int final_bounds_root(bigint *tol, bigint *low, bigint *high, int *flags, const floatfmt *out, const floatfmt *f64, int rnd, int ovf, int flush,
                      int64_t compute_emin, const dyad *x_lo, const dyad *x_hi, const bigint *reference, int64_t w, int possible);
int candidate_bounds(bigint *tol, bigint *low, bigint *high, int *flags, const floatfmt *out, const floatfmt *f64, int rnd, int ovf, int flush, int64_t compute_emin,
                     size_t n, const int *kinds, const int *negs, const bigint *nums, const bigint *dens, const bigint *reference);
int rounding_interval(dyad *lo, dyad *hi, int *flags, const floatfmt *f, int64_t w);
int int_bounds(bigint *tol, bigint *low, bigint *high, const floatfmt *f64, int64_t itemsize, int is_signed, int ovf, const bigint *lo,
               const bigint *hi, const bigint *ref);
int widest_part(bigint *tol, value *lo, value *hi, int *empty, int *flags, const floatfmt *f64, const value *c, size_t n,
                const value *tols, const value *los, const value *his, const int *part_flags, int hold);
int narrowest_part(bigint *tol, value *lo, value *hi, int *empty, int *flags, const floatfmt *f64, const value *c, size_t n,
                   const value *tols, const value *los, const value *his, const int *part_flags);

/* quotient.c: divide's reference, bounds and normal answer, for real, integer and complex operands (proofs/divide.md) */
int quotient_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *px, const unsigned char *x, int x_big,
                       const partfmt *py, const unsigned char *y, int y_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd,
                       int ovf);
int quotient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px, const unsigned char *x,
                    int x_big, const partfmt *py, const unsigned char *y, int y_big, const unsigned char *rx, int rx_big, const unsigned char *ry,
                    int ry_big, const unsigned char *mx, const unsigned char *my, size_t i0, size_t i1, const floatfmt *compute,
                    const floatfmt *held, int flush, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                    const unsigned char *refs, int64_t w,
                    const int64_t *read_emin);
int quotient_normal(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big,
                    size_t i0, size_t i1, const floatfmt *compute, const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd,
                    int ovf);
int complex_quotient_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *px, const unsigned char *x, int x_big,
                               const partfmt *py, const unsigned char *y, int y_big, size_t i0, size_t i1, const floatfmt *out, size_t size,
                               int rnd, int ovf);
int complex_quotient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px,
                            const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big, const unsigned char *rx,
                            int rx_big, const unsigned char *ry, int ry_big, const unsigned char *mx, const unsigned char *my, size_t i0, size_t i1,
                            const floatfmt *compute, int flush, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                            const unsigned char *refs, int64_t w,
                    const int64_t *read_emin);
int complex_quotient_normal(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y,
                            int y_big, size_t i0, size_t i1, const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf);
int quotient_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int which, int parts, const partfmt *pg,
                                const unsigned char *g, int g_big, const partfmt *px, const unsigned char *x, int x_big, const partfmt *pf,
                                const unsigned char *y, int y_big, size_t width, int reduction, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf);
/* The values one element can take before its final rounding, for candidate_bounds: at most three
   readings of each operand (as given, converted, flushed), each pair's exact value, its two
   roundings and a flushed zero. */
#define QUOTIENT_CANDIDATES 36
typedef struct {
    size_t n;
    int kinds[QUOTIENT_CANDIDATES], negs[QUOTIENT_CANDIDATES];
    bigint nums[QUOTIENT_CANDIDATES], dens[QUOTIENT_CANDIDATES];
} candidates;
int exact_quotient(int *kind, int *neg, bigint *num, bigint *den, const value *x, const value *y);
int encode_quotient(bigint *bits, const floatfmt *f, int kind, int neg, const bigint *num, const bigint *den, int rnd, int ovf);
int quotient_decode_value(value *x, const floatfmt *f, const bigint *bits);
int quotient_operand_readings(value *v, int *count, const value *x, const floatfmt *held, int64_t emin, int flush);
int quotient_add_candidate(candidates *c, int kind, int neg, const bigint *num, const bigint *den);
int quotient_add_rounded(candidates *c, const floatfmt *compute, int neg, const bigint *num, const bigint *den, int flush);
int complex_quotient_store(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const value *z, const floatfmt *out, size_t size,
                           int rnd, int ovf);
int quotient_add_dyad(candidates *c, const dyad *x, int flip, bigint *num, bigint *den);
int quotient_add_special(candidates *c, int kind, int neg, bigint *num, bigint *den);
int normal_reading(value *x, const partfmt *px, const floatfmt *held, const floatfmt *compute, int flush, bigint *bits);
int normal_special(value *r, int kind, int neg, const floatfmt *compute, bigint *bits);
int normal_round(value *r, const dyad *x, const floatfmt *compute, int flush, bigint *bits);
/* fl(a / b) and fl(a b) in the compute format by IEEE 754's rules, to nearest even (root.c); r is neither a nor b */
int normal_quotient(value *r, const value *a, const value *b, const floatfmt *compute, int flush, bigint *num, bigint *den, bigint *bits);
int normal_product(value *r, const value *a, const value *b, const floatfmt *compute, int flush, bigint *bits);
int complex_gradient_special(int *kinds, int *negs, int *zeros, int which, const value *g, const value *w);
int smith_normal_parts(unsigned char *enc, const value *z, const floatfmt *compute, int flush, const int64_t *emin, const floatfmt *out, size_t size,
                       int rnd, int ovf);

/* image.c: the exact-value operations (proofs/foundations.md, Exact-value operations): each function code's value, the
   image of its operands' boxes (Lemma Im) with the flags and the readings of a flush, measured from the reference
   (Lemma 3), and the gradient masks with their hulls (ops/_image.py calls them). */
#define IM_NEGATIVE 0
#define IM_ABS 1
#define IM_SIGN 2
#define IM_FLOOR 3
#define IM_CEIL 4
#define IM_TRUNC 5
#define IM_ROUND 6            /* ties to even */
#define IM_ROUND_AWAY 7       /* ties away from zero */
#define IM_FRAC 8             /* x - trunc(x) by IEEE 754's subtraction */
#define IM_MODF_FRAC 9        /* modf's fractional part: x's sign, and +-0 at +-inf */
#define IM_RELU 10
#define IM_SIGNBIT 11         /* from here to IM_NOT: a bool */
#define IM_ISNAN 12
#define IM_ISINF 13
#define IM_ISFINITE 14
#define IM_ISPOSINF 15
#define IM_ISNEGINF 16
#define IM_ISNORMAL 17
#define IM_ISSUBNORMAL 18
#define IM_ISINTEGER 19
#define IM_TRUTH 20           /* x != 0 */
#define IM_NOT 21
#define IM_IDENTITY 22        /* x itself, stored by the output format's rules (int_to_int, a bool's 0 and 1) */
#define IM_POPCOUNT 23
#define IM_BITNOT 24
#define IM_CLIP 25            /* (x, lo, hi), either bound absent: min(max(x, lo), hi); gradients of scalar bounds */
#define IM_CLIP_TENSOR 26     /* the same with tensor bounds' gradients */
#define IM_THRESHOLD 27       /* (x, t, v): x where x > t, else v */
#define IM_HARDSHRINK 28      /* (x, lambda): 0 where -lambda <= x <= lambda, else x */
#define IM_MAXIMUM 29
#define IM_MINIMUM 30
#define IM_FMAX 31
#define IM_FMIN 32
#define IM_COPYSIGN 33
#define IM_HEAVISIDE 34
#define IM_EQ 35              /* from here to IM_XOR: a bool */
#define IM_NE 36
#define IM_LT 37
#define IM_LE 38
#define IM_GT 39
#define IM_GE 40
#define IM_UNORDERED 41
#define IM_AND 42
#define IM_OR 43
#define IM_XOR 44
#define IM_BITAND 45
#define IM_BITOR 46
#define IM_BITXOR 47
#define IM_FMOD 48
#define IM_REMAINDER 49       /* fmod and one rounded addition: rounded once */
#define IM_IEEE_REMAINDER 50
#define IM_WHERE 51           /* (c, x, y) */
#define IM_MAX 52             /* reductions over a set: from here to IM_COUNT */
#define IM_MIN 53
#define IM_ALL 54
#define IM_ANY 55
#define IM_COUNT 56
#define IM_FDIM 57            /* x - y where x > y, rounded once; +0 elsewhere */
#define IM_CODES 58

#define IM_MASK_ZERO 1        /* a gradient's mask kinds: +0, selected whatever grad is */
#define IM_MASK_GRAD 2        /* grad, selected */
#define IM_MASK_NEG 4         /* -grad, selected */
#define IM_MASK_HALF 8        /* grad / 2, rounded once */
#define IM_MASK_PLUS 16       /* grad * 1 */
#define IM_MASK_MINUS 32      /* grad * -1 */
#define IM_MASK_TIMES_ZERO 64 /* grad * 0: a zero of grad's sign, NaN for an infinite or NaN grad */
#define IM_MASK_NAN 128       /* NaN */

typedef struct {                /* one operand of a function code, per element */
    partfmt p;                  /* the format of data, low and high */
    const unsigned char *data;  /* the values (the reference's); NULL: an absent operand (a bound of clip) */
    const unsigned char *low, *high, *flags; /* an earlier result's bounds; NULL: data is exact */
    int big, low_big, high_big;
    size_t count;               /* elements: 1 for an operand every output element reads */
    int conv, through;          /* an integer read in the float format cf, directly and with through through float32 too */
    floatfmt cf;
    int has_emin;               /* with a flush: values below 2**emin may be read as zeros of their sign */
    int64_t emin;
} im_operand;

typedef struct {                /* an output's format and settings */
    partfmt p;                  /* a bool is an unsigned byte holding 0 or 1 */
    int is_bool, rnd, ovf;      /* ovf: a float format's or an integer format's overflow code */
    int flush;                  /* a result below 2**emin may be a zero (R2) */
    int64_t emin;
    floatfmt compute;           /* remainder's addition is rounded to it, then to the output */
} im_out;

int image_reference(unsigned char *enc, unsigned char *eflags, unsigned char *mids, int code, int nops, const im_operand *ops, size_t i0,
                    size_t i1, const im_out *out, int readings);
int image_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int code, int nops, const im_operand *ops,
                 size_t i0, size_t i1, const im_out *out, const floatfmt *f64, const unsigned char *refs, int64_t w);
int image_grad_reference(unsigned char *enc, unsigned char *eflags, unsigned char *mids, int code, int which, int nops, const im_operand *ops,
                         const im_operand *g, size_t i0, size_t i1, const im_out *out, int readings);
int image_grad_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, unsigned char *masks, int code,
                      int which, int nops, const im_operand *ops, const im_operand *g, size_t i0, size_t i1, const im_out *out,
                      const floatfmt *f64, const unsigned char *refs);
int image_quotient_grad_sum(unsigned char *enc, unsigned char *eflags, unsigned char *mids, int code, const im_operand *ops, const im_operand *g,
                            const int64_t *positions, size_t width, size_t i0, size_t i1, const im_out *out);
int image_reduce_reference(unsigned char *enc, unsigned char *eflags, unsigned char *mids, int code, int scan, const im_operand *x,
                           const int64_t *positions, size_t width, size_t i0, size_t i1, const im_out *out, int readings);
int image_reduce_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int code, int scan,
                        const im_operand *x, const int64_t *positions, size_t width, size_t i0, size_t i1, const im_out *out,
                        const floatfmt *f64, const unsigned char *refs);
int image_receivers(unsigned char *ref, unsigned char *may, int64_t *ties, int code, int rule, const im_operand *x, const int64_t *positions,
                    size_t width, size_t i0, size_t i1, int readings, int flush);
/* round with decimals (proofs/rounding_integer.md, round with decimals): the reference (RD_REFERENCE), the default
   chain's value at the normal readings (RD_CHAIN) and its bounds joined with the reference (RD_BOUNDS), and the kernel's
   sequence with the constants cs (RD_FORMULA, the first constant; RD_FORMULA_BOUNDS, every one, not joined) */
#define RD_REFERENCE 0
#define RD_CHAIN 1
#define RD_BOUNDS 2
#define RD_FORMULA 3
#define RD_FORMULA_BOUNDS 4
int image_round_decimals(unsigned char *a, unsigned char *b, unsigned char *c, unsigned char *d, int mode, const im_operand *x, int64_t decimals,
                         const unsigned char *cs, size_t ncs, size_t i0, size_t i1, const im_out *out, const floatfmt *f64, const unsigned char *refs);

typedef struct {                /* a reduction's gradient receivers as pairs, grown as they are found */
    int64_t *out, *at;          /* the output's number and the receiving element's position */
    unsigned char *kind, *may;  /* the reference's share (0 none, 1 grad, 2 grad / k) and what the boxes allow (1 a share, 2 none) */
    size_t n, cap;
} im_pairs;

#define IM_WINDOW_DIMS 8        /* the most dimensions a pool's window may have */

void im_pairs_init(im_pairs *p);
void im_pairs_free(im_pairs *p);
int image_receiver_pairs(im_pairs *p, int64_t *ties, int code, int rule, int scan, const im_operand *x, const int64_t *positions, size_t width,
                         size_t i0, size_t i1, int readings, int flush);
int image_pair_groups(int64_t *order, int64_t *places, int64_t **hist, size_t *top, const int64_t *at, size_t npairs, size_t size);
int image_windows(int64_t *dst, size_t i0, size_t i1, int64_t plane, int ndim, const int64_t *outs, const int64_t *widths, const int64_t *coords,
                  const int64_t *offsets, const int64_t *strides);

/* root.c: sqrt's and rsqrt's reference, bounds and normal answer, and their backwards' (proofs/sqrt.md, proofs/rsqrt.md) */
#define ROOT_SQRT 0
#define ROOT_RSQRT 1        /* 1 / sqrt(x) in two rounded steps */
#define ROOT_RSQRT_DIRECT 2 /* one library function: bounds only */
int root_offset_store(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                      const dyad *offset, int neg, const dyad *num, const dyad *den, int zero_neg);
int root_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int op, const partfmt *px, const unsigned char *x, int x_big,
                   size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf);
int root_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int op, const partfmt *px,
                const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                const floatfmt *compute, const floatfmt *held, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out,
                const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w);
int root_normal(unsigned char *enc, int op, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute,
                const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd, int ovf);
int root_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int op, const partfmt *pg, const unsigned char *g,
                            int g_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size,
                            int rnd, int ovf);
int root_backward_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int op, const partfmt *pg,
                         const unsigned char *g, int g_big, const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rg,
                         int rg_big, const unsigned char *rx, int rx_big, const unsigned char *mg, const unsigned char *mx, size_t i0, size_t i1,
                         const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64,
                         size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w);
int root_backward_normal(unsigned char *enc, int op, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *px,
                         const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute, int flush, const floatfmt *out,
                         size_t size, int rnd, int ovf);
/* estimate.c: the vector path of PyTorch's Linux ARM bfloat16 reciprocal and rsqrt (proofs/reciprocal.md, proofs/rsqrt.md) */
#define ESTIMATE_RECIPROCAL 0
#define ESTIMATE_RSQRT 1
uint32_t recip_estimate32(uint32_t b, int flush);
uint32_t estimate_bfloat16(int op, uint32_t h, int flush);
int estimate_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int op, const partfmt *px,
                    const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                    int flush, const floatfmt *f64, int rnd, int ovf, const unsigned char *refs, int64_t w);
void estimate_values(unsigned char *enc, int op, const unsigned char *x, int x_big, size_t i0, size_t i1, int flush);
#define ROOT_SQRT_POLAR 3 /* the polar method for a complex square root: bounds only */
int complex_root_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int op, const partfmt *px, const unsigned char *x,
                           int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf);
int complex_root_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int op, const partfmt *pg, const unsigned char *g,
                                    int g_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out,
                                    size_t size, int rnd, int ovf);
int complex_root_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int op, const partfmt *px,
                        const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                        const floatfmt *compute, int flush, const int64_t *units, const floatfmt *out, const floatfmt *f64, size_t size, int rnd,
                        int ovf, const unsigned char *refs, int64_t w);
int complex_root_normal(unsigned char *enc, int op, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1,
                        const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf);

/* elementary_complex.c: the complex models' real library functions, each with its own ulps */
#define L_EXP 0
#define L_EXPM1 1
#define L_LOG 2
#define L_LOG1P 3
#define L_COS 4
#define L_SIN 5
#define L_TAN 6
#define L_SINH 7
#define L_COSH 8
#define L_TANH 9
#define L_HYPOT 10
#define L_ATAN2 11
#define L_SQRT 12
#define L_COUNT 13

/* elementary.c: the elementary and special functions' reference, bounds and normal answer, and their gradients' reference
   (proofs/exp.md, proofs/log.md, proofs/erf.md, proofs/erfc.md) */
#define FN_EXP 0
#define FN_LOG 1
#define FN_EXPM1 2
#define FN_LOG1P 3
#define FN_TANH 4
#define FN_SIGMOID 5
#define FN_ERF 6
#define FN_ERFC 7
#define FN_ERFCX 8
#define FN_LGAMMA 9
#define FN_DIGAMMA 10
#define FN_SIN 11
#define FN_COS 12
#define FN_COUNT 13
#define FN_PSI_BASE 200 /* polygamma(n): FN_PSI_BASE + n, n >= 1 */
#define FN_PSI_MAX 100000
#define FN_EXACT 100    /* internal: a value that is its argument, exactly */
#define FN_DTANH 101    /* internal: 1 - tanh(x)**2 */
#define FN_DSIGMOID 102 /* internal: s (1 - s) with s = sigmoid(x) */
#define FN_DERF 103     /* internal: erf's derivative, 2 / sqrt(pi) e**(-x x) */
#define FN_DERFC 104    /* internal: erfc's derivative, -2 / sqrt(pi) e**(-x x) */
#define FN_DERFCX 105   /* internal: erfcx's derivative, 2 x erfcx(x) - 2 / sqrt(pi) */
#define FN_NSIN 106     /* internal: cos's derivative, -sin(x) */
#define FN_IGP 120       /* internal: the regularized incomplete gamma P(a, x), two operands */
#define FN_IGQ 121       /* internal: Q(a, x) = 1 - P(a, x) */
#define FN_DIGP 122      /* internal: P's derivative in x, x**(a - 1) e**(-x) / Gamma(a) */
#define FN_DIGQ 123      /* internal: Q's derivative in x, its negation */
#define FN_POW 124       /* internal: the real power x**y, two operands */
#define FN_DPOWX 125     /* internal: pow's derivative in x, y x**(y - 1) */
#define FN_DPOWY 126     /* internal: pow's derivative in y, x**y log x */
#define FN_ATAN2 127     /* internal: atan2(y, x), two operands, y first (proofs/inverse_trig.md) */
#define FN_HYPOT 128     /* internal: hypot(x, y) = sqrt(x**2 + y**2), two operands (proofs/reciprocal_trig.md) */
#define FN_XLOGY 133     /* internal: x log(y), two operands, 0 at x = 0 but for a NaN y (proofs/xlogy.md) */
#define FN_XLOG1PY 134   /* internal: x log1p(y), as xlogy (proofs/xlog1py.md) */
#define FN_LOGADDEXP 129   /* internal: log(e**a + e**x), two operands (proofs/logaddexp.md); fval's x is max(a, x), its a d */
#define FN_LOGADDEXP2 130  /* internal: log2(2**a + 2**x) (proofs/logaddexp2.md) */
#define FN_DLOGADDEXP 131  /* internal: logaddexp's derivative in a, 1 / (1 + e**(x - a)) */
#define FN_DLOGADDEXP2 132 /* internal: logaddexp2's derivative in a, 1 / (1 + 2**(x - a)); also its factor at fval's x = x - a */
#define FN_RATIO 107     /* internal: an exact rational |num| c / den, den odd */
#define FN_FAR 108       /* internal: a point beyond every format, which stands for a value past it */
#define FN_POWER 109     /* internal: a transcendental or irrational power term (power.c's power_bounds) */
/* The compositions (activation.c; their own entry points, not function_bounds's): forward values and derivatives */
#define FN_GELU 140      /* (x / 2) erfc(-x / sqrt 2) */
#define FN_GELUT 141     /* gelu's tanh form, (x / 2)(1 + tanh(sqrt(2 / pi)(x + 0.044715 x**3))) */
#define FN_SILU 142      /* x / (1 + e**-x) */
#define FN_SOFTPLUS 143  /* log(1 + e**(beta x)) / beta, with fval's a the beta */
#define FN_DGELU 144     /* internal: gelu's derivative */
#define FN_DGELUT 145    /* internal: the tanh form's derivative */
#define FN_DSILU 146     /* internal: silu's derivative */
#define FN_DSOFTPLUS 147 /* internal: softplus's derivative, sigmoid(beta x) */
#define FN_IS_ACTIVATION(fn) ((fn) >= FN_GELU && (fn) <= FN_DSOFTPLUS)
#define FN_GELUC 148     /* internal: erfc(-x / sqrt 2), gelu's C */
#define FN_GELUTC 149    /* internal: 1 + tanh(w), the tanh form's C */
#define FN_LOG1PE 150    /* internal: log1p(x) for a dyadic x >= 0 of any magnitude */
/* The sequences (activation.c; the compositions' entry points): each forward code f with its derivative's code f + 1
   (proofs/log_sigmoid.md, proofs/softsign.md, proofs/hard_sigmoid.md, proofs/hard_swish.md, proofs/tanhshrink.md,
   proofs/elu.md, proofs/mish.md, proofs/logit.md, proofs/sinc.md) */
#define FN_LOGSIGMOID 172  /* softplus at beta = -1, fval's a; its derivative's value at x = -inf is 1 */
#define FN_DLOGSIGMOID 173 /* internal: sigmoid(-x) */
#define FN_SOFTSIGN 174    /* x / (1 + |x|) */
#define FN_DSOFTSIGN 175   /* internal: 1 / (1 + |x|)**2 */
#define FN_HARDSIGMOID 176 /* clamp(x + 3, 0, 6) / 6 */
#define FN_DHARDSIGMOID 177 /* internal: 1 / 6 inside (-3, 3), a selected +0 outside */
#define FN_HARDSWISH 178   /* x clamp(x + 3, 0, 6) / 6 */
#define FN_DHARDSWISH 179  /* internal: (2 x + 3) / 6 inside (-3, 3), 1 from 3 up, a selected +0 from -3 down */
#define FN_TANHSHRINK 180  /* x - tanh(x) */
#define FN_DTANHSHRINK 181 /* internal: tanh(x)**2 */
#define FN_ELU 182         /* scale x for x > 0, K expm1(input_scale x) otherwise; fval's a holds K = alpha scale, scale, input_scale */
#define FN_DELU 183        /* internal: scale for x > 0, K input_scale e**(input_scale x) otherwise */
#define FN_MISH 184        /* x tanh(log(1 + e**x)) */
#define FN_DMISH 185       /* internal: T + x s (1 - T**2) */
#define FN_SINC 186        /* sin(pi x) / (pi x), 1 at 0 */
#define FN_DSINC 187       /* internal: (cos(pi x) - sinc(x)) / x, 0 at 0 */
#define FN_SINPIX 189      /* internal: sin(pi x), sinc's normal answer's step */
#define FN_SEQ_FIRST FN_LOGSIGMOID
#define FN_SEQ_LAST FN_SINPIX
#define FN_IS_SEQUENCE(fn) ((fn) >= FN_SEQ_FIRST && (fn) <= FN_SEQ_LAST)
#define FN_SELECTED 199    /* internal: a gradient the kernels select as +0 for every g (forward_at's mark) */
#define FN_PLUS_ZERO 198   /* internal: a zero factor whose product with a finite g is +0 (PyTorch's g - g; forward_at's mark) */
/* The functions of one library call (proofs/hyperbolic.md, proofs/reciprocal_trig.md, proofs/inverse_trig.md,
   proofs/inverse_hyperbolic.md, proofs/exp2_log2.md, proofs/deg2rad.md): real inputs, through function_reference,
   function_bounds, function_normal, and function_gradient_bounds */
#define FN_COSH 20
#define FN_SINH 21
#define FN_TAN 22
#define FN_ATAN 23
#define FN_EXP2 24
#define FN_EXP10 25
#define FN_LOG2 26
#define FN_LOG10 27
#define FN_ASIN 28
#define FN_ACOS 29
#define FN_ASINH 30
#define FN_ACOSH 31
#define FN_ATANH 32
#define FN_SEC 33
#define FN_CSC 34
#define FN_COT 35
#define FN_SECH 36
#define FN_CSCH 37
#define FN_COTH 38
#define FN_DEG2RAD 39
#define FN_RAD2DEG 40
#define FN_LN2X 41  /* x ln 2: a step of exp2's and log2's backward */
#define FN_LN10X 42 /* x ln 10: a step of log10's backward */
#define FN_SINPI 43 /* sin(2 pi x / u), the period u a nonzero rational (proofs/trig_pi.md) */
#define FN_COSPI 44
#define FN_TANPI 45
#define FN_LOGIT 46  /* log(x / (1 - x)) (proofs/logit.md); its reference takes eps's clamp bounds */
#define FN_LOGITC 47 /* logit at a clamped argument: a box with an end at 0 or 1 gives that end's infinity and a bound */
#define FN_REAL_FIRST FN_COSH
#define FN_REAL_LAST FN_LOGITC
#define FN_IS_REAL(fn) ((fn) >= FN_REAL_FIRST && (fn) <= FN_REAL_LAST)
#define FN_DTAN 160   /* internal: tan's derivative, 1 / cos(x)**2 */
#define FN_DEXP2 161  /* internal: exp2's derivative, 2**x ln 2 */
#define FN_DEXP10 162 /* internal: exp10's derivative, 10**x ln 10 */
#define FN_DLOG2 163  /* internal: log2's derivative, 1 / (x ln 2) */
#define FN_DLOG10 164 /* internal: log10's derivative, 1 / (x ln 10) */
#define FN_DSECH 165  /* internal: -sech(x) tanh(x) */
#define FN_DCSCH 166  /* internal: -csch(x) coth(x) */
#define FN_DCOTH 167  /* internal: -csch(x)**2 */
#define FN_DSEC 168   /* internal: sec(x) tan(x) */
#define FN_DCSC 169   /* internal: -csc(x) cot(x) */
#define FN_DCOT 170   /* internal: -1 / sin(x)**2 */
#define FN_PI 171     /* internal: |x| pi for a dyadic x */
#define FN_DSINPI 190 /* internal: sinpi's derivative, (2 pi / u) cos(2 pi x / u) */
#define FN_DCOSPI 191 /* internal: cospi's derivative, -(2 pi / u) sin(2 pi x / u) */
#define FN_DTANPI 192 /* internal: tanpi's derivative, (2 pi / u) / cos(2 pi x / u)**2 */
#define FN_PIRATIO 193 /* internal: |x| pi 2 |Du| / |Nu| for a dyadic x and the period u = Nu / Du */
#define FN_IS_DERIVATIVE(fn) (((fn) >= FN_DTAN && (fn) <= FN_DCOT) || ((fn) >= FN_DSINPI && (fn) <= FN_DTANPI))
#define FN_IS_TRIGPI(fn) (((fn) >= FN_SINPI && (fn) <= FN_TANPI) || ((fn) >= FN_DSINPI && (fn) <= FN_PIRATIO))
#define EXP_FAR_BITS 21 /* exp of |t| >= 2**21 is past 2**+-EXACT_LIMIT: beyond every format, and every factor a format holds */
int elem_bounds(dyad *lo, dyad *hi, int *ok, int fn, const dyad *x, int64_t p);
int trig_pi_angle(dyad *t_lo, dyad *t_hi, const dyad *a_lo, const dyad *a_hi, const dyad *n, int64_t w);
int trig_pi_bounds(dyad *lo, dyad *hi, int *ok, int fn, const dyad *a, const dyad *n, const dyad *scale, int64_t p);
int function_product_model(int fn); /* the functions whose default gradient is fl(g D~), through function_gradient_bounds */
int function_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *pg, const unsigned char *g, int g_big,
                       const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf,
                       int64_t cap, const dyad *param, size_t *at);
int function_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const partfmt *px,
                    const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                    const floatfmt *compute, const floatfmt *held, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out,
                    const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, const dyad *period, int64_t cap,
                    size_t *at);
int function_normal(unsigned char *enc, int fn, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute,
                    const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd, int ovf, const dyad *period, int64_t cap, size_t *at);
int function_correct(value *r, int fn, const value *x, const floatfmt *compute, const floatfmt *out, int flush, int64_t cap);
int function_gradient_normal(unsigned char *enc, int fn, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *px, const unsigned char *x,
                             int x_big, size_t i0, size_t i1, const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf,
                             const dyad *period, int64_t cap, size_t *at);
int activation_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const dyad *beta, const partfmt *px,
                      const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                      const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64, size_t size,
                      int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at);
int activation_normal(unsigned char *enc, int fn, const dyad *beta, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *px,
                      const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute, int flush, const floatfmt *out, size_t size,
                      int rnd, int ovf, int64_t cap, size_t *at);
int activation_gradient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const dyad *beta,
                               const partfmt *pg, const unsigned char *g, int g_big, const unsigned char *rg, int rg_big, const unsigned char *mg,
                               const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx,
                               size_t i0, size_t i1, const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out,
                               const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at);
int erf_polynomial_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px, const unsigned char *x,
                          int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1, const floatfmt *compute,
                          int flush, int64_t eu_num, int64_t eu_den, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                          const unsigned char *refs, int64_t w, size_t *at);
int erfcx_squared_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px, const unsigned char *x,
                         int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1, const floatfmt *compute,
                         int flush, int64_t eu_num, int64_t eu_den, int64_t fu_num, int64_t fu_den, const floatfmt *out, const floatfmt *f64, size_t size,
                         int rnd, int ovf, const unsigned char *refs, int64_t w, size_t *at);
int function_gradient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const partfmt *pg,
                             const unsigned char *g, int g_big, const unsigned char *rg, int rg_big, const unsigned char *mg, const partfmt *px,
                             const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                             const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64,
                             size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, const dyad *period, int64_t cap, size_t *at);
/* special.c: the special functions' enclosures (foundations.md, Lemma D) */
#define SP_ERF 0
#define SP_ERFC 1
#define SP_DERF 2 /* erf's derivative factor 2 / sqrt(pi) e**(-x x) */
#define SP_ERFCX 3
#define SP_DERFCX 4 /* erfcx's derivative 2 x erfcx(x) - 2 / sqrt(pi), in magnitude */
int sqrt_pi_bounds(dyad *lo, dyad *hi, int64_t p);
/* activation.c: the compositions' enclosures (proofs/gelu.md, proofs/silu.md, proofs/softplus.md) */
#define ACT_GELU 0
#define ACT_GELUT 1
#define ACT_SILU 2
#define ACT_SOFTPLUS 3
#define ACT_DGELU 4
#define ACT_DGELUT 5
#define ACT_DSILU 6
#define ACT_DSOFTPLUS 7
#define ACT_GELU_C 8  /* erfc(-x / sqrt 2) */
#define ACT_GELUT_C 9 /* 1 + tanh(w) */
int activation_point(dyad *lo, dyad *hi, int which, const dyad *x, const dyad *beta, int64_t p);
int activation_box(dyad *lo, dyad *hi, int which, const dyad *xl, const dyad *xh, const dyad *beta, int64_t p);
int log1p_any_end(dyad *r, const dyad *e, int64_t p, int up);
int exp_side(dyad *r, int *inf, const dyad *a, int64_t q, int up);
int softplus_model_end(dyad *r, const dyad *t, const dyad *t_ulp, const dyad *cu, int64_t pc, int64_t w, int up);
int box_product(dyad *lo, dyad *hi, const dyad *al, const dyad *ah, const dyad *bl, const dyad *bh, int64_t q);
int abs_range(dyad *al, dyad *ah, const dyad *xl, const dyad *xh);
int sequence_point(dyad *lo, dyad *hi, int fn, const dyad *x, const dyad *params, int64_t p);
int logaddexp_bounds(dyad *lo, dyad *hi, int base2, const dyad *m, const dyad *d, int64_t p);
int logaddexp_factor_end(dyad *r, int base2, const dyad *k, int64_t q, int up);
int logaddexp_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int which, const partfmt *pg, const unsigned char *g,
                                 int g_big, const partfmt *pa, const unsigned char *a, int a_big, const partfmt *pb, const unsigned char *b, int b_big,
                                 size_t width, int reduction, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf);
int tanh_end(dyad *r, const dyad *a, int64_t q, int up);
int mish_derivative_box(dyad *lo, dyad *hi, const dyad *xl, const dyad *xh, int64_t p);
int erf_series(dyad *lo, dyad *hi, const dyad *x, int64_t p);
int erfc_fraction(dyad *lo, dyad *hi, const dyad *x, int64_t p);
int special_ends(dyad *lo, dyad *hi, int which, const dyad *x, int64_t p);
int lgamma_bounds(dyad *lo, dyad *hi, const dyad *x, int64_t p);
int lgamma_star_bounds(dyad *lo, dyad *hi, const dyad *x, int64_t p);
int psi_bounds(dyad *lo, dyad *hi, int n, const dyad *x, int64_t p);
int igamma_bounds(dyad *lo, dyad *hi, int *far, int *far_neg, int *ok, int q, const dyad *a, const dyad *x, int64_t p);
/* power.c: |x|**y (foundations.md, Lemma P2) */
#define POW_FAR_SHIFT 21                       /* past every format: |log2 |x|**y| above 2**POW_FAR_SHIFT */
#define POW_FAR_BITS ((int64_t)1 << POW_FAR_SHIFT) /* 2 EXACT_LIMIT, so that a factor of a format keeps it past */
#define POW_DYADIC 0                           /* d */
#define POW_RATIO 1                            /* d / den, den odd and > 1 */
#define POW_FAR 2                              /* beyond 2**POW_FAR_BITS (far 1) or below 2**-POW_FAR_BITS (far 2) */
#define POW_ENCLOSE 3                          /* irrational, or past the exact size: exp(y log |x|) */
typedef struct {
    int kind, far;
    dyad d, den;
} pow_kind;
void pow_kind_init(pow_kind *c);
void pow_kind_free(pow_kind *c);
int pow_classify(pow_kind *c, const dyad *x, const dyad *y, int64_t cap);
int power_bounds(dyad *lo, dyad *hi, const pow_kind *c, const dyad *x, const dyad *y, const dyad *s, int with_log, int64_t p);
int igamma_derivative_bounds(dyad *lo, dyad *hi, int *far, int *far_neg, int *ok, const dyad *a, const dyad *x, int64_t p);
/* elementary.c: the two-operand functions' kernels (P, Q, pow; fn their code, or a derivative's with g) */
#define BINARY_SCALAR_HALF 1 /* pow's exponent is a scalar: sqrt's and rsqrt's signs at x = -0 are allowed for 0.5, -0.5 */
int binary_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *pg, const unsigned char *g, int g_big,
                     const partfmt *pa, const unsigned char *a, int a_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1,
                     const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int binary_function_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, int options, const partfmt *pa,
                           const unsigned char *a, int a_big, const unsigned char *ra, int ra_big, const unsigned char *ma, const partfmt *px,
                           const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                           const floatfmt *compute, const floatfmt *held, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out,
                           const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at);
int binary_normal(unsigned char *enc, int fn, const partfmt *pa, const unsigned char *a, int a_big, const partfmt *px, const unsigned char *x,
                  int x_big, size_t i0, size_t i1, const floatfmt *compute, const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd,
                  int ovf, int64_t cap, size_t *at);
/* xlogy and xlog1py (fn FN_XLOGY, FN_XLOG1PY; proofs/xlogy.md, proofs/xlog1py.md): which XLOGY_VALUE, fl(a L~(y)) with L~
   the logarithm (log1p) within ulps, a zero a giving +0, and with m (not NULL) PyTorch's grad_x mask, +0 where m is 0 and
   y at or below the domain's edge; which XLOGY_GRAD_Y, grad_y's chain fl(a fl*(m / s)), a = g, m = x, s = y or fl(1 + y).
   XLOGY_FORMULA holds L~ to the compute format's range (the method formula); else it has no exponent limit. */
#define XLOGY_VALUE 0
#define XLOGY_GRAD_Y 1
#define XLOGY_FORMULA 1
int xlogy_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int which, int fn, int options, const partfmt *pa,
                 const unsigned char *a, int a_big, const unsigned char *ra, int ra_big, const unsigned char *ma, const partfmt *py,
                 const unsigned char *y, int y_big, const unsigned char *ry, int ry_big, const unsigned char *my, const partfmt *pm,
                 const unsigned char *m, int m_big, const unsigned char *rm, int rm_big, const unsigned char *mm, size_t i0, size_t i1,
                 const floatfmt *compute, const floatfmt *held, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64,
                 size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at);
int xlogy_normal(unsigned char *enc, int which, int fn, const partfmt *pa, const unsigned char *a, int a_big, const partfmt *py, const unsigned char *y,
                 int y_big, const partfmt *pm, const unsigned char *m, int m_big, size_t i0, size_t i1, const floatfmt *compute, const floatfmt *held,
                 int flush, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int binary_gradient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const partfmt *pg,
                           const unsigned char *g, int g_big, const unsigned char *rg, int rg_big, const unsigned char *mg, const partfmt *pa,
                           const unsigned char *a, int a_big, const unsigned char *ra, int ra_big, const unsigned char *ma, const partfmt *px,
                           const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                           const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64,
                           size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, int formula, int64_t log_num,
                           int64_t log_den, const floatfmt *mid, size_t *at);
int binary_gradient_normal(unsigned char *enc, int fn, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *pa, const unsigned char *a,
                           int a_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute, int flush,
                           const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
/* softmax.c: softmax, log_softmax and logsumexp over rows (proofs/logsumexp.md, proofs/softmax.md, proofs/log_softmax.md) */
enum { SM_LOGSUMEXP, SM_SOFTMAX, SM_LOG_SOFTMAX, SM_GRAD_LOG_SOFTMAX, SM_GRAD_LOGSUMEXP, SM_KINDS };
enum { SM_RECIPROCAL = 1, SM_STORED_EXP = 2, SM_STORED_SUM = 4, SM_PRODUCTS = 8 }; /* a named algorithm's methods; SM_PRODUCTS is the backward's */
int softmax_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int kind, int methods, const partfmt *px,
                   const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t r0, size_t r1, size_t n,
                   const floatfmt *compute, const floatfmt *held, const floatfmt *stored, int flush, int64_t exp_num, int64_t exp_den,
                   int64_t log_num, int64_t log_den, int normal, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                   const unsigned char *refs, int64_t w);
int softmax_normal(unsigned char *enc, int kind, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n,
                   const floatfmt *compute, const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap,
                   size_t *at);
int softmax_backward_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int kind, int methods,
                            const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx,
                            const unsigned char *gd, int g_big, const unsigned char *rgd, int rg_big, const unsigned char *mg, size_t r0, size_t r1,
                            size_t n, const floatfmt *compute, const floatfmt *stored, const floatfmt *wide, int flush, int64_t exp_num,
                            int64_t exp_den, int64_t log_num, int64_t log_den, int normal, const floatfmt *out, const floatfmt *f64, size_t size,
                            int rnd, int ovf, const unsigned char *refs, int64_t w);
int softmax_backward_normal(unsigned char *enc, int kind, const partfmt *px, const unsigned char *x, int x_big, const unsigned char *gd,
                            int g_big, size_t r0, size_t r1, size_t n, const floatfmt *compute, const floatfmt *wide, int flush, const floatfmt *out,
                            size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int softmax_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int kind, const partfmt *px, const unsigned char *x, int x_big,
                      const partfmt *pg, const unsigned char *g, int g_big, size_t r0, size_t r1, size_t n, const floatfmt *out, size_t size, int rnd,
                      int ovf, int64_t cap, size_t *at);
int weight_ends(dyad *lo, dyad *hi, const dyad *x, int64_t p);
typedef struct { /* a reference's outputs, written element by element: encodings, entry flags and midpoints */
    unsigned char *enc, *flags, *mids;
    const floatfmt *out;
    size_t size;
    int rnd, ovf;
    bigint bits, none, num, den, k;
} sm_store;
void sm_store_init(sm_store *s, unsigned char *enc, unsigned char *flags, unsigned char *mids, const floatfmt *out, size_t size, int rnd, int ovf);
void sm_store_free(sm_store *s);
typedef struct { /* log_softmax_grad_row's work space for rows of up to n elements */
    size_t n;
    dyad *wlo, *whi;
    unsigned char *pending;
    dyad G, Wlo, Whi, a, b, t, u, d, minus;
} lsg_scratch;
int lsg_scratch_init(lsg_scratch *w, size_t n);
void lsg_scratch_free(lsg_scratch *w);
int log_softmax_grad_row(sm_store *s, size_t base, lsg_scratch *w, const value *xs, const value *gs, size_t n, const dyad *den, int64_t cap,
                         size_t *at);
/* losses.c: the losses' references that no existing call forms (proofs/losses.md) */
int loss_weight_sum(value *W, const partfmt *pw, const unsigned char *w, int w_big, size_t m);
int loss_quotient(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *pa, const unsigned char *a, int a_big, const partfmt *pb,
                  const unsigned char *b, int b_big, const unsigned char *starts, const value *Wv, int negate, size_t o0, size_t o1,
                  const floatfmt *out, size_t size, int rnd, int ovf);
enum { CE_INDEX, CE_PROBS }; /* cross_entropy's targets: class indexes or probabilities */
typedef struct {
    const partfmt *px;           /* the input as rows of k elements along the class axis */
    const unsigned char *x;
    int x_big;
    size_t k;
    int form;                    /* CE_INDEX or CE_PROBS */
    const unsigned char *target; /* CE_INDEX: per row a class, or -1 for an ignored sample (native int64) */
    const partfmt *pq;           /* CE_PROBS: the target probabilities, rows of k */
    const unsigned char *q;
    int q_big;
    const partfmt *pw;           /* the k class weights, or w NULL */
    const unsigned char *w;
    int w_big;
    int smooth;                  /* label smoothing e > 0 (ce_problem_scalars) */
    value c1e, ev;               /* C (1 - e) and e */
} ce_problem;
typedef struct {                 /* one part's partial sums: flags of its terms that are not finite, the exact E and [lo, hi] */
    int nan, pinf, ninf, inexact;
    dyad E, lo, hi;
} ce_part;
int ce_problem_scalars(ce_problem *pr, const dyad *e);
void ce_problem_free(ce_problem *pr);
void ce_part_init(ce_part *q);
void ce_part_free(ce_part *q);
int ce_partial(ce_part *parts, const ce_problem *pr, size_t r0, size_t r1, int64_t p);
int ce_finish(unsigned char *enc, unsigned char *flags, unsigned char *mids, int *decided, const ce_part *parts, const ce_problem *pr, const value *D,
              int64_t p, const floatfmt *out, size_t size, int rnd, int ovf);
int ce_rows_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const ce_problem *pr, size_t r0, size_t r1, const floatfmt *out,
                      size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int ce_grad_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const ce_problem *pr, const partfmt *pg, const unsigned char *g,
                      int g_big, const value *D, size_t r0, size_t r1, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int loss_scaled_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *px, const unsigned char *x, int x_big,
                          const dyad *sn, const dyad *sd, int add, size_t i0, size_t i1, size_t size, int ovf);
int loss_scaled_normal(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, const dyad *sn, const dyad *sd, int add,
                       const floatfmt *c, int flush, size_t i0, size_t i1, size_t size, int ovf);

/* bags.c: embedding_bag's mean backward reference past int64 (proofs/embedding_bag.md, The backward) */
int bag_mean_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *pg, const unsigned char *g, int g_big,
                       const floatfmt *out, size_t dim, const int64_t *start, const int64_t *bag, const int64_t *n, size_t i0, size_t i1,
                       size_t size, int rnd, int ovf);
int loss_scaled_bounds(unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px, const unsigned char *lo, int lo_big,
                       const unsigned char *hi, int hi_big, const unsigned char *marks, const dyad *sn, const dyad *sd, int add, const floatfmt *c,
                       int flush, size_t i0, size_t i1, size_t size, int ovf);
/* rootsum.c: classes of square roots (foundations.md, Sums of square roots) */
typedef struct {
    size_t count, classes, cap;
    size_t *cls;           /* per value: its class */
    size_t *rep;           /* per class: its first value */
    int *key;              /* per value: what a square product must share */
    dyad *v;               /* the values */
    dyad *root;            /* per value: sqrt(v_0 v) exactly, v_0 its class's first (v itself for the first) */
} rootclasses;

void rootclasses_init(rootclasses *x);
void rootclasses_free(rootclasses *x);
int rootclasses_add(rootclasses *x, size_t *cls, const dyad *v);
/* hypot's gradients (proofs/reciprocal_trig.md, The backward): which 0 grad_x, 1 grad_y, each the sum over its `width`
   consecutive copies of g n / hypot(x, y) (n = x or y) */
int hypot_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int which, const partfmt *pg, const unsigned char *g,
                             int g_big, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big,
                             size_t width, int reduction, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf);
/* logsum.c: xlogy's and xlog1py's grad_x (which 0, 1: proofs/xlogy.md, proofs/xlog1py.md, The backward), each the sum over
   its `width` consecutive copies of g log(z), z = y or 1 + y, +0 where x is 0 and z at most 0 */
int xlogy_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int which, const partfmt *pg, const unsigned char *g,
                             int g_big, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big,
                             size_t width, int reduction, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf);

/* normalize.c: rms_norm, layer_norm and batch_norm (proofs/rms_norm.md, proofs/layer_norm.md, proofs/batch_norm.md) */
enum { NORM_RMS, NORM_CENTERED, NORM_GIVEN, NORM_MODES };
int norm_reference(unsigned char *enc, unsigned char *fl, unsigned char *mid, int mode, const partfmt *px, const unsigned char *x, int x_big,
                   size_t r0, size_t r1, size_t n, const partfmt *pw, const unsigned char *w, int w_big, const unsigned char *b, int b_big,
                   int per_row, const unsigned char *mean, const unsigned char *var, int stats_big, const dyad *eps, const floatfmt *out,
                   size_t size, int rnd, int ovf);
int norm_gradient_reference(unsigned char *enc, unsigned char *fl, unsigned char *mid, int mode, const partfmt *px, const unsigned char *x,
                            int x_big, const unsigned char *g, int g_big, size_t r0, size_t r1, size_t n, const partfmt *pw,
                            const unsigned char *w, int w_big, int per_row, const unsigned char *var, int stats_big, const dyad *eps,
                            const floatfmt *out, size_t size, int rnd, int ovf);
/* the rows' denominators and sums that the weight's per-column sums share, made once */
typedef struct {
    size_t rows;
    dyad *den, *S1;
    unsigned char *bad; /* a row with a value that is not finite, or V <= 0 */
} norm_rows;
int norm_rows_init(norm_rows *s, size_t rows);
void norm_rows_free(norm_rows *s);
int norm_rows_fill(norm_rows *s, int mode, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n, const dyad *eps);
int norm_weight_gradient_reference(unsigned char *enc, unsigned char *fl, unsigned char *mid, int mode, const partfmt *px, const unsigned char *x,
                                   int x_big, const unsigned char *g, int g_big, const norm_rows *s, size_t n, int per_row, size_t i0, size_t i1,
                                   const partfmt *pw, const unsigned char *mean, const unsigned char *var, int stats_big, const dyad *eps,
                                   const floatfmt *out, size_t size, int rnd, int ovf, unsigned char *undecided, size_t span);
int norm_weight_gradient_exact(unsigned char *enc, unsigned char *fl, unsigned char *mid, int mode, const partfmt *px, const unsigned char *x,
                               int x_big, const unsigned char *g, int g_big, const norm_rows *s, size_t n, const unsigned char *only,
                               const floatfmt *out, size_t size, int rnd, int ovf, size_t span);
int norm_running_reference(unsigned char *enc, unsigned char *fl, unsigned char *mid, int variance, const partfmt *px, const unsigned char *x,
                           int x_big, size_t r0, size_t r1, size_t n, const unsigned char *running, int running_big, const dyad *mom,
                           const floatfmt *out, size_t size, int rnd, int ovf, size_t group);
/* elementary_complex.c: the same functions of a complex argument */
int complex_pow_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *pz, const unsigned char *z, int z_big,
                          const partfmt *pw, const unsigned char *wv, int w_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd,
                          int ovf, int64_t cap, int product, size_t *at);
int complex_function_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *px, const unsigned char *x,
                               int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int complex_pow_zero_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int method, const partfmt *pz,
                            const unsigned char *z, int z_big, const unsigned char *rz, int rz_big, const unsigned char *mz, const partfmt *pw,
                            const unsigned char *wv, int w_big, const unsigned char *rw, int rw_big, const unsigned char *mw, size_t i0, size_t i1,
                            const floatfmt *compute, int flush, const int64_t *units, const floatfmt *mid, const floatfmt *out, const floatfmt *f64,
                            size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w);
int complex_function_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, int method,
                            const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx,
                            size_t i0, size_t i1, const floatfmt *compute, int flush, const int64_t *units, const floatfmt *out, const floatfmt *f64,
                            size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w);
int complex_function_gradient_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *pg, const unsigned char *g,
                                        int g_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out,
                                        size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int complex_logsumexp_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *px, const unsigned char *x, int x_big,
                                size_t r0, size_t r1, size_t n, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
/* the normal answers of the complex elementary functions and of complex logsumexp (elementary_complex.c) */
int complex_function_normal(unsigned char *enc, int fn, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1,
                            const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int complex_logsumexp_normal(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n,
                             const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int complex_logsumexp_gradient_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *pg, const unsigned char *g,
                                         int g_big, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n,
                                         const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at);
int complex_logsumexp_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int method, const partfmt *px,
                             const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t r0, size_t r1,
                             size_t n, const floatfmt *compute, int flush, const int64_t *units, const floatfmt *out, const floatfmt *f64, size_t size,
                             int rnd, int ovf, const unsigned char *refs, int64_t w);

/* fft.c: discrete Fourier transforms' reference and tolerance (proofs/fft.md). The scale codes: 1, 1/n, 1/sqrt(n). */
#define FFT_NORM_ONE 0
#define FFT_NORM_N 1
#define FFT_NORM_SQRT 2
/* The most transformed axes a block has. */
#define FFT_MAX_DIMS 64
/* The kinds: fft and ifft; rfft and ihfft (the half spectrum of a real input); irfft and hfft (real outputs). */
#define FFT_KIND_C2C 0
#define FFT_KIND_HALF 1
#define FFT_KIND_REAL 2
/* The butterflies' tables: the complex passes, the real passes (a real input), and the backward real passes (real outputs). */
#define FFT_TABLE_COMPLEX 0
#define FFT_TABLE_REAL 1
#define FFT_TABLE_C2R 2
int cos_sin_turn(dyad *c, dyad *s, uint64_t k, uint64_t N, int64_t p);
/* A backward's options on a transform's outputs (proofs/fft.md, Backward): only the real parts, and the weights c_k on
   the Hermitian axis (the outputs there doubled exactly before their rounding). */
#define FFT_REAL_PARTS 1
#define FFT_WEIGHTED 2
/* A transform's geometry (fft_geom_init): the transformed axes' lengths, what each reads and keeps and its strides in
   the input and output arrays, the output array's lengths on them (full: the outputs past the transform's are +0), the
   batch axes' sizes and strides, the blocks (batch indices) B, the kept outputs per block and their parts, and the
   input and output arrays' elements. */
typedef struct {
    int d, kind, parts, nb, options, oparts;
    size_t n[FFT_MAX_DIMS], in_len[FFT_MAX_DIMS], in_stride[FFT_MAX_DIMS], out_len[FFT_MAX_DIMS], out_stride[FFT_MAX_DIMS], full[FFT_MAX_DIMS];
    size_t b_len[FFT_MAX_DIMS], b_in[FFT_MAX_DIMS], b_out[FFT_MAX_DIMS];
    size_t B, kept, inputs, outputs;
} fft_geom;
int fft_geom_init(fft_geom *g, int ndim, const size_t *shape, int d, const int *axes, const size_t *n, const size_t *full, int kind, int parts,
                  int options);
void fft_layout_blocks(unsigned char *dst, const unsigned char *src, const fft_geom *g, size_t parts, size_t unit);
/* One large block's reference in stages whose tiles run on several threads (fft.c). */
typedef struct fft_staged fft_staged;
int fft_staged_new(fft_staged **out, const partfmt *pf, const unsigned char *data, int big_endian, const fft_geom *g, int sigma, int norm,
                   const floatfmt *fmt, size_t size, int rnd, int ovf, int64_t start, size_t b);
int fft_staged_next(fft_staged *X, size_t *tiles);
int fft_staged_tile(fft_staged *X, size_t t);
void fft_staged_result(const fft_staged *X, unsigned char *enc, unsigned char *eflags, unsigned char *mids);
void fft_staged_free(fft_staged *X);
void fft_staged_sizes(const fft_staged *X, size_t *slots, size_t *size);
int fft_radix_defaults(int table, uint64_t f, int64_t *D, int64_t *C, int64_t *mass);
int fft_reference_blocks(unsigned char *enc, unsigned char *eflags, unsigned char *mids, const partfmt *pf, const unsigned char *data,
                         int big_endian, const fft_geom *g, int sigma, int norm, const floatfmt *out, size_t size, int rnd, int ovf, int64_t start,
                         size_t b0, size_t b1);
/* One range's sums of a block's inputs for its tolerance (fft_tolerance_sums): the finite parts' mass M (W's for irfft
   and hfft) and the radii's R, both rounded up, and whether a part is non-finite or a radius unbounded; with squares
   (a named algorithm's, proofs/fft.md, Algorithms) also N2, the sum of the finite inputs' squared moduli, and R2, of the
   entries' squared radii (W's, each times c_k**2), rounded up. */
typedef struct {
    dyad M, R, N2, R2;
    int nonfinite, unbounded;
} fft_sums;
size_t fft_sum_ranges(const fft_geom *g);
int fft_tolerance_sums(fft_sums *out, const partfmt *pf, const unsigned char *data, int big_endian, const fft_geom *g, const partfmt *rf,
                       const unsigned char *radii, int radii_big, const floatfmt *F, int flush, const floatfmt *outf, size_t b, size_t r0,
                       size_t r1, int squares);
/* A plan's codes (fft_tolerance_blocks; proofs/fft.md, Algorithms): per transformed axis its path and its count of passes,
   then each pass, a radix (0, f) or a Bluestein pass (1, p, n2, k, and n2's k radices); the paths complex (0), the real
   passes (1), and the packed form (2), real only on the last axis. */
int fft_tolerance_blocks(unsigned char *tol, unsigned char *low, unsigned char *high, unsigned char *flags, const partfmt *pf,
                       const unsigned char *data, int big_endian, const fft_geom *g, const partfmt *rf,
                       const unsigned char *radii, int radii_big, int norm, const floatfmt *F, int flush, int64_t ulps_num,
                       int64_t ulps_den,
                       const floatfmt *out, size_t size, const floatfmt *f64, int rnd, int ovf, const unsigned char *eflags,
                       const unsigned char *emids, const unsigned char *refs, size_t b0, size_t b1, size_t o0, size_t o1,
                       const fft_sums *given, const int64_t *plan, size_t plan_len);
/* A plan's error model (proofs/fft.md, Algorithms, The error model): relative and absolute, |error| <= relative M +
   absolute before the final rounding, M the inputs' mass (W's for real outputs). */
int fft_error_model(dyad *relative, dyad *absolute, int d, const size_t *n, int kind, int real_in, int norm, const floatfmt *F, int flush,
                    int64_t ulps_num, int64_t ulps_den, const int64_t *plan, size_t plan_len);

/* triangular.c: solve_triangular's reference for lower-triangular systems, in phases of tiles (tref_next) */
typedef struct {
    size_t count, n, k;          /* count systems, n x n, k columns each */
    int parts, unit, rnd, ovf, t_big, b_big;
    partfmt in, out;             /* the inputs' and the output's part formats */
    unsigned char *T, *B;        /* copies of the inputs' bytes: T count x n x n, B count x n x k, parts interleaved */
    unsigned char *enc;          /* the output's encodings, count x n x k x parts */
    entry *entries;
    size_t size;                 /* bytes per output part */
    int phase;                   /* tref_next's: 0 before the first */
    unsigned char *open;         /* per column: 0 decided, 1 open, 2 for the exact substitution alone */
    size_t *list, listn;         /* the current phase's columns or matrices */
    ub **Z;                      /* per matrix: Z >= |T^-1| (n x n), or NULL; held at each distinct A's first copy */
    size_t *zsrc;                /* per copy: the copy holding its A's Z */
} tref;

/* triangular.c: the backward's reference, one batch per tile */
typedef struct {
    size_t count, n, k;
    int parts, unit, rnd, ovf, t_big, b_big, g_big;
    partfmt in, out;
    unsigned char *T, *B, *G;          /* lower systems' T and b, and the output gradient g, in the kernel's order */
    unsigned char *enc_b, *enc_a;      /* grad_B (count x n x k x parts) and grad_A (count x n x n x parts) */
    entry *ent_b, *ent_a;
    size_t size;
    int keep;                          /* keep y's enclosures and states for the sum over B's copies */
    dyad *kl, *kh;                     /* y's BW-bit enclosure per slot (count x n x k x parts) */
    unsigned char *ks;                 /* y's state per element (count x n x k) */
    size_t nb, k0, copies;             /* the sum: B indices, columns per copy, copies */
    int64_t *cp;                       /* per copy: its tile, its first column there, its B index */
    unsigned char *enc_s;              /* the sum's grad_B (nb x n x k0 x parts) */
    entry *ent_s;
} tback;

int tback_init(tback *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, int rnd, int ovf,
               const unsigned char *T, int t_big, const unsigned char *B, int b_big, const unsigned char *G, int g_big, int keep);
int tback_tile(tback *x, size_t m);
int tback_sum_init(tback *x, size_t nb, size_t k0, size_t copies, const int64_t *tile, const int64_t *col, const int64_t *bidx);
int tback_sum_tile(tback *x, size_t t);

/* padic.c: M y = b exactly for an integer N x N matrix M and N x K right-hand sides b, y = num / den per column
   (num N x K, den K, initialized by the caller), verified; *singular where M is singular */
int padic_solve(bigint *num, bigint *den, int *singular, const bigint *M, const bigint *b, size_t N, size_t K);

/* triangular.c: the forward bound of grad_B summed over broadcast copies of B */
int tsum_bounds(unsigned char *tol, unsigned char *low, unsigned char *high, unsigned char *flags, size_t count, size_t nb, size_t cells,
                const int64_t *of, const partfmt *out, const partfmt *f64, const floatfmt *compute, int flush, int rnd, int ovf, const unsigned char *R,
                int r_big, const unsigned char *Tl, int t_big, const unsigned char *F, const unsigned char *ref, int ref_big, size_t e0, size_t e1);
void tback_free(tback *x);

/* triangular.c: solve_triangular's forward bound (Lemma Fb), one column per tile */
typedef struct {
    size_t count, n, k;
    int parts, unit, flush, rnd, ovf, t_big, b_big, r_big, rt_big, rb_big;
    partfmt in, out, f64;
    floatfmt c;
    unsigned char *T, *B, *R;    /* lower systems' T and b, and the reference's encodings */
    unsigned char *rt, *rb;      /* the inputs' radii (float64 parts), or NULL */
    unsigned char *tol, *low, *high, *flags;
    struct sum_bounds *bounds;
    dyad kq, rcp, eta;
    ub **Z;                      /* per matrix: Z >= |T^-1| (n x n, only its lower triangle used), or NULL: <T> instead;
                                    held at each distinct A's first copy */
    size_t *zsrc;                /* per copy: the copy holding its A's Z */
    unsigned char *zrev;         /* per holder: Z given for the reversed adjoint system (read Z[n-1-j][n-1-i]) */
} ttol;

int ttol_init(ttol *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, const partfmt *f64,
              const floatfmt *compute, int flush, int rnd, int ovf, const unsigned char *T, int t_big, const unsigned char *B, int b_big,
              const unsigned char *R, int r_big, const unsigned char *rt, int rt_big, const unsigned char *rb, int rb_big);
int ttol_tile(ttol *x, size_t t);
int ttol_matrix(ttol *x, size_t m);
int ttol_set_z(ttol *x, size_t m, const unsigned char *z, int rev);
int ttol_sources(ttol *x, const int64_t *src);
int tref_sources(tref *x, const int64_t *src);
const ub *ttol_z(const ttol *x, size_t m);
int tref_z(const tref *x, size_t m, const ub **z);
void ttol_free(ttol *x);
int tref_init(tref *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, int rnd, int ovf,
              const unsigned char *T, int t_big, const unsigned char *B, int b_big);
size_t tref_next(tref *x);
int tref_tile(tref *x, size_t t);
int holds_short(const dyad *lo, const dyad *hi, dyad *t);
void tref_free(tref *x);

/* steps.c: the residual check of recurrences, step by step (foundations.md, Lemma Rc) */
#define STEP_OUTSIDE 0
#define STEP_COVERED 1
#define STEP_FLAGS 2 /* the check does not apply: judged by the forward bounds' flags */
typedef struct {
    size_t count, n, k;
    int parts, unit, flush, standard, t_big, b_big, x_big; /* standard: 0 normal, 1 any order, 2 and 3 index order (3 fused) */
    partfmt in, out;
    floatfmt c;                  /* the compute format */
    unsigned char *T, *B, *X;    /* lower systems' T and b (the inputs' format) and the output x' (the output's) */
    unsigned char *status;       /* a STEP_ status per element, count x n x k */
    struct sum_bounds *bounds;   /* per row i: the bounds' constants for its sum */
    dyad kq, rcp, eta;           /* the quotient's part: kq (gamma(2), or kappa u), 1 / (1 - kq), eta */
    partfmt f64;                 /* the radii's format */
    unsigned char *rt, *rb;      /* the inputs' radii (float64 parts), or NULL: inputs given as results */
    int rt_big, rb_big, wide;    /* wide: the compute format differs from the output's (its rounding's terms) */
    dyad du, deta;               /* the output's rounding: delta(v) = du |v| + deta */
} tcheck;

int tcheck_init(tcheck *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, const floatfmt *compute,
                int flush, int standard, const unsigned char *T, int t_big, const unsigned char *B, int b_big, const unsigned char *X, int x_big,
                const partfmt *f64, const unsigned char *rt, int rt_big, const unsigned char *rb, int rb_big);
int tcheck_tile(tcheck *x, size_t t);
void tcheck_free(tcheck *x);
int tcheck_quotient(dyad *kq, dyad *rcp, dyad *eta, const floatfmt *compute, int flush, int parts);

/* steps.c: the triangular backward's grad_A check, one row per tile */
typedef struct {
    size_t count, n, k, group;   /* group: the columns of one broadcast copy (k for one copy) */
    int parts, unit, flush, standard, y_big, x_big, a_big, wide;
    partfmt out;
    floatfmt c;
    unsigned char *Y, *X, *A;    /* grad_B and X (count x n x k), grad_A (count x n x n), the output's format, kernel order */
    unsigned char *status;       /* count x n x n */
    struct sum_bounds *bounds;   /* the k-term sums' constants */
    dyad du, deta;
} pcheck;

int pcheck_init(pcheck *x, size_t count, size_t n, size_t k, size_t group, int parts, int unit, const partfmt *out, const floatfmt *compute, int flush, int standard,
                const unsigned char *Y, int y_big, const unsigned char *X, int x_big, const unsigned char *A, int a_big);
int pcheck_tile(pcheck *x, size_t t);
void pcheck_free(pcheck *x);
/* steps.c: the Cholesky backward's check, one batch per tile */
typedef struct {
    size_t count, n;
    int parts, flush, l_big, g_big, d_big, rg_big, wide;
    partfmt out, gin, f64;                /* L's and grad_A's format, gL's, and the radii's */
    floatfmt c;                           /* the compute format */
    unsigned char *L, *G, *D, *rg, *status; /* L (lower form), grad_A, gL (lower form), gL's radii or NULL; per element */
} bcheck;

int bcheck_init(bcheck *x, size_t count, size_t n, int parts, const partfmt *out, const partfmt *gin, const partfmt *f64, const floatfmt *compute, int flush,
                const unsigned char *L, int l_big, const unsigned char *G, int g_big, const unsigned char *D, int d_big, const unsigned char *rg, int rg_big);
int bcheck_tile(bcheck *x, size_t m);
int grad_bound(ub *B, int *bounded, const ub *aL, const ub *aG, const ub *agL, const ub *aM2, const ub *arg, size_t n, int parts, const floatfmt *compute,
               const floatfmt *out, int flush);
void bcheck_free(bcheck *x);
/* steps.c: the Cholesky check, one row per tile */
typedef struct {
    size_t count, n;
    int parts, flush, standard, a_big, l_big, ra_big, wide;
    partfmt in, out, f64;
    floatfmt c;
    unsigned char *A, *L, *ra, *status;   /* A and the implementation's lower L' (count x n x n), A's radii or NULL */
    struct sum_bounds *bounds;            /* per column j: its sums' constants */
    dyad kq, rcp, eta, root, du, deta;
} ccheck;

int ccheck_init(ccheck *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, const floatfmt *compute, int flush, int standard,
                const unsigned char *A, int a_big, const unsigned char *L, int l_big, const partfmt *f64, const unsigned char *ra, int ra_big, int64_t ulps_num,
                int64_t ulps_den);
int ccheck_quotient(dyad *kq, dyad *rcp, const floatfmt *compute, int64_t ulps_num, int64_t ulps_den);
int quotient_absolute(dyad *r, int *flags, const dyad *lo, const dyad *ad, const dyad *as, const dyad *ay, const dyad *eta, const floatfmt *f);
int ccheck_tile(ccheck *x, size_t t);
void ccheck_free(ccheck *x);
int ptol_run(unsigned char *tol, unsigned char *low, unsigned char *high, unsigned char *flags, size_t count, size_t n, size_t k, size_t group, int parts, int unit,
             const partfmt *out, const partfmt *f64, const floatfmt *compute, int flush, int rnd, int ovf, const unsigned char *ry, int ry_big,
             const unsigned char *ty, int ty_big, const unsigned char *rx, int rx_big, const unsigned char *tx, int tx_big, const unsigned char *ra,
             int ra_big, size_t t0, size_t t1);

/* sums.c: bounds on sums accumulated in a float format (Lemmas S, O and A) */
typedef struct {
    int bounded;              /* Lemma 2's form applies */
    dyad half_r, c_s, g;      /* Lemma S: N half_r + c_s + moved g */
    dyad gamma, constant;     /* Lemma A, Lemma 2's form (where bounded): gamma mass + constant + moved */
    dyad cap_r, cap_g, cap_c; /* Lemma A, capped: mass cap_r + moved cap_g + cap_c */
} sum_units;

typedef struct sum_bounds {
    int64_t n, emin;             /* emin: with flush, a factor below 2**emin reads as zero (the moved terms) */
    int exact_terms, has_infinity, flush;
    sum_units units[2];          /* Lemmas S and A with every rounding, and without the root's (foundations.md, The root's rounding) */
    dyad any_r, any_g, any_c;    /* B_any (Lemma O (c)): mass any_r + moved any_g + any_c */
    dyad side_g;                 /* a side's reach over any tree: its terms' magnitudes side_g + any_c (Lemma O (g)) */
    dyad unit_r, unit_a;         /* r and a */
    dyad theta;                  /* the overflow threshold */
} sum_bounds;

int sum_bounds_init(sum_bounds *b, const floatfmt *f, int flush, int64_t n, int64_t depth, int exact_terms, int64_t w);
void sum_bounds_free(sum_bounds *b);
int sum_bounds_normal(dyad *lo, dyad *hi, int *checked, int *flags, const sum_bounds *b, const bigint *s, const bigint *mass, const bigint *N,
                      const bigint *moved, int64_t e, int root);
int sum_bounds_any_order(dyad *lo, dyad *hi, int *flags, const sum_bounds *b, const bigint *s, const bigint *mass, const bigint *moved, int64_t e,
                         int root);
int sum_bounds_tree(dyad *lo, dyad *hi, int *flags, const sum_bounds *b, const bigint *s, const bigint *mass, const bigint *N, const bigint *moved,
                    const bigint *deviation, const bigint *largest, int64_t e, int root);

/* product.c: the product kernel's quantities per output element */
#define PRODUCT_SUM 0   /* the exact sum */
#define PRODUCT_MASS 1  /* and the magnitude sum and the moved magnitudes */
#define PRODUCT_NODES 2 /* and N: twice the mass plus the largest node sum of index order and lanes 2 and 4 */
typedef struct {
    int kind, neg;              /* VALUE_FINITE, or the IEEE value of a sum with a non-finite term */
    int64_t e;                  /* the quantities are integers times 2**e */
    bigint s, mass, N, moved;
    bigint dev;                 /* the inputs' radii's deviation (Results as inputs), counted in mass, N and moved */
    void *scratch;              /* the running sums of a named order */
    size_t scratch_size;
} product_sums;

typedef struct {
    size_t count;               /* a named order's internal nodes: node n covers terms lo[n] .. hi[n] - 1 */
    size_t *lo, *hi;
} product_order;

void product_sums_init(product_sums *r);
void product_sums_free(product_sums *r);
int product_order_sequential(product_order *o, size_t k);
int product_order_blocked(product_order *o, size_t k, size_t b);
int product_order_pairwise(product_order *o, size_t k);
int product_order_given(product_order *o, const unsigned char *nodes, size_t count, size_t k);
int64_t product_order_depth(int kind, size_t k, size_t b);
void product_order_free(product_order *o);
int64_t product_main_bits(size_t terms, int wide);
/* Lemma L's lane combinations: the largest node sum, in two's-complement words and in dyadics */
void lane_nodes_words(uint64_t *r, const uint64_t *t, unsigned has, int L, size_t n, uint64_t *scratch);
int lane_nodes_dyad(dyad *r, const dyad *t, unsigned has, int L);
/* lane_combine_dyad's combinations (a mask of them): in order, pairwise, folded again and again, folded once then in order */
enum { LANES_IN_ORDER = 1, LANES_PAIRWISE = 2, LANES_FOLDED = 4, LANES_FOLD_ONCE = 8 };
int lane_combine_dyad(dyad *r, const dyad *t, unsigned long has, int L, unsigned orders);
int operand_dyad(dyad *r, int *kind, const operand *x, size_t at);
void slot_value(int *kind, int *neg, uint64_t *sig, int64_t *e, const operand *x, size_t at);
int product_finite_terms(product_sums *r, const operand *a, size_t i, const operand *b, size_t j, int flush, int64_t emin);
int product_element(product_sums *r, const operand *a, size_t i, const operand *b, size_t j, int what, int flush, int64_t emin,
                    const product_order *order);
int product_zero_sign(const operand *a, size_t i, const operand *b, size_t j, int rnd);
void element_decode_slot(int *kind, int *neg, uint64_t *sig, int64_t *e, const operand *x, size_t at);
int product_deviation(product_sums *r, int *unbounded, product_sums *t, const operand *a, const operand *ra, size_t i, const operand *b,
                      const operand *rb, size_t j, int reached);
void product_reach(int *unbounded, int *flags, const operand *a, const operand *ra, const unsigned char *marks, size_t i, const operand *b, size_t j);
int product_inf_signs(int *allowed, int *boxed, const operand *a, const operand *ra, size_t i, const operand *b, const operand *rb, size_t j, int flip);
int product_zero_meets(int *meets, const operand *a, const operand *ra, size_t i, const operand *b, const operand *rb, size_t j, int flush,
                       int64_t emin);
typedef struct {             /* alpha's application on a term's path (gemm.md, Overflow): |sigma| > 0, and the format's r and a; where */
    dyad sigma, r, a;        /* the part has two channels (two), alpha folded into an operand element whose parts are at most X */
    dyad fold_mul, fold_add; /* is at most fold_mul X + fold_add (gemm_fold) */
    int two;
} term_scale;
int product_terms(int *flags, dyad *plus, dyad *minus, dyad *mass, dyad *moved, size_t counts[2], const operand *a, const operand *ra, size_t i,
                  const operand *b, const operand *rb, size_t j, const dyad *theta, int flush, int64_t emin, const term_scale *scale);
int product_term_parts(dyad *pos, dyad *neg, unsigned char *leaf, const operand *a, const operand *ra, size_t i, const operand *b, const operand *rb,
                       size_t j, const dyad *theta);
/* product_few_terms' most values: each of the two terms rounded with either tie rule or unrounded (3 ways each), and
   each of those 9 sums rounded with either tie rule or unrounded (3 values each) */
#define PRODUCT_FEW_MAX (3 * 3 * 3)
int product_few_terms(size_t *count, value *out, const operand *a, size_t i, const operand *b, size_t j, const floatfmt *f, int exact_terms);

/* gemm.c: gemm's epilogue (proofs/gemm.md, Lemma Gm) */
typedef struct {
    dyad s; /* a nonzero coefficient */
    int q;  /* the source part it scales */
} gemm_channel;

typedef struct {
    int parts, alpha_real;   /* 1 for real values, 2 for complex; whether alpha's imaginary part is 0 */
    int n_p[2], n_c[2];      /* per output part, its channels of P and of c */
    gemm_channel p[2][2], c[2][2];
    dyad S[2];               /* per output part, the sum of its P channels' |sigma| */
} gemm_channels;

typedef struct {             /* alpha folded into an operand element whose parts are at most X: part p of the result is at most */
    dyad mul[2], add[2];     /* mul[p] X + add[p] in the compute format (gemm.md, Overflow; 0 where part p has no channel) */
} gemm_fold;

typedef struct {
    const gemm_channels *ch;
    int normal, flush, has_p, has_c, has_infinity, operand_ok;
    int64_t K, kappa, kappa_c, edges, c_factor, c_extra, inverse;
    dyad half_r, constant, g; /* B = X2 half_r + constant + moved g */
    dyad theta, tiny;         /* the overflow threshold, and C's read threshold, below which a c part may flush */
} gemm_bounds;

int gemm_channels_set(gemm_channels *x, const dyad *alpha, const dyad *beta, int parts);
void gemm_channels_free(gemm_channels *x);
int gemm_c_terms(const gemm_channels *ch, int unit);
void gemm_fold_init(gemm_fold *x);
int gemm_fold_set(gemm_fold *x, const gemm_channels *ch, const floatfmt *f, int flush);
void gemm_fold_free(gemm_fold *x);
int gemm_fold_bound(dyad *r, const gemm_fold *x, int part, const dyad *X, int64_t w);
int gemm_bounds_init(gemm_bounds *g, const floatfmt *f, int flush, int normal, int64_t K, const gemm_channels *ch, const gemm_fold *fold, int c_terms,
                     int64_t c_emin, const dyad *W, int64_t w);
void gemm_bounds_free(gemm_bounds *g);
int gemm_box(dyad *lo, dyad *hi, int *checked, int *flags, const gemm_bounds *g, int normal_flags, int part, const product_sums *const P[2],
             const dyad *const c[2], const dyad *const rc_c[2]);
void gemm_special(int *kind, int *neg, const gemm_channels *ch, int part, const product_sums *const P[2], const int c_kind[2], const int c_neg[2]);

/* mma.c: sums by tensor-core steps (proofs/foundations.md, Lemma T) */
int64_t mma_steps(int64_t N, int64_t split, int64_t K);
int mma_alpha(dyad *H, const dyad *alpha, int64_t w);
int mma_terms(dyad *G, dyad *H, int64_t N, int64_t f, int64_t e_f, int64_t split, const floatfmt *reduction, const dyad *sigma, int64_t K,
              int64_t extra, int64_t steps, int64_t w);
int mma_error(dyad *err, const dyad *G, const dyad *H, const bigint *mass, int64_t e);
int mma_interval(dyad *lo, dyad *hi, const bigint *s_lo, const bigint *s_hi, int64_t e, const dyad *err, const dyad *top);
int mma_overflow(int *flags, const dyad *pos, const dyad *neg, const dyad *err, const dyad *thresholds, int count, int has_infinity);
int mma_extent(int *sub, dyad *largest, const partfmt *f, const unsigned char *data, int big, size_t n, const partfmt *f64,
               const unsigned char *radii, int radii_big);
int mma_slack(dyad *sigma, int64_t emin, int sub_x, const dyad *max_x, int sub_y, const dyad *max_y);

/* product.c: the product bindings' kernels over a tile of output elements (module.c parses their arguments) */
/* The output elements of a product, in row-major order over its batches: element o of batch
   t = o / (m n) is (i, j) = (o / n mod m, o mod n), and reads row i of a's matrix for batch t and
   row j of b's (B's columns), each operand's matrix given by bases_load. */
typedef struct {
    const int64_t *bases[2];
    size_t counts[2], m, n;
} addressing;

/* gemm's epilogue in a product call: alpha, beta (pairs (m, e)), C's elements (row-major over the
   output, in C's part format and byte order; None when beta is 0) and how beta c enters the sum
   (gemm_c_terms). None for matmul. */
typedef struct {
    int on, c_big, c_terms, part; /* the output part this call computes */
    gemm_channels ch;             /* alpha's and beta's channels per output part */
    dyad alpha, beta;             /* real coefficients (gemm_mma), else alpha's and beta's real parts */
    const unsigned char *c, *c_radius, *c_marks; /* C's radii (float64, widened for flush) and marks per part, or NULL */
    partfmt cf, f64;
    bigint nan[4];
    gemm_fold fold; /* alpha's fold into an operand element in the compute format, set per tolerance call (gemm_fold_set) */
    int64_t divisor; /* without gemm's epilogue (!on): a count n >= 1 that each sum is divided by (mean: proofs/mean.md), -1
                        for an empty mean (0 / 0), 0 for no division */
} epilogue;

void epilogue_free(epilogue *x);
void epilogue_needs(int need[2], int need_c[2], const epilogue *x);

/* Lemma T's terms in a product call (matmul_mma): G and H as pairs (m, e) and the reduction format
   (None for none). The products' stage overflows at float32's threshold or the reduction's. */
typedef struct {
    int on, has_infinity, count, epilogue;
    dyad G, H, top, thresholds[2];
    dyad G2, H2; /* gemm_mma: the epilogue's G' and H', H' with max(1, |alpha|) */
    floatfmt f32, reduction;
    bigint nan[2];
} mma_args;

void mma_args_free(mma_args *x);

int product_reference_run(unsigned char *enc, unsigned char *fl, unsigned char *mid, const operand *a, const operand *const bs[2],
                          const addressing *where, const epilogue *epi, const partfmt *pf, int rnd, int ovf, int elementwise, size_t o0, size_t count,
                          size_t *bad, bigint *bad_value);
int product_int_bounds_run(unsigned char *t, unsigned char *lo_out, unsigned char *hi_out, unsigned char *fl, const operand *a, const operand *b,
                           const operand *ra, const operand *rb, const addressing *where, const epilogue *epi, const partfmt *pf, const floatfmt *f64,
                           int ovf, const unsigned char *refs, size_t o0, size_t count);
/* running.c: running sums along the rows of a rows x n array of real parts (proofs/cumulative_sum.md) */
int running_reference_run(unsigned char *enc, unsigned char *fl, unsigned char *mid, const partfmt *px, const unsigned char *x, int x_big,
                          size_t r0, size_t r1, size_t n, const partfmt *pf_out, int rnd, int ovf, size_t *bad, bigint *bad_value);
int running_bounds_run(unsigned char *t, unsigned char *lo_out, unsigned char *hi_out, unsigned char *fl, const partfmt *px, const unsigned char *x,
                       int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t r0, size_t r1, size_t n,
                       const floatfmt *compute, int flush, int normal, int held, const floatfmt *f, const floatfmt *f64, int rnd, int ovf,
                       const unsigned char *refs, int64_t w);
int running_normal_run(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n,
                       const floatfmt *compute, int flush, const floatfmt *f, int rnd, int ovf);

/* var's operands for one real part of the input (product.c): the rows times ones for S1, and each row times itself
   for S2, as two product calls address them */
typedef struct {
    const operand *a1, *b1, *a2, *b2;
    addressing w1, w2;
} var_part;
int var_reference_run(unsigned char *enc, unsigned char *fl, unsigned char *mid, const var_part *parts, int nparts, int64_t n, int64_t cn, int64_t cd,
                      const floatfmt *f, int rnd, int ovf, size_t o0, size_t count, int root);
/* the means the two-pass method's implementations may hold for one part, per output: the lowest and highest finite
   ones (little-endian, in a part format) and the mean's flags (NULL: none) */
typedef struct {
    const unsigned char *low, *high, *flags;
} var_means;
int welford_normal_run(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, size_t n, size_t o0, size_t o1, const floatfmt *compute,
                       int flush, int lanes, int of_mean, int half, const floatfmt *out, size_t size, int rnd, int ovf);
int welford_variants_run(unsigned char *means, unsigned char *vars, const partfmt *px, const unsigned char *x, int x_big, size_t n, size_t o0, size_t o1,
                         const floatfmt *compute, const int *variants, size_t count, int half, const floatfmt *out, size_t size, int rnd, int ovf);
/* A known kernel's statistics tree, per level (proofs/var.md): kind 0 PyTorch's batch_norm kernel, 1 cuDNN's kernel_NCHW
   (alpha .. q its largest thread's, T threads of at most L elements), 2 cuDNN's singleread (sums over trees of depth L);
   s (kind 0) the merges' sum-of-squares term's coefficient where counts past the format's exact integers raise it from
   5.1, else 0 */
typedef struct {
    int kind;
    dyad alpha, beta, kappa, q[10], s;
    int64_t H, T, L;
} welford_levels;
int var_welford_run(unsigned char *t, unsigned char *lo_out, unsigned char *hi_out, unsigned char *fl, const var_part *parts,
                    const operand *const *ras, int nparts, const unsigned char *marks, int64_t n, int64_t cn, int64_t cd, const floatfmt *compute,
                    int flush, const floatfmt *f, const floatfmt *f64, int rnd, int ovf, int64_t w, const unsigned char *refs, size_t o0, size_t count,
                    const var_means *means, const partfmt *pm, int64_t tree_h, int64_t tree_s2, int of_mean, const welford_levels *lv,
                    int64_t count_r);
int var_backward_reference_run(unsigned char *enc, unsigned char *fl, unsigned char *mid, const var_part *part, const partfmt *pg,
                               const unsigned char *g, int g_big, int64_t n, int64_t cn, int64_t cd, const floatfmt *f, int rnd, int ovf, size_t o0,
                               size_t count, int root, const var_part *other);
int product_normal_run(unsigned char *enc, const operand *a, const operand *const bs[2], const addressing *where, const epilogue *epi,
                       const floatfmt *compute, int flush, int exact_terms, const floatfmt *f, int rnd, int ovf, size_t o0, size_t count);
int product_algorithm_run(unsigned char *enc, const operand *a, const operand *b, const addressing *where, const floatfmt *acc, int acc_rnd,
                          int method, size_t block, int fma, const floatfmt *f, int rnd, int ovf, size_t o0, size_t count);
int product_bounds_run(unsigned char *t, unsigned char *lo_out, unsigned char *hi_out, unsigned char *fl, const operand *a, const operand *const bs[2],
                       const operand *ra, const operand *const rbs[2], const addressing *where, epilogue *epi, const mma_args *mma, const floatfmt *compute,
                       const floatfmt *f, const floatfmt *f64, int flush, int normal, int exact_terms, int rnd, int ovf, int few, int order_kind,
                       int64_t block, const unsigned char *nodes, size_t node_count, int64_t w, const unsigned char *refs, const unsigned char *row_marks,
                       const unsigned char *col_marks, int reach, const unsigned char *reach_marks, size_t o0, size_t count);

/* emulate.c: a float format's arithmetic, emulated (Lemma E) */
typedef struct {
    int64_t p, emin, max_e;  /* precision, smallest normal exponent, and the largest value max_sig * 2**max_e */
    uint64_t max_sig;
    int rnd, flush, has_infinity; /* flush: 0, or a FEMU_FLUSH_ rule */
} femu;

/* femu's flush rules (proofs/foundations.md, Flush to zero between formats): ARM's zero for a result whose exact value
   is below 2**emin, and x86's, which first rounds that value to p bits with no limit on the exponent and keeps a result
   that reaches 2**emin */
enum { FEMU_FLUSH_ARM = 1, FEMU_FLUSH_X86 = 2 };

typedef struct {
    int kind, neg;           /* a VALUE_ kind and the sign */
    uint64_t sig;            /* a finite value sig * 2**e, sig below 2**p (an exact value femu_add_exact takes: any word) */
    int64_t e;
} fvalue;

int femu_set(femu *x, const floatfmt *f, int rnd, int flush);
void femu_round(fvalue *r, const femu *x, int neg, uint64_t hi, uint64_t lo, int64_t e, int sticky);
void femu_mul(fvalue *r, const femu *x, const fvalue *a, const fvalue *b);
void femu_add(fvalue *r, const femu *x, const fvalue *a, const fvalue *b);
void femu_add_exact(fvalue *r, const femu *x, const fvalue *a, const fvalue *b);
void femu_fma(fvalue *r, const femu *x, const fvalue *a, const fvalue *b, const fvalue *c);
void femu_read(fvalue *r, const femu *x, int kind, int neg, uint64_t sig, int64_t e, int64_t emin);
int flush_below(int64_t top, int64_t emin);
int ratio_flush_below(int *below, const bigint *num, const bigint *den, int64_t emin);
int ratio_tiny_x86(int *tiny, const bigint *num, const bigint *den, int64_t emin, int64_t p);
int value_flush(value *v, int flush, int64_t emin);
void femu_flush(fvalue *v, const femu *x, int64_t emin);
void femu_slot_sum(fvalue *r, const femu *x, fvalue *v, size_t n);

/* cholesky.c: cholesky's reference, one batch per tile */
typedef struct {
    size_t count, n;
    int parts, rnd, ovf, a_big;
    partfmt in, out;
    unsigned char *A, *enc;      /* the inputs (count x n x n), the lower factor's encodings */
    entry *entries;
    int *status;                 /* per batch: -1, or the first leading minor (1-based) that is not positive */
    size_t size;
    int upper; /* A is the upper triangle conjugated, and L is U^H of U's own recurrence (its zeros' signs) */
} cref;

/* cholesky.c: cholesky's backward reference (grad_A from A and gL), one batch per tile */
typedef struct {
    size_t count, n;
    int parts, rnd, ovf, a_big, g_big;
    partfmt in, out;
    unsigned char *A, *G, *enc;  /* A and the output gradient (count x n x n, lower form), grad_A's encodings */
    entry *entries;
    int *status;                 /* per batch: -1, or the first leading minor (1-based) that is not positive */
    size_t size;
} cbref;

int cref_init(cref *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, int rnd, int ovf, const unsigned char *A, int a_big);
int cref_tile(cref *x, size_t m);
int cbref_init(cbref *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, int rnd, int ovf, const unsigned char *A, int a_big,
               const unsigned char *G, int g_big);
void cbref_free(cbref *x);
int cbref_tile(cbref *x, size_t m);

/* cholesky.c: the backward's forward bound, one batch per tile */
typedef struct {
    size_t count, n;
    int parts, flush, rnd, ovf, r_big, t_big, d_big, rg_big, gr_big;
    partfmt in, out, f64;
    floatfmt c;
    unsigned char *R, *T, *D, *rg, *Gr;  /* Lr (lower form), its tolerance, gL (lower form), gL's radii or NULL, the reference */
    unsigned char *tol, *low, *high, *flags;
} cbtol;

int cbtol_init(cbtol *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, const partfmt *f64, const floatfmt *compute, int flush,
               int rnd, int ovf, const unsigned char *R, int r_big, const unsigned char *T, int t_big, const unsigned char *D, int d_big,
               const unsigned char *rg, int rg_big, const unsigned char *Gr, int gr_big);
int cbtol_tile(cbtol *x, size_t m);
void cbtol_free(cbtol *x);
void cref_free(cref *x);

/* cholesky.c: cholesky's forward bound (Lemma Fb), one batch per tile */
typedef struct {
    size_t count, n;
    int parts, flush, rnd, ovf, a_big, r_big, ra_big;
    partfmt in, out, f64;
    floatfmt c;
    unsigned char *A, *R, *ra;         /* A, the reference's factor (kernel lower order), A's radii or NULL */
    unsigned char *tol, *low, *high, *flags;
    dyad kq;                           /* the last step's relative part (ccheck_quotient) */
} ctol;

int ctol_init(ctol *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, const partfmt *f64, const floatfmt *compute, int flush,
              int rnd, int ovf, const unsigned char *A, int a_big, const unsigned char *R, int r_big, const unsigned char *ra, int ra_big, int64_t ulps_num,
              int64_t ulps_den);
int ctol_tile(ctol *x, size_t m);
void ctol_free(ctol *x);

/* triangular.c: one sequence of the triangular solve emulated (normal() and the named algorithm substitution) */
typedef struct {
    size_t count, n, k;
    int parts, unit, fma, reciprocal, rnd, ovf, t_big, b_big;
    partfmt in, out;
    floatfmt cf;
    femu fe;
    unsigned char *T, *B, *enc;
    size_t size;
    int normal; /* the normal answer: inputs read by R1, the last rounding flushed by R2 (proofs/foundations.md, R3) */
} temu;

int temu_init(temu *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, const floatfmt *compute, int flush,
              int fma, int reciprocal, int rnd, int ovf, const unsigned char *T, int t_big, const unsigned char *B, int b_big);
int temu_tile(temu *x, size_t t);
void temu_free(temu *x);
void fv_of(fvalue *r, const femu *fe, const value *v, int64_t read_emin);
int fv_div(fvalue *r, const femu *fe, const floatfmt *f, const fvalue *a, const fvalue *b);
void fv_sub_prod(fvalue *s, const femu *fe, const fvalue *a, const fvalue *b, int fma);
void fv_add_prod(fvalue *s, const femu *fe, const fvalue *a, const fvalue *b, int fma);

/* cholesky.c: one Cholesky sequence emulated (normal() and cholesky_unblocked), one batch per tile */
typedef struct {
    size_t count, n;
    int parts, fma, reciprocal, rnd, ovf, a_big;
    partfmt in, out;
    floatfmt cf;
    femu fe;
    unsigned char *A, *enc;
    size_t size;
    int normal; /* the normal answer: inputs read by R1, the last rounding flushed by R2 (proofs/foundations.md, R3) */
    int upper;  /* A is the upper triangle conjugated, and L is U^H of U's own recurrence */
} cemu;

int cemu_init(cemu *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, const floatfmt *compute, int flush, int fma,
              int reciprocal, int rnd, int ovf, const unsigned char *A, int a_big);
int cemu_tile(cemu *x, size_t m);
void cemu_free(cemu *x);


/* onednn.c: oneDNN's gelu kernels as PyTorch's CPUs run them, per element in float32 (proofs/gelu.md) */
#define ONEDNN_SVE_ERF 0
#define ONEDNN_SVE_ERF_BACKWARD 1
#define ONEDNN_SVE_TANH 2
#define ONEDNN_X64_ERF 3
#define ONEDNN_X64_ERF_BACKWARD 4
#define ONEDNN_REF_ERF_BACKWARD 5
void onednn_gelu(uint32_t *lo, uint32_t *hi, unsigned char *maybe_nan, int mode, const uint32_t *x, const uint32_t *dy, const uint32_t *lib, size_t n, int flush, int out, int ftz);
typedef struct {      /* a named algorithm's term */
    fvalue v;         /* the product's kind and sign by IEEE's rules; with rounded products, its rounding to the accumulator */
    uint64_t hi, lo;  /* a finite product exactly: (hi 2**64 + lo) 2**e */
    int64_t e;
} fterm;
int femu_run(fvalue *r, const femu *x, const floatfmt *f, int method, size_t block, const fterm *terms, int fma, size_t n, fvalue *scratch);
int product_normal(fvalue *r, fvalue *terms, const femu *x, const operand *a, size_t i, const operand *b, size_t j);

/* slots.c: the 16-slot algorithm (proofs/matmul.md, The 16-slot algorithm) */
#define SLOTS16 16
typedef struct {
    size_t k, n, used;     /* terms; the nonzero rounded ones in order; the nonempty slots */
    fvalue *rounded;       /* k: each product rounded in the accumulator */
    size_t *order, *ends;  /* the nonzero terms in addition order; per nonempty slot, one past its last position */
    void *keys;            /* scratch */
    bigint *exact;         /* k: the exact products, at the element's lowest exponent */
    bigint big[4];         /* scratch */
} slots16;

int slots16_init(slots16 *x, size_t k);
void slots16_free(slots16 *x);
int slots16_element(slots16 *x, int *kind, int *neg, const femu *acc, const operand *a, size_t i, const operand *b, size_t j);
void slots16_run(fvalue *r, const slots16 *x, const femu *acc);
int slots16_tree(bigint *s, bigint *mass, bigint *N, bigint *largest, int64_t *e, int64_t *depth, slots16 *x, const operand *a, size_t i,
                 const operand *b, size_t j);

/* attention.c: the attention forward's reference (proofs/scaled_dot_product_attention.md, Lemma Dt) */
#define ATT_F 191 /* the weights' fractional bits: 2**ATT_F is a weight of 1 */
#define ATT_B 16  /* bits per table digit */
#define ATT_ZW 4  /* words of a row sum */
#define ATT_ACC 5 /* words of a value sum, two's complement */
typedef struct {
    int digits;
    int64_t unit;      /* the tables are for exp(-c d 2**(B i)), c = |sigma| 2**unit (scores) or 2**unit (a float mask) */
    uint64_t *entries; /* digits x 2**ATT_B entries of 3 words */
} att_tables;

typedef struct {
    const operand *q, *k, *v;  /* Q's and K's rows of E terms, V's rows of Ev values: no flagged slot, one-word slots */
    const operand *vt;         /* V transposed, a head's Ev rows of S terms (the tolerance's value nodes), or NULL */
    const unsigned char *mask; /* a bool mask's bytes (1 keeps a key), or a float mask's (-inf masks a key), or NULL */
    const att_tables *mtables; /* a float mask's tables (Lemma Dt, Masks) */
    int mask_float, mask_big; /* a float mask's, and its bytes big-endian */
    floatfmt mask_fmt;
    size_t mask_size;
    const att_tables *tables;
    /* inputs that are earlier results (proofs/scaled_dot_product_attention.md, Results as inputs): Q's and K's radii as
       operands (NULL: exact); V's values and radii as 128-bit integers at 2**ve (signed, unsigned), with each element's
       no-bound flag; the float mask's radii as float64, read as the mask is; NULL where exact */
    const operand *rq, *rk;
    const unsigned char *vv, *vr, *vunb, *mrad;
    int64_t ve;
    int uncertain;
    size_t S, Ev, out_size, lse_size;
    int causal, sign;          /* key j kept for query i when j <= i; sigma's sign */
    bigint num, den;           /* sigma = num / den, or 1/sqrt(E) when den is 0 */
    int64_t E, u, p, cap;      /* scores are integers times 2**u; p: the first enclosures' bits; cap: refinement's last */
    floatfmt out, lse;
    int rnd, ovf, lrnd, lovf;
} att_call;

/* a key's part in a row (att_row.kinds): kept (a finite logit), masked (a -inf bias, whatever its score), removed by a
   -inf logit from its score, or a NaN or +inf logit (the row is NaN) */
enum { ATT_KEY_KEPT, ATT_KEY_MASKED, ATT_KEY_REMOVED, ATT_KEY_SPECIAL };
/* the backward's pair byte (att_gtol_group.kinds): the key's part (ATT_KEY_KIND bits) and marks, the pair's dS' may be NaN
   and its P' may be NaN (scaled_dot_product_attention_backward.md, Masked keys, cases 2 and 1) */
enum { ATT_KEY_KIND = 3, ATT_KEY_DS_NAN = 4, ATT_KEY_P_NAN = 8 };

typedef struct {
    size_t cap, ev;
    void *scores, *order, *sums; /* per key and per column scratch */
    size_t *keys;                /* the row's kept keys */
    dyad *bias;                  /* with a float mask, the kept keys' mask values */
    unsigned char *kinds;        /* per key: its part in the row (ATT_KEY_*) */
    unsigned char *scored;       /* per key: its score is finite */
    unsigned char *capped;       /* ... whose value is 133 or more below the row's largest (weight below 2**-191) */
    void *mdist;                 /* ... else its distance from the largest, in units of the mask's tables */
    dyad btop;                   /* the row's largest kept mask value */
    uint64_t *acc;
} att_row;

void att_tables_init(att_tables *t);
void att_tables_free(att_tables *t);
int att_tables_build(att_tables *t, const bigint *num, const bigint *den, int64_t E, int64_t u, int digits);
int att_mask_read(int *kind, int *neg, uint64_t *sig, int64_t *e, const att_call *a, size_t at);
int att_digits_mul(uint64_t p[3], int *z, w128 d, const att_tables *T);
/* the exponentials of computed shifts from Lemma Dt's tables (attention_tol.c) */
int abs_sigma(dyad *lo, dyad *hi, const att_call *a, int64_t p);
int table_exp(dyad *r, int *done, const dyad *y, w128 D, const att_call *a, const dyad *sig, const dyad *c, const dyad *ec, int64_t p, int up);
w128 table_top(const w128 *scores, size_t n, int sign);
w128 table_distance(w128 top, w128 score, int sign);
int s128_less(w128 a, w128 b);
w128 s128_negate(w128 a);
w128 s128_shr(w128 a, int64_t s);
typedef struct {
    w128 s;
    size_t j;
    const dyad *key; /* with a float mask, the rest of the logit's order (NULL without) */
} keyed;
int keyed_same(const keyed *a, const keyed *b);
int keyed_order(const void *x, const void *y);
typedef struct {
    const dyad *s, *key; /* the score (NULL: every logit's alike), and with a float mask the rest of the logit's order */
    size_t j;
} gkeyed;
int gkeyed_cmp(const gkeyed *a, const gkeyed *b);
int gkeyed_order(const void *x, const void *y);
int top_logit(dyad *lo, dyad *hi, const att_call *a, w128 top);
int att_affine(int *sign, dyad *lo, dyad *hi, const att_call *a, const dyad *X, const dyad *Y, const dyad *sabs_lo, const dyad *sabs_hi, int64_t p);
int att_argument(dyad *lo, dyad *hi, const att_call *a, const dyad *sd, const dyad *bias, size_t k, size_t j, const dyad *sabs_lo, const dyad *sabs_hi,
                 int64_t p);
int att_logit_cmp(int *sign, const att_call *a, const dyad *sd, const dyad *bias, size_t i, size_t j);
int att_reference_key(size_t *k, const att_call *a, const dyad *sd, const dyad *bias, size_t n, size_t top);
void att_row_init(att_row *r);
void att_row_free(att_row *r);
int att_row_reserve(att_row *r, size_t S, size_t Ev);
int att_row_logits(att_row *w, const att_call *a, size_t qr, size_t kr0, size_t i, size_t moff, size_t mstep, int *kind, int *kept);
int att_reference_row(att_row *w, const att_call *a, size_t qr, size_t i, size_t moff, size_t mstep, size_t kr0, size_t vr0, unsigned char *enc, entry *entries,
                      unsigned char *status, unsigned char *lse_enc, entry *lse_entry, unsigned char *lse_status);

/* attention_tol.c: the forward's tolerance by the closed form (proofs/scaled_dot_product_attention.md, The closed form) */
#define ATT_ROUNDINGS 12 /* the closed form's boundaries (the methods' only with methods; probabilities the backward's): */
#define ATT_R_SCORES 0
#define ATT_R_LOGITS 1
#define ATT_R_SHIFT 2
#define ATT_R_EXP 3
#define ATT_R_VALUES 4
#define ATT_R_LOG 5
#define ATT_R_BIAS 6
#define ATT_R_EXP2_BIAS 7
#define ATT_R_EXP2_LSE 8
#define ATT_R_WEIGHTS 9
#define ATT_R_RECIPROCAL 10
#define ATT_R_PROBS 11
/* the call's constants for the closed form, in this order; absent ones have has[] 0 */
enum {
    ATT_C_MAX_SCORES, ATT_C_MAX_LOGITS, ATT_C_MAX_VALUES, ATT_C_THETA_LOGITS, ATT_C_THETA_SHIFT, ATT_C_FAC, ATT_C_R_L, ATT_C_A_L,
    ATT_C_WMAX_V, ATT_C_R_Z, ATT_C_A_Z, ATT_C_A2_Z, ATT_C_THETA_Z, ATT_C_R_V, ATT_C_A_V, ATT_C_A2_V, ATT_C_THETA_V, ATT_C_NARROW_Z,
    ATT_C_FACTOR_LO, ATT_C_FACTOR_HI, ATT_C_MAX_SHIFT, ATT_C_MAX_RECIPROCAL, ATT_C_MAX_EXP2_LOGSUMEXP, ATT_C_THETA_BIAS, ATT_C_THETA_EXP2_BIAS,
    ATT_C_WMAX, ATT_C_R_H, ATT_C_A_H, ATT_C_UP, ATT_C_OWN, ATT_C_X_Z, ATT_C_XN0, ATT_C_XN1, ATT_C_R_W, ATT_C_A_W, ATT_C_LOG_FLOOR,
    ATT_C_ON_G_Z, ATT_C_ON_K_Z, ATT_C_ON_LIM_Z, ATT_C_ON_G_V, ATT_C_ON_K_V, ATT_C_ON_LIM_V, ATT_C_MAX_EXP, ATT_C_MAX_PROBS,
    ATT_C_P_REL, ATT_C_P_ABS, /* probabilities: a probability's rounding units, with W's (attention_algorithms.md, probabilities) */
    ATT_CONSTS
};
/* the closed form's methods (att_tol.methods) */
enum { ATT_T_ONLINE = 1, ATT_T_EXP2 = 2, ATT_T_WEIGHTS = 4, ATT_T_RECIPROCAL = 8, ATT_T_PROBS = 16 };
/* the row sum's and value sums' constants for n terms, in this order */
enum { ATT_N_GZ, ATT_N_GV, ATT_N_G_Z, ATT_N_K_Z, ATT_N_GZ1, ATT_N_GZN, ATT_N_G_V, ATT_N_K_V, ATT_N_GV1, ATT_N_GVN, ATT_PER_N };

typedef struct {
    int normal;              /* the normal standard, else any order */
    int backward;            /* the backward's probability step, without the forward's value sums and logsumexp */
    int methods;             /* ATT_T_*: the methods the closed form takes (attention_algorithms.md) */
    int flush;               /* flush to zero: inputs and results below 2**emin of the compute format may be zero */
    int64_t emin;
    int64_t p, w;            /* the closed form's precision; the bounds' (Lemma 1 at normalize and add, Lemma 3) */
    round_units rnd[ATT_ROUNDINGS];
    round_bound normalize, add;
    dyad c[ATT_CONSTS];
    int has[ATT_CONSTS];
    size_t nmax;             /* per-n constants for n = 0 .. nmax */
    dyad *per_n;
    unsigned char *per_n_has;
    floatfmt f64;
    sum_bounds scores;       /* the scores' accumulation */
    dyad sig_lo, sig_hi, B_lo, B_hi, ln2_lo, ln2_hi, log2e_lo, log2e_hi; /* sigma: the exact factor, times log2(e) with exp2 */
    dyad abs_lo, abs_hi;     /* |sigma| without log2(e) (the weights without tables) */
} att_tol;

int table_row_constant(dyad *c, ivl *ec, w128 top, const att_call *a, const dyad *sl, const dyad *lse, int64_t p);

/* One row's closed-form quantities, steps 1 to 8 (att_soft_row): per kept key the logit x, L, R, P = w / W and P T + H
   (with rounded weights also the value sums' error weights); the row's maximum m, lam_up, lam_lo, k_up, k_lo, W, D, tau,
   g, G_lo, G_hi, E_Z and with reciprocal d_r; for the backward's probability step per key H, the upper end of P exp(R)
   (pe_hi), the lower end of P exp(-R) (pe_lo) and w'_j's largest value (wh). */
typedef struct {
    size_t n;
    ivl *xs, *Ls, *Rs, *Ps, *PTs, *PVs, *Hs;
    dyad *pe_hi, *pe_lo, *wh;
    unsigned char *vanish;
    ivl m, lam_up, lam_lo, kup, klo, W, D, tau;
    dyad g, Glo, Ghi, EZ, dr;
    int masked_nan;          /* a masked key's logit may be NaN (condition 4 fails): the row may be NaN */
} att_soft;

void att_tol_init(att_tol *t);
void att_tol_free(att_tol *t);
void att_soft_init(att_soft *s);
void att_soft_free(att_soft *s);
int att_soft_row(att_soft *sf, int *ok, att_row *w, const att_call *a, const att_tol *t, size_t n, size_t qr, size_t kr0, size_t moff,
                 size_t mstep, int probs, int logits_only, unsigned char *mnan);
int att_tol_prepare(att_tol *t, const att_call *a, const floatfmt *scores, int64_t w);
int att_tolerance_row(att_row *w, const att_call *a, const att_tol *t, size_t qr, size_t i, size_t moff, size_t mstep, size_t kr0, size_t vr0,
                      const entry *out_entries,
                      const unsigned char *out_refs, const entry *lse_entry, const unsigned char *lse_ref, unsigned char *tol, unsigned char *lows,
                      unsigned char *highs, unsigned char *flags, unsigned char *lse_tol, unsigned char *lse_low, unsigned char *lse_high,
                      unsigned char *lse_flag, unsigned char *status);
void product_fast_nodes(w128 *s, w128 *mass, w128 *N, const uint64_t *a, const uint64_t *b, size_t k);
void product_fast_nodes_at(w128 *s, w128 *mass, w128 *N, const uint64_t *a, const uint64_t *b, const size_t *pos, size_t k);

/* attention_tol.c, the step-by-step program (proofs/scaled_dot_product_attention.md, The step-by-step program;
   attention_algorithms.md): an implementation rounding at every boundary, as intervals of dyadics */
enum { /* its rounding and function boundaries */
    ATT_P_SCORES_OUT, ATT_P_LOGITS, ATT_P_SHIFT, ATT_P_EXP, ATT_P_WEIGHTS, ATT_P_VALUES_OUT, ATT_P_RECIPROCAL, ATT_P_NORMALIZE, ATT_P_LOG,
    ATT_P_ADD, ATT_P_EXP2_LSE, ATT_P_BIAS, ATT_P_EXP2_BIAS, ATT_P_SPLIT_SHIFT, ATT_P_SPLIT_EXP, ATT_P_SPLIT_LOG, ATT_P_SPLIT_ADD,
    ATT_P_SPLIT_PRODUCT, ATT_P_PROBS, ATT_P_LEANS
};
enum { ATT_A_SCORES, ATT_A_SUM, ATT_A_VALUES, ATT_A_SPLIT_SUM, ATT_A_SPLIT_ACC, ATT_A_KINDS }; /* its accumulations */
enum { ATT_ACC_NONE, ATT_ACC_TERMS };
enum { /* its constants; absent ones have has[] 0 */
    ATT_O_FACTOR_LO, ATT_O_FACTOR_HI, ATT_O_REL_SHIFT, ATT_O_ABS_SHIFT, ATT_O_UP, ATT_O_DOWN, ATT_O_OWN, ATT_O_GROWTH, ATT_O_G_MIN, ATT_O_ETA,
    ATT_O_K, ATT_O_RESCALE, ATT_O_REL_W, ATT_O_ABS_W, ATT_O_GROW_W, ATT_O_MMA_G, ATT_O_MMA_H, ATT_O_MMA_TOP, ATT_O_MMA_K, ATT_O_MMA_RESCALE,
    ATT_O_FLOOR, ATT_O_THETA_LOGITS, ATT_O_EXP_R, ATT_O_EXP_A, ATT_O_Z_R, ATT_O_Z_A, ATT_O_Z_A2, ATT_O_Z_THETA, ATT_O_V_R, ATT_O_V_A, ATT_O_V_A2,
    ATT_O_V_THETA, ATT_O_SE_REL, ATT_O_SE_ABS, ATT_O_SA_REL, ATT_O_SA_ABS, ATT_O_SB_REL, ATT_O_SB_ABS, ATT_O_SK_REL, ATT_O_SK_ABS, ATT_O_SP_REL,
    ATT_O_SP_ABS, /* split_kv: the units of split_kv.exp, values.output, reciprocal, normalize and split_kv.product */
    ATT_O_P_REL, ATT_O_P_ABS, /* probabilities: a probability's rounding units, then W's with weights, combined (attention_algorithms.md) */
    ATT_O_CONSTS
};
enum { ATT_M_ONLINE = 1, ATT_M_EXP2 = 2, ATT_M_WEIGHTS = 4, ATT_M_RECIPROCAL = 8, ATT_M_FAST_LOG = 16, ATT_M_MMA_VALUES = 32, ATT_M_METHODS = 64,
       ATT_M_PADDED = 128, ATT_M_NARROW = 256, ATT_M_SPLIT = 512, ATT_M_PROBS = 1024 };

typedef struct {
    int kind;                /* ATT_ACC_*: no rounding, or Lemma 2's (or T's) terms per n */
    size_t nmax;
    dyad *terms;             /* (nmax + 1) x 3: gamma, constant, largest finite value */
    unsigned char *has;      /* (nmax + 1): the terms exist */
} att_acc;

typedef struct {
    int64_t w;
    int methods;             /* ATT_M_* */
    int sign;                /* sigma's sign (IEEE's rules on the logits) */
    int unbounded;           /* the factor has no bound: no row has one */
    int online_unbounded;    /* online softmax's constants have none: no row with a kept key has one */
    int64_t online_n, online_S, split; /* online softmax's term count n and keys S (one split's with split_kv); keys per split */
    int flush;               /* flush to zero: inputs and results below 2**emin of the compute format may be zero */
    int64_t emin;
    round_bound lean[ATT_P_LEANS];
    att_acc acc[ATT_A_KINDS];
    dyad o[ATT_O_CONSTS];
    int has[ATT_O_CONSTS];
    floatfmt f64;
    sum_bounds scores;       /* the scores' any-order bound (the padded rows') */
    dyad ln2_lo, ln2_hi, log2e_lo, log2e_hi;
} att_prog;

void att_prog_init(att_prog *g);
void att_prog_free(att_prog *g);
int att_prog_prepare(att_prog *g, const floatfmt *scores, int64_t E);
int att_prog_softmax(ivl *L, ivl *B, ivl *Y, ivl *Wt, ivl *R, unsigned char *V, ivl *top, ivl *total, int *masked_nan, int *soft_unb,
                     int *pad_unb, att_row *w, const att_call *a, const att_prog *g, size_t n, size_t qr, size_t kr0, size_t moff, size_t mstep,
                     int64_t P, int logits_only, unsigned char *mnan);

/* attention_tol.c: the forward's constants from its settings */
enum { ATT_SA_NONE, ATT_SA_ANY_ORDER, ATT_SA_MMA };
typedef struct {                     /* an accumulation's setting (boundaries.Accumulation) */
    int kind, rnd;                   /* ATT_SA_*: any order, Lemma 2's counts (any_order_counts), or mma */
    floatfmt f;
    int64_t products, fraction_bits, exponent_floor, split, count; /* mma: its step; count -1 for the caller's */
    int has_reduction;
    floatfmt reduction;
    dyad slack;
} att_acc_set;

enum {                               /* the rounding and function boundaries: the forward's, then the backward's own */
    ATT_SR_SCALE, ATT_SR_EXP2_SCALE, ATT_SR_SCORES_OUT, ATT_SR_LOGITS, ATT_SR_BIAS, ATT_SR_EXP2_BIAS, ATT_SR_SHIFT, ATT_SR_EXP,
    ATT_SR_RESCALE, ATT_SR_WEIGHTS, ATT_SR_VALUES_OUT, ATT_SR_RECIPROCAL, ATT_SR_NORMALIZE, ATT_SR_LOG, ATT_SR_ADD, ATT_SR_EXP2_LSE,
    ATT_SR_SPLIT_SHIFT, ATT_SR_SPLIT_EXP, ATT_SR_SPLIT_LOG, ATT_SR_SPLIT_ADD, ATT_SR_SPLIT_PRODUCT,
    ATT_SR_PROBS, ATT_SR_DP_OUT, ATT_SR_DIFF, ATT_SR_DS, ATT_SR_SCALE_GRADS, ATT_SR_SCALE_DS, ATT_SR_OUT_Q, ATT_SR_OUT_K, ATT_SR_OUT_V,
    ATT_SR_CARRY_Q, ATT_SR_CARRY_K, ATT_SR_CARRY_V, ATT_SR_GROUP_K, ATT_SR_GROUP_V, ATT_SR_COUNT
};
enum { /* the accumulations: the forward's, then the backward's own */
    ATT_SC_SCORES, ATT_SC_SUM, ATT_SC_VALUES, ATT_SC_SPLIT_SUM, ATT_SC_SPLIT_ACC, ATT_SC_DP, ATT_SC_ROW_DOT, ATT_SC_Q, ATT_SC_K, ATT_SC_V,
    ATT_SC_GROUP_K, ATT_SC_GROUP_V, ATT_SC_CARRY_Q, ATT_SC_CARRY_K, ATT_SC_CARRY_V, ATT_SC_COUNT
};

typedef struct {
    round_to r[ATT_SR_COUNT];
    att_acc_set a[ATT_SC_COUNT];
    int flush;                       /* the flush-to-zero option */
    int64_t emin, w;                 /* the compute format's emin (with flush); the bounds' precision */
    int64_t S, E;
    bigint num, den;                 /* sigma = num / den, or 1/sqrt(E) when den is 0 */
    int has_methods, online, exp2, reciprocal, fast_log, has_mma, probabilities; /* the named algorithm's methods (_problem.Methods) */
    int64_t block_size, split;       /* 0: none */
    int has_weights, has_bias;
    floatfmt weights;                /* the weights' format */
    int backward;                    /* the backward's settings: its paths in the backward's slots, the forward-only ones empty */
    int rounded_p, scale_ds, grouped; /* the backward's methods */
    int64_t query_block, key_block;  /* backward_blocks, 0 without */
    int bounded;                     /* the factor the scores are multiplied by has a bound: */
    dyad factor_lo, factor_hi;       /* ... its interval */
    int scale_bounded;               /* the scale held in the compute format has a bound: */
    dyad scale_lo, scale_hi;         /* ... its interval */
} att_settings;

void att_settings_init(att_settings *s);
void att_settings_free(att_settings *s);
int att_settings_prepare(att_settings *s);
int att_tol_build(att_tol *t, int *applicable, int *bad, const att_settings *s, int normal);
int att_prog_build(att_prog *g, int *applicable, int *bad, const att_settings *s, int sign);

/* attention_tol.c's steps shared with the backward (attention_grad_tol.c): exp(x) - 1's ends, an accumulation's
   bound (att_acc), the program's steps and the constants */
int expm1_end(dyad *r, const dyad *x, int64_t p, int up);
int radius_f64(dyad *r, int *finite, const floatfmt *f64, const unsigned char *x);
int row_unbounded(const att_call *a, const floatfmt *f64, const att_row *w, size_t qr, size_t kr0, size_t moff, size_t mstep, int *nan);
void att_masked_nan(int *row, unsigned char *col, const att_row *w, const att_call *a, size_t vr0);
int acc_apply(ivl *x, const att_acc *c, size_t n, const dyad *mass, int64_t w, int *unb);
int prog_score(ivl *s, int *unb, const att_prog *g, const product_sums *ps, int64_t E);
int lean_vanish(ivl *x, int *unb, unsigned char *vanish, const round_bound *b, int64_t w);
int prog_logit(ivl *x, int *unb, unsigned char *vanish, const att_prog *g, const ivl *score, const ivl *bias);
int prog_bias(ivl *b, int *unb, unsigned char *vanish, const att_prog *g, int64_t emin, const dyad *value, const dyad *radius);
int acc_of(att_acc *c, const att_acc_set *a, int64_t first, int64_t last, int64_t w, int flush);
int acc_units(dyad *r, dyad *a, dyad *a2, dyad *theta, int *bad, const floatfmt *f, int rnd, int flush);
int acc_terms(dyad *gamma, dyad *constant, dyad *largest, int *bounded, const att_acc_set *a, int64_t n, int64_t w, int flush);
int dyad_words(dyad *r, const uint64_t *w, size_t n, int64_t e);
int exp_overflows(const dyad *x);

/* attention_grad_tol.c: the backward's tolerance (proofs/scaled_dot_product_attention_backward.md, The tolerance) */
enum { /* Lemma 1 at the backward's boundaries (att_gtol.lean) */
    ATT_GL_PROBS, ATT_GL_RECIPROCAL, ATT_GL_DP, ATT_GL_DIFF, ATT_GL_DS, ATT_GL_SCALE, ATT_GL_SCALE_DS, ATT_GL_WEIGHTS, ATT_GL_EXP2_LSE, ATT_GL_SHIFT,
    ATT_GL_EXP, ATT_GL_OUT_Q, ATT_GL_OUT_K, ATT_GL_OUT_V, ATT_GL_GROUP_K, ATT_GL_GROUP_V, ATT_GL_COUNT
};
enum { ATT_GA_DP, ATT_GA_ROW_DOT, ATT_GA_Q, ATT_GA_K, ATT_GA_V, ATT_GA_GROUP_K, ATT_GA_GROUP_V, ATT_GA_COUNT }; /* its accumulations */
enum { ATT_GM_EXP2 = 1, ATT_GM_RECIPROCAL = 2, ATT_GM_WEIGHTS = 4, ATT_GM_ROUNDED_P = 8, ATT_GM_SCALE_DS = 16, ATT_GM_GROUPED = 32, ATT_GM_BLOCKED = 64,
       ATT_GM_MMA = 128 }; /* its methods (attention_algorithms.md) */

typedef struct {             /* Lemma C's constants for one carried sum (foundations.md, Lemma C) */
    round_bound round;          /* Lemma 1 at the rounding to the carry format */
    att_acc acc;             /* Lemma 2's terms of the any-order method per term count, up to a block's terms + 2 */
    dyad abs;                /* the accumulator's absolute unit */
    int contained;           /* the carry format's values are values of the accumulator's (an empty block leaves the value) */
    int scale_bounded;       /* the scale has a bound: */
    dyad scale_lo, scale_hi, alpha, alpha_one; /* ... its interval, |scale| and max(1, |scale|) */
    int64_t w;
} att_carry;

void att_carry_init(att_carry *k);
void att_carry_free(att_carry *k);
int att_carry_build(att_carry *k, const round_to *carry, const att_acc_set *acc, int64_t last, int scale_bounded, const dyad *scale_lo,
                    const dyad *scale_hi, int flush, int64_t w);
int att_carry_add(dyad c[2], unsigned char *status, const att_carry *k, int scaled, const dyad *lo, const dyad *hi, const dyad *mass, int64_t count,
                  const dyad *F);

typedef struct {
    int normal;              /* the normal standard, else any order */
    int sums_normal;         /* the gradients' sums under the normal standard (not with backward_blocks) */
    int closed;              /* the closed form's constants apply */
    int tables;              /* its weights may come from Lemma Dt's tables */
    int64_t query_block, key_block; /* backward_blocks, 0 without */
    att_carry carry[3];      /* ... Lemma C's constants per gradient (grad_query, grad_key, grad_value) */
    int methods;             /* ATT_GM_* */
    int flush;               /* flush to zero: inputs and results below 2**emin of the compute format may be zero */
    int64_t emin, w, S, Ev;  /* the compute format's emin; the bounds' precision; keys per row; dP's terms */
    int64_t nq, nkv;         /* the terms of each grad_query sum and of each grad_key and grad_value sum */
    att_tol t;               /* the closed form, for the probabilities */
    att_prog g;              /* the step-by-step program's steps 1 to 7 */
    round_bound lean[ATT_GL_COUNT];
    att_acc acc[ATT_GA_COUNT]; /* Lemma 2's (or T's) terms per count, or one rounding for an exact accumulation */
    sum_bounds dp;           /* the normal standard's Lemma S for dP */
    floatfmt row_dot_f;      /* D's accumulator */
    floatfmt q_f, k_f, v_f;  /* the gradients' accumulators */
    int row_dot_rnd, row_dot_active;
    int scale_bounded;       /* the scale held in the compute format has a bound: */
    dyad scale_lo, scale_hi; /* ... its interval */
} att_gtol;

typedef struct {             /* one row's P', dP' and dS' over its S keys (att_gtol_row) */
    int nan, p_unb, ds_unb, ds_skip, closed; /* closed: P' from the closed form */
    int p_nan, d_nan;        /* P' may be NaN, D' may be NaN (scaled_dot_product_attention_backward.md, Masked keys) */
    int q_nan;               /* a pair's mark (mark) makes grad_query's row NaN */
    int g_unb;               /* an element of its output gradient row has no bound as an earlier result */
    size_t cap;
    ivl *P, *DP, *DS;
    ivl *L, *B, *Y, *Wt;     /* the program's per-key scratch */
    unsigned char *V;        /* ... and which kept keys may vanish */
    unsigned char *mark;     /* per key: its pair's marks (ATT_KEY_DS_NAN, ATT_KEY_P_NAN), in V's block */
    unsigned char *mnan;     /* ... and, with a given logsumexp, whether it is a masked key whose logit may overflow */
    att_soft sf;
} att_gtol_out;

/* a tile row's flags (att_gtol_out's) */
enum { ATT_GF_NAN = 1, ATT_GF_P_UNB = 2, ATT_GF_DS_UNB = 4, ATT_GF_DS_SKIP = 8, ATT_GF_G_UNB = 16, ATT_GF_P_NAN = 32, ATT_GF_D_NAN = 64, ATT_GF_Q_NAN = 128 };

typedef struct {             /* a call of the backward's tolerance: its constants, operands, units and words */
    const att_gtol *gr;
    att_call a;              /* Q's and K's rows for the scores, the tables, the mask, S, Ev, E, the scale */
    const operand *gd, *vd;  /* the output gradient's and V's rows for dP */
    const operand *gs, *qs, *ks; /* the output gradient's, Q's and K's rows for the gradient sums */
    const operand *od, *ld;  /* the forward's given output (rows of Ev, dP's main range) and logsumexp (rows of one), or NULL */
    /* inputs that are earlier results (scaled_dot_product_attention_backward.md, Results as inputs), beside a's Q, K and mask
       radii: V's, the output gradient's and the given output's radii as operands (rows of Ev), the given logsumexp's as
       float64 per row; NULL where exact */
    const operand *rv, *rg, *ro;
    const unsigned char *lrad;
    uint64_t *x[3];          /* the gradient sums' exact factors (grad_value's, grad_key's, grad_query's) at 2**ux, wx words each */
    uint64_t *xr[3];         /* ... their radii as earlier results (unsigned), or NULL where exact */
    unsigned char *xsub[3];  /* ... with flush, those a flush may read as zero */
    int64_t ux[3];
    int wx[3];
    int64_t up, ud;          /* the units of P' and dS' ends (their formats' least values) */
    int64_t pmin, dmin;      /* at least these bits for P' and dS' ends (a call made again where its ends needed them) */
    int wp, wd, ws[3];       /* the words of P' and dS' ends, and of each gradient's sums */
    int64_t plim, dlim;      /* the most bits a P' or dS' end may take, its sign's included: those its sums are sized for */
    int fast;                /* the fast path: three-word ends, one-word factors, four-word sums */
    floatfmt out, f64;       /* the gradients' format, and float64 */
    bigint out_nan[2], f64_nan[2]; /* their NaN encodings, which out and f64 point to */
    size_t out_size;
    int rnd, ovf;
    const unsigned char *ref[3]; /* the references' encodings: grad_value's, grad_key's, grad_query's */
    uint64_t *qstates;       /* query rows broadcast over several key and value blocks: per slot E grad_query sums */
    int64_t *qcounts;        /* ... their counts of terms that can be nonzero */
    unsigned char *qunb;     /* ... and whether some copy has no bound */
    unsigned char *qnan;     /* ... and per element whether some copy may make it NaN (Masked keys) */
} att_gtol_call;

#define ATT_GR_INFO 8        /* a tile row's info: query row, query index, mask offset and step, output-gradient row, its
                                broadcast slot (-1 for none), copy and copies */

typedef struct {             /* a key block's grad_key sums, or a value block's grad_value sums, over the units that share it */
    size_t r0, cols, elements; /* its first row (K's or V's), E or Ev per key, S cols */
    int ws;                  /* its sums' words */
    uint64_t *sum;           /* per element: its sum's values */
    int64_t *count;          /* any order: per element, its terms that can be nonzero */
    unsigned char *started;  /* per key: its sums have had a term not zero */
    int64_t rows;            /* its rows so far: the next term's index */
    int unb;                 /* it has no bound */
    int nan;                 /* a row may make every element NaN (scaled_dot_product_attention_backward.md, Masked keys) */
    unsigned char *nanel;    /* ... and per element whether one may make it NaN */
    dyad *group;             /* grouped_heads: per element its sum over the heads (lo, hi, mass) */
    unsigned char *gunb;     /* ... and whether some head's sum has no bound */
    int64_t parts;           /* ... the heads folded so far */
    dyad *carried;           /* backward_blocks: per element its carried value (lo, hi) */
    unsigned char *cstatus;  /* ... 0 none yet, 1 a value, 2 no bound */
    dyad *dsum;              /* ... a key block's per key sum of |dS'| over the block of query rows, then per column of Q its sum of |q| */
    size_t dcount;           /* ... S + E of them */
} att_gtol_block;

typedef struct {             /* one key and value unit's tile */
    size_t kr0, vr0, cap, T;
    int64_t *rinfo;          /* per tile row: ATT_GR_INFO values */
    unsigned char *flags;    /* per tile row: ATT_GF_* */
    uint64_t *plo, *phi, *dlo, *dhi; /* per tile row and key: P''s and dS''s ends */
    unsigned char *kinds;    /* ... the key's part in the row (ATT_KEY_*) and the pair's marks */
    int64_t *need;           /* per tile row: the bits its P' and dS' ends need where the call's words do not hold them, else 0 */
    att_gtol_block *kb, *vb; /* the blocks it adds to */
} att_gtol_group;

void att_gtol_init(att_gtol *g);
void att_gtol_free(att_gtol *g);
int att_gtol_build(att_gtol *gr, int *bad, const att_settings *s, const att_call *a, int normal, int closed, int sign, int64_t Ev, int64_t nq,
                   int64_t nkv, int64_t heads);
void att_gtol_out_init(att_gtol_out *o);
void att_gtol_out_free(att_gtol_out *o);
void att_gtol_call_init(att_gtol_call *c);
void att_gtol_call_free(att_gtol_call *c);
int att_gtol_row(att_gtol_out *o, att_row *w, const att_gtol_call *c, size_t qr, size_t i, size_t moff, size_t mstep, size_t kr0, size_t vr0, size_t gr0);
int att_gtol_call_prepare(att_gtol_call *c);
void att_gtol_group_init(att_gtol_group *g);
void att_gtol_group_free(att_gtol_group *g);
int att_gtol_block_start(att_gtol_block *b, const att_gtol_call *c, int key, size_t r0);
void att_gtol_block_free(att_gtol_block *b);
int att_gtol_group_start(att_gtol_group *g, const att_gtol_call *c, size_t kr0, size_t vr0, att_gtol_block *kb, att_gtol_block *vb, size_t cap);
int att_gtol_tile_rows(size_t *closed, att_gtol_group *g, const att_gtol_call *c, size_t r0, size_t r1);
int att_gtol_tile_keys(att_gtol_group *g, const att_gtol_call *c, size_t j0, size_t j1);
int att_gtol_query_slots(att_gtol_call *c, size_t count);
int att_gtol_tile_queries(const att_gtol_group *g, att_gtol_call *c, size_t r0, size_t r1, unsigned char *tol, unsigned char *low,
                          unsigned char *high, unsigned char *flags);
int att_gtol_tile_done(att_gtol_group *g, const att_gtol_call *c);
int att_gtol_group_fold(att_gtol_group *g, const att_gtol_call *c, size_t j0, size_t j1);
int att_gtol_group_carry(att_gtol_group *g, const att_gtol_call *c, size_t j0, size_t j1);
int att_gtol_group_carried(att_gtol_group *g);
void att_gtol_group_folded(att_gtol_group *g);
int att_gtol_block_finish(const att_gtol_block *b, const att_gtol_call *c, int key, size_t j0, size_t j1, unsigned char *tol, unsigned char *low,
                          unsigned char *high, unsigned char *flags);

/* attention_grad_tol.c: an operand's extent, shared with attention_gref.c */
void operand_extent(int64_t *top, int64_t *low, int *any, const operand *x);

/* attention_gref.c: the backward's reference (proofs/scaled_dot_product_attention_backward.md, The reference output) */
#define ATT_REF_Q 190        /* P's ends at 2**-ATT_REF_Q; dS's that many bits below the call's bound on |dS| */
enum { ATT_RF_NAN = 1, ATT_RF_DS_SPECIAL = 2, ATT_RF_NO_ENCLOSURE = 4, ATT_RF_EQUAL = 8, ATT_RF_UNIFORM = 16 }; /* a tile row's flags */

typedef struct {             /* a call of the backward's reference: its operands, units and words */
    att_call a;              /* Q's and K's rows for the scores, Lemma Dt's tables, the mask, S, Ev, E, u, the scale */
    const operand *gd, *vd;  /* the output gradient's and V's rows for dP */
    const operand *gs, *qs, *ks; /* the output gradient's, Q's and K's rows for the gradient sums */
    uint64_t *x[3];          /* their finite values as integers at 2**ux, wx words each (grad_value's, grad_key's, grad_query's factors) */
    int64_t ux[3], ud, edp;  /* ...; dS's ends' unit; dP's (the integers of the exact analysis) */
    int wx[3], ws[3];        /* ...; each gradient's sums' words */
    int fast;                /* three-word ends, one-word factors, four-word sums */
    rat sigma;               /* the scale, when rational */
    dyad slo, shi;           /* ... else 1/sqrt(E) enclosed */
    dyad sabs_lo, sabs_hi;   /* |sigma| enclosed (Lemma X's weights) */
    int64_t p;               /* the first enclosure's working precision */
    floatfmt out;
    bigint out_nan[2];
    size_t out_size;
    int rnd, ovf, neg_zero;  /* neg_zero: an exact zero with terms is -0 (rounding toward -inf) */
    /* query rows broadcast over several key and value blocks: per slot E elements' state between copies */
    uint64_t *qsum;
    int64_t *qcount;
    unsigned char *qspec, *qflags;
    rat **qrat;
    int64_t *qterms;
    size_t qslots;
} att_gref_call;

typedef struct {             /* a key block's grad_key elements, or a value block's grad_value elements, over the units that share it */
    size_t cols, elements;   /* E or Ev per key; S cols */
    int ws;                  /* its sums' words */
    uint64_t *sum;           /* per element: its ends' sums lo, hi */
    int64_t *count;          /* ... its irrational terms */
    unsigned char *spec;     /* ... its non-finite value (0 none, else 8 | VALUE_* | neg << 2) */
    rat **rat;               /* ... its rational part (NULL for 0) */
    int64_t terms;           /* its rows so far */
} att_gref_block;

typedef struct {             /* one key and value unit's tile */
    size_t kr0, vr0, cap, T, S, E, Ev;
    int64_t *rinfo;          /* per tile row: ATT_GR_INFO values */
    unsigned char *flags;    /* per tile row: ATT_RF_* */
    size_t *n;               /* ... its kept count */
    unsigned char *kept;     /* per tile row and key: 1 kept (in a NaN row, its logit is not -inf), 2 its dS may be irrational (not 0) */
    unsigned char *dspec;    /* ... the row's non-finite dS, for ATT_RF_DS_SPECIAL rows */
    uint64_t *plo, *phi, *dlo, *dhi; /* ... P's and dS's ends (three words) */
    bigint **dsnum;          /* per tile row: a uniform row's n dP_j - sum dP per key (at 2**edp), else NULL */
    bigint lp, ld, *mp, *md; /* the tile's equal rows' common denominator (of n) and uniform rows' (of n**2), each row's multiplier */
    att_gref_block *kb, *vb; /* the blocks it adds to */
} att_gref_group;

void att_gref_call_init(att_gref_call *c);
void att_gref_call_free(att_gref_call *c);
int att_gref_call_prepare(att_gref_call *c, int64_t nq, int64_t nkv);
int att_gref_query_slots(att_gref_call *c, size_t count);
void att_gref_group_init(att_gref_group *g);
void att_gref_group_free(att_gref_group *g);
int att_gref_block_start(att_gref_block *b, const att_gref_call *c, int key);
void att_gref_block_free(att_gref_block *b);
int att_gref_group_start(att_gref_group *g, const att_gref_call *c, size_t kr0, size_t vr0, att_gref_block *kb, att_gref_block *vb, size_t cap);
int att_gref_tile_rows(att_gref_group *g, const att_gref_call *c, size_t r0, size_t r1);
int att_gref_tile_prep(att_gref_group *g, const att_gref_call *c);
int att_gref_tile_keys(att_gref_group *g, const att_gref_call *c, size_t j0, size_t j1);
int att_gref_tile_queries(const att_gref_group *g, att_gref_call *c, size_t r0, size_t r1, unsigned char *enc, entry *entries, unsigned char *status);
void att_gref_tile_done(att_gref_group *g);
int att_gref_block_finish(const att_gref_block *b, const att_gref_call *c, int key, size_t j0, size_t j1, unsigned char *enc, entry *entries,
                          unsigned char *status);

int normal_scale(int *kind, int *neg, bigint *sig, int64_t *e, const floatfmt *f, const bigint *num, const bigint *den, int64_t E);

/* attention_grad_refine.c: the backward's refinement (proofs/scaled_dot_product_attention_backward.md, Refinement) */
typedef struct {             /* a row reaching an undecided element: its descriptor, and while a tile works on it its exact
                                quantities and its intervals at p */
    size_t qr, i, moff, mstep, gr0, kr0, vr0;
    int ready, nan, has_far, sorted; /* sorted: order sorted (grow_order) */
    int64_t p;                /* the precision of its intervals */
    size_t n, top, ref, F;    /* kept keys; the extreme score's key; the largest logit's key (the weights' reference); the largest logit's far key */
    size_t *keys, *pos;       /* the kept keys; per key of the block its position + 1 among them (0: not kept) */
    dyad *sd, *dp, *bias, *lk; /* per kept key: score, dP, mask value, a rational sigma's logit order */
    gkeyed *order;            /* the kept keys sorted into groups of equal logits */
    unsigned char *far;       /* per kept key: far (Far keys) */
    ivl *x, *P, *dS, *dS2, *dPr, *dSr, *om, xF; /* per kept key: argument, P, dS, the cancellation-free dS, Delta P and Delta dS
                                                   relative to e**-(x_F) (kept) or to the key's own weight e**-(x_m) (far),
                                                   omega = e**(x_F - x_m) (far); x_F */
} att_grow;

typedef struct {             /* an undecided element */
    int kind;                 /* 0 grad_value (P g), 1 grad_key (sigma dS q), 2 grad_query (sigma dS k) */
    size_t j, col;            /* its key in the block (grad_value, grad_key) and its column */
    size_t first, count;      /* its rows in the row list */
} att_gelem;

typedef struct att_gref_work att_gref_work; /* the rounds' state (attention_grad_refine.c) */

typedef struct {
    const att_gref_call *c;
    att_grow *rows;
    size_t nrows, count;
    att_gelem *elems;
    size_t *rowlist;
    unsigned char *enc, *status; /* per element: its encoding and status (1 undecided) */
    entry *entries;
    dyad sabs_lo, sabs_hi, slo, shi; /* |sigma| and 1/sqrt(E) at the round's precision */
    dyad sfar_lo, sfar_hi;           /* |sigma| at the round's precision plus 128 bits: the far groups' factors */
    att_gref_work *work;
} att_gref_refine;

void att_gref_refine_init(att_gref_refine *f);
void att_gref_refine_free(att_gref_refine *f);
void att_gref_refine_waves(const att_gref_refine *f, size_t *waves, size_t *split);
int att_gref_refine_start(att_gref_refine *f, int64_t p0, int64_t cap);
int att_gref_refine_next(att_gref_refine *f, size_t *tiles);
int att_gref_refine_tile(att_gref_refine *f, size_t t);

/* attention_normal.c: the forward's normal answer (proofs/scaled_dot_product_attention.md, The normal answer), and
   below the backward's */
typedef struct {
    femu x;                  /* the compute format's arithmetic: to nearest, ties to even, with the call's flush */
    floatfmt f;              /* the compute format */
    fvalue sigma;            /* the scale held in it */
} att_normal;

/* the backward's normal answer (proofs/scaled_dot_product_attention_backward.md, The normal answer) */
typedef struct {
    att_call a;              /* Q's and K's rows for the scores, the mask, S, Ev, E */
    att_normal nm;           /* the compute format's arithmetic and the scale held in it */
    const operand *gd, *vd;  /* the output gradient's and V's rows (Ev per row); Q's and K's are a's */
    floatfmt out;
    bigint out_nan[2], compute_nan[2]; /* the NaN encodings out's and nm's format point to */
    size_t out_size;
    int rnd, ovf;
    fvalue *qacc;            /* query rows broadcast over several key and value blocks: per slot E running sums */
    unsigned char *qall;     /* ... whether every term so far is finite */
    int64_t *qn;             /* ... their terms so far */
    size_t qslots;
} att_gnorm_call;

typedef struct {             /* a key block's grad_key sums, or a value block's grad_value sums, over the units that share it */
    size_t cols;             /* E or Ev per key */
    fvalue *acc;             /* per element: its running sum in index order */
    unsigned char *all;      /* ... whether every term so far is finite (else no slots) */
    int64_t *n;              /* ... its terms so far */
} att_gnorm_block;

typedef struct {             /* one key and value unit's tile */
    size_t kr0, vr0, cap, T, S, E, Ev;
    int64_t *rinfo;          /* per tile row: ATT_GR_INFO values */
    fvalue *P, *DS;          /* per tile row and key */
    att_gnorm_block *kb, *vb; /* the blocks it adds to */
} att_gnorm_group;

void att_gnorm_call_init(att_gnorm_call *c);
void att_gnorm_call_free(att_gnorm_call *c);
int att_gnorm_query_slots(att_gnorm_call *c, size_t count);
int att_gnorm_block_start(att_gnorm_block *b, const att_gnorm_call *c, size_t cols);
void att_gnorm_block_free(att_gnorm_block *b);
int att_gnorm_block_finish(const att_gnorm_block *b, const att_gnorm_call *c, int scaled, size_t j0, size_t j1, unsigned char *enc, unsigned char *status);
void att_gnorm_group_init(att_gnorm_group *g);
void att_gnorm_group_free(att_gnorm_group *g);
int att_gnorm_group_start(att_gnorm_group *g, const att_gnorm_call *c, size_t kr0, size_t vr0, att_gnorm_block *kb, att_gnorm_block *vb, size_t cap);
int att_gnorm_tile_rows(att_gnorm_group *g, const att_gnorm_call *c, size_t r0, size_t r1);
int att_gnorm_tile_keys(att_gnorm_group *g, const att_gnorm_call *c, size_t j0, size_t j1);
int att_gnorm_tile_queries(const att_gnorm_group *g, att_gnorm_call *c, size_t r0, size_t r1, unsigned char *enc, unsigned char *status);
int att_gnorm_slots(unsigned char *enc, const att_gnorm_call *c, int which, size_t index, const int64_t *rows, size_t count);

int att_normal_softmax(int *kind, fvalue *top, fvalue *total, fvalue *logits, fvalue *weights, fvalue *terms, fvalue *scratch, const att_call *a,
                       const att_normal *nm, size_t qr, size_t i, size_t moff, size_t mstep, size_t kr0);
int att_normal_row(const att_call *a, const att_normal *nm, size_t qr, size_t i, size_t moff, size_t mstep, size_t kr0, size_t vr0, unsigned char *enc,
                   unsigned char *lse_enc);
int att_program_row(att_row *w, const att_call *a, const att_prog *g, size_t qr, size_t i, size_t moff, size_t mstep, size_t kr0, size_t vr0,
                    const unsigned char *out_refs, const unsigned char *lse_ref, unsigned char *tol, unsigned char *lows, unsigned char *highs,
                    unsigned char *flags, unsigned char *lse_tol, unsigned char *lse_low, unsigned char *lse_high, unsigned char *lse_flag,
                    unsigned char *status);

/* matrix_exp.c: the rationality test (matrix_exp.md, Rational parts) */
int mexp_rational(int *rational, rat *values, size_t n, int parts, const dyad *A, const size_t *wanted, size_t count);

/* matrix_exp.c: the reference */
typedef struct {           /* matrix_exp's reference for a batch of matrices (matrix_exp.md, The reference output) */
    size_t count, n;       /* matrices of n x n entries */
    int parts;             /* 1 real, 2 complex */
    size_t r0, r1, c0, c1; /* the wanted entries: rows r0 .. r1 - 1, columns c0 .. c1 - 1 */
    dyad *A;               /* count x parts x n x n entries, a plane per part */
    unsigned char *finite; /* per matrix: every entry finite */
    floatfmt out;          /* the output part format, its bytes, rounding and overflow mode */
    bigint out_nan[2];     /* out's NaN encodings, which it points to */
    size_t size;
    int rnd, ovf;
    int64_t start, cap;    /* the precision loop's first and last precisions */
    unsigned char *enc;    /* per wanted part: its encoding, */
    unsigned char *status; /* 0 decided, 1 undecided at the cap, 2 past the norm's range, 3 past the products' size */
    entry *entries;        /* and its exact entry */
    int whole, started;    /* small matrices: whole references per tile */
    size_t mi, k;          /* larger ones: the matrix in progress and its exponential's phase */
    int stage, tested, P;  /* its step, whether its rationality test ran, its parts (1 for a real complex matrix) */
    int64_t p, extra;      /* its precision and extra bits */
    uint64_t *reach;       /* its pattern's closure */
    int64_t *scale;        /* per matrix: every wanted part is 2**scale times the computed one (mref_balance) */
    imat M;                /* it at the current limbs */
    mexp ex;               /* and its exponential */
} mref;

void mref_free(mref *x);
int mref_init(mref *x, size_t count, size_t n, int parts, size_t r0, size_t r1, size_t c0, size_t c1, const floatfmt *out, size_t size, int rnd,
              int ovf, int64_t start, int64_t cap);
int mref_balance(mref *x, size_t m);
int mref_next(mref *x, size_t *tiles);
int mref_tile(mref *x, size_t t);

/* matrix_exp.c: the tolerance (matrix_exp.md, The tolerance) */
#define MEXP_MAX_PIECES 256 /* the ball's pieces at most, and no ball past ||A||_inf = 256 */
typedef struct {
    int kind, a;
    size_t b;
} mtol_job;

#define MTOL_EXPS 5
typedef struct {           /* matrix_exp's tolerance for a batch of matrices */
    size_t count, n;       /* matrices of n x n entries */
    int parts;
    size_t r0, r1, c0, c1; /* the wanted entries */
    dyad *A, *R;           /* the stored values and their radii (R NULL: none), count x parts x n x n */
    unsigned char *finite, *bounded; /* per matrix: every value finite; every radius finite */
    floatfmt F, out, f64;  /* the compute format, the output part format, float64 */
    bigint F_nan[2], out_nan[2], f64_nan[2]; /* their NaN encodings, which F, out and f64 point to */
    int flush, rnd, ovf;
    int64_t read_emin;     /* with flush: an entry part below 2**read_emin may be read as zero (part_flush_emin) */
    size_t size;           /* the output part's bytes */
    dyad allowance;        /* the factor c (n + 16) 2**-p, rounded up */
    round_bound held;         /* Lemma 1 at F */
    int64_t w;             /* the working precision 2 max(p_F, p_out) + 64 */
    unsigned char *refs;   /* per wanted part: the reference's encoding; then the outputs: */
    unsigned char *tol, *low, *high, *flags;
    int whole, started, skip;
    size_t mi;             /* larger matrices: the one in progress, */
    mtol_job *jobs;      /* its jobs, the next one to run */
    size_t njobs, capjobs, job;
    /* its working state */
    dyad norm, r, spread, rho_h, half_h, rest;
    int has_box, has_ball, pieces, Lball;
    size_t tiles, nstats;
    imat box, center, A0, Win, Bin, Hin, G, Gn, GB, H, Hn, HA, Lq, bq, Q, Sin, Cols, S;
    mexp ex[MTOL_EXPS];    /* exp of the box, the center, and W's, B's and H_0's inputs */
    imat_lines rows, colsB, colsA, colsW, srows, scols;
    dyad *stats;           /* the pieces' rows' sums and columns' maxima, the tiles' partial maxima */
} mtol;

void mtol_free(mtol *x);
int mtol_init(mtol *x, size_t count, size_t n, int parts, int radii, size_t r0, size_t r1, size_t c0, size_t c1, const floatfmt *F, int flush, int64_t read_emin,
              const bigint *allow_num, const bigint *allow_den, const floatfmt *out, size_t size, int rnd, int ovf, const floatfmt *f64,
              const unsigned char *refs);
int mtol_next(mtol *x, size_t *tiles);
int mtol_tile(mtol *x, size_t t);

#endif
