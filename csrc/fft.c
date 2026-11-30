/* Discrete Fourier transforms (proofs/fft.md): the reference of fft and ifft from an interval transform at a working
   precision; an exact pass for the parts it leaves undecided, by number theoretic transforms of the scaled inputs
   modulo primes, which proves each part zero, rational with its exact value, or irrational; the interval transform at
   doubled precision for the irrational ones; and the tolerance of Lemma N (foundations.md). Every call owns its tables,
   so calls on different rows run on threads without sharing anything. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"
#include "words.h"

/* ---------------------------------------------------------------- complex intervals */

typedef struct {
    ivl re, im;
} cv;

static void cv_init(cv *x) {
    ivl_init(&x->re);
    ivl_init(&x->im);
}

static void cv_free(cv *x) {
    ivl_free(&x->re);
    ivl_free(&x->im);
}

static cv *cv_alloc(size_t n) {
    cv *x = malloc((n + 1) * sizeof *x);
    if (x)
        for (size_t i = 0; i < n; i++) cv_init(&x[i]);
    return x;
}

static void cv_release(cv *x, size_t n) {
    if (!x) return;
    for (size_t i = 0; i < n; i++) cv_free(&x[i]);
    free(x);
}

static int cv_copy(cv *r, const cv *x) {
    int rc = ivl_copy(&r->re, &x->re);
    return rc ? rc : ivl_copy(&r->im, &x->im);
}

static int cv_zero(cv *r) {
    int rc = dyad_set_si(&r->re.lo, 0, 0);
    if (!rc) rc = dyad_set_si(&r->re.hi, 0, 0);
    if (!rc) rc = dyad_set_si(&r->im.lo, 0, 0);
    if (!rc) rc = dyad_set_si(&r->im.hi, 0, 0);
    return rc;
}

/* r = a + b or a - b (r may be a) */
static int cv_add(cv *r, const cv *a, const cv *b, int64_t p) {
    int rc = ivl_add(&r->re, &a->re, &b->re, p);
    return rc ? rc : ivl_add(&r->im, &a->im, &b->im, p);
}

static int cv_sub(cv *r, const cv *a, const cv *b, int64_t p) {
    int rc = ivl_sub(&r->re, &a->re, &b->re, p);
    return rc ? rc : ivl_sub(&r->im, &a->im, &b->im, p);
}

/* -x exactly (r may be x) */
static int ivl_neg(ivl *r, const ivl *x) {
    ivl t;
    ivl_init(&t);
    int rc = dyad_neg(&t.lo, &x->hi);
    if (!rc) rc = dyad_neg(&t.hi, &x->lo);
    if (!rc) rc = ivl_copy(r, &t);
    ivl_free(&t);
    return rc;
}

/* r = x i**q exactly (r may be x) */
static int cv_rot(cv *r, const cv *x, int q) {
    q &= 3;
    if (!q) return r == x ? 0 : cv_copy(r, x);
    cv t;
    cv_init(&t);
    int rc;
    if (q == 2) {
        rc = ivl_neg(&t.re, &x->re);
        if (!rc) rc = ivl_neg(&t.im, &x->im);
    } else { /* i (a + ib) = -b + ia; -i (a + ib) = b - ia */
        rc = q == 1 ? ivl_neg(&t.re, &x->im) : ivl_copy(&t.re, &x->im);
        if (!rc) rc = q == 1 ? ivl_copy(&t.im, &x->re) : ivl_neg(&t.im, &x->re);
    }
    if (!rc) rc = cv_copy(r, &t);
    cv_free(&t);
    return rc;
}

/* r = a b, with scratch s[4] (r may be a or b) */
static int cv_mul(cv *r, const cv *a, const cv *b, int64_t p, ivl *s) {
    int rc = ivl_mul(&s[0], &a->re, &b->re, p);
    if (!rc) rc = ivl_mul(&s[1], &a->im, &b->im, p);
    if (!rc) rc = ivl_mul(&s[2], &a->re, &b->im, p);
    if (!rc) rc = ivl_mul(&s[3], &a->im, &b->re, p);
    if (!rc) rc = ivl_sub(&r->re, &s[0], &s[1], p);
    if (!rc) rc = ivl_add(&r->im, &s[2], &s[3], p);
    return rc;
}

/* ---------------------------------------------------------------- blocks (proofs/fft.md, Several axes) */

/* A block: the transform of one batch index over d transformed axes of lengths n[0 .. d-1], held row-major in that
   order (the last, the Hermitian axis of the real and Hermitian forms, varies fastest); V = n[0] ... n[d-1], and
   d = 0 a single element */
typedef struct {
    int d;
    size_t n[FFT_MAX_DIMS], stride[FFT_MAX_DIMS], V;
} block_shape;

static void block_shape_init(block_shape *S, int d, const size_t *n) {
    S->d = d;
    S->V = 1;
    for (int a = d - 1; a >= 0; a--) {
        S->n[a] = n[a];
        S->stride[a] = S->V;
        S->V *= n[a];
    }
}

/* the multi-index of the block's element f */
static void block_digits(size_t *k, size_t f, const block_shape *S) {
    for (int a = S->d - 1; a >= 0; a--) {
        k[a] = f % S->n[a];
        f /= S->n[a];
    }
}

/* Whether index j of the Hermitian axis, of length n, has the weight c_j = 2: j != 0 and, for even n, j != n/2
   (proofs/fft.md, The real and Hermitian forms; Backward). The one copy of the rule: W's inputs for irfft and hfft,
   and a backward's weighted outputs. */
static int doubled(size_t j, size_t n) { return j && 2 * j != n; }

/* whether the block's output f is doubled under the options (FFT_WEIGHTED, on the Hermitian axis, the last) */
static int weighted_output(const block_shape *S, int options, size_t f) {
    return (options & FFT_WEIGHTED) && S->d && doubled(f % S->n[S->d - 1], S->n[S->d - 1]);
}

/* ---------------------------------------------------------------- fractions of a turn (foundations.md, Lemma Z) */

/* cos and sin of 2 pi k' / N for 0 <= k' <= N / 2, given pi in [pl, ph] at p + 8 bits: the parts Niven's theorem makes
   rational exactly where 12 k' is a multiple of N, the others by cos_sin_range */
static int turn_half(dyad *c, dyad *s, uint64_t k, uint64_t N, int64_t p, const dyad *pl, const dyad *ph) {
    static const int num_c[7] = {2, 0, 1, 0, -1, 0, -2}, num_s[7] = {0, 1, 0, 2, 0, 1, 0}; /* 2 cos, 2 sin; 0 marks irrational */
    static const int rat_c[7] = {1, 0, 1, 1, 1, 0, 1}, rat_s[7] = {1, 1, 0, 1, 0, 1, 1};
    int j = -1, rc = 0;
    if (!((12 * (k % N)) % N)) j = (int)(12 * k / N);
    int need = j < 0 || !rat_c[j] || !rat_s[j];
    if (need) {
        dyad lo, hi, num;
        dyad_init(&lo);
        dyad_init(&hi);
        dyad_init(&num);
        int64_t q = p + 8;
        rc = dyad_set_si(&num, (int64_t)(2 * k), 0);
        if (!rc && !(rc = dyad_mul(&lo, &num, pl, q, 0)) && !(rc = dyad_set_si(&num, (int64_t)N, 0))) rc = dyad_div(&lo, &lo, &num, q, 0);
        if (!rc && !(rc = dyad_set_si(&num, (int64_t)(2 * k), 0)) && !(rc = dyad_mul(&hi, &num, ph, q, 1)) && !(rc = dyad_set_si(&num, (int64_t)N, 0)))
            rc = dyad_div(&hi, &hi, &num, q, 1);
        if (!rc) rc = cos_sin_range(c, s, &lo, &hi, p);
        dyad_free(&lo);
        dyad_free(&hi);
        dyad_free(&num);
    }
    if (!rc && j >= 0 && rat_c[j] && !(rc = dyad_set_si(&c[0], num_c[j], -1))) rc = dyad_set_si(&c[1], num_c[j], -1);
    if (!rc && j >= 0 && rat_s[j] && !(rc = dyad_set_si(&s[0], num_s[j], -1))) rc = dyad_set_si(&s[1], num_s[j], -1);
    return rc;
}

/* c[0] <= cos(2 pi k / N) <= c[1] and s[0] <= sin(2 pi k / N) <= s[1], given pi in [pl, ph] at p + 8 bits */
static int turn_with(dyad *c, dyad *s, uint64_t k, uint64_t N, int64_t p, const dyad *pl, const dyad *ph) {
    k %= N;
    int mirror = 2 * k > N, rc = turn_half(c, s, mirror ? N - k : k, N, p, pl, ph);
    if (!rc && mirror) { /* sin(2 pi (N - k) / N) = -sin(2 pi k / N) */
        dyad t;
        dyad_init(&t);
        if (!(rc = dyad_neg(&t, &s[1])) && !(rc = dyad_neg(&s[1], &s[0]))) rc = dyad_copy(&s[0], &t);
        dyad_free(&t);
    }
    return rc;
}

int cos_sin_turn(dyad *c, dyad *s, uint64_t k, uint64_t N, int64_t p) {
    dyad pl, ph;
    dyad_init(&pl);
    dyad_init(&ph);
    int rc = pi_bounds(&pl, &ph, p + 8);
    if (!rc) rc = turn_with(c, s, k, N, p, &pl, &ph);
    dyad_free(&pl);
    dyad_free(&ph);
    return rc;
}

/* w = e(sign k / N), from c and s */
static int cv_turn(cv *w, const dyad *c, const dyad *s, int sign) {
    int rc = dyad_copy(&w->re.lo, &c[0]);
    if (!rc) rc = dyad_copy(&w->re.hi, &c[1]);
    if (!rc && sign > 0 && !(rc = dyad_copy(&w->im.lo, &s[0]))) rc = dyad_copy(&w->im.hi, &s[1]);
    if (!rc && sign < 0 && !(rc = dyad_neg(&w->im.lo, &s[1]))) rc = dyad_neg(&w->im.hi, &s[0]);
    return rc;
}

/* w[k] = e(sign k / N) for k < N at precision p: about sqrt(N) values by cos_sin_turn, the rest as products of two of
   them, and every multiple of N / 12 by cos_sin_turn itself (its rational parts exact) */
static int twiddles(cv *w, size_t N, int sign, int64_t p) {
    dyad pl, ph, c[2], s[2];
    dyad_init(&pl);
    dyad_init(&ph);
    for (int k = 0; k < 2; k++) {
        dyad_init(&c[k]);
        dyad_init(&s[k]);
    }
    size_t A = 1;
    while (A * A < N) A *= 2;
    size_t B = (N + A - 1) / A;
    cv *t2 = cv_alloc(B);
    ivl sc[4];
    for (int k = 0; k < 4; k++) ivl_init(&sc[k]);
    int rc = t2 ? pi_bounds(&pl, &ph, p + 8) : EXACTREF_NOMEM;
    for (size_t a = 0; !rc && a < A && a < N; a++)
        if (!(rc = turn_with(c, s, a, N, p, &pl, &ph))) rc = cv_turn(&w[a], c, s, sign);
    for (size_t b = 0; !rc && b < B; b++)
        if (!(rc = turn_with(c, s, b * A, N, p, &pl, &ph))) rc = cv_turn(&t2[b], c, s, sign);
    for (size_t k = A; !rc && k < N; k++) {
        if (!((12 * (k % N)) % N) || !(k % A)) {
            if (!(rc = turn_with(c, s, k, N, p, &pl, &ph))) rc = cv_turn(&w[k], c, s, sign);
        } else {
            rc = cv_mul(&w[k], &w[k % A], &t2[k / A], p, sc);
        }
    }
    cv_release(t2, B);
    for (int k = 0; k < 4; k++) ivl_free(&sc[k]);
    dyad_free(&pl);
    dyad_free(&ph);
    for (int k = 0; k < 2; k++) {
        dyad_free(&c[k]);
        dyad_free(&s[k]);
    }
    return rc;
}

/* The tables one call of fft_reference_rows has computed (each call's own, so no thread shares them): e(sign k / N) for
   k < N at precision p, computed once per (N, sign, p) instead of once per row. An enclosure needs at most four at once
   (the packed forms' n and n/2, and a Bluestein length's chirp and transform), so the cache is cleared before an
   enclosure that might not fit. */
#define FFT_TABLES 8

typedef struct {
    size_t N[FFT_TABLES];
    int sign[FFT_TABLES];
    int64_t p[FFT_TABLES];
    cv *w[FFT_TABLES];
    int count;
} tables;

static void tables_clear(tables *T) {
    for (int i = 0; i < T->count; i++) cv_release(T->w[i], T->N[i]);
    T->count = 0;
}

static int table_of(const cv **w, tables *T, size_t N, int sign, int64_t p) {
    for (int i = 0; i < T->count; i++)
        if (T->N[i] == N && T->sign[i] == sign && T->p[i] == p) {
            *w = T->w[i];
            return 0;
        }
    if (T->count == FFT_TABLES) return EXACTREF_INTERNAL; /* the callers clear it first */
    cv *t = cv_alloc(N);
    int rc = t ? twiddles(t, N, sign, p) : EXACTREF_NOMEM;
    if (rc) {
        cv_release(t, N);
        return rc;
    }
    T->N[T->count] = N;
    T->sign[T->count] = sign;
    T->p[T->count] = p;
    T->w[T->count++] = t;
    *w = t;
    return 0;
}

/* ---------------------------------------------------------------- the interval transform */

#define FFT_MAX_FACTORS 64

static size_t factorize(size_t *f, size_t n) {
    size_t k = 0;
    while (n % 4 == 0) {
        f[k++] = 4;
        n /= 4;
    }
    if (n % 2 == 0) {
        f[k++] = 2;
        n /= 2;
    }
    for (size_t q = 3; q * q <= n; q += 2)
        while (n % q == 0) {
            f[k++] = q;
            n /= q;
        }
    if (n > 1) f[k++] = n;
    return k;
}

typedef struct {
    size_t n, nf, f[FFT_MAX_FACTORS];
    int sign;
    int64_t p;
    const cv *w; /* e(sign k / n), k < n */
    cv *t, acc, prod;
    ivl s[4];
} plan;

/* out[k] = sum over j < len of in[j stride] e(sign j k / len), k < len, by decimation in time (proofs/fft.md, The
   enclosure); P->w[j wstep] = e(sign j / len) */
static int fft_rec(plan *P, cv *out, const cv *in, size_t len, size_t stride, size_t level, size_t wstep) {
    if (len == 1) return cv_copy(out, in);
    size_t f = P->f[level], m = len / f;
    int rc = 0;
    for (size_t q = 0; !rc && q < f; q++) rc = fft_rec(P, out + q * m, in + q * stride, m, stride * f, level + 1, wstep * f);
    for (size_t k = 0; !rc && k < m; k++) {
        for (size_t q = 0; !rc && q < f; q++) {
            const cv *v = &out[q * m + k];
            rc = q && k ? cv_mul(&P->t[q], v, &P->w[(q * k * wstep) % P->n], P->p, P->s) : cv_copy(&P->t[q], v);
        }
        if (rc) break;
        if (f == 2) {
            if (!(rc = cv_add(&out[k], &P->t[0], &P->t[1], P->p))) rc = cv_sub(&out[k + m], &P->t[0], &P->t[1], P->p);
        } else if (f == 4) { /* e(sign / 4) = i**sign: exact rotations */
            for (size_t l = 0; !rc && l < 4; l++) {
                if ((rc = cv_copy(&P->acc, &P->t[0]))) break;
                for (size_t q = 1; !rc && q < 4; q++)
                    if (!(rc = cv_rot(&P->prod, &P->t[q], (int)((P->sign > 0 ? q * l : 4 - (q * l) % 4) & 3)))) rc = cv_add(&P->acc, &P->acc, &P->prod, P->p);
                if (!rc) rc = cv_copy(&out[k + l * m], &P->acc);
            }
        } else {
            for (size_t l = 0; !rc && l < f; l++) {
                if ((rc = cv_copy(&P->acc, &P->t[0]))) break;
                for (size_t q = 1; !rc && q < f; q++) {
                    if (!l) rc = cv_add(&P->acc, &P->acc, &P->t[q], P->p);
                    else if (!(rc = cv_mul(&P->prod, &P->t[q], &P->w[((q * l) % f) * (P->n / f)], P->p, P->s))) /* e(sign q l / f) */
                        rc = cv_add(&P->acc, &P->acc, &P->prod, P->p);
                }
                if (!rc) rc = cv_copy(&out[k + l * m], &P->acc);
            }
        }
    }
    return rc;
}

/* out = the transform of in (length n, sign) at precision p by mixed radix, with the table w = e(sign k / n) */
static int fft_mixed(cv *out, const cv *in, size_t n, int sign, int64_t p, const cv *w) {
    plan P;
    P.n = n;
    P.nf = factorize(P.f, n);
    P.sign = sign;
    P.p = p;
    P.w = w;
    size_t fmax = 1;
    for (size_t i = 0; i < P.nf; i++)
        if (P.f[i] > fmax) fmax = P.f[i];
    P.t = cv_alloc(fmax);
    cv_init(&P.acc);
    cv_init(&P.prod);
    for (int k = 0; k < 4; k++) ivl_init(&P.s[k]);
    int rc = P.t ? fft_rec(&P, out, in, n, 1, 0, 1) : EXACTREF_NOMEM;
    cv_release(P.t, fmax);
    cv_free(&P.acc);
    cv_free(&P.prod);
    for (int k = 0; k < 4; k++) ivl_free(&P.s[k]);
    return rc;
}

/* Whether Bluestein's identity costs less than the direct transforms of the prime factors above 5 (a cost model: n f
   products per pass of radix f against three transforms of the convolution's length) */
static int use_bluestein(size_t n, size_t *L2) {
    size_t f[FFT_MAX_FACTORS], nf = factorize(f, n), direct = 0, L = 1, lg = 0;
    for (size_t i = 0; i < nf; i++)
        if (f[i] > 5) direct += f[i];
    while (L < 2 * n - 1) {
        L *= 2;
        lg++;
    }
    *L2 = L;
    return direct && direct > 6 * L * (lg ? lg : 1) / n;
}

/* out = the transform of in (length n, sign) by Bluestein's identity (proofs/fft.md, The enclosure): psi_m =
   e(sign m**2 / (2n)), y_k = psi_k sum_j (x_j psi_j) conj(psi_(k-j)), a cyclic convolution of length L2 */
static int fft_bluestein(cv *out, const cv *in, size_t n, int sign, int64_t p, size_t L2, tables *T) {
    cv *a = cv_alloc(L2), *b = cv_alloc(L2), *c = cv_alloc(L2);
    const cv *chirp = NULL, *wf = NULL;
    ivl s[4];
    for (int k = 0; k < 4; k++) ivl_init(&s[k]);
    int rc = a && b && c ? 0 : EXACTREF_NOMEM;
    if (!rc) rc = table_of(&chirp, T, 2 * n, sign, p);
    if (!rc) rc = table_of(&wf, T, L2, -1, p);
    for (size_t j = 0; !rc && j < L2; j++) {
        if (!(rc = cv_zero(&a[j]))) rc = cv_zero(&b[j]);
    }
    for (size_t j = 0; !rc && j < n; j++) {
        const cv *psi = &chirp[(size_t)(((uint64_t)j * j) % (2 * n))];
        if ((rc = cv_mul(&a[j], &in[j], psi, p, s))) break;
        /* conj(psi_j) at j and at L2 - j */
        if (!(rc = ivl_copy(&b[j].re, &psi->re))) rc = ivl_neg(&b[j].im, &psi->im);
        if (!rc && j) rc = cv_copy(&b[L2 - j], &b[j]);
    }
    if (!rc) rc = fft_mixed(c, a, L2, -1, p, wf);
    if (!rc) rc = fft_mixed(a, b, L2, -1, p, wf);
    /* the product's inverse transform as conj(transform(conj(.))) */
    for (size_t k = 0; !rc && k < L2; k++)
        if (!(rc = cv_mul(&c[k], &c[k], &a[k], p, s))) rc = ivl_neg(&c[k].im, &c[k].im);
    if (!rc) rc = fft_mixed(b, c, L2, -1, p, wf);
    /* conjugated back, divided by L2 (a power of two: exact), times psi_k */
    int64_t lg = 0;
    while (((size_t)1 << lg) < L2) lg++;
    for (size_t k = 0; !rc && k < n; k++) {
        cv *v = &b[k];
        if (!(rc = ivl_neg(&v->im, &v->im)) && !(rc = dyad_shift(&v->re.lo, -lg)) && !(rc = dyad_shift(&v->re.hi, -lg)) &&
            !(rc = dyad_shift(&v->im.lo, -lg)))
            rc = dyad_shift(&v->im.hi, -lg);
        if (!rc) rc = cv_mul(&out[k], v, &chirp[(size_t)(((uint64_t)k * k) % (2 * n))], p, s);
    }
    for (int k = 0; k < 4; k++) ivl_free(&s[k]);
    cv_release(a, L2);
    cv_release(b, L2);
    cv_release(c, L2);
    return rc;
}

/* out = sum_j in[j] e(sign j k / n) for k < n, enclosed at precision p, its tables from T */
static int interval_transform(cv *out, const cv *in, size_t n, int sign, int64_t p, tables *T) {
    size_t L2;
    if (n > 1 && use_bluestein(n, &L2)) return fft_bluestein(out, in, n, sign, p, L2, T);
    const cv *w = NULL;
    int rc = table_of(&w, T, n, sign, p);
    return rc ? rc : fft_mixed(out, in, n, sign, p, w);
}

/* conj(x) exactly (r may be x) */
static int cv_conj(cv *r, const cv *x) {
    int rc = r == x ? 0 : cv_copy(r, x);
    return rc ? rc : ivl_neg(&r->im, &r->im);
}

/* x times 2**e exactly */
static int cv_scale2(cv *x, int64_t e) {
    int rc = dyad_shift(&x->re.lo, e);
    if (!rc) rc = dyad_shift(&x->re.hi, e);
    if (!rc) rc = dyad_shift(&x->im.lo, e);
    return rc ? rc : dyad_shift(&x->im.hi, e);
}

/* The transform of a real input (every in[j].im exactly 0) at even n = 2N by the packed form (foundations.md, Lemma N,
   Packed real forms; proofs/fft.md, The enclosure): z_j = in[2j] + i in[2j + 1] transformed at length N, then for
   0 < k < N X_k = (A_k - i w**k B_k) / 2 with A_k = Z_k + conj(Z_(N-k)), B_k = Z_k - conj(Z_(N-k)), and w = e(sign / n),
   X_0 = Re Z_0 + Im Z_0 and X_N = Re Z_0 - Im Z_0 (their imaginary parts exactly 0), and X_(n-k) = conj(X_k). An exact
   algorithm on ivl, so its enclosure contains the transform. */
static int interval_transform_real_input(cv *out, const cv *in, size_t n, int sign, int64_t p, tables *T) {
    size_t N = n / 2;
    cv *z = cv_alloc(N), *Z = cv_alloc(N), A, B;
    const cv *w = NULL;
    cv_init(&A);
    cv_init(&B);
    ivl sc[4];
    for (int k = 0; k < 4; k++) ivl_init(&sc[k]);
    int rc = z && Z ? 0 : EXACTREF_NOMEM;
    for (size_t j = 0; !rc && j < N; j++)
        if (!(rc = ivl_copy(&z[j].re, &in[2 * j].re))) rc = ivl_copy(&z[j].im, &in[2 * j + 1].re);
    if (!rc) rc = interval_transform(Z, z, N, sign, p, T);
    if (!rc) rc = table_of(&w, T, n, sign, p);
    if (!rc && !(rc = ivl_add(&out[0].re, &Z[0].re, &Z[0].im, p)) && !(rc = ivl_sub(&out[N].re, &Z[0].re, &Z[0].im, p)) &&
        !(rc = dyad_set_si(&out[0].im.lo, 0, 0)) && !(rc = dyad_set_si(&out[0].im.hi, 0, 0)) && !(rc = dyad_set_si(&out[N].im.lo, 0, 0)))
        rc = dyad_set_si(&out[N].im.hi, 0, 0);
    for (size_t k = 1; !rc && k < N; k++) {
        /* B = conj(Z_(N-k)), then A = Z_k + B and B = Z_k - B; out = (A - i w**k B) / 2 */
        if ((rc = cv_conj(&B, &Z[N - k])) || (rc = cv_add(&A, &Z[k], &B, p)) || (rc = cv_sub(&B, &Z[k], &B, p)) || (rc = cv_mul(&B, &w[k], &B, p, sc)) ||
            (rc = cv_rot(&B, &B, 3)) || (rc = cv_add(&out[k], &A, &B, p)))
            break;
        if (!(rc = cv_scale2(&out[k], -1))) rc = cv_conj(&out[n - k], &out[k]);
    }
    cv_free(&A);
    cv_free(&B);
    for (int k = 0; k < 4; k++) ivl_free(&sc[k]);
    cv_release(z, N);
    cv_release(Z, N);
    return rc;
}

/* The real outputs y_m = Re(sum_k W_k e(sign m k / n)) at even n = 2N by the packed real-output form (foundations.md,
   Lemma N, Packed real forms): with X_k = W_k / c_k for k <= N (X_0 and X_N by their real parts), Z_k = (X_k +
   conj(X_(N-k))) + i e(sign k / n) (X_k - conj(X_(N-k))) for k < N, transformed at length N, and y_(2j) + i y_(2j+1)
   = z_j; out[m].re = y_m, and out[m].im is set to 0 (FFT_KIND_REAL outputs only real parts). An exact algorithm on
   ivl. */
static int interval_transform_real_output(cv *out, const cv *W, size_t n, int sign, int64_t p, tables *T) {
    size_t N = n / 2;
    cv *X = cv_alloc(N + 1), *Z = cv_alloc(N), *z = cv_alloc(N), A, B;
    const cv *w = NULL;
    cv_init(&A);
    cv_init(&B);
    ivl sc[4];
    for (int k = 0; k < 4; k++) ivl_init(&sc[k]);
    int rc = X && Z && z ? 0 : EXACTREF_NOMEM;
    for (size_t k = 0; !rc && k <= N; k++)
        if (!(rc = cv_copy(&X[k], &W[k]))) {
            if (k == 0 || k == N) {
                if (!(rc = dyad_set_si(&X[k].im.lo, 0, 0))) rc = dyad_set_si(&X[k].im.hi, 0, 0);
            } else {
                rc = cv_scale2(&X[k], -1);
            }
        }
    if (!rc) rc = table_of(&w, T, n, sign, p);
    for (size_t k = 0; !rc && k < N; k++) {
        /* B = conj(X_(N-k)), A = X_k + B, B = X_k - B; Z_k = A + i w**k B */
        if ((rc = cv_conj(&B, &X[N - k])) || (rc = cv_add(&A, &X[k], &B, p)) || (rc = cv_sub(&B, &X[k], &B, p)) || (rc = cv_mul(&B, &w[k], &B, p, sc)) ||
            (rc = cv_rot(&B, &B, 1)))
            break;
        rc = cv_add(&Z[k], &A, &B, p);
    }
    if (!rc) rc = interval_transform(z, Z, N, sign, p, T);
    for (size_t j = 0; !rc && j < N; j++)
        if (!(rc = ivl_copy(&out[2 * j].re, &z[j].re)) && !(rc = ivl_copy(&out[2 * j + 1].re, &z[j].im)) && !(rc = dyad_set_si(&out[2 * j].im.lo, 0, 0)) &&
            !(rc = dyad_set_si(&out[2 * j].im.hi, 0, 0)) && !(rc = dyad_set_si(&out[2 * j + 1].im.lo, 0, 0)))
            rc = dyad_set_si(&out[2 * j + 1].im.hi, 0, 0);
    cv_free(&A);
    cv_free(&B);
    for (int k = 0; k < 4; k++) ivl_free(&sc[k]);
    cv_release(X, N + 1);
    cv_release(Z, N);
    cv_release(z, N);
    return rc;
}

/* One line's real outputs y_m = Re(sum_k W_k e(sign m k / n)) in out[m].re (out[m].im 0): by the packed real-output
   form at even n, else as the real parts of the line's transform */
static int line_real_output(cv *out, const cv *W, size_t n, int sign, int64_t p, tables *T) {
    if (n >= 2 && n % 2 == 0) return interval_transform_real_output(out, W, n, sign, p, T);
    int rc = interval_transform(out, W, n, sign, p, T);
    for (size_t m = 0; !rc && m < n; m++)
        if (!(rc = dyad_set_si(&out[m].im.lo, 0, 0))) rc = dyad_set_si(&out[m].im.hi, 0, 0);
    return rc;
}

/* The order a block's axes are enclosed in: for a real input the last axis first (packed at even length), else in turn;
   whether the real input's axis comes first */
static int enclose_order(int *order, const block_shape *S, int kind, int real) {
    int d = S->d, c = 0, real_first = real && kind != FFT_KIND_REAL && d > 0;
    if (real_first) order[c++] = d - 1;
    for (int a = 0; a < d; a++)
        if (!(real_first && a == d - 1)) order[c++] = a;
    return real_first;
}

/* Lines l0 .. l1 of the axis at position i of the order, in place in Y at precision p, each by the one-axis transform:
   the first axis of a real input by the packed real-input form at even length; for irfft and hfft (FFT_KIND_REAL) the
   last (the Hermitian) axis, which the order runs last, by line_real_output. li and lo hold a line; the tables from T. */
static int enclose_lines(cv *Y, const block_shape *S, int kind, int real_first, const int *order, int i, size_t l0, size_t l1, int sign, int64_t p,
                         tables *T, cv *li, cv *lo) {
    int a = order[i], rc = 0;
    size_t n = S->n[a], st = S->stride[a];
    int packed_in = real_first && i == 0 && n >= 2 && n % 2 == 0, real_out = kind == FFT_KIND_REAL && a == S->d - 1;
    if (n == 1 && !real_out) return 0;
    for (size_t l = l0; !rc && l < l1; l++) {
        size_t base = l / st * st * n + l % st;
        for (size_t t = 0; !rc && t < n; t++) rc = cv_copy(&li[t], &Y[base + t * st]);
        if (!rc)
            rc = real_out ? line_real_output(lo, li, n, sign, p, T)
                 : packed_in ? interval_transform_real_input(lo, li, n, sign, p, T)
                             : interval_transform(lo, li, n, sign, p, T);
        for (size_t t = 0; !rc && t < n; t++) rc = cv_copy(&Y[base + t * st], &lo[t]);
    }
    return rc;
}

/* the longest axis */
static size_t block_longest(const block_shape *S) {
    size_t nmax = 1;
    for (int a = 0; a < S->d; a++)
        if (S->n[a] > nmax) nmax = S->n[a];
    return nmax;
}

/* A block's enclosure at precision p in Y, axis by axis (proofs/fft.md, Several axes), on one thread; the tables from
   T, cleared where four more might not fit */
static int block_enclose(cv *Y, const cv *X, const block_shape *S, int kind, int real, int sign, int64_t p, tables *T) {
    size_t V = S->V, nmax = block_longest(S);
    int order[FFT_MAX_DIMS], real_first = enclose_order(order, S, kind, real), rc = 0;
    cv *li = cv_alloc(nmax), *lo = cv_alloc(nmax);
    if (!li || !lo) rc = EXACTREF_NOMEM;
    for (size_t j = 0; !rc && j < V; j++) rc = cv_copy(&Y[j], &X[j]);
    for (int i = 0; !rc && i < S->d; i++) {
        if (T->count > FFT_TABLES - 4) tables_clear(T);
        rc = enclose_lines(Y, S, kind, real_first, order, i, 0, V / S->n[order[i]], sign, p, T, li, lo);
    }
    cv_release(li, nmax);
    cv_release(lo, nmax);
    return rc;
}

/* ---------------------------------------------------------------- the exact pass (proofs/fft.md, The exact pass) */

#define FFT_PRIME_BITS 61 /* every prime lies in [2**61, 2**62) */

static uint64_t add_mod(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return s >= p ? s - p : s;
}

static uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t p) { return a >= b ? a - b : a + p - b; }

static uint64_t inv_mod(uint64_t a, uint64_t p) { return mod_pow(a, p - 2, p); }

static uint64_t gcd64(uint64_t a, uint64_t b) {
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* the distinct primes of n into q (at most 15 for 64-bit n) with their exponents in e, their count returned */
static int prime_factors(uint64_t *q, int *e, uint64_t n) {
    int k = 0;
    for (uint64_t d = 2; d <= n / d; d += d == 2 ? 1 : 2)
        if (n % d == 0) {
            q[k] = d;
            e[k] = 0;
            while (n % d == 0) {
                n /= d;
                e[k]++;
            }
            k++;
        }
    if (n > 1) {
        q[k] = n;
        e[k++] = 1;
    }
    return k;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

/* n's divisors, ascending, into *out (allocated), their count in *count */
static int divisors(uint64_t **out, size_t *count, uint64_t n) {
    uint64_t q[16];
    int e[16], nq = prime_factors(q, e, n);
    size_t total = 1;
    for (int i = 0; i < nq; i++) total *= (size_t)e[i] + 1;
    uint64_t *d = malloc(total * sizeof *d);
    if (!d) return EXACTREF_NOMEM;
    size_t k = 1;
    d[0] = 1;
    for (int i = 0; i < nq; i++) {
        size_t base = k;
        uint64_t pw = 1;
        for (int j = 0; j < e[i]; j++) {
            pw *= q[i];
            for (size_t a = 0; a < base; a++) d[k++] = d[a] * pw;
        }
    }
    qsort(d, total, sizeof *d, cmp_u64);
    *out = d;
    *count = total;
    return 0;
}

static size_t divisor_index(const uint64_t *d, size_t D, uint64_t v) {
    size_t lo = 0, hi = D;
    while (lo + 1 < hi) {
        size_t mid = (lo + hi) / 2;
        if (d[mid] <= v) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* The NTT's moduli: count primes p = 1 mod Lp in [2**61, 2**62), the largest first, and a root G of order Lp in each */
static int ntt_primes(uint64_t *P, uint64_t *G, size_t count, uint64_t Lp) {
    uint64_t q[16];
    int e[16], nq = prime_factors(q, e, Lp);
    uint64_t t = (((uint64_t)1 << 62) - 2) / Lp;
    size_t found = 0;
    for (; found < count && t > 0; t--) {
        uint64_t p = 1 + t * Lp, g = 0;
        if (p < ((uint64_t)1 << FFT_PRIME_BITS)) break;
        if (!word_prime(p)) continue;
        for (uint64_t a = 2; !g && a < 1000; a++) {
            uint64_t c = mod_pow(a, (p - 1) / Lp, p);
            int ok = 1;
            for (int i = 0; ok && i < nq; i++)
                if (mod_pow(c, Lp / q[i], p) == 1) ok = 0;
            if (ok) g = c;
        }
        if (!g) continue;
        P[found] = p;
        G[found++] = g;
    }
    return found == count ? 0 : EXACTREF_FFT_PRIMES;
}

/* x = the radix-2 NTT of length N (a power of two) with the root r of order N, in place */
static void ntt_pow2(uint64_t *x, size_t N, uint64_t r, uint64_t p) {
    for (size_t i = 1, j = 0; i < N; i++) {
        size_t bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            uint64_t t = x[i];
            x[i] = x[j];
            x[j] = t;
        }
    }
    for (size_t len = 2; len <= N; len <<= 1) {
        uint64_t wl = mod_pow(r, N / len, p);
        for (size_t i = 0; i < N; i += len) {
            uint64_t w = 1;
            for (size_t j = 0; j < len / 2; j++) {
                uint64_t u = x[i + j], v = mod_mul(x[i + j + len / 2], w, p);
                x[i + j] = add_mod(u, v, p);
                x[i + j + len / 2] = sub_mod(u, v, p);
                w = mod_mul(w, wl, p);
            }
        }
    }
}

typedef struct {
    size_t n, L2;
    int method;       /* 0: radix 2 (n a power of two), 1: Bluestein, 2: direct */
    uint64_t Lp, L;   /* the roots' order the primes need, and lcm(n, 4) */
} ntt_shape;

static void ntt_shape_of(ntt_shape *s, size_t n) {
    s->n = n;
    s->L = n % 4 == 0 ? n : n % 2 == 0 ? 2 * (uint64_t)n : 4 * (uint64_t)n;
    s->L2 = 0;
    s->method = 0;
    s->Lp = s->L;
    if (!(n & (n - 1))) return;
    size_t L2 = 1;
    while (L2 < 2 * n - 1) L2 *= 2;
    /* lcm(L, 2n, L2), where it stays below 2**60 */
    uint64_t two_n = 2 * (uint64_t)n, Lp = s->L / gcd64(s->L, two_n) * two_n;
    uint64_t g = gcd64(Lp, L2);
    if (Lp / g < ((uint64_t)1 << 60) / L2) {
        s->method = 1;
        s->L2 = L2;
        s->Lp = Lp / g * L2;
    } else {
        s->method = 2;
    }
}

/* F[k] = sum_j a[j] w**(j k) mod p for k < n, w = G**(Lp / n), inverted for sign < 0; b and c are scratch of L2 words */
static void ntt_dft(uint64_t *F, const uint64_t *a, const ntt_shape *s, int sign, uint64_t p, uint64_t G, uint64_t *b, uint64_t *c) {
    size_t n = s->n;
    uint64_t w = mod_pow(G, s->Lp / n, p);
    if (sign < 0) w = inv_mod(w, p);
    if (s->method == 0) {
        memcpy(F, a, n * sizeof *F);
        if (n > 1) ntt_pow2(F, n, w, p);
        return;
    }
    if (s->method == 2) {
        for (size_t k = 0; k < n; k++) {
            uint64_t acc = 0, wk = mod_pow(w, k, p), t = 1;
            for (size_t j = 0; j < n; j++) {
                acc = add_mod(acc, mod_mul(a[j], t, p), p);
                t = mod_mul(t, wk, p);
            }
            F[k] = acc;
        }
        return;
    }
    /* Bluestein: psi of order 2n with psi**2 = w; F_k = psi**(k k) sum_j (a_j psi**(j j)) psi**(-(k - j)**2) */
    size_t L2 = s->L2;
    uint64_t psi = mod_pow(G, s->Lp / (2 * (uint64_t)n), p), r = mod_pow(G, s->Lp / L2, p), two_n = 2 * (uint64_t)n;
    if (sign < 0) psi = inv_mod(psi, p);
    uint64_t ipsi = inv_mod(psi, p);
    memset(b, 0, L2 * sizeof *b);
    memset(c, 0, L2 * sizeof *c);
    for (size_t j = 0; j < n; j++) {
        uint64_t e = mod_mul(j, j, two_n);
        b[j] = mod_mul(a[j], mod_pow(psi, e, p), p);
        c[j] = mod_pow(ipsi, e, p);
        if (j) c[L2 - j] = c[j];
    }
    ntt_pow2(b, L2, r, p);
    ntt_pow2(c, L2, r, p);
    for (size_t k = 0; k < L2; k++) b[k] = mod_mul(b[k], c[k], p);
    ntt_pow2(b, L2, inv_mod(r, p), p);
    uint64_t scale = inv_mod((uint64_t)L2 % p, p);
    for (size_t k = 0; k < n; k++) F[k] = mod_mul(mod_mul(b[k], scale, p), mod_pow(psi, mod_mul(k, k, two_n), p), p);
}

#define VERDICT_IRRATIONAL 0
#define VERDICT_ZERO 1
#define VERDICT_RATIONAL 2

typedef struct {
    const block_shape *S;
    int sigma, real, hermitian, squares; /* hermitian: x[-j] = conj(x[j]), so the transform is real */
    const cv *x;               /* the block's inputs, exact points */
    int64_t e0;                /* every input part is an integer times 2**e0 */
    int64_t need_bits;         /* the primes' product must exceed 2**need_bits */
    const unsigned char *want; /* per part 2k + (0 real, 1 imaginary) */
    unsigned char *verdict;    /* per part */
    bigint *value;             /* per part: alpha_k or beta_k where rational */
    unsigned char *sq_verdict; /* with squares: per irrational part, its square's verdict */
    bigint *sq_value;
} exact_pass;

/* the input part v (an exact dyad) times 2**-e0, mod p */
static uint64_t part_residue(const dyad *v, int64_t e0, uint64_t p) {
    if (!v->m.n) return 0;
    return mod_mul(big_mod(&v->m, p), mod_pow(2, (uint64_t)(v->e - e0), p), p);
}

/* x = the integer in (-Q/2, Q/2] congruent to v[i] mod P[i] for each i (M[i] = Q / P[i], inv[i] its inverse mod P[i]) */
static int crt_lift(bigint *x, const uint64_t *v, const uint64_t *P, const bigint *M, const uint64_t *inv, size_t t, const bigint *Q) {
    bigint term, w, half, rem;
    big_init(&term);
    big_init(&w);
    big_init(&half);
    big_init(&rem);
    int exact, rc = big_set_si(x, 0);
    for (size_t i = 0; !rc && i < t; i++)
        if (!(rc = big_set_word(&w, mod_mul(v[i], inv[i], P[i]), 0)) && !(rc = big_mul(&term, &M[i], &w))) rc = big_add(x, x, &term);
    if (!rc) rc = big_divmod(&term, &exact, x, Q); /* x >= 0: term = floor(x / Q) */
    if (!rc && !(rc = big_mul(&w, &term, Q))) {
        w.neg = w.n != 0;
        rc = big_add(&rem, x, &w);
    }
    if (!rc) rc = big_shr(&half, Q, 1, 0);
    if (!rc && big_cmp_mag(&rem, &half) > 0) {
        bigint q = big_magnitude(Q);
        q.neg = 1;
        rc = big_add(&rem, &rem, &q);
    }
    if (!rc) rc = big_copy(x, &rem);
    big_free(&term);
    big_free(&w);
    big_free(&half);
    big_free(&rem);
    return rc;
}

/* lcm(a, b), or 0 where it would pass 2**60 */
static uint64_t lcm60(uint64_t a, uint64_t b) {
    uint64_t g = gcd64(a, b), q = a / g;
    return q > (((uint64_t)1 << 60) / b) ? 0 : q * b;
}

/* x with a x = 1 mod m, for gcd(a, m) = 1 and m < 2**62 (the extended Euclidean algorithm, whose coefficients stay
   below m in magnitude) */
static uint64_t inv_mod_any(uint64_t a, uint64_t m) {
    int64_t t = 0, nt = 1;
    uint64_t r = m, nr = a % m;
    while (nr) {
        uint64_t q = r / nr, rr = r - q * nr;
        int64_t tt = t - (int64_t)q * nt;
        t = nt;
        nt = tt;
        r = nr;
        nr = rr;
    }
    return t < 0 ? (uint64_t)(t + (int64_t)m) : (uint64_t)t;
}

/* Generators of H, the units h = 1 mod 4 mod L (proofs/fft.md, Several axes, The orbits): for each odd prime power
   q**e of L a primitive root mod q**e that is 1 mod L / q**e, and for 8 dividing L one that is 5 mod 2**e and 1 mod
   L / 2**e; their count */
static int h_generators(uint64_t *gens, uint64_t L) {
    uint64_t q[16];
    int e[16], nq = prime_factors(q, e, L), count = 0;
    for (int i = 0; i < nq; i++) {
        uint64_t pe = 1, g;
        for (int k = 0; k < e[i]; k++) pe *= q[i];
        if (q[i] == 2) {
            if (e[i] < 3) continue;
            g = 5;
        } else {
            /* a primitive root mod q (g**((q - 1) / r) != 1 for every prime r dividing q - 1), mod q**e as g or g + q */
            uint64_t r[16];
            int er[16], nr = prime_factors(r, er, q[i] - 1);
            for (g = 2;; g++) {
                int ok = 1;
                for (int k = 0; ok && k < nr; k++)
                    if (mod_pow(g, (q[i] - 1) / r[k], q[i]) == 1) ok = 0;
                if (ok) break;
            }
            if (e[i] >= 2 && mod_pow(g, q[i] - 1, q[i] * q[i]) == 1) g += q[i];
        }
        /* h = 1 + (L / pe) t = g mod pe */
        uint64_t rest = L / pe, t = mod_mul((g - 1) % pe, inv_mod_any(rest % pe, pe), pe);
        gens[count++] = 1 + rest * t;
    }
    return count;
}

/* Each multi-index's orbit class under H (cls[k], UINT32_MAX where its orbit holds no wanted part), found by a search
   over H's generators from each wanted part's index, every index reached once; nc their count */
static int find_orbits(uint32_t *cls, size_t *nc, const block_shape *S, uint64_t L, const unsigned char *want) {
    uint64_t gens[18], hm[18][FFT_MAX_DIMS];
    int ng = h_generators(gens, L);
    size_t V = S->V, dig[FFT_MAX_DIMS];
    for (int g = 0; g < ng; g++)
        for (int a = 0; a < S->d; a++) hm[g][a] = gens[g] % S->n[a];
    size_t *queue = malloc((V + 1) * sizeof *queue);
    if (!queue) return EXACTREF_NOMEM;
    for (size_t k = 0; k < V; k++) cls[k] = UINT32_MAX;
    *nc = 0;
    for (size_t k0 = 0; k0 < V; k0++) {
        if (cls[k0] != UINT32_MAX || !(want[2 * k0] || want[2 * k0 + 1])) continue;
        uint32_t id = (uint32_t)(*nc)++;
        size_t head = 0, tail = 0;
        queue[tail++] = k0;
        cls[k0] = id;
        while (head < tail) {
            block_digits(dig, queue[head++], S);
            for (int g = 0; g < ng; g++) {
                size_t f = 0;
                for (int a = 0; a < S->d; a++) f = f * S->n[a] + (size_t)mod_mul(hm[g][a], dig[a], S->n[a]);
                if (cls[f] == UINT32_MAX) {
                    cls[f] = id;
                    queue[tail++] = f;
                }
            }
        }
    }
    free(queue);
    return 0;
}

/* x's N-D transform mod p in place, axis by axis, each line by ntt_dft with its axis's shape and root Ga[a] */
static void ntt_nd(uint64_t *x, const block_shape *S, const ntt_shape *sh, const uint64_t *Ga, int sign, uint64_t p, uint64_t *li, uint64_t *lo,
                   uint64_t *s1, uint64_t *s2) {
    for (int a = 0; a < S->d; a++) {
        size_t n = S->n[a], st = S->stride[a], lines = S->V / n;
        if (n == 1) continue;
        for (size_t l = 0; l < lines; l++) {
            size_t base = l / st * st * n + l % st;
            for (size_t t = 0; t < n; t++) li[t] = x[base + t * st];
            ntt_dft(lo, li, &sh[a], sign, p, Ga[a], s1, s2);
            for (size_t t = 0; t < n; t++) x[base + t * st] = lo[t];
        }
    }
}

static int run_exact_pass(exact_pass *E) {
    const block_shape *S = E->S;
    size_t V = S->V, t = (size_t)((E->need_bits + FFT_PRIME_BITS) / FFT_PRIME_BITS), nc = 0, scratch = 1, nmax = 1;
    int channels = E->squares ? 4 : 2, rc = 0;
    ntt_shape sh[FFT_MAX_DIMS];
    uint64_t L = 4, Lp, Ga[FFT_MAX_DIMS];
    /* L = lcm(n_a, 4), and the primes' order Lp: also each Bluestein axis's, or that axis transforms directly where Lp
       would pass 2**60 */
    for (int a = 0; !rc && a < S->d; a++)
        if (!(L = lcm60(L, S->n[a]))) rc = EXACTREF_FFT_PRIMES;
    Lp = L;
    for (int a = 0; !rc && a < S->d; a++) {
        ntt_shape_of(&sh[a], S->n[a]);
        uint64_t next = lcm60(Lp, sh[a].Lp);
        if (!next) {
            sh[a].method = 2;
            sh[a].L2 = 0;
            sh[a].Lp = sh[a].L;
            next = Lp;
        }
        Lp = next;
        if (sh[a].method == 1 && sh[a].L2 > scratch) scratch = sh[a].L2;
        if (S->n[a] > nmax) nmax = S->n[a];
    }
    uint32_t *cls = malloc((V + 1) * sizeof *cls);
    size_t *neg = E->real ? malloc((V + 1) * sizeof *neg) : NULL;
    uint64_t *P = malloc((t + 1) * sizeof *P), *G = malloc((t + 1) * sizeof *G), *inv = malloc((t + 1) * sizeof *inv), *xa = malloc((V + 1) * sizeof *xa),
             *xb = malloc((V + 1) * sizeof *xb), *li = malloc((nmax + 1) * sizeof *li), *lo = malloc((nmax + 1) * sizeof *lo),
             *s1 = malloc((scratch + 1) * sizeof *s1), *s2 = malloc((scratch + 1) * sizeof *s2);
    if (!rc && !(cls && (neg || !E->real) && P && G && inv && xa && xb && li && lo && s1 && s2)) rc = EXACTREF_NOMEM;
    if (!rc) rc = find_orbits(cls, &nc, S, L, E->want);
    size_t slots = (size_t)channels * nc, dig[FFT_MAX_DIMS];
    uint64_t *val = malloc((slots * t + 1) * sizeof *val);
    unsigned char *zero = malloc(slots + 1), *constant = malloc(slots + 1), *lifted = calloc(slots + 1, 1);
    bigint *M = malloc((t + 1) * sizeof *M), *lift = malloc((slots + 1) * sizeof *lift), Q;
    big_init(&Q);
    if (M)
        for (size_t i = 0; i < t; i++) big_init(&M[i]);
    if (lift)
        for (size_t s = 0; s < slots; s++) big_init(&lift[s]);
    if (!rc && !(val && zero && constant && lifted && M && lift)) rc = EXACTREF_NOMEM;
    if (!rc) {
        memset(zero, 1, slots);
        memset(constant, 1, slots);
        rc = ntt_primes(P, G, t, Lp);
    }
    /* -k, negated on every axis, for a real input's second transform */
    for (size_t k = 0; !rc && neg && k < V; k++) {
        block_digits(dig, k, S);
        size_t f = 0;
        for (int a = 0; a < S->d; a++) f = f * S->n[a] + (dig[a] ? S->n[a] - dig[a] : 0);
        neg[k] = f;
    }
    for (size_t i = 0; !rc && i < t; i++) {
        uint64_t p = P[i], g = mod_pow(G[i], Lp / L, p), I = mod_pow(g, L / 4, p), iI = inv_mod(I, p);
        for (int a = 0; a < S->d; a++) Ga[a] = mod_pow(G[i], Lp / sh[a].Lp, p);
        /* rho(Y_k) = F_k from A + I B with the transform's sign, rho(conj(Y_k)) = G_k from A - I B with the other */
        for (size_t j = 0; j < V; j++) {
            uint64_t A = part_residue(&E->x[j].re.lo, E->e0, p), IB = mod_mul(I, part_residue(&E->x[j].im.lo, E->e0, p), p);
            xa[j] = add_mod(A, IB, p);
            xb[j] = sub_mod(A, IB, p);
        }
        ntt_nd(xa, S, sh, Ga, E->sigma, p, li, lo, s1, s2);
        if (E->real) {
            for (size_t k = 0; k < V; k++) xb[k] = xa[neg[k]];
        } else if (E->hermitian) { /* conj(Y_k) = Y_k */
            memcpy(xb, xa, V * sizeof *xb);
        } else {
            ntt_nd(xb, S, sh, Ga, -E->sigma, p, li, lo, s1, s2);
        }
        for (size_t s = 0; s < slots; s++) val[s * t + i] = UINT64_MAX;
        for (size_t k = 0; k < V; k++) {
            if (cls[k] == UINT32_MAX) continue;
            uint64_t alpha = add_mod(xa[k], xb[k], p), beta = mod_mul(sub_mod(xa[k], xb[k], p), iI, p), r[4];
            r[0] = alpha;
            r[1] = beta;
            r[2] = mod_mul(alpha, alpha, p);
            r[3] = mod_mul(beta, beta, p);
            for (int ch = 0; ch < channels; ch++) {
                size_t s = (size_t)ch * nc + cls[k];
                if (r[ch]) zero[s] = 0;
                if (val[s * t + i] == UINT64_MAX) val[s * t + i] = r[ch];
                else if (val[s * t + i] != r[ch]) constant[s] = 0;
            }
        }
    }
    /* Q = the primes' product; M_i = Q / p_i and its inverse mod p_i */
    if (!rc) rc = big_set_word(&Q, 1, 0);
    for (size_t i = 0; !rc && i < t; i++) {
        bigint pi;
        big_init(&pi);
        if (!(rc = big_set_word(&pi, P[i], 0))) rc = big_mul(&Q, &Q, &pi);
        big_free(&pi);
    }
    for (size_t i = 0; !rc && i < t; i++) {
        int exact;
        bigint pi;
        big_init(&pi);
        if (!(rc = big_set_word(&pi, P[i], 0))) rc = big_divmod(&M[i], &exact, &Q, &pi);
        if (!rc) inv[i] = inv_mod(big_mod(&M[i], P[i]), P[i]);
        big_free(&pi);
    }
    for (size_t k = 0; !rc && k < V; k++)
        for (int part = 0; !rc && part < 2; part++) {
            size_t at = 2 * k + (size_t)part;
            if (!E->want[at]) continue;
            size_t s = (size_t)part * nc + cls[k];
            E->verdict[at] = zero[s] ? VERDICT_ZERO : constant[s] ? VERDICT_RATIONAL : VERDICT_IRRATIONAL;
            if (E->verdict[at] == VERDICT_RATIONAL) {
                if (!lifted[s] && !(rc = crt_lift(&lift[s], &val[s * t], P, M, inv, t, &Q))) lifted[s] = 1;
                if (!rc) rc = big_copy(&E->value[at], &lift[s]);
            }
            if (!rc && E->squares && E->verdict[at] == VERDICT_IRRATIONAL) {
                size_t s2q = (size_t)(2 + part) * nc + cls[k];
                E->sq_verdict[at] = constant[s2q] ? VERDICT_RATIONAL : VERDICT_IRRATIONAL;
                if (constant[s2q]) {
                    if (!lifted[s2q] && !(rc = crt_lift(&lift[s2q], &val[s2q * t], P, M, inv, t, &Q))) lifted[s2q] = 1;
                    if (!rc) rc = big_copy(&E->sq_value[at], &lift[s2q]);
                }
            }
        }
    if (M)
        for (size_t i = 0; i < t; i++) big_free(&M[i]);
    if (lift)
        for (size_t s = 0; s < slots; s++) big_free(&lift[s]);
    free(M);
    free(lift);
    big_free(&Q);
    free(cls);
    free(neg);
    free(P);
    free(G);
    free(inv);
    free(xa);
    free(xb);
    free(li);
    free(lo);
    free(s1);
    free(s2);
    free(val);
    free(zero);
    free(constant);
    free(lifted);
    return rc;
}

/* ---------------------------------------------------------------- the reference of a row */

typedef struct {
    size_t n, size; /* n: the block's elements, V */
    int sigma, norm, rnd, ovf, kind;
    const floatfmt *out;
    int64_t start;
    tables *T;            /* this call's tables */
    const block_shape *S; /* the block */
    int options;          /* FFT_REAL_PARTS and FFT_WEIGHTED */
} fref;

/* r = a + b, or a - b with negate, exactly, as a point */
static int point_sum(ivl *r, const dyad *a, const dyad *b, int negate) {
    dyad t;
    dyad_init(&t);
    int rc = negate ? dyad_neg(&t, b) : dyad_copy(&t, b);
    if (!rc) rc = dyad_add_exact(&r->lo, a, &t);
    if (!rc) rc = dyad_copy(&r->hi, &r->lo);
    dyad_free(&t);
    return rc;
}

/* the least r with r * r >= v */
static uint64_t isqrt_ceil(uint64_t v) {
    uint64_t lo = 0, hi = (uint64_t)1 << 32;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo) / 2;
        if (mid * mid >= v) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

/* the scale's enclosure at p: 1, 1/n, or 1/sqrt(n) (1/r exactly for n = r**2, *root = r) */
static int scale_enclosure(ivl *s, size_t n, int norm, int64_t p, uint64_t *root) {
    dyad one, d, q;
    dyad_init(&one);
    dyad_init(&d);
    dyad_init(&q);
    *root = 0;
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc && norm == FFT_NORM_ONE) {
        if (!(rc = dyad_copy(&s->lo, &one))) rc = dyad_copy(&s->hi, &one);
    } else if (!rc) {
        uint64_t r = isqrt_ceil(n);
        if (norm == FFT_NORM_SQRT && r * r == n) *root = r;
        if (norm == FFT_NORM_N || *root) {
            rc = dyad_set_si(&d, (int64_t)(norm == FFT_NORM_N ? n : r), 0);
            if (!rc && !(rc = dyad_div(&s->lo, &one, &d, p, 0))) rc = dyad_div(&s->hi, &one, &d, p, 1);
        } else {
            rc = dyad_set_si(&d, (int64_t)n, 0);
            if (!rc && !(rc = dyad_sqrt(&q, &d, p, 1))) rc = dyad_div(&s->lo, &one, &q, p, 0);
            if (!rc && !(rc = dyad_sqrt(&q, &d, p, 0))) rc = dyad_div(&s->hi, &one, &q, p, 1);
        }
    }
    dyad_free(&one);
    dyad_free(&d);
    dyad_free(&q);
    return rc;
}

static int put_bits(unsigned char *enc, const fref *R, const bigint *bits) {
    bytes_store(enc, R->size, bits);
    return 0;
}

/* an exact zero: +0, or -0 rounding toward -inf */
static int put_zero(unsigned char *enc, entry *x, const fref *R) {
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    int rc = floatfmt_encode(&bits, R->out, VALUE_FINITE, R->rnd == ROUND_TOWARD_NEGATIVE, &zero, 0, R->rnd, R->ovf);
    if (!rc) rc = entry_value(x, VALUE_FINITE, 0, &zero, 0);
    if (!rc) put_bits(enc, R, &bits);
    big_free(&bits);
    big_free(&zero);
    return rc;
}

static int put_special(unsigned char *enc, entry *x, const fref *R, int kind, int neg) {
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    int rc = floatfmt_encode(&bits, R->out, kind, neg, &zero, 0, R->rnd, R->ovf);
    if (!rc) rc = entry_value(x, kind, neg, &zero, 0);
    if (!rc) put_bits(enc, R, &bits);
    big_free(&bits);
    big_free(&zero);
    return rc;
}

/* the exact value v (a dyad) */
static int put_dyad(unsigned char *enc, entry *x, const fref *R, const dyad *v) {
    if (!v->m.n) return put_zero(enc, x, R);
    bigint bits;
    big_init(&bits);
    bigint a = big_magnitude(&v->m);
    int rc = encode_dyad(&bits, R->out, v, R->rnd, R->ovf);
    if (!rc) rc = entry_value(x, VALUE_FINITE, v->m.neg, &a, v->e);
    if (!rc) put_bits(enc, R, &bits);
    big_free(&bits);
    return rc;
}

/* (-1)**neg num / den, num >= 0, den > 0 */
static int put_ratio(unsigned char *enc, entry *x, const fref *R, int neg, const bigint *num, const bigint *den) {
    if (!num->n) return put_zero(enc, x, R);
    bigint bits;
    big_init(&bits);
    int rc = floatfmt_encode_ratio(&bits, R->out, neg, num, den, R->rnd, R->ovf);
    if (!rc) rc = entry_ratio(x, neg, num, den);
    if (!rc) put_bits(enc, R, &bits);
    big_free(&bits);
    return rc;
}

/* num / den = |value| 2**(e0 - 1) times the scale (1, 1/n, 1/root), for value an integer (alpha_k or beta_k) */
static int scaled_ratio(bigint *num, bigint *den, const bigint *value, int64_t e0, size_t n, int norm, uint64_t root) {
    int rc = big_copy(num, value);
    num->neg = 0;
    if (!rc) rc = big_set_word(den, 1, 0);
    if (!rc && e0 - 1 >= 0) rc = big_shl(num, num, e0 - 1);
    else if (!rc) rc = big_shl(den, den, 1 - e0);
    if (!rc && (norm == FFT_NORM_N || root)) {
        bigint f;
        big_init(&f);
        if (!(rc = big_set_word(&f, norm == FFT_NORM_N ? (uint64_t)n : root, 0))) rc = big_mul(den, den, &f);
        big_free(&f);
    }
    return rc;
}

/* r = sqrt(v) where v >= 0 is a perfect square (*square), else *square = 0 */
static int big_sqrt_exact(bigint *r, int *square, const bigint *v) {
    dyad d, s, t;
    dyad_init(&d);
    dyad_init(&s);
    dyad_init(&t);
    *square = 0;
    int rc = dyad_from_big(&d, v, 0);
    if (!rc && v->n) {
        /* s * s = v exactly makes s an integer (a rational square root of an integer is one), though its mantissa
           may carry trailing zeros under a negative exponent */
        rc = dyad_sqrt(&s, &d, big_bits(v) / 2 + 4, 0);
        if (!rc && !(rc = dyad_mul_exact(&t, &s, &s)) && !dyad_cmp(&t, &d)) {
            *square = 1;
            rc = s.e >= 0 ? big_shl(r, &s.m, s.e) : big_shr(r, &s.m, -s.e, 0);
        }
    } else if (!rc) {
        *square = 1;
        rc = big_set_si(r, 0);
    }
    dyad_free(&d);
    dyad_free(&s);
    dyad_free(&t);
    return rc;
}

#define PART_DONE 0
#define PART_PENDING 1
#define PART_SIGN 2 /* rational with its magnitude known, its sign from the enclosure */

/* A block's work in progress (proofs/fft.md, The reference output): its inputs' e0, mass, and whether they are real
   or any is nonzero; the enclosures Y and the scale's sc at the current precision; the rational parts whose sign the
   enclosure decides (PART_SIGN); and whether the exact pass has run */
typedef struct {
    const fref *R;
    const cv *x;
    unsigned char *state, *enc;
    entry *ent;
    cv *Y;
    ivl sc;
    bigint *sign_num, *sign_den;
    dyad mass;
    int64_t e0;
    uint64_t root;
    int real, any, passed;
} block_work;

static void work_free(block_work *W) {
    size_t parts = 2 * W->R->n;
    for (size_t s = 0; W->sign_num && W->sign_den && s < parts; s++) {
        big_free(&W->sign_num[s]);
        big_free(&W->sign_den[s]);
    }
    free(W->sign_num);
    free(W->sign_den);
    ivl_free(&W->sc);
    cv_release(W->Y, W->R->n);
    dyad_free(&W->mass);
}

/* Starts a block's work on its finite inputs x (state[s] = PART_PENDING for the parts to decide): e0, the inputs'
   magnitudes' sum, and whether every input is zero or real; where none is nonzero, every pending part is an exact zero
   and W->any is 0 */
static int work_init(block_work *W, const fref *R, const cv *x, unsigned char *state, unsigned char *enc, entry *ent) {
    size_t n = R->n, parts = 2 * n;
    memset(W, 0, sizeof *W);
    W->R = R;
    W->x = x;
    W->state = state;
    W->enc = enc;
    W->ent = ent;
    W->real = 1;
    dyad_init(&W->mass);
    ivl_init(&W->sc);
    int rc = 0;
    for (size_t j = 0; !rc && j < n; j++)
        for (int part = 0; !rc && part < 2; part++) {
            const dyad *v = part ? &x[j].im.lo : &x[j].re.lo;
            if (!v->m.n) continue;
            if (part) W->real = 0;
            if (!W->any || v->e < W->e0) W->e0 = v->e;
            W->any = 1;
            bigint a = big_magnitude(&v->m);
            dyad av;
            dyad_view(&av, &a, v->e);
            rc = dyad_add_exact(&W->mass, &W->mass, &av);
        }
    if (!rc && !W->any) { /* every finite part is exactly zero */
        for (size_t s = 0; !rc && s < parts; s++)
            if (state[s] == PART_PENDING) {
                rc = put_zero(enc + s * R->size, &ent[s], R);
                state[s] = PART_DONE;
            }
        return rc;
    }
    W->Y = cv_alloc(n);
    W->sign_num = calloc(parts + 1, sizeof *W->sign_num);
    W->sign_den = calloc(parts + 1, sizeof *W->sign_den);
    if (!rc && (!W->Y || !W->sign_num || !W->sign_den)) rc = EXACTREF_NOMEM;
    for (size_t s = 0; W->sign_num && W->sign_den && s < parts; s++) {
        big_init(&W->sign_num[s]);
        big_init(&W->sign_den[s]);
    }
    return rc;
}

/* Parts s0 .. s1 at precision p, from W->Y and the scale's W->sc (a weighted part's doubled exactly): each decided where
   its enclosure (or the sign of a rational part) decides it, the others counted in *undecided. Parts in different
   ranges touch nothing in common. */
static int work_decide(block_work *W, int64_t p, size_t s0, size_t s1, size_t *undecided) {
    const fref *R = W->R;
    bigint bits;
    big_init(&bits);
    int rc = 0;
    *undecided = 0;
    for (size_t s = s0; !rc && s < s1; s++) {
        if (W->state[s] == PART_DONE) continue;
        ivl *v = s % 2 ? &W->Y[s / 2].im : &W->Y[s / 2].re;
        if (R->norm != FFT_NORM_ONE && (rc = ivl_mul(v, v, &W->sc, p))) break;
        if (weighted_output(R->S, R->options, s / 2) && ((rc = dyad_shift(&v->lo, 1)) || (rc = dyad_shift(&v->hi, 1)))) break;
        if (W->state[s] == PART_SIGN) {
            int sign = dyad_sign(&v->lo) > 0 ? 1 : dyad_sign(&v->hi) < 0 ? -1 : 0;
            if (!sign) {
                (*undecided)++;
                continue;
            }
            rc = put_ratio(W->enc + s * R->size, &W->ent[s], R, sign < 0, &W->sign_num[s], &W->sign_den[s]);
            W->state[s] = PART_DONE;
            continue;
        }
        if (!dyad_cmp(&v->lo, &v->hi)) { /* a point: the exact value */
            rc = put_dyad(W->enc + s * R->size, &W->ent[s], R, &v->lo);
            W->state[s] = PART_DONE;
            continue;
        }
        int none;
        if ((rc = decide_rounding(&bits, &W->ent[s], &none, R->out, R->rnd, R->ovf, &v->lo, &v->hi, 0))) break;
        if (none) {
            (*undecided)++;
        } else {
            put_bits(W->enc + s * R->size, R, &bits);
            W->state[s] = PART_DONE;
        }
    }
    big_free(&bits);
    return rc;
}

/* The exact pass, once, for the parts still pending, and the exact values it proves; *left whether a part remains for
   the refinement (irrational, or rational with its sign from the enclosure) */
static int work_exact(block_work *W, int *left) {
    const fref *R = W->R;
    const cv *x = W->x;
    size_t n = R->n, parts = 2 * n;
    unsigned char *state = W->state;
    int rc = 0;
    W->passed = 1;
    exact_pass E;
    memset(&E, 0, sizeof E);
    E.S = R->S;
    E.sigma = R->sigma;
    E.real = W->real;
    E.squares = R->norm == FFT_NORM_SQRT && !W->root;
    E.x = x;
    E.e0 = W->e0;
    int64_t bbits = top_bit(&W->mass) + 2 - W->e0; /* B = 2 sum |parts| 2**-e0 < 2**bbits */
    /* irfft and hfft, and real parts of a complex input's transform: the pass runs on D_k = W_k + conj(W_(-k)) (-k
       negated on every axis; W the input, weighted for irfft and hfft), twice W's Hermitian part, whose transform is
       twice the real parts of W's: one transform per prime, D's mass at most twice W's, and its alpha twice W's
       (proofs/fft.md, Several axes, The exact pass; Backward) */
    int hermitian = R->kind == FFT_KIND_REAL || ((R->options & FFT_REAL_PARTS) && !W->real);
    cv *D = hermitian ? cv_alloc(n) : NULL;
    if (hermitian && !D) rc = EXACTREF_NOMEM;
    size_t dig[FFT_MAX_DIMS];
    for (size_t k = 0; D && !rc && k < n; k++) {
        block_digits(dig, k, R->S);
        size_t m = 0;
        for (int a = 0; a < R->S->d; a++) m = m * R->S->n[a] + (dig[a] ? R->S->n[a] - dig[a] : 0);
        if (!(rc = point_sum(&D[k].re, &x[k].re.lo, &x[m].re.lo, 0))) rc = point_sum(&D[k].im, &x[k].im.lo, &x[m].im.lo, 1);
    }
    if (D) {
        E.x = D;
        E.real = 0;
        E.hermitian = 1;
        bbits++;
    }
    E.need_bits = E.squares ? 2 * bbits + 1 : bbits + 1;
    unsigned char *want = calloc(parts + 1, 1), *verdict = calloc(parts + 1, 1), *sqv = calloc(parts + 1, 1);
    bigint *value = calloc(parts + 1, sizeof *value), *sqval = calloc(parts + 1, sizeof *sqval);
    if (!rc && (!want || !verdict || !sqv || !value || !sqval)) rc = EXACTREF_NOMEM;
    for (size_t s = 0; !rc && s < parts; s++) {
        want[s] = state[s] == PART_PENDING;
        big_init(&value[s]);
        big_init(&sqval[s]);
    }
    E.want = want;
    E.verdict = verdict;
    E.value = value;
    E.sq_verdict = sqv;
    E.sq_value = sqval;
    if (!rc) rc = run_exact_pass(&E);
    /* D's alpha is twice W's: halve the values, and quarter the squares (both exactly) */
    for (size_t s = 0; D && !rc && s < parts; s++)
        if (want[s] && !(rc = big_shr(&value[s], &value[s], 1, 0))) rc = big_shr(&sqval[s], &sqval[s], 2, 0);
    cv_release(D, n);
    bigint num, den, sq;
    big_init(&num);
    big_init(&den);
    big_init(&sq);
    for (size_t s = 0; !rc && s < parts; s++) {
        if (!want[s]) continue;
        /* a weighted part's value is doubled exactly: e0 + 1 */
        int64_t e0 = W->e0 + weighted_output(R->S, R->options, s / 2);
        if (verdict[s] == VERDICT_ZERO) {
            rc = put_zero(W->enc + s * R->size, &W->ent[s], R);
            state[s] = PART_DONE;
        } else if (verdict[s] == VERDICT_RATIONAL && !E.squares) {
            if (!(rc = scaled_ratio(&num, &den, &value[s], e0, n, R->norm, W->root)))
                rc = put_ratio(W->enc + s * R->size, &W->ent[s], R, value[s].neg, &num, &den);
            state[s] = PART_DONE;
        } else if (verdict[s] == VERDICT_IRRATIONAL && E.squares && sqv[s] == VERDICT_RATIONAL) {
            /* value**2 = N2: rational exactly where N2 n is a perfect square, then sqrt(N2 n) 2**(e0 - 1) / n */
            int square = 0;
            bigint nb;
            big_init(&nb);
            if (!(rc = big_set_word(&nb, (uint64_t)n, 0)) && !(rc = big_mul(&sq, &sqval[s], &nb))) rc = big_sqrt_exact(&num, &square, &sq);
            if (!rc && square && !(rc = scaled_ratio(&W->sign_num[s], &W->sign_den[s], &num, e0, n, FFT_NORM_N, 0))) state[s] = PART_SIGN;
            big_free(&nb);
        }
        /* every other part is irrational: refined */
    }
    big_free(&num);
    big_free(&den);
    big_free(&sq);
    for (size_t s = 0; value && sqval && s < parts; s++) {
        big_free(&value[s]);
        big_free(&sqval[s]);
    }
    free(want);
    free(verdict);
    free(sqv);
    free(value);
    free(sqval);
    *left = 0;
    for (size_t s = 0; s < parts; s++)
        if (state[s] != PART_DONE) *left = 1;
    return rc;
}

/* The finite parts of a block (state[2k + part] = PART_PENDING) from its finite inputs x on one thread (proofs/fft.md,
   The reference output): enclosures at doubling precision, the exact pass once, and the exact values it proves */
static int finite_parts(const fref *R, const cv *x, unsigned char *state, unsigned char *enc, entry *ent) {
    block_work W;
    int rc = work_init(&W, R, x, state, enc, ent);
    for (int64_t p = R->start; !rc && W.any; p *= 2) {
        size_t undecided = 0;
        int left;
        if ((rc = block_enclose(W.Y, x, R->S, R->kind, W.real, R->sigma, p, R->T)) || (rc = scale_enclosure(&W.sc, R->n, R->norm, p, &W.root))) break;
        if ((rc = work_decide(&W, p, 0, 2 * R->n, &undecided)) || !undecided) break;
        if (W.passed) continue;
        if ((rc = work_exact(&W, &left)) || !left) break;
    }
    work_free(&W);
    return rc;
}

/* The coefficient part of input part `which` (0 real, 1 imaginary) in output part `out` (0 real, 1 imaginary) for
   r = j k mod n: its sign, or 0 where it is exactly 0 (proofs/fft.md, The definition) */
static int coefficient_sign(uint64_t r, uint64_t n, int which, int out, int sigma) {
    int cos_s = 4 * r == n || 4 * r == 3 * n ? 0 : 4 * r < n || 4 * r > 3 * n ? 1 : -1;
    int sin_s = !r || 2 * r == n ? 0 : 2 * r < n ? 1 : -1;
    if (which == out) return cos_s;                   /* a in Re, b in Im: cos(theta) */
    return which ? -sigma * sin_s : sigma * sin_s;    /* b in Re: -sigma sin(theta); a in Im: sigma sin(theta) */
}

typedef struct {
    uint64_t j;
    int which, kind, neg;
} nfpart;

static int cmp_nf(const void *a, const void *b) {
    const nfpart *x = a, *y = b;
    return (y->kind == VALUE_NAN) - (x->kind == VALUE_NAN); /* NaN first */
}

/* lcm(n_a, 4) over the block's axes (at most 4 V, so in range) */
static uint64_t block_order(const block_shape *S) {
    uint64_t L = 4;
    for (int a = 0; a < S->d; a++) L = L / gcd64(L, S->n[a]) * S->n[a];
    return L;
}

/* the phase r = sum_a j_a k_a (L / n_a) mod L of the block's input j and output k (proofs/fft.md, Several axes) */
static uint64_t block_phase(size_t j, size_t k, const block_shape *S, uint64_t L) {
    size_t dj[FFT_MAX_DIMS], dk[FFT_MAX_DIMS];
    block_digits(dj, j, S);
    block_digits(dk, k, S);
    uint64_t r = 0;
    for (int a = 0; a < S->d; a++) r = add_mod(r, mod_mul(mod_mul(dj[a], dk[a], L), L / S->n[a], L), L);
    return r;
}

/* output part (k, out)'s kind and sign under the coefficient rule: the scan stops once it is NaN */
static void special_kind(int *kind, int *neg, size_t k, int out, const nfpart *nf, size_t count, const block_shape *S, uint64_t L, int sigma) {
    int plus = 0, minus = 0;
    *kind = VALUE_FINITE;
    *neg = 0;
    for (size_t i = 0; i < count; i++) {
        int c = coefficient_sign(block_phase(nf[i].j, k, S, L), L, nf[i].which, out, sigma);
        if (!c) continue;
        if (nf[i].kind == VALUE_NAN) {
            *kind = VALUE_NAN;
            return;
        }
        if ((c > 0) != (nf[i].neg != 0)) plus = 1;
        else minus = 1;
        if (plus && minus) {
            *kind = VALUE_NAN;
            return;
        }
    }
    if (plus || minus) {
        *kind = VALUE_INFINITE;
        *neg = minus;
    }
}

/* A kind's outputs (proofs/fft.md, The real and Hermitian forms): FFT_KIND_C2C both parts of every output (fft, ifft);
   FFT_KIND_HALF both parts of the outputs with k_d < n_d//2 + 1 on the last axis (rfft, ihfft); FFT_KIND_REAL the
   real part of every output, of the transform of W (irfft, hfft), which reads n_d//2 + 1 inputs on the last axis, each
   times its weight c_j (doubled). A backward's options (FFT_REAL_PARTS, FFT_WEIGHTED) change the outputs further. */

/* The geometry of a transform of kind `kind` over the axes axes[0 .. d-1] (distinct, in that order) of a row-major
   array of shape shape[0 .. ndim-1], with lengths n[0 .. d-1], options `options` (FFT_REAL_PARTS, FFT_WEIGHTED), and
   the output array's lengths full[0 .. d-1] on those axes (NULL: the transform's outputs; a backward's are its
   input's, the transform's outputs past them not kept and the output array's past the transform's +0): the block's
   shape, what each transformed axis reads and keeps and their strides in the input and output arrays, and the batch
   axes (the others, in order); 0, or EXACTREF_INTERNAL for arguments the Python refuses first */
int fft_geom_init(fft_geom *g, int ndim, const size_t *shape, int d, const int *axes, const size_t *n, const size_t *full, int kind, int parts,
                  int options) {
    if (ndim < 0 || ndim > FFT_MAX_DIMS || d < 0 || d > ndim || (kind != FFT_KIND_C2C && d == 0) || (parts != 1 && parts != 2) ||
        options < 0 || options > (FFT_REAL_PARTS | FFT_WEIGHTED) || ((options & FFT_WEIGHTED) && kind != FFT_KIND_HALF))
        return EXACTREF_INTERNAL;
    int which[FFT_MAX_DIMS];
    size_t oshape[FFT_MAX_DIMS], istride[FFT_MAX_DIMS], ostride[FFT_MAX_DIMS];
    for (int i = 0; i < ndim; i++) {
        which[i] = -1;
        oshape[i] = shape[i];
    }
    g->d = d;
    g->kind = kind;
    g->parts = parts;
    g->options = options;
    g->oparts = kind == FFT_KIND_REAL || (options & FFT_REAL_PARTS) ? 1 : 2;
    g->kept = 1;
    for (int a = 0; a < d; a++) {
        if (axes[a] < 0 || axes[a] >= ndim || which[axes[a]] >= 0 || n[a] < 1) return EXACTREF_INTERNAL;
        which[axes[a]] = a;
        g->n[a] = n[a];
        size_t last = a == d - 1, reads = kind == FFT_KIND_REAL && last ? n[a] / 2 + 1 : n[a];
        size_t outs = kind == FFT_KIND_HALF && last ? n[a] / 2 + 1 : n[a];
        g->in_len[a] = shape[axes[a]] < reads ? shape[axes[a]] : reads;
        g->full[a] = full ? full[a] : outs;
        g->out_len[a] = g->full[a] < outs ? g->full[a] : outs;
        oshape[axes[a]] = g->full[a];
        g->kept *= g->out_len[a];
    }
    size_t si = 1, so = 1;
    g->inputs = 1;
    g->outputs = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        istride[i] = si;
        ostride[i] = so;
        si *= shape[i];
        so *= oshape[i];
        g->inputs *= shape[i];
        g->outputs *= oshape[i];
    }
    g->nb = 0;
    g->B = 1;
    for (int i = 0; i < ndim; i++) {
        if (which[i] >= 0) {
            g->in_stride[which[i]] = istride[i];
            g->out_stride[which[i]] = ostride[i];
        } else {
            g->b_len[g->nb] = shape[i];
            g->b_in[g->nb] = istride[i];
            g->b_out[g->nb++] = ostride[i];
            g->B *= shape[i];
        }
    }
    return 0;
}

/* block b's first element in the input (out = 0) or output (out = 1) array */
static size_t geom_base(const fft_geom *g, size_t b, int out) {
    size_t base = 0;
    for (int i = g->nb - 1; i >= 0; i--) {
        base += b % g->b_len[i] * (out ? g->b_out[i] : g->b_in[i]);
        b /= g->b_len[i];
    }
    return base;
}

/* the multi-index of entry t of a box of sizes len[0 .. d-1] (row-major), its offset in an array with strides stride,
   and its index in the block */
static void geom_entry(const fft_geom *g, const block_shape *S, const size_t *len, const size_t *stride, size_t t, size_t *offset, size_t *flat) {
    size_t off = 0, f = 0;
    for (int a = g->d - 1; a >= 0; a--) {
        size_t k = t % len[a];
        t /= len[a];
        off += k * stride[a];
        f += k * S->stride[a];
    }
    *offset = off;
    *flat = f;
}

/* Reads block b's inputs into x (exact points, with W's weights for FFT_KIND_REAL) and its non-finite parts into nf
   (sorted NaN first), and marks each part: a kept part PART_PENDING, or PART_DONE with its special value under the
   coefficient rule; every other part PART_DONE */
static int block_read(const fft_geom *g, const block_shape *S, const fref *R, uint64_t L, const partfmt *pf, const unsigned char *data, int big_endian,
                      size_t b, cv *x, nfpart *nf, unsigned char *state, unsigned char *er, entry *ent, value *v) {
    size_t count = 0, base = geom_base(g, b, 0), reads = 1, dig[FFT_MAX_DIMS], oparts = (size_t)g->oparts;
    for (int a = 0; a < g->d; a++) reads *= g->in_len[a];
    int rc = 0;
    for (size_t f = 0; !rc && f < S->V; f++) rc = cv_zero(&x[f]);
    for (size_t t = 0; !rc && t < reads; t++) {
        size_t offset, f;
        geom_entry(g, S, g->in_len, g->in_stride, t, &offset, &f);
        if (g->d) block_digits(dig, f, S);
        int twice = g->kind == FFT_KIND_REAL && doubled(dig[g->d - 1], S->n[g->d - 1]);
        for (int part = 0; !rc && part < g->parts; part++) {
            if ((rc = part_read(v, pf, data, (base + offset) * (size_t)g->parts + (size_t)part, big_endian))) break;
            if (v->kind != VALUE_FINITE) {
                nf[count].j = f;
                nf[count].which = part;
                nf[count].kind = v->kind;
                nf[count++].neg = v->neg;
                continue;
            }
            ivl *dst = part ? &x[f].im : &x[f].re;
            if (!(rc = dyad_copy(&dst->lo, &v->v)) && !(rc = dyad_copy(&dst->hi, &v->v)) && v->v.m.n && twice && !(rc = dyad_shift(&dst->lo, 1)))
                rc = dyad_shift(&dst->hi, 1); /* W's weight 2, exactly */
        }
    }
    if (rc) return rc;
    qsort(nf, count, sizeof *nf, cmp_nf);
    /* only the kept parts are decided */
    for (size_t s = 0; s < 2 * S->V; s++) state[s] = PART_DONE;
    for (size_t o = 0; !rc && o < g->kept; o++) {
        size_t offset, f;
        geom_entry(g, S, g->out_len, g->out_stride, o, &offset, &f);
        for (size_t part = 0; !rc && part < oparts; part++) {
            size_t s = 2 * f + part;
            int vk = VALUE_FINITE, neg = 0;
            if (count) special_kind(&vk, &neg, f, (int)part, nf, count, S, L, R->sigma);
            state[s] = vk == VALUE_FINITE ? PART_PENDING : PART_DONE;
            if (vk != VALUE_FINITE) rc = put_special(er + s * R->size, &ent[s], R, vk, neg);
        }
    }
    return rc;
}

/* A block's kept outputs from its parts' encodings er and entries ent, to slot0 onwards of enc, eflags, and mids,
   row-major over the kept sizes, then the parts */
static void block_store(const fft_geom *g, const block_shape *S, size_t size, const unsigned char *er, const entry *ent, unsigned char *enc,
                        unsigned char *eflags, unsigned char *mids, size_t slot0) {
    size_t oparts = (size_t)g->oparts;
    for (size_t o = 0; o < g->kept; o++) {
        size_t offset, f;
        geom_entry(g, S, g->out_len, g->out_stride, o, &offset, &f);
        for (size_t part = 0; part < oparts; part++) {
            size_t s = 2 * f + part, at = slot0 + o * oparts + part;
            memcpy(enc + at * size, er + s * size, size);
            eflags[at] = ent[s].flag;
            memcpy(mids + at * ENTRY_WIDTH, ent[s].mid, ENTRY_WIDTH);
        }
    }
}

/* the first precision: start, plus twice V's bits for the enclosures' growth with the transform, so that the entries'
   128 bits usually come from the first transform, not a refinement at twice the precision */
static int64_t first_precision(int64_t start, size_t V) {
    int64_t bits = 0;
    for (size_t v = V; v; v >>= 1) bits++;
    return start + 2 * bits;
}

/* Blocks b0 .. b1 of a transform with geometry g, each on this thread (proofs/fft.md, The reference output; Several
   axes): each block's kept outputs, block by block, row-major over the kept sizes, then the parts */
int fft_reference_blocks(unsigned char *enc, unsigned char *eflags, unsigned char *mids, const partfmt *pf, const unsigned char *data,
                         int big_endian, const fft_geom *g, int sigma, int norm, const floatfmt *out, size_t size, int rnd, int ovf, int64_t start,
                         size_t b0, size_t b1) {
    block_shape S;
    block_shape_init(&S, g->d, g->n);
    size_t V = S.V, slots = 2 * V, oparts = (size_t)g->oparts;
    uint64_t L = block_order(&S);
    tables T;
    T.count = 0;
    fref R = {V, size, sigma, norm, rnd, ovf, g->kind, out, first_precision(start, V), &T, &S, g->options};
    cv *x = cv_alloc(V);
    entry *ent = malloc((slots + 1) * sizeof *ent);
    unsigned char *state = malloc(slots + 1), *er = malloc(slots * size + 1);
    nfpart *nf = malloc((slots + 1) * sizeof *nf);
    value v;
    dyad_init(&v.v);
    int rc = x && ent && state && er && nf ? 0 : EXACTREF_NOMEM;
    for (size_t b = b0; !rc && b < b1; b++) {
        if (!(rc = block_read(g, &S, &R, L, pf, data, big_endian, b, x, nf, state, er, ent, &v)) && !(rc = finite_parts(&R, x, state, er, ent)))
            block_store(g, &S, size, er, ent, enc, eflags, mids, (b - b0) * g->kept * oparts);
    }
    tables_clear(&T);
    cv_release(x, V);
    free(ent);
    free(state);
    free(er);
    free(nf);
    dyad_free(&v.v);
    return rc;
}

/* ---------------------------------------------------------------- one large block on several threads */

#define STAGED_START 0
#define STAGED_AXIS 1
#define STAGED_DECIDE 2
#define STAGED_EXACT 3
#define STAGED_DONE 4
#define STAGED_TILES 64 /* a stage's tiles at most: four per worker for sixteen */

/* One block's reference in stages whose tiles run on several threads (a large block when there are fewer blocks than
   workers): each axis's lines in tiles, then the parts' decisions in tiles, the exact pass in one, and the refinement
   at doubled precision. Each tile computes its own tables and lines; the tiles of a stage touch disjoint lines or
   parts. */
struct fft_staged {
    fft_geom g;
    block_shape S;
    tables T; /* the exact pass's (one tile) */
    floatfmt out;      /* the output format, the object's own copy (the caller's lives only for the call) */
    bigint out_nan[2]; /* and its NaN encodings */
    fref R;
    cv *x;
    nfpart *nf;
    unsigned char *state, *er;
    entry *ent;
    block_work W;
    int stage, axis, order[FFT_MAX_DIMS], real_first, left, work;
    int64_t p;
    size_t tiles, per, units;
    size_t undecided[STAGED_TILES];
    int rcs[STAGED_TILES];
};

void fft_staged_free(fft_staged *X) {
    if (!X) return;
    if (X->work) work_free(&X->W);
    tables_clear(&X->T);
    big_free(&X->out_nan[0]);
    big_free(&X->out_nan[1]);
    cv_release(X->x, X->S.V);
    free(X->nf);
    free(X->state);
    free(X->er);
    free(X->ent);
    free(X);
}

/* Reads block b of a transform with geometry g and starts its work; *out the new object (NULL on error) */
int fft_staged_new(fft_staged **out, const partfmt *pf, const unsigned char *data, int big_endian, const fft_geom *g, int sigma, int norm,
                   const floatfmt *fmt, size_t size, int rnd, int ovf, int64_t start, size_t b) {
    fft_staged *X = calloc(1, sizeof *X);
    *out = NULL;
    if (!X) return EXACTREF_NOMEM;
    X->g = *g;
    block_shape_init(&X->S, g->d, g->n);
    size_t V = X->S.V, slots = 2 * V;
    X->T.count = 0;
    big_init(&X->out_nan[0]);
    big_init(&X->out_nan[1]);
    int copied = floatfmt_copy(&X->out, X->out_nan, fmt);
    fref R = {V, size, sigma, norm, rnd, ovf, g->kind, &X->out, first_precision(start, V), &X->T, &X->S, g->options};
    X->R = R;
    X->x = cv_alloc(V);
    X->nf = malloc((slots + 1) * sizeof *X->nf);
    X->state = malloc(slots + 1);
    X->er = malloc(slots * size + 1);
    X->ent = malloc((slots + 1) * sizeof *X->ent);
    value v;
    dyad_init(&v.v);
    int rc = copied ? copied : X->x && X->nf && X->state && X->er && X->ent ? 0 : EXACTREF_NOMEM;
    if (!rc) rc = block_read(&X->g, &X->S, &X->R, block_order(&X->S), pf, data, big_endian, b, X->x, X->nf, X->state, X->er, X->ent, &v);
    if (!rc) {
        rc = work_init(&X->W, &X->R, X->x, X->state, X->er, X->ent);
        X->work = 1;
        X->real_first = enclose_order(X->order, &X->S, g->kind, X->W.real);
        X->stage = X->W.any ? STAGED_START : STAGED_DONE;
    }
    dyad_free(&v.v);
    if (rc) {
        fft_staged_free(X);
        return rc;
    }
    *out = X;
    return 0;
}

/* this stage's tiles over `units` lines or parts, about equal */
static void staged_tiles(fft_staged *X, size_t units) {
    X->units = units;
    X->tiles = units < STAGED_TILES ? units : STAGED_TILES;
    if (!X->tiles) X->tiles = 1;
    X->per = (units + X->tiles - 1) / X->tiles;
    X->tiles = (units + X->per - 1) / X->per;
    if (!X->tiles) X->tiles = 1;
    memset(X->rcs, 0, sizeof X->rcs);
}

/* the enclosure's first axis at precision p (Y = x first), or the decisions where there is no axis */
static int staged_enclose(fft_staged *X) {
    int rc = 0;
    for (size_t j = 0; !rc && j < X->S.V; j++) rc = cv_copy(&X->W.Y[j], &X->x[j]);
    X->axis = 0;
    if (rc) return rc;
    if (!X->S.d) {
        X->stage = STAGED_DECIDE;
        staged_tiles(X, 2 * X->S.V);
        return scale_enclosure(&X->W.sc, X->S.V, X->R.norm, X->p, &X->W.root);
    }
    X->stage = STAGED_AXIS;
    staged_tiles(X, X->S.V / X->S.n[X->order[0]]);
    return 0;
}

/* Advances to the next stage once the current one's tiles have run; *tiles its tile count, 0 when done */
int fft_staged_next(fft_staged *X, size_t *tiles) {
    int rc = 0;
    for (size_t t = 0; t < X->tiles && X->stage != STAGED_START && X->stage != STAGED_DONE; t++)
        if (X->rcs[t]) return X->rcs[t];
    switch (X->stage) {
    case STAGED_START:
        X->p = X->R.start;
        rc = staged_enclose(X);
        break;
    case STAGED_AXIS:
        if (++X->axis < X->S.d) {
            staged_tiles(X, X->S.V / X->S.n[X->order[X->axis]]);
        } else {
            X->stage = STAGED_DECIDE;
            staged_tiles(X, 2 * X->S.V);
            rc = scale_enclosure(&X->W.sc, X->S.V, X->R.norm, X->p, &X->W.root);
        }
        break;
    case STAGED_DECIDE: {
        size_t undecided = 0;
        for (size_t t = 0; t < X->tiles; t++) undecided += X->undecided[t];
        if (!undecided) {
            X->stage = STAGED_DONE;
        } else if (!X->W.passed) {
            X->stage = STAGED_EXACT;
            staged_tiles(X, 1);
        } else {
            X->p *= 2;
            rc = staged_enclose(X);
        }
        break;
    }
    case STAGED_EXACT:
        if (!X->left) {
            X->stage = STAGED_DONE;
        } else {
            X->p *= 2;
            rc = staged_enclose(X);
        }
        break;
    default:
        break;
    }
    *tiles = X->stage == STAGED_DONE ? 0 : X->tiles;
    return rc;
}

/* Runs tile t of the current stage */
int fft_staged_tile(fft_staged *X, size_t t) {
    if (t >= X->tiles) return EXACTREF_INTERNAL;
    size_t u0 = t * X->per, u1 = u0 + X->per < X->units ? u0 + X->per : X->units;
    int rc = 0;
    if (X->stage == STAGED_AXIS) {
        size_t nmax = block_longest(&X->S);
        tables T;
        T.count = 0;
        cv *li = cv_alloc(nmax), *lo = cv_alloc(nmax);
        rc = li && lo ? enclose_lines(X->W.Y, &X->S, X->g.kind, X->real_first, X->order, X->axis, u0, u1, X->R.sigma, X->p, &T, li, lo) : EXACTREF_NOMEM;
        cv_release(li, nmax);
        cv_release(lo, nmax);
        tables_clear(&T);
    } else if (X->stage == STAGED_DECIDE) {
        rc = work_decide(&X->W, X->p, u0, u1, &X->undecided[t]);
    } else if (X->stage == STAGED_EXACT) {
        rc = work_exact(&X->W, &X->left);
    }
    X->rcs[t] = rc;
    return rc;
}

/* The block's kept parts, and each one's encoding size */
void fft_staged_sizes(const fft_staged *X, size_t *slots, size_t *size) {
    *slots = X->g.kept * (size_t)X->g.oparts;
    *size = X->R.size;
}

/* The block's kept outputs (as fft_reference_blocks writes one block) */
void fft_staged_result(const fft_staged *X, unsigned char *enc, unsigned char *eflags, unsigned char *mids) {
    block_store(&X->g, &X->S, X->R.size, X->er, X->ent, enc, eflags, mids, 0);
}

/* Block-by-block outputs (blocks 0 .. B-1, each row-major over the kept sizes, `parts` parts of `unit` bytes each) into
   the output array's layout, dst (g->outputs elements), whose other elements are zero bytes: +0, an exact zero entry,
   a tolerance of 0, and no flags (proofs/fft.md, Backward, the lengths) */
void fft_layout_blocks(unsigned char *dst, const unsigned char *src, const fft_geom *g, size_t parts, size_t unit) {
    block_shape S;
    block_shape_init(&S, g->d, g->n);
    size_t w = parts * unit;
    if (g->kept * g->B != g->outputs) memset(dst, 0, g->outputs * w);
    for (size_t b = 0; b < g->B; b++) {
        size_t base = geom_base(g, b, 1);
        for (size_t o = 0; o < g->kept; o++) {
            size_t offset, f;
            geom_entry(g, &S, g->out_len, g->out_stride, o, &offset, &f);
            memcpy(dst + (base + offset) * w, src + (b * g->kept + o) * w, w);
        }
    }
}

/* ---------------------------------------------------------------- the tolerance (proofs/fft.md, The tolerance) */

/* The butterflies' defaults: D_f, C_f, and mass_f rounded up as num / 10000 (proofs/fft.md, The model) */
static int radix_defaults(int64_t *D, int64_t *C, int64_t *mass, uint64_t f) {
    switch (f) {
    case 2: *D = 1, *C = 0, *mass = 10000; return 1;
    case 3: *D = 4, *C = 1, *mass = 13670; return 1;
    case 4: *D = 2, *C = 0, *mass = 10000; return 1;
    case 5: *D = 5, *C = 1, *mass = 13980; return 1;
    case 7: *D = 6, *C = 1, *mass = 14060; return 1;
    case 8: *D = 5, *C = 1, *mass = 10000; return 1;
    case 11: *D = 8, *C = 1, *mass = 14120; return 1;
    default:
        if (f < 13) return 0;
        *D = (int64_t)(f + 1) / 2, *C = 1, *mass = 14143;
        return 1;
    }
}

/* The real passes' defaults (proofs/fft.md, Real inputs): their complex columns' D_f, C_f, and mass_f (num / 10000), which
   bound the first column's and the even column's too; radices 2, 3, 4, and 5, and the generic pass for primes of 7 or
   more */
static int real_radix_defaults(int64_t *D, int64_t *C, int64_t *mass, uint64_t f) {
    switch (f) {
    case 2: *D = 1, *C = 0, *mass = 10000; return 1;
    case 3: *D = 3, *C = 1, *mass = 13670; return 1;
    case 4: *D = 2, *C = 0, *mass = 10000; return 1;
    case 5: *D = 5, *C = 1, *mass = 13980; return 1;
    default:
        if (f < 7) return 0;
        *D = (int64_t)(f + 1) / 2 + 2, *C = 0, *mass = 14143;
        return 1;
    }
}

/* The backward real passes' defaults (proofs/fft.md, Real outputs; pocketfft's radb, traced in scratch): their complex
   columns' D_f, C_f, and mass_f (num / 10000), which bound column 0 and the even column too; radices 2, 3, 4, and 5, and
   the generic pass for primes of 7 or more. Radix 3 counts its product by -1/2 as a rounding (exact but for subnormal
   results). */
static int c2r_radix_defaults(int64_t *D, int64_t *C, int64_t *mass, uint64_t f) {
    switch (f) {
    case 2: *D = 1, *C = 0, *mass = 10000; return 1;
    case 3: *D = 4, *C = 1, *mass = 13670; return 1;
    case 4: *D = 2, *C = 0, *mass = 10000; return 1;
    case 5: *D = 5, *C = 1, *mass = 13970; return 1;
    default:
        if (f < 7) return 0;
        *D = (int64_t)(f + 1) / 2 + 2, *C = 0, *mass = 14143;
        return 1;
    }
}

/* A table's defaults for radix f (FFT_TABLE_COMPLEX, FFT_TABLE_REAL the real passes, FFT_TABLE_C2R the backward real
   passes), as the registry's boundary descriptions state them: 1 with D, C, and mass (num / 10000), or 0 where f is
   not one of the table's radices */
int fft_radix_defaults(int table, uint64_t f, int64_t *D, int64_t *C, int64_t *mass) {
    return table == FFT_TABLE_C2R ? c2r_radix_defaults(D, C, mass, f)
           : table == FFT_TABLE_REAL ? real_radix_defaults(D, C, mass, f)
           : table == FFT_TABLE_COMPLEX ? radix_defaults(D, C, mass, f) : 0;
}

/* r = (1 + u)**k - 1 rounded up at w bits, for u = 2**-pf */
static int growth(dyad *r, int64_t pf, int64_t k, int64_t w) {
    dyad onep, one;
    bigint b, o;
    dyad_init(&onep);
    dyad_init(&one);
    big_init(&b);
    big_init(&o);
    /* 1 + 2**-pf exactly: (2**pf + 1) 2**-pf */
    int rc = big_set_word(&b, 1, 0);
    if (!rc) rc = big_shl(&b, &b, pf);
    if (!rc && !(rc = big_set_word(&o, 1, 0))) rc = big_add(&b, &b, &o);
    if (!rc) rc = dyad_from_big(&onep, &b, -pf);
    if (!rc) rc = dyad_power(r, &onep, k, w, 1);
    if (!rc && !(rc = dyad_set_si(&one, 1, 0))) rc = sub_dir(r, r, &one, w, 1);
    dyad_free(&onep);
    dyad_free(&one);
    big_free(&b);
    big_free(&o);
    return rc;
}

/* phi_f for radix f of a table (proofs/fft.md, The model): mass ((1 + u)**(D + C) - 1), plus 2 eta_tw (1 + u)**D for the
   generic pass, whose constants are twiddles, rounded up at w bits; *known 0 where f is not one of the table's radices */
static int radix_phi(dyad *phi, int *known, int table, uint64_t f, int64_t pf, const dyad *eta_tw, int64_t w) {
    int64_t Df, Cf, mass;
    *known = fft_radix_defaults(table, f, &Df, &Cf, &mass);
    if (!*known) return 0;
    dyad md, den, one;
    dyad_init(&md);
    dyad_init(&den);
    dyad_init(&one);
    int rc = growth(phi, pf, Df + Cf, w);
    if (!rc && !(rc = dyad_set_si(&md, mass, 0)) && !(rc = dyad_set_si(&den, 10000, 0)) && !(rc = dyad_div(&md, &md, &den, w, 1)))
        rc = dyad_mul(phi, phi, &md, w, 1);
    if (!rc && f >= (table != FFT_TABLE_COMPLEX ? 7u : 13u) && !(rc = growth(&md, pf, Df, w)) && !(rc = dyad_set_si(&one, 1, 0)) &&
        !(rc = dyad_add(&md, &md, &one, w, 1)) && !(rc = dyad_mul(&md, &md, eta_tw, w, 1)) && !(rc = dyad_shift(&md, 1)))
        rc = dyad_add(phi, phi, &md, w, 1);
    dyad_free(&md);
    dyad_free(&den);
    dyad_free(&one);
    return rc;
}

/* K for n by the dynamic program over n's divisors (proofs/fft.md, The bound), rounded up at w bits, with T = (1 + mu)(1 +
   eta_tw), for a table's radices and defaults: FFT_TABLE_COMPLEX, FFT_TABLE_REAL (the real passes, Real inputs), or
   FFT_TABLE_C2R (the backward real passes, Real outputs) */
static int k_factor(dyad *K, size_t n, int64_t pf, const dyad *eta_tw, int64_t w, int table) {
    int real = table != FFT_TABLE_COMPLEX;
    uint64_t *divs = NULL, q[16];
    size_t D = 0;
    int e[16], nq = prime_factors(q, e, n);
    int rc = n > 1 ? divisors(&divs, &D, n) : dyad_set_si(K, 1, 0);
    if (rc || n <= 1) return rc;
    dyad *W = malloc(D * sizeof *W), T, phi, t, one;
    dyad_init(&T);
    dyad_init(&phi);
    dyad_init(&t);
    dyad_init(&one);
    if (!W) {
        free(divs);
        return EXACTREF_NOMEM;
    }
    for (size_t i = 0; i < D; i++) dyad_init(&W[i]);
    rc = dyad_set_si(&one, 1, 0);
    /* T = (1 + u)**3 (1 + eta_tw) */
    if (!rc && !(rc = growth(&T, pf, 3, w)) && !(rc = dyad_add(&T, &T, &one, w, 1)) && !(rc = dyad_add(&t, &one, eta_tw, w, 1))) rc = dyad_mul(&T, &T, &t, w, 1);
    if (!rc) rc = dyad_set_si(&W[0], 1, 0); /* W(1) = 1 */
    for (size_t i = 1; !rc && i < D; i++) {
        int have = 0;
        uint64_t d = divs[i], cand[18];
        int nc = 0;
        for (int a = 0; a < nq; a++)
            if (d % q[a] == 0) cand[nc++] = q[a];
        if (d % 4 == 0) cand[nc++] = 4;
        if (d % 8 == 0 && !real) cand[nc++] = 8;
        for (int c = 0; !rc && c < nc; c++) {
            int known;
            /* (1 + phi_f) T W(d / f) */
            if ((rc = radix_phi(&phi, &known, table, cand[c], pf, eta_tw, w)) || !known) continue;
            if (!(rc = dyad_add(&phi, &phi, &one, w, 1)) && !(rc = dyad_mul(&t, &phi, &T, w, 1)))
                rc = dyad_mul(&t, &t, &W[divisor_index(divs, D, d / cand[c])], w, 1);
            if (!rc && (!have || dyad_cmp(&t, &W[i]) > 0)) {
                rc = dyad_copy(&W[i], &t);
                have = 1;
            }
        }
        if (!rc && !have) rc = EXACTREF_INTERNAL; /* every divisor above 1 has a prime factor, a radix */
    }
    if (!rc) rc = dyad_div(K, &W[D - 1], &T, w, 1);
    for (size_t i = 0; i < D; i++) dyad_free(&W[i]);
    free(W);
    free(divs);
    dyad_free(&T);
    dyad_free(&phi);
    dyad_free(&t);
    dyad_free(&one);
    return rc;
}

/* The packed forms' factors at even n = 2N (foundations.md, Lemma N, Packed real forms), rounded up at w bits, with
   1 + r = (1 + u)**5 (1 + eta_tw) and sqrt(2) taken as 14143 / 10000: K = max(K, 1 + sqrt(2) ((1 + r) K(N) - 1)) for a
   real input, or with real_out max(K, 1 + sqrt(2) (K(N) - 1) + 2 r K(N)) for a real output; and the held values'
   factor Kh = max(K, 2 (1 + u) K(N)) */
static int packed_factors(dyad *K, dyad *Kh, size_t N, int64_t pf, const dyad *eta_tw, int64_t w, int real_out) {
    dyad KN, t, c, one, rr;
    dyad_init(&KN);
    dyad_init(&t);
    dyad_init(&c);
    dyad_init(&one);
    dyad_init(&rr);
    int rc = k_factor(&KN, N, pf, eta_tw, w, FFT_TABLE_COMPLEX);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    /* rr = 1 + r */
    if (!rc && !(rc = growth(&rr, pf, 5, w)) && !(rc = dyad_add(&rr, &rr, &one, w, 1)) && !(rc = dyad_add(&c, &one, eta_tw, w, 1)))
        rc = dyad_mul(&rr, &rr, &c, w, 1);
    /* t = (1 + r) K(N) - 1, or K(N) - 1 for a real output, times sqrt(2) */
    if (!rc && !(rc = real_out ? dyad_copy(&t, &KN) : dyad_mul(&t, &rr, &KN, w, 1)) && !(rc = sub_dir(&t, &t, &one, w, 1)) &&
        !(rc = dyad_set_si(&c, 14143, 0)) && !(rc = dyad_mul(&t, &t, &c, w, 1)) && !(rc = dyad_set_si(&c, 10000, 0)))
        rc = dyad_div(&t, &t, &c, w, 1);
    /* plus 2 r K(N) for a real output */
    if (!rc && real_out && !(rc = sub_dir(&c, &rr, &one, w, 1)) && !(rc = dyad_mul(&c, &c, &KN, w, 1)) && !(rc = dyad_shift(&c, 1)))
        rc = dyad_add(&t, &t, &c, w, 1);
    if (!rc && !(rc = dyad_add(&t, &t, &one, w, 1)) && dyad_cmp(&t, K) > 0) rc = dyad_copy(K, &t);
    if (!rc) rc = dyad_copy(Kh, K);
    if (!rc && !(rc = growth(&t, pf, 1, w)) && !(rc = dyad_add(&t, &t, &one, w, 1)) && !(rc = dyad_mul(&t, &t, &KN, w, 1)) &&
        !(rc = dyad_shift(&t, 1)) && dyad_cmp(&t, Kh) > 0)
        rc = dyad_copy(Kh, &t);
    dyad_free(&KN);
    dyad_free(&t);
    dyad_free(&c);
    dyad_free(&one);
    dyad_free(&rr);
    return rc;
}

/* K over the block's axes (proofs/fft.md, Several axes, The tolerance) and the held values' Kh: per axis the complex
   passes' K; for a real input also the real passes' and, at even length, the packed form's, on every axis (the real
   transform may run on any one); for irfft and hfft the backward real passes' and the packed real-output form's on
   the last axis, which they run last */
static int block_factors(dyad *K, dyad *Kh, const fft_geom *g, int64_t pF, const dyad *eta_tw, int64_t w) {
    dyad Ka, Kr, Kha;
    dyad_init(&Ka);
    dyad_init(&Kr);
    dyad_init(&Kha);
    int rc = dyad_set_si(K, 1, 0);
    if (!rc) rc = dyad_set_si(Kh, 1, 0);
    for (int a = 0; !rc && a < g->d; a++) {
        size_t n = g->n[a];
        int real_in = g->kind != FFT_KIND_REAL && g->parts == 1, real_out = g->kind == FFT_KIND_REAL && a == g->d - 1;
        rc = k_factor(&Ka, n, pF, eta_tw, w, FFT_TABLE_COMPLEX);
        if (!rc && real_in && !(rc = k_factor(&Kr, n, pF, eta_tw, w, FFT_TABLE_REAL)) && dyad_cmp(&Kr, &Ka) > 0) rc = dyad_copy(&Ka, &Kr);
        if (!rc && real_out && !(rc = k_factor(&Kr, n, pF, eta_tw, w, FFT_TABLE_C2R)) && dyad_cmp(&Kr, &Ka) > 0) rc = dyad_copy(&Ka, &Kr);
        if (!rc) rc = dyad_copy(&Kha, &Ka);
        if (!rc && (real_in || real_out) && n % 2 == 0) rc = packed_factors(&Ka, &Kha, n / 2, pF, eta_tw, w, real_out);
        if (!rc && !(rc = dyad_mul(K, K, &Ka, w, 1))) rc = dyad_mul(Kh, Kh, &Kha, w, 1);
    }
    dyad_free(&Ka);
    dyad_free(&Kr);
    dyad_free(&Kha);
    return rc;
}

/* The tolerance's constants for compute format F, rounded up at w bits: eta_tw = ulps u; S = ((1 + u)(1 + e_fct))**d,
   each stage's factor within three roundings (the size's conversion, the square root, and the reciprocal;
   proofs/fft.md, The model), e_fct = (1 + u)**3 - 1, and its product one (1 for the scale 1); |s| for V; and eta */
static int scale_constants(dyad *eta_tw, dyad *S, dyad *sabs, dyad *eta, const floatfmt *F, int flush, int64_t ulps_num, int64_t ulps_den, int norm,
                           size_t V, int d, int64_t w) {
    int64_t pF = F->man_bits + 1;
    dyad t, u;
    dyad_init(&t);
    dyad_init(&u);
    int rc = dyad_set_si(&t, ulps_num, -pF);
    if (!rc && !(rc = dyad_set_si(&u, ulps_den, 0))) rc = dyad_div(eta_tw, &t, &u, w, 1);
    if (!rc && (norm == FFT_NORM_ONE || V == 1)) rc = dyad_set_si(S, 1, 0);
    else if (!rc && !(rc = growth(S, pF, 4 * (int64_t)(d > 1 ? d : 1), w)) && !(rc = dyad_set_si(&t, 1, 0))) rc = dyad_add(S, S, &t, w, 1);
    if (!rc) {
        uint64_t root = 0;
        ivl sc;
        ivl_init(&sc);
        if (!(rc = scale_enclosure(&sc, V, norm, w, &root))) rc = dyad_copy(sabs, &sc.hi);
        ivl_free(&sc);
    }
    if (!rc) rc = dyad_set_si(eta, 1, flush ? F->emin : F->emin - pF);
    dyad_free(&t);
    dyad_free(&u);
    return rc;
}

/* ---------------------------------------------------------------- named algorithms' plans (proofs/fft.md, Algorithms) */

/* A plan, as int64 codes for the transformed axes in order: per axis its path (on the last axis; the others' are
   complex) and its count of passes, then each pass: a radix (FFT_PASS_RADIX, f), or a Bluestein pass
   (FFT_PASS_BLUESTEIN, p, n2, k, and n2's k radices) */
#define FFT_PATH_COMPLEX 0
#define FFT_PATH_REAL 1
#define FFT_PATH_PACKED 2
#define FFT_PASS_RADIX 0
#define FFT_PASS_BLUESTEIN 1

/* The constants of a plan's factors, rounded up at w bits: eta, eta_tw, T = (1 + u)**3 (1 + eta_tw), 1 + mu = (1 + u)**3,
   e_b = (1 + eta_tw)(1 + u)**3 - 1, 1 + r = (1 + u)**5 (1 + eta_tw) for the packed forms, 2 (1 + u), and sqrt(2) taken as
   14143 / 10000 */
typedef struct {
    int64_t pf, w;
    dyad eta, eta_tw, one, T, onemu, eb, r1, twou, sqrt2;
} plan_consts;

static void plan_consts_free(plan_consts *c) {
    dyad *all[] = {&c->eta, &c->eta_tw, &c->one, &c->T, &c->onemu, &c->eb, &c->r1, &c->twou, &c->sqrt2};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
}

static int plan_consts_init(plan_consts *c, int64_t pf, const dyad *eta, const dyad *eta_tw, int64_t w) {
    dyad *all[] = {&c->eta, &c->eta_tw, &c->one, &c->T, &c->onemu, &c->eb, &c->r1, &c->twou, &c->sqrt2};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    c->pf = pf, c->w = w;
    dyad t, d;
    dyad_init(&t);
    dyad_init(&d);
    int rc = dyad_copy(&c->eta, eta);
    if (!rc) rc = dyad_copy(&c->eta_tw, eta_tw);
    if (!rc) rc = dyad_set_si(&c->one, 1, 0);
    /* 1 + eta_tw, (1 + u)**3, T, and e_b */
    if (!rc) rc = dyad_add(&t, &c->one, eta_tw, w, 1);
    if (!rc && !(rc = growth(&c->onemu, pf, 3, w))) rc = dyad_add(&c->onemu, &c->onemu, &c->one, w, 1);
    if (!rc) rc = dyad_mul(&c->T, &c->onemu, &t, w, 1);
    if (!rc) rc = sub_dir(&c->eb, &c->T, &c->one, w, 1);
    /* 1 + r and 2 (1 + u) */
    if (!rc && !(rc = growth(&c->r1, pf, 5, w)) && !(rc = dyad_add(&c->r1, &c->r1, &c->one, w, 1))) rc = dyad_mul(&c->r1, &c->r1, &t, w, 1);
    if (!rc && !(rc = growth(&c->twou, pf, 1, w)) && !(rc = dyad_add(&c->twou, &c->twou, &c->one, w, 1))) rc = dyad_shift(&c->twou, 1);
    if (!rc && !(rc = dyad_set_si(&c->sqrt2, 14143, 0)) && !(rc = dyad_set_si(&d, 10000, 0))) rc = dyad_div(&c->sqrt2, &c->sqrt2, &d, w, 1);
    dyad_free(&t);
    dyad_free(&d);
    return rc;
}

/* sqrt(v) rounded up, or down with up = 0 */
static int sqrt_int(dyad *r, int64_t v, int64_t w, int up) {
    dyad x;
    dyad_init(&x);
    int rc = dyad_set_si(&x, v, 0);
    if (!rc) rc = dyad_sqrt(r, &x, w, up);
    dyad_free(&x);
    return rc;
}

/* A Bluestein pass of length p through padded length n2 with n2's k radices (proofs/fft.md, Bluestein passes), rounded
   up: phi_B, phi_B2, q = a_B / (p eta) = 25 n2 Pi (sqrt(2p - 1) + 1) / p, and Pi_h = T Pi (sqrt(2p - 1) + 1), from L and
   L_2, the n2 plan's factor and its 2-norm factor, and
   beta = sqrt(2) ((L_2 - 1)(1 + e_b) + e_b) + n2 eta (2 L_2 + 28 n2 L / sqrt(2p - 1)),  Pi = T (1 + beta)(1 + mu) L L_2,
   phi_B = T sqrt(2p - 1) (Pi - 1) + T - 1,  phi_B2 = T sqrt((2p - 1) / p) (Pi - 1) + T - 1 */
static int bluestein_constants(dyad *phiB, dyad *phiB2, dyad *q, dyad *Pih, int64_t p, int64_t n2, const int64_t *radices, int64_t k,
                               const plan_consts *c) {
    int64_t w = c->w;
    dyad L, L2, phi, t, s, beta, Pi, su, Tm;
    dyad *all[] = {&L, &L2, &phi, &t, &s, &beta, &Pi, &su, &Tm};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int rc = dyad_set_si(&L, 1, 0);
    if (!rc) rc = dyad_set_si(&L2, 1, 0);
    /* L = prod (1 + phi_f) T**(k - 1), L_2 = prod (1 + sqrt(f) phi_f) T**(k - 1) */
    for (int64_t i = 0; !rc && i < k; i++) {
        int known;
        if (!(rc = radix_phi(&phi, &known, FFT_TABLE_COMPLEX, (uint64_t)radices[i], c->pf, &c->eta_tw, w)) && !known) rc = EXACTREF_INTERNAL;
        if (!rc && !(rc = dyad_add(&t, &phi, &c->one, w, 1))) rc = dyad_mul(&L, &L, &t, w, 1);
        if (!rc && !(rc = sqrt_int(&s, radices[i], w, 1)) && !(rc = dyad_mul(&t, &s, &phi, w, 1)) && !(rc = dyad_add(&t, &t, &c->one, w, 1)))
            rc = dyad_mul(&L2, &L2, &t, w, 1);
        if (!rc && i && !(rc = dyad_mul(&L, &L, &c->T, w, 1))) rc = dyad_mul(&L2, &L2, &c->T, w, 1);
    }
    /* beta */
    if (!rc && !(rc = sub_dir(&t, &L2, &c->one, w, 1)) && !(rc = dyad_add(&s, &c->eb, &c->one, w, 1)) && !(rc = dyad_mul(&t, &t, &s, w, 1)) &&
        !(rc = dyad_add(&t, &t, &c->eb, w, 1)))
        rc = dyad_mul(&beta, &t, &c->sqrt2, w, 1);
    if (!rc && !(rc = sqrt_int(&t, 2 * p - 1, w, 0)) && !(rc = dyad_set_si(&s, 28 * n2, 0)) && !(rc = dyad_mul(&s, &s, &L, w, 1)) &&
        !(rc = dyad_div(&s, &s, &t, w, 1)) && !(rc = dyad_copy(&t, &L2)) && !(rc = dyad_shift(&t, 1)) && !(rc = dyad_add(&s, &s, &t, w, 1)) &&
        !(rc = dyad_set_si(&t, n2, 0)) && !(rc = dyad_mul(&s, &s, &t, w, 1)) && !(rc = dyad_mul(&s, &s, &c->eta, w, 1)))
        rc = dyad_add(&beta, &beta, &s, w, 1);
    /* Pi */
    if (!rc && !(rc = dyad_add(&Pi, &beta, &c->one, w, 1)) && !(rc = dyad_mul(&Pi, &Pi, &c->T, w, 1)) && !(rc = dyad_mul(&Pi, &Pi, &c->onemu, w, 1)) &&
        !(rc = dyad_mul(&Pi, &Pi, &L, w, 1)))
        rc = dyad_mul(&Pi, &Pi, &L2, w, 1);
    /* phi_B and phi_B2, with Tm = T - 1 and t = T (Pi - 1) */
    if (!rc && !(rc = sub_dir(&Tm, &c->T, &c->one, w, 1)) && !(rc = sub_dir(&t, &Pi, &c->one, w, 1))) rc = dyad_mul(&t, &t, &c->T, w, 1);
    if (!rc && !(rc = sqrt_int(&su, 2 * p - 1, w, 1)) && !(rc = dyad_mul(phiB, &t, &su, w, 1))) rc = dyad_add(phiB, phiB, &Tm, w, 1);
    if (!rc && !(rc = dyad_ratio(&s, 2 * p - 1, p, w, 1)) && !(rc = dyad_sqrt(&s, &s, w, 1)) && !(rc = dyad_mul(phiB2, &t, &s, w, 1)))
        rc = dyad_add(phiB2, phiB2, &Tm, w, 1);
    /* q and Pi_h, with s = sqrt(2p - 1) + 1 */
    if (!rc && !(rc = dyad_add(&s, &su, &c->one, w, 1)) && !(rc = dyad_mul(q, &Pi, &s, w, 1)) && !(rc = dyad_set_si(&t, 25 * n2, 0)) &&
        !(rc = dyad_mul(q, q, &t, w, 1)) && !(rc = dyad_set_si(&t, p, 0)))
        rc = dyad_div(q, q, &t, w, 1);
    if (!rc && !(rc = dyad_mul(Pih, &Pi, &s, w, 1))) rc = dyad_mul(Pih, Pih, &c->T, w, 1);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* *gt = 1 where x_i / g_i > x_j / g_j (x, g >= 0), compared exactly as x_i g_j > x_j g_i, a term with x = g = 0 (an
   axis of length 1, which no order changes) the smallest: for two adjacent terms of a sum whose earlier terms are
   multiplied by the later factors, the order that makes the sum larger (proofs/fft.md, Algorithms, The bound) */
static int ratio_greater(int *gt, const dyad *xi, const dyad *gi, const dyad *xj, const dyad *gj) {
    if (!dyad_sign(xi) && !dyad_sign(gi)) {
        *gt = 0;
        return 0;
    }
    if (!dyad_sign(xj) && !dyad_sign(gj)) {
        *gt = 1;
        return 0;
    }
    dyad a, b;
    dyad_init(&a);
    dyad_init(&b);
    int rc = dyad_mul_exact(&a, xi, gj);
    if (!rc) rc = dyad_mul_exact(&b, xj, gi);
    if (!rc) *gt = dyad_cmp(&a, &b) > 0;
    dyad_free(&a);
    dyad_free(&b);
    return rc;
}

/* order[0 .. k): the indices 0 .. k - 1 sorted so that x / g decreases (an insertion sort): the run order that makes
   such a sum largest, as swapping two adjacent terms against it never makes the sum larger */
static int worst_order(int *order, const dyad *x, const dyad *g, int k) {
    int rc = 0;
    for (int i = 0; i < k; i++) order[i] = i;
    for (int i = 1; !rc && i < k; i++) {
        int v = order[i], j = i, gt = 0;
        while (j > 0 && !(rc = ratio_greater(&gt, &x[v], &g[v], &x[order[j - 1]], &g[order[j - 1]])) && gt) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = v;
    }
    return rc;
}

/* m passes of a plan from pl[*at] for a transform of length (proofs/fft.md, Algorithms, The bound), rounded up: K =
   prod (1 + phi) T**(m - 1), K2 the same with each Bluestein pass's phi_B2 (or K where second is 0, the real passes'),
   Kh = K times the largest Pi_h, and Ar = eta sum_s c_s f_s ... f_m (A_P = K Ar), c_s = 7 sqrt(2) (taken as 9.9) for a
   radix of the table and 3 sqrt(2) (taken as 4.2427) + q for a Bluestein pass, the sum over the passes in the run
   order that makes it largest (c_s f_s / (f_s - 1) decreasing), so it bounds every order the passes run in */
static int plan_passes(dyad *K, dyad *K2, dyad *Kh, dyad *Ar, const int64_t *pl, size_t len, size_t *at, int64_t m, int table, int second,
                       uint64_t length, const plan_consts *c) {
    int64_t w = c->w;
    uint64_t product = 1;
    /* m is 0 for a length of 1 (an axis of length 1, or the packed form at n = 2), whose passes are none */
    if (m < 0 || m > FFT_MAX_FACTORS) return EXACTREF_INTERNAL;
    dyad phi, phi2, q, Pih, best, t, cs, xs[FFT_MAX_FACTORS], gs[FFT_MAX_FACTORS];
    int64_t fs[FFT_MAX_FACTORS];
    int order[FFT_MAX_FACTORS];
    dyad *all[] = {&phi, &phi2, &q, &Pih, &best, &t, &cs};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    for (int64_t s = 0; s < m; s++) dyad_init(&xs[s]), dyad_init(&gs[s]);
    int rc = dyad_set_si(K, 1, 0);
    if (!rc) rc = dyad_set_si(K2, 1, 0);
    if (!rc) rc = dyad_set_si(&best, 1, 0);
    if (!rc) rc = dyad_set_si(Ar, 0, 0);
    for (int64_t s = 0; !rc && s < m; s++) {
        int64_t f;
        if (*at + 2 > len) {
            rc = EXACTREF_INTERNAL;
            break;
        }
        if (pl[*at] == FFT_PASS_RADIX) {
            int known;
            f = pl[*at + 1];
            *at += 2;
            if (f < 2 || (rc = radix_phi(&phi, &known, table, (uint64_t)f, c->pf, &c->eta_tw, w)) || !known) {
                if (!rc) rc = EXACTREF_INTERNAL;
                break;
            }
            if (!(rc = dyad_copy(&phi2, &phi)) && !(rc = dyad_set_si(&cs, 99, 0)) && !(rc = dyad_set_si(&t, 10, 0))) rc = dyad_div(&cs, &cs, &t, w, 1);
        } else if (pl[*at] == FFT_PASS_BLUESTEIN) {
            int64_t n2, k, r = 1;
            if (*at + 4 > len || (k = pl[*at + 3]) < 1 || *at + 4 + (size_t)k > len) {
                rc = EXACTREF_INTERNAL;
                break;
            }
            f = pl[*at + 1], n2 = pl[*at + 2];
            for (int64_t i = 0; i < k; i++) r *= pl[*at + 4 + (size_t)i];
            if (f < 2 || n2 < 2 * f - 1 || r != n2) {
                rc = EXACTREF_INTERNAL;
                break;
            }
            rc = bluestein_constants(&phi, &phi2, &q, &Pih, f, n2, pl + *at + 4, k, c);
            *at += 4 + (size_t)k;
            if (!rc && !(rc = dyad_set_si(&cs, 42427, 0)) && !(rc = dyad_set_si(&t, 10000, 0)) && !(rc = dyad_div(&cs, &cs, &t, w, 1)))
                rc = dyad_add(&cs, &cs, &q, w, 1);
            if (!rc && dyad_cmp(&Pih, &best) > 0) rc = dyad_copy(&best, &Pih);
            if (!rc && !second) rc = dyad_copy(&phi2, &phi);
        } else {
            rc = EXACTREF_INTERNAL;
            break;
        }
        product *= (uint64_t)f;
        /* K and K2, whose products the order leaves alone; each pass's c_s f_s and f_s - 1 for the order */
        if (!rc && !(rc = dyad_add(&t, &phi, &c->one, w, 1))) rc = dyad_mul(K, K, &t, w, 1);
        if (!rc && !(rc = dyad_add(&t, &phi2, &c->one, w, 1))) rc = dyad_mul(K2, K2, &t, w, 1);
        if (!rc && s && !(rc = dyad_mul(K, K, &c->T, w, 1))) rc = dyad_mul(K2, K2, &c->T, w, 1);
        if (!rc && !(rc = dyad_set_si(&t, f, 0))) rc = dyad_mul_exact(&xs[s], &cs, &t);
        if (!rc) rc = dyad_set_si(&gs[s], f - 1, 0);
        fs[s] = f;
    }
    if (!rc && product != length) rc = EXACTREF_INTERNAL;
    /* Ar's recurrence (Ar + c_s) f_s over the passes in that order */
    if (!rc) rc = worst_order(order, xs, gs, (int)m);
    for (int64_t i = 0; !rc && i < m; i++) {
        int s = order[i];
        if (!(rc = dyad_set_si(&t, fs[s], 0)) && !(rc = dyad_mul(Ar, Ar, &t, w, 1))) rc = dyad_add(Ar, Ar, &xs[s], w, 1);
    }
    if (!rc) rc = dyad_mul(Ar, Ar, &c->eta, w, 1);
    if (!rc) rc = dyad_mul(Kh, K, &best, w, 1);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    for (int64_t s = 0; s < m; s++) dyad_free(&xs[s]), dyad_free(&gs[s]);
    return rc;
}

/* One axis's factors for its plan from pl[*at] (proofs/fft.md, Algorithms, The bound), rounded up: K (the first form),
   K2 (the smaller of the two forms), Kh (the held values'), and A (the absolute part, before the scale); n the axis's
   length, and real_in or real_out where its path may be real */
static int axis_plan(dyad *K, dyad *K2, dyad *Kh, dyad *A, const int64_t *pl, size_t len, size_t *at, size_t n, int real_in, int real_out,
                     const plan_consts *c) {
    int64_t w = c->w;
    if (*at + 2 > len) return EXACTREF_INTERNAL;
    int64_t path = pl[*at], m = pl[*at + 1];
    *at += 2;
    if (path == FFT_PATH_COMPLEX || path == FFT_PATH_REAL) {
        if (path == FFT_PATH_REAL && !real_in && !real_out) return EXACTREF_INTERNAL;
        int table = path == FFT_PATH_COMPLEX ? FFT_TABLE_COMPLEX : real_out ? FFT_TABLE_C2R : FFT_TABLE_REAL;
        dyad Ar;
        dyad_init(&Ar);
        int rc = plan_passes(K, K2, Kh, &Ar, pl, len, at, m, table, path == FFT_PATH_COMPLEX, n, c);
        if (!rc) rc = dyad_mul(A, K, &Ar, w, 1);
        dyad_free(&Ar);
        return rc;
    }
    if (path != FFT_PATH_PACKED || (!real_in && !real_out) || n % 2) return EXACTREF_INTERNAL;
    /* the packed forms (foundations.md, Lemma N, Packed real forms; Masses in the 2-norm) on the plan for N = n/2 */
    size_t N = n / 2;
    dyad KP, KP2, KhN, ArN, AP, t, r;
    dyad *all[] = {&KP, &KP2, &KhN, &ArN, &AP, &t, &r};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int rc = plan_passes(&KP, &KP2, &KhN, &ArN, pl, len, at, m, FFT_TABLE_COMPLEX, 1, N, c);
    if (!rc) rc = dyad_mul(&AP, &KP, &ArN, w, 1);
    if (!rc && real_in) {
        /* K = 1 + sqrt(2) ((1 + r) K_P - 1); against nu, K2 = (1 + r) K_P2; A = sqrt(2) (1 + r) A_P + 10 eta */
        if (!(rc = dyad_mul(&t, &c->r1, &KP, w, 1)) && !(rc = sub_dir(&t, &t, &c->one, w, 1)) && !(rc = dyad_mul(&t, &t, &c->sqrt2, w, 1)))
            rc = dyad_add(K, &t, &c->one, w, 1);
        if (!rc) rc = dyad_mul(K2, &c->r1, &KP2, w, 1);
        if (!rc && !(rc = dyad_mul(A, &c->r1, &AP, w, 1)) && !(rc = dyad_mul(A, A, &c->sqrt2, w, 1)) && !(rc = dyad_set_si(&t, 10, 0)) &&
            !(rc = dyad_mul(&t, &t, &c->eta, w, 1)))
            rc = dyad_add(A, A, &t, w, 1);
    } else if (!rc) {
        /* K = 1 + sqrt(2) (K_P - 1) + 2 r K_P, K2 the same with K_P2; A = 10 N K_P eta + A_P */
        const dyad *Ks[2] = {&KP, &KP2};
        dyad *out[2] = {K, K2};
        if (!(rc = sub_dir(&r, &c->r1, &c->one, w, 1))) rc = dyad_shift(&r, 1);
        for (int i = 0; !rc && i < 2; i++) {
            if (!(rc = sub_dir(&t, Ks[i], &c->one, w, 1)) && !(rc = dyad_mul(&t, &t, &c->sqrt2, w, 1)) && !(rc = dyad_add(out[i], &t, &c->one, w, 1)) &&
                !(rc = dyad_mul(&t, &r, Ks[i], w, 1)))
                rc = dyad_add(out[i], out[i], &t, w, 1);
        }
        if (!rc && !(rc = dyad_set_si(&t, 10 * (int64_t)N, 0)) && !(rc = dyad_mul(&t, &t, &KP, w, 1)) && !(rc = dyad_mul(&t, &t, &c->eta, w, 1)))
            rc = dyad_add(A, &t, &AP, w, 1);
    }
    /* Kh = max(K, 2 (1 + u) Kh(N)); K2 = min(K, K2) */
    if (!rc && !(rc = dyad_mul(&t, &c->twou, &KhN, w, 1))) rc = dyad_copy(Kh, dyad_cmp(&t, K) > 0 ? &t : K);
    if (!rc && dyad_cmp(K2, K) > 0) rc = dyad_copy(K2, K);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* A block's factors under a plan (proofs/fft.md, Algorithms, The bound), rounded up: K and K2, the products of the axes'
   first-form and smaller factors; Kh, the held values'; A1, the first axis's absolute part (one axis's E); and
   AN = sum_a A_a K_(a+1) n_(a+1) ... K_d n_d (several axes') over the axes in the run order that makes it largest
   (A_a / (K_a n_a - 1) decreasing), so it bounds every order the axes run in (a library's rfftn runs its real axis
   first). The path may be real on the last axis only: a real input's (but for irfft and hfft) or the real outputs' */
static int plan_factors(dyad *K, dyad *K2, dyad *Kh, dyad *A1, dyad *AN, const fft_geom *g, const int64_t *pl, size_t len, const plan_consts *c) {
    int64_t w = c->w;
    if (g->d < 0 || g->d > FFT_MAX_DIMS) return EXACTREF_INTERNAL;
    dyad Ka, K2a, Kha, t, As[FFT_MAX_DIMS], Cs[FFT_MAX_DIMS], Gs[FFT_MAX_DIMS];
    int order[FFT_MAX_DIMS];
    dyad *all[] = {&Ka, &K2a, &Kha, &t};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    for (int a = 0; a < g->d; a++) dyad_init(&As[a]), dyad_init(&Cs[a]), dyad_init(&Gs[a]);
    size_t at = 0;
    int rc = dyad_set_si(K, 1, 0);
    if (!rc) rc = dyad_set_si(K2, 1, 0);
    if (!rc) rc = dyad_set_si(Kh, 1, 0);
    if (!rc) rc = dyad_set_si(A1, 0, 0);
    if (!rc) rc = dyad_set_si(AN, 0, 0);
    for (int a = 0; !rc && a < g->d; a++) {
        int last = a == g->d - 1, real_in = last && g->kind != FFT_KIND_REAL && g->parts == 1, real_out = last && g->kind == FFT_KIND_REAL;
        rc = axis_plan(&Ka, &K2a, &Kha, &As[a], pl, len, &at, g->n[a], real_in, real_out, c);
        if (!rc && !(rc = dyad_mul(K, K, &Ka, w, 1)) && !(rc = dyad_mul(K2, K2, &K2a, w, 1))) rc = dyad_mul(Kh, Kh, &Kha, w, 1);
        if (!rc && a == 0) rc = dyad_copy(A1, &As[a]);
        /* Cs = K_a n_a, rounded up, and for the order Gs = Cs - 1, exactly */
        if (!rc && !(rc = dyad_set_si(&t, (int64_t)g->n[a], 0)) && !(rc = dyad_mul(&Cs[a], &Ka, &t, w, 1)) && !(rc = dyad_set_si(&t, -1, 0)))
            rc = dyad_add_exact(&Gs[a], &Cs[a], &t);
    }
    if (!rc && at != len) rc = EXACTREF_INTERNAL;
    /* AN's recurrence AN K_a n_a + A_a over the axes in that order */
    if (!rc) rc = worst_order(order, As, Gs, g->d);
    for (int i = 0; !rc && i < g->d; i++) {
        int a = order[i];
        if (!(rc = dyad_mul(AN, AN, &Cs[a], w, 1))) rc = dyad_add(AN, AN, &As[a], w, 1);
    }
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    for (int a = 0; a < g->d; a++) dyad_free(&As[a]), dyad_free(&Cs[a]), dyad_free(&Gs[a]);
    return rc;
}

/* A block's input entries per range of its sums: the sums M and R are taken over these ranges, each from zero, and
   combined in order, so they are the same however a tolerance is split over threads */
#define FFT_SUM_RANGE 16384

/* The working precision of the tolerance's dyadic arithmetic for compute format F and output format out */
static int64_t tolerance_width(const floatfmt *F, const floatfmt *out) {
    int64_t pF = F->man_bits + 1, po = out->man_bits + 1;
    return 2 * (pF > po ? pF : po) + 64;
}

size_t fft_sum_ranges(const fft_geom *g) {
    size_t reads = 1;
    for (int i = 0; i < g->d; i++) reads *= g->in_len[i];
    return reads > FFT_SUM_RANGE ? (reads + FFT_SUM_RANGE - 1) / FFT_SUM_RANGE : 1;
}

/* Block b's sums over its ranges r0 .. r1 of FFT_SUM_RANGE read entries, into out[0 .. r1 - r0) (their dyadics
   initialized by the caller) (proofs/fft.md, The tolerance): the mass M of the finite input parts (W's for irfft and
   hfft), rounded up; the radii's R, and with flushing the parts below F's 2**emin, rounded up; whether a part is
   non-finite, and whether a radius is unbounded; and with squares (proofs/fft.md, Algorithms) N2, the finite parts'
   squares, and R2, each entry's radius (its parts', and its flushed parts') squared, rounded up */
int fft_tolerance_sums(fft_sums *out, const partfmt *pf, const unsigned char *data, int big_endian, const fft_geom *g, const partfmt *rf,
                       const unsigned char *radii, int radii_big, const floatfmt *F, int flush, const floatfmt *outf, size_t b, size_t r0, size_t r1,
                       int squares) {
    int64_t w = tolerance_width(F, outf);
    block_shape BS;
    block_shape_init(&BS, g->d, g->n);
    size_t reads = 1, dig[FFT_MAX_DIMS], base = geom_base(g, b, 0);
    for (int i = 0; i < g->d; i++) reads *= g->in_len[i];
    value v, rv;
    dyad a, er, sq;
    dyad_init(&v.v);
    dyad_init(&rv.v);
    dyad_init(&a);
    dyad_init(&er);
    dyad_init(&sq);
    int rc = 0;
    for (size_t r = r0; !rc && r < r1; r++) {
        fft_sums *s = &out[r - r0];
        size_t e1 = reads - r * FFT_SUM_RANGE > FFT_SUM_RANGE ? (r + 1) * FFT_SUM_RANGE : reads;
        s->nonfinite = s->unbounded = 0;
        if ((rc = dyad_set_si(&s->M, 0, 0)) || (rc = dyad_set_si(&s->R, 0, 0))) break;
        if (squares && ((rc = dyad_set_si(&s->N2, 0, 0)) || (rc = dyad_set_si(&s->R2, 0, 0)))) break;
        for (size_t e = r * FFT_SUM_RANGE; !rc && e < e1; e++) {
            size_t offset, f;
            geom_entry(g, &BS, g->in_len, g->in_stride, e, &offset, &f);
            if (g->d) block_digits(dig, f, &BS);
            int twice = g->kind == FFT_KIND_REAL && doubled(dig[g->d - 1], BS.n[g->d - 1]);
            if (squares && (rc = dyad_set_si(&er, 0, 0))) break;
            for (int part = 0; !rc && part < g->parts; part++) {
                size_t at = (base + offset) * (size_t)g->parts + (size_t)part;
                if ((rc = part_read(&v, pf, data, at, big_endian))) break;
                if (rf) {
                    if ((rc = part_read(&rv, rf, radii, at, radii_big))) break;
                    if (rv.kind != VALUE_FINITE) s->unbounded = 1;
                    else if (!(rc = dyad_abs(&a, &rv.v)) && !(rc = dyad_shift(&a, twice)) && !(rc = dyad_add(&s->R, &s->R, &a, w, 1)) && squares)
                        rc = dyad_add(&er, &er, &a, w, 1);
                }
                if (rc || v.kind != VALUE_FINITE) {
                    s->nonfinite = s->nonfinite || v.kind != VALUE_FINITE;
                    continue;
                }
                /* W's mass for irfft and hfft: each part times its weight */
                if (!(rc = dyad_abs(&a, &v.v)) && !(rc = dyad_shift(&a, twice))) rc = dyad_add(&s->M, &s->M, &a, w, 1);
                if (!rc && squares && !(rc = dyad_mul(&sq, &a, &a, w, 1))) rc = dyad_add(&s->N2, &s->N2, &sq, w, 1);
                /* with flushing an input below its read threshold may be read as zero */
                if (!rc && flush && v.v.m.n && top_bit(&v.v) < part_flush_emin(pf, F->emin) && !(rc = dyad_add(&s->R, &s->R, &a, w, 1)) && squares)
                    rc = dyad_add(&er, &er, &a, w, 1);
            }
            /* the entry's radius, the sum of its parts' (at least its modulus's), squared */
            if (!rc && squares && !(rc = dyad_mul(&sq, &er, &er, w, 1))) rc = dyad_add(&s->R2, &s->R2, &sq, w, 1);
        }
    }
    dyad_free(&v.v);
    dyad_free(&rv.v);
    dyad_free(&a);
    dyad_free(&er);
    dyad_free(&sq);
    return rc;
}

/* The tolerance's outputs, its references, and the temporaries of widen_parts */
typedef struct {
    unsigned char *tol, *low, *high, *flags;
    const unsigned char *eflags, *emids, *refs;
    size_t size, oparts;
    const floatfmt *out, *f64;
    int rnd, ovf, flush;
    int64_t emin; /* the compute format's, for final_bounds */
    const round_bound *held;
    bigint tb, lb, hb, ref;
    dyad lo, hi, a;
} widen_state;

/* Block b's kept entries o0 .. o1 (slots from block b0's): each part's exact entry widened by E (2 E where weighted), held
   in F (Lemma 1) and rounded to the output (Lemma 3), its flags possible (possible2 where weighted); every flag and no
   bound where a radius is unbounded */
static int widen_parts(widen_state *X, const fft_geom *g, const block_shape *BS, size_t b, size_t b0, size_t o0, size_t o1, const dyad *E,
                       const dyad *E2, int possible, int possible2, int unbounded, int64_t w) {
    size_t obase = geom_base(g, b, 1), oparts = X->oparts, size = X->size;
    int rc = 0;
    for (size_t o = o0; !rc && o < o1; o++) {
        size_t offset, f;
        geom_entry(g, BS, g->out_len, g->out_stride, o, &offset, &f);
        int twice = weighted_output(BS, g->options, f);
        const dyad *Eo = twice ? E2 : E;
        int poss = twice ? possible2 : possible;
        for (size_t part = 0; !rc && part < oparts; part++) {
            /* the output slot, and the reference's in the output array's layout */
            size_t slot = ((b - b0) * (o1 - o0) + o - o0) * oparts + part, at = (obase + offset) * oparts + part;
            entry x;
            int none, flg, unb = 0;
            x.flag = X->eflags[at];
            memcpy(x.mid, X->emids + at * ENTRY_WIDTH, ENTRY_WIDTH);
            if ((rc = bytes_load(&X->ref, X->refs + at * size, size, 0)) || (rc = entry_bounds(&X->lo, &X->hi, &none, &x))) break;
            if (unbounded) {
                rc = final_bounds(&X->tb, &X->lb, &X->hb, &flg, X->out, X->f64, X->rnd, X->ovf, X->flush, X->emin, NULL, NULL, &X->ref, w, FLAG_ANY);
            } else if (none) {
                rc = final_bounds(&X->tb, &X->lb, &X->hb, &flg, X->out, X->f64, X->rnd, X->ovf, X->flush, X->emin, NULL, NULL, &X->ref, w, poss);
            } else {
                if (!(rc = dyad_neg(&X->a, Eo)) && !(rc = dyad_add(&X->lo, &X->lo, &X->a, w, 0)) && !(rc = dyad_add(&X->hi, &X->hi, Eo, w, 1)))
                    rc = lean_ends(&X->lo, &X->hi, &unb, X->held, w);
                if (!rc)
                    rc = final_bounds(&X->tb, &X->lb, &X->hb, &flg, X->out, X->f64, X->rnd, X->ovf, X->flush, X->emin, unb ? NULL : &X->lo, unb ? NULL : &X->hi, &X->ref, w,
                                      poss);
            }
            if (rc) break;
            bytes_store(X->tol + slot * 8, 8, &X->tb);
            bytes_store(X->low + slot * size, size, &X->lb);
            bytes_store(X->high + slot * size, size, &X->hb);
            X->flags[slot] = (unsigned char)flg;
        }
    }
    return rc;
}

/* A plan's absolute part (proofs/fft.md, Algorithms, The bound), rounded up: S A1 + 2 sqrt(2) V eta (2 sqrt(2) taken as
   2.8285) under one axis, before |s|; S (AN + 1.5 d V K eta) under several */
static int plan_absolute(dyad *A, const dyad *K, const dyad *A1, const dyad *AN, const dyad *S, const dyad *eta, size_t V, int d, int64_t w) {
    dyad t, y;
    dyad_init(&t);
    dyad_init(&y);
    int rc;
    if (d <= 1) {
        if (!(rc = dyad_mul(A, S, A1, w, 1)) && !(rc = dyad_set_si(&t, 28285 * (int64_t)V, 0)) && !(rc = dyad_mul(&t, &t, eta, w, 1)) &&
            !(rc = dyad_set_si(&y, 10000, 0)) && !(rc = dyad_div(&t, &t, &y, w, 1)))
            rc = dyad_add(A, A, &t, w, 1);
    } else if (!(rc = dyad_set_si(&t, 3 * (int64_t)d * (int64_t)V, -1)) && !(rc = dyad_mul(&t, &t, eta, w, 1)) && !(rc = dyad_mul(&t, &t, K, w, 1)) &&
               !(rc = dyad_add(A, AN, &t, w, 1))) {
        rc = dyad_mul(A, A, S, w, 1);
    }
    dyad_free(&t);
    dyad_free(&y);
    return rc;
}

/* A block's E under a plan (proofs/fft.md, Algorithms, The bound), and in held a bound on the values it holds,
   Kh (M + R + 2 A), A its absolute part: with nu = sqrt(V N2), nu_R = sqrt(V R2), and F = min(K S (M + R) - M,
   (K2 S - 1) (nu + nu_R) + R), E = |s| (F + S A1 + 2 sqrt(2) V eta) under one axis, |s| F + S AN + 1.5 d V K S eta under
   several, rounded up */
static int plan_bound(dyad *E, dyad *held, const dyad *M, const dyad *R, const dyad *N2, const dyad *R2, const dyad *K, const dyad *K2,
                      const dyad *Kh, const dyad *A1, const dyad *AN, const dyad *S, const dyad *sabs, const dyad *eta, size_t V, int d, int64_t w) {
    dyad a, x, y, t, A, one;
    dyad *all[] = {&a, &x, &y, &t, &A, &one};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int rc = dyad_set_si(&one, 1, 0);
    /* the first form */
    if (!rc && !(rc = dyad_add(&a, M, R, w, 1)) && !(rc = dyad_mul(&x, K, S, w, 1)) && !(rc = dyad_mul(&x, &x, &a, w, 1))) rc = sub_dir(&x, &x, M, w, 1);
    /* the second form, and the smaller */
    if (!rc && !(rc = dyad_set_si(&t, (int64_t)V, 0)) && !(rc = dyad_mul(&y, &t, N2, w, 1)) && !(rc = dyad_sqrt(&y, &y, w, 1)) &&
        !(rc = dyad_mul(&t, &t, R2, w, 1)) && !(rc = dyad_sqrt(&t, &t, w, 1)) && !(rc = dyad_add(&y, &y, &t, w, 1)) &&
        !(rc = dyad_mul(&t, K2, S, w, 1)) && !(rc = sub_dir(&t, &t, &one, w, 1)) && !(rc = dyad_mul(&y, &y, &t, w, 1)) &&
        !(rc = dyad_add(&y, &y, R, w, 1)) && dyad_cmp(&y, &x) < 0)
        rc = dyad_copy(&x, &y);
    /* E = |s| (F + A) under one axis, |s| F + A under several */
    if (!rc) rc = plan_absolute(&A, K, A1, AN, S, eta, V, d, w);
    if (!rc && d <= 1 && !(rc = dyad_add(&t, &x, &A, w, 1))) rc = dyad_mul(E, &t, sabs, w, 1);
    else if (!rc && d > 1 && !(rc = dyad_mul(E, &x, sabs, w, 1))) rc = dyad_add(E, E, &A, w, 1);
    /* held = Kh (M + R + 2 A) */
    if (!rc && !(rc = dyad_copy(&t, &A)) && !(rc = dyad_shift(&t, 1)) && !(rc = dyad_add(&t, &t, &a, w, 1))) rc = dyad_mul(held, Kh, &t, w, 1);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* A plan's error model (proofs/fft.md, Algorithms, The error model), rounded up: |error| <= relative M + absolute before
   the final rounding, M the inputs' mass (W's for real outputs), from the first form with exact inputs: relative =
   |s| (K S - 1), absolute |s| A under one axis and A under several (plan_absolute); for a transform of kind over d axes
   of lengths n, real_in where the last axis's input is real */
int fft_error_model(dyad *relative, dyad *absolute, int d, const size_t *n, int kind, int real_in, int norm, const floatfmt *F, int flush,
                    int64_t ulps_num, int64_t ulps_den, const int64_t *plan, size_t plan_len) {
    if (d < 0 || d > FFT_MAX_DIMS) return EXACTREF_INTERNAL;
    int64_t w = tolerance_width(F, F);
    fft_geom g;
    memset(&g, 0, sizeof g);
    g.d = d, g.kind = kind, g.parts = real_in ? 1 : 2;
    size_t V = 1;
    for (int a = 0; a < d; a++) V *= g.n[a] = n[a];
    dyad K, K2, Kh, A1, AN, S, sabs, eta, eta_tw, one;
    dyad *all[] = {&K, &K2, &Kh, &A1, &AN, &S, &sabs, &eta, &eta_tw, &one};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int rc = scale_constants(&eta_tw, &S, &sabs, &eta, F, flush, ulps_num, ulps_den, norm, V, d, w);
    if (!rc) {
        plan_consts c;
        if (!(rc = plan_consts_init(&c, F->man_bits + 1, &eta, &eta_tw, w))) rc = plan_factors(&K, &K2, &Kh, &A1, &AN, &g, plan, plan_len, &c);
        plan_consts_free(&c);
    }
    if (!rc && !(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_mul(relative, &K, &S, w, 1)) && !(rc = sub_dir(relative, relative, &one, w, 1)))
        rc = dyad_mul(relative, relative, &sabs, w, 1);
    if (!rc && !(rc = plan_absolute(absolute, &K, &A1, &AN, &S, &eta, V, d, w)) && d <= 1) rc = dyad_mul(absolute, absolute, &sabs, w, 1);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* Each kept part's tolerance, finite range, and flags for blocks b0 .. b1 and, in each, kept entries o0 .. o1 (as
   fft_reference_blocks has them; the entries and encodings in the output array's layout), so one large block's parts
   can be split over threads. The block's sums are its ranges' (fft_tolerance_sums) combined in order: given (one
   block's, fft_sum_ranges of them), or taken here (proofs/fft.md, The tolerance; Several axes): the block's mass M
   of finite input parts (W's for irfft and hfft), the radii's R, and E = |s| (K S (M + R) - M + 23 V K S eta) under one
   axis or |s| (K S (M + R) - M) + (46 + 2d) V K S eta under several (a backward's weighted part 2 E, its held values
   doubled; proofs/fft.md, Backward); each part's exact entry widened by E, held in F (Lemma 1) and rounded to the
   output (Lemma 3); a block with a non-finite input part admits every flag, and one with an unbounded radius has no
   bound. With a plan (a named algorithm's), the plan's factors and plan_bound's E, from the sums N2 and R2 too */
int fft_tolerance_blocks(unsigned char *tol, unsigned char *low, unsigned char *high, unsigned char *flags, const partfmt *pf,
                         const unsigned char *data, int big_endian, const fft_geom *g, const partfmt *rf, const unsigned char *radii, int radii_big,
                         int norm, const floatfmt *F, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, size_t size,
                         const floatfmt *f64, int rnd, int ovf, const unsigned char *eflags, const unsigned char *emids, const unsigned char *refs,
                         size_t b0, size_t b1, size_t o0, size_t o1, const fft_sums *given, const int64_t *plan, size_t plan_len) {
    int64_t pF = F->man_bits + 1, w = tolerance_width(F, out);
    block_shape BS;
    block_shape_init(&BS, g->d, g->n);
    size_t V = BS.V, ranges = fft_sum_ranges(g);
    int several = g->d >= 2;
    int64_t cabs = several ? 46 + 2 * (int64_t)g->d : 23;
    dyad K, Kh, S, sabs, eta, eta_tw, theta, M, R, t, u, E, E2, lo, a, K2, A1, AN, N2, R2;
    dyad *all[] = {&K, &Kh, &S, &sabs, &eta, &eta_tw, &theta, &M, &R, &t, &u, &E, &E2, &lo, &a, &K2, &A1, &AN, &N2, &R2};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    round_bound held;
    lean_init(&held);
    widen_state X;
    X.tol = tol, X.low = low, X.high = high, X.flags = flags, X.eflags = eflags, X.emids = emids, X.refs = refs;
    X.size = size, X.oparts = (size_t)g->oparts, X.out = out, X.f64 = f64, X.rnd = rnd, X.ovf = ovf, X.held = &held;
    X.flush = flush, X.emin = F->emin;
    big_init(&X.tb);
    big_init(&X.lb);
    big_init(&X.hb);
    big_init(&X.ref);
    dyad_init(&X.lo);
    dyad_init(&X.hi);
    dyad_init(&X.a);
    fft_sums one;
    dyad_init(&one.M);
    dyad_init(&one.R);
    dyad_init(&one.N2);
    dyad_init(&one.R2);
    round_to rs;
    memset(&rs, 0, sizeof rs);
    rs.active = 1;
    rs.rnd = ROUND_NEAREST_EVEN;
    rs.f = *F;
    rs.ulps_num = 1;
    rs.ulps_den = 2;
    int rc = lean_of(&held, &rs, flush);
    /* eta_tw, S, |s|, eta, K and Kh, and F's overflow threshold */
    if (!rc) rc = scale_constants(&eta_tw, &S, &sabs, &eta, F, flush, ulps_num, ulps_den, norm, V, g->d, w);
    if (!rc && !plan) rc = block_factors(&K, &Kh, g, pF, &eta_tw, w);
    if (!rc) rc = floatfmt_threshold(&theta, NULL, F);
    if (!rc && plan) {
        plan_consts c;
        if (!(rc = plan_consts_init(&c, pF, &eta, &eta_tw, w))) rc = plan_factors(&K, &K2, &Kh, &A1, &AN, g, plan, plan_len, &c);
        plan_consts_free(&c);
    }
    for (size_t b = b0; !rc && b < b1; b++) {
        int nonfinite = 0, unbounded = 0;
        if ((rc = dyad_set_si(&M, 0, 0)) || (rc = dyad_set_si(&R, 0, 0)) || (rc = dyad_set_si(&N2, 0, 0)) || (rc = dyad_set_si(&R2, 0, 0))) break;
        /* the block's sums: its ranges', given or taken here one at a time, combined in order */
        for (size_t r = 0; !rc && r < ranges; r++) {
            const fft_sums *s = given ? &given[r] : &one;
            if (!given) rc = fft_tolerance_sums(&one, pf, data, big_endian, g, rf, radii, radii_big, F, flush, out, b, r, r + 1, plan != NULL);
            if (!rc && !(rc = dyad_add(&M, &M, &s->M, w, 1))) rc = dyad_add(&R, &R, &s->R, w, 1);
            if (!rc && plan && !(rc = dyad_add(&N2, &N2, &s->N2, w, 1))) rc = dyad_add(&R2, &R2, &s->R2, w, 1);
            nonfinite = nonfinite || s->nonfinite;
            unbounded = unbounded || s->unbounded;
        }
        if (rc) break;
        /* whether a held value, at most lo and twice that where weighted, may reach F's overflow threshold; and E */
        int possible = nonfinite ? FLAG_ALL : 0, possible2 = possible;
        if (plan) {
            rc = plan_bound(&E, &lo, &M, &R, &N2, &R2, &K, &K2, &Kh, &A1, &AN, &S, &sabs, &eta, V, g->d, w);
        } else {
            /* u = cabs V eta (cabs = 23 under one axis, 46 + 2d under several); lo = Kh (M + R + u) */
            if (!(rc = dyad_add(&a, &M, &R, w, 1)) && !(rc = dyad_set_si(&u, cabs * (int64_t)V, 0)) && !(rc = dyad_mul(&u, &u, &eta, w, 1)) &&
                !(rc = dyad_add(&t, &a, &u, w, 1)))
                rc = dyad_mul(&lo, &Kh, &t, w, 1);
            if (!several) { /* |s| (K S (M + R + u) - M) */
                if (!rc && !(rc = dyad_mul(&t, &t, &K, w, 1)) && !(rc = dyad_mul(&t, &t, &S, w, 1)) && !(rc = sub_dir(&t, &t, &M, w, 1)))
                    rc = dyad_mul(&E, &t, &sabs, w, 1);
            } else { /* |s| (K S (M + R) - M) + K S u */
                if (!rc && !(rc = dyad_mul(&t, &a, &K, w, 1)) && !(rc = dyad_mul(&t, &t, &S, w, 1)) && !(rc = sub_dir(&t, &t, &M, w, 1)) &&
                    !(rc = dyad_mul(&E, &t, &sabs, w, 1)) && !(rc = dyad_mul(&u, &u, &K, w, 1)) && !(rc = dyad_mul(&u, &u, &S, w, 1)))
                    rc = dyad_add(&E, &E, &u, w, 1);
            }
        }
        if (!rc) {
            if (dyad_cmp(&lo, &theta) >= 0) possible = possible2 = FLAG_ALL;
            if (!(rc = dyad_shift(&lo, 1)) && dyad_cmp(&lo, &theta) >= 0) possible2 = FLAG_ALL;
        }
        if (!rc && !(rc = dyad_copy(&E2, &E))) rc = dyad_shift(&E2, 1);
        if (!rc) rc = widen_parts(&X, g, &BS, b, b0, o0, o1, &E, &E2, possible, possible2, unbounded, w);
    }
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    big_free(&X.tb);
    big_free(&X.lb);
    big_free(&X.hb);
    big_free(&X.ref);
    dyad_free(&X.lo);
    dyad_free(&X.hi);
    dyad_free(&X.a);
    dyad_free(&one.M);
    dyad_free(&one.R);
    dyad_free(&one.N2);
    dyad_free(&one.R2);
    lean_free(&held);
    return rc;
}
