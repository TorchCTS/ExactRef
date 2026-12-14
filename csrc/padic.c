/* padic.c: exact solutions of integer linear systems by p-adic lifting (Dixon), verified (proofs/cholesky.md, The
   p-adic solve).

   For an integer N x N matrix M and integer right-hand sides b (N x K): an LU of M modulo a prime p just below 2**62
   (a prime dividing det M is replaced by the next), the p-adic digits of M^-1 b lifted with exact integer residuals
   r <- (r - M x) / p, s digits once p**s > 2**(nb + db + 1) for Hadamard bounds 2**db >= |det M| and 2**nb >= every
   Cramer numerator, then each column's rational y = num / den reconstructed (one denominator a column, found by
   extended Euclid and extended only where a component needs it) and verified exactly: M num = den b. A failed check
   lifts further, to four times the digits (it cannot fail with valid bounds), then reports EXACTREF_DOMAIN: no
   unverified value is ever returned. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"
#include "words.h"

/* ------------------------------------------------------------------ words modulo p */

static uint64_t mulmod(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t hi, r;
    uint64_t lo = word_mul(&hi, a, b);
    word_div(&r, hi, lo, p);
    return r;
}

static uint64_t powmod(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1;
    for (; e; e >>= 1) {
        if (e & 1) r = mulmod(r, a, p);
        a = mulmod(a, a, p);
    }
    return r;
}

/* Miller-Rabin with the bases that decide every n below 2**64 */
static int is_prime(uint64_t n) {
    static const uint64_t bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    if (n < 2) return 0;
    for (size_t i = 0; i < sizeof bases / sizeof *bases; i++)
        if (n % bases[i] == 0) return n == bases[i];
    uint64_t d = n - 1;
    int s = 0;
    while (!(d & 1)) d >>= 1, s++;
    for (size_t i = 0; i < sizeof bases / sizeof *bases; i++) {
        uint64_t x = powmod(bases[i], d, n);
        if (x == 1 || x == n - 1) continue;
        int composite = 1;
        for (int r = 1; r < s && composite; r++) {
            x = mulmod(x, x, n);
            if (x == n - 1) composite = 0;
        }
        if (composite) return 0;
    }
    return 1;
}

/* the largest prime below `below` */
static uint64_t prime_below(uint64_t below) {
    uint64_t n = (below - 1) | 1;
    while (!is_prime(n)) n -= 2;
    return n;
}

/* |a| mod p, then negated modulo p for a negative a */
static uint64_t big_modp(const bigint *a, uint64_t p) {
    uint64_t r = 0;
    for (size_t i = a->n; i-- > 0;) word_div(&r, r, a->w[i], p);
    return a->neg && r ? p - r : r;
}

/* ------------------------------------------------------------------ two's-complement accumulators of R words */

static void tc_of_big(uint64_t *acc, size_t R, const bigint *a) {
    memset(acc, 0, R * sizeof *acc);
    for (size_t i = 0; i < a->n && i < R; i++) acc[i] = a->w[i];
    if (a->neg) {
        uint64_t c = 1;
        for (size_t i = 0; i < R; i++) {
            uint64_t v = ~acc[i] + c;
            c = c && v == 0;
            acc[i] = v;
        }
    }
}

static int tc_negative(const uint64_t *acc, size_t R) { return (int)(acc[R - 1] >> 63); }

static void tc_negate(uint64_t *acc, size_t R) {
    uint64_t c = 1;
    for (size_t i = 0; i < R; i++) {
        uint64_t v = ~acc[i] + c;
        c = c && v == 0;
        acc[i] = v;
    }
}

/* acc -= s * mag * x (s = +1, or -1 for a negative entry): mag W words, x one word */
static void tc_submul(uint64_t *acc, size_t R, const uint64_t *mag, size_t W, uint64_t x, int neg) {
    uint64_t carry = 0, borrow = 0;
    size_t i = 0;
    for (; i < W; i++) {
        uint64_t hi, lo = word_mul(&hi, mag[i], x);
        lo += carry;
        hi += lo < carry;
        carry = hi;
        if (neg) {
            uint64_t v = acc[i] + lo, c1 = v < lo;
            v += borrow;
            c1 += v < borrow;
            acc[i] = v;
            borrow = c1;
        } else {
            uint64_t v = acc[i] - lo, b1 = acc[i] < lo;
            uint64_t w = v - borrow;
            b1 += v < borrow;
            acc[i] = w;
            borrow = b1;
        }
    }
    /* the product's top word, then the carry or borrow through */
    for (; i < R; i++) {
        uint64_t t = carry;
        carry = 0;
        if (neg) {
            uint64_t v = acc[i] + t, c1 = v < t;
            v += borrow;
            c1 += v < borrow;
            acc[i] = v;
            borrow = c1;
        } else {
            uint64_t v = acc[i] - t, b1 = acc[i] < t;
            uint64_t w = v - borrow;
            b1 += v < borrow;
            acc[i] = w;
            borrow = b1;
        }
        if (!t && !borrow) break;
    }
}

/* acc / p, exactly (the caller knows p divides it) */
static void tc_divp(uint64_t *acc, size_t R, uint64_t p) {
    int neg = tc_negative(acc, R);
    if (neg) tc_negate(acc, R);
    uint64_t r = 0;
    for (size_t i = R; i-- > 0;) acc[i] = word_div(&r, r, acc[i], p);
    if (neg) tc_negate(acc, R);
}

static uint64_t tc_modp(const uint64_t *acc, size_t R, uint64_t p, uint64_t *tmp) {
    memcpy(tmp, acc, R * sizeof *tmp);
    int neg = tc_negative(tmp, R);
    if (neg) tc_negate(tmp, R);
    uint64_t r = 0;
    for (size_t i = R; i-- > 0;) word_div(&r, r, tmp[i], p);
    return neg && r ? p - r : r;
}

/* ------------------------------------------------------------------ LU modulo p */

/* LU of the N x N matrix a (in place) with row pivoting perm; 0 where a is singular modulo p */
static int lu_modp(uint64_t *a, size_t *perm, size_t N, uint64_t p) {
    for (size_t i = 0; i < N; i++) perm[i] = i;
    for (size_t k = 0; k < N; k++) {
        size_t piv = k;
        while (piv < N && !a[piv * N + k]) piv++;
        if (piv == N) return 0;
        if (piv != k) {
            for (size_t j = 0; j < N; j++) {
                uint64_t t = a[k * N + j];
                a[k * N + j] = a[piv * N + j];
                a[piv * N + j] = t;
            }
            size_t t = perm[k];
            perm[k] = perm[piv];
            perm[piv] = t;
        }
        uint64_t inv = powmod(a[k * N + k], p - 2, p);
        for (size_t i = k + 1; i < N; i++) {
            if (!a[i * N + k]) continue;
            uint64_t f = mulmod(a[i * N + k], inv, p);
            a[i * N + k] = f;
            for (size_t j = k + 1; j < N; j++) {
                if (!a[k * N + j]) continue;
                uint64_t t = mulmod(f, a[k * N + j], p);
                a[i * N + j] = a[i * N + j] >= t ? a[i * N + j] - t : a[i * N + j] + (p - t);
            }
        }
    }
    return 1;
}

/* x = M^-1 r modulo p from the LU; r is overwritten */
static void lu_solve(uint64_t *x, const uint64_t *a, const size_t *perm, uint64_t *r, size_t N, uint64_t p) {
    for (size_t i = 0; i < N; i++) x[i] = r[perm[i]];
    for (size_t i = 0; i < N; i++)
        for (size_t j = 0; j < i; j++) {
            if (!a[i * N + j] || !x[j]) continue;
            uint64_t t = mulmod(a[i * N + j], x[j], p);
            x[i] = x[i] >= t ? x[i] - t : x[i] + (p - t);
        }
    for (size_t i = N; i-- > 0;) {
        for (size_t j = i + 1; j < N; j++) {
            if (!a[i * N + j] || !x[j]) continue;
            uint64_t t = mulmod(a[i * N + j], x[j], p);
            x[i] = x[i] >= t ? x[i] - t : x[i] + (p - t);
        }
        x[i] = mulmod(x[i], powmod(a[i * N + i], p - 2, p), p);
    }
}

/* ------------------------------------------------------------------ bigints */

/* ceil(log2 sqrt(s)) for s >= 0: half its bits, up */
static int64_t half_bits(const bigint *s) { return (big_bits(s) + 1) / 2; }

/* r = a mod m, 0 <= r < m, for a >= 0 */
static int mod_pos(bigint *r, const bigint *a, const bigint *m, bigint *q, bigint *t) {
    int exact;
    int rc = big_divmod(q, &exact, a, m);
    if (!rc) rc = big_mul(t, q, m);
    if (!rc) t->neg = t->n ? 1 : 0;
    if (!rc) rc = big_add(r, a, t);
    return rc;
}

/* n / d = u modulo m with |n| < 2**nb and 0 < d < 2**db, by extended Euclid; *found = 0 where none */
static int reconstruct(bigint *n, bigint *d, int *found, const bigint *u, const bigint *m, int64_t nb, int64_t db) {
    bigint r0, r1, t0, t1, q, x, y;
    bigint *all[] = {&r0, &r1, &t0, &t1, &q, &x, &y};
    for (size_t a = 0; a < 7; a++) big_init(all[a]);
    int rc = big_copy(&r0, m);
    if (!rc) rc = big_copy(&r1, u);
    if (!rc) rc = big_set_si(&t0, 0);
    if (!rc) rc = big_set_si(&t1, 1);
    *found = 0;
    while (!rc && big_bits(&r1) >= nb + 1) {
        int exact;
        /* q = r0 / r1; (r0, r1) = (r1, r0 - q r1); (t0, t1) = (t1, t0 - q t1) */
        if ((rc = big_divmod(&q, &exact, &r0, &r1)) || (rc = big_mul(&x, &q, &r1))) break;
        x.neg = x.n ? 1 : 0;
        if ((rc = big_add(&x, &r0, &x)) || (rc = big_copy(&r0, &r1)) || (rc = big_copy(&r1, &x))) break;
        if ((rc = big_mul(&y, &q, &t1))) break;
        y.neg = y.n ? !y.neg : 0;
        if ((rc = big_add(&y, &t0, &y)) || (rc = big_copy(&t0, &t1)) || (rc = big_copy(&t1, &y))) break;
    }
    if (!rc && t1.n && big_bits(&t1) <= db) {
        if (!(rc = big_copy(n, &r1)) && !(rc = big_copy(d, &t1))) {
            if (d->neg) {
                d->neg = 0;
                n->neg = n->n ? !n->neg : 0;
            }
            *found = 1;
        }
    }
    for (size_t a = 0; a < 7; a++) big_free(all[a]);
    return rc;
}

/* ------------------------------------------------------------------ the solve */

/* num (N x K) and den (K): M y = b with y = num / den per column, verified; *singular where M is singular (det M = 0
   modulo every prime tried, 16 of them: a nonzero det below 2**(62 * 16) would need one to divide it; the callers
   solve with blocks they have proven nonsingular). */
int padic_solve(bigint *num, bigint *den, int *singular, const bigint *M, const bigint *b, size_t N, size_t K) {
    *singular = 0;
    if (!N || !K) {
        for (size_t c = 0; c < K; c++) big_set_si(&den[c], 1);
        return 0;
    }
    int rc = 0;
    /* Hadamard bounds: 2**db >= prod ||col_j||, 2**nb >= prod max(||col_j||, ||b_c||) */
    int64_t db = 0, nb = 0, wbits = 0, bbits = 0;
    bigint s, t, q, u;
    bigint *bs[] = {&s, &t, &q, &u};
    for (size_t a = 0; a < 4; a++) big_init(bs[a]);
    int64_t bh = 0;
    for (size_t c = 0; !rc && c < K; c++) {
        if ((rc = big_set_si(&s, 0))) break;
        for (size_t i = 0; !rc && i < N; i++) {
            const bigint *v = &b[i * K + c];
            if (big_bits(v) > bbits) bbits = big_bits(v);
            if (!(rc = big_mul(&t, v, v))) rc = big_add(&s, &s, &t);
        }
        if (half_bits(&s) > bh) bh = half_bits(&s);
    }
    for (size_t j = 0; !rc && j < N; j++) {
        if ((rc = big_set_si(&s, 0))) break;
        for (size_t i = 0; !rc && i < N; i++) {
            const bigint *v = &M[i * N + j];
            if (big_bits(v) > wbits) wbits = big_bits(v);
            if (!(rc = big_mul(&t, v, v))) rc = big_add(&s, &s, &t);
        }
        int64_t h = half_bits(&s);
        db += h;
        nb += h > bh ? h : bh;
    }
    size_t W = (size_t)(wbits + 63) / 64;
    if (!W) W = 1;
    /* residuals stay within max(|b|, 2 N |M|): their words, with the step's product and a sign */
    int64_t nbits = 1;
    while (((size_t)1 << nbits) < N && nbits < 63) nbits++;
    int64_t rb = (bbits > wbits + nbits + 1 ? bbits : wbits + nbits + 1) + 64 + 2;
    size_t R = (size_t)(rb + 63) / 64 + 1;
    uint64_t *mag = calloc(N * N * W + 1, sizeof *mag), *a = malloc(N * N * sizeof *a + 8), *res = calloc(N * K * R + 1, sizeof *res),
             *tmp = malloc(R * sizeof *tmp + 8), *rm = malloc(N * sizeof *rm + 8), *x = malloc(N * sizeof *x + 8);
    unsigned char *negs = calloc(N * N + 1, 1);
    size_t *perm = malloc(N * sizeof *perm + 8);
    uint64_t *digits = NULL;
    if (!rc && (!mag || !a || !res || !tmp || !rm || !x || !negs || !perm)) rc = EXACTREF_NOMEM;
    for (size_t e = 0; !rc && e < N * N; e++) {
        for (size_t w = 0; w < M[e].n; w++) mag[e * W + w] = M[e].w[w];
        negs[e] = M[e].neg != 0;
    }
    /* the prime: M's LU modulo it */
    uint64_t p = (uint64_t)1 << 62;
    int ok = 0;
    for (int tries = 0; !rc && !ok && tries < 16; tries++) {
        p = prime_below(p);
        for (size_t e = 0; e < N * N; e++) a[e] = big_modp(&M[e], p);
        ok = lu_modp(a, perm, N, p);
    }
    if (!rc && !ok) *singular = 1;
    /* steps: p**steps > 2**(nb + db + 1), p > 2**61 */
    size_t steps = (size_t)((nb + db + 1) / 61 + 1), have = 0, cap = 4 * steps;
    for (size_t e = 0; !rc && ok && e < N * K; e++) tc_of_big(&res[e * R], R, &b[e]);
    bigint P, X, T, dn, nn;
    bigint *bb[] = {&P, &X, &T, &dn, &nn};
    for (size_t z = 0; z < 5; z++) big_init(bb[z]);
    int verified = 0;
    while (!rc && ok && !verified) {
        uint64_t *nd = realloc(digits, (steps * N * K + 1) * sizeof *digits);
        if (!nd) {
            rc = EXACTREF_NOMEM;
            break;
        }
        digits = nd;
        /* lift digits have .. steps - 1 */
        for (size_t st = have; st < steps; st++)
            for (size_t c = 0; c < K; c++) {
                for (size_t i = 0; i < N; i++) rm[i] = tc_modp(&res[(i * K + c) * R], R, p, tmp);
                lu_solve(x, a, perm, rm, N, p);
                for (size_t i = 0; i < N; i++) {
                    uint64_t *acc = &res[(i * K + c) * R];
                    for (size_t j = 0; j < N; j++)
                        if (x[j]) tc_submul(acc, R, &mag[(i * N + j) * W], W, x[j], negs[i * N + j]);
                    tc_divp(acc, R, p);
                }
                for (size_t j = 0; j < N; j++) digits[(st * K + c) * N + j] = x[j];
            }
        have = steps;
        /* P = p**steps */
        if ((rc = big_set_word(&P, 1, 0))) break;
        if ((rc = big_set_word(&T, p, 0))) break;
        for (size_t st = 0; !rc && st < steps; st++) rc = big_mul(&P, &P, &T);
        verified = 1;
        for (size_t c = 0; !rc && verified && c < K; c++) {
            int have_den = 0;
            for (size_t j = 0; !rc && verified && j < N; j++) {
                /* X = sum digits p**st, by Horner from the top */
                if ((rc = big_set_si(&X, 0))) break;
                for (size_t st = steps; !rc && st-- > 0;) {
                    if ((rc = big_set_word(&T, p, 0)) || (rc = big_mul(&X, &X, &T)) || (rc = big_set_word(&T, digits[(st * K + c) * N + j], 0))) break;
                    rc = big_add(&X, &X, &T);
                }
                if (rc) break;
                bigint *nj = &num[j * K + c];
                if (have_den) {
                    /* den X modulo P, symmetric: num_j where it is small */
                    if ((rc = big_mul(&T, &den[c], &X)) || (rc = mod_pos(&X, &T, &P, &q, &u))) break;
                    /* X in [0, P); its symmetric residue in T */
                    if ((rc = big_copy(&T, &X))) break;
                    if ((rc = big_shl(&u, &X, 1))) break;
                    if (big_cmp_mag(&u, &P) > 0) {
                        if (!(rc = big_copy(&u, &P))) {
                            u.neg = 1;
                            rc = big_add(&T, &X, &u);
                        }
                        if (rc) break;
                    }
                    if (big_bits(&T) <= nb) {
                        rc = big_copy(nj, &T);
                        continue;
                    }
                }
                int found = 0;
                if ((rc = reconstruct(&nn, &dn, &found, &X, &P, nb, db))) break;
                if (!found) {
                    verified = 0;
                    break;
                }
                if (!have_den) {
                    if (!(rc = big_copy(&den[c], &dn))) rc = big_copy(nj, &nn);
                    have_den = 1;
                } else {
                    /* the denominator grows by dn: the earlier numerators with it */
                    for (size_t i = 0; !rc && i < j; i++) rc = big_mul(&num[i * K + c], &num[i * K + c], &dn);
                    if (!rc) rc = big_mul(&den[c], &den[c], &dn);
                    if (!rc) rc = big_copy(nj, &nn);
                }
            }
            /* M num = den b, exactly */
            for (size_t i = 0; !rc && verified && i < N; i++) {
                if ((rc = big_mul(&s, &den[c], &b[i * K + c]))) break;
                s.neg = s.n ? !s.neg : 0;
                for (size_t j = 0; !rc && j < N; j++)
                    if (M[i * N + j].n && num[j * K + c].n && !(rc = big_mul(&t, &M[i * N + j], &num[j * K + c]))) rc = big_add(&s, &s, &t);
                if (!rc && s.n) verified = 0;
            }
        }
        if (!rc && !verified) {
            if (steps >= cap) rc = EXACTREF_DOMAIN;
            steps *= 2;
        }
    }
    for (size_t z = 0; z < 5; z++) big_free(bb[z]);
    for (size_t z = 0; z < 4; z++) big_free(bs[z]);
    free(mag);
    free(a);
    free(res);
    free(tmp);
    free(rm);
    free(x);
    free(negs);
    free(perm);
    free(digits);
    return rc;
}
