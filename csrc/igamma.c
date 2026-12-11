/* igamma.c: the regularized incomplete gamma functions P(a, x) and Q(a, x) = 1 - P(a, x), and P's derivative in x
   (foundations.md, Lemma I; proofs/regularized_gamma.md). Every enclosure is strict and signed; values beyond
   2**LIMIT or below 2**-LIMIT in magnitude are reported as such (*far), as the kernel stores them by their out-of-range
   marks. Interval arithmetic rounds outward. */
#include <stdlib.h>

#include "exactref.h"

#define IG_WORK ((int64_t)1 << 22) /* the work cap: terms, head terms, and recurrence steps (the plan's Choice 5) */
#define IG_FRACTION 49             /* Q by Legendre's continued fraction from x = 49 (with x >= a + 1) */
#define IG_FAR 726818              /* above LIMIT ln 2 = 726817.48: e**IG_FAR > 2**LIMIT */
#define IG_TEMME_FROM 16            /* Temme's expansion is weighed against the series and the recurrence from a = 2**16 */
#define IG_TEMME_BASE 200           /* its cost, in series terms: IG_TEMME_BASE + IG_TEMME_SQUARE N**2 for N terms */
#define IG_TEMME_SQUARE 5
#define IG_STEP_SHARE 2             /* the recurrence's steps per series term of cost */

static int64_t temme_cost(const dyad *a, int64_t p);

/* x is an integer */
static int whole(const dyad *x) {
    if (!x->m.n || x->e >= 0) return 1;
    return big_trailing(&x->m) >= -x->e;
}

/* *k = floor(x) for |x| < 2**62 (callers check the size first) */
static int floor_of(int64_t *k, const dyad *x) {
    bigint f;
    big_init(&f);
    int rc = dyad_to_fixed(&f, x, 0, 0);
    if (!rc && (f.n > 1 || (f.n && f.w[0] >> 62))) rc = EXACTREF_OVERFLOW;
    if (!rc) *k = !f.n ? 0 : f.neg ? -(int64_t)f.w[0] : (int64_t)f.w[0];
    big_free(&f);
    return rc;
}

/* the integer part of |x| is odd: its bit of weight 1 */
static int floor_odd(const dyad *x) {
    if (!x->m.n || x->e > 0) return 0;
    return x->e == 0 ? (int)(x->m.w[0] & 1) : big_bit(&x->m, -x->e);
}

/* |x| >= 2**k */
static int at_least_pow2(const dyad *x, int64_t k) { return x->m.n && top_bit(x) >= k; }

/* Gamma(a) < 0, for a that is not an integer <= 0: a < 0 with floor(-a) even (-a's integer part, as a is not one) */
static int gamma_negative(const dyad *a) {
    if (dyad_sign(a) > 0) return 0;
    return !floor_odd(a);
}

/* [lo, hi] = log(y) for a dyadic y > 0, at w bits (exact 0 at 1) */
static int ivl_log(ivl *r, const dyad *y, int64_t w) {
    int rc = log_end(&r->lo, y, w, 0);
    return rc ? rc : log_end(&r->hi, y, w, 1);
}

/* [lo, hi] = log Gamma(a) (Lemma G), the signed log of |Gamma(a)| */
static int ivl_lgamma(ivl *r, const dyad *a, int64_t w) { return lgamma_bounds(&r->lo, &r->hi, a, w); }

/* [lo, hi] = exp([L]) at w bits, for |L| below IG_FAR */
static int ivl_exp(ivl *r, const ivl *L, int64_t w) {
    int rc = exp_end(&r->lo, &L->lo, w, 0);
    return rc ? rc : exp_end(&r->hi, &L->hi, w, 1);
}

/* where [L] = log |v| puts |v| beyond 2**LIMIT (*far = 1) or below 2**-LIMIT (*far = 2), or neither for sure (0); *straddle
   where it crosses one of those bounds (refine) */
static void far_of(int *far, int *straddle, const ivl *L) {
    dyad t;
    dyad_init(&t);
    *far = 0;
    *straddle = 0;
    if (!dyad_set_si(&t, IG_FAR, 0)) {
        if (dyad_cmp(&L->lo, &t) > 0) *far = 1;
        else if (dyad_cmp(&L->hi, &t) > 0) *straddle = 1;
    }
    if (!*far && !dyad_set_si(&t, -IG_FAR, 0)) {
        if (dyad_cmp(&L->hi, &t) < 0) *far = 2;
        else if (dyad_cmp(&L->lo, &t) < 0) *straddle = 1;
    }
    dyad_free(&t);
}

/* kl < K < kh: Legendre's continued fraction (DLMF 8.9.2) for Gamma(b, x) = e**(-x) x**b K, 0 < b < 1, x > 0:
   K = 1 / (x + (1 - b) / (1 + 1 / (x + (2 - b) / (1 + 2 / (x + ...))))), partial numerators 1, 1 - b, 1, 2 - b, 2, ...
   (a_(2m) = m - b, a_(2m+1) = m from m = 1, a_1 = 1) and denominators x, 1, x, 1, ..., all positive: the value lies
   strictly between consecutive convergents, which are exact (A_n = b_n A_(n-1) + a_n A_(n-2)). Stopped once
   |K_n - K_(n-1)| = prod a_i / (B_n B_(n-1)) <= 2**-(p + 6) K_n; each step counts against *work. */
static int legendre_k(dyad *kl, dyad *kh, const dyad *b, const dyad *x, int64_t p, int64_t *work) {
    int64_t w = p + 16;
    dyad Ap, A, Bp, B, An, Bn, an, bn, prod, t, rhs, one, k_lo[2], k_hi[2];
    dyad *ds[] = {&Ap, &A, &Bp, &B, &An, &Bn, &an, &bn, &prod, &t, &rhs, &one, &k_lo[0], &k_lo[1], &k_hi[0], &k_hi[1]};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = dyad_set_si(&Ap, 1, 0), done = 0;
    if (!rc) rc = dyad_set_si(&A, 0, 0);
    if (!rc) rc = dyad_set_si(&Bp, 0, 0);
    if (!rc) rc = dyad_set_si(&B, 1, 0);
    if (!rc) rc = dyad_set_si(&prod, 1, 0);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    for (int64_t n = 1; !rc && !done; n++) {
        if (++*work > IG_WORK) {
            rc = EXACTREF_UNDECIDED;
            break;
        }
        /* a_n and b_n */
        if (n == 1) {
            rc = dyad_set_si(&an, 1, 0);
        } else if (n % 2 == 0) {
            if (!(rc = dyad_set_si(&t, n / 2, 0)) && !(rc = dyad_neg(&an, b))) rc = dyad_add_exact(&an, &an, &t);
        } else {
            rc = dyad_set_si(&an, (n - 1) / 2, 0);
        }
        if (!rc) rc = dyad_copy(&bn, n % 2 ? x : &one);
        if (rc) break;
        if ((rc = dyad_mul_exact(&An, &bn, &A)) || (rc = dyad_mul_exact(&t, &an, &Ap)) || (rc = dyad_add_exact(&An, &An, &t))) break;
        if ((rc = dyad_mul_exact(&Bn, &bn, &B)) || (rc = dyad_mul_exact(&t, &an, &Bp)) || (rc = dyad_add_exact(&Bn, &Bn, &t))) break;
        if ((rc = dyad_mul_exact(&prod, &prod, &an))) break;
        if (n >= 2) {
            /* prod a_i <= 2**-(p + 6) A_n B_(n-1) */
            if ((rc = dyad_mul_exact(&rhs, &An, &B)) || (rc = dyad_shift(&rhs, -(p + 6)))) break;
            done = dyad_cmp(&prod, &rhs) <= 0;
        }
        if ((rc = dyad_copy(&Ap, &A)) || (rc = dyad_copy(&A, &An)) || (rc = dyad_copy(&Bp, &B)) || (rc = dyad_copy(&B, &Bn))) break;
    }
    if (!rc && !(rc = dyad_div(&k_lo[0], &Ap, &Bp, w, 0)) && !(rc = dyad_div(&k_hi[0], &Ap, &Bp, w, 1)) && !(rc = dyad_div(&k_lo[1], &A, &B, w, 0)))
        rc = dyad_div(&k_hi[1], &A, &B, w, 1);
    if (!rc) rc = dyad_copy(kl, dyad_cmp(&k_lo[0], &k_lo[1]) < 0 ? &k_lo[0] : &k_lo[1]);
    if (!rc) rc = dyad_copy(kh, dyad_cmp(&k_hi[0], &k_hi[1]) > 0 ? &k_hi[0] : &k_hi[1]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* *over where the positive series below surely passes the work cap, before any term (Lemma I, 2). For x < c + 1 every
   ratio x / (c + k) is below 1, so S_k <= k + 1; with N the terms the cap leaves, t_k >= t_N >= e**(-(N (c - x) +
   N (N + 1) / 2) / x) for k <= N (log u <= u - 1 at u = (c + j) / x), and r / (1 - r) >= x / (c + N + 1 - x). The tail
   test then fails at every k <= N when N (c - x + (N + 1) / 2) / x < log(x / (c + N + 1 - x)) + (p + 6) log 2 -
   log(N + 1), checked with 11/16 < log 2 and log(N + 1) < 16. For x >= c + 1 (x < 49 there) no check is made. */
static int too_many_terms(int *over, const dyad *c, const dyad *x, int64_t p, int64_t left, int64_t w) {
    dyad n, t, u, lhs, rhs;
    dyad *ds[] = {&n, &t, &u, &lhs, &rhs};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    *over = 0;
    int rc = dyad_set_si(&n, left, 0);
    /* t = c + N - x, positive for x < c + 1 */
    if (!rc && !(rc = dyad_add_exact(&t, c, &n)) && !(rc = dyad_neg(&u, x))) rc = dyad_add_exact(&t, &t, &u);
    if (!rc && left >= 1 && !(rc = dyad_set_si(&u, 1, 0)) && !(rc = dyad_add_exact(&u, &t, &u)) && dyad_cmp(&u, &n) > 0) {
        /* lhs >= N (c - x + (N + 1) / 2) / x, from t = c + N - x less (N - 1) / 2; rhs <= log(x / (c + N + 1 - x)) +
           (11/16) (p + 6) - 16, u = c + N + 1 - x */
        if (!(rc = dyad_set_si(&lhs, 1 - left, -1)) && !(rc = dyad_add_exact(&lhs, &t, &lhs)) && !(rc = dyad_mul_exact(&lhs, &n, &lhs)) &&
            !(rc = dyad_div(&lhs, &lhs, x, w, 1)) && !(rc = dyad_div(&rhs, x, &u, w, 0)) &&
            !(rc = log_end(&rhs, &rhs, w, 0)) && !(rc = dyad_set_si(&t, 11 * (p + 6) - 256, -4)) && !(rc = dyad_add(&rhs, &rhs, &t, w, 0)))
            *over = dyad_cmp(&lhs, &rhs) < 0;
    }
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* S = sum over k >= 0 of t_k, t_0 = 1, t_k = t_(k-1) x / (c + k), for x > 0 and c > -1 (so c + k > 0 from k = 1): positive
   terms, which fall once c + k > x. Summed in intervals at w bits through the first k with c + k + 1 > x and
   t_k r / (1 - r) <= 2**-(p + 6) S_k, r = x / (c + k + 1) (each later ratio is smaller, so that bounds the tail
   strictly); S lies strictly in [S_k, S_k + t_k r / (1 - r)]. */
static int positive_series(ivl *S, const dyad *c, const dyad *x, int64_t p, int64_t w, int64_t *work) {
    int over = 0, early = too_many_terms(&over, c, x, p, IG_WORK - *work, w);
    if (early || over) return early ? early : EXACTREF_UNDECIDED;
    ivl t, ck, xi;
    ivl_init(&t);
    ivl_init(&ck);
    ivl_init(&xi);
    dyad d, r, one, om, tail, bound;
    dyad *ds[] = {&d, &r, &one, &om, &tail, &bound};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = ivl_point(&t, &one);
    if (!rc) rc = ivl_point(S, &one);
    if (!rc) rc = ivl_point(&xi, x);
    for (int64_t k = 1; !rc; k++) {
        if (++*work > IG_WORK) {
            rc = EXACTREF_UNDECIDED;
            break;
        }
        /* t_k = t_(k-1) x / (c + k) */
        if ((rc = dyad_set_si(&d, k, 0)) || (rc = dyad_add_exact(&d, &d, c)) || (rc = ivl_point(&ck, &d)) || (rc = ivl_mul(&t, &t, &xi, w)) ||
            (rc = ivl_div(&t, &t, &ck, w)) || (rc = ivl_add(S, S, &t, w)))
            break;
        /* the tail past k, once c + k + 1 > x */
        if ((rc = dyad_add_exact(&d, &d, &one))) break;
        if (dyad_cmp(&d, x) <= 0) continue;
        if ((rc = dyad_div(&r, x, &d, w, 1)) || (rc = dyad_neg(&om, &r)) || (rc = dyad_add(&om, &one, &om, w, 0))) break;
        if (dyad_sign(&om) <= 0) continue;
        if ((rc = dyad_mul(&tail, &t.hi, &r, w, 1)) || (rc = dyad_div(&tail, &tail, &om, w, 1))) break;
        if ((rc = dyad_copy(&bound, &S->lo)) || (rc = dyad_shift(&bound, -(p + 6)))) break;
        if (dyad_cmp(&tail, &bound) <= 0) {
            rc = dyad_add(&S->hi, &S->hi, &tail, w, 1);
            break;
        }
    }
    ivl_free(&t);
    ivl_free(&ck);
    ivl_free(&xi);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* [r] = 1 - [v] */
static int one_minus(ivl *r, const ivl *v, int64_t w) {
    dyad one;
    dyad_init(&one);
    ivl o;
    ivl_init(&o);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = ivl_point(&o, &one);
    if (!rc) rc = ivl_sub(r, &o, v, w);
    dyad_free(&one);
    ivl_free(&o);
    return rc;
}

/* [r] = s exp([L]) [m], s = -1 if neg: a signed magnitude from its logarithm and a positive factor */
static int signed_exp(ivl *r, const ivl *L, const ivl *m, int neg, int64_t w) {
    ivl e;
    ivl_init(&e);
    int rc = ivl_exp(&e, L, w);
    if (!rc) rc = m ? ivl_mul(r, &e, m, w) : ivl_copy(r, &e);
    if (!rc && neg) {
        dyad t;
        dyad_init(&t);
        if (!(rc = dyad_neg(&t, &r->hi)) && !(rc = dyad_neg(&r->hi, &r->lo))) rc = dyad_copy(&r->lo, &t);
        dyad_free(&t);
    }
    ivl_free(&e);
    return rc;
}

/* [r] = s exp([L]) [m] as signed_exp gives it, for a positive factor [m] (or 1) that holds a final value, unless
   [L] + log [m], the value's logarithm, lies wholly beyond IG_FAR or below -IG_FAR: then *far = 1 or 2 and r is unset.
   The exponential is not formed there, as its exponent may pass every dyad's (|L| above about 3.2e18). */
static int far_exp(ivl *r, int *far, const ivl *L, const ivl *m, int neg, int64_t w) {
    int straddle = 0, rc = 0;
    ivl T, lm;
    ivl_init(&T);
    ivl_init(&lm);
    *far = 0;
    if (!m) {
        rc = ivl_copy(&T, L);
    } else if (dyad_sign(&m->lo) > 0 && !(rc = log_end(&lm.lo, &m->lo, w, 0)) && !(rc = log_end(&lm.hi, &m->hi, w, 1))) {
        rc = ivl_add(&T, L, &lm, w);
    } else if (!rc) {
        /* a factor not apart from 0: no far test, the exponential as it is */
        straddle = 1;
    }
    if (!rc && !straddle) far_of(far, &straddle, &T);
    if (!rc && !*far) rc = signed_exp(r, L, m, neg, w);
    ivl_free(&T);
    ivl_free(&lm);
    return rc;
}

/* [r] = [1 - 2**-(p + 8), 1] (below) or [1, 1 + 2**-(p + 8)]: a value within 2**-LIMIT of 1 on that side, other than 1
   (p + 8 < LIMIT), so strictly inside */
static int near_one(ivl *r, int below, int64_t p) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_set_si(&t, below ? -1 : 1, -(p + 8));
    if (!rc) rc = dyad_set_si(below ? &r->hi : &r->lo, 1, 0);
    if (!rc) rc = dyad_set_si(below ? &r->lo : &r->hi, 1, 0);
    if (!rc) rc = dyad_add_exact(below ? &r->lo : &r->hi, below ? &r->lo : &r->hi, &t);
    dyad_free(&t);
    return rc;
}

/* The working precision: p plus room for the logarithms' magnitudes (|a log x|, x, log Gamma(a)) and the sums' terms */
static int64_t working(int64_t p, const dyad *a, const dyad *x) {
    int64_t ta = a->m.n ? top_bit(a) : 0, tx = x->m.n ? top_bit(x) : 0;
    if (ta < 0) ta = 0;
    if (tx < 0) tx = 0;
    return p + 48 + 2 * ta + tx;
}

/* Q by the continued fraction: x > 0, x >= max(49, a + 1), a not an integer <= 0. Q = Gamma(a, x) / Gamma(a) with
   Gamma(a, x) = e**(-x) x**a R(a): R(b) = K (or 1 / x at b = 1), b = a for a <= 1 and a - ceil(a) + 1 in (0, 1]
   otherwise, then R(c + 1) = (c R(c) + 1) / x (from Gamma(c + 1, x) = c Gamma(c, x) + x**c e**(-x), positive terms) up
   to a. *far = 2 where |Q| is below 2**-LIMIT and 1 where beyond 2**LIMIT, with *far_neg its sign (Q then unset). Where
   the recurrence's steps cost more than Temme's expansion (temme_cost, from a = 2**16), or they and the fraction's terms
   together pass the work cap (at once from a = 2**22), *temme is set (Q then unset), for Temme's expansion. For a < 0
   the fraction takes b = a, converging in few terms however large |a| is. */
static int q_fraction(ivl *Q, int *far, int *far_neg, int *temme, const dyad *a, const dyad *x, int64_t p, int64_t *work) {
    int64_t w = working(p, a, x) + 24, n = 0;
    dyad b, one, t;
    dyad *ds[] = {&b, &one, &t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    ivl R, c, xi, L, lx, lg, oi, B;
    ivl *is[] = {&R, &c, &xi, &L, &lx, &lg, &oi, &B};
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_init(is[i]);
    int rc = dyad_set_si(&one, 1, 0), capped = 0;
    *far = 0;
    *temme = 0;
    *far_neg = gamma_negative(a);
    if (!rc && dyad_cmp(a, &one) > 0) {
        /* a > 1, x > a - 1: x**(a - 1) e**(-x) <= Gamma(a, x) <= x**a e**(-x) / (x - a + 1) (DLMF 8.10.1), so Q below
           2**-LIMIT is decided before the recurrence */
        int fl = 0, sl = 0;
        if (!(rc = ivl_log(&lx, x, w)) && !(rc = dyad_add_exact(&t, a, &one)) && !(rc = dyad_neg(&t, &t)) && !(rc = dyad_add_exact(&t, &t, x)) &&
            !(rc = dyad_add_exact(&t, &t, &one)) && !(rc = dyad_add_exact(&t, &t, &one))) {
            /* t = x - a + 1; B = [(a - 1) log x - x, a log x - x - log t] - log Gamma(a) */
            ivl ac, lt;
            ivl_init(&ac);
            ivl_init(&lt);
            dyad am;
            dyad_init(&am);
            if (!(rc = dyad_neg(&am, &one)) && !(rc = dyad_add_exact(&am, a, &am)) && !(rc = ivl_point(&ac, &am)) && !(rc = ivl_mul(&B, &lx, &ac, w)) &&
                !(rc = ivl_point(&ac, a)) && !(rc = ivl_mul(&lt, &lx, &ac, w)) && !(rc = dyad_copy(&B.hi, &lt.hi)) && !(rc = log_end(&am, &t, w, 0)) &&
                !(rc = dyad_neg(&am, &am)) && !(rc = dyad_add(&B.hi, &B.hi, &am, w, 1)) && !(rc = ivl_point(&ac, x)) && !(rc = ivl_sub(&B, &B, &ac, w)) &&
                !(rc = ivl_lgamma(&lg, a, w)))
                rc = ivl_sub(&B, &B, &lg, w);
            ivl_free(&ac);
            ivl_free(&lt);
            dyad_free(&am);
        }
        if (!rc) far_of(&fl, &sl, &B);
        if (!rc && fl == 2) {
            *far = 2;
            goto out;
        }
    }
    if (!rc && dyad_cmp(a, &one) > 0 && at_least_pow2(a, 22)) {
        /* the recurrence's a - b steps pass the cap (checked before a's integer part is formed) */
        *temme = 1;
        goto out;
    }
    if (!rc && dyad_cmp(a, &one) > 0) {
        /* the recurrence's about a steps against Temme's cost: Temme's expansion where the steps cost more */
        int64_t cost = temme_cost(a, p);
        if (cost && !(rc = dyad_set_si(&t, IG_STEP_SHARE * cost, 0)) && dyad_cmp(a, &t) > 0) {
            *temme = 1;
            goto out;
        }
    }
    if (!rc && dyad_cmp(a, &one) <= 0) {
        rc = dyad_copy(&b, a);
    } else if (!rc) {
        /* b = a - ceil(a) + 1 = a - floor(a) for a non-integer, 1 for an integer; n = a - b steps */
        int64_t f;
        if (!(rc = floor_of(&f, a))) {
            if (whole(a)) f -= 1;
            n = f;
            if (!(rc = dyad_set_si(&t, -f, 0))) rc = dyad_add_exact(&b, a, &t);
        }
    }
    if (!rc && (*work += n) > IG_WORK) capped = 1;
    if (!rc) rc = ivl_point(&xi, x);
    if (!rc) rc = ivl_point(&oi, &one);
    if (!rc && !capped && !dyad_cmp(&b, &one)) {
        if (!(rc = dyad_div(&R.lo, &one, x, w, 0))) rc = dyad_div(&R.hi, &one, x, w, 1);
    } else if (!rc && !capped && (rc = legendre_k(&R.lo, &R.hi, &b, x, w, work)) == EXACTREF_UNDECIDED) {
        capped = 1;
        rc = 0;
    }
    /* the recurrence and the fraction past the cap before the recurrence runs (a just below 2**22, or a refinement's
       longer fraction): as from 2**22 */
    if (!rc && capped) {
        *temme = 1;
        goto out;
    }
    /* the recurrence, c from b to a - 1 */
    for (int64_t k = 0; !rc && k < n; k++) {
        if ((rc = dyad_set_si(&t, k, 0)) || (rc = dyad_add_exact(&t, &t, &b)) || (rc = ivl_point(&c, &t)) || (rc = ivl_mul(&R, &R, &c, w)) ||
            (rc = ivl_add(&R, &R, &oi, w)) || (rc = ivl_div(&R, &R, &xi, w)))
            break;
    }
    /* log |Q| = a log x - x - log |Gamma(a)| + log R */
    if (!rc) rc = ivl_log(&lx, x, w);
    if (!rc && !(rc = ivl_point(&c, a))) rc = ivl_mul(&L, &lx, &c, w);
    if (!rc && !(rc = ivl_point(&c, x))) rc = ivl_sub(&L, &L, &c, w);
    if (!rc && !(rc = ivl_lgamma(&lg, a, w))) rc = ivl_sub(&L, &L, &lg, w);
    /* a logarithm of |Q| beyond +-IG_FAR decides Q far (Lemma I, 5) */
    if (!rc) rc = far_exp(Q, far, &L, &R, gamma_negative(a), w);
out:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_free(is[i]);
    return rc;
}

/* P by the series for a > 0, x > 0: P = e**(L) S, L = a log x - x - log Gamma(a + 1), S the positive series at c = a;
   *far = 2 where P is below 2**-LIMIT (P then unset). For x < a + 1 that is decided first from 1 < S < (a + 1) /
   (a + 1 - x) (every ratio x / (a + k) is at most x / (a + 1)), before any term, unless the series costs more than
   Temme's expansion (from a = 2**16) or surely passes the work cap (too_many_terms, at p + 64 bits: its roundings are
   directed, so any precision is safe). There, and where the series reaches the cap during it, *temme is set (P then
   unset), for Temme's expansion. */
static int p_series_positive(ivl *P, int *far, int *temme, const dyad *a, const dyad *x, int64_t p, int64_t *work) {
    int64_t w = working(p, a, x) + 24;
    dyad one, a1, t, u;
    dyad *ds[] = {&one, &a1, &t, &u};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    ivl S, c, L, lx, lg, B;
    ivl *is[] = {&S, &c, &L, &lx, &lg, &B};
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_init(is[i]);
    int rc = dyad_set_si(&one, 1, 0), fl = 0, sl = 0, over = 0;
    *far = 0;
    *temme = 0;
    if (!rc) rc = dyad_add_exact(&a1, a, &one);
    if (!rc && dyad_cmp(x, &a1) < 0) {
        /* the series' terms, about k = sqrt(d**2 + 2 x (p + 6) log 2) - d with d = a - x (from t_k, about
           e**(-(k d + k**2 / 2) / x), reaching 2**-(p + 6)), against Temme's cost T: Temme's expansion where k > T, that is
           where x (p + 6) 45/32 > T (T + 2 d) (45/64 > log 2), compared exactly */
        int64_t cost = temme_cost(a, p);
        if (cost && !(rc = dyad_neg(&t, x)) && !(rc = dyad_add_exact(&t, a, &t)) && !(rc = dyad_shift(&t, 1)) && !(rc = dyad_set_si(&u, cost, 0)) &&
            !(rc = dyad_add_exact(&t, &t, &u)) && !(rc = dyad_mul_exact(&t, &t, &u)) && !(rc = dyad_set_si(&u, 45 * (p + 6), -5)) &&
            !(rc = dyad_mul_exact(&u, &u, x)) && dyad_cmp(&u, &t) > 0) {
            *temme = 1;
            goto out;
        }
    }
    /* below x = 2**29 the check cannot pass (its left side is at least N (N - 1) / (2 x) > 16383 with N = 2**22, its right
       side below 20 + (11/16) (p + 14) for any p up to the precision cap), so it is not made there */
    if (!rc && dyad_cmp(x, &a1) < 0 && at_least_pow2(x, 29) && !(rc = too_many_terms(&over, a, x, p + 8, IG_WORK - *work, p + 64)) && over) {
        *temme = 1;
        goto out;
    }
    if (!rc) rc = ivl_log(&lx, x, w);
    if (!rc && !(rc = ivl_point(&c, a))) rc = ivl_mul(&L, &lx, &c, w);
    if (!rc && !(rc = ivl_point(&c, x))) rc = ivl_sub(&L, &L, &c, w);
    if (!rc && !(rc = ivl_lgamma(&lg, &a1, w))) rc = ivl_sub(&L, &L, &lg, w);
    if (!rc && dyad_cmp(x, &a1) < 0) {
        /* log P in [L.lo, L.hi + log(a + 1) - log(a + 1 - x)] */
        if (!(rc = dyad_neg(&t, x)) && !(rc = dyad_add_exact(&t, &a1, &t)) && !(rc = log_end(&t, &t, w, 0)) && !(rc = log_end(&u, &a1, w, 1)) &&
            !(rc = dyad_neg(&t, &t)) && !(rc = dyad_add(&u, &u, &t, w, 1)) && !(rc = dyad_add(&B.hi, &L.hi, &u, w, 1)))
            rc = dyad_copy(&B.lo, &L.lo);
        if (!rc) far_of(&fl, &sl, &B);
        if (!rc && fl == 2) {
            *far = 2;
            goto out;
        }
    }
    if (!rc) rc = positive_series(&S, a, x, p + 8, w, work);
    if (rc == EXACTREF_UNDECIDED) {
        /* the cap passed during the series */
        rc = 0;
        *temme = 1;
        goto out;
    }
    if (!rc) rc = far_exp(P, far, &L, &S, 0, w);
out:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_free(is[i]);
    return rc;
}

/* P for a < 0 not an integer, x > 0: P = x**a e**(-x) (head + h_K S'), h_0 = 1 / Gamma(a + 1), h_k = h_(k-1) x / (a + k),
   head the K = floor(-a) terms h_0 .. h_(K-1), S' the positive series at c = a + K in (-1, 0). The far bounds come first:
   x**a e**(-x) / (x + 1 - a) <= Gamma(a, x) <= x**(a - 1) e**(-x), Q = Gamma(a, x) / Gamma(a). */
static int p_series_negative(ivl *P, int *far, int *far_neg, int q, const dyad *a, const dyad *x, int64_t p, int64_t *work) {
    int64_t w = working(p, a, x) + 24, K = 0;
    dyad t, one, cK;
    dyad *ds[] = {&t, &one, &cK};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    ivl lx, lg, L, U, c, h, head, S, xi, xa;
    ivl *is[] = {&lx, &lg, &L, &U, &c, &h, &head, &S, &xi, &xa};
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_init(is[i]);
    int neg_g = gamma_negative(a), rc = dyad_set_si(&one, 1, 0);
    *far = 0;
    /* log |Q| in [a log x - x - log(x + 1 - a) - log |Gamma(a)|, (a - 1) log x - x - log |Gamma(a)|] */
    if (!rc) rc = ivl_log(&lx, x, w);
    if (!rc) rc = ivl_lgamma(&lg, a, w);
    if (!rc && !(rc = ivl_point(&c, a))) rc = ivl_mul(&xa, &lx, &c, w); /* a log x */
    if (!rc && !(rc = ivl_point(&c, x))) rc = ivl_sub(&L, &xa, &c, w);  /* a log x - x */
    if (!rc) rc = ivl_sub(&L, &L, &lg, w);
    if (!rc && !(rc = ivl_copy(&U, &L))) rc = ivl_sub(&U, &U, &lx, w); /* the upper form: minus log x */
    if (!rc && !(rc = dyad_add_exact(&t, x, &one)) && !(rc = dyad_neg(&cK, a)) && !(rc = dyad_add_exact(&t, &t, &cK)) && !(rc = ivl_log(&c, &t, w))) rc = ivl_sub(&L, &L, &c, w);
    if (!rc) {
        /* the bracket [L.lo, U.hi] of log |Q| */
        ivl B;
        ivl_init(&B);
        int fl, sl;
        if (!(rc = dyad_copy(&B.lo, &L.lo)) && !(rc = dyad_copy(&B.hi, &U.hi))) {
            far_of(&fl, &sl, &B);
            if (fl == 1) {
                /* |Q| past 2**LIMIT: Q of Gamma(a)'s sign, P = 1 - Q of the other */
                *far = 1;
                *far_neg = q ? neg_g : !neg_g;
            } else if (fl == 2) {
                /* |Q| below 2**-LIMIT: Q far, P within 2**-LIMIT of 1 */
                if (q) {
                    *far = 2;
                    *far_neg = neg_g;
                } else if (!(rc = dyad_set_si(&t, 1, -(p + 8)))) {
                    if (neg_g) {
                        if (!(rc = dyad_copy(&P->lo, &one))) rc = dyad_add_exact(&P->hi, &one, &t);
                    } else if (!(rc = dyad_copy(&P->hi, &one)) && !(rc = dyad_neg(&t, &t))) {
                        rc = dyad_add_exact(&P->lo, &one, &t);
                    }
                    *far = -1; /* P decided: within 2**-(p + 8) of 1, on Q's other side */
                }
            }
        }
        ivl_free(&B);
    }
    if (!rc && !*far) {
        /* the head and the tail */
        if (at_least_pow2(a, 22)) rc = EXACTREF_UNDECIDED; /* the head's floor(-a) terms past the cap */
        if (!rc && !(rc = dyad_neg(&t, a)) && !(rc = floor_of(&K, &t))) {
            if ((*work += K) > IG_WORK) rc = EXACTREF_UNDECIDED;
        }
        /* h_0 = 1 / Gamma(a + 1), of Gamma(a + 1)'s sign */
        if (!rc && !(rc = dyad_add_exact(&t, a, &one)) && !(rc = ivl_lgamma(&lg, &t, w)) && !(rc = dyad_neg(&lg.lo, &lg.lo)) && !(rc = dyad_neg(&lg.hi, &lg.hi))) {
            dyad sw;
            dyad_init(&sw);
            if (!(rc = dyad_copy(&sw, &lg.lo)) && !(rc = dyad_copy(&lg.lo, &lg.hi))) rc = dyad_copy(&lg.hi, &sw);
            dyad_free(&sw);
            if (!rc) rc = signed_exp(&h, &lg, NULL, gamma_negative(&t), w);
        }
        if (!rc && !(rc = dyad_set_si(&head.lo, 0, 0))) rc = dyad_set_si(&head.hi, 0, 0);
        if (!rc) rc = ivl_point(&xi, x);
        for (int64_t k = 0; !rc && k < K; k++) {
            if ((rc = ivl_add(&head, &head, &h, w))) break;
            /* h_(k+1) = h_k x / (a + k + 1), a + k + 1 < 0 here for k + 1 < K + 1 ... divided as a positive interval, negated */
            if ((rc = dyad_set_si(&t, k + 1, 0)) || (rc = dyad_add_exact(&t, &t, a)) || (rc = ivl_mul(&h, &h, &xi, w))) break;
            int den_neg = dyad_sign(&t) < 0;
            if (den_neg && (rc = dyad_neg(&t, &t))) break;
            if ((rc = ivl_point(&c, &t)) || (rc = ivl_div(&h, &h, &c, w))) break;
            if (den_neg) {
                dyad sw;
                dyad_init(&sw);
                if (!(rc = dyad_neg(&sw, &h.hi)) && !(rc = dyad_neg(&h.hi, &h.lo))) rc = dyad_copy(&h.lo, &sw);
                dyad_free(&sw);
            }
        }
        /* the tail h_K S', S' at c = a + K */
        if (!rc && !(rc = dyad_set_si(&t, K, 0)) && !(rc = dyad_add_exact(&cK, a, &t))) rc = positive_series(&S, &cK, x, p + 8, w, work);
        if (!rc && !(rc = ivl_mul(&h, &h, &S, w))) rc = ivl_add(&head, &head, &h, w);
        /* times x**a e**(-x) */
        if (!rc && !(rc = ivl_point(&c, x)) && !(rc = ivl_sub(&L, &xa, &c, w))) rc = signed_exp(&U, &L, NULL, 0, w);
        if (!rc) rc = ivl_mul(P, &U, &head, w);
    }
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_free(is[i]);
    return rc;
}

/* P for x = -t < 0 and an integer a >= 1: P = (-t)**a / Gamma(a) S, S = sum t**k / (k! (a + k)) > 0. The far bounds
   come first: e**(t a / (a + 1)) / a <= S <= e**t / a. Then, where t <= (a + 1) / 2 and 2 t > p + 8 (the series takes
   more than 2 t terms, the form below at most about p + 6), S = e**t M / a with M = M(1, a + 1, -t) = sum (-1)**k u_k,
   u_k = t**k / ((a + 1) ... (a + k)) (Kummer's transformation, DLMF 13.2.39, of S = M(a, a + 1, t) / a): terms that fall
   strictly, by t / (a + k + 1) <= 1/2, so M lies strictly between consecutive partial sums, M > 1 - t / (a + 1) >= 1/2;
   summed until a term is at most 2**-(p + 6) of the lower sum. Where t >= 2 a, the finite form Q = e**t E with
   E = e_(a-1)(-t) = sum over k < a of (-t)**k / k!, in a terms: from k = 1 each term is at least twice the one before
   (t / k >= 2), so E has the last one's sign, (-1)**(a - 1), and |E| is at least half of it while the terms' magnitudes
   sum to at most twice it; E's sum loses at most 2 bits, and is taken 8 bits wider. |Q| >= e**2 / 2 > 3, so
   P = 1 - Q has Q's magnitude within a factor of 3/2 and the other sign, and P is far where Q is. Elsewhere the series. */
static int p_series_left(ivl *P, int *far, int *far_neg, int q, const dyad *a, const dyad *x, int64_t p, int64_t *work) {
    int64_t w = working(p, a, x) + 24;
    dyad t, one, d, r, om, tail, bound;
    dyad *ds[] = {&t, &one, &d, &r, &om, &tail, &bound};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    ivl lt, lg, L, B, c, v, u, S, ti;
    ivl *is[] = {&lt, &lg, &L, &B, &c, &v, &u, &S, &ti};
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_init(is[i]);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_neg(&t, x);
    int neg_p = floor_odd(a); /* (-1)**a */
    *far = 0;
    /* log |P| without log S: a log t - log Gamma(a) */
    if (!rc) rc = ivl_log(&lt, &t, w);
    if (!rc && !(rc = ivl_point(&c, a))) rc = ivl_mul(&L, &lt, &c, w);
    if (!rc && !(rc = ivl_lgamma(&lg, a, w))) rc = ivl_sub(&L, &L, &lg, w);
    if (!rc) {
        /* log S in [t a / (a + 1) - log a, t - log a] */
        ivl la;
        ivl_init(&la);
        if (!(rc = ivl_log(&la, a, w)) && !(rc = ivl_copy(&B, &L))) {
            if (!(rc = dyad_add_exact(&d, a, &one)) && !(rc = dyad_mul_exact(&r, &t, a)) && !(rc = dyad_div(&r, &r, &d, w, 0)) &&
                !(rc = dyad_add(&B.lo, &B.lo, &r, w, 0)) && !(rc = dyad_add(&B.hi, &B.hi, &t, w, 1)))
                rc = ivl_sub(&B, &B, &la, w);
        }
        ivl_free(&la);
        int fl = 0, sl = 0;
        if (!rc) far_of(&fl, &sl, &B);
        if (!rc && fl == 1) {
            *far = 1;
            *far_neg = q ? !neg_p : neg_p;
        } else if (!rc && fl == 2) {
            if (!q) {
                *far = 2;
                *far_neg = neg_p;
            } else if (!(rc = dyad_set_si(&d, 1, -(p + 8)))) {
                /* Q = 1 - P within 2**-LIMIT of 1, on P's other side */
                if (neg_p) {
                    if (!(rc = dyad_copy(&P->lo, &one))) rc = dyad_add_exact(&P->hi, &one, &d);
                } else if (!(rc = dyad_copy(&P->hi, &one)) && !(rc = dyad_neg(&d, &d))) {
                    rc = dyad_add_exact(&P->lo, &one, &d);
                }
                *far = -1;
            }
        }
    }
    int alt = 0, finite = 0;
    if (!rc && !*far && !(rc = dyad_copy(&r, a)) && !(rc = dyad_shift(&r, 1))) finite = dyad_cmp(&t, &r) >= 0;
    if (!rc && !*far && !finite && !(rc = dyad_add_exact(&d, a, &one)) && !(rc = dyad_copy(&r, &t)) && !(rc = dyad_shift(&r, 1)) &&
        dyad_cmp(&r, &d) <= 0 && !(rc = dyad_set_si(&om, p + 8, 0)))
        alt = dyad_cmp(&r, &om) > 0;
    if (!rc && finite) {
        /* E by its terms: v holds the partial sums, u the term (-t)**k / k!; a <= t / 2 < 2**21 here, as the far bounds
           decide every t >= 2**21 */
        int64_t n = 0, we = w + 8;
        int neg_q = !neg_p, qf = 0;
        if (!(rc = floor_of(&n, a)) && !(rc = ivl_point(&v, &one)) && !(rc = ivl_point(&u, &one)) && !(rc = dyad_neg(&d, &t))) rc = ivl_point(&ti, &d);
        for (int64_t k = 1; !rc && k < n; k++) {
            if (++*work > IG_WORK) {
                rc = EXACTREF_UNDECIDED;
                break;
            }
            if ((rc = dyad_set_si(&d, k, 0)) || (rc = ivl_point(&c, &d)) || (rc = ivl_mul(&u, &u, &ti, we)) || (rc = ivl_div(&u, &u, &c, we)))
                break;
            rc = ivl_add(&v, &v, &u, we);
        }
        /* Q = (-1)**(a - 1) exp(t) |E|, far where its logarithm is; P = 1 - Q */
        if (!rc && neg_q && !(rc = dyad_neg(&d, &v.lo)) && !(rc = dyad_neg(&v.lo, &v.hi))) rc = dyad_copy(&v.hi, &d);
        if (!rc && !(rc = ivl_point(&L, &t)) && !(rc = far_exp(&S, &qf, &L, &v, neg_q, w)) && qf) {
            *far = 1;
            *far_neg = q ? neg_q : neg_p;
        } else if (!rc) {
            rc = one_minus(P, &S, w);
        }
    } else if (!rc && alt) {
        /* M by its alternating terms: v holds the partial sums, u the term */
        if (!(rc = ivl_point(&v, &one)) && !(rc = ivl_point(&u, &one))) rc = ivl_point(&ti, &t);
        for (int64_t k = 1; !rc; k++) {
            if (++*work > IG_WORK) {
                rc = EXACTREF_UNDECIDED;
                break;
            }
            if ((rc = dyad_set_si(&d, k, 0)) || (rc = dyad_add_exact(&d, &d, a)) || (rc = ivl_point(&c, &d)) || (rc = ivl_mul(&u, &u, &ti, w)) ||
                (rc = ivl_div(&u, &u, &c, w)) || (rc = dyad_copy(&bound, &v.lo)) || (rc = dyad_shift(&bound, -(p + 6))))
                break;
            if (dyad_cmp(&u.hi, &bound) <= 0) {
                /* M lies strictly between the sum so far and the sum with this term */
                rc = k % 2 ? sub_dir(&v.lo, &v.lo, &u.hi, w, 0) : dyad_add(&v.hi, &v.hi, &u.hi, w, 1);
                break;
            }
            rc = k % 2 ? ivl_sub(&v, &v, &u, w) : ivl_add(&v, &v, &u, w);
        }
        /* P = (-1)**a exp(a log t - log Gamma(a) + t - log a) M */
        if (!rc && !(rc = ivl_point(&c, &t)) && !(rc = ivl_add(&L, &L, &c, w)) && !(rc = ivl_log(&c, a, w)) && !(rc = ivl_sub(&L, &L, &c, w)))
            rc = signed_exp(P, &L, &v, neg_p, w);
    } else if (!rc && !*far) {
        /* S: v_k = t**k / k!, u_k = v_k / (a + k); the tail past a k with k + 1 >= 2 t, r = t / (k + 1) <= 1/2 */
        if (!(rc = dyad_set_si(&d, 1, 0)) && !(rc = ivl_point(&v, &d)) && !(rc = ivl_point(&c, a)) && !(rc = ivl_div(&S, &v, &c, w))) rc = ivl_point(&ti, &t);
        for (int64_t k = 1; !rc; k++) {
            if (++*work > IG_WORK) {
                rc = EXACTREF_UNDECIDED;
                break;
            }
            if ((rc = dyad_set_si(&d, k, 0)) || (rc = ivl_mul(&v, &v, &ti, w)) || (rc = ivl_point(&c, &d)) || (rc = ivl_div(&v, &v, &c, w)) ||
                (rc = dyad_add_exact(&d, &d, a)) || (rc = ivl_point(&c, &d)) || (rc = ivl_div(&u, &v, &c, w)) || (rc = ivl_add(&S, &S, &u, w)))
                break;
            /* r = t / (k + 1); later ratios u_(j+1) / u_j = t / (j + 1) (a + j) / (a + j + 1) are below it */
            if ((rc = dyad_set_si(&d, k + 1, 0)) || (rc = dyad_div(&r, &t, &d, w, 1))) break;
            if ((rc = dyad_set_si(&d, 1, -1))) break;
            if (dyad_cmp(&r, &d) > 0) continue;
            if ((rc = dyad_neg(&om, &r)) || (rc = dyad_add(&om, &one, &om, w, 0)) || (rc = dyad_mul(&tail, &u.hi, &r, w, 1)) ||
                (rc = dyad_div(&tail, &tail, &om, w, 1)) || (rc = dyad_copy(&bound, &S.lo)) || (rc = dyad_shift(&bound, -(p + 6))))
                break;
            if (dyad_cmp(&tail, &bound) <= 0) {
                rc = dyad_add(&S.hi, &S.hi, &tail, w, 1);
                break;
            }
        }
        if (!rc) rc = signed_exp(P, &L, &S, neg_p, w);
    }
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_free(is[i]);
    return rc;
}

/* *far for an interval of one sign beyond 2**LIMIT (1) or below 2**-LIMIT (2) in magnitude, with *far_neg its sign; *straddle
   where it crosses one of those bounds or holds 0 while reaching past 2**-LIMIT (refine) */
static void magnitude_of(int *far, int *far_neg, int *straddle, const ivl *v) {
    *far = 0;
    *straddle = 0;
    int sl = dyad_sign(&v->lo), sh = dyad_sign(&v->hi);
    int64_t tl = sl ? top_bit(&v->lo) : INT64_MIN, th = sh ? top_bit(&v->hi) : INT64_MIN;
    if (sl > 0 || sh < 0) {
        /* one sign: the smaller and the larger magnitude */
        int64_t small = sl > 0 ? tl : th, large = sl > 0 ? th : tl;
        *far_neg = sh < 0;
        if (small >= EXACT_LIMIT) *far = 1;          /* |v| >= 2**LIMIT throughout */
        else if (large < -EXACT_LIMIT) *far = 2;     /* |v| < 2**-LIMIT throughout */
        else if (large >= EXACT_LIMIT || small < -EXACT_LIMIT) *straddle = 1;
    } else if ((sl && tl >= EXACT_LIMIT) || (sh && th >= EXACT_LIMIT)) {
        *straddle = 1;
    }
}

/* ---- Temme's uniform expansion (proofs/regularized_gamma.md, Temme's expansion) ---- */

#define IG_TEMME_TERMS 1024 /* the most terms of Temme's expansion: 8800 bits at a = 2**22, the precision cap from 2**30 */
#define IG_TEMME_TAYLOR 12  /* the coefficients by their Taylor series in mu where |mu| < 2**-(IG_TEMME_TAYLOR - 1) */

/* [r] = -[x] */
static int ivl_neg(ivl *r, const ivl *x) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_neg(&t, &x->lo);
    if (!rc) rc = dyad_neg(&r->lo, &x->hi);
    if (!rc) rc = dyad_copy(&r->hi, &t);
    dyad_free(&t);
    return rc;
}

/* [r] = k [x] for an integer k >= 0, exactly */
static int ivl_times(ivl *r, const ivl *x, int64_t k) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_set_si(&t, k, 0);
    if (!rc) rc = dyad_mul_exact(&r->lo, &x->lo, &t);
    if (!rc) rc = dyad_mul_exact(&r->hi, &x->hi, &t);
    dyad_free(&t);
    return rc;
}

/* [r] = [x] [y] for y > 0 (y.lo > 0), each end from its own pair: two products in place of ivl_mul's four */
static int ivl_mul_pos(ivl *r, const ivl *x, const ivl *y, int64_t w) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_mul(&t, &x->lo, dyad_sign(&x->lo) >= 0 ? &y->lo : &y->hi, w, 0);
    if (!rc) rc = dyad_mul(&r->hi, &x->hi, dyad_sign(&x->hi) >= 0 ? &y->hi : &y->lo, w, 1);
    if (!rc) rc = dyad_copy(&r->lo, &t);
    dyad_free(&t);
    return rc;
}

/* the bit length of n > 0 */
static int64_t bit_length(int64_t n) {
    int64_t b = 0;
    for (; n; n >>= 1) b++;
    return b;
}

/* The terms N of Temme's expansion for p bits at a with top_bit(a) = ta: the least N >= 1 at which an estimate of
   log2(B_N a**-N) from above, sum over i <= N of bits(2i - 1) + (27/8) (N + 1) + 4 - N ta (B_N's two parts are about
   (2N - 1)!! (48/5)**(N + 1/2), and log2(48/5) < 27/8), is at most -(p + 16); 0 where none up to IG_TEMME_TERMS is. The
   remainder's bound is the one computed below, whatever N is: this only chooses N. Counted in eighths. */
static int64_t temme_terms(int64_t ta, int64_t p) {
    int64_t s = 8 * 4 + 27;
    for (int64_t n = 1; n <= IG_TEMME_TERMS; n++) {
        int64_t step = 8 * bit_length(2 * n - 1) + 27;
        if (step >= 8 * ta) return 0; /* the estimate rises from here on */
        s += step;
        if (s - 8 * n * ta <= -8 * (p + 16)) return n;
    }
    return 0;
}

/* Temme's expansion's cost at a and p, in series terms, for choosing between it and the series or the recurrence before
   either runs: IG_TEMME_BASE + IG_TEMME_SQUARE N**2 for its N terms (its tables take about N**2 steps), from timings of
   both on this kernel; 0 where it is not weighed (a below 2**IG_TEMME_FROM, or no N reaches p). Only the cost depends on
   the choice: both enclose the value strictly, and the rounding is the value's own. */
static int64_t temme_cost(const dyad *a, int64_t p) {
    int64_t ta = top_bit(a), N = ta >= IG_TEMME_FROM ? temme_terms(ta, p) : 0;
    return N ? IG_TEMME_BASE + IG_TEMME_SQUARE * N * N : 0;
}

/* *b >= B_k = sum over m of |u_(k,m)| 2**m + (2k - 1)!! (48/5)**(k + 1/2) >= sup over real eta of |c_k(eta)| (rounded up at
   64 bits): U_k's coefficients u[1 .. 2k + 1], df = (2k - 1)!!, pw >= (48/5)**k, sq >= sqrt(48/5) */
static int temme_bound(dyad *b, const ivl *u, int64_t k, const dyad *df, const dyad *pw, const dyad *sq) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_mul(b, df, pw, 64, 1);
    if (!rc) rc = dyad_mul(b, b, sq, 64, 1);
    for (int64_t m = 1; !rc && m <= 2 * k + 1; m++)
        if (!(rc = ends_magnitude(&t, &u[m].lo, &u[m].hi)) && !(rc = dyad_shift(&t, m))) rc = dyad_add(b, b, &t, 64, 1);
    dyad_free(&t);
    return rc;
}

/* V = Q(a, x) for x >= a and P(a, x) for x < a by Temme's uniform expansion (proofs/regularized_gamma.md, Temme's
   expansion), for a > 0 and x > 0: with mu = x / a - 1, eta = sign(mu) sqrt(2 (mu - log(1 + mu))) and z = |eta| sqrt(a / 2),
   V = e**(-z**2) (erfcx(z) / 2 +- (S_N + theta B_N a**-N) / sqrt(2 pi a)) / (Gamma*(a) g_N(a)), + for Q and - for P,
   S_N = sum over k < N of c_k(eta) a**-k, g_N = sum over k <= N of gamma_k a**-k, |theta| <= 1. *far = 2 where V is below
   2**-LIMIT (V then unset); EXACTREF_UNDECIDED where no IG_TEMME_TERMS terms reach p bits (a small a at a high p). */
static int temme_small(ivl *V, int *far, const dyad *a, const dyad *x, int64_t p) {
    int64_t ta = top_bit(a), N = temme_terms(ta, p);
    *far = 0;
    if (!N) return EXACTREF_UNDECIDED;
    dyad d, one, t, b, df, pw, c48, sq;
    dyad *ds[] = {&d, &one, &t, &b, &df, &pw, &c48, &sq};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    ivl mu, lam, f, z2, z, ie, ie2, ep, v, ia, iak, S, G, c, acc, w2, E, K, D, Gs, L, m;
    ivl *is[] = {&mu, &lam, &f, &z2, &z, &ie, &ie2, &ep, &v, &ia, &iak, &S, &G, &c, &acc, &w2, &E, &K, &D, &Gs, &L, &m};
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_init(is[i]);
    int rc = dyad_neg(&d, a), small_q = 0;
    if (!rc) rc = dyad_add_exact(&d, &d, x); /* d = x - a */
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    int zero = !rc && !d.m.n;
    small_q = !rc && dyad_sign(&d) >= 0;
    /* L = top(a) - top(d), with |mu| < 2**(1 - L); the Taylor series where 2 |mu| < rho = 2**-(L - 2) <= 2**-10 */
    int64_t Lb = zero ? 0 : ta - top_bit(&d), Lc = Lb > 0 ? Lb : 0;
    int taylor = zero || Lb >= IG_TEMME_TAYLOR;
    int64_t Jt = zero ? 1 : taylor ? (p + 40 + bit_length(N) + Lb - 3) / (Lb - 2) : 0, M = Jt + 2 * N + 2;
    /* the closed form's terms are below B_k 2**((2k + 1) (Lc + 1)) and count with weight a**-k: wc keeps the largest of
       est(k) - k ta + (2k + 1) (Lc + 1) (est as temme_terms') beyond the bits the sum needs */
    int64_t w = p + 64, wt = w + 2 * N * bit_length(M) + 32, extra = 0;
    for (int64_t k = 0, s8 = 8 * 4 + 27; !taylor && k <= N; k++) {
        if (k) s8 += 8 * bit_length(2 * k - 1) + 27;
        int64_t e = s8 / 8 + 1 - k * ta + (2 * k + 1) * (Lc + 1);
        if (e > extra) extra = e;
    }
    int64_t wc = taylor ? wt : wt + extra + bit_length(4 * N + 4) + 8;
    /* the rows: e (e_(j,k), j < M - 2k), the next row, g, the reciprocals 1 / i, and u (u_(k,m), m <= 2k + 1) */
    size_t nr = (size_t)M + 3, nu = (size_t)(2 * N + 3);
    ivl *e = malloc(nr * sizeof *e), *en = malloc(nr * sizeof *en), *g = malloc(nr * sizeof *g), *rec = malloc(nr * sizeof *rec);
    ivl *u = malloc(nu * sizeof *u), *un = malloc(nu * sizeof *un);
    if (!e || !en || !g || !rec || !u || !un) {
        free(e);
        free(en);
        free(g);
        free(rec);
        free(u);
        free(un);
        e = en = g = rec = u = un = NULL;
        if (!rc) rc = EXACTREF_NOMEM;
    } else {
        for (size_t i = 0; i < nr; i++) {
            ivl_init(&e[i]);
            ivl_init(&en[i]);
            ivl_init(&g[i]);
            ivl_init(&rec[i]);
        }
        for (size_t i = 0; i < nu; i++) {
            ivl_init(&u[i]);
            ivl_init(&un[i]);
        }
    }
    /* mu = d / a, f = mu - log(1 + mu) (eta**2 / 2), z**2 = a f, z = sqrt(z**2); f's ends at Lc more bits, as f is about
       mu**2 / 2 */
    int64_t wm = wc + Lc + 8;
    int unset = 0;
    if (!rc && zero) {
        if (!(rc = ivl_point(&mu, &d)) && !(rc = ivl_point(&f, &d)) && !(rc = ivl_point(&z2, &d))) rc = ivl_point(&z, &d);
    } else if (!rc && !(rc = dyad_div(&mu.lo, &d, a, wm, 0)) && !(rc = dyad_div(&mu.hi, &d, a, wm, 1)) && !(rc = dyad_add_exact(&lam.lo, &mu.lo, &one)) &&
               !(rc = dyad_add_exact(&lam.hi, &mu.hi, &one)) && dyad_sign(&lam.lo) <= 0) {
        unset = 1; /* x / a not yet apart from 0 at this precision (x far below a, where Temme's expansion is not reached) */
    } else if (!rc) {
        if (!(rc = log_end(&t, &lam.lo, wm, 0)) && !(rc = dyad_neg(&t, &t)) &&
            !(rc = dyad_add(&f.hi, &mu.hi, &t, wm, 1)) && !(rc = log_end(&t, &lam.hi, wm, 1)) && !(rc = dyad_neg(&t, &t)))
            rc = dyad_add(&f.lo, &mu.lo, &t, wm, 0);
        /* f > 0 for mu != 0 */
        if (!rc && dyad_sign(&f.lo) < 0) rc = dyad_set_si(&f.lo, 0, 0);
        if (!rc && !(rc = ivl_point(&c, a))) rc = ivl_mul(&z2, &f, &c, w + 32);
        if (!rc && !(rc = dyad_sqrt(&z.lo, &z2.lo, w, 0))) rc = dyad_sqrt(&z.hi, &z2.hi, w, 1);
    }
    /* the closed form's 1 / mu and 1 / eta, with mu's sign; f > 0 there at this precision, as |mu| > 2**-IG_TEMME_TAYLOR */
    if (!rc && !unset && !taylor) {
        if (dyad_sign(&f.lo) <= 0) {
            unset = 1;
        } else {
            ivl am;
            ivl_init(&am);
            if (!(rc = ivl_point(&c, &one)) && !(rc = ivl_abs(&am, &mu)) && !(rc = ivl_div(&v, &c, &am, wm)) && !(rc = ivl_times(&w2, &f, 2)) &&
                !(rc = dyad_sqrt(&acc.lo, &w2.lo, wm, 0)) && !(rc = dyad_sqrt(&acc.hi, &w2.hi, wm, 1)))
                rc = ivl_div(&ie, &c, &acc, wm);
            if (!rc && dyad_sign(&d) < 0 && !(rc = ivl_neg(&v, &v))) rc = ivl_neg(&ie, &ie);
            if (!rc && !(rc = ivl_abs(&ie2, &ie))) rc = ivl_mul(&ie2, &ie2, &ie2, wm);
            ivl_free(&am);
        }
    }
    /* row 0: e_(j,0) = -g_(j+1), g = h**(-1/2), h(mu) = 2 (mu - log(1 + mu)) / mu**2 = sum 2 (-1)**i mu**i / (i + 2):
       g_m = -(1/m) sum over i = 1 .. m of (-1)**i (2m - i) / (i + 2) g_(m-i) */
    for (int64_t i = 1; !rc && i < (int64_t)nr; i++)
        if (!(rc = dyad_ratio(&rec[i].lo, 1, i, wt, 0))) rc = dyad_ratio(&rec[i].hi, 1, i, wt, 1);
    if (!rc) rc = ivl_point(&g[0], &one);
    for (int64_t mm = 1; !rc && mm <= M; mm++) {
        if ((rc = dyad_set_si(&acc.lo, 0, 0)) || (rc = dyad_set_si(&acc.hi, 0, 0))) break;
        for (int64_t i = 1; !rc && i <= mm; i++) {
            if ((rc = ivl_mul_pos(&c, &g[mm - i], &rec[i + 2], wt)) || (rc = ivl_times(&c, &c, 2 * mm - i))) break;
            rc = i % 2 ? ivl_sub(&acc, &acc, &c, wt) : ivl_add(&acc, &acc, &c, wt);
        }
        if (!rc && !(rc = ivl_mul_pos(&acc, &acc, &rec[mm], wt))) rc = ivl_neg(&g[mm], &acc);
    }
    for (int64_t j = 0; !rc && j < M; j++) rc = ivl_neg(&e[j], &g[j + 1]);
    /* u_0 = (0, 1): U_0 = 1 / mu; the constants of B_k */
    if (!rc && !(rc = dyad_set_si(&u[0].lo, 0, 0)) && !(rc = dyad_set_si(&u[0].hi, 0, 0))) rc = ivl_point(&u[1], &one);
    if (!rc && !(rc = dyad_ratio(&c48, 48, 5, 64, 1))) rc = dyad_sqrt(&sq, &c48, 64, 1);
    if (!rc && !(rc = dyad_set_si(&pw, 1, 0))) rc = dyad_set_si(&df, 1, 0);
    /* 1 / a, its powers, and the sums S_N and g_N */
    if (!rc && !(rc = ivl_point(&c, a)) && !(rc = ivl_point(&acc, &one))) rc = ivl_div(&ia, &acc, &c, w);
    if (!rc) rc = ivl_point(&iak, &one);
    if (!rc && !(rc = dyad_set_si(&S.lo, 0, 0)) && !(rc = dyad_set_si(&S.hi, 0, 0))) rc = ivl_point(&G, &one); /* gamma_0 = 1 */
    for (int64_t k = 0; !rc && !unset && k <= N; k++) {
        /* B_k, from u_k */
        if ((rc = temme_bound(&b, u, k, &df, &pw, &sq))) break;
        if (k == N) break;
        /* c_k at mu */
        if (taylor) {
            if ((rc = ivl_copy(&acc, &e[Jt - 1]))) break;
            for (int64_t j = Jt - 2; !rc && j >= 0; j--)
                if (!(rc = ivl_mul(&acc, &acc, &mu, wt))) rc = ivl_add(&acc, &acc, &e[j], wt);
            /* the tail past Jt terms: |e_(j,k)| <= B_k 2**j (Cauchy, radius 1/2), so with rho = 2**-(L - 2) > 2 |mu| at most
               B_k rho**Jt / (1 - rho) <= 2 B_k rho**Jt */
            if (!rc && !zero && !(rc = dyad_copy(&t, &b)) && !(rc = dyad_shift(&t, 1 - Jt * (Lb - 2)))) rc = widen_by(&acc, &t, wt);
        } else {
            /* U_k(mu) = sum over m of u_(k,m) v**m, Horner from m = 2k + 1, less (-1)**k (2k - 1)!! / eta**(2k + 1) */
            if ((rc = dyad_set_si(&acc.lo, 0, 0)) || (rc = dyad_set_si(&acc.hi, 0, 0))) break;
            for (int64_t mm = 2 * k + 1; !rc && mm >= 1; mm--)
                if (!(rc = ivl_add(&acc, &acc, &u[mm], wc))) rc = ivl_mul(&acc, &acc, &v, wc);
            /* ep = (1 / eta)**(2k + 1), kept from k - 1 */
            if (!rc) rc = k ? ivl_mul(&ep, &ep, &ie2, wc) : ivl_copy(&ep, &ie);
            if (!rc && !(rc = ivl_point(&w2, &df)) && !(rc = ivl_mul(&w2, &w2, &ep, wc)))
                rc = k % 2 ? ivl_add(&acc, &acc, &w2, wc) : ivl_sub(&acc, &acc, &w2, wc);
        }
        if (rc || (rc = ivl_mul(&c, &acc, &iak, w)) || (rc = ivl_add(&S, &S, &c, w))) break;
        /* gamma_(k+1) = -e_(1,k), and the next rows */
        ivl gk;
        ivl_init(&gk);
        if (!(rc = ivl_neg(&gk, &e[1])) && !(rc = ivl_mul(&iak, &iak, &ia, w)) && !(rc = ivl_mul(&c, &gk, &iak, w))) rc = ivl_add(&G, &G, &c, w);
        int64_t len = M - 2 * k - 2;
        for (int64_t j = 0; !rc && j < len; j++) {
            /* e_(j,k+1) = (j + 1) e_(j+1,k) + (j + 2) e_(j+2,k) */
            if (!(rc = ivl_times(&c, &e[j + 1], j + 1)) && !(rc = ivl_times(&acc, &e[j + 2], j + 2))) rc = ivl_add(&en[j], &c, &acc, wt);
        }
        for (int64_t j = 0; !rc && j < len; j++) rc = ivl_copy(&e[j], &en[j]);
        /* u_(k+1,1) = gamma_(k+1), u_(k+1,m) = -(m - 1) u_(k,m-1) - (m - 2) u_(k,m-2) */
        int64_t wu = taylor ? 64 : wc;
        if (!rc && !(rc = dyad_set_si(&un[0].lo, 0, 0)) && !(rc = dyad_set_si(&un[0].hi, 0, 0))) rc = ivl_copy(&un[1], &gk);
        for (int64_t mm = 2; !rc && mm <= 2 * k + 3; mm++) {
            if ((rc = dyad_set_si(&acc.lo, 0, 0)) || (rc = dyad_set_si(&acc.hi, 0, 0))) break;
            if (mm - 1 <= 2 * k + 1 && !(rc = ivl_times(&c, &u[mm - 1], mm - 1))) rc = ivl_add(&acc, &acc, &c, wu);
            if (!rc && mm - 2 <= 2 * k + 1 && !(rc = ivl_times(&c, &u[mm - 2], mm - 2))) rc = ivl_add(&acc, &acc, &c, wu);
            if (!rc) rc = ivl_neg(&un[mm], &acc);
        }
        for (int64_t mm = 0; !rc && mm <= 2 * k + 3; mm++) rc = ivl_copy(&u[mm], &un[mm]);
        ivl_free(&gk);
        /* (2k + 1)!! and (48/5)**(k + 1) */
        if (!rc && !(rc = dyad_set_si(&t, 2 * k + 1, 0)) && !(rc = dyad_mul_exact(&df, &df, &t))) rc = dyad_mul(&pw, &pw, &c48, 64, 1);
    }
    if (!rc && unset) {
        /* the closed form's 1 / eta is not yet apart from 0: V in (0, 1), to be refined */
        if (!(rc = dyad_set_si(&V->lo, 0, 0))) rc = dyad_copy(&V->hi, &one);
    } else if (!rc) {
        /* S_N + [-R, R], R = B_N a**-N (iak is a**-N here) */
        if (!(rc = dyad_mul(&t, &b, &iak.hi, w, 1))) rc = widen_by(&S, &t, w);
        /* D = Gamma*(a) g_N(a) */
        if (!rc && !(rc = lgamma_star_bounds(&Gs.lo, &Gs.hi, a, p + 24)) && !(rc = exp_end(&D.lo, &Gs.lo, w, 0)) && !(rc = exp_end(&D.hi, &Gs.hi, w, 1)))
            rc = ivl_mul(&D, &D, &G, w);
        /* K = 1 / sqrt(2 pi a) */
        if (!rc && !(rc = pi_bounds(&K.lo, &K.hi, w)) && !(rc = dyad_mul(&K.lo, &K.lo, a, w, 0)) && !(rc = dyad_mul(&K.hi, &K.hi, a, w, 1)) &&
            !(rc = dyad_shift(&K.lo, 1)) && !(rc = dyad_shift(&K.hi, 1)) && !(rc = dyad_sqrt(&K.lo, &K.lo, w, 0)) && !(rc = dyad_sqrt(&K.hi, &K.hi, w, 1)) &&
            !(rc = ivl_point(&c, &one)))
            rc = ivl_div(&K, &c, &K, w);
        /* E = erfcx(z) from erfcx at one point zm <= z.lo, shorter than z (Laplace's fraction's exact convergents grow
           with the point's length). erfcx(z) = (2 / sqrt(pi)) int over t > 0 of e**(-t**2 - 2 z t), so on z > 0
           (-1)**n erfcx^(n) is positive and falling, |erfcx'(z)| <= M1 = min(2, 1 / z**2) / sqrt(pi) and
           0 < erfcx''(z) <= 2 M2, M2 = min(1, 1 / (sqrt(pi) z**3)) (e**(-t**2) <= 1 in the integral). With
           d = z - zm in [d_lo, d_hi]: erfcx lies above its tangent at zm, so E.lo = E_m.lo + max(D1.lo, -M1(zm)) d_hi,
           D1 = erfcx'(zm) = 2 zm erfcx(zm) - 2 / sqrt(pi) from E_m; it falls, so E.hi = E_m.hi, or by Taylor's theorem
           E_m.hi + D1.hi d_lo + M2(zm) d_hi**2 where D1.hi < 0. zm is z.lo rounded down to (p + 24) / 2 + top(z) + 8
           bits for z < 2**24 (d_hi**2 M2 is then below 2**-(p + 20) of E), and to p + 40 bits beyond (the value is
           far there); erfcx(0) = 1. */
        int64_t tz = z.hi.m.n ? top_bit(&z.hi) + 1 : 0;
        dyad zm, dl, dh, sl, sh, m1, u2;
        dyad *zs[] = {&zm, &dl, &dh, &sl, &sh, &m1, &u2};
        for (size_t i = 0; i < sizeof zs / sizeof *zs; i++) dyad_init(zs[i]);
        if (!rc) rc = dyad_rnd(&zm, &z.lo, tz <= 24 ? (p + 24) / 2 + (tz > 0 ? tz : 0) + 8 : p + 40, 0);
        if (!rc && !zm.m.n && !(rc = dyad_copy(&E.lo, &one))) rc = dyad_copy(&E.hi, &one);
        else if (!rc) rc = special_ends(&E.lo, &E.hi, SP_ERFCX, &zm, p + 24);
        /* d_lo, d_hi exact; 1 / sqrt(pi)'s ends into sl (lower) and sh (upper) */
        if (!rc && !(rc = dyad_neg(&dh, &zm)) && !(rc = dyad_add_exact(&dl, &z.lo, &dh)) && !(rc = dyad_add_exact(&dh, &z.hi, &dh)) &&
            !(rc = sqrt_pi_bounds(&sl, &sh, w)) && !(rc = dyad_div(&t, &one, &sh, w, 0)) && !(rc = dyad_div(&sh, &one, &sl, w, 1)))
            rc = dyad_copy(&sl, &t);
        /* M1 and M2 at zm, rounded up (2 / sqrt(pi) where zm = 0) */
        if (!rc && !(rc = dyad_copy(&m1, &sh)) && !(rc = dyad_shift(&m1, 1)) && !(rc = dyad_copy(&u2, &one)) && zm.m.n) {
            if (!(rc = dyad_mul(&t, &zm, &zm, w, 0)) && !(rc = dyad_div(&t, &sh, &t, w, 1)) && dyad_cmp(&t, &m1) < 0) rc = dyad_copy(&m1, &t);
            if (!rc && !(rc = dyad_mul(&t, &zm, &zm, w, 0)) && !(rc = dyad_mul(&t, &t, &zm, w, 0)) && !(rc = dyad_div(&t, &sh, &t, w, 1)) && dyad_cmp(&t, &u2) < 0)
                rc = dyad_copy(&u2, &t);
        }
        /* the upper end: D1.hi = 2 (zm E_m.hi - 1 / sqrt(pi)) rounded up; where negative, E_m.hi + D1.hi d_lo + M2 d_hi**2 */
        if (!rc && !(rc = dyad_mul(&t, &zm, &E.hi, w, 1)) && !(rc = dyad_neg(&b, &sl)) && !(rc = dyad_add(&t, &t, &b, w, 1)) && dyad_sign(&t) < 0) {
            if (!(rc = dyad_shift(&t, 1)) && !(rc = dyad_mul(&t, &t, &dl, w, 1)) && !(rc = dyad_mul(&b, &dh, &dh, w, 1)) && !(rc = dyad_mul(&b, &b, &u2, w, 1)) &&
                !(rc = dyad_add(&t, &t, &b, w, 1)) && dyad_sign(&t) < 0)
                rc = dyad_add(&E.hi, &E.hi, &t, w, 1);
        }
        /* the lower end: max(D1.lo, -M1) d_hi, D1.lo = 2 (zm E_m.lo - 1 / sqrt(pi)) rounded down */
        if (!rc && !(rc = dyad_mul(&t, &zm, &E.lo, w, 0)) && !(rc = dyad_neg(&b, &sh)) && !(rc = dyad_add(&t, &t, &b, w, 0)) && !(rc = dyad_shift(&t, 1)) &&
            !(rc = dyad_neg(&b, &m1))) {
            if (dyad_cmp(&t, &b) < 0) rc = dyad_copy(&t, &b);
            if (!rc && dyad_sign(&t) < 0 && !(rc = dyad_mul(&t, &t, &dh, w, 0))) rc = dyad_add(&E.lo, &E.lo, &t, w, 0);
        }
        for (size_t i = 0; i < sizeof zs / sizeof *zs; i++) dyad_free(zs[i]);
        /* the bracket E / 2 +- K (S_N + [-R, R]), over D */
        if (!rc && !(rc = dyad_shift(&E.lo, -1)) && !(rc = dyad_shift(&E.hi, -1)) && !(rc = ivl_mul(&c, &K, &S, w)))
            rc = small_q ? ivl_add(&m, &E, &c, w) : ivl_sub(&m, &E, &c, w);
        /* D > 0: g_N(a) is near 1 wherever temme_terms finds terms; else V in (0, 1), to be refined */
        if (!rc && dyad_sign(&D.lo) <= 0) {
            if (!(rc = dyad_set_si(&V->lo, 0, 0))) rc = dyad_copy(&V->hi, &one);
            goto done;
        }
        if (!rc) rc = ivl_div(&m, &m, &D, w);
        /* V = e**(-z**2) m, decided far where its logarithm is below -IG_FAR */
        if (!rc && !(rc = dyad_neg(&L.lo, &z2.hi))) rc = dyad_neg(&L.hi, &z2.lo);
        if (!rc) rc = far_exp(V, far, &L, &m, 0, w);
    }
done:
    for (size_t i = 0; e && i < nr; i++) {
        ivl_free(&e[i]);
        ivl_free(&en[i]);
        ivl_free(&g[i]);
        ivl_free(&rec[i]);
    }
    for (size_t i = 0; u && i < nu; i++) {
        ivl_free(&u[i]);
        ivl_free(&un[i]);
    }
    free(e);
    free(en);
    free(g);
    free(rec);
    free(u);
    free(un);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_free(is[i]);
    return rc;
}

/* [r] = P(a, x) (q = 0) or Q(a, x) (q = 1) by Temme's expansion, for a > 0 and x > 0: the one it gives (Q for x >= a, P
   below) as it is, the other as 1 minus it; *far = 2 where the requested one is below 2**-LIMIT (r then unset), and the
   other within it of 1, below */
static int temme_value(ivl *r, int *far, int q, const dyad *a, const dyad *x, int64_t p) {
    ivl V;
    ivl_init(&V);
    int small_q = dyad_cmp(x, a) >= 0, vf = 0, rc = temme_small(&V, &vf, a, x, p);
    *far = 0;
    if (!rc && vf) {
        if (q == small_q) *far = 2;
        else rc = near_one(r, 1, p);
    } else if (!rc) {
        rc = q == small_q ? ivl_copy(r, &V) : one_minus(r, &V, p + 64);
    }
    ivl_free(&V);
    return rc;
}

/* [v] = P (q = 0) or Q (q = 1) by Temme's expansion where the methods above hand the element over, with *decided and *far
   set as igamma_bounds takes them: for a > 0 (they hand over nothing else) */
static int igamma_temme(ivl *v, int *decided, int *far, int *far_neg, int q, const dyad *a, const dyad *x, int64_t p) {
    if (dyad_sign(a) <= 0) return EXACTREF_UNDECIDED;
    int tf = 0, rc = temme_value(v, &tf, q, a, x, p);
    if (!rc && tf) {
        *decided = 1;
        *far = 2;
        *far_neg = 0;
    }
    return rc;
}

/* lo < v < hi for v = P(a, x) (q = 0) or Q(a, x) (q = 1), for finite dyadic a and x with x != 0, a not an integer <= 0,
   and a an integer >= 1 where x < 0 (Lemma I). *far = 1 where |v| is beyond 2**LIMIT and 2 where below 2**-LIMIT, with
   *far_neg its sign (lo and hi are then unset); *ok = 0 where this precision leaves that undecided (refine). */
int igamma_bounds(dyad *lo, dyad *hi, int *far, int *far_neg, int *ok, int q, const dyad *a, const dyad *x, int64_t p) {
    int64_t work = 0, w = working(p, a, x) + 24;
    ivl v;
    ivl_init(&v);
    dyad lim, a1;
    dyad_init(&lim);
    dyad_init(&a1);
    int straddle = 0, decided = 0, rc = 0;
    *far = 0;
    *far_neg = 0;
    *ok = 1;
    if (dyad_sign(x) > 0) {
        int direct_q = 0;
        if (!(rc = dyad_set_si(&lim, IG_FRACTION, 0)) && !(rc = dyad_set_si(&a1, 1, 0)) && !(rc = dyad_add_exact(&a1, a, &a1)))
            direct_q = dyad_cmp(x, &lim) >= 0 && dyad_cmp(x, &a1) >= 0;
        if (!rc && direct_q) {
            /* Q by the fraction, P = 1 - Q. A Q far from the format is decided by its bounds or its logarithm: P is
               then within 2**-LIMIT of 1 on Q's other side (Q small), or far with the other sign (Q large) */
            int qf = 0, qneg = 0, tm = 0;
            if (!(rc = q_fraction(&v, &qf, &qneg, &tm, a, x, p, &work)) && tm) {
                rc = igamma_temme(&v, &decided, far, far_neg, q, a, x, p);
            } else if (!rc && qf) {
                decided = 1;
                if (q || qf == 1) {
                    *far = qf;
                    *far_neg = q ? qneg : !qneg;
                } else {
                    rc = near_one(&v, !qneg, p);
                }
            } else if (!rc && !q) {
                rc = one_minus(&v, &v, w);
            }
        } else if (!rc && dyad_sign(a) > 0) {
            /* P by the series, Q = 1 - P; a P below 2**-LIMIT leaves Q within it of 1, below */
            int pf = 0, tm = 0;
            if (!(rc = p_series_positive(&v, &pf, &tm, a, x, p, &work)) && tm) {
                rc = igamma_temme(&v, &decided, far, far_neg, q, a, x, p);
            } else if (!rc && pf) {
                decided = 1;
                if (q && pf == 2) {
                    rc = near_one(&v, 1, p);
                } else {
                    *far = pf;
                    *far_neg = q;
                }
            } else if (!rc && q) {
                rc = one_minus(&v, &v, w);
            }
        } else if (!rc) {
            if (!(rc = p_series_negative(&v, far, far_neg, q, a, x, p, &work))) {
                decided = *far != 0;
                if (*far == -1) *far = 0;
                if (!decided && q) rc = one_minus(&v, &v, w);
            }
        }
    } else if (!(rc = p_series_left(&v, far, far_neg, q, a, x, p, &work))) {
        decided = *far != 0;
        if (*far == -1) *far = 0;
        if (!decided && q) rc = one_minus(&v, &v, w);
    }
    /* the value's magnitude against 2**+-LIMIT, unless the bounds decided it */
    if (!rc && !decided) magnitude_of(far, far_neg, &straddle, &v);
    if (!rc && straddle) *ok = 0;
    if (!rc && !*far && !straddle && !(rc = dyad_copy(lo, &v.lo))) rc = dyad_copy(hi, &v.hi);
    ivl_free(&v);
    dyad_free(&lim);
    dyad_free(&a1);
    return rc;
}

/* lo < D < hi for P's derivative in x, D = x**(a - 1) e**(-x) / Gamma(a) (x > 0), or (-t)**(a - 1) e**t / Gamma(a) for x = -t < 0
   and an integer a >= 1, at finite dyadic a and x != 0 with a not an integer <= 0; *far and *far_neg as igamma_bounds'. */
int igamma_derivative_bounds(dyad *lo, dyad *hi, int *far, int *far_neg, int *ok, const dyad *a, const dyad *x, int64_t p) {
    int64_t w = working(p, a, x) + 24;
    dyad t, one;
    dyad_init(&t);
    dyad_init(&one);
    ivl L, lx, c, lg, v;
    ivl *is[] = {&L, &lx, &c, &lg, &v};
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_init(is[i]);
    int left = dyad_sign(x) < 0, straddle = 0, rc = dyad_set_si(&one, 1, 0);
    *ok = 1;
    *far = 0;
    if (!rc) rc = left ? dyad_neg(&t, x) : dyad_copy(&t, x);
    *far_neg = left ? !floor_odd(a) : gamma_negative(a); /* (-1)**(a - 1) on the left */
    /* log |D| = (a - 1) log t -+ t - log |Gamma(a)| */
    if (!rc) rc = ivl_log(&lx, &t, w);
    if (!rc && !(rc = dyad_neg(&one, &one)) && !(rc = dyad_add_exact(&one, a, &one)) && !(rc = ivl_point(&c, &one))) rc = ivl_mul(&L, &lx, &c, w); /* (a - 1) log t */
    if (!rc && !(rc = ivl_point(&c, x))) rc = ivl_sub(&L, &L, &c, w); /* - x: + t on the left */
    if (!rc && !(rc = ivl_lgamma(&lg, a, w))) rc = ivl_sub(&L, &L, &lg, w);
    if (!rc) rc = far_exp(&v, far, &L, NULL, *far_neg, w);
    if (!rc && !*far) magnitude_of(far, far_neg, &straddle, &v);
    if (!rc && straddle) *ok = 0;
    if (!rc && !*far && !straddle && !(rc = dyad_copy(lo, &v.lo))) rc = dyad_copy(hi, &v.hi);
    dyad_free(&t);
    dyad_free(&one);
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_free(is[i]);
    return rc;
}
