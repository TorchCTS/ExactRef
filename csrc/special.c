/* The special functions' enclosures (internal; foundations.md, Lemma D): sqrt(pi), erf by its series below 7, erfc by
   Laplace's continued fraction from 7, and the ends of erf, erfc, and erf's derivative factor 2 / sqrt(pi) e**(-x x)
   that elementary.c rounds. Every operation is rounded down for a lower bound and up for an upper one. */
#include <stdlib.h>

#include "exactref.h"

/* lo <= sqrt(pi) <= hi (Lemma D, 1): Lemma M's ends at p + 4 bits, each square root rounded outward */
int sqrt_pi_bounds(dyad *lo, dyad *hi, int64_t p) {
    dyad a, b;
    dyad_init(&a);
    dyad_init(&b);
    int rc = pi_bounds(&a, &b, p + 4);
    if (!rc && !(rc = dyad_sqrt(lo, &a, p + 4, 0))) rc = dyad_sqrt(hi, &b, p + 4, 1);
    dyad_free(&a);
    dyad_free(&b);
    return rc;
}

/* r = round(t * m * 2**e / d) to the side, for integers t >= 0, m > 0, d > 0: the shift and the division each floored
   (or ceiled), which composes to the floor (or ceiling) of the quotient */
static int scaled_step(bigint *r, const bigint *t, const bigint *m, int64_t e, uint64_t d, int up) {
    int rc = big_mul(r, t, m);
    if (!rc) rc = e >= 0 ? big_shl(r, r, e) : big_shr(r, r, -e, up);
    if (!rc) rc = big_div_word(r, r, d, up);
    return rc;
}

/* sl < S < su for a dyadic 0 < x < 7, at p bits (Lemma D, 2): S the series of positive terms t_0 = x,
   t_k = t_(k - 1) 2 x**2 / (2k + 1), summed in fixed point with F fractional bits through the first t_n past which
   every ratio is at most 1/2 and U_n <= 2**-(p + 6) of the lower sum so far, the tail bounded by U_n */
static int series_sum(dyad *sl, dyad *su, const dyad *x, int64_t p) {
    int64_t w = p + 16, t = top_bit(x), F = w + 8 + 24 + (t < 0 ? -t : 0);
    bigint L, U, SL, SU, m2, chk;
    dyad four_x2, bound;
    bigint *bigs[] = {&L, &U, &SL, &SU, &m2, &chk};
    dyad *dyads[] = {&four_x2, &bound};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_init(dyads[i]);
    /* 2 x**2 = m2 2**e2 */
    int64_t e2 = 2 * x->e + 1;
    int rc = big_mul(&m2, &x->m, &x->m);
    if (!rc) rc = dyad_to_fixed(&L, x, F, 0);
    if (!rc) rc = dyad_to_fixed(&U, x, F, 1);
    if (!rc) rc = big_copy(&SL, &L);
    if (!rc) rc = big_copy(&SU, &U);
    /* 4 x**2 = 2 (2 x**2) */
    if (!rc) rc = dyad_from_big(&four_x2, &m2, e2 + 1);
    for (uint64_t k = 1; !rc; k++) {
        if (k > ((uint64_t)1 << 40)) {
            rc = EXACTREF_INTERNAL;
            break;
        }
        if ((rc = scaled_step(&L, &L, &m2, e2, 2 * k + 1, 0)) || (rc = scaled_step(&U, &U, &m2, e2, 2 * k + 1, 1))) break;
        if ((rc = big_add(&SL, &SL, &L)) || (rc = big_add(&SU, &SU, &U))) break;
        /* every later ratio 2 x**2 / (2j + 1), j > k, is at most 1/2 once 2k + 3 >= 4 x**2 */
        if ((rc = dyad_set_si(&bound, (int64_t)(2 * k + 3), 0))) break;
        if (dyad_cmp(&bound, &four_x2) < 0) continue;
        if ((rc = big_shl(&chk, &U, p + 6))) break;
        if (big_cmp_mag(&chk, &SL) <= 0) {
            rc = big_add(&SU, &SU, &U); /* the tail is at most t_n */
            break;
        }
    }
    if (!rc) rc = dyad_from_big(sl, &SL, -F);
    if (!rc) rc = dyad_from_big(su, &SU, -F);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_free(dyads[i]);
    return rc;
}

/* lo < erf(x) < hi for a dyadic 0 < x < 7, at p bits (Lemma D, 2): (2 / sqrt(pi)) e**(-x x) S */
int erf_series(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    int64_t w = p + 16;
    dyad sl, su, e_lo, e_hi, r_lo, r_hi, nx2;
    dyad *dyads[] = {&sl, &su, &e_lo, &e_hi, &r_lo, &r_hi, &nx2};
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_init(dyads[i]);
    int rc = series_sum(&sl, &su, x, p);
    /* e**(-x x) by Lemma X, and sqrt(pi) */
    if (!rc && !(rc = dyad_mul_exact(&nx2, x, x))) rc = dyad_neg(&nx2, &nx2);
    if (!rc) rc = exp_end(&e_lo, &nx2, w, 0);
    if (!rc) rc = exp_end(&e_hi, &nx2, w, 1);
    if (!rc) rc = sqrt_pi_bounds(&r_lo, &r_hi, w);
    if (!rc && !(rc = dyad_mul(lo, &sl, &e_lo, w, 0)) && !(rc = dyad_div(lo, lo, &r_hi, w, 0))) rc = dyad_shift(lo, 1);
    if (!rc && !(rc = dyad_mul(hi, &su, &e_hi, w, 1)) && !(rc = dyad_div(hi, hi, &r_lo, w, 1))) rc = dyad_shift(hi, 1);
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_free(dyads[i]);
    return rc;
}

/* kl < K < kh for a dyadic x >= 7, at about p bits (Lemma D, 3): Laplace's continued fraction
   1 / (x + (1/2) / (x + 1 / (x + ...))) with partial numerators 1, 1/2, 1, 3/2, ..., between its two last convergents
   once |K_n - K_(n - 1)| <= 2**-(p + 6) K_n. The convergents are exact: A_n / B_n from A_(-1) = 1, A_0 = 0,
   B_(-1) = 0, B_0 = 1, and |K_n - K_(n - 1)| = prod a_i / (B_n B_(n - 1)). Rounded outward at w = p + 16 bits. */
static int laplace_k(dyad *kl, dyad *kh, const dyad *x, int64_t p) {
    int64_t w = p + 16;
    dyad Ap, A, Bp, B, An, Bn, ak, prod, t, rhs, k_lo[2], k_hi[2];
    dyad *dyads[] = {&Ap, &A, &Bp, &B, &An, &Bn, &ak, &prod, &t, &rhs, &k_lo[0], &k_lo[1], &k_hi[0], &k_hi[1]};
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_init(dyads[i]);
    int rc = dyad_set_si(&Ap, 1, 0), done = 0;
    if (!rc) rc = dyad_set_si(&A, 0, 0);
    if (!rc) rc = dyad_set_si(&Bp, 0, 0);
    if (!rc) rc = dyad_set_si(&B, 1, 0);
    if (!rc) rc = dyad_set_si(&prod, 1, 0);
    for (int64_t k = 1; !rc && !done; k++) {
        if (k > ((int64_t)1 << 40)) {
            rc = EXACTREF_INTERNAL;
            break;
        }
        /* a_1 = 1, a_k = (k - 1) / 2 */
        if ((rc = k == 1 ? dyad_set_si(&ak, 1, 0) : dyad_set_si(&ak, k - 1, -1))) break;
        if ((rc = dyad_mul_exact(&An, x, &A)) || (rc = dyad_mul_exact(&t, &ak, &Ap)) || (rc = dyad_add_exact(&An, &An, &t))) break;
        if ((rc = dyad_mul_exact(&Bn, x, &B)) || (rc = dyad_mul_exact(&t, &ak, &Bp)) || (rc = dyad_add_exact(&Bn, &Bn, &t))) break;
        if ((rc = dyad_mul_exact(&prod, &prod, &ak))) break;
        if (k >= 2) {
            /* stop when prod a_i <= 2**-(p + 6) A_n B_(n - 1) */
            if ((rc = dyad_mul_exact(&rhs, &An, &B)) || (rc = dyad_shift(&rhs, -(p + 6)))) break;
            done = dyad_cmp(&prod, &rhs) <= 0;
        }
        if ((rc = dyad_copy(&Ap, &A)) || (rc = dyad_copy(&A, &An)) || (rc = dyad_copy(&Bp, &B)) || (rc = dyad_copy(&B, &Bn))) break;
    }
    /* K lies strictly between K_(n - 1) = Ap / Bp and K_n = A / B */
    if (!rc && !(rc = dyad_div(&k_lo[0], &Ap, &Bp, w, 0)) && !(rc = dyad_div(&k_hi[0], &Ap, &Bp, w, 1)) && !(rc = dyad_div(&k_lo[1], &A, &B, w, 0)))
        rc = dyad_div(&k_hi[1], &A, &B, w, 1);
    if (!rc) rc = dyad_copy(kl, dyad_cmp(&k_lo[0], &k_lo[1]) < 0 ? &k_lo[0] : &k_lo[1]);
    if (!rc) rc = dyad_copy(kh, dyad_cmp(&k_hi[0], &k_hi[1]) > 0 ? &k_hi[0] : &k_hi[1]);
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_free(dyads[i]);
    return rc;
}

/* lo < erfc(x) < hi for a dyadic x >= 7, at p bits (Lemma D, 3): e**(-x x) K / sqrt(pi) */
int erfc_fraction(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    int64_t w = p + 16;
    dyad kl, kh, e_lo, e_hi, r_lo, r_hi, nx2;
    dyad *dyads[] = {&kl, &kh, &e_lo, &e_hi, &r_lo, &r_hi, &nx2};
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_init(dyads[i]);
    int rc = laplace_k(&kl, &kh, x, p);
    if (!rc && !(rc = dyad_mul_exact(&nx2, x, x))) rc = dyad_neg(&nx2, &nx2);
    if (!rc) rc = exp_end(&e_lo, &nx2, w, 0);
    if (!rc) rc = exp_end(&e_hi, &nx2, w, 1);
    if (!rc) rc = sqrt_pi_bounds(&r_lo, &r_hi, w);
    if (!rc && !(rc = dyad_mul(lo, &kl, &e_lo, w, 0))) rc = dyad_div(lo, lo, &r_hi, w, 0);
    if (!rc && !(rc = dyad_mul(hi, &kh, &e_hi, w, 1))) rc = dyad_div(hi, hi, &r_lo, w, 1);
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_free(dyads[i]);
    return rc;
}

/* lo < erfcx(x) < hi for a dyadic x > 0, at p bits (erfcx.md, 1 and 2): K / sqrt(pi) from 7, and
   e**(x x) - (2 / sqrt(pi)) S below 7 with its terms at p + 80 bits (the difference is above erfcx(7) > 2**-4, e**(x x)
   below e**49 < 2**71) */
static int erfcx_positive(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    int64_t w = p + 16;
    dyad two, a_lo, a_hi, b_lo, b_hi, r_lo, r_hi, x2, t;
    dyad *dyads[] = {&two, &a_lo, &a_hi, &b_lo, &b_hi, &r_lo, &r_hi, &x2, &t};
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_init(dyads[i]);
    int rc = dyad_set_si(&two, 7, 0); /* the handover point, 7 */
    if (!rc && dyad_cmp(x, &two) >= 0) {
        if (!(rc = laplace_k(&a_lo, &a_hi, x, p)) && !(rc = sqrt_pi_bounds(&r_lo, &r_hi, w)) && !(rc = dyad_div(lo, &a_lo, &r_hi, w, 0)))
            rc = dyad_div(hi, &a_hi, &r_lo, w, 1);
    } else if (!rc) {
        /* a = e**(x x), b = (2 / sqrt(pi)) S */
        if (!(rc = dyad_mul_exact(&x2, x, x)) && !(rc = exp_end(&a_lo, &x2, w + 80, 0)) && !(rc = exp_end(&a_hi, &x2, w + 80, 1)) &&
            !(rc = series_sum(&b_lo, &b_hi, x, p + 80)) && !(rc = sqrt_pi_bounds(&r_lo, &r_hi, w + 80)) && !(rc = dyad_div(&b_lo, &b_lo, &r_hi, w + 80, 0)) &&
            !(rc = dyad_div(&b_hi, &b_hi, &r_lo, w + 80, 1)) && !(rc = dyad_shift(&b_lo, 1)) && !(rc = dyad_shift(&b_hi, 1)) && !(rc = dyad_neg(&t, &b_hi)) &&
            !(rc = dyad_add(lo, &a_lo, &t, w, 0)) && !(rc = dyad_neg(&t, &b_lo)))
            rc = dyad_add(hi, &a_hi, &t, w, 1);
    }
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_free(dyads[i]);
    return rc;
}

/* lo < erfcx(x) < hi for a dyadic x < 0 with x**2 < 2**21, at p bits (erfcx.md, 3): 2 e**(x x) - erfcx(-x) */
static int erfcx_negative(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    int64_t w = p + 16;
    dyad a, x2, e_lo, e_hi, c_lo, c_hi, t;
    dyad *dyads[] = {&a, &x2, &e_lo, &e_hi, &c_lo, &c_hi, &t};
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_init(dyads[i]);
    int rc = dyad_neg(&a, x);
    if (!rc && !(rc = dyad_mul_exact(&x2, x, x)) && !(rc = exp_end(&e_lo, &x2, w, 0)) && !(rc = exp_end(&e_hi, &x2, w, 1)) &&
        !(rc = erfcx_positive(&c_lo, &c_hi, &a, p)) && !(rc = dyad_shift(&e_lo, 1)) && !(rc = dyad_shift(&e_hi, 1)) && !(rc = dyad_neg(&t, &c_hi)) &&
        !(rc = dyad_add(lo, &e_lo, &t, w, 0)) && !(rc = dyad_neg(&t, &c_lo)))
        rc = dyad_add(hi, &e_hi, &t, w, 1);
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_free(dyads[i]);
    return rc;
}

/* The magnitude of erf(x) (SP_ERF), of erfc(x) (SP_ERFC), of erf's derivative factor 2 / sqrt(pi) e**(-x x)
   (SP_DERF), of erfcx(x) (SP_ERFCX), or of erfcx's derivative 2 x erfcx(x) - 2 / sqrt(pi) (SP_DERFCX, negative) for a
   finite dyadic x (x != 0 for erf and erfcx), as lo < value < hi at about p bits (Lemma D, 4 and 5; erfcx.md). Past
   the format (x**2 >= 2**21): erfc of x > 0 and erf's factor are one point beyond every format below, erfcx and its
   derivative of x < 0 one beyond every format above; erf's magnitude is in [1 - 2**-p, 1] and erfc of x < 0 in
   [2 - 2**(1 - p), 2]. */
int special_ends(dyad *lo, dyad *hi, int which, const dyad *x, int64_t p) {
    int64_t w = p + 16;
    dyad a, a2, c_lo, c_hi, one, two, t;
    dyad *dyads[] = {&a, &a2, &c_lo, &c_hi, &one, &two, &t};
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_init(dyads[i]);
    int negative = dyad_sign(x) < 0, rc = dyad_abs(&a, x);
    if (!rc) rc = dyad_mul_exact(&a2, &a, &a);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_set_si(&two, 2, 0);
    if (!rc) rc = dyad_set_si(&t, 7, 0); /* the series' end, 7, for comparisons with a */
    int far = !rc && a.m.n && top_bit(&a2) >= 21, small = !rc && dyad_cmp(&a, &t) < 0;
    if (rc) goto done;
    if (which == SP_ERFCX || which == SP_DERFCX) {
        dyad e_lo, e_hi, k_lo, k_hi, ax;
        dyad_init(&e_lo);
        dyad_init(&e_hi);
        dyad_init(&k_lo);
        dyad_init(&k_hi);
        dyad_init(&ax);
        if (negative && far) {
            /* e**(x x) past 2**LIMIT: both are one point beyond every format above */
            if (!(rc = dyad_set_si(lo, 1, 4 * EXACT_LIMIT))) rc = dyad_copy(hi, lo);
        } else if (which == SP_ERFCX) {
            rc = negative ? erfcx_negative(lo, hi, x, p) : erfcx_positive(lo, hi, x, p);
        } else if (negative) {
            /* |D| = 2 |x| erfcx(x) + 2 / sqrt(pi): no cancellation */
            if (!(rc = erfcx_negative(&e_lo, &e_hi, x, w)) && !(rc = sqrt_pi_bounds(&c_lo, &c_hi, w)) && !(rc = dyad_div(&k_lo, &two, &c_hi, w, 0)) &&
                !(rc = dyad_div(&k_hi, &two, &c_lo, w, 1)) && !(rc = dyad_mul(&e_lo, &e_lo, &a, w, 0)) &&
                !(rc = dyad_mul(&e_hi, &e_hi, &a, w, 1)) && !(rc = dyad_shift(&e_lo, 1)) && !(rc = dyad_shift(&e_hi, 1)) &&
                !(rc = dyad_add(lo, &e_lo, &k_lo, w, 0)))
                rc = dyad_add(hi, &e_hi, &k_hi, w, 1);
        } else {
            /* |D| = 2 / sqrt(pi) - 2 x erfcx(x), x >= 0: the difference cancels as x grows (|D| about 1 / (sqrt(pi) x**2)),
               so erfcx and 2 / sqrt(pi) are taken 2 top(x) + 8 bits finer */
            int64_t t2 = a.m.n ? top_bit(&a) + 1 : 0, extra = 2 * (t2 > 0 ? t2 : 0) + 8, wx = w + extra; /* top(x) = top_bit + 1 */
            if (!(rc = sqrt_pi_bounds(&c_lo, &c_hi, wx)) && !(rc = dyad_div(&k_lo, &two, &c_hi, wx, 0)) && !(rc = dyad_div(&k_hi, &two, &c_lo, wx, 1))) {
                if (!a.m.n) {
                    if (!(rc = dyad_copy(lo, &k_lo))) rc = dyad_copy(hi, &k_hi);
                } else if (!(rc = erfcx_positive(&e_lo, &e_hi, &a, p + extra)) && !(rc = dyad_mul(&e_lo, &e_lo, &a, wx, 0)) && !(rc = dyad_mul(&e_hi, &e_hi, &a, wx, 1)) &&
                           !(rc = dyad_shift(&e_lo, 1)) && !(rc = dyad_shift(&e_hi, 1)) && !(rc = dyad_neg(&ax, &e_hi)) && !(rc = dyad_add(lo, &k_lo, &ax, w, 0)) &&
                           !(rc = dyad_neg(&ax, &e_lo))) {
                    rc = dyad_add(hi, &k_hi, &ax, w, 1);
                }
            }
        }
        dyad_free(&e_lo);
        dyad_free(&e_hi);
        dyad_free(&k_lo);
        dyad_free(&k_hi);
        dyad_free(&ax);
    } else if (which == SP_DERF) {
        if (far) {
            if (!(rc = dyad_set_si(lo, 1, -4 * EXACT_LIMIT))) rc = dyad_copy(hi, lo);
        } else {
            dyad n2;
            dyad_init(&n2);
            if (!(rc = dyad_neg(&n2, &a2)) && !(rc = exp_end(lo, &n2, w, 0)) && !(rc = exp_end(hi, &n2, w, 1)) && !(rc = sqrt_pi_bounds(&c_lo, &c_hi, w)) &&
                !(rc = dyad_div(lo, lo, &c_hi, w, 0)) && !(rc = dyad_div(hi, hi, &c_lo, w, 1)) && !(rc = dyad_shift(lo, 1)))
                rc = dyad_shift(hi, 1);
            dyad_free(&n2);
        }
    } else if (which == SP_ERF) {
        if (far) {
            /* 1 - erfc, with erfc below 2**-LIMIT */
            if (!(rc = dyad_set_si(hi, 1, 0)) && !(rc = dyad_set_si(&t, -1, -p))) rc = dyad_add_exact(lo, hi, &t);
        } else if (small) {
            rc = erf_series(lo, hi, &a, p);
        } else if (!(rc = erfc_fraction(&c_lo, &c_hi, &a, w))) {
            /* erf = 1 - erfc, erfc < erfc(7) < 2**-74 */
            if (!(rc = dyad_neg(&t, &c_hi)) && !(rc = dyad_add(lo, &one, &t, w, 0)) && !(rc = dyad_neg(&t, &c_lo))) rc = dyad_add(hi, &one, &t, w, 1);
        }
    } else if (!negative) {
        /* erfc of x > 0 (x = 0 is exact: 1) */
        if (far) {
            if (!(rc = dyad_set_si(lo, 1, -4 * EXACT_LIMIT))) rc = dyad_copy(hi, lo);
        } else if (small) {
            /* 1 - erf, erf at w + 80 bits: erfc > erfc(7) > 2**-75 */
            if (!(rc = erf_series(&c_lo, &c_hi, &a, w + 80)) && !(rc = dyad_neg(&t, &c_hi)) && !(rc = dyad_add(lo, &one, &t, w, 0)) && !(rc = dyad_neg(&t, &c_lo)))
                rc = dyad_add(hi, &one, &t, w, 1);
        } else {
            rc = erfc_fraction(lo, hi, &a, p);
        }
    } else {
        /* erfc of x < 0: 1 + erf(|x|) = 2 - erfc(|x|), in (1, 2) */
        if (far) {
            if (!(rc = dyad_set_si(hi, 2, 0)) && !(rc = dyad_set_si(&t, -1, 1 - p))) rc = dyad_add_exact(lo, hi, &t);
        } else if (small) {
            if (!(rc = erf_series(&c_lo, &c_hi, &a, w)) && !(rc = dyad_add(lo, &one, &c_lo, w, 0))) rc = dyad_add(hi, &one, &c_hi, w, 1);
        } else if (!(rc = erfc_fraction(&c_lo, &c_hi, &a, w)) && !(rc = dyad_neg(&t, &c_hi)) && !(rc = dyad_add(lo, &two, &t, w, 0)) && !(rc = dyad_neg(&t, &c_lo))) {
            rc = dyad_add(hi, &two, &t, w, 1);
        }
    }
done:
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_free(dyads[i]);
    return rc;
}

/* ---- log Gamma and psi_n (foundations.md, Lemmas G and H) ---- */

/* Tangent numbers T_1 .. T_n (tan's derivatives of odd order at 0: 1, 2, 16, 272, ...) by Brent and Harvey's
   integer recurrence ("Fast computation of Bernoulli, Tangent and Secant numbers", 2011, Algorithm TangentNumbers):
   B_2k = (-1)**(k - 1) 2k T_k / (2**2k (2**2k - 1)), so the series need no fractions. t[k] is T_k, t[0] unused. */
typedef struct {
    bigint *t;
    int64_t n;
} tangents;

static void tangents_free(tangents *tn) {
    for (int64_t k = 0; tn->t && k <= tn->n; k++) big_free(&tn->t[k]);
    free(tn->t);
    tn->t = NULL;
    tn->n = 0;
}

/* T_1 .. T_n afresh (the old ones freed: a bigint keeps its small storage inside itself and is never moved) */
static int tangents_make(tangents *tn, int64_t n) {
    tangents_free(tn);
    tn->t = malloc((size_t)(n + 1) * sizeof *tn->t);
    if (!tn->t) return EXACTREF_NOMEM;
    tn->n = n;
    for (int64_t k = 0; k <= n; k++) big_init(&tn->t[k]);
    bigint a, b, c;
    big_init(&a);
    big_init(&b);
    big_init(&c);
    int rc = big_set_si(&tn->t[1], 1);
    for (int64_t k = 2; !rc && k <= n; k++)
        if (!(rc = big_set_si(&c, k - 1))) rc = big_mul(&tn->t[k], &tn->t[k - 1], &c);
    for (int64_t k = 2; !rc && k <= n; k++)
        for (int64_t j = k; !rc && j <= n; j++) {
            /* T_j = (j - k) T_(j-1) + (j - k + 2) T_j */
            if (!(rc = big_set_si(&c, j - k)) && !(rc = big_mul(&a, &tn->t[j - 1], &c)) && !(rc = big_set_si(&c, j - k + 2)) &&
                !(rc = big_mul(&b, &tn->t[j], &c)))
                rc = big_add(&tn->t[j], &a, &b);
        }
    big_free(&a);
    big_free(&b);
    big_free(&c);
    return rc;
}

/* [lo, hi] = y**e for a dyadic y > 0, each product rounded outward at w bits (y**0 = 1) */
static int pow_bounds(dyad *lo, dyad *hi, const dyad *y, int64_t e, int64_t w) {
    dyad bl, bh;
    dyad_init(&bl);
    dyad_init(&bh);
    int rc = dyad_set_si(lo, 1, 0);
    if (!rc) rc = dyad_set_si(hi, 1, 0);
    if (!rc) rc = dyad_copy(&bl, y);
    if (!rc) rc = dyad_copy(&bh, y);
    while (!rc && e > 0) {
        if (e & 1) {
            if (!(rc = dyad_mul(lo, lo, &bl, w, 0))) rc = dyad_mul(hi, hi, &bh, w, 1);
        }
        e >>= 1;
        if (!rc && e > 0 && !(rc = dyad_mul(&bl, &bl, &bl, w, 0))) rc = dyad_mul(&bh, &bh, &bh, w, 1);
    }
    dyad_free(&bl);
    dyad_free(&bh);
    return rc;
}

/* [lo, hi] += [a, b], rounded outward at w bits */
static int box_add(dyad *lo, dyad *hi, const dyad *a, const dyad *b, int64_t w) {
    int rc = dyad_add(lo, lo, a, w, 0);
    return rc ? rc : dyad_add(hi, hi, b, w, 1);
}

/* The least m >= 0 with x + m >= max(10, q / 3, n + 10), as a count, and y = x + m */
static int shift_to(int64_t *m, dyad *y, const dyad *x, int64_t q, int n) {
    int64_t target = q / 3 > 10 ? q / 3 : 10;
    if (n + 10 > target) target = n + 10;
    dyad t;
    dyad_init(&t);
    int rc = dyad_set_si(&t, target, 0);
    *m = 0;
    if (!rc && dyad_cmp(x, &t) < 0) {
        /* m = ceil(target - x) */
        dyad d;
        dyad_init(&d);
        bigint c;
        big_init(&c);
        if (!(rc = dyad_neg(&d, x)) && !(rc = dyad_add_exact(&d, &d, &t)) && !(rc = dyad_to_fixed(&c, &d, 0, 1)))
            *m = c.n ? (int64_t)c.w[0] : 0;
        big_free(&c);
        dyad_free(&d);
    }
    if (!rc && !(rc = dyad_set_si(&t, *m, 0))) rc = dyad_add_exact(y, x, &t);
    dyad_free(&t);
    return rc;
}

/* r = lo (lo + 1) ... hi for 1 <= lo <= hi, by halves, so that the large products are of balanced sizes */
static int range_product(bigint *r, int64_t lo, int64_t hi) {
    bigint b;
    big_init(&b);
    int rc = 0;
    if (hi - lo < 16) {
        rc = big_set_si(r, lo);
        for (int64_t i = lo + 1; !rc && i <= hi; i++)
            if (!(rc = big_set_si(&b, i))) rc = big_mul(r, r, &b);
    } else {
        int64_t mid = lo + (hi - lo) / 2;
        if (!(rc = range_product(r, lo, mid)) && !(rc = range_product(&b, mid + 1, hi))) rc = big_mul(r, r, &b);
    }
    big_free(&b);
    return rc;
}

/* r = n! for n >= 0 */
static int factorial(bigint *r, int64_t n) { return n < 2 ? big_set_si(r, 1) : range_product(r, 2, n); }

/* The asymptotic series' bracket for y >= the shift's target (Lemmas G and H), in dyadic intervals at w bits:
   kind 0 (log Gamma): -y + sum B_2k / (2k (2k - 1) y**(2k - 1)),
   kind 3 (log Gamma*): the same sum without -y,
   kind 1 (psi_0):     -1 / (2 y) - sum B_2k / (2k y**(2k)),
   kind 2 (psi_n, n >= 1, without its sign (-1)**(n + 1)): (n - 1)! / y**n + n! / (2 y**(n + 1))
                        + sum B_2k (2k + n - 1)! / ((2k)! y**(2k + n)),
   summed through the first N whose next term is at most 2**-(p + 8) of `scale` (> 0) in magnitude. The value lies
   strictly between the sums through N and N + 1 (the series envelops it), so [lo, hi] holds it strictly: the sum's
   interval, and on the next term's side that interval plus the term's. With |B_2k| = 2k T_k / (2**2k (2**2k - 1)),
   the terms' magnitudes are T_k / (2**2k (2**2k - 1) D y**j): D = 2k - 1 and j = 2k - 1 (kind 0), D = 1 and j = 2k
   (kind 1), and T_k Q_k / (2**2k (2**2k - 1) y**(2k + n)) with Q_k = 2k (2k + 1) ... (2k + n - 1) (kind 2); their
   signs (-1)**(k - 1), (-1)**k, (-1)**(k - 1) (kind 3 as kind 0). fnm1 is (n - 1)! for kind 2 (unused otherwise). */
static int series_bracket(dyad *lo, dyad *hi, int kind, int n, const dyad *y, int64_t p, const dyad *scale, const bigint *fnm1) {
    int64_t w = p + 32;
    int star = kind == 3;
    if (star) kind = 0;
    tangents tn = {NULL, 0};
    dyad s0, s1, yl, yh, y2, num, den, m0, m1, t, bound, last;
    dyad *ds[] = {&s0, &s1, &yl, &yh, &y2, &num, &den, &m0, &m1, &t, &bound, &last};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    bigint q, c, d;
    big_init(&q);
    big_init(&c);
    big_init(&d);
    int rc = dyad_mul_exact(&y2, y, y);
    /* the stopping bound 2**-(p + 8) scale */
    if (!rc && !(rc = dyad_copy(&bound, scale))) rc = dyad_shift(&bound, -(p + 8));
    /* the sum's first part */
    if (!rc && kind == 0 && !(rc = star ? dyad_set_si(&s0, 0, 0) : dyad_neg(&s0, y))) rc = dyad_copy(&s1, &s0);
    if (!rc && kind == 1) {
        /* -1 / (2 y) */
        if (!(rc = dyad_set_si(&t, -1, 0)) && !(rc = dyad_copy(&den, y)) && !(rc = dyad_shift(&den, 1)) && !(rc = dyad_div(&s0, &t, &den, w, 0)))
            rc = dyad_div(&s1, &t, &den, w, 1);
    }
    if (!rc && kind == 2) {
        /* (n - 1)! / y**n + n! / (2 y**(n + 1)) = A (1 + n / (2 y)), A = (n - 1)! / y**n */
        rc = dyad_from_big(&num, fnm1, 0);
        if (!rc && !(rc = pow_bounds(&yl, &yh, y, n, w)) && !(rc = dyad_div(&s0, &num, &yh, w, 0)) &&
            !(rc = dyad_div(&s1, &num, &yl, w, 1)) && !(rc = dyad_set_si(&t, n, -1)) && !(rc = dyad_div(&t, &t, y, w, 0)) &&
            !(rc = dyad_set_si(&m0, 1, 0)) && !(rc = dyad_add(&m0, &m0, &t, w, 0)) && !(rc = dyad_mul(&s0, &s0, &m0, w, 0)) &&
            !(rc = dyad_set_si(&t, n, -1)) && !(rc = dyad_div(&t, &t, y, w, 1)) && !(rc = dyad_set_si(&m1, 1, 0)) && !(rc = dyad_add(&m1, &m1, &t, w, 1)))
            rc = dyad_mul(&s1, &s1, &m1, w, 1);
        /* Q_1 = 2 3 ... (n + 1) = (n + 1)! = (n - 1)! n (n + 1) */
        if (!rc && !(rc = big_set_si(&c, (int64_t)n * (n + 1)))) rc = big_mul(&q, fnm1, &c);
    }
    /* y**j for the first term */
    if (!rc) rc = pow_bounds(&yl, &yh, y, kind == 0 ? 1 : kind == 1 ? 2 : 2 + (int64_t)n, w);
    if (!rc) rc = tangents_make(&tn, 16);
    int found = 0, rising = 0;
    for (int64_t k = 1; !rc && !found; k++) {
        if (k > 1000000) {
            rc = EXACTREF_INTERNAL;
            break;
        }
        if (k > tn.n && (rc = tangents_make(&tn, 2 * tn.n))) break;
        /* Q_k from Q_(k-1): times (2k + n - 2) (2k + n - 1) / ((2k - 2) (2k - 1)), exact */
        if (kind == 2 && k > 1) {
            int exact;
            if ((rc = big_set_si(&c, (2 * k + n - 2) * (2 * k + n - 1))) || (rc = big_mul(&q, &q, &c)) || (rc = big_set_si(&c, (2 * k - 2) * (2 * k - 1))) ||
                (rc = big_divmod(&d, &exact, &q, &c)) || (rc = big_copy(&q, &d)))
                break;
            if (!exact) {
                rc = EXACTREF_INTERNAL;
                break;
            }
        }
        /* the magnitude [m0, m1] = num / (den y**j), den = (2**2k - 1) D, and num times 2**-2k */
        if (kind == 2) {
            if ((rc = big_mul(&d, &tn.t[k], &q)) || (rc = dyad_from_big(&num, &d, -2 * k))) break;
        } else if ((rc = dyad_from_big(&num, &tn.t[k], -2 * k))) {
            break;
        }
        if ((rc = big_set_si(&c, 1)) || (rc = big_shl(&c, &c, 2 * k)) || (rc = big_set_si(&d, -1)) || (rc = big_add(&c, &c, &d))) break;
        if (kind == 0 && ((rc = big_set_si(&d, 2 * k - 1)) || (rc = big_mul(&c, &c, &d)))) break;
        if ((rc = dyad_from_big(&den, &c, 0)) || (rc = dyad_mul(&t, &den, &yh, w, 1)) || (rc = dyad_div(&m0, &num, &t, w, 0)) ||
            (rc = dyad_mul(&t, &den, &yl, w, 0)) || (rc = dyad_div(&m1, &num, &t, w, 1)))
            break;
        if ((rc = dyad_mul(&yl, &yl, &y2, w, 0)) || (rc = dyad_mul(&yh, &yh, &y2, w, 1))) break;
        int negative = kind == 1 ? k % 2 == 1 : k % 2 == 0;
        if (dyad_cmp(&m1, &bound) <= 0) {
            /* the value lies strictly between S and S + T: the next term's side gets its interval added */
            if (negative) {
                if ((rc = dyad_neg(&t, &m1)) || (rc = dyad_add(lo, &s0, &t, w, 0))) break;
                rc = dyad_copy(hi, &s1);
            } else {
                if ((rc = dyad_copy(lo, &s0)) || (rc = dyad_add(hi, &s1, &m1, w, 1))) break;
            }
            found = 1;
            break;
        }
        if (k > 1 && dyad_cmp(&m0, &last) > 0) {
            if (rising) {
                rc = EXACTREF_INTERNAL; /* the terms rose before reaching the bound: the shift was too short */
                break;
            }
            rising = 1;
        }
        if ((rc = dyad_copy(&last, &m1))) break;
        if (negative) {
            if ((rc = dyad_neg(&t, &m1)) || (rc = dyad_neg(&m1, &m0)) || (rc = dyad_copy(&m0, &t))) break;
        }
        rc = box_add(&s0, &s1, &m0, &m1, w);
    }
    tangents_free(&tn);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    big_free(&q);
    big_free(&c);
    big_free(&d);
    return rc;
}

/* The shift's sum for psi_n: -(-1)**n n! sum over k < m of 1 / (x + k)**(n + 1) (Lemma H, 1), as [lo, hi] at w bits, for x
   not an integer <= 0 (a term of x + k < 0 is 1 / |x + k|**(n + 1) with the sign (-1)**(n + 1)); fnm1 is (n - 1)! (1 for
   n = 0) */
static int shift_sum(dyad *lo, dyad *hi, const dyad *x, int64_t m, int n, int64_t w, const bigint *fnm1) {
    dyad t, pl, ph, one, a, b, f;
    dyad *ds[] = {&t, &pl, &ph, &one, &a, &b, &f};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    bigint fact;
    big_init(&fact);
    int rc = dyad_set_si(lo, 0, 0);
    if (!rc) rc = dyad_set_si(hi, 0, 0);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    for (int64_t k = 0; !rc && k < m; k++) {
        /* 1 / |x + k|**(n + 1), negated for x + k < 0 and an even n */
        if ((rc = dyad_set_si(&t, k, 0)) || (rc = dyad_add_exact(&t, &t, x))) break;
        int flip = dyad_sign(&t) < 0 && n % 2 == 0;
        if ((rc = dyad_abs(&t, &t)) || (rc = pow_bounds(&pl, &ph, &t, n + 1, w)) || (rc = dyad_div(&a, &one, &ph, w, 0)) ||
            (rc = dyad_div(&b, &one, &pl, w, 1)))
            break;
        /* [a, b] to [-b, -a] */
        if (flip && !(rc = dyad_neg(&f, &b)) && !(rc = dyad_neg(&b, &a))) rc = dyad_copy(&a, &f);
        if (!rc) rc = box_add(lo, hi, &a, &b, w);
    }
    /* times n! = (n - 1)! n, exact, and the sign -(-1)**n */
    if (!rc) rc = n >= 1 ? big_set_si(&fact, n) : big_set_si(&fact, 1);
    if (!rc) rc = big_mul(&fact, &fact, fnm1);
    if (!rc && !(rc = dyad_from_big(&f, &fact, 0)) && !(rc = dyad_mul_exact(lo, lo, &f))) rc = dyad_mul_exact(hi, hi, &f);
    if (!rc && n % 2 == 0 && !(rc = dyad_neg(&t, hi)) && !(rc = dyad_neg(hi, lo))) rc = dyad_copy(lo, &t);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    big_free(&fact);
    return rc;
}

/* lo < log Gamma(x) < hi for a dyadic x > 0 (Lemma G) */
static int lgamma_positive(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    int64_t q = p + 16, w = q, m;
    dyad y, P, t, l_lo, l_hi, a, b, pl, ph, slo, shi, one;
    dyad *ds[] = {&y, &P, &t, &l_lo, &l_hi, &a, &b, &pl, &ph, &slo, &shi, &one};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = shift_to(&m, &y, x, q, 0);
    /* P = x (x + 1) ... (x + m - 1) */
    if (!rc) rc = dyad_set_si(&P, 1, 0);
    for (int64_t k = 0; !rc && k < m; k++)
        if (!(rc = dyad_set_si(&t, k, 0)) && !(rc = dyad_add_exact(&t, &t, x))) rc = dyad_mul_exact(&P, &P, &t);
    if (!rc && !(rc = dyad_set_si(&one, 1, 0))) rc = series_bracket(&slo, &shi, 0, 0, &y, p, &one, NULL);
    /* (y - 1/2) log y */
    if (!rc && !(rc = log_end(&l_lo, &y, w, 0)) && !(rc = log_end(&l_hi, &y, w, 1)) && !(rc = dyad_set_si(&t, -1, -1)) && !(rc = dyad_add_exact(&t, &y, &t)) &&
        !(rc = dyad_mul(&a, &l_lo, &t, w, 0)))
        rc = dyad_mul(&b, &l_hi, &t, w, 1);
    /* + (1/2) log(2 pi) */
    if (!rc && !(rc = pi_bounds(&pl, &ph, w)) && !(rc = dyad_shift(&pl, 1)) && !(rc = dyad_shift(&ph, 1)) && !(rc = log_end(&l_lo, &pl, w, 0)) &&
        !(rc = log_end(&l_hi, &ph, w, 1)) && !(rc = dyad_shift(&l_lo, -1)) && !(rc = dyad_shift(&l_hi, -1)) && !(rc = dyad_add(&a, &a, &l_lo, w, 0)))
        rc = dyad_add(&b, &b, &l_hi, w, 1);
    /* + the series' part */
    if (!rc) rc = box_add(&a, &b, &slo, &shi, w);
    /* - log P */
    if (!rc && m > 0) {
        if (!(rc = log_end(&l_lo, &P, w, 0)) && !(rc = log_end(&l_hi, &P, w, 1)) && !(rc = dyad_neg(&t, &l_hi)) && !(rc = dyad_add(&a, &a, &t, w, 0)) &&
            !(rc = dyad_neg(&t, &l_lo)))
            rc = dyad_add(&b, &b, &t, w, 1);
    }
    if (!rc && !(rc = dyad_copy(lo, &a))) rc = dyad_copy(hi, &b);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* lo < log Gamma*(x) < hi for a dyadic x > 0, Gamma*(x) = Gamma(x) e**x x**(1/2 - x) / sqrt(2 pi) (Lemma G): the
   series' sum alone (kind 3) where x needs no shift, within 2**-(p + 8) of the value; else log Gamma(x) less
   (x - 1/2) log x - x + log(2 pi) / 2, each at p plus x's size in bits, so that the difference keeps p bits */
int lgamma_star_bounds(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    int64_t q = p + 16, m, t = top_bit(x), w = p + 24 + (t > 0 ? 2 * t : 0);
    dyad y, one, a, b, l_lo, l_hi, pl, ph, u;
    dyad *ds[] = {&y, &one, &a, &b, &l_lo, &l_hi, &pl, &ph, &u};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = shift_to(&m, &y, x, q, 0);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc && m == 0) {
        rc = series_bracket(lo, hi, 3, 0, x, p, &one, NULL);
    } else if (!rc && !(rc = lgamma_positive(&a, &b, x, w))) {
        /* minus (x - 1/2) log x - x + (1/2) log(2 pi): its lower end from the upper one and the other way round */
        if (!(rc = log_end(&l_lo, x, w, 0)) && !(rc = log_end(&l_hi, x, w, 1)) && !(rc = dyad_set_si(&u, -1, -1)) && !(rc = dyad_add_exact(&u, x, &u))) {
            /* (x - 1/2) [l_lo, l_hi], of either sign */
            const dyad *lo_f = dyad_sign(&u) >= 0 ? &l_lo : &l_hi, *hi_f = dyad_sign(&u) >= 0 ? &l_hi : &l_lo;
            if (!(rc = dyad_mul(&pl, lo_f, &u, w, 0)) && !(rc = dyad_mul(&ph, hi_f, &u, w, 1)) && !(rc = dyad_neg(&pl, &pl)) && !(rc = dyad_neg(&ph, &ph)) &&
                !(rc = dyad_add(&b, &b, &pl, w, 1)) && !(rc = dyad_add(&a, &a, &ph, w, 0)) && !(rc = dyad_add_exact(&a, &a, x)))
                rc = dyad_add_exact(&b, &b, x);
        }
        if (!rc && !(rc = pi_bounds(&pl, &ph, w)) && !(rc = dyad_shift(&pl, 1)) && !(rc = dyad_shift(&ph, 1)) && !(rc = log_end(&l_lo, &pl, w, 0)) &&
            !(rc = log_end(&l_hi, &ph, w, 1)) && !(rc = dyad_shift(&l_lo, -1)) && !(rc = dyad_shift(&l_hi, -1)) && !(rc = dyad_neg(&u, &l_hi)) &&
            !(rc = dyad_add(lo, &a, &u, w, 0)) && !(rc = dyad_neg(&u, &l_lo)))
            rc = dyad_add(hi, &b, &u, w, 1);
    }
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* lo < psi_n(x) < hi for a dyadic x > 0, or x < 0 not an integer (Lemma H, 1 and 2: the recurrence holds off the poles) */
static int psi_positive(dyad *lo, dyad *hi, int n, const dyad *x, int64_t p) {
    int64_t q = p + 16, w = q, m;
    dyad y, t, a, b, scale, yl, yh, h0, h1;
    dyad *ds[] = {&y, &t, &a, &b, &scale, &yl, &yh, &h0, &h1};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    bigint fact;
    big_init(&fact);
    int rc = shift_to(&m, &y, x, q, n);
    /* (n - 1)! once (1 for n = 0), and the scale of psi_n(y): 1 for n = 0, (n - 1)! / y**n (rounded down) for n >= 1 */
    if (!rc) rc = factorial(&fact, n >= 1 ? n - 1 : 0);
    if (!rc) rc = dyad_set_si(&scale, 1, 0);
    if (!rc && n >= 1 && !(rc = dyad_from_big(&t, &fact, 0)) && !(rc = pow_bounds(&yl, &yh, &y, n, w))) rc = dyad_div(&scale, &t, &yh, w, 0);
    if (!rc) rc = series_bracket(&a, &b, n == 0 ? 1 : 2, n, &y, p, &scale, &fact);
    if (!rc && n >= 1 && n % 2 == 0 && !(rc = dyad_neg(&t, &b)) && !(rc = dyad_neg(&b, &a))) rc = dyad_copy(&a, &t); /* (-1)**(n + 1) = -1 */
    /* the shift's sum */
    if (!rc && !(rc = shift_sum(&h0, &h1, x, m, n, w, &fact))) rc = box_add(&a, &b, &h0, &h1, w);
    /* psi_0's log y */
    if (!rc && n == 0 && !(rc = log_end(&t, &y, w, 0)) && !(rc = dyad_add(&a, &a, &t, w, 0)) && !(rc = log_end(&t, &y, w, 1))) rc = dyad_add(&b, &b, &t, w, 1);
    if (!rc && !(rc = dyad_copy(lo, &a))) rc = dyad_copy(hi, &b);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    big_free(&fact);
    return rc;
}

/* [r0, r1] = [a0, a1] [b0, b1], each product rounded outward at w bits: the hull of the four */
static int box_mul(dyad *r0, dyad *r1, const dyad *a0, const dyad *a1, const dyad *b0, const dyad *b1, int64_t w) {
    const dyad *as[2] = {a0, a1}, *bs[2] = {b0, b1};
    dyad t, lo, hi;
    dyad_init(&t);
    dyad_init(&lo);
    dyad_init(&hi);
    int rc = 0;
    for (int s = 0; !rc && s < 4; s++) {
        if ((rc = dyad_mul(&t, as[s >> 1], bs[s & 1], w, 0))) break;
        if (!s || dyad_cmp(&t, &lo) < 0) rc = dyad_copy(&lo, &t);
        if (!rc && !(rc = dyad_mul(&t, as[s >> 1], bs[s & 1], w, 1)) && (!s || dyad_cmp(&t, &hi) > 0)) rc = dyad_copy(&hi, &t);
    }
    if (!rc && !(rc = dyad_copy(r0, &lo))) rc = dyad_copy(r1, &hi);
    dyad_free(&t);
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* For x < 0 not an integer: f = x - round(x), and pi's ends; [c0, c1] encloses cot(pi f) and [s0, s1] |sin(pi f)| */
static int reflection_parts(dyad *c0, dyad *c1, dyad *s0, dyad *s1, dyad *pl, dyad *ph, const dyad *x, int64_t w) {
    dyad f, r, a, b, c[2], s[2], t;
    dyad *ds[] = {&f, &r, &a, &b, &c[0], &c[1], &s[0], &s[1], &t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    bigint k;
    big_init(&k);
    /* round(x): floor(x + 1/2) */
    int rc = dyad_set_si(&t, 1, -1);
    if (!rc && !(rc = dyad_add_exact(&t, x, &t)) && !(rc = dyad_to_fixed(&k, &t, 0, 0)) && !(rc = dyad_from_big(&r, &k, 0)) && !(rc = dyad_neg(&r, &r)))
        rc = dyad_add_exact(&f, x, &r);
    /* pi f over pi's enclosure, at w plus f's leading zeros, so that sin's box keeps its sign */
    if (!rc && f.m.n && top_bit(&f) < 0) w += -top_bit(&f) + 8;
    if (!rc) rc = pi_bounds(pl, ph, w);
    if (!rc && !(rc = dyad_mul_exact(&a, &f, pl))) rc = dyad_mul_exact(&b, &f, ph);
    if (!rc && dyad_cmp(&a, &b) > 0 && !(rc = dyad_copy(&t, &a)) && !(rc = dyad_copy(&a, &b))) rc = dyad_copy(&b, &t);
    if (!rc) rc = cos_sin_range(c, s, &a, &b, w);
    /* |sin|, and cot = cos / sin over the boxes (sin keeps its sign: |pi f| <= pi / 2, f != 0) */
    if (!rc) {
        int neg = dyad_sign(&f) < 0;
        if (neg) {
            if (!(rc = dyad_neg(s0, &s[1]))) rc = dyad_neg(s1, &s[0]);
        } else if (!(rc = dyad_copy(s0, &s[0]))) {
            rc = dyad_copy(s1, &s[1]);
        }
        if (!rc && dyad_sign(s0) <= 0) rc = EXACTREF_UNDECIDED; /* not yet apart from 0 at this precision */
        /* cot over [c] / [s]: the four quotients' hull */
        dyad q[4];
        for (int i = 0; i < 4; i++) dyad_init(&q[i]);
        for (int i = 0; !rc && i < 4; i++) rc = dyad_div(&q[i], &c[i >> 1], &s[i & 1], w, 0);
        if (!rc && !(rc = dyad_copy(c0, &q[0])))
            for (int i = 1; !rc && i < 4; i++)
                if (dyad_cmp(&q[i], c0) < 0) rc = dyad_copy(c0, &q[i]);
        for (int i = 0; !rc && i < 4; i++) rc = dyad_div(&q[i], &c[i >> 1], &s[i & 1], w, 1);
        if (!rc && !(rc = dyad_copy(c1, &q[0])))
            for (int i = 1; !rc && i < 4; i++)
                if (dyad_cmp(&q[i], c1) > 0) rc = dyad_copy(c1, &q[i]);
        for (int i = 0; i < 4; i++) dyad_free(&q[i]);
    }
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    big_free(&k);
    return rc;
}

/* lo < log |Gamma(x)| < hi for a dyadic x, not 0 and not a negative integer (Lemma G and its reflection) */
int lgamma_bounds(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    if (dyad_sign(x) > 0) return lgamma_positive(lo, hi, x, p);
    int64_t w = p + 16;
    dyad c0, c1, s0, s1, pl, ph, one_x, g_lo, g_hi, t, a, b;
    dyad *ds[] = {&c0, &c1, &s0, &s1, &pl, &ph, &one_x, &g_lo, &g_hi, &t, &a, &b};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = reflection_parts(&c0, &c1, &s0, &s1, &pl, &ph, x, w);
    /* log pi - log |sin(pi f)| - log Gamma(1 - x) */
    if (!rc && !(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_neg(&one_x, x)) && !(rc = dyad_add_exact(&one_x, &one_x, &t))) rc = lgamma_positive(&g_lo, &g_hi, &one_x, p);
    if (!rc && !(rc = log_end(&a, &pl, w, 0)) && !(rc = log_end(&b, &ph, w, 1)) && !(rc = log_end(&t, &s1, w, 1)) && !(rc = dyad_neg(&t, &t)) &&
        !(rc = dyad_add(&a, &a, &t, w, 0)) && !(rc = log_end(&t, &s0, w, 0)) && !(rc = dyad_neg(&t, &t)) && !(rc = dyad_add(&b, &b, &t, w, 1)) &&
        !(rc = dyad_neg(&t, &g_hi)) && !(rc = dyad_add(lo, &a, &t, w, 0)) && !(rc = dyad_neg(&t, &g_lo)))
        rc = dyad_add(hi, &b, &t, w, 1);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* *shifted where psi_n at x < 0 (not an integer, n >= 16) takes the shift up from x itself (Lemma H, 1) in place of the
   reflection, whose polynomial takes about n**2 steps on numbers of about n log n bits: for an odd n with -x <= n**2 / 4
   (its terms are all positive), and for an even n with K = floor(-x) <= n / 4 and (n + 1) bits(2K + 3) <= 8192 (its
   terms on the two sides of 0 cancel, to about (n + 1) log2(2K + 3) bits at a half-integer) */
static int shift_left(int *shifted, int n, const dyad *x) {
    dyad t;
    dyad_init(&t);
    bigint k;
    big_init(&k);
    *shifted = 0;
    int rc = dyad_set_si(&t, -(int64_t)n * n, -2);
    if (!rc && dyad_cmp(x, &t) >= 0) {
        if (n % 2) {
            *shifted = 1;
        } else if (!(rc = dyad_neg(&t, x)) && !(rc = dyad_to_fixed(&k, &t, 0, 0))) {
            /* K < n**2 / 4 <= 2.5e9 here */
            int64_t K = k.n ? (int64_t)k.w[0] : 0, b = 0;
            for (int64_t v = 2 * K + 3; v; v >>= 1) b++;
            *shifted = 4 * K <= n && (n + 1) * b <= 8192;
        }
    }
    dyad_free(&t);
    big_free(&k);
    return rc;
}

#define PSI_FRACTION_T 10 /* the partial fractions up to T = 2**10, about 2**11 terms */

/* lo < psi_n(x) < hi for x < 0 not an integer and n >= 1 by the partial fractions psi_n(x) = (-1)**(n + 1) n! sum over
   k >= 0 of 1 / (x + k)**(n + 1) (Lemma H, 5; DLMF 5.15.1), for T = 2**t, t = max(1, ceil((p + 8) / n)) <= PSI_FRACTION_T.
   With K = floor(-x), u = x + K + 1 and v = 1 - u in (0, 1), the terms are 1 / (u + j)**(n + 1) for j >= 0 and
   (-1)**(n + 1) / (v + j)**(n + 1) for j = 0 .. K; those of base at most T are summed, and each side's rest, of bases
   above T a step apart, lies strictly between 0 and B = T**-(n + 1) + T**-n / n (the first term plus the integral past
   it). */
static int psi_fractions(dyad *lo, dyad *hi, int n, const dyad *x, int64_t t, int64_t p) {
    int64_t w = p + 32 + t;
    dyad u, v, b, cap, one, pl, ph, a0, a1, f;
    dyad *ds[] = {&u, &v, &b, &cap, &one, &pl, &ph, &a0, &a1, &f};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    bigint k, fact;
    big_init(&k);
    big_init(&fact);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_set_si(&cap, 1, t);
    if (!rc) rc = dyad_set_si(lo, 0, 0);
    if (!rc) rc = dyad_set_si(hi, 0, 0);
    /* v = -x - K, the fraction of -x, and u = 1 - v */
    if (!rc && !(rc = dyad_neg(&v, x)) && !(rc = dyad_to_fixed(&k, &v, 0, 0)) && !(rc = dyad_from_big(&f, &k, 0)) && !(rc = dyad_neg(&f, &f)))
        rc = dyad_add_exact(&v, &v, &f);
    if (!rc && !(rc = dyad_neg(&u, &v))) rc = dyad_add_exact(&u, &u, &one);
    /* K, past T where it does not fit */
    int64_t K = k.n > 1 || (k.n && k.w[0] >> 62) ? INT64_MAX : k.n ? (int64_t)k.w[0] : 0;
    for (int side = 0; !rc && side < 2; side++) {
        /* the u side's bases u + j, j >= 0, and the v side's v + j, j <= K, while at most T */
        if ((rc = dyad_copy(&b, side ? &v : &u))) break;
        for (int64_t j = 0; !rc && dyad_cmp(&b, &cap) <= 0 && (!side || j <= K); j++) {
            if ((rc = pow_bounds(&pl, &ph, &b, n + 1, w)) || (rc = dyad_div(&a0, &one, &ph, w, 0)) || (rc = dyad_div(&a1, &one, &pl, w, 1))) break;
            /* the v side's terms are negative for an even n */
            if (side && n % 2 == 0 && !(rc = dyad_neg(&f, &a1)) && !(rc = dyad_neg(&a1, &a0))) rc = dyad_copy(&a0, &f);
            if (!rc) rc = box_add(lo, hi, &a0, &a1, w);
            if (!rc) rc = dyad_add_exact(&b, &b, &one);
        }
    }
    /* the rests: B = 2**-(t (n + 1)) + 2**-(t n) / n, rounded up; [0, 2B) for an odd n, (-B, B) for an even one */
    if (!rc && !(rc = dyad_set_si(&f, 1, -t * n)) && !(rc = dyad_set_si(&b, n, 0)) && !(rc = dyad_div(&f, &f, &b, w, 1)) &&
        !(rc = dyad_set_si(&b, 1, -t * (n + 1))) && !(rc = dyad_add_exact(&b, &b, &f))) {
        if (n % 2) {
            if (!(rc = dyad_shift(&b, 1))) rc = dyad_add(hi, hi, &b, w, 1);
        } else if (!(rc = dyad_add(hi, hi, &b, w, 1)) && !(rc = dyad_neg(&b, &b))) {
            rc = dyad_add(lo, lo, &b, w, 0);
        }
    }
    /* times n!, exact, and the sign (-1)**(n + 1) */
    if (!rc) rc = factorial(&fact, n);
    if (!rc && !(rc = dyad_from_big(&f, &fact, 0)) && !(rc = dyad_mul_exact(lo, lo, &f))) rc = dyad_mul_exact(hi, hi, &f);
    if (!rc && n % 2 == 0 && !(rc = dyad_neg(&f, hi)) && !(rc = dyad_neg(hi, lo))) rc = dyad_copy(lo, &f);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    big_free(&k);
    big_free(&fact);
    return rc;
}

/* lo < psi_n(x) < hi for a dyadic x, not 0 and not a negative integer (Lemma H and its reflection) */
int psi_bounds(dyad *lo, dyad *hi, int n, const dyad *x, int64_t p) {
    if (dyad_sign(x) > 0) return psi_positive(lo, hi, n, x, p);
    int shifted = 0, rc0 = 0;
    if (n % 2 == 0) {
        /* an even n at a half-integer x = -K - 1/2: psi_n(x) = psi_n(1 - x), as d**n/dx**n cot(pi x) is 0 there (Lemma H, 4) */
        dyad h, r;
        dyad_init(&h);
        dyad_init(&r);
        int half = 0;
        if (!(rc0 = dyad_set_si(&h, 1, -1)) && !(rc0 = dyad_add_exact(&h, x, &h))) half = !h.m.n || h.e >= 0 || big_trailing(&h.m) >= -h.e;
        /* r = 1 - x */
        if (!rc0 && half && !(rc0 = dyad_set_si(&h, 1, 0)) && !(rc0 = dyad_neg(&r, x)) && !(rc0 = dyad_add_exact(&r, &r, &h))) rc0 = psi_positive(lo, hi, n, &r, p);
        dyad_free(&h);
        dyad_free(&r);
        if (rc0 || half) return rc0;
    }
    if (n >= 16) {
        /* the partial fractions where they take few terms: t = max(1, ceil((p + 8) / n)) */
        int64_t t = (p + 8 + n - 1) / n;
        if (t < 1) t = 1;
        if (t <= PSI_FRACTION_T) return psi_fractions(lo, hi, n, x, t, p);
        rc0 = shift_left(&shifted, n, x);
    }
    if (rc0) return rc0;
    /* x in (-1, 0): the shift up from x itself too (Lemma H, 1), whose first step is psi_n(x) = psi_n(1 + x) +
       (-1)**(n + 1) n! x**-(n + 1); where that term dwarfs the rest, as at x = -2**-k, its exact value is a point of
       the rounding grid, which the shift keeps (the reflection's cot(pi x) loses it) */
    if (!shifted) {
        dyad m1;
        dyad_init(&m1);
        if (!(rc0 = dyad_set_si(&m1, -1, 0))) shifted = dyad_cmp(x, &m1) > 0;
        dyad_free(&m1);
        if (rc0) return rc0;
    }
    if (shifted) return psi_positive(lo, hi, n, x, p);
    int64_t w = p + 16 + 8 * n;
    dyad c0, c1, s0, s1, pl, ph, one_x, g_lo, g_hi, t, a, b, v0, v1, k0, k1, sq0, sq1;
    dyad *ds[] = {&c0, &c1, &s0, &s1, &pl, &ph, &one_x, &g_lo, &g_hi, &t, &a, &b, &v0, &v1, &k0, &k1, &sq0, &sq1};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    /* P_n's integer coefficients: P_0 = c, P_(j+1) = -(1 + c**2) P_j' */
    int64_t deg = n + 1;
    bigint *coef = calloc((size_t)deg + 3, sizeof *coef), *next = calloc((size_t)deg + 3, sizeof *next), tb;
    big_init(&tb);
    int rc = coef && next ? 0 : EXACTREF_NOMEM;
    for (int64_t i = 0; !rc && i < deg + 3; i++) {
        big_init(&coef[i]);
        big_init(&next[i]);
    }
    if (!rc) rc = big_set_si(&coef[1], 1);
    for (int j = 0; !rc && j < n; j++) {
        /* next = -(1 + c**2) coef': coef' has coefficients (i + 1) coef[i + 1] at c**i */
        for (int64_t i = 0; !rc && i < deg + 3; i++) rc = big_set_si(&next[i], 0);
        for (int64_t i = 0; !rc && i + 1 < deg + 3; i++) {
            if (!coef[i + 1].n) continue;
            bigint d;
            big_init(&d);
            if (!(rc = big_set_si(&tb, -(i + 1))) && !(rc = big_mul(&d, &coef[i + 1], &tb)) && !(rc = big_add(&next[i], &next[i], &d)) && i + 2 < deg + 3)
                rc = big_add(&next[i + 2], &next[i + 2], &d);
            big_free(&d);
        }
        for (int64_t i = 0; !rc && i < deg + 3; i++) rc = big_copy(&coef[i], &next[i]);
    }
    if (!rc) rc = reflection_parts(&c0, &c1, &s0, &s1, &pl, &ph, x, w);
    /* P_n(cot) over cot's box, by Horner's rule in interval arithmetic */
    if (!rc && !(rc = dyad_set_si(&v0, 0, 0))) rc = dyad_set_si(&v1, 0, 0);
    for (int64_t i = deg + 2; !rc && i >= 0; i--) {
        if ((rc = box_mul(&v0, &v1, &v0, &v1, &c0, &c1, w)) || (rc = dyad_from_big(&t, &coef[i], 0)) || (rc = dyad_add(&v0, &v0, &t, w, 0)) ||
            (rc = dyad_add(&v1, &v1, &t, w, 1)))
            break;
    }
    /* pi**(n + 1) P_n(cot) */
    if (!rc && !(rc = dyad_copy(&k0, &pl))) rc = dyad_copy(&k1, &ph);
    for (int j = 0; !rc && j < n; j++) rc = box_mul(&k0, &k1, &k0, &k1, &pl, &ph, w);
    if (!rc) rc = box_mul(&v0, &v1, &v0, &v1, &k0, &k1, w);
    /* (-1)**n psi_n(1 - x) - that */
    if (!rc && !(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_neg(&one_x, x)) && !(rc = dyad_add_exact(&one_x, &one_x, &t))) rc = psi_positive(&g_lo, &g_hi, n, &one_x, w);
    if (!rc && n % 2 && !(rc = dyad_neg(&t, &g_hi)) && !(rc = dyad_neg(&g_hi, &g_lo))) rc = dyad_copy(&g_lo, &t);
    if (!rc && !(rc = dyad_neg(&t, &v1)) && !(rc = dyad_add(lo, &g_lo, &t, w, 0)) && !(rc = dyad_neg(&t, &v0))) rc = dyad_add(hi, &g_hi, &t, w, 1);
    for (int64_t i = 0; coef && next && i < deg + 3; i++) {
        big_free(&coef[i]);
        big_free(&next[i]);
    }
    free(coef);
    free(next);
    big_free(&tb);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}
