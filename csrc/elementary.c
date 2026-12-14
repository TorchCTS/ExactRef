/* The elementary functions' reference, bounds and normal answer, and their gradients' reference
   (internal; proofs/exp.md, proofs/log.md, proofs/expm1.md, proofs/log1p.md, proofs/tanh.md,
   proofs/sigmoid.md, proofs/erf.md, proofs/erfc.md). A value here is s * c * f(x) for a function f, a dyadic
   x and a positive dyadic factor c (1 for a forward; |g| for a gradient): either exactly known
   (a special value, or one of the function's exact cases), or transcendental, and then never a
   rounding boundary of any format (foundations.md, Transcendental values). A transcendental
   value is rounded from an enclosure, refined until both ends lie in one unit interval at the
   precision asked for; past the cap the kernel gives EXACTREF_UNDECIDED. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"

#define SATURATED 21 /* exp of |x| >= 2**21 is past 2**+-EXACT_LIMIT: beyond every format, and every factor a format holds */

typedef struct {
    int fn, neg;       /* the function, and the value's sign s */
    dyad x;            /* the argument: a view, never freed */
    const dyad *a;     /* the incomplete gamma's first argument (x is its second), FN_RATIO's denominator, or unused */
    const dyad *scale; /* the factor c, or NULL for 1 */
    const void *term;  /* FN_POWER's power term, or unused */
    int64_t cap;       /* the largest precision an enclosure may be asked for */
} fval;

/* A power term for FN_POWER: |s| |x|**y |log |x||**with_log, |x|**y classified as c (proofs/pow.md) */
typedef struct {
    pow_kind c;
    dyad x, y, s; /* |x|, the exponent, and the factor s where with_s */
    int with_s, with_log;
} pow_term;

/* The functions built on an exponential, in magnitude, for x != 0 (a = |x|), each end rounded outward at p + 8
   bits; all four grow with the quantity they are formed from:
     tanh:      E / (E + 2) with E = exp(2 a) - 1 (Lemma J);
     sigmoid:   1 / (1 + e) with e = exp(-x) (Lemma X);
     their derivatives' factors: e / (1 + e)**2 with e = exp(-a) for sigmoid's s (1 - s), and four times that with
     e = exp(-2 a) for tanh's 1 - t**2.
   Past the saturation point the value is within 2**-EXACT_LIMIT of 1 (tanh; sigmoid above), where the ends are the
   two numbers next to 1 at this precision, or below every format (sigmoid below, and both factors), where they are
   one point there. */
static int logistic_ends(dyad *lo, dyad *hi, int fn, const dyad *x, int64_t p) {
    int64_t w = p + 8;
    dyad a, t, u, e_lo, e_hi, one, two;
    dyad *all[] = {&a, &t, &u, &e_lo, &e_hi, &one, &two};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int positive = dyad_sign(x) > 0, doubled = fn == FN_TANH || fn == FN_DTANH, rc = dyad_abs(&a, x);
    if (!rc && doubled) rc = dyad_shift(&a, 1);
    if (!rc && !(rc = dyad_set_si(&one, 1, 0))) rc = dyad_set_si(&two, 2, 0);
    int far = !rc && top_bit(&a) >= SATURATED;
    if (rc) goto done;
    if (far && (fn == FN_TANH || (fn == FN_SIGMOID && positive))) {
        if (!(rc = dyad_set_si(hi, 1, 0)) && !(rc = dyad_set_si(&t, -1, -p))) rc = dyad_add_exact(lo, hi, &t);
    } else if (far) {
        if (!(rc = dyad_set_si(lo, 1, -4 * EXACT_LIMIT))) rc = dyad_copy(hi, lo);
    } else if (fn == FN_TANH) {
        if (!(rc = expm1_bounds(&e_lo, &e_hi, &a, p + 3)) && !(rc = dyad_add(&t, &e_lo, &two, w, 1)) && !(rc = dyad_div(lo, &e_lo, &t, w, 0)) &&
            !(rc = dyad_add(&t, &e_hi, &two, w, 0)))
            rc = dyad_div(hi, &e_hi, &t, w, 1);
    } else {
        /* e = exp(-x) for sigmoid, and exp(-a) for the factors */
        if (fn == FN_SIGMOID && !positive) a.m.neg = 0;
        else a.m.neg = 1;
        if ((rc = exp_end(&e_lo, &a, p + 3, 0)) || (rc = exp_end(&e_hi, &a, p + 3, 1))) goto done;
        if (fn == FN_SIGMOID) {
            /* 1 / (1 + e) falls as e grows */
            if (!(rc = dyad_add(&t, &one, &e_hi, w, 1)) && !(rc = dyad_div(lo, &one, &t, w, 0)) && !(rc = dyad_add(&t, &one, &e_lo, w, 0)))
                rc = dyad_div(hi, &one, &t, w, 1);
        } else {
            /* e / (1 + e)**2 grows with e on (0, 1) */
            if (!(rc = dyad_add(&t, &one, &e_lo, w, 1)) && !(rc = dyad_mul(&u, &t, &t, w, 1)) && !(rc = dyad_div(lo, &e_lo, &u, w, 0)) &&
                !(rc = dyad_add(&t, &one, &e_hi, w, 0)) && !(rc = dyad_mul(&u, &t, &t, w, 0)))
                rc = dyad_div(hi, &e_hi, &u, w, 1);
            if (!rc && fn == FN_DTANH && !(rc = dyad_shift(lo, 2))) rc = dyad_shift(hi, 2);
        }
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* log Gamma's and psi_n's codes: psi_0 is digamma; FN_PSI_BASE + n is polygamma(n) */
static int is_gamma_fn(int fn) { return fn == FN_LGAMMA || fn == FN_DIGAMMA || (fn > FN_PSI_BASE && fn <= FN_PSI_BASE + FN_PSI_MAX); }

static int psi_order(int fn) { return fn == FN_DIGAMMA ? 0 : fn - FN_PSI_BASE; }

/* lo < f(x) < hi, signed, for log Gamma or psi_n at a dyadic x that is not a pole (foundations.md, Lemmas G and H) */
static int gamma_signed(dyad *lo, dyad *hi, int fn, const dyad *x, int64_t p) {
    return fn == FN_LGAMMA ? lgamma_bounds(lo, hi, x, p) : psi_bounds(lo, hi, psi_order(fn), x, p);
}

/* *neg the sign of f(x) (not 0 there), from the signed enclosure refined from 64 bits until it excludes 0 */
static int gamma_sign(int *neg, int fn, const dyad *x, int64_t cap) {
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    int rc = 0, found = 0;
    for (int64_t p = 64; !rc && !found && p <= cap; p *= 2) {
        if ((rc = gamma_signed(&lo, &hi, fn, x, p))) break;
        if (dyad_sign(&lo) > 0) {
            *neg = 0;
            found = 1;
        } else if (dyad_sign(&hi) < 0) {
            *neg = 1;
            found = 1;
        }
    }
    if (!rc && !found) rc = EXACTREF_UNDECIDED;
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* x is an integer */
static int is_integer(const dyad *x) { return !x->m.n || x->e >= 0 || !big_low_nonzero(&x->m, -x->e); }

/* lo <= c f(x) <= hi in magnitude, both positive, at p bits; *ok 0 where the enclosure at this
   precision does not yet have a sign. A saturated exponential gives one point beyond every
   format on its side: it stands for the value in every rounding and every comparison with a
   format's values, and is not the value. */
static int enclose(dyad *lo, dyad *hi, int *ok, const fval *v, int64_t p) {
    int rc = 0;
    *ok = 1;
    if (v->fn == FN_EXACT) {
        if (!(rc = dyad_abs(lo, &v->x))) rc = dyad_copy(hi, lo);
    } else if (v->fn == FN_EXP) {
        if (top_bit(&v->x) >= SATURATED) {
            if (!(rc = dyad_set_si(lo, 1, dyad_sign(&v->x) > 0 ? 4 * EXACT_LIMIT : -4 * EXACT_LIMIT))) rc = dyad_copy(hi, lo);
        } else if (!(rc = exp_end(lo, &v->x, p, 0))) {
            rc = exp_end(hi, &v->x, p, 1);
        }
    } else if (v->fn == FN_EXPM1) {
        /* |exp(x) - 1|. Past the saturation point: a point beyond every format above, and below, where the value is
           within 2**-EXACT_LIMIT of -1, the two numbers next to 1 at this precision */
        dyad a, b;
        dyad_init(&a);
        dyad_init(&b);
        int positive = dyad_sign(&v->x) > 0;
        if (top_bit(&v->x) >= SATURATED && positive) {
            if (!(rc = dyad_set_si(lo, 1, 4 * EXACT_LIMIT))) rc = dyad_copy(hi, lo);
        } else if (top_bit(&v->x) >= SATURATED) {
            if (!(rc = dyad_set_si(hi, 1, 0)) && !(rc = dyad_set_si(&a, -1, -p))) rc = dyad_add_exact(lo, hi, &a);
        } else if (!(rc = expm1_bounds(&a, &b, &v->x, p))) {
            if (positive) {
                if (!(rc = dyad_copy(lo, &a))) rc = dyad_copy(hi, &b);
            } else if (!(rc = dyad_neg(lo, &b))) {
                rc = dyad_neg(hi, &a);
            }
            if (!rc && dyad_sign(lo) <= 0) *ok = 0;
        }
        dyad_free(&a);
        dyad_free(&b);
    } else if (v->fn == FN_TANH || v->fn == FN_SIGMOID || v->fn == FN_DTANH || v->fn == FN_DSIGMOID) {
        rc = logistic_ends(lo, hi, v->fn, &v->x, p);
        if (!rc && dyad_sign(lo) <= 0) *ok = 0;
    } else if (is_gamma_fn(v->fn)) {
        /* Lemmas G and H: the magnitude of the signed enclosure, once it excludes 0 (v->neg is the output's sign, which
           a gradient's g may have flipped, so the enclosure's own sign is used) */
        dyad a, b;
        dyad_init(&a);
        dyad_init(&b);
        if (!(rc = gamma_signed(&a, &b, v->fn, &v->x, p))) {
            if (dyad_sign(&b) < 0) {
                if (!(rc = dyad_neg(lo, &b))) rc = dyad_neg(hi, &a);
            } else if (!(rc = dyad_copy(lo, &a))) {
                rc = dyad_copy(hi, &b);
            }
            if (!rc && dyad_sign(lo) <= 0) *ok = 0;
        }
        dyad_free(&a);
        dyad_free(&b);
    } else if (v->fn == FN_SIN || v->fn == FN_COS || v->fn == FN_NSIN) {
        /* Lemma Z: |sin x| or |cos x|, once the enclosure excludes 0 (the value is transcendental for x != 0) */
        dyad c[2], s[2];
        for (int k = 0; k < 2; k++) {
            dyad_init(&c[k]);
            dyad_init(&s[k]);
        }
        if (!(rc = cos_sin_bounds(c, s, &v->x, p))) {
            const dyad *e = v->fn == FN_COS ? c : s;
            if (dyad_sign(&e[1]) < 0) {
                if (!(rc = dyad_neg(lo, &e[1]))) rc = dyad_neg(hi, &e[0]);
            } else if (!(rc = dyad_copy(lo, &e[0]))) {
                rc = dyad_copy(hi, &e[1]);
            }
            if (!rc && dyad_sign(lo) <= 0) *ok = 0;
        }
        for (int k = 0; k < 2; k++) {
            dyad_free(&c[k]);
            dyad_free(&s[k]);
        }
    } else if (v->fn >= FN_IGP && v->fn <= FN_DIGQ) {
        /* Lemma I: the magnitude of the signed enclosure once it excludes 0, or a point beyond every format */
        dyad a, b;
        dyad_init(&a);
        dyad_init(&b);
        int far, far_neg, done;
        rc = v->fn <= FN_IGQ ? igamma_bounds(&a, &b, &far, &far_neg, &done, v->fn == FN_IGQ, v->a, &v->x, p)
                             : igamma_derivative_bounds(&a, &b, &far, &far_neg, &done, v->a, &v->x, p);
        if (!rc && !done) {
            *ok = 0;
        } else if (!rc && far) {
            if (!(rc = dyad_set_si(lo, 1, far == 1 ? 4 * EXACT_LIMIT : -4 * EXACT_LIMIT))) rc = dyad_copy(hi, lo);
        } else if (!rc) {
            if (dyad_sign(&b) < 0) {
                if (!(rc = dyad_neg(lo, &b))) rc = dyad_neg(hi, &a);
            } else if (!(rc = dyad_copy(lo, &a))) {
                rc = dyad_copy(hi, &b);
            }
            if (!rc && dyad_sign(lo) <= 0) *ok = 0;
        }
        dyad_free(&a);
        dyad_free(&b);
    } else if (v->fn == FN_RATIO) {
        /* |num| c / den, exactly (a dyadic only where a gradient's c or y cancels den) */
        dyad a = v->x; /* a read-only view of the magnitude */
        a.m.neg = 0;
        if (!(rc = dyad_div(lo, &a, v->a, p, 0))) rc = dyad_div(hi, &a, v->a, p, 1);
    } else if (v->fn == FN_FAR) {
        if (!(rc = dyad_abs(lo, &v->x))) rc = dyad_copy(hi, lo);
    } else if (v->fn == FN_POWER) {
        const pow_term *t = v->term;
        rc = power_bounds(lo, hi, &t->c, &t->x, &t->y, t->with_s ? &t->s : NULL, t->with_log, p);
        if (!rc && dyad_sign(lo) <= 0) *ok = 0;
    } else if (v->fn == FN_GELUC || v->fn == FN_GELUTC) {
        rc = activation_point(lo, hi, v->fn == FN_GELUC ? ACT_GELU_C : ACT_GELUT_C, &v->x, NULL, p);
    } else if (v->fn == FN_LOG1PE) {
        if (!(rc = log1p_any_end(lo, &v->x, p, 0))) rc = log1p_any_end(hi, &v->x, p, 1);
        if (!rc && dyad_sign(lo) <= 0) *ok = 0;
    } else if (FN_IS_ACTIVATION(v->fn)) {
        /* the compositions (activation.c): the magnitude of the signed enclosure, once it excludes 0 */
        static const int which[] = {ACT_GELU, ACT_GELUT, ACT_SILU, ACT_SOFTPLUS, ACT_DGELU, ACT_DGELUT, ACT_DSILU, ACT_DSOFTPLUS};
        dyad a, b;
        dyad_init(&a);
        dyad_init(&b);
        if (!(rc = activation_point(&a, &b, which[v->fn - FN_GELU], &v->x, v->a, p))) {
            if (dyad_sign(&b) < 0) {
                if (!(rc = dyad_neg(lo, &b))) rc = dyad_neg(hi, &a);
            } else if (!(rc = dyad_copy(lo, &a))) {
                rc = dyad_copy(hi, &b);
            }
            if (!rc && dyad_sign(lo) <= 0) *ok = 0;
        }
        dyad_free(&a);
        dyad_free(&b);
    } else if (v->fn == FN_ERF || v->fn == FN_ERFC || v->fn == FN_DERF || v->fn == FN_DERFC || v->fn == FN_ERFCX || v->fn == FN_DERFCX) {
        /* Lemma D: the magnitude of erf, erfc, erfcx, or a derivative */
        int which = v->fn == FN_ERF ? SP_ERF : v->fn == FN_ERFC ? SP_ERFC : v->fn == FN_ERFCX ? SP_ERFCX : v->fn == FN_DERFCX ? SP_DERFCX : SP_DERF;
        rc = special_ends(lo, hi, which, &v->x, p);
        if (!rc && dyad_sign(lo) <= 0) *ok = 0;
    } else {
        /* log(x) for x > 0, x != 1: negative below 1 */
        dyad a, b, one;
        dyad_init(&a);
        dyad_init(&b);
        dyad_init(&one);
        if (!(rc = dyad_set_si(&one, 1, 0)) && !(rc = log_end(&a, &v->x, p, 0)) && !(rc = log_end(&b, &v->x, p, 1))) {
            if (dyad_cmp(&v->x, &one) < 0) {
                if (!(rc = dyad_neg(lo, &b))) rc = dyad_neg(hi, &a);
            } else if (!(rc = dyad_copy(lo, &a))) {
                rc = dyad_copy(hi, &b);
            }
            if (!rc && dyad_sign(lo) <= 0) *ok = 0;
        }
        dyad_free(&a);
        dyad_free(&b);
        dyad_free(&one);
    }
    if (!rc && *ok && v->scale && !(rc = dyad_mul_exact(lo, lo, v->scale))) rc = dyad_mul_exact(hi, hi, v->scale);
    return rc;
}

/* FN_RATIO's value |num| c / den as integers n / d (n, d > 0) */
static int ratio_parts(bigint *n, bigint *d, const fval *v) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_abs(&t, &v->x);
    if (!rc && v->scale) rc = dyad_mul_exact(&t, &t, v->scale);
    if (!rc) rc = t.e >= 0 ? big_shl(n, &t.m, t.e) : big_copy(n, &t.m);
    if (!rc) rc = v->a->e >= 0 ? big_shl(d, &v->a->m, v->a->e) : big_copy(d, &v->a->m);
    if (!rc && t.e < 0) rc = big_shl(d, d, -t.e);
    n->neg = d->neg = 0;
    dyad_free(&t);
    return rc;
}

/* fn_floor for an exact rational, by exact division: exact where a gradient's factors leave it a dyadic; no precision cap */
static int ratio_floor(bigint *r, int *exact, int64_t *u, const fval *v, int64_t bits) {
    bigint n, d, a, b;
    big_init(&n);
    big_init(&d);
    big_init(&a);
    big_init(&b);
    int rc = ratio_parts(&n, &d, v);
    *u = rc ? 0 : bits - 1 - (big_bits(&n) - big_bits(&d));
    for (int tries = 0; !rc && tries < 3; tries++) {
        /* r = floor(n 2**u / d), adjusted until it has exactly `bits` bits */
        if ((rc = *u >= 0 ? big_shl(&a, &n, *u) : big_copy(&a, &n)) || (rc = *u >= 0 ? big_copy(&b, &d) : big_shl(&b, &d, -*u)) ||
            (rc = big_divmod(r, exact, &a, &b)))
            break;
        int64_t got = big_bits(r);
        if (got == bits) break;
        *u += bits - got;
    }
    if (!rc && big_bits(r) != bits) rc = EXACTREF_INTERNAL;
    big_free(&n);
    big_free(&d);
    big_free(&a);
    big_free(&b);
    return rc;
}

/* fn_cmp for an exact rational: the sign of n / d - a / b, exactly */
static int ratio_cmp(int *sign, const fval *v, const bigint *a, const bigint *b) {
    bigint n, d, l, r;
    big_init(&n);
    big_init(&d);
    big_init(&l);
    big_init(&r);
    int rc = ratio_parts(&n, &d, v);
    if (!rc) rc = big_mul(&l, &n, b);
    if (!rc) rc = big_mul(&r, a, &d);
    if (!rc) *sign = big_cmp_mag(&l, &r);
    big_free(&n);
    big_free(&d);
    big_free(&l);
    big_free(&r);
    return rc;
}

/* r = floor(|v| * 2**u) with exactly `bits` bits, the u chosen, and whether |v| is exactly
   r * 2**-u (an exact value only): the enclosure is refined until it lies in [r, r + 1] 2**-u.
   A transcendental value equals no dyadic, so it lies strictly inside its enclosure and strictly
   inside that unit interval, even where an end of the enclosure is an end of the interval (a
   value just below 1 enclosed by [1 - 2**-p, 1]). */
static int ratio_floor(bigint *r, int *exact, int64_t *u, const fval *v, int64_t bits);

static int fn_floor(bigint *r, int *exact, int64_t *u, const fval *v, int64_t bits) {
    if (v->fn == FN_RATIO) return ratio_floor(r, exact, u, v, bits);
    dyad lo, hi;
    bigint t, one, next;
    dyad_init(&lo);
    dyad_init(&hi);
    big_init(&t);
    big_init(&one);
    big_init(&next);
    int rc = big_set_word(&one, 1, 0), ok, found = 0;
    for (int64_t p = bits + 16; !rc && !found; p *= 2) {
        if (p > v->cap && v->fn != FN_EXACT) { /* an exact value needs no refinement */
            rc = EXACTREF_UNDECIDED;
        } else if (!(rc = enclose(&lo, &hi, &ok, v, p)) && ok) {
            *u = bits - 1 - top_bit(&lo);
            /* t = ceil(hi * 2**u): r for an exact value on the grid, else at most r + 1 */
            if (!(rc = dyad_to_fixed(r, &lo, *u, 0)) && !(rc = dyad_to_fixed(&t, &hi, *u, 1)) && !(rc = big_add(&next, r, &one)))
                found = !big_cmp_mag(&t, r) || !big_cmp_mag(&t, &next);
        }
    }
    /* an exact value's ends are one point: it is r * 2**-u when the shift lost nothing */
    if (!rc) *exact = v->fn == FN_EXACT && !big_cmp_mag(&t, r);
    dyad_free(&lo);
    dyad_free(&hi);
    big_free(&t);
    big_free(&one);
    big_free(&next);
    return rc;
}

/* pt = the dyadic that rounds as v does in every format of precision at most p and in every
   rounding mode: v itself when it is exact, else the middle of the unit interval that holds it. */
static int fn_point(dyad *pt, int *exact, const fval *v, int64_t p) {
    int64_t u;
    int rc = fn_floor(&pt->m, exact, &u, v, p + 2);
    if (rc) return rc;
    pt->e = -u;
    if (!*exact) {
        bigint one;
        big_init(&one);
        if (!(rc = big_shl(&pt->m, &pt->m, 1)) && !(rc = big_set_word(&one, 1, 0))) rc = big_add(&pt->m, &pt->m, &one);
        big_free(&one);
        pt->e -= 1;
    }
    pt->m.neg = v->neg;
    return rc;
}

/* A point beyond both formats' values by 256 binary places is replaced by one that is 256 places
   beyond: it rounds and compares with every value of either format as the point does, and keeps
   the numbers that follow small. Its unit interval lies wholly beyond too, so library_values finds
   each of its values at once: above, 3 2**(high - 1), the middle of 2**high to 2**(high + 1) (an
   interval reaching down to 0 would hold every value of the format); below, 2**low, the middle of
   0 to 2**(low + 1). */
static int stand_in(dyad *pt, const floatfmt *a, const floatfmt *b) {
    int64_t high = (a->emax > b->emax ? a->emax : b->emax) + 256, al = a->emin - a->man_bits, bl = b->emin - b->man_bits;
    int64_t low = (al < bl ? al : bl) - 256, top = top_bit(pt);
    if (top <= high && top >= low) return 0;
    int neg = pt->m.neg, rc = big_set_word(&pt->m, top > high ? 3 : 1, 0);
    pt->m.neg = neg;
    pt->e = top > high ? high - 1 : low;
    return rc;
}

/* The sign of |v| - a / b for integers a >= 0 and b > 0, as library_values takes it: the
   enclosure is refined until a / b is not strictly inside it (a transcendental value is). */
static int fn_cmp(int *sign, const void *value_of, const bigint *a, const bigint *b) {
    const fval *v = value_of;
    if (v->fn == FN_RATIO) return ratio_cmp(sign, v, a, b);
    dyad lo, hi;
    bigint t, s;
    dyad_init(&lo);
    dyad_init(&hi);
    big_init(&t);
    big_init(&s);
    int rc = 0, ok, found = 0;
    for (int64_t p = 64; !rc && !found; p *= 2) {
        if (p > v->cap && v->fn != FN_EXACT) {
            rc = EXACTREF_UNDECIDED;
            break;
        }
        if ((rc = enclose(&lo, &hi, &ok, v, p)) || !ok) continue;
        for (int side = 0; !rc && !found && side < 2; side++) {
            /* the sign of end * b - a, with end = m 2**e */
            const dyad *end = side ? &hi : &lo;
            if ((rc = big_mul(&t, &end->m, b))) break;
            rc = end->e >= 0 ? big_shl(&t, &t, end->e) : big_shl(&s, a, -end->e);
            if (rc) break;
            t.neg = 0;
            int c = big_cmp_mag(&t, end->e >= 0 ? a : &s);
            if (!dyad_cmp(&lo, &hi)) {
                *sign = c;
                found = 1;
            } else if (side ? c <= 0 : c >= 0) {
                *sign = side ? -1 : 1;
                found = 1;
            }
        }
    }
    dyad_free(&lo);
    dyad_free(&hi);
    big_free(&t);
    big_free(&s);
    return rc;
}

/* The exact entry of v: the value itself, or the unit interval at 130 bits that holds it. */
static int fn_entry(entry *e, const fval *v, const bigint *r, int exact, int64_t u) {
    bigint up, one;
    dyad lo, hi;
    big_init(&up);
    big_init(&one);
    dyad_init(&lo);
    dyad_init(&hi);
    int wide, rc;
    if (v->fn == FN_RATIO) {
        if (!(rc = ratio_parts(&up, &one, v))) rc = entry_ratio(e, v->neg, &up, &one);
    } else if (exact) {
        rc = entry_value(e, VALUE_FINITE, v->neg, r, -u);
    } else if (!(rc = dyad_from_big(&lo, r, -u)) && !(rc = big_set_word(&one, 1, 0)) && !(rc = big_add(&up, r, &one)) && !(rc = dyad_from_big(&hi, &up, -u))) {
        lo.m.neg = hi.m.neg = v->neg;
        rc = v->neg ? entry_interval(e, &wide, &hi, &lo) : entry_interval(e, &wide, &lo, &hi);
        if (!rc && wide) rc = EXACTREF_INTERNAL;
    }
    big_free(&up);
    big_free(&one);
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* The dyadics the functions' exact cases and arguments need. */
typedef struct {
    dyad one, minus_one, half, quarter, two, arg;
    pow_term pw; /* pow's term, and the dyadics its values are views of */
    dyad val, ym1;
} consts;

static int consts_init(consts *k) {
    dyad_init(&k->one);
    dyad_init(&k->minus_one);
    dyad_init(&k->arg);
    dyad_init(&k->half);
    dyad_init(&k->quarter);
    dyad_init(&k->two);
    pow_kind_init(&k->pw.c);
    dyad_init(&k->pw.x);
    dyad_init(&k->pw.y);
    dyad_init(&k->pw.s);
    dyad_init(&k->val);
    dyad_init(&k->ym1);
    int rc = dyad_set_si(&k->one, 1, 0);
    if (!rc) rc = dyad_set_si(&k->two, 2, 0);
    if (!rc) rc = dyad_set_si(&k->half, 1, -1);
    if (!rc) rc = dyad_set_si(&k->quarter, 1, -2);
    return rc ? rc : dyad_set_si(&k->minus_one, -1, 0);
}

static void consts_free(consts *k) {
    dyad_free(&k->one);
    dyad_free(&k->minus_one);
    dyad_free(&k->arg);
    dyad_free(&k->half);
    dyad_free(&k->quarter);
    dyad_free(&k->two);
    pow_kind_free(&k->pw.c);
    dyad_free(&k->pw.x);
    dyad_free(&k->pw.y);
    dyad_free(&k->pw.s);
    dyad_free(&k->val);
    dyad_free(&k->ym1);
}

/* The forward at x: r the result where it is special or a zero and the return 0; else the
   return 1 and v the value to enclose (an exact case as FN_EXACT), its argument a view of x, of
   a constant, or of k's arg. *rc is set where arithmetic fails, with the return 0. */
static int forward_at(value *r, fval *v, consts *k, const value *x, int fn, int *rc) {
    r->kind = VALUE_FINITE;
    r->neg = 0;
    v->scale = NULL;
    v->neg = 0;
    *rc = 0;
    int zero = x->kind == VALUE_FINITE && !x->v.m.n, positive_inf = x->kind == VALUE_INFINITE && !x->neg;
    if (x->kind == VALUE_NAN) {
        r->kind = VALUE_NAN;
        return 0;
    }
    if (fn == FN_EXP || fn == FN_EXPM1) {
        if (positive_inf) {
            r->kind = VALUE_INFINITE; /* exp(inf) = expm1(inf) = inf */
            return 0;
        }
        if (x->kind == VALUE_INFINITE) {
            if (fn == FN_EXP) return 0; /* exp(-inf) = +0 */
            v->fn = FN_EXACT;           /* expm1(-inf) = -1 */
            v->x = k->minus_one;
            v->neg = 1;
            return 1;
        }
        if (zero && fn == FN_EXPM1) {
            r->neg = x->neg; /* expm1 keeps a zero's sign */
            return 0;
        }
        v->fn = zero ? FN_EXACT : fn; /* exp(0) = 1 */
        v->x = zero ? k->one : x->v;
        v->neg = fn == FN_EXPM1 && x->neg;
        return 1;
    }
    if (fn == FN_TANH || fn == FN_SIGMOID || fn == FN_DTANH || fn == FN_DSIGMOID) {
        const dyad *exact = NULL;
        if (x->kind == VALUE_INFINITE) {
            /* tanh(+-inf) = +-1, sigmoid(inf) = 1 and sigmoid(-inf) = +0; both factors are +0 there */
            if (fn == FN_TANH) exact = x->neg ? &k->minus_one : &k->one;
            else if (fn == FN_SIGMOID && positive_inf) exact = &k->one;
            else return 0;
        } else if (zero) {
            /* tanh keeps a zero's sign; sigmoid(0) = 1/2, and the factors are 1/4 and 1 */
            if (fn == FN_TANH) {
                r->neg = x->neg;
                return 0;
            }
            exact = fn == FN_SIGMOID ? &k->half : fn == FN_DSIGMOID ? &k->quarter : &k->one;
        }
        v->fn = exact ? FN_EXACT : fn;
        v->x = exact ? *exact : x->v;
        v->neg = fn == FN_TANH && x->neg;
        return 1;
    }
    if (fn == FN_ERF || fn == FN_ERFC || fn == FN_DERF || fn == FN_DERFC) {
        const dyad *exact = NULL;
        if (x->kind == VALUE_INFINITE) {
            /* erf(+-inf) = +-1, erfc(-inf) = 2, erfc(inf) = +0; the derivative factors are +-0 there (erfc's -0) */
            if (fn == FN_ERF) {
                exact = x->neg ? &k->minus_one : &k->one;
            } else if (fn == FN_ERFC && x->neg) {
                exact = &k->two;
            } else {
                r->neg = fn == FN_DERFC;
                return 0;
            }
        } else if (zero && fn == FN_ERF) {
            r->neg = x->neg; /* erf keeps a zero's sign */
            return 0;
        } else if (zero && fn == FN_ERFC) {
            exact = &k->one;
        }
        v->fn = exact ? FN_EXACT : fn;
        v->x = exact ? *exact : x->v;
        v->neg = fn == FN_ERF ? x->neg : fn == FN_DERFC;
        return 1;
    }
    if (fn == FN_SIN || fn == FN_COS || fn == FN_NSIN) {
        /* NaN at +-inf; sin keeps a zero's sign (-sin gives the other), cos(+-0) = 1 */
        if (x->kind == VALUE_INFINITE) {
            r->kind = VALUE_NAN;
            return 0;
        }
        if (zero && fn != FN_COS) {
            r->neg = fn == FN_SIN ? x->neg : !x->neg;
            return 0;
        }
        v->fn = zero ? FN_EXACT : fn;
        v->x = zero ? k->one : x->v;
        if (!zero) {
            /* the sign, from Lemma Z's enclosure refined from 64 bits until it excludes 0 */
            dyad c[2], s[2];
            for (int j = 0; j < 2; j++) {
                dyad_init(&c[j]);
                dyad_init(&s[j]);
            }
            int found = 0;
            for (int64_t p = 64; !*rc && !found && p <= v->cap; p *= 2) {
                if ((*rc = cos_sin_bounds(c, s, &x->v, p))) break;
                const dyad *e = fn == FN_COS ? c : s;
                if (dyad_sign(&e[0]) > 0 || dyad_sign(&e[1]) < 0) {
                    found = 1;
                    v->neg = (dyad_sign(&e[1]) < 0) != (fn == FN_NSIN);
                }
            }
            if (!*rc && !found) *rc = EXACTREF_UNDECIDED;
            for (int j = 0; j < 2; j++) {
                dyad_free(&c[j]);
                dyad_free(&s[j]);
            }
        }
        return !*rc;
    }
    if (is_gamma_fn(fn)) {
        int n = fn == FN_LGAMMA ? -1 : psi_order(fn);
        if (x->kind == VALUE_INFINITE) {
            /* +inf: log Gamma and digamma +inf, polygamma 0 with (-1)**(n + 1)'s sign; -inf: no limit, so log Gamma's
               +inf by convention (C99 Annex F), and NaN for the others */
            if (x->neg) {
                r->kind = n < 0 ? VALUE_INFINITE : VALUE_NAN;
            } else if (n >= 1) {
                r->neg = n % 2 == 0;
            } else {
                r->kind = VALUE_INFINITE;
            }
            return 0;
        }
        if (zero || (dyad_sign(&x->v) < 0 && is_integer(&x->v))) {
            /* the poles: log Gamma +inf; digamma -inf at +0, +inf at -0, NaN at the negative integers; polygamma at
               +0 (-1)**(n + 1) inf, at -0 +inf, at a negative integer +inf for odd n and NaN for even n */
            r->kind = VALUE_INFINITE;
            if (n < 0) return 0;
            if (zero) {
                r->neg = !x->neg && (n == 0 || n % 2 == 0);
            } else if (n == 0 || n % 2 == 0) {
                r->kind = VALUE_NAN;
            }
            return 0;
        }
        if (fn == FN_LGAMMA && dyad_sign(&x->v) > 0 && is_integer(&x->v) && (!dyad_cmp(&x->v, &k->one) || !dyad_cmp(&x->v, &k->two))) return 0; /* log Gamma(1) = log Gamma(2) = +0 */
        v->fn = fn;
        v->x = x->v;
        *rc = gamma_sign(&v->neg, fn, &x->v, v->cap);
        return !*rc;
    }
    if (FN_IS_ACTIVATION(fn)) {
        /* softplus's t = beta x takes beta's sign; at +-inf the limits (gelu, its tanh form, and silu -0 at -inf and inf
           at inf; softplus inf / beta at t = inf and +-0 at t = -inf), and the derivatives PyTorch's formulas by IEEE's
           rules: NaN (inf times 0), but softplus's z / (z + 1), +0 at t = -inf */
        int softplus = fn == FN_SOFTPLUS || fn == FN_DSOFTPLUS, beta_neg = softplus && dyad_sign(v->a) < 0;
        int derivative = fn >= FN_DGELU, t_neg = x->neg != beta_neg;
        if (x->kind == VALUE_INFINITE) {
            if (derivative) {
                r->kind = fn == FN_DSOFTPLUS && t_neg ? VALUE_FINITE : VALUE_NAN;
            } else if (softplus) {
                r->kind = t_neg ? VALUE_FINITE : VALUE_INFINITE;
                r->neg = beta_neg;
            } else {
                r->kind = x->neg ? VALUE_FINITE : VALUE_INFINITE;
                r->neg = x->neg;
            }
            return 0;
        }
        if (zero && derivative) {
            v->fn = FN_EXACT; /* every derivative is 1/2 at 0 */
            v->x = k->half;
            return 1;
        }
        if (zero && !softplus) {
            r->neg = x->neg; /* x times a positive factor */
            return 0;
        }
        v->fn = fn;
        v->x = x->v;
        if (!derivative || fn == FN_DSOFTPLUS) {
            v->neg = softplus ? beta_neg && fn == FN_SOFTPLUS : x->neg;
            return 1;
        }
        /* a derivative's sign, from the enclosure refined from 64 bits until it excludes 0 */
        static const int which[] = {ACT_DGELU, ACT_DGELUT, ACT_DSILU};
        dyad lo, hi;
        dyad_init(&lo);
        dyad_init(&hi);
        int found = 0;
        for (int64_t p = 64; !*rc && !found && p <= v->cap; p *= 2) {
            if ((*rc = activation_point(&lo, &hi, which[fn - FN_DGELU], &x->v, NULL, p))) break;
            if (dyad_sign(&lo) > 0 || dyad_sign(&hi) < 0) {
                found = 1;
                v->neg = dyad_sign(&hi) < 0;
            }
        }
        if (!*rc && !found) *rc = EXACTREF_UNDECIDED;
        dyad_free(&lo);
        dyad_free(&hi);
        return !*rc;
    }
    if (fn == FN_ERFCX || fn == FN_DERFCX) {
        if (x->kind == VALUE_INFINITE) {
            /* erfcx(inf) = +0 and erfcx(-inf) = inf; the derivative's formula gives NaN at inf (inf times 0) and -inf at -inf */
            if (fn == FN_ERFCX) {
                r->kind = x->neg ? VALUE_INFINITE : VALUE_FINITE;
            } else {
                r->kind = x->neg ? VALUE_INFINITE : VALUE_NAN;
                r->neg = x->neg;
            }
            return 0;
        }
        v->fn = zero && fn == FN_ERFCX ? FN_EXACT : fn; /* erfcx(0) = 1 */
        v->x = zero && fn == FN_ERFCX ? k->one : x->v;
        v->neg = fn == FN_DERFCX;
        return 1;
    }
    /* log, and log1p as the log of 1 + x */
    const dyad *arg = &x->v;
    if (fn == FN_LOG1P) {
        if (zero) {
            r->neg = x->neg; /* log1p keeps a zero's sign */
            return 0;
        }
        if (x->kind == VALUE_FINITE) {
            if ((*rc = dyad_add_exact(&k->arg, &x->v, &k->one))) return 0;
            arg = &k->arg;
        }
    }
    int arg_zero = fn == FN_LOG1P ? x->kind == VALUE_FINITE && !k->arg.m.n : zero;
    int arg_negative = fn == FN_LOG1P && x->kind == VALUE_FINITE ? k->arg.m.neg : x->neg;
    /* -inf at a zero argument, NaN below it, inf at inf, and +0 at the argument 1 */
    if (arg_zero) {
        r->kind = VALUE_INFINITE;
        r->neg = 1;
        return 0;
    }
    if (arg_negative) {
        r->kind = VALUE_NAN;
        return 0;
    }
    if (positive_inf) {
        r->kind = VALUE_INFINITE;
        return 0;
    }
    int side = dyad_cmp(arg, &k->one);
    if (!side) return 0;
    v->fn = FN_LOG;
    v->x = *arg;
    v->neg = side < 0;
    return 1;
}

/* A special or zero result r written with its entry. */
static int store_special(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                         const value *r, bigint *bits) {
    bigint none;
    big_init(&none);
    entry e;
    int rc = floatfmt_encode(bits, out, r->kind, r->neg, &none, 0, rnd, ovf);
    if (!rc) rc = entry_value(&e, r->kind, r->neg, &none, 0);
    if (!rc) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    big_free(&none);
    return rc;
}

/* The value v written: its rounding to out and its exact entry, from one unit interval at 130
   bits or the format's precision plus 2, whichever is more. */
static int store_value(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                       const fval *v, dyad *pt, bigint *bits) {
    entry e;
    int64_t u, p = out->man_bits + 3 > 130 ? out->man_bits + 3 : 130;
    int exact, rc = fn_floor(&pt->m, &exact, &u, v, p);
    if (!rc) rc = fn_entry(&e, v, &pt->m, exact, u);
    if (!rc) {
        pt->e = -u;
        if (!exact) {
            bigint one;
            big_init(&one);
            if (!(rc = big_shl(&pt->m, &pt->m, 1)) && !(rc = big_set_word(&one, 1, 0))) rc = big_add(&pt->m, &pt->m, &one);
            big_free(&one);
            pt->e -= 1;
        }
        pt->m.neg = v->neg;
    }
    if (!rc && !(rc = encode_dyad(bits, out, pt, rnd, ovf))) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    return rc;
}

/* The product g * R by IEEE 754's rules on exact values, for a gradient g and the forward's
   result R (special or zero in r; a value to enclose in v when to_enclose): r the product where
   it is special or zero and the return 0; else the return 1, with v given g's sign and
   magnitude as its factor. */
static int gradient_at(value *r, fval *v, dyad *scale, int to_enclose, const value *g) {
    int g_zero = g->kind == VALUE_FINITE && !g->v.m.n, r_zero = !to_enclose && r->kind == VALUE_FINITE;
    int sign = (g->neg != 0) != (to_enclose ? v->neg != 0 : r->neg != 0);
    if (g->kind == VALUE_NAN || (!to_enclose && r->kind == VALUE_NAN) || (g_zero && !to_enclose && r->kind == VALUE_INFINITE) ||
        (g->kind == VALUE_INFINITE && r_zero)) {
        r->kind = VALUE_NAN;
        r->neg = 0;
        return 0;
    }
    if (g->kind == VALUE_INFINITE || (!to_enclose && r->kind == VALUE_INFINITE)) {
        r->kind = VALUE_INFINITE;
        r->neg = sign;
        return 0;
    }
    if (g_zero || r_zero) {
        r->kind = VALUE_FINITE;
        r->neg = sign;
        return 0;
    }
    if (dyad_abs(scale, &g->v)) return -1;
    v->scale = scale;
    v->neg = sign;
    return 1;
}

/* A gradient that is a quotient, written: log1p's g / (1 + x) by IEEE 754's rules on exact values, rounded
   exactly as divide's reference is. */
static int store_quotient(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                          const value *g, const value *x, consts *k, bigint *bits) {
    value y;
    bigint num, den, none;
    dyad_init(&y.v);
    big_init(&num);
    big_init(&den);
    big_init(&none);
    entry e;
    /* y = x + 1: an infinity and NaN stay, and -1 + 1 is +0 */
    int kind, neg, rc = 0;
    y.kind = x->kind;
    y.neg = x->neg;
    if (x->kind == VALUE_FINITE && !(rc = dyad_add_exact(&y.v, &x->v, &k->one))) y.neg = y.v.m.neg;
    if (!rc && !(rc = exact_quotient(&kind, &neg, &num, &den, g, &y)) && !(rc = encode_quotient(bits, out, kind, neg, &num, &den, rnd, ovf)))
        rc = kind == VALUE_FINITE ? entry_ratio(&e, neg, &num, &den) : entry_value(&e, kind, neg, &none, 0);
    if (!rc) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    dyad_free(&y.v);
    big_free(&num);
    big_free(&den);
    big_free(&none);
    return rc;
}

/* The reference of elements i0 .. i1 - 1 of f(x), or with g of f's gradient: g * exp(x) for exp
   and expm1, g / (1 + x) for log1p (log's, g / x, is divide's own reference), g (1 - tanh(x)**2)
   for tanh, g s (1 - s) with s = sigmoid(x) for sigmoid, and g (+-2 / sqrt(pi)) e**(-x x) for erf and erfc. The encodings
   and the exact entries. On EXACTREF_UNDECIDED *at is the element that was not decided within
   the cap. */
int function_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *pg, const unsigned char *g, int g_big,
                       const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf,
                       int64_t cap, const dyad *param, size_t *at) {
    if ((fn == FN_SOFTPLUS) != (param != NULL)) return EXACTREF_INTERNAL;
    if (g && fn == FN_LOG) return EXACTREF_INTERNAL;
    value vx, vg, r;
    dyad pt, scale;
    bigint bits;
    consts k;
    dyad_init(&vx.v);
    dyad_init(&vg.v);
    dyad_init(&r.v);
    dyad_init(&pt);
    dyad_init(&scale);
    big_init(&bits);
    fval v;
    v.cap = cap;
    v.a = param; /* softplus's beta */
    int rc = consts_init(&k);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (g && (rc = part_read(&vg, pg, g, i, g_big)))) break;
        if (g && fn == FN_LOG1P) {
            rc = store_quotient(enc, flags, mids, i - i0, out, size, rnd, ovf, &vg, &vx, &k, &bits);
            continue;
        }
        /* a gradient here is g times a factor: the exponential for exp and expm1, and the derivative for tanh and sigmoid */
        int factor = fn == FN_TANH ? FN_DTANH : fn == FN_SIGMOID ? FN_DSIGMOID : fn == FN_ERF ? FN_DERF : fn == FN_ERFC ? FN_DERFC : fn == FN_ERFCX ? FN_DERFCX
                     : fn == FN_LGAMMA ? FN_DIGAMMA : fn == FN_DIGAMMA ? FN_PSI_BASE + 1 : is_gamma_fn(fn) ? fn + 1 : fn == FN_SIN ? FN_COS
                     : fn == FN_COS ? FN_NSIN : FN_IS_ACTIVATION(fn) ? fn + (FN_DGELU - FN_GELU) : FN_EXP;
        int to_enclose = forward_at(&r, &v, &k, &vx, g ? factor : fn, &rc);
        if (rc) break;
        if (g) {
            to_enclose = gradient_at(&r, &v, &scale, to_enclose, &vg);
            if (to_enclose < 0) {
                rc = EXACTREF_NOMEM;
                break;
            }
        }
        rc = to_enclose ? store_value(enc, flags, mids, i - i0, out, size, rnd, ovf, &v, &pt, &bits)
                        : store_special(enc, flags, mids, i - i0, out, size, rnd, ovf, &r, &bits);
    }
    dyad_free(&vx.v);
    dyad_free(&vg.v);
    dyad_free(&r.v);
    dyad_free(&pt);
    dyad_free(&scale);
    big_free(&bits);
    consts_free(&k);
    return rc;
}

/* f(x) rounded to the side at w bits, for an x inside f's domain: 0 at f's zero, and past the
   saturation point a point beyond every format (exp and expm1 above), 0 (exp below) or the
   numbers next to -1 (expm1 below). */
static int fn_end(dyad *r, int fn, const dyad *x, int64_t w, int up, consts *k) {
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    int rc = 0, sign = dyad_sign(x), far = sign && top_bit(x) >= SATURATED;
    if (fn == FN_EXP) {
        rc = far && sign > 0 ? dyad_set_si(r, 1, 4 * EXACT_LIMIT) : exp_clamped(r, x, w, up);
    } else if (fn == FN_EXPM1) {
        if (!sign) {
            rc = dyad_set_si(r, 0, 0);
        } else if (far && sign > 0) {
            rc = dyad_set_si(r, 1, 4 * EXACT_LIMIT);
        } else if (far) {
            /* in (-1, -1 + 2**-w) */
            if (!(rc = dyad_set_si(r, -1, 0)) && up && !(rc = dyad_set_si(&lo, 1, -w))) rc = dyad_add_exact(r, r, &lo);
        } else if (!(rc = expm1_bounds(&lo, &hi, x, w))) {
            rc = dyad_copy(r, up ? &hi : &lo);
        }
    } else if (fn == FN_ERF || fn == FN_ERFC || fn == FN_ERFCX) {
        if (!sign) {
            rc = fn == FN_ERF ? dyad_set_si(r, 0, 0) : dyad_copy(r, &k->one);
        } else if (!(rc = special_ends(&lo, &hi, fn == FN_ERF ? SP_ERF : fn == FN_ERFC ? SP_ERFC : SP_ERFCX, x, w))) {
            /* erf is odd: below zero the magnitude's ends change places; erfc is positive throughout */
            int negative = fn == FN_ERF && sign < 0;
            if (!(rc = dyad_copy(r, (up != 0) != negative ? &hi : &lo)) && negative) r->m.neg = r->m.n != 0;
        }
    } else if (fn == FN_TANH || fn == FN_SIGMOID) {
        if (!sign) {
            rc = fn == FN_TANH ? dyad_set_si(r, 0, 0) : dyad_copy(r, &k->half);
        } else if (!(rc = logistic_ends(&lo, &hi, fn, x, w))) {
            /* tanh is odd: below zero the magnitude's ends change places */
            int negative = fn == FN_TANH && sign < 0;
            if (!(rc = dyad_copy(r, (up != 0) != negative ? &hi : &lo)) && negative) r->m.neg = r->m.n != 0;
        }
    } else {
        const dyad *arg = x;
        if (fn == FN_LOG1P && !(rc = dyad_add_exact(&k->arg, x, &k->one))) arg = &k->arg;
        if (!rc) rc = log_end(r, arg, w, up);
    }
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* r = c ulp(|x|) in the library's format, c lib's ulps: c 2**(max(top(x), emin) - mantissa), at 0 the smallest step's */
static int library_units(dyad *r, const dyad *x, const round_bound *lib) {
    int64_t top = x->m.n ? top_bit(x) : lib->emin, at = top > lib->emin ? top : lib->emin;
    int rc = dyad_copy(r, &lib->ulps);
    return rc ? rc : dyad_shift(r, at - lib->mantissa);
}

/* Whether a library value of an exact value at most hi may be +inf (proofs/foundations.md, Elementwise library functions, Overflow of C): hi + c ulp(hi)
   reaches L + ulp(L), the value past C's largest one L, as library_values tests it */
static int overflow_in_reach(int *reach, const dyad *hi, const round_bound *lib, int64_t w) {
    *reach = 0;
    if (!lib->active || dyad_sign(hi) <= 0) return 0;
    dyad t, past;
    dyad_init(&t);
    dyad_init(&past);
    int rc = library_units(&t, hi, lib);
    if (!rc) rc = dyad_add(&t, hi, &t, w, 1);
    if (!rc) rc = dyad_set_si(&past, 1, top_bit(&lib->largest) - lib->mantissa);
    if (!rc) rc = dyad_add_exact(&past, &past, &lib->largest);
    if (!rc) *reach = dyad_cmp(&t, &past) >= 0;
    dyad_free(&t);
    dyad_free(&past);
    return rc;
}

/* r = v - c ulp(v) at v = P, rounded down, where it is below r */
static int lower_at(dyad *r, dyad *t, dyad *s, int64_t top, const round_bound *lib, int64_t w) {
    int rc = dyad_set_si(t, 1, top);
    if (!rc) rc = library_units(s, t, lib);
    if (!rc) rc = sub_dir(t, t, s, w, 0);
    if (!rc && dyad_cmp(t, r) < 0) rc = dyad_copy(r, t);
    return rc;
}

/* r = the lowest of v - c ulp(|v|) over v in [lo, hi], rounded down (proofs/foundations.md, Elementwise library functions, Uncertain inputs;
   A library value over a positive range). Below 0 it rises with v, so lo's value is the lowest there (at least bottom,
   where bottom is given and lo < 0), and from 0 up it is at least -c ulp(0), above lo's for lo <= 0. From 0 up it rises
   within a binade and drops at each power of two P to P - c ulp(P), which rises with P for c <= 2**(p - 1) and falls
   for a larger c: so the lowest is lo's, or the value at the power of two above lo or at the largest power of two at
   most hi, where [lo, hi] holds them. With flush, a value or library value below 2**emin may be a zero, the lowest of
   those positive. With up, the highest of v + c ulp(|v|), the same rule on -hi and -lo, negated. */
static int library_end(dyad *r, const dyad *lo, const dyad *hi, const dyad *bottom, const round_bound *lib, int64_t w, int up) {
    dyad start, other, s, t;
    dyad_init(&start);
    dyad_init(&other);
    dyad_init(&s);
    dyad_init(&t);
    int rc = up ? dyad_neg(&start, hi) : dyad_copy(&start, lo);
    if (!rc) rc = up ? dyad_neg(&other, lo) : dyad_copy(&other, hi);
    if (!rc) rc = library_units(&s, &start, lib);
    if (!rc) rc = sub_dir(r, &start, &s, w, 0);
    if (!rc && bottom && dyad_sign(&start) < 0 && dyad_cmp(r, bottom) < 0) rc = dyad_copy(r, bottom);
    if (!rc && dyad_sign(&other) > 0) {
        int above = dyad_sign(&start) > 0, crosses = !above || top_bit(&other) > top_bit(&start);
        if (above && crosses) rc = lower_at(r, &t, &s, top_bit(&start) + 1, lib, w);
        if (!rc && crosses) rc = lower_at(r, &t, &s, top_bit(&other), lib, w);
    }
    if (!rc && lib->flush && dyad_sign(r) > 0 && top_bit(r) < lib->emin) rc = dyad_set_si(r, 0, 0);
    if (!rc && up) rc = dyad_neg(r, r);
    dyad_free(&start);
    dyad_free(&other);
    dyad_free(&s);
    dyad_free(&t);
    return rc;
}

/* r = x - c ulp(|x|) at x's own binade, rounded down, or with up x + c ulp(|x|) rounded up: for a correct rounding (b's
   ulps 1/2) an |x| exactly a power of two above 2**emin takes the ulp of the binade below it, as that value of the
   format rounds to itself (foundations.md, Lemma 1, One rounding at each end) */
static int rounding_end(dyad *r, const dyad *x, const round_bound *b, int64_t w, int up) {
    dyad s;
    dyad_init(&s);
    int rc = library_units(&s, x, b);
    if (!rc && x->m.n && big_trailing(&x->m) == (int64_t)big_bits(&x->m) - 1 && top_bit(x) > b->emin) rc = dyad_shift(&s, -1);
    if (!rc) rc = up ? dyad_add(r, x, &s, w, 1) : sub_dir(r, x, &s, w, 0);
    dyad_free(&s);
    return rc;
}

/* lean_or_left for a correct rounding (b's ulps 1/2), which is monotone (foundations.md, Lemma 1, One rounding at each
   end): each end moves by Lemma 1 at its own binade alone (rounding_end), and snapped inward it rises with the end, so
   that a wider interval never gives a narrower range; with flush, where the interval reaches below 2**emin in
   magnitude, each end moves 2**emin further (Lemma 1's flushing case). Each end is clipped to the largest finite value
   and snapped inward to the grid, then joined with the interval itself (the rounding left out); *unb where a point may
   round past the largest finite value. */
static int lean_or_left_each(ivl *x, const round_bound *b, int64_t w, int *unb) {
    if (!b->active) return 0;
    dyad mag, lo, hi, t;
    dyad *ds[] = {&mag, &lo, &hi, &t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = ends_magnitude(&mag, &x->lo, &x->hi);
    if (!rc && lean_overflows(b, &mag)) *unb = 1;
    if (rc || *unb || !dyad_sign(&mag)) goto done;
    if ((rc = rounding_end(&lo, &x->lo, b, w, 0)) || (rc = rounding_end(&hi, &x->hi, b, w, 1))) goto done;
    if (b->flush) {
        /* the end nearest 0, or 0 itself, below 2**emin */
        int across = dyad_sign(&x->lo) <= 0 && dyad_sign(&x->hi) >= 0;
        if (across || top_bit(dyad_sign(&x->lo) > 0 ? &x->lo : &x->hi) < b->emin) {
            if ((rc = dyad_set_si(&t, -1, b->emin)) || (rc = dyad_add(&lo, &lo, &t, w, 0)) || (rc = dyad_set_si(&t, 1, b->emin)) ||
                (rc = dyad_add(&hi, &hi, &t, w, 1)))
                goto done;
        }
    }
    /* clipped to [-largest, largest], snapped inward unless that empties it */
    if ((rc = dyad_neg(&t, &b->largest))) goto done;
    if (dyad_cmp(&lo, &t) < 0 && (rc = dyad_copy(&lo, &t))) goto done;
    if (dyad_cmp(&hi, &b->largest) > 0 && (rc = dyad_copy(&hi, &b->largest))) goto done;
    if ((rc = dyad_copy(&mag, &lo)) || (rc = dyad_copy(&t, &hi)) || (rc = grid_end(&mag, b->emin, b->mantissa, 1)) ||
        (rc = grid_end(&t, b->emin, b->mantissa, 0)))
        goto done;
    if (dyad_cmp(&mag, &t) <= 0 && ((rc = dyad_copy(&lo, &mag)) || (rc = dyad_copy(&hi, &t)))) goto done;
    if (dyad_cmp(&lo, &x->lo) < 0 && (rc = dyad_copy(&x->lo, &lo))) goto done;
    if (dyad_cmp(&hi, &x->hi) > 0) rc = dyad_copy(&x->hi, &hi);
done:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* The exponentials' values before the final rounding over q, the interval of their exact values (proofs/foundations.md, Elementwise library functions,
   Uncertain inputs): a library value within lib's c ulps, or the value itself. *reach where +inf is one (q.hi past
   what Lemma 1 bounds, or a library value of it reaching past C's largest value). Each end is widened by its own
   binade (library_end): the upper end where Lemma 1 bounds it, clipped to C's largest value (past it q.hi stays, the
   rounding left out), and the lower end, for expm1 at least -1 - c ulp(1/2) from the values below 0, which lie above
   -1 (where it is above C's largest value q.lo stays, the rounding left out); each snapped inward to C's grid, then
   joined with q. */
static int exponential_values(ivl *q, int *reach, int fn, const round_bound *lib, int64_t w) {
    dyad lower, upper, bottom;
    dyad_init(&lower);
    dyad_init(&upper);
    dyad_init(&bottom);
    int past = lean_overflows(lib, &q->hi), rc = 0;
    *reach = past;
    if (fn == FN_EXPM1) {
        /* bottom = -1 - c ulp(1/2) */
        dyad minus_one;
        dyad_init(&minus_one);
        if (!(rc = dyad_set_si(&bottom, 1, -1)) && !(rc = library_units(&bottom, &bottom, lib)) && !(rc = dyad_neg(&bottom, &bottom)) &&
            !(rc = dyad_set_si(&minus_one, -1, 0)))
            rc = dyad_add_exact(&bottom, &bottom, &minus_one);
        dyad_free(&minus_one);
    }
    /* both ends from q as it is: the lower end the lowest value of C at or above its bound; where that bound is above C's
       largest value no library value is finite, and the lowest finite value is q.lo itself, the rounding left out */
    int beyond = 0;
    if (!rc) rc = library_end(&lower, &q->lo, &q->hi, fn == FN_EXPM1 ? &bottom : NULL, lib, w, 0);
    if (!rc) beyond = lib->active && dyad_cmp(&lower, &lib->largest) > 0;
    if (!rc && !beyond) rc = grid_end(&lower, lib->emin, lib->mantissa, 1);
    if (!rc && !past) {
        /* the upper end: at most C's largest value, the highest value of C at or below it */
        if (!(rc = overflow_in_reach(reach, &q->hi, lib, w)) && !(rc = library_end(&upper, &q->lo, &q->hi, NULL, lib, w, 1)) &&
            dyad_cmp(&upper, &lib->largest) > 0)
            rc = dyad_copy(&upper, &lib->largest);
        if (!rc) rc = grid_end(&upper, lib->emin, lib->mantissa, 0);
        if (!rc && dyad_cmp(&upper, &q->hi) > 0) rc = dyad_copy(&q->hi, &upper);
    }
    if (!rc && !beyond && dyad_cmp(&lower, &q->lo) < 0) rc = dyad_copy(&q->lo, &lower);
    dyad_free(&lower);
    dyad_free(&upper);
    dyad_free(&bottom);
    return rc;
}

/* tanh's and erf's values before the final rounding over q, an enclosure of their exact values, which lie in (-1, 1)
   (proofs/tanh.md, proofs/erf.md, Uncertain inputs): a library value within lib's c ulps, or the value itself. Each end is widened at its own binade
   (library_end) and held inside [-B, B], B the largest value of C below 1 + c ulp_C(1/2): a library value of a v in
   (-1, 1) is a value of C below |v| + c ulp_C(v) <= |v| + c ulp_C(1/2) in magnitude. An end of q at +-1 or past it
   (an enclosure next to 1) gives +-B, and stands as +-3/4, or as the other end where that is nearer +-1, for the other
   end's powers of two, of which the values, all below 1 in magnitude, pass only those up to 1/2. Each end is then
   snapped inward to C's grid and joined with q. */
static int bounded_values(ivl *q, const round_bound *lib, int64_t w) {
    dyad lower, upper, bound, t, lo, hi;
    dyad *ds[] = {&lower, &upper, &bound, &t, &lo, &hi};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    /* t = 1 + c ulp_C(1/2), and B the grid's value below it: t rounded down, or one step less where t is on the grid */
    int rc = dyad_set_si(&t, 1, -1);
    if (!rc && !(rc = library_units(&bound, &t, lib)) && !(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_add_exact(&t, &t, &bound)) &&
        !(rc = dyad_copy(&bound, &t)) && !(rc = grid_end(&bound, lib->emin, lib->mantissa, 0)) && !dyad_cmp(&bound, &t)) {
        /* t less half a step of its binade, rounded down: the grid's value below t, a power of two t included */
        if (!(rc = dyad_set_si(&bound, -1, top_bit(&t) - lib->mantissa - 1)) && !(rc = dyad_add_exact(&bound, &t, &bound)))
            rc = grid_end(&bound, lib->emin, lib->mantissa, 0);
    }
    if (!rc && dyad_cmp(&bound, &lib->largest) > 0) rc = dyad_copy(&bound, &lib->largest);
    int below = 0, above = 0;
    if (!rc && !(rc = dyad_set_si(&t, -1, 0))) below = dyad_cmp(&q->lo, &t) <= 0;
    if (!rc && !(rc = dyad_set_si(&t, 1, 0))) above = dyad_cmp(&q->hi, &t) >= 0;
    /* -3/4 for lo, or q.hi where that is lower (3/4 for hi, or q.lo where that is higher), so that lo <= hi */
    if (!rc) rc = below ? dyad_set_si(&lo, -3, -2) : dyad_copy(&lo, &q->lo);
    if (!rc && below && dyad_cmp(&q->hi, &lo) < 0) rc = dyad_copy(&lo, &q->hi);
    if (!rc) rc = above ? dyad_set_si(&hi, 3, -2) : dyad_copy(&hi, &q->hi);
    if (!rc && above && dyad_cmp(&q->lo, &hi) > 0) rc = dyad_copy(&hi, &q->lo);
    if (!rc) rc = below ? dyad_neg(&lower, &bound) : library_end(&lower, &lo, &hi, NULL, lib, w, 0);
    if (!rc) rc = above ? dyad_copy(&upper, &bound) : library_end(&upper, &lo, &hi, NULL, lib, w, 1);
    if (!rc && dyad_cmp(&upper, &bound) > 0) rc = dyad_copy(&upper, &bound);
    if (!rc && !(rc = dyad_neg(&t, &bound)) && dyad_cmp(&lower, &t) < 0) rc = dyad_copy(&lower, &t);
    if (!rc) rc = grid_end(&lower, lib->emin, lib->mantissa, 1);
    if (!rc) rc = grid_end(&upper, lib->emin, lib->mantissa, 0);
    if (!rc && dyad_cmp(&lower, &q->lo) < 0) rc = dyad_copy(&q->lo, &lower);
    if (!rc && dyad_cmp(&upper, &q->hi) > 0) rc = dyad_copy(&q->hi, &upper);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* The interval of the function before its final rounding over the inputs [x - r, x + r]
   (proofs/foundations.md, Elementwise library functions, Uncertain inputs): each function here increases but erfc, which decreases, so the ends map to the
   ends (erfc's to each other's), and the library function's values lie within Lemma 1 of them; the exponentials',
   tanh's, and erf's each end within its own binade's (exponential_values, bounded_values). *reach where a library value of the upper
   end may pass C's largest value (C's +inf, or NaN where C has none), and the exponentials' interval then holds their
   finite values. *none where no finite bound holds, with *may the non-finite values that may occur. */
static int fn_range(ivl *q, int *none, int *may, int *reach, int fn, const dyad *x, const dyad *r, const round_bound *held, const round_bound *lib,
                    int64_t w, consts *k) {
    ivl xi;
    ivl_init(&xi);
    dyad minus;
    dyad_init(&minus);
    int unb = 0, rc = dyad_neg(&minus, r);
    *reach = 0;
    if (!rc) rc = dyad_add_exact(&xi.lo, x, &minus);
    if (!rc) rc = dyad_add_exact(&xi.hi, x, r);
    if (!rc && held) rc = lean_or_left(&xi, held, w, &unb);
    *none = unb;
    if (unb) *may |= FLAG_ANY;
    if (!rc && !*none && (fn == FN_LOG || fn == FN_LOG1P)) {
        /* the domain's edge: 0 for log and -1 for log1p */
        const dyad *edge = fn == FN_LOG ? NULL : &k->minus_one;
        int high = edge ? dyad_cmp(&xi.hi, edge) : dyad_sign(&xi.hi), low = edge ? dyad_cmp(&xi.lo, edge) : dyad_sign(&xi.lo);
        if (high < 0) {
            *none = 1; /* outside the domain throughout: NaN */
            *may |= FLAG_NAN;
        } else if (low <= 0) {
            *none = 1; /* the edge or a value past it is possible: -inf, NaN, and no lower bound */
            *may |= FLAG_ANY;
        }
    }
    int falls = fn == FN_ERFC || fn == FN_ERFCX;
    if (!rc && !*none && !(rc = fn_end(&q->lo, fn, falls ? &xi.hi : &xi.lo, w, 0, k)) && !(rc = fn_end(&q->hi, fn, falls ? &xi.lo : &xi.hi, w, 1, k))) {
        if (fn == FN_EXP || fn == FN_EXPM1) {
            /* exp and expm1 of a finite x are finite and above -1: only the upper end passes the overflow */
            rc = exponential_values(q, reach, fn, lib, w);
        } else if (fn == FN_TANH || fn == FN_ERF) {
            rc = bounded_values(q, lib, w);
        } else {
            /* Lemma 1 at the larger end's binade; a library value of erfcx's upper end may pass C's largest value */
            if (!(rc = overflow_in_reach(reach, &q->hi, lib, w))) rc = lean_or_left(q, lib, w, &unb);
        }
        if (!rc && unb) {
            *none = 1;
            *may |= FLAG_ANY;
        }
        /* a library value below zero is not an exponential's */
        if (!rc && !unb && fn == FN_EXP && dyad_sign(&q->lo) < 0) rc = dyad_set_si(&q->lo, 0, 0);
    }
    ivl_free(&xi);
    dyad_free(&minus);
    return rc;
}

/* log Gamma's and psi_n's interval over the inputs [x - r, x + r] before the final rounding (proofs/log_gamma.md,
   proofs/digamma.md, proofs/polygamma.md, Uncertain inputs): no bound where the box holds a pole. Between poles each
   function either increases (digamma and psi_n of even n: psi_1 and psi_(odd) are positive) or is convex (log Gamma and
   psi_n of odd n: psi_1 and psi_(odd) are their second derivatives), so its derivative f' rises: where f' has one sign
   at both ends the ends map to the ends, and where f'(a) < 0 < f'(b) the box holds the one minimum, bounded below by
   each end's tangent at the other end, f(e) - |f'(e)| (b - a), and above by the larger end. An integer input's box is
   first widened by its conversion (held), and the library's values lie within Lemma 1 of the range. */
static int gamma_range(ivl *q, int *none, int *may, int fn, const dyad *x, const dyad *r, const round_bound *held, const round_bound *lib, int64_t w,
                       int64_t cap) {
    dyad a, b, t, fa[2], fb[2], da[2], db[2], width;
    dyad *ds[] = {&a, &b, &t, &fa[0], &fa[1], &fb[0], &fb[1], &da[0], &da[1], &db[0], &db[1], &width};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    bigint fl;
    big_init(&fl);
    ivl box;
    ivl_init(&box);
    int rc = dyad_neg(&t, r), unb = 0;
    if (!rc) rc = dyad_add_exact(&box.lo, x, &t);
    if (!rc) rc = dyad_add_exact(&box.hi, x, r);
    if (!rc && held) rc = lean_or_left(&box, held, w, &unb);
    if (!rc) rc = dyad_copy(&a, &box.lo);
    if (!rc) rc = dyad_copy(&b, &box.hi);
    ivl_free(&box);
    *none = unb;
    /* a pole inside: the integer ceil(a) <= min(b, 0) */
    if (!rc && !*none && dyad_sign(&a) <= 0 && !(rc = dyad_to_fixed(&fl, &a, 0, 1)) && !(rc = dyad_from_big(&t, &fl, 0)) && dyad_cmp(&t, &b) <= 0)
        *none = 1;
    if (!rc && !*none) {
        int deriv = fn == FN_LGAMMA ? FN_DIGAMMA : fn == FN_DIGAMMA ? FN_PSI_BASE + 1 : fn + 1, na, nb;
        if (!(rc = gamma_sign(&na, deriv, &a, cap)) && !(rc = gamma_sign(&nb, deriv, &b, cap)) && !na && nb) rc = EXACTREF_INTERNAL; /* f' falls */
        if (!rc && na == nb) {
            /* monotone: rising (f' > 0) [f(a), f(b)], falling [f(b), f(a)] */
            const dyad *low = na ? &b : &a, *high = na ? &a : &b;
            if (!(rc = gamma_signed(&q->lo, &t, fn, low, w))) rc = gamma_signed(&t, &q->hi, fn, high, w);
        } else if (!rc) {
            /* the minimum inside: max over the ends e of f(e) - |f'(e)| (b - a), below; the larger end above */
            if (!(rc = gamma_signed(&fa[0], &fa[1], fn, &a, w)) && !(rc = gamma_signed(&fb[0], &fb[1], fn, &b, w)) &&
                !(rc = gamma_signed(&da[0], &da[1], deriv, &a, w)) && !(rc = gamma_signed(&db[0], &db[1], deriv, &b, w)) && !(rc = dyad_neg(&t, &a)) &&
                !(rc = dyad_add_exact(&width, &b, &t)) && !(rc = dyad_mul(&t, &da[0], &width, w, 0)) && !(rc = dyad_add(&q->lo, &fa[0], &t, w, 0)) &&
                !(rc = dyad_mul(&t, &db[1], &width, w, 1)) && !(rc = dyad_neg(&t, &t)) && !(rc = dyad_add(&t, &fb[0], &t, w, 0))) {
                /* f'(a) < 0, so f(a) + f'(a) (b - a) with f'(a) at its low end; f(b) - f'(b) (b - a) with f'(b) at its high end */
                if (dyad_cmp(&t, &q->lo) > 0) rc = dyad_copy(&q->lo, &t);
                if (!rc) rc = dyad_copy(&q->hi, dyad_cmp(&fa[1], &fb[1]) > 0 ? &fa[1] : &fb[1]);
            }
        }
        if (!rc) rc = lean_or_left(q, lib, w, &unb);
        if (!rc && unb) *none = 1;
    }
    if (*none) *may |= FLAG_ANY;
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    big_free(&fl);
    return rc;
}

/* sin's or cos's interval over the inputs [x - r, x + r] before the final rounding (proofs/sin.md, proofs/cos.md,
   Uncertain inputs): Lemma Z over the box (the ends' enclosures, and +-1 where a multiple of pi / 2 inside makes an
   extreme), an integer input's box first widened by its conversion; the library's values lie within Lemma 1 of it. */
static int trig_range(ivl *q, int *none, int *may, int fn, const dyad *x, const dyad *r, const round_bound *held, const round_bound *lib, int64_t w) {
    ivl box;
    ivl_init(&box);
    dyad minus, c[2], s[2];
    dyad_init(&minus);
    for (int k = 0; k < 2; k++) {
        dyad_init(&c[k]);
        dyad_init(&s[k]);
    }
    int unb = 0, rc = dyad_neg(&minus, r);
    if (!rc) rc = dyad_add_exact(&box.lo, x, &minus);
    if (!rc) rc = dyad_add_exact(&box.hi, x, r);
    if (!rc && held) rc = lean_or_left(&box, held, w, &unb);
    *none = unb;
    if (!rc && !unb && !(rc = cos_sin_range(c, s, &box.lo, &box.hi, w))) {
        const dyad *e = fn == FN_COS ? c : s;
        if (!(rc = dyad_copy(&q->lo, &e[0])) && !(rc = dyad_copy(&q->hi, &e[1]))) rc = lean_or_left(q, lib, w, &unb);
        if (!rc && unb) *none = 1;
    }
    if (*none) *may |= FLAG_ANY;
    ivl_free(&box);
    dyad_free(&minus);
    for (int k = 0; k < 2; k++) {
        dyad_free(&c[k]);
        dyad_free(&s[k]);
    }
    return rc;
}

/* sigmoid's model (proofs/sigmoid.md): t = exp(-x) by the library function, s = fl(1 + t) and y = fl(1 / s), each
   in the compute format. */

/* r = -x */
static void negated(value *r, const value *x) {
    *r = *x; /* a view: r is never freed */
    r->neg = !x->neg;
    r->v.m.neg = r->v.m.n ? !x->v.m.neg : 0;
}

/* c gains 1 / s for a dyadic s > 0, as it is and as the compute format rounds it */
static int add_reciprocals(candidates *c, const dyad *s, const floatfmt *compute, int flush, bigint *num, bigint *den) {
    int rc = big_set_word(num, 1, 0);
    if (!rc) rc = big_shl(num, num, s->e < 0 ? -s->e : 0);
    if (!rc) rc = big_shl(den, &s->m, s->e > 0 ? s->e : 0);
    den->neg = 0;
    if (!rc) rc = quotient_add_candidate(c, VALUE_FINITE, 0, num, den);
    return rc ? rc : quotient_add_rounded(c, compute, 0, num, den, flush);
}

/* s = 1 + t for a dyadic t >= 0: the least (!high) or greatest of the sum itself and its rounding to the compute
   format to nearest with either tie rule; *unrounded where it is the sum itself */
static int sum_end(dyad *s, int *unrounded, const dyad *t, const dyad *one, int high, const floatfmt *compute, bigint *bits) {
    value rounded;
    dyad_init(&rounded.v);
    *unrounded = 1;
    int rc = dyad_add_exact(s, t, one);
    if (!rc && !(rc = encode_dyad(bits, compute, s, high ? ROUND_NEAREST_AWAY : ROUND_NEAREST_EVEN, OVERFLOW_NAN)) &&
        !(rc = quotient_decode_value(&rounded, compute, bits)) && rounded.kind == VALUE_FINITE && (high ? dyad_cmp(&rounded.v, s) > 0 : dyad_cmp(&rounded.v, s) < 0)) {
        rc = dyad_copy(s, &rounded.v);
        *unrounded = 0;
    }
    dyad_free(&rounded.v);
    return rc;
}

/* c gains sigmoid(x) itself (the steps after the exponential left out), as it is and as the compute format rounds
   it: from the dyadic that rounds as sigmoid(x) does in both formats, as 1 / (1 + pt) need not */
static int add_sigmoid(candidates *c, const value *x, const fval *v, consts *k, const floatfmt *compute, const floatfmt *out, int flush, int64_t p,
                       bigint *num, bigint *den) {
    value special;
    fval sv;
    dyad q;
    dyad_init(&q);
    special.kind = VALUE_FINITE;
    dyad_init(&special.v);
    int exact, rc = 0, to_enclose = forward_at(&special, &sv, k, x, FN_SIGMOID, &rc);
    sv.cap = v->cap;
    if (!rc && to_enclose && !(rc = fn_point(&q, &exact, &sv, p)) && !(rc = stand_in(&q, compute, out))) {
        q.m.neg = 0;
        if (!(rc = big_shl(num, &q.m, q.e > 0 ? q.e : 0)) && !(rc = big_set_word(den, 1, 0)) && !(rc = big_shl(den, den, q.e < 0 ? -q.e : 0)) &&
            !(rc = quotient_add_candidate(c, VALUE_FINITE, 0, num, den)))
            rc = quotient_add_rounded(c, compute, 0, num, den, flush);
    }
    dyad_free(&q);
    dyad_free(&special.v);
    return rc;
}

/* The values sigmoid's model can give before its final rounding at the reading x, added to c. The output falls as
   t grows and each rounding is monotone, so the greatest comes from the least t and the least sum, and the least
   from the greatest of each. */
static int sigmoid_candidates(candidates *c, const value *x, fval *v, consts *k, const floatfmt *compute, const floatfmt *out, int flush,
                              int64_t ulps_num, int64_t ulps_den, dyad *pt, value *lowest, value *highest, bigint *num, bigint *den) {
    value nx, special;
    dyad s;
    dyad_init(&s);
    int exact, over, rc = 0, inf_kind = compute->special == SPECIAL_IEEE ? VALUE_INFINITE : VALUE_NAN;
    int64_t p = (compute->man_bits > out->man_bits ? compute->man_bits : out->man_bits) + 1;
    negated(&nx, x);
    int to_enclose = forward_at(&special, v, k, &nx, FN_EXP, &rc);
    if (rc) goto done;
    if (!to_enclose) {
        /* exp(-x) is NaN, +inf (the reciprocal is +0) or +0 (it is 1) */
        if (special.kind == VALUE_NAN) rc = quotient_add_special(c, VALUE_NAN, 0, num, den);
        else if (special.kind == VALUE_INFINITE) rc = quotient_add_special(c, VALUE_FINITE, 0, num, den);
        else rc = add_reciprocals(c, &k->one, compute, flush, num, den);
        goto done;
    }
    if ((rc = fn_point(pt, &exact, v, p)) || (rc = stand_in(pt, compute, out)) ||
        (rc = library_values(lowest, highest, &over, fn_cmp, v, pt, exact, compute, ulps_num, ulps_den)))
        goto done;
    /* the least t: the value itself or the library's lowest, never below zero; with flush a zero where either is subnormal */
    const dyad *least = pt, *greatest = pt;
    int zero = lowest->kind == VALUE_FINITE && dyad_sign(&lowest->v) <= 0;
    if (flush && (top_bit(pt) < compute->emin || (lowest->kind == VALUE_FINITE && lowest->v.m.n && top_bit(&lowest->v) < compute->emin))) zero = 1;
    if (lowest->kind == VALUE_FINITE && dyad_sign(&lowest->v) > 0 && dyad_cmp(&lowest->v, pt) < 0) least = &lowest->v;
    int unrounded;
    if (zero) {
        rc = add_reciprocals(c, &k->one, compute, flush, num, den);
    } else if (!(rc = sum_end(&s, &unrounded, least, &k->one, 0, compute, num))) {
        /* with exp(-x) itself and its sum unrounded, the reciprocal is sigmoid(x) */
        rc = unrounded && least == pt ? add_sigmoid(c, x, v, k, compute, out, flush, p, num, den) : add_reciprocals(c, &s, compute, flush, num, den);
    }
    /* the greatest t: past the largest value it is an infinity (NaN in a format without one), whose reciprocal is +0 */
    if (!rc && (over || highest->kind != VALUE_FINITE || lowest->kind != VALUE_FINITE)) rc = quotient_add_special(c, inf_kind == VALUE_NAN ? VALUE_NAN : VALUE_FINITE, 0, num, den);
    if (!rc && highest->kind == VALUE_FINITE && dyad_cmp(&highest->v, pt) > 0) greatest = &highest->v;
    if (!rc && top_bit(greatest) <= compute->emax && !(rc = sum_end(&s, &unrounded, greatest, &k->one, 1, compute, num)))
        rc = unrounded && greatest == pt ? add_sigmoid(c, x, v, k, compute, out, flush, p, num, den) : add_reciprocals(c, &s, compute, flush, num, den);
done:
    dyad_free(&s);
    return rc;
}

/* The interval of sigmoid's model before its final rounding over the inputs [x - r, x + r] (proofs/sigmoid.md,
   Uncertain inputs): exp(-x) over the interval, each end within c ulps of the library function at its own binade
   (exponential_values), the sum and the reciprocal each end within Lemma 1 of a correct rounding at its own binade
   (lean_or_left_each). Where the exponential may pass the compute format's largest value the lower end is 0, and its
   finite values end at the largest. Every value of the model lies in [0, 1] (t >= 0, so s >= 1 and y <= 1), so the
   ends are held there. */
static int sigmoid_range(ivl *q, int *none, int *may, const dyad *x, const dyad *r, const round_bound *held, const round_bound *lib,
                         const round_bound *half, int64_t w, consts *k) {
    ivl xi, t, one;
    ivl_init(&xi);
    ivl_init(&t);
    ivl_init(&one);
    dyad minus, a;
    dyad_init(&minus);
    dyad_init(&a);
    int unb = 0, low_zero = 0, reach = 0, rc = dyad_neg(&minus, r);
    if (!rc) rc = dyad_add_exact(&xi.lo, x, &minus);
    if (!rc) rc = dyad_add_exact(&xi.hi, x, r);
    if (!rc && held) rc = lean_or_left(&xi, held, w, &unb);
    *none = unb;
    if (unb) *may |= FLAG_ANY;
    if (rc || *none) goto done;
    /* t = exp(-x): from exp(-x_hi) to exp(-x_lo) */
    if ((rc = dyad_neg(&a, &xi.hi)) || (rc = fn_end(&t.lo, FN_EXP, &a, w, 0, k)) || (rc = dyad_neg(&a, &xi.lo)) || (rc = fn_end(&t.hi, FN_EXP, &a, w, 1, k))) goto done;
    if ((rc = exponential_values(&t, &reach, FN_EXP, lib, w))) goto done;
    if (reach) {
        /* past the largest value: an infinity, whose reciprocal is +0; the finite values end at the largest */
        low_zero = 1;
        if (dyad_cmp(&t.hi, &lib->largest) > 0 && (rc = dyad_copy(&t.hi, &lib->largest))) goto done;
        if (dyad_cmp(&t.lo, &t.hi) > 0 && (rc = dyad_copy(&t.lo, &t.hi))) goto done;
    }
    if (dyad_sign(&t.lo) < 0 && (rc = dyad_set_si(&t.lo, 0, 0))) goto done; /* an exponential is not below zero */
    if ((rc = ivl_point(&one, &k->one)) || (rc = ivl_add(&t, &t, &one, w)) || (rc = lean_or_left_each(&t, half, w, &unb))) goto done;
    if (unb) low_zero = 1;
    unb = 0;
    if ((rc = ivl_div(q, &one, &t, w)) || (rc = lean_or_left_each(q, half, w, &unb))) goto done;
    if ((low_zero || dyad_sign(&q->lo) < 0) && !rc) rc = dyad_set_si(&q->lo, 0, 0);
    if (!rc && dyad_cmp(&q->hi, &k->one) > 0) rc = dyad_copy(&q->hi, &k->one);
done:
    ivl_free(&xi);
    ivl_free(&t);
    ivl_free(&one);
    dyad_free(&minus);
    dyad_free(&a);
    return rc;
}

/* sigmoid's normal answer in the compute format at the reading x: every step rounded to nearest even. */
static int sigmoid_normal(value *r, const value *x, fval *v, consts *k, const floatfmt *compute, const floatfmt *out, int flush, dyad *pt,
                          bigint *bits) {
    value nx, t;
    dyad s;
    bigint num, den;
    dyad_init(&t.v);
    dyad_init(&s);
    big_init(&num);
    big_init(&den);
    int exact, rc = 0;
    negated(&nx, x);
    int to_enclose = forward_at(&t, v, k, &nx, FN_EXP, &rc);
    if (rc) goto done;
    if (to_enclose) {
        if ((rc = fn_point(pt, &exact, v, compute->man_bits + 1)) || (rc = stand_in(pt, compute, out)) || (rc = normal_round(&t, pt, compute, flush, bits))) goto done;
    } else if (t.kind == VALUE_FINITE && (rc = dyad_set_si(&t.v, 0, 0))) {
        goto done;
    }
    if (t.kind == VALUE_NAN) {
        rc = normal_special(r, VALUE_NAN, 0, compute, bits);
    } else if (t.kind == VALUE_INFINITE) {
        rc = normal_special(r, VALUE_FINITE, 0, compute, bits); /* 1 / inf = +0 */
    } else if (!(rc = dyad_add_exact(&s, &t.v, &k->one)) && !(rc = normal_round(&t, &s, compute, flush, bits))) {
        /* fl(1 / s) for the rounded sum s >= 1 */
        int below = 0;
        if (!(rc = big_set_word(&num, 1, 0)) && !(rc = big_shl(&num, &num, t.v.e < 0 ? -t.v.e : 0)) && !(rc = big_shl(&den, &t.v.m, t.v.e > 0 ? t.v.e : 0)) &&
            !(rc = floatfmt_encode_ratio(bits, compute, 0, &num, &den, ROUND_NEAREST_EVEN, OVERFLOW_NAN)) && !(rc = quotient_decode_value(r, compute, bits)) &&
            flush && !(rc = ratio_flush_below(&below, &num, &den, compute->emin)) && below)
            rc = dyad_set_si(&r->v, 0, 0);
    }
done:
    dyad_free(&t.v);
    dyad_free(&s);
    big_free(&num);
    big_free(&den);
    return rc;
}

/* The forward's bounds of elements i0 .. i1 - 1 (proofs/foundations.md, Elementwise library functions): per element the
   tolerance (f64's encoding), the lowest and highest finite output and the flags. rx holds the
   input's radii (f64) or is NULL, mx its marks or NULL; held is the format an integer input is
   converted to first, or NULL; refs holds the reference's encodings. */
int function_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const partfmt *px,
                    const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                    const floatfmt *compute, const floatfmt *held, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out,
                    const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at) {
    candidates *c = malloc(sizeof *c);
    if (!c) return EXACTREF_NOMEM;
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_init(&c->nums[i]);
        big_init(&c->dens[i]);
    }
    value vx, rad, ref_value, special, lowest, highest, reads[3];
    value *vals[] = {&vx, &rad, &ref_value, &special, &lowest, &highest, &reads[0], &reads[1], &reads[2]};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    bigint ref, tol, low, high, zero_ref, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &zero_ref, &num, &den};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    dyad pt, beyond;
    dyad_init(&pt);
    dyad_init(&beyond);
    consts k;
    ivl q;
    ivl_init(&q);
    round_bound lib, half, hb;
    lean_init(&lib);
    lean_init(&half);
    lean_init(&hb);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    fval v;
    v.cap = cap;
    int64_t p = (compute->man_bits > out->man_bits ? compute->man_bits : out->man_bits) + 1;
    int rc = held ? library_boundaries(&hb, &half, held, 0, 1, 2) : 0;
    if (!rc) rc = library_boundaries(&lib, &half, compute, flush, ulps_num, ulps_den);
    if (!rc) rc = floatfmt_special(&zero_ref, out, ENCODING_ZERO, 0);
    if (!rc) rc = consts_init(&k);
    /* 2**(e + 1) for O's largest value in [2**e, 2**(e + 1)): every value from there up rounds to O alike */
    if (!rc && !(rc = floatfmt_threshold(&pt, &beyond, out))) rc = dyad_set_si(&beyond, 1, top_bit(&beyond) + 1);
    const floatfmt *held_x = px->is_int ? held : NULL;
    int inf_kind = compute->special == SPECIAL_IEEE ? VALUE_INFINITE : VALUE_NAN;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t el = i - i0;
        int found = 0, unbounded, possible;
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = quotient_decode_value(&ref_value, out, &ref)) ||
            (rc = stored_radius(&rad, &unbounded, &possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, compute->emin), flush)))
            break;
        int uncertain = !unbounded && (rad.v.m.n || possible);
        if (unbounded || (uncertain && vx.kind != VALUE_FINITE)) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (uncertain) {
            /* a stored +inf gives +inf and a stored NaN gives NaN; a stored -inf gives exp's +0, expm1's -1, and the logarithms' NaN */
            int exponential = fn == FN_EXP || fn == FN_EXPM1;
            int none, reach = 0, may = (possible & FLAG_PLUS_INF) | (possible & FLAG_NAN) | (!exponential && (possible & FLAG_MINUS_INF) ? FLAG_NAN : 0);
            if (fn == FN_SIGMOID) {
                /* a stored -inf gives +0 and a stored +inf gives 1 */
                may = possible & FLAG_NAN;
                if ((rc = sigmoid_range(&q, &none, &may, &vx.v, &rad.v, held_x ? &hb : NULL, &lib, &half, w, &k))) break;
                if (!none && (possible & FLAG_MINUS_INF) && (rc = dyad_set_si(&q.lo, 0, 0))) break;
                if (!none && (possible & FLAG_PLUS_INF) && dyad_cmp(&q.hi, &k.one) < 0 && (rc = dyad_copy(&q.hi, &k.one))) break;
            } else if (fn == FN_SIN || fn == FN_COS) {
                /* a stored infinity gives NaN, a stored NaN NaN; the finite values the box's range */
                may = (possible & FLAG_NAN) | (possible & (FLAG_PLUS_INF | FLAG_MINUS_INF) ? FLAG_NAN : 0);
                if ((rc = trig_range(&q, &none, &may, fn, &vx.v, &rad.v, held_x ? &hb : NULL, &lib, w))) break;
            } else if (is_gamma_fn(fn)) {
                /* a stored infinity: no bound (log Gamma gives +inf at either one, psi_n NaN at -inf) */
                if (possible & (FLAG_PLUS_INF | FLAG_MINUS_INF)) {
                    none = 1;
                    may |= FLAG_ANY;
                } else if ((rc = gamma_range(&q, &none, &may, fn, &vx.v, &rad.v, held_x ? &hb : NULL, &lib, w, cap))) {
                    break;
                }
            } else if ((rc = fn_range(&q, &none, &may, &reach, fn, &vx.v, &rad.v, held_x ? &hb : NULL, &lib, w, &k))) {
                break;
            }
            if (!none && exponential && (possible & FLAG_MINUS_INF) && (rc = dyad_set_si(&q.lo, fn == FN_EXP ? 0 : -1, 0))) break;
            /* an upper end held at O's 2**(e + 1) keeps every output, and Lemma 3's error within O's range */
            if (!none && exponential && dyad_cmp(&q.hi, &beyond) > 0 && (rc = dyad_copy(&q.hi, &beyond))) break;
            if (!none && fn == FN_ERFCX) {
                /* a stored -inf gives +inf, a stored +inf gives +0 */
                may = (possible & FLAG_NAN) | (possible & FLAG_MINUS_INF ? FLAG_PLUS_INF : 0);
                if ((possible & FLAG_PLUS_INF) && dyad_sign(&q.lo) > 0 && (rc = dyad_set_si(&q.lo, 0, 0))) break;
            }
            if (!none && (fn == FN_ERF || fn == FN_ERFC)) {
                /* a stored infinity gives erf's +-1, erfc's 2 (-inf) or +0 (+inf) */
                const dyad *at_minus = fn == FN_ERF ? &k.minus_one : &k.two;
                may = possible & FLAG_NAN;
                if ((possible & FLAG_MINUS_INF) && fn == FN_ERF && dyad_cmp(&q.lo, at_minus) > 0 && (rc = dyad_copy(&q.lo, at_minus))) break;
                if ((possible & FLAG_MINUS_INF) && fn == FN_ERFC && dyad_cmp(&q.hi, at_minus) < 0 && (rc = dyad_copy(&q.hi, at_minus))) break;
                if ((possible & FLAG_PLUS_INF) && fn == FN_ERF && dyad_cmp(&q.hi, &k.one) < 0 && (rc = dyad_copy(&q.hi, &k.one))) break;
                if ((possible & FLAG_PLUS_INF) && fn == FN_ERFC && dyad_sign(&q.lo) > 0 && (rc = dyad_set_si(&q.lo, 0, 0))) break;
            }
            if (!none && fn == FN_TANH) {
                /* a stored infinity gives +-1 */
                may = possible & FLAG_NAN;
                if ((possible & FLAG_MINUS_INF) && dyad_cmp(&q.lo, &k.minus_one) > 0 && (rc = dyad_copy(&q.lo, &k.minus_one))) break;
                if ((possible & FLAG_PLUS_INF) && dyad_cmp(&q.hi, &k.one) < 0 && (rc = dyad_copy(&q.hi, &k.one))) break;
            }
            /* a library value of the upper end past C's largest value: C's +inf (NaN where C has none) */
            if (reach) may |= inf_kind == VALUE_INFINITE ? FLAG_PLUS_INF : FLAG_NAN;
            /* the exponentials', tanh's, and erf's range may span many binades: each end rounds to O at its own */
            if (none) rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, may);
            else if (exponential || fn == FN_TANH || fn == FN_ERF) rc = final_bounds_each(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, may);
            else rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, may);
            if (!rc && !none && (fn == FN_EXP || fn == FN_SIGMOID)) rc = clip_at_zero(&tol, &low, &high, &ref, out, f64);
        } else {
            int count;
            c->n = 0;
            if ((rc = quotient_operand_readings(reads, &count, &vx, held_x, part_flush_emin(px, compute->emin), flush))) break;
            for (int s = 0; !rc && s < count; s++) {
                int exact, over;
                if (fn == FN_SIGMOID) {
                    rc = sigmoid_candidates(c, &reads[s], &v, &k, compute, out, flush, ulps_num, ulps_den, &pt, &lowest, &highest, &num, &den);
                    continue;
                }
                int to_enclose = forward_at(&special, &v, &k, &reads[s], fn, &rc);
                if (rc) break;
                if (!to_enclose) {
                    rc = quotient_add_special(c, special.kind, special.neg, &num, &den);
                    continue;
                }
                if ((rc = fn_point(&pt, &exact, &v, p)) || (rc = stand_in(&pt, compute, out)) ||
                    (rc = library_values(&lowest, &highest, &over, fn_cmp, &v, &pt, exact, compute, ulps_num, ulps_den)))
                    break;
                /* the value itself (the rounding left out), and the library's lowest and highest values */
                if ((rc = quotient_add_dyad(c, &pt, 0, &num, &den))) break;
                for (int e = 0; !rc && e < 2; e++) {
                    const value *end = e ? &highest : &lowest;
                    if (end->kind != VALUE_FINITE) {
                        over = 1;
                    } else if (fn == FN_EXP && dyad_sign(&end->v) < 0) {
                        rc = quotient_add_special(c, VALUE_FINITE, 0, &num, &den); /* an exponential is not below zero */
                    } else {
                        rc = quotient_add_dyad(c, &end->v, v.neg, &num, &den);
                    }
                }
                /* with flush, a value below the smallest normal number, or a library value that is, may be a zero */
                if (!rc && flush && (top_bit(&pt) < compute->emin || (lowest.kind == VALUE_FINITE && lowest.v.m.n && top_bit(&lowest.v) < compute->emin)))
                    rc = quotient_add_special(c, VALUE_FINITE, v.neg, &num, &den);
                if (!rc && over) rc = quotient_add_special(c, inf_kind, v.neg, &num, &den);
            }
            if (rc) break;
            rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, c->n, c->kinds, c->negs, c->nums, c->dens,
                                  ref_value.kind == VALUE_FINITE ? &ref : &zero_ref);
            if (!rc) rc = nonfinite_reference(&tol, &found, &ref_value, f64);
        }
        if (rc) break;
        bytes_store(tols + el * 8, 8, &tol);
        bytes_store(lows + el * size, size, &low);
        bytes_store(highs + el * size, size, &high);
        flags[el] = (unsigned char)found;
    }
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_free(&c->nums[i]);
        big_free(&c->dens[i]);
    }
    free(c);
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    dyad_free(&pt);
    dyad_free(&beyond);
    consts_free(&k);
    ivl_free(&q);
    lean_free(&lib);
    lean_free(&half);
    lean_free(&hb);
    return rc;
}

/* The forward's normal answer of elements i0 .. i1 - 1 (proofs/foundations.md, Elementwise library functions, The normal answer): the
   function correctly rounded to the compute format, to nearest even, then rounded to out. */
int function_normal(unsigned char *enc, int fn, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute,
                    const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    value vx, r;
    dyad pt;
    bigint bits;
    consts k;
    dyad_init(&vx.v);
    dyad_init(&r.v);
    dyad_init(&pt);
    big_init(&bits);
    fval v;
    v.cap = cap;
    int exact, rc = consts_init(&k);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = normal_reading(&vx, px, held, compute, flush, &bits))) break;
        int to_enclose = fn == FN_SIGMOID ? 0 : forward_at(&r, &v, &k, &vx, fn, &rc);
        if (rc) break;
        if (fn == FN_SIGMOID) {
            rc = sigmoid_normal(&r, &vx, &v, &k, compute, out, flush, &pt, &bits);
        } else if (!to_enclose) {
            rc = normal_special(&r, r.kind, r.neg, compute, &bits);
        } else if (!(rc = fn_point(&pt, &exact, &v, compute->man_bits + 1)) && !(rc = stand_in(&pt, compute, out))) {
            rc = normal_round(&r, &pt, compute, flush, &bits);
        }
        if (rc || (rc = value_flush(&r, flush, flush_emin(out, compute->emin)))) break; /* R3: the last rounding's flush */
        bigint mag = big_magnitude(&r.v.m);
        if ((rc = floatfmt_encode(&bits, out, r.kind, r.neg, &mag, r.v.e, rnd, ovf))) break;
        bytes_store(enc + (i - i0) * size, size, &bits);
    }
    dyad_free(&vx.v);
    dyad_free(&r.v);
    dyad_free(&pt);
    big_free(&bits);
    consts_free(&k);
    return rc;
}

/* r = f(x) correctly rounded to the compute format, to nearest even, for a value x of it: one step of a normal
   answer (softmax.c). out is the format the answer is rounded to last. */
int function_correct(value *r, int fn, const value *x, const floatfmt *compute, const floatfmt *out, int flush, int64_t cap) {
    dyad pt;
    bigint bits;
    consts k;
    dyad_init(&pt);
    big_init(&bits);
    fval v;
    v.cap = cap;
    int exact, rc = consts_init(&k);
    if (!rc) {
        int to_enclose = forward_at(r, &v, &k, x, fn, &rc);
        if (rc) {
        } else if (!to_enclose) {
            rc = normal_special(r, r->kind, r->neg, compute, &bits);
        } else if (!(rc = fn_point(&pt, &exact, &v, compute->man_bits + 1)) && !(rc = stand_in(&pt, compute, out))) {
            rc = normal_round(r, &pt, compute, flush, &bits);
        }
    }
    dyad_free(&pt);
    big_free(&bits);
    consts_free(&k);
    return rc;
}

/* The ends of erf's derivative factor 2 / sqrt(pi) e**(-x x) over [a, b], at w bits: the factor rises to x = 0 and
   falls from it, so its least value is at the end farther from 0 and its greatest at 0 when 0 is inside. */
static int factor_range(dyad *lo, dyad *hi, const dyad *a, const dyad *b, int64_t w) {
    dyad l2, h2, zero;
    dyad_init(&l2);
    dyad_init(&h2);
    dyad_init(&zero);
    int rc = special_ends(lo, hi, SP_DERF, a, w);
    if (!rc) rc = special_ends(&l2, &h2, SP_DERF, b, w);
    if (!rc) {
        if (dyad_cmp(&l2, lo) < 0) rc = dyad_copy(lo, &l2);
        if (!rc && dyad_sign(a) <= 0 && dyad_sign(b) >= 0) {
            dyad z_lo;
            dyad_init(&z_lo);
            if (!(rc = dyad_set_si(&zero, 0, 0))) rc = special_ends(&z_lo, hi, SP_DERF, &zero, w);
            dyad_free(&z_lo);
        } else if (!rc && dyad_cmp(&h2, hi) > 0) {
            rc = dyad_copy(hi, &h2);
        }
    }
    dyad_free(&l2);
    dyad_free(&h2);
    dyad_free(&zero);
    return rc;
}

/* The bounds of erf's and erfc's default gradient, fl(g D) (proofs/erf.md, The default model), for elements i0 .. i1 - 1:
   D the derivative (+-2 / sqrt(pi) e**(-x x)) as one library function within ulps of its exact value in the compute
   format with no exponent limit, over the boxes of x and g (rx, rg their radii, mx, mg their marks, or NULL), then the
   product rounded to the compute format and the final rounding to out. Where x and g are values the special values
   are the reference's (IEEE's rules on exact values); an input whose box may hold a non-finite value has no bound.
   refs holds the reference's encodings. */
int function_gradient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const partfmt *pg,
                             const unsigned char *g, int g_big, const unsigned char *rg, int rg_big, const unsigned char *mg, const partfmt *px,
                             const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                             const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64,
                             size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at) {
    if (fn != FN_ERF && fn != FN_ERFC && fn != FN_ERFCX) return EXACTREF_INTERNAL;
    candidates *c = malloc(sizeof *c);
    if (!c) return EXACTREF_NOMEM;
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_init(&c->nums[i]);
        big_init(&c->dens[i]);
    }
    value vx, vg, radx, radg, special;
    value *vals[] = {&vx, &vg, &radx, &radg, &special};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    bigint ref, tol, low, high, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &num, &den};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    dyad xl, xh, gl, gh, dl, dh, widen, t, prods[4], minus;
    dyad *dyads[] = {&xl, &xh, &gl, &gh, &dl, &dh, &widen, &t, &prods[0], &prods[1], &prods[2], &prods[3], &minus};
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_init(dyads[s]);
    consts k;
    ivl q;
    ivl_init(&q);
    round_bound lib, half;
    lean_init(&lib);
    lean_init(&half);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    fval v;
    v.cap = cap;
    int64_t pc = compute->man_bits + 1;
    int rc = library_boundaries(&lib, &half, compute, flush, ulps_num, ulps_den);
    if (!rc) rc = consts_init(&k);
    /* c ulps of a value of C at most c 2**(1 - p) of it, whatever its exponent: no exponent limit */
    if (!rc && !(rc = dyad_ratio(&widen, ulps_num, ulps_den, w, 1))) rc = dyad_shift(&widen, 1 - pc);
    int factor = fn == FN_ERF ? FN_DERF : fn == FN_ERFC ? FN_DERFC : FN_DERFCX;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t el = i - i0;
        int found = 0, ux, ug, px_possible, pg_possible;
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = part_read(&vg, pg, g, i, g_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = stored_radius(&radx, &ux, &px_possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, compute->emin), flush)) ||
            (rc = stored_radius(&radg, &ug, &pg_possible, &vg, rg, rg_big, mg, i, &f64p, part_flush_emin(pg, compute->emin), flush)))
            break;
        int uncertain = radx.v.m.n || radg.v.m.n || px_possible || pg_possible;
        int finite = vx.kind == VALUE_FINITE && vg.kind == VALUE_FINITE;
        if (ux || ug || (uncertain && (!finite || px_possible || pg_possible))) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (!uncertain && (!finite || !vg.v.m.n)) {
            /* the reference's special value or zero, by IEEE's rules on exact values */
            int to_enclose = forward_at(&special, &v, &k, &vx, factor, &rc);
            if (rc) break;
            to_enclose = gradient_at(&special, &v, &t, to_enclose, &vg);
            if (to_enclose < 0) {
                rc = EXACTREF_NOMEM;
                break;
            }
            c->n = 0;
            if ((rc = quotient_add_special(c, special.kind, special.neg, &num, &den))) break;
            rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, c->n, c->kinds, c->negs, c->nums, c->dens, &ref);
        } else {
            /* the boxes [x - rx, x + rx] and [g - rg, g + rg] */
            if ((rc = dyad_neg(&minus, &radx.v)) || (rc = dyad_add_exact(&xl, &vx.v, &minus)) || (rc = dyad_add_exact(&xh, &vx.v, &radx.v)) ||
                (rc = dyad_neg(&minus, &radg.v)) || (rc = dyad_add_exact(&gl, &vg.v, &minus)) || (rc = dyad_add_exact(&gh, &vg.v, &radg.v)))
                break;
            /* D's range (erfcx's |D| falls as x grows), widened by c ulps with no exponent limit */
            if (fn == FN_ERFCX) {
                if ((rc = special_ends(&dl, &t, SP_DERFCX, &xh, w)) || (rc = special_ends(&minus, &dh, SP_DERFCX, &xl, w))) break;
            } else if ((rc = factor_range(&dl, &dh, &xl, &xh, w))) {
                break;
            }
            if ((rc = dyad_mul(&t, &dl, &widen, w, 1)) || (rc = dyad_neg(&t, &t)) || (rc = dyad_add(&dl, &dl, &t, w, 0)) ||
                (rc = dyad_mul(&t, &dh, &widen, w, 1)) || (rc = dyad_add(&dh, &dh, &t, w, 1)))
                break;
            if (dyad_sign(&dl) < 0 && (rc = dyad_set_si(&dl, 0, 0))) break;
            if (fn == FN_ERFC || fn == FN_ERFCX) {
                /* erfc's factor is -D, and erfcx's derivative is negative */
                if ((rc = dyad_neg(&t, &dl)) || (rc = dyad_neg(&dl, &dh)) || (rc = dyad_copy(&dh, &t))) break;
            }
            /* the product's ends, each rounded outward, and their hull */
            const dyad *ga[2] = {&gl, &gh}, *da[2] = {&dl, &dh};
            for (int s = 0; !rc && s < 4; s++) rc = dyad_mul(&prods[s], ga[s >> 1], da[s & 1], w, 0);
            if (rc || (rc = dyad_copy(&q.lo, &prods[0]))) break;
            for (int s = 1; s < 4; s++)
                if (dyad_cmp(&prods[s], &q.lo) < 0 && (rc = dyad_copy(&q.lo, &prods[s]))) break;
            for (int s = 0; !rc && s < 4; s++) rc = dyad_mul(&prods[s], ga[s >> 1], da[s & 1], w, 1);
            if (rc || (rc = dyad_copy(&q.hi, &prods[0]))) break;
            for (int s = 1; s < 4; s++)
                if (dyad_cmp(&prods[s], &q.hi) > 0 && (rc = dyad_copy(&q.hi, &prods[s]))) break;
            if (rc) break;
            /* the product rounded to the compute format (Lemma 1), then the final rounding: each monotone, so each end at
               its own binade */
            int unb = 0;
            if ((rc = lean_or_left_each(&q, &half, w, &unb))) break;
            rc = unb ? final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY)
                     : final_bounds_each(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, 0);
        }
        if (rc) break;
        bytes_store(tols + el * 8, 8, &tol);
        bytes_store(lows + el * size, size, &low);
        bytes_store(highs + el * size, size, &high);
        flags[el] = (unsigned char)found;
    }
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_free(&c->nums[i]);
        big_free(&c->dens[i]);
    }
    free(c);
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_free(dyads[s]);
    consts_free(&k);
    ivl_free(&q);
    lean_free(&lib);
    lean_free(&half);
    return rc;
}

/* erf's `polynomial` method (proofs/erf.md): Abramowitz and Stegun's 7.1.26 in float32, as PyTorch's CPU computes it:
   t = 1 / fma(p, |x|, 1), r = fma(fma(fma(fma(a5, t, a4), t, a3), t, a2), t, a1), E = exp(-fl(x x)) within the method's
   exp ulps, y = sign(x) fma(fl(t (-E)), r, 1), each step rounded to nearest even in the compute format (float32). */
static const int64_t POLY_M[6] = {10992133, 4275331, -4773063, 11923683, -12189923, 4451857};
static const int64_t POLY_E[6] = {-25, -24, -24, -23, -23, -22};

/* r = round(a b + c) to the compute format, a b + c exact (an fma; c may be NULL for a plain product) */
static int poly_fma(value *r, const dyad *a, const dyad *b, const dyad *c, const floatfmt *f, int flush, dyad *t, bigint *bits) {
    int rc = dyad_mul_exact(t, a, b);
    if (!rc && c) rc = dyad_add_exact(t, t, c);
    return rc ? rc : normal_round(r, t, f, flush, bits);
}

/* The sequence's value before the final rounding at a magnitude m >= 0 of the compute format, for E at the lowest
   (hi) or highest (lo) value the library may return: [y_lo, y_hi] for the magnitude, y not rising as E grows.
   *nonfinite set where a step overflows. */
static int poly_range(dyad *y_lo, dyad *y_hi, int *nonfinite, const dyad *m, const floatfmt *f, int flush, const round_bound *libexp, int64_t w) {
    dyad k[6], one, t, s, tt, rr, x2;
    dyad *all[] = {&k[0], &k[1], &k[2], &k[3], &k[4], &k[5], &one, &t, &s, &tt, &rr, &x2};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    value v;
    dyad_init(&v.v);
    bigint bits, num, den;
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    ivl e;
    ivl_init(&e);
    *nonfinite = 0;
    int rc = dyad_set_si(&one, 1, 0);
    for (int i = 0; !rc && i < 6; i++) rc = dyad_set_si(&k[i], POLY_M[i], POLY_E[i]);
    /* s = fl(p m + 1), t = fl(1 / s) */
    if (!rc) rc = poly_fma(&v, &k[0], m, &one, f, flush, &t, &bits);
    if (!rc && v.kind != VALUE_FINITE) *nonfinite = 1;
    if (!rc && !*nonfinite) {
        bigint mag = big_magnitude(&v.v.m);
        if (!(rc = big_set_word(&num, 1, 0)) && !(rc = big_shl(&num, &num, v.v.e < 0 ? -v.v.e : 0)) && !(rc = big_shl(&den, &mag, v.v.e > 0 ? v.v.e : 0)) &&
            !(rc = floatfmt_encode_ratio(&bits, f, 0, &num, &den, ROUND_NEAREST_EVEN, OVERFLOW_NAN)))
            rc = quotient_decode_value(&v, f, &bits);
        if (!rc) rc = dyad_copy(&tt, &v.v);
    }
    /* r by Horner's rule, each step an fma */
    if (!rc && !*nonfinite) rc = poly_fma(&v, &k[5], &tt, &k[4], f, flush, &t, &bits);
    for (int i = 3; !rc && !*nonfinite && i >= 1; i--) {
        if (!(rc = dyad_copy(&rr, &v.v))) rc = poly_fma(&v, &rr, &tt, &k[i], f, flush, &t, &bits);
    }
    if (!rc && !*nonfinite) rc = dyad_copy(&rr, &v.v);
    /* x2 = fl(m m); E's library values: exp(-x2) within the method's ulps (an overflowing x2 gives E = 0) */
    if (!rc && !*nonfinite) rc = poly_fma(&v, m, m, NULL, f, flush, &t, &bits);
    if (!rc && !*nonfinite) {
        int unb = 0;
        if (v.kind != VALUE_FINITE) {
            rc = dyad_set_si(&e.lo, 0, 0);
            if (!rc) rc = dyad_set_si(&e.hi, 0, 0);
        } else if (!(rc = dyad_neg(&x2, &v.v)) && !(rc = exp_clamped(&e.lo, &x2, w, 0)) && !(rc = exp_clamped(&e.hi, &x2, w, 1))) {
            rc = lean_ivl(&e, libexp, w, &unb);
            if (!rc && dyad_sign(&e.lo) < 0) rc = dyad_set_si(&e.lo, 0, 0); /* an exponential is not below zero */
        }
        if (!rc && unb) *nonfinite = 1;
    }
    /* y = fma(fl(t (-E)), r, 1) at E's two ends: the highest E gives the lowest y */
    for (int end = 0; !rc && !*nonfinite && end < 2; end++) {
        dyad *out = end ? y_hi : y_lo;
        if ((rc = dyad_neg(&s, end ? &e.lo : &e.hi)) || (rc = poly_fma(&v, &tt, &s, NULL, f, flush, &t, &bits))) break;
        if ((rc = dyad_copy(&s, &v.v)) || (rc = poly_fma(&v, &s, &rr, &one, f, flush, &t, &bits))) break;
        rc = dyad_copy(out, &v.v);
    }
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    dyad_free(&v.v);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    ivl_free(&e);
    return rc;
}


/* erfcx's `squared` method (proofs/erfcx.md) at one value v of the compute format: for v >= 0, erfcx within fit
   ulps; for v < 0, fl(fl(2 E) - y) (or fl(2 E) below -6.1, and +inf below -26.7), E = exp(fl(v v)) within the
   library's ulps, y = erfcx(-v) within fit ulps. The thresholds are PyTorch's double literals. *inf set where the
   sequence's value may be +inf (an exponential or a doubling past the format), and *finite where it may be finite,
   [y_lo, y_hi] then holding its finite values (an end past the format taken as the largest finite value). */
static int squared_range(dyad *y_lo, dyad *y_hi, int *inf, int *finite, const dyad *v, const floatfmt *f, int flush, const round_bound *lib,
                         const round_bound *libfit, int64_t w) {
    ivl e, y;
    ivl_init(&e);
    ivl_init(&y);
    dyad t, edge, a;
    dyad_init(&t);
    dyad_init(&edge);
    dyad_init(&a);
    value r;
    dyad_init(&r.v);
    bigint bits;
    big_init(&bits);
    dyad largest;
    dyad_init(&largest);
    int rc = 0, unb = 0, top_over = 0;
    *inf = 0;
    *finite = 1;
    /* the compute format's largest finite value: (2 - 2**-man) 2**emax */
    if (!(rc = dyad_set_si(&largest, ((int64_t)1 << (f->man_bits + 1)) - 1, f->emax - f->man_bits)) && dyad_sign(v) >= 0) {
        /* erfcx(v) within fit ulps; erfcx(0) = 1 */
        if (!v->m.n) {
            if (!(rc = dyad_set_si(&y.lo, 1, 0))) rc = dyad_set_si(&y.hi, 1, 0);
        } else {
            rc = special_ends(&y.lo, &y.hi, SP_ERFCX, v, w);
        }
        if (!rc) rc = lean_ivl(&y, libfit, w, &unb);
        if (!rc && dyad_sign(&y.lo) < 0) rc = dyad_set_si(&y.lo, 0, 0);
        if (!rc && !(rc = dyad_copy(y_lo, &y.lo))) rc = dyad_copy(y_hi, &y.hi);
        goto done;
    }
    if (rc) goto done;
    if ((rc = dyad_set_si(&edge, -7515381878174515, -48))) goto done; /* -26.7 */
    if (dyad_cmp(v, &edge) < 0) {
        *inf = 1;
        *finite = 0;
        goto done;
    }
    /* x2 = fl(v v), E's library values: an end past the format may be inf, and then the largest finite value bounds
       the finite ones */
    if ((rc = dyad_mul_exact(&t, v, v)) || (rc = normal_round(&r, &t, f, flush, &bits))) goto done;
    if (r.kind != VALUE_FINITE) {
        *inf = 1;
        *finite = 0;
        goto done;
    }
    if ((rc = exp_end(&e.lo, &r.v, w, 0)) || (rc = exp_end(&e.hi, &r.v, w, 1)) || (rc = lean_ivl(&e, lib, w, &unb))) goto done;
    if (unb || dyad_cmp(&e.hi, &largest) > 0) {
        top_over = 1;
        if ((rc = dyad_copy(&e.hi, &largest))) goto done;
    }
    if (dyad_cmp(&e.lo, &largest) > 0) {
        *inf = 1;
        *finite = 0;
        goto done;
    }
    /* fl(2 E): exact unless it passes the format; past it, inf and the largest finite value */
    if ((rc = dyad_shift(&e.lo, 1)) || (rc = dyad_shift(&e.hi, 1))) goto done;
    if (dyad_cmp(&e.hi, &largest) > 0) {
        top_over = 1;
        if ((rc = dyad_copy(&e.hi, &largest))) goto done;
    }
    if (dyad_cmp(&e.lo, &largest) > 0) {
        *inf = 1;
        *finite = 0;
        goto done;
    }
    if (top_over) *inf = 1;
    if ((rc = dyad_set_si(&edge, -3433994715870003, -49))) goto done; /* -6.1 */
    if (dyad_cmp(v, &edge) < 0) {
        if (!(rc = dyad_copy(y_lo, &e.lo))) rc = dyad_copy(y_hi, &e.hi);
        goto done;
    }
    /* y = erfcx(-v) within fit ulps, and fl(fl(2 E) - y) at the ends: rising in E, falling in y */
    if ((rc = dyad_neg(&a, v)) || (rc = special_ends(&y.lo, &y.hi, SP_ERFCX, &a, w)) || (rc = lean_ivl(&y, libfit, w, &unb))) goto done;
    if (unb) {
        rc = EXACTREF_INTERNAL; /* erfcx(-v) <= 1 for v < 0: its library values never pass a format */
        goto done;
    }
    if ((rc = dyad_neg(&t, &y.hi)) || (rc = dyad_add_exact(&t, &e.lo, &t)) || (rc = normal_round(&r, &t, f, flush, &bits)) || (rc = dyad_copy(y_lo, &r.v))) goto done;
    if ((rc = dyad_neg(&t, &y.lo)) || (rc = dyad_add_exact(&t, &e.hi, &t)) || (rc = normal_round(&r, &t, f, flush, &bits))) goto done;
    rc = dyad_copy(y_hi, &r.v);
done:
    ivl_free(&e);
    ivl_free(&y);
    dyad_free(&t);
    dyad_free(&edge);
    dyad_free(&a);
    dyad_free(&largest);
    dyad_free(&r.v);
    big_free(&bits);
    return rc;
}

/* A sequence method's bounds of elements i0 .. i1 - 1 (kind 0: erf's polynomial, with its exponential within eu ulps;
   kind 1: erfcx's squared, with its fits within fu ulps and its exponential within eu ulps): per element the sequence
   at each value of the compute format in x's box (at most 2**16 of them; past that no bound), each at its library
   values' ends, then the final rounding. */
static int sequence_bounds(int kind, unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px,
                           const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                           const floatfmt *compute, int flush, int64_t eu_num, int64_t eu_den, int64_t fu_num, int64_t fu_den, const floatfmt *out,
                           const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, size_t *at) {
    value vx, rad;
    dyad_init(&vx.v);
    dyad_init(&rad.v);
    bigint ref, tol, low, high;
    big_init(&ref);
    big_init(&tol);
    big_init(&low);
    big_init(&high);
    dyad lo, hi, m, a, b, ylo, yhi, mlo, mhi, t, unit;
    dyad *all[] = {&lo, &hi, &m, &a, &b, &ylo, &yhi, &mlo, &mhi, &t, &unit};
    for (size_t s = 0; s < sizeof all / sizeof *all; s++) dyad_init(all[s]);
    round_bound libexp, half, libfit, half2;
    lean_init(&libexp);
    lean_init(&half);
    lean_init(&libfit);
    lean_init(&half2);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    int64_t mant = compute->man_bits, emin = compute->emin;
    int rc = library_boundaries(&libexp, &half, compute, flush, eu_num, eu_den);
    if (!rc && kind == 1) rc = library_boundaries(&libfit, &half2, compute, flush, fu_num, fu_den);
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t el = i - i0;
        int found = 0, unbounded, possible, none = 0, any = 0, may_inf = 0;
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = stored_radius(&rad, &unbounded, &possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, emin), flush)))
            break;
        if (unbounded || possible) {
            none = 1;
        } else if (vx.kind == VALUE_NAN) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, emin, NULL, NULL, &ref, w, FLAG_NAN);
            goto store;
        } else if (vx.kind == VALUE_INFINITE) {
            /* polynomial: t = 1 / inf = 0, E = 0, y = +-1; squared: erfcx(inf) is 0 by its fit and erfcx(-inf) inf */
            if (kind == 1 && vx.neg) {
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, emin, NULL, NULL, &ref, w, FLAG_PLUS_INF);
            } else if (!(rc = dyad_set_si(&lo, kind == 1 ? 0 : vx.neg ? -1 : 1, 0)) && !(rc = dyad_copy(&hi, &lo))) {
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, emin, &lo, &hi, &ref, w, 0);
            }
            goto store;
        } else {
            /* the box [a, b] = [x - r, x + r] */
            if (!(rc = dyad_neg(&t, &rad.v)) && !(rc = dyad_add_exact(&a, &vx.v, &t))) rc = dyad_add_exact(&b, &vx.v, &rad.v);
            if (rc) break;
            /* the magnitudes on each side of zero, [max(a, 0), b] above (side 0) and [max(-b, 0), -a] below (side 1),
               snapped inward to the compute format's grid; lo and hi gather the hull of the sequence's ranges */
            uint64_t count = 0;
            for (int side = 0; !rc && !none && side < 2; side++) {
                if (side == 0 ? dyad_sign(&b) < 0 : dyad_sign(&a) >= 0) continue;
                if (side == 0) {
                    rc = dyad_sign(&a) > 0 ? dyad_copy(&mlo, &a) : dyad_set_si(&mlo, 0, 0);
                    if (!rc) rc = dyad_copy(&mhi, &b);
                } else {
                    rc = dyad_sign(&b) < 0 ? dyad_neg(&mlo, &b) : dyad_set_si(&mlo, 0, 0);
                    if (!rc) rc = dyad_neg(&mhi, &a);
                }
                if (rc || (rc = grid_end(&mlo, emin, mant, 1)) || (rc = grid_end(&mhi, emin, mant, 0)) || (rc = dyad_copy(&m, &mlo))) break;
                while (!rc && dyad_cmp(&m, &mhi) <= 0) {
                    if (++count > ((uint64_t)1 << 16)) {
                        none = 1;
                        break;
                    }
                    int nonfinite;
                    if (kind == 0) {
                        if ((rc = poly_range(&ylo, &yhi, &nonfinite, &m, compute, flush, &libexp, w))) break;
                        if (nonfinite) {
                            none = 1;
                            break;
                        }
                        if (side == 1 && ((rc = dyad_neg(&t, &ylo)) || (rc = dyad_neg(&ylo, &yhi)) || (rc = dyad_copy(&yhi, &t)))) break;
                    } else {
                        /* the signed value, then its range */
                        int finite;
                        if ((rc = side == 1 ? dyad_neg(&t, &m) : dyad_copy(&t, &m)) ||
                            (rc = squared_range(&ylo, &yhi, &nonfinite, &finite, &t, compute, flush, &libexp, &libfit, w)))
                            break;
                        if (nonfinite) may_inf = 1;
                        if (!finite) goto next;
                    }
                    if (!any || dyad_cmp(&ylo, &lo) < 0) rc = dyad_copy(&lo, &ylo);
                    if (!rc && (!any || dyad_cmp(&yhi, &hi) > 0)) rc = dyad_copy(&hi, &yhi);
                    any = 1;
                next:;
                    /* the next value of the format: m + 2**(max(top(m), emin) - mant) */
                    int64_t top = m.m.n ? top_bit(&m) : emin;
                    if (!rc && !(rc = dyad_set_si(&unit, 1, (top > emin ? top : emin) - mant))) rc = dyad_add_exact(&m, &m, &unit);
                }
            }
            if (!any && !may_inf) none = 1;
        }
        if (rc) break;
        if (none)
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, emin, NULL, NULL, &ref, w, FLAG_ANY);
        else if (!any)
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, emin, NULL, NULL, &ref, w, FLAG_PLUS_INF);
        else
            rc = final_bounds_each(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, emin, &lo, &hi, &ref, w, may_inf ? FLAG_PLUS_INF : 0);
    store:
        if (rc) break;
        bytes_store(tols + el * 8, 8, &tol);
        bytes_store(lows + el * size, size, &low);
        bytes_store(highs + el * size, size, &high);
        flags[el] = (unsigned char)found;
    }
    dyad_free(&vx.v);
    dyad_free(&rad.v);
    big_free(&ref);
    big_free(&tol);
    big_free(&low);
    big_free(&high);
    for (size_t s = 0; s < sizeof all / sizeof *all; s++) dyad_free(all[s]);
    lean_free(&libexp);
    lean_free(&half);
    lean_free(&libfit);
    lean_free(&half2);
    return rc;
}

int erf_polynomial_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px, const unsigned char *x,
                          int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1, const floatfmt *compute,
                          int flush, int64_t eu_num, int64_t eu_den, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                          const unsigned char *refs, int64_t w, size_t *at) {
    return sequence_bounds(0, tols, lows, highs, flags, px, x, x_big, rx, rx_big, mx, i0, i1, compute, flush, eu_num, eu_den, 1, 1, out, f64, size, rnd, ovf,
                           refs, w, at);
}

int erfcx_squared_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px, const unsigned char *x,
                         int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1, const floatfmt *compute,
                         int flush, int64_t eu_num, int64_t eu_den, int64_t fu_num, int64_t fu_den, const floatfmt *out, const floatfmt *f64, size_t size,
                         int rnd, int ovf, const unsigned char *refs, int64_t w, size_t *at) {
    return sequence_bounds(1, tols, lows, highs, flags, px, x, x_big, rx, rx_big, mx, i0, i1, compute, flush, eu_num, eu_den, fu_num, fu_den, out, f64, size,
                           rnd, ovf, refs, w, at);
}

/* The normal answer of erf's and erfc's default gradient (proofs/erf.md, The default model) for elements i0 .. i1 - 1:
   D correctly rounded to the compute format's precision with no exponent limit (in a format of that precision with a
   20-bit exponent field), the product g D rounded to nearest even in the compute format, then rounded to out. */
/* r = g D rounded in the compute format, for D rounded once in a format of 20 exponent bits (d: an infinity or a zero
   there takes g's sign as IEEE's product does) and a finite nonzero g */
static int normal_times(value *r, const value *d, const value *g, const floatfmt *compute, int flush, dyad *prod, bigint *bits) {
    if (d->kind == VALUE_INFINITE || !d->v.m.n) {
        r->kind = d->kind;
        r->neg = d->neg != g->neg;
        return dyad_set_si(&r->v, 0, 0);
    }
    int rc = dyad_mul_exact(prod, &d->v, &g->v);
    return rc ? rc : normal_round(r, prod, compute, flush, bits);
}

int function_gradient_normal(unsigned char *enc, int fn, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *px, const unsigned char *x,
                             int x_big, size_t i0, size_t i1, const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf,
                             int64_t cap, size_t *at) {
    if (fn != FN_ERF && fn != FN_ERFC && fn != FN_ERFCX) return EXACTREF_INTERNAL;
    value vx, vg, r, d;
    dyad_init(&vx.v);
    dyad_init(&vg.v);
    dyad_init(&r.v);
    dyad_init(&d.v);
    dyad pt, scale, prod;
    dyad_init(&pt);
    dyad_init(&scale);
    dyad_init(&prod);
    bigint bits;
    big_init(&bits);
    consts k;
    floatfmt wide;
    fval v;
    v.cap = cap;
    int factor = fn == FN_ERF ? FN_DERF : fn == FN_ERFC ? FN_DERFC : FN_DERFCX, exact;
    int rc = floatfmt_set(&wide, 20, compute->man_bits, SPECIAL_IEEE, NULL, 0);
    if (!rc) rc = consts_init(&k);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = normal_reading(&vx, px, NULL, compute, flush, &bits)) || (rc = part_read(&vg, pg, g, i, g_big)) ||
            (rc = normal_reading(&vg, pg, NULL, compute, flush, &bits)))
            break;
        int to_enclose = forward_at(&r, &v, &k, &vx, factor, &rc);
        if (rc) break;
        int neg = v.neg;
        int special = gradient_at(&r, &v, &scale, to_enclose, &vg);
        if (special < 0) {
            rc = EXACTREF_NOMEM;
            break;
        }
        if (!special) {
            rc = normal_special(&r, r.kind, r.neg, compute, &bits);
        } else {
            /* D alone: its value rounded once at the compute format's precision, then g D rounded in the compute format */
            v.scale = NULL;
            v.neg = neg;
            if ((rc = fn_point(&pt, &exact, &v, compute->man_bits + 1)) || (rc = normal_round(&d, &pt, &wide, 0, &bits))) break;
            rc = normal_times(&r, &d, &vg, compute, flush, &prod, &bits);
        }
        if (rc || (rc = value_flush(&r, flush, flush_emin(out, compute->emin)))) break;
        bigint mag = big_magnitude(&r.v.m);
        if ((rc = floatfmt_encode(&bits, out, r.kind, r.neg, &mag, r.v.e, rnd, ovf))) break;
        bytes_store(enc + (i - i0) * size, size, &bits);
    }
    dyad_free(&vx.v);
    dyad_free(&vg.v);
    dyad_free(&r.v);
    dyad_free(&d.v);
    dyad_free(&pt);
    dyad_free(&scale);
    dyad_free(&prod);
    big_free(&bits);
    consts_free(&k);
    return rc;
}

/* ---- The compositions' default models (proofs/gelu.md, proofs/silu.md, proofs/softplus.md) ---- */

/* x [lo, hi] relative: [lo - |lo| f, hi + |hi| f], each end rounded outward at w bits (a value within f of its own
   magnitude, at any exponent: no exponent limit) */
static int widen_relative(dyad *lo, dyad *hi, const dyad *f, int64_t w) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_abs(&t, lo);
    if (!rc) rc = dyad_mul(&t, &t, f, w, 1);
    if (!rc) rc = dyad_neg(&t, &t);
    if (!rc) rc = dyad_add(lo, lo, &t, w, 0);
    if (!rc) rc = dyad_abs(&t, hi);
    if (!rc) rc = dyad_mul(&t, &t, f, w, 1);
    if (!rc) rc = dyad_add(hi, hi, &t, w, 1);
    dyad_free(&t);
    return rc;
}

/* [lo - s, hi + s] with s = cu units in the last place at the precision pc of the binade of the larger end's
   magnitude, at any exponent: a library value within cu ulps of an exact value in [lo, hi], no exponent limit */
static int widen_ulps(dyad *lo, dyad *hi, const dyad *cu, int64_t pc, int64_t w) {
    if (!lo->m.n && !hi->m.n) return 0;
    dyad s, t;
    dyad_init(&s);
    dyad_init(&t);
    int64_t top = !lo->m.n ? top_bit(hi) : !hi->m.n ? top_bit(lo) : top_bit(lo) > top_bit(hi) ? top_bit(lo) : top_bit(hi);
    int rc = dyad_copy(&s, cu);
    if (!rc) rc = dyad_shift(&s, top + 1 - pc);
    if (!rc) rc = dyad_neg(&t, &s);
    if (!rc) rc = dyad_add(lo, lo, &t, w, 0);
    if (!rc) rc = dyad_add(hi, hi, &s, w, 1);
    dyad_free(&s);
    dyad_free(&t);
    return rc;
}

/* [lo, hi] widened, 0 <= lo, for a library value within cu units in the last place at precision pc (no exponent limit)
   of an exact value v in [lo, hi], each end by its own binade: v + cu ulp(v) rises with v, so hi + cu ulp(hi) is the
   highest; v - cu ulp(v) rises within a binade and drops at each power of two P to P (1 - cu 2**(1 - pc)), so the lowest
   is lo - cu ulp(lo) or, where hi reaches the power of two above lo, that at it if lower. Where cu exceeds 2**(pc - 1)
   that drop goes below 0, and the larger end's binade (widen_ulps) bounds it instead. */
static int widen_positive_ulps(dyad *lo, dyad *hi, const dyad *cu, int64_t pc, int64_t w) {
    dyad s, t;
    dyad_init(&s);
    dyad_init(&t);
    int rc = dyad_set_si(&s, 1, pc - 1);
    if (!rc && dyad_cmp(cu, &s) > 0) {
        rc = widen_ulps(lo, hi, cu, pc, w);
        goto done;
    }
    /* whether the range reaches the power of two above lo */
    int crosses = lo->m.n && top_bit(hi) > top_bit(lo);
    if (!rc && hi->m.n && !(rc = dyad_copy(&s, cu)) && !(rc = dyad_shift(&s, top_bit(hi) + 1 - pc))) rc = dyad_add(hi, hi, &s, w, 1);
    if (!rc && lo->m.n) {
        int64_t k = top_bit(lo);
        /* s = lo - cu ulp(lo), rounded down */
        if ((rc = dyad_copy(&s, cu)) || (rc = dyad_shift(&s, k + 1 - pc)) || (rc = dyad_neg(&s, &s)) || (rc = dyad_add(&s, lo, &s, w, 0))) goto done;
        if (crosses) {
            /* t = 2**(k + 1) - cu 2**(k + 2 - pc), rounded down */
            if ((rc = dyad_copy(&t, cu)) || (rc = dyad_shift(&t, k + 2 - pc)) || (rc = dyad_neg(&t, &t)) || (rc = dyad_set_si(lo, 1, k + 1)) ||
                (rc = dyad_add(&t, lo, &t, w, 0)))
                goto done;
            if (dyad_cmp(&t, &s) < 0) rc = dyad_copy(&s, &t);
        }
        if (!rc) rc = dyad_copy(lo, &s);
    }
done:
    dyad_free(&s);
    dyad_free(&t);
    return rc;
}

/* [lo, hi] widened, 0 < lo, for a value rounded to nearest at precision pc (no exponent limit) from one in [lo, hi]:
   the rounding is monotone and moves a value by at most half a unit of its own binade, so lo less half a unit of lo's
   binade and hi plus half a unit of hi's */
static int widen_rounded(dyad *lo, dyad *hi, int64_t pc, int64_t w) {
    dyad s;
    dyad_init(&s);
    int rc = dyad_set_si(&s, -1, top_bit(lo) - pc);
    if (!rc) rc = dyad_add(lo, lo, &s, w, 0);
    if (!rc) rc = dyad_set_si(&s, 1, top_bit(hi) - pc);
    if (!rc) rc = dyad_add(hi, hi, &s, w, 1);
    dyad_free(&s);
    return rc;
}

/* [lo, hi] narrowed to the values of precision pc in it (at any exponent): a library value, or a value rounded there with
   no exponent limit, is such a value */
static int snap_inward(dyad *lo, dyad *hi, int64_t pc) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_rnd(&t, lo, pc, 1);
    if (!rc) rc = dyad_copy(lo, &t);
    if (!rc) rc = dyad_rnd(&t, hi, pc, 0);
    if (!rc) rc = dyad_copy(hi, &t);
    dyad_free(&t);
    return rc;
}

/* [lo, hi] = [al, ah] / [bl, bh] for 0 < bl <= bh, bh_inf where bh is infinite (a quotient of 0 there) */
static int ivl_quotient(dyad *lo, dyad *hi, const dyad *al, const dyad *ah, const dyad *bl, const dyad *bh, int bh_inf, int64_t w) {
    dyad t;
    dyad_init(&t);
    const dyad *a[2] = {al, ah}, *b[2] = {bl, bh};
    int rc = 0;
    for (int up = 0; !rc && up < 2; up++) {
        dyad *r = up ? hi : lo;
        for (int s = 0; !rc && s < 4; s++) {
            if ((s & 1) && bh_inf) rc = dyad_set_si(&t, 0, 0);
            else rc = dyad_div(&t, a[s >> 1], b[s & 1], w, up);
            if (!rc && (!s || (up ? dyad_cmp(&t, r) > 0 : dyad_cmp(&t, r) < 0))) rc = dyad_copy(r, &t);
        }
    }
    dyad_free(&t);
    return rc;
}

/* The reference's special value or zero at a value x (and g, for a gradient) as the only candidate */
static int activation_special(bigint *tol, bigint *low, bigint *high, int *found, candidates *c, int fn, const dyad *beta, const value *x,
                              const value *g, consts *k, const floatfmt *out, const floatfmt *f64, int rnd, int ovf, int flush, int64_t emin,
                              const bigint *ref, bigint *num, bigint *den, int64_t cap) {
    value special;
    dyad scale;
    dyad_init(&special.v);
    dyad_init(&scale);
    fval v;
    v.cap = cap;
    v.a = beta;
    int rc = 0, to_enclose = forward_at(&special, &v, k, x, g ? fn + (FN_DGELU - FN_GELU) : fn, &rc);
    if (!rc && g) {
        to_enclose = gradient_at(&special, &v, &scale, to_enclose, g);
        if (to_enclose < 0) rc = EXACTREF_NOMEM;
    }
    c->n = 0;
    if (!rc && to_enclose) rc = EXACTREF_INTERNAL; /* only special values and zeros come here */
    if (!rc) rc = quotient_add_special(c, special.kind, special.neg, num, den);
    if (!rc) rc = candidate_bounds(tol, low, high, found, out, f64, rnd, ovf, flush, emin, c->n, c->kinds, c->negs, c->nums, c->dens, ref);
    dyad_free(&special.v);
    dyad_free(&scale);
    return rc;
}

/* The forward bounds of the compositions' default models for elements i0 .. i1 - 1, over the box of x (rx its radii,
   mx its marks, or NULL): gelu and its tanh form fl(h C), h = x / 2 rounded to the compute format and C within ulps of
   its exact value with no exponent limit; silu fl(x / D), D = 1 + E rounded with no exponent limit, E = e**-x within ulps
   with none; softplus fl(L / beta), E = e**(beta x) and L = log1p(E) each within ulps with no exponent limit. Then the
   final rounding to out. Where x is a value the special values are the reference's; an input whose box may hold a
   non-finite value has no bound. refs holds the reference's encodings. */
int activation_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const dyad *beta, const partfmt *px,
                      const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                      const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64, size_t size,
                      int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at) {
    if (fn < FN_GELU || fn > FN_SOFTPLUS || (fn == FN_SOFTPLUS) != (beta != NULL)) return EXACTREF_INTERNAL;
    candidates *c = malloc(sizeof *c);
    if (!c) return EXACTREF_NOMEM;
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_init(&c->nums[i]);
        big_init(&c->dens[i]);
    }
    value vx, radx;
    dyad_init(&vx.v);
    dyad_init(&radx.v);
    bigint ref, tol, low, high, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &num, &den};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    dyad xl, xh, al, ah, bl, bh, t, minus, one, cu;
    dyad *dyads[] = {&xl, &xh, &al, &ah, &bl, &bh, &t, &minus, &one, &cu};
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_init(dyads[s]);
    consts k;
    ivl q;
    ivl_init(&q);
    round_bound libb, half;
    lean_init(&libb);
    lean_init(&half);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    int64_t pc = compute->man_bits + 1;
    int rc = library_boundaries(&libb, &half, compute, flush, ulps_num, ulps_den);
    if (!rc) rc = consts_init(&k);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_ratio(&cu, ulps_num, ulps_den, w, 1);
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t el = i - i0;
        int found = 0, ux, px_possible, unb = 0;
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = stored_radius(&radx, &ux, &px_possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, compute->emin), flush)))
            break;
        int uncertain = radx.v.m.n || px_possible;
        int zero = vx.kind == VALUE_FINITE && !vx.v.m.n;
        if (ux || (uncertain && (vx.kind != VALUE_FINITE || px_possible))) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (!uncertain && (vx.kind != VALUE_FINITE || (zero && fn != FN_SOFTPLUS))) {
            rc = activation_special(&tol, &low, &high, &found, c, fn, beta, &vx, NULL, &k, out, f64, rnd, ovf, flush, compute->emin, &ref, &num, &den, cap);
        } else {
            if ((rc = dyad_neg(&minus, &radx.v)) || (rc = dyad_add_exact(&xl, &vx.v, &minus)) || (rc = dyad_add_exact(&xh, &vx.v, &radx.v))) break;
            if (fn == FN_GELU || fn == FN_GELUT) {
                /* h's box, rounded to the compute format; C rises with x (one enclosure at a value x) */
                int which = fn == FN_GELU ? ACT_GELU_C : ACT_GELUT_C;
                ivl h;
                ivl_init(&h);
                if (!(rc = dyad_copy(&h.lo, &xl)) && !(rc = dyad_copy(&h.hi, &xh)) && !(rc = dyad_shift(&h.lo, -1)) && !(rc = dyad_shift(&h.hi, -1)) &&
                    !(rc = lean_or_left(&h, &half, w, &unb))) {
                    if (!dyad_cmp(&xl, &xh)) rc = activation_point(&al, &ah, which, &xl, NULL, w);
                    else if (!(rc = activation_point(&al, &t, which, &xl, NULL, w))) rc = activation_point(&t, &ah, which, &xh, NULL, w);
                    if (!rc && !(rc = widen_positive_ulps(&al, &ah, &cu, pc, w)) && !(rc = snap_inward(&al, &ah, pc)))
                        rc = box_product(&q.lo, &q.hi, &h.lo, &h.hi, &al, &ah, w);
                }
                ivl_free(&h);
            } else if (fn == FN_SILU) {
                /* E = e**-x falls as x rises, within c ulps (no upper end where E has none: al stands in for ah there) */
                int inf_lo, inf_hi;
                if ((rc = dyad_neg(&t, &xh)) || (rc = exp_side(&al, &inf_lo, &t, w, 0)) || (rc = dyad_neg(&t, &xl)) ||
                    (rc = exp_side(&ah, &inf_hi, &t, w, 1)) || (inf_hi && (rc = dyad_copy(&ah, &al))) || (rc = widen_positive_ulps(&al, &ah, &cu, pc, w)) ||
                    (rc = snap_inward(&al, &ah, pc)))
                    break;
                if (dyad_sign(&al) < 0 && (rc = dyad_set_si(&al, 0, 0))) break;
                /* D = 1 + E rounded (bh stands in for bl where E has no upper end); D >= 1, as E >= 0 and 1 is a value */
                if ((rc = dyad_add(&bl, &al, &one, w, 0)) || (rc = inf_hi ? dyad_copy(&bh, &bl) : dyad_add(&bh, &ah, &one, w, 1)) ||
                    (rc = widen_rounded(&bl, &bh, pc, w)) || (rc = snap_inward(&bl, &bh, pc)))
                    break;
                if (dyad_cmp(&bl, &one) < 0 && (rc = dyad_copy(&bl, &one))) break;
                rc = ivl_quotient(&q.lo, &q.hi, &xl, &xh, &bl, &bh, inf_hi, w);
            } else {
                /* t = beta x over the box, L rising in t, then L / beta */
                const dyad *ends[2] = {&xl, &xh};
                int flip = dyad_sign(beta) < 0;
                /* t's box [bl, bh]; the lower end takes the ulp of E's upper end */
                if ((rc = dyad_mul_exact(&bl, beta, ends[flip])) || (rc = dyad_mul_exact(&bh, beta, ends[!flip])) ||
                    (rc = softplus_model_end(&al, &bl, &bh, &cu, pc, w, 0)) || (rc = softplus_model_end(&ah, &bh, &bh, &cu, pc, w, 1)) ||
                    (rc = widen_positive_ulps(&al, &ah, &cu, pc, w)) || (rc = snap_inward(&al, &ah, pc)))
                    break;
                if (dyad_sign(&al) < 0 && (rc = dyad_set_si(&al, 0, 0))) break;
                if (!flip) {
                    if (!(rc = dyad_div(&q.lo, &al, beta, w, 0))) rc = dyad_div(&q.hi, &ah, beta, w, 1);
                } else if (!(rc = dyad_div(&q.lo, &ah, beta, w, 0))) {
                    rc = dyad_div(&q.hi, &al, beta, w, 1);
                }
            }
            if (rc) break;
            /* the last step rounded to the compute format (Lemma 1), then the final rounding */
            if (!unb && (rc = lean_or_left(&q, &half, w, &unb))) break;
            rc = unb ? final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY)
                     : final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, 0);
        }
        if (rc) break;
        bytes_store(tols + el * 8, 8, &tol);
        bytes_store(lows + el * size, size, &low);
        bytes_store(highs + el * size, size, &high);
        flags[el] = (unsigned char)found;
    }
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_free(&c->nums[i]);
        big_free(&c->dens[i]);
    }
    free(c);
    dyad_free(&vx.v);
    dyad_free(&radx.v);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_free(dyads[s]);
    consts_free(&k);
    ivl_free(&q);
    lean_free(&libb);
    lean_free(&half);
    return rc;
}

/* d = the value of v (fn, x, its sign set) rounded to nearest even at the compute format's precision with no exponent
   limit (a format of that precision with a 20-bit exponent field) */
static int wide_round(value *d, const fval *v, const floatfmt *wide, dyad *pt, bigint *bits) {
    int exact, rc = fn_point(pt, &exact, v, wide->man_bits + 1);
    return rc ? rc : normal_round(d, pt, wide, 0, bits);
}

/* The normal answer of the compositions' default models (and, with g, of their gradients) for elements i0 .. i1 - 1:
   each step rounded to nearest even, a library value correctly rounded, at the compute format's precision with no
   exponent limit, and the step that the model rounds to the compute format rounded there; then rounded to out.
   Forward: gelu and its tanh form fl(fl(x / 2) C); silu fl(x / D(1 + E)); softplus fl(L(log1p(E)) / beta) with E =
   e**(beta x). Gradient: fl(g D) with D the derivative (gelu, the tanh form, silu); softplus fl(G(g E) / S(E + 1)). */
int activation_normal(unsigned char *enc, int fn, const dyad *beta, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *px,
                      const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute, int flush, const floatfmt *out, size_t size,
                      int rnd, int ovf, int64_t cap, size_t *at) {
    if (fn < FN_GELU || fn > FN_SOFTPLUS || (fn == FN_SOFTPLUS) != (beta != NULL)) return EXACTREF_INTERNAL;
    value vx, vg, r, d, e, s;
    value *vals[] = {&vx, &vg, &r, &d, &e, &s};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    dyad pt, scale, prod, t;
    dyad *dyads[] = {&pt, &scale, &prod, &t};
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_init(dyads[i]);
    bigint bits, num, den;
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    value vbeta;
    vbeta.kind = VALUE_FINITE;
    vbeta.neg = beta && dyad_sign(beta) < 0;
    dyad_init(&vbeta.v);
    consts k;
    floatfmt wide;
    fval v;
    v.cap = cap;
    v.a = beta;
    int rc = floatfmt_set(&wide, 20, compute->man_bits, SPECIAL_IEEE, NULL, 0);
    if (!rc) rc = consts_init(&k);
    if (!rc && beta) rc = dyad_copy(&vbeta.v, beta);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = normal_reading(&vx, px, NULL, compute, flush, &bits))) break;
        if (g && ((rc = part_read(&vg, pg, g, i, g_big)) || (rc = normal_reading(&vg, pg, NULL, compute, flush, &bits)))) break;
        int to_enclose = forward_at(&r, &v, &k, &vx, g ? fn + (FN_DGELU - FN_GELU) : fn, &rc);
        if (rc) break;
        int neg = v.neg, special = to_enclose;
        if (g) {
            special = gradient_at(&r, &v, &scale, to_enclose, &vg);
            if (special < 0) {
                rc = EXACTREF_NOMEM;
                break;
            }
        }
        if (!special) {
            rc = normal_special(&r, r.kind, r.neg, compute, &bits);
        } else if (g && fn != FN_SOFTPLUS) {
            /* D alone, rounded with no exponent limit, then g D rounded in the compute format */
            v.scale = NULL;
            v.neg = neg;
            if ((rc = wide_round(&d, &v, &wide, &pt, &bits))) break;
            rc = normal_times(&r, &d, &vg, compute, flush, &prod, &bits);
        } else if (fn == FN_GELU || fn == FN_GELUT) {
            /* h = fl(x / 2) in the compute format, C rounded with no exponent limit, then h C */
            fval cv = v;
            cv.fn = fn == FN_GELU ? FN_GELUC : FN_GELUTC;
            cv.neg = 0;
            cv.scale = NULL;
            if ((rc = dyad_copy(&t, &vx.v)) || (rc = dyad_shift(&t, -1)) || (rc = normal_round(&s, &t, compute, flush, &bits)) ||
                (rc = wide_round(&d, &cv, &wide, &pt, &bits)))
                break;
            if (!s.v.m.n) rc = normal_special(&r, VALUE_FINITE, vx.neg, compute, &bits); /* h flushed or underflowed to a zero */
            else rc = normal_times(&r, &d, &s, compute, flush, &prod, &bits);
        } else if (fn == FN_SILU) {
            /* E = e**-x, D = 1 + E, each rounded with no exponent limit, then x / D in the compute format */
            value nx;
            negated(&nx, &vx);
            fval ev;
            ev.cap = cap;
            int e_enclose = forward_at(&e, &ev, &k, &nx, FN_EXP, &rc);
            if (rc || (e_enclose && (rc = wide_round(&e, &ev, &wide, &pt, &bits)))) break;
            if (e.kind == VALUE_INFINITE) {
                rc = normal_special(&r, VALUE_FINITE, vx.neg, compute, &bits); /* x / inf */
            } else if (!(rc = dyad_add_exact(&t, &e.v, &k.one)) && !(rc = normal_round(&d, &t, &wide, 0, &bits))) {
                rc = d.kind == VALUE_INFINITE ? normal_special(&r, VALUE_FINITE, vx.neg, compute, &bits) : normal_quotient(&r, &vx, &d, compute, flush, &num, &den, &bits);
            }
        } else {
            /* softplus: E = e**t with t = beta x exact; forward L = log1p(E) then L / beta; gradient fl(g E) / fl(E + 1) */
            value tv;
            dyad_init(&tv.v);
            tv.kind = VALUE_FINITE;
            fval ev;
            ev.cap = cap;
            int e_enclose = 0;
            if (!(rc = dyad_mul_exact(&tv.v, beta, &vx.v))) {
                tv.neg = tv.v.m.neg;
                e_enclose = forward_at(&e, &ev, &k, &tv, FN_EXP, &rc);
            }
            if (!rc && e_enclose) rc = wide_round(&e, &ev, &wide, &pt, &bits);
            dyad_free(&tv.v);
            if (rc) break;
            if (!g) {
                if (e.kind == VALUE_INFINITE) {
                    /* e**t past even this exponent field: L = log1p(e**t) itself rounded (E's rounding moves it by less than
                       2**-pc, below a unit of t there), then L / beta */
                    fval lv;
                    lv.cap = cap;
                    lv.fn = FN_SOFTPLUS;
                    lv.a = &k.one;
                    lv.neg = 0;
                    lv.scale = NULL;
                    if (!(rc = dyad_mul_exact(&t, beta, &vx.v))) {
                        lv.x = t;
                        if (!(rc = wide_round(&d, &lv, &wide, &pt, &bits)))
                            rc = d.kind == VALUE_INFINITE ? normal_special(&r, VALUE_INFINITE, vbeta.neg, compute, &bits)
                                                          : normal_quotient(&r, &d, &vbeta, compute, flush, &num, &den, &bits);
                    }
                } else {
                    fval lv;
                    lv.cap = cap;
                    lv.fn = FN_LOG1PE;
                    lv.x = e.v;
                    lv.neg = 0;
                    lv.scale = NULL;
                    if (!e.v.m.n) {
                        rc = normal_special(&r, VALUE_FINITE, vbeta.neg, compute, &bits); /* log1p(0) / beta */
                    } else if (!(rc = wide_round(&d, &lv, &wide, &pt, &bits))) {
                        rc = d.kind == VALUE_INFINITE ? normal_special(&r, VALUE_INFINITE, vbeta.neg, compute, &bits)
                                                      : normal_quotient(&r, &d, &vbeta, compute, flush, &num, &den, &bits);
                    }
                }
            } else if (e.kind == VALUE_INFINITE) {
                rc = normal_round(&r, &vg.v, compute, flush, &bits); /* e**t past even this exponent field: g E / (E + 1) rounds to g */
            } else if (!(rc = dyad_mul_exact(&t, &vg.v, &e.v)) && !(rc = normal_round(&s, &t, &wide, 0, &bits)) && !(rc = dyad_add_exact(&t, &e.v, &k.one)) &&
                       !(rc = normal_round(&d, &t, &wide, 0, &bits))) {
                if (s.kind == VALUE_INFINITE || d.kind == VALUE_INFINITE) rc = normal_round(&r, &vg.v, compute, flush, &bits);
                else rc = normal_quotient(&r, &s, &d, compute, flush, &num, &den, &bits);
            }
        }
        if (rc || (rc = value_flush(&r, flush, flush_emin(out, compute->emin)))) break;
        bigint mag = big_magnitude(&r.v.m);
        if ((rc = floatfmt_encode(&bits, out, r.kind, r.neg, &mag, r.v.e, rnd, ovf))) break;
        bytes_store(enc + (i - i0) * size, size, &bits);
    }
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    for (size_t i = 0; i < sizeof dyads / sizeof *dyads; i++) dyad_free(dyads[i]);
    dyad_free(&vbeta.v);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    consts_free(&k);
    return rc;
}

/* lo <= D <= hi for a derivative at a value x (refined until the enclosure excludes 0 and is within 2**-(pc + 8) of its
   magnitude, or the cap) or over a box (interval arithmetic) */
static int derivative_range(dyad *lo, dyad *hi, int fn, const dyad *beta, const dyad *xl, const dyad *xh, int64_t pc, int64_t w, int64_t cap) {
    static const int which[] = {ACT_DGELU, ACT_DGELUT, ACT_DSILU, ACT_DSOFTPLUS};
    int act = which[fn - FN_GELU];
    if (dyad_cmp(xl, xh)) return activation_box(lo, hi, act, xl, xh, beta, w);
    if (!xl->m.n) {
        int rc = dyad_set_si(lo, 1, -1); /* 1/2 at 0 */
        return rc ? rc : dyad_copy(hi, lo);
    }
    dyad gap, m;
    dyad_init(&gap);
    dyad_init(&m);
    int rc = 0;
    for (int64_t p = w; !rc; p *= 2) {
        if ((rc = activation_point(lo, hi, act, xl, beta, p))) break;
        if (p * 2 > cap || !dyad_cmp(lo, hi)) break; /* a point (one beyond every format) needs no refining */
        if (dyad_sign(lo) > 0 || dyad_sign(hi) < 0) {
            /* within 2**-(pc + 8) of the smaller end's magnitude */
            if ((rc = dyad_neg(&gap, lo)) || (rc = dyad_add(&gap, hi, &gap, 64, 1)) || (rc = ends_magnitude(&m, lo, hi))) break;
            if (top_bit(&gap) < top_bit(&m) - pc - 8) break;
        }
    }
    dyad_free(&gap);
    dyad_free(&m);
    return rc;
}

/* The bounds of the compositions' default gradients for elements i0 .. i1 - 1, over the boxes of x and g: gelu, its tanh
   form and silu fl(g D) with D the derivative within ulps of its exact value with no exponent limit; softplus
   fl(fl(g E) / fl(E + 1)) with E = e**(beta x) within ulps and the two inner roundings with no exponent limit, so
   within g sigmoid(beta x) times (1 + u)(1 + r) / (1 - r) and its inverse. Then the product (quotient) rounded to the
   compute format and the final rounding. */
int activation_gradient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const dyad *beta,
                               const partfmt *pg, const unsigned char *g, int g_big, const unsigned char *rg, int rg_big, const unsigned char *mg,
                               const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx,
                               size_t i0, size_t i1, const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out,
                               const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at) {
    if (fn < FN_GELU || fn > FN_SOFTPLUS || (fn == FN_SOFTPLUS) != (beta != NULL)) return EXACTREF_INTERNAL;
    candidates *c = malloc(sizeof *c);
    if (!c) return EXACTREF_NOMEM;
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_init(&c->nums[i]);
        big_init(&c->dens[i]);
    }
    value vx, vg, radx, radg;
    value *vals[] = {&vx, &vg, &radx, &radg};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    bigint ref, tol, low, high, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &num, &den};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    dyad xl, xh, gl, gh, dl, dh, lib, f, t, minus, one, cu;
    dyad *dyads[] = {&xl, &xh, &gl, &gh, &dl, &dh, &lib, &f, &t, &minus, &one, &cu};
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_init(dyads[s]);
    consts k;
    ivl q;
    ivl_init(&q);
    round_bound libb, half;
    lean_init(&libb);
    lean_init(&half);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    int64_t pc = compute->man_bits + 1;
    int rc = library_boundaries(&libb, &half, compute, flush, ulps_num, ulps_den);
    if (!rc) rc = consts_init(&k);
    if (!rc && !(rc = dyad_ratio(&lib, ulps_num, ulps_den, w, 1))) rc = dyad_shift(&lib, 1 - pc);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_ratio(&cu, ulps_num, ulps_den, w, 1);
    if (!rc && fn == FN_SOFTPLUS) {
        /* (1 + u)(1 + r) / (1 - r) - 1 with r = 2**-pc, rounded up: the relative widening of g sigmoid(t) */
        dyad r1, r2;
        dyad_init(&r1);
        dyad_init(&r2);
        if (!(rc = dyad_set_si(&r1, 1, -pc)) && !(rc = dyad_add(&r2, &one, &r1, w, 1)) && !(rc = dyad_add(&t, &one, &lib, w, 1)) &&
            !(rc = dyad_mul(&t, &t, &r2, w, 1)) && !(rc = dyad_neg(&r1, &r1)) && !(rc = dyad_add(&r2, &one, &r1, w, 0)) && !(rc = dyad_div(&t, &t, &r2, w, 1)) &&
            !(rc = dyad_neg(&r1, &one)))
            rc = dyad_add(&f, &t, &r1, w, 1);
        dyad_free(&r1);
        dyad_free(&r2);
    }
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t el = i - i0;
        int found = 0, ux, ug, px_possible, pg_possible;
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = part_read(&vg, pg, g, i, g_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = stored_radius(&radx, &ux, &px_possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, compute->emin), flush)) ||
            (rc = stored_radius(&radg, &ug, &pg_possible, &vg, rg, rg_big, mg, i, &f64p, part_flush_emin(pg, compute->emin), flush)))
            break;
        int uncertain = radx.v.m.n || radg.v.m.n || px_possible || pg_possible;
        int finite = vx.kind == VALUE_FINITE && vg.kind == VALUE_FINITE;
        if (ux || ug || (uncertain && (!finite || px_possible || pg_possible))) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (!uncertain && (!finite || !vg.v.m.n)) {
            rc = activation_special(&tol, &low, &high, &found, c, fn, beta, &vx, &vg, &k, out, f64, rnd, ovf, flush, compute->emin, &ref, &num, &den, cap);
        } else {
            if ((rc = dyad_neg(&minus, &radx.v)) || (rc = dyad_add_exact(&xl, &vx.v, &minus)) || (rc = dyad_add_exact(&xh, &vx.v, &radx.v)) ||
                (rc = dyad_neg(&minus, &radg.v)) || (rc = dyad_add_exact(&gl, &vg.v, &minus)) || (rc = dyad_add_exact(&gh, &vg.v, &radg.v)) ||
                (rc = derivative_range(&dl, &dh, fn, beta, &xl, &xh, pc, w, cap)))
                break;
            /* D within c ulps (softplus: sigmoid within its steps' relative widening) */
            if ((rc = fn == FN_SOFTPLUS ? widen_relative(&dl, &dh, &f, w) : widen_ulps(&dl, &dh, &cu, pc, w)) ||
                (fn != FN_SOFTPLUS && (rc = snap_inward(&dl, &dh, pc))) ||
                (rc = box_product(&q.lo, &q.hi, &gl, &gh, &dl, &dh, w)))
                break;
            int unb = 0;
            if ((rc = lean_or_left(&q, &half, w, &unb))) break;
            rc = unb ? final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY)
                     : final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, 0);
        }
        if (rc) break;
        bytes_store(tols + el * 8, 8, &tol);
        bytes_store(lows + el * size, size, &low);
        bytes_store(highs + el * size, size, &high);
        flags[el] = (unsigned char)found;
    }
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_free(&c->nums[i]);
        big_free(&c->dens[i]);
    }
    free(c);
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_free(dyads[s]);
    consts_free(&k);
    ivl_free(&q);
    lean_free(&libb);
    lean_free(&half);
    return rc;
}

/* ---- The regularized incomplete gamma functions (proofs/regularized_gamma.md; foundations.md, Lemma I) ---- */

/* Gamma(a) < 0 for a finite dyadic a that is not an integer <= 0: a < 0 with floor(-a) even */
static int gamma_below_zero(const dyad *a) {
    if (dyad_sign(a) > 0) return 0;
    dyad m;
    bigint f;
    dyad_init(&m);
    big_init(&f);
    int odd = 0;
    if (!dyad_neg(&m, a) && !dyad_to_fixed(&f, &m, 0, 0)) odd = f.n && (f.w[0] & 1);
    dyad_free(&m);
    big_free(&f);
    return !odd;
}

/* the integer a is odd (a finite integer) */
static int odd_integer(const dyad *a) {
    if (!a->m.n || a->e > 0) return 0;
    if (a->e == 0) return (int)(a->m.w[0] & 1);
    return big_bit(&a->m, -a->e);
}

/* *neg the sign of v (not 0 there), from its signed enclosure refined from 64 bits until it excludes 0 */
static int igamma_sign(int *neg, const fval *v) {
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    int rc = 0, found = 0;
    for (int64_t p = 64; !rc && !found && p <= v->cap; p *= 2) {
        int far, far_neg, done;
        if ((rc = igamma_bounds(&lo, &hi, &far, &far_neg, &done, v->fn == FN_IGQ, v->a, &v->x, p)) || !done) continue;
        if (far) {
            *neg = far_neg;
            found = 1;
        } else if (dyad_sign(&lo) > 0) {
            *neg = 0;
            found = 1;
        } else if (dyad_sign(&hi) < 0) {
            *neg = 1;
            found = 1;
        }
    }
    if (!rc && !found) rc = EXACTREF_UNDECIDED;
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* P(a, x) or Q(a, x) (fn FN_IGP, FN_IGQ), or their derivatives in x (FN_DIGP, FN_DIGQ), at the values a and x: a special
   or exact result in r (0), or v set up to be enclosed (1). The limits where they exist and NaN where they do not
   (proofs/regularized_gamma.md, Special values): P = 1 at an integer a <= 0 and at x = +inf; at x = 0, P = 0 for a > 0
   and an infinity of 1 / Gamma(a + 1)'s sign for a negative non-integer; at x = -inf, (-1)**a inf for an integer
   a >= 1; at a = +inf, 0 for x >= 0; NaN off the real domain (x < 0 with a non-integer), at a = -inf, and at
   a = x = +inf. Q = 1 - P. The derivative D = x**(a - 1) e**(-x) / Gamma(a): 0 at an integer a <= 0, at x = +inf (of
   Gamma(a)'s sign) and at a = +inf; at x = 0, 1 for a = 1, 0 for a > 1, and an infinity of Gamma(a)'s sign for a < 1;
   at x = -inf an infinity of (-1)**(a - 1)'s sign for an integer a >= 1. Q's derivative is -D. */
static int igamma_at(value *r, fval *v, consts *k, const value *a, const value *x, int fn, int *rc) {
    r->kind = VALUE_FINITE;
    r->neg = 0;
    v->scale = NULL;
    v->neg = 0;
    *rc = 0;
    int derivative = fn == FN_DIGP || fn == FN_DIGQ, flip = fn == FN_IGQ || fn == FN_DIGQ;
    int a_int = a->kind == VALUE_FINITE && is_integer(&a->v), a_pos = a->kind == VALUE_FINITE ? dyad_sign(&a->v) > 0 : !a->neg;
    int x_zero = x->kind == VALUE_FINITE && !x->v.m.n, x_neg = x->kind == VALUE_FINITE ? dyad_sign(&x->v) < 0 : x->neg;
    /* the result as P's (or D's) special value: kind, sign, or an exact P = 1 */
    int kind = VALUE_FINITE, neg = 0, one = 0;
    if (a->kind == VALUE_NAN || x->kind == VALUE_NAN || (a->kind == VALUE_INFINITE && (a->neg || x->kind == VALUE_INFINITE))) {
        kind = VALUE_NAN;
    } else if (a->kind == VALUE_INFINITE) {
        if (x_neg) kind = VALUE_NAN; /* +inf is not an integer: no real value left of 0 */
        /* else 0: P = 0, D = 0 */
    } else if (a_int && !a_pos) {
        one = !derivative; /* P = 1, D = 0 */
    } else if (x->kind == VALUE_INFINITE && !x->neg) {
        one = !derivative; /* P = 1; D = 0 of Gamma(a)'s sign */
        neg = derivative && gamma_below_zero(&a->v);
    } else if (x_neg && !a_int) {
        kind = VALUE_NAN;
    } else if (x->kind == VALUE_INFINITE) {
        /* x = -inf, an integer a >= 1: P = (-1)**a inf, D = (-1)**(a - 1) inf */
        kind = VALUE_INFINITE;
        neg = derivative ? !odd_integer(&a->v) : odd_integer(&a->v);
    } else if (x_zero) {
        if (!derivative) {
            if (!a_pos) {
                /* a negative non-integer: 1 / Gamma(a + 1)'s sign */
                dyad a1;
                dyad_init(&a1);
                if (!(*rc = dyad_add_exact(&a1, &a->v, &k->one))) neg = gamma_below_zero(&a1);
                dyad_free(&a1);
                kind = VALUE_INFINITE;
            }
            /* else P = 0 */
        } else {
            int c = dyad_cmp(&a->v, &k->one);
            if (!c) {
                one = 1; /* D(1, 0) = 1 */
            } else if (c < 0) {
                kind = VALUE_INFINITE;
                neg = gamma_below_zero(&a->v);
            }
            /* else D = 0 */
        }
    } else if (!derivative && !dyad_cmp(&a->v, &k->two) && !dyad_cmp(&x->v, &k->minus_one)) {
        /* Q(2, x) = e**(-x) (1 + x) is 0 at x = -1: P = 1 exactly. Q(a, x) for x < 0 is e**(-x) times the truncated
           exponential polynomial of degree a - 1, irreducible over the rationals for a >= 3 (Schur), so this is its one
           rational zero */
        one = 1;
    } else {
        /* a value: enclosed */
        v->fn = fn;
        v->x = x->v;
        v->a = &a->v;
        if (derivative) {
            neg = x_neg ? !odd_integer(&a->v) : gamma_below_zero(&a->v); /* (-1)**(a - 1) on the left, Gamma(a)'s sign on the right */
            v->neg = flip ? !neg : neg;
        } else if (a_pos && !x_neg) {
            v->neg = 0; /* 0 < P, Q < 1 */
        } else if ((*rc = igamma_sign(&v->neg, v))) {
            return 0;
        }
        return 1;
    }
    if (*rc) return 0;
    if (one) {
        /* P = 1 (Q = 0, +0), or D = 1 (Q's -1) */
        if (flip && !derivative) return 0;
        v->fn = FN_EXACT;
        v->x = flip ? k->minus_one : k->one;
        v->neg = flip;
        return 1;
    }
    if (kind == VALUE_NAN) {
        r->kind = VALUE_NAN;
        return 0;
    }
    if (flip && !derivative && kind == VALUE_FINITE) {
        /* Q = 1 - 0 = 1 */
        v->fn = FN_EXACT;
        v->x = k->one;
        v->neg = 0;
        return 1;
    }
    /* Q = 1 - P flips an infinity; Q's derivative flips every sign */
    r->kind = kind;
    r->neg = flip ? !neg : neg;
    return 0;
}

/* pow's special values (proofs/pow.md, Special values): exactly 1 for y = 0 and for x = 1, NaN included (*one);
   NaN at a NaN operand, at x < 0 (-inf included) with a finite non-integer y, and at an infinite y where |x**y| does not
   tend to 0 and the sign never settles (x = -1, x < -1 with +inf, -1 < x < 0 with -inf); the limit elsewhere, with Annex
   F's signs: an odd integer y keeps a zero's or an infinity's sign. 1 where the result is special (kind, neg) or exactly
   1; 0 where it is a value: x finite and nonzero, y finite and nonzero, x != 1. */
static int pow_special(int *kind, int *neg, int *one, const value *x, const value *y, const consts *k) {
    *kind = VALUE_FINITE;
    *neg = 0;
    *one = 0;
    if ((y->kind == VALUE_FINITE && !y->v.m.n) || (x->kind == VALUE_FINITE && !dyad_cmp(&x->v, &k->one))) {
        *one = 1;
        return 1;
    }
    if (x->kind == VALUE_NAN || y->kind == VALUE_NAN) {
        *kind = VALUE_NAN;
        return 1;
    }
    int x_zero = x->kind == VALUE_FINITE && !x->v.m.n;
    if (y->kind == VALUE_INFINITE) {
        /* |x| against 1 */
        int c = x->kind == VALUE_INFINITE ? 1 : x_zero ? -1 : 0;
        if (!c) {
            dyad a = x->v; /* a read-only view of |x| */
            a.m.neg = 0;
            c = dyad_cmp(&a, &k->one);
        }
        if (!c) {
            *kind = VALUE_NAN; /* x = -1 */
        } else if (c < 0) {
            /* +0 with +inf; with -inf, +inf for 0 <= x < 1 and NaN for -1 < x < 0 */
            if (y->neg) *kind = x_zero || !x->neg ? VALUE_INFINITE : VALUE_NAN;
        } else if (!y->neg) {
            *kind = x->neg ? VALUE_NAN : VALUE_INFINITE; /* +inf for x > 1, NaN for x < -1 */
        }
        /* |x| > 1 with -inf: +0 */
        return 1;
    }
    int y_int = is_integer(&y->v), y_odd = y_int && odd_integer(&y->v), y_pos = !y->v.m.neg;
    if (x_zero) {
        *kind = y_pos ? VALUE_FINITE : VALUE_INFINITE;
        *neg = y_odd && x->neg;
        return 1;
    }
    if (x->kind == VALUE_INFINITE) {
        if (x->neg && !y_int) {
            *kind = VALUE_NAN;
        } else {
            *kind = y_pos ? VALUE_INFINITE : VALUE_FINITE;
            *neg = x->neg && y_odd;
        }
        return 1;
    }
    if (x->neg && !y_int) {
        *kind = VALUE_NAN;
        return 1;
    }
    return 0;
}

/* v set from the class of |x|**y in k->pw.c, with the sign neg: an exact dyadic or rational, a point past every format,
   or FN_POWER's enclosure (pw's x and y set) */
static int pow_value(fval *v, consts *k, int neg) {
    const pow_kind *c = &k->pw.c;
    v->neg = neg;
    v->term = &k->pw;
    k->pw.with_s = k->pw.with_log = 0;
    if (c->kind == POW_DYADIC) {
        v->fn = FN_EXACT;
        v->x = c->d;
    } else if (c->kind == POW_RATIO) {
        v->fn = FN_RATIO;
        v->x = c->d;
        v->a = &c->den;
    } else if (c->kind == POW_FAR) {
        v->fn = FN_FAR;
        int rc = dyad_set_si(&k->val, 1, c->far == 1 ? 4 * EXACT_LIMIT : -4 * EXACT_LIMIT);
        v->x = k->val;
        return rc;
    } else {
        v->fn = FN_POWER;
    }
    return 0;
}

/* x**y: a special value in r (0), or v set to its value (1) with k->pw's class; *rc where arithmetic fails */
static int pow_forward(value *r, fval *v, consts *k, const value *x, const value *y, int *rc) {
    int kind, neg, one;
    *rc = 0;
    if (pow_special(&kind, &neg, &one, x, y, k) && !one) {
        r->kind = kind;
        r->neg = neg;
        return 0;
    }
    if (one || x->kind != VALUE_FINITE) {
        /* exactly 1 (the class stays the dyadic 1 for the derivative in y) */
        k->pw.c.kind = POW_DYADIC;
        if ((*rc = dyad_copy(&k->pw.c.d, &k->one))) return 0;
        if (x->kind == VALUE_FINITE && x->v.m.n && ((*rc = dyad_abs(&k->pw.x, &x->v)) || (*rc = dyad_copy(&k->pw.y, &k->one)))) return 0;
        *rc = pow_value(v, k, 0);
        return !*rc;
    }
    if ((*rc = dyad_abs(&k->pw.x, &x->v)) || (*rc = dyad_copy(&k->pw.y, &y->v))) return 0;
    if (!dyad_cmp(&k->pw.x, &k->one)) {
        k->pw.c.kind = POW_DYADIC;
        *rc = dyad_copy(&k->pw.c.d, &k->one);
    } else {
        *rc = pow_classify(&k->pw.c, &k->pw.x, &y->v, v->cap);
    }
    if (!*rc) *rc = pow_value(v, k, x->neg && odd_integer(&y->v));
    return !*rc;
}

/* The class of a factor for IEEE 754's product rules on exact values: NaN, an infinity, a zero, or a finite nonzero value */
#define TERM_NAN 0
#define TERM_INF 1
#define TERM_ZERO 2
#define TERM_VALUE 3

/* the product's class: NaN with a NaN or with an infinity times a zero, else an infinity, a zero, or a value */
static int term_product(int a, int b) {
    if (a == TERM_NAN || b == TERM_NAN || (a == TERM_INF && b == TERM_ZERO) || (a == TERM_ZERO && b == TERM_INF)) return TERM_NAN;
    if (a == TERM_INF || b == TERM_INF) return TERM_INF;
    if (a == TERM_ZERO || b == TERM_ZERO) return TERM_ZERO;
    return TERM_VALUE;
}

static int term_of(const value *r) { return r->kind == VALUE_NAN ? TERM_NAN : r->kind == VALUE_INFINITE ? TERM_INF : TERM_ZERO; }

/* x**y (FN_POW), its derivative in x, y x**(y - 1) (FN_DPOWX: +0 at y = 0, where PyTorch's formula gives 0), or in y,
   x**y log x (FN_DPOWY: +0 at x = 0 with y >= 0, the derivative of 0**y for y > 0 and PyTorch's 0 at y = 0): a special
   or zero result in r (0), or v set up to be enclosed (1). Where the derivative does not exist (proofs/pow.md, The
   backward), the formula by IEEE 754's rules on exact values, with pow's own special values. */
static int pow_at(value *r, fval *v, consts *k, const value *x, const value *y, int fn, int *rc) {
    r->kind = VALUE_FINITE;
    r->neg = 0;
    v->scale = NULL;
    v->neg = 0;
    *rc = 0;
    if (fn == FN_POW) return pow_forward(r, v, k, x, y, rc);
    int t, neg, p_neg;
    if (fn == FN_DPOWX) {
        if (y->kind == VALUE_NAN) {
            r->kind = VALUE_NAN;
            return 0;
        }
        if (y->kind == VALUE_FINITE && !y->v.m.n) return 0;
        /* y * pow(x, y - 1) */
        value ym1;
        ym1.kind = y->kind;
        ym1.neg = y->neg;
        ym1.v = k->ym1;
        if (y->kind == VALUE_FINITE && ((*rc = dyad_add_exact(&k->ym1, &y->v, &k->minus_one)))) return 0;
        ym1.v = k->ym1;
        if (y->kind == VALUE_FINITE) ym1.neg = k->ym1.m.neg;
        int is_value = pow_forward(r, v, k, x, &ym1, rc);
        if (*rc) return 0;
        p_neg = is_value ? v->neg : r->neg;
        t = term_product(is_value ? TERM_VALUE : term_of(r), y->kind == VALUE_INFINITE ? TERM_INF : TERM_VALUE);
        neg = p_neg != y->neg;
        if (t != TERM_VALUE) {
            r->kind = t == TERM_NAN ? VALUE_NAN : t == TERM_INF ? VALUE_INFINITE : VALUE_FINITE;
            r->neg = t == TERM_NAN ? 0 : neg;
            return 0;
        }
        v->neg = neg;
        if (v->fn == FN_EXACT || v->fn == FN_RATIO) {
            /* the exact value times |y| */
            dyad ay = y->v;
            ay.m.neg = 0;
            if ((*rc = dyad_mul_exact(&k->val, &v->x, &ay))) return 0;
            v->x = k->val;
        } else if (v->fn == FN_POWER) {
            k->pw.with_s = 1;
            *rc = dyad_copy(&k->pw.s, &y->v);
        }
        return !*rc;
    }
    /* FN_DPOWY: pow(x, y) log(x) */
    int x_zero = x->kind == VALUE_FINITE && !x->v.m.n;
    if (x_zero && y->kind != VALUE_NAN && (!y->neg || (y->kind == VALUE_FINITE && !y->v.m.n))) return 0;
    /* log x: NaN below 0 and at NaN, -inf at a zero, +inf at +inf, +0 at 1, else a value of x < 1's sign */
    int l, l_neg = 0;
    if (x->kind == VALUE_NAN || (x->neg && !x_zero)) {
        l = TERM_NAN;
    } else if (x_zero) {
        l = TERM_INF;
        l_neg = 1;
    } else if (x->kind == VALUE_INFINITE) {
        l = TERM_INF;
    } else {
        int c = dyad_cmp(&x->v, &k->one);
        l = c ? TERM_VALUE : TERM_ZERO;
        l_neg = c < 0;
    }
    int is_value = pow_forward(r, v, k, x, y, rc);
    if (*rc) return 0;
    p_neg = is_value ? v->neg : r->neg;
    t = term_product(is_value ? TERM_VALUE : term_of(r), l);
    neg = p_neg != l_neg;
    if (t != TERM_VALUE) {
        r->kind = t == TERM_NAN ? VALUE_NAN : t == TERM_INF ? VALUE_INFINITE : VALUE_FINITE;
        r->neg = t == TERM_NAN ? 0 : neg;
        return 0;
    }
    v->neg = neg;
    if (v->fn != FN_FAR) {
        /* |x|**y |log |x||, transcendental: log |x| is (Lindemann), and |x|**y is a nonzero algebraic number */
        v->fn = FN_POWER;
        v->term = &k->pw;
        k->pw.with_log = 1;
    }
    return 1;
}

/* A two-operand function at (a, x): the incomplete gamma functions and their derivatives, or pow (a the base, x the
   exponent) and its derivatives */
static int binary_at(value *r, fval *v, consts *k, const value *a, const value *x, int fn, int *rc) {
    return fn >= FN_IGP && fn <= FN_DIGQ ? igamma_at(r, v, k, a, x, fn, rc) : pow_at(r, v, k, a, x, fn, rc);
}

/* The reference of elements i0 .. i1 - 1 of the two-operand function fn at (a, x): P or Q, pow, or with g, g times a
   derivative (fn its code) */
int binary_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *pg, const unsigned char *g, int g_big,
                     const partfmt *pa, const unsigned char *a, int a_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1,
                     const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    value va, vx, vg, r;
    dyad pt, scale;
    bigint bits;
    consts k;
    dyad_init(&va.v);
    dyad_init(&vx.v);
    dyad_init(&vg.v);
    dyad_init(&r.v);
    dyad_init(&pt);
    dyad_init(&scale);
    big_init(&bits);
    fval v;
    v.cap = cap;
    int rc = consts_init(&k);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&va, pa, a, i, a_big)) || (rc = part_read(&vx, px, x, i, x_big)) || (g && (rc = part_read(&vg, pg, g, i, g_big)))) break;
        int to_enclose = binary_at(&r, &v, &k, &va, &vx, fn, &rc);
        if (rc) break;
        if (g) {
            to_enclose = gradient_at(&r, &v, &scale, to_enclose, &vg);
            if (to_enclose < 0) {
                rc = EXACTREF_NOMEM;
                break;
            }
        }
        rc = to_enclose ? store_value(enc, flags, mids, i - i0, out, size, rnd, ovf, &v, &pt, &bits)
                        : store_special(enc, flags, mids, i - i0, out, size, rnd, ovf, &r, &bits);
    }
    dyad_free(&va.v);
    dyad_free(&vx.v);
    dyad_free(&vg.v);
    dyad_free(&r.v);
    dyad_free(&pt);
    dyad_free(&scale);
    big_free(&bits);
    consts_free(&k);
    return rc;
}

/* fn's signed enclosure at a point (a, x) of a box's corner, at w bits, refined until it is decided there: P or Q with
   a > 0 and x > 0, below 2**-LIMIT as (0, 2**-LIMIT); pow with a > 0 (a the base), below 2**-POW_FAR_BITS as
   (0, 2**-POW_FAR_BITS) and *unb where it is above 2**POW_FAR_BITS */
static int binary_point(dyad *lo, dyad *hi, int *unb, int fn, const dyad *a, const dyad *x, int64_t w, int64_t cap) {
    int rc = 0, done = 0;
    if (fn == FN_POW) {
        pow_kind c;
        pow_kind_init(&c);
        dyad one;
        dyad_init(&one);
        if (!(rc = dyad_set_si(&one, 1, 0)) && (!x->m.n || !dyad_cmp(a, &one))) {
            if (!(rc = dyad_copy(lo, &one))) rc = dyad_copy(hi, &one);
        } else if (!rc && !(rc = pow_classify(&c, a, x, cap))) {
            if (c.kind == POW_FAR && c.far == 1) {
                *unb = 1;
            } else if (c.kind == POW_FAR) {
                if (!(rc = dyad_set_si(lo, 0, 0))) rc = dyad_set_si(hi, 1, -POW_FAR_BITS);
            } else {
                rc = power_bounds(lo, hi, &c, a, x, NULL, 0, w);
            }
        }
        pow_kind_free(&c);
        dyad_free(&one);
        return rc;
    }
    for (int64_t p = w; !rc && !done && p <= cap; p *= 2) {
        int far, far_neg;
        if ((rc = igamma_bounds(lo, hi, &far, &far_neg, &done, fn == FN_IGQ, a, x, p))) break;
        if (done && far) {
            /* below 2**-LIMIT (P near x = 0, or Q far out): (0, 2**-LIMIT) */
            if (!(rc = dyad_set_si(lo, 0, 0))) rc = dyad_set_si(hi, 1, -EXACT_LIMIT);
        }
    }
    if (!rc && !done) rc = EXACTREF_UNDECIDED;
    return rc;
}

/* fn's range over a box [a0, a1] x [x0, x1] where it is monotone in each operand (P and Q with a0 > 0, x0 > 0; pow with
   a0 > 0): at the corners, P at (a1, x0) and (a0, x1), Q the reverse, and pow at all four, each enclosed at w bits;
   *unb where a corner is past every format above */
static int corner_range(ivl *q, int *unb, int fn, const dyad *a0, const dyad *a1, const dyad *x0, const dyad *x1, int64_t w, int64_t cap) {
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    int rc = 0;
    if (fn == FN_IGP || fn == FN_IGQ) {
        /* P: [P(a1, x0), P(a0, x1)]; Q: [Q(a0, x1), Q(a1, x0)] */
        int qq = fn == FN_IGQ;
        if (!(rc = binary_point(&q->lo, &hi, unb, fn, qq ? a0 : a1, qq ? x1 : x0, w, cap))) rc = binary_point(&lo, &q->hi, unb, fn, qq ? a1 : a0, qq ? x0 : x1, w, cap);
    } else {
        /* each distinct corner once: a point operand repeats its corners */
        const dyad *as[2] = {a0, a1}, *xs[2] = {x0, x1};
        int a_point = !dyad_cmp(a0, a1), x_point = !dyad_cmp(x0, x1);
        for (int s = 0; !rc && !*unb && s < 4; s++) {
            if (((s >> 1) && a_point) || ((s & 1) && x_point)) continue;
            if ((rc = binary_point(&lo, &hi, unb, fn, as[s >> 1], xs[s & 1], w, cap)) || *unb) break;
            if ((!s || dyad_cmp(&lo, &q->lo) < 0) && (rc = dyad_copy(&q->lo, &lo))) break;
            if ((!s || dyad_cmp(&hi, &q->hi) > 0) && (rc = dyad_copy(&q->hi, &hi))) break;
        }
    }
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* pow's range over a base box [a0, a1] reaching 0 (a0 <= 0 <= a1) at a fixed exponent y > 0 (proofs/pow.md, Uncertain
   inputs): |a|**y rises from 0 on each side of 0, so an integer y gives [0, h**y] for the larger |end| h when even and
   [-|a0|**y, a1**y] when odd; any other y gives [0, a1**y], and NaN (*nan) where a0 < 0. Each end is enclosed at w
   bits; *unb where one is past every format above. */
static int pow_zero_range(ivl *q, int *nan, int *unb, const dyad *a0, const dyad *a1, const dyad *y, int64_t w, int64_t cap) {
    dyad lo, hi, m;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&m);
    int whole = is_integer(y), odd = whole && odd_integer(y), rc = dyad_set_si(&q->lo, 0, 0);
    if (!rc) rc = dyad_set_si(&q->hi, 0, 0);
    *nan = dyad_sign(a0) < 0 && !whole;
    if (!rc && dyad_sign(a0) < 0 && whole && !(rc = dyad_neg(&m, a0)) && !(rc = binary_point(&lo, &hi, unb, FN_POW, &m, y, w, cap)) && !*unb)
        rc = odd ? dyad_neg(&q->lo, &hi) : dyad_copy(&q->hi, &hi);
    if (!rc && !*unb && dyad_sign(a1) > 0 && !(rc = binary_point(&lo, &hi, unb, FN_POW, a1, y, w, cap)) && !*unb && dyad_cmp(&hi, &q->hi) > 0)
        rc = dyad_copy(&q->hi, &hi);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&m);
    return rc;
}

/* pow's range over a base box [a0, a1] with a0 <= 0 at a fixed exponent y (proofs/pow.md, Uncertain inputs): 1 at y = 0;
   below 0 (a1 < 0), where a**y = (-1)**y |a|**y and |a|**y is monotone in |a|, the corners of |a|**y over [-a1, -a0],
   negated for an odd integer y, and NaN alone (*nan_only) for any other y; reaching 0 at y > 0, pow_zero_range's.
   *none where there is no bound here (reaching 0 at y < 0, or an end past every format above). */
static int pow_base_range(ivl *q, int *none, int *nan, int *nan_only, const dyad *a0, const dyad *a1, const dyad *y, int64_t w, int64_t cap) {
    int rc = 0, unb = 0;
    *none = *nan = *nan_only = 0;
    if (!y->m.n) {
        if (!(rc = dyad_set_si(&q->lo, 1, 0))) rc = dyad_set_si(&q->hi, 1, 0);
    } else if (dyad_sign(a1) < 0 && !is_integer(y)) {
        *nan_only = 1;
    } else if (dyad_sign(a1) < 0) {
        dyad m0, m1;
        dyad_init(&m0);
        dyad_init(&m1);
        if (!(rc = dyad_neg(&m0, a1)) && !(rc = dyad_neg(&m1, a0)) && !(rc = corner_range(q, &unb, FN_POW, &m0, &m1, y, y, w, cap)) && !unb &&
            odd_integer(y) && !(rc = dyad_neg(&m0, &q->lo)) && !(rc = dyad_neg(&q->lo, &q->hi)))
            rc = dyad_copy(&q->hi, &m0);
        dyad_free(&m0);
        dyad_free(&m1);
    } else if (dyad_sign(y) < 0) {
        *none = 1;
    } else {
        rc = pow_zero_range(q, nan, &unb, a0, a1, y, w, cap);
    }
    if (unb) *none = 1;
    return rc;
}

/* The library's values over q, an interval of exact values, joined with q (the rounding left out): each end at its own
   binade, the lowest of v - c ulp(|v|) and the highest of v + c ulp(|v|) over q (library_end), clipped to C's largest
   value and snapped inward to C's grid (proofs/pow.md, Uncertain inputs); *unb where a point may round past C's largest
   value, as lean_or_left gives it. */
static int library_range(ivl *q, const round_bound *lib, int64_t w, int *unb) {
    if (!lib->active) return 0;
    dyad mag, lo, hi, t;
    dyad *ds[] = {&mag, &lo, &hi, &t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = ends_magnitude(&mag, &q->lo, &q->hi);
    if (!rc && lean_overflows(lib, &mag)) *unb = 1;
    if (rc || *unb || !dyad_sign(&mag)) goto done;
    if ((rc = library_end(&lo, &q->lo, &q->hi, NULL, lib, w, 0)) || (rc = library_end(&hi, &q->lo, &q->hi, NULL, lib, w, 1)) ||
        (rc = dyad_neg(&t, &lib->largest)))
        goto done;
    if (dyad_cmp(&lo, &t) < 0 && (rc = dyad_copy(&lo, &t))) goto done;
    if (dyad_cmp(&hi, &lib->largest) > 0 && (rc = dyad_copy(&hi, &lib->largest))) goto done;
    if ((rc = dyad_copy(&mag, &lo)) || (rc = dyad_copy(&t, &hi)) || (rc = grid_end(&mag, lib->emin, lib->mantissa, 1)) ||
        (rc = grid_end(&t, lib->emin, lib->mantissa, 0)))
        goto done;
    if (dyad_cmp(&mag, &t) <= 0 && ((rc = dyad_copy(&lo, &mag)) || (rc = dyad_copy(&hi, &t)))) goto done;
    if (dyad_cmp(&lo, &q->lo) < 0 && (rc = dyad_copy(&q->lo, &lo))) goto done;
    if (dyad_cmp(&hi, &q->hi) > 0) rc = dyad_copy(&q->hi, &hi);
done:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* r = the lowest library value of pow over a base box reaching 0 at a fixed y > 0 whose range [0, hi] starts at 0
   (proofs/pow.md, Uncertain inputs), snapped up to the compute format's grid: x = 0 gives 0 itself, and every other
   base the box holds has |x| at least the least positive value q of the base's format pa (1 for an integer base), so
   |x|**y lies in [q**y, hi] and a value within c ulps of it is at least library_end's lowest there (below 0 where q**y
   is below c ulps of the compute format's least step). Below 2**emin, v - c ulp(v) = v - c ulp(0) rises with v, and for
   c <= 2**(p - 1) the drops at the powers of two above are at least 0, so with every |x|**y > 0 the lowest is above
   -c ulp(0): where the snapped lowest is -c ulp(0) itself (q**y too small to move it at w bits), it is one step of
   the grid higher. */
static int zero_box_floor(dyad *r, const partfmt *pa, const dyad *y, const dyad *hi, const round_bound *lib, int64_t w, int64_t cap) {
    dyad q, v0, t;
    dyad_init(&q);
    dyad_init(&v0);
    dyad_init(&t);
    int unb = 0, rc = pa->is_int ? dyad_set_si(&q, 1, 0) : dyad_set_si(&q, 1, pa->f.emin - pa->f.man_bits);
    if (!rc) rc = binary_point(&v0, &t, &unb, FN_POW, &q, y, w, cap);
    if (!rc && unb) rc = EXACTREF_INTERNAL; /* q <= 1 and y > 0: q**y <= 1 */
    if (!rc) rc = library_end(r, &v0, dyad_cmp(hi, &v0) > 0 ? hi : &v0, NULL, lib, w, 0);
    if (!rc && dyad_sign(r) > 0) rc = dyad_set_si(r, 0, 0);
    if (!rc) rc = grid_end(r, lib->emin, lib->mantissa, 1);
    if (!rc && !(rc = dyad_set_si(&q, 1, lib->mantissa)) && dyad_cmp(&lib->ulps, &q) <= 0 && !(rc = dyad_set_si(&v0, 0, 0)) &&
        !(rc = library_units(&t, &v0, lib)) && !(rc = dyad_neg(&t, &t)) && !dyad_cmp(r, &t) && !(rc = dyad_set_si(&t, 1, lib->emin - lib->mantissa)))
        rc = dyad_add_exact(r, r, &t);
    dyad_free(&q);
    dyad_free(&v0);
    dyad_free(&t);
    return rc;
}

/* An integer operand's box [lo, hi] widened by its conversion to held (to nearest even), made or not (proofs/pow.md,
   An integer operand's conversion): the conversion is monotone, so the box's values and their conversions lie in
   [RD(lo), RU(hi)], rounded down and up in held, a point where held holds it. An end past held's largest value (its
   rounding not finite) stays itself, as the conversion there gives at most that largest value; *unb where a
   conversion may overflow (b, held's correct rounding). */
static int held_hull(ivl *box, const floatfmt *held, const round_bound *b, int *unb) {
    bigint bits;
    value r;
    dyad mag;
    big_init(&bits);
    dyad_init(&r.v);
    dyad_init(&mag);
    int rc = ends_magnitude(&mag, &box->lo, &box->hi);
    if (!rc && lean_overflows(b, &mag)) *unb = 1;
    for (int up = 0; !rc && !*unb && up < 2; up++) {
        dyad *end = up ? &box->hi : &box->lo;
        if (!(rc = encode_dyad(&bits, held, end, up ? ROUND_TOWARD_POSITIVE : ROUND_TOWARD_NEGATIVE, OVERFLOW_IEEE)) &&
            !(rc = quotient_decode_value(&r, held, &bits)) && r.kind == VALUE_FINITE)
            rc = dyad_copy(end, &r.v);
    }
    big_free(&bits);
    dyad_free(&r.v);
    dyad_free(&mag);
    return rc;
}

/* The bounds of the two-operand function fn (P, Q, or pow) at (a, x) for elements i0 .. i1 - 1 (proofs/regularized_gamma.md
   and proofs/pow.md, The model and Uncertain inputs): the function of the pair within ulps of its exact value in the
   compute format, then rounded to out. Values: each reading of each operand (an integer converted to `held` first, or
   not; with flush a subnormal one read as zero), the value itself and the library's lowest and highest values; with
   options & BINARY_SCALAR_HALF, pow's other zero or infinity sign at x = -0 with y = 0.5 or -0.5 (a scalar exponent's
   sqrt and rsqrt). Earlier results' boxes [a], [x]: where fn is monotone in each operand over them (P and Q in a > 0,
   x > 0; pow in a > 0), the box maps to the corners' values, and for pow a base box with a0 <= 0 at a fixed exponent
   to pow_base_range's, widened by Lemma 1 (where that range starts at 0, its lower end zero_box_floor's), then rounded
   to out at each end's own binade; pow at an exponent +-0 is 1 alone
   at every base, a special value with no library error, at a point as at a fixed exponent over any box or marks;
   elsewhere, or where a stored value may not be finite, no bound. */
int binary_function_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, int options, const partfmt *pa,
                           const unsigned char *a, int a_big, const unsigned char *ra, int ra_big, const unsigned char *ma, const partfmt *px,
                           const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                           const floatfmt *compute, const floatfmt *held, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out,
                           const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, size_t *at) {
    candidates *c = malloc(sizeof *c);
    if (!c) return EXACTREF_NOMEM;
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_init(&c->nums[i]);
        big_init(&c->dens[i]);
    }
    value va, vx, rada, radx, ref_value, special, lowest, highest, ra_reads[3], rx_reads[3];
    value *vals[] = {&va, &vx, &rada, &radx, &ref_value, &special, &lowest, &highest, &ra_reads[0], &ra_reads[1], &ra_reads[2],
                     &rx_reads[0], &rx_reads[1], &rx_reads[2]};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    bigint ref, tol, low, high, zero_ref, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &zero_ref, &num, &den};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    dyad pt, t, al, ah, xl, xh, mhalf, bottom;
    dyad *dyads[] = {&pt, &t, &al, &ah, &xl, &xh, &mhalf, &bottom};
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_init(dyads[s]);
    consts k;
    ivl q, box;
    ivl_init(&q);
    ivl_init(&box);
    round_bound lib, half, hb;
    lean_init(&lib);
    lean_init(&half);
    lean_init(&hb);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    fval v;
    v.cap = cap;
    int64_t p = (compute->man_bits > out->man_bits ? compute->man_bits : out->man_bits) + 1;
    int rc = held ? library_boundaries(&hb, &half, held, 0, 1, 2) : 0;
    if (!rc) rc = library_boundaries(&lib, &half, compute, flush, ulps_num, ulps_den);
    if (!rc) rc = floatfmt_special(&zero_ref, out, ENCODING_ZERO, 0);
    if (!rc) rc = consts_init(&k);
    if (!rc) rc = dyad_set_si(&mhalf, -1, -1);
    const floatfmt *held_a = pa->is_int ? held : NULL, *held_x = px->is_int ? held : NULL;
    int inf_kind = compute->special == SPECIAL_IEEE ? VALUE_INFINITE : VALUE_NAN;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t el = i - i0;
        int found = 0, ua, ux, pa_possible, px_possible;
        *at = i;
        if ((rc = part_read(&va, pa, a, i, a_big)) || (rc = part_read(&vx, px, x, i, x_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = quotient_decode_value(&ref_value, out, &ref)) ||
            (rc = stored_radius(&rada, &ua, &pa_possible, &va, ra, ra_big, ma, i, &f64p, part_flush_emin(pa, compute->emin), flush)) ||
            (rc = stored_radius(&radx, &ux, &px_possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, compute->emin), flush)))
            break;
        int uncertain = rada.v.m.n || radx.v.m.n || pa_possible || px_possible;
        if (uncertain && fn == FN_POW && !ux && !px_possible && !radx.v.m.n && vx.kind == VALUE_FINITE && !vx.v.m.n) {
            /* a fixed exponent 0: x**0 = 1 for every x, NaN and the infinities included */
            c->n = 0;
            if (!(rc = dyad_set_si(&t, 1, 0)) && !(rc = quotient_add_dyad(c, &t, 0, &num, &den)))
                rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, c->n, c->kinds, c->negs, c->nums, c->dens, &ref);
        } else if (ua || ux || (uncertain && (va.kind != VALUE_FINITE || vx.kind != VALUE_FINITE || pa_possible || px_possible))) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (uncertain) {
            /* the boxes, each widened by its conversion where held; bounded only within a > 0 (and x > 0 for P and Q), or
               for pow at a base box with a0 <= 0 and a fixed exponent */
            int none = 0, unb = 0, zero_base = 0, nan = 0, nan_only = 0, at_zero = 0;
            const value *vs[2] = {&va, &vx};
            const value *rs[2] = {&rada, &radx};
            dyad *los[2] = {&al, &xl}, *his[2] = {&ah, &xh};
            const floatfmt *hs[2] = {held_a, held_x};
            for (int s = 0; !rc && s < 2; s++) {
                if ((rc = dyad_neg(&t, &rs[s]->v)) || (rc = dyad_add_exact(&box.lo, &vs[s]->v, &t)) || (rc = dyad_add_exact(&box.hi, &vs[s]->v, &rs[s]->v)))
                    break;
                if (hs[s] && (rc = held_hull(&box, hs[s], &hb, &unb))) break;
                if (!unb && fn == FN_POW && s == 0 && dyad_sign(&box.lo) <= 0) zero_base = 1;
                else if (unb || (dyad_sign(&box.lo) <= 0 && (s == 0 || fn != FN_POW))) none = 1;
                if (!rc && !(rc = dyad_copy(los[s], &box.lo))) rc = dyad_copy(his[s], &box.hi);
            }
            if (rc) break;
            if (zero_base && dyad_cmp(&xl, &xh)) none = 1;
            if (!none) {
                if ((rc = zero_base ? pow_base_range(&q, &none, &nan, &nan_only, &al, &ah, &xl, w, cap)
                                    : corner_range(&q, &unb, fn, &al, &ah, &xl, &xh, w, cap)))
                    break;
                /* the library's values over the range, each end at its own binade; a range from 0 (an even or non-integer
                   y, or a box from 0 itself): its lower end the library's lowest value at the box's least magnitude */
                at_zero = zero_base && !none && !nan_only && !dyad_sign(&q.lo);
                if (at_zero && (rc = zero_box_floor(&bottom, pa, &xl, &q.hi, &lib, w, cap))) break;
                if (!none && !nan_only && !unb && (rc = library_range(&q, &lib, w, &unb))) break;
                if (unb) none = 1;
                if (!none && at_zero && dyad_cmp(&q.lo, &bottom) < 0 && (rc = dyad_copy(&q.lo, &bottom))) break;
            }
            /* the final rounding is monotone: each end at its own binade */
            if (none || nan_only)
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, none ? FLAG_ANY : FLAG_NAN);
            else
                rc = final_bounds_each(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, nan ? FLAG_NAN : 0);
        } else {
            int na, nx;
            c->n = 0;
            if ((rc = quotient_operand_readings(ra_reads, &na, &va, held_a, part_flush_emin(pa, compute->emin), flush)) ||
                (rc = quotient_operand_readings(rx_reads, &nx, &vx, held_x, part_flush_emin(px, compute->emin), flush)))
                break;
            if (na * nx > 7) {
                rc = EXACTREF_INTERNAL;
                break;
            }
            for (int s = 0; !rc && s < na * nx; s++) {
                int exact, over;
                const value *ar = &ra_reads[s / nx], *xr = &rx_reads[s % nx];
                if (fn == FN_POW && xr->kind == VALUE_FINITE && !xr->v.m.n) {
                    /* x**+-0 = 1, a special value at every x, NaN and the infinities included: no library error */
                    if ((rc = dyad_set_si(&t, 1, 0)) || (rc = quotient_add_dyad(c, &t, 0, &num, &den))) break;
                    continue;
                }
                int to_enclose = binary_at(&special, &v, &k, ar, xr, fn, &rc);
                if (rc) break;
                if (!to_enclose) {
                    rc = quotient_add_special(c, special.kind, special.neg, &num, &den);
                    if (!rc && (options & BINARY_SCALAR_HALF) && fn == FN_POW && ar->kind == VALUE_FINITE && !ar->v.m.n && ar->neg &&
                        xr->kind == VALUE_FINITE && (!dyad_cmp(&xr->v, &k.half) || !dyad_cmp(&xr->v, &mhalf)))
                        rc = quotient_add_special(c, special.kind, 1, &num, &den); /* sqrt(-0) = -0, rsqrt(-0) = -inf */
                    continue;
                }
                if ((rc = fn_point(&pt, &exact, &v, p)) || (rc = stand_in(&pt, compute, out)) ||
                    (rc = library_values(&lowest, &highest, &over, fn_cmp, &v, &pt, exact, compute, ulps_num, ulps_den)))
                    break;
                if ((rc = quotient_add_dyad(c, &pt, 0, &num, &den))) break;
                for (int e = 0; !rc && e < 2; e++) {
                    const value *end = e ? &highest : &lowest;
                    if (end->kind != VALUE_FINITE) over = 1;
                    else rc = quotient_add_dyad(c, &end->v, v.neg, &num, &den);
                }
                if (!rc && flush && (top_bit(&pt) < compute->emin || (lowest.kind == VALUE_FINITE && lowest.v.m.n && top_bit(&lowest.v) < compute->emin)))
                    rc = quotient_add_special(c, VALUE_FINITE, v.neg, &num, &den);
                if (!rc && over) rc = quotient_add_special(c, inf_kind, v.neg, &num, &den);
            }
            if (rc) break;
            rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, c->n, c->kinds, c->negs, c->nums, c->dens,
                                  ref_value.kind == VALUE_FINITE ? &ref : &zero_ref);
            if (!rc) rc = nonfinite_reference(&tol, &found, &ref_value, f64);
        }
        if (rc) break;
        bytes_store(tols + el * 8, 8, &tol);
        bytes_store(lows + el * size, size, &low);
        bytes_store(highs + el * size, size, &high);
        flags[el] = (unsigned char)found;
    }
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_free(&c->nums[i]);
        big_free(&c->dens[i]);
    }
    free(c);
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_free(dyads[s]);
    consts_free(&k);
    ivl_free(&q);
    ivl_free(&box);
    lean_free(&lib);
    lean_free(&half);
    lean_free(&hb);
    return rc;
}

/* The forward's normal answer: fn (P, Q, or pow) correctly rounded to the compute format, to nearest even, then rounded to out, on the
   operands' normal readings */
int binary_normal(unsigned char *enc, int fn, const partfmt *pa, const unsigned char *a, int a_big, const partfmt *px, const unsigned char *x,
                  int x_big, size_t i0, size_t i1, const floatfmt *compute, const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd,
                  int ovf, int64_t cap, size_t *at) {
    value va, vx, r;
    dyad pt;
    bigint bits;
    consts k;
    dyad_init(&va.v);
    dyad_init(&vx.v);
    dyad_init(&r.v);
    dyad_init(&pt);
    big_init(&bits);
    fval v;
    v.cap = cap;
    int exact, rc = consts_init(&k);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&va, pa, a, i, a_big)) || (rc = normal_reading(&va, pa, held, compute, flush, &bits)) ||
            (rc = part_read(&vx, px, x, i, x_big)) || (rc = normal_reading(&vx, px, held, compute, flush, &bits)))
            break;
        int to_enclose = binary_at(&r, &v, &k, &va, &vx, fn, &rc);
        if (rc) break;
        if (!to_enclose) {
            rc = normal_special(&r, r.kind, r.neg, compute, &bits);
        } else if (!(rc = fn_point(&pt, &exact, &v, compute->man_bits + 1)) && !(rc = stand_in(&pt, compute, out))) {
            rc = normal_round(&r, &pt, compute, flush, &bits);
        }
        if (rc || (rc = value_flush(&r, flush, flush_emin(out, compute->emin)))) break;
        bigint mag = big_magnitude(&r.v.m);
        if ((rc = floatfmt_encode(&bits, out, r.kind, r.neg, &mag, r.v.e, rnd, ovf))) break;
        bytes_store(enc + (i - i0) * size, size, &bits);
    }
    dyad_free(&va.v);
    dyad_free(&vx.v);
    dyad_free(&r.v);
    dyad_free(&pt);
    big_free(&bits);
    consts_free(&k);
    return rc;
}

/* [r] = log x for a dyadic x > 0, both ends from one evaluation (Lemma Y) */
static int log_ivl(ivl *r, const dyad *x, int64_t w) {
    bigint e;
    big_init(&e);
    int rc = big_set_si(&e, x->e);
    if (!rc) rc = log_bounds(&r->lo, &r->hi, &x->m, &e, w);
    big_free(&e);
    return rc;
}

/* log Gamma over [a, b] with 0 < a <= b (proofs/regularized_gamma.md, The backward), from its enclosures fa and fb and
   psi's da and db at the ends: log Gamma is convex there (psi_1 > 0), so its greatest value is at an end, and its least
   at an end unless psi changes sign inside, where each end's tangent bounds it below */
static int lgamma_over(ivl *r, const dyad *a, const dyad *b, const ivl *fa, const ivl *fb, const ivl *da, const ivl *db, int64_t w) {
    dyad width, t;
    dyad_init(&width);
    dyad_init(&t);
    int rc = dyad_copy(&r->hi, dmax(&fa->hi, &fb->hi));
    if (!rc && dyad_sign(&da->lo) >= 0) {
        rc = dyad_copy(&r->lo, &fa->lo); /* rising */
    } else if (!rc && dyad_sign(&db->hi) <= 0) {
        rc = dyad_copy(&r->lo, &fb->lo); /* falling */
    } else if (!rc) {
        /* a minimum may be inside: f(a) + psi(a)_lo (b - a) and f(b) - psi(b)_hi (b - a) */
        if (!(rc = dyad_neg(&t, a)) && !(rc = dyad_add_exact(&width, b, &t)) && !(rc = dyad_mul(&t, &da->lo, &width, w, 0)) &&
            !(rc = dyad_add(&r->lo, &fa->lo, &t, w, 0)) && !(rc = dyad_mul(&t, &db->hi, &width, w, 1)) && !(rc = dyad_neg(&t, &t)) &&
            !(rc = dyad_add(&t, &fb->lo, &t, w, 0)) && dyad_cmp(&t, &r->lo) > 0)
            rc = dyad_copy(&r->lo, &t);
        if (!rc && dyad_sign(&da->lo) < 0 && dyad_sign(&da->hi) > 0 && dyad_cmp(&fa->lo, &r->lo) < 0) rc = dyad_copy(&r->lo, &fa->lo);
    }
    dyad_free(&width);
    dyad_free(&t);
    return rc;
}

/* [L] = (a - 1) log x - x - log Gamma(a) at a point, from [lx] = log x and [lg] = log Gamma(a), rounded outward */
static int factor_log_at(ivl *L, const dyad *a, const dyad *x, const ivl *lx, const ivl *lg, int64_t w) {
    dyad am;
    dyad_init(&am);
    ivl c;
    ivl_init(&c);
    int rc = dyad_set_si(&am, -1, 0);
    if (!rc) rc = dyad_add_exact(&am, a, &am);
    if (!rc) rc = ivl_point(&c, &am);
    if (!rc) rc = ivl_mul(L, &c, lx, w);
    if (!rc) rc = ivl_point(&c, x);
    if (!rc) rc = ivl_sub(L, L, &c, w);
    if (!rc) rc = ivl_sub(L, L, lg, w);
    dyad_free(&am);
    ivl_free(&c);
    return rc;
}

/* The interval L of (a - 1) log x - x - log Gamma(a) over the box [a0, a1] x [x0, x1] (0 < a0 <= a1, 0 < x0 <= x1),
   rounded outward (proofs/regularized_gamma.md, The backward). At a point, from its terms. Over a box, the terms'
   intervals joined (which lose L's dependency on a and x), cut to a second enclosure. Its lower end is the least of
   L's four corner values: L is concave in a (L_aa = -psi_1(a) < 0), so over the box its least value is on a side
   a = a0 or a = a1, and along such a side it is concave in x for a >= 1 (L_xx = -(a - 1) / x**2) and falls in x for
   a < 1 (L_x = (a - 1) / x - 1 < 0), so its least value there is at an end. Its upper end is from L's partials
   L_x and L_a = log x - psi(a): where each keeps one sign over the box (L_x >= 0 where x1 <= a0 - 1 and <= 0 where
   x0 >= a1 - 1; L_a >= 0 where log x0 >= psi(a1) and <= 0 where log x1 <= psi(a0), as psi rises), L's value at the
   corner those signs pick; elsewhere the mean-value form L(c) + (max |L_a| (a1 - a0) + max |L_x| (x1 - x0)) / 2 at
   the box's center c, with L_a in [log x0 - psi(a1), log x1 - psi(a0)] and L_x in [a0 - 1, a1 - 1] / [x0, x1] - 1. */
static int igamma_factor_log(ivl *L, const dyad *a0, const dyad *a1, const dyad *x0, const dyad *x1, int64_t w) {
    ivl lx0, lx1, lg0, lg1, ps0, ps1, lg, am, xs, T, ga, gx;
    ivl *is[] = {&lx0, &lx1, &lg0, &lg1, &ps0, &ps1, &lg, &am, &xs, &T, &ga, &gx};
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_init(is[i]);
    dyad m1, ca, cx, ha, hx, e, t;
    dyad *ds[] = {&m1, &ca, &cx, &ha, &hx, &e, &t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int pa = !dyad_cmp(a0, a1), px = !dyad_cmp(x0, x1), sa = 0, sx = 0;
    int rc = dyad_set_si(&m1, -1, 0);
    if (!rc) rc = log_ivl(&lx0, x0, w);
    if (!rc) rc = lgamma_bounds(&lg0.lo, &lg0.hi, a0, w);
    if (!rc && pa && px) {
        rc = factor_log_at(L, a0, x0, &lx0, &lg0, w);
        goto out;
    }
    if (!rc) rc = px ? ivl_copy(&lx1, &lx0) : log_ivl(&lx1, x1, w);
    if (!rc) rc = pa ? ivl_copy(&lg1, &lg0) : lgamma_bounds(&lg1.lo, &lg1.hi, a1, w);
    if (!rc) rc = psi_bounds(&ps0.lo, &ps0.hi, 0, a0, w);
    if (!rc) rc = pa ? ivl_copy(&ps1, &ps0) : psi_bounds(&ps1.lo, &ps1.hi, 0, a1, w);
    /* the terms' intervals */
    if (!rc) rc = dyad_add_exact(&am.lo, a0, &m1);
    if (!rc) rc = dyad_add_exact(&am.hi, a1, &m1);
    if (!rc && !(rc = dyad_copy(&T.lo, &lx0.lo))) rc = dyad_copy(&T.hi, &lx1.hi);
    if (!rc) rc = ivl_mul(L, &am, &T, w);
    if (!rc && !(rc = dyad_copy(&xs.lo, x0))) rc = dyad_copy(&xs.hi, x1);
    if (!rc) rc = ivl_sub(L, L, &xs, w);
    if (!rc) rc = lgamma_over(&lg, a0, a1, &lg0, &lg1, &ps0, &ps1, w);
    if (!rc) rc = ivl_sub(L, L, &lg, w);
    /* the least value at a corner (a point side's corners once) */
    for (int i = 0; !rc && i < 2 - pa; i++)
        for (int j = 0; !rc && j < 2 - px; j++)
            if (!(rc = factor_log_at(&ga, i ? a1 : a0, j ? x1 : x0, j ? &lx1 : &lx0, i ? &lg1 : &lg0, w)) && (!(i || j) || dyad_cmp(&ga.lo, &T.lo) < 0))
                rc = dyad_copy(&T.lo, &ga.lo);
    if (rc) goto out;
    /* the partials' signs */
    if (dyad_cmp(x1, &am.lo) <= 0) sx = 1;
    else if (dyad_cmp(x0, &am.hi) >= 0) sx = -1;
    if (dyad_cmp(&lx0.lo, &ps1.hi) >= 0) sa = 1;
    else if (dyad_cmp(&lx1.hi, &ps0.lo) <= 0) sa = -1;
    if (sx && sa) {
        /* the greatest value at the corner both signs point to */
        int ah = sa > 0, xh = sx > 0;
        if (!(rc = factor_log_at(&ga, ah ? a1 : a0, xh ? x1 : x0, xh ? &lx1 : &lx0, ah ? &lg1 : &lg0, w))) rc = dyad_copy(&T.hi, &ga.hi);
    } else {
        /* L_a's and L_x's ranges over the box, and e = max |L_a| (a1 - a0) / 2 + max |L_x| (x1 - x0) / 2 */
        if (!(rc = sub_dir(&ga.lo, &lx0.lo, &ps1.hi, w, 0)) && !(rc = sub_dir(&ga.hi, &lx1.hi, &ps0.lo, w, 1)) && !(rc = ivl_div(&gx, &am, &xs, w)) &&
            !(rc = dyad_add(&gx.lo, &gx.lo, &m1, w, 0)) && !(rc = dyad_add(&gx.hi, &gx.hi, &m1, w, 1)) && !(rc = dyad_neg(&t, a0)) &&
            !(rc = dyad_add_exact(&ha, a1, &t)) && !(rc = dyad_shift(&ha, -1)) && !(rc = dyad_neg(&t, x0)) && !(rc = dyad_add_exact(&hx, x1, &t)) &&
            !(rc = dyad_shift(&hx, -1)) && !(rc = ends_magnitude(&t, &ga.lo, &ga.hi)) && !(rc = dyad_mul(&e, &t, &ha, w, 1)) &&
            !(rc = ends_magnitude(&t, &gx.lo, &gx.hi)) && !(rc = dyad_mul(&t, &t, &hx, w, 1)))
            rc = dyad_add(&e, &e, &t, w, 1);
        /* L(c) at the center (exact), reusing a point side's logarithms */
        if (!rc && !(rc = dyad_add_exact(&ca, a0, a1)) && !(rc = dyad_shift(&ca, -1)) && !(rc = dyad_add_exact(&cx, x0, x1)))
            rc = dyad_shift(&cx, -1);
        if (!rc && !px) rc = log_ivl(&lx1, &cx, w);
        if (!rc && !pa) rc = lgamma_bounds(&lg1.lo, &lg1.hi, &ca, w);
        if (!rc && !(rc = factor_log_at(&ga, &ca, &cx, &lx1, &lg1, w))) rc = dyad_add(&T.hi, &ga.hi, &e, w, 1);
    }
    /* the tighter of the two at each end */
    if (!rc && dyad_cmp(&T.lo, &L->lo) > 0) rc = dyad_copy(&L->lo, &T.lo);
    if (!rc && dyad_cmp(&T.hi, &L->hi) < 0) rc = dyad_copy(&L->hi, &T.hi);
out:
    for (size_t i = 0; i < sizeof is / sizeof *is; i++) ivl_free(is[i]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* |D| over a > 0, x > 0 boxes [a0, a1] x [x0, x1]: exp of L = (a - 1) log x - x - log Gamma(a) over them, rounded
   outward (proofs/regularized_gamma.md, The backward). L's terms, (a - 1) log x, x, and log Gamma(a), are below
   2**(t + b + 1) in magnitude for t = max(top_bit(a1), top_bit(x1)) > 0 and b the bit length of t
   (a, x < 2**(t + 1), and log a, log x < (t + 1) log 2 < 2**b), so at a point (the box's corners and center
   included), where they cancel to L, w + d bits with d = max(0, t + b + 8 - w / 2) leave L about w / 2 bits after
   the point, 32 past every format's precision, as w is twice the widest one's plus 64. L's interval is
   igamma_factor_log's, its upper end cut to what L reaches: for a >= 1, D <= 1 (L <= 0), as D is the Gamma(a)
   density, largest at x = a - 1, where with z = a - 1 > 0 it is z**z e**(-z) / Gamma(z + 1) < 1 (below
   1 / sqrt(2 pi z) by Gamma(z + 1) > sqrt(2 pi z) (z / e)**z, DLMF 5.6.1, for z >= 1 / (2 pi); below
   e**(z (log z - 1 + gamma)) < 1 by log Gamma(1 + z) >= -gamma z, its tangent at 0, for z < 1 / (2 pi)), and
   e**(-x) < 1 at a = 1. As 1 / sqrt(2 pi z) falls in z, over a box with 2 pi (a0 - 1) > 1 (checked with pi's and
   the logarithm's lower ends) the cap is -log(2 pi (a0 - 1)) / 2, rounded up, below 0. For a <= 1, (a - 1) log x
   stays within |log x0|, so the box's part in a <= 1 is bounded by its own interval. Without the cap the terms'
   intervals pair a1 with log x1 and -x0, an exponent past every dyad's for boxes near 1e26. Below -2**40 the
   exponential is clamped: 0 below, e**(-2**40) above. */
static int igamma_factor_range(dyad *lo, dyad *hi, const dyad *a0, const dyad *a1, const dyad *x0, const dyad *x1, int64_t w) {
    ivl L, part;
    ivl_init(&L);
    ivl_init(&part);
    dyad one, cap, pl, ph;
    dyad *ds[] = {&one, &cap, &pl, &ph};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int64_t t = top_bit(a1) > top_bit(x1) ? top_bit(a1) : top_bit(x1), d = t + 8 - w / 2;
    for (int64_t b = t; b > 0; b >>= 1) d++;
    if (t > 0 && d > 0) w += d;
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = igamma_factor_log(&L, a0, a1, x0, x1, w);
    if (!rc && dyad_cmp(a1, &one) > 0) {
        /* the cap: 0 for the part in a >= 1, joined with the part in a <= 1's own upper end */
        rc = dyad_set_si(&cap, 0, 0);
        if (!rc && dyad_cmp(a0, &one) < 0 && !(rc = igamma_factor_log(&part, a0, &one, x0, x1, w)) && dyad_sign(&part.hi) > 0)
            rc = dyad_copy(&cap, &part.hi);
        /* for a0 > 1 over a box (at a point L is already that close): pl <= log(2 pi (a0 - 1)), and the cap -pl / 2
           where that is positive */
        if (!rc && dyad_cmp(a0, &one) > 0 && (dyad_cmp(a0, a1) || dyad_cmp(x0, x1)) && !(rc = pi_bounds(&pl, &ph, w)) &&
            !(rc = dyad_neg(&ph, &one)) && !(rc = dyad_add_exact(&ph, a0, &ph)) && !(rc = dyad_mul(&pl, &pl, &ph, w, 0)) &&
            !(rc = dyad_shift(&pl, 1)) && !(rc = log_end(&pl, &pl, w, 0)) && dyad_sign(&pl) > 0 && !(rc = dyad_neg(&cap, &pl)))
            rc = dyad_shift(&cap, -1);
        if (!rc && dyad_cmp(&L.hi, &cap) > 0) rc = dyad_copy(&L.hi, &cap);
    }
    if (!rc) rc = exp_clamped(lo, &L.lo, w, 0);
    if (!rc) rc = exp_clamped(hi, &L.hi, w, 1);
    ivl_free(&L);
    ivl_free(&part);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* The signed range [d] of the derivative fn over a box [a0, a1] x [x0, x1] (a point where they are equal), rounded
   outward at w bits; *none where it is not bounded here, *nan where it may be NaN, *nan_only where it is NaN alone (d
   unset). P's and Q's in a > 0, x > 0, through D's logarithm, positive (negated for Q). pow's with a0 > 0 (a the base,
   x the exponent): y x**(y - 1) as [x] times the corners of a**(y - 1), and x**y log x as the corners of a**y times
   [log a0, log a1] (pow is monotone in each operand there). pow's with a0 <= 0: y x**(y - 1) at a fixed y as 0 at
   y = 0 and elsewhere y times pow_base_range's at y - 1; x**y log x NaN alone over a box below 0 (log x), and over one
   reaching 0 at a fixed y > 0, where y log a1 <= -1, as [a1**y log a1, 0] (it falls from 0 at x = 0 to x = a1 there),
   and elsewhere as [-1 / (e y), max(0, a1**y log a1)] (its least value, at x = e**(-1 / y)), with NaN where a0 < 0. */
static int factor_box(ivl *d, int *none, int *nan, int *nan_only, int fn, const dyad *a0, const dyad *a1, const dyad *x0, const dyad *x1, int64_t w,
                      int64_t cap) {
    ivl p, f;
    ivl_init(&p);
    ivl_init(&f);
    dyad y0, y1;
    dyad_init(&y0);
    dyad_init(&y1);
    int rc = 0, unb = 0;
    *none = 0;
    *nan = 0;
    *nan_only = 0;
    if (fn == FN_DIGP || fn == FN_DIGQ) {
        if (dyad_sign(a0) <= 0 || dyad_sign(x0) <= 0) {
            *none = 1;
        } else if (!(rc = igamma_factor_range(&d->lo, &d->hi, a0, a1, x0, x1, w)) && fn == FN_DIGQ && !(rc = dyad_neg(&y0, &d->lo)) &&
                   !(rc = dyad_neg(&d->lo, &d->hi))) {
            rc = dyad_copy(&d->hi, &y0);
        }
    } else if (fn == FN_DPOWY && dyad_sign(a1) < 0) {
        *nan_only = 1;
    } else if (dyad_sign(a0) <= 0) {
        dyad m1;
        dyad_init(&m1);
        *none = dyad_cmp(x0, x1) || (fn == FN_DPOWY && dyad_sign(x0) <= 0);
        if (!*none && fn == FN_DPOWX && !x0->m.n) {
            /* +0 at y = 0 */
            if (!(rc = dyad_set_si(&d->lo, 0, 0))) rc = dyad_set_si(&d->hi, 0, 0);
        } else if (!*none && !(rc = dyad_set_si(&m1, -1, 0)) && !(rc = dyad_add_exact(&y0, x0, &m1)) && fn == FN_DPOWX) {
            /* y x**(y - 1) */
            if (!(rc = pow_base_range(&p, none, nan, nan_only, a0, a1, &y0, w, cap)) && !*none && !*nan_only && !(rc = ivl_point(&f, x0)))
                rc = ivl_mul(d, &f, &p, w);
        } else if (!*none && !rc) {
            /* x**y log x: 0 at x = 0 and NaN below it; on (0, a1], where y log a1 <= -1 (by log a1's upper end), it
               falls from 0 to a1**y log a1, below which a1**y's upper end times log a1's lower end lies; elsewhere it
               falls to its least value -1 / (e y), at x = e**(-1 / y), and rises after it, past 0 from x = 1, to
               a1**y log a1, which a1**y's upper end times log a1's upper end bounds where that is above 0 */
            *nan = dyad_sign(a0) < 0;
            if (!(rc = dyad_set_si(&d->lo, 0, 0)) && !(rc = dyad_set_si(&d->hi, 0, 0)) && dyad_sign(a1) > 0 && !(rc = log_end(&f.hi, a1, w, 1)) &&
                !(rc = dyad_mul(&y1, &f.hi, x0, w, 1)) && !(rc = dyad_neg(&m1, &m1)) && !(rc = dyad_add(&y1, &y1, &m1, w, 1)) &&
                !(rc = binary_point(&p.lo, &p.hi, &unb, FN_POW, a1, x0, w, cap)) && !unb) {
                if (dyad_sign(&y1) <= 0) {
                    if (!(rc = log_end(&f.lo, a1, w, 0))) rc = dyad_mul(&d->lo, &p.hi, &f.lo, w, 0);
                } else if (!(rc = dyad_set_si(&y1, -1, 0)) && !(rc = exp_clamped(&y0, &y1, w, 1)) && !(rc = dyad_div(&y0, &y0, x0, w, 1)) &&
                           !(rc = dyad_neg(&d->lo, &y0)) && dyad_sign(&f.hi) > 0) {
                    rc = dyad_mul(&d->hi, &p.hi, &f.hi, w, 1);
                }
            }
        }
        dyad_free(&m1);
    } else if (fn == FN_DPOWX) {
        dyad m1;
        dyad_init(&m1);
        if (!(rc = dyad_set_si(&m1, -1, 0)) && !(rc = dyad_add_exact(&y0, x0, &m1)) && !(rc = dyad_add_exact(&y1, x1, &m1)) &&
            !(rc = corner_range(&p, &unb, FN_POW, a0, a1, &y0, &y1, w, cap)) && !unb && !(rc = dyad_copy(&f.lo, x0)) && !(rc = dyad_copy(&f.hi, x1)))
            rc = ivl_mul(d, &f, &p, w);
        dyad_free(&m1);
    } else if (!(rc = corner_range(&p, &unb, FN_POW, a0, a1, x0, x1, w, cap)) && !unb && !(rc = log_end(&f.lo, a0, w, 0)) &&
               !(rc = log_end(&f.hi, a1, w, 1))) {
        rc = ivl_mul(d, &p, &f, w);
    }
    if (unb) *none = 1;
    ivl_free(&p);
    ivl_free(&f);
    dyad_free(&y0);
    dyad_free(&y1);
    return rc;
}

/* *m = max(*m, |log x|'s upper end) for a dyadic x > 0 */
static int log_reach(dyad *m, const dyad *x, int64_t w) {
    dyad t;
    dyad_init(&t);
    int rc = 0;
    for (int up = 0; !rc && up < 2; up++)
        if (!(rc = log_end(&t, x, w, up)) && !(rc = dyad_abs(&t, &t)) && dyad_cmp(&t, m) > 0) rc = dyad_copy(m, &t);
    dyad_free(&t);
    return rc;
}

/* *e >= |r L - x**y log x| for x where x**y <= h and |log x| <= l: r (x**y's library value, lib, rounded to the
   operands' format, half_mid) within er of x**y and L (log x's, log_lib, rounded to that format) within el of log x give
   r L - x**y log x = er' log x + el' x**y + er' el' with |er'| <= er and |el'| <= el, so er l + el h + er el */
static int formula_error(dyad *e, int *unb, const dyad *h, const dyad *l, const round_bound *lib, const round_bound *log_lib, const round_bound *half_mid,
                         int64_t w) {
    dyad zero, er, el, t, u;
    dyad *ds[] = {&zero, &er, &el, &t, &u};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = dyad_set_si(&zero, 0, 0);
    const dyad *mags[2] = {h, l};
    const round_bound *libs[2] = {lib, log_lib};
    dyad *errs[2] = {&er, &el};
    for (int s = 0; !rc && s < 2; s++)
        if (!(rc = lean_error(errs[s], &zero, mags[s], libs[s], unb)) && !(rc = dyad_add(&t, mags[s], errs[s], w, 1)) &&
            !(rc = lean_error(&u, &zero, &t, half_mid, unb)))
            rc = dyad_add(errs[s], errs[s], &u, w, 1);
    if (!rc && !(rc = dyad_mul(e, &er, l, w, 1)) && !(rc = dyad_mul(&t, &el, h, w, 1)) && !(rc = dyad_add(e, e, &t, w, 1)) &&
        !(rc = dyad_mul(&t, &er, &el, w, 1)))
        rc = dyad_add(e, e, &t, w, 1);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* PyTorch's formula for pow's gradient in y, fl(g fl(r log x)) with r = x**y by its model and log x by log's
   (proofs/pow.md, `formula`), over a base box [a0, a1] reaching 0 at a fixed y > 0, or at a point a0 = a1 > 0 with
   y > 0, with g in [g0, g1]: the range before the final rounding, in q. Each x > 0 the box holds is a value of x's
   format, at least its least positive value 2**emin, so r log x is within E of D = x**y log x (formula_error: on x <= 1
   with x**y <= 1 and |log x| at most |log 2**emin|, and on 1 <= x <= a1 with x**y <= a1**y and |log x| <= log a1; at a
   point, with x**y's and |log x|'s upper ends), and D's range is factor_box's: [D] widened by E, rounded in the compute
   format and the operands' format, times [g], then rounded in the compute format, each rounding at each end's own binade
   (lean_or_left_each). *none where there is no bound here; *nan where it may be NaN: x < 0, or with flush a subnormal x
   read as 0 (log 0 times 0): in a box, and at a point below read_emin, x's flush threshold. */
static int formula_range(ivl *q, int *none, int *nan, const dyad *a0, const dyad *a1, const dyad *y, const dyad *g0, const dyad *g1, int64_t emin,
                         int64_t read_emin, const round_bound *lib, const round_bound *log_lib, const round_bound *half, const round_bound *half_mid,
                         int flush, int64_t w, int64_t cap) {
    ivl d;
    ivl_init(&d);
    dyad one, h, l, e, t;
    dyad *ds[] = {&one, &h, &l, &e, &t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int unb = 0, nan_only, rc = factor_box(&d, none, nan, &nan_only, FN_DPOWY, a0, a1, y, y, w, cap);
    if (!rc && !*none && dyad_sign(a0) > 0) {
        /* a point: E at x**y's and |log x|'s upper ends */
        if (flush && flush_below(top_bit(a0), read_emin)) *nan = 1;
        if ((rc = dyad_set_si(&l, 0, 0)) || (rc = log_reach(&l, a0, w)) || (rc = binary_point(&t, &h, &unb, FN_POW, a0, y, w, cap)) || unb ||
            (rc = formula_error(&e, &unb, &h, &l, lib, log_lib, half_mid, w)))
            goto done;
        if ((rc = dyad_neg(&t, &e)) || (rc = dyad_add(&d.lo, &d.lo, &t, w, 0)) || (rc = dyad_add(&d.hi, &d.hi, &e, w, 1)) ||
            (rc = lean_or_left_each(&d, half, w, &unb)) || (rc = lean_or_left_each(&d, half_mid, w, &unb)))
            goto done;
    } else if (!rc && !*none && dyad_sign(a1) > 0) {
        if (flush) *nan = 1;
        int above = 0;
        if ((rc = dyad_set_si(&one, 1, 0)) || (rc = dyad_set_si(&l, 0, 0)) || (rc = dyad_set_si(&t, 1, emin)) || (rc = log_reach(&l, &t, w))) goto done;
        if (dyad_cmp(a1, &one) > 0) {
            /* x <= 1, then 1 <= x <= a1 */
            above = 1;
            if ((rc = formula_error(&e, &unb, &one, &l, lib, log_lib, half_mid, w)) || (rc = dyad_set_si(&l, 0, 0))) goto done;
        }
        if ((rc = log_reach(&l, a1, w)) || (rc = binary_point(&t, &h, &unb, FN_POW, a1, y, w, cap)) || unb ||
            (rc = formula_error(above ? &t : &e, &unb, &h, &l, lib, log_lib, half_mid, w)))
            goto done;
        if (above && dyad_cmp(&t, &e) > 0 && (rc = dyad_copy(&e, &t))) goto done;
        if ((rc = dyad_neg(&t, &e)) || (rc = dyad_add(&d.lo, &d.lo, &t, w, 0)) || (rc = dyad_add(&d.hi, &d.hi, &e, w, 1)) ||
            (rc = lean_or_left_each(&d, half, w, &unb)) || (rc = lean_or_left_each(&d, half_mid, w, &unb)))
            goto done;
    }
    if (!rc && !*none && !unb) {
        /* times [g], rounded in the compute format */
        ivl gi;
        ivl_init(&gi);
        if (!(rc = dyad_copy(&gi.lo, g0)) && !(rc = dyad_copy(&gi.hi, g1)) && !(rc = ivl_mul(q, &gi, &d, w))) rc = lean_or_left_each(q, half, w, &unb);
        ivl_free(&gi);
    }
done:
    if (unb) *none = 1;
    ivl_free(&d);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* The bounds of a two-operand function's default gradient, fl(g D) (proofs/regularized_gamma.md and proofs/pow.md, The
   backward), for the derivative fn: P's or Q's in x, or pow's in x or in y. D the derivative as one library function
   within ulps of its exact value in the compute format with no exponent limit, then the product rounded to the compute
   format and the final rounding to out, each rounding monotone and so taken at each end's own binade (D's least value
   over a box may lie far below its largest). Points: D's enclosure (P's and Q's through their range in a > 0, x > 0); boxes
   of a, x, and g where D's range is bounded (factor_box); elsewhere, or where a stored value may not be finite, no
   bound. Where a and x are values, special values are the reference's. With formula (FN_DPOWY only), PyTorch's formula
   fl(g fl(r log x)) instead, with log x's library value within log_num / log_den ulps and r, log x, and r log x rounded
   to the operands' format mid, at a base box reaching 0 with a fixed y > 0 and at a point x > 0 with y > 0
   (formula_range); elsewhere the flags are FLAG_ANY alone, which marks no bound here. */
int binary_gradient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, const partfmt *pg,
                           const unsigned char *g, int g_big, const unsigned char *rg, int rg_big, const unsigned char *mg, const partfmt *pa,
                           const unsigned char *a, int a_big, const unsigned char *ra, int ra_big, const unsigned char *ma, const partfmt *px,
                           const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                           const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64,
                           size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w, int64_t cap, int formula, int64_t log_num,
                           int64_t log_den, const floatfmt *mid, size_t *at) {
    candidates *c = malloc(sizeof *c);
    if (!c) return EXACTREF_NOMEM;
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_init(&c->nums[i]);
        big_init(&c->dens[i]);
    }
    value va, vx, vg, rada, radx, radg, special;
    value *vals[] = {&va, &vx, &vg, &rada, &radx, &radg, &special};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    bigint ref, tol, low, high, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &num, &den};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    dyad al, ah, xl, xh, gl, gh, dl, dh, widen, t, prods[4], minus;
    dyad *dyads[] = {&al, &ah, &xl, &xh, &gl, &gh, &dl, &dh, &widen, &t, &prods[0], &prods[1], &prods[2], &prods[3], &minus};
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_init(dyads[s]);
    consts k;
    ivl q;
    ivl_init(&q);
    round_bound lib, half, log_lib, half_mid, unused;
    lean_init(&lib);
    lean_init(&half);
    lean_init(&log_lib);
    lean_init(&half_mid);
    lean_init(&unused);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    fval v;
    v.cap = cap;
    int64_t pc = compute->man_bits + 1;
    int rc = library_boundaries(&lib, &half, compute, flush, ulps_num, ulps_den);
    if (!rc && formula) rc = library_boundaries(&log_lib, &unused, compute, flush, log_num, log_den);
    if (!rc && formula) rc = library_boundaries(&unused, &half_mid, mid, flush, 1, 2);
    if (!rc) rc = consts_init(&k);
    if (!rc && !(rc = dyad_ratio(&widen, ulps_num, ulps_den, w, 1))) rc = dyad_shift(&widen, 1 - pc);
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t el = i - i0;
        int found = 0, ua, ux, ug, pa_possible, px_possible, pg_possible;
        *at = i;
        if ((rc = part_read(&va, pa, a, i, a_big)) || (rc = part_read(&vx, px, x, i, x_big)) || (rc = part_read(&vg, pg, g, i, g_big)) ||
            (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = stored_radius(&rada, &ua, &pa_possible, &va, ra, ra_big, ma, i, &f64p, part_flush_emin(pa, compute->emin), flush)) ||
            (rc = stored_radius(&radx, &ux, &px_possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, compute->emin), flush)) ||
            (rc = stored_radius(&radg, &ug, &pg_possible, &vg, rg, rg_big, mg, i, &f64p, part_flush_emin(pg, compute->emin), flush)))
            break;
        int uncertain = rada.v.m.n || radx.v.m.n || radg.v.m.n || pa_possible || px_possible || pg_possible;
        int finite = va.kind == VALUE_FINITE && vx.kind == VALUE_FINITE && vg.kind == VALUE_FINITE;
        int none = 0, nan = 0, nan_only = 0;
        if (formula) {
            /* the formula at a base box reaching 0 with a fixed y > 0, and at a point x > 0 of a float format with y > 0
               (with flush, y and g read as themselves); elsewhere FLAG_ANY alone */
            int applies = 0;
            int64_t read_x = part_flush_emin(pa, compute->emin);
            if (!ua && !ux && !ug && finite && !pa_possible && !px_possible && !pg_possible) {
                const value *vs[3] = {&va, &vx, &vg}, *rs[3] = {&rada, &radx, &radg};
                dyad *los[3] = {&al, &xl, &gl}, *his[3] = {&ah, &xh, &gh};
                for (int s = 0; !rc && s < 3; s++)
                    if (!(rc = dyad_neg(&minus, &rs[s]->v)) && !(rc = dyad_add_exact(los[s], &vs[s]->v, &minus))) rc = dyad_add_exact(his[s], &vs[s]->v, &rs[s]->v);
                if (rc) break;
                if (uncertain) {
                    applies = dyad_sign(&al) <= 0 && dyad_sign(&ah) >= 0 && !dyad_cmp(&xl, &xh) && dyad_sign(&xl) > 0;
                } else {
                    int read = !flush || (!flush_below(top_bit(&xl), part_flush_emin(px, compute->emin)) &&
                                          (!gl.m.n || !flush_below(top_bit(&gl), part_flush_emin(pg, compute->emin))));
                    applies = !pa->is_int && dyad_sign(&al) > 0 && dyad_sign(&xl) > 0 && read;
                }
            }
            if (applies && (rc = formula_range(&q, &none, &nan, &al, &ah, &xl, &gl, &gh, pa->f.emin - pa->f.man_bits, read_x, &lib, &log_lib, &half,
                                               &half_mid, flush, w, cap)))
                break;
            if (!applies || none) {
                /* the mark alone: the caller keeps the chain's bounds here */
                memset(tols + el * 8, 0, 8);
                memset(lows + el * size, 0, size);
                memset(highs + el * size, 0, size);
                flags[el] = FLAG_ANY;
                continue;
            }
            rc = final_bounds_each(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, nan ? FLAG_NAN : 0);
            goto store;
        }
        if (ua || ux || ug || (uncertain && (!finite || pa_possible || px_possible || pg_possible))) {
            none = 1;
        } else {
            /* a's and x's special cases and values outside a > 0, x > 0, at a point */
            int to_enclose = 0;
            if (!uncertain) {
                to_enclose = binary_at(&special, &v, &k, &va, &vx, fn, &rc);
                if (rc) break;
            }
            if (!uncertain && (!to_enclose || !vg.v.m.n || vg.kind != VALUE_FINITE)) {
                /* the reference's special value or zero, by IEEE's rules on exact values */
                to_enclose = gradient_at(&special, &v, &t, to_enclose, &vg);
                if (to_enclose < 0) {
                    rc = EXACTREF_NOMEM;
                    break;
                }
                if (!to_enclose) {
                    c->n = 0;
                    if ((rc = quotient_add_special(c, special.kind, special.neg, &num, &den))) break;
                    rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, c->n, c->kinds, c->negs, c->nums, c->dens,
                                          &ref);
                    goto store;
                }
            }
            /* the boxes (points where the radii are 0) */
            const value *vs[3] = {&va, &vx, &vg}, *rs[3] = {&rada, &radx, &radg};
            dyad *los[3] = {&al, &xl, &gl}, *his[3] = {&ah, &xh, &gh};
            for (int s = 0; !rc && s < 3; s++)
                if (!(rc = dyad_neg(&minus, &rs[s]->v)) && !(rc = dyad_add_exact(los[s], &vs[s]->v, &minus))) rc = dyad_add_exact(his[s], &vs[s]->v, &rs[s]->v);
            if (rc) break;
            /* D's signed range [dl, dh] */
            int igamma = fn == FN_DIGP || fn == FN_DIGQ;
            if (!uncertain && to_enclose && (!igamma || v.fn == FN_EXACT || dyad_sign(&al) <= 0 || dyad_sign(&xl) <= 0)) {
                /* at a point: D's enclosure refined until it has a sign (P's and Q's in a > 0, x > 0 through factor_box) */
                int ok = 0;
                for (int64_t pp = w; !rc && !ok && pp <= cap; pp *= 2) rc = enclose(&dl, &dh, &ok, &v, pp);
                if (rc) break;
                if (!ok) {
                    rc = EXACTREF_UNDECIDED;
                    break;
                }
                if (v.neg && ((rc = dyad_neg(&t, &dl)) || (rc = dyad_neg(&dl, &dh)) || (rc = dyad_copy(&dh, &t)))) break;
            } else {
                ivl dr;
                ivl_init(&dr);
                if (!(rc = factor_box(&dr, &none, &nan, &nan_only, fn, &al, &ah, &xl, &xh, w, cap)) && !none && !nan_only && !(rc = dyad_copy(&dl, &dr.lo)))
                    rc = dyad_copy(&dh, &dr.hi);
                ivl_free(&dr);
                if (rc) break;
            }
            if (nan_only) {
                /* g times NaN */
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_NAN);
                goto store;
            }
            if (!none) {
                /* D widened by c ulps outward, no exponent limit, without crossing 0 */
                int pos = dyad_sign(&dl) >= 0, negv = dyad_sign(&dh) <= 0;
                if ((rc = dyad_abs(&t, &dl)) || (rc = dyad_mul(&t, &t, &widen, w, 1)) || (rc = dyad_neg(&t, &t)) || (rc = dyad_add(&dl, &dl, &t, w, 0)) ||
                    (rc = dyad_abs(&t, &dh)) || (rc = dyad_mul(&t, &t, &widen, w, 1)) || (rc = dyad_add(&dh, &dh, &t, w, 1)))
                    break;
                if (pos && dyad_sign(&dl) < 0 && (rc = dyad_set_si(&dl, 0, 0))) break;
                if (negv && dyad_sign(&dh) > 0 && (rc = dyad_set_si(&dh, 0, 0))) break;
                const dyad *ga[2] = {&gl, &gh}, *da[2] = {&dl, &dh};
                for (int s = 0; !rc && s < 4; s++) rc = dyad_mul(&prods[s], ga[s >> 1], da[s & 1], w, 0);
                if (rc || (rc = dyad_copy(&q.lo, &prods[0]))) break;
                for (int s = 1; s < 4; s++)
                    if (dyad_cmp(&prods[s], &q.lo) < 0 && (rc = dyad_copy(&q.lo, &prods[s]))) break;
                for (int s = 0; !rc && s < 4; s++) rc = dyad_mul(&prods[s], ga[s >> 1], da[s & 1], w, 1);
                if (rc || (rc = dyad_copy(&q.hi, &prods[0]))) break;
                for (int s = 1; s < 4; s++)
                    if (dyad_cmp(&prods[s], &q.hi) > 0 && (rc = dyad_copy(&q.hi, &prods[s]))) break;
                if (rc) break;
                /* the product's rounding in the compute format, then the final rounding: each monotone, so each end at its own
                   binade, where D's least value may lie far below its largest */
                int unb = 0;
                if ((rc = lean_or_left_each(&q, &half, w, &unb))) break;
                if (unb) none = 1;
            }
        }
        rc = none ? final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY)
                  : final_bounds_each(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, nan ? FLAG_NAN : 0);
    store:
        if (rc) break;
        bytes_store(tols + el * 8, 8, &tol);
        bytes_store(lows + el * size, size, &low);
        bytes_store(highs + el * size, size, &high);
        flags[el] = (unsigned char)found;
    }
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_free(&c->nums[i]);
        big_free(&c->dens[i]);
    }
    free(c);
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    for (size_t s = 0; s < sizeof dyads / sizeof *dyads; s++) dyad_free(dyads[s]);
    consts_free(&k);
    ivl_free(&q);
    lean_free(&lib);
    lean_free(&half);
    lean_free(&log_lib);
    lean_free(&half_mid);
    lean_free(&unused);
    return rc;
}

/* The default gradient's normal answer: D rounded once at the compute format's precision in a format of 20 exponent bits,
   then g D rounded in the compute format, then to out */
int binary_gradient_normal(unsigned char *enc, int fn, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *pa, const unsigned char *a,
                           int a_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute, int flush,
                           const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    value va, vx, vg, r, d;
    value *vals[] = {&va, &vx, &vg, &r, &d};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    dyad pt, scale, prod;
    dyad_init(&pt);
    dyad_init(&scale);
    dyad_init(&prod);
    bigint bits;
    big_init(&bits);
    consts k;
    floatfmt wide;
    fval v;
    v.cap = cap;
    int exact, rc = floatfmt_set(&wide, 20, compute->man_bits, SPECIAL_IEEE, NULL, 0);
    if (!rc) rc = consts_init(&k);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&va, pa, a, i, a_big)) || (rc = normal_reading(&va, pa, NULL, compute, flush, &bits)) || (rc = part_read(&vx, px, x, i, x_big)) ||
            (rc = normal_reading(&vx, px, NULL, compute, flush, &bits)) || (rc = part_read(&vg, pg, g, i, g_big)) ||
            (rc = normal_reading(&vg, pg, NULL, compute, flush, &bits)))
            break;
        int to_enclose = binary_at(&r, &v, &k, &va, &vx, fn, &rc);
        if (rc) break;
        int neg = v.neg;
        int special = gradient_at(&r, &v, &scale, to_enclose, &vg);
        if (special < 0) {
            rc = EXACTREF_NOMEM;
            break;
        }
        if (!special) {
            rc = normal_special(&r, r.kind, r.neg, compute, &bits);
        } else {
            v.scale = NULL;
            v.neg = neg;
            if ((rc = fn_point(&pt, &exact, &v, compute->man_bits + 1)) || (rc = normal_round(&d, &pt, &wide, 0, &bits))) break;
            rc = normal_times(&r, &d, &vg, compute, flush, &prod, &bits);
        }
        if (rc || (rc = value_flush(&r, flush, flush_emin(out, compute->emin)))) break;
        bigint mag = big_magnitude(&r.v.m);
        if ((rc = floatfmt_encode(&bits, out, r.kind, r.neg, &mag, r.v.e, rnd, ovf))) break;
        bytes_store(enc + (i - i0) * size, size, &bits);
    }
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    dyad_free(&pt);
    dyad_free(&scale);
    dyad_free(&prod);
    big_free(&bits);
    consts_free(&k);
    return rc;
}
