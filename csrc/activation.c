/* The compositions' enclosures (proofs/gelu.md, proofs/silu.md, proofs/softplus.md): gelu (x / 2) erfc(-x / sqrt 2),
   its tanh form (x / 2)(1 + tanh(w)) with w = sqrt(2 / pi)(x + 0.044715 x**3), silu x / (1 + e**-x), softplus
   log(1 + e**t) / beta with t = beta x, and their derivatives, from Lemma D (erfc), Lemma X (exp), Lemma Y (log), and
   Lemma M (pi). Each end is rounded outward.

   activation_point encloses a value at one dyadic x != 0 for the reference: past the point where its exponential leaves
   2**+-EXACT_LIMIT a value below every format is one point beyond them (as exp's enclosure gives), and a value within
   less than any precision of a number (1, 2, or t) is enclosed by that number and the number next to it at p bits.
   activation_box encloses a derivative over an interval of x for the bounds: each factor's range by its monotonicity,
   with valid ends (0, or 2**-(2**FAR_BITS)) past that point, and the ranges combined by interval arithmetic. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"

#define FAR_BITS 21 /* e**a with |a| >= 2**21 is past 2**+-EXACT_LIMIT, and below 2**-(2**21) for a < 0 */

static int far_arg(const dyad *a) { return a->m.n && top_bit(a) >= FAR_BITS; }

/* the point beyond every format below, with the sign */
static int set_far(dyad *lo, dyad *hi, int neg) {
    int rc = dyad_set_si(lo, neg ? -1 : 1, -4 * EXACT_LIMIT);
    return rc ? rc : dyad_copy(hi, lo);
}

/* [b - 2**(top - p), b] (below) or [b, b + 2**(top - p)] (!below), top = top_bit(b): a value within less than any
   precision of b on that side */
static int next_to(dyad *lo, dyad *hi, const dyad *b, int below, int64_t p) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_set_si(&t, below ? -1 : 1, top_bit(b) - p);
    if (!rc) rc = dyad_add_exact(below ? lo : hi, b, &t);
    if (!rc) rc = dyad_copy(below ? hi : lo, b);
    dyad_free(&t);
    return rc;
}

/* r = 2**(+-(2**FAR_BITS)) */
static int far_power(dyad *r, int up_exponent) { return dyad_set_si(r, 1, up_exponent ? ((int64_t)1 << FAR_BITS) : -((int64_t)1 << FAR_BITS)); }

/* e**a rounded to the side; past 2**FAR_BITS in magnitude, below: 0 (down) or 2**-(2**21) (up); above: 2**(2**21) (down)
   and *inf (up) */
int exp_side(dyad *r, int *inf, const dyad *a, int64_t q, int up) {
    *inf = 0;
    if (!far_arg(a)) return exp_end(r, a, q, up);
    if (dyad_sign(a) < 0) return up ? far_power(r, 0) : dyad_set_si(r, 0, 0);
    if (up) {
        *inf = 1;
        return dyad_set_si(r, 0, 0);
    }
    return far_power(r, 1);
}

/* sqrt(1/2) to the side */
static int root_half(dyad *r, int64_t q, int up) {
    dyad h;
    dyad_init(&h);
    int rc = dyad_set_si(&h, 1, -1);
    if (!rc) rc = dyad_sqrt(r, &h, q, up);
    dyad_free(&h);
    return rc;
}

/* sqrt(2 / pi) and 1 / sqrt(2 pi) to the side */
static int pi_root(dyad *r, int inverse, int64_t q, int up) {
    dyad lo, hi, two, t;
    dyad *all[] = {&lo, &hi, &two, &t};
    for (size_t i = 0; i < 4; i++) dyad_init(all[i]);
    int rc = pi_bounds(&lo, &hi, q + 4);
    if (!rc) rc = dyad_set_si(&two, 2, 0);
    if (!rc && !inverse) {
        /* 2 / pi rises as pi falls */
        if (!(rc = dyad_div(&t, &two, up ? &lo : &hi, q + 4, up))) rc = dyad_sqrt(r, &t, q, up);
    } else if (!rc) {
        /* 1 / sqrt(2 pi) */
        if (!(rc = dyad_mul(&t, &two, up ? &lo : &hi, q + 4, !up)) && !(rc = dyad_sqrt(&t, &t, q + 4, !up)) && !(rc = dyad_set_si(&two, 1, 0)))
            rc = dyad_div(r, &two, &t, q, up);
    }
    for (size_t i = 0; i < 4; i++) dyad_free(all[i]);
    return rc;
}

/* C = erfc(-x / sqrt 2), rising in x, at a dyadic x to the side: 1 at 0; Lemma D at -u for u = x sqrt(1/2) rounded to
   that side, whose rounding erfc magnifies about 2 u**2 times, so u takes 2 top(x) more bits */
static int gelu_c_end(dyad *r, const dyad *x, int64_t p, int up) {
    if (!x->m.n) return dyad_set_si(r, 1, 0);
    int64_t t = top_bit(x), q = p + 16 + (t > 0 ? 2 * (t < 64 ? t : 64) : 0);
    dyad h, u, other;
    dyad_init(&h);
    dyad_init(&u);
    dyad_init(&other);
    int pos = dyad_sign(x) > 0;
    /* u to the side: x > 0 takes the root's same side, x < 0 the other */
    int rc = root_half(&h, q, pos ? up : !up);
    if (!rc) rc = dyad_mul(&u, x, &h, q, up);
    if (!rc) rc = dyad_neg(&u, &u);
    if (!rc) rc = up ? special_ends(&other, r, SP_ERFC, &u, p) : special_ends(r, &other, SP_ERFC, &u, p);
    dyad_free(&h);
    dyad_free(&u);
    dyad_free(&other);
    return rc;
}

/* w = sqrt(2 / pi)(x + k x**3), k = 0.044715, rising in x, at a dyadic x to the side */
static int gelut_w_end(dyad *r, const dyad *x, int64_t q, int up) {
    dyad s, k, x3, v;
    dyad *all[] = {&s, &k, &x3, &v};
    for (size_t i = 0; i < 4; i++) dyad_init(all[i]);
    int pos = dyad_sign(x) >= 0;
    /* x**3 has x's sign: k on the side that moves v toward the end, and s likewise by v's sign */
    int rc = dyad_ratio(&k, 44715, 1000000, q + 4, pos ? up : !up);
    if (!rc) rc = dyad_mul_exact(&x3, x, x);
    if (!rc) rc = dyad_mul_exact(&x3, &x3, x);
    if (!rc) rc = dyad_mul(&v, &k, &x3, q + 4, up);
    if (!rc) rc = dyad_add(&v, &v, x, q + 4, up);
    if (!rc) rc = pi_root(&s, 0, q + 4, pos ? up : !up);
    if (!rc) rc = dyad_mul(r, &s, &v, q, up);
    for (size_t i = 0; i < 4; i++) dyad_free(all[i]);
    return rc;
}

/* 1 + tanh(w) = 2 / (1 + e**(-2 w)), rising in w, to the side; past FAR_BITS (2 - 2**(1 - 2**21), 2) or (0, 2**(1 - 2**21)) */
static int ct_end(dyad *r, const dyad *w, int64_t q, int up) {
    dyad a, one;
    dyad_init(&a);
    dyad_init(&one);
    int inf, rc = dyad_copy(&a, w);
    if (!rc) rc = dyad_shift(&a, 1);
    if (!rc) rc = dyad_neg(&a, &a);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = exp_side(&a, &inf, &a, q, !up);
    if (!rc && inf) {
        rc = dyad_set_si(r, 0, 0); /* 2 / inf */
    } else if (!rc && !(rc = dyad_add(&a, &a, &one, q, !up)) && !(rc = dyad_set_si(&one, 2, 0))) {
        rc = dyad_div(r, &one, &a, q, up);
    }
    dyad_free(&a);
    dyad_free(&one);
    return rc;
}

/* 1 - tanh(w)**2 = 4 e / (1 + e)**2 with e = e**(-2 a), a = |w| >= 0: falls as a grows; to the side */
static int tp_end(dyad *r, const dyad *a, int64_t q, int up) {
    dyad e, s;
    dyad_init(&e);
    dyad_init(&s);
    int inf, rc = dyad_copy(&s, a);
    if (!rc) rc = dyad_shift(&s, 1);
    if (!rc) rc = dyad_neg(&s, &s);
    if (!rc) rc = exp_side(&e, &inf, &s, q, up);
    if (!rc && !(rc = dyad_set_si(&s, 1, 0)) && !(rc = dyad_add(&s, &s, &e, q, !up)) && !(rc = dyad_mul(&s, &s, &s, q, !up)) && !(rc = dyad_shift(&e, 2)))
        rc = dyad_div(r, &e, &s, q, up);
    dyad_free(&e);
    dyad_free(&s);
    return rc;
}

/* sigmoid(t) = 1 / (1 + e**-t), rising in t, to the side */
static int sig_end(dyad *r, const dyad *t, int64_t q, int up) {
    dyad e, one;
    dyad_init(&e);
    dyad_init(&one);
    int inf, rc = dyad_neg(&e, t);
    if (!rc) rc = exp_side(&e, &inf, &e, q, !up);
    if (!rc && inf) {
        rc = dyad_set_si(r, 0, 0);
    } else if (!rc && !(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_add(&e, &e, &one, q, !up))) {
        rc = dyad_div(r, &one, &e, q, up);
    }
    dyad_free(&e);
    dyad_free(&one);
    return rc;
}

/* s (1 - s) = e / (1 + e)**2 with e = e**-a, a = |x| >= 0: falls as a grows; to the side */
static int f_end(dyad *r, const dyad *a, int64_t q, int up) {
    dyad e, s;
    dyad_init(&e);
    dyad_init(&s);
    int inf, rc = dyad_neg(&s, a);
    if (!rc) rc = exp_side(&e, &inf, &s, q, up);
    if (!rc && !(rc = dyad_set_si(&s, 1, 0)) && !(rc = dyad_add(&s, &s, &e, q, !up)) && !(rc = dyad_mul(&s, &s, &s, q, !up)))
        rc = dyad_div(r, &e, &s, q, up);
    dyad_free(&e);
    dyad_free(&s);
    return rc;
}

/* phi(a) = e**(-a a / 2) / sqrt(2 pi), a >= 0: falls as a grows; to the side */
static int phi_end(dyad *r, const dyad *a, int64_t q, int up) {
    dyad e, c;
    dyad_init(&e);
    dyad_init(&c);
    int inf, rc = dyad_mul_exact(&c, a, a);
    if (!rc) rc = dyad_shift(&c, -1);
    if (!rc) rc = dyad_neg(&c, &c);
    if (!rc) rc = exp_side(&e, &inf, &c, q, up);
    if (!rc) rc = pi_root(&c, 1, q, up);
    if (!rc) rc = dyad_mul(r, &e, &c, q, up);
    dyad_free(&e);
    dyad_free(&c);
    return rc;
}

/* [lo, hi] = [al, ah] [bl, bh], each end rounded outward: the hull of the four products (lo and hi may be inputs) */
int box_product(dyad *lo, dyad *hi, const dyad *al, const dyad *ah, const dyad *bl, const dyad *bh, int64_t q) {
    const dyad *a[2] = {al, ah}, *b[2] = {bl, bh};
    dyad t, ends[2];
    dyad_init(&t);
    dyad_init(&ends[0]);
    dyad_init(&ends[1]);
    int rc = 0;
    for (int up = 0; !rc && up < 2; up++) {
        dyad *r = &ends[up];
        for (int s = 0; !rc && s < 4; s++) {
            if ((rc = dyad_mul(&t, a[s >> 1], b[s & 1], q, up))) break;
            if (!s || (up ? dyad_cmp(&t, r) > 0 : dyad_cmp(&t, r) < 0)) rc = dyad_copy(r, &t);
        }
    }
    if (!rc && !(rc = dyad_copy(lo, &ends[0]))) rc = dyad_copy(hi, &ends[1]);
    dyad_free(&t);
    dyad_free(&ends[0]);
    dyad_free(&ends[1]);
    return rc;
}

/* The range of |x| over [xl, xh]: [al, ah] */
int abs_range(dyad *al, dyad *ah, const dyad *xl, const dyad *xh) {
    int rc;
    if (dyad_sign(xl) >= 0) {
        if (!(rc = dyad_copy(al, xl))) rc = dyad_copy(ah, xh);
    } else if (dyad_sign(xh) <= 0) {
        if (!(rc = dyad_neg(al, xh))) rc = dyad_neg(ah, xl);
    } else if (!(rc = dyad_set_si(al, 0, 0))) {
        rc = dyad_neg(ah, xl);
        if (!rc && dyad_cmp(ah, xh) < 0) rc = dyad_copy(ah, xh);
    }
    return rc;
}

/* log(1 + e) to the side, for a dyadic e >= 0 of any magnitude: e itself (up) and e - e e (down) below 2**-(p + 12);
   log(1 + e) by Lemma Y with -top(e) more bits up to 1; log e + log(1 + 1 / e) from there, log(1 + 1 / e) below
   1 / e = 2**-top(e) at most */
int log1p_any_end(dyad *r, const dyad *e, int64_t p, int up) {
    if (!e->m.n) return dyad_set_si(r, 0, 0);
    dyad t, one;
    dyad_init(&t);
    dyad_init(&one);
    int64_t top = top_bit(e);
    int rc = dyad_set_si(&one, 1, 0);
    if (rc) goto done;
    if (top < -(p + 12)) {
        if (up) rc = dyad_copy(r, e);
        else if (!(rc = dyad_mul(&t, e, e, p + 16, 1)) && !(rc = dyad_neg(&t, &t))) rc = dyad_add(r, e, &t, p + 16, 0);
    } else if (dyad_cmp(e, &one) <= 0) {
        int64_t q = p + 16 + (top < 0 ? -top : 0);
        if (!(rc = dyad_add_exact(&t, e, &one))) rc = log_end(r, &t, q, up);
    } else {
        /* log e plus a term in [0, 2**-top] when e > 2**(p + 12), else log(1 + 1 / e) itself */
        if ((rc = log_end(&t, e, p + 16 + (top > 0 ? 0 : 0), up))) goto done;
        if (top > p + 12) {
            if (up && !(rc = dyad_set_si(&one, 1, -top))) rc = dyad_add(&t, &t, &one, p + 16, 1);
        } else {
            dyad inv;
            dyad_init(&inv);
            if (!(rc = dyad_div(&inv, &one, e, p + 32, up)) && !(rc = log1p_any_end(&one, &inv, p + 16, up))) rc = dyad_add(&t, &t, &one, p + 16, up);
            dyad_free(&inv);
        }
        if (!rc) rc = dyad_copy(r, &t);
    }
done:
    dyad_free(&t);
    dyad_free(&one);
    return rc;
}

/* L(t) = log(1 + e**t) to the side, rising in t: for t <= 0 log1p of e**t; for t > 0 t + log1p(e**-t). Past FAR_BITS
   the valid ends 0 and 2**-(2**21) for the small term. */
static int softplus_l_end(dyad *r, const dyad *t, int64_t p, int up) {
    dyad e, a;
    dyad_init(&e);
    dyad_init(&a);
    int inf, pos = dyad_sign(t) > 0, rc = pos ? dyad_neg(&a, t) : dyad_copy(&a, t);
    if (!rc) rc = exp_side(&e, &inf, &a, p + 16, up);
    if (!rc) rc = log1p_any_end(&a, &e, p + 4, up);
    if (!rc) rc = pos ? dyad_add(r, t, &a, p + 16, up) : dyad_copy(r, &a);
    dyad_free(&e);
    dyad_free(&a);
    return rc;
}

/* softplus's default model's L~ = log1p(E~) before log1p's own error, at the end t, to the side: E~ is a value of
   precision pc within cu units in the last place of E = e**t (its binade's, no exponent limit), so at this end the value
   of that grid next to E -+ cu ulp (rounded inward onto the grid), and log1p of it, which rises with E~. The ulp is that
   of E at t_ulp (the box's upper end), the largest over the box, so the lower end holds every t of the box (a smaller t
   past a power of two has a smaller ulp, and E - cu ulp is not monotone in t). Past 2**(2**21) (no upper end above, a
   bounded one below): L(t) -+ the relative error d = cu 2**(1 - pc), as log1p(E (1 + d')) lies within log(1 + d') of
   log1p(E) and log(1 - d) >= -d (1 + d). */
int softplus_model_end(dyad *r, const dyad *t, const dyad *t_ulp, const dyad *cu, int64_t pc, int64_t w, int up) {
    dyad e, s, d;
    dyad_init(&e);
    dyad_init(&s);
    dyad_init(&d);
    int inf, rc = 0;
    if (dyad_sign(t) > 0 && far_arg(t)) {
        /* L(t) + d up, L(t) - d (1 + d) down */
        if ((rc = softplus_l_end(r, t, w, up)) || (rc = dyad_copy(&d, cu)) || (rc = dyad_shift(&d, 1 - pc))) goto done;
        if (!up && !(rc = dyad_set_si(&s, 1, 0)) && !(rc = dyad_add(&s, &s, &d, w, 1)) && !(rc = dyad_mul(&d, &d, &s, w, 1))) rc = dyad_neg(&d, &d);
        if (!rc) rc = dyad_add(r, r, &d, w, up);
        goto done;
    }
    if ((rc = exp_side(&e, &inf, t, w, up))) goto done;
    if (inf) {
        if (!(rc = softplus_l_end(r, t, w, 1)) && !(rc = dyad_copy(&s, cu)) && !(rc = dyad_shift(&s, 1 - pc))) rc = dyad_add(r, r, &s, w, 1);
        goto done;
    }
    if (e.m.n) {
        /* E -+ cu ulp, the ulp of E's upper end at t_ulp, then onto the grid inward */
        int inf2;
        if ((rc = exp_side(&d, &inf2, t_ulp, w, 1))) goto done;
        if (inf2 || !d.m.n) {
            if (!(rc = dyad_mul(&s, &e, cu, w, 1))) rc = dyad_shift(&s, 1 - pc);
        } else if (!(rc = dyad_copy(&s, cu))) {
            rc = dyad_shift(&s, top_bit(&d) + 1 - pc);
        }
        if (rc) goto done;
        if (!up && (rc = dyad_neg(&s, &s))) goto done;
        if ((rc = dyad_add(&e, &e, &s, w, up)) || (rc = dyad_rnd(&s, &e, pc, !up)) || (rc = dyad_copy(&e, &s))) goto done;
        if (dyad_sign(&e) < 0 && (rc = dyad_set_si(&e, 0, 0))) goto done;
    }
    rc = log1p_any_end(r, &e, w, up);
done:
    dyad_free(&e);
    dyad_free(&s);
    dyad_free(&d);
    return rc;
}

/* For x >= 2 a derivative is 1 + e with 0 < e below an upper bound that falls like e**-x (silu), x phi(x) (gelu), or
   2 x (1 + x x) e**(-2 w) (the tanh form): *near where that bound is below 2**-(p + 2), where the derivative is enclosed by
   1 and the number next to it above at p bits */
static int near_one(int *near, int which, const dyad *x, int64_t p) {
    *near = 0;
    dyad two, b, t, u;
    dyad *all[] = {&two, &b, &t, &u};
    for (size_t i = 0; i < 4; i++) dyad_init(all[i]);
    int inf, rc = dyad_set_si(&two, 2, 0);
    if (rc || dyad_cmp(x, &two) < 0) goto done;
    if (which == ACT_DGELU) {
        rc = phi_end(&b, x, 64, 1);
    } else if (which == ACT_DSILU) {
        if (!(rc = dyad_neg(&t, x))) rc = exp_side(&b, &inf, &t, 64, 1);
    } else {
        /* e**(-2 w) times 2 (1 + x x) */
        if (!(rc = gelut_w_end(&t, x, 64, 0)) && !(rc = dyad_shift(&t, 1)) && !(rc = dyad_neg(&t, &t)) && !(rc = exp_side(&b, &inf, &t, 64, 1)) &&
            !(rc = dyad_mul(&u, x, x, 64, 1)) && !(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_add(&u, &u, &t, 64, 1)) && !(rc = dyad_shift(&u, 1)))
            rc = dyad_mul(&b, &b, &u, 64, 1);
    }
    if (!rc) rc = dyad_mul(&b, &b, x, 64, 1);
    if (!rc) *near = !b.m.n || top_bit(&b) < -(p + 2);
done:
    for (size_t i = 0; i < 4; i++) dyad_free(all[i]);
    return rc;
}

/* lo <= f <= hi for the activation value or derivative `which` at a dyadic x != 0 (softplus's t = beta x != 0 too),
   signed, each end about p bits from the value (the caller refines where a sum cancels) */
int activation_point(dyad *lo, dyad *hi, int which, const dyad *x, const dyad *beta, int64_t p) {
    int64_t w = p + 16;
    dyad a, b, c, d, t, u, one;
    dyad *all[] = {&a, &b, &c, &d, &t, &u, &one};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int neg = dyad_sign(x) < 0, near = 0, rc = dyad_set_si(&one, 1, 0);
    if (!rc && (which == ACT_DGELU || which == ACT_DGELUT || which == ACT_DSILU)) rc = near_one(&near, which, x, p);
    if (rc) goto done;
    if (near) {
        rc = next_to(lo, hi, &one, 0, p);
        goto done;
    }
    switch (which) {
    case ACT_GELU_C:
        if (!(rc = gelu_c_end(lo, x, p, 0))) rc = gelu_c_end(hi, x, p, 1);
        break;
    case ACT_GELU:
        /* (x / 2) C */
        if ((rc = gelu_c_end(&a, x, w, 0)) || (rc = gelu_c_end(&b, x, w, 1)) || (rc = dyad_copy(&t, x)) || (rc = dyad_shift(&t, -1))) break;
        if (top_bit(&a) <= -2 * EXACT_LIMIT) {
            rc = set_far(lo, hi, neg); /* C is the point beyond every format: so is the value */
            break;
        }
        rc = box_product(lo, hi, &t, &t, &a, &b, w);
        break;
    case ACT_GELUT_C:
    case ACT_GELUT: {
        int64_t tb = top_bit(x), q = w + 16 + (tb > 0 ? 3 * (tb < 64 ? tb : 64) : 0);
        /* past FAR_BITS (2 w at the end nearer 0): x > 0 within less than any precision of 2 (C) or x (the value), below;
           x < 0 beyond every format */
        if ((rc = gelut_w_end(&a, x, q, 0)) || (rc = gelut_w_end(&b, x, q, 1)) || (rc = dyad_copy(&t, neg ? &b : &a)) || (rc = dyad_shift(&t, 1))) break;
        if (far_arg(&t) && neg) {
            rc = set_far(lo, hi, which == ACT_GELUT);
            break;
        }
        if (far_arg(&t)) {
            if (!(rc = dyad_set_si(&t, 2, 0))) rc = next_to(lo, hi, which == ACT_GELUT_C ? &t : x, 1, p);
            break;
        }
        if ((rc = ct_end(&c, &a, w, 0)) || (rc = ct_end(&d, &b, w, 1))) break;
        if (which == ACT_GELUT_C) {
            if (!(rc = dyad_copy(lo, &c))) rc = dyad_copy(hi, &d);
        } else if (!(rc = dyad_copy(&t, x)) && !(rc = dyad_shift(&t, -1))) {
            rc = box_product(lo, hi, &t, &t, &c, &d, w);
        }
        break;
    }
    case ACT_SILU:
        /* x sigmoid(x) */
        if (far_arg(x)) {
            rc = neg ? set_far(lo, hi, 1) : next_to(lo, hi, x, 1, p);
            break;
        }
        if ((rc = sig_end(&a, x, w, 0)) || (rc = sig_end(&b, x, w, 1))) break;
        rc = box_product(lo, hi, x, x, &a, &b, w);
        break;
    case ACT_SOFTPLUS:
    case ACT_DSOFTPLUS: {
        /* t = beta x, exact; softplus L(t) / beta, its derivative sigmoid(t) */
        if ((rc = dyad_mul_exact(&t, beta, x))) break;
        int tneg = dyad_sign(&t) < 0;
        if (which == ACT_DSOFTPLUS) {
            if (far_arg(&t)) rc = tneg ? set_far(lo, hi, 0) : next_to(lo, hi, &one, 1, p);
            else if (!(rc = sig_end(lo, &t, w, 0))) rc = sig_end(hi, &t, w, 1);
            break;
        }
        if (far_arg(&t) && tneg) {
            rc = set_far(lo, hi, dyad_sign(beta) < 0);
            break;
        }
        if (far_arg(&t)) {
            /* L in (t, t + e**-t) with e**-t < 2**-(2**21), below 2**(top(t) - p) at every precision asked for */
            if ((rc = next_to(&a, &b, &t, 0, p))) break;
        } else if ((rc = softplus_l_end(&a, &t, w, 0)) || (rc = softplus_l_end(&b, &t, w, 1))) {
            break;
        }
        /* L / beta: L > 0 */
        if (dyad_sign(beta) > 0) {
            if (!(rc = dyad_div(lo, &a, beta, w, 0))) rc = dyad_div(hi, &b, beta, w, 1);
        } else if (!(rc = dyad_div(lo, &b, beta, w, 0))) {
            rc = dyad_div(hi, &a, beta, w, 1);
        }
        break;
    }
    case ACT_DGELU: {
        /* C / 2 + x phi(x); past FAR_BITS (x x / 2 there) 1 + a term below every precision for x > 0, beyond every format
           and negative for x < 0 */
        if ((rc = dyad_mul_exact(&t, x, x)) || (rc = dyad_shift(&t, -1))) break;
        if (far_arg(&t)) {
            rc = neg ? set_far(lo, hi, 1) : next_to(lo, hi, &one, 0, p);
            break;
        }
        int64_t tb = top_bit(x), q = w + 8 + (tb > 0 ? 2 * (tb < 64 ? tb : 64) : 0);
        if ((rc = gelu_c_end(&a, x, q, 0)) || (rc = gelu_c_end(&b, x, q, 1)) || (rc = dyad_shift(&a, -1)) || (rc = dyad_shift(&b, -1)) ||
            (rc = dyad_abs(&u, x)) || (rc = phi_end(&c, &u, q, 0)) || (rc = phi_end(&d, &u, q, 1)) || (rc = box_product(&c, &d, x, x, &c, &d, q)) ||
            (rc = dyad_add(lo, &a, &c, q, 0)))
            break;
        rc = dyad_add(hi, &b, &d, q, 1);
        break;
    }
    case ACT_DGELUT: {
        /* C(w) / 2 + (x / 2) T'(w) s (1 + 3 k x x) */
        int64_t tb = top_bit(x), q = w + 16 + (tb > 0 ? 3 * (tb < 64 ? tb : 64) : 0);
        if ((rc = gelut_w_end(&a, x, q, 0)) || (rc = gelut_w_end(&b, x, q, 1)) || (rc = dyad_copy(&t, neg ? &b : &a)) || (rc = dyad_shift(&t, 1))) break;
        if (far_arg(&t)) {
            rc = neg ? set_far(lo, hi, 1) : next_to(lo, hi, &one, 0, p);
            break;
        }
        rc = activation_box(lo, hi, ACT_DGELUT, x, x, beta, p);
        break;
    }
    case ACT_DSILU:
        /* sigmoid(x) + x s (1 - s); past FAR_BITS 1 + a term below every precision, or beyond every format and negative */
        if (far_arg(x)) {
            rc = neg ? set_far(lo, hi, 1) : next_to(lo, hi, &one, 0, p);
            break;
        }
        rc = activation_box(lo, hi, ACT_DSILU, x, x, beta, p);
        break;
    default:
        rc = EXACTREF_INTERNAL;
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* lo <= f(x) <= hi over every x in [xl, xh] for the derivative `which` (ACT_DGELU, ACT_DGELUT, ACT_DSILU, ACT_DSOFTPLUS),
   by interval arithmetic: each factor's range from its monotonicity, past FAR_BITS by valid ends */
int activation_box(dyad *lo, dyad *hi, int which, const dyad *xl, const dyad *xh, const dyad *beta, int64_t p) {
    dyad al, ah, cl, ch, fl, fh, gl, gh, t, u, one;
    dyad *all[] = {&al, &ah, &cl, &ch, &fl, &fh, &gl, &gh, &t, &u, &one};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int64_t tl = xl->m.n ? top_bit(xl) : 0, th = xh->m.n ? top_bit(xh) : 0, big = tl > th ? tl : th;
    int64_t q = p + 32 + (big > 0 ? 3 * (big < 64 ? big : 64) : 0);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = abs_range(&al, &ah, xl, xh);
    if (rc) goto done;
    if (which == ACT_DSOFTPLUS) {
        /* sigmoid(beta x), monotone in x by beta's sign */
        const dyad *ends[2] = {xl, xh};
        int flip = dyad_sign(beta) < 0;
        if (!(rc = dyad_mul_exact(&t, beta, ends[flip]))) rc = sig_end(lo, &t, q, 0);
        if (!rc && !(rc = dyad_mul_exact(&t, beta, ends[!flip]))) rc = sig_end(hi, &t, q, 1);
    } else if (which == ACT_DGELU) {
        /* C / 2 + x phi(x): C rising, phi falling in |x|. A C end past FAR_BITS is Lemma D's point beyond every format,
           which stands for the value but bounds no box: there C lies in (0, e**(-x x / 2)) and e**(-x x / 2) < 2**-(2**21). */
        if ((rc = gelu_c_end(&cl, xl, q, 0)) || (rc = gelu_c_end(&ch, xh, q, 1))) goto done;
        if (top_bit(&cl) <= -2 * EXACT_LIMIT && (rc = dyad_set_si(&cl, 0, 0))) goto done;
        if (top_bit(&ch) <= -2 * EXACT_LIMIT && (rc = far_power(&ch, 0))) goto done;
        if ((rc = dyad_shift(&cl, -1)) || (rc = dyad_shift(&ch, -1))) goto done;
        if ((rc = phi_end(&fl, &ah, q, 0)) || (rc = phi_end(&fh, &al, q, 1))) goto done;
        if ((rc = box_product(&gl, &gh, xl, xh, &fl, &fh, q)) || (rc = dyad_add(lo, &cl, &gl, q, 0))) goto done;
        rc = dyad_add(hi, &ch, &gh, q, 1);
    } else if (which == ACT_DGELUT) {
        /* C(w) / 2 + (x / 2) T'(w) s (1 + 3 k x x): w rising in x, T' falling in |w| */
        dyad wl, wh, sl, sh;
        dyad_init(&wl);
        dyad_init(&wh);
        dyad_init(&sl);
        dyad_init(&sh);
        if (!(rc = gelut_w_end(&wl, xl, q, 0)) && !(rc = gelut_w_end(&wh, xh, q, 1)) && !(rc = ct_end(&cl, &wl, q, 0)) && !(rc = ct_end(&ch, &wh, q, 1)) &&
            !(rc = dyad_shift(&cl, -1)) && !(rc = dyad_shift(&ch, -1)) && !(rc = abs_range(&t, &u, &wl, &wh)) && !(rc = tp_end(&fl, &u, q, 0)) &&
            !(rc = tp_end(&fh, &t, q, 1)) && !(rc = dyad_mul_exact(&t, &al, &al)) && !(rc = dyad_mul_exact(&u, &ah, &ah)) &&
            !(rc = dyad_ratio(&sl, 3 * 44715, 1000000, q, 0)) && !(rc = dyad_ratio(&sh, 3 * 44715, 1000000, q, 1)) &&
            !(rc = dyad_mul(&t, &t, &sl, q, 0)) && !(rc = dyad_mul(&u, &u, &sh, q, 1)) && !(rc = dyad_add(&t, &t, &one, q, 0)) &&
            !(rc = dyad_add(&u, &u, &one, q, 1)) && !(rc = pi_root(&sl, 0, q, 0)) && !(rc = pi_root(&sh, 0, q, 1)) &&
            !(rc = dyad_mul(&t, &t, &sl, q, 0)) && !(rc = dyad_mul(&u, &u, &sh, q, 1)) && !(rc = box_product(&gl, &gh, &fl, &fh, &t, &u, q)) &&
            !(rc = dyad_copy(&t, xl)) && !(rc = dyad_copy(&u, xh)) && !(rc = dyad_shift(&t, -1)) && !(rc = dyad_shift(&u, -1)) &&
            !(rc = box_product(&gl, &gh, &t, &u, &gl, &gh, q)) && !(rc = dyad_add(lo, &cl, &gl, q, 0)))
            rc = dyad_add(hi, &ch, &gh, q, 1);
        dyad_free(&wl);
        dyad_free(&wh);
        dyad_free(&sl);
        dyad_free(&sh);
    } else if (which == ACT_DSILU) {
        /* sigmoid(x) + x s (1 - s): sigmoid rising, s (1 - s) falling in |x| */
        if (!(rc = sig_end(&cl, xl, q, 0)) && !(rc = sig_end(&ch, xh, q, 1)) && !(rc = f_end(&fl, &ah, q, 0)) && !(rc = f_end(&fh, &al, q, 1)) &&
            !(rc = box_product(&gl, &gh, xl, xh, &fl, &fh, q)) && !(rc = dyad_add(lo, &cl, &gl, q, 0)))
            rc = dyad_add(hi, &ch, &gh, q, 1);
    } else {
        rc = EXACTREF_INTERNAL;
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* ---- The sequences' enclosures (proofs/tanhshrink.md and the files of the other sequences) ---- */

/* tanh(a) for a dyadic a > 0 to the side at q bits: E / (E + 2) with E = expm1(2 a) (Lemma J), rising in E, an upper end
   at most 1; where 2 a is 2**21 or more, 1 - 2**-q below and 1 above (tanh.md, Just inside 1) */
int tanh_end(dyad *r, const dyad *a, int64_t q, int up) {
    dyad t, lo, hi, two;
    dyad *all[] = {&t, &lo, &hi, &two};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int rc = dyad_copy(&t, a);
    if (!rc) rc = dyad_shift(&t, 1);
    if (!rc && far_arg(&t)) {
        if (!(rc = dyad_set_si(r, 1, 0)) && !up && !(rc = dyad_set_si(&t, -1, -q))) rc = dyad_add_exact(r, r, &t);
    } else if (!rc && !(rc = expm1_bounds(&lo, &hi, &t, q + 4)) && !(rc = dyad_set_si(&two, 2, 0)) &&
               !(rc = dyad_add(&t, up ? &hi : &lo, &two, q + 4, !up))) {
        rc = dyad_div(r, up ? &hi : &lo, &t, q, up);
        /* tanh < 1: an upper end that the roundings carried past it is 1 */
        if (!rc && up && !(rc = dyad_set_si(&two, 1, 0)) && dyad_cmp(r, &two) > 0) rc = dyad_copy(r, &two);
    }
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* lo <= a - tanh(a) <= hi for a dyadic 0 < a < 2**-64 at p bits: the alternating series x**3 / 3 - 2 x**5 / 15 + ...,
   sum over n >= 2 of (-1)**n c_n a**(2 n - 1) with c_1 = 1 and c_n = (sum over i + j = n of c_i c_j) / (2 n - 1)
   (tanh' = 1 - tanh**2), each c_n an interval at q bits. The terms fall by more than 2**128 each, so the value lies
   between the partial sums S_m and S_(m + 1) (Leibniz), with m taken so that the first term left out is below 2**-(p + 8)
   of the first (proofs/tanhshrink.md, The enclosure for |x| < 2**-64) */
static int tanhshrink_series(dyad *lo, dyad *hi, const dyad *a, int64_t p) {
    int64_t m = 2 + (p + 8 + 127) / 128, q = p + 32 + 8 * m;
    size_t n = (size_t)m + 2;
    dyad *c = malloc(2 * n * sizeof *c);
    if (!c) return EXACTREF_NOMEM;
    for (size_t i = 0; i < 2 * n; i++) dyad_init(&c[i]);
    dyad x2, pl, ph, t, u, s, sl, sh;
    dyad *all[] = {&x2, &pl, &ph, &t, &u, &s, &sl, &sh};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    /* c[2 k] and c[2 k + 1]: the ends of c_k, k = 1 .. m + 1 */
    int rc = dyad_set_si(&c[2], 1, 0);
    if (!rc) rc = dyad_set_si(&c[3], 1, 0);
    for (int64_t k = 2; !rc && k <= m + 1; k++) {
        for (int up = 0; !rc && up < 2; up++) {
            dyad *r = &c[2 * k + up];
            if ((rc = dyad_set_si(r, 0, 0))) break;
            for (int64_t i = 1; !rc && i < k; i++) {
                if (!(rc = dyad_mul(&t, &c[2 * i + up], &c[2 * (k - i) + up], q, up))) rc = dyad_add(r, r, &t, q, up);
            }
            if (!rc && !(rc = dyad_set_si(&t, 2 * k - 1, 0))) rc = dyad_div(r, r, &t, q, up);
        }
    }
    /* the partial sums: pl, ph the ends of a**(2 n - 1); sl, sh of S_n */
    if (!rc) rc = dyad_mul_exact(&x2, a, a);
    if (!rc) rc = dyad_mul(&pl, &x2, a, q, 0);
    if (!rc) rc = dyad_mul(&ph, &x2, a, q, 1);
    if (!rc) rc = dyad_set_si(&sl, 0, 0);
    if (!rc) rc = dyad_set_si(&sh, 0, 0);
    for (int64_t k = 2; !rc && k <= m + 1; k++) {
        /* the term (-1)**k c_k a**(2 k - 1): t its lower end, u its upper */
        if ((rc = dyad_mul(&t, &c[2 * k], &pl, q, 0)) || (rc = dyad_mul(&u, &c[2 * k + 1], &ph, q, 1))) break;
        if (k % 2) {
            /* a negative term: its ends negated and exchanged */
            if ((rc = dyad_neg(&s, &u)) || (rc = dyad_neg(&u, &t)) || (rc = dyad_copy(&t, &s))) break;
        }
        if (k == m + 1) {
            /* S_(m + 1) beside S_m: the value lies between them */
            if ((rc = dyad_add(&t, &sl, &t, q, 0)) || (rc = dyad_add(&u, &sh, &u, q, 1))) break;
            if (!(rc = dyad_copy(lo, dyad_cmp(&t, &sl) < 0 ? &t : &sl))) rc = dyad_copy(hi, dyad_cmp(&u, &sh) > 0 ? &u : &sh);
            break;
        }
        if ((rc = dyad_add(&sl, &sl, &t, q, 0)) || (rc = dyad_add(&sh, &sh, &u, q, 1))) break;
        if ((rc = dyad_mul(&pl, &pl, &x2, q, 0))) break;
        rc = dyad_mul(&ph, &ph, &x2, q, 1);
    }
    for (size_t i = 0; i < 2 * n; i++) dyad_free(&c[i]);
    free(c);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* mish's T = tanh(L(x)) over [xl, xh] to the side: tanh at L's end, both rising (for a point, xl = xh) */
static int mish_t_end(dyad *r, const dyad *x, int64_t q, int up) {
    dyad l;
    dyad_init(&l);
    int rc = softplus_l_end(&l, x, q + 8, up);
    if (!rc) rc = l.m.n ? tanh_end(r, &l, q, up) : dyad_set_si(r, 0, 0);
    dyad_free(&l);
    return rc;
}

/* mish's 1 - T**2 = 4 v / (v + 1)**2 with v = (1 + e**x)**2, falling as x rises, at an x to the side (an E past every
   format: 0, its lower end) */
static int mish_f_end(dyad *r, const dyad *x, int64_t q, int up) {
    dyad e, v, t;
    dyad_init(&e);
    dyad_init(&v);
    dyad_init(&t);
    int inf, rc = exp_side(&e, &inf, x, q + 8, !up);
    if (!rc && inf) {
        rc = dyad_set_si(r, 0, 0);
    } else if (!rc && !(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_add(&v, &e, &t, q + 8, !up)) && !(rc = dyad_mul(&v, &v, &v, q + 8, !up)) &&
               !(rc = dyad_add(&e, &v, &t, q + 8, !up)) && !(rc = dyad_mul(&e, &e, &e, q + 8, !up)) && !(rc = dyad_shift(&v, 2))) {
        rc = dyad_div(r, &v, &e, q, up);
    }
    dyad_free(&e);
    dyad_free(&v);
    dyad_free(&t);
    return rc;
}

/* lo <= D <= hi for mish's derivative D = T + x s (1 - T**2) over every x in [xl, xh], by interval arithmetic: T and s
   rising, 1 - T**2 falling, each from its ends (valid ends past 2**21) */
int mish_derivative_box(dyad *lo, dyad *hi, const dyad *xl, const dyad *xh, int64_t p) {
    dyad tl, th, sl, sh, fl, fh, a, b;
    dyad *all[] = {&tl, &th, &sl, &sh, &fl, &fh, &a, &b};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int64_t tlb = xl->m.n ? top_bit(xl) : 0, thb = xh->m.n ? top_bit(xh) : 0, big = tlb > thb ? tlb : thb;
    int64_t q = p + 32 + (big > 0 ? 3 * (big < 64 ? big : 64) : 0);
    int rc = mish_t_end(&tl, xl, q, 0);
    if (!rc) rc = mish_t_end(&th, xh, q, 1);
    if (!rc) rc = sig_end(&sl, xl, q, 0);
    if (!rc) rc = sig_end(&sh, xh, q, 1);
    if (!rc) rc = mish_f_end(&fl, xh, q, 0);
    if (!rc) rc = mish_f_end(&fh, xl, q, 1);
    if (!rc) rc = box_product(&a, &b, &sl, &sh, &fl, &fh, q);
    if (!rc) rc = box_product(&a, &b, xl, xh, &a, &b, q);
    if (!rc) rc = dyad_add(lo, &tl, &a, q, 0);
    if (!rc) rc = dyad_add(hi, &th, &b, q, 1);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* sin(pi a) in [s[0], s[1]] and cos(pi a) in [c[0], c[1]] at a dyadic a to about q bits: the even integer nearest a
   subtracted exactly first (r = a - N, |r| <= 1, r = a for |a| <= 1, so a tiny a is left as it is), then Lemma Z over
   [r pi_lo, r pi_hi] (trig_pi.md, The reduction) */
static int sincos_pi(dyad *c, dyad *s, const dyad *a, int64_t q) {
    dyad r, half, pl, ph, u, v;
    dyad *all[] = {&r, &half, &pl, &ph, &u, &v};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    bigint n;
    big_init(&n);
    int rc = dyad_copy(&r, a);
    if (!rc && a->m.n && top_bit(a) >= 0) {
        /* N = 2 floor((a + 1) / 2) */
        if (!(rc = dyad_set_si(&half, 1, 0)) && !(rc = dyad_add_exact(&u, a, &half)) && !(rc = dyad_shift(&u, -1)) && !(rc = dyad_to_fixed(&n, &u, 0, 0)) &&
            !(rc = dyad_from_big(&u, &n, 1)) && !(rc = dyad_neg(&u, &u)))
            rc = dyad_add_exact(&r, a, &u);
    }
    if (!rc) rc = pi_bounds(&pl, &ph, q + 8);
    if (!rc && !(rc = dyad_mul(&u, &r, dyad_sign(&r) >= 0 ? &pl : &ph, q + 8, 0)) && !(rc = dyad_mul(&v, &r, dyad_sign(&r) >= 0 ? &ph : &pl, q + 8, 1)))
        rc = cos_sin_range(c, s, &u, &v, q);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    big_free(&n);
    return rc;
}

/* sinc(x) = sin(pi a) / (pi a), a = |x| > 0 a non-integer, in [lo, hi] at about q bits: the sine's enclosure over pi a's,
   at the quotient's corners (pi a > 0), the upper end held at 1; lo <= 0 <= hi where the sine's enclosure holds 0 */
static int sinc_value(dyad *lo, dyad *hi, const dyad *x, int64_t q) {
    dyad a, c[2], sn[2], pl, ph, pa[2], t;
    dyad *all[] = {&a, &c[0], &c[1], &sn[0], &sn[1], &pl, &ph, &pa[0], &pa[1], &t};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int rc = dyad_abs(&a, x);
    if (!rc) rc = sincos_pi(c, sn, &a, q + 8);
    if (!rc) rc = pi_bounds(&pl, &ph, q + 8);
    if (!rc) rc = dyad_mul(&pa[0], &a, &pl, q + 8, 0);
    if (!rc) rc = dyad_mul(&pa[1], &a, &ph, q + 8, 1);
    for (int up = 0; !rc && up < 2; up++) {
        dyad *r = up ? hi : lo;
        /* the sine's end on this side over the divisor's end that makes it most extreme */
        const dyad *num = &sn[up], *den = (dyad_sign(num) >= 0) != up ? &pa[1] : &pa[0];
        rc = dyad_div(r, num, den, q, up);
    }
    if (!rc && !(rc = dyad_set_si(&t, 1, 0)) && dyad_cmp(hi, &t) > 0) rc = dyad_copy(hi, &t);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* sinc's derivative D = (cos(pi x) - sinc(x)) / x at a dyadic non-integer x != 0, in [lo, hi] at about q bits: for
   |x| >= 1/4 the interval difference over x; below, pi times the alternating series sum over k >= 1 of (-1)**k a_k,
   a_k = 2 k v**(2 k - 1) / (2 k + 1)!, v = pi |x|, between consecutive partial sums, mirrored for x < 0 (sinc.md,
   The enclosure) */
static int sinc_derivative(dyad *lo, dyad *hi, const dyad *x, int64_t q) {
    dyad a, c[2], sn[2], sl, sh, t, u, k1;
    dyad *all[] = {&a, &c[0], &c[1], &sn[0], &sn[1], &sl, &sh, &t, &u, &k1};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int neg = dyad_sign(x) < 0, rc = dyad_abs(&a, x);
    int64_t w = q + 16;
    if (!rc && top_bit(&a) >= -2) {
        /* (cos(pi a) - sinc(a)) / a, then the sign of x (D is odd) */
        if (!(rc = sincos_pi(c, sn, &a, w)) && !(rc = sinc_value(&sl, &sh, &a, w)) && !(rc = dyad_neg(&t, &sh)) && !(rc = dyad_add(&t, &c[0], &t, w, 0)) &&
            !(rc = dyad_neg(&u, &sl)) && !(rc = dyad_add(&u, &c[1], &u, w, 1)) && !(rc = dyad_div(&sl, &t, &a, q, 0)))
            rc = dyad_div(&sh, &u, &a, q, 1);
    } else if (!rc) {
        /* the series in v = pi a in [vl, vh]: each term a_k rises with v; t, u its ends; the partial sums in [sl, sh] */
        dyad vl, vh, v2l, v2h, pl, ph, prev_l, prev_h;
        dyad *more[] = {&vl, &vh, &v2l, &v2h, &pl, &ph, &prev_l, &prev_h};
        for (size_t i = 0; i < sizeof more / sizeof *more; i++) dyad_init(more[i]);
        if (!(rc = pi_bounds(&pl, &ph, w)) && !(rc = dyad_mul(&vl, &a, &pl, w, 0)) && !(rc = dyad_mul(&vh, &a, &ph, w, 1)) &&
            !(rc = dyad_mul(&v2l, &vl, &vl, w, 0)) && !(rc = dyad_mul(&v2h, &vh, &vh, w, 1)) && !(rc = dyad_set_si(&sl, 0, 0)) && !(rc = dyad_set_si(&sh, 0, 0))) {
            /* a_1 = v / 3 */
            if (!(rc = dyad_set_si(&k1, 3, 0)) && !(rc = dyad_div(&t, &vl, &k1, w, 0))) rc = dyad_div(&u, &vh, &k1, w, 1);
            for (int64_t k = 1; !rc; k++) {
                /* sign (-1)**k: the lower sum takes the term's end that lowers it */
                if (!(rc = dyad_copy(&prev_l, &sl)) && !(rc = dyad_copy(&prev_h, &sh))) {
                    if (k % 2) {
                        if (!(rc = dyad_neg(&k1, &u)) && !(rc = dyad_add(&sl, &sl, &k1, w, 0)) && !(rc = dyad_neg(&k1, &t))) rc = dyad_add(&sh, &sh, &k1, w, 1);
                    } else if (!(rc = dyad_add(&sl, &sl, &t, w, 0))) {
                        rc = dyad_add(&sh, &sh, &u, w, 1);
                    }
                }
                /* stop once the term left out is below 2**-(q + 8) of the first: the value lies between the two last sums */
                if (rc || (k > 1 && (!u.m.n || top_bit(&u) < top_bit(&vh) - q - 10))) break;
                /* a_(k + 1) = a_k v**2 / (2 k (2 k + 3)) */
                if ((rc = dyad_set_si(&k1, 2 * k * (2 * k + 3), 0)) || (rc = dyad_mul(&t, &t, &v2l, w, 0)) || (rc = dyad_div(&t, &t, &k1, w, 0)) ||
                    (rc = dyad_mul(&u, &u, &v2h, w, 1)) || (rc = dyad_div(&u, &u, &k1, w, 1)))
                    break;
            }
            /* the hull of the two last partial sums, times pi */
            if (!rc && dyad_cmp(&prev_l, &sl) < 0) rc = dyad_copy(&sl, &prev_l);
            if (!rc && dyad_cmp(&prev_h, &sh) > 0) rc = dyad_copy(&sh, &prev_h);
            /* sl <= sh < 0: times pi, the lower end with pi's upper */
            if (!rc && !(rc = dyad_mul(&t, &sl, &ph, q, 0)) && !(rc = dyad_mul(&u, &sh, &pl, q, 1)) && !(rc = dyad_copy(&sl, &t))) rc = dyad_copy(&sh, &u);
        }
        for (size_t i = 0; i < sizeof more / sizeof *more; i++) dyad_free(more[i]);
    }
    if (!rc && neg) {
        if (!(rc = dyad_neg(lo, &sh))) rc = dyad_neg(hi, &sl);
    } else if (!rc && !(rc = dyad_copy(lo, &sl))) {
        rc = dyad_copy(hi, &sh);
    }
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* lo <= f <= hi, signed, for a sequence's value or derivative at a dyadic x != 0 (FN_TANHSHRINK: x - tanh(x), from tanh's
   enclosure at a working precision raised by twice the argument's exponent below 1, at most 128 bits, and below 2**-64
   the series; FN_DTANHSHRINK: tanh(x)**2; FN_ELU and FN_DELU at x < 0, with params K, scale, input_scale: K expm1(t) and
   K input_scale e**t with t = input_scale x exact, past 2**21 in magnitude -1 to -1 + 2**-p, or a point beyond every
   format), each end about p bits from the value */
int sequence_point(dyad *lo, dyad *hi, int fn, const dyad *x, const dyad *params, int64_t p) {
    dyad a, tl, th;
    dyad_init(&a);
    dyad_init(&tl);
    dyad_init(&th);
    int neg = dyad_sign(x) < 0, rc = dyad_abs(&a, x);
    int64_t top = rc ? 0 : top_bit(&a);
    if (rc) goto done;
    switch (fn) {
    case FN_TANHSHRINK:
        if (top < -64) {
            rc = tanhshrink_series(&tl, &th, &a, p);
        } else {
            int64_t q = p + 16 + (top < 0 ? 2 * -top : 0);
            dyad e;
            dyad_init(&e);
            /* a - tanh(a): the lower end from tanh's upper, and the upper from its lower */
            if (!(rc = tanh_end(&e, &a, q, 1)) && !(rc = dyad_neg(&e, &e)) && !(rc = dyad_add(&tl, &a, &e, q, 0)) && !(rc = tanh_end(&e, &a, q, 0)) &&
                !(rc = dyad_neg(&e, &e)))
                rc = dyad_add(&th, &a, &e, q, 1);
            dyad_free(&e);
        }
        if (rc) break;
        if (neg) {
            if (!(rc = dyad_neg(lo, &th))) rc = dyad_neg(hi, &tl);
        } else if (!(rc = dyad_copy(lo, &tl))) {
            rc = dyad_copy(hi, &th);
        }
        break;
    case FN_DTANHSHRINK:
        if (!(rc = tanh_end(&tl, &a, p + 8, 0)) && !(rc = tanh_end(&th, &a, p + 8, 1)) && !(rc = dyad_mul(lo, &tl, &tl, p + 8, 0)))
            rc = dyad_mul(hi, &th, &th, p + 8, 1);
        break;
    case FN_MISH:
        /* x T(x): past 2**21 below, a point beyond every format, negative; above, within less than any precision of x
           below it */
        if (far_arg(x)) {
            rc = neg ? set_far(lo, hi, 1) : next_to(lo, hi, x, 1, p);
            break;
        }
        if ((rc = mish_t_end(&tl, x, p + 8, 0)) || (rc = mish_t_end(&th, x, p + 8, 1))) break;
        rc = box_product(lo, hi, x, x, &tl, &th, p + 8);
        break;
    case FN_DMISH: {
        /* T + x s (1 - T**2): for x >= 2 within 4 x e**(-2 x) above 1 (proofs/mish.md, The reference), and past 2**21 below a
           point beyond every format, negative */
        if (far_arg(x) && neg) {
            rc = set_far(lo, hi, 1);
            break;
        }
        dyad two, bound, t;
        dyad_init(&two);
        dyad_init(&bound);
        dyad_init(&t);
        int inf = 0, near = 0;
        if (!(rc = dyad_set_si(&two, 2, 0)) && dyad_cmp(x, &two) >= 0) {
            if (!(rc = dyad_copy(&t, x)) && !(rc = dyad_shift(&t, 1)) && !(rc = dyad_neg(&t, &t)) && !(rc = exp_side(&bound, &inf, &t, 64, 1)) &&
                !(rc = dyad_mul(&bound, &bound, x, 64, 1)) && !(rc = dyad_shift(&bound, 2)))
                near = !bound.m.n || top_bit(&bound) < -(p + 2);
        }
        if (!rc && near) {
            if (!(rc = dyad_set_si(&t, 1, 0))) rc = next_to(lo, hi, &t, 0, p);
        } else if (!rc) {
            rc = mish_derivative_box(lo, hi, x, x, p);
        }
        dyad_free(&two);
        dyad_free(&bound);
        dyad_free(&t);
        break;
    }
    case FN_SINC:
        rc = sinc_value(lo, hi, x, p + 8);
        break;
    case FN_DSINC:
        rc = sinc_derivative(lo, hi, x, p + 8);
        break;
    case FN_SINPIX: {
        dyad c[2];
        dyad_init(&c[0]);
        dyad_init(&c[1]);
        dyad sn[2];
        dyad_init(&sn[0]);
        dyad_init(&sn[1]);
        if (!(rc = sincos_pi(c, sn, x, p + 8)) && !(rc = dyad_copy(lo, &sn[0]))) rc = dyad_copy(hi, &sn[1]);
        dyad_free(&c[0]);
        dyad_free(&c[1]);
        dyad_free(&sn[0]);
        dyad_free(&sn[1]);
        break;
    }
    case FN_ELU:
    case FN_DELU: {
        /* t = input_scale x; c = K (forward) or K input_scale (derivative), exact; f = expm1(t) or e**t */
        dyad t, c;
        dyad_init(&t);
        dyad_init(&c);
        int inf = 0;
        if ((rc = dyad_mul_exact(&t, &params[2], x)) || (rc = fn == FN_ELU ? dyad_copy(&c, &params[0]) : dyad_mul_exact(&c, &params[0], &params[2]))) {
        } else if (far_arg(&t) && dyad_sign(&t) > 0) {
            /* beyond every format above, with c's sign */
            if (!(rc = dyad_set_si(lo, dyad_sign(&c) < 0 ? -1 : 1, 4 * EXACT_LIMIT))) rc = dyad_copy(hi, lo);
        } else if (far_arg(&t) && fn == FN_DELU) {
            rc = set_far(lo, hi, dyad_sign(&c) < 0); /* e**t below every format's smallest step, with any c of a format */
        } else if (far_arg(&t)) {
            /* expm1 within less than any precision above -1 */
            if (!(rc = dyad_set_si(&tl, -1, 0)) && !(rc = dyad_set_si(&th, 1, -(p + 8)))) rc = dyad_add_exact(&th, &tl, &th);
        } else if (fn == FN_ELU) {
            rc = expm1_bounds(&tl, &th, &t, p + 8);
        } else if (!(rc = exp_side(&tl, &inf, &t, p + 8, 0))) {
            rc = exp_side(&th, &inf, &t, p + 8, 1);
        }
        if (!rc && !(far_arg(&t) && (dyad_sign(&t) > 0 || fn == FN_DELU))) {
            /* c times [tl, th], the ends exchanged for c < 0 */
            int flip = dyad_sign(&c) < 0;
            if (!(rc = dyad_mul(lo, &c, flip ? &th : &tl, p + 8, 0))) rc = dyad_mul(hi, &c, flip ? &tl : &th, p + 8, 1);
        }
        dyad_free(&t);
        dyad_free(&c);
        break;
    }
    default:
        rc = EXACTREF_INTERNAL;
    }
done:
    dyad_free(&a);
    dyad_free(&tl);
    dyad_free(&th);
    return rc;
}

/* ---- logaddexp and logaddexp2 (proofs/logaddexp.md, proofs/logaddexp2.md) ---- */

/* d is an integer */
static int whole(const dyad *d) { return !d->m.n || d->e >= 0 || !big_low_nonzero(&d->m, -d->e); }

/* 2**d to the side for a dyadic d with |d| < 2**21: exactly at an integer d, else e**(d ln 2) at Lemma Q's end of ln 2
   that gives d ln 2's end on that side (it rises with ln 2 for d > 0 and falls for d < 0), exp rising */
static int two_power_end(dyad *r, const dyad *d, int64_t q, int up) {
    int rc;
    if (whole(d)) {
        bigint t;
        big_init(&t);
        rc = dyad_to_fixed(&t, d, 0, 0);
        int64_t n = t.n ? (int64_t)t.w[0] : 0;
        big_free(&t);
        return rc ? rc : dyad_set_si(r, 1, dyad_sign(d) < 0 ? -n : n);
    }
    dyad l0, l1, t;
    dyad_init(&l0);
    dyad_init(&l1);
    dyad_init(&t);
    int pos = dyad_sign(d) > 0;
    rc = ln2_bounds(&l0, &l1, q + 8);
    if (!rc) rc = dyad_mul(&t, d, pos == up ? &l1 : &l0, q + 8, up);
    if (!rc) rc = exp_end(r, &t, q, up);
    dyad_free(&l0);
    dyad_free(&l1);
    dyad_free(&t);
    return rc;
}

/* lo <= v <= hi, signed, for v = logaddexp(a, b) = m + log1p(e**d) or (base2) logaddexp2(a, b) = m + log1p(2**d) / ln 2,
   with m = max(a, b) and d = -|a - b| <= 0 exact, at about p bits: base e softplus's L(d); base 2 log1p at the ends of
   2**d (two_power_end), over Lemma Q's ends of ln 2; m added, each end rounded outward. Past 2**21 in |d| the term lies
   in (0, 2**-(2**21)) for base e, and for base 2 in (0, 2**(1 - 2**21)) (2**d below 2**-(2**21), and log1p(u) / ln 2
   below 2 u), so the value lies in m plus that interval. */
int logaddexp_bounds(dyad *lo, dyad *hi, int base2, const dyad *m, const dyad *d, int64_t p) {
    dyad tl, th, e, l0, l1;
    dyad *ds[] = {&tl, &th, &e, &l0, &l1};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int64_t q = p + 16;
    int rc;
    if (far_arg(d)) {
        if (!(rc = dyad_set_si(&tl, 0, 0))) rc = dyad_set_si(&th, 1, (base2 ? 1 : 0) - ((int64_t)1 << FAR_BITS));
    } else if (!base2) {
        if (!(rc = softplus_l_end(&tl, d, q, 0))) rc = softplus_l_end(&th, d, q, 1);
    } else if (!(rc = ln2_bounds(&l0, &l1, q)) && !(rc = two_power_end(&e, d, q, 0)) && !(rc = log1p_any_end(&tl, &e, q, 0)) &&
               !(rc = dyad_div(&tl, &tl, &l1, q, 0)) && !(rc = two_power_end(&e, d, q, 1)) && !(rc = log1p_any_end(&th, &e, q, 1))) {
        rc = dyad_div(&th, &th, &l0, q, 1);
    }
    if (!rc) rc = dyad_add(lo, m, &tl, q, 0);
    if (!rc) rc = dyad_add(hi, m, &th, q, 1);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* The gradients' factor 1 / (1 + B**k) to the side, B = e or (base2) 2, falling as k rises: base e sigmoid(-k); base 2
   from 2**k's end on the other side. Past 2**21 in |k|, B**k's valid ends: from 2**(2**21) up (k > 0), its factor from
   0 to 1 / (1 + 2**(2**21)); from 0 to 2**-(2**21) (k < 0), its factor from 1 / (1 + 2**-(2**21)) to 1. */
int logaddexp_factor_end(dyad *r, int base2, const dyad *k, int64_t q, int up) {
    dyad e, one;
    dyad_init(&e);
    dyad_init(&one);
    int rc;
    if (!base2) {
        if (!(rc = dyad_neg(&e, k))) rc = sig_end(r, &e, q, up);
        goto done;
    }
    if (far_arg(k)) {
        int pos = dyad_sign(k) > 0;
        if (pos != up) {
            rc = dyad_set_si(r, pos ? 0 : 1, 0); /* B**k unbounded above (0), or reaching 0 (1) */
            goto done;
        }
        rc = far_power(&e, pos);
    } else {
        rc = two_power_end(&e, k, q + 8, !up);
    }
    if (!rc && !(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_add(&e, &e, &one, q + 8, !up))) rc = dyad_div(r, &one, &e, q, up);
done:
    dyad_free(&e);
    dyad_free(&one);
    return rc;
}

enum { LT_NAN, LT_INF, LT_ZERO, LT_ONE, LT_VALUE };

typedef struct { /* one element's copies and the scratch for their terms */
    int which, base2;
    const partfmt *pg, *pa, *pb;
    const unsigned char *g, *a, *b;
    int g_big, a_big, b_big;
    value gv, av, bv;
    dyad k, t, u, fl, fh;
    bigint num, den;
} lae_copies;

/* Copy `at`'s term by IEEE 754's rules on exact values (proofs/logaddexp.md, The backward, Special values): PyTorch's
   g / (1 + B**k), k the other operand minus this one (which 0: a's gradient, 1: b's): NaN at a NaN or at k = inf - inf;
   g where k is -inf (LT_ONE for a finite nonzero g); g times +0 where it is +inf (NaN for an infinite g); else g's
   infinity or zero, or LT_VALUE with k exact. The sign is g's. */
static int lae_read(lae_copies *s, size_t at, int *kind, int *neg) {
    int rc = part_read(&s->gv, s->pg, s->g, at, s->g_big);
    if (!rc) rc = part_read(&s->av, s->pa, s->a, at, s->a_big);
    if (!rc) rc = part_read(&s->bv, s->pb, s->b, at, s->b_big);
    if (rc) return rc;
    const value *g = &s->gv, *self = s->which ? &s->bv : &s->av, *other = s->which ? &s->av : &s->bv;
    int nan = g->kind == VALUE_NAN || self->kind == VALUE_NAN || other->kind == VALUE_NAN, dir = 0;
    if (!nan && self->kind == VALUE_INFINITE && other->kind == VALUE_INFINITE) {
        nan = self->neg == other->neg;
        dir = other->neg ? -1 : 1;
    } else if (!nan && other->kind == VALUE_INFINITE) {
        dir = other->neg ? -1 : 1;
    } else if (!nan && self->kind == VALUE_INFINITE) {
        dir = self->neg ? 1 : -1;
    }
    int g_inf = g->kind == VALUE_INFINITE, g_zero = g->kind == VALUE_FINITE && !g->v.m.n;
    *neg = g->neg;
    if (nan || (dir > 0 && g_inf)) {
        *kind = LT_NAN;
        *neg = 0;
    } else if (g_inf) {
        *kind = LT_INF;
    } else if (g_zero || dir > 0) {
        *kind = LT_ZERO;
    } else if (dir < 0) {
        *kind = LT_ONE;
    } else {
        *kind = LT_VALUE;
        if (!(rc = dyad_neg(&s->t, &self->v))) rc = dyad_add_exact(&s->k, &other->v, &s->t);
    }
    return rc;
}

/* An LT_VALUE term's factor is rational: 1/2 at k = 0, and for base 2 1 / (1 + 2**k) at an integer k below 2**21 in
   magnitude (proofs/logaddexp2.md, The backward) */
static int lae_rational(const lae_copies *s) { return !s->k.m.n || (s->base2 && whole(&s->k) && !far_arg(&s->k)); }

/* The rational factor of the term just read as num / den, both positive: 1 / 2, 1 / (1 + 2**n) for k = n > 0, and
   2**n / (2**n + 1) for k = -n */
static int lae_ratio(lae_copies *s) {
    if (!s->k.m.n) {
        int rc = big_set_word(&s->num, 1, 0);
        return rc ? rc : big_set_word(&s->den, 2, 0);
    }
    bigint t;
    big_init(&t);
    int rc = dyad_to_fixed(&t, &s->k, 0, 0);
    int64_t n = t.n ? (int64_t)t.w[0] : 0;
    if (!rc && !(rc = big_set_word(&s->den, 1, 0)) && !(rc = big_shl(&s->den, &s->den, n)) && !(rc = big_set_word(&t, 1, 0)))
        rc = big_add(&s->den, &s->den, &t);
    if (!rc && !(rc = big_set_word(&s->num, 1, 0)) && dyad_sign(&s->k) < 0) rc = big_shl(&s->num, &s->num, n);
    big_free(&t);
    return rc;
}

/* [lo, hi] += c times the factor at the key k (c a dyadic, the factor's ends at q bits), each end rounded outward at w */
static int lae_add_term(dyad *lo, dyad *hi, lae_copies *s, const dyad *c, const dyad *k, int64_t q, int64_t w) {
    int down = dyad_sign(c) < 0;
    int rc = logaddexp_factor_end(&s->fl, s->base2, k, q, 0);
    if (!rc) rc = logaddexp_factor_end(&s->fh, s->base2, k, q, 1);
    if (!rc) rc = dyad_mul(&s->t, c, down ? &s->fh : &s->fl, w, 0);
    if (!rc) rc = dyad_add(lo, lo, &s->t, w, 0);
    if (!rc) rc = dyad_mul(&s->t, c, down ? &s->fl : &s->fh, w, 1);
    return rc ? rc : dyad_add(hi, hi, &s->t, w, 1);
}

/* [lo, hi] += the rational num / den (num signed, den > 0), at w bits outward */
static int lae_add_ratio(dyad *lo, dyad *hi, lae_copies *s, const bigint *num, const bigint *den, int64_t w) {
    int rc = dyad_from_big(&s->t, num, 0);
    if (!rc) rc = dyad_from_big(&s->u, den, 0);
    if (!rc) rc = dyad_div(&s->fl, &s->t, &s->u, w, 0);
    if (!rc) rc = dyad_add(lo, lo, &s->fl, w, 0);
    if (!rc) rc = dyad_div(&s->fl, &s->t, &s->u, w, 1);
    return rc ? rc : dyad_add(hi, hi, &s->fl, w, 1);
}

/* [sl, sh] encloses the sum of the finite terms of copies first .. first + width - 1 at about p bits */
static int lae_enclosure(dyad *sl, dyad *sh, lae_copies *s, size_t first, size_t width, int64_t p) {
    int64_t wp = p + 64;
    for (size_t w = width; w; w >>= 1) wp++;
    int rc = dyad_set_si(sl, 0, 0);
    if (!rc) rc = dyad_set_si(sh, 0, 0);
    for (size_t c = 0; !rc && c < width; c++) {
        int kind, neg;
        if ((rc = lae_read(s, first + c, &kind, &neg))) break;
        if (kind == LT_ONE) {
            if (!(rc = dyad_add(sl, sl, &s->gv.v, wp, 0))) rc = dyad_add(sh, sh, &s->gv.v, wp, 1);
        } else if (kind == LT_VALUE && lae_rational(s)) {
            if (!(rc = lae_ratio(s)) && !(rc = big_mul(&s->num, &s->num, &s->gv.v.m))) {
                if (s->gv.v.e > 0) rc = big_shl(&s->num, &s->num, s->gv.v.e);
                else if (s->gv.v.e < 0) rc = big_shl(&s->den, &s->den, -s->gv.v.e);
            }
            if (!rc) rc = lae_add_ratio(sl, sh, s, &s->num, &s->den, wp);
        } else if (kind == LT_VALUE) {
            rc = lae_add_term(sl, sh, s, &s->gv.v, &s->k, wp, wp);
        }
    }
    return rc;
}

/* An element written: a special value or a zero, or the encoding and entry `found` */
static int lae_write(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                     int kind, int neg, bigint *bits, const entry *found) {
    bigint none;
    big_init(&none);
    entry e;
    int rc = 0;
    if (found) {
        e = *found;
    } else if (!(rc = floatfmt_encode(bits, out, kind, neg, &none, 0, rnd, ovf))) {
        rc = entry_value(&e, kind, neg, &none, 0);
    }
    if (!rc) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        memcpy(mids + at * ENTRY_WIDTH, e.mid, ENTRY_WIDTH);
    }
    big_free(&none);
    return rc;
}

/* The exact rational q written, rounded once; a zero takes zero_neg's sign */
static int lae_write_ratio(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                           const rat *q, int zero_neg, bigint *bits) {
    if (!q->num.n) return lae_write(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, zero_neg, bits, NULL);
    bigint mag = big_magnitude(&q->num);
    entry e;
    int rc = floatfmt_encode_ratio(bits, out, q->num.neg, &mag, &q->den, rnd, ovf);
    if (!rc) rc = entry_ratio(&e, q->num.neg, &mag, &q->den);
    return rc ? rc : lae_write(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, 0, bits, &e);
}

typedef struct { /* a transcendental term's key |k| and its coefficient */
    dyad key, c;
} lae_group;

static int lae_group_cmp(const void *x, const void *y) {
    const lae_group *p = *(const lae_group *const *)x, *q = *(const lae_group *const *)y;
    return dyad_cmp(&p->key, &q->key);
}

/* The sum of an element's finite terms where one enclosure leaves it undecided, or where every term is rational: with
   f(-k) = 1 - f(k), a transcendental term g f(k) is g f(|k|), or g - g f(|k|) for k < 0, so the sum is
   R + sum C f(|k|) over the distinct |k|, R the exact sum of the rational parts. Where every C is 0 it is R, rounded
   exactly (a zero of zero_neg's sign); else the grouped enclosure is refined from 2 p bits until it decides the
   rounding, EXACTREF_UNDECIDED past the cap. For base e the sum is then irrational: a nonconstant rational function of
   t = e**(1 / n) at the transcendental t, n the common denominator of the keys. */
static int lae_exact_sum(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, lae_copies *s, size_t first, size_t width,
                         int64_t p, int64_t cap, int zero_neg, const floatfmt *out, size_t size, int rnd, int ovf, bigint *bits) {
    size_t slots = width ? width : 1, used = 0, groups = 0, nonzero = 0;
    lae_group *gs = malloc(slots * sizeof *gs), **order = malloc(slots * sizeof *order);
    rat R, t;
    rat_init(&R);
    rat_init(&t);
    dyad rd, sl, sh;
    dyad_init(&rd);
    dyad_init(&sl);
    dyad_init(&sh);
    int rc = 0;
    if (!gs || !order) {
        rc = EXACTREF_NOMEM;
        goto done;
    }
    if ((rc = dyad_set_si(&rd, 0, 0)) || (rc = rat_set_si(&R, 0))) goto done;
    for (size_t c = 0; !rc && c < width; c++) {
        int kind, neg;
        if ((rc = lae_read(s, first + c, &kind, &neg))) break;
        if (kind == LT_ONE) {
            rc = dyad_add_exact(&rd, &rd, &s->gv.v);
        } else if (kind == LT_VALUE && lae_rational(s)) {
            /* g num / den, g = m 2**e */
            if ((rc = lae_ratio(s)) || (rc = big_mul(&s->num, &s->num, &s->gv.v.m))) break;
            if (s->gv.v.e > 0) rc = big_shl(&s->num, &s->num, s->gv.v.e);
            else if (s->gv.v.e < 0) rc = big_shl(&s->den, &s->den, -s->gv.v.e);
            if (!rc && !(rc = rat_set(&t, &s->num, &s->den))) rc = rat_add(&R, &R, &t);
        } else if (kind == LT_VALUE) {
            lae_group *gp = &gs[used++];
            dyad_init(&gp->key);
            dyad_init(&gp->c);
            int below = dyad_sign(&s->k) < 0;
            if ((rc = dyad_abs(&gp->key, &s->k)) || (rc = below ? dyad_neg(&gp->c, &s->gv.v) : dyad_copy(&gp->c, &s->gv.v))) break;
            if (below) rc = dyad_add_exact(&rd, &rd, &s->gv.v);
        }
    }
    if (rc || (rc = rat_set_dyad(&t, &rd.m, rd.e)) || (rc = rat_add(&R, &R, &t))) goto done;
    /* equal keys joined, their coefficients added exactly */
    for (size_t i = 0; i < used; i++) order[i] = &gs[i];
    if (used) qsort(order, used, sizeof *order, lae_group_cmp);
    lae_group *lead = NULL;
    for (size_t j = 0; !rc && j < used; j++) {
        lae_group *g = order[j];
        if (lead && !dyad_cmp(&lead->key, &g->key)) {
            rc = dyad_add_exact(&lead->c, &lead->c, &g->c);
        } else {
            lead = g;
            order[groups++] = g;
        }
    }
    for (size_t j = 0; j < groups; j++) nonzero += order[j]->c.m.n != 0;
    if (rc) goto done;
    if (!nonzero) {
        rc = lae_write_ratio(enc, flags, mids, at, out, size, rnd, ovf, &R, zero_neg, bits);
        goto done;
    }
    entry e;
    int none = 1;
    for (int64_t q = 2 * p; !rc && none; q *= 2) {
        if (q > cap) {
            rc = EXACTREF_UNDECIDED;
            break;
        }
        int64_t wp = q + 64;
        for (size_t w = groups; w; w >>= 1) wp++;
        if ((rc = dyad_set_si(&sl, 0, 0)) || (rc = dyad_set_si(&sh, 0, 0)) || (rc = lae_add_ratio(&sl, &sh, s, &R.num, &R.den, wp))) break;
        for (size_t j = 0; !rc && j < groups; j++)
            if (order[j]->c.m.n) rc = lae_add_term(&sl, &sh, s, &order[j]->c, &order[j]->key, wp, wp);
        if (!rc && dyad_cmp(&sl, &sh)) rc = interval_rounding(bits, &e, &none, out, rnd, ovf, &sl, &sh);
    }
    if (!rc) rc = lae_write(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, 0, bits, &e);
done:
    for (size_t i = 0; i < used; i++) {
        dyad_free(&gs[i].key);
        dyad_free(&gs[i].c);
    }
    free(gs);
    free(order);
    rat_free(&R);
    rat_free(&t);
    dyad_free(&rd);
    dyad_free(&sl);
    dyad_free(&sh);
    return rc;
}

#define LAE_CAP ((int64_t)1 << 14) /* the precision cap of a gradient's enclosure */

/* The reference of logaddexp's or logaddexp2's gradients (which 0, 1: base e's in a and in b; 2, 3: base 2's) for
   elements i0 .. i1 - 1, each over its `width` consecutive copies in g, a, and b (proofs/logaddexp.md and
   proofs/logaddexp2.md, The backward): a term that is not finite makes the element their IEEE sum (NaN with a NaN term
   or infinities of both signs); else the exact sum of the terms, rounded once (with reduction +0 where it is 0, -0
   rounding toward -inf; without, the one term's zero of g's sign): one enclosure, else lae_exact_sum. */
int logaddexp_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int which, const partfmt *pg, const unsigned char *g,
                                 int g_big, const partfmt *pa, const unsigned char *a, int a_big, const partfmt *pb, const unsigned char *b, int b_big,
                                 size_t width, int reduction, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf) {
    lae_copies s = {.which = which & 1, .base2 = which >> 1, .pg = pg, .pa = pa, .pb = pb, .g = g, .a = a, .b = b, .g_big = g_big, .a_big = a_big,
                    .b_big = b_big};
    value *vals[] = {&s.gv, &s.av, &s.bv};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    dyad *ds[] = {&s.k, &s.t, &s.u, &s.fl, &s.fh};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    big_init(&s.num);
    big_init(&s.den);
    dyad sl, sh;
    dyad_init(&sl);
    dyad_init(&sh);
    bigint bits;
    big_init(&bits);
    int64_t first_p = (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32;
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t first = i * width, at = i - i0;
        int nan = 0, plus = 0, minus = 0, any = 0, trans = 0, kind, neg, zero_neg = 0;
        for (size_t c = 0; !rc && c < width; c++) {
            if ((rc = lae_read(&s, first + c, &kind, &neg))) break;
            nan |= kind == LT_NAN;
            plus |= kind == LT_INF && !neg;
            minus |= kind == LT_INF && neg;
            any |= kind == LT_ONE || kind == LT_VALUE;
            trans |= kind == LT_VALUE && !lae_rational(&s);
            if (kind == LT_ZERO) zero_neg = neg;
        }
        if (rc) break;
        if (reduction) zero_neg = rnd == ROUND_TOWARD_NEGATIVE;
        if (nan || (plus && minus)) {
            rc = lae_write(enc, flags, mids, at, out, size, rnd, ovf, VALUE_NAN, 0, &bits, NULL);
        } else if (plus || minus) {
            rc = lae_write(enc, flags, mids, at, out, size, rnd, ovf, VALUE_INFINITE, minus, &bits, NULL);
        } else if (!any) {
            rc = lae_write(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, zero_neg, &bits, NULL);
        } else {
            entry e;
            int none = 1;
            if (trans && (rc = lae_enclosure(&sl, &sh, &s, first, width, first_p))) break;
            if (trans && dyad_cmp(&sl, &sh) && (rc = interval_rounding(&bits, &e, &none, out, rnd, ovf, &sl, &sh))) break;
            rc = none ? lae_exact_sum(enc, flags, mids, at, &s, first, width, first_p, LAE_CAP, zero_neg, out, size, rnd, ovf, &bits)
                      : lae_write(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, 0, &bits, &e);
        }
    }
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    big_free(&s.num);
    big_free(&s.den);
    dyad_free(&sl);
    dyad_free(&sh);
    big_free(&bits);
    return rc;
}
