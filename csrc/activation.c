/* The compositions' enclosures (proofs/gelu.md, proofs/silu.md, proofs/softplus.md): gelu (x / 2) erfc(-x / sqrt 2),
   its tanh form (x / 2)(1 + tanh(w)) with w = sqrt(2 / pi)(x + 0.044715 x**3), silu x / (1 + e**-x), softplus
   log(1 + e**t) / beta with t = beta x, and their derivatives, from Lemma D (erfc), Lemma X (exp), Lemma Y (log), and
   Lemma M (pi). Each end is rounded outward.

   activation_point encloses a value at one dyadic x != 0 for the reference: past the point where its exponential leaves
   2**+-EXACT_LIMIT a value below every format is one point beyond them (as exp's enclosure gives), and a value within
   less than any precision of a number (1, 2, or t) is enclosed by that number and the number next to it at p bits.
   activation_box encloses a derivative over an interval of x for the bounds: each factor's range by its monotonicity,
   with valid ends (0, or 2**-(2**FAR_BITS)) past that point, and the ranges combined by interval arithmetic. */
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
static int abs_range(dyad *al, dyad *ah, const dyad *xl, const dyad *xh) {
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
