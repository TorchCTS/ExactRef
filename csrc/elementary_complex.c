/* The elementary functions of a complex argument: the reference of exp, expm1, log, log1p, sigmoid and tanh
   (internal; the Complex inputs sections of proofs/exp.md to proofs/tanh.md). Each part of a value is one of four
   forms: a special value or a zero; an exactly known dyadic; a value inside a dyadic interval; or an exactly known
   dyadic plus an offset inside an interval, for the values that lie closer to -1 or 1 than any precision resolves
   (foundations.md, Deciding a rounding by a sign). A part that is not exactly known is irrational
   (foundations.md, Transcendental values), so refining its enclosure decides its rounding; past the cap the
   kernel gives EXACTREF_UNDECIDED. */
#include <stdlib.h>

#include "exactref.h"

#define SATURATED 21 /* exp of |x| >= 2**21 is past 2**+-EXACT_LIMIT (elementary.c) */
#define NEAR_ONE 64  /* past it exp(-|x|) is below 2**-92, and a value 1 - O(exp(-|x|)) is held as 1 plus an offset */

#define P_SPECIAL 0
#define P_EXACT 1
#define P_INTERVAL 2
#define P_OFFSET 3

typedef struct {
    int form, kind, neg; /* the form; a special value's kind and sign (a zero is VALUE_FINITE) */
    dyad at;             /* the exact value, or the offset's base */
    ivl x;               /* the interval, or the offset's */
} cpart;

static void cpart_init(cpart *p) {
    dyad_init(&p->at);
    ivl_init(&p->x);
}

static void cpart_free(cpart *p) {
    dyad_free(&p->at);
    ivl_free(&p->x);
}

static void set_special(cpart *p, int kind, int neg) {
    p->form = P_SPECIAL;
    p->kind = kind;
    p->neg = neg;
}

static int set_exact(cpart *p, int64_t m, int64_t e) {
    p->form = P_EXACT;
    return dyad_set_si(&p->at, m, e);
}

/* 1 for an interval above zero, -1 for one below, 0 for one that holds zero */
static int iv_sign(const ivl *x) { return dyad_sign(&x->lo) > 0 ? 1 : dyad_sign(&x->hi) < 0 ? -1 : 0; }

static int iv_neg(ivl *r, const ivl *x) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_neg(&t, &x->lo);
    if (!rc && !(rc = dyad_neg(&r->lo, &x->hi))) rc = dyad_copy(&r->hi, &t);
    dyad_free(&t);
    return rc;
}

/* x / y for a y that keeps one sign (ivl_div takes a positive divisor) */
static int iv_div(ivl *r, const ivl *x, const ivl *y, int64_t p) {
    if (dyad_sign(&y->lo) > 0) return ivl_div(r, x, y, p);
    ivl t;
    ivl_init(&t);
    int rc = iv_neg(&t, y);
    if (!rc && !(rc = ivl_div(r, x, &t, p))) rc = iv_neg(r, r);
    ivl_free(&t);
    return rc;
}

static int iv_set(ivl *r, int64_t m, int64_t e) {
    int rc = dyad_set_si(&r->lo, m, e);
    return rc ? rc : dyad_set_si(&r->hi, m, e);
}

static int iv_shift(ivl *x, int64_t s) {
    int rc = dyad_shift(&x->lo, s);
    return rc ? rc : dyad_shift(&x->hi, s);
}

/* A part beyond every format: past the largest value (far > 0) or below the smallest step, with the sign given.
   It stands for the value in every rounding and in the exact entry, and is not the value (exp.md, Far outside
   the format). */
static int set_beyond(cpart *p, int far, int sign) {
    p->form = P_INTERVAL;
    return iv_set(&p->x, sign < 0 ? -1 : 1, far > 0 ? 4 * EXACT_LIMIT : -4 * EXACT_LIMIT);
}

/* 1 plus (base > 0) or -1 plus (base < 0) an offset of the sign given, below 2**-EXACT_LIMIT in magnitude */
static int set_beside(cpart *p, int base, int sign) {
    p->form = P_OFFSET;
    int rc = dyad_set_si(&p->at, base, 0);
    return rc ? rc : iv_set(&p->x, sign < 0 ? -1 : 1, -4 * EXACT_LIMIT);
}

/* exp(x) at p bits for a dyadic x: *far is 1 or -1 where |x| >= 2**SATURATED (r is then not set) */
static int e_exp(ivl *r, int *far, const dyad *x, int64_t p) {
    *far = 0;
    if (!x->m.n) return iv_set(r, 1, 0);
    if (top_bit(x) >= SATURATED) {
        *far = dyad_sign(x) > 0 ? 1 : -1;
        return 0;
    }
    int rc = exp_end(&r->lo, x, p, 0);
    return rc ? rc : exp_end(&r->hi, x, p, 1);
}

/* cos y and sin y at p bits for a dyadic y */
static int e_cos_sin(ivl *c, ivl *s, const dyad *y, int64_t p) {
    if (!y->m.n) {
        int rc = iv_set(c, 1, 0);
        return rc ? rc : iv_set(s, 0, 0);
    }
    dyad cd[2], sd[2];
    for (int k = 0; k < 2; k++) {
        dyad_init(&cd[k]);
        dyad_init(&sd[k]);
    }
    int rc = cos_sin_bounds(cd, sd, y, p);
    if (!rc && !(rc = dyad_copy(&c->lo, &cd[0])) && !(rc = dyad_copy(&c->hi, &cd[1])) && !(rc = dyad_copy(&s->lo, &sd[0]))) rc = dyad_copy(&s->hi, &sd[1]);
    for (int k = 0; k < 2; k++) {
        dyad_free(&cd[k]);
        dyad_free(&sd[k]);
    }
    return rc;
}

/* k pi / 4 at p bits, k != 0 */
static int e_pi_quarters(ivl *r, int k, int64_t p) {
    dyad kd;
    dyad_init(&kd);
    int rc = pi_bounds(&r->lo, &r->hi, p + 8);
    if (!rc && !(rc = dyad_set_si(&kd, k < 0 ? -k : k, -2)) && !(rc = dyad_mul_exact(&r->lo, &r->lo, &kd)) && !(rc = dyad_mul_exact(&r->hi, &r->hi, &kd)) &&
        k < 0)
        rc = iv_neg(r, r);
    dyad_free(&kd);
    return rc;
}

/* The workspace of one element. */
typedef struct {
    ivl E, En, c, s, c2, s2, h, t, u, v, den, one;
    dyad a, a2, y2, S, tmp;
} cwork;

static int cwork_init(cwork *k) {
    ivl *ivs[] = {&k->E, &k->En, &k->c, &k->s, &k->c2, &k->s2, &k->h, &k->t, &k->u, &k->v, &k->den, &k->one};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_init(ivs[i]);
    dyad *ds[] = {&k->a, &k->a2, &k->y2, &k->S, &k->tmp};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    return iv_set(&k->one, 1, 0);
}

static void cwork_free(cwork *k) {
    ivl *ivs[] = {&k->E, &k->En, &k->c, &k->s, &k->c2, &k->s2, &k->h, &k->t, &k->u, &k->v, &k->den, &k->one};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_free(ivs[i]);
    dyad *ds[] = {&k->a, &k->a2, &k->y2, &k->S, &k->tmp};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
}

/* The principal angle atan2(b, a) of a point that is not the origin, b with its sign bit: a zero of b's sign on
   the positive real axis, else an interval. */
static int angle(cpart *im, const value *a, const value *b, int64_t p, cwork *k) {
    if (!b->v.m.n && !a->neg) {
        set_special(im, VALUE_FINITE, b->neg);
        return 0;
    }
    im->form = P_INTERVAL;
    int rc = dyad_abs(&k->tmp, &b->v);
    if (!rc) rc = atan2_bounds(&im->x.lo, &im->x.hi, &k->tmp, &a->v, p);
    if (!rc && b->neg) rc = iv_neg(&im->x, &im->x);
    return rc;
}

/* log of the finite point (a, b), b with its sign bit: half the logarithm of the exact a**2 + b**2 (Lemma Y), and
   the angle. The origin gives -inf, with the angle of the zeros' signs. */
static int log_parts(cpart *part, const value *a, const value *b, int64_t p, cwork *k) {
    if (!a->v.m.n && !b->v.m.n) {
        set_special(&part[0], VALUE_INFINITE, 1);
        if (!a->neg) {
            set_special(&part[1], VALUE_FINITE, b->neg);
            return 0;
        }
        part[1].form = P_INTERVAL;
        return e_pi_quarters(&part[1].x, b->neg ? -4 : 4, p);
    }
    int rc = dyad_mul_exact(&k->S, &a->v, &a->v);
    if (!rc && !(rc = dyad_mul_exact(&k->tmp, &b->v, &b->v))) rc = dyad_add_exact(&k->S, &k->S, &k->tmp);
    if (rc) return rc;
    if (!(rc = dyad_set_si(&k->tmp, 1, 0)) && !dyad_cmp(&k->S, &k->tmp)) {
        set_special(&part[0], VALUE_FINITE, 0); /* on the unit circle: log 1 = +0 */
    } else if (!rc) {
        part[0].form = P_INTERVAL;
        if (!(rc = log_end(&part[0].x.lo, &k->S, p, 0)) && !(rc = log_end(&part[0].x.hi, &k->S, p, 1))) rc = iv_shift(&part[0].x, -1);
    }
    return rc ? rc : angle(&part[1], a, b, p, k);
}

/* The parts of fn at the finite point (a, b) at p bits. *again where a sign this precision leaves open is needed. */
static int finite_parts(cpart *part, int *again, int fn, const value *a, const value *b, int64_t p, cwork *k) {
    int64_t w = p + 32;
    const dyad *x = &a->v, *y = &b->v;
    int x0 = !x->m.n, y0 = !y->m.n, far, rc = 0, sc, ss;
    *again = 0;
    if (fn == FN_LOG) return log_parts(part, a, b, p, k);
    if (fn == FN_LOG1P) {
        if (x0 && y0) {
            set_special(&part[0], VALUE_FINITE, a->neg); /* PyTorch returns z at a zero */
            set_special(&part[1], VALUE_FINITE, b->neg);
            return 0;
        }
        value u;
        dyad_init(&u.v);
        u.kind = VALUE_FINITE;
        if (!(rc = dyad_set_si(&k->tmp, 1, 0)) && !(rc = dyad_add_exact(&u.v, x, &k->tmp))) {
            u.neg = u.v.m.neg; /* -1 + 1 is +0 */
            rc = log_parts(part, &u, b, p, k);
        }
        dyad_free(&u.v);
        return rc;
    }
    if ((rc = e_cos_sin(&k->c, &k->s, y, p))) return rc;
    sc = iv_sign(&k->c);
    ss = iv_sign(&k->s);
    if (fn == FN_EXP || fn == FN_EXPM1) {
        if ((rc = e_exp(&k->E, &far, x, p))) return rc;
        /* the imaginary part: exp(x) sin y, a zero of y's sign on the real axis */
        if (y0) {
            set_special(&part[1], VALUE_FINITE, b->neg);
        } else if (!ss) {
            *again = 1;
        } else if (far) {
            rc = set_beyond(&part[1], far, ss);
        } else {
            part[1].form = P_INTERVAL;
            rc = ivl_mul(&part[1].x, &k->E, &k->s, w);
        }
        if (rc || *again) return rc;
        if (fn == FN_EXP) {
            if (y0 && x0) return set_exact(&part[0], 1, 0);
            if (!sc) {
                *again = 1;
            } else if (far) {
                rc = set_beyond(&part[0], far, sc);
            } else {
                part[0].form = P_INTERVAL;
                rc = ivl_mul(&part[0].x, &k->E, &k->c, w);
            }
            return rc;
        }
        /* expm1's real part: exp(x) cos y - 1 = expm1(x) cos y - 2 sin(y / 2)**2 */
        if (x0 && y0) {
            set_special(&part[0], VALUE_FINITE, a->neg);
            return 0;
        }
        if (!sc) {
            *again = 1;
            return 0;
        }
        if (far > 0) return set_beyond(&part[0], 1, sc);
        if (far < 0) return set_beside(&part[0], -1, sc);
        if (dyad_sign(x) < 0 && top_bit(x) >= 6) {
            /* below -64: -1 plus exp(x) cos y */
            part[0].form = P_OFFSET;
            if (!(rc = dyad_set_si(&part[0].at, -1, 0))) rc = ivl_mul(&part[0].x, &k->E, &k->c, w);
            return rc;
        }
        part[0].form = P_INTERVAL;
        if ((rc = iv_set(&k->t, 0, 0))) return rc;
        if (!x0 && !(rc = expm1_bounds(&k->t.lo, &k->t.hi, x, p))) rc = ivl_mul(&k->t, &k->t, &k->c, w);
        if (!rc && !y0) {
            /* 2 sin(y / 2)**2 */
            if (!(rc = dyad_copy(&k->y2, y)) && !(rc = dyad_shift(&k->y2, -1)) && !(rc = e_cos_sin(&k->u, &k->h, &k->y2, p)) && !(rc = ivl_mul(&k->h, &k->h, &k->h, w)) &&
                !(rc = iv_shift(&k->h, 1)))
                rc = ivl_sub(&k->t, &k->t, &k->h, w);
        }
        return rc ? rc : ivl_copy(&part[0].x, &k->t);
    }
    if (fn == FN_SIGMOID) {
        /* 1 / (1 + e) with e = exp(-z) = E (cos y - i sin y), E = exp(-x): with X = 1 + E cos y and D = X**2 + (E sin y)**2
           = 1 + 2 E cos y + E**2, the parts are X / D and E sin y / D, and 1 - X / D = E (cos y + E) / D */
        if ((rc = dyad_neg(&k->a, x)) || (rc = e_exp(&k->E, &far, &k->a, p))) return rc;
        if (y0) {
            /* the real function, and PyTorch's +0 */
            set_special(&part[1], VALUE_FINITE, 0);
            if (x0) return set_exact(&part[0], 1, -1);
        } else if (!ss || !sc) {
            *again = 1;
            return 0;
        }
        if (far < 0) {
            /* x >= 2**SATURATED: within 2**-EXACT_LIMIT of 1 on the side away from cos y's sign, and the imaginary part below every step */
            if (!(rc = set_beside(&part[0], 1, -sc)) && !y0) rc = set_beyond(&part[1], -1, ss);
            return rc;
        }
        if (far > 0) {
            /* x <= -2**SATURATED: about (cos y - i (-sin y)) / E, below every step */
            if (!(rc = set_beyond(&part[0], -1, sc)) && !y0) rc = set_beyond(&part[1], -1, ss);
            return rc;
        }
        if ((rc = ivl_mul(&k->t, &k->E, &k->c, w)) || (rc = ivl_add(&k->u, &k->one, &k->t, w)) || (rc = ivl_mul(&k->v, &k->E, &k->s, w)) ||
            (rc = ivl_mul(&k->den, &k->u, &k->u, w)) || (rc = ivl_mul(&k->h, &k->v, &k->v, w)) || (rc = ivl_add(&k->den, &k->den, &k->h, w)))
            return rc;
        if (iv_sign(&k->den) <= 0) {
            *again = 1;
            return 0;
        }
        if (!y0) {
            part[1].form = P_INTERVAL;
            if ((rc = iv_div(&part[1].x, &k->v, &k->den, w))) return rc;
        }
        if (x0) return set_exact(&part[0], 1, -1); /* on the imaginary axis the real part is 1/2 */
        if (dyad_sign(x) > 0 && top_bit(x) >= 6) {
            /* above 64: 1 less E (cos y + E) / D */
            part[0].form = P_OFFSET;
            if (!(rc = dyad_set_si(&part[0].at, 1, 0)) && !(rc = ivl_add(&k->t, &k->c, &k->E, w)) && !(rc = ivl_mul(&k->t, &k->t, &k->E, w)) &&
                !(rc = iv_div(&k->t, &k->t, &k->den, w)))
                rc = iv_neg(&part[0].x, &k->t);
            return rc;
        }
        part[0].form = P_INTERVAL;
        return iv_div(&part[0].x, &k->u, &k->den, w);
    }
    /* tanh: (sinh 2x + i sin 2y) / (cosh 2x + cos 2y) */
    int sx = a->neg ? -1 : 1;
    if (x0 && y0) {
        set_special(&part[0], VALUE_FINITE, a->neg);
        set_special(&part[1], VALUE_FINITE, b->neg);
        return 0;
    }
    if (x0) {
        /* on the imaginary axis: i tan y */
        set_special(&part[0], VALUE_FINITE, a->neg);
        if (!sc) {
            *again = 1;
            return 0;
        }
        part[1].form = P_INTERVAL;
        return iv_div(&part[1].x, &k->s, &k->c, w);
    }
    if ((rc = dyad_abs(&k->a2, x)) || (rc = dyad_shift(&k->a2, 1)) || (rc = dyad_copy(&k->y2, y)) || (rc = dyad_shift(&k->y2, 1)) ||
        (rc = e_cos_sin(&k->c2, &k->s2, &k->y2, p)))
        return rc;
    int sc2 = iv_sign(&k->c2), ss2 = iv_sign(&k->s2);
    if (!y0 && (!sc2 || !ss2)) {
        *again = 1;
        return 0;
    }
    if (y0) set_special(&part[1], VALUE_FINITE, b->neg);
    if (top_bit(&k->a2) >= SATURATED) {
        /* within 2**-EXACT_LIMIT of +-1: on the real axis inside, else on the side away from cos 2y's sign */
        if (!(rc = set_beside(&part[0], sx, y0 ? -sx : -sx * sc2)) && !y0) rc = set_beyond(&part[1], -1, ss2);
        return rc;
    }
    if ((rc = exp_end(&k->E.lo, &k->a2, p, 0)) || (rc = exp_end(&k->E.hi, &k->a2, p, 1)) || (rc = iv_div(&k->En, &k->one, &k->E, w)) ||
        (rc = ivl_add(&k->den, &k->E, &k->En, w)) || (rc = iv_shift(&k->den, -1)) || (rc = ivl_add(&k->den, &k->den, &k->c2, w)))
        return rc;
    if (iv_sign(&k->den) <= 0) {
        *again = 1;
        return 0;
    }
    if (!y0) {
        part[1].form = P_INTERVAL;
        if ((rc = iv_div(&part[1].x, &k->s2, &k->den, w))) return rc;
    }
    if (top_bit(&k->a2) >= 6) {
        /* 2 |x| >= 64: +-(1 - (exp(-2 |x|) + cos 2y) / (cosh 2x + cos 2y)) */
        part[0].form = P_OFFSET;
        if (!(rc = dyad_set_si(&part[0].at, sx, 0)) && !(rc = ivl_add(&k->t, &k->En, &k->c2, w)) && !(rc = iv_div(&k->t, &k->t, &k->den, w)))
            rc = sx > 0 ? iv_neg(&part[0].x, &k->t) : ivl_copy(&part[0].x, &k->t);
        return rc;
    }
    /* sinh 2|x| = (A + A / (A + 1)) / 2 with A = exp(2 |x|) - 1 (Lemma J), which keeps the value next to zero */
    part[0].form = P_INTERVAL;
    if (!(rc = expm1_bounds(&k->t.lo, &k->t.hi, &k->a2, p)) && !(rc = ivl_add(&k->u, &k->t, &k->one, w)) && !(rc = iv_div(&k->u, &k->t, &k->u, w)) &&
        !(rc = ivl_add(&k->t, &k->t, &k->u, w)) && !(rc = iv_shift(&k->t, -1)) && !(rc = iv_div(&part[0].x, &k->t, &k->den, w)) && sx < 0)
        rc = iv_neg(&part[0].x, &part[0].x);
    return rc;
}

/* The parts of fn at a point with a part that is not finite: the Linux CPU's values (C's Annex G for exp, log and
   tanh, with glibc's choice where C leaves one open, and PyTorch's formulas on those for the others). */
static int special_parts(cpart *part, int *again, int fn, const value *a, const value *b, int64_t p, cwork *k) {
    int a_nan = a->kind == VALUE_NAN, b_nan = b->kind == VALUE_NAN, a_inf = a->kind == VALUE_INFINITE, b_inf = b->kind == VALUE_INFINITE;
    int b_zero = b->kind == VALUE_FINITE && !b->v.m.n, a_zero = a->kind == VALUE_FINITE && !a->v.m.n, rc = 0, sc = 0, ss = 0;
    int b_plain = b->kind == VALUE_FINITE && !b_zero; /* finite and not zero */
    *again = 0;
    set_special(&part[0], VALUE_NAN, 0);
    set_special(&part[1], VALUE_NAN, 0);
    if (fn == FN_LOG || fn == FN_LOG1P) {
        if (a_nan || b_nan) {
            if (fn == FN_LOG && (a_inf || b_inf)) set_special(&part[0], VALUE_INFINITE, 0);
            return 0;
        }
        /* an infinite modulus, and the angle of the direction */
        set_special(&part[0], VALUE_INFINITE, 0);
        int quarters = a_inf && b_inf ? (a->neg ? 3 : 1) : b_inf ? 2 : a->neg ? 4 : 0;
        if (!quarters) {
            set_special(&part[1], VALUE_FINITE, b->neg);
            return 0;
        }
        part[1].form = P_INTERVAL;
        return e_pi_quarters(&part[1].x, b->neg ? -quarters : quarters, p);
    }
    if (b_plain && a_inf && fn != FN_SIGMOID) {
        /* the signs of cos and sin: of 2 y for tanh */
        if ((rc = dyad_copy(&k->y2, &b->v)) || (fn == FN_TANH && (rc = dyad_shift(&k->y2, 1))) || (rc = e_cos_sin(&k->c, &k->s, &k->y2, p))) return rc;
        sc = iv_sign(&k->c);
        ss = iv_sign(&k->s);
        if (!sc || !ss) {
            *again = 1;
            return 0;
        }
    }
    if (fn == FN_EXP) {
        if (a_nan) {
            if (b_zero) set_special(&part[1], VALUE_FINITE, b->neg);
        } else if (a_inf && !a->neg) {
            if (b_zero) {
                set_special(&part[0], VALUE_INFINITE, 0);
                set_special(&part[1], VALUE_FINITE, b->neg);
            } else if (b_plain) {
                set_special(&part[0], VALUE_INFINITE, sc < 0);
                set_special(&part[1], VALUE_INFINITE, ss < 0);
            } else {
                set_special(&part[0], VALUE_INFINITE, 0);
            }
        } else if (a_inf) {
            /* exp(-inf + i y): zeros, with cos's and sin's signs for a finite y */
            set_special(&part[0], VALUE_FINITE, b_plain && sc < 0);
            set_special(&part[1], VALUE_FINITE, b_plain ? ss < 0 : !b_nan && b->neg);
        }
        return 0;
    }
    if (fn == FN_EXPM1) {
        if (a_nan || b_nan || b_inf) return 0;
        if (!a->neg) {
            /* inf cos y - ..., and inf sin y: inf times a zero is NaN */
            set_special(&part[0], VALUE_INFINITE, b_plain && sc < 0);
            if (b_plain) set_special(&part[1], VALUE_INFINITE, ss < 0);
            return 0;
        }
        set_special(&part[1], VALUE_FINITE, b_plain ? ss < 0 : b->neg);
        return set_exact(&part[0], -1, 0);
    }
    if (fn == FN_SIGMOID) {
        if (a_inf && !a->neg) {
            set_special(&part[1], VALUE_FINITE, 0);
            return set_exact(&part[0], 1, 0);
        }
        if (a_inf && b_zero) {
            set_special(&part[0], VALUE_FINITE, 0);
            set_special(&part[1], VALUE_FINITE, 0);
        }
        return 0;
    }
    /* tanh */
    if (a_nan) {
        if (b_zero) set_special(&part[1], VALUE_FINITE, b->neg);
        return 0;
    }
    if (a_inf) {
        set_special(&part[1], VALUE_FINITE, b_plain ? ss < 0 : !b_nan && b->neg);
        return set_exact(&part[0], a->neg ? -1 : 1, 0);
    }
    if (a_zero) set_special(&part[0], VALUE_FINITE, a->neg);
    return 0;
}

/* One part written with its entry; *none where its enclosure must narrow. */
static int store_part(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                      const cpart *part, int64_t p, int *none, bigint *bits) {
    bigint zero;
    big_init(&zero);
    entry e;
    int rc;
    *none = 0;
    if (part->form == P_SPECIAL) {
        if (!(rc = floatfmt_encode(bits, out, part->kind, part->neg, &zero, 0, rnd, ovf))) rc = entry_value(&e, part->kind, part->neg, &zero, 0);
    } else if (part->form == P_EXACT) {
        bigint mag = big_magnitude(&part->at.m);
        if (!(rc = encode_dyad(bits, out, &part->at, rnd, ovf))) rc = entry_value(&e, VALUE_FINITE, part->at.m.neg, &mag, part->at.e);
    } else if (part->form == P_INTERVAL) {
        rc = decide_rounding(bits, &e, none, out, rnd, ovf, &part->x.lo, &part->x.hi, 0);
    } else {
        rc = offset_rounding(bits, &e, none, out, rnd, ovf, &part->at, &part->at, &part->x.lo, &part->x.hi, p, 0);
    }
    if (!rc && !*none) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    big_free(&zero);
    return rc;
}

/* The reference of elements i0 .. i1 - 1 of the function fn of complex values: two parts per element, the
   encodings and the exact entries. On EXACTREF_UNDECIDED *at is the element that was not decided within the cap. */
int complex_function_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *px, const unsigned char *x,
                               int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    value a, b;
    cpart part[2];
    cwork k;
    bigint bits;
    dyad_init(&a.v);
    dyad_init(&b.v);
    cpart_init(&part[0]);
    cpart_init(&part[1]);
    big_init(&bits);
    int rc = cwork_init(&k);
    int64_t first = out->man_bits + 17 > 144 ? out->man_bits + 17 : 144; /* an entry holds 128 bits */
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&a, px, x, 2 * i, x_big)) || (rc = part_read(&b, px, x, 2 * i + 1, x_big))) break;
        int finite = a.kind == VALUE_FINITE && b.kind == VALUE_FINITE, done = 0;
        for (int64_t p = first; !rc && !done; p *= 2) {
            int again, none[2] = {0, 0};
            if (p > cap) {
                rc = EXACTREF_UNDECIDED;
                break;
            }
            rc = finite ? finite_parts(part, &again, fn, &a, &b, p, &k) : special_parts(part, &again, fn, &a, &b, p, &k);
            if (rc || again) continue;
            for (int s = 0; !rc && s < 2; s++) rc = store_part(enc, flags, mids, 2 * (i - i0) + (size_t)s, out, size, rnd, ovf, &part[s], p, &none[s], &bits);
            done = !none[0] && !none[1];
        }
    }
    dyad_free(&a.v);
    dyad_free(&b.v);
    cpart_free(&part[0]);
    cpart_free(&part[1]);
    big_free(&bits);
    cwork_free(&k);
    return rc;
}

/* glibc's t = (int) ((M_MAX_EXP - 1) * M_LN2) in the format c, halved for ctanh ((int) of that product divided by 2):
   88 and 44 for float32, 709 and 354 for float64. M_LN2 is ln 2 rounded to nearest, which ln 2's enclosure gives
   once both ends round alike. */
static int glibc_t(const floatfmt *c, int halve, int64_t *t) {
    dyad lo, hi, v;
    value a, b;
    bigint bits;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&v);
    dyad_init(&a.v);
    dyad_init(&b.v);
    big_init(&bits);
    int rc = 0;
    for (int64_t p = c->man_bits + 33;; p *= 2) {
        if ((rc = ln2_bounds(&lo, &hi, p)) || (rc = normal_round(&a, &lo, c, 0, &bits)) || (rc = normal_round(&b, &hi, c, 0, &bits))) break;
        if (!dyad_cmp(&a.v, &b.v)) break;
    }
    if (!rc && !(rc = dyad_set_si(&v, c->emax, 0)) && !(rc = dyad_mul_exact(&v, &v, &a.v)) && !(rc = normal_round(&a, &v, c, 0, &bits)) && halve)
        rc = dyad_shift(&a.v, -1);
    if (!rc) {
        const dyad *r = &a.v;
        uint64_t m = r->m.n ? r->m.w[0] : 0;
        *t = r->e >= 0 ? (int64_t)(m << r->e) : (-r->e >= 64 ? 0 : (int64_t)(m >> -r->e));
    }
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&v);
    dyad_free(&a.v);
    dyad_free(&b.v);
    big_free(&bits);
    return rc;
}

/* ---- The models (the Complex inputs sections' The model): each platform's sequence of real library functions and
   rounded operations, evaluated on intervals. Every library function's value lies within Lemma 1 of the exact one
   for that function's ulps, and every operation's within Lemma 1 of a correct rounding or is left unrounded, which
   also holds a product fused into the sum that follows it. */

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

typedef struct {
    const floatfmt *compute;
    int64_t w;
    round_bound half, lib[L_COUNT];
    int none; /* a step may overflow, divide by zero or leave a function's domain: no bound */
    int inf[2]; /* exp's parts: FLAG_PLUS_INF or FLAG_MINUS_INF where the part is certainly that infinity, else 0 */
    int64_t t; /* glibc's t, past which cexp scales */
    ivl one, t0, t1, t2, t3, t4, t5, t6, t7;
    dyad d0, d1, d2, d3;
} cmodel;

static int cmodel_init(cmodel *m, const floatfmt *compute, int flush, const int64_t *units, int64_t w) {
    m->compute = compute;
    m->w = w;
    lean_init(&m->half);
    for (int i = 0; i < L_COUNT; i++) lean_init(&m->lib[i]);
    ivl *ivs[] = {&m->one, &m->t0, &m->t1, &m->t2, &m->t3, &m->t4, &m->t5, &m->t6, &m->t7};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_init(ivs[i]);
    dyad *ds[] = {&m->d0, &m->d1, &m->d2, &m->d3};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = iv_set(&m->one, 1, 0);
    for (int i = 0; !rc && i < L_COUNT; i++) rc = library_boundaries(&m->lib[i], &m->half, compute, flush, units[2 * i], units[2 * i + 1]);
    if (!rc) rc = glibc_t(compute, 0, &m->t);
    return rc;
}

static void cmodel_free(cmodel *m) {
    lean_free(&m->half);
    for (int i = 0; i < L_COUNT; i++) lean_free(&m->lib[i]);
    ivl *ivs[] = {&m->one, &m->t0, &m->t1, &m->t2, &m->t3, &m->t4, &m->t5, &m->t6, &m->t7};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_free(ivs[i]);
    dyad *ds[] = {&m->d0, &m->d1, &m->d2, &m->d3};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
}

/* one rounding of x to the compute format, or none */
static int rounded(cmodel *m, ivl *x) {
    int unb = 0, rc = lean_or_left(x, &m->half, m->w, &unb);
    if (unb) m->none = 1;
    return rc;
}

/* a library function's value within its ulps of a value in x */
static int library(cmodel *m, ivl *x, int which) {
    int unb = 0, rc = lean_or_left(x, &m->lib[which], m->w, &unb);
    if (unb) m->none = 1;
    return rc;
}

/* Whether rounding by b (one rounding, or a library value within its ulps) of a value in x may give an infinity
   (*may: Lemma 1 reaches past the largest finite value) and whether it must (*must: the least magnitude is past the
   largest finite value by more than Lemma 1's error there, so no finite value is within reach of it) */
static int overflow_by(const round_bound *b, int *may, int *must, const ivl *x) {
    dyad a, err;
    dyad_init(&a);
    dyad_init(&err);
    int unb = 0, rc = 0;
    *may = *must = 0;
    if (b->active) {
        if (!(rc = ends_magnitude(&a, &x->lo, &x->hi))) *may = lean_overflows(b, &a);
        /* the least magnitude: zero where x holds both signs */
        if (!rc && dyad_sign(&x->lo) <= 0 && dyad_sign(&x->hi) >= 0) rc = dyad_set_si(&a, 0, 0);
        else if (!rc) rc = dyad_sign(&x->lo) > 0 ? dyad_copy(&a, &x->lo) : dyad_abs(&a, &x->hi);
        if (!rc && !(rc = lean_error(&err, &b->largest, &b->largest, b, &unb)) && !(rc = dyad_add_exact(&err, &err, &b->largest)))
            *must = dyad_cmp(&a, &err) > 0;
    }
    dyad_free(&a);
    dyad_free(&err);
    return rc;
}

/* x rounded by b, as rounded() and library() round it, where no point of x may overflow; where every point must,
   *state is the infinity's sign (x of one sign) and x is left as it is; where some may, no bound (m->none) */
static int rounded_or_infinite(cmodel *m, ivl *x, const round_bound *b, int *state) {
    int may, must, unb = 0, rc = overflow_by(b, &may, &must, x);
    *state = 0;
    if (rc) return rc;
    if (must) {
        *state = dyad_sign(&x->lo) > 0 ? 1 : -1;
        return 0;
    }
    if (may) {
        m->none = 1;
        return 0;
    }
    rc = lean_or_left(x, b, m->w, &unb);
    if (unb) m->none = 1;
    return rc;
}

/* fl(a b) where a and b may each be an infinity (sa, sb: 0, or the infinity's sign): an infinity times a value of one
   sign, never zero, is an infinity; times one that may be zero, no bound; finite factors give their rounded product
   or an infinity by rounded_or_infinite */
static int m_mul_inf(cmodel *m, ivl *r, int *sr, const ivl *a, int sa, const ivl *b, int sb) {
    *sr = 0;
    if (sa || sb) {
        int ga = sa ? sa : iv_sign(a), gb = sb ? sb : iv_sign(b);
        if (!ga || !gb) m->none = 1;
        else *sr = ga * gb;
        return 0;
    }
    int rc = ivl_mul(r, a, b, m->w);
    return rc ? rc : rounded_or_infinite(m, r, &m->half, sr);
}

static int iv_hull(ivl *r, const ivl *x);

/* a part over the cases of a model: each case's value or infinity joined; an infinity beside a finite value or the
   other infinity has no bound */
static int part_join(cmodel *m, ivl *r, int *have, int *state, const ivl *v, int s) {
    if (s) {
        if (*have && *state != s) m->none = 1;
        *state = s;
        *have = 1;
        return 0;
    }
    if (*state) {
        m->none = 1;
        return 0;
    }
    int rc = *have ? iv_hull(r, v) : ivl_copy(r, v);
    *have = 1;
    return rc;
}

/* x as a library function receives it (exp.md, The model: the library rule): a value of C, so an operation's result
   (rounded, or left unrounded) or a library value is snapped inward to C's grid, which keeps every rounded value in it.
   The model's inputs are read as given, not through this. An interval with no value of C inside is left as it is. */
static int as_argument(cmodel *m, ivl *x) {
    dyad a, c;
    dyad_init(&a);
    dyad_init(&c);
    int rc = dyad_copy(&a, &x->lo);
    if (!rc && !(rc = dyad_copy(&c, &x->hi)) && !(rc = grid_end(&a, m->half.emin, m->half.mantissa, 1)) && !(rc = grid_end(&c, m->half.emin, m->half.mantissa, 0)) &&
        dyad_cmp(&a, &c) <= 0 && !(rc = dyad_copy(&x->lo, &a)))
        rc = dyad_copy(&x->hi, &c);
    dyad_free(&a);
    dyad_free(&c);
    return rc;
}

/* whether x is the point 0: C's Annex F gives a library function's exact value there (exp, cos, and cosh 1; hypot
   |the other part|; the odd functions, log1p, expm1, and atan2 at a positive x 0, which their exact value already is) */
static int iv_zero(const ivl *x) { return !dyad_sign(&x->lo) && !dyad_sign(&x->hi); }

static int m_add(cmodel *m, ivl *r, const ivl *a, const ivl *b) {
    int rc = ivl_add(r, a, b, m->w);
    return rc ? rc : rounded(m, r);
}

static int m_sub(cmodel *m, ivl *r, const ivl *a, const ivl *b) {
    int rc = ivl_sub(r, a, b, m->w);
    return rc ? rc : rounded(m, r);
}

static int m_mul(cmodel *m, ivl *r, const ivl *a, const ivl *b) {
    int rc = ivl_mul(r, a, b, m->w);
    return rc ? rc : rounded(m, r);
}

/* a product inside a two-term sum: rounded first, or fused into the sum and so not rounded. `rounded` holds both. */
static int m_product(cmodel *m, ivl *r, const ivl *a, const ivl *b) { return m_mul(m, r, a, b); }

static int m_div(cmodel *m, ivl *r, const ivl *a, const ivl *b) {
    if (!iv_sign(b)) {
        m->none = 1;
        return 0;
    }
    int rc = iv_div(r, a, b, m->w);
    return rc ? rc : rounded(m, r);
}

static int iv_hull(ivl *r, const ivl *x) {
    int rc = 0;
    if (dyad_cmp(&x->lo, &r->lo) < 0) rc = dyad_copy(&r->lo, &x->lo);
    if (!rc && dyad_cmp(&x->hi, &r->hi) > 0) rc = dyad_copy(&r->hi, &x->hi);
    return rc;
}

/* |x| over the interval */
static int iv_abs(ivl *r, const ivl *x) {
    if (dyad_sign(&x->lo) >= 0) return ivl_copy(r, x);
    if (dyad_sign(&x->hi) <= 0) return iv_neg(r, x);
    dyad t;
    dyad_init(&t);
    int rc = dyad_neg(&t, &x->lo);
    if (!rc) rc = dyad_copy(&r->hi, dyad_cmp(&t, &x->hi) > 0 ? &t : &x->hi);
    if (!rc) rc = dyad_set_si(&r->lo, 0, 0);
    dyad_free(&t);
    return rc;
}

/* exp at a point, rounded to the side: 0 or a point beyond every format past the saturation point */
static int p_exp(dyad *r, const dyad *x, int64_t w, int up) {
    if (dyad_sign(x) > 0 && top_bit(x) >= SATURATED) return dyad_set_si(r, 1, 4 * EXACT_LIMIT);
    return exp_clamped(r, x, w, up);
}

/* exp(x) - 1 at a point, rounded to the side */
static int p_expm1(dyad *r, const dyad *x, int64_t w, int up) {
    if (!x->m.n) return dyad_set_si(r, 0, 0);
    if (top_bit(x) >= SATURATED) {
        if (dyad_sign(x) > 0) return dyad_set_si(r, 1, 4 * EXACT_LIMIT);
        int rc = dyad_set_si(r, -1, 0);
        if (!rc && up) {
            dyad t;
            dyad_init(&t);
            if (!(rc = dyad_set_si(&t, 1, -w))) rc = dyad_add_exact(r, r, &t);
            dyad_free(&t);
        }
        return rc;
    }
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    int rc = expm1_bounds(&lo, &hi, x, w);
    if (!rc) rc = dyad_copy(r, up ? &hi : &lo);
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* sinh at a point a >= 0, rounded to the side: (A + A / (A + 1)) / 2 with A = exp(a) - 1 */
static int p_sinh(dyad *r, const dyad *a, int64_t w, int up) {
    if (!a->m.n) return dyad_set_si(r, 0, 0);
    if (top_bit(a) >= SATURATED) return dyad_set_si(r, 1, 4 * EXACT_LIMIT);
    dyad A, t, one;
    dyad_init(&A);
    dyad_init(&t);
    dyad_init(&one);
    int rc = p_expm1(&A, a, w, up);
    if (!rc && !(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_add(&t, &A, &one, w, !up)) && !(rc = dyad_div(&t, &A, &t, w, up)) && !(rc = dyad_add(r, &A, &t, w, up)))
        rc = dyad_shift(r, -1);
    dyad_free(&A);
    dyad_free(&t);
    dyad_free(&one);
    return rc;
}

/* cosh at a point a >= 0, rounded to the side: (E + 1 / E) / 2 with E = exp(a) */
static int p_cosh(dyad *r, const dyad *a, int64_t w, int up) {
    if (!a->m.n) return dyad_set_si(r, 1, 0);
    if (top_bit(a) >= SATURATED) return dyad_set_si(r, 1, 4 * EXACT_LIMIT);
    dyad E, F, t, one;
    dyad_init(&E);
    dyad_init(&F);
    dyad_init(&t);
    dyad_init(&one);
    /* E + 1 / E grows with E >= 1: its lower end from E's lower end, and its upper from E's upper */
    int rc = exp_end(&E, a, w, up);
    if (!rc && !(rc = dyad_set_si(&one, 1, 0)) && !(rc = exp_end(&F, a, w, !up)) && !(rc = dyad_div(&t, &one, &F, w, up)) && !(rc = dyad_add(r, &E, &t, w, up)))
        rc = dyad_shift(r, -1);
    dyad_free(&E);
    dyad_free(&F);
    dyad_free(&t);
    dyad_free(&one);
    return rc;
}

/* tanh at a point a >= 0, rounded to the side: A / (A + 2) with A = exp(2 a) - 1 */
static int p_tanh(dyad *r, const dyad *a, int64_t w, int up) {
    if (!a->m.n) return dyad_set_si(r, 0, 0);
    dyad A, t, two;
    dyad_init(&A);
    dyad_init(&t);
    dyad_init(&two);
    int rc = dyad_copy(&t, a);
    if (!rc) rc = dyad_shift(&t, 1);
    if (!rc && top_bit(&t) >= SATURATED) {
        rc = dyad_set_si(r, 1, 0); /* within 2**-EXACT_LIMIT below 1 */
        if (!rc && !up && !(rc = dyad_set_si(&two, -1, -w))) rc = dyad_add_exact(r, r, &two);
    } else if (!rc && !(rc = p_expm1(&A, &t, w, up)) && !(rc = dyad_set_si(&two, 2, 0)) && !(rc = dyad_add(&t, &A, &two, w, !up))) {
        rc = dyad_div(r, &A, &t, w, up);
    }
    dyad_free(&A);
    dyad_free(&t);
    dyad_free(&two);
    return rc;
}

/* An odd function that grows, from its values at points a >= 0: over x */
static int odd_range(ivl *r, const ivl *x, int64_t w, int (*at)(dyad *, const dyad *, int64_t, int)) {
    dyad a;
    dyad_init(&a);
    int rc = dyad_abs(&a, &x->lo), neg = dyad_sign(&x->lo) < 0;
    if (!rc && !(rc = at(&r->lo, &a, w, neg)) && neg) rc = dyad_neg(&r->lo, &r->lo);
    neg = dyad_sign(&x->hi) < 0;
    if (!rc && !(rc = dyad_abs(&a, &x->hi)) && !(rc = at(&r->hi, &a, w, !neg)) && neg) rc = dyad_neg(&r->hi, &r->hi);
    dyad_free(&a);
    return rc;
}

static int f_exp(cmodel *m, ivl *r, const ivl *x) {
    if (iv_zero(x)) return iv_set(r, 1, 0);
    int rc = p_exp(&r->lo, &x->lo, m->w, 0);
    if (!rc && !(rc = p_exp(&r->hi, &x->hi, m->w, 1)) && !(rc = library(m, r, L_EXP)) && dyad_sign(&r->lo) < 0) rc = dyad_set_si(&r->lo, 0, 0);
    return rc;
}

static int f_expm1(cmodel *m, ivl *r, const ivl *x) {
    int rc = p_expm1(&r->lo, &x->lo, m->w, 0);
    if (!rc && !(rc = p_expm1(&r->hi, &x->hi, m->w, 1))) rc = library(m, r, L_EXPM1);
    return rc;
}

/* log over x, or log1p (which = L_LOG1P) */
static int f_log(cmodel *m, ivl *r, const ivl *x, int which) {
    ivl u;
    ivl_init(&u);
    int rc = ivl_copy(&u, x);
    if (!rc && which == L_LOG1P && !(rc = dyad_add_exact(&u.lo, &x->lo, &m->one.lo))) rc = dyad_add_exact(&u.hi, &x->hi, &m->one.lo);
    if (!rc && dyad_sign(&u.lo) <= 0) {
        m->none = 1;
    } else if (!rc && !(rc = log_end(&r->lo, &u.lo, m->w, 0)) && !(rc = log_end(&r->hi, &u.hi, m->w, 1))) {
        rc = library(m, r, which);
    }
    ivl_free(&u);
    return rc;
}

static int f_cos_sin(cmodel *m, ivl *c, ivl *s, const ivl *y) {
    dyad cd[2], sd[2];
    for (int k = 0; k < 2; k++) {
        dyad_init(&cd[k]);
        dyad_init(&sd[k]);
    }
    int rc = cos_sin_range(cd, sd, &y->lo, &y->hi, m->w);
    if (!rc && c && iv_zero(y)) {
        rc = iv_set(c, 1, 0);
    } else if (!rc && c && !(rc = dyad_copy(&c->lo, &cd[0])) && !(rc = dyad_copy(&c->hi, &cd[1]))) {
        rc = library(m, c, L_COS);
    }
    if (!rc && s && !(rc = dyad_copy(&s->lo, &sd[0])) && !(rc = dyad_copy(&s->hi, &sd[1]))) rc = library(m, s, L_SIN);
    for (int k = 0; k < 2; k++) {
        dyad_free(&cd[k]);
        dyad_free(&sd[k]);
    }
    return rc;
}

/* tan over y: no bound across a pole; else it grows, and each end is sin / cos at that end */
static int f_tan(cmodel *m, ivl *r, const ivl *y) {
    dyad cd[2], sd[2];
    ivl c, s, q;
    for (int k = 0; k < 2; k++) {
        dyad_init(&cd[k]);
        dyad_init(&sd[k]);
    }
    ivl_init(&c);
    ivl_init(&s);
    ivl_init(&q);
    int rc = cos_sin_range(cd, sd, &y->lo, &y->hi, m->w);
    if (!rc && !(dyad_sign(&cd[0]) > 0 || dyad_sign(&cd[1]) < 0)) {
        m->none = 1;
    } else if (!rc) {
        for (int end = 0; !rc && end < 2; end++) {
            const dyad *at = end ? &y->hi : &y->lo;
            if ((rc = cos_sin_bounds(cd, sd, at, m->w)) || (rc = dyad_copy(&c.lo, &cd[0])) || (rc = dyad_copy(&c.hi, &cd[1])) || (rc = dyad_copy(&s.lo, &sd[0])) ||
                (rc = dyad_copy(&s.hi, &sd[1])))
                break;
            if (!iv_sign(&c)) {
                m->none = 1;
                break;
            }
            if (!(rc = iv_div(&q, &s, &c, m->w))) rc = dyad_copy(end ? &r->hi : &r->lo, end ? &q.hi : &q.lo);
        }
        if (!rc && !m->none) rc = library(m, r, L_TAN);
    }
    for (int k = 0; k < 2; k++) {
        dyad_free(&cd[k]);
        dyad_free(&sd[k]);
    }
    ivl_free(&c);
    ivl_free(&s);
    ivl_free(&q);
    return rc;
}

static int f_sinh(cmodel *m, ivl *r, const ivl *x) {
    int rc = odd_range(r, x, m->w, p_sinh);
    return rc ? rc : library(m, r, L_SINH);
}

static int f_tanh(cmodel *m, ivl *r, const ivl *x) {
    int rc = odd_range(r, x, m->w, p_tanh);
    return rc ? rc : library(m, r, L_TANH);
}

/* cosh over x: even, and it grows with |x| */
static int f_cosh(cmodel *m, ivl *r, const ivl *x) {
    if (iv_zero(x)) return iv_set(r, 1, 0);
    ivl a;
    ivl_init(&a);
    int rc = iv_abs(&a, x);
    if (!rc && !(rc = p_cosh(&r->lo, &a.lo, m->w, 0)) && !(rc = p_cosh(&r->hi, &a.hi, m->w, 1))) rc = library(m, r, L_COSH);
    ivl_free(&a);
    return rc;
}

/* sqrt over x, cut at zero; which is L_SQRT or -1 for a correctly rounded root */
static int f_sqrt(cmodel *m, ivl *r, const ivl *x, int which) {
    if (dyad_sign(&x->hi) < 0) {
        m->none = 1;
        return 0;
    }
    int rc = dyad_sign(&x->lo) <= 0 ? dyad_set_si(&r->lo, 0, 0) : dyad_sqrt(&r->lo, &x->lo, m->w, 0);
    if (!rc && !(rc = dyad_sqrt(&r->hi, &x->hi, m->w, 1))) rc = which < 0 ? rounded(m, r) : library(m, r, which);
    if (!rc && dyad_sign(&r->lo) < 0) rc = dyad_set_si(&r->lo, 0, 0);
    return rc;
}

/* hypot over the box, not rounded: sqrt(a**2 + b**2) grows with |a| and |b| */
static int exact_hypot(ivl *r, const ivl *a, const ivl *b, int64_t w) {
    ivl p, q, s;
    ivl_init(&p);
    ivl_init(&q);
    ivl_init(&s);
    int rc = iv_abs(&p, a);
    if (!rc && !(rc = iv_abs(&q, b)) && !(rc = ivl_mul(&p, &p, &p, w)) && !(rc = ivl_mul(&q, &q, &q, w)) && !(rc = ivl_add(&s, &p, &q, w)) &&
        !(rc = dyad_sqrt(&r->lo, &s.lo, w, 0)))
        rc = dyad_sqrt(&r->hi, &s.hi, w, 1);
    ivl_free(&p);
    ivl_free(&q);
    ivl_free(&s);
    return rc;
}

static int f_hypot(cmodel *m, ivl *r, const ivl *a, const ivl *b) {
    if (iv_zero(b)) return iv_abs(r, a);
    if (iv_zero(a)) return iv_abs(r, b);
    int rc = exact_hypot(r, a, b, m->w);
    if (!rc && !(rc = library(m, r, L_HYPOT)) && dyad_sign(&r->lo) < 0) rc = dyad_set_si(&r->lo, 0, 0);
    return rc;
}

/* atan2(y, x) over the box: the hull over its pieces by the signs of x and y. The whole circle where the box holds
   the origin, or reaches the negative real axis with a y that is not an exact zero (a zero there may carry either
   sign). b_neg is the sign bit of an exact zero y. */
static int f_atan2(cmodel *m, ivl *r, const ivl *y, const ivl *x, int b_neg) {
    ivl piece, pi;
    dyad zero, a_lo, a_hi, b_lo, b_hi;
    ivl_init(&piece);
    ivl_init(&pi);
    dyad *ds[] = {&zero, &a_lo, &a_hi, &b_lo, &b_hi};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = dyad_set_si(&zero, 0, 0), whole = 0, pieces = 0;
    int y_zero = !dyad_sign(&y->lo) && !dyad_sign(&y->hi), y_at_zero = dyad_sign(&y->lo) <= 0 && dyad_sign(&y->hi) >= 0;
    int x_at_zero = dyad_sign(&x->lo) <= 0 && dyad_sign(&x->hi) >= 0;
    if (!rc && ((x_at_zero && y_at_zero) || (!y_zero && y_at_zero && dyad_sign(&x->lo) < 0))) {
        if (!(rc = pi_bounds(&pi.lo, &pi.hi, m->w)) && !(rc = dyad_neg(&r->lo, &pi.hi))) rc = dyad_copy(&r->hi, &pi.hi);
        whole = 1;
    }
    for (int xs = 0; !rc && !whole && xs < 2; xs++) {
        /* x >= 0, then x <= 0; an x that only touches zero from below is the second piece's edge */
        if (xs ? dyad_sign(&x->lo) >= 0 : (dyad_sign(&x->hi) < 0 || (!dyad_sign(&x->hi) && dyad_sign(&x->lo) < 0))) continue;
        if ((rc = dyad_copy(&a_lo, xs ? &x->lo : dmax(&x->lo, &zero))) || (rc = dyad_copy(&a_hi, xs ? dmin(&x->hi, &zero) : &x->hi))) break;
        for (int ys = 0; !rc && ys < 2; ys++) {
            /* y >= 0, then y <= 0: an exact zero y by its sign bit */
            if (y_zero ? ys != (b_neg != 0) : (ys ? dyad_sign(&y->lo) >= 0 : dyad_sign(&y->hi) <= 0)) continue;
            if (ys) {
                if ((rc = dyad_neg(&b_lo, dmin(&y->hi, &zero))) || (rc = dyad_neg(&b_hi, &y->lo))) break;
            } else if ((rc = dyad_copy(&b_lo, dmax(&y->lo, &zero))) || (rc = dyad_copy(&b_hi, &y->hi))) {
                break;
            }
            if ((rc = atan2_range(&piece.lo, &piece.hi, &a_lo, &a_hi, &b_lo, &b_hi, m->w)) || (ys && (rc = iv_neg(&piece, &piece)))) break;
            rc = pieces ? iv_hull(r, &piece) : ivl_copy(r, &piece);
            pieces++;
        }
    }
    if (!rc && !whole && !pieces) m->none = 1;
    if (!rc && !m->none) rc = library(m, r, L_ATAN2);
    ivl_free(&piece);
    ivl_free(&pi);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

#define TRY(e)                                                                                                                                       \
    do {                                                                                                                                             \
        if ((rc = (e))) goto done;                                                                                                                   \
    } while (0)

/* r joins x where on; *have counts the joined */
static int join_if(ivl *r, int *have, int on, const ivl *x) {
    if (!on) return 0;
    int rc = *have ? iv_hull(r, x) : ivl_copy(r, x);
    *have += 1;
    return rc;
}

/* max(|x|) and min(|x|) over an interval */
static int iv_reach(dyad *least, dyad *greatest, const ivl *x) {
    ivl a;
    ivl_init(&a);
    int rc = iv_abs(&a, x);
    if (!rc && !(rc = dyad_copy(least, &a.lo))) rc = dyad_copy(greatest, &a.hi);
    ivl_free(&a);
    return rc;
}

/* 1 / (c + i d) by Smith's method (c10's complex division of 1): with the larger part P and the smaller q,
   rat = fl(q / P), den = <q rat + P>, and the two parts 1 / den and -rat / den, the second by a product with the
   rounded reciprocal or, with divide, by a division. Both branches where either part may be the larger. A den
   certainly past the format is an infinity, and both parts are then zeros. */
static int smith(cmodel *m, ivl *re, ivl *im, const ivl *c, const ivl *d, int divide) {
    ivl rat, den, inv, t, a, b;
    ivl *all[] = {&rat, &den, &inv, &t, &a, &b};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    dyad c_lo, c_hi, d_lo, d_hi;
    dyad *ds[] = {&c_lo, &c_hi, &d_lo, &d_hi};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc, have_re = 0, have_im = 0, inf;
    TRY(iv_reach(&c_lo, &c_hi, c));
    TRY(iv_reach(&d_lo, &d_hi, d));
    if (dyad_cmp(&c_hi, &d_lo) >= 0) {
        /* |c| >= |d| */
        TRY(m_div(m, &rat, d, c));
        if (m->none) goto done;
        TRY(m_product(m, &t, d, &rat));
        TRY(ivl_add(&den, c, &t, m->w));
        TRY(rounded_or_infinite(m, &den, &m->half, &inf));
        if (m->none) goto done;
        if (inf) {
            TRY(iv_set(&inv, 0, 0));
            TRY(iv_set(&t, 0, 0));
        } else {
            TRY(m_div(m, &inv, &m->one, &den));
            if (m->none) goto done;
            TRY(divide ? m_div(m, &t, &rat, &den) : m_mul(m, &t, &rat, &inv));
        }
        TRY(iv_neg(&t, &t));
        TRY(join_if(re, &have_re, 1, &inv));
        TRY(join_if(im, &have_im, 1, &t));
    }
    if (dyad_cmp(&c_lo, &d_hi) < 0) {
        /* |c| < |d| */
        TRY(m_div(m, &rat, c, d));
        if (m->none) goto done;
        TRY(m_product(m, &t, c, &rat));
        TRY(ivl_add(&den, d, &t, m->w));
        TRY(rounded_or_infinite(m, &den, &m->half, &inf));
        if (m->none) goto done;
        if (inf) {
            TRY(iv_set(&inv, 0, 0));
            TRY(iv_set(&t, 0, 0));
        } else {
            TRY(m_div(m, &inv, &m->one, &den));
            if (m->none) goto done;
            TRY(divide ? m_div(m, &t, &rat, &den) : m_mul(m, &t, &rat, &inv));
        }
        TRY(iv_neg(&inv, &inv));
        TRY(join_if(re, &have_re, 1, &t));
        TRY(join_if(im, &have_im, 1, &inv));
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* (a + i b) / (c + i d) as c10's complex division computes it (complex.h, operator/=): with |c| >= |d|,
   rat = fl(d / c), scl = fl(1 / <c + d rat>), and the parts fl(<a + b rat> scl) and fl(<b - a rat> scl); otherwise
   rat = fl(c / d), scl = fl(1 / <d + c rat>), and fl(<a rat + b> scl) and fl(<b rat - a> scl). Both branches where
   either part of the divisor may be the larger. smith is its case a = 1, b = 0. */
static int c10_quotient(cmodel *m, ivl *re, ivl *im, const ivl *a, const ivl *b, const ivl *c, const ivl *d) {
    ivl rat, scl, t;
    ivl *all[] = {&rat, &scl, &t};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    dyad c_lo, c_hi, d_lo, d_hi;
    dyad *ds[] = {&c_lo, &c_hi, &d_lo, &d_hi};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc, have_re = 0, have_im = 0;
    TRY(iv_reach(&c_lo, &c_hi, c));
    TRY(iv_reach(&d_lo, &d_hi, d));
    for (int wide = 1; wide >= 0; wide--) {
        /* wide: |c| >= |d|, the divisor's real part the larger */
        if (wide ? dyad_cmp(&c_hi, &d_lo) < 0 : dyad_cmp(&c_lo, &d_hi) >= 0) continue;
        const ivl *P = wide ? c : d, *Q = wide ? d : c;
        TRY(m_div(m, &rat, Q, P));
        if (m->none) goto done;
        TRY(m_product(m, &t, Q, &rat));
        TRY(m_add(m, &t, P, &t));
        TRY(m_div(m, &scl, &m->one, &t));
        if (m->none) goto done;
        /* real part: a + b rat, or a rat + b */
        TRY(m_product(m, &t, wide ? b : a, &rat));
        TRY(m_add(m, &t, wide ? a : b, &t));
        TRY(m_mul(m, &t, &t, &scl));
        TRY(join_if(re, &have_re, 1, &t));
        /* imaginary part: b - a rat, or b rat - a */
        TRY(m_product(m, &t, wide ? a : b, &rat));
        TRY(wide ? m_sub(m, &t, b, &t) : m_sub(m, &t, &t, a));
        TRY(m_mul(m, &t, &t, &scl));
        TRY(join_if(im, &have_im, 1, &t));
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* The real part of glibc's complex log over the box, for the larger part's magnitude in A and the smaller's in B:
   the hull of every branch a point of the box selects (s_clog_template.c:40-100; log.md, Complex inputs). */
static int clog_branches(cmodel *m, ivl *r, int *have, const ivl *A, const ivl *B) {
    const floatfmt *f = m->compute;
    ivl p, q, t, v, s;
    ivl *all[] = {&p, &q, &t, &v, &s};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    dyad eps, half, two, edge;
    dyad *ds[] = {&eps, &half, &two, &edge};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc;
    TRY(dyad_set_si(&eps, 1, -f->man_bits));
    TRY(dyad_set_si(&half, 1, -1));
    TRY(dyad_set_si(&two, 2, 0));
    int a_at_one = dyad_cmp(&A->lo, &m->one.lo) <= 0 && dyad_cmp(&A->hi, &m->one.lo) >= 0;
    int a_above = dyad_cmp(&A->hi, &m->one.lo) > 0 && dyad_cmp(&A->lo, &two) < 0, a_below = dyad_cmp(&A->lo, &m->one.lo) < 0 && dyad_cmp(&A->hi, &half) >= 0;
    /* s = a**2 + b**2 as the kernel compares it with 1/2: within a relative 2**-20 of the exact sum, which is taken here
       (no rounding of its own: past the range it only decides branches) */
    TRY(ivl_mul(&p, A, A, m->w));
    TRY(ivl_mul(&q, B, B, m->w));
    TRY(ivl_add(&s, &p, &q, m->w));
    TRY(dyad_set_si(&edge, (1 << 20) + 2, -20));
    int s_above = 1, s_below;
    {
        dyad lim;
        dyad_init(&lim);
        rc = dyad_mul_exact(&lim, &half, &edge);
        s_below = !rc && dyad_cmp(&s.lo, &lim) < 0;
        if (!rc && !(rc = dyad_set_si(&edge, (1 << 20) - 2, -20)) && !(rc = dyad_mul_exact(&lim, &half, &edge))) s_above = dyad_cmp(&s.hi, &lim) >= 0;
        dyad_free(&lim);
        if (rc) goto done;
    }
    int saved = m->none;
    if (a_at_one) {
        /* a == 1: log1p(fl(b b)) / 2 */
        m->none = 0;
        TRY(m_mul(m, &t, B, B));
        TRY(as_argument(m, &t));
        TRY(f_log(m, &v, &t, L_LOG1P));
        if (!m->none) {
            TRY(iv_shift(&v, -1));
            TRY(join_if(r, have, 1, &v));
        }
        saved |= m->none;
    }
    if ((a_above && dyad_cmp(&B->lo, &m->one.lo) < 0) || (a_below && dyad_cmp(&B->lo, &eps) < 0)) {
        /* d = fl(fl(a - 1) fl(a + 1)), and <b b + d> where b is not below eps: log1p(d) / 2 */
        m->none = 0;
        TRY(m_sub(m, &p, A, &m->one));
        TRY(m_add(m, &t, A, &m->one));
        TRY(m_mul(m, &p, &p, &t));
        TRY(ivl_copy(&t, &p));
        if (a_above && dyad_cmp(&B->hi, &eps) >= 0) {
            TRY(m_product(m, &q, B, B));
            TRY(m_add(m, &v, &p, &q));
            TRY(iv_hull(&t, &v));
        }
        TRY(as_argument(m, &t));
        TRY(f_log(m, &v, &t, L_LOG1P));
        if (!m->none) {
            TRY(iv_shift(&v, -1));
            TRY(join_if(r, have, 1, &v));
        }
        saved |= m->none;
    }
    if (a_below && s_above) {
        /* d = a**2 + b**2 - 1 rounded once: it grows with a and b */
        m->none = 0;
        TRY(dyad_mul_exact(&t.lo, &A->lo, &A->lo));
        TRY(dyad_mul_exact(&m->d0, &B->lo, &B->lo));
        TRY(dyad_add_exact(&t.lo, &t.lo, &m->d0));
        TRY(dyad_set_si(&m->d1, -1, 0));
        TRY(dyad_add_exact(&t.lo, &t.lo, &m->d1));
        TRY(dyad_mul_exact(&t.hi, &A->hi, &A->hi));
        TRY(dyad_mul_exact(&m->d0, &B->hi, &B->hi));
        TRY(dyad_add_exact(&t.hi, &t.hi, &m->d0));
        TRY(dyad_add_exact(&t.hi, &t.hi, &m->d1));
        TRY(rounded(m, &t));
        TRY(as_argument(m, &t));
        TRY(f_log(m, &v, &t, L_LOG1P));
        if (!m->none) {
            TRY(iv_shift(&v, -1));
            TRY(join_if(r, have, 1, &v));
        }
        saved |= m->none;
    }
    if (dyad_cmp(&A->hi, &two) >= 0 || dyad_cmp(&A->lo, &half) < 0 || dyad_cmp(&B->hi, &m->one.lo) >= 0 || (a_below && s_below)) {
        /* glibc's last branch, log(hypot(a, b)); with the parts scaled first, by 2**-1 past half the largest value (b to
           0 below twice the smallest normal number) or by 2**p (p the precision) with both below the smallest normal
           number, fl(log(hypot(a', b')) - fl(scale ln 2)), ln 2 as C holds it (M_LN2): each case a point of the box may
           take */
        TRY(floatfmt_threshold(&m->d0, &m->d1, f)); /* d1: the largest finite value */
        TRY(dyad_shift(&m->d1, -1));
        TRY(dyad_set_si(&m->d2, 1, f->emin));
        int up = dyad_cmp(&A->hi, &m->d1) > 0, down = dyad_cmp(&A->lo, &m->d2) < 0 && dyad_cmp(&B->lo, &m->d2) < 0;
        int plain = dyad_cmp(&A->lo, &m->d1) <= 0 && !(dyad_cmp(&A->hi, &m->d2) < 0 && dyad_cmp(&B->hi, &m->d2) < 0);
        for (int k = 0; k < 3; k++) {
            if (!(k == 0 ? plain : k == 1 ? up : down)) continue;
            m->none = 0;
            int64_t scale = k == 0 ? 0 : k == 1 ? -1 : f->man_bits + 1;
            TRY(ivl_copy(&p, A));
            TRY(ivl_copy(&q, B));
            if (scale) {
                TRY(iv_shift(&p, scale));
                TRY(iv_shift(&q, scale));
            }
            if (k == 1) {
                /* b below twice the smallest normal number (somewhere in the box) is 0 there */
                TRY(dyad_set_si(&m->d3, 1, f->emin + 1));
                if (dyad_cmp(&B->hi, &m->d3) < 0) TRY(iv_set(&q, 0, 0));
                else if (dyad_cmp(&B->lo, &m->d3) < 0) TRY(dyad_set_si(&q.lo, 0, 0));
            }
            TRY(f_hypot(m, &t, &p, &q));
            if (dyad_sign(&t.lo) <= 0) {
                m->none = 1;
            } else {
                TRY(as_argument(m, &t));
                TRY(f_log(m, &v, &t, L_LOG));
                if (!m->none && scale) {
                    /* fl(scale M_LN2), then the difference rounded */
                    value ln2;
                    bigint bits;
                    dyad_init(&ln2.v);
                    big_init(&bits);
                    if (!(rc = dyad_set_si(&m->d3, INT64_C(0x58B90BFBE8E7BCD5), -63)) && !(rc = normal_round(&ln2, &m->d3, f, 0, &bits)) &&
                        !(rc = iv_set(&s, scale, 0)) && !(rc = dyad_copy(&p.lo, &ln2.v)))
                        rc = dyad_copy(&p.hi, &ln2.v);
                    dyad_free(&ln2.v);
                    big_free(&bits);
                    if (rc) goto done;
                    TRY(m_mul(m, &q, &s, &p));
                    TRY(m_sub(m, &v, &v, &q));
                }
            }
            if (!m->none) TRY(join_if(r, have, 1, &v));
            saved |= m->none;
        }
    }
    m->none = saved;
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

static int msvc_log_branches(cmodel *m, ivl *r, int *have, const ivl *A, const ivl *B);

/* log's real part by the method: 0 glibc's branches, 1 log(hypot), 2 log(sqrt(<x x + y y>)), 3 MSVC's _Log_hypot */
static int clog_real(cmodel *m, ivl *r, const ivl *X, const ivl *Y, int method) {
    ivl A, B, t;
    ivl_init(&A);
    ivl_init(&B);
    ivl_init(&t);
    int rc, have = 0;
    TRY(iv_abs(&A, X));
    TRY(iv_abs(&B, Y));
    if (method == 1) {
        TRY(f_hypot(m, &t, &A, &B));
        TRY(as_argument(m, &t));
        if (dyad_sign(&t.lo) <= 0) m->none = 1;
        else TRY(f_log(m, r, &t, L_LOG));
    } else if (method == 2) {
        TRY(m_product(m, &t, &A, &A));
        TRY(m_product(m, &m->t7, &B, &B));
        TRY(m_add(m, &t, &t, &m->t7));
        TRY(as_argument(m, &t));
        TRY(f_sqrt(m, &t, &t, L_SQRT));
        TRY(as_argument(m, &t));
        if (dyad_sign(&t.lo) <= 0) m->none = 1;
        else TRY(f_log(m, r, &t, L_LOG));
    } else {
        /* either part may be the larger */
        if (dyad_cmp(&A.hi, &B.lo) >= 0) TRY((method == 3 ? msvc_log_branches : clog_branches)(m, r, &have, &A, &B));
        if (dyad_cmp(&B.hi, &A.lo) > 0) TRY((method == 3 ? msvc_log_branches : clog_branches)(m, r, &have, &B, &A));
        if (!have) m->none = 1;
    }
done:
    ivl_free(&A);
    ivl_free(&B);
    ivl_free(&t);
    return rc;
}

/* glibc's cexp (s_cexp_template.c), finite parts: with c = cos y and s = sin y, for x <= t (exp.md, Complex inputs)
   (fl(exp(x) c), fl(exp(x) s)); past t, c and s each times E = exp(t) and x' = fl(x - t), then again past t
   (x'' = fl(x' - t)), and the parts fl(exp(x'') c'') or, past t a third time, fl(MAX c''). A product past the
   format is an infinity of its sign (st[0], st[1]). Each case a point of the box may take, joined. */
static int m_cexp(cmodel *m, ivl *re, ivl *im, const ivl *X, const ivl *Y, int *st) {
    ivl e, c, s, u, x, x2, c1, s1, c2, s2, a, b, big;
    ivl *all[] = {&e, &c, &s, &u, &x, &x2, &c1, &s1, &c2, &s2, &a, &b, &big};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    int rc, have[2] = {0, 0}, sa, sb, sc1, ss1, sc2, ss2;
    st[0] = st[1] = 0;
    TRY(f_cos_sin(m, &c, &s, Y));
    TRY(iv_set(&u, m->t, 0));
    if (dyad_cmp(&X->lo, &u.lo) <= 0) {
        /* x <= t */
        TRY(ivl_copy(&x, X));
        if (dyad_cmp(&x.hi, &u.lo) > 0) TRY(dyad_copy(&x.hi, &u.lo));
        TRY(f_exp(m, &e, &x));
        TRY(m_mul_inf(m, &a, &sa, &e, 0, &c, 0));
        TRY(m_mul_inf(m, &b, &sb, &e, 0, &s, 0));
        TRY(part_join(m, re, &have[0], &st[0], &a, sa));
        TRY(part_join(m, im, &have[1], &st[1], &b, sb));
    }
    if (dyad_cmp(&X->hi, &u.lo) > 0) {
        /* past t: x' = fl(x - t), c and s times E */
        TRY(ivl_copy(&x, X));
        if (dyad_cmp(&x.lo, &u.lo) < 0) TRY(dyad_copy(&x.lo, &u.lo));
        TRY(f_exp(m, &e, &u));
        TRY(m_sub(m, &x, &x, &u));
        TRY(m_mul_inf(m, &c1, &sc1, &c, 0, &e, 0));
        TRY(m_mul_inf(m, &s1, &ss1, &s, 0, &e, 0));
        if (dyad_cmp(&x.lo, &u.lo) <= 0) {
            TRY(ivl_copy(&x2, &x));
            if (dyad_cmp(&x2.hi, &u.lo) > 0) TRY(dyad_copy(&x2.hi, &u.lo));
            TRY(as_argument(m, &x2));
            TRY(f_exp(m, &a, &x2));
            TRY(m_mul_inf(m, &b, &sb, &a, 0, &s1, ss1));
            TRY(m_mul_inf(m, &a, &sa, &a, 0, &c1, sc1));
            TRY(part_join(m, re, &have[0], &st[0], &a, sa));
            TRY(part_join(m, im, &have[1], &st[1], &b, sb));
        }
        if (dyad_cmp(&x.hi, &u.lo) > 0) {
            /* past t again: x'' = fl(x' - t), c' and s' times E */
            if (dyad_cmp(&x.lo, &u.lo) < 0) TRY(dyad_copy(&x.lo, &u.lo));
            TRY(m_sub(m, &x, &x, &u));
            TRY(m_mul_inf(m, &c2, &sc2, &c1, sc1, &e, 0));
            TRY(m_mul_inf(m, &s2, &ss2, &s1, ss1, &e, 0));
            if (dyad_cmp(&x.lo, &u.lo) <= 0) {
                TRY(ivl_copy(&x2, &x));
                if (dyad_cmp(&x2.hi, &u.lo) > 0) TRY(dyad_copy(&x2.hi, &u.lo));
                TRY(as_argument(m, &x2));
                TRY(f_exp(m, &big, &x2));
            } else {
                /* past t a third time: the largest finite value */
                TRY(floatfmt_threshold(&m->d0, &m->d1, m->compute));
                TRY(dyad_copy(&big.lo, &m->d1));
                TRY(dyad_copy(&big.hi, &m->d1));
            }
            if (dyad_cmp(&x.lo, &u.lo) <= 0 && dyad_cmp(&x.hi, &u.lo) > 0) {
                /* both: exp(x'') for x'' <= t, and MAX, as one factor between them */
                TRY(floatfmt_threshold(&m->d0, &m->d1, m->compute));
                if (dyad_cmp(&big.hi, &m->d1) < 0) TRY(dyad_copy(&big.hi, &m->d1));
            }
            TRY(m_mul_inf(m, &a, &sa, &big, 0, &c2, sc2));
            TRY(m_mul_inf(m, &b, &sb, &big, 0, &s2, ss2));
            TRY(part_join(m, re, &have[0], &st[0], &a, sa));
            TRY(part_join(m, im, &have[1], &st[1], &b, sb));
        }
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    return rc;
}

/* ---- MSVC's sequences (microsoft/STL: stl/inc/complex, stl/src/xexp.cpp and xsinh.cpp), as PyTorch's Windows CPU
   kernels compute exp, log, and tanh of complex values (exp.md, log.md, tanh.md: Windows) */

static int iv_widen(ivl *x, int64_t e);

/* E(x, c) = c e^x over the box, as MSVC's _FExp and _Exp compute it: one library value of the exact product, within
   exp's ulps. The routines round q 2 c (q near e^g, 2 q in (1.41, 2.83)) before scaling it by 2^k: where c is below
   the smallest normal number that rounding is to the subnormal grid, within half its spacing of q 2 c, so as if c
   were within that much of itself; c is widened by it there. A zero c the routine returns as it is; past the format
   it returns an infinity of c's sign (*state, by rounded_or_infinite). */
static int f_exp_times(cmodel *m, ivl *r, int *state, const ivl *X, const ivl *C) {
    ivl e, c;
    ivl_init(&e);
    ivl_init(&c);
    dyad tiny, neg;
    dyad_init(&tiny);
    dyad_init(&neg);
    int rc = ivl_copy(&c, C);
    /* a zero c is the routine's own result, never rounded */
    int zero = !dyad_sign(&c.lo) && !dyad_sign(&c.hi);
    if (!rc && !zero && !(rc = dyad_set_si(&tiny, 1, m->compute->emin)) && !(rc = dyad_neg(&neg, &tiny)) && dyad_cmp(&c.lo, &tiny) < 0 &&
        dyad_cmp(&c.hi, &neg) > 0)
        rc = iv_widen(&c, m->compute->emin - m->compute->man_bits - 1);
    *state = 0;
    if (!rc && !(rc = p_exp(&e.lo, &X->lo, m->w, 0)) && !(rc = p_exp(&e.hi, &X->hi, m->w, 1)) && !(rc = ivl_mul(r, &e, &c, m->w)))
        rc = rounded_or_infinite(m, r, &m->lib[L_EXP], state);
    ivl_free(&e);
    ivl_free(&c);
    dyad_free(&tiny);
    dyad_free(&neg);
    return rc;
}

/* MSVC's exp: (E(x, cos y), E(x, sin y)), each an infinity of its sign past the format (st[0], st[1]) */
static int m_msvc_exp(cmodel *m, ivl *re, ivl *im, const ivl *X, const ivl *Y, int *st) {
    ivl c, s;
    ivl_init(&c);
    ivl_init(&s);
    int rc = f_cos_sin(m, &c, &s, Y);
    if (!rc && !(rc = as_argument(m, &c)) && !(rc = as_argument(m, &s)) && !(rc = f_exp_times(m, re, &st[0], X, &c))) rc = f_exp_times(m, im, &st[1], X, &s);
    ivl_free(&c);
    ivl_free(&s);
    return rc;
}

/* Metal's exp (UnaryKernel.metal's exp_): E = fl(exp(x)) one library value with no scaling, an infinity past the
   format (exp.md, products), then (fl(E cos y), fl(E sin y)), or (E, 0) where y = 0; a part past the format is an
   infinity of its sign (st[0], st[1]) */
static int m_metal_exp(cmodel *m, ivl *re, ivl *im, const ivl *X, const ivl *Y, int *st) {
    ivl e, c, s;
    ivl_init(&e);
    ivl_init(&c);
    ivl_init(&s);
    int rc, se = 0;
    st[0] = st[1] = 0;
    if (iv_zero(X)) {
        TRY(iv_set(&e, 1, 0));
    } else {
        TRY(p_exp(&e.lo, &X->lo, m->w, 0));
        TRY(p_exp(&e.hi, &X->hi, m->w, 1));
        TRY(rounded_or_infinite(m, &e, &m->lib[L_EXP], &se));
        if (!se && dyad_sign(&e.lo) < 0) TRY(dyad_set_si(&e.lo, 0, 0));
    }
    if (m->none) goto done;
    if (iv_zero(Y)) {
        /* the short cut: (E, 0) */
        st[0] = se;
        TRY(ivl_copy(re, &e));
        TRY(iv_set(im, 0, 0));
        goto done;
    }
    TRY(f_cos_sin(m, &c, &s, Y));
    TRY(m_mul_inf(m, re, &st[0], &e, se, &c, 0));
    TRY(m_mul_inf(m, im, &st[1], &e, se, &s, 0));
done:
    ivl_free(&e);
    ivl_free(&c);
    ivl_free(&s);
    return rc;
}

/* x widened by r on each side */
static int iv_widen_by(ivl *x, const dyad *r) {
    dyad d;
    dyad_init(&d);
    int rc = dyad_neg(&d, r);
    if (!rc && !(rc = dyad_add_exact(&x->lo, &x->lo, &d))) rc = dyad_add_exact(&x->hi, &x->hi, r);
    dyad_free(&d);
    return rc;
}

/* x widened by 2**e on each side */
static int iv_widen(ivl *x, int64_t e) {
    dyad d;
    dyad_init(&d);
    int rc = dyad_set_si(&d, 1, e);
    if (!rc) rc = iv_widen_by(x, &d);
    dyad_free(&d);
    return rc;
}

/* MSVC's _Logp1: log(1 + v) over V, the hull of the branches V reaches: fl(log(fl(1 + v))) for v <= -0.5 or v >= 2;
   fl(v - fl(fl(0.5 v) v)) below the format's epsilon in magnitude; else fl(log(s0) + fl(s1 / s0)) with s0 + s1 = 1 + v
   exactly, within 2**(1 - 2p) of log(1 + v) but for log's and the sum's roundings (p the precision): |s1 / s0| <= 2**-p,
   log(s0) + s1 / s0 - log(1 + v) = s1 / s0 - log(1 + s1 / s0) is below 2**(-2p - 1) (1 + 2**-p), and fl(s1 / s0) is
   within 2**(-2p) of s1 / s0. log's error is at log(s0), within 2**(1 - p) of log(1 + v), so it is taken at the
   largest magnitude that reach gives (lean_error). */
static int msvc_logp1(cmodel *m, ivl *r, int *have, const ivl *V) {
    const int64_t p = m->compute->man_bits + 1;
    ivl t, u, v;
    ivl_init(&t);
    ivl_init(&u);
    ivl_init(&v);
    dyad half, two, eps, neps, err;
    dyad *ds[] = {&half, &two, &eps, &neps, &err};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc, saved = m->none;
    TRY(dyad_set_si(&half, -1, -1)); /* -0.5 */
    TRY(dyad_set_si(&two, 2, 0));
    TRY(dyad_set_si(&eps, 1, 1 - p)); /* the format's epsilon */
    TRY(dyad_neg(&neps, &eps));
    int below = dyad_cmp(&V->lo, &half) <= 0, above = dyad_cmp(&V->hi, &two) >= 0;
    int tiny = dyad_cmp(&V->lo, &eps) < 0 && dyad_cmp(&V->hi, &neps) > 0;
    /* the middle: some v in (-0.5, 2) with |v| >= epsilon */
    int middle = dyad_cmp(&V->hi, &half) > 0 && dyad_cmp(&V->lo, &two) < 0 && (dyad_cmp(&V->hi, &eps) >= 0 || dyad_cmp(&V->lo, &neps) <= 0);
    if (below || above) {
        m->none = 0;
        TRY(m_add(m, &u, &m->one, V));
        TRY(as_argument(m, &u));
        TRY(f_log(m, &v, &u, L_LOG));
        if (!m->none) TRY(join_if(r, have, 1, &v));
        saved |= m->none;
    }
    if (tiny) {
        m->none = 0;
        TRY(iv_set(&t, 1, -1));
        TRY(m_mul(m, &t, &t, V));
        TRY(m_mul(m, &t, &t, V));
        TRY(m_sub(m, &v, V, &t));
        if (!m->none) TRY(join_if(r, have, 1, &v));
        saved |= m->none;
    }
    if (middle) {
        m->none = 0;
        TRY(dyad_add_exact(&u.lo, &V->lo, &m->one.lo));
        TRY(dyad_add_exact(&u.hi, &V->hi, &m->one.lo));
        if (dyad_sign(&u.lo) <= 0) {
            m->none = 1;
        } else {
            /* log of the exact 1 + v, widened by 2**(1 - 2p), then by log's error over the values log(s0) may take */
            int unb = 0;
            TRY(log_end(&v.lo, &u.lo, m->w, 0));
            TRY(log_end(&v.hi, &u.hi, m->w, 1));
            TRY(iv_widen(&v, 1 - 2 * p));
            TRY(ivl_copy(&t, &v));
            TRY(iv_widen(&t, 1 - p));
            TRY(lean_error(&err, &t.lo, &t.hi, &m->lib[L_LOG], &unb));
            if (unb) m->none = 1;
            else {
                TRY(iv_widen_by(&v, &err));
                TRY(rounded(m, &v));
                TRY(join_if(r, have, 1, &v));
            }
        }
        saved |= m->none;
    }
    m->none = saved;
done:
    ivl_free(&t);
    ivl_free(&u);
    ivl_free(&v);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}
/* the result of msvc_logp1 over V, halved and rounded, joined into r */
static int msvc_half_logp1(cmodel *m, ivl *r, int *have, const ivl *V) {
    ivl v;
    ivl_init(&v);
    int rc, got = 0;
    TRY(msvc_logp1(m, &v, &got, V));
    if (got && !m->none) {
        TRY(iv_shift(&v, -1));
        TRY(rounded(m, &v));
        TRY(join_if(r, have, 1, &v));
    }
done:
    ivl_free(&v);
    return rc;
}

/* MSVC's _Log_hypot over the box, for the larger part's magnitude in A and the smaller's in B: the hull of every
   branch a point of the box selects. log(a) where b is 0; for a in (tiny, huge) (the constants of stl/inc/complex for
   float, and for double in any other compute format), 0.5 _Logp1(fl(b b)) where a is 1, else with n = <fl(a a) + fl(b b)>,
   0.5 _Logp1(a a + b b - 1) where 0.5 < n < 3, else 0.5 log(n), an exact a = 1 returning at its own branch; otherwise
   a and b scaled by 2**-e (e = ilogb(a)) and fl(fl(fl(0.5 log(<a' a' + b' b'>)) + fl(e c_l)) + fl(e c_m)) with
   ln 2 = c_m + c_l. v = a a + b b - 1 is the exact value rounded to double, within 2**-53 |v| of it, then to float
   (float), or a double-word sum within 2**-106 (a a + 3 |a a - 1| + 2 b b + |v|) of it, rounded once (double); the
   model widens the exact v by that much (twice it for double) and rounds it once. */
static int msvc_log_branches(cmodel *m, ivl *r, int *have, const ivl *A, const ivl *B) {
    const floatfmt *f = m->compute;
    const int single = f->man_bits <= 23;
    ivl bb, n, t, v, a2, b2, fe, k;
    ivl *all[] = {&bb, &n, &t, &v, &a2, &b2, &fe, &k};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    dyad tiny, huge, half, three, w;
    dyad *ds[] = {&tiny, &huge, &half, &three, &w};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    value cl;
    bigint bits;
    dyad_init(&cl.v);
    big_init(&bits);
    int rc, saved = m->none;
    if (single) {
        TRY(dyad_set_si(&tiny, 1, -51));
        TRY(dyad_set_si(&huge, 0xffffff, 39));
    } else {
        TRY(dyad_set_si(&tiny, INT64_C(0x16a09e667f3bcd), -485 - 52));
        TRY(dyad_set_si(&huge, INT64_C(0x1fffffffffffff), 510 - 52));
    }
    TRY(dyad_set_si(&half, 1, -1));
    TRY(dyad_set_si(&three, 3, 0));
    int b_zero = dyad_sign(&B->lo) <= 0, b_nonzero = dyad_sign(&B->hi) > 0;
    int in_range = dyad_cmp(&A->hi, &tiny) > 0 && dyad_cmp(&A->lo, &huge) < 0;
    int scaled = dyad_cmp(&A->lo, &tiny) <= 0 || dyad_cmp(&A->hi, &huge) >= 0;
    if (b_zero) {
        /* log(a) */
        m->none = 0;
        TRY(f_log(m, &v, A, L_LOG));
        if (!m->none) TRY(join_if(r, have, 1, &v));
        saved |= m->none;
    }
    if (b_nonzero && in_range) {
        m->none = 0;
        TRY(m_mul(m, &bb, B, B));
        if (dyad_cmp(&A->lo, &m->one.lo) <= 0 && dyad_cmp(&A->hi, &m->one.lo) >= 0) TRY(msvc_half_logp1(m, r, have, &bb));
        saved |= m->none;
        m->none = 0;
        /* a exactly 1 returns there; the rest is for a box reaching past it */
        if (!dyad_cmp(&A->lo, &m->one.lo) && !dyad_cmp(&A->hi, &m->one.lo)) goto in_range_done;
        TRY(m_product(m, &n, A, A));
        TRY(m_add(m, &n, &n, &bb));
        if (dyad_cmp(&n.hi, &half) > 0 && dyad_cmp(&n.lo, &three) < 0) {
            /* a a + b b - 1, exact at the box's corners (a, b >= 0), then widened and rounded */
            TRY(dyad_mul_exact(&t.lo, &A->lo, &A->lo));
            TRY(dyad_mul_exact(&w, &B->lo, &B->lo));
            TRY(dyad_add_exact(&t.lo, &t.lo, &w));
            TRY(dyad_mul_exact(&t.hi, &A->hi, &A->hi));
            TRY(dyad_mul_exact(&w, &B->hi, &B->hi));
            TRY(dyad_add_exact(&t.hi, &t.hi, &w));
            TRY(dyad_set_si(&w, -1, 0));
            TRY(dyad_add_exact(&t.lo, &t.lo, &w));
            TRY(dyad_add_exact(&t.hi, &t.hi, &w));
            if (single) {
                /* the rounding to double (float): within 2**-53 |v| (a a - 1 is exact in double, the sum rounded once) */
                TRY(iv_abs(&v, &t));
                TRY(dyad_copy(&w, &v.hi));
                TRY(dyad_shift(&w, -53));
                TRY(iv_widen_by(&t, &w));
            } else {
                /* the double-word sum (double, _Norm_minus_one): fl(a a)'s low part and _Add_small_x2's and _Add_x1's
                   roundings of low parts are each within 2**-106 of a a, |a a - 1|, b b, or |v|: in all below
                   2**-106 (a a + 3 |a a - 1| + 2 b b + |v|), taken here twice */
                TRY(dyad_mul_exact(&k.hi, &A->hi, &A->hi)); /* a a, at most */
                TRY(dyad_mul_exact(&k.lo, &A->lo, &A->lo));
                TRY(dyad_set_si(&w, -1, 0));
                TRY(dyad_add_exact(&k.lo, &k.lo, &w));
                TRY(dyad_add_exact(&fe.hi, &k.hi, &w));
                TRY(dyad_abs(&k.lo, &k.lo));
                TRY(dyad_abs(&fe.hi, &fe.hi));
                if (dyad_cmp(&fe.hi, &k.lo) > 0) TRY(dyad_copy(&k.lo, &fe.hi)); /* |a a - 1|, at most */
                TRY(dyad_set_si(&w, 3, 0));
                TRY(dyad_mul_exact(&k.lo, &k.lo, &w));
                TRY(dyad_add_exact(&k.hi, &k.hi, &k.lo));
                TRY(dyad_mul_exact(&fe.lo, &B->hi, &B->hi)); /* b b, at most, twice */
                TRY(dyad_add_exact(&k.hi, &k.hi, &fe.lo));
                TRY(dyad_add_exact(&k.hi, &k.hi, &fe.lo));
                TRY(iv_abs(&v, &t)); /* |v|, at most */
                TRY(dyad_add_exact(&k.hi, &k.hi, &v.hi));
                TRY(dyad_shift(&k.hi, -105));
                TRY(iv_widen_by(&t, &k.hi));
            }
            TRY(rounded(m, &t));
            TRY(msvc_half_logp1(m, r, have, &t));
        }
        if (dyad_cmp(&n.lo, &half) <= 0 || dyad_cmp(&n.hi, &three) >= 0) {
            TRY(as_argument(m, &n));
            TRY(f_log(m, &v, &n, L_LOG));
            if (!m->none) {
                TRY(iv_shift(&v, -1));
                TRY(rounded(m, &v));
                TRY(join_if(r, have, 1, &v));
            }
        }
    in_range_done:
        saved |= m->none;
    }
    if (b_nonzero && scaled) {
        m->none = 0;
        if (dyad_sign(&A->lo) <= 0) {
            m->none = 1; /* a may be as small as b: no bound on ilogb(a) */
        } else {
            int64_t e_lo = top_bit(&A->lo), e_hi = top_bit(&A->hi);
            if (e_hi - e_lo > 3) m->none = 1;
            /* c_l as the format holds the double constant, and c_m exactly */
            TRY(dyad_set_si(&w, INT64_C(3373202482714085), -71));
            TRY(normal_round(&cl, &w, f, 0, &bits));
            for (int64_t e = e_lo; !m->none && e <= e_hi; e++) {
                TRY(ivl_copy(&a2, A));
                TRY(iv_shift(&a2, -e));
                TRY(ivl_copy(&b2, B));
                TRY(iv_shift(&b2, -e));
                TRY(rounded(m, &b2)); /* scalbn: exact, unless b' is below the smallest normal number */
                TRY(m_product(m, &t, &a2, &a2));
                TRY(m_mul(m, &v, &b2, &b2));
                TRY(m_add(m, &n, &t, &v));
                TRY(as_argument(m, &n));
                TRY(f_log(m, &v, &n, L_LOG));
                if (m->none) break;
                TRY(iv_shift(&v, -1));
                TRY(rounded(m, &v));
                TRY(iv_set(&fe, e, 0));
                TRY(dyad_copy(&k.lo, &cl.v));
                TRY(dyad_copy(&k.hi, &cl.v));
                TRY(m_mul(m, &t, &fe, &k));
                TRY(m_add(m, &v, &v, &t));
                TRY(iv_set(&k, 22713, -15));
                TRY(m_mul(m, &t, &fe, &k));
                TRY(m_add(m, &v, &v, &t));
                if (!m->none) TRY(join_if(r, have, 1, &v));
            }
        }
        saved |= m->none;
    }
    m->none = saved;
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    dyad_free(&cl.v);
    big_free(&bits);
    return rc;
}

/* MSVC's tanh: t = tan y, s = S(x) one library value (_FSinh, _Sinh), b = fl(s <1 + t t>), d = <b s + 1>;
   (fl(fl(sqrt(<s s + 1>) b) / d), fl(t / d)), the root correctly rounded; where d is infinite (s, or fl(b s), past the
   format's range), (sign(x) 1, t 0). That branch is certain where the least |s| a library value of sinh may take over
   the box squares past the overflow threshold, less a relative 2**(1 - p) (b >= fl(s) and fl(b s)'s rounding); a box
   on both sides of the edge has no bound. */
static int m_msvc_tanh(cmodel *m, ivl *re, ivl *im, const ivl *X, const ivl *Y) {
    ivl t, s, u, b, d, v;
    ivl *all[] = {&t, &s, &u, &b, &d, &v};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    dyad theta, top;
    dyad_init(&theta);
    dyad_init(&top);
    int rc, unb = 0;
    /* the least |sinh x| over the box, less sinh's library error: past the range, s is infinite or b s is */
    TRY(odd_range(&v, X, m->w, p_sinh));
    TRY(iv_abs(&v, &v));
    TRY(floatfmt_threshold(&theta, &top, m->compute));
    TRY(lean_error(&top, &v.lo, &v.lo, &m->lib[L_SINH], &unb));
    int certain = unb;
    if (!certain) {
        TRY(dyad_neg(&top, &top));
        TRY(dyad_add_exact(&v.lo, &v.lo, &top));
        if (dyad_sign(&v.lo) > 0) {
            TRY(dyad_mul_exact(&v.hi, &v.lo, &v.lo));
            TRY(dyad_set_si(&top, -1, 1 - (m->compute->man_bits + 1)));
            TRY(dyad_mul_exact(&top, &top, &v.hi));
            TRY(dyad_add_exact(&v.hi, &v.hi, &top));
            certain = dyad_cmp(&v.hi, &theta) >= 0;
        }
    }
    if (certain) {
        TRY(iv_set(re, dyad_sign(&X->lo) < 0 ? -1 : 1, 0));
        TRY(iv_set(im, 0, 0));
        goto done;
    }
    TRY(f_tan(m, &t, Y));
    if (m->none) goto done;
    TRY(f_sinh(m, &s, X));
    TRY(m_product(m, &u, &t, &t));
    TRY(m_add(m, &u, &u, &m->one));
    TRY(m_mul(m, &b, &s, &u));
    if (m->none) goto done;
    /* whether fl(b s) passes the range: |b s| against the overflow threshold */
    TRY(floatfmt_threshold(&theta, &top, m->compute));
    TRY(ivl_mul(&v, &b, &s, m->w));
    TRY(iv_abs(&v, &v));
    if (dyad_cmp(&v.lo, &theta) >= 0) {
        /* d is infinite: (+-1, 0), s of one sign here */
        TRY(iv_set(re, dyad_sign(&s.lo) < 0 ? -1 : 1, 0));
        TRY(iv_set(im, 0, 0));
        goto done;
    }
    if (dyad_cmp(&v.hi, &theta) >= 0) {
        m->none = 1;
        goto done;
    }
    TRY(m_product(m, &d, &b, &s));
    TRY(m_add(m, &d, &d, &m->one));
    TRY(m_product(m, &v, &s, &s));
    TRY(m_add(m, &v, &v, &m->one));
    TRY(as_argument(m, &v));
    TRY(f_sqrt(m, &v, &v, -1));
    TRY(m_mul(m, &v, &v, &b));
    TRY(m_div(m, re, &v, &d));
    TRY(m_div(m, im, &t, &d));
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    dyad_free(&theta);
    dyad_free(&top);
    return rc;
}

/* ---- tanh's large real parts: each library's own branch (tanh.md, Complex inputs) */

/* Whether a library value of the function which over the exact values in x may be infinite (*may: its ulps window
   reaches the overflow threshold) and whether it must be (*must: the least magnitude is past the largest finite value
   by more than the window, so no finite value is within ulps of it) */
static int lib_overflow(cmodel *m, int *may, int *must, const ivl *x, int which) { return overflow_by(&m->lib[which], may, must, x); }

/* +-1 by x's sign over the box: [-1, 1] where the box holds both signs */
static int unit_by_sign(ivl *r, const ivl *X) {
    int rc = iv_set(r, dyad_sign(&X->hi) < 0 ? -1 : 1, 0);
    if (!rc && dyad_sign(&X->lo) < 0 && dyad_sign(&X->hi) >= 0) rc = dyad_set_si(&r->lo, -1, 0);
    return rc;
}

/* glibc's ctanh (s_ctanh_template.c): for |x| <= t (t = (int) (emax fl(ln 2) / 2), 44 for float32, 354 for float64),
   den = <s s + cos(y) cos(y)>, or cos(y)**2 alone where s is negligible beside it, and (fl(fl(s c) / den),
   fl(fl(sin y cos y) / den)); past t, (+-1, fl(fl(fl(fl(4 sin y) cos y) / E) / F)) with E = exp(2 t) and F = E where
   fl(|x| - t) passes t, else exp(fl(2 fl(|x| - t))). Each case a point of the box may take. */
static int m_glibc_tanh(cmodel *m, ivl *re, ivl *im, const ivl *X, const ivl *Y) {
    ivl a, h, w, c, s, t, u, v, d, e, q, r1, i1;
    ivl *all[] = {&a, &h, &w, &c, &s, &t, &u, &v, &d, &e, &q, &r1, &i1};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    int64_t th = 0;
    int rc, have = 0, have_im = 0, saved = m->none;
    TRY(glibc_t(m->compute, 1, &th));
    TRY(iv_abs(&a, X));
    TRY(iv_set(&t, th, 0));
    if (dyad_cmp(&a.lo, &t.lo) <= 0) {
        m->none = 0;
        TRY(f_sinh(m, &h, X));
        TRY(f_cosh(m, &w, X));
        TRY(f_cos_sin(m, &c, &s, Y));
        TRY(m_product(m, &t, &h, &h));
        TRY(m_product(m, &u, &c, &c));
        TRY(m_add(m, &d, &t, &u));
        TRY(ivl_copy(&v, &u));
        TRY(rounded(m, &v));
        TRY(iv_reach(&m->d0, &m->d1, &h));
        TRY(iv_reach(&m->d2, &m->d3, &c));
        TRY(dyad_shift(&m->d3, -22));
        if (dyad_cmp(&m->d0, &m->d3) <= 0 && dyad_cmp(&v.lo, &d.lo) < 0) TRY(dyad_copy(&d.lo, &v.lo));
        TRY(m_mul(m, &t, &h, &w));
        TRY(m_div(m, &r1, &t, &d));
        TRY(m_mul(m, &t, &s, &c));
        TRY(m_div(m, &i1, &t, &d));
        if (!m->none) {
            TRY(join_if(re, &have, 1, &r1));
            TRY(join_if(im, &have_im, 1, &i1));
        }
        saved |= m->none;
    }
    TRY(iv_set(&t, th, 0));
    if (dyad_cmp(&a.hi, &t.lo) > 0) {
        m->none = 0;
        TRY(iv_set(&q, 2 * th, 0));
        TRY(f_exp(m, &e, &q)); /* exp(2 t) */
        TRY(f_cos_sin(m, &c, &s, Y));
        TRY(iv_set(&u, 4, 0));
        TRY(m_mul(m, &u, &u, &s));
        TRY(m_mul(m, &u, &u, &c));
        TRY(m_div(m, &u, &u, &e));
        TRY(m_sub(m, &v, &a, &t)); /* fl(|x| - t) */
        if (dyad_cmp(&v.hi, &t.lo) > 0) {
            TRY(m_div(m, &i1, &u, &e));
            if (!m->none) TRY(join_if(im, &have_im, 1, &i1));
        }
        if (dyad_cmp(&v.lo, &t.lo) <= 0) {
            TRY(ivl_copy(&q, &v));
            TRY(iv_shift(&q, 1));
            TRY(rounded(m, &q));
            TRY(as_argument(m, &q));
            TRY(f_exp(m, &d, &q));
            TRY(m_div(m, &i1, &u, &d));
            if (!m->none) TRY(join_if(im, &have_im, 1, &i1));
        }
        if (!m->none) {
            TRY(unit_by_sign(&r1, X));
            TRY(join_if(re, &have, 1, &r1));
        }
        saved |= m->none;
    }
    m->none = saved;
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    return rc;
}

/* libc++'s tanh: with x' = fl(2 x) and y' = fl(2 y), d = fl(cosh(x') + cos(y')) and h = sinh(x'); (fl(h / d),
   fl(sin(y') / d)), which where cosh(x') is infinite and h finite is (+-0, +-0); and where both are infinite
   (+-1, +-0). A box where either library value may be infinite or finite has no bound. A box with an x' past the
   largest finite value (2 x rounded to infinity) is taken to it: both functions overflow there. */
static int m_libcxx_tanh(cmodel *m, ivl *re, ivl *im, const ivl *X, const ivl *Y) {
    ivl nx, ny, w, c, s, d, h, x;
    ivl *all[] = {&nx, &ny, &w, &c, &s, &d, &h, &x};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    int rc, h_may, h_must, w_may, w_must;
    /* 2 x past the largest finite value rounds to it or to infinity, either of which sinh and cosh overflow at */
    TRY(floatfmt_threshold(&m->d0, &m->d1, m->compute));
    TRY(ivl_copy(&nx, X));
    TRY(iv_shift(&nx, 1));
    TRY(dyad_neg(&m->d2, &m->d1));
    for (int k = 0; k < 2; k++) {
        dyad *end = k ? &nx.hi : &nx.lo;
        if (dyad_cmp(end, &m->d1) > 0) TRY(dyad_copy(end, &m->d1));
        if (dyad_cmp(end, &m->d2) < 0) TRY(dyad_copy(end, &m->d2));
    }
    TRY(rounded(m, &nx));
    TRY(ivl_copy(&ny, Y));
    TRY(iv_shift(&ny, 1));
    TRY(rounded(m, &ny));
    TRY(as_argument(m, &nx));
    TRY(as_argument(m, &ny));
    /* the exact sinh and cosh over x', for where their library values overflow */
    TRY(odd_range(&h, &nx, m->w, p_sinh));
    TRY(iv_abs(&x, &nx));
    TRY(p_cosh(&w.lo, &x.lo, m->w, 0));
    TRY(p_cosh(&w.hi, &x.hi, m->w, 1));
    TRY(lib_overflow(m, &h_may, &h_must, &h, L_SINH));
    TRY(lib_overflow(m, &w_may, &w_must, &w, L_COSH));
    if ((h_may && !h_must) || (w_may && !w_must)) {
        m->none = 1;
    } else if (!w_must) {
        TRY(f_cosh(m, &w, &nx));
        TRY(f_cos_sin(m, &c, &s, &ny));
        TRY(m_add(m, &d, &w, &c));
        TRY(f_sinh(m, &h, &nx));
        TRY(m_div(m, re, &h, &d));
        TRY(m_div(m, im, &s, &d));
    } else if (!h_must) {
        /* a finite sinh over an infinite d */
        TRY(iv_set(re, 0, 0));
        TRY(iv_set(im, 0, 0));
    } else {
        TRY(unit_by_sign(re, &nx));
        TRY(iv_set(im, 0, 0));
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    return rc;
}

/* thrust's ctanh (FreeBSD's s_ctanh.c): for |x| below 11 (float) or 22 (double), Kahan's form, t = tan y,
   beta = <t t + 1>, rho = sqrt(<s s + 1>), den = <fl(beta s) s + 1>, and (fl(fl(fl(beta rho) s) / den), fl(t / den));
   from there (+-1, fl(fl(fl(fl(4 sin y) cos y) e) e)) with e = exp(-|x|). Each case a point of the box may take. */
static int m_thrust_tanh(cmodel *m, ivl *re, ivl *im, const ivl *X, const ivl *Y) {
    ivl a, t, h, u, v, w, d, e, c, s, r1, i1;
    ivl *all[] = {&a, &t, &h, &u, &v, &w, &d, &e, &c, &s, &r1, &i1};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    int rc, have = 0, have_im = 0, saved = m->none;
    TRY(iv_abs(&a, X));
    TRY(dyad_set_si(&m->d0, m->compute->man_bits <= 23 ? 11 : 22, 0));
    if (dyad_cmp(&a.lo, &m->d0) < 0) {
        m->none = 0;
        TRY(f_tan(m, &t, Y));
        if (!m->none) {
            TRY(f_sinh(m, &h, X));
            TRY(m_product(m, &u, &t, &t));
            TRY(m_add(m, &u, &u, &m->one)); /* beta */
            TRY(m_product(m, &v, &h, &h));
            TRY(m_add(m, &v, &v, &m->one));
            TRY(as_argument(m, &v));
            TRY(f_sqrt(m, &v, &v, L_SQRT)); /* rho */
            TRY(m_mul(m, &w, &u, &h));
            TRY(m_product(m, &w, &w, &h));
            TRY(m_add(m, &d, &w, &m->one));
            TRY(m_mul(m, &w, &u, &v));
            TRY(m_mul(m, &w, &w, &h));
            TRY(m_div(m, &r1, &w, &d));
            TRY(m_div(m, &i1, &t, &d));
        }
        if (!m->none) {
            TRY(join_if(re, &have, 1, &r1));
            TRY(join_if(im, &have_im, 1, &i1));
        }
        saved |= m->none;
    }
    TRY(dyad_set_si(&m->d0, m->compute->man_bits <= 23 ? 11 : 22, 0));
    if (dyad_cmp(&a.hi, &m->d0) >= 0) {
        m->none = 0;
        TRY(iv_neg(&e, &a));
        TRY(f_exp(m, &e, &e));
        TRY(f_cos_sin(m, &c, &s, Y));
        TRY(iv_set(&u, 4, 0));
        TRY(m_mul(m, &u, &u, &s));
        TRY(m_mul(m, &u, &u, &c));
        TRY(m_mul(m, &u, &u, &e));
        TRY(m_mul(m, &i1, &u, &e));
        if (!m->none) {
            TRY(unit_by_sign(&r1, X));
            TRY(join_if(re, &have, 1, &r1));
            TRY(join_if(im, &have_im, 1, &i1));
        }
        saved |= m->none;
    }
    m->none = saved;
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    return rc;
}

/* expm1's real part in the standard model, <E cos y - fl(fl(2 h) h)> with h = sin(fl(y / 2)), for E the library value
   of expm1(x) (or -1 exactly at x = -inf) and c that of cos y */
static int expm1_real(cmodel *m, ivl *re, const ivl *E, const ivl *c, const ivl *Y) {
    ivl h, u, v;
    ivl_init(&h);
    ivl_init(&u);
    ivl_init(&v);
    int rc;
    TRY(ivl_copy(&v, Y));
    TRY(iv_shift(&v, -1));
    TRY(rounded(m, &v));
    TRY(as_argument(m, &v));
    TRY(f_cos_sin(m, NULL, &h, &v));
    TRY(m_product(m, &u, E, c));
    TRY(ivl_copy(&v, &h));
    TRY(iv_shift(&v, 1));
    TRY(rounded(m, &v));
    TRY(m_product(m, &v, &v, &h));
    TRY(m_sub(m, re, &u, &v));
done:
    ivl_free(&h);
    ivl_free(&u);
    ivl_free(&v);
    return rc;
}

/* Metal's tanh, (h, tan y) / (1, fl(h tan y)) by Smith's method with a division, for h the library value of tanh x
   (or +-1 exactly at x = +-inf) */
static int metal_tanh(cmodel *m, ivl *re, ivl *im, const ivl *h, const ivl *Y) {
    ivl t, u, v, w, c, s;
    ivl *all[] = {&t, &u, &v, &w, &c, &s};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    int rc;
    TRY(f_tan(m, &t, Y));
    if (m->none) goto done;
    TRY(m_mul(m, &u, h, &t));
    TRY(smith(m, &v, &w, &m->one, &u, 1));
    if (m->none) goto done;
    TRY(m_product(m, &c, h, &v));
    TRY(m_product(m, &s, &t, &w));
    TRY(m_sub(m, re, &c, &s));
    TRY(m_product(m, &c, h, &w));
    TRY(m_product(m, &s, &t, &v));
    TRY(m_add(m, im, &c, &s));
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    return rc;
}

/* The model of fn by the method over the box X + i Y: re and im before the final rounding. b_neg is the sign bit
   of an exact zero Y; point where X and Y are exact (the branches that read the input then read it exactly). */
static int program(cmodel *m, ivl *re, ivl *im, int fn, int method, const ivl *X, const ivl *Y, int b_neg, int point) {
    ivl e, c, s, h, t, u, v, w, d, q, nx, ny;
    ivl *all[] = {&e, &c, &s, &h, &t, &u, &v, &w, &d, &q, &nx, &ny};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    int rc = 0, have = 0;
    int y_zero = !dyad_sign(&Y->lo) && !dyad_sign(&Y->hi);
    m->inf[0] = m->inf[1] = 0;
    if (fn == FN_EXP) {
        int st[2];
        TRY(method == 1 ? m_msvc_exp(m, re, im, X, Y, st) : method == 2 ? m_metal_exp(m, re, im, X, Y, st) : m_cexp(m, re, im, X, Y, st));
        for (int k = 0; k < 2; k++) m->inf[k] = st[k] > 0 ? FLAG_PLUS_INF : st[k] < 0 ? FLAG_MINUS_INF : 0;
    } else if (fn == FN_EXPM1 && method == 0) {
        /* (<expm1(x) cos y - fl(fl(2 h) h)>, fl(exp(x) sin y)) with h = sin(y / 2) */
        TRY(f_cos_sin(m, &c, &s, Y));
        TRY(f_expm1(m, &u, X));
        TRY(expm1_real(m, re, &u, &c, Y));
        TRY(f_exp(m, &e, X));
        TRY(m_mul(m, im, &e, &s));
    } else if (fn == FN_EXPM1) {
        /* Metal's branches: the real function where y is 0 (a library function below 0.1 in magnitude, else exp less 1);
           below 1e-2 in magnitude (expm1(fl(x + log(cos y))), fl(exp(x) sin y)); else exp's model less 1 */
        TRY(f_exp(m, &e, X));
        TRY(f_cos_sin(m, &c, &s, Y));
        TRY(m_mul(m, &t, &e, &c));
        TRY(m_sub(m, &u, &t, &m->one));
        TRY(m_mul(m, im, &e, &s));
        if (y_zero) {
            TRY(iv_set(im, 0, 0));
            TRY(m_sub(m, &u, &e, &m->one));
            TRY(f_expm1(m, &v, X));
            TRY(dyad_set_si(&m->d0, 1, -3)); /* 0.125 > 0.1: both where the comparison may go either way */
            TRY(dyad_set_si(&m->d1, 3, -5)); /* 0.09375 < 0.1 */
            TRY(iv_reach(&m->d2, &m->d3, X));
            if (dyad_cmp(&m->d3, &m->d1) < 0) TRY(ivl_copy(re, &v));
            else if (dyad_cmp(&m->d2, &m->d0) >= 0) TRY(ivl_copy(re, &u));
            else {
                TRY(ivl_copy(re, &u));
                TRY(iv_hull(re, &v));
            }
        } else {
            /* the small branch where hypot(x, y) may be below 1e-2 */
            TRY(exact_hypot(&h, X, Y, m->w));
            TRY(dyad_set_si(&m->d0, 3, -8)); /* 0.0117 > 1e-2 */
            TRY(dyad_set_si(&m->d1, 5, -9)); /* 0.0098 < 1e-2 */
            int small = dyad_cmp(&h.lo, &m->d0) < 0, large = dyad_cmp(&h.hi, &m->d1) >= 0, saved = m->none;
            if (small) {
                m->none = 0;
                if (dyad_sign(&c.lo) <= 0) m->none = 1;
                else {
                    TRY(as_argument(m, &c));
                    TRY(f_log(m, &v, &c, L_LOG));
                    TRY(m_add(m, &v, X, &v));
                    TRY(as_argument(m, &v));
                    TRY(f_expm1(m, &v, &v));
                }
                if (!m->none) TRY(join_if(re, &have, 1, &v));
                saved |= m->none;
            }
            m->none = saved;
            if (large) TRY(join_if(re, &have, 1, &u));
        }
    } else if (fn == FN_LOG) {
        TRY(clog_real(m, re, X, Y, method));
        TRY(f_atan2(m, im, Y, X, b_neg));
    } else if (fn == FN_LOG1P && method == 1) {
        /* squares: below 0.5 in magnitude fl(0.5 log1p(<x fl(2 + x) + y y>)), where that sum is 0 the real part is x; else
           log(hypot(fl(x + 1), y)); atan2(y, fl(x + 1)) */
        TRY(m_add(m, &u, X, &m->one));
        TRY(as_argument(m, &u));
        TRY(f_atan2(m, im, Y, &u, b_neg));
        TRY(f_hypot(m, &h, X, Y));
        TRY(dyad_set_si(&m->d0, 1, -1));
        int small = dyad_cmp(&h.lo, &m->d0) < 0, large = dyad_cmp(&h.hi, &m->d0) >= 0, saved = m->none;
        if (small) {
            m->none = 0;
            TRY(iv_set(&t, 2, 0));
            TRY(m_add(m, &t, &t, X));
            TRY(m_product(m, &t, X, &t));
            TRY(m_product(m, &v, Y, Y));
            TRY(m_add(m, &t, &t, &v));
            if (dyad_sign(&t.lo) <= 0 && dyad_sign(&t.hi) >= 0) TRY(join_if(re, &have, 1, X));
            /* below 0.5 in magnitude the sum is at least -0.75: log1p of it, halved */
            TRY(as_argument(m, &t));
            TRY(f_log(m, &v, &t, L_LOG1P));
            if (!m->none) {
                TRY(iv_shift(&v, -1));
                TRY(rounded(m, &v));
                TRY(join_if(re, &have, 1, &v));
            }
            saved |= m->none;
        }
        if (large) {
            m->none = 0;
            TRY(f_hypot(m, &t, &u, Y));
            TRY(as_argument(m, &t));
            if (dyad_sign(&t.lo) <= 0) m->none = 1;
            else TRY(f_log(m, &v, &t, L_LOG));
            if (!m->none) TRY(join_if(re, &have, 1, &v));
            saved |= m->none;
        }
        m->none = saved;
    } else if (fn == FN_LOG1P && method == 2) {
        /* direct: (log(sqrt(<x1 x1 + y y>)), atan2(y, x1)) with x1 = fl(1 + x) */
        TRY(m_add(m, &u, X, &m->one));
        TRY(as_argument(m, &u));
        TRY(f_atan2(m, im, Y, &u, b_neg));
        TRY(clog_real(m, re, &u, Y, 2));
    } else if (fn == FN_LOG1P) {
        /* PyTorch's corrected form: u = fl(z + 1); z where u is 1 and y is 0; log(u) where fl(u - 1) is x; else the complex
           product log(u) (z / (fl(u - 1) + i y)), the quotient by c10's division; log by glibc's branches, or with method 3
           by MSVC's _Log_hypot. For an exact input each sum the model holds is its own branch at its own u: its rounding
           to C with ties to even and with ties away (one value unless 1 + x is a midpoint), and 1 + x left unrounded
           where that is a value of C (log takes a value of C; u - 1 is then x). A box, or an exact input whose sum may
           pass C's range, takes the intervals, u a value of C. */
        int have_im = 0, saved = m->none, nc = 0, exact_y0 = !dyad_sign(&Y->lo) && !dyad_sign(&Y->hi), exact_ok = 0;
        dyad cand[3];
        for (int k = 0; k < 3; k++) dyad_init(&cand[k]);
        if (point) {
            /* the sums: exact, then rounded with each tie rule, each once */
            static const int ties[2] = {ROUND_NEAREST_EVEN, ROUND_NEAREST_AWAY};
            bigint bits;
            value uv;
            big_init(&bits);
            dyad_init(&uv.v);
            rc = dyad_add_exact(&cand[0], &X->lo, &m->one.lo);
            nc = 1;
            for (int k = 0; !rc && nc && k < 2; k++) {
                if ((rc = encode_dyad(&bits, m->compute, &cand[0], ties[k], OVERFLOW_NAN)) || (rc = quotient_decode_value(&uv, m->compute, &bits))) break;
                if (uv.kind != VALUE_FINITE) {
                    nc = 0; /* past the range: the intervals */
                    break;
                }
                if (!k) exact_ok = !dyad_cmp(&cand[0], &uv.v); /* 1 + x is a value of C */
                /* a rounded sum is its own branch even where it equals the exact one (its u - 1 is rounded); two rounded
                   ones that agree are one */
                int seen = 0;
                for (int j = 1; j < nc; j++) seen |= !dyad_cmp(&cand[j], &uv.v);
                if (!seen && !(rc = dyad_copy(&cand[nc], &uv.v))) nc++;
            }
            big_free(&bits);
            dyad_free(&uv.v);
            if (rc) goto log1p_done;
        }
        for (int k = 0; k < nc; k++) {
            if (!k && !exact_ok) continue;
            m->none = 0;
            if ((rc = dyad_copy(&u.lo, &cand[k])) || (rc = dyad_copy(&u.hi, &cand[k]))) goto log1p_done;
            if (!dyad_cmp(&cand[k], &m->one.lo) && exact_y0) {
                /* u is 1 and y is 0: z */
                if ((rc = join_if(re, &have, 1, X)) || (rc = join_if(im, &have_im, 1, Y))) goto log1p_done;
                continue;
            }
            /* u - 1: x itself for the exact sum; for a rounded one rounded to nearest with either tie rule (exact for u in
               [0.5, 2], so one value there): one or two points, each its own branch */
            dyad dvs[2];
            dyad_init(&dvs[0]);
            dyad_init(&dvs[1]);
            int ndv = 1;
            if (!(rc = dyad_set_si(&m->d1, -1, 0)) && !(rc = dyad_add_exact(&dvs[0], &cand[k], &m->d1)) && k) {
                static const int ties[2] = {ROUND_NEAREST_EVEN, ROUND_NEAREST_AWAY};
                bigint bits;
                value dv;
                big_init(&bits);
                dyad_init(&dv.v);
                if (!(rc = dyad_copy(&m->d2, &dvs[0]))) ndv = 0;
                for (int j = 0; !rc && j < 2; j++) {
                    if ((rc = encode_dyad(&bits, m->compute, &m->d2, ties[j], OVERFLOW_NAN)) || (rc = quotient_decode_value(&dv, m->compute, &bits))) break;
                    if (ndv && !dyad_cmp(&dvs[0], &dv.v)) continue;
                    if (!(rc = dyad_copy(&dvs[ndv], &dv.v))) ndv++;
                }
                big_free(&bits);
                dyad_free(&dv.v);
            }
            if (!rc) rc = clog_real(m, &t, &u, Y, method == 3 ? 3 : 0);
            if (!rc) rc = f_atan2(m, &v, Y, &u, b_neg);
            for (int j = 0; !rc && !m->none && j < ndv; j++) {
                if (!dyad_cmp(&dvs[j], &X->lo)) {
                    /* fl(u - 1) is x: log(u) */
                    if (!(rc = join_if(re, &have, 1, &t))) rc = join_if(im, &have_im, 1, &v);
                    continue;
                }
                if ((rc = dyad_copy(&d.lo, &dvs[j])) || (rc = dyad_copy(&d.hi, &dvs[j])) || (rc = c10_quotient(m, &q, &e, X, Y, &d, Y))) break;
                if (!m->none && !(rc = m_product(m, &c, &t, &q)) && !(rc = m_product(m, &s, &v, &e)) && !(rc = m_sub(m, &h, &c, &s)) &&
                    !(rc = m_product(m, &c, &t, &e)) && !(rc = m_product(m, &s, &v, &q)) && !(rc = m_add(m, &w, &c, &s)) && !(rc = join_if(re, &have, 1, &h)))
                    rc = join_if(im, &have_im, 1, &w);
            }
            dyad_free(&dvs[0]);
            dyad_free(&dvs[1]);
            if (rc) goto log1p_done;
            saved |= m->none;
        }
        if (!nc) {
            /* a box: every outcome over the intervals */
            m->none = 0;
            if ((rc = m_add(m, &u, X, &m->one)) || (rc = as_argument(m, &u)) || (rc = m_sub(m, &d, &u, &m->one)) ||
                (rc = clog_real(m, &t, &u, Y, method == 3 ? 3 : 0)) ||
                (rc = f_atan2(m, &v, Y, &u, b_neg)) || (rc = join_if(re, &have, 1, &t)) || (rc = join_if(im, &have_im, 1, &v)))
                goto log1p_done;
            if (dyad_cmp(&u.lo, &m->one.lo) <= 0 && dyad_cmp(&u.hi, &m->one.lo) >= 0 && dyad_sign(&Y->lo) <= 0 && dyad_sign(&Y->hi) >= 0 &&
                ((rc = join_if(re, &have, 1, X)) || (rc = join_if(im, &have_im, 1, Y))))
                goto log1p_done;
            saved |= m->none;
            m->none = 0;
            if ((rc = c10_quotient(m, &q, &e, X, Y, &d, Y))) goto log1p_done;
            if (!m->none) {
                if ((rc = m_product(m, &c, &t, &q)) || (rc = m_product(m, &s, &v, &e)) || (rc = m_sub(m, &h, &c, &s)) || (rc = m_product(m, &c, &t, &e)) ||
                    (rc = m_product(m, &s, &v, &q)) || (rc = m_add(m, &w, &c, &s)) || (rc = join_if(re, &have, 1, &h)) || (rc = join_if(im, &have_im, 1, &w)))
                    goto log1p_done;
            }
            saved |= m->none;
        }
        m->none = saved;
    log1p_done:
        for (int k = 0; k < 3; k++) dyad_free(&cand[k]);
        if (rc) goto done;
    } else if (fn == FN_SIGMOID) {
        /* w = exp's model at -z; (fl(1 + w_re), w_im); its reciprocal by Smith's method, or, scaled, (c, -d) / <c c + d d>.
           An infinite part of w: Smith's method and c10's quotient give (0, 0) where the other part is finite, and
           NaN where both are infinite; the scaled form gives NaN (an infinity over an infinity), and (0, 0) where c c,
           d d, or their sum passes the format; so does Smith's method where its denominator does (smith) */
        int st[2], sv, sw;
        TRY(iv_neg(&nx, X));
        TRY(iv_neg(&ny, Y));
        TRY(method == 3 ? m_msvc_exp(m, &t, &u, &nx, &ny, st) : method == 2 ? m_metal_exp(m, &t, &u, &nx, &ny, st) : m_cexp(m, &t, &u, &nx, &ny, st));
        if (m->none) goto done;
        if (!st[0]) TRY(m_add(m, &t, &t, &m->one));
        if (method == 1) {
            if (st[0] || st[1]) {
                m->none = 1;
                goto done;
            }
            TRY(m_mul_inf(m, &v, &sv, &t, 0, &t, 0));
            TRY(m_mul_inf(m, &w, &sw, &u, 0, &u, 0));
            if (m->none) goto done;
            if (sv || sw) {
                TRY(iv_set(re, 0, 0));
                TRY(iv_set(im, 0, 0));
                goto done;
            }
            TRY(ivl_add(&d, &v, &w, m->w));
            TRY(rounded_or_infinite(m, &d, &m->half, &sv));
            if (m->none) goto done;
            if (sv) {
                /* the sum alone past the format */
                TRY(iv_set(re, 0, 0));
                TRY(iv_set(im, 0, 0));
                goto done;
            }
            TRY(m_div(m, re, &t, &d));
            TRY(m_div(m, im, &u, &d));
            if (!m->none) TRY(iv_neg(im, im));
        } else if (st[0] && st[1]) {
            m->none = 1;
        } else if (st[0] || st[1]) {
            TRY(iv_set(re, 0, 0));
            TRY(iv_set(im, 0, 0));
        } else {
            TRY(smith(m, re, im, &t, &u, method == 2)); /* method 3: c10's quotient, as the standard */
        }
    } else if (fn == FN_TANH && method == 4) {
        TRY(m_msvc_tanh(m, re, im, X, Y));
    } else if (fn == FN_TANH && method == 0) {
        TRY(m_glibc_tanh(m, re, im, X, Y));
    } else if (fn == FN_TANH && method == 1) {
        TRY(m_libcxx_tanh(m, re, im, X, Y));
    } else if (fn == FN_TANH && method == 2) {
        TRY(m_thrust_tanh(m, re, im, X, Y));
    } else if (fn == FN_TANH) {
        TRY(f_tanh(m, &h, X));
        TRY(metal_tanh(m, re, im, &h, Y));
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    return rc;
}

/* The bounds of one part whose value before the final rounding lies in x, or of one with no bound. */
static int part_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, size_t at, const ivl *x, int possible,
                       const floatfmt *compute, int flush, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                       const unsigned char *ref_bytes, int64_t w) {
    bigint ref, tol, low, high;
    bigint *bigs[] = {&ref, &tol, &low, &high};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    int found = 0, rc = bytes_load(&ref, ref_bytes, size, 0);
    if (!rc) rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, x ? &x->lo : NULL, x ? &x->hi : NULL, &ref, w, possible);
    if (!rc) {
        bytes_store(tols + at * 8, 8, &tol);
        bytes_store(lows + at * size, size, &low);
        bytes_store(highs + at * size, size, &high);
        flags[at] = (unsigned char)found;
    }
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    return rc;
}

/* The bounds of elements i0 .. i1 - 1 of the function fn of complex values by the method (the Complex inputs
   sections' The model): per part the tolerance (f64's encoding), the lowest and highest finite output and the
   flags. rx holds the parts' radii (f64) or is NULL, mx their marks or NULL; units holds the library functions'
   ulps, a numerator and a denominator each, in the order of the L_ codes; refs holds the reference's encodings. */
/* Metal's kernels (MPS's methods: exp's products, expm1's difference, log's sqrt_sum, sigmoid's divided, tanh's
   quotient) take no special case but y = 0, so at a special input a part their formula takes through a NaN is NaN
   (nan[s]): cos y, sin y and tan y of an infinite or NaN y, and log's magnitude sqrt(x x + y y) of a NaN part; and
   expm1's imaginary part at y = 0 is 0 (*imag_zero), its short cut's. */
static void metal_special(int fn, int method, const value *a, const value *b, int nan[2], int *imag_zero) {
    int y_special = b->kind != VALUE_FINITE, any_nan = a->kind == VALUE_NAN || b->kind == VALUE_NAN, both = 0;
    *imag_zero = 0;
    if ((fn == FN_EXP || fn == FN_SIGMOID) && method == 2) both = y_special; /* sigmoid's exp(-z) */
    else if (fn == FN_TANH && method == 3) both = y_special || any_nan;
    else if (fn == FN_LOG && method == 2) both = any_nan;
    else if (fn == FN_EXPM1 && method == 1) *imag_zero = b->kind == VALUE_FINITE && !b->v.m.n;
    nan[0] = nan[1] = both;
}

int complex_function_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int fn, int method,
                            const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx,
                            size_t i0, size_t i1, const floatfmt *compute, int flush, const int64_t *units, const floatfmt *out, const floatfmt *f64,
                            size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w) {
    cmodel m;
    const int64_t emin_x = part_flush_emin(px, compute->emin); /* the read threshold */
    int rc = cmodel_init(&m, compute, flush, units, w);
    value z[2], rv[2];
    cpart part[2];
    cwork k;
    ivl box[2], res[2];
    for (int s = 0; s < 2; s++) {
        dyad_init(&z[s].v);
        dyad_init(&rv[s].v);
        cpart_init(&part[s]);
        ivl_init(&box[s]);
        ivl_init(&res[s]);
    }
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    if (!rc) rc = cwork_init(&k);
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t at = 2 * (i - i0);
        int marked = 0, unbounded = 0, uncertain = 0;
        for (int s = 0; !rc && s < 2; s++) {
            size_t at_part = 2 * i + (size_t)s;
            rv[s].kind = VALUE_FINITE;
            rv[s].neg = 0;
            if ((rc = part_read(&z[s], px, x, at_part, x_big)) || (rc = dyad_set_si(&rv[s].v, 0, 0))) break;
            if (rx && ((rc = part_read(&rv[s], &f64p, rx, at_part, rx_big)) || (rc = part_radius(&rv[s], &z[s], flush ? &emin_x : NULL)))) break;
            /* with flush an exact part below its read threshold may be read as zero */
            if (flush && rv[s].kind == VALUE_FINITE && !rv[s].v.m.n && z[s].kind == VALUE_FINITE && z[s].v.m.n && top_bit(&z[s].v) < emin_x &&
                (rc = dyad_abs(&rv[s].v, &z[s].v)))
                break;
            marked |= mx && mx[at_part];
            unbounded |= rv[s].kind != VALUE_FINITE;
            uncertain |= rv[s].kind == VALUE_FINITE && rv[s].v.m.n != 0;
        }
        if (rc) break;
        int finite = z[0].kind == VALUE_FINITE && z[1].kind == VALUE_FINITE;
        if (marked || unbounded || (uncertain && !finite)) {
            for (int s = 0; !rc && s < 2; s++)
                rc = part_bounds(tols, lows, highs, flags, at + (size_t)s, NULL, FLAG_ANY, compute, flush, out, f64, size, rnd, ovf, refs + (2 * i + (size_t)s) * size, w);
            continue;
        }
        if (!finite) {
            /* the special values, as the reference has them: an angle among them is a library value. Where a sequence
               takes one through rounded steps at an infinite x and a finite y != 0, the parts it moves (modeled) are the
               model's: expm1's real part at -inf, -1 cos y - fl(fl(2 h) h), and Metal's tanh at +-inf with tanh x = +-1 */
            int again, modeled = 0, edge = z[0].kind == VALUE_INFINITE && z[1].kind == VALUE_FINITE && z[1].v.m.n;
            if ((rc = special_parts(part, &again, fn, &z[0], &z[1], w, &k))) break;
            m.none = 0;
            if (edge && fn == FN_EXPM1 && method == 0 && z[0].neg) {
                modeled = 1;
                if ((rc = iv_set(&box[0], -1, 0)) || (rc = ivl_point(&box[1], &z[1].v)) || (rc = f_cos_sin(&m, &res[1], NULL, &box[1])) ||
                    (rc = expm1_real(&m, &res[0], &box[0], &res[1], &box[1])))
                    break;
            } else if (edge && fn == FN_TANH && method == 3) {
                modeled = 2;
                if ((rc = iv_set(&box[0], z[0].neg ? -1 : 1, 0)) || (rc = ivl_point(&box[1], &z[1].v)) || (rc = metal_tanh(&m, &res[0], &res[1], &box[0], &box[1])))
                    break;
            }
            int metal_nan[2], metal_zero;
            metal_special(fn, method, &z[0], &z[1], metal_nan, &metal_zero);
            for (int s = 0; !rc && s < 2; s++) {
                const unsigned char *ref = refs + (2 * i + (size_t)s) * size;
                const cpart *q = &part[s];
                int flag = 0, model = modeled > s;
                const ivl *range = &res[s];
                if (s == 1 && metal_zero) {
                    rc = iv_set(&res[s], 0, 0); /* 0, beside the reference's NaN that final_bounds keeps */
                } else if (again || (model && m.none)) {
                    range = NULL;
                    flag = FLAG_ANY;
                } else if (model) {
                    /* res[s] holds the model's part */
                } else if (q->form == P_SPECIAL && q->kind != VALUE_FINITE) {
                    range = NULL;
                    flag = q->kind == VALUE_NAN ? FLAG_NAN : q->neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                } else if (q->form == P_SPECIAL) {
                    rc = iv_set(&res[s], 0, 0);
                } else if (q->form == P_EXACT) {
                    if (!(rc = dyad_copy(&res[s].lo, &q->at))) rc = dyad_copy(&res[s].hi, &q->at);
                } else {
                    m.none = 0;
                    if (!(rc = ivl_copy(&res[s], &q->x))) rc = library(&m, &res[s], L_ATAN2);
                }
                /* Metal's NaN beside the reference, which is always among the outputs */
                if (metal_nan[s] && !(flag & FLAG_ANY)) flag |= FLAG_NAN;
                if (!rc) rc = part_bounds(tols, lows, highs, flags, at + (size_t)s, range, flag, compute, flush, out, f64, size, rnd, ovf, ref, w);
            }
            continue;
        }
        for (int s = 0; !rc && s < 2; s++) {
            dyad minus;
            dyad_init(&minus);
            if (!(rc = dyad_neg(&minus, &rv[s].v)) && !(rc = dyad_add_exact(&box[s].lo, &z[s].v, &minus))) rc = dyad_add_exact(&box[s].hi, &z[s].v, &rv[s].v);
            dyad_free(&minus);
        }
        if (rc) break;
        m.none = 0;
        if ((rc = program(&m, &res[0], &res[1], fn, method, &box[0], &box[1], z[1].neg, !uncertain))) break;
        /* a part that is certainly an infinity has it as its only output */
        for (int s = 0; !rc && s < 2; s++)
            rc = part_bounds(tols, lows, highs, flags, at + (size_t)s, m.none || m.inf[s] ? NULL : &res[s], m.none ? FLAG_ANY : m.inf[s], compute, flush, out,
                             f64, size, rnd, ovf, refs + (2 * i + (size_t)s) * size, w);
    }
    for (int s = 0; s < 2; s++) {
        dyad_free(&z[s].v);
        dyad_free(&rv[s].v);
        cpart_free(&part[s]);
        ivl_free(&box[s]);
        ivl_free(&res[s]);
    }
    cwork_free(&k);
    cmodel_free(&m);
    return rc;
}

/* ---- The gradients' reference (the Complex inputs sections' The backward): PyTorch's formulas, grad times the
   conjugate of a factor, by IEEE 754's rules on exact values. A real quantity here is NaN, an infinity, a zero with
   its sign, or a finite value that is not zero, inside an interval (a point when it is exactly known). */

#define T_NAN 0
#define T_INF 1
#define T_ZERO 2
#define T_FIN 3

typedef struct {
    int kind, neg; /* neg: an infinity's or a zero's sign */
    ivl x;         /* a finite value */
} term;

static void term_init(term *t) { ivl_init(&t->x); }
static void term_free(term *t) { ivl_free(&t->x); }

static void term_set(term *t, int kind, int neg) {
    t->kind = kind;
    t->neg = neg;
}

static int term_copy(term *r, const term *a) {
    r->kind = a->kind;
    r->neg = a->neg;
    return a->kind == T_FIN ? ivl_copy(&r->x, &a->x) : 0;
}

static int term_negate(term *t) {
    t->neg = !t->neg;
    return t->kind == T_FIN ? iv_neg(&t->x, &t->x) : 0;
}

/* a value read from an array */
static int term_of_value(term *t, const value *v) {
    if (v->kind == VALUE_NAN) {
        term_set(t, T_NAN, 0);
    } else if (v->kind == VALUE_INFINITE) {
        term_set(t, T_INF, v->neg);
    } else if (!v->v.m.n) {
        term_set(t, T_ZERO, v->neg);
    } else {
        term_set(t, T_FIN, 0);
        int rc = dyad_copy(&t->x.lo, &v->v);
        return rc ? rc : dyad_copy(&t->x.hi, &v->v);
    }
    return 0;
}

/* a part of a function's value */
static int term_of_part(term *t, const cpart *p, int64_t w) {
    if (p->form == P_SPECIAL) {
        term_set(t, p->kind == VALUE_NAN ? T_NAN : p->kind == VALUE_INFINITE ? T_INF : T_ZERO, p->neg);
        return 0;
    }
    term_set(t, T_FIN, 0);
    if (p->form == P_EXACT) {
        int rc = dyad_copy(&t->x.lo, &p->at);
        return rc ? rc : dyad_copy(&t->x.hi, &p->at);
    }
    if (p->form == P_INTERVAL) return ivl_copy(&t->x, &p->x);
    int rc = dyad_add(&t->x.lo, &p->at, &p->x.lo, w, 0);
    return rc ? rc : dyad_add(&t->x.hi, &p->at, &p->x.hi, w, 1);
}

/* r = a b; *again where a sign the product needs is not yet known */
static int term_mul(term *r, const term *a, const term *b, int64_t w, int *again) {
    if (a->kind == T_NAN || b->kind == T_NAN || (a->kind == T_INF && b->kind == T_ZERO) || (a->kind == T_ZERO && b->kind == T_INF)) {
        term_set(r, T_NAN, 0);
        return 0;
    }
    if (a->kind == T_FIN && b->kind == T_FIN) {
        term_set(r, T_FIN, 0);
        return ivl_mul(&r->x, &a->x, &b->x, w);
    }
    /* an infinity or a zero, with the product of the signs */
    int sa = a->kind == T_FIN ? iv_sign(&a->x) : (a->neg ? -1 : 1), sb = b->kind == T_FIN ? iv_sign(&b->x) : (b->neg ? -1 : 1);
    if (!sa || !sb) {
        *again = 1;
        return 0;
    }
    term_set(r, a->kind == T_INF || b->kind == T_INF ? T_INF : T_ZERO, sa != sb);
    return 0;
}

/* r = a + b, a zero sum of opposite values taking the sign the rounding mode gives it */
static int term_add(term *r, const term *a, const term *b, int64_t w, int rnd) {
    if (a->kind == T_NAN || b->kind == T_NAN || (a->kind == T_INF && b->kind == T_INF && a->neg != b->neg)) {
        term_set(r, T_NAN, 0);
        return 0;
    }
    if (a->kind == T_INF || b->kind == T_INF) {
        term_set(r, T_INF, a->kind == T_INF ? a->neg : b->neg);
        return 0;
    }
    if (a->kind == T_ZERO && b->kind == T_ZERO) {
        term_set(r, T_ZERO, a->neg == b->neg ? a->neg : rnd == ROUND_TOWARD_NEGATIVE);
        return 0;
    }
    if (a->kind == T_ZERO) return term_copy(r, b);
    if (b->kind == T_ZERO) return term_copy(r, a);
    term_set(r, T_FIN, 0);
    int rc = ivl_add(&r->x, &a->x, &b->x, w);
    /* two exactly known values whose sum is exactly zero */
    if (!rc && !dyad_cmp(&a->x.lo, &a->x.hi) && !dyad_cmp(&b->x.lo, &b->x.hi) && !dyad_sign(&r->x.lo) && !dyad_sign(&r->x.hi))
        term_set(r, T_ZERO, rnd == ROUND_TOWARD_NEGATIVE);
    return rc;
}

/* (re, im) = (a + b i)(c + d i) = (a c - b d) + (a d + b c) i, as PyTorch's product computes it */
static int complex_times(term *re, term *im, const term *a, const term *b, const term *c, const term *d, int64_t w, int rnd, int *again, term *t /* two */) {
    int rc;
    if ((rc = term_mul(&t[0], a, c, w, again)) || (rc = term_mul(&t[1], b, d, w, again)) || *again || (rc = term_negate(&t[1])) ||
        (rc = term_add(re, &t[0], &t[1], w, rnd)) || (rc = term_mul(&t[0], a, d, w, again)) || (rc = term_mul(&t[1], b, c, w, again)) || *again)
        return rc;
    return term_add(im, &t[0], &t[1], w, rnd);
}

/* e / (1 + e)**2 for the complex e = exp(-u), u = (x, y) scaled by 2 for tanh, times 4 for tanh: the factor
   s (1 - s) of sigmoid's gradient and 1 - t**2 of tanh's, at a finite point off both axes. It is even in u, so e
   is taken with |x|, where it is at most 1 in magnitude. Where exp(-|x|) is below every format (*far = -1) the parts
   are the ratio (cos y, -sin y) of e's parts, which the factor's parts keep within a relative 3 exp(-|x|). */
static int factor_parts(cpart *part, int *again, int *far, int fn, const value *a, const value *b, int64_t p, cwork *k) {
    int64_t w = p + 32;
    int rc, tanh_ = fn == FN_TANH;
    ivl P, Q, Dr, Di, den, Nr, Ni, t;
    ivl *all[] = {&P, &Q, &Dr, &Di, &den, &Nr, &Ni, &t};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    *again = 0;
    TRY(dyad_abs(&k->a, &a->v));
    TRY(dyad_copy(&k->y2, &b->v));
    if (a->neg) k->y2.m.neg = k->y2.m.n ? !k->y2.m.neg : 0; /* the point -u */
    if (tanh_) {
        TRY(dyad_shift(&k->a, 1));
        TRY(dyad_shift(&k->y2, 1));
    }
    TRY(e_cos_sin(&k->c, &k->s, &k->y2, p));
    int sc = iv_sign(&k->c), ss = iv_sign(&k->s);
    if (!sc || !ss) {
        *again = 1;
        goto done;
    }
    k->a.m.neg = 1;
    TRY(e_exp(&k->E, far, &k->a, p));
    if (*far) {
        /* exp(-|x|) (cos y - i sin y) to within a relative 3 exp(-|x|) */
        part[0].form = part[1].form = P_INTERVAL;
        TRY(ivl_copy(&part[0].x, &k->c));
        TRY(iv_neg(&part[1].x, &k->s));
        goto done;
    }
    /* e = (P, Q); (1 + e)**2 = (Dr, Di); e conj((1 + e)**2) / |1 + e|**4 */
    TRY(ivl_mul(&P, &k->E, &k->c, w));
    TRY(ivl_mul(&Q, &k->E, &k->s, w));
    TRY(iv_neg(&Q, &Q));
    TRY(ivl_add(&t, &k->one, &P, w));
    TRY(ivl_mul(&Dr, &t, &t, w));
    TRY(ivl_mul(&Di, &Q, &Q, w));
    TRY(ivl_sub(&Dr, &Dr, &Di, w));
    TRY(ivl_mul(&Di, &t, &Q, w));
    TRY(iv_shift(&Di, 1));
    TRY(ivl_mul(&den, &Dr, &Dr, w));
    TRY(ivl_mul(&t, &Di, &Di, w));
    TRY(ivl_add(&den, &den, &t, w));
    if (iv_sign(&den) <= 0) {
        *again = 1;
        goto done;
    }
    TRY(ivl_mul(&Nr, &P, &Dr, w));
    TRY(ivl_mul(&t, &Q, &Di, w));
    TRY(ivl_add(&Nr, &Nr, &t, w));
    TRY(ivl_mul(&Ni, &Q, &Dr, w));
    TRY(ivl_mul(&t, &P, &Di, w));
    TRY(ivl_sub(&Ni, &Ni, &t, w));
    part[0].form = part[1].form = P_INTERVAL;
    TRY(iv_div(&part[0].x, &Nr, &den, w));
    TRY(iv_div(&part[1].x, &Ni, &den, w));
    if (tanh_) {
        TRY(iv_shift(&part[0].x, 2));
        TRY(iv_shift(&part[1].x, 2));
    }
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    return rc;
}

/* The multiplier M of fn's gradient, grad * M, at the finite point (a, b): conj(exp(z)) for exp; conj(expm1(z)) + 1
   for expm1; conj((1 - s) s) for sigmoid and conj(1 - t t) for tanh, with the signs of its zeros as PyTorch's
   formula gives them on exact values (the Complex inputs sections' The backward). Where M is past every format
   (*far = 1) or below every step (*far = -1), its parts are held as a positive far scale times the parts given:
   exactly for exp, and to within a relative 3 exp(-|x|) for sigmoid and tanh (factor_parts). */
static int multiplier_parts(cpart *part, int *again, int *far, int fn, const value *a, const value *b, int64_t p, cwork *k) {
    int x0 = !a->v.m.n, y0 = !b->v.m.n, rc;
    *again = 0;
    *far = 0;
    if (fn == FN_EXP || fn == FN_EXPM1) {
        if ((rc = finite_parts(part, again, FN_EXP, a, b, p, k)) || *again) return rc;
        if (!x0 && top_bit(&a->v) >= SATURATED) {
            /* exp(x) (cos y, sin y): the scale exp(x), and cos y and sin y from finite_parts' enclosures */
            *far = dyad_sign(&a->v) > 0 ? 1 : -1;
            part[0].form = P_INTERVAL;
            if ((rc = ivl_copy(&part[0].x, &k->c))) return rc;
            if (part[1].form != P_SPECIAL && (rc = ivl_copy(&part[1].x, &k->s))) return rc;
        }
        /* the conjugate; on the real axis expm1's imaginary part is -(+-0) + 0 = +0 */
        if (part[1].form == P_SPECIAL) part[1].neg = fn == FN_EXP ? !part[1].neg : 0;
        else rc = iv_neg(&part[1].x, &part[1].x);
        return rc;
    }
    if (x0 || y0) {
        /* on an axis the factor is real, and the formula's imaginary part is +0, whose conjugate is -0 */
        set_special(&part[1], VALUE_FINITE, 1);
        if (x0 && y0) return set_exact(&part[0], 1, fn == FN_TANH ? 0 : -2);
        part[0].form = P_INTERVAL;
        int64_t w = p + 32;
        ivl t;
        ivl_init(&t);
        if (x0) {
            /* 1 / (4 cos(y / 2)**2), and for tanh 1 / cos(y)**2 */
            if (!(rc = dyad_copy(&k->y2, &b->v)) && !(fn != FN_TANH && (rc = dyad_shift(&k->y2, -1))) && !(rc = e_cos_sin(&k->c, &k->s, &k->y2, p))) {
                if (!iv_sign(&k->c)) {
                    *again = 1;
                } else if (!(rc = ivl_mul(&t, &k->c, &k->c, w)) && !(rc = iv_div(&part[0].x, &k->one, &t, w)) && fn != FN_TANH) {
                    rc = iv_shift(&part[0].x, -2);
                }
            }
        } else {
            /* e / (1 + e)**2 with e = exp(-|x|), and four times that at 2 x for tanh */
            if (!(rc = dyad_abs(&k->a, &a->v)) && !(fn == FN_TANH && (rc = dyad_shift(&k->a, 1)))) {
                k->a.m.neg = 1;
                if (!(rc = e_exp(&k->E, far, &k->a, p))) {
                    if (*far) {
                        rc = iv_set(&part[0].x, 1, 0); /* exp(-|x|) to within a relative 2 exp(-|x|) */
                    } else if (!(rc = ivl_add(&t, &k->one, &k->E, w)) && !(rc = ivl_mul(&t, &t, &t, w)) && !(rc = iv_div(&part[0].x, &k->E, &t, w)) &&
                               fn == FN_TANH) {
                        rc = iv_shift(&part[0].x, 2);
                    }
                }
            }
        }
        ivl_free(&t);
        return rc;
    }
    if ((rc = factor_parts(part, again, far, fn, a, b, p, k)) || *again) return rc;
    return iv_neg(&part[1].x, &part[1].x);
}

/* The multiplier at a point with a part that is not finite: PyTorch's formula on the forward's special value r. */
static int special_multiplier(term *M, int *again, int fn, const value *a, const value *b, int64_t p, int rnd, cwork *k, cpart *part, term *t /* six */) {
    int64_t w = p + 32;
    int rc;
    if ((rc = special_parts(part, again, fn == FN_EXPM1 ? FN_EXPM1 : fn, a, b, p, k)) || *again) return rc;
    term *r = &t[0], *one = &t[2], *u = &t[3]; /* r two, one, u two; t[5] scratch pair starts at t + 5 is not used */
    if ((rc = term_of_part(&r[0], &part[0], w)) || (rc = term_of_part(&r[1], &part[1], w))) return rc;
    term_set(one, T_FIN, 0);
    if ((rc = iv_set(&one->x, 1, 0))) return rc;
    term zero;
    term_init(&zero);
    term_set(&zero, T_ZERO, 0);
    term scratch[2];
    term_init(&scratch[0]);
    term_init(&scratch[1]);
    if (fn == FN_EXP) {
        /* conj(r) */
        if (!(rc = term_copy(&M[0], &r[0])) && !(rc = term_copy(&M[1], &r[1]))) rc = term_negate(&M[1]);
    } else if (fn == FN_EXPM1) {
        /* conj(r) + 1 */
        if (!(rc = term_negate(&r[1])) && !(rc = term_add(&M[0], &r[0], one, w, rnd))) rc = term_add(&M[1], &r[1], &zero, w, rnd);
    } else {
        /* sigmoid: conj((1 - r) r); tanh: conj(1 - r r) */
        if (fn == FN_SIGMOID) {
            if (!(rc = term_copy(&u[0], &r[0])) && !(rc = term_copy(&u[1], &r[1])) && !(rc = term_negate(&u[0])) && !(rc = term_negate(&u[1])) &&
                !(rc = term_add(&u[0], one, &u[0], w, rnd)) && !(rc = term_add(&u[1], &zero, &u[1], w, rnd)))
                rc = complex_times(&M[0], &M[1], &u[0], &u[1], &r[0], &r[1], w, rnd, again, scratch);
        } else if (!(rc = complex_times(&u[0], &u[1], &r[0], &r[1], &r[0], &r[1], w, rnd, again, scratch)) && !*again && !(rc = term_negate(&u[0])) &&
                   !(rc = term_negate(&u[1])) && !(rc = term_add(&M[0], one, &u[0], w, rnd))) {
            rc = term_add(&M[1], &zero, &u[1], w, rnd);
        }
        if (!rc && !*again) rc = term_negate(&M[1]);
    }
    term_free(&zero);
    term_free(&scratch[0]);
    term_free(&scratch[1]);
    return rc;
}

/* The reference of elements i0 .. i1 - 1 of fn's gradient for complex values, grad times the multiplier: two parts
   per element, the encodings and the exact entries. log1p's is the exact quotient grad / conj(z + 1); log's, grad / conj(z), is
   divide's own reference. */
int complex_function_gradient_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *pg, const unsigned char *g,
                                        int g_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out,
                                        size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    if (fn == FN_LOG) return EXACTREF_INTERNAL;
    if (fn == FN_LOG1P) {
        /* grad / conj(z + 1), the sum exact: divide's exact quotient of the four parts (g, (1 + x, -y)) */
        value z[4];
        dyad one;
        for (int s = 0; s < 4; s++) dyad_init(&z[s].v);
        dyad_init(&one);
        int rc = dyad_set_si(&one, 1, 0);
        for (size_t i = i0; !rc && i < i1; i++) {
            *at = i;
            if ((rc = part_read(&z[0], pg, g, 2 * i, g_big)) || (rc = part_read(&z[1], pg, g, 2 * i + 1, g_big)) || (rc = part_read(&z[2], px, x, 2 * i, x_big)) ||
                (rc = part_read(&z[3], px, x, 2 * i + 1, x_big)))
                break;
            if (z[2].kind == VALUE_FINITE) {
                if ((rc = dyad_add_exact(&z[2].v, &z[2].v, &one))) break;
                z[2].neg = z[2].v.m.neg; /* -1 + 1 is +0 */
            }
            /* the conjugate */
            z[3].neg = !z[3].neg;
            if (z[3].kind == VALUE_FINITE && z[3].v.m.n) z[3].v.m.neg = z[3].neg;
            rc = complex_quotient_store(enc, flags, mids, i - i0, z, out, size, rnd, ovf);
        }
        for (int s = 0; s < 4; s++) dyad_free(&z[s].v);
        dyad_free(&one);
        return rc;
    }
    value a, b, gv[2];
    cpart part[2], res[2];
    cwork k;
    bigint bits;
    term G[2], M[2], R[2], t[6], scratch[2];
    term *terms[] = {&G[0], &G[1], &M[0], &M[1], &R[0], &R[1], &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &scratch[0], &scratch[1]};
    for (size_t s = 0; s < sizeof terms / sizeof *terms; s++) term_init(terms[s]);
    dyad_init(&a.v);
    dyad_init(&b.v);
    for (int s = 0; s < 2; s++) {
        dyad_init(&gv[s].v);
        cpart_init(&part[s]);
        cpart_init(&res[s]);
    }
    big_init(&bits);
    int rc = cwork_init(&k);
    int64_t first = out->man_bits + 17 > 144 ? out->man_bits + 17 : 144;
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&a, px, x, 2 * i, x_big)) || (rc = part_read(&b, px, x, 2 * i + 1, x_big)) || (rc = part_read(&gv[0], pg, g, 2 * i, g_big)) ||
            (rc = part_read(&gv[1], pg, g, 2 * i + 1, g_big)) || (rc = term_of_value(&G[0], &gv[0])) || (rc = term_of_value(&G[1], &gv[1])))
            break;
        int finite = a.kind == VALUE_FINITE && b.kind == VALUE_FINITE, done = 0;
        for (int64_t p = first; !rc && !done; p *= 2) {
            int again = 0, far = 0, none[2] = {0, 0};
            int64_t w = p + 32;
            if (p > cap) {
                rc = EXACTREF_UNDECIDED;
                break;
            }
            if (finite) {
                if ((rc = multiplier_parts(part, &again, &far, fn, &a, &b, p, &k)) || again) continue;
                if ((rc = term_of_part(&M[0], &part[0], w)) || (rc = term_of_part(&M[1], &part[1], w))) break;
            } else if ((rc = special_multiplier(M, &again, fn, &a, &b, p, rnd, &k, part, t)) || again) {
                continue;
            }
            if ((rc = complex_times(&R[0], &R[1], &G[0], &G[1], &M[0], &M[1], w, rnd, &again, scratch)) || again) continue;
            /* a far multiplier: each finite part of g times its ratio parts, of at least 2**-LIMIT in magnitude, has
               the sign of the part of g M, which is then past every format or below every step */
            for (int s = 0; !rc && far && !again && s < 2; s++) {
                if (R[s].kind != T_FIN) continue;
                int sign = iv_sign(&R[s].x);
                if (sign && !(rc = iv_reach(&k.tmp, &k.S, &R[s].x)) && top_bit(&k.tmp) >= -EXACT_LIMIT) rc = iv_set(&R[s].x, sign, far * 4 * EXACT_LIMIT);
                else again = 1;
            }
            if (rc || again) continue;
            for (int s = 0; !rc && s < 2; s++) {
                if (R[s].kind == T_FIN) {
                    res[s].form = P_INTERVAL;
                    rc = ivl_copy(&res[s].x, &R[s].x);
                } else {
                    set_special(&res[s], R[s].kind == T_NAN ? VALUE_NAN : R[s].kind == T_INF ? VALUE_INFINITE : VALUE_FINITE, R[s].neg);
                }
                if (!rc) rc = store_part(enc, flags, mids, 2 * (i - i0) + (size_t)s, out, size, rnd, ovf, &res[s], p, &none[s], &bits);
            }
            done = !none[0] && !none[1];
        }
    }
    for (size_t s = 0; s < sizeof terms / sizeof *terms; s++) term_free(terms[s]);
    dyad_free(&a.v);
    dyad_free(&b.v);
    for (int s = 0; s < 2; s++) {
        dyad_free(&gv[s].v);
        cpart_free(&part[s]);
        cpart_free(&res[s]);
    }
    big_free(&bits);
    cwork_free(&k);
    return rc;
}

/* ---- logsumexp of complex rows (proofs/logsumexp.md, Complex inputs): log(S) with S the sum of exp(z_j - m), m the
   largest real part, and m added to the real part. An element whose real part is -inf, with a finite imaginary part,
   has the weight 0 and is not kept. ---- */

typedef struct {
    const value *a, *b; /* the row's real and imaginary parts */
} zrow;

/* the order of elements i and j by real part, then by imaginary part */
static int z_cmp(const zrow *z, size_t i, size_t j) {
    int c = dyad_cmp(&z->a[i].v, &z->a[j].v);
    return c ? c : dyad_cmp(&z->b[i].v, &z->b[j].v);
}

static void z_sift(const zrow *z, size_t *idx, size_t root, size_t n) {
    for (;;) {
        size_t child = 2 * root + 1;
        if (child >= n) return;
        if (child + 1 < n && z_cmp(z, idx[child], idx[child + 1]) < 0) child++;
        if (z_cmp(z, idx[root], idx[child]) >= 0) return;
        size_t t = idx[root];
        idx[root] = idx[child];
        idx[child] = t;
        root = child;
    }
}

/* The shape of a row's kept elements (idx, k of them), which it sorts by real part and then by imaginary part: the
   top group H, the elements of the largest real part m, at idx[*h0 ..]; whether H is its own mirror image in the
   imaginary direction about one angle theta (*hmir: its imaginary parts pair up to 2 theta; *twice = 2 theta, else
   0), whether they are theta - a and theta + a alone for one a >= 0 (*hpair), and whether its elements are all equal
   (*hsame); and for each element j whether its group of equal real parts
   is its own mirror image about theta (sym[j]). The row is its own mirror image where every group is. */
static int row_shape(size_t *h0, int *hmir, int *hpair, int *hsame, dyad *twice, unsigned char *sym, const zrow *z, size_t *idx, size_t k, dyad *t) {
    for (size_t i = k / 2; i-- > 0;) z_sift(z, idx, i, k);
    for (size_t end = k; end-- > 1;) {
        size_t s = idx[0];
        idx[0] = idx[end];
        idx[end] = s;
        z_sift(z, idx, 0, end);
    }
    size_t top = k - 1;
    for (*h0 = top; *h0 > 0 && !dyad_cmp(&z->a[idx[*h0 - 1]].v, &z->a[idx[top]].v); --*h0) {
    }
    *hsame = !dyad_cmp(&z->b[idx[*h0]].v, &z->b[idx[top]].v);
    int rc = dyad_add_exact(twice, &z->b[idx[*h0]].v, &z->b[idx[top]].v);
    *hmir = 1;
    for (size_t i = *h0, j = top; !rc && *hmir && i <= j; i++, j--) {
        if ((rc = dyad_add_exact(t, &z->b[idx[i]].v, &z->b[idx[j]].v))) break;
        *hmir = !dyad_cmp(t, twice);
        if (i == j) break;
    }
    if (!rc && !*hmir) rc = dyad_set_si(twice, 0, 0); /* the groups about 0 */
    *hpair = *hmir;
    for (size_t i = *h0 + 1; *hpair && i < top; i++) *hpair = !dyad_cmp(&z->b[idx[i]].v, &z->b[idx[*h0]].v) || !dyad_cmp(&z->b[idx[i]].v, &z->b[idx[top]].v);
    for (size_t g0 = 0; !rc && g0 < k;) {
        size_t g1 = g0 + 1;
        while (g1 < k && !dyad_cmp(&z->a[idx[g1]].v, &z->a[idx[g0]].v)) g1++;
        int yes = 1;
        for (size_t i = g0, j = g1 - 1; !rc && yes && i <= j; i++, j--) {
            if ((rc = dyad_add_exact(t, &z->b[idx[i]].v, &z->b[idx[j]].v))) break;
            yes = !dyad_cmp(t, twice);
            if (i == j) break;
        }
        for (size_t i = g0; i < g1; i++) sym[idx[i]] = (unsigned char)yes;
        g0 = g1;
    }
    return rc;
}

/* A real quantity exp(s) v, s <= 0 an exact dyadic and v an interval, or exactly zero: it keeps the sign and the
   leading terms of a sum whose scale is below every format. */
typedef struct {
    int zero;
    dyad s;
    ivl v;
} sval;

static void sv_init(sval *a) {
    a->zero = 1;
    dyad_init(&a->s);
    ivl_init(&a->v);
}

static void sv_free(sval *a) {
    dyad_free(&a->s);
    ivl_free(&a->v);
}

static int sv_copy(sval *r, const sval *a) {
    if (r == a) return 0;
    r->zero = a->zero;
    int rc = dyad_copy(&r->s, &a->s);
    return rc ? rc : ivl_copy(&r->v, &a->v);
}

/* r = exp(s) v (s = 0 where NULL), zero where v is the point 0 */
static int sv_set(sval *r, const dyad *s, const ivl *v) {
    r->zero = iv_zero(v);
    int rc = s ? dyad_copy(&r->s, s) : dyad_set_si(&r->s, 0, 0);
    return rc ? rc : ivl_copy(&r->v, v);
}

/* exp(d) at p bits for a dyadic d <= 0: where it is below 2**(-1.44 * 2**21) (*far), the interval [0, 2**(-2 LIMIT)],
   which holds it */
static int weight(ivl *E, int *far, const dyad *d, int64_t p) {
    int rc = e_exp(E, far, d, p);
    if (!rc && *far && !(rc = dyad_set_si(&E->lo, 0, 0))) rc = dyad_set_si(&E->hi, 1, -2 * EXACT_LIMIT);
    return rc;
}

/* r = a x for an interval x */
static int sv_scale(sval *r, const sval *a, const ivl *x, int64_t w) {
    if (a->zero || iv_zero(x)) {
        r->zero = 1;
        return 0;
    }
    int rc = r == a ? 0 : dyad_copy(&r->s, &a->s);
    r->zero = 0;
    return rc ? rc : ivl_mul(&r->v, &a->v, x, w);
}

/* r = a b */
static int sv_mul(sval *r, const sval *a, const sval *b, int64_t w) {
    if (a->zero || b->zero) {
        r->zero = 1;
        return 0;
    }
    int rc = ivl_mul(&r->v, &a->v, &b->v, w);
    r->zero = 0;
    return rc ? rc : dyad_add_exact(&r->s, &a->s, &b->s);
}

/* r = a + b, held at the larger scale: the other term's v times the weight of the scales' difference */
static int sv_add(sval *r, const sval *a, const sval *b, int64_t p, int64_t w) {
    if (a->zero) return sv_copy(r, b);
    if (b->zero) return sv_copy(r, a);
    int order = dyad_cmp(&a->s, &b->s);
    if (!order) {
        int rc = ivl_add(&r->v, &a->v, &b->v, w);
        r->zero = 0;
        return rc ? rc : r == a ? 0 : dyad_copy(&r->s, &a->s);
    }
    const sval *hi = order > 0 ? a : b, *lo = hi == a ? b : a;
    dyad d, minus;
    ivl E;
    dyad_init(&d);
    dyad_init(&minus);
    ivl_init(&E);
    int far, rc = dyad_neg(&minus, &hi->s);
    if (!rc && !(rc = dyad_add_exact(&d, &lo->s, &minus)) && !(rc = weight(&E, &far, &d, p)) && !(rc = ivl_mul(&E, &E, &lo->v, w)) &&
        !(rc = ivl_add(&r->v, &hi->v, &E, w)) && r != hi)
        rc = dyad_copy(&r->s, &hi->s);
    r->zero = 0;
    dyad_free(&d);
    dyad_free(&minus);
    ivl_free(&E);
    return rc;
}

/* exp(s) v as an interval, from the weight of s (*far where that is [0, 2**(-2 LIMIT)]) */
static int sv_enclose(ivl *r, int *far, const sval *a, int64_t p, int64_t w) {
    *far = 0;
    if (a->zero) return iv_set(r, 0, 0);
    if (!a->s.m.n) return ivl_copy(r, &a->v);
    ivl E;
    ivl_init(&E);
    int rc = weight(&E, far, &a->s, p);
    if (!rc) rc = ivl_mul(r, &E, &a->v, w);
    ivl_free(&E);
    return rc;
}

/* A row's sums at p bits, turned by -theta (m the largest real part, H the top group, L the others):
   X + i Y = S exp(-m - i theta) = (T_r + D_r) + i (T_i + D_i), with T the sum over H of exp(i (y_j - theta)) (T_i = 0
   where H is its own mirror image about theta) and D the sum over L of exp(x_j - m + i (y_j - theta)), D_i without the
   groups that are their own mirror image about theta, whose sines cancel exactly. D_r is held at the scale
   exp(m2 - m), m2 the largest real part in L, and D_i at that of its own largest real part; N = X**2 + Y**2. Where c
   is not NULL, every element is turned by itself, c[j] and s[j] are cos and sin of y_j - theta, and for j in L f[j]
   is its weight exp(x_j - m2) (ff[j] where far); where c is NULL, L's sums are formed unturned, those groups apart,
   and turned once. E2 is the weight of m2 - m (e2far where far). */
typedef struct {
    ivl Tr, Ti, t, E, E2, cj, sj, ct, st, Br, Bi, Cr, Ci;
    int e2far;
    sval Dr, Di, X, Y, N, a;
    dyad d, m2, xg, minus;
} rsums;

static void rsums_init(rsums *q) {
    ivl *ivs[] = {&q->Tr, &q->Ti, &q->t, &q->E, &q->E2, &q->cj, &q->sj, &q->ct, &q->st, &q->Br, &q->Bi, &q->Cr, &q->Ci};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_init(ivs[i]);
    sval *svs[] = {&q->Dr, &q->Di, &q->X, &q->Y, &q->N, &q->a};
    for (size_t i = 0; i < sizeof svs / sizeof *svs; i++) sv_init(svs[i]);
    dyad *ds[] = {&q->d, &q->m2, &q->xg, &q->minus};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
}

static void rsums_free(rsums *q) {
    ivl *ivs[] = {&q->Tr, &q->Ti, &q->t, &q->E, &q->E2, &q->cj, &q->sj, &q->ct, &q->st, &q->Br, &q->Bi, &q->Cr, &q->Ci};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_free(ivs[i]);
    sval *svs[] = {&q->Dr, &q->Di, &q->X, &q->Y, &q->N, &q->a};
    for (size_t i = 0; i < sizeof svs / sizeof *svs; i++) sv_free(svs[i]);
    dyad *ds[] = {&q->d, &q->m2, &q->xg, &q->minus};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
}

/* r = Re or (im) Im of exp(-i theta) (ar + i ai), from (ct, st): ct ar + st ai, or ct ai - st ar */
static int turned(rsums *q, ivl *r, int im, const ivl *ar, const ivl *ai, int64_t w) {
    int rc = ivl_mul(r, &q->ct, im ? ai : ar, w);
    if (!rc && !(rc = ivl_mul(&q->t, &q->st, im ? ar : ai, w))) rc = im ? ivl_sub(r, r, &q->t, w) : ivl_add(r, r, &q->t, w);
    return rc;
}

static int row_sums(rsums *q, ivl *c, ivl *s, ivl *f, unsigned char *ff, const zrow *z, const size_t *idx, size_t k, size_t h0, int hmir,
                    const dyad *theta, const unsigned char *sym, int64_t p, int64_t w) {
    dyad nt = *theta; /* a read-only view of -theta */
    nt.m.neg = nt.m.n && !nt.m.neg;
    const dyad *m = &z->a[idx[k - 1]].v;
    int far, each = c != NULL, turn = !each && theta->m.n, rc = iv_set(&q->Tr, 0, 0);
    if (!rc && !(rc = iv_set(&q->Ti, 0, 0)) && turn) rc = e_cos_sin(&q->ct, &q->st, theta, p);
    for (size_t i = each ? 0 : h0; !rc && i < k; i++) {
        size_t j = idx[i];
        ivl *cj = each ? &c[j] : &q->cj, *sj = each ? &s[j] : &q->sj;
        if ((rc = dyad_add_exact(&q->d, &z->b[j].v, &nt)) || (rc = e_cos_sin(cj, sj, &q->d, p))) break;
        if (i >= h0 && !(rc = ivl_add(&q->Tr, &q->Tr, cj, w)) && !hmir) rc = ivl_add(&q->Ti, &q->Ti, sj, w);
    }
    q->Dr.zero = q->Di.zero = 1;
    if (!rc && h0) {
        /* from m2: B over the groups that are not their own mirror image, C over those that are; D_i again from their
           largest real part xg where xg < m2 */
        size_t g = h0;
        while (g > 0 && sym[idx[g - 1]]) g--;
        ivl *zeros[] = {&q->Br, &q->Bi, &q->Cr, &q->Ci};
        for (size_t i = 0; !rc && i < 4; i++) rc = iv_set(zeros[i], 0, 0);
        if (!rc && !(rc = dyad_copy(&q->m2, &z->a[idx[h0 - 1]].v)) && !(rc = dyad_neg(&q->minus, &q->m2)))
            rc = dyad_copy(&q->xg, g ? &z->a[idx[g - 1]].v : &q->m2);
        int same = !rc && g && !dyad_cmp(&q->xg, &q->m2);
        for (int pass = 0; !rc && pass < 1 + (g && !same); pass++) {
            if (pass && !(rc = dyad_neg(&q->minus, &q->xg)) && !(rc = iv_set(&q->Br, 0, 0))) rc = iv_set(&q->Bi, 0, 0);
            for (size_t i = pass ? g : h0; !rc && i-- > 0;) {
                size_t j = idx[i];
                if (pass && sym[j]) continue;
                ivl *cj = each ? &c[j] : &q->cj, *sj = each ? &s[j] : &q->sj, *fj = each && !pass ? &f[j] : &q->E;
                if (!each && (rc = e_cos_sin(cj, sj, &z->b[j].v, p))) break;
                if ((rc = dyad_add_exact(&q->d, &z->a[j].v, &q->minus)) || (rc = weight(fj, &far, &q->d, p))) break;
                if (each && !pass) ff[j] = (unsigned char)far;
                ivl *r = sym[j] ? &q->Cr : &q->Br, *im = sym[j] ? &q->Ci : &q->Bi;
                if ((rc = ivl_mul(&q->t, fj, cj, w)) || (rc = ivl_add(r, r, &q->t, w)) || (rc = ivl_mul(&q->t, fj, sj, w)) || (rc = ivl_add(im, im, &q->t, w))) break;
            }
            if (rc || pass) break;
            /* D_r = Re of (B + C) turned */
            if ((rc = ivl_add(&q->Cr, &q->Cr, &q->Br, w)) || (rc = ivl_add(&q->Ci, &q->Ci, &q->Bi, w))) break;
            rc = turn ? turned(q, &q->Dr.v, 0, &q->Cr, &q->Ci, w) : ivl_copy(&q->Dr.v, &q->Cr);
        }
        if (!rc && g) rc = turn ? turned(q, &q->Di.v, 1, &q->Br, &q->Bi, w) : ivl_copy(&q->Di.v, &q->Bi);
        if (!rc && !(rc = dyad_neg(&q->minus, m)) && !(rc = dyad_add_exact(&q->Dr.s, &q->m2, &q->minus)) && !(rc = weight(&q->E2, &q->e2far, &q->Dr.s, p)) && g) {
            q->Di.zero = 0;
            rc = dyad_add_exact(&q->Di.s, &q->xg, &q->minus);
        }
        q->Dr.zero = 0;
    }
    /* X, Y, and N */
    if (!rc && !(rc = sv_set(&q->a, NULL, &q->Tr)) && !(rc = sv_add(&q->X, &q->a, &q->Dr, p, w))) {
        if (hmir) rc = sv_copy(&q->Y, &q->Di);
        else if (!(rc = sv_set(&q->a, NULL, &q->Ti))) rc = sv_add(&q->Y, &q->a, &q->Di, p, w);
    }
    if (!rc && !(rc = sv_mul(&q->N, &q->X, &q->X, w)) && !(rc = sv_mul(&q->a, &q->Y, &q->Y, w))) rc = sv_add(&q->N, &q->N, &q->a, p, w);
    return rc;
}

/* log(1 + u) for u > -1 rounded to the side: between u / (1 + u) and u where |u| < 2**-p, else Lemma Y on the exact 1 + u */
static int log1p_end(dyad *r, const dyad *u, int64_t p, int64_t w, int up) {
    if (!u->m.n) return dyad_set_si(r, 0, 0);
    dyad one, t;
    dyad_init(&one);
    dyad_init(&t);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc && top_bit(u) < -p) {
        if (up) rc = dyad_copy(r, u);
        else if (!(rc = dyad_add(&t, &one, u, w, dyad_sign(u) > 0))) rc = dyad_div(r, u, &t, w, 0);
    } else if (!rc && !(rc = dyad_add_exact(&t, &one, u))) {
        rc = log_end(r, &t, p, up);
    }
    dyad_free(&one);
    dyad_free(&t);
    return rc;
}

/* A signed enclosure [lo, hi] of a transcendental value written with its entry; *none while its sign is open or it
   must narrow. */
static int store_signed(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                        const ivl *x, int *none, bigint *bits) {
    entry e;
    int rc = interval_rounding(bits, &e, none, out, rnd, ovf, &x->lo, &x->hi);
    if (!rc && !*none) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    return rc;
}

/* An exact dyadic, or a zero of the sign given, written with its entry. */
static int store_dyad(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                      const dyad *v, int zero_neg, bigint *bits) {
    entry e;
    bigint mag = big_magnitude(&v->m);
    int neg = v->m.n ? v->m.neg : zero_neg, rc = floatfmt_encode(bits, out, VALUE_FINITE, neg, &mag, v->e, rnd, ovf);
    if (!rc) rc = entry_value(&e, VALUE_FINITE, neg, &mag, v->e);
    if (!rc) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    return rc;
}

/* The reference of rows r0 .. r1 - 1 of n complex elements each: two parts per row, the encodings and the exact
   entries. The real part is exactly the element's for a row of one kept element and is otherwise transcendental;
   with one element of the largest real part m it is m plus the offset log|1 + D| (row_sums), decided by its sign
   where it lies closer to m than any precision resolves. The imaginary part is exactly theta where the row is its own
   mirror image about a theta inside (-pi, pi) and S exp(-i theta) is positive (a zero by IEEE 754's rules on the
   terms' zeros), and is otherwise transcendental: theta plus an offset, decided the same way, where only the top group
   is its own mirror image and X is positive, and on the negative real axis pi. Returns EXACTREF_UNDECIDED with *at the row's first element
   where the cap left a part undecided, and EXACTREF_DOMAIN with *at the element where a row has a non-finite element
   that is not a real part of -inf beside a finite imaginary part, or has no kept element. */
int complex_logsumexp_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *px, const unsigned char *x, int x_big,
                                size_t r0, size_t r1, size_t n, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    size_t slots = n ? n : 1;
    value *a = malloc(slots * sizeof *a), *b = malloc(slots * sizeof *b);
    size_t *idx = malloc(slots * sizeof *idx);
    unsigned char *sym = malloc(slots);
    if (!a || !b || !idx || !sym) {
        free(a);
        free(b);
        free(idx);
        free(sym);
        return EXACTREF_NOMEM;
    }
    for (size_t j = 0; j < slots; j++) {
        dyad_init(&a[j].v);
        dyad_init(&b[j].v);
    }
    rsums q;
    rsums_init(&q);
    sval u;
    sv_init(&u);
    ivl t, re, im, pi, SR, SI, cr, ci;
    ivl *ivs[] = {&t, &re, &im, &pi, &SR, &SI, &cr, &ci};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_init(ivs[i]);
    dyad twice, theta, tmp, most;
    dyad *ds[] = {&twice, &theta, &tmp, &most};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    cpart part;
    cpart_init(&part);
    bigint bits;
    big_init(&bits);
    zrow z = {a, b};
    int rc = 0;
    int64_t first = (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32;
    for (size_t r = r0; !rc && r < r1; r++) {
        size_t el = 2 * (r - r0), kept = 0, top = 0, h0;
        int all_zero = 1, zeros_neg = 1, zeros_pos = 1;
        for (size_t j = 0; !rc && j < n; j++) {
            *at = r * n + j;
            if ((rc = part_read(&a[j], px, x, 2 * (r * n + j), x_big)) || (rc = part_read(&b[j], px, x, 2 * (r * n + j) + 1, x_big))) break;
            if (b[j].kind != VALUE_FINITE || a[j].kind == VALUE_NAN || (a[j].kind == VALUE_INFINITE && !a[j].neg)) {
                rc = EXACTREF_DOMAIN;
            } else if (a[j].kind == VALUE_FINITE) {
                if (!kept || dyad_cmp(&a[j].v, &a[top].v) > 0) top = j;
                idx[kept++] = j;
                if (b[j].v.m.n) all_zero = 0;
                else if (b[j].neg) zeros_pos = 0;
                else zeros_neg = 0;
            } else {
                /* a weight of 0 times cos + i sin: its imaginary zero has sin's sign */
                int sign = b[j].v.m.n ? 0 : b[j].neg ? -1 : 1;
                for (int64_t p = 64; !rc && !sign; p *= 2) {
                    if (!(rc = e_cos_sin(&cr, &ci, &b[j].v, p))) sign = iv_sign(&ci);
                }
                if (sign < 0) zeros_pos = 0;
                else zeros_neg = 0;
            }
        }
        *at = r * n;
        if (!rc && !kept) rc = EXACTREF_DOMAIN;
        if (rc) break;
        int hmir, hpair, hsame, mirror = 1, re_done = 0, im_done = 0;
        if ((rc = row_shape(&h0, &hmir, &hpair, &hsame, &twice, sym, &z, idx, kept, &tmp)) || (rc = dyad_copy(&theta, &twice)) || (rc = dyad_shift(&theta, -1))) break;
        for (size_t i = 0; i < kept; i++) mirror &= sym[idx[i]];
        top = idx[kept - 1];
        if (kept == 1) {
            if ((rc = store_dyad(enc, flags, mids, el, out, size, rnd, ovf, &a[top].v, a[top].neg, &bits))) break;
            re_done = 1;
        }
        for (int64_t p = first; !rc && !(re_done && im_done); p *= 2) {
            if (p > cap) {
                rc = EXACTREF_UNDECIDED;
                break;
            }
            int64_t wp = p + 64;
            int none, far;
            if ((rc = row_sums(&q, NULL, NULL, NULL, NULL, &z, idx, kept, h0, hmir, &theta, sym, p, wp)) || (rc = pi_bounds(&pi.lo, &pi.hi, p))) break;
            if (!re_done && h0 == kept - 1) {
                /* one element of the largest real part: m plus the offset log(1 + u) / 2, u = 2 D_r + D_r**2 + D_i**2 */
                sval *D = &q.a;
                int sign = 0;
                if (!(rc = sv_copy(&u, &q.Dr)) && !(rc = iv_shift(&u.v, 1)) && !(rc = sv_mul(D, &q.Dr, &q.Dr, wp)) && !(rc = sv_add(&u, &u, D, p, wp)) &&
                    !(rc = sv_mul(D, &q.Di, &q.Di, wp)) && !(rc = sv_add(&u, &u, D, p, wp)) && !(rc = sv_enclose(&t, &far, &u, p, wp)))
                    sign = iv_sign(&u.v);
                if (!rc && sign && !(rc = dyad_set_si(&tmp, -1, 0)) && dyad_cmp(&t.lo, &tmp) > 0) {
                    part.form = P_OFFSET;
                    if (far) {
                        rc = iv_set(&part.x, sign, -4 * EXACT_LIMIT); /* the offset's sign, below 2**-LIMIT */
                    } else if (!(rc = log1p_end(&part.x.lo, &t.lo, p, wp, 0)) && !(rc = log1p_end(&part.x.hi, &t.hi, p, wp, 1))) {
                        rc = iv_shift(&part.x, -1);
                    }
                    if (!rc && !(rc = dyad_copy(&part.at, &a[top].v)) && !(rc = store_part(enc, flags, mids, el, out, size, rnd, ovf, &part, p, &none, &bits)))
                        re_done = !none;
                }
                if (rc) break;
            } else if (!re_done) {
                /* m + log(N) / 2 */
                if (!(rc = sv_enclose(&t, &far, &q.N, p, wp)) && dyad_sign(&t.lo) > 0 && !(rc = log_end(&re.lo, &t.lo, p, 0)) && !(rc = log_end(&re.hi, &t.hi, p, 1)) &&
                    !(rc = iv_shift(&re, -1)) && !(rc = dyad_add(&re.lo, &re.lo, &a[top].v, wp, 0)) && !(rc = dyad_add(&re.hi, &re.hi, &a[top].v, wp, 1)) &&
                    !(rc = store_signed(enc, flags, mids, el, out, size, rnd, ovf, &re, &none, &bits)))
                    re_done = !none;
                if (rc) break;
            }
            if (im_done) continue;
            /* the angle: theta plus that of X + i Y, X of its sign once known */
            int xs = iv_sign(&q.X.v), ys = q.Y.zero ? 0 : iv_sign(&q.Y.v), inside = 0, general = 0;
            if (!xs || (!q.Y.zero && !ys)) continue;
            if (!(rc = dyad_abs(&tmp, &theta))) inside = dyad_cmp(&tmp, &pi.lo) < 0 ? 1 : dyad_cmp(&tmp, &pi.hi) > 0 ? 0 : -1;
            if (rc) break;
            if (inside < 0) continue; /* a dyadic is never pi */
            if (mirror && xs > 0 && inside) {
                /* the angle is theta itself; a zero's sign is the sum's of the terms' zeros */
                int zero_neg = !all_zero ? rnd == ROUND_TOWARD_NEGATIVE : zeros_neg ? 1 : zeros_pos ? 0 : rnd == ROUND_TOWARD_NEGATIVE;
                if ((rc = store_dyad(enc, flags, mids, el + 1, out, size, rnd, ovf, &theta, zero_neg, &bits))) break;
                im_done = 1;
            } else if (mirror && xs < 0 && !theta.m.n) {
                /* the negative real axis: pi */
                if ((rc = store_signed(enc, flags, mids, el + 1, out, size, rnd, ovf, &pi, &none, &bits))) break;
                im_done = !none;
            } else if (hmir && xs > 0 && inside) {
                /* theta plus atan(Y / X), inside (-pi, pi) while |theta| and the offset's magnitude stay below pi */
                if ((rc = sv_enclose(&t, &far, &q.Y, p, wp))) break;
                part.form = P_OFFSET;
                if (far) {
                    rc = iv_set(&part.x, ys, -4 * EXACT_LIMIT);
                } else if (!(rc = ys < 0 ? iv_neg(&t, &t) : 0) && !(rc = atan2_range(&part.x.lo, &part.x.hi, &q.X.v.lo, &q.X.v.hi, &t.lo, &t.hi, p)) && ys < 0) {
                    rc = iv_neg(&part.x, &part.x);
                }
                if (rc) break;
                if (!far && !(rc = iv_reach(&tmp, &most, &part.x)) && !(rc = dyad_abs(&tmp, &theta)) && !(rc = dyad_add(&tmp, &tmp, &most, wp, 1)))
                    general = dyad_cmp(&tmp, &pi.lo) >= 0;
                if (!rc && !general && !(rc = dyad_copy(&part.at, &theta)) && !(rc = store_part(enc, flags, mids, el + 1, out, size, rnd, ovf, &part, p, &none, &bits)))
                    im_done = !none;
                if (rc) break;
            } else {
                general = 1;
            }
            if (!general) continue;
            /* the angle over the box of S exp(-m) = exp(i theta) (X + i Y), which must keep the sign of each part */
            if ((rc = sv_enclose(&SR, &far, &q.X, p, wp)) || (rc = sv_enclose(&t, &far, &q.Y, p, wp))) break;
            int si = ys;
            if (theta.m.n) {
                if ((rc = e_cos_sin(&cr, &ci, &theta, p)) || (rc = ivl_mul(&SI, &ci, &SR, wp)) || (rc = ivl_mul(&re, &cr, &t, wp)) || (rc = ivl_add(&SI, &SI, &re, wp)) ||
                    (rc = ivl_mul(&SR, &cr, &SR, wp)) || (rc = ivl_mul(&re, &ci, &t, wp)) || (rc = ivl_sub(&SR, &SR, &re, wp)))
                    break;
                si = iv_sign(&SI);
            } else if ((rc = ivl_copy(&SI, &t))) {
                break;
            }
            int sr = iv_sign(&SR);
            if (!sr || !si) continue;
            if (si < 0 && (rc = iv_neg(&SI, &SI))) break;
            if ((rc = atan2_range(&im.lo, &im.hi, &SR.lo, &SR.hi, &SI.lo, &SI.hi, p))) break;
            if (si < 0 && (rc = iv_neg(&im, &im))) break;
            if ((rc = store_signed(enc, flags, mids, el + 1, out, size, rnd, ovf, &im, &none, &bits))) break;
            im_done = !none;
        }
    }
    for (size_t j = 0; j < slots; j++) {
        dyad_free(&a[j].v);
        dyad_free(&b[j].v);
    }
    free(a);
    free(b);
    free(idx);
    free(sym);
    rsums_free(&q);
    sv_free(&u);
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_free(ivs[i]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    cpart_free(&part);
    big_free(&bits);
    return rc;
}

/* The bounds of rows r0 .. r1 - 1 of n complex elements each, two parts per row (proofs/logsumexp.md, Complex
   inputs, The model): X_j = fl(x_j - m) with m the largest real part; exp's model at (X_j, y_j); the complex sum in
   any order (Lemma A on each part); log's model by the method on the sum's box; m added to the real part. rx, mx,
   units and refs as complex_function_bounds takes them. */
int complex_logsumexp_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int method, const partfmt *px,
                             const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t r0, size_t r1,
                             size_t n, const floatfmt *compute, int flush, const int64_t *units, const floatfmt *out, const floatfmt *f64, size_t size,
                             int rnd, int ovf, const unsigned char *refs, int64_t w) {
    cmodel m;
    const int64_t emin_x = part_flush_emin(px, compute->emin); /* the read threshold */
    int rc = cmodel_init(&m, compute, flush, units, w);
    size_t slots = n ? n : 1;
    ivl *bx = malloc(2 * slots * sizeof *bx);
    unsigned char *state = malloc(slots); /* 0 kept, 1 not kept, 2 an exact zero imaginary part of a negative sign */
    if (!bx || !state) {
        free(bx);
        free(state);
        cmodel_free(&m);
        return EXACTREF_NOMEM;
    }
    for (size_t j = 0; j < 2 * slots; j++) ivl_init(&bx[j]);
    value v, rv;
    dyad_init(&v.v);
    dyad_init(&rv.v);
    ivl top, X, tr, ti, SR, SI, lre, lim;
    ivl *ivs[] = {&top, &X, &tr, &ti, &SR, &SI, &lre, &lim};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_init(ivs[i]);
    dyad mass[2], err, G, r, t, theta, minus;
    dyad *ds[] = {&mass[0], &mass[1], &err, &G, &r, &t, &theta, &minus};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    if (!rc && !(rc = dyad_set_si(&r, 1, -(compute->man_bits + 1)))) rc = floatfmt_threshold(&theta, NULL, compute);
    for (size_t row = r0; !rc && row < r1; row++) {
        size_t at = 2 * (row - r0), kept = 0;
        int open = 0, have = 0, zero_im = 1, zeros_neg = 1;
        for (size_t j = 0; !rc && j < n; j++) {
            int dropped = 0;
            state[j] = 0;
            for (int s = 0; !rc && s < 2; s++) {
                size_t part = 2 * (row * n + j) + (size_t)s;
                rv.kind = VALUE_FINITE;
                rv.neg = 0;
                if ((rc = part_read(&v, px, x, part, x_big)) || (rc = dyad_set_si(&rv.v, 0, 0))) break;
                if (rx && ((rc = part_read(&rv, &f64p, rx, part, rx_big)) || (rc = part_radius(&rv, &v, flush ? &emin_x : NULL)))) break;
                if (flush && rv.kind == VALUE_FINITE && !rv.v.m.n && v.kind == VALUE_FINITE && v.v.m.n && top_bit(&v.v) < emin_x && (rc = dyad_abs(&rv.v, &v.v)))
                    break;
                int uncertain = rv.kind != VALUE_FINITE || rv.v.m.n || (mx && mx[part]);
                if ((mx && mx[part]) || rv.kind != VALUE_FINITE || (uncertain && v.kind != VALUE_FINITE)) {
                    open = 1;
                } else if (v.kind != VALUE_FINITE) {
                    if (s == 0 && v.kind == VALUE_INFINITE && v.neg) dropped = 1;
                    else open = 1;
                } else {
                    ivl *b = &bx[2 * j + (size_t)s];
                    if ((rc = dyad_neg(&minus, &rv.v)) || (rc = dyad_add_exact(&b->lo, &v.v, &minus)) || (rc = dyad_add_exact(&b->hi, &v.v, &rv.v))) break;
                    if (s == 1) {
                        if (v.v.m.n || uncertain) zero_im = 0;
                        else if (v.neg) state[j] = 2;
                        else zeros_neg = 0;
                    }
                }
            }
            if (rc) break;
            if (dropped) {
                state[j] = 1;
                continue;
            }
            if (open) continue;
            kept++;
            const ivl *re = &bx[2 * j];
            if (!have || dyad_cmp(&re->lo, &top.lo) > 0) rc = dyad_copy(&top.lo, &re->lo);
            if (!rc && (!have || dyad_cmp(&re->hi, &top.hi) > 0)) rc = dyad_copy(&top.hi, &re->hi);
            have = 1;
        }
        if (rc) break;
        m.none = open || !kept;
        if (!m.none) {
            if ((rc = iv_set(&SR, 0, 0)) || (rc = iv_set(&SI, 0, 0)) || (rc = dyad_set_si(&mass[0], 0, 0)) || (rc = dyad_set_si(&mass[1], 0, 0))) break;
            for (size_t j = 0; !rc && j < n && !m.none; j++) {
                if (state[j] == 1) continue;
                const ivl *re = &bx[2 * j], *im = &bx[2 * j + 1];
                if ((rc = sub_dir(&X.lo, &re->lo, &top.hi, w, 0)) || (rc = sub_dir(&X.hi, &re->hi, &top.lo, w, 1))) break;
                if (dyad_sign(&X.hi) > 0 && (rc = dyad_set_si(&X.hi, 0, 0))) break;
                if ((rc = rounded(&m, &X))) break;
                if (dyad_sign(&X.hi) > 0 && (rc = dyad_set_si(&X.hi, 0, 0))) break;
                if ((rc = program(&m, &tr, &ti, FN_EXP, 0, &X, im, state[j] == 2, 0))) break;
                if (m.inf[0] || m.inf[1]) m.none = 1; /* never: x is at most 0 here */
                if ((rc = ivl_add(&SR, &SR, &tr, w)) || (rc = ivl_add(&SI, &SI, &ti, w)) || (rc = ends_magnitude(&t, &tr.lo, &tr.hi)) ||
                    (rc = dyad_add(&mass[0], &mass[0], &t, w, 1)) || (rc = ends_magnitude(&t, &ti.lo, &ti.hi)))
                    break;
                rc = dyad_add(&mass[1], &mass[1], &t, w, 1);
            }
            if (rc) break;
        }
        if (!m.none) {
            /* each part's sum in any order: (Growth(n - 1) - 1) mass, and with flush 2**emin an addition */
            int64_t edges = (int64_t)n - 1;
            if ((rc = growth_up(&G, &r, edges, w))) break;
            for (int s = 0; !rc && s < 2; s++) {
                ivl *S = s ? &SI : &SR;
                dyad one;
                dyad_init(&one);
                if (!(rc = dyad_set_si(&one, -1, 0)) && !(rc = dyad_add(&t, &G, &one, w, 1)) && !(rc = dyad_mul(&err, &t, &mass[s], w, 1))) {
                    if (flush && !(rc = dyad_set_si(&one, 1, compute->emin)) && !(rc = dyad_times(&t, &one, edges, w)) && !(rc = dyad_mul(&t, &t, &G, w, 1)))
                        rc = dyad_add(&err, &err, &t, w, 1);
                    if (!rc && !(rc = dyad_add(&t, &mass[s], &err, w, 1)) && dyad_cmp(&t, &theta) >= 0) m.none = 1;
                    if (!rc && !(rc = sub_dir(&S->lo, &S->lo, &err, w, 0))) rc = dyad_add(&S->hi, &S->hi, &err, w, 1);
                }
                dyad_free(&one);
            }
            if (rc) break;
            if (!m.none && !(rc = program(&m, &lre, &lim, FN_LOG, method, &SR, &SI, zero_im && zeros_neg, 0)) && !m.none && !(rc = ivl_add(&lre, &lre, &top, w)))
                rc = rounded(&m, &lre);
            if (rc) break;
        }
        for (int s = 0; !rc && s < 2; s++)
            rc = part_bounds(tols, lows, highs, flags, at + (size_t)s, m.none ? NULL : s ? &lim : &lre, m.none ? FLAG_ANY : 0, compute, flush, out, f64, size, rnd,
                             ovf, refs + (2 * row + (size_t)s) * size, w);
    }
    for (size_t j = 0; j < 2 * slots; j++) ivl_free(&bx[j]);
    free(bx);
    free(state);
    dyad_free(&v.v);
    dyad_free(&rv.v);
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_free(ivs[i]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    cmodel_free(&m);
    return rc;
}

/* The value c + o, c in [clo, chi] (exact where a point) and o in x, written with its entry; *none while undecided
   (foundations.md, Deciding a rounding by a sign). */
static int store_offset(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                        const dyad *clo, const dyad *chi, const ivl *x, int64_t p, int *none, bigint *bits) {
    entry e;
    int rc = offset_rounding(bits, &e, none, out, rnd, ovf, clo, chi, &x->lo, &x->hi, p, 0);
    if (!rc && !*none) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    return rc;
}

/* The fraction v / k exactly rounded and written with its entry, a zero of the sign zero_neg. */
static int store_fraction(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                          const dyad *v, size_t k, int zero_neg, bigint *num, bigint *den, bigint *bits) {
    if (!v->m.n || !(k & (k - 1))) {
        dyad q;
        dyad_init(&q);
        int shift = 0, rc = dyad_copy(&q, v);
        while ((size_t)1 << shift < k) shift++;
        if (!rc && q.m.n) rc = dyad_shift(&q, -shift);
        if (!rc) rc = store_dyad(enc, flags, mids, at, out, size, rnd, ovf, &q, zero_neg, bits);
        dyad_free(&q);
        return rc;
    }
    entry e;
    int neg = v->m.neg;
    bigint mag = big_magnitude(&v->m);
    int rc = big_shl(num, &mag, v->e > 0 ? v->e : 0);
    if (!rc && !(rc = big_set_si(den, (int64_t)k)) && !(rc = big_shl(den, den, v->e < 0 ? -v->e : 0)) &&
        !(rc = encode_quotient(bits, out, VALUE_FINITE, neg, num, den, rnd, ovf)) && !(rc = entry_ratio(&e, neg, num, den))) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    return rc;
}

/* The reference of logsumexp's gradient for rows r0 .. r1 - 1 of n complex elements each and one complex g per row:
   g conj(exp(z_j) / S), two parts per element (proofs/logsumexp.md, Complex inputs, The backward). An element that is
   not kept gives zeros, and a row whose kept elements are all equal (k of them) gives g / k. Otherwise, with the row's
   sums turned by -theta (row_sums), each kept element gives exp(x_j - m) g exp(-i phi_j) (X + i Y) / N, phi_j =
   y_j - theta; a part that is exactly zero there (a zero part of g on the axis y_j = theta of a row that is its own
   mirror image) is +0, and every other part is rounded from its enclosure, refined until its sign is known and it lies
   in one unit interval, or is below every step with that sign. Where the top group is theta - a and theta + a alone
   (k elements), each of them gives g's part over k plus an offset, exactly that part where the offset has no term, and
   otherwise decided by the offset's sign where it lies closer than any precision resolves. The returns are
   complex_logsumexp_reference's; EXACTREF_DOMAIN also where g is not finite. */
int complex_logsumexp_gradient_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *pg, const unsigned char *g,
                                         int g_big, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n,
                                         const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    size_t slots = n ? n : 1;
    value *a = malloc(slots * sizeof *a), *b = malloc(slots * sizeof *b);
    size_t *idx = malloc(slots * sizeof *idx);
    ivl *cs = malloc(3 * slots * sizeof *cs);
    unsigned char *sym = malloc(4 * slots);
    if (!a || !b || !idx || !cs || !sym) {
        free(a);
        free(b);
        free(idx);
        free(cs);
        free(sym);
        return EXACTREF_NOMEM;
    }
    ivl *c = cs, *s = cs + slots, *f = cs + 2 * slots;
    unsigned char *ff = sym + slots, *pending = sym + 2 * slots;
    for (size_t j = 0; j < slots; j++) {
        dyad_init(&a[j].v);
        dyad_init(&b[j].v);
    }
    for (size_t j = 0; j < 3 * slots; j++) ivl_init(&cs[j]);
    value gv[2];
    dyad_init(&gv[0].v);
    dyad_init(&gv[1].v);
    rsums q;
    rsums_init(&q);
    sval W, Qr, Qi, P, A, Yn;
    sval *svs[] = {&W, &Qr, &Qi, &P, &A, &Yn};
    for (size_t i = 0; i < sizeof svs / sizeof *svs; i++) sv_init(svs[i]);
    ivl G[2], gk[2], ng0, pa, pb, t, den;
    ivl *ivs[] = {&G[0], &G[1], &gk[0], &gk[1], &ng0, &pa, &pb, &t, &den};
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_init(ivs[i]);
    dyad zero, twice, theta, tmp, base, kd, lo, hi;
    dyad *ds[] = {&zero, &twice, &theta, &tmp, &base, &kd, &lo, &hi};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    cpart part;
    cpart_init(&part);
    bigint bits, num, den_b;
    big_init(&bits);
    big_init(&num);
    big_init(&den_b);
    zrow z = {a, b};
    int rc = dyad_set_si(&zero, 0, 0);
    int64_t first = (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32;
    for (size_t r = r0; !rc && r < r1; r++) {
        size_t base_el = 2 * (r - r0) * n, kept = 0, left = 0, h0;
        *at = r * n;
        for (int k = 0; !rc && k < 2; k++) {
            if (!(rc = part_read(&gv[k], pg, g, 2 * r + (size_t)k, g_big)) && gv[k].kind != VALUE_FINITE) rc = EXACTREF_DOMAIN;
            if (!rc) rc = ivl_point(&G[k], &gv[k].v);
        }
        for (size_t j = 0; !rc && j < n; j++) {
            *at = r * n + j;
            if ((rc = part_read(&a[j], px, x, 2 * (r * n + j), x_big)) || (rc = part_read(&b[j], px, x, 2 * (r * n + j) + 1, x_big))) break;
            if (b[j].kind != VALUE_FINITE || a[j].kind == VALUE_NAN || (a[j].kind == VALUE_INFINITE && !a[j].neg)) rc = EXACTREF_DOMAIN;
            else if (a[j].kind == VALUE_FINITE) idx[kept++] = j;
        }
        *at = r * n;
        if (!rc && !kept) rc = EXACTREF_DOMAIN;
        if (rc) break;
        int hmir, hpair, hsame;
        if ((rc = row_shape(&h0, &hmir, &hpair, &hsame, &twice, sym, &z, idx, kept, &tmp)) || (rc = dyad_copy(&theta, &twice)) || (rc = dyad_shift(&theta, -1)) ||
            (rc = iv_neg(&ng0, &G[0])) || (rc = dyad_set_si(&kd, (int64_t)(kept - h0), 0)))
            break;
        int near = hpair; /* the top group's imaginary parts theta -+ a alone */
        for (size_t j = 0; !rc && j < n; j++) {
            for (int k = 0; !rc && k < 2; k++) {
                size_t el = base_el + 2 * j + (size_t)k;
                pending[2 * j + (size_t)k] = 0;
                if (a[j].kind != VALUE_FINITE) rc = store_dyad(enc, flags, mids, el, out, size, rnd, ovf, &zero, 0, &bits);
                else if (hsame && !h0) rc = store_fraction(enc, flags, mids, el, out, size, rnd, ovf, &gv[k].v, kept, gv[k].neg, &num, &den_b, &bits);
                else pending[2 * j + (size_t)k] = 1, left++;
            }
        }
        if (rc || !left) continue;
        for (int64_t p = first; !rc && left; p *= 2) {
            if (p > cap) {
                rc = EXACTREF_UNDECIDED;
                break;
            }
            int64_t wp = p + 64;
            int yfar;
            if ((rc = row_sums(&q, c, s, f, ff, &z, idx, kept, h0, hmir, &theta, sym, p, wp))) break;
            if (iv_sign(&q.N.v) <= 0) continue;
            /* Y as an interval where its scale is not far */
            if ((rc = sv_enclose(&t, &yfar, &q.Y, p, wp)) || (!yfar && (rc = sv_set(&Yn, NULL, &t))) || (yfar && (rc = sv_copy(&Yn, &q.Y)))) break;
            if (near) {
                /* -W = -(T D_r + D_r**2 + Y**2), and the divisor N k */
                if ((rc = sv_scale(&W, &q.Dr, &q.Tr, wp)) || (rc = sv_mul(&A, &q.Dr, &q.Dr, wp)) || (rc = sv_add(&W, &W, &A, p, wp)) ||
                    (rc = sv_mul(&A, &q.Y, &q.Y, wp)) || (rc = sv_add(&W, &W, &A, p, wp)) || (!W.zero && (rc = iv_neg(&W.v, &W.v))) ||
                    (rc = ivl_point(&t, &kd)) || (rc = ivl_mul(&den, &q.N.v, &t, wp)) || (rc = ivl_mul(&gk[0], &G[1], &t, wp)) || (rc = ivl_mul(&gk[1], &ng0, &t, wp)))
                    break;
            }
            for (size_t i = 0; !rc && i < kept; i++) {
                size_t j = idx[i];
                if (!pending[2 * j] && !pending[2 * j + 1]) continue;
                /* in H with theta -+ a alone, Q_r = -W + k sin(phi) Y and Q_i = sin(phi) X - cos(phi) Y, phi = y_j - theta; else
                   g exp(-i phi) = pa + i pb, which is g itself, exactly, on the axis y_j = theta */
                int top = near && i >= h0;
                if (top) {
                    if ((rc = ivl_point(&t, &kd)) || (rc = ivl_mul(&pa, &t, &s[j], wp)) || (rc = sv_scale(&A, &q.Y, &pa, wp)) || (rc = sv_add(&Qr, &W, &A, p, wp)) ||
                        (rc = iv_neg(&pb, &c[j])) || (rc = sv_scale(&A, &q.Y, &pb, wp)) || (rc = sv_scale(&Qi, &q.X, &s[j], wp)) || (rc = sv_add(&Qi, &Qi, &A, p, wp)))
                        break;
                } else if ((rc = ivl_mul(&pa, &G[0], &c[j], wp)) || (rc = ivl_mul(&t, &G[1], &s[j], wp)) || (rc = ivl_add(&pa, &pa, &t, wp)) ||
                           (rc = ivl_mul(&pb, &G[1], &c[j], wp)) || (rc = ivl_mul(&t, &G[0], &s[j], wp)) || (rc = ivl_sub(&pb, &pb, &t, wp))) {
                    break;
                }
                for (int k = 0; !rc && k < 2; k++) {
                    if (!pending[2 * j + (size_t)k]) continue;
                    size_t el = base_el + 2 * j + (size_t)k;
                    int none = 1, far, sign;
                    if (top) {
                        /* the offset (g_r Q_r + g_i k Q_i) / (N k), or (g_i Q_r - g_r k Q_i) / (N k) */
                        if ((rc = sv_scale(&P, &Qr, &G[k], wp)) || (rc = sv_scale(&A, &Qi, &gk[k], wp)) || (rc = sv_add(&P, &P, &A, p, wp))) break;
                        if (P.zero) {
                            rc = store_fraction(enc, flags, mids, el, out, size, rnd, ovf, &gv[k].v, kept - h0, gv[k].neg, &num, &den_b, &bits);
                            none = 0;
                        } else if ((sign = iv_sign(&P.v))) {
                            if ((rc = iv_div(&P.v, &P.v, &den, wp)) || (rc = sv_enclose(&part.x, &far, &P, p, wp)) ||
                                (far && (rc = iv_set(&part.x, sign, -4 * EXACT_LIMIT))))
                                break;
                            size_t kk = kept - h0;
                            if (!gv[k].v.m.n || !(kk & (kk - 1))) {
                                /* g's part over k is dyadic */
                                int shift = 0;
                                while ((size_t)1 << shift < kk) shift++;
                                if (!(rc = dyad_copy(&base, &gv[k].v)) && base.m.n) rc = dyad_shift(&base, -shift);
                                if (!rc) rc = store_offset(enc, flags, mids, el, out, size, rnd, ovf, &base, &base, &part.x, p, &none, &bits);
                            } else if (!(rc = dyad_div(&lo, &gv[k].v, &kd, wp, 0)) && !(rc = dyad_div(&hi, &gv[k].v, &kd, wp, 1))) {
                                rc = store_offset(enc, flags, mids, el, out, size, rnd, ovf, &lo, &hi, &part.x, p, &none, &bits);
                            }
                        }
                    } else {
                        /* exp(x_j - m) times (pa X - pb Y, or pb X + pa Y) / N */
                        if ((rc = sv_scale(&P, &q.X, k ? &pb : &pa, wp)) || (rc = sv_scale(&A, &Yn, k ? &pa : &pb, wp)) || (!k && !A.zero && (rc = iv_neg(&A.v, &A.v))) ||
                            (rc = sv_add(&P, &P, &A, p, wp)))
                            break;
                        if (!P.zero && i < h0) {
                            /* the weight exp(x_j - m): E2 f[j], or exp(m2 - m) f[j], or itself where f[j] is far */
                            if (!ff[j] && !q.e2far) {
                                if ((rc = ivl_mul(&P.v, &P.v, &f[j], wp)) || (rc = ivl_mul(&P.v, &P.v, &q.E2, wp))) break;
                            } else if (!ff[j]) {
                                if ((rc = ivl_mul(&P.v, &P.v, &f[j], wp)) || (rc = dyad_add_exact(&P.s, &P.s, &q.Dr.s))) break;
                            } else if ((rc = dyad_neg(&tmp, &a[idx[kept - 1]].v)) || (rc = dyad_add_exact(&tmp, &a[j].v, &tmp)) || (rc = dyad_add_exact(&P.s, &P.s, &tmp))) {
                                break;
                            }
                        }
                        if (P.zero) {
                            rc = store_dyad(enc, flags, mids, el, out, size, rnd, ovf, &zero, 0, &bits);
                            none = 0;
                        } else if ((sign = iv_sign(&P.v)) && !(rc = iv_div(&P.v, &P.v, &q.N.v, wp)) && !(rc = sv_enclose(&t, &far, &P, p, wp))) {
                            if (far) {
                                part.form = P_INTERVAL;
                                if (!(rc = iv_set(&part.x, sign, -4 * EXACT_LIMIT))) rc = store_part(enc, flags, mids, el, out, size, rnd, ovf, &part, p, &none, &bits);
                            } else {
                                rc = store_signed(enc, flags, mids, el, out, size, rnd, ovf, &t, &none, &bits);
                            }
                        }
                    }
                    if (rc) break;
                    if (!none) {
                        pending[2 * j + (size_t)k] = 0;
                        left--;
                    } else {
                        *at = r * n + j;
                    }
                }
            }
        }
    }
    for (size_t j = 0; j < slots; j++) {
        dyad_free(&a[j].v);
        dyad_free(&b[j].v);
    }
    for (size_t j = 0; j < 3 * slots; j++) ivl_free(&cs[j]);
    free(a);
    free(b);
    free(idx);
    free(cs);
    free(sym);
    dyad_free(&gv[0].v);
    dyad_free(&gv[1].v);
    rsums_free(&q);
    for (size_t i = 0; i < sizeof svs / sizeof *svs; i++) sv_free(svs[i]);
    for (size_t i = 0; i < sizeof ivs / sizeof *ivs; i++) ivl_free(ivs[i]);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    cpart_free(&part);
    big_free(&bits);
    big_free(&num);
    big_free(&den_b);
    return rc;
}

/* ---- The normal answers (the Complex inputs sections' The normal answer): the standard sequence as the Linux CPU
   kernel runs it (glibc's cexp, clog and ctanh; c10's expm1, log1p, complex product and quotient; PyTorch's
   sigmoid), every real library function correctly rounded to the compute format and every operation rounded to
   nearest even there by IEEE 754's rules, on values that may be infinite or NaN. A product inside a sum is rounded,
   and glibc's x2y2m1 is the exact x**2 + y**2 - 1 rounded once. ---- */

typedef struct {
    const floatfmt *c; /* the compute format */
    int flush;
    int64_t cap;
    bigint bits, num, den;
    dyad lo, hi, t;
    value r0, r1;
} nctx;

static void nv_init(value *v) {
    dyad_init(&v->v);
    v->kind = VALUE_FINITE;
    v->neg = 0;
}

static int nv_zero(const value *x) { return x->kind == VALUE_FINITE && !x->v.m.n; }

/* r = m 2**e, finite */
static int nv_set(value *r, int64_t m, int64_t e) {
    r->kind = VALUE_FINITE;
    r->neg = m < 0;
    return dyad_set_si(&r->v, m, e);
}

static int nv_copy(value *r, const value *x) {
    r->kind = x->kind;
    r->neg = x->neg;
    return dyad_copy(&r->v, &x->v);
}

/* r = -x, exactly */
static int nv_neg(value *r, const value *x) {
    int rc = nv_copy(r, x);
    if (!rc && r->kind != VALUE_NAN) {
        r->neg = !r->neg;
        if (r->v.m.n) r->v.m.neg = !r->v.m.neg;
    }
    return rc;
}

/* r = |x|, exactly */
static int nv_abs(value *r, const value *x) {
    int rc = nv_copy(r, x);
    if (!rc && r->kind != VALUE_NAN) {
        r->neg = 0;
        r->v.m.neg = 0;
    }
    return rc;
}

/* the same value: equal kinds, signs (but for NaN) and magnitudes */
static int nv_same(const value *a, const value *b) {
    if (a->kind != b->kind) return 0;
    if (a->kind == VALUE_NAN) return 1;
    if (a->neg != b->neg) return 0;
    return a->kind == VALUE_INFINITE || !dyad_cmp(&a->v, &b->v);
}

/* IEEE 754's comparisons: a >= b and a == b, false where either is NaN (a zero equals a zero of either sign) */
static int nv_ge(const value *a, const value *b) {
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN) return 0;
    if (a->kind == VALUE_INFINITE) return !a->neg || (b->kind == VALUE_INFINITE && b->neg);
    if (b->kind == VALUE_INFINITE) return b->neg;
    return dyad_cmp(&a->v, &b->v) >= 0;
}

static int nv_eq(const value *a, const value *b) { return nv_ge(a, b) && nv_ge(b, a); }

static int nv_gt(const value *a, const value *b) { return nv_ge(a, b) && !nv_ge(b, a); }

static int nctx_init(nctx *k, const floatfmt *c, int flush, int64_t cap) {
    k->c = c;
    k->flush = flush;
    k->cap = cap;
    big_init(&k->bits);
    big_init(&k->num);
    big_init(&k->den);
    dyad_init(&k->lo);
    dyad_init(&k->hi);
    dyad_init(&k->t);
    nv_init(&k->r0);
    nv_init(&k->r1);
    return 0;
}

static void nctx_free(nctx *k) {
    big_free(&k->bits);
    big_free(&k->num);
    big_free(&k->den);
    dyad_free(&k->lo);
    dyad_free(&k->hi);
    dyad_free(&k->t);
    dyad_free(&k->r0.v);
    dyad_free(&k->r1.v);
}

static int n_special(nctx *k, value *r, int kind, int neg) { return normal_special(r, kind, neg, k->c, &k->bits); }

/* r = x rounded to the compute format to nearest even, a zero result keeping x's sign */
static int n_round(nctx *k, value *r, const dyad *x) {
    if (!x->m.n) return n_special(k, r, VALUE_FINITE, 0);
    int neg = x->m.neg, rc = normal_round(r, x, k->c, k->flush, &k->bits);
    if (!rc && r->kind == VALUE_FINITE && !r->v.m.n) r->neg = neg;
    return rc;
}

/* r = fl(a + b) */
static int n_add(nctx *k, value *r, const value *a, const value *b) {
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN || (a->kind == VALUE_INFINITE && b->kind == VALUE_INFINITE && a->neg != b->neg))
        return n_special(k, r, VALUE_NAN, 0);
    if (a->kind == VALUE_INFINITE) return n_special(k, r, VALUE_INFINITE, a->neg);
    if (b->kind == VALUE_INFINITE) return n_special(k, r, VALUE_INFINITE, b->neg);
    int rc = dyad_add_exact(&k->t, &a->v, &b->v);
    if (rc) return rc;
    if (!k->t.m.n) return n_special(k, r, VALUE_FINITE, nv_zero(a) && nv_zero(b) && a->neg && b->neg); /* an exact zero: +0 but for -0 + -0 */
    return n_round(k, r, &k->t);
}

/* r = fl(a - b) */
static int n_sub(nctx *k, value *r, const value *a, const value *b) {
    value nb;
    nv_init(&nb);
    int rc = nv_neg(&nb, b);
    if (!rc) rc = n_add(k, r, a, &nb);
    dyad_free(&nb.v);
    return rc;
}

/* r = fl(a b) */
static int n_mul(nctx *k, value *r, const value *a, const value *b) {
    value t;
    nv_init(&t);
    int rc = normal_product(&t, a, b, k->c, k->flush, &k->bits);
    if (!rc) rc = nv_copy(r, &t);
    dyad_free(&t.v);
    return rc;
}

/* r = fl(a / b) */
static int n_div(nctx *k, value *r, const value *a, const value *b) {
    value t;
    nv_init(&t);
    int rc = normal_quotient(&t, a, b, k->c, k->flush, &k->num, &k->den, &k->bits);
    if (!rc) rc = nv_copy(r, &t);
    dyad_free(&t.v);
    return rc;
}

/* r = fl(a b) for a small integer a (a 2, 4 or a scale), exact or rounded */
static int n_times(nctx *k, value *r, int64_t a, const value *b) {
    value t;
    nv_init(&t);
    int rc = nv_set(&t, a, 0);
    if (!rc) rc = n_mul(k, r, &t, b);
    dyad_free(&t.v);
    return rc;
}

#define NL_COS 0
#define NL_SIN 1
#define NL_SINH 2
#define NL_COSH 3
#define NL_ATAN2 4
#define NL_HYPOT 5
#define NL_PI 6

/* r = f(x) (or f(x, y)) correctly rounded to the compute format, for finite arguments: the enclosure at p bits,
   doubling p until both ends round alike, past the cap EXACTREF_UNDECIDED. x and y as each function takes them. */
static int n_enclosed(nctx *k, value *r, int which, const value *x, const value *y) {
    dyad cd[2], sd[2], a;
    for (int i = 0; i < 2; i++) {
        dyad_init(&cd[i]);
        dyad_init(&sd[i]);
    }
    dyad_init(&a);
    int rc = 0, done = 0;
    for (int64_t p = k->c->man_bits + 33; !rc && !done; p *= 2) {
        if (p > k->cap) {
            rc = EXACTREF_UNDECIDED;
            break;
        }
        if (which == NL_COS || which == NL_SIN) {
            if ((rc = cos_sin_bounds(cd, sd, &x->v, p))) break;
            dyad *e = which == NL_COS ? cd : sd;
            if ((rc = dyad_copy(&k->lo, &e[0])) || (rc = dyad_copy(&k->hi, &e[1]))) break;
        } else if (which == NL_SINH || which == NL_COSH) {
            int neg = which == NL_SINH && x->v.m.neg;
            if ((rc = dyad_abs(&a, &x->v))) break;
            int (*at)(dyad *, const dyad *, int64_t, int) = which == NL_SINH ? p_sinh : p_cosh;
            if ((rc = at(&k->lo, &a, p, 0)) || (rc = at(&k->hi, &a, p, 1))) break;
            if (neg && (!(rc = dyad_neg(&a, &k->lo)) && !(rc = dyad_neg(&k->lo, &k->hi)))) rc = dyad_copy(&k->hi, &a);
            if (rc) break;
        } else if (which == NL_ATAN2) {
            /* atan2(x, y) with x the imaginary part, not zero */
            if ((rc = dyad_abs(&a, &x->v)) || (rc = atan2_bounds(&k->lo, &k->hi, &a, &y->v, p))) break;
            if (x->v.m.neg && (!(rc = dyad_neg(&a, &k->lo)) && !(rc = dyad_neg(&k->lo, &k->hi)))) rc = dyad_copy(&k->hi, &a);
            if (rc) break;
        } else if (which == NL_HYPOT) {
            if ((rc = dyad_mul_exact(&a, &x->v, &x->v)) || (rc = dyad_mul_exact(&k->t, &y->v, &y->v)) || (rc = dyad_add_exact(&a, &a, &k->t))) break;
            if (!a.m.n) {
                rc = n_special(k, r, VALUE_FINITE, 0);
                done = 1;
                break;
            }
            if ((rc = dyad_sqrt(&k->lo, &a, p, 0)) || (rc = dyad_sqrt(&k->hi, &a, p, 1))) break;
        } else {
            if ((rc = pi_bounds(&k->lo, &k->hi, p))) break;
        }
        if ((rc = n_round(k, &k->r0, &k->lo)) || (rc = n_round(k, &k->r1, &k->hi))) break;
        if (nv_same(&k->r0, &k->r1)) {
            rc = nv_copy(r, &k->r0);
            done = 1;
        }
    }
    for (int i = 0; i < 2; i++) {
        dyad_free(&cd[i]);
        dyad_free(&sd[i]);
    }
    dyad_free(&a);
    return rc;
}

/* r = f(x) for f one of exp, expm1, log, log1p (FN_ codes), correctly rounded by elementary.c */
static int n_fn(nctx *k, value *r, int fn, const value *x) {
    value t;
    nv_init(&t);
    int rc = function_correct(&t, fn, x, k->c, k->c, k->flush, k->cap);
    if (!rc) rc = nv_copy(r, &t);
    dyad_free(&t.v);
    return rc;
}

/* cos and sin of a finite y; IEEE's values at a zero */
static int n_cos_sin(nctx *k, value *c, value *s, const value *y) {
    if (nv_zero(y)) {
        int rc = nv_set(c, 1, 0);
        return rc ? rc : nv_copy(s, y);
    }
    int rc = n_enclosed(k, c, NL_COS, y, NULL);
    return rc ? rc : n_enclosed(k, s, NL_SIN, y, NULL);
}

/* sin of a finite y; IEEE's value at a zero */
static int n_sin(nctx *k, value *s, const value *y) { return nv_zero(y) ? nv_copy(s, y) : n_enclosed(k, s, NL_SIN, y, NULL); }

/* sinh (cosh 0) of a finite x; IEEE's values at a zero */
static int n_hyperbolic(nctx *k, value *r, int which, const value *x) {
    if (nv_zero(x)) return which == NL_SINH ? nv_copy(r, x) : nv_set(r, 1, 0);
    return n_enclosed(k, r, which, x, NULL);
}

/* atan2(y, x) for finite parts that are not both zero */
static int n_atan2(nctx *k, value *r, const value *y, const value *x) {
    if (!nv_zero(y)) return n_enclosed(k, r, NL_ATAN2, y, x);
    if (x->v.m.n ? !x->v.m.neg : !x->neg) return n_special(k, r, VALUE_FINITE, y->neg); /* +-0 */
    int rc = n_enclosed(k, r, NL_PI, NULL, NULL);
    if (!rc && y->neg) rc = nv_neg(r, r);
    return rc;
}

/* the largest finite value and the smallest normal one of the compute format */
static int n_max(nctx *k, value *r) { return nv_set(r, ((int64_t)1 << (k->c->man_bits + 1)) - 1, k->c->emax - k->c->man_bits); }

static int n_min(nctx *k, value *r) { return nv_set(r, 1, k->c->emin); }

/* glibc's sincos of the imaginary part: (y, 1) where |y| is not above the smallest normal value */
static int n_glibc_sincos(nctx *k, value *s, value *c, const value *y) {
    value ay, mn;
    nv_init(&ay);
    nv_init(&mn);
    int rc = nv_abs(&ay, y);
    if (!rc) rc = n_min(k, &mn);
    if (!rc) rc = nv_gt(&ay, &mn) ? n_cos_sin(k, c, s, y) : (nv_copy(s, y) || nv_set(c, 1, 0));
    dyad_free(&ay.v);
    dyad_free(&mn.v);
    return rc;
}

/* glibc's cexp of finite parts (s_cexp_template.c) */
static int n_cexp(nctx *k, value *w, const value *x, const value *y) {
    value s, c, xr, e, tv, mx;
    value *vs[] = {&s, &c, &xr, &e, &tv, &mx};
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) nv_init(vs[i]);
    int64_t t = 0;
    int rc = glibc_t(k->c, 0, &t);
    if (!rc) rc = n_glibc_sincos(k, &s, &c, y);
    if (!rc) rc = nv_copy(&xr, x);
    if (!rc) rc = nv_set(&tv, t, 0);
    if (!rc && nv_gt(&xr, &tv)) {
        /* scaled by exp(t), at most twice */
        if (!(rc = n_fn(k, &e, FN_EXP, &tv)) && !(rc = n_sub(k, &xr, &xr, &tv)) && !(rc = n_mul(k, &s, &s, &e))) rc = n_mul(k, &c, &c, &e);
        if (!rc && nv_gt(&xr, &tv) && !(rc = n_sub(k, &xr, &xr, &tv)) && !(rc = n_mul(k, &s, &s, &e))) rc = n_mul(k, &c, &c, &e);
    }
    if (!rc && nv_gt(&xr, &tv)) {
        /* overflow: the largest value times the scaled cos and sin */
        if (!(rc = n_max(k, &mx)) && !(rc = n_mul(k, &w[0], &mx, &c))) rc = n_mul(k, &w[1], &mx, &s);
    } else if (!rc && !(rc = n_fn(k, &e, FN_EXP, &xr)) && !(rc = n_mul(k, &w[0], &e, &c))) {
        rc = n_mul(k, &w[1], &e, &s);
    }
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) dyad_free(&vs[i]->v);
    return rc;
}

/* log1p(d) / 2 */
static int n_half_log1p(nctx *k, value *r, const value *d) {
    value two;
    nv_init(&two);
    int rc = nv_set(&two, 2, 0);
    if (!rc) rc = n_fn(k, r, FN_LOG1P, d);
    if (!rc) rc = n_div(k, r, r, &two);
    dyad_free(&two.v);
    return rc;
}

/* glibc's clog of finite parts (s_clog_template.c) */
static int n_clog(nctx *k, value *w, const value *x, const value *y) {
    if (nv_zero(x) && nv_zero(y)) {
        int rc = x->neg ? n_enclosed(k, &w[1], NL_PI, NULL, NULL) : n_special(k, &w[1], VALUE_FINITE, 0);
        if (!rc && y->neg) rc = nv_neg(&w[1], &w[1]);
        return rc ? rc : n_special(k, &w[0], VALUE_INFINITE, 1); /* -1 / |x| */
    }
    value ax, ay, one, two, half, eps, mn, mx, t, u, d;
    value *vs[] = {&ax, &ay, &one, &two, &half, &eps, &mn, &mx, &t, &u, &d};
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) nv_init(vs[i]);
    int rc = 0, scale = 0;
    if ((rc = nv_abs(&ax, x)) || (rc = nv_abs(&ay, y))) goto done;
    if (!nv_ge(&ax, &ay)) {
        if ((rc = nv_copy(&t, &ax)) || (rc = nv_copy(&ax, &ay)) || (rc = nv_copy(&ay, &t))) goto done;
    }
    if ((rc = nv_set(&one, 1, 0)) || (rc = nv_set(&two, 2, 0)) || (rc = nv_set(&half, 1, -1)) || (rc = nv_set(&eps, 1, -k->c->man_bits)) ||
        (rc = n_min(k, &mn)) || (rc = n_max(k, &mx)))
        goto done;
    if ((rc = dyad_shift(&mx.v, -1))) goto done; /* M_MAX / 2 */
    if (nv_gt(&ax, &mx)) {
        scale = -1;
        if ((rc = dyad_shift(&ax.v, -1))) goto done;
        if ((rc = dyad_shift(&mn.v, 1))) goto done; /* M_MIN * 2 */
        if (nv_ge(&ay, &mn)) {
            if ((rc = dyad_shift(&ay.v, -1))) goto done;
        } else if ((rc = n_special(k, &ay, VALUE_FINITE, 0))) {
            goto done;
        }
    } else if (!nv_ge(&ax, &mn) && !nv_ge(&ay, &mn)) {
        scale = (int)k->c->man_bits + 1;
        if ((ax.v.m.n && (rc = dyad_shift(&ax.v, scale))) || (ay.v.m.n && (rc = dyad_shift(&ay.v, scale)))) goto done;
    }
    if (nv_eq(&ax, &one) && !scale) {
        if (!(rc = n_mul(k, &t, &ay, &ay))) rc = n_half_log1p(k, &w[0], &t);
    } else if (nv_gt(&ax, &one) && nv_gt(&two, &ax) && nv_gt(&one, &ay) && !scale) {
        if ((rc = n_sub(k, &t, &ax, &one)) || (rc = n_add(k, &u, &ax, &one)) || (rc = n_mul(k, &d, &t, &u))) goto done;
        if (nv_ge(&ay, &eps) && (!(rc = n_mul(k, &t, &ay, &ay)))) rc = n_add(k, &d, &d, &t);
        if (!rc) rc = n_half_log1p(k, &w[0], &d);
    } else if (nv_gt(&one, &ax) && nv_ge(&ax, &half) && !scale && !(rc = dyad_shift(&eps.v, -1)) && nv_gt(&eps, &ay)) {
        if ((rc = n_sub(k, &t, &ax, &one)) || (rc = n_add(k, &u, &ax, &one)) || (rc = n_mul(k, &d, &t, &u))) goto done;
        rc = n_half_log1p(k, &w[0], &d);
    } else if (!rc && nv_gt(&one, &ax) && nv_ge(&ax, &half) && !scale && !(rc = n_mul(k, &t, &ax, &ax)) && !(rc = n_mul(k, &u, &ay, &ay)) &&
               !(rc = n_add(k, &d, &t, &u)) && nv_ge(&d, &half)) {
        /* x2y2m1: the exact x**2 + y**2 - 1, rounded once */
        if ((rc = dyad_mul_exact(&k->lo, &ax.v, &ax.v)) || (rc = dyad_mul_exact(&k->hi, &ay.v, &ay.v)) || (rc = dyad_add_exact(&k->lo, &k->lo, &k->hi)) ||
            (rc = dyad_set_si(&k->hi, -1, 0)) || (rc = dyad_add_exact(&k->lo, &k->lo, &k->hi)) || (rc = n_round(k, &d, &k->lo)))
            goto done;
        rc = n_half_log1p(k, &w[0], &d);
    } else if (!rc) {
        /* log(hypot(|x|, |y|)) - scale ln 2 */
        if ((rc = n_enclosed(k, &d, NL_HYPOT, &ax, &ay)) || (rc = n_fn(k, &t, FN_LOG, &d)) || (rc = n_fn(k, &u, FN_LOG, &two)) ||
            (rc = n_times(k, &u, scale, &u)))
            goto done;
        rc = n_sub(k, &w[0], &t, &u);
    }
    if (!rc) rc = n_atan2(k, &w[1], y, x);
done:
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) dyad_free(&vs[i]->v);
    return rc;
}

/* glibc's ctanh of finite parts (s_ctanh_template.c) */
static int n_ctanh(nctx *k, value *w, const value *x, const value *y) {
    value s, c, ax, tv, e, sh, ch, den, t, u, mn, eps;
    value *vs[] = {&s, &c, &ax, &tv, &e, &sh, &ch, &den, &t, &u, &mn, &eps};
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) nv_init(vs[i]);
    int64_t t_half = 0;
    int rc = glibc_t(k->c, 1, &t_half);
    if (!rc) rc = n_glibc_sincos(k, &s, &c, y);
    if (!rc) rc = nv_abs(&ax, x);
    if (!rc) rc = nv_set(&tv, t_half, 0);
    if (rc) goto done;
    if (nv_gt(&ax, &tv)) {
        /* the real part is +-1; the imaginary part 4 sin y cos y / exp(2 |x|), in two divisions */
        if ((rc = nv_set(&w[0], x->neg ? -1 : 1, 0)) || (rc = n_times(k, &t, 4, &s)) || (rc = n_mul(k, &t, &t, &c)) ||
            (rc = n_sub(k, &ax, &ax, &tv)) || (rc = nv_set(&u, 2 * t_half, 0)) || (rc = n_fn(k, &e, FN_EXP, &u)) || (rc = n_div(k, &t, &t, &e)))
            goto done;
        if (nv_gt(&ax, &tv)) {
            rc = n_div(k, &w[1], &t, &e);
        } else if (!(rc = n_times(k, &u, 2, &ax)) && !(rc = n_fn(k, &e, FN_EXP, &u))) {
            rc = n_div(k, &w[1], &t, &e);
        }
        goto done;
    }
    if ((rc = n_min(k, &mn))) goto done;
    if (nv_gt(&ax, &mn)) {
        if ((rc = n_hyperbolic(k, &sh, NL_SINH, x)) || (rc = n_hyperbolic(k, &ch, NL_COSH, x))) goto done;
    } else if ((rc = nv_copy(&sh, x)) || (rc = nv_set(&ch, 1, 0))) {
        goto done;
    }
    /* den = sinh**2 + cos**2, or cos**2 alone where |sinh| is not above |cos| eps */
    if ((rc = nv_set(&eps, 1, -k->c->man_bits)) || (rc = nv_abs(&t, &c)) || (rc = n_mul(k, &t, &t, &eps)) || (rc = nv_abs(&u, &sh))) goto done;
    if (nv_gt(&u, &t)) {
        if ((rc = n_mul(k, &t, &sh, &sh)) || (rc = n_mul(k, &u, &c, &c)) || (rc = n_add(k, &den, &t, &u))) goto done;
    } else if ((rc = n_mul(k, &den, &c, &c))) {
        goto done;
    }
    if ((rc = n_mul(k, &t, &sh, &ch)) || (rc = n_div(k, &w[0], &t, &den)) || (rc = n_mul(k, &t, &s, &c))) goto done;
    rc = n_div(k, &w[1], &t, &den);
done:
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) dyad_free(&vs[i]->v);
    return rc;
}

/* c10's complex product (a + b i)(c + d i): (fl(fl(a c) - fl(b d)), fl(fl(a d) + fl(b c))) */
static int n_cmul(nctx *k, value *w, const value *a, const value *b, const value *c, const value *d) {
    value p, q, re;
    nv_init(&p);
    nv_init(&q);
    nv_init(&re);
    int rc = n_mul(k, &p, a, c);
    if (!rc && !(rc = n_mul(k, &q, b, d)) && !(rc = n_sub(k, &re, &p, &q)) && !(rc = n_mul(k, &p, a, d)) && !(rc = n_mul(k, &q, b, c)) &&
        !(rc = n_add(k, &w[1], &p, &q)))
        rc = nv_copy(&w[0], &re);
    dyad_free(&p.v);
    dyad_free(&q.v);
    dyad_free(&re.v);
    return rc;
}

/* c10's complex quotient (a + b i) / (c + d i) (complex.h, operator/=) */
static int n_cdiv(nctx *k, value *w, const value *a, const value *b, const value *c, const value *d) {
    value ac, ad, rat, scl, t, u, one, re;
    value *vs[] = {&ac, &ad, &rat, &scl, &t, &u, &one, &re};
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) nv_init(vs[i]);
    int rc = nv_abs(&ac, c);
    if (!rc) rc = nv_abs(&ad, d);
    if (!rc) rc = nv_set(&one, 1, 0);
    if (rc) goto done;
    if (nv_ge(&ac, &ad)) {
        if (nv_zero(&ac) && nv_zero(&ad)) {
            /* a division by zeros: a / |c| and b / |d| */
            if (!(rc = n_div(k, &re, a, &ac)) && !(rc = n_div(k, &w[1], b, &ad))) rc = nv_copy(&w[0], &re);
            goto done;
        }
        /* rat = d / c; scl = 1 / (c + d rat); ((a + b rat) scl, (b - a rat) scl) */
        if ((rc = n_div(k, &rat, d, c)) || (rc = n_mul(k, &t, d, &rat)) || (rc = n_add(k, &t, c, &t)) || (rc = n_div(k, &scl, &one, &t)) ||
            (rc = n_mul(k, &t, b, &rat)) || (rc = n_add(k, &t, a, &t)) || (rc = n_mul(k, &re, &t, &scl)) || (rc = n_mul(k, &t, a, &rat)) ||
            (rc = n_sub(k, &t, b, &t)) || (rc = n_mul(k, &w[1], &t, &scl)))
            goto done;
    } else {
        /* rat = c / d; scl = 1 / (d + c rat); ((a rat + b) scl, (b rat - a) scl) */
        if ((rc = n_div(k, &rat, c, d)) || (rc = n_mul(k, &t, c, &rat)) || (rc = n_add(k, &t, d, &t)) || (rc = n_div(k, &scl, &one, &t)) ||
            (rc = n_mul(k, &t, a, &rat)) || (rc = n_add(k, &t, &t, b)) || (rc = n_mul(k, &re, &t, &scl)) || (rc = n_mul(k, &t, b, &rat)) ||
            (rc = n_sub(k, &t, &t, a)) || (rc = n_mul(k, &w[1], &t, &scl)))
            goto done;
    }
    rc = nv_copy(&w[0], &re);
done:
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) dyad_free(&vs[i]->v);
    return rc;
}

/* c10's complex expm1: (fl(fl(expm1(x) cos y) - fl(fl(2 a) a)), fl(exp(x) sin y)) with a = sin(fl(y / 2)) */
static int n_cexpm1(nctx *k, value *w, const value *x, const value *y) {
    value h, a, c, s, t, u, re;
    value *vs[] = {&h, &a, &c, &s, &t, &u, &re};
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) nv_init(vs[i]);
    int rc = nv_copy(&h, y);
    if (!rc && h.v.m.n) rc = dyad_shift(&h.v, -1);
    if (!rc && h.v.m.n && !(rc = dyad_copy(&k->lo, &h.v))) rc = n_round(k, &h, &k->lo); /* y / 2: rounded where it is subnormal */
    if (!rc && !(rc = n_sin(k, &a, &h)) && !(rc = n_cos_sin(k, &c, &s, y)) && !(rc = n_fn(k, &t, FN_EXPM1, x)) && !(rc = n_mul(k, &t, &t, &c)) &&
        !(rc = n_times(k, &u, 2, &a)) && !(rc = n_mul(k, &u, &u, &a)) && !(rc = n_sub(k, &re, &t, &u)) && !(rc = n_fn(k, &t, FN_EXP, x)) &&
        !(rc = n_mul(k, &w[1], &t, &s)))
        rc = nv_copy(&w[0], &re);
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) dyad_free(&vs[i]->v);
    return rc;
}

/* c10's complex log1p, the CPU path: u = z + 1; z where u is 1; log(u) where u - 1 is z; else log(u) (z / (u - 1)) */
static int n_clog1p(nctx *k, value *w, const value *x, const value *y) {
    value one, zero, ur, um, lw[2], q[2];
    value *vs[] = {&one, &zero, &ur, &um, &lw[0], &lw[1], &q[0], &q[1]};
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) nv_init(vs[i]);
    int rc = nv_set(&one, 1, 0);
    if (!rc) rc = n_special(k, &zero, VALUE_FINITE, 0);
    if (!rc) rc = n_add(k, &ur, x, &one);
    if (rc) goto done;
    if (nv_eq(&ur, &one) && nv_eq(y, &zero)) {
        if (!(rc = nv_copy(&w[0], x))) rc = nv_copy(&w[1], y);
        goto done;
    }
    if ((rc = n_clog(k, lw, &ur, y)) || (rc = n_sub(k, &um, &ur, &one))) goto done;
    if (nv_eq(&um, x) && nv_eq(y, y)) {
        if (!(rc = nv_copy(&w[0], &lw[0]))) rc = nv_copy(&w[1], &lw[1]);
        goto done;
    }
    if (!(rc = n_cdiv(k, q, x, y, &um, y))) rc = n_cmul(k, w, &lw[0], &lw[1], &q[0], &q[1]);
done:
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) dyad_free(&vs[i]->v);
    return rc;
}

/* PyTorch's sigmoid: 1 / (1 + exp(-z)), glibc's cexp and c10's quotient */
static int n_csigmoid(nctx *k, value *w, const value *x, const value *y) {
    value nx, ny, e[2], one, zero, d[2];
    value *vs[] = {&nx, &ny, &e[0], &e[1], &one, &zero, &d[0], &d[1]};
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) nv_init(vs[i]);
    int rc = nv_neg(&nx, x);
    if (!rc && !(rc = nv_neg(&ny, y)) && !(rc = n_cexp(k, e, &nx, &ny)) && !(rc = nv_set(&one, 1, 0)) && !(rc = n_special(k, &zero, VALUE_FINITE, 0)) &&
        !(rc = n_add(k, &d[0], &one, &e[0])) && !(rc = n_add(k, &d[1], &zero, &e[1])))
        rc = n_cdiv(k, w, &one, &zero, &d[0], &d[1]);
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) dyad_free(&vs[i]->v);
    return rc;
}

/* one part's value from its exact form in the compute format; *again where this precision does not decide it */
static int n_of_part(nctx *k, value *r, int *again, const cpart *p) {
    if (p->form == P_SPECIAL) return n_special(k, r, p->kind, p->neg);
    if (p->form == P_EXACT) return n_round(k, r, &p->at);
    int rc = 0;
    if (p->form == P_OFFSET) {
        if (!(rc = dyad_add_exact(&k->lo, &p->at, &p->x.lo))) rc = dyad_add_exact(&k->hi, &p->at, &p->x.hi);
    } else if (!(rc = dyad_copy(&k->lo, &p->x.lo))) {
        rc = dyad_copy(&k->hi, &p->x.hi);
    }
    if (!rc && !(rc = n_round(k, &k->r0, &k->lo)) && !(rc = n_round(k, &k->r1, &k->hi))) {
        if (nv_same(&k->r0, &k->r1)) rc = nv_copy(r, &k->r0);
        else *again = 1;
    }
    return rc;
}

/* fn's normal answer at (a, b) in the compute format: the standard sequence for finite parts and for expm1 at
   -inf + i y with a finite y (expm1(-inf) is -1 and exp(-inf) is +0), the reference's special values (the Linux CPU's)
   otherwise */
static int n_function(nctx *k, value *w, int fn, const value *a, const value *b, cwork *cw, cpart *part) {
    if (fn == FN_EXPM1 && a->kind == VALUE_INFINITE && a->neg && b->kind == VALUE_FINITE) return n_cexpm1(k, w, a, b);
    if (a->kind == VALUE_FINITE && b->kind == VALUE_FINITE) {
        switch (fn) {
        case FN_EXP: return n_cexp(k, w, a, b);
        case FN_EXPM1: return n_cexpm1(k, w, a, b);
        case FN_LOG: return n_clog(k, w, a, b);
        case FN_LOG1P: return n_clog1p(k, w, a, b);
        case FN_SIGMOID: return n_csigmoid(k, w, a, b);
        default: return n_ctanh(k, w, a, b);
        }
    }
    int rc = 0;
    for (int64_t p = k->c->man_bits + 33;; p *= 2) {
        int again = 0;
        if (p > k->cap) return EXACTREF_UNDECIDED;
        if ((rc = special_parts(part, &again, fn, a, b, p, cw))) return rc;
        if (again) continue;
        for (int s = 0; !rc && !again && s < 2; s++) rc = n_of_part(k, &w[s], &again, &part[s]);
        if (rc || !again) return rc;
    }
}

/* w's parts rounded to out with the result's rounding and overflow, as function_normal rounds its last step */
static int n_store(nctx *k, unsigned char *enc, size_t size, value *w, const floatfmt *out, int rnd, int ovf) {
    int rc = 0;
    for (int s = 0; !rc && s < 2; s++) {
        if ((rc = value_flush(&w[s], k->flush, flush_emin(out, k->c->emin)))) break; /* R3: the last rounding's flush */
        bigint mag = big_magnitude(&w[s].v.m);
        if (!(rc = floatfmt_encode(&k->bits, out, w[s].kind, w[s].neg, &mag, w[s].v.e, rnd, ovf))) bytes_store(enc + (size_t)s * size, size, &k->bits);
    }
    return rc;
}

/* The normal answer of elements i0 .. i1 - 1 of the function fn of complex values, two parts per element; the
   input is read as the normal answers read theirs (normal_reading). On EXACTREF_UNDECIDED *at is the element. */
int complex_function_normal(unsigned char *enc, int fn, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1,
                            const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    nctx k;
    cwork cw;
    value a, b, w[2];
    cpart part[2];
    nv_init(&a);
    nv_init(&b);
    nv_init(&w[0]);
    nv_init(&w[1]);
    cpart_init(&part[0]);
    cpart_init(&part[1]);
    int rc = nctx_init(&k, compute, flush, cap);
    if (!rc) rc = cwork_init(&cw);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&a, px, x, 2 * i, x_big)) || (rc = part_read(&b, px, x, 2 * i + 1, x_big)) ||
            (rc = normal_reading(&a, px, NULL, compute, flush, &k.bits)) || (rc = normal_reading(&b, px, NULL, compute, flush, &k.bits)) ||
            (rc = n_function(&k, w, fn, &a, &b, &cw, part)))
            break;
        rc = n_store(&k, enc + 2 * (i - i0) * size, size, w, out, rnd, ovf);
    }
    dyad_free(&a.v);
    dyad_free(&b.v);
    dyad_free(&w[0].v);
    dyad_free(&w[1].v);
    cpart_free(&part[0]);
    cpart_free(&part[1]);
    cwork_free(&cw);
    nctx_free(&k);
    return rc;
}

/* The normal answer of logsumexp over rows r0 .. r1 - 1 of n complex elements (proofs/logsumexp.md, Complex inputs),
   on EXACTREF_UNDECIDED *at the row's first element:
   m the largest real part (NaN where one is, 0 where it is infinite), each element's cexp at (fl(x - m), fl(y - 0)),
   the parts summed in index order from +0, glibc's clog of the sum, and (fl(re + m), fl(im + 0)): PyTorch subtracts
   and adds the real m as the complex m + 0i. */
int complex_logsumexp_normal(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n,
                             const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    nctx k;
    cwork cw;
    value a, b, m, d, e[2], S[2], L[2], zero;
    value *vs[] = {&a, &b, &m, &d, &e[0], &e[1], &S[0], &S[1], &L[0], &L[1], &zero};
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) nv_init(vs[i]);
    cpart part[2];
    cpart_init(&part[0]);
    cpart_init(&part[1]);
    int rc = nctx_init(&k, compute, flush, cap);
    if (!rc) rc = cwork_init(&cw);
    if (!rc) rc = n_special(&k, &zero, VALUE_FINITE, 0);
    for (size_t r = r0; !rc && r < r1; r++) {
        *at = r * n;
        int have_m = 0;
        /* m: the largest real part, NaN where one is (amax), 0 where it is infinite */
        for (size_t j = 0; !rc && j < n; j++) {
            if ((rc = part_read(&a, px, x, 2 * (r * n + j), x_big)) || (rc = normal_reading(&a, px, NULL, compute, flush, &k.bits))) break;
            if (m.kind == VALUE_NAN && have_m) continue;
            if (have_m && a.kind != VALUE_NAN && !nv_gt(&a, &m)) continue;
            rc = nv_copy(&m, &a);
            have_m = 1;
        }
        if (rc) break;
        if (m.kind == VALUE_INFINITE) rc = n_special(&k, &m, VALUE_FINITE, 0);
        /* the sum from +0, in index order, of cexp(x - m, y - 0) */
        if (!rc && !(rc = n_special(&k, &S[0], VALUE_FINITE, 0))) rc = n_special(&k, &S[1], VALUE_FINITE, 0);
        for (size_t j = 0; !rc && j < n; j++) {
            if ((rc = part_read(&a, px, x, 2 * (r * n + j), x_big)) || (rc = part_read(&b, px, x, 2 * (r * n + j) + 1, x_big)) ||
                (rc = normal_reading(&a, px, NULL, compute, flush, &k.bits)) || (rc = normal_reading(&b, px, NULL, compute, flush, &k.bits)) ||
                (rc = n_sub(&k, &d, &a, &m)) || (rc = n_sub(&k, &b, &b, &zero)) || (rc = n_function(&k, e, FN_EXP, &d, &b, &cw, part)) ||
                (rc = n_add(&k, &S[0], &S[0], &e[0])))
                break;
            rc = n_add(&k, &S[1], &S[1], &e[1]);
        }
        if (rc) break;
        if ((rc = n_function(&k, L, FN_LOG, &S[0], &S[1], &cw, part)) || (rc = n_add(&k, &L[0], &L[0], &m)) || (rc = n_add(&k, &L[1], &L[1], &zero)))
            break;
        rc = n_store(&k, enc + 2 * (r - r0) * size, size, L, out, rnd, ovf);
    }
    for (size_t i = 0; i < sizeof vs / sizeof *vs; i++) dyad_free(&vs[i]->v);
    cpart_free(&part[0]);
    cpart_free(&part[1]);
    cwork_free(&cw);
    nctx_free(&k);
    return rc;
}
