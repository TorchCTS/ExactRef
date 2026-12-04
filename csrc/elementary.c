/* The elementary functions' reference, bounds and normal answer, and their gradients' reference
   (internal; proofs/exp.md, proofs/log.md, proofs/expm1.md, proofs/log1p.md, proofs/tanh.md,
   proofs/sigmoid.md). A value here is s * c * f(x) for a function f, a dyadic
   x and a positive dyadic factor c (1 for a forward; |g| for a gradient): either exactly known
   (a special value, or one of the function's exact cases), or transcendental, and then never a
   rounding boundary of any format (foundations.md, Transcendental values). A transcendental
   value is rounded from an enclosure, refined until both ends lie in one unit interval at the
   precision asked for; past the cap the kernel gives EXACTREF_UNDECIDED. */
#include <stdlib.h>

#include "exactref.h"

#define SATURATED 21 /* exp of |x| >= 2**21 is past 2**+-EXACT_LIMIT: beyond every format, and every factor a format holds */

typedef struct {
    int fn, neg;       /* the function, and the value's sign s */
    dyad x;            /* the argument: a view, never freed */
    const dyad *scale; /* the factor c, or NULL for 1 */
    int64_t cap;       /* the largest precision an enclosure may be asked for */
} fval;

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

/* r = floor(|v| * 2**u) with exactly `bits` bits, the u chosen, and whether |v| is exactly
   r * 2**-u (an exact value only): the enclosure is refined until it lies in [r, r + 1] 2**-u.
   A transcendental value equals no dyadic, so it lies strictly inside its enclosure and strictly
   inside that unit interval, even where an end of the enclosure is an end of the interval (a
   value just below 1 enclosed by [1 - 2**-p, 1]). */
static int fn_floor(bigint *r, int *exact, int64_t *u, const fval *v, int64_t bits) {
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
   the numbers that follow small. */
static int stand_in(dyad *pt, const floatfmt *a, const floatfmt *b) {
    int64_t high = (a->emax > b->emax ? a->emax : b->emax) + 256, al = a->emin - a->man_bits, bl = b->emin - b->man_bits;
    int64_t low = (al < bl ? al : bl) - 256, top = top_bit(pt);
    if (top <= high && top >= low) return 0;
    int neg = pt->m.neg, rc = big_set_word(&pt->m, 1, 0);
    pt->m.neg = neg;
    pt->e = top > high ? high : low;
    return rc;
}

/* The sign of |v| - a / b for integers a >= 0 and b > 0, as library_values takes it: the
   enclosure is refined until a / b is not strictly inside it (a transcendental value is). */
static int fn_cmp(int *sign, const void *value_of, const bigint *a, const bigint *b) {
    const fval *v = value_of;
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
    if (exact) {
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
    dyad one, minus_one, half, quarter, arg;
} consts;

static int consts_init(consts *k) {
    dyad_init(&k->one);
    dyad_init(&k->minus_one);
    dyad_init(&k->arg);
    dyad_init(&k->half);
    dyad_init(&k->quarter);
    int rc = dyad_set_si(&k->one, 1, 0);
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
   for tanh and g s (1 - s) with s = sigmoid(x) for sigmoid. The encodings
   and the exact entries. On EXACTREF_UNDECIDED *at is the element that was not decided within
   the cap. */
int function_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int fn, const partfmt *pg, const unsigned char *g, int g_big,
                       const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf,
                       int64_t cap, size_t *at) {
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
    int rc = consts_init(&k);
    for (size_t i = i0; !rc && i < i1; i++) {
        *at = i;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (g && (rc = part_read(&vg, pg, g, i, g_big)))) break;
        if (g && fn == FN_LOG1P) {
            rc = store_quotient(enc, flags, mids, i - i0, out, size, rnd, ovf, &vg, &vx, &k, &bits);
            continue;
        }
        /* a gradient here is g times a factor: the exponential for exp and expm1, and the derivative for tanh and sigmoid */
        int factor = fn == FN_TANH ? FN_DTANH : fn == FN_SIGMOID ? FN_DSIGMOID : FN_EXP;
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

/* The interval of the function before its final rounding over the inputs [x - r, x + r]
   (proofs/exp.md, Uncertain inputs): each function here increases, so the ends map to the ends,
   and the library function's values lie within Lemma 1 of them. *none where no finite bound
   holds, with *may the non-finite values that may occur. */
static int fn_range(ivl *q, int *none, int *may, int fn, const dyad *x, const dyad *r, const round_bound *held, const round_bound *lib, int64_t w,
                    consts *k) {
    ivl xi;
    ivl_init(&xi);
    dyad minus;
    dyad_init(&minus);
    int unb = 0, rc = dyad_neg(&minus, r);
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
    if (!rc && !*none && !(rc = fn_end(&q->lo, fn, &xi.lo, w, 0, k)) && !(rc = fn_end(&q->hi, fn, &xi.hi, w, 1, k))) {
        rc = lean_or_left(q, lib, w, &unb);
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
   Uncertain inputs): exp(-x) over the interval within Lemma 1 of the library function, the sum and the reciprocal
   each within Lemma 1 of a correct rounding. Where the exponential may pass the compute format's largest value the
   lower end is 0. */
static int sigmoid_range(ivl *q, int *none, int *may, const dyad *x, const dyad *r, const round_bound *held, const round_bound *lib,
                         const round_bound *half, const floatfmt *compute, int64_t w, consts *k) {
    ivl xi, t, one;
    ivl_init(&xi);
    ivl_init(&t);
    ivl_init(&one);
    dyad minus, a;
    dyad_init(&minus);
    dyad_init(&a);
    int unb = 0, low_zero = 0, rc = dyad_neg(&minus, r);
    if (!rc) rc = dyad_add_exact(&xi.lo, x, &minus);
    if (!rc) rc = dyad_add_exact(&xi.hi, x, r);
    if (!rc && held) rc = lean_or_left(&xi, held, w, &unb);
    *none = unb;
    if (unb) *may |= FLAG_ANY;
    if (rc || *none) goto done;
    /* t = exp(-x): from exp(-x_hi) to exp(-x_lo) */
    if ((rc = dyad_neg(&a, &xi.hi)) || (rc = fn_end(&t.lo, FN_EXP, &a, w, 0, k)) || (rc = dyad_neg(&a, &xi.lo)) || (rc = fn_end(&t.hi, FN_EXP, &a, w, 1, k))) goto done;
    if (top_bit(&t.hi) > compute->emax + 1) {
        /* past the largest value: an infinity, whose reciprocal is +0; the finite values end at the largest */
        low_zero = 1;
        if ((rc = dyad_set_si(&t.hi, 1, compute->emax + 1))) goto done;
        if (dyad_cmp(&t.lo, &t.hi) > 0 && (rc = dyad_copy(&t.lo, &t.hi))) goto done;
    }
    unb = 0;
    if ((rc = lean_or_left(&t, lib, w, &unb))) goto done;
    if (unb) low_zero = 1;
    if (dyad_sign(&t.lo) < 0 && (rc = dyad_set_si(&t.lo, 0, 0))) goto done; /* an exponential is not below zero */
    unb = 0;
    if ((rc = ivl_point(&one, &k->one)) || (rc = ivl_add(&t, &t, &one, w)) || (rc = lean_or_left(&t, half, w, &unb))) goto done;
    if (unb) low_zero = 1;
    unb = 0;
    if ((rc = ivl_div(q, &one, &t, w)) || (rc = lean_or_left(q, half, w, &unb))) goto done;
    if ((low_zero || dyad_sign(&q->lo) < 0) && !rc) rc = dyad_set_si(&q->lo, 0, 0);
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

/* The forward's bounds of elements i0 .. i1 - 1 (proofs/exp.md, proofs/log.md): per element the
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
    dyad pt;
    dyad_init(&pt);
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
            int none, may = (possible & FLAG_PLUS_INF) | (possible & FLAG_NAN) | (!exponential && (possible & FLAG_MINUS_INF) ? FLAG_NAN : 0);
            if (fn == FN_SIGMOID) {
                /* a stored -inf gives +0 and a stored +inf gives 1 */
                may = possible & FLAG_NAN;
                if ((rc = sigmoid_range(&q, &none, &may, &vx.v, &rad.v, held_x ? &hb : NULL, &lib, &half, compute, w, &k))) break;
                if (!none && (possible & FLAG_MINUS_INF) && (rc = dyad_set_si(&q.lo, 0, 0))) break;
                if (!none && (possible & FLAG_PLUS_INF) && dyad_cmp(&q.hi, &k.one) < 0 && (rc = dyad_copy(&q.hi, &k.one))) break;
            } else if ((rc = fn_range(&q, &none, &may, fn, &vx.v, &rad.v, held_x ? &hb : NULL, &lib, w, &k))) {
                break;
            }
            if (!none && exponential && (possible & FLAG_MINUS_INF) && (rc = dyad_set_si(&q.lo, fn == FN_EXP ? 0 : -1, 0))) break;
            if (!none && fn == FN_TANH) {
                /* a stored infinity gives +-1 */
                may = possible & FLAG_NAN;
                if ((possible & FLAG_MINUS_INF) && dyad_cmp(&q.lo, &k.minus_one) > 0 && (rc = dyad_copy(&q.lo, &k.minus_one))) break;
                if ((possible & FLAG_PLUS_INF) && dyad_cmp(&q.hi, &k.one) < 0 && (rc = dyad_copy(&q.hi, &k.one))) break;
            }
            rc = none ? final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, may)
                      : final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, may);
            if (!rc && !none && fn == FN_EXP) rc = clip_at_zero(&tol, &low, &high, &ref, out, f64);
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
    consts_free(&k);
    ivl_free(&q);
    lean_free(&lib);
    lean_free(&half);
    lean_free(&hb);
    return rc;
}

/* The forward's normal answer of elements i0 .. i1 - 1 (proofs/exp.md, The normal answer): the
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
