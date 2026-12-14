/* The constants of error bounds (internal): Lemma 1's units of one rounding's error and its bound at a boundary,
   and Lemma 2's growth factor and constant for an accumulation of a method's depth and rounding count
   (proofs/foundations.md). */
#include "exactref.h"

/* r = num / den * 2**k rounded up to 64 bits, for num > 0 and den > 0 without a common factor:
   as the reduced fraction's numerator over its denominator. */
static int scaled_up(dyad *r, int64_t num, int64_t den, int64_t k) {
    while (!(num & 1)) {
        num >>= 1;
        k++;
    }
    while (!(den & 1)) {
        den >>= 1;
        k--;
    }
    dyad a, b;
    dyad_init(&a);
    dyad_init(&b);
    int rc = big_set_si(&a.m, num);
    if (!rc) rc = big_set_si(&b.m, den);
    if (!rc) rc = k >= 0 ? big_shl(&a.m, &a.m, k) : big_shl(&b.m, &b.m, -k);
    if (!rc) rc = dyad_div(r, &a, &b, 64, 1);
    dyad_free(&a);
    dyad_free(&b);
    return rc;
}

/* Upper bounds rel and abs with one rounding's error at most rel |y| + abs for a result y
   (Lemma 1): ulps units in the last place, ulps = ulps_num / ulps_den (half an ulp to nearest and
   one otherwise when ulps_den is 0), since ulps ulp(y) <= 2 ulps (2**-p |y| + 2**(emin - p)). With
   flush, a result below 2**emin may become zero, so abs is 2**emin. */
int error_units(dyad *rel, dyad *abs, const floatfmt *f, int rnd, int64_t ulps_num, int64_t ulps_den, int flush) {
    if (!ulps_den) {
        ulps_num = 1;
        ulps_den = rnd == ROUND_NEAREST_EVEN || rnd == ROUND_NEAREST_AWAY ? 2 : 1;
    }
    int64_t p = f->man_bits + 1;
    int rc = scaled_up(rel, ulps_num, ulps_den, 1 - p);
    if (rc) return rc;
    if (flush) return dyad_set_si(abs, 1, f->emin);
    rc = scaled_up(abs, ulps_num, ulps_den, 1);
    return rc ? rc : dyad_shift(abs, f->emin - p);
}

/* Lemma 2's depth D and rounding count R for n terms summed in any order (foundations.md, Lemma 2): any tree of
   additions or fused multiply-adds, a term perhaps rounded on its own first. A tree of n leaves has height at most
   n - 1, so each term passes at most n roundings: D = n. Only a rounding that involves an exact term can make an
   absolute (underflow) error, and each term passes one, so R = n; with flush any rounding can flush its result, the
   n - 1 merges and at most n single-term roundings, R = 2n - 1. With exact_terms (TERMS_HELD or TERMS_EXACT) no term is
   rounded on its own (foundations.md, Lemma U): D = n - 1. Each term a value of the format (TERMS_HELD), R = 0, or
   n - 1 with flush; with exact terms the format need not hold (TERMS_EXACT), any of the n - 1 merges may take one, so
   R = n - 1. */
void any_order_counts(int64_t *depth, int64_t *roundings, int64_t n, int flush, int exact_terms) {
    int64_t edges = n > 0 ? n - 1 : 0;
    *depth = n <= 0 ? 0 : exact_terms ? edges : n;
    *roundings = n <= 0 ? 0 : exact_terms ? (flush || exact_terms == TERMS_EXACT ? edges : 0) : (flush ? 2 * n - 1 : n);
}

/* Lemma 2's terms for an accumulation of depth D and R roundings in f, rounded up to w bits:
   gamma(D) = D u / (1 - D u) for the relative unit u, the constant R eta (1 + gamma(D)) for the
   absolute unit eta, and f's largest finite value (normalized, as a value object holds it);
   *bounded = 0 when D u >= 1. */
int growth_terms(dyad *gamma, dyad *constant, dyad *largest, int *bounded, const floatfmt *f, int rnd, int64_t depth,
                 int64_t roundings, int64_t w, int flush) {
    dyad rel, abs, t, one;
    dyad *all[] = {&rel, &abs, &t, &one};
    for (int i = 0; i < 4; i++) dyad_init(all[i]);
    int rc = error_units(&rel, &abs, f, rnd, 0, 0, flush);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_set_si(&t, depth, 0);
    if (!rc) rc = dyad_mul(&t, &t, &rel, w, 1); /* D u */
    *bounded = !rc && dyad_cmp(&t, &one) < 0;
    if (rc || !*bounded) goto done;
    dyad down = t; /* a read-only view of -D u */
    down.m.neg = 1;
    if ((rc = dyad_add(gamma, &one, &down, w, 0)) || (rc = dyad_div(gamma, &t, gamma, w, 1))) goto done;
    if ((rc = dyad_add(&t, &one, gamma, w, 1))) goto done; /* 1 + gamma */
    if ((rc = dyad_set_si(constant, roundings, 0)) || (rc = dyad_mul(constant, constant, &abs, w, 1)) || (rc = dyad_mul(constant, constant, &t, w, 1)))
        goto done;
    bigint bits;
    big_init(&bits);
    int kind, neg;
    if (!(rc = floatfmt_special(&bits, f, ENCODING_MAX_FINITE, 0)) && !(rc = floatfmt_decode(&kind, &neg, &largest->m, &largest->e, f, &bits))) {
        int64_t trailing = big_trailing(&largest->m);
        if (!(rc = big_shr(&largest->m, &largest->m, trailing, 0))) rc = dyad_shift(largest, trailing);
    }
    big_free(&bits);
done:
    for (int i = 0; i < 4; i++) dyad_free(all[i]);
    return rc;
}

/* g = (1 + r)**d rounded up to w bits (Lemma 2's growth) */
int growth_up(dyad *g, const dyad *r, int64_t d, int64_t w) {
    dyad one;
    dyad_init(&one);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc && !(rc = dyad_add(&one, &one, r, w, 1))) rc = dyad_power(g, &one, d, w, 1);
    dyad_free(&one);
    return rc;
}

/* ---------------------------------------------------------------- Lemma 1 at a boundary: the setting's units, how far
   the rounding moves a value, and the ends it can give */

/* the ulps Lemma 1 takes at a boundary: the setting's, where its default 1/2 means one ulp for a directed rounding */
static void lemma1_ulps(int64_t *num, int64_t *den, const round_to *r) {
    *num = r->ulps_num;
    *den = r->ulps_den;
    if (*num == 1 && *den == 2 && r->rnd != ROUND_NEAREST_EVEN && r->rnd != ROUND_NEAREST_AWAY) *num = *den = 1;
}

/* (r, a) of one rounding at a boundary, and its format's largest finite value */
int units_of(dyad *rel, dyad *abs, dyad *largest, const round_to *r, int flush) {
    int half = r->ulps_num == 1 && r->ulps_den == 2;
    int rc = error_units(rel, abs, &r->f, r->rnd, half ? 0 : r->ulps_num, half ? 0 : r->ulps_den, flush || r->flush);
    if (!rc && largest) {
        dyad theta;
        dyad_init(&theta);
        rc = floatfmt_threshold(&theta, largest, &r->f);
        dyad_free(&theta);
    }
    return rc;
}

/* t - 2**emin + 2**(emin - mantissa), exactly */
static int less_largest_subnormal(dyad *t, int64_t emin, int64_t mantissa) {
    dyad u;
    dyad_init(&u);
    int rc = dyad_set_si(&u, -1, emin);
    if (!rc) rc = dyad_add_exact(t, t, &u);
    if (!rc) rc = dyad_set_si(&u, 1, emin - mantissa);
    if (!rc) rc = dyad_add_exact(t, t, &u);
    dyad_free(&u);
    return rc;
}

/* Lemma 1's units at one of the closed form's boundaries and its flushing case */
int rnd_of(round_units *t, const round_to *r, int flush) {
    int64_t num, den;
    lemma1_ulps(&num, &den, r);
    t->active = 1;
    t->emin = r->f.emin;
    t->mantissa = r->f.man_bits;
    t->flush = flush || r->flush;
    return dyad_ratio(&t->ulps, num, den, 64, 1);
}

/* Lemma 1's bound at a boundary of the closed form, for a value of magnitude at most high: c ulps
   of high's top bit, plus 2**emin where the boundary flushes (exp_ulps) unless every value is above
   it (low > 2**emin; low NULL: not known) and, past half a unit, low less that bound stays above the
   largest subnormal number 2**emin - 2**(emin - mantissa) (Lemma 1's flushing case). */
int boundary_error(dyad *err, const round_units *b, const dyad *high, const dyad *low) {
    if (dyad_sign(high) <= 0) return dyad_set_si(err, 0, 0);
    int64_t top = top_bit(high), at = top > b->emin ? top : b->emin;
    int rc = dyad_copy(err, &b->ulps);
    if (!rc) rc = dyad_shift(err, at - b->mantissa);
    if (!rc && b->flush) {
        dyad tiny, t;
        dyad_init(&tiny);
        dyad_init(&t);
        int above = 0;
        if (!(rc = dyad_set_si(&tiny, 1, b->emin)) && low && dyad_cmp(low, &tiny) > 0) {
            above = 1;
            /* past half a unit: low - err > 2**emin - 2**(emin - mantissa), that is low - err - 2**emin + step > 0 */
            if (!(rc = dyad_set_si(&t, 1, -1)) && dyad_cmp(&b->ulps, &t) > 0 && !(rc = dyad_neg(&t, err)) && !(rc = dyad_add_exact(&t, &t, low)) &&
                !(rc = less_largest_subnormal(&t, b->emin, b->mantissa)))
                above = dyad_sign(&t) > 0;
        }
        if (!rc && !above) rc = dyad_add(err, err, &tiny, 1 << 20, 1);
        dyad_free(&tiny);
        dyad_free(&t);
    }
    return rc;
}

void lean_init(round_bound *l) {
    dyad_init(&l->ulps);
    dyad_init(&l->largest);
    dyad_init(&l->threshold);
}

void lean_free(round_bound *l) {
    dyad_free(&l->ulps);
    dyad_free(&l->largest);
    dyad_free(&l->threshold);
}

/* Lemma 1 at a boundary (foundations.md, Lemma 1), flush the option's */
int lean_of(round_bound *l, const round_to *r, int flush) {
    l->active = r->active;
    l->flush = r->active && (flush || r->flush);
    l->has_threshold = 0;
    l->emin = l->mantissa = 0;
    if (!r->active) return 0;
    int64_t num, den;
    lemma1_ulps(&num, &den, r);
    l->emin = r->f.emin;
    l->mantissa = r->f.man_bits;
    l->has_threshold = num == 1 && den == 2; /* the threshold for one correct rounding to nearest */
    int rc = dyad_ratio(&l->ulps, num, den, 64, 1);
    return rc ? rc : floatfmt_threshold(&l->threshold, &l->largest, &r->f);
}

/* x rounded down, or up with up, to the format's grid at its top bit (a unit of at least 2**(emin - mantissa)) */
int grid_end(dyad *x, int64_t emin, int64_t mantissa, int up) {
    if (!x->m.n) return 0;
    int64_t top = top_bit(x), q = (top > emin ? top : emin) - mantissa;
    if (q <= x->e) return 0;
    int rc = big_shr(&x->m, &x->m, q - x->e, up);
    x->e = x->m.n ? q : 0;
    return rc;
}

/* With flush, a value below 2**emin in magnitude may become zero: err gains 2**emin, rounded up to 64 bits, where
   [lo, hi] reaches below 2**emin, or where more than half a unit (b's ulps) from its end nearest zero reaches the
   largest subnormal number, 2**emin less one step 2**(emin - mantissa) (a library value of a point at or above
   2**emin may be that subnormal number, which a flush makes 0; a rounding of half a unit never goes below 2**emin). */
static int flush_error(dyad *err, const dyad *lo, const dyad *hi, const round_bound *b) {
    int64_t emin = b->emin;
    const dyad *ulps = &b->ulps;
    int below, rc = 0;
    dyad x;
    dyad_init(&x);
    if (dyad_sign(lo) <= 0 && dyad_sign(hi) >= 0) {
        below = 1;
    } else {
        const dyad *small = dyad_sign(lo) > 0 ? lo : hi; /* the end nearest zero */
        below = top_bit(small) < emin;
        if (!below && !(rc = dyad_set_si(&x, 1, -1)) && dyad_cmp(ulps, &x) > 0) {
            /* below where |small| - err <= 2**emin - 2**(emin - mantissa), that is err - |small| + 2**emin - step >= 0 */
            dyad t;
            dyad_init(&t);
            if (!(rc = dyad_abs(&x, small)) && !(rc = dyad_neg(&x, &x)) && !(rc = dyad_add_exact(&x, &x, err)) && !(rc = dyad_set_si(&t, 1, emin)) &&
                !(rc = dyad_add_exact(&x, &x, &t)) && !(rc = dyad_set_si(&t, -1, emin - b->mantissa)) && !(rc = dyad_add_exact(&x, &x, &t)))
                below = dyad_sign(&x) >= 0;
            dyad_free(&t);
        }
    }
    if (!rc && below && !(rc = dyad_set_si(&x, 1, emin))) rc = dyad_add(err, err, &x, 64, 1);
    dyad_free(&x);
    return rc;
}

/* The ends of every value one rounding of a point of [lo, hi] can give (Lemma 1),
   clipped to the largest finite value and snapped inward to the format's grid; *unbounded where a
   point may round past the largest finite value. */
int lean_ends(dyad *lo, dyad *hi, int *unbounded, const round_bound *b, int64_t w) {
    *unbounded = 0;
    if (!b->active) return 0;
    dyad mag, err, a, c;
    dyad_init(&mag);
    dyad_init(&err);
    dyad_init(&a);
    dyad_init(&c);
    int rc = dyad_neg(&a, lo);
    if (!rc) {
        if (dyad_sign(&a) < 0) a.m.neg = 0;
        rc = dyad_copy(&mag, dyad_cmp(&a, hi) < 0 ? hi : &a);
    }
    if (!rc && dyad_sign(&mag) > 0) {
        if (b->has_threshold ? dyad_cmp(&mag, &b->threshold) >= 0 : dyad_cmp(&mag, &b->largest) > 0) {
            *unbounded = 1;
        } else {
            int64_t top = top_bit(&mag), at = top > b->emin ? top : b->emin;
            if (!(rc = dyad_copy(&err, &b->ulps))) rc = dyad_shift(&err, at - b->mantissa);
            if (!rc && b->flush) rc = flush_error(&err, lo, hi, b);
            if (!rc) rc = sub_dir(&a, lo, &err, w, 0);
            if (!rc) rc = dyad_add(&c, hi, &err, w, 1);
            /* clipped to [-largest, largest] */
            dyad least;
            dyad_init(&least);
            if (!rc) rc = dyad_neg(&least, &b->largest);
            if (!rc && dyad_cmp(&a, &least) < 0) rc = dyad_copy(&a, &least);
            if (!rc && dyad_cmp(&c, &b->largest) > 0) rc = dyad_copy(&c, &b->largest);
            dyad_free(&least);
            /* snapped inward to the grid, unless that empties it */
            dyad sa, sc;
            dyad_init(&sa);
            dyad_init(&sc);
            if (!rc && !(rc = dyad_copy(&sa, &a)) && !(rc = dyad_copy(&sc, &c)) && !(rc = grid_end(&sa, b->emin, b->mantissa, 1)))
                rc = grid_end(&sc, b->emin, b->mantissa, 0);
            if (!rc) {
                int ok = dyad_cmp(&sa, &sc) <= 0;
                if (!(rc = dyad_copy(lo, ok ? &sa : &a))) rc = dyad_copy(hi, ok ? &sc : &c);
            }
            dyad_free(&sa);
            dyad_free(&sc);
        }
    }
    dyad_free(&mag);
    dyad_free(&err);
    dyad_free(&a);
    dyad_free(&c);
    return rc;
}

/* Lemma 1 at a boundary (lean_ends) on an interval; *unb set where a point may overflow */
int lean_ivl(ivl *x, const round_bound *b, int64_t w, int *unb) {
    int u = 0, rc = lean_ends(&x->lo, &x->hi, &u, b, w);
    if (u) *unb = 1;
    return rc;
}

/* whether a magnitude may round past the boundary's largest finite value */
int lean_overflows(const round_bound *b, const dyad *mag) {
    return b->active && (b->has_threshold ? dyad_cmp(mag, &b->threshold) >= 0 : dyad_cmp(mag, &b->largest) > 0);
}

/* Lemma 1's bound on how far the rounding moves a point of [lo, hi] */
int lean_error(dyad *err, const dyad *lo, const dyad *hi, const round_bound *b, int *unb) {
    dyad mag;
    dyad_init(&mag);
    int rc = ends_magnitude(&mag, lo, hi);
    if (!rc && (!b->active || !dyad_sign(&mag))) {
        rc = dyad_set_si(err, 0, 0);
    } else if (!rc && lean_overflows(b, &mag)) {
        *unb = 1;
    } else if (!rc) {
        int64_t top = top_bit(&mag), at = top > b->emin ? top : b->emin;
        if (!(rc = dyad_copy(err, &b->ulps))) rc = dyad_shift(err, at - b->mantissa);
        if (!rc && b->flush) rc = flush_error(err, lo, hi, b);
    }
    dyad_free(&mag);
    return rc;
}

/* The position of an encoding among the format's values in increasing order: the encoding itself from +0 up, and
   minus its magnitude's encoding below 0 (-0 at +0's position) */
static int value_index(bigint *i, const bigint *bits, const floatfmt *f) {
    int64_t s = f->exp_bits + f->man_bits;
    int neg = big_bit(bits, s), rc = big_low(i, bits, s);
    if (!rc) i->neg = neg && i->n;
    return rc;
}

/* value_index's inverse: the encoding at position i */
static int index_bits(bigint *bits, const bigint *i, const floatfmt *f) {
    bigint m = big_magnitude(i);
    int rc = big_copy(bits, &m);
    if (!rc && i->neg) rc = big_set_bit(bits, f->exp_bits + f->man_bits);
    return rc;
}

/* *in whether the finite value g is a library value of |v| within delta on library_values' side (side 0 the highest,
   side 1 the lowest, where delta is negated): |v| >= g - delta, or |v| <= g - delta */
static int in_reach(int *in, library_cmp cmp, const void *v, const value *g, const rat *delta, int side) {
    rat t, d;
    rat_init(&t);
    rat_init(&d);
    int sign = 1, rc = rat_set_dyad(&t, &g->v.m, g->v.e);
    if (!rc) rc = rat_neg(&d, delta);
    if (!rc) rc = rat_add(&t, &t, &d);
    if (!rc && !t.num.neg) rc = cmp(&sign, v, &t.num, &t.den); /* below 0 |v| is above it */
    *in = side ? sign <= 0 : sign >= 0;
    rat_free(&t);
    rat_free(&d);
    return rc;
}

/* found = library_values' value on one side where the bounds a and b of |v| +- delta round to different values,
   outer and inner, outer the one further out (proofs/foundations.md, Elementwise library functions, Finding c_lo and c_hi): going from outer toward inner
   the values are out of reach up to a point and in reach from there on, and found is the first in reach, on the
   format's grid at its own binade. Where delta reaches a binade or more below |v| many values may lie between outer
   and inner, so the search halves the run of positions; an inner past the largest value (the lowest side only) is
   kept where no finite value is in reach. */
static int outermost_in_reach(value *found, library_cmp cmp, const void *v, const rat *delta, const floatfmt *f, const bigint *outer,
                              const bigint *inner, int side) {
    value g;
    dyad_init(&g.v);
    bigint lo, hi, mid, t, bits;
    bigint *bigs[] = {&lo, &hi, &mid, &t, &bits};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    /* positions from outer to inner made increasing: negated on the highest side, whose outer is the larger */
    int flip = !side, beyond = 0, in = 1;
    int rc = quotient_decode_value(found, f, outer);
    if (!rc && found->kind != VALUE_FINITE) {
        rc = quotient_decode_value(found, f, inner);
        goto done;
    }
    if (!rc) rc = quotient_decode_value(&g, f, inner);
    if (!rc && g.kind != VALUE_FINITE) {
        beyond = 1;
        rc = floatfmt_special(&bits, f, ENCODING_MAX_FINITE, 0);
    }
    if (!rc) rc = value_index(&lo, outer, f);
    if (!rc) rc = value_index(&hi, beyond ? &bits : inner, f);
    if (!rc && flip) {
        lo.neg = !lo.neg && lo.n;
        hi.neg = !hi.neg && hi.n;
    }
    while (!rc) {
        /* t = hi - lo; done where it is 0 */
        if ((rc = big_copy(&t, &lo))) break;
        t.neg = !t.neg && t.n;
        if ((rc = big_add(&t, &hi, &t)) || !t.n) break;
        /* mid = lo + floor(t / 2) */
        if ((rc = big_shr(&t, &t, 1, 0)) || (rc = big_add(&mid, &lo, &t)) || (rc = big_copy(&t, &mid))) break;
        if (flip) t.neg = !t.neg && t.n;
        if ((rc = index_bits(&bits, &t, f)) || (rc = quotient_decode_value(&g, f, &bits)) || (rc = in_reach(&in, cmp, v, &g, delta, side))) break;
        if (in) {
            rc = big_copy(&hi, &mid);
        } else {
            /* lo = mid + 1 */
            if (!(rc = big_set_word(&t, 1, 0))) rc = big_add(&lo, &mid, &t);
        }
    }
    if (!rc && flip) lo.neg = !lo.neg && lo.n;
    if (!rc) rc = index_bits(&bits, &lo, f);
    if (!rc) rc = quotient_decode_value(found, f, &bits);
    if (!rc && beyond && !(rc = in_reach(&in, cmp, v, found, delta, side)) && !in) rc = quotient_decode_value(found, f, inner);
done:
    dyad_free(&g.v);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    return rc;
}

/* The values of the compute format a library function within ulps_num / ulps_den units of
   the exact |v| may return (proofs/sqrt.md, The model; proofs/foundations.md, Elementwise library functions, The model): the lowest and the highest, as values
   (the lowest can be a zero or negative for a large ulps), and *over where one past the largest
   finite value is within reach. With ulps 1/2 the function is correctly rounded: the nearest
   value, or both neighbours at a tie, either of which is not finite where the root overflows. pt is |v|'s point (the dyadic that rounds as |v| does at a precision of at least the
   format's: |v| itself, or the middle of the unit interval that holds it) and exact whether it is |v|; cmp gives
   the sign of |v| - a / b for integers a >= 0 and b > 0. */
int library_values(value *lowest, value *highest, int *over, library_cmp cmp, const void *v, const dyad *pt, int exact, const floatfmt *compute,
                   int64_t ulps_num, int64_t ulps_den) {
    *over = 0;
    if (2 * ulps_num == ulps_den) {
        /* a correct rounding: the nearest value, or both neighbours at a tie */
        bigint bits;
        big_init(&bits);
        dyad mag = *pt; /* a read-only view of the magnitude */
        mag.m.neg = 0;
        /* of a magnitude, ties to even gives at most what ties away gives */
        int rc = encode_dyad(&bits, compute, &mag, ROUND_NEAREST_EVEN, OVERFLOW_NAN);
        if (!rc) rc = quotient_decode_value(lowest, compute, &bits);
        if (!rc) rc = encode_dyad(&bits, compute, &mag, ROUND_NEAREST_AWAY, OVERFLOW_NAN);
        if (!rc) rc = quotient_decode_value(highest, compute, &bits);
        big_free(&bits);
        return rc;
    }
    rat R, RU, delta, a, b, half;
    rat *rats[] = {&R, &RU, &delta, &a, &b, &half};
    for (size_t i = 0; i < sizeof rats / sizeof *rats; i++) rat_init(rats[i]);
    bigint m, one, bits, bits2, num;
    bigint *bigs[] = {&m, &one, &bits, &bits2, &num};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    dyad top = *pt; /* a read-only view of the magnitude */
    top.m.neg = 0;
    int64_t at = top_bit(&top), unit = (at > compute->emin ? at : compute->emin) - compute->man_bits;
    int rc = big_set_word(&one, 1, 0);
    /* |v| lies in [R, RU]: the point itself, or the unit interval around it */
    if (!rc && exact) {
        if (!(rc = rat_set_dyad(&R, &top.m, top.e))) rc = rat_copy(&RU, &R);
    } else if (!rc) {
        one.neg = 1;
        if (!(rc = big_add(&m, &top.m, &one))) rc = rat_set_dyad(&R, &m, top.e);
        one.neg = 0;
        if (!rc && !(rc = big_add(&m, &top.m, &one))) rc = rat_set_dyad(&RU, &m, top.e);
    }
    /* delta = ulps * ulp, and half an ulp */
    if (!rc && !(rc = big_set_si(&m, ulps_num)) && !(rc = big_set_si(&num, ulps_den)) && !(rc = rat_set(&delta, &m, &num)) &&
        !(rc = rat_set_dyad(&a, &one, unit)) && !(rc = rat_mul(&delta, &delta, &a)))
        rc = rat_set_dyad(&half, &one, unit - 1);
    for (int side = 0; !rc && side < 2; side++) {
        /* side 0: the highest value at most |v| + delta; side 1: the lowest at least |v| - delta */
        value *found = side ? lowest : highest;
        int rnd = side ? ROUND_TOWARD_POSITIVE : ROUND_TOWARD_NEGATIVE;
        if (side && !(rc = rat_neg(&delta, &delta))) rc = rat_neg(&half, &half);
        if (rc || (rc = rat_add(&a, &R, &delta)) || (rc = rat_add(&b, &RU, &delta))) break;
        bigint am = big_magnitude(&a.num), bm = big_magnitude(&b.num);
        if ((rc = floatfmt_encode_ratio(&bits, compute, a.num.neg, &am, &a.den, rnd, OVERFLOW_IEEE)) ||
            (rc = floatfmt_encode_ratio(&bits2, compute, b.num.neg, &bm, &b.den, rnd, OVERFLOW_IEEE)))
            break;
        /* side 0 prefers b's value and side 1 a's: the one further out, in reach only if |v| is far enough that way */
        const bigint *outer = side ? &bits : &bits2, *inner = side ? &bits2 : &bits;
        if (big_cmp_mag(&bits, &bits2) || bits.neg != bits2.neg) rc = outermost_in_reach(found, cmp, v, &delta, compute, outer, inner, side);
        else rc = quotient_decode_value(found, compute, outer);
        if (!rc && !side) {
            /* past the largest value: |v| + delta - ulp / 2 rounds there to nearest */
            if (!(rc = rat_neg(&a, &half)) && !(rc = rat_add(&a, &b, &a))) {
                bigint mag = big_magnitude(&a.num);
                value t;
                dyad_init(&t.v);
                if (!(rc = floatfmt_encode_ratio(&bits, compute, a.num.neg, &mag, &a.den, ROUND_NEAREST_EVEN, OVERFLOW_NAN)) &&
                    !(rc = quotient_decode_value(&t, compute, &bits)))
                    *over = t.kind != VALUE_FINITE;
                dyad_free(&t.v);
            }
        }
    }
    /* |v| - delta past the largest value: no finite value is in reach, and the highest is not one either */
    if (!rc && lowest->kind != VALUE_FINITE && highest->kind == VALUE_FINITE) {
        highest->kind = lowest->kind;
        highest->neg = lowest->neg;
    }
    for (size_t i = 0; i < sizeof rats / sizeof *rats; i++) rat_free(rats[i]);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    return rc;
}

/* Lemma 1 for the library function and for one correct rounding, in the compute format. */
int library_boundaries(round_bound *lib, round_bound *half, const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den) {
    round_to rt;
    rt.active = 1;
    rt.rnd = ROUND_NEAREST_EVEN;
    rt.flush = 0;
    rt.ulps_num = ulps_num;
    rt.ulps_den = ulps_den;
    rt.f = *compute;
    int rc = lean_of(lib, &rt, flush);
    rt.ulps_num = 1;
    rt.ulps_den = 2;
    return rc ? rc : lean_of(half, &rt, flush);
}

/* Lemma 1 at a boundary on an interval, joined with the interval itself: the values of a rounding that is made
   (lean_ivl snaps those to the format's grid) and of one that is left out. */
int lean_or_left(ivl *x, const round_bound *b, int64_t w, int *unb) {
    ivl kept;
    ivl_init(&kept);
    int rc = ivl_copy(&kept, x);
    if (!rc) rc = lean_ivl(x, b, w, unb);
    if (!rc && dyad_cmp(&kept.lo, &x->lo) < 0) rc = dyad_copy(&x->lo, &kept.lo);
    if (!rc && dyad_cmp(&kept.hi, &x->hi) > 0) rc = dyad_copy(&x->hi, &kept.hi);
    ivl_free(&kept);
    return rc;
}

/* An operand's radius (f64, or none) and marks at element i: *unbounded where nothing bounds the
   stored value, *possible the non-finite values it may be. */
int stored_radius(value *rad, int *unbounded, int *possible, const value *x, const unsigned char *radii, int radii_big, const unsigned char *marks,
                  size_t i, const partfmt *f64p, int64_t emin, int flush) {
    rad->kind = VALUE_FINITE;
    rad->neg = 0;
    int rc = dyad_set_si(&rad->v, 0, 0);
    if (!rc && radii && !(rc = part_read(rad, f64p, radii, i, radii_big))) rc = part_radius(rad, x, flush ? &emin : NULL);
    *possible = marks ? marks[i] : 0;
    *unbounded = rad->kind != VALUE_FINITE || (*possible & FLAG_ANY);
    return rc;
}

/* The flags a non-finite reference adds, and its NaN tolerance. */
int nonfinite_reference(bigint *tol, int *found, const value *ref, const floatfmt *f64) {
    if (ref->kind == VALUE_FINITE) return 0;
    *found |= ref->kind == VALUE_NAN ? FLAG_NAN : ref->neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
    return floatfmt_special(tol, f64, ENCODING_NAN, 0);
}

/* A square root's output is never below zero, and neither is an exponential's or sigmoid's: where the final rounding's widening put the lowest
   output there, it is 0, and a finite reference's tolerance is measured again from it to the two ends. */
int clip_at_zero(bigint *tol, bigint *low, const bigint *high, const bigint *ref, const floatfmt *out, const floatfmt *f64) {
    value lo, hi, r;
    dyad gap;
    dyad_init(&lo.v);
    dyad_init(&hi.v);
    dyad_init(&r.v);
    dyad_init(&gap);
    int rc = quotient_decode_value(&lo, out, low);
    if (!rc && lo.kind == VALUE_FINITE && lo.v.m.neg && !(rc = quotient_decode_value(&hi, out, high)) && !(rc = quotient_decode_value(&r, out, ref)) &&
        hi.kind == VALUE_FINITE && !(rc = floatfmt_special(low, out, ENCODING_ZERO, 0)) && r.kind == VALUE_FINITE &&
        !(rc = sub_dir(&gap, &hi.v, &r.v, INT64_C(1) << 40, 1))) {
        /* exact: far more bits than either has; the reference is at least 0, so its distance to 0 is itself */
        const dyad *worst = dyad_cmp(&gap, &r.v) > 0 ? &gap : &r.v;
        rc = encode_dyad(tol, f64, worst, ROUND_TOWARD_POSITIVE, OVERFLOW_IEEE);
    }
    dyad_free(&lo.v);
    dyad_free(&hi.v);
    dyad_free(&r.v);
    dyad_free(&gap);
    return rc;
}
