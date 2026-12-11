/* power.c: the real power |x|**y for dyadic x != 0 and y (foundations.md, Lemma P2; proofs/pow.md). A power is classified
   once: an exact dyadic, an exact rational with an odd denominator (never a dyadic, so never a rounding boundary of any
   format), beyond 2**POW_FAR_BITS or below 2**-POW_FAR_BITS in magnitude (past every format, and every factor a format
   holds), or an irrational power, enclosed as exp(y log |x|). Interval arithmetic rounds outward. */
#include "exactref.h"

/* The bound on the bits of a power formed exactly: m**|k| is formed where m's bits times |k| are at most 12288, about
   where forming it costs what enclosing it does. A power past that has m**|k| above 2**6144 (m's bits are at least
   2), while a format's element is at most 64 bits wide, so its grid points and midpoints have at most 64 significant
   bits: times, or divided by, the two factors of at most 64 bits each that a derivative or a complex part adds, the
   value is neither one (Lemma P2), and it is enclosed. */
#define POW_EXACT_BITS ((int64_t)12288)

void pow_kind_init(pow_kind *c) {
    dyad_init(&c->d);
    dyad_init(&c->den);
    c->kind = POW_ENCLOSE;
    c->far = 0;
}

void pow_kind_free(pow_kind *c) {
    dyad_free(&c->d);
    dyad_free(&c->den);
}

/* r = a**n exactly for n >= 0, by squaring */
static int big_power(bigint *r, const bigint *a, int64_t n) {
    bigint base;
    big_init(&base);
    int rc = big_set_word(r, 1, 0);
    if (!rc) rc = big_copy(&base, a);
    while (!rc && n) {
        if (n & 1) rc = big_mul(r, r, &base);
        n >>= 1;
        if (!rc && n) rc = big_mul(&base, &base, &base);
    }
    big_free(&base);
    return rc;
}

/* [L] = y log |x| at w bits, rounded outward */
static int log_power(ivl *L, const dyad *x, const dyad *y, int64_t w) {
    ivl lx, yy;
    ivl_init(&lx);
    ivl_init(&yy);
    dyad a;
    dyad_init(&a);
    int rc = dyad_abs(&a, x);
    if (!rc) rc = log_end(&lx.lo, &a, w, 0);
    if (!rc) rc = log_end(&lx.hi, &a, w, 1);
    if (!rc) rc = ivl_point(&yy, y);
    if (!rc) rc = ivl_mul(L, &yy, &lx, w);
    ivl_free(&lx);
    ivl_free(&yy);
    dyad_free(&a);
    return rc;
}

/* *far 1 or 2 where |x|**y is beyond 2**POW_FAR_BITS or below 2**-POW_FAR_BITS, else 0, from y log |x| refined until it
   is on one side of +-POW_FAR_BITS log 2 (it never equals either: |x| is not a power of two here) */
static int far_by_log(int *far, const dyad *x, const dyad *y, int64_t cap) {
    ivl L, F;
    ivl_init(&L);
    ivl_init(&F);
    int rc = 0, found = 0;
    for (int64_t w = 64; !rc && !found && w <= cap; w *= 2) {
        if ((rc = log_power(&L, x, y, w)) || (rc = ln2_bounds(&F.lo, &F.hi, w))) break;
        if ((rc = dyad_shift(&F.lo, POW_FAR_SHIFT)) || (rc = dyad_shift(&F.hi, POW_FAR_SHIFT))) break;
        dyad m;
        dyad_init(&m);
        if (dyad_cmp(&L.lo, &F.hi) > 0) {
            *far = 1;
            found = 1;
        } else if (!(rc = dyad_neg(&m, &F.hi)) && dyad_cmp(&L.hi, &m) < 0) {
            *far = 2;
            found = 1;
        } else if (!rc && !(rc = dyad_neg(&m, &F.lo)) && dyad_cmp(&L.lo, &m) > 0 && dyad_cmp(&L.hi, &F.lo) < 0) {
            *far = 0;
            found = 1;
        }
        dyad_free(&m);
    }
    if (!rc && !found) rc = EXACTREF_UNDECIDED;
    ivl_free(&L);
    ivl_free(&F);
    return rc;
}

/* |x|**y for x != 0, |x| != 1 and y != 0, all finite (Lemma P2): with |x| = m 2**e (m odd) and y = k / 2**j in lowest
   terms. m = 1: 2**(e y), exact where e y is an integer, else irrational. m >= 3: past +-POW_FAR_BITS by the range of
   y log |x| first; then an integer y with m's bits times |k| at most POW_EXACT_BITS is the exact rational; for j >= 1 the
   value is rational only if m is a perfect 2**j-th power r**(2**j) (j successive exact square roots) and 2**j divides
   e, and is then r**k 2**(e k / 2**j), exact within the same bound for r; every other value is irrational or, past the
   bound, neither a grid point nor a midpoint of any format, after any factor a format holds (Lemma P2), and is
   enclosed. */
int pow_classify(pow_kind *c, const dyad *x, const dyad *y, int64_t cap) {
    bigint m, k, r;
    big_init(&m);
    big_init(&k);
    big_init(&r);
    dyad t, ed;
    dyad_init(&t);
    dyad_init(&ed);
    c->kind = POW_ENCLOSE;
    c->far = 0;
    int64_t tx = big_trailing(&x->m), ty = big_trailing(&y->m), e = x->e + tx, ey = y->e + ty;
    int rc = big_shr(&m, &x->m, tx, 0), y_neg = y->m.neg;
    m.neg = 0;
    if (!rc) rc = big_shr(&k, &y->m, ty, 0);
    k.neg = 0;
    if (rc) goto done;
    if (m.n == 1 && m.w[0] == 1) {
        /* a power of two: 2**(e y), decided exactly */
        if ((rc = dyad_set_si(&ed, e, 0)) || (rc = dyad_mul_exact(&t, &ed, y))) goto done;
        int whole = !t.m.n || t.e >= 0 || big_trailing(&t.m) >= -t.e;
        dyad lim;
        dyad_init(&lim);
        if (!(rc = dyad_set_si(&lim, whole ? POW_FAR_BITS : POW_FAR_BITS + 1, 0))) {
            dyad a = t;
            a.m.neg = 0;
            if (dyad_cmp(&a, &lim) > 0) {
                c->kind = POW_FAR;
                c->far = t.m.neg ? 2 : 1;
            } else if (whole) {
                bigint n;
                big_init(&n);
                if (!(rc = dyad_to_fixed(&n, &t, 0, 0))) {
                    int64_t s = !n.n ? 0 : n.neg ? -(int64_t)n.w[0] : (int64_t)n.w[0];
                    c->kind = POW_DYADIC;
                    rc = dyad_set_si(&c->d, 1, s);
                }
                big_free(&n);
            }
        }
        dyad_free(&lim);
        goto done;
    }
    if ((rc = far_by_log(&c->far, x, y, cap))) goto done;
    if (c->far) {
        c->kind = POW_FAR;
        goto done;
    }
    int64_t bits_m = big_bits(&m), j = ey >= 0 ? 0 : -ey, n;
    if (j == 0) {
        /* an integer y = k 2**ey */
        if (ey + big_bits(&k) > 13) goto done;
        n = (int64_t)k.w[0] << ey;
        if (bits_m > POW_EXACT_BITS / n) goto done;
        if ((rc = big_power(&r, &m, n))) goto done;
    } else {
        /* m a perfect 2**j-th power: r**(2**j) has more than 2**j bits for an odd r >= 3 */
        if (j > 62 || ((int64_t)1 << j) >= bits_m || e % ((int64_t)1 << j)) goto done;
        int exact = 1;
        if ((rc = big_copy(&r, &m))) goto done;
        for (int64_t s = 0; !rc && exact && s < j; s++) rc = big_isqrt(&r, &exact, &r);
        if (rc || !exact) goto done;
        e /= (int64_t)1 << j;
        if (big_bits(&k) > 13) goto done;
        n = (int64_t)k.w[0];
        if (big_bits(&r) > POW_EXACT_BITS / n) goto done;
        if ((rc = big_copy(&m, &r)) || (rc = big_power(&r, &m, n))) goto done;
    }
    /* r**n 2**(e n) for y > 0, 2**(-e n) / r**n for y < 0 (r odd, so a dyadic only when r = 1) */
    if (!y_neg) {
        c->kind = POW_DYADIC;
        rc = dyad_from_big(&c->d, &r, e * n);
    } else if (!(rc = dyad_set_si(&c->d, 1, -e * n))) {
        c->kind = POW_RATIO;
        rc = dyad_from_big(&c->den, &r, 0);
    }
done:
    big_free(&m);
    big_free(&k);
    big_free(&r);
    dyad_free(&t);
    dyad_free(&ed);
    return rc;
}

/* lo <= |s| |x|**y |log |x||**t <= hi (t = with_log, s = NULL for 1) at p bits, for a power classified as c that is not
   past +-POW_FAR_BITS: the exact value, or exp(y log |x|), with log |x| at p + 32 bits (|y log |x|| < 2**21 here) */
int power_bounds(dyad *lo, dyad *hi, const pow_kind *c, const dyad *x, const dyad *y, const dyad *s, int with_log, int64_t p) {
    int64_t w = p + 32;
    ivl L, f;
    ivl_init(&L);
    ivl_init(&f);
    dyad a, t;
    dyad_init(&a);
    dyad_init(&t);
    int rc = 0;
    if (c->kind == POW_FAR) {
        rc = EXACTREF_INTERNAL;
    } else if (c->kind == POW_DYADIC) {
        if (!(rc = dyad_copy(lo, &c->d))) rc = dyad_copy(hi, &c->d);
    } else if (c->kind == POW_RATIO) {
        if (!(rc = dyad_div(lo, &c->d, &c->den, w, 0))) rc = dyad_div(hi, &c->d, &c->den, w, 1);
    } else if (!(rc = log_power(&L, x, y, w)) && !(rc = exp_end(lo, &L.lo, w, 0))) {
        rc = exp_end(hi, &L.hi, w, 1);
    }
    if (!rc && s && !(rc = dyad_abs(&a, s)) && !(rc = dyad_mul(lo, lo, &a, w, 0))) rc = dyad_mul(hi, hi, &a, w, 1);
    if (!rc && with_log && !(rc = dyad_abs(&a, x))) {
        /* |log |x||: log |x| changes sign at 1 */
        int below = top_bit(&a) < 0;
        if (!(rc = log_end(&f.lo, &a, w, below)) && !(rc = log_end(&f.hi, &a, w, !below))) {
            if (below && !(rc = dyad_neg(&f.lo, &f.lo))) rc = dyad_neg(&f.hi, &f.hi);
            if (!rc && !(rc = dyad_mul(lo, lo, &f.lo, w, 0))) rc = dyad_mul(hi, hi, &f.hi, w, 1);
        }
    }
    ivl_free(&L);
    ivl_free(&f);
    dyad_free(&a);
    dyad_free(&t);
    return rc;
}
