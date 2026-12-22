/* logsum.c: sums of logarithms, the reference of xlogy's and xlog1py's grad_x (proofs/xlogy.md and proofs/xlog1py.md, The
   backward).

   An element is the sum over its copies of g log(z), z = y (xlogy) or 1 + y (xlog1py), each a positive dyadic, g a dyadic.
   With z = o 2**e, o odd, and a coprime base B of the odd parts (pairwise coprime integers above 1, each o a product of
   their powers), the sum is c_2 log 2 + sum_b c_b log b with dyadic coefficients c. The logarithms of pairwise coprime
   integers above 1 are linearly independent over the rationals (unique factorization), so the sum is 0 exactly where every
   c is 0; else it is the logarithm of an algebraic number other than 1, transcendental (foundations.md, Transcendental
   values), never a rounding boundary, and its enclosure is refined until the rounding is decided. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"

#define LOGSUM_CAP ((int64_t)1 << 16) /* the enclosures' precision cap */

enum { L_NAN, L_INF, L_ZERO, L_VALUE };

typedef struct { /* one element's copies and the scratch for their terms */
    int which;
    const partfmt *pg, *px, *py;
    const unsigned char *g, *x, *y;
    int g_big, x_big, y_big;
    value gv, xv, yv;
    dyad z, one, lo, hi, t;
} log_copies;

/* Copy `at`'s term g log(z) by IEEE 754's rules on exact values, after PyTorch's mask: NaN at a NaN y; +0 where x is 0 and
   y at or below the domain's edge (0 for xlogy, -1 for xlog1py), and where g is 0 (a zero g gives xlogy's 0); NaN at a NaN
   g; else g times log z with log's special values (NaN below the edge, -inf at it, +inf at +inf, a zero at z = 1 of y's
   sign for xlog1py). Its class and sign; for L_VALUE, z in s->z. */
static int log_term(log_copies *s, size_t at, int *kind, int *neg) {
    int rc = part_read(&s->gv, s->pg, s->g, at, s->g_big);
    if (!rc) rc = part_read(&s->xv, s->px, s->x, at, s->x_big);
    if (!rc) rc = part_read(&s->yv, s->py, s->y, at, s->y_big);
    if (rc) return rc;
    const value *g = &s->gv, *x = &s->xv, *y = &s->yv;
    *neg = 0;
    if (y->kind == VALUE_NAN) {
        *kind = L_NAN;
        return 0;
    }
    /* z's sign and kind: -1 below the edge, 0 at it, 1 above, 2 at +inf */
    int zs;
    if (y->kind == VALUE_INFINITE) {
        zs = y->neg ? -1 : 2;
    } else {
        if ((rc = s->which ? dyad_add_exact(&s->z, &y->v, &s->one) : dyad_copy(&s->z, &y->v))) return rc;
        zs = dyad_sign(&s->z);
    }
    if ((x->kind == VALUE_FINITE && !x->v.m.n && zs <= 0) || (g->kind == VALUE_FINITE && !g->v.m.n)) {
        *kind = L_ZERO;
        return 0;
    }
    if (g->kind == VALUE_NAN || zs < 0) {
        *kind = L_NAN;
        return 0;
    }
    int one = zs == 1 && !dyad_cmp(&s->z, &s->one), l_neg = zs == 0 || (zs == 1 && dyad_cmp(&s->z, &s->one) < 0) || (one && s->which && y->neg);
    *neg = g->neg != l_neg;
    if (one) {
        *kind = g->kind == VALUE_INFINITE ? L_NAN : L_ZERO;
        if (*kind == L_NAN) *neg = 0;
    } else {
        *kind = g->kind == VALUE_INFINITE || zs != 1 ? L_INF : L_VALUE;
    }
    return 0;
}

/* [sl, sh] encloses the sum of the finite terms g log z of copies first .. first + width - 1, at p bits */
static int copies_enclosure(dyad *sl, dyad *sh, log_copies *s, size_t first, size_t width, int64_t p) {
    int64_t wp = p + 64;
    for (size_t w = width; w; w >>= 1) wp++;
    int rc = dyad_set_si(sl, 0, 0);
    if (!rc) rc = dyad_set_si(sh, 0, 0);
    for (size_t c = 0; !rc && c < width; c++) {
        int kind, neg;
        if ((rc = log_term(s, first + c, &kind, &neg)) || kind != L_VALUE) continue;
        /* g times log z's ends, exchanged for a negative g */
        int down = dyad_sign(&s->gv.v) < 0;
        if ((rc = log_end(&s->lo, &s->z, wp, 0)) || (rc = log_end(&s->hi, &s->z, wp, 1)) || (rc = dyad_mul(&s->t, &s->gv.v, down ? &s->hi : &s->lo, wp, 0)) ||
            (rc = dyad_add(sl, sl, &s->t, wp, 0)) || (rc = dyad_mul(&s->t, &s->gv.v, down ? &s->lo : &s->hi, wp, 1)))
            break;
        rc = dyad_add(sh, sh, &s->t, wp, 1);
    }
    return rc;
}

/* An element written: a special value or a zero, or the encoding and entry interval_rounding found */
static int write_term(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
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

/* A coprime base: pairwise coprime integers above 1 */
typedef struct {
    bigint *b;
    size_t n, cap;
} coprime_base;

static void base_free(coprime_base *B) {
    for (size_t j = 0; j < B->n; j++) big_free(&B->b[j]);
    free(B->b);
    B->b = NULL;
    B->n = B->cap = 0;
}

static int big_is_one(const bigint *a) { return a->n == 1 && a->w[0] == 1; }

/* n joined to the base: where it shares a factor g with a member b, b gives way to g, b / g, and n / g, each joined in turn
   (factor refinement); else n is a new member */
static int base_insert(coprime_base *B, const bigint *n) {
    if (!n->n || big_is_one(n)) return 0;
    bigint g, q, r;
    big_init(&g);
    big_init(&q);
    big_init(&r);
    int rc = 0, split = 0;
    for (size_t j = 0; !rc && !split && j < B->n; j++) {
        if ((rc = big_gcd(&g, n, &B->b[j])) || big_is_one(&g)) continue;
        split = 1;
        /* b and n leave as g, b / g, and n / g */
        if ((rc = big_div(&q, &B->b[j], &g, 0)) || (rc = big_div(&r, n, &g, 0))) break;
        /* the last member takes b's place (a deep copy: a bigint is never moved by value) */
        if (j + 1 < B->n && (rc = big_copy(&B->b[j], &B->b[B->n - 1]))) break;
        big_free(&B->b[--B->n]);
        big_init(&B->b[B->n]);
        if (!(rc = base_insert(B, &g)) && !(rc = base_insert(B, &q))) rc = base_insert(B, &r);
    }
    if (!rc && !split) {
        if (B->n == B->cap) {
            size_t cap = B->cap ? 2 * B->cap : 8;
            bigint *b = malloc(cap * sizeof *b);
            if (!b) {
                rc = EXACTREF_NOMEM;
                goto done;
            }
            /* a bigint is never moved by value (its words may be inline): deep copies */
            for (size_t j = 0; j < cap; j++) big_init(&b[j]);
            for (size_t j = 0; !rc && j < B->n; j++) rc = big_copy(&b[j], &B->b[j]);
            if (rc) {
                for (size_t j = 0; j < cap; j++) big_free(&b[j]);
                free(b);
                goto done;
            }
            size_t n_old = B->n;
            base_free(B);
            B->b = b;
            B->n = n_old;
            B->cap = cap;
        }
        rc = big_copy(&B->b[B->n], n);
        if (!rc) B->b[B->n++].neg = 0;
    }
done:
    big_free(&g);
    big_free(&q);
    big_free(&r);
    return rc;
}

/* Whether the sum of an element's finite terms is exactly 0: each z's odd part o and exponent e, the coefficient of log 2,
   sum g e, and over the coprime base of the o's each member's, sum g k with k its power in o; *zero where all vanish */
static int sum_is_zero(int *zero, log_copies *s, size_t first, size_t width) {
    coprime_base B = {NULL, 0, 0};
    bigint o, q;
    dyad c, t, e;
    big_init(&o);
    big_init(&q);
    dyad_init(&c);
    dyad_init(&t);
    dyad_init(&e);
    int rc = dyad_set_si(&c, 0, 0);
    *zero = 0;
    /* the coefficient of log 2, and the base of the odd parts */
    for (size_t k = 0; !rc && k < width; k++) {
        int kind, neg;
        if ((rc = log_term(s, first + k, &kind, &neg)) || kind != L_VALUE) continue;
        int64_t tz = big_trailing(&s->z.m);
        if ((rc = dyad_set_si(&e, s->z.e + tz, 0)) || (rc = dyad_mul_exact(&t, &s->gv.v, &e)) || (rc = dyad_add_exact(&c, &c, &t)) ||
            (rc = big_shr(&o, &s->z.m, tz, 0)))
            break;
        o.neg = 0;
        rc = base_insert(&B, &o);
    }
    if (rc || c.m.n) goto done;
    for (size_t j = 0; !rc && j < B.n; j++) {
        if ((rc = dyad_set_si(&c, 0, 0))) break;
        for (size_t k = 0; !rc && k < width; k++) {
            int kind, neg, exact = 1;
            int64_t power = 0;
            if ((rc = log_term(s, first + k, &kind, &neg)) || kind != L_VALUE) continue;
            if ((rc = big_shr(&o, &s->z.m, big_trailing(&s->z.m), 0))) break;
            o.neg = 0;
            while (!rc && !big_is_one(&o) && !(rc = big_divmod(&q, &exact, &o, &B.b[j])) && exact) {
                power++;
                rc = big_copy(&o, &q);
            }
            if (rc || !power) continue;
            if (!(rc = dyad_set_si(&e, power, 0)) && !(rc = dyad_mul_exact(&t, &s->gv.v, &e))) rc = dyad_add_exact(&c, &c, &t);
        }
        if (!rc && c.m.n) goto done;
    }
    if (!rc) *zero = 1;
done:
    base_free(&B);
    big_free(&o);
    big_free(&q);
    dyad_free(&c);
    dyad_free(&t);
    dyad_free(&e);
    return rc;
}

/* The reference of xlogy's (which 0) or xlog1py's (which 1) grad_x for elements i0 .. i1 - 1, each over its `width`
   consecutive copies in g, x, and y: a term that is not finite makes the element their IEEE sum (NaN with a NaN term or
   infinities of both signs); else with reduction the exact sum of the terms, rounded once (+0 where it is 0, -0 rounding
   toward -inf), and without, the one term (a zero of its sign), each decided from an enclosure refined to LOGSUM_CAP. */
int xlogy_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int which, const partfmt *pg, const unsigned char *g,
                             int g_big, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big,
                             size_t width, int reduction, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf) {
    log_copies s = {.which = which, .pg = pg, .px = px, .py = py, .g = g, .x = x, .y = y, .g_big = g_big, .x_big = x_big, .y_big = y_big};
    value *vals[] = {&s.gv, &s.xv, &s.yv};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    dyad *ds[] = {&s.z, &s.one, &s.lo, &s.hi, &s.t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    dyad sl, sh;
    dyad_init(&sl);
    dyad_init(&sh);
    bigint bits;
    big_init(&bits);
    int64_t first_p = (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32;
    int rc = dyad_set_si(&s.one, 1, 0);
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t first = i * width, at = i - i0;
        int nan = 0, plus = 0, minus = 0, any = 0, kind, neg, zero_neg = 0;
        for (size_t c = 0; !rc && c < width; c++) {
            if ((rc = log_term(&s, first + c, &kind, &neg))) break;
            nan |= kind == L_NAN;
            plus |= kind == L_INF && !neg;
            minus |= kind == L_INF && neg;
            any |= kind == L_VALUE;
            if (kind == L_ZERO) zero_neg = neg;
        }
        if (rc) break;
        if (nan || (plus && minus)) {
            rc = write_term(enc, flags, mids, at, out, size, rnd, ovf, VALUE_NAN, 0, &bits, NULL);
            continue;
        }
        if (plus || minus) {
            rc = write_term(enc, flags, mids, at, out, size, rnd, ovf, VALUE_INFINITE, minus, &bits, NULL);
            continue;
        }
        int zero = !any;
        if (!zero && reduction) {
            /* a sum the first enclosure does not decide may be exactly 0 */
            entry e;
            int none = 1;
            if ((rc = copies_enclosure(&sl, &sh, &s, first, width, first_p))) break;
            if (dyad_cmp(&sl, &sh) && (rc = interval_rounding(&bits, &e, &none, out, rnd, ovf, &sl, &sh))) break;
            if (!none) {
                rc = write_term(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, 0, &bits, &e);
                continue;
            }
            if ((rc = sum_is_zero(&zero, &s, first, width))) break;
        }
        if (zero) {
            rc = write_term(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, reduction ? rnd == ROUND_TOWARD_NEGATIVE : zero_neg, &bits, NULL);
            continue;
        }
        /* transcendental: refined until decided */
        entry e;
        int none = 1;
        for (int64_t p = first_p; !rc && none; p *= 2) {
            if (p > LOGSUM_CAP) {
                rc = EXACTREF_UNDECIDED;
                break;
            }
            if (!(rc = copies_enclosure(&sl, &sh, &s, first, width, p)) && dyad_cmp(&sl, &sh))
                rc = interval_rounding(&bits, &e, &none, out, rnd, ovf, &sl, &sh);
        }
        if (!rc) rc = write_term(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, 0, &bits, &e);
    }
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    dyad_free(&sl);
    dyad_free(&sh);
    big_free(&bits);
    return rc;
}
