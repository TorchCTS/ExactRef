/* sqrt's and rsqrt's reference, bounds and normal answer, and their backwards' (internal;
   proofs/sqrt.md, proofs/rsqrt.md). Every value is s * sqrt(n / d) * 2**k for integers n and d,
   whose rounding to a format is decided by one integer square root and whether it is exact
   (foundations.md, Lemma R). The op codes: ROOT_SQRT, ROOT_RSQRT (1 / sqrt(x) in two rounded
   steps) and ROOT_RSQRT_DIRECT (one library function; bounds only). */
#include <stdlib.h>

#include "exactref.h"

typedef struct {
    int neg;      /* the sign s */
    bigint n, d;  /* n > 0 and d > 0 */
    int64_t k;
} root;

static void root_init(root *v) {
    big_init(&v->n);
    big_init(&v->d);
}

static void root_free(root *v) {
    big_free(&v->n);
    big_free(&v->d);
}

/* r = floor(sqrt(n / d) * 2**u) with at least `bits` bits, the u chosen, and whether the root is
   exactly r * 2**-u (Lemma R, 1). */
static int root_floor(bigint *r, int *exact, int64_t *u, const root *v, int64_t bits) {
    int64_t shift = bits + 3 + (big_bits(&v->d) - big_bits(&v->n)) / 2;
    if (shift < 0) shift = 0;
    bigint t;
    big_init(&t);
    int whole, square, rc = big_shl(&t, &v->n, 2 * shift);
    if (!rc && !(rc = big_divmod(r, &whole, &t, &v->d)) && !(rc = big_isqrt(r, &square, r))) *exact = whole && square;
    *u = shift;
    big_free(&t);
    return rc;
}

/* pt = the dyadic that rounds as v does in every format of precision at most p and in every
   rounding mode (Lemma R, 2): v itself when it is exact, else the middle of the unit interval
   that holds it. */
static int root_point(dyad *pt, int *exact, const root *v, int64_t p) {
    int64_t u;
    int rc = root_floor(&pt->m, exact, &u, v, p + 2);
    if (rc) return rc;
    pt->e = v->k - u;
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

/* The sign of |v| - a / b for integers a >= 0 and b > 0 (Lemma R, Comparing): that of
   n b**2 2**(2k) - a**2 d. */
static int root_cmp(int *sign, const root *v, const bigint *a, const bigint *b) {
    bigint l, r, t;
    big_init(&l);
    big_init(&r);
    big_init(&t);
    int rc;
    if (!(rc = big_mul(&t, b, b)) && !(rc = big_mul(&l, &v->n, &t)) && !(rc = big_mul(&t, a, a)) && !(rc = big_mul(&r, &t, &v->d))) {
        rc = v->k >= 0 ? big_shl(&l, &l, 2 * v->k) : big_shl(&r, &r, -2 * v->k);
        l.neg = r.neg = 0;
        *sign = big_cmp_mag(&l, &r);
    }
    big_free(&l);
    big_free(&r);
    big_free(&t);
    return rc;
}

/* The exact entry of v (Lemma R, The exact entry). */
static int root_entry(entry *e, const root *v) {
    bigint r, one;
    dyad lo, hi;
    big_init(&r);
    big_init(&one);
    dyad_init(&lo);
    dyad_init(&hi);
    int64_t u;
    int exact, wide, rc = root_floor(&r, &exact, &u, v, 130);
    if (!rc && exact) {
        rc = entry_value(e, VALUE_FINITE, v->neg, &r, v->k - u);
    } else if (!rc && !(rc = dyad_from_big(&lo, &r, v->k - u)) && !(rc = big_set_word(&one, 1, 0)) && !(rc = big_add(&r, &r, &one)) &&
               !(rc = dyad_from_big(&hi, &r, v->k - u))) {
        /* [lo, hi], or [-hi, -lo] for a negative value */
        lo.m.neg = hi.m.neg = v->neg;
        rc = v->neg ? entry_interval(e, &wide, &hi, &lo) : entry_interval(e, &wide, &lo, &hi);
        if (!rc && wide) rc = EXACTREF_INTERNAL;
    }
    big_free(&r);
    big_free(&one);
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* v = sqrt(x) for a finite x > 0: n = M or 2 M and d = 1, with x = n 2**(2k). */
static int root_of(root *v, const dyad *x) {
    int odd = (x->e & 1) != 0, rc = big_shl(&v->n, &x->m, odd);
    v->n.neg = 0;
    v->k = (x->e - odd) / 2;
    v->neg = 0;
    return rc ? rc : big_set_word(&v->d, 1, 0);
}

/* v = 1 / sqrt(x) for a finite x > 0: with x = M 2**e, n = 1 (2 for an odd e), d = M and
   k = -ceil(e / 2). */
static int rsqrt_of(root *v, const dyad *x) {
    int odd = (x->e & 1) != 0, rc = big_set_word(&v->n, odd ? 2 : 1, 0);
    if (!rc) rc = big_copy(&v->d, &x->m);
    v->d.neg = 0;
    v->k = -(x->e + odd) / 2;
    v->neg = 0;
    return rc;
}

static int forward_of(root *v, const dyad *x, int op) { return op == ROOT_SQRT ? root_of(v, x) : rsqrt_of(v, x); }

/* The gradient for finite g != 0 and x > 0, with g = G 2**a and x = M 2**e. sqrt's is
   g / (2 sqrt(x)) = sign(g) sqrt(g**2 / (4 x)): n = G**2 (twice that for an odd e), d = M, and
   k = a - 1 - ceil(e / 2). rsqrt's is -g / (2 x sqrt(x)) = -sign(g) sqrt(g**2 / (4 x**3)):
   n = G**2 (twice that for an odd e), d = M**3, and k = a - 1 - ceil(3 e / 2). */
static int root_gradient(root *v, const dyad *g, const dyad *x, int op) {
    int odd = (x->e & 1) != 0, rc = big_mul(&v->n, &g->m, &g->m);
    v->n.neg = 0;
    if (!rc) rc = big_shl(&v->n, &v->n, odd);
    if (!rc) rc = big_copy(&v->d, &x->m);
    if (!rc && op != ROOT_SQRT && !(rc = big_mul(&v->d, &v->d, &x->m))) rc = big_mul(&v->d, &v->d, &x->m);
    v->d.neg = 0;
    v->k = g->e - 1 - ((op == ROOT_SQRT ? 1 : 3) * x->e + odd) / 2;
    v->neg = op == ROOT_SQRT ? g->m.neg : !g->m.neg;
    return rc;
}

/* The values of the compute format a library square root within ulps_num / ulps_den units of
   the exact |v| may return (proofs/sqrt.md, The model): the lowest and the highest, as values
   (the lowest can be a zero or negative for a large ulps), and *over where one past the largest
   finite value is within reach. With ulps 1/2 the function is correctly rounded: the nearest
   value, or both neighbours at a tie, either of which is not finite where the root overflows. pt is |v|'s point (root_point at a precision of at least the
   format's) and exact whether it is |v|. */
static int library_values(value *lowest, value *highest, int *over, const root *v, const dyad *pt, int exact, const floatfmt *compute, int64_t ulps_num,
                          int64_t ulps_den) {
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
        int rnd = side ? ROUND_TOWARD_POSITIVE : ROUND_TOWARD_NEGATIVE, sign;
        if (side && !(rc = rat_neg(&delta, &delta))) rc = rat_neg(&half, &half);
        if (rc || (rc = rat_add(&a, &R, &delta)) || (rc = rat_add(&b, &RU, &delta))) break;
        bigint am = big_magnitude(&a.num), bm = big_magnitude(&b.num);
        if ((rc = floatfmt_encode_ratio(&bits, compute, a.num.neg, &am, &a.den, rnd, OVERFLOW_IEEE)) ||
            (rc = floatfmt_encode_ratio(&bits2, compute, b.num.neg, &bm, &b.den, rnd, OVERFLOW_IEEE)))
            break;
        /* side 0 prefers b's value and side 1 a's: the one further out, in reach only if |v| is far enough that way */
        const bigint *outer = side ? &bits : &bits2, *inner = side ? &bits2 : &bits;
        if ((rc = quotient_decode_value(found, compute, outer))) break;
        if (big_cmp_mag(&bits, &bits2) || bits.neg != bits2.neg) {
            /* one grid value g lies between a and b: it is in reach when |v| >= g - delta (side 0) or |v| <= g - delta (side 1) */
            rat g, t;
            rat_init(&g);
            rat_init(&t);
            if (found->kind == VALUE_FINITE && !(rc = rat_set_dyad(&g, &found->v.m, found->v.e)) && !(rc = rat_neg(&t, &delta)) &&
                !(rc = rat_add(&t, &g, &t))) {
                if (t.num.neg) {
                    sign = 1; /* |v| is above a negative bound */
                } else {
                    rc = root_cmp(&sign, v, &t.num, &t.den);
                }
                if (!rc && (side ? sign > 0 : sign < 0)) rc = quotient_decode_value(found, compute, inner);
            } else if (!rc) {
                rc = quotient_decode_value(found, compute, inner);
            }
            rat_free(&g);
            rat_free(&t);
        }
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

/* The kind of the forward's special value at x, or VALUE_FINITE with *zero for a zero and neither
   for a root to compute; *neg its sign. sqrt: a zero keeps its sign and +inf stays. rsqrt: a zero
   gives the infinity of its sign and +inf gives +0. A negative x, -inf and NaN give NaN. */
static int root_special(int *zero, int *neg, const value *x, int op) {
    *zero = 0;
    *neg = 0;
    if (x->kind == VALUE_NAN) return VALUE_NAN;
    if (x->kind == VALUE_FINITE && !x->v.m.n) {
        *neg = x->neg;
        if (op != ROOT_SQRT) return VALUE_INFINITE;
        *zero = 1;
        return VALUE_FINITE;
    }
    if (x->neg) return VALUE_NAN;
    if (x->kind == VALUE_INFINITE && op != ROOT_SQRT) {
        *zero = 1;
        return VALUE_FINITE;
    }
    return x->kind;
}

/* c gains a dyadic value, with the sign flipped for flip */
static int add_dyad(candidates *c, const dyad *x, int flip, bigint *num, bigint *den) {
    bigint mag = big_magnitude(&x->m);
    int rc = big_shl(num, &mag, x->e > 0 ? x->e : 0);
    if (!rc && !(rc = big_set_word(den, 1, 0))) rc = big_shl(den, den, x->e < 0 ? -x->e : 0);
    return rc ? rc : quotient_add_candidate(c, VALUE_FINITE, (x->m.neg != 0) != (flip != 0), num, den);
}

static int add_special(candidates *c, int kind, int neg, bigint *num, bigint *den) {
    int rc = big_set_word(num, 0, 0);
    if (!rc) rc = big_set_word(den, 1, 0);
    return rc ? rc : quotient_add_candidate(c, kind, neg, num, den);
}

/* One part written: its encoding and exact entry, for a special value, a zero or a root. */
static int store_root(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                      int kind, int zero, int neg, const root *v, dyad *pt, bigint *bits) {
    bigint none;
    big_init(&none);
    entry e;
    int exact, rc;
    if (kind != VALUE_FINITE || zero) {
        if (!(rc = floatfmt_encode(bits, out, kind, neg, &none, 0, rnd, ovf))) rc = entry_value(&e, kind, neg, &none, 0);
    } else if (!(rc = root_point(pt, &exact, v, out->man_bits + 1)) && !(rc = encode_dyad(bits, out, pt, rnd, ovf))) {
        rc = root_entry(&e, v);
    }
    if (!rc) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    big_free(&none);
    return rc;
}

/* The forward's reference of elements i0 .. i1 - 1: the encodings and the exact entries. */
int root_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int op, const partfmt *px, const unsigned char *x, int x_big,
                   size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf) {
    value vx;
    root v;
    dyad pt;
    bigint bits;
    dyad_init(&vx.v);
    root_init(&v);
    dyad_init(&pt);
    big_init(&bits);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        int zero, neg, kind;
        if ((rc = part_read(&vx, px, x, i, x_big))) break;
        kind = root_special(&zero, &neg, &vx, op);
        if (kind == VALUE_FINITE && !zero && (rc = forward_of(&v, &vx.v, op))) break;
        rc = store_root(enc, flags, mids, i - i0, out, size, rnd, ovf, kind, zero, neg, &v, &pt, &bits);
    }
    dyad_free(&vx.v);
    root_free(&v);
    dyad_free(&pt);
    big_free(&bits);
    return rc;
}

/* A value of rsqrt's model (proofs/rsqrt.md, Square roots of fractions under products): a positive
   square root of a fraction, a zero, an infinity (a step that overflowed the compute format), or
   the NaN a zero times an infinity is. */
#define RV_ROOT 0
#define RV_ZERO 1
#define RV_INF 2
#define RV_NAN 3
typedef struct {
    int kind;
    root r;
} rv;

static int root_copy(root *r, const root *a) {
    int rc = big_copy(&r->n, &a->n);
    if (!rc) rc = big_copy(&r->d, &a->d);
    r->k = a->k;
    r->neg = a->neg;
    return rc;
}

/* t = the value c >= 0 of a format, as sqrt(c**2) */
static int rv_of(rv *t, const value *c) {
    t->kind = c->kind != VALUE_FINITE ? RV_INF : c->v.m.n ? RV_ROOT : RV_ZERO;
    if (t->kind != RV_ROOT) return 0;
    int rc = big_mul(&t->r.n, &c->v.m, &c->v.m);
    t->r.n.neg = 0;
    t->r.k = c->v.e;
    t->r.neg = 0;
    return rc ? rc : big_set_word(&t->r.d, 1, 0);
}

/* r = a b, by IEEE 754's rules: a zero times an infinity is NaN. r may be a. */
static int rv_mul(rv *r, const rv *a, const rv *b) {
    if (a->kind != RV_ROOT || b->kind != RV_ROOT) {
        int zero = a->kind == RV_ZERO || b->kind == RV_ZERO, inf = a->kind == RV_INF || b->kind == RV_INF;
        r->kind = a->kind == RV_NAN || b->kind == RV_NAN || (zero && inf) ? RV_NAN : zero ? RV_ZERO : RV_INF;
        return 0;
    }
    int rc = big_mul(&r->r.n, &a->r.n, &b->r.n);
    if (!rc) rc = big_mul(&r->r.d, &a->r.d, &b->r.d);
    r->r.k = a->r.k + b->r.k;
    r->r.neg = 0;
    r->kind = RV_ROOT;
    return rc;
}

/* r = 1 / a */
static int rv_inv(rv *r, const rv *a) {
    r->kind = a->kind == RV_ROOT || a->kind == RV_NAN ? a->kind : a->kind == RV_ZERO ? RV_INF : RV_ZERO;
    if (a->kind != RV_ROOT) return 0;
    int rc = big_copy(&r->r.n, &a->r.d);
    if (!rc) rc = big_copy(&r->r.d, &a->r.n);
    r->r.k = -a->r.k;
    r->r.neg = 0;
    return rc;
}

/* The sign of t - c for a root t and a finite value c >= 0 of a format. */
static int rv_cmp(int *sign, const root *t, const dyad *c, bigint *num, bigint *den) {
    bigint mag = big_magnitude(&c->m);
    int rc = big_shl(num, &mag, c->e > 0 ? c->e : 0);
    if (!rc && !(rc = big_set_word(den, 1, 0))) rc = big_shl(den, den, c->e < 0 ? -c->e : 0);
    return rc ? rc : root_cmp(sign, t, num, den);
}

/* Whether the root t is below the format's smallest normal number: the values a flush to zero may make zero,
   whether the flush is tested before the rounding or after it (a rounded subnormal value is below it too). */
static int root_tiny(int *tiny, const root *t, const floatfmt *f, bigint *num, bigint *den) {
    int sign, rc = big_set_word(num, 1, 0);
    if (!rc && !(rc = big_shl(num, num, f->emin > 0 ? f->emin : 0)) && !(rc = big_set_word(den, 1, 0)) &&
        !(rc = big_shl(den, den, f->emin < 0 ? -f->emin : 0)))
        rc = root_cmp(&sign, t, num, den);
    *tiny = !rc && sign < 0;
    return rc;
}

/* The workspace of the bounds. */
typedef struct {
    candidates c;
    root v;
    dyad pt;
    value lowest, highest, t;
    bigint num, den, bits;
    rv q[2], h[2], a, b; /* rsqrt's ends and chains */
} work;

static work *work_new(void) {
    work *k = malloc(sizeof *k);
    if (!k) return NULL;
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_init(&k->c.nums[i]);
        big_init(&k->c.dens[i]);
    }
    root_init(&k->v);
    dyad_init(&k->pt);
    dyad_init(&k->lowest.v);
    dyad_init(&k->highest.v);
    dyad_init(&k->t.v);
    big_init(&k->num);
    big_init(&k->den);
    big_init(&k->bits);
    rv *all[] = {&k->q[0], &k->q[1], &k->h[0], &k->h[1], &k->a, &k->b};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) root_init(&all[i]->r);
    return k;
}

static void work_free(work *k) {
    if (!k) return;
    for (int i = 0; i < QUOTIENT_CANDIDATES; i++) {
        big_free(&k->c.nums[i]);
        big_free(&k->c.dens[i]);
    }
    root_free(&k->v);
    dyad_free(&k->pt);
    dyad_free(&k->lowest.v);
    dyad_free(&k->highest.v);
    dyad_free(&k->t.v);
    big_free(&k->num);
    big_free(&k->den);
    big_free(&k->bits);
    rv *all[] = {&k->q[0], &k->q[1], &k->h[0], &k->h[1], &k->a, &k->b};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) root_free(&all[i]->r);
    free(k);
}

/* t = lo(t) or, with high, hi(t) (proofs/rsqrt.md): the least or greatest of t and its rounding
   to the compute format to nearest with either tie rule; with flush the least is a zero where t
   is below the smallest normal number. A rounding past the largest value makes the greatest an infinity. */
static int rv_step(rv *t, int high, const floatfmt *compute, int flush, int64_t p, work *k) {
    if (t->kind != RV_ROOT) return 0;
    int exact, sign, tiny = 0, rc = root_point(&k->pt, &exact, &t->r, p);
    if (!rc && !high && flush) rc = root_tiny(&tiny, &t->r, compute, &k->num, &k->den);
    /* ties to even gives at most what ties away gives, so the least is the first and the greatest the second */
    if (!rc) rc = encode_dyad(&k->bits, compute, &k->pt, high ? ROUND_NEAREST_AWAY : ROUND_NEAREST_EVEN, OVERFLOW_NAN);
    if (!rc) rc = quotient_decode_value(&k->t, compute, &k->bits);
    if (rc) return rc;
    if (k->t.kind != VALUE_FINITE) {
        t->kind = RV_INF;
        return 0;
    }
    if (!k->t.v.m.n || tiny) {
        if (!high) t->kind = RV_ZERO;
        return 0; /* the greatest stays t: the rounded value is below it */
    }
    if ((rc = rv_cmp(&sign, &t->r, &k->t.v, &k->num, &k->den))) return rc;
    return (high ? sign < 0 : sign > 0) ? rv_of(t, &k->t) : 0;
}

/* c gains a model value with the sign given: its point, a zero, or an infinity (NaN in a compute
   format without one). */
static int add_rv(candidates *c, const rv *t, int neg, const floatfmt *compute, int64_t p, work *k) {
    if (t->kind == RV_NAN) return add_special(c, VALUE_NAN, 0, &k->num, &k->den);
    if (t->kind == RV_ZERO) return add_special(c, VALUE_FINITE, neg, &k->num, &k->den);
    if (t->kind == RV_INF) return add_special(c, compute->special == SPECIAL_IEEE ? VALUE_INFINITE : VALUE_NAN, neg, &k->num, &k->den);
    int exact, rc = root_point(&k->pt, &exact, &t->r, p);
    return rc ? rc : add_dyad(c, &k->pt, neg, &k->num, &k->den);
}

/* The library function's values of one reading x (proofs/sqrt.md, The model), for the function
   the op's model rounds first: the square root (ROOT_SQRT and ROOT_RSQRT) or the reciprocal
   square root (ROOT_RSQRT_DIRECT). k->lowest and k->highest, k->v the exact value and k->pt its
   point, and *kind the forward's special value's kind (with *zero and *neg) where x has no root
   to compute. *over as library_values gives it. */
static int reading_values(work *k, int *kind, int *zero, int *neg, int *over, const value *x, int op, const floatfmt *compute, const floatfmt *out,
                          int64_t ulps_num, int64_t ulps_den) {
    int exact, rc;
    *over = 0;
    *kind = root_special(zero, neg, x, op);
    if (*kind != VALUE_FINITE || *zero) return 0;
    int64_t p = (compute->man_bits > out->man_bits ? compute->man_bits : out->man_bits) + 1;
    if ((rc = forward_of(&k->v, &x->v, op == ROOT_RSQRT ? ROOT_SQRT : op)) || (rc = root_point(&k->pt, &exact, &k->v, p))) return rc;
    return library_values(&k->lowest, &k->highest, over, &k->v, &k->pt, exact, compute, ulps_num, ulps_den);
}

/* Whether with flush the library function's value may be a zero, after reading_values: its exact value k->v, or
   its lowest value, is below the smallest normal number. */
static int library_flushed(int *flushed, work *k, const floatfmt *compute) {
    int rc = root_tiny(flushed, &k->v, compute, &k->num, &k->den);
    if (!rc && k->lowest.kind == VALUE_FINITE && k->lowest.v.m.n && top_bit(&k->lowest.v) < compute->emin) *flushed = 1;
    return rc;
}

/* rsqrt's two ends before its final rounding for a reading x > 0 (proofs/rsqrt.md, The model and
   rsqrt_direct), after reading_values: k->q[0] the least and k->q[1] the greatest. *any where
   nothing bounds the result (a library value that is zero, negative or not finite), and
   *root_zero where with flush the square root may be a zero, whose reciprocal is an infinity. */
static int rsqrt_ends(work *k, int *any, int *root_zero, int op, int over, const floatfmt *compute, int flush, int64_t p) {
    int sign, flushed = 0, rc;
    *root_zero = 0;
    *any = k->lowest.kind != VALUE_FINITE || k->highest.kind != VALUE_FINITE || dyad_sign(&k->lowest.v) <= 0 || (over && op == ROOT_RSQRT);
    if (*any) return 0;
    if (flush && (rc = library_flushed(&flushed, k, compute))) return rc;
    /* the function's least and greatest value, the exact one included (its rounding left out) */
    for (int side = 0; side < 2; side++) {
        const value *c = side ? &k->highest : &k->lowest;
        rv *end = op == ROOT_RSQRT ? &k->h[side] : &k->q[side];
        if ((rc = rv_cmp(&sign, &k->v, &c->v, &k->num, &k->den))) return rc;
        if (side ? sign > 0 : sign < 0) {
            end->kind = RV_ROOT;
            rc = root_copy(&end->r, &k->v);
        } else {
            rc = rv_of(end, c);
        }
        if (rc) return rc;
    }
    if (op == ROOT_RSQRT) {
        /* Q_lo = lo(1 / r_hi) and Q_hi = hi(1 / r_lo) */
        *root_zero = flushed;
        if ((rc = rv_inv(&k->q[0], &k->h[1])) || (rc = rv_step(&k->q[0], 0, compute, flush, p, k)) || (rc = rv_inv(&k->q[1], &k->h[0]))) return rc;
        return rv_step(&k->q[1], 1, compute, flush, p, k);
    }
    if (over) k->q[1].kind = RV_INF;
    if (flushed) k->q[0].kind = RV_ZERO;
    return 0;
}

/* Lemma 1 for the library function and for one correct rounding, in the compute format. */
static int boundaries(round_bound *lib, round_bound *half, const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den) {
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
static int lean_or_left(ivl *x, const round_bound *b, int64_t w, int *unb) {
    ivl kept;
    ivl_init(&kept);
    int rc = ivl_copy(&kept, x);
    if (!rc) rc = lean_ivl(x, b, w, unb);
    if (!rc && dyad_cmp(&kept.lo, &x->lo) < 0) rc = dyad_copy(&x->lo, &kept.lo);
    if (!rc && dyad_cmp(&kept.hi, &x->hi) > 0) rc = dyad_copy(&x->hi, &kept.hi);
    ivl_free(&kept);
    return rc;
}

/* The interval of the forward before its final rounding over x in [x - r, x + r]
   (proofs/sqrt.md and proofs/rsqrt.md, Uncertain inputs). sqrt: the library square root over the
   interval clipped to [0, inf), with *negative where the input may be below 0 and *none where it
   is below 0 throughout or the root may overflow. rsqrt: *none where the input may be zero or
   negative; else the square root's interval, its reciprocal, and the roundings the op makes. */
static int root_range(ivl *q, int *negative, int *none, int op, const dyad *x, const dyad *r, const round_bound *held, const round_bound *lib,
                      const round_bound *half, int64_t w) {
    ivl xi, one;
    ivl_init(&xi);
    ivl_init(&one);
    dyad minus;
    dyad_init(&minus);
    int unb = 0, rc = dyad_neg(&minus, r);
    if (!rc) rc = dyad_add_exact(&xi.lo, x, &minus);
    if (!rc) rc = dyad_add_exact(&xi.hi, x, r);
    if (!rc && held) rc = lean_or_left(&xi, held, w, &unb);
    *negative = dyad_sign(&xi.lo) < 0;
    *none = unb || dyad_sign(&xi.hi) < 0 || (op != ROOT_SQRT && dyad_sign(&xi.lo) <= 0);
    if (!rc && !*none) {
        if (*negative) rc = dyad_set_si(&xi.lo, 0, 0);
        if (!rc) rc = dyad_sqrt(&q->lo, &xi.lo, w, 0);
        if (!rc) rc = dyad_sqrt(&q->hi, &xi.hi, w, 1);
        if (!rc && op != ROOT_RSQRT_DIRECT) rc = lean_or_left(q, lib, w, &unb);
        /* a library value below zero is not a square root's */
        if (!rc && !unb && dyad_sign(&q->lo) < 0) rc = dyad_set_si(&q->lo, 0, 0);
        if (!rc && !unb && op != ROOT_SQRT) {
            if (dyad_sign(&q->lo) <= 0) {
                unb = 1;
            } else if (!(rc = dyad_set_si(&one.lo, 1, 0)) && !(rc = dyad_set_si(&one.hi, 1, 0)) && !(rc = ivl_div(q, &one, q, w))) {
                rc = lean_or_left(q, op == ROOT_RSQRT ? half : lib, w, &unb);
            }
        }
        if (unb) *none = 1;
    }
    ivl_free(&xi);
    ivl_free(&one);
    dyad_free(&minus);
    return rc;
}

/* An operand's radius (f64, or none) and marks at element i: *unbounded where nothing bounds the
   stored value, *possible the non-finite values it may be. */
static int stored(value *rad, int *unbounded, int *possible, const value *x, const unsigned char *radii, int radii_big, const unsigned char *marks,
                  size_t i, const partfmt *f64p, int64_t emin, int flush) {
    rad->kind = VALUE_FINITE;
    rad->neg = 0;
    int rc = dyad_set_si(&rad->v, 0, 0);
    if (!rc && radii && !(rc = part_read(rad, f64p, radii, i, radii_big))) rc = part_radius(rad, x, flush ? &emin : NULL);
    *possible = marks ? marks[i] : 0;
    *unbounded = rad->kind != VALUE_FINITE || (*possible & FLAG_ANY);
    return rc;
}

/* A square root's output is never below zero: where the final rounding's widening put the lowest
   output there, it is 0, and the tolerance is measured again from the reference to the two ends. */
static int clip_at_zero(bigint *tol, bigint *low, const bigint *high, const bigint *ref, const floatfmt *out, const floatfmt *f64) {
    value lo, hi, r;
    dyad gap;
    dyad_init(&lo.v);
    dyad_init(&hi.v);
    dyad_init(&r.v);
    dyad_init(&gap);
    int rc = quotient_decode_value(&lo, out, low);
    if (!rc && lo.kind == VALUE_FINITE && lo.v.m.neg && !(rc = quotient_decode_value(&hi, out, high)) && !(rc = quotient_decode_value(&r, out, ref)) &&
        hi.kind == VALUE_FINITE && r.kind == VALUE_FINITE && !(rc = floatfmt_special(low, out, ENCODING_ZERO, 0)) &&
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

/* The flags a non-finite reference adds, and its NaN tolerance. */
static int own_value(bigint *tol, int *found, const value *ref, const floatfmt *f64) {
    if (ref->kind == VALUE_FINITE) return 0;
    *found |= ref->kind == VALUE_NAN ? FLAG_NAN : ref->neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
    return floatfmt_special(tol, f64, ENCODING_NAN, 0);
}

/* The forward's bounds of elements i0 .. i1 - 1 (proofs/sqrt.md, proofs/rsqrt.md): per element the
   tolerance (f64's encoding), the lowest and highest finite output and the flags. rx holds the
   input's radii (f64) or is NULL, mx its marks or NULL; held is the format an integer input is
   converted to first, or NULL; refs holds the reference's encodings. */
int root_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int op, const partfmt *px,
                const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                const floatfmt *compute, const floatfmt *held, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out,
                const floatfmt *f64, size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w) {
    work *k = work_new();
    if (!k) return EXACTREF_NOMEM;
    value vx, rad, ref_value, reads[3];
    value *vals[] = {&vx, &rad, &ref_value, &reads[0], &reads[1], &reads[2]};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    bigint ref, tol, low, high, zero_ref;
    bigint *bigs[] = {&ref, &tol, &low, &high, &zero_ref};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    ivl q;
    ivl_init(&q);
    round_bound lib, half, hb;
    lean_init(&lib);
    lean_init(&half);
    lean_init(&hb);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    int64_t p = (compute->man_bits > out->man_bits ? compute->man_bits : out->man_bits) + 1;
    int rc = held ? boundaries(&hb, &half, held, 0, 1, 2) : 0;
    if (!rc) rc = boundaries(&lib, &half, compute, flush, ulps_num, ulps_den);
    if (!rc) rc = floatfmt_special(&zero_ref, out, ENCODING_ZERO, 0);
    const floatfmt *held_x = px->is_int ? held : NULL;
    int inf_kind = compute->special == SPECIAL_IEEE ? VALUE_INFINITE : VALUE_NAN;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t at = i - i0;
        int found = 0, unbounded, possible;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = quotient_decode_value(&ref_value, out, &ref)) || (rc = stored(&rad, &unbounded, &possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, compute->emin), flush)))
            break;
        int uncertain = !unbounded && (rad.v.m.n || possible);
        /* rsqrt turns a stored infinity into a zero, so a stored value that may not be finite bounds nothing there */
        if (unbounded || (uncertain && (vx.kind != VALUE_FINITE || (possible && op != ROOT_SQRT)))) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (uncertain) {
            /* sqrt: a stored +inf gives +inf, and a stored -inf or NaN gives NaN */
            int negative, none, may = (possible & FLAG_PLUS_INF) | (possible & (FLAG_MINUS_INF | FLAG_NAN) ? FLAG_NAN : 0);
            if ((rc = root_range(&q, &negative, &none, op, &vx.v, &rad.v, held_x ? &hb : NULL, &lib, &half, w))) break;
            if (negative) may |= FLAG_NAN;
            int below = op == ROOT_SQRT && dyad_sign(&vx.v) < 0;
            rc = none ? final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, below ? may | FLAG_NAN : FLAG_ANY)
                      : final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, may);
            if (!rc && !none) rc = clip_at_zero(&tol, &low, &high, &ref, out, f64);
        } else {
            int count, any = 0;
            k->c.n = 0;
            if ((rc = quotient_operand_readings(reads, &count, &vx, held_x, part_flush_emin(px, compute->emin), flush))) break;
            for (int s = 0; !rc && !any && s < count; s++) {
                int kind, zero, neg, over, root_zero;
                if ((rc = reading_values(k, &kind, &zero, &neg, &over, &reads[s], op, compute, out, ulps_num, ulps_den))) break;
                if (kind != VALUE_FINITE || zero) {
                    rc = add_special(&k->c, kind, neg, &k->num, &k->den);
                    continue;
                }
                if (op != ROOT_SQRT) {
                    /* rsqrt: the two ends before the final rounding */
                    if ((rc = rsqrt_ends(k, &any, &root_zero, op, over, compute, flush, p)) || any) break;
                    if ((rc = add_rv(&k->c, &k->q[0], 0, compute, p, k)) || (rc = add_rv(&k->c, &k->q[1], 0, compute, p, k))) break;
                    if (root_zero) rc = add_special(&k->c, inf_kind, 0, &k->num, &k->den);
                    continue;
                }
                /* sqrt: the root itself (the rounding left out), and the library's lowest and highest values */
                if ((rc = add_dyad(&k->c, &k->pt, 0, &k->num, &k->den))) break;
                for (int e = 0; !rc && e < 2; e++) {
                    const value *end = e ? &k->highest : &k->lowest;
                    if (end->kind != VALUE_FINITE) {
                        over = 1;
                    } else if (dyad_sign(&end->v) >= 0) {
                        rc = add_dyad(&k->c, &end->v, 0, &k->num, &k->den);
                    } else {
                        rc = add_special(&k->c, VALUE_FINITE, 0, &k->num, &k->den);
                    }
                }
                if (!rc && flush) {
                    /* a root below the smallest normal number, or a library value that is, may be a zero */
                    int flushed;
                    if (!(rc = library_flushed(&flushed, k, compute)) && flushed) rc = add_special(&k->c, VALUE_FINITE, 0, &k->num, &k->den);
                }
                if (!rc && over) rc = add_special(&k->c, inf_kind, 0, &k->num, &k->den);
            }
            if (rc) break;
            if (any) {
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
            } else {
                rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, k->c.n, k->c.kinds, k->c.negs, k->c.nums, k->c.dens,
                                      ref_value.kind == VALUE_FINITE ? &ref : &zero_ref);
                if (!rc) rc = own_value(&tol, &found, &ref_value, f64);
            }
        }
        if (rc) break;
        bytes_store(tols + at * 8, 8, &tol);
        bytes_store(lows + at * size, size, &low);
        bytes_store(highs + at * size, size, &high);
        flags[at] = (unsigned char)found;
    }
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    ivl_free(&q);
    lean_free(&lib);
    lean_free(&half);
    lean_free(&hb);
    work_free(k);
    return rc;
}

/* x read as the normal answer reads it: an integer converted to the format held, and with flush
   a value below its read threshold (part_flush_emin) read as a zero of its sign. */
static int normal_reading(value *x, const partfmt *px, const floatfmt *held, const floatfmt *compute, int flush, bigint *bits) {
    int rc = 0;
    if (held && px->is_int && x->v.m.n && !(rc = encode_dyad(bits, held, &x->v, ROUND_NEAREST_EVEN, OVERFLOW_NAN))) rc = quotient_decode_value(x, held, bits);
    if (!rc) rc = value_flush(x, flush, part_flush_emin(px, compute->emin));
    return rc;
}

/* r = the special value of the kind and sign given, in the compute format */
static int normal_special(value *r, int kind, int neg, const floatfmt *compute, bigint *bits) {
    bigint none;
    big_init(&none);
    int rc = floatfmt_encode(bits, compute, kind, neg, &none, 0, ROUND_NEAREST_EVEN, OVERFLOW_NAN);
    if (!rc) rc = quotient_decode_value(r, compute, bits);
    big_free(&none);
    return rc;
}

/* r = x rounded to the compute format to nearest even, with flush a subnormal result a zero */
static int normal_round(value *r, const dyad *x, const floatfmt *compute, int flush, bigint *bits) {
    int rc = encode_dyad(bits, compute, x, ROUND_NEAREST_EVEN, OVERFLOW_NAN);
    if (!rc) rc = quotient_decode_value(r, compute, bits);
    /* R3: the value before the rounding is below 2**emin */
    if (!rc && flush && r->kind == VALUE_FINITE && r->v.m.n && x->m.n && flush_below(top_bit(x), compute->emin)) rc = dyad_set_si(&r->v, 0, 0);
    return rc;
}

/* r = fl(sqrt(x)) in the compute format, to nearest even. */
static int normal_root(value *r, const value *x, const floatfmt *compute, int flush, root *v, dyad *pt, bigint *bits) {
    int zero, neg, exact, kind = root_special(&zero, &neg, x, ROOT_SQRT), rc;
    if (kind != VALUE_FINITE || zero) return normal_special(r, kind, neg, compute, bits);
    if ((rc = root_of(v, &x->v)) || (rc = root_point(pt, &exact, v, compute->man_bits + 1))) return rc;
    return normal_round(r, pt, compute, flush, bits);
}

/* r = fl(a / b) in the compute format by IEEE 754's rules, to nearest even. */
static int normal_quotient(value *r, const value *a, const value *b, const floatfmt *compute, int flush, bigint *num, bigint *den, bigint *bits) {
    int kind, neg, rc = exact_quotient(&kind, &neg, num, den, a, b);
    if (!rc) rc = encode_quotient(bits, compute, kind, neg, num, den, ROUND_NEAREST_EVEN, OVERFLOW_NAN);
    if (!rc) rc = quotient_decode_value(r, compute, bits);
    if (!rc && flush && r->kind == VALUE_FINITE && r->v.m.n) {
        int below; /* R3: the exact quotient is below 2**emin */
        if (!(rc = ratio_flush_below(&below, num, den, compute->emin)) && below) rc = dyad_set_si(&r->v, 0, 0);
    }
    return rc;
}

/* r = fl(a b) in the compute format by IEEE 754's rules, to nearest even; r is neither a nor b. */
static int normal_product(value *r, const value *a, const value *b, const floatfmt *compute, int flush, bigint *bits) {
    int a_zero = a->kind == VALUE_FINITE && !a->v.m.n, b_zero = b->kind == VALUE_FINITE && !b->v.m.n, neg = a->neg != b->neg, rc;
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN || ((a->kind == VALUE_INFINITE || b->kind == VALUE_INFINITE) && (a_zero || b_zero)))
        return normal_special(r, VALUE_NAN, 0, compute, bits);
    if (a->kind == VALUE_INFINITE || b->kind == VALUE_INFINITE) return normal_special(r, VALUE_INFINITE, neg, compute, bits);
    if (a_zero || b_zero) return normal_special(r, VALUE_FINITE, neg, compute, bits);
    dyad t;
    dyad_init(&t);
    if (!(rc = dyad_mul_exact(&t, &a->v, &b->v))) rc = normal_round(r, &t, compute, flush, bits);
    if (!rc && r->kind == VALUE_FINITE && !r->v.m.n) r->neg = neg;
    dyad_free(&t);
    return rc;
}

/* The forward's normal answer in the compute format: fl(sqrt(x)), or fl(1 / fl(sqrt(x))). */
static int normal_forward(value *r, const value *x, int op, const floatfmt *compute, int flush, root *v, dyad *pt, value *t, bigint *num, bigint *den,
                          bigint *bits) {
    if (op == ROOT_SQRT) return normal_root(r, x, compute, flush, v, pt, bits);
    value one;
    dyad_init(&one.v);
    one.kind = VALUE_FINITE;
    one.neg = 0;
    int rc = dyad_set_si(&one.v, 1, 0);
    if (!rc) rc = normal_root(t, x, compute, flush, v, pt, bits);
    if (!rc) rc = normal_quotient(r, &one, t, compute, flush, num, den, bits);
    dyad_free(&one.v);
    return rc;
}

/* The forward's normal answer of elements i0 .. i1 - 1 (proofs/sqrt.md and proofs/rsqrt.md, The
   normal answer). */
int root_normal(unsigned char *enc, int op, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute,
                const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd, int ovf) {
    value vx, r, t;
    root v;
    dyad pt;
    bigint bits, num, den;
    dyad_init(&vx.v);
    dyad_init(&r.v);
    dyad_init(&t.v);
    root_init(&v);
    dyad_init(&pt);
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = normal_reading(&vx, px, held, compute, flush, &bits)) ||
            (rc = normal_forward(&r, &vx, op, compute, flush, &v, &pt, &t, &num, &den, &bits)))
            break;
        if ((rc = value_flush(&r, flush, flush_emin(out, compute->emin)))) break; /* R3: the last rounding's flush */
        bigint mag = big_magnitude(&r.v.m);
        if ((rc = floatfmt_encode(&bits, out, r.kind, r.neg, &mag, r.v.e, rnd, ovf))) break;
        bytes_store(enc + (i - i0) * size, size, &bits);
    }
    dyad_free(&vx.v);
    dyad_free(&r.v);
    dyad_free(&t.v);
    root_free(&v);
    dyad_free(&pt);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    return rc;
}

/* The backward's value where the forward's result R is special or zero, or g is (the proofs' The
   backward, Special values), by IEEE 754's rules: sqrt's g / (2 R), or rsqrt's (-0.5 g) R**3. R is
   of the kind, zero flag and sign given. Returns 0 where the gradient is a root to compute, else 1
   with its kind in *out (a finite one is a zero) and its sign in *neg. */
static int gradient_is_special(int *out, int *neg, const value *g, int kind, int zero, int root_neg, int op) {
    int g_zero = g->kind == VALUE_FINITE && !g->v.m.n, plain = kind == VALUE_FINITE && !zero;
    if (plain && g->kind == VALUE_FINITE && !g_zero) return 0;
    if (g->kind == VALUE_NAN || kind == VALUE_NAN) {
        *out = VALUE_NAN;
    } else if (op == ROOT_SQRT) {
        /* g / (2 R) */
        *neg = g->neg != root_neg;
        *out = zero ? (g_zero ? VALUE_NAN : VALUE_INFINITE) : kind == VALUE_INFINITE ? (g->kind == VALUE_INFINITE ? VALUE_NAN : VALUE_FINITE) : g->kind;
    } else {
        /* (-0.5 g) R**3: R**3 has R's sign */
        *neg = (g->neg == 0) != (root_neg != 0);
        *out = kind == VALUE_INFINITE ? (g_zero ? VALUE_NAN : VALUE_INFINITE) : zero ? (g->kind == VALUE_INFINITE ? VALUE_NAN : VALUE_FINITE) : g->kind;
    }
    return 1;
}

/* The backward's reference of elements i0 .. i1 - 1, rounded once. */
int root_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int op, const partfmt *pg, const unsigned char *g,
                            int g_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size,
                            int rnd, int ovf) {
    value vg, vx;
    root v;
    dyad pt;
    bigint bits;
    dyad_init(&vg.v);
    dyad_init(&vx.v);
    root_init(&v);
    dyad_init(&pt);
    big_init(&bits);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        int zero, root_neg, kind, neg = 0, out_kind = VALUE_FINITE, special;
        if ((rc = part_read(&vg, pg, g, i, g_big)) || (rc = part_read(&vx, px, x, i, x_big))) break;
        kind = root_special(&zero, &root_neg, &vx, op);
        special = gradient_is_special(&out_kind, &neg, &vg, kind, zero, root_neg, op);
        if (!special && (rc = root_gradient(&v, &vg.v, &vx.v, op))) break;
        rc = store_root(enc, flags, mids, i - i0, out, size, rnd, ovf, out_kind, special, neg, &v, &pt, &bits);
    }
    dyad_free(&vg.v);
    dyad_free(&vx.v);
    root_free(&v);
    dyad_free(&pt);
    big_free(&bits);
    return rc;
}

/* c gains g / (2 R) for a finite R > 0 of the compute format and a finite g != 0: the exact
   quotient and its roundings to the compute format. */
static int add_quotients(candidates *c, const value *g, const dyad *R, const floatfmt *compute, int flush, bigint *num, bigint *den) {
    value twice;
    twice.kind = VALUE_FINITE;
    twice.neg = 0;
    twice.v = *R; /* a read-only view, with the exponent one higher */
    twice.v.e += 1;
    int kind, neg, rc = exact_quotient(&kind, &neg, num, den, g, &twice);
    if (!rc) rc = quotient_add_candidate(c, kind, neg, num, den);
    return rc ? rc : quotient_add_rounded(c, compute, neg, num, den, flush);
}

/* H = fl(-0.5 g)'s least (side 0) or greatest (side 1) magnitude in k->b, for a g that is not NaN. */
static int half_step(work *k, const value *g, int side, const floatfmt *compute, int flush, int64_t p) {
    value half;
    half.kind = g->kind;
    half.neg = 0;
    half.v = g->v; /* a read-only view of |g| / 2 */
    half.v.m.neg = 0;
    if (g->kind == VALUE_FINITE && g->v.m.n) half.v.e -= 1;
    int rc = rv_of(&k->b, &half);
    return rc ? rc : rv_step(&k->b, side, compute, flush, p, k);
}

/* rsqrt's backward for one pair of readings, after rsqrt_ends (proofs/rsqrt.md, The backward), for a
   g that is not NaN: c gains the two chains' ends, |D| = step(|H| step(step(Q Q) Q)) with every
   step at its least or at its greatest, with the sign opposite to g's, and the NaN of a zero times
   an infinity where H may be one and the cube the other. root_zero: with flush the square root may
   be a zero, so the result and its cube an infinity. */
static int add_chains(work *k, const value *g, int root_zero, const floatfmt *compute, int flush, int64_t p) {
    int h_kind[2], cube_kind[2], rc = 0;
    for (int side = 0; !rc && side < 2; side++) {
        const rv *Q = &k->q[side];
        if ((rc = half_step(k, g, side, compute, flush, p)) || (rc = rv_mul(&k->a, Q, Q)) || (rc = rv_step(&k->a, side, compute, flush, p, k)) ||
            (rc = rv_mul(&k->a, &k->a, Q)) || (rc = rv_step(&k->a, side, compute, flush, p, k)))
            break;
        h_kind[side] = k->b.kind;
        cube_kind[side] = k->a.kind;
        if ((rc = rv_mul(&k->a, &k->a, &k->b)) || (rc = rv_step(&k->a, side, compute, flush, p, k))) break;
        rc = add_rv(&k->c, &k->a, !g->neg, compute, p, k);
    }
    if (rc) return rc;
    /* the least H with the greatest cube, and the greatest H with the least cube */
    if ((h_kind[0] == RV_ZERO && (cube_kind[1] == RV_INF || root_zero)) || (h_kind[1] == RV_INF && cube_kind[0] == RV_ZERO))
        rc = add_special(&k->c, VALUE_NAN, 0, &k->num, &k->den);
    if (!rc && root_zero && h_kind[1] != RV_ZERO)
        rc = add_special(&k->c, compute->special == SPECIAL_IEEE ? VALUE_INFINITE : VALUE_NAN, !g->neg, &k->num, &k->den);
    return rc;
}

/* The backward's bounds of elements i0 .. i1 - 1 (the proofs' The backward). */
int root_backward_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int op, const partfmt *pg,
                         const unsigned char *g, int g_big, const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rg,
                         int rg_big, const unsigned char *rx, int rx_big, const unsigned char *mg, const unsigned char *mx, size_t i0, size_t i1,
                         const floatfmt *compute, int flush, int64_t ulps_num, int64_t ulps_den, const floatfmt *out, const floatfmt *f64,
                         size_t size, int rnd, int ovf, const unsigned char *refs, int64_t w) {
    work *k = work_new();
    if (!k) return EXACTREF_NOMEM;
    value vg, vx, radg, radx, ref_value, readg[3], readx[3];
    value *vals[] = {&vg, &vx, &radg, &radx, &ref_value, &readg[0], &readg[1], &readg[2], &readx[0], &readx[1], &readx[2]};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    bigint ref, tol, low, high, zero_ref;
    bigint *bigs[] = {&ref, &tol, &low, &high, &zero_ref};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    root gv;
    root_init(&gv);
    dyad gpt, minus;
    dyad_init(&gpt);
    dyad_init(&minus);
    ivl q, gi, t;
    ivl_init(&q);
    ivl_init(&gi);
    ivl_init(&t);
    round_bound lib, half;
    lean_init(&lib);
    lean_init(&half);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    int64_t p = (compute->man_bits > out->man_bits ? compute->man_bits : out->man_bits) + 1;
    int rc = boundaries(&lib, &half, compute, flush, ulps_num, ulps_den);
    if (!rc) rc = floatfmt_special(&zero_ref, out, ENCODING_ZERO, 0);
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t at = i - i0;
        int found = 0, ug, ux, pg_flags, px_flags;
        if ((rc = part_read(&vg, pg, g, i, g_big)) || (rc = part_read(&vx, px, x, i, x_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = quotient_decode_value(&ref_value, out, &ref)) || (rc = stored(&radg, &ug, &pg_flags, &vg, rg, rg_big, mg, i, &f64p, part_flush_emin(pg, compute->emin), flush)) ||
            (rc = stored(&radx, &ux, &px_flags, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, compute->emin), flush)))
            break;
        int uncertain = radg.v.m.n || radx.v.m.n;
        if (ug || ux || pg_flags || px_flags || (uncertain && (vg.kind != VALUE_FINITE || vx.kind != VALUE_FINITE))) {
            /* a stored value that may be anything, or not finite: a later step can make it finite again, so no bound */
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (uncertain) {
            int negative, none, unb = 0;
            if ((rc = root_range(&q, &negative, &none, op, &vx.v, &radx.v, NULL, &lib, &half, w))) break;
            none = none || negative || dyad_sign(&q.lo) <= 0;
            if (!none && ((rc = dyad_neg(&minus, &radg.v)) || (rc = dyad_add_exact(&gi.lo, &vg.v, &minus)) || (rc = dyad_add_exact(&gi.hi, &vg.v, &radg.v))))
                break;
            if (!none && op == ROOT_SQRT) {
                /* g / (2 R): the divisor doubled exactly, the quotient's ends, then its rounding */
                q.lo.e += 1;
                q.hi.e += 1;
                if ((rc = ivl_div(&q, &gi, &q, w)) || (rc = lean_or_left(&q, &half, w, &unb))) break;
            } else if (!none) {
                /* (-0.5 g) R**3: H = -g / 2 rounded, the cube as two rounded products, then the last product */
                if ((rc = dyad_neg(&t.lo, &gi.hi)) || (rc = dyad_neg(&t.hi, &gi.lo)) || (rc = ivl_copy(&gi, &t))) break;
                if (gi.lo.m.n) gi.lo.e -= 1;
                if (gi.hi.m.n) gi.hi.e -= 1;
                if ((rc = lean_or_left(&gi, &half, w, &unb)) || (rc = ivl_mul(&t, &q, &q, w)) || (rc = lean_or_left(&t, &half, w, &unb)) ||
                    (rc = ivl_mul(&t, &t, &q, w)) || (rc = lean_or_left(&t, &half, w, &unb)) || (rc = ivl_mul(&q, &gi, &t, w)) ||
                    (rc = lean_or_left(&q, &half, w, &unb)))
                    break;
            }
            rc = none || unb ? final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY)
                             : final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, 0);
        } else {
            int ng, nx, any = 0;
            k->c.n = 0;
            if ((rc = quotient_operand_readings(readg, &ng, &vg, NULL, part_flush_emin(pg, compute->emin), flush)) ||
                (rc = quotient_operand_readings(readx, &nx, &vx, NULL, part_flush_emin(px, compute->emin), flush)))
                break;
            for (int a = 0; !rc && !any && a < ng; a++) {
                for (int b = 0; !rc && !any && b < nx; b++) {
                    int kind, zero, root_neg, over, out_kind, neg, exact, root_zero;
                    if ((rc = reading_values(k, &kind, &zero, &root_neg, &over, &readx[b], op, compute, out, ulps_num, ulps_den))) break;
                    int plain = kind == VALUE_FINITE && !zero;
                    if (op != ROOT_SQRT && plain && readg[a].kind != VALUE_NAN) {
                        /* every g, a zero and an infinity too: the model's steps can turn them into NaN */
                        if ((rc = rsqrt_ends(k, &any, &root_zero, op, over, compute, flush, p)) || any) break;
                        rc = add_chains(k, &readg[a], root_zero, compute, flush, p);
                        continue;
                    }
                    if (gradient_is_special(&out_kind, &neg, &readg[a], kind, zero, root_neg, op)) {
                        if ((rc = add_special(&k->c, out_kind, neg, &k->num, &k->den))) break;
                        if (op != ROOT_SQRT && kind == VALUE_INFINITE && readg[a].kind == VALUE_FINITE && readg[a].v.m.n) {
                            /* an infinite result's cube times an H = fl(-0.5 g) that may be a zero */
                            if ((rc = half_step(k, &readg[a], 0, compute, flush, p))) break;
                            if (k->b.kind == RV_ZERO) rc = add_special(&k->c, VALUE_NAN, 0, &k->num, &k->den);
                        } else if (op == ROOT_SQRT && plain) {
                            /* g a zero or an infinity over a library root that may be a zero (0 / 0) or past the largest value */
                            int flushed = 0;
                            if (over || k->lowest.kind != VALUE_FINITE || k->highest.kind != VALUE_FINITE || dyad_sign(&k->lowest.v) <= 0) {
                                any = 1;
                                break;
                            }
                            if (flush && (rc = library_flushed(&flushed, k, compute))) break;
                            if (flushed && readg[a].kind == VALUE_FINITE) rc = add_special(&k->c, VALUE_NAN, 0, &k->num, &k->den);
                        }
                        continue;
                    }
                    /* sqrt: a library root that may be zero, negative or past the largest value leaves no bound */
                    if (over || k->lowest.kind != VALUE_FINITE || k->highest.kind != VALUE_FINITE || dyad_sign(&k->lowest.v) <= 0) {
                        any = 1;
                        break;
                    }
                    /* the root left unrounded: the reference's value, exact or rounded to the compute format */
                    if ((rc = root_gradient(&gv, &readg[a].v, &readx[b].v, op)) || (rc = root_point(&gpt, &exact, &gv, p)) ||
                        (rc = add_dyad(&k->c, &gpt, 0, &k->num, &k->den)))
                        break;
                    bigint mag = big_magnitude(&k->c.nums[k->c.n - 1]);
                    if ((rc = big_copy(&k->num, &mag)) || (rc = big_copy(&k->den, &k->c.dens[k->c.n - 1])) ||
                        (rc = quotient_add_rounded(&k->c, compute, gpt.m.neg, &k->num, &k->den, flush)))
                        break;
                    /* the library's lowest and highest roots, between which the quotient is monotone */
                    if ((rc = add_quotients(&k->c, &readg[a], &k->lowest.v, compute, flush, &k->num, &k->den)) ||
                        (dyad_cmp(&k->lowest.v, &k->highest.v) && (rc = add_quotients(&k->c, &readg[a], &k->highest.v, compute, flush, &k->num, &k->den))))
                        break;
                    /* with flush, a library root that may be a zero: the table's value at +0 */
                    if (flush) {
                        int flushed;
                        if (!(rc = library_flushed(&flushed, k, compute)) && flushed) rc = add_special(&k->c, VALUE_INFINITE, readg[a].neg, &k->num, &k->den);
                    }
                }
            }
            if (rc) break;
            if (any) {
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
            } else {
                rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, k->c.n, k->c.kinds, k->c.negs, k->c.nums, k->c.dens,
                                      ref_value.kind == VALUE_FINITE ? &ref : &zero_ref);
                if (!rc) rc = own_value(&tol, &found, &ref_value, f64);
            }
        }
        if (rc) break;
        bytes_store(tols + at * 8, 8, &tol);
        bytes_store(lows + at * size, size, &low);
        bytes_store(highs + at * size, size, &high);
        flags[at] = (unsigned char)found;
    }
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    root_free(&gv);
    dyad_free(&gpt);
    dyad_free(&minus);
    ivl_free(&q);
    ivl_free(&gi);
    ivl_free(&t);
    lean_free(&lib);
    lean_free(&half);
    work_free(k);
    return rc;
}

/* The backward's normal answer of elements i0 .. i1 - 1, every step rounded to the compute format
   to nearest even, then the output's rounding: sqrt's fl(g / (2 R)) with R = fl(sqrt(x)), and
   rsqrt's fl(H fl(fl(R R) R)) with H = fl(-0.5 g) and R = fl(1 / fl(sqrt(x))). */
int root_backward_normal(unsigned char *enc, int op, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *px,
                         const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *compute, int flush, const floatfmt *out,
                         size_t size, int rnd, int ovf) {
    value vg, vx, r, d, t, u;
    value *vals[] = {&vg, &vx, &r, &d, &t, &u};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    root v;
    root_init(&v);
    dyad pt;
    dyad_init(&pt);
    bigint bits, num, den;
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        if ((rc = part_read(&vg, pg, g, i, g_big)) || (rc = part_read(&vx, px, x, i, x_big)) ||
            (rc = normal_reading(&vg, pg, NULL, compute, flush, &bits)) || (rc = normal_reading(&vx, px, NULL, compute, flush, &bits)) ||
            (rc = normal_forward(&r, &vx, op, compute, flush, &v, &pt, &t, &num, &den, &bits)))
            break;
        if (op == ROOT_SQRT) {
            /* 2 R is exact unless it overflows, where the quotient is a zero as IEEE gives it for an infinite divisor */
            if (r.kind == VALUE_FINITE && r.v.m.n) r.v.e += 1;
            rc = normal_quotient(&d, &vg, &r, compute, flush, &num, &den, &bits);
        } else {
            /* H = fl(-0.5 g): exact unless g is subnormal */
            vg.neg = !vg.neg;
            if (vg.kind == VALUE_FINITE && vg.v.m.n) {
                vg.v.m.neg = vg.neg;
                vg.v.e -= 1;
                rc = normal_round(&u, &vg.v, compute, flush, &bits);
                if (!rc && u.kind == VALUE_FINITE && !u.v.m.n) u.neg = vg.neg;
            } else {
                rc = normal_special(&u, vg.kind, vg.neg, compute, &bits);
            }
            if (!rc) rc = normal_product(&t, &r, &r, compute, flush, &bits);
            if (!rc) rc = normal_product(&d, &t, &r, compute, flush, &bits);
            if (!rc) rc = normal_product(&t, &u, &d, compute, flush, &bits);
            if (!rc) rc = value_flush(&t, flush, flush_emin(out, compute->emin)); /* R3: the last rounding's flush */
            if (!rc) {
                /* the result is t: encoded from it below */
                bigint mag = big_magnitude(&t.v.m);
                if (!(rc = floatfmt_encode(&bits, out, t.kind, t.neg, &mag, t.v.e, rnd, ovf))) bytes_store(enc + (i - i0) * size, size, &bits);
                continue;
            }
        }
        if (rc || (rc = value_flush(&d, flush, flush_emin(out, compute->emin)))) break; /* R3: the last rounding's flush */
        bigint mag = big_magnitude(&d.v.m);
        if ((rc = floatfmt_encode(&bits, out, d.kind, d.neg, &mag, d.v.e, rnd, ovf))) break;
        bytes_store(enc + (i - i0) * size, size, &bits);
    }
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    root_free(&v);
    dyad_free(&pt);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    return rc;
}

/* ---------------------------------------------------------------- complex inputs (proofs/sqrt.md and proofs/rsqrt.md,
   Complex inputs). Part 2 i of an array is element i's real part and part 2 i + 1 its imaginary part. */

/* A nested root (proofs/sqrt.md, A nested root): s sqrt((V sqrt(N) + U) / D * 2**E), for integers N >= 1, V >= 0, U
   and D >= 1 with V sqrt(N) + U >= 0. */
typedef struct {
    int neg;
    bigint V, U, D, N;
    int64_t E;
} nested;

static void nested_init(nested *v) {
    big_init(&v->V);
    big_init(&v->U);
    big_init(&v->D);
    big_init(&v->N);
}

static void nested_free(nested *v) {
    big_free(&v->V);
    big_free(&v->U);
    big_free(&v->D);
    big_free(&v->N);
}

/* r = a - b; r is not b */
static int big_minus(bigint *r, const bigint *a, const bigint *b) {
    bigint t = *b; /* a read-only view, its sign flipped */
    if (t.n) t.neg = !t.neg;
    return big_add(r, a, &t);
}

/* r = floor(sqrt(Y)) for Y = (V sqrt(N) + U) 2**m / D with at least `bits` bits, where the root is sqrt(Y) 2**k;
   *exact where it is r 2**k itself, and *zero where it is zero (the statement's 1). */
static int nested_floor(bigint *r, int *exact, int *zero, int64_t *k, const nested *v, int64_t bits) {
    bigint vvn, t, H, P;
    bigint *bigs[] = {&vvn, &t, &H, &P};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    *exact = *zero = 0;
    int inner, whole, square, rc;
    int64_t size, m;
    if ((rc = big_mul(&t, &v->V, &v->V)) || (rc = big_mul(&vvn, &t, &v->N))) goto done;
    /* the size of V sqrt(N) + U, from below; with U < 0 it is (V**2 N - U**2) / (V sqrt(N) - U) */
    size = big_bits(&vvn) / 2 - 1;
    if (v->U.n && v->U.neg) {
        if ((rc = big_mul(&t, &v->U, &v->U)) || (rc = big_minus(&P, &vvn, &t))) goto done;
        if (!P.n) {
            *zero = 1;
            goto done;
        }
        if (P.neg) {
            rc = EXACTREF_INTERNAL;
            goto done;
        }
        size = big_bits(&P) - big_bits(&vvn) / 2 - 3;
    } else if (big_bits(&v->U) - 1 > size) {
        size = big_bits(&v->U) - 1;
    }
    m = 2 * bits + 4 + big_bits(&v->D) - size;
    if (m < 0) m = 0;
    if ((v->E - m) & 1) m++;
    for (int round = 0;; round++) {
        if (round > 64) {
            rc = EXACTREF_INTERNAL;
            break;
        }
        if ((rc = big_shl(&t, &vvn, 2 * m)) || (rc = big_isqrt(&H, &inner, &t)) || (rc = big_shl(&t, &v->U, m)) || (rc = big_add(&P, &H, &t))) break;
        if (P.n && P.neg) {
            rc = EXACTREF_INTERNAL;
            break;
        }
        if (!P.n) {
            if (inner) {
                *zero = 1;
                break;
            }
            m += 2 * bits;
            continue;
        }
        if ((rc = big_divmod(r, &whole, &P, &v->D)) || (rc = big_isqrt(r, &square, r))) break;
        if (big_bits(r) < bits) {
            m += 2 * (bits - big_bits(r)) + 2;
            continue;
        }
        *exact = inner && whole && square;
        *k = (v->E - m) / 2;
        break;
    }
done:
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    return rc;
}

/* One part written from a nonzero nested root: its one rounding to out and its exact entry. */
static int store_nested(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                        const nested *v) {
    bigint r, one, bits;
    dyad lo, hi;
    big_init(&r);
    big_init(&one);
    big_init(&bits);
    dyad_init(&lo);
    dyad_init(&hi);
    entry e;
    int64_t k;
    int exact, zero, wide, rc = nested_floor(&r, &exact, &zero, &k, v, ENTRY_BITS + 2);
    if (!rc && zero) rc = EXACTREF_INTERNAL;
    if (!rc && !(rc = big_set_word(&one, 1, 0)) && !(rc = dyad_from_big(&lo, &r, k))) {
        lo.m.neg = v->neg;
        if (exact) {
            if (!(rc = encode_dyad(&bits, out, &lo, rnd, ovf))) rc = entry_value(&e, VALUE_FINITE, v->neg, &r, k);
        } else {
            /* the middle of [r, r + 1] rounds as the root does (Lemma R, 2); the entry is the interval */
            bigint mid;
            big_init(&mid);
            if (!(rc = big_shl(&mid, &r, 1)) && !(rc = big_add(&mid, &mid, &one)) && !(rc = dyad_from_big(&hi, &mid, k - 1))) {
                hi.m.neg = v->neg;
                rc = encode_dyad(&bits, out, &hi, rnd, ovf);
            }
            big_free(&mid);
            if (!rc && !(rc = big_add(&r, &r, &one)) && !(rc = dyad_from_big(&hi, &r, k))) {
                hi.m.neg = v->neg;
                rc = v->neg ? entry_interval(&e, &wide, &hi, &lo) : entry_interval(&e, &wide, &lo, &hi);
                if (!rc && wide) rc = EXACTREF_INTERNAL;
            }
        }
    }
    if (!rc) {
        bytes_store(enc + at * size, size, &bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    big_free(&r);
    big_free(&one);
    big_free(&bits);
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* One part written as a zero, an infinity or NaN. */
static int store_special(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                         int kind, int neg) {
    bigint none, bits;
    big_init(&none);
    big_init(&bits);
    entry e;
    int rc = floatfmt_encode(&bits, out, kind, neg, &none, 0, rnd, ovf);
    if (!rc) rc = entry_value(&e, kind, neg, &none, 0);
    if (!rc) {
        bytes_store(enc + at * size, size, &bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    big_free(&none);
    big_free(&bits);
    return rc;
}

/* A finite z = a + b i that is not zero: |a| = A 2**e and |b| = B 2**e, N = A**2 + B**2, whether a < 0, b's sign
   bit, and H0 = isqrt(N) with whether N is its square. */
typedef struct {
    bigint A, B, N, H0;
    int64_t e;
    int a_neg, b_neg, square;
} zparts;

static void zparts_init(zparts *z) {
    big_init(&z->A);
    big_init(&z->B);
    big_init(&z->N);
    big_init(&z->H0);
}

static void zparts_free(zparts *z) {
    big_free(&z->A);
    big_free(&z->B);
    big_free(&z->N);
    big_free(&z->H0);
}

static int zparts_of(zparts *z, const value *a, const value *b) {
    bigint t, am = big_magnitude(&a->v.m), bm = big_magnitude(&b->v.m);
    big_init(&t);
    z->e = !a->v.m.n ? b->v.e : !b->v.m.n ? a->v.e : a->v.e < b->v.e ? a->v.e : b->v.e;
    z->a_neg = a->v.m.n && a->neg;
    z->b_neg = b->neg;
    int rc = big_shl(&z->A, &am, a->v.m.n ? a->v.e - z->e : 0);
    if (!rc) rc = big_shl(&z->B, &bm, b->v.m.n ? b->v.e - z->e : 0);
    if (!rc && !(rc = big_mul(&z->N, &z->A, &z->A)) && !(rc = big_mul(&t, &z->B, &z->B)) && !(rc = big_add(&z->N, &z->N, &t)))
        rc = big_isqrt(&z->H0, &z->square, &z->N);
    big_free(&t);
    return rc;
}

/* v = the larger part L (!small) or the smaller part S of sqrt(z), or that part over |z| for rsqrt: V = 1,
   U = +-A, and D = 1 with E = e - 1, or D = N with E = -e - 1. */
static int forward_nested(nested *v, const zparts *z, int small, int op) {
    int rc = big_set_word(&v->V, 1, 0);
    if (!rc) rc = big_copy(&v->U, &z->A);
    if (!rc && small && v->U.n) v->U.neg = 1;
    if (!rc) rc = big_copy(&v->N, &z->N);
    if (!rc) rc = op == ROOT_SQRT ? big_set_word(&v->D, 1, 0) : big_copy(&v->D, &z->N);
    v->E = op == ROOT_SQRT ? z->e - 1 : -z->e - 1;
    return rc;
}

/* The complex square root's special value (proofs/sqrt.md, Special values) where z is zero or has a part that is
   not finite: per part its kind (a finite one is a zero) and sign. */
static void csqrt_special(int *kinds, int *negs, const value *a, const value *b) {
    kinds[0] = kinds[1] = VALUE_NAN;
    negs[0] = negs[1] = 0;
    if (b->kind == VALUE_INFINITE) {
        kinds[0] = kinds[1] = VALUE_INFINITE;
        negs[1] = b->neg;
    } else if (a->kind == VALUE_NAN) {
        return;
    } else if (b->kind == VALUE_NAN) {
        if (a->kind == VALUE_INFINITE) kinds[a->neg ? 1 : 0] = VALUE_INFINITE;
    } else if (a->kind == VALUE_INFINITE) {
        kinds[a->neg ? 1 : 0] = VALUE_INFINITE;
        kinds[a->neg ? 0 : 1] = VALUE_FINITE;
        negs[1] = b->neg;
    } else {
        kinds[0] = kinds[1] = VALUE_FINITE;
        negs[1] = b->neg;
    }
}

/* The special value of op at z: sqrt's, or for rsqrt the complex reciprocal's rule on it (proofs/rsqrt.md, Special
   values). */
static void croot_special(int *kinds, int *negs, const value *a, const value *b, int op) {
    csqrt_special(kinds, negs, a, b);
    if (op == ROOT_SQRT) return;
    int c = kinds[0], d = kinds[1], d_neg = negs[1];
    negs[0] = negs[1] = 0;
    if (c == VALUE_NAN || d == VALUE_NAN || (c == VALUE_INFINITE && d == VALUE_INFINITE)) {
        kinds[0] = kinds[1] = VALUE_NAN;
    } else if (c == VALUE_FINITE && d == VALUE_FINITE) {
        kinds[0] = VALUE_INFINITE; /* 1 / (+0 +- 0 i) = inf + i NaN */
        kinds[1] = VALUE_NAN;
    } else {
        kinds[0] = kinds[1] = VALUE_FINITE;
        if (d == VALUE_INFINITE) {
            negs[0] = d_neg; /* 1 / (+0 +- i inf): a zero of the infinity's sign, and one of the other sign */
            negs[1] = !d_neg;
        }
    }
}

static int z_special(const value *a, const value *b) {
    return a->kind != VALUE_FINITE || b->kind != VALUE_FINITE || (!a->v.m.n && !b->v.m.n);
}

/* The complex reference of elements i0 .. i1 - 1 of sqrt(z) or 1 / sqrt(z): per part the encoding and the exact
   entry. */
int complex_root_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int op, const partfmt *px, const unsigned char *x,
                           int x_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf) {
    value a, b;
    zparts z;
    nested v;
    dyad_init(&a.v);
    dyad_init(&b.v);
    zparts_init(&z);
    nested_init(&v);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t at = 2 * (i - i0);
        int kinds[2], negs[2];
        if ((rc = part_read(&a, px, x, 2 * i, x_big)) || (rc = part_read(&b, px, x, 2 * i + 1, x_big))) break;
        if (z_special(&a, &b)) {
            croot_special(kinds, negs, &a, &b, op);
            for (int part = 0; !rc && part < 2; part++) rc = store_special(enc, flags, mids, at + (size_t)part, out, size, rnd, ovf, kinds[part], negs[part]);
            continue;
        }
        if ((rc = zparts_of(&z, &a, &b))) break;
        for (int part = 0; !rc && part < 2; part++) {
            /* the larger part is the real one for a >= 0; the imaginary part has b's sign, or the other for rsqrt */
            int small = part != z.a_neg, neg = part && (op == ROOT_SQRT ? z.b_neg : !z.b_neg);
            if (small && !z.B.n) {
                /* a zero: sqrt's has the part's sign; rsqrt's is +0 for a > 0 and a zero of b's sign for a < 0 */
                rc = store_special(enc, flags, mids, at + (size_t)part, out, size, rnd, ovf, VALUE_FINITE, op == ROOT_SQRT ? neg : z.a_neg && z.b_neg);
            } else if (!(rc = forward_nested(&v, &z, small, op))) {
                v.neg = neg;
                rc = store_nested(enc, flags, mids, at + (size_t)part, out, size, rnd, ovf, &v);
            }
        }
    }
    dyad_free(&a.v);
    dyad_free(&b.v);
    zparts_free(&z);
    nested_free(&v);
    return rc;
}

/* The sign of x L + y S for integers X and Y at one exponent (proofs/sqrt.md, Rounding T). */
static int sum_sign(int *sign, const bigint *X, const bigint *Y, const zparts *z) {
    int sx = X->n ? (X->neg ? -1 : 1) : 0, sy = Y->n ? (Y->neg ? -1 : 1) : 0;
    if (!z->B.n || sx == sy || !sy) {
        *sign = sx;
        return 0;
    }
    if (!sx) {
        *sign = sy;
        return 0;
    }
    /* sign(x) sign((x**2 - y**2) sqrt(N) + (x**2 + y**2) A) */
    bigint xx, yy, P, Q, l, r;
    bigint *bigs[] = {&xx, &yy, &P, &Q, &l, &r};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    int rc;
    if (!(rc = big_mul(&xx, X, X)) && !(rc = big_mul(&yy, Y, Y)) && !(rc = big_add(&P, &xx, &yy)) && !(rc = big_mul(&P, &P, &z->A)) &&
        !(rc = big_minus(&Q, &xx, &yy))) {
        if (!Q.n || !Q.neg) {
            *sign = P.n || Q.n ? sx : 0;
        } else if (!(rc = big_mul(&l, &P, &P)) && !(rc = big_mul(&r, &Q, &Q)) && !(rc = big_mul(&r, &r, &z->N))) {
            *sign = sx * big_cmp_mag(&l, &r);
        }
    }
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    return rc;
}

/* v = |T| for T = (x L + y S) / (2 h**j), x = X 2**f and y = Y 2**f (proofs/sqrt.md, Rounding T): V = X**2 + Y**2,
   U = (X**2 - Y**2) A + 2 X Y B, D = N**j and E = 2 f + e - 3 - 2 e j. */
static int gradient_nested(nested *v, const bigint *X, const bigint *Y, int64_t f, const zparts *z, int j) {
    bigint xx, yy, t;
    big_init(&xx);
    big_init(&yy);
    big_init(&t);
    int rc;
    if (!(rc = big_mul(&xx, X, X)) && !(rc = big_mul(&yy, Y, Y)) && !(rc = big_add(&v->V, &xx, &yy)) && !(rc = big_minus(&t, &xx, &yy)) &&
        !(rc = big_mul(&v->U, &t, &z->A)) && !(rc = big_mul(&t, X, Y)) && !(rc = big_mul(&t, &t, &z->B)) && !(rc = big_shl(&t, &t, 1)) &&
        !(rc = big_add(&v->U, &v->U, &t)) && !(rc = big_copy(&v->N, &z->N)) && !(rc = big_copy(&v->D, &z->N))) {
        for (int s = 1; !rc && s < j; s++) rc = big_mul(&v->D, &v->D, &z->N);
    }
    v->E = 2 * f + z->e - 3 - 2 * z->e * j;
    big_free(&xx);
    big_free(&yy);
    big_free(&t);
    return rc;
}

/* r = a value of the magnitude m (an integer) with the sign bit given */
static int value_of_big(value *r, const bigint *m, int neg) {
    r->kind = VALUE_FINITE;
    r->neg = neg;
    int rc = dyad_from_big(&r->v, m, 0);
    if (!rc && r->v.m.n) r->v.m.neg = neg;
    return rc;
}

static int value_special(value *r, int kind, int neg) {
    r->kind = kind;
    r->neg = neg;
    return dyad_set_si(&r->v, 0, 0);
}

/* w = values with the signs, the zeros and the ratio of the parts of op's forward value at z, for the formulas'
   special values and zero signs: the special value itself, or magnitudes (H0 + A, B) where N is a square, whose
   ratio is the parts' own, and (2, 1) elsewhere, where the ratio is irrational and no sum of the formula cancels. */
static int forward_like(value *w, const value *a, const value *b, zparts *z, int op) {
    int kinds[2], negs[2], rc;
    if (z_special(a, b)) {
        croot_special(kinds, negs, a, b, op);
        if ((rc = value_special(&w[0], kinds[0], negs[0]))) return rc;
        return value_special(&w[1], kinds[1], negs[1]);
    }
    bigint large, small;
    big_init(&large);
    big_init(&small);
    if (!(rc = zparts_of(z, a, b))) {
        if (!z->B.n) {
            rc = big_set_word(&large, 1, 0);
        } else if (z->square) {
            if (!(rc = big_add(&large, &z->H0, &z->A))) rc = big_copy(&small, &z->B);
        } else if (!(rc = big_set_word(&large, 2, 0))) {
            rc = big_set_word(&small, 1, 0);
        }
    }
    for (int part = 0; !rc && part < 2; part++) {
        int is_small = part != z->a_neg, neg = part && (op == ROOT_SQRT ? z->b_neg : !z->b_neg);
        if (is_small && !z->B.n && op != ROOT_SQRT) neg = z->a_neg && z->b_neg;
        rc = value_of_big(&w[part], is_small ? &small : &large, neg);
    }
    big_free(&large);
    big_free(&small);
    return rc;
}

/* The complex backward's reference of elements i0 .. i1 - 1: sqrt's g w / (2 h) or rsqrt's -(g z) w / (2 h**3),
   each part rounded once (proofs/sqrt.md and proofs/rsqrt.md, The backward). */
int complex_root_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int op, const partfmt *pg, const unsigned char *g,
                                    int g_big, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1, const floatfmt *out,
                                    size_t size, int rnd, int ovf) {
    value gv[2], a, b, w[2];
    zparts z;
    nested v;
    dyad q[2], t, u;
    bigint X, Y;
    for (int s = 0; s < 2; s++) {
        dyad_init(&gv[s].v);
        dyad_init(&w[s].v);
        dyad_init(&q[s]);
    }
    dyad_init(&a.v);
    dyad_init(&b.v);
    dyad_init(&t);
    dyad_init(&u);
    zparts_init(&z);
    nested_init(&v);
    big_init(&X);
    big_init(&Y);
    int rc = 0, j = op == ROOT_SQRT ? 1 : 3;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t at = 2 * (i - i0);
        int kinds[2], negs[2], zeros[2], known = 0;
        if ((rc = part_read(&gv[0], pg, g, 2 * i, g_big)) || (rc = part_read(&gv[1], pg, g, 2 * i + 1, g_big)) || (rc = part_read(&a, px, x, 2 * i, x_big)) ||
            (rc = part_read(&b, px, x, 2 * i + 1, x_big)))
            break;
        int special = z_special(&a, &b) || gv[0].kind != VALUE_FINITE || gv[1].kind != VALUE_FINITE;
        if (special) {
            if ((rc = forward_like(w, &a, &b, &z, op)) || (rc = complex_gradient_special(kinds, negs, zeros, op != ROOT_SQRT, gv, w))) break;
            for (int part = 0; !rc && part < 2; part++) {
                if (kinds[part] == VALUE_FINITE && !zeros[part]) rc = EXACTREF_INTERNAL;
                if (!rc) rc = store_special(enc, flags, mids, at + (size_t)part, out, size, rnd, ovf, kinds[part], negs[part]);
            }
            continue;
        }
        if ((rc = zparts_of(&z, &a, &b))) break;
        /* q = g, or g z for rsqrt */
        if (op == ROOT_SQRT) {
            if ((rc = dyad_copy(&q[0], &gv[0].v)) || (rc = dyad_copy(&q[1], &gv[1].v))) break;
        } else if ((rc = dyad_mul_exact(&t, &gv[0].v, &a.v)) || (rc = dyad_mul_exact(&u, &gv[1].v, &b.v)) || (rc = dyad_neg(&u, &u)) ||
                   (rc = dyad_add_exact(&q[0], &t, &u)) || (rc = dyad_mul_exact(&t, &gv[0].v, &b.v)) || (rc = dyad_mul_exact(&u, &gv[1].v, &a.v)) ||
                   (rc = dyad_add_exact(&q[1], &t, &u))) {
            break;
        }
        for (int part = 0; !rc && part < 2; part++) {
            /* with s = sgn(b): for a >= 0 the parts are q1 L - s q2 S and q2 L + s q1 S; for a < 0, -s q2 L + q1 S and
               s q1 L + q2 S; rsqrt's are these negated */
            const dyad *xs = &q[part != z.a_neg], *ys = &q[part == z.a_neg];
            int x_flip = z.a_neg && z.b_neg == part, y_flip = !z.a_neg && z.b_neg == part, sign;
            if (op != ROOT_SQRT) {
                x_flip = !x_flip;
                y_flip = !y_flip;
            }
            int64_t f = !xs->m.n ? ys->e : !ys->m.n ? xs->e : xs->e < ys->e ? xs->e : ys->e;
            if ((rc = big_shl(&X, &xs->m, xs->m.n ? xs->e - f : 0)) || (rc = big_shl(&Y, &ys->m, ys->m.n ? ys->e - f : 0))) break;
            if (x_flip && X.n) X.neg = !X.neg;
            if (y_flip && Y.n) Y.neg = !Y.neg;
            if ((rc = sum_sign(&sign, &X, &Y, &z))) break;
            if (!sign) {
                /* an exact zero: the sign the formula's steps give it */
                if (!known && ((rc = forward_like(w, &a, &b, &z, op)) || (rc = complex_gradient_special(kinds, negs, zeros, op != ROOT_SQRT, gv, w)))) break;
                known = 1;
                if (!zeros[part]) rc = EXACTREF_INTERNAL;
                if (!rc) rc = store_special(enc, flags, mids, at + (size_t)part, out, size, rnd, ovf, VALUE_FINITE, negs[part]);
            } else if (!(rc = gradient_nested(&v, &X, &Y, f, &z, j))) {
                v.neg = sign < 0;
                rc = store_nested(enc, flags, mids, at + (size_t)part, out, size, rnd, ovf, &v);
            }
        }
    }
    for (int s = 0; s < 2; s++) {
        dyad_free(&gv[s].v);
        dyad_free(&w[s].v);
        dyad_free(&q[s]);
    }
    dyad_free(&a.v);
    dyad_free(&b.v);
    dyad_free(&t);
    dyad_free(&u);
    zparts_free(&z);
    nested_free(&v);
    big_free(&X);
    big_free(&Y);
    return rc;
}

/* The complex models' Lemma 1 boundaries in the compute format, and the constants of the bound where the square
   root step may be zero (proofs/sqrt.md). */
typedef struct {
    const floatfmt *compute;
    int flush, root_correct, small_ok;
    int64_t w;
    round_bound hyp, hyp_free, half, half_free, root, ang, trig; /* _free: with no largest value */
    dyad factor, floor; /* G's first term is sqrt(|b| / 2) factor, its second floor */
} cmodel;

static int bound_of(round_bound *l, const floatfmt *compute, int flush, int64_t num, int64_t den, int unlimited) {
    round_to rt;
    rt.active = 1;
    rt.rnd = ROUND_NEAREST_EVEN;
    rt.flush = 0;
    rt.ulps_num = num;
    rt.ulps_den = den;
    rt.f = *compute;
    int rc = lean_of(l, &rt, flush);
    if (!rc && unlimited) {
        l->has_threshold = 0;
        rc = dyad_set_si(&l->largest, 1, INT64_C(1) << 40);
    }
    return rc;
}

/* units: the hypot's, the square root's, atan2's, and cos and sin's ulps, each a numerator and a denominator */
static int cmodel_init(cmodel *m, const floatfmt *compute, int flush, const int64_t *units, int64_t w, int grid_ok) {
    round_bound *all[] = {&m->hyp, &m->hyp_free, &m->half, &m->half_free, &m->root, &m->ang, &m->trig};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) lean_init(all[i]);
    dyad_init(&m->factor);
    dyad_init(&m->floor);
    m->compute = compute;
    m->flush = flush;
    m->w = w;
    m->root_correct = 2 * units[2] == units[3];
    int rc;
    if ((rc = bound_of(&m->hyp, compute, flush, units[0], units[1], 0)) || (rc = bound_of(&m->hyp_free, compute, flush, units[0], units[1], 1)) ||
        (rc = bound_of(&m->half, compute, flush, 1, 2, 0)) || (rc = bound_of(&m->half_free, compute, flush, 1, 2, 1)) ||
        (rc = bound_of(&m->root, compute, flush, units[2], units[3], 0)) || (rc = bound_of(&m->ang, compute, flush, units[4], units[5], 0)) ||
        (rc = bound_of(&m->trig, compute, flush, units[6], units[7], 0)))
        return rc;
    /* with eps = 2**(1 - p): f1 = 1 - u_h eps, f2 = 1 - eps / 2 and f3 = 1 - u eps, each rounded down; the bound
       needs u_h eps <= 1/2 and u eps <= 1/2, and parts that are values of the compute format's grid */
    dyad f[3], one, t;
    for (int s = 0; s < 3; s++) dyad_init(&f[s]);
    dyad_init(&one);
    dyad_init(&t);
    int64_t p = compute->man_bits + 1;
    const int64_t num[3] = {units[0], 1, units[2]}, den[3] = {units[1], 2, units[3]};
    m->small_ok = grid_ok;
    rc = dyad_set_si(&one, 1, 0);
    for (int s = 0; !rc && s < 3; s++) {
        if (!(rc = dyad_ratio(&t, num[s], den[s], w, 1)) && !(rc = dyad_shift(&t, 1 - p))) {
            if (top_bit(&t) >= -1 && s != 1) m->small_ok = 0;
            rc = sub_dir(&f[s], &one, &t, w, 0);
        }
    }
    if (!rc && m->small_ok) {
        /* factor = 1 / (f1 f2 f3), and floor = 2**(emin + 1) / (sqrt(eta / 2) f3) with eta = 2**(emin - p + 1), rounded up */
        if (!(rc = dyad_mul(&t, &f[0], &f[1], w, 0)) && !(rc = dyad_mul(&t, &t, &f[2], w, 0)) && !(rc = dyad_div(&m->factor, &one, &t, w, 1)) &&
            !(rc = dyad_set_si(&t, 1, compute->emin - p)) && !(rc = dyad_sqrt(&m->floor, &t, w, 0)) && !(rc = dyad_mul(&t, &m->floor, &f[2], w, 0)) &&
            !(rc = dyad_set_si(&one, 1, compute->emin + 1)))
            rc = dyad_div(&m->floor, &one, &t, w, 1);
    }
    for (int s = 0; s < 3; s++) dyad_free(&f[s]);
    dyad_free(&one);
    dyad_free(&t);
    return rc;
}

static void cmodel_free(cmodel *m) {
    round_bound *all[] = {&m->hyp, &m->hyp_free, &m->half, &m->half_free, &m->root, &m->ang, &m->trig};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) lean_free(all[i]);
    dyad_free(&m->factor);
    dyad_free(&m->floor);
}

/* Lemma 1 on x at a boundary, for a rounding that is made or left out. With keep, a point that is already a value
   of the format stays as it is: a correct rounding returns such a value itself. *unb where a point may round past
   the largest value. */
static int widen(ivl *x, const round_bound *b, int64_t w, int keep, int *unb) {
    if (keep && !dyad_cmp(&x->lo, &x->hi)) {
        if (!dyad_sign(&x->lo)) return 0;
        dyad t;
        dyad_init(&t);
        int same = 0, rc = dyad_copy(&t, &x->lo);
        if (!rc && !(rc = grid_end(&t, b->emin, b->mantissa, 0)))
            same = !dyad_cmp(&t, &x->lo) && !(b->flush && top_bit(&t) < b->emin) && !lean_overflows(b, &t);
        dyad_free(&t);
        if (rc || same) return rc;
    }
    return lean_or_left(x, b, w, unb);
}

static int ivl_is_zero(const ivl *x) { return !dyad_sign(&x->lo) && !dyad_sign(&x->hi); }

/* r = the hull of r and x, or x where first */
static int ivl_join(ivl *r, const ivl *x, int first) {
    int rc = 0;
    if (first || dyad_cmp(&x->lo, &r->lo) < 0) rc = dyad_copy(&r->lo, &x->lo);
    if (!rc && (first || dyad_cmp(&x->hi, &r->hi) > 0)) rc = dyad_copy(&r->hi, &x->hi);
    return rc;
}

static int clip_low(ivl *x) { return dyad_sign(&x->lo) < 0 ? dyad_set_si(&x->lo, 0, 0) : 0; }

/* h = the library hypot's values over |a| in a and |b| in b: exact where a part is zero (C, Annex F), else the
   exact modulus's enclosure widened by Lemma 1 with no largest value; *over where it may pass the largest value. */
static int modulus(ivl *h, int *over, const cmodel *m, const round_bound *lib, const round_bound *lib_free, const ivl *a, const ivl *b) {
    if (ivl_is_zero(a)) return ivl_copy(h, b);
    if (ivl_is_zero(b)) return ivl_copy(h, a);
    dyad s, t;
    dyad_init(&s);
    dyad_init(&t);
    int unb = 0, rc;
    if (!(rc = dyad_mul_exact(&s, &a->lo, &a->lo)) && !(rc = dyad_mul_exact(&t, &b->lo, &b->lo)) && !(rc = dyad_add_exact(&s, &s, &t)))
        rc = dyad_sign(&s) ? dyad_sqrt(&h->lo, &s, m->w, 0) : dyad_set_si(&h->lo, 0, 0);
    if (!rc && !(rc = dyad_mul_exact(&s, &a->hi, &a->hi)) && !(rc = dyad_mul_exact(&t, &b->hi, &b->hi)) && !(rc = dyad_add_exact(&s, &s, &t)))
        rc = dyad_sqrt(&h->hi, &s, m->w, 1);
    if (!rc) {
        if (lean_overflows(lib, &h->hi)) *over = 1;
        if (!(rc = widen(h, lib_free, m->w, 0, &unb))) rc = clip_low(h);
        if (unb) rc = EXACTREF_INTERNAL;
    }
    dyad_free(&s);
    dyad_free(&t);
    return rc;
}

/* r = sqrt(x) over an interval x >= 0, the ends rounded outward */
static int ivl_sqrt(ivl *r, const ivl *x, int64_t w) {
    int rc = dyad_sign(&x->lo) > 0 ? dyad_sqrt(&r->lo, &x->lo, w, 0) : dyad_set_si(&r->lo, 0, 0);
    if (!rc) rc = dyad_sign(&x->hi) > 0 ? dyad_sqrt(&r->hi, &x->hi, w, 1) : dyad_set_si(&r->hi, 0, 0);
    return rc;
}

static int below_twice_smallest_normal(const dyad *x, const floatfmt *f) { return !dyad_sign(x) || top_bit(x) < f->emin + 1; }

static int below_smallest_normal(const dyad *x, const floatfmt *f) { return !dyad_sign(x) || top_bit(x) < f->emin; }

/* The standard algorithm's two values before the final rounding over |a| in a and |b| in b (proofs/sqrt.md, The
   model): t, the larger part, and o, the smaller. */
typedef struct {
    ivl t, o;
    int t_none; /* nothing bounds t: it may pass the compute format's largest value */
    int o_none; /* nothing bounds o */
    int o_inf;  /* t may be zero: o may be an infinity, and with flush NaN */
    int over;   /* the sum may overflow: t may be an infinity and o a zero */
} cpiece;

static int csqrt_piece(cpiece *r, const cmodel *m, const ivl *a, const ivl *b) {
    ivl h, s;
    ivl_init(&h);
    ivl_init(&s);
    r->t_none = r->o_none = r->o_inf = r->over = 0;
    int unb = 0, rc = modulus(&h, &r->over, m, &m->hyp, &m->hyp_free, a, b);
    /* s = fl(|a| + h), then halved: exact, unless s is subnormal */
    if (!rc && !(rc = ivl_add(&s, a, &h, m->w))) {
        if (lean_overflows(&m->half, &s.hi)) r->over = 1;
        rc = widen(&s, &m->half_free, m->w, 1, &unb);
    }
    if (!rc && !(rc = dyad_shift(&s.lo, -1)) && !(rc = dyad_shift(&s.hi, -1)) && below_smallest_normal(&s.lo, m->compute))
        rc = widen(&s, &m->half_free, m->w, 1, &unb);
    if (!rc) rc = clip_low(&s);
    /* t = the library square root */
    if (!rc && !(rc = ivl_sqrt(&r->t, &s, m->w)) && !(rc = widen(&r->t, &m->root, m->w, m->root_correct, &unb))) rc = clip_low(&r->t);
    if (!rc && unb) r->t_none = r->o_none = 1;
    if (rc || unb) goto done;
    if (ivl_is_zero(b)) {
        if (!(rc = dyad_set_si(&r->o.lo, 0, 0))) rc = dyad_set_si(&r->o.hi, 0, 0);
    } else if (dyad_sign(&r->t.lo) > 0) {
        /* o = fl(|b| / (2 t)) */
        if ((rc = ivl_copy(&s, &r->t)) || (rc = dyad_shift(&s.lo, 1)) || (rc = dyad_shift(&s.hi, 1)) || (rc = ivl_div(&r->o, b, &s, m->w)) ||
            (rc = widen(&r->o, &m->half, m->w, 1, &unb)))
            goto done;
        if (below_twice_smallest_normal(&r->o.lo, m->compute)) {
            /* glibc's order, half of fl(|b| / t): where that quotient is subnormal the halving rounds a second time, from
               a value of the half grid, so the order is enclosed on its own and joined */
            if (!(rc = ivl_div(&s, b, &r->t, m->w)) && !(rc = widen(&s, &m->half, m->w, 1, &unb)) && !(rc = dyad_shift(&s.lo, -1)) &&
                !(rc = dyad_shift(&s.hi, -1)) && !(rc = widen(&s, &m->half, m->w, 1, &unb))) {
                if (dyad_cmp(&s.lo, &r->o.lo) < 0) rc = dyad_copy(&r->o.lo, &s.lo);
                if (!rc && dyad_cmp(&s.hi, &r->o.hi) > 0) rc = dyad_copy(&r->o.hi, &s.hi);
            }
        }
        if (!rc) rc = clip_low(&r->o);
        if (unb) r->o_none = 1;
    } else {
        /* the square root step may be zero: an infinity, and for the finite values the bound G */
        r->o_inf = 1;
        if (!m->small_ok) {
            r->o_none = 1;
        } else {
            dyad g;
            dyad_init(&g);
            if (!(rc = dyad_copy(&g, &b->hi)) && !(rc = dyad_shift(&g, -1)) && !(rc = dyad_sqrt(&r->o.hi, &g, m->w, 1)) &&
                !(rc = dyad_mul(&g, &r->o.hi, &m->factor, m->w, 1)) && !(rc = dyad_copy(&r->o.hi, dyad_cmp(&g, &m->floor) > 0 ? &g : &m->floor)) &&
                !(rc = dyad_set_si(&r->o.lo, 0, 0)) && !(rc = widen(&r->o, &m->half, m->w, 0, &unb)) && !(rc = widen(&r->o, &m->half, m->w, 0, &unb)))
                rc = clip_low(&r->o);
            if (unb) r->o_none = 1;
            dyad_free(&g);
        }
    }
done:
    ivl_free(&h);
    ivl_free(&s);
    return rc;
}

/* One branch of Smith's steps on 1 / w over magnitudes (proofs/rsqrt.md, The model): for the larger part in P and
   the smaller in q, the result's part from the larger, Q = fl(1 / fl(P + fl(q fl(q / P)))), and from the smaller,
   fl(fl(q / P) Q). *none where P may be zero or a step may overflow. */
static int smith_branch(ivl *from_large, ivl *from_small, int *none, const cmodel *m, const ivl *P, const ivl *q) {
    if (dyad_sign(&P->lo) <= 0) {
        *none = 1;
        return 0;
    }
    ivl R, D, one;
    ivl_init(&R);
    ivl_init(&D);
    ivl_init(&one);
    int unb = 0, rc;
    if (!(rc = ivl_div(&R, q, P, m->w)) && !(rc = widen(&R, &m->half, m->w, 1, &unb)) && !(rc = clip_low(&R)) && !(rc = ivl_mul(&D, q, &R, m->w)) &&
        !(rc = widen(&D, &m->half, m->w, 1, &unb)) && !(rc = clip_low(&D)) && !(rc = ivl_add(&D, P, &D, m->w)) &&
        !(rc = widen(&D, &m->half, m->w, 1, &unb)) && !(rc = dyad_set_si(&one.lo, 1, 0)) && !(rc = dyad_set_si(&one.hi, 1, 0))) {
        if (unb || dyad_sign(&D.lo) <= 0) {
            *none = 1;
        } else if (!(rc = ivl_div(from_large, &one, &D, m->w)) && !(rc = widen(from_large, &m->half, m->w, 1, &unb)) &&
                   !(rc = ivl_mul(from_small, &R, from_large, m->w)) && !(rc = widen(from_small, &m->half, m->w, 1, &unb))) {
            rc = clip_low(from_small);
            if (unb) *none = 1;
        }
    }
    ivl_free(&R);
    ivl_free(&D);
    ivl_free(&one);
    return rc;
}

/* The reciprocal of a square root whose parts' magnitudes lie in t (the larger part's place) and o (the smaller's):
   at[0] the result's magnitude in t's place and at[1] in o's. Both branches where either part may be the larger. */
static int crsqrt_piece(ivl *at, int *none, const cmodel *m, const ivl *t, const ivl *o) {
    ivl a, b, one;
    ivl_init(&a);
    ivl_init(&b);
    ivl_init(&one);
    int unb = 0, first = 1, rc = 0;
    if (ivl_is_zero(o)) {
        /* R is a zero and D the larger part: one rounded reciprocal beside a zero */
        if (dyad_sign(&t->lo) <= 0) {
            *none = 1;
        } else if (!(rc = dyad_set_si(&one.lo, 1, 0)) && !(rc = dyad_set_si(&one.hi, 1, 0)) && !(rc = ivl_div(&at[0], &one, t, m->w)) &&
                   !(rc = widen(&at[0], &m->half, m->w, 1, &unb)) && !(rc = dyad_set_si(&at[1].lo, 0, 0))) {
            rc = dyad_set_si(&at[1].hi, 0, 0);
            if (unb) *none = 1;
        }
        goto done;
    }
    if (dyad_cmp(&t->hi, &o->lo) >= 0) {
        if ((rc = smith_branch(&a, &b, none, m, t, o)) || *none) goto done;
        if ((rc = ivl_join(&at[0], &a, first)) || (rc = ivl_join(&at[1], &b, first))) goto done;
        first = 0;
    }
    if (dyad_cmp(&o->hi, &t->lo) >= 0) {
        if ((rc = smith_branch(&a, &b, none, m, o, t)) || *none) goto done;
        if ((rc = ivl_join(&at[1], &a, first))) goto done;
        rc = ivl_join(&at[0], &b, first);
    }
done:
    ivl_free(&a);
    ivl_free(&b);
    ivl_free(&one);
    return rc;
}

/* The polar method's two parts before the final rounding (proofs/sqrt.md, sqrt_polar) over |a| in a, with a < 0
   for a_neg, and |b| in b, with b's sign bit set for b_neg: re and im, signed. *over where the hypot may pass the
   largest value, and *none where another step may. */
static int cpolar_piece(ivl *re, ivl *im, int *over, int *none, const cmodel *m, const ivl *a, int a_neg, const ivl *b, int b_neg) {
    ivl h, r, th, c, s, signed_a;
    ivl *all[] = {&h, &r, &th, &c, &s, &signed_a};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_init(all[i]);
    dyad cs[2], sn[2];
    for (int k = 0; k < 2; k++) {
        dyad_init(&cs[k]);
        dyad_init(&sn[k]);
    }
    int unb = 0, rc = modulus(&h, over, m, &m->hyp, &m->hyp_free, a, b);
    if (!rc && !(rc = ivl_sqrt(&r, &h, m->w)) && !(rc = widen(&r, &m->root, m->w, m->root_correct, &unb))) rc = clip_low(&r);
    if (rc || unb) goto done;
    if (ivl_is_zero(b) && !a_neg) {
        /* atan2(+-0, a) for a > 0 is that zero, whose cosine is 1 and whose sine is the zero */
        if ((rc = dyad_set_si(&c.lo, 1, 0)) || (rc = dyad_set_si(&c.hi, 1, 0)) || (rc = dyad_set_si(&s.lo, 0, 0)) || (rc = dyad_set_si(&s.hi, 0, 0))) goto done;
    } else {
        if (a_neg) {
            if ((rc = dyad_neg(&signed_a.lo, &a->hi)) || (rc = dyad_neg(&signed_a.hi, &a->lo))) goto done;
        } else if ((rc = ivl_copy(&signed_a, a))) {
            goto done;
        }
        /* the angle of |b|, its library value, and half of it: exact, unless the angle is subnormal */
        if ((rc = atan2_range(&th.lo, &th.hi, &signed_a.lo, &signed_a.hi, &b->lo, &b->hi, m->w)) || (rc = widen(&th, &m->ang, m->w, 0, &unb)) ||
            (rc = dyad_shift(&th.lo, -1)) || (rc = dyad_shift(&th.hi, -1)))
            goto done;
        if (dyad_sign(&th.lo) <= 0 || top_bit(&th.lo) < m->compute->emin) rc = widen(&th, &m->half, m->w, 1, &unb);
        if (!rc && b_neg && !(rc = dyad_neg(&cs[0], &th.hi)) && !(rc = dyad_neg(&th.hi, &th.lo))) rc = dyad_copy(&th.lo, &cs[0]);
        if (rc || (rc = cos_sin_range(cs, sn, &th.lo, &th.hi, m->w)) || (rc = dyad_copy(&c.lo, &cs[0])) || (rc = dyad_copy(&c.hi, &cs[1])) ||
            (rc = dyad_copy(&s.lo, &sn[0])) || (rc = dyad_copy(&s.hi, &sn[1])) || (rc = widen(&c, &m->trig, m->w, 0, &unb)) ||
            (rc = widen(&s, &m->trig, m->w, 0, &unb)))
            goto done;
    }
    if (!(rc = ivl_mul(re, &r, &c, m->w)) && !(rc = widen(re, &m->half, m->w, 1, &unb)) && !(rc = ivl_mul(im, &r, &s, m->w)))
        rc = widen(im, &m->half, m->w, 1, &unb);
done:
    if (unb) *none = 1; /* a step may pass the compute format's largest value */
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) ivl_free(all[i]);
    for (int k = 0; k < 2; k++) {
        dyad_free(&cs[k]);
        dyad_free(&sn[k]);
    }
    return rc;
}

/* A part's interval over the pieces of an element, with what the pieces add. */
typedef struct {
    ivl x;
    int any, none, flags, plus, minus; /* a piece gave an interval; no bound; non-finite values; pieces on each side of zero */
} cpart;

/* p gains the magnitude interval x with the sign given (neg), or with as_is the signed interval x */
static int part_gain(cpart *p, const ivl *x, int neg, int as_is) {
    ivl t;
    ivl_init(&t);
    int rc = neg && !as_is ? dyad_neg(&t.lo, &x->hi) : dyad_copy(&t.lo, &x->lo);
    if (!rc) rc = neg && !as_is ? dyad_neg(&t.hi, &x->lo) : dyad_copy(&t.hi, &x->hi);
    if (!rc) rc = ivl_join(&p->x, &t, !p->any);
    p->any = 1;
    if (as_is) {
        p->plus = p->minus = 1;
    } else if (neg) {
        p->minus = 1;
    } else {
        p->plus = 1;
    }
    ivl_free(&t);
    return rc;
}

/* p's interval gains zero */
static int part_gain_zero(cpart *p) {
    ivl z;
    ivl_init(&z);
    int rc = ivl_join(&p->x, &z, !p->any);
    p->any = 1;
    ivl_free(&z);
    return rc;
}

/* The outputs of a part never pass zero on one side (side 1: never below; side -1: never above): where the final
   rounding's widening put an end there it is a zero, and the tolerance is measured again. */
static int clip_side(bigint *tol, bigint *low, bigint *high, const bigint *ref, const floatfmt *out, const floatfmt *f64, int side) {
    value lo, hi, r;
    dyad gap, mag;
    dyad_init(&lo.v);
    dyad_init(&hi.v);
    dyad_init(&r.v);
    dyad_init(&gap);
    dyad_init(&mag);
    int rc = quotient_decode_value(&lo, out, low);
    if (!rc) rc = quotient_decode_value(&hi, out, high);
    if (!rc) rc = quotient_decode_value(&r, out, ref);
    if (!rc && lo.kind == VALUE_FINITE && hi.kind == VALUE_FINITE && r.kind == VALUE_FINITE) {
        const value *bad = side > 0 ? &lo : &hi, *far = side > 0 ? &hi : &lo;
        if (dyad_sign(&bad->v) * side < 0 && !(rc = floatfmt_special(side > 0 ? low : high, out, ENCODING_ZERO, side < 0)) &&
            !(rc = side > 0 ? sub_dir(&gap, &far->v, &r.v, INT64_C(1) << 40, 1) : sub_dir(&gap, &r.v, &far->v, INT64_C(1) << 40, 1)) &&
            !(rc = dyad_abs(&mag, &r.v))) {
            /* exact: far more bits than either has; the other end is zero, at the reference's own distance */
            rc = encode_dyad(tol, f64, dyad_cmp(&gap, &mag) > 0 ? &gap : &mag, ROUND_TOWARD_POSITIVE, OVERFLOW_IEEE);
        }
    }
    dyad_free(&lo.v);
    dyad_free(&hi.v);
    dyad_free(&r.v);
    dyad_free(&gap);
    dyad_free(&mag);
    return rc;
}

/* The complex forward's bounds of elements i0 .. i1 - 1 (proofs/sqrt.md and proofs/rsqrt.md, Complex inputs): per
   part the tolerance (f64's encoding), the lowest and highest finite output and the flags. op is ROOT_SQRT,
   ROOT_RSQRT or ROOT_SQRT_POLAR; rx holds the parts' radii (f64) or is NULL, mx their marks or NULL; units as
   cmodel_init takes them; refs holds the reference's encodings. */
int complex_root_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int op, const partfmt *px,
                        const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                        const floatfmt *compute, int flush, const int64_t *units, const floatfmt *out, const floatfmt *f64, size_t size, int rnd,
                        int ovf, const unsigned char *refs, int64_t w) {
    cmodel m;
    const int64_t emin_x = part_flush_emin(px, compute->emin); /* the read threshold */
    /* the parts are values of the compute format's grid where its values are at least as fine and reach as low */
    int grid_ok = !px->is_int && px->f.man_bits <= compute->man_bits && px->f.emin - px->f.man_bits >= compute->emin - compute->man_bits;
    int rc = cmodel_init(&m, compute, flush, units, w, grid_ok);
    value z[2], rv[2], ref_value;
    cpiece piece;
    cpart part[2];
    ivl mag[2], at[2], pre, pim;
    ivl *ivls[] = {&piece.t, &piece.o, &part[0].x, &part[1].x, &mag[0], &mag[1], &at[0], &at[1], &pre, &pim};
    for (size_t s = 0; s < sizeof ivls / sizeof *ivls; s++) ivl_init(ivls[s]);
    for (int s = 0; s < 2; s++) {
        dyad_init(&z[s].v);
        dyad_init(&rv[s].v);
    }
    dyad_init(&ref_value.v);
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    bigint ref, tol, low, high, zero_ref, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &zero_ref, &num, &den};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    if (!rc) rc = floatfmt_special(&zero_ref, out, ENCODING_ZERO, 0);
    if (!rc) rc = big_set_word(&den, 1, 0);
    for (size_t i = i0; !rc && i < i1; i++) {
        int marked = 0, unbounded = 0, uncertain[2] = {0, 0};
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
            uncertain[s] = rv[s].kind == VALUE_FINITE && rv[s].v.m.n != 0;
        }
        if (rc) break;
        int exact = !uncertain[0] && !uncertain[1], special = z_special(&z[0], &z[1]);
        int finite = z[0].kind == VALUE_FINITE && z[1].kind == VALUE_FINITE, none = marked || unbounded || (!exact && !finite);
        int kinds[2], negs[2];
        for (int s = 0; s < 2; s++) part[s].any = part[s].none = part[s].flags = part[s].plus = part[s].minus = 0;
        if (!none && exact && special) {
            croot_special(kinds, negs, &z[0], &z[1], op == ROOT_RSQRT ? ROOT_RSQRT : ROOT_SQRT);
        } else if (!none) {
            special = 0;
            /* the box cut at a = 0 and b = 0: a >= 0 or a < 0, and b's sign bit clear or set */
            for (int piece_at = 0; !rc && piece_at < 4; piece_at++) {
                int a_neg = piece_at & 1, b_neg = piece_at >> 1, have = 1;
                for (int s = 0; !rc && s < 2; s++) {
                    int want_neg = s ? b_neg : a_neg;
                    if (!uncertain[s]) {
                        int is_neg = s ? z[s].neg : (z[s].v.m.n && z[s].neg);
                        /* a zero b of an earlier result may be stored with either sign bit: both of its pieces */
                        if (!(s && rx && !z[s].v.m.n)) have &= is_neg == want_neg;
                        if (!(rc = dyad_abs(&mag[s].lo, &z[s].v))) rc = dyad_copy(&mag[s].hi, &mag[s].lo);
                        continue;
                    }
                    /* the part's range [lo, hi], and its side of zero: for a, zero goes with the side a >= 0 */
                    if ((rc = sub_dir(&lo, &z[s].v, &rv[s].v, INT64_C(1) << 40, 0)) || (rc = dyad_add_exact(&hi, &z[s].v, &rv[s].v))) break;
                    if (want_neg ? (s ? dyad_sign(&lo) > 0 : dyad_sign(&lo) >= 0) : dyad_sign(&hi) < 0) {
                        have = 0;
                    } else if (want_neg) {
                        if (!(rc = dyad_neg(&mag[s].hi, &lo))) rc = dyad_sign(&hi) < 0 ? dyad_neg(&mag[s].lo, &hi) : dyad_set_si(&mag[s].lo, 0, 0);
                    } else if (!(rc = dyad_copy(&mag[s].hi, &hi))) {
                        rc = dyad_sign(&lo) > 0 ? dyad_copy(&mag[s].lo, &lo) : dyad_set_si(&mag[s].lo, 0, 0);
                    }
                }
                if (rc || !have) continue;
                /* the larger part is the real one for a >= 0; the imaginary part has b's sign, or the other for rsqrt */
                cpart *large = &part[a_neg], *small = &part[!a_neg];
                if (op == ROOT_SQRT_POLAR) {
                    int over = 0, gone = 0;
                    if ((rc = cpolar_piece(&pre, &pim, &over, &gone, &m, &mag[0], a_neg, &mag[1], b_neg))) break;
                    if (gone) {
                        part[0].none = part[1].none = 1;
                        continue;
                    }
                    if ((rc = part_gain(&part[0], &pre, 0, 1))) break;
                    rc = part_gain(&part[1], &pim, 0, 1);
                    if (over) {
                        part[0].flags |= FLAG_ALL;
                        part[1].flags |= FLAG_ALL;
                    }
                    continue;
                }
                if ((rc = csqrt_piece(&piece, &m, &mag[0], &mag[1]))) break;
                int pure = !a_neg && !dyad_sign(&mag[0].lo) && !ivl_is_zero(&mag[1]); /* a = 0 is in reach: the pure imaginary form */
                if (piece.t_none) {
                    part[0].none = part[1].none = 1;
                    continue;
                }
                if (op == ROOT_SQRT) {
                    int large_neg = a_neg && b_neg, small_neg = !a_neg && b_neg;
                    if ((rc = part_gain(large, &piece.t, large_neg, 0))) break;
                    if (piece.o_none) {
                        small->none = 1;
                    } else if ((rc = part_gain(small, &piece.o, small_neg, 0))) {
                        break;
                    }
                    if (pure && (rc = part_gain(small, &piece.t, small_neg, 0))) break;
                    if (piece.o_inf) small->flags |= (small_neg ? FLAG_MINUS_INF : FLAG_PLUS_INF) | (flush ? FLAG_NAN : 0);
                    if (piece.over) {
                        large->flags |= large_neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                        if ((rc = part_gain_zero(small))) break;
                    }
                } else {
                    /* rsqrt: the reciprocal of the square root this piece holds */
                    int large_neg = a_neg && !b_neg, small_neg = !a_neg && !b_neg, gone = piece.o_none || piece.o_inf;
                    if (!gone && pure) rc = ivl_join(&piece.o, &piece.t, 0);
                    if (!rc && !gone) rc = crsqrt_piece(at, &gone, &m, &piece.t, &piece.o);
                    if (rc) break;
                    if (gone) {
                        part[0].none = part[1].none = 1;
                        continue;
                    }
                    if ((rc = part_gain(large, &at[0], large_neg, 0)) || (rc = part_gain(small, &at[1], small_neg, 0))) break;
                    if (piece.over && ((rc = part_gain_zero(large)) || (rc = part_gain_zero(small)))) break;
                }
            }
        }
        for (int s = 0; !rc && s < 2; s++) {
            size_t at_out = 2 * (i - i0) + (size_t)s;
            int found = 0;
            if ((rc = bytes_load(&ref, refs + (2 * i + (size_t)s) * size, size, 0)) || (rc = quotient_decode_value(&ref_value, out, &ref))) break;
            if (none || (!special && (part[s].none || !part[s].any))) {
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
            } else if (special) {
                /* a special value no rounding changes */
                if ((rc = big_set_word(&num, 0, 0)) ||
                    (rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, 1, &kinds[s], &negs[s], &num, &den,
                                           ref_value.kind == VALUE_FINITE ? &ref : &zero_ref)) ||
                    (rc = own_value(&tol, &found, &ref_value, f64)))
                    break;
                /* sqrt(-inf + i NaN): the libraries give the infinity the NaN's sign bit */
                if (s && op != ROOT_RSQRT && kinds[1] == VALUE_INFINITE && z[1].kind == VALUE_NAN) found |= FLAG_PLUS_INF | FLAG_MINUS_INF;
            } else {
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &part[s].x.lo, &part[s].x.hi, &ref, w, part[s].flags);
                if (!rc && part[s].plus != part[s].minus) rc = clip_side(&tol, &low, &high, &ref, out, f64, part[s].plus ? 1 : -1);
            }
            if (rc) break;
            bytes_store(tols + at_out * 8, 8, &tol);
            bytes_store(lows + at_out * size, size, &low);
            bytes_store(highs + at_out * size, size, &high);
            flags[at_out] = (unsigned char)found;
        }
    }
    for (size_t s = 0; s < sizeof ivls / sizeof *ivls; s++) ivl_free(ivls[s]);
    for (int s = 0; s < 2; s++) {
        dyad_free(&z[s].v);
        dyad_free(&rv[s].v);
    }
    dyad_free(&ref_value.v);
    dyad_free(&lo);
    dyad_free(&hi);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    cmodel_free(&m);
    return rc;
}

/* r = x > 0 rounded to the compute format to nearest even, and where that passes its largest value, to its
   precision with no largest value: the sum |a| + h as a library that rescales carries it (proofs/sqrt.md, The
   normal answer). */
static int wide_round(value *r, const dyad *x, const floatfmt *compute, int flush, bigint *bits) {
    int rc = normal_round(r, x, compute, flush, bits);
    if (rc || r->kind == VALUE_FINITE) return rc;
    dyad lo, hi, below, above;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&below);
    dyad_init(&above);
    int64_t p = compute->man_bits + 1;
    if (!(rc = dyad_rnd(&lo, x, p, 0)) && !(rc = dyad_rnd(&hi, x, p, 1)) && !(rc = sub_dir(&below, x, &lo, INT64_C(1) << 40, 0)) &&
        !(rc = sub_dir(&above, &hi, x, INT64_C(1) << 40, 0))) {
        /* the nearer of the two; at a tie the one whose last place is even */
        int64_t unit = top_bit(&lo) - (p - 1);
        int cmp = dyad_cmp(&below, &above), low_even = unit < lo.e || !big_bit(&lo.m, unit - lo.e);
        r->kind = VALUE_FINITE;
        r->neg = 0;
        rc = dyad_copy(&r->v, cmp < 0 || (!cmp && low_even) ? &lo : &hi);
    }
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&below);
    dyad_free(&above);
    return rc;
}

static void value_sign(value *x, int neg) {
    x->neg = neg;
    if (x->v.m.n) x->v.m.neg = neg;
}

/* w = the standard algorithm's square root of a + b i with every rounding made, in the compute format
   (proofs/sqrt.md, The normal answer). */
static int normal_csqrt(value *w, const value *a, const value *b, const floatfmt *compute, int flush, root *v, dyad *pt, bigint *num, bigint *den,
                        bigint *bits) {
    int kinds[2], negs[2], exact, rc;
    if (z_special(a, b)) {
        croot_special(kinds, negs, a, b, ROOT_SQRT);
        if ((rc = normal_special(&w[0], kinds[0], negs[0], compute, bits))) return rc;
        return normal_special(&w[1], kinds[1], negs[1], compute, bits);
    }
    value t, o, h, s, mb;
    value *vals[] = {&t, &o, &h, &s, &mb};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    dyad x, y;
    dyad_init(&x);
    dyad_init(&y);
    mb.kind = VALUE_FINITE;
    mb.neg = 0;
    if ((rc = dyad_abs(&mb.v, &b->v))) goto done;
    int pure = !a->v.m.n;
    if (pure) {
        /* a = 0: both parts are the one square root of |b| / 2 */
        if ((rc = dyad_copy(&x, &mb.v)) || (rc = dyad_shift(&x, -1)) || (rc = normal_round(&s, &x, compute, flush, bits)) ||
            (rc = normal_root(&t, &s, compute, flush, v, pt, bits)))
            goto done;
    } else {
        /* h = fl(sqrt(a**2 + b**2)), |a| itself for b = 0; s = fl(|a| + h); t = fl(sqrt(s / 2)); o = fl(|b| / (2 t)) */
        if ((rc = dyad_abs(&x, &a->v))) goto done;
        if (!b->v.m.n) {
            h.kind = VALUE_FINITE;
            h.neg = 0;
            rc = dyad_copy(&h.v, &x);
        } else if (!(rc = dyad_mul_exact(&y, &a->v, &a->v)) && !(rc = dyad_mul_exact(pt, &b->v, &b->v)) && !(rc = dyad_add_exact(&y, &y, pt)) &&
                   !(rc = root_of(v, &y)) && !(rc = root_point(pt, &exact, v, compute->man_bits + 1))) {
            rc = wide_round(&h, pt, compute, flush, bits);
        }
        if (rc) goto done;
        if (h.v.m.n || x.m.n) {
            if ((rc = dyad_add_exact(&y, &x, &h.v)) || (rc = wide_round(&s, &y, compute, flush, bits))) goto done;
        } else {
            s.kind = VALUE_FINITE;
            s.neg = 0;
            if ((rc = dyad_set_si(&s.v, 0, 0))) goto done;
        }
        /* halving is exact, unless the half is subnormal */
        if (s.v.m.n) {
            if ((rc = dyad_shift(&s.v, -1))) goto done;
            if (top_bit(&s.v) < compute->emin && ((rc = dyad_copy(&x, &s.v)) || (rc = normal_round(&s, &x, compute, flush, bits)))) goto done;
        }
        if ((rc = normal_root(&t, &s, compute, flush, v, pt, bits))) goto done;
        value twice;
        twice.kind = VALUE_FINITE;
        twice.neg = 0;
        twice.v = t.v; /* a read-only view, with the exponent one higher for a nonzero t */
        if (t.v.m.n) twice.v.e += 1;
        if ((rc = normal_quotient(&o, &mb, &twice, compute, flush, num, den, bits))) goto done;
    }
    {
        /* the larger part is the real one for a >= 0; the imaginary part has b's sign */
        const value *large = &t, *small = pure ? &t : &o;
        int a_neg = a->v.m.n && a->neg;
        const value *re = a_neg ? small : large, *im = a_neg ? large : small;
        w[0].kind = re->kind;
        w[1].kind = im->kind;
        if ((rc = dyad_copy(&w[0].v, &re->v)) || (rc = dyad_copy(&w[1].v, &im->v))) goto done;
        value_sign(&w[0], 0);
        value_sign(&w[1], b->neg);
    }
done:
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    dyad_free(&x);
    dyad_free(&y);
    return rc;
}

/* The complex forward's normal answer of elements i0 .. i1 - 1 (proofs/sqrt.md and proofs/rsqrt.md, The normal
   answer): the square root's steps, and for rsqrt Smith's division of 1 by it, every step rounded to the compute
   format, then each part rounded to the output. */
int complex_root_normal(unsigned char *enc, int op, const partfmt *px, const unsigned char *x, int x_big, size_t i0, size_t i1,
                        const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf) {
    value a, b, z[4];
    root v;
    dyad pt;
    bigint bits, num, den;
    dyad_init(&a.v);
    dyad_init(&b.v);
    for (int s = 0; s < 4; s++) dyad_init(&z[s].v);
    root_init(&v);
    dyad_init(&pt);
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    z[0].kind = z[1].kind = VALUE_FINITE;
    z[0].neg = z[1].neg = 0;
    int rc = dyad_set_si(&z[0].v, 1, 0);
    for (size_t i = i0; !rc && i < i1; i++) {
        unsigned char *at = enc + 2 * (i - i0) * size;
        if ((rc = part_read(&a, px, x, 2 * i, x_big)) || (rc = part_read(&b, px, x, 2 * i + 1, x_big)) ||
            (rc = normal_reading(&a, px, NULL, compute, flush, &bits)) || (rc = normal_reading(&b, px, NULL, compute, flush, &bits)) ||
            (rc = normal_csqrt(&z[2], &a, &b, compute, flush, &v, &pt, &num, &den, &bits)))
            break;
        if (op != ROOT_SQRT) {
            rc = smith_normal_parts(at, z, compute, flush, NULL, out, size, rnd, ovf);
            continue;
        }
        for (int part = 0; !rc && part < 2; part++) {
            value *r = &z[2 + part];
            if ((rc = value_flush(r, flush, flush_emin(out, compute->emin)))) break; /* R3: the last rounding's flush */
            bigint mag = big_magnitude(&r->v.m);
            if (!(rc = floatfmt_encode(&bits, out, r->kind, r->neg, &mag, r->v.e, rnd, ovf))) bytes_store(at + (size_t)part * size, size, &bits);
        }
    }
    dyad_free(&a.v);
    dyad_free(&b.v);
    for (int s = 0; s < 4; s++) dyad_free(&z[s].v);
    root_free(&v);
    dyad_free(&pt);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    return rc;
}
