/* rootsum.c: classes of square roots (proofs/foundations.md, Sums of square roots).

   Positive dyadics v and v' are in one class where v v' is the square of a rational (then of a dyadic), and then
   sqrt(v') = sqrt(v_0 v') sqrt(v_0) / v_0 for the class's first value v_0: a sum of rational multiples of roots is a
   rational multiple of sqrt(v_0) per class. Roots of different classes are linearly independent over the rationals,
   and at most one class has a rational root, so such a sum is 0 exactly where every class's coefficient is 0, a single
   root where one is not, and irrational otherwise. Users: normalize.c (the weight's gradient), cholesky.c (the
   backward), and hypot's gradients below. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"

/* The square root of x y for positive dyadics, where it is a dyadic: *square says whether. */
static int exact_root_of_product(dyad *s, int *square, const dyad *x, const dyad *y) {
    dyad pr;
    bigint odd, r;
    dyad_init(&pr);
    big_init(&odd);
    big_init(&r);
    int rc = dyad_mul_exact(&pr, x, y);
    *square = 0;
    if (!rc) {
        int64_t tz = big_trailing(&pr.m), e = pr.e + tz;
        if (!(e & 1) && !(rc = big_shr(&odd, &pr.m, tz, 0)) && !(rc = big_isqrt(&r, square, &odd)) && *square) rc = dyad_from_big(s, &r, e / 2);
    }
    dyad_free(&pr);
    big_free(&odd);
    big_free(&r);
    return rc;
}

/* What a product with x must share for the product to be a square: the parity of x's exponent and its odd part
   modulo 8 (an odd square is 1 modulo 8, so two odd parts with a square product agree modulo 8). */
static int square_key(const dyad *x) {
    int64_t tz = big_trailing(&x->m);
    return (int)((x->e + tz) & 1) | big_bit(&x->m, tz + 1) << 1 | big_bit(&x->m, tz + 2) << 2;
}

void rootclasses_init(rootclasses *x) { memset(x, 0, sizeof *x); }

void rootclasses_free(rootclasses *x) {
    for (size_t i = 0; i < x->cap; i++) {
        dyad_free(&x->v[i]);
        dyad_free(&x->root[i]);
    }
    free(x->cls);
    free(x->rep);
    free(x->key);
    free(x->v);
    free(x->root);
    memset(x, 0, sizeof *x);
}

/* Room for want values. Dyads are never moved by realloc (a bigint's storage may be inside it): new arrays take deep
   copies of the old values. */
static int reserve(rootclasses *x, size_t want) {
    if (want <= x->cap) return 0;
    size_t cap = x->cap ? 2 * x->cap : 8;
    if (cap < want) cap = want;
    size_t *cls = malloc(cap * sizeof *cls), *rep = malloc(cap * sizeof *rep);
    int *key = malloc(cap * sizeof *key);
    dyad *v = malloc(cap * sizeof *v), *root = malloc(cap * sizeof *root);
    if (!cls || !rep || !key || !v || !root) {
        free(cls);
        free(rep);
        free(key);
        free(v);
        free(root);
        return EXACTREF_NOMEM;
    }
    int rc = 0;
    for (size_t i = 0; i < cap; i++) {
        dyad_init(&v[i]);
        dyad_init(&root[i]);
    }
    for (size_t i = 0; !rc && i < x->count; i++) {
        cls[i] = x->cls[i], key[i] = x->key[i];
        if (!(rc = dyad_copy(&v[i], &x->v[i]))) rc = dyad_copy(&root[i], &x->root[i]);
    }
    for (size_t q = 0; q < x->classes; q++) rep[q] = x->rep[q];
    if (rc) {
        for (size_t i = 0; i < cap; i++) {
            dyad_free(&v[i]);
            dyad_free(&root[i]);
        }
        free(cls);
        free(rep);
        free(key);
        free(v);
        free(root);
        return rc;
    }
    size_t count = x->count, classes = x->classes;
    rootclasses_free(x);
    x->cls = cls, x->rep = rep, x->key = key, x->v = v, x->root = root;
    x->cap = cap, x->count = count, x->classes = classes;
    return 0;
}

/* Adds the positive dyadic v as value x->count (its class in *cls): a new class where no class's first value has a
   square product with it, else that class with root sqrt(v_0 v). */
int rootclasses_add(rootclasses *x, size_t *cls, const dyad *v) {
    int rc = reserve(x, x->count + 1);
    if (rc) return rc;
    size_t d = x->count;
    int key = square_key(v), square = 0;
    size_t q = 0;
    for (; q < x->classes; q++) {
        if (x->key[x->rep[q]] != key) continue;
        if ((rc = exact_root_of_product(&x->root[d], &square, &x->v[x->rep[q]], v)) || square) break;
    }
    if (rc) return rc;
    if (!square) {
        x->rep[x->classes] = d;
        q = x->classes++;
        rc = dyad_copy(&x->root[d], v);
    }
    if (!rc) rc = dyad_copy(&x->v[d], v);
    if (rc) return rc;
    x->key[d] = key;
    x->cls[d] = q;
    x->count++;
    *cls = q;
    return 0;
}

/* ---- hypot's gradients (proofs/reciprocal_trig.md, The backward): each element the sum over its copies of
   g n / hypot(x, y), n = x for grad_x and y for grad_y, a finite term A / sqrt(V) with A = g n and V = x**2 + y**2 */

enum { T_NAN, T_INF, T_ZERO, T_VALUE };

static int term_class(const value *v) { return v->kind == VALUE_NAN ? T_NAN : v->kind == VALUE_INFINITE ? T_INF : v->v.m.n ? T_VALUE : T_ZERO; }

/* One copy's term by IEEE 754's rules on exact values (the proof's Special values): P = g n, then P / h with h the exact
   hypot (+inf beside an infinite operand, NaN beside a NaN one, +0 at two zeros, else positive): its class and sign,
   and for T_VALUE A and V */
static int hypot_term(int *kind, int *neg, dyad *A, dyad *V, dyad *t, int which, const value *g, const value *x, const value *y) {
    const value *n = which ? y : x;
    int h = x->kind == VALUE_INFINITE || y->kind == VALUE_INFINITE ? T_INF
            : x->kind == VALUE_NAN || y->kind == VALUE_NAN      ? T_NAN
            : !x->v.m.n && !y->v.m.n                            ? T_ZERO
                                                                : T_VALUE;
    int a = term_class(g), b = term_class(n), p;
    if (a == T_NAN || b == T_NAN || (a == T_INF && b == T_ZERO) || (a == T_ZERO && b == T_INF)) p = T_NAN;
    else if (a == T_INF || b == T_INF) p = T_INF;
    else if (a == T_ZERO || b == T_ZERO) p = T_ZERO;
    else p = T_VALUE;
    *neg = g->neg != n->neg;
    if (p == T_NAN || h == T_NAN || (p == T_INF && h == T_INF) || (p == T_ZERO && h == T_ZERO)) *kind = T_NAN;
    else if (p == T_INF) *kind = T_INF;
    else if (p == T_ZERO || h == T_INF) *kind = T_ZERO;
    else *kind = T_VALUE;
    if (*kind == T_NAN) *neg = 0;
    if (*kind != T_VALUE) return 0;
    int rc = dyad_mul_exact(A, &g->v, &n->v);
    if (!rc) rc = dyad_mul_exact(V, &x->v, &x->v);
    if (!rc) rc = dyad_mul_exact(t, &y->v, &y->v);
    return rc ? rc : dyad_add_exact(V, V, t);
}

typedef struct { /* one element's copies and the scratch for their terms */
    int which;
    const partfmt *pg, *px, *py;
    const unsigned char *g, *x, *y;
    int g_big, x_big, y_big;
    value gv, xv, yv;
    dyad A, V, t, u, s0, s1;
} hypot_copies;

static int copy_read(hypot_copies *s, size_t at, int *kind, int *neg) {
    int rc = part_read(&s->gv, s->pg, s->g, at, s->g_big);
    if (!rc) rc = part_read(&s->xv, s->px, s->x, at, s->x_big);
    if (!rc) rc = part_read(&s->yv, s->py, s->y, at, s->y_big);
    return rc ? rc : hypot_term(kind, neg, &s->A, &s->V, &s->t, s->which, &s->gv, &s->xv, &s->yv);
}

/* [sl, sh] encloses the sum of the finite terms A / sqrt(V) of copies first .. first + width - 1, at p bits */
static int copies_enclosure(dyad *sl, dyad *sh, hypot_copies *s, size_t first, size_t width, int64_t p) {
    int64_t wp = p + 64;
    for (size_t w = width; w; w >>= 1) wp++;
    int rc = dyad_set_si(sl, 0, 0);
    if (!rc) rc = dyad_set_si(sh, 0, 0);
    for (size_t c = 0; !rc && c < width; c++) {
        int kind, neg;
        if ((rc = copy_read(s, first + c, &kind, &neg)) || kind != T_VALUE) continue;
        /* A / sqrt(V): the root's ends exchanged for a negative A */
        int down = dyad_sign(&s->A) < 0;
        if ((rc = dyad_sqrt(&s->s0, &s->V, wp, 0)) || (rc = dyad_sqrt(&s->s1, &s->V, wp, 1)) || (rc = dyad_div(&s->t, &s->A, down ? &s->s0 : &s->s1, wp, 0)) ||
            (rc = dyad_div(&s->u, &s->A, down ? &s->s1 : &s->s0, wp, 1)) || (rc = dyad_add(sl, sl, &s->t, wp, 0)))
            break;
        rc = dyad_add(sh, sh, &s->u, wp, 1);
    }
    return rc;
}

/* An element written: a special value or a zero, or the encoding and entry interval_rounding found */
static int write_value(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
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

/* The sum of an element's finite terms where one enclosure leaves it undecided (foundations.md, Sums of square roots):
   equal V joined first, then the classes of the distinct ones; each class's C = sum of A root / V (root = sqrt(V_0 V))
   as N / D, the sum C sqrt(1 / V_0) over the classes: 0 where every C is 0, the one root sign(C) sqrt(N**2 / (D**2 V_0))
   where one C is not, and else irrational, its enclosure refined until it is decided. */
static int exact_sum(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, hypot_copies *s, size_t first, size_t width, int64_t p,
                     const floatfmt *out, size_t size, int rnd, int ovf, bigint *bits) {
    size_t slots = width ? width : 1, distinct = 0;
    dyad *Vd = malloc(slots * sizeof *Vd), *Ad = malloc(slots * sizeof *Ad), *N = malloc(slots * sizeof *N), *D = malloc(slots * sizeof *D);
    rootclasses rc_;
    rootclasses_init(&rc_);
    dyad num, den, sl, sh;
    dyad_init(&num);
    dyad_init(&den);
    dyad_init(&sl);
    dyad_init(&sh);
    int rc = 0, made = 0;
    if (!Vd || !Ad || !N || !D) {
        rc = EXACTREF_NOMEM;
        goto done;
    }
    for (size_t i = 0; i < slots; i++) {
        dyad_init(&Vd[i]);
        dyad_init(&Ad[i]);
        dyad_init(&N[i]);
        dyad_init(&D[i]);
    }
    made = 1;
    for (size_t c = 0; !rc && c < width; c++) {
        int kind, neg;
        if ((rc = copy_read(s, first + c, &kind, &neg)) || kind != T_VALUE) continue;
        size_t d = 0;
        while (d < distinct && dyad_cmp(&s->V, &Vd[d])) d++;
        if (d == distinct) {
            size_t q;
            if ((rc = dyad_copy(&Vd[d], &s->V)) || (rc = dyad_set_si(&Ad[d], 0, 0)) || (rc = rootclasses_add(&rc_, &q, &s->V))) break;
            distinct++;
        }
        rc = dyad_add_exact(&Ad[d], &Ad[d], &s->A);
    }
    for (size_t q = 0; !rc && q < rc_.classes; q++) {
        if (!(rc = dyad_set_si(&N[q], 0, 0))) rc = dyad_set_si(&D[q], 1, 0);
    }
    for (size_t d = 0; !rc && d < distinct; d++) {
        if (!Ad[d].m.n) continue;
        size_t q = rc_.cls[d];
        if ((rc = dyad_mul_exact(&N[q], &N[q], &Vd[d])) || (rc = dyad_mul_exact(&num, &Ad[d], &rc_.root[d])) || (rc = dyad_mul_exact(&num, &num, &D[q])) ||
            (rc = dyad_add_exact(&N[q], &N[q], &num)))
            break;
        rc = dyad_mul_exact(&D[q], &D[q], &Vd[d]);
    }
    if (rc) goto done;
    size_t nonzero = 0, one = 0;
    for (size_t q = 0; q < rc_.classes; q++) {
        if (N[q].m.n) {
            nonzero++;
            one = q;
        }
    }
    if (!nonzero) {
        rc = write_value(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, rnd == ROUND_TOWARD_NEGATIVE, bits, NULL);
    } else if (nonzero == 1) {
        if (!(rc = dyad_mul_exact(&num, &N[one], &N[one])) && !(rc = dyad_mul_exact(&den, &D[one], &D[one])) &&
            !(rc = dyad_mul_exact(&den, &den, &rc_.v[rc_.rep[one]])))
            rc = root_offset_store(enc, flags, mids, at, out, size, rnd, ovf, NULL, N[one].m.neg, &num, &den, 0);
    } else {
        entry e;
        int none = 1;
        for (int64_t q = 2 * p; !rc && none; q *= 2) {
            if ((rc = copies_enclosure(&sl, &sh, s, first, width, q))) break;
            if (dyad_cmp(&sl, &sh)) rc = interval_rounding(bits, &e, &none, out, rnd, ovf, &sl, &sh);
        }
        if (!rc) rc = write_value(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, 0, bits, &e);
    }
done:
    for (size_t i = 0; made && i < slots; i++) {
        dyad_free(&Vd[i]);
        dyad_free(&Ad[i]);
        dyad_free(&N[i]);
        dyad_free(&D[i]);
    }
    free(Vd);
    free(Ad);
    free(N);
    free(D);
    rootclasses_free(&rc_);
    dyad_free(&num);
    dyad_free(&den);
    dyad_free(&sl);
    dyad_free(&sh);
    return rc;
}

/* The reference of hypot's gradient (which 0: grad_x, 1: grad_y) for elements i0 .. i1 - 1, each over its `width`
   consecutive copies in g, x, and y: a term that is not finite makes the element their IEEE sum (NaN with a NaN term or
   infinities of both signs); else with reduction the exact sum of the terms, rounded once (+0 where it is 0, -0
   rounding toward -inf), decided by one enclosure or by exact_sum; without, the one term: a zero of its sign, or
   sign(A) sqrt(A**2 / V) by Lemma R (root_offset_store). */
int hypot_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int which, const partfmt *pg, const unsigned char *g,
                             int g_big, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big,
                             size_t width, int reduction, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf) {
    hypot_copies s = {.which = which, .pg = pg, .px = px, .py = py, .g = g, .x = x, .y = y, .g_big = g_big, .x_big = x_big, .y_big = y_big};
    value *vals[] = {&s.gv, &s.xv, &s.yv};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    dyad *ds[] = {&s.A, &s.V, &s.t, &s.u, &s.s0, &s.s1};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    dyad num, sl, sh;
    dyad_init(&num);
    dyad_init(&sl);
    dyad_init(&sh);
    bigint bits;
    big_init(&bits);
    int64_t first_p = (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32;
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t first = i * width, at = i - i0;
        int nan = 0, plus = 0, minus = 0, any = 0, kind, neg, zero_neg = 0;
        for (size_t c = 0; !rc && c < width; c++) {
            if ((rc = copy_read(&s, first + c, &kind, &neg))) break;
            nan |= kind == T_NAN;
            plus |= kind == T_INF && !neg;
            minus |= kind == T_INF && neg;
            any |= kind == T_VALUE;
            if (kind == T_ZERO) zero_neg = neg;
        }
        if (rc) break;
        if (nan || (plus && minus)) {
            rc = write_value(enc, flags, mids, at, out, size, rnd, ovf, VALUE_NAN, 0, &bits, NULL);
        } else if (plus || minus) {
            rc = write_value(enc, flags, mids, at, out, size, rnd, ovf, VALUE_INFINITE, minus, &bits, NULL);
        } else if (!any) {
            rc = write_value(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, reduction ? rnd == ROUND_TOWARD_NEGATIVE : zero_neg, &bits, NULL);
        } else if (!reduction) {
            /* the one term, A / sqrt(V) = sign(A) sqrt(A**2 / V) */
            if (!(rc = copy_read(&s, first, &kind, &neg)) && !(rc = dyad_mul_exact(&num, &s.A, &s.A)))
                rc = root_offset_store(enc, flags, mids, at, out, size, rnd, ovf, NULL, dyad_sign(&s.A) < 0, &num, &s.V, 0);
        } else {
            entry e;
            int none = 1;
            if ((rc = copies_enclosure(&sl, &sh, &s, first, width, first_p))) break;
            /* a point enclosure is a dyadic sum that may be a tie: left to exact_sum, as an undecided one is */
            if (dyad_cmp(&sl, &sh) && (rc = interval_rounding(&bits, &e, &none, out, rnd, ovf, &sl, &sh))) break;
            rc = none ? exact_sum(enc, flags, mids, at, &s, first, width, first_p, out, size, rnd, ovf, &bits)
                      : write_value(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, 0, &bits, &e);
        }
    }
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    dyad_free(&num);
    dyad_free(&sl);
    dyad_free(&sh);
    big_free(&bits);
    return rc;
}
