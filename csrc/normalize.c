/* rms_norm, layer_norm and batch_norm: the references of their outputs and gradients (internal;
   proofs/rms_norm.md, proofs/layer_norm.md, proofs/batch_norm.md). A row is the n elements that share one mean and
   one variance: a normalized slice, or a channel. With S1 = sum x and S2 = sum x**2 formed exactly,
     D_i = n x_i - S1 (n times the deviation)    and    T = n S2 - S1**2 (n**2 times the variance),
   every value is a dyadic offset plus a signed square root of a fraction of exact dyadics, which root.c's
   root_offset_store rounds by integers (foundations.md, Lemma R and A root beside a rational):
     NORM_RMS       w x_i / sqrt(S2 / n + eps)                 = sign sqrt(w**2 x_i**2 n / (S2 + n eps));
     NORM_CENTERED  b + w (x_i - mu) / sqrt(T / n**2 + eps)    = b + sign sqrt(w**2 D_i**2 / (T + n**2 eps));
     NORM_GIVEN     b + w (x_i - m) / sqrt(v + eps) for a given mean m and variance v per row.
   A weight or a bias is one per element of the row, or one per row (per_row). */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"

static void init_dyads(dyad **all, size_t n) {
    for (size_t i = 0; i < n; i++) dyad_init(all[i]);
}

static void free_dyads(dyad **all, size_t n) {
    for (size_t i = 0; i < n; i++) dyad_free(all[i]);
}

/* an optional array of values: element i, or the value 1 or 0 where there is none */
typedef struct {
    const partfmt *p;
    const unsigned char *data;
    int big;
} values;

static int value_at(value *v, const values *a, size_t i, int64_t absent) {
    if (a && a->data) return part_read(v, a->p, a->data, i, a->big);
    v->kind = VALUE_FINITE;
    v->neg = 0;
    return dyad_set_si(&v->v, absent, 0);
}

/* A value before its rounding: NaN, an infinity, a zero, or offset + s sqrt(num / den). */
#define Q_NAN 0
#define Q_INF 1
#define Q_ZERO 2
#define Q_ROOT 3
typedef struct {
    int kind, neg;
    dyad num; /* the radicand's numerator, over the row's denominator */
} quantity;

/* q = q * w by IEEE 754's rules: a root's radicand takes w**2 */
static int times_value(quantity *q, const value *w, dyad *t) {
    int w_zero = w->kind == VALUE_FINITE && !w->v.m.n;
    if (q->kind == Q_NAN || w->kind == VALUE_NAN || (w->kind == VALUE_INFINITE && q->kind == Q_ZERO) || (w_zero && q->kind == Q_INF)) {
        q->kind = Q_NAN;
        return 0;
    }
    q->neg = (q->neg != 0) != (w->neg != 0);
    if (w->kind == VALUE_INFINITE || q->kind == Q_INF) {
        q->kind = Q_INF;
    } else if (w_zero || q->kind == Q_ZERO) {
        q->kind = Q_ZERO;
    } else {
        int rc = dyad_mul_exact(t, &w->v, &w->v);
        return rc ? rc : dyad_mul_exact(&q->num, &q->num, t);
    }
    return 0;
}

typedef struct {
    unsigned char *enc, *fl, *mid;
    const floatfmt *out;
    size_t size;
    int rnd, ovf;
    bigint bits, zero;
} writer;

static int write_special(writer *o, size_t at, int kind, int neg) {
    entry e;
    int rc = floatfmt_encode(&o->bits, o->out, kind, neg, &o->zero, 0, o->rnd, o->ovf);
    if (!rc) rc = entry_value(&e, kind, neg, &o->zero, 0);
    if (!rc) {
        bytes_store(o->enc + at * o->size, o->size, &o->bits);
        o->fl[at] = e.flag;
        memcpy(o->mid + at * ENTRY_WIDTH, e.mid, ENTRY_WIDTH);
    }
    return rc;
}

/* q + b written, b a value (the bias) or NULL, den the row's denominator */
static int write_quantity(writer *o, size_t at, const quantity *q, const value *b, const dyad *den) {
    int b_zero = !b || (b->kind == VALUE_FINITE && !b->v.m.n);
    if (q->kind == Q_NAN || (b && b->kind == VALUE_NAN) || (b && b->kind == VALUE_INFINITE && q->kind == Q_INF && (b->neg != 0) != (q->neg != 0)))
        return write_special(o, at, VALUE_NAN, 0);
    if (b && b->kind == VALUE_INFINITE) return write_special(o, at, VALUE_INFINITE, b->neg);
    if (q->kind == Q_INF) return write_special(o, at, VALUE_INFINITE, q->neg);
    /* a zero sum of zeros: of their common sign, else +0, or -0 rounding toward negative */
    int zero_neg = !b ? q->neg : (q->neg && b->neg) ? 1 : (!q->neg && !b->neg) ? 0 : o->rnd == ROUND_TOWARD_NEGATIVE;
    if (q->kind == Q_ZERO) {
        dyad none;
        dyad_init(&none);
        int rc = root_offset_store(o->enc, o->fl, o->mid, at, o->out, o->size, o->rnd, o->ovf, b_zero ? NULL : &b->v, 0, &none, den, zero_neg);
        dyad_free(&none);
        return rc;
    }
    return root_offset_store(o->enc, o->fl, o->mid, at, o->out, o->size, o->rnd, o->ovf, b_zero ? NULL : &b->v, q->neg, &q->num, den,
                             o->rnd == ROUND_TOWARD_NEGATIVE);
}

/* One row's exact sums. state: 0 finite, 1 an infinity among the elements and no NaN, 2 a NaN. With the given
   statistics (NORM_GIVEN) the elements are not read, as each output takes its own element alone: state is 2 for
   statistics that make every value NaN and 3 for a variance of +inf. */
typedef struct {
    dyad S1, S2, T, den, nd;
    int state, den_sign;
} moments;

static int row_moments(moments *m, int mode, const partfmt *px, const unsigned char *x, int x_big, size_t at, size_t n, const dyad *eps,
                       const value *given_mean, const value *given_var, value *v, dyad *t) {
    int rc = dyad_set_si(&m->S1, 0, 0);
    if (!rc) rc = dyad_set_si(&m->S2, 0, 0);
    if (!rc) rc = dyad_set_si(&m->nd, (int64_t)n, 0);
    m->state = 0;
    for (size_t j = 0; !rc && mode != NORM_GIVEN && j < n; j++) {
        if ((rc = part_read(v, px, x, at + j, x_big))) break;
        if (v->kind == VALUE_NAN) m->state = 2;
        else if (v->kind == VALUE_INFINITE) m->state = m->state > 1 ? 2 : 1;
        else if (!(rc = dyad_add_exact(&m->S1, &m->S1, &v->v)) && !(rc = dyad_mul_exact(t, &v->v, &v->v)))
            rc = dyad_add_exact(&m->S2, &m->S2, t);
    }
    if (rc) return rc;
    if (mode == NORM_RMS) {
        /* S2 + n eps */
        if (!(rc = dyad_mul_exact(t, &m->nd, eps))) rc = dyad_add_exact(&m->den, &m->S2, t);
    } else if (mode == NORM_CENTERED) {
        /* T + n**2 eps */
        if (!(rc = dyad_mul_exact(&m->T, &m->nd, &m->S2)) && !(rc = dyad_mul_exact(t, &m->S1, &m->S1)) && !(rc = dyad_neg(t, t)) &&
            !(rc = dyad_add_exact(&m->T, &m->T, t)) && !(rc = dyad_mul_exact(t, &m->nd, &m->nd)) && !(rc = dyad_mul_exact(t, t, eps)))
            rc = dyad_add_exact(&m->den, &m->T, t);
    } else {
        /* v + eps, of the given statistics */
        rc = dyad_set_si(&m->den, 1, 0);
        if (given_mean->kind == VALUE_NAN || given_var->kind == VALUE_NAN || (given_var->kind == VALUE_INFINITE && given_var->neg)) m->state = 2;
        else if (given_var->kind == VALUE_INFINITE) m->state = m->state > 1 ? 2 : 3; /* 3: the root is +0 */
        else if (!rc) rc = dyad_add_exact(&m->den, &given_var->v, eps);
    }
    m->den_sign = dyad_sign(&m->den);
    return rc;
}

/* q = q / sqrt(v + eps) for the given statistics by IEEE 754's rules: the reciprocal root is NaN for statistics
   that make it so or v + eps < 0, +inf for v + eps = 0, +0 for a variance of +inf, and else the root over the row's
   denominator, which q's radicand keeps. */
static void over_given_root(quantity *q, const moments *m) {
    int nan = m->state == 2 || (m->state != 3 && m->den_sign < 0), inf = m->state != 3 && !m->den_sign, zero = m->state == 3;
    if (q->kind == Q_NAN || nan || (inf && q->kind == Q_ZERO) || (zero && q->kind == Q_INF)) q->kind = Q_NAN;
    else if (inf) q->kind = Q_INF;
    else if (zero) q->kind = Q_ZERO;
}

/* The core of element x of a row: x_i (rms), or its deviation, times the root's reciprocal; q->num over m->den. */
static int core(quantity *q, int mode, const moments *m, const value *xv, const value *given_mean, dyad *t) {
    q->neg = 0;
    if (m->state == 2 || xv->kind == VALUE_NAN) {
        q->kind = Q_NAN;
        return 0;
    }
    if (mode == NORM_RMS) {
        /* an infinite element makes the root's reciprocal 0: NaN there, and a zero at the finite ones */
        if (m->state == 1) {
            q->kind = xv->kind == VALUE_INFINITE ? Q_NAN : Q_ZERO;
            q->neg = xv->neg;
            return 0;
        }
        if (m->den_sign < 0 || (!m->den_sign && !xv->v.m.n)) {
            q->kind = Q_NAN; /* the root of a negative number, or 0 times an infinity */
            return 0;
        }
        q->neg = xv->neg;
        q->kind = !xv->v.m.n ? Q_ZERO : !m->den_sign ? Q_INF : Q_ROOT;
        if (q->kind != Q_ROOT) return 0;
        int rc = dyad_mul_exact(t, &xv->v, &xv->v);
        return rc ? rc : dyad_mul_exact(&q->num, t, &m->nd);
    }
    if (mode == NORM_CENTERED) {
        if (m->state || m->den_sign < 0) {
            q->kind = Q_NAN; /* a mean or a variance that is not finite */
            return 0;
        }
        /* D = n x - S1 */
        int rc = dyad_mul_exact(t, &xv->v, &m->nd);
        if (!rc && !(rc = dyad_neg(&q->num, &m->S1))) rc = dyad_add_exact(t, t, &q->num);
        if (rc) return rc;
        q->neg = t->m.n && t->m.neg;
        if (!m->den_sign && !t->m.n) q->kind = Q_NAN; /* 0 times an infinity */
        else q->kind = !t->m.n ? Q_ZERO : !m->den_sign ? Q_INF : Q_ROOT;
        return q->kind == Q_ROOT ? dyad_mul_exact(&q->num, t, t) : 0;
    }
    /* the given statistics: (x - mean) / sqrt(v + eps), the difference by IEEE 754's rules */
    int rc = 0;
    if (xv->kind == VALUE_INFINITE && given_mean->kind == VALUE_INFINITE && xv->neg == given_mean->neg) {
        q->kind = Q_NAN; /* inf - inf */
        return 0;
    }
    if (xv->kind == VALUE_INFINITE || given_mean->kind == VALUE_INFINITE) {
        q->kind = Q_INF;
        q->neg = xv->kind == VALUE_INFINITE ? xv->neg : !given_mean->neg;
    } else if (!(rc = dyad_neg(t, &given_mean->v)) && !(rc = dyad_add_exact(t, &xv->v, t))) {
        q->neg = t->m.n ? t->m.neg : 0;
        q->kind = t->m.n ? Q_ROOT : Q_ZERO;
    }
    if (rc || (q->kind == Q_ROOT && (rc = dyad_mul_exact(&q->num, t, t)))) return rc;
    over_given_root(q, m);
    return 0;
}

/* The outputs of rows r0 .. r1 - 1 of n elements each (x holds rows of n), an output per element. w and b hold
   the weight and the bias (data NULL for none; a bias only beside a mean), each per element of the row or, with
   per_row, per row; mean and var the given statistics per row (NORM_GIVEN); eps is taken by its exact value. */
int norm_reference(unsigned char *enc, unsigned char *fl, unsigned char *mid, int mode, const partfmt *px, const unsigned char *x, int x_big,
                   size_t r0, size_t r1, size_t n, const partfmt *pw, const unsigned char *w, int w_big, const unsigned char *b, int b_big,
                   int per_row, const unsigned char *mean, const unsigned char *var, int stats_big, const dyad *eps, const floatfmt *out,
                   size_t size, int rnd, int ovf) {
    writer o = {.enc = enc, .fl = fl, .mid = mid, .out = out, .size = size, .rnd = rnd, .ovf = ovf};
    big_init(&o.bits);
    big_init(&o.zero);
    moments m;
    dyad t;
    dyad *all[] = {&m.S1, &m.S2, &m.T, &m.den, &m.nd, &t};
    init_dyads(all, sizeof all / sizeof *all);
    value xv, wv, bv, gm, gv;
    value *vals[] = {&xv, &wv, &bv, &gm, &gv};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    quantity q;
    dyad_init(&q.num);
    values ws = {pw, w, w_big}, bs = {pw, b, b_big};
    int rc = 0;
    for (size_t r = r0; !rc && r < r1; r++) {
        if (mode == NORM_GIVEN && ((rc = part_read(&gm, pw, mean, r, stats_big)) || (rc = part_read(&gv, pw, var, r, stats_big)))) break;
        if ((rc = row_moments(&m, mode, px, x, x_big, r * n, n, eps, &gm, &gv, &xv, &t))) break;
        for (size_t j = 0; !rc && j < n; j++) {
            size_t which = per_row ? r : j;
            if ((rc = part_read(&xv, px, x, r * n + j, x_big)) || (rc = core(&q, mode, &m, &xv, &gm, &t)) || (rc = value_at(&wv, &ws, which, 1)) ||
                (rc = times_value(&q, &wv, &t)))
                break;
            if (b && (rc = value_at(&bv, &bs, which, 0))) break;
            rc = write_quantity(&o, (r - r0) * n + j, &q, b ? &bv : NULL, &m.den);
        }
    }
    big_free(&o.bits);
    big_free(&o.zero);
    free_dyads(all, sizeof all / sizeof *all);
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    dyad_free(&q.num);
    return rc;
}

/* The gradient of the input for rows r0 .. r1 - 1, an output per element, for the output's gradient g (rows of n).
   With gw_i = g_i w_i, B = sum gw and C = sum gw_i D_i (or sum gw_i x_i for rms) over the row, all exact:
     NORM_RMS       (gw_i V - x_i C) / (n**(1/2) ...): sign sqrt(Q**2 n / V**3),  Q = gw_i V - x_i C,  V = S2 + n eps;
     NORM_CENTERED  sign sqrt(Q**2 / V**3),  Q = (n gw_i - B) V - D_i C,  V = T + n**2 eps;
     NORM_GIVEN     g_i w / sqrt(v + eps), each element by IEEE 754's rules on its own g_i.
   Else a row with a value that is not finite among its elements, gradients or weights, or with V <= 0, is NaN. */
int norm_gradient_reference(unsigned char *enc, unsigned char *fl, unsigned char *mid, int mode, const partfmt *px, const unsigned char *x,
                            int x_big, const unsigned char *g, int g_big, size_t r0, size_t r1, size_t n, const partfmt *pw,
                            const unsigned char *w, int w_big, int per_row, const unsigned char *var, int stats_big, const dyad *eps,
                            const floatfmt *out, size_t size, int rnd, int ovf) {
    writer o = {.enc = enc, .fl = fl, .mid = mid, .out = out, .size = size, .rnd = rnd, .ovf = ovf};
    big_init(&o.bits);
    big_init(&o.zero);
    moments m;
    dyad t, u, B, C, V3, Q, num;
    dyad *all[] = {&m.S1, &m.S2, &m.T, &m.den, &m.nd, &t, &u, &B, &C, &V3, &Q, &num};
    init_dyads(all, sizeof all / sizeof *all);
    size_t slots = n ? n : 1;
    dyad *gw = malloc(slots * sizeof *gw);
    value xv, wv, gv, sv, zero;
    value *vals[] = {&xv, &wv, &gv, &sv, &zero};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    for (size_t j = 0; gw && j < slots; j++) dyad_init(&gw[j]);
    quantity q;
    dyad_init(&q.num);
    values ws = {pw, w, w_big};
    zero.kind = VALUE_FINITE;
    zero.neg = 0;
    int rc = gw ? 0 : EXACTREF_NOMEM;
    for (size_t r = r0; !rc && r < r1; r++) {
        int bad = 0;
        if (mode == NORM_GIVEN && (rc = part_read(&sv, pw, var, r, stats_big))) break;
        if ((rc = row_moments(&m, mode, px, x, x_big, r * n, n, eps, &zero, &sv, &xv, &t)) || (rc = dyad_set_si(&B, 0, 0)) || (rc = dyad_set_si(&C, 0, 0)))
            break;
        if (mode == NORM_GIVEN) {
            /* the reciprocal root, times g_i, times w */
            for (size_t j = 0; !rc && j < n; j++) {
                q.kind = Q_ROOT;
                q.neg = 0;
                if ((rc = dyad_set_si(&q.num, 1, 0)) || (rc = part_read(&gv, px, g, r * n + j, g_big)) || (rc = value_at(&wv, &ws, per_row ? r : j, 1)))
                    break;
                over_given_root(&q, &m);
                if (!(rc = times_value(&q, &gv, &t)) && !(rc = times_value(&q, &wv, &t))) rc = write_quantity(&o, (r - r0) * n + j, &q, NULL, &m.den);
            }
            continue;
        }
        bad = m.state != 0 || m.den_sign <= 0;
        for (size_t j = 0; !rc && !bad && j < n; j++) {
            if ((rc = part_read(&gv, px, g, r * n + j, g_big)) || (rc = value_at(&wv, &ws, per_row ? r : j, 1))) break;
            if (gv.kind != VALUE_FINITE || wv.kind != VALUE_FINITE) {
                bad = 1;
                break;
            }
            if ((rc = dyad_mul_exact(&gw[j], &gv.v, &wv.v)) || (rc = part_read(&xv, px, x, r * n + j, x_big)) || (rc = dyad_add_exact(&B, &B, &gw[j])))
                break;
            if (mode == NORM_CENTERED) {
                if ((rc = dyad_mul_exact(&t, &xv.v, &m.nd)) || (rc = dyad_neg(&u, &m.S1)) || (rc = dyad_add_exact(&t, &t, &u))) break;
            } else if ((rc = dyad_copy(&t, &xv.v))) {
                break;
            }
            if (!(rc = dyad_mul_exact(&t, &t, &gw[j]))) rc = dyad_add_exact(&C, &C, &t);
        }
        if (rc) break;
        if (!bad && !(rc = dyad_mul_exact(&V3, &m.den, &m.den))) rc = dyad_mul_exact(&V3, &V3, &m.den);
        for (size_t j = 0; !rc && j < n; j++) {
            size_t at = (r - r0) * n + j;
            if (bad) {
                rc = write_special(&o, at, VALUE_NAN, 0);
                continue;
            }
            if ((rc = part_read(&xv, px, x, r * n + j, x_big))) break;
            if (mode == NORM_CENTERED) {
                /* (n gw - B) V - D C */
                if ((rc = dyad_mul_exact(&Q, &gw[j], &m.nd)) || (rc = dyad_neg(&u, &B)) || (rc = dyad_add_exact(&Q, &Q, &u)) ||
                    (rc = dyad_mul_exact(&Q, &Q, &m.den)) || (rc = dyad_mul_exact(&t, &xv.v, &m.nd)) || (rc = dyad_neg(&u, &m.S1)) ||
                    (rc = dyad_add_exact(&t, &t, &u)) || (rc = dyad_mul_exact(&t, &t, &C)) || (rc = dyad_neg(&t, &t)))
                    break;
                rc = dyad_add_exact(&Q, &Q, &t);
            } else {
                /* gw V - x C */
                if ((rc = dyad_mul_exact(&Q, &gw[j], &m.den)) || (rc = dyad_mul_exact(&t, &xv.v, &C)) || (rc = dyad_neg(&t, &t))) break;
                rc = dyad_add_exact(&Q, &Q, &t);
            }
            if (rc) break;
            if (!Q.m.n) {
                rc = write_special(&o, at, VALUE_FINITE, rnd == ROUND_TOWARD_NEGATIVE);
                continue;
            }
            if ((rc = dyad_mul_exact(&num, &Q, &Q))) break;
            if (mode == NORM_RMS && (rc = dyad_mul_exact(&num, &num, &m.nd))) break;
            rc = root_offset_store(enc, fl, mid, at, out, size, rnd, ovf, NULL, Q.m.neg, &num, &V3, 0);
        }
    }
    for (size_t j = 0; gw && j < slots; j++) dyad_free(&gw[j]);
    free(gw);
    big_free(&o.bits);
    big_free(&o.zero);
    free_dyads(all, sizeof all / sizeof *all);
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    dyad_free(&q.num);
    return rc;
}

/* The rows' denominators and sums that the weight's per-column sums of roots share: made once, by norm_rows_fill
   over tiles of rows, for every call over the columns. */
int norm_rows_init(norm_rows *s, size_t rows) {
    size_t slots = rows ? rows : 1;
    s->rows = rows;
    s->den = malloc(slots * sizeof *s->den);
    s->S1 = malloc(slots * sizeof *s->S1);
    s->bad = calloc(slots, 1);
    if (!s->den || !s->S1 || !s->bad) {
        free(s->den);
        free(s->S1);
        free(s->bad);
        s->den = s->S1 = NULL;
        s->bad = NULL;
        return EXACTREF_NOMEM;
    }
    for (size_t r = 0; r < slots; r++) {
        dyad_init(&s->den[r]);
        dyad_init(&s->S1[r]);
    }
    return 0;
}

void norm_rows_free(norm_rows *s) {
    for (size_t r = 0; s->den && r < (s->rows ? s->rows : 1); r++) {
        dyad_free(&s->den[r]);
        dyad_free(&s->S1[r]);
    }
    free(s->den);
    free(s->S1);
    free(s->bad);
    s->den = s->S1 = NULL;
    s->bad = NULL;
}

/* rows r0 .. r1 - 1 of s from x (rows of n): each row's V and S1, and whether it has a value that is not finite or
   V <= 0 */
int norm_rows_fill(norm_rows *s, int mode, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n, const dyad *eps) {
    moments m;
    dyad t;
    dyad *all[] = {&m.S1, &m.S2, &m.T, &m.den, &m.nd, &t};
    init_dyads(all, sizeof all / sizeof *all);
    value xv, gm, sv;
    value *vals[] = {&xv, &gm, &sv};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    int rc = 0;
    for (size_t r = r0; !rc && r < r1; r++) {
        if ((rc = row_moments(&m, mode, px, x, x_big, r * n, n, eps, &gm, &sv, &xv, &t)) || (rc = dyad_copy(&s->den[r], &m.den))) break;
        rc = dyad_copy(&s->S1[r], &m.S1);
        s->bad[r] = m.state != 0 || m.den_sign <= 0;
    }
    free_dyads(all, sizeof all / sizeof *all);
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    return rc;
}

/* The per-column sums of roots over the rows of s. */
typedef struct {
    int mode, x_big, g_big, nan; /* nan: a row has a value that is not finite, or V <= 0 */
    const partfmt *px;
    const unsigned char *x, *g;
    size_t rows, n, span; /* span: the row's elements an output column sums (group_norm's channel: H W) */
    const dyad *den, *S1;
    dyad nd;
} columns;

static int columns_init(columns *k, int mode, const partfmt *px, const unsigned char *x, int x_big, const unsigned char *g, int g_big,
                        const norm_rows *s, size_t n, size_t span) {
    k->mode = mode, k->px = px, k->x = x, k->x_big = x_big, k->g = g, k->g_big = g_big, k->rows = s->rows, k->n = n, k->nan = 0;
    k->span = span ? span : 1;
    k->den = s->den, k->S1 = s->S1;
    for (size_t r = 0; r < s->rows; r++) k->nan |= s->bad[r];
    dyad_init(&k->nd);
    return dyad_set_si(&k->nd, (int64_t)n, 0);
}

/* c = row r's coefficient in output column j: over the row's elements j span .. (j + 1) span - 1, the sum of g times
   the element (rms), or times n x - S1. *finite is 0 where a g is not finite. */
static int column_term(dyad *c, int *finite, const columns *k, size_t r, size_t j, value *gv, value *xv, dyad *u) {
    int rc = dyad_set_si(c, 0, 0);
    dyad t;
    dyad_init(&t);
    *finite = 1;
    for (size_t s = 0; !rc && s < k->span; s++) {
        size_t at = r * k->n + j * k->span + s;
        if ((rc = part_read(gv, k->px, k->g, at, k->g_big)) || (rc = part_read(xv, k->px, k->x, at, k->x_big))) break;
        if (gv->kind != VALUE_FINITE) {
            *finite = 0;
            break;
        }
        if (k->mode == NORM_CENTERED) {
            if ((rc = dyad_mul_exact(&t, &xv->v, &k->nd)) || (rc = dyad_neg(u, &k->S1[r])) || (rc = dyad_add_exact(&t, &t, u))) break;
        } else if ((rc = dyad_copy(&t, &xv->v))) {
            break;
        }
        if (!(rc = dyad_mul_exact(&t, &t, &gv->v))) rc = dyad_add_exact(c, c, &t);
    }
    dyad_free(&t);
    return rc;
}

/* [sl, sh] encloses column j's sum over the rows of c sqrt(K / V), K = n for rms and 1 else, at p bits. *nan where a
   gradient is not finite; *any where a term is not 0. */
static int column_enclosure(dyad *sl, dyad *sh, int *nan, int *any, const columns *k, size_t j, int64_t p, value *gv, value *xv) {
    dyad c, t, u, lo, hi;
    dyad *all[] = {&c, &t, &u, &lo, &hi};
    init_dyads(all, sizeof all / sizeof *all);
    int64_t wp = p + 64;
    int rc, finite;
    *nan = *any = 0;
    if ((rc = dyad_set_si(sl, 0, 0)) || (rc = dyad_set_si(sh, 0, 0))) goto done;
    for (size_t r = 0; !rc && r < k->rows; r++) {
        if ((rc = column_term(&c, &finite, k, r, j, gv, xv, &u))) break;
        if (!finite) {
            *nan = 1;
            break;
        }
        if (!c.m.n) continue;
        *any = 1;
        /* c / sqrt(V) = c sqrt(1 / V), times sqrt(n) for rms: sqrt(K / V) enclosed at p bits */
        if ((rc = k->mode == NORM_RMS ? dyad_copy(&t, &k->nd) : dyad_set_si(&t, 1, 0))) break;
        if ((rc = dyad_div(&u, &t, &k->den[r], wp, 0)) || (rc = dyad_sqrt(&lo, &u, wp, 0)) || (rc = dyad_div(&u, &t, &k->den[r], wp, 1)) ||
            (rc = dyad_sqrt(&hi, &u, wp, 1)))
            break;
        int down = c.m.neg;
        if ((rc = dyad_mul(&t, &c, down ? &hi : &lo, wp, 0)) || (rc = dyad_mul(&u, &c, down ? &lo : &hi, wp, 1)) || (rc = dyad_add(sl, sl, &t, wp, 0))) break;
        rc = dyad_add(sh, sh, &u, wp, 1);
    }
done:
    free_dyads(all, sizeof all / sizeof *all);
    return rc;
}

/* The gradient of the weight. With per_row (a weight per row: batch_norm) an output per row r0 .. r1 - 1, the one
   root sign sqrt(A**2 / V), A the row's exact sum of g_i times its deviation (n times it for NORM_CENTERED, whose V
   takes that up); for NORM_GIVEN A is formed by IEEE 754's rules element by element, each term g_i (x_i - m), and is
   then divided by sqrt(v + eps) by them. Else an output per element j0 .. j1 - 1 of the row, the sum over the rows
   of s of g_ij c_ij / sqrt(V_i), c the element (rms, with a factor sqrt(n)) or n times its deviation: a sum of
   square roots of different fractions, enclosed once at the first precision and rounded where that decides its
   sign and its unit interval; undecided[j - j0] is 1 where it does not (a placeholder +0 is written), and
   norm_weight_gradient_exact decides those. Else a row or a column with a value that is not finite, or a row with
   V <= 0, is NaN. */
int norm_weight_gradient_reference(unsigned char *enc, unsigned char *fl, unsigned char *mid, int mode, const partfmt *px, const unsigned char *x,
                                   int x_big, const unsigned char *g, int g_big, const norm_rows *s, size_t n, int per_row, size_t i0, size_t i1,
                                   const partfmt *pw, const unsigned char *mean, const unsigned char *var, int stats_big, const dyad *eps,
                                   const floatfmt *out, size_t size, int rnd, int ovf, unsigned char *undecided, size_t span) {
    writer o = {.enc = enc, .fl = fl, .mid = mid, .out = out, .size = size, .rnd = rnd, .ovf = ovf};
    big_init(&o.bits);
    big_init(&o.zero);
    moments m;
    dyad t, u, A, num;
    dyad *all[] = {&m.S1, &m.S2, &m.T, &m.den, &m.nd, &t, &u, &A, &num};
    init_dyads(all, sizeof all / sizeof *all);
    value xv, gv, gm, sv;
    value *vals[] = {&xv, &gv, &gm, &sv};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    quantity q;
    dyad_init(&q.num);
    int rc = 0;
    if (per_row) {
        for (size_t r = i0; !rc && r < i1; r++) {
            /* bad: a term is NaN; pos, neg: a term is +inf, -inf (NORM_GIVEN) */
            int bad = 0, pos = 0, neg = 0;
            if (mode == NORM_GIVEN && ((rc = part_read(&gm, pw, mean, r, stats_big)) || (rc = part_read(&sv, pw, var, r, stats_big)))) break;
            if ((rc = row_moments(&m, mode, px, x, x_big, r * n, n, eps, &gm, &sv, &xv, &t)) || (rc = dyad_set_si(&A, 0, 0))) break;
            bad = mode == NORM_GIVEN ? m.state == 2 : m.state != 0 || m.den_sign <= 0;
            for (size_t j = 0; !rc && !bad && j < n; j++) {
                if ((rc = part_read(&gv, px, g, r * n + j, g_big)) || (rc = part_read(&xv, px, x, r * n + j, x_big))) break;
                if (mode == NORM_GIVEN) {
                    /* g (x - m), the difference by IEEE 754's rules (a NaN mean is state 2) */
                    int d_inf = xv.kind == VALUE_INFINITE || gm.kind == VALUE_INFINITE;
                    if (gv.kind == VALUE_NAN || xv.kind == VALUE_NAN || (xv.kind == VALUE_INFINITE && gm.kind == VALUE_INFINITE && xv.neg == gm.neg)) {
                        bad = 1; /* a NaN, or inf - inf */
                        break;
                    }
                    int d_neg = xv.kind == VALUE_INFINITE ? xv.neg : !gm.neg;
                    if (!d_inf && (!(rc = dyad_neg(&u, &gm.v)) && !(rc = dyad_add_exact(&t, &xv.v, &u)))) d_neg = t.m.n && t.m.neg;
                    if (rc) break;
                    if (d_inf || gv.kind == VALUE_INFINITE) {
                        /* an infinity times 0 is NaN, else an infinity of the product's sign */
                        if ((gv.kind == VALUE_FINITE && !gv.v.m.n) || (!d_inf && !t.m.n)) bad = 1;
                        else if ((gv.neg != 0) != (d_neg != 0)) neg = 1;
                        else pos = 1;
                        continue;
                    }
                } else if (gv.kind != VALUE_FINITE) {
                    bad = 1;
                    break;
                } else if (mode == NORM_CENTERED) {
                    if ((rc = dyad_mul_exact(&t, &xv.v, &m.nd)) || (rc = dyad_neg(&u, &m.S1)) || (rc = dyad_add_exact(&t, &t, &u))) break;
                } else if ((rc = dyad_copy(&t, &xv.v))) {
                    break;
                }
                if (!(rc = dyad_mul_exact(&t, &t, &gv.v))) rc = dyad_add_exact(&A, &A, &t);
            }
            if (rc) break;
            if (mode == NORM_GIVEN) {
                /* A over the reciprocal root: NaN with a NaN term or infinities of both signs; an infinity; a zero sum */
                q.kind = bad || (pos && neg) ? Q_NAN : pos || neg ? Q_INF : A.m.n ? Q_ROOT : Q_ZERO;
                q.neg = q.kind == Q_INF ? neg : q.kind == Q_ROOT ? A.m.neg : rnd == ROUND_TOWARD_NEGATIVE;
                if (q.kind == Q_ROOT && (rc = dyad_mul_exact(&q.num, &A, &A))) break;
                over_given_root(&q, &m);
                rc = write_quantity(&o, r - i0, &q, NULL, &m.den);
            } else if (bad) {
                rc = write_special(&o, r - i0, VALUE_NAN, 0);
            } else if (!A.m.n) {
                rc = write_special(&o, r - i0, VALUE_FINITE, rnd == ROUND_TOWARD_NEGATIVE);
            } else if (!(rc = dyad_mul_exact(&num, &A, &A)) && !(mode == NORM_RMS && (rc = dyad_mul_exact(&num, &num, &m.nd)))) {
                rc = root_offset_store(enc, fl, mid, r - i0, out, size, rnd, ovf, NULL, A.m.neg, &num, &m.den, 0);
            }
        }
        goto done;
    }
    {
        /* per column: one enclosure of each column's sum of roots */
        columns k;
        dyad sl, sh;
        dyad_init(&sl);
        dyad_init(&sh);
        entry e;
        int64_t first = (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32;
        rc = columns_init(&k, mode, px, x, x_big, g, g_big, s, n, span);
        for (size_t j = i0; !rc && j < i1; j++) {
            int nan = k.nan, none = 1, any = 0;
            undecided[j - i0] = 0;
            if (!nan && (rc = column_enclosure(&sl, &sh, &nan, &any, &k, j, first, &gv, &xv))) break;
            if (nan || !any) {
                rc = write_special(&o, j - i0, nan ? VALUE_NAN : VALUE_FINITE, 0);
                continue;
            }
            /* an enclosure that is one point is the value itself, a dyadic that may be a tie: interval_rounding is for
               a value strictly inside, which every other enclosure here has (an inexact step moves both ends) */
            if (dyad_cmp(&sl, &sh) && (rc = interval_rounding(&o.bits, &e, &none, out, rnd, ovf, &sl, &sh))) break;
            if (none) {
                undecided[j - i0] = 1;
                rc = write_special(&o, j - i0, VALUE_FINITE, 0);
                continue;
            }
            bytes_store(enc + (j - i0) * size, size, &o.bits);
            fl[j - i0] = e.flag;
            memcpy(mid + (j - i0) * ENTRY_WIDTH, e.mid, ENTRY_WIDTH);
        }
        dyad_free(&k.nd);
        dyad_free(&sl);
        dyad_free(&sh);
    }
done:
    big_free(&o.bits);
    big_free(&o.zero);
    free_dyads(all, sizeof all / sizeof *all);
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    dyad_free(&q.num);
    return rc;
}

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

/* The weight's gradient for the columns j < n with only[j] set, which one enclosure left undecided: an output per
   such column, in order. The sum over the rows of c_r sqrt(K / V_r) is decided exactly by classes of roots
   (foundations.md, Sums of square roots): rows r and r' are in one class where V_r V_r' is the square of a rational,
   and then sqrt(K / V_r) = sqrt(K / V_0) sqrt(V_0 V_r) / V_r for the class's first row 0, so the class's terms sum
   to a rational C times sqrt(K / V_0). Roots of different classes are linearly independent over the rationals, and
   at most one class has a rational root. So the sum is 0 where every C is 0 (+0, or -0 rounding toward negative);
   with one C not 0 it is the single root sign(C) sqrt(C**2 K / V_0), rounded as root_offset_store rounds one; with
   more it is irrational, and its enclosure is refined until it is decided, which always ends. The classes depend
   on the rows alone and are formed once. */
int norm_weight_gradient_exact(unsigned char *enc, unsigned char *fl, unsigned char *mid, int mode, const partfmt *px, const unsigned char *x,
                               int x_big, const unsigned char *g, int g_big, const norm_rows *s, size_t n, const unsigned char *only,
                               const floatfmt *out, size_t size, int rnd, int ovf, size_t span) {
    writer o = {.enc = enc, .fl = fl, .mid = mid, .out = out, .size = size, .rnd = rnd, .ovf = ovf};
    big_init(&o.bits);
    big_init(&o.zero);
    columns k;
    size_t rows = s->rows, slots = rows ? rows : 1, distinct = 0, classes = 0;
    /* by row: its distinct denominator. By distinct denominator: a row that has it, its key, its class, and
       sqrt(V_0 V) for its class's first. By class: its first distinct denominator. */
    size_t *group = malloc(slots * sizeof *group), *row_of = malloc(slots * sizeof *row_of), *cls = malloc(slots * sizeof *cls),
           *rep = malloc(slots * sizeof *rep);
    int *key = malloc(slots * sizeof *key);
    dyad *root = malloc(slots * sizeof *root), *A = malloc(slots * sizeof *A), *N = malloc(slots * sizeof *N), *D = malloc(slots * sizeof *D);
    dyad c, t, u, sl, sh, num, den;
    dyad *all[] = {&c, &t, &u, &sl, &sh, &num, &den};
    init_dyads(all, sizeof all / sizeof *all);
    value gv, xv;
    dyad_init(&gv.v);
    dyad_init(&xv.v);
    entry e;
    int rc = 0, made = 0;
    if (!group || !row_of || !cls || !rep || !key || !root || !A || !N || !D) {
        rc = EXACTREF_NOMEM;
        goto done;
    }
    for (size_t i = 0; i < slots; i++) {
        dyad_init(&root[i]);
        dyad_init(&A[i]);
        dyad_init(&N[i]);
        dyad_init(&D[i]);
    }
    made = 1;
    rc = columns_init(&k, mode, px, x, x_big, g, g_big, s, n, span);
    /* equal denominators joined by comparison, then the classes of the distinct ones */
    for (size_t r = 0; !rc && !k.nan && r < rows; r++) {
        size_t d = 0;
        while (d < distinct && dyad_cmp(&k.den[r], &k.den[row_of[d]])) d++;
        group[r] = d;
        if (d < distinct) continue;
        row_of[distinct] = r;
        key[distinct] = square_key(&k.den[r]);
        size_t q = 0;
        int square = 0;
        for (; !rc && q < classes; q++) {
            if (key[rep[q]] != key[distinct]) continue;
            if ((rc = exact_root_of_product(&root[distinct], &square, &k.den[row_of[rep[q]]], &k.den[r])) || square) break;
        }
        if (rc) break;
        if (!square) {
            rep[classes] = distinct;
            q = classes++;
            rc = dyad_copy(&root[distinct], &k.den[r]);
        }
        cls[distinct++] = q;
    }
    int64_t first = (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32;
    size_t at = 0;
    for (size_t j = 0; !rc && j < n / k.span; j++) {
        if (!only[j]) continue;
        int nan = k.nan, finite = 1;
        for (size_t d = 0; !rc && d < distinct; d++) rc = dyad_set_si(&A[d], 0, 0);
        for (size_t r = 0; !rc && !nan && r < rows; r++) {
            if ((rc = column_term(&c, &finite, &k, r, j, &gv, &xv, &u))) break;
            if (!finite) nan = 1;
            else rc = dyad_add_exact(&A[group[r]], &A[group[r]], &c);
        }
        if (rc) break;
        if (nan) {
            rc = write_special(&o, at++, VALUE_NAN, 0);
            continue;
        }
        /* each class's C = N / D: the sum over its distinct denominators V of A sqrt(V_0 V) / V */
        for (size_t q = 0; !rc && q < classes; q++) {
            if (!(rc = dyad_set_si(&N[q], 0, 0))) rc = dyad_set_si(&D[q], 1, 0);
        }
        for (size_t d = 0; !rc && d < distinct; d++) {
            if (!A[d].m.n) continue;
            size_t q = cls[d];
            const dyad *v = &k.den[row_of[d]];
            if ((rc = dyad_mul_exact(&N[q], &N[q], v)) || (rc = dyad_mul_exact(&t, &A[d], &root[d])) || (rc = dyad_mul_exact(&t, &t, &D[q])) ||
                (rc = dyad_add_exact(&N[q], &N[q], &t)))
                break;
            rc = dyad_mul_exact(&D[q], &D[q], v);
        }
        if (rc) break;
        size_t nonzero = 0, one = 0;
        for (size_t q = 0; q < classes; q++) {
            if (N[q].m.n) {
                nonzero++;
                one = q;
            }
        }
        if (!nonzero) {
            rc = write_special(&o, at++, VALUE_FINITE, rnd == ROUND_TOWARD_NEGATIVE);
        } else if (nonzero == 1) {
            /* sign(C) sqrt(N**2 K / (D**2 V_0)) */
            if ((rc = dyad_mul_exact(&num, &N[one], &N[one])) || (mode == NORM_RMS && (rc = dyad_mul_exact(&num, &num, &k.nd))) ||
                (rc = dyad_mul_exact(&den, &D[one], &D[one])) || (rc = dyad_mul_exact(&den, &den, &k.den[row_of[rep[one]]])))
                break;
            rc = root_offset_store(enc, fl, mid, at++, out, size, rnd, ovf, NULL, N[one].m.neg, &num, &den, 0);
        } else {
            int none = 1, any;
            for (int64_t p = 2 * first; !rc && none; p *= 2) {
                if ((rc = column_enclosure(&sl, &sh, &nan, &any, &k, j, p, &gv, &xv))) break;
                rc = interval_rounding(&o.bits, &e, &none, out, rnd, ovf, &sl, &sh);
            }
            if (rc) break;
            bytes_store(enc + at * size, size, &o.bits);
            fl[at] = e.flag;
            memcpy(mid + at * ENTRY_WIDTH, e.mid, ENTRY_WIDTH);
            at++;
        }
    }
    dyad_free(&k.nd);
done:
    for (size_t i = 0; made && i < slots; i++) {
        dyad_free(&root[i]);
        dyad_free(&A[i]);
        dyad_free(&N[i]);
        dyad_free(&D[i]);
    }
    free(group);
    free(row_of);
    free(cls);
    free(rep);
    free(key);
    free(root);
    free(A);
    free(N);
    free(D);
    free_dyads(all, sizeof all / sizeof *all);
    dyad_free(&gv.v);
    dyad_free(&xv.v);
    big_free(&o.bits);
    big_free(&o.zero);
    return rc;
}

/* batch_norm's new running statistics for outputs r0 .. r1 - 1, each over `group` consecutive rows (instance_norm's
   samples of one channel; 1 for batch_norm's channel): with the momentum mom, the mean over the group of
     the mean      (1 - mom) m + mom S1 / n          = ((1 - mom) m n g + mom sum S1) / (n g);
     the variance  (1 - mom) v + mom T / (n (n - 1)) = ((1 - mom) v n (n - 1) g + mom sum T) / (n (n - 1) g),
   m and v the given running statistics (one per output): fractions of exact dyadics, rounded once (ties included). An
   output with a value that is not finite among its rows' elements or its statistic, or a variance over one element, is
   NaN. */
int norm_running_reference(unsigned char *enc, unsigned char *fl, unsigned char *mid, int variance, const partfmt *px, const unsigned char *x,
                           int x_big, size_t r0, size_t r1, size_t n, const unsigned char *running, int running_big, const dyad *mom,
                           const floatfmt *out, size_t size, int rnd, int ovf, size_t group) {
    writer o = {.enc = enc, .fl = fl, .mid = mid, .out = out, .size = size, .rnd = rnd, .ovf = ovf};
    big_init(&o.bits);
    big_init(&o.zero);
    moments m;
    dyad t, keep, num, den, zero, total;
    dyad *all[] = {&m.S1, &m.S2, &m.T, &m.den, &m.nd, &t, &keep, &num, &den, &zero, &total};
    init_dyads(all, sizeof all / sizeof *all);
    value xv, rv;
    dyad_init(&xv.v);
    dyad_init(&rv.v);
    bigint a, b;
    big_init(&a);
    big_init(&b);
    entry e;
    if (!group) group = 1;
    /* keep = 1 - mom */
    int rc = dyad_set_si(&keep, 1, 0);
    if (!rc && !(rc = dyad_neg(&t, mom))) rc = dyad_add_exact(&keep, &keep, &t);
    for (size_t r = r0; !rc && r < r1; r++) {
        size_t at = r - r0;
        int bad = 0;
        if ((rc = part_read(&rv, px, running, r, running_big)) || (rc = dyad_set_si(&total, 0, 0))) break;
        for (size_t i = 0; !rc && !bad && i < group; i++) {
            if ((rc = row_moments(&m, NORM_CENTERED, px, x, x_big, (r * group + i) * n, n, &zero, &rv, &rv, &xv, &t))) break;
            if (m.state) bad = 1;
            else rc = dyad_add_exact(&total, &total, variance ? &m.T : &m.S1);
        }
        if (rc) break;
        if (bad || rv.kind != VALUE_FINITE || (variance && n < 2)) {
            rc = write_special(&o, at, VALUE_NAN, 0);
            continue;
        }
        if ((rc = dyad_set_si(&den, (int64_t)n, 0)) || (rc = dyad_set_si(&t, (int64_t)group, 0)) || (rc = dyad_mul_exact(&den, &den, &t))) break;
        if (variance && !(rc = dyad_set_si(&t, (int64_t)n - 1, 0))) rc = dyad_mul_exact(&den, &den, &t);
        if (rc || (rc = dyad_mul_exact(&num, &keep, &rv.v)) || (rc = dyad_mul_exact(&num, &num, &den)) || (rc = dyad_mul_exact(&t, mom, &total)) ||
            (rc = dyad_add_exact(&num, &num, &t)))
            break;
        if (!num.m.n) {
            rc = write_special(&o, at, VALUE_FINITE, 0);
            continue;
        }
        /* num 2**e / den as a fraction of integers */
        bigint mag = big_magnitude(&num.m);
        if ((rc = big_shl(&a, &mag, num.e > 0 ? num.e : 0)) || (rc = big_shl(&b, &den.m, num.e < 0 ? -num.e : 0)) ||
            (rc = encode_quotient(&o.bits, out, VALUE_FINITE, num.m.neg, &a, &b, rnd, ovf)) || (rc = entry_ratio(&e, num.m.neg, &a, &b)))
            break;
        bytes_store(enc + at * size, size, &o.bits);
        fl[at] = e.flag;
        memcpy(mid + at * ENTRY_WIDTH, e.mid, ENTRY_WIDTH);
    }
    big_free(&o.bits);
    big_free(&o.zero);
    free_dyads(all, sizeof all / sizeof *all);
    dyad_free(&xv.v);
    dyad_free(&rv.v);
    big_free(&a);
    big_free(&b);
    return rc;
}
