/* steps.c: the residual check of recurrences judged step by step (proofs/foundations.md, Recurrences checked by their
   steps; Lemma Rc and Lemma Rq), for solve_triangular and cholesky and their backwards.

   Each output element is a step y = last(s0 - sum f_k g_k) on the implementation's own values. Its residual (d y - s,
   y^2 - s, or y - s) is computed exactly; its bound is the step's sum bound (sums.c: Lemma S with Lemma L's lanes for the
   normal standard, start value first or last; Lemma A for any order) plus the last operation's part, the terms of inputs
   given as results, and the terms of a compute format wider than the output. An element's status is STEP_COVERED,
   STEP_OUTSIDE, or STEP_FLAGS where the check does not apply (a non-finite value in the step, a sum that may overflow, a
   reciprocal below the normal range): the caller judges those by the forward bounds' flags. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"
#include "words.h"

#define W 64 /* bits of the bounds' constants, rounded up */

/* The terms of one real sum: start value first in the array, then the products' terms (already negated). */
typedef struct {
    dyad *t;          /* terms */
    size_t n, cap;
    dyad mass, moved; /* sum of |t|, and with flush the magnitudes of terms that may read as zero */
} terms;

static void terms_init(terms *x) {
    memset(x, 0, sizeof *x);
    dyad_init(&x->mass);
    dyad_init(&x->moved);
}

static void terms_free(terms *x) {
    for (size_t i = 0; i < x->cap; i++) dyad_free(&x->t[i]);
    free(x->t);
    dyad_free(&x->mass);
    dyad_free(&x->moved);
}

/* Empties x with room for want terms. A larger array is new (dyads are never moved by realloc: a bigint's storage may
   be inside it); the old terms are discarded. */
static int terms_reset(terms *x, size_t want) {
    if (want > x->cap) {
        dyad *t = malloc(want * sizeof *t);
        if (!t) return EXACTREF_NOMEM;
        for (size_t i = 0; i < want; i++) dyad_init(&t[i]);
        for (size_t i = 0; i < x->cap; i++) dyad_free(&x->t[i]);
        free(x->t);
        x->t = t;
        x->cap = want;
    }
    x->n = 0;
    int rc = dyad_set_si(&x->mass, 0, 0);
    return rc ? rc : dyad_set_si(&x->moved, 0, 0);
}

/* appends v (a term's exact value); moves it where it may read as zero */
static int terms_push(terms *x, const dyad *v, int moves) {
    dyad a = *v; /* view of |v| */
    a.m.neg = 0;
    int rc = dyad_copy(&x->t[x->n++], v);
    if (!rc) rc = dyad_add_exact(&x->mass, &x->mass, &a);
    if (!rc && moves) rc = dyad_add_exact(&x->moved, &x->moved, &a);
    return rc;
}

/* r += |v| */
static int add_abs(dyad *r, const dyad *v) {
    dyad a = *v;
    a.m.neg = 0;
    return dyad_add_exact(r, r, &a);
}

/* The node sums of index order over t[order[0..n-1]]: the running sums of two terms and more. */
static int chain_nodes(dyad *r, const terms *x, const size_t *order, size_t n, dyad *run) {
    int rc = dyad_set_si(r, 0, 0);
    if (!rc && n) rc = dyad_copy(run, &x->t[order[0]]);
    for (size_t q = 1; !rc && q < n; q++)
        if (!(rc = dyad_add_exact(run, run, &x->t[order[q]]))) rc = add_abs(r, run);
    return rc;
}

/* The node sums of Lemma L's L lanes over t[order[0..n-1]]: each lane's running sums from its second term, the
   combinations' largest node sum over the lane totals, and a tail's running sums of index order. */
static int lane_nodes(dyad *r, const terms *x, const size_t *order, size_t n, int L, dyad *run) {
    dyad totals[4], comb, all;
    for (int l = 0; l < 4; l++) dyad_init(&totals[l]);
    dyad_init(&comb);
    dyad_init(&all);
    size_t whole = n - n % (size_t)L;
    unsigned has = 0;
    int rc = dyad_set_si(r, 0, 0);
    for (int l = 0; !rc && l < L; l++) {
        if ((size_t)l >= whole) break;
        has |= 1u << l;
        if ((rc = dyad_copy(&totals[l], &x->t[order[l]]))) break;
        for (size_t q = (size_t)l + (size_t)L; !rc && q < whole; q += (size_t)L)
            if (!(rc = dyad_add_exact(&totals[l], &totals[l], &x->t[order[q]]))) rc = add_abs(r, &totals[l]);
    }
    if (!rc && has) rc = lane_nodes_dyad(&comb, totals, has, L);
    if (!rc) rc = dyad_add_exact(r, r, &comb);
    /* the tail: each addition gives the sum of every term up to it */
    if (!rc) rc = dyad_set_si(&all, 0, 0);
    for (size_t q = 0; !rc && q < whole; q++) rc = dyad_add_exact(&all, &all, &x->t[order[q]]);
    for (size_t q = whole; !rc && q < n; q++) {
        if (!(rc = dyad_add_exact(&all, &all, &x->t[order[q]])) && (q || whole)) rc = add_abs(r, &all);
    }
    for (int l = 0; l < 4; l++) dyad_free(&totals[l]);
    dyad_free(&comb);
    dyad_free(&all);
    (void)run;
    return rc;
}

/* N = 2 (mass + the largest node sum of the normal orders: index order and lanes 2 and 4, with the start value first or
   added last) */
static int normal_nodes(dyad *N, const terms *x, size_t *order, dyad *run, dyad *t, int tree) {
    int rc = dyad_set_si(N, 0, 0);
    /* tree: a named algorithm's one order, index order with the start value first */
    if (tree) {
        for (size_t q = 0; q < x->n; q++) order[q] = q;
        if (!(rc = chain_nodes(N, x, order, x->n, run)) && !(rc = dyad_add_exact(N, N, &x->mass))) rc = dyad_shift(N, 1);
        return rc;
    }
    for (int last = 0; !rc && last < 2; last++) {
        for (size_t q = 0; q < x->n; q++) order[q] = last ? (q + 1) % x->n : q;
        for (int L = 1; !rc && L <= 4; L *= 2) {
            rc = L == 1 ? chain_nodes(t, x, order, x->n, run) : lane_nodes(t, x, order, x->n, L, run);
            if (!rc && dyad_cmp(t, N) > 0) rc = dyad_copy(N, t);
        }
    }
    if (!rc) rc = dyad_add_exact(N, N, &x->mass);
    if (!rc) rc = dyad_shift(N, 1);
    return rc;
}

/* The integers of dyads at one exponent: out[i] * 2**e = v[i] */
static int common(bigint **out, int64_t *e, const dyad **v, int count) {
    int64_t lo = 0;
    int any = 0;
    for (int i = 0; i < count; i++)
        if (v[i]->m.n && (!any || v[i]->e < lo)) lo = v[i]->e, any = 1;
    *e = lo;
    int rc = 0;
    for (int i = 0; !rc && i < count; i++) rc = v[i]->m.n ? big_shl(out[i], &v[i]->m, v[i]->e - lo) : big_set_si(out[i], 0);
    return rc;
}

/* *E = the bound of |s' - s| for the sum of x's terms (exact sum s) under the standard; *flags the sums' overflow sides */
static int sum_error(dyad *E, int *flags, const terms *x, const dyad *s, const sum_bounds *b, int standard, size_t *order, dyad *run, dyad *t,
                     dyad *N) {
    bigint bs, bm, bN, bmv;
    big_init(&bs);
    big_init(&bm);
    big_init(&bN);
    big_init(&bmv);
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    int64_t e;
    int checked, any = standard == 1, rc = any ? 0 : normal_nodes(N, x, order, run, t, standard >= 2);
    if (!rc) {
        const dyad *v[] = {s, &x->mass, any ? &x->mass : N, &x->moved};
        bigint *o[] = {&bs, &bm, &bN, &bmv};
        rc = common(o, &e, v, 4);
    }
    if (!rc)
        rc = any ? sum_bounds_any_order(&lo, &hi, flags, b, &bs, &bm, &bmv, e, 0) : sum_bounds_normal(&lo, &hi, &checked, flags, b, &bs, &bm, &bN, &bmv, e, 0);
    if (!rc) rc = sub_dir(E, &hi, s, W, 1);
    dyad_free(&lo);
    dyad_free(&hi);
    big_free(&bs);
    big_free(&bm);
    big_free(&bN);
    big_free(&bmv);
    return rc;
}

/* ------------------------------------------------------------------ the triangular check */

void tcheck_free(tcheck *x) {
    for (size_t i = 0; x->bounds && i < x->n; i++) sum_bounds_free(&x->bounds[i]);
    free(x->bounds);
    free(x->T);
    free(x->B);
    free(x->X);
    free(x->status);
    free(x->rt);
    free(x->rb);
    dyad_free(&x->du);
    dyad_free(&x->deta);
    dyad_free(&x->rcp);
    dyad_free(&x->eta);
    dyad_free(&x->kq);
    memset(x, 0, sizeof *x);
}

static unsigned char *dup(const unsigned char *s, size_t n) {
    unsigned char *d = malloc(n ? n : 1);
    if (d) memcpy(d, s, n);
    return d;
}

/* The quotient's part of Lemma Rc (the larger of division's and the reciprocal's):
   (kq |d y| + (1 + kq) |d| eta) / (1 - kq), kq = gamma(2) for a real quotient, kappa u for a complex one (Lemma Rq, a
   reciprocal by Smith's method); *rcp = 1 / (1 - kq) and *eta = 2**(emin - p), or 2**emin with flush, rounded up. */
int tcheck_quotient(dyad *kq, dyad *rcp, dyad *eta, const floatfmt *compute, int flush, int parts) {
    int64_t p = compute->man_bits + 1;
    dyad one, t, s;
    dyad_init(&one);
    dyad_init(&t);
    dyad_init(&s);
    int rc = dyad_set_si(eta, 1, flush ? compute->emin : compute->emin - p);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    /* gamma(k) = k u / (1 - k u), rounded up */
    #define GAMMA(r, kk) (dyad_set_si(&t, kk, -p) || sub_dir(&s, &one, &t, W, 0) || dyad_div(r, &t, &s, W, 1))
    if (!rc) {
        if (parts == 1) {
            rc = GAMMA(kq, 2) ? EXACTREF_NOMEM : 0;
        } else {
            /* kS = gamma(7) + gamma(2) (1 + gamma(7)) * 0.70711 (>= 1 / sqrt 2); kq = kS + 1.41422 gamma(2) (1 + kS) */
            dyad g7, g2, c1, c2, kS;
            dyad_init(&g7);
            dyad_init(&g2);
            dyad_init(&c1);
            dyad_init(&c2);
            dyad_init(&kS);
            rc = (GAMMA(&g7, 7) || GAMMA(&g2, 2)) ? EXACTREF_NOMEM : 0;
            if (!rc) rc = dyad_ratio(&c1, 70711, 100000, W, 1);
            if (!rc) rc = dyad_ratio(&c2, 141422, 100000, W, 1);
            if (!rc) rc = dyad_add(&t, &one, &g7, W, 1);
            if (!rc) rc = dyad_mul(&t, &t, &g2, W, 1);
            if (!rc) rc = dyad_mul(&t, &t, &c1, W, 1);
            if (!rc) rc = dyad_add(&kS, &g7, &t, W, 1);
            if (!rc) rc = dyad_add(&t, &one, &kS, W, 1);
            if (!rc) rc = dyad_mul(&t, &t, &g2, W, 1);
            if (!rc) rc = dyad_mul(&t, &t, &c2, W, 1);
            if (!rc) rc = dyad_add(kq, &kS, &t, W, 1);
            dyad_free(&g7);
            dyad_free(&g2);
            dyad_free(&c1);
            dyad_free(&c2);
            dyad_free(&kS);
        }
    }
    /* rcp = 1 / (1 - kq), rounded up */
    if (!rc) rc = sub_dir(&s, &one, kq, W, 0);
    if (!rc) rc = dyad_div(rcp, &one, &s, W, 1);
    #undef GAMMA
    dyad_free(&one);
    dyad_free(&t);
    dyad_free(&s);
    return rc;
}

int tcheck_init(tcheck *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, const floatfmt *compute,
                int flush, int standard, const unsigned char *T, int t_big, const unsigned char *B, int b_big, const unsigned char *X, int x_big,
                const partfmt *f64, const unsigned char *rt, int rt_big, const unsigned char *rb, int rb_big) {
    memset(x, 0, sizeof *x);
    dyad_init(&x->rcp);
    dyad_init(&x->eta);
    dyad_init(&x->kq);
    dyad_init(&x->du);
    dyad_init(&x->deta);
    x->f64 = *f64, x->rt_big = rt_big, x->rb_big = rb_big;
    x->count = count, x->n = n, x->k = k, x->parts = parts, x->unit = unit, x->flush = flush, x->standard = standard;
    x->in = *in, x->out = *out, x->c = *compute;
    x->t_big = t_big, x->b_big = b_big, x->x_big = x_big;
    size_t isz = part_size(in), osz = part_size(out), P = (size_t)parts;
    x->T = dup(T, count * n * n * P * isz);
    x->B = dup(B, count * n * k * P * isz);
    x->X = dup(X, count * n * k * P * osz);
    x->status = calloc((count * n * k) > 0 ? count * n * k : 1, 1);
    size_t fsz = part_size(f64);
    if (rt && !(x->rt = dup(rt, count * n * n * P * fsz))) x->status = (free(x->status), NULL);
    if (rb && !(x->rb = dup(rb, count * n * k * P * fsz))) x->status = (free(x->status), NULL);
    x->bounds = calloc(n ? n : 1, sizeof *x->bounds);
    if (!x->T || !x->B || !x->X || !x->status || !x->bounds) {
        tcheck_free(x);
        return EXACTREF_NOMEM;
    }
    /* each row's sum: start value and i products, 2i + 1 real terms for complex values */
    int rc = 0;
    for (size_t i = 0; !rc && i < n; i++) {
        int64_t terms = (int64_t)(parts == 2 ? 2 * i + 1 : i + 1);
        /* a fused tree's products enter exactly (foundations.md, Lemma U: TERMS_EXACT) */
        rc = sum_bounds_init(&x->bounds[i], compute, flush, terms, terms - 1, standard == 3 ? TERMS_EXACT : TERMS_ROUNDED, W);
        if (rc) {
            for (size_t j = 0; j < i; j++) sum_bounds_free(&x->bounds[j]);
            free(x->bounds);
            x->bounds = NULL;
        }
    }
    if (!rc) rc = tcheck_quotient(&x->kq, &x->rcp, &x->eta, compute, flush, parts);
    /* the output's rounding where the compute format is wider: delta(v) = u_O |v| / (1 - u_O) + eta_O, eta_O the
       output's smallest normal number with flush, else half its smallest subnormal step (Lemma 1) */
    x->wide = !floatfmt_same(compute, &out->f);
    if (!rc && x->wide) {
        int64_t po = out->f.man_bits + 1;
        dyad one, t;
        dyad_init(&one);
        dyad_init(&t);
        if (!(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_set_si(&t, 1, -po)) && !(rc = sub_dir(&x->du, &one, &t, W, 0)))
            rc = dyad_div(&x->du, &t, &x->du, W, 1);
        if (!rc) rc = dyad_set_si(&x->deta, 1, flush ? out->f.emin : out->f.emin - po);
        dyad_free(&one);
        dyad_free(&t);
    }
    if (rc) tcheck_free(x);
    return rc;
}


/* whether |v| < 2**emin, nonzero (a value a flush may read as zero) */
static int below(const dyad *v, int64_t emin) { return v->m.n && v->e + big_bits(&v->m) <= emin; }

/* One column: tile t = m * k + c. */
/* gamma(k) at the compute format's u, rounded up */
static int gamma_dyad(dyad *r, int64_t k, const floatfmt *f) {
    int64_t p = f->man_bits + 1;
    dyad t, s, one;
    dyad_init(&t);
    dyad_init(&s);
    dyad_init(&one);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_set_si(&t, k, -p);
    if (!rc) rc = sub_dir(&s, &one, &t, W, 0);
    if (!rc) rc = dyad_div(r, &t, &s, W, 1);
    dyad_free(&t);
    dyad_free(&s);
    dyad_free(&one);
    return rc;
}

/* The complex quotient's absolute part below the normal range (foundations.md, Lemma Rq): an upper bound of |d| |H|
   for the largest of Smith's method, the rounded reciprocal's product, and the textbook formula, from a lower and an
   upper bound of |d| (lo, ad: the terms that shrink with |d| and the cutoff take lo, those that grow take ad),
   as = |s'|, ay = |y| (all |re| + |im|) and eta. *flags where no bound holds: lo not positive, or the textbook
   formula's cutoff (|d|**2 / 2 below 2**(emin + p): its denominator may be subnormal). */
int quotient_absolute(dyad *r, int *flags, const dyad *lo, const dyad *ad, const dyad *as, const dyad *ay, const dyad *eta, const floatfmt *f) {
    int64_t p = f->man_bits + 1;
    dyad s2, g, a, b, c, t, hw;
    dyad *all[] = {&s2, &g, &a, &b, &c, &t, &hw};
    for (size_t k = 0; k < 7; k++) dyad_init(all[k]);
    int rc = dyad_ratio(&s2, 1449, 1024, W, 1); /* >= sqrt 2 */
    *flags = 0;
    if (dyad_sign(lo) <= 0) *flags = 1;
    /* the textbook cutoff: |d|**2 / 2 < 2**(emin + p), from below */
    if (!rc && !*flags && !(rc = dyad_mul(&t, lo, lo, W, 0)) && !(rc = dyad_shift(&t, -1)) && (dyad_set_si(&a, 1, f->emin + p), dyad_cmp(&t, &a) < 0)) *flags = 1;
    if (rc || *flags) goto done;
    /* Smith: 4 sqrt 2 + 2 |d| + sqrt 2 |s'| + 2 sqrt 2 |y| */
    if ((rc = dyad_times(&a, &s2, 4, W)) || (rc = dyad_times(&t, ad, 2, W)) || (rc = dyad_add(&a, &a, &t, W, 1)) || (rc = dyad_mul(&t, &s2, as, W, 1)) ||
        (rc = dyad_add(&a, &a, &t, W, 1)) || (rc = dyad_mul(&t, &s2, ay, W, 1)) || (rc = dyad_times(&t, &t, 2, W)) || (rc = dyad_add(&a, &a, &t, W, 1)))
        goto done;
    /* the reciprocal: H_w <= eta (5 sqrt 2 + 2 |d| + 4 sqrt 2 (1 + gamma(4)) / |d|) / |d|; then
       6 |d| + |s'| (5 sqrt 2 + 2 |d| + 4 sqrt 2 / |d| + 2 sqrt 2 H_w) */
    if ((rc = gamma_dyad(&g, 4, f)) || (rc = dyad_set_si(&t, 1, 0)) || (rc = dyad_add(&g, &g, &t, W, 1))) goto done;
    if ((rc = dyad_times(&hw, &s2, 4, W)) || (rc = dyad_mul(&hw, &hw, &g, W, 1)) || (rc = dyad_div(&hw, &hw, lo, W, 1)) || (rc = dyad_times(&t, &s2, 5, W)) ||
        (rc = dyad_add(&hw, &hw, &t, W, 1)) || (rc = dyad_times(&t, ad, 2, W)) || (rc = dyad_add(&hw, &hw, &t, W, 1)) || (rc = dyad_div(&hw, &hw, lo, W, 1)) ||
        (rc = dyad_mul(&hw, &hw, eta, W, 1)))
        goto done;
    if ((rc = dyad_times(&b, &s2, 4, W)) || (rc = dyad_div(&b, &b, lo, W, 1)) || (rc = dyad_times(&t, &s2, 5, W)) || (rc = dyad_add(&b, &b, &t, W, 1)) ||
        (rc = dyad_times(&t, ad, 2, W)) || (rc = dyad_add(&b, &b, &t, W, 1)) || (rc = dyad_mul(&t, &s2, &hw, W, 1)) || (rc = dyad_times(&t, &t, 2, W)) ||
        (rc = dyad_add(&b, &b, &t, W, 1)) || (rc = dyad_mul(&b, &b, as, W, 1)) || (rc = dyad_times(&t, ad, 6, W)) || (rc = dyad_add(&b, &b, &t, W, 1)))
        goto done;
    /* the textbook formula: 2 |d| + 12 / |d| + 6 |y| / |d| */
    if ((rc = dyad_times(&c, ad, 2, W)) || (rc = dyad_set_si(&t, 12, 0)) || (rc = dyad_div(&t, &t, lo, W, 1)) || (rc = dyad_add(&c, &c, &t, W, 1)) ||
        (rc = dyad_times(&t, ay, 6, W)) || (rc = dyad_div(&t, &t, lo, W, 1)) || (rc = dyad_add(&c, &c, &t, W, 1)))
        goto done;
    /* the largest, times eta (1 + gamma(10)) */
    if (dyad_cmp(&b, &a) > 0) rc = dyad_copy(&a, &b);
    if (!rc && dyad_cmp(&c, &a) > 0) rc = dyad_copy(&a, &c);
    if (!rc && !(rc = gamma_dyad(&g, 10, f)) && !(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_add(&g, &g, &t, W, 1)) && !(rc = dyad_mul(&a, &a, &g, W, 1)))
        rc = dyad_mul(r, &a, eta, W, 1);
done:
    for (size_t k = 0; k < 7; k++) dyad_free(all[k]);
    return rc;
}

int tcheck_tile(tcheck *x, size_t t) {
    size_t n = x->n, k = x->k, m = t / k, c = t % k, P = (size_t)x->parts;
    int cplx = P == 2;
    terms tm[2];
    terms_init(&tm[0]);
    terms_init(&tm[1]);
    size_t *order = malloc((2 * n + 2) * sizeof *order);
    dyad s[2], rho[2], E[2], q, run, tmp, N, prod;
    dyad *all[] = {&s[0], &s[1], &rho[0], &rho[1], &E[0], &E[1], &q, &run, &tmp, &N, &prod};
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_init(all[a]);
    value tv[2], xv[2], bv[2], dv[2], yv[2], rv;
    dyad extra, ex1;
    dyad_init(&extra);
    dyad_init(&ex1);
    dyad_init(&rv.v);
    for (int p = 0; p < 2; p++) {
        dyad_init(&tv[p].v);
        dyad_init(&xv[p].v);
        dyad_init(&bv[p].v);
        dyad_init(&dv[p].v);
        dyad_init(&yv[p].v);
    }
    int rc = order ? 0 : EXACTREF_NOMEM;
    size_t xs = n * k * P, ts = n * n * P;
    for (size_t i = 0; !rc && i < n; i++) {
        unsigned char *st = &x->status[(m * n + i) * k + c];
        int special = 0;
        /* extra: the inputs' radii's and the output rounding's terms of this step (bounds of the residual's shift) */
        if ((rc = dyad_set_si(&extra, 0, 0))) break;
        for (int p = 0; !rc && p < (int)P; p++) rc = terms_reset(&tm[p], 2 * n + 2);
        /* the start value b_i, and the output y = x'_i */
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = part_read(&bv[p], &x->in, x->B, m * xs + (i * k + c) * P + (size_t)p, x->b_big))) break;
            if ((rc = part_read(&yv[p], &x->out, x->X, m * xs + (i * k + c) * P + (size_t)p, x->x_big))) break;
            if (bv[p].kind != VALUE_FINITE || yv[p].kind != VALUE_FINITE) special = 1;
            else rc = terms_push(&tm[p], &bv[p].v, x->flush && below(&bv[p].v, x->c.emin));
            if (!rc && !special && x->rb) {
                if ((rc = part_read(&rv, &x->f64, x->rb, m * xs + (i * k + c) * P + (size_t)p, x->rb_big))) break;
                if (rv.kind != VALUE_FINITE) special = 1;
                else if (!(rc = dyad_add(&tm[p].mass, &tm[p].mass, &rv.v, W, 1)) && !(rc = dyad_add(&tm[p].moved, &tm[p].moved, &rv.v, W, 1)))
                    rc = dyad_add(&extra, &extra, &rv.v, W, 1);
            }
        }
        /* the products' terms: -t_ij x'_j (complex: Re -(tr xr) + ti xi, Im -(tr xi) - ti xr) */
        for (size_t j = 0; !rc && !special && j < i; j++) {
            for (int p = 0; !rc && p < (int)P; p++) {
                if ((rc = part_read(&tv[p], &x->in, x->T, m * ts + (i * n + j) * P + (size_t)p, x->t_big))) break;
                if ((rc = part_read(&xv[p], &x->out, x->X, m * xs + (j * k + c) * P + (size_t)p, x->x_big))) break;
                if (tv[p].kind != VALUE_FINITE || xv[p].kind != VALUE_FINITE) special = 1;
            }
            if (rc || special) break;
            /* the products' shifts: |x'_j| rho_tij (an input with a radius), and |t_ij| delta(x'_j) (a wider compute
               format), each part's into extra */
            for (int a = 0; !rc && (x->rt || x->wide) && a < (int)P; a++) {
                dyad ax = xv[a].v, at = tv[a].v;
                ax.m.neg = 0;
                at.m.neg = 0;
                for (int b2 = 0; !rc && b2 < (int)P; b2++) {
                    dyad axb = xv[b2].v;
                    axb.m.neg = 0;
                    if (x->rt) {
                        if ((rc = part_read(&rv, &x->f64, x->rt, m * ts + (i * n + j) * P + (size_t)a, x->rt_big))) break;
                        if (rv.kind != VALUE_FINITE) {
                            special = 1;
                            break;
                        }
                        if ((rc = dyad_mul(&ex1, &rv.v, &axb, W, 1)) || (rc = dyad_add(&extra, &extra, &ex1, W, 1))) break;
                        for (int pp = 0; !rc && pp < (int)P; pp++)
                            if (!(rc = dyad_add(&tm[pp].mass, &tm[pp].mass, &ex1, W, 1))) rc = dyad_add(&tm[pp].moved, &tm[pp].moved, &ex1, W, 1);
                    }
                    if (!rc && x->wide) {
                        /* |t_a| delta(x_b) = |t_a| (du |x_b| + deta) */
                        if ((rc = dyad_mul(&ex1, &x->du, &axb, W, 1)) || (rc = dyad_add(&ex1, &ex1, &x->deta, W, 1)) || (rc = dyad_mul(&ex1, &ex1, &at, W, 1)))
                            break;
                        rc = dyad_add(&extra, &extra, &ex1, W, 1);
                        /* the held values' terms differ from the stored ones' by as much: into the masses' moved part */
                        for (int pp = 0; !rc && pp < (int)P; pp++) rc = dyad_add(&tm[pp].moved, &tm[pp].moved, &ex1, W, 1);
                    }
                }
                (void)ax;
            }
            if (rc || special) break;
            for (int pp = 0; !rc && pp < (int)P; pp++)
                for (int a = 0; !rc && a < (int)P; a++) {
                    /* part pp of t x: Re = tr xr - ti xi, Im = tr xi + ti xr */
                    int b = cplx ? (pp + a) % 2 : 0;
                    if ((rc = dyad_mul_exact(&prod, &tv[a].v, &xv[b].v))) break;
                    int negate = !(cplx && pp == 0 && a == 1); /* the term is -(t x)'s part: Re's -ti xi enters as +ti xi */
                    if (negate && (rc = dyad_neg(&prod, &prod))) break;
                    int moves = x->flush && (below(&tv[a].v, x->c.emin) || below(&xv[b].v, x->c.emin));
                    rc = terms_push(&tm[pp], &prod, moves);
                }
        }
        if (rc) break;
        if (special) {
            *st = STEP_FLAGS;
            continue;
        }
        /* the diagonal */
        int dfin = 1, dzero = 1;
        for (int p = 0; !rc && !x->unit && p < (int)P; p++) {
            if ((rc = part_read(&dv[p], &x->in, x->T, m * ts + (i * n + i) * P + (size_t)p, x->t_big))) break;
            if (dv[p].kind != VALUE_FINITE) dfin = 0;
            else if (dv[p].v.m.n) dzero = 0;
        }
        if (rc) break;
        if (!x->unit && (!dfin || dzero)) {
            *st = STEP_FLAGS;
            continue;
        }
        /* the own output's shifts: |y| rho_d (d with a radius) and |d| delta(y) (unit: delta(y)) */
        for (int a = 0; !rc && (x->rt || x->wide) && a < (int)P; a++)
            for (int b2 = 0; !rc && b2 < (int)P; b2++) {
                dyad ay = yv[b2].v, ad = x->unit ? yv[b2].v : dv[a].v;
                ay.m.neg = 0;
                ad.m.neg = 0;
                if (x->rt && !x->unit) {
                    if ((rc = part_read(&rv, &x->f64, x->rt, m * ts + (i * n + i) * P + (size_t)a, x->rt_big))) break;
                    if (rv.kind != VALUE_FINITE) special = 1;
                    else if (!(rc = dyad_mul(&ex1, &rv.v, &ay, W, 1))) rc = dyad_add(&extra, &extra, &ex1, W, 1);
                }
                if (!rc && x->wide && (!x->unit || a == b2)) {
                    if ((rc = dyad_mul(&ex1, &x->du, &ay, W, 1)) || (rc = dyad_add(&ex1, &ex1, &x->deta, W, 1))) break;
                    if (!x->unit && (rc = dyad_mul(&ex1, &ex1, &ad, W, 1))) break;
                    rc = dyad_add(&extra, &extra, &ex1, W, 1);
                }
            }
        if (rc) break;
        if (special) {
            *st = STEP_FLAGS;
            continue;
        }
        /* s = sum of the terms, exactly; rho = d y - s (unit: y - s) */
        int flags = 0, outside = 0;
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = dyad_set_si(&s[p], 0, 0))) break;
            for (size_t a = 0; !rc && a < tm[p].n; a++) rc = dyad_add_exact(&s[p], &s[p], &tm[p].t[a]);
        }
        for (int p = 0; !rc && p < (int)P; p++) {
            if (x->unit) {
                rc = dyad_copy(&rho[p], &yv[p].v);
            } else if (!cplx) {
                rc = dyad_mul_exact(&rho[p], &dv[0].v, &yv[0].v);
            } else {
                /* part p of d y */
                if (!(rc = dyad_mul_exact(&rho[p], &dv[0].v, &yv[p].v)) && !(rc = dyad_mul_exact(&tmp, &dv[1].v, &yv[1 - p].v))) {
                    if (p == 0 && (rc = dyad_neg(&tmp, &tmp))) break;
                    rc = dyad_add_exact(&rho[p], &rho[p], &tmp);
                }
            }
            if (!rc && !(rc = dyad_neg(&tmp, &s[p]))) rc = dyad_add_exact(&rho[p], &rho[p], &tmp);
            int f = 0;
            if (!rc) rc = sum_error(&E[p], &f, &tm[p], &s[p], &x->bounds[i], x->standard, order, &run, &tmp, &N);
            flags |= f;
        }
        if (rc) break;
        if (flags) {
            *st = STEP_FLAGS;
            continue;
        }
        /* the quotient's part: (kq |d| |y| + (1 + kq) |d| eta) / (1 - kq), with |z| <= |re| + |im| for complex values;
           with a radius rho_d on the divisor, |d'| within |d| -+ rho_d: the growing terms take |d| + rho_d */
        if (!x->unit) {
            dyad ad, ay, a1, alo;
            dyad_init(&ad);
            dyad_init(&ay);
            dyad_init(&a1);
            dyad_init(&alo);
            if (!(rc = dyad_set_si(&ad, 0, 0)) && !(rc = dyad_set_si(&ay, 0, 0))) {
                for (int p = 0; !rc && p < (int)P; p++)
                    if (!(rc = add_abs(&ad, &dv[p].v))) rc = add_abs(&ay, &yv[p].v);
            }
            if (!rc) rc = dyad_copy(&alo, &ad);
            for (int p = 0; !rc && x->rt && p < (int)P; p++) {
                if ((rc = part_read(&rv, &x->f64, x->rt, m * ts + (i * n + i) * P + (size_t)p, x->rt_big))) break;
                if (rv.kind != VALUE_FINITE) flags = 1;
                else if (!(rc = dyad_add(&ad, &ad, &rv.v, W, 1))) rc = sub_dir(&alo, &alo, &rv.v, W, 0);
            }
            /* a reciprocal below the normal range (|d| > 2**-emin) is outside Lemma Rc */
            if (!rc && ad.m.n && ad.e + big_bits(&ad.m) - 1 >= -x->c.emin) flags = 1;
            if (!rc && !(rc = dyad_mul(&q, &ad, &ay, W, 1)) && !(rc = dyad_mul(&q, &q, &x->kq, W, 1)) && !(rc = dyad_set_si(&a1, 1, 0)) &&
                !(rc = dyad_add(&a1, &a1, &x->kq, W, 1)) && !(rc = dyad_mul(&a1, &a1, &ad, W, 1)) && !(rc = dyad_mul(&a1, &a1, &x->eta, W, 1)) &&
                !(rc = dyad_add(&q, &q, &a1, W, 1)))
                rc = dyad_mul(&q, &q, &x->rcp, W, 1);
            if (!rc && cplx && !flags) {
                /* below the normal range: the complex quotient's absolute part, |s'| <= |s| + E */
                dyad as, h;
                dyad_init(&as);
                dyad_init(&h);
                int fq = 0;
                /* |s'| <= |s| + E + extra (the radii's and the wider format's shift) */
                if (!(rc = dyad_set_si(&as, 0, 0)))
                    for (int p = 0; !rc && p < (int)P; p++)
                        if (!(rc = add_abs(&as, &s[p]))) rc = dyad_add(&as, &as, &E[p], W, 1);
                if (!rc) rc = dyad_add(&as, &as, &extra, W, 1);
                if (!rc) rc = quotient_absolute(&h, &fq, &alo, &ad, &as, &ay, &x->eta, &x->c);
                if (!rc && fq) flags = 1;
                else if (!rc) rc = dyad_add(&q, &q, &h, W, 1);
                dyad_free(&as);
                dyad_free(&h);
            }
            dyad_free(&ad);
            dyad_free(&ay);
            dyad_free(&a1);
            dyad_free(&alo);
        } else if (!rc) {
            rc = dyad_set_si(&q, 0, 0);
        }
        if (rc) break;
        if (flags) {
            *st = STEP_FLAGS;
            continue;
        }
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = dyad_add(&tmp, &E[p], &q, W, 1)) || (rc = dyad_add(&tmp, &tmp, &extra, W, 1))) break;
            dyad ar = rho[p];
            ar.m.neg = 0;
            if (dyad_cmp(&ar, &tmp) > 0) outside = 1;
        }
        *st = outside ? STEP_OUTSIDE : STEP_COVERED;
    }
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_free(all[a]);
    dyad_free(&extra);
    dyad_free(&ex1);
    dyad_free(&rv.v);
    for (int p = 0; p < 2; p++) {
        dyad_free(&tv[p].v);
        dyad_free(&xv[p].v);
        dyad_free(&bv[p].v);
        dyad_free(&dv[p].v);
        dyad_free(&yv[p].v);
    }
    terms_free(&tm[0]);
    terms_free(&tm[1]);
    free(order);
    return rc;
}

/* ------------------------------------------------------------------ the triangular backward's grad_A check

   grad_A[i, j] = -sum_c y[i, c] conj(x[j, c]) on the triangle (i >= j; i > j with a unit diagonal), y the
   implementation's own grad_B and x the forward output it saved: each element one step with start value 0, k products,
   and no last operation, judged as tcheck_tile judges; with a wider compute format, delta(grad_A) and
   |x| delta(y) join its bound. Elements off the triangle must be zeros.

   Over broadcast copies of A the k columns are the copies' columns in turn, group to a copy: each copy's product
   then the sum of the copies is one order of the k products (the caller asks for the any-order standard), and with a
   wider compute format each copy's product rounded to the output format and each of the copies - 1 additions in it
   add delta of a bound on their values (the copy's mass, and the whole mass, each times 1 + gamma, plus the
   constant). */

void pcheck_free(pcheck *x) {
    for (size_t i = 0; x->bounds && i < 1; i++) sum_bounds_free(&x->bounds[i]);
    free(x->bounds);
    free(x->Y);
    free(x->X);
    free(x->A);
    free(x->status);
    dyad_free(&x->du);
    dyad_free(&x->deta);
    memset(x, 0, sizeof *x);
}

int pcheck_init(pcheck *x, size_t count, size_t n, size_t k, size_t group, int parts, int unit, const partfmt *out, const floatfmt *compute, int flush, int standard,
                const unsigned char *Y, int y_big, const unsigned char *X, int x_big, const unsigned char *A, int a_big) {
    memset(x, 0, sizeof *x);
    dyad_init(&x->du);
    dyad_init(&x->deta);
    x->count = count, x->n = n, x->k = k, x->group = group ? group : (k ? k : 1), x->parts = parts, x->unit = unit, x->flush = flush, x->standard = standard;
    x->out = *out, x->c = *compute, x->y_big = y_big, x->x_big = x_big, x->a_big = a_big;
    size_t P = (size_t)parts, osz = part_size(out);
    x->Y = dup(Y, count * n * k * P * osz);
    x->X = dup(X, count * n * k * P * osz);
    x->A = dup(A, count * n * n * P * osz);
    x->status = calloc((count * n * n) > 0 ? count * n * n : 1, 1);
    x->bounds = calloc(1, sizeof *x->bounds);
    if (!x->Y || !x->X || !x->A || !x->status || !x->bounds) {
        pcheck_free(x);
        return EXACTREF_NOMEM;
    }
    int64_t terms = (int64_t)(parts == 2 ? 2 * k + 1 : k + 1);
    int rc = sum_bounds_init(&x->bounds[0], compute, flush, terms, terms - 1, standard == 3 ? TERMS_EXACT : TERMS_ROUNDED, W);
    if (rc) {
        free(x->bounds);
        x->bounds = NULL;
    }
    x->wide = !floatfmt_same(compute, &out->f);
    if (!rc && x->wide) {
        int64_t po = out->f.man_bits + 1;
        dyad one, t;
        dyad_init(&one);
        dyad_init(&t);
        if (!(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_set_si(&t, 1, -po)) && !(rc = sub_dir(&x->du, &one, &t, W, 0)))
            rc = dyad_div(&x->du, &t, &x->du, W, 1);
        if (!rc) rc = dyad_set_si(&x->deta, 1, flush ? out->f.emin : out->f.emin - po);
        dyad_free(&one);
        dyad_free(&t);
    }
    if (rc) pcheck_free(x);
    return rc;
}

/* r = du |v| + deta (the output rounding's shift of a stored v) */
static int delta_of(dyad *r, const pcheck *x, const dyad *v) {
    dyad a = *v;
    a.m.neg = 0;
    int rc = dyad_mul(r, &x->du, &a, W, 1);
    return rc ? rc : dyad_add(r, r, &x->deta, W, 1);
}

/* acc += times * (du (mass (1 + gamma) + constant) + deta): the output format's rounding of a value within a sum's
   bound (a copy's product, or a partial sum over the copies) */
static int copy_delta(dyad *acc, const dyad *mass, const struct sum_bounds *b, const dyad *du, const dyad *deta, int64_t times, dyad *t) {
    int rc = dyad_mul(t, mass, &b->units[0].gamma, W, 1);
    if (!rc) rc = dyad_add(t, t, mass, W, 1);
    if (!rc) rc = dyad_add(t, t, &b->units[0].constant, W, 1);
    if (!rc) rc = dyad_mul(t, t, du, W, 1);
    if (!rc) rc = dyad_add(t, t, deta, W, 1);
    if (!rc) rc = dyad_times(t, t, times, W);
    return rc ? rc : dyad_add(acc, acc, t, W, 1);
}

/* One row i of batch m: tile t = m * n + i. */
int pcheck_tile(pcheck *x, size_t t) {
    size_t n = x->n, k = x->k, m = t / n, i = t % n, P = (size_t)x->parts;
    int cplx = P == 2;
    terms tm[2];
    terms_init(&tm[0]);
    terms_init(&tm[1]);
    size_t *order = malloc((2 * k + 2) * sizeof *order);
    dyad s, rho, E, run, tmp, N, prod, extra, d1, gm, tm_all;
    dyad *all[] = {&s, &rho, &E, &run, &tmp, &N, &prod, &extra, &d1, &gm, &tm_all};
    int copies = x->wide && x->group < k;
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_init(all[a]);
    value yv[2], xv[2], av[2];
    for (int p = 0; p < 2; p++) {
        dyad_init(&yv[p].v);
        dyad_init(&xv[p].v);
        dyad_init(&av[p].v);
    }
    int rc = order ? 0 : EXACTREF_NOMEM;
    size_t ys = n * k * P, as = n * n * P;
    dyad zero;
    dyad_init(&zero);
    for (size_t j = 0; !rc && j < n; j++) {
        unsigned char *st = &x->status[(m * n + i) * n + j];
        int in_tri = x->unit ? j < i : j <= i, special = 0, outside = 0;
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = part_read(&av[p], &x->out, x->A, m * as + (i * n + j) * P + (size_t)p, x->a_big))) break;
            if (av[p].kind != VALUE_FINITE) special = 1;
        }
        if (rc) break;
        if (!in_tri) {
            /* off the triangle: zeros (of either sign) */
            int z = !special;
            for (int p = 0; p < (int)P; p++)
                if (av[p].v.m.n) z = 0;
            *st = z ? STEP_COVERED : STEP_OUTSIDE;
            continue;
        }
        for (int p = 0; !rc && p < (int)P; p++) rc = terms_reset(&tm[p], 2 * k + 2);
        if (!rc) rc = dyad_set_si(&extra, 0, 0);
        if (!rc) rc = dyad_set_si(&gm, 0, 0);
        if (!rc) rc = dyad_set_si(&tm_all, 0, 0);
        for (int p = 0; !rc && p < (int)P; p++) rc = terms_push(&tm[p], &zero, 0);
        for (size_t c = 0; !rc && !special && c < k; c++) {
            for (int p = 0; !rc && p < (int)P; p++) {
                if ((rc = part_read(&yv[p], &x->out, x->Y, m * ys + (i * k + c) * P + (size_t)p, x->y_big))) break;
                if ((rc = part_read(&xv[p], &x->out, x->X, m * ys + (j * k + c) * P + (size_t)p, x->x_big))) break;
                if (yv[p].kind != VALUE_FINITE || xv[p].kind != VALUE_FINITE) special = 1;
            }
            if (rc || special) break;
            /* the terms of -(y conj(x)): Re -(yr xr) - (yi xi); Im -(yi xr) + (yr xi) */
            for (int pp = 0; !rc && pp < (int)P; pp++)
                for (int a = 0; !rc && a < (int)P; a++) {
                    int ya = cplx ? (pp + a) % 2 : 0, xa = a;
                    if (cplx && pp == 1) ya = 1 - a, xa = a; /* Im: (yi, xr) and (yr, xi) */
                    if ((rc = dyad_mul_exact(&prod, &yv[ya].v, &xv[xa].v))) break;
                    int negate = !(cplx && pp == 1 && a == 1);
                    if (negate && (rc = dyad_neg(&prod, &prod))) break;
                    int moves = x->flush && (below(&yv[ya].v, x->c.emin) || below(&xv[xa].v, x->c.emin));
                    if (!rc && copies) {
                        dyad ap = prod;
                        ap.m.neg = 0;
                        rc = dyad_add(&gm, &gm, &ap, W, 1);
                    }
                    if (!rc) rc = terms_push(&tm[pp], &prod, moves);
                }
            /* a copy's last column: its product's rounding to the output format */
            if (!rc && copies && (c + 1) % x->group == 0) {
                if (!(rc = copy_delta(&extra, &gm, &x->bounds[0], &x->du, &x->deta, 1, &d1)) && !(rc = dyad_add(&tm_all, &tm_all, &gm, W, 1)))
                    rc = dyad_set_si(&gm, 0, 0);
            }
            /* a wider compute format: |x| delta(y) per product */
            for (int a = 0; !rc && x->wide && a < (int)P; a++)
                for (int b = 0; !rc && b < (int)P; b++) {
                    dyad ax = xv[b].v;
                    ax.m.neg = 0;
                    if (!(rc = delta_of(&d1, x, &yv[a].v)) && !(rc = dyad_mul(&d1, &d1, &ax, W, 1)) && !(rc = dyad_add(&extra, &extra, &d1, W, 1)))
                        for (int pp = 0; !rc && pp < (int)P; pp++) rc = dyad_add(&tm[pp].moved, &tm[pp].moved, &d1, W, 1);
                }
        }
        if (rc) break;
        if (special) {
            *st = STEP_FLAGS;
            continue;
        }
        for (int p = 0; !rc && x->wide && p < (int)P; p++)
            if (!(rc = delta_of(&d1, x, &av[p].v))) rc = dyad_add(&extra, &extra, &d1, W, 1);
        /* the copies' additions in the output format */
        if (!rc && copies) rc = copy_delta(&extra, &tm_all, &x->bounds[0], &x->du, &x->deta, (int64_t)(k / x->group) - 1, &d1);
        int flags = 0;
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = dyad_set_si(&s, 0, 0))) break;
            for (size_t a = 0; !rc && a < tm[p].n; a++) rc = dyad_add_exact(&s, &s, &tm[p].t[a]);
            if (!rc && !(rc = dyad_neg(&tmp, &s))) rc = dyad_add_exact(&rho, &av[p].v, &tmp);
            int f = 0;
            if (!rc) rc = sum_error(&E, &f, &tm[p], &s, &x->bounds[0], x->standard, order, &run, &tmp, &N);
            flags |= f;
            if (!rc && !(rc = dyad_add(&tmp, &E, &extra, W, 1))) {
                dyad ar = rho;
                ar.m.neg = 0;
                if (dyad_cmp(&ar, &tmp) > 0) outside = 1;
            }
        }
        if (rc) break;
        *st = flags ? STEP_FLAGS : outside ? STEP_OUTSIDE : STEP_COVERED;
    }
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_free(all[a]);
    dyad_free(&zero);
    for (int p = 0; p < 2; p++) {
        dyad_free(&yv[p].v);
        dyad_free(&xv[p].v);
        dyad_free(&av[p].v);
    }
    terms_free(&tm[0]);
    terms_free(&tm[1]);
    free(order);
    return rc;
}

/* ------------------------------------------------------------------ grad_A's forward bound

   Each implementation's grad_A' = -sum_c y'_ic conj(x'_jc) rounded in the compute format, with y' within e_y of the
   exact y and x' within e_x of the exact x (their forward bounds widened by the references' one rounding): so
   |grad_A' - grad_A| <= sum_c (|y| e_x + e_y |x| + e_y e_x) + gamma (sum_c (|y| + e_y)(|x| + e_x)) + constant, every
   magnitude a part sum (|re| + |im|) for complex values; then the final rounding (final_bounds) around the reference.
   Over broadcast copies (group columns to a copy) with a wider compute format, each copy's product's rounding to the
   output format and the copies' additions in it, as pcheck_tile adds them. */

static int ulp_up(dyad *r, const dyad *v, const floatfmt *f) {
    int64_t p = f->man_bits + 1;
    dyad a = *v, t;
    a.m.neg = 0;
    dyad_init(&t);
    int rc = dyad_set_si(&t, 1, 1 - p);
    if (!rc) rc = dyad_mul(r, &a, &t, W, 1);
    if (!rc && !(rc = dyad_set_si(&t, 1, f->emin - p + 1))) rc = dyad_add(r, r, &t, W, 1);
    dyad_free(&t);
    return rc;
}

int ptol_run(unsigned char *tol, unsigned char *low, unsigned char *high, unsigned char *flags, size_t count, size_t n, size_t k, size_t group, int parts, int unit,
             const partfmt *out, const partfmt *f64, const floatfmt *compute, int flush, int rnd, int ovf, const unsigned char *ry, int ry_big,
             const unsigned char *ty, int ty_big, const unsigned char *rx, int rx_big, const unsigned char *tx, int tx_big, const unsigned char *ra,
             int ra_big, size_t t0, size_t t1) {
    size_t P = (size_t)parts, osz = part_size(out), fsz = part_size(f64);
    sum_bounds b;
    int64_t terms = (int64_t)(parts == 2 ? 2 * k + 1 : k + 1);
    int rc = sum_bounds_init(&b, compute, flush, terms, terms - 1, TERMS_ROUNDED, W);
    if (rc) return rc;
    dyad ay, ey, ax, ex, acc, mass, t, lo, hi, w, gm, du, deta, one;
    dyad *all[] = {&ay, &ey, &ax, &ex, &acc, &mass, &t, &lo, &hi, &w, &gm, &du, &deta, &one};
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_init(all[a]);
    if (!group) group = k ? k : 1;
    int copies = group < k && !floatfmt_same(compute, &out->f);
    if (copies) {
        /* du = u / (1 - u), deta, of the output format */
        int64_t po = out->f.man_bits + 1;
        if (!(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_set_si(&t, 1, -po)) && !(rc = sub_dir(&du, &one, &t, W, 0)) && !(rc = dyad_div(&du, &t, &du, W, 1)))
            rc = dyad_set_si(&deta, 1, flush ? out->f.emin : out->f.emin - po);
    }
    value v, e;
    dyad_init(&v.v);
    dyad_init(&e.v);
    bigint btol, blow, bhigh, ref;
    big_init(&btol);
    big_init(&blow);
    big_init(&bhigh);
    big_init(&ref);
    /* the magnitude and error of element at of an array of values (rounded references) and tolerances: |v| + ulp, and
       tol + ulp, summed over the parts; *bad where not finite */
    #define MAGERR(mag, err, vals, vbig, tols, tbig, at, badflag)                                                         \
        do {                                                                                                         \
            if ((rc = dyad_set_si(mag, 0, 0)) || (rc = dyad_set_si(err, 0, 0))) break;                               \
            for (int p_ = 0; !rc && p_ < (int)P; p_++) {                                                             \
                if ((rc = part_read(&v, out, vals, (at) * P + (size_t)p_, vbig))) break;                             \
                if ((rc = part_read(&e, f64, tols, (at) * P + (size_t)p_, tbig))) break;                             \
                if (v.kind != VALUE_FINITE || e.kind != VALUE_FINITE) {                                              \
                    badflag = 1;                                                                                     \
                    break;                                                                                           \
                }                                                                                                    \
                if ((rc = ulp_up(&t, &v.v, &out->f))) break;                                                         \
                dyad av_ = v.v;                                                                                      \
                av_.m.neg = 0;                                                                                       \
                if ((rc = dyad_add(mag, mag, &av_, W, 1)) || (rc = dyad_add(mag, mag, &t, W, 1)) || (rc = dyad_add(err, err, &e.v, W, 1)) || \
                    (rc = dyad_add(err, err, &t, W, 1)))                                                             \
                    break;                                                                                           \
            }                                                                                                        \
        } while (0)
    for (size_t q = t0; !rc && q < t1; q++) {
        size_t m = q / (n * n), i = q / n % n, j = q % n;
        int in_tri = unit ? j < i : j <= i, bad = 0;
        if (!(rc = dyad_set_si(&acc, 0, 0)) && !(rc = dyad_set_si(&gm, 0, 0))) rc = dyad_set_si(&mass, 0, 0);
        for (size_t c = 0; !rc && in_tri && !bad && c < k; c++) {
            MAGERR(&ay, &ey, ry, ry_big, ty, ty_big, (m * n + i) * k + c, bad);
            if (rc || bad) break;
            MAGERR(&ax, &ex, rx, rx_big, tx, tx_big, (m * n + j) * k + c, bad);
            if (rc || bad) break;
            /* acc += ay ex + ey ax + ey ex; mass += (ay + ey)(ax + ex) */
            if ((rc = dyad_mul(&t, &ay, &ex, W, 1)) || (rc = dyad_add(&acc, &acc, &t, W, 1)) || (rc = dyad_mul(&t, &ey, &ax, W, 1)) ||
                (rc = dyad_add(&acc, &acc, &t, W, 1)) || (rc = dyad_mul(&t, &ey, &ex, W, 1)) || (rc = dyad_add(&acc, &acc, &t, W, 1)) ||
                (rc = dyad_add(&ay, &ay, &ey, W, 1)) || (rc = dyad_add(&ax, &ax, &ex, W, 1)) || (rc = dyad_mul(&t, &ay, &ax, W, 1)))
                break;
            if ((rc = dyad_add(&mass, &mass, &t, W, 1))) break;
            if (copies && b.units[0].bounded) {
                /* a copy's last column: its product's rounding to the output format */
                if ((rc = dyad_add(&gm, &gm, &t, W, 1))) break;
                if ((c + 1) % group == 0 && (!(rc = copy_delta(&acc, &gm, &b, &du, &deta, 1, &w))))
                    rc = dyad_set_si(&gm, 0, 0);
            }
        }
        /* the copies' additions in the output format */
        if (!rc && copies && in_tri && !bad && b.units[0].bounded) rc = copy_delta(&acc, &mass, &b, &du, &deta, (int64_t)(k / group) - 1, &w);
        if (!rc && !b.units[0].bounded) bad = 1;
        if (!rc && in_tri && !bad) {
            /* + gamma mass + 2 constant (both parts' sums for complex values) */
            if (!(rc = dyad_mul(&t, &mass, &b.units[0].gamma, W, 1)) && !(rc = dyad_add(&acc, &acc, &t, W, 1)) &&
                !(rc = dyad_times(&t, &b.units[0].constant, P == 2 ? 2 : 1, W)))
                rc = dyad_add(&acc, &acc, &t, W, 1);
        }
        for (int p = 0; !rc && p < (int)P; p++) {
            size_t slot = q * P + (size_t)p;
            if ((rc = bytes_load(&ref, ra + slot * osz, osz, ra_big))) break;
            int fl = 0, possible = bad ? FLAG_ANY : 0;
            if ((rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0))) break;
            if (!bad) {
                if ((rc = part_read(&v, out, ra, slot, ra_big))) break;
                if (v.kind != VALUE_FINITE) possible = FLAG_ANY;
                else if (!in_tri) {
                    /* exactly zero */
                } else if ((rc = ulp_up(&w, &v.v, &out->f)) || (rc = dyad_add(&w, &w, &acc, W, 1)) || (rc = sub_dir(&lo, &v.v, &w, W, 0)) ||
                           (rc = dyad_add(&hi, &v.v, &w, W, 1))) {
                    break;
                }
            }
            if ((rc = final_bounds(&btol, &blow, &bhigh, &fl, &out->f, &f64->f, rnd, ovf, flush, compute->emin, &lo, &hi, &ref, W, possible))) break;
            size_t at = slot - t0 * P; /* the outputs hold elements t0 .. t1 - 1 */
            bytes_store(tol + at * fsz, fsz, &btol);
            bytes_store(low + at * osz, osz, &blow);
            bytes_store(high + at * osz, osz, &bhigh);
            flags[at] = (unsigned char)fl;
        }
    }
    #undef MAGERR
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_free(all[a]);
    dyad_free(&v.v);
    dyad_free(&e.v);
    big_free(&btol);
    big_free(&blow);
    big_free(&bhigh);
    big_free(&ref);
    sum_bounds_free(&b);
    return rc;
}

/* ------------------------------------------------------------------ the Cholesky check (proofs/cholesky.md, The check)

   Element (i, j), j <= i, of the implementation's lower factor L' is one step: start a_ij, products l'_ik conj(l'_jk)
   (k < j), then a quotient by the real l'_jj (i > j) or a root (i = j). A diagonal must be real and not negative (a
   correct root is), and the other triangle zero. */

void ccheck_free(ccheck *x) {
    for (size_t i = 0; x->bounds && i < x->n; i++) sum_bounds_free(&x->bounds[i]);
    free(x->bounds);
    free(x->A);
    free(x->L);
    free(x->ra);
    free(x->status);
    dyad_free(&x->kq);
    dyad_free(&x->rcp);
    dyad_free(&x->eta);
    dyad_free(&x->root);
    dyad_free(&x->du);
    dyad_free(&x->deta);
    memset(x, 0, sizeof *x);
}

/* kq = (1 + 2 c u)(1 + u)**2 - 1 (c = ulps_num / ulps_den, at least 1/2) and rcp = 1 / (1 - kq), rounded up */
int ccheck_quotient(dyad *kq, dyad *rcp, const floatfmt *compute, int64_t ulps_num, int64_t ulps_den) {
    int64_t p = compute->man_bits + 1;
    dyad u, c, one, t, s;
    dyad *all[] = {&u, &c, &one, &t, &s};
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_init(all[a]);
    int rc = dyad_set_si(&u, 1, -p);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_ratio(&c, ulps_num < 1 || 2 * ulps_num < ulps_den ? 1 : ulps_num, ulps_num < 1 || 2 * ulps_num < ulps_den ? 2 : ulps_den, W, 1);
    /* t = 1 + 2 c u; s = (1 + u)**2 */
    if (!rc && !(rc = dyad_mul(&t, &c, &u, W, 1)) && !(rc = dyad_shift(&t, 1))) rc = dyad_add(&t, &one, &t, W, 1);
    if (!rc && !(rc = dyad_add(&s, &one, &u, W, 1))) rc = dyad_mul(&s, &s, &s, W, 1);
    if (!rc && !(rc = dyad_mul(&t, &t, &s, W, 1))) rc = sub_dir(kq, &t, &one, W, 1);
    if (!rc && !(rc = sub_dir(&s, &one, kq, W, 0))) rc = dyad_div(rcp, &one, &s, W, 1);
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_free(all[a]);
    return rc;
}

int ccheck_init(ccheck *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, const floatfmt *compute, int flush, int standard,
                const unsigned char *A, int a_big, const unsigned char *L, int l_big, const partfmt *f64, const unsigned char *ra, int ra_big, int64_t ulps_num,
                int64_t ulps_den) {
    memset(x, 0, sizeof *x);
    dyad *all[] = {&x->kq, &x->rcp, &x->eta, &x->root, &x->du, &x->deta};
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_init(all[a]);
    x->count = count, x->n = n, x->parts = parts, x->flush = flush, x->standard = standard, x->in = *in, x->out = *out, x->c = *compute;
    x->a_big = a_big, x->l_big = l_big, x->f64 = *f64, x->ra_big = ra_big;
    size_t P = (size_t)parts, cells = count * n * n * P;
    x->A = dup(A, cells * part_size(in));
    x->L = dup(L, cells * part_size(out));
    x->ra = ra ? dup(ra, cells * part_size(f64)) : NULL;
    x->status = calloc((count * n * n) > 0 ? count * n * n : 1, 1);
    x->bounds = calloc(n ? n : 1, sizeof *x->bounds);
    if (!x->A || !x->L || (ra && !x->ra) || !x->status || !x->bounds) {
        ccheck_free(x);
        return EXACTREF_NOMEM;
    }
    int rc = 0;
    for (size_t j = 0; !rc && j < n; j++) {
        int64_t terms = (int64_t)(parts == 2 ? 2 * j + 1 : j + 1);
        if ((rc = sum_bounds_init(&x->bounds[j], compute, flush, terms, terms - 1, standard == 3 ? TERMS_EXACT : TERMS_ROUNDED, W))) x->n = j;
    }
    /* the quotient by the real diagonal, per part: a division, the product with the rounded reciprocal of l_jj, or the
       product with a reciprocal root of the pivot's sum by a library function within c = ulps ulps (MKL's float32 at
       n = 16): ((1 + 2 c u)(1 + u)**2 - 1) / (1 - that), the largest of the three for c >= 1/2 */
    dyad unused;
    dyad_init(&unused);
    if (!rc) rc = tcheck_quotient(&unused, &x->rcp, &x->eta, compute, flush, 1);
    dyad_free(&unused);
    if (!rc) rc = ccheck_quotient(&x->kq, &x->rcp, compute, ulps_num, ulps_den);
    /* the root's part: (2u + u**2) / (1 - u)**2 */
    if (!rc) {
        int64_t p = compute->man_bits + 1;
        dyad u, t, one;
        dyad_init(&u);
        dyad_init(&t);
        dyad_init(&one);
        if (!(rc = dyad_set_si(&u, 1, -p)) && !(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_mul(&t, &u, &u, W, 1)) && !(rc = dyad_set_si(&x->root, 1, 1 - p)) &&
            !(rc = dyad_add(&x->root, &x->root, &t, W, 1)) && !(rc = sub_dir(&t, &one, &u, W, 0)) && !(rc = dyad_mul(&t, &t, &t, W, 0)))
            rc = dyad_div(&x->root, &x->root, &t, W, 1);
        dyad_free(&u);
        dyad_free(&t);
        dyad_free(&one);
    }
    x->wide = !floatfmt_same(compute, &out->f);
    if (!rc && x->wide) {
        int64_t po = out->f.man_bits + 1;
        dyad one, t;
        dyad_init(&one);
        dyad_init(&t);
        if (!(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_set_si(&t, 1, -po)) && !(rc = sub_dir(&x->du, &one, &t, W, 0)))
            rc = dyad_div(&x->du, &t, &x->du, W, 1);
        if (!rc) rc = dyad_set_si(&x->deta, 1, flush ? out->f.emin : out->f.emin - po);
        dyad_free(&one);
        dyad_free(&t);
    }
    if (rc) ccheck_free(x);
    return rc;
}

/* r = du |v| + deta, the output rounding's shift (x's units) */
static int cdelta(dyad *r, const ccheck *x, const dyad *v) {
    dyad a = *v;
    a.m.neg = 0;
    int rc = dyad_mul(r, &x->du, &a, W, 1);
    return rc ? rc : dyad_add(r, r, &x->deta, W, 1);
}

/* One row i of batch m: tile t = m * n + i. */
int ccheck_tile(ccheck *x, size_t t) {
    size_t n = x->n, m = t / n, i = t % n, P = (size_t)x->parts, cells = n * n * P;
    int cplx = P == 2;
    terms tm[2];
    terms_init(&tm[0]);
    terms_init(&tm[1]);
    size_t *order = malloc((2 * n + 2) * sizeof *order);
    dyad s, rho, E, run, tmp, N, prod, extra, d1, q;
    dyad *all[] = {&s, &rho, &E, &run, &tmp, &N, &prod, &extra, &d1, &q};
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_init(all[a]);
    value av[2], yv[2], dv[2], li[2], lj[2], rv;
    for (int p = 0; p < 2; p++) {
        dyad_init(&av[p].v);
        dyad_init(&yv[p].v);
        dyad_init(&dv[p].v);
        dyad_init(&li[p].v);
        dyad_init(&lj[p].v);
    }
    dyad_init(&rv.v);
    int rc = order ? 0 : EXACTREF_NOMEM;
    #define LAT(r, c, p) (m * cells + ((r) * n + (c)) * P + (size_t)(p))
    for (size_t j = 0; !rc && j < n; j++) {
        unsigned char *st = &x->status[(m * n + i) * n + j];
        int special = 0, outside = 0;
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = part_read(&yv[p], &x->out, x->L, LAT(i, j, p), x->l_big))) break;
            if (yv[p].kind != VALUE_FINITE) special = 1;
        }
        if (rc) break;
        if (j > i) {
            /* Normally zero. The all-NaN factor is allowed only where the
               forward bound carries that flag for this matrix. */
            int z = 1;
            for (int p = 0; p < (int)P; p++)
                if (yv[p].v.m.n) z = 0;
            *st = special ? STEP_FLAGS : z ? STEP_COVERED : STEP_OUTSIDE;
            continue;
        }
        /* the diagonal l'_jj: real, not negative */
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = part_read(&dv[p], &x->out, x->L, LAT(j, j, p), x->l_big))) break;
            if (dv[p].kind != VALUE_FINITE) special = 1;
        }
        if (rc) break;
        if (special) {
            *st = STEP_FLAGS;
            continue;
        }
        if ((cplx && dv[1].v.m.n) || dyad_sign(&dv[0].v) < 0) {
            *st = STEP_OUTSIDE;
            continue;
        }
        if (i > j && !dv[0].v.m.n) {
            *st = STEP_FLAGS;
            continue;
        }
        for (int p = 0; !rc && p < (int)P; p++) rc = terms_reset(&tm[p], 2 * n + 2);
        if (!rc) rc = dyad_set_si(&extra, 0, 0);
        /* the start a_ij (its radius with inputs given as results); a diagonal's imaginary part is not read */
        for (int p = 0; !rc && !special && p < (int)P; p++) {
            if (i == j && p == 1) {
                rc = dyad_set_si(&av[p].v, 0, 0);
                if (!rc) rc = terms_push(&tm[p], &av[p].v, 0);
                continue;
            }
            if ((rc = part_read(&av[p], &x->in, x->A, LAT(i, j, p), x->a_big))) break;
            if (av[p].kind != VALUE_FINITE) {
                special = 1;
                break;
            }
            if ((rc = terms_push(&tm[p], &av[p].v, x->flush && below(&av[p].v, x->c.emin)))) break;
            if (x->ra) {
                if ((rc = part_read(&rv, &x->f64, x->ra, LAT(i, j, p), x->ra_big))) break;
                if (rv.kind != VALUE_FINITE) special = 1;
                else if (!(rc = dyad_add(&tm[p].mass, &tm[p].mass, &rv.v, W, 1)) && !(rc = dyad_add(&tm[p].moved, &tm[p].moved, &rv.v, W, 1)))
                    rc = dyad_add(&extra, &extra, &rv.v, W, 1);
            }
        }
        /* the products' terms: -(l_ik conj(l_jk)); Re -(ar br) - (ai bi), Im -(ai br) + (ar bi) */
        for (size_t k = 0; !rc && !special && k < j; k++) {
            for (int p = 0; !rc && p < (int)P; p++) {
                if ((rc = part_read(&li[p], &x->out, x->L, LAT(i, k, p), x->l_big))) break;
                if ((rc = part_read(&lj[p], &x->out, x->L, LAT(j, k, p), x->l_big))) break;
                if (li[p].kind != VALUE_FINITE || lj[p].kind != VALUE_FINITE) special = 1;
            }
            if (rc || special) break;
            for (int pp = 0; !rc && pp < (int)P; pp++)
                for (int a = 0; !rc && a < (int)P; a++) {
                    /* Re: (a, a); Im: (ai, br) then (ar, bi) */
                    int ia = cplx && pp == 1 ? 1 - a : a, ja = a;
                    if (cplx && pp == 1) ia = a == 0 ? 1 : 0, ja = a == 0 ? 0 : 1;
                    if ((rc = dyad_mul_exact(&prod, &li[ia].v, &lj[ja].v))) break;
                    int negate = !(cplx && pp == 1 && a == 1);
                    if (negate && (rc = dyad_neg(&prod, &prod))) break;
                    int moves = x->flush && (below(&li[ia].v, x->c.emin) || below(&lj[ja].v, x->c.emin));
                    if (i == j && pp == 1) continue; /* a diagonal's sum is real */
                    rc = terms_push(&tm[pp], &prod, moves);
                }
            /* a wider compute format: |l_jk| delta(l_ik) + |l_ik| delta(l_jk) + delta delta, per part pair */
            for (int a = 0; !rc && x->wide && a < (int)P; a++)
                for (int b = 0; !rc && b < (int)P; b++) {
                    dyad ai = li[a].v, bj = lj[b].v, e1, e2;
                    ai.m.neg = 0, bj.m.neg = 0;
                    dyad_init(&e1);
                    dyad_init(&e2);
                    if (!(rc = cdelta(&e1, x, &li[a].v)) && !(rc = cdelta(&e2, x, &lj[b].v)) && !(rc = dyad_mul(&d1, &bj, &e1, W, 1)) &&
                        !(rc = dyad_add(&extra, &extra, &d1, W, 1)) && !(rc = dyad_mul(&d1, &ai, &e2, W, 1)) && !(rc = dyad_add(&extra, &extra, &d1, W, 1)) &&
                        !(rc = dyad_mul(&d1, &e1, &e2, W, 1)))
                        rc = dyad_add(&extra, &extra, &d1, W, 1);
                    dyad_free(&e1);
                    dyad_free(&e2);
                }
        }
        if (rc) break;
        if (special) {
            *st = STEP_FLAGS;
            continue;
        }
        /* the own output's shifts with a wider compute format: |d| delta(y) + |y| delta(d) + delta delta (off the
           diagonal), 2 |y| delta(y) + delta**2 on it */
        if (x->wide) {
            dyad ey, ed;
            dyad_init(&ey);
            dyad_init(&ed);
            for (int p = 0; !rc && p < (int)P; p++) {
                dyad ay = yv[p].v, ad = dv[0].v;
                ay.m.neg = 0, ad.m.neg = 0;
                if ((rc = cdelta(&ey, x, &yv[p].v)) || (rc = cdelta(&ed, x, &dv[0].v))) break;
                if (i == j) {
                    if (!(rc = dyad_mul(&d1, &ay, &ey, W, 1)) && !(rc = dyad_shift(&d1, 1)) && !(rc = dyad_add(&extra, &extra, &d1, W, 1)) &&
                        !(rc = dyad_mul(&d1, &ey, &ey, W, 1)))
                        rc = dyad_add(&extra, &extra, &d1, W, 1);
                    break;
                }
                if (!(rc = dyad_mul(&d1, &ad, &ey, W, 1)) && !(rc = dyad_add(&extra, &extra, &d1, W, 1)) && !(rc = dyad_mul(&d1, &ay, &ed, W, 1)) &&
                    !(rc = dyad_add(&extra, &extra, &d1, W, 1)) && !(rc = dyad_mul(&d1, &ey, &ed, W, 1)))
                    rc = dyad_add(&extra, &extra, &d1, W, 1);
            }
            dyad_free(&ey);
            dyad_free(&ed);
            if (rc) break;
        }
        int flags = 0;
        for (int p = 0; !rc && p < (int)P; p++) {
            if (i == j && p == 1) continue;
            if ((rc = dyad_set_si(&s, 0, 0))) break;
            for (size_t a = 0; !rc && a < tm[p].n; a++) rc = dyad_add_exact(&s, &s, &tm[p].t[a]);
            /* rho = d y - s, or y**2 - s */
            if (!rc) rc = i == j ? dyad_mul_exact(&rho, &yv[0].v, &yv[0].v) : dyad_mul_exact(&rho, &dv[0].v, &yv[p].v);
            if (!rc && !(rc = dyad_neg(&tmp, &s))) rc = dyad_add_exact(&rho, &rho, &tmp);
            int f = 0;
            if (!rc) rc = sum_error(&E, &f, &tm[p], &s, &x->bounds[j], x->standard, order, &run, &tmp, &N);
            flags |= f;
            if (rc) break;
            /* the last step's part */
            if (i == j) {
                if (!(rc = dyad_mul(&q, &yv[0].v, &yv[0].v, W, 1)) && !(rc = dyad_mul(&q, &q, &x->root, W, 1)) && x->flush) {
                    if (!(rc = dyad_set_si(&d1, 1, x->c.emin))) rc = dyad_add(&q, &q, &d1, W, 1);
                }
            } else {
                dyad ad = dv[0].v, ay = yv[p].v, a1;
                ad.m.neg = 0, ay.m.neg = 0;
                dyad_init(&a1);
                if (!(rc = dyad_mul(&q, &ad, &ay, W, 1)) && !(rc = dyad_mul(&q, &q, &x->kq, W, 1)) && !(rc = dyad_set_si(&a1, 1, 0)) &&
                    !(rc = dyad_add(&a1, &a1, &x->kq, W, 1)) && !(rc = dyad_mul(&a1, &a1, &ad, W, 1)) && !(rc = dyad_mul(&a1, &a1, &x->eta, W, 1)) &&
                    !(rc = dyad_add(&q, &q, &a1, W, 1)))
                    rc = dyad_mul(&q, &q, &x->rcp, W, 1);
                dyad_free(&a1);
            }
            if (!rc && !(rc = dyad_add(&tmp, &E, &q, W, 1)) && !(rc = dyad_add(&tmp, &tmp, &extra, W, 1))) {
                dyad ar = rho;
                ar.m.neg = 0;
                if (dyad_cmp(&ar, &tmp) > 0) outside = 1;
            }
        }
        if (rc) break;
        *st = flags ? STEP_FLAGS : outside ? STEP_OUTSIDE : STEP_COVERED;
    }
    #undef LAT
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_free(all[a]);
    for (int p = 0; p < 2; p++) {
        dyad_free(&av[p].v);
        dyad_free(&yv[p].v);
        dyad_free(&dv[p].v);
        dyad_free(&li[p].v);
        dyad_free(&lj[p].v);
    }
    dyad_free(&rv.v);
    terms_free(&tm[0]);
    terms_free(&tm[1]);
    free(order);
    return rc;
}

/* ------------------------------------------------------------------ cholesky's backward (proofs/cholesky.md, The backward)

   On the implementation's own factor L (lower) and gradient G, Q = L^H G L - M2 with M2 = Phi*(tril(L^H gL)) is
   enclosed by interval products (imat, 106-bit midpoints) and compared with the bound of PyTorch's three stages, by
   magnitudes |x| = |re| + |im| as upper bounds (ub): with g = gamma(kk) (kk = n + 6 real, 2 n + 12 complex: the solves'
   sums and any quotient by the real diagonal), E1 = gamma(k1) tril(|L|^T |gL|) + k1 eta (k1 = n real, 2 n complex),
     dM = Phi|(E1) + u (|M2| + Phi|(E1)) + eta,       Zb = ((1 + g) |G| |L| + e4) / (1 - g),
     |Q| <= |L|^T (g (Zb + |G| |L|) + e4) + g (|M2| + dM + |L|^T Zb) + e3 + dM,
   e3 and e4 the solves' absolute parts ((kk + 2 max |L|) eta, and with flush the reads of values below 2**emin as 0).
   With a wider compute format G's storing adds |L|^T delta(G) |L|; gL given as an earlier result adds
   Phi|(tril(|L|^T rho_g)). An element whose enclosure is not decided against the bound gets its exact Q. */

/* M = op(X) as an interval matrix: X n x n x P dyads (row-major), h its conjugate transpose */
static int imat_of(imat *M, const dyad *X, size_t n, int P, int h) {
    dyad t;
    dyad_init(&t);
    int rc = 0;
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++)
            for (int q = 0; !rc && q < P; q++) {
                const dyad *v = h ? &X[(j * n + i) * (size_t)P + (size_t)q] : &X[(i * n + j) * (size_t)P + (size_t)q];
                if (h && q == 1) {
                    if (!(rc = dyad_neg(&t, v))) rc = imat_set(M, q, i, j, &t, NULL);
                } else {
                    rc = imat_set(M, q, i, j, v, NULL);
                }
            }
    dyad_free(&t);
    return rc;
}

/* gamma(k) at the compute format's u, rounded up, as an upper bound */
static int gamma_ub(ub *r, int64_t k, const floatfmt *f) {
    int64_t p = f->man_bits + 1;
    dyad t, s, one;
    dyad_init(&t);
    dyad_init(&s);
    dyad_init(&one);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_set_si(&t, k, -p);
    if (!rc) rc = sub_dir(&s, &one, &t, W, 0);
    if (!rc) rc = dyad_div(&s, &t, &s, W, 1);
    if (!rc) rc = ub_of_dyad(r, &s);
    dyad_free(&t);
    dyad_free(&s);
    dyad_free(&one);
    return rc;
}

/* The bound of Q = L^H G L - M2 for PyTorch's three stages (this section's head), from upper bounds of |L| (lower),
   |G|, |gL| (lower), |M2|, and gL's radii (arg, or NULL): B, all n x n row-major. *bounded = 0 where g > 1/2 (no bound).
   Shared by the check and grad_A's forward bound (cholesky.c). */
int grad_bound(ub *B, int *bounded, const ub *aL, const ub *aG, const ub *agL, const ub *aM2, const ub *arg, size_t n, int Pi, const floatfmt *c,
               const floatfmt *out, int flush) {
    size_t nn = n * n, P = (size_t)Pi;
    ub *X1 = calloc(nn + 1, sizeof *X1), *X2 = calloc(nn + 1, sizeof *X2), *Zb = calloc(nn + 1, sizeof *Zb), *R = calloc(nn + 1, sizeof *R),
       *dM = calloc(nn + 1, sizeof *dM);
    int rc = (X1 && X2 && Zb && R && dM) ? 0 : EXACTREF_NOMEM;
    int64_t emin = c->emin;
    ub Lmax = {0, 0}, one = ub_make(1, 0);
    for (size_t a = 0; a < nn; a++)
        if (ub_le(Lmax, aL[a])) Lmax = aL[a];
    /* constants */
    int64_t pc = c->man_bits + 1, nk = (int64_t)n;
    int64_t kk = P == 1 ? nk + 6 : 2 * nk + 12, k1 = P == 1 ? nk : 2 * nk;
    ub g, g1, ginv, u = ub_make(1, -pc), eta = ub_make(1, flush ? emin : emin - pc), tiny = ub_make(1, emin);
    if (!rc) rc = gamma_ub(&g, kk, c);
    if (!rc) rc = gamma_ub(&g1, k1, c);
    *bounded = !rc && ub_le(g, ub_make(1, -1));
    if (!*bounded) goto done;
    /* 1 / (1 - g) <= 1 + 2 g for g <= 1/2 */
    ginv = ub_add(one, ub_shift(g, 1));
    ub es = ub_mul(ub_add(ub_make((uint64_t)kk, 0), ub_shift(Lmax, 1)), eta);
    /* E1, then dM = Phi|(E1) + u (|M2| + Phi|(E1)) + eta */
    if (!rc) rc = ub_matmul(X1, aL, 1, agL, 0, n);
    ub e1c = ub_mul(ub_make((uint64_t)k1, 0), eta);
    if (!rc && flush) {
        ub gmax = {0, 0};
        for (size_t a = 0; a < nn; a++)
            if (ub_le(gmax, agL[a])) gmax = agL[a];
        e1c = ub_add(e1c, ub_mul(ub_mul(ub_make((uint64_t)n, 0), ub_add(gmax, Lmax)), tiny));
    }
    for (size_t k = 0; !rc && k < n; k++)
        for (size_t l = 0; l < n; l++) {
            ub e = ub_add(ub_mul(g1, k >= l ? X1[k * n + l] : X1[l * n + k]), e1c), ph = ub_shift(e, -1);
            dM[k * n + l] = ub_add(ub_add(ph, ub_mul(u, ub_add(aM2[k * n + l], ph))), eta);
        }
    /* X2 = |G| |L|; e4 per row; Zb = ((1 + g) X2 + e4) / (1 - g) */
    if (!rc) rc = ub_matmul(X2, aG, 0, aL, 0, n);
    for (size_t i = 0; !rc && i < n; i++) {
        ub e4 = es;
        if (flush) {
            ub rs = {0, 0};
            for (size_t l = 0; l < n; l++) rs = ub_add(rs, aG[i * n + l]);
            e4 = ub_add(e4, ub_mul(rs, tiny));
        }
        for (size_t j = 0; j < n; j++) {
            Zb[i * n + j] = ub_mul(ub_add(ub_mul(ub_add(one, g), X2[i * n + j]), e4), ginv);
            /* R4 = g (Zb + X2) + e4, kept in R */
            R[i * n + j] = ub_add(ub_mul(g, ub_add(Zb[i * n + j], X2[i * n + j])), e4);
        }
    }
    /* B = |L|^T R4 */
    if (!rc) rc = ub_matmul(B, aL, 1, R, 0, n);
    /* + g (|M2| + dM + |L|^T Zb) + e3 + dM */
    if (!rc) rc = ub_matmul(X1, aL, 1, Zb, 0, n);
    for (size_t j = 0; !rc && j < n; j++) {
        ub e3 = es;
        if (flush) {
            ub cs = {0, 0};
            for (size_t r = 0; r < n; r++) cs = ub_add(cs, Zb[r * n + j]);
            e3 = ub_add(e3, ub_mul(cs, tiny));
        }
        for (size_t i = 0; i < n; i++) {
            size_t a = i * n + j;
            B[a] = ub_add(B[a], ub_add(ub_add(ub_mul(g, ub_add(ub_add(aM2[a], dM[a]), X1[a])), e3), dM[a]));
        }
    }
    /* a wider compute format: + |L|^T delta(G) |L|, delta(v) = u_O |v| / (1 - u_O) + eta_O */
    if (!rc && (c->man_bits > out->man_bits)) {
        int64_t po = out->man_bits + 1;
        ub uo = ub_mul(ub_make(1, -po), ub_add(one, ub_make(1, 1 - po))), etao = ub_make(1, flush ? out->emin : out->emin - po);
        for (size_t a = 0; a < nn; a++) R[a] = ub_add(ub_mul(uo, aG[a]), etao);
        if (!(rc = ub_matmul(X1, aL, 1, R, 0, n)) && !(rc = ub_matmul(X2, X1, 0, aL, 0, n)))
            for (size_t a = 0; a < nn; a++) B[a] = ub_add(B[a], X2[a]);
    }
    /* gL given as an earlier result: + Phi|(tril(|L|^T rho_g)) */
    if (!rc && arg) {
        if (!(rc = ub_matmul(X1, aL, 1, arg, 0, n)))
            for (size_t k = 0; k < n; k++)
                for (size_t l = 0; l < n; l++) B[k * n + l] = ub_add(B[k * n + l], ub_shift(k >= l ? X1[k * n + l] : X1[l * n + k], -1));
    }
done:
    (void)P;
    free(X1);
    free(X2);
    free(Zb);
    free(R);
    free(dM);
    return rc;
}

void bcheck_free(bcheck *x) {
    free(x->L);
    free(x->G);
    free(x->D);
    free(x->rg);
    free(x->status);
    memset(x, 0, sizeof *x);
}

int bcheck_init(bcheck *x, size_t count, size_t n, int parts, const partfmt *out, const partfmt *gin, const partfmt *f64, const floatfmt *compute, int flush,
                const unsigned char *L, int l_big, const unsigned char *G, int g_big, const unsigned char *D, int d_big, const unsigned char *rg, int rg_big) {
    memset(x, 0, sizeof *x);
    x->count = count, x->n = n, x->parts = parts, x->out = *out, x->gin = *gin, x->f64 = *f64, x->c = *compute, x->flush = flush;
    x->l_big = l_big, x->g_big = g_big, x->d_big = d_big, x->rg_big = rg_big;
    x->wide = compute->man_bits > out->f.man_bits;
    size_t cells = count * n * n * (size_t)parts;
    x->L = malloc(cells * part_size(out) + 1);
    x->G = malloc(cells * part_size(out) + 1);
    x->D = malloc(cells * part_size(gin) + 1);
    x->rg = rg ? malloc(cells * part_size(f64) + 1) : NULL;
    x->status = calloc(count * n * n + 1, 1);
    if (!x->L || !x->G || !x->D || (rg && !x->rg) || !x->status) {
        bcheck_free(x);
        return EXACTREF_NOMEM;
    }
    memcpy(x->L, L, cells * part_size(out));
    memcpy(x->G, G, cells * part_size(out));
    memcpy(x->D, D, cells * part_size(gin));
    if (rg) memcpy(x->rg, rg, cells * part_size(f64));
    return 0;
}

/* |x| = |re| + |im| of entry a of X (P parts), rounded up */
static ub mag_of(const dyad *X, size_t a, int P, int *rc) {
    ub r = {0, 0}, s;
    for (int q = 0; !*rc && q < P; q++) {
        dyad v = X[a * (size_t)P + (size_t)q]; /* a view */
        v.m.neg = 0;
        if (!(*rc = ub_of_dyad(&s, &v))) r = ub_add(r, s);
    }
    return r;
}

/* The exact Q_ij (its |re| + |im|) of element (i, j) */
static int exact_q(dyad *abs, const dyad *L, const dyad *G, const dyad *D, size_t n, int P, size_t i, size_t j) {
    dyad s[2], m2[2], p[2], t, u;
    dyad *all[] = {&s[0], &s[1], &m2[0], &m2[1], &p[0], &p[1], &t, &u};
    for (size_t a = 0; a < 8; a++) dyad_init(all[a]);
    int rc = 0;
    size_t Ps = (size_t)P;
#define E_(M, a, b, q) (&(M)[((a) * n + (b)) * Ps + (size_t)(q)])
    /* s = sum_k conj(L_ki) (sum_l G_kl L_lj) */
    for (size_t k = i; !rc && k < n; k++) {
        for (int q = 0; q < P; q++) dyad_set_si(&p[q], 0, 0);
        for (size_t l = j; !rc && l < n; l++) {
            const dyad *gr = E_(G, k, l, 0), *lr = E_(L, l, j, 0);
            if (P == 1) {
                if (!(rc = dyad_mul_exact(&t, gr, lr))) rc = dyad_add_exact(&p[0], &p[0], &t);
                continue;
            }
            const dyad *gi = E_(G, k, l, 1), *li = E_(L, l, j, 1);
            if (!(rc = dyad_mul_exact(&t, gr, lr)) && !(rc = dyad_mul_exact(&u, gi, li)) && !(rc = dyad_neg(&u, &u)) && !(rc = dyad_add_exact(&t, &t, &u)))
                rc = dyad_add_exact(&p[0], &p[0], &t);
            if (!rc && !(rc = dyad_mul_exact(&t, gr, li)) && !(rc = dyad_mul_exact(&u, gi, lr)) && !(rc = dyad_add_exact(&t, &t, &u)))
                rc = dyad_add_exact(&p[1], &p[1], &t);
        }
        const dyad *ar = E_(L, k, i, 0);
        if (rc) break;
        if (P == 1) {
            if (!(rc = dyad_mul_exact(&t, ar, &p[0]))) rc = dyad_add_exact(&s[0], &s[0], &t);
            continue;
        }
        const dyad *ai = E_(L, k, i, 1);
        /* conj(a) p: Re ar pr + ai pi, Im ar pi - ai pr */
        if (!(rc = dyad_mul_exact(&t, ar, &p[0])) && !(rc = dyad_mul_exact(&u, ai, &p[1])) && !(rc = dyad_add_exact(&t, &t, &u)))
            rc = dyad_add_exact(&s[0], &s[0], &t);
        if (!rc && !(rc = dyad_mul_exact(&t, ar, &p[1])) && !(rc = dyad_mul_exact(&u, ai, &p[0])) && !(rc = dyad_neg(&u, &u)) && !(rc = dyad_add_exact(&t, &t, &u)))
            rc = dyad_add_exact(&s[1], &s[1], &t);
    }
    /* M2_ij: (L^H gL)_ab / 2 for (a, b) = (i, j) (i >= j), else conj of (j, i) */
    size_t a = i >= j ? i : j, b = i >= j ? j : i;
    for (size_t r = a; !rc && r < n; r++) {
        const dyad *ur = E_(L, r, a, 0), *gr = E_(D, r, b, 0);
        if (P == 1) {
            if (!(rc = dyad_mul_exact(&t, ur, gr))) rc = dyad_add_exact(&m2[0], &m2[0], &t);
            continue;
        }
        const dyad *ui = E_(L, r, a, 1), *gi = E_(D, r, b, 1);
        if (!(rc = dyad_mul_exact(&t, ur, gr)) && !(rc = dyad_mul_exact(&u, ui, gi)) && !(rc = dyad_add_exact(&t, &t, &u)))
            rc = dyad_add_exact(&m2[0], &m2[0], &t);
        if (!rc && !(rc = dyad_mul_exact(&t, ur, gi)) && !(rc = dyad_mul_exact(&u, ui, gr)) && !(rc = dyad_neg(&u, &u)) && !(rc = dyad_add_exact(&t, &t, &u)))
            rc = dyad_add_exact(&m2[1], &m2[1], &t);
    }
#undef E_
    if (!rc && P == 2 && i < j) rc = dyad_neg(&m2[1], &m2[1]);
    if (!rc) rc = dyad_set_si(abs, 0, 0);
    for (int q = 0; !rc && q < P; q++) {
        if (m2[q].m.n) m2[q].e -= 1;
        if (!(rc = dyad_neg(&t, &m2[q])) && !(rc = dyad_add_exact(&t, &s[q], &t))) {
            t.m.neg = 0;
            rc = dyad_add_exact(abs, abs, &t);
        }
    }
    for (size_t z = 0; z < 8; z++) dyad_free(all[z]);
    return rc;
}

int bcheck_tile(bcheck *x, size_t m) {
    size_t n = x->n, P = (size_t)x->parts, nn = n * n, cells = nn * P;
    int Pi = x->parts;
    dyad *L = calloc(cells + 1, sizeof *L), *G = calloc(cells + 1, sizeof *G), *D = calloc(cells + 1, sizeof *D);
    ub *aL = calloc(nn + 1, sizeof *aL), *aG = calloc(nn + 1, sizeof *aG), *agL = calloc(nn + 1, sizeof *agL), *aM2 = calloc(nn + 1, sizeof *aM2),
       *R = calloc(nn + 1, sizeof *R), *B = calloc(nn + 1, sizeof *B);
    imat IL, ILH, IG, ID, P1, Q1, MM;
    imat *ims[] = {&IL, &ILH, &IG, &ID, &P1, &Q1, &MM};
    for (size_t a = 0; a < 7; a++) imat_clear(ims[a]);
    unsigned char *st = x->status + m * nn;
    int rc = (L && G && D && aL && aG && agL && aM2 && R && B) ? 0 : EXACTREF_NOMEM;
    for (size_t a = 0; !rc && a < cells; a++) {
        dyad_init(&L[a]);
        dyad_init(&G[a]);
        dyad_init(&D[a]);
    }
    value v;
    dyad_init(&v.v);
    dyad lo, hi, t, qa, bq;
    dyad *ds[] = {&lo, &hi, &t, &qa, &bq};
    for (size_t a = 0; a < 5; a++) dyad_init(ds[a]);
    int flags = 0;
    int64_t emin = x->c.emin;
    /* the implementation's L (lower), G (full), and gL (lower) */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++)
            for (size_t q = 0; !rc && q < P; q++) {
                size_t a = (i * n + j) * P + q, at = m * cells + a;
                if (j <= i) {
                    if ((rc = part_read(&v, &x->out, x->L, at, x->l_big))) break;
                    if (v.kind != VALUE_FINITE) flags = 1;
                    else if ((rc = dyad_copy(&L[a], &v.v))) break;
                    if ((rc = part_read(&v, &x->gin, x->D, at, x->d_big))) break;
                    if (v.kind != VALUE_FINITE) flags = 1;
                    else if ((rc = dyad_copy(&D[a], &v.v))) break;
                }
                if ((rc = part_read(&v, &x->out, x->G, at, x->g_big))) break;
                if (v.kind != VALUE_FINITE) flags = 1;
                else rc = dyad_copy(&G[a], &v.v);
            }
    /* a reciprocal of a diagonal entry below 2**emin, or a zero diagonal, has no step bound */
    for (size_t i = 0; !rc && !flags && i < n; i++) {
        const dyad *d = &L[(i * n + i) * P];
        if (!d->m.n || d->e + big_bits(&d->m) > -emin) flags = 1;
    }
    if (rc || flags) {
        if (!rc) memset(st, STEP_FLAGS, nn);
        goto done;
    }
    /* the enclosures: P1 = G L, Q1 = L^H P1, MM = L^H gL */
    for (size_t a = 0; !rc && a < 7; a++) rc = imat_init(ims[a], n, n, 2, Pi);
    if (!rc) rc = imat_of(&IL, L, n, Pi, 0);
    if (!rc) rc = imat_of(&ILH, L, n, Pi, 1);
    if (!rc) rc = imat_of(&IG, G, n, Pi, 0);
    if (!rc) rc = imat_of(&ID, D, n, Pi, 0);
    if (!rc) rc = imat_mul(&P1, &IG, &IL);
    if (!rc) rc = imat_mul(&Q1, &ILH, &P1);
    if (!rc) rc = imat_mul(&MM, &ILH, &ID);
    /* magnitudes */
    for (size_t a = 0; !rc && a < nn; a++) {
        aL[a] = mag_of(L, a, Pi, &rc);
        aG[a] = mag_of(G, a, Pi, &rc);
        agL[a] = mag_of(D, a, Pi, &rc);
    }
    /* |M2| from MM's enclosure */
    for (size_t k = 0; !rc && k < n; k++)
        for (size_t l = 0; !rc && l < n; l++) {
            ub s = {0, 0}, w;
            for (int q = 0; !rc && q < Pi; q++) {
                if ((rc = imat_ends(&lo, &hi, &MM, q, k >= l ? k : l, k >= l ? l : k))) break;
                lo.m.neg = 0;
                hi.m.neg = 0;
                if (!(rc = ub_of_dyad(&w, dyad_cmp(&lo, &hi) > 0 ? &lo : &hi))) s = ub_add(s, w);
            }
            aM2[k * n + l] = ub_shift(s, -1);
        }
    /* gL's radii as magnitudes (lower), for gL given as an earlier result */
    ub *arg = NULL;
    if (!rc && x->rg) {
        arg = R;
        for (size_t i = 0; !rc && i < n; i++)
            for (size_t j = 0; !rc && j < n; j++) {
                ub s = {0, 0}, w;
                for (size_t q = 0; !rc && j <= i && q < P; q++) {
                    if ((rc = part_read(&v, &x->f64, x->rg, m * cells + (i * n + j) * P + q, x->rg_big))) break;
                    if (v.kind != VALUE_FINITE) flags = 1;
                    else if (!(rc = ub_of_dyad(&w, &v.v))) s = ub_add(s, w);
                }
                R[i * n + j] = s;
            }
        if (!rc && flags) {
            memset(st, STEP_FLAGS, nn);
            goto done;
        }
    }
    int bounded = 0;
    if (!rc) rc = grad_bound(B, &bounded, aL, aG, agL, aM2, arg, n, Pi, &x->c, &x->out.f, x->flush);
    if (!rc && !bounded) {
        memset(st, STEP_FLAGS, nn);
        goto done;
    }
    /* each element: |Q| from the enclosures against B, else exactly */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++) {
            dyad up, down, a, b, c, d;
            dyad *zs[] = {&up, &down, &a, &b, &c, &d};
            for (size_t z = 0; z < 6; z++) dyad_init(zs[z]);
            rc = dyad_set_si(&up, 0, 0);
            if (!rc) rc = dyad_set_si(&down, 0, 0);
            for (int q = 0; !rc && q < Pi; q++) {
                /* Q's part: [a - d, b - c] for Q1 in [a, b] and M2 in [c, d] */
                if ((rc = imat_ends(&a, &b, &Q1, q, i, j)) || (rc = imat_ends(&c, &d, &MM, q, i >= j ? i : j, i >= j ? j : i))) break;
                if (q == 1 && i < j) {
                    if ((rc = dyad_neg(&t, &d)) || (rc = dyad_neg(&d, &c)) || (rc = dyad_copy(&c, &t))) break;
                }
                if (c.m.n) c.e -= 1;
                if (d.m.n) d.e -= 1;
                if ((rc = dyad_neg(&d, &d)) || (rc = dyad_add_exact(&lo, &a, &d)) || (rc = dyad_neg(&c, &c)) || (rc = dyad_add_exact(&hi, &b, &c))) break;
                /* up += max(|lo|, |hi|); down += the distance of [lo, hi] from 0 */
                dyad al = lo, ah = hi; /* views */
                al.m.neg = 0;
                ah.m.neg = 0;
                if ((rc = dyad_add_exact(&up, &up, dyad_cmp(&al, &ah) > 0 ? &al : &ah))) break;
                if (dyad_sign(&lo) > 0) rc = dyad_add_exact(&down, &down, &lo);
                else if (dyad_sign(&hi) < 0) rc = dyad_add_exact(&down, &down, &ah);
            }
            if (!rc) rc = ub_to_dyad(&bq, B[i * n + j]);
            if (!rc) {
                if (dyad_cmp(&up, &bq) <= 0) {
                    st[i * n + j] = STEP_COVERED;
                } else if (dyad_cmp(&down, &bq) > 0) {
                    st[i * n + j] = STEP_OUTSIDE;
                } else if (!(rc = exact_q(&qa, L, G, D, n, Pi, i, j))) {
                    st[i * n + j] = dyad_cmp(&qa, &bq) <= 0 ? STEP_COVERED : STEP_OUTSIDE;
                }
            }
            for (size_t z = 0; z < 6; z++) dyad_free(zs[z]);
        }
done:
    for (size_t a = 0; L && G && D && a < cells; a++) {
        dyad_free(&L[a]);
        dyad_free(&G[a]);
        dyad_free(&D[a]);
    }
    free(L);
    free(G);
    free(D);
    free(aL);
    free(aG);
    free(agL);
    free(aM2);
    free(R);
    free(B);
    for (size_t a = 0; a < 7; a++) imat_free(ims[a]);
    dyad_free(&v.v);
    for (size_t a = 0; a < 5; a++) dyad_free(ds[a]);
    return rc;
}
