/* softmax, log_softmax and logsumexp over rows (internal; proofs/logsumexp.md, proofs/softmax.md,
   proofs/log_softmax.md): the row program's bounds, the normal answers, and the references of softmax, of
   log_softmax and of log_softmax's and logsumexp's gradients. A row is n elements x_j; m is its largest, the
   weights are w_j = exp(x_j - m) and W is their sum. An element of -inf has the weight 0 and is not kept. */
#include <stdlib.h>

#include "exactref.h"

static void init_dyads(dyad **all, size_t n) {
    for (size_t i = 0; i < n; i++) dyad_init(all[i]);
}

static void free_dyads(dyad **all, size_t n) {
    for (size_t i = 0; i < n; i++) dyad_free(all[i]);
}

/* [lo, hi] encloses exp(x) for a dyadic x <= 0, each end at p bits: 1 at 0, and below -2**40 from 0 to exp(-2**40) */
int weight_ends(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    if (!x->m.n) {
        int rc = dyad_set_si(lo, 1, 0);
        return rc ? rc : dyad_set_si(hi, 1, 0);
    }
    int rc = exp_clamped(lo, x, p, 0);
    return rc ? rc : exp_clamped(hi, x, p, 1);
}

/* ---- the row program's bounds ---- */

typedef struct {
    size_t n, cap, back;
    ivl *e, *d;          /* per element: its weight's interval, and its shifted value's */
    dyad *c, *q;         /* per element: a term of a sum as a centre and a radius */
    unsigned char *kept; /* per element: finite, so its weight is not 0 */
    /* a backward's (back): per element the upstream gradient's centre and radius, the forward's stored output, and
       its state (an O_ value) */
    dyad *gc, *gq;
    ivl *o;
    unsigned char *state, *all;
} row;

static void row_free(row *r) {
    for (size_t j = 0; j < r->cap; j++) {
        ivl_free(&r->e[j]);
        ivl_free(&r->d[j]);
        dyad_free(&r->c[j]);
        dyad_free(&r->q[j]);
    }
    for (size_t j = 0; j < r->back; j++) {
        dyad_free(&r->gc[j]);
        dyad_free(&r->gq[j]);
        ivl_free(&r->o[j]);
    }
    free(r->e);
    free(r->d);
    free(r->c);
    free(r->q);
    free(r->kept);
    free(r->gc);
    free(r->gq);
    free(r->o);
    free(r->state);
    free(r->all);
}

static int row_init(row *r, size_t n, int back) {
    size_t slots = n ? n : 1;
    r->n = n;
    r->cap = r->back = 0;
    r->e = malloc(slots * sizeof *r->e);
    r->d = malloc(slots * sizeof *r->d);
    r->c = malloc(slots * sizeof *r->c);
    r->q = malloc(slots * sizeof *r->q);
    r->kept = malloc(slots);
    r->gc = back ? malloc(slots * sizeof *r->gc) : NULL;
    r->gq = back ? malloc(slots * sizeof *r->gq) : NULL;
    r->o = back ? malloc(slots * sizeof *r->o) : NULL;
    r->state = back ? malloc(slots) : NULL;
    r->all = back ? malloc(slots) : NULL;
    if (!r->e || !r->d || !r->c || !r->q || !r->kept || (back && (!r->gc || !r->gq || !r->o || !r->state || !r->all))) {
        row_free(r);
        return EXACTREF_NOMEM;
    }
    for (size_t j = 0; j < n; j++) {
        ivl_init(&r->e[j]);
        ivl_init(&r->d[j]);
        dyad_init(&r->c[j]);
        dyad_init(&r->q[j]);
    }
    r->cap = n;
    for (size_t j = 0; back && j < n; j++) {
        dyad_init(&r->gc[j]);
        dyad_init(&r->gq[j]);
        ivl_init(&r->o[j]);
        r->all[j] = 1;
    }
    r->back = back ? n : 0;
    return 0;
}

typedef struct {
    const floatfmt *compute, *out, *f64;
    int flush, rnd, ovf, normal, methods;
    int64_t w;
    size_t size;
    round_bound lib_exp, lib_log, half, held, stored, wide;
    int has_held, has_stored, has_wide;
    int narrow; /* the forward's kernel is one of PyTorch's reduced-precision kernels (reduced below) */
    dyad one, r, zero;
    sum_bounds held_sum, leaf_sum; /* sums.c's constants for a row's sum: of values of the compute format, and of terms it rounds */
    unsigned char *special;        /* a backward's forward: per output, 1 + the flags of an output that has no interval, else 0 (or NULL) */
} program;

static void program_free(program *g) {
    round_bound *leans[] = {&g->lib_exp, &g->lib_log, &g->half, &g->held, &g->stored, &g->wide};
    for (size_t i = 0; i < sizeof leans / sizeof *leans; i++) lean_free(leans[i]);
    dyad *all[] = {&g->one, &g->r, &g->zero};
    free_dyads(all, sizeof all / sizeof *all);
    sum_bounds_free(&g->held_sum);
    sum_bounds_free(&g->leaf_sum);
}

/* The constants of a row program over rows of n elements: held is the format the input is converted to first, stored
   the format the stored methods round to, wide the format a backward's intermediate results are stored in where it
   does not hold the compute format's values; each or NULL. */
static int program_init(program *g, size_t n, const floatfmt *compute, const floatfmt *held, const floatfmt *stored, const floatfmt *wide, int flush,
                        int64_t exp_num, int64_t exp_den, int64_t log_num, int64_t log_den, int normal, int methods, const floatfmt *out,
                        const floatfmt *f64, size_t size, int rnd, int ovf, int64_t w) {
    g->compute = compute;
    g->out = out;
    g->f64 = f64;
    g->flush = flush;
    g->rnd = rnd;
    g->ovf = ovf;
    g->normal = normal;
    g->methods = methods;
    g->w = w;
    g->size = size;
    g->has_held = held != NULL;
    g->has_stored = stored != NULL;
    g->has_wide = wide != NULL;
    g->special = NULL;
    g->narrow = 0;
    round_bound *leans[] = {&g->lib_exp, &g->lib_log, &g->half, &g->held, &g->stored, &g->wide};
    for (size_t i = 0; i < sizeof leans / sizeof *leans; i++) lean_init(leans[i]);
    round_bound spare;
    lean_init(&spare);
    dyad *all[] = {&g->one, &g->r, &g->zero};
    init_dyads(all, sizeof all / sizeof *all);
    int64_t depth = n > 0 ? (int64_t)n - 1 : 0;
    int rc = sum_bounds_init(&g->held_sum, compute, flush, (int64_t)n, depth, TERMS_HELD, w);
    int rc2 = sum_bounds_init(&g->leaf_sum, compute, flush, (int64_t)n, depth, 0, w);
    if (!rc) rc = rc2;
    if (!rc && !(rc = library_boundaries(&g->lib_exp, &g->half, compute, flush, exp_num, exp_den)) &&
        !(rc = library_boundaries(&g->lib_log, &g->half, compute, flush, log_num, log_den)) &&
        !(held && (rc = library_boundaries(&spare, &g->held, held, 0, 1, 2))) && !(stored && (rc = library_boundaries(&spare, &g->stored, stored, 0, 1, 2))) &&
        !(wide && (rc = library_boundaries(&spare, &g->wide, wide, 0, 1, 2))) && !(rc = dyad_set_si(&g->one, 1, 0)) &&
        !(rc = dyad_set_si(&g->r, 1, -(compute->man_bits + 1))))
        rc = dyad_set_si(&g->zero, 0, 0);
    lean_free(&spare);
    return rc;
}

/* One output written from its interval before the final rounding ([lo, hi], or NULL for none) and the non-finite
   values that may occur. */
static int emit(const program *g, unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, size_t el, const dyad *lo,
                const dyad *hi, const unsigned char *ref_bytes, int may, bigint *ref, bigint *tol, bigint *low, bigint *high) {
    int found = 0, rc = bytes_load(ref, ref_bytes, g->size, 0);
    if (g->special) g->special[el] = lo ? 0 : (unsigned char)(1 + may);
    if (!rc) rc = final_bounds(tol, low, high, &found, g->out, g->f64, g->rnd, g->ovf, g->flush, g->compute->emin, lo, hi, ref, g->w, may);
    if (rc) return rc;
    bytes_store(tols + el * 8, 8, tol);
    bytes_store(lows + el * g->size, g->size, low);
    bytes_store(highs + el * g->size, g->size, high);
    flags[el] = (unsigned char)found;
    return 0;
}

/* The computed sum of a row's terms (proofs/logsumexp.md, The sum): term j, where use[j] is set, is a number in
   [c_j - q_j, c_j + q_j]. The bounds are sums.c's (Lemma S for the normal standard, over index order and 2, 4, 8, and
   16 lanes; Lemma A for any order; Lemma O's overflow sides in *flags), which take exact integers at one exponent: each
   centre is cut to a multiple of 2**e, e far below the largest term (twice the precision p and 128 bits), and what
   the cut drops joins the radius, so the integers stay short whatever the terms' own exponents are. The radii are
   the terms' moved magnitudes; the node sums are the centres' (foundations.md, Results as inputs), or with outer
   those of the terms' largest magnitudes, which bound every node of every sum the terms can form: the rounding
   error's part of the bound then holds for each such sum on its own, as softmax's quotient needs. A term that is
   left out is exactly 0 in every implementation and keeps its position's lane (Lemma L). shape adds the trees of
   PyTorch's reduced-precision kernels (reduced, below; logsumexp.md, The sum): SUM_TAIL lanes 4, 8, and
   16 over the whole blocks of lanes, the rest of the terms then added to their total in order; SUM_PAIRED the
   combination that folds once and then adds in order, for 8, 16, and 32 lanes, and 32 lanes folded. */
enum { SUM_TAIL = 1, SUM_PAIRED = 2 };

/* A kernel in the 16-bit format k (bfloat16 or float16: exponent and fraction bits summing to 15) with a compute
   format c of more precision: PyTorch's reduced-precision kernels, which convert to c and sum in their own shapes */
static int reduced(const floatfmt *k, const floatfmt *c) {
    return k->exp_bits + k->man_bits == 15 && k->man_bits < c->man_bits;
}

static int terms_bounds(dyad *lo, dyad *hi, int *flags, const sum_bounds *sb, int normal, int outer, int shape, const dyad *c, const dyad *q,
                        const unsigned char *use, size_t n, int64_t p, int64_t w) {
    enum { TREES = 9, SLOTS = 91 };
    /* per tree: its lanes' first slot, its lanes, whether the terms past its whole blocks are added after (a tail), and its combinations */
    static const int first[TREES] = {0, 1, 3, 7, 15, 31, 63, 67, 75}, lanes[TREES] = {1, 2, 4, 8, 16, 32, 4, 8, 16};
    static const int tail[TREES] = {0, 0, 0, 0, 0, 0, 1, 1, 1};
    const unsigned in_order = LANES_IN_ORDER, folds = LANES_IN_ORDER | LANES_FOLDED, once = shape & SUM_PAIRED ? LANES_FOLD_ONCE : 0;
    const unsigned orders[TREES] = {0, in_order, LANES_IN_ORDER | LANES_PAIRWISE | LANES_FOLDED, folds | once, folds | once,
                                    shape & SUM_PAIRED ? LANES_FOLDED | LANES_FOLD_ONCE : 0, shape & SUM_TAIL ? folds : 0,
                                    shape & SUM_TAIL ? folds : 0, shape & SUM_TAIL ? folds : 0};
    int64_t top = 0;
    int found = 0, rc = 0, checked;
    *flags = 0;
    for (size_t j = 0; j < n; j++) {
        if (!use[j]) continue;
        if (c[j].m.n && (!found || top_bit(&c[j]) > top)) top = top_bit(&c[j]), found = 1;
        if (q[j].m.n && (!found || top_bit(&q[j]) > top)) top = top_bit(&q[j]), found = 1;
    }
    if (!found) {
        rc = dyad_set_si(lo, 0, 0);
        return rc ? rc : dyad_set_si(hi, 0, 0);
    }
    int64_t e = top - (2 * p + 128);
    bigint sum, mass, moved, N, C, Q, one, best, nodes[TREES], run[SLOTS];
    bigint *bigs[] = {&sum, &mass, &moved, &N, &C, &Q, &one, &best};
    bigint A; /* with outer: |C| + Q, a term's largest magnitude, in place of its centre */
    big_init(&A);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    for (int i = 0; i < TREES; i++) big_init(&nodes[i]);
    for (int i = 0; i < SLOTS; i++) big_init(&run[i]);
    dyad t[32], d;
    for (int i = 0; i < 32; i++) dyad_init(&t[i]);
    dyad_init(&d);
    size_t count[SLOTS] = {0};
    rc = big_set_word(&one, 1, 0);
    for (size_t j = 0; !rc && j < n; j++) {
        if (!use[j]) continue;
        if ((rc = dyad_to_fixed(&C, &c[j], -e, 0)) || (rc = dyad_to_fixed(&Q, &q[j], -e, 1)) || (rc = big_add(&Q, &Q, &one))) break;
        bigint a = big_magnitude(&C);
        if ((rc = big_add(&sum, &sum, &C)) || (rc = big_add(&mass, &mass, &a)) || (rc = big_add(&mass, &mass, &Q)) || (rc = big_add(&moved, &moved, &Q))) break;
        if (outer && (rc = big_add(&A, &a, &Q))) break;
        for (int tr = 0; !rc && normal && tr < TREES; tr++) {
            if (tr && !orders[tr]) continue;
            if (tail[tr] && j >= n - n % (size_t)lanes[tr]) {
                /* a term past the whole blocks joins the total of every term before it: index order's running sum */
                if (count[0] > 1) {
                    bigint m = big_magnitude(&run[0]);
                    rc = big_add(&nodes[tr], &nodes[tr], &m);
                }
                continue;
            }
            int l = first[tr] + (int)(j % (size_t)lanes[tr]);
            if ((rc = big_add(&run[l], &run[l], outer ? &A : &C))) break;
            if (count[l]++) {
                bigint m = big_magnitude(&run[l]);
                rc = big_add(&nodes[tr], &nodes[tr], &m);
            }
        }
    }
    for (int tr = 1; !rc && normal && tr < TREES; tr++) {
        /* the lanes' totals combined (Lemma L) */
        if (!orders[tr]) continue;
        unsigned long has = 0;
        for (int l = 0; !rc && l < lanes[tr]; l++) {
            if (count[first[tr] + l]) has |= 1ul << l;
            rc = dyad_from_big(&t[l], &run[first[tr] + l], 0);
        }
        if (!rc && !(rc = lane_combine_dyad(&d, t, has, lanes[tr], orders[tr])) && !(rc = dyad_to_fixed(&C, &d, 0, 1)))
            rc = big_add(&nodes[tr], &nodes[tr], &C);
    }
    for (int tr = 0; !rc && normal && tr < TREES; tr++) {
        if (big_cmp_mag(&nodes[tr], &best) > 0) rc = big_copy(&best, &nodes[tr]);
    }
    if (!rc && normal && !(rc = big_add(&N, &mass, &best)) && !(rc = big_shl(&N, &N, 1)))
        rc = sum_bounds_normal(lo, hi, &checked, flags, sb, &sum, &mass, &N, &moved, e, 0);
    else if (!rc && !normal)
        rc = sum_bounds_any_order(lo, hi, flags, sb, &sum, &mass, &moved, e, 0);
    if (!rc && !(rc = dyad_rnd(lo, lo, w, 0))) rc = dyad_rnd(hi, hi, w, 1);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    for (int i = 0; i < TREES; i++) big_free(&nodes[i]);
    for (int i = 0; i < SLOTS; i++) big_free(&run[i]);
    big_free(&A);
    for (int i = 0; i < 32; i++) dyad_free(&t[i]);
    dyad_free(&d);
    return rc;
}

/* c, q = the centre and the radius of [lo, hi] */
static int centre(dyad *c, dyad *q, const dyad *lo, const dyad *hi) {
    int rc = dyad_add_exact(c, lo, hi);
    if (!rc && !(rc = dyad_neg(q, lo)) && !(rc = dyad_add_exact(q, q, hi)) && !(rc = dyad_shift(c, -1))) rc = dyad_shift(q, -1);
    return rc;
}

/* One row's bounds. Outputs are numbered from el0: one for logsumexp, else one per element. */
static int row_bounds(const program *g, row *rw, int kind, const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rx, int rx_big,
                      const unsigned char *mx, size_t at, const partfmt *f64p, const unsigned char *refs, size_t ref0, unsigned char *tols,
                      unsigned char *lows, unsigned char *highs, unsigned char *flags, size_t el0) {
    size_t n = rw->n, outputs = kind == SM_LOGSUMEXP ? 1 : n, kept = 0;
    value vx, rad;
    dyad_init(&vx.v);
    dyad_init(&rad.v);
    ivl xi, m, z, l, q, one;
    ivl *ivls[] = {&xi, &m, &z, &l, &q, &one};
    for (size_t i = 0; i < sizeof ivls / sizeof *ivls; i++) ivl_init(ivls[i]);
    dyad zraw, t, u, floor_e, minus;
    dyad *all[] = {&zraw, &t, &u, &floor_e, &minus};
    init_dyads(all, sizeof all / sizeof *all);
    bigint ref, tol, low, high;
    bigint *bigs[] = {&ref, &tol, &low, &high};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    int64_t w = g->w;
    int any = 0, nan = 0, plus_inf = 0, unb, rc = 0, have_m = 0;
#define EMIT(el, lo, hi, may) emit(g, tols, lows, highs, flags, el0 + (el), lo, hi, refs + (ref0 + (el)) * g->size, may, &ref, &tol, &low, &high)
    /* pass 1: the elements' intervals (kept in d for now), and the largest */
    for (size_t j = 0; !rc && j < n; j++) {
        int unbounded, possible;
        rw->kept[j] = 0;
        if ((rc = part_read(&vx, px, x, at + j, x_big)) ||
            (rc = stored_radius(&rad, &unbounded, &possible, &vx, rx, rx_big, mx, at + j, f64p, part_flush_emin(px, g->compute->emin), g->flush)))
            break;
        if (unbounded || possible || (rad.v.m.n && vx.kind != VALUE_FINITE)) {
            any = 1;
        } else if (vx.kind == VALUE_NAN) {
            nan = 1;
        } else if (vx.kind == VALUE_INFINITE) {
            if (!vx.neg) plus_inf = 1;
        } else {
            ivl *d = &rw->d[j];
            if ((rc = dyad_neg(&minus, &rad.v)) || (rc = dyad_add_exact(&d->lo, &vx.v, &minus)) || (rc = dyad_add_exact(&d->hi, &vx.v, &rad.v))) break;
            unb = 0;
            if (g->has_held && (rc = lean_or_left(d, &g->held, w, &unb))) break;
            if (unb) {
                any = 1;
                continue;
            }
            rw->kept[j] = 1;
            kept++;
            if (!have_m || dyad_cmp(&d->lo, &m.lo) > 0) rc = dyad_copy(&m.lo, &d->lo);
            if (!rc && (!have_m || dyad_cmp(&d->hi, &m.hi) > 0)) rc = dyad_copy(&m.hi, &d->hi);
            have_m = 1;
        }
    }
    if (rc) goto done;
    if (any || nan || plus_inf || !kept) {
        /* no bound; or every output one special value: NaN, or logsumexp's inf (a +inf element) and -inf (no kept element) */
        int may = any ? FLAG_ANY : nan ? FLAG_NAN : kind != SM_LOGSUMEXP ? FLAG_NAN : plus_inf ? FLAG_PLUS_INF : FLAG_MINUS_INF;
        for (size_t el = 0; !rc && el < outputs; el++) rc = EMIT(el, NULL, NULL, may);
        goto done;
    }
    /* pass 2: d_j = fl(x_j - m), never above 0; e_j = exp(d_j) by the library function */
    if ((rc = dyad_set_si(&floor_e, 0, 0))) goto done;
    for (size_t j = 0; !rc && j < n; j++) {
        if (!rw->kept[j]) continue;
        ivl *d = &rw->d[j], *e = &rw->e[j];
        if ((rc = sub_dir(&t, &d->lo, &m.hi, w, 0)) || (rc = sub_dir(&u, &d->hi, &m.lo, w, 1))) break;
        if (dyad_sign(&u) > 0 && (rc = dyad_set_si(&u, 0, 0))) break;
        if ((rc = dyad_copy(&d->lo, &t)) || (rc = dyad_copy(&d->hi, &u))) break;
        unb = 0;
        if ((rc = lean_or_left(d, &g->half, w, &unb))) break;
        if (unb) {
            any = 1;
            break;
        }
        if (dyad_sign(&d->hi) > 0 && (rc = dyad_set_si(&d->hi, 0, 0))) break;
        if (!dyad_cmp(&d->lo, &d->hi)) {
            if ((rc = weight_ends(&e->lo, &e->hi, &d->lo, w))) break;
        } else if ((rc = exp_clamped(&e->lo, &d->lo, w, 0)) || (rc = exp_clamped(&e->hi, &d->hi, w, 1))) {
            break;
        }
        unb = 0;
        if ((rc = lean_or_left(e, &g->lib_exp, w, &unb))) break;
        if (!unb && (g->methods & SM_STORED_EXP) && g->has_stored) rc = lean_or_left(e, &g->stored, w, &unb);
        if (rc) break;
        if (unb) {
            any = 1;
            break;
        }
        if (dyad_sign(&e->lo) < 0 && (rc = dyad_set_si(&e->lo, 0, 0))) break; /* an exponential is not below zero */
        if ((rc = centre(&rw->c[j], &rw->q[j], &e->lo, &e->hi))) break;
        if (dyad_cmp(&e->lo, &floor_e) > 0) rc = dyad_copy(&floor_e, &e->lo);
    }
    if (rc) goto done;
    /* Z, the computed sum: sums.c's bounds for the terms, which are values of the compute format, and never below a
       term (each addition of numbers that are not negative gives at least the larger); the largest element's own
       weight is the library's exp(0) */
    if (!any) {
        int sides = 0;
        int shape = !g->narrow ? 0 : kind == SM_SOFTMAX ? SUM_TAIL : kind == SM_LOG_SOFTMAX ? SUM_PAIRED : 0;
        rc = terms_bounds(&zraw, &z.hi, &sides, &g->held_sum, g->normal, 1, shape, rw->c, rw->q, rw->kept, n, g->compute->man_bits + 1, w);
        if (sides) any = 1; /* the sum may pass the format's largest value */
    }
    if (rc) goto done;
    if (any) {
        for (size_t el = 0; !rc && el < outputs; el++) rc = EMIT(el, NULL, NULL, FLAG_ANY);
        goto done;
    }
    if ((rc = ivl_point(&one, &g->one)) || (rc = ivl_copy(&l, &one)) || (rc = lean_or_left(&l, &g->lib_exp, w, &unb)) || (rc = dyad_copy(&z.lo, &zraw)))
        goto done;
    if (dyad_cmp(&floor_e, &l.lo) < 0 && (rc = dyad_copy(&floor_e, &l.lo))) goto done;
    if (dyad_cmp(&z.lo, &floor_e) < 0 && (rc = dyad_copy(&z.lo, &floor_e))) goto done;
    if (dyad_sign(&z.lo) <= 0) {
        /* with flush and a wide library bound nothing keeps the sum above zero */
        for (size_t el = 0; !rc && el < outputs; el++) rc = EMIT(el, NULL, NULL, FLAG_ANY);
        goto done;
    }
    if (kind == SM_SOFTMAX) {
        int stored = (g->methods & SM_STORED_EXP) && g->has_stored;
        ivl factor;
        ivl_init(&factor);
        /* the reciprocal's own rounding, relative: 1 / Z is a normal number */
        if (!(rc = sub_dir(&factor.lo, &g->one, &g->r, w, 0))) rc = dyad_add(&factor.hi, &g->one, &g->r, w, 1);
        for (size_t j = 0; !rc && j < n; j++) {
            if (!rw->kept[j]) {
                rc = EMIT(j, &g->zero, &g->zero, 0); /* a weight of exactly 0 */
                continue;
            }
            const ivl *e = &rw->e[j];
            if (stored) {
                /* the value divided and the value summed may differ: Z over every term */
                if (!(rc = dyad_div(&q.lo, &e->lo, &z.hi, w, 0))) rc = dyad_div(&q.hi, &e->hi, &z.lo, w, 1);
            } else {
                /* e / (e + R + delta) grows with e: R the other terms' sum, delta the sum's error. The sum's upper
                   bound less this term's upper end bounds R + delta from above, and its lower bound less this term's
                   lower end from below: the bounds hold the term's own interval once. */
                if ((rc = sub_dir(&t, &z.hi, &e->hi, w, 1))) break;
                if (dyad_sign(&t) < 0 && (rc = dyad_set_si(&t, 0, 0))) break;
                if ((rc = dyad_add(&t, &t, &e->lo, w, 1))) break;
                rc = e->lo.m.n ? dyad_div(&q.lo, &e->lo, &t, w, 0) : dyad_set_si(&q.lo, 0, 0);
                if (rc || (rc = sub_dir(&t, &zraw, &e->lo, w, 0))) break;
                if (dyad_sign(&t) <= 0) {
                    rc = dyad_copy(&q.hi, &g->one); /* Z is at least the term */
                } else if (!(rc = dyad_add(&t, &t, &e->hi, w, 0))) {
                    rc = dyad_div(&q.hi, &e->hi, &t, w, 1);
                }
            }
            if (rc) break;
            unb = 0;
            if ((g->methods & SM_RECIPROCAL) && (rc = ivl_mul(&q, &q, &factor, w))) break;
            if ((rc = lean_or_left(&q, &g->half, w, &unb))) break;
            if (dyad_sign(&q.lo) < 0 && (rc = dyad_set_si(&q.lo, 0, 0))) break;
            rc = unb ? EMIT(j, NULL, NULL, FLAG_ANY) : EMIT(j, &q.lo, &q.hi, 0);
        }
        ivl_free(&factor);
        goto done;
    }
    /* L = log(Z) by the library function */
    int stored = (g->methods & SM_STORED_SUM) && g->has_stored;
    unb = 0;
    if (stored && (rc = lean_or_left(&z, &g->stored, w, &unb))) goto done;
    if (!unb && dyad_sign(&z.lo) > 0) {
        if ((rc = log_end(&l.lo, &z.lo, w, 0)) || (rc = log_end(&l.hi, &z.hi, w, 1)) || (rc = lean_or_left(&l, &g->lib_log, w, &unb))) goto done;
        if (!unb && stored && (rc = lean_or_left(&l, &g->stored, w, &unb))) goto done;
    } else {
        unb = 1;
    }
    if (unb) {
        for (size_t el = 0; !rc && el < outputs; el++) rc = EMIT(el, NULL, NULL, FLAG_ANY);
        goto done;
    }
    if (kind == SM_LOGSUMEXP) {
        if ((rc = ivl_add(&q, &l, &m, w)) || (rc = lean_or_left(&q, &g->half, w, &unb))) goto done;
        rc = unb ? EMIT(0, NULL, NULL, FLAG_ANY) : EMIT(0, &q.lo, &q.hi, 0);
        goto done;
    }
    for (size_t j = 0; !rc && j < n; j++) {
        if (!rw->kept[j]) {
            rc = EMIT(j, NULL, NULL, FLAG_MINUS_INF); /* -inf - m - log(Z) */
            continue;
        }
        unb = 0;
        if ((rc = ivl_sub(&q, &rw->d[j], &l, w)) || (rc = lean_or_left(&q, &g->half, w, &unb))) break;
        rc = unb ? EMIT(j, NULL, NULL, FLAG_ANY) : EMIT(j, &q.lo, &q.hi, 0);
    }
done:
#undef EMIT
    dyad_free(&vx.v);
    dyad_free(&rad.v);
    for (size_t i = 0; i < sizeof ivls / sizeof *ivls; i++) ivl_free(ivls[i]);
    free_dyads(all, sizeof all / sizeof *all);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    return rc;
}

/* The bounds of rows r0 .. r1 - 1 of n elements each (x holds rows of n; rx its radii as f64 values or NULL, mx
   its marks or NULL): per output the tolerance (f64's encoding), the lowest and highest finite output and the
   flags. kind is SM_LOGSUMEXP (one output per row), SM_SOFTMAX or SM_LOG_SOFTMAX (one per element); methods the
   SM_ methods of a named algorithm. held is the format the input is converted to first, or NULL; stored the format
   the stored_exp and stored_sum methods round to, or NULL. refs holds the reference's encodings, every row's. */
int softmax_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int kind, int methods, const partfmt *px,
                   const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t r0, size_t r1, size_t n,
                   const floatfmt *compute, const floatfmt *held, const floatfmt *stored, int flush, int64_t exp_num, int64_t exp_den,
                   int64_t log_num, int64_t log_den, int normal, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                   const unsigned char *refs, int64_t w) {
    program g;
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    row rw;
    size_t outputs = kind == SM_LOGSUMEXP ? 1 : n;
    int rc = row_init(&rw, n, 0);
    if (rc) return rc;
    rc = program_init(&g, n, compute, held, stored, NULL, flush, exp_num, exp_den, log_num, log_den, normal, methods, out, f64, size, rnd, ovf, w);
    g.narrow = reduced(out, compute); /* the kernel runs in the output's format: dtype, else the input's */
    for (size_t r = r0; !rc && r < r1; r++)
        rc = row_bounds(&g, &rw, kind, px, x, x_big, rx, rx_big, mx, r * n, &f64p, refs, r * outputs, tols, lows, highs, flags, (r - r0) * outputs);
    row_free(&rw);
    program_free(&g);
    return rc;
}

/* ---- the backwards' bounds ---- */

/* What a forward's stored output can be, from its bounds: a finite interval and nothing else, exactly -inf, exactly
   +inf, certainly NaN, or anything else. The forward's bounds are taken against a reference of zeros, so only their
   ranges and flags mean anything, and an output without an interval is read from the row program's own flags. */
enum { O_FINITE, O_MINUS_INF, O_PLUS_INF, O_NAN, O_UNKNOWN };

/* The state and the interval of one forward output from its bounds' encodings in the format f. */
static int stored_output(unsigned char *state, ivl *o, const floatfmt *f, const unsigned char *low, const unsigned char *high, size_t size, int flags,
                         int special, bigint *bits, bigint *sig) {
    int kind, neg, kind2, neg2, rc;
    int64_t e;
    if (special) {
        /* no interval: the special values the row program named */
        flags = special - 1;
        *state = flags == FLAG_MINUS_INF ? O_MINUS_INF : flags == FLAG_PLUS_INF ? O_PLUS_INF : flags == FLAG_NAN ? O_NAN : O_UNKNOWN;
        return 0;
    }
    if ((rc = bytes_load(bits, low, size, 0)) || (rc = floatfmt_decode(&kind, &neg, sig, &e, f, bits))) return rc;
    if (kind == VALUE_FINITE && !(rc = dyad_from_big(&o->lo, sig, e)) && neg && o->lo.m.n) o->lo.m.neg = 1;
    if (rc || (rc = bytes_load(bits, high, size, 0)) || (rc = floatfmt_decode(&kind2, &neg2, sig, &e, f, bits))) return rc;
    if (kind2 == VALUE_FINITE && !(rc = dyad_from_big(&o->hi, sig, e)) && neg2 && o->hi.m.n) o->hi.m.neg = 1;
    *state = kind == VALUE_FINITE && kind2 == VALUE_FINITE && !flags ? O_FINITE : O_UNKNOWN;
    return rc;
}

/* [lo, hi] encloses exp over the interval x, each end at w bits; *unb where no upper end is found */
static int exp_ivl(ivl *r, const ivl *x, int64_t w, const dyad *one, int *unb) {
    dyad t, m;
    dyad_init(&t);
    dyad_init(&m);
    int rc = 0;
    for (int up = 0; !rc && up < 2; up++) {
        const dyad *v = up ? &x->hi : &x->lo;
        dyad *end = up ? &r->hi : &r->lo;
        if (!v->m.n) {
            rc = dyad_copy(end, one);
        } else if (dyad_sign(v) < 0) {
            rc = exp_clamped(end, v, w, up);
        } else if (!(rc = dyad_neg(&m, v)) && !(rc = exp_clamped(&t, &m, w, !up))) {
            /* exp(v) = 1 / exp(-v) */
            if (!t.m.n) *unb = 1;
            else rc = dyad_div(end, one, &t, w, up);
        }
    }
    dyad_free(&t);
    dyad_free(&m);
    return rc;
}

/* A step whose result is stored: Lemma 1 at b (the compute format's rounding, or a library function's), then the
   rounding to the format the result is stored in where that does not hold the compute format's values. The step
   always rounds, so its values are the format's (lean_ivl snaps the ends to its grid). */
static int stored_step(ivl *x, const program *g, const round_bound *b, int *unb) {
    int rc = lean_ivl(x, b, g->w, unb);
    if (!rc && !*unb && g->has_wide) rc = lean_ivl(x, &g->wide, g->w, unb);
    return rc;
}

/* x's ends moved inward to values of the format f: for an interval of a computed value, which is one. */
static int snap_inward(ivl *x, const floatfmt *f, bigint *bits, bigint *sig) {
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    int kind = VALUE_NAN, neg, kind2 = VALUE_NAN, neg2, rc;
    int64_t e;
    if (!(rc = encode_dyad(bits, f, &x->lo, ROUND_TOWARD_POSITIVE, OVERFLOW_IEEE)) && !(rc = floatfmt_decode(&kind, &neg, sig, &e, f, bits)) &&
        kind == VALUE_FINITE && !(rc = dyad_from_big(&lo, sig, e)) && neg && lo.m.n)
        lo.m.neg = 1;
    if (!rc && !(rc = encode_dyad(bits, f, &x->hi, ROUND_TOWARD_NEGATIVE, OVERFLOW_IEEE)) && !(rc = floatfmt_decode(&kind2, &neg2, sig, &e, f, bits)) &&
        kind2 == VALUE_FINITE && !(rc = dyad_from_big(&hi, sig, e)) && neg2 && hi.m.n)
        hi.m.neg = 1;
    if (!rc && kind == VALUE_FINITE && kind2 == VALUE_FINITE && dyad_cmp(&lo, &hi) <= 0 && !(rc = dyad_copy(&x->lo, &lo))) rc = dyad_copy(&x->hi, &hi);
    dyad_free(&lo);
    dyad_free(&hi);
    return rc;
}

/* One element's value and radius as [c - q, c + q]: *bad where it is not a bounded finite number. */
static int read_bounded(dyad *c, dyad *q, int *bad, value *v, value *rad, const partfmt *px, const unsigned char *data, int big, const unsigned char *radii,
                        int radii_big, const unsigned char *marks, size_t at, const partfmt *f64p, const program *g) {
    int unbounded = 0, possible = 0;
    int rc = part_read(v, px, data, at, big);
    if (!rc) rc = stored_radius(rad, &unbounded, &possible, v, radii, radii_big, marks, at, f64p, part_flush_emin(px, g->compute->emin), g->flush);
    if (rc) return rc;
    *bad = unbounded || possible || v->kind != VALUE_FINITE;
    if (*bad) return 0;
    rc = dyad_copy(c, &v->v);
    return rc ? rc : dyad_copy(q, &rad->v);
}

/* One row of a backward's bounds (proofs/softmax.md, log_softmax.md and logsumexp.md, The backward): PyTorch's formula
   on the forward's stored outputs, which gf's row program bounds, every step in the compute format.
     softmax       S = the sum of the products g_j o_j; fl(fl(g_j - S) o_j), or with SM_PRODUCTS <g_j o_j - fl(o_j S)>;
     log_softmax   G = the sum of the g_j; E_j = EXP(o_j); <g_j - E_j G>;
     logsumexp     fl(g EXP(fl(x_j - y))), g the row's one gradient and y the forward's output.
   <a b + c> is a product fused into the sum or rounded first. A row whose inputs are not all bounded finite numbers
   gets the special values that are certain, and no bound otherwise. */
static int backward_row(const program *g, const program *gf, row *rw, int kind, const partfmt *px, const unsigned char *x, int x_big,
                        const unsigned char *rx, int rx_big, const unsigned char *mx, const unsigned char *gd, int g_big, const unsigned char *rgd,
                        int rg_big, const unsigned char *mg, size_t r, const partfmt *f64p, const unsigned char *refs, unsigned char *tols,
                        unsigned char *lows, unsigned char *highs, unsigned char *flags, size_t el0, unsigned char *scratch, const unsigned char *zeros) {
    size_t n = rw->n, fsize = gf->size, outs = kind == SM_LOGSUMEXP ? 1 : n;
    unsigned char *ftol = scratch, *flow = ftol + outs * 8, *fhigh = flow + outs * fsize, *fflags = fhigh + outs * fsize;
    size_t nans = 0;
    value v, rad;
    dyad_init(&v.v);
    dyad_init(&rad.v);
    ivl S, G, t, u, E, X;
    ivl *ivls[] = {&S, &G, &t, &u, &E, &X};
    for (size_t i = 0; i < sizeof ivls / sizeof *ivls; i++) ivl_init(ivls[i]);
    dyad oc, oq, a, b, minus;
    dyad *all[] = {&oc, &oq, &a, &b, &minus};
    init_dyads(all, sizeof all / sizeof *all);
    bigint ref, tol, low, high;
    bigint *bigs[] = {&ref, &tol, &low, &high};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    int64_t w = g->w;
    int bad = 0, unknown = 0, sides = 0, unb, one_bad;
#define EMIT(el, lo, hi, may) emit(g, tols, lows, highs, flags, el0 + (el), lo, hi, refs + (r * n + (el)) * g->size, may, &ref, &tol, &low, &high)
    /* the forward's stored outputs */
    int rc = row_bounds(gf, rw, kind, px, x, x_big, rx, rx_big, mx, r * n, f64p, zeros, 0, ftol, flow, fhigh, fflags, 0);
    for (size_t el = 0; !rc && el < outs; el++) {
        if ((rc = stored_output(&rw->state[el], &rw->o[el], gf->out, flow + el * fsize, fhigh + el * fsize, fsize, fflags[el], gf->special[el], &ref, &tol)))
            break;
        unknown |= rw->state[el] == O_UNKNOWN || rw->state[el] == O_PLUS_INF || (rw->state[el] == O_MINUS_INF && kind == SM_SOFTMAX);
        nans += rw->state[el] == O_NAN;
    }
    /* the upstream gradient: a value per element, or the row's one */
    for (size_t j = 0; !rc && j < (kind == SM_LOGSUMEXP ? 1 : n); j++) {
        rc = read_bounded(&rw->gc[j], &rw->gq[j], &one_bad, &v, &rad, px, gd, g_big, rgd, rg_big, mg, kind == SM_LOGSUMEXP ? r : r * n + j, f64p, g);
        bad |= one_bad;
    }
    if (rc) goto done;
    if (kind == SM_LOGSUMEXP) {
        int state = rw->state[0];
        if (bad || state == O_UNKNOWN) {
            for (size_t j = 0; !rc && j < n; j++) rc = EMIT(j, NULL, NULL, FLAG_ANY);
            goto done;
        }
        if ((rc = dyad_neg(&minus, &rw->gq[0])) || (rc = dyad_add_exact(&G.lo, &rw->gc[0], &minus)) || (rc = dyad_add_exact(&G.hi, &rw->gc[0], &rw->gq[0]))) goto done;
        for (size_t j = 0; !rc && j < n; j++) {
            int unbounded, possible;
            if ((rc = part_read(&v, px, x, r * n + j, x_big)) ||
                (rc = stored_radius(&rad, &unbounded, &possible, &v, rx, rx_big, mx, r * n + j, f64p, part_flush_emin(px, g->compute->emin), g->flush)))
                break;
            int exact = !unbounded && !possible && !rad.v.m.n;
            if (state == O_NAN || state == O_MINUS_INF) {
                /* x_j - NaN, or -inf - -inf */
                rc = EMIT(j, NULL, NULL, FLAG_NAN);
            } else if (state == O_PLUS_INF) {
                /* inf - inf at a +inf element; elsewhere x_j - inf = -inf, whose exponential is 0 */
                if (exact && v.kind == VALUE_INFINITE && !v.neg) rc = EMIT(j, NULL, NULL, FLAG_NAN);
                else if (exact && v.kind != VALUE_NAN) rc = EMIT(j, &g->zero, &g->zero, 0);
                else rc = EMIT(j, NULL, NULL, FLAG_ANY);
            } else if (unbounded || possible || v.kind == VALUE_NAN || (v.kind == VALUE_INFINITE && !v.neg)) {
                rc = EMIT(j, NULL, NULL, FLAG_ANY);
            } else if (v.kind == VALUE_INFINITE) {
                rc = EMIT(j, &g->zero, &g->zero, 0); /* exp(-inf) = 0 */
            } else {
                /* fl(g EXP(fl(x_j - y))) */
                if ((rc = dyad_neg(&minus, &rad.v)) || (rc = dyad_add_exact(&X.lo, &v.v, &minus)) || (rc = dyad_add_exact(&X.hi, &v.v, &rad.v)) ||
                    (rc = ivl_sub(&t, &X, &rw->o[0], w)))
                    break;
                unb = 0;
                if ((rc = stored_step(&t, g, &g->half, &unb)) || (!unb && (rc = exp_ivl(&E, &t, w, &g->one, &unb))) ||
                    (!unb && (rc = stored_step(&E, g, &g->lib_exp, &unb))))
                    break;
                if (!unb && dyad_sign(&E.lo) < 0 && (rc = dyad_set_si(&E.lo, 0, 0))) break;
                if (!unb && ((rc = ivl_mul(&u, &G, &E, w)) || (rc = lean_ivl(&u, &g->half, w, &unb)))) break;
                rc = unb ? EMIT(j, NULL, NULL, FLAG_ANY) : EMIT(j, &u.lo, &u.hi, 0);
            }
        }
        goto done;
    }
    if (bad || unknown || (nans && nans < n)) {
        for (size_t j = 0; !rc && j < n; j++) rc = EMIT(j, NULL, NULL, FLAG_ANY);
        goto done;
    }
    if (nans) {
        /* a NaN forward: every product and every exponential is NaN */
        for (size_t j = 0; !rc && j < n; j++) rc = EMIT(j, NULL, NULL, FLAG_NAN);
        goto done;
    }
    /* the row's sum: of the products g_j o_j, each rounded or fused into the sum; or of the g_j */
    for (size_t j = 0; !rc && j < n; j++) {
        if (kind == SM_LOG_SOFTMAX) {
            if (!(rc = dyad_copy(&rw->c[j], &rw->gc[j]))) rc = dyad_copy(&rw->q[j], &rw->gq[j]);
            continue;
        }
        /* the centre g o, and the radius |g| q_o + q_g (|o| + q_o) */
        if ((rc = centre(&oc, &oq, &rw->o[j].lo, &rw->o[j].hi)) || (rc = dyad_mul_exact(&rw->c[j], &rw->gc[j], &oc)) || (rc = dyad_abs(&a, &rw->gc[j])) ||
            (rc = dyad_mul(&a, &a, &oq, w, 1)) || (rc = dyad_abs(&b, &oc)) || (rc = dyad_add(&b, &b, &oq, w, 1)) || (rc = dyad_mul(&b, &b, &rw->gq[j], w, 1)))
            break;
        rc = dyad_add(&rw->q[j], &a, &b, w, 1);
    }
    if (rc) goto done;
    /* the gradients are values of the input's format: the compute format holds them where it holds that format */
    const floatfmt *in = &px->f;
    int held = g->compute->man_bits >= in->man_bits && g->compute->emin <= in->emin && g->compute->emax >= in->emax;
    const sum_bounds *sb = kind == SM_LOG_SOFTMAX && held ? &g->held_sum : &g->leaf_sum;
    int shape = !px->is_int && reduced(in, g->compute) ? SUM_PAIRED : 0;
    if ((rc = terms_bounds(&S.lo, &S.hi, &sides, sb, g->normal, 0, shape, rw->c, rw->q, rw->all, n, g->compute->man_bits + 1, w))) goto done;
    unb = 0;
    /* the sum is a value of the compute format, and is then stored */
    if (!sides && !(rc = snap_inward(&S, g->compute, &ref, &tol)) && g->has_wide) rc = lean_ivl(&S, &g->wide, w, &unb);
    if (rc) goto done;
    if (sides || unb) {
        for (size_t j = 0; !rc && j < n; j++) rc = EMIT(j, NULL, NULL, FLAG_ANY);
        goto done;
    }
    for (size_t j = 0; !rc && j < n; j++) {
        const ivl *o = &rw->o[j];
        if ((rc = dyad_neg(&minus, &rw->gq[j])) || (rc = dyad_add_exact(&G.lo, &rw->gc[j], &minus)) || (rc = dyad_add_exact(&G.hi, &rw->gc[j], &rw->gq[j]))) break;
        unb = 0;
        if (kind == SM_LOG_SOFTMAX) {
            /* <g_j - E_j G>, E_j = EXP(o_j), and 0 at an output of -inf */
            if (rw->state[j] == O_MINUS_INF) {
                if ((rc = ivl_point(&E, &g->zero))) break;
            } else {
                if ((rc = exp_ivl(&E, o, w, &g->one, &unb)) || (!unb && (rc = stored_step(&E, g, &g->lib_exp, &unb)))) break;
                if (!unb && dyad_sign(&E.lo) < 0 && (rc = dyad_set_si(&E.lo, 0, 0))) break;
            }
            if (!unb && ((rc = ivl_mul(&t, &E, &S, w)) || (rc = lean_or_left(&t, &g->half, w, &unb)))) break;
            if (!unb && ((rc = ivl_sub(&u, &G, &t, w)) || (rc = lean_ivl(&u, &g->half, w, &unb)))) break;
        } else if (g->methods & SM_PRODUCTS) {
            /* <g_j o_j - fl(o_j S)> */
            if ((rc = ivl_mul(&t, o, &S, w)) || (rc = stored_step(&t, g, &g->half, &unb))) break;
            if (!unb && ((rc = ivl_mul(&E, &G, o, w)) || (rc = lean_or_left(&E, &g->half, w, &unb)))) break;
            if (!unb && ((rc = ivl_sub(&u, &E, &t, w)) || (rc = lean_ivl(&u, &g->half, w, &unb)))) break;
        } else {
            /* fl(fl(g_j - S) o_j) */
            if ((rc = ivl_sub(&t, &G, &S, w)) || (rc = stored_step(&t, g, &g->half, &unb))) break;
            if (!unb && ((rc = ivl_mul(&u, &t, o, w)) || (rc = lean_ivl(&u, &g->half, w, &unb)))) break;
        }
        rc = unb ? EMIT(j, NULL, NULL, FLAG_ANY) : EMIT(j, &u.lo, &u.hi, 0);
    }
done:
#undef EMIT
    dyad_free(&v.v);
    dyad_free(&rad.v);
    for (size_t i = 0; i < sizeof ivls / sizeof *ivls; i++) ivl_free(ivls[i]);
    free_dyads(all, sizeof all / sizeof *all);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    return rc;
}

/* The bounds of a backward's rows r0 .. r1 - 1, an output per element: x and its radii and marks as softmax_bounds
   takes them, g the upstream gradient in x's format with its own (rows of n, or a value per row for SM_LOGSUMEXP).
   methods holds the forward's methods and SM_PRODUCTS; stored and the ulps are the forward's; wide is the format the
   steps' results are stored in where it does not hold the compute format's values, else NULL. refs holds the
   gradient's own reference, every row's. */
int softmax_backward_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int kind, int methods,
                            const partfmt *px, const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx,
                            const unsigned char *gd, int g_big, const unsigned char *rgd, int rg_big, const unsigned char *mg, size_t r0, size_t r1,
                            size_t n, const floatfmt *compute, const floatfmt *stored, const floatfmt *wide, int flush, int64_t exp_num,
                            int64_t exp_den, int64_t log_num, int64_t log_den, int normal, const floatfmt *out, const floatfmt *f64, size_t size,
                            int rnd, int ovf, const unsigned char *refs, int64_t w) {
    program g, gf;
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    row rw;
    size_t fsize = part_size(px), outs = kind == SM_LOGSUMEXP ? 1 : n, slots = outs ? outs : 1;
    /* the forward's bounds of one row, and a reference of zeros for them: only their ranges and flags are read */
    unsigned char *scratch = malloc(slots * (8 + 2 * fsize + 2)), *zeros = calloc(slots, fsize);
    if (!scratch || !zeros) {
        free(scratch);
        free(zeros);
        return EXACTREF_NOMEM;
    }
    int rc = row_init(&rw, n, 1);
    if (rc) {
        free(scratch);
        free(zeros);
        return rc;
    }
    rc = program_init(&g, n, compute, NULL, NULL, wide, flush, exp_num, exp_den, log_num, log_den, normal, methods, out, f64, size, rnd, ovf, w);
    int rc2 = program_init(&gf, n, compute, NULL, stored, NULL, flush, exp_num, exp_den, log_num, log_den, normal, methods & ~SM_PRODUCTS, &px->f, f64,
                           fsize, ROUND_NEAREST_EVEN, OVERFLOW_IEEE, w);
    if (!rc) rc = rc2;
    gf.narrow = reduced(&px->f, compute); /* the forward's kernel runs in the input's format */
    gf.special = scratch + slots * (8 + 2 * fsize + 1);
    for (size_t r = r0; !rc && r < r1; r++)
        rc = backward_row(&g, &gf, &rw, kind, px, x, x_big, rx, rx_big, mx, gd, g_big, rgd, rg_big, mg, r, &f64p, refs, tols, lows, highs, flags,
                          (r - r0) * n, scratch, zeros);
    row_free(&rw);
    program_free(&g);
    program_free(&gf);
    free(scratch);
    free(zeros);
    return rc;
}

/* ---- the normal answers ---- */

/* r = a / b for values a >= 0 and b > 0 of the compute format, rounded to nearest even there */
static int normal_ratio(value *r, const dyad *a, const dyad *b, const floatfmt *compute, int flush, bigint *num, bigint *den, bigint *bits) {
    int below = 0, rc = big_shl(num, &a->m, (a->e > b->e ? a->e - b->e : 0));
    if (!rc) rc = big_shl(den, &b->m, (b->e > a->e ? b->e - a->e : 0));
    num->neg = den->neg = 0;
    if (!rc && !(rc = floatfmt_encode_ratio(bits, compute, 0, num, den, ROUND_NEAREST_EVEN, OVERFLOW_NAN)) && !(rc = quotient_decode_value(r, compute, bits)) &&
        flush && num->n && !(rc = ratio_flush_below(&below, num, den, compute->emin)) && below)
        rc = dyad_set_si(&r->v, 0, 0);
    return rc;
}

/* The normal answer of rows r0 .. r1 - 1 (proofs/logsumexp.md, The normal answer): every step in the compute
   format, rounded to nearest even, the functions correctly rounded and the sum in index order; then rounded to
   out. On EXACTREF_UNDECIDED *at is the row's first element. */
int softmax_normal(unsigned char *enc, int kind, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n,
                   const floatfmt *compute, const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap,
                   size_t *at) {
    size_t outputs = kind == SM_LOGSUMEXP ? 1 : n;
    value *xs = malloc((n ? n : 1) * sizeof *xs), *es = malloc((n ? n : 1) * sizeof *es);
    if (!xs || !es) {
        free(xs);
        free(es);
        return EXACTREF_NOMEM;
    }
    for (size_t j = 0; j < n; j++) {
        dyad_init(&xs[j].v);
        dyad_init(&es[j].v);
    }
    value z, l, y, top;
    value *vals[] = {&z, &l, &y, &top};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    dyad t, minus;
    dyad_init(&t);
    dyad_init(&minus);
    bigint bits, num, den, none;
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    big_init(&none);
    int rc = 0;
    for (size_t r = r0; !rc && r < r1; r++) {
        unsigned char *row_enc = enc + (r - r0) * outputs * size;
        const value *m = NULL;
        int nan = 0, plus_inf = 0;
        *at = r * n;
        for (size_t j = 0; !rc && j < n; j++) {
            if ((rc = part_read(&xs[j], px, x, r * n + j, x_big)) || (rc = normal_reading(&xs[j], px, held, compute, flush, &bits))) break;
            if (held && !px->is_int && xs[j].kind == VALUE_FINITE && xs[j].v.m.n) {
                /* an input of another format, converted first */
                if ((rc = encode_dyad(&bits, held, &xs[j].v, ROUND_NEAREST_EVEN, OVERFLOW_IEEE)) || (rc = quotient_decode_value(&xs[j], held, &bits))) break;
            }
            if (xs[j].kind == VALUE_NAN) nan = 1;
            else if (xs[j].kind == VALUE_INFINITE && !xs[j].neg) plus_inf = 1;
            else if (xs[j].kind == VALUE_FINITE && (!m || dyad_cmp(&xs[j].v, &m->v) > 0)) m = &xs[j];
        }
        if (rc) break;
        if (nan || plus_inf || !m) {
            int k = nan || kind != SM_LOGSUMEXP ? VALUE_NAN : VALUE_INFINITE, neg = k == VALUE_INFINITE && !plus_inf;
            if ((rc = floatfmt_encode(&num, out, k, neg, &none, 0, rnd, ovf))) break;
            for (size_t el = 0; el < outputs; el++) bytes_store(row_enc + el * size, size, &num);
            continue;
        }
        /* d_j = fl(x_j - m), e_j = exp(d_j), Z their sum in index order */
        if ((rc = dyad_copy(&top.v, &m->v)) || (rc = dyad_neg(&minus, &top.v)) || (rc = normal_special(&z, VALUE_FINITE, 0, compute, &bits))) break;
        for (size_t j = 0; !rc && j < n; j++) {
            value *e = &es[j];
            if (xs[j].kind != VALUE_FINITE) {
                rc = normal_special(e, VALUE_FINITE, 0, compute, &bits); /* exp(-inf) = +0 */
                continue;
            }
            if ((rc = dyad_add_exact(&t, &xs[j].v, &minus)) || (rc = normal_round(&xs[j], &t, compute, flush, &bits))) break;
            if (!xs[j].v.m.n) xs[j].neg = 0;
            if ((rc = function_correct(e, FN_EXP, &xs[j], compute, out, flush, cap))) break;
            if (z.kind == VALUE_FINITE && e->kind == VALUE_FINITE && !(rc = dyad_add_exact(&t, &z.v, &e->v))) rc = normal_round(&z, &t, compute, flush, &bits);
        }
        if (rc) break;
        if (kind != SM_SOFTMAX && (rc = function_correct(&l, FN_LOG, &z, compute, out, flush, cap))) break;
        for (size_t el = 0; !rc && el < outputs; el++) {
            if (kind == SM_LOGSUMEXP) {
                if (l.kind != VALUE_FINITE) y.kind = l.kind, y.neg = l.neg;
                else if (!(rc = dyad_add_exact(&t, &l.v, &top.v))) rc = normal_round(&y, &t, compute, flush, &bits);
            } else if (kind == SM_SOFTMAX) {
                if (z.kind != VALUE_FINITE) rc = normal_special(&y, z.kind == VALUE_NAN ? VALUE_NAN : VALUE_FINITE, 0, compute, &bits); /* over an infinity: +0 */
                else rc = normal_ratio(&y, &es[el].v, &z.v, compute, flush, &num, &den, &bits);
            } else if (xs[el].kind != VALUE_FINITE || l.kind != VALUE_FINITE) {
                y.kind = VALUE_INFINITE; /* -inf less a finite log, or a finite value less an infinite one */
                y.neg = 1;
            } else {
                l.v.m.neg = !l.v.m.neg && l.v.m.n;
                if (!(rc = dyad_add_exact(&t, &xs[el].v, &l.v))) rc = normal_round(&y, &t, compute, flush, &bits);
                l.v.m.neg = !l.v.m.neg && l.v.m.n;
            }
            if (rc || (rc = value_flush(&y, flush, flush_emin(out, compute->emin)))) break;
            bigint mag = big_magnitude(&y.v.m);
            if ((rc = floatfmt_encode(&bits, out, y.kind, y.neg, &mag, y.v.e, rnd, ovf))) break;
            bytes_store(row_enc + el * size, size, &bits);
        }
    }
    for (size_t j = 0; j < n; j++) {
        dyad_free(&xs[j].v);
        dyad_free(&es[j].v);
    }
    free(xs);
    free(es);
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    dyad_free(&t);
    dyad_free(&minus);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    big_free(&none);
    return rc;
}

/* ---- the backwards' normal answers ---- */

/* v with its significand's trailing zeros moved into its exponent: a value another format encoded has that format's
   width, and the emulated one takes a value it holds in its own. */
static void f_trim(fvalue *v) {
    while (v->kind == VALUE_FINITE && v->sig && !(v->sig & 1)) {
        v->sig >>= 1;
        v->e++;
    }
}

/* Element i of data read into the emulated format: with flush, a value below its format's read threshold is a zero. */
static int f_read(fvalue *r, const femu *fx, const partfmt *p, const unsigned char *data, size_t i, int big, value *v) {
    int rc = part_read(v, p, data, i, big);
    if (!rc) {
        femu_read(r, fx, v->kind, v->neg, v->v.m.n ? v->v.m.w[0] : 0, v->v.e, part_flush_emin(p, fx->emin));
        f_trim(r);
    }
    return rc;
}

/* A step's result stored in the format f (to nearest even) and read back, as the next step reads it. */
static int f_store(fvalue *v, const femu *fx, const floatfmt *f, bigint *bits, bigint *sig, value *tmp) {
    femu_flush(v, fx, flush_emin(f, fx->emin));
    int rc = big_set_word(sig, v->kind == VALUE_FINITE ? v->sig : 0, 0);
    if (!rc && !(rc = floatfmt_encode(bits, f, v->kind, v->neg, sig, v->e, ROUND_NEAREST_EVEN, OVERFLOW_IEEE)) && !(rc = quotient_decode_value(tmp, f, bits))) {
        femu_read(v, fx, tmp->kind, tmp->neg, tmp->v.m.n ? tmp->v.m.w[0] : 0, tmp->v.e, flush_emin(f, fx->emin));
        f_trim(v);
    }
    return rc;
}

/* r = fl(a - b), as the product kernel's normal answer subtracts: each term times its unit coefficient, rounded (a
   rounding only where the compute format does not hold the term), then their sum rounded. */
static void f_sub(fvalue *r, const femu *fx, const fvalue *a, const fvalue *b, const fvalue *one) {
    fvalue x, y;
    femu_mul(&x, fx, a, one);
    femu_mul(&y, fx, b, one);
    y.neg = !y.neg;
    femu_add(r, fx, &x, &y);
}

/* The sum of n terms in index order, each addition rounded; where that overflows while every term is finite,
   Lemma O's slots (as the product kernel's normal answer adds). terms is overwritten. */
static void f_sum(fvalue *r, const femu *fx, fvalue *terms, size_t n) {
    int all_finite = 1;
    fvalue acc;
    if (!n) {
        r->kind = VALUE_FINITE;
        r->neg = 0;
        r->sig = 0;
        r->e = 0;
        return;
    }
    acc = terms[0];
    for (size_t j = 0; j < n; j++) {
        all_finite &= terms[j].kind == VALUE_FINITE;
        if (j) femu_add(&acc, fx, &acc, &terms[j]);
    }
    if (acc.kind != VALUE_FINITE && all_finite) femu_slot_sum(r, fx, terms, n);
    else *r = acc;
}

/* r = EXP(x), correctly rounded to the compute format; of a value that is not finite by IEEE 754's rules. */
static int f_exp(fvalue *r, const femu *fx, const fvalue *x, const floatfmt *compute, const floatfmt *stored, int flush, int64_t cap, value *in,
                 value *res) {
    if (x->kind != VALUE_FINITE) {
        *r = *x;
        if (x->kind == VALUE_INFINITE && x->neg) {
            r->kind = VALUE_FINITE;
            r->neg = 0;
            r->sig = 0;
            r->e = 0;
        }
        return 0;
    }
    in->kind = VALUE_FINITE;
    in->neg = x->neg;
    int rc = big_set_word(&in->v.m, x->sig, x->neg && x->sig);
    in->v.e = x->sig ? x->e : 0;
    if (!rc && !(rc = function_correct(res, FN_EXP, in, compute, stored, flush, cap))) {
        femu_read(r, fx, res->kind, res->neg, res->v.m.n ? res->v.m.w[0] : 0, res->v.e, fx->emin);
        f_trim(r);
    }
    return rc;
}

/* The normal answer of a backward's rows r0 .. r1 - 1 (proofs/softmax.md, log_softmax.md and logsumexp.md, The
   backward): the forward's normal answer in x's format, then PyTorch's formula step by step in the compute format,
   each step rounded to nearest even and its result stored in wide before the next reads it; the sums in index order
   with each product rounded first, and the exponentials correctly rounded.
   The last step is rounded to out. x and g are the inputs' own normal answers (g a value per row for SM_LOGSUMEXP).
   On EXACTREF_UNDECIDED *at is an element of the row. */
int softmax_backward_normal(unsigned char *enc, int kind, const partfmt *px, const unsigned char *x, int x_big, const unsigned char *gd,
                            int g_big, size_t r0, size_t r1, size_t n, const floatfmt *compute, const floatfmt *wide, int flush, const floatfmt *out,
                            size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    size_t fsize = part_size(px), outs = kind == SM_LOGSUMEXP ? 1 : n, slots = n ? n : 1;
    fvalue *terms = malloc(slots * sizeof *terms), *os = malloc(slots * sizeof *os), *gs = malloc(slots * sizeof *gs);
    unsigned char *fenc = malloc((outs ? outs : 1) * fsize);
    if (!terms || !os || !gs || !fenc) {
        free(terms);
        free(os);
        free(gs);
        free(fenc);
        return EXACTREF_NOMEM;
    }
    femu fx;
    value v, in, res;
    value *vals[] = {&v, &in, &res};
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_init(&vals[i]->v);
    bigint bits, sig;
    big_init(&bits);
    big_init(&sig);
    const floatfmt *f = &px->f;
    fvalue one, S, y, t, u, E, P;
    one.kind = VALUE_FINITE, one.neg = 0, one.sig = 1, one.e = 0;
    int rc = femu_set(&fx, compute, ROUND_NEAREST_EVEN, flush);
    for (size_t r = r0; !rc && r < r1; r++) {
        unsigned char *row_enc = enc + (r - r0) * n * size;
        *at = r * n;
        if ((rc = softmax_normal(fenc, kind, px, x, x_big, r, r + 1, n, compute, NULL, flush, f, fsize, ROUND_NEAREST_EVEN, OVERFLOW_IEEE, cap, at))) break;
        for (size_t j = 0; !rc && j < (kind == SM_LOGSUMEXP ? 1 : n); j++) rc = f_read(&gs[j], &fx, px, gd, kind == SM_LOGSUMEXP ? r : r * n + j, g_big, &v);
        for (size_t j = 0; !rc && j < outs; j++) rc = f_read(&os[j], &fx, px, fenc, j, 0, &v);
        if (rc) break;
        if (kind == SM_SOFTMAX) {
            for (size_t j = 0; j < n; j++) femu_mul(&terms[j], &fx, &gs[j], &os[j]);
            f_sum(&S, &fx, terms, n);
        } else if (kind == SM_LOG_SOFTMAX) {
            for (size_t j = 0; j < n; j++) femu_mul(&terms[j], &fx, &gs[j], &one);
            f_sum(&S, &fx, terms, n);
        } else {
            y = os[0];
        }
        if (kind != SM_LOGSUMEXP && (rc = f_store(&S, &fx, wide, &bits, &sig, &v))) break;
        for (size_t j = 0; !rc && j < n; j++) {
            *at = r * n + j;
            if (kind == SM_LOGSUMEXP) {
                /* fl(g EXP(fl(x_j - y))) */
                if ((rc = f_read(&t, &fx, px, x, r * n + j, x_big, &v))) break;
                f_sub(&t, &fx, &t, &y, &one);
                if ((rc = f_store(&t, &fx, wide, &bits, &sig, &v)) || (rc = f_exp(&E, &fx, &t, compute, wide, flush, cap, &in, &res)) ||
                    (rc = f_store(&E, &fx, wide, &bits, &sig, &v)))
                    break;
                femu_mul(&u, &fx, &gs[0], &E);
            } else if (kind == SM_LOG_SOFTMAX) {
                /* fl(g_j - fl(E_j G)), E_j = EXP(o_j) */
                if ((rc = f_exp(&E, &fx, &os[j], compute, wide, flush, cap, &in, &res)) || (rc = f_store(&E, &fx, wide, &bits, &sig, &v))) break;
                femu_mul(&P, &fx, &E, &S);
                P.neg = !P.neg;
                femu_mul(&t, &fx, &gs[j], &one);
                femu_add(&u, &fx, &P, &t);
            } else {
                /* fl(fl(g_j - S) o_j) */
                f_sub(&t, &fx, &gs[j], &S, &one);
                if ((rc = f_store(&t, &fx, wide, &bits, &sig, &v))) break;
                femu_mul(&u, &fx, &t, &os[j]);
            }
            femu_flush(&u, &fx, flush_emin(out, compute->emin)); /* R3: the last rounding's flush */
            if ((rc = big_set_word(&sig, u.kind == VALUE_FINITE ? u.sig : 0, 0)) || (rc = floatfmt_encode(&bits, out, u.kind, u.neg, &sig, u.e, rnd, ovf))) break;
            bytes_store(row_enc + j * size, size, &bits);
        }
    }
    free(terms);
    free(os);
    free(gs);
    free(fenc);
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) dyad_free(&vals[i]->v);
    big_free(&bits);
    big_free(&sig);
    return rc;
}

/* ---- the references ---- */

void sm_store_init(sm_store *s, unsigned char *enc, unsigned char *flags, unsigned char *mids, const floatfmt *out, size_t size, int rnd, int ovf) {
    s->enc = enc;
    s->flags = flags;
    s->mids = mids;
    s->out = out;
    s->size = size;
    s->rnd = rnd;
    s->ovf = ovf;
    bigint *all[] = {&s->bits, &s->none, &s->num, &s->den, &s->k};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) big_init(all[i]);
}

void sm_store_free(sm_store *s) {
    bigint *all[] = {&s->bits, &s->none, &s->num, &s->den, &s->k};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) big_free(all[i]);
}

static void put(sm_store *s, size_t el, const entry *e) {
    bytes_store(s->enc + el * s->size, s->size, &s->bits);
    s->flags[el] = e->flag;
    for (int b = 0; b < ENTRY_WIDTH; b++) s->mids[el * ENTRY_WIDTH + b] = e->mid[b];
}

/* A special value or a zero of the sign given, written with its entry. */
static int put_special(sm_store *s, size_t el, int kind, int neg) {
    entry e;
    int rc = floatfmt_encode(&s->bits, s->out, kind, neg, &s->none, 0, s->rnd, s->ovf);
    if (!rc) rc = entry_value(&e, kind, neg, &s->none, 0);
    if (!rc) put(s, el, &e);
    return rc;
}

/* The fraction v / (k den), for den a positive dyadic (NULL for 1) and k >= 1 (k <= 1 read as 1), written exactly
   rounded; a dyadic v alone is encoded as it is. A zero takes the sign zero_neg. */
static int put_exact(sm_store *s, size_t el, const dyad *v, const dyad *den, int64_t k, int zero_neg) {
    if (!v->m.n) return put_special(s, el, VALUE_FINITE, zero_neg);
    entry e;
    int neg = v->m.neg, rc;
    bigint mag = big_magnitude(&v->m);
    if (!den && k <= 1) {
        if (!(rc = encode_dyad(&s->bits, s->out, v, s->rnd, s->ovf))) rc = entry_value(&e, VALUE_FINITE, neg, &mag, v->e);
    } else {
        /* |v| 2**d over k |den|, d the difference of the exponents, each shift on the side it raises */
        int64_t d = v->e - (den ? den->e : 0);
        rc = big_set_si(&s->k, k > 1 ? k : 1);
        if (!rc) rc = big_shl(&s->num, &mag, d > 0 ? d : 0);
        if (!rc && den) {
            bigint dm = big_magnitude(&den->m);
            rc = big_mul(&s->den, &dm, &s->k);
        } else if (!rc) {
            rc = big_copy(&s->den, &s->k);
        }
        if (!rc) rc = big_shl(&s->den, &s->den, d < 0 ? -d : 0);
        if (!rc) rc = encode_quotient(&s->bits, s->out, VALUE_FINITE, neg, &s->num, &s->den, s->rnd, s->ovf);
        if (!rc) rc = entry_ratio(&e, neg, &s->num, &s->den);
    }
    if (!rc) put(s, el, &e);
    return rc;
}

/* The sign of an exact zero that a sum or difference of values gives by IEEE 754's rules: of the terms' common
   sign where they are all zeros of one sign, else +0, or -0 when rounding toward negative. */
static int zero_sign(int all_negative, int all_positive, int rnd) { return all_negative ? 1 : all_positive ? 0 : rnd == ROUND_TOWARD_NEGATIVE; }

/* The first precision of a refinement. */
static int64_t first_precision(const floatfmt *out) { return (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32; }

int lsg_scratch_init(lsg_scratch *w, size_t n) {
    size_t slots = n ? n : 1;
    w->n = n;
    w->wlo = malloc(slots * sizeof *w->wlo);
    w->whi = malloc(slots * sizeof *w->whi);
    w->pending = malloc(slots);
    dyad *all[] = {&w->G, &w->Wlo, &w->Whi, &w->a, &w->b, &w->t, &w->u, &w->d, &w->minus};
    init_dyads(all, sizeof all / sizeof *all);
    if (!w->wlo || !w->whi || !w->pending) {
        free(w->wlo);
        free(w->whi);
        free(w->pending);
        w->wlo = w->whi = NULL;
        w->pending = NULL;
        return EXACTREF_NOMEM;
    }
    for (size_t j = 0; j < slots; j++) {
        dyad_init(&w->wlo[j]);
        dyad_init(&w->whi[j]);
    }
    return 0;
}

void lsg_scratch_free(lsg_scratch *w) {
    for (size_t j = 0; w->wlo && j < (w->n ? w->n : 1); j++) {
        dyad_free(&w->wlo[j]);
        dyad_free(&w->whi[j]);
    }
    free(w->wlo);
    free(w->whi);
    free(w->pending);
    dyad *all[] = {&w->G, &w->Wlo, &w->Whi, &w->a, &w->b, &w->t, &w->u, &w->d, &w->minus};
    free_dyads(all, sizeof all / sizeof *all);
}

/* One row of log_softmax's backward reference (proofs/log_softmax.md, The backward, The reference): g_j - P_j G at
   each of the row's n elements xs, with P the row's softmax and G the sum of the gradient, written from s's element
   base on. Each g_j is gs[j] over den, a positive dyadic common to the row (NULL for 1), as cross_entropy's
   backward has its rational gradients (proofs/losses.md, The backward). The cases in their order: a NaN row (a NaN
   or a +inf element, or no finite one) gives NaN; a non-finite g_j or G follows IEEE 754's rules on the formula; at
   an element of -inf, or where G is 0, the value is g_j; where the row's kept elements are all equal, k of them,
   (k g_j - G) / k; every other value is transcendental, enclosed and refined from the first precision until it is
   decided. On EXACTREF_UNDECIDED *at is the element the cap left open. */
int log_softmax_grad_row(sm_store *s, size_t base, lsg_scratch *w, const value *xs, const value *gs, size_t n, const dyad *den, int64_t cap,
                         size_t *at) {
    size_t kept = 0, left = 0;
    const value *m = NULL;
    int nan = 0, plus_inf = 0, equal = 1, rc = 0, rnd = s->rnd;
    for (size_t j = 0; j < n; j++) {
        w->pending[j] = 0;
        if (xs[j].kind == VALUE_NAN) nan = 1;
        else if (xs[j].kind == VALUE_INFINITE && !xs[j].neg) plus_inf = 1;
        else if (xs[j].kind == VALUE_FINITE) {
            kept++;
            if (m && dyad_cmp(&xs[j].v, &m->v)) equal = 0;
            if (!m || dyad_cmp(&xs[j].v, &m->v) > 0) m = &xs[j];
        }
    }
    if (nan || plus_inf || !kept) {
        for (size_t j = 0; !rc && j < n; j++) rc = put_special(s, base + j, VALUE_NAN, 0);
        return rc;
    }
    /* the row's sum of g by IEEE 754's rules: g_kind and g_neg, a finite one's numerator G */
    int g_kind = VALUE_FINITE, g_neg = 0, all_neg = n > 0, all_pos = 1, infs = 0;
    if ((rc = dyad_set_si(&w->G, 0, 0))) return rc;
    for (size_t j = 0; !rc && j < n; j++) {
        const value *v = &gs[j];
        if (v->kind == VALUE_NAN) g_kind = VALUE_NAN;
        else if (v->kind == VALUE_INFINITE) infs |= v->neg ? 2 : 1;
        else {
            if (v->v.m.n || !v->neg) all_neg = 0;
            if (v->v.m.n || v->neg) all_pos = 0;
            rc = dyad_add_exact(&w->G, &w->G, &v->v);
        }
    }
    if (rc) return rc;
    if (g_kind != VALUE_NAN && infs) {
        g_kind = infs == 3 ? VALUE_NAN : VALUE_INFINITE;
        g_neg = infs == 2;
    } else if (g_kind == VALUE_FINITE) {
        g_neg = w->G.m.n ? w->G.m.neg : zero_sign(all_neg, all_pos, rnd);
    }
    /* g_j - E_j G with E_j = exp(o_j): 0 at an element that is not kept, else in (0, 1] */
    for (size_t j = 0; !rc && j < n; j++) {
        size_t el = base + j;
        const value *gv = &gs[j];
        int is_kept = xs[j].kind == VALUE_FINITE;
        int t_kind = g_kind, t_neg = g_neg, t_zero = g_kind == VALUE_FINITE && (!is_kept || !w->G.m.n);
        if (!is_kept && g_kind == VALUE_INFINITE) t_kind = VALUE_NAN; /* 0 times an infinity */
        if (gv->kind == VALUE_NAN || t_kind == VALUE_NAN || (gv->kind == VALUE_INFINITE && t_kind == VALUE_INFINITE && gv->neg == t_neg)) {
            rc = put_special(s, el, VALUE_NAN, 0);
        } else if (gv->kind == VALUE_INFINITE) {
            rc = put_special(s, el, VALUE_INFINITE, gv->neg);
        } else if (t_kind == VALUE_INFINITE) {
            rc = put_special(s, el, VALUE_INFINITE, !t_neg);
        } else if (t_zero) {
            /* g_j less a zero of G's sign */
            rc = put_exact(s, el, &gv->v, den, 1, zero_sign(gv->neg && !t_neg, !gv->neg && t_neg, rnd));
        } else if (equal) {
            /* g_j - G / k = (k g_j - G) / k */
            if (!(rc = dyad_set_si(&w->u, (int64_t)kept, 0)) && !(rc = dyad_mul_exact(&w->t, &gv->v, &w->u)) && !(rc = dyad_neg(&w->u, &w->G)) &&
                !(rc = dyad_add_exact(&w->t, &w->t, &w->u)))
                rc = put_exact(s, el, &w->t, den, (int64_t)kept, rnd == ROUND_TOWARD_NEGATIVE);
        } else {
            w->pending[j] = 1;
            left++;
        }
    }
    if (rc || !left) return rc;
    if ((rc = dyad_neg(&w->minus, &m->v))) return rc;
    for (int64_t p = first_precision(s->out); !rc && left; p *= 2) {
        if (p > cap) {
            for (size_t j = 0; j < n; j++) {
                if (w->pending[j]) {
                    *at = j;
                    break;
                }
            }
            return EXACTREF_UNDECIDED;
        }
        int64_t wp = p + 64;
        /* the weights' enclosures and their sum's */
        if ((rc = dyad_set_si(&w->Wlo, 0, 0)) || (rc = dyad_set_si(&w->Whi, 0, 0))) break;
        for (size_t j = 0; !rc && j < n; j++) {
            if (xs[j].kind != VALUE_FINITE) continue;
            if ((rc = dyad_add_exact(&w->d, &xs[j].v, &w->minus)) || (rc = weight_ends(&w->wlo[j], &w->whi[j], &w->d, p)) ||
                (rc = dyad_add(&w->Wlo, &w->Wlo, &w->wlo[j], wp, 0)))
                break;
            rc = dyad_add(&w->Whi, &w->Whi, &w->whi[j], wp, 1);
        }
        for (size_t j = 0; !rc && j < n; j++) {
            if (!w->pending[j]) continue;
            /* P_j in [wlo / Whi, whi / Wlo], and g_j - G P_j, over den */
            int down = w->G.m.neg, none = 1;
            entry e;
            if ((rc = dyad_div(&w->a, &w->wlo[j], &w->Whi, wp, 0)) || (rc = dyad_div(&w->b, &w->whi[j], &w->Wlo, wp, 1)) ||
                (rc = dyad_mul(&w->t, down ? &w->a : &w->b, &w->G, wp, 1)) || (rc = dyad_mul(&w->u, down ? &w->b : &w->a, &w->G, wp, 0)) ||
                (rc = sub_dir(&w->a, &gs[j].v, &w->t, wp, 0)) || (rc = sub_dir(&w->b, &gs[j].v, &w->u, wp, 1)))
                break;
            if (den && ((rc = dyad_div(&w->t, &w->a, den, wp, 0)) || (rc = dyad_div(&w->u, &w->b, den, wp, 1)) || (rc = dyad_copy(&w->a, &w->t)) ||
                        (rc = dyad_copy(&w->b, &w->u))))
                break;
            if ((rc = interval_rounding(&s->bits, &e, &none, s->out, rnd, s->ovf, &w->a, &w->b))) break;
            if (!none) {
                put(s, base + j, &e);
                w->pending[j] = 0;
                left--;
            }
        }
    }
    return rc;
}

/* The reference of rows r0 .. r1 - 1 of n elements each, an output per element (per row for SM_LOGSUMEXP):
     SM_LOGSUMEXP         m + log(W), m the row's largest element (the reference of integer inputs);
     SM_SOFTMAX           w_j / W;
     SM_LOG_SOFTMAX       (x_j - m) - log(W);
     SM_GRAD_LOG_SOFTMAX  g_j - P_j G with P = softmax and G the row's sum of g (g holds rows of n), by
                          log_softmax_grad_row;
     SM_GRAD_LOGSUMEXP    g P_j (g holds one value per row).
   A value is exactly known where the row makes it so (special values by IEEE 754's rules on PyTorch's formulas, a
   row whose kept elements are all equal, a zero sum G) and is otherwise transcendental (foundations.md, Sums of
   exponentials): rounded from the row's enclosures, refined until every element is decided. The encodings and the
   exact entries. On EXACTREF_UNDECIDED *at is the element that was not decided within the cap. */
int softmax_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int kind, const partfmt *px, const unsigned char *x, int x_big,
                      const partfmt *pg, const unsigned char *g, int g_big, size_t r0, size_t r1, size_t n, const floatfmt *out, size_t size, int rnd,
                      int ovf, int64_t cap, size_t *at) {
    int gradient = kind == SM_GRAD_LOG_SOFTMAX || kind == SM_GRAD_LOGSUMEXP, per_row = kind == SM_GRAD_LOGSUMEXP;
    sm_store s;
    sm_store_init(&s, enc, flags, mids, out, size, rnd, ovf);
    lsg_scratch lw;
    size_t slots = n ? n : 1, gs_n = gradient ? (per_row ? 1 : slots) : 1;
    value *xs = malloc(slots * sizeof *xs), *gs = malloc(gs_n * sizeof *gs);
    dyad *wlo = malloc(slots * sizeof *wlo), *whi = malloc(slots * sizeof *whi);
    unsigned char *pending = malloc(slots);
    int lw_rc = kind == SM_GRAD_LOG_SOFTMAX ? lsg_scratch_init(&lw, n) : 0;
    if (!xs || !gs || !wlo || !whi || !pending || lw_rc) {
        free(xs);
        free(gs);
        free(wlo);
        free(whi);
        free(pending);
        if (kind == SM_GRAD_LOG_SOFTMAX && !lw_rc) lsg_scratch_free(&lw);
        sm_store_free(&s);
        return EXACTREF_NOMEM;
    }
    for (size_t j = 0; j < slots; j++) {
        dyad_init(&xs[j].v);
        dyad_init(&wlo[j]);
        dyad_init(&whi[j]);
    }
    for (size_t j = 0; j < gs_n; j++) dyad_init(&gs[j].v);
    dyad Wlo, Whi, Llo, Lhi, a, b, t, u, d, minus;
    dyad *all[] = {&Wlo, &Whi, &Llo, &Lhi, &a, &b, &t, &u, &d, &minus};
    init_dyads(all, sizeof all / sizeof *all);
    entry e;
    int rc = 0;
    int64_t first = first_precision(out);
    for (size_t r = r0; !rc && r < r1; r++) {
        size_t base = (r - r0) * (kind == SM_LOGSUMEXP ? 1 : n), kept = 0, left = 0;
        const value *m = NULL;
        int nan = 0, plus_inf = 0, equal = 1;
        for (size_t j = 0; !rc && j < n; j++) {
            if ((rc = part_read(&xs[j], px, x, r * n + j, x_big))) break;
            if (gradient && !per_row && (rc = part_read(&gs[j], pg, g, r * n + j, g_big))) break;
            pending[j] = 0;
            if (xs[j].kind == VALUE_NAN) nan = 1;
            else if (xs[j].kind == VALUE_INFINITE && !xs[j].neg) plus_inf = 1;
            else if (xs[j].kind == VALUE_FINITE) {
                kept++;
                if (m && dyad_cmp(&xs[j].v, &m->v)) equal = 0;
                if (!m || dyad_cmp(&xs[j].v, &m->v) > 0) m = &xs[j];
            }
        }
        if (!rc && per_row) rc = part_read(&gs[0], pg, g, r, g_big);
        if (rc) break;
        *at = r * n;
        if (kind == SM_GRAD_LOG_SOFTMAX) {
            size_t j = 0;
            rc = log_softmax_grad_row(&s, base, &lw, xs, gs, n, NULL, cap, &j);
            if (rc == EXACTREF_UNDECIDED) *at = r * n + j;
            continue;
        }
        int row_nan = nan || (plus_inf ? kind != SM_GRAD_LOGSUMEXP : !kept);
        if (kind == SM_LOGSUMEXP) {
            /* NaN with a NaN, else +inf with a +inf, -inf with no kept element, and the one kept element itself (less
               log(1) = +0, so a zero is +0, or -0 for -0 rounding toward negative) */
            if (nan) rc = put_special(&s, base, VALUE_NAN, 0);
            else if (plus_inf || !kept) rc = put_special(&s, base, VALUE_INFINITE, !plus_inf);
            else if (kept == 1) rc = put_exact(&s, base, &m->v, NULL, 0, m->neg && rnd == ROUND_TOWARD_NEGATIVE);
            else left = 1;
        }
        for (size_t j = 0; !rc && kind != SM_LOGSUMEXP && j < n; j++) {
            size_t el = base + j;
            int is_kept = xs[j].kind == VALUE_FINITE;
            if (row_nan) {
                rc = put_special(&s, el, VALUE_NAN, 0);
            } else if (kind == SM_SOFTMAX) {
                if (!is_kept) rc = put_special(&s, el, VALUE_FINITE, 0);
                else if (!equal) pending[j] = 1;
                else if (!(rc = dyad_set_si(&t, 1, 0))) rc = put_exact(&s, el, &t, NULL, (int64_t)kept, 0); /* 1 / k */
            } else if (kind == SM_LOG_SOFTMAX) {
                if (!is_kept) rc = put_special(&s, el, VALUE_INFINITE, 1);
                else if (kept == 1) rc = put_special(&s, el, VALUE_FINITE, 0);
                else pending[j] = 1;
            } else {
                /* SM_GRAD_LOGSUMEXP, g exp(x_j - y): with y = +inf, NaN at a +inf element and g times 0 elsewhere */
                const value *gv = &gs[0];
                if (gv->kind == VALUE_NAN || (plus_inf && xs[j].kind == VALUE_INFINITE && !xs[j].neg)) rc = put_special(&s, el, VALUE_NAN, 0);
                else if (plus_inf || !is_kept) rc = gv->kind == VALUE_INFINITE ? put_special(&s, el, VALUE_NAN, 0) : put_special(&s, el, VALUE_FINITE, gv->neg);
                else if (gv->kind == VALUE_INFINITE) rc = put_special(&s, el, VALUE_INFINITE, gv->neg);
                else if (!gv->v.m.n) rc = put_special(&s, el, VALUE_FINITE, gv->neg);
                else if (equal) rc = put_exact(&s, el, &gv->v, NULL, (int64_t)kept, 0);
                else pending[j] = 1;
            }
            left += pending[j];
        }
        if (rc || !left) continue;
        if ((rc = dyad_neg(&minus, &m->v))) break;
        for (int64_t p = first; !rc && left; p *= 2) {
            if (p > cap) {
                for (size_t j = 0; j < n; j++) {
                    if (pending[j]) {
                        *at = r * n + j;
                        break;
                    }
                }
                rc = EXACTREF_UNDECIDED;
                break;
            }
            int64_t wp = p + 64;
            /* the weights' enclosures and their sum's */
            if ((rc = dyad_set_si(&Wlo, 0, 0)) || (rc = dyad_set_si(&Whi, 0, 0))) break;
            for (size_t j = 0; !rc && j < n; j++) {
                if (xs[j].kind != VALUE_FINITE) continue;
                if ((rc = dyad_add_exact(&d, &xs[j].v, &minus)) || (rc = weight_ends(&wlo[j], &whi[j], &d, p)) || (rc = dyad_add(&Wlo, &Wlo, &wlo[j], wp, 0)))
                    break;
                rc = dyad_add(&Whi, &Whi, &whi[j], wp, 1);
            }
            if (rc) break;
            if ((kind == SM_LOG_SOFTMAX || kind == SM_LOGSUMEXP) && ((rc = log_end(&Llo, &Wlo, p, 0)) || (rc = log_end(&Lhi, &Whi, p, 1)))) break;
            if (kind == SM_LOGSUMEXP) {
                /* m + log(W): the value is transcendental with two kept elements or more (logsumexp.md) */
                int none = 1;
                if ((rc = dyad_add(&a, &m->v, &Llo, wp, 0)) || (rc = dyad_add(&b, &m->v, &Lhi, wp, 1)) ||
                    (rc = interval_rounding(&s.bits, &e, &none, out, rnd, ovf, &a, &b)))
                    break;
                if (!none) {
                    put(&s, base, &e);
                    left = 0;
                }
                continue;
            }
            for (size_t j = 0; !rc && j < n; j++) {
                if (!pending[j]) continue;
                int none = 1;
                if (kind == SM_LOG_SOFTMAX) {
                    /* -(log(W) - d_j), d_j <= 0 */
                    if ((rc = dyad_add_exact(&d, &xs[j].v, &minus)) || (rc = sub_dir(&t, &Llo, &d, wp, 0)) || (rc = sub_dir(&u, &Lhi, &d, wp, 1)) ||
                        (rc = dyad_neg(&a, &u)) || (rc = dyad_neg(&b, &t)))
                        break;
                } else {
                    /* P_j in [wlo / Whi, whi / Wlo] */
                    if ((rc = dyad_div(&a, &wlo[j], &Whi, wp, 0)) || (rc = dyad_div(&b, &whi[j], &Wlo, wp, 1))) break;
                    if (kind == SM_GRAD_LOGSUMEXP) {
                        /* g P_j: the ends change places for a negative g */
                        int down = gs[0].neg;
                        if ((rc = dyad_mul(&t, down ? &b : &a, &gs[0].v, wp, 0)) || (rc = dyad_mul(&u, down ? &a : &b, &gs[0].v, wp, 1)) ||
                            (rc = dyad_copy(&a, &t)) || (rc = dyad_copy(&b, &u)))
                            break;
                    }
                }
                if ((rc = interval_rounding(&s.bits, &e, &none, out, rnd, ovf, &a, &b))) break;
                if (!none) {
                    put(&s, base + j, &e);
                    pending[j] = 0;
                    left--;
                }
            }
        }
    }
    for (size_t j = 0; j < slots; j++) {
        dyad_free(&xs[j].v);
        dyad_free(&wlo[j]);
        dyad_free(&whi[j]);
    }
    for (size_t j = 0; j < gs_n; j++) dyad_free(&gs[j].v);
    free(xs);
    free(gs);
    free(wlo);
    free(whi);
    free(pending);
    if (kind == SM_GRAD_LOG_SOFTMAX) lsg_scratch_free(&lw);
    free_dyads(all, sizeof all / sizeof *all);
    sm_store_free(&s);
    return rc;
}
