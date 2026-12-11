/* Bounds on sums accumulated in a float format (internal; proofs/foundations.md, The normal
   standard): Lemma S's normal bound with Lemma O's overflow check, intersected with Lemma A's
   bound where that check passes (Lemma O (e)), and Lemma A's bound for any order that does not
   overflow, with the sides on which the final value may overflow. The constants are rounded up
   once; each element's error is then computed exactly from its exact quantities. */
#include "exactref.h"

static void init_all(dyad **all, size_t n) {
    for (size_t i = 0; i < n; i++) dyad_init(all[i]);
}

static void free_all(dyad **all, size_t n) {
    for (size_t i = 0; i < n; i++) dyad_free(all[i]);
}

#define UNIT_DYADS(u) &(u)->half_r, &(u)->c_s, &(u)->g, &(u)->gamma, &(u)->constant, &(u)->cap_r, &(u)->cap_g, &(u)->cap_c
#define BOUND_DYADS(b)                                                                                                                         \
    {UNIT_DYADS(&(b)->units[0]), UNIT_DYADS(&(b)->units[1]), &(b)->any_r, &(b)->any_g, &(b)->any_c, &(b)->side_g, &(b)->unit_r, &(b)->unit_a, \
     &(b)->theta}

void sum_bounds_free(sum_bounds *b) {
    dyad *all[] = BOUND_DYADS(b);
    free_all(all, sizeof all / sizeof *all);
}

/* The units of Lemmas S and A for n terms over a tree of the given depth (sum_bounds_init), with every rounding, or
   with root without the root's (foundations.md, The root's rounding): one addition less on every path (depth D - 1,
   Lemma A's D - 1), and the root's absolute part left out, the root's a' (a with TERMS_EXACT) where n >= 2 and the
   one term's own a where n = 1, whose rounding is then the root. Lemma 2's count R loses the root where it counts
   it (with flush every rounding, with TERMS_EXACT every merge); without flush it counts only roundings that take an
   exact term, which the root need not be, and stays. */
static int units_init(sum_units *u, const floatfmt *f, int flush, int64_t n, int64_t depth, int exact_terms, int root, const dyad *r, const dyad *a,
                      const dyad *a2, const dyad *theta, int64_t w) {
    dyad G, t, v, largest;
    dyad *tmp[] = {&G, &t, &v, &largest};
    init_all(tmp, sizeof tmp / sizeof *tmp);
    int64_t leaves = exact_terms ? 0 : n, edges = n > 0 ? n - 1 : 0, growth = n;
    if (root) {
        if (n >= 2) edges--;
        else leaves = 0;
        depth = depth > 0 ? depth - 1 : 0;
        growth = n > 0 ? n - 1 : 0;
    }
    /* leaves a + edges a2 (edges a with TERMS_EXACT), the constant part of Lemma S */
    int rc = dyad_times(&t, a, leaves, w);
    if (!rc && !(rc = dyad_times(&v, exact_terms == TERMS_EXACT ? a : a2, edges, w))) rc = dyad_add(&v, &t, &v, w, 1);
    /* Lemma S: G (r N / 2 + leaves a + edges a2 + moved) */
    if (!rc && !(rc = growth_up(&G, r, depth, w)) && !(rc = dyad_copy(&u->g, &G))) {
        dyad half = *r; /* a read-only view of r / 2 */
        if (!(rc = dyad_shift(&half, -1)) && !(rc = dyad_mul(&u->half_r, &G, &half, w, 1))) rc = dyad_mul(&u->c_s, &G, &v, w, 1);
    }
    /* Lemma A, Lemma 2's form: gamma mass + constant + moved, where Lemma 2 applies */
    u->bounded = 0;
    if (!rc && n) {
        int64_t d, roundings;
        any_order_counts(&d, &roundings, n, flush, exact_terms);
        if (root) {
            d = d > 0 ? d - 1 : 0;
            if ((flush || exact_terms == TERMS_EXACT) && roundings > 0) roundings--;
        }
        rc = growth_terms(&u->gamma, &u->constant, &largest, &u->bounded, f, ROUND_NEAREST_EVEN, d, roundings, w, flush);
    }
    /* Lemma A, capped: Growth(n) (r mass + n a + edges (r theta + a2) + moved); without the root Growth(n - 1) and one
       edge less */
    if (!rc && !(rc = growth_up(&G, r, growth, w)) && !(rc = dyad_copy(&u->cap_g, &G)) && !(rc = dyad_mul(&u->cap_r, &G, r, w, 1)) &&
        !(rc = dyad_mul(&t, r, theta, w, 1)) && !(rc = dyad_add(&t, &t, a2, w, 1)) && !(rc = dyad_times(&t, &t, edges, w)) &&
        !(rc = dyad_times(&v, a, n, w)) && !(rc = dyad_add(&t, &v, &t, w, 1)))
        rc = dyad_mul(&u->cap_c, &G, &t, w, 1);
    free_all(tmp, sizeof tmp / sizeof *tmp);
    return rc;
}

/* The constants for sums of n terms in the format f (rounding to nearest, flush to zero or not),
   over a tree of the given depth for Lemma S, rounded up to w bits, with every rounding and without the root's. With
   exact_terms no term is rounded on its own (proofs/foundations.md, Lemma U): every term a value of f (TERMS_HELD),
   whose additions have the absolute part a2, or exact values f need not hold (TERMS_EXACT), whose additions have a. */
int sum_bounds_init(sum_bounds *b, const floatfmt *f, int flush, int64_t n, int64_t depth, int exact_terms, int64_t w) {
    dyad *all[] = BOUND_DYADS(b);
    init_all(all, sizeof all / sizeof *all);
    dyad r, a, a2, G, t, u;
    dyad *tmp[] = {&r, &a, &a2, &G, &t, &u};
    init_all(tmp, sizeof tmp / sizeof *tmp);
    b->n = n;
    b->emin = f->emin;
    b->flush = flush;
    b->exact_terms = exact_terms;
    b->has_infinity = f->special == SPECIAL_IEEE;
    int64_t p = f->man_bits + 1, leaves = exact_terms ? 0 : n, edges = n > 0 ? n - 1 : 0;
    /* Units: r = 2**-p; a = 2**(emin - p), or 2**emin with flush; a2 = 0, or 2**emin with flush */
    int rc = dyad_set_si(&r, 1, -p);
    if (!rc) rc = dyad_set_si(&a, 1, flush ? f->emin : f->emin - p);
    if (!rc) rc = dyad_set_si(&a2, flush ? 1 : 0, f->emin);
    /* theta: the largest finite value plus half its ulp */
    if (!rc) rc = floatfmt_threshold(&b->theta, NULL, f);
    for (int root = 0; !rc && root < 2; root++) rc = units_init(&b->units[root], f, flush, n, depth, exact_terms, root, &r, &a, &a2, &b->theta, w);
    /* leaves a + edges a2 (edges a with TERMS_EXACT), the constant part of B_any */
    if (!rc && !(rc = dyad_times(&t, &a, leaves, w)) && !(rc = dyad_times(&u, exact_terms == TERMS_EXACT ? &a : &a2, edges, w)))
        rc = dyad_add(&u, &t, &u, w, 1);
    /* B_any (Lemma O (c)): Growth(n - 1) (n r mass + leaves a + edges a2 + moved) */
    if (!rc && !(rc = growth_up(&G, &r, edges, w)) && !(rc = dyad_copy(&b->any_g, &G)) && !(rc = dyad_times(&t, &r, n, w)) &&
        !(rc = dyad_mul(&b->any_r, &G, &t, w, 1)))
        rc = dyad_mul(&b->any_c, &G, &u, w, 1);
    /* a side's reach (Lemma O (g)): Growth(n - 1) ((1 + r) side + leaves a + edges a2) = side side_g + any_c */
    if (!rc && !(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_add(&t, &t, &r, w, 1))) rc = dyad_mul(&b->side_g, &b->any_g, &t, w, 1);
    if (!rc && !(rc = dyad_copy(&b->unit_r, &r))) rc = dyad_copy(&b->unit_a, &a);
    free_all(tmp, sizeof tmp / sizeof *tmp);
    if (rc) sum_bounds_free(b);
    return rc;
}

/* r += x 2**e * c exactly. */
static int add_scaled(dyad *r, const bigint *x, int64_t e, const dyad *c, dyad *t) {
    dyad v;
    dyad_view(&v, x, e);
    int rc = dyad_mul_exact(t, &v, c);
    return rc ? rc : dyad_add_exact(r, r, t);
}

/* Lemma A's error for an element's mass and moved magnitudes (times 2**e), exactly from the
   constants u: the smaller of Lemma 2's form, where it applies, and the capped form. */
static int lemma_a(dyad *err, const sum_units *u, const bigint *mass, const bigint *moved, int64_t e) {
    dyad other, t;
    dyad_init(&other);
    dyad_init(&t);
    int rc = dyad_copy(err, &u->cap_c);
    if (!rc) rc = add_scaled(err, mass, e, &u->cap_r, &t);
    if (!rc) rc = add_scaled(err, moved, e, &u->cap_g, &t);
    if (!rc && u->bounded) {
        dyad one;
        dyad_init(&one);
        if (!(rc = dyad_copy(&other, &u->constant)) && !(rc = add_scaled(&other, mass, e, &u->gamma, &t)) && !(rc = dyad_set_si(&one, 1, 0)))
            rc = add_scaled(&other, moved, e, &one, &t);
        dyad_free(&one);
        if (!rc && dyad_cmp(&other, err) < 0) rc = dyad_copy(err, &other);
    }
    dyad_free(&other);
    dyad_free(&t);
    return rc;
}

/* Lemma S's error for an element's exact sum s, mass, N >= 2 (mass + sum of |node|) and moved magnitudes (times 2**e),
   exactly from the constants of b with every rounding (root 0) or without the root's (root 1): the node sum N, less
   2 mass with exact terms (Lemma U: no term is rounded on its own), and less 2 |s| without the root, whose node's
   exact value is s. */
static int lemma_s(dyad *err, const sum_bounds *b, int root, const bigint *s, const bigint *mass, const bigint *N, const bigint *moved, int64_t e) {
    const sum_units *u = &b->units[root];
    dyad t;
    bigint nodes, twice;
    dyad_init(&t);
    big_init(&nodes);
    big_init(&twice);
    int rc = big_copy(&nodes, N);
    for (int k = 0; !rc && k < 2; k++) {
        if (k ? !root : !b->exact_terms) continue;
        if (!(rc = big_shl(&twice, k ? s : mass, 1))) {
            twice.neg = twice.n != 0;
            rc = big_add(&nodes, &nodes, &twice);
        }
    }
    if (!rc && nodes.neg) nodes.n = 0, nodes.neg = 0;
    if (!rc && !(rc = dyad_copy(err, &u->c_s)) && !(rc = add_scaled(err, &nodes, e, &u->half_r, &t))) rc = add_scaled(err, moved, e, &u->g, &t);
    dyad_free(&t);
    big_free(&nodes);
    big_free(&twice);
    return rc;
}

/* The flags of the sides on which a value within B_any of s may reach theta (Lemma A): none
   where |s| + B_any < theta, else the side of s's sign, and the other where B_any - |s| reaches
   theta too; NaN for each in a format without infinity. */
static int sides(int *flags, const sum_bounds *b, const bigint *s, const bigint *mass, const bigint *moved, int64_t e) {
    dyad any, t, size;
    dyad_init(&any);
    dyad_init(&t);
    dyad_init(&size);
    *flags = 0;
    int rc = dyad_copy(&any, &b->any_c);
    if (!rc) rc = add_scaled(&any, mass, e, &b->any_r, &t);
    if (!rc) rc = add_scaled(&any, moved, e, &b->any_g, &t);
    if (!rc) {
        dyad v;
        dyad_view(&v, s, e); /* |s| 2**e */
        v.m.neg = 0;
        rc = dyad_add_exact(&size, &any, &v);
        if (!rc && dyad_cmp(&size, &b->theta) >= 0) {
            *flags = s->neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
            v.m.neg = v.m.n != 0; /* -|s| */
            if (!(rc = dyad_add_exact(&size, &any, &v)) && dyad_cmp(&size, &b->theta) >= 0) *flags |= FLAG_PLUS_INF | FLAG_MINUS_INF;
            if (!b->has_infinity) *flags = FLAG_NAN;
        }
    }
    dyad_free(&any);
    dyad_free(&t);
    dyad_free(&size);
    return rc;
}

/* lo, hi = s 2**e -+ err. */
static int around(dyad *lo, dyad *hi, const bigint *s, int64_t e, const dyad *err) {
    dyad v, n = *err;
    dyad_view(&v, s, e);
    n.m.neg = n.m.n != 0;
    int rc = dyad_add_exact(lo, &v, &n);
    return rc ? rc : dyad_add_exact(hi, &v, err);
}

static int trivial(const sum_bounds *b, const bigint *mass, const bigint *moved) { return !b->n || (!mass->n && !moved->n); }

/* Lemma S for an element's exact sum s, mass, N >= 2 (mass + sum of |node|) and moved
   magnitudes, all times 2**e: [lo, hi] where Lemma O's check passes (*checked), intersected with
   Lemma A's bound (Lemma O (e)); otherwise Lemma A's interval, which holds for every output that
   did not overflow, and *flags the sides on which the last pass's value may overflow (terms that
   may overflow are the caller's). With root, the interval holds the value before the root's rounding, which the
   final rounding takes (foundations.md, The root's rounding); the check and the sides stay those of the rounded root.
   Terms all exactly 0 give s itself. */
int sum_bounds_normal(dyad *lo, dyad *hi, int *checked, int *flags, const sum_bounds *b, const bigint *s, const bigint *mass, const bigint *N,
                      const bigint *moved, int64_t e, int root) {
    *checked = 1;
    *flags = 0;
    dyad zero;
    dyad_init(&zero);
    if (trivial(b, mass, moved)) {
        int rc = around(lo, hi, s, e, &zero);
        dyad_free(&zero);
        return rc;
    }
    dyad err, other, t;
    dyad_init(&err);
    dyad_init(&other);
    dyad_init(&t);
    int rc = lemma_s(&err, b, 0, s, mass, N, moved, e);
    if (!rc) {
        /* Lemma O's check: mass + B < theta */
        dyad v;
        dyad_view(&v, mass, e);
        if (!(rc = dyad_add_exact(&t, &err, &v))) *checked = dyad_cmp(&t, &b->theta) < 0;
    }
    if (!rc && root) rc = lemma_s(&err, b, 1, s, mass, N, moved, e);
    if (!rc) rc = lemma_a(&other, &b->units[root], mass, moved, e);
    if (!rc && (!*checked || dyad_cmp(&other, &err) < 0)) rc = dyad_copy(&err, &other);
    if (!rc) rc = around(lo, hi, s, e, &err);
    if (!rc && !*checked) rc = sides(flags, b, s, mass, moved, e);
    dyad_free(&err);
    dyad_free(&other);
    dyad_free(&t);
    dyad_free(&zero);
    return rc;
}

/* Lemma A for an element: [lo, hi] for every order that does not overflow, and *flags the sides
   on which the final value may overflow; with root, the interval before the root's rounding (sum_bounds_normal). */
int sum_bounds_any_order(dyad *lo, dyad *hi, int *flags, const sum_bounds *b, const bigint *s, const bigint *mass, const bigint *moved, int64_t e,
                         int root) {
    *flags = 0;
    dyad err;
    dyad_init(&err);
    int rc = trivial(b, mass, moved) ? 0 : lemma_a(&err, &b->units[root], mass, moved, e);
    if (!rc) rc = around(lo, hi, s, e, &err);
    if (!rc && !trivial(b, mass, moved)) rc = sides(flags, b, s, mass, moved, e);
    dyad_free(&err);
    return rc;
}

/* Lemma S over a fixed tree, a named algorithm's (sum_bounds_init with its depth), which is itself
   the implementation, so it has no slots: [lo, hi] for every finite output (with exact terms, Lemma U, N less 2 mass: no
   term is rounded on its own; with root, before the root's rounding, sum_bounds_normal). Where the largest
   magnitude among the terms and nodes (largest; NULL for the mass, which bounds it) plus B may
   reach theta, *flags holds +inf where the positive terms' total plus B can reach it, -inf for the
   negative terms', and NaN where both can (NaN for each in a format without infinity), B with the root's rounding. The
   deviation, times 2**e, is the inputs' radii's (Results as inputs), counted in mass, N and moved
   already (matmul.md, Algorithms). */
int sum_bounds_tree(dyad *lo, dyad *hi, int *flags, const sum_bounds *b, const bigint *s, const bigint *mass, const bigint *N, const bigint *moved,
                    const bigint *deviation, const bigint *largest, int64_t e, int root) {
    *flags = 0;
    dyad zero;
    dyad_init(&zero);
    if (trivial(b, mass, moved)) {
        int rc = around(lo, hi, s, e, &zero);
        dyad_free(&zero);
        return rc;
    }
    dyad err, t, v; /* v only views other integers: it owns no words */
    bigint total;
    dyad_init(&err);
    dyad_init(&t);
    dyad_init(&v);
    big_init(&total);
    int rc = lemma_s(&err, b, root, s, mass, N, moved, e);
    if (!rc) rc = around(lo, hi, s, e, &err);
    if (!rc && root) rc = lemma_s(&err, b, 0, s, mass, N, moved, e);
    if (!rc) {
        dyad_view(&v, largest ? largest : mass, e); /* the largest node or term magnitude, at most the mass */
        if (!(rc = dyad_add_exact(&t, &v, &err)) && dyad_cmp(&t, &b->theta) >= 0) {
            /* each side's total: (mass - deviation +- s) / 2 + deviation */
            bigint nd = *deviation; /* a read-only view of -deviation */
            nd.neg = !nd.neg && nd.n;
            for (int side = 0; !rc && side < 2; side++) {
                bigint ss = *s; /* a read-only view of s or -s */
                if (side) ss.neg = !ss.neg && ss.n;
                if (!(rc = big_add(&total, mass, &nd)) && !(rc = big_add(&total, &total, &ss)) && !(rc = big_shr(&total, &total, 1, 0)) &&
                    !(rc = big_add(&total, &total, deviation))) {
                    dyad_view(&v, &total, e);
                    if (!(rc = dyad_add_exact(&t, &v, &err)) && dyad_cmp(&t, &b->theta) >= 0) *flags |= side ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                    v.m.n = 0; /* the view no longer refers to total's words */
                }
            }
            if (*flags == (FLAG_PLUS_INF | FLAG_MINUS_INF)) *flags |= FLAG_NAN;
            if (*flags && !b->has_infinity) *flags = FLAG_NAN;
        }
    }
    dyad_free(&err);
    dyad_free(&t);
    big_free(&total);
    dyad_free(&zero);
    return rc;
}
