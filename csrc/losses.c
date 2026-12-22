/* The losses' references that no existing call forms (internal; proofs/losses.md, The references' kernel): the exact
   quotient of two exact sums, rounded once ((a) and (b)), and cross_entropy's directed sums of log_softmax's
   enclosures with rational coefficients, forward and backward ((c)); and cross_entropy's scalar step (proofs/losses.md,
   cross_entropy, A scalar step). */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"

/* ---- exact values by IEEE 754's rules ---- */

static void value_init(value *x) {
    x->kind = VALUE_FINITE;
    x->neg = 0;
    dyad_init(&x->v);
}

static int value_set(value *r, int kind, int neg) {
    r->kind = kind;
    r->neg = neg;
    return dyad_set_si(&r->v, 0, 0);
}

static int value_copy(value *r, const value *x) {
    r->kind = x->kind;
    r->neg = x->neg;
    return dyad_copy(&r->v, &x->v);
}

static int is_zero(const value *x) { return x->kind == VALUE_FINITE && !x->v.m.n; }

/* Element i of data, with a zero as 0 2**0. */
static int read_value(value *x, const partfmt *p, const unsigned char *data, size_t i, int big) {
    int rc = part_read(x, p, data, i, big);
    if (!rc && !x->v.m.n) x->v.e = 0;
    return rc;
}

/* r = a b exactly by IEEE 754's rules: 0 times an infinity is NaN, and a zero takes the exclusive or of the signs.
   r is neither a nor b. */
static int value_mul(value *r, const value *a, const value *b) {
    int neg = a->neg != b->neg;
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN || (a->kind == VALUE_INFINITE && is_zero(b)) || (is_zero(a) && b->kind == VALUE_INFINITE))
        return value_set(r, VALUE_NAN, 0);
    if (a->kind == VALUE_INFINITE || b->kind == VALUE_INFINITE) return value_set(r, VALUE_INFINITE, neg);
    r->kind = VALUE_FINITE;
    r->neg = neg;
    return dyad_mul_exact(&r->v, &a->v, &b->v);
}

/* r = a + b exactly by IEEE 754's rules (r may be a, not b): infinities of both signs give NaN; a zero sum of two zeros
   is -0 where both are (either is, rounding toward negative), any other zero sum +0 (-0 rounding toward negative). */
static int value_add(value *r, const value *a, const value *b, int rnd) {
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN || (a->kind == VALUE_INFINITE && b->kind == VALUE_INFINITE && a->neg != b->neg))
        return value_set(r, VALUE_NAN, 0);
    if (a->kind == VALUE_INFINITE) return value_set(r, VALUE_INFINITE, a->neg);
    if (b->kind == VALUE_INFINITE) return value_set(r, VALUE_INFINITE, b->neg);
    int toward = rnd == ROUND_TOWARD_NEGATIVE, zneg = is_zero(a) && is_zero(b) ? (toward ? a->neg || b->neg : a->neg && b->neg) : toward;
    int rc = dyad_add_exact(&r->v, &a->v, &b->v);
    r->kind = VALUE_FINITE;
    r->neg = r->v.m.n ? r->v.m.neg : zneg;
    return rc;
}

/* r = -x (r may be x) */
static int value_neg(value *r, const value *x) {
    int rc = r == x ? 0 : value_copy(r, x);
    if (!rc && r->kind != VALUE_NAN) {
        r->neg = !r->neg;
        r->v.m.neg = r->v.m.n && r->neg;
    }
    return rc;
}

/* ---- the outputs ---- */

typedef struct {
    unsigned char *enc, *flags, *mids;
    const floatfmt *out;
    size_t size;
    int rnd, ovf;
    bigint bits, none, num, den, k;
} loss_store;

static void store_init(loss_store *s, unsigned char *enc, unsigned char *flags, unsigned char *mids, const floatfmt *out, size_t size, int rnd, int ovf) {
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

static void store_free(loss_store *s) {
    bigint *all[] = {&s->bits, &s->none, &s->num, &s->den, &s->k};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) big_free(all[i]);
}

static void store_put(loss_store *s, size_t el, const entry *e) {
    bytes_store(s->enc + el * s->size, s->size, &s->bits);
    s->flags[el] = e->flag;
    memcpy(s->mids + el * ENTRY_WIDTH, e->mid, ENTRY_WIDTH);
}

/* A special value, or a zero of the sign given. */
static int store_special(loss_store *s, size_t el, int kind, int neg) {
    entry e;
    int rc = floatfmt_encode(&s->bits, s->out, kind, neg, &s->none, 0, s->rnd, s->ovf);
    if (!rc) rc = entry_value(&e, kind, neg, &s->none, 0);
    if (!rc) store_put(s, el, &e);
    return rc;
}

/* A loss that is exactly 0: +0, or -0 when rounding toward negative (proofs/losses.md, The references' kernel, Zero
   coefficients). */
static int store_zero(loss_store *s, size_t el) { return store_special(s, el, VALUE_FINITE, s->rnd == ROUND_TOWARD_NEGATIVE); }

/* The fraction x / (k y) for dyadics x and y != 0 and an integer k >= 1, rounded once; a zero x takes the sign zneg. */
static int store_quotient(loss_store *s, size_t el, const dyad *x, const dyad *y, int64_t k, int zneg) {
    if (!x->m.n) return store_special(s, el, VALUE_FINITE, zneg);
    bigint a = big_magnitude(&x->m), b = big_magnitude(&y->m);
    int neg = x->m.neg != y->m.neg, rc = big_set_si(&s->k, k);
    int64_t d = x->e - y->e;
    if (!rc) rc = d >= 0 ? big_shl(&s->num, &a, d) : big_copy(&s->num, &a);
    if (!rc) rc = big_mul(&s->den, &b, &s->k);
    if (!rc && d < 0) rc = big_shl(&s->den, &s->den, -d);
    entry e;
    if (!rc) rc = encode_quotient(&s->bits, s->out, VALUE_FINITE, neg, &s->num, &s->den, s->rnd, s->ovf);
    if (!rc) rc = entry_ratio(&e, neg, &s->num, &s->den);
    if (!rc) store_put(s, el, &e);
    return rc;
}

/* A value strictly inside [lo, hi] that equals no dyadic, written where one unit interval decides it: *decided. */
static int store_interval(loss_store *s, size_t el, int *decided, const dyad *lo, const dyad *hi) {
    entry e;
    int none = 1, rc = interval_rounding(&s->bits, &e, &none, s->out, s->rnd, s->ovf, lo, hi);
    *decided = !rc && !none;
    if (*decided) store_put(s, el, &e);
    return rc;
}

/* The first precision of a refinement, as softmax.c's references start. */
static int64_t first_precision(const floatfmt *out) { return (out->man_bits + 3 > 130 ? out->man_bits + 3 : 130) + 32; }

/* ---- (a) and (b): the quotient of two exact sums ---- */

/* An exact sum of values by IEEE 754's rules: a finite one in s. */
typedef struct {
    int nan, pinf, ninf;
    dyad s;
} exact_sum;

static void sum_init(exact_sum *a) {
    a->nan = a->pinf = a->ninf = 0;
    dyad_init(&a->s);
}

static int sum_add(exact_sum *a, const value *x) {
    if (x->kind == VALUE_NAN) a->nan = 1;
    else if (x->kind == VALUE_INFINITE) *(x->neg ? &a->ninf : &a->pinf) = 1;
    else return dyad_add_exact(&a->s, &a->s, &x->v);
    return 0;
}

/* The sum's kind and sign (a finite one's value stays in s). */
static void sum_kind(int *kind, int *neg, const exact_sum *a) {
    *kind = a->nan || (a->pinf && a->ninf) ? VALUE_NAN : a->pinf || a->ninf ? VALUE_INFINITE : VALUE_FINITE;
    *neg = *kind == VALUE_INFINITE ? a->ninf : *kind == VALUE_FINITE && a->s.m.n && a->s.m.neg;
}

/* S / W by IEEE 754's rules on the exact values, written at el: W's zero is +0, a zero quotient of a finite S is a
   loss's zero (store_zero), and a finite one is the fraction rounded once (proofs/losses.md, The references' kernel,
   (b)). */
static int store_sum_quotient(loss_store *s, size_t el, const exact_sum *S, const exact_sum *W) {
    int sk, sn, wk, wn;
    sum_kind(&sk, &sn, S);
    sum_kind(&wk, &wn, W);
    if (sk == VALUE_NAN || wk == VALUE_NAN || (sk == VALUE_INFINITE && wk == VALUE_INFINITE)) return store_special(s, el, VALUE_NAN, 0);
    if (sk == VALUE_INFINITE) return store_special(s, el, VALUE_INFINITE, sn != wn);
    if (wk == VALUE_INFINITE || (!S->s.m.n && W->s.m.n)) return store_zero(s, el);
    if (!W->s.m.n) return S->s.m.n ? store_special(s, el, VALUE_INFINITE, sn) : store_special(s, el, VALUE_NAN, 0);
    return store_quotient(s, el, &S->s, &W->s, 1, 0);
}

/* W = the sum of the m values w, exact by IEEE 754's rules (proofs/losses.md, The references' kernel, (b)): NaN where
   a NaN or infinities of both signs are summed, else an infinity or the finite sum. */
int loss_weight_sum(value *W, const partfmt *pw, const unsigned char *w, int w_big, size_t m) {
    exact_sum A;
    sum_init(&A);
    value x;
    value_init(&x);
    int rc = 0;
    for (size_t j = 0; !rc && j < m; j++)
        if (!(rc = read_value(&x, pw, w, j, w_big))) rc = sum_add(&A, &x);
    if (!rc) {
        sum_kind(&W->kind, &W->neg, &A);
        rc = W->kind == VALUE_FINITE ? dyad_copy(&W->v, &A.s) : dyad_set_si(&W->v, 0, 0);
    }
    dyad_free(&A.s);
    dyad_free(&x.v);
    return rc;
}

/* The quotients of outputs o0 .. o1 - 1: output o is S_o / W, S_o the sum of a_t b_t over the pairs t from starts[o]
   to starts[o + 1] (negated with negate), exact by IEEE 754's rules, and W the weights' sum (loss_weight_sum) (proofs/losses.md,
   The references' kernel, (a) and (b)). starts holds native int64 values. */
int loss_quotient(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *pa, const unsigned char *a, int a_big, const partfmt *pb,
                  const unsigned char *b, int b_big, const unsigned char *starts, const value *Wv, int negate, size_t o0, size_t o1,
                  const floatfmt *out, size_t size, int rnd, int ovf) {
    loss_store s;
    store_init(&s, enc, flags, mids, out, size, rnd, ovf);
    exact_sum S, W;
    sum_init(&S);
    sum_init(&W);
    value x, y, t;
    value_init(&x);
    value_init(&y);
    value_init(&t);
    /* W as an exact sum: its kind in the flags, a finite value in s */
    W.nan = Wv->kind == VALUE_NAN;
    W.pinf = Wv->kind == VALUE_INFINITE && !Wv->neg;
    W.ninf = Wv->kind == VALUE_INFINITE && Wv->neg;
    int rc = Wv->kind == VALUE_FINITE ? dyad_copy(&W.s, &Wv->v) : 0;
    for (size_t o = o0; !rc && o < o1; o++) {
        int64_t t0, t1;
        memcpy(&t0, starts + 8 * o, 8);
        memcpy(&t1, starts + 8 * (o + 1), 8);
        S.nan = S.pinf = S.ninf = 0;
        if ((rc = dyad_set_si(&S.s, 0, 0))) break;
        for (int64_t i = t0; !rc && i < t1; i++) {
            if ((rc = read_value(&x, pa, a, (size_t)i, a_big)) || (rc = read_value(&y, pb, b, (size_t)i, b_big)) || (rc = value_mul(&t, &x, &y))) break;
            if (negate && (rc = value_neg(&t, &t))) break;
            rc = sum_add(&S, &t);
        }
        if (!rc) rc = store_sum_quotient(&s, o - o0, &S, &W);
    }
    dyad_free(&S.s);
    dyad_free(&W.s);
    dyad_free(&x.v);
    dyad_free(&y.v);
    dyad_free(&t.v);
    store_free(&s);
    return rc;
}

/* ---- (c): cross_entropy ---- */

/* The scalars of a problem with label smoothing e (a dyadic in [0, 1]): with e > 0 every coefficient is scaled by
   sigma = C, so that 1 - e and e / C become the dyadics C (1 - e) and e. */
int ce_problem_scalars(ce_problem *pr, const dyad *e) {
    value_init(&pr->c1e);
    value_init(&pr->ev);
    pr->smooth = e->m.n != 0;
    dyad one, t;
    dyad_init(&one);
    dyad_init(&t);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = dyad_neg(&t, e);
    if (!rc) rc = dyad_add_exact(&t, &one, &t);
    if (!rc) rc = dyad_set_si(&one, (int64_t)pr->k, 0);
    if (!rc) rc = dyad_mul_exact(&pr->c1e.v, &one, &t);
    if (!rc) rc = dyad_copy(&pr->ev.v, e);
    dyad_free(&one);
    dyad_free(&t);
    return rc;
}

void ce_problem_free(ce_problem *pr) {
    dyad_free(&pr->c1e.v);
    dyad_free(&pr->ev.v);
}

/* The parts of the loss (proofs/losses.md, cross_entropy): with class-index targets A, and with label smoothing B too;
   with probability targets one. */
static int ce_parts(const ce_problem *pr) { return pr->form == CE_INDEX && pr->smooth ? 2 : 1; }

/* Part P's scalar, scaled by sigma: C (1 - e) and e with label smoothing, else 1. */
static int ce_scalar(dyad *r, const ce_problem *pr, int P) {
    if (pr->form == CE_INDEX && pr->smooth) return dyad_copy(r, P ? &pr->ev.v : &pr->c1e.v);
    return dyad_set_si(r, 1, 0);
}

/* One row's elements and the work space of its terms. */
typedef struct {
    value *xs, *ws, coef, t1, t2;
    int nan;
    size_t kept, top;
    dyad d, wlo, whi, Wlo, Whi, Llo, Lhi, B, nB, t, u;
} ce_scratch;

#define SCRATCH_DYADS(s) {&(s)->d, &(s)->wlo, &(s)->whi, &(s)->Wlo, &(s)->Whi, &(s)->Llo, &(s)->Lhi, &(s)->B, &(s)->nB, &(s)->t, &(s)->u}

static void scratch_free(ce_scratch *s, size_t k) {
    size_t n = k ? k : 1;
    for (size_t j = 0; j < n; j++) {
        if (s->xs) dyad_free(&s->xs[j].v);
        if (s->ws) dyad_free(&s->ws[j].v);
    }
    free(s->xs);
    free(s->ws);
    dyad_free(&s->coef.v);
    dyad_free(&s->t1.v);
    dyad_free(&s->t2.v);
    dyad *all[] = SCRATCH_DYADS(s);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
}

static int scratch_init(ce_scratch *s, size_t k) {
    size_t n = k ? k : 1;
    s->xs = malloc(n * sizeof *s->xs);
    s->ws = malloc(n * sizeof *s->ws);
    value_init(&s->coef);
    value_init(&s->t1);
    value_init(&s->t2);
    dyad *all[] = SCRATCH_DYADS(s);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    if (!s->xs || !s->ws) {
        free(s->xs);
        free(s->ws);
        s->xs = s->ws = NULL;
        return EXACTREF_NOMEM;
    }
    for (size_t j = 0; j < n; j++) {
        value_init(&s->xs[j]);
        value_init(&s->ws[j]);
    }
    return 0;
}

/* The class weights into s->ws. */
static int read_weights(ce_scratch *s, const ce_problem *pr) {
    int rc = 0;
    for (size_t j = 0; pr->w && !rc && j < pr->k; j++) rc = read_value(&s->ws[j], pr->pw, pr->w, j, pr->w_big);
    return rc;
}

/* Row r's elements into s: whether the row is NaN (a NaN or a +inf element, or no finite one), its kept (finite)
   elements' count, and the first largest of them. */
static int read_row(ce_scratch *s, const ce_problem *pr, size_t r) {
    int plus_inf = 0, nan = 0, rc = 0;
    s->kept = 0;
    s->top = 0;
    for (size_t j = 0; !rc && j < pr->k; j++) {
        value *v = &s->xs[j];
        if ((rc = read_value(v, pr->px, pr->x, r * pr->k + j, pr->x_big))) break;
        if (v->kind == VALUE_NAN) nan = 1;
        else if (v->kind == VALUE_INFINITE && !v->neg) plus_inf = 1;
        else if (v->kind == VALUE_FINITE) {
            if (!s->kept || dyad_cmp(&v->v, &s->xs[s->top].v) > 0) s->top = j;
            s->kept++;
        }
    }
    s->nan = nan || plus_inf || !s->kept;
    return rc;
}

/* [Wlo, Whi] encloses W, the sum of exp(x_j - m) over the row's kept elements, and [Llo, Lhi] log(W), at p bits
   (softmax.c's weight_ends). */
static int row_log(ce_scratch *s, const ce_problem *pr, int64_t p) {
    int64_t wp = p + 64;
    int rc = dyad_set_si(&s->Wlo, 0, 0);
    if (!rc) rc = dyad_set_si(&s->Whi, 0, 0);
    if (!rc) rc = dyad_neg(&s->t, &s->xs[s->top].v);
    for (size_t j = 0; !rc && j < pr->k; j++) {
        if (s->xs[j].kind != VALUE_FINITE) continue;
        if ((rc = dyad_add_exact(&s->d, &s->xs[j].v, &s->t)) || (rc = weight_ends(&s->wlo, &s->whi, &s->d, p)) ||
            (rc = dyad_add(&s->Wlo, &s->Wlo, &s->wlo, wp, 0)))
            break;
        rc = dyad_add(&s->Whi, &s->Whi, &s->whi, wp, 1);
    }
    if (!rc) rc = log_end(&s->Llo, &s->Wlo, p, 0);
    if (!rc) rc = log_end(&s->Lhi, &s->Whi, p, 1);
    return rc;
}

/* The row's target: a class, or -1 for an ignored sample. */
static int64_t row_target(const ce_problem *pr, size_t r) {
    int64_t t;
    memcpy(&t, pr->target + 8 * r, 8);
    return t;
}

/* Whether element j of a row with target t is a term of part P: A's only term is the target of a kept sample, B's
   are every class of a kept sample, and probability targets' every element. */
static int is_term(const ce_problem *pr, int P, int64_t t, size_t j) {
    if (pr->form == CE_PROBS) return 1;
    return t >= 0 && (P == 1 || (int64_t)j == t);
}

/* s->coef = the coefficient of a term at element j of row r, scaled by sigma: -w_j for class-index targets (-1 without
   weights), and -w_j q''_j with q'' = C (1 - e) q_j + e with label smoothing (q_j without) for probability targets,
   each by IEEE 754's rules on exact values. */
static int ce_coef(ce_scratch *s, const ce_problem *pr, size_t r, size_t j) {
    int rc;
    if (pr->form == CE_INDEX) {
        if (pr->w) return value_neg(&s->coef, &s->ws[j]);
        rc = value_set(&s->coef, VALUE_FINITE, 1);
        return rc ? rc : dyad_set_si(&s->coef.v, -1, 0);
    }
    if ((rc = read_value(&s->t1, pr->pq, pr->q, r * pr->k + j, pr->q_big))) return rc;
    const value *q = &s->t1;
    if (pr->smooth) {
        if ((rc = value_mul(&s->t2, &pr->c1e, &s->t1)) || (rc = value_add(&s->t2, &s->t2, &pr->ev, ROUND_NEAREST_EVEN))) return rc;
        q = &s->t2;
    }
    if (!pr->w) return value_neg(&s->coef, q);
    if ((rc = value_mul(&s->coef, &s->ws[j], q))) return rc;
    return value_neg(&s->coef, &s->coef);
}

void ce_part_init(ce_part *q) {
    q->nan = q->pinf = q->ninf = q->inexact = 0;
    dyad_init(&q->E);
    dyad_init(&q->lo);
    dyad_init(&q->hi);
}

void ce_part_free(ce_part *q) {
    dyad_free(&q->E);
    dyad_free(&q->lo);
    dyad_free(&q->hi);
}

static int part_reset(ce_part *q) {
    q->nan = q->pinf = q->ninf = q->inexact = 0;
    int rc = dyad_set_si(&q->E, 0, 0);
    if (!rc) rc = dyad_set_si(&q->lo, 0, 0);
    return rc ? rc : dyad_set_si(&q->hi, 0, 0);
}

/* Adds row r's terms to each part's partial sums at p bits: each term is its coefficient c times L_j = (x_j - m) -
   log(W). A term with c exactly 0 and a finite L is dropped; any other is c L by IEEE 754's rules, flagged where it is
   not finite (L is NaN in a NaN row, -inf at an element of -inf, 0 at a row's one kept element and negative at every
   other). A finite one adds c (x_j - m) to E exactly, and the row's sum B of those c adds -B log(W) to [lo, hi] in
   directed arithmetic where B is not 0 and the row has two kept elements or more. */
static int ce_row_partials(ce_part *parts, ce_scratch *s, const ce_problem *pr, size_t r, int64_t p) {
    int64_t t = pr->form == CE_INDEX ? row_target(pr, r) : 0, wp = p + 64;
    if (pr->form == CE_INDEX && t < 0) return 0; /* an ignored sample has no terms */
    int rc = read_row(s, pr, r), have_log = 0;
    for (int P = 0; !rc && P < ce_parts(pr); P++) {
        ce_part *q = &parts[P];
        if ((rc = dyad_set_si(&s->B, 0, 0)) || (rc = dyad_neg(&s->nB, &s->xs[s->top].v))) break;
        for (size_t j = 0; !rc && j < pr->k; j++) {
            if (!is_term(pr, P, t, j)) continue;
            if ((rc = ce_coef(s, pr, r, j))) break;
            const value *c = &s->coef, *x = &s->xs[j];
            int l_nan = s->nan, l_minf = !l_nan && x->kind != VALUE_FINITE, l_zero = !l_nan && !l_minf && s->kept == 1;
            if (is_zero(c)) {
                if (l_nan || l_minf) q->nan = 1;
            } else if (c->kind == VALUE_NAN || l_nan || (c->kind == VALUE_INFINITE && l_zero)) {
                q->nan = 1;
            } else if (c->kind == VALUE_INFINITE || l_minf) {
                *(c->neg ? &q->pinf : &q->ninf) = 1; /* c times a negative L */
            } else if (!(rc = dyad_add_exact(&s->d, &x->v, &s->nB)) && !(rc = dyad_mul_exact(&s->t, &c->v, &s->d)) &&
                       !(rc = dyad_add_exact(&q->E, &q->E, &s->t))) {
                rc = dyad_add_exact(&s->B, &s->B, &c->v);
            }
        }
        if (rc || !s->B.m.n || s->kept < 2 || s->nan || q->nan || q->pinf || q->ninf) continue;
        if (!have_log && (rc = row_log(s, pr, p))) break;
        have_log = 1;
        q->inexact = 1;
        /* -B log(W): with nB = -B > 0, nB Llo is the lower end, else nB Lhi */
        if ((rc = dyad_neg(&s->nB, &s->B))) break;
        int pos = dyad_sign(&s->nB) > 0;
        if ((rc = dyad_mul(&s->t, &s->nB, pos ? &s->Llo : &s->Lhi, wp, 0)) || (rc = dyad_add(&q->lo, &q->lo, &s->t, wp, 0)) ||
            (rc = dyad_mul(&s->u, &s->nB, pos ? &s->Lhi : &s->Llo, wp, 1)))
            break;
        rc = dyad_add(&q->hi, &q->hi, &s->u, wp, 1);
    }
    return rc;
}

/* The parts' partial sums over rows r0 .. r1 - 1 at p bits, added to parts (one or two, as the problem has). */
int ce_partial(ce_part *parts, const ce_problem *pr, size_t r0, size_t r1, int64_t p) {
    ce_scratch s;
    int rc = scratch_init(&s, pr->k);
    if (!rc) rc = read_weights(&s, pr);
    for (size_t r = r0; !rc && r < r1; r++) rc = ce_row_partials(parts, &s, pr, r, p);
    scratch_free(&s, pr->k);
    return rc;
}

/* The state of one part of the loss after its division and its scalar (proofs/losses.md, cross_entropy, Special
   values) */
enum { PART_FINITE, PART_ZERO, PART_DROPPED, PART_INF, PART_NAN };

/* The loss from its parts' sums and the divisor D, written at el: each part's sum S by IEEE 754's rules on its terms,
   divided by D, times its scalar (1 - e or e / C, scaled by sigma as the coefficients are; at least 0), and the parts
   added, by IEEE 754's rules; a finite loss exactly where no part rests on a logarithm, else from its enclosure at p
   bits. *decided where it was written: not where an enclosure leaves the rounding open, or with D = 0 a part's sign. */
static int finish(loss_store *s, size_t el, int *decided, const ce_part *parts, const ce_problem *pr, const value *D, int64_t p) {
    int n = ce_parts(pr), rc = 0, state[2] = {PART_FINITE, PART_FINITE}, sign[2] = {0, 0}, inexact = 0;
    int64_t wp = p + 64;
    *decided = 1;
    dyad scal[2], Q, a, b, t, lo, hi, N;
    dyad *all[] = {&scal[0], &scal[1], &Q, &a, &b, &t, &lo, &hi, &N};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    for (int P = 0; !rc && P < n; P++) {
        const ce_part *q = &parts[P];
        int S_kind = q->nan || (q->pinf && q->ninf) ? VALUE_NAN : q->pinf || q->ninf ? VALUE_INFINITE : VALUE_FINITE;
        if ((rc = ce_scalar(&scal[P], pr, P))) break;
        if (D->kind == VALUE_NAN || S_kind == VALUE_NAN || (S_kind == VALUE_INFINITE && D->kind == VALUE_INFINITE)) {
            state[P] = PART_NAN;
        } else if (S_kind == VALUE_INFINITE) {
            state[P] = PART_INF;
            sign[P] = q->ninf != (D->v.m.n && D->neg);
        } else if (D->kind == VALUE_INFINITE) {
            state[P] = PART_ZERO;
        } else if (D->v.m.n) {
            state[P] = PART_FINITE;
        } else if (!q->inexact) {
            /* S / 0: an infinity of S's sign, NaN for S = 0 */
            state[P] = q->E.m.n ? PART_INF : PART_NAN;
            sign[P] = q->E.m.n && q->E.m.neg;
        } else {
            if ((rc = dyad_add_exact(&t, &q->E, &q->hi))) break;
            int below = dyad_sign(&t) < 0;
            if ((rc = dyad_add_exact(&t, &q->E, &q->lo))) break;
            if (!below && dyad_sign(&t) <= 0) {
                *decided = 0;
                goto done;
            }
            state[P] = PART_INF;
            sign[P] = below;
        }
        /* times the scalar: a finite part under 0 is dropped, an infinite one is NaN */
        if (!scal[P].m.n) state[P] = state[P] == PART_INF || state[P] == PART_NAN ? PART_NAN : PART_DROPPED;
    }
    if (rc) goto done;
    int nan = 0, pinf = 0, ninf = 0, zero = 0;
    for (int P = 0; P < n; P++) {
        nan |= state[P] == PART_NAN;
        if (state[P] == PART_INF) *(sign[P] ? &ninf : &pinf) = 1;
        zero |= state[P] == PART_ZERO;
    }
    if (nan || (pinf && ninf)) {
        rc = store_special(s, el, VALUE_NAN, 0);
        goto done;
    }
    if (pinf || ninf) {
        rc = store_special(s, el, VALUE_INFINITE, ninf);
        goto done;
    }
    if (zero) {
        rc = store_zero(s, el);
        goto done;
    }
    /* N / Q with N the scaled parts' sum and Q = sigma D */
    if ((rc = dyad_set_si(&N, 0, 0)) || (rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0)) ||
        (rc = dyad_set_si(&t, pr->smooth ? (int64_t)pr->k : 1, 0)) || (rc = dyad_mul_exact(&Q, &t, &D->v)))
        goto done;
    for (int P = 0; !rc && P < n; P++) {
        if (state[P] == PART_DROPPED) continue;
        const ce_part *q = &parts[P];
        if ((rc = dyad_mul_exact(&t, &scal[P], &q->E)) || (rc = dyad_add_exact(&N, &N, &t))) break;
        if (!q->inexact) continue;
        inexact = 1;
        if ((rc = dyad_mul(&t, &scal[P], &q->lo, wp, 0)) || (rc = dyad_add(&lo, &lo, &t, wp, 0)) || (rc = dyad_mul(&t, &scal[P], &q->hi, wp, 1)))
            break;
        rc = dyad_add(&hi, &hi, &t, wp, 1);
    }
    if (rc) goto done;
    if (!inexact) {
        rc = N.m.n ? store_quotient(s, el, &N, &Q, 1, 0) : store_zero(s, el);
        goto done;
    }
    /* [N + lo, N + hi] / Q, the ends changing places for a negative Q */
    if ((rc = dyad_add(&a, &N, &lo, wp, 0)) || (rc = dyad_add(&b, &N, &hi, wp, 1))) goto done;
    int negQ = Q.m.neg;
    if ((rc = dyad_div(&lo, negQ ? &b : &a, &Q, wp, 0)) || (rc = dyad_div(&hi, negQ ? &a : &b, &Q, wp, 1))) goto done;
    rc = store_interval(s, el, decided, &lo, &hi);
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* The loss of a sum or mean from its parts' sums over every row (ce_partial's, added) and the divisor D: its encoding
   and entry at enc, flags and mids, and *decided (finish). */
int ce_finish(unsigned char *enc, unsigned char *flags, unsigned char *mids, int *decided, const ce_part *parts, const ce_problem *pr, const value *D,
              int64_t p, const floatfmt *out, size_t size, int rnd, int ovf) {
    loss_store s;
    store_init(&s, enc, flags, mids, out, size, rnd, ovf);
    int rc = finish(&s, 0, decided, parts, pr, D, p);
    store_free(&s);
    return rc;
}

/* The loss of each of rows r0 .. r1 - 1 (reduction none): each row's parts divided by 1, an ignored sample an exact
   +0, refined from p = first_precision until decided. On EXACTREF_UNDECIDED *at is the row the cap left open. */
int ce_rows_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const ce_problem *pr, size_t r0, size_t r1, const floatfmt *out,
                      size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    loss_store s;
    store_init(&s, enc, flags, mids, out, size, rnd, ovf);
    ce_scratch sc;
    ce_part parts[2];
    ce_part_init(&parts[0]);
    ce_part_init(&parts[1]);
    value one;
    value_init(&one);
    int rc = scratch_init(&sc, pr->k);
    if (!rc) rc = read_weights(&sc, pr);
    if (!rc) rc = dyad_set_si(&one.v, 1, 0);
    for (size_t r = r0; !rc && r < r1; r++) {
        size_t el = r - r0;
        if (pr->form == CE_INDEX && row_target(pr, r) < 0) {
            rc = store_special(&s, el, VALUE_FINITE, 0);
            continue;
        }
        int decided = 0;
        for (int64_t p = first_precision(out); !rc && !decided; p *= 2) {
            if (p > cap) {
                *at = r;
                rc = EXACTREF_UNDECIDED;
                break;
            }
            if ((rc = part_reset(&parts[0])) || (rc = part_reset(&parts[1])) || (rc = ce_row_partials(parts, &sc, pr, r, p))) break;
            rc = finish(&s, el, &decided, parts, pr, &one, p);
        }
    }
    scratch_free(&sc, pr->k);
    ce_part_free(&parts[0]);
    ce_part_free(&parts[1]);
    dyad_free(&one.v);
    store_free(&s);
    return rc;
}

/* The gradient of the input at rows r0 .. r1 - 1, an output per element (proofs/losses.md, The backward,
   cross_entropy): with g the row's gradient of the loss (g holds one per row) and D the forward's divisor, G_j is
   each part's scalar times its coefficient times g, added over the parts whose term element j is, over sigma D, by
   IEEE 754's rules, and an exact zero where it is no term; the gradient is G_j - P_j (the sum of G), with P the row's
   softmax, by log_softmax's backward reference (softmax.c's log_softmax_grad_row), each G_j held as a numerator over
   the row's common positive denominator |sigma D|. On EXACTREF_UNDECIDED *at is the element the cap left open. */
int ce_grad_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const ce_problem *pr, const partfmt *pg, const unsigned char *g,
                      int g_big, const value *D, size_t r0, size_t r1, const floatfmt *out, size_t size, int rnd, int ovf, int64_t cap, size_t *at) {
    sm_store s;
    sm_store_init(&s, enc, flags, mids, out, size, rnd, ovf);
    ce_scratch sc;
    lsg_scratch lw;
    size_t k = pr->k, slots = k ? k : 1;
    value *G = malloc(slots * sizeof *G), gv, u;
    dyad Qd, scal, t;
    dyad *all[] = {&Qd, &scal, &t};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    value_init(&gv);
    value_init(&u);
    int rc = scratch_init(&sc, k), lw_rc = lsg_scratch_init(&lw, k);
    if (!G) rc = rc ? rc : EXACTREF_NOMEM;
    rc = rc ? rc : lw_rc;
    for (size_t j = 0; G && j < slots; j++) value_init(&G[j]);
    if (!rc) rc = read_weights(&sc, pr);
    /* Q = sigma D: its kind, and its magnitude Qd where it is finite and not 0 (else 1) */
    int q_kind = D->kind, q_neg = D->neg, q_zero = D->kind == VALUE_FINITE && !D->v.m.n;
    if (!rc) rc = dyad_set_si(&t, pr->smooth ? (int64_t)k : 1, 0);
    if (!rc) rc = q_kind == VALUE_FINITE && !q_zero ? dyad_mul_exact(&Qd, &t, &D->v) : dyad_set_si(&Qd, 1, 0);
    if (!rc) Qd.m.neg = 0;
    for (size_t r = r0; !rc && r < r1; r++) {
        int64_t tgt = pr->form == CE_INDEX ? row_target(pr, r) : 0;
        if ((rc = read_row(&sc, pr, r))) break;
        /* the numerators G_j, where the row is not NaN (a NaN row is NaN whatever G is) */
        if (!sc.nan && (rc = read_value(&gv, pg, g, r, g_big))) break;
        for (size_t j = 0; !rc && !sc.nan && j < k; j++) {
            value *Gj = &G[j];
            int term = 0;
            if ((rc = value_set(Gj, VALUE_FINITE, 0))) break;
            for (int P = 0; !rc && P < ce_parts(pr); P++) {
                if (!is_term(pr, P, tgt, j)) continue;
                term = term ? term : 1;
                if ((rc = ce_coef(&sc, pr, r, j)) || (rc = value_mul(&sc.t1, &sc.coef, &gv)) || (rc = ce_scalar(&scal, pr, P))) break;
                if ((rc = value_set(&u, VALUE_FINITE, 0)) || (rc = dyad_copy(&u.v, &scal))) break;
                if ((rc = value_mul(&sc.t2, &u, &sc.t1))) break;
                rc = term > 1 ? value_add(Gj, Gj, &sc.t2, rnd) : value_copy(Gj, &sc.t2);
                term++;
            }
            if (rc || !term) continue;
            if (q_kind == VALUE_NAN) {
                rc = value_set(Gj, VALUE_NAN, 0);
            } else if (q_kind == VALUE_INFINITE) {
                rc = Gj->kind == VALUE_FINITE ? value_set(Gj, VALUE_FINITE, Gj->neg != q_neg) : value_set(Gj, VALUE_NAN, 0);
            } else if (q_zero) {
                if (Gj->kind == VALUE_FINITE) rc = Gj->v.m.n ? value_set(Gj, VALUE_INFINITE, Gj->neg) : value_set(Gj, VALUE_NAN, 0);
            } else if (q_neg) {
                rc = value_neg(Gj, Gj);
            }
        }
        if (rc) break;
        size_t j = 0;
        rc = log_softmax_grad_row(&s, (r - r0) * k, &lw, sc.xs, G, k, &Qd, cap, &j);
        if (rc == EXACTREF_UNDECIDED) *at = r * k + j;
    }
    for (size_t j = 0; G && j < slots; j++) dyad_free(&G[j].v);
    free(G);
    dyad_free(&gv.v);
    dyad_free(&u.v);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    if (!lw_rc) lsg_scratch_free(&lw);
    scratch_free(&sc, k);
    sm_store_free(&s);
    return rc;
}

/* ---- cross_entropy's scalar step ---- */

/* The exact value of x s, or with add of x + s, for an exact rational s = sn / sd >= 0 (sn and sd integers, sd > 0)
   by IEEE 754's rules (proofs/losses.md, cross_entropy, A scalar step): NaN for a NaN x and for an infinite x times
   s = 0, an infinite x itself, and for a finite x the fraction num / den with the sign *neg (+ for a zero). */
static int scaled_exact(int *kind, int *neg, bigint *num, bigint *den, dyad *t, const value *x, const dyad *sn, const dyad *sd, int add) {
    *neg = 0;
    if (x->kind == VALUE_NAN || (x->kind == VALUE_INFINITE && !add && !sn->m.n)) {
        *kind = VALUE_NAN;
        return 0;
    }
    if (x->kind == VALUE_INFINITE) {
        *kind = VALUE_INFINITE;
        *neg = x->neg;
        return 0;
    }
    /* t = x sn, or x sd + sn, over sd */
    *kind = VALUE_FINITE;
    int rc = dyad_mul_exact(t, &x->v, add ? sd : sn);
    if (!rc && add) rc = dyad_add_exact(t, t, sn);
    if (rc) return rc;
    *neg = t->m.n && t->m.neg;
    bigint a = big_magnitude(&t->m), b = big_magnitude(&sd->m);
    rc = big_shl(num, &a, t->e > 0 ? t->e : 0);
    return rc ? rc : big_shl(den, &b, t->e < 0 ? -t->e : 0);
}

/* bits and *y = a finite num / den (sign neg) rounded by rnd to the compute format c and that value rounded by rnd to
   f, where it is stored. */
static int scaled_stored(bigint *bits, value *y, const floatfmt *c, const floatfmt *f, int neg, const bigint *num, const bigint *den, int rnd, int ovf,
                         int flush) {
    int rc = encode_quotient(bits, c, VALUE_FINITE, neg, num, den, rnd, ovf);
    if (!rc) rc = quotient_decode_value(y, c, bits);
    if (!rc) rc = value_flush(y, flush, c->emin); /* with flush, a result below c's smallest normal is a zero (R3) */
    if (rc) return rc;
    bigint a = big_magnitude(&y->v.m);
    rc = floatfmt_encode(bits, f, y->kind, y->neg, &a, y->v.e, rnd, ovf);
    if (!rc) rc = quotient_decode_value(y, f, bits);
    if (!rc && flush && y->kind == VALUE_FINITE && y->v.m.n && flush_below(top_bit(&y->v), f->emin)) {
        /* and then below f's */
        if (!(rc = value_flush(y, flush, f->emin))) {
            bigint z = big_magnitude(&y->v.m);
            rc = floatfmt_encode(bits, f, VALUE_FINITE, y->neg, &z, 0, rnd, ovf);
        }
    }
    return rc;
}

/* Whether a finite nonzero value lies below f's smallest normal value. */
static int subnormal(const value *y, const floatfmt *f) { return y->kind == VALUE_FINITE && y->v.m.n && y->v.e + big_bits(&y->v.m) - 1 < f->emin; }

/* The step's reference at elements i0 .. i1 - 1 of x: each exact value rounded once to x's format to nearest even
   (overflow ovf), and its entry. */
int loss_scaled_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *px, const unsigned char *x, int x_big,
                          const dyad *sn, const dyad *sd, int add, size_t i0, size_t i1, size_t size, int ovf) {
    value v;
    value_init(&v);
    dyad t;
    dyad_init(&t);
    bigint num, den, bits;
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        int kind, neg;
        entry e;
        if ((rc = read_value(&v, px, x, i, x_big)) || (rc = scaled_exact(&kind, &neg, &num, &den, &t, &v, sn, sd, add))) break;
        if ((rc = encode_quotient(&bits, &px->f, kind, neg, &num, &den, ROUND_NEAREST_EVEN, ovf))) break;
        rc = kind == VALUE_FINITE ? entry_ratio(&e, neg, &num, &den) : entry_value(&e, kind, neg, &num, 0);
        if (rc) break;
        size_t el = i - i0;
        bytes_store(enc + el * size, size, &bits);
        flags[el] = e.flag;
        memcpy(mids + el * ENTRY_WIDTH, e.mid, ENTRY_WIDTH);
    }
    dyad_free(&v.v);
    dyad_free(&t);
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    return rc;
}

/* The step's normal answer at elements i0 .. i1 - 1 of x (the operand's normal answer): each exact value rounded to
   nearest even in the compute format c and then in x's format. */
int loss_scaled_normal(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, const dyad *sn, const dyad *sd, int add,
                       const floatfmt *c, int flush, size_t i0, size_t i1, size_t size, int ovf) {
    value v, y;
    value_init(&v);
    value_init(&y);
    dyad t;
    dyad_init(&t);
    bigint num, den, bits;
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        int kind, neg;
        if ((rc = read_value(&v, px, x, i, x_big)) || (rc = scaled_exact(&kind, &neg, &num, &den, &t, &v, sn, sd, add))) break;
        rc = kind == VALUE_FINITE ? scaled_stored(&bits, &y, c, &px->f, neg, &num, &den, ROUND_NEAREST_EVEN, ovf, flush)
                                  : encode_quotient(&bits, &px->f, kind, neg, &num, &den, ROUND_NEAREST_EVEN, ovf);
        if (!rc) bytes_store(enc + (i - i0) * size, size, &bits);
    }
    dyad_free(&v.v);
    dyad_free(&y.v);
    dyad_free(&t);
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    return rc;
}

/* bits = the value y in f, exactly (f holds it). */
static int put_value(bigint *bits, const floatfmt *f, const value *y, int ovf) {
    bigint a = big_magnitude(&y->v.m);
    return floatfmt_encode(bits, f, y->kind, y->neg, &a, y->v.e, ROUND_NEAREST_EVEN, ovf);
}

/* The step's bounds at elements i0 .. i1 - 1 from the operand's: its lowest and highest finite values lo and hi (in
   x's format) and its flags marks (NULL for none). Each end's exact image rounded outward in the compute format c and
   then in x's format; an end that becomes an infinity sets that flag and is the largest finite value of its sign; an
   operand that may be an infinity gives NaN at s = 0 (without add), else that infinity; with flush, a subnormal end
   in c or in x's format moves an end on the far side of 0 to a zero. An empty range (lo or hi NaN) stays as it is.
   The lows, highs and flags. */
int loss_scaled_bounds(unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px, const unsigned char *lo, int lo_big,
                       const unsigned char *hi, int hi_big, const unsigned char *marks, const dyad *sn, const dyad *sd, int add, const floatfmt *c,
                       int flush, size_t i0, size_t i1, size_t size, int ovf) {
    const floatfmt *f = &px->f;
    value ends[2], v;
    value_init(&ends[0]);
    value_init(&ends[1]);
    value_init(&v);
    dyad t;
    dyad_init(&t);
    bigint num, den, bits;
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t el = i - i0;
        int mark = marks ? marks[i] : 0, flag = mark & FLAG_NAN;
        if (mark & (FLAG_PLUS_INF | FLAG_MINUS_INF)) flag |= !add && !sn->m.n ? FLAG_NAN : mark & (FLAG_PLUS_INF | FLAG_MINUS_INF);
        if ((rc = read_value(&ends[0], px, lo, i, lo_big)) || (rc = read_value(&ends[1], px, hi, i, hi_big))) break;
        /* an exact operand (no marks) that is NaN passes NaN on */
        if (!marks && ends[0].kind == VALUE_NAN) flag |= FLAG_NAN;
        if (ends[0].kind != VALUE_NAN && ends[1].kind != VALUE_NAN) {
            for (int up = 0; !rc && up < 2; up++) {
                value *y = &ends[up];
                int kind, neg;
                if ((rc = value_copy(&v, y)) || (rc = scaled_exact(&kind, &neg, &num, &den, &t, &v, sn, sd, add))) break;
                if (kind == VALUE_FINITE) rc = scaled_stored(&bits, y, c, f, neg, &num, &den, up ? ROUND_TOWARD_POSITIVE : ROUND_TOWARD_NEGATIVE, ovf, 0);
                else rc = value_set(y, kind, neg);
                if (rc || y->kind != VALUE_INFINITE) continue;
                flag |= y->neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                if (!(rc = floatfmt_special(&bits, f, ENCODING_MAX_FINITE, y->neg))) rc = quotient_decode_value(y, f, &bits);
            }
            if (rc) break;
            if (flush && (subnormal(&ends[0], c) || subnormal(&ends[1], c) || subnormal(&ends[0], f) || subnormal(&ends[1], f))) {
                if (ends[0].kind == VALUE_FINITE && ends[0].v.m.n && !ends[0].neg) rc = value_set(&ends[0], VALUE_FINITE, 0);
                if (!rc && ends[1].kind == VALUE_FINITE && ends[1].v.m.n && ends[1].neg) rc = value_set(&ends[1], VALUE_FINITE, 1);
                if (rc) break;
            }
        }
        if ((rc = put_value(&bits, f, &ends[0], ovf))) break;
        bytes_store(lows + el * size, size, &bits);
        if ((rc = put_value(&bits, f, &ends[1], ovf))) break;
        bytes_store(highs + el * size, size, &bits);
        flags[el] = (unsigned char)flag;
    }
    dyad_free(&ends[0].v);
    dyad_free(&ends[1].v);
    dyad_free(&v.v);
    dyad_free(&t);
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    return rc;
}
