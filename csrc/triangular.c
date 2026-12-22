/* triangular.c: solve_triangular's reference (proofs/solve_triangular.md, The reference output).

   The caller hands over lower-triangular systems T x = b in one orientation (upper, right-sided, and transposed systems
   are reordered to it in Python), count matrices n x n with k right-hand-side columns each. Each column is enclosed
   first (the reference's enclosures, below); a column they leave open gets the exact rational substitution, every x_i
   kept as N_i / D over one common denominator D (the product of the diagonal
   entries so far; for complex values the product of their squared magnitudes, the quotient taken by the conjugate),
   then each part rounded once from its fraction. Non-finite inputs, and an exact zero's sign, follow IEEE 754 on exact
   values in index order (a complex element that reads a non-finite value is NaN in both parts, as matmul's complex
   outputs are); a zero on a diagonal that is not unit leaves its row and every later row of the column NaN. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"
#include "words.h"

/* A value's state in the substitution: finite (its fraction N_i / D), or an IEEE infinity or NaN. */
enum { T_FINITE = 0, T_PINF, T_NINF, T_NAN };

/* the input's part p of element (m, i, j) of an array of count x rows x cols elements */
static int read_at(value *v, const tref *x, const unsigned char *data, int big, size_t m, size_t i, size_t j, size_t rows, size_t cols, int p) {
    size_t at = ((m * rows + i) * cols + j) * (size_t)x->parts + (size_t)p;
    return part_read(v, &x->in, data, at, big);
}

void tref_free(tref *x) {
    free(x->T);
    free(x->B);
    free(x->enc);
    free(x->entries);
    free(x->open);
    free(x->list);
    for (size_t m = 0; x->Z && m < x->count; m++) free(x->Z[m]);
    free(x->Z);
    free(x->zsrc);
    memset(x, 0, sizeof *x);
}

int tref_init(tref *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, int rnd, int ovf,
              const unsigned char *T, int t_big, const unsigned char *B, int b_big) {
    memset(x, 0, sizeof *x);
    x->count = count;
    x->n = n;
    x->k = k;
    x->parts = parts;
    x->unit = unit;
    x->in = *in;
    x->out = *out;
    x->rnd = rnd;
    x->ovf = ovf;
    x->t_big = t_big;
    x->b_big = b_big;
    x->size = part_size(out);
    size_t tsize = count * n * n * (size_t)parts * part_size(in), bsize = count * n * k * (size_t)parts * part_size(in);
    size_t slots = count * n * k * (size_t)parts;
    x->T = malloc(tsize ? tsize : 1);
    x->B = malloc(bsize ? bsize : 1);
    x->enc = calloc(slots ? slots : 1, x->size);
    x->entries = calloc(slots ? slots : 1, sizeof *x->entries);
    size_t cols = count * k, lists = cols > count ? cols : count;
    x->open = calloc(cols + 1, 1);
    x->list = calloc(lists + 1, sizeof *x->list);
    x->Z = calloc(count + 1, sizeof *x->Z);
    x->zsrc = malloc((count + 1) * sizeof *x->zsrc);
    for (size_t m = 0; x->zsrc && m < count; m++) x->zsrc[m] = m;
    if (!x->T || !x->B || !x->enc || !x->entries || !x->open || !x->list || !x->Z || !x->zsrc) {
        tref_free(x);
        return EXACTREF_NOMEM;
    }
    memcpy(x->T, T, tsize);
    memcpy(x->B, B, bsize);
    return 0;
}

/* r = a * b exactly for complex dyads (re, im) */
static int cmul(dyad *rr, dyad *ri, const dyad *ar, const dyad *ai, const dyad *br, const dyad *bi, dyad *t) {
    int rc = dyad_mul_exact(rr, ar, br);
    if (!rc) rc = dyad_mul_exact(t, ai, bi);
    if (!rc) rc = dyad_neg(t, t);
    if (!rc) rc = dyad_add_exact(rr, rr, t);
    if (!rc) rc = dyad_mul_exact(ri, ar, bi);
    if (!rc) rc = dyad_mul_exact(t, ai, br);
    if (!rc) rc = dyad_add_exact(ri, ri, t);
    return rc;
}

/* num, den >= 0 with num / den = |N| / |D| for dyads N and D != 0 (exponents moved into one of them) */
static int ratio_parts(bigint *num, bigint *den, const dyad *N, const dyad *D) {
    bigint a = big_magnitude(&N->m), b = big_magnitude(&D->m);
    int64_t s = N->e - D->e;
    int rc = s >= 0 ? big_shl(num, &a, s) : big_copy(num, &a);
    if (!rc) rc = s >= 0 ? big_copy(den, &b) : big_shl(den, &b, -s);
    return rc;
}

/* Writes slot's encoding and entry: a special value, an exact zero of zsign's sign, or N / D. */
static int put(tref *x, size_t slot, int state, int zsign, const dyad *N, const dyad *D) {
    bigint bits, num, den, zero;
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    big_init(&zero);
    int rc = 0;
    entry *e = &x->entries[slot];
    if (state == T_NAN || state == T_PINF || state == T_NINF) {
        int kind = state == T_NAN ? VALUE_NAN : VALUE_INFINITE, neg = state == T_NINF;
        rc = floatfmt_encode(&bits, &x->out.f, kind, neg, &zero, 0, x->rnd, x->ovf);
        if (!rc) rc = entry_value(e, kind, neg, &zero, 0);
    } else if (!N->m.n) {
        rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, zsign);
        if (!rc) rc = entry_value(e, VALUE_FINITE, 0, &zero, 0);
    } else {
        int neg = (N->m.neg != 0) != (D->m.neg != 0);
        rc = ratio_parts(&num, &den, N, D);
        if (!rc) rc = floatfmt_encode_ratio(&bits, &x->out.f, neg, &num, &den, x->rnd, x->ovf);
        if (!rc) rc = entry_ratio(e, neg, &num, &den);
    }
    if (!rc) bytes_store(x->enc + slot * x->size, x->size, &bits);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    big_free(&zero);
    return rc;
}

/* The IEEE state of a product of a finite-or-special t with a value of state xs (x's sign xneg where infinite):
   NaN where either is NaN or an infinity meets an exact zero; else an infinity of the product's sign, or finite. */
static int product_state(const value *t, int xs, int xzero, int xneg) {
    if (t->kind == VALUE_NAN || xs == T_NAN) return T_NAN;
    int tinf = t->kind == VALUE_INFINITE, xinf = xs == T_PINF || xs == T_NINF;
    if (!tinf && !xinf) return T_FINITE;
    if ((tinf && xzero && !xinf) || (xinf && !tinf && !t->v.m.n)) return T_NAN;
    int neg = (tinf ? t->neg : (t->v.m.neg != 0)) != (xinf ? xs == T_NINF : xneg);
    return neg ? T_NINF : T_PINF;
}

/* s's special state after adding a value of state v */
static int add_state(int s, int v) {
    if (s == T_NAN || v == T_NAN) return T_NAN;
    if (v == T_FINITE) return s;
    if (s == T_FINITE) return v;
    return s == v ? s : T_NAN;
}

static int negated_state(int s) { return s == T_PINF ? T_NINF : s == T_NINF ? T_PINF : s; }

/* An exact zero sum's IEEE 754 sign, term by term (proofs/solve_triangular.md, Signed zeros): a nonzero term makes it
   the rounding's sign (a cancellation's, which later zero terms keep); zero terms only give -0 where every term is -0
   (toward -inf: where any is). */
typedef struct {
    int any, neg;
} zsum;

static void zsum_start(zsum *z, int down) { z->any = 0, z->neg = !down; }

static void zsum_term(zsum *z, int zero, int neg, int down) {
    if (!zero) z->any = 1;
    else z->neg = down ? (z->neg || neg) : (z->neg && neg);
}

static int zsum_sign(const zsum *z, int down) { return z->any ? down : z->neg; }

/* s += a b (sub: s -= a b) exactly, one term of z; an and bn the factors' signs (a zero's own) */
static int zterm(dyad *s, zsum *z, const dyad *a, int an, const dyad *b, int bn, int sub, dyad *t, int down) {
    int zero = !a->m.n || !b->m.n;
    zsum_term(z, zero, (an != bn) != sub, down);
    if (zero) return 0;
    int rc = dyad_mul_exact(t, a, b);
    if (!rc && sub) rc = dyad_neg(t, t);
    if (!rc) rc = dyad_add_exact(s, s, t);
    return rc;
}

/* |c| >= |d| */
static int mag_ge(const dyad *c, const dyad *d) {
    dyad a = *c, b = *d; /* views */
    a.m.neg = 0;
    b.m.neg = 0;
    return dyad_cmp(&a, &b) >= 0;
}

/* The zero parts' IEEE 754 signs of (a + b i) / (c + d i), c + d i finite and nonzero, by divide's Smith's method on
   exact values (proofs/divide.md, A complex quotient): with |P| >= |Q| of c and d and R = Q / P, the parts are N / D'
   and M / D' with D' of P's sign, N = a + b R and M = b - a R (|c| >= |d|), else N = a R + b and M = b R - a. az..dz:
   whether each part is zero; an..dn: its sign. */
static void smith_zero_signs(int *qr, int *qi, int az, int an, int bz, int bn, int cz, int cn, int dz, int dn, int big_c, int down) {
    int pn = big_c ? cn : dn, rz = big_c ? dz : cz, rn = (big_c ? dn : cn) != pn;
    zsum N, M;
    zsum_start(&N, down);
    zsum_start(&M, down);
    if (big_c) {
        zsum_term(&N, az, an, down);
        zsum_term(&N, bz || rz, bn != rn, down);
        zsum_term(&M, bz, bn, down);
        zsum_term(&M, az || rz, (!an) != rn, down);
    } else {
        zsum_term(&N, az || rz, an != rn, down);
        zsum_term(&N, bz, bn, down);
        zsum_term(&M, bz || rz, bn != rn, down);
        zsum_term(&M, az, !an, down);
    }
    *qr = zsum_sign(&N, down) != pn;
    *qi = zsum_sign(&M, down) != pn;
}

/* A lower system's entries for the substitution: rhs 0 reads T[i][j] part p, rhs 1 the right-hand side's row i part p */
typedef int (*sys_reader)(value *v, const void *ctx, int rhs, size_t i, size_t j, int p);

/* One column exactly by substitution with IEEE states (the forward's per-element rule): per row its state, and for a
   finite row N_i over the common denominator D (the product of the reached diagonal, complex: of |t_ii|**2), zsign (n P)
   for each part's sign where it is an exact zero, IEEE 754's on exact values in rnd; rows from *dead on (a zero
   diagonal) are NaN. N: n P initialized dyads, D initialized. */
static int subst_core(sys_reader rd, const void *ctx, size_t n, int P, int unit, int rnd, dyad *N, dyad *D, int *state, int *zsign, size_t *dead) {
    int cplx = P == 2, down = rnd == ROUND_TOWARD_NEGATIVE;
    zsum z[2];
    dyad s[2], tmp, pr, sc;
    value v[2], d[2];
    dyad_init(&s[0]);
    dyad_init(&s[1]);
    dyad_init(&tmp);
    dyad_init(&pr);
    dyad_init(&sc);
    for (int p = 0; p < 2; p++) {
        dyad_init(&v[p].v);
        dyad_init(&d[p].v);
    }
    int rc = dyad_set_si(D, 1, 0);
    *dead = n; /* the first row of a zero diagonal: it and every later row are NaN */
    for (size_t i = 0; i < n; i++) state[i] = T_NAN;
    for (size_t a = 0; a < n * (size_t)P; a++) zsign[a] = 0;
    /* x_j's part q's sign: its fraction's, or an exact zero's own */
#define XNEG(j, q) (N[(j) * (size_t)P + (size_t)(q)].m.n ? (N[(j) * (size_t)P + (size_t)(q)].m.neg != 0) != (D->m.neg != 0) : zsign[(j) * (size_t)P + (size_t)(q)])
    for (size_t i = 0; !rc && i < n && i < *dead; i++) {
        int sst = T_FINITE;
        /* s = b_i D */
        for (int p = 0; !rc && p < P; p++) {
            zsum_start(&z[p], down);
            if ((rc = rd(&v[p], ctx, 1, i, 0, p))) break;
            if (v[p].kind == VALUE_NAN) sst = T_NAN;
            else if (v[p].kind == VALUE_INFINITE) sst = add_state(sst, cplx ? T_NAN : v[p].neg ? T_NINF : T_PINF);
            else if (!(rc = dyad_mul_exact(&s[p], &v[p].v, D))) zsum_term(&z[p], !v[p].v.m.n, v[p].neg, down);
        }
        /* s -= t_ij N_j over j < i */
        for (size_t j = 0; !rc && j < i; j++) {
            int fin = 1;
            for (int p = 0; !rc && p < P; p++) {
                if ((rc = rd(&v[p], ctx, 0, i, j, p))) break;
                if (v[p].kind != VALUE_FINITE) fin = 0;
            }
            if (rc) break;
            if (cplx) {
                if (!fin || state[j] != T_FINITE) {
                    sst = T_NAN;
                    continue;
                }
                /* Re -= tr xr, Re += ti xi; Im -= tr xi, Im -= ti xr: each real product a term (the emulation's order) */
                const dyad *tr = &v[0].v, *ti = &v[1].v, *xr = &N[j * 2], *xi = &N[j * 2 + 1];
                int trn = v[0].neg, tin = v[1].neg, xrn = XNEG(j, 0), xin = XNEG(j, 1);
                if (!(rc = zterm(&s[0], &z[0], tr, trn, xr, xrn, 1, &tmp, down)) && !(rc = zterm(&s[0], &z[0], ti, tin, xi, xin, 0, &tmp, down)) &&
                    !(rc = zterm(&s[1], &z[1], tr, trn, xi, xin, 1, &tmp, down)))
                    rc = zterm(&s[1], &z[1], ti, tin, xr, xrn, 1, &tmp, down);
                continue;
            }
            int ps = product_state(&v[0], state[j], state[j] == T_FINITE && !N[j].m.n, (N[j].m.neg != 0) != (D->m.neg != 0));
            if (ps != T_FINITE) {
                sst = add_state(sst, negated_state(ps));
                continue;
            }
            rc = zterm(&s[0], &z[0], &v[0].v, v[0].neg, &N[j], XNEG(j, 0), 1, &pr, down);
        }
        if (rc) break;
        if (unit) {
            state[i] = sst;
            for (int p = 0; !rc && p < P && sst == T_FINITE; p++) {
                zsign[i * (size_t)P + (size_t)p] = zsum_sign(&z[p], down);
                rc = dyad_copy(&N[i * (size_t)P + (size_t)p], &s[p]);
            }
            continue;
        }
        /* the diagonal */
        int dfin = 1, dzero = 1;
        for (int p = 0; !rc && p < P; p++) {
            if ((rc = rd(&d[p], ctx, 0, i, i, p))) break;
            if (d[p].kind != VALUE_FINITE) dfin = 0;
            else if (d[p].v.m.n) dzero = 0;
        }
        if (rc) break;
        if (dfin && dzero) {
            *dead = i;
            break;
        }
        if (cplx) {
            if (!dfin || sst != T_FINITE) {
                state[i] = T_NAN;
                continue;
            }
            /* x_i = s conj(t) / (D |t|^2): N_i = s conj(t), D' = D |t|^2, earlier N_j scaled by |t|^2 */
            dyad nr, ni;
            dyad_init(&nr);
            dyad_init(&ni);
            if (!(rc = dyad_neg(&tmp, &d[1].v))) rc = cmul(&nr, &ni, &s[0], &s[1], &d[0].v, &tmp, &pr);
            if (!rc && !(rc = dyad_mul_exact(&sc, &d[0].v, &d[0].v)) && !(rc = dyad_mul_exact(&tmp, &d[1].v, &d[1].v))) rc = dyad_add_exact(&sc, &sc, &tmp);
            for (size_t j = 0; !rc && j < i; j++)
                if (state[j] == T_FINITE && !(rc = dyad_mul_exact(&N[j * 2], &N[j * 2], &sc))) rc = dyad_mul_exact(&N[j * 2 + 1], &N[j * 2 + 1], &sc);
            if (!rc) rc = dyad_mul_exact(D, D, &sc);
            if (!rc && !(rc = dyad_copy(&N[i * 2], &nr))) rc = dyad_copy(&N[i * 2 + 1], &ni);
            int az = !s[0].m.n, bz = !s[1].m.n;
            smith_zero_signs(&zsign[i * 2], &zsign[i * 2 + 1], az, az ? zsum_sign(&z[0], down) : s[0].m.neg != 0, bz, bz ? zsum_sign(&z[1], down) : s[1].m.neg != 0,
                             !d[0].v.m.n, d[0].neg, !d[1].v.m.n, d[1].neg, mag_ge(&d[0].v, &d[1].v), down);
            state[i] = T_FINITE;
            dyad_free(&nr);
            dyad_free(&ni);
            continue;
        }
        if (d[0].kind == VALUE_NAN || sst == T_NAN) {
            state[i] = T_NAN;
        } else if (d[0].kind == VALUE_INFINITE) {
            /* finite / inf = a zero of the quotient's sign; inf / inf = NaN */
            if (sst != T_FINITE) {
                state[i] = T_NAN;
            } else {
                state[i] = T_FINITE;
                zsign[i] = (s[0].m.n ? (s[0].m.neg != 0) != (D->m.neg != 0) : zsum_sign(&z[0], down)) != d[0].neg;
                rc = dyad_set_si(&N[i], 0, 0);
            }
        } else if (sst != T_FINITE) {
            int neg = (sst == T_NINF) != (d[0].v.m.neg != 0);
            state[i] = neg ? T_NINF : T_PINF;
        } else {
            /* x_i = s / (D t): N_i = s, D' = D t, earlier N_j scaled by t */
            for (size_t j = 0; !rc && j < i; j++)
                if (state[j] == T_FINITE) rc = dyad_mul_exact(&N[j], &N[j], &d[0].v);
            if (!rc) rc = dyad_mul_exact(D, D, &d[0].v);
            if (!rc) rc = dyad_copy(&N[i], &s[0]);
            zsign[i] = zsum_sign(&z[0], down) != d[0].neg;
            state[i] = T_FINITE;
        }
    }
#undef XNEG
    for (size_t i = *dead; i < n; i++) state[i] = T_NAN;
    dyad_free(&s[0]);
    dyad_free(&s[1]);
    dyad_free(&tmp);
    dyad_free(&pr);
    dyad_free(&sc);
    for (int p = 0; p < 2; p++) {
        dyad_free(&v[p].v);
        dyad_free(&d[p].v);
    }
    return rc;
}

typedef struct {
    const tref *x;
    size_t m, c;
} tref_ctx;

static int tref_reader(value *v, const void *ctx, int rhs, size_t i, size_t j, int p) {
    const tref_ctx *t = ctx;
    const tref *x = t->x;
    return rhs ? read_at(v, x, x->B, x->b_big, t->m, i, t->c, x->n, x->k, p) : read_at(v, x, x->T, x->t_big, t->m, i, j, x->n, x->n, p);
}

/* One column exactly: column t = m * k + c. */
static int exact_column(tref *x, size_t t) {
    size_t n = x->n, k = x->k, m = t / k, c = t % k;
    int P = x->parts;
    dyad *N = calloc((n * (size_t)P) > 0 ? n * (size_t)P : 1, sizeof *N), D;
    int *state = calloc(n ? n : 1, sizeof *state), *zsign = calloc((n * (size_t)P) > 0 ? n * (size_t)P : 1, sizeof *zsign);
    dyad_init(&D);
    int rc = (!N || !state || !zsign) ? EXACTREF_NOMEM : 0;
    for (size_t a = 0; N && a < n * (size_t)P; a++) dyad_init(&N[a]);
    size_t dead = n;
    tref_ctx ctx = {x, m, c};
    if (!rc) rc = subst_core(tref_reader, &ctx, n, P, x->unit, x->rnd, N, &D, state, zsign, &dead);
    for (size_t i = 0; !rc && i < n; i++) {
        size_t slot = ((m * n + i) * k + c) * (size_t)P;
        for (int p = 0; !rc && p < P; p++) rc = put(x, slot + (size_t)p, state[i], zsign[i * (size_t)P + (size_t)p], &N[i * (size_t)P + (size_t)p], &D);
    }
    for (size_t a = 0; N && a < n * (size_t)P; a++) dyad_free(&N[a]);
    free(N);
    free(state);
    free(zsign);
    dyad_free(&D);
    return rc;
}

/* ------------------------------------------------------------------ the reference's enclosures

   Before the exact substitution, each column is enclosed: x~ at TP bits by substitution and its exact residual
   r = b - T x~, so x - x~ = T^-1 r. Stage 1 bounds it by the comparison matrix: |x_i - x~_i| <= e_i with
   e_i = k (|r_i| + sum_(j < i) |t_ij| e_j) / d_i, d_i <= |t_ii| (1 unit; max(|re|, |im|) complex, and k = 1.41504 >=
   sqrt 2 for complex values, k = 1 real; |x| = |re| + |im|). Stage 2, for a matrix with two or more columns still
   open, takes Z >= |T^-1| from an approximate inverse on interval matrices (matrices.c) and e = Z |r|. Each part whose
   interval x~ +- e decides its rounding (and holds no value of 128 bits) is rounded; a column with any part open, a
   non-finite value, or a zero diagonal (not unit) goes to the exact substitution. The tiles run in phases (tref_next):
   the columns, then the matrices' Z, then the open columns. */

#define TP 212 /* the approximations' bits: past the 128 bits an entry's midpoint holds exactly (holds_short) */

/* Column (m, c): x~ (n x P dyads) and |r| (n ub), and with e (or NULL) stage 1's bound. *special where a value is not
   finite or a diagonal (not unit) is zero. */
static int column_approx(dyad *xt, ub *ar, ub *e, int *special, const tref *x, size_t m, size_t c) {
    size_t n = x->n, k = x->k;
    int P = x->parts;
    value tv[2], bv[2];
    dyad s[2], t, u, m2, sr[2];
    dyad *all[] = {&s[0], &s[1], &t, &u, &m2, &sr[0], &sr[1], &tv[0].v, &tv[1].v, &bv[0].v, &bv[1].v};
    for (size_t a = 0; a < 11; a++) dyad_init(all[a]);
    int rc = 0;
    *special = 0;
    ub kappa = P == 2 ? ub_make(1449, -10) : ub_make(1, 0);
#define X_(i, q) (&xt[(i) * (size_t)P + (size_t)(q)])
    for (size_t i = 0; !rc && !*special && i < n; i++) {
        for (int q = 0; !rc && q < P; q++) {
            if ((rc = read_at(&bv[q], x, x->B, x->b_big, m, i, c, n, k, q))) break;
            if (bv[q].kind != VALUE_FINITE) *special = 1;
            else if (!(rc = dyad_copy(&s[q], &bv[q].v))) rc = dyad_copy(&sr[q], &bv[q].v);
        }
        ub off = {0, 0};
        for (size_t j = 0; !rc && !*special && j < i; j++) {
            for (int q = 0; !rc && q < P; q++) {
                if ((rc = read_at(&tv[q], x, x->T, x->t_big, m, i, j, n, n, q))) break;
                if (tv[q].kind != VALUE_FINITE) *special = 1;
            }
            if (rc || *special) break;
            if (e) {
                ub w = {0, 0}, z;
                for (int q = 0; !rc && q < P; q++) {
                    dyad a = tv[q].v; /* a view */
                    a.m.neg = 0;
                    if (!(rc = ub_of_dyad(&z, &a))) w = ub_add(w, z);
                }
                off = ub_add(off, ub_mul(w, e[j]));
            }
            /* s -= t x~ at TP bits; sr -= t x~ exactly */
            for (int q = 0; !rc && q < P; q++) {
                for (int h = 0; !rc && h < P; h++) {
                    /* part q of t x: re = tr xr - ti xi, im = tr xi + ti xr (h picks the term: t's part h) */
                    const dyad *tf = &tv[h].v, *xf = X_(j, q == 0 ? h : 1 - h);
                    int negate = P == 2 && q == 0 && h == 1; /* - ti xi */
                    if ((rc = dyad_mul(&t, tf, xf, TP, 0)) || (rc = dyad_mul_exact(&u, tf, xf))) break;
                    if (!negate && ((rc = dyad_neg(&t, &t)) || (rc = dyad_neg(&u, &u)))) break;
                    if ((rc = dyad_add(&s[q], &s[q], &t, TP, 0)) || (rc = dyad_add_exact(&sr[q], &sr[q], &u))) break;
                }
            }
        }
        if (rc || *special) break;
        /* the diagonal */
        if (x->unit) {
            for (int q = 0; !rc && q < P; q++) rc = dyad_copy(X_(i, q), &s[q]);
            for (int q = 0; !rc && q < P; q++) {
                if ((rc = dyad_neg(&t, X_(i, q)))) break;
                rc = dyad_add_exact(&sr[q], &sr[q], &t);
            }
            if (e && !rc) e[i] = ub_mul(kappa, off);
        } else {
            for (int q = 0; !rc && q < P; q++) {
                if ((rc = read_at(&tv[q], x, x->T, x->t_big, m, i, i, n, n, q))) break;
                if (tv[q].kind != VALUE_FINITE) *special = 1;
            }
            if (rc || *special) break;
            const dyad *dr = &tv[0].v, *di = P == 2 ? &tv[1].v : NULL;
            if (!dr->m.n && (!di || !di->m.n)) {
                *special = 1;
                break;
            }
            if (!di || !di->m.n) {
                for (int q = 0; !rc && q < P; q++) rc = dyad_div(X_(i, q), &s[q], dr, TP, 0);
            } else {
                /* s conj(d) / |d|**2 */
                if (!(rc = dyad_mul(&t, dr, dr, TP, 0)) && !(rc = dyad_mul(&u, di, di, TP, 0))) rc = dyad_add(&m2, &t, &u, TP, 0);
                if (!rc && !(rc = dyad_mul(&t, &s[0], dr, TP, 0)) && !(rc = dyad_mul(&u, &s[1], di, TP, 0)) && !(rc = dyad_add(&t, &t, &u, TP, 0)))
                    rc = dyad_div(X_(i, 0), &t, &m2, TP, 0);
                if (!rc && !(rc = dyad_mul(&t, &s[1], dr, TP, 0)) && !(rc = dyad_mul(&u, &s[0], di, TP, 0)) && !(rc = dyad_neg(&u, &u)) &&
                    !(rc = dyad_add(&t, &t, &u, TP, 0)))
                    rc = dyad_div(X_(i, 1), &t, &m2, TP, 0);
            }
            /* sr -= d x~_i exactly */
            for (int q = 0; !rc && q < P; q++)
                for (int h = 0; !rc && h < P; h++) {
                    const dyad *tf = &tv[h].v, *xf = X_(i, q == 0 ? h : 1 - h);
                    int negate = P == 2 && q == 0 && h == 1;
                    if ((rc = dyad_mul_exact(&u, tf, xf))) break;
                    if (!negate && (rc = dyad_neg(&u, &u))) break;
                    rc = dyad_add_exact(&sr[q], &sr[q], &u);
                }
            if (e && !rc) {
                /* 1 / d_i rounded up, d_i = |t_ii| (real) or max(|re|, |im|) */
                dyad ar_ = *dr, ai_ = di ? *di : *dr; /* views */
                ar_.m.neg = 0;
                ai_.m.neg = 0;
                const dyad *dl = di && dyad_cmp(&ai_, &ar_) > 0 ? &ai_ : &ar_;
                ub inv;
                if (!(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_div(&u, &t, dl, 64, 1)) && !(rc = ub_of_dyad(&inv, &u))) e[i] = ub_mul(ub_mul(kappa, off), inv);
            }
        }
        /* |r_i| */
        ub w = {0, 0}, z;
        for (int q = 0; !rc && q < P; q++) {
            dyad a = sr[q];
            a.m.neg = 0;
            if (!(rc = ub_of_dyad(&z, &a))) w = ub_add(w, z);
        }
        ar[i] = w;
        if (e && !rc) {
            /* e_i = k (|r_i| + sum |t_ij| e_j) / d_i: off was taken above; add k |r_i| / d_i */
            if (x->unit) {
                e[i] = ub_add(e[i], ub_mul(kappa, w));
            } else {
                const dyad *dr = &tv[0].v, *di = P == 2 ? &tv[1].v : NULL;
                dyad ar_ = *dr, ai_ = di ? *di : *dr;
                ar_.m.neg = 0;
                ai_.m.neg = 0;
                const dyad *dl = di && dyad_cmp(&ai_, &ar_) > 0 ? &ai_ : &ar_;
                ub inv;
                if (!(rc = dyad_set_si(&t, 1, 0)) && !(rc = dyad_div(&u, &t, dl, 64, 1)) && !(rc = ub_of_dyad(&inv, &u)))
                    e[i] = ub_add(e[i], ub_mul(ub_mul(kappa, w), inv));
            }
        }
    }
#undef X_
    for (size_t a = 0; a < 11; a++) dyad_free(all[a]);
    return rc;
}

/* Rounds column (m, c) from x~ +- e where every part decides: *decided */
static int column_decide(tref *x, size_t m, size_t c, const dyad *xt, const ub *e, int *decided) {
    size_t n = x->n, k = x->k;
    int P = x->parts, rc = 0;
    dyad r, lo, hi, t;
    dyad_init(&r);
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&t);
    bigint bits;
    big_init(&bits);
    entry en;
    *decided = 1;
    for (size_t i = 0; !rc && *decided && i < n; i++)
        for (int q = 0; !rc && *decided && q < P; q++) {
            const dyad *v = &xt[i * (size_t)P + (size_t)q];
            if ((rc = ub_to_dyad(&r, e[i])) || (rc = dyad_neg(&t, &r)) || (rc = dyad_add_exact(&lo, v, &t)) || (rc = dyad_add_exact(&hi, v, &r))) break;
            int none = 1;
            if (!holds_short(&lo, &hi, &t) && (rc = interval_rounding(&bits, &en, &none, &x->out.f, x->rnd, x->ovf, &lo, &hi))) break;
            if (none) {
                *decided = 0;
                break;
            }
            size_t slot = ((m * n + i) * k + c) * (size_t)P + (size_t)q;
            bytes_store(x->enc + slot * x->size, x->size, &bits);
            x->entries[slot] = en;
        }
    dyad_free(&r);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&t);
    big_free(&bits);
    return rc;
}

/* stage 1 (stage 2 with the matrix's Z, z NULL for none) for column t; else, or where it leaves the column open, the exact
   substitution */
static int column_stage(tref *x, size_t t, const ub *z) {
    size_t n = x->n, k = x->k, m = t / k, c = t % k;
    int P = x->parts;
    size_t cells = n * (size_t)P;
    dyad *xt = calloc(cells + 1, sizeof *xt);
    ub *ar = calloc(n + 1, sizeof *ar), *e = calloc(n + 1, sizeof *e);
    int rc = (xt && ar && e) ? 0 : EXACTREF_NOMEM, special = 0, decided = 0;
    for (size_t a = 0; xt && a < cells; a++) dyad_init(&xt[a]);
    if (!rc) rc = column_approx(xt, ar, z ? NULL : e, &special, x, m, c);
    if (!rc && !special && z) {
        for (size_t i = 0; i < n; i++) {
            ub s = {0, 0};
            for (size_t j = 0; j < n; j++) s = ub_add(s, ub_mul(z[i * n + j], ar[j]));
            e[i] = s;
        }
    }
    if (!rc && !special) rc = column_decide(x, m, c, xt, e, &decided);
    if (!rc) x->open[t] = special ? 2 : !decided;
    for (size_t a = 0; xt && a < cells; a++) dyad_free(&xt[a]);
    free(xt);
    free(ar);
    free(e);
    return rc;
}

/* Z >= |T^-1| for matrix m, where it holds (x->zok[m]) */
static int matrix_bound(tref *x, size_t m) {
    size_t n = x->n;
    int P = x->parts, rc = 0, ok = 0;
    imat IT, W;
    imat_clear(&IT);
    imat_clear(&W);
    value v;
    dyad_init(&v.v);
    dyad one;
    dyad_init(&one);
    ub *Z = calloc(n * n + 1, sizeof *Z);
    if (!Z) rc = EXACTREF_NOMEM;
    if (!rc) rc = imat_init(&IT, n, n, 4, P);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++)
            for (int q = 0; !rc && q < P; q++) {
                if (x->unit && i == j) {
                    rc = q == 0 ? imat_set(&IT, 0, i, i, &one, NULL) : 0;
                    continue;
                }
                if (!(rc = read_at(&v, x, x->T, x->t_big, m, i, j, n, n, q))) rc = imat_set(&IT, q, i, j, &v.v, NULL);
            }
    if (!rc) rc = imat_tri_inverse(&W, &IT);
    if (!rc) rc = imat_tri_inverse_bound(Z, &ok, &IT, &W, NULL);
    if (!rc && ok) {
        x->Z[m] = Z;
        Z = NULL;
    }
    free(Z);
    imat_free(&IT);
    imat_free(&W);
    dyad_free(&v.v);
    dyad_free(&one);
    return rc;
}

/* The next phase's tile count (0: done): 1 the columns' stage 1; 2 the matrices with two or more open columns (no
   special one); 3 the open columns, by stage 2 where their matrix has Z, then exactly. */
size_t tref_next(tref *x) {
    size_t n = x->n, k = x->k, cols = x->count * k;
    x->listn = 0;
    if (x->phase == 0) {
        x->phase = 1;
        for (size_t t = 0; t < cols; t++) x->list[x->listn++] = t;
        return x->listn;
    }
    if (x->phase == 1) {
        x->phase = 2;
        for (size_t m = 0; m < x->count; m++) {
            size_t open = 0;
            int special = 0;
            for (size_t c = 0; c < k; c++) {
                open += x->open[m * k + c] == 1;
                special |= x->open[m * k + c] == 2;
            }
            if (open >= 2 && !special && n > 0) {
                /* the copy holding this A's Z, once */
                size_t src = x->zsrc[m];
                int listed = 0;
                for (size_t a = 0; a < x->listn && !listed; a++) listed = x->list[a] == src;
                if (!listed) x->list[x->listn++] = src;
            }
        }
        if (x->listn) return x->listn;
    }
    if (x->phase == 2) {
        x->phase = 3;
        for (size_t t = 0; t < cols; t++)
            if (x->open[t]) x->list[x->listn++] = t;
        return x->listn;
    }
    x->phase = 4;
    return 0;
}

/* tile t of the current phase */
int tref_tile(tref *x, size_t t) {
    if (t >= x->listn) return EXACTREF_DOMAIN;
    size_t w = x->list[t];
    if (x->phase == 1) return column_stage(x, w, NULL);
    if (x->phase == 2) return matrix_bound(x, w);
    /* phase 3: stage 2 where the matrix has Z, then exactly */
    int rc = 0;
    const ub *z = x->Z[x->zsrc[w / x->k]];
    if (z && x->open[w] == 1) rc = column_stage(x, w, z);
    if (!rc && x->open[w]) rc = exact_column(x, w);
    return rc;
}

/* ------------------------------------------------------------------ the forward bound (proofs/solve_triangular.md, The tolerance)

   Lemma Fb per column: every output passing the steps' check (Lemma Rc, its any-order form, which also holds every
   normal output) lies within e of the exact x, e the least solution of e = Z (r0 + G (|x| + e)) found as a
   super-solution F(e) <= e (upward rounded), with Z = <T>^-1 >= |T^-1| (Higham, Theorem 8.12) applied by substitution,
   r0 and G the affine bound's constant and coefficients, the inputs' radii included (Results as inputs). Then each
   element's interval x +- e goes through the final rounding (finish.c's final_bounds). */

#define TW 64

void ttol_free(ttol *x) {
    for (size_t m = 0; x->Z && m < x->count; m++) free(x->Z[m]);
    free(x->Z);
    free(x->zsrc);
    free(x->zrev);
    for (size_t i = 0; x->bounds && i < x->n; i++) sum_bounds_free(&x->bounds[i]);
    free(x->bounds);
    free(x->T);
    free(x->B);
    free(x->R);
    free(x->rt);
    free(x->rb);
    free(x->tol);
    free(x->low);
    free(x->high);
    free(x->flags);
    dyad_free(&x->kq);
    dyad_free(&x->rcp);
    dyad_free(&x->eta);
    memset(x, 0, sizeof *x);
}

static unsigned char *tdup(const unsigned char *s, size_t n) {
    if (!s) return NULL;
    unsigned char *d = malloc(n ? n : 1);
    if (d) memcpy(d, s, n);
    return d;
}

int ttol_init(ttol *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, const partfmt *f64,
              const floatfmt *compute, int flush, int rnd, int ovf, const unsigned char *T, int t_big, const unsigned char *B, int b_big,
              const unsigned char *R, int r_big, const unsigned char *rt, int rt_big, const unsigned char *rb, int rb_big) {
    memset(x, 0, sizeof *x);
    dyad_init(&x->kq);
    dyad_init(&x->rcp);
    dyad_init(&x->eta);
    x->count = count, x->n = n, x->k = k, x->parts = parts, x->unit = unit, x->flush = flush, x->rnd = rnd, x->ovf = ovf;
    x->in = *in, x->out = *out, x->f64 = *f64, x->c = *compute;
    x->t_big = t_big, x->b_big = b_big, x->r_big = r_big, x->rt_big = rt_big, x->rb_big = rb_big;
    size_t P = (size_t)parts, isz = part_size(in), osz = part_size(out), fsz = part_size(f64), slots = count * n * k * P;
    x->T = tdup(T, count * n * n * P * isz);
    x->B = tdup(B, count * n * k * P * isz);
    x->R = tdup(R, slots * osz);
    x->rt = tdup(rt, count * n * n * P * fsz);
    x->rb = tdup(rb, slots * fsz);
    x->Z = calloc(count + 1, sizeof *x->Z);
    x->zsrc = malloc((count + 1) * sizeof *x->zsrc);
    x->zrev = calloc(count + 1, 1);
    for (size_t m = 0; x->zsrc && m < count; m++) x->zsrc[m] = m;
    x->tol = calloc(slots ? slots : 1, fsz);
    x->low = calloc(slots ? slots : 1, osz);
    x->high = calloc(slots ? slots : 1, osz);
    x->flags = calloc(slots ? slots : 1, 1);
    x->bounds = calloc(n ? n : 1, sizeof *x->bounds);
    if (!x->T || !x->B || !x->R || (rt && !x->rt) || (rb && !x->rb) || !x->Z || !x->zsrc || !x->zrev || !x->tol || !x->low || !x->high || !x->flags || !x->bounds) {
        ttol_free(x);
        return EXACTREF_NOMEM;
    }
    int rc = 0;
    for (size_t i = 0; !rc && i < n; i++) {
        int64_t terms = (int64_t)(parts == 2 ? 2 * i + 1 : i + 1);
        if ((rc = sum_bounds_init(&x->bounds[i], compute, flush, terms, terms - 1, TERMS_ROUNDED, TW))) x->n = i; /* only those made are freed */
    }
    /* the quotient's part, as the check's: kq and 1 / (1 - kq); eta */
    if (!rc) rc = tcheck_quotient(&x->kq, &x->rcp, &x->eta, compute, flush, parts);
    if (rc) ttol_free(x);
    return rc;
}

/* |v| into r (exact) */
static int absv(dyad *r, const dyad *v) {
    int rc = dyad_copy(r, v);
    r->m.neg = 0;
    return rc;
}

/* Z >= |T^-1| for matrix m from an approximate inverse at one limb (two where one gives q >= 1/2), on interval matrices
   (matrices.c); where neither holds, Z stays NULL and the columns substitute with <T>. A non-finite entry or a zero
   diagonal leaves it NULL too. */
int ttol_matrix(ttol *x, size_t m) {
    size_t n = x->n, P = (size_t)x->parts;
    if (x->Z[m] || !n || x->zsrc[m] != m) return 0;
    value v;
    dyad_init(&v.v);
    dyad one;
    dyad_init(&one);
    ub *Z = calloc(n * n + 1, sizeof *Z);
    int rc = Z ? dyad_set_si(&one, 1, 0) : EXACTREF_NOMEM, ok = 0, usable = 1;
    for (int limbs = 1; !rc && usable && !ok && limbs <= 2; limbs++) {
        imat IT, W;
        imat_clear(&IT);
        imat_clear(&W);
        rc = imat_init(&IT, n, n, limbs, (int)P);
        for (size_t i = 0; !rc && usable && i < n; i++)
            for (size_t j = 0; !rc && usable && j <= i; j++) {
                int zero = 1;
                for (size_t q = 0; !rc && q < P; q++) {
                    if (x->unit && i == j) {
                        rc = q == 0 ? imat_set(&IT, 0, i, i, &one, NULL) : 0;
                        zero = 0;
                        continue;
                    }
                    if ((rc = part_read(&v, &x->in, x->T, ((m * n + i) * n + j) * P + q, x->t_big))) break;
                    if (v.kind != VALUE_FINITE) usable = 0;
                    else if (v.v.m.n) zero = 0;
                    if (!rc && usable) rc = imat_set(&IT, (int)q, i, j, &v.v, NULL);
                }
                if (i == j && zero) usable = 0;
            }
        if (!rc && usable) rc = imat_tri_inverse(&W, &IT);
        if (!rc && usable) rc = imat_tri_inverse_bound(Z, &ok, &IT, &W, NULL);
        imat_free(&IT);
        imat_free(&W);
    }
    if (!rc && ok) {
        x->Z[m] = Z;
        Z = NULL;
    }
    free(Z);
    dyad_free(&v.v);
    dyad_free(&one);
    return rc;
}

/* Z for matrix m (an A's first copy) given from outside: the reference's stage 2, or (rev) the forward bound's Z for T
   given to the reversed adjoint system T2 (Z(T2)[i][j] = Z(T)[n-1-j][n-1-i]: read so, not rearranged) */
int ttol_set_z(ttol *x, size_t m, const unsigned char *z, int rev) {
    size_t nn = x->n * x->n;
    if (x->Z[m]) return 0;
    ub *Z = malloc(nn * sizeof *Z + 1);
    if (!Z) return EXACTREF_NOMEM;
    memcpy(Z, z, nn * sizeof *Z);
    x->Z[m] = Z;
    x->zrev[m] = rev != 0;
    return 0;
}

/* each copy's holder of its A's Z (src[m] <= m, a holder its own) */
static int sources_ok(const int64_t *src, size_t count) {
    for (size_t m = 0; m < count; m++)
        if (src[m] < 0 || (size_t)src[m] > m || src[(size_t)src[m]] != src[m]) return 0;
    return 1;
}

int ttol_sources(ttol *x, const int64_t *src) {
    if (!sources_ok(src, x->count)) return EXACTREF_DOMAIN;
    for (size_t m = 0; m < x->count; m++) x->zsrc[m] = (size_t)src[m];
    return 0;
}

int tref_sources(tref *x, const int64_t *src) {
    if (!sources_ok(src, x->count)) return EXACTREF_DOMAIN;
    for (size_t m = 0; m < x->count; m++) x->zsrc[m] = (size_t)src[m];
    return 0;
}

/* the forward bound's Z for matrix m (its holder's), as computed, or NULL */
const ub *ttol_z(const ttol *x, size_t m) { return m < x->count && x->Z ? x->Z[x->zsrc[m]] : NULL; }

/* the reference's Z for matrix m (its holder's), or NULL */
int tref_z(const tref *x, size_t m, const ub **z) {
    *z = m < x->count && x->Z ? x->Z[x->zsrc[m]] : NULL;
    return 0;
}

/* One column: tile t = m * k + c. */
int ttol_tile(ttol *x, size_t t) {
    size_t n = x->n, k = x->k, m = t / k, c = t % k, P = (size_t)x->parts;
    size_t ts = n * n * P, xs = n * k * P;
    /* per row: |x| (an upper bound from the reference), r0, and the coefficients G as rows of n (|t_ij| terms) */
    dyad *ax = calloc(n ? n : 1, sizeof *ax), *r0 = calloc(n ? n : 1, sizeof *r0), *e = calloc(n ? n : 1, sizeof *e),
         *f = calloc(n ? n : 1, sizeof *f), *at = calloc((n * n) > 0 ? n * n : 1, sizeof *at), *gr = calloc(n ? n : 1, sizeof *gr),
         *dl = calloc(n ? n : 1, sizeof *dl), *ar = calloc((n * n) > 0 ? n * n : 1, sizeof *ar);
    int *dead = calloc(n ? n : 1, sizeof *dead);
    const ub *zm = x->Z ? x->Z[x->zsrc[m]] : NULL; /* the matrix's Z, or NULL: substitution with <T> */
    int zr = zm && x->zrev[x->zsrc[m]];               /* read reversed: Z(T2)[i][j] = Z(T)[n-1-j][n-1-i] */
    dyad *vv = calloc(n ? n : 1, sizeof *vv), *bm = calloc(n ? n : 1, sizeof *bm), *dr = calloc(n ? n : 1, sizeof *dr),
         *dlo = calloc(n ? n : 1, sizeof *dlo);
    for (size_t i = 0; vv && bm && dr && dlo && i < n; i++) {
        dyad_init(&vv[i]);
        dyad_init(&bm[i]);
        dyad_init(&dr[i]);
        dyad_init(&dlo[i]);
    }
    dyad t1, t2, one, grow, v, xe;
    dyad_init(&xe);
    dyad_init(&t1);
    dyad_init(&t2);
    dyad_init(&one);
    dyad_init(&grow);
    dyad_init(&v);
    value tv, rv;
    dyad_init(&tv.v);
    dyad_init(&rv.v);
    int rc = (!ax || !r0 || !e || !f || !at || !ar || !gr || !dl || !dead || !vv || !bm || !dr || !dlo) ? EXACTREF_NOMEM : 0;
    /* a complex residual's modulus takes both parts' errors: the constants and the quotient's part twice, and the
       errors e (moduli) at most twice in the 1-norm magnitudes the products use */
    int64_t two = P == 2 ? 2 : 1;
    for (size_t i = 0; !rc && i < n; i++) {
        dyad_init(&ax[i]);
        dyad_init(&r0[i]);
        dyad_init(&e[i]);
        dyad_init(&f[i]);
        dyad_init(&gr[i]);
        dyad_init(&dl[i]);
    }
    for (size_t i = 0; at && ar && i < n * n; i++) {
        dyad_init(&at[i]);
        dyad_init(&ar[i]);
    }
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    int64_t po = x->out.f.man_bits + 1;
    /* |x_i| <= |ref_i| (1 + 2**(1 - p_O)) + 2**(emin_O - p_O + 1), the reference one rounding from x */
    for (size_t i = 0; !rc && i < n; i++) {
        int any = 0;
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = part_read(&rv, &x->out, x->R, ((m * n + i) * k + c) * P + (size_t)p, x->r_big))) break;
            if (rv.kind != VALUE_FINITE) {
                dead[i] = 1;
                continue;
            }
            if ((rc = absv(&t1, &rv.v)) || (rc = dyad_set_si(&t2, 1, 1 - po)) || (rc = dyad_add(&t2, &one, &t2, TW, 1)) ||
                (rc = dyad_mul(&t1, &t1, &t2, TW, 1)) || (rc = dyad_set_si(&t2, 1, x->out.f.emin - po + 1)) || (rc = dyad_add(&t1, &t1, &t2, TW, 1)))
                break;
            rc = any ? dyad_add(&ax[i], &ax[i], &t1, TW, 1) : dyad_copy(&ax[i], &t1);
            any = 1;
        }
    }
    /* the matrix's magnitudes |t_ij| (+ radius) and radii rho_ij, a row dead from a non-finite entry or a diagonal
       whose range holds zero on */
    for (size_t i = 0; !rc && i < n; i++) {
        for (size_t j = 0; !rc && j <= i; j++) {
            dyad *a = &at[i * n + j];
            if ((rc = dyad_set_si(a, 0, 0))) break;
            if (x->unit && j == i) {
                rc = dyad_set_si(a, 1, 0);
                continue;
            }
            for (int p = 0; !rc && p < (int)P; p++) {
                if ((rc = part_read(&tv, &x->in, x->T, m * ts + (i * n + j) * P + (size_t)p, x->t_big))) break;
                if (tv.kind != VALUE_FINITE) {
                    dead[i] = 1;
                    continue;
                }
                if ((rc = absv(&t1, &tv.v)) || (rc = dyad_add(a, a, &t1, TW, 1))) break;
                if (x->rt) {
                    if ((rc = part_read(&rv, &x->f64, x->rt, m * ts + (i * n + j) * P + (size_t)p, x->rt_big))) break;
                    if (rv.kind != VALUE_FINITE) dead[i] = 1;
                    else if (!(rc = dyad_add(a, a, &rv.v, TW, 1))) rc = dyad_add(&ar[i * n + j], &ar[i * n + j], &rv.v, TW, 1);
                    if (!rc && j == i && rv.kind == VALUE_FINITE) rc = dyad_add(&dr[i], &dr[i], &rv.v, TW, 1);
                }
            }
        }
        /* the diagonal's magnitude from below, for Z: |t_ii| itself, or the larger part's for a complex one */
        if (!rc && x->unit) rc = dyad_set_si(&dl[i], 1, 0);
        for (int p = 0; !rc && !x->unit && p < (int)P; p++) {
            if ((rc = part_read(&tv, &x->in, x->T, m * ts + (i * n + i) * P + (size_t)p, x->t_big))) break;
            if (tv.kind == VALUE_FINITE && !(rc = absv(&t1, &tv.v)) && dyad_cmp(&t1, &dl[i]) > 0) rc = dyad_copy(&dl[i], &t1);
        }
        if (!rc && !x->unit && !dl[i].m.n) dead[i] = 1;
        /* |t_ii| from below with its radius: dl - rho_d */
        if (!rc && !x->unit) rc = sub_dir(&dlo[i], &dl[i], &dr[i], TW, 0);
        if (!rc && !x->unit && dyad_sign(&dlo[i]) <= 0) dead[i] = 1;
        /* a complex divisor below the textbook formula's cutoff (or not bounded away from 0) gives no bound (Lemma
           Rq), judged from below */
        if (!rc && P == 2 && !x->unit && !dead[i]) {
            dyad h, z;
            dyad_init(&h);
            dyad_init(&z);
            int fq = 0;
            if (!(rc = dyad_set_si(&z, 0, 0))) rc = quotient_absolute(&h, &fq, &dlo[i], &at[i * n + i], &z, &z, &x->eta, &x->c);
            if (!rc && fq) dead[i] = 1;
            dyad_free(&h);
            dyad_free(&z);
        }
        /* |b_i| (with b's radius) for the quotient's absolute part */
        for (int p = 0; !rc && P == 2 && p < (int)P; p++) {
            if ((rc = part_read(&tv, &x->in, x->B, m * xs + (i * k + c) * P + (size_t)p, x->b_big))) break;
            if (tv.kind == VALUE_FINITE && !(rc = absv(&t1, &tv.v))) rc = dyad_add(&bm[i], &bm[i], &t1, TW, 1);
            if (!rc && x->rb) {
                if ((rc = part_read(&rv, &x->f64, x->rb, m * xs + (i * k + c) * P + (size_t)p, x->rb_big))) break;
                if (rv.kind == VALUE_FINITE) rc = dyad_add(&bm[i], &bm[i], &rv.v, TW, 1);
            }
        }
    }
    /* r0_i and the growth gamma_i: Lemma A's form gamma mass + constant, with the start's radius, the quotient's eta
       part (1 + kq) |t_ii| eta / (1 - kq) */
    for (size_t i = 0; !rc && i < n; i++) {
        const sum_units *u = &x->bounds[i].units[0];
        if (!u->bounded) dead[i] = 1;
        if (dead[i]) continue;
        if ((rc = dyad_set_si(&r0[i], 0, 0))) break;
        for (int p = 0; !rc && p < (int)P; p++) {
            if ((rc = part_read(&tv, &x->in, x->B, m * xs + (i * k + c) * P + (size_t)p, x->b_big))) break;
            if (tv.kind != VALUE_FINITE) {
                dead[i] = 1;
                break;
            }
            if ((rc = absv(&t1, &tv.v))) break;
            if (x->rb) {
                if ((rc = part_read(&rv, &x->f64, x->rb, m * xs + (i * k + c) * P + (size_t)p, x->rb_big))) break;
                if (rv.kind != VALUE_FINITE) {
                    dead[i] = 1;
                    break;
                }
                /* the start's radius once on its own (b' - b) and once in the mass */
                if ((rc = dyad_add(&t1, &t1, &rv.v, TW, 1)) || (rc = dyad_add(&r0[i], &r0[i], &rv.v, TW, 1))) break;
            }
            if ((rc = dyad_mul(&t1, &t1, &u->gamma, TW, 1)) || (rc = dyad_add(&r0[i], &r0[i], &t1, TW, 1))) break;
        }
        if (rc || dead[i]) continue;
        if ((rc = dyad_times(&t1, &u->constant, two, TW)) || (rc = dyad_add(&r0[i], &r0[i], &t1, TW, 1)) || (rc = dyad_copy(&gr[i], &u->gamma))) break;
        if (!x->unit && !(rc = dyad_add(&t1, &one, &x->kq, TW, 1)) && !(rc = dyad_mul(&t1, &t1, &at[i * n + i], TW, 1)) &&
            !(rc = dyad_mul(&t1, &t1, &x->eta, TW, 1)) && !(rc = dyad_mul(&t1, &t1, &x->rcp, TW, 1)) && !(rc = dyad_times(&t1, &t1, two, TW)))
            rc = dyad_add(&r0[i], &r0[i], &t1, TW, 1);
        /* with flush, the moved magnitudes: a factor of the solution read as zero moves |t_ij| 2**emin at most, the start
           b_i its own magnitude where it is below the threshold; an entry of T below it moves |t_ij| |x'_j|, which G
           takes (flushed below) */
        if (!rc && x->flush) {
            if ((rc = dyad_set_si(&t2, 1, x->c.emin))) break;
            for (size_t j = 0; !rc && j < i; j++)
                if (at[i * n + j].m.n && !(rc = dyad_mul(&t1, &at[i * n + j], &t2, TW, 1))) rc = dyad_add(&r0[i], &r0[i], &t1, TW, 1);
            for (int p = 0; !rc && p < (int)P; p++) {
                if ((rc = part_read(&tv, &x->in, x->B, m * xs + (i * k + c) * P + (size_t)p, x->b_big))) break;
                if (tv.kind == VALUE_FINITE && tv.v.m.n && tv.v.e + big_bits(&tv.v.m) <= x->c.emin && !(rc = absv(&t1, &tv.v)))
                    rc = dyad_add(&r0[i], &r0[i], &t1, TW, 1);
            }
        }
    }
    /* a dead row kills every later row it reaches: here, every later row */
    for (size_t i = 1; i < n; i++)
        if (dead[i - 1]) dead[i] = 1;
    /* F(e) = Z (r0 + G (|x| + e)), with G_ij = gamma_i (|t_ij| + rho_ij) + rho_ij (the radius in the mass and once on
       its own, the matrix's own deviation) and G_ii = kq (|t_ii| + rho_ii) / (1 - kq) + rho_ii; Z applied by
       substitution with <T> */
    int ok = 0;
    for (int round = 0; !rc && round < 80 && !ok; round++) {
        /* candidate: e (1 + 2**-8) + 2**(emin - p) after the first rounds */
        for (size_t i = 0; !rc && i < n; i++) {
            if (dead[i]) continue;
            if (round) {
                if ((rc = dyad_set_si(&t1, 257, -8)) || (rc = dyad_mul(&e[i], &e[i], &t1, TW, 1)) || (rc = dyad_add(&e[i], &e[i], &x->eta, TW, 1))) break;
            }
        }
        int le = 1;
        for (size_t i = 0; !rc && i < n; i++) {
            if (dead[i]) continue;
            /* v = r0_i + sum_{j<i} (gamma_i (|t_ij| + rho_ij) + rho_ij) (|x_j| + e_j)
                   + (kq (|t_ii| + rho_ii) / (1 - kq) + rho_ii) (|x_i| + e_i) */
            if ((rc = dyad_copy(&v, &r0[i]))) break;
            for (size_t j = 0; !rc && j < i; j++) {
                if (!at[i * n + j].m.n) continue;
                if ((rc = dyad_times(&xe, &e[j], two, TW)) || (rc = dyad_add(&xe, &ax[j], &xe, TW, 1)) || (rc = dyad_mul(&t1, &xe, &at[i * n + j], TW, 1)))
                    break;
                /* the entry's own deviation: rho_ij |x'_j| */
                if (ar[i * n + j].m.n && ((rc = dyad_mul(&t2, &xe, &ar[i * n + j], TW, 1)) || (rc = dyad_add(&v, &v, &t2, TW, 1)))) break;
                /* gamma_i, or gamma_i + 1 for an entry a flush may read as zero (its whole term moves) */
                int flushed = x->flush && at[i * n + j].e + big_bits(&at[i * n + j].m) <= x->c.emin;
                if (flushed) rc = dyad_add(&t2, &gr[i], &one, TW, 1);
                if (!rc) rc = dyad_mul(&t1, &t1, flushed ? &t2 : &gr[i], TW, 1);
                if (!rc) rc = dyad_add(&v, &v, &t1, TW, 1);
            }
            if (!rc && !x->unit && !(rc = dyad_times(&t1, &e[i], two, TW)) && !(rc = dyad_add(&t1, &ax[i], &t1, TW, 1)) &&
                !(rc = dyad_mul(&t1, &t1, &at[i * n + i], TW, 1)) && !(rc = dyad_mul(&t1, &t1, &x->kq, TW, 1)) && !(rc = dyad_mul(&t1, &t1, &x->rcp, TW, 1)) &&
                !(rc = dyad_times(&t1, &t1, two, TW)))
                rc = dyad_add(&v, &v, &t1, TW, 1);
            /* the diagonal's own deviation: rho_ii |y| */
            if (!rc && !x->unit && dr[i].m.n && !(rc = dyad_times(&t1, &e[i], two, TW)) && !(rc = dyad_add(&t1, &ax[i], &t1, TW, 1)) &&
                !(rc = dyad_mul(&t1, &t1, &dr[i], TW, 1)))
                rc = dyad_add(&v, &v, &t1, TW, 1);
            if (!rc && P == 2 && !x->unit) {
                /* below the normal range: the complex quotient's absolute part (Lemma Rq), |s'| <= 2 (|b_i| +
                   sum |t_ij| (|x_j| + e_j)), |y| <= |x_i| + e_i, both in the 1-norm magnitudes */
                dyad as, ay, h;
                dyad_init(&as);
                dyad_init(&ay);
                dyad_init(&h);
                int fq = 0;
                rc = dyad_copy(&as, &bm[i]);
                for (size_t j = 0; !rc && j < i; j++) {
                    if (!at[i * n + j].m.n) continue;
                    if (!(rc = dyad_times(&t1, &e[j], two, TW)) && !(rc = dyad_add(&t1, &ax[j], &t1, TW, 1)) && !(rc = dyad_mul(&t1, &t1, &at[i * n + j], TW, 1)))
                        rc = dyad_add(&as, &as, &t1, TW, 1);
                }
                if (!rc) rc = dyad_times(&as, &as, 2, TW);
                if (!rc && !(rc = dyad_times(&ay, &e[i], two, TW))) rc = dyad_add(&ay, &ax[i], &ay, TW, 1);
                if (!rc) rc = quotient_absolute(&h, &fq, &dlo[i], &at[i * n + i], &as, &ay, &x->eta, &x->c);
                if (!rc && !fq) rc = dyad_add(&v, &v, &h, TW, 1);
                dyad_free(&as);
                dyad_free(&ay);
                dyad_free(&h);
            }
            if (zm) {
                /* f = Z v (Z's lower triangle), once every row's v is known */
                if (!rc) rc = dyad_copy(&vv[i], &v);
                continue;
            }
            /* f_i = (v + sum_{j<i} |t_ij| f_j) / |t_ii| */
            for (size_t j = 0; !rc && j < i; j++) {
                if (!at[i * n + j].m.n) continue;
                if ((rc = dyad_mul(&t1, &at[i * n + j], &f[j], TW, 1))) break;
                rc = dyad_add(&v, &v, &t1, TW, 1);
            }
            if (!rc) rc = x->unit ? dyad_copy(&f[i], &v) : dyad_div(&f[i], &v, &dl[i], TW, 1);
            if (!rc && round && dyad_cmp(&f[i], &e[i]) > 0) le = 0;
        }
        for (size_t i = 0; !rc && zm && i < n; i++) {
            if (dead[i]) continue;
            if ((rc = dyad_set_si(&f[i], 0, 0))) break;
            for (size_t j = 0; !rc && j <= i; j++) {
                const ub zij = zr ? zm[(n - 1 - j) * n + (n - 1 - i)] : zm[i * n + j];
                if (!zij.m || !vv[j].m.n) continue;
                if (!(rc = ub_to_dyad(&t1, zij)) && !(rc = dyad_mul(&t1, &t1, &vv[j], TW, 1))) rc = dyad_add(&f[i], &f[i], &t1, TW, 1);
            }
            if (!rc && round && dyad_cmp(&f[i], &e[i]) > 0) le = 0;
        }
        if (rc) break;
        if (round && le) {
            ok = 1;
            break;
        }
        for (size_t i = 0; !rc && i < n; i++)
            if (!dead[i]) rc = dyad_copy(&e[i], &f[i]);
        /* far past any finite format: no bound */
        for (size_t i = 0; !rc && i < n; i++)
            if (!dead[i] && e[i].m.n && e[i].e + big_bits(&e[i].m) > (int64_t)1 << 20) dead[i] = 1;
    }
    /* each element: [ref - ulp - e, ref + ulp + e] through the final rounding */
    bigint tol, low, high, ref;
    big_init(&tol);
    big_init(&low);
    big_init(&high);
    big_init(&ref);
    dyad lo, hi, w;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&w);
    size_t fsz = part_size(&x->f64), osz = part_size(&x->out);
    for (size_t i = 0; !rc && i < n; i++) {
        for (int p = 0; !rc && p < (int)P; p++) {
            size_t slot = ((m * n + i) * k + c) * P + (size_t)p;
            if ((rc = bytes_load(&ref, x->R + slot * osz, osz, x->r_big))) break;
            int flags = 0, possible = (!ok || dead[i]) ? FLAG_ANY : 0;
            if (!possible) {
                if ((rc = part_read(&rv, &x->out, x->R, slot, x->r_big))) break;
                /* w = ulp bound of the reference's one rounding + e_i */
                if ((rc = absv(&t1, &rv.v)) || (rc = dyad_set_si(&t2, 1, 1 - po)) || (rc = dyad_mul(&w, &t1, &t2, TW, 1)) ||
                    (rc = dyad_set_si(&t2, 1, x->out.f.emin - po + 1)) || (rc = dyad_add(&w, &w, &t2, TW, 1)) || (rc = dyad_add(&w, &w, &e[i], TW, 1)))
                    break;
                if ((rc = sub_dir(&lo, &rv.v, &w, TW, 0)) || (rc = dyad_add(&hi, &rv.v, &w, TW, 1))) break;
            } else if ((rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0))) {
                break;
            }
            rc = final_bounds(&tol, &low, &high, &flags, &x->out.f, &x->f64.f, x->rnd, x->ovf, x->flush, x->c.emin, &lo, &hi, &ref, TW, possible);
            if (rc) break;
            bytes_store(x->tol + slot * fsz, fsz, &tol);
            bytes_store(x->low + slot * osz, osz, &low);
            bytes_store(x->high + slot * osz, osz, &high);
            x->flags[slot] = (unsigned char)flags;
        }
    }
    big_free(&tol);
    big_free(&low);
    big_free(&high);
    big_free(&ref);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&w);
    for (size_t i = 0; ax && i < n; i++) {
        dyad_free(&ax[i]);
        dyad_free(&r0[i]);
        dyad_free(&e[i]);
        dyad_free(&f[i]);
        dyad_free(&gr[i]);
        dyad_free(&dl[i]);
    }
    for (size_t i = 0; at && ar && i < n * n; i++) {
        dyad_free(&at[i]);
        dyad_free(&ar[i]);
    }
    free(ar);
    free(ax);
    free(r0);
    free(e);
    free(f);
    free(gr);
    free(dl);
    free(at);
    for (size_t a = 0; vv && bm && dr && dlo && a < n; a++) {
        dyad_free(&vv[a]);
        dyad_free(&bm[a]);
        dyad_free(&dr[a]);
        dyad_free(&dlo[a]);
    }
    free(vv);
    free(bm);
    free(dr);
    free(dlo);
    free(dead);
    dyad_free(&t1);
    dyad_free(&t2);
    dyad_free(&one);
    dyad_free(&grow);
    dyad_free(&v);
    dyad_free(&xe);
    dyad_free(&tv.v);
    dyad_free(&rv.v);
    return rc;
}

/* ------------------------------------------------------------------ one sequence, emulated (normal(), substitution)

   Index order from b_i, each product rounded then added or fused into the addition, then the quotient by division or
   by the product with the rounded reciprocal, every step in the compute format by IEEE 754 (emulate.c), the result
   rounded to the output. A complex quotient by divide's Smith's method (proofs/divide.md); a complex reciprocal is
   Smith's 1 / t, then the product's two real products per part, rounded or fused. */

void temu_free(temu *x) {
    free(x->T);
    free(x->B);
    free(x->enc);
    memset(x, 0, sizeof *x);
}

int temu_init(temu *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, const floatfmt *compute, int flush,
              int fma, int reciprocal, int rnd, int ovf, const unsigned char *T, int t_big, const unsigned char *B, int b_big) {
    memset(x, 0, sizeof *x);
    x->count = count, x->n = n, x->k = k, x->parts = parts, x->unit = unit, x->fma = fma, x->reciprocal = reciprocal, x->rnd = rnd, x->ovf = ovf;
    x->in = *in, x->out = *out, x->cf = *compute, x->t_big = t_big, x->b_big = b_big;
    x->size = part_size(out);
    size_t P = (size_t)parts;
    x->T = tdup(T, count * n * n * P * part_size(in));
    x->B = tdup(B, count * n * k * P * part_size(in));
    x->enc = calloc((count * n * k * P) > 0 ? count * n * k * P : 1, x->size);
    if (!x->T || !x->B || !x->enc) {
        temu_free(x);
        return EXACTREF_NOMEM;
    }
    int rc = femu_set(&x->fe, compute, ROUND_NEAREST_EVEN, flush ? FEMU_FLUSH_ARM : 0);
    if (rc) temu_free(x);
    return rc;
}

/* r = v rounded to the compute format (an input's value held there); with flush, a value below 2**read_emin is read as
   a zero of its sign (the compute format's emin, or for the normal answer R1's threshold, part_flush_emin) */
void fv_of(fvalue *r, const femu *fe, const value *v, int64_t read_emin) {
    if (v->kind != VALUE_FINITE) {
        femu_read(r, fe, v->kind, v->neg, 0, 0, fe->emin);
        return;
    }
    uint64_t sig = v->v.m.n ? v->v.m.w[0] : 0;
    if (fe->flush && sig && flush_below(v->v.e + word_bits(sig) - 1, read_emin)) {
        femu_read(r, fe, VALUE_FINITE, v->neg, 0, 0, fe->emin);
        return;
    }
    femu_round(r, fe, v->neg, 0, sig, v->v.e, 0);
}

static fvalue fv_neg(fvalue v) {
    v.neg = !v.neg;
    return v;
}

static int fv_dyad(dyad *r, const fvalue *v) {
    int rc = big_set_word(&r->m, v->sig, v->neg && v->sig);
    r->e = v->sig ? v->e : 0;
    return rc;
}

/* r = a / b in the compute format f, by IEEE 754 (correctly rounded) */
int fv_div(fvalue *r, const femu *fe, const floatfmt *f, const fvalue *a, const fvalue *b) {
    int neg = a->neg != b->neg;
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN) {
        femu_read(r, fe, VALUE_NAN, 0, 0, 0, fe->emin);
        return 0;
    }
    int ainf = a->kind == VALUE_INFINITE, binf = b->kind == VALUE_INFINITE, azero = !ainf && !a->sig, bzero = !binf && !b->sig;
    if ((ainf && binf) || (azero && bzero)) {
        femu_read(r, fe, VALUE_NAN, 0, 0, 0, fe->emin);
        return 0;
    }
    if (ainf || bzero) {
        femu_read(r, fe, VALUE_INFINITE, neg, 0, 0, fe->emin);
        return 0;
    }
    if (binf || azero) {
        femu_read(r, fe, VALUE_FINITE, neg, 0, 0, fe->emin);
        return 0;
    }
    bigint num, den, bits, sig;
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    big_init(&sig);
    int64_t s = a->e - b->e;
    int rc = big_set_word(&num, a->sig, 0);
    if (!rc) rc = big_set_word(&den, b->sig, 0);
    if (!rc) rc = s >= 0 ? big_shl(&num, &num, s) : big_shl(&den, &den, -s);
    if (!rc) rc = floatfmt_encode_ratio(&bits, f, neg, &num, &den, fe->rnd, OVERFLOW_IEEE);
    int kind, n2;
    int64_t e;
    if (!rc) rc = floatfmt_decode(&kind, &n2, &sig, &e, f, &bits);
    if (!rc) {
        femu_read(r, fe, kind, n2, sig.n ? sig.w[0] : 0, e, fe->emin);
        /* a flush makes a quotient whose exact value is below 2**emin a zero */
        if (fe->flush && kind == VALUE_FINITE && r->sig && flush_below(e + word_bits(r->sig) - 1, fe->emin)) r->sig = 0, r->e = 0;
    }
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    big_free(&sig);
    return rc;
}

/* s -= a * b, rounded (the product first, or fused) */
void fv_sub_prod(fvalue *s, const femu *fe, const fvalue *a, const fvalue *b, int fma) {
    fvalue na = fv_neg(*a), p;
    if (fma) {
        femu_fma(s, fe, &na, b, s);
        return;
    }
    femu_mul(&p, fe, &na, b);
    femu_add(s, fe, s, &p);
}

/* s += a * b, rounded */
void fv_add_prod(fvalue *s, const femu *fe, const fvalue *a, const fvalue *b, int fma) {
    fvalue p;
    if (fma) {
        femu_fma(s, fe, a, b, s);
        return;
    }
    femu_mul(&p, fe, a, b);
    femu_add(s, fe, s, &p);
}

static int fv_mag_ge(const fvalue *a, const fvalue *b) {
    if (a->kind != VALUE_FINITE || b->kind != VALUE_FINITE) return a->kind != VALUE_FINITE;
    if (!b->sig) return 1;
    if (!a->sig) return 0;
    int64_t ta = a->e + word_bits(a->sig), tb = b->e + word_bits(b->sig);
    if (ta != tb) return ta > tb;
    int sh = word_bits(a->sig) - word_bits(b->sig);
    uint64_t x = a->sig, y = b->sig;
    if (sh > 0) y <<= sh;
    else x <<= -sh;
    return x >= y;
}

/* (qr, qi) = (a + b i) / (c + d i) by Smith's method, products rounded on their own (divide.md, A complex quotient) */
static int fv_smith(fvalue *qr, fvalue *qi, const femu *fe, const floatfmt *f, const fvalue *a, const fvalue *b, const fvalue *c, const fvalue *d) {
    int big_c = fv_mag_ge(c, d);
    const fvalue *P = big_c ? c : d, *Q = big_c ? d : c; /* |P| >= |Q| */
    fvalue R, D, S, N, M, t, one;
    femu_read(&one, fe, VALUE_FINITE, 0, 1, 0, fe->emin);
    int rc = fv_div(&R, fe, f, Q, P);
    if (rc) return rc;
    /* D = P + Q R */
    D = *P;
    fv_add_prod(&D, fe, Q, &R, 0);
    if ((rc = fv_div(&S, fe, f, &one, &D))) return rc;
    if (big_c) {
        /* N = a + b R, M = b - a R */
        N = *a;
        fv_add_prod(&N, fe, b, &R, 0);
        M = *b;
        fv_sub_prod(&M, fe, a, &R, 0);
    } else {
        /* N = a R + b, M = b R - a */
        femu_mul(&t, fe, a, &R);
        femu_add(&N, fe, &t, b);
        femu_mul(&t, fe, b, &R);
        fvalue na = fv_neg(*a);
        femu_add(&M, fe, &t, &na);
    }
    femu_mul(qr, fe, &N, &S);
    femu_mul(qi, fe, &M, &S);
    return 0;
}

/* One column: tile t = m * k + c. */
int temu_tile(temu *x, size_t t) {
    size_t n = x->n, k = x->k, m = t / k, c = t % k, P = (size_t)x->parts;
    size_t ts = n * n * P, xs = n * k * P;
    const femu *fe = &x->fe;
    fvalue *y = calloc((n * P) > 0 ? n * P : 1, sizeof *y);
    value v;
    dyad_init(&v.v);
    bigint bits, sig;
    big_init(&bits);
    big_init(&sig);
    dyad dv;
    dyad_init(&dv);
    int rc = y ? 0 : EXACTREF_NOMEM;
    const int64_t read_emin = x->normal ? part_flush_emin(&x->in, fe->emin) : fe->emin; /* R1's read threshold */
    for (size_t i = 0; !rc && i < n; i++) {
        fvalue s[2], tv[2], d[2];
        for (int p = 0; !rc && p < (int)P; p++) {
            if (!(rc = part_read(&v, &x->in, x->B, m * xs + (i * k + c) * P + (size_t)p, x->b_big))) fv_of(&s[p], fe, &v, read_emin);
        }
        for (size_t j = 0; !rc && j < i; j++) {
            for (int p = 0; !rc && p < (int)P; p++)
                if (!(rc = part_read(&v, &x->in, x->T, m * ts + (i * n + j) * P + (size_t)p, x->t_big))) fv_of(&tv[p], fe, &v, read_emin);
            if (rc) break;
            if (P == 1) {
                fv_sub_prod(&s[0], fe, &tv[0], &y[j], x->fma);
            } else {
                /* Re -= tr xr, Re += ti xi; Im -= tr xi, Im -= ti xr */
                const fvalue *xr = &y[j * 2], *xi = &y[j * 2 + 1];
                fv_sub_prod(&s[0], fe, &tv[0], xr, x->fma);
                fv_add_prod(&s[0], fe, &tv[1], xi, x->fma);
                fv_sub_prod(&s[1], fe, &tv[0], xi, x->fma);
                fv_sub_prod(&s[1], fe, &tv[1], xr, x->fma);
            }
        }
        if (rc) break;
        if (x->unit) {
            for (int p = 0; p < (int)P; p++) y[i * P + (size_t)p] = s[p];
            continue;
        }
        for (int p = 0; !rc && p < (int)P; p++)
            if (!(rc = part_read(&v, &x->in, x->T, m * ts + (i * n + i) * P + (size_t)p, x->t_big))) fv_of(&d[p], fe, &v, read_emin);
        if (rc) break;
        if (P == 1) {
            if (x->reciprocal) {
                fvalue one, w;
                femu_read(&one, fe, VALUE_FINITE, 0, 1, 0, fe->emin);
                if (!(rc = fv_div(&w, fe, &x->cf, &one, &d[0]))) femu_mul(&y[i], fe, &s[0], &w);
            } else {
                rc = fv_div(&y[i], fe, &x->cf, &s[0], &d[0]);
            }
        } else if (x->reciprocal) {
            fvalue one, zero, wr, wi, t2;
            femu_read(&one, fe, VALUE_FINITE, 0, 1, 0, fe->emin);
            femu_read(&zero, fe, VALUE_FINITE, 0, 0, 0, fe->emin);
            if (!(rc = fv_smith(&wr, &wi, fe, &x->cf, &one, &zero, &d[0], &d[1]))) {
                /* Re = sr wr - si wi, Im = sr wi + si wr */
                femu_mul(&t2, fe, &s[1], &wi);
                t2 = fv_neg(t2);
                y[i * 2] = t2;
                fv_add_prod(&y[i * 2], fe, &s[0], &wr, x->fma);
                femu_mul(&t2, fe, &s[1], &wr);
                y[i * 2 + 1] = t2;
                fv_add_prod(&y[i * 2 + 1], fe, &s[0], &wi, x->fma);
            }
        } else {
            rc = fv_smith(&y[i * 2], &y[i * 2 + 1], fe, &x->cf, &s[0], &s[1], &d[0], &d[1]);
        }
    }
    /* each element rounded to the output (the normal answer's last rounding flushed by R2) */
    for (size_t i = 0; !rc && i < n; i++)
        for (int p = 0; !rc && p < (int)P; p++) {
            fvalue w = y[i * P + (size_t)p];
            if (x->normal) femu_flush(&w, fe, flush_emin(&x->out.f, fe->emin));
            if (!(rc = big_set_word(&sig, w.kind == VALUE_FINITE ? w.sig : 0, 0)))
                rc = floatfmt_encode(&bits, &x->out.f, w.kind, w.neg, &sig, w.kind == VALUE_FINITE ? w.e : 0, x->rnd, x->ovf);
            if (!rc) bytes_store(x->enc + (((m * n + i) * k + c) * P + (size_t)p) * x->size, x->size, &bits);
        }
    free(y);
    dyad_free(&v.v);
    dyad_free(&dv);
    big_free(&bits);
    big_free(&sig);
    (void)fv_dyad;
    return rc;
}

/* ------------------------------------------------------------------ the backward's reference (proofs/solve_triangular.md, The backward)

   Per batch, in the kernel's lower, left orientation: x = T^-1 b and y = grad_B = T^-H g exactly, both over the one
   common denominator D of the diagonal (complex: of its squared magnitudes, the quotients taken by the conjugates);
   grad_B rounded from its fractions; grad_A[i, j] = -sum_c y[i, c] conj(x[j, c]) (i >= j; i > j with a unit diagonal)
   decided from 192-bit enclosures of y and x, its exact fraction taken where the enclosure leaves the rounding open or
   holds a value of 128 bits (which may be the value itself, whose entry is then exact). Non-finite inputs and a zero
   diagonal follow the forward's per-element rule (subst_core), on A and B for x and on A^H and g for y. */

#define BW 192

void tback_free(tback *x) {
    size_t slots = x->count * x->n * x->k * (size_t)x->parts;
    for (size_t a = 0; x->kl && x->kh && a < slots; a++) dyad_free(&x->kl[a]), dyad_free(&x->kh[a]);
    free(x->kl);
    free(x->kh);
    free(x->ks);
    free(x->cp);
    free(x->enc_s);
    free(x->ent_s);
    free(x->T);
    free(x->B);
    free(x->G);
    free(x->enc_b);
    free(x->enc_a);
    free(x->ent_b);
    free(x->ent_a);
    memset(x, 0, sizeof *x);
}

int tback_init(tback *x, size_t count, size_t n, size_t k, int parts, int unit, const partfmt *in, const partfmt *out, int rnd, int ovf,
               const unsigned char *T, int t_big, const unsigned char *B, int b_big, const unsigned char *G, int g_big, int keep) {
    memset(x, 0, sizeof *x);
    x->count = count, x->n = n, x->k = k, x->parts = parts, x->unit = unit, x->in = *in, x->out = *out, x->rnd = rnd, x->ovf = ovf;
    x->t_big = t_big, x->b_big = b_big, x->g_big = g_big, x->size = part_size(out);
    size_t P = (size_t)parts, isz = part_size(in);
    x->T = tdup(T, count * n * n * P * isz);
    x->B = tdup(B, count * n * k * P * isz);
    x->G = tdup(G, count * n * k * P * isz);
    size_t nb = count * n * k * P, na = count * n * n * P;
    x->enc_b = calloc(nb ? nb : 1, x->size);
    x->enc_a = calloc(na ? na : 1, x->size);
    x->ent_b = calloc(nb ? nb : 1, sizeof *x->ent_b);
    x->ent_a = calloc(na ? na : 1, sizeof *x->ent_a);
    x->keep = keep;
    if (keep) {
        x->kl = calloc(nb + 1, sizeof *x->kl);
        x->kh = calloc(nb + 1, sizeof *x->kh);
        x->ks = calloc(count * n * k + 1, 1);
        for (size_t a = 0; x->kl && x->kh && a < nb; a++) dyad_init(&x->kl[a]), dyad_init(&x->kh[a]);
    }
    if (!x->T || !x->B || !x->G || !x->enc_b || !x->enc_a || !x->ent_b || !x->ent_a || (keep && (!x->kl || !x->kh || !x->ks))) {
        tback_free(x);
        return EXACTREF_NOMEM;
    }
    return 0;
}

/* lo, hi: an enclosure of N / D at BW bits (D != 0) */
static int quot_ivl(dyad *lo, dyad *hi, const dyad *N, const dyad *D) {
    int rc = dyad_div(lo, N, D, BW, 0);
    return rc ? rc : dyad_div(hi, N, D, BW, 1);
}

/* [lo, hi] += [alo, ahi] * [blo, bhi] (s = +1) or -= (s = -1), outward */
static int ivl_fma(dyad *lo, dyad *hi, const dyad *alo, const dyad *ahi, const dyad *blo, const dyad *bhi, int s, dyad *t) {
    const dyad *as[2] = {alo, ahi}, *bs[2] = {blo, bhi};
    dyad mn, mx;
    dyad_init(&mn);
    dyad_init(&mx);
    int rc = 0, first = 1;
    for (int a = 0; !rc && a < 2; a++)
        for (int b = 0; !rc && b < 2; b++) {
            /* both directions of each corner */
            for (int up = 0; !rc && up < 2; up++) {
                if ((rc = dyad_mul(t, as[a], bs[b], BW, up))) break;
                if (first || dyad_cmp(t, &mn) < 0) rc = dyad_copy(&mn, t);
                if (!rc && (first || dyad_cmp(t, &mx) > 0)) rc = dyad_copy(&mx, t);
                first = 0;
            }
        }
    if (!rc) {
        if (s > 0) {
            if (!(rc = dyad_add(lo, lo, &mn, BW, 0))) rc = dyad_add(hi, hi, &mx, BW, 1);
        } else {
            if (!(rc = sub_dir(lo, lo, &mx, BW, 0))) rc = sub_dir(hi, hi, &mn, BW, 1);
        }
    }
    dyad_free(&mn);
    dyad_free(&mx);
    return rc;
}

/* whether [lo, hi] holds a number of at most 128 significant bits (lo rounded up to 128 bits is at most hi) */
int holds_short(const dyad *lo, const dyad *hi, dyad *t) {
    if (dyad_sign(lo) <= 0 && dyad_sign(hi) >= 0) return 1;
    return !dyad_rnd(t, lo, 128, 1) && dyad_cmp(t, hi) <= 0;
}

typedef struct {
    const tback *x;
    size_t m, c;
    int adj; /* 0: T x = B's column; 1: the reversed adjoint T2 y = g's column reversed */
} tback_ctx;

/* tback's systems for subst_core: T itself, or T2[i][j] = conj(T[n-1-j][n-1-i]) with g's rows reversed */
static int tback_reader(value *v, const void *ctx, int rhs, size_t i, size_t j, int p) {
    const tback_ctx *t = ctx;
    const tback *x = t->x;
    size_t n = x->n, k = x->k, P = (size_t)x->parts, ts = n * n * P, xs = n * k * P;
    if (!t->adj) {
        if (rhs) return part_read(v, &x->in, x->B, t->m * xs + (i * k + t->c) * P + (size_t)p, x->b_big);
        return part_read(v, &x->in, x->T, t->m * ts + (i * n + j) * P + (size_t)p, x->t_big);
    }
    if (rhs) return part_read(v, &x->in, x->G, t->m * xs + ((n - 1 - i) * k + t->c) * P + (size_t)p, x->g_big);
    int rc = part_read(v, &x->in, x->T, t->m * ts + ((n - 1 - j) * n + (n - 1 - i)) * P + (size_t)p, x->t_big);
    if (!rc && p == 1) {
        if (v->kind == VALUE_FINITE) rc = dyad_neg(&v->v, &v->v);
        if (v->kind != VALUE_NAN) v->neg = !v->neg;
    }
    return rc;
}

/* one column of x (adj 0) or y (adj 1, in natural row order) of tile m exactly: N (n P, over D), states, zero signs (n P) */
static int tback_column(const tback *x, size_t m, size_t c, int adj, dyad *N, dyad *D, int *state, int *zsign, dyad *Nc, int *sc, int *zc) {
    size_t n = x->n, P = (size_t)x->parts, dead = n;
    for (size_t a = 0; a < n * P; a++)
        if (dyad_set_si(&Nc[a], 0, 0)) return EXACTREF_NOMEM;
    tback_ctx ctx = {x, m, c, adj};
    int rc = subst_core(tback_reader, &ctx, n, x->parts, x->unit, x->rnd, Nc, D, sc, zc, &dead);
    for (size_t i = 0; !rc && i < n; i++) {
        size_t r = adj ? n - 1 - i : i;
        state[r] = sc[i];
        for (size_t p = 0; !rc && p < P; p++) {
            zsign[r * P + p] = zc[i * P + p];
            rc = dyad_copy(&N[r * P + p], &Nc[i * P + p]);
        }
    }
    return rc;
}

/* an output slot's encoding and entry from a state, an exact zero's sign, or N / D */
static int state_store(unsigned char *enc, entry *e, size_t size, const floatfmt *f, int rnd, int ovf, int state, int zsign, const dyad *N, const dyad *D) {
    bigint bits, num, den, zero;
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    big_init(&zero);
    int rc = 0;
    if (state == T_NAN || state == T_PINF || state == T_NINF) {
        int kind = state == T_NAN ? VALUE_NAN : VALUE_INFINITE, neg = state == T_NINF;
        rc = floatfmt_encode(&bits, f, kind, neg, &zero, 0, rnd, ovf);
        if (!rc) rc = entry_value(e, kind, neg, &zero, 0);
    } else if (!N->m.n) {
        int neg = zsign < 0 ? rnd == ROUND_TOWARD_NEGATIVE : zsign;
        rc = floatfmt_special(&bits, f, ENCODING_ZERO, neg);
        if (!rc) rc = entry_value(e, VALUE_FINITE, 0, &zero, 0);
    } else {
        int neg = (N->m.neg != 0) != (D->m.neg != 0);
        rc = ratio_parts(&num, &den, N, D);
        if (!rc) rc = floatfmt_encode_ratio(&bits, f, neg, &num, &den, rnd, ovf);
        if (!rc) rc = entry_ratio(e, neg, &num, &den);
    }
    if (!rc) bytes_store(enc, size, &bits);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    big_free(&zero);
    return rc;
}

/* One tile m (one A, its copies' columns side by side). Every column is solved exactly by substitution with IEEE
   states (subst_core): x on T and B, y on the reversed adjoint T2 and g, so grad_B follows the forward's per-element
   rule on A^H and g and never reads B. grad_A's element is NaN where a product it sums reads a non-finite y or x. */
int tback_tile(tback *x, size_t m) {
    size_t n = x->n, k = x->k, P = (size_t)x->parts;
    int cplx = P == 2;
    size_t ts = n * n * P, cells = n * k * P, nk = n * k;
    dyad *Nx = calloc(cells ? cells : 1, sizeof *Nx), *Ny = calloc(cells ? cells : 1, sizeof *Ny);
    dyad *xl = calloc(cells ? cells : 1, sizeof *xl), *xh = calloc(cells ? cells : 1, sizeof *xh);
    dyad *yl = calloc(cells ? cells : 1, sizeof *yl), *yh = calloc(cells ? cells : 1, sizeof *yh);
    dyad *Dx = calloc(k ? k : 1, sizeof *Dx), *Dy = calloc(k ? k : 1, sizeof *Dy), *Nc = calloc(n * P + 1, sizeof *Nc), *Ncol = calloc(n * P + 1, sizeof *Ncol);
    int *sx = calloc(nk ? nk : 1, sizeof *sx), *sy = calloc(nk ? nk : 1, sizeof *sy), *zx = calloc(cells ? cells : 1, sizeof *zx),
        *zy = calloc(cells ? cells : 1, sizeof *zy), *sc = calloc(n + 1, sizeof *sc), *zc = calloc(n * P + 1, sizeof *zc), *st = calloc(n + 1, sizeof *st),
        *zs = calloc(n * P + 1, sizeof *zs);
    dyad a1, t, lo, hi, DD;
    dyad *tmp[] = {&a1, &t, &lo, &hi, &DD};
    for (size_t a = 0; a < sizeof tmp / sizeof *tmp; a++) dyad_init(tmp[a]);
    rat rs, rt, rd;
    rat_init(&rs);
    rat_init(&rt);
    rat_init(&rd);
    bigint bits, num, den, zero;
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    big_init(&zero);
    int rc = (!Nx || !Ny || !xl || !xh || !yl || !yh || !Dx || !Dy || !Nc || !Ncol || !sx || !sy || !zx || !zy || !sc || !zc || !st || !zs) ? EXACTREF_NOMEM : 0;
    for (size_t a = 0; !rc && a < cells; a++) {
        dyad_init(&Nx[a]);
        dyad_init(&Ny[a]);
        dyad_init(&xl[a]);
        dyad_init(&xh[a]);
        dyad_init(&yl[a]);
        dyad_init(&yh[a]);
    }
    for (size_t a = 0; Dx && Dy && a < k; a++) dyad_init(&Dx[a]), dyad_init(&Dy[a]);
    for (size_t a = 0; Nc && Ncol && a < n * P; a++) dyad_init(&Nc[a]), dyad_init(&Ncol[a]);
    /* every column of x and y exactly, with its states */
    for (size_t c = 0; !rc && c < k; c++)
        for (int adj = 0; !rc && adj < 2; adj++) {
            if ((rc = tback_column(x, m, c, adj, Ncol, adj ? &Dy[c] : &Dx[c], st, zs, Nc, sc, zc))) break;
            dyad *N = adj ? Ny : Nx;
            int *S = adj ? sy : sx, *Z = adj ? zy : zx;
            for (size_t i = 0; !rc && i < n; i++) {
                S[i * k + c] = st[i];
                for (size_t p = 0; !rc && p < P; p++) {
                    Z[(i * k + c) * P + p] = zs[i * P + p];
                    rc = dyad_copy(&N[(i * k + c) * P + p], &Ncol[i * P + p]);
                }
            }
        }
    /* grad_B from y's states and fractions; the enclosures of x and y at BW bits where finite */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t c = 0; !rc && c < k; c++)
            for (size_t p = 0; !rc && p < P; p++) {
                size_t a = (i * k + c) * P + p, slot = m * cells + a;
                rc = state_store(x->enc_b + slot * x->size, &x->ent_b[slot], x->size, &x->out.f, x->rnd, x->ovf, sy[i * k + c], zy[a], &Ny[a], &Dy[c]);
                if (!rc && sx[i * k + c] == T_FINITE) rc = quot_ivl(&xl[a], &xh[a], &Nx[a], &Dx[c]);
                if (!rc && sy[i * k + c] == T_FINITE) rc = quot_ivl(&yl[a], &yh[a], &Ny[a], &Dy[c]);
                if (!rc && x->keep) {
                    if (!(rc = dyad_copy(&x->kl[slot], &yl[a]))) rc = dyad_copy(&x->kh[slot], &yh[a]);
                    x->ks[m * nk + i * k + c] = (unsigned char)sy[i * k + c];
                }
            }
    /* one denominator for every column's products where they agree (columns that read no special input) */
    int same = 1;
    for (size_t c = 1; c < k; c++)
        if (dyad_cmp(&Dx[c], &Dx[0]) || dyad_cmp(&Dy[c], &Dy[0])) same = 0;
    if (!rc && k) rc = dyad_mul_exact(&DD, &Dy[0], &Dx[0]);
    /* grad_A[i, j] = -sum_c y_ic conj(x_jc) on the triangle */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++) {
            int in_tri = x->unit ? j < i : j <= i, special = 0;
            for (size_t c = 0; in_tri && c < k; c++)
                if (sy[i * k + c] != T_FINITE || sx[j * k + c] != T_FINITE) special = 1;
            for (int p = 0; !rc && p < (int)P; p++) {
                size_t slot = m * ts + (i * n + j) * P + (size_t)p;
                entry *e = &x->ent_a[slot];
                if (special) {
                    if (!(rc = floatfmt_encode(&bits, &x->out.f, VALUE_NAN, 0, &zero, 0, x->rnd, x->ovf))) rc = entry_value(e, VALUE_NAN, 0, &zero, 0);
                    if (!rc) bytes_store(x->enc_a + slot * x->size, x->size, &bits);
                    continue;
                }
                if (!in_tri) {
                    /* off the triangle: an exact +0 */
                    if (!(rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, 0))) rc = entry_value(e, VALUE_FINITE, 0, &zero, 0);
                    if (!rc) bytes_store(x->enc_a + slot * x->size, x->size, &bits);
                    continue;
                }
                /* the enclosure: part p of -sum_c y_ic conj(x_jc); Re = -(yr xr + yi xi), Im = -(yi xr - yr xi) */
                if ((rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0))) break;
                for (size_t c = 0; !rc && c < k; c++) {
                    size_t ya = (i * k + c) * P, xa = (j * k + c) * P;
                    if (!cplx) {
                        rc = ivl_fma(&lo, &hi, &yl[ya], &yh[ya], &xl[xa], &xh[xa], -1, &t);
                    } else if (p == 0) {
                        if (!(rc = ivl_fma(&lo, &hi, &yl[ya], &yh[ya], &xl[xa], &xh[xa], -1, &t))) rc = ivl_fma(&lo, &hi, &yl[ya + 1], &yh[ya + 1], &xl[xa + 1], &xh[xa + 1], -1, &t);
                    } else {
                        if (!(rc = ivl_fma(&lo, &hi, &yl[ya + 1], &yh[ya + 1], &xl[xa], &xh[xa], -1, &t))) rc = ivl_fma(&lo, &hi, &yl[ya], &yh[ya], &xl[xa + 1], &xh[xa + 1], 1, &t);
                    }
                }
                if (rc) break;
                int none = 1;
                if (!holds_short(&lo, &hi, &t) && (rc = interval_rounding(&bits, e, &none, &x->out.f, x->rnd, x->ovf, &lo, &hi))) break;
                if (none && same) {
                    /* exactly: the numerator over Dy Dx */
                    if ((rc = dyad_set_si(&a1, 0, 0))) break;
                    for (size_t c = 0; !rc && c < k; c++) {
                        size_t ya = (i * k + c) * P, xa = (j * k + c) * P;
                        if (!cplx) {
                            if (!(rc = dyad_mul_exact(&t, &Ny[ya], &Nx[xa]))) rc = dyad_add_exact(&a1, &a1, &t);
                        } else {
                            /* part p of y conj(x): Re = yr xr + yi xi, Im = yi xr - yr xi */
                            if (!(rc = dyad_mul_exact(&t, &Ny[ya + (size_t)p], &Nx[xa])) && !(rc = dyad_add_exact(&a1, &a1, &t)) &&
                                !(rc = dyad_mul_exact(&t, &Ny[ya + (size_t)(1 - p)], &Nx[xa + 1]))) {
                                if (p == 1 && (rc = dyad_neg(&t, &t))) break;
                                rc = dyad_add_exact(&a1, &a1, &t);
                            }
                        }
                    }
                    if (!rc) rc = dyad_neg(&a1, &a1);
                    if (!rc) rc = state_store(x->enc_a + slot * x->size, e, x->size, &x->out.f, x->rnd, x->ovf, T_FINITE, -1, &a1, &DD);
                    continue;
                } else if (none) {
                    /* exactly, the columns' denominators differing: a sum of fractions */
                    if ((rc = rat_set_si(&rs, 0))) break;
                    for (size_t c = 0; !rc && c < k; c++) {
                        size_t ya = (i * k + c) * P, xa = (j * k + c) * P;
                        if ((rc = dyad_set_si(&a1, 0, 0))) break;
                        if (!cplx) {
                            rc = dyad_mul_exact(&a1, &Ny[ya], &Nx[xa]);
                        } else if (!(rc = dyad_mul_exact(&a1, &Ny[ya + (size_t)p], &Nx[xa])) && !(rc = dyad_mul_exact(&t, &Ny[ya + (size_t)(1 - p)], &Nx[xa + 1]))) {
                            if (p == 1) rc = dyad_neg(&t, &t);
                            if (!rc) rc = dyad_add_exact(&a1, &a1, &t);
                        }
                        if (!rc && !(rc = dyad_mul_exact(&t, &Dy[c], &Dx[c])) && !(rc = rat_set_dyad(&rt, &a1.m, a1.e)) && !(rc = rat_set_dyad(&rd, &t.m, t.e)) &&
                            !(rc = rat_div(&rt, &rt, &rd)))
                            rc = rat_add(&rs, &rs, &rt);
                    }
                    if (!rc) rc = rat_neg(&rs, &rs);
                    if (rc) break;
                    if (rat_is_zero(&rs)) {
                        if (!(rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, x->rnd == ROUND_TOWARD_NEGATIVE))) rc = entry_value(e, VALUE_FINITE, 0, &zero, 0);
                    } else {
                        bigint nm = big_magnitude(&rs.num);
                        int neg = rs.num.neg != 0;
                        if (!(rc = floatfmt_encode_ratio(&bits, &x->out.f, neg, &nm, &rs.den, x->rnd, x->ovf))) rc = entry_ratio(e, neg, &nm, &rs.den);
                    }
                }
                if (!rc) bytes_store(x->enc_a + slot * x->size, x->size, &bits);
            }
        }
    for (size_t a = 0; Nx && Ny && xl && xh && yl && yh && a < cells; a++) {
        dyad_free(&Nx[a]);
        dyad_free(&Ny[a]);
        dyad_free(&xl[a]);
        dyad_free(&xh[a]);
        dyad_free(&yl[a]);
        dyad_free(&yh[a]);
    }
    for (size_t a = 0; Dx && Dy && a < k; a++) dyad_free(&Dx[a]), dyad_free(&Dy[a]);
    for (size_t a = 0; Nc && Ncol && a < n * P; a++) dyad_free(&Nc[a]), dyad_free(&Ncol[a]);
    free(Nx);
    free(Ny);
    free(xl);
    free(xh);
    free(yl);
    free(yh);
    free(Dx);
    free(Dy);
    free(Nc);
    free(Ncol);
    free(sx);
    free(sy);
    free(zx);
    free(zy);
    free(sc);
    free(zc);
    free(st);
    free(zs);
    for (size_t a = 0; a < sizeof tmp / sizeof *tmp; a++) dyad_free(tmp[a]);
    rat_free(&rs);
    rat_free(&rt);
    rat_free(&rd);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    big_free(&zero);
    return rc;
}

/* ------------------------------------------------------------------ grad_B over broadcast copies (proofs/solve_triangular.md, The backward)

   Where B is broadcast against A, PyTorch sums each copy's grad_B = A_m^-H g_m over the copies of one B. From each
   copy's y as tback_tile solved it (kept: its BW-bit enclosure and state): per (B index, column), where every copy's
   element is a point (its exact value) the exact sum rounded once; else the enclosures' sum decides where it lies in
   one cell holding no value of 128 bits or fewer; states combine as IEEE addition; an element left open takes each
   copy's column solved again the way tback_tile solved it, summed in rationals. */

int tback_sum_init(tback *x, size_t nb, size_t k0, size_t copies, const int64_t *tile, const int64_t *col, const int64_t *bidx) {
    size_t P = (size_t)x->parts, slots = nb * x->n * k0 * P;
    x->nb = nb, x->k0 = k0, x->copies = copies;
    x->cp = malloc((3 * copies + 1) * sizeof *x->cp);
    x->enc_s = calloc(slots + 1, x->size);
    x->ent_s = calloc(slots + 1, sizeof *x->ent_s);
    if (!x->cp || !x->enc_s || !x->ent_s) return EXACTREF_NOMEM;
    for (size_t q = 0; q < copies; q++) {
        if (tile[q] < 0 || (size_t)tile[q] >= x->count || col[q] < 0 || (size_t)col[q] + k0 > x->k || bidx[q] < 0 || (size_t)bidx[q] >= nb) return EXACTREF_DOMAIN;
        x->cp[3 * q] = tile[q], x->cp[3 * q + 1] = col[q], x->cp[3 * q + 2] = bidx[q];
    }
    return 0;
}

/* tile t = b * k0 + c0: B index b's column c0 */
int tback_sum_tile(tback *x, size_t t) {
    size_t n = x->n, k = x->k, k0 = x->k0, P = (size_t)x->parts, b = t / k0, c0 = t % k0, cells = n * k * P, nk = n * k;
    unsigned char *open = calloc(n * P + 1, 1);
    dyad lo, hi, pt, u;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&pt);
    dyad_init(&u);
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    int rc = open ? 0 : EXACTREF_NOMEM, any_open = 0;
    dyad one;
    dyad_init(&one);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    for (size_t i = 0; !rc && i < n; i++) {
        int state = T_FINITE;
        for (size_t q = 0; q < x->copies; q++) {
            if ((size_t)x->cp[3 * q + 2] != b) continue;
            int s = x->ks[(size_t)x->cp[3 * q] * nk + i * k + (size_t)x->cp[3 * q + 1] + c0];
            state = P == 2 && s != T_FINITE ? T_NAN : add_state(state, s);
        }
        for (size_t p = 0; !rc && p < P; p++) {
            size_t out = ((b * n + i) * k0 + c0) * P + p;
            if (state != T_FINITE) {
                rc = state_store(x->enc_s + out * x->size, &x->ent_s[out], x->size, &x->out.f, x->rnd, x->ovf, state, -1, &one, &one);
                continue;
            }
            int points = 1;
            if ((rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0)) || (rc = dyad_set_si(&pt, 0, 0))) break;
            for (size_t q = 0; !rc && q < x->copies; q++) {
                if ((size_t)x->cp[3 * q + 2] != b) continue;
                size_t slot = (size_t)x->cp[3 * q] * cells + (i * k + (size_t)x->cp[3 * q + 1] + c0) * P + p;
                if (dyad_cmp(&x->kl[slot], &x->kh[slot])) points = 0;
                else rc = dyad_add_exact(&pt, &pt, &x->kl[slot]);
                if (!rc && !(rc = dyad_add(&lo, &lo, &x->kl[slot], BW, 0))) rc = dyad_add(&hi, &hi, &x->kh[slot], BW, 1);
            }
            if (rc) break;
            if (points) {
                /* every copy exact: the exact sum, rounded once */
                rc = state_store(x->enc_s + out * x->size, &x->ent_s[out], x->size, &x->out.f, x->rnd, x->ovf, T_FINITE, -1, &pt, &one);
                continue;
            }
            int none = 1;
            if (!holds_short(&lo, &hi, &u) && (rc = interval_rounding(&bits, &x->ent_s[out], &none, &x->out.f, x->rnd, x->ovf, &lo, &hi))) break;
            if (none) open[i * P + p] = 1, any_open = 1;
            else bytes_store(x->enc_s + out * x->size, x->size, &bits);
        }
    }
    if (!rc && any_open) {
        /* the open elements: each copy's column again, summed in rationals */
        rat *S = calloc(n * P + 1, sizeof *S), r, d;
        dyad *N = calloc(n * P + 1, sizeof *N), *Nc = calloc(n * P + 1, sizeof *Nc), D;
        int *st = calloc(n + 1, sizeof *st), *zs = calloc(n * P + 1, sizeof *zs), *sc = calloc(n + 1, sizeof *sc), *zc = calloc(n * P + 1, sizeof *zc);
        rat_init(&r);
        rat_init(&d);
        dyad_init(&D);
        if (!S || !N || !Nc || !st || !zs || !sc || !zc) rc = EXACTREF_NOMEM;
        for (size_t a = 0; !rc && a < n * P; a++) rat_init(&S[a]), rat_set_si(&S[a], 0), dyad_init(&N[a]), dyad_init(&Nc[a]);
        for (size_t q = 0; !rc && q < x->copies; q++) {
            if ((size_t)x->cp[3 * q + 2] != b) continue;
            if ((rc = tback_column(x, (size_t)x->cp[3 * q], (size_t)x->cp[3 * q + 1] + c0, 1, N, &D, st, zs, Nc, sc, zc))) break;
            for (size_t a = 0; !rc && a < n * P; a++)
                if (open[a] && !(rc = rat_set_dyad(&r, &N[a].m, N[a].e)) && !(rc = rat_set_dyad(&d, &D.m, D.e)) && !(rc = rat_div(&r, &r, &d)))
                    rc = rat_add(&S[a], &S[a], &r);
        }
        for (size_t a = 0; !rc && a < n * P; a++) {
            if (!open[a]) continue;
            size_t i = a / P, p = a % P, out = ((b * n + i) * k0 + c0) * P + p;
            entry *e = &x->ent_s[out];
            if (rat_is_zero(&S[a])) {
                if (!(rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, x->rnd == ROUND_TOWARD_NEGATIVE))) rc = entry_value(e, VALUE_FINITE, 0, &zero, 0);
            } else {
                bigint nm = big_magnitude(&S[a].num);
                int neg = S[a].num.neg != 0;
                if (!(rc = floatfmt_encode_ratio(&bits, &x->out.f, neg, &nm, &S[a].den, x->rnd, x->ovf))) rc = entry_ratio(e, neg, &nm, &S[a].den);
            }
            if (!rc) bytes_store(x->enc_s + out * x->size, x->size, &bits);
        }
        for (size_t a = 0; S && N && Nc && a < n * P; a++) rat_free(&S[a]), dyad_free(&N[a]), dyad_free(&Nc[a]);
        free(S);
        free(N);
        free(Nc);
        free(st);
        free(zs);
        free(sc);
        free(zc);
        rat_free(&r);
        rat_free(&d);
        dyad_free(&D);
    }
    free(open);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&pt);
    dyad_free(&u);
    dyad_free(&one);
    big_free(&bits);
    big_free(&zero);
    return rc;
}

/* The forward bound of the sum over copies: per element of B index b, the copies' references r_m and tolerances t_m
   (one rounding each from their exact solutions' ranges) give the exact sum within sum (r_m +- t_m); an order of
   additions of the M copies adds gamma(M - 1) sum (|r_m| + t_m); then the final rounding to O. A flag on any copy
   leaves the element without a bound. */
int tsum_bounds(unsigned char *tol, unsigned char *low, unsigned char *high, unsigned char *flags, size_t count, size_t nb, size_t cells,
                const int64_t *of, const partfmt *out, const partfmt *f64, const floatfmt *compute, int flush, int rnd, int ovf, const unsigned char *R,
                int r_big, const unsigned char *Tl, int t_big, const unsigned char *F, const unsigned char *ref, int ref_big, size_t e0, size_t e1) {
    size_t osz = part_size(out), fsz = part_size(f64);
    value rv, tv;
    dyad_init(&rv.v);
    dyad_init(&tv.v);
    dyad lo, hi, mass, t, g, one;
    dyad *all[] = {&lo, &hi, &mass, &t, &g, &one};
    for (size_t a = 0; a < 6; a++) dyad_init(all[a]);
    bigint btol, blow, bhigh, bref;
    big_init(&btol);
    big_init(&blow);
    big_init(&bhigh);
    big_init(&bref);
    int rc = dyad_set_si(&one, 1, 0);
    (void)nb;
    for (size_t q = e0; !rc && q < e1; q++) {
        size_t b = q / cells, at = q % cells;
        int possible = 0;
        size_t copies = 0;
        if ((rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0)) || (rc = dyad_set_si(&mass, 0, 0))) break;
        for (size_t m = 0; !rc && !possible && m < count; m++) {
            if ((size_t)of[m] != b) continue;
            copies++;
            size_t slot = m * cells + at;
            if (F[slot]) {
                possible = FLAG_ANY;
                break;
            }
            if ((rc = part_read(&rv, out, R, slot, r_big)) || (rc = part_read(&tv, f64, Tl, slot, t_big))) break;
            if (rv.kind != VALUE_FINITE || tv.kind != VALUE_FINITE) {
                possible = FLAG_ANY;
                break;
            }
            if ((rc = sub_dir(&t, &rv.v, &tv.v, 64, 0)) || (rc = dyad_add(&lo, &lo, &t, 64, 0)) || (rc = dyad_add(&t, &rv.v, &tv.v, 64, 1)) ||
                (rc = dyad_add(&hi, &hi, &t, 64, 1)))
                break;
            dyad a = rv.v;
            a.m.neg = 0;
            if (!(rc = dyad_add(&t, &a, &tv.v, 64, 1))) rc = dyad_add(&mass, &mass, &t, 64, 1);
        }
        if (!rc && !possible && copies > 1) {
            /* gamma(M - 1) mass, the sum's own roundings in any order */
            int64_t p = compute->man_bits + 1;
            if (!(rc = dyad_set_si(&t, (int64_t)copies - 1, -p)) && !(rc = sub_dir(&g, &one, &t, 64, 0)) && !(rc = dyad_div(&g, &t, &g, 64, 1)) &&
                !(rc = dyad_mul(&t, &g, &mass, 64, 1)) && !(rc = sub_dir(&lo, &lo, &t, 64, 0)))
                rc = dyad_add(&hi, &hi, &t, 64, 1);
            /* each of the M - 1 additions may lose eta absolutely */
            if (!rc && !(rc = dyad_set_si(&t, (int64_t)copies - 1, flush ? compute->emin : compute->emin - p)) && !(rc = sub_dir(&lo, &lo, &t, 64, 0)))
                rc = dyad_add(&hi, &hi, &t, 64, 1);
        }
        int fl = 0;
        if (!rc) rc = bytes_load(&bref, ref + q * osz, osz, ref_big);
        if (!rc) rc = final_bounds(&btol, &blow, &bhigh, &fl, &out->f, &f64->f, rnd, ovf, flush, compute->emin, &lo, &hi, &bref, 64, possible);
        if (rc) break;
        size_t o = q - e0;
        bytes_store(tol + o * fsz, fsz, &btol);
        bytes_store(low + o * osz, osz, &blow);
        bytes_store(high + o * osz, osz, &bhigh);
        flags[o] = (unsigned char)fl;
    }
    dyad_free(&rv.v);
    dyad_free(&tv.v);
    for (size_t a = 0; a < 6; a++) dyad_free(all[a]);
    big_free(&btol);
    big_free(&blow);
    big_free(&bhigh);
    big_free(&bref);
    return rc;
}
