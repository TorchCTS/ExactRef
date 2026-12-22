/* cholesky.c: cholesky's reference (proofs/cholesky.md, The reference output).

   Per batch, for the lower factor L of a Hermitian positive definite A read from its lower triangle (the diagonal's
   imaginary parts not read):

   1. the elimination pattern: entries no fill path reaches are exact zeros (foundations.md, Exact zeros by structure);
   2. an enclosure on interval matrices (matrices.c) at L limbs: an approximate factor L~ and inverse W by recursion
      on halves, the enclosed residual R = A - L~ L~^H, Z = |W| + v / (1 - q) >= |L~^-1| from the enclosed
      E = I - L~ W (v the row sums of |W| |E|, q = ||E||_inf < 1/2), K0 = Z |R| Z^H (whose norm below 1 also proves A
      positive definite), and the fixed point Y = Phi(K0 + Y Y^H) with its strict test at (1 + e) Y:
      |L - L~| <= (1 + e) |L~| Y (foundations.md, Lemma Fb, with L~ as the base); each entry whose interval decides
      its rounding (and holds no value of 128 bits) is rounded;
   3. L doubles from 4 limbs (212 bits: past the 128 bits a midpoint holds exactly) while entries stay open, to 32;
      after each rung column 0's open entries are taken directly, and the other open columns by exact per-column
      solves (padic.c) where those are priced below the next rung: l_jj = sqrt(d_j), l_ij = t_i / sqrt(d_j), each
      part the signed root of a fraction rounded by Lemma R (root.c).

   Where the first enclosure fails before the matrix is known to be positive definite, the definiteness procedure
   (below) decides it, pivot by doubtful pivot, by enclosures and the p-adic solve (padic.c). A non-finite entry
   makes the batch NaN; a matrix that is not positive definite gives a status: the first leading minor that is not
   positive. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"
#include "words.h"

#define CW 64        /* bits of the bounds' constants */
#define CP0 212      /* the enclosure's first precision: four limbs, past the 128 bits an entry's midpoint holds exactly */
#define CP_CAP 1696  /* the enclosure's last precision before the exact LDL^T: 32 limbs */
#define LIMBS(p) ((int)(((p) + MAT_LIMB - 1) / MAT_LIMB)) /* interval matrices' limbs for p bits */

void cref_free(cref *x) {
    free(x->A);
    free(x->enc);
    free(x->entries);
    free(x->status);
    memset(x, 0, sizeof *x);
}

int cref_init(cref *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, int rnd, int ovf, const unsigned char *A, int a_big) {
    memset(x, 0, sizeof *x);
    x->count = count, x->n = n, x->parts = parts, x->in = *in, x->out = *out, x->rnd = rnd, x->ovf = ovf, x->a_big = a_big;
    x->size = part_size(out);
    size_t P = (size_t)parts, cells = count * n * n * P;
    x->A = malloc(cells * part_size(in) + 1);
    x->enc = calloc(cells ? cells : 1, x->size);
    x->entries = calloc(cells ? cells : 1, sizeof *x->entries);
    x->status = malloc((count ? count : 1) * sizeof *x->status);
    if (!x->A || !x->enc || !x->entries || !x->status) {
        cref_free(x);
        return EXACTREF_NOMEM;
    }
    memcpy(x->A, A, cells * part_size(in));
    for (size_t m = 0; m < count; m++) x->status[m] = -1;
    return 0;
}

/* complex dyads as pairs; n x n lower arrays of them, entry (i, j) at (i * n + j) * P */
typedef struct {
    size_t n;
    int P;
    dyad *v;
} cmat;

static int cmat_init(cmat *M, size_t n, int P) {
    M->n = n, M->P = P;
    size_t cells = n * n * (size_t)P;
    M->v = calloc(cells ? cells : 1, sizeof *M->v);
    if (!M->v) return EXACTREF_NOMEM;
    for (size_t a = 0; a < cells; a++) dyad_init(&M->v[a]);
    return 0;
}

static void cmat_free(cmat *M) {
    for (size_t a = 0; M->v && a < M->n * M->n * (size_t)M->P; a++) dyad_free(&M->v[a]);
    free(M->v);
    M->v = NULL;
}

#define AT(M, i, j, p) (&(M)->v[(((i) * (M)->n) + (j)) * (size_t)(M)->P + (size_t)(p)])

/* r = |a| for a complex entry (an upper bound: |re| + |im|), or |a| */
static int cabs_up(dyad *r, const cmat *M, size_t i, size_t j) {
    dyad a = *AT(M, i, j, 0);
    a.m.neg = 0;
    int rc = dyad_copy(r, &a);
    if (!rc && M->P == 2) {
        dyad b = *AT(M, i, j, 1);
        b.m.neg = 0;
        rc = dyad_add(r, r, &b, CW, 1);
    }
    return rc;
}

/* The approximate factor at p bits: L~ with each operation rounded to nearest at p bits. *ok = 0 where a pivot is not
   positive (A may not be positive definite). */
/* An approximate lower factor at p bits; *ok = 0 at the first pivot that is not positive, or (thr given) below thr[j],
   its index in *at (at may be NULL). */
static int approx_factor(cmat *L, int *ok, size_t *at, const cmat *A, int64_t p, const dyad *thr) {
    size_t n = A->n;
    int P = A->P;
    dyad s, t, u, d;
    dyad_init(&s);
    dyad_init(&t);
    dyad_init(&u);
    dyad_init(&d);
    int rc = 0;
    *ok = 1;
    for (size_t j = 0; !rc && j < n; j++) {
        /* d = sqrt(a_jj - sum |l_jk|^2) */
        if ((rc = dyad_copy(&s, AT(A, j, j, 0)))) break;
        for (size_t k = 0; !rc && k < j; k++)
            for (int q = 0; !rc && q < P; q++)
                if (!(rc = dyad_mul(&t, AT(L, j, k, q), AT(L, j, k, q), p, 0)) && !(rc = dyad_neg(&t, &t))) rc = dyad_add(&s, &s, &t, p, 0);
        if (rc) break;
        if (dyad_sign(&s) <= 0 || (thr && dyad_cmp(&s, &thr[j]) < 0)) {
            *ok = 0;
            if (at) *at = j;
            break;
        }
        if ((rc = dyad_sqrt(&d, &s, p, 0))) break;
        if ((rc = dyad_copy(AT(L, j, j, 0), &d))) break;
        if (P == 2 && (rc = dyad_set_si(AT(L, j, j, 1), 0, 0))) break;
        for (size_t i = j + 1; !rc && i < n; i++) {
            /* l_ij = (a_ij - sum l_ik conj(l_jk)) / d */
            for (int q = 0; !rc && q < P; q++) {
                if ((rc = dyad_copy(&s, AT(A, i, j, q)))) break;
                for (size_t k = 0; !rc && k < j; k++) {
                    /* part q of l_ik conj(l_jk): Re = ar br + ai bi, Im = ai br - ar bi */
                    const dyad *ar = AT(L, i, k, 0), *br = AT(L, j, k, 0);
                    if (P == 1) {
                        if (!(rc = dyad_mul(&t, ar, br, p, 0)) && !(rc = dyad_neg(&t, &t))) rc = dyad_add(&s, &s, &t, p, 0);
                        continue;
                    }
                    const dyad *ai = AT(L, i, k, 1), *bi = AT(L, j, k, 1);
                    if (q == 0) {
                        if (!(rc = dyad_mul(&t, ar, br, p, 0)) && !(rc = dyad_mul(&u, ai, bi, p, 0)) && !(rc = dyad_add(&t, &t, &u, p, 0)) &&
                            !(rc = dyad_neg(&t, &t)))
                            rc = dyad_add(&s, &s, &t, p, 0);
                    } else {
                        if (!(rc = dyad_mul(&t, ai, br, p, 0)) && !(rc = dyad_mul(&u, ar, bi, p, 0)) && !(rc = dyad_neg(&u, &u)) &&
                            !(rc = dyad_add(&t, &t, &u, p, 0)) && !(rc = dyad_neg(&t, &t)))
                            rc = dyad_add(&s, &s, &t, p, 0);
                    }
                }
                if (!rc) rc = dyad_div(AT(L, i, j, q), &s, &d, p, 0);
            }
        }
    }
    dyad_free(&s);
    dyad_free(&t);
    dyad_free(&u);
    dyad_free(&d);
    return rc;
}

/* The structural pattern: nz[i * n + j] for j <= i, the entries some fill path reaches. */
static int pattern(unsigned char *nz, const cmat *A) {
    size_t n = A->n;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j <= i; j++) {
            int z = 1;
            for (int q = 0; q < A->P; q++)
                if (AT(A, i, j, q)->m.n) z = 0;
            nz[i * n + j] = !z || i == j;
        }
    /* column by column: l_ij is reached where a_ij is, or some k < j has l_ik and l_jk reached */
    for (size_t j = 0; j < n; j++)
        for (size_t i = j + 1; i < n; i++) {
            if (nz[i * n + j]) continue;
            for (size_t k = 0; k < j; k++)
                if (nz[i * n + k] && nz[j * n + k]) {
                    nz[i * n + j] = 1;
                    break;
                }
        }
    return 0;
}

/* The exact LDL^T on the leading block of order b by fraction-free elimination (Bareiss): on return U (b x b, lower
   part holds U_ji at (i, j): conj for complex values, as rows of the eliminated matrix) and D[0..b] (D[0] = 1, D[j]
   the leading minors, real), from the integers A 2**-e. *bad = the first j (1-based) with D[j] <= 0, else 0. */
static int exact_ldl(cmat *U, dyad *D, int *bad, int64_t *scale, const cmat *A, size_t b) {
    int P = A->P;
    cmat M = {0, 0, NULL};
    int rc = cmat_init(&M, b, P);
    dyad t, u, w, pr, pi;
    dyad *all[] = {&t, &u, &w, &pr, &pi};
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_init(all[a]);
    *bad = 0;
    /* the block's integers: A 2**-E, E the least exponent of its nonzero parts (Bareiss's divisions are then exact) */
    int64_t E = 0;
    int any = 0;
    for (size_t i = 0; i < b; i++)
        for (size_t j = 0; j <= i; j++)
            for (int q = 0; q < P; q++) {
                const dyad *v = AT(A, i, j, q);
                if (v->m.n && (!any || v->e < E)) E = v->e, any = 1;
            }
    *scale = E;
    /* the full Hermitian block: lower from A, upper by conjugation */
    for (size_t i = 0; !rc && i < b; i++)
        for (size_t j = 0; !rc && j < b; j++)
            for (int q = 0; !rc && q < P; q++) {
                if (j <= i) {
                    rc = (i == j && q == 1) ? dyad_set_si(AT(&M, i, j, q), 0, 0) : dyad_copy(AT(&M, i, j, q), AT(A, i, j, q));
                } else if (!(rc = dyad_copy(AT(&M, i, j, q), AT(A, j, i, q))) && q == 1) {
                    rc = dyad_neg(AT(&M, i, j, q), AT(&M, i, j, q));
                }
            }
    for (size_t i = 0; !rc && i < b; i++)
        for (size_t j = 0; j < b; j++)
            for (int q = 0; q < P; q++)
                if (AT(&M, i, j, q)->m.n) AT(&M, i, j, q)->e -= E;
    if (!rc) rc = dyad_set_si(&D[0], 1, 0);
    /* Bareiss: for k = 0 .. b - 1, rows i > k: M_ij = (M_kk M_ij - M_ik M_kj) / D[k] for j > k (exact divisions) */
    for (size_t k = 0; !rc && k < b; k++) {
        if ((rc = dyad_copy(&D[k + 1], AT(&M, k, k, 0)))) break;
        if (dyad_sign(&D[k + 1]) <= 0) {
            *bad = (int)(k + 1);
            break;
        }
        for (size_t i = k + 1; !rc && i < b; i++)
            for (size_t j = k + 1; !rc && j < b; j++) {
                for (int q = 0; !rc && q < P; q++) {
                    /* part q of M_kk M_ij - M_ik M_kj (M_kk real) */
                    if ((rc = dyad_mul_exact(&t, AT(&M, k, k, 0), AT(&M, i, j, q)))) break;
                    if (P == 1) {
                        if (!(rc = dyad_mul_exact(&u, AT(&M, i, k, 0), AT(&M, k, j, 0))) && !(rc = dyad_neg(&u, &u))) rc = dyad_add_exact(&t, &t, &u);
                    } else {
                        const dyad *ar = AT(&M, i, k, 0), *ai = AT(&M, i, k, 1), *br = AT(&M, k, j, 0), *bi = AT(&M, k, j, 1);
                        if (q == 0) {
                            /* Re(a b) = ar br - ai bi */
                            if (!(rc = dyad_mul_exact(&u, ar, br)) && !(rc = dyad_mul_exact(&w, ai, bi)) && !(rc = dyad_neg(&w, &w)) &&
                                !(rc = dyad_add_exact(&u, &u, &w)) && !(rc = dyad_neg(&u, &u)))
                                rc = dyad_add_exact(&t, &t, &u);
                        } else {
                            if (!(rc = dyad_mul_exact(&u, ar, bi)) && !(rc = dyad_mul_exact(&w, ai, br)) && !(rc = dyad_add_exact(&u, &u, &w)) &&
                                !(rc = dyad_neg(&u, &u)))
                                rc = dyad_add_exact(&t, &t, &u);
                        }
                    }
                    if (rc) break;
                    /* exact division by the previous pivot: dyads, so through a fraction's exact quotient */
                    if (k > 0) {
                        bigint q1, num, den;
                        big_init(&q1);
                        big_init(&num);
                        big_init(&den);
                        int exact = 0;
                        int64_t s = t.e - D[k].e;
                        bigint dm = big_magnitude(&D[k].m), tm = t.m;
                        if (s >= 0) rc = big_shl(&num, &tm, s), rc = rc ? rc : big_copy(&den, &dm);
                        else rc = big_copy(&num, &tm), rc = rc ? rc : big_shl(&den, &dm, -s);
                        if (!rc) rc = big_divmod(&q1, &exact, &num, &den); /* of the magnitudes */
                        if (!rc && !exact) rc = EXACTREF_DOMAIN;           /* Bareiss's divisions are exact */
                        if (!rc) q1.neg = q1.n && ((t.m.neg != 0) != (D[k].m.neg != 0));
                        if (!rc) rc = dyad_from_big(AT(&M, i, j, q), &q1, 0);
                        big_free(&q1);
                        big_free(&num);
                        big_free(&den);
                    } else {
                        rc = dyad_copy(AT(&M, i, j, q), &t);
                    }
                }
            }
    }
    /* U_ji (as l'_ij D_j up to conjugation): M's row j entries after step j - 1; keep them at (i, j) of U */
    for (size_t j = 0; !rc && !*bad && j < b; j++)
        for (size_t i = j; !rc && i < b; i++)
            for (int q = 0; !rc && q < P; q++) {
                rc = dyad_copy(AT(U, i, j, q), AT(&M, j, i, q));
                if (!rc && q == 1) rc = dyad_neg(AT(U, i, j, q), AT(U, i, j, q)); /* conj: L's entry from the row of U */
            }
    for (size_t a = 0; a < sizeof all / sizeof *all; a++) dyad_free(all[a]);
    cmat_free(&M);
    return rc;
}

/* ------------------------------------------------------------------ enclosures on interval matrices

   The enclosures' O(n**3) work runs on matrices.c's interval matrices: a product sums limb products exactly in 128-bit
   words and puts every part it drops into a radius. Approximate values (the factor L~, its inverse W, the gradient's G~)
   are points, their radii dropped: only their midpoints are used, and every bound comes from an enclosed residual.
   Upper bounds of magnitudes are ub (|x| = |re| + |im|). Only the recursion's base blocks run on dyads. */

#define IM(M, p, i, j) (((size_t)(p) * (M)->rows + (i)) * (M)->cols + (j))
#define CBASE 32 /* the recursion's base blocks */

static int im_init(imat *M, size_t rows, size_t cols, int L, int P) {
    imat_clear(M);
    return imat_init(M, rows, cols, L, P);
}

/* M = X as points (lower: the upper triangle zero) */
static int im_of_cmat(imat *M, const cmat *X, int lower) {
    dyad zero;
    dyad_init(&zero);
    int rc = 0;
    for (size_t i = 0; !rc && i < X->n; i++)
        for (size_t j = 0; !rc && j < X->n; j++)
            for (int q = 0; !rc && q < X->P; q++) rc = imat_set(M, q, i, j, lower && j > i ? &zero : AT(X, i, j, q), NULL);
    dyad_free(&zero);
    return rc;
}

/* X = M's midpoints */
static int cmat_of_im(cmat *X, const imat *M) {
    int rc = 0;
    for (size_t i = 0; !rc && i < X->n; i++)
        for (size_t j = 0; !rc && j < X->n; j++)
            for (int q = 0; !rc && q < X->P; q++) rc = imat_mid(AT(X, i, j, q), M, q, i, j);
    return rc;
}

/* An approximate factor L~ (lower) and inverse W of the Hermitian A (its lower triangle read), points at A's limbs,
   by recursion on halves: L21 = A21 W11^H, S = A22 - L21 L21^H, W21 = -W22 L21 W11. *ok = 0 where a pivot is not
   positive, or (thr given: the rows' thresholds) below its threshold; the first such pivot's index in *at. */
static int rec_factor(imat *L, imat *W, int *ok, size_t *at, const imat *A, const dyad *thr) {
    size_t n = A->rows;
    int Lb = A->L, P = A->parts, rc = im_init(L, n, n, Lb, P);
    if (!rc && (rc = im_init(W, n, n, Lb, P))) imat_free(L);
    if (rc) return rc;
    *ok = 1;
    if (n <= CBASE) {
        cmat Ad = {0, 0, NULL}, Ld = {0, 0, NULL};
        int made = 0;
        cmat *ms[] = {&Ad, &Ld};
        for (; !rc && made < 2; made++) rc = cmat_init(ms[made], n, P);
        if (!rc && !(rc = cmat_of_im(&Ad, A)) && !(rc = approx_factor(&Ld, ok, at, &Ad, (int64_t)MAT_LIMB * Lb, thr)) && *ok && !(rc = im_of_cmat(L, &Ld, 1))) {
            imat_free(W);
            rc = imat_tri_inverse(W, L);
        }
        for (int a = 0; a < made; a++) cmat_free(ms[a]);
        return rc;
    }
    size_t h = n / 2, m = n - h;
    imat A11, A21, A22, L11, W11, WH, L21, L21H, P22, L22, W22, T, W21;
    imat *all[] = {&A11, &A21, &A22, &L11, &W11, &WH, &L21, &L21H, &P22, &L22, &W22, &T, &W21};
    for (size_t a = 0; a < 13; a++) imat_clear(all[a]);
    if ((rc = im_init(&A11, h, h, Lb, P)) || (rc = im_init(&A21, m, h, Lb, P)) || (rc = im_init(&A22, m, m, Lb, P))) goto done;
    imat_copy_block(&A11, 0, 0, A, 0, 0, h, h, 0, 0);
    imat_copy_block(&A21, 0, 0, A, h, 0, m, h, 0, 0);
    imat_copy_block(&A22, 0, 0, A, h, h, m, m, 0, 0);
    if ((rc = rec_factor(&L11, &W11, ok, at, &A11, thr)) || !*ok) goto done;
    if ((rc = imat_adjoint(&WH, &W11)) || (rc = imat_product(&L21, &A21, &WH))) goto done;
    imat_points(&L21);
    if ((rc = imat_adjoint(&L21H, &L21)) || (rc = imat_product(&P22, &L21, &L21H))) goto done;
    imat_add(&A22, &A22, &P22, -1);
    imat_points(&A22);
    if ((rc = rec_factor(&L22, &W22, ok, at, &A22, thr ? thr + h : NULL))) goto done;
    if (!*ok) {
        if (at) *at += h;
        goto done;
    }
    if ((rc = imat_product(&T, &L21, &W11)) || (rc = imat_product(&W21, &W22, &T))) goto done;
    imat_copy_block(L, 0, 0, &L11, 0, 0, h, h, 0, 0);
    imat_copy_block(L, h, 0, &L21, 0, 0, m, h, 0, 0);
    imat_copy_block(L, h, h, &L22, 0, 0, m, m, 0, 0);
    imat_copy_block(W, 0, 0, &W11, 0, 0, h, h, 0, 0);
    imat_copy_block(W, h, 0, &W21, 0, 0, m, h, 0, 1);
    imat_copy_block(W, h, h, &W22, 0, 0, m, m, 0, 0);
    imat_points(L);
    imat_points(W);
done:
    for (size_t a = 0; a < 13; a++) imat_free(all[a]);
    return rc;
}

/* |A - L L^H| as upper bounds per entry (full, symmetric; A's diagonal imaginary parts as 0): the product enclosed at one
   limb more than L's */
static int enc_residual(ub *R, const cmat *A, const imat *L) {
    size_t n = A->n;
    int P = A->P;
    imat LR, LH, Pm;
    imat_clear(&LR);
    imat_clear(&LH);
    imat_clear(&Pm);
    dyad lo, hi, a, d1, d2;
    dyad *ds[] = {&lo, &hi, &a, &d1, &d2};
    for (size_t z = 0; z < 5; z++) dyad_init(ds[z]);
    int rc = imat_relimbed(&LR, L, L->L + 1);
    if (!rc) rc = imat_adjoint(&LH, &LR);
    if (!rc) rc = imat_product(&Pm, &LR, &LH);
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++) {
            ub s = {0, 0}, w;
            for (int q = 0; !rc && q < P; q++) {
                if ((rc = imat_ends(&lo, &hi, &Pm, q, i, j))) break;
                if (i == j && q == 1) rc = dyad_set_si(&a, 0, 0);
                else rc = dyad_copy(&a, AT(A, i, j, q));
                if (rc || (rc = dyad_neg(&d1, &lo)) || (rc = dyad_add_exact(&d1, &a, &d1)) || (rc = dyad_neg(&d2, &hi)) || (rc = dyad_add_exact(&d2, &a, &d2))) break;
                d1.m.neg = 0;
                d2.m.neg = 0;
                if (!(rc = ub_of_dyad(&w, dyad_cmp(&d1, &d2) > 0 ? &d1 : &d2))) s = ub_add(s, w);
            }
            R[i * n + j] = R[j * n + i] = s;
        }
    for (size_t z = 0; z < 5; z++) dyad_free(ds[z]);
    imat_free(&LR);
    imat_free(&LH);
    imat_free(&Pm);
    return rc;
}

/* rad = (1 + 2**-8) |L| Y (lower) from |R| (full, symmetric) and Z >= |L'^-1|: K0 = Z |R| Z^T, the norm test
   ||K0||_inf < 1, and Y = Phi(K0 + Y Y^T) by rounds from 0 until no entry grows by 2**-12 of itself (at most 16), then
   the strict test at (1 + 2**-8) Y (foundations.md, Lemma Fb). *ok = 0 where a test fails. */
static int enc_fixed(ub *rad, int *ok, const ub *R, const imat *L, const ub *Z) {
    size_t n = L->rows, nn = n * n;
    ub *T1 = calloc(nn + 1, sizeof *T1), *K0 = calloc(nn + 1, sizeof *K0), *Y = calloc(nn + 1, sizeof *Y), *YY = calloc(nn + 1, sizeof *YY),
       *aL = calloc(nn + 1, sizeof *aL);
    int rc = (T1 && K0 && Y && YY && aL) ? 0 : EXACTREF_NOMEM;
    *ok = 0;
    if (!rc) rc = ub_matmul(T1, Z, 0, R, 0, n);
    if (!rc) rc = ub_matmul(K0, T1, 0, Z, 1, n);
    for (size_t i = 0; !rc && i < n; i++) {
        ub rs = {0, 0};
        for (size_t j = 0; j < n; j++) rs = ub_add(rs, K0[i * n + j]);
        if (ub_le(ub_make(1, 0), rs)) goto done;
    }
    ub grow = ub_make(4097, -12), e1 = ub_make(257, -8);
    for (int round = 0, settled = 0; !rc && !settled && round < 16; round++) {
        if (round && (rc = ub_matmul(YY, Y, 0, Y, 1, n))) break;
        settled = round > 0;
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j <= i; j++) {
                ub t = K0[i * n + j];
                if (round) t = ub_add(t, YY[i * n + j]);
                if (i == j) t = ub_shift(t, -1); /* half the diagonal */
                if (settled && t.m && !ub_le(t, ub_mul(Y[i * n + j], grow))) settled = 0;
                Y[i * n + j] = t;
            }
    }
    if (rc) goto done;
    for (size_t a = 0; a < nn; a++) Y[a] = ub_mul(Y[a], e1);
    if ((rc = ub_matmul(YY, Y, 0, Y, 1, n))) goto done;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j <= i; j++) {
            ub t = ub_add(K0[i * n + j], YY[i * n + j]);
            if (i == j) t = ub_shift(t, -1);
            /* h(Y+) < Y+ wherever Y+ > 0; where Y+ is 0 the bound must be 0 too */
            if (Y[i * n + j].m ? ub_le(Y[i * n + j], t) : t.m != 0) goto done;
        }
    if ((rc = imat_magnitudes(aL, L)) || (rc = ub_matmul(T1, aL, 0, Y, 0, n))) goto done;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) rad[i * n + j] = j <= i ? T1[i * n + j] : (ub){0, 0};
    *ok = 1;
done:
    free(T1);
    free(K0);
    free(Y);
    free(YY);
    free(aL);
    return rc;
}

/* The factor's enclosure at Lf limbs: L~ and W (points), and rad with |L - L~| <= rad (lower). *ok = 0 where no bound
   holds (or a pivot is not positive). */
static int factor_enclosure(imat *Lt, imat *W, ub *rad, int *ok, const cmat *A, int Lf) {
    size_t n = A->n, nn = n * n;
    imat IA;
    imat_clear(&IA);
    imat_clear(Lt);
    imat_clear(W);
    ub *R = calloc(nn + 1, sizeof *R), *Z = calloc(nn + 1, sizeof *Z);
    int rc = (R && Z) ? 0 : EXACTREF_NOMEM;
    *ok = 0;
    if (!rc) rc = im_init(&IA, n, n, Lf, A->P);
    if (!rc) rc = im_of_cmat(&IA, A, 1);
    if (!rc) rc = rec_factor(Lt, W, ok, NULL, &IA, NULL);
    if (!rc && *ok) rc = enc_residual(R, A, Lt);
    if (!rc && *ok) rc = imat_tri_inverse_bound(Z, ok, Lt, W, NULL);
    if (!rc && *ok) rc = enc_fixed(rad, ok, R, Lt, Z);
    imat_free(&IA);
    free(R);
    free(Z);
    return rc;
}

/* ------------------------------------------------------------------ definiteness (proofs/cholesky.md, The reference
   output, steps 1 and 3)

   Where the whole matrix's enclosure fails, the procedure decides positive definiteness with state (q, L): the order
   q of the leading block proven positive definite and the limbs L. It scans the approximate pivots past q for the
   first doubtful one, encloses the leading block before it (bisecting down to q where that fails, doubling L where
   nothing above q encloses), and then decides the pivot after the enclosed block of order m,
   p = a - |L^-1 v|**2 (the pivot lemma), by its enclosure through Zb over the block's box or, where that holds 0,
   exactly by the p-adic solve of the block. */

#define DOUBT 150 /* a pivot below 2**-150 of its a_kk is doubtful */
#define CAP_LIMBS LIMBS(CP_CAP)

/* the leading block of order b of A (a cmat) */
static int lead_block(cmat *B, const cmat *A, size_t b) {
    int rc = cmat_init(B, b, A->P);
    for (size_t i = 0; !rc && i < b; i++)
        for (size_t j = 0; !rc && j <= i; j++)
            for (int q = 0; !rc && q < A->P; q++) rc = dyad_copy(AT(B, i, j, q), AT(A, i, j, q));
    return rc;
}

/* *kd: the first doubtful pivot at or past q (n where none), from the approximate factor of the Schur complement at q
   (A11's approximate inverse at L limbs; a block whose own approximate factor fails gives q) */
static int scan_pivots(size_t *kd, const cmat *A, size_t q, int L, const dyad *thr) {
    size_t n = A->n, r = n - q, at = 0;
    int P = A->P, ok = 0;
    imat IA, A11, A21, A22, L11, W11, WH, L21, L21H, P22, LS, WS;
    imat *all[] = {&IA, &A11, &A21, &A22, &L11, &W11, &WH, &L21, &L21H, &P22, &LS, &WS};
    for (size_t a = 0; a < 12; a++) imat_clear(all[a]);
    int rc = im_init(&IA, n, n, L, P);
    if (!rc) rc = im_of_cmat(&IA, A, 1);
    *kd = q;
    if (rc) goto done;
    if (!q) {
        if (!(rc = rec_factor(&LS, &WS, &ok, &at, &IA, thr))) *kd = ok ? n : at;
        goto done;
    }
    if ((rc = im_init(&A11, q, q, L, P)) || (rc = im_init(&A21, r, q, L, P)) || (rc = im_init(&A22, r, r, L, P))) goto done;
    imat_copy_block(&A11, 0, 0, &IA, 0, 0, q, q, 0, 0);
    imat_copy_block(&A21, 0, 0, &IA, q, 0, r, q, 0, 0);
    imat_copy_block(&A22, 0, 0, &IA, q, q, r, r, 0, 0);
    if ((rc = rec_factor(&L11, &W11, &ok, NULL, &A11, NULL)) || !ok) goto done;
    if ((rc = imat_adjoint(&WH, &W11)) || (rc = imat_product(&L21, &A21, &WH))) goto done;
    imat_points(&L21);
    if ((rc = imat_adjoint(&L21H, &L21)) || (rc = imat_product(&P22, &L21, &L21H))) goto done;
    imat_add(&A22, &A22, &P22, -1);
    imat_points(&A22);
    if (!(rc = rec_factor(&LS, &WS, &ok, &at, &A22, thr + q))) *kd = ok ? n : q + at;
done:
    for (size_t a = 0; a < 12; a++) imat_free(all[a]);
    return rc;
}

/* *verdict: +1 where the pivot after the enclosed leading block of order m (Lt, W, rad) is proven positive, -1
   negative, 0 where its enclosure holds 0 (or Zb fails). x~ = W v, |L^-1 v - x~| <= Zb (|v - Lt x~| + rad |x~|). */
static int pivot_enclose(int *verdict, const cmat *A, size_t m, const imat *Lt, const imat *W, const ub *rad) {
    int P = A->P, ok = 0;
    int64_t prec = (int64_t)MAT_LIMB * Lt->L + 64;
    dyad *v = calloc(m * 2 + 1, sizeof *v), *xt = calloc(m * 2 + 1, sizeof *xt);
    ub *Zb = calloc(m * m + 1, sizeof *Zb), *w = calloc(m + 1, sizeof *w), *e = calloc(m + 1, sizeof *e), *ax = calloc(m + 1, sizeof *ax);
    dyad t, u, s, mid, lo, hi, slo, shi, ed;
    dyad *ds[] = {&t, &u, &s, &mid, &lo, &hi, &slo, &shi, &ed};
    for (size_t a = 0; a < 9; a++) dyad_init(ds[a]);
    for (size_t a = 0; v && xt && a < 2 * m; a++) dyad_init(&v[a]), dyad_init(&xt[a]);
    int rc = (v && xt && Zb && w && e && ax) ? 0 : EXACTREF_NOMEM;
    *verdict = 0;
    /* v_i = conj(a_mi) */
    for (size_t i = 0; !rc && i < m; i++)
        for (int q = 0; !rc && q < P; q++)
            if (!(rc = dyad_copy(&v[2 * i + q], AT(A, m, i, q))) && q == 1) rc = dyad_neg(&v[2 * i + q], &v[2 * i + q]);
    /* x~ = W v (W lower), at prec bits */
    for (size_t i = 0; !rc && i < m; i++)
        for (size_t j = 0; !rc && j <= i; j++)
            for (int q = 0; !rc && q < P; q++)
                for (int a = 0; !rc && a < P; a++) {
                    /* part q of W_ij v_j: Re = Wr vr - Wi vi, Im = Wr vi + Wi vr */
                    int wp = P == 1 ? 0 : a, vp = P == 1 ? 0 : (q == 0 ? a : 1 - a);
                    if ((rc = imat_mid(&mid, W, wp, i, j))) break;
                    if ((rc = dyad_mul(&t, &mid, &v[2 * j + vp], prec, 0))) break;
                    if (P == 2 && q == 0 && a == 1 && (rc = dyad_neg(&t, &t))) break;
                    rc = dyad_add(&xt[2 * i + q], &xt[2 * i + q], &t, prec, 0);
                }
    /* w = |v - Lt x~| + rad |x~|, exactly then as upper bounds */
    for (size_t j = 0; !rc && j < m; j++) {
        ub a = {0, 0}, b;
        for (int q = 0; !rc && q < P; q++)
            if (!(rc = ub_of_dyad(&b, &xt[2 * j + q]))) a = ub_add(a, b);
        ax[j] = a;
    }
    for (size_t i = 0; !rc && i < m; i++) {
        ub acc = {0, 0}, b;
        for (int q = 0; !rc && q < P; q++) {
            if ((rc = dyad_copy(&s, &v[2 * i + q]))) break;
            for (size_t j = 0; !rc && j <= i; j++)
                for (int a = 0; !rc && a < P; a++) {
                    int lp = P == 1 ? 0 : a, xp = P == 1 ? 0 : (q == 0 ? a : 1 - a);
                    if ((rc = imat_mid(&mid, Lt, lp, i, j)) || (rc = dyad_mul_exact(&t, &mid, &xt[2 * j + xp]))) break;
                    /* s -= part q of L x: Re = Lr xr - Li xi, Im = Lr xi + Li xr */
                    if (!(P == 2 && q == 0 && a == 1) && (rc = dyad_neg(&t, &t))) break;
                    rc = dyad_add_exact(&s, &s, &t);
                }
            if (!rc && !(rc = ub_of_dyad(&b, &s))) acc = ub_add(acc, b);
        }
        for (size_t j = 0; j <= i; j++) acc = ub_add(acc, ub_mul(rad[i * m + j], ax[j]));
        w[i] = acc;
    }
    if (!rc) rc = imat_tri_inverse_bound(Zb, &ok, Lt, W, rad);
    if (rc || !ok) goto done;
    for (size_t i = 0; i < m; i++) {
        ub acc = {0, 0};
        for (size_t j = 0; j < m; j++) acc = ub_add(acc, ub_mul(Zb[i * m + j], w[j]));
        e[i] = acc;
    }
    /* |x|**2 within [slo, shi]: each part within e_i of x~'s */
    if ((rc = dyad_set_si(&slo, 0, 0)) || (rc = dyad_set_si(&shi, 0, 0))) goto done;
    for (size_t i = 0; !rc && i < m; i++) {
        if ((rc = ub_to_dyad(&ed, e[i]))) break;
        for (int q = 0; !rc && q < P; q++) {
            if ((rc = dyad_neg(&t, &ed)) || (rc = dyad_add_exact(&lo, &xt[2 * i + q], &t)) || (rc = dyad_add_exact(&hi, &xt[2 * i + q], &ed))) break;
            if ((rc = dyad_mul_exact(&t, &lo, &lo)) || (rc = dyad_mul_exact(&u, &hi, &hi))) break;
            const dyad *big = dyad_cmp(&t, &u) > 0 ? &t : &u, *small = dyad_cmp(&t, &u) > 0 ? &u : &t;
            if ((rc = dyad_add_exact(&shi, &shi, big))) break;
            if (dyad_sign(&lo) > 0 || dyad_sign(&hi) < 0) rc = dyad_add_exact(&slo, &slo, small);
        }
    }
    if (rc) goto done;
    /* p in [a - shi, a - slo] */
    if ((rc = dyad_neg(&t, &shi)) || (rc = dyad_add_exact(&lo, AT(A, m, m, 0), &t)) || (rc = dyad_neg(&t, &slo)) ||
        (rc = dyad_add_exact(&hi, AT(A, m, m, 0), &t)))
        goto done;
    *verdict = dyad_sign(&lo) > 0 ? 1 : dyad_sign(&hi) < 0 ? -1 : 0;
done:
    for (size_t a = 0; a < 9; a++) dyad_free(ds[a]);
    for (size_t a = 0; v && xt && a < 2 * m; a++) dyad_free(&v[a]), dyad_free(&xt[a]);
    free(v);
    free(xt);
    free(Zb);
    free(w);
    free(e);
    free(ax);
    return rc;
}

/* the least exponent of the nonzero parts of A's lower triangle in rows 0 .. rows - 1 (0 for none) */
static int64_t least_exponent(const cmat *A, size_t rows) {
    int64_t E = 0;
    int any = 0;
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j <= i; j++)
            for (int q = 0; q < A->P; q++) {
                const dyad *x = AT(A, i, j, q);
                if (x->m.n && (!any || x->e < E)) E = x->e, any = 1;
            }
    return E;
}

/* r = x 2**-E, an integer (E at most x's exponent) */
static int int_of(bigint *r, const dyad *x, int64_t E) { return x->m.n ? big_shl(r, &x->m, x->e - E) : big_set_si(r, 0); }

/* The leading block of order b solved exactly, on the integers 2**-E scales A to: A_b y = v for v = conj(a_b,0..b-1),
   y = num / den (num: b P entries, a complex block's real form [[Re, -Im], [Im, Re]] giving Re y then Im y), and
   b P entries of v's real form in v (b: initialized bigints, as many) */
static int block_solve(bigint *num, bigint *den, bigint *v, const cmat *A, size_t b, int64_t E) {
    int P = A->P;
    size_t N = b * (size_t)P;
    bigint *M = calloc(N * N + 1, sizeof *M), t;
    big_init(&t);
    int rc = M ? 0 : EXACTREF_NOMEM, singular = 0;
    for (size_t a = 0; M && a < N * N; a++) big_init(&M[a]);
    for (size_t i = 0; !rc && i < b; i++)
        for (size_t j = 0; !rc && j < b; j++) {
            /* H_ij: lower from A, upper by conjugation */
            const dyad *re = j <= i ? AT(A, i, j, 0) : AT(A, j, i, 0);
            if ((rc = int_of(&M[i * N + j], re, E))) break;
            if (P == 1) continue;
            if ((rc = int_of(&M[(b + i) * N + b + j], re, E))) break;
            /* Im H_ij: a_ij's (i > j), -a_ji's (j > i), 0 on the diagonal */
            if (i == j) continue;
            const dyad *im = j < i ? AT(A, i, j, 1) : AT(A, j, i, 1);
            if ((rc = int_of(&t, im, E))) break;
            if (j > i) t.neg = t.n ? !t.neg : 0;
            /* [[R, -I], [I, R]] */
            if ((rc = big_copy(&M[(b + i) * N + j], &t))) break;
            t.neg = t.n ? !t.neg : 0;
            rc = big_copy(&M[i * N + b + j], &t);
        }
    /* v = conj(a_b,0..b-1): Re, then Im negated */
    for (size_t i = 0; !rc && i < b; i++)
        for (int q = 0; !rc && q < P; q++) {
            if ((rc = int_of(&v[(size_t)q * b + i], AT(A, b, i, q), E))) break;
            if (q == 1) v[b + i].neg = v[b + i].n ? !v[b + i].neg : 0;
        }
    int zero_rhs = 1;
    for (size_t i = 0; i < N; i++)
        if (v[i].n) zero_rhs = 0;
    if (!rc && zero_rhs) {
        /* a zero right-hand side (a row of zeros): y = 0 without a solve */
        for (size_t i = 0; !rc && i < N; i++) rc = big_set_si(&num[i], 0);
        if (!rc) rc = big_set_si(den, 1);
    } else if (!rc) {
        rc = padic_solve(num, den, &singular, M, v, N, 1);
    }
    if (!rc && singular) rc = EXACTREF_DOMAIN; /* the block is positive definite */
    for (size_t a = 0; M && a < N * N; a++) big_free(&M[a]);
    free(M);
    big_free(&t);
    return rc;
}

/* den d 2**-E = a_bb den - Re(v^H num): the pivot after the block of order b, from its solve */
static int pivot_of(bigint *d, const cmat *A, size_t b, int64_t E, const bigint *num, const bigint *den, const bigint *v) {
    size_t N = b * (size_t)A->P;
    bigint t;
    big_init(&t);
    int rc = int_of(&t, AT(A, b, b, 0), E);
    if (!rc) rc = big_mul(d, &t, den);
    for (size_t i = 0; !rc && i < N; i++) {
        if ((rc = big_mul(&t, &v[i], &num[i]))) break;
        t.neg = t.n ? !t.neg : 0;
        rc = big_add(d, d, &t);
    }
    big_free(&t);
    return rc;
}

/* *sign: the sign of the pivot after the leading block of order m (positive definite), exactly, by the p-adic solve */
static int pivot_exact(int *sign, const cmat *A, size_t m) {
    if (!m) {
        *sign = dyad_sign(AT(A, 0, 0, 0));
        return 0;
    }
    size_t N = m * (size_t)A->P;
    int64_t E = least_exponent(A, m + 1);
    bigint *v = calloc(N + 1, sizeof *v), *num = calloc(N + 1, sizeof *num), den, d;
    big_init(&den);
    big_init(&d);
    int rc = (v && num) ? 0 : EXACTREF_NOMEM;
    for (size_t a = 0; v && num && a < N; a++) big_init(&v[a]), big_init(&num[a]);
    if (!rc) rc = block_solve(num, &den, v, A, m, E);
    if (!rc) rc = pivot_of(&d, A, m, E, num, &den, v);
    if (!rc) *sign = !d.n ? 0 : d.neg ? -1 : 1;
    for (size_t a = 0; v && num && a < N; a++) big_free(&v[a]), big_free(&num[a]);
    free(v);
    free(num);
    big_free(&den);
    big_free(&d);
    return rc;
}

/* *ok and the enclosure (Lt, W, rad: m x m) of the leading block of order m at L limbs */
static int block_enclosure(imat *Lt, imat *W, ub *rad, int *ok, const cmat *A, size_t m, int L) {
    cmat B = {0, 0, NULL};
    int rc = lead_block(&B, A, m);
    if (!rc) rc = factor_enclosure(Lt, W, rad, ok, &B, L);
    cmat_free(&B);
    return rc;
}

/* The procedure, after the whole matrix's enclosure failed at L0 limbs: *status the first leading minor that is not
   positive (1-based), or 0 where A is positive definite; where a whole-matrix enclosure held (at *Lw limbs, else 0)
   Lt, W, and rad hold it. *tried gains a bit for each limb count whose whole-matrix enclosure ran. */
static int definiteness(int *status, int *Lw, imat *Lt, imat *W, ub *rad, uint64_t *tried, const cmat *A, int L0) {
    size_t n = A->n, q = 0;
    int L = L0, rc = 0;
    *status = 0;
    *Lw = 0;
    dyad *thr = calloc(n + 1, sizeof *thr);
    ub *br = calloc(n * n + 1, sizeof *br);
    if (!thr || !br) rc = EXACTREF_NOMEM;
    for (size_t j = 0; thr && j < n; j++) dyad_init(&thr[j]);
    for (size_t j = 0; !rc && j < n; j++)
        if (!(rc = dyad_copy(&thr[j], AT(A, j, j, 0))) && thr[j].m.n) thr[j].e -= DOUBT;
    while (!rc && q < n && !*status) {
        size_t kd = n;
        if ((rc = scan_pivots(&kd, A, q, L, thr))) break;
        if (kd == n) {
            /* no doubtful pivot: the whole matrix's bound failed, so with more limbs (step 1), else pivot by pivot */
            if (2 * L <= CAP_LIMBS) {
                int ok = 0;
                L *= 2;
                *tried |= (uint64_t)1 << L;
                imat_free(Lt);
                imat_free(W);
                if ((rc = factor_enclosure(Lt, W, rad, &ok, A, L))) break;
                if (ok) {
                    *Lw = L;
                    q = n;
                }
                continue;
            }
            kd = q;
        }
        /* the largest m in [q, kd] whose leading block encloses: kd, else by bisection */
        imat Bt, BW;
        imat_clear(&Bt);
        imat_clear(&BW);
        int found = 0;
        size_t m = kd;
        if (!m) {
            found = 1;
        } else {
            int ok = 0;
            if ((rc = block_enclosure(&Bt, &BW, br, &ok, A, m, L))) break;
            if (ok) {
                found = 1;
            } else {
                imat_free(&Bt);
                imat_free(&BW);
                size_t lo = q, hi = kd; /* hi fails; lo is to be tried (0 holds) */
                int lo_ok = q == 0;
                while (!rc && hi - lo > 1) {
                    size_t mid = lo + (hi - lo) / 2;
                    imat T1, T2;
                    if ((rc = block_enclosure(&T1, &T2, br, &ok, A, mid, L))) break;
                    imat_free(&T1);
                    imat_free(&T2);
                    if (ok) lo = mid, lo_ok = 1;
                    else hi = mid;
                }
                if (!rc && !lo_ok && lo > 0 && !(rc = block_enclosure(&Bt, &BW, br, &ok, A, lo, L))) {
                    lo_ok = ok;
                    if (!ok) {
                        imat_free(&Bt);
                        imat_free(&BW);
                    }
                }
                if (!rc && lo_ok) {
                    m = lo;
                    found = 1;
                    if (m && !Bt.rows && (rc = block_enclosure(&Bt, &BW, br, &ok, A, m, L))) break;
                }
            }
        }
        if (rc) break;
        int verdict = 0;
        if (found) {
            q = m; /* the block of order m is positive definite (its enclosure proves it) */
            if (!m) verdict = dyad_sign(AT(A, 0, 0, 0)) > 0 ? 1 : -1;
            else rc = pivot_enclose(&verdict, A, m, &Bt, &BW, br);
        } else if (2 * L <= CAP_LIMBS) {
            L *= 2; /* nothing above q encloses: more limbs, and the scan again from q */
            imat_free(&Bt);
            imat_free(&BW);
            continue;
        } else {
            m = q; /* at the cap: each pivot exactly in turn */
        }
        imat_free(&Bt);
        imat_free(&BW);
        if (rc) break;
        if (!verdict) {
            int sign = 0;
            if ((rc = pivot_exact(&sign, A, m))) break;
            verdict = sign > 0 ? 1 : -1;
        }
        if (verdict < 0) *status = (int)m + 1;
        else q = m + 1;
    }
    for (size_t j = 0; thr && j < n; j++) dyad_free(&thr[j]);
    free(thr);
    free(br);
    return rc;
}

/* the ladder's next precision after p: doubling, past the limb counts the definiteness procedure already ran */
static int64_t next_rung(int64_t p, uint64_t tried) {
    do p *= 2;
    while (p <= CP_CAP && tried >> LIMBS(p) & 1);
    return p;
}

/* Prices in millionths of the first rung's time on the same matrix: a rung at 8, 16, and 32 limbs (rbf_rungs.log:
   2.4 and 8.8 times the first, and the 16-to-8 ratio once more), and the p-adic solve of one column of order n'
   (a complex column's real form doubles it) on a matrix of order n, EXACT_MICRO (n' / n)**3 (f9_exact.log). */
#define EXACT_MICRO 4500000
static uint64_t rung_price(int limbs) { return limbs <= 8 ? 2400000 : limbs <= 16 ? 8800000 : 32000000; }
static uint64_t exact_price(size_t n, size_t order) {
    uint64_t c = EXACT_MICRO;
    for (int a = 0; a < 3; a++) c = c * order / n;
    return c;
}

/* the slot's value: the signed root of num / den, rounded by Lemma R */
static int root_store(cref *x, size_t slot, int neg, const dyad *num, const dyad *den) {
    unsigned char fl, md[ENTRY_WIDTH], enc1[16];
    int rc = root_offset_store(enc1, &fl, md, 0, &x->out.f, x->size, x->rnd, x->ovf, NULL, neg, num, den, x->rnd == ROUND_TOWARD_NEGATIVE);
    if (!rc) {
        memcpy(x->enc + slot * x->size, enc1, x->size);
        x->entries[slot].flag = fl;
        memcpy(x->entries[slot].mid, md, ENTRY_WIDTH);
    }
    return rc;
}

/* the slot's value: a diagonal's imaginary part, +0 in L or U (a real root's in every rounding mode); with upper the
   kernel holds U's conjugate, so -0 */
static int zero_store_f(cref *x, size_t slot) {
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    int rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, x->upper);
    if (!rc) rc = entry_value(&x->entries[slot], VALUE_FINITE, 0, &zero, 0);
    if (!rc) bytes_store(x->enc + slot * x->size, x->size, &bits);
    big_free(&bits);
    big_free(&zero);
    return rc;
}

/* Column j's entries in the rows marked, exactly (A positive definite): with A_j y = v (the leading block's p-adic
   solve; none for column 0) on the integers 2**-E scales A to, the pivot d = a_jj - v^H y and t_i = a_ij - a_i y, so
   l_jj = sqrt(d) and l_ij = t_i / sqrt(d), each part the signed root of t**2 2**E / (den d den) by Lemma R. */
static int column_exact(cref *x, size_t m, const cmat *A, size_t j, const unsigned char *rows) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P, N = j * P;
    int64_t E = least_exponent(A, n);
    bigint *v = calloc(N + 1, sizeof *v), *num = calloc(N + 1, sizeof *num), den, D, T, t, u, w;
    bigint *bs[] = {&den, &D, &T, &t, &u, &w};
    for (size_t a = 0; a < 6; a++) big_init(bs[a]);
    dyad dn, dd;
    dyad_init(&dn);
    dyad_init(&dd);
    int rc = (v && num) ? 0 : EXACTREF_NOMEM;
    for (size_t a = 0; v && num && a < N; a++) big_init(&v[a]), big_init(&num[a]);
    if (!rc && j) rc = block_solve(num, &den, v, A, j, E);
    else if (!rc) rc = big_set_si(&den, 1);
    if (!rc) rc = pivot_of(&D, A, j, E, num, &den, v);
    if (!rc && (!D.n || D.neg)) rc = EXACTREF_DOMAIN; /* A is positive definite */
    /* the roots' denominator den D */
    if (!rc && !(rc = big_mul(&w, &den, &D))) rc = dyad_from_big(&dd, &w, 0);
    for (size_t i = j; !rc && i < n; i++) {
        if (!rows[i]) continue;
        for (size_t q = 0; !rc && q < P; q++) {
            size_t slot = m * cells + (i * n + j) * P + q;
            if (i == j) {
                /* l_jj**2 = D 2**E / den */
                if (q == 1) {
                    rc = zero_store_f(x, slot);
                    continue;
                }
                dyad den1;
                dyad_init(&den1);
                if (!(rc = dyad_from_big(&dn, &D, E)) && !(rc = dyad_from_big(&den1, &den, 0))) rc = root_store(x, slot, 0, &dn, &den1);
                dyad_free(&den1);
                continue;
            }
            /* T = a_ij den - part q of sum_k a_ik y_k num (Re: ar yr - ai yi; Im: ar yi + ai yr) */
            if ((rc = int_of(&t, AT(A, i, j, (int)q), E)) || (rc = big_mul(&T, &t, &den))) break;
            for (size_t k = 0; !rc && k < j; k++)
                for (size_t a = 0; !rc && a < P; a++) {
                    /* a = 0: ar times (yr or yi); a = 1: ai times (yi, negated, or yr) */
                    size_t ap = a, yp = P == 1 ? 0 : (q == 0 ? a : 1 - a);
                    if ((rc = int_of(&u, AT(A, i, k, (int)ap), E)) || (rc = big_mul(&u, &u, &num[yp * j + k]))) break;
                    if (!(P == 2 && q == 0 && a == 1)) u.neg = u.n ? !u.neg : 0;
                    rc = big_add(&T, &T, &u);
                }
            if (rc) break;
            int neg = T.neg != 0;
            if (!(rc = big_mul(&t, &T, &T)) && !(rc = dyad_from_big(&dn, &t, E))) rc = root_store(x, slot, neg, &dn, &dd);
        }
    }
    for (size_t a = 0; v && num && a < N; a++) big_free(&v[a]), big_free(&num[a]);
    free(v);
    free(num);
    for (size_t a = 0; a < 6; a++) big_free(bs[a]);
    dyad_free(&dn);
    dyad_free(&dd);
    return rc;
}

/* Column j's open entries taken exactly, if any */
static int column_take(cref *x, size_t m, const cmat *A, size_t j, const unsigned char *nz, unsigned char *done, size_t *open, unsigned char *rows) {
    size_t n = x->n, count = 0;
    for (size_t i = 0; i < n; i++) {
        rows[i] = i >= j && nz[i * n + j] && !done[i * n + j];
        count += rows[i];
    }
    if (!count) return 0;
    int rc = column_exact(x, m, A, j, rows);
    for (size_t i = 0; !rc && i < n; i++)
        if (rows[i]) done[i * n + j] = 1;
    if (!rc) *open -= count;
    return rc;
}

/* After a rung: column 0's open entries directly, then the other open columns' exact solves where they cost no more
   than the next rung (pnext; past the cap, always). Short candidates take no route of their own: a near-short value
   can stay one for several rungs, so only the whole check decides them. */
static int exact_choice(cref *x, size_t m, const cmat *A, const unsigned char *nz, unsigned char *done, size_t *open, int64_t pnext) {
    size_t n = x->n;
    unsigned char *rows = malloc(n + 1);
    int rc = rows ? 0 : EXACTREF_NOMEM;
    if (!rc) rc = column_take(x, m, A, 0, nz, done, open, rows);
    uint64_t cost = 0;
    for (size_t j = 1; !rc && *open && j < n; j++)
        for (size_t i = j; i < n; i++)
            if (nz[i * n + j] && !done[i * n + j]) {
                cost += exact_price(n, j * (size_t)x->parts);
                break;
            }
    if (!rc && *open && (pnext > CP_CAP || cost <= rung_price(LIMBS(pnext))))
        for (size_t j = 1; !rc && *open && j < n; j++) rc = column_take(x, m, A, j, nz, done, open, rows);
    free(rows);
    return rc;
}

/* ------------------------------------------------------------------ short exact values (proofs/cholesky.md, The
   reference output: exact by structure, and the whole check)

   An interval holding a value of 128 bits or fewer is never decided by a rung (an entry's midpoint must hold such a
   value exactly). Where the exact value is short, that value is found as the interval's only short value, and a
   whole candidate is checked exactly: C C^H = A for the factor (C lower with a positive diagonal is then the factor,
   by uniqueness), C^H G C = Phi*(tril(C^H gL)) for the gradient (C invertible). */

/* *kind: 1 where [lo, hi] holds exactly one value of 128 bits or fewer and not 0 (*c that value: lo rounded up to
   128 bits equals hi rounded down), 2 where it holds 0 (*c = 0), else 0 */
static int short_candidate(dyad *c, int *kind, const dyad *lo, const dyad *hi, dyad *t) {
    *kind = 0;
    if (dyad_sign(lo) <= 0 && dyad_sign(hi) >= 0) {
        *kind = 2;
        return dyad_set_si(c, 0, 0);
    }
    int rc = dyad_rnd(c, lo, 128, 1);
    if (!rc) rc = dyad_rnd(t, hi, 128, 0);
    if (!rc && dyad_cmp(c, t) == 0) *kind = 1;
    return rc;
}

/* the exact dyadic c rounded once to f, its encoding at enc and its entry (an exact zero takes zero_neg's sign) */
static int exact_store(unsigned char *enc, entry *e, size_t size, const floatfmt *f, int rnd, int ovf, const dyad *c, int zero_neg) {
    bigint bits, num, den, one;
    big_init(&bits);
    big_init(&num);
    big_init(&den);
    big_init(&one);
    int rc;
    if (!c->m.n) {
        rc = floatfmt_special(&bits, f, ENCODING_ZERO, zero_neg);
        if (!rc) rc = entry_value(e, VALUE_FINITE, 0, &one, 0);
    } else {
        bigint mag = big_magnitude(&c->m);
        int neg = c->m.neg != 0;
        rc = big_set_si(&one, 1);
        if (!rc) rc = c->e >= 0 ? big_shl(&num, &mag, c->e) : big_copy(&num, &mag);
        if (!rc) rc = c->e >= 0 ? big_copy(&den, &one) : big_shl(&den, &one, -c->e);
        if (!rc) rc = floatfmt_encode_ratio(&bits, f, neg, &num, &den, rnd, ovf);
        if (!rc) rc = entry_ratio(e, neg, &num, &den);
    }
    if (!rc) bytes_store(enc, size, &bits);
    big_free(&bits);
    big_free(&num);
    big_free(&den);
    big_free(&one);
    return rc;
}

static int part_nonzero(const cmat *M, size_t i, size_t j) {
    for (int q = 0; q < M->P; q++)
        if (AT(M, i, j, q)->m.n) return 1;
    return 0;
}

/* (re, im) += op(a) b exactly, a and b complex entries (P parts) and op conjugation where conj */
static int cmac(dyad *re, dyad *im, const dyad *a, const dyad *b, int P, int conj, dyad *t, dyad *u) {
    int rc = dyad_mul_exact(t, &a[0], &b[0]);
    if (!rc) rc = dyad_add_exact(re, re, t);
    if (rc || P == 1) return rc;
    /* Re: ar br -+ ai bi; Im: ar bi +- ai br (conj: Re + ai bi, Im - ai br) */
    if (!(rc = dyad_mul_exact(t, &a[1], &b[1])) && !conj) rc = dyad_neg(t, t);
    if (!rc) rc = dyad_add_exact(re, re, t);
    if (!rc) rc = dyad_mul_exact(t, &a[0], &b[1]);
    if (!rc) rc = dyad_add_exact(im, im, t);
    if (!rc && !(rc = dyad_mul_exact(u, &a[1], &b[0])) && conj) rc = dyad_neg(u, u);
    if (!rc) rc = dyad_add_exact(im, im, u);
    return rc;
}

/* each column k's rows r >= k with C_rk nonzero: start[k] .. start[k + 1] in rows */
static int column_lists(size_t **start, size_t **rows, const cmat *C) {
    size_t n = C->n, nnz = 0;
    for (size_t r = 0; r < n; r++)
        for (size_t k = 0; k <= r; k++) nnz += part_nonzero(C, r, k);
    *start = malloc((n + 1) * sizeof **start);
    *rows = malloc((nnz + 1) * sizeof **rows);
    if (!*start || !*rows) return EXACTREF_NOMEM;
    size_t at = 0;
    for (size_t k = 0; k < n; k++) {
        (*start)[k] = at;
        for (size_t r = k; r < n; r++)
            if (part_nonzero(C, r, k)) (*rows)[at++] = r;
    }
    (*start)[n] = at;
    return 0;
}

/* *ok: whether C C^H = A on the lower triangle exactly, C lower with a positive real diagonal (A's diagonal imaginary
   parts read as 0) */
static int factor_check(int *ok, const cmat *C, const cmat *A) {
    size_t n = C->n, *start = NULL, *rows = NULL;
    int P = C->P;
    *ok = 0;
    for (size_t j = 0; j < n; j++)
        if (dyad_sign(AT(C, j, j, 0)) <= 0 || (P == 2 && AT(C, j, j, 1)->m.n)) return 0;
    dyad re, im, t, u;
    dyad *ds[] = {&re, &im, &t, &u};
    for (size_t a = 0; a < 4; a++) dyad_init(ds[a]);
    int rc = column_lists(&start, &rows, C), good = 1;
    /* (C C^H)_ij = sum_k C_ik conj(C_jk): k over column k's rows holding both i and j */
    for (size_t i = 0; !rc && good && i < n; i++)
        for (size_t j = 0; !rc && good && j <= i; j++) {
            if ((rc = dyad_set_si(&re, 0, 0)) || (rc = dyad_set_si(&im, 0, 0))) break;
            for (size_t k = 0; !rc && k <= j; k++) {
                if (!part_nonzero(C, j, k) || !part_nonzero(C, i, k)) continue;
                /* conj(C_jk) C_ik */
                rc = cmac(&re, &im, AT(C, j, k, 0), AT(C, i, k, 0), P, 1, &t, &u);
            }
            if (rc) break;
            if (dyad_cmp(&re, AT(A, i, j, 0))) good = 0;
            if (P == 2 && (i == j ? im.m.n != 0 : dyad_cmp(&im, AT(A, i, j, 1)) != 0)) good = 0;
        }
    if (!rc) *ok = good;
    for (size_t a = 0; a < 4; a++) dyad_free(ds[a]);
    free(start);
    free(rows);
    return rc;
}

/* *ok: whether C^H G C = Phi*(tril(C^H gL)) exactly (G full, gL lower), C lower and invertible: then G is the
   gradient for the factor C */
static int grad_check(int *ok, const cmat *C, const cmat *G, const cmat *gL) {
    size_t n = C->n, *start = NULL, *rows = NULL;
    int P = C->P;
    *ok = 0;
    cmat T = {0, 0, NULL}, Pm = {0, 0, NULL};
    dyad re, im, t, u;
    dyad *ds[] = {&re, &im, &t, &u};
    for (size_t a = 0; a < 4; a++) dyad_init(ds[a]);
    int rc = column_lists(&start, &rows, C), good = 1;
    if (!rc) rc = cmat_init(&T, n, P);
    if (!rc) rc = cmat_init(&Pm, n, P);
    /* T_kl = sum_(r >= k) conj(C_rk) gL_rl (k >= l) */
    for (size_t k = 0; !rc && k < n; k++)
        for (size_t l = 0; !rc && l <= k; l++)
            for (size_t a = start[k]; !rc && a < start[k + 1]; a++) {
                size_t r = rows[a];
                rc = cmac(AT(&T, k, l, 0), P == 2 ? AT(&T, k, l, 1) : &im, AT(C, r, k, 0), AT(gL, r, l, 0), P, 1, &t, &u);
            }
    /* Pm = C^H G: Pm_kj = sum_r conj(C_rk) G_rj */
    for (size_t k = 0; !rc && k < n; k++)
        for (size_t j = 0; !rc && j < n; j++)
            for (size_t a = start[k]; !rc && a < start[k + 1]; a++) {
                size_t r = rows[a];
                rc = cmac(AT(&Pm, k, j, 0), P == 2 ? AT(&Pm, k, j, 1) : &im, AT(C, r, k, 0), AT(G, r, j, 0), P, 1, &t, &u);
            }
    /* (Pm C)_kl = sum_j Pm_kj C_jl against M2_kl = T'_kl / 2 */
    for (size_t k = 0; !rc && good && k < n; k++)
        for (size_t l = 0; !rc && good && l < n; l++) {
            if ((rc = dyad_set_si(&re, 0, 0)) || (rc = dyad_set_si(&im, 0, 0))) break;
            for (size_t a = start[l]; !rc && a < start[l + 1]; a++) {
                size_t j = rows[a];
                rc = cmac(&re, &im, AT(&Pm, k, j, 0), AT(C, j, l, 0), P, 0, &t, &u);
            }
            if (rc) break;
            /* 2 (Pm C)_kl = T_kl (k >= l) or conj(T_lk) */
            if (re.m.n) re.e += 1;
            if (im.m.n) im.e += 1;
            const dyad *tr = k >= l ? AT(&T, k, l, 0) : AT(&T, l, k, 0);
            if (dyad_cmp(&re, tr)) good = 0;
            if (P == 2) {
                const dyad *ti = k >= l ? AT(&T, k, l, 1) : AT(&T, l, k, 1);
                if (k < l) {
                    if ((rc = dyad_neg(&t, ti))) break;
                    ti = &t;
                }
                if (dyad_cmp(&im, ti)) good = 0;
            }
        }
    if (!rc) *ok = good;
    for (size_t a = 0; a < 4; a++) dyad_free(ds[a]);
    cmat_free(&T);
    cmat_free(&Pm);
    free(start);
    free(rows);
    return rc;
}

/* Exact by structure: a row with no entry left of the diagonal in the pattern has the pivot a_jj exactly, so
   l_jj = sqrt(a_jj), where every such pivot is positive (else the definiteness procedure names the minor). */
static int structure_diagonal(cref *x, size_t m, const cmat *A, const unsigned char *nz, unsigned char *done, size_t *open) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P;
    for (size_t j = 0; j < n; j++) {
        int alone = 1;
        for (size_t k = 0; alone && k < j; k++) alone = !nz[j * n + k];
        if (alone && dyad_sign(AT(A, j, j, 0)) <= 0) return 0;
    }
    dyad one;
    dyad_init(&one);
    int rc = dyad_set_si(&one, 1, 0);
    for (size_t j = 0; !rc && j < n; j++) {
        int alone = 1;
        for (size_t k = 0; alone && k < j; k++) alone = !nz[j * n + k];
        if (!alone || done[j * n + j]) continue;
        size_t slot = m * cells + (j * n + j) * P;
        rc = root_store(x, slot, 0, AT(A, j, j, 0), &one);
        if (!rc && P == 2) rc = zero_store_f(x, slot + 1);
        if (!rc) {
            done[j * n + j] = 1;
            (*open)--;
        }
    }
    dyad_free(&one);
    return rc;
}

/* After a rung (L, rad): each entry's short candidate; where every entry has one (or holds 0), the candidate factor
   checked whole, deciding every open entry */
static int candidates_forward(cref *x, size_t m, const cmat *A, const cmat *L, const cmat *rad, const unsigned char *nz, unsigned char *done,
                              size_t *open) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P;
    cmat C = {0, 0, NULL};
    dyad lo, hi, t;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&t);
    int rc = cmat_init(&C, n, x->parts), complete = 1;
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++) {
            if (!nz[i * n + j]) continue;
            for (size_t q = 0; !rc && q < P; q++) {
                int kind = 2;
                if (!(i == j && q == 1)) {
                    if ((rc = dyad_neg(&t, AT(rad, i, j, 0))) || (rc = dyad_add_exact(&lo, AT(L, i, j, (int)q), &t)) ||
                        (rc = dyad_add_exact(&hi, AT(L, i, j, (int)q), AT(rad, i, j, 0))))
                        break;
                    if ((rc = short_candidate(AT(&C, i, j, (int)q), &kind, &lo, &hi, &t))) break;
                }
                if (!kind) complete = 0;
            }
        }
    int ok = 0;
    if (!rc && complete) rc = factor_check(&ok, &C, A);
    for (size_t i = 0; !rc && ok && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++) {
            if (!nz[i * n + j] || done[i * n + j]) continue;
            for (size_t q = 0; !rc && q < P; q++) {
                size_t slot = m * cells + (i * n + j) * P + q;
                /* an exact zero's sign: zero_signs sets those below the diagonal; a diagonal's imaginary part is +0 (-0 in
                   the kernel with upper, U's conjugate) */
                rc = exact_store(x->enc + slot * x->size, &x->entries[slot], x->size, &x->out.f, x->rnd, x->ovf, AT(&C, i, j, (int)q),
                                 i == j ? x->upper : x->rnd == ROUND_TOWARD_NEGATIVE);
            }
            done[i * n + j] = 1;
            (*open)--;
        }
    cmat_free(&C);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&t);
    return rc;
}

/* One batch m. */
/* The exact zeros' IEEE 754 signs below the diagonal (proofs/cholesky.md, Signed zeros), column by column: with
   l_jj > 0, l_ij = (a_ij - sum_(k<j) l_ik conj(l_jk)) / l_jj takes its exact zero sum's sign, the rounding's where a term
   is nonzero, else -0 where every term is -0 (toward -inf: where any is). The terms per part: a_ij's part, then
   -lr_ik lr_jk and -li_ik li_jk (real part), or -li_ik lr_jk and +lr_ik li_jk (imaginary part). With upper, U's own
   imaginary terms are these negated and the kernel holds U's conjugate: the same rule with the rounding's sign and the
   two zero-term rules exchanged. Per row and part, bit k marks l_ik nonzero (nz) and l_ik's sign (sg). */
static int zero_signs(cref *x, size_t m) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P, W = (n + 63) / 64;
    int64_t sbit = x->out.f.exp_bits + x->out.f.man_bits; /* the encoding's sign bit */
    uint64_t *nz = calloc(2 * P * n * W + 1, sizeof *nz), *sg = nz ? nz + P * n * W : NULL;
    /* the pairs (part of l_ik, part of l_jk, subtracted) of each part's product terms */
    static const int pairs[2][2][3] = {{{0, 0, 1}, {1, 1, 1}}, {{1, 0, 1}, {0, 1, 0}}};
    entry ez;
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    value v;
    dyad_init(&v.v);
    int rc = nz ? entry_value(&ez, VALUE_FINITE, 0, &zero, 0) : EXACTREF_NOMEM, down = x->rnd == ROUND_TOWARD_NEGATIVE;
#define BITS(b, q, i) ((b) + ((size_t)(q) * n + (i)) * W)
    for (size_t j = 0; !rc && j < n; j++)
        for (size_t i = j + 1; !rc && i < n; i++)
            for (size_t q = 0; !rc && q < P; q++) {
                size_t slot = m * cells + (i * n + j) * P + q, full = j / 64;
                unsigned char *enc = x->enc + slot * x->size;
                uint64_t bit = (uint64_t)1 << (j % 64), last = bit - 1;
                if (memcmp(&x->entries[slot], &ez, sizeof ez)) {
                    BITS(nz, q, i)[full] |= bit;
                    if ((enc[sbit / 8] >> (sbit % 8)) & 1) BITS(sg, q, i)[full] |= bit;
                    continue;
                }
                if ((rc = part_read(&v, &x->in, x->A, slot, x->a_big))) break;
                int dn = q == 1 && x->upper ? !down : down, any = v.v.m.n != 0, every = v.neg, some = v.neg;
                for (size_t t = 0; t < P; t++) {
                    const int *pr = pairs[q][t];
                    const uint64_t *na = BITS(nz, pr[0], i), *nb = BITS(nz, pr[1], j), *sa = BITS(sg, pr[0], i), *sb = BITS(sg, pr[1], j);
                    uint64_t flip = pr[2] ? ~(uint64_t)0 : 0;
                    for (size_t w = 0; w < full || (w == full && last); w++) {
                        uint64_t mk = w < full ? ~(uint64_t)0 : last, neg = (sa[w] ^ sb[w] ^ flip) & mk;
                        any |= (na[w] & nb[w] & mk) != 0;
                        some |= neg != 0;
                        every &= neg == mk;
                    }
                }
                int neg = any ? dn : dn ? some : every;
                if (neg) BITS(sg, q, i)[full] |= bit;
                if (!(rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, neg))) bytes_store(enc, x->size, &bits);
            }
#undef BITS
    free(nz);
    big_free(&bits);
    big_free(&zero);
    dyad_free(&v.v);
    return rc;
}

int cref_tile(cref *x, size_t m) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P;
    cmat A = {0, 0, NULL}, L = {0, 0, NULL}, rad = {0, 0, NULL};
    int rc = cmat_init(&A, n, x->parts);
    if (!rc) rc = cmat_init(&L, n, x->parts);
    if (!rc) rc = cmat_init(&rad, n, 1);
    unsigned char *nz = malloc((n * n) > 0 ? n * n : 1), *done = calloc((n * n) > 0 ? n * n : 1, 1);
    if (!rc && (!nz || !done)) rc = EXACTREF_NOMEM;
    value v;
    dyad_init(&v.v);
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    dyad lo, hi, t;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&t);
    int nonfinite = 0;
    /* A's lower triangle; the diagonal's imaginary parts not read */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++)
            for (int q = 0; !rc && q < (int)P; q++) {
                if (i == j && q == 1) {
                    rc = dyad_set_si(AT(&A, i, j, q), 0, 0);
                    continue;
                }
                if ((rc = part_read(&v, &x->in, x->A, m * cells + (i * n + j) * P + (size_t)q, x->a_big))) break;
                if (v.kind != VALUE_FINITE) nonfinite = 1;
                else rc = dyad_copy(AT(&A, i, j, q), &v.v);
            }
    size_t open = 0;
    if (!rc && !nonfinite) {
        pattern(nz, &A);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j <= i; j++) open += nz[i * n + j];
    }
    /* exact by structure, before any enclosure */
    if (!rc && !nonfinite && open) rc = structure_diagonal(x, m, &A, nz, done, &open);
    /* the enclosure, at growing precision */
    ub *radu = calloc(n * n + 1, sizeof *radu);
    if (!rc && !radu) rc = EXACTREF_NOMEM;
    uint64_t tried = 0;
    int definite = 0;
    for (int64_t p = CP0; !rc && !nonfinite && open && p <= CP_CAP; p = next_rung(p, tried)) {
        int ok = 0, Lp = LIMBS(p);
        imat Lt, W;
        tried |= (uint64_t)1 << Lp;
        rc = factor_enclosure(&Lt, &W, radu, &ok, &A, Lp);
        if (!rc && !ok && !definite) {
            /* not yet known positive definite: the definiteness procedure */
            int st = 0, Lw = 0;
            rc = definiteness(&st, &Lw, &Lt, &W, radu, &tried, &A, Lp);
            if (!rc && st) {
                x->status[m] = st;
                open = 0;
            }
            definite = 1;
            ok = Lw > 0;
        }
        definite |= ok;
        if (!rc && ok) {
            rc = cmat_of_im(&L, &Lt);
            for (size_t a = 0; !rc && a < n * n; a++) rc = ub_to_dyad(&rad.v[a], radu[a]);
        }
        imat_free(&Lt);
        imat_free(&W);
        for (size_t i = 0; !rc && ok && i < n; i++)
            for (size_t j = 0; !rc && j <= i; j++) {
                if (done[i * n + j] || !nz[i * n + j]) continue;
                int decided = 1;
                bigint pbits[2];
                entry pe[2];
                big_init(&pbits[0]);
                big_init(&pbits[1]);
                for (int q = 0; !rc && decided && q < (int)P; q++) {
                    if (i == j && q == 1) {
                        /* a diagonal's imaginary part is +0, a real root's in every rounding mode (-0 in the kernel with upper) */
                        if (!(rc = floatfmt_special(&pbits[q], &x->out.f, ENCODING_ZERO, x->upper))) rc = entry_value(&pe[q], VALUE_FINITE, 0, &zero, 0);
                        continue;
                    }
                    if ((rc = dyad_neg(&t, AT(&rad, i, j, 0))) || (rc = dyad_add_exact(&lo, AT(&L, i, j, q), &t)) ||
                        (rc = dyad_add_exact(&hi, AT(&L, i, j, q), AT(&rad, i, j, 0))))
                        break;
                    int none = 1;
                    if (!holds_short(&lo, &hi, &t) && (rc = interval_rounding(&pbits[q], &pe[q], &none, &x->out.f, x->rnd, x->ovf, &lo, &hi))) break;
                    if (none) decided = 0;
                }
                if (!rc && decided) {
                    for (int q = 0; q < (int)P; q++) {
                        size_t slot = m * cells + (i * n + j) * P + (size_t)q;
                        bytes_store(x->enc + slot * x->size, x->size, &pbits[q]);
                        x->entries[slot] = pe[q];
                    }
                    done[i * n + j] = 1;
                    open--;
                }
                big_free(&pbits[0]);
                big_free(&pbits[1]);
            }
        /* column 0 directly, and exact columns where cheaper than the next rung */
        if (!rc && ok && open && x->status[m] < 0) rc = candidates_forward(x, m, &A, &L, &rad, nz, done, &open);
        if (!rc && open && x->status[m] < 0) rc = exact_choice(x, m, &A, nz, done, &open, next_rung(p, tried));
    }
    free(radu);
    /* any entries still open (the ladder ended early): exactly, by columns */
    if (!rc && !nonfinite && open && x->status[m] < 0) rc = exact_choice(x, m, &A, nz, done, &open, 2 * CP_CAP);
    /* the rest: exact zeros (structure, and the upper triangle), or NaN */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++)
            for (int q = 0; !rc && q < (int)P; q++) {
                size_t slot = m * cells + (i * n + j) * P + (size_t)q;
                if (nonfinite || x->status[m] >= 0) {
                    if (!(rc = floatfmt_encode(&bits, &x->out.f, VALUE_NAN, 0, &zero, 0, x->rnd, x->ovf))) rc = entry_value(&x->entries[slot], VALUE_NAN, 0, &zero, 0);
                    if (!rc) bytes_store(x->enc + slot * x->size, x->size, &bits);
                    continue;
                }
                if (j > i || (!nz[i * n + j])) {
                    /* the upper triangle is +0 (PyTorch's factor; with upper the kernel holds its conjugate, so the imaginary
                       parts are -0), and a structural zero is a zero (its sign below) */
                    if (!(rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, j > i && q == 1 && x->upper))) rc = entry_value(&x->entries[slot], VALUE_FINITE, 0, &zero, 0);
                    if (!rc) bytes_store(x->enc + slot * x->size, x->size, &bits);
                } else if (!done[i * n + j]) {
                    rc = EXACTREF_DOMAIN; /* unreachable: every entry is decided above */
                }
            }
    if (!rc && !nonfinite && x->status[m] < 0) rc = zero_signs(x, m);
    dyad_free(&v.v);
    big_free(&bits);
    big_free(&zero);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&t);
    cmat_free(&A);
    cmat_free(&L);
    cmat_free(&rad);
    free(nz);
    free(done);
    return rc;
}

/* ------------------------------------------------------------------ the forward bound (proofs/cholesky.md, The tolerance)

   Lemma Fb with the reference's rounded factor Lr as the base: an implementation's L' has L' L'^H = Lr Lr^H + (R0 + R'),
   R0 = A - Lr Lr^H exactly and |R'| <= B(|L'|) by Lemma Rc (any order, which holds every normal output too). Pass 1
   takes B at the a priori bound |l'_ik| <= sqrt(w_i), w_i bounding the row's sum of squares from its diagonal step;
   pass 2 at |Lr| + rad1. Then each element's interval Lr +- rad through the final rounding. */

void ctol_free(ctol *x) {
    dyad_free(&x->kq);
    free(x->A);
    free(x->R);
    free(x->ra);
    free(x->tol);
    free(x->low);
    free(x->high);
    free(x->flags);
    memset(x, 0, sizeof *x);
}

int ctol_init(ctol *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, const partfmt *f64, const floatfmt *compute, int flush,
              int rnd, int ovf, const unsigned char *A, int a_big, const unsigned char *R, int r_big, const unsigned char *ra, int ra_big, int64_t ulps_num,
              int64_t ulps_den) {
    memset(x, 0, sizeof *x);
    dyad_init(&x->kq);
    dyad rcp_unused;
    dyad_init(&rcp_unused);
    int qrc = ccheck_quotient(&x->kq, &rcp_unused, compute, ulps_num, ulps_den);
    dyad_free(&rcp_unused);
    if (qrc) return qrc;
    x->count = count, x->n = n, x->parts = parts, x->flush = flush, x->rnd = rnd, x->ovf = ovf, x->in = *in, x->out = *out, x->f64 = *f64, x->c = *compute;
    x->a_big = a_big, x->r_big = r_big, x->ra_big = ra_big;
    size_t P = (size_t)parts, cells = count * n * n * P;
    x->A = malloc(cells * part_size(in) + 1);
    x->R = malloc(cells * part_size(out) + 1);
    x->ra = ra ? malloc(cells * part_size(f64) + 1) : NULL;
    x->tol = calloc(cells ? cells : 1, part_size(f64));
    x->low = calloc(cells ? cells : 1, part_size(out));
    x->high = calloc(cells ? cells : 1, part_size(out));
    x->flags = calloc(cells ? cells : 1, 1);
    if (!x->A || !x->R || (ra && !x->ra) || !x->tol || !x->low || !x->high || !x->flags) {
        ctol_free(x);
        return EXACTREF_NOMEM;
    }
    memcpy(x->A, A, cells * part_size(in));
    memcpy(x->R, R, cells * part_size(out));
    if (ra) memcpy(x->ra, ra, cells * part_size(f64));
    return 0;
}

/* gamma(k) rounded up, for the compute format f */
static int gamma_up(dyad *r, int64_t k, const floatfmt *f) {
    int64_t p = f->man_bits + 1;
    dyad t, one, s;
    dyad_init(&t);
    dyad_init(&one);
    dyad_init(&s);
    int rc = dyad_set_si(&t, k, -p);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = sub_dir(&s, &one, &t, CW, 0);
    if (!rc) rc = dyad_sign(&s) > 0 ? dyad_div(r, &t, &s, CW, 1) : EXACTREF_DOMAIN;
    dyad_free(&t);
    dyad_free(&one);
    dyad_free(&s);
    return rc;
}

/* B (lower, upper bounds) at entry magnitudes M (a real n x n matrix of upper bounds of |l'_ik|): B_ij =
   (gamma(c (j + 2)) + kq') (|a_ij| + rho_ij + sum_k M_ik M_jk) + (c (j + 3)) eta (2 for complex), c = 2 for complex
   parts' sums; with flush 2**(emin + 1) (sum_k M_ik + M_jk) + |a_ij| below 2**emin. */
/* The steps' bounds by Lemma Rc in any order, as upper bounds (full, symmetric), from magnitudes M >= |l'_ik| (lower):
   (gamma(c (j + 2)) + kq) (|A| + M M^T)_ij + 2 c (j + 3) eta, and with flush the terms that may read as zero. */
static int step_bounds(ub *B, const ub *Aabs, const ub *M, size_t n, const floatfmt *f, int flush, int P, const dyad *kq_root) {
    size_t nn = n * n;
    int64_t p = f->man_bits + 1, c = P == 2 ? 2 : 1;
    ub *MM = calloc(nn + 1, sizeof *MM), *pre = flush ? calloc(nn + 1, sizeof *pre) : NULL;
    dyad g, kq;
    dyad_init(&g);
    dyad_init(&kq);
    int rc = (MM && (!flush || pre)) ? 0 : EXACTREF_NOMEM;
    /* the last step's relative part: the larger of the root's (2u + u**2) / (1 - u)**2 and the quotient's, which with a
       reciprocal root within c ulps is ((1 + 2 c u)(1 + u)**2 - 1) / (1 - that) (kq_root, from ccheck_quotient) */
    if (!rc) rc = gamma_up(&kq, 3, f);
    if (!rc && dyad_cmp(kq_root, &kq) > 0) rc = dyad_copy(&kq, kq_root);
    if (!rc) rc = ub_matmul(MM, M, 0, M, 1, n);
    ub eta = ub_make(1, flush ? f->emin : f->emin - p), tiny = ub_make(1, f->emin + 1), lowest = ub_make(1, f->emin);
    /* with flush: row prefix sums of M */
    for (size_t i = 0; !rc && flush && i < n; i++) {
        ub run = {0, 0};
        for (size_t k = 0; k < n; k++) pre[i * n + k] = run = ub_add(run, M[i * n + k]);
    }
    for (size_t j = 0; !rc && j < n; j++) {
        ub gj;
        if ((rc = gamma_up(&g, c * (int64_t)(j + 2), f)) || (rc = dyad_add(&g, &g, &kq, CW, 1)) || (rc = ub_of_dyad(&gj, &g))) break;
        ub et = ub_mul(ub_make((uint64_t)(c * (int64_t)(j + 3) * 2), 0), eta);
        for (size_t i = j; i < n; i++) {
            ub b = ub_add(ub_mul(gj, ub_add(Aabs[i * n + j], MM[i * n + j])), et);
            if (flush) {
                b = ub_add(b, ub_mul(ub_add(pre[i * n + j], pre[j * n + j]), tiny));
                /* a start below the threshold may read as zero: it moves itself */
                if (Aabs[i * n + j].m && ub_le(Aabs[i * n + j], lowest)) b = ub_add(b, Aabs[i * n + j]);
            }
            B[i * n + j] = B[j * n + i] = b;
        }
    }
    dyad_free(&g);
    dyad_free(&kq);
    free(MM);
    free(pre);
    return rc;
}

/* One batch m. */
int ctol_tile(ctol *x, size_t m) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P, nn = n * n;
    cmat A = {0, 0, NULL}, Lr = {0, 0, NULL};
    int rc = cmat_init(&A, n, x->parts);
    if (!rc) rc = cmat_init(&Lr, n, x->parts);
    imat IL, W;
    imat_clear(&IL);
    imat_clear(&W);
    ub *Aabs = calloc(nn + 1, sizeof *Aabs), *R0 = calloc(nn + 1, sizeof *R0), *M = calloc(nn + 1, sizeof *M), *Bm = calloc(nn + 1, sizeof *Bm),
       *Z = calloc(nn + 1, sizeof *Z), *radu = calloc(nn + 1, sizeof *radu);
    if (!rc && (!Aabs || !R0 || !M || !Bm || !Z || !radu)) rc = EXACTREF_NOMEM;
    value v;
    dyad_init(&v.v);
    dyad t, w, lo, hi;
    dyad_init(&t);
    dyad_init(&w);
    dyad_init(&lo);
    dyad_init(&hi);
    int bad = 0, ok = 0, may_nan = 0;
    /* A's lower triangle (|a| + rho into Aabs), and the reference's factor */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++) {
            ub s = {0, 0}, u;
            for (int q = 0; !rc && q < (int)P; q++) {
                size_t at = m * cells + (i * n + j) * P + (size_t)q;
                if (i == j && q == 1) {
                    if (!(rc = dyad_set_si(AT(&A, i, j, q), 0, 0))) rc = dyad_set_si(AT(&Lr, i, j, q), 0, 0);
                    continue;
                }
                if ((rc = part_read(&v, &x->in, x->A, at, x->a_big))) break;
                if (v.kind != VALUE_FINITE) bad = 1;
                else if (!(rc = dyad_copy(AT(&A, i, j, q), &v.v))) {
                    dyad a = v.v;
                    a.m.neg = 0;
                    if (!(rc = ub_of_dyad(&u, &a))) s = ub_add(s, u);
                }
                if (!rc && x->ra) {
                    if ((rc = part_read(&v, &x->f64, x->ra, at, x->ra_big))) break;
                    if (v.kind != VALUE_FINITE) bad = may_nan = 1;
                    else if (!(rc = ub_of_dyad(&u, &v.v))) s = ub_add(s, u);
                }
                if (!rc && (rc = part_read(&v, &x->out, x->R, at, x->r_big))) break;
                if (!rc) {
                    if (v.kind != VALUE_FINITE) bad = 1;
                    else rc = dyad_copy(AT(&Lr, i, j, q), &v.v);
                }
            }
            Aabs[i * n + j] = s;
        }
    if (!rc && !bad) {
        /* R0 = |A - Lr Lr^H| (+ A's radii); W ~ Lr^-1 and Z >= |Lr^-1| */
        if (!(rc = im_init(&IL, n, n, 2, (int)P)) && !(rc = im_of_cmat(&IL, &Lr, 1)) && !(rc = enc_residual(R0, &A, &IL)) && !(rc = imat_tri_inverse(&W, &IL)))
            rc = imat_tri_inverse_bound(Z, &ok, &IL, &W, NULL);
        for (size_t i = 0; !rc && x->ra && i < n; i++)
            for (size_t j = 0; !rc && j <= i; j++)
                for (int q = 0; !rc && q < (int)P; q++) {
                    if (i == j && q == 1) continue;
                    ub u;
                    if (!(rc = part_read(&v, &x->f64, x->ra, m * cells + (i * n + j) * P + (size_t)q, x->ra_big)) && !(rc = ub_of_dyad(&u, &v.v)))
                        R0[i * n + j] = R0[j * n + i] = ub_add(R0[i * n + j], u);
                }
        if (!ok) bad = 1;
        /* pass 1: M_ik = sqrt(w_i), w_i = Aabs_ii / (1 - gamma(c (i + 2)) - gamma(3)) */
        int64_t c = P == 2 ? 2 : 1;
        dyad one, g3, den;
        dyad_init(&one);
        dyad_init(&g3);
        dyad_init(&den);
        if (!rc) rc = dyad_set_si(&one, 1, 0);
        if (!rc) rc = gamma_up(&g3, 3, &x->c);
        for (size_t i = 0; !rc && !bad && i < n; i++) {
            if ((rc = gamma_up(&t, c * (int64_t)(i + 2), &x->c)) || (rc = dyad_add(&t, &t, &g3, CW, 1)) || (rc = sub_dir(&den, &one, &t, CW, 0))) break;
            if (dyad_sign(&den) <= 0) {
                bad = 1;
                break;
            }
            ub wi;
            if ((rc = ub_to_dyad(&w, Aabs[i * n + i])) || (rc = dyad_div(&w, &w, &den, CW, 1)) || (rc = dyad_sqrt(&w, &w, CW, 1)) || (rc = ub_of_dyad(&wi, &w))) break;
            for (size_t k = 0; k <= i; k++) M[i * n + k] = wi;
        }
        dyad_free(&one);
        dyad_free(&g3);
        dyad_free(&den);
        for (int pass = 0; !rc && !bad && pass < 2; pass++) {
            if ((rc = step_bounds(Bm, Aabs, M, n, &x->c, x->flush, (int)P, &x->kq))) break;
            for (size_t a = 0; a < nn; a++) Bm[a] = ub_add(Bm[a], R0[a]);
            if ((rc = enc_fixed(radu, &ok, Bm, &IL, Z)) || !ok) break;
            /* pass 2's magnitudes: |Lr| + rad */
            for (size_t i = 0; !rc && i < n; i++)
                for (size_t k = 0; !rc && k <= i; k++) {
                    ub u;
                    if (!(rc = cabs_up(&t, &Lr, i, k)) && !(rc = ub_of_dyad(&u, &t))) M[i * n + k] = ub_add(u, radu[i * n + k]);
                }
        }
    }
    bigint btol, blow, bhigh, ref;
    big_init(&btol);
    big_init(&blow);
    big_init(&bhigh);
    big_init(&ref);
    size_t osz = part_size(&x->out), fsz = part_size(&x->f64);
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++)
            for (int q = 0; !rc && q < (int)P; q++) {
                size_t slot = m * cells + (i * n + j) * P + (size_t)q;
                if ((rc = bytes_load(&ref, x->R + slot * osz, osz, x->r_big))) break;
                int fl = 0, possible = (bad || !ok) ? FLAG_ANY : 0;
                if ((rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0))) break;
                if (!possible && j <= i && !(i == j && q == 1)) {
                    if ((rc = ub_to_dyad(&w, radu[i * n + j])) || (rc = dyad_neg(&t, &w)) || (rc = dyad_add_exact(&lo, AT(&Lr, i, j, q), &t)) ||
                        (rc = dyad_add_exact(&hi, AT(&Lr, i, j, q), &w)))
                        break;
                } else if (j > i || (i == j && q == 1)) {
                    /* A non-finite stored input makes the whole reference NaN, even
                       here. An ordinary step still writes exactly zero. */
                    possible = may_nan ? FLAG_NAN : 0;
                }
                if ((rc = final_bounds(&btol, &blow, &bhigh, &fl, &x->out.f, &x->f64.f, x->rnd, x->ovf, x->flush, x->c.emin, &lo, &hi, &ref, CW, possible))) break;
                bytes_store(x->tol + slot * fsz, fsz, &btol);
                bytes_store(x->low + slot * osz, osz, &blow);
                bytes_store(x->high + slot * osz, osz, &bhigh);
                x->flags[slot] = (unsigned char)fl;
            }
    big_free(&btol);
    big_free(&blow);
    big_free(&bhigh);
    big_free(&ref);
    dyad_free(&v.v);
    dyad_free(&t);
    dyad_free(&w);
    dyad_free(&lo);
    dyad_free(&hi);
    cmat_free(&A);
    cmat_free(&Lr);
    imat_free(&IL);
    imat_free(&W);
    free(Aabs);
    free(R0);
    free(M);
    free(Bm);
    free(Z);
    free(radu);
    return rc;
}

/* ------------------------------------------------------------------ one sequence, emulated (normal(), cholesky_unblocked)

   Column by column, index order from a_ij, each product rounded then added or fused into the addition, the diagonal's
   root correctly rounded, the others divided by it or multiplied by its rounded reciprocal, every step in the compute
   format by IEEE 754 (emulate.c), each element then rounded to the output. Complex: each part's two real products in
   turn, as the sums are; the real diagonal scales both parts. */

void cemu_free(cemu *x) {
    free(x->A);
    free(x->enc);
    memset(x, 0, sizeof *x);
}

int cemu_init(cemu *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, const floatfmt *compute, int flush, int fma,
              int reciprocal, int rnd, int ovf, const unsigned char *A, int a_big) {
    memset(x, 0, sizeof *x);
    x->count = count, x->n = n, x->parts = parts, x->fma = fma, x->reciprocal = reciprocal, x->rnd = rnd, x->ovf = ovf, x->in = *in, x->out = *out;
    x->cf = *compute, x->a_big = a_big, x->size = part_size(out);
    size_t cells = count * n * n * (size_t)parts;
    x->A = malloc(cells * part_size(in) + 1);
    x->enc = calloc(cells ? cells : 1, x->size);
    if (!x->A || !x->enc) {
        cemu_free(x);
        return EXACTREF_NOMEM;
    }
    memcpy(x->A, A, cells * part_size(in));
    int rc = femu_set(&x->fe, compute, ROUND_NEAREST_EVEN, flush ? FEMU_FLUSH_ARM : 0);
    if (rc) cemu_free(x);
    return rc;
}

/* r = sqrt(a) correctly rounded in the compute format (Lemma R through root.c) */
static int fv_sqrt(fvalue *r, const femu *fe, const floatfmt *f, const fvalue *a) {
    if (a->kind == VALUE_NAN || (a->kind == VALUE_FINITE && a->neg && a->sig)) {
        femu_read(r, fe, VALUE_NAN, 0, 0, 0, fe->emin);
        return 0;
    }
    if (a->kind == VALUE_INFINITE) {
        femu_read(r, fe, VALUE_INFINITE, 0, 0, 0, fe->emin);
        return 0;
    }
    if (!a->sig) {
        femu_read(r, fe, VALUE_FINITE, a->neg, 0, 0, fe->emin);
        return 0;
    }
    dyad num, den;
    dyad_init(&num);
    dyad_init(&den);
    bigint bits, sig;
    big_init(&bits);
    big_init(&sig);
    unsigned char enc[16], fl, md[ENTRY_WIDTH];
    size_t size = (size_t)((f->exp_bits + f->man_bits + 1 + 7) / 8);
    int rc = big_set_word(&num.m, a->sig, 0);
    num.e = a->e;
    if (!rc) rc = dyad_set_si(&den, 1, 0);
    if (!rc) rc = root_offset_store(enc, &fl, md, 0, f, size, ROUND_NEAREST_EVEN, OVERFLOW_IEEE, NULL, 0, &num, &den, 0);
    int kind, neg;
    int64_t e;
    if (!rc) rc = bytes_load(&bits, enc, size, 0);
    if (!rc) rc = floatfmt_decode(&kind, &neg, &sig, &e, f, &bits);
    if (!rc) femu_read(r, fe, kind, neg, sig.n ? sig.w[0] : 0, e, fe->emin);
    dyad_free(&num);
    dyad_free(&den);
    big_free(&bits);
    big_free(&sig);
    return rc;
}

int cemu_tile(cemu *x, size_t m) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P;
    const femu *fe = &x->fe;
    fvalue *L = calloc(cells ? cells : 1, sizeof *L);
    value v;
    dyad_init(&v.v);
    bigint bits, sig;
    big_init(&bits);
    big_init(&sig);
    int rc = L ? 0 : EXACTREF_NOMEM;
    const int64_t read_emin = x->normal ? part_flush_emin(&x->in, fe->emin) : fe->emin; /* R1's read threshold */
    #define LV(i, j, p) (&L[((i) * n + (j)) * P + (size_t)(p)])
    for (size_t j = 0; !rc && j < n; j++) {
        /* the diagonal: a_jj - sum |l_jk|**2 in index order, then its root */
        fvalue s, d, w, one;
        if ((rc = part_read(&v, &x->in, x->A, m * cells + (j * n + j) * P, x->a_big))) break;
        fv_of(&s, fe, &v, read_emin);
        for (size_t k = 0; k < j; k++)
            for (int q = 0; q < (int)P; q++) fv_sub_prod(&s, fe, LV(j, k, q), LV(j, k, q), x->fma);
        if ((rc = fv_sqrt(&d, fe, &x->cf, &s))) break;
        *LV(j, j, 0) = d;
        if (P == 2) femu_read(LV(j, j, 1), fe, VALUE_FINITE, x->upper, 0, 0, fe->emin); /* +0 in L or U: U's conjugate holds -0 */
        femu_read(&one, fe, VALUE_FINITE, 0, 1, 0, fe->emin);
        if (x->reciprocal && (rc = fv_div(&w, fe, &x->cf, &one, &d))) break;
        for (size_t i = j + 1; !rc && i < n; i++) {
            for (int q = 0; !rc && q < (int)P; q++) {
                if ((rc = part_read(&v, &x->in, x->A, m * cells + (i * n + j) * P + (size_t)q, x->a_big))) break;
                fv_of(&s, fe, &v, read_emin);
                int own = P == 2 && q == 1 && x->upper; /* U's own imaginary step: from -Im(a_ij), its quotient negated back */
                if (own) s.neg = !s.neg;
                for (size_t k = 0; k < j; k++) {
                    if (P == 1) {
                        fv_sub_prod(&s, fe, LV(i, k, 0), LV(j, k, 0), x->fma);
                    } else if (q == 0) {
                        /* Re -= ar br, Re -= ai bi */
                        fv_sub_prod(&s, fe, LV(i, k, 0), LV(j, k, 0), x->fma);
                        fv_sub_prod(&s, fe, LV(i, k, 1), LV(j, k, 1), x->fma);
                    } else if (!x->upper) {
                        /* Im -= ai br, Im += ar bi */
                        fv_sub_prod(&s, fe, LV(i, k, 1), LV(j, k, 0), x->fma);
                        fv_add_prod(&s, fe, LV(i, k, 0), LV(j, k, 1), x->fma);
                    } else {
                        /* U's Im(u_ji) -= Re(u_kj) Im(u_ki), Im(u_ji) += Im(u_kj) Re(u_ki), u = conj(l): += br ai, -= bi ar */
                        fv_add_prod(&s, fe, LV(j, k, 0), LV(i, k, 1), x->fma);
                        fv_sub_prod(&s, fe, LV(j, k, 1), LV(i, k, 0), x->fma);
                    }
                }
                if (x->reciprocal) femu_mul(LV(i, j, q), fe, &s, &w);
                else rc = fv_div(LV(i, j, q), fe, &x->cf, &s, &d);
                if (own) LV(i, j, q)->neg = !LV(i, j, q)->neg;
            }
        }
    }
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++)
            for (int q = 0; !rc && q < (int)P; q++) {
                fvalue z, *w = j <= i ? LV(i, j, q) : &z;
                if (j > i) femu_read(&z, fe, VALUE_FINITE, q == 1 && x->upper, 0, 0, fe->emin); /* +0, conjugated with upper */
                if (x->normal && j <= i) {
                    z = *w; /* the normal answer's last rounding flushed by R2 */
                    femu_flush(&z, fe, flush_emin(&x->out.f, fe->emin));
                    w = &z;
                }
                if (!(rc = big_set_word(&sig, w->kind == VALUE_FINITE ? w->sig : 0, 0)))
                    rc = floatfmt_encode(&bits, &x->out.f, w->kind, w->neg, &sig, w->kind == VALUE_FINITE ? w->e : 0, x->rnd, x->ovf);
                if (!rc) bytes_store(x->enc + (m * cells + (i * n + j) * P + (size_t)q) * x->size, x->size, &bits);
            }
    #undef LV
    free(L);
    dyad_free(&v.v);
    big_free(&bits);
    big_free(&sig);
    return rc;
}

/* ------------------------------------------------------------------ the backward's reference (proofs/cholesky.md, The backward)

   grad_A = L^-H M2 L^-1, M2 = Phi*(tril(L^H gL)) = (M + tril(M, -1)^H) / 2 for M = tril(L^H gL), on the exact L. For
   real values it is symmetric (each lower element decides its mirror); for complex ones M2's diagonal is M's halved,
   which need not be real, so every element is decided on its own. Per batch:

   1. an enclosure at precision p: the forward's L~ and radius rad (|L - L~| <= rad), W ~ L~^-1 with Z >= |L'^-1| for
      every L' in that box, G~ = W^H M2(L~) W, and the exact R0 = M2(L~) - L~^H G~ L~. For the exact L,
      grad_A - G~ = L^-H (M2(L) - L^H G~ L) L^-1, and |M2(L) - L^H G~ L| <= Rg = |R0| + Phi|(rad^T |gL|) +
      rad^T |G~| |L~| + |L~|^T |G~| rad + rad^T |G~| rad, so |grad_A - G~| <= Z^T Rg Z; each element whose interval decides
      its rounding (and holds no value of 128 bits) is rounded; p grows while elements stay open;
   2. the rest exactly: with the exact LDL^T as L = U S (U from Bareiss on A 2**-E, S = diag(s_m),
      s_m = sqrt(2**E / (D_m D_(m-1))) = sqrt(v_m) / P_m, P_m = D_m D_(m-1), v_m = 2**E P_m), M2's (k, l) entry is
      s_max T'_kl / 2 with T = tril(U^H gL) (T'_kl = T_kl for k >= l, conj(T_lk) else), and
      grad_A[i, j] = sum_m a_m sqrt(v_m), a_m = 2**(-E-1) sum_(min(k, l) = m) conj(V_ki) T'_kl V_lj, V = U^-1 (since
      1 / s_m = P_m sqrt(v_m) / v_m and P_m / v_m = 2**-E):
      rational multiples of square roots, decided by their classes (rootsum.c). */

void cbref_free(cbref *x) {
    free(x->A);
    free(x->G);
    free(x->enc);
    free(x->entries);
    free(x->status);
    memset(x, 0, sizeof *x);
}

int cbref_init(cbref *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, int rnd, int ovf, const unsigned char *A, int a_big,
               const unsigned char *G, int g_big) {
    memset(x, 0, sizeof *x);
    x->count = count, x->n = n, x->parts = parts, x->in = *in, x->out = *out, x->rnd = rnd, x->ovf = ovf, x->a_big = a_big, x->g_big = g_big;
    x->size = part_size(out);
    size_t cells = count * n * n * (size_t)parts;
    x->A = malloc(cells * part_size(in) + 1);
    x->G = malloc(cells * part_size(in) + 1);
    x->enc = calloc(cells ? cells : 1, x->size);
    x->entries = calloc(cells ? cells : 1, sizeof *x->entries);
    x->status = malloc((count ? count : 1) * sizeof *x->status);
    if (!x->A || !x->G || !x->enc || !x->entries || !x->status) {
        cbref_free(x);
        return EXACTREF_NOMEM;
    }
    memcpy(x->A, A, cells * part_size(in));
    memcpy(x->G, G, cells * part_size(in));
    for (size_t m = 0; m < count; m++) x->status[m] = -1;
    return 0;
}

/* For every L' with |L' - Lt| <= rad (ub, lower) and gL' within rg of gL (ub, lower, or NULL): G~ (points at Lt's limbs)
   and E (ub, full) with |grad_A(L', gL') - G~| <= E, and Z >= |L'^-1| (Zout, or NULL). *ok = 0 where no bound holds. */
static int grad_box(imat *Gt, ub *E, ub *Zout, int *ok, const imat *Lt, const imat *W, const ub *rad, const cmat *gL, const ub *rg) {
    size_t n = Lt->rows, nn = n * n;
    int Lb = Lt->L, L2 = Lb + 1, P = Lt->parts, rc = 0;
    imat gLi, LR, LH, Mt, M2, M2b, WH, T1, GR, S, T;
    imat *ims[] = {&gLi, &LR, &LH, &Mt, &M2, &M2b, &WH, &T1, &GR, &S, &T};
    for (size_t a = 0; a < 11; a++) imat_clear(ims[a]);
    imat_clear(Gt);
    ub *Z = calloc(nn + 1, sizeof *Z), *Rg = calloc(nn + 1, sizeof *Rg), *aG = calloc(nn + 1, sizeof *aG), *aL = calloc(nn + 1, sizeof *aL),
       *Y1 = calloc(nn + 1, sizeof *Y1), *X = calloc(nn + 1, sizeof *X), *ag = calloc(nn + 1, sizeof *ag);
    if (!Z || !Rg || !aG || !aL || !Y1 || !X || !ag) rc = EXACTREF_NOMEM;
    *ok = 0;
    int inv_ok = 0;
    if (!rc) rc = imat_tri_inverse_bound(Z, &inv_ok, Lt, W, rad);
    if (rc || !inv_ok) goto done;
    /* M2(L~) enclosed at one limb more: Mt = L~^H gL, then (M + tril(M, -1)^H) / 2 */
    if ((rc = im_init(&gLi, n, n, L2, P)) || (rc = im_of_cmat(&gLi, gL, 1)) || (rc = imat_relimbed(&LR, Lt, L2)) || (rc = imat_adjoint(&LH, &LR)) ||
        (rc = imat_product(&Mt, &LH, &gLi)) || (rc = im_init(&M2, n, n, L2, P)))
        goto done;
    for (size_t k = 0; k < n; k++)
        for (size_t l = 0; l < n; l++) {
            if (k >= l) imat_copy_block(&M2, k, l, &Mt, k, l, 1, 1, 0, 0);
            else imat_copy_block(&M2, k, l, &Mt, l, k, 1, 1, 1, 0);
            for (int q = 0; q < P; q++) {
                size_t at = IM(&M2, q, k, l);
                M2.e[at] -= 1;
                M2.r[at] = ub_shift(M2.r[at], -1);
            }
            if (P == 2) M2.rd[k * n + l] = ub_shift(M2.rd[k * n + l], -1);
        }
    /* G~ = W^H M2 W at L~'s limbs, as points */
    if ((rc = imat_relimbed(&M2b, &M2, Lb))) goto done;
    imat_points(&M2b);
    if ((rc = imat_adjoint(&WH, W)) || (rc = imat_product(&T1, &M2b, W)) || (rc = imat_product(Gt, &WH, &T1))) goto done;
    imat_points(Gt);
    /* R0 = M2 - L~^H (G~ L~) enclosed, into |R0| */
    if ((rc = imat_relimbed(&GR, Gt, L2)) || (rc = imat_product(&S, &GR, &LR)) || (rc = imat_product(&T, &LH, &S))) goto done;
    imat_add(&T, &M2, &T, -1);
    if ((rc = imat_magnitudes(Rg, &T))) goto done;
    /* + rad^T |G~| |L~| + rad^T |G~| rad + |L~|^T |G~| rad */
    if ((rc = imat_magnitudes(aG, Gt)) || (rc = imat_magnitudes(aL, Lt))) goto done;
    if ((rc = ub_matmul(Y1, rad, 1, aG, 0, n)) || (rc = ub_matmul(X, Y1, 0, aL, 0, n))) goto done;
    for (size_t a = 0; a < nn; a++) Rg[a] = ub_add(Rg[a], X[a]);
    if ((rc = ub_matmul(X, Y1, 0, rad, 0, n))) goto done;
    for (size_t a = 0; a < nn; a++) Rg[a] = ub_add(Rg[a], X[a]);
    if ((rc = ub_matmul(Y1, aL, 1, aG, 0, n)) || (rc = ub_matmul(X, Y1, 0, rad, 0, n))) goto done;
    for (size_t a = 0; a < nn; a++) Rg[a] = ub_add(Rg[a], X[a]);
    /* + Phi|(tril(rad^T |gL|)): M2's change for L' in the box; with rg, + Phi|(tril((|L~| + rad)^T rg)) */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++) {
            dyad t;
            dyad_init(&t);
            if (j <= i && !(rc = cabs_up(&t, gL, i, j))) rc = ub_of_dyad(&ag[i * n + j], &t);
            dyad_free(&t);
        }
    if (rc || (rc = ub_matmul(Y1, rad, 1, ag, 0, n))) goto done;
    if (rg) {
        for (size_t a = 0; a < nn; a++) aG[a] = ub_add(aL[a], rad[a]);
        if ((rc = ub_matmul(X, aG, 1, rg, 0, n))) goto done;
        for (size_t a = 0; a < nn; a++) Y1[a] = ub_add(Y1[a], X[a]);
    }
    for (size_t k = 0; k < n; k++)
        for (size_t l = 0; l < n; l++) Rg[k * n + l] = ub_add(Rg[k * n + l], ub_shift(k >= l ? Y1[k * n + l] : Y1[l * n + k], -1));
    /* E = Z^T Rg Z */
    if ((rc = ub_matmul(X, Z, 1, Rg, 0, n)) || (rc = ub_matmul(E, X, 0, Z, 0, n))) goto done;
    if (Zout) memcpy(Zout, Z, nn * sizeof *Z);
    *ok = 1;
done:
    for (size_t a = 0; a < 11; a++) imat_free(ims[a]);
    free(Z);
    free(Rg);
    free(aG);
    free(aL);
    free(Y1);
    free(X);
    free(ag);
    return rc;
}

/* complex rationals */
typedef struct {
    rat re, im;
} crat;

static void crat_init(crat *x) {
    rat_init(&x->re);
    rat_init(&x->im);
}

static void crat_free(crat *x) {
    rat_free(&x->re);
    rat_free(&x->im);
}

static int crat_of(crat *x, const cmat *M, size_t i, size_t j, int conj) {
    const dyad *r = AT(M, i, j, 0);
    int rc = rat_set_dyad(&x->re, &r->m, r->e);
    if (rc) return rc;
    if (M->P == 1) return rat_set_si(&x->im, 0);
    const dyad *m = AT(M, i, j, 1);
    if ((rc = rat_set_dyad(&x->im, &m->m, m->e))) return rc;
    return conj ? rat_neg(&x->im, &x->im) : 0;
}

/* r += a b (r distinct from a and b) */
static int crat_addmul(crat *r, const crat *a, const crat *b, rat *t, rat *u) {
    int rc = rat_mul(t, &a->re, &b->re);
    if (!rc && !(rc = rat_mul(u, &a->im, &b->im)) && !(rc = rat_neg(u, u)) && !(rc = rat_add(t, t, u))) rc = rat_add(&r->re, &r->re, t);
    if (!rc && !(rc = rat_mul(t, &a->re, &b->im)) && !(rc = rat_mul(u, &a->im, &b->re)) && !(rc = rat_add(t, t, u))) rc = rat_add(&r->im, &r->im, t);
    return rc;
}

/* r = a b */
static int crat_mul(crat *r, const crat *a, const crat *b, rat *t, rat *u) {
    int rc = rat_set_si(&r->re, 0);
    if (!rc) rc = rat_set_si(&r->im, 0);
    return rc ? rc : crat_addmul(r, a, b, t, u);
}

static int crat_conj(crat *r, const crat *a) {
    int rc = rat_copy(&r->re, &a->re);
    return rc ? rc : rat_neg(&r->im, &a->im);
}

/* One value part sum_m a_m sqrt(v_m) (a the part's rationals, by m) decided through the classes, written to slot at;
   neg negates it. */
static int roots_store(cbref *x, size_t at, const rat *a, const rootclasses *cl, int neg) {
    size_t n = cl->count, classes = cl->classes;
    rat *C = malloc((classes ? classes : 1) * sizeof *C);
    if (!C) return EXACTREF_NOMEM;
    for (size_t q = 0; q < classes; q++) rat_init(&C[q]);
    rat t, v;
    rat_init(&t);
    rat_init(&v);
    dyad num, den, lo, hi, slo, shi, clo, chi, tl, th;
    dyad *all[] = {&num, &den, &lo, &hi, &slo, &shi, &clo, &chi, &tl, &th};
    for (size_t b = 0; b < sizeof all / sizeof *all; b++) dyad_init(all[b]);
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    entry e;
    int rc = 0;
    /* C_q = sum over the class's m of a_m root_m / v_0 */
    for (size_t q = 0; !rc && q < classes; q++) rc = rat_set_si(&C[q], 0);
    for (size_t m = 0; !rc && m < n; m++) {
        if (rat_is_zero(&a[m])) continue;
        size_t q = cl->cls[m];
        const dyad *v0 = &cl->v[cl->rep[q]];
        if ((rc = rat_set_dyad(&t, &cl->root[m].m, cl->root[m].e)) || (rc = rat_mul(&t, &t, &a[m])) || (rc = rat_set_dyad(&v, &v0->m, v0->e)) ||
            (rc = rat_div(&t, &t, &v)))
            break;
        rc = rat_add(&C[q], &C[q], &t);
    }
    size_t nonzero = 0, one = 0;
    for (size_t q = 0; !rc && q < classes; q++)
        if (!rat_is_zero(&C[q])) nonzero++, one = q;
    if (rc) goto done;
    if (!nonzero) {
        if (!(rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, x->rnd == ROUND_TOWARD_NEGATIVE))) rc = entry_value(&x->entries[at], VALUE_FINITE, 0, &zero, 0);
        if (!rc) bytes_store(x->enc + at * x->size, x->size, &bits);
    } else if (nonzero == 1) {
        /* sign(C) sqrt(N**2 v_0 / D**2) */
        const dyad *v0 = &cl->v[cl->rep[one]];
        int sneg = (C[one].num.neg != 0) != (neg != 0);
        if ((rc = dyad_from_big(&num, &C[one].num, 0)) || (rc = dyad_mul_exact(&num, &num, &num)) || (rc = dyad_mul_exact(&num, &num, v0)) ||
            (rc = dyad_from_big(&den, &C[one].den, 0)) || (rc = dyad_mul_exact(&den, &den, &den)))
            goto done;
        unsigned char fl, md[ENTRY_WIDTH], enc1[16];
        rc = root_offset_store(enc1, &fl, md, 0, &x->out.f, x->size, x->rnd, x->ovf, NULL, sneg, &num, &den, x->rnd == ROUND_TOWARD_NEGATIVE);
        if (!rc) {
            memcpy(x->enc + at * x->size, enc1, x->size);
            x->entries[at].flag = fl;
            memcpy(x->entries[at].mid, md, ENTRY_WIDTH);
        }
    } else {
        /* irrational: its enclosure at growing precision decides it */
        int64_t first = (x->out.f.man_bits + 3 > 130 ? x->out.f.man_bits + 3 : 130) + 32;
        int none = 1;
        for (int64_t p = 2 * first; !rc && none; p *= 2) {
            if ((rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0))) break;
            for (size_t q = 0; !rc && q < classes; q++) {
                if (rat_is_zero(&C[q])) continue;
                const dyad *v0 = &cl->v[cl->rep[q]];
                if ((rc = dyad_from_big(&num, &C[q].num, 0)) || (rc = dyad_from_big(&den, &C[q].den, 0)) || (rc = dyad_div(&clo, &num, &den, p, 0)) ||
                    (rc = dyad_div(&chi, &num, &den, p, 1)) || (rc = dyad_sqrt(&slo, v0, p, 0)) || (rc = dyad_sqrt(&shi, v0, p, 1)))
                    break;
                /* C sqrt(v_0): C's interval has one sign */
                if (dyad_sign(&clo) >= 0) rc = dyad_mul(&tl, &clo, &slo, p, 0), rc = rc ? rc : dyad_mul(&th, &chi, &shi, p, 1);
                else rc = dyad_mul(&tl, &clo, &shi, p, 0), rc = rc ? rc : dyad_mul(&th, &chi, &slo, p, 1);
                if (!rc && !(rc = dyad_add(&lo, &lo, &tl, p, 0))) rc = dyad_add(&hi, &hi, &th, p, 1);
            }
            if (!rc && neg && !(rc = dyad_neg(&tl, &hi)) && !(rc = dyad_neg(&hi, &lo))) rc = dyad_copy(&lo, &tl);
            if (!rc) rc = interval_rounding(&bits, &e, &none, &x->out.f, x->rnd, x->ovf, &lo, &hi);
        }
        if (!rc) {
            bytes_store(x->enc + at * x->size, x->size, &bits);
            x->entries[at] = e;
        }
    }
done:
    for (size_t q = 0; q < classes; q++) rat_free(&C[q]);
    free(C);
    rat_free(&t);
    rat_free(&v);
    for (size_t b = 0; b < sizeof all / sizeof *all; b++) dyad_free(all[b]);
    big_free(&bits);
    big_free(&zero);
    return rc;
}

/* Which parts of grad_A can be nonzero (foundations.md, Exact zeros by structure): zp[(i * n + j) * P + q] = 1 where
   part q of element (i, j) is an exact zero. Its pattern is that of Li^H M2 Li, Li the pattern of L^-1 (L's own, closed
   under substitution), M2 that of Phi*(tril(L^H gL)); and for complex values whose inputs' imaginary parts are all 0
   the gradient is real. */
static int grad_zeros(unsigned char *zp, const cmat *A, const cmat *gL) {
    size_t n = A->n, P = (size_t)A->P, nn = (n * n) > 0 ? n * n : 1;
    unsigned char *nz = calloc(nn, 1), *li = calloc(nn, 1), *m2 = calloc(nn, 1), *t = calloc(nn, 1);
    if (!nz || !li || !m2 || !t) {
        free(nz);
        free(li);
        free(m2);
        free(t);
        return EXACTREF_NOMEM;
    }
    pattern(nz, A);
    /* Li: (L^-1)_ic can be nonzero where i = c or some c <= k < i has L_ik and (L^-1)_kc */
    for (size_t c = 0; c < n; c++)
        for (size_t i = c; i < n; i++) {
            li[i * n + c] = i == c;
            for (size_t k = c; !li[i * n + c] && k < i; k++) li[i * n + c] = nz[i * n + k] && li[k * n + c];
        }
    /* M_kl (k >= l) = sum_(r >= k) conj(L_rk) gL_rl; M2 has M's lower pattern and its mirror */
    for (size_t k = 0; k < n; k++)
        for (size_t l = 0; l <= k; l++) {
            int any = 0;
            for (size_t r = k; !any && r < n; r++) {
                int g = 0;
                for (size_t q = 0; q < P; q++) g |= AT(gL, r, l, q)->m.n != 0;
                any = nz[r * n + k] && g;
            }
            m2[k * n + l] = m2[l * n + k] = (unsigned char)any;
        }
    /* t = M2 Li, then G = Li^H t */
    for (size_t k = 0; k < n; k++)
        for (size_t j = 0; j < n; j++) {
            int any = 0;
            for (size_t l = j; !any && l < n; l++) any = m2[k * n + l] && li[l * n + j];
            t[k * n + j] = (unsigned char)any;
        }
    int real = 1;
    for (size_t i = 0; P == 2 && i < n; i++)
        for (size_t j = 0; j <= i; j++)
            if ((i != j && AT(A, i, j, 1)->m.n) || AT(gL, i, j, 1)->m.n) real = 0;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            int any = 0;
            for (size_t k = i; !any && k < n; k++) any = li[k * n + i] && t[k * n + j];
            for (size_t q = 0; q < P; q++) zp[(i * n + j) * P + q] = (unsigned char)(!any || (q == 1 && real));
        }
    free(nz);
    free(li);
    free(m2);
    free(t);
    return 0;
}

/* writes an exact zero into slot at */
static int zero_store(cbref *x, size_t at) {
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    int rc = floatfmt_special(&bits, &x->out.f, ENCODING_ZERO, x->rnd == ROUND_TOWARD_NEGATIVE);
    if (!rc) rc = entry_value(&x->entries[at], VALUE_FINITE, 0, &zero, 0);
    if (!rc) bytes_store(x->enc + at * x->size, x->size, &bits);
    big_free(&bits);
    big_free(&zero);
    return rc;
}

/* The exact path for the open elements (open[i * n + j]: lower ones with their mirrors for real values, every one for
   complex values) of batch m. */
static int grad_exact(cbref *x, size_t m, const cmat *A, const cmat *gL, const unsigned char *open, const unsigned char *zp, const size_t *idx) {
    /* A, gL, open, and zp of the block idx maps to the matrix's indices (NULL: the whole matrix) */
    size_t n = A->n, N = x->n, P = (size_t)x->parts, cells = N * N * P;
    cmat U = {0, 0, NULL}, T = {0, 0, NULL};
    dyad *D = calloc(n + 1, sizeof *D);
    int rc = D ? 0 : EXACTREF_NOMEM;
    for (size_t a = 0; D && a <= n; a++) dyad_init(&D[a]);
    int madeU = 0, madeT = 0;
    if (!rc && !(rc = cmat_init(&U, n, x->parts))) madeU = 1;
    if (!rc && !(rc = cmat_init(&T, n, x->parts))) madeT = 1;
    crat *V = calloc((n * n) > 0 ? n * n : 1, sizeof *V); /* V = U^-1, column by column as needed */
    unsigned char *have = calloc(n ? n : 1, 1);
    crat *c = calloc(n ? n : 1, sizeof *c), s1, s2, w, y;
    rat *ra = calloc(n ? n : 1, sizeof *ra), *ia = calloc(n ? n : 1, sizeof *ia), t, u, scale;
    rootclasses cl;
    rootclasses_init(&cl);
    if (!rc && (!V || !have || !c || !ra || !ia)) rc = EXACTREF_NOMEM;
    for (size_t a = 0; V && a < n * n; a++) crat_init(&V[a]);
    for (size_t a = 0; c && ra && ia && a < n; a++) crat_init(&c[a]), rat_init(&ra[a]), rat_init(&ia[a]);
    crat_init(&s1);
    crat_init(&s2);
    crat_init(&w);
    crat_init(&y);
    rat_init(&t);
    rat_init(&u);
    rat_init(&scale);
    dyad vm, dt, du;
    dyad_init(&vm);
    dyad_init(&dt);
    dyad_init(&du);
    int bad = 0;
    int64_t E = 0;
    if (!rc) rc = exact_ldl(&U, D, &bad, &E, A, n);
    if (!rc && bad) {
        /* the matrix is positive definite by now (its definiteness is decided first), so a block's is too */
        if (idx) rc = EXACTREF_DOMAIN;
        else x->status[m] = bad;
        goto done;
    }
    /* T = tril(U^H gL) exactly */
    for (size_t k = 0; !rc && k < n; k++)
        for (size_t l = 0; !rc && l <= k; l++)
            for (size_t r = k; !rc && r < n; r++) {
                const dyad *ur = AT(&U, r, k, 0), *gr = AT(gL, r, l, 0);
                if (P == 1) {
                    if (ur->m.n && gr->m.n && !(rc = dyad_mul_exact(&dt, ur, gr))) rc = dyad_add_exact(AT(&T, k, l, 0), AT(&T, k, l, 0), &dt);
                    continue;
                }
                const dyad *ui = AT(&U, r, k, 1), *gi = AT(gL, r, l, 1);
                /* conj(u) g: Re ur gr + ui gi, Im ur gi - ui gr */
                if ((rc = dyad_mul_exact(&dt, ur, gr)) || (rc = dyad_mul_exact(&du, ui, gi)) || (rc = dyad_add_exact(&dt, &dt, &du)) ||
                    (rc = dyad_add_exact(AT(&T, k, l, 0), AT(&T, k, l, 0), &dt)))
                    break;
                if (!(rc = dyad_mul_exact(&dt, ur, gi)) && !(rc = dyad_mul_exact(&du, ui, gr)) && !(rc = dyad_neg(&du, &du)) && !(rc = dyad_add_exact(&dt, &dt, &du)))
                    rc = dyad_add_exact(AT(&T, k, l, 1), AT(&T, k, l, 1), &dt);
            }
    /* the classes of v_m = 2**E D_(m+1) D_m */
    for (size_t mm = 0; !rc && mm < n; mm++) {
        size_t q;
        if (!(rc = dyad_mul_exact(&vm, &D[mm + 1], &D[mm]))) {
            vm.e += E;
            rc = rootclasses_add(&cl, &q, &vm);
        }
    }
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++) {
            if (!open[i * n + j]) continue;
            /* columns i and j of V: U v = e_col by substitution */
            size_t cols[2] = {i, j};
            for (int h = 0; !rc && h < 2; h++) {
                size_t col = cols[h];
                if (have[col]) continue;
                for (size_t r = col; !rc && r < n; r++) {
                    crat *vr = &V[r * n + col];
                    if ((rc = rat_set_si(&s1.re, r == col)) || (rc = rat_set_si(&s1.im, 0))) break;
                    for (size_t k = col; !rc && k < r; k++) {
                        if ((rc = crat_of(&w, &U, r, k, 0)) || (rc = crat_mul(&y, &w, &V[k * n + col], &t, &u))) break;
                        if (!(rc = rat_neg(&y.re, &y.re)) && !(rc = rat_neg(&y.im, &y.im)) && !(rc = rat_add(&s1.re, &s1.re, &y.re))) rc = rat_add(&s1.im, &s1.im, &y.im);
                    }
                    /* divide by the real U_rr = D_(r+1) */
                    if (!rc) rc = rat_set_dyad(&t, &D[r + 1].m, D[r + 1].e);
                    if (!rc && !(rc = rat_div(&vr->re, &s1.re, &t))) rc = rat_div(&vr->im, &s1.im, &t);
                }
                have[col] = 1;
            }
            /* c_mm = conj(V_mm,i) sum_(l >= mm) T'_(mm,l) V_(l,j) + (sum_(k > mm) conj(V_k,i) T_(k,mm)) V_(mm,j) */
            for (size_t mm = 0; !rc && mm < n; mm++) {
                if ((rc = rat_set_si(&c[mm].re, 0)) || (rc = rat_set_si(&c[mm].im, 0))) break;
                if ((rc = rat_set_si(&s1.re, 0)) || (rc = rat_set_si(&s1.im, 0)) || (rc = rat_set_si(&s2.re, 0)) || (rc = rat_set_si(&s2.im, 0))) break;
                if (mm >= i) {
                    for (size_t l = mm > j ? mm : j; !rc && l < n; l++) {
                        if (l == mm) rc = crat_of(&w, &T, mm, mm, 0);
                        else rc = crat_of(&w, &T, l, mm, 1);
                        if (!rc) rc = crat_addmul(&s1, &w, &V[l * n + j], &t, &u);
                    }
                    if (!rc && !(rc = crat_conj(&w, &V[mm * n + i]))) rc = crat_addmul(&c[mm], &w, &s1, &t, &u);
                }
                if (!rc && mm >= j) {
                    for (size_t k = mm + 1 > i ? mm + 1 : i; !rc && k < n; k++) {
                        if (!(rc = crat_conj(&y, &V[k * n + i])) && !(rc = crat_of(&w, &T, k, mm, 0))) rc = crat_addmul(&s2, &y, &w, &t, &u);
                    }
                    if (!rc) rc = crat_addmul(&c[mm], &s2, &V[mm * n + j], &t, &u);
                }
                /* a_mm = c_mm P_mm / (2 v_mm) = c_mm 2**-E / 2 */
                if (!rc) {
                    bigint one;
                    big_init(&one);
                    if (!(rc = big_set_si(&one, 1))) rc = rat_set_dyad(&scale, &one, -E - 1);
                    big_free(&one);
                }
                if (!rc && !(rc = rat_mul(&ra[mm], &c[mm].re, &scale))) rc = rat_mul(&ia[mm], &c[mm].im, &scale);
            }
            /* the element, and for real values its mirror */
            size_t I = idx ? idx[i] : i, J = idx ? idx[j] : j;
            for (int q = 0; !rc && q < (int)P; q++) {
                size_t at = m * cells + (I * N + J) * P + (size_t)q;
                rc = zp[(i * n + j) * P + (size_t)q] ? zero_store(x, at) : roots_store(x, at, q ? ia : ra, &cl, 0);
            }
            if (!rc && P == 1 && i != j) rc = roots_store(x, m * cells + (J * N + I), ra, &cl, 0);
        }
done:
    for (size_t a = 0; D && a <= n; a++) dyad_free(&D[a]);
    free(D);
    if (madeU) cmat_free(&U);
    if (madeT) cmat_free(&T);
    for (size_t a = 0; V && a < n * n; a++) crat_free(&V[a]);
    free(V);
    free(have);
    for (size_t a = 0; c && ra && ia && a < n; a++) crat_free(&c[a]), rat_free(&ra[a]), rat_free(&ia[a]);
    free(c);
    free(ra);
    free(ia);
    crat_free(&s1);
    crat_free(&s2);
    crat_free(&w);
    crat_free(&y);
    rat_free(&t);
    rat_free(&u);
    rat_free(&scale);
    rootclasses_free(&cl);
    dyad_free(&vm);
    dyad_free(&dt);
    dyad_free(&du);
    return rc;
}

/* One batch m. */
/* the backward's slot from num / den's signed root, rounded by Lemma R */
static int root_store_b(cbref *x, size_t at, int neg, const dyad *num, const dyad *den) {
    unsigned char fl, md[ENTRY_WIDTH], enc1[16];
    int rc = root_offset_store(enc1, &fl, md, 0, &x->out.f, x->size, x->rnd, x->ovf, NULL, neg, num, den, x->rnd == ROUND_TOWARD_NEGATIVE);
    if (!rc) {
        memcpy(x->enc + at * x->size, enc1, x->size);
        x->entries[at].flag = fl;
        memcpy(x->entries[at].mid, md, ENTRY_WIDTH);
    }
    return rc;
}

/* whether row and column k of A are zero off the diagonal (k is a block of its own) */
static int isolated(const cmat *A, size_t k) {
    for (size_t j = 0; j < k; j++)
        if (part_nonzero(A, k, j)) return 0;
    for (size_t i = k + 1; i < A->n; i++)
        if (part_nonzero(A, i, k)) return 0;
    return 1;
}

/* grad_kk of a block of its own: gL_kk / (2 sqrt(a_kk)), each part the signed root of gL**2 / (4 a_kk) (a_kk > 0) */
static int isolated_store(cbref *x, size_t m, const cmat *A, const cmat *gL, size_t k) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P;
    dyad num, den;
    dyad_init(&num);
    dyad_init(&den);
    int rc = dyad_copy(&den, AT(A, k, k, 0));
    if (!rc && den.m.n) den.e += 2;
    for (size_t q = 0; !rc && q < P; q++) {
        const dyad *g = AT(gL, k, k, (int)q);
        size_t at = m * cells + (k * n + k) * P + q;
        if (!g->m.n) {
            rc = zero_store(x, at);
            continue;
        }
        if (!(rc = dyad_mul_exact(&num, g, g))) {
            num.m.neg = 0;
            rc = root_store_b(x, at, g->m.neg != 0, &num, &den);
        }
    }
    dyad_free(&num);
    dyad_free(&den);
    return rc;
}

/* before any rung: the diagonal elements of blocks of their own */
static int isolated_diagonal(cbref *x, size_t m, const cmat *A, const cmat *gL, unsigned char *open, size_t *left) {
    size_t n = x->n;
    int rc = 0;
    for (size_t k = 0; !rc && k < n; k++) {
        if (!open[k * n + k] || dyad_sign(AT(A, k, k, 0)) <= 0 || !isolated(A, k)) continue;
        if (!(rc = isolated_store(x, m, A, gL, k))) {
            open[k * n + k] = 0;
            (*left)--;
        }
    }
    return rc;
}

typedef struct {
    size_t key, i, j;
} pairel;

static int pair_cmp(const void *a, const void *b) {
    const pairel *x = a, *y = b;
    return x->key < y->key ? -1 : x->key > y->key ? 1 : (x->i < y->i ? -1 : x->i > y->i ? 1 : (x->j < y->j ? -1 : x->j > y->j));
}

static size_t find_root(size_t *up, size_t a) {
    while (up[a] != a) a = up[a] = up[up[a]];
    return a;
}

/* The price of grad_exact on a group of order b with integers of w bits, on a matrix of order n, in millionths of the
   backward's first rung (round2_measure.log): grad_exact takes 83.6 s (b / 32)**5 (w / 65)**2 (its own time, every
   element, about b**5), the first rung 1.55 s (n / 256)**2.7; n**3 stands in for n**2.7 in integer arithmetic with a
   factor 2 on the price, which keeps it above the measured ratio to n of about 2580 */
static int exact_price_b(dyad *r, size_t b, int64_t w, size_t n) {
    dyad t, u;
    dyad_init(&t);
    dyad_init(&u);
    /* 2 * 83.6e6 us * b**5 / 32**5 * w**2 / 65**2 / (1.55e6 us * n**3 / 256**3) * 1e6 */
    int rc = dyad_set_si(r, 167200000LL, 0);
    for (int a = 0; !rc && a < 5; a++)
        if (!(rc = dyad_set_si(&t, (int64_t)b, 0)) && !(rc = dyad_mul(r, r, &t, 64, 1))) rc = dyad_shift(r, -5);
    for (int a = 0; !rc && a < 2; a++)
        if (!(rc = dyad_set_si(&t, w, 0)) && !(rc = dyad_mul(r, r, &t, 64, 1)) && !(rc = dyad_set_si(&u, 65, 0))) rc = dyad_div(r, r, &u, 64, 1);
    for (int a = 0; !rc && a < 3; a++)
        if (!(rc = dyad_set_si(&t, (int64_t)(n ? n : 1), 0)) && !(rc = dyad_div(r, r, &t, 64, 1))) rc = dyad_shift(r, 8);
    if (!rc && !(rc = dyad_set_si(&t, 1550000, 0))) rc = dyad_div(r, r, &t, 64, 1);
    if (!rc && !(rc = dyad_set_si(&t, 1000000, 0))) rc = dyad_mul(r, r, &t, 64, 1);
    dyad_free(&t);
    dyad_free(&u);
    return rc;
}

/* the bits from the lowest set bit of any entry of the rows and columns in S to the highest: their integers' width
   once scaled to integers by the least such bit */
static int64_t block_width(const cmat *A, const size_t *S, size_t nb) {
    int64_t E = 0, top = 0;
    int any = 0;
    for (size_t u = 0; u < nb; u++)
        for (size_t v = 0; v <= u; v++)
            for (int q = 0; q < A->P; q++) {
                const dyad *a = AT(A, S[u], S[v], q);
                if (!a->m.n) continue;
                int64_t lo = a->e + big_trailing(&a->m), hi = a->e + big_bits(&a->m); /* its significant bits */
                if (!any || lo < E) E = lo;
                if (!any || hi > top) top = hi;
                any = 1;
            }
    return any ? top - E : 1;
}

/* The exact path per block of A's pattern (its connected components; L and L^-1 are block diagonal): the elements in
   sel, grouped by the blocks of i and j, each group by grad_exact on the submatrix of those blocks; an element of a
   block of its own by its closed form. With a limit (millionths of the first rung, or NULL for none), nothing is taken
   where the groups' prices sum past it (*taken 0). sel's elements taken are cleared from open. */
static int grad_exact_blocks(cbref *x, size_t m, const cmat *A, const cmat *gL, unsigned char *open, const unsigned char *zp, const unsigned char *sel,
                             size_t *left, const dyad *limit, int *taken) {
    size_t n = x->n, P = (size_t)x->parts, count = 0;
    size_t *up = malloc((n + 1) * sizeof *up), *S = malloc((n + 1) * sizeof *S);
    pairel *els = malloc((n * n + 1) * sizeof *els);
    unsigned char *inS = calloc(n + 1, 1);
    int rc = (up && S && els && inS) ? 0 : EXACTREF_NOMEM;
    for (size_t a = 0; !rc && a < n; a++) up[a] = a;
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; j < i; j++)
            if (part_nonzero(A, i, j)) {
                size_t ri = find_root(up, i), rj = find_root(up, j);
                if (ri != rj) up[ri] = rj;
            }
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; j < n; j++)
            if (sel[i * n + j]) {
                size_t ci = find_root(up, i), cj = find_root(up, j);
                els[count++] = (pairel){ci < cj ? ci * n + cj : cj * n + ci, i, j};
            }
    if (!rc) qsort(els, count, sizeof *els, pair_cmp);
    if (taken) *taken = 1;
    if (!rc && limit) {
        /* the groups' prices against the limit */
        dyad total, pr;
        dyad_init(&total);
        dyad_init(&pr);
        rc = dyad_set_si(&total, 0, 0);
        for (size_t a = 0; !rc && a < count;) {
            size_t b = a, nb = 0;
            while (b < count && els[b].key == els[a].key) b++;
            size_t c1 = els[a].key / n, c2 = els[a].key % n;
            for (size_t k2 = 0; k2 < n; k2++) {
                size_t r = find_root(up, k2);
                if (r == c1 || r == c2) S[nb++] = k2;
            }
            if (nb > 1 && !(rc = exact_price_b(&pr, nb, block_width(A, S, nb), n))) rc = dyad_add(&total, &total, &pr, 64, 1);
            a = b;
        }
        if (!rc && dyad_cmp(&total, limit) > 0) {
            if (taken) *taken = 0;
            count = 0;
        }
        dyad_free(&total);
        dyad_free(&pr);
    }
    for (size_t a = 0; !rc && a < count;) {
        size_t b = a;
        while (b < count && els[b].key == els[a].key) b++;
        size_t c1 = els[a].key / n, c2 = els[a].key % n, nb = 0;
        for (size_t k = 0; k < n; k++) {
            size_t r = find_root(up, k);
            inS[k] = r == c1 || r == c2;
            if (inS[k]) S[nb++] = k;
        }
        if (nb == 1) {
            /* a block of its own: its diagonal element */
            for (size_t e = a; !rc && e < b; e++) rc = isolated_store(x, m, A, gL, els[e].i);
        } else {
            cmat As = {0, 0, NULL}, Gs = {0, 0, NULL};
            unsigned char *os = calloc(nb * nb + 1, 1), *zs = calloc(nb * nb * P + 1, 1);
            size_t *pos = malloc((n + 1) * sizeof *pos);
            if (!os || !zs || !pos) rc = EXACTREF_NOMEM;
            if (!rc) rc = cmat_init(&As, nb, x->parts);
            if (!rc) rc = cmat_init(&Gs, nb, x->parts);
            for (size_t u = 0; !rc && u < nb; u++) pos[S[u]] = u;
            for (size_t u = 0; !rc && u < nb; u++)
                for (size_t v = 0; !rc && v < nb; v++) {
                    for (size_t q = 0; q < P; q++) zs[(u * nb + v) * P + q] = zp[(S[u] * n + S[v]) * P + q];
                    if (v > u) continue;
                    for (int q = 0; !rc && q < (int)P; q++) {
                        if ((rc = dyad_copy(AT(&As, u, v, q), AT(A, S[u], S[v], q)))) break;
                        rc = dyad_copy(AT(&Gs, u, v, q), AT(gL, S[u], S[v], q));
                    }
                }
            for (size_t e = a; !rc && e < b; e++) os[pos[els[e].i] * nb + pos[els[e].j]] = 1;
            if (!rc) rc = grad_exact(x, m, &As, &Gs, os, zs, S);
            cmat_free(&As);
            cmat_free(&Gs);
            free(os);
            free(zs);
            free(pos);
        }
        for (size_t e = a; !rc && e < b; e++) {
            open[els[e].i * n + els[e].j] = 0;
            (*left)--;
        }
        a = b;
    }
    free(up);
    free(S);
    free(els);
    free(inS);
    return rc;
}

/* After a rung: the candidates of the factor (L, rad) and of the gradient (Gt, E; exact zeros from zp); where every
   element has one (or holds 0), both checked whole, deciding every open element; else the open elements whose every
   part is a short candidate or holds 0, with the same value at the previous rung (Gp, pk), take the exact path where
   their groups are priced below the next rung (pnext; past the cap, always) */
static int candidates_backward(cbref *x, size_t m, const cmat *A, const cmat *gL, const cmat *L, const cmat *rad, const cmat *Gt, const cmat *E,
                               unsigned char *open, const unsigned char *zp, size_t *left, cmat *Gp, unsigned char *pk, int64_t pnext) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P;
    cmat C = {0, 0, NULL}, G = {0, 0, NULL};
    unsigned char *sel = calloc(n * n + 1, 1);
    dyad lo, hi, t;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&t);
    int rc = sel ? 0 : EXACTREF_NOMEM, complete = 1, any = 0;
    if (!rc) rc = cmat_init(&C, n, x->parts);
    if (!rc) rc = cmat_init(&G, n, x->parts);
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++)
            for (size_t q = 0; !rc && q < P; q++) {
                int kind = 2;
                if (!(i == j && q == 1)) {
                    if ((rc = dyad_neg(&t, AT(rad, i, j, 0))) || (rc = dyad_add_exact(&lo, AT(L, i, j, (int)q), &t)) ||
                        (rc = dyad_add_exact(&hi, AT(L, i, j, (int)q), AT(rad, i, j, 0))))
                        break;
                    rc = short_candidate(AT(&C, i, j, (int)q), &kind, &lo, &hi, &t);
                }
                if (!kind) complete = 0;
            }
    /* the gradient's: all elements (real values: the lower ones, mirrored) */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++) {
            if (P == 1 && j > i) continue; /* mirrored below */
            int all_short = 1;
            for (size_t q = 0; !rc && q < P; q++) {
                int kind = 1;
                if (zp[(i * n + j) * P + q]) {
                    rc = dyad_set_si(AT(&G, i, j, (int)q), 0, 0);
                    continue;
                }
                if ((rc = dyad_neg(&t, AT(E, i, j, 0))) || (rc = dyad_add_exact(&lo, AT(Gt, i, j, (int)q), &t)) ||
                    (rc = dyad_add_exact(&hi, AT(Gt, i, j, (int)q), AT(E, i, j, 0))))
                    break;
                if ((rc = short_candidate(AT(&G, i, j, (int)q), &kind, &lo, &hi, &t))) break;
                if (!kind) complete = 0;
                if (!kind) all_short = 0; /* a part holding 0 has the candidate 0 */
            }
            /* confirmed: a short candidate with the same value at the previous rung too */
            int same = pk[i * n + j];
            for (size_t q = 0; !rc && same && q < P; q++)
                if (dyad_cmp(AT(&G, i, j, (int)q), AT(Gp, i, j, (int)q))) same = 0;
            if (!rc && all_short && same && open[i * n + j]) sel[i * n + j] = 1, any = 1;
            pk[i * n + j] = (unsigned char)(all_short && !rc);
            for (size_t q = 0; !rc && all_short && q < P; q++) rc = dyad_copy(AT(Gp, i, j, (int)q), AT(&G, i, j, (int)q));
        }
    for (size_t i = 0; !rc && P == 1 && i < n; i++)
        for (size_t j = i + 1; !rc && j < n; j++) rc = dyad_copy(AT(&G, i, j, 0), AT(&G, j, i, 0));
    int ok = 0;
    if (!rc && complete) rc = factor_check(&ok, &C, A);
    if (!rc && ok) rc = grad_check(&ok, &C, &G, gL);
    if (!rc && ok) {
        for (size_t i = 0; !rc && i < n; i++)
            for (size_t j = 0; !rc && j < n; j++) {
                if (!open[i * n + j]) continue;
                int mirror = P == 1 && i != j;
                for (int h = 0; !rc && h < 1 + mirror; h++)
                    for (size_t q = 0; !rc && q < P; q++) {
                        size_t at = m * cells + (h ? j * n + i : i * n + j) * P + q;
                        rc = exact_store(x->enc + at * x->size, &x->entries[at], x->size, &x->out.f, x->rnd, x->ovf, AT(&G, i, j, (int)q),
                                         x->rnd == ROUND_TOWARD_NEGATIVE);
                    }
                open[i * n + j] = 0;
                (*left)--;
            }
    } else if (!rc && any) {
        /* the confirmed candidates' exact path where priced below the next rung (past the cap, always) */
        dyad limit;
        dyad_init(&limit);
        int taken = 0;
        if (pnext > CP_CAP) rc = grad_exact_blocks(x, m, A, gL, open, zp, sel, left, NULL, &taken);
        else if (!(rc = dyad_set_si(&limit, (int64_t)rung_price(LIMBS(pnext)), 0))) rc = grad_exact_blocks(x, m, A, gL, open, zp, sel, left, &limit, &taken);
        dyad_free(&limit);
    }
    cmat_free(&C);
    cmat_free(&G);
    free(sel);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&t);
    return rc;
}

int cbref_tile(cbref *x, size_t m) {
    size_t n = x->n, P = (size_t)x->parts, cells = n * n * P;
    cmat A = {0, 0, NULL}, gL = {0, 0, NULL}, Gt = {0, 0, NULL}, E = {0, 0, NULL}, Lc = {0, 0, NULL}, Rc = {0, 0, NULL}, Gp = {0, 0, NULL};
    int made = 0, rc = 0;
    cmat *mats[] = {&A, &gL, &Gt, &E, &Lc, &Rc, &Gp};
    int complexes[] = {1, 1, 1, 0, 1, 0, 1};
    for (; !rc && made < 7; made++) rc = cmat_init(mats[made], n, complexes[made] ? x->parts : 1);
    unsigned char *pk = calloc((n * n) > 0 ? n * n : 1, 1); /* per element: a short candidate at the previous rung */
    if (!rc && !pk) rc = EXACTREF_NOMEM;
    unsigned char *open = calloc((n * n) > 0 ? n * n : 1, 1), *zp = calloc(cells ? cells : 1, 1);
    if (!rc && (!open || !zp)) rc = EXACTREF_NOMEM;
    value v;
    dyad_init(&v.v);
    bigint bits, zero;
    big_init(&bits);
    big_init(&zero);
    dyad lo, hi, t;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&t);
    int nonfinite = 0;
    /* A's and gL's lower triangles (A's diagonal imaginary parts not read) */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++)
            for (int q = 0; !rc && q < (int)P; q++) {
                size_t at = m * cells + (i * n + j) * P + (size_t)q;
                if (!(i == j && q == 1)) {
                    if ((rc = part_read(&v, &x->in, x->A, at, x->a_big))) break;
                    if (v.kind != VALUE_FINITE) nonfinite = 1;
                    else rc = dyad_copy(AT(&A, i, j, q), &v.v);
                }
                if (!rc && !(rc = part_read(&v, &x->in, x->G, at, x->g_big))) {
                    if (v.kind != VALUE_FINITE) nonfinite = 1;
                    else rc = dyad_copy(AT(&gL, i, j, q), &v.v);
                }
            }
    size_t left = 0;
    if (!rc && !nonfinite) rc = grad_zeros(zp, &A, &gL);
    /* the open elements (lower ones for real values, which decide their mirrors); exact zeros written now */
    for (size_t i = 0; !rc && !nonfinite && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++) {
            if (P == 1 && j > i) continue;
            int zeros = 1;
            for (size_t q = 0; q < P; q++) zeros &= zp[(i * n + j) * P + q];
            if (!zeros) {
                open[i * n + j] = 1, left++;
                continue;
            }
            for (size_t q = 0; !rc && q < P; q++) rc = zero_store(x, m * cells + (i * n + j) * P + q);
            if (!rc && P == 1 && i != j) rc = zero_store(x, m * cells + j * n + i);
        }
    /* blocks of their own, before any rung */
    if (!rc && !nonfinite && left) rc = isolated_diagonal(x, m, &A, &gL, open, &left);
    ub *radu = calloc(n * n + 1, sizeof *radu), *Eu = calloc(n * n + 1, sizeof *Eu);
    if (!rc && (!radu || !Eu)) rc = EXACTREF_NOMEM;
    uint64_t tried = 0;
    int definite = 0;
    for (int64_t p = CP0; !rc && !nonfinite && left && p <= CP_CAP; p = next_rung(p, tried)) {
        int ok = 0, Lp = LIMBS(p);
        imat Lt, W, Gi;
        imat_clear(&Gi);
        tried |= (uint64_t)1 << Lp;
        rc = factor_enclosure(&Lt, &W, radu, &ok, &A, Lp);
        if (!rc && !ok && !definite) {
            /* not yet known positive definite: the definiteness procedure (the forward's) */
            int st = 0, Lw = 0;
            rc = definiteness(&st, &Lw, &Lt, &W, radu, &tried, &A, Lp);
            if (!rc && st) {
                x->status[m] = st;
                left = 0;
            }
            definite = 1;
            ok = Lw > 0;
        }
        definite |= ok;
        if (!rc && ok) rc = grad_box(&Gi, Eu, NULL, &ok, &Lt, &W, radu, &gL, NULL);
        if (!rc && ok) rc = cmat_of_im(&Gt, &Gi);
        if (!rc && ok) rc = cmat_of_im(&Lc, &Lt);
        for (size_t a = 0; !rc && ok && a < n * n; a++) rc = ub_to_dyad(&E.v[a], Eu[a]);
        for (size_t a = 0; !rc && ok && a < n * n; a++) rc = ub_to_dyad(&Rc.v[a], radu[a]);
        imat_free(&Lt);
        imat_free(&W);
        imat_free(&Gi);
        if (rc || !ok) continue;
        for (size_t i = 0; !rc && i < n; i++)
            for (size_t j = 0; !rc && j < n; j++) {
                if (!open[i * n + j]) continue;
                /* the element (i, j), and for real values its mirror (j, i) */
                int decided = 1, mirror = P == 1 && i != j;
                bigint pb[4];
                entry pe[4];
                for (int b = 0; b < 4; b++) big_init(&pb[b]);
                for (int h = 0; !rc && decided && h < 1 + mirror; h++)
                    for (int q = 0; !rc && decided && q < (int)P; q++) {
                        int k = h * 2 + q;
                        if (zp[(i * n + j) * P + (size_t)q]) {
                            if (!(rc = floatfmt_special(&pb[k], &x->out.f, ENCODING_ZERO, x->rnd == ROUND_TOWARD_NEGATIVE))) rc = entry_value(&pe[k], VALUE_FINITE, 0, &zero, 0);
                            continue;
                        }
                        if ((rc = dyad_neg(&t, AT(&E, i, j, 0))) || (rc = dyad_add_exact(&lo, AT(&Gt, i, j, q), &t)) ||
                            (rc = dyad_add_exact(&hi, AT(&Gt, i, j, q), AT(&E, i, j, 0))))
                            break;
                        int none = 1;
                        if (!rc && !holds_short(&lo, &hi, &t) && (rc = interval_rounding(&pb[k], &pe[k], &none, &x->out.f, x->rnd, x->ovf, &lo, &hi))) break;
                        if (none) decided = 0;
                    }
                if (!rc && decided) {
                    for (int h = 0; h < 1 + mirror; h++)
                        for (int q = 0; q < (int)P; q++) {
                            size_t slot = m * cells + ((h ? j * n + i : i * n + j)) * P + (size_t)q;
                            bytes_store(x->enc + slot * x->size, x->size, &pb[h * 2 + q]);
                            x->entries[slot] = pe[h * 2 + q];
                        }
                    open[i * n + j] = 0;
                    left--;
                }
                for (int b = 0; b < 4; b++) big_free(&pb[b]);
            }
        /* short values: the whole check, or the exact path for short candidates at once */
        if (!rc && left && x->status[m] < 0) rc = candidates_backward(x, m, &A, &gL, &Lc, &Rc, &Gt, &E, open, zp, &left, &Gp, pk, next_rung(p, tried));
    }
    free(radu);
    free(Eu);
    /* the rest exactly, per block */
    if (!rc && !nonfinite && left && x->status[m] < 0) rc = grad_exact_blocks(x, m, &A, &gL, open, zp, open, &left, NULL, NULL);
    if (!rc && (nonfinite || x->status[m] >= 0)) {
        for (size_t a = 0; !rc && a < cells; a++) {
            size_t slot = m * cells + a;
            if (!(rc = floatfmt_encode(&bits, &x->out.f, VALUE_NAN, 0, &zero, 0, x->rnd, x->ovf))) rc = entry_value(&x->entries[slot], VALUE_NAN, 0, &zero, 0);
            if (!rc) bytes_store(x->enc + slot * x->size, x->size, &bits);
        }
    }
    dyad_free(&v.v);
    big_free(&bits);
    big_free(&zero);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&t);
    for (int a = 0; a < made; a++) cmat_free(mats[a]);
    free(open);
    free(zp);
    free(pk);
    return rc;
}

/* ------------------------------------------------------------------ the backward's forward bound (proofs/cholesky.md, The backward)

   An implementation's factor L' lies within the forward's tolerance of the reference's Lr (|L' - Lr| <= rad), and its
   gradient G' passes the check: |L'^H G' L' - M2(L')| <= B(|L'|, |G'|) (grad_bound). grad_box gives G~ and E with
   |G(L', gL') - G~| <= E over the box and Z >= |L'^-1|, so |G' - G(L')| <= delta with delta <= Z^T B(|G~| + E + delta) Z,
   an affine map with nonnegative coefficients and a positive constant term: a strict super-solution e (Phi(e) <= e)
   bounds delta. Each part's interval G~ +- (E + e) then goes through the final rounding; no bound (the forward's, the
   box's, or the fixed point's) makes the element's range unbounded. */

void cbtol_free(cbtol *x) {
    free(x->R);
    free(x->T);
    free(x->D);
    free(x->rg);
    free(x->Gr);
    free(x->tol);
    free(x->low);
    free(x->high);
    free(x->flags);
    memset(x, 0, sizeof *x);
}

int cbtol_init(cbtol *x, size_t count, size_t n, int parts, const partfmt *in, const partfmt *out, const partfmt *f64, const floatfmt *compute, int flush,
               int rnd, int ovf, const unsigned char *R, int r_big, const unsigned char *T, int t_big, const unsigned char *D, int d_big,
               const unsigned char *rg, int rg_big, const unsigned char *Gr, int gr_big) {
    memset(x, 0, sizeof *x);
    x->count = count, x->n = n, x->parts = parts, x->in = *in, x->out = *out, x->f64 = *f64, x->c = *compute, x->flush = flush, x->rnd = rnd, x->ovf = ovf;
    x->r_big = r_big, x->t_big = t_big, x->d_big = d_big, x->rg_big = rg_big, x->gr_big = gr_big;
    size_t cells = count * n * n * (size_t)parts, osz = part_size(out), fsz = part_size(f64);
    x->R = malloc(cells * osz + 1);
    x->T = malloc(cells * fsz + 1);
    x->D = malloc(cells * part_size(in) + 1);
    x->rg = rg ? malloc(cells * fsz + 1) : NULL;
    x->Gr = malloc(cells * osz + 1);
    x->tol = calloc(cells + 1, fsz);
    x->low = calloc(cells + 1, osz);
    x->high = calloc(cells + 1, osz);
    x->flags = calloc(cells + 1, 1);
    if (!x->R || !x->T || !x->D || (rg && !x->rg) || !x->Gr || !x->tol || !x->low || !x->high || !x->flags) {
        cbtol_free(x);
        return EXACTREF_NOMEM;
    }
    memcpy(x->R, R, cells * osz);
    memcpy(x->T, T, cells * fsz);
    memcpy(x->D, D, cells * part_size(in));
    if (rg) memcpy(x->rg, rg, cells * fsz);
    memcpy(x->Gr, Gr, cells * osz);
    return 0;
}

int cbtol_tile(cbtol *x, size_t m) {
    size_t n = x->n, P = (size_t)x->parts, nn = n * n, cells = nn * P, osz = part_size(&x->out), fsz = part_size(&x->f64);
    cmat Lt = {0, 0, NULL}, rad = {0, 0, NULL}, gL = {0, 0, NULL}, rgm = {0, 0, NULL}, Gt = {0, 0, NULL}, E = {0, 0, NULL};
    cmat *mats[] = {&Lt, &rad, &gL, &rgm, &Gt, &E};
    int complexes[] = {1, 0, 1, 0, 1, 0};
    int made = 0, rc = 0;
    for (; !rc && made < 6; made++) rc = cmat_init(mats[made], n, complexes[made] ? x->parts : 1);
    ub *aL = calloc(nn + 1, sizeof *aL), *agL = calloc(nn + 1, sizeof *agL), *aM2 = calloc(nn + 1, sizeof *aM2), *aG0 = calloc(nn + 1, sizeof *aG0),
       *aG = calloc(nn + 1, sizeof *aG), *Zu = calloc(nn + 1, sizeof *Zu), *B = calloc(nn + 1, sizeof *B), *Y = calloc(nn + 1, sizeof *Y),
       *e = calloc(nn + 1, sizeof *e), *arg = x->rg ? calloc(nn + 1, sizeof *arg) : NULL;
    if (!rc && (!aL || !agL || !aM2 || !aG0 || !aG || !Zu || !B || !Y || !e || (x->rg && !arg))) rc = EXACTREF_NOMEM;
    value v;
    dyad_init(&v.v);
    dyad lo, hi, t, w;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&t);
    dyad_init(&w);
    int bounded = 1;
    /* Lr and its radius (|.| of the parts' tolerances), gL and its radii (lower) */
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j <= i; j++)
            for (size_t q = 0; !rc && q < P; q++) {
                size_t at = m * cells + (i * n + j) * P + q;
                if ((rc = part_read(&v, &x->out, x->R, at, x->r_big))) break;
                if (v.kind != VALUE_FINITE) bounded = 0;
                else if ((rc = dyad_copy(AT(&Lt, i, j, q), &v.v))) break;
                if ((rc = part_read(&v, &x->f64, x->T, at, x->t_big))) break;
                if (v.kind != VALUE_FINITE) bounded = 0;
                else if ((rc = dyad_add(AT(&rad, i, j, 0), AT(&rad, i, j, 0), &v.v, CW, 1))) break;
                if ((rc = part_read(&v, &x->in, x->D, at, x->d_big))) break;
                if (v.kind != VALUE_FINITE) bounded = 0;
                else if ((rc = dyad_copy(AT(&gL, i, j, q), &v.v))) break;
                if (x->rg) {
                    if ((rc = part_read(&v, &x->f64, x->rg, at, x->rg_big))) break;
                    if (v.kind != VALUE_FINITE) bounded = 0;
                    else rc = dyad_add(AT(&rgm, i, j, 0), AT(&rgm, i, j, 0), &v.v, CW, 1);
                }
            }
    int ok = 0;
    imat IL, W, Gi;
    imat_clear(&IL);
    imat_clear(&W);
    imat_clear(&Gi);
    ub *radu = calloc(nn + 1, sizeof *radu), *Eu = calloc(nn + 1, sizeof *Eu);
    if (!rc && (!radu || !Eu)) rc = EXACTREF_NOMEM;
    for (size_t a = 0; !rc && a < nn; a++) {
        if ((rc = ub_of_dyad(&radu[a], &rad.v[a]))) break;
        if (arg) rc = ub_of_dyad(&arg[a], &rgm.v[a]);
    }
    /* Lr as points, W ~ Lr^-1, and the box's enclosure */
    if (!rc && bounded && !(rc = im_init(&IL, n, n, 2, x->parts)) && !(rc = im_of_cmat(&IL, &Lt, 1)) && !(rc = imat_tri_inverse(&W, &IL)))
        rc = grad_box(&Gi, Eu, Zu, &ok, &IL, &W, radu, &gL, arg);
    if (!rc && ok) rc = cmat_of_im(&Gt, &Gi);
    for (size_t a = 0; !rc && ok && a < nn; a++) rc = ub_to_dyad(&E.v[a], Eu[a]);
    imat_free(&IL);
    imat_free(&W);
    imat_free(&Gi);
    free(radu);
    free(Eu);
    if (!rc && !ok) bounded = 0;
    if (!rc && bounded) {
        /* magnitudes over the box: |L'| <= |Lr| + rad, |gL'| <= |gL| + rg, |M2| <= Phi|(tril(|L'|^T |gL'|)) */
        for (size_t a = 0; !rc && a < nn; a++) {
            ub r1, r2;
            if ((rc = cabs_up(&t, &Lt, a / n, a % n)) || (rc = dyad_add(&t, &t, &rad.v[a], CW, 1)) || (rc = ub_of_dyad(&aL[a], &t))) break;
            if ((rc = cabs_up(&t, &gL, a / n, a % n)) || (rc = dyad_add(&t, &t, &rgm.v[a], CW, 1)) || (rc = ub_of_dyad(&agL[a], &t))) break;
            if ((rc = cabs_up(&t, &Gt, a / n, a % n)) || (rc = ub_of_dyad(&r1, &t)) || (rc = ub_of_dyad(&r2, &E.v[a]))) break;
            aG0[a] = ub_add(r1, r2);
        }
        if (!rc) rc = ub_matmul(Y, aL, 1, agL, 0, n);
        for (size_t k = 0; !rc && k < n; k++)
            for (size_t l = 0; l < n; l++) aM2[k * n + l] = ub_shift(k >= l ? Y[k * n + l] : Y[l * n + k], -1);
        /* delta: three rounds from 0, then the strict test at (1 + 2**-8) e */
        for (int round = 0; !rc && bounded && round < 4; round++) {
            if (round == 3)
                for (size_t a = 0; a < nn; a++) e[a] = ub_mul(e[a], ub_make(257, -8));
            for (size_t a = 0; a < nn; a++) aG[a] = ub_add(aG0[a], e[a]);
            int b = 0;
            if ((rc = grad_bound(B, &b, aL, aG, agL, aM2, NULL, n, x->parts, &x->c, &x->out.f, x->flush))) break;
            if (!b) {
                bounded = 0;
                break;
            }
            if ((rc = ub_matmul(Y, Zu, 1, B, 0, n)) || (rc = ub_matmul(B, Y, 0, Zu, 0, n))) break;
            if (round < 3) {
                memcpy(e, B, nn * sizeof *e);
            } else {
                for (size_t a = 0; a < nn; a++)
                    if (!ub_le(B[a], e[a])) bounded = 0;
            }
        }
    }
    bigint btol, blow, bhigh, ref;
    big_init(&btol);
    big_init(&blow);
    big_init(&bhigh);
    big_init(&ref);
    for (size_t i = 0; !rc && i < n; i++)
        for (size_t j = 0; !rc && j < n; j++)
            for (size_t q = 0; !rc && q < P; q++) {
                size_t slot = m * cells + (i * n + j) * P + q;
                if ((rc = bytes_load(&ref, x->Gr + slot * osz, osz, x->gr_big))) break;
                int fl = 0, possible = bounded ? 0 : FLAG_ANY;
                if ((rc = dyad_set_si(&lo, 0, 0)) || (rc = dyad_set_si(&hi, 0, 0))) break;
                if (bounded) {
                    if ((rc = ub_to_dyad(&w, e[i * n + j])) || (rc = dyad_add(&w, &w, AT(&E, i, j, 0), CW, 1)) ||
                        (rc = sub_dir(&lo, AT(&Gt, i, j, q), &w, CW + 64, 0)) || (rc = dyad_add(&hi, AT(&Gt, i, j, q), &w, CW + 64, 1)))
                        break;
                }
                if ((rc = final_bounds(&btol, &blow, &bhigh, &fl, &x->out.f, &x->f64.f, x->rnd, x->ovf, x->flush, x->c.emin, &lo, &hi, &ref, CW, possible))) break;
                bytes_store(x->tol + slot * fsz, fsz, &btol);
                bytes_store(x->low + slot * osz, osz, &blow);
                bytes_store(x->high + slot * osz, osz, &bhigh);
                x->flags[slot] = (unsigned char)fl;
            }
    big_free(&btol);
    big_free(&blow);
    big_free(&bhigh);
    big_free(&ref);
    dyad_free(&v.v);
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&t);
    dyad_free(&w);
    for (int a = 0; a < made; a++) cmat_free(mats[a]);
    free(aL);
    free(agL);
    free(aM2);
    free(aG0);
    free(aG);
    free(Zu);
    free(B);
    free(Y);
    free(e);
    free(arg);
    return rc;
}
