/* Enclosures of ln 2, exp, log, pi, cos and sin (internal), each proven in proofs/foundations.md:
   ln 2 by the series 2 atanh(1/3) in fixed point (Lemma Q); exp by reduction modulo ln 2, a Taylor
   series of positive terms in fixed point and squarings (Lemma X); log by
   2 atanh((y - 1) / (y + 1)) in fixed point and a multiple of ln 2 (Lemma Y); pi by Machin's
   formula in fixed point (Lemma M); cos and sin by reduction modulo pi / 2 and their alternating
   Taylor series in fixed point (Lemma Z). A lower end is computed with floors and roundings toward
   -inf throughout, an upper end with ceilings and roundings toward +inf, so the intervals contain
   the exact values; exp's and log's are at most 2**(3 - p) wide relative to their value (2**(2 - p)
   for ln 2), pi's at most 2**(4 - p) wide, cos's 2**(3 - p) and sin's 2**(4 - p) min(1, |x|). */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"
#include "words.h"

/* A precision at which bigfloat.c's operations on these operands are exact. */
#define EXACT ((int64_t)1 << 40)

/* ln 2 lies in [LN2_LO, LN2_HI] / 2**4160: Lemma Q's sums L and U + 1 at W = 4160, computed once with exact
   integers; the tests check them against MPFR. */
#define LN2_BITS 4160
static const uint64_t LN2_LO[66] = {
    0x85db6ab03a49ba7d, 0x175eb4afc8daadd8, 0xf07afff3a892374e, 0x8f6826250dea891e,
    0xcecb72f19c38339d, 0x5f6f7cebac9f45ae, 0x6c472096e76115c0, 0x972cd18bfbbd9d42,
    0x0ab111bbbd67c724, 0x473826fda0c238b9, 0x61c1696dd24aaebd, 0x156e0c292413d5e3,
    0x95184460dc4e7487, 0xd7622658901e646a, 0xef2f0ce2d7373958, 0x2ac5b61cc4e9207c,
    0x57339ba2beba7d05, 0x0060e49908391a0c, 0x621363196af50302, 0x05c128d53d0bd2f9,
    0x36e02b20cee886b9, 0x0bbb16faf3d949f2, 0x422183edc9942109, 0x5e9222b88c66d3c5,
    0x61affd446b1ca3cf, 0x268a5c1f9538b982, 0x8d6f5177fbcf0755, 0xa17293d1228a4ef9,
    0x44a02554731cdc8e, 0x96d4e6d330af889b, 0x5570b6c68f969834, 0x7598a1951ae273ee,
    0x4d162db3b365853d, 0x5f50b5185064c18b, 0x078f735d1b2db31b, 0xae313cdb6c606cb1,
    0x955d5179b1e17b9d, 0x0c480a5417350d2c, 0x074db6015cfe7aa3, 0x6a9c7f8a5e148e82,
    0x25669b333564a337, 0x4c1a1e0bd1d6095d, 0xcccc4e659393514c, 0xc943e732b479cd33,
    0x17460775db8990e5, 0x7d2e23de1400b396, 0xee569d6dfc1efa15, 0x610d30f88fe551a2,
    0x07f4ca11fb5bfb90, 0xda2d97c50f3fd5c6, 0x655fa1872f20e3a2, 0xf5dfa6bd38303248,
    0x72ce87b19d6548ca, 0x256fa0ec7657f74b, 0xb9ea9bc3b136603b, 0x1acbda11317c387e,
    0x3e96ca16224ae8c5, 0x27573b291169b825, 0xed2eae35c1382144, 0x559552fb4afa1b10,
    0xe7b876206debac98, 0x8a0d175b8baafa2b, 0x40f343267298b62d, 0xc9e3b39803f2f6af,
    0xb17217f7d1cf79ab, 0x0000000000000000,
};
static const uint64_t LN2_HI[66] = {
    0x85db6ab03a49bf9f, 0x175eb4afc8daadd8, 0xf07afff3a892374e, 0x8f6826250dea891e,
    0xcecb72f19c38339d, 0x5f6f7cebac9f45ae, 0x6c472096e76115c0, 0x972cd18bfbbd9d42,
    0x0ab111bbbd67c724, 0x473826fda0c238b9, 0x61c1696dd24aaebd, 0x156e0c292413d5e3,
    0x95184460dc4e7487, 0xd7622658901e646a, 0xef2f0ce2d7373958, 0x2ac5b61cc4e9207c,
    0x57339ba2beba7d05, 0x0060e49908391a0c, 0x621363196af50302, 0x05c128d53d0bd2f9,
    0x36e02b20cee886b9, 0x0bbb16faf3d949f2, 0x422183edc9942109, 0x5e9222b88c66d3c5,
    0x61affd446b1ca3cf, 0x268a5c1f9538b982, 0x8d6f5177fbcf0755, 0xa17293d1228a4ef9,
    0x44a02554731cdc8e, 0x96d4e6d330af889b, 0x5570b6c68f969834, 0x7598a1951ae273ee,
    0x4d162db3b365853d, 0x5f50b5185064c18b, 0x078f735d1b2db31b, 0xae313cdb6c606cb1,
    0x955d5179b1e17b9d, 0x0c480a5417350d2c, 0x074db6015cfe7aa3, 0x6a9c7f8a5e148e82,
    0x25669b333564a337, 0x4c1a1e0bd1d6095d, 0xcccc4e659393514c, 0xc943e732b479cd33,
    0x17460775db8990e5, 0x7d2e23de1400b396, 0xee569d6dfc1efa15, 0x610d30f88fe551a2,
    0x07f4ca11fb5bfb90, 0xda2d97c50f3fd5c6, 0x655fa1872f20e3a2, 0xf5dfa6bd38303248,
    0x72ce87b19d6548ca, 0x256fa0ec7657f74b, 0xb9ea9bc3b136603b, 0x1acbda11317c387e,
    0x3e96ca16224ae8c5, 0x27573b291169b825, 0xed2eae35c1382144, 0x559552fb4afa1b10,
    0xe7b876206debac98, 0x8a0d175b8baafa2b, 0x40f343267298b62d, 0xc9e3b39803f2f6af,
    0xb17217f7d1cf79ab, 0x0000000000000000,
};

/* Lemma Q: ln 2 in [lo, hi], at most p bits each. */
int ln2_bounds(dyad *lo, dyad *hi, int64_t p) {
    dyad l, h;
    dyad_init(&l);
    dyad_init(&h);
    size_t n = sizeof LN2_LO / sizeof *LN2_LO;
    int rc = 0;
    if (p <= LN2_BITS - 64) {
        if (big_reserve(&l.m, n) || big_reserve(&h.m, n)) {
            rc = EXACTREF_NOMEM;
        } else {
            memcpy(l.m.w, LN2_LO, sizeof LN2_LO);
            memcpy(h.m.w, LN2_HI, sizeof LN2_HI);
            l.m.n = h.m.n = n;
            l.e = h.e = -LN2_BITS;
        }
    } else {
        /* the series at W = p + 8 + bits(p + 72) */
        int64_t W0 = p + 8, W = W0 + word_bits((uint64_t)(W0 + 64));
        int64_t odd = (W * 10000 + 15848) / 15849, N = odd / 2 + 1; /* 3**(2N + 1) > 2**W */
        size_t m = (size_t)((W + 1) / 64 + 2);
        uint64_t *a = calloc(5 * m, sizeof *a);
        if (!a) return EXACTREF_NOMEM;
        uint64_t *b = a + m, *t = a + 2 * m, *sum_lo = a + 3 * m, *sum_hi = a + 4 * m;
        a[(W + 1) / 64] = (uint64_t)1 << ((W + 1) % 64);
        memcpy(b, a, m * sizeof *b);
        /* a = floor(2**(W + 1) / 3), b its ceiling */
        if (nat_div_word(a, a, m, 3)) {
            memcpy(b, a, m * sizeof *b);
            nat_add_word(b, 1, m);
        } else {
            memcpy(b, a, m * sizeof *b);
        }
        for (int64_t j = 0; j < N; j++) {
            uint64_t d = (uint64_t)(2 * j + 1);
            nat_div_word(t, a, m, d); /* floor(a_j / (2j + 1)) */
            nat_add(sum_lo, sum_lo, t, m, 0);
            memcpy(t, b, m * sizeof *t); /* ceil(b_j / (2j + 1)) */
            nat_add_word(t, d - 1, m);
            nat_div_word(t, t, m, d);
            nat_add(sum_hi, sum_hi, t, m, 0);
            nat_div_word(a, a, m, 9);
            nat_add_word(b, 8, m);
            nat_div_word(b, b, m, 9);
        }
        nat_add_word(sum_hi, 1, m); /* the rest is below 3**-(2N + 1) < 2**-W */
        if (big_reserve(&l.m, m) || big_reserve(&h.m, m)) {
            rc = EXACTREF_NOMEM;
        } else {
            memcpy(l.m.w, sum_lo, m * sizeof *sum_lo);
            memcpy(h.m.w, sum_hi, m * sizeof *sum_hi);
            l.m.n = h.m.n = m;
            l.e = h.e = -W;
        }
        free(a);
    }
    if (!rc) {
        big_trim(&l.m);
        big_trim(&h.m);
        rc = dyad_rnd(lo, &l, p, 0);
        if (!rc) rc = dyad_rnd(hi, &h, p, 1);
    }
    dyad_free(&l);
    dyad_free(&h);
    return rc;
}

static int64_t isqrt64(int64_t v) {
    int64_t r = 0;
    while ((r + 1) * (r + 1) <= v) r++;
    return r;
}

/* Lemma X, steps 4 and 5: E * 2**-F bounds exp(t) from below (!up) or above (up), for a dyadic
   |t| < 1, with s = t / 2**K and N Taylor terms whose rest is at most 2**-(F + 1). */
static int exp_fixed(bigint *E, const dyad *t, int64_t K, int64_t N, int64_t F, int up) {
    int negative = dyad_sign(t) < 0;
    int side = negative ? !up : up; /* the side of exp(|s|) wanted: 1 / exp(|s|) reverses it */
    dyad a;
    dyad_init(&a);
    bigint A, term, sum, one;
    big_init(&A);
    big_init(&term);
    big_init(&sum);
    big_init(&one);
    int rc = dyad_copy(&a, t);
    if (!rc) {
        a.m.neg = 0;
        if (!(rc = dyad_shift(&a, -K)))           /* |s| = |t| / 2**K */
            rc = dyad_to_fixed(&A, &a, F, side); /* A: |s| 2**F, rounded to the side */
    }
    if (!rc && !(rc = big_set_word(&one, 1, 0)) && !(rc = big_shl(&term, &one, F))) rc = big_shl(&sum, &one, F);
    for (int64_t j = 1; !rc && j < N; j++) {
        /* term_j = term_(j-1) A / (j 2**F), rounded to the side */
        if ((rc = big_mul(&term, &term, &A)) || (rc = big_shr(&term, &term, F, side)) || (rc = big_div_word(&term, &term, (uint64_t)j, side))) break;
        rc = big_add(&sum, &sum, &term);
    }
    if (!rc && side) rc = big_add(&sum, &sum, &one); /* the rest: under half a unit */
    if (!rc) {
        if (negative) {
            /* exp(s) = 1 / exp(|s|): 2**(2F) / sum, rounded to the wanted end */
            bigint num;
            big_init(&num);
            if (!(rc = big_shl(&num, &one, 2 * F))) rc = big_div(E, &num, &sum, up);
            big_free(&num);
        } else {
            rc = big_shl(E, &sum, 0);
        }
    }
    /* square K times: exp(s)**(2**K) = exp(t) */
    for (int64_t k = 0; !rc && k < K; k++) {
        if (!(rc = big_mul(E, E, E))) rc = big_shr(E, E, F, up);
    }
    dyad_free(&a);
    big_free(&A);
    big_free(&term);
    big_free(&sum);
    big_free(&one);
    return rc;
}

/* Lemma X: exp(x) in [lo * 2**n, hi * 2**n], lo and hi at most p bits. */
int exp_bounds(dyad *lo, dyad *hi, bigint *n, const dyad *x, int64_t p) {
    int sign = dyad_sign(x);
    int64_t top = x->e + big_bits(&x->m);
    n->n = 0;
    n->neg = 0;
    if (!sign) {
        int rc = dyad_set_si(lo, 1, 0);
        return rc ? rc : dyad_set_si(hi, 1, 0);
    }
    if (top <= -(p + 4)) {
        /* step 1: |x| < 2**-(p + 4), so exp(x) lies in [1, 1 + 2**-(p + 2)] for x > 0 and in
           [1 - 2**-(p + 3), 1] for x < 0 */
        dyad one, end;
        dyad_init(&one);
        dyad_init(&end);
        int rc = dyad_set_si(&one, 1, 0);
        if (!rc) rc = dyad_set_si(&end, sign, sign > 0 ? -(p + 2) : -(p + 3));
        if (!rc) rc = dyad_add(&end, &one, &end, EXACT, 0);
        if (!rc) rc = sign > 0 ? dyad_copy(lo, &one) : dyad_rnd(lo, &end, p, 0);
        if (!rc) rc = sign > 0 ? dyad_rnd(hi, &end, p, 1) : dyad_copy(hi, &one);
        dyad_free(&one);
        dyad_free(&end);
        return rc;
    }
    int64_t T = top > 0 ? top : 0, K = isqrt64(p) + 1, F;
    if (K < 2) K = 2;
    F = p + K + 26;
    /* N: K N + sum_{j=2..N} floor(log2 j) >= F + 2, so the rest 2**(1 - K N) / N! <= 2**-(F + 1) */
    int64_t N = 1, total = K;
    while (total < F + 2) {
        N++;
        total += K + word_bits((uint64_t)N) - 1;
    }
    dyad l2lo, l2hi, q, half, tlo, thi, nd, prod, end;
    dyad_init(&l2lo);
    dyad_init(&l2hi);
    dyad_init(&q);
    dyad_init(&half);
    dyad_init(&tlo);
    dyad_init(&thi);
    dyad_init(&nd);
    dyad_init(&prod);
    dyad_init(&end);
    /* step 2: ln 2 to W = F + T + 8 bits, and n near x / ln 2 */
    int rc = ln2_bounds(&l2lo, &l2hi, F + T + 8);
    if (!rc) rc = dyad_div(&q, x, &l2lo, T + 16, 0);
    if (!rc) rc = dyad_set_si(&half, 1, -1);
    if (!rc) rc = dyad_add(&q, &q, &half, EXACT, 0);
    if (!rc) rc = dyad_to_fixed(n, &q, 0, 0);
    /* step 3: t = x - n ln 2, exactly at each end of ln 2's enclosure */
    if (!rc && !(rc = big_shl(&nd.m, n, 0))) {
        nd.e = 0;
        int positive = !n->neg;
        /* the larger multiple of ln 2 gives the smaller t */
        if (!(rc = dyad_mul(&prod, &nd, positive ? &l2hi : &l2lo, EXACT, 0))) {
            prod.m.neg = prod.m.n ? !prod.m.neg : 0;
            rc = dyad_add(&tlo, x, &prod, EXACT, 0);
        }
        if (!rc && !(rc = dyad_mul(&prod, &nd, positive ? &l2lo : &l2hi, EXACT, 0))) {
            prod.m.neg = prod.m.n ? !prod.m.neg : 0;
            rc = dyad_add(&thi, x, &prod, EXACT, 0);
        }
    }
    /* |t| < 1: its top bit at most 0 */
    if (!rc && ((dyad_sign(&tlo) && tlo.e + big_bits(&tlo.m) > 0) || (dyad_sign(&thi) && thi.e + big_bits(&thi.m) > 0))) rc = EXACTREF_INTERNAL;
    /* steps 4 to 6 at each end */
    if (!rc && !(rc = exp_fixed(&end.m, &tlo, K, N, F, 0))) {
        end.e = end.m.n ? -F : 0;
        rc = dyad_rnd(lo, &end, p, 0);
    }
    if (!rc && !(rc = exp_fixed(&end.m, &thi, K, N, F, 1))) {
        end.e = end.m.n ? -F : 0;
        rc = dyad_rnd(hi, &end, p, 1);
    }
    dyad_free(&l2lo);
    dyad_free(&l2hi);
    dyad_free(&q);
    dyad_free(&half);
    dyad_free(&tlo);
    dyad_free(&thi);
    dyad_free(&nd);
    dyad_free(&prod);
    dyad_free(&end);
    return rc;
}

/* Lemma M, one series: with a_j and b_j the floor and ceiling of 2**W / k**(2j + 1), sums over m words of N_k
   terms (d below 10000 log2 k): lp and ln what L_k adds and subtracts (floors of a_j / (2j + 1) for even j, ceilings
   of b_j / (2j + 1) for odd j), up and un U_k's (the ceilings and floors exchanged) */
static void atan_sums(uint64_t *lp, uint64_t *ln, uint64_t *up, uint64_t *un, uint64_t *a, uint64_t *b, uint64_t *t, size_t m,
                      int64_t W, uint64_t k, int64_t d) {
    int64_t c = ((W + 2) * 10000 + d - 1) / d, N = c / 2 + 1; /* k**(2N + 1) > 2**(W + 2) */
    memset(a, 0, m * sizeof *a);
    a[W / 64] = (uint64_t)1 << (W % 64);
    int inexact = nat_div_word(a, a, m, k) != 0;
    memcpy(b, a, m * sizeof *b);
    if (inexact) nat_add_word(b, 1, m);
    for (int64_t j = 0; j < N; j++) {
        uint64_t q = (uint64_t)(2 * j + 1);
        nat_div_word(t, a, m, q); /* floor(a_j / (2j + 1)) */
        nat_add(j % 2 ? un : lp, j % 2 ? un : lp, t, m, 0);
        if (nat_div_word(t, b, m, q)) nat_add_word(t, 1, m); /* ceil(b_j / (2j + 1)) */
        nat_add(j % 2 ? ln : up, j % 2 ? ln : up, t, m, 0);
        nat_div_word(a, a, m, k * k);
        if (nat_div_word(b, b, m, k * k)) nat_add_word(b, 1, m);
    }
}

/* Lemma M: pi in [lo, hi], at most p bits each, from 16 atan(1/5) - 4 atan(1/239) at W = p + 16 + bits(p). */
int pi_bounds(dyad *lo, dyad *hi, int64_t p) {
    int64_t W = p + 16 + word_bits((uint64_t)p);
    size_t m = (size_t)((W + 4) / 64 + 2);
    uint64_t *buf = calloc(13 * m, sizeof *buf);
    if (!buf) return EXACTREF_NOMEM;
    uint64_t *s5 = buf, *s239 = buf + 4 * m, *a = buf + 8 * m, *b = buf + 9 * m, *t = buf + 10 * m, *x = buf + 11 * m, *y = buf + 12 * m;
    /* s[0 .. 3]: L_k's added and subtracted terms, then U_k's */
    atan_sums(s5, s5 + m, s5 + 2 * m, s5 + 3 * m, a, b, t, m, W, 5, 23219);
    atan_sums(s239, s239 + m, s239 + 2 * m, s239 + 3 * m, a, b, t, m, W, 239, 79009);
    dyad end;
    dyad_init(&end);
    int rc = 0;
    for (int side = 0; !rc && side < 2; side++) {
        /* lower: 16 (L_5 - 1) - 4 (U_239 + 1); upper: 16 (U_5 + 1) - 4 (L_239 - 1) */
        const uint64_t *k5 = s5 + (side ? 2 : 0) * m, *k239 = s239 + (side ? 0 : 2) * m;
        nat_mul_word(x, k5, m, 16, 0); /* the terms added */
        nat_addmul_word(x, k239 + m, m, 4);
        nat_mul_word(y, k5 + m, m, 16, 0); /* and subtracted */
        nat_addmul_word(y, k239, m, 4);
        if (side)
            nat_add_word(x, 20, m);
        else
            nat_add_word(y, 20, m);
        nat_sub(x, x, y, m, 0);
        if (!(rc = big_reserve(&end.m, m))) {
            memcpy(end.m.w, x, m * sizeof *x);
            end.m.n = m;
            end.m.neg = 0;
            end.e = end.m.n ? -W : 0;
            big_trim(&end.m);
            rc = dyad_rnd(side ? hi : lo, &end, p, side);
        }
    }
    dyad_free(&end);
    free(buf);
    return rc;
}

/* sum += v, or sum -= v (negative); v >= 0 */
static int add_signed(bigint *sum, bigint *v, int negative) {
    if (negative && v->n) v->neg = 1;
    int rc = big_add(sum, sum, v);
    v->neg = 0;
    return rc;
}

/* Lemma Z, step 4: 2**G cos(t0) in [c[0], c[1]] and 2**G sin(|t0|) in [s[0], s[1]], for a dyadic |t0| < 1, by the
   Taylor series in fixed point: l_k and h_k bound 2**G |t0|**k / k! from below and above, through the first h_K <= 1,
   and each sum moves one unit outward for the rest. */
static int cos_sin_fixed(bigint *c, bigint *s, const dyad *t0, int64_t G) {
    dyad a;
    bigint Alo, Ahi, l, h, one;
    dyad_init(&a);
    big_init(&Alo);
    big_init(&Ahi);
    big_init(&l);
    big_init(&h);
    big_init(&one);
    int rc = dyad_abs(&a, t0);
    if (!rc) rc = dyad_to_fixed(&Alo, &a, G, 0);
    if (!rc) rc = dyad_to_fixed(&Ahi, &a, G, 1);
    if (!rc && !(rc = big_set_word(&one, 1, 0)) && !(rc = big_shl(&l, &one, G)) && !(rc = big_shl(&h, &one, G)) && !(rc = big_copy(&c[0], &l)))
        rc = big_copy(&c[1], &l);
    if (!rc) {
        s[0].n = s[1].n = 0;
        s[0].neg = s[1].neg = 0;
    }
    for (int64_t k = 1; !rc; k++) {
        if (k > G + 2) { /* the lemma ends the terms by k = G */
            rc = EXACTREF_INTERNAL;
            break;
        }
        if ((rc = big_mul(&l, &l, &Alo)) || (rc = big_shr(&l, &l, G, 0)) || (rc = big_div_word(&l, &l, (uint64_t)k, 0))) break;
        if ((rc = big_mul(&h, &h, &Ahi)) || (rc = big_shr(&h, &h, G, 1)) || (rc = big_div_word(&h, &h, (uint64_t)k, 1))) break;
        bigint *sum = k % 2 ? s : c;
        int minus = k % 4 >= 2; /* the signs + - - + of k = 0, 1, 2, 3 modulo 4 */
        if ((rc = add_signed(&sum[0], minus ? &h : &l, minus)) || (rc = add_signed(&sum[1], minus ? &l : &h, minus))) break;
        if (big_bits(&h) <= 1) break; /* h_k <= 1: every term left out is below one unit */
    }
    if (!rc && !(rc = add_signed(&c[0], &one, 1)) && !(rc = add_signed(&c[1], &one, 0)) && !(rc = add_signed(&s[0], &one, 1)))
        rc = add_signed(&s[1], &one, 0);
    dyad_free(&a);
    big_free(&Alo);
    big_free(&Ahi);
    big_free(&l);
    big_free(&h);
    big_free(&one);
    return rc;
}

/* Lemma Z: cos x in [c[0], c[1]] and sin x in [s[0], s[1]], at most p bits each. */
int cos_sin_bounds(dyad *c, dyad *s, const dyad *x, int64_t p) {
    int sign = dyad_sign(x), rc = 0;
    if (!sign) {
        if ((rc = dyad_set_si(&c[0], 1, 0)) || (rc = dyad_set_si(&c[1], 1, 0)) || (rc = dyad_set_si(&s[0], 0, 0))) return rc;
        return dyad_set_si(&s[1], 0, 0);
    }
    int64_t top = x->e + big_bits(&x->m);
    if (top <= -(p + 4)) {
        /* step 1: cos x in [1 - 2**-(2p + 9), 1], sin x between x and x (1 - 2**-(2p + 8)) */
        dyad one, end;
        dyad_init(&one);
        dyad_init(&end);
        rc = dyad_set_si(&one, 1, 0);
        if (!rc) rc = dyad_set_si(&end, -1, -(2 * p + 9));
        if (!rc) rc = dyad_add_exact(&end, &one, &end);
        if (!rc) rc = dyad_rnd(&c[0], &end, p, 0);
        if (!rc) rc = dyad_copy(&c[1], &one);
        if (!rc && !(rc = dyad_neg(&end, x)) && !(rc = dyad_shift(&end, -(2 * p + 8)))) {
            rc = dyad_add_exact(&end, x, &end);
        }
        if (!rc) rc = dyad_rnd(&s[0], sign > 0 ? &end : x, p, 0);
        if (!rc) rc = dyad_rnd(&s[1], sign > 0 ? x : &end, p, 1);
        dyad_free(&one);
        dyad_free(&end);
        return rc;
    }
    int64_t T = top > 0 ? top : 0, G = p + 16 + word_bits((uint64_t)p) + (top < 0 ? -top : 0);
    dyad pilo, pihi, q, half, tlo, thi, nd, prod, slack, end[4];
    bigint n, fc[2], fs[2];
    dyad_init(&pilo);
    dyad_init(&pihi);
    dyad_init(&q);
    dyad_init(&half);
    dyad_init(&tlo);
    dyad_init(&thi);
    dyad_init(&nd);
    dyad_init(&prod);
    dyad_init(&slack);
    for (int k = 0; k < 4; k++) dyad_init(&end[k]);
    big_init(&n);
    for (int k = 0; k < 2; k++) {
        big_init(&fc[k]);
        big_init(&fs[k]);
    }
    if (top >= 0) {
        /* step 2: pi to W = G + T + 8 bits, and n near 2x / pi */
        rc = pi_bounds(&pilo, &pihi, G + T + 8);
        if (!rc && !(rc = dyad_copy(&q, x)) && !(rc = dyad_shift(&q, 1))) {
            rc = dyad_div(&q, &q, &pilo, T + 16, 0);
        }
        if (!rc) rc = dyad_set_si(&half, 1, -1);
        if (!rc) rc = dyad_add(&q, &q, &half, EXACT, 0);
        if (!rc) rc = dyad_to_fixed(&n, &q, 0, 0);
    }
    /* step 3: t = x - n pi / 2, exactly at each end of pi's enclosure (t = x for n = 0) */
    if (!rc) rc = dyad_copy(&tlo, x);
    if (!rc) rc = dyad_copy(&thi, x);
    if (!rc && n.n && !(rc = big_copy(&nd.m, &n))) {
        nd.e = -1;
        int positive = !n.neg;
        /* the larger multiple of pi gives the smaller t */
        if (!(rc = dyad_mul(&prod, &nd, positive ? &pihi : &pilo, EXACT, 0)) && !(rc = dyad_neg(&prod, &prod))) rc = dyad_add_exact(&tlo, x, &prod);
        if (!rc && !(rc = dyad_mul(&prod, &nd, positive ? &pilo : &pihi, EXACT, 0)) && !(rc = dyad_neg(&prod, &prod)))
            rc = dyad_add_exact(&thi, x, &prod);
    }
    /* |t| < 1: its top bit at most 0 */
    if (!rc && ((dyad_sign(&tlo) && tlo.e + big_bits(&tlo.m) > 0) || (dyad_sign(&thi) && thi.e + big_bits(&thi.m) > 0))) rc = EXACTREF_INTERNAL;
    /* step 4 at t0 = t_lo: end[0 .. 1] cos t0, end[2 .. 3] sin t0 */
    if (!rc) rc = cos_sin_fixed(fc, fs, &tlo, G);
    for (int k = 0; !rc && k < 2; k++) {
        if (!(rc = dyad_from_big(&end[k], &fc[k], -G))) rc = dyad_from_big(&end[2 + k], &fs[k], -G);
    }
    if (!rc && dyad_sign(&tlo) < 0) { /* sin t0 = -sin |t0| */
        if (!(rc = dyad_neg(&prod, &end[2])) && !(rc = dyad_neg(&end[2], &end[3]))) rc = dyad_copy(&end[3], &prod);
    }
    /* step 5: the quadrant n mod 4 maps (cos t, sin t) to (cos x, sin x) */
    int r = n.n ? (int)(n.w[0] & 3) : 0;
    if (n.neg) r = (4 - r) & 3;
    int from_c = r % 2 ? 2 : 0, from_s = r % 2 ? 0 : 2; /* cos x from sin t for odd r, sin x from cos t */
    int neg_c = r == 1 || r == 2, neg_s = r >= 2;
    /* step 6: each enclosure moved t_hi - t_lo outward, then rounded outward to p bits */
    if (!rc && !(rc = dyad_neg(&slack, &tlo))) rc = dyad_add_exact(&slack, &thi, &slack);
    for (int k = 0; !rc && k < 2; k++) {
        dyad *out = k ? s : c;
        int from = k ? from_s : from_c, negate = k ? neg_s : neg_c;
        for (int side = 0; !rc && side < 2; side++) {
            /* a negated enclosure exchanges its ends */
            if (negate)
                rc = dyad_neg(&prod, &end[from + 1 - side]);
            else
                rc = dyad_copy(&prod, &end[from + side]);
            if (!rc && side) rc = dyad_add_exact(&prod, &prod, &slack);
            if (!rc && !side && !(rc = dyad_neg(&q, &slack))) rc = dyad_add_exact(&prod, &prod, &q);
            if (!rc) rc = dyad_rnd(&out[side], &prod, p, side);
        }
    }
    dyad_free(&pilo);
    dyad_free(&pihi);
    dyad_free(&q);
    dyad_free(&half);
    dyad_free(&tlo);
    dyad_free(&thi);
    dyad_free(&nd);
    dyad_free(&prod);
    dyad_free(&slack);
    for (int k = 0; k < 4; k++) dyad_free(&end[k]);
    big_free(&n);
    for (int k = 0; k < 2; k++) {
        big_free(&fc[k]);
        big_free(&fs[k]);
    }
    return rc;
}

/* Lemma Z over an interval: cos and sin over [lo, hi] in [c[0], c[1]] and [s[0], s[1]], at most p bits each: the hull
   of their enclosures at lo and hi, and +-1 where a multiple of pi / 2 inside makes one an extreme. */
int cos_sin_range(dyad *c, dyad *s, const dyad *lo, const dyad *hi, int64_t p) {
    dyad t, c2[2], s2[2], pl, ph, u;
    bigint jlo, jhi;
    dyad_init(&t);
    dyad_init(&pl);
    dyad_init(&ph);
    dyad_init(&u);
    for (int k = 0; k < 2; k++) {
        dyad_init(&c2[k]);
        dyad_init(&s2[k]);
    }
    big_init(&jlo);
    big_init(&jhi);
    int rc = dyad_neg(&t, lo), full = 0;
    if (!rc && !(rc = dyad_add_exact(&t, hi, &t)) && !(rc = dyad_set_si(&u, 7, 0))) full = dyad_cmp(&t, &u) >= 0; /* past 2 pi */
    if (!rc && full) {
        for (int k = 0; !rc && k < 2; k++)
            if (!(rc = dyad_set_si(&c[k], k ? 1 : -1, 0))) rc = dyad_set_si(&s[k], k ? 1 : -1, 0);
    } else if (!rc && !(rc = cos_sin_bounds(c, s, lo, p)) && dyad_cmp(lo, hi) != 0 && !(rc = cos_sin_bounds(c2, s2, hi, p))) {
        if (dyad_cmp(&c2[0], &c[0]) < 0) rc = dyad_copy(&c[0], &c2[0]);
        if (!rc && dyad_cmp(&c2[1], &c[1]) > 0) rc = dyad_copy(&c[1], &c2[1]);
        if (!rc && dyad_cmp(&s2[0], &s[0]) < 0) rc = dyad_copy(&s[0], &s2[0]);
        if (!rc && dyad_cmp(&s2[1], &s[1]) > 0) rc = dyad_copy(&s[1], &s2[1]);
        /* the integers j in [2 lo / pi, 2 hi / pi], those bounds rounded outward at p + 8 bits past their integer part: j pi / 2
           for the critical points inside */
        int64_t tl = dyad_sign(lo) ? lo->e + big_bits(&lo->m) : 0, th = dyad_sign(hi) ? hi->e + big_bits(&hi->m) : 0;
        int64_t T = tl > th ? tl : th, q = p + 8 + (T > 0 ? T : 0);
        if (!rc) rc = pi_bounds(&pl, &ph, q);
        if (!rc && !(rc = dyad_copy(&t, lo)) && !(rc = dyad_shift(&t, 1))) {
            if (!(rc = dyad_div(&u, &t, dyad_sign(lo) >= 0 ? &ph : &pl, q, 0))) rc = dyad_to_fixed(&jlo, &u, 0, 1);
        }
        if (!rc && !(rc = dyad_copy(&t, hi)) && !(rc = dyad_shift(&t, 1))) {
            if (!(rc = dyad_div(&u, &t, dyad_sign(hi) >= 0 ? &pl : &ph, q, 1))) rc = dyad_to_fixed(&jhi, &u, 0, 0);
        }
        /* jhi - jlo < 5: hi - lo < 7 */
        if (!rc && jlo.n && !(rc = big_copy(&t.m, &jlo))) {
            t.m.neg = !t.m.neg;
            rc = big_add(&t.m, &jhi, &t.m);
        } else if (!rc) {
            rc = big_copy(&t.m, &jhi);
        }
        int64_t count = !rc && t.m.n ? (t.m.neg ? -(int64_t)t.m.w[0] : (int64_t)t.m.w[0]) + 1 : 1;
        if (!rc && t.m.n > 1) rc = EXACTREF_INTERNAL;
        int r = jlo.n ? (int)(jlo.w[0] & 3) : 0;
        if (jlo.neg) r = (4 - r) & 3;
        for (int64_t k = 0; !rc && k < count; k++, r = (r + 1) & 3) {
            /* cos is 1 at j = 0, -1 at j = 2 (mod 4); sin is 1 at j = 1, -1 at j = 3 */
            dyad *f = r % 2 ? s : c;
            rc = dyad_set_si(&f[r < 2 ? 1 : 0], r < 2 ? 1 : -1, 0);
        }
    }
    dyad_free(&t);
    dyad_free(&pl);
    dyad_free(&ph);
    dyad_free(&u);
    for (int k = 0; k < 2; k++) {
        dyad_free(&c2[k]);
        dyad_free(&s2[k]);
    }
    big_free(&jlo);
    big_free(&jhi);
    return rc;
}

/* Lemma Y, step 3: a bound of atanh(zeta) for a dyadic |zeta| < 1/4, from below (!up) or above
   (up): the series of a = |zeta|, terms a**(2j + 1) / (2j + 1) > 0, in fixed point at
   G = w - top(a) + 8 fractional bits, N terms and the rest under a unit; atanh is odd. */
static int atanh_fixed(dyad *out, const dyad *zeta, int64_t w, int up) {
    if (!dyad_sign(zeta)) return dyad_set_si(out, 0, 0);
    int negative = dyad_sign(zeta) < 0, side = negative ? !up : up;
    int64_t G = w - (zeta->e + big_bits(&zeta->m)) + 8, N = (G + 3) / 4 + 1; /* 16**-N <= 2**-(G + 4) */
    dyad a;
    dyad_init(&a);
    bigint A, A2, P, term, sum, one;
    big_init(&A);
    big_init(&A2);
    big_init(&P);
    big_init(&term);
    big_init(&sum);
    big_init(&one);
    int rc = dyad_copy(&a, zeta);
    if (!rc) {
        a.m.neg = 0;
        rc = dyad_to_fixed(&A, &a, G, side); /* A: a 2**G */
    }
    if (!rc && !(rc = big_mul(&A2, &A, &A))) rc = big_shr(&A2, &A2, G, side); /* A2: a**2 2**G */
    if (!rc && !(rc = big_shl(&P, &A, 0))) rc = big_shl(&sum, &A, 0);
    for (int64_t j = 1; !rc && j < N; j++) {
        /* P_j = P_(j-1) A2 / 2**G, the j-th term P_j / (2j + 1), rounded to the side */
        if ((rc = big_mul(&P, &P, &A2)) || (rc = big_shr(&P, &P, G, side)) || (rc = big_div_word(&term, &P, (uint64_t)(2 * j + 1), side))) break;
        rc = big_add(&sum, &sum, &term);
    }
    if (!rc && side && !(rc = big_set_word(&one, 1, 0))) rc = big_add(&sum, &sum, &one); /* the rest */
    if (!rc && !(rc = big_shl(&out->m, &sum, 0))) {
        out->m.neg = negative && out->m.n;
        out->e = out->m.n ? -G : 0;
    }
    dyad_free(&a);
    big_free(&A);
    big_free(&A2);
    big_free(&P);
    big_free(&term);
    big_free(&sum);
    big_free(&one);
    return rc;
}

/* Lemma Y: log(m * 2**e) in [lo, hi] for an integer m > 0 and any integer e, lo and hi at most
   p bits. */
int log_bounds(dyad *lo, dyad *hi, const bigint *m, const bigint *e, int64_t p) {
    if (!m->n || m->neg) return EXACTREF_LOG_DOMAIN;
    int64_t b = big_bits(m), w = p + 16;
    dyad y, one, d, yp1, zlo, zhi, llo, lhi, l2lo, l2hi, kd, prod;
    dyad_init(&y);
    dyad_init(&one);
    dyad_init(&d);
    dyad_init(&yp1);
    dyad_init(&zlo);
    dyad_init(&zhi);
    dyad_init(&llo);
    dyad_init(&lhi);
    dyad_init(&l2lo);
    dyad_init(&l2hi);
    dyad_init(&kd);
    dyad_init(&prod);
    bigint k, shift;
    big_init(&k);
    big_init(&shift);
    /* step 1: x = y * 2**k with y in [3/4, 3/2); y >= 3/2 when m's two top bits are set */
    int high = b >= 2 && ((m->w[(b - 2) / 64] >> ((b - 2) % 64)) & 1);
    int rc = big_shl(&y.m, m, 0);
    y.e = y.m.n ? (high ? -b : -(b - 1)) : 0;
    if (!rc && !(rc = big_set_si(&shift, high ? b : b - 1))) rc = big_add(&k, e, &shift);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    /* step 2: d = y - 1 and y + 1, exactly; z = d / (y + 1) rounded down and up */
    if (!rc) {
        dyad neg_one;
        dyad_init(&neg_one);
        rc = dyad_set_si(&neg_one, -1, 0);
        if (!rc) rc = dyad_add(&d, &y, &neg_one, EXACT, 0);
        if (!rc) rc = dyad_add(&yp1, &y, &one, EXACT, 0);
        dyad_free(&neg_one);
    }
    if (!rc) {
        if (!dyad_sign(&d)) {
            rc = dyad_set_si(&llo, 0, 0);
            if (!rc) rc = dyad_set_si(&lhi, 0, 0);
        } else if (!(rc = dyad_div(&zlo, &d, &yp1, w, 0)) && !(rc = dyad_div(&zhi, &d, &yp1, w, 1)) &&
                   !(rc = atanh_fixed(&llo, &zlo, w, 0)) && !(rc = atanh_fixed(&lhi, &zhi, w, 1)) && !(rc = dyad_shift(&llo, 1)) &&
                   !(rc = dyad_shift(&lhi, 1))) { /* step 3: log y = 2 atanh(z), atanh increasing */
        }
    }
    /* step 4: + k ln 2 */
    if (!rc && k.n) {
        int64_t kb = big_bits(&k), w2 = w + kb;
        if (!(rc = ln2_bounds(&l2lo, &l2hi, w2 + 8)) && !(rc = big_shl(&kd.m, &k, 0))) {
            kd.e = 0;
            /* k ln 2 in [k * l2lo, k * l2hi] for k > 0, the ends swapped for k < 0 */
            if (!(rc = dyad_mul(&prod, &kd, k.neg ? &l2hi : &l2lo, EXACT, 0))) rc = dyad_add(&llo, &llo, &prod, w2, 0);
            if (!rc && !(rc = dyad_mul(&prod, &kd, k.neg ? &l2lo : &l2hi, EXACT, 1))) rc = dyad_add(&lhi, &lhi, &prod, w2, 1);
        }
    }
    /* step 5 */
    if (!rc) rc = dyad_rnd(lo, &llo, p, 0);
    if (!rc) rc = dyad_rnd(hi, &lhi, p, 1);
    dyad_free(&y);
    dyad_free(&one);
    dyad_free(&d);
    dyad_free(&yp1);
    dyad_free(&zlo);
    dyad_free(&zhi);
    dyad_free(&llo);
    dyad_free(&lhi);
    dyad_free(&l2lo);
    dyad_free(&l2hi);
    dyad_free(&kd);
    dyad_free(&prod);
    big_free(&k);
    big_free(&shift);
    return rc;
}

/* Lemma W: exp(R) - 1 bounded from above (up) or below as m 2**-e (2**63 <= m < 2**64), for
   R = r 2**-s with 2**63 <= r < 2**64 and s >= 68 (0 < R < 2**-4), on words: the series
   S = sum R**k / (k + 1)! in fixed point (2**62 = 1), each term rounded to the side, stopped at a
   term of at most one unit (up, then one unit added for the rest) or of 0 (down); then r S. */
void exp_small(uint64_t *m, int64_t *e, uint64_t r, int64_t s, int up) {
    int64_t shift = s - 64;
    uint64_t rho; /* R 2**64 rounded to the side */
    if (shift >= 64)
        rho = up ? 1 : 0;
    else
        rho = (r >> shift) + (up && (r & (((uint64_t)1 << shift) - 1)) != 0);
    uint64_t t = (uint64_t)1 << 62, sum = t;
    for (uint64_t k = 2; up ? t > 1 : t > 0; k++) {
        uint64_t lo, hi;
        lo = word_mul(&hi, t, rho);
        hi += up && lo != 0;
        t = hi / k + (up && hi % k != 0);
        sum += t;
    }
    if (up) sum += 1;
    uint64_t lo, hi;
    lo = word_mul(&hi, r, sum); /* r S < 2**127, at least 2**125 */
    int lz = word_clz(hi);
    uint64_t kept = lz ? hi << lz | lo >> (64 - lz) : hi, rest = lo << lz;
    int64_t at = s - 2 + lz; /* exp(R) - 1 ~ kept 2**-at */
    if (up && rest) {
        kept++;
        if (!kept) {
            kept = (uint64_t)1 << 63;
            at--;
        }
    }
    *m = kept;
    *e = at;
}

/* Lemma W at three words: for R = r 2**-s with 2**191 <= r < 2**192 (three words) and s >= 196 (0 < R < 2**-4), m (three
   words, its top bit set) and e with exp(R) - 1 <= m 2**-e <= (exp(R) - 1)(1 + 2**-183) when up, and
   (exp(R) - 1)(1 - 2**-183) <= m 2**-e <= exp(R) - 1 otherwise. */
void exp_small3(uint64_t *m, int64_t *e, const uint64_t *r, int64_t s, int up) {
    int64_t shift = s - 192;
    uint64_t rho[3] = {0, 0, 0}, t[3] = {0, 0, (uint64_t)1 << 62}, sum[4] = {0, 0, (uint64_t)1 << 62, 0}, prod[6], wide[7];
    if (shift >= 192) {
        rho[0] = up ? 1 : 0;
    } else {
        /* rho = R 2**192 rounded to the side */
        size_t words = (size_t)(shift / 64);
        int b = (int)(shift % 64);
        uint64_t lost = 0;
        for (size_t i = 0; i < words; i++) lost |= r[i];
        if (b) lost |= r[words] & (((uint64_t)1 << b) - 1);
        for (size_t i = 0; i + words < 3; i++) rho[i] = b ? r[i + words] >> b | (i + words + 1 < 3 ? r[i + words + 1] << (64 - b) : 0) : r[i + words];
        if (up && lost) nat_add_word(rho, 1, 3);
    }
    for (uint64_t k = 2; up ? (t[2] | t[1]) || t[0] > 1 : (t[2] | t[1] | t[0]) != 0; k++) {
        /* t = ceil(ceil(t rho / 2**192) / k), or floors */
        nat_mul(prod, t, 3, rho, 3);
        t[0] = prod[3];
        t[1] = prod[4];
        t[2] = prod[5];
        if (up && (prod[0] | prod[1] | prod[2])) nat_add_word(t, 1, 3);
        if (nat_div_word(t, t, 3, k) && up) nat_add_word(t, 1, 3);
        sum[3] += nat_add(sum, sum, t, 3, 0);
    }
    if (up) nat_add_word(sum, 1, 4);
    nat_mul(prod, r, 3, sum, 3); /* r S < 2**383, at least 2**381 */
    int lz = word_clz(prod[5]);
    for (int i = 0; i < 6; i++) wide[i] = prod[i];
    wide[6] = 0;
    if (lz) nat_shl(wide, wide, 6, lz);
    *e = s - 2 + lz; /* exp(R) - 1 ~ (the top three words) 2**-e */
    m[0] = wide[3];
    m[1] = wide[4];
    m[2] = wide[5];
    if (up && (wide[0] | wide[1] | wide[2]) && nat_add_word(m, 1, 3)) { /* carried out of the top: 2**192 */
        m[2] = (uint64_t)1 << 63;
        *e -= 1;
    }
}

/* exp(x) rounded to the side, for |x| < 2**-4: 1 + Lemma W at three words (for x < 0, 1 / exp(|x|)), rounded to p bits;
   *ok 0, and r unchanged, when |x| (rounded to 192 bits) is not below 2**-4. */
int exp_near_one(dyad *r, int *ok, const dyad *x, int64_t p, int up) {
    *ok = 0;
    if (!x->m.n) {
        *ok = 1;
        return dyad_set_si(r, 1, 0);
    }
    if (x->e + big_bits(&x->m) > -4) return 0;
    int negative = x->m.neg, side = negative ? !up : up; /* the side of exp(|x|) - 1 wanted */
    dyad a, one, sum;
    dyad_init(&a);
    dyad_init(&one);
    dyad_init(&sum);
    int rc = dyad_abs(&a, x);
    if (!rc) rc = dyad_rnd(&a, &a, 192, side); /* |x| to the side, at most 192 bits */
    if (!rc && a.e + big_bits(&a.m) <= -4) { /* not rounded up to 2**-4 */
        *ok = 1;
        int64_t b = big_bits(&a.m);
        uint64_t rw[4] = {0, 0, 0, 0}, mw[3];
        /* rw = |x|'s integer moved up to 192 bits */
        size_t words = (size_t)((192 - b) / 64);
        int sh = (int)((192 - b) % 64);
        for (size_t i = 0; i < a.m.n; i++) rw[i + words] = a.m.w[i];
        if (sh) nat_shl(rw, rw, 3, sh);
        int64_t s = 192 - b - a.e, e;
        exp_small3(mw, &e, rw, s, side);
        if (!(rc = big_reserve(&sum.m, 3))) {
            for (int i = 0; i < 3; i++) sum.m.w[i] = mw[i];
            sum.m.n = 3;
            sum.m.neg = 0;
            big_trim(&sum.m);
            sum.e = sum.m.n ? -e : 0;
            if (!(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_add_exact(&sum, &sum, &one)))
                rc = negative ? dyad_div(r, &one, &sum, p, up) : dyad_rnd(r, &sum, p, up);
        }
    }
    dyad_free(&a);
    dyad_free(&one);
    dyad_free(&sum);
    return rc;
}

/* exp(x) rounded to the side (Lemma X), as one dyad; EXACTREF_OVERFLOW where its exponent passes every dyad's, at once
   for |x| >= 2**63 (its exponent n then has |n| > 2**62) */
int exp_end(dyad *r, const dyad *x, int64_t p, int up) {
    if (x->m.n && x->e + big_bits(&x->m) - 1 >= 63) return EXACTREF_OVERFLOW;
    dyad lo, hi;
    bigint n;
    dyad_init(&lo);
    dyad_init(&hi);
    big_init(&n);
    int rc = exp_bounds(&lo, &hi, &n, x, p);
    if (!rc && (n.n > 1 || (n.n && n.w[0] >> 62))) rc = EXACTREF_OVERFLOW; /* 2**n past every exponent */
    if (!rc && !(rc = dyad_copy(r, up ? &hi : &lo)) && n.n) rc = dyad_shift(r, n.neg ? -(int64_t)n.w[0] : (int64_t)n.w[0]);
    dyad_free(&lo);
    dyad_free(&hi);
    big_free(&n);
    return rc;
}

/* exp(x) rounded to the side; below -2**40, 0 down and exp(-2**40) up */
int exp_clamped(dyad *r, const dyad *x, int64_t p, int up) {
    if (dyad_sign(x) < 0 && x->e + big_bits(&x->m) - 1 >= 40) {
        if (!up) return dyad_set_si(r, 0, 0);
        dyad f;
        dyad_init(&f);
        int rc = dyad_set_si(&f, -1, 40);
        if (!rc) rc = exp_end(r, &f, p, 1);
        dyad_free(&f);
        return rc;
    }
    return exp_end(r, x, p, up);
}

/* Lemma J: lo <= exp(x) - 1 <= hi for a dyadic x != 0 with |x| < 2**62, each end of at most p + 16 bits. Below 1/2 in
   magnitude it is the series x + x**2 / 2 + ... of a = |x|, every term rounded down for the lower sum and up for the
   upper one, through the first term below 2**-(p + 2) a, and one more such term for the rest; for x < 0,
   -A / (1 + A) with A = exp(a) - 1. From 1/2 it is Lemma X's ends less 1. */
int expm1_bounds(dyad *lo, dyad *hi, const dyad *x, int64_t p) {
    int64_t w = p + 16;
    dyad a, one, k, tl, th, sl, sh, t, u;
    dyad *all[] = {&a, &one, &k, &tl, &th, &sl, &sh, &t, &u};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    int negative = dyad_sign(x) < 0, rc = dyad_abs(&a, x);
    if (!rc) rc = dyad_set_si(&one, 1, 0);
    if (!rc && top_bit(&a) < -1) {
        if (!(rc = dyad_copy(&tl, &a)) && !(rc = dyad_copy(&th, &a)) && !(rc = dyad_copy(&sl, &a))) rc = dyad_copy(&sh, &a);
        for (int64_t n = 2; !rc; n++) {
            if ((rc = dyad_set_si(&k, n, 0)) || (rc = dyad_mul(&t, &tl, &a, w, 0)) || (rc = dyad_div(&tl, &t, &k, w, 0)) ||
                (rc = dyad_mul(&t, &th, &a, w, 1)) || (rc = dyad_div(&th, &t, &k, w, 1)) || (rc = dyad_add(&sl, &sl, &tl, w, 0)) ||
                (rc = dyad_add(&sh, &sh, &th, w, 1)))
                break;
            if (top_bit(&th) < top_bit(&a) - p - 2) break;
        }
        /* the terms after the last fall by more than 4 each time: their sum is below it */
        if (!rc) rc = dyad_add(&sh, &sh, &th, w, 1);
        if (!rc && !negative) {
            if (!(rc = dyad_copy(lo, &sl))) rc = dyad_copy(hi, &sh);
        } else if (!rc) {
            /* A / (1 + A) grows with A */
            if (!(rc = dyad_add(&t, &one, &sl, w, 1)) && !(rc = dyad_div(&u, &sl, &t, w, 0)) && !(rc = dyad_neg(hi, &u)) &&
                !(rc = dyad_add(&t, &one, &sh, w, 0)) && !(rc = dyad_div(&u, &sh, &t, w, 1)))
                rc = dyad_neg(lo, &u);
        }
    } else if (!rc) {
        one.m.neg = 1;
        if (!(rc = exp_end(&t, x, p + 3, 0)) && !(rc = exp_end(&u, x, p + 3, 1)) && !(rc = dyad_add(lo, &t, &one, w, 0))) rc = dyad_add(hi, &u, &one, w, 1);
    }
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* log of a positive dyad rounded to the side (Lemma Y) */
int log_end(dyad *r, const dyad *x, int64_t p, int up) {
    dyad lo, hi;
    bigint e;
    dyad_init(&lo);
    dyad_init(&hi);
    big_init(&e);
    int rc = big_set_si(&e, x->e);
    if (!rc) rc = log_bounds(&lo, &hi, &x->m, &e, p);
    if (!rc) rc = dyad_copy(r, up ? &hi : &lo);
    dyad_free(&lo);
    dyad_free(&hi);
    big_free(&e);
    return rc;
}

/* Lemma K, step 1: a bound of atan c for a dyadic 0 <= c <= 1, from below (!up) or above (up): three halvings
   t -> t / (1 + sqrt(1 + t**2)) where c >= 1/8, then the alternating series of t < 1/8 in fixed point at
   G = w + 8 - top(t) fractional bits, through the first term below one unit, and one unit for the rest. */
static int atan_core(dyad *out, const dyad *c, int64_t p, int64_t w, int up) {
    if (!dyad_sign(c)) return dyad_set_si(out, 0, 0);
    int64_t top = c->e + big_bits(&c->m);
    dyad t, u, v, one;
    bigint l, h, qlo, qhi, lower, upper, tl, th, unit;
    bigint *bigs[] = {&l, &h, &qlo, &qhi, &lower, &upper, &tl, &th, &unit};
    dyad_init(&t);
    dyad_init(&u);
    dyad_init(&v);
    dyad_init(&one);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    int rc = 0, k = 0;
    if (top <= -(p + 4)) {
        /* atan c between c - c**3 / 3 and c, and c**2 / 3 < 2**-(2p + 8) */
        if (up) {
            rc = dyad_copy(out, c);
        } else if (!(rc = dyad_neg(&t, c)) && !(rc = dyad_shift(&t, -(2 * p + 8))) && !(rc = dyad_add_exact(&t, c, &t))) {
            rc = dyad_rnd(out, &t, w, 0);
        }
        goto done;
    }
    if ((rc = dyad_copy(&t, c)) || (rc = dyad_set_si(&one, 1, 0))) goto done;
    if (top >= -2) {
        /* c >= 1/8: the denominator rounded against the bound's side, the quotient toward it */
        k = 3;
        for (int step = 0; !rc && step < 3; step++) {
            if ((rc = dyad_mul(&u, &t, &t, w, !up)) || (rc = dyad_add(&v, &one, &u, w, !up)) || (rc = dyad_sqrt(&u, &v, w, !up)) ||
                (rc = dyad_add(&v, &one, &u, w, !up)) || (rc = dyad_div(&u, &t, &v, w, up)))
                break;
            rc = dyad_copy(&t, &u);
        }
        if (!rc && t.e + big_bits(&t.m) > -3) rc = EXACTREF_INTERNAL; /* the lemma has t < 1/8 here */
        if (rc) goto done;
    }
    {
        int64_t G = w + 8 - (t.e + big_bits(&t.m));
        if ((rc = dyad_to_fixed(&l, &t, G, 0)) || (rc = dyad_to_fixed(&h, &t, G, 1)) || (rc = big_mul(&qlo, &l, &l)) || (rc = big_shr(&qlo, &qlo, G, 0)) ||
            (rc = big_mul(&qhi, &h, &h)) || (rc = big_shr(&qhi, &qhi, G, 1)) || (rc = big_copy(&lower, &l)) || (rc = big_copy(&upper, &h)) ||
            (rc = big_set_word(&unit, 1, 0)))
            goto done;
        for (int64_t j = 1; !rc; j++) {
            if (j > G + 2) { /* the lemma ends the terms by j = w / 6 + 3 */
                rc = EXACTREF_INTERNAL;
                break;
            }
            uint64_t odd = (uint64_t)(2 * j + 1);
            if ((rc = big_mul(&l, &l, &qlo)) || (rc = big_shr(&l, &l, G, 0)) || (rc = big_mul(&h, &h, &qhi)) || (rc = big_shr(&h, &h, G, 1))) break;
            if (!h.n || (h.n == 1 && h.w[0] <= odd)) break; /* h_j <= 2j + 1: the term left out is at most one unit */
            if ((rc = big_div_word(&tl, &l, odd, 0)) || (rc = big_div_word(&th, &h, odd, 1))) break;
            int minus = j % 2 != 0;
            if ((rc = add_signed(&lower, minus ? &th : &tl, minus))) break;
            rc = add_signed(&upper, minus ? &tl : &th, minus);
        }
        if (!rc) rc = up ? add_signed(&upper, &unit, 0) : add_signed(&lower, &unit, 1);
        if (!rc) rc = dyad_from_big(out, up ? &upper : &lower, k - G);
    }
done:
    dyad_free(&t);
    dyad_free(&u);
    dyad_free(&v);
    dyad_free(&one);
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    return rc;
}

/* Lemma K: atan2(b, a) in [lo, hi], at most p bits each, for dyadics a and b that are not both zero. The angle of a
   negative b is that of |b| negated; a caller that holds b = -0 negates the two ends itself. */
int atan2_bounds(dyad *lo, dyad *hi, const dyad *b, const dyad *a, int64_t p) {
    int sa = dyad_sign(a), sb = dyad_sign(b), rc;
    if (!sa && !sb) return EXACTREF_INTERNAL;
    if (!sb && sa > 0) {
        if ((rc = dyad_set_si(lo, 0, 0))) return rc;
        return dyad_set_si(hi, 0, 0);
    }
    int64_t w = p + 16 + word_bits((uint64_t)p);
    dyad ax, bx, q[2], c[2], pl, ph, t[2], u;
    dyad *all[] = {&ax, &bx, &q[0], &q[1], &c[0], &c[1], &pl, &ph, &t[0], &t[1], &u};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    if ((rc = dyad_abs(&ax, a)) || (rc = dyad_abs(&bx, b))) goto done;
    int steep = dyad_cmp(&bx, &ax) > 0; /* |b| > |a|: the angle from the vertical */
    const dyad *x = steep ? &ax : &bx, *y = steep ? &bx : &ax;
    if (dyad_sign(x)) {
        if ((rc = dyad_div(&q[0], x, y, w, 0)) || (rc = dyad_div(&q[1], x, y, w, 1))) goto done;
    }
    if ((rc = atan_core(&c[0], &q[0], p, w, 0)) || (rc = atan_core(&c[1], &q[1], p, w, 1))) goto done;
    if ((steep || sa < 0) && (rc = pi_bounds(&pl, &ph, w))) goto done;
    if (steep) {
        /* pi / 2 - atan(|a| / |b|) */
        for (int side = 0; side < 2; side++) {
            if ((rc = dyad_copy(&u, side ? &ph : &pl)) || (rc = dyad_shift(&u, -1)) || (rc = dyad_neg(&t[side], &c[!side])) ||
                (rc = dyad_add_exact(&t[side], &u, &t[side])))
                goto done;
        }
    } else if ((rc = dyad_copy(&t[0], &c[0])) || (rc = dyad_copy(&t[1], &c[1]))) {
        goto done;
    }
    if (sa < 0) {
        /* pi - the angle from the positive axis */
        if ((rc = dyad_neg(&u, &t[1])) || (rc = dyad_add_exact(&c[0], &pl, &u)) || (rc = dyad_neg(&u, &t[0])) || (rc = dyad_add_exact(&c[1], &ph, &u)) ||
            (rc = dyad_copy(&t[0], &c[0])) || (rc = dyad_copy(&t[1], &c[1])))
            goto done;
    }
    if (sb < 0) {
        if ((rc = dyad_neg(&u, &t[1])) || (rc = dyad_neg(&t[1], &t[0])) || (rc = dyad_copy(&t[0], &u))) goto done;
    }
    if (!(rc = dyad_rnd(lo, &t[0], p, 0))) rc = dyad_rnd(hi, &t[1], p, 1);
done:
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    return rc;
}

/* Lemma K over a box: atan2(b, a) for a in [a_lo, a_hi], which keeps one sign, and b in [b_lo, b_hi] with
   b_lo >= 0. A box that holds the origin gets its quadrant's whole range; any other the hull of its corners'. */
int atan2_range(dyad *lo, dyad *hi, const dyad *a_lo, const dyad *a_hi, const dyad *b_lo, const dyad *b_hi, int64_t p) {
    int rc;
    if (!dyad_sign(b_lo) && dyad_sign(a_lo) <= 0 && dyad_sign(a_hi) >= 0) {
        dyad pl, ph;
        dyad_init(&pl);
        dyad_init(&ph);
        if (!(rc = pi_bounds(&pl, &ph, p))) {
            if (dyad_sign(a_lo) < 0) {
                /* a <= 0: [pi / 2, pi] */
                if (!(rc = dyad_copy(lo, &pl)) && !(rc = dyad_shift(lo, -1))) rc = dyad_copy(hi, &ph);
            } else if (!(rc = dyad_set_si(lo, 0, 0)) && !(rc = dyad_copy(hi, &ph))) {
                rc = dyad_shift(hi, -1);
            }
        }
        dyad_free(&pl);
        dyad_free(&ph);
        return rc;
    }
    dyad l, h;
    dyad_init(&l);
    dyad_init(&h);
    int first = 1, wide_a = dyad_cmp(a_lo, a_hi) != 0, wide_b = dyad_cmp(b_lo, b_hi) != 0;
    rc = 0;
    for (int ia = 0; !rc && ia < 1 + wide_a; ia++) {
        for (int ib = 0; !rc && ib < 1 + wide_b; ib++) {
            if ((rc = atan2_bounds(&l, &h, ib ? b_hi : b_lo, ia ? a_hi : a_lo, p))) break;
            if (first || dyad_cmp(&l, lo) < 0) rc = dyad_copy(lo, &l);
            if (!rc && (first || dyad_cmp(&h, hi) > 0)) rc = dyad_copy(hi, &h);
            first = 0;
        }
    }
    dyad_free(&l);
    dyad_free(&h);
    return rc;
}

/* ---- The functions of one library call (proofs/hyperbolic.md, proofs/reciprocal_trig.md, proofs/inverse_trig.md,
   proofs/inverse_hyperbolic.md, proofs/exp2_log2.md, proofs/deg2rad.md): signed enclosures at a dyadic x, each
   operation rounded down for a lower end and up for an upper one at w = p + 16 bits, on operands that bound their
   values from the same sides */

#define TRY(e)                                                                                                                                       \
    do {                                                                                                                                             \
        if ((rc = (e))) goto done;                                                                                                                   \
    } while (0)

/* lo = hi = s 2**e: a point beyond every format (e = +-4 EXACT_LIMIT), which stands for a value past it */
static int far_point(dyad *lo, dyad *hi, int neg, int64_t e) {
    int rc = dyad_set_si(lo, neg ? -1 : 1, e);
    return rc ? rc : dyad_copy(hi, lo);
}

/* [lo, hi] = -[lo, hi] */
static int negate_ends(dyad *lo, dyad *hi) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_neg(&t, lo);
    if (!rc) rc = dyad_neg(lo, hi);
    if (!rc) rc = dyad_copy(hi, &t);
    dyad_free(&t);
    return rc;
}

/* [lo, hi] = the magnitudes of a one-signed interval [l, h]; *neg its sign, *ok 0 where it holds 0 */
static int magnitude_of(dyad *lo, dyad *hi, int *neg, int *ok, const dyad *l, const dyad *h) {
    *neg = dyad_sign(h) < 0;
    if (!*neg && dyad_sign(l) <= 0) {
        *ok = 0;
        return 0;
    }
    int rc = *neg ? dyad_neg(lo, h) : dyad_copy(lo, l);
    return rc ? rc : *neg ? dyad_neg(hi, l) : dyad_copy(hi, h);
}

/* ln 2 (b = 2) or ln 10 (b = 10) in [lo, hi]: Lemma Q, or Lemma Y at the dyadic 10 */
static int ln_base_bounds(dyad *lo, dyad *hi, int b, int64_t w) {
    if (b == 2) return ln2_bounds(lo, hi, w);
    dyad ten;
    dyad_init(&ten);
    int rc = dyad_set_si(&ten, 10, 0);
    if (!rc) rc = log_end(lo, &ten, w, 0);
    if (!rc) rc = log_end(hi, &ten, w, 1);
    dyad_free(&ten);
    return rc;
}

/* tanh a in [lo, hi] for a dyadic a > 0 below 2**EXP_FAR_BITS: E / (E + 2) with E = exp(2 a) - 1 (Lemma J), which
   grows with E */
static int tanh_magnitude(dyad *lo, dyad *hi, const dyad *a, int64_t w) {
    dyad d, el, eh, t;
    dyad *ds[] = {&d, &el, &eh, &t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = 0;
    TRY(dyad_copy(&d, a));
    TRY(dyad_shift(&d, 1));
    TRY(expm1_bounds(&el, &eh, &d, w));
    TRY(dyad_set_si(&d, 2, 0));
    TRY(dyad_add(&t, &el, &d, w, 1));
    TRY(dyad_div(lo, &el, &t, w, 0));
    TRY(dyad_add(&t, &eh, &d, w, 0));
    TRY(dyad_div(hi, &eh, &t, w, 1));
done:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* The magnitude of a hyperbolic function at a = |x| > 0 below 2**EXP_FAR_BITS (proofs/hyperbolic.md), p the
   enclosure's precision (coth's far form) */
static int hyperbolic_magnitude(dyad *lo, dyad *hi, int fn, const dyad *a, int64_t p, int64_t w) {
    dyad one, two, al, ah, t, u, v;
    dyad *ds[] = {&one, &two, &al, &ah, &t, &u, &v};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = 0;
    TRY(dyad_set_si(&one, 1, 0));
    TRY(dyad_set_si(&two, 2, 0));
    if (fn == FN_COSH) {
        /* h(E) = (E + 1 / E) / 2 at E = exp(a), E_lo no lower than 1, the value no lower than 1 */
        TRY(exp_end(&al, a, w, 0));
        TRY(exp_end(&ah, a, w, 1));
        if (dyad_cmp(&al, &one) < 0) TRY(dyad_copy(&al, &one));
        TRY(dyad_div(&t, &one, &al, w, 0));
        TRY(dyad_add(lo, &al, &t, w, 0));
        TRY(dyad_div(&t, &one, &ah, w, 1));
        TRY(dyad_add(hi, &ah, &t, w, 1));
        TRY(dyad_shift(lo, -1));
        TRY(dyad_shift(hi, -1));
        if (dyad_cmp(lo, &one) < 0) TRY(dyad_copy(lo, &one));
    } else if (fn == FN_SINH) {
        /* (A + A / (1 + A)) / 2 at A = exp(a) - 1, no lower than a */
        TRY(expm1_bounds(&al, &ah, a, w));
        TRY(dyad_add(&t, &one, &al, w, 1));
        TRY(dyad_div(&u, &al, &t, w, 0));
        TRY(dyad_add(lo, &al, &u, w, 0));
        TRY(dyad_add(&t, &one, &ah, w, 0));
        TRY(dyad_div(&u, &ah, &t, w, 1));
        TRY(dyad_add(hi, &ah, &u, w, 1));
        TRY(dyad_shift(lo, -1));
        TRY(dyad_shift(hi, -1));
        if (dyad_cmp(lo, a) < 0) TRY(dyad_copy(lo, a));
    } else if (fn == FN_SECH) {
        /* 2 e / (1 + e**2) at e = exp(-a), e_hi no higher than 1, the value no higher than 1 */
        TRY(dyad_neg(&v, a));
        TRY(exp_end(&al, &v, w, 0));
        TRY(exp_end(&ah, &v, w, 1));
        if (dyad_cmp(&ah, &one) > 0) TRY(dyad_copy(&ah, &one));
        TRY(dyad_mul(&t, &al, &al, w, 1));
        TRY(dyad_add(&t, &t, &one, w, 1));
        TRY(dyad_div(lo, &al, &t, w, 0));
        TRY(dyad_mul(&t, &ah, &ah, w, 0));
        TRY(dyad_add(&t, &t, &one, w, 0));
        TRY(dyad_div(hi, &ah, &t, w, 1));
        TRY(dyad_shift(lo, 1));
        TRY(dyad_shift(hi, 1));
        if (dyad_cmp(hi, &one) > 0) TRY(dyad_copy(hi, &one));
    } else if (fn == FN_CSCH) {
        /* 1 / A + 1 / (A + 2) at A = exp(a) - 1, both terms falling as A grows; no higher than 1 / a */
        TRY(expm1_bounds(&al, &ah, a, w));
        TRY(dyad_div(&t, &one, &ah, w, 0));
        TRY(dyad_add(&u, &ah, &two, w, 1));
        TRY(dyad_div(&u, &one, &u, w, 0));
        TRY(dyad_add(lo, &t, &u, w, 0));
        TRY(dyad_div(&t, &one, &al, w, 1));
        TRY(dyad_add(&u, &al, &two, w, 0));
        TRY(dyad_div(&u, &one, &u, w, 1));
        TRY(dyad_add(hi, &t, &u, w, 1));
        TRY(dyad_div(&t, &one, a, w, 1));
        if (dyad_cmp(hi, &t) > 0) TRY(dyad_copy(hi, &t));
    } else {
        /* coth: 1 + 2 / B at B = exp(2 a) - 1, falling as B grows, no lower than 1 / a; for a >= p, [1, 1 + 2**-(2 p)] */
        TRY(dyad_set_si(&t, p, 0));
        if (dyad_cmp(a, &t) >= 0) {
            TRY(dyad_copy(lo, &one));
            TRY(dyad_set_si(&t, 1, -2 * p));
            TRY(dyad_add_exact(hi, &one, &t));
            goto done;
        }
        TRY(dyad_copy(&v, a));
        TRY(dyad_shift(&v, 1));
        TRY(expm1_bounds(&al, &ah, &v, w));
        TRY(dyad_div(&t, &two, &ah, w, 0));
        TRY(dyad_add(lo, &one, &t, w, 0));
        TRY(dyad_div(&t, &two, &al, w, 1));
        TRY(dyad_add(hi, &one, &t, w, 1));
        TRY(dyad_div(&t, &one, a, w, 0));
        if (dyad_cmp(lo, &t) < 0) TRY(dyad_copy(lo, &t));
    }
done:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* lo <= f(x) <= hi for the functions of one library call and their derivatives' factors, at a dyadic x where f is
   defined, finite, and not an exact case; *ok 0 where this precision does not yet bound it (a divisor's enclosure
   holding 0). A value past every format is a point beyond it, which stands for the value: cosh, sinh, exp2, and exp10
   above (their argument's exponential at 2**EXP_FAR_BITS or more), sech and csch below. FN_PI is |x| pi. */
int elem_bounds(dyad *lo, dyad *hi, int *ok, int fn, const dyad *x, int64_t p) {
    int64_t w = p + 16;
    dyad a, one, t, u, l0, l1, c[2], s[2], m0, m1;
    dyad *ds[] = {&a, &one, &t, &u, &l0, &l1, &c[0], &c[1], &s[0], &s[1], &m0, &m1};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int neg = dyad_sign(x) < 0, rc = 0, far = x->m.n && top_bit(x) >= EXP_FAR_BITS, cn = 0, sn = 0;
    *ok = 1;
    TRY(dyad_abs(&a, x));
    TRY(dyad_set_si(&one, 1, 0));
    switch (fn) {
    case FN_COSH:
    case FN_SINH:
    case FN_SECH:
    case FN_CSCH:
    case FN_COTH:
        if (far && fn != FN_COTH) {
            TRY(far_point(lo, hi, 0, fn == FN_COSH || fn == FN_SINH ? 4 * EXACT_LIMIT : -4 * EXACT_LIMIT));
        } else {
            TRY(hyperbolic_magnitude(lo, hi, fn, &a, p, w));
        }
        if (neg && fn != FN_COSH && fn != FN_SECH) TRY(negate_ends(lo, hi));
        break;
    case FN_DSECH:
    case FN_DCSCH:
    case FN_DCOTH:
        /* sech tanh, |csch| |coth|, and csch**2, negated */
        if (far) {
            TRY(far_point(lo, hi, 0, -4 * EXACT_LIMIT));
        } else {
            TRY(hyperbolic_magnitude(&l0, &l1, fn == FN_DSECH ? FN_SECH : FN_CSCH, &a, p, w));
            if (fn == FN_DSECH) TRY(tanh_magnitude(&m0, &m1, &a, w));
            else if (fn == FN_DCSCH) TRY(hyperbolic_magnitude(&m0, &m1, FN_COTH, &a, p, w));
            else {
                TRY(dyad_copy(&m0, &l0));
                TRY(dyad_copy(&m1, &l1));
            }
            TRY(dyad_mul(lo, &l0, &m0, w, 0));
            TRY(dyad_mul(hi, &l1, &m1, w, 1));
        }
        if (fn != FN_DSECH || !neg) TRY(negate_ends(lo, hi));
        break;
    case FN_TAN:
    case FN_SEC:
    case FN_CSC:
    case FN_COT:
    case FN_DTAN:
    case FN_DSEC:
    case FN_DCSC:
    case FN_DCOT:
        /* from Lemma Z's cos and sin, cos no higher than 1, each divisor once its enclosure excludes 0 */
        TRY(cos_sin_bounds(c, s, x, w));
        if (dyad_cmp(&c[1], &one) > 0) TRY(dyad_copy(&c[1], &one));
        TRY(magnitude_of(&l0, &l1, &cn, ok, &c[0], &c[1]));
        if (*ok) TRY(magnitude_of(&m0, &m1, &sn, ok, &s[0], &s[1]));
        if (!*ok) goto done;
        if (fn == FN_TAN || fn == FN_COT) {
            /* |s| / |c|, or |c| / |s| */
            const dyad *n0 = fn == FN_TAN ? &m0 : &l0, *n1 = fn == FN_TAN ? &m1 : &l1, *d0 = fn == FN_TAN ? &l0 : &m0, *d1 = fn == FN_TAN ? &l1 : &m1;
            TRY(dyad_div(lo, n0, d1, w, 0));
            TRY(dyad_div(hi, n1, d0, w, 1));
            /* tan a > a and cot a < 1 / a for 0 < a < 1 */
            if (dyad_cmp(&a, &one) < 0 && fn == FN_TAN && dyad_cmp(lo, &a) < 0) TRY(dyad_copy(lo, &a));
            if (dyad_cmp(&a, &one) < 0 && fn == FN_COT) {
                TRY(dyad_div(&t, &one, &a, w, 1));
                if (dyad_cmp(hi, &t) > 0) TRY(dyad_copy(hi, &t));
            }
            if (cn != sn) TRY(negate_ends(lo, hi));
        } else if (fn == FN_SEC || fn == FN_CSC) {
            const dyad *d0 = fn == FN_SEC ? &l0 : &m0, *d1 = fn == FN_SEC ? &l1 : &m1;
            TRY(dyad_div(lo, &one, d1, w, 0));
            TRY(dyad_div(hi, &one, d0, w, 1));
            /* csc a > 1 / a for 0 < a < 1 */
            if (dyad_cmp(&a, &one) < 0 && fn == FN_CSC) {
                TRY(dyad_div(&t, &one, &a, w, 0));
                if (dyad_cmp(lo, &t) < 0) TRY(dyad_copy(lo, &t));
            }
            if (fn == FN_SEC ? cn : sn) TRY(negate_ends(lo, hi));
        } else {
            /* 1 / c**2, |s| / c**2, |c| / s**2, 1 / s**2 */
            int on_cos = fn == FN_DTAN || fn == FN_DSEC;
            const dyad *d0 = on_cos ? &l0 : &m0, *d1 = on_cos ? &l1 : &m1;
            const dyad *n0 = fn == FN_DSEC ? &m0 : fn == FN_DCSC ? &l0 : &one, *n1 = fn == FN_DSEC ? &m1 : fn == FN_DCSC ? &l1 : &one;
            TRY(dyad_mul(&t, d1, d1, w, 1));
            TRY(dyad_div(lo, n0, &t, w, 0));
            TRY(dyad_mul(&t, d0, d0, w, 0));
            TRY(dyad_div(hi, n1, &t, w, 1));
            if (fn == FN_DTAN && dyad_cmp(lo, &one) < 0) TRY(dyad_copy(lo, &one)); /* sec**2 >= 1 */
            /* the signs: sec tan that of sin, -csc cot the opposite of cos's, -1 / sin**2 negative */
            if ((fn == FN_DSEC && sn) || (fn == FN_DCSC && !cn) || fn == FN_DCOT) TRY(negate_ends(lo, hi));
        }
        break;
    case FN_ATAN:
        /* Lemma K at (x, 1), no higher than |x| in magnitude */
        TRY(atan2_bounds(lo, hi, &a, &one, w));
        if (dyad_cmp(hi, &a) > 0) TRY(dyad_copy(hi, &a));
        if (neg) TRY(negate_ends(lo, hi));
        break;
    case FN_ASIN:
    case FN_ACOS:
        /* s = sqrt((1 - x)(1 + x)) in [s_lo, s_hi]; asin(a) = atan2(a, s), acos(x) = atan2(s, x) */
        TRY(dyad_neg(&t, &a));
        TRY(dyad_add_exact(&t, &one, &t));
        TRY(dyad_add_exact(&u, &one, &a));
        TRY(dyad_mul_exact(&t, &t, &u));
        TRY(dyad_sqrt(&s[0], &t, w, 0));
        TRY(dyad_sqrt(&s[1], &t, w, 1));
        if (fn == FN_ASIN) {
            TRY(atan2_bounds(lo, &t, &a, &s[1], w));
            TRY(atan2_bounds(&t, hi, &a, &s[0], w));
            if (dyad_cmp(lo, &a) < 0) TRY(dyad_copy(lo, &a)); /* asin a > a */
            if (neg) TRY(negate_ends(lo, hi));
        } else {
            TRY(atan2_bounds(lo, &t, neg ? &s[1] : &s[0], x, w));
            TRY(atan2_bounds(&t, hi, neg ? &s[0] : &s[1], x, w));
        }
        break;
    case FN_ASINH:
        /* log(1 + y), y = a + a**2 / (1 + sqrt(1 + a**2)), no higher than a */
        TRY(dyad_mul_exact(&u, &a, &a));
        TRY(dyad_add_exact(&t, &one, &u));
        TRY(dyad_sqrt(&s[0], &t, w, 0));
        TRY(dyad_sqrt(&s[1], &t, w, 1));
        for (int side = 0; side < 2; side++) {
            TRY(dyad_add_exact(&t, &one, &s[!side]));
            TRY(dyad_div(&t, &u, &t, w, side));
            TRY(dyad_add_exact(&t, &t, &a));
            TRY(dyad_add_exact(&t, &t, &one));
            TRY(log_end(side ? hi : lo, &t, w, side));
        }
        if (dyad_cmp(hi, &a) > 0) TRY(dyad_copy(hi, &a));
        if (neg) TRY(negate_ends(lo, hi));
        break;
    case FN_ACOSH:
        /* log(x + sqrt((x - 1)(x + 1))) for x > 1 */
        TRY(dyad_neg(&t, &one));
        TRY(dyad_add_exact(&t, x, &t));
        TRY(dyad_add_exact(&u, x, &one));
        TRY(dyad_mul_exact(&t, &t, &u));
        for (int side = 0; side < 2; side++) {
            TRY(dyad_sqrt(&u, &t, w, side));
            TRY(dyad_add_exact(&u, &u, x));
            TRY(log_end(side ? hi : lo, &u, w, side));
        }
        break;
    case FN_ATANH:
        /* log((1 + x) / (1 - x)) / 2 past 1/4, log(1 + 2 x / (1 - x)) / 2 inside; no lower than |x| in magnitude */
        TRY(dyad_neg(&t, x));
        TRY(dyad_add_exact(&t, &one, &t));
        TRY(dyad_set_si(&u, 1, -2));
        for (int side = 0; side < 2; side++) {
            dyad *end = side ? hi : lo;
            if (dyad_cmp(&a, &u) > 0) {
                TRY(dyad_add_exact(&l0, &one, x));
                TRY(dyad_div(&l0, &l0, &t, w, side));
            } else {
                TRY(dyad_copy(&l0, x));
                TRY(dyad_shift(&l0, 1));
                TRY(dyad_div(&l0, &l0, &t, w, side));
                TRY(dyad_add_exact(&l0, &l0, &one));
            }
            TRY(log_end(end, &l0, w, side));
            TRY(dyad_shift(end, -1));
        }
        if (!neg && dyad_cmp(lo, x) < 0) TRY(dyad_copy(lo, x));
        if (neg && dyad_cmp(hi, x) > 0) TRY(dyad_copy(hi, x));
        break;
    case FN_LOGIT:
    case FN_LOGITC:
        /* for 0 < x < 1, x != 1/2 (proofs/logit.md, The enclosure): within 1/4 of 1/2 log1p(q), q = (2 x - 1) / (1 - x)
           between its quotient's ends, both above -1, each end of the logarithm by Lemma Y on the exact sum 1 + q; outside
           log(x) - log(1 - x), the lower end of one less the upper end of the other */
        TRY(dyad_neg(&t, x));
        TRY(dyad_add_exact(&t, &one, &t));
        TRY(dyad_set_si(&u, -1, -1));
        TRY(dyad_add_exact(&u, x, &u));
        TRY(dyad_abs(&u, &u));
        TRY(dyad_set_si(&l0, 1, -2));
        if (dyad_cmp(&u, &l0) <= 0) {
            TRY(dyad_set_si(&u, -1, 0));
            TRY(dyad_add_exact(&u, x, &u));
            TRY(dyad_add_exact(&u, x, &u));
            for (int side = 0; side < 2; side++) {
                TRY(dyad_div(&m0, &u, &t, w, side));
                TRY(dyad_add_exact(&m0, &m0, &one));
                TRY(log_end(side ? hi : lo, &m0, w, side));
            }
        } else {
            for (int side = 0; side < 2; side++) {
                TRY(log_end(&m0, x, w, side));
                TRY(log_end(&m1, &t, w, !side));
                TRY(dyad_neg(&m1, &m1));
                TRY(dyad_add(side ? hi : lo, &m0, &m1, w, side));
            }
        }
        break;
    case FN_EXP2:
    case FN_EXP10:
    case FN_DEXP2:
    case FN_DEXP10:
        /* exp(x ln b) from t = x ln b in [t_lo, t_hi], exact products; times ln b for a derivative */
        TRY(ln_base_bounds(&l0, &l1, fn == FN_EXP2 || fn == FN_DEXP2 ? 2 : 10, w));
        TRY(dyad_mul_exact(&m0, x, neg ? &l1 : &l0));
        TRY(dyad_mul_exact(&m1, x, neg ? &l0 : &l1));
        if ((m0.m.n && top_bit(&m0) >= EXP_FAR_BITS) || (m1.m.n && top_bit(&m1) >= EXP_FAR_BITS)) {
            TRY(far_point(lo, hi, 0, neg ? -4 * EXACT_LIMIT : 4 * EXACT_LIMIT));
            break;
        }
        TRY(exp_end(lo, &m0, w, 0));
        TRY(exp_end(hi, &m1, w, 1));
        if (fn == FN_DEXP2 || fn == FN_DEXP10) {
            TRY(dyad_mul(lo, lo, &l0, w, 0));
            TRY(dyad_mul(hi, hi, &l1, w, 1));
        }
        break;
    case FN_LOG2:
    case FN_LOG10:
        /* log(x) / ln b for x > 0, x != 1, each quotient with the divisor's end its sign calls for */
        TRY(ln_base_bounds(&l0, &l1, fn == FN_LOG2 ? 2 : 10, w));
        TRY(log_end(&m0, x, w, 0));
        TRY(log_end(&m1, x, w, 1));
        TRY(dyad_div(lo, &m0, dyad_sign(&m0) < 0 ? &l0 : &l1, w, 0));
        TRY(dyad_div(hi, &m1, dyad_sign(&m1) < 0 ? &l1 : &l0, w, 1));
        break;
    case FN_DLOG2:
    case FN_DLOG10:
        /* 1 / (x ln b) */
        TRY(ln_base_bounds(&l0, &l1, fn == FN_DLOG2 ? 2 : 10, w));
        TRY(dyad_mul_exact(&t, &a, &l1));
        TRY(dyad_div(lo, &one, &t, w, 0));
        TRY(dyad_mul_exact(&t, &a, &l0));
        TRY(dyad_div(hi, &one, &t, w, 1));
        if (neg) TRY(negate_ends(lo, hi));
        break;
    case FN_DEG2RAD:
    case FN_RAD2DEG:
    case FN_LN2X:
    case FN_LN10X:
    case FN_PI:
        /* |x| times pi / 180, 180 / pi, ln 2, ln 10, or pi */
        if (fn == FN_LN2X || fn == FN_LN10X) TRY(ln_base_bounds(&l0, &l1, fn == FN_LN2X ? 2 : 10, w));
        else TRY(pi_bounds(&l0, &l1, w));
        TRY(dyad_set_si(&t, 180, 0));
        if (fn == FN_RAD2DEG) {
            TRY(dyad_mul_exact(&u, &a, &t));
            TRY(dyad_div(lo, &u, &l1, w, 0));
            TRY(dyad_div(hi, &u, &l0, w, 1));
        } else {
            TRY(dyad_mul_exact(lo, &a, &l0));
            TRY(dyad_mul_exact(hi, &a, &l1));
            if (fn == FN_DEG2RAD) {
                TRY(dyad_div(lo, lo, &t, w, 0));
                TRY(dyad_div(hi, hi, &t, w, 1));
            }
        }
        if (neg && fn != FN_PI) TRY(negate_ends(lo, hi));
        break;
    default:
        rc = EXACTREF_INTERNAL;
    }
done:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* t_lo <= 2 pi a / n <= t_hi for every a in [a_lo, a_hi] and an integer n > 0 (proofs/trig_pi.md, The enclosure): each
   product exact and each quotient rounded outward, with the end of Lemma M's pi that the end's sign calls for */
int trig_pi_angle(dyad *t_lo, dyad *t_hi, const dyad *a_lo, const dyad *a_hi, const dyad *n, int64_t w) {
    dyad pl, ph, t;
    dyad *ds[] = {&pl, &ph, &t};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = 0;
    TRY(pi_bounds(&pl, &ph, w));
    TRY(dyad_mul_exact(&t, a_lo, dyad_sign(a_lo) >= 0 ? &pl : &ph));
    TRY(dyad_shift(&t, 1));
    TRY(dyad_div(t_lo, &t, n, w, 0));
    TRY(dyad_mul_exact(&t, a_hi, dyad_sign(a_hi) >= 0 ? &ph : &pl));
    TRY(dyad_shift(&t, 1));
    TRY(dyad_div(t_hi, &t, n, w, 1));
done:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}

/* lo <= f <= hi at the turns' remainder s = a / n, |s| <= 1/2, n > 0 (proofs/trig_pi.md, The enclosure and The
   backward), at p bits: sin, cos, or tan of t = 2 pi s for FN_SINPI, FN_COSPI, and FN_TANPI; for the derivatives
   without the period's sign, cos(t), -sin(t), and 1 / cos(t)**2 times pi scale / n (scale = 2 |Du|, n = |Nu|), and
   FN_PIRATIO's |a| pi scale / n. Lemma Z over the angle's interval, cos no higher than 1; *ok 0 where a divisor's
   enclosure holds 0. */
int trig_pi_bounds(dyad *lo, dyad *hi, int *ok, int fn, const dyad *a, const dyad *n, const dyad *scale, int64_t p) {
    int64_t w = p + 16;
    dyad tl, th, one, t, pl, ph, f0, f1, c[2], s[2];
    dyad *ds[] = {&tl, &th, &one, &t, &pl, &ph, &f0, &f1, &c[0], &c[1], &s[0], &s[1]};
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_init(ds[i]);
    int rc = 0;
    *ok = 1;
    TRY(dyad_set_si(&one, 1, 0));
    if (fn == FN_PIRATIO) {
        TRY(dyad_abs(&f0, a));
        TRY(dyad_copy(&f1, &f0));
    } else {
        TRY(trig_pi_angle(&tl, &th, a, a, n, w));
        TRY(cos_sin_range(c, s, &tl, &th, w));
        if (dyad_cmp(&c[1], &one) > 0) TRY(dyad_copy(&c[1], &one));
        if (fn == FN_SINPI || fn == FN_COSPI) {
            TRY(dyad_copy(lo, fn == FN_SINPI ? &s[0] : &c[0]));
            TRY(dyad_copy(hi, fn == FN_SINPI ? &s[1] : &c[1]));
            goto done;
        }
        if ((fn == FN_TANPI || fn == FN_DTANPI) && dyad_sign(&c[0]) <= 0 && dyad_sign(&c[1]) >= 0) {
            *ok = 0;
            goto done;
        }
        if (fn == FN_TANPI) {
            /* [s_lo, s_hi] / [c_lo, c_hi] with c one-signed: the four quotients' hull */
            const dyad *cd[2] = {&c[0], &c[1]};
            for (int k = 0; k < 4; k++) {
                TRY(dyad_div(&t, &s[k >> 1], cd[k & 1], w, 0));
                if (!k || dyad_cmp(&t, lo) < 0) TRY(dyad_copy(lo, &t));
                TRY(dyad_div(&t, &s[k >> 1], cd[k & 1], w, 1));
                if (!k || dyad_cmp(&t, hi) > 0) TRY(dyad_copy(hi, &t));
            }
            goto done;
        }
        if (fn == FN_DSINPI) {
            TRY(dyad_copy(&f0, &c[0]));
            TRY(dyad_copy(&f1, &c[1]));
        } else if (fn == FN_DCOSPI) {
            TRY(dyad_neg(&f0, &s[1]));
            TRY(dyad_neg(&f1, &s[0]));
        } else {
            /* 1 / c**2 with c one-signed: its magnitudes' ends exchanged */
            const dyad *near = dyad_sign(&c[0]) > 0 ? &c[0] : &c[1], *far = dyad_sign(&c[0]) > 0 ? &c[1] : &c[0];
            TRY(dyad_mul(&t, far, far, w, 1));
            TRY(dyad_div(&f0, &one, &t, w, 0));
            TRY(dyad_mul(&t, near, near, w, 0));
            TRY(dyad_div(&f1, &one, &t, w, 1));
        }
    }
    /* times pi scale / n, the factor positive: each end with the factor's end its sign calls for */
    TRY(pi_bounds(&pl, &ph, w));
    TRY(dyad_mul_exact(&pl, &pl, scale));
    TRY(dyad_mul_exact(&ph, &ph, scale));
    TRY(dyad_div(&tl, &pl, n, w, 0));
    TRY(dyad_div(&th, &ph, n, w, 1));
    TRY(dyad_mul(lo, &f0, dyad_sign(&f0) >= 0 ? &tl : &th, w, 0));
    TRY(dyad_mul(hi, &f1, dyad_sign(&f1) >= 0 ? &th : &tl, w, 1));
done:
    for (size_t i = 0; i < sizeof ds / sizeof *ds; i++) dyad_free(ds[i]);
    return rc;
}
#undef TRY
