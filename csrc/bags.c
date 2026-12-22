/* embedding_bag's mean backward reference for table rows whose bags' sizes have a least common multiple past int64
   (proofs/embedding_bag.md, The backward): each element's exact sum of g / n over its picks, rounded once. */

#include <string.h>

#include "exactref.h"

/* For elements i0 .. i1 - 1 of the rows (row k holds elements k dim .. k dim + dim - 1, and its picks are start[k] ..
   start[k + 1] - 1, each a row bag[j] of g from a bag of n[j] >= 1 indices): the sum of g[bag[j] dim + d] / n[j],
   formed exactly as the sum of (L / n[j]) g[...] over L, L the least common multiple of the row's sizes, then rounded
   once to out (rnd, ovf) with its entry. Infinities and NaN follow IEEE 754's addition. */
int bag_mean_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *pg, const unsigned char *g, int g_big,
                       const floatfmt *out, size_t dim, const int64_t *start, const int64_t *bag, const int64_t *n, size_t i0, size_t i1,
                       size_t size, int rnd, int ovf) {
    value v;
    v.kind = VALUE_FINITE;
    v.neg = 0;
    dyad_init(&v.v);
    dyad acc, term;
    dyad_init(&acc);
    dyad_init(&term);
    bigint L, w, t, c, num, den, bits;
    bigint *all[] = {&L, &w, &t, &c, &num, &den, &bits};
    for (size_t k = 0; k < sizeof all / sizeof *all; k++) big_init(all[k]);
    int64_t row = -1;
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        int64_t k = (int64_t)(i / dim);
        size_t d = i % dim;
        if (k != row) {
            /* the row's L: lcm(L, n) = L n / gcd(L, n) */
            row = k;
            if ((rc = big_set_word(&L, 1, 0))) break;
            for (int64_t j = start[k]; !rc && j < start[k + 1]; j++) {
                if (!(rc = big_set_word(&w, (uint64_t)n[j], 0)) && !(rc = big_gcd(&t, &L, &w)) && !(rc = big_div(&c, &w, &t, 0)))
                    rc = big_mul(&L, &L, &c);
            }
            if (rc) break;
        }
        int nan = 0, plus = 0, minus = 0;
        if ((rc = dyad_set_si(&acc, 0, 0))) break;
        for (int64_t j = start[k]; !rc && j < start[k + 1]; j++) {
            if ((rc = part_read(&v, pg, g, (size_t)bag[j] * dim + d, g_big))) break;
            if (v.kind == VALUE_NAN) {
                nan = 1;
            } else if (v.kind == VALUE_INFINITE) {
                if (v.neg) minus = 1;
                else plus = 1;
            } else if (v.v.m.n) {
                /* (L / n) g, exactly */
                if (!(rc = big_div_word(&c, &L, (uint64_t)n[j], 0)) && !(rc = big_mul(&term.m, &c, &v.v.m))) {
                    term.m.neg = v.neg && term.m.n;
                    term.e = v.v.e;
                    rc = dyad_add_exact(&acc, &acc, &term);
                }
            }
        }
        if (rc) break;
        int kind = nan || (plus && minus) ? VALUE_NAN : plus || minus ? VALUE_INFINITE : VALUE_FINITE, neg = minus && !plus;
        entry e;
        if (kind == VALUE_FINITE) {
            /* acc / L = |M| 2**E / L as num / den, with the sign of M */
            /* an exact zero sum is +0, -0 when rounding toward -inf (IEEE 754's sum, as the product call gives) */
            neg = acc.m.n ? acc.m.neg : rnd == ROUND_TOWARD_NEGATIVE;
            bigint a = big_magnitude(&acc.m);
            if (!(rc = big_shl(&num, &a, acc.e > 0 ? acc.e : 0)) && !(rc = big_shl(&den, &L, acc.e < 0 ? -acc.e : 0)) &&
                !(rc = encode_quotient(&bits, out, VALUE_FINITE, neg, &num, &den, rnd, ovf)))
                rc = entry_ratio(&e, neg, &num, &den);
        } else if (!(rc = big_set_word(&num, 0, 0)) && !(rc = big_set_word(&den, 1, 0)) &&
                   !(rc = encode_quotient(&bits, out, kind, neg, &num, &den, rnd, ovf))) {
            rc = entry_value(&e, kind, neg, &num, 0);
        }
        if (rc) break;
        size_t el = i - i0;
        bytes_store(enc + el * size, size, &bits);
        flags[el] = e.flag;
        memcpy(mids + el * ENTRY_WIDTH, e.mid, ENTRY_WIDTH);
    }
    dyad_free(&v.v);
    dyad_free(&acc);
    dyad_free(&term);
    for (size_t k = 0; k < sizeof all / sizeof *all; k++) big_free(all[k]);
    return rc;
}
