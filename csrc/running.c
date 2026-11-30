/* Running sums (internal; proofs/cumulative_sum.md): the prefix sums of each row of a rows x n array of real parts.
   The exact prefixes in one pass, each rounded once; each prefix's bound updated from the one before (one rounding
   per addition in index order, or any order's bound from the prefix's mass); and the normal answer by a sequential
   emulation. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"

/* The running state of a row's exact prefix: its IEEE kind and sign, and the exact sum while it is finite. */
typedef struct {
    int kind, neg;
    dyad s;
} prefix;

static int prefix_add(prefix *p, const value *v) {
    if (p->kind == VALUE_NAN) return 0;
    if (v->kind == VALUE_NAN || (v->kind == VALUE_INFINITE && p->kind == VALUE_INFINITE && v->neg != p->neg)) {
        p->kind = VALUE_NAN;
        return 0;
    }
    if (v->kind == VALUE_INFINITE) {
        p->kind = VALUE_INFINITE;
        p->neg = v->neg;
        return 0;
    }
    return p->kind == VALUE_FINITE ? dyad_add_exact(&p->s, &p->s, &v->v) : 0;
}

/* The reference of rows r0 .. r1 - 1: every prefix of each row of n elements (pf's format, read at x) exact and
   encoded in pf_out by rnd and ovf, with its exact entry. An exact zero is +0 (-0 rounding toward -inf), the
   reduction rule. EXACTREF_INT_OVERFLOW (an integer prefix outside its format with ovf "error") leaves the
   element's position in *bad and its exact value in bad_value. */
int running_reference_run(unsigned char *enc, unsigned char *fl, unsigned char *mid, const partfmt *px, const unsigned char *x, int x_big,
                          size_t r0, size_t r1, size_t n, const partfmt *pf_out, int rnd, int ovf, size_t *bad, bigint *bad_value) {
    size_t itemsize = part_size(pf_out);
    prefix p;
    value v;
    bigint bits, zero, whole;
    entry e;
    dyad_init(&p.s);
    dyad_init(&v.v);
    big_init(&bits);
    big_init(&zero);
    big_init(&whole);
    int rc = 0;
    for (size_t r = r0; !rc && r < r1; r++) {
        p.kind = VALUE_FINITE;
        p.neg = 0;
        if ((rc = dyad_set_si(&p.s, 0, 0))) break;
        for (size_t j = 0; !rc && j < n; j++) {
            size_t at = (r - r0) * n + j;
            if ((rc = part_read(&v, px, x, r * n + j, x_big)) || (rc = prefix_add(&p, &v))) break;
            if (pf_out->is_int) {
                int fits;
                if ((rc = p.s.e >= 0 ? big_shl(&whole, &p.s.m, p.s.e) : big_shr(&whole, &p.s.m, -p.s.e, 0)) ||
                    (rc = intfmt_encode(&bits, &fits, &whole, pf_out->itemsize, pf_out->is_signed, ovf)))
                    break;
                if (!fits) {
                    *bad = r * n + j;
                    if (!(rc = big_copy(bad_value, &whole))) rc = EXACTREF_INT_OVERFLOW;
                    break;
                }
                int neg = whole.n && whole.neg;
                whole.neg = 0;
                rc = entry_value(&e, VALUE_FINITE, neg, &whole, 0);
            } else if (p.kind != VALUE_FINITE) {
                if (!(rc = floatfmt_encode(&bits, &pf_out->f, p.kind, p.neg, &zero, 0, rnd, ovf))) rc = entry_value(&e, p.kind, p.neg, &zero, 0);
            } else {
                int neg = p.s.m.n ? p.s.m.neg : rnd == ROUND_TOWARD_NEGATIVE;
                bigint mag = big_magnitude(&p.s.m);
                if (!(rc = floatfmt_encode(&bits, &pf_out->f, VALUE_FINITE, neg, &mag, p.s.e, rnd, ovf))) rc = entry_value(&e, VALUE_FINITE, neg, &mag, p.s.e);
            }
            if (rc) break;
            bytes_store(enc + at * itemsize, itemsize, &bits);
            fl[at] = e.flag;
            memcpy(mid + at * ENTRY_WIDTH, e.mid, ENTRY_WIDTH);
        }
    }
    dyad_free(&p.s);
    dyad_free(&v.v);
    big_free(&bits);
    big_free(&zero);
    big_free(&whole);
    return rc;
}

/* r = half a unit in the last place of the compute format at the magnitude mag: 2**(max(top bit, emin) - p). */
static int half_ulp(dyad *r, const dyad *mag, const floatfmt *compute) {
    int64_t top = dyad_sign(mag) ? top_bit(mag) : compute->emin;
    if (top < compute->emin) top = compute->emin;
    return dyad_set_si(r, 1, top - compute->man_bits - 1);
}

/* The bounds of rows r0 .. r1 - 1 (proofs/cumulative_sum.md): per prefix the tolerance (8 bytes), the lowest and
   highest finite output and the flags, against the reference in refs. normal: additions in index order, each
   rounded in the compute format; else any order of each prefix's additions. rx holds the elements' radii (f64) or
   is NULL, mx their marks or NULL; held is whether the compute format holds every input value. */
int running_bounds_run(unsigned char *t, unsigned char *lo_out, unsigned char *hi_out, unsigned char *fl, const partfmt *px, const unsigned char *x,
                       int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t r0, size_t r1, size_t n,
                       const floatfmt *compute, int flush, int normal, int held, const floatfmt *f, const floatfmt *f64, int rnd, int ovf,
                       const unsigned char *refs, int64_t w) {
    size_t itemsize = (size_t)(1 + f->exp_bits + f->man_bits) / 8;
    prefix p;
    value v, rad;
    dyad E, mass, R, a, b, c, lo, hi, theta, largest, tiny, tiny_read, u; /* tiny_read: the elements' read threshold */
    dyad *all[] = {&E, &mass, &R, &a, &b, &c, &lo, &hi, &theta, &largest, &tiny, &tiny_read, &u};
    const int64_t emin_x = part_flush_emin(px, compute->emin);
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    bigint ref, tol, low, high;
    big_init(&ref);
    big_init(&tol);
    big_init(&low);
    big_init(&high);
    dyad_init(&p.s);
    dyad_init(&v.v);
    dyad_init(&rad.v);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    int64_t pbits = compute->man_bits + 1;
    int rc = floatfmt_threshold(&theta, &largest, compute);
    if (!rc) rc = dyad_set_si(&tiny, 1, compute->emin);
    if (!rc) rc = dyad_set_si(&tiny_read, 1, emin_x);
    if (!rc) rc = dyad_set_si(&u, 1, -pbits);
    for (size_t r = r0; !rc && r < r1; r++) {
        int dead = 0; /* from here on nothing bounds the row's prefixes */
        p.kind = VALUE_FINITE;
        p.neg = 0;
        if ((rc = dyad_set_si(&p.s, 0, 0)) || (rc = dyad_set_si(&E, 0, 0)) || (rc = dyad_set_si(&mass, 0, 0)) || (rc = dyad_set_si(&R, 0, 0))) break;
        for (size_t j = 0; !rc && j < n; j++) {
            size_t at = (r - r0) * n + j, in = r * n + j;
            int found = 0;
            if ((rc = part_read(&v, px, x, in, x_big)) || (rc = bytes_load(&ref, refs + at * itemsize, itemsize, 0))) break;
            rad.kind = VALUE_FINITE;
            rad.neg = 0;
            if ((rc = dyad_set_si(&rad.v, 0, 0))) break;
            if (rx && ((rc = part_read(&rad, &f64p, rx, in, rx_big)) || (rc = part_radius(&rad, &v, flush ? &emin_x : NULL)))) break;
            if ((mx && mx[in]) || rad.kind != VALUE_FINITE) dead = 1;
            if ((rc = prefix_add(&p, &v))) break;
            if (dead) {
                rc = final_bounds(&tol, &low, &high, &found, f, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
            } else if (p.kind != VALUE_FINITE) {
                /* an infinity or NaN among the terms: every implementation's prefix is the reference's */
                rc = final_bounds(&tol, &low, &high, &found, f, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, p.kind == VALUE_NAN ? FLAG_NAN : p.neg ? FLAG_MINUS_INF : FLAG_PLUS_INF);
            } else {
                /* the term: its magnitude into the mass, its radius into R, and its own rounding where the compute format
                   does not hold the inputs' */
                if ((rc = dyad_abs(&a, &v.v)) || (rc = dyad_add(&a, &a, &rad.v, w, 1)) || (rc = dyad_add(&mass, &mass, &a, w, 1)) ||
                    (rc = dyad_add(&R, &R, &rad.v, w, 1)))
                    break;
                /* an element the compute format does not hold may overflow when it is rounded to it */
                int over = !held && dyad_cmp(&a, &theta) >= 0;
                if (!over) {
                    if (!held && !(rc = half_ulp(&b, &a, compute))) rc = dyad_add(&E, &E, &b, w, 1);
                    if (rc) break;
                    if (flush && dyad_sign(&a)) {
                        /* an element below its read threshold may be read as zero, or rounded to one */
                        if ((rc = dyad_abs(&b, &v.v)) || (rc = sub_dir(&b, &b, &rad.v, w, 0))) break;
                        if (dyad_cmp(&b, &tiny_read) < 0 && (rc = dyad_add(&E, &E, &a, w, 1))) break;
                    }
                    /* M: the largest magnitude the addition's exact result can have */
                    if ((rc = dyad_abs(&a, &p.s)) || (rc = dyad_add(&a, &a, &E, w, 1)) || (rc = dyad_add(&a, &a, &R, w, 1))) break;
                    if (j > 0 || !held) {
                        /* one rounding of the running sum (the first addition, to zero, is exact) */
                        if ((rc = half_ulp(&b, &a, compute)) || (rc = dyad_add(&E, &E, &b, w, 1)) || (rc = dyad_add(&a, &a, &b, w, 1))) break;
                    }
                    over = dyad_cmp(&a, &theta) >= 0;
                }
                if (over) {
                    dead = 1; /* the running sum may overflow, and what follows it is no longer bounded */
                    rc = final_bounds(&tol, &low, &high, &found, f, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
                } else {
                    const dyad *err = &E;
                    int none = 0;
                    if (flush) {
                        /* a running sum below the smallest normal value may be given as zero */
                        if ((rc = dyad_abs(&b, &p.s)) || (rc = sub_dir(&b, &b, &E, w, 0)) || (rc = sub_dir(&b, &b, &R, w, 0))) break;
                        if (dyad_cmp(&b, &tiny) < 0 && (rc = dyad_add(&E, &E, &tiny, w, 1))) break;
                    }
                    if (!normal) {
                        /* any order: gamma(D) mass with D roundings on a term's path (foundations.md, Lemma 2) */
                        int64_t D = (int64_t)j + (held ? 0 : 1);
                        if (D >= (INT64_C(1) << (pbits < 62 ? pbits : 62))) {
                            none = 1;
                        } else if (D > 0) {
                            /* gamma = D u / (1 - D u), rounded up */
                            if ((rc = dyad_set_si(&b, D, -pbits)) || (rc = dyad_set_si(&c, 1, 0)) || (rc = sub_dir(&c, &c, &b, w, 0)) ||
                                (rc = dyad_div(&b, &b, &c, w, 1)) || (rc = dyad_mul(&c, &b, &mass, w, 1)))
                                break;
                            if (flush || !held) {
                                /* Lemma 2's absolute term times (1 + gamma): (2 D + 1) 2**emin with flush, else D 2**(emin - p)
                                   for the elements rounded to a subnormal value */
                                dyad k;
                                dyad_init(&k);
                                if (!(rc = dyad_set_si(&k, 1, 0)) && !(rc = dyad_add(&b, &b, &k, w, 1)) &&
                                    !(rc = flush ? dyad_set_si(&k, 2 * D + 1, compute->emin) : dyad_set_si(&k, D, compute->emin - pbits)) &&
                                    !(rc = dyad_mul(&b, &b, &k, w, 1)))
                                    rc = dyad_add(&c, &c, &b, w, 1);
                                dyad_free(&k);
                                if (rc) break;
                            }
                            if (dyad_cmp(&c, &E) > 0) err = &c;
                        }
                    }
                    if (none) {
                        rc = final_bounds(&tol, &low, &high, &found, f, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
                    } else if (!(rc = dyad_add(&b, err, &R, w, 1)) && !(rc = sub_dir(&lo, &p.s, &b, w, 0)) && !(rc = dyad_add(&hi, &p.s, &b, w, 1))) {
                        /* any order: a prefix whose bound reaches the compute format's threshold may be that side's
                           infinity (foundations.md, Lemma A); index order's own case is the one above */
                        int sides = 0;
                        if (!normal) {
                            dyad up = lo; /* a read-only view of -lo */
                            up.m.neg = !up.m.neg && up.m.n;
                            sides = (dyad_cmp(&hi, &theta) >= 0 ? FLAG_PLUS_INF : 0) | (dyad_cmp(&up, &theta) >= 0 ? FLAG_MINUS_INF : 0);
                        }
                        rc = final_bounds(&tol, &low, &high, &found, f, f64, rnd, ovf, flush, compute->emin, &lo, &hi, &ref, w, sides);
                    }
                }
            }
            if (rc) break;
            bytes_store(t + at * 8, 8, &tol);
            bytes_store(lo_out + at * itemsize, itemsize, &low);
            bytes_store(hi_out + at * itemsize, itemsize, &high);
            fl[at] = (unsigned char)found;
        }
    }
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_free(all[i]);
    big_free(&ref);
    big_free(&tol);
    big_free(&low);
    big_free(&high);
    dyad_free(&p.s);
    dyad_free(&v.v);
    dyad_free(&rad.v);
    return rc;
}

/* The normal answer of rows r0 .. r1 - 1: each row added in index order in the compute format, starting from +0,
   each addition rounded to nearest even (flush as the option sets), and every running sum rounded to f. */
int running_normal_run(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, size_t r0, size_t r1, size_t n,
                       const floatfmt *compute, int flush, const floatfmt *f, int rnd, int ovf) {
    size_t itemsize = (size_t)(1 + f->exp_bits + f->man_bits) / 8;
    femu emu;
    fvalue acc, term;
    value v;
    bigint bits, sig;
    dyad_init(&v.v);
    big_init(&bits);
    big_init(&sig);
    int rc = femu_set(&emu, compute, ROUND_NEAREST_EVEN, flush);
    const int64_t emin_x = part_flush_emin(px, compute->emin), emin_out = flush_emin(f, compute->emin); /* the read and output thresholds */
    for (size_t r = r0; !rc && r < r1; r++) {
        acc.kind = VALUE_FINITE;
        acc.neg = 0;
        acc.sig = 0;
        acc.e = 0;
        for (size_t j = 0; !rc && j < n; j++) {
            if ((rc = part_read(&v, px, x, r * n + j, x_big))) break;
            femu_read(&term, &emu, v.kind, v.neg, v.v.m.n ? v.v.m.w[0] : 0, v.v.e, emin_x);
            /* an element the compute format does not hold is rounded to it first */
            if (term.kind == VALUE_FINITE && term.sig) femu_round(&term, &emu, term.neg, 0, term.sig, term.e, 0);
            femu_add(&acc, &emu, &acc, &term);
            fvalue stored = acc; /* R3: the last rounding flushes a value below the output's threshold */
            femu_flush(&stored, &emu, emin_out);
            if ((rc = big_set_word(&sig, stored.sig, 0)) || (rc = floatfmt_encode(&bits, f, stored.kind, stored.neg, &sig, stored.e, rnd, ovf))) break;
            bytes_store(enc + ((r - r0) * n + j) * itemsize, itemsize, &bits);
        }
    }
    dyad_free(&v.v);
    big_free(&bits);
    big_free(&sig);
    return rc;
}
