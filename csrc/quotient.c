/* divide's reference, bounds and normal answer (internal; proofs/divide.md). For real and integer
   operands each element is the exact fraction x / y, so its rounding is decided by integers, and
   its model has one rounding before the output's (foundations.md, Lemma V). For complex operands
   each part is an exact fraction too, the special values are those of Smith's formulas by IEEE 754's
   rules on exact values, and the model is Smith's method, bounded by Lemma Sq. */
#include <stdlib.h>

#include "exactref.h"

/* num / den = |x| / |y| for dyadic x and y != 0. */
static int dyad_fraction(bigint *num, bigint *den, const dyad *x, const dyad *y) {
    bigint a = big_magnitude(&x->m), b = big_magnitude(&y->m);
    int64_t d = x->e - y->e;
    int rc;
    if (d >= 0) return (rc = big_shl(num, &a, d)) ? rc : big_copy(den, &b);
    return (rc = big_copy(num, &a)) ? rc : big_shl(den, &b, -d);
}

/* The exact quotient x / y by IEEE 754's rules: its kind and sign, and a finite one's magnitude
   num / den (num = 0 for a zero, whose sign is the product of the operands'). */
int exact_quotient(int *kind, int *neg, bigint *num, bigint *den, const value *x, const value *y) {
    int rc = big_set_word(num, 0, 0);
    if (!rc) rc = big_set_word(den, 1, 0);
    if (rc) return rc;
    *neg = x->neg != y->neg;
    *kind = VALUE_FINITE;
    int x_zero = x->kind == VALUE_FINITE && !x->v.m.n, y_zero = y->kind == VALUE_FINITE && !y->v.m.n;
    if (x->kind == VALUE_NAN || y->kind == VALUE_NAN || (x->kind == VALUE_INFINITE && y->kind == VALUE_INFINITE) || (x_zero && y_zero)) {
        *kind = VALUE_NAN;
        *neg = 0;
        return 0;
    }
    if (x->kind == VALUE_INFINITE || y_zero) {
        *kind = VALUE_INFINITE;
        return 0;
    }
    if (y->kind == VALUE_INFINITE || x_zero) return 0; /* a zero of the product's sign */
    return dyad_fraction(num, den, &x->v, &y->v);
}

/* bits = the encoding in f of a value of the given kind and sign, a finite one num / den in magnitude. */
int encode_quotient(bigint *bits, const floatfmt *f, int kind, int neg, const bigint *num, const bigint *den, int rnd, int ovf) {
    if (kind == VALUE_FINITE) return floatfmt_encode_ratio(bits, f, neg, num, den, rnd, ovf);
    bigint zero;
    big_init(&zero);
    return floatfmt_encode(bits, f, kind, neg, &zero, 0, rnd, ovf);
}

/* x = the value f's encoding bits holds, as part_read gives a part. */
int quotient_decode_value(value *x, const floatfmt *f, const bigint *bits) {
    int rc = floatfmt_decode(&x->kind, &x->neg, &x->v.m, &x->v.e, f, bits);
    if (!rc) {
        x->v.m.neg = x->neg && x->v.m.n;
        if (!x->v.m.n) x->v.e = 0;
    }
    return rc;
}

/* The reference of elements i0 .. i1 - 1: the encodings (size bytes each, little-endian) and the
   exact entries' flags and midpoints. */
int quotient_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *px, const unsigned char *x, int x_big,
                       const partfmt *py, const unsigned char *y, int y_big, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd,
                       int ovf) {
    value vx, vy;
    bigint num, den, bits, zero;
    dyad_init(&vx.v);
    dyad_init(&vy.v);
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    big_init(&zero);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        int kind, neg;
        entry e;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = part_read(&vy, py, y, i, y_big)) || (rc = exact_quotient(&kind, &neg, &num, &den, &vx, &vy)) ||
            (rc = encode_quotient(&bits, out, kind, neg, &num, &den, rnd, ovf)))
            break;
        rc = kind == VALUE_FINITE ? entry_ratio(&e, neg, &num, &den) : entry_value(&e, kind, neg, &zero, 0);
        if (rc) break;
        size_t k = i - i0;
        bytes_store(enc + k * size, size, &bits);
        flags[k] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[k * ENTRY_WIDTH + b] = e.mid[b];
    }
    dyad_free(&vx.v);
    dyad_free(&vy.v);
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    big_free(&zero);
    return rc;
}

/* An operand's readings in the model (proofs/divide.md, A real quotient): as given; an integer
   converted to the format held, to nearest even; and with flush a value below its read threshold
   2**emin (part_flush_emin) read as a zero of its sign. *count of them in v. */
int quotient_operand_readings(value *v, int *count, const value *x, const floatfmt *held, int64_t emin, int flush) {
    bigint bits;
    big_init(&bits);
    int n = 0, rc = dyad_copy(&v[0].v, &x->v);
    v[0].kind = x->kind;
    v[0].neg = x->neg;
    n = 1;
    if (!rc && held && x->kind == VALUE_FINITE && x->v.m.n) {
        if (!(rc = encode_dyad(&bits, held, &x->v, ROUND_NEAREST_EVEN, OVERFLOW_NAN)) && !(rc = quotient_decode_value(&v[n], held, &bits)) &&
            (v[n].kind != VALUE_FINITE || dyad_cmp(&v[n].v, &x->v)))
            n++;
    }
    for (int k = 0, m = n; !rc && flush && k < m; k++) {
        if (v[k].kind != VALUE_FINITE || !v[k].v.m.n || top_bit(&v[k].v) >= emin) continue;
        v[n].kind = VALUE_FINITE;
        v[n].neg = v[k].neg;
        rc = dyad_set_si(&v[n].v, 0, 0);
        n++;
        break; /* one zero of the operand's sign */
    }
    *count = n;
    big_free(&bits);
    return rc;
}

int quotient_add_candidate(candidates *c, int kind, int neg, const bigint *num, const bigint *den) {
    if (c->n >= QUOTIENT_CANDIDATES) return EXACTREF_INTERNAL;
    c->kinds[c->n] = kind;
    c->negs[c->n] = neg;
    int rc = big_copy(&c->nums[c->n], num);
    if (!rc) rc = big_copy(&c->dens[c->n], den);
    c->n++;
    return rc;
}

/* The quotient num / den (a finite, nonzero one) as the compute format rounds it to nearest, with
   either tie rule, and with flush a zero where the quotient is below the smallest normal number. */
int quotient_add_rounded(candidates *c, const floatfmt *compute, int neg, const bigint *num, const bigint *den, int flush) {
    static const int ties[2] = {ROUND_NEAREST_EVEN, ROUND_NEAREST_AWAY};
    bigint bits, n, d;
    value v;
    big_init(&bits);
    big_init(&n);
    big_init(&d);
    dyad_init(&v.v);
    int rc = 0;
    for (int t = 0; !rc && t < 2; t++) {
        if ((rc = floatfmt_encode_ratio(&bits, compute, neg, num, den, ties[t], OVERFLOW_NAN)) || (rc = quotient_decode_value(&v, compute, &bits))) break;
        if (v.kind != VALUE_FINITE || !v.v.m.n) {
            if (!(rc = big_set_word(&n, 0, 0)) && !(rc = big_set_word(&d, 1, 0))) rc = quotient_add_candidate(c, v.kind, v.neg, &n, &d);
            continue;
        }
        bigint mag = big_magnitude(&v.v.m);
        if (!(rc = big_shl(&n, &mag, v.v.e > 0 ? v.v.e : 0)) && !(rc = big_set_word(&d, 1, 0)) && !(rc = big_shl(&d, &d, v.v.e < 0 ? -v.v.e : 0)))
            rc = quotient_add_candidate(c, VALUE_FINITE, v.neg, &n, &d);
    }
    if (!rc && flush) {
        /* below the smallest normal number: num 2**-emin < den. A flush tested before the rounding or after it makes
           such a value zero, and no other (a rounded subnormal value is below it too). */
        if (!(rc = big_shl(&n, num, compute->emin < 0 ? -compute->emin : 0)) && !(rc = big_shl(&d, den, compute->emin > 0 ? compute->emin : 0)) &&
            big_cmp_mag(&n, &d) < 0 && !(rc = big_set_word(&n, 0, 0)) && !(rc = big_set_word(&d, 1, 0)))
            rc = quotient_add_candidate(c, VALUE_FINITE, neg, &n, &d);
    }
    big_free(&bits);
    big_free(&n);
    big_free(&d);
    dyad_free(&v.v);
    return rc;
}

/* [lo, hi] = [x - r, x + r], exactly. */
static int around_value(ivl *b, const dyad *x, const dyad *r) {
    dyad minus;
    dyad_init(&minus);
    int rc = dyad_neg(&minus, r);
    if (!rc) rc = dyad_add_exact(&b->lo, x, &minus);
    if (!rc) rc = dyad_add_exact(&b->hi, x, r);
    dyad_free(&minus);
    return rc;
}

/* The bounds of an element whose operands may be anywhere within their radii (proofs/divide.md,
   Uncertain operands): the quotient's range from the intervals' ends, widened by the rounding to
   the compute format; *none where the divisor's interval holds 0 or a value may overflow there. */
static int uncertain_range(ivl *q, int *none, const value *x, const value *rx, const value *y, const value *ry, const round_bound *held,
                           const round_bound *compute, int64_t w) {
    ivl xi, yi, t;
    ivl_init(&xi);
    ivl_init(&yi);
    ivl_init(&t);
    int unb = 0, rc = around_value(&xi, &x->v, &rx->v);
    if (!rc) rc = around_value(&yi, &y->v, &ry->v);
    if (!rc && held) {
        /* integer operands pass through the conversion's rounding first */
        if (!(rc = lean_ivl(&xi, held, w, &unb))) rc = lean_ivl(&yi, held, w, &unb);
    }
    *none = unb || (dyad_sign(&yi.lo) <= 0 && dyad_sign(&yi.hi) >= 0);
    if (!rc && !*none) {
        if (dyad_sign(&yi.hi) < 0) {
            /* x / y = (-x) / (-y): the divisor's interval made positive */
            if (!(rc = dyad_neg(&t.lo, &xi.hi)) && !(rc = dyad_neg(&t.hi, &xi.lo)) && !(rc = ivl_copy(&xi, &t)) && !(rc = dyad_neg(&t.lo, &yi.hi)) &&
                !(rc = dyad_neg(&t.hi, &yi.lo)))
                rc = ivl_copy(&yi, &t);
        }
        if (!rc) rc = ivl_div(q, &xi, &yi, w);
        if (!rc) rc = lean_ivl(q, compute, w, &unb);
        *none = unb;
    }
    ivl_free(&xi);
    ivl_free(&yi);
    ivl_free(&t);
    return rc;
}

/* v[*count] = a value of the given kind and sign (finite: m), *count advanced. */
static int add_reading(value *v, int *count, int kind, int neg, int64_t m) {
    value *t = &v[(*count)++];
    t->kind = kind;
    t->neg = neg;
    return dyad_set_si(&t->v, m, 0);
}

/* The infinities an operand's marks (infinities only) add to its readings. */
static int mark_readings(value *v, int *count, int marks) {
    int rc = 0;
    if (marks & FLAG_PLUS_INF) rc = add_reading(v, count, VALUE_INFINITE, 0, 0);
    if (!rc && (marks & FLAG_MINUS_INF)) rc = add_reading(v, count, VALUE_INFINITE, 1, 0);
    return rc;
}

/* The readings of an operand x within its radius r where the other operand is exactly 0, an infinity, or NaN
   (proofs/divide.md, Uncertain operands): such a quotient depends on x's sign and on whether x is 0 or an infinity
   only, so one value stands for each class: 1 where the box [x - r, x + r] reaches above 0, -1 below 0, zeros of
   both signs where it holds 0 (its radius covers a flushed read), and with held (an integer converted first) the
   infinities of the signs whose values the conversion may overflow. */
static int sign_readings(value *v, int *count, const value *x, const value *r, const round_bound *held, int64_t w) {
    ivl b;
    ivl_init(&b);
    int n = 0, unb = 0, rc = around_value(&b, &x->v, &r->v);
    int above = !rc && dyad_sign(&b.hi) > 0, below = !rc && dyad_sign(&b.lo) < 0, zero = !rc && !(dyad_sign(&b.lo) > 0) && !(dyad_sign(&b.hi) < 0);
    if (!rc && held) rc = lean_ivl(&b, held, w, &unb);
    if (!rc && above) rc = add_reading(v, &n, VALUE_FINITE, 0, 1);
    if (!rc && below) rc = add_reading(v, &n, VALUE_FINITE, 1, -1);
    if (!rc && zero && !(rc = add_reading(v, &n, VALUE_FINITE, 0, 0))) rc = add_reading(v, &n, VALUE_FINITE, 1, 0);
    if (!rc && unb && above) rc = add_reading(v, &n, VALUE_INFINITE, 0, 0);
    if (!rc && unb && below) rc = add_reading(v, &n, VALUE_INFINITE, 1, 0);
    *count = n;
    ivl_free(&b);
    return rc;
}

/* The special values a quotient gives where an operand may also be stored as an infinity (its marks, inf_x and
   inf_y, are infinities only) beside its finite value, the other operand's value being x or y: an infinity over a
   finite y (or a zero) is an infinity of the signs' product, over an infinity or NaN it is NaN; a finite x over an
   infinity is a zero (*zero), and an infinity or NaN over one NaN. The flags. */
static int infinite_marks(int inf_x, int inf_y, const value *x, const value *y, int *zero) {
    int flags = 0;
    if (inf_x && y->kind != VALUE_FINITE) flags |= FLAG_NAN;
    else if (inf_x) flags |= ((inf_x & FLAG_PLUS_INF) ? (y->neg ? FLAG_MINUS_INF : FLAG_PLUS_INF) : 0) |
                             ((inf_x & FLAG_MINUS_INF) ? (y->neg ? FLAG_PLUS_INF : FLAG_MINUS_INF) : 0);
    if (inf_y && x->kind != VALUE_FINITE) flags |= FLAG_NAN;
    if (inf_x && inf_y) flags |= FLAG_NAN;
    *zero = inf_y && x->kind == VALUE_FINITE;
    return flags;
}

/* The bounds of elements i0 .. i1 - 1 (proofs/divide.md, The model): per element the tolerance
   (f64's encoding, 8 bytes), the lowest and highest finite output (size bytes each) and the flags.
   rx and ry are the operands' radii (f64 parts) or NULL for an exact operand, mx and my their
   marks (a byte each) or NULL; held is the format an integer operand is converted to first, or
   NULL; refs holds the reference's encodings. */
int quotient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px, const unsigned char *x,
                    int x_big, const partfmt *py, const unsigned char *y, int y_big, const unsigned char *rx, int rx_big, const unsigned char *ry,
                    int ry_big, const unsigned char *mx, const unsigned char *my, size_t i0, size_t i1, const floatfmt *compute,
                    const floatfmt *held, int flush, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                    const unsigned char *refs, int64_t w,
                    const int64_t *read_emin) {
    /* the read thresholds: the caller's (operands promoted from narrower formats), or the operands' formats' */
    const int64_t emin_x = read_emin ? read_emin[0] : part_flush_emin(px, compute->emin), emin_y = read_emin ? read_emin[1] : part_flush_emin(py, compute->emin);
    /* readings: at most 6 of an uncertain operand's signs (sign_readings) and 2 of its marks */
    value vx, vy, radx, rady, readx[8], ready[8], ref_value;
    value *vals[] = {&vx, &vy, &radx, &rady, &ref_value};
    for (size_t k = 0; k < sizeof vals / sizeof *vals; k++) dyad_init(&vals[k]->v);
    for (int k = 0; k < 8; k++) {
        dyad_init(&readx[k].v);
        dyad_init(&ready[k].v);
    }
    bigint num, den, ref, tol, low, high, zero_ref;
    bigint *bigs[] = {&num, &den, &ref, &tol, &low, &high, &zero_ref};
    for (size_t k = 0; k < sizeof bigs / sizeof *bigs; k++) big_init(bigs[k]);
    candidates *c = malloc(sizeof *c);
    if (!c) return EXACTREF_NOMEM;
    for (int k = 0; k < QUOTIENT_CANDIDATES; k++) {
        big_init(&c->nums[k]);
        big_init(&c->dens[k]);
    }
    ivl q;
    ivl_init(&q);
    round_bound cb, hb;
    lean_init(&cb);
    lean_init(&hb);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    round_to rt;
    rt.active = 1;
    rt.rnd = ROUND_NEAREST_EVEN;
    rt.flush = 0;
    rt.ulps_num = 1;
    rt.ulps_den = 2;
    rt.f = *compute;
    int rc = lean_of(&cb, &rt, flush);
    if (!rc && held) {
        rt.f = *held;
        rc = lean_of(&hb, &rt, 0);
    }
    if (!rc) rc = floatfmt_special(&zero_ref, out, ENCODING_ZERO, 0);
    const floatfmt *held_x = px->is_int ? held : NULL, *held_y = py->is_int ? held : NULL;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t k = i - i0;
        int found = 0;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = part_read(&vy, py, y, i, y_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = quotient_decode_value(&ref_value, out, &ref)))
            break;
        /* an operand with a finite value whose marks are infinities only (an integer converted past the format's range)
           is its finite values or those infinities: the quotient's own special values beside the finite bounds */
        const int infinities = FLAG_PLUS_INF | FLAG_MINUS_INF;
        int inf_x = mx && vx.kind == VALUE_FINITE && !(mx[i] & ~infinities) ? mx[i] : 0;
        int inf_y = my && vy.kind == VALUE_FINITE && !(my[i] & ~infinities) ? my[i] : 0;
        int marked = (mx && mx[i] && !inf_x) || (my && my[i] && !inf_y), zero_too = 0;
        int specials = infinite_marks(inf_x, inf_y, &vx, &vy, &zero_too);
        /* an operand stored as NaN whose marks allow NaN alone (no infinity, no value at all): the quotient is NaN
           alone; a mark of NaN on a finite stored value (sqrt over a box reaching below 0) leaves its finite values */
        const int nan_mark = FLAG_PLUS_INF | FLAG_MINUS_INF | FLAG_ANY;
        int nan_only = (mx && mx[i] && !(mx[i] & nan_mark) && vx.kind == VALUE_NAN) || (my && my[i] && !(my[i] & nan_mark) && vy.kind == VALUE_NAN);
        radx.kind = rady.kind = VALUE_FINITE;
        radx.neg = rady.neg = 0;
        if ((rc = dyad_set_si(&radx.v, 0, 0)) || (rc = dyad_set_si(&rady.v, 0, 0))) break;
        if (rx && ((rc = part_read(&radx, &f64p, rx, i, rx_big)) || (rc = part_radius(&radx, &vx, flush ? &emin_x : NULL)))) break;
        if (ry && ((rc = part_read(&rady, &f64p, ry, i, ry_big)) || (rc = part_radius(&rady, &vy, flush ? &emin_y : NULL)))) break;
        int unbounded = marked || radx.kind != VALUE_FINITE || rady.kind != VALUE_FINITE;
        int uncertain = !unbounded && (radx.v.m.n || rady.v.m.n);
        /* one operand exactly 0, an infinity, or NaN and the other finite within its radius: the quotient is a zero, an
           infinity, or NaN by the uncertain operand's sign alone */
        int special_x = vx.kind != VALUE_FINITE || !vx.v.m.n, special_y = vy.kind != VALUE_FINITE || !vy.v.m.n;
        int one_sided = uncertain && ((!radx.v.m.n && special_x && vy.kind == VALUE_FINITE) || (!rady.v.m.n && special_y && vx.kind == VALUE_FINITE));
        if (nan_only) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_NAN);
        } else if (unbounded || (uncertain && !one_sided && (vx.kind != VALUE_FINITE || vy.kind != VALUE_FINITE))) {
            /* a stored value that may be anything, or not finite: a division can make it finite again, so no bound */
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (uncertain && !one_sided) {
            int none;
            if ((rc = uncertain_range(&q, &none, &vx, &radx, &vy, &rady, held_x || held_y ? &hb : NULL, &cb, w))) break;
            /* the divisor's interval is of vy's sign where it gives bounds; a zero quotient widens the range to 0 */
            if (!none && zero_too && dyad_sign(&q.lo) > 0) rc = dyad_set_si(&q.lo, 0, 0);
            if (!rc && !none && zero_too && dyad_sign(&q.hi) < 0) rc = dyad_set_si(&q.hi, 0, 0);
            if (rc) break;
            rc = none ? final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY)
                      : final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &q.lo, &q.hi, &ref, w, specials);
        } else {
            int nx, ny;
            c->n = 0;
            if (one_sided) {
                /* each operand's readings and its marks' infinities, which take the place of infinite_marks's values */
                rc = radx.v.m.n ? sign_readings(readx, &nx, &vx, &radx, held_x ? &hb : NULL, w)
                                : quotient_operand_readings(readx, &nx, &vx, held_x, emin_x, flush);
                if (!rc)
                    rc = rady.v.m.n ? sign_readings(ready, &ny, &vy, &rady, held_y ? &hb : NULL, w)
                                    : quotient_operand_readings(ready, &ny, &vy, held_y, emin_y, flush);
                if (!rc && !(rc = mark_readings(readx, &nx, inf_x))) rc = mark_readings(ready, &ny, inf_y);
                zero_too = specials = 0;
            } else {
                rc = quotient_operand_readings(readx, &nx, &vx, held_x, emin_x, flush);
                if (!rc) rc = quotient_operand_readings(ready, &ny, &vy, held_y, emin_y, flush);
            }
            if (rc) break;
            for (int a = 0; !rc && a < nx; a++) {
                for (int b = 0; !rc && b < ny; b++) {
                    int kind, neg;
                    if ((rc = exact_quotient(&kind, &neg, &num, &den, &readx[a], &ready[b])) || (rc = quotient_add_candidate(c, kind, neg, &num, &den))) break;
                    if (kind == VALUE_FINITE && num.n) rc = quotient_add_rounded(c, compute, neg, &num, &den, flush);
                }
            }
            if (!rc && zero_too && !(rc = big_set_word(&num, 0, 0)) && !(rc = big_set_word(&den, 1, 0)))
                rc = quotient_add_candidate(c, VALUE_FINITE, 0, &num, &den); /* a finite x over an infinite y */
            if (rc) break;
            int finite_ref = ref_value.kind == VALUE_FINITE;
            rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, c->n, c->kinds, c->negs, c->nums, c->dens, finite_ref ? &ref : &zero_ref);
            if (!rc && !finite_ref) {
                /* no distance to bound: a NaN tolerance, and the reference's own value among the outputs */
                found |= ref_value.kind == VALUE_NAN ? FLAG_NAN : ref_value.neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                rc = floatfmt_special(&tol, f64, ENCODING_NAN, 0);
            }
            found |= specials;
        }
        if (rc) break;
        bytes_store(tols + k * 8, 8, &tol);
        bytes_store(lows + k * size, size, &low);
        bytes_store(highs + k * size, size, &high);
        flags[k] = (unsigned char)found;
    }
    for (size_t k = 0; k < sizeof vals / sizeof *vals; k++) dyad_free(&vals[k]->v);
    for (int k = 0; k < 8; k++) {
        dyad_free(&readx[k].v);
        dyad_free(&ready[k].v);
    }
    for (size_t k = 0; k < sizeof bigs / sizeof *bigs; k++) big_free(bigs[k]);
    for (int k = 0; k < QUOTIENT_CANDIDATES; k++) {
        big_free(&c->nums[k]);
        big_free(&c->dens[k]);
    }
    free(c);
    ivl_free(&q);
    lean_free(&cb);
    lean_free(&hb);
    return rc;
}

/* The normal answer of elements i0 .. i1 - 1 (proofs/divide.md, The normal answer): an integer
   operand converted to the format held, the quotient rounded to the compute format to nearest
   even, then to the output; with flush a subnormal operand read as zero and a subnormal quotient
   given as zero. */
int quotient_normal(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big,
                    size_t i0, size_t i1, const floatfmt *compute, const floatfmt *held, int flush, const floatfmt *out, size_t size, int rnd,
                    int ovf) {
    value v[2], q;
    dyad_init(&v[0].v);
    dyad_init(&v[1].v);
    dyad_init(&q.v);
    bigint num, den, bits;
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    const partfmt *pf[2] = {px, py};
    const unsigned char *data[2] = {x, y};
    const int big[2] = {x_big, y_big};
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        for (int s = 0; !rc && s < 2; s++) {
            if ((rc = part_read(&v[s], pf[s], data[s], i, big[s]))) break;
            if (held && pf[s]->is_int && v[s].v.m.n && !(rc = encode_dyad(&bits, held, &v[s].v, ROUND_NEAREST_EVEN, OVERFLOW_NAN)))
                rc = quotient_decode_value(&v[s], held, &bits);
            if (!rc) rc = value_flush(&v[s], flush, part_flush_emin(pf[s], compute->emin));
        }
        int kind, neg;
        if (rc || (rc = exact_quotient(&kind, &neg, &num, &den, &v[0], &v[1])) ||
            (rc = encode_quotient(&bits, compute, kind, neg, &num, &den, ROUND_NEAREST_EVEN, OVERFLOW_NAN)) || (rc = quotient_decode_value(&q, compute, &bits)))
            break;
        if (flush && q.kind == VALUE_FINITE && q.v.m.n) {
            int below; /* R3: the exact quotient is below 2**emin */
            if ((rc = ratio_flush_below(&below, &num, &den, compute->emin)) || (below && (rc = dyad_set_si(&q.v, 0, 0)))) break;
        }
        bigint mag = big_magnitude(&q.v.m);
        /* R3: the last rounding flushes a value below the output's threshold */
        if (flush && q.kind == VALUE_FINITE && mag.n && flush_below(top_bit(&q.v), flush_emin(out, compute->emin))) mag.n = 0;
        if ((rc = floatfmt_encode(&bits, out, q.kind, q.neg, &mag, q.v.e, rnd, ovf))) break;
        bytes_store(enc + (i - i0) * size, size, &bits);
    }
    dyad_free(&v[0].v);
    dyad_free(&v[1].v);
    dyad_free(&q.v);
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    return rc;
}

/* Complex operands. A complex array's parts are read in turn: part 2 i is element i's real part
   and part 2 i + 1 its imaginary part, in the operands, the radii, the marks and every output. */

/* A value of Smith's formulas by IEEE 754's rules on exact values: its kind, its sign (a zero's and
   an infinity's too) and a finite value's fraction. */
typedef struct {
    int kind, neg;
    rat q;
} xval;

/* x = a zero, an infinity or NaN */
static int x_special(xval *x, int kind, int neg) {
    x->kind = kind;
    x->neg = kind == VALUE_NAN ? 0 : neg;
    return rat_set_si(&x->q, 0);
}

static int x_of(xval *x, const value *v) {
    if (v->kind != VALUE_FINITE) return x_special(x, v->kind, v->neg);
    x->kind = VALUE_FINITE;
    x->neg = v->neg;
    return rat_set_dyad(&x->q, &v->v.m, v->v.e);
}

static int x_zero(const xval *x) { return x->kind == VALUE_FINITE && rat_is_zero(&x->q); }

/* r = a + b, a - b, a * b or a / b (op '+', '-', '*', '/') as IEEE 754 defines it for an exact
   result: a sum of zeros of one sign keeps the sign, any other zero sum is +0, and a product's or
   a quotient's sign is the product of the signs. r may be a or b. */
static int x_op(xval *r, int op, const xval *a, const xval *b) {
    int a_inf = a->kind == VALUE_INFINITE, b_inf = b->kind == VALUE_INFINITE, a_zero = x_zero(a), b_zero = x_zero(b);
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN) return x_special(r, VALUE_NAN, 0);
    if (op == '+' || op == '-') {
        int b_neg = b->neg != (op == '-');
        if (a_inf || b_inf) return a_inf && b_inf && a->neg != b_neg ? x_special(r, VALUE_NAN, 0) : x_special(r, VALUE_INFINITE, a_inf ? a->neg : b_neg);
        int zeros_neg = a_zero && b_zero && a->neg && b_neg;
        rat t;
        rat_init(&t);
        int rc = op == '-' ? rat_neg(&t, &b->q) : rat_copy(&t, &b->q);
        if (!rc) rc = rat_add(&r->q, &a->q, &t);
        rat_free(&t);
        r->kind = VALUE_FINITE;
        r->neg = rat_is_zero(&r->q) ? zeros_neg : r->q.num.neg;
        return rc;
    }
    int neg = a->neg != b->neg;
    if (op == '*') {
        if (a_inf || b_inf) return a_zero || b_zero ? x_special(r, VALUE_NAN, 0) : x_special(r, VALUE_INFINITE, neg);
        r->kind = VALUE_FINITE;
        r->neg = neg;
        return rat_mul(&r->q, &a->q, &b->q);
    }
    if ((a_inf && b_inf) || (a_zero && b_zero)) return x_special(r, VALUE_NAN, 0);
    if (a_inf || b_zero) return x_special(r, VALUE_INFINITE, neg);
    if (b_inf) return x_special(r, VALUE_FINITE, neg);
    r->kind = VALUE_FINITE;
    r->neg = neg;
    return rat_div(&r->q, &a->q, &b->q);
}

/* x read in or rounded to the format f to nearest even (overflow gives an infinity, or NaN in a
   format without one); with flush a subnormal value is a zero of its sign. */
static int x_round(xval *x, const floatfmt *f, int flush) {
    if (x->kind != VALUE_FINITE || rat_is_zero(&x->q)) return 0;
    bigint bits, mag = big_magnitude(&x->q.num);
    value v;
    big_init(&bits);
    dyad_init(&v.v);
    int rc = floatfmt_encode_ratio(&bits, f, x->neg, &mag, &x->q.den, ROUND_NEAREST_EVEN, OVERFLOW_NAN);
    if (!rc) rc = quotient_decode_value(&v, f, &bits);
    if (!rc && flush && v.kind == VALUE_FINITE && v.v.m.n) {
        int below; /* R3: the value before the rounding is below 2**emin */
        if (!(rc = ratio_flush_below(&below, &mag, &x->q.den, f->emin)) && below) rc = dyad_set_si(&v.v, 0, 0);
    }
    if (!rc) rc = x_of(x, &v);
    big_free(&bits);
    dyad_free(&v.v);
    return rc;
}

/* r = a op b, then rounded to compute where it is given */
static int x_step(xval *r, int op, const xval *a, const xval *b, const floatfmt *compute, int flush) {
    int rc = x_op(r, op, a, b);
    return rc || !compute ? rc : x_round(r, compute, flush);
}

/* whether |c| >= |d|, false where either is NaN */
static int abs_at_least(const xval *c, const xval *d) {
    if (c->kind == VALUE_NAN || d->kind == VALUE_NAN) return 0;
    if (c->kind == VALUE_INFINITE || d->kind == VALUE_INFINITE) return c->kind == VALUE_INFINITE;
    rat x, y;
    rat_init(&x);
    rat_init(&y);
    int ge = 1;
    if (!rat_copy(&x, &c->q) && !rat_copy(&y, &d->q)) {
        x.num.neg = 0;
        y.num.neg = y.num.n != 0;
        if (!rat_add(&x, &x, &y)) ge = !x.num.neg;
    }
    rat_free(&x);
    rat_free(&y);
    return ge;
}

enum { SM_A, SM_B, SM_C, SM_D, SM_R, SM_DEN, SM_S, SM_T, SM_N, SM_ONE, SM_RE, SM_IM, SM_COUNT };

/* Smith's formulas for (a + b i) / (c + d i) (proofs/divide.md, The reference output): k[SM_RE]
   and k[SM_IM] from the parts z = (a, b, c, d). With compute NULL every step is exact: the
   reference's rule. With compute every step is rounded to it, each product on its own: the normal
   answer, which with flush also reads a part below its read threshold as zero (2**emin[0] for x's
   parts and 2**emin[1] for y's; emin NULL: the compute format's). *zero_rule where y is zero (the
   result is a / |c| + i b / |d|, with |+-0| = +0). */
static int smith_load(xval *k, const value *z, const floatfmt *compute, int flush, const int64_t *emin) {
    int rc = 0;
    for (int s = 0; !rc && s < 4; s++) {
        if (!(rc = x_of(&k[s], &z[s])) && flush && compute && z[s].kind == VALUE_FINITE && z[s].v.m.n &&
            top_bit(&z[s].v) < (emin ? emin[s / 2] : compute->emin))
            rc = rat_set_si(&k[s].q, 0);
    }
    return rc;
}

/* Smith's formulas on the parts already in k[SM_A] .. k[SM_D], which they leave as they are. */
static int smith_run(xval *k, int *zero_rule, const floatfmt *compute, int flush) {
    int rc;
    xval *a = &k[SM_A], *b = &k[SM_B], *R = &k[SM_R], *D = &k[SM_DEN], *S = &k[SM_S], *T = &k[SM_T], *N = &k[SM_N], *one = &k[SM_ONE];
    xval *re = &k[SM_RE], *im = &k[SM_IM];
    *zero_rule = x_zero(&k[SM_C]) && x_zero(&k[SM_D]);
    if (*zero_rule) {
        if ((rc = x_special(T, VALUE_FINITE, 0)) || (rc = x_step(re, '/', a, T, compute, flush))) return rc;
        return x_step(im, '/', b, T, compute, flush);
    }
    int first = abs_at_least(&k[SM_C], &k[SM_D]);
    const xval *p = &k[first ? SM_C : SM_D], *q = &k[first ? SM_D : SM_C];
    one->kind = VALUE_FINITE;
    one->neg = 0;
    if ((rc = rat_set_si(&one->q, 1)) || (rc = x_step(R, '/', q, p, compute, flush)) || (rc = x_step(T, '*', q, R, compute, flush)) ||
        (rc = x_step(D, '+', p, T, compute, flush)) || (rc = x_step(S, '/', one, D, compute, flush)))
        return rc;
    if (first) {
        /* (a + b R) S + i (b - a R) S */
        if ((rc = x_step(T, '*', b, R, compute, flush)) || (rc = x_step(N, '+', a, T, compute, flush)) || (rc = x_step(re, '*', N, S, compute, flush)) ||
            (rc = x_step(T, '*', a, R, compute, flush)) || (rc = x_step(N, '-', b, T, compute, flush)))
            return rc;
    } else {
        /* (a R + b) S + i (b R - a) S */
        if ((rc = x_step(T, '*', a, R, compute, flush)) || (rc = x_step(N, '+', T, b, compute, flush)) || (rc = x_step(re, '*', N, S, compute, flush)) ||
            (rc = x_step(T, '*', b, R, compute, flush)) || (rc = x_step(N, '-', T, a, compute, flush)))
            return rc;
    }
    return x_step(im, '*', N, S, compute, flush);
}

static int smith(xval *k, int *zero_rule, const value *z, const floatfmt *compute, int flush, const int64_t *emin) {
    int rc = smith_load(k, z, compute, flush, emin);
    return rc ? rc : smith_run(k, zero_rule, compute, flush);
}

/* The four parts of element i of x and y: z = (a, b, c, d). */
static int read_parts(value *z, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big, size_t i) {
    int rc = part_read(&z[0], px, x, 2 * i, x_big);
    if (!rc) rc = part_read(&z[1], px, x, 2 * i + 1, x_big);
    if (!rc) rc = part_read(&z[2], py, y, 2 * i, y_big);
    return rc ? rc : part_read(&z[3], py, y, 2 * i + 1, y_big);
}

static int all_finite(const value *z) {
    return z[0].kind == VALUE_FINITE && z[1].kind == VALUE_FINITE && z[2].kind == VALUE_FINITE && z[3].kind == VALUE_FINITE;
}

/* For finite parts: nn = a c + b d, mm = b c - a d and p = c c + d d, exactly. */
static int exact_sizes(dyad *nn, dyad *mm, dyad *p, const value *z, dyad *t /* three */) {
    const dyad *a = &z[0].v, *b = &z[1].v, *c = &z[2].v, *d = &z[3].v;
    int rc;
    if ((rc = dyad_mul_exact(&t[0], a, c)) || (rc = dyad_mul_exact(&t[1], b, d)) || (rc = dyad_add_exact(nn, &t[0], &t[1])) ||
        (rc = dyad_mul_exact(&t[0], b, c)) || (rc = dyad_mul_exact(&t[1], a, d)) || (rc = dyad_neg(&t[2], &t[1])) ||
        (rc = dyad_add_exact(mm, &t[0], &t[2])) || (rc = dyad_mul_exact(&t[0], c, c)) || (rc = dyad_mul_exact(&t[1], d, d)))
        return rc;
    return dyad_add_exact(p, &t[0], &t[1]);
}

/* The exact quotient (a + b i) / (c + d i) of the four parts z, rounded and stored with its entries at element `at`
   of a two-parts-per-element output. Where every part is finite and neither part of the quotient is zero, the parts
   are (a c + b d) / (c c + d d) and (b c - a d) / (c c + d d) directly; elsewhere Smith's formulas give the special
   value or the zero's sign. */
int complex_quotient_store(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const value *z, const floatfmt *out, size_t size,
                           int rnd, int ovf) {
    xval k[SM_COUNT];
    dyad d[6];
    bigint num, den, bits, zero;
    for (int s = 0; s < SM_COUNT; s++) rat_init(&k[s].q);
    for (int s = 0; s < 6; s++) dyad_init(&d[s]);
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    big_init(&zero);
    int rc = 0, zero_rule;
    int direct = all_finite(z) && !(rc = exact_sizes(&d[0], &d[1], &d[2], z, d + 3)) && d[0].m.n && d[1].m.n;
    if (!rc && !direct) rc = smith(k, &zero_rule, z, NULL, 0, NULL);
    for (int part = 0; !rc && part < 2; part++) {
        int kind = VALUE_FINITE, neg;
        entry e;
        if (direct) {
            neg = d[part].m.neg;
            rc = dyad_fraction(&num, &den, &d[part], &d[2]);
        } else {
            const xval *v = &k[SM_RE + part];
            bigint mag = big_magnitude(&v->q.num);
            kind = v->kind;
            neg = v->neg;
            if (!(rc = big_copy(&num, &mag))) rc = big_copy(&den, &v->q.den);
        }
        if (rc || (rc = encode_quotient(&bits, out, kind, neg, &num, &den, rnd, ovf))) break;
        if ((rc = kind == VALUE_FINITE ? entry_ratio(&e, neg, &num, &den) : entry_value(&e, kind, neg, &zero, 0))) break;
        size_t spot = 2 * at + (size_t)part;
        bytes_store(enc + spot * size, size, &bits);
        flags[spot] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[spot * ENTRY_WIDTH + b] = e.mid[b];
    }
    for (int s = 0; s < SM_COUNT; s++) rat_free(&k[s].q);
    for (int s = 0; s < 6; s++) dyad_free(&d[s]);
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    big_free(&zero);
    return rc;
}

/* The complex reference of elements i0 .. i1 - 1: per part the encoding (size bytes) and the exact
   entry's flag and midpoint (complex_quotient_store). */
int complex_quotient_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, const partfmt *px, const unsigned char *x, int x_big,
                               const partfmt *py, const unsigned char *y, int y_big, size_t i0, size_t i1, const floatfmt *out, size_t size,
                               int rnd, int ovf) {
    value z[4];
    for (int s = 0; s < 4; s++) dyad_init(&z[s].v);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        if (!(rc = read_parts(z, px, x, x_big, py, y, y_big, i))) rc = complex_quotient_store(enc, flags, mids, i - i0, z, out, size, rnd, ovf);
    }
    for (int s = 0; s < 4; s++) dyad_free(&z[s].v);
    return rc;
}

/* The complex normal answer of elements i0 .. i1 - 1 (proofs/divide.md, The normal answer): Smith's
   method with every step rounded to the compute format, then each part rounded to the output. */
int complex_quotient_normal(unsigned char *enc, const partfmt *px, const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y,
                            int y_big, size_t i0, size_t i1, const floatfmt *compute, int flush, const floatfmt *out, size_t size, int rnd, int ovf) {
    value z[4];
    xval k[SM_COUNT];
    bigint bits;
    for (int s = 0; s < 4; s++) dyad_init(&z[s].v);
    for (int s = 0; s < SM_COUNT; s++) rat_init(&k[s].q);
    big_init(&bits);
    const int64_t emin[2] = {part_flush_emin(px, compute->emin), part_flush_emin(py, compute->emin)}; /* the read thresholds */
    int rc = 0, zero_rule;
    for (size_t i = i0; !rc && i < i1; i++) {
        if ((rc = read_parts(z, px, x, x_big, py, y, y_big, i)) || (rc = smith(k, &zero_rule, z, compute, flush, emin))) break;
        for (int part = 0; !rc && part < 2; part++) {
            const xval *v = &k[SM_RE + part];
            bigint mag = big_magnitude(&v->q.num);
            if (!(rc = encode_quotient(&bits, out, v->kind, v->neg, &mag, &v->q.den, rnd, ovf))) bytes_store(enc + (2 * (i - i0) + (size_t)part) * size, size, &bits);
        }
    }
    for (int s = 0; s < 4; s++) dyad_free(&z[s].v);
    for (int s = 0; s < SM_COUNT; s++) rat_free(&k[s].q);
    big_free(&bits);
    return rc;
}

/* Lemma Sq's quantities are evaluated on magnitudes, each rounded so that the bound is not
   understated: up, except the divisor's lower bounds. */
typedef struct {
    const round_bound *cb; /* one rounding to nearest in the compute format (Lemma 1) */
    int64_t w;
    int unb;               /* a magnitude may overflow there, or the divisor's bound is not positive: no bound */
    dyad zero;
} model;

/* r = rad(mag): the most one rounding moves a value of magnitude at most mag */
static int rad(dyad *r, model *m, const dyad *mag) { return lean_error(r, &m->zero, mag, m->cb, &m->unb); }

enum { BR_RR, BR_RMAX, BR_RHOD, BR_DMIN, BR_RS, BR_SMAX, BR_D2, BR_N0, BR_T0, BR_T1, BR_T2, BR_RHON, BR_NMAX, BR_RP, BR_K, BR_COUNT };

/* One part's bound in a branch (Lemma Sq), from the branch's sizes in t:
   B = K rR + (Nmax / Dmin^2) rhoD + Nmax rS + Smax rhoN + rP,
   K = (other + u rhoD + q rhoN) / Dmin^2 + u rS,
   where n0 bounds the part's numerator before its product with S, u the operand part that R
   multiplies in it, q the divisor part R is made from, and other the other part's numerator
   a c + b d or b c - a d. With exact_r the ratio R is exactly 0 and so are its errors. */
static int part_bound(dyad *B, model *m, dyad *t, const dyad *n0, const dyad *u, const dyad *q, const dyad *other, int exact_r) {
    int64_t w = m->w;
    int rc;
    if (exact_r) {
        if ((rc = dyad_set_si(&t[BR_RHON], 0, 0)) || (rc = dyad_copy(&t[BR_NMAX], n0))) return rc;
    } else {
        /* rhoN = rad(u Rmax) + rad(n0 + u rR + rad(u Rmax)), Nmax = n0 + u rR + rhoN */
        if ((rc = dyad_mul(&t[BR_T0], u, &t[BR_RMAX], w, 1)) || (rc = rad(&t[BR_T0], m, &t[BR_T0])) || (rc = dyad_mul(&t[BR_T1], u, &t[BR_RR], w, 1)) ||
            (rc = dyad_add(&t[BR_T1], &t[BR_T1], n0, w, 1)) || (rc = dyad_add(&t[BR_T2], &t[BR_T1], &t[BR_T0], w, 1)) ||
            (rc = rad(&t[BR_T2], m, &t[BR_T2])) || (rc = dyad_add(&t[BR_RHON], &t[BR_T0], &t[BR_T2], w, 1)) ||
            (rc = dyad_add(&t[BR_NMAX], &t[BR_T1], &t[BR_RHON], w, 1)))
            return rc;
    }
    if (m->unb) return 0;
    /* rP = rad(Nmax Smax); K */
    if ((rc = dyad_mul(&t[BR_T0], &t[BR_NMAX], &t[BR_SMAX], w, 1)) || (rc = rad(&t[BR_RP], m, &t[BR_T0])) ||
        (rc = dyad_mul(&t[BR_T0], u, &t[BR_RHOD], w, 1)) || (rc = dyad_mul(&t[BR_T1], q, &t[BR_RHON], w, 1)) ||
        (rc = dyad_add(&t[BR_T0], &t[BR_T0], &t[BR_T1], w, 1)) || (rc = dyad_add(&t[BR_T0], &t[BR_T0], other, w, 1)) ||
        (rc = dyad_div(&t[BR_K], &t[BR_T0], &t[BR_D2], w, 1)) || (rc = dyad_mul(&t[BR_T0], u, &t[BR_RS], w, 1)) ||
        (rc = dyad_add(&t[BR_K], &t[BR_K], &t[BR_T0], w, 1)))
        return rc;
    /* B */
    if ((rc = dyad_mul(B, &t[BR_K], &t[BR_RR], w, 1)) || (rc = dyad_div(&t[BR_T0], &t[BR_NMAX], &t[BR_D2], w, 1)) ||
        (rc = dyad_mul(&t[BR_T0], &t[BR_T0], &t[BR_RHOD], w, 1)) || (rc = dyad_add(B, B, &t[BR_T0], w, 1)) ||
        (rc = dyad_mul(&t[BR_T0], &t[BR_NMAX], &t[BR_RS], w, 1)) || (rc = dyad_add(B, B, &t[BR_T0], w, 1)) ||
        (rc = dyad_mul(&t[BR_T0], &t[BR_SMAX], &t[BR_RHON], w, 1)) || (rc = dyad_add(B, B, &t[BR_T0], w, 1)))
        return rc;
    return dyad_add(B, B, &t[BR_RP], w, 1);
}

/* One branch of Smith's method (Lemma Sq): B[0] and B[1] bound how far the real and the imaginary
   part before its final rounding are from the exact part. p is the divisor part the ratio divides
   by and q the other, with |p| in [pl, ph], pl > 0, and |q| in [ql, qh]; u and v bound the operand
   parts that R multiplies in the real and in the imaginary part; nn and mm bound |a c + b d| and
   |b c - a d|. With exact_r, q is exactly zero. */
static int branch_bounds(dyad *B, model *m, dyad *t, const dyad *pl, const dyad *ph, const dyad *ql, const dyad *qh, const dyad *u, const dyad *v,
                         const dyad *nn, const dyad *mm, int exact_r) {
    int64_t w = m->w;
    int rc;
    dyad *rR = &t[BR_RR], *Rmax = &t[BR_RMAX], *rhoD = &t[BR_RHOD], *Dmin = &t[BR_DMIN], *T0 = &t[BR_T0], *T1 = &t[BR_T1], *T2 = &t[BR_T2];
    if (exact_r) {
        if ((rc = dyad_set_si(rR, 0, 0)) || (rc = dyad_set_si(Rmax, 0, 0)) || (rc = dyad_set_si(rhoD, 0, 0))) return rc;
    } else {
        /* |R0| <= min(qh / pl, 1); rR = rad(|R0|), Rmax = |R0| + rR */
        if ((rc = dyad_div(T0, qh, pl, w, 1)) || (rc = dyad_set_si(T1, 1, 0))) return rc;
        if ((rc = rad(rR, m, dmin(T0, T1))) || (rc = dyad_add(Rmax, dmin(T0, T1), rR, w, 1))) return rc;
        /* rhoD = rad(q Rmax) + rad(|D0| + q rR + rad(q Rmax)), |D0| <= (ph^2 + qh^2) / pl */
        if ((rc = dyad_mul(T0, qh, Rmax, w, 1)) || (rc = rad(T0, m, T0)) || (rc = dyad_mul(T1, ph, ph, w, 1)) || (rc = dyad_mul(T2, qh, qh, w, 1)) ||
            (rc = dyad_add(T1, T1, T2, w, 1)) || (rc = dyad_div(T1, T1, pl, w, 1)) || (rc = dyad_mul(T2, qh, rR, w, 1)) ||
            (rc = dyad_add(T1, T1, T2, w, 1)) || (rc = dyad_add(T1, T1, T0, w, 1)) || (rc = rad(T1, m, T1)) || (rc = dyad_add(rhoD, T0, T1, w, 1)))
            return rc;
    }
    if (m->unb) return 0;
    /* Dmin = |D0| - q rR - rhoD, |D0| >= (pl^2 + ql^2) / ph */
    if ((rc = dyad_mul(T0, pl, pl, w, 0)) || (rc = dyad_mul(T1, ql, ql, w, 0)) || (rc = dyad_add(T0, T0, T1, w, 0)) || (rc = dyad_div(Dmin, T0, ph, w, 0)) ||
        (rc = dyad_mul(T0, qh, rR, w, 1)) || (rc = dyad_add(T0, T0, rhoD, w, 1)) || (rc = sub_dir(Dmin, Dmin, T0, w, 0)))
        return rc;
    if (dyad_sign(Dmin) <= 0) {
        m->unb = 1;
        return 0;
    }
    /* rS = rad(1 / Dmin), Smax = 1 / Dmin + rS */
    if ((rc = dyad_set_si(T0, 1, 0)) || (rc = dyad_div(T0, T0, Dmin, w, 1)) || (rc = rad(&t[BR_RS], m, T0)) ||
        (rc = dyad_add(&t[BR_SMAX], T0, &t[BR_RS], w, 1)) || (rc = dyad_mul(&t[BR_D2], Dmin, Dmin, w, 0)))
        return rc;
    if (m->unb) return 0;
    for (int part = 0; part < 2; part++) {
        if ((rc = dyad_div(&t[BR_N0], part ? mm : nn, pl, w, 1)) || (rc = part_bound(&B[part], m, t, &t[BR_N0], part ? v : u, qh, part ? nn : mm, exact_r)))
            return rc;
    }
    return 0;
}

enum { EL_NN = 12, EL_MM, EL_P, EL_XX, EL_NNH, EL_MMH, EL_T0, EL_T1, EL_T2, EL_DEV, EL_B0, EL_B1, EL_C0, EL_C1, EL_COUNT };

/* r += x y, rounded up */
static int add_product(dyad *r, const dyad *x, const dyad *y, dyad *t, int64_t w) {
    int rc = dyad_mul(t, x, y, w, 1);
    return rc ? rc : dyad_add(r, r, t, w, 1);
}

/* The intervals X[0] and X[1] that hold the real and the imaginary part of an element before its
   final rounding (proofs/divide.md, A complex quotient): the finite parts z = (a, b, c, d) each
   within its radius r of the value given; *none where there is no bound. e holds EL_COUNT dyads:
   0 .. 3 the parts' magnitudes, 4 .. 7 their upper and 8 .. 11 their lower bounds. */
static int complex_range(ivl *X, int *none, model *m, const value *z, const dyad *r, dyad *e, dyad *t) {
    int64_t w = m->w;
    int rc = 0, exact = !r[0].m.n && !r[1].m.n && !r[2].m.n && !r[3].m.n;
    *none = 1;
    m->unb = 0;
    for (int s = 0; !rc && s < 4; s++) {
        if ((rc = dyad_abs(&e[s], &z[s].v)) || (rc = dyad_add_exact(&e[4 + s], &e[s], &r[s])) || (rc = sub_dir(&e[8 + s], &e[s], &r[s], w, 0))) break;
        if (dyad_sign(&e[8 + s]) < 0) rc = dyad_set_si(&e[8 + s], 0, 0);
    }
    if (rc || (rc = exact_sizes(&e[EL_NN], &e[EL_MM], &e[EL_P], z, &e[EL_T0]))) return rc;
    const dyad *A = e, *H = e + 4, *L = e + 8;
    /* |a c + b d| and |b c - a d| over the operands' ranges */
    if ((rc = dyad_abs(&e[EL_NNH], &e[EL_NN])) || (rc = dyad_abs(&e[EL_MMH], &e[EL_MM]))) return rc;
    if (!exact) {
        dyad *T = &e[EL_T0];
        if ((rc = add_product(&e[EL_NNH], &r[0], &H[2], T, w)) || (rc = add_product(&e[EL_NNH], &A[0], &r[2], T, w)) ||
            (rc = add_product(&e[EL_NNH], &r[1], &H[3], T, w)) || (rc = add_product(&e[EL_NNH], &A[1], &r[3], T, w)) ||
            (rc = add_product(&e[EL_MMH], &r[1], &H[2], T, w)) || (rc = add_product(&e[EL_MMH], &A[1], &r[2], T, w)) ||
            (rc = add_product(&e[EL_MMH], &r[0], &H[3], T, w)) || (rc = add_product(&e[EL_MMH], &A[0], &r[3], T, w)))
            return rc;
    }
    /* each branch some operands in the ranges take; within one, |q| <= |p| */
    if ((rc = dyad_set_si(&e[EL_B0], 0, 0)) || (rc = dyad_set_si(&e[EL_B1], 0, 0))) return rc;
    for (int branch = 0; branch < 2; branch++) {
        int p = branch ? 3 : 2, q = branch ? 2 : 3, taken = branch ? dyad_cmp(&H[3], &L[2]) > 0 : dyad_cmp(&H[2], &L[3]) >= 0;
        if (!taken) continue;
        const dyad *pl = dmax(&L[p], &L[q]), *qh = dmin(&H[q], &H[p]);
        if (dyad_sign(pl) <= 0) return 0;
        if ((rc = branch_bounds(&e[EL_C0], m, t, pl, &H[p], &L[q], qh, &H[branch ? 0 : 1], &H[branch ? 1 : 0], &e[EL_NNH], &e[EL_MMH], exact && !z[q].v.m.n)))
            return rc;
        if (m->unb) return 0;
        for (int part = 0; !rc && part < 2; part++) {
            if (dyad_cmp(&e[EL_C0 + part], &e[EL_B0 + part]) > 0) rc = dyad_copy(&e[EL_B0 + part], &e[EL_C0 + part]);
        }
        if (rc) return rc;
    }
    /* dev = (r_x + |x0 / y0| r_y) / (|y0| - r_y): how far the exact quotient is from the midpoints' */
    dyad *dev = &e[EL_DEV], *T0 = &e[EL_T0], *T1 = &e[EL_T1], *T2 = &e[EL_T2];
    if ((rc = dyad_set_si(dev, 0, 0))) return rc;
    if (!exact) {
        if ((rc = dyad_mul(T0, &r[2], &r[2], w, 1)) || (rc = add_product(T0, &r[3], &r[3], T1, w)) || (rc = dyad_sqrt(T0, T0, w, 1)) ||
            (rc = dyad_sqrt(T1, &e[EL_P], w, 0)) || (rc = sub_dir(T1, T1, T0, w, 0)))
            return rc;
        if (dyad_sign(T1) <= 0) return 0;
        if ((rc = dyad_mul_exact(&e[EL_XX], &z[0].v, &z[0].v)) || (rc = dyad_mul_exact(T2, &z[1].v, &z[1].v)) ||
            (rc = dyad_add_exact(&e[EL_XX], &e[EL_XX], T2)) || (rc = dyad_div(T2, &e[EL_XX], &e[EL_P], w, 1)) || (rc = dyad_sqrt(T2, T2, w, 1)) ||
            (rc = dyad_mul(dev, T2, T0, w, 1)) || (rc = dyad_mul(T0, &r[0], &r[0], w, 1)) || (rc = add_product(T0, &r[1], &r[1], T2, w)) ||
            (rc = dyad_sqrt(T0, T0, w, 1)) || (rc = dyad_add(dev, dev, T0, w, 1)) || (rc = dyad_div(dev, dev, T1, w, 1)))
            return rc;
    }
    for (int part = 0; part < 2; part++) {
        /* the exact part's magnitude, enclosed; then widened by dev + B on each side */
        const dyad *num = &e[EL_NN + part];
        int neg = num->m.neg;
        if ((rc = dyad_abs(T0, num)) || (rc = dyad_div(T1, T0, &e[EL_P], w, 0)) || (rc = dyad_div(T2, T0, &e[EL_P], w, 1)) ||
            (rc = dyad_add(T0, dev, &e[EL_B0 + part], w, 1)))
            return rc;
        if (neg && ((rc = dyad_neg(&X[part].lo, T2)) || (rc = dyad_neg(&X[part].hi, T1)))) return rc;
        if (!neg && ((rc = dyad_copy(&X[part].lo, T1)) || (rc = dyad_copy(&X[part].hi, T2)))) return rc;
        if ((rc = sub_dir(&X[part].lo, &X[part].lo, T0, w, 0)) || (rc = dyad_add(&X[part].hi, &X[part].hi, T0, w, 1))) return rc;
    }
    *none = 0;
    return 0;
}

/* Whether a rounding of the model can change a special value of an element with a part of x that
   is not finite and a finite nonzero y (proofs/divide.md, A complex quotient): the ratio may round
   to zero, the divisor's sum may overflow, or its reciprocal may round to zero. */
static int special_at_risk(const value *z, const floatfmt *compute, const round_bound *cb, int flush, dyad *t, int64_t w) {
    int64_t least = flush ? compute->emin : compute->emin - compute->man_bits; /* below 2**least a value may round to zero */
    dyad c = z[2].v, d = z[3].v;
    c.m.neg = d.m.neg = 0;
    const dyad *p = dmax(&c, &d), *q = dmin(&c, &d);
    if (q->m.n && (dyad_div(&t[0], q, p, w, 0) || top_bit(&t[0]) < least)) return 1;
    if (dyad_set_si(&t[0], 4, 0) || dyad_mul(&t[1], &t[0], p, w, 1) || lean_overflows(cb, &t[1])) return 1;
    return dyad_set_si(&t[0], 1, 0) || dyad_div(&t[0], &t[0], &t[1], w, 0) || top_bit(&t[0]) < least;
}

/* The complex bounds of elements i0 .. i1 - 1 (proofs/divide.md, A complex quotient): per part the
   tolerance (f64's encoding, 8 bytes), the lowest and highest finite output (size bytes each) and
   the flags. rx and ry are the operands' radii (f64, one per part) or NULL, mx and my their marks
   (a byte per part) or NULL; refs holds the reference's encodings. */
int complex_quotient_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, const partfmt *px,
                            const unsigned char *x, int x_big, const partfmt *py, const unsigned char *y, int y_big, const unsigned char *rx,
                            int rx_big, const unsigned char *ry, int ry_big, const unsigned char *mx, const unsigned char *my, size_t i0, size_t i1,
                            const floatfmt *compute, int flush, const floatfmt *out, const floatfmt *f64, size_t size, int rnd, int ovf,
                            const unsigned char *refs, int64_t w,
                    const int64_t *read_emin) {
    /* the read thresholds: the caller's (operands promoted from narrower formats), or the operands' formats' */
    const int64_t emin[2] = {read_emin ? read_emin[0] : part_flush_emin(px, compute->emin), read_emin ? read_emin[1] : part_flush_emin(py, compute->emin)};
    value z[4], rv[4], ref_value;
    xval k[SM_COUNT];
    dyad e[EL_COUNT], t[BR_COUNT], r[4];
    ivl X[2];
    bigint ref, tol, low, high, zero_ref, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &zero_ref, &num, &den};
    for (int s = 0; s < 4; s++) {
        dyad_init(&z[s].v);
        dyad_init(&rv[s].v);
        dyad_init(&r[s]);
    }
    dyad_init(&ref_value.v);
    for (int s = 0; s < SM_COUNT; s++) rat_init(&k[s].q);
    for (int s = 0; s < EL_COUNT; s++) dyad_init(&e[s]);
    for (int s = 0; s < BR_COUNT; s++) dyad_init(&t[s]);
    ivl_init(&X[0]);
    ivl_init(&X[1]);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    model m;
    round_bound cb;
    lean_init(&cb);
    dyad_init(&m.zero);
    m.cb = &cb;
    m.w = w;
    m.unb = 0;
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    round_to rt;
    rt.active = 1;
    rt.rnd = ROUND_NEAREST_EVEN;
    rt.flush = 0;
    rt.ulps_num = 1;
    rt.ulps_den = 2;
    rt.f = *compute;
    int rc = lean_of(&cb, &rt, flush);
    if (!rc) rc = floatfmt_special(&zero_ref, out, ENCODING_ZERO, 0);
    for (size_t i = i0; !rc && i < i1; i++) {
        if ((rc = read_parts(z, px, x, x_big, py, y, y_big, i))) break;
        int marked = 0, unbounded = 0, uncertain = 0;
        for (int s = 0; !rc && s < 4; s++) {
            const unsigned char *radii = s < 2 ? rx : ry, *marks = s < 2 ? mx : my;
            size_t at = 2 * i + (size_t)(s & 1);
            rv[s].kind = VALUE_FINITE;
            rv[s].neg = 0;
            if ((rc = dyad_set_si(&rv[s].v, 0, 0))) break;
            if (radii && ((rc = part_read(&rv[s], &f64p, radii, at, s < 2 ? rx_big : ry_big)) || (rc = part_radius(&rv[s], &z[s], flush ? &emin[s / 2] : NULL))))
                break;
            /* with flush an exact part below its read threshold may be read as zero */
            if (flush && rv[s].kind == VALUE_FINITE && !rv[s].v.m.n && z[s].kind == VALUE_FINITE && z[s].v.m.n && top_bit(&z[s].v) < emin[s / 2] &&
                (rc = dyad_abs(&rv[s].v, &z[s].v)))
                break;
            marked |= marks && marks[at];
            unbounded |= rv[s].kind != VALUE_FINITE;
            uncertain |= rv[s].kind == VALUE_FINITE && rv[s].v.m.n;
            if (rv[s].kind == VALUE_FINITE) rc = dyad_copy(&r[s], &rv[s].v);
        }
        if (rc) break;
        int finite = all_finite(z), y_zero = finite && !z[2].v.m.n && !z[3].v.m.n, none = marked || unbounded || (uncertain && !finite), special = 0;
        int zero_rule = 0, at_risk = 0;
        if (!none && (!finite || y_zero)) {
            if (uncertain) {
                none = 1;
            } else {
                special = 1;
                if ((rc = smith(k, &zero_rule, z, NULL, 0, NULL))) break;
                at_risk = !zero_rule && z[2].kind == VALUE_FINITE && z[3].kind == VALUE_FINITE && special_at_risk(z, compute, &cb, flush, t, w);
            }
        } else if (!none) {
            if ((rc = complex_range(X, &none, &m, z, r, e, t))) break;
        }
        for (int part = 0; !rc && part < 2; part++) {
            size_t at = 2 * (i - i0) + (size_t)part;
            int found = 0;
            if ((rc = bytes_load(&ref, refs + (2 * i + (size_t)part) * size, size, 0)) || (rc = quotient_decode_value(&ref_value, out, &ref))) break;
            if (none || at_risk) {
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, NULL, NULL, &ref, w, FLAG_ANY);
            } else if (!special) {
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, &X[part].lo, &X[part].hi, &ref, w, 0);
            } else {
                /* a special value no rounding changes: the one value Smith's formulas give */
                const xval *v = &k[SM_RE + part];
                bigint mag = big_magnitude(&v->q.num);
                int finite_ref = ref_value.kind == VALUE_FINITE;
                if ((rc = big_copy(&num, &mag)) || (rc = big_copy(&den, &v->q.den)) ||
                    (rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, compute->emin, 1, &v->kind, &v->neg, &num, &den, finite_ref ? &ref : &zero_ref)))
                    break;
                if (!finite_ref) {
                    found |= ref_value.kind == VALUE_NAN ? FLAG_NAN : ref_value.neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                    rc = floatfmt_special(&tol, f64, ENCODING_NAN, 0);
                }
                /* a -0 part of a zero divisor: builds differ in |-0|, so the other infinity is allowed too */
                if (zero_rule && v->kind == VALUE_INFINITE && z[2 + part].neg) found |= FLAG_PLUS_INF | FLAG_MINUS_INF;
            }
            if (rc) break;
            bytes_store(tols + at * 8, 8, &tol);
            bytes_store(lows + at * size, size, &low);
            bytes_store(highs + at * size, size, &high);
            flags[at] = (unsigned char)found;
        }
    }
    for (int s = 0; s < 4; s++) {
        dyad_free(&z[s].v);
        dyad_free(&rv[s].v);
        dyad_free(&r[s]);
    }
    dyad_free(&ref_value.v);
    for (int s = 0; s < SM_COUNT; s++) rat_free(&k[s].q);
    for (int s = 0; s < EL_COUNT; s++) dyad_free(&e[s]);
    for (int s = 0; s < BR_COUNT; s++) dyad_free(&t[s]);
    ivl_free(&X[0]);
    ivl_free(&X[1]);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    lean_free(&cb);
    dyad_free(&m.zero);
    return rc;
}

/* The backward (proofs/divide.md, The backward). */

static int x_copy(xval *r, const xval *a) {
    r->kind = a->kind;
    r->neg = a->neg;
    return rat_copy(&r->q, &a->q);
}

static void x_negate(xval *x) {
    if (x->kind != VALUE_NAN) x->neg = !x->neg;
    if (x->q.num.n) x->q.num.neg = !x->q.num.neg;
}

/* r = (a[0] + a[1] i)(b[0] + b[1] i) by IEEE 754's rules in each part, as multiply defines a
   complex product: a0 b0 - a1 b1 and a0 b1 + a1 b0. r is neither a nor b; t holds two temporaries. */
static int complex_product(xval *r, const xval *a, const xval *b, xval *t) {
    int rc;
    if ((rc = x_op(&t[0], '*', &a[0], &b[0])) || (rc = x_op(&t[1], '*', &a[1], &b[1])) || (rc = x_op(&r[0], '-', &t[0], &t[1])) ||
        (rc = x_op(&t[0], '*', &a[0], &b[1])) || (rc = x_op(&t[1], '*', &a[1], &b[0])))
        return rc;
    return x_op(&r[1], '+', &t[0], &t[1]);
}

enum { BW_G = SM_COUNT, BW_Q = BW_G + 2, BW_S = BW_Q + 2, BW_T = BW_S + 2, BW_ACC = BW_T + 2, BW_TMP = BW_ACC + 2, BW_COUNT = BW_TMP + 2 };

/* One copy's term of a gradient, in k[BW_T] (one part, or two for complex values), by IEEE 754's
   rules on exact values: which 0, g / conj(y); which 1, -g conj((x / y) / y); which 2,
   -g conj(r r) with r = 1 / y; for atan2(y, x) (real, proofs/inverse_trig.md, The backward) which 3, grad_y's
   (g x) recip, and which 4, grad_x's (g (-y)) recip, recip = 1 / (y y + x x) and +0 in its place where that sum is
   0 (PyTorch's mask); for xlogy and xlog1py (real, proofs/xlogy.md and proofs/xlog1py.md, The backward) which 5, grad_y's
   (g x) / y, and which 6, (g x) / (1 + y), 1 + y exact. g, x and y hold the copy's parts. */
static int backward_term(xval *k, int which, int parts, const value *g, const value *x, const value *y) {
    xval *G = &k[BW_G], *Q = &k[BW_Q], *S = &k[BW_S], *T = &k[BW_T], *tmp = &k[BW_TMP], *one = &k[SM_ONE];
    int rc = 0, zero_rule;
    for (int p = 0; !rc && p < parts; p++) rc = x_of(&G[p], &g[p]);
    if (rc) return rc;
    one->kind = VALUE_FINITE;
    one->neg = 0;
    if ((rc = rat_set_si(&one->q, 1))) return rc;
    if (parts == 1) {
        xval *Y = &k[SM_C], *X = &k[SM_A];
        if ((rc = x_of(Y, &y[0]))) return rc;
        if (which == 0) return x_op(&T[0], '/', &G[0], Y);
        if (which >= 5) {
            if ((rc = x_of(X, &x[0])) || (rc = x_op(&Q[0], '*', &G[0], X))) return rc;
            if (which == 6 && (rc = x_op(&S[0], '+', Y, one))) return rc;
            return x_op(&T[0], '/', &Q[0], which == 6 ? &S[0] : Y);
        }
        if (which >= 3) {
            if ((rc = x_of(X, &x[0])) || (rc = x_op(&Q[0], '*', Y, Y)) || (rc = x_op(&S[0], '*', X, X)) || (rc = x_op(&S[0], '+', &Q[0], &S[0])))
                return rc;
            if ((rc = x_zero(&S[0]) ? x_special(&S[0], VALUE_FINITE, 0) : x_op(&S[0], '/', one, &S[0]))) return rc;
            if (which == 4) {
                x_negate(Y);
                X = Y;
            }
            if ((rc = x_op(&Q[0], '*', &G[0], X))) return rc;
            return x_op(&T[0], '*', &Q[0], &S[0]);
        }
        x_negate(&G[0]);
        if (which == 1) {
            if ((rc = x_of(X, &x[0])) || (rc = x_op(&Q[0], '/', X, Y)) || (rc = x_op(&Q[0], '/', &Q[0], Y))) return rc;
        } else if ((rc = x_op(&S[0], '/', one, Y)) || (rc = x_op(&Q[0], '*', &S[0], &S[0]))) {
            return rc;
        }
        return x_op(&T[0], '*', &G[0], &Q[0]);
    }
    if ((rc = x_of(&k[SM_C], &y[0])) || (rc = x_of(&k[SM_D], &y[1]))) return rc;
    if (which == 0) {
        /* g / conj(y) */
        x_negate(&k[SM_D]);
        if ((rc = x_copy(&k[SM_A], &G[0])) || (rc = x_copy(&k[SM_B], &G[1])) || (rc = smith_run(k, &zero_rule, NULL, 0)) ||
            (rc = x_copy(&T[0], &k[SM_RE])))
            return rc;
        return x_copy(&T[1], &k[SM_IM]);
    }
    x_negate(&G[0]);
    x_negate(&G[1]);
    if (which == 1) {
        /* (x / y) / y */
        if ((rc = x_of(&k[SM_A], &x[0])) || (rc = x_of(&k[SM_B], &x[1])) || (rc = smith_run(k, &zero_rule, NULL, 0)) ||
            (rc = x_copy(&k[SM_A], &k[SM_RE])) || (rc = x_copy(&k[SM_B], &k[SM_IM])) || (rc = smith_run(k, &zero_rule, NULL, 0)) ||
            (rc = x_copy(&Q[0], &k[SM_RE])) || (rc = x_copy(&Q[1], &k[SM_IM])))
            return rc;
    } else {
        /* r r, r = 1 / y */
        if ((rc = x_copy(&k[SM_A], one)) || (rc = x_special(&k[SM_B], VALUE_FINITE, 0)) || (rc = smith_run(k, &zero_rule, NULL, 0)) ||
            (rc = x_copy(&S[0], &k[SM_RE])) || (rc = x_copy(&S[1], &k[SM_IM])) || (rc = complex_product(Q, S, S, tmp)))
            return rc;
    }
    x_negate(&Q[1]);
    return complex_product(T, G, Q, tmp);
}

enum { CD_NUM, CD_DEN = 2, CD_Y0 = 3, CD_W = 5, CD_P = 7, CD_T = 9, CD_COUNT = 13 };

/* r = (a[0] + a[1] i)(b[0] + b[1] i), exactly; r is neither a nor b, and t holds two temporaries. */
static int dyad_complex_product(dyad *r, const dyad *a, const dyad *b, dyad *t) {
    int rc;
    if ((rc = dyad_mul_exact(&t[0], &a[0], &b[0])) || (rc = dyad_mul_exact(&t[1], &a[1], &b[1])) || (rc = dyad_neg(&r[1], &t[1])) ||
        (rc = dyad_add_exact(&r[0], &t[0], &r[1])) || (rc = dyad_mul_exact(&t[0], &a[0], &b[1])) || (rc = dyad_mul_exact(&t[1], &a[1], &b[0])))
        return rc;
    return dyad_add_exact(&r[1], &t[0], &t[1]);
}

/* A complex gradient element whose copies are all finite and share one nonzero y, as one fraction
   per part: the numerators in d[CD_NUM] and d[CD_NUM + 1] over d[CD_DEN]. With |y|^2 = c c + d d
   and w = y y: which 0, the sum of g y over |y|^2; which 1, the sum of -g conj(x) w over |y|^4;
   which 2, the sum of -g w over |y|^4. *direct is 0 where a copy is not finite, the copies' y
   differ, y is zero, or a numerator is zero (its sign is Smith's formulas'). */
static int complex_direct(int *direct, dyad *d, int which, const partfmt *pg, const unsigned char *g, int g_big, const partfmt *px,
                          const unsigned char *x, int x_big, const partfmt *pf, const unsigned char *y, int y_big, size_t first, size_t width,
                          value *gv, value *xv, value *yv) {
    dyad *num = &d[CD_NUM], *y0 = &d[CD_Y0], *w = &d[CD_W], *p = &d[CD_P], *t = &d[CD_T];
    int rc = 0;
    *direct = 0;
    if ((rc = dyad_set_si(&num[0], 0, 0)) || (rc = dyad_set_si(&num[1], 0, 0))) return rc;
    for (size_t c = 0; c < width; c++) {
        for (size_t s = 0; s < 2; s++) {
            size_t at = 2 * (first + c) + s;
            if ((rc = part_read(&gv[s], pg, g, at, g_big)) || (rc = part_read(&yv[s], pf, y, at, y_big)) || (x && (rc = part_read(&xv[s], px, x, at, x_big))))
                return rc;
            if (gv[s].kind != VALUE_FINITE || yv[s].kind != VALUE_FINITE || (x && xv[s].kind != VALUE_FINITE)) return 0;
        }
        if (!c) {
            if (!yv[0].v.m.n && !yv[1].v.m.n) return 0;
            if ((rc = dyad_copy(&y0[0], &yv[0].v)) || (rc = dyad_copy(&y0[1], &yv[1].v)) || (rc = dyad_mul_exact(&t[0], &y0[0], &y0[0])) ||
                (rc = dyad_mul_exact(&t[1], &y0[1], &y0[1])) || (rc = dyad_add_exact(&d[CD_DEN], &t[0], &t[1])))
                return rc;
            if (which) {
                /* w = y y, and the denominator |y|^4 */
                if ((rc = dyad_complex_product(w, y0, y0, t)) || (rc = dyad_mul_exact(&t[0], &d[CD_DEN], &d[CD_DEN])) || (rc = dyad_copy(&d[CD_DEN], &t[0])))
                    return rc;
            }
        } else if (dyad_cmp(&yv[0].v, &y0[0]) || dyad_cmp(&yv[1].v, &y0[1])) {
            return 0;
        }
        dyad gd[2], xd[2];
        gd[0] = gv[0].v;
        gd[1] = gv[1].v;
        if (which == 0) {
            rc = dyad_complex_product(p, gd, y0, t);
        } else {
            /* -g, then times conj(x) for grad_y, then times w */
            gd[0].m.neg = gd[0].m.n && !gd[0].m.neg;
            gd[1].m.neg = gd[1].m.n && !gd[1].m.neg;
            if (which == 1) {
                xd[0] = xv[0].v;
                xd[1] = xv[1].v;
                xd[1].m.neg = xd[1].m.n && !xd[1].m.neg;
                if (!(rc = dyad_complex_product(&t[2], gd, xd, t))) rc = dyad_complex_product(p, &t[2], w, t);
            } else {
                rc = dyad_complex_product(p, gd, w, t);
            }
        }
        if (rc || (rc = dyad_add_exact(&t[0], &num[0], &p[0])) || (rc = dyad_copy(&num[0], &t[0])) || (rc = dyad_add_exact(&t[0], &num[1], &p[1])) ||
            (rc = dyad_copy(&num[1], &t[0])))
            return rc;
    }
    *direct = num[0].m.n && num[1].m.n;
    return 0;
}

/* One part of a reference written at index `at`: its encoding and its exact entry. */
static int store_part(unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size, int rnd, int ovf,
                      int kind, int neg, const bigint *num, const bigint *den, bigint *bits) {
    bigint zero;
    big_init(&zero);
    entry e;
    int rc = encode_quotient(bits, out, kind, neg, num, den, rnd, ovf);
    if (!rc) rc = kind == VALUE_FINITE ? entry_ratio(&e, neg, num, den) : entry_value(&e, kind, neg, &zero, 0);
    if (!rc) {
        bytes_store(enc + at * size, size, bits);
        flags[at] = e.flag;
        for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    }
    big_free(&zero);
    return rc;
}

/* The sum over an element's copies (proofs/divide.md, Summing the copies): bounds at a rising
   precision decide its rounding, and past the cap the exact fractions are added: those that share a
   denominator's odd part first, then the groups in a balanced tree. */

#define COPIES_CAP ((int64_t)1 << 14) /* the bounds' precision cap */

enum { ROUTE_REAL, ROUTE_COMPLEX, ROUTE_TERMS };

typedef struct { /* one element's copies, and the room for their terms */
    int which, parts, reduction;
    const partfmt *pg, *px, *pf;
    const unsigned char *g, *x, *y;
    int g_big, x_big, y_big;
    size_t first, width;
    value *gv, *xv, *yv;
    xval *k;
    dyad n[2], d[2]; /* the term's parts n[p] / d[p]: views of own or of k */
    dyad own[3], t[2];
} copies;

/* Copy c's term, n[p] / d[p] per part, and *finite the mask of the parts it gives: ROUTE_REAL g / y,
   and ROUTE_COMPLEX g y / (c c + d d) for y = c + d i, the term of grad_x where every part is finite
   and y is not zero (none otherwise); ROUTE_TERMS backward_term's exact fractions, its finite parts. */
static int copy_term(copies *s, int route, size_t c, int *finite) {
    size_t n = (size_t)s->parts, at = (s->first + c) * n;
    int rc = 0;
    *finite = 0;
    for (size_t p = 0; !rc && p < n; p++) {
        if (!(rc = part_read(&s->gv[p], s->pg, s->g, at + p, s->g_big)) && !(rc = part_read(&s->yv[p], s->pf, s->y, at + p, s->y_big)) && s->x)
            rc = part_read(&s->xv[p], s->px, s->x, at + p, s->x_big);
    }
    if (rc) return rc;
    if (route == ROUTE_TERMS) {
        if ((rc = backward_term(s->k, s->which, s->parts, s->gv, s->xv, s->yv))) return rc;
        for (size_t p = 0; p < n; p++) {
            const xval *T = &s->k[BW_T + p];
            if (T->kind != VALUE_FINITE) continue;
            *finite |= 1 << p;
            dyad_view(&s->n[p], &T->q.num, 0);
            dyad_view(&s->d[p], &T->q.den, 0);
        }
        return 0;
    }
    for (size_t p = 0; p < n; p++)
        if (s->gv[p].kind != VALUE_FINITE || s->yv[p].kind != VALUE_FINITE) return 0;
    if (route == ROUTE_REAL) {
        if (!s->yv[0].v.m.n) return 0;
        dyad_view(&s->n[0], &s->gv[0].v.m, s->gv[0].v.e);
        dyad_view(&s->d[0], &s->yv[0].v.m, s->yv[0].v.e);
        *finite = 1;
        return 0;
    }
    if (!s->yv[0].v.m.n && !s->yv[1].v.m.n) return 0;
    dyad gd[2], yd[2];
    for (size_t p = 0; p < 2; p++) {
        dyad_view(&gd[p], &s->gv[p].v.m, s->gv[p].v.e);
        dyad_view(&yd[p], &s->yv[p].v.m, s->yv[p].v.e);
    }
    if ((rc = dyad_complex_product(s->own, gd, yd, s->t)) || (rc = dyad_mul_exact(&s->t[0], &yd[0], &yd[0])) ||
        (rc = dyad_mul_exact(&s->t[1], &yd[1], &yd[1])) || (rc = dyad_add_exact(&s->own[2], &s->t[0], &s->t[1])))
        return rc;
    for (size_t p = 0; p < 2; p++) {
        dyad_view(&s->n[p], &s->own[p].m, s->own[p].e);
        dyad_view(&s->d[p], &s->own[2].m, s->own[2].e);
    }
    *finite = 3;
    return 0;
}

/* Part p of element `at` stored from lo <= v <= hi, its exact value v, where they decide it: then *done. Equal
   ends are v. Else ends of one sign whose encodings agree give v's (foundations.md, Deciding a rounding by a
   sign, claim 1), and ends inside one open cell of the 129-bit values give v's entry, which is lo's. An exact
   zero is decided only in a sum (reduction), where it is +0 (-0 when rounding toward -inf). */
static int store_decided(int *done, unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const dyad *lo, const dyad *hi, int reduction,
                         const floatfmt *out, size_t size, int rnd, int ovf, bigint *bits, bigint *other, dyad *t) {
    *done = 0;
    int rc;
    if (!dyad_cmp(lo, hi) && !lo->m.n) {
        if (!reduction) return 0;
        bigint zero, one;
        big_init(&zero);
        big_init(&one);
        if (!(rc = big_set_word(&one, 1, 0)))
            rc = store_part(enc, flags, mids, at, out, size, rnd, ovf, VALUE_FINITE, rnd == ROUND_TOWARD_NEGATIVE, &zero, &one, bits);
        big_free(&one);
        *done = !rc;
        return rc;
    }
    if (dyad_cmp(lo, hi)) {
        if (!lo->m.n || !hi->m.n || lo->m.neg != hi->m.neg) return 0;
        if ((rc = encode_dyad(bits, out, lo, rnd, ovf)) || (rc = encode_dyad(other, out, hi, rnd, ovf))) return rc;
        if (big_cmp_mag(bits, other)) return 0;
        if ((rc = dyad_rnd(&t[0], lo, ENTRY_BITS + 1, 0)) || (rc = dyad_rnd(&t[1], hi, ENTRY_BITS + 1, 0))) return rc;
        if (dyad_cmp(&t[0], &t[1]) || !dyad_cmp(&t[0], lo)) return 0;
    } else if ((rc = encode_dyad(bits, out, lo, rnd, ovf))) {
        return rc;
    }
    entry e;
    bigint mag = big_magnitude(&lo->m);
    if ((rc = entry_value(&e, VALUE_FINITE, lo->m.neg, &mag, lo->e))) return rc;
    bytes_store(enc + at * size, size, bits);
    flags[at] = e.flag;
    for (int b = 0; b < ENTRY_WIDTH; b++) mids[at * ENTRY_WIDTH + b] = e.mid[b];
    *done = 1;
    return 0;
}

/* The pending parts (a mask) of element `at` that bounds decide, stored and cleared: each copy's term
   bounded at a precision that grows to COPIES_CAP and the ends added exactly. *applies is 0 where a
   copy's term is not one the route gives for every pending part. */
static int refine(copies *s, int route, int *pending, int *applies, unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at,
                  const floatfmt *out, size_t size, int rnd, int ovf, bigint *bits, bigint *other) {
    dyad lo[2], hi[2], q, t[2];
    for (int p = 0; p < 2; p++) {
        dyad_init(&lo[p]);
        dyad_init(&hi[p]);
        dyad_init(&t[p]);
    }
    dyad_init(&q);
    int64_t prec = ENTRY_BITS + 64;
    for (size_t w = s->width; w; w >>= 1) prec++;
    int rc = 0;
    *applies = 1;
    for (; !rc && *applies && *pending && prec <= COPIES_CAP; prec *= 4) {
        for (int p = 0; !rc && p < s->parts; p++)
            if (!(rc = dyad_set_si(&lo[p], 0, 0))) rc = dyad_set_si(&hi[p], 0, 0);
        for (size_t c = 0; !rc && *applies && c < s->width; c++) {
            int finite;
            if ((rc = copy_term(s, route, c, &finite))) break;
            *applies = (finite & *pending) == *pending;
            for (int p = 0; !rc && *applies && p < s->parts; p++) {
                if (!(*pending >> p & 1)) continue;
                if (!(rc = dyad_div(&q, &s->n[p], &s->d[p], prec, 0)) && !(rc = dyad_add_exact(&lo[p], &lo[p], &q)) &&
                    !(rc = dyad_div(&q, &s->n[p], &s->d[p], prec, 1)))
                    rc = dyad_add_exact(&hi[p], &hi[p], &q);
            }
        }
        for (int p = 0; !rc && *applies && p < s->parts; p++) {
            int done = 0;
            if (*pending >> p & 1 &&
                !(rc = store_decided(&done, enc, flags, mids, at + (size_t)p, &lo[p], &hi[p], s->reduction, out, size, rnd, ovf, bits, other, t)) && done)
                *pending &= ~(1 << p);
        }
    }
    for (int p = 0; p < 2; p++) {
        dyad_free(&lo[p]);
        dyad_free(&hi[p]);
        dyad_free(&t[p]);
    }
    dyad_free(&q);
    return rc;
}

/* A copy's term n / d, d > 0, written as N / K with K the odd part of d and N = n 2**-t for d = K 2**t: K's
   words, then |N|'s, from w (an offset into the words until they stop moving), N's exponent and sign. */
typedef struct {
    size_t off;
    const uint64_t *w;
    size_t kn, nn;
    int64_t e;
    int neg;
} qterm;

static int qterm_cmp(const void *a, const void *b) {
    const qterm *p = a, *q = b;
    if (p->kn != q->kn) return p->kn < q->kn ? -1 : 1;
    for (size_t j = p->kn; j--;)
        if (p->w[j] != q->w[j]) return p->w[j] < q->w[j] ? -1 : 1;
    return 0;
}

typedef struct { /* one part's terms, and their words */
    qterm *r;
    uint64_t *w;
    size_t count, used, cap;
} qterm_list;

static int qterm_words(qterm_list *l, const bigint *b) {
    if (l->used + b->n > l->cap) {
        size_t cap = 2 * l->cap + b->n + 64;
        uint64_t *w = realloc(l->w, cap * sizeof *w);
        if (!w) return EXACTREF_NOMEM;
        l->w = w;
        l->cap = cap;
    }
    for (size_t j = 0; j < b->n; j++) l->w[l->used + j] = b->w[j];
    l->used += b->n;
    return 0;
}

/* The term q added to l, K's words from the scratch k */
static int qterm_add(qterm_list *l, const rat *q, bigint *k) {
    qterm *r = &l->r[l->count];
    int64_t t = big_trailing(&q->den);
    int rc = big_shr(k, &q->den, t, 0);
    r->off = l->used;
    r->kn = k->n;
    r->nn = q->num.n;
    r->e = -t;
    r->neg = q->num.neg;
    if (rc || (rc = qterm_words(l, k)) || (rc = qterm_words(l, &q->num))) return rc;
    l->count++;
    return 0;
}

/* The pending parts (a mask) of element `at` from the exact sum of their copies' terms (proofs/divide.md, Summing
   the copies). Terms that share the odd part K of their denominators are added first, their numerators as dyadics,
   so that copies with one |y| (|y|^2 for complex values) cancel there whatever their signs; the groups, in the order
   of K, are then added in a balanced tree so that the fractions grow evenly: group j joins the partial sums as a
   binary counter's carry does. Every term of a pending part is finite. */
static int exact_tree(copies *s, int pending, unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size,
                      int rnd, int ovf, bigint *bits) {
    enum { LEVELS = 8 * sizeof(size_t) + 1 };
    qterm_list lists[2];
    rat st[LEVELS + 1]; /* the levels, then the carry */
    dyad acc, term;
    bigint num, den;
    for (int p = 0; p < 2; p++) {
        lists[p].r = NULL;
        lists[p].w = NULL;
        lists[p].count = lists[p].used = lists[p].cap = 0;
    }
    for (int l = 0; l <= LEVELS; l++) rat_init(&st[l]);
    dyad_init(&acc);
    dyad_init(&term);
    big_init(&num);
    big_init(&den);
    int rc = 0, last_neg[2] = {0, 0};
    for (int p = 0; !rc && p < s->parts; p++)
        if (pending >> p & 1 && !(lists[p].r = malloc((s->width ? s->width : 1) * sizeof *lists[p].r))) rc = EXACTREF_NOMEM;
    for (size_t c = 0; !rc && c < s->width; c++) {
        int finite;
        if ((rc = copy_term(s, ROUTE_TERMS, c, &finite))) break;
        for (int p = 0; !rc && p < s->parts; p++) {
            if (!(pending >> p & 1)) continue;
            last_neg[p] = s->k[BW_T + p].neg;
            rc = qterm_add(&lists[p], &s->k[BW_T + p].q, &num);
        }
    }
    for (int p = 0; !rc && p < s->parts; p++) {
        if (!(pending >> p & 1)) continue;
        qterm_list *l = &lists[p];
        for (size_t j = 0; j < l->count; j++) l->r[j].w = l->w + l->r[j].off;
        qsort(l->r, l->count, sizeof *l->r, qterm_cmp);
        size_t groups = 0;
        for (size_t j = 0; !rc && j < l->count;) {
            /* the group of terms over K = l->r[j]'s, its numerators summed exactly */
            size_t end = j;
            if ((rc = dyad_set_si(&acc, 0, 0))) break;
            for (; !rc && end < l->count && !qterm_cmp(&l->r[j], &l->r[end]); end++) {
                const qterm *r = &l->r[end];
                if (!(rc = dyad_words(&term, r->w + r->kn, r->nn, r->e))) {
                    term.m.neg = r->neg && term.m.n;
                    rc = dyad_add_exact(&acc, &acc, &term);
                }
            }
            if (rc || !acc.m.n) {
                j = end;
                continue;
            }
            /* N / K into the carry, then up the levels */
            if ((rc = dyad_words(&term, l->r[j].w, l->r[j].kn, 0)) || (rc = big_copy(&den, &term.m)) || (rc = big_copy(&num, &acc.m))) break;
            if (acc.e > 0) rc = big_shl(&num, &num, acc.e);
            else if (acc.e < 0) rc = big_shl(&den, &den, -acc.e);
            if (rc || (rc = rat_set(&st[LEVELS], &num, &den))) break;
            int lv = 0;
            for (; !rc && groups >> lv & 1; lv++) rc = rat_add(&st[LEVELS], &st[lv], &st[LEVELS]);
            if (!rc) rc = rat_copy(&st[lv], &st[LEVELS]);
            groups++;
            j = end;
        }
        rat *sum = &st[LEVELS];
        if (rc || (rc = rat_set_si(sum, 0))) break;
        for (int lv = 0; !rc && lv < LEVELS - 1; lv++)
            if (groups >> lv & 1) rc = rat_add(sum, sum, &st[lv]);
        if (rc) break;
        /* an exact zero is a sum's (reduction), or the one term's */
        int neg = sum->num.n ? sum->num.neg : s->reduction ? rnd == ROUND_TOWARD_NEGATIVE : last_neg[p];
        bigint mag = big_magnitude(&sum->num);
        rc = store_part(enc, flags, mids, at + (size_t)p, out, size, rnd, ovf, VALUE_FINITE, neg, &mag, &sum->den, bits);
    }
    for (int p = 0; p < 2; p++) {
        free(lists[p].r);
        free(lists[p].w);
    }
    for (int l = 0; l <= LEVELS; l++) rat_free(&st[l]);
    dyad_free(&acc);
    dyad_free(&term);
    big_free(&num);
    big_free(&den);
    return rc;
}

/* Element `at`'s parts from the sum over its copies of backward_term's terms: a part with a term that is
   not finite is the sum of those terms by IEEE 754's rules (the finite ones do not change it); the others
   are decided by bounds (refine), else summed exactly (exact_tree). grad_x's terms are bounded from g and
   y directly while every copy is finite with y not zero. */
static int sum_copies(copies *s, size_t first, unsigned char *enc, unsigned char *flags, unsigned char *mids, size_t at, const floatfmt *out, size_t size,
                      int rnd, int ovf, bigint *bits, bigint *other) {
    s->first = first;
    int pending = (1 << s->parts) - 1, applies = 0, rc = 0;
    if (!s->which && (rc = refine(s, s->parts == 1 ? ROUTE_REAL : ROUTE_COMPLEX, &pending, &applies, enc, flags, mids, at, out, size, rnd, ovf, bits, other)))
        return rc;
    if (!pending) return 0;
    if (!applies) {
        xval *acc = &s->k[BW_ACC];
        int seen = 0;
        for (size_t c = 0; !rc && c < s->width; c++) {
            int finite;
            if ((rc = copy_term(s, ROUTE_TERMS, c, &finite))) break;
            for (int p = 0; !rc && p < s->parts; p++) {
                if (finite >> p & 1) continue;
                rc = seen >> p & 1 ? x_op(&acc[p], '+', &acc[p], &s->k[BW_T + p]) : x_copy(&acc[p], &s->k[BW_T + p]);
                seen |= 1 << p;
            }
        }
        bigint none;
        big_init(&none);
        for (int p = 0; !rc && p < s->parts; p++)
            if (seen >> p & 1) rc = store_part(enc, flags, mids, at + (size_t)p, out, size, rnd, ovf, acc[p].kind, acc[p].neg, &none, &none, bits);
        pending &= ~seen;
        if (rc || !pending || (rc = refine(s, ROUTE_TERMS, &pending, &applies, enc, flags, mids, at, out, size, rnd, ovf, bits, other)) || !pending)
            return rc;
    }
    return exact_tree(s, pending, enc, flags, mids, at, out, size, rnd, ovf, bits);
}

/* The reference of a backward's gradient, elements i0 .. i1 - 1: each the exact sum over its
   `width` copies (the consecutive elements from i * width of g, x and y) of the term `which`
   names (backward_term), rounded once; per part the encoding and the exact entry. x, in the
   layout px, is NULL where the term has none. With reduction the element is a sum, whose exact
   zero is +0 (-0 when rounding toward -inf); else it is its one term, with that term's sign. */
int quotient_backward_reference(unsigned char *enc, unsigned char *flags, unsigned char *mids, int which, int parts, const partfmt *pg,
                                const unsigned char *g, int g_big, const partfmt *px, const unsigned char *x, int x_big, const partfmt *pf,
                                const unsigned char *y, int y_big, size_t width, int reduction, size_t i0, size_t i1, const floatfmt *out, size_t size, int rnd, int ovf) {
    value gv[2], xv[2], yv[2], y0;
    value *vals[] = {&gv[0], &gv[1], &xv[0], &xv[1], &yv[0], &yv[1], &y0};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    xval k[BW_COUNT];
    for (int s = 0; s < BW_COUNT; s++) rat_init(&k[s].q);
    dyad sum, t, den_d, cd[CD_COUNT];
    for (int s = 0; s < CD_COUNT; s++) dyad_init(&cd[s]);
    dyad_init(&sum);
    dyad_init(&t);
    dyad_init(&den_d);
    bigint num, den, bits;
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    size_t n = (size_t)parts;
    copies cs;
    cs.which = which;
    cs.parts = parts;
    cs.reduction = reduction;
    cs.pg = pg;
    cs.px = px;
    cs.pf = pf;
    cs.g = g;
    cs.x = x;
    cs.y = y;
    cs.g_big = g_big;
    cs.x_big = x_big;
    cs.y_big = y_big;
    cs.width = width;
    cs.gv = gv;
    cs.xv = xv;
    cs.yv = yv;
    cs.k = k;
    for (int j = 0; j < 3; j++) dyad_init(&cs.own[j]);
    for (int j = 0; j < 2; j++) dyad_init(&cs.t[j]);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t first = i * width;
        int direct = 0, kind = VALUE_FINITE, neg = 0;
        if (parts == 1 && width == 1 && which == 0) {
            /* one real quotient */
            if ((rc = part_read(&gv[0], pg, g, first, g_big)) || (rc = part_read(&yv[0], pf, y, first, y_big)) ||
                (rc = exact_quotient(&kind, &neg, &num, &den, &gv[0], &yv[0])))
                break;
            direct = 1;
        } else if (parts == 1 && width && which <= 2) {
            /* -(sum of g x) / y^2, -(sum of g) / y^2, or (sum of g) / y, where every copy is finite and has one nonzero y */
            direct = !(rc = part_read(&y0, pf, y, first, y_big)) && y0.kind == VALUE_FINITE && y0.v.m.n && !(rc = dyad_set_si(&sum, 0, 0));
            for (size_t c = 0; !rc && direct && c < width; c++) {
                if ((rc = part_read(&gv[0], pg, g, first + c, g_big)) || (rc = part_read(&yv[0], pf, y, first + c, y_big))) break;
                direct = gv[0].kind == VALUE_FINITE && yv[0].kind == VALUE_FINITE && !dyad_cmp(&yv[0].v, &y0.v);
                if (direct && which == 1) {
                    if ((rc = part_read(&xv[0], px, x, first + c, x_big))) break;
                    direct = xv[0].kind == VALUE_FINITE;
                    if (direct && !(rc = dyad_mul_exact(&t, &gv[0].v, &xv[0].v))) rc = dyad_add_exact(&sum, &sum, &t);
                } else if (direct) {
                    rc = dyad_add_exact(&sum, &sum, &gv[0].v);
                }
            }
            /* an exact zero takes a sum's sign (reduction); the fractions need not be in lowest terms (entry_ratio) */
            direct = direct && !rc && (sum.m.n || reduction);
            if (direct && which) {
                neg = !sum.m.neg;
                if (!(rc = dyad_mul_exact(&den_d, &y0.v, &y0.v))) rc = dyad_fraction(&num, &den, &sum, &den_d);
            } else if (direct) {
                neg = sum.m.neg != y0.v.m.neg;
                rc = dyad_fraction(&num, &den, &sum, &y0.v);
            }
        }
        if (rc) break;
        if (parts == 2 && width) {
            if ((rc = complex_direct(&direct, cd, which, pg, g, g_big, px, x, x_big, pf, y, y_big, first, width, gv, xv, yv))) break;
        }
        if (!direct) {
            rc = sum_copies(&cs, first, enc, flags, mids, (i - i0) * n, out, size, rnd, ovf, &bits, &num);
            continue;
        }
        for (size_t p = 0; !rc && p < n; p++) {
            if (parts == 2) {
                neg = cd[CD_NUM + p].m.neg;
                if ((rc = dyad_fraction(&num, &den, &cd[CD_NUM + p], &cd[CD_DEN]))) break;
            }
            if (reduction && kind == VALUE_FINITE && !num.n) neg = rnd == ROUND_TOWARD_NEGATIVE;
            rc = store_part(enc, flags, mids, (i - i0) * n + p, out, size, rnd, ovf, kind, neg, &num, &den, &bits);
        }
    }
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    for (int s = 0; s < BW_COUNT; s++) rat_free(&k[s].q);
    for (int j = 0; j < CD_COUNT; j++) dyad_free(&cd[j]);
    for (int j = 0; j < 3; j++) dyad_free(&cs.own[j]);
    for (int j = 0; j < 2; j++) dyad_free(&cs.t[j]);
    dyad_free(&sum);
    dyad_free(&t);
    dyad_free(&den_d);
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    return rc;
}

/* Complex sqrt's and rsqrt's backward formulas by IEEE 754's rules on exact values (proofs/sqrt.md
   and proofs/rsqrt.md, The backward, Special values), for the parts g of the output gradient and
   the two parts w of the forward's value, or of values with its signs, zeros and ratios. which 0:
   g / ((2 + 0 i) conj(w)); which 1: ((-1/2 + 0 i) g) conj((w w) w). Per part the kind, the sign and
   whether it is a zero. */
int complex_gradient_special(int *kinds, int *negs, int *zeros, int which, const value *g, const value *w) {
    xval k[BW_COUNT];
    for (int s = 0; s < BW_COUNT; s++) rat_init(&k[s].q);
    xval *G = &k[BW_G], *W = &k[BW_Q], *P = &k[BW_S], *Q = &k[BW_T], *C = &k[BW_ACC], *tmp = &k[BW_TMP];
    const xval *re, *im;
    int zero_rule, rc;
    if ((rc = x_of(&G[0], &g[0])) || (rc = x_of(&G[1], &g[1])) || (rc = x_of(&W[0], &w[0])) || (rc = x_of(&W[1], &w[1]))) goto done;
    C[0].kind = C[1].kind = VALUE_FINITE;
    C[0].neg = which;
    C[1].neg = 0;
    if ((rc = rat_set_si(&C[0].q, which ? -1 : 2)) || (rc = rat_set_si(&C[1].q, 0))) goto done;
    if (which == 0) {
        x_negate(&W[1]);
        if ((rc = complex_product(P, C, W, tmp)) || (rc = x_copy(&k[SM_A], &G[0])) || (rc = x_copy(&k[SM_B], &G[1])) || (rc = x_copy(&k[SM_C], &P[0])) ||
            (rc = x_copy(&k[SM_D], &P[1])) || (rc = smith_run(k, &zero_rule, NULL, 0)))
            goto done;
        re = &k[SM_RE];
        im = &k[SM_IM];
    } else {
        /* the factor -1 in place of -1/2: a power of two changes no kind, sign or zero */
        if ((rc = complex_product(P, W, W, tmp)) || (rc = complex_product(Q, P, W, tmp))) goto done;
        x_negate(&Q[1]);
        if ((rc = complex_product(P, C, G, tmp)) || (rc = complex_product(W, P, Q, tmp))) goto done;
        re = &W[0];
        im = &W[1];
    }
    kinds[0] = re->kind;
    kinds[1] = im->kind;
    negs[0] = re->neg;
    negs[1] = im->neg;
    zeros[0] = x_zero(re);
    zeros[1] = x_zero(im);
done:
    for (int s = 0; s < BW_COUNT; s++) rat_free(&k[s].q);
    return rc;
}

/* Smith's quotient x / y with every step rounded to the compute format, each product on its own
   (proofs/divide.md, The normal answer), for the four parts z = (a, b, c, d): its two parts
   rounded to out and stored at enc. */
int smith_normal_parts(unsigned char *enc, const value *z, const floatfmt *compute, int flush, const int64_t *emin, const floatfmt *out, size_t size,
                       int rnd, int ovf) {
    xval k[SM_COUNT];
    bigint bits;
    for (int s = 0; s < SM_COUNT; s++) rat_init(&k[s].q);
    big_init(&bits);
    int zero_rule, rc = smith(k, &zero_rule, z, compute, flush, emin);
    for (int part = 0; !rc && part < 2; part++) {
        const xval *v = &k[SM_RE + part];
        bigint mag = big_magnitude(&v->q.num);
        int below = 0; /* R3: the last rounding flushes a value below the output's threshold */
        if (flush && v->kind == VALUE_FINITE && (rc = ratio_flush_below(&below, &mag, &v->q.den, flush_emin(out, compute->emin)))) break;
        if (below) mag.n = 0;
        if (!(rc = encode_quotient(&bits, out, v->kind, v->neg, &mag, &v->q.den, rnd, ovf))) bytes_store(enc + (size_t)part * size, size, &bits);
    }
    for (int s = 0; s < SM_COUNT; s++) rat_free(&k[s].q);
    big_free(&bits);
    return rc;
}

/* c gains a dyadic value, with the sign flipped for flip */
int quotient_add_dyad(candidates *c, const dyad *x, int flip, bigint *num, bigint *den) {
    bigint mag = big_magnitude(&x->m);
    int rc = big_shl(num, &mag, x->e > 0 ? x->e : 0);
    if (!rc && !(rc = big_set_word(den, 1, 0))) rc = big_shl(den, den, x->e < 0 ? -x->e : 0);
    return rc ? rc : quotient_add_candidate(c, VALUE_FINITE, (x->m.neg != 0) != (flip != 0), num, den);
}

int quotient_add_special(candidates *c, int kind, int neg, bigint *num, bigint *den) {
    int rc = big_set_word(num, 0, 0);
    if (!rc) rc = big_set_word(den, 1, 0);
    return rc ? rc : quotient_add_candidate(c, kind, neg, num, den);
}

/* x read as the normal answer reads it: an integer converted to the format held, and with flush
   a value below its read threshold (part_flush_emin) read as a zero of its sign. */
int normal_reading(value *x, const partfmt *px, const floatfmt *held, const floatfmt *compute, int flush, bigint *bits) {
    int rc = 0;
    if (held && px->is_int && x->v.m.n && !(rc = encode_dyad(bits, held, &x->v, ROUND_NEAREST_EVEN, OVERFLOW_NAN))) rc = quotient_decode_value(x, held, bits);
    if (!rc) rc = value_flush(x, flush, part_flush_emin(px, compute->emin));
    return rc;
}

/* r = the special value of the kind and sign given, in the compute format */
int normal_special(value *r, int kind, int neg, const floatfmt *compute, bigint *bits) {
    bigint none;
    big_init(&none);
    int rc = floatfmt_encode(bits, compute, kind, neg, &none, 0, ROUND_NEAREST_EVEN, OVERFLOW_NAN);
    if (!rc) rc = quotient_decode_value(r, compute, bits);
    big_free(&none);
    return rc;
}

/* r = x rounded to the compute format to nearest even, with flush a subnormal result a zero */
int normal_round(value *r, const dyad *x, const floatfmt *compute, int flush, bigint *bits) {
    int rc = encode_dyad(bits, compute, x, ROUND_NEAREST_EVEN, OVERFLOW_NAN);
    if (!rc) rc = quotient_decode_value(r, compute, bits);
    /* R3: the value before the rounding is below 2**emin */
    if (!rc && flush && r->kind == VALUE_FINITE && r->v.m.n && x->m.n && flush_below(top_bit(x), compute->emin)) rc = dyad_set_si(&r->v, 0, 0);
    return rc;
}
