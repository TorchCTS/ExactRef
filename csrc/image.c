/* The exact-value operations (internal; proofs/foundations.md, Exact-value operations). Each function code's value at
   exact operands needs no rounding but remainder's one addition, so the reference is that value as the output format
   stores it. With earlier results as operands, each element's stored operands lie in boxes: the finite range of the
   earlier result's bounds and the non-finite values its flags allow. The bounds are the image of those boxes (Lemma Im:
   the box's ends, the values at the jumps and kinks inside it, and the one-sided limits there, an unattained limit
   moved to the next value of the format inside), joined with the values at a flush's zero readings (rules (a) to (c)),
   and measured from the reference (Lemma 3). The gradients are a mask times grad: the mask's values over the boxes and
   PyTorch's values at the kinks, ties, and NaN operands (Gradients of exact-value operations); the remainders' gradient
   in b is -grad k, k the exact integer quotient (remainder.md, Backward). */
#include <stdlib.h>

#include "exactref.h"

#define ZERO_PLUS 1  /* the zeros a stored zero, or a zero reading, may be */
#define ZERO_MINUS 2
#define MANY_JUMPS 3 /* Lemma Im, Many jumps: past this many jump points the whole range stands in */
#define DIRECT_SHIFT 65536 /* a remainder's exponent gap up to which the dividend is shifted whole (Lemma Rm2) */
#define ROUNDED_ONCE 2     /* finish's rounding of an exact real end to the output directly (1: also through the compute format) */

/* ---------------------------------------------------------------- values */

static int is_zero(const value *x) { return x->kind == VALUE_FINITE && !x->v.m.n; }

static void value_init_(value *x) {
    x->kind = VALUE_FINITE;
    x->neg = 0;
    dyad_init(&x->v);
}

static int value_copy_(value *r, const value *x) {
    r->kind = x->kind;
    r->neg = x->neg;
    return dyad_copy(&r->v, &x->v);
}

/* r = the finite d, a zero taking the sign zneg */
static int value_dyad(value *r, const dyad *d, int zneg) {
    r->kind = VALUE_FINITE;
    r->neg = d->m.n ? d->m.neg : zneg;
    return dyad_copy(&r->v, d);
}

static int value_int(value *r, int64_t n) {
    r->kind = VALUE_FINITE;
    r->neg = n < 0;
    return dyad_set_si(&r->v, n, 0);
}

static int value_special(value *r, int kind, int neg) {
    r->kind = kind;
    r->neg = neg;
    return dyad_set_si(&r->v, 0, 0);
}

/* The order of two values that are not NaN, extended by the infinities; +0 and -0 are equal. */
static int xcmp(const value *a, const value *b) {
    int ra = a->kind == VALUE_INFINITE ? (a->neg ? -1 : 1) : 0, rb = b->kind == VALUE_INFINITE ? (b->neg ? -1 : 1) : 0;
    if (ra || rb) return ra < rb ? -1 : ra > rb;
    return dyad_cmp(&a->v, &b->v);
}

/* The order of the finite d and the value t (not NaN). */
static int dcmpv(const dyad *d, const value *t) {
    if (t->kind == VALUE_INFINITE) return t->neg ? 1 : -1;
    return dyad_cmp(d, &t->v);
}

/* The truth value of x: x != 0 (an infinity and NaN are true). */
static int truth(const value *x) { return !is_zero(x); }

/* r = x rounded to an integer in the direction rnd (round_integer's codes). */
static int to_integer(dyad *r, const dyad *x, int rnd) {
    if (x->e >= 0 || !x->m.n) return dyad_copy(r, x);
    bigint den;
    big_init(&den);
    int rc = big_set_word(&den, 1, 0);
    if (!rc) rc = big_shl(&den, &den, -x->e);
    if (!rc) rc = round_integer(&r->m, &x->m, &den, rnd);
    r->e = 0;
    big_free(&den);
    return rc;
}

/* r = the largest value of f below 2**e (e above f's least exponent). */
static int below_power(dyad *r, const floatfmt *f, int64_t e) {
    int64_t step = (e - 1 < f->emin ? f->emin : e - 1) - f->man_bits;
    dyad s;
    dyad_init(&s);
    int rc = dyad_set_si(r, 1, e);
    if (!rc) rc = dyad_set_si(&s, -1, step);
    if (!rc) rc = dyad_add_exact(r, r, &s);
    dyad_free(&s);
    return rc;
}

/* r = a mod b for a >= 0 and b > 0 (*q the quotient when q is not NULL). */
static int mod_of(bigint *r, bigint *q_out, const bigint *a, const bigint *b) {
    bigint q, t;
    big_init(&q);
    big_init(&t);
    int exact, rc = big_divmod(&q, &exact, a, b);
    if (!rc) rc = big_mul(&t, &q, b);
    if (!rc) {
        t.neg = t.n != 0;
        rc = big_add(r, a, &t);
    }
    if (!rc && q_out) rc = big_copy(q_out, &q);
    big_free(&q);
    big_free(&t);
    return rc;
}

/* m = |a| mod |b| for finite a and b != 0, and *odd the parity of trunc(|a| / |b|) (proofs/remainder.md, Lemma Rm2:
   the power 2**(i - j) taken modulo 2 B by squaring past DIRECT_SHIFT bits, so that the work stays bounded). */
static int exact_mod(dyad *m, int *odd, const dyad *a, const dyad *b) {
    bigint A = big_magnitude(&a->m), B = big_magnitude(&b->m), t, u, twoB, p, q;
    bigint *bigs[] = {&t, &u, &twoB, &p, &q};
    for (size_t k = 0; k < sizeof bigs / sizeof *bigs; k++) big_init(bigs[k]);
    int rc = 0;
    *odd = 0;
    if (!A.n) {
        rc = dyad_set_si(m, 0, 0);
    } else if (a->e >= b->e) {
        int64_t d = a->e - b->e;
        if (!(rc = big_shl(&twoB, &B, 1))) {
            if (d <= DIRECT_SHIFT) {
                if (!(rc = big_shl(&t, &A, d))) rc = mod_of(&u, NULL, &t, &twoB);
            } else {
                /* 2**d mod 2 B by squaring and multiplying, then A times it */
                if (!(rc = big_set_word(&p, 1, 0)) && !(rc = big_set_word(&q, 2, 0)) && !(rc = mod_of(&q, NULL, &q, &twoB))) {
                    for (int64_t k = 62; !rc && k >= 0; k--) {
                        if ((rc = big_mul(&t, &p, &p)) || (rc = mod_of(&p, NULL, &t, &twoB))) break;
                        if ((d >> k) & 1 && (!(rc = big_mul(&t, &p, &q)))) rc = mod_of(&p, NULL, &t, &twoB);
                    }
                }
                if (!rc && !(rc = mod_of(&t, NULL, &A, &twoB)) && !(rc = big_mul(&u, &t, &p))) rc = mod_of(&u, NULL, &u, &twoB);
            }
        }
        if (!rc) {
            *odd = big_cmp_mag(&u, &B) >= 0;
            if (*odd) {
                bigint nb = B;
                nb.neg = 1;
                rc = big_add(&u, &u, &nb);
            }
        }
        if (!rc) rc = dyad_from_big(m, &u, b->e);
    } else {
        int64_t d = b->e - a->e;
        if (d > big_bits(&A) + 1) {
            rc = dyad_from_big(m, &A, a->e);
        } else if (!(rc = big_shl(&t, &B, d)) && !(rc = mod_of(&u, &q, &A, &t))) {
            *odd = big_bit(&q, 0);
            rc = dyad_from_big(m, &u, a->e);
        }
    }
    m->m.neg = 0;
    for (size_t k = 0; k < sizeof bigs / sizeof *bigs; k++) big_free(bigs[k]);
    return rc;
}

/* r = a's remainder by b for code IM_FMOD, IM_REMAINDER (before its rounding) or IM_IEEE_REMAINDER, finite a and
   finite b != 0, exactly (proofs/remainder.md, The reference output). */
static int remainder_value(value *r, int code, const value *a, const value *b) {
    dyad m, t;
    dyad_init(&m);
    dyad_init(&t);
    int odd, rc = exact_mod(&m, &odd, &a->v, &b->v);
    if (!rc && code == IM_IEEE_REMAINDER && m.m.n) {
        /* k + 1 where 2 m > |b|, or at the tie where k is odd: s_a (m - |b|) */
        dyad bm = b->v;
        bm.m.neg = 0;
        if (!(rc = dyad_copy(&t, &m)) && !(rc = dyad_shift(&t, 1))) {
            int c = dyad_cmp(&t, &bm);
            if (c > 0 || (c == 0 && odd)) {
                bm.m.neg = 1;
                rc = dyad_add_exact(&m, &m, &bm);
            }
        }
    }
    if (!rc && a->neg && m.m.n) m.m.neg = !m.m.neg;
    if (!rc) rc = value_dyad(r, &m, a->neg);
    if (!rc && code == IM_REMAINDER && m.m.n && (m.m.neg != b->neg)) {
        /* fmod and b of opposite signs: m_s + b */
        if (!(rc = dyad_add_exact(&t, &m, &b->v))) rc = value_dyad(r, &t, 0);
    }
    dyad_free(&m);
    dyad_free(&t);
    return rc;
}

/* r = the remainder by IEEE 754's rules on the special values (proofs/remainder.md, Zero divisors and infinities). */
static int remainder_of(value *r, int code, const value *a, const value *b) {
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN || a->kind == VALUE_INFINITE || is_zero(b)) return value_special(r, VALUE_NAN, 0);
    if (b->kind == VALUE_INFINITE) {
        /* a finite: a, but remainder's addition gives the infinity where a is nonzero with the other sign */
        if (code == IM_REMAINDER && a->v.m.n && a->neg != b->neg) return value_special(r, VALUE_INFINITE, b->neg);
        return value_copy_(r, a);
    }
    if (is_zero(a)) return value_copy_(r, a);
    return remainder_value(r, code, a, b);
}

/* r = maximum (or minimum, with min) of a and b, NaN where either is; zeros of opposite signs give IEEE 754-2019's
   +0 for a maximum and -0 for a minimum. */
static int extreme_of(value *r, const value *a, const value *b, int min) {
    if (a->kind == VALUE_NAN) return value_copy_(r, a);
    if (b->kind == VALUE_NAN) return value_copy_(r, b);
    int c = xcmp(a, b);
    if (c == 0 && is_zero(a)) return value_special(r, VALUE_FINITE, min ? (a->neg || b->neg) : (a->neg && b->neg));
    return value_copy_(r, (c > 0) != min ? a : b);
}

/* ---------------------------------------------------------------- operands */

typedef struct {   /* one element of an operand: its value and the values a stored element may take */
    value v;       /* the value (the reference's) */
    int exact;     /* the stored value is v itself, with its zero's sign */
    int snan;      /* v is a signaling NaN */
    int is_int;    /* the values are integers (no flush, no -0) */
    int any;       /* finite stored values: [lo, hi] */
    dyad lo, hi;
    int zeros;     /* where 0 is in [lo, hi]: ZERO_PLUS, ZERO_MINUS, the zeros a stored one may be */
    int flags;     /* the non-finite stored values: FLAG_PLUS_INF, FLAG_MINUS_INF, FLAG_NAN */
    int fz;        /* with a flush: the zero readings, ZERO_PLUS for stored values in (0, t), ZERO_MINUS in (-t, 0) */
    dyad flo, fhi; /* those stored values' hull with 0 (rule (c)) */
} ibox;

static void ibox_init(ibox *b) {
    value_init_(&b->v);
    dyad_init(&b->lo);
    dyad_init(&b->hi);
    dyad_init(&b->flo);
    dyad_init(&b->fhi);
    b->exact = b->snan = b->is_int = b->any = b->zeros = b->flags = b->fz = 0;
}

static void ibox_free(ibox *b) {
    dyad_free(&b->v.v);
    dyad_free(&b->lo);
    dyad_free(&b->hi);
    dyad_free(&b->flo);
    dyad_free(&b->fhi);
}

/* The flag of a non-finite value. */
static int flag_of(const value *x) { return x->kind == VALUE_NAN ? FLAG_NAN : x->kind == VALUE_INFINITE ? (x->neg ? FLAG_MINUS_INF : FLAG_PLUS_INF) : 0; }

/* v = element i of the operand (its element 0 where it has one), *snan whether it is a signaling NaN: a NaN of an
   IEEE format whose quiet bit, the significand's top bit, is clear (a format with one NaN encoding has none). */
static int read_value(value *v, int *snan, const im_operand *o, size_t i) {
    size_t k = o->count == 1 ? 0 : i;
    int rc = part_read(v, &o->p, o->data, k, o->big);
    if (!rc && !v->v.m.n) v->v.e = 0;
    *snan = 0;
    if (!rc && !o->p.is_int && v->kind == VALUE_NAN && o->p.f.special == SPECIAL_IEEE) {
        bigint bits;
        big_init(&bits);
        size_t size = part_size(&o->p);
        if (!(rc = bytes_load(&bits, o->data + k * size, size, o->big))) *snan = !big_bit(&bits, o->p.f.man_bits - 1);
        big_free(&bits);
    }
    return rc;
}

/* v = element i as normal accumulation reads it: with a flush, a value below the read threshold is a zero of its sign
   (foundations.md, Flush to zero between formats, R3). */
static int read_normal(value *v, const im_operand *o, size_t i, int flush) {
    int snan, rc = read_value(v, &snan, o, i);
    if (!rc && flush && o->has_emin && !o->p.is_int) rc = value_flush(v, 1, o->emin);
    return rc;
}

/* The conversions of the integer n into the operand's float format, directly and through float32 (Integers read in a
   floating-point format): their finite values join [lo, hi] (an empty one where !*any), their infinities the flags. */
static int conversions(int *any, dyad *lo, dyad *hi, int *flags, const im_operand *o, const dyad *n) {
    static const int64_t bias32 = 127;
    floatfmt f32;
    bigint bits;
    value c;
    big_init(&bits);
    value_init_(&c);
    int rc = floatfmt_set(&f32, 8, 23, SPECIAL_IEEE, &bias32, 1);
    f32.nan[0] = f32.nan[1] = NULL;
    for (int path = 0; !rc && path < 1 + o->through; path++) {
        if ((rc = encode_dyad(&bits, path ? &f32 : &o->cf, n, ROUND_NEAREST_EVEN, OVERFLOW_IEEE))) break;
        if (path && ((rc = floatfmt_decode(&c.kind, &c.neg, &c.v.m, &c.v.e, &f32, &bits)) ||
                     (c.kind == VALUE_FINITE && (c.v.m.neg = c.neg && c.v.m.n, rc = encode_dyad(&bits, &o->cf, &c.v, ROUND_NEAREST_EVEN, OVERFLOW_IEEE)))))
            break;
        if (c.kind == VALUE_INFINITE && path) {
            *flags |= c.neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
            continue;
        }
        if ((rc = floatfmt_decode(&c.kind, &c.neg, &c.v.m, &c.v.e, &o->cf, &bits))) break;
        c.v.m.neg = c.neg && c.v.m.n;
        if (c.kind != VALUE_FINITE) {
            *flags |= c.neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
            continue;
        }
        if (!*any || dyad_cmp(&c.v, lo) < 0) rc = dyad_copy(lo, &c.v);
        if (!rc && (!*any || dyad_cmp(&c.v, hi) > 0)) rc = dyad_copy(hi, &c.v);
        *any = 1;
    }
    big_free(&bits);
    dyad_free(&c.v);
    return rc;
}

/* b = element i of the operand with the values a stored element may take: an exact value itself; an earlier result's
   finite range and flags; an integer read in a float format, the integers and their conversions (Integers read in a
   floating-point format); and with flush the zero readings of values below the read threshold (Flush to zero, (a)). */
static int read_box(ibox *b, const im_operand *o, size_t i, int flush) {
    size_t k = o->count == 1 ? 0 : i;
    int rc = read_value(&b->v, &b->snan, o, i);
    b->exact = !o->low;
    b->is_int = o->p.is_int && !o->conv;
    b->any = b->zeros = b->flags = b->fz = 0;
    if (rc) return rc;
    if (o->low) {
        value l, h;
        value_init_(&l);
        value_init_(&h);
        rc = part_read(&l, &o->p, o->low, k, o->low_big);
        if (!rc) rc = part_read(&h, &o->p, o->high, k, o->high_big);
        if (!rc && l.kind == VALUE_FINITE && h.kind == VALUE_FINITE) {
            b->any = 1;
            if (!(rc = dyad_copy(&b->lo, &l.v))) rc = dyad_copy(&b->hi, &h.v);
        }
        b->flags = o->flags ? o->flags[k] & FLAG_ALL : 0;
        dyad_free(&l.v);
        dyad_free(&h.v);
    } else if (b->v.kind == VALUE_FINITE) {
        b->any = 1;
        if (!(rc = dyad_copy(&b->lo, &b->v.v))) rc = dyad_copy(&b->hi, &b->v.v);
    } else {
        b->flags = flag_of(&b->v);
    }
    if (rc) return rc;
    if (o->p.is_int && o->conv && b->any) {
        /* the integers' conversions join them: n is the reference's, the conversions an implementation's */
        dyad lo, hi;
        dyad_init(&lo);
        dyad_init(&hi);
        int any = 1, flags = 0;
        if (!(rc = dyad_copy(&lo, &b->lo)) && !(rc = dyad_copy(&hi, &b->hi)) && !(rc = conversions(&any, &lo, &hi, &flags, o, &b->lo)))
            rc = conversions(&any, &lo, &hi, &flags, o, &b->hi);
        if (!rc && (dyad_cmp(&lo, &b->lo) || dyad_cmp(&hi, &b->hi) || flags)) b->exact = 0;
        if (!rc && !(rc = dyad_copy(&b->lo, &lo))) rc = dyad_copy(&b->hi, &hi);
        b->flags |= flags;
        dyad_free(&lo);
        dyad_free(&hi);
    }
    if (rc || !b->any) return rc;
    if (dyad_sign(&b->lo) <= 0 && dyad_sign(&b->hi) >= 0)
        b->zeros = b->exact ? (b->v.neg ? ZERO_MINUS : ZERO_PLUS) : (o->p.is_int ? ZERO_PLUS : ZERO_PLUS | ZERO_MINUS);
    if (flush && o->has_emin && !o->p.is_int) {
        /* rule (a): the stored values in (-t, t) read as zeros of their signs; rule (c): their hull with 0 */
        dyad t, nt, below;
        dyad_init(&t);
        dyad_init(&nt);
        dyad_init(&below);
        if (!(rc = dyad_set_si(&t, 1, o->emin)) && !(rc = dyad_set_si(&nt, -1, o->emin)) && !(rc = below_power(&below, &o->p.f, o->emin)) &&
            !(rc = dyad_set_si(&b->flo, 0, 0)) && !(rc = dyad_set_si(&b->fhi, 0, 0))) {
            if (dyad_sign(&b->hi) > 0 && dyad_cmp(&b->lo, &t) < 0) {
                b->fz |= ZERO_PLUS;
                rc = dyad_copy(&b->fhi, dyad_cmp(&b->hi, &below) < 0 ? &b->hi : &below);
            }
            if (!rc && dyad_sign(&b->lo) < 0 && dyad_cmp(&b->hi, &nt) > 0) {
                b->fz |= ZERO_MINUS;
                if (!(rc = dyad_neg(&below, &below))) rc = dyad_copy(&b->flo, dyad_cmp(&b->lo, &below) > 0 ? &b->lo : &below);
            }
        }
        dyad_free(&t);
        dyad_free(&nt);
        dyad_free(&below);
    }
    return rc;
}

/* b = the exact zero, as relu's and abs's second operand. */
static int zero_box(ibox *b) {
    int rc = value_special(&b->v, VALUE_FINITE, 0);
    b->exact = b->any = 1;
    b->snan = b->is_int = b->flags = b->fz = 0;
    b->zeros = ZERO_PLUS;
    if (!rc) rc = dyad_set_si(&b->lo, 0, 0);
    if (!rc) rc = dyad_set_si(&b->hi, 0, 0);
    return rc;
}

/* r = -x: each value and stored value negated. */
static int negated_box(ibox *r, const ibox *x) {
    int rc = value_copy_(&r->v, &x->v);
    r->v.neg = !x->v.neg;
    if (!rc) rc = dyad_neg(&r->v.v, &x->v.v);
    r->exact = x->exact;
    r->snan = x->snan;
    r->is_int = x->is_int;
    r->any = x->any;
    r->zeros = (x->zeros & ZERO_PLUS ? ZERO_MINUS : 0) | (x->zeros & ZERO_MINUS ? ZERO_PLUS : 0);
    r->flags = (x->flags & FLAG_NAN) | (x->flags & FLAG_PLUS_INF ? FLAG_MINUS_INF : 0) | (x->flags & FLAG_MINUS_INF ? FLAG_PLUS_INF : 0);
    r->fz = (x->fz & ZERO_PLUS ? ZERO_MINUS : 0) | (x->fz & ZERO_MINUS ? ZERO_PLUS : 0);
    if (!rc) rc = dyad_neg(&r->lo, &x->hi);
    if (!rc) rc = dyad_neg(&r->hi, &x->lo);
    if (!rc) rc = dyad_neg(&r->flo, &x->fhi);
    if (!rc) rc = dyad_neg(&r->fhi, &x->flo);
    return rc;
}

/* ---------------------------------------------------------------- the value of each code */

/* The bits of the integer x in its format's two's complement (itemsize bytes), as a word. */
static int int_word(uint64_t *w, const dyad *x, const partfmt *p) {
    bigint bits;
    big_init(&bits);
    int fits, rc = intfmt_encode(&bits, &fits, &x->m, p->itemsize, p->is_signed, INT_OVERFLOW_WRAP);
    *w = bits.n ? bits.w[0] : 0;
    big_free(&bits);
    return rc;
}

/* r = the integer of the format p whose bits are w. */
static int word_int(value *r, uint64_t w, const partfmt *p) {
    bigint bits;
    big_init(&bits);
    int rc = big_set_word(&bits, w, 0);
    r->kind = VALUE_FINITE;
    r->v.e = 0;
    if (!rc) rc = intfmt_decode(&r->v.m, &bits, p->itemsize, p->is_signed);
    r->neg = r->v.m.neg;
    big_free(&bits);
    return rc;
}

static int popcount64(uint64_t w) {
    int n = 0;
    for (; w; w &= w - 1) n++;
    return n;
}

/* r = the exact value of code at a (nops values; ops gives their formats); rnd is the output's rounding, which sets
   the sign of frac's zero (IEEE 754's x - x). */
static int im_eval(value *r, int code, const value *a, const int *snan, const im_operand *ops, int rnd) {
    const value *x = &a[0];
    int rc = 0, is_int = ops[0].p.is_int && !ops[0].conv;
    switch (code) {
    case IM_NEGATIVE:
        if ((rc = value_copy_(r, x))) return rc;
        r->neg = !x->neg;
        return dyad_neg(&r->v, &x->v);
    case IM_ABS:
        if ((rc = value_copy_(r, x))) return rc;
        r->neg = 0;
        r->v.m.neg = 0;
        return 0;
    case IM_SIGN:
        if (x->kind == VALUE_NAN || is_zero(x)) return value_int(r, 0);
        return value_int(r, x->neg ? -1 : 1);
    case IM_FLOOR:
    case IM_CEIL:
    case IM_TRUNC:
    case IM_ROUND:
    case IM_ROUND_AWAY: {
        static const int modes[] = {ROUND_TOWARD_NEGATIVE, ROUND_TOWARD_POSITIVE, ROUND_TOWARD_ZERO, ROUND_NEAREST_EVEN, ROUND_NEAREST_AWAY};
        if ((rc = value_copy_(r, x)) || x->kind != VALUE_FINITE) return rc;
        if ((rc = to_integer(&r->v, &x->v, modes[code - IM_FLOOR]))) return rc;
        r->neg = r->v.m.n ? r->v.m.neg : x->neg; /* a zero result takes x's sign */
        return 0;
    }
    case IM_FRAC:
    case IM_MODF_FRAC: {
        if (x->kind == VALUE_NAN) return value_copy_(r, x);
        if (x->kind == VALUE_INFINITE) return code == IM_FRAC ? value_special(r, VALUE_NAN, 0) : value_special(r, VALUE_FINITE, x->neg);
        dyad t;
        dyad_init(&t);
        if (!(rc = to_integer(&t, &x->v, ROUND_TOWARD_ZERO)) && !(rc = dyad_neg(&t, &t)) && !(rc = dyad_add_exact(&t, &x->v, &t)))
            rc = value_dyad(r, &t, code == IM_MODF_FRAC ? x->neg : (!is_int && rnd == ROUND_TOWARD_NEGATIVE));
        dyad_free(&t);
        return rc;
    }
    case IM_RELU:
        if (x->kind == VALUE_NAN) return value_copy_(r, x);
        if ((x->kind == VALUE_INFINITE && !x->neg) || (x->kind == VALUE_FINITE && dyad_sign(&x->v) > 0)) return value_copy_(r, x);
        return value_int(r, 0);
    case IM_SIGNBIT:
        return value_int(r, x->neg);
    case IM_ISNAN:
        return value_int(r, x->kind == VALUE_NAN);
    case IM_ISINF:
        return value_int(r, x->kind == VALUE_INFINITE);
    case IM_ISFINITE:
        return value_int(r, x->kind == VALUE_FINITE);
    case IM_ISPOSINF:
        return value_int(r, x->kind == VALUE_INFINITE && !x->neg);
    case IM_ISNEGINF:
        return value_int(r, x->kind == VALUE_INFINITE && x->neg);
    case IM_ISNORMAL:
    case IM_ISSUBNORMAL: {
        if (is_int) return value_int(r, code == IM_ISNORMAL && x->v.m.n);
        if (x->kind != VALUE_FINITE || !x->v.m.n) return value_int(r, 0);
        int normal = top_bit(&x->v) >= ops[0].p.f.emin;
        return value_int(r, code == IM_ISNORMAL ? normal : !normal);
    }
    case IM_ISINTEGER:
        if (x->kind != VALUE_FINITE) return value_int(r, 0);
        return value_int(r, !x->v.m.n || x->v.e + big_trailing(&x->v.m) >= 0);
    case IM_TRUTH:
        return value_int(r, truth(x));
    case IM_NOT:
        return value_int(r, !truth(x));
    case IM_IDENTITY:
        return value_copy_(r, x);
    case IM_POPCOUNT:
    case IM_BITNOT: {
        uint64_t w;
        if ((rc = int_word(&w, &x->v, &ops[0].p))) return rc;
        if (code == IM_POPCOUNT) return value_int(r, popcount64(w));
        uint64_t mask = ops[0].p.itemsize >= 8 ? ~(uint64_t)0 : (((uint64_t)1 << (8 * ops[0].p.itemsize)) - 1);
        return word_int(r, ~w & mask, &ops[0].p);
    }
    case IM_CLIP:
    case IM_CLIP_TENSOR: {
        value t;
        value_init_(&t);
        rc = value_copy_(&t, x);
        /* the max step, then the min step */
        for (int s = 1; !rc && s <= 2; s++)
            if (ops[s].data && !(rc = extreme_of(r, &t, &a[s], s == 2))) rc = value_copy_(&t, r);
        if (!rc) rc = value_copy_(r, &t);
        dyad_free(&t.v);
        return rc;
    }
    case IM_THRESHOLD:
        if (x->kind == VALUE_NAN) return value_copy_(r, x);
        return value_copy_(r, xcmp(x, &a[1]) > 0 ? x : &a[2]);
    case IM_HARDSHRINK: {
        if (x->kind == VALUE_NAN) return value_copy_(r, x);
        value nl;
        value_init_(&nl);
        int band = 0;
        if (!(rc = value_copy_(&nl, &a[1]))) {
            nl.neg = !nl.neg;
            if (!(rc = dyad_neg(&nl.v, &a[1].v))) band = xcmp(&nl, x) <= 0 && xcmp(x, &a[1]) <= 0;
        }
        dyad_free(&nl.v);
        if (rc) return rc;
        return band ? value_int(r, 0) : value_copy_(r, x);
    }
    case IM_MAXIMUM:
    case IM_MINIMUM:
        return extreme_of(r, x, &a[1], code == IM_MINIMUM);
    case IM_FMAX:
    case IM_FMIN:
        /* IEEE 754-2019's maximumNumber and minimumNumber, a signaling NaN included (Decision 2) */
        if (x->kind == VALUE_NAN && a[1].kind != VALUE_NAN) return value_copy_(r, &a[1]);
        if (a[1].kind == VALUE_NAN && x->kind != VALUE_NAN) return value_copy_(r, x);
        (void)snan;
        return extreme_of(r, x, &a[1], code == IM_FMIN);
    case IM_COPYSIGN:
        if ((rc = value_copy_(r, x))) return rc;
        r->neg = a[1].neg;
        r->v.m.neg = r->neg && r->v.m.n;
        return 0;
    case IM_HEAVISIDE:
        if (x->kind == VALUE_NAN) return value_int(r, 0);
        if (is_zero(x)) return value_copy_(r, &a[1]);
        return value_int(r, !x->neg);
    case IM_EQ:
    case IM_NE:
    case IM_LT:
    case IM_LE:
    case IM_GT:
    case IM_GE:
    case IM_UNORDERED: {
        int nan = x->kind == VALUE_NAN || a[1].kind == VALUE_NAN, c = nan ? 0 : xcmp(x, &a[1]), t;
        switch (code) {
        case IM_EQ: t = !nan && c == 0; break;
        case IM_NE: t = nan || c != 0; break;
        case IM_LT: t = !nan && c < 0; break;
        case IM_LE: t = !nan && c <= 0; break;
        case IM_GT: t = !nan && c > 0; break;
        case IM_GE: t = !nan && c >= 0; break;
        default: t = nan; break;
        }
        return value_int(r, t);
    }
    case IM_AND:
        return value_int(r, truth(x) && truth(&a[1]));
    case IM_OR:
        return value_int(r, truth(x) || truth(&a[1]));
    case IM_XOR:
        return value_int(r, truth(x) != truth(&a[1]));
    case IM_BITAND:
    case IM_BITOR:
    case IM_BITXOR: {
        uint64_t u, w;
        if ((rc = int_word(&u, &x->v, &ops[0].p)) || (rc = int_word(&w, &a[1].v, &ops[0].p))) return rc;
        return word_int(r, code == IM_BITAND ? u & w : code == IM_BITOR ? u | w : u ^ w, &ops[0].p);
    }
    case IM_FMOD:
    case IM_REMAINDER:
    case IM_IEEE_REMAINDER:
        if (is_int && is_zero(&a[1])) return EXACTREF_ZERO_DIVISION;
        return remainder_of(r, code, x, &a[1]);
    case IM_WHERE:
        return value_copy_(r, truth(x) ? &a[1] : &a[2]);
    case IM_FDIM:
        /* C99's fdim: the exact x - y where x > y (rounded once when stored), +0 where x <= y, NaN for a NaN operand */
        if (x->kind == VALUE_NAN || a[1].kind == VALUE_NAN) return value_special(r, VALUE_NAN, 0);
        if (xcmp(x, &a[1]) <= 0) return value_special(r, VALUE_FINITE, 0);
        if (x->kind == VALUE_INFINITE || a[1].kind == VALUE_INFINITE) return value_special(r, VALUE_INFINITE, 0);
        if ((rc = value_special(r, VALUE_FINITE, 0)) || (rc = dyad_neg(&r->v, &a[1].v))) return rc;
        return dyad_add_exact(&r->v, &x->v, &r->v);
    default:
        return EXACTREF_INTERNAL;
    }
}

/* bits = the encoding of r in the output (an integer one raising past its range with the error mode). */
static int encode_out(bigint *bits, const value *r, const im_out *out) {
    if (out->is_bool) return big_set_word(bits, r->v.m.n != 0, 0);
    if (out->p.is_int) {
        int fits, rc = intfmt_encode(bits, &fits, &r->v.m, out->p.itemsize, out->p.is_signed, out->ovf);
        return rc ? rc : fits ? 0 : EXACTREF_INT_OVERFLOW;
    }
    bigint a = big_magnitude(&r->v.m);
    return floatfmt_encode(bits, &out->p.f, r->kind, r->neg, &a, r->v.e, out->rnd, out->ovf);
}

/* Stores element k's encoding and, with mids, its exact entry. */
static int store_out(unsigned char *enc, unsigned char *eflags, unsigned char *mids, size_t k, const value *r, const im_out *out, bigint *bits) {
    int rc = encode_out(bits, r, out);
    if (rc) return rc;
    size_t size = part_size(&out->p);
    bytes_store(enc + k * size, size, bits);
    if (!mids) return 0;
    entry e;
    bigint a = big_magnitude(&r->v.m);
    if ((rc = entry_value(&e, r->kind, r->neg, &a, r->v.e))) return rc;
    eflags[k] = e.flag;
    for (int b = 0; b < ENTRY_WIDTH; b++) mids[k * ENTRY_WIDTH + b] = e.mid[b];
    return 0;
}

/* With a flush, a float result below the output's threshold 2**emin is a zero of its sign (R3). */
static int flush_result(value *r, const im_out *out, int readings) {
    if (!readings || !out->flush || out->p.is_int || out->is_bool) return 0;
    return value_flush(r, 1, out->emin);
}

/* r rounded to the compute format to nearest: fdim's difference in its normal answer, subtract's (minmax.md). */
static int to_compute(value *r, const im_out *out) {
    if (r->kind != VALUE_FINITE || out->p.is_int || out->is_bool) return 0;
    bigint bits;
    big_init(&bits);
    int rc = encode_dyad(&bits, &out->compute, &r->v, ROUND_NEAREST_EVEN, OVERFLOW_IEEE);
    if (!rc) rc = floatfmt_decode(&r->kind, &r->neg, &r->v.m, &r->v.e, &out->compute, &bits);
    if (!rc) r->v.m.neg = r->neg && r->v.m.n;
    big_free(&bits);
    return rc;
}

/* The reference of elements i0 .. i1 - 1 (encodings, and with mids the exact entries); with readings, the normal answer:
   the operands as normal accumulation reads them (a flush's zeros, R3) and a result below the output's threshold a zero. */
int image_reference(unsigned char *enc, unsigned char *eflags, unsigned char *mids, int code, int nops, const im_operand *ops, size_t i0,
                    size_t i1, const im_out *out, int readings) {
    value a[3], r;
    int snan[3] = {0, 0, 0};
    for (int s = 0; s < 3; s++) value_init_(&a[s]);
    value_init_(&r);
    bigint bits;
    big_init(&bits);
    int rc = nops < 1 || nops > 3 ? EXACTREF_INTERNAL : 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        for (int s = 0; !rc && s < nops; s++)
            if (ops[s].data) rc = readings ? read_normal(&a[s], &ops[s], i, out->flush) : read_value(&a[s], &snan[s], &ops[s], i);
        if (!rc) rc = im_eval(&r, code, a, snan, ops, out->rnd);
        if (!rc && readings && code == IM_FDIM) rc = to_compute(&r, out);
        if (!rc) rc = flush_result(&r, out, readings);
        if (!rc) rc = store_out(enc, eflags, mids, i - i0, &r, out, &bits);
    }
    for (int s = 0; s < 3; s++) dyad_free(&a[s].v);
    dyad_free(&r.v);
    big_free(&bits);
    return rc;
}

/* ---------------------------------------------------------------- output sets */

typedef struct {   /* the values an output element may take: Lemma Im's S as its hull */
    int any;       /* finite values: [lo, hi] */
    dyad lo, hi;
    int lo_lim;    /* lo is a one-sided limit approached from above that no member attains (moved up when finished) */
    int hi_lim;    /* hi likewise, approached from below */
    int flags;     /* the non-finite values */
} oset;

static void os_init(oset *o) {
    o->any = o->lo_lim = o->hi_lim = o->flags = 0;
    dyad_init(&o->lo);
    dyad_init(&o->hi);
}

static void os_free(oset *o) {
    dyad_free(&o->lo);
    dyad_free(&o->hi);
}

static void os_clear(oset *o) { o->any = o->lo_lim = o->hi_lim = o->flags = 0; }

/* An attained finite value. */
static int os_point(oset *o, const dyad *v) {
    int rc = 0;
    if (!o->any) {
        o->any = 1;
        o->lo_lim = o->hi_lim = 0;
        if (!(rc = dyad_copy(&o->lo, v))) rc = dyad_copy(&o->hi, v);
        return rc;
    }
    int c = dyad_cmp(v, &o->lo);
    if (c <= 0) o->lo_lim = 0;
    if (c < 0) rc = dyad_copy(&o->lo, v);
    c = dyad_cmp(v, &o->hi);
    if (c >= 0) o->hi_lim = 0;
    if (!rc && c > 0) rc = dyad_copy(&o->hi, v);
    return rc;
}

/* Attained finite values from lo to hi. */
static int os_range(oset *o, const dyad *lo, const dyad *hi) {
    int rc = os_point(o, lo);
    return rc ? rc : os_point(o, hi);
}

static int os_int(oset *o, int64_t n) {
    dyad d;
    dyad_init(&d);
    int rc = dyad_set_si(&d, n, 0);
    if (!rc) rc = os_point(o, &d);
    dyad_free(&d);
    return rc;
}

/* A one-sided limit L that bounds a piece's values from above (sup) or below (!sup), approached and not attained
   there. The piece's other end is already in the set (Lemma Im's S always holds it), so L can only be an extreme on
   its own side. */
static int os_limit(oset *o, const dyad *L, int sup) {
    if (!o->any) return EXACTREF_INTERNAL;
    int c = dyad_cmp(L, sup ? &o->hi : &o->lo);
    if (sup ? c > 0 : c < 0) {
        if (sup) o->hi_lim = 1;
        else o->lo_lim = 1;
        return dyad_copy(sup ? &o->hi : &o->lo, L);
    }
    return 0;
}

/* o joined with t, the limits' marks kept. */
static int os_merge(oset *o, const oset *t) {
    int rc = 0;
    o->flags |= t->flags;
    if (!t->any) return 0;
    if (!o->any) {
        o->any = 1;
        o->lo_lim = t->lo_lim;
        o->hi_lim = t->hi_lim;
        if (!(rc = dyad_copy(&o->lo, &t->lo))) rc = dyad_copy(&o->hi, &t->hi);
        return rc;
    }
    int c = dyad_cmp(&t->lo, &o->lo);
    if (c < 0) {
        o->lo_lim = t->lo_lim;
        rc = dyad_copy(&o->lo, &t->lo);
    } else if (c == 0) {
        o->lo_lim = o->lo_lim && t->lo_lim;
    }
    c = dyad_cmp(&t->hi, &o->hi);
    if (!rc && c > 0) {
        o->hi_lim = t->hi_lim;
        rc = dyad_copy(&o->hi, &t->hi);
    } else if (c == 0) {
        o->hi_lim = o->hi_lim && t->hi_lim;
    }
    return rc;
}

/* A value of any kind. */
static int os_value(oset *o, const value *v) {
    if (v->kind != VALUE_FINITE) {
        o->flags |= flag_of(v);
        return 0;
    }
    return os_point(o, &v->v);
}

/* Every value of b: its finite range and its flags. */
static int os_box(oset *o, const ibox *b) {
    o->flags |= b->flags;
    return b->any ? os_range(o, &b->lo, &b->hi) : 0;
}

/* ---------------------------------------------------------------- selections */

typedef struct {   /* what a selection step may return (proofs/foundations.md, Flush to zero, (c)) */
    int any;       /* stored values that read as themselves: [lo, hi] */
    dyad lo, hi;
    int zany;      /* stored values that read as a zero: [zlo, zhi], their hull with 0 */
    dyad zlo, zhi;
    int flags;
} sel;

static void sel_init(sel *s) {
    s->any = s->zany = s->flags = 0;
    dyad_init(&s->lo);
    dyad_init(&s->hi);
    dyad_init(&s->zlo);
    dyad_init(&s->zhi);
}

static void sel_free(sel *s) {
    dyad_free(&s->lo);
    dyad_free(&s->hi);
    dyad_free(&s->zlo);
    dyad_free(&s->zhi);
}

/* [lo, hi] joined with [a, b] (*any whether [lo, hi] holds anything yet). */
static int join(int *any, dyad *lo, dyad *hi, const dyad *a, const dyad *b) {
    int rc = 0;
    if (!*any || dyad_cmp(a, lo) < 0) rc = dyad_copy(lo, a);
    if (!rc && (!*any || dyad_cmp(b, hi) > 0)) rc = dyad_copy(hi, b);
    *any = 1;
    return rc;
}

static int sel_of(sel *s, const ibox *b) {
    s->any = s->zany = 0;
    s->flags = b->flags;
    int rc = b->any ? join(&s->any, &s->lo, &s->hi, &b->lo, &b->hi) : 0;
    if (!rc && b->fz) rc = join(&s->zany, &s->zlo, &s->zhi, &b->flo, &b->fhi);
    return rc;
}

static int sel_copy(sel *r, const sel *s) {
    r->any = r->zany = 0;
    r->flags = s->flags;
    int rc = s->any ? join(&r->any, &r->lo, &r->hi, &s->lo, &s->hi) : 0;
    if (!rc && s->zany) rc = join(&r->zany, &r->zlo, &r->zhi, &s->zlo, &s->zhi);
    return rc;
}

/* r joined with every value of s but NaN. */
static int sel_join(sel *r, const sel *s) {
    int rc = s->any ? join(&r->any, &r->lo, &r->hi, &s->lo, &s->hi) : 0;
    if (!rc && s->zany) rc = join(&r->zany, &r->zlo, &r->zhi, &s->zlo, &s->zhi);
    r->flags |= s->flags & ~FLAG_NAN;
    return rc;
}

/* [lo, hi] = [-hi, -lo], in place. */
static int negate_range(dyad *lo, dyad *hi) {
    dyad t;
    dyad_init(&t);
    int rc = dyad_neg(&t, lo);
    if (!rc) rc = dyad_neg(lo, hi);
    if (!rc) rc = dyad_copy(hi, &t);
    dyad_free(&t);
    return rc;
}

/* s negated in place. */
static int sel_negate(sel *s) {
    int rc = s->any ? negate_range(&s->lo, &s->hi) : 0;
    if (!rc && s->zany) rc = negate_range(&s->zlo, &s->zhi);
    s->flags = (s->flags & FLAG_NAN) | (s->flags & FLAG_PLUS_INF ? FLAG_MINUS_INF : 0) | (s->flags & FLAG_MINUS_INF ? FLAG_PLUS_INF : 0);
    return rc;
}

/* r = what max(p, q) may return, with NaN propagated (number: maximumNumber's NaN rule instead). Each operand is its
   finite values read as themselves, those that read as a zero, and its infinities; the pairs of those pieces give the
   pieces of r. A zero reading is 0 in the comparison and its stored value in the result. */
static int sel_max(sel *r, const sel *p, const sel *q, int number) {
    sel t;
    sel_init(&t);
    int rc = 0;
    if (number && (p->flags & FLAG_NAN) && (q->flags & FLAG_NAN)) t.flags |= FLAG_NAN;
    if (number && (p->flags & FLAG_NAN)) rc = sel_join(&t, q); /* maximumNumber(NaN, q) = q */
    if (!rc && number && (q->flags & FLAG_NAN)) rc = sel_join(&t, p);
    if (!number && ((p->flags | q->flags) & FLAG_NAN)) t.flags |= FLAG_NAN;
    dyad zero;
    dyad_init(&zero);
    for (int side = 0; !rc && side < 2; side++) {
        const sel *a = side ? q : p, *b = side ? p : q;
        /* +inf beats everything; -inf gives the other operand's pieces */
        if ((a->flags & FLAG_PLUS_INF) && (b->any || b->zany || (b->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF)))) t.flags |= FLAG_PLUS_INF;
        if (a->flags & FLAG_MINUS_INF) {
            sel bb;
            sel_init(&bb);
            if (!(rc = sel_copy(&bb, b))) {
                bb.flags &= ~FLAG_NAN;
                rc = sel_join(&t, &bb);
            }
            sel_free(&bb);
        }
        /* a's values that read as themselves against b's zero readings: a's part at or above 0, and b's stored values
           where a is at or below 0 */
        if (!rc && a->any && b->zany) {
            if (dyad_sign(&a->hi) >= 0) rc = join(&t.any, &t.lo, &t.hi, dyad_sign(&a->lo) > 0 ? &a->lo : &zero, &a->hi);
            if (!rc && dyad_sign(&a->lo) <= 0) rc = join(&t.zany, &t.zlo, &t.zhi, &b->zlo, &b->zhi);
        }
    }
    if (!rc && p->any && q->any) {
        /* both read as themselves: [max(lo_p, lo_q), max(hi_p, hi_q)] */
        rc = join(&t.any, &t.lo, &t.hi, dyad_cmp(&p->lo, &q->lo) >= 0 ? &p->lo : &q->lo, dyad_cmp(&p->hi, &q->hi) >= 0 ? &p->hi : &q->hi);
    }
    if (!rc && p->zany && q->zany) {
        /* two zero readings tie: either stored value */
        if (!(rc = join(&t.zany, &t.zlo, &t.zhi, &p->zlo, &p->zhi))) rc = join(&t.zany, &t.zlo, &t.zhi, &q->zlo, &q->zhi);
    }
    if (!rc) rc = sel_copy(r, &t);
    dyad_free(&zero);
    sel_free(&t);
    return rc;
}

/* r = what min(p, q) may return: -max(-p, -q). */
static int sel_min(sel *r, const sel *p, const sel *q, int number) {
    sel a, b;
    sel_init(&a);
    sel_init(&b);
    int rc = sel_copy(&a, p);
    if (!rc) rc = sel_copy(&b, q);
    if (!rc) rc = sel_negate(&a);
    if (!rc) rc = sel_negate(&b);
    if (!rc) rc = sel_max(r, &a, &b, number);
    if (!rc) rc = sel_negate(r);
    sel_free(&a);
    sel_free(&b);
    return rc;
}

static int os_sel(oset *o, const sel *s) {
    o->flags |= s->flags;
    int rc = s->any ? os_range(o, &s->lo, &s->hi) : 0;
    if (!rc && s->zany) rc = os_range(o, &s->zlo, &s->zhi);
    return rc;
}

/* The image of a selection code: relu, clip, maximum, minimum, fmax and fmin (a signaling NaN of fmax and fmin adds
   NaN, Decision 2). */
static int image_select(oset *o, int code, const ibox *b, const im_operand *ops) {
    sel x, y, r;
    sel_init(&x);
    sel_init(&y);
    sel_init(&r);
    int rc = sel_of(&x, &b[0]);
    if (rc) goto done;
    if (code == IM_RELU) {
        ibox z;
        ibox_init(&z);
        if (!(rc = zero_box(&z)) && !(rc = sel_of(&y, &z))) rc = sel_max(&r, &x, &y, 0);
        ibox_free(&z);
    } else if (code == IM_CLIP || code == IM_CLIP_TENSOR) {
        rc = sel_copy(&r, &x);
        if (!rc && ops[1].data && !(rc = sel_of(&y, &b[1])) && !(rc = sel_copy(&x, &r))) rc = sel_max(&r, &x, &y, 0);
        if (!rc && ops[2].data && !(rc = sel_of(&y, &b[2])) && !(rc = sel_copy(&x, &r))) rc = sel_min(&r, &x, &y, 0);
    } else {
        int number = code == IM_FMAX || code == IM_FMIN;
        if (!(rc = sel_of(&y, &b[1]))) rc = (code == IM_MAXIMUM || code == IM_FMAX ? sel_max : sel_min)(&r, &x, &y, number);
        if (!rc && number && (b[0].snan || b[1].snan)) r.flags |= FLAG_NAN;
    }
    if (!rc) rc = os_sel(o, &r);
done:
    sel_free(&x);
    sel_free(&y);
    sel_free(&r);
    return rc;
}

/* ---------------------------------------------------------------- images */

/* Whether b is one value: the stored value itself, or a box of one finite point, with no other reading (a flush). */
static int one_point(const ibox *b) { return !b->fz && (b->exact || (b->any && !b->flags && !dyad_cmp(&b->lo, &b->hi))); }

/* The least and greatest values of b that are not NaN, extended by its infinities and zero readings (*none where b
   holds no such value). */
static int box_ends(value *lo, value *hi, int *none, const ibox *b) {
    int rc = 0;
    *none = !b->any && !b->fz && !(b->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF));
    if (*none) return 0;
    if (b->flags & FLAG_MINUS_INF) rc = value_special(lo, VALUE_INFINITE, 1);
    else if (b->any) rc = value_dyad(lo, b->fz && dyad_sign(&b->lo) > 0 ? &b->flo : &b->lo, 0);
    else if (b->fz) rc = value_special(lo, VALUE_FINITE, 0);
    else rc = value_special(lo, VALUE_INFINITE, 0);
    if (!rc && b->any && b->fz && dyad_sign(&b->lo) > 0) rc = value_special(lo, VALUE_FINITE, 0);
    if (rc) return rc;
    if (b->flags & FLAG_PLUS_INF) rc = value_special(hi, VALUE_INFINITE, 0);
    else if (b->any) rc = value_dyad(hi, &b->hi, 0);
    else if (b->fz) rc = value_special(hi, VALUE_FINITE, 0);
    else rc = value_special(hi, VALUE_INFINITE, 1);
    if (!rc && b->any && b->fz && dyad_sign(&b->hi) < 0) rc = value_special(hi, VALUE_FINITE, 0);
    return rc;
}

/* A finite piece of an operand's values: its box, or its zero readings [0, 0]. */
typedef struct {
    const dyad *lo, *hi;
    int zeros; /* the signs its zeros may have */
} piece;

/* b's finite pieces (at most 2). */
static int finite_pieces(piece *p, const ibox *b, const dyad *zero) {
    int n = 0;
    if (b->any) {
        p[n].lo = &b->lo;
        p[n].hi = &b->hi;
        p[n++].zeros = b->zeros;
    }
    if (b->fz) {
        p[n].lo = p[n].hi = zero;
        p[n++].zeros = b->fz;
    }
    return n;
}

#define ORD_LT 1
#define ORD_EQ 2
#define ORD_GT 4

/* The orders x < y, x = y, x > y possible between the values of x and y that are not NaN (zero readings included). */
static int orders(const ibox *x, const ibox *y) {
    dyad zero;
    dyad_init(&zero);
    piece px[2], py[2];
    int nx = finite_pieces(px, x, &zero), ny = finite_pieces(py, y, &zero), found = 0;
    int xp = x->flags & FLAG_PLUS_INF, xm = x->flags & FLAG_MINUS_INF, yp = y->flags & FLAG_PLUS_INF, ym = y->flags & FLAG_MINUS_INF;
    for (int a = 0; a < nx; a++) {
        for (int b = 0; b < ny; b++) {
            if (dyad_cmp(px[a].lo, py[b].hi) < 0) found |= ORD_LT;
            if (dyad_cmp(px[a].hi, py[b].lo) > 0) found |= ORD_GT;
            if (dyad_cmp(px[a].lo, py[b].hi) <= 0 && dyad_cmp(py[b].lo, px[a].hi) <= 0) found |= ORD_EQ;
        }
        if (yp) found |= ORD_LT;
        if (ym) found |= ORD_GT;
    }
    if (xp) found |= (ny || ym ? ORD_GT : 0) | (yp ? ORD_EQ : 0);
    if (xm) found |= (ny || yp ? ORD_LT : 0) | (ym ? ORD_EQ : 0);
    if (xp && ym) found |= ORD_GT;
    if (xm && yp) found |= ORD_LT;
    dyad_free(&zero);
    return found;
}

/* The truth values x may take: 1 true, 2 false. */
static int truths(const ibox *x) {
    int t = x->flags ? 1 : 0;
    if (x->any && (dyad_sign(&x->lo) || dyad_sign(&x->hi))) t |= 1;
    if (x->zeros || x->fz) t |= 2;
    return t;
}

/* The signs x's sign bit may have: ZERO_PLUS for clear, ZERO_MINUS for set. */
static int sign_bits(const ibox *x) {
    if (x->exact) return x->v.neg ? ZERO_MINUS : ZERO_PLUS;
    int s = 0;
    if (x->any && dyad_sign(&x->hi) > 0) s |= ZERO_PLUS;
    if (x->any && dyad_sign(&x->lo) < 0) s |= ZERO_MINUS;
    s |= x->zeros;
    if (x->flags & FLAG_PLUS_INF) s |= ZERO_PLUS;
    if (x->flags & FLAG_MINUS_INF) s |= ZERO_MINUS;
    if (x->flags & FLAG_NAN) s |= ZERO_PLUS | ZERO_MINUS;
    return s;
}

/* The image of the one-operand codes that are not selections over x's box. */
static int image_unary(oset *o, int code, const ibox *x, const im_operand *op, int rnd) {
    value sv, r, t;
    value_init_(&sv);
    value_init_(&r);
    value_init_(&t);
    dyad u, w;
    dyad_init(&u);
    dyad_init(&w);
    int rc = 0, zero_snan[3] = {0, 0, 0};
    /* the non-finite stored values and the zero readings, by the special values */
    for (int k = 0; !rc && k < 5; k++) {
        static const int kinds[] = {FLAG_PLUS_INF, FLAG_MINUS_INF, FLAG_NAN, ZERO_PLUS, ZERO_MINUS};
        if (k < 3 ? !(x->flags & kinds[k]) : !(x->fz & kinds[k])) continue;
        if (k == 2 && code == IM_SIGNBIT && !x->exact) {
            /* a stored NaN may have either sign bit */
            if (!(rc = os_int(o, 0))) rc = os_int(o, 1);
            continue;
        }
        rc = k < 3 ? value_special(&sv, k == 2 ? VALUE_NAN : VALUE_INFINITE, k == 1 || (k == 2 && x->v.kind == VALUE_NAN && x->v.neg))
                   : value_special(&sv, VALUE_FINITE, k == 4);
        if (!rc) rc = im_eval(&r, code, &sv, zero_snan, op, rnd);
        if (!rc) rc = os_value(o, &r);
    }
    if (rc || !x->any) goto done;
    const dyad *lo = &x->lo, *hi = &x->hi;
    int below = dyad_sign(lo) < 0, above = dyad_sign(hi) > 0, holds_zero = dyad_sign(lo) <= 0 && dyad_sign(hi) >= 0;
    switch (code) {
    case IM_NEGATIVE:
        if (!(rc = dyad_neg(&u, hi)) && !(rc = dyad_neg(&w, lo))) rc = os_range(o, &u, &w);
        break;
    case IM_IDENTITY:
        rc = os_range(o, lo, hi);
        break;
    case IM_ABS:
        if (!below) rc = os_range(o, lo, hi);
        else if (!above) rc = !(rc = dyad_neg(&u, hi)) && !(rc = dyad_neg(&w, lo)) ? os_range(o, &u, &w) : rc;
        else if (!(rc = dyad_neg(&u, lo)) && !(rc = dyad_set_si(&w, 0, 0))) rc = os_range(o, &w, dyad_cmp(&u, hi) > 0 ? &u : hi);
        break;
    case IM_SIGN:
        if (below) rc = os_int(o, -1);
        if (!rc && above) rc = os_int(o, 1);
        if (!rc && holds_zero) rc = os_int(o, 0);
        break;
    case IM_FLOOR:
    case IM_CEIL:
    case IM_TRUNC:
    case IM_ROUND:
    case IM_ROUND_AWAY:
        /* non-decreasing: the images of the ends */
        for (int side = 0; !rc && side < 2; side++)
            if (!(rc = value_dyad(&sv, side ? hi : lo, 0)) && !(rc = im_eval(&r, code, &sv, zero_snan, op, rnd))) rc = os_point(o, &r.v);
        break;
    case IM_FRAC:
    case IM_MODF_FRAC: {
        if (x->is_int) {
            rc = os_int(o, 0);
            break;
        }
        /* the jumps at the nonzero integers of the box (rounding_integer.md, Lemma Im, Many jumps) */
        if ((rc = to_integer(&u, lo, ROUND_TOWARD_POSITIVE)) || (rc = to_integer(&w, hi, ROUND_TOWARD_NEGATIVE))) break;
        for (int side = 0; !rc && side < 2; side++)
            if (!(rc = value_dyad(&sv, side ? hi : lo, 0)) && !(rc = im_eval(&r, code, &sv, zero_snan, op, rnd))) rc = os_point(o, &r.v);
        if (rc || dyad_cmp(&u, &w) > 0) break;
        dyad n, one;
        dyad_init(&n);
        dyad_init(&one);
        /* the count of nonzero integers in [u, w] */
        if (!(rc = dyad_neg(&n, &u)) && !(rc = dyad_add_exact(&n, &w, &n)) && !(rc = dyad_set_si(&one, 1, 0)) && !(rc = dyad_add_exact(&n, &n, &one))) {
            if (dyad_sign(&u) <= 0 && dyad_sign(&w) >= 0 && !(rc = dyad_set_si(&one, -1, 0))) rc = dyad_add_exact(&n, &n, &one);
        }
        if (!rc && !(rc = dyad_set_si(&one, MANY_JUMPS, 0)) && dyad_cmp(&n, &one) > 0) {
            /* the whole range: [0, 1), (-1, 0] or (-1, 1) */
            if (!(rc = os_int(o, 0)) && above && !(rc = dyad_set_si(&one, 1, 0))) rc = os_limit(o, &one, 1);
            if (!rc && below && !(rc = dyad_set_si(&one, -1, 0))) rc = os_limit(o, &one, 0);
        } else if (!rc) {
            /* each nonzero integer j: frac(j) = 0, frac(j-) = 1 for j > 0, frac(j+) = -1 for j < 0 */
            while (!rc && dyad_cmp(&u, &w) <= 0) {
                if (u.m.n && !(rc = os_int(o, 0))) {
                    if (dyad_sign(&u) > 0 && dyad_cmp(lo, &u) < 0 && !(rc = dyad_set_si(&one, 1, 0))) rc = os_limit(o, &one, 1);
                    if (!rc && dyad_sign(&u) < 0 && dyad_cmp(&u, hi) < 0 && !(rc = dyad_set_si(&one, -1, 0))) rc = os_limit(o, &one, 0);
                }
                if (!rc && !(rc = dyad_set_si(&one, 1, 0))) rc = dyad_add_exact(&u, &u, &one);
            }
        }
        dyad_free(&n);
        dyad_free(&one);
        break;
    }
    case IM_SIGNBIT:
        if (x->is_int) {
            if (below) rc = os_int(o, 1);
            if (!rc && dyad_sign(hi) >= 0) rc = os_int(o, 0);
            break;
        }
        if (above || (x->zeros & ZERO_PLUS)) rc = os_int(o, 0);
        if (!rc && (below || (x->zeros & ZERO_MINUS))) rc = os_int(o, 1);
        break;
    case IM_ISNAN:
    case IM_ISINF:
    case IM_ISPOSINF:
    case IM_ISNEGINF:
        rc = os_int(o, 0);
        break;
    case IM_ISFINITE:
        rc = os_int(o, 1);
        break;
    case IM_ISNORMAL:
    case IM_ISSUBNORMAL: {
        if (x->is_int) {
            if (code == IM_ISSUBNORMAL) rc = os_int(o, 0);
            else if (!(rc = (below || above) ? os_int(o, 1) : 0) && holds_zero) rc = os_int(o, 0);
            break;
        }
        int64_t e = op->p.f.emin;
        if ((rc = dyad_set_si(&u, 1, e)) || (rc = dyad_set_si(&w, -1, e))) break;
        int normal = dyad_cmp(hi, &u) >= 0 || dyad_cmp(lo, &w) <= 0;
        int tiny = (above && dyad_cmp(lo, &u) < 0) || (below && dyad_cmp(hi, &w) > 0);
        if (code == IM_ISNORMAL) {
            if (normal) rc = os_int(o, 1);
            if (!rc && (tiny || holds_zero)) rc = os_int(o, 0);
        } else {
            if (tiny) rc = os_int(o, 1);
            if (!rc && (normal || holds_zero)) rc = os_int(o, 0);
        }
        break;
    }
    case IM_ISINTEGER:
        if (x->is_int) {
            rc = os_int(o, 1);
        } else if (dyad_cmp(lo, hi) == 0) {
            if (!(rc = value_dyad(&sv, lo, 0)) && !(rc = im_eval(&r, code, &sv, zero_snan, op, rnd))) rc = os_point(o, &r.v);
        } else if (!(rc = to_integer(&u, lo, ROUND_TOWARD_POSITIVE)) && !(rc = to_integer(&w, hi, ROUND_TOWARD_NEGATIVE))) {
            if (dyad_cmp(&u, &w) <= 0) rc = os_int(o, 1);
            if (!rc) rc = os_int(o, 0);
        }
        break;
    case IM_TRUTH:
    case IM_NOT:
        if (below || above) rc = os_int(o, code == IM_TRUTH);
        if (!rc && holds_zero) rc = os_int(o, code == IM_NOT);
        break;
    case IM_POPCOUNT:
    case IM_BITNOT:
        if (dyad_cmp(lo, hi) == 0) {
            if (!(rc = value_dyad(&sv, lo, 0)) && !(rc = im_eval(&r, code, &sv, zero_snan, op, rnd))) rc = os_point(o, &r.v);
        } else if (code == IM_POPCOUNT) {
            if (!(rc = os_int(o, 0))) rc = os_int(o, 8 * op->p.itemsize);
        } else {
            /* bitwise.md: an uncertain integer gives the format's full range */
            if (!(rc = intfmt_range(&u.m, &w.m, op->p.itemsize, op->p.is_signed))) {
                u.e = w.e = 0;
                rc = os_range(o, &u, &w);
            }
        }
        break;
    default:
        rc = EXACTREF_INTERNAL;
    }
done:
    dyad_free(&sv.v);
    dyad_free(&r.v);
    dyad_free(&t.v);
    dyad_free(&u);
    dyad_free(&w);
    return rc;
}

/* Where some value of x's piece [a, b] exceeds t (strict): its part above t; with t not a value of the piece's
   reach, the end t is a limit (Lemma Im: threshold's x from above t, hardshrink's x past lambda). mirror: the part
   below t instead. */
static int part_beyond(oset *o, const dyad *a, const dyad *b, const value *t, int mirror) {
    const dyad *near = mirror ? b : a, *far = mirror ? a : b;
    int c_far = dcmpv(far, t), c_near = dcmpv(near, t);
    if (mirror ? c_far >= 0 : c_far <= 0) return 0;
    if (mirror ? c_near < 0 : c_near > 0) return os_range(o, a, b);
    int rc = os_point(o, far);
    return rc ? rc : os_limit(o, &t->v, mirror);
}

/* threshold (x, t, v) and hardshrink (x, lambda), with the parameter's box between its readings (foundations.md, A
   scalar parameter): over the readings the comparison may go either way between the box's least and greatest. */
static int image_parameter(oset *o, int code, const ibox *b) {
    value p1, p2, n1, n2;
    value_init_(&p1);
    value_init_(&p2);
    value_init_(&n1);
    value_init_(&n2);
    dyad zero;
    dyad_init(&zero);
    int none, rc = box_ends(&p1, &p2, &none, &b[1]);
    const ibox *x = &b[0];
    if (rc || none) goto done;
    if (x->flags & FLAG_NAN) o->flags |= FLAG_NAN;
    piece px[2];
    int nx = finite_pieces(px, x, &zero);
    if (code == IM_THRESHOLD) {
        /* x where x > t, v where x <= t */
        for (int k = 0; !rc && k < nx; k++) {
            if (!(rc = part_beyond(o, px[k].lo, px[k].hi, &p1, 0)) && dcmpv(px[k].lo, &p2) <= 0) rc = os_box(o, &b[2]);
        }
        if (!rc && (x->flags & FLAG_PLUS_INF)) {
            if (!(p1.kind == VALUE_INFINITE && !p1.neg)) o->flags |= FLAG_PLUS_INF;
            if (p2.kind == VALUE_INFINITE && !p2.neg) rc = os_box(o, &b[2]);
        }
        if (!rc && (x->flags & FLAG_MINUS_INF)) rc = os_box(o, &b[2]);
        goto done;
    }
    /* hardshrink: 0 in the band [-lambda, lambda], x outside it */
    if ((rc = value_copy_(&n1, &p1)) || (rc = value_copy_(&n2, &p2))) goto done;
    n1.neg = !n1.neg;
    n2.neg = !n2.neg;
    if ((rc = dyad_neg(&n1.v, &n1.v)) || (rc = dyad_neg(&n2.v, &n2.v))) goto done;
    int band = !(p2.kind == VALUE_FINITE ? dyad_sign(&p2.v) < 0 : p2.neg);
    for (int k = 0; !rc && k < nx; k++) {
        if (!(rc = part_beyond(o, px[k].lo, px[k].hi, &p1, 0)) && !(rc = part_beyond(o, px[k].lo, px[k].hi, &n1, 1)) && band &&
            dcmpv(px[k].lo, &p2) <= 0 && dcmpv(px[k].hi, &n2) >= 0)
            rc = os_point(o, &zero);
    }
    int infinite = p1.kind == VALUE_INFINITE && !p1.neg;
    if (!rc && (x->flags & FLAG_PLUS_INF)) {
        if (!infinite) o->flags |= FLAG_PLUS_INF;
        if (p2.kind == VALUE_INFINITE && !p2.neg) rc = os_point(o, &zero);
    }
    if (!rc && (x->flags & FLAG_MINUS_INF)) {
        if (!infinite) o->flags |= FLAG_MINUS_INF;
        if (p2.kind == VALUE_INFINITE && !p2.neg) rc = os_point(o, &zero);
    }
done:
    dyad_free(&p1.v);
    dyad_free(&p2.v);
    dyad_free(&n1.v);
    dyad_free(&n2.v);
    dyad_free(&zero);
    return rc;
}

/* copysign (x, y): |x| with the sign bits y may have (sign.md). */
static int image_copysign(oset *o, const ibox *x, const ibox *y) {
    oset m;
    os_init(&m);
    dyad zero, u, w;
    dyad_init(&zero);
    dyad_init(&u);
    dyad_init(&w);
    int rc = 0, signs = sign_bits(y);
    if (x->any) {
        /* abs over the box */
        if (dyad_sign(&x->lo) >= 0) rc = os_range(&m, &x->lo, &x->hi);
        else if (dyad_sign(&x->hi) <= 0) rc = !(rc = dyad_neg(&u, &x->hi)) && !(rc = dyad_neg(&w, &x->lo)) ? os_range(&m, &u, &w) : rc;
        else if (!(rc = dyad_neg(&u, &x->lo))) rc = os_range(&m, &zero, dyad_cmp(&u, &x->hi) > 0 ? &u : &x->hi);
    }
    if (!rc && x->fz) rc = os_point(&m, &zero);
    if (x->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF)) m.flags |= FLAG_PLUS_INF;
    if (x->flags & FLAG_NAN) m.flags |= FLAG_NAN;
    o->flags |= m.flags & FLAG_NAN;
    if (!rc && (signs & ZERO_PLUS)) {
        o->flags |= m.flags & FLAG_PLUS_INF;
        if (m.any) rc = os_range(o, &m.lo, &m.hi);
    }
    if (!rc && (signs & ZERO_MINUS)) {
        o->flags |= m.flags & FLAG_PLUS_INF ? FLAG_MINUS_INF : 0;
        if (m.any && !(rc = dyad_neg(&u, &m.hi)) && !(rc = dyad_neg(&w, &m.lo))) rc = os_range(o, &u, &w);
    }
    os_free(&m);
    dyad_free(&zero);
    dyad_free(&u);
    dyad_free(&w);
    return rc;
}

/* heaviside (x, y): 0 below 0, y at 0, 1 above; 0 at NaN (sign.md). */
static int image_heaviside(oset *o, const ibox *x, const ibox *y) {
    int rc = 0;
    if ((x->any && dyad_sign(&x->lo) < 0) || (x->flags & (FLAG_MINUS_INF | FLAG_NAN))) rc = os_int(o, 0);
    if (!rc && ((x->any && dyad_sign(&x->hi) > 0) || (x->flags & FLAG_PLUS_INF))) rc = os_int(o, 1);
    if (!rc && (x->zeros || x->fz)) {
        /* x may be 0: y, and with a flush its zero reading */
        if (!(rc = os_box(o, y)) && y->fz) rc = os_int(o, 0);
    }
    return rc;
}

/* The comparisons and isunordered, as bools (comparison.md). */
static int image_compare(oset *o, int code, const ibox *x, const ibox *y) {
    int nan = (x->flags | y->flags) & FLAG_NAN;
    int num = (x->any || x->fz || (x->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF))) && (y->any || y->fz || (y->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF)));
    int ord = num ? orders(x, y) : 0, t = 0, f = 0;
    switch (code) {
    case IM_EQ: t = ord & ORD_EQ; f = ord & (ORD_LT | ORD_GT); break;
    case IM_NE: t = ord & (ORD_LT | ORD_GT); f = ord & ORD_EQ; break;
    case IM_LT: t = ord & ORD_LT; f = ord & (ORD_EQ | ORD_GT); break;
    case IM_LE: t = ord & (ORD_LT | ORD_EQ); f = ord & ORD_GT; break;
    case IM_GT: t = ord & ORD_GT; f = ord & (ORD_EQ | ORD_LT); break;
    case IM_GE: t = ord & (ORD_GT | ORD_EQ); f = ord & ORD_LT; break;
    default: t = 0; f = num; break; /* unordered */
    }
    if (nan) {
        if (code == IM_NE || code == IM_UNORDERED) t = 1;
        else f = 1;
    }
    int rc = t ? os_int(o, 1) : 0;
    return rc ? rc : f ? os_int(o, 0) : 0;
}

/* The logical operations on the truth values x and y may take (logical.md). */
static int image_logic(oset *o, int code, const ibox *x, const ibox *y) {
    int a = truths(x), b = truths(y), t = 0, f = 0;
    if (code == IM_AND) {
        t = (a & 1) && (b & 1);
        f = (a & 2) || (b & 2);
    } else if (code == IM_OR) {
        t = (a & 1) || (b & 1);
        f = (a & 2) && (b & 2);
    } else {
        t = ((a & 1) && (b & 2)) || ((a & 2) && (b & 1));
        f = ((a & 1) && (b & 1)) || ((a & 2) && (b & 2));
    }
    int rc = t ? os_int(o, 1) : 0;
    return rc ? rc : f ? os_int(o, 0) : 0;
}

/* where (c, x, y): x's values where c may be true, y's where it may be false (logical.md). */
static int image_where(oset *o, const ibox *b) {
    int c = truths(&b[0]), rc = 0;
    if (c & 1) rc = os_box(o, &b[1]);
    if (!rc && (c & 2)) rc = os_box(o, &b[2]);
    return rc;
}

/* ---------------------------------------------------------------- remainders (proofs/remainder.md, Lemma Rm3) */

typedef struct {
    oset *o;
    const floatfmt *f; /* the output format (NULL: an integer one): an unattained rational limit moves to its value next to it
                          inside */
    int rounded;       /* remainder, or a divisor the output does not hold: a limit stays a real end, held outward to w
                          bits, for the one rounding */
    int64_t w;
} rctx;

/* A candidate d on one side only (sup: an upper end), with lim as os_limit marks one. */
static int os_side(oset *o, const dyad *d, int sup, int lim) {
    if (!o->any) return EXACTREF_INTERNAL;
    int c = dyad_cmp(d, sup ? &o->hi : &o->lo);
    if (sup ? c > 0 : c < 0) {
        if (sup) o->hi_lim = lim;
        else o->lo_lim = lim;
        return dyad_copy(sup ? &o->hi : &o->lo, d);
    }
    if (c == 0 && !lim) {
        if (sup) o->hi_lim = 0;
        else o->lo_lim = 0;
    }
    return 0;
}

/* num / den = |x| / |y| for dyadic x and y != 0. */
static int ratio_of(bigint *num, bigint *den, const dyad *x, const dyad *y) {
    bigint a = big_magnitude(&x->m), b = big_magnitude(&y->m);
    int64_t d = x->e - y->e;
    int rc;
    if (d >= 0) return (rc = big_shl(num, &a, d)) ? rc : big_copy(den, &b);
    return (rc = big_copy(num, &a)) ? rc : big_shl(den, &b, -d);
}

/* n = the ratio x / y (sign included, scaled by 2**scale) rounded to an integer in the direction rnd. */
static int ratio_integer(dyad *n, const dyad *x, const dyad *y, int64_t scale, int rnd) {
    bigint num, den;
    big_init(&num);
    big_init(&den);
    int rc = ratio_of(&num, &den, x, y);
    if (!rc && scale) rc = big_shl(&num, &num, scale);
    num.neg = (x->m.neg != y->m.neg) && num.n;
    if (!rc) rc = round_integer(&n->m, &num, &den, rnd);
    n->e = 0;
    big_free(&num);
    big_free(&den);
    return rc;
}

/* The value (-1)**neg num / den as an upper (sup) or a lower end: a one-sided limit not attained, or with attained
   f's value at a jump point (attained on the real box, Lemma Im). A value of the output format is marked as a limit or
   added as attained; another is moved now to the value of the format next to it inside, or, for a rounded output,
   held outward to w bits. */
static int os_ratio(const rctx *c, const bigint *num, const bigint *den, int neg, int sup, int attained) {
    dyad d, n, m;
    dyad_init(&d);
    dyad_init(&n);
    dyad_init(&m);
    bigint bits;
    big_init(&bits);
    int rc = 0, power = big_trailing(den) == big_bits(den) - 1;
    if (power) {
        if (!(rc = dyad_from_big(&d, num, -(big_bits(den) - 1)))) {
            d.m.neg = neg && d.m.n;
            rc = attained ? os_point(c->o, &d) : os_limit(c->o, &d, sup);
        }
    } else {
        /* the value next to q inside (or q held outward, rounded); where that is q itself, q is dyadic: a limit */
        int kind = VALUE_FINITE, sgn;
        if (!(rc = dyad_from_big(&n, num, 0)) && !(rc = dyad_from_big(&m, den, 0))) {
            if (c->rounded) {
                rc = dyad_div(&d, &n, &m, c->w, sup != neg);
            } else if (!c->f) {
                /* an integer output: the integer next to q inside */
                bigint q;
                big_init(&q);
                if (!(rc = big_div(&q, num, den, sup == neg))) rc = dyad_from_big(&d, &q, 0);
                big_free(&q);
            } else if (!(rc = floatfmt_encode_ratio(&bits, c->f, 0, num, den, sup != neg ? ROUND_TOWARD_NEGATIVE : ROUND_TOWARD_POSITIVE, OVERFLOW_IEEE)) &&
                       !(rc = floatfmt_decode(&kind, &sgn, &d.m, &d.e, c->f, &bits))) {
                d.m.neg = 0;
            }
        }
        dyad t;
        dyad_init(&t);
        int exact = !rc && kind == VALUE_FINITE && !(rc = dyad_mul_exact(&t, &d, &m)) && !dyad_cmp(&t, &n);
        dyad_free(&t);
        if (!rc && kind == VALUE_FINITE) {
            d.m.neg = neg && d.m.n;
            rc = exact ? (attained ? os_point(c->o, &d) : os_limit(c->o, &d, sup)) : os_side(c->o, &d, sup, 0);
        }
    }
    dyad_free(&d);
    dyad_free(&n);
    dyad_free(&m);
    big_free(&bits);
    return rc;
}

/* (-1)**neg d as an attained value, or as a limit on one side (sup) */
static int os_signed(oset *o, const dyad *d, int neg, int limit, int sup) {
    dyad t;
    dyad_init(&t);
    int rc = neg ? dyad_neg(&t, d) : dyad_copy(&t, d);
    if (!rc) rc = limit ? os_limit(o, &t, neg ? !sup : sup) : os_point(o, &t);
    dyad_free(&t);
    return rc;
}

/* The integers from lo to hi (step 1, or 2 for the odd ones of ieee_remainder): *total of them where they are few
   (the jumps to evaluate, the integer 0 left out with skip_zero), and whether past MANY_JUMPS jumps. */
static int many(int *result, int *total, const dyad *lo, const dyad *hi, int step, int skip_zero) {
    dyad n, k;
    dyad_init(&n);
    dyad_init(&k);
    *total = 0;
    *result = 0;
    int rc = dyad_neg(&n, lo);
    if (!rc) rc = dyad_add_exact(&n, hi, &n);
    if (!rc && dyad_sign(&n) >= 0) {
        if (!(rc = dyad_set_si(&k, (MANY_JUMPS + 1) * step, 0)) && dyad_cmp(&n, &k) > 0) {
            *result = 1;
        } else if (!rc) {
            *total = (int)((n.m.n ? (int64_t)n.m.w[0] : 0) / step + 1);
            int zero = skip_zero && dyad_sign(lo) <= 0 && dyad_sign(hi) >= 0;
            *result = *total - zero > MANY_JUMPS;
        }
    }
    dyad_free(&n);
    dyad_free(&k);
    return rc;
}

/* The edge of the box in a at the divisor beta > 0, a in [a1, a2] (Lemma Im in a): the jumps at k beta (fmod: k != 0;
   remainder: every k), at (k + 1/2) beta (ieee_remainder). */
static int edge_a(const rctx *c, int code, const dyad *a1, const dyad *a2, const dyad *beta) {
    dyad lo, hi, j, t, half;
    dyad *ds[] = {&lo, &hi, &j, &t, &half};
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_init(ds[k]);
    oset *o = c->o;
    int ieee = code == IM_IEEE_REMAINDER, scale = ieee, count = 0;
    int rc = ratio_integer(&lo, a1, beta, scale, ROUND_TOWARD_POSITIVE);
    if (!rc) rc = ratio_integer(&hi, a2, beta, scale, ROUND_TOWARD_NEGATIVE);
    if (!rc && ieee) {
        /* the odd integers o in [2 a1 / beta, 2 a2 / beta] */
        if (!big_bit(&lo.m, 0) && !(rc = dyad_set_si(&t, 1, 0))) rc = dyad_add_exact(&lo, &lo, &t);
        if (!rc && !big_bit(&hi.m, 0) && !(rc = dyad_set_si(&t, -1, 0))) rc = dyad_add_exact(&hi, &hi, &t);
    }
    if (!rc && !(rc = dyad_copy(&half, beta))) rc = dyad_shift(&half, -1);
    if (rc || dyad_cmp(&lo, &hi) > 0) goto done;
    int m;
    if ((rc = many(&m, &count, &lo, &hi, ieee ? 2 : 1, code == IM_FMOD))) goto done;
    if (m) {
        /* the whole range on this edge */
        if (ieee) {
            if (!(rc = os_point(o, &half))) rc = os_signed(o, &half, 1, 0, 0);
        } else if (!(rc = dyad_set_si(&t, 0, 0)) && !(rc = os_point(o, &t))) {
            if (code == IM_REMAINDER || dyad_sign(a2) > 0) rc = os_limit(o, beta, 1);
            if (!rc && code == IM_FMOD && dyad_sign(a1) < 0) rc = os_signed(o, beta, 1, 1, 1);
        }
        goto done;
    }
    for (int n = 0; !rc && n < count; n++) {
        /* jump n: the integer lo + n (step 2 for ieee) */
        if ((rc = dyad_set_si(&t, ieee ? 2 * n : n, 0)) || (rc = dyad_add_exact(&t, &lo, &t))) break;
        if (code == IM_FMOD && !t.m.n) continue;
        if ((rc = dyad_mul_exact(&j, &t, ieee ? &half : beta))) break;
        if (!ieee) {
            if ((rc = dyad_set_si(&t, 0, 0)) || (rc = os_point(o, &t))) break;
            if (dyad_sign(&j) > 0 || code == IM_REMAINDER) {
                if (dyad_cmp(a1, &j) < 0) rc = os_limit(o, beta, 1);
            } else if (dyad_cmp(&j, a2) < 0) {
                rc = os_signed(o, beta, 1, 1, 1);
            }
            continue;
        }
        /* at the tie the even quotient: (o - 1) / 2 even gives beta / 2, odd -beta / 2 */
        int even = !big_bit(&t.m, 1) == !t.m.neg; /* for odd o, (o - 1) / 2 is even exactly where o = 1 mod 4 */
        if ((rc = os_signed(o, &half, !even, 0, 0))) break;
        if (dyad_cmp(a1, &j) < 0 && (rc = os_limit(o, &half, 1))) break;
        if (dyad_cmp(&j, a2) < 0) rc = os_signed(o, &half, 1, 1, 1);
    }
done:
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_free(ds[k]);
    return rc;
}

/* The edge of the box in the divisor beta in [b1, b2] (b1 > 0) at the dividend a (Lemma Im in b): fmod's and
   remainder's jumps at beta = |a| / k, ieee_remainder's at 2 |a| / (2 k + 1). */
static int edge_b(const rctx *c, int code, const dyad *a, const dyad *b1, const dyad *b2) {
    if (!a->m.n) return 0; /* R(0, b) = 0: the corners hold it */
    dyad alpha, lo, hi, t, two_alpha;
    dyad *ds[] = {&alpha, &lo, &hi, &t, &two_alpha};
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_init(ds[k]);
    bigint num, den;
    big_init(&num);
    big_init(&den);
    oset *o = c->o;
    int s = a->m.neg, ieee = code == IM_IEEE_REMAINDER, count = 0;
    int folded = code == IM_REMAINDER && s; /* remainder of a negative a by beta > 0: m beta - |a|, m = ceil(|a| / beta) */
    int rc = dyad_abs(&alpha, a);
    if (!rc) rc = ratio_integer(&lo, &alpha, b2, ieee, ROUND_TOWARD_POSITIVE);
    if (!rc) rc = ratio_integer(&hi, &alpha, b1, ieee, ROUND_TOWARD_NEGATIVE);
    if (!rc && ieee) {
        if (!big_bit(&lo.m, 0) && !(rc = dyad_set_si(&t, 1, 0))) rc = dyad_add_exact(&lo, &lo, &t);
        if (!rc && !big_bit(&hi.m, 0) && !(rc = dyad_set_si(&t, -1, 0))) rc = dyad_add_exact(&hi, &hi, &t);
    }
    if (!rc && !(rc = dyad_copy(&two_alpha, &alpha))) rc = dyad_shift(&two_alpha, 1);
    if (rc || dyad_cmp(&lo, &hi) > 0) goto done;
    int m;
    if ((rc = many(&m, &count, &lo, &hi, ieee ? 2 : 1, 0))) goto done;
    int sign = folded ? 0 : s; /* the sign of the values: a's, but b's (+) for remainder */
    if (m) {
        if (ieee) {
            /* [-gamma, gamma], gamma = min(b2 / 2, |a|) */
            if (!(rc = dyad_copy(&t, b2)) && !(rc = dyad_shift(&t, -1))) {
                const dyad *g = dyad_cmp(&t, &alpha) < 0 ? &t : &alpha;
                if (!(rc = os_point(o, g))) rc = os_signed(o, g, 1, 0, 0);
            }
        } else if (!(rc = dyad_set_si(&t, 0, 0)) && !(rc = os_point(o, &t))) {
            if (!folded && dyad_cmp(&alpha, b2) < 0) rc = os_signed(o, &alpha, sign, 0, 0);
            else rc = os_signed(o, b2, sign, 1, 1);
        }
        goto done;
    }
    for (int n = 0; !rc && n < count; n++) {
        if ((rc = dyad_set_si(&t, ieee ? 2 * n : n, 0)) || (rc = dyad_add_exact(&t, &lo, &t))) break;
        /* the jump j = alpha / k or 2 alpha / o, with t = k or o */
        bigint k = big_magnitude(&t.m);
        const dyad *top = ieee ? &two_alpha : &alpha;
        if ((rc = ratio_of(&num, &den, top, &t))) break;
        /* where j lies against the box's ends: j < b2 has a right side, b1 < j a left side */
        dyad jd;
        dyad_init(&jd);
        int right, left;
        {
            /* compare num / den with b1 and b2 exactly: num vs den * b */
            dyad nd, dd;
            dyad_init(&nd);
            dyad_init(&dd);
            rc = dyad_from_big(&nd, &num, 0);
            if (!rc) rc = dyad_from_big(&dd, &den, 0);
            if (!rc) rc = dyad_mul_exact(&jd, &dd, b2);
            right = !rc && dyad_cmp(&nd, &jd) < 0;
            if (!rc) rc = dyad_mul_exact(&jd, &dd, b1);
            left = !rc && dyad_cmp(&jd, &nd) < 0;
            dyad_free(&nd);
            dyad_free(&dd);
        }
        dyad_free(&jd);
        if (rc) break;
        if (!ieee) {
            if ((rc = dyad_set_si(&t, 0, 0)) || (rc = os_point(o, &t))) break; /* R = 0 at the jump */
            if (folded) {
                /* left of j: (k + 1) beta - |a| -> |a| / k from below */
                if (left) rc = os_ratio(c, &num, &den, 0, 1, 0);
            } else if (right) {
                /* right of j: |a| - (k - 1) beta -> |a| / k from below; k = 1: |a| itself, attained */
                if (big_bits(&k) == 1) rc = os_signed(o, &alpha, sign, 0, 0);
                else rc = os_ratio(c, &num, &den, sign, !sign, 0);
            }
            continue;
        }
        /* ieee_remainder: right of j: +|a| / o from below, left: -|a| / o from above; o = 1: |a| at the tie and right */
        if (big_bits(&k) == 1) {
            if ((rc = os_signed(o, &alpha, s, 0, 0))) break;
            if (left) rc = os_signed(o, &alpha, !s, 1, 1);
            continue;
        }
        if ((rc = ratio_of(&num, &den, &alpha, &t))) break;
        if (right) rc = os_ratio(c, &num, &den, s, !s, 0);
        if (!rc && left) rc = os_ratio(c, &num, &den, !s, s, 0);
        /* at the tie the even quotient (o - 1) / 2 or (o + 1) / 2: +|a| / o where (o - 1) / 2 is even (o = 1 mod 4) */
        if (!rc) {
            int plus = !big_bit(&k, 1), neg = plus ? s : !s;
            rc = os_ratio(c, &num, &den, neg, !neg, 1);
        }
    }
done:
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_free(ds[k]);
    big_free(&num);
    big_free(&den);
    return rc;
}

/* Lemma Rm3 on the boxes [a1, a2] and [b1, b2], 0 not in the second: the corners, and the four edges' jumps. */
static int remainder_boxes(const rctx *c, int code, const dyad *a1, const dyad *a2, const dyad *b1, const dyad *b2) {
    dyad A1, A2, B1, B2;
    dyad *ds[] = {&A1, &A2, &B1, &B2};
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_init(ds[k]);
    value va, vb, r;
    value_init_(&va);
    value_init_(&vb);
    value_init_(&r);
    oset t;
    os_init(&t);
    rctx d = *c;
    int negative = dyad_sign(b2) < 0, flip = code == IM_REMAINDER && negative, rc = 0;
    /* fmod and ieee_remainder depend on |b|; remainder(a, b) = -remainder(-a, -b) */
    if (flip) {
        if (!(rc = dyad_neg(&A1, a2)) && !(rc = dyad_neg(&A2, a1)) && !(rc = dyad_neg(&B1, b2))) rc = dyad_neg(&B2, b1);
        d.o = &t;
    } else if (!(rc = dyad_copy(&A1, a1)) && !(rc = dyad_copy(&A2, a2))) {
        if (negative) {
            if (!(rc = dyad_neg(&B1, b2))) rc = dyad_neg(&B2, b1);
        } else if (!(rc = dyad_copy(&B1, b1))) {
            rc = dyad_copy(&B2, b2);
        }
    }
    for (int k = 0; !rc && k < 4; k++) {
        /* the corners */
        if (!(rc = value_dyad(&va, k & 1 ? &A2 : &A1, 0)) && !(rc = value_dyad(&vb, k & 2 ? &B2 : &B1, 0)) && !(rc = remainder_value(&r, code, &va, &vb)))
            rc = os_point(d.o, &r.v);
    }
    for (int k = 0; !rc && k < 2; k++) rc = edge_a(&d, code, &A1, &A2, k ? &B2 : &B1);
    for (int k = 0; !rc && k < 2; k++) rc = edge_b(&d, code, k ? &A2 : &A1, &B1, &B2);
    if (!rc && flip && t.any && !(rc = negate_range(&t.lo, &t.hi))) {
        /* the set negated into c's */
        int l = t.lo_lim;
        t.lo_lim = t.hi_lim;
        t.hi_lim = l;
        rc = os_merge(c->o, &t);
    }
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_free(ds[k]);
    dyad_free(&va.v);
    dyad_free(&vb.v);
    dyad_free(&r.v);
    os_free(&t);
    return rc;
}

/* The whole range of a remainder over the dividends [a1, a2] where the divisor's box [b1, b2] holds 0 (remainder.md,
   An earlier result as input): by the signs, no larger than |b|'s largest, and for fmod and ieee_remainder than |a|'s. */
static int remainder_whole(oset *o, int code, const dyad *a1, const dyad *a2, const dyad *b1, const dyad *b2) {
    dyad beta, zero, t;
    dyad_init(&beta);
    dyad_init(&zero);
    dyad_init(&t);
    int rc = dyad_abs(&beta, b1);
    if (!rc && !(rc = dyad_abs(&t, b2)) && dyad_cmp(&t, &beta) > 0) rc = dyad_copy(&beta, &t);
    if (rc || !beta.m.n) goto done;
    if ((rc = os_point(o, &zero))) goto done;
    if (code == IM_REMAINDER) {
        if (dyad_sign(b2) > 0) rc = os_limit(o, b2, 1);
        if (!rc && dyad_sign(b1) < 0) rc = os_limit(o, b1, 0);
    } else if (code == IM_FMOD) {
        if (dyad_sign(a2) > 0) rc = dyad_cmp(a2, &beta) < 0 ? os_point(o, a2) : os_limit(o, &beta, 1);
        if (!rc && dyad_sign(a1) < 0 && !(rc = dyad_neg(&t, a1))) rc = dyad_cmp(&t, &beta) < 0 ? os_point(o, a1) : os_signed(o, &beta, 1, 1, 1);
    } else if (!(rc = dyad_shift(&beta, -1)) && !(rc = dyad_abs(&t, a1))) {
        dyad u;
        dyad_init(&u);
        if (!(rc = dyad_abs(&u, a2)) && dyad_cmp(&u, &t) > 0) rc = dyad_copy(&t, &u);
        dyad_free(&u);
        const dyad *g = dyad_cmp(&t, &beta) < 0 ? &t : &beta;
        if (!rc && !(rc = os_point(o, g))) rc = os_signed(o, g, 1, 0, 0);
    }
done:
    dyad_free(&beta);
    dyad_free(&zero);
    dyad_free(&t);
    return rc;
}

/* The image of fmod, remainder (before its rounding) and ieee_remainder over the boxes of a and b. */
static int image_remainder(const rctx *c, int code, const ibox *a, const ibox *b) {
    oset *o = c->o;
    dyad zero;
    dyad_init(&zero);
    piece pa[2], pb[2];
    int na = finite_pieces(pa, a, &zero), nb = finite_pieces(pb, b, &zero), rc = 0;
    int b_values = nb || (b->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF));
    if ((a->flags | b->flags) & FLAG_NAN) o->flags |= FLAG_NAN;
    if ((a->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF)) && b_values) o->flags |= FLAG_NAN;
    for (int i = 0; !rc && i < na; i++) {
        const dyad *a1 = pa[i].lo, *a2 = pa[i].hi;
        for (int j = 0; !rc && j < nb; j++) {
            if (dyad_sign(pb[j].lo) <= 0 && dyad_sign(pb[j].hi) >= 0) {
                o->flags |= FLAG_NAN; /* a zero divisor */
                rc = remainder_whole(o, code, a1, a2, pb[j].lo, pb[j].hi);
            } else {
                rc = remainder_boxes(c, code, a1, a2, pb[j].lo, pb[j].hi);
            }
        }
        /* an infinite divisor: a itself, but remainder's addition gives the infinity where a has the other sign */
        for (int s = 0; !rc && s < 2; s++) {
            if (!(b->flags & (s ? FLAG_MINUS_INF : FLAG_PLUS_INF))) continue;
            if (code != IM_REMAINDER) {
                rc = os_range(o, a1, a2);
                continue;
            }
            int other = s ? dyad_sign(a2) > 0 : dyad_sign(a1) < 0, same = s ? dyad_sign(a1) <= 0 : dyad_sign(a2) >= 0;
            if (other) o->flags |= s ? FLAG_MINUS_INF : FLAG_PLUS_INF;
            if (same) rc = s ? os_range(o, a1, dyad_sign(a2) < 0 ? a2 : &zero) : os_range(o, dyad_sign(a1) > 0 ? a1 : &zero, a2);
        }
    }
    dyad_free(&zero);
    return rc;
}

/* ---------------------------------------------------------------- finishing */

/* r = the value of f next to x inside: the least value above x (up), or the greatest below it; strictly where strict. */
static int snap(dyad *r, int *finite, const floatfmt *f, const dyad *x, int up, int strict) {
    bigint bits;
    big_init(&bits);
    dyad t;
    dyad_init(&t);
    int kind = VALUE_NAN, neg, rc = 0;
    if (strict) {
        /* past x by less than any spacing of f: then the rounding away from x is strictly past it */
        if (!(rc = dyad_set_si(&t, up ? 1 : -1, f->emin - f->man_bits - 2))) rc = dyad_add_exact(&t, x, &t);
    } else {
        rc = dyad_copy(&t, x);
    }
    if (!rc) rc = encode_dyad(&bits, f, &t, up ? ROUND_TOWARD_POSITIVE : ROUND_TOWARD_NEGATIVE, OVERFLOW_IEEE);
    if (!rc) rc = floatfmt_decode(&kind, &neg, &r->m, &r->e, f, &bits);
    if (!rc) r->m.neg = neg && r->m.n;
    if (!rc && !r->m.n) r->e = 0;
    *finite = kind == VALUE_FINITE;
    big_free(&bits);
    dyad_free(&t);
    return rc;
}

/* The float64 encoding, rounded up, of the larger distance from ref to lo and hi. */
static int distance_of(bigint *tol, const floatfmt *f64, const dyad *lo, const dyad *hi, const dyad *ref) {
    dyad u, d;
    dyad_init(&u);
    dyad_init(&d);
    int rc = dyad_neg(&d, ref);
    if (!rc) rc = dyad_add_exact(&u, hi, &d);
    if (!rc && !(rc = dyad_neg(&d, lo))) rc = dyad_add_exact(&d, ref, &d);
    if (!rc) {
        const dyad *worst = dyad_cmp(&u, &d) >= 0 ? &u : &d;
        if (dyad_sign(worst) <= 0) {
            tol->n = 0;
            tol->neg = 0;
        } else {
            rc = encode_dyad(tol, f64, worst, ROUND_TOWARD_POSITIVE, OVERFLOW_IEEE);
        }
    }
    dyad_free(&u);
    dyad_free(&d);
    return rc;
}

/* Adds the output format's value for a real x past its largest finite value M (Lemma 3's overflow rule, with the
   output's rounding and overflow modes): its flag, or a finite value. */
static int add_overflow(oset *o, const dyad *x, const im_out *out) {
    bigint bits;
    big_init(&bits);
    value v;
    value_init_(&v);
    int rc = encode_dyad(&bits, &out->p.f, x, out->rnd, out->ovf);
    if (!rc) rc = floatfmt_decode(&v.kind, &v.neg, &v.v.m, &v.v.e, &out->p.f, &bits);
    if (!rc) {
        v.v.m.neg = v.neg && v.v.m.n;
        rc = os_value(o, &v);
    }
    big_free(&bits);
    dyad_free(&v.v);
    return rc;
}

/* A float output's ends from the image o (rounded: remainder's one rounding at each end, through the compute format to
   nearest with ties to even or away and directly (Lemma V), or with ROUNDED_ONCE directly only, as a remainder by a
   divisor the output does not hold rounds;
   otherwise each end a value of the format, an unattained limit moved to the value next to it inside, and a real end,
   such as a scalar the format does not hold, snapped inward). */
static int finish_float(oset *o, const im_out *out, int rounded) {
    const floatfmt *f = &out->p.f;
    dyad largest, theta, lo, hi, t;
    dyad *ds[] = {&largest, &theta, &lo, &hi, &t};
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_init(ds[k]);
    bigint bits;
    big_init(&bits);
    int rc = floatfmt_threshold(&theta, &largest, f);
    if (rc || !o->any) goto done;
    if (out->flush && (rc = dyad_set_si(&t, 1, out->emin)) == 0) {
        /* rule (b): a result below the output's threshold may be a zero */
        dyad m = o->lo; /* read-only view */
        m.m.neg = 0;
        if (dyad_sign(&o->lo) > 0 && dyad_cmp(&m, &t) < 0 && !(rc = dyad_set_si(&o->lo, 0, 0))) o->lo_lim = 0;
        m = o->hi;
        m.m.neg = 0;
        if (!rc && dyad_sign(&o->hi) < 0 && dyad_cmp(&m, &t) < 0 && !(rc = dyad_set_si(&o->hi, 0, 0))) o->hi_lim = 0;
    }
    if (rc) goto done;
    if (rounded) {
        /* each end through the compute format to nearest (either tie rule), then to the output, or to the output directly */
        int any = 0;
        oset r;
        os_init(&r);
        for (int side = 0; !rc && side < 2; side++) {
            const dyad *x = side ? &o->hi : &o->lo;
            for (int path = 0; !rc && path < (rounded == ROUNDED_ONCE ? 1 : 3); path++) {
                value v;
                value_init_(&v);
                if (path) {
                    if (!(rc = encode_dyad(&bits, &out->compute, x, path == 1 ? ROUND_NEAREST_EVEN : ROUND_NEAREST_AWAY, OVERFLOW_IEEE)) &&
                        !(rc = floatfmt_decode(&v.kind, &v.neg, &v.v.m, &v.v.e, &out->compute, &bits))) {
                        v.v.m.neg = v.neg && v.v.m.n;
                        bigint a = big_magnitude(&v.v.m);
                        rc = floatfmt_encode(&bits, f, v.kind, v.neg, &a, v.v.e, out->rnd, out->ovf);
                    }
                } else {
                    rc = encode_dyad(&bits, f, x, out->rnd, out->ovf);
                }
                if (!rc && !(rc = floatfmt_decode(&v.kind, &v.neg, &v.v.m, &v.v.e, f, &bits))) {
                    v.v.m.neg = v.neg && v.v.m.n;
                    rc = os_value(&r, &v);
                }
                dyad_free(&v.v);
            }
        }
        if (!rc) {
            o->flags |= r.flags;
            any = r.any;
            if (any && !(rc = dyad_copy(&o->lo, &r.lo))) rc = dyad_copy(&o->hi, &r.hi);
        }
        o->any = any;
        o->lo_lim = o->hi_lim = 0;
        os_free(&r);
        goto done;
    }
    /* the parts past the largest finite value M follow the output's overflow rule; the rest stays */
    if ((rc = dyad_neg(&t, &largest))) goto done;
    int past_hi = dyad_cmp(&o->hi, &largest) > 0, past_lo = dyad_cmp(&o->lo, &t) < 0;
    if (past_hi && (rc = add_overflow(o, &o->hi, out))) goto done;
    if (past_lo && (rc = add_overflow(o, &o->lo, out))) goto done;
    if (dyad_cmp(&o->lo, &largest) > 0 || dyad_cmp(&o->hi, &t) < 0) {
        o->any = 0; /* every value past M: its overflow value alone, added above */
        goto done;
    }
    if (past_hi && !(rc = dyad_copy(&o->hi, &largest))) o->hi_lim = 0;
    if (!rc && past_lo && !(rc = dyad_copy(&o->lo, &t))) o->lo_lim = 0;
    int fl, fh;
    if (!rc) rc = snap(&lo, &fl, f, &o->lo, 1, o->lo_lim);
    if (!rc) rc = snap(&hi, &fh, f, &o->hi, 0, o->hi_lim);
    if (rc) goto done;
    if (!fl || !fh || dyad_cmp(&lo, &hi) > 0) {
        /* no value of the format inside: the nearest ones */
        if (!(rc = snap(&lo, &fl, f, &o->lo, 0, 0))) rc = snap(&hi, &fh, f, &o->hi, 1, 0);
    }
    if (!rc && !(rc = dyad_copy(&o->lo, &lo))) rc = dyad_copy(&o->hi, &hi);
    o->lo_lim = o->hi_lim = 0;
done:
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_free(ds[k]);
    big_free(&bits);
    return rc;
}

/* o's ends moved inward to integers: lo to ceil(lo), or floor(lo) + 1 where it is an unattained limit; hi likewise. */
static int integer_ends(oset *o) {
    dyad one, t;
    dyad_init(&one);
    dyad_init(&t);
    int rc = dyad_set_si(&one, 1, 0);
    if (!rc) rc = to_integer(&t, &o->lo, o->lo_lim ? ROUND_TOWARD_NEGATIVE : ROUND_TOWARD_POSITIVE);
    if (!rc && o->lo_lim) rc = dyad_add_exact(&t, &t, &one);
    if (!rc) rc = dyad_copy(&o->lo, &t);
    if (!rc) rc = to_integer(&t, &o->hi, o->hi_lim ? ROUND_TOWARD_POSITIVE : ROUND_TOWARD_NEGATIVE);
    if (!rc && o->hi_lim && !(rc = dyad_neg(&one, &one))) rc = dyad_add_exact(&t, &t, &one);
    if (!rc) rc = dyad_copy(&o->hi, &t);
    o->lo_lim = o->hi_lim = 0;
    dyad_free(&one);
    dyad_free(&t);
    return rc;
}

/* An element's bounds from its image o and its reference's encoding ref (Lemma 3): the reference joined (unless !join,
   a named method's bounds measured from it), the tolerance its larger distance to the ends (NaN where the reference is
   not finite), and the flags. */
static int finish_set(bigint *tol, bigint *low, bigint *high, int *flags, oset *o, const im_out *out, const floatfmt *f64, const bigint *ref,
                      int rounded, int join) {
    value r;
    value_init_(&r);
    int rc = 0;
    if (out->p.is_int || out->is_bool) {
        /* integer and bool outputs: int_bounds, with the format's overflow rule (a bool is a byte of 0 and 1) */
        dyad z;
        dyad_init(&z);
        /* the reference joined where the image is empty: else the image holds its exact value, which the overflow rule
           maps to it, and under wrap the stored reference is no value of the image's own run of integers */
        if (join && !o->any && !(rc = intfmt_decode(&z.m, ref, out->p.itemsize, out->p.is_signed))) {
            if (!(rc = dyad_copy(&o->lo, &z))) rc = dyad_copy(&o->hi, &z);
        }
        /* the ends moved inward to integers (Lemma Im's moved-end rule): a limit to the next integer inside */
        if (!rc && o->any) rc = integer_ends(o);
        if (!rc && (o->lo.e < 0 || o->hi.e < 0 || dyad_cmp(&o->lo, &o->hi) > 0)) rc = EXACTREF_INTERNAL;
        bigint a, b;
        big_init(&a);
        big_init(&b);
        if (!rc && !(rc = big_shl(&a, &o->lo.m, o->lo.e)) && !(rc = big_shl(&b, &o->hi.m, o->hi.e)))
            rc = int_bounds(tol, low, high, f64, out->p.itemsize, out->p.is_signed, out->is_bool ? INT_OVERFLOW_SATURATE : out->ovf, &a, &b, ref);
        *flags = 0;
        big_free(&a);
        big_free(&b);
        dyad_free(&z);
        dyad_free(&r.v);
        return rc;
    }
    const floatfmt *f = &out->p.f;
    if ((rc = floatfmt_decode(&r.kind, &r.neg, &r.v.m, &r.v.e, f, ref))) goto done;
    r.v.m.neg = r.neg && r.v.m.n;
    if ((rc = finish_float(o, out, rounded))) goto done;
    if (join && r.kind == VALUE_FINITE) rc = os_point(o, &r.v);
    else if (join) o->flags |= flag_of(&r);
    if (rc) goto done;
    *flags = o->flags & FLAG_ALL;
    if (o->any) {
        if (!(rc = encode_dyad(low, f, &o->lo, ROUND_TOWARD_POSITIVE, OVERFLOW_IEEE))) rc = encode_dyad(high, f, &o->hi, ROUND_TOWARD_NEGATIVE, OVERFLOW_IEEE);
    } else if (!(rc = floatfmt_special(low, f, ENCODING_NAN, 0))) {
        rc = big_copy(high, low);
    }
    if (rc) goto done;
    if (r.kind != VALUE_FINITE) {
        rc = floatfmt_special(tol, f64, ENCODING_NAN, 0);
    } else if (!o->any) {
        tol->n = 0; /* no finite output (a method's bounds, not joined) */
        tol->neg = 0;
    } else {
        rc = distance_of(tol, f64, &o->lo, &o->hi, &r.v);
    }
done:
    dyad_free(&r.v);
    return rc;
}

/* finish_set with the reference joined. */
static int finish(bigint *tol, bigint *low, bigint *high, int *flags, oset *o, const im_out *out, const floatfmt *f64, const bigint *ref,
                  int rounded) {
    return finish_set(tol, low, high, flags, o, out, f64, ref, rounded, 1);
}

/* b's finite range in [*lo, *hi] (*any whether it has one), widened to 0 where a flush reads a stored value as a zero. */
static int finite_part(int *any, dyad *lo, dyad *hi, const ibox *b) {
    *any = b->any;
    if (!b->any) return 0;
    int rc = dyad_copy(lo, &b->lo);
    if (!rc) rc = dyad_copy(hi, &b->hi);
    if (!rc && b->fz && dyad_sign(lo) > 0) rc = dyad_set_si(lo, 0, 0);
    if (!rc && b->fz && dyad_sign(hi) < 0) rc = dyad_set_si(hi, 0, 0);
    return rc;
}

/* fdim over the boxes (minmax.md, An earlier result as input): max(x - y, 0) is continuous, non-decreasing in x and
   non-increasing in y, so its finite values run from the lower corner to the upper one; the infinities by C99's rule
   (x > y gives x - y, so +inf beside a smaller value, and +0 where x <= y, two equal infinities included). A flush's
   zero readings widen a box to 0, whose image holds the hull of the readings' values (rule (a)). Each end is rounded
   when finished, as subtract's model rounds the difference. */
static int image_fdim(oset *o, const ibox *x, const ibox *y) {
    dyad xlo, xhi, ylo, yhi, lo, hi, t;
    dyad *ds[] = {&xlo, &xhi, &ylo, &yhi, &lo, &hi, &t};
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_init(ds[k]);
    int xany, yany, rc = finite_part(&xany, &xlo, &xhi, x);
    if (!rc) rc = finite_part(&yany, &ylo, &yhi, y);
    int xp = x->flags & FLAG_PLUS_INF, xm = x->flags & FLAG_MINUS_INF, yp = y->flags & FLAG_PLUS_INF, ym = y->flags & FLAG_MINUS_INF;
    if ((x->flags | y->flags) & FLAG_NAN) o->flags |= FLAG_NAN;
    if (!rc && xany && yany) {
        /* [max(a_x - b_y, 0), max(b_x - a_y, 0)] */
        if (!(rc = dyad_neg(&t, &yhi)) && !(rc = dyad_add_exact(&lo, &xlo, &t)) && dyad_sign(&lo) < 0) rc = dyad_set_si(&lo, 0, 0);
        if (!rc && !(rc = dyad_neg(&t, &ylo)) && !(rc = dyad_add_exact(&hi, &xhi, &t)) && dyad_sign(&hi) < 0) rc = dyad_set_si(&hi, 0, 0);
        if (!rc) rc = os_range(o, &lo, &hi);
    }
    /* +inf where x may exceed y through an infinity; +0 where x <= y may hold through one */
    if ((xp && (yany || ym)) || (ym && xany)) o->flags |= FLAG_PLUS_INF;
    if (!rc && ((xany && yp) || (xm && (yany || yp || ym)) || (xp && yp)) && !(rc = dyad_set_si(&t, 0, 0))) rc = os_point(o, &t);
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_free(ds[k]);
    return rc;
}

/* The image of code over the boxes b (Lemma Im and each code's rules); rounded: a remainder's image is rounded once. */
static int image_of(oset *o, int code, const ibox *b, const im_operand *ops, const im_out *out, int64_t w, int rounded) {
    switch (code) {
    case IM_RELU:
    case IM_CLIP:
    case IM_CLIP_TENSOR:
    case IM_MAXIMUM:
    case IM_MINIMUM:
    case IM_FMAX:
    case IM_FMIN:
        return image_select(o, code, b, ops);
    case IM_THRESHOLD:
    case IM_HARDSHRINK:
        return image_parameter(o, code, b);
    case IM_COPYSIGN:
        return image_copysign(o, &b[0], &b[1]);
    case IM_HEAVISIDE:
        return image_heaviside(o, &b[0], &b[1]);
    case IM_EQ:
    case IM_NE:
    case IM_LT:
    case IM_LE:
    case IM_GT:
    case IM_GE:
    case IM_UNORDERED:
        return image_compare(o, code, &b[0], &b[1]);
    case IM_AND:
    case IM_OR:
    case IM_XOR:
        return image_logic(o, code, &b[0], &b[1]);
    case IM_BITAND:
    case IM_BITOR:
    case IM_BITXOR: {
        /* exact operands give the value; an uncertain integer the format's full range (bitwise.md) */
        int exact = b[0].any && b[1].any && !dyad_cmp(&b[0].lo, &b[0].hi) && !dyad_cmp(&b[1].lo, &b[1].hi), zero[3] = {0, 0, 0}, rc;
        if (exact) {
            value a[2], r;
            value_init_(&a[0]);
            value_init_(&a[1]);
            value_init_(&r);
            rc = value_dyad(&a[0], &b[0].lo, 0);
            if (!rc) rc = value_dyad(&a[1], &b[1].lo, 0);
            if (!rc) rc = im_eval(&r, code, a, zero, ops, out->rnd);
            if (!rc) rc = os_point(o, &r.v);
            dyad_free(&a[0].v);
            dyad_free(&a[1].v);
            dyad_free(&r.v);
            return rc;
        }
        dyad u, v;
        dyad_init(&u);
        dyad_init(&v);
        if (!(rc = intfmt_range(&u.m, &v.m, ops[0].p.itemsize, ops[0].p.is_signed))) rc = os_range(o, &u, &v);
        dyad_free(&u);
        dyad_free(&v);
        return rc;
    }
    case IM_FMOD:
    case IM_REMAINDER:
    case IM_IEEE_REMAINDER: {
        /* an integer or bool output has no float format: its limits move to the next integer inside */
        rctx c = {o, out->p.is_int || out->is_bool ? NULL : &out->p.f, rounded, w};
        return image_remainder(&c, code, &b[0], &b[1]);
    }
    case IM_WHERE:
        return image_where(o, b);
    case IM_FDIM:
        return image_fdim(o, &b[0], &b[1]);
    default:
        return image_unary(o, code, &b[0], &ops[0], out->rnd);
    }
}

/* The bounds of elements i0 .. i1 - 1 (tolerance, low, high, flags), refs the reference's encodings. */
int image_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int code, int nops, const im_operand *ops,
                 size_t i0, size_t i1, const im_out *out, const floatfmt *f64, const unsigned char *refs, int64_t w) {
    ibox b[3];
    for (int s = 0; s < 3; s++) ibox_init(&b[s]);
    oset o;
    os_init(&o);
    bigint tol, low, high, ref;
    big_init(&tol);
    big_init(&low);
    big_init(&high);
    big_init(&ref);
    size_t size = part_size(&out->p);
    /* integer remainders and fdim are exact (remainder.md, Integer inputs): only a float output rounds */
    int rc = nops < 1 || nops > 3 ? EXACTREF_INTERNAL : 0, rounded = (code == IM_REMAINDER || code == IM_FDIM) && !out->p.is_int && !out->is_bool;
    for (int s = 0; !rc && s < nops && (code == IM_FMOD || code == IM_IEEE_REMAINDER) && !out->p.is_int && !out->is_bool; s++) {
        /* a remainder by a divisor the output does not hold (a scalar, an integer read in the format) is rounded once
           (remainder.md, A scalar divisor) */
        int held = 1;
        if (!ops[s].data) continue;
        if (!ops[s].p.is_int) rc = format_holds(&held, &out->p, &ops[s].p);
        else if (ops[s].conv) held = 8 * ops[s].p.itemsize - ops[s].p.is_signed <= out->p.f.man_bits + 1 && 8 * ops[s].p.itemsize <= out->p.f.emax;
        if (!held) rounded = ROUNDED_ONCE;
    }
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t k = i - i0;
        int found = 0;
        for (int s = 0; !rc && s < nops; s++)
            if (ops[s].data) rc = read_box(&b[s], &ops[s], i, out->flush);
        if (rc) break;
        os_clear(&o);
        if ((rc = image_of(&o, code, b, ops, out, w, rounded != 0)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = finish(&tol, &low, &high, &found, &o, out, f64, &ref, rounded)))
            break;
        bytes_store(tols + k * 8, 8, &tol);
        bytes_store(lows + k * size, size, &low);
        bytes_store(highs + k * size, size, &high);
        flags[k] = (unsigned char)found;
    }
    for (int s = 0; s < 3; s++) ibox_free(&b[s]);
    os_free(&o);
    big_free(&tol);
    big_free(&low);
    big_free(&high);
    big_free(&ref);
    return rc;
}

/* ---------------------------------------------------------------- gradients */

/* The mask kind PyTorch's formula gives operand `which` of code where the operands that are NaN are nan[] and the
   others are ordered as r01, r02, r12 (-1, 0, 1: the first below, equal to, above the second); *extra the other kind
   the bounds hold there, where the derivative does not exist and PyTorch's devices disagree (Decisions 3 and 8). The
   operands are those of the code, abs's and relu's second the exact zero and hardshrink's third -lambda. */
static int mask_rule(int code, int which, const int *nan, const int *present, int r01, int r02, int r12, int *extra) {
    *extra = 0;
    switch (code) {
    case IM_NEGATIVE:
        return IM_MASK_MINUS;
    case IM_ABS:
        if (nan[0] || r01 == 0) return IM_MASK_TIMES_ZERO;
        return r01 > 0 ? IM_MASK_PLUS : IM_MASK_MINUS;
    case IM_SIGN:
    case IM_FLOOR:
    case IM_CEIL:
    case IM_TRUNC:
    case IM_ROUND:
    case IM_ROUND_AWAY:
        return IM_MASK_ZERO;
    case IM_FRAC:
    case IM_MODF_FRAC:
    case IM_FMOD:
    case IM_REMAINDER:
    case IM_IEEE_REMAINDER:
        return IM_MASK_GRAD;
    case IM_RELU:
    case IM_THRESHOLD:
        /* grad above the kink, 0 at and below it; grad at a NaN x */
        if (nan[0]) {
            *extra = IM_MASK_ZERO;
            return IM_MASK_GRAD;
        }
        if (r01 == 0) *extra = IM_MASK_GRAD;
        return r01 > 0 ? IM_MASK_GRAD : IM_MASK_ZERO;
    case IM_HARDSHRINK:
        if (nan[0]) {
            *extra = IM_MASK_GRAD;
            return IM_MASK_ZERO;
        }
        if (r01 > 0 || r02 < 0) return IM_MASK_GRAD;
        if (r01 == 0 || r02 == 0) *extra = IM_MASK_GRAD;
        return IM_MASK_ZERO;
    case IM_CLIP:
        /* scalar bounds: grad strictly inside, 0 outside, 0 and grad at a bound and at a NaN x or bound */
        if (nan[0] || (present[1] && nan[1]) || (present[2] && nan[2])) {
            *extra = IM_MASK_GRAD;
            return IM_MASK_ZERO;
        }
        if ((present[1] && r01 < 0) || (present[2] && r02 > 0)) return IM_MASK_ZERO;
        if ((present[1] && r01 == 0) || (present[2] && r02 == 0)) {
            *extra = IM_MASK_GRAD;
            return IM_MASK_ZERO;
        }
        return IM_MASK_GRAD;
    case IM_CLIP_TENSOR: {
        if (!present[1] || !present[2]) {
            /* one tensor bound: maximum or minimum */
            int other = present[1] ? 1 : 2, nn[2] = {nan[0], nan[other]}, p2[2] = {1, 1};
            int w = which == 0 ? 0 : 1, r = present[1] ? r01 : r02;
            return mask_rule(present[1] ? IM_MAXIMUM : IM_MINIMUM, w, nn, p2, r, 0, 0, extra);
        }
        if (which == 0) {
            if (nan[0]) return IM_MASK_GRAD;
            if ((!nan[1] && r01 < 0) || (!nan[2] && r02 > 0)) return IM_MASK_ZERO;
            if (!nan[1] && !nan[2] && r12 < 0 && (r01 == 0 || r02 == 0)) return IM_MASK_HALF;
            return IM_MASK_GRAD;
        }
        if (nan[1] || nan[2] || nan[0]) return (which == 2 && !nan[1] && !nan[2] && r12 > 0) ? IM_MASK_GRAD : IM_MASK_ZERO;
        if (which == 1) {
            if (r12 > 0) return IM_MASK_ZERO;
            if (r01 < 0) return IM_MASK_GRAD;
            return r01 == 0 && r12 < 0 ? IM_MASK_HALF : IM_MASK_ZERO;
        }
        if (r12 > 0 || r02 > 0) return IM_MASK_GRAD;
        return r02 == 0 && r12 < 0 ? IM_MASK_HALF : IM_MASK_ZERO;
    }
    case IM_MAXIMUM:
    case IM_MINIMUM: {
        if (nan[0] || nan[1]) return IM_MASK_GRAD;
        int r = which == 0 ? r01 : -r01;
        if (code == IM_MINIMUM) r = -r;
        return r > 0 ? IM_MASK_GRAD : r == 0 ? IM_MASK_HALF : IM_MASK_ZERO;
    }
    case IM_FDIM:
        /* grad to x and -grad to y where x > y, +0 where x <= y (0 and that value at x = y), NaN at a NaN operand */
        if (nan[0] || nan[1]) return IM_MASK_NAN;
        if (r01 == 0) *extra = which ? IM_MASK_NEG : IM_MASK_GRAD;
        return r01 > 0 ? (which ? IM_MASK_NEG : IM_MASK_GRAD) : IM_MASK_ZERO;
    case IM_FMAX:
    case IM_FMIN: {
        /* grad to the operand returned, to x where both are NaN (PyTorch 2.15.0) */
        if (which == 0 && nan[1]) return IM_MASK_GRAD;
        if (which == 0 && nan[0]) return IM_MASK_ZERO;
        if (which == 1 && nan[1]) return IM_MASK_ZERO;
        if (which == 1 && nan[0]) return IM_MASK_GRAD;
        int r = which == 0 ? r01 : -r01;
        if (code == IM_FMIN) r = -r;
        return r > 0 ? IM_MASK_GRAD : r == 0 ? IM_MASK_HALF : IM_MASK_ZERO;
    }
    default:
        return -1;
    }
}

/* The operands of code's mask: its own, with abs's and relu's exact zero and hardshrink's -lambda added. */
static int mask_operands(ibox *b, int *present, int code, int nops, const im_operand *ops) {
    for (int s = 0; s < 3; s++) present[s] = s < nops && ops[s].data;
    if (code == IM_ABS || code == IM_RELU) {
        present[1] = 1;
        return zero_box(&b[1]);
    }
    if (code == IM_HARDSHRINK) {
        present[2] = 1;
        return negated_box(&b[2], &b[1]);
    }
    return 0;
}

/* The reference's (or the normal answer's) mask kind at the operands' values. */
static int mask_at(int *kind, int code, int which, const value *a, const int *present) {
    if (code == IM_COPYSIGN) {
        if (which) *kind = IM_MASK_ZERO;
        else if (a[0].kind == VALUE_NAN) *kind = IM_MASK_NAN;
        else if (is_zero(&a[0])) *kind = IM_MASK_TIMES_ZERO;
        else *kind = a[0].neg == a[1].neg ? IM_MASK_PLUS : IM_MASK_MINUS;
        return 0;
    }
    if (code == IM_WHERE) {
        *kind = (which == 1) == truth(&a[0]) ? IM_MASK_GRAD : IM_MASK_ZERO;
        return 0;
    }
    int nan[3], r[3] = {0, 0, 0}, extra;
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int s = 0; s < 3; s++) nan[s] = present[s] && a[s].kind == VALUE_NAN;
    for (int p = 0; p < 3; p++) {
        int i = pairs[p][0], j = pairs[p][1];
        if (present[i] && present[j] && !nan[i] && !nan[j]) r[p] = xcmp(&a[i], &a[j]);
    }
    *kind = mask_rule(code, which, nan, present, r[0], r[1], r[2], &extra);
    return *kind < 0 ? EXACTREF_INTERNAL : 0;
}

/* Whether three orders r01, r02 and r12 are those of some three values. */
static int consistent(int r01, int r02, int r12) {
    /* x vs hi follows from x vs lo and lo vs hi where they agree in direction */
    if (r01 <= 0 && r12 <= 0) return (r01 < 0 || r12 < 0) ? r02 < 0 : r02 == 0;
    if (r01 >= 0 && r12 >= 0) return (r01 > 0 || r12 > 0) ? r02 > 0 : r02 == 0;
    return 1;
}

/* *set = every mask kind over the boxes b (Lemma Im on the piecewise constant derivative): each operand NaN where its
   flags allow, and the orders the boxes allow between the others (zero readings included). */
static int mask_set(int *set, int code, int which, const ibox *b, const int *present) {
    *set = 0;
    if (code == IM_COPYSIGN) {
        if (which) {
            *set = IM_MASK_ZERO;
            return 0;
        }
        const ibox *x = &b[0];
        int xs = sign_bits(x) & ~0, ys = sign_bits(&b[1]);
        if (x->flags & FLAG_NAN) *set |= IM_MASK_NAN;
        if (x->zeros || x->fz) *set |= IM_MASK_TIMES_ZERO;
        int pos = (x->any && dyad_sign(&x->hi) > 0) || (x->flags & FLAG_PLUS_INF), neg = (x->any && dyad_sign(&x->lo) < 0) || (x->flags & FLAG_MINUS_INF);
        (void)xs;
        if ((pos && (ys & ZERO_PLUS)) || (neg && (ys & ZERO_MINUS))) *set |= IM_MASK_PLUS;
        if ((pos && (ys & ZERO_MINUS)) || (neg && (ys & ZERO_PLUS))) *set |= IM_MASK_MINUS;
        return 0;
    }
    if (code == IM_WHERE) {
        int t = truths(&b[0]);
        if (t & 1) *set |= which == 1 ? IM_MASK_GRAD : IM_MASK_ZERO;
        if (t & 2) *set |= which == 1 ? IM_MASK_ZERO : IM_MASK_GRAD;
        return 0;
    }
    int may_nan[3], may_num[3], ord[3] = {0, 0, 0};
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int s = 0; s < 3; s++) {
        may_nan[s] = present[s] && (b[s].flags & FLAG_NAN);
        may_num[s] = present[s] && (b[s].any || b[s].fz || (b[s].flags & (FLAG_PLUS_INF | FLAG_MINUS_INF)));
    }
    for (int p = 0; p < 3; p++)
        if (present[pairs[p][0]] && present[pairs[p][1]]) ord[p] = orders(&b[pairs[p][0]], &b[pairs[p][1]]);
    for (int pattern = 0; pattern < 8; pattern++) {
        int nan[3], ok = 1;
        for (int s = 0; s < 3; s++) {
            nan[s] = (pattern >> s) & 1;
            if (!present[s] ? nan[s] : nan[s] ? !may_nan[s] : !may_num[s]) ok = 0;
        }
        if (!ok) continue;
        int use[3];
        for (int p = 0; p < 3; p++) use[p] = present[pairs[p][0]] && present[pairs[p][1]] && !nan[pairs[p][0]] && !nan[pairs[p][1]];
        for (int r01 = -1; r01 <= 1; r01++) {
            if (use[0] ? !(ord[0] & (1 << (r01 + 1))) : r01) continue;
            for (int r02 = -1; r02 <= 1; r02++) {
                if (use[1] ? !(ord[1] & (1 << (r02 + 1))) : r02) continue;
                for (int r12 = -1; r12 <= 1; r12++) {
                    if (use[2] ? !(ord[2] & (1 << (r12 + 1))) : r12) continue;
                    if (use[0] && use[1] && use[2] && !consistent(r01, r02, r12)) continue;
                    int extra, kind = mask_rule(code, which, nan, present, r01, r02, r12, &extra);
                    if (kind < 0) return EXACTREF_INTERNAL;
                    *set |= kind | extra;
                }
            }
        }
    }
    return 0;
}

/* Whether a mask kind is an arithmetic step on grad (a flush reads grad and may zero the result). */
static int arithmetic_mask(int kind) { return kind & (IM_MASK_HALF | IM_MASK_PLUS | IM_MASK_MINUS | IM_MASK_TIMES_ZERO); }

/* r = the mask kind applied to the gradient value g, exactly (grad / 2 before its rounding). */
static int apply_mask(value *r, int kind, const value *g) {
    int rc;
    switch (kind) {
    case IM_MASK_ZERO:
        return value_special(r, VALUE_FINITE, 0);
    case IM_MASK_GRAD:
    case IM_MASK_PLUS:
        return value_copy_(r, g);
    case IM_MASK_NEG:
    case IM_MASK_MINUS:
        if ((rc = value_copy_(r, g))) return rc;
        r->neg = !g->neg;
        return dyad_neg(&r->v, &g->v);
    case IM_MASK_HALF:
        if ((rc = value_copy_(r, g))) return rc;
        return g->kind == VALUE_FINITE ? dyad_shift(&r->v, -1) : 0;
    case IM_MASK_TIMES_ZERO:
        return g->kind == VALUE_FINITE ? value_special(r, VALUE_FINITE, g->neg) : value_special(r, VALUE_NAN, 0);
    default:
        return value_special(r, VALUE_NAN, 0);
    }
}

/* ---------------------------------------------------------------- the remainders' gradient in b (remainder.md, Backward):
   -grad k, k the integer quotient the remainder subtracts, not a mask */

/* Whether operand `which` of code takes this gradient. */
static int quotient_gradient(int code, int which) {
    return which == 1 && (code == IM_FMOD || code == IM_REMAINDER || code == IM_IEEE_REMAINDER);
}

/* The rounding of a / b to k: toward zero for fmod, toward -inf for remainder, to nearest even for ieee_remainder. */
static int quotient_rounding(int code) { return code == IM_FMOD ? ROUND_TOWARD_ZERO : code == IM_REMAINDER ? ROUND_TOWARD_NEGATIVE : ROUND_NEAREST_EVEN; }

/* k = the integer quotient code subtracts at a and b: NaN where the forward is NaN (a NaN operand, b = 0, an infinite
   a); for an infinite b and a finite a, 0, but -1 for remainder where a is nonzero with the other sign (the forward is
   then the infinity b); a zero k has the sign of a / b, as PyTorch's quotient does. */
static int remainder_quotient(value *k, int code, const value *a, const value *b) {
    if (a->kind == VALUE_NAN || b->kind == VALUE_NAN || a->kind == VALUE_INFINITE || is_zero(b)) return value_special(k, VALUE_NAN, 0);
    int neg = a->neg != b->neg;
    if (b->kind == VALUE_INFINITE) {
        if (code == IM_REMAINDER && a->v.m.n && neg) return value_int(k, -1);
        return value_special(k, VALUE_FINITE, neg);
    }
    int rc = ratio_integer(&k->v, &a->v, &b->v, 0, quotient_rounding(code));
    k->kind = VALUE_FINITE;
    k->neg = k->v.m.n ? k->v.m.neg : neg;
    return rc;
}

/* r = -g k exactly (k finite or NaN), by IEEE 754's rules: NaN for a NaN factor and for an infinite g times a zero k. */
static int negated_product(value *r, const value *g, const value *k) {
    if (g->kind == VALUE_NAN || k->kind == VALUE_NAN) return value_special(r, VALUE_NAN, 0);
    int neg = (!g->neg) != k->neg;
    if (g->kind == VALUE_INFINITE) return k->v.m.n ? value_special(r, VALUE_INFINITE, neg) : value_special(r, VALUE_NAN, 0);
    int rc = dyad_mul_exact(&r->v, &g->v, &k->v);
    if (!rc && r->v.m.n) r->v.m.neg = !r->v.m.neg;
    r->kind = VALUE_FINITE;
    r->neg = r->v.m.n ? r->v.m.neg : neg;
    return rc;
}

/* r = x rounded to nearest to p bits with no exponent limit (the model's fl*), ties to even, or away from zero with
   away. */
static int round_bits(dyad *r, const dyad *x, int64_t p, int away) {
    dyad lo, hi, mid;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&mid);
    int rc = dyad_rnd(&lo, x, p, 0);
    if (!rc) rc = dyad_rnd(&hi, x, p, 1);
    if (!rc && !dyad_cmp(&lo, &hi)) {
        rc = dyad_copy(r, &lo);
    } else if (!rc && !(rc = dyad_add_exact(&mid, &lo, &hi)) && !(rc = dyad_shift(&mid, -1))) {
        /* at the tie the neighbor with an even p-bit significand (fewer than p significant bits), or the larger one */
        int c = dyad_cmp(x, &mid);
        const dyad *tie = away ? (dyad_sign(x) > 0 ? &hi : &lo) : big_bits(&lo.m) - big_trailing(&lo.m) < p ? &lo : &hi;
        rc = dyad_copy(r, c < 0 ? &lo : c > 0 ? &hi : tie);
    }
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&mid);
    return rc;
}

/* r = the gradient in b at a, b and grad g: the reference -g k, or with readings the normal answer's value before its
   last rounding, -g fl*(k) with k rounded to the compute format's precision and the product rounded in that format. */
static int quotient_grad_at(value *r, int code, const value *a, const value *b, const value *g, const im_out *out, int readings, bigint *bits) {
    value k;
    value_init_(&k);
    int rc = remainder_quotient(&k, code, a, b);
    if (!rc && readings && k.kind == VALUE_FINITE && k.v.m.n) rc = round_bits(&k.v, &k.v, out->compute.man_bits + 1, 0);
    if (!rc) rc = negated_product(r, g, &k);
    if (!rc && readings && r->kind == VALUE_FINITE && r->v.m.n && !(rc = encode_dyad(bits, &out->compute, &r->v, ROUND_NEAREST_EVEN, OVERFLOW_IEEE)) &&
        !(rc = floatfmt_decode(&r->kind, &r->neg, &r->v.m, &r->v.e, &out->compute, bits)))
        r->v.m.neg = r->neg && r->v.m.n;
    dyad_free(&k.v);
    return rc;
}

/* The integer quotients k over the boxes a and b: [klo, khi] (*any where some are finite), *nan where the forward may be
   NaN, *unbounded where b's box holds 0, so that k has no bound. A zero reading of a gives k = 0, of b NaN. */
static int quotient_range(int *any, dyad *klo, dyad *khi, int *nan, int *unbounded, int code, const ibox *a, const ibox *b) {
    dyad zero, n;
    dyad_init(&zero);
    dyad_init(&n);
    piece pa[2], pb[2];
    int na = finite_pieces(pa, a, &zero), nb = finite_pieces(pb, b, &zero), rc = 0, rnd = quotient_rounding(code);
    *any = *nan = *unbounded = 0;
    if ((a->flags | b->flags) & FLAG_NAN) *nan = 1;
    if ((a->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF)) && (nb || (b->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF)))) *nan = 1;
    for (int i = 0; !rc && i < na; i++) {
        for (int j = 0; !rc && j < nb; j++) {
            if (dyad_sign(pb[j].lo) <= 0 && dyad_sign(pb[j].hi) >= 0) {
                *nan = 1; /* a zero divisor; a box with values beside it has no bound */
                if (dyad_sign(pb[j].lo) < 0 || dyad_sign(pb[j].hi) > 0) *unbounded = 1;
                continue;
            }
            /* k is monotone in a / b, which is extreme at the corners */
            for (int c = 0; !rc && c < 4; c++) {
                if ((rc = ratio_integer(&n, c & 1 ? pa[i].hi : pa[i].lo, c & 2 ? pb[j].hi : pb[j].lo, 0, rnd))) break;
                if (!*any || dyad_cmp(&n, klo) < 0) rc = dyad_copy(klo, &n);
                if (!rc && (!*any || dyad_cmp(&n, khi) > 0)) rc = dyad_copy(khi, &n);
                *any = 1;
            }
        }
        /* an infinite divisor: k = 0, and -1 for remainder where a is nonzero with the other sign */
        for (int s = 0; !rc && s < 2; s++) {
            if (!(b->flags & (s ? FLAG_MINUS_INF : FLAG_PLUS_INF))) continue;
            int64_t v = code == IM_REMAINDER && (s ? dyad_sign(pa[i].hi) > 0 : dyad_sign(pa[i].lo) < 0) ? -1 : 0;
            for (int64_t t = v; !rc && t <= 0; t++) {
                if ((rc = dyad_set_si(&n, t, 0))) break;
                if (!*any || dyad_cmp(&n, klo) < 0) rc = dyad_copy(klo, &n);
                if (!rc && (!*any || dyad_cmp(&n, khi) > 0)) rc = dyad_copy(khi, &n);
                *any = 1;
            }
        }
    }
    dyad_free(&zero);
    dyad_free(&n);
    return rc;
}

/* The default model's values over the boxes (remainder.md, Backward, the default model and An uncertain input): -g K at
   the ends of grad's box and of K = fl*(k) over k's range (the product is bilinear and fl* monotone), each still to be
   rounded through the compute format or directly; an infinite grad gives an infinity, or NaN times k = 0. */
static int quotient_image(oset *o, int code, const ibox *a, const ibox *b, const ibox *g, const im_out *out) {
    dyad klo, khi, kr[2], zero, t, theta, largest;
    dyad *ds[] = {&klo, &khi, &kr[0], &kr[1], &zero, &t, &theta, &largest};
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_init(ds[k]);
    piece pg[2];
    int any, nan, unbounded, ng = finite_pieces(pg, g, &zero);
    int rc = quotient_range(&any, &klo, &khi, &nan, &unbounded, code, a, b);
    if (rc) goto done;
    if (nan || (g->flags & FLAG_NAN)) o->flags |= FLAG_NAN;
    if (unbounded && (ng || (g->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF)))) {
        /* no bound: every value and both infinities */
        o->flags |= FLAG_PLUS_INF | FLAG_MINUS_INF;
        if (!(rc = floatfmt_threshold(&theta, &largest, &out->p.f)) && !(rc = dyad_neg(&t, &largest))) rc = os_range(o, &t, &largest);
        goto done;
    }
    if (!any) goto done;
    /* K's ends: the lower end's least rounding and the upper end's greatest, of either tie rule (Lemma V) */
    int64_t p = out->compute.man_bits + 1;
    if ((rc = round_bits(&kr[0], &klo, p, dyad_sign(&klo) < 0)) || (rc = round_bits(&kr[1], &khi, p, dyad_sign(&khi) > 0))) goto done;
    for (int i = 0; !rc && i < ng; i++) {
        for (int c = 0; !rc && c < 4; c++) {
            if ((rc = dyad_mul_exact(&t, c & 1 ? pg[i].hi : pg[i].lo, &kr[c >> 1]))) break;
            if (t.m.n) t.m.neg = !t.m.neg;
            rc = os_point(o, &t);
        }
    }
    for (int s = 0; !rc && s < 2; s++) {
        /* -(+inf) K: -inf for K > 0, +inf for K < 0, NaN for K = 0; -(-inf) K the mirror */
        if (!(g->flags & (s ? FLAG_MINUS_INF : FLAG_PLUS_INF))) continue;
        if (dyad_sign(&kr[1]) > 0) o->flags |= s ? FLAG_PLUS_INF : FLAG_MINUS_INF;
        if (dyad_sign(&kr[0]) < 0) o->flags |= s ? FLAG_MINUS_INF : FLAG_PLUS_INF;
        if (dyad_sign(&kr[0]) <= 0 && dyad_sign(&kr[1]) >= 0) o->flags |= FLAG_NAN;
    }
done:
    for (size_t k = 0; k < sizeof ds / sizeof *ds; k++) dyad_free(ds[k]);
    return rc;
}

/* The gradient in b summed over its copies (foundations.md, Gradients of exact-value operations): output i the exact sum
   of the per-copy references at positions[i width + c], c < width (-1: none), rounded once; NaN where a term is NaN or
   infinities of both signs meet, an infinity where one does; an exact zero is -0 where every term is -0 (or rounding is
   toward -inf), else +0. */
int image_quotient_grad_sum(unsigned char *enc, unsigned char *eflags, unsigned char *mids, int code, const im_operand *ops, const im_operand *g,
                            const int64_t *positions, size_t width, size_t i0, size_t i1, const im_out *out) {
    value a[2], gv, v, r;
    int snan;
    for (int s = 0; s < 2; s++) value_init_(&a[s]);
    value_init_(&gv);
    value_init_(&v);
    value_init_(&r);
    bigint bits;
    big_init(&bits);
    int rc = code == IM_FMOD || code == IM_REMAINDER || code == IM_IEEE_REMAINDER ? 0 : EXACTREF_INTERNAL;
    for (size_t i = i0; !rc && i < i1; i++) {
        int nan = 0, pinf = 0, ninf = 0, terms = 0, negative_zeros = 1;
        if ((rc = dyad_set_si(&r.v, 0, 0))) break;
        for (size_t c = 0; !rc && c < width; c++) {
            int64_t at = positions[i * width + c];
            if (at < 0) continue;
            if ((rc = read_value(&a[0], &snan, &ops[0], (size_t)at)) || (rc = read_value(&a[1], &snan, &ops[1], (size_t)at)) ||
                (rc = read_value(&gv, &snan, g, (size_t)at)) || (rc = quotient_grad_at(&v, code, &a[0], &a[1], &gv, out, 0, &bits)))
                break;
            terms++;
            if (v.kind == VALUE_NAN) nan = 1;
            else if (v.kind == VALUE_INFINITE) *(v.neg ? &ninf : &pinf) = 1;
            else if (!(v.v.m.n == 0 && v.neg)) negative_zeros = 0;
            if (v.kind == VALUE_FINITE) rc = dyad_add_exact(&r.v, &r.v, &v.v);
        }
        if (rc) break;
        if (nan || (pinf && ninf)) rc = value_special(&r, VALUE_NAN, 0);
        else if (pinf || ninf) rc = value_special(&r, VALUE_INFINITE, ninf);
        else rc = value_dyad(&r, &r.v, (terms && negative_zeros) || out->rnd == ROUND_TOWARD_NEGATIVE);
        if (!rc) rc = store_out(enc, eflags, mids, i - i0, &r, out, &bits);
    }
    for (int s = 0; s < 2; s++) dyad_free(&a[s].v);
    dyad_free(&gv.v);
    dyad_free(&v.v);
    dyad_free(&r.v);
    big_free(&bits);
    return rc;
}

/* The gradient's reference (or with readings its normal answer) for operand `which` of code, elements i0 .. i1 - 1: the
   mask at the operands' values applied to grad's. */
int image_grad_reference(unsigned char *enc, unsigned char *eflags, unsigned char *mids, int code, int which, int nops, const im_operand *ops,
                         const im_operand *g, size_t i0, size_t i1, const im_out *out, int readings) {
    value a[3], gv, r;
    int snan, present[3];
    for (int s = 0; s < 3; s++) value_init_(&a[s]);
    value_init_(&gv);
    value_init_(&r);
    ibox b[3];
    for (int s = 0; s < 3; s++) ibox_init(&b[s]);
    bigint bits;
    big_init(&bits);
    int rc = nops < 1 || nops > 3 ? EXACTREF_INTERNAL : mask_operands(b, present, code, nops, ops);
    for (size_t i = i0; !rc && i < i1; i++) {
        int kind;
        for (int s = 0; !rc && s < nops; s++)
            if (ops[s].data) rc = readings ? read_normal(&a[s], &ops[s], i, out->flush) : read_value(&a[s], &snan, &ops[s], i);
        if (!rc && (code == IM_ABS || code == IM_RELU)) rc = value_copy_(&a[1], &b[1].v);
        if (!rc && code == IM_HARDSHRINK && !(rc = value_copy_(&a[2], &a[1]))) {
            a[2].neg = !a[1].neg;
            rc = dyad_neg(&a[2].v, &a[1].v);
        }
        if (!rc && quotient_gradient(code, which)) {
            if (!(rc = readings ? read_normal(&gv, g, i, out->flush) : read_value(&gv, &snan, g, i)) &&
                !(rc = quotient_grad_at(&r, code, &a[0], &a[1], &gv, out, readings, &bits)) && !(rc = flush_result(&r, out, readings)))
                rc = store_out(enc, eflags, mids, i - i0, &r, out, &bits);
            continue;
        }
        if (rc || (rc = mask_at(&kind, code, which, a, present))) break;
        if ((rc = readings && arithmetic_mask(kind) ? read_normal(&gv, g, i, out->flush) : read_value(&gv, &snan, g, i))) break;
        if (!(rc = apply_mask(&r, kind, &gv)) && arithmetic_mask(kind)) rc = flush_result(&r, out, readings);
        if (!rc) rc = store_out(enc, eflags, mids, i - i0, &r, out, &bits);
    }
    for (int s = 0; s < 3; s++) {
        dyad_free(&a[s].v);
        ibox_free(&b[s]);
    }
    dyad_free(&gv.v);
    dyad_free(&r.v);
    big_free(&bits);
    return rc;
}

/* The values each mask kind of set gives over grad's box g (a flush's zero readings of grad for the arithmetic kinds;
   grad / 2 rounded at both ends by the output's rounding). */
static int mask_image(oset *o, int set, const ibox *g, const im_out *out) {
    dyad zero, t;
    dyad_init(&zero);
    dyad_init(&t);
    bigint bits;
    big_init(&bits);
    ibox n;
    ibox_init(&n);
    int rc = 0, inf = g->flags & (FLAG_PLUS_INF | FLAG_MINUS_INF);
    if (set & IM_MASK_ZERO) rc = os_point(o, &zero);
    if (!rc && (set & (IM_MASK_GRAD | IM_MASK_PLUS))) rc = os_box(o, g);
    if (!rc && (set & (IM_MASK_NEG | IM_MASK_MINUS)) && !(rc = negated_box(&n, g))) rc = os_box(o, &n);
    if (!rc && (set & (IM_MASK_PLUS | IM_MASK_MINUS | IM_MASK_HALF | IM_MASK_TIMES_ZERO)) && g->fz) rc = os_point(o, &zero);
    if (!rc && (set & IM_MASK_TIMES_ZERO)) {
        if (g->any) rc = os_point(o, &zero);
        if (inf || (g->flags & FLAG_NAN)) o->flags |= FLAG_NAN;
    }
    if (!rc && (set & IM_MASK_HALF)) {
        o->flags |= g->flags;
        for (int side = 0; !rc && g->any && side < 2; side++) {
            /* fl(end / 2): the rounding is monotone */
            value v;
            value_init_(&v);
            if (!(rc = dyad_copy(&t, side ? &g->hi : &g->lo)) && !(rc = dyad_shift(&t, -1)) && !(rc = encode_dyad(&bits, &out->p.f, &t, out->rnd, out->ovf)) &&
                !(rc = floatfmt_decode(&v.kind, &v.neg, &v.v.m, &v.v.e, &out->p.f, &bits))) {
                v.v.m.neg = v.neg && v.v.m.n;
                rc = os_value(o, &v);
            }
            dyad_free(&v.v);
        }
    }
    if (set & IM_MASK_NAN) o->flags |= FLAG_NAN;
    dyad_free(&zero);
    dyad_free(&t);
    big_free(&bits);
    ibox_free(&n);
    return rc;
}

/* The gradient's bounds for operand `which` of code, elements i0 .. i1 - 1, and per element the mask kinds possible
   (masks); refs is the reference's encodings. */
int image_grad_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, unsigned char *masks, int code,
                      int which, int nops, const im_operand *ops, const im_operand *g, size_t i0, size_t i1, const im_out *out,
                      const floatfmt *f64, const unsigned char *refs) {
    ibox b[3], gb;
    int present[3];
    for (int s = 0; s < 3; s++) ibox_init(&b[s]);
    ibox_init(&gb);
    oset o;
    os_init(&o);
    bigint tol, low, high, ref;
    big_init(&tol);
    big_init(&low);
    big_init(&high);
    big_init(&ref);
    size_t size = part_size(&out->p);
    int rc = nops < 1 || nops > 3 ? EXACTREF_INTERNAL : 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t k = i - i0;
        int set, found = 0;
        for (int s = 0; !rc && s < nops; s++)
            if (ops[s].data) rc = read_box(&b[s], &ops[s], i, out->flush);
        int quotient = quotient_gradient(code, which);
        if (rc || (!quotient && ((rc = mask_operands(b, present, code, nops, ops)) || (rc = mask_set(&set, code, which, b, present)))) ||
            (rc = read_box(&gb, g, i, out->flush)))
            break;
        os_clear(&o);
        if (quotient) set = 0;
        if ((rc = quotient ? quotient_image(&o, code, &b[0], &b[1], &gb, out) : mask_image(&o, set, &gb, out)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = finish(&tol, &low, &high, &found, &o, out, f64, &ref, quotient)))
            break;
        bytes_store(tols + k * 8, 8, &tol);
        bytes_store(lows + k * size, size, &low);
        bytes_store(highs + k * size, size, &high);
        flags[k] = (unsigned char)found;
        masks[k] = (unsigned char)set;
    }
    for (int s = 0; s < 3; s++) ibox_free(&b[s]);
    ibox_free(&gb);
    os_free(&o);
    big_free(&tol);
    big_free(&low);
    big_free(&high);
    big_free(&ref);
    return rc;
}

/* ---------------------------------------------------------------- reductions, scans and windows (extrema.md,
   logical_reduction.md). Output i reads the elements at positions[i width + k], k < width (-1: none, a window's
   padding); with scan, row i's outputs i width + k each read the row's first k + 1. */

/* r = the reduction of a and the next value x (MAX, MIN: NaN propagates; ALL, ANY: truth; COUNT: the count). */
static int reduce_step(value *r, int code, const value *x, int first) {
    switch (code) {
    case IM_MAX:
    case IM_MIN:
        if (first) return value_copy_(r, x);
        if (r->kind == VALUE_NAN) return 0;
        {
            value t;
            value_init_(&t);
            int rc = extreme_of(&t, r, x, code == IM_MIN);
            if (!rc) rc = value_copy_(r, &t);
            dyad_free(&t.v);
            return rc;
        }
    case IM_ALL:
        return value_int(r, (first || r->v.m.n) && truth(x));
    case IM_ANY:
        return value_int(r, (!first && r->v.m.n) || truth(x));
    default: {
        int64_t n = first ? 0 : (r->v.m.n ? (int64_t)r->v.m.w[0] : 0);
        return value_int(r, n + truth(x));
    }
    }
}

/* The reduction's value over no element: ALL true, ANY false, COUNT 0 (MAX and MIN have none). */
static int reduce_empty(value *r, int code) { return code == IM_MAX || code == IM_MIN ? EXACTREF_INTERNAL : value_int(r, code == IM_ALL); }

/* The reference of outputs i0 .. i1 - 1 (rows, with scan), with readings the normal answer. */
int image_reduce_reference(unsigned char *enc, unsigned char *eflags, unsigned char *mids, int code, int scan, const im_operand *x,
                           const int64_t *positions, size_t width, size_t i0, size_t i1, const im_out *out, int readings) {
    value v, r;
    value_init_(&v);
    value_init_(&r);
    bigint bits;
    big_init(&bits);
    int rc = 0, snan;
    for (size_t i = i0; !rc && i < i1; i++) {
        int first = 1;
        for (size_t k = 0; !rc && k < width; k++) {
            int64_t at = positions[i * width + k];
            if (at >= 0) {
                if ((rc = readings ? read_normal(&v, x, (size_t)at, out->flush) : read_value(&v, &snan, x, (size_t)at)) || (rc = reduce_step(&r, code, &v, first)))
                    break;
                first = 0;
            }
            if (scan) {
                if (first && (rc = reduce_empty(&r, code))) break;
                rc = store_out(enc, eflags, mids, (i - i0) * width + k, &r, out, &bits);
            }
        }
        if (!rc && !scan) {
            if (first) rc = reduce_empty(&r, code);
            if (!rc) rc = store_out(enc, eflags, mids, i - i0, &r, out, &bits);
        }
    }
    dyad_free(&v.v);
    dyad_free(&r.v);
    big_free(&bits);
    return rc;
}

typedef struct { /* a reduction's running state over boxes */
    sel s;       /* MAX, MIN: what the selections may return */
    int64_t must, may, n; /* ALL, ANY, COUNT: the elements that must be true, that may be, and all */
    int any;
} rstate;

static int rstate_add(rstate *st, int code, const ibox *b) {
    if (code == IM_MAX || code == IM_MIN) {
        sel e, t;
        sel_init(&e);
        sel_init(&t);
        int rc = sel_of(&e, b);
        if (!rc) rc = !st->any ? sel_copy(&st->s, &e) : code == IM_MAX ? sel_max(&t, &st->s, &e, 0) : sel_min(&t, &st->s, &e, 0);
        if (!rc && st->any) rc = sel_copy(&st->s, &t);
        st->any = 1;
        sel_free(&e);
        sel_free(&t);
        return rc;
    }
    int t = truths(b);
    st->must += t == 1;
    st->may += (t & 1) != 0;
    st->n++;
    st->any = 1;
    return 0;
}

static int rstate_image(oset *o, int code, const rstate *st) {
    if (code == IM_MAX || code == IM_MIN) return st->any ? os_sel(o, &st->s) : EXACTREF_INTERNAL;
    if (code == IM_COUNT) {
        int rc = os_int(o, st->must);
        return rc ? rc : os_int(o, st->may);
    }
    int lo = code == IM_ALL ? st->must == st->n : st->must >= 1, hi = code == IM_ALL ? st->may == st->n : st->may >= 1;
    int rc = os_int(o, lo);
    return rc ? rc : os_int(o, hi);
}

/* The bounds of outputs i0 .. i1 - 1 (rows, with scan): MAX's and MIN's by the running selections (the maximum of the
   lower ends to the maximum of the upper ends, flush's rule (c) included), the truth reductions' by the counts of the
   elements that must and may be true. */
int image_reduce_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int code, int scan,
                        const im_operand *x, const int64_t *positions, size_t width, size_t i0, size_t i1, const im_out *out,
                        const floatfmt *f64, const unsigned char *refs) {
    ibox b;
    ibox_init(&b);
    rstate st;
    sel_init(&st.s);
    oset o;
    os_init(&o);
    bigint tol, low, high, ref;
    big_init(&tol);
    big_init(&low);
    big_init(&high);
    big_init(&ref);
    size_t size = part_size(&out->p);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        st.must = st.may = st.n = 0;
        st.any = 0;
        for (size_t k = 0; !rc && k < width; k++) {
            int64_t at = positions[i * width + k];
            if (at >= 0 && ((rc = read_box(&b, x, (size_t)at, out->flush)) || (rc = rstate_add(&st, code, &b)))) break;
            if (!scan && k + 1 < width) continue;
            size_t j = scan ? i * width + k : i, slot = j - (scan ? i0 * width : i0);
            int found = 0;
            os_clear(&o);
            if ((rc = rstate_image(&o, code, &st)) || (rc = bytes_load(&ref, refs + j * size, size, 0)) || (rc = finish(&tol, &low, &high, &found, &o, out, f64, &ref, 0)))
                break;
            bytes_store(tols + slot * 8, 8, &tol);
            bytes_store(lows + slot * size, size, &low);
            bytes_store(highs + slot * size, size, &high);
            flags[slot] = (unsigned char)found;
        }
    }
    ibox_free(&b);
    sel_free(&st.s);
    os_free(&o);
    big_free(&tol);
    big_free(&low);
    big_free(&high);
    big_free(&ref);
    return rc;
}

#define RULE_SPLIT 0 /* a full max or min: grad / k to each of the k tied elements (the NaN ones where the result is NaN) */
#define RULE_FIRST 1 /* over an axis: grad to the first largest, or the first NaN */
#define RULE_POOL 2  /* a window: grad to the first largest in the scan order, or the last NaN */

typedef struct { /* a set's working values: an element's value, the running value, the largest lower end, an end */
    value v, r, a, e;
    ibox b;
} rwork;

static void rwork_init(rwork *w) {
    value_init_(&w->v);
    value_init_(&w->r);
    value_init_(&w->a);
    value_init_(&w->e);
    ibox_init(&w->b);
}

static void rwork_free(rwork *w) {
    dyad_free(&w->v.v);
    dyad_free(&w->r.v);
    dyad_free(&w->a.v);
    dyad_free(&w->e.v);
    ibox_free(&w->b);
}

/* One set's receivers, its width slots at pos (-1: none): per slot ref, whether the reference's element at the slot
   receives (1: grad, 2: grad / k with *ties = k); may, what it may receive over the boxes (1: its share of grad, 2:
   nothing). An element may be the largest exactly where its upper end reaches the largest lower end A (extrema.md, An
   uncertain input); a possible NaN or +inf (-inf for a minimum) makes its element a receiver and every other element
   one that may get nothing. Where every box is one point the exact rule stands, and where one element alone may be the
   largest (none may be NaN or read as a zero) it receives its share. */
static int set_receivers(unsigned char *ref, unsigned char *may, int64_t *ties, int code, int rule, const im_operand *x, const int64_t *pos,
                         size_t width, int readings, int flush, rwork *w) {
    int rc = 0, snan, min = code == IM_MIN, first = 1, points = 1, none, have = 0, open = 0;
    int64_t count = 0, chosen = -1;
    size_t reachers = 0, sole = 0;
    /* the reference's value and its receivers */
    for (size_t k = 0; !rc && k < width; k++) {
        ref[k] = may[k] = 0;
        if (pos[k] < 0) continue;
        if (!(rc = readings ? read_normal(&w->v, x, (size_t)pos[k], flush) : read_value(&w->v, &snan, x, (size_t)pos[k])))
            rc = reduce_step(&w->r, code, &w->v, first);
        first = 0;
    }
    if (rc || first) return rc ? rc : EXACTREF_INTERNAL;
    for (size_t k = 0; !rc && k < width; k++) {
        if (pos[k] < 0) continue;
        if ((rc = readings ? read_normal(&w->v, x, (size_t)pos[k], flush) : read_value(&w->v, &snan, x, (size_t)pos[k]))) break;
        int hit = w->r.kind == VALUE_NAN ? w->v.kind == VALUE_NAN : w->v.kind != VALUE_NAN && xcmp(&w->v, &w->r) == 0;
        if (!hit) continue;
        count++;
        if (rule == RULE_SPLIT) ref[k] = 2;
        else if (chosen < 0 || (rule == RULE_POOL && w->r.kind == VALUE_NAN)) chosen = (int64_t)k;
    }
    if (rc) return rc;
    if (rule != RULE_SPLIT && chosen >= 0) ref[chosen] = 1;
    *ties = rule == RULE_SPLIT ? count : 1;
    /* the boxes: A, the largest lower end (smallest upper end, for a minimum) */
    for (size_t k = 0; !rc && k < width; k++) {
        if (pos[k] < 0) continue;
        if ((rc = read_box(&w->b, x, (size_t)pos[k], flush)) || (rc = box_ends(&w->v, &w->e, &none, &w->b))) break;
        if (!one_point(&w->b)) points = 0;
        if ((w->b.flags & FLAG_NAN) || w->b.fz) open = 1;
        if (none) continue;
        const value *end = min ? &w->e : &w->v;
        if (!have || (min ? xcmp(end, &w->a) < 0 : xcmp(end, &w->a) > 0)) rc = value_copy_(&w->a, end);
        have = 1;
    }
    for (size_t k = 0; !rc && k < width; k++) {
        if (pos[k] < 0) continue;
        if (points) {
            may[k] = ref[k] ? 1 : 2;
            continue;
        }
        if ((rc = read_box(&w->b, x, (size_t)pos[k], flush)) || (rc = box_ends(&w->v, &w->e, &none, &w->b))) break;
        int reach = !none && have && (min ? xcmp(&w->v, &w->a) <= 0 : xcmp(&w->e, &w->a) >= 0);
        may[k] = (unsigned char)((reach || (w->b.flags & FLAG_NAN) ? 1 : 0) | 2);
        if (may[k] & 1) {
            reachers++;
            sole = k;
        }
    }
    /* one element alone can be the largest, and no element may be NaN or read as a zero: it receives its share */
    if (!rc && !points && !open && reachers == 1) may[sole] = 1;
    return rc;
}

/* Per output i0 .. i1 - 1 and slot k: ref and may as set_receivers gives them, ties[i - i0] = k. */
int image_receivers(unsigned char *ref, unsigned char *may, int64_t *ties, int code, int rule, const im_operand *x, const int64_t *positions,
                    size_t width, size_t i0, size_t i1, int readings, int flush) {
    rwork w;
    rwork_init(&w);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++)
        rc = set_receivers(ref + (i - i0) * width, may + (i - i0) * width, ties + (i - i0), code, rule, x, positions + i * width, width, readings, flush, &w);
    rwork_free(&w);
    return rc;
}

void im_pairs_init(im_pairs *p) {
    p->out = p->at = NULL;
    p->kind = p->may = NULL;
    p->n = p->cap = 0;
}

void im_pairs_free(im_pairs *p) {
    free(p->out);
    free(p->at);
    free(p->kind);
    free(p->may);
    im_pairs_init(p);
}

static int pairs_push(im_pairs *p, int64_t out, int64_t at, int kind, int may) {
    if (p->n == p->cap) {
        size_t cap = p->cap ? 2 * p->cap : 1024;
        int64_t *o = realloc(p->out, cap * sizeof *o);
        if (!o) return EXACTREF_NOMEM;
        p->out = o;
        int64_t *a = realloc(p->at, cap * sizeof *a);
        if (!a) return EXACTREF_NOMEM;
        p->at = a;
        unsigned char *k = realloc(p->kind, cap);
        if (!k) return EXACTREF_NOMEM;
        p->kind = k;
        unsigned char *m = realloc(p->may, cap);
        if (!m) return EXACTREF_NOMEM;
        p->may = m;
        p->cap = cap;
    }
    p->out[p->n] = out;
    p->at[p->n] = at;
    p->kind[p->n] = (unsigned char)kind;
    p->may[p->n] = (unsigned char)may;
    p->n++;
    return 0;
}

/* A scan's receivers along one row of n positions pos, its outputs out0 .. out0 + n - 1 (extrema.md, Backward): output
   k's grad goes to the latest element of 0 .. k that attains the running value, and from the first NaN on to the latest
   NaN so far. Over the boxes, an element j <= k may receive it where its upper end reaches A_k, the largest lower end of
   0 .. k (a possible NaN or +inf always), as for a set; A_k does not decrease, so an element that cannot reach it never
   can again. ends, state, and cand hold per element its reaching end, whether it has no finite end (1) or may be NaN (2),
   and the elements still able to receive. */
static int scan_receivers(im_pairs *p, int code, const im_operand *x, const int64_t *pos, size_t n, int64_t out0, int readings, int flush,
                          rwork *w, value *ends, unsigned char *state, size_t *cand) {
    int rc = 0, snan, none, min = code == IM_MIN, first = 1, points = 1, have = 0, zero_read = 0;
    size_t recv = 0, live = 0;
    for (size_t k = 0; !rc && k < n; k++) {
        if (pos[k] < 0) return EXACTREF_INTERNAL;
        size_t at = (size_t)pos[k];
        if ((rc = readings ? read_normal(&w->v, x, at, flush) : read_value(&w->v, &snan, x, at))) break;
        if (first) {
            rc = value_copy_(&w->r, &w->v);
            recv = k;
            first = 0;
        } else if (w->r.kind == VALUE_NAN) {
            if (w->v.kind == VALUE_NAN) recv = k;
        } else if (w->v.kind == VALUE_NAN || (min ? xcmp(&w->v, &w->r) <= 0 : xcmp(&w->v, &w->r) >= 0)) {
            recv = k;
            rc = reduce_step(&w->r, code, &w->v, 0);
        }
        if (rc) break;
        if (readings) {
            rc = pairs_push(p, out0 + (int64_t)k, pos[recv], 1, 1);
            continue;
        }
        /* the box: its end toward A (lower for a maximum) into w->e, its reaching end into ends[k] */
        if ((rc = read_box(&w->b, x, at, flush)) || (rc = min ? box_ends(&ends[k], &w->e, &none, &w->b) : box_ends(&w->e, &ends[k], &none, &w->b)))
            break;
        if (!one_point(&w->b)) points = 0;
        if (w->b.fz) zero_read = 1;
        state[k] = (unsigned char)((none ? 1 : 0) | (w->b.flags & FLAG_NAN ? 2 : 0));
        if (!none && (!have || (min ? xcmp(&w->e, &w->a) < 0 : xcmp(&w->e, &w->a) > 0))) rc = value_copy_(&w->a, &w->e);
        if (rc) break;
        have = have || !none;
        cand[live++] = k;
        if (points) {
            rc = pairs_push(p, out0 + (int64_t)k, pos[recv], 1, 1);
            continue;
        }
        size_t kept = 0, reachers = 0;
        int got = 0, nan = 0;
        for (size_t c = 0; !rc && c < live; c++) {
            size_t j = cand[c];
            int reach = !(state[j] & 1) && have && (min ? xcmp(&ends[j], &w->a) <= 0 : xcmp(&ends[j], &w->a) >= 0);
            if (!reach && !(state[j] & 2) && j != recv) continue;
            cand[kept++] = j;
            if (reach || (state[j] & 2)) reachers++;
            if (state[j] & 2) nan = 1;
        }
        live = kept;
        /* one element of 0 .. k alone can be the running extreme, and none may be NaN or read as a zero: it receives grad */
        int sole = reachers == 1 && !nan && !zero_read;
        for (size_t c = 0; !rc && c < live; c++) {
            size_t j = cand[c];
            int reach = !(state[j] & 1) && have && (min ? xcmp(&ends[j], &w->a) <= 0 : xcmp(&ends[j], &w->a) >= 0);
            if (!reach && !(state[j] & 2)) continue;
            rc = pairs_push(p, out0 + (int64_t)k, pos[j], j == recv, sole ? 1 : 3);
            got = got || j == recv;
        }
        if (!rc && !got) rc = pairs_push(p, out0 + (int64_t)k, pos[recv], 1, 3);
    }
    return rc;
}

/* The receivers of outputs i0 .. i1 - 1 (rows of width outputs, with scan) as pairs: per output and element that
   receives the output's gradient in the reference or may receive a share over the boxes, the output's number, the
   element's position, the reference's kind (0: nothing, 1: grad, 2: grad / ties[i - i0]), and what it may receive
   (set_receivers' may; 1 alone with readings, which keep the reference's choice made on the normal values). */
int image_receiver_pairs(im_pairs *p, int64_t *ties, int code, int rule, int scan, const im_operand *x, const int64_t *positions, size_t width,
                         size_t i0, size_t i1, int readings, int flush) {
    rwork w;
    rwork_init(&w);
    unsigned char *ref = malloc(width + 1), *may = malloc(width + 1);
    value *ends = malloc((width + 1) * sizeof *ends);
    size_t *cand = malloc((width + 1) * sizeof *cand);
    int rc = !ref || !may || !ends || !cand ? EXACTREF_NOMEM : 0;
    if (ends)
        for (size_t k = 0; k <= width; k++) value_init_(&ends[k]);
    for (size_t i = i0; !rc && i < i1; i++) {
        const int64_t *pos = positions + i * width;
        if (scan) {
            ties[i - i0] = 1;
            rc = scan_receivers(p, code, x, pos, width, (int64_t)(i * width), readings, flush, &w, ends, ref, cand);
            continue;
        }
        rc = set_receivers(ref, may, ties + (i - i0), code, rule, x, pos, width, readings, flush, &w);
        for (size_t k = 0; !rc && k < width; k++)
            if (pos[k] >= 0 && (readings ? ref[k] != 0 : ref[k] || (may[k] & 1))) rc = pairs_push(p, (int64_t)i, pos[k], ref[k], readings ? 1 : may[k]);
    }
    if (ends)
        for (size_t k = 0; k <= width; k++) dyad_free(&ends[k].v);
    free(ends);
    free(cand);
    free(ref);
    free(may);
    rwork_free(&w);
    return rc;
}

/* The pairs grouped by their elements (positions at[0 .. npairs - 1] among size), the elements that receive ordered by
   increasing count of pairs and then position: the pairs' numbers element by element in that order, each element's in
   their own order, into order; per element 0 where it receives nothing, else 1 + its place in that order, into places;
   and hist[c], the number of elements with c pairs, c from 0 to *top. */
int image_pair_groups(int64_t *order, int64_t *places, int64_t **hist, size_t *top, const int64_t *at, size_t npairs, size_t size) {
    int64_t *count = calloc(size + 1, sizeof *count), *slot = malloc((size + 1) * sizeof *slot), *estart = NULL, *pstart = NULL;
    *hist = NULL;
    *top = 0;
    int rc = !count || !slot ? EXACTREF_NOMEM : 0;
    for (size_t i = 0; !rc && i < npairs; i++) {
        if (at[i] < 0 || (size_t)at[i] >= size) rc = EXACTREF_INTERNAL;
        else if ((size_t)++count[at[i]] > *top) *top = (size_t)count[at[i]];
    }
    if (!rc) {
        *hist = calloc(*top + 1, sizeof **hist);
        estart = calloc(*top + 2, sizeof *estart);
        pstart = calloc(*top + 2, sizeof *pstart);
        if (!*hist || !estart || !pstart) rc = EXACTREF_NOMEM;
    }
    if (!rc) {
        for (size_t e = 0; e < size; e++) (*hist)[count[e]]++;
        for (size_t c = 1; c <= *top; c++) {
            estart[c + 1] = estart[c] + (*hist)[c];
            pstart[c + 1] = pstart[c] + (*hist)[c] * (int64_t)c;
        }
        for (size_t e = 0; e < size; e++) {
            size_t c = (size_t)count[e];
            if (!c) {
                places[e] = 0;
                continue;
            }
            places[e] = 1 + estart[c]++;
            slot[e] = pstart[c];
            pstart[c] += (int64_t)c;
        }
        for (size_t i = 0; i < npairs; i++) order[slot[at[i]]++] = (int64_t)i;
    }
    if (rc) {
        free(*hist);
        *hist = NULL;
    }
    free(count);
    free(slot);
    free(estart);
    free(pstart);
    return rc;
}

/* The positions of a pool's windows for outputs i0 .. i1 - 1, width = the product of widths[d] slots each, into dst:
   output o is plane o / per (per, the product of outs[d]) and in it the place o % per, row-major over outs; slot s is
   row-major over widths; along dimension d the window reads the coordinate coords[offsets[d] + o_d widths[d] + s_d]
   (-1: none, padding or past a short window), whose stride in a plane is strides[d]; the plane starts at its number
   times plane. A slot with no coordinate along some dimension reads nothing (-1). */
int image_windows(int64_t *dst, size_t i0, size_t i1, int64_t plane, int ndim, const int64_t *outs, const int64_t *widths, const int64_t *coords,
                  const int64_t *offsets, const int64_t *strides) {
    int64_t od[IM_WINDOW_DIMS];
    size_t per = 1, width = 1;
    if (ndim < 1 || ndim > IM_WINDOW_DIMS) return EXACTREF_INTERNAL;
    for (int d = 0; d < ndim; d++) {
        if (outs[d] < 1 || widths[d] < 1) return EXACTREF_INTERNAL;
        per *= (size_t)outs[d];
        width *= (size_t)widths[d];
    }
    for (size_t i = i0; i < i1; i++) {
        size_t rest = i % per;
        int64_t base = (int64_t)(i / per) * plane;
        for (int d = ndim - 1; d >= 0; d--) {
            od[d] = (int64_t)(rest % (size_t)outs[d]);
            rest /= (size_t)outs[d];
        }
        int64_t *row = dst + (i - i0) * width;
        for (size_t s = 0; s < width; s++) {
            size_t r = s;
            int64_t at = base;
            int none = 0;
            for (int d = ndim - 1; d >= 0; d--) {
                int64_t k = (int64_t)(r % (size_t)widths[d]);
                r /= (size_t)widths[d];
                int64_t c = coords[offsets[d] + od[d] * widths[d] + k];
                if (c < 0) none = 1;
                else at += c * strides[d];
            }
            row[s] = none ? -1 : at;
        }
    }
    return 0;
}

/* ---------------------------------------------------------------- round with decimals (rounding_integer.md, round with
   decimals). D = 10**|d|, rne rounds to the nearest integer with ties to even, and fl* rounds to the compute format C's
   precision to nearest even with no exponent limit. Each step is odd in x, so each is taken on |x| and the sign of x
   is given to the result when it is stored: a zero result takes x's sign. */

typedef struct {
    int64_t d;          /* the decimals, not 0 */
    int far;            /* past the thresholds (Far values of d): D is not formed, and the default model is the reference */
    bigint D;           /* 10**|d| where !far */
    floatfmt wide;      /* C's precision with no exponent limit (fl*) */
    const im_out *out;
} rdctx;

static void rd_free(rdctx *c) { big_free(&c->D); }

/* The context of d for the operand x's format and the output out (whose compute format is C). For d > 0, x D is an
   integer for every x of C and of x's format once d is at least the negated exponent of their least step (149 in
   float32, 1074 in float64), and for every integer; for d < 0, 10**|d| > 2 |x| for every finite x once 2**(3 |d|)
   passes twice their largest magnitude (the chain then gives the zero of x's sign as well). */
static int rd_init(rdctx *c, int64_t d, const im_operand *x, const im_out *out) {
    const floatfmt *C = &out->compute;
    big_init(&c->D);
    c->d = d;
    c->out = out;
    int rc = floatfmt_set(&c->wide, 20, C->man_bits, SPECIAL_IEEE, NULL, 0);
    if (rc) return rc;
    int64_t k = d < 0 ? -d : d;
    if (d > 0) {
        int64_t t = C->man_bits - C->emin;
        if (!x->p.is_int && x->p.f.man_bits - x->p.f.emin > t) t = x->p.f.man_bits - x->p.f.emin;
        c->far = x->p.is_int || d >= t;
    } else {
        int64_t top = C->emax + 1, own = x->p.is_int ? 8 * (int64_t)x->p.itemsize : x->p.f.emax + 1;
        if (own > top) top = own;
        c->far = k > (top + 2) / 3 + 1;
    }
    if (c->far) return 0;
    bigint ten, t;
    big_init(&ten);
    big_init(&t);
    rc = big_set_word(&c->D, 1, 0);
    if (!rc) rc = big_set_word(&ten, 10, 0);
    for (int64_t j = 0; !rc && j < k; j++)
        if (!(rc = big_mul(&t, &c->D, &ten))) rc = big_copy(&c->D, &t);
    big_free(&ten);
    big_free(&t);
    return rc;
}

/* num / den = the magnitude of the exact a 2**e (a >= 0) times the factor f (> 0) and over the divisor g (> 0), either
   NULL for 1: whole numbers, den > 0. */
static int rd_ratio(bigint *num, bigint *den, const bigint *a, int64_t e, const bigint *f, const bigint *g) {
    int rc = f ? big_mul(num, a, f) : big_copy(num, a);
    if (!rc) rc = g ? big_copy(den, g) : big_set_word(den, 1, 0);
    if (!rc) rc = e >= 0 ? big_shl(num, num, e) : big_shl(den, den, -e);
    num->neg = 0;
    return rc;
}

/* n = rne(num / den), a whole number >= 0. */
static int rd_rne(bigint *n, const bigint *num, const bigint *den) {
    int rc = round_integer(n, num, den, ROUND_NEAREST_EVEN);
    n->neg = 0;
    return rc;
}

/* num / den = |q|, the reference's magnitude at the finite x: rne(x D) / D for d > 0, rne(x / D) D for d < 0. */
static int rd_exact(bigint *num, bigint *den, const rdctx *c, const value *x) {
    bigint a = big_magnitude(&x->v.m), n, u, v;
    big_init(&n);
    big_init(&u);
    big_init(&v);
    int rc;
    if (c->far && c->d > 0) {
        rc = rd_ratio(num, den, &a, x->v.e, NULL, NULL); /* x D is an integer: q = x */
    } else if (c->far) {
        rc = big_set_word(num, 0, 0); /* 10**|d| > 2 |x|: a zero */
        if (!rc) rc = big_set_word(den, 1, 0);
    } else if (c->d > 0) {
        if (!(rc = rd_ratio(&u, &v, &a, x->v.e, &c->D, NULL)) && !(rc = rd_rne(&n, &u, &v)) && !(rc = big_copy(num, &n))) rc = big_copy(den, &c->D);
    } else {
        if (!(rc = rd_ratio(&u, &v, &a, x->v.e, NULL, &c->D)) && !(rc = rd_rne(&n, &u, &v)) && !(rc = big_mul(num, &n, &c->D)))
            rc = big_set_word(den, 1, 0);
    }
    big_free(&n);
    big_free(&u);
    big_free(&v);
    return rc;
}

/* bits = the encoding in the output of (-1)**neg num / den, whole numbers (an integer output takes num, den being 1). */
static int rd_encode(bigint *bits, const im_out *out, int neg, const bigint *num, const bigint *den) {
    if (out->p.is_int) {
        bigint s = *num; /* a view with the sign */
        s.neg = neg && num->n;
        int fits, rc = intfmt_encode(bits, &fits, &s, out->p.itemsize, out->p.is_signed, out->ovf);
        return rc ? rc : fits ? 0 : EXACTREF_INT_OVERFLOW;
    }
    return floatfmt_encode_ratio(bits, &out->p.f, neg, num, den, out->rnd, out->ovf);
}

/* r = the output's value of the encoding bits. */
static int rd_decode(value *r, const im_out *out, const bigint *bits) {
    if (out->p.is_int) {
        r->kind = VALUE_FINITE;
        r->v.e = 0;
        int rc = intfmt_decode(&r->v.m, bits, out->p.itemsize, out->p.is_signed);
        r->neg = r->v.m.neg;
        return rc;
    }
    int rc = floatfmt_decode(&r->kind, &r->neg, &r->v.m, &r->v.e, &out->p.f, bits);
    if (!rc) r->v.m.neg = r->neg && r->v.m.n;
    return rc;
}

/* t = fl_f(num / den) to nearest even (f's overflow to an infinity), as a value; num and den whole, den > 0. */
static int rd_round(value *t, const floatfmt *f, const bigint *num, const bigint *den) {
    bigint bits;
    big_init(&bits);
    int rc = floatfmt_encode_ratio(&bits, f, 0, num, den, ROUND_NEAREST_EVEN, OVERFLOW_IEEE);
    if (!rc) rc = floatfmt_decode(&t->kind, &t->neg, &t->v.m, &t->v.e, f, &bits);
    big_free(&bits);
    return rc;
}

/* r = the output's value of the magnitude t (a value >= 0) with x's sign, rounded by the output's rounding. */
static int rd_store(value *r, const im_out *out, const value *t, int neg) {
    bigint bits;
    big_init(&bits);
    bigint a = big_magnitude(&t->v.m);
    int rc = floatfmt_encode(&bits, &out->p.f, t->kind, neg, &a, t->v.e, out->rnd, out->ovf);
    if (!rc) rc = rd_decode(r, out, &bits);
    big_free(&bits);
    return rc;
}

/* r = the reference at x as the output stores it. */
static int rd_reference(value *r, const rdctx *c, const value *x) {
    if (x->kind != VALUE_FINITE) return value_copy_(r, x);
    bigint num, den, bits;
    big_init(&num);
    big_init(&den);
    big_init(&bits);
    int rc = rd_exact(&num, &den, c, x);
    if (!rc) rc = rd_encode(&bits, c->out, x->neg, &num, &den);
    if (!rc) rc = rd_decode(r, c->out, &bits);
    big_free(&num);
    big_free(&den);
    big_free(&bits);
    return rc;
}

/* r = the default chain at x (The default model): t = fl*(x D), n = nearbyint(t), w = fl*(n / D) for d > 0, and
   t = fl*(x / D), n = nearbyint(t), w = fl*(n D) for d < 0; w then into the output. Past the thresholds, and for an
   integer x, it is the reference. */
static int rd_chain(value *r, const rdctx *c, const value *x) {
    if (c->far || c->out->p.is_int || x->kind != VALUE_FINITE) return rd_reference(r, c, x);
    bigint a = big_magnitude(&x->v.m), num, den, n;
    value t;
    big_init(&num);
    big_init(&den);
    big_init(&n);
    value_init_(&t);
    int rc = rd_ratio(&num, &den, &a, x->v.e, c->d > 0 ? &c->D : NULL, c->d > 0 ? NULL : &c->D);
    if (!rc) rc = rd_round(&t, &c->wide, &num, &den);
    if (!rc) rc = to_integer(&t.v, &t.v, ROUND_NEAREST_EVEN);
    if (!rc) {
        bigint m = big_magnitude(&t.v.m);
        rc = big_shl(&n, &m, t.v.e);
    }
    if (!rc) rc = rd_ratio(&num, &den, &n, 0, c->d > 0 ? NULL : &c->D, c->d > 0 ? &c->D : NULL);
    if (!rc) rc = rd_round(&t, &c->wide, &num, &den);
    if (!rc) rc = rd_store(r, c->out, &t, x->neg);
    big_free(&num);
    big_free(&den);
    big_free(&n);
    dyad_free(&t.v);
    return rc;
}

/* r = the kernel's sequence at x with the constant cv, a value of C (round_algorithm(formula=True)): every step rounded
   to nearest in C's own range, x read into C first, then into the output; an infinite cv gives NaN for every x. */
static int rd_formula(value *r, const rdctx *c, const value *x, const value *cv) {
    const floatfmt *C = &c->out->compute;
    if (x->kind == VALUE_NAN || cv->kind != VALUE_FINITE) return value_special(r, VALUE_NAN, 0);
    if (x->kind == VALUE_INFINITE) return value_copy_(r, x);
    bigint a = big_magnitude(&x->v.m), cm = big_magnitude(&cv->v.m), num, den;
    value t;
    big_init(&num);
    big_init(&den);
    value_init_(&t);
    /* x in C */
    int rc = rd_ratio(&num, &den, &a, x->v.e, NULL, NULL);
    if (!rc) rc = rd_round(&t, C, &num, &den);
    for (int step = 0; !rc && step < 2 && t.kind == VALUE_FINITE; step++) {
        /* step 0: t = fl_C(x c) or fl_C(x / c), and n = nearbyint(t); step 1: w = fl_C(n / c) or fl_C(n c) */
        int times = (c->d > 0) == (step == 0);
        bigint m = big_magnitude(&t.v.m);
        if (times) rc = rd_ratio(&num, &den, &m, t.v.e + cv->v.e, &cm, NULL);
        else rc = rd_ratio(&num, &den, &m, t.v.e - cv->v.e, NULL, &cm);
        if (!rc) rc = rd_round(&t, C, &num, &den);
        if (!rc && step == 0 && t.kind == VALUE_FINITE) rc = to_integer(&t.v, &t.v, ROUND_NEAREST_EVEN);
    }
    if (!rc) rc = rd_store(r, c->out, &t, x->neg);
    big_free(&num);
    big_free(&den);
    dyad_free(&t.v);
    return rc;
}

/* The values the default (or, with method, the kernel's sequence over the constants cv[0 .. ncv - 1]) takes over the
   box b: at its finite ends (each step is non-decreasing in x), at its non-finite values, and at a flush's zero
   readings (rule (a)). */
static int rd_image(oset *o, const rdctx *c, const ibox *b, int method, const value *cv, size_t ncv) {
    value pts[5], r;
    int np = 0, rc = 0;
    for (int k = 0; k < 5; k++) value_init_(&pts[k]);
    value_init_(&r);
    if (b->any && !(rc = value_dyad(&pts[np++], &b->lo, 0))) rc = value_dyad(&pts[np++], &b->hi, 0);
    if (!rc && b->fz) rc = value_special(&pts[np++], VALUE_FINITE, 0);
    if (!rc && (b->flags & FLAG_PLUS_INF)) rc = value_special(&pts[np++], VALUE_INFINITE, 0);
    if (!rc && (b->flags & FLAG_MINUS_INF)) rc = value_special(&pts[np++], VALUE_INFINITE, 1);
    if (b->flags & FLAG_NAN) o->flags |= FLAG_NAN;
    for (int k = 0; !rc && k < np; k++) {
        if (method) {
            for (size_t j = 0; !rc && j < ncv; j++)
                if (!(rc = rd_formula(&r, c, &pts[k], &cv[j]))) rc = os_value(o, &r);
        } else if (!(rc = rd_chain(&r, c, &pts[k])) && !(rc = os_value(o, &r)) && !(rc = rd_reference(&r, c, &pts[k]))) {
            rc = os_value(o, &r);
        }
    }
    for (int k = 0; k < 5; k++) dyad_free(&pts[k].v);
    dyad_free(&r.v);
    return rc;
}

/* round with decimals over elements i0 .. i1 - 1 of x, by mode: RD_REFERENCE (a the encodings, b the entry flags, c the
   entry midpoints), RD_CHAIN and RD_FORMULA (a the normal answer's encodings, at the operand's normal readings), and
   RD_BOUNDS and RD_FORMULA_BOUNDS (a the tolerances, b and c the lows and highs, d the flags, measured from the
   reference's encodings refs). cs holds the kernel's constants as ncs encodings of the compute format. */
int image_round_decimals(unsigned char *a, unsigned char *b, unsigned char *c, unsigned char *d, int mode, const im_operand *x, int64_t decimals,
                         const unsigned char *cs, size_t ncs, size_t i0, size_t i1, const im_out *out, const floatfmt *f64, const unsigned char *refs) {
    rdctx ctx;
    int rc = rd_init(&ctx, decimals, x, out);
    value v, r, *cv = NULL;
    value_init_(&v);
    value_init_(&r);
    ibox box;
    ibox_init(&box);
    oset o;
    os_init(&o);
    bigint bits, tol, low, high, ref;
    bigint *bigs[] = {&bits, &tol, &low, &high, &ref};
    for (size_t k = 0; k < sizeof bigs / sizeof *bigs; k++) big_init(bigs[k]);
    size_t size = part_size(&out->p), csize = (size_t)(1 + out->compute.exp_bits + out->compute.man_bits + 7) / 8;
    if (!rc && ncs && !(cv = malloc(ncs * sizeof *cv))) rc = EXACTREF_NOMEM;
    if (!rc && ncs) {
        for (size_t j = 0; j < ncs; j++) value_init_(&cv[j]);
        for (size_t j = 0; !rc && j < ncs; j++)
            if (!(rc = bytes_load(&bits, cs + j * csize, csize, 0)) &&
                !(rc = floatfmt_decode(&cv[j].kind, &cv[j].neg, &cv[j].v.m, &cv[j].v.e, &out->compute, &bits)))
                cv[j].v.m.neg = cv[j].neg && cv[j].v.m.n;
    }
    if (!rc && (mode == RD_FORMULA || mode == RD_FORMULA_BOUNDS) && (!ncs || out->p.is_int)) rc = EXACTREF_INTERNAL;
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t k = i - i0;
        int snan, found = 0;
        if (mode == RD_REFERENCE) {
            if ((rc = read_value(&v, &snan, x, i))) break;
            if (v.kind == VALUE_FINITE) {
                bigint num, den;
                big_init(&num);
                big_init(&den);
                entry e;
                if (!(rc = rd_exact(&num, &den, &ctx, &v)) && !(rc = rd_encode(&bits, out, v.neg, &num, &den))) rc = entry_ratio(&e, v.neg, &num, &den);
                if (!rc) {
                    bytes_store(a + k * size, size, &bits);
                    b[k] = e.flag;
                    for (int t = 0; t < ENTRY_WIDTH; t++) c[k * ENTRY_WIDTH + t] = e.mid[t];
                }
                big_free(&num);
                big_free(&den);
            } else {
                rc = store_out(a, b, c, k, &v, out, &bits);
            }
        } else if (mode == RD_CHAIN || mode == RD_FORMULA) {
            if ((rc = read_normal(&v, x, i, out->flush))) break;
            rc = mode == RD_CHAIN ? rd_chain(&r, &ctx, &v) : rd_formula(&r, &ctx, &v, &cv[0]);
            if (!rc) rc = flush_result(&r, out, 1);
            if (!rc) rc = store_out(a, NULL, NULL, k, &r, out, &bits);
        } else {
            if ((rc = read_box(&box, x, i, out->flush))) break;
            os_clear(&o);
            if ((rc = rd_image(&o, &ctx, &box, mode == RD_FORMULA_BOUNDS, cv, ncs)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
                (rc = finish_set(&tol, &low, &high, &found, &o, out, f64, &ref, 0, mode == RD_BOUNDS)))
                break;
            bytes_store(a + k * 8, 8, &tol);
            bytes_store(b + k * size, size, &low);
            bytes_store(c + k * size, size, &high);
            d[k] = (unsigned char)found;
        }
    }
    if (cv) {
        for (size_t j = 0; j < ncs; j++) dyad_free(&cv[j].v);
        free(cv);
    }
    rd_free(&ctx);
    dyad_free(&v.v);
    dyad_free(&r.v);
    ibox_free(&box);
    os_free(&o);
    for (size_t k = 0; k < sizeof bigs / sizeof *bigs; k++) big_free(bigs[k]);
    return rc;
}
