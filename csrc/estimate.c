/* The vector path of PyTorch's Linux ARM bfloat16 reciprocal and rsqrt kernels (internal; proofs/reciprocal.md and
   proofs/rsqrt.md, Arm's reciprocal estimate): FPRecipEstimate, the Arm Architecture Reference Manual's reciprocal
   estimate (FRECPE), of the input widened to float32, rounded to bfloat16 to nearest even; for rsqrt, of the square
   root rounded to float32 and then to bfloat16. FPCR.FZ is flush. Integer arithmetic on words throughout. The op
   codes: ESTIMATE_RECIPROCAL and ESTIMATE_RSQRT. */
#include "exactref.h"

/* FPRecipEstimate on a float32's bits (FPCR.FZ = flush, rounding to nearest): the result's bits. A NaN gives a
   quiet NaN, an infinity a zero and a zero an infinity, of its sign; with flush a subnormal input reads as a zero, and
   an input of at least 2**126, whose estimate would be subnormal, gives a zero. */
uint32_t recip_estimate32(uint32_t b, int flush) {
    uint32_t sign = b & 0x80000000u, exp = (b >> 23) & 0xFFu, frac = b & 0x7FFFFFu;
    if (exp == 0xFFu) return frac ? (b | 0x400000u) : sign;
    if (exp == 0 && (frac == 0 || flush)) return sign | 0x7F800000u;
    if (exp == 0 && frac < (1u << 21)) return sign | 0x7F800000u; /* below 2**-128: an overflow, infinity to nearest */
    if (flush && exp >= 253) return sign;
    const uint64_t low52 = (UINT64_C(1) << 52) - 1;
    uint64_t fraction = (uint64_t)frac << 29; /* the pseudocode's 52 fraction bits */
    int32_t e = (int32_t)exp;
    if (e == 0) {
        if (!((fraction >> 51) & 1)) {
            e = -1;
            fraction = (fraction << 2) & low52;
        } else {
            fraction = (fraction << 1) & low52;
        }
    }
    uint32_t a = 256u | (uint32_t)(fraction >> 44); /* the scaled input, in [256, 512) */
    uint32_t r = ((UINT32_C(1) << 19) / (2u * a + 1u) + 1u) / 2u; /* RecipEstimate: in [256, 512) */
    int32_t result_exp = 253 - e;
    uint64_t f = (uint64_t)(r & 0xFFu) << 44;
    if (result_exp == 0) {
        f = (UINT64_C(1) << 51) | (f >> 1);
    } else if (result_exp == -1) {
        f = (UINT64_C(1) << 50) | (f >> 2);
        result_exp = 0;
    }
    return sign | ((uint32_t)result_exp & 0xFFu) << 23 | (uint32_t)(f >> 29);
}

/* A float32's bits rounded to bfloat16 to nearest even, as BFCVT rounds (a NaN stays a quiet NaN). */
static uint32_t to_bfloat16(uint32_t b) {
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu)) return (b >> 16) | 0x40u;
    return (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
}

/* floor(sqrt(n)) for a 64-bit n, digit by digit. */
static uint64_t isqrt64(uint64_t n) {
    uint64_t root = 0, bit = UINT64_C(1) << 62;
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= root + bit) {
            n -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    return root;
}

/* The float32 bits of sqrt(m 2**e) rounded to nearest even, for 0 < m < 2**10 (a normal result: a bfloat16's
   square root is). */
static uint32_t sqrt_float32(uint64_t m, int64_t e) {
    if (e & 1) {
        m <<= 1;
        e -= 1;
    }
    uint64_t n = m << 48, s = isqrt64(n); /* s in [2**24, 2**29) */
    int exact = s * s == n, len = 0;
    while (len < 64 && (s >> len)) len++;
    int shift = len - 24;
    uint64_t q = s >> shift, rem = s & ((UINT64_C(1) << shift) - 1), half = UINT64_C(1) << (shift - 1);
    if (rem > half || (rem == half && (!exact || (q & 1)))) q++;
    int64_t lead = e / 2 - 24 + shift + 23; /* the result's top bit: q 2**(e / 2 - 24 + shift) */
    if (q >> 24) {
        q >>= 1;
        lead++;
    }
    return (uint32_t)(lead + 127) << 23 | (uint32_t)(q & 0x7FFFFFu);
}

/* The vector path's bfloat16 result (bits) for a bfloat16 input's bits h. */
uint32_t estimate_bfloat16(int op, uint32_t h, int flush) {
    uint32_t sign = h & 0x8000u, exp = (h >> 7) & 0xFFu, frac = h & 0x7Fu;
    if (op == ESTIMATE_RECIPROCAL) return to_bfloat16(recip_estimate32(h << 16, flush));
    /* rsqrt: the square root of the input widened to float32, rounded to bfloat16, then its estimate */
    uint32_t root;
    if (exp == 0xFFu) {
        root = frac ? (h | 0x40u) : (sign ? 0x7FC0u : 0x7F80u); /* sqrt(-inf) is NaN */
    } else if (exp == 0 && (frac == 0 || flush)) {
        root = sign; /* a zero, or a subnormal read as one: sqrt(-0) = -0 */
    } else if (sign) {
        root = 0x7FC0u;
    } else {
        uint64_t m = exp ? (128u | frac) : frac;
        int64_t e = exp ? (int64_t)exp - 134 : -133;
        root = to_bfloat16(sqrt_float32(m, e));
    }
    return to_bfloat16(recip_estimate32(root << 16, flush));
}

static uint32_t element_bits(const unsigned char *x, size_t i, int big_endian) {
    const unsigned char *p = x + 2 * i;
    return big_endian ? (uint32_t)p[0] << 8 | p[1] : (uint32_t)p[1] << 8 | p[0];
}

/* c gains the bfloat16 value with bits h */
static int add_bits(candidates *c, value *v, bigint *bits, uint32_t h, const floatfmt *out, bigint *num, bigint *den) {
    int rc = big_set_word(bits, h, 0);
    if (!rc) rc = quotient_decode_value(v, out, bits);
    if (rc) return rc;
    return v->kind == VALUE_FINITE ? quotient_add_dyad(c, &v->v, 0, num, den) : quotient_add_special(c, v->kind, v->neg, num, den);
}

/* The bfloat16 bits of the magnitude of x rounded up (up) or toward zero. */
static int magnitude_bits(uint32_t *h, const dyad *x, const floatfmt *out, int up, bigint *bits) {
    dyad mag;
    mag.m = big_magnitude(&x->m);
    mag.e = x->e;
    int rc = encode_dyad(bits, out, &mag, up ? ROUND_TOWARD_POSITIVE : ROUND_TOWARD_ZERO, OVERFLOW_IEEE);
    *h = rc || !bits->n ? 0 : (uint32_t)bits->w[0];
    return rc;
}

/* The vector path's bounds of elements i0 .. i1 - 1 of op on a bfloat16 input: per element the tolerance (f64's
   encoding), the lowest and highest finite output and the flags. For an exact input, its one value; for an earlier
   result, the values at the bfloat16 inputs in reach furthest apart, the estimate being non-increasing in |x| on
   each sign, with the largest finite value in reach where the smaller end's is infinite. rx holds the input's radii
   (f64) or is NULL, mx its marks or NULL; refs holds the reference's encodings. */
int estimate_bounds(unsigned char *tols, unsigned char *lows, unsigned char *highs, unsigned char *flags, int op, const partfmt *px,
                    const unsigned char *x, int x_big, const unsigned char *rx, int rx_big, const unsigned char *mx, size_t i0, size_t i1,
                    int flush, const floatfmt *f64, int rnd, int ovf, const unsigned char *refs, int64_t w) {
    const floatfmt *out = &px->f;
    candidates c;
    for (int s = 0; s < QUOTIENT_CANDIDATES; s++) {
        big_init(&c.nums[s]);
        big_init(&c.dens[s]);
    }
    value vx, rad, ref_value, v;
    dyad lo, hi;
    value *vals[] = {&vx, &rad, &ref_value, &v};
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_init(&vals[s]->v);
    dyad_init(&lo);
    dyad_init(&hi);
    bigint ref, tol, low, high, zero_ref, bits, num, den;
    bigint *bigs[] = {&ref, &tol, &low, &high, &zero_ref, &bits, &num, &den};
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_init(bigs[s]);
    partfmt f64p;
    f64p.is_int = 0;
    f64p.f = *f64;
    size_t size = 2;
    int rc = floatfmt_special(&zero_ref, out, ENCODING_ZERO, 0);
    for (size_t i = i0; !rc && i < i1; i++) {
        size_t at = i - i0;
        int found = 0, unbounded, possible;
        if ((rc = part_read(&vx, px, x, i, x_big)) || (rc = bytes_load(&ref, refs + i * size, size, 0)) ||
            (rc = quotient_decode_value(&ref_value, out, &ref)) ||
            (rc = stored_radius(&rad, &unbounded, &possible, &vx, rx, rx_big, mx, i, &f64p, part_flush_emin(px, out->emin), flush)))
            break;
        int uncertain = !unbounded && (rad.v.m.n || possible);
        c.n = 0;
        if (unbounded || (uncertain && (vx.kind != VALUE_FINITE || possible))) {
            rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, out->emin, NULL, NULL, &ref, w, FLAG_ANY);
        } else if (uncertain) {
            dyad minus;
            dyad_init(&minus);
            rc = dyad_neg(&minus, &rad.v);
            if (!rc) rc = dyad_add_exact(&lo, &vx.v, &minus);
            if (!rc) rc = dyad_add_exact(&hi, &vx.v, &rad.v);
            dyad_free(&minus);
            if (rc) break;
            if (dyad_sign(&lo) <= 0 && dyad_sign(&hi) >= 0) {
                /* a zero in reach, or both signs: no bound */
                rc = final_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, out->emin, NULL, NULL, &ref, w, FLAG_ANY);
            } else {
                uint32_t sign = dyad_sign(&lo) < 0 ? 0x8000u : 0, small, large;
                const dyad *near = sign ? &hi : &lo, *far = sign ? &lo : &hi;
                if ((rc = magnitude_bits(&small, near, out, 1, &bits)) || (rc = magnitude_bits(&large, far, out, 0, &bits))) break;
                rc = add_bits(&c, &v, &bits, estimate_bfloat16(op, sign | small, flush), out, &num, &den);
                if (!rc) rc = add_bits(&c, &v, &bits, estimate_bfloat16(op, sign | large, flush), out, &num, &den);
                /* where the smaller end's value is infinite, the largest finite value: the first input up from it whose
                   value is finite (only inputs near the bottom of the range have infinite values) */
                uint32_t e0 = estimate_bfloat16(op, sign | small, flush);
                if (!rc && (e0 & 0x7FFFu) == 0x7F80u) {
                    for (uint32_t h = small + 1; h <= large && h < 0x7F80u; h++) {
                        uint32_t e1 = estimate_bfloat16(op, sign | h, flush);
                        if ((e1 & 0x7FFFu) != 0x7F80u) {
                            rc = add_bits(&c, &v, &bits, e1, out, &num, &den);
                            break;
                        }
                    }
                }
                if (!rc)
                    rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, out->emin, c.n, c.kinds, c.negs, c.nums, c.dens,
                                          ref_value.kind == VALUE_FINITE ? &ref : &zero_ref);
                if (!rc) rc = nonfinite_reference(&tol, &found, &ref_value, f64);
            }
        } else {
            rc = add_bits(&c, &v, &bits, estimate_bfloat16(op, element_bits(x, i, x_big), flush), out, &num, &den);
            if (!rc)
                rc = candidate_bounds(&tol, &low, &high, &found, out, f64, rnd, ovf, flush, out->emin, c.n, c.kinds, c.negs, c.nums, c.dens,
                                      ref_value.kind == VALUE_FINITE ? &ref : &zero_ref);
            if (!rc) rc = nonfinite_reference(&tol, &found, &ref_value, f64);
        }
        if (rc) break;
        bytes_store(tols + at * 8, 8, &tol);
        bytes_store(lows + at * size, size, &low);
        bytes_store(highs + at * size, size, &high);
        flags[at] = (unsigned char)found;
    }
    for (int s = 0; s < QUOTIENT_CANDIDATES; s++) {
        big_free(&c.nums[s]);
        big_free(&c.dens[s]);
    }
    for (size_t s = 0; s < sizeof vals / sizeof *vals; s++) dyad_free(&vals[s]->v);
    dyad_free(&lo);
    dyad_free(&hi);
    for (size_t s = 0; s < sizeof bigs / sizeof *bigs; s++) big_free(bigs[s]);
    return rc;
}

/* The vector path's values (bfloat16 encodings, little-endian) of elements i0 .. i1 - 1 of op on a bfloat16 input. */
void estimate_values(unsigned char *enc, int op, const unsigned char *x, int x_big, size_t i0, size_t i1, int flush) {
    for (size_t i = i0; i < i1; i++) {
        uint32_t e = estimate_bfloat16(op, element_bits(x, i, x_big), flush);
        enc[2 * (i - i0)] = (unsigned char)(e & 0xFFu);
        enc[2 * (i - i0) + 1] = (unsigned char)(e >> 8);
    }
}
