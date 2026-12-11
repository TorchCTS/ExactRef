/* oneDNN's gelu kernels as PyTorch's CPUs run them (proofs/gelu.md, oneDNN's kernels): the sequence of each kernel
   in float32, step for step, every operation rounded to nearest by emulate.c's arithmetic (an fma once). With flush
   (FEMU_FLUSH_ARM or FEMU_FLUSH_X86, the CPU's flush-to-zero mode) the arithmetic flushes as the CPU does: each
   operation reads a subnormal operand as a zero of its sign, and a rounding gives a zero of its sign where its result
   is tiny by the CPU's rule (emulate.c). Values are float32 encodings. A value the kernel takes from the C library
   (the lookup tables' erff and expf, the reference backward's) is a range of floats, given; rounding to nearest is
   monotone in each operand, and so are reading as zero and flushing, so the sequence run at the corners of those
   ranges gives the ends of every result it can produce. Everything else is a point.

   The constants below are the ones oneDNN's kernels evaluate (oneDNN 80afa710 in PyTorch 2.14.1, b38f97eb in 2.15.0;
   src/cpu/aarch64 and src/cpu/x64 injectors/jit_uni_eltwise_injector.cpp, src/common/math_utils.hpp): exactref takes
   them as they are so that it can validate oneDNN's results against the exact ones. */
#include "exactref.h"

/* float32's arithmetic without flush, with ARM's, and with x86's */
static const femu F32 = {24, -126, 104, ((uint64_t)1 << 24) - 1, ROUND_NEAREST_EVEN, 0, 1};
static const femu F32_ARM = {24, -126, 104, ((uint64_t)1 << 24) - 1, ROUND_NEAREST_EVEN, FEMU_FLUSH_ARM, 1};
static const femu F32_X86 = {24, -126, 104, ((uint64_t)1 << 24) - 1, ROUND_NEAREST_EVEN, FEMU_FLUSH_X86, 1};

#define SIGN 0x80000000u
#define ABS(u) ((u) & 0x7fffffffu)
#define NAN32 0x7fc00000u

/* u as F's operations read it: with F's flush, a subnormal is a zero of its sign */
static fvalue decode(const femu *F, uint32_t u) {
    fvalue v;
    uint32_t e = (u >> 23) & 0xff, m = u & 0x7fffff;
    if (F->flush && !e) m = 0;
    v.neg = (int)(u >> 31);
    if (e == 0xff) {
        v.kind = m ? VALUE_NAN : VALUE_INFINITE;
        v.sig = 0;
        v.e = 0;
        if (m) v.neg = 0;
    } else {
        v.kind = VALUE_FINITE;
        v.sig = e ? (m | (1u << 23)) : m;
        v.e = e ? (int64_t)e - 150 : -149;
        if (!v.sig) v.e = 0;
    }
    return v;
}

static uint32_t encode(const fvalue *v) {
    uint32_t s = v->neg ? SIGN : 0;
    if (v->kind == VALUE_NAN) return NAN32;
    if (v->kind == VALUE_INFINITE) return s | 0x7f800000u;
    if (!v->sig) return s;
    uint64_t sig = v->sig;
    int64_t e = v->e;
    while (sig < (1u << 23) && e > -149) {
        sig <<= 1;
        e--;
    }
    while (sig >> 24) { /* not reached for rounded values: sig is below 2**24 */
        sig >>= 1;
        e++;
    }
    if (sig < (1u << 23)) return s | (uint32_t)sig; /* subnormal: e is -149 */
    return s | (uint32_t)(e + 150) << 23 | (uint32_t)(sig & 0x7fffff);
}

static uint32_t fmul(const femu *F, uint32_t a, uint32_t b) {
    fvalue x = decode(F, a), y = decode(F, b), r;
    femu_mul(&r, F, &x, &y);
    return encode(&r);
}

static uint32_t fadd(const femu *F, uint32_t a, uint32_t b) {
    fvalue x = decode(F, a), y = decode(F, b), r;
    femu_add(&r, F, &x, &y);
    return encode(&r);
}

static uint32_t fsub(const femu *F, uint32_t a, uint32_t b) { return fadd(F, a, b ^ SIGN); }

/* fl(a b + c), one rounding */
static uint32_t ffma(const femu *F, uint32_t a, uint32_t b, uint32_t c) {
    fvalue x = decode(F, a), y = decode(F, b), z = decode(F, c), r;
    femu_fma(&r, F, &x, &y, &z);
    return encode(&r);
}

/* fl(a / b) by IEEE's rules */
static uint32_t fdiv(const femu *F, uint32_t a, uint32_t b) {
    fvalue x = decode(F, a), y = decode(F, b), r;
    int neg = x.neg != y.neg;
    uint32_t s = neg ? SIGN : 0;
    if (x.kind == VALUE_NAN || y.kind == VALUE_NAN) return NAN32;
    if (x.kind == VALUE_INFINITE) return y.kind == VALUE_INFINITE ? NAN32 : s | 0x7f800000u;
    if (y.kind == VALUE_INFINITE) return s;
    if (!y.sig) return x.sig ? s | 0x7f800000u : NAN32;
    if (!x.sig) return s;
    while (x.sig < (1u << 23)) {
        x.sig <<= 1;
        x.e--;
    }
    while (y.sig < (1u << 23)) {
        y.sig <<= 1;
        y.e--;
    }
    /* a quotient of 40 or 41 bits, the remainder as the sticky bit */
    uint64_t num = x.sig << 40, q = num / y.sig, rest = num % y.sig;
    femu_round(&r, F, neg, 0, q, x.e - y.e - 40, rest != 0);
    return encode(&r);
}

/* v 2**n, rounded (SVE's fscale) */
static uint32_t fscale(const femu *F, uint32_t a, int64_t n) {
    fvalue x = decode(F, a), r;
    if (x.kind != VALUE_FINITE || !x.sig) return a;
    femu_round(&r, F, x.neg, 0, x.sig, x.e + n, 0);
    return encode(&r);
}

/* floor(a), and *n its integer (here |a| < 2**8); a value that is not finite, or is integral, is itself */
static uint32_t ffloor(const femu *F, uint32_t a, int64_t *n) {
    fvalue x = decode(F, a);
    *n = 0;
    if (x.kind != VALUE_FINITE || !x.sig) return a;
    if (x.e >= 0) {
        *n = (x.neg ? -1 : 1) * (int64_t)(x.e < 40 ? x.sig << x.e : 0);
        return a;
    }
    uint64_t whole = -x.e >= 64 ? 0 : x.sig >> -x.e, frac = -x.e >= 64 ? x.sig : x.sig & (((uint64_t)1 << -x.e) - 1);
    if (x.neg && frac) whole++; /* toward minus infinity */
    *n = x.neg ? -(int64_t)whole : (int64_t)whole;
    if (!whole) return 0; /* a positive fraction: +0 */
    fvalue r = {VALUE_FINITE, x.neg, whole, 0};
    return encode(&r);
}

/* -1, 0, 1 by value (+0 and -0 equal); NaN compares as neither (2) */
static int fcmp(uint32_t a, uint32_t b) {
    if ((ABS(a) > 0x7f800000u) || (ABS(b) > 0x7f800000u)) return 2;
    if (!ABS(a) && !ABS(b)) return 0;
    int64_t x = (a & SIGN) ? -(int64_t)ABS(a) : (int64_t)a, y = (b & SIGN) ? -(int64_t)ABS(b) : (int64_t)b;
    return x < y ? -1 : x > y;
}

static uint32_t lower(uint32_t a, uint32_t b) {
    if (ABS(a) > 0x7f800000u || ABS(b) > 0x7f800000u) return NAN32;
    int c = fcmp(a, b);
    return c < 0 || (c == 0 && (a & SIGN)) ? a : b;
}

static uint32_t higher(uint32_t a, uint32_t b) {
    if (ABS(a) > 0x7f800000u || ABS(b) > 0x7f800000u) return NAN32;
    int c = fcmp(a, b);
    return c > 0 || (c == 0 && !(a & SIGN)) ? a : b;
}

/* the ends over corner results: the least and the greatest of those that are not NaN (NaN where every one is), and
   whether one is NaN */
typedef struct {
    uint32_t lo, hi;
    int any, nan;
} ends;

static void ends_add(ends *r, uint32_t y) {
    if (ABS(y) > 0x7f800000u) {
        r->nan = 1;
    } else if (!r->any) {
        r->lo = r->hi = y;
        r->any = 1;
    } else {
        r->lo = lower(r->lo, y);
        r->hi = higher(r->hi, y);
    }
}

#define F(x) ((uint32_t)(x))
#define ONE 0x3f800000u
#define HALF 0x3f000000u
#define RSQRT2 0x3f3504f3u     /* 1 / sqrt 2 */
#define RSQRTPI 0x3f106ebau    /* 1 / sqrt pi */
#define AS_P 0x3ea7ba05u       /* Abramowitz and Stegun's p */
static const uint32_t AS_POL[5] = {0x3e827906u, 0xbe91a98eu, 0x3fb5f0e3u, 0xbfba00e3u, 0x3f87dc22u};

/* ---- aarch64, SVE at 16 bytes */

/* FEXPA's table: 2**(i / 64)'s fraction, 23 bits */
static const uint32_t FEXPA[64] = {
#include "onednn_fexpa.inc"
};

/* exp_compute_vector_fwd with both clamps (the injector's input range is unbounded) */
static uint32_t exp_sve(const femu *F, uint32_t t0) {
    t0 = lower(t0, 0x42b17218u);
    t0 = higher(t0, 0xc2aeac50u);
    t0 = fmul(F, t0, 0x3fb8aa3bu);
    int64_t n;
    uint32_t t1 = ffloor(F, t0, &n);
    t1 = fsub(F, t0, t1);
    t0 = fadd(F, t1, ONE);
    uint32_t in = t0 >> 17;
    t1 = (in >> 6 & 0xff) << 23 | FEXPA[in & 63];
    t1 = fscale(F, t1, n);
    uint32_t t2 = fsub(F, t0, t0 & ~((1u << 17) - 1));
    t0 = ffma(F, 0x3e772df2u, t2, 0x3f31721cu);
    t0 = ffma(F, t0, t2, ONE);
    return fmul(F, t1, t0);
}

/* gelu_erf forward, the lookup-table path, at one corner of the table entries */
static uint32_t sve_erf_tail(const femu *F, uint32_t s, uint32_t a1, uint32_t r, uint32_t erf_r, uint32_t scale_r, int sat) {
    uint32_t d = fsub(F, a1, r), d2 = fmul(F, d, d);
    uint32_t t0 = ffma(F, 0x3eaaaaabu, d, r);
    uint32_t t1 = ffma(F, d2 ^ SIGN, t0, d);
    uint32_t e = sat ? ONE : ffma(F, scale_r, t1, erf_r);
    e |= s & SIGN;
    uint32_t h = fmul(F, s, HALF);
    return ffma(F, h, e, h);
}

/* tables: 513 entries each of erff(i / 128)'s and expf(fl(-r r))'s ranges, low then high */
static void sve_erf_fwd(const femu *F, ends *r_ends, uint32_t s, const uint32_t *tab) {
    uint32_t a5 = fmul(F, s, RSQRT2), a1 = ABS(a5);
    int sat = ABS(a5) <= 0x7f800000u && fcmp(a1, 0x407c0000u) == 1;
    if (ABS(a1) <= 0x7f800000u) a1 = lower(a1, 0x407c0000u);
    uint32_t a2 = fadd(F, a1, 0x47800000u), r = fsub(F, a2, 0x47800000u);
    uint32_t idx = a2 - 0x47800000u;
    if (idx > 512) idx = 512;
    const uint32_t *erf_lo = tab, *erf_hi = tab + 513, *exp_lo = tab + 1026, *exp_hi = tab + 1539;
    const uint32_t K = 0x3f906ebbu; /* 1.12837922573089599609375f */
    uint32_t table[2][2] = {{erf_lo[idx], erf_hi[idx]}, {fmul(F, K, exp_lo[idx]), fmul(F, K, exp_hi[idx])}};
    for (int i = 0; i < 4; i++) ends_add(r_ends, sve_erf_tail(F, s, a1, r, table[0][i & 1], table[1][i >> 1], sat));
}

/* Abramowitz and Stegun's derivative, as both injectors compute it, with the injector's exp */
static uint32_t as_derivative(const femu *F, uint32_t s, uint32_t (*exp_fn)(const femu *, uint32_t)) {
    uint32_t R = fmul(F, s, RSQRT2);
    uint32_t q = exp_fn(F, fmul(F, R, R) ^ SIGN);
    uint32_t T = fmul(F, fmul(F, R, RSQRTPI), q);
    uint32_t W = fdiv(F, ONE, ffma(F, AS_P, ABS(R), ONE));
    uint32_t src = fmul(F, q ^ SIGN, W);
    uint32_t pol = AS_POL[4];
    for (int k = 3; k >= 0; k--) pol = ffma(F, pol, W, AS_POL[k]);
    src = ffma(F, src, pol, ONE) ^ (R & SIGN);
    uint32_t P = fadd(F, T, HALF);
    return ffma(F, src, HALF, P);
}

static uint32_t sve_tanh_fwd(const femu *F, uint32_t s) {
    uint32_t g = fmul(F, s, s);
    g = ffma(F, g, 0x3d372713u, ONE);
    g = fmul(F, g, fmul(F, s, 0x3f4c422au));
    /* tanh: 1 - 2 / (1 + exp(2 g)), or g (1 - g g / 3) below 0.05 (an integer comparison of |g|'s encoding) */
    int small = (int32_t)ABS(g) < (int32_t)0x3d4ccccdu;
    uint32_t t0 = exp_sve(F, fadd(F, g, g));
    t0 = fadd(F, t0, ONE);
    t0 = fsub(F, ONE, fdiv(F, 0x40000000u, t0));
    uint32_t t1 = ffma(F, fmul(F, g, g), 0xbeaaaaabu, ONE);
    t1 = fmul(F, t1, g);
    uint32_t t = small ? t1 : t0;
    return fmul(F, ffma(F, t, s, s), HALF);
}

/* ---- x64, AVX-512 */

/* oneDNN's minimax coefficients for its x64 gelu_erf, the values to validate that kernel's results with */
static const uint32_t MINIMAX[192] = {
#include "onednn_minimax.inc"
};


/* minps and maxps: the second operand where either is NaN */
static uint32_t minps(uint32_t a, uint32_t b) { return fcmp(a, b) == -1 ? a : b; }
static uint32_t maxps(uint32_t a, uint32_t b) { return fcmp(a, b) == 1 ? a : b; }

static uint32_t exp_x64(const femu *F, uint32_t v) {
    int below = fcmp(v, 0xc2aeac50u) == -1;
    v = minps(v, 0x42b17218u);
    v = maxps(v, 0xc2aeac50u);
    uint32_t r = v, fx = fadd(F, fmul(F, v, 0x3fb8aa3bu), HALF);
    int64_t n;
    fx = ffloor(F, fx, &n);
    r = ffma(F, fx ^ SIGN, 0x3f317218u, r);
    uint32_t scale = below ? 0 : (uint32_t)(n - 1 + 127) << 23;
    uint32_t p = 0x3c07cfceu;
    p = ffma(F, p, r, 0x3d2b9d0du);
    p = ffma(F, p, r, 0x3e2aad40u);
    p = ffma(F, p, r, 0x3efffee3u);
    p = ffma(F, p, r, 0x3f7ffffbu);
    p = ffma(F, p, r, ONE);
    return fmul(F, fmul(F, p, scale), 0x40000000u);
}

static uint32_t x64_erf_fwd(const femu *F, uint32_t s) {
    uint32_t pos = ABS(s);
    int32_t idx = (int32_t)(pos + 0xc21fffffu) >> 21;
    if (idx < 1) idx = 1;
    if (idx > 24) idx = 24;
    if (fcmp(0x40b15ceeu, pos) == -1) idx = 23;
    idx &= 31;
    uint32_t pol = MINIMAX[5 * 32 + idx];
    for (int deg = 4; deg >= 0; deg--) pol = ffma(F, pol, pos, MINIMAX[deg * 32 + idx]);
    pol = fadd(F, pol ^ (s & SIGN), ONE);
    return fmul(F, fmul(F, s, pol), HALF);
}

/* ---- the reference kernel (math_utils.hpp), float32, one fma by contraction */

static uint32_t ref_derivative(const femu *F, uint32_t *inner, uint32_t dd, uint32_t v, uint32_t erf_v, uint32_t exp_w) {
    *inner = ffma(F, fmul(F, v, 0x3f906ebbu), exp_w, fadd(F, ONE, erf_v));
    return fmul(F, fmul(F, dd, HALF), *inner);
}

/* the float32 encoding of a rounded to nearest in float16 (out 1) or bfloat16 (out 2) */
static uint32_t narrowed(uint32_t a, int out) {
    static const femu F16 = {11, -14, 5, ((uint64_t)1 << 11) - 1, ROUND_NEAREST_EVEN, 0, 1};
    static const femu BF16 = {8, -126, 120, ((uint64_t)1 << 8) - 1, ROUND_NEAREST_EVEN, 0, 1};
    fvalue v = decode(&F32, a), r;
    if (!out || v.kind != VALUE_FINITE || !v.sig) return a;
    femu_round(&r, out == 1 ? &F16 : &BF16, v.neg, 0, v.sig, v.e, 0);
    return encode(&r);
}

/* mode: ONEDNN_* below. x, dy: n float32 encodings (dy for the backwards); lib: the table (SVE forward), or n each of
   v, erff(v)'s range and expf(fl(-v v))'s range (the reference backward), low then high; flush: a subnormal float32
   result becomes a zero of its sign (the GB10's bfloat16 reference backward); out: the result rounded to float16 (1)
   or bfloat16 (2), 0 for float32; ftz: the CPU's flush-to-zero mode, 0, FEMU_FLUSH_ARM, or FEMU_FLUSH_X86. lo, hi:
   the ends over the results that are not NaN, float32 encodings (NaN where every one is); maybe_nan: 1 where the
   result may be NaN. */
void onednn_gelu(uint32_t *lo, uint32_t *hi, unsigned char *maybe_nan, int mode, const uint32_t *x, const uint32_t *dy, const uint32_t *lib, size_t n,
                 int flush, int out, int ftz) {
    const femu *F = ftz == FEMU_FLUSH_ARM ? &F32_ARM : ftz == FEMU_FLUSH_X86 ? &F32_X86 : &F32;
    for (size_t i = 0; i < n; i++) {
        uint32_t s = x[i];
        ends r = {0, 0, 0, 0};
        switch (mode) {
            case ONEDNN_SVE_ERF:
                sve_erf_fwd(F, &r, s, lib);
                break;
            case ONEDNN_SVE_ERF_BACKWARD:
                ends_add(&r, fmul(F, as_derivative(F, s, exp_sve), dy[i]));
                break;
            case ONEDNN_SVE_TANH:
                ends_add(&r, sve_tanh_fwd(F, s));
                break;
            case ONEDNN_X64_ERF:
                ends_add(&r, x64_erf_fwd(F, s));
                break;
            case ONEDNN_X64_ERF_BACKWARD:
                ends_add(&r, fmul(F, as_derivative(F, s, exp_x64), dy[i]));
                break;
            default: { /* ONEDNN_REF_ERF_BACKWARD: lib holds n each of v, erf low, erf high, exp low, exp high */
                int below = 0, above = 0;
                for (int k = 0; k < 4; k++) {
                    uint32_t inner, y = ref_derivative(F, &inner, dy[i], lib[i], lib[(1 + (k & 1)) * n + i], lib[(3 + (k >> 1)) * n + i]);
                    ends_add(&r, y);
                    below |= fcmp(inner, 0) == -1;
                    above |= fcmp(inner, 0) == 1;
                }
                /* an infinite gradient times an inner factor whose range holds zero: NaN between the corners too */
                if (ABS(dy[i]) == 0x7f800000u && below && above) r.nan = 1;
            }
        }
        uint32_t a = r.any ? r.lo : NAN32, b = r.any ? r.hi : NAN32;
        if (flush) {
            if (ABS(a) < 0x00800000u) a &= SIGN;
            if (ABS(b) < 0x00800000u) b &= SIGN;
        }
        lo[i] = narrowed(a, out);
        hi[i] = narrowed(b, out);
        maybe_nan[i] = (unsigned char)r.nan;
    }
}
