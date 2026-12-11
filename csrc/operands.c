/* Earlier results as operands (internal): the radius within which an implementation may have
   stored each value, what it may have stored that is not finite, whether an output is one a
   correct implementation can give; and which formats hold every value of others. */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"
#include "words.h"

/* r = the radius of a part with value x stored within its tolerance r: with emin (a flush to zero
   below 2**emin), a part whose box [x - r, x + r] reaches below 2**emin may be read as zero, so r
   also covers |x| there. */
int part_radius(value *r, const value *x, const int64_t *emin) {
    if (!emin || r->kind != VALUE_FINITE || !r->v.m.n || x->kind != VALUE_FINITE) return 0;
    dyad a = x->v, t, tiny; /* a: a read-only view of |x| */
    a.m.neg = 0;
    dyad_init(&t);
    dyad_init(&tiny);
    int rc = dyad_set_si(&tiny, 1, *emin);
    if (!rc) rc = dyad_add(&t, &tiny, &r->v, INT64_C(1) << 40, 1); /* exact: far more bits than either has */
    if (!rc && dyad_cmp(&a, &t) < 0 && dyad_cmp(&a, &r->v) > 0) rc = dyad_copy(&r->v, &a);
    dyad_free(&t);
    dyad_free(&tiny);
    return rc;
}

/* The exponent of the threshold below which a flush to zero may give zero for a value that moves
   into the format moved, under a compute format whose smallest normal number is
   2**compute_emin (foundations.md, Flush to zero between formats): the smallest normal number
   of the format implementations hold moved's values in (float32 for a format with less
   precision, boundaries.py's default_compute), and no less than the compute format's. */
int64_t flush_emin(const floatfmt *moved, int64_t compute_emin) {
    int64_t t = moved->man_bits < 23 ? -126 : moved->emin;
    return t > compute_emin ? t : compute_emin;
}

/* flush_emin for an operand's parts: an integer has no threshold of its own. */
int64_t part_flush_emin(const partfmt *moved, int64_t compute_emin) { return moved->is_int ? compute_emin : flush_emin(&moved->f, compute_emin); }

static int is_finite(const value *x) { return x->kind == VALUE_FINITE; }

/* A part's marks (result.py's Bounds.marks): its flags, with FLAG_ANY where the reference v
   is not finite but finite values may have been stored (low is finite), or where the tolerance is
   infinite (nothing bounds the stored value). */
int part_marks(int flags, const value *v, const value *low, const value *tol) {
    int unbounded = tol->kind == VALUE_INFINITE && !tol->neg;
    return flags | ((!is_finite(v) && is_finite(low)) || unbounded ? FLAG_ANY : 0);
}

/* Whether a correct implementation can output the part o (Bounds.covers): a finite value within
   [lo, hi] (an empty range when lo is NaN), or a non-finite value its flag allows. */
int part_covers(const value *o, const value *lo, const value *hi, int flags) {
    if (o->kind == VALUE_NAN) return !!(flags & FLAG_NAN);
    if (o->kind == VALUE_INFINITE) return !!(flags & (o->neg ? FLAG_MINUS_INF : FLAG_PLUS_INF));
    return is_finite(lo) && is_finite(hi) && dyad_cmp(&lo->v, &o->v) <= 0 && dyad_cmp(&o->v, &hi->v) <= 0;
}

/* *holds = whether format f represents every value of format g, both integer or both float
   (ops/_operands.py's holds): an integer range holding the other's; a float format with infinities
   where g has them, as much precision, as wide a range at both ends, and as large a largest finite value. */
int format_holds(int *holds, const partfmt *f, const partfmt *g) {
    if (f->is_int) {
        bigint flo, fhi, glo, ghi;
        big_init(&flo);
        big_init(&fhi);
        big_init(&glo);
        big_init(&ghi);
        int rc = intfmt_range(&flo, &fhi, f->itemsize, f->is_signed);
        if (!rc) rc = intfmt_range(&glo, &ghi, g->itemsize, g->is_signed);
        dyad a, b;
        a.e = b.e = 0;
        a.m = flo;
        b.m = glo;
        int low = dyad_cmp(&a, &b) <= 0;
        a.m = fhi;
        b.m = ghi;
        *holds = !rc && low && dyad_cmp(&a, &b) >= 0;
        big_free(&flo);
        big_free(&fhi);
        big_free(&glo);
        big_free(&ghi);
        return rc;
    }
    const floatfmt *a = &f->f, *b = &g->f;
    *holds = !(b->special == SPECIAL_IEEE && a->special != SPECIAL_IEEE) && a->man_bits >= b->man_bits && a->emax >= b->emax &&
             a->emin - a->man_bits <= b->emin - b->man_bits;
    if (!*holds) return 0;
    /* the largest finite values too: with equal widths a format whose all-ones encoding is NaN (fn) reaches less than one
       without infinity (fnuz) */
    dyad ta, la, tb, lb;
    dyad *ds[] = {&ta, &la, &tb, &lb};
    for (int z = 0; z < 4; z++) dyad_init(ds[z]);
    int rc = floatfmt_threshold(&ta, &la, a);
    if (!rc) rc = floatfmt_threshold(&tb, &lb, b);
    *holds = !rc && dyad_cmp(&la, &lb) >= 0;
    for (int z = 0; z < 4; z++) dyad_free(ds[z]);
    return rc;
}

/* The widths of the binary format ops/_operands.py makes for exact scalars no standard format
   holds, values of at most bits significant bits between 2**low and 2**high: float64's or wider,
   a whole number of bytes. */
void binary_holding(int64_t *exp_bits, int64_t *man_bits, int64_t bits, int64_t low, int64_t high) {
    int64_t reach = (low < 0 ? -low : low) > (high < 0 ? -high : high) ? (low < 0 ? -low : low) : (high < 0 ? -high : high);
    int64_t e = 11;
    while (((int64_t)1 << (e - 1)) - 2 < reach + bits) e++;
    int64_t m = bits - 1 > 52 ? bits - 1 : 52;
    m += ((-(1 + e + m)) % 8 + 8) % 8;
    *exp_bits = e;
    *man_bits = m;
}

/* An earlier result's values and radii as integers at one exponent (radius_packed): word arithmetic on each element,
   every format at most 64 bits wide. */

/* The element at data in the given byte order, n <= 8 bytes. */
static uint64_t rpack_word(const unsigned char *data, size_t n, int big_endian) {
    uint64_t w = 0;
    for (size_t k = 0; k < n; k++) w |= (uint64_t)data[big_endian ? n - 1 - k : k] << (8 * k);
    return w;
}

/* Part i at data in p's format as (-1)**neg sig 2**e, sig 0 where it is not finite (kind) */
static void rpack_part(int *kind, int *neg, uint64_t *sig, int64_t *e, const partfmt *p, size_t n, const unsigned char *data, size_t i, int big_endian) {
    uint64_t w = rpack_word(data + i * n, n, big_endian);
    if (!p->is_int) {
        floatfmt_decode_word(kind, neg, sig, e, &p->f, w);
        return;
    }
    *kind = VALUE_FINITE;
    *e = 0;
    *neg = p->is_signed && w >> (8 * n - 1) & 1;
    /* a negative value's magnitude 2**(8 n) - w, in 64-bit arithmetic modulo 2**(8 n) */
    *sig = *neg ? (n == 8 ? (uint64_t)0 - w : ((uint64_t)1 << (8 * n)) - w) : w;
}

static int rpack_trailing(uint64_t x) { return word_bits(x & ((uint64_t)0 - x)) - 1; }

/* The top of a + b for a = sa 2**ea, b = sb 2**eb not both 0: the t with 2**(t - 1) <= a + b < 2**t. With a's top
   ha = ea + bits(sa) the larger, a + b < 2**(ha + 1), and a + b >= 2**ha just when sa + floor(b / 2**ea) >= 2**bits(sa)
   (sa and 2**bits(sa) are integers); floor(b / 2**ea) < 2**bits(sa) is a word, and b < 2**ea adds no carry. */
static int64_t rpack_sum_top(uint64_t sa, int64_t ea, uint64_t sb, int64_t eb) {
    if (!sa) return eb + word_bits(sb);
    if (!sb) return ea + word_bits(sa);
    int64_t ha = ea + word_bits(sa), hb = eb + word_bits(sb);
    if (hb > ha) {
        uint64_t s = sa;
        int64_t e = ea, h = ha;
        sa = sb, ea = eb, ha = hb;
        sb = s, eb = e, hb = h;
    }
    if (hb <= ea) return ha;
    int ba = word_bits(sa);
    uint64_t q = eb >= ea ? sb << (eb - ea) : sb >> (ea - eb); /* shifts below 64: sb < 2**(ha - eb), and hb > ea */
    uint64_t room = ba == 64 ? (uint64_t)0 - sa : ((uint64_t)1 << ba) - sa;
    return q >= room ? ha + 1 : ha;
}

/* Element i's value (-1)**neg sx 2**ex and radius sr 2**er, each 0 where not finite (*unb: the radius bounds nothing),
   the radius widened as part_radius widens it (t: scratch for the rare elements its widening may reach) */
static int rpack_element(int *neg, uint64_t *sx, int64_t *ex, uint64_t *sr, int64_t *er, int *unb, const rpack *x, size_t i, value t[2]) {
    int kx, kr, nr, rc = 0;
    rpack_part(&kr, &nr, sr, er, &x->f64, x->rsize, x->radii, i, x->radii_big);
    rpack_part(&kx, neg, sx, ex, &x->p, x->vsize, x->values, i, x->values_big);
    if (x->has_emin && kr == VALUE_FINITE && *sr && kx == VALUE_FINITE && *sx) {
        /* part_radius: |x| >= 2**(max(emin, top of r) + 1) is at least 2**emin + r and leaves r as it is */
        int64_t ta = *ex + word_bits(*sx), tr = *er + word_bits(*sr), m = x->emin > tr ? x->emin : tr;
        if (ta - 1 <= m) {
            t[0].kind = t[1].kind = VALUE_FINITE;
            t[0].neg = 0;
            t[1].neg = *neg;
            t[0].v.e = *er;
            t[1].v.e = *ex;
            if ((rc = big_set_word(&t[0].v.m, *sr, nr)) || (rc = big_set_word(&t[1].v.m, *sx, *neg)) || (rc = part_radius(&t[0], &t[1], &x->emin))) return rc;
            *sr = t[0].v.m.n ? t[0].v.m.w[0] : 0; /* r, or |x| where widened */
            *er = t[0].v.e;
        }
    }
    *unb = kr != VALUE_FINITE;
    if (kx != VALUE_FINITE) *sx = 0;
    if (*unb) *sr = 0;
    return rc;
}

void rpack_init(rpack *x) {
    memset(x, 0, sizeof *x);
}

/* Pass 1 over elements i0 .. i1 - 1: s->any whether a value or radius is nonzero, s->e0 the least exponent of their odd
   significands, s->top the largest top of |x| + r (INT64_MIN for none) */
int rpack_scan(rpack_part_scan *s, const rpack *x, size_t i0, size_t i1) {
    value t[2];
    dyad_init(&t[0].v);
    dyad_init(&t[1].v);
    int rc = 0, any = 0;
    int64_t e0 = 0, top = INT64_MIN;
    for (size_t i = i0; !rc && i < i1; i++) {
        int neg, unb;
        uint64_t sx, sr;
        int64_t ex, er;
        if ((rc = rpack_element(&neg, &sx, &ex, &sr, &er, &unb, x, i, t))) break;
        if (sx) {
            int64_t e = ex + rpack_trailing(sx);
            if (!any || e < e0) e0 = e;
            any = 1;
        }
        if (sr) {
            int64_t e = er + rpack_trailing(sr);
            if (!any || e < e0) e0 = e;
            any = 1;
        }
        if (sx || sr) {
            int64_t b = rpack_sum_top(sx, ex, sr, er);
            if (b > top) top = b;
        }
    }
    dyad_free(&t[0].v);
    dyad_free(&t[1].v);
    s->any = any;
    s->e0 = e0;
    s->top = top;
    return rc;
}

/* x->e0 from the passes over the parts: the least exponent, coarsened to top - 125 where every |x| + r must stay below
   2**125 units (the same whatever the parts, min and max being exact) */
void rpack_fold(rpack *x, const rpack_part_scan *parts, size_t n) {
    int any = 0;
    int64_t e0 = 0, top = INT64_MIN;
    for (size_t k = 0; k < n; k++) {
        if (!parts[k].any) continue;
        if (!any || parts[k].e0 < e0) e0 = parts[k].e0;
        if (parts[k].top > top) top = parts[k].top;
        any = 1;
    }
    if (any && top - e0 > 125) e0 = top - 125;
    x->e0 = e0;
}

/* s 2**k as a 128-bit word pair (lo, hi), for k >= 0 and s 2**k < 2**128 */
static void rpack_shl(uint64_t w[2], uint64_t s, int64_t k) {
    w[0] = k >= 64 ? 0 : s << k;
    w[1] = k >= 64 ? s << (k - 64) : k ? s >> (64 - k) : 0;
}

/* floor(s / 2**k) and whether bits were cut, k > 0 */
static uint64_t rpack_shr(int *cut, uint64_t s, int64_t k) {
    if (k >= 64) {
        *cut = s != 0;
        return 0;
    }
    *cut = (s & (((uint64_t)1 << k) - 1)) != 0;
    return s >> k;
}

static void rpack_store(unsigned char *out, const uint64_t w[2]) {
    for (int b = 0; b < 8; b++) {
        out[b] = (unsigned char)(w[0] >> (8 * b));
        out[8 + b] = (unsigned char)(w[1] >> (8 * b));
    }
}

/* Pass 2 over elements i0 .. i1 - 1 at x->e0: x' = floor(x 2**-e0), r' = ceil(r 2**-e0) plus one where x' moved, as
   128-bit little-endian integers (two's complement, unsigned), and whether the radius bounds nothing, each at its place
   from x->base */
int rpack_fill(const rpack *x, size_t i0, size_t i1) {
    value t[2];
    dyad_init(&t[0].v);
    dyad_init(&t[1].v);
    int rc = 0;
    for (size_t i = i0; !rc && i < i1; i++) {
        int neg, unb, moved = 0, cut;
        uint64_t sx, sr, w[2];
        int64_t ex, er;
        if ((rc = rpack_element(&neg, &sx, &ex, &sr, &er, &unb, x, i, t))) break;
        if (!sx) {
            w[0] = w[1] = 0;
        } else if (ex >= x->e0) {
            rpack_shl(w, sx, ex - x->e0);
        } else {
            w[0] = rpack_shr(&moved, sx, x->e0 - ex);
            w[1] = 0;
            w[0] += (uint64_t)(neg && moved); /* the floor of a negative value: away from zero; below 2**64 */
        }
        if (neg) { /* -w */
            w[0] = ~w[0] + 1;
            w[1] = ~w[1] + (w[0] == 0);
        }
        rpack_store(x->ov + 16 * (i - x->base), w);
        if (!sr) {
            w[0] = w[1] = 0;
        } else if (er >= x->e0) {
            rpack_shl(w, sr, er - x->e0);
        } else {
            w[0] = rpack_shr(&cut, sr, x->e0 - er);
            w[0] += (uint64_t)cut;
            w[1] = 0;
        }
        if (moved) {
            w[0]++;
            w[1] += w[0] == 0;
        }
        rpack_store(x->orad + 16 * (i - x->base), w);
        x->ou[i - x->base] = (unsigned char)unb;
    }
    dyad_free(&t[0].v);
    dyad_free(&t[1].v);
    return rc;
}

/* Bounds.marks (covers 0) or Bounds.covers (covers 1) for parts k0 .. k1 - 1 of arrays of the parts' format p: per part
   out[k - k0], from the part's value a (the reference, or the output covers checks), low lo, and third (the tolerance,
   of f64, for marks; high, of p, for covers), and the flags (a byte per element of components parts). */
int part_checks_run(unsigned char *out, int covers, const partfmt *p, const partfmt *f64, const unsigned char *a, int a_big, const unsigned char *lo,
                    int lo_big, const unsigned char *third, int third_big, const unsigned char *flags, int components, size_t k0, size_t k1) {
    value x, l, t;
    dyad_init(&x.v);
    dyad_init(&l.v);
    dyad_init(&t.v);
    int rc = 0;
    for (size_t k = k0; !rc && k < k1; k++) {
        int f = flags[k / (size_t)components] >> (components == 2 ? 3 * (int)(k & 1) : 0) & FLAG_ALL;
        if ((rc = part_read(&x, p, a, k, a_big)) || (rc = part_read(&l, p, lo, k, lo_big)) || (rc = part_read(&t, covers ? p : f64, third, k, third_big))) break;
        out[k - k0] = (unsigned char)(covers ? part_covers(&x, &l, &t, f) : part_marks(f, &x, &l, &t));
    }
    dyad_free(&x.v);
    dyad_free(&l.v);
    dyad_free(&t.v);
    return rc;
}

/* The radii of parts k0 .. k1 - 1 of values of format p within radii (f64 parts), as Operand.radius widens them for a
   flush (part_radius) under a compute format whose smallest normal number is 2**emin (NULL: no flush): per part the
   radius as a float64 rounded up, into dst + 8 (k - k0). With exact_emin, an exact part read through a conversion at or
   above 2**exact_emin and below the read threshold may be read as zero, so its radius is |x|. */
int radius_parts_run(unsigned char *dst, const partfmt *p, const unsigned char *values, int values_big, const partfmt *f64, const unsigned char *radii,
                     int radii_big, const int64_t *emin, const int64_t *exact_emin, size_t k0, size_t k1) {
    value x, r;
    bigint bits;
    dyad_init(&x.v);
    dyad_init(&r.v);
    big_init(&bits);
    int64_t read_emin = emin ? part_flush_emin(p, *emin) : 0; /* the values' read threshold */
    int rc = 0;
    for (size_t k = k0; !rc && k < k1; k++) {
        if ((rc = part_read(&r, f64, radii, k, radii_big)) || (rc = part_read(&x, p, values, k, values_big)) || (rc = part_radius(&r, &x, emin ? &read_emin : NULL)))
            break;
        if (exact_emin && emin && r.kind == VALUE_FINITE && !r.v.m.n && x.kind == VALUE_FINITE && x.v.m.n && flush_below(top_bit(&x.v), read_emin) &&
            !flush_below(top_bit(&x.v), *exact_emin) && (rc = dyad_abs(&r.v, &x.v)))
            break;
        /* the radius as a float64, rounded up: exact unless a wider format's |x| has more bits */
        bigint a = r.v.m;
        a.neg = 0;
        if (!(rc = floatfmt_encode(&bits, &f64->f, r.kind, r.neg, &a, r.v.e, ROUND_TOWARD_POSITIVE, OVERFLOW_IEEE))) bytes_store(dst + 8 * (k - k0), 8, &bits);
    }
    dyad_free(&x.v);
    dyad_free(&r.v);
    big_free(&bits);
    return rc;
}

/* q 2**s (q nonzero, below 2**64) rounded to nearest even to p significant bits, p below 64: *q and *s updated. */
static void word_round(uint64_t *q, int64_t *s, int64_t p) {
    int b = word_bits(*q);
    if (b <= p) return;
    int shift = b - (int)p;
    uint64_t rest = *q & ((UINT64_C(1) << shift) - 1), half = UINT64_C(1) << (shift - 1);
    *q >>= shift;
    *s += shift;
    if (rest > half || (rest == half && (*q & 1))) *q += 1;
    if (*q >> p) {
        *q >>= 1;
        *s += 1;
    }
}

/* Whether conversion_gaps_run may take its word path for the float format f: IEEE overflow, every integer from 1 up
   normal, and at most 63 significant bits. */
static int gaps_in_words(const partfmt *f) { return !f || (!f->is_int && f->f.special == SPECIAL_IEEE && f->f.emin <= 0 && f->f.man_bits < 63); }

/* The integer gap g as float64 bits (IEEE binary64, float64's format), rounded up. */
static uint64_t float64_up(uint64_t g) {
    if (!g) return 0;
    int b = word_bits(g);
    uint64_t m = g;
    int64_t top = b - 1;
    if (b <= 53) {
        m <<= 53 - b;
    } else {
        int shift = b - 53;
        int up = (g & ((UINT64_C(1) << shift) - 1)) != 0;
        m = (g >> shift) + (uint64_t)up;
        if (m >> 53) {
            m >>= 1;
            top++;
        }
    }
    return (uint64_t)(top + 1023) << 52 | (m & ((UINT64_C(1) << 52) - 1));
}

/* The conversion gaps of integers k0 .. k1 - 1 (integers_read_as, foundations.md, Integers read in a floating-point
   format): each integer v of the integer format ip at data converted to the float format fp as recode converts it
   (part_write: to nearest even, with IEEE overflow), directly and, with through, through the float format through
   first. Per integer, the larger gap |c - v| of a finite conversion c as a float64 rounded up into radii + 8 (k - k0),
   and in flags[k - k0] an infinity's flag for each conversion past fp's range. *any is set where a gap or a flag is
   not zero. */
int conversion_gaps_run(unsigned char *radii, unsigned char *flags, int *any, const partfmt *ip, const unsigned char *data, int big_endian,
                        const partfmt *fp, const partfmt *through, const partfmt *f64, size_t k0, size_t k1) {
    value v, c;
    dyad minus, gap, worst;
    bigint bits;
    dyad_init(&v.v);
    dyad_init(&c.v);
    dyad_init(&minus);
    dyad_init(&gap);
    dyad_init(&worst);
    big_init(&bits);
    size_t size = part_size(fp), wide = through ? part_size(through) : 0;
    unsigned char *scratch = malloc(size + wide);
    int rc = scratch ? 0 : EXACTREF_NOMEM;
    size_t k = k0; /* the next integer: the word path takes them all, else the value path */
    *any = 0;
    if (!rc && gaps_in_words(fp) && gaps_in_words(through)) {
        /* integers of at most 64 bits in words: a conversion is (q, s), q 2**s, compared with the integer in 128 bits */
        for (; k < k1; k++) {
            int kind, neg, flag = 0;
            uint64_t m, largest = 0;
            int64_t e;
            element_decode(&kind, &neg, &m, &e, ip, part_bits(ip, data, k, big_endian));
            for (int path = 0; m && path < (through ? 2 : 1); path++) {
                uint64_t q = m;
                int64_t s = 0;
                if (path) word_round(&q, &s, through->f.man_bits + 1);
                /* past either format's range the conversion is an infinity of the integer's sign */
                int past = path && s + word_bits(q) - 1 > through->f.emax;
                word_round(&q, &s, fp->f.man_bits + 1);
                if (past || s + word_bits(q) - 1 > fp->f.emax) {
                    flag |= neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                    continue;
                }
                /* s + bits(q) is at most 65: the conversion fits 128 bits, and its gap to m is below 2**64 */
                w128 converted = s >= 64 ? w128_make(0, q << (s - 64)) : w128_make(q << s, s ? q >> (64 - s) : 0);
                uint64_t g = w128_lo(w128_abs(w128_sub(converted, w128_make(m, 0))));
                if (g > largest) largest = g;
            }
            uint64_t encoded = float64_up(largest);
            for (int b = 0; b < 8; b++) radii[8 * (k - k0) + (size_t)b] = (unsigned char)(encoded >> (8 * b));
            flags[k - k0] = (unsigned char)flag;
            if (flag || largest) *any = 1;
        }
    }
    for (; !rc && k < k1; k++) {
        int flag = 0;
        if ((rc = part_read(&v, ip, data, k, big_endian)) || (rc = dyad_set_si(&worst, 0, 0))) break;
        for (int path = 0; !rc && path < (through ? 2 : 1); path++) {
            const value *from = &v;
            if (path && !(rc = part_write(scratch + size, 0, through, &v)) && !(rc = part_read(&c, through, scratch + size, 0, 0))) from = &c;
            if (rc || (rc = part_write(scratch, 0, fp, from)) || (rc = part_read(&c, fp, scratch, 0, 0))) break;
            if (c.kind != VALUE_FINITE) {
                /* an integer's conversion is finite or an infinity of its sign */
                flag |= c.neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                continue;
            }
            if ((rc = dyad_neg(&minus, &v.v)) || (rc = dyad_add_exact(&gap, &minus, &c.v))) break;
            gap.m.neg = 0;
            if (dyad_cmp(&gap, &worst) > 0 && (rc = dyad_copy(&worst, &gap))) break;
        }
        if (rc) break;
        /* the gap as a float64 rounded up: exact below 2**53 */
        bigint a = worst.m;
        if ((rc = floatfmt_encode(&bits, &f64->f, VALUE_FINITE, 0, &a, worst.e, ROUND_TOWARD_POSITIVE, OVERFLOW_IEEE))) break;
        bytes_store(radii + 8 * (k - k0), 8, &bits);
        flags[k - k0] = (unsigned char)flag;
        if (flag || worst.m.n) *any = 1;
    }
    free(scratch);
    dyad_free(&v.v);
    dyad_free(&c.v);
    dyad_free(&minus);
    dyad_free(&gap);
    dyad_free(&worst);
    big_free(&bits);
    return rc;
}

/* any_of's widest range for parts k0 .. k1 - 1 (k0 even for complex values): per part, of the n results' bounds in found
   measured from the center (widest_part), the tolerance into tol_out + 8 (k - k0), the range's ends (NaN where it is
   empty) into low_out and high_out at k - k0, and the flags into flag_out at (k - k0) / components; with hold each range
   also holds a finite center (widest_part). With meet, the results' meet in place of their join (narrowest_part), for
   results that each hold every output. */
int widest_run(unsigned char *tol_out, unsigned char *low_out, unsigned char *high_out, unsigned char *flag_out, const partfmt *p, const partfmt *f64,
               const unsigned char *center, int center_big, const bounds_view *found, size_t n, int components, size_t k0, size_t k1, int hold, int meet) {
    value *vals = calloc(3 * n + 3, sizeof *vals);
    int *part_flags = calloc(n + 1, sizeof *part_flags);
    bigint tol;
    big_init(&tol);
    int rc = vals && part_flags ? 0 : EXACTREF_NOMEM;
    for (size_t i = 0; vals && i < 3 * n + 3; i++) dyad_init(&vals[i].v);
    value *c = rc ? NULL : &vals[3 * n], *lo = c ? c + 1 : NULL, *hi = c ? c + 2 : NULL, *t = vals, *l = vals ? vals + n : NULL, *h = vals ? vals + 2 * n : NULL;
    for (size_t k = k0; !rc && k < k1; k++) {
        if ((rc = part_read(c, p, center, k, center_big))) break;
        for (size_t i = 0; !rc && i < n; i++) {
            int shift = components == 2 ? 3 * (int)(k & 1) : 0;
            part_flags[i] = found[i].flags[k / (size_t)components] >> shift & FLAG_ALL;
            if (!(rc = part_read(&t[i], f64, found[i].tol, k, found[i].tol_big)) && !(rc = part_read(&l[i], p, found[i].low, k, found[i].low_big)))
                rc = part_read(&h[i], p, found[i].high, k, found[i].high_big);
        }
        int empty, part;
        if (rc || (rc = meet ? narrowest_part(&tol, lo, hi, &empty, &part, &f64->f, c, n, t, l, h, part_flags)
                             : widest_part(&tol, lo, hi, &empty, &part, &f64->f, c, n, t, l, h, part_flags, hold)))
            break;
        bytes_store(tol_out + 8 * (k - k0), 8, &tol);
        if (empty) {
            lo->kind = hi->kind = VALUE_NAN; /* an empty range's ends are NaN */
            lo->neg = hi->neg = 0;
        }
        if ((rc = part_write(low_out, k - k0, p, lo)) || (rc = part_write(high_out, k - k0, p, hi))) break;
        size_t at = (k - k0) / (size_t)components;
        if (components == 2 && k & 1) {
            flag_out[at] = (unsigned char)(flag_out[at] | part << 3);
        } else {
            flag_out[at] = (unsigned char)part;
        }
    }
    for (size_t i = 0; vals && i < 3 * n + 3; i++) dyad_free(&vals[i].v);
    free(vals);
    free(part_flags);
    big_free(&tol);
    return rc;
}
