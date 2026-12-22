/* The extension module exactref._c: the Python entry points to exactref's C (internal). Only
   exactref._native imports it. Built for the limited API of Python 3.10 (abi3): arrays cross as
   bytes (no buffer protocol there), integers of up to two words through the int API and longer
   ones through int.to_bytes and int.from_bytes. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "exactref.h"
#include "words.h"

/* Entry points return None as Py_NewRef(Py_None), never by Py_RETURN_NONE: Python 3.12.3's headers define that macro
   without taking a reference even for the 3.10 limited API, so a module built with them would drop a reference to None
   on every call under 3.10 and 3.11, which ends the interpreter. */

/* Dyadic exponents up to this size cross as 64-bit integers; beyond it a call returns
   NotImplemented and _native moves the exponents to a base first. */
#define EXP_CROSS ((long long)1 << 61)

static PyObject *little_obj;     /* the str "little" */
static PyObject *word_bits_obj;  /* the int 64 */
static PyObject *from_bytes_obj; /* int.from_bytes */

static PyObject *py_physical_cores(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyLong_FromLong(physical_cores());
}

/* Sets the Python error for rc and returns NULL. */
static PyObject *error(int rc) {
    switch (rc) {
    case EXACTREF_NOMEM: return PyErr_NoMemory();
    case EXACTREF_OVERFLOW: PyErr_SetString(PyExc_OverflowError, "exactref._c: a value is past the range the C holds"); return NULL;
    case EXACTREF_ZERO_DIVISION: PyErr_SetString(PyExc_ZeroDivisionError, "dyadic division by zero"); return NULL;
    case EXACTREF_DOMAIN: PyErr_SetString(PyExc_ValueError, "square root of a negative number"); return NULL;
    case EXACTREF_LOG_DOMAIN: PyErr_SetString(PyExc_ValueError, "logarithm of a number that is not positive"); return NULL;
    case EXACTREF_INTERNAL: PyErr_SetString(PyExc_SystemError, "exactref._c: an internal check failed"); return NULL;
    case EXACTREF_UNDECIDED: PyErr_SetString(PyExc_ArithmeticError, "a value was not separated from a rounding boundary within the precision cap"); return NULL;
    case EXACTREF_INT_OVERFLOW: PyErr_SetString(PyExc_OverflowError, "an integer result is outside the output format's range"); return NULL;
    default: PyErr_SetString(PyExc_SystemError, "exactref._c: unknown error"); return NULL;
    }
}

/* b = the Python int obj; -1 with a Python error set on failure. */
static int int_load(PyObject *obj, bigint *b) {
    int overflow;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (v == -1 && PyErr_Occurred()) return -1;
    b->n = 0;
    if (!overflow) {
        uint64_t mag = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
        b->neg = v < 0;
        if (mag) b->w[b->n++] = mag;
        return 0;
    }
    b->neg = overflow < 0;
    int rc = -1;
    PyObject *mag = PyNumber_Absolute(obj), *bits = NULL, *bytes = NULL;
    if (!mag) return -1;
    /* two words: the low one by its mask, the high one after a shift */
    PyObject *high = PyNumber_Rshift(mag, word_bits_obj);
    if (!high) {
        Py_DECREF(mag);
        return -1;
    }
    int big = 0;
    unsigned long long hi = PyLong_AsUnsignedLongLong(high);
    Py_DECREF(high);
    if (hi == (unsigned long long)-1 && PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) {
            Py_DECREF(mag);
            return -1;
        }
        PyErr_Clear();
        big = 1;
    }
    if (!big) {
        b->w[0] = PyLong_AsUnsignedLongLongMask(mag);
        b->w[1] = hi;
        b->n = 2;
        big_trim(b);
        Py_DECREF(mag);
        return 0;
    }
    bits = PyObject_CallMethod(mag, "bit_length", NULL);
    Py_ssize_t nbits = bits ? PyLong_AsSsize_t(bits) : -1;
    if (nbits >= 0) bytes = PyObject_CallMethod(mag, "to_bytes", "nO", (nbits + 7) / 8, little_obj);
    char *s;
    Py_ssize_t len;
    if (bytes && PyBytes_AsStringAndSize(bytes, &s, &len) == 0) {
        size_t words = ((size_t)len + 7) / 8;
        if (big_reserve(b, words)) {
            PyErr_NoMemory();
        } else {
            for (size_t i = 0; i < words; i++) {
                uint64_t w = 0;
                for (size_t k = 0; k < 8 && 8 * i + k < (size_t)len; k++) w |= (uint64_t)(unsigned char)s[8 * i + k] << (8 * k);
                b->w[i] = w;
            }
            b->n = words;
            big_trim(b);
            rc = 0;
        }
    }
    Py_XDECREF(mag);
    Py_XDECREF(bits);
    Py_XDECREF(bytes);
    return rc;
}

/* The Python int of b. */
static PyObject *int_store(const bigint *b) {
    if (!b->n) return PyLong_FromLong(0);
    if (b->n == 1 && b->w[0] <= (uint64_t)LLONG_MAX) return PyLong_FromLongLong(b->neg ? -(long long)b->w[0] : (long long)b->w[0]);
    PyObject *mag;
    if (b->n <= 2) {
        /* the high word shifted up, or'd with the low one */
        PyObject *high = PyLong_FromUnsignedLongLong(b->n == 2 ? b->w[1] : 0), *low = PyLong_FromUnsignedLongLong(b->w[0]);
        PyObject *shifted = high ? PyNumber_Lshift(high, word_bits_obj) : NULL;
        mag = shifted && low ? PyNumber_Or(shifted, low) : NULL;
        Py_XDECREF(high);
        Py_XDECREF(low);
        Py_XDECREF(shifted);
    } else {
        PyObject *bytes = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(8 * b->n));
        if (!bytes) return NULL;
        char *s = PyBytes_AsString(bytes); /* a new object: still ours to fill */
        for (size_t i = 0; i < 8 * b->n; i++) s[i] = (char)(b->w[i / 8] >> (8 * (i % 8)));
        mag = PyObject_CallFunctionObjArgs(from_bytes_obj, bytes, little_obj, NULL);
        Py_DECREF(bytes);
    }
    if (!mag || !b->neg) return mag;
    PyObject *negated = PyNumber_Negative(mag);
    Py_DECREF(mag);
    return negated;
}

/* x = the pair (m, e); 1 when e is beyond EXP_CROSS, -1 with a Python error on failure. */
static int dyad_load(PyObject *pair, dyad *x) {
    if (!PyTuple_Check(pair) || PyTuple_Size(pair) != 2) {
        PyErr_SetString(PyExc_TypeError, "a dyadic is a pair (m, e)");
        return -1;
    }
    int overflow;
    long long e = PyLong_AsLongLongAndOverflow(PyTuple_GetItem(pair, 1), &overflow);
    if (e == -1 && PyErr_Occurred()) return -1;
    if (overflow || e > EXP_CROSS || e < -EXP_CROSS) return 1;
    int rc = int_load(PyTuple_GetItem(pair, 0), &x->m);
    x->e = x->m.n ? e : 0; /* a zero is 0 2**0 */
    return rc;
}

/* The dyadic operations' error for rc: NotImplemented (not an error) for an exponent out of range, which _native makes
   again with the exponents moved to a base; else error(rc). */
static PyObject *crossing_error(int rc) { return rc == EXACTREF_OVERFLOW ? Py_NewRef(Py_NotImplemented) : error(rc); }

/* The pair (m, e) of r, or the dyadic operations' error of rc. */
static PyObject *dyad_store(const dyad *r, int rc) {
    if (rc) return crossing_error(rc);
    PyObject *m = int_store(&r->m);
    if (!m) return NULL;
    PyObject *e = PyLong_FromLongLong(r->e);
    PyObject *out = e ? PyTuple_Pack(2, m, e) : NULL;
    Py_DECREF(m);
    Py_XDECREF(e);
    return out;
}

typedef int unary_op(dyad *, const dyad *, int64_t, int);
typedef int binary_op(dyad *, const dyad *, const dyad *, int64_t, int);

static PyObject *unary(PyObject *args, unary_op *op) {
    PyObject *xo;
    long long p;
    int up;
    if (!PyArg_ParseTuple(args, "OLp", &xo, &p, &up)) return NULL;
    dyad x, r;
    dyad_init(&x);
    dyad_init(&r);
    PyObject *out;
    int loaded = dyad_load(xo, &x);
    if (loaded) {
        out = loaded > 0 ? crossing_error(EXACTREF_OVERFLOW) : NULL;
    } else {
        out = dyad_store(&r, op(&r, &x, p, up));
    }
    dyad_free(&x);
    dyad_free(&r);
    return out;
}

static PyObject *binary(PyObject *args, binary_op *op) {
    PyObject *xo, *yo;
    long long p;
    int up;
    if (!PyArg_ParseTuple(args, "OOLp", &xo, &yo, &p, &up)) return NULL;
    dyad x, y, r;
    dyad_init(&x);
    dyad_init(&y);
    dyad_init(&r);
    PyObject *out;
    int loaded = dyad_load(xo, &x);
    if (!loaded) loaded = dyad_load(yo, &y);
    if (loaded) {
        out = loaded > 0 ? crossing_error(EXACTREF_OVERFLOW) : NULL;
    } else {
        out = dyad_store(&r, op(&r, &x, &y, p, up));
    }
    dyad_free(&x);
    dyad_free(&y);
    dyad_free(&r);
    return out;
}

static PyObject *py_rnd(PyObject *self, PyObject *args) {
    (void)self;
    return unary(args, dyad_rnd);
}

/* expm1_end(x, p, up), for tests: OverflowError for an x with an exponent beyond 2**61, as exp's binding */
static PyObject *py_expm1_end(PyObject *self, PyObject *args) {
    PyObject *xo;
    long long p;
    int up;
    (void)self;
    if (!PyArg_ParseTuple(args, "OLp", &xo, &p, &up)) return NULL;
    dyad x, r;
    dyad_init(&x);
    dyad_init(&r);
    PyObject *out = NULL;
    int loaded = dyad_load(xo, &x);
    if (loaded > 0)
        PyErr_SetString(PyExc_OverflowError, "expm1 of a dyadic with an exponent beyond 2**61");
    else if (!loaded)
        out = dyad_store(&r, expm1_end(&r, &x, p, up));
    dyad_free(&x);
    dyad_free(&r);
    return out;
}

static PyObject *py_sqrt(PyObject *self, PyObject *args) {
    (void)self;
    return unary(args, dyad_sqrt);
}

static PyObject *py_add(PyObject *self, PyObject *args) {
    (void)self;
    return binary(args, dyad_add);
}

static PyObject *py_mul(PyObject *self, PyObject *args) {
    (void)self;
    return binary(args, dyad_mul);
}

static PyObject *py_div(PyObject *self, PyObject *args) {
    (void)self;
    return binary(args, dyad_div);
}

/* (lo, hi): two pairs, or NULL with the error of rc. */
static PyObject *pair_of_dyads(const dyad *lo, const dyad *hi, int rc) {
    if (rc) return error(rc);
    PyObject *a = dyad_store(lo, 0), *b = a ? dyad_store(hi, 0) : NULL;
    PyObject *out = b ? PyTuple_Pack(2, a, b) : NULL;
    Py_XDECREF(a);
    Py_XDECREF(b);
    return out;
}

static PyObject *py_ln2(PyObject *self, PyObject *args) {
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "L", &p)) return NULL;
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = pair_of_dyads(&lo, &hi, ln2_bounds(&lo, &hi, p));
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

static PyObject *py_exp(PyObject *self, PyObject *args) {
    PyObject *xo;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "OL", &xo, &p)) return NULL;
    dyad x, lo, hi;
    bigint n;
    dyad_init(&x);
    dyad_init(&lo);
    dyad_init(&hi);
    big_init(&n);
    PyObject *out = NULL;
    int loaded = dyad_load(xo, &x);
    if (loaded > 0) {
        PyErr_SetString(PyExc_OverflowError, "exp of a dyadic with an exponent beyond 2**61");
    } else if (!loaded) {
        PyObject *bounds = pair_of_dyads(&lo, &hi, exp_bounds(&lo, &hi, &n, &x, p));
        PyObject *shift = bounds ? int_store(&n) : NULL;
        if (shift) out = PyTuple_Pack(3, PyTuple_GetItem(bounds, 0), PyTuple_GetItem(bounds, 1), shift);
        Py_XDECREF(bounds);
        Py_XDECREF(shift);
    }
    dyad_free(&x);
    dyad_free(&lo);
    dyad_free(&hi);
    big_free(&n);
    return out;
}

static PyObject *py_exp_near_one(PyObject *self, PyObject *args) {
    PyObject *xo;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "OL", &xo, &p)) return NULL;
    dyad x, lo, hi;
    dyad_init(&x);
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = NULL;
    int loaded = dyad_load(xo, &x), ok_lo = 0, ok_hi = 0, rc = 0;
    if (loaded > 0) {
        PyErr_SetString(PyExc_OverflowError, "exp of a dyadic with an exponent beyond 2**61");
    } else if (!loaded) {
        if (!(rc = exp_near_one(&lo, &ok_lo, &x, p, 0))) rc = exp_near_one(&hi, &ok_hi, &x, p, 1);
        if (!rc && !(ok_lo && ok_hi)) {
            Py_INCREF(Py_None);
            out = Py_None;
        } else {
            out = pair_of_dyads(&lo, &hi, rc);
        }
    }
    dyad_free(&x);
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

static PyObject *py_log(PyObject *self, PyObject *args) {
    PyObject *mo, *eo;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOL", &mo, &eo, &p)) return NULL;
    bigint m, e;
    dyad lo, hi;
    big_init(&m);
    big_init(&e);
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = NULL;
    if (!int_load(mo, &m) && !int_load(eo, &e)) out = pair_of_dyads(&lo, &hi, log_bounds(&lo, &hi, &m, &e, p));
    big_free(&m);
    big_free(&e);
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

static PyObject *py_expm1_bounds(PyObject *self, PyObject *args) {
    PyObject *xo;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "OL", &xo, &p)) return NULL;
    dyad x, lo, hi;
    dyad_init(&x);
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = NULL;
    int loaded = dyad_load(xo, &x);
    if (loaded > 0 || (!loaded && (!x.m.n || top_bit(&x) >= 62 || p < 3))) {
        PyErr_SetString(PyExc_ValueError, "expm1_bounds: a nonzero dyadic below 2**62 in magnitude, at 3 bits or more");
    } else if (!loaded) {
        out = pair_of_dyads(&lo, &hi, expm1_bounds(&lo, &hi, &x, p));
    }
    dyad_free(&x);
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

static PyObject *py_pi(PyObject *self, PyObject *args) {
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "L", &p)) return NULL;
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = pair_of_dyads(&lo, &hi, pi_bounds(&lo, &hi, p));
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

static PyObject *py_cos_sin(PyObject *self, PyObject *args) {
    PyObject *xo;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "OL", &xo, &p)) return NULL;
    dyad x, c[2], s[2];
    dyad_init(&x);
    for (int k = 0; k < 2; k++) {
        dyad_init(&c[k]);
        dyad_init(&s[k]);
    }
    PyObject *out = NULL;
    int loaded = dyad_load(xo, &x);
    if (loaded > 0) {
        PyErr_SetString(PyExc_OverflowError, "cos and sin of a dyadic with an exponent beyond 2**61");
    } else if (!loaded) {
        int rc = cos_sin_bounds(c, s, &x, p);
        PyObject *a = pair_of_dyads(&c[0], &c[1], rc), *b = a ? pair_of_dyads(&s[0], &s[1], 0) : NULL;
        out = b ? PyTuple_Pack(2, a, b) : NULL;
        Py_XDECREF(a);
        Py_XDECREF(b);
    }
    dyad_free(&x);
    for (int k = 0; k < 2; k++) {
        dyad_free(&c[k]);
        dyad_free(&s[k]);
    }
    return out;
}

static PyObject *py_cos_sin_range(PyObject *self, PyObject *args) {
    PyObject *loo, *hio;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOL", &loo, &hio, &p)) return NULL;
    dyad lo, hi, c[2], s[2];
    dyad_init(&lo);
    dyad_init(&hi);
    for (int k = 0; k < 2; k++) {
        dyad_init(&c[k]);
        dyad_init(&s[k]);
    }
    PyObject *out = NULL;
    int a = dyad_load(loo, &lo), b = a ? 0 : dyad_load(hio, &hi);
    if (a > 0 || b > 0) {
        PyErr_SetString(PyExc_OverflowError, "cos and sin of a dyadic with an exponent beyond 2**61");
    } else if (!a && !b) {
        int rc = dyad_cmp(&lo, &hi) > 0 ? EXACTREF_DOMAIN : cos_sin_range(c, s, &lo, &hi, p);
        PyObject *x = pair_of_dyads(&c[0], &c[1], rc), *y = x ? pair_of_dyads(&s[0], &s[1], 0) : NULL;
        out = y ? PyTuple_Pack(2, x, y) : NULL;
        Py_XDECREF(x);
        Py_XDECREF(y);
    }
    dyad_free(&lo);
    dyad_free(&hi);
    for (int k = 0; k < 2; k++) {
        dyad_free(&c[k]);
        dyad_free(&s[k]);
    }
    return out;
}

/* atan2(b, a, p), or with six arguments atan2 over the box a_lo .. a_hi, b_lo .. b_hi (b_lo >= 0): (lo, hi). */
static PyObject *py_atan2(PyObject *self, PyObject *args) {
    PyObject *o[4] = {NULL, NULL, NULL, NULL};
    long long p;
    int box;
    (void)self;
    if (PyTuple_Size(args) == 3) {
        box = 0;
        if (!PyArg_ParseTuple(args, "OOL", &o[0], &o[1], &p)) return NULL;
    } else {
        box = 1;
        if (!PyArg_ParseTuple(args, "OOOOL", &o[0], &o[1], &o[2], &o[3], &p)) return NULL;
    }
    dyad x[4], lo, hi;
    for (int k = 0; k < 4; k++) dyad_init(&x[k]);
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = NULL;
    int bad = 0;
    for (int k = 0; !bad && k < (box ? 4 : 2); k++) bad = dyad_load(o[k], &x[k]);
    if (bad > 0) {
        PyErr_SetString(PyExc_OverflowError, "atan2 of a dyadic with an exponent beyond 2**61");
    } else if (!bad) {
        int rc;
        if (!box) {
            rc = !dyad_sign(&x[0]) && !dyad_sign(&x[1]) ? EXACTREF_DOMAIN : atan2_bounds(&lo, &hi, &x[0], &x[1], p);
        } else {
            int ok = dyad_cmp(&x[0], &x[1]) <= 0 && dyad_cmp(&x[2], &x[3]) <= 0 && dyad_sign(&x[2]) >= 0 && (dyad_sign(&x[0]) >= 0 || dyad_sign(&x[1]) <= 0);
            rc = ok ? atan2_range(&lo, &hi, &x[0], &x[1], &x[2], &x[3], p) : EXACTREF_DOMAIN;
        }
        out = pair_of_dyads(&lo, &hi, rc);
    }
    for (int k = 0; k < 4; k++) dyad_free(&x[k]);
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

/* An exponent as a 64-bit integer, clamped to [-EXP_CROSS, EXP_CROSS]: a format's encodings and
   roundings need no more, since every format lies within 2**+-EXACT_LIMIT and a significand has
   far fewer than 2**60 bits. -1 with a Python error on failure. */
static int exp_load(PyObject *obj, int64_t *e) {
    int overflow;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (v == -1 && PyErr_Occurred()) return -1;
    if (overflow) v = overflow > 0 ? EXP_CROSS : -EXP_CROSS;
    *e = v > EXP_CROSS ? EXP_CROSS : v < -EXP_CROSS ? -EXP_CROSS : v;
    return 0;
}

/* f = the format of formats.py's layout tuple (exp_bits, man_bits, special, bias, nan_pos,
   nan_neg): bias None for the default, the NaN encodings None unless the definition gives them
   (held in nan). -1 with a Python error on failure. */
static int layout_load(PyObject *layout, floatfmt *f, bigint nan[2]) {
    long long e, m;
    int special;
    PyObject *bias_obj, *pos, *neg;
    if (!PyArg_ParseTuple(layout, "LLiOOO", &e, &m, &special, &bias_obj, &pos, &neg)) return -1;
    int64_t bias = 0;
    if (bias_obj != Py_None) {
        bias = PyLong_AsLongLong(bias_obj);
        if (bias == -1 && PyErr_Occurred()) return -1;
    }
    if (floatfmt_set(f, e, m, special, bias_obj != Py_None ? &bias : NULL, 0)) {
        PyErr_SetString(PyExc_SystemError, "exactref._c: an invalid format layout");
        return -1;
    }
    if (pos != Py_None) {
        if (int_load(pos, &nan[0]) || int_load(neg, &nan[1])) return -1;
        f->nan[0] = &nan[0];
        f->nan[1] = &nan[1];
    }
    return 0;
}

static PyObject *py_float_layout(PyObject *self, PyObject *args) {
    long long e, m;
    int special;
    PyObject *bias_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "LLiO", &e, &m, &special, &bias_obj)) return NULL;
    int64_t bias = 0;
    if (bias_obj != Py_None) {
        int overflow;
        bias = PyLong_AsLongLongAndOverflow(bias_obj, &overflow);
        if (bias == -1 && PyErr_Occurred()) return NULL;
        if (overflow) return PyUnicode_FromString("range");
    }
    floatfmt f;
    int rc = floatfmt_set(&f, e, m, special, bias_obj != Py_None ? &bias : NULL, 1);
    if (rc)
        return PyUnicode_FromString(rc == EXACTREF_FORMAT_BITS ? "bits" : rc == EXACTREF_FORMAT_BYTES ? "bytes" : rc == EXACTREF_FORMAT_SIZE ? "size" : "range");
    bigint sign;
    big_init(&sign);
    if (!(rc = big_set_word(&sign, 1, 0))) rc = big_shl(&sign, &sign, e + m);
    PyObject *sign_obj = rc ? error(rc) : int_store(&sign);
    big_free(&sign);
    if (!sign_obj) return NULL;
    return Py_BuildValue("(LLLLN)", (long long)f.bias, (1 + e + m) / 8, (long long)f.emin, (long long)f.emax, sign_obj);
}

static PyObject *py_float_decode(PyObject *self, PyObject *args) {
    PyObject *layout, *bits_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &layout, &bits_obj)) return NULL;
    floatfmt f;
    bigint nan[2], bits, sig;
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&bits);
    big_init(&sig);
    PyObject *out = NULL;
    if (!layout_load(layout, &f, nan) && !int_load(bits_obj, &bits)) {
        int kind, neg;
        int64_t exp;
        int rc = floatfmt_decode(&kind, &neg, &sig, &exp, &f, &bits);
        PyObject *s = rc ? error(rc) : int_store(&sig);
        if (s) out = Py_BuildValue("(iNNL)", kind, PyBool_FromLong(neg), s, (long long)exp);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&bits);
    big_free(&sig);
    return out;
}

static PyObject *py_float_encode(PyObject *self, PyObject *args) {
    PyObject *layout, *m_obj, *e_obj;
    int kind, neg, rnd, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OipOOii", &layout, &kind, &neg, &m_obj, &e_obj, &rnd, &ovf)) return NULL;
    floatfmt f;
    bigint nan[2], m, bits;
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&m);
    big_init(&bits);
    int64_t e;
    PyObject *out = NULL;
    if (!layout_load(layout, &f, nan) && !int_load(m_obj, &m) && !exp_load(e_obj, &e)) {
        m.neg = 0;
        int rc = floatfmt_encode(&bits, &f, kind, neg, &m, e, rnd, ovf);
        out = rc ? error(rc) : int_store(&bits);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&m);
    big_free(&bits);
    return out;
}

static PyObject *py_float_encode_ratio(PyObject *self, PyObject *args) {
    PyObject *layout, *a_obj, *b_obj;
    int neg, rnd, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OpOOii", &layout, &neg, &a_obj, &b_obj, &rnd, &ovf)) return NULL;
    floatfmt f;
    bigint nan[2], a, b, bits;
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&a);
    big_init(&b);
    big_init(&bits);
    PyObject *out = NULL;
    if (!layout_load(layout, &f, nan) && !int_load(a_obj, &a) && !int_load(b_obj, &b)) {
        int rc = floatfmt_encode_ratio(&bits, &f, neg, &a, &b, rnd, ovf);
        out = rc ? error(rc) : int_store(&bits);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&a);
    big_free(&b);
    big_free(&bits);
    return out;
}

static PyObject *py_float_special(PyObject *self, PyObject *args) {
    PyObject *layout;
    int which, neg;
    (void)self;
    if (!PyArg_ParseTuple(args, "Oip", &layout, &which, &neg)) return NULL;
    floatfmt f;
    bigint nan[2], bits;
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&bits);
    PyObject *out = NULL;
    if (!layout_load(layout, &f, nan)) {
        int rc = floatfmt_special(&bits, &f, which, neg);
        out = rc ? error(rc) : int_store(&bits);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&bits);
    return out;
}

static PyObject *py_float_narrow(PyObject *self, PyObject *args) {
    PyObject *data, *wide_obj, *narrow_obj;
    int big_endian, rnd, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOOii", &data, &big_endian, &wide_obj, &narrow_obj, &rnd, &ovf)) return NULL;
    floatfmt wide, narrow;
    bigint wide_nan[2], narrow_nan[2], bits, sig;
    big_init(&wide_nan[0]);
    big_init(&wide_nan[1]);
    big_init(&narrow_nan[0]);
    big_init(&narrow_nan[1]);
    big_init(&bits);
    big_init(&sig);
    PyObject *out = NULL;
    char *src;
    Py_ssize_t len;
    if (!layout_load(wide_obj, &wide, wide_nan) && !layout_load(narrow_obj, &narrow, narrow_nan) &&
        !PyBytes_AsStringAndSize(data, &src, &len) && (out = PyBytes_FromStringAndSize(NULL, len))) {
        unsigned char *dst = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
        size_t itemsize = (size_t)(1 + wide.exp_bits + wide.man_bits) / 8;
        int rc = 0;
        for (size_t i = 0; !rc && i < (size_t)len / itemsize; i++) {
            int kind, neg;
            int64_t exp;
            if ((rc = bytes_load(&bits, (const unsigned char *)src + i * itemsize, itemsize, big_endian)) ||
                (rc = floatfmt_decode(&kind, &neg, &sig, &exp, &wide, &bits)))
                break;
            /* a finite value is rounded to the narrow format and written back exactly; NaN
               (with its payload) and infinities stay */
            if (kind == VALUE_FINITE &&
                ((rc = floatfmt_encode(&bits, &narrow, kind, neg, &sig, exp, rnd, ovf)) ||
                 (rc = floatfmt_decode(&kind, &neg, &sig, &exp, &narrow, &bits)) ||
                 (rc = floatfmt_encode(&bits, &wide, kind, neg, &sig, exp, ROUND_NEAREST_EVEN, OVERFLOW_IEEE))))
                break;
            bytes_store(dst + i * itemsize, itemsize, &bits);
        }
        if (rc) {
            Py_DECREF(out);
            out = error(rc);
        }
    }
    big_free(&wide_nan[0]);
    big_free(&wide_nan[1]);
    big_free(&narrow_nan[0]);
    big_free(&narrow_nan[1]);
    big_free(&bits);
    big_free(&sig);
    return out;
}

static PyObject *py_int_range(PyObject *self, PyObject *args) {
    long long itemsize;
    int is_signed;
    (void)self;
    if (!PyArg_ParseTuple(args, "Lp", &itemsize, &is_signed)) return NULL;
    if (itemsize > 8) return PyUnicode_FromString("size"); /* parts of at most 64 bits */
    bigint lo, hi;
    big_init(&lo);
    big_init(&hi);
    int rc = intfmt_range(&lo, &hi, itemsize, is_signed);
    PyObject *a = rc ? error(rc) : int_store(&lo), *b = a ? int_store(&hi) : NULL;
    PyObject *out = b ? PyTuple_Pack(2, a, b) : NULL;
    Py_XDECREF(a);
    Py_XDECREF(b);
    big_free(&lo);
    big_free(&hi);
    return out;
}

static PyObject *py_int_decode(PyObject *self, PyObject *args) {
    PyObject *bits_obj;
    long long itemsize;
    int is_signed;
    (void)self;
    if (!PyArg_ParseTuple(args, "OLp", &bits_obj, &itemsize, &is_signed)) return NULL;
    bigint bits, v;
    big_init(&bits);
    big_init(&v);
    PyObject *out = NULL;
    if (!int_load(bits_obj, &bits)) {
        int rc = intfmt_decode(&v, &bits, itemsize, is_signed);
        out = rc ? error(rc) : int_store(&v);
    }
    big_free(&bits);
    big_free(&v);
    return out;
}

static PyObject *py_int_encode(PyObject *self, PyObject *args) {
    PyObject *v_obj;
    long long itemsize;
    int is_signed, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OLpi", &v_obj, &itemsize, &is_signed, &ovf)) return NULL;
    bigint v, bits;
    big_init(&v);
    big_init(&bits);
    PyObject *out = NULL;
    if (!int_load(v_obj, &v)) {
        int fits, rc = intfmt_encode(&bits, &fits, &v, itemsize, is_signed, ovf);
        if (rc) {
            out = error(rc);
        } else if (!fits) {
            Py_INCREF(Py_None);
            out = Py_None;
        } else {
            out = int_store(&bits);
        }
    }
    big_free(&v);
    big_free(&bits);
    return out;
}

static PyObject *py_round_integer(PyObject *self, PyObject *args) {
    PyObject *num_obj, *den_obj;
    int rnd;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOi", &num_obj, &den_obj, &rnd)) return NULL;
    bigint num, den, n;
    big_init(&num);
    big_init(&den);
    big_init(&n);
    PyObject *out = NULL;
    if (!int_load(num_obj, &num) && !int_load(den_obj, &den)) {
        int rc = round_integer(&n, &num, &den, rnd);
        out = rc ? error(rc) : int_store(&n);
    }
    big_free(&num);
    big_free(&den);
    big_free(&n);
    return out;
}

/* x = the pair (m, e), its exponent clamped as exp_load's; -1 with a Python error on failure. */
static int dyad_load_clamped(PyObject *pair, dyad *x) {
    if (!PyTuple_Check(pair) || PyTuple_Size(pair) != 2) {
        PyErr_SetString(PyExc_TypeError, "a dyadic is a pair (m, e)");
        return -1;
    }
    if (exp_load(PyTuple_GetItem(pair, 1), &x->e)) return -1;
    int rc = int_load(PyTuple_GetItem(pair, 0), &x->m);
    if (!x->m.n) x->e = 0; /* a zero is 0 2**0 */
    return rc;
}

/* The entry as the pair (flag, midpoint bytes). */
static PyObject *entry_store(const entry *x) {
    PyObject *mid = PyBytes_FromStringAndSize((const char *)x->mid, ENTRY_WIDTH);
    if (!mid) return NULL;
    PyObject *out = Py_BuildValue("(iN)", x->flag, mid);
    return out;
}

/* x = the entry of (flag, midpoint bytes); -1 with a Python error on failure. */
static int entry_load(PyObject *flag_obj, PyObject *mid_obj, entry *x) {
    long flag = PyLong_AsLong(flag_obj);
    if (flag == -1 && PyErr_Occurred()) return -1;
    char *s;
    Py_ssize_t len;
    if (PyBytes_AsStringAndSize(mid_obj, &s, &len)) return -1;
    if (len != ENTRY_WIDTH) {
        PyErr_SetString(PyExc_ValueError, "an entry's midpoint is 24 bytes");
        return -1;
    }
    x->flag = (unsigned char)flag;
    memcpy(x->mid, s, ENTRY_WIDTH);
    return 0;
}

static PyObject *py_exact_entry(PyObject *self, PyObject *args) {
    PyObject *m_obj, *e_obj;
    int kind, neg;
    (void)self;
    if (!PyArg_ParseTuple(args, "ipOO", &kind, &neg, &m_obj, &e_obj)) return NULL;
    bigint m;
    big_init(&m);
    int64_t e;
    entry x;
    PyObject *out = NULL;
    if (!int_load(m_obj, &m) && !exp_load(e_obj, &e)) {
        m.neg = 0;
        int rc = entry_value(&x, kind, neg, &m, e);
        out = rc ? error(rc) : entry_store(&x);
    }
    big_free(&m);
    return out;
}

static PyObject *py_ratio_entry(PyObject *self, PyObject *args) {
    PyObject *num_obj, *den_obj;
    int neg;
    (void)self;
    if (!PyArg_ParseTuple(args, "pOO", &neg, &num_obj, &den_obj)) return NULL;
    bigint num, den;
    big_init(&num);
    big_init(&den);
    entry x;
    PyObject *out = NULL;
    if (!int_load(num_obj, &num) && !int_load(den_obj, &den)) {
        int rc = entry_ratio(&x, neg, &num, &den);
        out = rc ? error(rc) : entry_store(&x);
    }
    big_free(&num);
    big_free(&den);
    return out;
}

static PyObject *py_interval_entry(PyObject *self, PyObject *args) {
    PyObject *lo_obj, *hi_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &lo_obj, &hi_obj)) return NULL;
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    entry x;
    PyObject *out = NULL;
    if (!dyad_load_clamped(lo_obj, &lo) && !dyad_load_clamped(hi_obj, &hi)) {
        int wide, rc = entry_interval(&x, &wide, &lo, &hi);
        if (rc) {
            out = error(rc);
        } else if (wide) {
            Py_INCREF(Py_None);
            out = Py_None;
        } else {
            out = entry_store(&x);
        }
    }
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

static PyObject *py_entry_read(PyObject *self, PyObject *args) {
    PyObject *flag_obj, *mid_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &flag_obj, &mid_obj)) return NULL;
    entry x;
    bigint m, rm;
    big_init(&m);
    big_init(&rm);
    PyObject *out = NULL;
    if (!entry_load(flag_obj, mid_obj, &x)) {
        int kind, neg, out_of_range;
        int64_t e, re;
        int rc = entry_read(&kind, &neg, &m, &e, &rm, &re, &out_of_range, &x);
        PyObject *a = rc ? error(rc) : int_store(&m), *b = a ? int_store(&rm) : NULL;
        if (b) out = Py_BuildValue("(iNNLNLN)", kind, PyBool_FromLong(neg), a, (long long)e, b, (long long)re, PyBool_FromLong(out_of_range));
        else Py_XDECREF(a);
    }
    big_free(&m);
    big_free(&rm);
    return out;
}

static PyObject *py_entry_bounds(PyObject *self, PyObject *args) {
    PyObject *flag_obj, *mid_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &flag_obj, &mid_obj)) return NULL;
    entry x;
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = NULL;
    if (!entry_load(flag_obj, mid_obj, &x)) {
        int none, rc = entry_bounds(&lo, &hi, &none, &x);
        if (!rc && none) {
            Py_INCREF(Py_None);
            out = Py_None;
        } else {
            out = pair_of_dyads(&lo, &hi, rc);
        }
    }
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

/* p = the part format of a layout: (itemsize, signed) for an integer format, else a float
   format's layout tuple (layout_load). -1 with a Python error on failure. */
static int partfmt_load(PyObject *layout, partfmt *p, bigint nan[2]) {
    if (PyTuple_Check(layout) && PyTuple_Size(layout) == 2) {
        long long itemsize;
        p->is_int = 1;
        if (!PyArg_ParseTuple(layout, "Lp", &itemsize, &p->is_signed)) return -1;
        p->itemsize = itemsize;
        return 0;
    }
    p->is_int = 0;
    return layout_load(layout, &p->f, nan);
}

static void value_init(value *x) { dyad_init(&x->v); }

static void value_free(value *x) { dyad_free(&x->v); }

/* (tolerance, low, high, flags), or the error of rc. */
static PyObject *bounds_store(const bigint *tol, const bigint *low, const bigint *high, int flags, int rc) {
    if (rc) return error(rc);
    PyObject *a = int_store(tol), *b = a ? int_store(low) : NULL, *c = b ? int_store(high) : NULL;
    PyObject *out = c ? Py_BuildValue("(OOOi)", a, b, c, flags) : NULL;
    Py_XDECREF(a);
    Py_XDECREF(b);
    Py_XDECREF(c);
    return out;
}

static PyObject *py_final_bounds(PyObject *self, PyObject *args) {
    PyObject *layout, *f64_layout, *lo_obj, *hi_obj, *ref_obj;
    int rnd, ovf, possible, flush;
    long long w, compute_emin;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOiipLOOOLi", &layout, &f64_layout, &rnd, &ovf, &flush, &compute_emin, &lo_obj, &hi_obj, &ref_obj, &w, &possible))
        return NULL;
    floatfmt f, f64;
    bigint nan[2], f64_nan[2], ref, tol, low, high;
    dyad lo, hi;
    bigint *bigs[] = {&nan[0], &nan[1], &f64_nan[0], &f64_nan[1], &ref, &tol, &low, &high};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = NULL;
    int bounded = lo_obj != Py_None;
    if (!layout_load(layout, &f, nan) && !layout_load(f64_layout, &f64, f64_nan) && !int_load(ref_obj, &ref) &&
        (!bounded || (!dyad_load_clamped(lo_obj, &lo) && !dyad_load_clamped(hi_obj, &hi)))) {
        int flags, rc = final_bounds(&tol, &low, &high, &flags, &f, &f64, rnd, ovf, flush, compute_emin, bounded ? &lo : NULL, bounded ? &hi : NULL, &ref, w, possible);
        out = bounds_store(&tol, &low, &high, flags, rc);
    }
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

static PyObject *py_int_bounds(PyObject *self, PyObject *args) {
    PyObject *f64_layout, *lo_obj, *hi_obj, *ref_obj;
    long long itemsize;
    int is_signed, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "LpiOOOO", &itemsize, &is_signed, &ovf, &f64_layout, &lo_obj, &hi_obj, &ref_obj)) return NULL;
    floatfmt f64;
    bigint f64_nan[2], lo, hi, ref, tol, low, high;
    bigint *bigs[] = {&f64_nan[0], &f64_nan[1], &lo, &hi, &ref, &tol, &low, &high};
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_init(bigs[i]);
    PyObject *out = NULL;
    if (!layout_load(f64_layout, &f64, f64_nan) && !int_load(lo_obj, &lo) && !int_load(hi_obj, &hi) && !int_load(ref_obj, &ref)) {
        int rc = int_bounds(&tol, &low, &high, &f64, itemsize, is_signed, ovf, &lo, &hi, &ref);
        if (rc) {
            out = error(rc);
        } else {
            PyObject *a = int_store(&tol), *b = a ? int_store(&low) : NULL, *c = b ? int_store(&high) : NULL;
            out = c ? Py_BuildValue("(OOO)", a, b, c) : NULL;
            Py_XDECREF(a);
            Py_XDECREF(b);
            Py_XDECREF(c);
        }
    }
    for (size_t i = 0; i < sizeof bigs / sizeof *bigs; i++) big_free(bigs[i]);
    return out;
}

static PyObject *py_growth_terms(PyObject *self, PyObject *args) {
    PyObject *layout;
    int rnd, flush;
    long long depth, roundings, w;
    (void)self;
    if (!PyArg_ParseTuple(args, "OiLLLp", &layout, &rnd, &depth, &roundings, &w, &flush)) return NULL;
    floatfmt f;
    bigint nan[2];
    dyad gamma, constant, largest;
    big_init(&nan[0]);
    big_init(&nan[1]);
    dyad_init(&gamma);
    dyad_init(&constant);
    dyad_init(&largest);
    PyObject *out = NULL;
    if (!layout_load(layout, &f, nan)) {
        int bounded, rc = growth_terms(&gamma, &constant, &largest, &bounded, &f, rnd, depth, roundings, w, flush);
        if (rc) {
            out = error(rc);
        } else if (!bounded) {
            Py_INCREF(Py_None);
            out = Py_None;
        } else {
            PyObject *a = dyad_store(&gamma, 0), *b = a ? dyad_store(&constant, 0) : NULL, *c = b ? dyad_store(&largest, 0) : NULL;
            out = c ? PyTuple_Pack(3, a, b, c) : NULL;
            Py_XDECREF(a);
            Py_XDECREF(b);
            Py_XDECREF(c);
        }
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    dyad_free(&gamma);
    dyad_free(&constant);
    dyad_free(&largest);
    return out;
}

static PyObject *py_widest(PyObject *self, PyObject *args) {
    PyObject *layout, *center, *f64_layout, *found;
    int center_big, components;
    Py_ssize_t k0 = 0, k1 = -1;
    int hold = 0, meet = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "OSpOOi|nnpp", &layout, &center, &center_big, &f64_layout, &found, &components, &k0, &k1, &hold, &meet)) return NULL;
    Py_ssize_t n = PyList_Size(found);
    if (n < 0) return NULL;
    partfmt p, f64;
    bigint nan[2], f64_nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&f64_nan[0]);
    big_init(&f64_nan[1]);
    /* per result: tolerance, low and high (data, big-endian), and flags */
    bounds_view *views = PyMem_Calloc((size_t)n + 1, sizeof *views);
    PyObject *out = NULL, *tols = NULL, *lows = NULL, *highs = NULL, *flags = NULL;
    char *s;
    Py_ssize_t len;
    if (!views) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &p, nan) || partfmt_load(f64_layout, &f64, f64_nan) || PyBytes_AsStringAndSize(center, &s, &len)) goto done;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PyList_GetItem(found, i), *a, *b, *c, *d;
        if (!item || !PyArg_ParseTuple(item, "SpSpSpS", &a, &views[i].tol_big, &b, &views[i].low_big, &c, &views[i].high_big, &d)) goto done;
        views[i].tol = (const unsigned char *)PyBytes_AsString(a);
        views[i].low = (const unsigned char *)PyBytes_AsString(b);
        views[i].high = (const unsigned char *)PyBytes_AsString(c);
        views[i].flags = (const unsigned char *)PyBytes_AsString(d);
    }
    size_t size = part_size(&p), parts = (size_t)len / size;
    if (k1 < 0) k1 = (Py_ssize_t)parts;
    if (k0 < 0 || k1 < k0 || (size_t)k1 > parts || k0 % components || k1 % components) {
        PyErr_SetString(PyExc_ValueError, "widest: the range");
        goto done;
    }
    size_t count = (size_t)(k1 - k0);
    tols = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(8 * count));
    lows = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * size));
    highs = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * size));
    flags = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count / (size_t)components));
    if (!tols || !lows || !highs || !flags) goto done;
    unsigned char *tol_out = (unsigned char *)PyBytes_AsString(tols), *low_out = (unsigned char *)PyBytes_AsString(lows);
    unsigned char *high_out = (unsigned char *)PyBytes_AsString(highs), *flag_out = (unsigned char *)PyBytes_AsString(flags);
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = widest_run(tol_out, low_out, high_out, flag_out, &p, &f64, (const unsigned char *)s, center_big, views, (size_t)n, components, (size_t)k0, (size_t)k1, hold, meet);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    out = PyTuple_Pack(4, tols, lows, highs, flags);
done:
    Py_XDECREF(tols);
    Py_XDECREF(lows);
    Py_XDECREF(highs);
    Py_XDECREF(flags);
    PyMem_Free(views);
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&f64_nan[0]);
    big_free(&f64_nan[1]);
    return out;
}

/* The parts of arrays as (bytes, big-endian) pairs crossing in calls: the data of each. */
static int data_load(PyObject *obj, const unsigned char **data, Py_ssize_t *len) {
    char *s;
    if (PyBytes_AsStringAndSize(obj, &s, len)) return -1;
    *data = (const unsigned char *)s;
    return 0;
}

/* An earlier result's values and radii for the attention kernels (Results as inputs): per element
   its value and its radius (widened by part_radius) as 128-bit little-endian integers at one
   exponent 2**e0 (signed, unsigned), and whether the radius bounds nothing. e0 is the finest unit of
   the values and radii where every |x| + r is below 2**125 of it; where it is not, the unit is coarser,
   each value is rounded down to it and its radius up, plus one unit where the value moved, so that
   [x' - r', x' + r'] holds [x - r, x + r] and |x'| + r' >= |x| + r. Two passes over the bytes
   (operands.c's rpack), the first for e0, so that nothing per element is held but the output; each in
   tiles of RPACK_CHUNK elements on the workers: radius_packed(...) makes the call, radius_packed_next
   gives each pass's tiles, radius_packed_tile runs one, radius_packed_result gives (values, radii, e0,
   unbounded). The second pass fills elements lo .. hi - 1 only, so that a part of the elements (the
   attention tolerance's head groups) has its output alone at the exponent of all of them; given e0 (of
   an earlier call's first pass), the first pass is left out. */
#define RPACK_CAPSULE "exactref._c.rpack"
#define RPACK_CHUNK ((size_t)1 << 18)

typedef struct {
    rpack x;
    size_t count, tiles;     /* the elements and the first pass's tiles (0 when e0 is given) */
    size_t lo, hi, tiles2;   /* the second pass's elements and its tiles */
    int phase;               /* 0 made, 1 the first pass's tiles, 2 the second's, 3 done */
    rpack_part_scan *parts;  /* per tile: its first pass */
    PyObject *keep;          /* the values' and radii's bytes, which the tiles read */
    PyObject *vv, *vr, *unb; /* the outputs, written by the tiles until the result hands them out */
} rpack_box;

static void rpack_box_free(rpack_box *b) {
    free(b->parts);
    Py_XDECREF(b->keep);
    Py_XDECREF(b->vv);
    Py_XDECREF(b->vr);
    Py_XDECREF(b->unb);
    free(b);
}

static void rpack_destroy(PyObject *capsule) {
    rpack_box *b = PyCapsule_GetPointer(capsule, RPACK_CAPSULE);
    if (b) rpack_box_free(b);
}

static PyObject *py_radius_packed(PyObject *self, PyObject *args) {
    PyObject *layout, *values, *radii, *emin_obj, *f64_layout, *e0_obj;
    int values_big, radii_big;
    Py_ssize_t count, lo, hi;
    (void)self;
    if (!PyArg_ParseTuple(args, "OSpOSpnOOnn", &layout, &values, &values_big, &f64_layout, &radii, &radii_big, &count, &emin_obj, &e0_obj, &lo, &hi))
        return NULL;
    if (lo < 0 || hi < lo || hi > count) {
        PyErr_SetString(PyExc_ValueError, "radius_packed: lo and hi outside the elements");
        return NULL;
    }
    rpack_box *b = calloc(1, sizeof *b);
    if (!b) return PyErr_NoMemory();
    rpack_init(&b->x);
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    PyObject *out = NULL;
    const unsigned char *vd, *rd;
    Py_ssize_t vlen, rlen;
    size_t m = count > 0 ? (size_t)count : 0, part = (size_t)(hi - lo);
    b->count = m;
    b->tiles = e0_obj == Py_None ? (m + RPACK_CHUNK - 1) / RPACK_CHUNK : 0;
    b->lo = (size_t)lo;
    b->hi = (size_t)hi;
    b->tiles2 = (part + RPACK_CHUNK - 1) / RPACK_CHUNK;
    b->x.base = b->lo;
    if ((emin_obj != Py_None && exp_load(emin_obj, &b->x.emin)) || (e0_obj != Py_None && exp_load(e0_obj, &b->x.e0)) || partfmt_load(layout, &b->x.p, nan) ||
        partfmt_load(f64_layout, &b->x.f64, nan + 2) || data_load(values, &vd, &vlen) || data_load(radii, &rd, &rlen))
        goto done;
    /* only decoded: their NaN encodings not kept */
    b->x.p.f.nan[0] = b->x.p.f.nan[1] = b->x.f64.f.nan[0] = b->x.f64.f.nan[1] = NULL;
    if (part_size(&b->x.p) > 8 || part_size(&b->x.f64) > 8) {
        PyErr_SetString(PyExc_ValueError, "radius_packed: formats of at most 64 bits");
        goto done;
    }
    b->x.vsize = part_size(&b->x.p);
    b->x.rsize = part_size(&b->x.f64);
    b->x.values = vd;
    b->x.radii = rd;
    b->x.values_big = values_big;
    b->x.radii_big = radii_big;
    b->x.has_emin = emin_obj != Py_None;
    if (b->x.has_emin) b->x.emin = part_flush_emin(&b->x.p, b->x.emin); /* the values' read threshold */
    if (!(b->vv = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(16 * part))) || !(b->vr = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(16 * part))) ||
        !(b->unb = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)part)) || !(b->keep = PyTuple_Pack(2, values, radii)))
        goto done;
    if (!(b->parts = calloc(b->tiles + 1, sizeof *b->parts))) {
        PyErr_NoMemory();
        goto done;
    }
    /* new objects: ours to fill until the result hands them out */
    b->x.ov = (unsigned char *)PyBytes_AsString(b->vv);
    b->x.orad = (unsigned char *)PyBytes_AsString(b->vr);
    b->x.ou = (unsigned char *)PyBytes_AsString(b->unb);
    if ((out = PyCapsule_New(b, RPACK_CAPSULE, rpack_destroy))) b = NULL;
done:
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    if (b) rpack_box_free(b);
    return out;
}

/* radius_packed_next(call): the tiles of the next pass, 0 when done */
static PyObject *py_radius_packed_next(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    rpack_box *b = PyCapsule_GetPointer(capsule, RPACK_CAPSULE);
    if (!b) return NULL;
    if (b->phase == 0) {
        b->phase = 1;
        if (b->tiles) return PyLong_FromSize_t(b->tiles);
    }
    if (b->phase == 1) {
        if (b->tiles) rpack_fold(&b->x, b->parts, b->tiles); /* else e0 was given */
        b->phase = 2;
        if (b->tiles2) return PyLong_FromSize_t(b->tiles2);
    }
    b->phase = 3;
    return PyLong_FromLong(0);
}

/* radius_packed_tile(call, t): runs tile t of the current pass */
static PyObject *py_radius_packed_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    rpack_box *b = PyCapsule_GetPointer(capsule, RPACK_CAPSULE);
    if (!b) return NULL;
    int first = b->phase == 1;
    if ((b->phase != 1 && b->phase != 2) || t < 0 || (size_t)t >= (first ? b->tiles : b->tiles2)) {
        PyErr_SetString(PyExc_ValueError, "radius_packed_tile: no such tile");
        return NULL;
    }
    size_t start = first ? 0 : b->lo, end = first ? b->count : b->hi;
    size_t i0 = start + (size_t)t * RPACK_CHUNK, i1 = end - i0 > RPACK_CHUNK ? i0 + RPACK_CHUNK : end;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = first ? rpack_scan(&b->parts[t], &b->x, i0, i1) : rpack_fill(&b->x, i0, i1);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* radius_packed_result(call): (values, radii, e0, unbounded) once both passes are done */
static PyObject *py_radius_packed_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    rpack_box *b = PyCapsule_GetPointer(capsule, RPACK_CAPSULE);
    if (!b) return NULL;
    if (b->phase != 3) {
        PyErr_SetString(PyExc_ValueError, "radius_packed_result: the passes are not done");
        return NULL;
    }
    return Py_BuildValue("(OOLO)", b->vv, b->vr, (long long)b->x.e0, b->unb);
}

/* Per part, f(the parts' values, flags) for marks and covers (part_checks_run), over parts [k0, k1) (default all): bytes. */
static PyObject *py_part_checks(PyObject *args, int covers) {
    PyObject *layout, *f64_layout, *a, *lo, *hi_or_tol, *flags;
    int a_big, lo_big, third_big, components;
    Py_ssize_t k0 = 0, k1 = -1;
    if (!PyArg_ParseTuple(args, "OOSpSpSpSi|nn", &layout, &f64_layout, &a, &a_big, &lo, &lo_big, &hi_or_tol, &third_big, &flags, &components, &k0, &k1))
        return NULL;
    partfmt p, f64;
    bigint nan[2], f64_nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&f64_nan[0]);
    big_init(&f64_nan[1]);
    PyObject *out = NULL;
    const unsigned char *ad, *ld, *td, *fd;
    Py_ssize_t alen, llen, tlen, flen;
    if (!partfmt_load(layout, &p, nan) && !partfmt_load(f64_layout, &f64, f64_nan) && !data_load(a, &ad, &alen) && !data_load(lo, &ld, &llen) &&
        !data_load(hi_or_tol, &td, &tlen) && !data_load(flags, &fd, &flen)) {
        if (k1 < 0) k1 = flen * components;
        if (k0 < 0 || k1 < k0 || k1 > flen * components) {
            PyErr_SetString(PyExc_ValueError, "part checks: the range");
        } else if ((out = PyBytes_FromStringAndSize(NULL, k1 - k0))) {
            unsigned char *o = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
            int rc;
            Py_BEGIN_ALLOW_THREADS
            rc = part_checks_run(o, covers, &p, &f64, ad, a_big, ld, lo_big, td, third_big, fd, components, (size_t)k0, (size_t)k1);
            Py_END_ALLOW_THREADS
            if (rc) {
                Py_CLEAR(out);
                error(rc);
            }
        }
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&f64_nan[0]);
    big_free(&f64_nan[1]);
    return out;
}

static PyObject *py_marks(PyObject *self, PyObject *args) {
    (void)self;
    return py_part_checks(args, 0);
}

static PyObject *py_covers(PyObject *self, PyObject *args) {
    (void)self;
    return py_part_checks(args, 1);
}

static PyObject *py_recode(PyObject *self, PyObject *args) {
    PyObject *data, *from_layout, *to_layout;
    int big_endian;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOO", &data, &big_endian, &from_layout, &to_layout)) return NULL;
    partfmt from, to;
    bigint from_nan[2], to_nan[2];
    value x;
    big_init(&from_nan[0]);
    big_init(&from_nan[1]);
    big_init(&to_nan[0]);
    big_init(&to_nan[1]);
    value_init(&x);
    PyObject *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    if (!partfmt_load(from_layout, &from, from_nan) && !partfmt_load(to_layout, &to, to_nan) && !data_load(data, &src, &len)) {
        size_t from_size = part_size(&from);
        size_t to_size = part_size(&to), parts = (size_t)len / from_size;
        if ((out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(parts * to_size)))) {
            unsigned char *dst = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
            int rc = 0;
            for (size_t k = 0; !rc && k < parts; k++)
                if (!(rc = part_read(&x, &from, src, k, big_endian))) rc = part_write(dst, k, &to, &x);
            if (rc) {
                Py_CLEAR(out);
                error(rc);
            }
        }
    }
    big_free(&from_nan[0]);
    big_free(&from_nan[1]);
    big_free(&to_nan[0]);
    big_free(&to_nan[1]);
    value_free(&x);
    return out;
}

/* flush_emin(layout, compute_emin): the exponent of a format's flush threshold under a compute format (operands.c). */
static PyObject *py_flush_emin(PyObject *self, PyObject *args) {
    PyObject *layout, *emin_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &layout, &emin_obj)) return NULL;
    partfmt p;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    int64_t emin = 0;
    PyObject *out = NULL;
    if (!exp_load(emin_obj, &emin) && !partfmt_load(layout, &p, nan)) out = PyLong_FromLongLong((long long)part_flush_emin(&p, emin));
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

/* flush_parts(data, big_endian, layout, emin): the parts with those below 2**emin as zeros of their sign (little-endian). */
static PyObject *py_flush_parts(PyObject *self, PyObject *args) {
    PyObject *data, *layout, *emin_obj;
    int big_endian;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOO", &data, &big_endian, &layout, &emin_obj)) return NULL;
    partfmt p;
    bigint nan[2];
    value x;
    big_init(&nan[0]);
    big_init(&nan[1]);
    value_init(&x);
    PyObject *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    int64_t emin = 0;
    if (!exp_load(emin_obj, &emin) && !partfmt_load(layout, &p, nan) && !data_load(data, &src, &len)) {
        size_t size = part_size(&p), parts = (size_t)len / size;
        if ((out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(parts * size)))) {
            unsigned char *dst = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
            int rc = 0;
            for (size_t k = 0; !rc && k < parts; k++)
                if (!(rc = part_read(&x, &p, src, k, big_endian)) && !(rc = value_flush(&x, !p.is_int, emin))) rc = part_write(dst, k, &p, &x);
            if (rc) {
                Py_CLEAR(out);
                error(rc);
            }
        }
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    value_free(&x);
    return out;
}

/* Whether a C double is binary64 stored as a uint64_t holding its encoding: then memcpy makes a float64 encoding its
   double, the float struct.unpack("<d") reads from it (FloatValue.__float__). */
static int binary64_doubles(void) {
    static const double probe = 9006104071832581.0; /* encoded 0x433FFF0102030405: eight distinct bytes */
    uint64_t w;
    if (sizeof probe != sizeof w) return 0;
    memcpy(&w, &probe, sizeof w);
    return w == UINT64_C(0x433FFF0102030405);
}

/* An array's elements as Python scalars (Array.scalars): bools from bytes (layout None), ints, and floats or complex
   numbers (components 2) by their float64 encodings (part_float64); NotImplemented for floats where a double is not
   binary64 (binary64_doubles), whose elements the per-element codec reads. */
static PyObject *py_scalars(PyObject *self, PyObject *args) {
    PyObject *data, *layout;
    int big_endian, components;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOi", &data, &big_endian, &layout, &components)) return NULL;
    const unsigned char *src;
    Py_ssize_t len;
    if (data_load(data, &src, &len)) return NULL;
    PyObject *out = NULL;
    if (layout == Py_None) {
        if ((out = PyList_New(len)))
            for (Py_ssize_t i = 0; i < len; i++) PyList_SetItem(out, i, PyBool_FromLong(src[i]));
        return out;
    }
    partfmt p, f64;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    int held = 0, rc = 0;
    if (!partfmt_load(layout, &p, nan)) {
        if (!p.is_int) {
            f64.is_int = 0;
            rc = floatfmt_set(&f64.f, 11, 52, SPECIAL_IEEE, NULL, 1);
            if (!rc) rc = format_holds(&held, &f64, &p);
        }
        size_t n = (size_t)len / part_size(&p) / (size_t)components;
        if (rc) {
            error(rc);
        } else if (!p.is_int && !binary64_doubles()) {
            out = Py_NewRef(Py_NotImplemented);
        } else if ((out = PyList_New((Py_ssize_t)n))) {
            for (size_t i = 0; i < n; i++) {
                PyObject *item = NULL;
                if (p.is_int) {
                    int kind, neg;
                    uint64_t sig;
                    int64_t e;
                    element_decode(&kind, &neg, &sig, &e, &p, part_bits(&p, src, i, big_endian));
                    /* a negative value -sig as -(sig - 1) - 1, which stays in range down to -2**63 */
                    item = neg ? PyLong_FromLongLong(-(long long)(sig - 1) - 1) : PyLong_FromUnsignedLongLong(sig);
                } else {
                    uint64_t w[2] = {0, 0};
                    double d[2];
                    for (int c = 0; !rc && c < components; c++)
                        rc = part_float64(&w[c], &p.f, &f64.f, held, part_bits(&p, src, (size_t)components * i + (size_t)c, big_endian));
                    memcpy(d, w, sizeof d);
                    if (!rc) item = components == 2 ? PyComplex_FromDoubles(d[0], d[1]) : PyFloat_FromDouble(d[0]);
                }
                if (!item) {
                    Py_CLEAR(out);
                    if (rc) error(rc);
                    break;
                }
                PyList_SetItem(out, (Py_ssize_t)i, item);
            }
        }
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

/* Whether every element (every) or some element of an array is nonzero by its encoding (Array.all and Array.any):
   elements_nonzero. */
static PyObject *py_nonzero(PyObject *self, PyObject *args) {
    PyObject *data, *layout;
    int big_endian, components, every;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOip", &data, &big_endian, &layout, &components, &every)) return NULL;
    partfmt p;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    PyObject *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    if (!partfmt_load(layout, &p, nan) && !data_load(data, &src, &len))
        out = PyBool_FromLong(elements_nonzero(&p, src, (size_t)len / part_size(&p) / (size_t)components, (size_t)components, big_endian, every));
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

static PyObject *py_holds(PyObject *self, PyObject *args) {
    PyObject *f_obj, *g_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &f_obj, &g_obj)) return NULL;
    partfmt f, g;
    bigint f_nan[2], g_nan[2];
    big_init(&f_nan[0]);
    big_init(&f_nan[1]);
    big_init(&g_nan[0]);
    big_init(&g_nan[1]);
    PyObject *out = NULL;
    if (!partfmt_load(f_obj, &f, f_nan) && !partfmt_load(g_obj, &g, g_nan)) {
        int holds, rc = format_holds(&holds, &f, &g);
        out = rc ? error(rc) : PyBool_FromLong(holds);
    }
    big_free(&f_nan[0]);
    big_free(&f_nan[1]);
    big_free(&g_nan[0]);
    big_free(&g_nan[1]);
    return out;
}

static PyObject *py_binary_holding(PyObject *self, PyObject *args) {
    long long bits, low, high;
    (void)self;
    if (!PyArg_ParseTuple(args, "LLL", &bits, &low, &high)) return NULL;
    int64_t e, m;
    binary_holding(&e, &m, bits, low, high);
    return Py_BuildValue("(LL)", (long long)e, (long long)m);
}

static PyObject *py_radius_parts(PyObject *self, PyObject *args) {
    PyObject *layout, *values, *radii, *emin_obj, *f64_layout, *exact_obj = Py_None;
    int values_big, radii_big;
    Py_ssize_t start, count;
    (void)self;
    if (!PyArg_ParseTuple(args, "OSpOSpnnO|O", &layout, &values, &values_big, &f64_layout, &radii, &radii_big, &start, &count, &emin_obj, &exact_obj))
        return NULL;
    partfmt p, f64;
    bigint nan[2], f64_nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&f64_nan[0]);
    big_init(&f64_nan[1]);
    PyObject *out = NULL;
    const unsigned char *vd, *rd;
    Py_ssize_t vlen, rlen;
    int64_t emin = 0, exact_emin = 0;
    if ((emin_obj == Py_None || !exp_load(emin_obj, &emin)) && (exact_obj == Py_None || !exp_load(exact_obj, &exact_emin)) && !partfmt_load(layout, &p, nan) &&
        !partfmt_load(f64_layout, &f64, f64_nan) && !data_load(values, &vd, &vlen) && !data_load(radii, &rd, &rlen) &&
        (out = PyBytes_FromStringAndSize(NULL, 8 * count))) {
        unsigned char *dst = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = radius_parts_run(dst, &p, vd, values_big, &f64, rd, radii_big, emin_obj != Py_None ? &emin : NULL, exact_obj != Py_None ? &exact_emin : NULL,
                              (size_t)start, (size_t)(start + count));
        Py_END_ALLOW_THREADS
        if (rc) {
            Py_CLEAR(out);
            error(rc);
        }
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&f64_nan[0]);
    big_free(&f64_nan[1]);
    return out;
}

/* conversion_gaps(data, big_endian, int_layout, layout, through_layout, f64_layout): integers' conversion gaps
   (operands.c's conversion_gaps_run) as (radii, flags), float64 bytes and a byte per integer; None when every one is 0. */
static PyObject *py_conversion_gaps(PyObject *self, PyObject *args) {
    PyObject *data, *int_layout, *layout, *through_layout, *f64_layout;
    int big_endian;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOOOO", &data, &big_endian, &int_layout, &layout, &through_layout, &f64_layout)) return NULL;
    partfmt ip, fp, through, f64;
    bigint nan[8];
    for (int i = 0; i < 8; i++) big_init(&nan[i]);
    PyObject *radii = NULL, *flags = NULL, *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    int has_through = through_layout != Py_None;
    if (!partfmt_load(int_layout, &ip, nan) && !partfmt_load(layout, &fp, nan + 2) && (!has_through || !partfmt_load(through_layout, &through, nan + 4)) &&
        !partfmt_load(f64_layout, &f64, nan + 6) && !data_load(data, &src, &len)) {
        size_t n = (size_t)len / part_size(&ip);
        if ((radii = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(8 * n))) && (flags = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n))) {
            /* new objects: still ours to fill */
            unsigned char *rd = (unsigned char *)PyBytes_AsString(radii), *fd = (unsigned char *)PyBytes_AsString(flags);
            int rc, any;
            Py_BEGIN_ALLOW_THREADS
            rc = conversion_gaps_run(rd, fd, &any, &ip, src, big_endian, &fp, has_through ? &through : NULL, &f64, 0, n);
            Py_END_ALLOW_THREADS
            if (rc) {
                error(rc);
            } else {
                out = any ? PyTuple_Pack(2, radii, flags) : Py_NewRef(Py_None);
            }
        }
    }
    Py_XDECREF(radii);
    Py_XDECREF(flags);
    for (int i = 0; i < 8; i++) big_free(&nan[i]);
    return out;
}

static PyObject *py_read_operand(PyObject *self, PyObject *args) {
    PyObject *data, *layout;
    int big_endian;
    Py_ssize_t rows, cols, row_step, col_step;
    long long main_bits;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOnnnnL", &data, &big_endian, &layout, &rows, &cols, &row_step, &col_step, &main_bits)) return NULL;
    partfmt f;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    operand x;
    operand_init(&x);
    PyObject *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    if (!partfmt_load(layout, &f, nan) && !data_load(data, &src, &len)) {
        int rc = read_operand(&x, &f, src, big_endian, (size_t)rows, (size_t)cols, (size_t)row_step, (size_t)col_step, rows ? (size_t)rows : 1, 0,
                              main_bits);
        size_t n = (size_t)rows * (size_t)cols, words = x.slots_hi ? 2 : 1;
        PyObject *slots = rc ? NULL : PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(8 * words * n));
        if (slots) {
            unsigned char *s = (unsigned char *)PyBytes_AsString(slots); /* a new object: still ours to fill */
            for (size_t i = 0; i < n; i++)
                for (size_t w = 0; w < words; w++)
                    for (int k = 0; k < 8; k++) s[8 * (words * i + w) + (size_t)k] = (unsigned char)((w ? x.slots_hi : x.slots)[i] >> (8 * k));
            PyObject *flagged = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(8 * (n / 64 + 1)));
            if (flagged) {
                unsigned char *b = (unsigned char *)PyBytes_AsString(flagged);
                for (size_t i = 0; i < n / 64 + 1; i++)
                    for (int k = 0; k < 8; k++) b[8 * i + (size_t)k] = (unsigned char)(x.flagged[i] >> (8 * k));
                /* the summaries as bytes objects: '#' formats differ across the stable ABI's versions */
                PyObject *summary = PyBytes_FromStringAndSize((const char *)x.summary, (Py_ssize_t)(x.rows * x.blocks));
                PyObject *special = summary ? PyBytes_FromStringAndSize((const char *)x.special_rows, rows) : NULL;
                if (special) {
                    /* "N" takes the references, also on failure */
                    out = Py_BuildValue("(LLNNNNn)", (long long)x.exponent, (long long)x.width, slots, flagged, summary, special,
                                        (Py_ssize_t)x.flagged_count);
                } else {
                    Py_XDECREF(summary);
                    Py_DECREF(flagged);
                    Py_DECREF(slots);
                }
                slots = NULL;
            }
            Py_XDECREF(slots);
        } else if (rc) {
            error(rc);
        }
    }
    operand_free(&x);
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

/* The product kernel's operands (capsules) and calls. */
#define OPERAND_CAPSULE "exactref._c.operand"

static void operand_destroy(PyObject *capsule) {
    operand *x = PyCapsule_GetPointer(capsule, OPERAND_CAPSULE);
    if (x) {
        operand_free(x);
        free(x);
    }
}

static const operand *operand_get(PyObject *capsule) { return PyCapsule_GetPointer(capsule, OPERAND_CAPSULE); }

static PyObject *py_operand(PyObject *self, PyObject *args) {
    PyObject *data, *layout, *given = Py_None;
    int big_endian;
    Py_ssize_t start, rows, cols, row_step, col_step, inner, outer_step, terms;
    int wide, given_flags = 0;
    long long given_top = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOnnnnnnnnp|O", &data, &big_endian, &layout, &start, &rows, &cols, &row_step, &col_step, &inner, &outer_step, &terms,
                          &wide, &given))
        return NULL;
    /* a part of a larger operand: that operand's (top, flagged) from operand_scan, so each slot is read as in the whole */
    if (given != Py_None && !PyArg_ParseTuple(given, "Lp", &given_top, &given_flags)) return NULL;
    partfmt f;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    PyObject *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    if (!partfmt_load(layout, &f, nan) && !data_load(data, &src, &len)) {
        operand *x = malloc(sizeof *x);
        int rc = EXACTREF_NOMEM;
        if (x) {
            size_t itemsize = part_size(&f);
            int64_t bits = product_main_bits((size_t)terms, wide);
            int64_t top = (int64_t)given_top;
            Py_BEGIN_ALLOW_THREADS
            rc = read_operand_given(x, &f, src + (size_t)start * itemsize, big_endian, (size_t)rows, (size_t)cols, (size_t)row_step, (size_t)col_step,
                                    inner > 0 ? (size_t)inner : 1, (size_t)outer_step, bits, given == Py_None ? NULL : &top);
            Py_END_ALLOW_THREADS
            if (!rc && given_flags && !x->flagged_count) x->flagged_count = 1; /* the whole operand flags a slot: its users read flagged_count as that */
        }
        if (rc) {
            free(x);
            error(rc);
        } else if (!(out = PyCapsule_New(x, OPERAND_CAPSULE, operand_destroy))) {
            operand_free(x);
            free(x);
        }
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

/* A read on the workers (_native.operand): operand_rows_top(data, big_endian, layout, start, cols, row_step, col_step, inner,
   outer_step, r0, r1) gives rows r0 .. r1 - 1's (any, top); operand_new(layout, rows, cols, terms, wide, any, top) the operand
   at the main exponent of the largest top; operand_fill(x, data, big_endian, layout, start, row_step, col_step, inner,
   outer_step, r0, r1) reads rows r0 .. r1 - 1 into it, giving their (width, flagged); operand_done(x, width, flagged,
   given_flags) sets the totals. Ranges whose first slot is a multiple of 64 fill at once (operand_fill). */
static PyObject *py_operand_rows_top(PyObject *self, PyObject *args) {
    PyObject *data, *layout;
    int big_endian;
    Py_ssize_t start, cols, row_step, col_step, inner, outer_step, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOnnnnnnnn", &data, &big_endian, &layout, &start, &cols, &row_step, &col_step, &inner, &outer_step, &r0, &r1)) return NULL;
    partfmt f;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    PyObject *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    if (!partfmt_load(layout, &f, nan) && !data_load(data, &src, &len)) {
        int any;
        int64_t top;
        Py_BEGIN_ALLOW_THREADS
        operand_rows_top(&any, &top, &f, src + (size_t)start * part_size(&f), big_endian, (size_t)cols, (size_t)row_step, (size_t)col_step,
                         inner > 0 ? (size_t)inner : 1, (size_t)outer_step, (size_t)r0, (size_t)r1);
        Py_END_ALLOW_THREADS
        out = Py_BuildValue("(NL)", PyBool_FromLong(any), (long long)top);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

static PyObject *py_operand_new(PyObject *self, PyObject *args) {
    PyObject *layout;
    Py_ssize_t rows, cols, terms;
    int wide, any;
    long long top;
    (void)self;
    if (!PyArg_ParseTuple(args, "OnnnppL", &layout, &rows, &cols, &terms, &wide, &any, &top)) return NULL;
    partfmt f;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    PyObject *out = NULL;
    if (!partfmt_load(layout, &f, nan)) {
        operand *x = malloc(sizeof *x);
        int rc = x ? operand_alloc(x, &f, (size_t)rows, (size_t)cols, product_main_bits((size_t)terms, wide), any, (int64_t)top) : EXACTREF_NOMEM;
        if (rc) {
            free(x);
            error(rc);
        } else if (!(out = PyCapsule_New(x, OPERAND_CAPSULE, operand_destroy))) {
            operand_free(x);
            free(x);
        }
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

static PyObject *py_operand_fill(PyObject *self, PyObject *args) {
    PyObject *capsule, *data, *layout;
    int big_endian;
    Py_ssize_t start, row_step, col_step, inner, outer_step, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OSpOnnnnnnn", &capsule, &data, &big_endian, &layout, &start, &row_step, &col_step, &inner, &outer_step, &r0, &r1)) return NULL;
    operand *x = PyCapsule_GetPointer(capsule, OPERAND_CAPSULE);
    if (!x) return NULL;
    if (r0 < 0 || r1 < r0 || (size_t)r1 > x->rows) {
        PyErr_SetString(PyExc_ValueError, "operand_fill: rows outside the operand");
        return NULL;
    }
    partfmt f;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    PyObject *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    if (!partfmt_load(layout, &f, nan) && !data_load(data, &src, &len)) {
        int64_t width;
        size_t flagged;
        Py_BEGIN_ALLOW_THREADS
        operand_fill(x, &f, src + (size_t)start * part_size(&f), big_endian, (size_t)row_step, (size_t)col_step, inner > 0 ? (size_t)inner : 1,
                     (size_t)outer_step, (size_t)r0, (size_t)r1, &width, &flagged);
        Py_END_ALLOW_THREADS
        out = Py_BuildValue("(Ln)", (long long)width, (Py_ssize_t)flagged);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

static PyObject *py_operand_done(PyObject *self, PyObject *args) {
    PyObject *capsule;
    long long width;
    Py_ssize_t flagged;
    int given_flags;
    (void)self;
    if (!PyArg_ParseTuple(args, "OLnp", &capsule, &width, &flagged, &given_flags)) return NULL;
    operand *x = PyCapsule_GetPointer(capsule, OPERAND_CAPSULE);
    if (!x) return NULL;
    x->width = (int64_t)width;
    x->flagged_count = (size_t)flagged;
    if (given_flags && !x->flagged_count) x->flagged_count = 1; /* as py_operand: the whole operand flags a slot */
    return Py_NewRef(Py_None);
}

/* operand_scan(data, big_endian, layout, start, rows, cols, row_step, col_step, inner, outer_step, terms, wide): an operand's
   values without reading it (scan_operand): (top, low, any, nonfinite, the main bits a read for terms takes) */
static PyObject *py_operand_scan(PyObject *self, PyObject *args) {
    PyObject *data, *layout;
    int big_endian, wide;
    Py_ssize_t start, rows, cols, row_step, col_step, inner, outer_step, terms;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOnnnnnnnnp", &data, &big_endian, &layout, &start, &rows, &cols, &row_step, &col_step, &inner, &outer_step, &terms,
                          &wide))
        return NULL;
    partfmt f;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    PyObject *out = NULL;
    const unsigned char *src;
    Py_ssize_t len;
    if (!partfmt_load(layout, &f, nan) && !data_load(data, &src, &len)) {
        int64_t top, low, bits = product_main_bits((size_t)terms, wide);
        int any, nonfinite;
        size_t itemsize = part_size(&f);
        Py_BEGIN_ALLOW_THREADS
        scan_operand(&top, &low, &any, &nonfinite, &f, src + (size_t)start * itemsize, big_endian, (size_t)rows, (size_t)cols, (size_t)row_step,
                     (size_t)col_step, inner > 0 ? (size_t)inner : 1, (size_t)outer_step);
        Py_END_ALLOW_THREADS
        out = Py_BuildValue("(LLNNL)", (long long)top, (long long)low, PyBool_FromLong(any), PyBool_FromLong(nonfinite), (long long)bits);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

/* An operand's batches as a count c (batch t reads the operand's batch t mod c) or bytes of
   native int64 (batch t reads row bases[t] on). */
static int bases_load(const int64_t **bases, size_t *count, PyObject *obj) {
    *bases = NULL;
    *count = 1;
    if (PyLong_Check(obj)) {
        Py_ssize_t c = PyLong_AsSsize_t(obj);
        if (c < 0 && PyErr_Occurred()) return -1;
        *count = c > 0 ? (size_t)c : 1;
        return 0;
    }
    const unsigned char *data;
    Py_ssize_t len;
    if (data_load(obj, &data, &len)) return -1;
    *bases = (const int64_t *)(const void *)data;
    return 0;
}

static int addressing_load(addressing *x, PyObject *a_bases, PyObject *b_bases, Py_ssize_t m, Py_ssize_t n) {
    x->m = (size_t)m;
    x->n = (size_t)n;
    return bases_load(&x->bases[0], &x->counts[0], a_bases) || bases_load(&x->bases[1], &x->counts[1], b_bases) ? -1 : 0;
}

static PyObject *py_operand_parts(PyObject *self, PyObject *args) {
    PyObject *b_obj;
    int coefficients;
    (void)self;
    if (!PyArg_ParseTuple(args, "Op", &b_obj, &coefficients)) return NULL;
    const operand *b = operand_get(b_obj);
    if (!b) return NULL;
    operand *re = malloc(sizeof *re), *im = malloc(sizeof *im);
    int rc = re && im ? operand_parts(re, im, b, coefficients) : EXACTREF_NOMEM;
    if (rc) {
        free(re);
        free(im);
        return error(rc);
    }
    PyObject *x = PyCapsule_New(re, OPERAND_CAPSULE, operand_destroy), *y = x ? PyCapsule_New(im, OPERAND_CAPSULE, operand_destroy) : NULL;
    if (!x) {
        operand_free(re);
        free(re);
    }
    if (!y) {
        operand_free(im);
        free(im);
        Py_XDECREF(x);
        return NULL;
    }
    PyObject *out = Py_BuildValue("(NN)", x, y);
    return out;
}

/* The elements of x and y in turn, each width bytes: x0 y0 x1 y1 ... */
static PyObject *py_interleave(PyObject *self, PyObject *args) {
    PyObject *x_obj, *y_obj;
    Py_ssize_t width;
    (void)self;
    if (!PyArg_ParseTuple(args, "SSn", &x_obj, &y_obj, &width)) return NULL;
    const unsigned char *x, *y;
    Py_ssize_t nx, ny;
    if (data_load(x_obj, &x, &nx) || data_load(y_obj, &y, &ny)) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, nx + ny);
    if (!out) return NULL;
    unsigned char *o = (unsigned char *)PyBytes_AsString(out);
    size_t w = (size_t)width, n = (size_t)nx / w;
    for (size_t i = 0; i < n; i++) {
        memcpy(o + 2 * i * w, x + i * w, w);
        memcpy(o + (2 * i + 1) * w, y + i * w, w);
    }
    return out;
}

/* The width-byte records of data at positions: int64 values (native byte order) in bytes, or with None the range
   start, start + step, .. of count; bytes. A position outside the records raises IndexError. */
static PyObject *py_take_records(PyObject *self, PyObject *args) {
    PyObject *data_obj, *positions;
    Py_ssize_t width, start, step, count;
    (void)self;
    if (!PyArg_ParseTuple(args, "SnOnnn", &data_obj, &width, &positions, &start, &step, &count)) return NULL;
    const unsigned char *d, *p = NULL;
    Py_ssize_t len, plen;
    if (data_load(data_obj, &d, &len) || (positions != Py_None && data_load(positions, &p, &plen))) return NULL;
    if (p) count = plen / 8;
    if (width < 1 || count < 0) {
        PyErr_SetString(PyExc_ValueError, "take_records: the width or count");
        return NULL;
    }
    Py_ssize_t records = len / width;
    PyObject *out = PyBytes_FromStringAndSize(NULL, count * width);
    if (!out) return NULL;
    unsigned char *o = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
    int bad = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < count; i++) {
        int64_t q;
        if (p) {
            memcpy(&q, p + 8 * i, 8);
        } else {
            q = (int64_t)start + (int64_t)step * (int64_t)i;
        }
        if (q < 0 || q >= (int64_t)records) {
            bad = 1;
            break;
        }
        memcpy(o + i * width, d + (size_t)q * (size_t)width, (size_t)width);
    }
    Py_END_ALLOW_THREADS
    if (bad) {
        Py_DECREF(out);
        PyErr_SetString(PyExc_IndexError, "take_records: a position is out of range");
        return NULL;
    }
    return out;
}

/* The width-byte records of data at positions[j] + stride r for r < repeats and each j, r-major: positions int64 values
   (native byte order) in bytes, one pattern of positions repeated at a stride without a list of every position; bytes. A
   position outside the records raises IndexError. */
static PyObject *py_take_tiled(PyObject *self, PyObject *args) {
    PyObject *data_obj, *positions;
    Py_ssize_t width, stride, repeats;
    (void)self;
    if (!PyArg_ParseTuple(args, "SnSnn", &data_obj, &width, &positions, &stride, &repeats)) return NULL;
    const unsigned char *d, *p;
    Py_ssize_t len, plen;
    if (data_load(data_obj, &d, &len) || data_load(positions, &p, &plen)) return NULL;
    Py_ssize_t n = plen / 8;
    if (width < 1 || repeats < 0 || (n && repeats > PY_SSIZE_T_MAX / n / width)) {
        PyErr_SetString(PyExc_ValueError, "take_tiled: the width or repeats");
        return NULL;
    }
    Py_ssize_t records = len / width;
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * repeats * width);
    if (!out) return NULL;
    unsigned char *o = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
    int bad = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t r = 0; r < repeats && !bad; r++) {
        int64_t base = (int64_t)stride * (int64_t)r;
        for (Py_ssize_t j = 0; j < n; j++) {
            int64_t q;
            memcpy(&q, p + 8 * j, 8);
            q += base;
            if (q < 0 || q >= (int64_t)records) {
                bad = 1;
                break;
            }
            memcpy(o + (r * n + j) * width, d + (size_t)q * (size_t)width, (size_t)width);
        }
    }
    Py_END_ALLOW_THREADS
    if (bad) {
        Py_DECREF(out);
        PyErr_SetString(PyExc_IndexError, "take_tiled: a position is out of range");
        return NULL;
    }
    return out;
}

/* Whether the int64 values (native byte order) in bytes are 0, 1, .., n - 1 in some order, each once. */
static PyObject *py_is_permutation(PyObject *self, PyObject *args) {
    PyObject *positions;
    (void)self;
    if (!PyArg_ParseTuple(args, "S", &positions)) return NULL;
    const unsigned char *p;
    Py_ssize_t plen;
    if (data_load(positions, &p, &plen)) return NULL;
    Py_ssize_t n = plen / 8;
    unsigned char *seen = PyMem_Calloc((size_t)n + 1, 1);
    if (!seen) return PyErr_NoMemory();
    int ok = plen % 8 == 0;
    for (Py_ssize_t j = 0; j < n && ok; j++) {
        int64_t q;
        memcpy(&q, p + 8 * j, 8);
        ok = q >= 0 && q < (int64_t)n && !seen[(size_t)q];
        if (ok) seen[(size_t)q] = 1;
    }
    PyMem_Free(seen);
    return PyBool_FromLong(ok);
}

/* inverse_positions(positions): the inverse of a permutation of int64 positions (native byte order): bytes, the slot of
   each position; a list that is not a permutation raises ValueError. */
static PyObject *py_inverse_positions(PyObject *self, PyObject *args) {
    PyObject *positions;
    (void)self;
    if (!PyArg_ParseTuple(args, "S", &positions)) return NULL;
    const unsigned char *p;
    Py_ssize_t plen;
    if (data_load(positions, &p, &plen)) return NULL;
    Py_ssize_t n = plen / 8;
    unsigned char *out = PyMem_Malloc((size_t)plen + 1), *seen = PyMem_Calloc((size_t)n + 1, 1);
    if (!out || !seen) {
        PyMem_Free(out);
        PyMem_Free(seen);
        return PyErr_NoMemory();
    }
    int ok = plen % 8 == 0;
    for (Py_ssize_t j = 0; j < n && ok; j++) {
        int64_t q, slot = (int64_t)j;
        memcpy(&q, p + 8 * j, 8);
        ok = q >= 0 && q < (int64_t)n && !seen[(size_t)q];
        if (ok) {
            seen[(size_t)q] = 1;
            memcpy(out + 8 * q, &slot, 8);
        }
    }
    PyMem_Free(seen);
    PyObject *obj = ok ? PyBytes_FromStringAndSize((const char *)out, plen) : NULL;
    PyMem_Free(out);
    if (!ok) PyErr_SetString(PyExc_ValueError, "inverse_positions: not a permutation");
    return obj;
}

/* start + sum(i[a] * strides[a]) for each index i of sizes, row-major, as int64 values (native byte order): bytes. */
static PyObject *py_strided_positions(PyObject *self, PyObject *args) {
    PyObject *sizes, *strides;
    long long start = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "O!O!|L", &PyTuple_Type, &sizes, &PyTuple_Type, &strides, &start)) return NULL;
    PyObject *out = NULL;
    int64_t *n = NULL, *s = NULL, *i = NULL;
    Py_ssize_t dims = PyTuple_Size(sizes);
    if (PyTuple_Size(strides) != dims) {
        PyErr_SetString(PyExc_ValueError, "strided_positions: sizes and strides differ in length");
        goto done;
    }
    n = PyMem_Calloc((size_t)dims + 1, sizeof *n);
    s = PyMem_Calloc((size_t)dims + 1, sizeof *s);
    i = PyMem_Calloc((size_t)dims + 1, sizeof *i);
    if (!n || !s || !i) {
        PyErr_NoMemory();
        goto done;
    }
    Py_ssize_t total = 1;
    for (Py_ssize_t a = 0; a < dims; a++) {
        n[a] = PyLong_AsLongLong(PyTuple_GetItem(sizes, a));
        s[a] = PyLong_AsLongLong(PyTuple_GetItem(strides, a));
        if (PyErr_Occurred()) goto done;
        if (n[a] < 0) {
            PyErr_SetString(PyExc_ValueError, "strided_positions: a negative size");
            goto done;
        }
        total *= (Py_ssize_t)n[a];
    }
    if (!(out = PyBytes_FromStringAndSize(NULL, total * 8))) goto done;
    unsigned char *o = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
    int64_t q = (int64_t)start;
    for (Py_ssize_t k = 0; k < total; k++) {
        memcpy(o + 8 * k, &q, 8);
        /* the next index, last axis fastest */
        for (Py_ssize_t a = dims - 1; a >= 0; a--) {
            q += s[a];
            if (++i[a] < n[a]) break;
            q -= s[a] * n[a];
            i[a] = 0;
        }
    }
done:
    PyMem_Free(n);
    PyMem_Free(s);
    PyMem_Free(i);
    return out;
}

/* A complex output's flags from its parts': the real part's, and the imaginary part's shifted by
   3 (result.py's IMAG). */
static PyObject *py_pair_flags(PyObject *self, PyObject *args) {
    PyObject *x_obj, *y_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "SS", &x_obj, &y_obj)) return NULL;
    const unsigned char *x, *y;
    Py_ssize_t n, ny;
    if (data_load(x_obj, &x, &n) || data_load(y_obj, &y, &ny)) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, n);
    if (!out) return NULL;
    unsigned char *o = (unsigned char *)PyBytes_AsString(out);
    for (Py_ssize_t i = 0; i < n; i++) o[i] = (unsigned char)(x[i] | y[i] << 3);
    return out;
}

/* A transposing gather copies its last two axes in tiles of GATHER_TILE x GATHER_TILE elements,
   so each source line it reads serves a whole tile row. */
#define GATHER_TILE 16

/* n elements of w bytes, step bytes apart from src, to consecutive places at dst. Each case copies
   a constant size, a load and a store, where a memcpy of a run-time size is a call. */
static void gather_elements(unsigned char *dst, const unsigned char *src, long long step, size_t n, size_t w) {
    switch (w) {
    case 1: for (size_t j = 0; j < n; j++) memcpy(dst + j, src + (long long)j * step, 1); break;
    case 2: for (size_t j = 0; j < n; j++) memcpy(dst + 2 * j, src + (long long)j * step, 2); break;
    case 4: for (size_t j = 0; j < n; j++) memcpy(dst + 4 * j, src + (long long)j * step, 4); break;
    case 8: for (size_t j = 0; j < n; j++) memcpy(dst + 8 * j, src + (long long)j * step, 8); break;
    case 16: for (size_t j = 0; j < n; j++) memcpy(dst + 16 * j, src + (long long)j * step, 16); break;
    default: for (size_t j = 0; j < n; j++) memcpy(dst + w * j, src + (long long)j * step, w); break;
    }
}

/* rows x cols elements of w bytes, row_step and col_step bytes apart from src, to dst in row-major
   order, a tile at a time. */
static void gather_tiles(unsigned char *dst, const unsigned char *src, long long row_step, long long col_step, size_t rows, size_t cols,
                         size_t w) {
    for (size_t i0 = 0; i0 < rows; i0 += GATHER_TILE)
        for (size_t j0 = 0; j0 < cols; j0 += GATHER_TILE) {
            size_t i1 = rows - i0 < GATHER_TILE ? rows : i0 + GATHER_TILE, n = cols - j0 < GATHER_TILE ? cols - j0 : GATHER_TILE;
            for (size_t i = i0; i < i1; i++)
                gather_elements(dst + (i * cols + j0) * w, src + ((long long)i * row_step + (long long)j0 * col_step), col_step, n, w);
        }
}

/* A DLPack tensor's elements in row-major order (_dlpack.py): w-byte elements from the address,
   axes of the given sizes and steps in elements (negative and 0 too). Neighbouring axes merge
   where the outer one steps over the inner one whole, so a contiguous tensor is one memcpy and a
   slice one per row. A strided last axis is copied element by element, in tiles of the last two
   axes when the axis before it steps less. Offsets stay integers; only existing elements'
   addresses are formed. */
static PyObject *py_gather(PyObject *self, PyObject *args) {
    PyObject *address, *shape_obj, *strides_obj;
    Py_ssize_t width;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOn", &address, &shape_obj, &strides_obj, &width)) return NULL;
    const unsigned char *base = PyLong_AsVoidPtr(address);
    Py_ssize_t ndim = PyTuple_Size(shape_obj);
    if (PyErr_Occurred()) return NULL;
    long long *sh = PyMem_Malloc(3 * (size_t)(ndim + 1) * sizeof *sh), *st = sh + ndim + 1, *idx = st + ndim + 1;
    if (!sh) return PyErr_NoMemory();
    size_t w = (size_t)width, total = w;
    Py_ssize_t k = 0;
    for (Py_ssize_t a = 0; a < ndim; a++) {
        long long n = PyLong_AsLongLong(PyTuple_GetItem(shape_obj, a)), s = PyLong_AsLongLong(PyTuple_GetItem(strides_obj, a)) * (long long)w;
        total *= (size_t)n;
        if (n == 1) continue;
        if (k && st[k - 1] == n * s) {
            sh[k - 1] *= n;
            st[k - 1] = s;
        } else {
            sh[k] = n;
            st[k++] = s;
        }
    }
    if (!k) {
        sh[0] = 1;
        st[0] = (long long)w;
        k = 1;
    }
    PyObject *out = PyErr_Occurred() ? NULL : PyBytes_FromStringAndSize(NULL, (Py_ssize_t)total);
    if (out && total) {
        unsigned char *dst = (unsigned char *)PyBytes_AsString(out); /* a new object: still ours to fill */
        int contiguous = st[k - 1] == (long long)w, tiled = !contiguous && k >= 2 && llabs(st[k - 2]) < llabs(st[k - 1]);
        Py_ssize_t outer = k - 1 - tiled; /* the axes walked here; each step copies the rest */
        size_t chunk = (size_t)sh[k - 1] * (tiled ? (size_t)sh[k - 2] : 1) * w;
        long long off = 0;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t a = 0; a < outer; a++) idx[a] = 0;
        for (size_t done = 0; done < total; done += chunk, dst += chunk) {
            if (contiguous) memcpy(dst, base + off, chunk);
            else if (tiled) gather_tiles(dst, base + off, st[k - 2], st[k - 1], (size_t)sh[k - 2], (size_t)sh[k - 1], w);
            else gather_elements(dst, base + off, st[k - 1], (size_t)sh[k - 1], w);
            for (Py_ssize_t a = outer - 1; a >= 0; a--) { /* the next outer index, the last axis fastest */
                off += st[a];
                if (++idx[a] < sh[a]) break;
                off -= st[a] * sh[a];
                idx[a] = 0;
            }
        }
        Py_END_ALLOW_THREADS
    }
    PyMem_Free(sh);
    return out;
}

/* DLPack's structures, as DLPack 1.3's dlpack.h lays them out, for reading a producer's capsule
   (_dlpack.py): dlpack_open takes the tensor, gather copies it and dlpack_close hands it back. */
typedef struct {
    int32_t device_type, device_id;
} dl_device;

typedef struct {
    uint8_t code, bits;
    uint16_t lanes;
} dl_dtype;

typedef struct {
    void *data;
    dl_device device;
    int32_t ndim;
    dl_dtype dtype;
    int64_t *shape, *strides; /* strides in elements, NULL for row-major */
    uint64_t byte_offset;
} dl_tensor;

typedef struct dl_managed {
    dl_tensor tensor;
    void *manager_ctx;
    void (*deleter)(struct dl_managed *self);
} dl_managed;

typedef struct dl_managed_versioned {
    struct {
        uint32_t major, minor;
    } version;
    void *manager_ctx;
    void (*deleter)(struct dl_managed_versioned *self);
    uint64_t flags;
    dl_tensor tensor;
} dl_managed_versioned;

/* A taken tensor, held by an owner capsule until dlpack_close (or the owner's end) calls its deleter. */
typedef struct {
    void *managed; /* NULL once handed back */
    int versioned;
} dl_owner;

static void dl_release(dl_owner *o) {
    if (o->versioned) {
        dl_managed_versioned *x = o->managed;
        if (x && x->deleter) x->deleter(x);
    } else {
        dl_managed *x = o->managed;
        if (x && x->deleter) x->deleter(x);
    }
    o->managed = NULL;
}

static void dl_owner_end(PyObject *owner) {
    dl_owner *o = PyCapsule_GetPointer(owner, "exactref.dlpack");
    if (!o) return;
    dl_release(o);
    PyMem_Free(o);
}

/* An unused DLPack capsule's tensor, taken (the capsule renamed "used_...", so it no longer frees
   it): (owner, (major version or None for a legacy capsule, dtype code, bits, lanes, shape,
   strides or None, the data's address)); for a major version other than 1, whose layout differs,
   (owner, (major version, None, ...)). */
static PyObject *py_dlpack_open(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    int versioned = PyCapsule_IsValid(capsule, "dltensor_versioned");
    if (!versioned && !PyCapsule_IsValid(capsule, "dltensor")) {
        PyErr_SetString(PyExc_ValueError, "__dlpack__ did not return an unused DLPack capsule");
        return NULL;
    }
    void *managed = PyCapsule_GetPointer(capsule, versioned ? "dltensor_versioned" : "dltensor");
    if (!managed) return NULL;
    dl_owner *o = PyMem_Malloc(sizeof *o);
    if (!o) return PyErr_NoMemory();
    o->managed = NULL;
    o->versioned = versioned;
    PyObject *owner = PyCapsule_New(o, "exactref.dlpack", dl_owner_end);
    if (!owner) {
        PyMem_Free(o);
        return NULL;
    }
    if (PyCapsule_SetName(capsule, versioned ? "used_dltensor_versioned" : "used_dltensor")) {
        Py_DECREF(owner);
        PyErr_SetString(PyExc_RuntimeError, "could not take ownership of the DLPack capsule");
        return NULL;
    }
    o->managed = managed;
    if (versioned && ((dl_managed_versioned *)managed)->version.major != 1) {
        /* another major version's layout: no field but the version and the deleter may be read */
        PyObject *out = Py_BuildValue("(O(NOOOOOO))", owner, PyLong_FromUnsignedLong(((dl_managed_versioned *)managed)->version.major), Py_None, Py_None,
                                      Py_None, Py_None, Py_None, Py_None);
        Py_DECREF(owner); /* where out failed, this hands the tensor back */
        return out;
    }
    const dl_tensor *t = versioned ? &((dl_managed_versioned *)managed)->tensor : &((dl_managed *)managed)->tensor;
    PyObject *major = versioned ? PyLong_FromUnsignedLong(((dl_managed_versioned *)managed)->version.major) : Py_None;
    if (!versioned) Py_INCREF(major);
    PyObject *dims[2] = {PyTuple_New(t->ndim), t->strides ? PyTuple_New(t->ndim) : Py_None}; /* shape, strides */
    if (!t->strides) Py_INCREF(Py_None);
    int ok = major && dims[0] && dims[1];
    for (int32_t a = 0; ok && a < t->ndim; a++) {
        PyObject *n = PyLong_FromLongLong(t->shape[a]);
        ok = n && !PyTuple_SetItem(dims[0], a, n); /* SetItem takes n, also where it fails */
        if (ok && t->strides) {
            PyObject *s = PyLong_FromLongLong(t->strides[a]);
            ok = s && !PyTuple_SetItem(dims[1], a, s);
        }
    }
    void *data = t->data ? (void *)((unsigned char *)t->data + t->byte_offset) : NULL;
    PyObject *out = ok ? Py_BuildValue("(O(OiiiOON))", owner, major, (int)t->dtype.code, (int)t->dtype.bits, (int)t->dtype.lanes, dims[0], dims[1],
                                       PyLong_FromVoidPtr(data))
                       : NULL;
    Py_XDECREF(major);
    Py_XDECREF(dims[0]);
    Py_XDECREF(dims[1]);
    Py_DECREF(owner); /* where out failed, this hands the tensor back */
    return out;
}

static PyObject *py_dlpack_close(PyObject *self, PyObject *args) {
    PyObject *owner;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &owner)) return NULL;
    dl_owner *o = PyCapsule_GetPointer(owner, "exactref.dlpack");
    if (!o) return NULL;
    dl_release(o);
    return Py_NewRef(Py_None);
}

/* The calling thread's floating-point environment (csrc/system.c): fenv_save() as bytes, or None
   where it cannot be saved; fenv_reset() whether it is now the default; fenv_restore(saved). */
static PyObject *py_fenv_save(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)fenv_size());
    if (!out) return NULL;
    if (fenv_save((unsigned char *)PyBytes_AsString(out))) { /* a new object: still ours to fill */
        Py_DECREF(out);
        return Py_NewRef(Py_None);
    }
    return out;
}

static PyObject *py_fenv_reset(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyBool_FromLong(!fenv_reset());
}

static PyObject *py_fenv_restore(PyObject *self, PyObject *args) {
    PyObject *saved;
    (void)self;
    if (!PyArg_ParseTuple(args, "S", &saved)) return NULL;
    return PyBool_FromLong(!fenv_restore((const unsigned char *)PyBytes_AsString(saved)));
}

/* A coefficient: (m, e) for a real one, or ((m, e), (m, e)) its real and imaginary parts. */
static int coefficient_load(PyObject *obj, dyad v[2], int *parts) {
    if (!PyTuple_Check(obj) || PyTuple_Size(obj) != 2) {
        PyErr_SetString(PyExc_TypeError, "a coefficient is (m, e) or ((m, e), (m, e))");
        return -1;
    }
    *parts = PyTuple_Check(PyTuple_GetItem(obj, 0)) ? 2 : 1;
    if (*parts == 1) return dyad_load_clamped(obj, &v[0]);
    return dyad_load_clamped(PyTuple_GetItem(obj, 0), &v[0]) || dyad_load_clamped(PyTuple_GetItem(obj, 1), &v[1]) ? -1 : 0;
}

/* gemm's epilogue: (alpha, beta, c, big_endian, c_layout, c_terms, c_radius, c_marks, f64_layout,
   part), c_terms how a unit beta's c enters the sum (TERMS_*; gemm_c_terms). */
static int epilogue_load(epilogue *x, PyObject *obj) {
    gemm_fold_init(&x->fold);
    dyad_init(&x->alpha);
    dyad_init(&x->beta);
    for (int k = 0; k < 4; k++) big_init(&x->nan[k]);
    x->c = x->c_radius = x->c_marks = NULL;
    x->divisor = 0;
    if (PyLong_Check(obj)) {
        /* a divisor in the epilogue's place: the sums divided by a count */
        x->on = 0;
        x->divisor = PyLong_AsLongLong(obj);
        if (PyErr_Occurred()) return -1;
        if (x->divisor < -1) {
            PyErr_SetString(PyExc_ValueError, "product: the divisor");
            return -1;
        }
        return 0;
    }
    x->on = obj != Py_None;
    if (!x->on) return 0;
    PyObject *alpha, *beta, *c, *layout, *radius, *marks, *f64;
    Py_ssize_t len;
    int unit, parts_a, parts_b, rc;
    dyad va[2], vb[2];
    for (int k = 0; k < 2; k++) {
        dyad_init(&va[k]);
        dyad_init(&vb[k]);
    }
    x->on = 0; /* until the channels are made */
    rc = !PyArg_ParseTuple(obj, "OOOpOiOOOi", &alpha, &beta, &c, &x->c_big, &layout, &unit, &radius, &marks, &f64, &x->part) ||
         coefficient_load(alpha, va, &parts_a) || coefficient_load(beta, vb, &parts_b);
    if (!rc && parts_a != parts_b) {
        PyErr_SetString(PyExc_ValueError, "alpha and beta must both be real or both complex");
        rc = -1;
    }
    if (!rc && (rc = dyad_copy(&x->alpha, &va[0]) || dyad_copy(&x->beta, &vb[0]) || gemm_channels_set(&x->ch, va, vb, parts_a))) error(EXACTREF_NOMEM);
    for (int k = 0; k < 2; k++) {
        dyad_free(&va[k]);
        dyad_free(&vb[k]);
    }
    if (rc) return -1;
    x->on = 1;
    x->c_terms = gemm_c_terms(&x->ch, unit);
    if (partfmt_load(layout, &x->cf, x->nan) || partfmt_load(f64, &x->f64, x->nan + 2) || (c != Py_None && data_load(c, &x->c, &len)) ||
        (radius != Py_None && data_load(radius, &x->c_radius, &len)) || (marks != Py_None && data_load(marks, &x->c_marks, &len)))
        return -1;
    return 0;
}

/* Complex gemm takes B's parts' operands as a pair, everything else one operand. */
static int epilogue_parts_check(const epilogue *x, const operand *const b[2]) {
    if ((x->on && x->ch.parts == 2) == (b[1] != NULL)) return 0;
    PyErr_SetString(PyExc_TypeError, "complex gemm takes B's parts' operands as a pair, everything else one operand");
    return -1;
}

/* B's operands: a capsule, or for complex gemm the pair of its parts' operands. */
static int b_parts_load(const operand *b[2], PyObject *obj) {
    b[1] = NULL;
    if (PyTuple_Check(obj)) {
        if (PyTuple_Size(obj) != 2) {
            PyErr_SetString(PyExc_TypeError, "B's operands are a capsule or a pair of capsules");
            return -1;
        }
        b[0] = operand_get(PyTuple_GetItem(obj, 0));
        b[1] = b[0] ? operand_get(PyTuple_GetItem(obj, 1)) : NULL;
        return b[1] ? 0 : -1;
    }
    b[0] = operand_get(obj);
    return b[0] ? 0 : -1;
}

/* An operand's extent for Lemma T's slack (mma_extent): (may be subnormal, largest (m, e)). */
static PyObject *py_mma_extent(PyObject *self, PyObject *args) {
    PyObject *data_obj, *layout, *f64_layout, *radii_obj;
    int big, radii_big;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOOOp", &data_obj, &big, &layout, &f64_layout, &radii_obj, &radii_big)) return NULL;
    partfmt f, f64;
    bigint nan[4];
    dyad largest;
    const unsigned char *data, *radii = NULL;
    Py_ssize_t len, rlen;
    int sub = 0;
    PyObject *out = NULL;
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    dyad_init(&largest);
    if (!partfmt_load(layout, &f, nan) && !partfmt_load(f64_layout, &f64, nan + 2) && !data_load(data_obj, &data, &len) &&
        (radii_obj == Py_None || !data_load(radii_obj, &radii, &rlen))) {
        int rc = mma_extent(&sub, &largest, &f, data, big, (size_t)len / part_size(&f), &f64, radii, radii_big);
        PyObject *m = rc ? NULL : dyad_store(&largest, 0);
        if (rc)
            error(rc);
        else if (m)
            out = Py_BuildValue("(NN)", PyBool_FromLong(sub), m);
    }
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    dyad_free(&largest);
    return out;
}

/* Lemma T's sigma from two extents (mma_slack): (m, e). */
static PyObject *py_mma_slack(PyObject *self, PyObject *args) {
    long long emin;
    int sub_x, sub_y;
    PyObject *x_obj, *y_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "LpOpO", &emin, &sub_x, &x_obj, &sub_y, &y_obj)) return NULL;
    dyad x, y, sigma;
    dyad_init(&x);
    dyad_init(&y);
    dyad_init(&sigma);
    PyObject *out = NULL;
    if (!dyad_load_clamped(x_obj, &x) && !dyad_load_clamped(y_obj, &y)) {
        int rc = mma_slack(&sigma, emin, sub_x, &x, sub_y, &y);
        out = rc ? error(rc) : dyad_store(&sigma, 0);
    }
    dyad_free(&x);
    dyad_free(&y);
    dyad_free(&sigma);
    return out;
}

static PyObject *py_mma_terms(PyObject *self, PyObject *args) {
    long long N, f, e_f, split, K, extra, steps, w;
    PyObject *reduction, *sigma_obj, *alpha_obj = Py_None;
    (void)self;
    if (!PyArg_ParseTuple(args, "LLLLOOLLLL|O", &N, &f, &e_f, &split, &reduction, &sigma_obj, &K, &extra, &steps, &w, &alpha_obj)) return NULL;
    floatfmt r;
    bigint nan[2];
    dyad sigma, G, H, alpha;
    big_init(&nan[0]);
    big_init(&nan[1]);
    dyad_init(&sigma);
    dyad_init(&G);
    dyad_init(&H);
    dyad_init(&alpha);
    PyObject *out = NULL;
    if ((reduction == Py_None || !layout_load(reduction, &r, nan)) && !dyad_load_clamped(sigma_obj, &sigma) &&
        (alpha_obj == Py_None || !dyad_load_clamped(alpha_obj, &alpha))) {
        int rc = mma_terms(&G, &H, N, f, e_f, split, reduction == Py_None ? NULL : &r, &sigma, K, extra, steps, w);
        if (!rc && alpha_obj != Py_None) rc = mma_alpha(&H, &alpha, w);
        if (rc) {
            error(rc);
        } else {
            PyObject *g = dyad_store(&G, 0), *h = g ? dyad_store(&H, 0) : NULL;
            out = h ? Py_BuildValue("(OO)", g, h) : NULL;
            Py_XDECREF(g);
            Py_XDECREF(h);
        }
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    dyad_free(&sigma);
    dyad_free(&G);
    dyad_free(&H);
    dyad_free(&alpha);
    return out;
}

static PyObject *py_order_depth(PyObject *self, PyObject *args) {
    int kind;
    Py_ssize_t k, b;
    (void)self;
    if (!PyArg_ParseTuple(args, "inn", &kind, &k, &b)) return NULL;
    return PyLong_FromLongLong(product_order_depth(kind, (size_t)k, (size_t)b));
}

static PyObject *py_scan_flagged(PyObject *self, PyObject *args) {
    long long top, low, bits;
    int any, nonfinite;
    (void)self;
    if (!PyArg_ParseTuple(args, "LLppL", &top, &low, &any, &nonfinite, &bits)) return NULL;
    return PyBool_FromLong(scan_flagged(top, low, any, nonfinite, bits));
}

static PyObject *py_product_reference(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *a_bases, *b_bases, *layout, *epi_obj;
    Py_ssize_t m_, n_, o0, o1;
    int rnd, ovf, elementwise;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOnnnnOiipO", &a_obj, &b_obj, &a_bases, &b_bases, &m_, &n_, &o0, &o1, &layout, &rnd, &ovf, &elementwise, &epi_obj))
        return NULL;
    const operand *a = operand_get(a_obj), *bs[2] = {NULL, NULL};
    partfmt pf = {0};
    bigint nan[2];
    addressing where;
    epilogue epi;
    big_init(&nan[0]);
    big_init(&nan[1]);
    int loaded = !epilogue_load(&epi, epi_obj);
    if (!loaded || !a || b_parts_load(bs, b_obj) || epilogue_parts_check(&epi, bs) || partfmt_load(layout, &pf, nan) ||
        addressing_load(&where, a_bases, b_bases, m_, n_)) {
        epilogue_free(&epi);
        big_free(&nan[0]);
        big_free(&nan[1]);
        return NULL;
    }
    size_t count = (size_t)(o1 - o0), itemsize = part_size(&pf);
    PyObject *encodings = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * itemsize));
    PyObject *flags = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)count);
    PyObject *mids = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * ENTRY_WIDTH));
    PyObject *out = NULL;
    if (encodings && flags && mids) {
        unsigned char *enc = (unsigned char *)PyBytes_AsString(encodings), *fl = (unsigned char *)PyBytes_AsString(flags);
        unsigned char *mid = (unsigned char *)PyBytes_AsString(mids);
        int rc;
        size_t bad = 0;
        bigint bad_value;
        big_init(&bad_value);
        Py_BEGIN_ALLOW_THREADS
        rc = product_reference_run(enc, fl, mid, a, bs, &where, &epi, &pf, rnd, ovf, elementwise, (size_t)o0, count, &bad, &bad_value);
        Py_END_ALLOW_THREADS
        if (rc == EXACTREF_INT_OVERFLOW)
            out = Py_BuildValue("(OnN)", Py_None, (Py_ssize_t)bad, int_store(&bad_value));
        else if (rc)
            error(rc);
        else
            out = Py_BuildValue("(OOO)", encodings, flags, mids);
        big_free(&bad_value);
    }
    Py_XDECREF(encodings);
    Py_XDECREF(flags);
    Py_XDECREF(mids);
    epilogue_free(&epi);
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

static int mma_args_load(mma_args *x, PyObject *obj) {
    dyad *all[] = {&x->G, &x->H, &x->top, &x->thresholds[0], &x->thresholds[1], &x->G2, &x->H2};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) dyad_init(all[i]);
    big_init(&x->nan[0]);
    big_init(&x->nan[1]);
    x->on = obj != Py_None;
    x->count = 1;
    x->epilogue = 0;
    if (!x->on) return 0;
    PyObject *G, *H, *reduction, *G2 = Py_None, *H2 = Py_None;
    if (!PyArg_ParseTuple(obj, "OOO|OO", &G, &H, &reduction, &G2, &H2) || dyad_load_clamped(G, &x->G) || dyad_load_clamped(H, &x->H)) return -1;
    if (G2 != Py_None) {
        if (dyad_load_clamped(G2, &x->G2) || dyad_load_clamped(H2, &x->H2)) return -1;
        x->epilogue = 1;
    }
    int rc = floatfmt_set(&x->f32, 8, 23, SPECIAL_IEEE, NULL, 1);
    if (!rc) rc = floatfmt_threshold(&x->thresholds[0], &x->top, &x->f32);
    x->has_infinity = 1;
    if (!rc && reduction != Py_None) {
        if (layout_load(reduction, &x->reduction, x->nan)) return -1;
        rc = floatfmt_threshold(&x->thresholds[1], NULL, &x->reduction);
        x->count = 2;
        x->has_infinity = x->reduction.special == SPECIAL_IEEE;
    }
    if (rc) {
        error(rc);
        return -1;
    }
    return 0;
}

static PyObject *py_product_int_bounds(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *a_bases, *b_bases, *layout, *f64_layout, *refs_obj, *radii_obj, *epi_obj;
    Py_ssize_t m_, n_, o0, o1;
    int ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOnnnnOOiSOO", &a_obj, &b_obj, &a_bases, &b_bases, &m_, &n_, &o0, &o1, &layout, &f64_layout, &ovf, &refs_obj,
                          &radii_obj, &epi_obj))
        return NULL;
    const operand *a = operand_get(a_obj), *b = operand_get(b_obj), *ra = NULL, *rb = NULL;
    if (radii_obj != Py_None) {
        PyObject *x, *y;
        if (!PyArg_ParseTuple(radii_obj, "OO", &x, &y)) return NULL;
        if (x != Py_None && !(ra = operand_get(x))) return NULL;
        if (y != Py_None && !(rb = operand_get(y))) return NULL;
    }
    partfmt pf;
    floatfmt f64;
    bigint nan[4];
    addressing where;
    epilogue epi;
    const unsigned char *refs;
    Py_ssize_t len;
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    int loaded = !epilogue_load(&epi, epi_obj);
    if (!loaded || !a || !b || partfmt_load(layout, &pf, nan) || layout_load(f64_layout, &f64, nan + 2) || data_load(refs_obj, &refs, &len) ||
        addressing_load(&where, a_bases, b_bases, m_, n_)) {
        epilogue_free(&epi);
        for (int k = 0; k < 4; k++) big_free(&nan[k]);
        return NULL;
    }
    size_t count = (size_t)(o1 - o0), itemsize = part_size(&pf);
    PyObject *tols = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(8 * count));
    PyObject *lows = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * itemsize));
    PyObject *highs = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * itemsize));
    PyObject *flags = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)count), *out = NULL;
    if (tols && lows && highs && flags) {
        unsigned char *t = (unsigned char *)PyBytes_AsString(tols), *lo_out = (unsigned char *)PyBytes_AsString(lows);
        unsigned char *hi_out = (unsigned char *)PyBytes_AsString(highs), *fl = (unsigned char *)PyBytes_AsString(flags);
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = product_int_bounds_run(t, lo_out, hi_out, fl, a, b, ra, rb, &where, &epi, &pf, &f64, ovf, refs, (size_t)o0, count);
        Py_END_ALLOW_THREADS
        if (rc)
            error(rc);
        else
            out = Py_BuildValue("(OOOO)", tols, lows, highs, flags);
    }
    Py_XDECREF(tols);
    Py_XDECREF(lows);
    Py_XDECREF(highs);
    Py_XDECREF(flags);
    epilogue_free(&epi);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return out;
}

static PyObject *py_product_normal(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *a_bases, *b_bases, *compute_layout, *layout, *epi_obj;
    Py_ssize_t m_, n_, o0, o1;
    int flush, rnd, ovf, exact_terms;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOnnnnOpOiiOi", &a_obj, &b_obj, &a_bases, &b_bases, &m_, &n_, &o0, &o1, &compute_layout, &flush, &layout, &rnd,
                          &ovf, &epi_obj, &exact_terms))
        return NULL;
    const operand *a = operand_get(a_obj), *bs[2] = {NULL, NULL};
    floatfmt compute, f;
    bigint nan[4];
    addressing where;
    epilogue epi;
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    int loaded = !epilogue_load(&epi, epi_obj);
    if (!loaded || !a || b_parts_load(bs, b_obj) || epilogue_parts_check(&epi, bs) || layout_load(compute_layout, &compute, nan) ||
        layout_load(layout, &f, nan + 2) || addressing_load(&where, a_bases, b_bases, m_, n_)) {
        epilogue_free(&epi);
        for (int k = 0; k < 4; k++) big_free(&nan[k]);
        return NULL;
    }
    size_t count = (size_t)(o1 - o0), itemsize = (size_t)(1 + f.exp_bits + f.man_bits) / 8;
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * itemsize));
    if (out) {
        unsigned char *enc = (unsigned char *)PyBytes_AsString(out);
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = product_normal_run(enc, a, bs, &where, &epi, &compute, flush, exact_terms, &f, rnd, ovf, (size_t)o0, count);
        Py_END_ALLOW_THREADS
        if (rc) {
            Py_CLEAR(out);
            error(rc);
        }
    }
    epilogue_free(&epi);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return out;
}

/* A named algorithm's outputs (MatmulAlgorithm.run, product_algorithm_run) */
static PyObject *py_product_run(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *a_bases, *b_bases, *acc_layout, *layout;
    Py_ssize_t m_, n_, o0, o1, block;
    int acc_rnd, method, fma, rnd, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOnnnnOiinpOii", &a_obj, &b_obj, &a_bases, &b_bases, &m_, &n_, &o0, &o1, &acc_layout, &acc_rnd, &method, &block,
                          &fma, &layout, &rnd, &ovf))
        return NULL;
    const operand *a = operand_get(a_obj), *b = operand_get(b_obj);
    floatfmt acc, f;
    bigint nan[4];
    addressing where;
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    if (!a || !b || layout_load(acc_layout, &acc, nan) || layout_load(layout, &f, nan + 2) || addressing_load(&where, a_bases, b_bases, m_, n_)) {
        for (int k = 0; k < 4; k++) big_free(&nan[k]);
        return NULL;
    }
    size_t count = (size_t)(o1 - o0), itemsize = (size_t)(1 + f.exp_bits + f.man_bits) / 8;
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * itemsize));
    if (out) {
        unsigned char *enc = (unsigned char *)PyBytes_AsString(out);
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = product_algorithm_run(enc, a, b, &where, &acc, acc_rnd, method, block > 0 ? (size_t)block : 1, fma, &f, rnd, ovf, (size_t)o0, count);
        Py_END_ALLOW_THREADS
        if (rc) {
            Py_CLEAR(out);
            error(rc);
        }
    }
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return out;
}

static PyObject *py_product_bounds(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *a_bases, *b_bases, *compute_layout, *layout, *f64_layout, *refs_obj, *row_obj, *col_obj, *epi_obj, *order_obj, *mma_obj;
    PyObject *radii_obj, *reach_obj;
    Py_ssize_t m_, n_, o0, o1;
    int flush, normal, exact_terms, rnd, ovf, few, order_kind = 0;
    long long w, block = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOnnnnOppiOOiiSOOLOOOpOO", &a_obj, &b_obj, &a_bases, &b_bases, &m_, &n_, &o0, &o1, &compute_layout, &flush,
                          &normal, &exact_terms, &layout, &f64_layout, &rnd, &ovf, &refs_obj, &row_obj, &col_obj, &w, &epi_obj, &order_obj, &mma_obj,
                          &few, &radii_obj, &reach_obj))
        return NULL;
    /* a coefficient product's reach (product_reach): A's marks per slot, b"" for none; None for the plain rule */
    const unsigned char *reach_marks = NULL;
    Py_ssize_t reach_len = 0;
    int reach = reach_obj != Py_None;
    if (reach && data_load(reach_obj, &reach_marks, &reach_len)) return NULL;
    if (!reach_len) reach_marks = NULL;
    /* the operands' radii, read as the operands are: (ra, rb), each a capsule or None (rb a pair as B's operands are), or None */
    const operand *ra = NULL, *rbs[2] = {NULL, NULL};
    if (radii_obj != Py_None) {
        PyObject *x, *y;
        if (!PyArg_ParseTuple(radii_obj, "OO", &x, &y)) return NULL;
        if (x != Py_None && !(ra = operand_get(x))) return NULL;
        if (y != Py_None && b_parts_load(rbs, y)) return NULL;
    }
    /* a named order: (kind, block), kind 1 sequential, 2 pairwise, 3 blocked (block its block size), 4 exact accumulation, 5 the
       16-slot algorithm (block its accumulator's rounding); or (6, depth, nodes), a given tree, nodes its nodes' (lo, hi) pairs
       as little-endian 8-byte integers (product_order_given) */
    PyObject *nodes_obj = NULL;
    const unsigned char *nodes = NULL;
    Py_ssize_t nodes_len = 0;
    if (order_obj != Py_None && !PyArg_ParseTuple(order_obj, "iL|O", &order_kind, &block, &nodes_obj)) return NULL;
    if (order_kind == 6) {
        if (!nodes_obj || data_load(nodes_obj, &nodes, &nodes_len)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "a given tree takes its nodes");
            return NULL;
        }
        if (nodes_len % 16 || block < 0) {
            PyErr_SetString(PyExc_ValueError, "a given tree's nodes are pairs of 8-byte integers, and its depth is not negative");
            return NULL;
        }
    }
    const operand *a = operand_get(a_obj), *bs[2] = {NULL, NULL};
    floatfmt compute, f, f64;
    bigint nan[6];
    addressing where;
    epilogue epi;
    mma_args mma;
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *refs, *row_marks = NULL, *col_marks = NULL;
    Py_ssize_t len;
    PyObject *out = NULL;
    int loaded = !epilogue_load(&epi, epi_obj);
    loaded = !mma_args_load(&mma, mma_obj) && loaded;
    if (!loaded || !a || b_parts_load(bs, b_obj) || epilogue_parts_check(&epi, bs) || layout_load(compute_layout, &compute, nan) ||
        layout_load(layout, &f, nan + 2) || layout_load(f64_layout, &f64, nan + 4) || data_load(refs_obj, &refs, &len) || (row_obj != Py_None && data_load(row_obj, &row_marks, &len)) ||
        (col_obj != Py_None && data_load(col_obj, &col_marks, &len)) || addressing_load(&where, a_bases, b_bases, m_, n_)) {
        epilogue_free(&epi);
        mma_args_free(&mma);
        for (int k = 0; k < 6; k++) big_free(&nan[k]);
        return NULL;
    }
    size_t count = (size_t)(o1 - o0), itemsize = (size_t)(1 + f.exp_bits + f.man_bits) / 8;
    PyObject *tols = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(8 * count));
    PyObject *lows = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * itemsize));
    PyObject *highs = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * itemsize));
    PyObject *flags = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)count);
    if (tols && lows && highs && flags) {
        unsigned char *t = (unsigned char *)PyBytes_AsString(tols), *lo_out = (unsigned char *)PyBytes_AsString(lows);
        unsigned char *hi_out = (unsigned char *)PyBytes_AsString(highs), *fl = (unsigned char *)PyBytes_AsString(flags);
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = product_bounds_run(t, lo_out, hi_out, fl, a, bs, ra, rbs, &where, &epi, &mma, &compute, &f, &f64, flush, normal, exact_terms, rnd, ovf, few,
                                order_kind, block, nodes, (size_t)nodes_len / 16, w, refs, row_marks, col_marks, reach, reach_marks, (size_t)o0, count);
        Py_END_ALLOW_THREADS
        if (rc)
            error(rc);
        else
            out = Py_BuildValue("(OOOO)", tols, lows, highs, flags);
    }
    Py_XDECREF(tols);
    Py_XDECREF(lows);
    Py_XDECREF(highs);
    Py_XDECREF(flags);
    epilogue_free(&epi);
    mma_args_free(&mma);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return out;
}

/* The attention forward's reference (attention.c) */
#define ATT_TABLES_CAPSULE "exactref._c.att_tables"

/* The capsule holds two table sets: the scores' and a float mask's (empty without one). */
static void att_tables_destroy(PyObject *capsule) {
    att_tables *t = PyCapsule_GetPointer(capsule, ATT_TABLES_CAPSULE);
    if (t) {
        att_tables_free(&t[0]);
        att_tables_free(&t[1]);
        free(t);
    }
}

/* A float mask's finest unit 2**v (the least lowest set bit of its finite nonzero values) and the
   digits its tables need: distances below 133 (beyond, a weight is below 2**-191) and below the
   span of its finite values, in units of 2**v. *digits > 8 where they would not fit the kernel's
   words. */
static int mask_digits(int64_t *v, int *digits, const att_call *a, size_t count) {
    int any = 0, rc = 0;
    dyad lo, hi, x;
    dyad_init(&lo);
    dyad_init(&hi);
    dyad_init(&x);
    *v = 0;
    *digits = 0;
    for (size_t at = 0; !rc && at < count; at++) {
        int kind, neg;
        uint64_t sig;
        int64_t e;
        att_mask_read(&kind, &neg, &sig, &e, a, at);
        if (kind != VALUE_FINITE) continue;
        if ((rc = big_set_word(&x.m, sig, neg && sig))) break;
        x.e = e;
        if (sig) {
            int64_t low = e;
            for (uint64_t t = sig; !(t & 1); t >>= 1) low++;
            if (!any || low < *v) *v = low;
        }
        if (!any || dyad_cmp(&x, &lo) < 0) rc = dyad_copy(&lo, &x);
        if (!rc && (!any || dyad_cmp(&x, &hi) > 0)) rc = dyad_copy(&hi, &x);
        any = 1;
    }
    if (!rc && any) {
        /* the span, capped at 133: bits of span / 2**v */
        dyad cap;
        dyad_init(&cap);
        if (lo.m.n) lo.m.neg = !lo.m.neg;
        if (!(rc = dyad_add_exact(&x, &hi, &lo)) && !(rc = dyad_set_si(&cap, 133, 0)) && dyad_cmp(&x, &cap) > 0) rc = dyad_copy(&x, &cap);
        if (!rc && x.m.n) {
            int64_t bits = x.e + big_bits(&x.m) - *v; /* none at or below 0: every distance is below one unit, so 0 */
            *digits = bits > 0 ? (int)((bits + ATT_B - 1) / ATT_B) : 0;
        }
        dyad_free(&cap);
    }
    dyad_free(&lo);
    dyad_free(&hi);
    dyad_free(&x);
    return rc;
}

/* sigma as None (1/sqrt(E)) or (num, den) */
static int sigma_load(PyObject *obj, bigint *num, bigint *den) {
    PyObject *a, *b;
    if (obj == Py_None) return 0;
    if (!PyArg_ParseTuple(obj, "OO", &a, &b)) return -1;
    return int_load(a, num) || int_load(b, den) ? -1 : 0;
}

/* A float mask's format and byte order, (layout, big), into the call (None: no float mask). */
static int mask_load(PyObject *obj, att_call *a) {
    PyObject *layout;
    int big;
    if (obj == Py_None) return 0;
    if (!PyArg_ParseTuple(obj, "Op", &layout, &big)) return -1;
    partfmt mf = {0};
    bigint mnan[2];
    big_init(&mnan[0]);
    big_init(&mnan[1]);
    int bad = partfmt_load(layout, &mf, mnan);
    big_free(&mnan[0]);
    big_free(&mnan[1]);
    if (bad) return -1;
    a->mask_float = 1;
    a->mask_fmt = mf.f;
    a->mask_fmt.nan[0] = a->mask_fmt.nan[1] = NULL; /* only decoded: its NaN encodings not kept */
    a->mask_size = part_size(&mf);
    a->mask_big = big;
    return 0;
}

/* Over an operand's rows with a nonzero value, the least lowest set bit and the largest top. */
static int operand_span(const operand *x, int64_t *low, int64_t *top) {
    int any = 0;
    for (size_t r = 0; r < x->rows; r++) {
        if (!x->max_sig[r]) continue;
        if (!any || x->low[r] < *low) *low = x->low[r];
        if (!any || x->top[r] > *top) *top = x->top[r];
        any = 1;
    }
    return any;
}

static PyObject *py_attention_tables(PyObject *self, PyObject *args) {
    PyObject *qo, *ko, *vo, *sig, *mask_obj, *mask_layout;
    Py_ssize_t E;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOnOO", &qo, &ko, &vo, &sig, &E, &mask_obj, &mask_layout)) return NULL;
    int64_t ql = 0, qt = 0, kl = 0, kt = 0, u = 0, bits = 0;
    int spans = 0;
    if (PyTuple_Check(qo)) {
        /* the operands read in parts (operand_scan's statistics): (Q's low, Q's top, K's low, K's top, both have a nonzero
           value, a slot of Q, K or V flagged or two words) */
        long long a0, a1, a2, a3;
        int blocked;
        if (!PyArg_ParseTuple(qo, "LLLLpp", &a0, &a1, &a2, &a3, &spans, &blocked)) return NULL;
        if (blocked) return Py_NewRef(Py_None);
        ql = a0, qt = a1, kl = a2, kt = a3;
    } else {
        const operand *q = operand_get(qo), *k = operand_get(ko), *v = vo == Py_None ? NULL : operand_get(vo); /* v None: the backward's */
        if (!q || !k || (vo != Py_None && !v)) return NULL;
        if (q->flagged_count || k->flagged_count || q->slots_hi || k->slots_hi || (v && (v->flagged_count || v->slots_hi))) return Py_NewRef(Py_None);
        spans = operand_span(q, &ql, &qt) && operand_span(k, &kl, &kt);
    }
    bigint num, den;
    big_init(&num);
    big_init(&den);
    if (sigma_load(sig, &num, &den)) {
        big_free(&num);
        big_free(&den);
        return NULL;
    }
    /* the call's finest score unit 2**u, and the bits of its widest distance:
       |score| < E 2**(top_q + top_k), so a distance is below 2 E 2**(top_q + top_k - u) */
    if (spans) {
        u = ql + kl;
        bits = word_bits((uint64_t)E) + 1 + qt + kt - u;
    }
    /* a float mask's unit and digits */
    int64_t mv = 0;
    int mdigits = 0, mask_rc = 0;
    if (mask_layout != Py_None) {
        att_call m;
        memset(&m, 0, sizeof m);
        const unsigned char *mdata;
        Py_ssize_t mlen;
        if (mask_load(mask_layout, &m) || data_load(mask_obj, &mdata, &mlen)) {
            mask_rc = -1;
        } else {
            m.mask = mdata;
            mask_rc = mask_digits(&mv, &mdigits, &m, (size_t)mlen / m.mask_size);
            if (mask_rc) error(mask_rc);
        }
        if (mask_rc) {
            big_free(&num);
            big_free(&den);
            return NULL;
        }
    }
    PyObject *out = NULL;
    if (bits > 127 || bits > (int64_t)ATT_B * 8 || mdigits > 8) {
        Py_INCREF(Py_None);
        out = Py_None;
    } else {
        int digits = den.n && !num.n ? 0 : (int)((bits + ATT_B - 1) / ATT_B);
        att_tables *t = malloc(2 * sizeof *t);
        int rc = EXACTREF_NOMEM;
        if (t) {
            bigint one;
            big_init(&one);
            att_tables_init(&t[1]);
            Py_BEGIN_ALLOW_THREADS
            rc = att_tables_build(&t[0], &num, &den, (int64_t)E, u, digits);
            /* the mask's tables: exp(-2**v d 2**(B i)), sigma 1 */
            if (!rc && !(rc = big_set_word(&one, 1, 0))) rc = att_tables_build(&t[1], &one, &one, (int64_t)E, mv, mdigits);
            Py_END_ALLOW_THREADS
            big_free(&one);
        }
        if (rc) {
            if (t) {
                att_tables_free(&t[0]);
                att_tables_free(&t[1]);
            }
            free(t);
            error(rc);
        } else {
            PyObject *capsule = PyCapsule_New(t, ATT_TABLES_CAPSULE, att_tables_destroy);
            if (!capsule) {
                att_tables_free(&t[0]);
                att_tables_free(&t[1]);
                free(t);
            } else {
                out = Py_BuildValue("(NLi)", capsule, (long long)u, digits);
            }
        }
    }
    big_free(&num);
    big_free(&den);
    return out;
}

static PyObject *py_attention_reference(PyObject *self, PyObject *args) {
    PyObject *qo, *ko, *vo, *to, *sig, *rows_obj, *mask_obj, *layout, *lse_layout;
    Py_ssize_t E, u, kr0, vr0, S, Ev, p, cap;
    int causal, rnd, ovf, lrnd, lovf;
    (void)self;
    PyObject *mask_layout;
    if (!PyArg_ParseTuple(args, "OOOOOnnOnnnnpOOOiiOiinn", &qo, &ko, &vo, &to, &sig, &E, &u, &rows_obj, &kr0, &vr0, &S, &Ev, &causal, &mask_obj,
                          &mask_layout, &layout, &rnd, &ovf, &lse_layout, &lrnd, &lovf, &p, &cap))
        return NULL;
    att_call a;
    memset(&a, 0, sizeof a);
    a.q = operand_get(qo);
    a.k = operand_get(ko);
    a.v = operand_get(vo);
    a.tables = to == Py_None ? NULL : PyCapsule_GetPointer(to, ATT_TABLES_CAPSULE); /* None: any operand, Lemma X per weight */
    if (!a.q || !a.k || !a.v || (to != Py_None && !a.tables)) return NULL;
    partfmt pf = {0}, lf = {0};
    bigint nan[2], lnan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&nan[i]);
        big_init(&lnan[i]);
    }
    big_init(&a.num);
    big_init(&a.den);
    const unsigned char *rows;
    Py_ssize_t len;
    PyObject *out = NULL, *res[8] = {NULL};
    const unsigned char *mask_data = NULL;
    Py_ssize_t mask_len;
    if (sigma_load(sig, &a.num, &a.den) || partfmt_load(layout, &pf, nan) || partfmt_load(lse_layout, &lf, lnan) || data_load(rows_obj, &rows, &len) ||
        (mask_obj != Py_None && data_load(mask_obj, &mask_data, &mask_len)) || mask_load(mask_layout, &a))
        goto done;
    if (mask_obj != Py_None) a.mask = mask_data;
    a.mtables = a.tables ? a.tables + 1 : NULL;
    a.S = (size_t)S;
    a.Ev = (size_t)Ev;
    a.causal = causal;
    a.sign = !a.den.n ? 1 : !a.num.n ? 0 : a.num.neg ? -1 : 1;
    a.E = E;
    a.u = u;
    a.p = p;
    a.cap = cap;
    a.out = pf.f;
    a.lse = lf.f;
    a.out_size = part_size(&pf);
    a.lse_size = part_size(&lf);
    a.rnd = rnd;
    a.ovf = ovf;
    a.lrnd = lrnd;
    a.lovf = lovf;
    size_t count = (size_t)len / 32, cells = count * a.Ev;
    Py_ssize_t sizes[8] = {(Py_ssize_t)(cells * a.out_size), (Py_ssize_t)cells, (Py_ssize_t)(cells * ENTRY_WIDTH), (Py_ssize_t)cells,
                           (Py_ssize_t)(count * a.lse_size), (Py_ssize_t)count, (Py_ssize_t)(count * ENTRY_WIDTH), (Py_ssize_t)count};
    for (int i = 0; i < 8; i++)
        if (!(res[i] = PyBytes_FromStringAndSize(NULL, sizes[i]))) goto done;
    unsigned char *o[8];
    for (int i = 0; i < 8; i++) o[i] = (unsigned char *)PyBytes_AsString(res[i]);
    memset(o[0], 0, (size_t)sizes[0]);
    memset(o[4], 0, (size_t)sizes[4]);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    att_row w;
    att_row_init(&w);
    entry *x = malloc((a.Ev ? a.Ev : 1) * sizeof *x), lx;
    if (!x) rc = EXACTREF_NOMEM;
    for (size_t r = 0; !rc && r < count; r++) {
        int64_t qr, i, moff, mstep;
        memcpy(&qr, rows + 32 * r, 8);
        memcpy(&i, rows + 32 * r + 8, 8);
        memcpy(&moff, rows + 32 * r + 16, 8);
        memcpy(&mstep, rows + 32 * r + 24, 8);
        memset(x, 0, a.Ev * sizeof *x);
        memset(&lx, 0, sizeof lx);
        rc = att_reference_row(&w, &a, (size_t)qr, (size_t)i, (size_t)moff, (size_t)mstep, (size_t)kr0, (size_t)vr0, o[0] + r * a.Ev * a.out_size, x, o[3] + r * a.Ev,
                               o[4] + r * a.lse_size, &lx, o[7] + r);
        for (size_t c = 0; !rc && c < a.Ev; c++) {
            o[1][r * a.Ev + c] = x[c].flag;
            memcpy(o[2] + (r * a.Ev + c) * ENTRY_WIDTH, x[c].mid, ENTRY_WIDTH);
        }
        o[5][r] = lx.flag;
        memcpy(o[6] + r * ENTRY_WIDTH, lx.mid, ENTRY_WIDTH);
    }
    free(x);
    att_row_free(&w);
    Py_END_ALLOW_THREADS
    if (rc)
        error(rc);
    else
        out = Py_BuildValue("(OOOOOOOO)", res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]);
done:
    for (int i = 0; i < 8; i++) Py_XDECREF(res[i]);
    for (int i = 0; i < 2; i++) {
        big_free(&nan[i]);
        big_free(&lnan[i]);
    }
    big_free(&a.num);
    big_free(&a.den);
    return out;
}

/* The attention forward's tolerance (attention_tol.c) */
#define ATT_TOL_CAPSULE "exactref._c.att_tol"

static void att_tol_destroy(PyObject *capsule) {
    att_tol *t = PyCapsule_GetPointer(capsule, ATT_TOL_CAPSULE);
    if (t) {
        att_tol_free(t);
        free(t);
    }
}

static PyObject *py_attention_tolerance(PyObject *self, PyObject *args) {
    PyObject *qo, *ko, *vo, *vto, *to, *tolo, *sig, *rows_obj, *mask_obj, *layout, *lse_layout, *refs, *lse_refs, *eflags, *emids, *lflags, *lmids;
    PyObject *rqo, *rko, *vvo, *vro, *vunbo, *mrado;
    Py_ssize_t E, u, kr0, vr0, S, Ev;
    int causal, rnd, ovf, lrnd, lovf;
    long long ve;
    (void)self;
    PyObject *mask_layout;
    if (!PyArg_ParseTuple(args, "OOOOOOOnnOnnnnpOOOiiOiiOOOOOOOOOOLOO", &qo, &ko, &vo, &vto, &to, &tolo, &sig, &E, &u, &rows_obj, &kr0, &vr0, &S, &Ev,
                          &causal, &mask_obj, &mask_layout, &layout, &rnd, &ovf, &lse_layout, &lrnd, &lovf, &refs, &lse_refs, &eflags, &emids, &lflags,
                          &lmids, &rqo, &rko, &vvo, &vro, &ve, &vunbo, &mrado))
        return NULL;
    att_call a;
    memset(&a, 0, sizeof a);
    a.mask = NULL;
    a.mask_float = 0;
    /* inputs that are earlier results: their radii */
    if ((rqo != Py_None && !(a.rq = operand_get(rqo))) || (rko != Py_None && !(a.rk = operand_get(rko)))) return NULL;
    Py_ssize_t radii_len;
    if ((vvo != Py_None && (data_load(vvo, &a.vv, &radii_len) || data_load(vro, &a.vr, &radii_len) || data_load(vunbo, &a.vunb, &radii_len))) ||
        (mrado != Py_None && data_load(mrado, &a.mrad, &radii_len)))
        return NULL;
    a.ve = ve;
    a.uncertain = rqo != Py_None || rko != Py_None || vvo != Py_None || mrado != Py_None;
    a.q = operand_get(qo);
    a.k = operand_get(ko);
    a.v = operand_get(vo);
    a.vt = operand_get(vto);
    a.tables = to == Py_None ? NULL : PyCapsule_GetPointer(to, ATT_TABLES_CAPSULE); /* None: Lemma X per weight */
    const att_tol *t = PyCapsule_GetPointer(tolo, ATT_TOL_CAPSULE);
    if (!a.q || !a.k || !a.v || !a.vt || (to != Py_None && !a.tables) || !t) return NULL;
    partfmt pf = {0}, lf = {0};
    bigint nan[2], lnan[2];
    for (int z = 0; z < 2; z++) {
        big_init(&nan[z]);
        big_init(&lnan[z]);
    }
    big_init(&a.num);
    big_init(&a.den);
    const unsigned char *rows, *rf, *lrf, *ef, *em, *lfl, *lm;
    Py_ssize_t len, n1, n2, n3, n4, n5, n6;
    PyObject *out = NULL, *res[9] = {NULL};
    const unsigned char *mask_data = NULL;
    Py_ssize_t mask_len;
    if (sigma_load(sig, &a.num, &a.den) || partfmt_load(layout, &pf, nan) || partfmt_load(lse_layout, &lf, lnan) || data_load(rows_obj, &rows, &len) ||
        data_load(refs, &rf, &n1) || data_load(lse_refs, &lrf, &n2) || data_load(eflags, &ef, &n3) || data_load(emids, &em, &n4) ||
        data_load(lflags, &lfl, &n5) || data_load(lmids, &lm, &n6) || (mask_obj != Py_None && data_load(mask_obj, &mask_data, &mask_len)))
        goto done;
    if (mask_obj != Py_None) a.mask = mask_data;
    if (mask_load(mask_layout, &a)) goto done;
    a.mtables = a.tables ? a.tables + 1 : NULL;
    a.S = (size_t)S;
    a.Ev = (size_t)Ev;
    a.causal = causal;
    a.sign = !a.den.n ? 1 : !a.num.n ? 0 : a.num.neg ? -1 : 1;
    a.E = E;
    a.u = u;
    a.p = t->w;
    a.out = pf.f;
    a.lse = lf.f;
    a.out_size = part_size(&pf);
    a.lse_size = part_size(&lf);
    a.rnd = rnd;
    a.ovf = ovf;
    a.lrnd = lrnd;
    a.lovf = lovf;
    size_t count = (size_t)len / 32, cells = count * a.Ev;
    Py_ssize_t sizes[9] = {(Py_ssize_t)count, (Py_ssize_t)(cells * 8), (Py_ssize_t)(cells * a.out_size), (Py_ssize_t)(cells * a.out_size),
                           (Py_ssize_t)cells, (Py_ssize_t)(count * 8), (Py_ssize_t)(count * a.lse_size), (Py_ssize_t)(count * a.lse_size),
                           (Py_ssize_t)count};
    for (int z = 0; z < 9; z++)
        if (!(res[z] = PyBytes_FromStringAndSize(NULL, sizes[z]))) goto done;
    unsigned char *o[9];
    for (int z = 0; z < 9; z++) o[z] = (unsigned char *)PyBytes_AsString(res[z]);
    for (int z = 1; z < 9; z++) memset(o[z], 0, (size_t)sizes[z]);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    att_row w;
    att_row_init(&w);
    entry *x = malloc((a.Ev ? a.Ev : 1) * sizeof *x), lx;
    if (!x) rc = EXACTREF_NOMEM;
    for (size_t r = 0; !rc && r < count; r++) {
        int64_t qr, i, moff, mstep;
        memcpy(&qr, rows + 32 * r, 8);
        memcpy(&i, rows + 32 * r + 8, 8);
        memcpy(&moff, rows + 32 * r + 16, 8);
        memcpy(&mstep, rows + 32 * r + 24, 8);
        for (size_t c = 0; c < a.Ev; c++) {
            x[c].flag = ef[r * a.Ev + c];
            memcpy(x[c].mid, em + (r * a.Ev + c) * ENTRY_WIDTH, ENTRY_WIDTH);
        }
        lx.flag = lfl[r];
        memcpy(lx.mid, lm + r * ENTRY_WIDTH, ENTRY_WIDTH);
        rc = att_tolerance_row(&w, &a, t, (size_t)qr, (size_t)i, (size_t)moff, (size_t)mstep, (size_t)kr0, (size_t)vr0, x, rf + r * a.Ev * a.out_size, &lx,
                               lrf + r * a.lse_size,
                               o[1] + r * a.Ev * 8, o[2] + r * a.Ev * a.out_size, o[3] + r * a.Ev * a.out_size, o[4] + r * a.Ev, o[5] + r * 8,
                               o[6] + r * a.lse_size, o[7] + r * a.lse_size, o[8] + r, o[0] + r);
    }
    free(x);
    att_row_free(&w);
    Py_END_ALLOW_THREADS
    (void)n1;
    (void)n2;
    (void)n3;
    (void)n4;
    (void)n5;
    (void)n6;
    if (rc)
        error(rc);
    else
        out = Py_BuildValue("(OOOOOOOOO)", res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[8]);
done:
    for (int z = 0; z < 9; z++) Py_XDECREF(res[z]);
    for (int z = 0; z < 2; z++) {
        big_free(&nan[z]);
        big_free(&lnan[z]);
    }
    big_free(&a.num);
    big_free(&a.den);
    return out;
}

/* The step-by-step program (attention_tol.c) */
#define ATT_PROG_CAPSULE "exactref._c.att_prog"

static void att_prog_destroy(PyObject *capsule) {
    att_prog *g = PyCapsule_GetPointer(capsule, ATT_PROG_CAPSULE);
    if (g) {
        att_prog_free(g);
        free(g);
    }
}

/* The forward's settings (attention_tol.c's att_settings) */
#define ATT_SETTINGS_CAPSULE "exactref._c.att_settings"

static void att_settings_destroy(PyObject *capsule) {
    att_settings *s = PyCapsule_GetPointer(capsule, ATT_SETTINGS_CAPSULE);
    if (s) {
        att_settings_free(s);
        free(s);
    }
}

/* a float format from its layout, without its NaN encodings (the constants read none) */
static int fmt_load(PyObject *layout, floatfmt *f) {
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    int bad = layout_load(layout, f, nan);
    f->nan[0] = f->nan[1] = NULL;
    big_free(&nan[0]);
    big_free(&nan[1]);
    return bad;
}

#define MEXP_CAPSULE "exactref.mexp_batch"

static void mexp_destroy(PyObject *capsule) {
    mexp_batch *b = PyCapsule_GetPointer(capsule, MEXP_CAPSULE);
    if (b) {
        mexp_batch_free(b);
        free(b);
    }
}

/* matrix_exp_new(data, layout, big_endian, count, n, parts, L, box): the exponentials of `count`
   matrices n x n (row-major, a complex element's parts in turn) of an array's bytes, at L limbs;
   box (m, e) or None widens every entry part by that radius. A matrix with a non-finite entry has no
   result. */
static PyObject *py_matrix_exp_new(PyObject *self, PyObject *args) {
    PyObject *data, *layout, *box;
    int big_endian, parts, L;
    Py_ssize_t count, n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnniiO", &data, &layout, &big_endian, &count, &n, &parts, &L, &box)) return NULL;
    if (L < 1 || L > MAT_LIMBS_MAX || (parts != 1 && parts != 2) || count < 0 || n < 0) {
        PyErr_SetString(PyExc_ValueError, "matrix_exp_new: limbs, parts or sizes");
        return NULL;
    }
    partfmt f;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    const unsigned char *src;
    Py_ssize_t len;
    mexp_batch *b = calloc(1, sizeof *b);
    value v;
    dyad r;
    dyad_init(&v.v);
    dyad_init(&r);
    PyObject *out = NULL;
    int rc = 0, has_box = box != Py_None;
    if (!b) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || data_load(data, &src, &len) || (has_box && dyad_load(box, &r))) goto done;
    if ((size_t)len < (size_t)count * (size_t)n * (size_t)n * (size_t)parts * part_size(&f)) {
        PyErr_SetString(PyExc_ValueError, "matrix_exp_new: the data");
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    rc = mexp_batch_init(b, (size_t)count, (size_t)n, L, parts);
    for (size_t m = 0; !rc && m < (size_t)count; m++) {
        int finite = 1;
        for (size_t at = 0; !rc && at < (size_t)n * (size_t)n; at++)
            for (int p = 0; !rc && p < parts; p++) {
                if ((rc = part_read(&v, &f, src, (m * (size_t)n * (size_t)n + at) * (size_t)parts + (size_t)p, big_endian))) break;
                if (v.kind != VALUE_FINITE) {
                    finite = 0;
                    continue;
                }
                rc = imat_set(&b->in[m], p, at / (size_t)n, at % (size_t)n, &v.v, has_box && v.v.m.n ? &r : NULL); /* zeros stay exact */
            }
        if (!finite) { /* no result: an empty matrix the batch skips */
            imat_free(&b->in[m]);
            if (!rc) rc = imat_init(&b->in[m], 0, 0, L, parts);
        }
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    if ((out = PyCapsule_New(b, MEXP_CAPSULE, mexp_destroy))) b = NULL;
done:
    if (b) {
        mexp_batch_free(b);
        free(b);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    dyad_free(&v.v);
    dyad_free(&r);
    return out;
}

/* matrix_exp_rational(data, layout, big_endian, n, parts, wanted): for one matrix n x n of an array's bytes (finite
   entries), and the wanted (i, j, part) triples, each one's exact value (num, den) where it is rational, else None
   (matrix_exp.md, Rational parts) */
static PyObject *py_matrix_exp_rational(PyObject *self, PyObject *args) {
    PyObject *data, *layout, *wanted;
    int big_endian, parts;
    Py_ssize_t n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpniO", &data, &layout, &big_endian, &n, &parts, &wanted)) return NULL;
    PyObject *seq = PySequence_Tuple(wanted);
    if (!seq) return NULL;
    Py_ssize_t count = PyTuple_Size(seq);
    partfmt f;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    const unsigned char *src;
    Py_ssize_t len;
    size_t nn = (size_t)n * (size_t)n, total = (size_t)parts * nn;
    dyad *A = calloc(total + 1, sizeof *A);
    size_t *w = malloc((3 * (size_t)count + 1) * sizeof *w);
    int *rational = calloc((size_t)count + 1, sizeof *rational);
    rat *values = calloc((size_t)count + 1, sizeof *values); /* zeroed: freed safely before their init */
    value v;
    dyad_init(&v.v);
    PyObject *out = NULL;
    int rc = 0;
    if (!A || !w || !rational || !values) {
        PyErr_NoMemory();
        goto done;
    }
    for (size_t a = 0; a < total; a++) dyad_init(&A[a]);
    for (Py_ssize_t a = 0; a < count; a++) rat_init(&values[a]);
    if (partfmt_load(layout, &f, nan) || data_load(data, &src, &len)) goto done;
    for (Py_ssize_t a = 0; a < count; a++) {
        Py_ssize_t i, j;
        int part;
        if (!PyArg_ParseTuple(PyTuple_GetItem(seq, a), "nni", &i, &j, &part)) goto done;
        if (i < 0 || j < 0 || i >= n || j >= n || part < 0 || part >= parts) {
            PyErr_SetString(PyExc_IndexError, "matrix_exp_rational");
            goto done;
        }
        w[3 * a] = (size_t)i;
        w[3 * a + 1] = (size_t)j;
        w[3 * a + 2] = (size_t)part;
    }
    for (size_t at = 0; !rc && at < nn; at++)
        for (int p = 0; !rc && p < parts; p++) {
            if ((rc = part_read(&v, &f, src, at * (size_t)parts + (size_t)p, big_endian))) break;
            if (v.kind != VALUE_FINITE) {
                PyErr_SetString(PyExc_ValueError, "matrix_exp_rational: a non-finite entry");
                goto done;
            }
            rc = dyad_copy(&A[(size_t)p * nn + at], &v.v);
        }
    if (!rc) {
        Py_BEGIN_ALLOW_THREADS
        rc = mexp_rational(rational, values, (size_t)n, parts, A, w, (size_t)count);
        Py_END_ALLOW_THREADS
    }
    if (rc) {
        error(rc);
        goto done;
    }
    out = PyList_New(count);
    for (Py_ssize_t a = 0; out && a < count; a++) {
        PyObject *item;
        if (!rational[a]) {
            item = Py_NewRef(Py_None);
        } else {
            PyObject *num = int_store(&values[a].num), *den = num ? int_store(&values[a].den) : NULL;
            item = den ? PyTuple_Pack(2, num, den) : NULL;
            Py_XDECREF(num);
            Py_XDECREF(den);
        }
        if (!item) {
            Py_CLEAR(out);
            break;
        }
        PyList_SetItem(out, a, item);
    }
done:
    Py_DECREF(seq);
    if (A)
        for (size_t a = 0; a < total; a++) dyad_free(&A[a]);
    if (values)
        for (Py_ssize_t a = 0; a < count; a++) rat_free(&values[a]);
    free(A);
    free(w);
    free(rational);
    free(values);
    dyad_free(&v.v);
    big_free(&nan[0]);
    big_free(&nan[1]);
    return out;
}

#define MREF_CAPSULE "exactref.mref"

static void mref_destroy(PyObject *capsule) {
    mref *x = PyCapsule_GetPointer(capsule, MREF_CAPSULE);
    if (x) {
        mref_free(x);
        free(x);
    }
}

/* matrix_exp_reference(a, layout, big_endian, count, n, parts, e, e_big_endian, out_layout, rounding, overflow, start,
   cap): matrix_exp's reference for `count` matrices n x n of an array's bytes (row-major, a complex element's parts in
   turn); with e (bytes of the same layout and shape, or None), the top-right block of exp([[A, E], [0, A]]) */
static PyObject *py_matrix_exp_reference(PyObject *self, PyObject *args) {
    PyObject *a_data, *layout, *e_data, *out_layout;
    int big_endian, e_big, parts, rnd, ovf;
    Py_ssize_t count, n;
    long long start, cap;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnniOpOiiLL", &a_data, &layout, &big_endian, &count, &n, &parts, &e_data, &e_big, &out_layout, &rnd, &ovf, &start,
                          &cap))
        return NULL;
    partfmt f, out;
    bigint nan[2], onan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&onan[0]);
    big_init(&onan[1]);
    const unsigned char *src, *esrc = NULL;
    Py_ssize_t len, elen = 0;
    mref *x = calloc(1, sizeof *x);
    value v;
    dyad_init(&v.v);
    PyObject *out_obj = NULL;
    int rc = 0, block = e_data != Py_None;
    size_t N = (size_t)n, M = block ? 2 * N : N, nn = N * N;
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(out_layout, &out, onan) || data_load(a_data, &src, &len) || (block && data_load(e_data, &esrc, &elen)))
        goto done;
    if ((parts != 1 && parts != 2) || (size_t)len < (size_t)count * nn * (size_t)parts * part_size(&f) ||
        (block && (size_t)elen < (size_t)count * nn * (size_t)parts * part_size(&f))) {
        PyErr_SetString(PyExc_ValueError, "matrix_exp_reference: the data");
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    rc = mref_init(x, (size_t)count, M, parts, 0, N, block ? N : 0, M, &out.f, part_size(&out), rnd, ovf, start, cap);
    for (size_t m = 0; !rc && m < (size_t)count; m++) {
        x->finite[m] = 1;
        for (size_t i = 0; !rc && i < N; i++)
            for (size_t j = 0; !rc && j < N; j++)
                for (int p = 0; !rc && p < parts; p++) {
                    if ((rc = part_read(&v, &f, src, (m * nn + i * N + j) * (size_t)parts + (size_t)p, big_endian))) break;
                    if (v.kind != VALUE_FINITE) {
                        x->finite[m] = 0;
                        continue;
                    }
                    dyad *plane = &x->A[(m * (size_t)parts + (size_t)p) * M * M];
                    if ((rc = dyad_copy(&plane[i * M + j], &v.v))) break;
                    if (block && (rc = dyad_copy(&plane[(i + N) * M + j + N], &v.v))) break;
                    if (!block) continue;
                    if ((rc = part_read(&v, &f, esrc, (m * nn + i * N + j) * (size_t)parts + (size_t)p, e_big))) break;
                    if (v.kind != VALUE_FINITE) {
                        x->finite[m] = 0;
                        continue;
                    }
                    rc = dyad_copy(&plane[i * M + j + N], &v.v);
                }
        if (!rc && block && x->finite[m]) rc = mref_balance(x, m);
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    if ((out_obj = PyCapsule_New(x, MREF_CAPSULE, mref_destroy))) x = NULL;
done:
    if (x) {
        mref_free(x);
        free(x);
    }
    dyad_free(&v.v);
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&onan[0]);
    big_free(&onan[1]);
    return out_obj;
}

/* matrix_exp_reference_next(reference): the tiles of the next phase, 0 when done */
static PyObject *py_matrix_exp_reference_next(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    mref *x = PyCapsule_GetPointer(capsule, MREF_CAPSULE);
    if (!x) return NULL;
    size_t tiles;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = mref_next(x, &tiles);
    Py_END_ALLOW_THREADS
    return rc ? error(rc) : PyLong_FromSize_t(tiles);
}

/* matrix_exp_reference_tile(reference, t): runs tile t of the current phase */
static PyObject *py_matrix_exp_reference_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    mref *x = PyCapsule_GetPointer(capsule, MREF_CAPSULE);
    if (!x) return NULL;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = mref_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* matrix_exp_reference_result(reference): (encodings, entry flags, entry midpoints, statuses) as bytes, per wanted part
   in row-major order */
static PyObject *py_matrix_exp_reference_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    mref *x = PyCapsule_GetPointer(capsule, MREF_CAPSULE);
    if (!x) return NULL;
    size_t slots = x->count * (x->r1 - x->r0) * (x->c1 - x->c0) * (size_t)x->parts;
    PyObject *enc = PyBytes_FromStringAndSize((const char *)x->enc, (Py_ssize_t)(slots * x->size));
    PyObject *flags = enc ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)slots) : NULL;
    PyObject *mids = flags ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(slots * ENTRY_WIDTH)) : NULL;
    PyObject *status = mids ? PyBytes_FromStringAndSize((const char *)x->status, (Py_ssize_t)slots) : NULL;
    if (!status) {
        Py_XDECREF(enc);
        Py_XDECREF(flags);
        Py_XDECREF(mids);
        return NULL;
    }
    unsigned char *fl = (unsigned char *)PyBytes_AsString(flags), *md = (unsigned char *)PyBytes_AsString(mids); /* new objects: ours to fill */
    for (size_t s = 0; s < slots; s++) {
        fl[s] = x->entries[s].flag;
        memcpy(md + s * ENTRY_WIDTH, x->entries[s].mid, ENTRY_WIDTH);
    }
    return Py_BuildValue("(NNNN)", enc, flags, mids, status);
}

#define TREF_CAPSULE "exactref.tref"

static void tref_destroy(PyObject *capsule) {
    tref *x = PyCapsule_GetPointer(capsule, TREF_CAPSULE);
    if (x) {
        tref_free(x);
        free(x);
    }
}

/* triangular_reference(t, t_big, b, b_big, layout, count, n, k, parts, unit, out_layout, rounding, overflow): solve_triangular's
   reference for count lower-triangular systems T x = b (T count x n x n, B count x n x k, row-major, a complex element's parts
   in turn), as a capsule run in phases: triangular_reference_next gives a phase's tile count, triangular_reference_tile
   runs one */
static PyObject *py_triangular_reference(PyObject *self, PyObject *args) {
    PyObject *t_data, *b_data, *layout, *out_layout;
    int t_big, b_big, parts, unit, rnd, ovf;
    Py_ssize_t count, n, k;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpOnnnipOii", &t_data, &t_big, &b_data, &b_big, &layout, &count, &n, &k, &parts, &unit, &out_layout, &rnd, &ovf))
        return NULL;
    partfmt f, out;
    bigint nan[2], onan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    big_init(&onan[0]);
    big_init(&onan[1]);
    const unsigned char *ts, *bs;
    Py_ssize_t tlen, blen;
    PyObject *obj = NULL;
    tref *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(out_layout, &out, onan) || data_load(t_data, &ts, &tlen) || data_load(b_data, &bs, &blen)) goto done;
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || k < 0 || (size_t)tlen < (size_t)(count * n * n * parts) * part_size(&f) ||
        (size_t)blen < (size_t)(count * n * k * parts) * part_size(&f)) {
        PyErr_SetString(PyExc_ValueError, "triangular_reference: the data");
        goto done;
    }
    int rc = tref_init(x, (size_t)count, (size_t)n, (size_t)k, parts, unit, &f, &out, rnd, ovf, ts, t_big, bs, b_big);
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, TREF_CAPSULE, tref_destroy))) x = NULL;
done:
    if (x) {
        tref_free(x);
        free(x);
    }
    big_free(&nan[0]);
    big_free(&nan[1]);
    big_free(&onan[0]);
    big_free(&onan[1]);
    return obj;
}

/* triangular_reference_next(reference): the next phase's tile count, 0 when done */
static PyObject *py_triangular_reference_next(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    tref *x = PyCapsule_GetPointer(capsule, TREF_CAPSULE);
    if (!x) return NULL;
    return PyLong_FromSize_t(tref_next(x));
}

/* triangular_reference_tile(reference, t): tile t of the current phase */
static PyObject *py_triangular_reference_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    tref *x = PyCapsule_GetPointer(capsule, TREF_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->listn) {
        PyErr_SetString(PyExc_IndexError, "triangular_reference_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = tref_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* triangular_reference_result(reference): (encodings, entry flags, entry midpoints) as bytes, count x n x k x parts */
static PyObject *py_triangular_reference_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    tref *x = PyCapsule_GetPointer(capsule, TREF_CAPSULE);
    if (!x) return NULL;
    size_t slots = x->count * x->n * x->k * (size_t)x->parts;
    PyObject *enc = PyBytes_FromStringAndSize((const char *)x->enc, (Py_ssize_t)(slots * x->size));
    PyObject *flags = enc ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)slots) : NULL;
    PyObject *mids = flags ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(slots * ENTRY_WIDTH)) : NULL;
    if (!mids) {
        Py_XDECREF(enc);
        Py_XDECREF(flags);
        return NULL;
    }
    unsigned char *fl = (unsigned char *)PyBytes_AsString(flags), *md = (unsigned char *)PyBytes_AsString(mids);
    for (size_t s = 0; s < slots; s++) {
        fl[s] = x->entries[s].flag;
        memcpy(md + s * ENTRY_WIDTH, x->entries[s].mid, ENTRY_WIDTH);
    }
    return Py_BuildValue("(NNN)", enc, flags, mids);
}

/* the bytes of an optional argument: None gives NULL */
static int maybe_data(PyObject *obj, const unsigned char **data, Py_ssize_t *len) {
    if (obj == Py_None) {
        *data = NULL;
        *len = 0;
        return 0;
    }
    return data_load(obj, data, len);
}

#define TCHECK_CAPSULE "exactref.tcheck"

static void tcheck_destroy(PyObject *capsule) {
    tcheck *x = PyCapsule_GetPointer(capsule, TCHECK_CAPSULE);
    if (x) {
        tcheck_free(x);
        free(x);
    }
}

/* triangular_check(t, t_big, b, b_big, x, x_big, layout, out_layout, compute_layout, count, n, k, parts, unit, flush, standard):
   the residual check of an output x of count lower systems (proofs/solve_triangular.md, The check), as a capsule whose
   tiles (count * k columns) triangular_check_tile runs */
static PyObject *py_triangular_check(PyObject *self, PyObject *args) {
    PyObject *t_data, *b_data, *x_data, *layout, *out_layout, *c_layout, *f64_layout, *rt_data, *rb_data;
    int t_big, b_big, x_big, parts, unit, flush, standard, rt_big, rb_big;
    Py_ssize_t count, n, k;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpSpOOOnnnippiOOpOp", &t_data, &t_big, &b_data, &b_big, &x_data, &x_big, &layout, &out_layout, &c_layout, &count, &n,
                          &k, &parts, &unit, &flush, &standard, &f64_layout, &rt_data, &rt_big, &rb_data, &rb_big))
        return NULL;
    partfmt f, out, cf, f64;
    bigint nan[2], onan[2], cnan[2], fnan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&nan[i]);
        big_init(&onan[i]);
        big_init(&cnan[i]);
        big_init(&fnan[i]);
    }
    const unsigned char *ts, *bs, *xs, *rts, *rbs;
    Py_ssize_t tlen, blen, xlen, rtlen, rblen;
    PyObject *obj = NULL;
    tcheck *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(out_layout, &out, onan) || partfmt_load(c_layout, &cf, cnan) || partfmt_load(f64_layout, &f64, fnan) ||
        data_load(t_data, &ts, &tlen) || data_load(b_data, &bs, &blen) || data_load(x_data, &xs, &xlen) || maybe_data(rt_data, &rts, &rtlen) ||
        maybe_data(rb_data, &rbs, &rblen))
        goto done;
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || k < 0 || (size_t)tlen < (size_t)(count * n * n * parts) * part_size(&f) ||
        (size_t)blen < (size_t)(count * n * k * parts) * part_size(&f) || (size_t)xlen < (size_t)(count * n * k * parts) * part_size(&out) || cf.is_int) {
        PyErr_SetString(PyExc_ValueError, "triangular_check: the data");
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = tcheck_init(x, (size_t)count, (size_t)n, (size_t)k, parts, unit, &f, &out, &cf.f, flush, standard, ts, t_big, bs, b_big, xs, x_big, &f64, rts,
                     rt_big, rbs, rb_big);
    Py_END_ALLOW_THREADS
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, TCHECK_CAPSULE, tcheck_destroy))) x = NULL;
done:
    if (x) {
        tcheck_free(x);
        free(x);
    }
    for (int i = 0; i < 2; i++) {
        big_free(&nan[i]);
        big_free(&onan[i]);
        big_free(&cnan[i]);
        big_free(&fnan[i]);
    }
    return obj;
}

/* triangular_check_tile(check, t): column t */
static PyObject *py_triangular_check_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    tcheck *x = PyCapsule_GetPointer(capsule, TCHECK_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count * x->k) {
        PyErr_SetString(PyExc_IndexError, "triangular_check_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = tcheck_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* triangular_check_result(check): a STEP_ status byte per element, count x n x k */
static PyObject *py_triangular_check_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    tcheck *x = PyCapsule_GetPointer(capsule, TCHECK_CAPSULE);
    if (!x) return NULL;
    return PyBytes_FromStringAndSize((const char *)x->status, (Py_ssize_t)(x->count * x->n * x->k));
}

#define TTOL_CAPSULE "exactref.ttol"

static void ttol_destroy(PyObject *capsule) {
    ttol *x = PyCapsule_GetPointer(capsule, TTOL_CAPSULE);
    if (x) {
        ttol_free(x);
        free(x);
    }
}

/* triangular_bounds(t, t_big, b, b_big, ref, ref_big, rt, rt_big, rb, rb_big, layout, out_layout, f64_layout, compute_layout,
   count, n, k, parts, unit, flush, rounding, overflow): solve_triangular's forward bound (Lemma Fb) for count lower systems
   with the reference's encodings ref and the inputs' radii (float64 parts, or None), as a capsule of column tiles */
static PyObject *py_triangular_bounds(PyObject *self, PyObject *args) {
    PyObject *t_data, *b_data, *r_data, *rt_data, *rb_data, *layout, *out_layout, *f64_layout, *c_layout;
    int t_big, b_big, r_big, rt_big, rb_big, parts, unit, flush, rnd, ovf;
    Py_ssize_t count, n, k;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpSpOpOpOOOOnnnippii", &t_data, &t_big, &b_data, &b_big, &r_data, &r_big, &rt_data, &rt_big, &rb_data, &rb_big,
                          &layout, &out_layout, &f64_layout, &c_layout, &count, &n, &k, &parts, &unit, &flush, &rnd, &ovf))
        return NULL;
    partfmt f, out, f64, cf;
    bigint nan[2], onan[2], fnan[2], cnan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&nan[i]);
        big_init(&onan[i]);
        big_init(&fnan[i]);
        big_init(&cnan[i]);
    }
    const unsigned char *ts, *bs, *rs, *rts, *rbs;
    Py_ssize_t tlen, blen, rlen, rtlen, rblen;
    PyObject *obj = NULL;
    ttol *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(out_layout, &out, onan) || partfmt_load(f64_layout, &f64, fnan) || partfmt_load(c_layout, &cf, cnan) ||
        data_load(t_data, &ts, &tlen) || data_load(b_data, &bs, &blen) || data_load(r_data, &rs, &rlen) || maybe_data(rt_data, &rts, &rtlen) ||
        maybe_data(rb_data, &rbs, &rblen))
        goto done;
    size_t tn = (size_t)(count * n * n * parts), bn = (size_t)(count * n * k * parts);
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || k < 0 || (size_t)tlen < tn * part_size(&f) || (size_t)blen < bn * part_size(&f) ||
        (size_t)rlen < bn * part_size(&out) || (rts && (size_t)rtlen < tn * part_size(&f64)) || (rbs && (size_t)rblen < bn * part_size(&f64)) || cf.is_int) {
        PyErr_SetString(PyExc_ValueError, "triangular_bounds: the data");
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ttol_init(x, (size_t)count, (size_t)n, (size_t)k, parts, unit, &f, &out, &f64, &cf.f, flush, rnd, ovf, ts, t_big, bs, b_big, rs, r_big, rts, rt_big,
                   rbs, rb_big);
    Py_END_ALLOW_THREADS
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, TTOL_CAPSULE, ttol_destroy))) x = NULL;
done:
    if (x) {
        ttol_free(x);
        free(x);
    }
    for (int i = 0; i < 2; i++) {
        big_free(&nan[i]);
        big_free(&onan[i]);
        big_free(&fnan[i]);
        big_free(&cnan[i]);
    }
    return obj;
}

static PyObject *py_triangular_bounds_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    ttol *x = PyCapsule_GetPointer(capsule, TTOL_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count * x->k) {
        PyErr_SetString(PyExc_IndexError, "triangular_bounds_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ttol_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* triangular_bounds_matrix(bounds, m): matrix m's Z (ttol_matrix) */
static PyObject *py_triangular_bounds_matrix(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t m;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &m)) return NULL;
    ttol *x = PyCapsule_GetPointer(capsule, TTOL_CAPSULE);
    if (!x) return NULL;
    if (m < 0 || (size_t)m >= x->count) {
        PyErr_SetString(PyExc_IndexError, "triangular_bounds_matrix: no such matrix");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ttol_matrix(x, (size_t)m);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* triangular_bounds_set_z(bounds, m, z[, rev]): matrix m's Z from the reference (triangular_reference_z's bytes), or
   with rev the forward bound's Z of T given to the reversed adjoint system */
static PyObject *py_triangular_bounds_set_z(PyObject *self, PyObject *args) {
    PyObject *capsule, *z;
    Py_ssize_t m;
    int rev = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "OnS|p", &capsule, &m, &z, &rev)) return NULL;
    ttol *x = PyCapsule_GetPointer(capsule, TTOL_CAPSULE);
    if (!x) return NULL;
    const unsigned char *zs;
    Py_ssize_t zlen;
    if (data_load(z, &zs, &zlen)) return NULL;
    if (m < 0 || (size_t)m >= x->count || (size_t)zlen != x->n * x->n * sizeof(ub)) {
        PyErr_SetString(PyExc_ValueError, "triangular_bounds_set_z: the matrix or its Z");
        return NULL;
    }
    int rc = ttol_set_z(x, (size_t)m, zs, rev);
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* triangular_bounds_z(bounds, m): matrix m's Z as the forward bound computed it, as bytes, or None */
static PyObject *py_triangular_bounds_z(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t m;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &m)) return NULL;
    ttol *x = PyCapsule_GetPointer(capsule, TTOL_CAPSULE);
    if (!x) return NULL;
    const ub *z = m >= 0 ? ttol_z(x, (size_t)m) : NULL;
    if (!z) return Py_NewRef(Py_None);
    return PyBytes_FromStringAndSize((const char *)z, (Py_ssize_t)(x->n * x->n * sizeof(ub)));
}

/* triangular_bounds_sources(bounds, src) and triangular_reference_sources(reference, src): each copy's holder of its
   A's Z (int64 bytes, count entries) */
static PyObject *py_triangular_bounds_sources(PyObject *self, PyObject *args) {
    PyObject *capsule, *d;
    (void)self;
    if (!PyArg_ParseTuple(args, "OS", &capsule, &d)) return NULL;
    ttol *x = PyCapsule_GetPointer(capsule, TTOL_CAPSULE);
    if (!x) return NULL;
    const unsigned char *ds;
    Py_ssize_t len;
    if (data_load(d, &ds, &len)) return NULL;
    if ((size_t)len != x->count * 8) {
        PyErr_SetString(PyExc_ValueError, "triangular_bounds_sources: the data");
        return NULL;
    }
    int64_t *src = malloc(x->count * 8 + 8);
    if (!src) return PyErr_NoMemory();
    memcpy(src, ds, x->count * 8);
    int rc = ttol_sources(x, src);
    free(src);
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_triangular_reference_sources(PyObject *self, PyObject *args) {
    PyObject *capsule, *d;
    (void)self;
    if (!PyArg_ParseTuple(args, "OS", &capsule, &d)) return NULL;
    tref *x = PyCapsule_GetPointer(capsule, TREF_CAPSULE);
    if (!x) return NULL;
    const unsigned char *ds;
    Py_ssize_t len;
    if (data_load(d, &ds, &len)) return NULL;
    if ((size_t)len != x->count * 8) {
        PyErr_SetString(PyExc_ValueError, "triangular_reference_sources: the data");
        return NULL;
    }
    int64_t *src = malloc(x->count * 8 + 8);
    if (!src) return PyErr_NoMemory();
    memcpy(src, ds, x->count * 8);
    int rc = tref_sources(x, src);
    free(src);
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* triangular_reference_z(reference, m): matrix m's Z from the reference's stage 2 as bytes, or None */
static PyObject *py_triangular_reference_z(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t m;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &m)) return NULL;
    tref *x = PyCapsule_GetPointer(capsule, TREF_CAPSULE);
    if (!x) return NULL;
    const ub *z = NULL;
    if (m >= 0) tref_z(x, (size_t)m, &z);
    if (!z) return Py_NewRef(Py_None);
    return PyBytes_FromStringAndSize((const char *)z, (Py_ssize_t)(x->n * x->n * sizeof(ub)));
}

/* triangular_bounds_result(bounds): (tolerance float64 parts, low, high, flags) as bytes, count x n x k x parts */
/* defined below: a tuple of bytes objects without Py_BuildValue's "y#" */
static PyObject *bytes_tuple(int n, const void *const *data, const size_t *lengths, int last);

static PyObject *py_triangular_bounds_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    ttol *x = PyCapsule_GetPointer(capsule, TTOL_CAPSULE);
    if (!x) return NULL;
    size_t slots = x->count * x->n * x->k * (size_t)x->parts;
    const void *const parts_out[] = {x->tol, x->low, x->high, x->flags};
    const size_t part_lengths[] = {slots * part_size(&x->f64), slots * part_size(&x->out), slots * part_size(&x->out), slots};
    return bytes_tuple(4, parts_out, part_lengths, -1);
}

#define TEMU_CAPSULE "exactref.temu"

static void temu_destroy(PyObject *capsule) {
    temu *x = PyCapsule_GetPointer(capsule, TEMU_CAPSULE);
    if (x) {
        temu_free(x);
        free(x);
    }
}

/* triangular_emulate(t, t_big, b, b_big, layout, out_layout, compute_layout, count, n, k, parts, unit, flush, fma, reciprocal,
   rounding, overflow, [normal]): one substitution sequence emulated (normal(), the named algorithm), as a capsule of column
   tiles; normal, the normal answer's flush (R3: reads by R1, the last rounding by R2) */
static PyObject *py_triangular_emulate(PyObject *self, PyObject *args) {
    PyObject *t_data, *b_data, *layout, *out_layout, *c_layout;
    int t_big, b_big, parts, unit, flush, fma, reciprocal, rnd, ovf, normal = 0;
    Py_ssize_t count, n, k;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpOOOnnnippppii|p", &t_data, &t_big, &b_data, &b_big, &layout, &out_layout, &c_layout, &count, &n, &k, &parts, &unit,
                          &flush, &fma, &reciprocal, &rnd, &ovf, &normal))
        return NULL;
    partfmt f, out, cf;
    bigint nan[2], onan[2], cnan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&nan[i]);
        big_init(&onan[i]);
        big_init(&cnan[i]);
    }
    const unsigned char *ts, *bs;
    Py_ssize_t tlen, blen;
    PyObject *obj = NULL;
    temu *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(out_layout, &out, onan) || partfmt_load(c_layout, &cf, cnan) || data_load(t_data, &ts, &tlen) ||
        data_load(b_data, &bs, &blen))
        goto done;
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || k < 0 || (size_t)tlen < (size_t)(count * n * n * parts) * part_size(&f) ||
        (size_t)blen < (size_t)(count * n * k * parts) * part_size(&f) || cf.is_int || cf.f.man_bits > 61) {
        PyErr_SetString(PyExc_ValueError, "triangular_emulate: the data");
        goto done;
    }
    int rc = temu_init(x, (size_t)count, (size_t)n, (size_t)k, parts, unit, &f, &out, &cf.f, flush, fma, reciprocal, rnd, ovf, ts, t_big, bs, b_big);
    x->normal = normal;
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, TEMU_CAPSULE, temu_destroy))) x = NULL;
done:
    if (x) {
        temu_free(x);
        free(x);
    }
    for (int i = 0; i < 2; i++) {
        big_free(&nan[i]);
        big_free(&onan[i]);
        big_free(&cnan[i]);
    }
    return obj;
}

static PyObject *py_triangular_emulate_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    temu *x = PyCapsule_GetPointer(capsule, TEMU_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count * x->k) {
        PyErr_SetString(PyExc_IndexError, "triangular_emulate_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = temu_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_triangular_emulate_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    temu *x = PyCapsule_GetPointer(capsule, TEMU_CAPSULE);
    if (!x) return NULL;
    return PyBytes_FromStringAndSize((const char *)x->enc, (Py_ssize_t)(x->count * x->n * x->k * (size_t)x->parts * x->size));
}

#define TBACK_CAPSULE "exactref.tback"

static void tback_destroy(PyObject *capsule) {
    tback *x = PyCapsule_GetPointer(capsule, TBACK_CAPSULE);
    if (x) {
        tback_free(x);
        free(x);
    }
}

/* triangular_backward_reference(t, t_big, b, b_big, g, g_big, layout, out_layout, count, n, k, parts, unit, rounding, overflow):
   the backward's reference for count lower systems, as a capsule of batch tiles */
static PyObject *py_triangular_backward_reference(PyObject *self, PyObject *args) {
    PyObject *t_data, *b_data, *g_data, *layout, *out_layout;
    int t_big, b_big, g_big, parts, unit, rnd, ovf;
    Py_ssize_t count, n, k;
    int keep = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpSpOOnnnipii|p", &t_data, &t_big, &b_data, &b_big, &g_data, &g_big, &layout, &out_layout, &count, &n, &k, &parts, &unit,
                          &rnd, &ovf, &keep))
        return NULL;
    partfmt f, out;
    bigint nan[2], onan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&nan[i]);
        big_init(&onan[i]);
    }
    const unsigned char *ts, *bs, *gs;
    Py_ssize_t tlen, blen, glen;
    PyObject *obj = NULL;
    tback *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(out_layout, &out, onan) || data_load(t_data, &ts, &tlen) || data_load(b_data, &bs, &blen) ||
        data_load(g_data, &gs, &glen))
        goto done;
    size_t bn = (size_t)(count * n * k * parts) * part_size(&f);
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || k < 0 || (size_t)tlen < (size_t)(count * n * n * parts) * part_size(&f) || (size_t)blen < bn ||
        (size_t)glen < bn) {
        PyErr_SetString(PyExc_ValueError, "triangular_backward_reference: the data");
        goto done;
    }
    int rc = tback_init(x, (size_t)count, (size_t)n, (size_t)k, parts, unit, &f, &out, rnd, ovf, ts, t_big, bs, b_big, gs, g_big, keep);
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, TBACK_CAPSULE, tback_destroy))) x = NULL;
done:
    if (x) {
        tback_free(x);
        free(x);
    }
    for (int i = 0; i < 2; i++) {
        big_free(&nan[i]);
        big_free(&onan[i]);
    }
    return obj;
}

static PyObject *py_triangular_backward_reference_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    tback *x = PyCapsule_GetPointer(capsule, TBACK_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count) {
        PyErr_SetString(PyExc_IndexError, "triangular_backward_reference_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = tback_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* triangular_backward_reference_result(reference): (grad_B encodings, flags, midpoints, grad_A encodings, flags, midpoints) */
static PyObject *py_triangular_backward_reference_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    tback *x = PyCapsule_GetPointer(capsule, TBACK_CAPSULE);
    if (!x) return NULL;
    size_t sb = x->count * x->n * x->k * (size_t)x->parts, sa = x->count * x->n * x->n * (size_t)x->parts;
    PyObject *out[6] = {NULL};
    out[0] = PyBytes_FromStringAndSize((const char *)x->enc_b, (Py_ssize_t)(sb * x->size));
    out[1] = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)sb);
    out[2] = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(sb * ENTRY_WIDTH));
    out[3] = PyBytes_FromStringAndSize((const char *)x->enc_a, (Py_ssize_t)(sa * x->size));
    out[4] = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)sa);
    out[5] = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(sa * ENTRY_WIDTH));
    for (int i = 0; i < 6; i++)
        if (!out[i]) {
            for (int j = 0; j < 6; j++) Py_XDECREF(out[j]);
            return NULL;
        }
    unsigned char *fb = (unsigned char *)PyBytes_AsString(out[1]), *mb = (unsigned char *)PyBytes_AsString(out[2]);
    unsigned char *fa = (unsigned char *)PyBytes_AsString(out[4]), *ma = (unsigned char *)PyBytes_AsString(out[5]);
    for (size_t s = 0; s < sb; s++) {
        fb[s] = x->ent_b[s].flag;
        memcpy(mb + s * ENTRY_WIDTH, x->ent_b[s].mid, ENTRY_WIDTH);
    }
    for (size_t s = 0; s < sa; s++) {
        fa[s] = x->ent_a[s].flag;
        memcpy(ma + s * ENTRY_WIDTH, x->ent_a[s].mid, ENTRY_WIDTH);
    }
    return Py_BuildValue("(NNNNNN)", out[0], out[1], out[2], out[3], out[4], out[5]);
}

#define PCHECK_CAPSULE "exactref.pcheck"

static void pcheck_destroy(PyObject *capsule) {
    pcheck *x = PyCapsule_GetPointer(capsule, PCHECK_CAPSULE);
    if (x) {
        pcheck_free(x);
        free(x);
    }
}

/* triangular_grad_a_check(y, y_big, x, x_big, a, a_big, out_layout, compute_layout, count, n, k, parts, unit, flush, standard[, group]):
   grad_A's product check on the implementation's own grad_B (y) and saved X (x), as a capsule of row tiles (count * n);
   group is the columns of one broadcast copy (k by default) */
static PyObject *py_triangular_grad_a_check(PyObject *self, PyObject *args) {
    PyObject *y_data, *x_data, *a_data, *out_layout, *c_layout;
    int y_big, x_big, a_big, parts, unit, flush, standard;
    Py_ssize_t count, n, k, group = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpSpOOnnnippi|n", &y_data, &y_big, &x_data, &x_big, &a_data, &a_big, &out_layout, &c_layout, &count, &n, &k, &parts, &unit,
                          &flush, &standard, &group))
        return NULL;
    partfmt out, cf;
    bigint onan[2], cnan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&onan[i]);
        big_init(&cnan[i]);
    }
    const unsigned char *ys, *xs, *as;
    Py_ssize_t ylen, xlen, alen;
    PyObject *obj = NULL;
    pcheck *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(out_layout, &out, onan) || partfmt_load(c_layout, &cf, cnan) || data_load(y_data, &ys, &ylen) || data_load(x_data, &xs, &xlen) ||
        data_load(a_data, &as, &alen))
        goto done;
    size_t bn = (size_t)(count * n * k * parts) * part_size(&out);
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || k < 0 || (size_t)ylen < bn || (size_t)xlen < bn ||
        (size_t)alen < (size_t)(count * n * n * parts) * part_size(&out) || cf.is_int || group < 0 || (group && k % group)) {
        PyErr_SetString(PyExc_ValueError, "triangular_grad_a_check: the data");
        goto done;
    }
    int rc = pcheck_init(x, (size_t)count, (size_t)n, (size_t)k, (size_t)group, parts, unit, &out, &cf.f, flush, standard, ys, y_big, xs, x_big, as, a_big);
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, PCHECK_CAPSULE, pcheck_destroy))) x = NULL;
done:
    if (x) {
        pcheck_free(x);
        free(x);
    }
    for (int i = 0; i < 2; i++) {
        big_free(&onan[i]);
        big_free(&cnan[i]);
    }
    return obj;
}

static PyObject *py_triangular_grad_a_check_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    pcheck *x = PyCapsule_GetPointer(capsule, PCHECK_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count * x->n) {
        PyErr_SetString(PyExc_IndexError, "triangular_grad_a_check_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = pcheck_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_triangular_grad_a_check_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    pcheck *x = PyCapsule_GetPointer(capsule, PCHECK_CAPSULE);
    if (!x) return NULL;
    return PyBytes_FromStringAndSize((const char *)x->status, (Py_ssize_t)(x->count * x->n * x->n));
}

/* triangular_grad_a_bounds(ry, ry_big, ty, ty_big, rx, rx_big, tx, tx_big, ra, ra_big, out_layout, f64_layout, compute_layout, count,
   n, k, parts, unit, flush, rounding, overflow[, e0, e1, group]): grad_A's forward bound over elements e0 .. e1 - 1, as
   (tolerance, low, high, flags) bytes; group is the columns of one broadcast copy (k by default) */
static PyObject *py_triangular_grad_a_bounds(PyObject *self, PyObject *args) {
    PyObject *ry, *ty, *rx, *tx, *ra, *out_layout, *f64_layout, *c_layout;
    int ry_big, ty_big, rx_big, tx_big, ra_big, parts, unit, flush, rnd, ovf;
    Py_ssize_t count, n, k;
    Py_ssize_t e0 = 0, e1 = -1, group = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpSpSpSpOOOnnnippii|nnn", &ry, &ry_big, &ty, &ty_big, &rx, &rx_big, &tx, &tx_big, &ra, &ra_big, &out_layout, &f64_layout,
                          &c_layout, &count, &n, &k, &parts, &unit, &flush, &rnd, &ovf, &e0, &e1, &group))
        return NULL;
    partfmt out, f64, cf;
    bigint onan[2], fnan[2], cnan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&onan[i]);
        big_init(&fnan[i]);
        big_init(&cnan[i]);
    }
    PyObject *res = NULL;
    unsigned char *tol = NULL, *low = NULL, *high = NULL, *flags = NULL;
    if (partfmt_load(out_layout, &out, onan) || partfmt_load(f64_layout, &f64, fnan) || partfmt_load(c_layout, &cf, cnan)) goto done;
    if (e1 < 0) e1 = count * n * n;
    if (e0 < 0 || e0 > e1 || e1 > count * n * n || group < 0 || (group && k % group)) {
        PyErr_SetString(PyExc_ValueError, "triangular_grad_a_bounds: the element range");
        return NULL;
    }
    size_t slots = (size_t)((e1 - e0) * parts);
    tol = malloc(slots * part_size(&f64) + 1);
    low = malloc(slots * part_size(&out) + 1);
    high = malloc(slots * part_size(&out) + 1);
    flags = malloc(slots + 1);
    if (!tol || !low || !high || !flags) {
        PyErr_NoMemory();
        goto done;
    }
    const unsigned char *a[5];
    Py_ssize_t len[5];
    PyObject *objs[5] = {ry, ty, rx, tx, ra};
    for (int i = 0; i < 5; i++)
        if (data_load(objs[i], &a[i], &len[i])) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ptol_run(tol, low, high, flags, (size_t)count, (size_t)n, (size_t)k, (size_t)group, parts, unit, &out, &f64, &cf.f, flush, rnd, ovf, a[0], ry_big, a[1], ty_big,
                  a[2], rx_big, a[3], tx_big, a[4], ra_big, (size_t)e0, (size_t)e1);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *const parts_out[] = {tol, low, high, flags};
    const size_t part_lengths[] = {slots * part_size(&f64), slots * part_size(&out), slots * part_size(&out), slots};
    res = bytes_tuple(4, parts_out, part_lengths, -1);
done:
    free(tol);
    free(low);
    free(high);
    free(flags);
    for (int i = 0; i < 2; i++) {
        big_free(&onan[i]);
        big_free(&fnan[i]);
        big_free(&cnan[i]);
    }
    return res;
}

#define CREF_CAPSULE "exactref.cref"

static void cref_destroy(PyObject *capsule) {
    cref *x = PyCapsule_GetPointer(capsule, CREF_CAPSULE);
    if (x) {
        cref_free(x);
        free(x);
    }
}

/* cholesky_reference(a, a_big, layout, out_layout, count, n, parts, rounding, overflow[, upper]): cholesky's reference for
   count n x n matrices (lower triangles read; with upper, A's upper ones conjugated), as a capsule of batch tiles */
static PyObject *py_cholesky_reference(PyObject *self, PyObject *args) {
    PyObject *a_data, *layout, *out_layout;
    int a_big, parts, rnd, ovf, upper = 0;
    Py_ssize_t count, n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOOnniii|p", &a_data, &a_big, &layout, &out_layout, &count, &n, &parts, &rnd, &ovf, &upper)) return NULL;
    partfmt f, out;
    bigint nan[2], onan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&nan[i]);
        big_init(&onan[i]);
    }
    const unsigned char *as;
    Py_ssize_t alen;
    PyObject *obj = NULL;
    cref *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(out_layout, &out, onan) || data_load(a_data, &as, &alen)) goto done;
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || (size_t)alen < (size_t)(count * n * n * parts) * part_size(&f)) {
        PyErr_SetString(PyExc_ValueError, "cholesky_reference: the data");
        goto done;
    }
    int rc = cref_init(x, (size_t)count, (size_t)n, parts, &f, &out, rnd, ovf, as, a_big);
    x->upper = upper;
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, CREF_CAPSULE, cref_destroy))) x = NULL;
done:
    if (x) {
        cref_free(x);
        free(x);
    }
    for (int i = 0; i < 2; i++) {
        big_free(&nan[i]);
        big_free(&onan[i]);
    }
    return obj;
}

static PyObject *py_cholesky_reference_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    cref *x = PyCapsule_GetPointer(capsule, CREF_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count) {
        PyErr_SetString(PyExc_IndexError, "cholesky_reference_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = cref_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* cholesky_reference_result(reference): (encodings, entry flags, entry midpoints, statuses: a list per batch, -1 or the
   first leading minor that is not positive) */
static PyObject *py_cholesky_reference_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    cref *x = PyCapsule_GetPointer(capsule, CREF_CAPSULE);
    if (!x) return NULL;
    size_t slots = x->count * x->n * x->n * (size_t)x->parts;
    PyObject *enc = PyBytes_FromStringAndSize((const char *)x->enc, (Py_ssize_t)(slots * x->size));
    PyObject *flags = enc ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)slots) : NULL;
    PyObject *mids = flags ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(slots * ENTRY_WIDTH)) : NULL;
    PyObject *status = mids ? PyList_New((Py_ssize_t)x->count) : NULL;
    if (!status) {
        Py_XDECREF(enc);
        Py_XDECREF(flags);
        Py_XDECREF(mids);
        return NULL;
    }
    for (size_t m = 0; m < x->count; m++) PyList_SetItem(status, (Py_ssize_t)m, PyLong_FromLong(x->status[m]));
    unsigned char *fl = (unsigned char *)PyBytes_AsString(flags), *md = (unsigned char *)PyBytes_AsString(mids);
    for (size_t s2 = 0; s2 < slots; s2++) {
        fl[s2] = x->entries[s2].flag;
        memcpy(md + s2 * ENTRY_WIDTH, x->entries[s2].mid, ENTRY_WIDTH);
    }
    return Py_BuildValue("(NNNN)", enc, flags, mids, status);
}

#define CBREF_CAPSULE "exactref.cbref"

static void cbref_destroy(PyObject *capsule) {
    cbref *x = PyCapsule_GetPointer(capsule, CBREF_CAPSULE);
    if (x) {
        cbref_free(x);
        free(x);
    }
}

/* cholesky_backward_reference(a, a_big, g, g_big, layout, out_layout, count, n, parts, rounding, overflow): grad_A of
   cholesky for count n x n matrices and output gradients (lower triangles read), as a capsule of batch tiles */
static PyObject *py_cholesky_backward_reference(PyObject *self, PyObject *args) {
    PyObject *a_data, *g_data, *layout, *out_layout;
    int a_big, g_big, parts, rnd, ovf;
    Py_ssize_t count, n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpOOnniii", &a_data, &a_big, &g_data, &g_big, &layout, &out_layout, &count, &n, &parts, &rnd, &ovf)) return NULL;
    partfmt f, out;
    bigint nan[2], onan[2];
    for (int i = 0; i < 2; i++) {
        big_init(&nan[i]);
        big_init(&onan[i]);
    }
    const unsigned char *as, *gs;
    Py_ssize_t alen, glen;
    PyObject *obj = NULL;
    cbref *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(out_layout, &out, onan) || data_load(a_data, &as, &alen) || data_load(g_data, &gs, &glen)) goto done;
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || (size_t)alen < (size_t)(count * n * n * parts) * part_size(&f) ||
        (size_t)glen < (size_t)(count * n * n * parts) * part_size(&f)) {
        PyErr_SetString(PyExc_ValueError, "cholesky_backward_reference: the data");
        goto done;
    }
    int rc = cbref_init(x, (size_t)count, (size_t)n, parts, &f, &out, rnd, ovf, as, a_big, gs, g_big);
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, CBREF_CAPSULE, cbref_destroy))) x = NULL;
done:
    if (x) {
        cbref_free(x);
        free(x);
    }
    for (int i = 0; i < 2; i++) {
        big_free(&nan[i]);
        big_free(&onan[i]);
    }
    return obj;
}

static PyObject *py_cholesky_backward_reference_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    cbref *x = PyCapsule_GetPointer(capsule, CBREF_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count) {
        PyErr_SetString(PyExc_IndexError, "cholesky_backward_reference_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = cbref_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* cholesky_backward_reference_result(reference): as cholesky_reference_result's */
static PyObject *py_cholesky_backward_reference_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    cbref *x = PyCapsule_GetPointer(capsule, CBREF_CAPSULE);
    if (!x) return NULL;
    size_t slots = x->count * x->n * x->n * (size_t)x->parts;
    PyObject *enc = PyBytes_FromStringAndSize((const char *)x->enc, (Py_ssize_t)(slots * x->size));
    PyObject *flags = enc ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)slots) : NULL;
    PyObject *mids = flags ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(slots * ENTRY_WIDTH)) : NULL;
    PyObject *status = mids ? PyList_New((Py_ssize_t)x->count) : NULL;
    if (!status) {
        Py_XDECREF(enc);
        Py_XDECREF(flags);
        Py_XDECREF(mids);
        return NULL;
    }
    for (size_t m = 0; m < x->count; m++) PyList_SetItem(status, (Py_ssize_t)m, PyLong_FromLong(x->status[m]));
    unsigned char *fl = (unsigned char *)PyBytes_AsString(flags), *md = (unsigned char *)PyBytes_AsString(mids);
    for (size_t s2 = 0; s2 < slots; s2++) {
        fl[s2] = x->entries[s2].flag;
        memcpy(md + s2 * ENTRY_WIDTH, x->entries[s2].mid, ENTRY_WIDTH);
    }
    return Py_BuildValue("(NNNN)", enc, flags, mids, status);
}

/* exact_conjugated(flags, mids): complex entries' midpoints with each imaginary part negated (the sign bit of the word
   2 e + sign), except NaN and exact zeros; flags one per part, parts in pairs */
static PyObject *py_exact_conjugated(PyObject *self, PyObject *args) {
    const unsigned char *fl, *md;
    Py_ssize_t flen, mlen;
    PyObject *fobj, *mobj;
    (void)self;
    if (!PyArg_ParseTuple(args, "SS", &fobj, &mobj)) return NULL;
    if (data_load(fobj, &fl, &flen) || data_load(mobj, &md, &mlen)) return NULL;
    if (mlen != flen * ENTRY_WIDTH || flen % 2) {
        PyErr_SetString(PyExc_ValueError, "exact_conjugated: the data");
        return NULL;
    }
    PyObject *out = PyBytes_FromStringAndSize((const char *)md, mlen);
    if (!out) return NULL;
    entries_conjugate((unsigned char *)PyBytes_AsString(out), fl, (size_t)flen);
    return out;
}

#define CCHECK_CAPSULE "exactref.ccheck"
#define CTOL_CAPSULE "exactref.ctol"
#define CEMU_CAPSULE "exactref.cemu"

static void ccheck_destroy(PyObject *c) {
    ccheck *x = PyCapsule_GetPointer(c, CCHECK_CAPSULE);
    if (x) {
        ccheck_free(x);
        free(x);
    }
}
static void ctol_destroy(PyObject *c) {
    ctol *x = PyCapsule_GetPointer(c, CTOL_CAPSULE);
    if (x) {
        ctol_free(x);
        free(x);
    }
}
static void cemu_destroy(PyObject *c) {
    cemu *x = PyCapsule_GetPointer(c, CEMU_CAPSULE);
    if (x) {
        cemu_free(x);
        free(x);
    }
}

/* cholesky_check(a, a_big, l, l_big, layout, out_layout, compute_layout, f64_layout, ra, ra_big, count, n, parts, flush, standard):
   the residual check of a lower factor l (kernel order), a capsule of row tiles (count * n) */
static PyObject *py_cholesky_check(PyObject *self, PyObject *args) {
    PyObject *a_data, *l_data, *layout, *out_layout, *c_layout, *f64_layout, *ra_data;
    int a_big, l_big, ra_big, parts, flush, standard;
    Py_ssize_t count, n;
    (void)self;
    long long ulps_num, ulps_den;
    if (!PyArg_ParseTuple(args, "SpSpOOOOOpnnipi(LL)", &a_data, &a_big, &l_data, &l_big, &layout, &out_layout, &c_layout, &f64_layout, &ra_data, &ra_big,
                          &count, &n, &parts, &flush, &standard, &ulps_num, &ulps_den))
        return NULL;
    partfmt f, out, cf, f64;
    bigint nn[8];
    for (int i = 0; i < 8; i++) big_init(&nn[i]);
    const unsigned char *as, *ls, *ras;
    Py_ssize_t alen, llen, ralen;
    PyObject *obj = NULL;
    ccheck *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nn) || partfmt_load(out_layout, &out, nn + 2) || partfmt_load(c_layout, &cf, nn + 4) || partfmt_load(f64_layout, &f64, nn + 6) ||
        data_load(a_data, &as, &alen) || data_load(l_data, &ls, &llen) || maybe_data(ra_data, &ras, &ralen))
        goto done;
    size_t cells = (size_t)(count * n * n * parts);
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || (size_t)alen < cells * part_size(&f) || (size_t)llen < cells * part_size(&out) || cf.is_int ||
        (ras && (size_t)ralen < cells * part_size(&f64))) {
        PyErr_SetString(PyExc_ValueError, "cholesky_check: the data");
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ccheck_init(x, (size_t)count, (size_t)n, parts, &f, &out, &cf.f, flush, standard, as, a_big, ls, l_big, &f64, ras, ra_big, ulps_num, ulps_den);
    Py_END_ALLOW_THREADS
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, CCHECK_CAPSULE, ccheck_destroy))) x = NULL;
done:
    if (x) {
        ccheck_free(x);
        free(x);
    }
    for (int i = 0; i < 8; i++) big_free(&nn[i]);
    return obj;
}

static PyObject *py_cholesky_check_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    ccheck *x = PyCapsule_GetPointer(capsule, CCHECK_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count * x->n) {
        PyErr_SetString(PyExc_IndexError, "cholesky_check_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ccheck_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_cholesky_check_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    ccheck *x = PyCapsule_GetPointer(capsule, CCHECK_CAPSULE);
    if (!x) return NULL;
    return PyBytes_FromStringAndSize((const char *)x->status, (Py_ssize_t)(x->count * x->n * x->n));
}

/* cholesky_bounds(a, a_big, ref, ref_big, ra, ra_big, layout, out_layout, f64_layout, compute_layout, count, n, parts, flush,
   rounding, overflow): the forward bound, a capsule of batch tiles */
static PyObject *py_cholesky_bounds(PyObject *self, PyObject *args) {
    PyObject *a_data, *r_data, *ra_data, *layout, *out_layout, *f64_layout, *c_layout;
    int a_big, r_big, ra_big, parts, flush, rnd, ovf;
    Py_ssize_t count, n;
    (void)self;
    long long ulps_num, ulps_den;
    if (!PyArg_ParseTuple(args, "SpSpOpOOOOnnipii(LL)", &a_data, &a_big, &r_data, &r_big, &ra_data, &ra_big, &layout, &out_layout, &f64_layout, &c_layout,
                          &count, &n, &parts, &flush, &rnd, &ovf, &ulps_num, &ulps_den))
        return NULL;
    partfmt f, out, f64, cf;
    bigint nn[8];
    for (int i = 0; i < 8; i++) big_init(&nn[i]);
    const unsigned char *as, *rs, *ras;
    Py_ssize_t alen, rlen, ralen;
    PyObject *obj = NULL;
    ctol *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nn) || partfmt_load(out_layout, &out, nn + 2) || partfmt_load(f64_layout, &f64, nn + 4) || partfmt_load(c_layout, &cf, nn + 6) ||
        data_load(a_data, &as, &alen) || data_load(r_data, &rs, &rlen) || maybe_data(ra_data, &ras, &ralen))
        goto done;
    size_t cells = (size_t)(count * n * n * parts);
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || (size_t)alen < cells * part_size(&f) || (size_t)rlen < cells * part_size(&out) || cf.is_int ||
        (ras && (size_t)ralen < cells * part_size(&f64))) {
        PyErr_SetString(PyExc_ValueError, "cholesky_bounds: the data");
        goto done;
    }
    int rc = ctol_init(x, (size_t)count, (size_t)n, parts, &f, &out, &f64, &cf.f, flush, rnd, ovf, as, a_big, rs, r_big, ras, ra_big, ulps_num, ulps_den);
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, CTOL_CAPSULE, ctol_destroy))) x = NULL;
done:
    if (x) {
        ctol_free(x);
        free(x);
    }
    for (int i = 0; i < 8; i++) big_free(&nn[i]);
    return obj;
}

static PyObject *py_cholesky_bounds_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    ctol *x = PyCapsule_GetPointer(capsule, CTOL_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count) {
        PyErr_SetString(PyExc_IndexError, "cholesky_bounds_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ctol_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_cholesky_bounds_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    ctol *x = PyCapsule_GetPointer(capsule, CTOL_CAPSULE);
    if (!x) return NULL;
    size_t slots = x->count * x->n * x->n * (size_t)x->parts;
    const void *const parts_out[] = {x->tol, x->low, x->high, x->flags};
    const size_t part_lengths[] = {slots * part_size(&x->f64), slots * part_size(&x->out), slots * part_size(&x->out), slots};
    return bytes_tuple(4, parts_out, part_lengths, -1);
}

/* cholesky_emulate(a, a_big, layout, out_layout, compute_layout, count, n, parts, flush, fma, reciprocal, rounding, overflow,
   [normal, upper]): normal, the normal answer's flush (R3: reads by R1, the last rounding by R2); upper, U's own
   recurrence on A's upper triangle conjugated */
static PyObject *py_cholesky_emulate(PyObject *self, PyObject *args) {
    PyObject *a_data, *layout, *out_layout, *c_layout;
    int a_big, parts, flush, fma, reciprocal, rnd, ovf, normal = 0, upper = 0;
    Py_ssize_t count, n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpOOOnnipppii|pp", &a_data, &a_big, &layout, &out_layout, &c_layout, &count, &n, &parts, &flush, &fma, &reciprocal, &rnd,
                          &ovf, &normal, &upper))
        return NULL;
    partfmt f, out, cf;
    bigint nn[6];
    for (int i = 0; i < 6; i++) big_init(&nn[i]);
    const unsigned char *as;
    Py_ssize_t alen;
    PyObject *obj = NULL;
    cemu *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nn) || partfmt_load(out_layout, &out, nn + 2) || partfmt_load(c_layout, &cf, nn + 4) || data_load(a_data, &as, &alen)) goto done;
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || (size_t)alen < (size_t)(count * n * n * parts) * part_size(&f) || cf.is_int || cf.f.man_bits > 61) {
        PyErr_SetString(PyExc_ValueError, "cholesky_emulate: the data");
        goto done;
    }
    int rc = cemu_init(x, (size_t)count, (size_t)n, parts, &f, &out, &cf.f, flush, fma, reciprocal, rnd, ovf, as, a_big);
    x->normal = normal;
    x->upper = upper;
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, CEMU_CAPSULE, cemu_destroy))) x = NULL;
done:
    if (x) {
        cemu_free(x);
        free(x);
    }
    for (int i = 0; i < 6; i++) big_free(&nn[i]);
    return obj;
}

static PyObject *py_cholesky_emulate_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    cemu *x = PyCapsule_GetPointer(capsule, CEMU_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count) {
        PyErr_SetString(PyExc_IndexError, "cholesky_emulate_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = cemu_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_cholesky_emulate_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    cemu *x = PyCapsule_GetPointer(capsule, CEMU_CAPSULE);
    if (!x) return NULL;
    return PyBytes_FromStringAndSize((const char *)x->enc, (Py_ssize_t)(x->count * x->n * x->n * (size_t)x->parts * x->size));
}

#define BCHECK_CAPSULE "exactref.bcheck"

static void bcheck_destroy(PyObject *c) {
    bcheck *x = PyCapsule_GetPointer(c, BCHECK_CAPSULE);
    if (x) {
        bcheck_free(x);
        free(x);
    }
}

/* cholesky_grad_check(l, l_big, g, g_big, d, d_big, out_layout, gin_layout, f64_layout, compute_layout, rg, rg_big, count, n,
   parts, flush): the backward's check of grad_A g on the implementation's lower factor l and the output gradient d (lower
   forms), a capsule of batch tiles */
static PyObject *py_cholesky_grad_check(PyObject *self, PyObject *args) {
    PyObject *l_data, *g_data, *d_data, *out_layout, *gin_layout, *f64_layout, *c_layout, *rg_data;
    int l_big, g_big, d_big, rg_big, parts, flush;
    Py_ssize_t count, n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpSpOOOOOpnnip", &l_data, &l_big, &g_data, &g_big, &d_data, &d_big, &out_layout, &gin_layout, &f64_layout, &c_layout,
                          &rg_data, &rg_big, &count, &n, &parts, &flush))
        return NULL;
    partfmt out, gin, f64, cf;
    bigint nn[8];
    for (int i = 0; i < 8; i++) big_init(&nn[i]);
    const unsigned char *ls, *gs, *ds, *rs;
    Py_ssize_t llen, glen, dlen, rlen;
    PyObject *obj = NULL;
    bcheck *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(out_layout, &out, nn) || partfmt_load(gin_layout, &gin, nn + 2) || partfmt_load(f64_layout, &f64, nn + 4) ||
        partfmt_load(c_layout, &cf, nn + 6) || data_load(l_data, &ls, &llen) || data_load(g_data, &gs, &glen) || data_load(d_data, &ds, &dlen) ||
        maybe_data(rg_data, &rs, &rlen))
        goto done;
    size_t cells = (size_t)(count * n * n * parts);
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || (size_t)llen < cells * part_size(&out) || (size_t)glen < cells * part_size(&out) ||
        (size_t)dlen < cells * part_size(&gin) || cf.is_int || (rs && (size_t)rlen < cells * part_size(&f64)) ||
        !imat_product_fits((size_t)n, 2, parts)) {
        PyErr_SetString(PyExc_ValueError, "cholesky_grad_check: the data");
        goto done;
    }
    int rc = bcheck_init(x, (size_t)count, (size_t)n, parts, &out, &gin, &f64, &cf.f, flush, ls, l_big, gs, g_big, ds, d_big, rs, rg_big);
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, BCHECK_CAPSULE, bcheck_destroy))) x = NULL;
done:
    if (x) {
        bcheck_free(x);
        free(x);
    }
    for (int i = 0; i < 8; i++) big_free(&nn[i]);
    return obj;
}

static PyObject *py_cholesky_grad_check_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    bcheck *x = PyCapsule_GetPointer(capsule, BCHECK_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count) {
        PyErr_SetString(PyExc_IndexError, "cholesky_grad_check_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = bcheck_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_cholesky_grad_check_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    bcheck *x = PyCapsule_GetPointer(capsule, BCHECK_CAPSULE);
    if (!x) return NULL;
    return PyBytes_FromStringAndSize((const char *)x->status, (Py_ssize_t)(x->count * x->n * x->n));
}

#define CBTOL_CAPSULE "exactref.cbtol"

static void cbtol_destroy(PyObject *c) {
    cbtol *x = PyCapsule_GetPointer(c, CBTOL_CAPSULE);
    if (x) {
        cbtol_free(x);
        free(x);
    }
}

/* cholesky_grad_bounds(r, r_big, t, t_big, d, d_big, rg, rg_big, gr, gr_big, layout, out_layout, f64_layout, compute_layout,
   count, n, parts, flush, rounding, overflow): grad_A's forward bound from the reference factor r and its tolerance t,
   the output gradient d and its radii rg (lower forms), and the gradient's reference gr, a capsule of batch tiles */
static PyObject *py_cholesky_grad_bounds(PyObject *self, PyObject *args) {
    PyObject *r_data, *t_data, *d_data, *rg_data, *gr_data, *layout, *out_layout, *f64_layout, *c_layout;
    int r_big, t_big, d_big, rg_big, gr_big, parts, flush, rnd, ovf;
    Py_ssize_t count, n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpSpOpSpOOOOnnipii", &r_data, &r_big, &t_data, &t_big, &d_data, &d_big, &rg_data, &rg_big, &gr_data, &gr_big, &layout,
                          &out_layout, &f64_layout, &c_layout, &count, &n, &parts, &flush, &rnd, &ovf))
        return NULL;
    partfmt f, out, f64, cf;
    bigint nn[8];
    for (int i = 0; i < 8; i++) big_init(&nn[i]);
    const unsigned char *rs, *ts, *ds, *rgs, *grs;
    Py_ssize_t rlen, tlen, dlen, rglen, grlen;
    PyObject *obj = NULL;
    cbtol *x = calloc(1, sizeof *x);
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nn) || partfmt_load(out_layout, &out, nn + 2) || partfmt_load(f64_layout, &f64, nn + 4) || partfmt_load(c_layout, &cf, nn + 6) ||
        data_load(r_data, &rs, &rlen) || data_load(t_data, &ts, &tlen) || data_load(d_data, &ds, &dlen) || maybe_data(rg_data, &rgs, &rglen) ||
        data_load(gr_data, &grs, &grlen))
        goto done;
    size_t cells = (size_t)(count * n * n * parts);
    if ((parts != 1 && parts != 2) || count < 0 || n < 0 || (size_t)rlen < cells * part_size(&out) || (size_t)tlen < cells * part_size(&f64) ||
        (size_t)dlen < cells * part_size(&f) || (rgs && (size_t)rglen < cells * part_size(&f64)) || (size_t)grlen < cells * part_size(&out) || cf.is_int ||
        !imat_product_fits((size_t)n, 1, 1)) {
        PyErr_SetString(PyExc_ValueError, "cholesky_grad_bounds: the data");
        goto done;
    }
    int rc = cbtol_init(x, (size_t)count, (size_t)n, parts, &f, &out, &f64, &cf.f, flush, rnd, ovf, rs, r_big, ts, t_big, ds, d_big, rgs, rg_big, grs, gr_big);
    if (rc) {
        free(x);
        x = NULL;
        error(rc);
        goto done;
    }
    if ((obj = PyCapsule_New(x, CBTOL_CAPSULE, cbtol_destroy))) x = NULL;
done:
    if (x) {
        cbtol_free(x);
        free(x);
    }
    for (int i = 0; i < 8; i++) big_free(&nn[i]);
    return obj;
}

static PyObject *py_cholesky_grad_bounds_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    cbtol *x = PyCapsule_GetPointer(capsule, CBTOL_CAPSULE);
    if (!x) return NULL;
    if (t < 0 || (size_t)t >= x->count) {
        PyErr_SetString(PyExc_IndexError, "cholesky_grad_bounds_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = cbtol_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_cholesky_grad_bounds_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    cbtol *x = PyCapsule_GetPointer(capsule, CBTOL_CAPSULE);
    if (!x) return NULL;
    size_t slots = x->count * x->n * x->n * (size_t)x->parts;
    const void *const parts_out[] = {x->tol, x->low, x->high, x->flags};
    const size_t part_lengths[] = {slots * part_size(&x->f64), slots * part_size(&x->out), slots * part_size(&x->out), slots};
    return bytes_tuple(4, parts_out, part_lengths, -1);
}

/* block_positions(starts, span): int64 positions start + e for each start (int64 bytes) and e in 0 .. span - 1 */
static PyObject *py_block_positions(PyObject *self, PyObject *args) {
    PyObject *starts_data;
    Py_ssize_t span;
    (void)self;
    if (!PyArg_ParseTuple(args, "Sn", &starts_data, &span)) return NULL;
    const unsigned char *ss;
    Py_ssize_t len;
    if (data_load(starts_data, &ss, &len)) return NULL;
    if (span < 0 || len % 8) {
        PyErr_SetString(PyExc_ValueError, "block_positions: the data");
        return NULL;
    }
    size_t count = (size_t)len / 8, total = count * (size_t)span;
    int64_t *out = PyMem_Malloc(total * 8 + 8);
    if (!out) return PyErr_NoMemory();
    for (size_t a = 0; a < count; a++) {
        int64_t s0;
        memcpy(&s0, ss + a * 8, 8);
        for (size_t e = 0; e < (size_t)span; e++) out[a * (size_t)span + e] = s0 + (int64_t)e;
    }
    PyObject *r = PyBytes_FromStringAndSize((const char *)out, (Py_ssize_t)(total * 8));
    PyMem_Free(out);
    return r;
}

/* grouped_columns(gather, count, width, n, k): for the copies of count inputs (gather: int64 bytes, count x width
   copy indices), each slot (input a, row i, copy r, column c) of their columns side by side, the copy's slot
   (gather[a * width + r] * n + i) * k + c, as int64 bytes */
static PyObject *py_grouped_columns(PyObject *self, PyObject *args) {
    PyObject *g_data;
    Py_ssize_t count, width, n, k;
    (void)self;
    if (!PyArg_ParseTuple(args, "Snnnn", &g_data, &count, &width, &n, &k)) return NULL;
    const unsigned char *gs;
    Py_ssize_t len;
    if (data_load(g_data, &gs, &len)) return NULL;
    if (count < 0 || width < 0 || n < 0 || k < 0 || len != count * width * 8) {
        PyErr_SetString(PyExc_ValueError, "grouped_columns: the data");
        return NULL;
    }
    size_t total = (size_t)(count * n * width * k), at = 0;
    int64_t *out = PyMem_Malloc(total * 8 + 8);
    if (!out) return PyErr_NoMemory();
    for (Py_ssize_t a = 0; a < count; a++)
        for (Py_ssize_t i = 0; i < n; i++)
            for (Py_ssize_t r = 0; r < width; r++) {
                int64_t m;
                memcpy(&m, gs + (size_t)(a * width + r) * 8, 8);
                for (Py_ssize_t c = 0; c < k; c++) out[at++] = (m * n + i) * k + c;
            }
    PyObject *res = PyBytes_FromStringAndSize((const char *)out, (Py_ssize_t)(total * 8));
    PyMem_Free(out);
    return res;
}

/* a bigint as a Python int, through its hexadecimal digits */
static PyObject *long_of_big(const bigint *b) {
    if (!b->n) return PyLong_FromLong(0);
    char *hex = malloc(b->n * 16 + 3);
    if (!hex) return PyErr_NoMemory();
    size_t at = 0;
    if (b->neg) hex[at++] = '-';
    for (size_t i = b->n; i-- > 0;)
        for (int d = 15; d >= 0; d--) hex[at++] = "0123456789abcdef"[b->w[i] >> (4 * d) & 15];
    hex[at] = 0;
    PyObject *r = PyLong_FromString(hex, NULL, 16);
    free(hex);
    return r;
}

/* padic_solve(m, b, n, k): the exact solution of M y = b for the int64 matrix M (n x n) and right-hand sides b (n x k),
   as (numerators n x k row-major, denominators k), Python ints; ZeroDivisionError where M is singular */
static PyObject *py_padic_solve(PyObject *self, PyObject *args) {
    PyObject *m_data, *b_data;
    Py_ssize_t n, k;
    (void)self;
    if (!PyArg_ParseTuple(args, "SSnn", &m_data, &b_data, &n, &k)) return NULL;
    const unsigned char *ms, *bs;
    Py_ssize_t mlen, blen;
    if (data_load(m_data, &ms, &mlen) || data_load(b_data, &bs, &blen)) return NULL;
    if (n < 0 || k < 0 || mlen != n * n * 8 || blen != n * k * 8) {
        PyErr_SetString(PyExc_ValueError, "padic_solve: the data");
        return NULL;
    }
    size_t N = (size_t)n, K = (size_t)k;
    bigint *M = calloc(N * N + 1, sizeof *M), *B = calloc(N * K + 1, sizeof *B), *num = calloc(N * K + 1, sizeof *num), *den = calloc(K + 1, sizeof *den);
    PyObject *res = NULL;
    int rc = (M && B && num && den) ? 0 : EXACTREF_NOMEM, singular = 0;
    for (size_t a = 0; !rc && a < N * N; a++) {
        int64_t v;
        memcpy(&v, ms + a * 8, 8);
        big_init(&M[a]);
        rc = big_set_si(&M[a], v);
    }
    for (size_t a = 0; !rc && a < N * K; a++) {
        int64_t v;
        memcpy(&v, bs + a * 8, 8);
        big_init(&B[a]);
        big_init(&num[a]);
        rc = big_set_si(&B[a], v);
    }
    for (size_t a = 0; den && a < K; a++) big_init(&den[a]);
    if (!rc) {
        Py_BEGIN_ALLOW_THREADS
        rc = padic_solve(num, den, &singular, M, B, N, K);
        Py_END_ALLOW_THREADS
    }
    if (rc) {
        error(rc);
    } else if (singular) {
        PyErr_SetString(PyExc_ZeroDivisionError, "padic_solve: the matrix is singular");
    } else {
        PyObject *nums = PyList_New((Py_ssize_t)(N * K)), *dens = PyList_New((Py_ssize_t)K);
        int bad = !nums || !dens;
        for (size_t a = 0; !bad && a < N * K; a++) {
            PyObject *o = long_of_big(&num[a]);
            if (!o) bad = 1;
            else PyList_SetItem(nums, (Py_ssize_t)a, o);
        }
        for (size_t a = 0; !bad && a < K; a++) {
            PyObject *o = long_of_big(&den[a]);
            if (!o) bad = 1;
            else PyList_SetItem(dens, (Py_ssize_t)a, o);
        }
        if (!bad) res = Py_BuildValue("(NN)", nums, dens);
        else {
            Py_XDECREF(nums);
            Py_XDECREF(dens);
        }
    }
    for (size_t a = 0; M && a < N * N; a++) big_free(&M[a]);
    for (size_t a = 0; B && num && a < N * K; a++) {
        big_free(&B[a]);
        big_free(&num[a]);
    }
    for (size_t a = 0; den && a < K; a++) big_free(&den[a]);
    free(M);
    free(B);
    free(num);
    free(den);
    return res;
}

/* triangular_backward_sum(reference, nb, k0, tile, col, bidx): grad_B summed over B's copies from a reference made
   with keep: per copy (int64 bytes each) its tile, its first column there, and its B index; nb B indices, k0 columns
   a copy; then triangular_backward_sum_tile over nb k0 tiles and triangular_backward_sum_result */
static PyObject *py_triangular_backward_sum(PyObject *self, PyObject *args) {
    PyObject *capsule, *td, *cd, *bd;
    Py_ssize_t nb, k0;
    (void)self;
    if (!PyArg_ParseTuple(args, "OnnSSS", &capsule, &nb, &k0, &td, &cd, &bd)) return NULL;
    tback *x = PyCapsule_GetPointer(capsule, TBACK_CAPSULE);
    if (!x) return NULL;
    const unsigned char *ts, *cs, *bs;
    Py_ssize_t tl, cl, bl;
    if (data_load(td, &ts, &tl) || data_load(cd, &cs, &cl) || data_load(bd, &bs, &bl)) return NULL;
    if (!x->keep || nb < 0 || k0 < 0 || tl % 8 || tl != cl || tl != bl) {
        PyErr_SetString(PyExc_ValueError, "triangular_backward_sum: the data");
        return NULL;
    }
    size_t copies = (size_t)tl / 8;
    int64_t *a = malloc(3 * copies * 8 + 8);
    if (!a) return PyErr_NoMemory();
    memcpy(a, ts, copies * 8);
    memcpy(a + copies, cs, copies * 8);
    memcpy(a + 2 * copies, bs, copies * 8);
    int rc = tback_sum_init(x, (size_t)nb, (size_t)k0, copies, a, a + copies, a + 2 * copies);
    free(a);
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_triangular_backward_sum_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    tback *x = PyCapsule_GetPointer(capsule, TBACK_CAPSULE);
    if (!x) return NULL;
    if (!x->enc_s || t < 0 || (size_t)t >= x->nb * x->k0) {
        PyErr_SetString(PyExc_IndexError, "triangular_backward_sum_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = tback_sum_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_triangular_backward_sum_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    tback *x = PyCapsule_GetPointer(capsule, TBACK_CAPSULE);
    if (!x) return NULL;
    if (!x->enc_s) {
        PyErr_SetString(PyExc_ValueError, "triangular_backward_sum_result: no sum");
        return NULL;
    }
    size_t slots = x->nb * x->n * x->k0 * (size_t)x->parts;
    unsigned char *fl = malloc(slots + 1), *md = malloc(slots * ENTRY_WIDTH + 1);
    if (!fl || !md) {
        free(fl);
        free(md);
        return PyErr_NoMemory();
    }
    for (size_t a = 0; a < slots; a++) {
        fl[a] = x->ent_s[a].flag;
        memcpy(md + a * ENTRY_WIDTH, x->ent_s[a].mid, ENTRY_WIDTH);
    }
    const void *const parts_out[] = {x->enc_s, fl, md};
    const size_t part_lengths[] = {slots * x->size, slots, slots * ENTRY_WIDTH};
    PyObject *res = bytes_tuple(3, parts_out, part_lengths, -1);
    free(fl);
    free(md);
    return res;
}

/* triangular_sum_bounds(r, r_big, tl, tl_big, f, ref, ref_big, of, out_layout, f64_layout, compute_layout, count, nb, cells, flush,
   rounding, overflow, e0, e1): the forward bound of the sum over copies, elements e0 .. e1 - 1 (parts) of the nb x cells */
static PyObject *py_triangular_sum_bounds(PyObject *self, PyObject *args) {
    PyObject *r_data, *t_data, *f_data, *ref_data, *of_data, *out_layout, *f64_layout, *c_layout;
    int r_big, t_big, ref_big, flush, rnd, ovf;
    Py_ssize_t count, nb, cells, e0, e1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpSSpSOOOnnnpiinn", &r_data, &r_big, &t_data, &t_big, &f_data, &ref_data, &ref_big, &of_data, &out_layout, &f64_layout,
                          &c_layout, &count, &nb, &cells, &flush, &rnd, &ovf, &e0, &e1))
        return NULL;
    partfmt out, f64, cf;
    bigint nn[6];
    for (int i = 0; i < 6; i++) big_init(&nn[i]);
    const unsigned char *rs, *ts, *fs, *refs, *os;
    Py_ssize_t rlen, tlen, flen, reflen, olen;
    PyObject *res = NULL;
    unsigned char *tol = NULL, *low = NULL, *high = NULL, *flags = NULL;
    if (partfmt_load(out_layout, &out, nn) || partfmt_load(f64_layout, &f64, nn + 2) || partfmt_load(c_layout, &cf, nn + 4) || data_load(r_data, &rs, &rlen) ||
        data_load(t_data, &ts, &tlen) || data_load(f_data, &fs, &flen) || data_load(ref_data, &refs, &reflen) || data_load(of_data, &os, &olen))
        goto done;
    size_t span = (size_t)(e1 - e0);
    if (count < 0 || nb < 0 || cells < 0 || e0 < 0 || e1 < e0 || e1 > nb * cells || olen != count * 8 || (size_t)rlen < (size_t)(count * cells) * part_size(&out) ||
        (size_t)tlen < (size_t)(count * cells) * part_size(&f64) || flen < count * cells || (size_t)reflen < (size_t)(nb * cells) * part_size(&out) ||
        cf.is_int) {
        PyErr_SetString(PyExc_ValueError, "triangular_sum_bounds: the data");
        goto done;
    }
    tol = malloc(span * part_size(&f64) + 1);
    low = malloc(span * part_size(&out) + 1);
    high = malloc(span * part_size(&out) + 1);
    flags = malloc(span + 1);
    int64_t *of = malloc((size_t)count * 8 + 8);
    if (!tol || !low || !high || !flags || !of) {
        free(of);
        PyErr_NoMemory();
        goto done;
    }
    memcpy(of, os, (size_t)count * 8);
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = tsum_bounds(tol, low, high, flags, (size_t)count, (size_t)nb, (size_t)cells, of, &out, &f64, &cf.f, flush, rnd, ovf, rs, r_big, ts, t_big, fs, refs,
                     ref_big, (size_t)e0, (size_t)e1);
    Py_END_ALLOW_THREADS
    free(of);
    if (rc) {
        error(rc);
        goto done;
    }
    const void *const parts_out[] = {tol, low, high, flags};
    const size_t part_lengths[] = {span * part_size(&f64), span * part_size(&out), span * part_size(&out), span};
    res = bytes_tuple(4, parts_out, part_lengths, -1);
done:
    free(tol);
    free(low);
    free(high);
    free(flags);
    for (int i = 0; i < 6; i++) big_free(&nn[i]);
    return res;
}

/* g from (shape, axes, ns, full, options) (tuples of ints: the array's shape, the transformed axes in order, their
   lengths, and the output array's lengths on them or None; and FFT_REAL_PARTS and FFT_WEIGHTED) with kind and the
   input's parts per element; 0, or -1 with a Python error set */
static int geom_load(PyObject *shape, PyObject *axes, PyObject *ns, PyObject *full, int options, int kind, int parts, fft_geom *g) {
    if (!PyTuple_Check(shape) || !PyTuple_Check(axes) || !PyTuple_Check(ns) || (full != Py_None && !PyTuple_Check(full))) {
        PyErr_SetString(PyExc_TypeError, "fft: shape, axes, ns, and full must be tuples");
        return -1;
    }
    Py_ssize_t ndim = PyTuple_Size(shape), d = PyTuple_Size(axes);
    size_t shp[FFT_MAX_DIMS], n[FFT_MAX_DIMS], fl[FFT_MAX_DIMS];
    int axv[FFT_MAX_DIMS], bad = ndim > FFT_MAX_DIMS || d > ndim || PyTuple_Size(ns) != d || (full != Py_None && PyTuple_Size(full) != d);
    for (Py_ssize_t i = 0; !bad && i < ndim; i++) {
        Py_ssize_t v = PyLong_AsSsize_t(PyTuple_GetItem(shape, i));
        bad = v < 0;
        shp[i] = (size_t)v;
    }
    for (Py_ssize_t a = 0; !bad && a < d; a++) {
        Py_ssize_t x = PyLong_AsSsize_t(PyTuple_GetItem(axes, a)), v = PyLong_AsSsize_t(PyTuple_GetItem(ns, a));
        bad = x < 0 || v < 1;
        axv[a] = (int)x;
        n[a] = (size_t)v;
        if (!bad && full != Py_None) {
            Py_ssize_t m = PyLong_AsSsize_t(PyTuple_GetItem(full, a));
            bad = m < 0;
            fl[a] = (size_t)m;
        }
    }
    if (PyErr_Occurred()) return -1;
    if (bad || fft_geom_init(g, (int)ndim, shp, (int)d, axv, n, full != Py_None ? fl : NULL, kind, parts, options)) {
        PyErr_SetString(PyExc_ValueError, "fft: the geometry");
        return -1;
    }
    return 0;
}

/* A tuple of n bytes objects copied from (data[k], lengths[k]), then the int last where last >= 0. Built without
   Py_BuildValue's "y#": a limited-API module built with Python 3.13's or newer headers calls the plain
   Py_BuildValue, which Python 3.10 to 3.12 refuse for '#' formats. */
static PyObject *bytes_tuple(int n, const void *const *data, const size_t *lengths, int last) {
    PyObject *out = PyTuple_New(n + (last >= 0));
    if (!out) return NULL;
    for (int k = 0; k < n; k++) {
        PyObject *b = PyBytes_FromStringAndSize((const char *)data[k], (Py_ssize_t)lengths[k]);
        if (!b || PyTuple_SetItem(out, k, b)) { /* PyTuple_SetItem takes b's reference, also on failure */
            Py_DECREF(out);
            return NULL;
        }
    }
    if (last >= 0) {
        PyObject *v = PyLong_FromLong(last);
        if (!v || PyTuple_SetItem(out, n, v)) {
            Py_DECREF(out);
            return NULL;
        }
    }
    return out;
}

/* fft_reference(data, layout, big_endian, shape, axes, ns, full, options, kind, parts, sign, norm, out_layout,
   rounding, overflow, start, b0, b1): the reference of blocks b0 .. b1 of a transform of kind `kind` (FFT_KIND_*) over
   the axes `axes` (lengths ns) of an array of shape `shape`, with a backward's output lengths and options (geom_load)
   (proofs/fft.md): (encodings, entry flags, entry midpoints, status) with the outputs block by block, row-major over
   the kept sizes, then the parts; status 1 where too few primes exist for the exact pass (no outputs then) */
static PyObject *py_fft_reference(PyObject *self, PyObject *args) {
    PyObject *data, *layout, *out_layout, *shape, *axes, *ns, *full;
    int big_endian, parts, kind, sign, norm, rnd, ovf, options;
    Py_ssize_t b0, b1;
    long long start;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOOOOiiiiiOiiLnn", &data, &layout, &big_endian, &shape, &axes, &ns, &full, &options, &kind, &parts, &sign, &norm,
                          &out_layout, &rnd, &ovf, &start, &b0, &b1))
        return NULL;
    partfmt f, out;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    const unsigned char *src;
    Py_ssize_t len;
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    fft_geom g;
    if (kind < FFT_KIND_C2C || kind > FFT_KIND_REAL || geom_load(shape, axes, ns, full, options, kind, parts, &g) || partfmt_load(layout, &f, nan) ||
        partfmt_load(out_layout, &out, nan + 2) || data_load(data, &src, &len))
        goto done;
    if (b0 < 0 || b1 < b0 || (size_t)b1 > g.B || (sign != 1 && sign != -1) || norm < FFT_NORM_ONE || norm > FFT_NORM_SQRT ||
        (size_t)len < g.inputs * (size_t)parts * part_size(&f)) {
        PyErr_SetString(PyExc_ValueError, "fft_reference: the data");
        goto done;
    }
    size_t slots = (size_t)(b1 - b0) * g.kept * (size_t)g.oparts, size = part_size(&out);
    enc = malloc(slots * size + 1);
    flags = malloc(slots + 1);
    mids = malloc(slots * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = fft_reference_blocks(enc, flags, mids, &f, src, big_endian, &g, sign, norm, &out.f, size, rnd, ovf, start, (size_t)b0, (size_t)b1);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_FFT_PRIMES) {
        const void *none[3] = {"", "", ""};
        const size_t zero[3] = {0, 0, 0};
        result = bytes_tuple(3, none, zero, 1);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {slots * size, slots, slots * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, 0);
done:
    free(enc);
    free(flags);
    free(mids);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* The operands of a quotient call: x and y (bytes, layout, big-endian), which must hold at least `count` parts each.
   -1 with a Python error on failure. */
static int quotient_operands(PyObject *x, PyObject *xl, PyObject *y, PyObject *yl, partfmt *px, partfmt *py, bigint nan[4],
                             const unsigned char **xs, const unsigned char **ys, size_t count) {
    Py_ssize_t xn, yn;
    if (partfmt_load(xl, px, nan) || partfmt_load(yl, py, nan + 2) || data_load(x, xs, &xn) || data_load(y, ys, &yn)) return -1;
    if ((size_t)xn < count * part_size(px) || (size_t)yn < count * part_size(py)) {
        PyErr_SetString(PyExc_ValueError, "quotient: the operands' data");
        return -1;
    }
    return 0;
}

/* quotient_reference(x, x_layout, x_big, y, y_layout, y_big, out_layout, rounding, overflow, parts, i0, i1): the
   reference of elements i0 .. i1 - 1 of x / y (proofs/divide.md), elementwise over real or integer values (parts 1) or
   over complex ones, whose two parts are read in turn (parts 2): (encodings, entry flags, entry midpoints), per part */
static PyObject *py_quotient_reference(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *y, *yl, *out_layout;
    int x_big, y_big, rnd, ovf, parts;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpSOpOiiinn", &x, &xl, &x_big, &y, &yl, &y_big, &out_layout, &rnd, &ovf, &parts, &i0, &i1)) return NULL;
    partfmt px, py, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *xs, *ys;
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || parts < 1 || parts > 2) {
        PyErr_SetString(PyExc_ValueError, "quotient_reference: the range");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 4) || quotient_operands(x, xl, y, yl, &px, &py, nan, &xs, &ys, (size_t)i1 * (size_t)parts)) goto done;
    size_t n = (size_t)(i1 - i0) * (size_t)parts, size = part_size(&out);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = (parts == 2 ? complex_quotient_reference : quotient_reference)(enc, flags, mids, &px, xs, x_big, &py, ys, y_big, (size_t)i0, (size_t)i1, &out.f,
                                                                          size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* data = the bytes of obj, which must hold at least `need` bytes, or NULL for None. -1 with a Python error on failure. */
static int optional_data(PyObject *obj, const unsigned char **data, size_t need, const char *what) {
    *data = NULL;
    if (obj == Py_None) return 0;
    Py_ssize_t len;
    if (data_load(obj, data, &len)) return -1;
    if ((size_t)len < need) {
        PyErr_SetString(PyExc_ValueError, what);
        return -1;
    }
    return 0;
}

/* quotient_backward_reference(which, parts, g, g_layout, g_big, x, x_layout, y, layout, big, width, reduction, out_layout,
   rounding, overflow, i0, i1): the reference of elements i0 .. i1 - 1 of a gradient of divide (which 0: grad_x, 1:
   grad_y), of reciprocal (which 2), of atan2(y, x) (which 3: grad_y, 4: grad_x; real), or of xlogy's and xlog1py's grad_y
   (which 5, 6; real), each the exact sum over its
   `width` consecutive copies in g, x and y (x and
   x_layout None where the term has none; x and y share byte order), a sum of `width` terms with reduction (proofs/divide.md,
   The backward): (encodings, entry flags, entry midpoints), per part */
static PyObject *py_quotient_backward_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *y, *layout, *out_layout;
    int which, parts, g_big, big, reduction, rnd, ovf;
    Py_ssize_t width, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpOOSOpnpOiinn", &which, &parts, &g, &gl, &g_big, &x, &xl, &y, &layout, &big, &width, &reduction, &out_layout, &rnd,
                          &ovf, &i0, &i1))
        return NULL;
    partfmt pg, px, pf, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *gs, *xs, *ys;
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || width < 0 || parts < 1 || parts > 2 || which < 0 || which > 6 || (which == 1 || which >= 3) != (x != Py_None) ||
        (x == Py_None) != (xl == Py_None) || (which >= 3 && parts != 1)) {
        PyErr_SetString(PyExc_ValueError, "quotient_backward_reference: the arguments");
        goto done;
    }
    size_t count = (size_t)i1 * (size_t)width * (size_t)parts;
    if (partfmt_load(out_layout, &out, nan + 4) || quotient_operands(g, gl, y, layout, &pg, &pf, nan, &gs, &ys, count))
        goto done;
    px = pf;
    if (x != Py_None && partfmt_load(xl, &px, nan + 6)) goto done;
    if (optional_data(x, &xs, count * part_size(&px), "quotient_backward_reference: x's data")) goto done;
    size_t n = (size_t)(i1 - i0) * (size_t)parts, size = part_size(&out);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = quotient_backward_reference(enc, flags, mids, which, parts, &pg, gs, g_big, &px, xs, big, &pf, ys, big, (size_t)width, reduction,
                                     (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* hypot_backward_reference(which, parts, g, g_layout, g_big, x, x_layout, y, layout, big, width, reduction, out_layout,
   rounding, overflow, i0, i1): quotient_backward_reference's arguments (parts 1) for hypot's gradients (which 0: grad_x,
   1: grad_y), each the exact sum over its `width` copies of g n / hypot(x, y) (proofs/reciprocal_trig.md, The backward) */
static PyObject *py_hypot_backward_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *y, *layout, *out_layout;
    int which, parts, g_big, big, reduction, rnd, ovf;
    Py_ssize_t width, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpSOSOpnpOiinn", &which, &parts, &g, &gl, &g_big, &x, &xl, &y, &layout, &big, &width, &reduction, &out_layout, &rnd,
                          &ovf, &i0, &i1))
        return NULL;
    partfmt pg, px, py, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *gs, *xs, *ys;
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || width < 0 || parts != 1 || which < 0 || which > 1) {
        PyErr_SetString(PyExc_ValueError, "hypot_backward_reference: the arguments");
        goto done;
    }
    size_t count = (size_t)i1 * (size_t)width;
    if (partfmt_load(out_layout, &out, nan + 4) || quotient_operands(g, gl, y, layout, &pg, &py, nan, &gs, &ys, count) || partfmt_load(xl, &px, nan + 6) ||
        optional_data(x, &xs, count * part_size(&px), "hypot_backward_reference: x's data"))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&out);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = hypot_backward_reference(enc, flags, mids, which, &pg, gs, g_big, &px, xs, big, &py, ys, big, (size_t)width, reduction, (size_t)i0, (size_t)i1,
                                  &out.f, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* xlogy_backward_reference(which, parts, g, g_layout, g_big, x, x_layout, y, layout, big, width, reduction, out_layout,
   rounding, overflow, i0, i1): quotient_backward_reference's arguments (parts 1) for xlogy's (which 0) and xlog1py's
   (which 1) grad_x, each the exact sum over its `width` copies of g log(z), z = y or 1 + y, with PyTorch's mask
   (proofs/xlogy.md, proofs/xlog1py.md, The backward) */
static PyObject *py_xlogy_backward_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *y, *layout, *out_layout;
    int which, parts, g_big, big, reduction, rnd, ovf;
    Py_ssize_t width, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpSOSOpnpOiinn", &which, &parts, &g, &gl, &g_big, &x, &xl, &y, &layout, &big, &width, &reduction, &out_layout, &rnd,
                          &ovf, &i0, &i1))
        return NULL;
    partfmt pg, px, py, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *gs, *xs, *ys;
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || width < 0 || parts != 1 || which < 0 || which > 1) {
        PyErr_SetString(PyExc_ValueError, "xlogy_backward_reference: the arguments");
        goto done;
    }
    size_t count = (size_t)i1 * (size_t)width;
    if (partfmt_load(out_layout, &out, nan + 4) || quotient_operands(g, gl, y, layout, &pg, &py, nan, &gs, &ys, count) || partfmt_load(xl, &px, nan + 6) ||
        optional_data(x, &xs, count * part_size(&px), "xlogy_backward_reference: x's data"))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&out);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = xlogy_backward_reference(enc, flags, mids, which, &pg, gs, g_big, &px, xs, big, &py, ys, big, (size_t)width, reduction, (size_t)i0, (size_t)i1,
                                  &out.f, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* logaddexp_backward_reference(which, parts, g, g_layout, g_big, x, x_layout, y, layout, big, width, reduction, out_layout,
   rounding, overflow, i0, i1): quotient_backward_reference's arguments (parts 1) for logaddexp's and logaddexp2's gradients
   (which 0, 1: logaddexp's grad_x and grad_y; 2, 3: logaddexp2's), each the exact sum over its `width` copies of
   g / (1 + B**k), k the other operand minus this one (proofs/logaddexp.md and proofs/logaddexp2.md, The backward) */
static PyObject *py_logaddexp_backward_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *y, *layout, *out_layout;
    int which, parts, g_big, big, reduction, rnd, ovf;
    Py_ssize_t width, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpSOSOpnpOiinn", &which, &parts, &g, &gl, &g_big, &x, &xl, &y, &layout, &big, &width, &reduction, &out_layout, &rnd,
                          &ovf, &i0, &i1))
        return NULL;
    partfmt pg, px, py, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *gs, *xs, *ys;
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || width < 0 || parts != 1 || which < 0 || which > 3) {
        PyErr_SetString(PyExc_ValueError, "logaddexp_backward_reference: the arguments");
        goto done;
    }
    size_t count = (size_t)i1 * (size_t)width;
    if (partfmt_load(out_layout, &out, nan + 4) || quotient_operands(g, gl, y, layout, &pg, &py, nan, &gs, &ys, count) || partfmt_load(xl, &px, nan + 6) ||
        optional_data(x, &xs, count * part_size(&px), "logaddexp_backward_reference: x's data"))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&out);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = logaddexp_backward_reference(enc, flags, mids, which, &pg, gs, g_big, &px, xs, big, &py, ys, big, (size_t)width, reduction, (size_t)i0, (size_t)i1,
                                  &out.f, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* quotient_bounds(x, x_layout, x_big, y, y_layout, y_big, x_radii, x_radii_big, y_radii, y_radii_big, x_marks, y_marks,
   compute_layout, held_layout, flush, out_layout, f64_layout, rounding, overflow, refs, w, parts, i0, i1,
   own_x_layout=None, own_y_layout=None): the bounds of elements i0 .. i1 - 1 (proofs/divide.md, The model), of real
   values (parts 1) or complex ones (parts 2): radii as float64 values and marks as a byte, one per part, each None for
   an exact operand; held_layout the format integer operands are converted to first, or None; refs the reference's
   encodings (little-endian); own_x_layout and own_y_layout the formats the operands were held in before a promotion,
   whose flush thresholds their reads take (None: the layouts they are passed in). (tolerances, lows, highs, flags) as
   bytes, per part */
static PyObject *py_quotient_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *y, *yl, *rx, *ry, *mx, *my, *compute_layout, *held_layout, *out_layout, *f64_layout, *refs, *own_x = Py_None, *own_y = Py_None;
    int x_big, y_big, rx_big, ry_big, flush, rnd, ovf, parts;
    long long w;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpSOpOpOpOOOOpOOiiSLinn|OO", &x, &xl, &x_big, &y, &yl, &y_big, &rx, &rx_big, &ry, &ry_big, &mx, &my, &compute_layout,
                          &held_layout, &flush, &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &parts, &i0, &i1, &own_x, &own_y))
        return NULL;
    partfmt px, py, own[2];
    bigint own_nan[4];
    for (int k = 0; k < 4; k++) big_init(&own_nan[k]);
    floatfmt compute, held, out, f64;
    bigint nan[12];
    for (int k = 0; k < 12; k++) big_init(&nan[k]);
    const unsigned char *xs, *ys, *rxs, *rys, *mxs, *mys, *rs;
    unsigned char *tols = NULL, *lows = NULL, *highs = NULL, *flags = NULL;
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (i0 < 0 || i1 < i0 || parts < 1 || parts > 2) {
        PyErr_SetString(PyExc_ValueError, "quotient_bounds: the range");
        goto done;
    }
    size_t count = (size_t)i1 * (size_t)parts, n = (size_t)(i1 - i0) * (size_t)parts;
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) || layout_load(f64_layout, &f64, nan + 8) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 10)) || quotient_operands(x, xl, y, yl, &px, &py, nan, &xs, &ys, count) ||
        optional_data(rx, &rxs, count * 8, "quotient_bounds: x's radii") || optional_data(ry, &rys, count * 8, "quotient_bounds: y's radii") ||
        optional_data(mx, &mxs, count, "quotient_bounds: x's marks") || optional_data(my, &mys, count, "quotient_bounds: y's marks") ||
        data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "quotient_bounds: the reference");
        goto done;
    }
    tols = malloc(n * 8 + 1);
    lows = malloc(n * size + 1);
    highs = malloc(n * size + 1);
    flags = malloc(n + 1);
    if (!tols || !lows || !highs || !flags) {
        PyErr_NoMemory();
        goto done;
    }
    /* the read thresholds of operands held in other formats than they are passed in (promoted ones) */
    if ((own_x != Py_None && partfmt_load(own_x, &own[0], own_nan)) || (own_y != Py_None && partfmt_load(own_y, &own[1], own_nan + 2))) goto done;
    const int64_t read_emin[2] = {part_flush_emin(own_x != Py_None ? &own[0] : &px, compute.emin), part_flush_emin(own_y != Py_None ? &own[1] : &py, compute.emin)};
    int rc;
    Py_BEGIN_ALLOW_THREADS
    if (parts == 2) {
        rc = complex_quotient_bounds(tols, lows, highs, flags, &px, xs, x_big, &py, ys, y_big, rxs, rx_big, rys, ry_big, mxs, mys, (size_t)i0, (size_t)i1,
                                     &compute, flush, &out, &f64, size, rnd, ovf, rs, w, read_emin);
    } else {
        rc = quotient_bounds(tols, lows, highs, flags, &px, xs, x_big, &py, ys, y_big, rxs, rx_big, rys, ry_big, mxs, mys, (size_t)i0, (size_t)i1, &compute,
                             held_layout != Py_None ? &held : NULL, flush, &out, &f64, size, rnd, ovf, rs, w, read_emin);
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {tols, lows, highs, flags};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    free(tols);
    free(lows);
    free(highs);
    free(flags);
    for (int k = 0; k < 12; k++) big_free(&nan[k]);
    for (int k = 0; k < 4; k++) big_free(&own_nan[k]);
    return result;
}

/* quotient_normal(x, x_layout, x_big, y, y_layout, y_big, compute_layout, held_layout, flush, out_layout, rounding,
   overflow, parts, i0, i1): the normal answer of elements i0 .. i1 - 1 (proofs/divide.md, The normal answer), of real
   values (parts 1) or complex ones (parts 2), as bytes */
static PyObject *py_quotient_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *y, *yl, *compute_layout, *held_layout, *out_layout;
    int x_big, y_big, flush, rnd, ovf, parts;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpSOpOOpOiiinn", &x, &xl, &x_big, &y, &yl, &y_big, &compute_layout, &held_layout, &flush, &out_layout, &rnd, &ovf,
                          &parts, &i0, &i1))
        return NULL;
    partfmt px, py;
    floatfmt compute, held, out;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    const unsigned char *xs, *ys;
    unsigned char *enc = NULL;
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || parts < 1 || parts > 2) {
        PyErr_SetString(PyExc_ValueError, "quotient_normal: the range");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 8)) ||
        quotient_operands(x, xl, y, yl, &px, &py, nan, &xs, &ys, (size_t)i1 * (size_t)parts))
        goto done;
    size_t n = (size_t)(i1 - i0) * (size_t)parts, size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    enc = malloc(n * size + 1);
    if (!enc) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    if (parts == 2) {
        rc = complex_quotient_normal(enc, &px, xs, x_big, &py, ys, y_big, (size_t)i0, (size_t)i1, &compute, flush, &out, size, rnd, ovf);
    } else {
        rc = quotient_normal(enc, &px, xs, x_big, &py, ys, y_big, (size_t)i0, (size_t)i1, &compute, held_layout != Py_None ? &held : NULL, flush, &out,
                             size, rnd, ovf);
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)enc, (Py_ssize_t)(n * size));
done:
    free(enc);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    return result;
}

/* The arguments every root call shares after its operands: the output buffers of n elements. */
typedef struct {
    unsigned char *a, *b, *c, *d;
} root_buffers;

static int root_alloc(root_buffers *o, size_t na, size_t nb, size_t nc, size_t nd) {
    o->a = malloc(na + 1);
    o->b = nb ? malloc(nb + 1) : NULL;
    o->c = nc ? malloc(nc + 1) : NULL;
    o->d = nd ? malloc(nd + 1) : NULL;
    if (!o->a || (nb && !o->b) || (nc && !o->c) || (nd && !o->d)) {
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

static void root_release(root_buffers *o) {
    free(o->a);
    free(o->b);
    free(o->c);
    free(o->d);
}

/* One operand of a root call: its bytes (at least count parts) and its parts' format. -1 with a Python error on failure. */
static int root_operand(PyObject *x, PyObject *layout, partfmt *px, bigint *nan, const unsigned char **xs, size_t count) {
    Py_ssize_t xn;
    if (partfmt_load(layout, px, nan) || data_load(x, xs, &xn)) return -1;
    if ((size_t)xn < count * part_size(px)) {
        PyErr_SetString(PyExc_ValueError, "root: the operand's data");
        return -1;
    }
    return 0;
}

/* root_reference(op, g, g_layout, g_big, x, x_layout, x_big, out_layout, rounding, overflow, i0, i1): the reference
   of elements i0 .. i1 - 1 of sqrt(x) (op 0) or 1 / sqrt(x) (op 1), with g None, or of that operation's backward
   (proofs/sqrt.md, proofs/rsqrt.md): (encodings, entry flags, entry midpoints) */
static PyObject *py_root_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *out_layout;
    int op, g_big, x_big, rnd, ovf;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOpSOpOiinn", &op, &g, &gl, &g_big, &x, &xl, &x_big, &out_layout, &rnd, &ovf, &i0, &i1)) return NULL;
    partfmt pg, px, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *gs = NULL, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || op < ROOT_SQRT || op > ROOT_RSQRT) {
        PyErr_SetString(PyExc_ValueError, "root_reference: the range or the operation");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, (size_t)i1) ||
        (g != Py_None && root_operand(g, gl, &pg, nan + 2, &gs, (size_t)i1)))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&out);
    if (root_alloc(&o, n * size, n, n * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = gs ? root_backward_reference(o.a, o.b, o.c, op, &pg, gs, g_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf)
            : root_reference(o.a, o.b, o.c, op, &px, xs, x_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* complex_root_reference: root_reference for complex arrays, whose layouts are their parts'; two parts per element */
static PyObject *py_complex_root_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *out_layout;
    int op, g_big, x_big, rnd, ovf;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOpSOpOiinn", &op, &g, &gl, &g_big, &x, &xl, &x_big, &out_layout, &rnd, &ovf, &i0, &i1)) return NULL;
    partfmt pg, px, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *gs = NULL, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || op < ROOT_SQRT || op > ROOT_RSQRT) {
        PyErr_SetString(PyExc_ValueError, "complex_root_reference: the range or the operation");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, 2 * (size_t)i1) ||
        (g != Py_None && root_operand(g, gl, &pg, nan + 2, &gs, 2 * (size_t)i1)))
        goto done;
    size_t n = 2 * (size_t)(i1 - i0), size = part_size(&out);
    if (root_alloc(&o, n * size, n, n * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = gs ? complex_root_backward_reference(o.a, o.b, o.c, op, &pg, gs, g_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf)
            : complex_root_reference(o.a, o.b, o.c, op, &px, xs, x_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* root_bounds(op, g, g_layout, g_big, x, x_layout, x_big, g_radii, g_radii_big, x_radii, x_radii_big, g_marks,
   x_marks, compute_layout, held_layout, flush, ulps_num, ulps_den, out_layout, f64_layout, rounding, overflow, refs,
   w, i0, i1): the bounds of elements i0 .. i1 - 1 of sqrt(x) (op 0), 1 / sqrt(x) in two steps (op 1) or by one
   library function (op 2), with g None, or of that model's backward (proofs/sqrt.md, proofs/rsqrt.md): radii as float64
   values and marks as a byte per element, each None for an exact operand; held_layout the format an integer x is
   converted to first, or None; refs the reference's encodings. (tolerances, lows, highs, flags) as bytes */
static PyObject *py_root_bounds(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *rg, *rx, *mg, *mx, *compute_layout, *held_layout, *out_layout, *f64_layout, *refs;
    int op, g_big, x_big, rg_big, rx_big, flush, rnd, ovf;
    long long w, un, ud;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOpSOpOpOpOOOOpLLOOiiSLnn", &op, &g, &gl, &g_big, &x, &xl, &x_big, &rg, &rg_big, &rx, &rx_big, &mg, &mx, &compute_layout,
                          &held_layout, &flush, &un, &ud, &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &i0, &i1))
        return NULL;
    partfmt pg, px;
    floatfmt compute, held, out, f64;
    bigint nan[12];
    for (int k = 0; k < 12; k++) big_init(&nan[k]);
    const unsigned char *gs = NULL, *xs, *rgs, *rxs, *mgs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (i0 < 0 || i1 < i0 || un < 1 || ud < 1 || op < ROOT_SQRT || op > ROOT_RSQRT_DIRECT) {
        PyErr_SetString(PyExc_ValueError, "root_bounds: the range, the ulps or the operation");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0);
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) || layout_load(f64_layout, &f64, nan + 8) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 10)) || root_operand(x, xl, &px, nan, &xs, count) ||
        (g != Py_None && root_operand(g, gl, &pg, nan + 2, &gs, count)) || optional_data(rg, &rgs, count * 8, "root_bounds: g's radii") ||
        optional_data(rx, &rxs, count * 8, "root_bounds: x's radii") || optional_data(mg, &mgs, count, "root_bounds: g's marks") ||
        optional_data(mx, &mxs, count, "root_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "root_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = gs ? root_backward_bounds(o.a, o.b, o.c, o.d, op, &pg, gs, g_big, &px, xs, x_big, rgs, rg_big, rxs, rx_big, mgs, mxs, (size_t)i0, (size_t)i1, &compute,
                                   flush, un, ud, &out, &f64, size, rnd, ovf, rs, w)
            : root_bounds(o.a, o.b, o.c, o.d, op, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1, &compute, held_layout != Py_None ? &held : NULL,
                          flush, un, ud, &out, &f64, size, rnd, ovf, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 12; k++) big_free(&nan[k]);
    return result;
}

/* estimate_bounds(op, x, x_layout, x_big, x_radii, x_radii_big, x_marks, flush, f64_layout, rounding, overflow, references,
   w, i0, i1): the bounds of elements i0 .. i1 - 1 of the vector path of PyTorch's Linux ARM bfloat16 reciprocal (op 0) or
   rsqrt (op 1) on a bfloat16 x (proofs/reciprocal.md, proofs/rsqrt.md): (tolerances, lows, highs, flags) */
static PyObject *py_estimate_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *f64_layout, *refs;
    int op, x_big, rx_big, flush, rnd, ovf;
    long long w;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOpOiiSLnn", &op, &x, &xl, &x_big, &rx, &rx_big, &mx, &flush, &f64_layout, &rnd, &ovf, &refs, &w, &i0, &i1))
        return NULL;
    partfmt px;
    floatfmt f64;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (i0 < 0 || i1 < i0 || op < ESTIMATE_RECIPROCAL || op > ESTIMATE_RSQRT) {
        PyErr_SetString(PyExc_ValueError, "estimate_bounds: the range or the operation");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0);
    if (layout_load(f64_layout, &f64, nan) || root_operand(x, xl, &px, nan + 2, &xs, count) ||
        optional_data(rx, &rxs, count * 8, "estimate_bounds: x's radii") || optional_data(mx, &mxs, count, "estimate_bounds: x's marks") ||
        data_load(refs, &rs, &rn))
        goto done;
    if (px.is_int || px.f.exp_bits != 8 || px.f.man_bits != 7) {
        PyErr_SetString(PyExc_ValueError, "estimate_bounds: x must be bfloat16");
        goto done;
    }
    if ((size_t)rn < count * 2) {
        PyErr_SetString(PyExc_ValueError, "estimate_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * 2, n * 2, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = estimate_bounds(o.a, o.b, o.c, o.d, op, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1, flush, &f64, rnd, ovf, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * 2, n * 2, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* estimate_values(op, x, x_big, flush, i0, i1): the vector path's values (bfloat16 encodings, little-endian) of
   elements i0 .. i1 - 1 of PyTorch's Linux ARM bfloat16 reciprocal (op 0) or rsqrt (op 1) on a bfloat16 x, as bytes */
static PyObject *py_estimate_values(PyObject *self, PyObject *args) {
    PyObject *x;
    int op, x_big, flush;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSppnn", &op, &x, &x_big, &flush, &i0, &i1)) return NULL;
    const unsigned char *xs;
    Py_ssize_t xn;
    if (data_load(x, &xs, &xn)) return NULL;
    if (i0 < 0 || i1 < i0 || (size_t)xn < (size_t)i1 * 2 || op < ESTIMATE_RECIPROCAL || op > ESTIMATE_RSQRT) {
        PyErr_SetString(PyExc_ValueError, "estimate_values: the range, the data or the operation");
        return NULL;
    }
    size_t n = (size_t)(i1 - i0);
    PyObject *result = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n * 2));
    if (!result) return NULL;
    char *raw = PyBytes_AsString(result);
    if (!raw) {
        Py_DECREF(result);
        return NULL;
    }
    unsigned char *enc = (unsigned char *)raw;
    Py_BEGIN_ALLOW_THREADS
    estimate_values(enc, op, xs, x_big, (size_t)i0, (size_t)i1, flush);
    Py_END_ALLOW_THREADS
    return result;
}

/* root_normal(op, g, g_layout, g_big, x, x_layout, x_big, compute_layout, held_layout, flush, out_layout, rounding,
   overflow, i0, i1): the normal answer of elements i0 .. i1 - 1 of sqrt(x) (op 0) or 1 / sqrt(x) (op 1), with g None,
   or of that operation's backward (proofs/sqrt.md, proofs/rsqrt.md), as bytes */
static PyObject *py_root_normal(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *compute_layout, *held_layout, *out_layout;
    int op, g_big, x_big, flush, rnd, ovf;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOpSOpOOpOiinn", &op, &g, &gl, &g_big, &x, &xl, &x_big, &compute_layout, &held_layout, &flush, &out_layout, &rnd,
                          &ovf, &i0, &i1))
        return NULL;
    partfmt pg, px;
    floatfmt compute, held, out;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    const unsigned char *gs = NULL, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || op < ROOT_SQRT || op > ROOT_RSQRT) {
        PyErr_SetString(PyExc_ValueError, "root_normal: the range or the operation");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 8)) || root_operand(x, xl, &px, nan, &xs, (size_t)i1) ||
        (g != Py_None && root_operand(g, gl, &pg, nan + 2, &gs, (size_t)i1)))
        goto done;
    size_t n = (size_t)(i1 - i0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = gs ? root_backward_normal(o.a, op, &pg, gs, g_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, flush, &out, size, rnd, ovf)
            : root_normal(o.a, op, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, held_layout != Py_None ? &held : NULL, flush, &out, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    return result;
}

/* sinpi's, cospi's, and tanpi's period u (proofs/trig_pi.md) into u[0] / u[1], from None (*has 0) or the tuple
   (negative, num, den) of u's sign and the magnitudes of its numerator and denominator as little-endian bytes, both
   nonzero. -1 with a Python error. */
static int period_load(dyad *u, int *has, PyObject *obj) {
    *has = 0;
    if (!obj || obj == Py_None) return 0;
    int neg;
    PyObject *num, *den;
    const unsigned char *d;
    Py_ssize_t n;
    if (!PyTuple_Check(obj) || !PyArg_ParseTuple(obj, "pSS", &neg, &num, &den)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "the period: a tuple (negative, num, den)");
        return -1;
    }
    for (int k = 0; k < 2; k++) {
        int rc;
        if (data_load(k ? den : num, &d, &n)) return -1;
        if ((rc = bytes_load(&u[k].m, d, (size_t)n, 0))) {
            error(rc);
            return -1;
        }
        u[k].e = 0;
        if (!u[k].m.n) {
            PyErr_SetString(PyExc_ValueError, "the period: a zero numerator or denominator");
            return -1;
        }
    }
    u[0].m.neg = neg;
    *has = 1;
    return 0;
}

/* logit's clamp bounds into c[0 .. count - 1], from None (*has 0) or a tuple (m_0, e_0, m_1, e_1, ...) of count
   nonnegative dyadic numbers m 2**e, each m its magnitude as little-endian bytes (proofs/logit.md): the reference's eps and
   1 - eps (count 2), the normal answer's readings of them (2), or the bounds' readings and the boxes of the two bounds,
   lower ends then upper ends (6). Each pair holds a lower value then a value not below it. -1 with a Python error. */
static int clamp_load(dyad *c, int count, int *has, PyObject *obj) {
    *has = 0;
    if (!obj || obj == Py_None) return 0;
    if (!PyTuple_Check(obj) || PyTuple_Size(obj) != 2 * count) {
        PyErr_SetString(PyExc_TypeError, "the clamp: a tuple of (magnitude bytes, exponent) pairs");
        return -1;
    }
    for (int k = 0; k < count; k++) {
        const unsigned char *d;
        Py_ssize_t n;
        int rc;
        long long e = PyLong_AsLongLong(PyTuple_GetItem(obj, 2 * k + 1));
        if (PyErr_Occurred() || data_load(PyTuple_GetItem(obj, 2 * k), &d, &n)) return -1;
        if ((rc = bytes_load(&c[k].m, d, (size_t)n, 0))) {
            error(rc);
            return -1;
        }
        c[k].e = e;
    }
    for (int k = 0; k < count; k += 2) {
        if (dyad_cmp(&c[k], &c[k + 1]) > 0) {
            PyErr_SetString(PyExc_ValueError, "the clamp: a pair's first value above its second");
            return -1;
        }
    }
    *has = 1;
    return 0;
}

/* The sequences' forward codes (each derivative's is one more), and the codes that take a parameter m 2**e: softplus's
   beta, and log_sigmoid's -1 */
static int sequence_forward(int fn) { return FN_IS_SEQUENCE(fn) && fn != FN_SINPIX && (fn - FN_SEQ_FIRST) % 2 == 0; }

static int param_count(int fn) { return fn == FN_SOFTPLUS || fn == FN_LOGSIGMOID ? 1 : fn == FN_ELU ? 3 : 0; }

#define PARAMS_MAX 4

/* A composition's parameters: m 2**e (none where m is 0, as softplus gives its beta), then the (m, e) pairs of extra, a
   tuple of ints (a zero m there is the parameter 0); elu's first, alpha, replaced by K = alpha scale, exactly */
static int params_load(dyad *params, int *count, long long pm, long long pe, PyObject *extra, int fn) {
    *count = 0;
    if (pm && dyad_set_si(&params[(*count)++], pm, pe)) {
        PyErr_NoMemory();
        return -1;
    }
    if (!extra || extra == Py_None) return 0;
    if (!PyTuple_Check(extra) || PyTuple_Size(extra) % 2 || PyTuple_Size(extra) / 2 + *count > PARAMS_MAX) {
        PyErr_SetString(PyExc_ValueError, "the parameters: a tuple of (m, e) pairs");
        return -1;
    }
    for (Py_ssize_t k = 0; k < PyTuple_Size(extra); k += 2) {
        long long m = PyLong_AsLongLong(PyTuple_GetItem(extra, k)), e = PyLong_AsLongLong(PyTuple_GetItem(extra, k + 1));
        if (PyErr_Occurred()) return -1;
        if (dyad_set_si(&params[(*count)++], m, e)) {
            PyErr_NoMemory();
            return -1;
        }
    }
    if (fn == FN_ELU && *count == 3 && dyad_mul_exact(&params[0], &params[0], &params[1])) {
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

/* function_reference(fn, g, g_layout, g_big, x, x_layout, x_big, out_layout, rounding, overflow, cap, i0, i1[, m, e]): the
   reference of elements i0 .. i1 - 1 of the elementary function fn of x (0 exp, 1 log, 2 expm1, 3 log1p), with g None, or
   of its gradient (proofs/exp.md, proofs/log.md): (encodings, entry flags, entry midpoints), or the index of an
   element that the precision cap left undecided. softplus takes its beta as m 2**e (m != 0), sinpi, cospi, and tanpi
   their period after it (m 0), as period_load reads it, and logit its clamp bounds there (or None), as clamp_load reads
   them. */
static PyObject *py_function_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *out_layout;
    int fn, g_big, x_big, rnd, ovf;
    long long cap, pm = 0, pe = 0;
    PyObject *opt = NULL;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOpSOpOiiLnn|LLO", &fn, &g, &gl, &g_big, &x, &xl, &x_big, &out_layout, &rnd, &ovf, &cap, &i0, &i1, &pm, &pe, &opt))
        return NULL;
    partfmt pg, px, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    dyad params[PARAMS_MAX], pu[2];
    for (int k = 0; k < PARAMS_MAX; k++) dyad_init(&params[k]);
    dyad_init(&pu[0]);
    dyad_init(&pu[1]);
    int count = 0, has = 0;
    const unsigned char *gs = NULL, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    int activation = (fn >= FN_GELU && fn <= FN_SOFTPLUS) || sequence_forward(fn);
    if (FN_IS_TRIGPI(fn) ? period_load(pu, &has, opt) : fn == FN_LOGIT ? clamp_load(pu, 2, &has, opt) : params_load(params, &count, pm, pe, opt, fn))
        goto done;
    if (i0 < 0 || i1 < i0 || fn < 0 || (fn >= FN_COUNT && !activation && !FN_IS_REAL(fn) && !(fn > FN_PSI_BASE && fn <= FN_PSI_BASE + FN_PSI_MAX)) || cap < 1 ||
        (FN_IS_TRIGPI(fn) ? !has : has && fn != FN_LOGIT) || param_count(fn) != count) {
        if (PyErr_Occurred()) goto done;
        PyErr_SetString(PyExc_ValueError, "function_reference: the range, the function, the cap or the parameter");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, (size_t)i1) ||
        (g != Py_None && root_operand(g, gl, &pg, nan + 2, &gs, (size_t)i1)))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&out), at = 0;
    if (root_alloc(&o, n * size, n, n * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = function_reference(o.a, o.b, o.c, fn, &pg, gs, g_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf, cap,
                            count ? params : has ? pu : NULL, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    for (int k = 0; k < PARAMS_MAX; k++) dyad_free(&params[k]);
    dyad_free(&pu[0]);
    dyad_free(&pu[1]);
    return result;
}

/* function_bounds(fn, x, x_layout, x_big, x_radii, x_radii_big, x_marks, compute_layout, held_layout, flush,
   ulps_num, ulps_den, out_layout, f64_layout, rounding, overflow, refs, w, cap, i0, i1): the bounds of elements
   i0 .. i1 - 1 of the elementary function fn of x (proofs/exp.md, proofs/log.md): radii as float64 values and marks
   as a byte per element, each None for an exact operand; held_layout the format an integer x is converted to first,
   or None; refs the reference's encodings. (tolerances, lows, highs, flags) as bytes, or the index of an element
   that the precision cap left undecided; period, after i1, sinpi's, cospi's, and tanpi's (period_load), or for FN_LOGITC
   logit's clamp (clamp_load's six) */
static PyObject *py_function_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *compute_layout, *held_layout, *out_layout, *f64_layout, *refs;
    int fn, x_big, rx_big, flush, rnd, ovf;
    long long w, un, ud, cap;
    PyObject *period = NULL;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOOOpLLOOiiSLLnn|O", &fn, &x, &xl, &x_big, &rx, &rx_big, &mx, &compute_layout, &held_layout, &flush, &un, &ud,
                          &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &cap, &i0, &i1, &period))
        return NULL;
    partfmt px;
    floatfmt compute, held, out, f64;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    dyad pu[6];
    for (int k = 0; k < 6; k++) dyad_init(&pu[k]);
    int has = 0, clamp = fn == FN_LOGITC;
    if (clamp ? clamp_load(pu, 6, &has, period) : period_load(pu, &has, period)) goto done;
    if ((FN_IS_TRIGPI(fn) || clamp) != has || i0 < 0 || i1 < i0 || un < 1 || ud < 1 || fn < 0 ||
        (fn >= FN_COUNT && !FN_IS_REAL(fn) && !(fn > FN_PSI_BASE && fn <= FN_PSI_BASE + FN_PSI_MAX)) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "function_bounds: the range, the ulps, the function or the cap");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 8)) || root_operand(x, xl, &px, nan, &xs, count) ||
        optional_data(rx, &rxs, count * 8, "function_bounds: x's radii") || optional_data(mx, &mxs, count, "function_bounds: x's marks") ||
        data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "function_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = function_bounds(o.a, o.b, o.c, o.d, fn, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1, &compute, held_layout != Py_None ? &held : NULL,
                         flush, un, ud, &out, &f64, size, rnd, ovf, rs, w, has ? pu : NULL, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    for (int k = 0; k < 6; k++) dyad_free(&pu[k]);
    return result;
}

/* function_gradient_normal(fn, g, g_layout, g_big, x, x_layout, x_big, compute_layout, flush, out_layout, rounding,
   overflow, cap, i0, i1[, period]): the normal answer of erf's or erfc's default gradient for elements i0 .. i1 - 1, as bytes, or
   the index of an element that the precision cap left undecided */
static PyObject *py_function_gradient_normal(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *compute_layout, *out_layout;
    int fn, g_big, x_big, flush, rnd, ovf;
    long long cap;
    PyObject *period = NULL;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpSOpOpOiiLnn|O", &fn, &g, &gl, &g_big, &x, &xl, &x_big, &compute_layout, &flush, &out_layout, &rnd, &ovf, &cap, &i0, &i1, &period))
        return NULL;
    partfmt pg, px;
    floatfmt compute, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *gs, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    dyad pu[2];
    dyad_init(&pu[0]);
    dyad_init(&pu[1]);
    int has = 0;
    if (period_load(pu, &has, period)) goto done;
    if (FN_IS_TRIGPI(fn) != has || i0 < 0 || i1 < i0 || (fn != FN_ERF && fn != FN_ERFC && fn != FN_ERFCX && !function_product_model(fn)) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "function_gradient_normal: the range, the function or the cap");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) || root_operand(g, gl, &pg, nan, &gs, count) ||
        root_operand(x, xl, &px, nan + 2, &xs, count))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = function_gradient_normal(o.a, fn, &pg, gs, g_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, flush, &out, size, rnd, ovf, has ? pu : NULL, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    dyad_free(&pu[0]);
    dyad_free(&pu[1]);
    return result;
}

/* activation_bounds(fn, beta_m, beta_e, g, g_layout, g_big, g_radii, g_radii_big, g_marks, x, x_layout, x_big, x_radii,
   x_radii_big, x_marks, compute_layout, flush, ulps_num, ulps_den, out_layout, f64_layout, rounding, overflow, refs, w, cap,
   i0, i1): the bounds of elements i0 .. i1 - 1 of the composition fn's default model (FN_GELU, FN_GELUT, FN_SILU,
   FN_SOFTPLUS with beta = beta_m 2**beta_e), with g None, or of its default gradient (proofs/gelu.md, proofs/silu.md,
   proofs/softplus.md): (tolerances, lows, highs, flags) as bytes, or the index of an element that the precision cap left
   undecided */
static PyObject *py_activation_bounds(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *rg, *mg, *x, *xl, *rx, *mx, *compute_layout, *out_layout, *f64_layout, *refs;
    int fn, g_big, rg_big, x_big, rx_big, flush, rnd, ovf;
    long long pm, pe, w, un, ud, cap;
    PyObject *extra = NULL;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iLLOOpOpOSOpOpOOpLLOOiiSLLnn|O", &fn, &pm, &pe, &g, &gl, &g_big, &rg, &rg_big, &mg, &x, &xl, &x_big, &rx, &rx_big, &mx,
                          &compute_layout, &flush, &un, &ud, &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &cap, &i0, &i1, &extra))
        return NULL;
    partfmt pg, px;
    floatfmt compute, out, f64;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    dyad params[PARAMS_MAX];
    for (int k = 0; k < PARAMS_MAX; k++) dyad_init(&params[k]);
    int nparams = 0;
    const unsigned char *gs = NULL, *rgs = NULL, *mgs = NULL, *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (params_load(params, &nparams, pm, pe, extra, fn)) goto done;
    if (i0 < 0 || i1 < i0 || un < 1 || ud < 1 || ((fn < FN_GELU || fn > FN_SOFTPLUS) && !sequence_forward(fn)) || param_count(fn) != nparams || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "activation_bounds: the range, the ulps, the function, its parameter or the cap");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) || layout_load(f64_layout, &f64, nan + 8) ||
        root_operand(x, xl, &px, nan + 2, &xs, count) || optional_data(rx, &rxs, count * 8, "activation_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "activation_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    if (g != Py_None && (root_operand(g, gl, &pg, nan, &gs, count) || optional_data(rg, &rgs, count * 8, "activation_bounds: g's radii") ||
                         optional_data(mg, &mgs, count, "activation_bounds: g's marks")))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "activation_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    const dyad *bp = nparams ? params : NULL;
    Py_BEGIN_ALLOW_THREADS
    rc = gs ? activation_gradient_bounds(o.a, o.b, o.c, o.d, fn, bp, &pg, gs, g_big, rgs, rg_big, mgs, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0,
                                         (size_t)i1, &compute, flush, un, ud, &out, &f64, size, rnd, ovf, rs, w, cap, &at)
            : activation_bounds(o.a, o.b, o.c, o.d, fn, bp, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1, &compute, flush, un, ud, &out, &f64,
                                size, rnd, ovf, rs, w, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    for (int k = 0; k < PARAMS_MAX; k++) dyad_free(&params[k]);
    return result;
}

/* activation_normal(fn, beta_m, beta_e, g, g_layout, g_big, x, x_layout, x_big, compute_layout, flush, out_layout, rounding,
   overflow, cap, i0, i1): the normal answer of the composition fn's default model, with g None, or of its default
   gradient, for elements i0 .. i1 - 1, as bytes, or the index of an element that the precision cap left undecided */
static PyObject *py_activation_normal(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *compute_layout, *out_layout;
    int fn, g_big, x_big, flush, rnd, ovf;
    long long pm, pe, cap;
    PyObject *extra = NULL;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iLLOOpSOpOpOiiLnn|O", &fn, &pm, &pe, &g, &gl, &g_big, &x, &xl, &x_big, &compute_layout, &flush, &out_layout, &rnd, &ovf,
                          &cap, &i0, &i1, &extra))
        return NULL;
    partfmt pg, px;
    floatfmt compute, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    dyad params[PARAMS_MAX];
    for (int k = 0; k < PARAMS_MAX; k++) dyad_init(&params[k]);
    int nparams = 0;
    const unsigned char *gs = NULL, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (params_load(params, &nparams, pm, pe, extra, fn)) goto done;
    if (i0 < 0 || i1 < i0 || ((fn < FN_GELU || fn > FN_SOFTPLUS) && !sequence_forward(fn)) || param_count(fn) != nparams || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "activation_normal: the range, the function, its parameter or the cap");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) || root_operand(x, xl, &px, nan + 2, &xs, count) ||
        (g != Py_None && root_operand(g, gl, &pg, nan, &gs, count)))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = activation_normal(o.a, fn, nparams ? params : NULL, &pg, gs, g_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, flush, &out, size, rnd, ovf, cap,
                           &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    for (int k = 0; k < PARAMS_MAX; k++) dyad_free(&params[k]);
    return result;
}

/* erf_polynomial_bounds(x, x_layout, x_big, x_radii, x_radii_big, x_marks, compute_layout, flush, exp_ulps_num,
   exp_ulps_den, out_layout, f64_layout, rounding, overflow, refs, w, i0, i1): the bounds of erf's `polynomial` method for
   elements i0 .. i1 - 1 (proofs/erf.md), as (tolerances, lows, highs, flags) bytes */
static PyObject *py_erf_polynomial_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *compute_layout, *out_layout, *f64_layout, *refs;
    int x_big, rx_big, flush, rnd, ovf;
    long long w, un, ud;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOpOOpLLOOiiSLnn", &x, &xl, &x_big, &rx, &rx_big, &mx, &compute_layout, &flush, &un, &ud, &out_layout, &f64_layout, &rnd,
                          &ovf, &refs, &w, &i0, &i1))
        return NULL;
    partfmt px;
    floatfmt compute, out, f64;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (i0 < 0 || i1 < i0 || un < 1 || ud < 1) {
        PyErr_SetString(PyExc_ValueError, "erf_polynomial_bounds: the range or the ulps");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        root_operand(x, xl, &px, nan, &xs, count) || optional_data(rx, &rxs, count * 8, "erf_polynomial_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "erf_polynomial_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "erf_polynomial_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = erf_polynomial_bounds(o.a, o.b, o.c, o.d, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1, &compute, flush, un, ud, &out, &f64, size, rnd,
                               ovf, rs, w, &at);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* erfcx_squared_bounds(x, x_layout, x_big, x_radii, x_radii_big, x_marks, compute_layout, flush, exp_ulps_num,
   exp_ulps_den, fit_ulps_num, fit_ulps_den, out_layout, f64_layout, rounding, overflow, refs, w, i0, i1): the bounds of
   erfcx's `squared` method for elements i0 .. i1 - 1 (proofs/erfcx.md), as (tolerances, lows, highs, flags) bytes */
static PyObject *py_erfcx_squared_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *compute_layout, *out_layout, *f64_layout, *refs;
    int x_big, rx_big, flush, rnd, ovf;
    long long w, un, ud, fn_, fd;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOpOOpLLLLOOiiSLnn", &x, &xl, &x_big, &rx, &rx_big, &mx, &compute_layout, &flush, &un, &ud, &fn_, &fd, &out_layout,
                          &f64_layout, &rnd, &ovf, &refs, &w, &i0, &i1))
        return NULL;
    partfmt px;
    floatfmt compute, out, f64;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (i0 < 0 || i1 < i0 || un < 1 || ud < 1 || fn_ < 1 || fd < 1) {
        PyErr_SetString(PyExc_ValueError, "erfcx_squared_bounds: the range or the ulps");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        root_operand(x, xl, &px, nan, &xs, count) || optional_data(rx, &rxs, count * 8, "erfcx_squared_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "erfcx_squared_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "erfcx_squared_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = erfcx_squared_bounds(o.a, o.b, o.c, o.d, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1, &compute, flush, un, ud, fn_, fd, &out, &f64,
                              size, rnd, ovf, rs, w, &at);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* function_gradient_bounds(fn, g, g_layout, g_big, g_radii, g_radii_big, g_marks, x, x_layout, x_big, x_radii,
   x_radii_big, x_marks, compute_layout, flush, ulps_num, ulps_den, out_layout, f64_layout, rounding, overflow, refs, w,
   cap, i0, i1[, period]): the bounds of erf's or erfc's default gradient fl(g D) for elements i0 .. i1 - 1 (proofs/erf.md), as
   (tolerances, lows, highs, flags) bytes, or the index of an element that the precision cap left undecided */
static PyObject *py_function_gradient_bounds(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *rg, *mg, *x, *xl, *rx, *mx, *compute_layout, *out_layout, *f64_layout, *refs;
    int fn, g_big, rg_big, x_big, rx_big, flush, rnd, ovf;
    long long w, un, ud, cap;
    PyObject *period = NULL;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOSOpOpOOpLLOOiiSLLnn|O", &fn, &g, &gl, &g_big, &rg, &rg_big, &mg, &x, &xl, &x_big, &rx, &rx_big, &mx,
                          &compute_layout, &flush, &un, &ud, &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &cap, &i0, &i1, &period))
        return NULL;
    partfmt pg, px;
    floatfmt compute, out, f64;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    const unsigned char *gs, *rgs, *mgs, *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    dyad pu[2];
    dyad_init(&pu[0]);
    dyad_init(&pu[1]);
    int has = 0;
    if (period_load(pu, &has, period)) goto done;
    if (FN_IS_TRIGPI(fn) != has || i0 < 0 || i1 < i0 || un < 1 || ud < 1 || (fn != FN_ERF && fn != FN_ERFC && fn != FN_ERFCX && !function_product_model(fn)) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "function_gradient_bounds: the range, the ulps, the function or the cap");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) || layout_load(f64_layout, &f64, nan + 8) ||
        root_operand(g, gl, &pg, nan, &gs, count) || root_operand(x, xl, &px, nan + 2, &xs, count) ||
        optional_data(rg, &rgs, count * 8, "function_gradient_bounds: g's radii") || optional_data(mg, &mgs, count, "function_gradient_bounds: g's marks") ||
        optional_data(rx, &rxs, count * 8, "function_gradient_bounds: x's radii") || optional_data(mx, &mxs, count, "function_gradient_bounds: x's marks") ||
        data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "function_gradient_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = function_gradient_bounds(o.a, o.b, o.c, o.d, fn, &pg, gs, g_big, rgs, rg_big, mgs, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1,
                                  &compute, flush, un, ud, &out, &f64, size, rnd, ovf, rs, w, has ? pu : NULL, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    dyad_free(&pu[0]);
    dyad_free(&pu[1]);
    return result;
}

/* The two-operand functions (proofs/regularized_gamma.md, proofs/pow.md): fn a forward's code (FN_IGP, FN_IGQ, FN_POW) or,
   with a gradient g, a derivative's (FN_DIGP, FN_DIGQ, FN_DPOWX, FN_DPOWY) */
static int binary_fn_ok(int fn, int gradient) {
    return gradient ? fn == FN_DIGP || fn == FN_DIGQ || fn == FN_DPOWX || fn == FN_DPOWY || fn == FN_DLOGADDEXP || fn == FN_DLOGADDEXP2
                    : fn == FN_IGP || fn == FN_IGQ || fn == FN_POW || fn == FN_ATAN2 || fn == FN_HYPOT || fn == FN_XLOGY || fn == FN_XLOG1PY ||
                          fn == FN_LOGADDEXP || fn == FN_LOGADDEXP2;
}

/* binary_reference(fn, g, g_layout, g_big, a, a_layout, a_big, x, x_layout, x_big, out_layout, rounding, overflow, cap, i0, i1):
   the reference of elements i0 .. i1 - 1 of fn at (a, x), or with g (not None) of g times the derivative fn */
static PyObject *py_binary_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *a, *al, *x, *xl, *out_layout;
    int fn, g_big, a_big, x_big, rnd, ovf;
    long long cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOpSOpSOpOiiLnn", &fn, &g, &gl, &g_big, &a, &al, &a_big, &x, &xl, &x_big, &out_layout, &rnd, &ovf, &cap, &i0, &i1))
        return NULL;
    partfmt pg, pa, px, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *gs = NULL, *as, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || !binary_fn_ok(fn, g != Py_None) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "binary_reference: the range, the function or the cap");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 6) || root_operand(a, al, &pa, nan, &as, (size_t)i1) || root_operand(x, xl, &px, nan + 2, &xs, (size_t)i1) ||
        (g != Py_None && root_operand(g, gl, &pg, nan + 4, &gs, (size_t)i1)))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&out), at = 0;
    if (root_alloc(&o, n * size, n, n * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = binary_reference(o.a, o.b, o.c, fn, &pg, gs, g_big, &pa, as, a_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* binary_bounds(fn, options, a, a_layout, a_big, a_radii, a_radii_big, a_marks, x, x_layout, x_big, x_radii, x_radii_big, x_marks,
   compute_layout, held_layout, flush, ulps_num, ulps_den, out_layout, f64_layout, rounding, overflow, refs, w, cap, i0, i1):
   the bounds of elements i0 .. i1 - 1 of fn, as function_bounds' */
static PyObject *py_binary_bounds(PyObject *self, PyObject *args) {
    PyObject *a, *al, *ra, *ma, *x, *xl, *rx, *mx, *compute_layout, *held_layout, *out_layout, *f64_layout, *refs;
    int fn, options, a_big, ra_big, x_big, rx_big, flush, rnd, ovf;
    long long w, un, ud, cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpOpOSOpOpOOOpLLOOiiSLLnn", &fn, &options, &a, &al, &a_big, &ra, &ra_big, &ma, &x, &xl, &x_big, &rx, &rx_big, &mx,
                          &compute_layout, &held_layout, &flush, &un, &ud, &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &cap, &i0, &i1))
        return NULL;
    partfmt pa, px;
    floatfmt compute, held, out, f64;
    bigint nan[12];
    for (int k = 0; k < 12; k++) big_init(&nan[k]);
    const unsigned char *as, *ras, *mas, *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (i0 < 0 || i1 < i0 || un < 1 || ud < 1 || !binary_fn_ok(fn, 0) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "binary_bounds: the range, the ulps, the function or the cap");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) || layout_load(f64_layout, &f64, nan + 8) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 10)) || root_operand(a, al, &pa, nan, &as, count) ||
        root_operand(x, xl, &px, nan + 2, &xs, count) || optional_data(ra, &ras, count * 8, "binary_bounds: a's radii") ||
        optional_data(ma, &mas, count, "binary_bounds: a's marks") || optional_data(rx, &rxs, count * 8, "binary_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "binary_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "binary_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = binary_function_bounds(o.a, o.b, o.c, o.d, fn, options, &pa, as, a_big, ras, ra_big, mas, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1,
                                &compute, held_layout != Py_None ? &held : NULL, flush, un, ud, &out, &f64, size, rnd, ovf, rs, w, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 12; k++) big_free(&nan[k]);
    return result;
}

/* binary_normal(fn, a, a_layout, a_big, x, x_layout, x_big, compute_layout, held_layout, flush, out_layout, rounding, overflow,
   cap, i0, i1): the normal answer of elements i0 .. i1 - 1 of fn */
static PyObject *py_binary_normal(PyObject *self, PyObject *args) {
    PyObject *a, *al, *x, *xl, *compute_layout, *held_layout, *out_layout;
    int fn, a_big, x_big, flush, rnd, ovf;
    long long cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpSOpOOpOiiLnn", &fn, &a, &al, &a_big, &x, &xl, &x_big, &compute_layout, &held_layout, &flush, &out_layout, &rnd, &ovf,
                          &cap, &i0, &i1))
        return NULL;
    partfmt pa, px;
    floatfmt compute, held, out;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    const unsigned char *as, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || !binary_fn_ok(fn, 0) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "binary_normal: the range, the function or the cap");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 8)) || root_operand(a, al, &pa, nan, &as, (size_t)i1) ||
        root_operand(x, xl, &px, nan + 2, &xs, (size_t)i1))
        goto done;
    size_t n = (size_t)(i1 - i0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8, at = 0;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = binary_normal(o.a, fn, &pa, as, a_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, held_layout != Py_None ? &held : NULL, flush, &out, size,
                       rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    return result;
}

/* xlogy_bounds(which, fn, options, a, a_layout, a_big, a_radii, a_radii_big, a_marks, y, y_layout, y_big, y_radii, y_radii_big,
   y_marks, m, m_layout, m_big, m_radii, m_radii_big, m_marks, compute_layout, held_layout, flush, ulps_num, ulps_den, out_layout,
   f64_layout, rounding, overflow, refs, w, cap, i0, i1): the bounds of elements i0 .. i1 - 1 of xlogy's or xlog1py's chains
   (fn FN_XLOGY, FN_XLOG1PY), as the C's xlogy_bounds; m and its layout None for no mask */
static PyObject *py_xlogy_bounds(PyObject *self, PyObject *args) {
    PyObject *a, *al, *ra, *ma, *y, *yl, *ry, *my, *m, *ml, *rm, *mm, *compute_layout, *held_layout, *out_layout, *f64_layout, *refs;
    int which, fn, options, a_big, ra_big, y_big, ry_big, m_big, rm_big, flush, rnd, ovf;
    long long w, un, ud, cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiiSOpOpOSOpOpOOOpOpOOOpLLOOiiSLLnn", &which, &fn, &options, &a, &al, &a_big, &ra, &ra_big, &ma, &y, &yl, &y_big, &ry,
                          &ry_big, &my, &m, &ml, &m_big, &rm, &rm_big, &mm, &compute_layout, &held_layout, &flush, &un, &ud, &out_layout, &f64_layout,
                          &rnd, &ovf, &refs, &w, &cap, &i0, &i1))
        return NULL;
    partfmt pa, py, pm;
    floatfmt compute, held, out, f64;
    bigint nan[14];
    for (int k = 0; k < 14; k++) big_init(&nan[k]);
    const unsigned char *as, *ras, *mas, *ys, *rys, *mys, *ms = NULL, *rms = NULL, *mms = NULL, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (i0 < 0 || i1 < i0 || un < 1 || ud < 1 || (fn != FN_XLOGY && fn != FN_XLOG1PY) || which < 0 || which > 1 || cap < 1 ||
        (which == XLOGY_GRAD_Y && m == Py_None)) {
        PyErr_SetString(PyExc_ValueError, "xlogy_bounds: the range, the ulps, the function or the cap");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) || layout_load(f64_layout, &f64, nan + 8) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 10)) || root_operand(a, al, &pa, nan, &as, count) ||
        root_operand(y, yl, &py, nan + 2, &ys, count) || (m != Py_None && root_operand(m, ml, &pm, nan + 12, &ms, count)) ||
        optional_data(ra, &ras, count * 8, "xlogy_bounds: a's radii") || optional_data(ma, &mas, count, "xlogy_bounds: a's marks") ||
        optional_data(ry, &rys, count * 8, "xlogy_bounds: y's radii") || optional_data(my, &mys, count, "xlogy_bounds: y's marks") ||
        (m != Py_None && (optional_data(rm, &rms, count * 8, "xlogy_bounds: m's radii") || optional_data(mm, &mms, count, "xlogy_bounds: m's marks"))) ||
        data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "xlogy_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = xlogy_bounds(o.a, o.b, o.c, o.d, which, fn, options, &pa, as, a_big, ras, ra_big, mas, &py, ys, y_big, rys, ry_big, mys, m != Py_None ? &pm : NULL,
                      ms, m_big, rms, rm_big, mms, (size_t)i0, (size_t)i1, &compute, held_layout != Py_None ? &held : NULL, flush, un, ud, &out, &f64, size,
                      rnd, ovf, rs, w, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 14; k++) big_free(&nan[k]);
    return result;
}

/* xlogy_normal(which, fn, a, a_layout, a_big, y, y_layout, y_big, m, m_layout, m_big, compute_layout, held_layout, flush, out_layout,
   rounding, overflow, cap, i0, i1): the normal answer of elements i0 .. i1 - 1 of xlogy's or xlog1py's chains, as xlogy_bounds' */
static PyObject *py_xlogy_normal(PyObject *self, PyObject *args) {
    PyObject *a, *al, *y, *yl, *m, *ml, *compute_layout, *held_layout, *out_layout;
    int which, fn, a_big, y_big, m_big, flush, rnd, ovf;
    long long cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpSOpOOpOOpOiiLnn", &which, &fn, &a, &al, &a_big, &y, &yl, &y_big, &m, &ml, &m_big, &compute_layout, &held_layout,
                          &flush, &out_layout, &rnd, &ovf, &cap, &i0, &i1))
        return NULL;
    partfmt pa, py, pm;
    floatfmt compute, held, out;
    bigint nan[12];
    for (int k = 0; k < 12; k++) big_init(&nan[k]);
    const unsigned char *as, *ys, *ms = NULL;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || (fn != FN_XLOGY && fn != FN_XLOG1PY) || which < 0 || which > 1 || cap < 1 || (which == XLOGY_GRAD_Y && m == Py_None)) {
        PyErr_SetString(PyExc_ValueError, "xlogy_normal: the range, the function or the cap");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(out_layout, &out, nan + 6) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 8)) || root_operand(a, al, &pa, nan, &as, (size_t)i1) ||
        root_operand(y, yl, &py, nan + 2, &ys, (size_t)i1) || (m != Py_None && root_operand(m, ml, &pm, nan + 10, &ms, (size_t)i1)))
        goto done;
    size_t n = (size_t)(i1 - i0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8, at = 0;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = xlogy_normal(o.a, which, fn, &pa, as, a_big, &py, ys, y_big, m != Py_None ? &pm : NULL, ms, m_big, (size_t)i0, (size_t)i1, &compute,
                      held_layout != Py_None ? &held : NULL, flush, &out, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 12; k++) big_free(&nan[k]);
    return result;
}

/* binary_gradient_bounds(fn, g, g_layout, g_big, g_radii, g_radii_big, g_marks, a, ..., x, ..., compute_layout, flush, ulps_num,
   ulps_den, out_layout, f64_layout, rounding, overflow, refs, w, cap, i0, i1[, formula, log_num, log_den, mid_layout]): the bounds of a
   two-operand function's default gradient (fn its derivative), or with formula pow's formula in y at base boxes reaching 0, its
   intermediate steps rounded to mid_layout's format */
static PyObject *py_binary_gradient_bounds(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *rg, *mg, *a, *al, *ra, *ma, *x, *xl, *rx, *mx, *compute_layout, *out_layout, *f64_layout, *refs, *mid_layout = NULL;
    int fn, g_big, rg_big, a_big, ra_big, x_big, rx_big, flush, rnd, ovf, formula = 0;
    long long w, un, ud, cap, ln = 1, ld = 1;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOSOpOpOSOpOpOOpLLOOiiSLLnn|iLLO", &fn, &g, &gl, &g_big, &rg, &rg_big, &mg, &a, &al, &a_big, &ra, &ra_big, &ma, &x,
                          &xl, &x_big, &rx, &rx_big, &mx, &compute_layout, &flush, &un, &ud, &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &cap, &i0,
                          &i1, &formula, &ln, &ld, &mid_layout))
        return NULL;
    partfmt pg, pa, px;
    floatfmt compute, out, f64, mid;
    bigint nan[14];
    for (int k = 0; k < 14; k++) big_init(&nan[k]);
    const unsigned char *gs, *rgs, *mgs, *as, *ras, *mas, *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (i0 < 0 || i1 < i0 || un < 1 || ud < 1 || ln < 1 || ld < 1 || !binary_fn_ok(fn, 1) || cap < 1 || formula < 0 || formula > 1 ||
        (formula && (fn != FN_DPOWY || !mid_layout))) {
        PyErr_SetString(PyExc_ValueError, "binary_gradient_bounds: the range, the ulps, the function, the cap or the formula");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 6) || layout_load(out_layout, &out, nan + 8) || layout_load(f64_layout, &f64, nan + 10) ||
        root_operand(g, gl, &pg, nan, &gs, count) || root_operand(a, al, &pa, nan + 2, &as, count) || root_operand(x, xl, &px, nan + 4, &xs, count) ||
        optional_data(rg, &rgs, count * 8, "binary_gradient_bounds: g's radii") || optional_data(mg, &mgs, count, "binary_gradient_bounds: g's marks") ||
        optional_data(ra, &ras, count * 8, "binary_gradient_bounds: a's radii") || optional_data(ma, &mas, count, "binary_gradient_bounds: a's marks") ||
        optional_data(rx, &rxs, count * 8, "binary_gradient_bounds: x's radii") || optional_data(mx, &mxs, count, "binary_gradient_bounds: x's marks") ||
        data_load(refs, &rs, &rn) || (formula && layout_load(mid_layout, &mid, nan + 12)))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "binary_gradient_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = binary_gradient_bounds(o.a, o.b, o.c, o.d, fn, &pg, gs, g_big, rgs, rg_big, mgs, &pa, as, a_big, ras, ra_big, mas, &px, xs, x_big, rxs, rx_big,
                                mxs, (size_t)i0, (size_t)i1, &compute, flush, un, ud, &out, &f64, size, rnd, ovf, rs, w, cap, formula, ln, ld,
                                formula ? &mid : NULL, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 14; k++) big_free(&nan[k]);
    return result;
}

/* binary_gradient_normal(fn, g, g_layout, g_big, a, a_layout, a_big, x, x_layout, x_big, compute_layout, flush, out_layout,
   rounding, overflow, cap, i0, i1): the normal answer of a two-operand function's default gradient */
static PyObject *py_binary_gradient_normal(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *a, *al, *x, *xl, *compute_layout, *out_layout;
    int fn, g_big, a_big, x_big, flush, rnd, ovf;
    long long cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpSOpSOpOpOiiLnn", &fn, &g, &gl, &g_big, &a, &al, &a_big, &x, &xl, &x_big, &compute_layout, &flush, &out_layout, &rnd,
                          &ovf, &cap, &i0, &i1))
        return NULL;
    partfmt pg, pa, px;
    floatfmt compute, out;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    const unsigned char *gs, *as, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || !binary_fn_ok(fn, 1) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "binary_gradient_normal: the range, the function or the cap");
        goto done;
    }
    size_t count = (size_t)i1, n = (size_t)(i1 - i0), at = 0;
    if (layout_load(compute_layout, &compute, nan + 6) || layout_load(out_layout, &out, nan + 8) || root_operand(g, gl, &pg, nan, &gs, count) ||
        root_operand(a, al, &pa, nan + 2, &as, count) || root_operand(x, xl, &px, nan + 4, &xs, count))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = binary_gradient_normal(o.a, fn, &pg, gs, g_big, &pa, as, a_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, flush, &out, size, rnd, ovf, cap,
                                &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    return result;
}

/* function_normal(fn, x, x_layout, x_big, compute_layout, held_layout, flush, out_layout, rounding, overflow, cap,
   i0, i1[, period]): the normal answer of elements i0 .. i1 - 1 of the elementary function fn of x, as bytes, or the index
   of an element that the precision cap left undecided; period sinpi's, cospi's, and tanpi's (period_load), or for
   FN_LOGITC logit's clamp (clamp_load's two) */
static PyObject *py_function_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *compute_layout, *held_layout, *out_layout;
    int fn, x_big, flush, rnd, ovf;
    long long cap;
    PyObject *period = NULL;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOOpOiiLnn|O", &fn, &x, &xl, &x_big, &compute_layout, &held_layout, &flush, &out_layout, &rnd, &ovf, &cap, &i0, &i1, &period))
        return NULL;
    partfmt px;
    floatfmt compute, held, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    dyad pu[2];
    dyad_init(&pu[0]);
    dyad_init(&pu[1]);
    int has = 0, clamp = fn == FN_LOGITC;
    if (clamp ? clamp_load(pu, 2, &has, period) : period_load(pu, &has, period)) goto done;
    if ((FN_IS_TRIGPI(fn) || clamp) != has || i0 < 0 || i1 < i0 || fn < 0 ||
        (fn >= FN_COUNT && !FN_IS_REAL(fn) && !(fn > FN_PSI_BASE && fn <= FN_PSI_BASE + FN_PSI_MAX)) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "function_normal: the range, the function or the cap");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 6)) || root_operand(x, xl, &px, nan, &xs, (size_t)i1))
        goto done;
    size_t n = (size_t)(i1 - i0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8, at = 0;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = function_normal(o.a, fn, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, held_layout != Py_None ? &held : NULL, flush, &out, size, rnd, ovf,
                         has ? pu : NULL, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    dyad_free(&pu[0]);
    dyad_free(&pu[1]);
    return result;
}

/* eps as the dyadic m 2**e (a Python float's exact value, as_integer_ratio gives it). -1 with a Python error on failure. */
static int eps_dyad(dyad *r, long long m, long long e) {
    int rc = dyad_set_si(r, m, m ? e : 0);
    if (rc) error(rc);
    return rc ? -1 : 0;
}

/* norm_reference(mode, x, x_layout, x_big, n, w, b, wb_big, per_row, mean, var, eps_m, eps_e, out_layout, rounding,
   overflow, r0, r1): the reference of rows r0 .. r1 - 1 of n elements of a normalization (mode 0 rms, 1 centered, 2 given
   statistics; proofs/rms_norm.md, proofs/layer_norm.md, proofs/batch_norm.md), an output per element. w and b are
   the weight and the bias in x's format, each None for none, per element of the row or with per_row per row; mean
   and var the given statistics per row (mode 2); eps the dyadic eps_m 2**eps_e. (encodings, entry flags, entry
   midpoints) */
static PyObject *py_norm_reference(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *w, *b, *mean, *var, *out_layout;
    int mode, x_big, wb_big, per_row, rnd, ovf;
    long long eps_m, eps_e;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpnOOppOOLLOiinn", &mode, &x, &xl, &x_big, &n, &w, &b, &wb_big, &per_row, &mean, &var, &eps_m, &eps_e, &out_layout, &rnd,
                          &ovf, &r0, &r1))
        return NULL;
    partfmt px, out;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    dyad e;
    dyad_init(&e);
    const unsigned char *xs, *ws, *bs, *ms, *vs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (r0 < 0 || r1 < r0 || n < 0 || mode < 0 || mode >= NORM_MODES || (mode == NORM_GIVEN) != (mean != Py_None && var != Py_None)) {
        PyErr_SetString(PyExc_ValueError, "norm_reference: the range, the mode or the statistics");
        goto done;
    }
    size_t rows = (size_t)r1, len = (size_t)n;
    if (partfmt_load(out_layout, &out, nan + 2) || root_operand(x, xl, &px, nan, &xs, rows * len) || eps_dyad(&e, eps_m, eps_e)) goto done;
    size_t item = part_size(&px), per = per_row ? rows : len;
    if (optional_data(w, &ws, per * item, "norm_reference: the weight") || optional_data(b, &bs, per * item, "norm_reference: the bias") ||
        optional_data(mean, &ms, rows * item, "norm_reference: the mean") || optional_data(var, &vs, rows * item, "norm_reference: the variance"))
        goto done;
    size_t count = (size_t)(r1 - r0) * len, size = part_size(&out);
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = norm_reference(o.a, o.b, o.c, mode, &px, xs, x_big, (size_t)r0, (size_t)r1, len, &px, ws, wb_big, bs, wb_big, per_row, ms, vs, wb_big, &e, &out.f,
                        size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    dyad_free(&e);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* norm_running_reference(variance, x, x_layout, x_big, n, running, running_big, mom_m, mom_e, out_layout, rounding,
   overflow, r0, r1): batch_norm's new running mean (variance false) or running variance of channels r0 .. r1 - 1 of
   n elements (proofs/batch_norm.md, The running statistics), from the given statistic per channel in x's format
   and the momentum mom_m 2**mom_e. (encodings, entry flags, entry midpoints) */
static PyObject *py_norm_running_reference(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *running, *out_layout;
    int variance, x_big, running_big, rnd, ovf;
    long long mom_m, mom_e;
    Py_ssize_t n, r0, r1, group = 1; /* rows an output averages: instance_norm's samples of a channel */
    (void)self;
    if (!PyArg_ParseTuple(args, "pSOpnSpLLOiinn|n", &variance, &x, &xl, &x_big, &n, &running, &running_big, &mom_m, &mom_e, &out_layout, &rnd, &ovf, &r0,
                          &r1, &group))
        return NULL;
    partfmt px, out;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    dyad mom;
    dyad_init(&mom);
    const unsigned char *xs, *rs;
    Py_ssize_t rn;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (r0 < 0 || r1 < r0 || n < 1 || group < 1) {
        PyErr_SetString(PyExc_ValueError, "norm_running_reference: the range");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 2) || root_operand(x, xl, &px, nan, &xs, (size_t)r1 * (size_t)group * (size_t)n) || data_load(running, &rs, &rn) ||
        eps_dyad(&mom, mom_m, mom_e))
        goto done;
    if ((size_t)rn < (size_t)r1 * part_size(&px)) {
        PyErr_SetString(PyExc_ValueError, "norm_running_reference: the running statistic");
        goto done;
    }
    size_t count = (size_t)(r1 - r0), size = part_size(&out);
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = norm_running_reference(o.a, o.b, o.c, variance, &px, xs, x_big, (size_t)r0, (size_t)r1, (size_t)n, rs, running_big, &mom, &out.f, size, rnd, ovf,
                                (size_t)group);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    dyad_free(&mom);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

#define NORM_ROWS_CAPSULE "exactref._c.norm_rows"

static void norm_rows_destroy(PyObject *capsule) {
    norm_rows *s = PyCapsule_GetPointer(capsule, NORM_ROWS_CAPSULE);
    if (!s) return;
    norm_rows_free(s);
    free(s);
}

/* norm_rows(rows): the rows' denominators and sums that a normalization's per-column weight gradients share
   (norm_gradient_reference's which 1 and 2), as a capsule that norm_rows_fill fills */
static PyObject *py_norm_rows(PyObject *self, PyObject *args) {
    Py_ssize_t rows;
    (void)self;
    if (!PyArg_ParseTuple(args, "n", &rows)) return NULL;
    if (rows < 0) {
        PyErr_SetString(PyExc_ValueError, "norm_rows: the rows");
        return NULL;
    }
    norm_rows *s = malloc(sizeof *s);
    if (!s) return PyErr_NoMemory();
    int rc = norm_rows_init(s, (size_t)rows);
    PyObject *out = rc ? error(rc) : PyCapsule_New(s, NORM_ROWS_CAPSULE, norm_rows_destroy);
    if (!out) {
        if (!rc) norm_rows_free(s);
        free(s);
    }
    return out;
}

/* norm_rows_fill(rows, mode, x, x_layout, x_big, n, eps_m, eps_e, r0, r1): rows r0 .. r1 - 1 of a norm_rows capsule,
   from x (its rows of n) with eps the dyadic eps_m 2**eps_e */
static PyObject *py_norm_rows_fill(PyObject *self, PyObject *args) {
    PyObject *so, *x, *xl;
    int mode, x_big;
    long long eps_m, eps_e;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OiSOpnLLnn", &so, &mode, &x, &xl, &x_big, &n, &eps_m, &eps_e, &r0, &r1)) return NULL;
    norm_rows *s = PyCapsule_GetPointer(so, NORM_ROWS_CAPSULE);
    if (!s) return NULL;
    partfmt px;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    dyad e;
    dyad_init(&e);
    const unsigned char *xs;
    PyObject *result = NULL;
    if (r0 < 0 || r1 < r0 || (size_t)r1 > s->rows || n < 0 || mode < 0 || mode == NORM_GIVEN || mode >= NORM_MODES) {
        PyErr_SetString(PyExc_ValueError, "norm_rows_fill: the range or the mode");
        goto done;
    }
    if (root_operand(x, xl, &px, nan, &xs, s->rows * (size_t)n) || eps_dyad(&e, eps_m, eps_e)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = norm_rows_fill(s, mode, &px, xs, x_big, (size_t)r0, (size_t)r1, (size_t)n, &e);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    result = Py_NewRef(Py_None);
done:
    dyad_free(&e);
    big_free(&nan[0]);
    big_free(&nan[1]);
    return result;
}

/* norm_gradient_reference(mode, which, x, x_layout, x_big, g, g_big, rows, n, w, wb_big, per_row, mean, var, eps_m, eps_e,
   out_layout, rounding, overflow, only, i0, i1, shared): the reference of a normalization's gradients for the
   output's gradient g (rows of n, in x's format). which 0: the input's, for rows i0 .. i1 - 1, an output per
   element. which 1: the weight's, an output per row i0 .. i1 - 1 with per_row, else per element i0 .. i1 - 1 of the
   row, summed over all `rows` rows: (encodings, entry flags, entry midpoints), and for the sums a fourth part with a
   1 for each element that one enclosure left undecided. which 2: those elements decided exactly, an output for each
   element j of the row with only[j] set (only: n bytes), in order. shared: the rows' norm_rows capsule, filled, for
   the sums (which 1 without per_row, and 2), else None */
static PyObject *py_norm_gradient_reference(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *g, *w, *mean, *var, *out_layout, *so;
    int mode, which, x_big, g_big, wb_big, per_row, rnd, ovf;
    long long eps_m, eps_e;
    Py_ssize_t rows, n, i0, i1;
    PyObject *only;
    Py_ssize_t span = 1; /* the row's elements an output column of the weight's gradient sums (group_norm: H W) */
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpSpnnOppOOLLOiiOnnO|n", &mode, &which, &x, &xl, &x_big, &g, &g_big, &rows, &n, &w, &wb_big, &per_row, &mean, &var, &eps_m,
                          &eps_e, &out_layout, &rnd, &ovf, &only, &i0, &i1, &so, &span))
        return NULL;
    const norm_rows *shared = NULL;
    int sums = which == 2 || (which == 1 && !per_row);
    if (sums && !(shared = PyCapsule_GetPointer(so, NORM_ROWS_CAPSULE))) return NULL;
    partfmt px, out;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    dyad e;
    dyad_init(&e);
    const unsigned char *xs, *gs, *ws, *ms, *vs;
    Py_ssize_t gn;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t limit = which == 0 || per_row ? rows : (span > 0 ? n / span : 0);
    if (span < 1 || n % span || (span > 1 && (which == 0 || per_row)) || i0 < 0 || i1 < i0 || i1 > limit || n < 0 || rows < 0 || mode < 0 ||
        mode >= NORM_MODES || which < 0 || which > 2 || (mode == NORM_GIVEN && var == Py_None) || (which == 2) != (only != Py_None) ||
        (which == 2 && (per_row || !PyBytes_Check(only) || PyBytes_Size(only) != n / span)) || (shared && shared->rows != (size_t)rows)) {
        PyErr_SetString(PyExc_ValueError, "norm_gradient_reference: the range, the mode, the statistics or the elements");
        goto done;
    }
    size_t total = (size_t)rows * (size_t)n, len = (size_t)n;
    if (partfmt_load(out_layout, &out, nan + 2) || root_operand(x, xl, &px, nan, &xs, total) || data_load(g, &gs, &gn) ||
        eps_dyad(&e, eps_m, eps_e))
        goto done;
    size_t item = part_size(&px), per = per_row ? (size_t)rows : len;
    if ((size_t)gn < total * item) {
        PyErr_SetString(PyExc_ValueError, "norm_gradient_reference: the gradient");
        goto done;
    }
    if (optional_data(w, &ws, per * item, "norm_gradient_reference: the weight") ||
        optional_data(mean, &ms, (size_t)rows * item, "norm_gradient_reference: the mean") ||
        optional_data(var, &vs, (size_t)rows * item, "norm_gradient_reference: the variance"))
        goto done;
    size_t count = (size_t)(i1 - i0) * (which == 0 ? len : 1), size = part_size(&out);
    const unsigned char *chosen = which == 2 ? (const unsigned char *)PyBytes_AsString(only) : NULL;
    if (which == 2) {
        count = 0;
        for (size_t j = 0; j < len / (size_t)span; j++) count += chosen[j] != 0;
    }
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, which == 1 && !per_row ? count : 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    if (which == 0)
        rc = norm_gradient_reference(o.a, o.b, o.c, mode, &px, xs, x_big, gs, g_big, (size_t)i0, (size_t)i1, len, &px, ws, wb_big, per_row, vs, wb_big, &e,
                                     &out.f, size, rnd, ovf);
    else if (which == 1)
        rc = norm_weight_gradient_reference(o.a, o.b, o.c, mode, &px, xs, x_big, gs, g_big, shared, len, per_row, (size_t)i0, (size_t)i1, &px, ms, vs,
                                            wb_big, &e, &out.f, size, rnd, ovf, o.d, (size_t)span);
    else
        rc = norm_weight_gradient_exact(o.a, o.b, o.c, mode, &px, xs, x_big, gs, g_big, shared, len, chosen, &out.f, size, rnd, ovf, (size_t)span);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {count * size, count, count * ENTRY_WIDTH, count};
    result = bytes_tuple(which == 1 && !per_row ? 4 : 3, parts_out, lengths, -1);
done:
    root_release(&o);
    dyad_free(&e);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* complex_logsumexp_reference(x, x_layout, x_big, n, out_layout, rounding, overflow, cap, r0, r1): the reference of rows
   r0 .. r1 - 1 of n complex elements of logsumexp, two parts per row (proofs/logsumexp.md, Complex inputs):
   (encodings, entry flags, entry midpoints); or the index of an element of a row that the precision cap left
   undecided; or -1 less the index of an element where a row has a non-finite element that is not a real part of
   -inf beside a finite imaginary part, or no kept element */
static PyObject *py_complex_logsumexp_reference(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *out_layout;
    int x_big, rnd, ovf;
    long long cap;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnOiiLnn", &x, &xl, &x_big, &n, &out_layout, &rnd, &ovf, &cap, &r0, &r1)) return NULL;
    partfmt px, out;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (r0 < 0 || r1 < r0 || n < 0 || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "complex_logsumexp_reference: the range or the cap");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 2) || root_operand(x, xl, &px, nan, &xs, 2 * (size_t)r1 * (size_t)n)) goto done;
    size_t count = 2 * (size_t)(r1 - r0), size = part_size(&out), at = 0;
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_logsumexp_reference(o.a, o.b, o.c, &px, xs, x_big, (size_t)r0, (size_t)r1, (size_t)n, &out.f, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED || rc == EXACTREF_DOMAIN) {
        result = PyLong_FromSsize_t(rc == EXACTREF_UNDECIDED ? (Py_ssize_t)at : -1 - (Py_ssize_t)at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* complex_logsumexp_gradient_reference(g, g_layout, g_big, x, x_layout, x_big, n, out_layout, rounding, overflow, cap, r0,
   r1): the reference of logsumexp's gradient for rows r0 .. r1 - 1 of n complex elements and one complex g per row,
   two parts per element; the returns as complex_logsumexp_reference's */
static PyObject *py_complex_logsumexp_gradient_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *out_layout;
    int g_big, x_big, rnd, ovf;
    long long cap;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpSOpnOiiLnn", &g, &gl, &g_big, &x, &xl, &x_big, &n, &out_layout, &rnd, &ovf, &cap, &r0, &r1)) return NULL;
    partfmt pg, px, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *gs, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (r0 < 0 || r1 < r0 || n < 0 || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "complex_logsumexp_gradient_reference: the range or the cap");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, 2 * (size_t)r1 * (size_t)n) ||
        root_operand(g, gl, &pg, nan + 2, &gs, 2 * (size_t)r1))
        goto done;
    size_t count = 2 * (size_t)(r1 - r0) * (size_t)n, size = part_size(&out), at = 0;
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_logsumexp_gradient_reference(o.a, o.b, o.c, &pg, gs, g_big, &px, xs, x_big, (size_t)r0, (size_t)r1, (size_t)n, &out.f, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED || rc == EXACTREF_DOMAIN) {
        result = PyLong_FromSsize_t(rc == EXACTREF_UNDECIDED ? (Py_ssize_t)at : -1 - (Py_ssize_t)at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* complex_logsumexp_bounds(method, x, x_layout, x_big, x_radii, x_radii_big, x_marks, n, compute_layout, flush, units,
   out_layout, f64_layout, rounding, overflow, refs, w, r0, r1): the bounds of rows r0 .. r1 - 1 of n complex elements
   of logsumexp with log's method (0 the standard, 1 hypot, 2 sqrt_sum), two parts per row; the other arguments as
   complex_function_bounds takes them. (tolerances, lows, highs, flags) as bytes */
static PyObject *py_complex_logsumexp_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *compute_layout, *units, *out_layout, *f64_layout, *refs;
    int method, x_big, rx_big, flush, rnd, ovf;
    long long w;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOnOpO!OOiiSLnn", &method, &x, &xl, &x_big, &rx, &rx_big, &mx, &n, &compute_layout, &flush, &PyTuple_Type, &units,
                          &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &r0, &r1))
        return NULL;
    partfmt px;
    floatfmt compute, out, f64;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    int64_t u[2 * L_COUNT];
    int ok = method >= 0 && method < 3 && r0 >= 0 && r1 >= r0 && n >= 0 && PyTuple_Size(units) == 2 * L_COUNT;
    for (int k = 0; ok && k < 2 * L_COUNT; k++) {
        u[k] = PyLong_AsLongLong(PyTuple_GetItem(units, k));
        if (PyErr_Occurred()) goto done;
        ok = u[k] >= 1;
    }
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "complex_logsumexp_bounds: the range, the ulps or the method");
        goto done;
    }
    size_t count = 2 * (size_t)r1 * (size_t)n, total = 2 * (size_t)(r1 - r0);
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        root_operand(x, xl, &px, nan, &xs, count) || optional_data(rx, &rxs, count * 8, "complex_logsumexp_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "complex_logsumexp_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < 2 * (size_t)r1 * size) {
        PyErr_SetString(PyExc_ValueError, "complex_logsumexp_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, total * 8, total * size, total * size, total)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_logsumexp_bounds(o.a, o.b, o.c, o.d, method, &px, xs, x_big, rxs, rx_big, mxs, (size_t)r0, (size_t)r1, (size_t)n, &compute, flush, u, &out,
                                  &f64, size, rnd, ovf, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {total * 8, total * size, total * size, total};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* softmax_reference(kind, x, x_layout, x_big, g, g_layout, g_big, n, out_layout, rounding, overflow, cap, r0, r1):
   the reference of rows r0 .. r1 - 1 of n elements of logsumexp (kind 0; an output per row), of softmax (1), of
   log_softmax (2), of log_softmax's gradient (3; g holds rows of n) or of logsumexp's (4; g holds a value per row), an
   output per element
   (proofs/softmax.md, proofs/log_softmax.md, proofs/logsumexp.md): (encodings, entry flags, entry midpoints), or the
   index of an element that the precision cap left undecided */
static PyObject *py_softmax_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *out_layout;
    int kind, g_big, x_big, rnd, ovf;
    long long cap;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOOpnOiiLnn", &kind, &x, &xl, &x_big, &g, &gl, &g_big, &n, &out_layout, &rnd, &ovf, &cap, &r0, &r1)) return NULL;
    partfmt pg, px, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *gs = NULL, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    int gradient = kind == SM_GRAD_LOG_SOFTMAX || kind == SM_GRAD_LOGSUMEXP;
    if (r0 < 0 || r1 < r0 || n < 0 || kind < SM_LOGSUMEXP || kind >= SM_KINDS || cap < 1 || gradient != (g != Py_None)) {
        PyErr_SetString(PyExc_ValueError, "softmax_reference: the range, the kind, the gradient or the cap");
        goto done;
    }
    size_t rows = (size_t)r1, len = (size_t)n;
    if (partfmt_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, rows * len) ||
        (gradient && root_operand(g, gl, &pg, nan + 2, &gs, kind == SM_GRAD_LOGSUMEXP ? rows : rows * len)))
        goto done;
    size_t count = (size_t)(r1 - r0) * (kind == SM_LOGSUMEXP ? 1 : len), size = part_size(&out), at = 0;
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = softmax_reference(o.a, o.b, o.c, kind, &px, xs, x_big, &pg, gs, g_big, (size_t)r0, (size_t)r1, len, &out.f, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* loss_weight_sum(w, w_layout, w_big, m): the exact sum W of the m values w by IEEE 754's rules, as the value (kind,
   neg, (m, e)) that loss_quotient takes (proofs/losses.md, The references' kernel, (b)) */
static PyObject *py_loss_weight_sum(PyObject *self, PyObject *args) {
    PyObject *w, *wl;
    int w_big;
    Py_ssize_t m;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpn", &w, &wl, &w_big, &m)) return NULL;
    partfmt pw;
    bigint nan[2];
    for (int k = 0; k < 2; k++) big_init(&nan[k]);
    value W;
    value_init(&W);
    const unsigned char *ws;
    Py_ssize_t wn;
    PyObject *result = NULL;
    if (m < 0 || partfmt_load(wl, &pw, nan) || data_load(w, &ws, &wn)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "loss_weight_sum: the weights");
        goto done;
    }
    if ((size_t)wn < (size_t)m * part_size(&pw)) {
        PyErr_SetString(PyExc_ValueError, "loss_weight_sum: the weights");
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = loss_weight_sum(&W, &pw, ws, w_big, (size_t)m);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    PyObject *pair = dyad_store(&W.v, 0);
    if (pair) {
        result = Py_BuildValue("(iiO)", W.kind, W.neg, pair);
        Py_DECREF(pair);
    }
done:
    dyad_free(&W.v);
    for (int k = 0; k < 2; k++) big_free(&nan[k]);
    return result;
}

static int value_load(PyObject *tuple, value *v);

/* loss_quotient(a, a_layout, a_big, b, b_layout, b_big, starts, W, negate, out_layout, rounding, overflow, o0, o1):
   outputs o0 .. o1 - 1 of S_o / W, S_o the exact sum of a_t b_t over the pairs t from starts[o] to starts[o + 1]
   (native int64 values; negated with negate) by IEEE 754's rules and W the weights' sum as loss_weight_sum gives it
   (proofs/losses.md, The references' kernel, (a) and (b)): (encodings, entry flags, entry midpoints) */
static PyObject *py_loss_quotient(PyObject *self, PyObject *args) {
    PyObject *a, *al, *b, *bl, *starts, *w_obj, *out_layout;
    int a_big, b_big, negate, rnd, ovf;
    Py_ssize_t o0, o1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpSOpSOpOiinn", &a, &al, &a_big, &b, &bl, &b_big, &starts, &w_obj, &negate, &out_layout, &rnd, &ovf, &o0, &o1))
        return NULL;
    partfmt pa, pb, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    value W;
    value_init(&W);
    const unsigned char *as, *bs, *ss;
    Py_ssize_t an, bn, sn;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (o0 < 0 || o1 < o0) {
        PyErr_SetString(PyExc_ValueError, "loss_quotient: the range");
        goto done;
    }
    if (partfmt_load(al, &pa, nan) || partfmt_load(bl, &pb, nan + 2) || partfmt_load(out_layout, &out, nan + 4) || data_load(a, &as, &an) ||
        data_load(b, &bs, &bn) || data_load(starts, &ss, &sn) || value_load(w_obj, &W))
        goto done;
    if ((size_t)sn < 8 * ((size_t)o1 + 1)) {
        PyErr_SetString(PyExc_ValueError, "loss_quotient: the starts");
        goto done;
    }
    int64_t last;
    memcpy(&last, ss + 8 * (size_t)o1, 8);
    if (last < 0 || (size_t)an < (size_t)last * part_size(&pa) || (size_t)bn < (size_t)last * part_size(&pb)) {
        PyErr_SetString(PyExc_ValueError, "loss_quotient: the terms");
        goto done;
    }
    size_t count = (size_t)(o1 - o0), size = part_size(&out);
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = loss_quotient(o.a, o.b, o.c, &pa, as, a_big, &pb, bs, b_big, ss, &W, negate, (size_t)o0, (size_t)o1, &out.f, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    dyad_free(&W.v);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* A cross_entropy problem from its tuple (x, x_layout, x_big, k, rows, form, target, q, q_layout, q_big, w, w_layout,
   w_big, e): x as rows of k elements, form CE_INDEX with target per row (native int64, -1 for an ignored sample) or
   CE_PROBS with q, the class weights w or None, and the label smoothing e as a pair (m, e). nan holds 6 bigints. -1
   with a Python error on failure; on success ce_problem_free frees it. */
static int ce_problem_load(ce_problem *pr, partfmt fmts[3], bigint nan[6], PyObject *tuple) {
    PyObject *x, *xl, *target, *q, *ql, *w, *wl, *e;
    int x_big, q_big, w_big, form;
    Py_ssize_t k, rows;
    if (!PyTuple_Check(tuple)) {
        PyErr_SetString(PyExc_TypeError, "cross_entropy: a problem is a tuple");
        return -1;
    }
    if (!PyArg_ParseTuple(tuple, "SOpnniOOOpOOpO", &x, &xl, &x_big, &k, &rows, &form, &target, &q, &ql, &q_big, &w, &wl, &w_big, &e)) return -1;
    if (k < 0 || rows < 0 || (form != CE_INDEX && form != CE_PROBS) || (form == CE_INDEX) != (target != Py_None) || (form == CE_PROBS) != (q != Py_None)) {
        PyErr_SetString(PyExc_ValueError, "cross_entropy: the problem's sizes or form");
        return -1;
    }
    size_t elements = (size_t)rows * (size_t)k;
    const unsigned char *xs;
    if (root_operand(x, xl, &fmts[0], nan, &xs, elements)) return -1;
    memset(pr, 0, sizeof *pr);
    pr->px = &fmts[0];
    pr->x = xs;
    pr->x_big = x_big;
    pr->k = (size_t)k;
    pr->form = form;
    if (form == CE_INDEX && optional_data(target, &pr->target, 8 * (size_t)rows, "cross_entropy: the targets")) return -1;
    if (form == CE_PROBS) {
        if (root_operand(q, ql, &fmts[1], nan + 2, &pr->q, elements)) return -1;
        pr->pq = &fmts[1];
        pr->q_big = q_big;
    }
    if (w != Py_None) {
        if (root_operand(w, wl, &fmts[2], nan + 4, &pr->w, (size_t)k)) return -1;
        pr->pw = &fmts[2];
        pr->w_big = w_big;
    }
    dyad ev;
    dyad_init(&ev);
    int bad = dyad_load(e, &ev), rc = bad ? 0 : ce_problem_scalars(pr, &ev);
    dyad_free(&ev);
    if (bad > 0) PyErr_SetString(PyExc_ValueError, "cross_entropy: the label smoothing");
    if (bad) return -1;
    if (rc) {
        ce_problem_free(pr);
        error(rc);
        return -1;
    }
    return 0;
}

/* A value from the tuple (kind, neg, (m, e)): -1 with a Python error on failure. */
static int value_load(PyObject *tuple, value *v) {
    PyObject *pair;
    if (!PyArg_ParseTuple(tuple, "ipO", &v->kind, &v->neg, &pair)) return -1;
    int bad = dyad_load(pair, &v->v);
    if (bad > 0) PyErr_SetString(PyExc_ValueError, "a value's exponent is out of range");
    if (bad) return -1;
    v->v.m.neg = v->neg && v->v.m.n;
    return 0;
}

/* ce_partial(problem, r0, r1, p): the partial sums of rows r0 .. r1 - 1 at p bits, per part (one, or two with
   class-index targets and label smoothing) the tuple (nan, +inf, -inf, inexact, E, lo, hi), each dyadic a pair (m, e)
   (proofs/losses.md, The references' kernel, (c)) */
static PyObject *py_ce_partial(PyObject *self, PyObject *args) {
    PyObject *problem;
    Py_ssize_t r0, r1;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "OnnL", &problem, &r0, &r1, &p)) return NULL;
    partfmt fmts[3];
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    ce_problem pr;
    ce_part parts[2];
    ce_part_init(&parts[0]);
    ce_part_init(&parts[1]);
    PyObject *result = NULL;
    if (ce_problem_load(&pr, fmts, nan, problem)) goto done;
    int rc, count = pr.form == CE_INDEX && pr.smooth ? 2 : 1;
    PyObject *rows_obj = PyTuple_GetItem(problem, 4);
    Py_ssize_t rows = rows_obj ? PyLong_AsSsize_t(rows_obj) : -1;
    if (r0 < 0 || r1 < r0 || r1 > rows || p < 1) {
        PyErr_SetString(PyExc_ValueError, "ce_partial: the range or the precision");
        ce_problem_free(&pr);
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    rc = ce_partial(parts, &pr, (size_t)r0, (size_t)r1, p);
    Py_END_ALLOW_THREADS
    ce_problem_free(&pr);
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyTuple_New(count);
    for (int P = 0; result && P < count; P++) {
        const ce_part *q = &parts[P];
        PyObject *E = dyad_store(&q->E, 0), *lo = E ? dyad_store(&q->lo, 0) : NULL, *hi = lo ? dyad_store(&q->hi, 0) : NULL;
        PyObject *item = hi ? Py_BuildValue("(iiiiNNN)", q->nan, q->pinf, q->ninf, q->inexact, E, lo, hi) : NULL;
        if (!item) {
            if (!hi) {
                Py_XDECREF(E);
                Py_XDECREF(lo);
            }
            Py_CLEAR(result);
            break;
        }
        if (PyTuple_SetItem(result, P, item)) { /* takes item's reference, also on failure */
            Py_CLEAR(result);
            break;
        }
    }
done:
    ce_part_free(&parts[0]);
    ce_part_free(&parts[1]);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* ce_finish(problem, parts, D, p, out_layout, rounding, overflow): the loss of a sum or mean from its parts' sums
   over every row (ce_partial's tuples, added) and the divisor D (kind, neg, (m, e)), at p bits: (encoding, entry flag,
   entry midpoint) as bytes, or None where it is not decided (proofs/losses.md, The references' kernel, (c)) */
static PyObject *py_ce_finish(PyObject *self, PyObject *args) {
    PyObject *problem, *items, *d_obj, *out_layout;
    long long p;
    int rnd, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO!OLOii", &problem, &PyTuple_Type, &items, &d_obj, &p, &out_layout, &rnd, &ovf)) return NULL;
    partfmt fmts[3], out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    ce_problem pr;
    ce_part parts[2];
    ce_part_init(&parts[0]);
    ce_part_init(&parts[1]);
    value D;
    D.kind = VALUE_FINITE;
    D.neg = 0;
    dyad_init(&D.v);
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    int loaded = 0;
    if (ce_problem_load(&pr, fmts, nan, problem)) goto done;
    loaded = 1;
    int count = pr.form == CE_INDEX && pr.smooth ? 2 : 1;
    if (PyTuple_Size(items) != count || p < 1) {
        PyErr_SetString(PyExc_ValueError, "ce_finish: the parts or the precision");
        goto done;
    }
    for (int P = 0; P < count; P++) {
        PyObject *E, *lo, *hi;
        ce_part *q = &parts[P];
        if (!PyArg_ParseTuple(PyTuple_GetItem(items, P), "iiiiOOO", &q->nan, &q->pinf, &q->ninf, &q->inexact, &E, &lo, &hi)) goto done;
        if (dyad_load(E, &q->E) || dyad_load(lo, &q->lo) || dyad_load(hi, &q->hi)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "ce_finish: an exponent is out of range");
            goto done;
        }
    }
    if (value_load(d_obj, &D) || partfmt_load(out_layout, &out, nan + 6)) goto done;
    size_t size = part_size(&out);
    if (root_alloc(&o, size, 1, ENTRY_WIDTH, 0)) goto done;
    int rc, decided = 0;
    Py_BEGIN_ALLOW_THREADS
    rc = ce_finish(o.a, o.b, o.c, &decided, parts, &pr, &D, p, &out.f, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    if (!decided) {
        result = Py_NewRef(Py_None);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {size, 1, ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    if (loaded) ce_problem_free(&pr);
    root_release(&o);
    ce_part_free(&parts[0]);
    ce_part_free(&parts[1]);
    dyad_free(&D.v);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* ce_rows_reference(problem, out_layout, rounding, overflow, cap, r0, r1): the loss of each of rows r0 .. r1 - 1 under
   reduction none (proofs/losses.md, cross_entropy): (encodings, entry flags, entry midpoints), or the row the precision
   cap left undecided */
static PyObject *py_ce_rows_reference(PyObject *self, PyObject *args) {
    PyObject *problem, *out_layout;
    int rnd, ovf;
    long long cap;
    Py_ssize_t r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOiiLnn", &problem, &out_layout, &rnd, &ovf, &cap, &r0, &r1)) return NULL;
    partfmt fmts[3], out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    ce_problem pr;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    int loaded = 0;
    if (ce_problem_load(&pr, fmts, nan, problem)) goto done;
    loaded = 1;
    PyObject *rows_obj = PyTuple_GetItem(problem, 4);
    Py_ssize_t rows = rows_obj ? PyLong_AsSsize_t(rows_obj) : -1;
    if (r0 < 0 || r1 < r0 || r1 > rows || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "ce_rows_reference: the range or the cap");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 6)) goto done;
    size_t count = (size_t)(r1 - r0), size = part_size(&out), at = 0;
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ce_rows_reference(o.a, o.b, o.c, &pr, (size_t)r0, (size_t)r1, &out.f, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    if (loaded) ce_problem_free(&pr);
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* ce_grad_reference(problem, g, g_layout, g_big, D, out_layout, rounding, overflow, cap, r0, r1): the gradient of the
   input at rows r0 .. r1 - 1, an output per element, for the gradients g of the loss (one per row) and the forward's
   divisor D (kind, neg, (m, e)) (proofs/losses.md, The backward): (encodings, entry flags, entry midpoints), or the
   element the precision cap left undecided */
static PyObject *py_ce_grad_reference(PyObject *self, PyObject *args) {
    PyObject *problem, *g, *gl, *d_obj, *out_layout;
    int g_big, rnd, ovf;
    long long cap;
    Py_ssize_t r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OSOpOOiiLnn", &problem, &g, &gl, &g_big, &d_obj, &out_layout, &rnd, &ovf, &cap, &r0, &r1)) return NULL;
    partfmt fmts[3], pg, out;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    ce_problem pr;
    value D;
    D.kind = VALUE_FINITE;
    D.neg = 0;
    dyad_init(&D.v);
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    const unsigned char *gs;
    int loaded = 0;
    if (ce_problem_load(&pr, fmts, nan, problem)) goto done;
    loaded = 1;
    PyObject *rows_obj = PyTuple_GetItem(problem, 4);
    Py_ssize_t rows = rows_obj ? PyLong_AsSsize_t(rows_obj) : -1;
    if (r0 < 0 || r1 < r0 || r1 > rows || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "ce_grad_reference: the range or the cap");
        goto done;
    }
    if (root_operand(g, gl, &pg, nan + 6, &gs, (size_t)rows) || value_load(d_obj, &D) || partfmt_load(out_layout, &out, nan + 8)) goto done;
    size_t count = (size_t)(r1 - r0) * pr.k, size = part_size(&out), at = 0;
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = ce_grad_reference(o.a, o.b, o.c, &pr, &pg, gs, g_big, &D, (size_t)r0, (size_t)r1, &out.f, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    if (loaded) ce_problem_free(&pr);
    root_release(&o);
    dyad_free(&D.v);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    return result;
}

/* cross_entropy's scalar s = sn / sd >= 0 from the pairs (sn, 0) and (sd, 0), sd > 0: -1 with a Python error. */
static int scalar_load(PyObject *sn_obj, PyObject *sd_obj, dyad *sn, dyad *sd) {
    int bad = dyad_load(sn_obj, sn);
    if (!bad) bad = dyad_load(sd_obj, sd);
    if (!bad && (sn->m.neg || sd->m.neg || !sd->m.n || sn->e || sd->e)) bad = 1;
    if (bad > 0) PyErr_SetString(PyExc_ValueError, "loss_scaled: the scalar");
    return bad ? -1 : 0;
}

/* loss_scaled_reference(x, layout, x_big, sn, sd, add, overflow, i0, i1): cross_entropy's scalar step x s, or with add
   x + s, for s = sn / sd >= 0 (pairs (n, 0)), at elements i0 .. i1 - 1, each exact value rounded once to x's format to
   nearest even (proofs/losses.md, cross_entropy, A scalar step): (encodings, entry flags, entry midpoints) */
static PyObject *py_loss_scaled_reference(PyObject *self, PyObject *args) {
    PyObject *x, *layout, *sn_obj, *sd_obj;
    int x_big, add, ovf;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOOpinn", &x, &layout, &x_big, &sn_obj, &sd_obj, &add, &ovf, &i0, &i1)) return NULL;
    partfmt px;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    dyad sn, sd;
    dyad_init(&sn);
    dyad_init(&sd);
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    const unsigned char *xs;
    if (i0 < 0 || i1 < i0) {
        PyErr_SetString(PyExc_ValueError, "loss_scaled_reference: the range");
        goto done;
    }
    if (root_operand(x, layout, &px, nan, &xs, (size_t)i1) || scalar_load(sn_obj, sd_obj, &sn, &sd)) goto done;
    size_t count = (size_t)(i1 - i0), size = part_size(&px);
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = loss_scaled_reference(o.a, o.b, o.c, &px, xs, x_big, &sn, &sd, add, (size_t)i0, (size_t)i1, size, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    dyad_free(&sn);
    dyad_free(&sd);
    big_free(&nan[0]);
    big_free(&nan[1]);
    return result;
}

/* bag_mean_reference(g, layout, g_big, out_layout, dim, start, bag, n, rounding, overflow, i0, i1): embedding_bag's mean
   backward reference at elements i0 .. i1 - 1 of the listed rows (start: int64 row offsets into bag and n, int64 too):
   (encodings, entry flags, entry midpoints) */
static PyObject *py_bag_mean_reference(PyObject *self, PyObject *args) {
    PyObject *g, *layout, *out_layout, *start_obj, *bag_obj, *n_obj;
    int g_big, rnd, ovf;
    Py_ssize_t dim, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOnSSSiinn", &g, &layout, &g_big, &out_layout, &dim, &start_obj, &bag_obj, &n_obj, &rnd, &ovf, &i0, &i1))
        return NULL;
    partfmt pg, po;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    const unsigned char *gs;
    const unsigned char *sd, *bd, *nd;
    Py_ssize_t sl, bl, nl;
    if (data_load(start_obj, &sd, &sl) || data_load(bag_obj, &bd, &bl) || data_load(n_obj, &nd, &nl)) goto done;
    Py_ssize_t rows = sl / 8 - 1, picks = bl / 8;
    const int64_t *start = (const int64_t *)(const void *)sd, *bag = (const int64_t *)(const void *)bd, *n = (const int64_t *)(const void *)nd;
    int64_t top = 0;
    if (dim < 1 || rows < 0 || nl != bl || i0 < 0 || i1 < i0 || i1 > rows * dim || start[0] != 0 || start[rows] != picks) {
        PyErr_SetString(PyExc_ValueError, "bag_mean_reference: the arguments");
        goto done;
    }
    for (Py_ssize_t k = 0; k < rows; k++) {
        if (start[k + 1] < start[k]) {
            PyErr_SetString(PyExc_ValueError, "bag_mean_reference: the row offsets");
            goto done;
        }
    }
    for (Py_ssize_t j = 0; j < picks; j++) {
        if (bag[j] < 0 || n[j] < 1) {
            PyErr_SetString(PyExc_ValueError, "bag_mean_reference: a pick");
            goto done;
        }
        if (bag[j] + 1 > top) top = bag[j] + 1;
    }
    if (root_operand(g, layout, &pg, nan, &gs, (size_t)top * (size_t)dim) || partfmt_load(out_layout, &po, nan + 2)) goto done;
    size_t count = (size_t)(i1 - i0), size = part_size(&po);
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = bag_mean_reference(o.a, o.b, o.c, &pg, gs, g_big, &po.f, (size_t)dim, start, bag, n, (size_t)i0, (size_t)i1, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* loss_scaled_normal(x, layout, x_big, sn, sd, add, compute_layout, flush, overflow, i0, i1): the scalar step's normal
   answer at elements i0 .. i1 - 1 of the operand's normal answer x, each exact value rounded to nearest even in the compute
   format and then in x's format (with flush, a result below either's smallest normal a zero): the encodings */
static PyObject *py_loss_scaled_normal(PyObject *self, PyObject *args) {
    PyObject *x, *layout, *sn_obj, *sd_obj, *compute_layout;
    int x_big, add, flush, ovf;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOOpOpinn", &x, &layout, &x_big, &sn_obj, &sd_obj, &add, &compute_layout, &flush, &ovf, &i0, &i1)) return NULL;
    partfmt px, pc;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    dyad sn, sd;
    dyad_init(&sn);
    dyad_init(&sd);
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    const unsigned char *xs;
    if (i0 < 0 || i1 < i0) {
        PyErr_SetString(PyExc_ValueError, "loss_scaled_normal: the range");
        goto done;
    }
    if (root_operand(x, layout, &px, nan, &xs, (size_t)i1) || partfmt_load(compute_layout, &pc, nan + 2) || scalar_load(sn_obj, sd_obj, &sn, &sd))
        goto done;
    size_t count = (size_t)(i1 - i0), size = part_size(&px);
    if (root_alloc(&o, count * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = loss_scaled_normal(o.a, &px, xs, x_big, &sn, &sd, add, &pc.f, flush, (size_t)i0, (size_t)i1, size, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(count * size));
done:
    root_release(&o);
    dyad_free(&sn);
    dyad_free(&sd);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* loss_scaled_bounds(lo, lo_big, hi, hi_big, marks, layout, sn, sd, add, compute_layout, flush, overflow, i0, i1): the
   scalar step's bounds at elements i0 .. i1 - 1 from the operand's lowest and highest finite values (x's format) and
   its flags (a byte per element, or None): (lows, highs, flags) */
static PyObject *py_loss_scaled_bounds(PyObject *self, PyObject *args) {
    PyObject *lo, *hi, *marks_obj, *layout, *sn_obj, *sd_obj, *compute_layout;
    int lo_big, hi_big, add, flush, ovf;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SpSpOOOOpOpinn", &lo, &lo_big, &hi, &hi_big, &marks_obj, &layout, &sn_obj, &sd_obj, &add, &compute_layout, &flush,
                          &ovf, &i0, &i1))
        return NULL;
    partfmt px, pc;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    dyad sn, sd;
    dyad_init(&sn);
    dyad_init(&sd);
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    const unsigned char *los, *his, *marks;
    if (i0 < 0 || i1 < i0) {
        PyErr_SetString(PyExc_ValueError, "loss_scaled_bounds: the range");
        goto done;
    }
    Py_ssize_t hn;
    if (root_operand(lo, layout, &px, nan, &los, (size_t)i1) || data_load(hi, &his, &hn) ||
        optional_data(marks_obj, &marks, (size_t)i1, "loss_scaled_bounds: the flags") || partfmt_load(compute_layout, &pc, nan + 2) ||
        scalar_load(sn_obj, sd_obj, &sn, &sd))
        goto done;
    size_t count = (size_t)(i1 - i0), size = part_size(&px);
    if ((size_t)hn < (size_t)i1 * size) {
        PyErr_SetString(PyExc_ValueError, "loss_scaled_bounds: the highs");
        goto done;
    }
    if (root_alloc(&o, count * size, count * size, count, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = loss_scaled_bounds(o.a, o.b, o.c, &px, los, lo_big, his, hi_big, marks, &sn, &sd, add, &pc.f, flush, (size_t)i0, (size_t)i1, size, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count * size, count};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    dyad_free(&sn);
    dyad_free(&sd);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* softmax_bounds(kind, methods, x, x_layout, x_big, x_radii, x_radii_big, x_marks, n, compute_layout, held_layout,
   stored_layout, flush, exp_num, exp_den, log_num, log_den, normal, out_layout, f64_layout, rounding, overflow, refs,
   w, r0, r1): the bounds of rows r0 .. r1 - 1 of n elements of logsumexp (kind 0, an output per row), softmax (1) or
   log_softmax (2, an output per element) with the methods given (proofs/logsumexp.md, The row program): radii as
   float64 values and marks as a byte per element, each None for an exact operand; held_layout the format the input
   is converted to first and stored_layout the format the stored methods round to, each or None; refs the
   reference's encodings. (tolerances, lows, highs, flags) as bytes */
static PyObject *py_softmax_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *compute_layout, *held_layout, *stored_layout, *out_layout, *f64_layout, *refs;
    int kind, methods, x_big, rx_big, flush, normal, rnd, ovf;
    long long w, en, ed, ln, ld;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpOpOnOOOpLLLLpOOiiSLnn", &kind, &methods, &x, &xl, &x_big, &rx, &rx_big, &mx, &n, &compute_layout, &held_layout,
                          &stored_layout, &flush, &en, &ed, &ln, &ld, &normal, &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &r0, &r1))
        return NULL;
    partfmt px;
    floatfmt compute, held, stored, out, f64;
    bigint nan[12];
    for (int k = 0; k < 12; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    if (r0 < 0 || r1 < r0 || n < 0 || en < 1 || ed < 1 || ln < 1 || ld < 1 || kind < SM_LOGSUMEXP || kind > SM_LOG_SOFTMAX || w < 64) {
        PyErr_SetString(PyExc_ValueError, "softmax_bounds: the range, the ulps, the kind or the precision");
        goto done;
    }
    size_t len = (size_t)n, count = (size_t)r1 * len, outputs = kind == SM_LOGSUMEXP ? 1 : len, total = (size_t)(r1 - r0) * outputs;
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 8)) || (stored_layout != Py_None && layout_load(stored_layout, &stored, nan + 10)) ||
        root_operand(x, xl, &px, nan, &xs, count) || optional_data(rx, &rxs, count * 8, "softmax_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "softmax_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < (size_t)r1 * outputs * size) {
        PyErr_SetString(PyExc_ValueError, "softmax_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, total * 8, total * size, total * size, total)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = softmax_bounds(o.a, o.b, o.c, o.d, kind, methods, &px, xs, x_big, rxs, rx_big, mxs, (size_t)r0, (size_t)r1, len, &compute,
                        held_layout != Py_None ? &held : NULL, stored_layout != Py_None ? &stored : NULL, flush, en, ed, ln, ld, normal, &out, &f64, size,
                        rnd, ovf, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {total * 8, total * size, total * size, total};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 12; k++) big_free(&nan[k]);
    return result;
}

/* softmax_backward_bounds(kind, methods, x, x_layout, x_big, x_radii, x_radii_big, x_marks, g, g_big, g_radii,
   g_radii_big, g_marks, n, compute_layout, stored_layout, wide_layout, flush, exp_num, exp_den, log_num, log_den,
   normal, out_layout, f64_layout, rounding, overflow, refs, w, r0, r1): the bounds of rows r0 .. r1 - 1 of the
   backward of logsumexp (kind 0), softmax (1) or log_softmax (2), an output per element (proofs/softmax.md,
   log_softmax.md and logsumexp.md, The backward): x and g with their radii and marks as softmax_bounds takes x's, g
   in x's format (rows of n, or a value per row for logsumexp); methods the forward's and 8 for softmax's products
   form; stored_layout the format the forward's stored methods round to and wide_layout the format the steps' results
   are stored in where it does not hold the compute format's values, each or None; refs the gradient's reference's
   encodings. (tolerances, lows, highs, flags) as bytes */
static PyObject *py_softmax_backward_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *g, *rg, *mg, *compute_layout, *stored_layout, *wide_layout, *out_layout, *f64_layout, *refs;
    int kind, methods, x_big, rx_big, g_big, rg_big, flush, normal, rnd, ovf;
    long long w, en, ed, ln, ld;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpOpOSpOpOnOOOpLLLLpOOiiSLnn", &kind, &methods, &x, &xl, &x_big, &rx, &rx_big, &mx, &g, &g_big, &rg, &rg_big, &mg, &n,
                          &compute_layout, &stored_layout, &wide_layout, &flush, &en, &ed, &ln, &ld, &normal, &out_layout, &f64_layout, &rnd, &ovf, &refs,
                          &w, &r0, &r1))
        return NULL;
    partfmt px;
    floatfmt compute, stored, wide, out, f64;
    bigint nan[12];
    for (int k = 0; k < 12; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *gs, *rgs, *mgs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn, gn;
    if (r0 < 0 || r1 < r0 || n < 0 || en < 1 || ed < 1 || ln < 1 || ld < 1 || kind < SM_LOGSUMEXP || kind > SM_LOG_SOFTMAX || w < 64) {
        PyErr_SetString(PyExc_ValueError, "softmax_backward_bounds: the range, the ulps, the kind or the precision");
        goto done;
    }
    size_t len = (size_t)n, count = (size_t)r1 * len, gcount = kind == SM_LOGSUMEXP ? (size_t)r1 : count, total = (size_t)(r1 - r0) * len;
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        (stored_layout != Py_None && layout_load(stored_layout, &stored, nan + 8)) || (wide_layout != Py_None && layout_load(wide_layout, &wide, nan + 10)) ||
        root_operand(x, xl, &px, nan, &xs, count) || optional_data(rx, &rxs, count * 8, "softmax_backward_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "softmax_backward_bounds: x's marks") || data_load(g, &gs, &gn) ||
        optional_data(rg, &rgs, gcount * 8, "softmax_backward_bounds: the gradient's radii") ||
        optional_data(mg, &mgs, gcount, "softmax_backward_bounds: the gradient's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (px.is_int || (size_t)gn < gcount * part_size(&px) || (size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "softmax_backward_bounds: the input's format, the gradient or the reference");
        goto done;
    }
    if (root_alloc(&o, total * 8, total * size, total * size, total)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = softmax_backward_bounds(o.a, o.b, o.c, o.d, kind, methods, &px, xs, x_big, rxs, rx_big, mxs, gs, g_big, rgs, rg_big, mgs, (size_t)r0, (size_t)r1,
                                 len, &compute, stored_layout != Py_None ? &stored : NULL, wide_layout != Py_None ? &wide : NULL, flush, en, ed, ln, ld,
                                 normal, &out, &f64, size, rnd, ovf, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {total * 8, total * size, total * size, total};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 12; k++) big_free(&nan[k]);
    return result;
}

/* softmax_normal(kind, x, x_layout, x_big, n, compute_layout, held_layout, flush, out_layout, rounding, overflow, cap,
   r0, r1): the normal answer of rows r0 .. r1 - 1 of n elements of logsumexp (kind 0), softmax (1) or log_softmax
   (2), as bytes, or the index of an element of a row that the precision cap left undecided */
static PyObject *py_softmax_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *compute_layout, *held_layout, *out_layout;
    int kind, x_big, flush, rnd, ovf;
    long long cap;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpnOOpOiiLnn", &kind, &x, &xl, &x_big, &n, &compute_layout, &held_layout, &flush, &out_layout, &rnd, &ovf, &cap, &r0,
                          &r1))
        return NULL;
    partfmt px;
    floatfmt compute, held, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (r0 < 0 || r1 < r0 || n < 0 || kind < SM_LOGSUMEXP || kind > SM_LOG_SOFTMAX || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "softmax_normal: the range, the kind or the cap");
        goto done;
    }
    size_t len = (size_t)n;
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) ||
        (held_layout != Py_None && layout_load(held_layout, &held, nan + 6)) || root_operand(x, xl, &px, nan, &xs, (size_t)r1 * len))
        goto done;
    size_t total = (size_t)(r1 - r0) * (kind == SM_LOGSUMEXP ? 1 : len), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8, at = 0;
    if (root_alloc(&o, total * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = softmax_normal(o.a, kind, &px, xs, x_big, (size_t)r0, (size_t)r1, len, &compute, held_layout != Py_None ? &held : NULL, flush, &out, size, rnd, ovf,
                        cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(total * size));
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* softmax_backward_normal(kind, x, x_layout, x_big, g, g_big, n, compute_layout, wide_layout, flush,
   out_layout, rounding, overflow, cap, r0, r1): the normal answer of rows r0 .. r1 - 1 of the backward of logsumexp
   (kind 0), softmax (1) or log_softmax (2), from the inputs' own normal answers x
   and g (g in x's format: rows of n, or a value per row for logsumexp); wide_layout the format the steps' results are
   stored in. Bytes, or the index of an element that the precision cap left undecided */
static PyObject *py_softmax_backward_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *g, *compute_layout, *wide_layout, *out_layout;
    int kind, x_big, g_big, flush, rnd, ovf;
    long long cap;
    Py_ssize_t n, r0, r1, gn;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpSpnOOpOiiLnn", &kind, &x, &xl, &x_big, &g, &g_big, &n, &compute_layout, &wide_layout, &flush, &out_layout,
                          &rnd, &ovf, &cap, &r0, &r1))
        return NULL;
    partfmt px;
    floatfmt compute, wide, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs, *gs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (r0 < 0 || r1 < r0 || n < 0 || kind < SM_LOGSUMEXP || kind > SM_LOG_SOFTMAX || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "softmax_backward_normal: the range, the kind or the cap");
        goto done;
    }
    size_t len = (size_t)n;
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(wide_layout, &wide, nan + 6) ||
        root_operand(x, xl, &px, nan, &xs, (size_t)r1 * len) || data_load(g, &gs, &gn))
        goto done;
    if (px.is_int || (size_t)gn < (kind == SM_LOGSUMEXP ? (size_t)r1 : (size_t)r1 * len) * part_size(&px)) {
        PyErr_SetString(PyExc_ValueError, "softmax_backward_normal: the input's format or the gradient");
        goto done;
    }
    size_t total = (size_t)(r1 - r0) * len, size = (size_t)(1 + out.exp_bits + out.man_bits) / 8, at = 0;
    if (root_alloc(&o, total * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = softmax_backward_normal(o.a, kind, &px, xs, x_big, gs, g_big, (size_t)r0, (size_t)r1, len, &compute, &wide, flush, &out, size, rnd, ovf,
                                 cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(total * size));
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* complex_function_reference(fn, x, x_layout, x_big, out_layout, rounding, overflow, cap, i0, i1): the reference of
   elements i0 .. i1 - 1 of the elementary function fn of complex values, whose layouts are their parts'; two parts
   per element: (encodings, entry flags, entry midpoints), or the index of an element that the precision cap left
   undecided */
static PyObject *py_complex_function_reference(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *out_layout;
    int fn, x_big, rnd, ovf;
    long long cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOiiLnn", &fn, &x, &xl, &x_big, &out_layout, &rnd, &ovf, &cap, &i0, &i1)) return NULL;
    partfmt px, out;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || fn < 0 || (fn >= FN_COUNT && !(fn > FN_PSI_BASE && fn <= FN_PSI_BASE + FN_PSI_MAX)) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "complex_function_reference: the range, the function or the cap");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 2) || root_operand(x, xl, &px, nan, &xs, 2 * (size_t)i1)) goto done;
    size_t n = 2 * (size_t)(i1 - i0), size = part_size(&out), at = 0;
    if (root_alloc(&o, n * size, n, n * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_function_reference(o.a, o.b, o.c, fn, &px, xs, x_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* pow_mask(which, x, x_layout, x_big, y, y_layout, y_big, n): one byte per element, 1 where (which 0) y == 0, (1) x == 0
   and y >= 0 (PyTorch's where in pow's gradients), or, for complex operands of two parts each, (2) complex pow's
   special values: a part not finite, z = 0 or 1, or w = 0, or (3) its infinities at z = 0: no part of w NaN, Re w < 0
   and Im w finite */
static PyObject *py_pow_mask(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *y, *yl;
    int which, x_big, y_big;
    Py_ssize_t n;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpSOpn", &which, &x, &xl, &x_big, &y, &yl, &y_big, &n)) return NULL;
    partfmt px, py;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    const unsigned char *xs, *ys;
    PyObject *result = NULL;
    value v[4];
    for (int k = 0; k < 4; k++) dyad_init(&v[k].v);
    unsigned char *mask = NULL;
    size_t parts = which >= 2 ? 2 : 1;
    if (n < 0 || which < 0 || which > 3) {
        PyErr_SetString(PyExc_ValueError, "pow_mask: the count or the mask");
        goto done;
    }
    if (root_operand(x, xl, &px, nan, &xs, parts * (size_t)n) || root_operand(y, yl, &py, nan + 2, &ys, parts * (size_t)n)) goto done;
    mask = malloc((size_t)n + 1);
    if (!mask) {
        PyErr_NoMemory();
        goto done;
    }
    int rc = 0;
    dyad one;
    dyad_init(&one);
    rc = dyad_set_si(&one, 1, 0);
    for (size_t i = 0; !rc && i < (size_t)n; i++) {
        for (size_t s = 0; !rc && s < parts; s++) {
            if ((rc = part_read(&v[s], &px, xs, parts * i + s, x_big))) break;
            rc = part_read(&v[2 + s], &py, ys, parts * i + s, y_big);
        }
        if (rc) break;
#define ZERO(t) ((t).kind == VALUE_FINITE && !(t).v.m.n)
        if (which == 0) {
            mask[i] = (unsigned char)ZERO(v[2]);
        } else if (which == 1) {
            mask[i] = (unsigned char)(ZERO(v[0]) && v[2].kind != VALUE_NAN && (!v[2].neg || ZERO(v[2])));
        } else if (which == 3) {
            mask[i] = (unsigned char)(ZERO(v[0]) && ZERO(v[1]) && v[2].kind != VALUE_NAN && v[2].neg && !ZERO(v[2]) && v[3].kind == VALUE_FINITE);
        } else {
            int finite = v[0].kind == VALUE_FINITE && v[1].kind == VALUE_FINITE && v[2].kind == VALUE_FINITE && v[3].kind == VALUE_FINITE;
            int z_one = v[0].kind == VALUE_FINITE && !dyad_cmp(&v[0].v, &one) && ZERO(v[1]);
            mask[i] = (unsigned char)(!finite || (ZERO(v[0]) && ZERO(v[1])) || z_one || (ZERO(v[2]) && ZERO(v[3])));
        }
#undef ZERO
    }
    dyad_free(&one);
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)mask, n);
done:
    free(mask);
    for (int k = 0; k < 4; k++) dyad_free(&v[k].v);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* above_mask(lows, highs, flags, layout, big, threshold, n): softplus's `threshold` branch per element from z's bounds (the
   finite range [low, high] and the flags of one real output): 1 where every value z may be exceeds the threshold (a
   value of the same layout), 0 where none does, 2 where either may hold; a NaN never exceeds it, and +inf exceeds only a
   finite threshold or -inf */
/* oneDNN's gelu kernels: (mode, x, dy or None, lib or None, n, flush, out, raw, ftz) -> (lows, highs, flags): the finite
   range's ends, n little-endian float32 encodings each of values of the output format (NaN where no finite value is
   possible; with raw the ends as computed, infinities included), and FLAG_ bits for the infinities and NaN possible
   (onednn.c) */
static uint32_t le32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

static PyObject *py_onednn_gelu(PyObject *self, PyObject *args) {
    int mode, flush, out, raw, ftz;
    PyObject *xo, *dyo, *libo;
    Py_ssize_t n, xlen = 0, dylen = 0, liblen = 0;
    char *xs = NULL, *dys = NULL, *libs = NULL;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOOnpipi", &mode, &xo, &dyo, &libo, &n, &flush, &out, &raw, &ftz)) return NULL;
    size_t lib_n = mode == ONEDNN_SVE_ERF ? 4 * 513 : mode == ONEDNN_REF_ERF_BACKWARD ? 5 * (size_t)(n < 0 ? 0 : n) : 0;
    int need_dy = mode == ONEDNN_SVE_ERF_BACKWARD || mode == ONEDNN_X64_ERF_BACKWARD || mode == ONEDNN_REF_ERF_BACKWARD;
    if (PyBytes_AsStringAndSize(xo, &xs, &xlen) || n < 0 || mode < 0 || mode > ONEDNN_REF_ERF_BACKWARD || out < 0 || out > 2 || ftz < 0 || ftz > FEMU_FLUSH_X86 ||
        xlen < 4 * n) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "onednn_gelu: the mode or the input's size");
        return NULL;
    }
    if (need_dy && (!PyBytes_Check(dyo) || PyBytes_AsStringAndSize(dyo, &dys, &dylen) || dylen < 4 * n)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "onednn_gelu: the gradient");
        return NULL;
    }
    if (lib_n && (!PyBytes_Check(libo) || PyBytes_AsStringAndSize(libo, &libs, &liblen) || (size_t)liblen < 4 * lib_n)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "onednn_gelu: the library values");
        return NULL;
    }
    PyObject *result = NULL;
    size_t m = (size_t)n + 1;
    uint32_t *x = malloc(4 * m), *dy = malloc(4 * m), *lib = malloc(4 * (lib_n + 1)), *lo = malloc(4 * m), *hi = malloc(4 * m);
    unsigned char *maybe_nan = malloc(m);
    if (!x || !dy || !lib || !lo || !hi || !maybe_nan) {
        PyErr_NoMemory();
        goto done;
    }
    for (size_t i = 0; i < (size_t)n; i++) {
        x[i] = le32((const unsigned char *)xs + 4 * i);
        dy[i] = need_dy ? le32((const unsigned char *)dys + 4 * i) : 0;
    }
    for (size_t i = 0; i < lib_n; i++) lib[i] = le32((const unsigned char *)libs + 4 * i);
    Py_BEGIN_ALLOW_THREADS
    onednn_gelu(lo, hi, maybe_nan, mode, x, dy, lib, (size_t)n, flush, out, ftz);
    Py_END_ALLOW_THREADS
    PyObject *los = PyBytes_FromStringAndSize(NULL, 4 * n), *his = PyBytes_FromStringAndSize(NULL, 4 * n), *fls = PyBytes_FromStringAndSize(NULL, n);
    if (los && his && fls) {
        unsigned char *a = (unsigned char *)PyBytes_AsString(los), *b = (unsigned char *)PyBytes_AsString(his), *fl = (unsigned char *)PyBytes_AsString(fls);
        /* the output format's largest finite value, a float32 encoding: float16's, bfloat16's, or float32's */
        uint32_t top = out == 1 ? 0x477fe000u : out == 2 ? 0x7f7f0000u : 0x7f7fffffu;
        for (size_t i = 0; i < (size_t)n; i++) {
            /* the ends are finite, or one non-finite value (a point, or an infinity past a finite end) */
            uint32_t l = lo[i], h = hi[i];
            int f = maybe_nan[i] ? FLAG_NAN : 0;
            if ((l & 0x7fffffffu) > 0x7f800000u || (h & 0x7fffffffu) > 0x7f800000u) f |= FLAG_NAN;
            if (l == 0xff800000u || h == 0xff800000u) f |= FLAG_MINUS_INF;
            if (l == 0x7f800000u || h == 0x7f800000u) f |= FLAG_PLUS_INF;
            int lf = (l & 0x7fffffffu) < 0x7f800000u, hf = (h & 0x7fffffffu) < 0x7f800000u;
            if (raw) {
            } else if (lf && !hf) { /* past l: up to the largest finite value toward +inf, else l alone */
                h = h == 0x7f800000u ? top : l;
            } else if (hf && !lf) {
                l = l == 0xff800000u ? top | 0x80000000u : h;
            } else if (!lf) {
                l = h = 0x7fc00000u; /* no finite value */
            }
            fl[i] = (unsigned char)f;
            for (int k = 0; k < 4; k++) {
                a[4 * i + k] = (unsigned char)(l >> (8 * k));
                b[4 * i + k] = (unsigned char)(h >> (8 * k));
            }
        }
        result = PyTuple_Pack(3, los, his, fls);
    }
    Py_XDECREF(los);
    Py_XDECREF(his);
    Py_XDECREF(fls);
done:
    free(x);
    free(dy);
    free(lib);
    free(lo);
    free(hi);
    free(maybe_nan);
    return result;
}

static PyObject *py_above_mask(PyObject *self, PyObject *args) {
    PyObject *lows, *highs, *flagsb, *layout, *thr;
    int big;
    Py_ssize_t n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SSSOpSn", &lows, &highs, &flagsb, &layout, &big, &thr, &n)) return NULL;
    partfmt pf;
    bigint nan[2];
    for (int k = 0; k < 2; k++) big_init(&nan[k]);
    value lo, hi, th;
    dyad_init(&lo.v);
    dyad_init(&hi.v);
    dyad_init(&th.v);
    const unsigned char *ls, *hs, *fs, *ts;
    Py_ssize_t fn_len;
    unsigned char *mask = NULL;
    PyObject *result = NULL;
    if (n < 0 || root_operand(lows, layout, &pf, nan, &ls, (size_t)n) || root_operand(highs, layout, &pf, nan, &hs, (size_t)n) ||
        root_operand(thr, layout, &pf, nan, &ts, 1) || data_load(flagsb, &fs, &fn_len))
        goto done;
    if (fn_len < n || pf.is_int) {
        PyErr_SetString(PyExc_ValueError, "above_mask: the flags or the format");
        goto done;
    }
    mask = malloc((size_t)n + 1);
    if (!mask) {
        PyErr_NoMemory();
        goto done;
    }
    int rc = part_read(&th, &pf, ts, 0, big);
    for (size_t i = 0; !rc && i < (size_t)n; i++) {
        if ((rc = part_read(&lo, &pf, ls, i, big)) || (rc = part_read(&hi, &pf, hs, i, big))) break;
        int f = fs[i], above = 0, below = 0;
        /* +inf exceeds a finite threshold and -inf; not +inf itself or NaN */
        int inf_above = th.kind == VALUE_FINITE || (th.kind == VALUE_INFINITE && th.neg);
        if (f & FLAG_ANY) {
            above = below = 1;
        } else {
            if (f & FLAG_PLUS_INF) {
                if (inf_above) above = 1;
                else below = 1;
            }
            if (f & (FLAG_MINUS_INF | FLAG_NAN)) below = 1;
            /* the finite range, where it is one: compared by value (an infinite threshold by its sign) */
            /* a value that is itself an infinity or NaN (a normal answer's z) */
            if (lo.kind == VALUE_INFINITE && !lo.neg) {
                if (inf_above) above = 1;
                else below = 1;
            }
            if ((lo.kind == VALUE_INFINITE && lo.neg) || lo.kind == VALUE_NAN) below = 1;
            if (lo.kind == VALUE_FINITE && hi.kind == VALUE_FINITE && dyad_cmp(&lo.v, &hi.v) <= 0) {
                int hi_above = th.kind == VALUE_FINITE ? dyad_cmp(&hi.v, &th.v) > 0 : th.kind == VALUE_INFINITE && th.neg;
                int lo_above = th.kind == VALUE_FINITE ? dyad_cmp(&lo.v, &th.v) > 0 : th.kind == VALUE_INFINITE && th.neg;
                if (hi_above) above = 1;
                if (!lo_above) below = 1;
            }
        }
        mask[i] = (unsigned char)(above && below ? 2 : above ? 1 : 0);
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)mask, n);
done:
    free(mask);
    for (int k = 0; k < 2; k++) big_free(&nan[k]);
    dyad_free(&lo.v);
    dyad_free(&hi.v);
    dyad_free(&th.v);
    return result;
}

/* infinite_split(lows, highs, flags, layout, big, n): per element of an intermediate's bounds (its finite range [low,
   high], NaN ends where it has none, and its flags), how it may be infinite: 1 where it can only be +inf, 2 where it may
   be +inf or finite, 3 where it can only be -inf, 4 where it may be -inf or finite, and 0 elsewhere (never infinite, or
   possibly NaN, both infinities, or anything) (ops/activation.py's _overflowed) */
static PyObject *py_infinite_split(PyObject *self, PyObject *args) {
    PyObject *lows, *highs, *flagsb, *layout;
    int big;
    Py_ssize_t n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SSSOpn", &lows, &highs, &flagsb, &layout, &big, &n)) return NULL;
    partfmt pf;
    bigint nan[2];
    for (int k = 0; k < 2; k++) big_init(&nan[k]);
    value lo, hi;
    dyad_init(&lo.v);
    dyad_init(&hi.v);
    const unsigned char *ls, *hs, *fs;
    Py_ssize_t fn_len;
    unsigned char *codes = NULL;
    PyObject *result = NULL;
    if (n < 0 || root_operand(lows, layout, &pf, nan, &ls, (size_t)n) || root_operand(highs, layout, &pf, nan, &hs, (size_t)n) ||
        data_load(flagsb, &fs, &fn_len))
        goto done;
    if (fn_len < n || pf.is_int) {
        PyErr_SetString(PyExc_ValueError, "infinite_split: the flags or the format");
        goto done;
    }
    codes = malloc((size_t)n + 1);
    if (!codes) {
        PyErr_NoMemory();
        goto done;
    }
    int rc = 0;
    for (size_t i = 0; !rc && i < (size_t)n; i++) {
        if ((rc = part_read(&lo, &pf, ls, i, big)) || (rc = part_read(&hi, &pf, hs, i, big))) break;
        int f = fs[i], plus = (f & FLAG_PLUS_INF) != 0, minus = (f & FLAG_MINUS_INF) != 0;
        int finite = lo.kind == VALUE_FINITE && hi.kind == VALUE_FINITE;
        int code = 0;
        if (!(f & (FLAG_ANY | FLAG_NAN)) && plus != minus) code = plus ? (finite ? 2 : 1) : (finite ? 4 : 3);
        codes[i] = (unsigned char)code;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)codes, n);
done:
    free(codes);
    for (int k = 0; k < 2; k++) big_free(&nan[k]);
    dyad_free(&lo.v);
    dyad_free(&hi.v);
    return result;
}

/* select_elements(mask, a, b): per element of the mask, b's bytes where it is 1, else a's; each array's element width
   is its length over the mask's (one width for both) */
/* r = x rounded to f in the direction rnd (IEEE overflow), or, where x is 0, a zero of sign neg */
static int rounded_value(value *r, const floatfmt *f, const dyad *x, int neg, int rnd) {
    r->kind = VALUE_FINITE;
    if (!x->m.n) {
        r->neg = neg;
        return dyad_set_si(&r->v, 0, 0);
    }
    bigint bits;
    big_init(&bits);
    int rc = encode_dyad(&bits, f, x, rnd, OVERFLOW_IEEE);
    if (!rc) rc = quotient_decode_value(r, f, &bits);
    big_free(&bits);
    return rc;
}

/* The order of the values a and b, neither NaN (-1, 0, 1) */
static int value_order(const value *a, const value *b) {
    int ra = a->kind == VALUE_INFINITE ? (a->neg ? -1 : 1) : 0, rb = b->kind == VALUE_INFINITE ? (b->neg ? -1 : 1) : 0;
    if (ra || rb) return ra < rb ? -1 : ra > rb;
    return dyad_cmp(&a->v, &b->v);
}

/* ranges_meet(a_lows, a_highs, a_flags, b_lows, b_highs, b_flags, layout, big, n, i0, i1): for elements i0 .. i1 - 1
   the range two bounds of one set of outputs both allow (activation.py's _meet): the larger low end and the smaller
   high end (a's where they are equal), NaN at both where either range is empty, and the flags both give; (lows, highs,
   flags), little-endian */
static PyObject *py_ranges_meet(PyObject *self, PyObject *args) {
    PyObject *al, *ah, *af, *bl, *bh, *bf, *layout;
    int big;
    Py_ssize_t n;
    (void)self;
    Py_ssize_t i0, i1;
    if (!PyArg_ParseTuple(args, "SSSSSSOpnnn", &al, &ah, &af, &bl, &bh, &bf, &layout, &big, &n, &i0, &i1)) return NULL;
    partfmt pf;
    bigint nan[2];
    for (int k = 0; k < 2; k++) big_init(&nan[k]);
    value v[4], none;
    for (int k = 0; k < 4; k++) dyad_init(&v[k].v);
    dyad_init(&none.v);
    none.kind = VALUE_NAN;
    none.neg = 0;
    const unsigned char *als, *ahs, *bls, *bhs, *afs, *bfs;
    Py_ssize_t afn, bfn;
    unsigned char *lows = NULL, *highs = NULL, *flags = NULL;
    PyObject *result = NULL;
    if (n < 0 || root_operand(al, layout, &pf, nan, &als, (size_t)n) || root_operand(ah, layout, &pf, nan, &ahs, (size_t)n) ||
        root_operand(bl, layout, &pf, nan, &bls, (size_t)n) || root_operand(bh, layout, &pf, nan, &bhs, (size_t)n) || data_load(af, &afs, &afn) ||
        data_load(bf, &bfs, &bfn))
        goto done;
    if (afn < n || bfn < n || pf.is_int || i0 < 0 || i1 < i0 || i1 > n) {
        PyErr_SetString(PyExc_ValueError, "ranges_meet: the flags, the format or the range");
        goto done;
    }
    size_t size = part_size(&pf), count = (size_t)(i1 - i0);
    lows = malloc(count * size + 1);
    highs = malloc(count * size + 1);
    flags = malloc(count + 1);
    if (!lows || !highs || !flags) {
        PyErr_NoMemory();
        goto done;
    }
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = (size_t)i0; !rc && i < (size_t)i1; i++) {
        if ((rc = part_read(&v[0], &pf, als, i, big)) || (rc = part_read(&v[1], &pf, ahs, i, big)) || (rc = part_read(&v[2], &pf, bls, i, big)) ||
            (rc = part_read(&v[3], &pf, bhs, i, big)))
            break;
        int empty = 0;
        for (int k = 0; k < 4; k++) empty |= v[k].kind == VALUE_NAN;
        const value *lo = empty ? &none : value_order(&v[2], &v[0]) > 0 ? &v[2] : &v[0];
        const value *hi = empty ? &none : value_order(&v[3], &v[1]) < 0 ? &v[3] : &v[1];
        if ((rc = part_write(lows, i - (size_t)i0, &pf, lo)) || (rc = part_write(highs, i - (size_t)i0, &pf, hi))) break;
        flags[i - (size_t)i0] = (unsigned char)(afs[i] & bfs[i]);
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    {
        const void *data[3] = {lows, highs, flags};
        size_t lengths[3] = {count * size, count * size, count};
        result = bytes_tuple(3, data, lengths, -1);
    }
done:
    free(lows);
    free(highs);
    free(flags);
    for (int k = 0; k < 2; k++) big_free(&nan[k]);
    for (int k = 0; k < 4; k++) dyad_free(&v[k].v);
    dyad_free(&none.v);
    return result;
}

/* box_ends(values, layout, big, radii, f64_layout, radii_big, n, i0, i1): for elements i0 .. i1 - 1 the least and the
   greatest value of the format within the radius r of the value x (activation.py's _ends_of): x - r rounded up and x + r rounded down, an
   exact zero as IEEE 754's sum gives it (a zero of the terms' sign where both are zeros of one sign, else +0 up and -0
   down); NaN where x or r is not finite; (lows, highs), little-endian */
static PyObject *py_box_ends(PyObject *self, PyObject *args) {
    PyObject *xs_obj, *layout, *rs_obj, *f64_layout;
    int big, rbig;
    Py_ssize_t n;
    (void)self;
    Py_ssize_t i0, i1;
    if (!PyArg_ParseTuple(args, "SOpSOpnnn", &xs_obj, &layout, &big, &rs_obj, &f64_layout, &rbig, &n, &i0, &i1)) return NULL;
    partfmt pf, pr;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    value x, r, out, none;
    dyad_init(&x.v);
    dyad_init(&r.v);
    dyad_init(&out.v);
    dyad_init(&none.v);
    none.kind = VALUE_NAN;
    none.neg = 0;
    dyad t;
    dyad_init(&t);
    const unsigned char *xs, *rs;
    unsigned char *lows = NULL, *highs = NULL;
    PyObject *result = NULL;
    if (n < 0 || root_operand(xs_obj, layout, &pf, nan, &xs, (size_t)n) || root_operand(rs_obj, f64_layout, &pr, nan + 2, &rs, (size_t)n)) goto done;
    if (pf.is_int || pr.is_int || i0 < 0 || i1 < i0 || i1 > n) {
        PyErr_SetString(PyExc_ValueError, "box_ends: the formats or the range");
        goto done;
    }
    size_t size = part_size(&pf), count = (size_t)(i1 - i0);
    lows = malloc(count * size + 1);
    highs = malloc(count * size + 1);
    if (!lows || !highs) {
        PyErr_NoMemory();
        goto done;
    }
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = (size_t)i0; !rc && i < (size_t)i1; i++) {
        size_t at = i - (size_t)i0;
        if ((rc = part_read(&x, &pf, xs, i, big)) || (rc = part_read(&r, &pr, rs, i, rbig))) break;
        if (x.kind != VALUE_FINITE || r.kind != VALUE_FINITE) {
            if (!(rc = part_write(lows, at, &pf, &none))) rc = part_write(highs, at, &pf, &none);
            continue;
        }
        int zeros = !x.v.m.n && !r.v.m.n;
        /* x + (-r) rounded up: a zero of x's sign where -r is a zero of that sign, else +0 */
        if ((rc = dyad_neg(&t, &r.v)) || (rc = dyad_add_exact(&t, &x.v, &t)) ||
            (rc = rounded_value(&out, &pf.f, &t, zeros && x.neg && !r.neg, ROUND_TOWARD_POSITIVE)) || (rc = part_write(lows, at, &pf, &out)))
            break;
        /* x + r rounded down: a zero of x's sign where r is a zero of that sign, else -0 */
        if ((rc = dyad_add_exact(&t, &x.v, &r.v)) || (rc = rounded_value(&out, &pf.f, &t, !(zeros && !x.neg && !r.neg), ROUND_TOWARD_NEGATIVE)) ||
            (rc = part_write(highs, at, &pf, &out)))
            break;
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    {
        const void *data[2] = {lows, highs};
        size_t lengths[2] = {count * size, count * size};
        result = bytes_tuple(2, data, lengths, -1);
    }
done:
    free(lows);
    free(highs);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    dyad_free(&x.v);
    dyad_free(&r.v);
    dyad_free(&out.v);
    dyad_free(&none.v);
    dyad_free(&t);
    return result;
}

/* held_centers(lows, highs, layout, big, n, i0, i1[, nearest]): for elements i0 .. i1 - 1 s = fl(low / 2) + fl(high / 2), each half
   rounded to nearest even, then s rounded up where its rounding down is above 0 and down elsewhere (activation.py's
   _held_range), an exact zero as IEEE 754's sum gives it; with nearest the exact midpoint (low + high) / 2 rounded to
   nearest even, a zero +0 (activation.py's _finite_part); NaN where an end is not finite; little-endian */
static PyObject *py_held_centers(PyObject *self, PyObject *args) {
    PyObject *ls_obj, *hs_obj, *layout;
    int big, nearest = 0;
    Py_ssize_t n;
    (void)self;
    Py_ssize_t i0, i1;
    if (!PyArg_ParseTuple(args, "SSOpnnn|p", &ls_obj, &hs_obj, &layout, &big, &n, &i0, &i1, &nearest)) return NULL;
    partfmt pf;
    bigint nan[2];
    for (int k = 0; k < 2; k++) big_init(&nan[k]);
    value e[2], h[2], out, none;
    for (int k = 0; k < 2; k++) {
        dyad_init(&e[k].v);
        dyad_init(&h[k].v);
    }
    dyad_init(&out.v);
    dyad_init(&none.v);
    none.kind = VALUE_NAN;
    none.neg = 0;
    dyad t;
    dyad_init(&t);
    const unsigned char *ls, *hs;
    unsigned char *centers = NULL;
    PyObject *result = NULL;
    if (n < 0 || root_operand(ls_obj, layout, &pf, nan, &ls, (size_t)n) || root_operand(hs_obj, layout, &pf, nan, &hs, (size_t)n)) goto done;
    if (pf.is_int || i0 < 0 || i1 < i0 || i1 > n) {
        PyErr_SetString(PyExc_ValueError, "held_centers: the format or the range");
        goto done;
    }
    size_t size = part_size(&pf), count = (size_t)(i1 - i0);
    centers = malloc(count * size + 1);
    if (!centers) {
        PyErr_NoMemory();
        goto done;
    }
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = (size_t)i0; !rc && i < (size_t)i1; i++) {
        if ((rc = part_read(&e[0], &pf, ls, i, big)) || (rc = part_read(&e[1], &pf, hs, i, big))) break;
        if (e[0].kind != VALUE_FINITE || e[1].kind != VALUE_FINITE) {
            rc = part_write(centers, i - (size_t)i0, &pf, &none);
            continue;
        }
        if (nearest) {
            if ((rc = dyad_add_exact(&t, &e[0].v, &e[1].v)) || (rc = dyad_shift(&t, -1)) ||
                (rc = rounded_value(&out, &pf.f, &t, dyad_sign(&t) < 0, ROUND_NEAREST_EVEN)))
                break;
            rc = part_write(centers, i - (size_t)i0, &pf, &out);
            continue;
        }
        /* each half to nearest even, a zero keeping its end's sign */
        for (int k = 0; !rc && k < 2; k++)
            if (!(rc = dyad_copy(&t, &e[k].v)) && !(rc = dyad_shift(&t, -1))) rc = rounded_value(&h[k], &pf.f, &t, e[k].neg, ROUND_NEAREST_EVEN);
        if (rc || (rc = dyad_add_exact(&t, &h[0].v, &h[1].v))) break;
        /* a zero sum: the halves' sign where both are zeros of one sign, else -0 down and +0 up */
        int zeros = !h[0].v.m.n && !h[1].v.m.n, same = zeros && h[0].neg == h[1].neg;
        if ((rc = rounded_value(&out, &pf.f, &t, same ? h[0].neg : 1, ROUND_TOWARD_NEGATIVE))) break;
        if (out.kind == VALUE_FINITE && !out.neg && out.v.m.n && (rc = rounded_value(&out, &pf.f, &t, same ? h[0].neg : 0, ROUND_TOWARD_POSITIVE))) break;
        rc = part_write(centers, i - (size_t)i0, &pf, &out);
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)centers, (Py_ssize_t)(count * size));
done:
    free(centers);
    for (int k = 0; k < 2; k++) {
        big_free(&nan[k]);
        dyad_free(&e[k].v);
        dyad_free(&h[k].v);
    }
    dyad_free(&out.v);
    dyad_free(&none.v);
    dyad_free(&t);
    return result;
}

/* product_ends(a, a_layout, a_big, b, b_layout, b_big, out_layout, n, i0, i1): for elements i0 .. i1 - 1 the outputs
   of the exact product a b (b of one element: that element throughout) rounded to nearest in the format out with either
   tie and IEEE overflow, as multiply gives them for exact operands with the compute format out and no flush (Lemma F's
   one term; activation.py's _exact_products): the least and the greatest finite one (NaN at both where none is finite;
   a zero end +0, as the bounds give it) and the flags of the others, a product of non-finite factors by IEEE rules;
   (lows, highs, flags), little-endian */
static PyObject *py_product_ends(PyObject *self, PyObject *args) {
    PyObject *a_obj, *al, *b_obj, *bl, *ol;
    int abig, bbig;
    Py_ssize_t n, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpSOpOnnn", &a_obj, &al, &abig, &b_obj, &bl, &bbig, &ol, &n, &i0, &i1)) return NULL;
    partfmt pa, pb, po;
    bigint nan[6], bits;
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    big_init(&bits);
    value a, b, r[2], none;
    dyad_init(&a.v);
    dyad_init(&b.v);
    dyad_init(&r[0].v);
    dyad_init(&r[1].v);
    dyad_init(&none.v);
    none.kind = VALUE_NAN;
    none.neg = 0;
    dyad t;
    dyad_init(&t);
    const unsigned char *as, *bs;
    Py_ssize_t bn;
    unsigned char *lows = NULL, *highs = NULL, *flags = NULL;
    PyObject *result = NULL;
    if (n < 0 || root_operand(a_obj, al, &pa, nan, &as, (size_t)n) || partfmt_load(bl, &pb, nan + 2) || partfmt_load(ol, &po, nan + 4) ||
        data_load(b_obj, &bs, &bn))
        goto done;
    size_t bsize = part_size(&pb), size = part_size(&po), count = (size_t)(i1 - i0);
    int one = (size_t)bn == bsize;
    if (pa.is_int || pb.is_int || po.is_int || i0 < 0 || i1 < i0 || i1 > n || (!one && (size_t)bn < (size_t)n * bsize)) {
        PyErr_SetString(PyExc_ValueError, "product_ends: the formats, the operands or the range");
        goto done;
    }
    lows = malloc(count * size + 1);
    highs = malloc(count * size + 1);
    flags = malloc(count + 1);
    if (!lows || !highs || !flags) {
        PyErr_NoMemory();
        goto done;
    }
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = (size_t)i0; !rc && i < (size_t)i1; i++) {
        size_t at = i - (size_t)i0;
        if ((rc = part_read(&a, &pa, as, i, abig)) || (rc = part_read(&b, &pb, bs, one ? 0 : i, bbig))) break;
        int neg = a.neg != b.neg, f = 0;
        const value *lo = &none, *hi = &none;
        if (a.kind == VALUE_NAN || b.kind == VALUE_NAN || (a.kind == VALUE_INFINITE && b.kind == VALUE_FINITE && !b.v.m.n) ||
            (b.kind == VALUE_INFINITE && a.kind == VALUE_FINITE && !a.v.m.n)) {
            f = FLAG_NAN;
        } else if (a.kind == VALUE_INFINITE || b.kind == VALUE_INFINITE) {
            f = neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
        } else {
            /* the product rounded to nearest with ties to even, then away */
            if ((rc = dyad_mul_exact(&t, &a.v, &b.v))) break;
            for (int k = 0; !rc && k < 2; k++) {
                if (!t.m.n) {
                    r[k].kind = VALUE_FINITE;
                    r[k].neg = neg;
                    rc = dyad_set_si(&r[k].v, 0, 0);
                } else if (!(rc = encode_dyad(&bits, &po.f, &t, k ? ROUND_NEAREST_AWAY : ROUND_NEAREST_EVEN, OVERFLOW_IEEE))) {
                    rc = quotient_decode_value(&r[k], &po.f, &bits);
                }
            }
            for (int k = 0; !rc && k < 2; k++) {
                if (r[k].kind != VALUE_FINITE) {
                    f |= r[k].kind == VALUE_NAN ? FLAG_NAN : r[k].neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                    continue;
                }
                /* a range's end that is zero is +0, as the bounds give it */
                if (!r[k].v.m.n) r[k].neg = 0;
                if (lo == &none || value_order(&r[k], lo) < 0) lo = &r[k];
                if (hi == &none || value_order(&r[k], hi) > 0) hi = &r[k];
            }
        }
        if (rc || (rc = part_write(lows, at, &po, lo)) || (rc = part_write(highs, at, &po, hi))) break;
        flags[at] = (unsigned char)f;
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    {
        const void *data[3] = {lows, highs, flags};
        size_t lengths[3] = {count * size, count * size, count};
        result = bytes_tuple(3, data, lengths, -1);
    }
done:
    free(lows);
    free(highs);
    free(flags);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    big_free(&bits);
    dyad_free(&a.v);
    dyad_free(&b.v);
    dyad_free(&r[0].v);
    dyad_free(&r[1].v);
    dyad_free(&none.v);
    dyad_free(&t);
    return result;
}

/* r = x rounded to nearest in f, ties to even or (away) away from zero, IEEE overflow; a zero x gives +0 */
static int nearest_value(value *r, const floatfmt *f, const dyad *x, int away, bigint *bits) {
    if (!x->m.n) {
        r->kind = VALUE_FINITE;
        r->neg = 0;
        return dyad_set_si(&r->v, 0, 0);
    }
    int rc = encode_dyad(bits, f, x, away ? ROUND_NEAREST_AWAY : ROUND_NEAREST_EVEN, OVERFLOW_IEEE);
    return rc ? rc : quotient_decode_value(r, f, bits);
}

/* fma_ends(a, a_layout, a_big, b, b_layout, b_big, c, c_layout, c_big, out_layout, negate, n, i0, i1): for elements
   i0 .. i1 - 1 the outputs of the one-term gemm s = a b + c (with negate, c - a b) for exact a, b and c (each of n
   elements, or one element throughout) in the format out: the product fused into the sum or rounded first, each
   rounding to nearest with either tie and IEEE overflow, as gemm gives them for exact operands with the compute format
   out and no flush (activation.py's _exact_fma): the least and the greatest finite one (NaN at both where none is
   finite; a zero end +0, as the bounds give it) and the flags of the others; +-inf and NaN where an operand is not
   finite (no caller passes one); (lows, highs, flags), little-endian */
static PyObject *py_fma_ends(PyObject *self, PyObject *args) {
    PyObject *obj[3], *lay[3], *ol;
    int big[3], negate;
    Py_ssize_t n, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpSOpSOpOpnnn", &obj[0], &lay[0], &big[0], &obj[1], &lay[1], &big[1], &obj[2], &lay[2], &big[2], &ol, &negate,
                          &n, &i0, &i1))
        return NULL;
    partfmt pf[3], po;
    bigint nan[8], bits;
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    big_init(&bits);
    value x[3], r[6], p, none;
    for (int k = 0; k < 3; k++) dyad_init(&x[k].v);
    dyad_init(&p.v);
    for (int k = 0; k < 6; k++) dyad_init(&r[k].v);
    dyad_init(&none.v);
    none.kind = VALUE_NAN;
    none.neg = 0;
    dyad t, s;
    dyad_init(&t);
    dyad_init(&s);
    const unsigned char *data[3];
    int one[3];
    unsigned char *lows = NULL, *highs = NULL, *flags = NULL;
    PyObject *result = NULL;
    if (partfmt_load(ol, &po, nan + 6)) goto done;
    for (int k = 0; k < 3; k++) {
        Py_ssize_t len;
        if (partfmt_load(lay[k], &pf[k], nan + 2 * k) || data_load(obj[k], &data[k], &len)) goto done;
        size_t width = part_size(&pf[k]);
        one[k] = (size_t)len == width;
        if (pf[k].is_int || (!one[k] && (n < 0 || (size_t)len < (size_t)n * width))) {
            PyErr_SetString(PyExc_ValueError, "fma_ends: the formats, the operands or the range");
            goto done;
        }
    }
    if (po.is_int || n < 0 || i0 < 0 || i1 < i0 || i1 > n) {
        PyErr_SetString(PyExc_ValueError, "fma_ends: the formats, the operands or the range");
        goto done;
    }
    size_t size = part_size(&po), count = (size_t)(i1 - i0);
    lows = malloc(count * size + 1);
    highs = malloc(count * size + 1);
    flags = malloc(count + 1);
    if (!lows || !highs || !flags) {
        PyErr_NoMemory();
        goto done;
    }
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = (size_t)i0; !rc && i < (size_t)i1; i++) {
        size_t at = i - (size_t)i0;
        for (int k = 0; !rc && k < 3; k++) rc = part_read(&x[k], &pf[k], data[k], one[k] ? 0 : i, big[k]);
        if (rc) break;
        int f = 0, m = 0;
        const value *lo = &none, *hi = &none;
        if (x[0].kind != VALUE_FINITE || x[1].kind != VALUE_FINITE || x[2].kind != VALUE_FINITE) {
            f = FLAG_PLUS_INF | FLAG_MINUS_INF | FLAG_NAN;
        } else if (!(rc = dyad_mul_exact(&t, &x[0].v, &x[1].v)) && !(rc = negate ? dyad_neg(&t, &t) : 0) &&
                   !(rc = dyad_add_exact(&s, &t, &x[2].v))) {
            /* r[0], r[1]: the fused value rounded with ties to even, then away; r[2] .. r[5]: the product rounded with
               each tie, then its sum with c with each tie */
            for (int k = 0; !rc && k < 2; k++) rc = nearest_value(&r[m++], &po.f, &s, k, &bits);
            for (int k = 0; !rc && k < 2; k++) {
                if ((rc = nearest_value(&p, &po.f, &t, k, &bits))) break;
                if (p.kind != VALUE_FINITE) {
                    /* an infinite product plus a finite c: that infinity */
                    f |= p.neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                    continue;
                }
                if ((rc = dyad_add_exact(&s, &p.v, &x[2].v))) break;
                for (int j = 0; !rc && j < 2; j++) rc = nearest_value(&r[m++], &po.f, &s, j, &bits);
            }
            for (int k = 0; !rc && k < m; k++) {
                if (r[k].kind != VALUE_FINITE) {
                    f |= r[k].kind == VALUE_NAN ? FLAG_NAN : r[k].neg ? FLAG_MINUS_INF : FLAG_PLUS_INF;
                    continue;
                }
                /* a range's end that is zero is +0, as the bounds give it */
                if (!r[k].v.m.n) r[k].neg = 0;
                if (lo == &none || value_order(&r[k], lo) < 0) lo = &r[k];
                if (hi == &none || value_order(&r[k], hi) > 0) hi = &r[k];
            }
        }
        if (rc || (rc = part_write(lows, at, &po, lo)) || (rc = part_write(highs, at, &po, hi))) break;
        flags[at] = (unsigned char)f;
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    {
        const void *out[3] = {lows, highs, flags};
        size_t lengths[3] = {count * size, count * size, count};
        result = bytes_tuple(3, out, lengths, -1);
    }
done:
    free(lows);
    free(highs);
    free(flags);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    big_free(&bits);
    for (int k = 0; k < 3; k++) dyad_free(&x[k].v);
    dyad_free(&p.v);
    for (int k = 0; k < 6; k++) dyad_free(&r[k].v);
    dyad_free(&none.v);
    dyad_free(&t);
    dyad_free(&s);
    return result;
}

static PyObject *py_select_elements(PyObject *self, PyObject *args) {
    PyObject *m, *a, *b;
    (void)self;
    if (!PyArg_ParseTuple(args, "SSS", &m, &a, &b)) return NULL;
    const unsigned char *ms, *as, *bs;
    Py_ssize_t mn, an, bn;
    if (data_load(m, &ms, &mn) || data_load(a, &as, &an) || data_load(b, &bs, &bn)) return NULL;
    if (an != bn || (mn && an % mn) || (!mn && an)) {
        PyErr_SetString(PyExc_ValueError, "select_elements: the arrays' lengths");
        return NULL;
    }
    size_t width = mn ? (size_t)(an / mn) : 0;
    unsigned char *out = malloc((size_t)an + 1);
    if (!out) return PyErr_NoMemory();
    for (size_t i = 0; i < (size_t)mn; i++) memcpy(out + i * width, (ms[i] ? bs : as) + i * width, width);
    PyObject *result = PyBytes_FromStringAndSize((const char *)out, an);
    free(out);
    return result;
}

/* complex_pow_reference(z, z_layout, z_big, w, w_layout, w_big, out_layout, rounding, overflow, cap, i0, i1, product): the
   reference of elements i0 .. i1 - 1 of z**w for complex z and w (proofs/pow.md, Complex inputs), two parts per element;
   product 1 or 2 gives the composition by IEEE 754's or Annex G's complex product instead where the two differ */
static PyObject *py_complex_pow_reference(PyObject *self, PyObject *args) {
    PyObject *z, *zl, *w, *wl, *out_layout;
    int z_big, w_big, rnd, ovf;
    long long cap;
    Py_ssize_t i0, i1;
    int product;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpSOpOiiLnni", &z, &zl, &z_big, &w, &wl, &w_big, &out_layout, &rnd, &ovf, &cap, &i0, &i1, &product)) return NULL;
    partfmt pz, pw, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *zs, *ws;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || cap < 1 || product < 0 || product > 2) {
        PyErr_SetString(PyExc_ValueError, "complex_pow_reference: the range, the cap, or the product");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 4) || root_operand(z, zl, &pz, nan, &zs, 2 * (size_t)i1) || root_operand(w, wl, &pw, nan + 2, &ws, 2 * (size_t)i1))
        goto done;
    size_t n = 2 * (size_t)(i1 - i0), size = part_size(&out), at = 0;
    if (root_alloc(&o, n * size, n, n * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_pow_reference(o.a, o.b, o.c, &pz, zs, z_big, &pw, ws, w_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf, cap, product, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* complex_function_bounds(fn, method, x, x_layout, x_big, x_radii, x_radii_big, x_marks, compute_layout, flush, units,
   out_layout, f64_layout, rounding, overflow, refs, w, i0, i1): the bounds of elements i0 .. i1 - 1 of the elementary
   function fn of complex values by the method (0 the standard sequence): radii as float64 values and marks as a
   byte per part, each None for an exact operand; units the 13 library functions' ulps as numerators and
   denominators; refs the reference's encodings. (tolerances, lows, highs, flags) as bytes, two parts per element */
static PyObject *py_complex_function_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *compute_layout, *units, *out_layout, *f64_layout, *refs;
    int fn, method, x_big, rx_big, flush, rnd, ovf;
    long long w;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiSOpOpOOpO!OOiiSLnn", &fn, &method, &x, &xl, &x_big, &rx, &rx_big, &mx, &compute_layout, &flush, &PyTuple_Type, &units,
                          &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &i0, &i1))
        return NULL;
    partfmt px;
    floatfmt compute, out, f64;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    int64_t u[2 * L_COUNT];
    int ok = fn >= 0 && fn < FN_COUNT && method >= 0 && method <= 4 && i0 >= 0 && i1 >= i0 && PyTuple_Size(units) == 2 * L_COUNT;
    for (int k = 0; ok && k < 2 * L_COUNT; k++) {
        u[k] = PyLong_AsLongLong(PyTuple_GetItem(units, k));
        if (PyErr_Occurred()) goto done;
        ok = u[k] >= 1;
    }
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "complex_function_bounds: the range, the ulps, the function or the method");
        goto done;
    }
    size_t count = 2 * (size_t)i1, n = 2 * (size_t)(i1 - i0);
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        root_operand(x, xl, &px, nan, &xs, count) || optional_data(rx, &rxs, count * 8, "complex_function_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "complex_function_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "complex_function_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_function_bounds(o.a, o.b, o.c, o.d, fn, method, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1, &compute, flush, u, &out, &f64, size,
                                 rnd, ovf, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* complex_pow_zero_bounds(method, z, z_layout, z_big, z_radii, z_radii_big, z_marks, w, w_layout, w_big, w_radii, w_radii_big, w_marks,
   compute_layout, flush, units, mid_layout, out_layout, f64_layout, rounding, overflow, refs, w, i0, i1): complex pow's bounds of
   elements i0 .. i1 - 1 whose base box holds 0 at a real point w > 0, two parts per element; elsewhere the flags FLAG_ANY alone */
static PyObject *py_complex_pow_zero_bounds(PyObject *self, PyObject *args) {
    PyObject *z, *zl, *rz, *mz, *wv, *wl, *rw, *mw, *compute_layout, *units, *mid_layout, *out_layout, *f64_layout, *refs;
    int method, z_big, rz_big, w_big, rw_big, flush, rnd, ovf;
    long long w;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOSOpOpOOpO!OOOiiSLnn", &method, &z, &zl, &z_big, &rz, &rz_big, &mz, &wv, &wl, &w_big, &rw, &rw_big, &mw,
                          &compute_layout, &flush, &PyTuple_Type, &units, &mid_layout, &out_layout, &f64_layout, &rnd, &ovf, &refs, &w, &i0, &i1))
        return NULL;
    partfmt pz, pw;
    floatfmt compute, mid, out, f64;
    bigint nan[12];
    for (int k = 0; k < 12; k++) big_init(&nan[k]);
    const unsigned char *zs, *rzs, *mzs, *ws, *rws, *mws, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    int64_t u[2 * L_COUNT];
    int ok = method >= 0 && method <= 4 && i0 >= 0 && i1 >= i0 && PyTuple_Size(units) == 2 * L_COUNT;
    for (int k = 0; ok && k < 2 * L_COUNT; k++) {
        u[k] = PyLong_AsLongLong(PyTuple_GetItem(units, k));
        if (PyErr_Occurred()) goto done;
        ok = u[k] >= 1;
    }
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "complex_pow_zero_bounds: the range, the ulps or the method");
        goto done;
    }
    size_t count = 2 * (size_t)i1, n = 2 * (size_t)(i1 - i0);
    if (layout_load(compute_layout, &compute, nan + 4) || layout_load(mid_layout, &mid, nan + 6) || layout_load(out_layout, &out, nan + 8) ||
        layout_load(f64_layout, &f64, nan + 10) || root_operand(z, zl, &pz, nan, &zs, count) || root_operand(wv, wl, &pw, nan + 2, &ws, count) ||
        optional_data(rz, &rzs, count * 8, "complex_pow_zero_bounds: z's radii") || optional_data(mz, &mzs, count, "complex_pow_zero_bounds: z's marks") ||
        optional_data(rw, &rws, count * 8, "complex_pow_zero_bounds: w's radii") || optional_data(mw, &mws, count, "complex_pow_zero_bounds: w's marks") ||
        data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "complex_pow_zero_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_pow_zero_bounds(o.a, o.b, o.c, o.d, method, &pz, zs, z_big, rzs, rz_big, mzs, &pw, ws, w_big, rws, rw_big, mws, (size_t)i0, (size_t)i1,
                                 &compute, flush, u, &mid, &out, &f64, size, rnd, ovf, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 12; k++) big_free(&nan[k]);
    return result;
}

/* complex_function_gradient_reference(fn, g, g_layout, g_big, x, x_layout, x_big, out_layout, rounding, overflow, cap,
   i0, i1): the reference of elements i0 .. i1 - 1 of the gradient of the elementary function fn of complex values
   for the output gradient g; two parts per element: (encodings, entry flags, entry midpoints), or the index of an
   element that the precision cap left undecided */
static PyObject *py_complex_function_gradient_reference(PyObject *self, PyObject *args) {
    PyObject *g, *gl, *x, *xl, *out_layout;
    int fn, g_big, x_big, rnd, ovf;
    long long cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpSOpOiiLnn", &fn, &g, &gl, &g_big, &x, &xl, &x_big, &out_layout, &rnd, &ovf, &cap, &i0, &i1)) return NULL;
    partfmt pg, px, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *gs, *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || fn < 0 || (fn >= FN_COUNT && !(fn > FN_PSI_BASE && fn <= FN_PSI_BASE + FN_PSI_MAX)) || fn == FN_LOG || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "complex_function_gradient_reference: the range, the function or the cap");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, 2 * (size_t)i1) || root_operand(g, gl, &pg, nan + 2, &gs, 2 * (size_t)i1))
        goto done;
    size_t n = 2 * (size_t)(i1 - i0), size = part_size(&out), at = 0;
    if (root_alloc(&o, n * size, n, n * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_function_gradient_reference(o.a, o.b, o.c, fn, &pg, gs, g_big, &px, xs, x_big, (size_t)i0, (size_t)i1, &out.f, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* complex_root_bounds(model, x, x_layout, x_big, x_radii, x_radii_big, x_marks, compute_layout, flush, units, out_layout,
   f64_layout, rounding, overflow, refs, w, i0, i1): the bounds of elements i0 .. i1 - 1 of a complex sqrt(x) (model 0),
   1 / sqrt(x) (model 1) or sqrt(x) by the polar method (model 3) (proofs/sqrt.md, proofs/rsqrt.md): two parts per
   element in the data, the radii (float64), the marks, the reference refs and every output; layouts are the parts';
   units the ulps of the hypot, the square root, atan2, and cos and sin, as eight integers (numerators and
   denominators). (tolerances, lows, highs, flags) as bytes */
static PyObject *py_complex_root_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *compute_layout, *units, *out_layout, *f64_layout, *refs;
    int op, x_big, rx_big, flush, rnd, ovf;
    long long w;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOOpO!OOiiSLnn", &op, &x, &xl, &x_big, &rx, &rx_big, &mx, &compute_layout, &flush, &PyTuple_Type, &units, &out_layout,
                          &f64_layout, &rnd, &ovf, &refs, &w, &i0, &i1))
        return NULL;
    partfmt px;
    floatfmt compute, out, f64;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    Py_ssize_t rn;
    int64_t u[8];
    int ok = (op == ROOT_SQRT || op == ROOT_RSQRT || op == ROOT_SQRT_POLAR) && i0 >= 0 && i1 >= i0 && PyTuple_Size(units) == 8;
    for (int k = 0; ok && k < 8; k++) {
        u[k] = PyLong_AsLongLong(PyTuple_GetItem(units, k));
        if (PyErr_Occurred()) goto done;
        ok = u[k] >= 1;
    }
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "complex_root_bounds: the range, the ulps or the model");
        goto done;
    }
    size_t count = 2 * (size_t)i1, n = 2 * (size_t)(i1 - i0);
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        root_operand(x, xl, &px, nan, &xs, count) || optional_data(rx, &rxs, count * 8, "complex_root_bounds: x's radii") ||
        optional_data(mx, &mxs, count, "complex_root_bounds: x's marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "complex_root_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, n * 8, n * size, n * size, n)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_root_bounds(o.a, o.b, o.c, o.d, op, &px, xs, x_big, rxs, rx_big, mxs, (size_t)i0, (size_t)i1, &compute, flush, u, &out, &f64, size, rnd, ovf,
                             rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* complex_root_normal(op, x, x_layout, x_big, compute_layout, flush, out_layout, rounding, overflow, i0, i1): the
   normal answer of elements i0 .. i1 - 1 of a complex sqrt(x) (op 0) or 1 / sqrt(x) (op 1), two parts per element, as
   bytes */
static PyObject *py_complex_root_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *compute_layout, *out_layout;
    int op, x_big, flush, rnd, ovf;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOiinn", &op, &x, &xl, &x_big, &compute_layout, &flush, &out_layout, &rnd, &ovf, &i0, &i1)) return NULL;
    partfmt px;
    floatfmt compute, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || op < ROOT_SQRT || op > ROOT_RSQRT) {
        PyErr_SetString(PyExc_ValueError, "complex_root_normal: the range or the operation");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, 2 * (size_t)i1))
        goto done;
    size_t n = 2 * (size_t)(i1 - i0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_root_normal(o.a, op, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, flush, &out, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* complex_function_normal(fn, x, x_layout, x_big, compute_layout, flush, out_layout, rounding, overflow, cap, i0, i1):
   the normal answer of elements i0 .. i1 - 1 of the elementary function fn of complex values, two parts per element,
   as bytes, or the element not decided within the cap */
static PyObject *py_complex_function_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *compute_layout, *out_layout;
    int fn, x_big, flush, rnd, ovf;
    long long cap;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iSOpOpOiiLnn", &fn, &x, &xl, &x_big, &compute_layout, &flush, &out_layout, &rnd, &ovf, &cap, &i0, &i1)) return NULL;
    partfmt px;
    floatfmt compute, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (i0 < 0 || i1 < i0 || fn < 0 || (fn >= FN_COUNT && !(fn > FN_PSI_BASE && fn <= FN_PSI_BASE + FN_PSI_MAX)) || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "complex_function_normal: the range, the function or the cap");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, 2 * (size_t)i1))
        goto done;
    size_t n = 2 * (size_t)(i1 - i0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8, at = 0;
    if (root_alloc(&o, n * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_function_normal(o.a, fn, &px, xs, x_big, (size_t)i0, (size_t)i1, &compute, flush, &out, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(n * size));
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* complex_logsumexp_normal(x, x_layout, x_big, n, compute_layout, flush, out_layout, rounding, overflow, cap, r0, r1):
   the normal answer of logsumexp over rows r0 .. r1 - 1 of n complex elements, two parts per row, as bytes, or the
   row not decided within the cap */
static PyObject *py_complex_logsumexp_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *compute_layout, *out_layout;
    int x_big, flush, rnd, ovf;
    long long cap;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnOpOiiLnn", &x, &xl, &x_big, &n, &compute_layout, &flush, &out_layout, &rnd, &ovf, &cap, &r0, &r1)) return NULL;
    partfmt px;
    floatfmt compute, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (r0 < 0 || r1 < r0 || n < 0 || cap < 1) {
        PyErr_SetString(PyExc_ValueError, "complex_logsumexp_normal: the range or the cap");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) ||
        root_operand(x, xl, &px, nan, &xs, 2 * (size_t)r1 * (size_t)n))
        goto done;
    size_t count = 2 * (size_t)(r1 - r0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8, at = 0;
    if (root_alloc(&o, count * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = complex_logsumexp_normal(o.a, &px, xs, x_big, (size_t)r0, (size_t)r1, (size_t)n, &compute, flush, &out, size, rnd, ovf, cap, &at);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_UNDECIDED) {
        result = PyLong_FromSize_t(at);
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(count * size));
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* var's operand sets from a tuple of 1 or 2 tuples (a1, b1, a_bases1, b_bases1, m1, n1, a2, b2, a_bases2, b_bases2,
   m2, n2): the product kernel's operands and addressing of the rows times ones and of each row times itself, per real
   part of the input. */
static int var_parts_load(var_part *parts, int *nparts, PyObject *obj) {
    if (!PyTuple_Check(obj) || PyTuple_Size(obj) < 1 || PyTuple_Size(obj) > 2) {
        PyErr_SetString(PyExc_TypeError, "var: one or two operand sets");
        return -1;
    }
    *nparts = (int)PyTuple_Size(obj);
    for (int p = 0; p < *nparts; p++) {
        PyObject *a1, *b1, *ab1, *bb1, *a2, *b2, *ab2, *bb2;
        Py_ssize_t m1, n1, m2, n2;
        if (!PyArg_ParseTuple(PyTuple_GetItem(obj, p), "OOOOnnOOOOnn", &a1, &b1, &ab1, &bb1, &m1, &n1, &a2, &b2, &ab2, &bb2, &m2, &n2)) return -1;
        parts[p].a1 = operand_get(a1);
        parts[p].b1 = operand_get(b1);
        parts[p].a2 = operand_get(a2);
        parts[p].b2 = operand_get(b2);
        if (!parts[p].a1 || !parts[p].b1 || !parts[p].a2 || !parts[p].b2 || addressing_load(&parts[p].w1, ab1, bb1, m1, n1) ||
            addressing_load(&parts[p].w2, ab2, bb2, m2, n2))
            return -1;
    }
    return 0;
}

static int var_counts_check(long long n, long long cn, long long cd, Py_ssize_t o0, Py_ssize_t o1) {
    if (n < 0 || cd < 1 || o0 < 0 || o1 < o0 || n > (1LL << 40) || cd > (1LL << 20) || cn > (1LL << 60) || cn < -(1LL << 60)) {
        PyErr_SetString(PyExc_ValueError, "var: the count, the correction or the range");
        return -1;
    }
    return 0;
}

/* var_reference(parts, n, correction_num, correction_den, out_layout, rounding, overflow, o0, o1): the exact variance
   of outputs o0 .. o1 - 1 rounded once (proofs/var.md): (encodings, entry flags, entry midpoints) */
static PyObject *py_var_reference(PyObject *self, PyObject *args) {
    PyObject *parts_obj, *out_layout;
    long long n, cn, cd;
    int rnd, ovf, nparts;
    Py_ssize_t o0, o1;
    (void)self;
    int root = 0;
    if (!PyArg_ParseTuple(args, "OLLLOiinn|p", &parts_obj, &n, &cn, &cd, &out_layout, &rnd, &ovf, &o0, &o1, &root)) return NULL;
    var_part parts[2];
    floatfmt out;
    bigint nan[2];
    big_init(&nan[0]);
    big_init(&nan[1]);
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (var_counts_check(n, cn, cd, o0, o1) || var_parts_load(parts, &nparts, parts_obj) || layout_load(out_layout, &out, nan)) goto done;
    size_t count = (size_t)(o1 - o0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = var_reference_run(o.a, o.b, o.c, parts, nparts, n, cn, cd, &out, rnd, ovf, (size_t)o0, count, root);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    big_free(&nan[0]);
    big_free(&nan[1]);
    return result;
}

/* welford_normal(x, x_layout, x_big, n, compute_layout, flush, lanes, of_mean, half, out_layout, rounding, overflow, o0, o1):
   layer_norm's normal answer for the mean (of_mean) or the variance of rows o0 .. o1 - 1 of n elements: PyTorch's CPU
   moments kernel as the ARM builds compute it at `lanes` vector lanes, step by step in the compute format, half for a
   16-bit input (proofs/layer_norm.md, The normal answer), as bytes */
static PyObject *py_welford_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *compute_layout, *out_layout;
    int x_big, flush, lanes, of_mean, half, rnd, ovf;
    Py_ssize_t n, o0, o1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnOpippOiinn", &x, &xl, &x_big, &n, &compute_layout, &flush, &lanes, &of_mean, &half, &out_layout, &rnd, &ovf, &o0, &o1))
        return NULL;
    partfmt px;
    floatfmt compute, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (o0 < 0 || o1 < o0 || n < 1 || (lanes != 2 && lanes != 4)) {
        PyErr_SetString(PyExc_ValueError, "welford_normal: the range, the count or the lanes");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, (size_t)o1 * (size_t)n))
        goto done;
    if (px.is_int) {
        PyErr_SetString(PyExc_ValueError, "welford_normal: the input's format");
        goto done;
    }
    size_t total = (size_t)(o1 - o0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, total * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = welford_normal_run(o.a, &px, xs, x_big, (size_t)n, (size_t)o0, (size_t)o1, &compute, flush, lanes, of_mean, half, &out, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(total * size));
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* welford_variants(x, x_layout, x_big, n, compute_layout, variants, half, out_layout, rounding, overflow, o0, o1):
   PyTorch's CPU moments kernel on rows o0 .. o1 - 1 of n elements for each build variant, a tuple of (lanes, fmadd fused,
   contracted, flush: 0, 1 ARM's rule, or 2 x86's) (proofs/var.md, PyTorch's CPU kernel, replayed): (means, variances), each the variants' rows in
   turn, encoded in out, as bytes */
static PyObject *py_welford_variants(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *compute_layout, *out_layout, *variant_list;
    int x_big, half, rnd, ovf;
    Py_ssize_t n, o0, o1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnOO!pOiinn", &x, &xl, &x_big, &n, &compute_layout, &PyTuple_Type, &variant_list, &half, &out_layout, &rnd, &ovf, &o0, &o1))
        return NULL;
    partfmt px;
    floatfmt compute, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    int *variants = NULL;
    Py_ssize_t count = PyTuple_Size(variant_list);
    if (o0 < 0 || o1 < o0 || n < 1 || count < 1 || count > 64) {
        PyErr_SetString(PyExc_ValueError, "welford_variants: the range, the count or the variants");
        goto done;
    }
    if (!(variants = PyMem_Malloc((size_t)count * 4 * sizeof *variants))) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t v = 0; v < count; v++) {
        PyObject *t = PyTuple_GetItem(variant_list, v);
        if (!t || !PyTuple_Check(t) || PyTuple_Size(t) != 4) {
            PyErr_SetString(PyExc_ValueError, "welford_variants: a variant is (lanes, fused, contracted, flush)");
            goto done;
        }
        for (int i = 0; i < 4; i++) {
            long value = PyLong_AsLong(PyTuple_GetItem(t, i));
            if (value == -1 && PyErr_Occurred()) goto done;
            variants[4 * v + i] = (int)value;
        }
        if (variants[4 * v] < 1 || variants[4 * v] > 8) {
            PyErr_SetString(PyExc_ValueError, "welford_variants: the lanes");
            goto done;
        }
        if (variants[4 * v + 3] < 0 || variants[4 * v + 3] > FEMU_FLUSH_X86) {
            PyErr_SetString(PyExc_ValueError, "welford_variants: a variant's flush, 0, 1 (ARM's rule), or 2 (x86's)");
            goto done;
        }
    }
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, (size_t)o1 * (size_t)n))
        goto done;
    if (px.is_int) {
        PyErr_SetString(PyExc_ValueError, "welford_variants: the input's format");
        goto done;
    }
    size_t total = (size_t)(o1 - o0) * (size_t)count, size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, total * size, total * size, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = welford_variants_run(o.a, o.b, &px, xs, x_big, (size_t)n, (size_t)o0, (size_t)o1, &compute, variants, (size_t)count, half, &out, size, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    PyObject *means = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(total * size));
    PyObject *vars = means ? PyBytes_FromStringAndSize((const char *)o.b, (Py_ssize_t)(total * size)) : NULL;
    if (vars) result = PyTuple_Pack(2, means, vars);
    Py_XDECREF(means);
    Py_XDECREF(vars);
done:
    PyMem_Free(variants);
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* var_welford(parts, radii, marks, n, correction_num, correction_den, compute_layout, flush, out_layout, f64_layout,
   rounding, overflow, w, refs, o0, o1[, means, mean_layout, tree_h, tree_s2, of_mean, levels, count_r]): var_welford's
   bounds of outputs o0 .. o1 - 1 (proofs/var.md): radii a tuple of each part's radii operand (the rows') or None, marks a
   byte per output or None, refs the reference's encodings of those outputs; levels a known kernel's per-level tree, and
   count_r the most roundings in a count of a known tree (CUDA's group trees past the format's exact integers). (tolerances,
   lows, highs, flags) as bytes */
static PyObject *py_var_welford(PyObject *self, PyObject *args) {
    PyObject *parts_obj, *radii, *marks, *compute_layout, *out_layout, *f64_layout, *refs, *means_obj = Py_None, *mean_layout = Py_None,
             *levels_obj = Py_None;
    long long n, cn, cd, w, tree_h = 0, tree_s2 = 0, count_r = 0;
    int flush, rnd, ovf, nparts, of_mean = 0;
    Py_ssize_t o0, o1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOLLLOpOOiiLSnn|OOLLpOL", &parts_obj, &radii, &marks, &n, &cn, &cd, &compute_layout, &flush, &out_layout, &f64_layout,
                          &rnd, &ovf, &w, &refs, &o0, &o1, &means_obj, &mean_layout, &tree_h, &tree_s2, &of_mean, &levels_obj, &count_r))
        return NULL;
    /* levels: (kind, H, T, L, alpha, beta, kappa, q0 .. q9, s), each coefficient a pair (m, e) for m 2**e */
    welford_levels lv;
    dyad *lv_dyads[14] = {&lv.alpha, &lv.beta, &lv.kappa};
    for (int k = 0; k < 10; k++) lv_dyads[3 + k] = &lv.q[k];
    lv_dyads[13] = &lv.s;
    for (int k = 0; k < 14; k++) dyad_init(lv_dyads[k]);
    int with_levels = levels_obj != Py_None;
    if (count_r < 0) {
        PyErr_SetString(PyExc_ValueError, "var_welford: the counts' roundings");
        for (int k = 0; k < 14; k++) dyad_free(lv_dyads[k]);
        return NULL;
    }
    if (with_levels) {
        int ok = PyTuple_Check(levels_obj) && PyTuple_Size(levels_obj) == 18;
        long long head[4];
        for (int k = 0; ok && k < 4; k++) {
            head[k] = PyLong_AsLongLong(PyTuple_GetItem(levels_obj, k));
            if (head[k] == -1 && PyErr_Occurred()) ok = 0;
        }
        for (int k = 0; ok && k < 14; k++) {
            long long m, e;
            if (!PyArg_ParseTuple(PyTuple_GetItem(levels_obj, 4 + k), "LL", &m, &e) || dyad_set_si(lv_dyads[k], m, e)) ok = 0;
        }
        if (!ok || head[0] < 0 || head[0] > 2 || head[1] < 0 || head[2] < 0 || head[3] < 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "var_welford: the levels");
            for (int k = 0; k < 14; k++) dyad_free(lv_dyads[k]);
            return NULL;
        }
        lv.kind = (int)head[0], lv.H = head[1], lv.T = head[2], lv.L = head[3];
    }
    var_part parts[2];
    const operand *ras[2] = {NULL, NULL};
    var_means means[2];
    partfmt pm;
    floatfmt compute, out, f64;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *ms, *rs;
    Py_ssize_t rn;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (var_counts_check(n, cn, cd, o0, o1) || var_parts_load(parts, &nparts, parts_obj) || layout_load(compute_layout, &compute, nan) ||
        layout_load(out_layout, &out, nan + 2) || layout_load(f64_layout, &f64, nan + 4) || optional_data(marks, &ms, (size_t)o1, "var_welford: the marks") ||
        data_load(refs, &rs, &rn))
        goto done;
    if (tree_h < 0 || tree_s2 < 0 || (of_mean && (nparts != 1 || means_obj != Py_None || cn != 0))) {
        PyErr_SetString(PyExc_ValueError, "var_welford: the tree, or the mean's bounds of one part without a correction");
        goto done;
    }
    if (radii != Py_None) {
        if (!PyTuple_Check(radii) || PyTuple_Size(radii) != nparts) {
            PyErr_SetString(PyExc_TypeError, "var_welford: a radii operand per part");
            goto done;
        }
        for (int p = 0; p < nparts; p++)
            if (!(ras[p] = operand_get(PyTuple_GetItem(radii, p)))) goto done;
    }
    size_t count = (size_t)(o1 - o0), size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "var_welford: the reference");
        goto done;
    }
    if (means_obj != Py_None) {
        /* the two-pass method: per part (lows, highs, flags or None) of the means, in mean_layout's format */
        if (!PyTuple_Check(means_obj) || PyTuple_Size(means_obj) != nparts || partfmt_load(mean_layout, &pm, nan + 6)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "var_welford: the means of each part");
            goto done;
        }
        for (int p = 0; p < nparts; p++) {
            PyObject *lo, *hi, *fl;
            Py_ssize_t len;
            if (!PyArg_ParseTuple(PyTuple_GetItem(means_obj, p), "SSO", &lo, &hi, &fl) || data_load(lo, &means[p].low, &len) ||
                (size_t)len < (size_t)o1 * part_size(&pm) || data_load(hi, &means[p].high, &len) || (size_t)len < (size_t)o1 * part_size(&pm) ||
                optional_data(fl, &means[p].flags, (size_t)o1, "var_welford: the means' flags")) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "var_welford: the means' data");
                goto done;
            }
        }
    }
    if (root_alloc(&o, count * 8, count * size, count * size, count)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = var_welford_run(o.a, o.b, o.c, o.d, parts, radii != Py_None ? ras : NULL, nparts, ms, n, cn, cd, &compute, flush, &out, &f64, rnd, ovf, w, rs,
                         (size_t)o0, count, means_obj != Py_None ? means : NULL, &pm, tree_h, tree_s2, of_mean, with_levels ? &lv : NULL,
                         count_r);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {count * 8, count * size, count * size, count};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    for (int k = 0; k < 14; k++) dyad_free(lv_dyads[k]);
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* var_backward_reference(part, g, g_layout, g_big, n, correction_num, correction_den, out_layout, rounding, overflow,
   o0, o1): the reference of var's gradient for the rows of outputs o0 .. o1 - 1 of one real part, k entries per
   output (proofs/var.md, The backward): (encodings, entry flags, entry midpoints) */
static PyObject *py_var_backward_reference(PyObject *self, PyObject *args) {
    PyObject *part_obj, *g, *gl, *out_layout;
    long long n, cn, cd;
    int g_big, rnd, ovf, nparts;
    Py_ssize_t o0, o1;
    (void)self;
    int root = 0;
    if (!PyArg_ParseTuple(args, "OSOpLLLOiinn|p", &part_obj, &g, &gl, &g_big, &n, &cn, &cd, &out_layout, &rnd, &ovf, &o0, &o1, &root)) return NULL;
    var_part parts[2];
    partfmt pg;
    floatfmt out;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    const unsigned char *gs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (var_counts_check(n, cn, cd, o0, o1) || var_parts_load(parts, &nparts, part_obj) || nparts > (root ? 2 : 1) || layout_load(out_layout, &out, nan) ||
        root_operand(g, gl, &pg, nan + 2, &gs, (size_t)o1)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "var_backward_reference: one operand set");
        goto done;
    }
    size_t count = (size_t)(o1 - o0) * parts[0].a1->cols, size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = var_backward_reference_run(o.a, o.b, o.c, &parts[0], &pg, gs, g_big, n, cn, cd, &out, rnd, ovf, (size_t)o0, (size_t)(o1 - o0), root,
                                    root && nparts == 2 ? &parts[1] : NULL);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* running_reference(x, x_layout, x_big, n, out_layout, rounding, overflow, r0, r1): every prefix sum of rows r0 .. r1 - 1
   of a rows x n array, exact and rounded once (proofs/cumulative_sum.md): (encodings, entry flags, entry midpoints),
   or (None, position, exact value) for an integer prefix outside its format with overflow "error" */
static PyObject *py_running_reference(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *out_layout;
    int x_big, rnd, ovf;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnOiinn", &x, &xl, &x_big, &n, &out_layout, &rnd, &ovf, &r0, &r1)) return NULL;
    partfmt px, out;
    bigint nan[4], bad_value;
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    big_init(&bad_value);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (n < 0 || r0 < 0 || r1 < r0) {
        PyErr_SetString(PyExc_ValueError, "running_reference: the range");
        goto done;
    }
    if (partfmt_load(out_layout, &out, nan + 2) || root_operand(x, xl, &px, nan, &xs, (size_t)r1 * (size_t)n)) goto done;
    size_t count = (size_t)(r1 - r0) * (size_t)n, size = part_size(&out), bad = 0;
    if (root_alloc(&o, count * size, count, count * ENTRY_WIDTH, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = running_reference_run(o.a, o.b, o.c, &px, xs, x_big, (size_t)r0, (size_t)r1, (size_t)n, &out, rnd, ovf, &bad, &bad_value);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_INT_OVERFLOW) {
        result = Py_BuildValue("(OnN)", Py_None, (Py_ssize_t)bad, int_store(&bad_value));
        goto done;
    }
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {o.a, o.b, o.c};
    const size_t lengths[3] = {count * size, count, count * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    big_free(&bad_value);
    return result;
}

/* running_bounds(x, x_layout, x_big, radii, radii_big, marks, n, compute_layout, flush, normal, out_layout, f64_layout,
   rounding, overflow, refs, w, r0, r1): the bounds of every prefix of rows r0 .. r1 - 1 (proofs/cumulative_sum.md);
   radii as float64 values and marks a byte per element, each None for exact inputs; refs the reference's encodings of
   those rows. (tolerances, lows, highs, flags) as bytes */
static PyObject *py_running_bounds(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *rx, *mx, *compute_layout, *out_layout, *f64_layout, *refs;
    int x_big, rx_big, flush, normal, rnd, ovf;
    long long w;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOpOnOppOOiiSLnn", &x, &xl, &x_big, &rx, &rx_big, &mx, &n, &compute_layout, &flush, &normal, &out_layout, &f64_layout,
                          &rnd, &ovf, &refs, &w, &r0, &r1))
        return NULL;
    partfmt px, pc;
    floatfmt compute, out, f64;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *xs, *rxs, *mxs, *rs;
    Py_ssize_t rn;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (n < 0 || r0 < 0 || r1 < r0) {
        PyErr_SetString(PyExc_ValueError, "running_bounds: the range");
        goto done;
    }
    size_t total = (size_t)r1 * (size_t)n, count = (size_t)(r1 - r0) * (size_t)n;
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || layout_load(f64_layout, &f64, nan + 6) ||
        root_operand(x, xl, &px, nan, &xs, total) || optional_data(rx, &rxs, total * 8, "running_bounds: the radii") ||
        optional_data(mx, &mxs, total, "running_bounds: the marks") || data_load(refs, &rs, &rn))
        goto done;
    size_t size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if ((size_t)rn < count * size) {
        PyErr_SetString(PyExc_ValueError, "running_bounds: the reference");
        goto done;
    }
    if (root_alloc(&o, count * 8, count * size, count * size, count)) goto done;
    int rc, holds = 0;
    pc.is_int = 0;
    pc.f = compute;
    Py_BEGIN_ALLOW_THREADS
    rc = px.is_int ? 0 : format_holds(&holds, &pc, &px);
    if (!rc)
        rc = running_bounds_run(o.a, o.b, o.c, o.d, &px, xs, x_big, rxs, rx_big, mxs, (size_t)r0, (size_t)r1, (size_t)n, &compute, flush, normal, holds, &out,
                                &f64, rnd, ovf, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {o.a, o.b, o.c, o.d};
    const size_t lengths[4] = {count * 8, count * size, count * size, count};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    root_release(&o);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* running_normal(x, x_layout, x_big, n, compute_layout, flush, out_layout, rounding, overflow, r0, r1): the normal
   answer of every prefix of rows r0 .. r1 - 1 (proofs/cumulative_sum.md), as bytes */
static PyObject *py_running_normal(PyObject *self, PyObject *args) {
    PyObject *x, *xl, *compute_layout, *out_layout;
    int x_big, flush, rnd, ovf;
    Py_ssize_t n, r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnOpOiinn", &x, &xl, &x_big, &n, &compute_layout, &flush, &out_layout, &rnd, &ovf, &r0, &r1)) return NULL;
    partfmt px;
    floatfmt compute, out;
    bigint nan[6];
    for (int k = 0; k < 6; k++) big_init(&nan[k]);
    const unsigned char *xs;
    root_buffers o = {NULL, NULL, NULL, NULL};
    PyObject *result = NULL;
    if (n < 0 || r0 < 0 || r1 < r0) {
        PyErr_SetString(PyExc_ValueError, "running_normal: the range");
        goto done;
    }
    if (layout_load(compute_layout, &compute, nan + 2) || layout_load(out_layout, &out, nan + 4) || root_operand(x, xl, &px, nan, &xs, (size_t)r1 * (size_t)n))
        goto done;
    size_t count = (size_t)(r1 - r0) * (size_t)n, size = (size_t)(1 + out.exp_bits + out.man_bits) / 8;
    if (root_alloc(&o, count * size, 0, 0, 0)) goto done;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = running_normal_run(o.a, &px, xs, x_big, (size_t)r0, (size_t)r1, (size_t)n, &compute, flush, &out, rnd, ovf);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    result = PyBytes_FromStringAndSize((const char *)o.a, (Py_ssize_t)(count * size));
done:
    root_release(&o);
    for (int k = 0; k < 6; k++) big_free(&nan[k]);
    return result;
}

/* fft_tolerance(data, layout, big_endian, shape, axes, ns, full, options, kind, parts, radii, radii_layout, radii_big, norm,
   compute_layout, flush, ulps_num, ulps_den, out_layout, f64_layout, rounding, overflow, entry_flags, entry_mids, refs,
   b0, b1, o0, o1, sums): the tolerance of blocks b0 .. b1, kept entries o0 .. o1 of each, as fft_reference has them
   (proofs/fft.md, The tolerance): the stored inputs, their radii (float64 parts, or None), the reference's entries and
   encodings in the output array's layout, one block's input sums from fft_tolerance_sums (all its ranges, in order)
   or None, and a named algorithm's plan (fft_tolerance_blocks' codes, a tuple of ints) or None, whose sums carry
   squares; (tolerances, lows, highs, flags) as bytes, block by block */
static PyObject *py_fft_tolerance(PyObject *self, PyObject *args) {
    PyObject *data, *layout, *shape, *axes, *ns, *full, *radii, *radii_layout, *compute_layout, *out_layout, *f64_layout, *eflags, *emids, *refs, *sums,
        *plan_codes;
    int big_endian, options, kind, parts, radii_big, norm, flush, rnd, ovf;
    Py_ssize_t b0, b1, o0, o1;
    long long ulps_num, ulps_den;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOOOOiiiOOpiOpLLOOiiSSSnnnnOO", &data, &layout, &big_endian, &shape, &axes, &ns, &full, &options, &kind, &parts, &radii,
                          &radii_layout, &radii_big, &norm, &compute_layout, &flush, &ulps_num, &ulps_den, &out_layout, &f64_layout, &rnd, &ovf, &eflags,
                          &emids, &refs, &b0, &b1, &o0, &o1, &sums, &plan_codes))
        return NULL;
    int64_t *plan = NULL;
    size_t plan_len = 0;
    partfmt f, rf, F, out, f64;
    bigint nan[10];
    for (int k = 0; k < 10; k++) big_init(&nan[k]);
    const unsigned char *src, *rsrc = NULL, *fsrc, *msrc, *esrc;
    Py_ssize_t len, rlen = 0, flen, mlen, elen;
    unsigned char *tol = NULL, *low = NULL, *high = NULL, *flags = NULL;
    fft_sums *given = NULL;
    size_t ranges = 0;
    PyObject *result = NULL;
    fft_geom g;
    if (kind < FFT_KIND_C2C || kind > FFT_KIND_REAL || geom_load(shape, axes, ns, full, options, kind, parts, &g) || partfmt_load(layout, &f, nan) ||
        partfmt_load(radii_layout, &rf, nan + 2) || partfmt_load(compute_layout, &F, nan + 4) || partfmt_load(out_layout, &out, nan + 6) ||
        partfmt_load(f64_layout, &f64, nan + 8) || data_load(data, &src, &len) || (radii != Py_None && data_load(radii, &rsrc, &rlen)) ||
        data_load(eflags, &fsrc, &flen) || data_load(emids, &msrc, &mlen) || data_load(refs, &esrc, &elen))
        goto done;
    if (plan_codes != Py_None) {
        /* the plan's codes */
        if (!PyTuple_Check(plan_codes)) {
            PyErr_SetString(PyExc_TypeError, "fft_tolerance: the plan");
            goto done;
        }
        plan_len = (size_t)PyTuple_Size(plan_codes);
        if (!(plan = malloc(plan_len * sizeof *plan + 1))) {
            PyErr_NoMemory();
            goto done;
        }
        for (size_t k = 0; k < plan_len; k++) {
            long long v = PyLong_AsLongLong(PyTuple_GetItem(plan_codes, (Py_ssize_t)k));
            if (v == -1 && PyErr_Occurred()) goto done;
            plan[k] = (int64_t)v;
        }
    }
    if (sums != Py_None) {
        /* one block's sums, each (M, R, nonfinite, unbounded), and with a plan (.., N2, R2) */
        if (b1 != b0 + 1 || !PyTuple_Check(sums) || (size_t)PyTuple_Size(sums) != fft_sum_ranges(&g)) {
            PyErr_SetString(PyExc_ValueError, "fft_tolerance: the sums");
            goto done;
        }
        if (!(given = malloc(fft_sum_ranges(&g) * sizeof *given))) {
            PyErr_NoMemory();
            goto done;
        }
        for (; ranges < fft_sum_ranges(&g); ranges++) {
            dyad_init(&given[ranges].M);
            dyad_init(&given[ranges].R);
            dyad_init(&given[ranges].N2);
            dyad_init(&given[ranges].R2);
        }
        for (size_t r = 0; r < ranges; r++) {
            PyObject *item = PyTuple_GetItem(sums, (Py_ssize_t)r);
            if (!PyTuple_Check(item) || PyTuple_Size(item) != (plan ? 6 : 4) || dyad_load(PyTuple_GetItem(item, 0), &given[r].M) ||
                dyad_load(PyTuple_GetItem(item, 1), &given[r].R) ||
                (plan && (dyad_load(PyTuple_GetItem(item, 4), &given[r].N2) || dyad_load(PyTuple_GetItem(item, 5), &given[r].R2)))) {
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "fft_tolerance: the sums");
                goto done;
            }
            given[r].nonfinite = PyObject_IsTrue(PyTuple_GetItem(item, 2)) == 1;
            given[r].unbounded = PyObject_IsTrue(PyTuple_GetItem(item, 3)) == 1;
        }
    }
    size_t all = g.outputs * (size_t)g.oparts, size = part_size(&out), inputs = g.inputs * (size_t)parts,
           slots = (size_t)(b1 > b0 ? b1 - b0 : 0) * (size_t)(o1 > o0 ? o1 - o0 : 0) * (size_t)g.oparts;
    if (b0 < 0 || b1 < b0 || (size_t)b1 > g.B || o0 < 0 || o1 < o0 || (size_t)o1 > g.kept || norm < FFT_NORM_ONE || norm > FFT_NORM_SQRT || ulps_num < 0 || ulps_den < 1 ||
        (size_t)len < inputs * part_size(&f) || (rsrc && (size_t)rlen < inputs * part_size(&rf)) || (size_t)flen < all || (size_t)mlen < all * ENTRY_WIDTH ||
        (size_t)elen < all * size) {
        PyErr_SetString(PyExc_ValueError, "fft_tolerance: the data");
        goto done;
    }
    tol = malloc(slots * 8 + 1);
    low = malloc(slots * size + 1);
    high = malloc(slots * size + 1);
    flags = malloc(slots + 1);
    if (!tol || !low || !high || !flags) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = fft_tolerance_blocks(tol, low, high, flags, &f, src, big_endian, &g, rsrc ? &rf : NULL, rsrc, radii_big, norm, &F.f, flush, ulps_num, ulps_den,
                              &out.f, size, &f64.f, rnd, ovf, fsrc, msrc, esrc, (size_t)b0, (size_t)b1, (size_t)o0, (size_t)o1, given, plan, plan_len);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {tol, low, high, flags};
    const size_t lengths[4] = {slots * 8, slots * size, slots * size, slots};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    free(tol);
    free(low);
    free(high);
    free(flags);
    for (size_t r = 0; r < ranges; r++) {
        dyad_free(&given[r].M);
        dyad_free(&given[r].R);
        dyad_free(&given[r].N2);
        dyad_free(&given[r].R2);
    }
    free(given);
    free(plan);
    for (int k = 0; k < 10; k++) big_free(&nan[k]);
    return result;
}

/* fft_tolerance_sums(data, layout, big_endian, shape, axes, ns, full, options, kind, parts, radii, radii_layout, radii_big, compute_layout,
   flush, out_layout, b, i, per, squares): block b's input sums (proofs/fft.md, The tolerance) over share i of per of its ranges
   (fft_sum_ranges), for fft_tolerance: a tuple of (M, R, nonfinite, unbounded), and with squares (a named algorithm's)
   (M, R, nonfinite, unbounded, N2, R2), the sums as pairs (m, e) */
static PyObject *py_fft_tolerance_sums(PyObject *self, PyObject *args) {
    PyObject *data, *layout, *shape, *axes, *ns, *full, *radii, *radii_layout, *compute_layout, *out_layout;
    int big_endian, options, kind, parts, radii_big, flush, squares;
    Py_ssize_t b, i, per;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOOOOiiiOOpOpOnnnp", &data, &layout, &big_endian, &shape, &axes, &ns, &full, &options, &kind, &parts, &radii, &radii_layout,
                          &radii_big, &compute_layout, &flush, &out_layout, &b, &i, &per, &squares))
        return NULL;
    partfmt f, rf, F, out;
    bigint nan[8];
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    const unsigned char *src, *rsrc = NULL;
    Py_ssize_t len, rlen = 0;
    fft_sums *sums = NULL;
    size_t count = 0;
    PyObject *result = NULL;
    fft_geom g;
    if (kind < FFT_KIND_C2C || kind > FFT_KIND_REAL || geom_load(shape, axes, ns, full, options, kind, parts, &g) || partfmt_load(layout, &f, nan) ||
        partfmt_load(radii_layout, &rf, nan + 2) || partfmt_load(compute_layout, &F, nan + 4) || partfmt_load(out_layout, &out, nan + 6) ||
        data_load(data, &src, &len) || (radii != Py_None && data_load(radii, &rsrc, &rlen)))
        goto done;
    size_t inputs = g.inputs * (size_t)parts, ranges = fft_sum_ranges(&g);
    if (b < 0 || (size_t)b >= g.B || per < 1 || i < 0 || i >= per || (size_t)len < inputs * part_size(&f) || (rsrc && (size_t)rlen < inputs * part_size(&rf))) {
        PyErr_SetString(PyExc_ValueError, "fft_tolerance_sums: the data");
        goto done;
    }
    size_t r0 = ranges * (size_t)i / (size_t)per, r1 = ranges * (size_t)(i + 1) / (size_t)per;
    if (!(sums = malloc((r1 - r0) * sizeof *sums + 1))) {
        PyErr_NoMemory();
        goto done;
    }
    for (; count < r1 - r0; count++) {
        dyad_init(&sums[count].M);
        dyad_init(&sums[count].R);
        dyad_init(&sums[count].N2);
        dyad_init(&sums[count].R2);
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = fft_tolerance_sums(sums, &f, src, big_endian, &g, rsrc ? &rf : NULL, rsrc, radii_big, &F.f, flush, &out.f, (size_t)b, r0, r1, squares);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    if (!(result = PyTuple_New((Py_ssize_t)count))) goto done;
    for (size_t r = 0; r < count; r++) {
        PyObject *M = dyad_store(&sums[r].M, 0), *R = M ? dyad_store(&sums[r].R, 0) : NULL, *N2 = NULL, *R2 = NULL, *item = NULL;
        if (R && squares && (N2 = dyad_store(&sums[r].N2, 0))) R2 = dyad_store(&sums[r].R2, 0);
        if (R && !squares) item = Py_BuildValue("(OOii)", M, R, sums[r].nonfinite, sums[r].unbounded);
        else if (R2) item = Py_BuildValue("(OOiiOO)", M, R, sums[r].nonfinite, sums[r].unbounded, N2, R2);
        Py_XDECREF(M);
        Py_XDECREF(R);
        Py_XDECREF(N2);
        Py_XDECREF(R2);
        if (!item) {
            Py_CLEAR(result);
            goto done;
        }
        PyTuple_SetItem(result, (Py_ssize_t)r, item);
    }
done:
    for (size_t r = 0; r < count; r++) {
        dyad_free(&sums[r].M);
        dyad_free(&sums[r].R);
        dyad_free(&sums[r].N2);
        dyad_free(&sums[r].R2);
    }
    free(sums);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    return result;
}

/* fft_error_model(lengths, kind, real_in, norm, compute_layout, flush, ulps_num, ulps_den, plan): a named algorithm's error
   model (proofs/fft.md, Algorithms, The error model) for a transform over axes of these lengths: (relative, absolute),
   each a pair (m, e), rounded up */
static PyObject *py_fft_error_model(PyObject *self, PyObject *args) {
    PyObject *lengths, *compute_layout, *plan_codes;
    int kind, real_in, norm, flush;
    long long ulps_num, ulps_den;
    (void)self;
    if (!PyArg_ParseTuple(args, "OipiOpLLO", &lengths, &kind, &real_in, &norm, &compute_layout, &flush, &ulps_num, &ulps_den, &plan_codes)) return NULL;
    partfmt F;
    bigint nan[2];
    for (int k = 0; k < 2; k++) big_init(&nan[k]);
    size_t n[FFT_MAX_DIMS];
    int64_t *plan = NULL;
    Py_ssize_t d = PyTuple_Check(lengths) ? PyTuple_Size(lengths) : -1, plan_len = PyTuple_Check(plan_codes) ? PyTuple_Size(plan_codes) : -1;
    PyObject *result = NULL;
    dyad relative, absolute;
    dyad_init(&relative);
    dyad_init(&absolute);
    if (d < 0 || d > FFT_MAX_DIMS || plan_len < 0 || kind < FFT_KIND_C2C || kind > FFT_KIND_REAL || norm < FFT_NORM_ONE || norm > FFT_NORM_SQRT ||
        ulps_num < 0 || ulps_den < 1) {
        PyErr_SetString(PyExc_ValueError, "fft_error_model: the arguments");
        goto done;
    }
    if (partfmt_load(compute_layout, &F, nan)) goto done;
    for (Py_ssize_t a = 0; a < d; a++) {
        Py_ssize_t v = PyLong_AsSsize_t(PyTuple_GetItem(lengths, a));
        if (v < 1) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "fft_error_model: the lengths");
            goto done;
        }
        n[a] = (size_t)v;
    }
    if (!(plan = malloc((size_t)plan_len * sizeof *plan + 1))) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t k = 0; k < plan_len; k++) {
        long long v = PyLong_AsLongLong(PyTuple_GetItem(plan_codes, k));
        if (v == -1 && PyErr_Occurred()) goto done;
        plan[k] = (int64_t)v;
    }
    int rc = fft_error_model(&relative, &absolute, (int)d, n, kind, real_in, norm, &F.f, flush, ulps_num, ulps_den, plan, (size_t)plan_len);
    if (rc) {
        error(rc);
        goto done;
    }
    PyObject *r = dyad_store(&relative, 0), *a = r ? dyad_store(&absolute, 0) : NULL;
    if (a) result = PyTuple_Pack(2, r, a);
    Py_XDECREF(r);
    Py_XDECREF(a);
done:
    free(plan);
    dyad_free(&relative);
    dyad_free(&absolute);
    for (int k = 0; k < 2; k++) big_free(&nan[k]);
    return result;
}

#define FFT_STAGED_CAPSULE "exactref.fft_staged"

static void fft_staged_destroy(PyObject *capsule) { fft_staged_free(PyCapsule_GetPointer(capsule, FFT_STAGED_CAPSULE)); }

/* fft_staged(data, layout, big_endian, shape, axes, ns, full, options, kind, parts, sign, norm, out_layout, rounding,
   overflow, start, b): block b's reference as stages whose tiles run on several threads (csrc/fft.c, one large block),
   read and started */
static PyObject *py_fft_staged(PyObject *self, PyObject *args) {
    PyObject *data, *layout, *out_layout, *shape, *axes, *ns, *full;
    int big_endian, parts, kind, sign, norm, rnd, ovf, options;
    Py_ssize_t b;
    long long start;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpOOOOiiiiiOiiLn", &data, &layout, &big_endian, &shape, &axes, &ns, &full, &options, &kind, &parts, &sign, &norm,
                          &out_layout, &rnd, &ovf, &start, &b))
        return NULL;
    partfmt f, out;
    bigint nan[4];
    for (int k = 0; k < 4; k++) big_init(&nan[k]);
    const unsigned char *src;
    Py_ssize_t len;
    PyObject *result = NULL;
    fft_geom g;
    fft_staged *X = NULL;
    if (kind < FFT_KIND_C2C || kind > FFT_KIND_REAL || geom_load(shape, axes, ns, full, options, kind, parts, &g) || partfmt_load(layout, &f, nan) ||
        partfmt_load(out_layout, &out, nan + 2) || data_load(data, &src, &len))
        goto done;
    if (b < 0 || (size_t)b >= g.B || (sign != 1 && sign != -1) || norm < FFT_NORM_ONE || norm > FFT_NORM_SQRT ||
        (size_t)len < g.inputs * (size_t)parts * part_size(&f)) {
        PyErr_SetString(PyExc_ValueError, "fft_staged: the data");
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = fft_staged_new(&X, &f, src, big_endian, &g, sign, norm, &out.f, part_size(&out), rnd, ovf, start, (size_t)b);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    if ((result = PyCapsule_New(X, FFT_STAGED_CAPSULE, fft_staged_destroy))) X = NULL;
done:
    fft_staged_free(X);
    for (int k = 0; k < 4; k++) big_free(&nan[k]);
    return result;
}

/* fft_staged_next(staged): the tiles of the next stage, 0 when done, or -1 where too few primes exist for the exact
   pass */
static PyObject *py_fft_staged_next(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    fft_staged *X = PyCapsule_GetPointer(capsule, FFT_STAGED_CAPSULE);
    if (!X) return NULL;
    size_t tiles = 0;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = fft_staged_next(X, &tiles);
    Py_END_ALLOW_THREADS
    if (rc == EXACTREF_FFT_PRIMES) return PyLong_FromLong(-1);
    return rc ? error(rc) : PyLong_FromSize_t(tiles);
}

/* fft_staged_tile(staged, t): runs tile t of the current stage (its error, if any, comes from the next call to
   fft_staged_next) */
static PyObject *py_fft_staged_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    fft_staged *X = PyCapsule_GetPointer(capsule, FFT_STAGED_CAPSULE);
    if (!X) return NULL;
    if (t < 0) {
        PyErr_SetString(PyExc_ValueError, "fft_staged_tile: the tile");
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    fft_staged_tile(X, (size_t)t);
    Py_END_ALLOW_THREADS
    return Py_NewRef(Py_None);
}

/* fft_staged_result(staged): (encodings, entry flags, entry midpoints) of the block's kept outputs, as fft_reference
   has one block's */
static PyObject *py_fft_staged_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    fft_staged *X = PyCapsule_GetPointer(capsule, FFT_STAGED_CAPSULE);
    if (!X) return NULL;
    size_t slots, size;
    fft_staged_sizes(X, &slots, &size);
    PyObject *enc = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(slots * size));
    PyObject *flags = enc ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)slots) : NULL;
    PyObject *mids = flags ? PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(slots * ENTRY_WIDTH)) : NULL;
    if (!mids) {
        Py_XDECREF(enc);
        Py_XDECREF(flags);
        return NULL;
    }
    fft_staged_result(X, (unsigned char *)PyBytes_AsString(enc), (unsigned char *)PyBytes_AsString(flags), (unsigned char *)PyBytes_AsString(mids));
    return Py_BuildValue("(NNN)", enc, flags, mids);
}

/* fft_layout(data, shape, axes, ns, full, options, kind, parts, unit): block-by-block outputs (as fft_reference has
   them, `parts` parts of `unit` bytes per output) into the output array's layout, zero bytes past the transform's
   outputs */
static PyObject *py_fft_layout(PyObject *self, PyObject *args) {
    PyObject *data, *shape, *axes, *ns, *full;
    int kind, options;
    Py_ssize_t parts, unit;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOOOOiinn", &data, &shape, &axes, &ns, &full, &options, &kind, &parts, &unit)) return NULL;
    const unsigned char *src;
    Py_ssize_t len;
    fft_geom g;
    if (kind < FFT_KIND_C2C || kind > FFT_KIND_REAL || geom_load(shape, axes, ns, full, options, kind, 1, &g) || data_load(data, &src, &len)) return NULL;
    size_t w = (size_t)(parts > 0 ? parts : 0) * (size_t)(unit > 0 ? unit : 0), total = g.outputs * w;
    if (parts < 1 || parts > 2 || unit < 1 || (size_t)len < g.B * g.kept * w) {
        PyErr_SetString(PyExc_ValueError, "fft_layout: the data");
        return NULL;
    }
    unsigned char *out = malloc(total + 1);
    if (!out) return PyErr_NoMemory();
    Py_BEGIN_ALLOW_THREADS
    fft_layout_blocks(out, src, &g, (size_t)parts, (size_t)unit);
    Py_END_ALLOW_THREADS
    PyObject *result = PyBytes_FromStringAndSize((const char *)out, (Py_ssize_t)total);
    free(out);
    return result;
}

/* fft_radix_defaults(table, f): (D, C, mass in ten-thousandths) of radix f in the butterflies' table (0 the complex
   passes, 1 the real passes, 2 the backward real passes), or None where f is not one of its radices: the one copy the
   boundary descriptions read */
static PyObject *py_fft_radix_defaults(PyObject *self, PyObject *args) {
    int table;
    unsigned long long f;
    (void)self;
    if (!PyArg_ParseTuple(args, "iK", &table, &f)) return NULL;
    int64_t D, C, mass;
    if (!fft_radix_defaults(table, (uint64_t)f, &D, &C, &mass)) return Py_NewRef(Py_None);
    return Py_BuildValue("(LLL)", (long long)D, (long long)C, (long long)mass);
}

/* cos_sin_turn(k, N, p): ((cos lo, cos hi), (sin lo, sin hi)) of 2 pi k / N as dyads (m, e), for the tests */
static PyObject *py_cos_sin_turn(PyObject *self, PyObject *args) {
    unsigned long long k, N;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "KKL", &k, &N, &p)) return NULL;
    if (!N || k >= N || p < 2) {
        PyErr_SetString(PyExc_ValueError, "cos_sin_turn: 0 <= k < N and p >= 2");
        return NULL;
    }
    dyad c[2], s[2];
    for (int i = 0; i < 2; i++) {
        dyad_init(&c[i]);
        dyad_init(&s[i]);
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = cos_sin_turn(c, s, k, N, p);
    Py_END_ALLOW_THREADS
    PyObject *out = rc ? error(rc) : NULL;
    if (!rc) {
        PyObject *v[4] = {dyad_store(&c[0], 0), dyad_store(&c[1], 0), dyad_store(&s[0], 0), dyad_store(&s[1], 0)};
        if (v[0] && v[1] && v[2] && v[3]) out = Py_BuildValue("((OO)(OO))", v[0], v[1], v[2], v[3]);
        for (int i = 0; i < 4; i++) Py_XDECREF(v[i]);
    }
    for (int i = 0; i < 2; i++) {
        dyad_free(&c[i]);
        dyad_free(&s[i]);
    }
    return out;
}

#define MTOL_CAPSULE "exactref.mtol"

static void mtol_destroy(PyObject *capsule) {
    mtol *x = PyCapsule_GetPointer(capsule, MTOL_CAPSULE);
    if (x) {
        mtol_free(x);
        free(x);
    }
}

/* matrix_exp_tolerance(a, layout, big_endian, count, n, parts, e, e_big_endian, ra, ra_big, re, re_big, f64_layout,
   compute_layout, flush, allowance (num, den), out_layout, rounding, overflow, refs): matrix_exp's tolerance for the
   stored values a (and with e the top-right block of exp([[A, E], [0, A]])), each matrix's entries widened by the
   radii ra (and re, for E) when given (float64 parts of f64_layout); refs the reference's encodings of the wanted
   parts. */
static PyObject *py_matrix_exp_tolerance(PyObject *self, PyObject *args) {
    PyObject *a_data, *layout, *e_data, *ra_data, *re_data, *f64_layout, *compute_layout, *allow, *out_layout, *refs;
    int big_endian, e_big, ra_big, re_big, flush, parts, rnd, ovf;
    Py_ssize_t count, n;
    (void)self;
    if (!PyArg_ParseTuple(args, "SOpnniOpOpOpOOpOOiiS", &a_data, &layout, &big_endian, &count, &n, &parts, &e_data, &e_big, &ra_data, &ra_big, &re_data,
                          &re_big, &f64_layout, &compute_layout, &flush, &allow, &out_layout, &rnd, &ovf, &refs))
        return NULL;
    partfmt f, f64, F, out;
    bigint nan[8], anum, aden;
    for (int k = 0; k < 8; k++) big_init(&nan[k]);
    big_init(&anum);
    big_init(&aden);
    const unsigned char *src, *esrc = NULL, *rasrc = NULL, *resrc = NULL, *rsrc;
    Py_ssize_t len, elen = 0, ralen = 0, relen = 0, rlen;
    mtol *x = calloc(1, sizeof *x);
    value v;
    dyad_init(&v.v);
    PyObject *out_obj = NULL;
    int rc = 0, block = e_data != Py_None, radii = ra_data != Py_None || re_data != Py_None;
    size_t N = (size_t)n, M = block ? 2 * N : N, nn = N * N;
    if (!x) {
        PyErr_NoMemory();
        goto done;
    }
    if (partfmt_load(layout, &f, nan) || partfmt_load(f64_layout, &f64, nan + 2) || partfmt_load(compute_layout, &F, nan + 4) ||
        partfmt_load(out_layout, &out, nan + 6) || data_load(a_data, &src, &len) || (block && data_load(e_data, &esrc, &elen)) ||
        (ra_data != Py_None && data_load(ra_data, &rasrc, &ralen)) || (re_data != Py_None && data_load(re_data, &resrc, &relen)) ||
        data_load(refs, &rsrc, &rlen))
        goto done;
    if (!PyTuple_Check(allow) || PyTuple_Size(allow) != 2) {
        PyErr_SetString(PyExc_TypeError, "matrix_exp_tolerance: the allowance is a pair (num, den)");
        goto done;
    }
    if (int_load(PyTuple_GetItem(allow, 0), &anum) || int_load(PyTuple_GetItem(allow, 1), &aden)) goto done;
    size_t wanted = (size_t)count * nn * (size_t)parts, psize = part_size(&f);
    if ((parts != 1 && parts != 2) || (size_t)len < (size_t)count * nn * (size_t)parts * psize || (block && (size_t)elen < (size_t)count * nn * (size_t)parts * psize) ||
        (rasrc && (size_t)ralen < (size_t)count * nn * (size_t)parts * 8) || (resrc && (size_t)relen < (size_t)count * nn * (size_t)parts * 8) ||
        (size_t)rlen < wanted * part_size(&out)) {
        PyErr_SetString(PyExc_ValueError, "matrix_exp_tolerance: the data");
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    rc = mtol_init(x, (size_t)count, M, parts, radii, 0, N, block ? N : 0, M, &F.f, flush, part_flush_emin(&f, F.f.emin), &anum, &aden, &out.f, part_size(&out), rnd, ovf, &f64.f, rsrc);
    for (size_t m = 0; !rc && m < (size_t)count; m++) {
        x->finite[m] = x->bounded[m] = 1;
        for (size_t i = 0; !rc && i < N; i++)
            for (size_t j = 0; !rc && j < N; j++)
                for (int p = 0; !rc && p < parts; p++) {
                    size_t at = (m * nn + i * N + j) * (size_t)parts + (size_t)p;
                    dyad *plane = &x->A[(m * (size_t)parts + (size_t)p) * M * M], *rplane = radii ? &x->R[(m * (size_t)parts + (size_t)p) * M * M] : NULL;
                    /* a value and its radius into the block's places: (i, j) and (i + N, j + N) for A, (i, j + N) for E */
                    for (int which = 0; !rc && which < (block ? 2 : 1); which++) {
                        const unsigned char *vs = which ? esrc : src, *rs = which ? resrc : rasrc;
                        int vbig = which ? e_big : big_endian, rbig = which ? re_big : ra_big;
                        size_t at1 = which ? i * M + j + N : i * M + j;
                        /* the radius first: an unbounded one leaves no bound even where the stored value is not finite */
                        if (rs) {
                            if ((rc = part_read(&v, &f64, rs, at, rbig))) break;
                            if (v.kind != VALUE_FINITE) {
                                x->bounded[m] = 0;
                            } else {
                                if ((rc = dyad_copy(&rplane[at1], &v.v))) break;
                                if (block && !which && (rc = dyad_copy(&rplane[(i + N) * M + j + N], &v.v))) break;
                            }
                        }
                        if ((rc = part_read(&v, &f, vs, at, vbig))) break;
                        if (v.kind != VALUE_FINITE) {
                            x->finite[m] = 0;
                            continue;
                        }
                        if ((rc = dyad_copy(&plane[at1], &v.v))) break;
                        if (block && !which) rc = dyad_copy(&plane[(i + N) * M + j + N], &v.v);
                    }
                }
    }
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    if ((out_obj = PyCapsule_New(x, MTOL_CAPSULE, mtol_destroy))) x = NULL;
done:
    if (x) {
        mtol_free(x);
        free(x);
    }
    dyad_free(&v.v);
    for (int k = 0; k < 8; k++) big_free(&nan[k]);
    big_free(&anum);
    big_free(&aden);
    return out_obj;
}

/* matrix_exp_tolerance_next(tolerance): the tiles of the next phase, 0 when done */
static PyObject *py_matrix_exp_tolerance_next(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    mtol *x = PyCapsule_GetPointer(capsule, MTOL_CAPSULE);
    if (!x) return NULL;
    size_t tiles;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = mtol_next(x, &tiles);
    Py_END_ALLOW_THREADS
    return rc ? error(rc) : PyLong_FromSize_t(tiles);
}

/* matrix_exp_tolerance_tile(tolerance, t): runs tile t of the current phase */
static PyObject *py_matrix_exp_tolerance_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    mtol *x = PyCapsule_GetPointer(capsule, MTOL_CAPSULE);
    if (!x) return NULL;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = mtol_tile(x, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* matrix_exp_tolerance_result(tolerance): (tolerances, lows, highs, flags) as bytes, per wanted part row-major */
static PyObject *py_matrix_exp_tolerance_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    mtol *x = PyCapsule_GetPointer(capsule, MTOL_CAPSULE);
    if (!x) return NULL;
    size_t slots = x->count * (x->r1 - x->r0) * (x->c1 - x->c0) * (size_t)x->parts;
    PyObject *tol = PyBytes_FromStringAndSize((const char *)x->tol, (Py_ssize_t)(slots * 8));
    PyObject *low = tol ? PyBytes_FromStringAndSize((const char *)x->low, (Py_ssize_t)(slots * x->size)) : NULL;
    PyObject *high = low ? PyBytes_FromStringAndSize((const char *)x->high, (Py_ssize_t)(slots * x->size)) : NULL;
    PyObject *flags = high ? PyBytes_FromStringAndSize((const char *)x->flags, (Py_ssize_t)slots) : NULL;
    if (!flags) {
        Py_XDECREF(tol);
        Py_XDECREF(low);
        Py_XDECREF(high);
        return NULL;
    }
    return Py_BuildValue("(NNNN)", tol, low, high, flags);
}

/* matrix_exp_next(batch): the tiles of the next phase, 0 when every exponential is done */
static PyObject *py_matrix_exp_next(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    mexp_batch *b = PyCapsule_GetPointer(capsule, MEXP_CAPSULE);
    if (!b) return NULL;
    size_t tiles;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = mexp_batch_next(b, &tiles);
    Py_END_ALLOW_THREADS
    return rc ? error(rc) : PyLong_FromSize_t(tiles);
}

/* matrix_exp_tile(batch, t): runs tile t of the current phase */
static PyObject *py_matrix_exp_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    mexp_batch *b = PyCapsule_GetPointer(capsule, MEXP_CAPSULE);
    if (!b) return NULL;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = mexp_batch_tile(b, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* matrix_exp_ends(batch, m, part, i, j): ((m, e), (m, e)), the ends of matrix m's entry, or None
   where it has no result */
static PyObject *py_matrix_exp_ends(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t m, i, j;
    int part;
    (void)self;
    if (!PyArg_ParseTuple(args, "Oninn", &capsule, &m, &part, &i, &j)) return NULL;
    mexp_batch *b = PyCapsule_GetPointer(capsule, MEXP_CAPSULE);
    if (!b) return NULL;
    if (m < 0 || (size_t)m >= b->count || part < 0 || part >= b->parts || i < 0 || j < 0 || (size_t)i >= b->n || (size_t)j >= b->n) {
        PyErr_SetString(PyExc_IndexError, "matrix_exp_ends");
        return NULL;
    }
    if (!b->ok[m]) return Py_NewRef(Py_None);
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = pair_of_dyads(&lo, &hi, imat_ends(&lo, &hi, &b->out[m], part, (size_t)i, (size_t)j));
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

/* A boundary's setting from attention_settings' item (layout, rounding, ulps numerator, denominator, flush), or None for
   an absent one; -1 with a Python error on failure. */
static int round_item_load(PyObject *item, round_to *r) {
    PyObject *layout;
    long long num, den;
    if (item == Py_None) return 0;
    if (!PyArg_ParseTuple(item, "OiLLp", &layout, &r->rnd, &num, &den, &r->flush) || fmt_load(layout, &r->f)) return -1;
    r->active = 1;
    r->ulps_num = num;
    r->ulps_den = den;
    return 0;
}

/* An accumulation's setting from attention_settings' item (kind, layout, rounding, x, y), x and y the mma's step and
   (reduction, slack), None for any order; None for an absent one; -1 with a Python error on failure. */
static int acc_item_load(PyObject *item, att_acc_set *a) {
    PyObject *layout, *x, *y, *reduction;
    long long products, fraction_bits, exponent_floor, split, count;
    if (item == Py_None) return 0;
    if (!PyArg_ParseTuple(item, "iOiOO", &a->kind, &layout, &a->rnd, &x, &y) || fmt_load(layout, &a->f)) return -1;
    if (a->kind == ATT_SA_MMA) {
        /* x: (products, fraction_bits, exponent_floor, split, count); y: (reduction layout or None, slack (m, e)) */
        PyObject *slack;
        if (!PyArg_ParseTuple(x, "LLLLL", &products, &fraction_bits, &exponent_floor, &split, &count) || !PyArg_ParseTuple(y, "OO", &reduction, &slack) ||
            dyad_load(slack, &a->slack) || (reduction != Py_None && fmt_load(reduction, &a->reduction)))
            return -1;
        a->products = products;
        a->fraction_bits = fraction_bits;
        a->exponent_floor = exponent_floor;
        a->split = split;
        a->count = count;
        a->has_reduction = reduction != Py_None;
    }
    return 0;
}

static PyObject *py_attention_settings(PyObject *self, PyObject *args) {
    PyObject *rounds, *accs, *scale, *methods;
    int flush, backward;
    long long emin, w;
    Py_ssize_t S, E;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOpLLnnOOp", &rounds, &accs, &flush, &emin, &w, &S, &E, &scale, &methods, &backward)) return NULL;
    if (!PyTuple_Check(rounds) || PyTuple_Size(rounds) != ATT_SR_COUNT || !PyTuple_Check(accs) || PyTuple_Size(accs) != ATT_SC_COUNT) {
        PyErr_SetString(PyExc_ValueError, "attention_settings: the boundaries and accumulations");
        return NULL;
    }
    att_settings *s = malloc(sizeof *s);
    if (!s) return PyErr_NoMemory();
    att_settings_init(s);
    s->flush = flush;
    s->emin = emin;
    s->w = w;
    s->S = S;
    s->E = E;
    s->backward = backward;
    for (int z = 0; z < ATT_SR_COUNT; z++)
        if (round_item_load(PyTuple_GetItem(rounds, z), &s->r[z])) goto fail;
    for (int z = 0; z < ATT_SC_COUNT; z++)
        if (acc_item_load(PyTuple_GetItem(accs, z), &s->a[z])) goto fail;
    if (sigma_load(scale, &s->num, &s->den)) goto fail;
    if (methods != Py_None) {
        PyObject *weights;
        long long block_size, split, query_block, key_block;
        if (!PyArg_ParseTuple(methods, "ppppLLOpppppLLp", &s->online, &s->exp2, &s->reciprocal, &s->fast_log, &block_size, &split, &weights, &s->has_bias,
                              &s->has_mma, &s->rounded_p, &s->scale_ds, &s->grouped, &query_block, &key_block, &s->probabilities) ||
            (weights != Py_None && fmt_load(weights, &s->weights)))
            goto fail;
        s->query_block = query_block;
        s->key_block = key_block;
        s->has_methods = 1;
        s->block_size = block_size;
        s->split = split;
        s->has_weights = weights != Py_None;
    }
    {
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = att_settings_prepare(s);
        Py_END_ALLOW_THREADS
        if (rc) {
            error(rc);
            goto fail;
        }
    }
    PyObject *capsule = PyCapsule_New(s, ATT_SETTINGS_CAPSULE, att_settings_destroy);
    if (capsule) return capsule;
fail:
    att_settings_free(s);
    free(s);
    return NULL;
}

/* lemma1_ends(round item, flush, lo, hi, w): Lemma 1 at a boundary (errors.c's lean_of and lean_ends) on [lo, hi],
   the setting as attention_settings' round items: the interval held, or None where the rounding may overflow (for the
   tests). */
static PyObject *py_lemma1_ends(PyObject *self, PyObject *args) {
    PyObject *item, *loo, *hio;
    int flush;
    long long w;
    (void)self;
    if (!PyArg_ParseTuple(args, "OpOOL", &item, &flush, &loo, &hio, &w)) return NULL;
    round_to r;
    memset(&r, 0, sizeof r);
    round_bound l;
    lean_init(&l);
    dyad lo, hi;
    dyad_init(&lo);
    dyad_init(&hi);
    PyObject *out = NULL;
    if (!round_item_load(item, &r) && !dyad_load(loo, &lo) && !dyad_load(hio, &hi)) {
        int unbounded = 0, rc = lean_of(&l, &r, flush);
        if (!rc) rc = lean_ends(&lo, &hi, &unbounded, &l, w);
        out = rc ? error(rc) : unbounded ? Py_NewRef(Py_None) : pair_of_dyads(&lo, &hi, 0);
    }
    lean_free(&l);
    dyad_free(&lo);
    dyad_free(&hi);
    return out;
}

/* accumulation_error(accumulation item, n, mass, w, flush): the bound on n terms' accumulation of total magnitude mass
   (attention_tol.c's acc_of and acc_apply), the setting as attention_settings' accumulation items: the error, or None where
   the sum may overflow (for the tests). */
static PyObject *py_accumulation_error(PyObject *self, PyObject *args) {
    PyObject *item, *mo;
    long long n, w;
    int flush;
    (void)self;
    if (!PyArg_ParseTuple(args, "OLOLp", &item, &n, &mo, &w, &flush)) return NULL;
    att_acc_set a;
    memset(&a, 0, sizeof a);
    dyad_init(&a.slack);
    att_acc c;
    memset(&c, 0, sizeof c);
    ivl x;
    ivl_init(&x);
    dyad mass;
    dyad_init(&mass);
    PyObject *out = NULL;
    if (!acc_item_load(item, &a) && !dyad_load(mo, &mass)) {
        int unbounded = 0, rc = n < 0 ? EXACTREF_INTERNAL : acc_of(&c, &a, n, n, w, flush);
        if (!rc) rc = acc_apply(&x, &c, (size_t)n, &mass, w, &unbounded);
        out = rc ? error(rc) : unbounded ? Py_NewRef(Py_None) : dyad_store(&x.hi, 0);
    }
    if (c.terms) {
        for (size_t z = 0; z < 3 * (c.nmax + 1); z++) dyad_free(&c.terms[z]);
        free(c.terms);
    }
    free(c.has);
    dyad_free(&a.slack);
    ivl_free(&x);
    dyad_free(&mass);
    return out;
}

/* ivl_op(op, (lo, hi), (lo, hi), p): bigfloat.c's interval operations, op one of "add", "sub", "mul", "div" (the second
   positive), "max", "abs" (of the first): the result's ends (for the tests). */
static PyObject *py_ivl_op(PyObject *self, PyObject *args) {
    const char *op;
    PyObject *ao, *bo;
    long long p;
    (void)self;
    if (!PyArg_ParseTuple(args, "sOOL", &op, &ao, &bo, &p)) return NULL;
    PyObject *a0, *a1, *b0, *b1;
    if (!PyArg_ParseTuple(ao, "OO", &a0, &a1) || !PyArg_ParseTuple(bo, "OO", &b0, &b1)) return NULL;
    ivl a, b, r;
    ivl_init(&a);
    ivl_init(&b);
    ivl_init(&r);
    PyObject *out = NULL;
    if (!dyad_load(a0, &a.lo) && !dyad_load(a1, &a.hi) && !dyad_load(b0, &b.lo) && !dyad_load(b1, &b.hi)) {
        int rc = !strcmp(op, "add") ? ivl_add(&r, &a, &b, p) : !strcmp(op, "sub") ? ivl_sub(&r, &a, &b, p) : !strcmp(op, "mul") ? ivl_mul(&r, &a, &b, p)
               : !strcmp(op, "div") ? ivl_div(&r, &a, &b, p) : !strcmp(op, "max") ? ivl_max(&r, &a, &b) : !strcmp(op, "abs") ? ivl_abs(&r, &a)
               : EXACTREF_DOMAIN;
        out = pair_of_dyads(&r.lo, &r.hi, rc);
    }
    ivl_free(&a);
    ivl_free(&b);
    ivl_free(&r);
    return out;
}

/* Lemma C (att_carry_add) for the tests: blocks carried in the format of round (attention_settings' boundary item), each
   summed on accumulation's (its accumulations item, for a block's terms + 2), the scale (m, e) or None, and blocks a
   sequence of (lo, hi, mass, factors, e, count): a block's exact sums, mass and (scaled) factors' magnitudes as integers
   at 2**e, and its count of terms that can be nonzero. The enclosure ((m, e), (m, e)), or None without a bound. */
static PyObject *py_attention_carry(PyObject *self, PyObject *args) {
    PyObject *ritem, *aitem, *scale, *blocks, *out = NULL;
    int flush;
    long long w;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOpLO", &ritem, &aitem, &scale, &flush, &w, &blocks)) return NULL;
    PyObject *seq = PySequence_Tuple(blocks);
    if (!seq) return NULL;
    Py_ssize_t nb = PyTuple_Size(seq);
    round_to r;
    att_acc_set a;
    att_carry k;
    memset(&r, 0, sizeof r);
    memset(&a, 0, sizeof a);
    dyad_init(&a.slack);
    att_carry_init(&k);
    dyad sigma, c[2], lo, hi, mass, F;
    dyad *ds[] = {&sigma, &c[0], &c[1], &lo, &hi, &mass, &F};
    for (size_t z = 0; z < sizeof ds / sizeof *ds; z++) dyad_init(ds[z]);
    int scaled = scale != Py_None, rc = 0;
    unsigned char status = 0;
    long long last = 0;
    if (round_item_load(ritem, &r) || acc_item_load(aitem, &a) || (scaled && dyad_load(scale, &sigma))) goto done;
    for (Py_ssize_t b = 0; b < nb; b++) {
        long long e, count;
        PyObject *item = PyTuple_GetItem(seq, b), *x[4];
        if (!PyArg_ParseTuple(item, "OOOOLL", &x[0], &x[1], &x[2], &x[3], &e, &count)) goto done;
        if (count + 2 > last) last = count + 2;
    }
    Py_BEGIN_ALLOW_THREADS
    rc = att_carry_build(&k, &r, &a, last, scaled, &sigma, &sigma, flush, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    for (Py_ssize_t b = 0; b < nb && !rc && status != 2; b++) {
        long long e, count;
        PyObject *x[4];
        if (!PyArg_ParseTuple(PyTuple_GetItem(seq, b), "OOOOLL", &x[0], &x[1], &x[2], &x[3], &e, &count) || int_load(x[0], &lo.m) ||
            int_load(x[1], &hi.m) || int_load(x[2], &mass.m) || (scaled && int_load(x[3], &F.m)))
            goto done;
        lo.e = lo.m.n ? e : 0; /* a zero is 0 2**0 */
        hi.e = hi.m.n ? e : 0;
        mass.e = mass.m.n ? e : 0;
        F.e = F.m.n ? e : 0;
        rc = att_carry_add(c, &status, &k, scaled, &lo, &hi, &mass, count, &F);
    }
    if (rc)
        error(rc);
    else if (status == 2)
        out = Py_NewRef(Py_None);
    else
        out = pair_of_dyads(&c[0], &c[1], 0);
done:
    Py_DECREF(seq);
    dyad_free(&a.slack);
    att_carry_free(&k);
    for (size_t z = 0; z < sizeof ds / sizeof *ds; z++) dyad_free(ds[z]);
    return out;
}

/* EXACTREF_NEAREST as _rounding.nearest_accumulator's ValueError, else error(rc) */
static PyObject *settings_error(int rc, int bad) {
    static const char *names[] = {"NEAREST_EVEN", "NEAREST_AWAY", "TOWARD_ZERO", "TOWARD_POSITIVE", "TOWARD_NEGATIVE"};
    if (rc != EXACTREF_NEAREST) return error(rc);
    PyErr_Format(PyExc_ValueError, "an accumulator rounds to nearest (NEAREST_EVEN or NEAREST_AWAY), not %s", bad >= 0 && bad < 5 ? names[bad] : "?");
    return NULL;
}

static PyObject *py_attention_tolerance_build(PyObject *self, PyObject *args) {
    PyObject *so, *f64_layout;
    int normal;
    (void)self;
    if (!PyArg_ParseTuple(args, "OpO", &so, &normal, &f64_layout)) return NULL;
    const att_settings *s = PyCapsule_GetPointer(so, ATT_SETTINGS_CAPSULE);
    if (!s) return NULL;
    att_tol *t = malloc(sizeof *t);
    if (!t) return PyErr_NoMemory();
    att_tol_init(t);
    att_call a;
    memset(&a, 0, sizeof a);
    big_init(&a.num);
    big_init(&a.den);
    int applicable = 0, bad = -1, rc = fmt_load(f64_layout, &t->f64) ? -1 : 0;
    if (!rc && !(rc = big_copy(&a.num, &s->num)) && !(rc = big_copy(&a.den, &s->den))) {
        a.E = s->E;
        Py_BEGIN_ALLOW_THREADS
        rc = att_tol_build(t, &applicable, &bad, s, normal);
        if (!rc && applicable) rc = att_tol_prepare(t, &a, &s->a[ATT_SC_SCORES].f, s->w);
        Py_END_ALLOW_THREADS
    }
    big_free(&a.num);
    big_free(&a.den);
    PyObject *out = NULL;
    if (!rc && applicable && (out = PyCapsule_New(t, ATT_TOL_CAPSULE, att_tol_destroy))) return out;
    att_tol_free(t);
    free(t);
    if (rc > 0) return settings_error(rc, bad);
    if (rc || PyErr_Occurred()) return NULL; /* PyCapsule_New's failure set its exception */
    return Py_NewRef(Py_None);
}

#define ATT_GTOL_CAPSULE "exactref._c.att_gtol"

static void att_gtol_destroy(PyObject *capsule) {
    att_gtol *g = PyCapsule_GetPointer(capsule, ATT_GTOL_CAPSULE);
    if (g) {
        att_gtol_free(g);
        free(g);
    }
}

static PyObject *py_attention_gtol_build(PyObject *self, PyObject *args) {
    PyObject *so, *f64_layout;
    int normal, closed, sign;
    Py_ssize_t Ev, nq, nkv, heads;
    (void)self;
    if (!PyArg_ParseTuple(args, "OppiOnnnn", &so, &normal, &closed, &sign, &f64_layout, &Ev, &nq, &nkv, &heads)) return NULL;
    const att_settings *s = PyCapsule_GetPointer(so, ATT_SETTINGS_CAPSULE);
    if (!s) return NULL;
    att_gtol *g = malloc(sizeof *g);
    if (!g) return PyErr_NoMemory();
    att_gtol_init(g);
    att_call a;
    memset(&a, 0, sizeof a);
    big_init(&a.num);
    big_init(&a.den);
    int bad = -1, rc = fmt_load(f64_layout, &g->t.f64) || fmt_load(f64_layout, &g->g.f64) ? -1 : 0;
    if (!rc && !(rc = big_copy(&a.num, &s->num)) && !(rc = big_copy(&a.den, &s->den))) {
        a.E = s->E;
        Py_BEGIN_ALLOW_THREADS
        rc = att_gtol_build(g, &bad, s, &a, normal, closed, sign, Ev, nq, nkv, heads);
        Py_END_ALLOW_THREADS
    }
    big_free(&a.num);
    big_free(&a.den);
    PyObject *out = NULL;
    if (!rc && (out = PyCapsule_New(g, ATT_GTOL_CAPSULE, att_gtol_destroy))) return out;
    att_gtol_free(g);
    free(g);
    if (rc > 0) return settings_error(rc, bad);
    return NULL;
}

#define ATT_GTOL_CALL_CAPSULE "exactref._c.att_gtol_call"
#define ATT_GTOL_GROUP_CAPSULE "exactref._c.att_gtol_group"

typedef struct {
    att_gtol_call c;
    PyObject *keep; /* the Python objects whose data the call reads */
} grad_call_box;

typedef struct {
    att_gtol_group g;
    PyObject *call, *kb, *vb; /* its call's capsule and its blocks' */
} grad_group_box;

static void grad_call_destroy(PyObject *capsule) {
    grad_call_box *b = PyCapsule_GetPointer(capsule, ATT_GTOL_CALL_CAPSULE);
    if (!b) return;
    att_gtol_call_free(&b->c);
    Py_XDECREF(b->keep);
    free(b);
}

static void grad_group_destroy(PyObject *capsule) {
    grad_group_box *b = PyCapsule_GetPointer(capsule, ATT_GTOL_GROUP_CAPSULE);
    if (!b) return;
    att_gtol_group_free(&b->g);
    Py_XDECREF(b->call);
    Py_XDECREF(b->kb);
    Py_XDECREF(b->vb);
    free(b);
}

#define ATT_GREF_CALL_CAPSULE "exactref._c.att_gref_call"
#define ATT_GREF_GROUP_CAPSULE "exactref._c.att_gref_group"

typedef struct {
    att_gref_call c;
    PyObject *keep; /* the Python objects whose data the call reads */
} gref_call_box;

typedef struct {
    att_gref_group g;
    PyObject *call, *kb, *vb; /* its call's capsule and its blocks' */
} gref_group_box;

static void gref_call_destroy(PyObject *capsule) {
    gref_call_box *b = PyCapsule_GetPointer(capsule, ATT_GREF_CALL_CAPSULE);
    if (!b) return;
    att_gref_call_free(&b->c);
    Py_XDECREF(b->keep);
    free(b);
}

static void gref_group_destroy(PyObject *capsule) {
    gref_group_box *b = PyCapsule_GetPointer(capsule, ATT_GREF_GROUP_CAPSULE);
    if (!b) return;
    att_gref_group_free(&b->g);
    Py_XDECREF(b->call);
    Py_XDECREF(b->kb);
    Py_XDECREF(b->vb);
    free(b);
}

/* attention_gref_refine(call, rows, elems, rowlist, p0, cap): the backward's refinement (attention_grad_refine.c) of the
   elements its reference left undecided, as a call: rows as int64 (query row, query index, mask offset, mask step,
   output-gradient row, key block row, value block row), elements as int64 (kind, key, column, first, count into
   rowlist). attention_gref_refine_next gives the tiles of the next wave of rows (0 when done), attention_gref_refine_tile
   runs one (off the GIL, on the workers), attention_gref_refine_result gives per element its encoding, entry flag, entry
   midpoint and status (1: undecided at the cap). */
#define ATT_GREF_RUN_CAPSULE "exactref._c.att_gref_run"

typedef struct {
    att_gref_refine f;
    PyObject *call;           /* the call capsule the refinement reads */
    PyObject *res[4];         /* encodings, entry flags, entry midpoints, statuses */
    entry *entries;
    int done;
} gref_run_box;

static void gref_run_free(gref_run_box *b) {
    att_gref_refine_free(&b->f);
    free(b->entries);
    Py_XDECREF(b->call);
    for (int k = 0; k < 4; k++) Py_XDECREF(b->res[k]);
    free(b);
}

static void gref_run_destroy(PyObject *capsule) {
    gref_run_box *b = PyCapsule_GetPointer(capsule, ATT_GREF_RUN_CAPSULE);
    if (b) gref_run_free(b);
}

static PyObject *py_attention_gref_refine(PyObject *self, PyObject *args) {
    PyObject *capsule, *rows_obj, *elems_obj, *list_obj;
    long long p0, cap;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOLL", &capsule, &rows_obj, &elems_obj, &list_obj, &p0, &cap)) return NULL;
    gref_call_box *c = PyCapsule_GetPointer(capsule, ATT_GREF_CALL_CAPSULE);
    if (!c) return NULL;
    const unsigned char *rows, *elems, *list;
    Py_ssize_t rlen, elen, llen;
    if (data_load(rows_obj, &rows, &rlen) || data_load(elems_obj, &elems, &elen) || data_load(list_obj, &list, &llen)) return NULL;
    size_t nr = (size_t)rlen / 56, ne = (size_t)elen / 40, nl = (size_t)llen / 8, size = c->c.out_size;
    gref_run_box *b = calloc(1, sizeof *b);
    if (!b) return PyErr_NoMemory();
    att_gref_refine_init(&b->f);
    PyObject *out = NULL;
    Py_ssize_t sizes[4] = {(Py_ssize_t)(ne * size), (Py_ssize_t)ne, (Py_ssize_t)(ne * ENTRY_WIDTH), (Py_ssize_t)ne};
    for (int k = 0; k < 4; k++)
        if (!(b->res[k] = PyBytes_FromStringAndSize(NULL, sizes[k]))) goto done;
    unsigned char *o[4];
    for (int k = 0; k < 4; k++) o[k] = (unsigned char *)PyBytes_AsString(b->res[k]);
    memset(o[0], 0, (size_t)sizes[0]);
    int rc = 0;
    att_gref_refine *f = &b->f;
    f->c = &c->c;
    f->nrows = nr;
    f->count = ne;
    f->rows = calloc(nr + 1, sizeof *f->rows);
    f->elems = calloc(ne + 1, sizeof *f->elems);
    f->rowlist = calloc(nl + 1, sizeof *f->rowlist);
    b->entries = calloc(ne + 1, sizeof *b->entries);
    f->entries = b->entries;
    f->enc = o[0];
    f->status = o[3];
    if (!f->rows || !f->elems || !f->rowlist || !f->entries) rc = EXACTREF_NOMEM;
    for (size_t r = 0; !rc && r < nr; r++) {
        int64_t v[7];
        memcpy(v, rows + 56 * r, sizeof v);
        att_grow *g = &f->rows[r];
        g->qr = (size_t)v[0], g->i = (size_t)v[1], g->moff = (size_t)v[2], g->mstep = (size_t)v[3], g->gr0 = (size_t)v[4], g->kr0 = (size_t)v[5], g->vr0 = (size_t)v[6];
    }
    for (size_t e = 0; !rc && e < ne; e++) {
        int64_t v[5];
        memcpy(v, elems + 40 * e, sizeof v);
        att_gelem *el = &f->elems[e];
        el->kind = (int)v[0], el->j = (size_t)v[1], el->col = (size_t)v[2], el->first = (size_t)v[3], el->count = (size_t)v[4];
        if (el->first + el->count > nl) rc = EXACTREF_INTERNAL;
        o[3][e] = 1;
    }
    for (size_t k = 0; !rc && k < nl; k++) {
        int64_t v;
        memcpy(&v, list + 8 * k, 8);
        if ((size_t)v >= nr) rc = EXACTREF_INTERNAL;
        f->rowlist[k] = (size_t)v;
    }
    if (!rc) rc = att_gref_refine_start(f, p0, cap);
    if (rc) {
        error(rc);
        goto done;
    }
    Py_INCREF(capsule);
    b->call = capsule;
    if ((out = PyCapsule_New(b, ATT_GREF_RUN_CAPSULE, gref_run_destroy))) b = NULL;
done:
    if (b) gref_run_free(b);
    return out;
}

/* attention_gref_refine_next(run): the tiles of the next wave (0 when done) */
static PyObject *py_attention_gref_refine_next(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    gref_run_box *b = PyCapsule_GetPointer(capsule, ATT_GREF_RUN_CAPSULE);
    if (!b) return NULL;
    size_t tiles = 0;
    int rc = 0;
    if (!b->done) {
        Py_BEGIN_ALLOW_THREADS
        rc = att_gref_refine_next(&b->f, &tiles);
        Py_END_ALLOW_THREADS
        b->done = !rc && !tiles;
    }
    if (rc) return error(rc);
    return PyLong_FromSize_t(tiles);
}

/* attention_gref_refine_waves(run): (its waves so far, those that ran split), for tests */
static PyObject *py_attention_gref_refine_waves(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    gref_run_box *b = PyCapsule_GetPointer(capsule, ATT_GREF_RUN_CAPSULE);
    if (!b) return NULL;
    size_t waves, split;
    att_gref_refine_waves(&b->f, &waves, &split);
    return Py_BuildValue("(nn)", (Py_ssize_t)waves, (Py_ssize_t)split);
}

/* attention_gref_refine_tile(run, t): tile t of the current wave */
static PyObject *py_attention_gref_refine_tile(PyObject *self, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t t;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &capsule, &t)) return NULL;
    gref_run_box *b = PyCapsule_GetPointer(capsule, ATT_GREF_RUN_CAPSULE);
    if (!b) return NULL;
    if (b->done || t < 0) {
        PyErr_SetString(PyExc_ValueError, "attention_gref_refine_tile: no such tile");
        return NULL;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = att_gref_refine_tile(&b->f, (size_t)t);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* attention_gref_refine_result(run): (encodings, entry flags, entry midpoints, statuses) once it is done */
static PyObject *py_attention_gref_refine_result(PyObject *self, PyObject *args) {
    PyObject *capsule;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return NULL;
    gref_run_box *b = PyCapsule_GetPointer(capsule, ATT_GREF_RUN_CAPSULE);
    if (!b) return NULL;
    if (!b->done) {
        PyErr_SetString(PyExc_ValueError, "attention_gref_refine_result: the refinement is not done");
        return NULL;
    }
    unsigned char *flags = (unsigned char *)PyBytes_AsString(b->res[1]), *mids = (unsigned char *)PyBytes_AsString(b->res[2]);
    for (size_t e = 0; e < b->f.count; e++) {
        flags[e] = b->entries[e].flag;
        memcpy(mids + e * ENTRY_WIDTH, b->entries[e].mid, ENTRY_WIDTH);
    }
    return PyTuple_Pack(4, b->res[0], b->res[1], b->res[2], b->res[3]);
}

/* attention_gref_call(q, k, gd, vd, gs, qs, ks, tables, scale, E, u, S, Ev, causal, mask, mask layout, out layout, rounding,
   overflow, p, nq, nkv, query slots): a call of the backward's reference (attention_gref.c), as a capsule */
static PyObject *py_attention_gref_call(PyObject *self, PyObject *args) {
    PyObject *qo, *ko, *gdo, *vdo, *gso, *qso, *kso, *to, *sig, *mask_obj, *mask_layout, *layout;
    Py_ssize_t E, u, S, Ev, p, nq, nkv, slots;
    int causal, rnd, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOnnnnpOOOiinnnn", &qo, &ko, &gdo, &vdo, &gso, &qso, &kso, &to, &sig, &E, &u, &S, &Ev, &causal, &mask_obj,
                          &mask_layout, &layout, &rnd, &ovf, &p, &nq, &nkv, &slots))
        return NULL;
    gref_call_box *b = calloc(1, sizeof *b);
    if (!b) return PyErr_NoMemory();
    att_gref_call *c = &b->c;
    att_gref_call_init(c);
    PyObject *out = NULL;
    partfmt pf = {0};
    c->a.q = operand_get(qo);
    c->a.k = operand_get(ko);
    c->gd = operand_get(gdo);
    c->vd = operand_get(vdo);
    c->gs = operand_get(gso);
    c->qs = operand_get(qso);
    c->ks = operand_get(kso);
    c->a.tables = to == Py_None ? NULL : PyCapsule_GetPointer(to, ATT_TABLES_CAPSULE); /* None: Lemma X per weight */
    const unsigned char *mask_data = NULL;
    Py_ssize_t mask_len;
    if (!c->a.q || !c->a.k || !c->gd || !c->vd || !c->gs || !c->qs || !c->ks || (to != Py_None && !c->a.tables) || sigma_load(sig, &c->a.num, &c->a.den) ||
        (mask_obj != Py_None && data_load(mask_obj, &mask_data, &mask_len)) || partfmt_load(layout, &pf, c->out_nan))
        goto done;
    if (mask_obj != Py_None) c->a.mask = mask_data;
    if (mask_load(mask_layout, &c->a)) goto done;
    c->a.mtables = c->a.tables ? c->a.tables + 1 : NULL;
    c->a.S = (size_t)S;
    c->a.Ev = (size_t)Ev;
    c->a.causal = causal;
    c->a.sign = !c->a.den.n ? 1 : !c->a.num.n ? 0 : c->a.num.neg ? -1 : 1;
    c->a.E = E;
    c->a.u = u;
    c->a.p = p;
    c->p = p;
    c->out = pf.f;
    c->out_size = part_size(&pf);
    c->rnd = rnd;
    c->ovf = ovf;
    c->neg_zero = rnd == ROUND_TOWARD_NEGATIVE;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = att_gref_call_prepare(c, nq, nkv);
    if (!rc) rc = att_gref_query_slots(c, (size_t)slots);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    if (!(b->keep = PyTuple_Pack(9, qo, ko, gdo, vdo, gso, qso, kso, to, mask_obj))) goto done;
    out = PyCapsule_New(b, ATT_GREF_CALL_CAPSULE, gref_call_destroy);
done:
    if (!out) {
        att_gref_call_free(c);
        Py_XDECREF(b->keep);
        free(b);
    }
    return out;
}

#define ATT_GREF_BLOCK_CAPSULE "exactref._c.att_gref_block"

static void gref_block_destroy(PyObject *capsule) {
    att_gref_block *b = PyCapsule_GetPointer(capsule, ATT_GREF_BLOCK_CAPSULE);
    if (!b) return;
    att_gref_block_free(b);
    free(b);
}

/* attention_gref_block(call, key): a key block's grad_key elements (key) or a value block's grad_value elements, as a
   capsule */
static PyObject *py_attention_gref_block(PyObject *self, PyObject *args) {
    PyObject *co;
    int key;
    (void)self;
    if (!PyArg_ParseTuple(args, "Op", &co, &key)) return NULL;
    gref_call_box *cb = PyCapsule_GetPointer(co, ATT_GREF_CALL_CAPSULE);
    if (!cb) return NULL;
    att_gref_block *b = malloc(sizeof *b);
    if (!b) return PyErr_NoMemory();
    int rc = att_gref_block_start(b, &cb->c, key);
    PyObject *out = rc ? error(rc) : PyCapsule_New(b, ATT_GREF_BLOCK_CAPSULE, gref_block_destroy);
    if (!out) {
        att_gref_block_free(b);
        free(b);
    }
    return out;
}

/* attention_gref_group(call, kr0, vr0, kblock, vblock, cap): a key and value unit's tile, adding to the two blocks */
static PyObject *py_attention_gref_group(PyObject *self, PyObject *args) {
    PyObject *co, *ko, *vo;
    Py_ssize_t kr0, vr0, cap;
    (void)self;
    if (!PyArg_ParseTuple(args, "OnnOOn", &co, &kr0, &vr0, &ko, &vo, &cap)) return NULL;
    gref_call_box *cb = PyCapsule_GetPointer(co, ATT_GREF_CALL_CAPSULE);
    att_gref_block *kb = cb ? PyCapsule_GetPointer(ko, ATT_GREF_BLOCK_CAPSULE) : NULL, *vb = kb ? PyCapsule_GetPointer(vo, ATT_GREF_BLOCK_CAPSULE) : NULL;
    if (!vb) return NULL;
    gref_group_box *b = calloc(1, sizeof *b);
    if (!b) return PyErr_NoMemory();
    att_gref_group_init(&b->g);
    int rc = att_gref_group_start(&b->g, &cb->c, (size_t)kr0, (size_t)vr0, kb, vb, (size_t)cap);
    PyObject *out = rc ? error(rc) : PyCapsule_New(b, ATT_GREF_GROUP_CAPSULE, gref_group_destroy);
    if (!out) {
        att_gref_group_free(&b->g);
        free(b);
        return NULL;
    }
    b->call = Py_NewRef(co);
    b->kb = Py_NewRef(ko);
    b->vb = Py_NewRef(vo);
    return out;
}

static int gref_args(PyObject *go, PyObject *co, gref_group_box **g, gref_call_box **c) {
    *g = PyCapsule_GetPointer(go, ATT_GREF_GROUP_CAPSULE);
    *c = *g && co ? PyCapsule_GetPointer(co, ATT_GREF_CALL_CAPSULE) : NULL;
    return *g && (!co || *c) ? 0 : -1;
}

/* attention_gref_tile(group, rows): the group's next tile, its rows as attention_gtol_tile's */
static PyObject *py_attention_gref_tile(PyObject *self, PyObject *args) {
    PyObject *go, *rows_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &go, &rows_obj)) return NULL;
    gref_group_box *b = PyCapsule_GetPointer(go, ATT_GREF_GROUP_CAPSULE);
    const unsigned char *rows;
    Py_ssize_t len;
    if (!b || data_load(rows_obj, &rows, &len)) return NULL;
    size_t T = (size_t)len / (8 * ATT_GR_INFO);
    if (T > b->g.cap) {
        PyErr_SetString(PyExc_ValueError, "attention_gref_tile: more rows than the group's tiles hold");
        return NULL;
    }
    memcpy(b->g.rinfo, rows, T * 8 * ATT_GR_INFO);
    b->g.T = T;
    return Py_NewRef(Py_None);
}

/* a phase on the group: rows (r0, r1), the tile's denominators, keys (j0, j1), or the tile's end */
static PyObject *gref_phase(PyObject *args, int which) {
    PyObject *go, *co = NULL;
    Py_ssize_t x0 = 0, x1 = 0;
    if (which == 3 ? !PyArg_ParseTuple(args, "O", &go) : which == 1 ? !PyArg_ParseTuple(args, "OO", &go, &co) : !PyArg_ParseTuple(args, "OOnn", &go, &co, &x0, &x1))
        return NULL;
    gref_group_box *g;
    gref_call_box *c;
    if (gref_args(go, co, &g, &c)) return NULL;
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    if (which == 0) rc = att_gref_tile_rows(&g->g, &c->c, (size_t)x0, (size_t)x1);
    else if (which == 1) rc = att_gref_tile_prep(&g->g, &c->c);
    else if (which == 2) rc = att_gref_tile_keys(&g->g, &c->c, (size_t)x0, (size_t)x1);
    else att_gref_tile_done(&g->g);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_gref_tile_rows(PyObject *self, PyObject *args) {
    (void)self;
    return gref_phase(args, 0);
}

static PyObject *py_attention_gref_tile_prep(PyObject *self, PyObject *args) {
    (void)self;
    return gref_phase(args, 1);
}

static PyObject *py_attention_gref_tile_keys(PyObject *self, PyObject *args) {
    (void)self;
    return gref_phase(args, 2);
}

static PyObject *py_attention_gref_tile_done(PyObject *self, PyObject *args) {
    (void)self;
    return gref_phase(args, 3);
}

/* n elements' encodings, entry flags, entry midpoints and statuses as bytes */
static PyObject *gref_outputs(const unsigned char *enc, const entry *x, const unsigned char *status, size_t n, size_t size) {
    PyObject *e = PyBytes_FromStringAndSize((const char *)enc, (Py_ssize_t)(n * size)), *f = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n),
             *m = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n * ENTRY_WIDTH)), *s = PyBytes_FromStringAndSize((const char *)status, (Py_ssize_t)n);
    PyObject *out = NULL;
    if (e && f && m && s) {
        unsigned char *fd = (unsigned char *)PyBytes_AsString(f), *md = (unsigned char *)PyBytes_AsString(m);
        for (size_t i = 0; i < n; i++) {
            fd[i] = x[i].flag;
            memcpy(md + i * ENTRY_WIDTH, x[i].mid, ENTRY_WIDTH);
        }
        out = PyTuple_Pack(4, e, f, m, s);
    }
    Py_XDECREF(e);
    Py_XDECREF(f);
    Py_XDECREF(m);
    Py_XDECREF(s);
    return out;
}

/* attention_gref_tile_queries(group, call, r0, r1): rows r0 to r1's grad_query (E elements per row) as gref_outputs */
static PyObject *py_attention_gref_tile_queries(PyObject *self, PyObject *args) {
    PyObject *go, *co;
    Py_ssize_t r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOnn", &go, &co, &r0, &r1)) return NULL;
    gref_group_box *g;
    gref_call_box *c;
    if (gref_args(go, co, &g, &c)) return NULL;
    size_t n = (size_t)(r1 - r0) * (size_t)c->c.a.E, size = c->c.out_size;
    unsigned char *enc = calloc((n ? n : 1) * size, 1), *status = calloc(n ? n : 1, 1);
    entry *x = calloc(n ? n : 1, sizeof *x);
    PyObject *out = NULL;
    int rc = enc && status && x ? 0 : EXACTREF_NOMEM;
    if (!rc) {
        Py_BEGIN_ALLOW_THREADS
        rc = att_gref_tile_queries(&g->g, &c->c, (size_t)r0, (size_t)r1, enc, x, status);
        Py_END_ALLOW_THREADS
    }
    out = rc ? error(rc) : gref_outputs(enc, x, status, n, size);
    free(enc);
    free(status);
    free(x);
    return out;
}

/* attention_gref_block_finish(block, call, key, j0, j1): keys j0 to j1's elements after the block's last unit, as gref_outputs */
static PyObject *py_attention_gref_block_finish(PyObject *self, PyObject *args) {
    PyObject *bo, *co;
    int key;
    Py_ssize_t j0, j1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOpnn", &bo, &co, &key, &j0, &j1)) return NULL;
    att_gref_block *b = PyCapsule_GetPointer(bo, ATT_GREF_BLOCK_CAPSULE);
    gref_call_box *cb = b ? PyCapsule_GetPointer(co, ATT_GREF_CALL_CAPSULE) : NULL;
    if (!cb) return NULL;
    size_t n = (size_t)(j1 - j0) * b->cols, size = cb->c.out_size;
    unsigned char *enc = calloc((n ? n : 1) * size, 1), *status = calloc(n ? n : 1, 1);
    entry *x = calloc(n ? n : 1, sizeof *x);
    PyObject *out = NULL;
    int rc = enc && status && x ? 0 : EXACTREF_NOMEM;
    if (!rc) {
        Py_BEGIN_ALLOW_THREADS
        rc = att_gref_block_finish(b, &cb->c, key, (size_t)j0, (size_t)j1, enc, x, status);
        Py_END_ALLOW_THREADS
    }
    out = rc ? error(rc) : gref_outputs(enc, x, status, n, size);
    free(enc);
    free(status);
    free(x);
    return out;
}

#define ATT_GNORM_CALL_CAPSULE "exactref._c.att_gnorm_call"
#define ATT_GNORM_GROUP_CAPSULE "exactref._c.att_gnorm_group"

typedef struct {
    att_gnorm_call c;
    PyObject *keep; /* the Python objects whose data the call reads */
} gnorm_call_box;

typedef struct {
    att_gnorm_group g;
    PyObject *call, *kb, *vb; /* its call's capsule and its blocks' */
} gnorm_group_box;

static void gnorm_call_destroy(PyObject *capsule) {
    gnorm_call_box *b = PyCapsule_GetPointer(capsule, ATT_GNORM_CALL_CAPSULE);
    if (!b) return;
    att_gnorm_call_free(&b->c);
    Py_XDECREF(b->keep);
    free(b);
}

static void gnorm_group_destroy(PyObject *capsule) {
    gnorm_group_box *b = PyCapsule_GetPointer(capsule, ATT_GNORM_GROUP_CAPSULE);
    if (!b) return;
    att_gnorm_group_free(&b->g);
    Py_XDECREF(b->call);
    Py_XDECREF(b->kb);
    Py_XDECREF(b->vb);
    free(b);
}

#define ATT_GNORM_BLOCK_CAPSULE "exactref._c.att_gnorm_block"

static void gnorm_block_destroy(PyObject *capsule) {
    att_gnorm_block *b = PyCapsule_GetPointer(capsule, ATT_GNORM_BLOCK_CAPSULE);
    if (!b) return;
    att_gnorm_block_free(b);
    free(b);
}

/* attention_gnorm_block(call, cols): a key block's grad_key sums (cols E) or a value block's grad_value sums (cols Ev), as a capsule */
static PyObject *py_attention_gnorm_block(PyObject *self, PyObject *args) {
    PyObject *co;
    Py_ssize_t cols;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &co, &cols)) return NULL;
    gnorm_call_box *cb = PyCapsule_GetPointer(co, ATT_GNORM_CALL_CAPSULE);
    if (!cb) return NULL;
    att_gnorm_block *b = malloc(sizeof *b);
    if (!b) return PyErr_NoMemory();
    int rc = att_gnorm_block_start(b, &cb->c, (size_t)cols);
    PyObject *out = rc ? error(rc) : PyCapsule_New(b, ATT_GNORM_BLOCK_CAPSULE, gnorm_block_destroy);
    if (!out) {
        att_gnorm_block_free(b);
        free(b);
    }
    return out;
}

/* attention_gnorm_block_finish(block, call, scaled, j0, j1): keys j0 to j1's elements after the block's last unit: (encodings, statuses) */
static PyObject *py_attention_gnorm_block_finish(PyObject *self, PyObject *args) {
    PyObject *bo, *co;
    int scaled;
    Py_ssize_t j0, j1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOpnn", &bo, &co, &scaled, &j0, &j1)) return NULL;
    att_gnorm_block *b = PyCapsule_GetPointer(bo, ATT_GNORM_BLOCK_CAPSULE);
    gnorm_call_box *cb = b ? PyCapsule_GetPointer(co, ATT_GNORM_CALL_CAPSULE) : NULL;
    if (!cb) return NULL;
    const att_gnorm_call *c = &cb->c;
    size_t n = (size_t)(j1 - j0) * b->cols, size = c->out_size;
    PyObject *e = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n * size)), *st = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n), *out = NULL;
    if (e && st) {
        int rc;
        unsigned char *ed = (unsigned char *)PyBytes_AsString(e), *sd = (unsigned char *)PyBytes_AsString(st);
        Py_BEGIN_ALLOW_THREADS
        rc = att_gnorm_block_finish(b, c, scaled, (size_t)j0, (size_t)j1, ed, sd);
        Py_END_ALLOW_THREADS
        out = rc ? error(rc) : PyTuple_Pack(2, e, st);
    }
    Py_XDECREF(e);
    Py_XDECREF(st);
    return out;
}

/* attention_gnorm_call(q, k, gd, vd, compute layout, flush, sigma ((num, den), or None for 1/sqrt(E)), E, S, Ev, causal,
   mask, mask layout, out layout, rounding, overflow, query slots): a call of the backward's normal answer
   (attention_normal.c), as a capsule */
static PyObject *py_attention_gnorm_call(PyObject *self, PyObject *args) {
    PyObject *qo, *ko, *gdo, *vdo, *compute_layout, *sig, *mask_obj, *mask_layout, *layout;
    Py_ssize_t E, S, Ev, slots;
    int flush, causal, rnd, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOpOnnnpOOOiin", &qo, &ko, &gdo, &vdo, &compute_layout, &flush, &sig, &E, &S, &Ev, &causal, &mask_obj, &mask_layout,
                          &layout, &rnd, &ovf, &slots))
        return NULL;
    gnorm_call_box *b = calloc(1, sizeof *b);
    if (!b) return PyErr_NoMemory();
    att_gnorm_call *c = &b->c;
    att_gnorm_call_init(c);
    PyObject *out = NULL;
    partfmt cf = {0}, pf = {0};
    bigint sm;
    big_init(&sm);
    int64_t se = 0;
    int skind = VALUE_FINITE, sneg = 0;
    const unsigned char *mask_data = NULL;
    Py_ssize_t mask_len;
    c->a.q = operand_get(qo);
    c->a.k = operand_get(ko);
    c->gd = operand_get(gdo);
    c->vd = operand_get(vdo);
    if (!c->a.q || !c->a.k || !c->gd || !c->vd || partfmt_load(compute_layout, &cf, c->compute_nan) || partfmt_load(layout, &pf, c->out_nan) ||
        (mask_obj != Py_None && data_load(mask_obj, &mask_data, &mask_len)) || sigma_load(sig, &c->a.num, &c->a.den))
        goto done;
    c->nm.f = cf.f;
    /* the scale held in the compute format (normal_scale), read as the emulation reads a value; its sign for infinite
       scores */
    int rc = femu_set(&c->nm.x, &c->nm.f, ROUND_NEAREST_EVEN, flush);
    if (!rc) rc = normal_scale(&skind, &sneg, &sm, &se, &cf.f, &c->a.num, &c->a.den, E);
    if (!rc && sm.n > 1) rc = EXACTREF_INTERNAL;
    if (rc) {
        error(rc);
        goto done;
    }
    femu_read(&c->nm.sigma, &c->nm.x, skind, sneg, sm.n ? sm.w[0] : 0, se, c->nm.x.emin);
    c->a.sign = c->nm.sigma.kind == VALUE_FINITE && !c->nm.sigma.sig ? 0 : c->nm.sigma.neg ? -1 : 1;
    if (mask_obj != Py_None) c->a.mask = mask_data;
    if (mask_load(mask_layout, &c->a)) goto done;
    c->a.S = (size_t)S;
    c->a.Ev = (size_t)Ev;
    c->a.causal = causal;
    c->a.E = E;
    c->out = pf.f;
    c->out_size = part_size(&pf);
    c->rnd = rnd;
    c->ovf = ovf;
    if ((rc = att_gnorm_query_slots(c, (size_t)slots))) {
        error(rc);
        goto done;
    }
    if (!(b->keep = PyTuple_Pack(5, qo, ko, gdo, vdo, mask_obj))) goto done;
    out = PyCapsule_New(b, ATT_GNORM_CALL_CAPSULE, gnorm_call_destroy);
done:
    big_free(&sm);
    if (!out || out == Py_None) {
        att_gnorm_call_free(c);
        Py_XDECREF(b->keep);
        free(b);
    }
    return out;
}

/* attention_gnorm_group(call, kr0, vr0, kblock, vblock, cap): a key and value unit's tile, adding to the two blocks */
static PyObject *py_attention_gnorm_group(PyObject *self, PyObject *args) {
    PyObject *co, *ko, *vo;
    Py_ssize_t kr0, vr0, cap;
    (void)self;
    if (!PyArg_ParseTuple(args, "OnnOOn", &co, &kr0, &vr0, &ko, &vo, &cap)) return NULL;
    gnorm_call_box *cb = PyCapsule_GetPointer(co, ATT_GNORM_CALL_CAPSULE);
    att_gnorm_block *kb = cb ? PyCapsule_GetPointer(ko, ATT_GNORM_BLOCK_CAPSULE) : NULL, *vb = kb ? PyCapsule_GetPointer(vo, ATT_GNORM_BLOCK_CAPSULE) : NULL;
    if (!vb) return NULL;
    gnorm_group_box *b = calloc(1, sizeof *b);
    if (!b) return PyErr_NoMemory();
    att_gnorm_group_init(&b->g);
    int rc = att_gnorm_group_start(&b->g, &cb->c, (size_t)kr0, (size_t)vr0, kb, vb, (size_t)cap);
    PyObject *out = rc ? error(rc) : PyCapsule_New(b, ATT_GNORM_GROUP_CAPSULE, gnorm_group_destroy);
    if (!out) {
        att_gnorm_group_free(&b->g);
        free(b);
        return NULL;
    }
    b->call = Py_NewRef(co);
    b->kb = Py_NewRef(ko);
    b->vb = Py_NewRef(vo);
    return out;
}

static int gnorm_args(PyObject *go, PyObject *co, gnorm_group_box **g, gnorm_call_box **c) {
    *g = PyCapsule_GetPointer(go, ATT_GNORM_GROUP_CAPSULE);
    *c = *g ? PyCapsule_GetPointer(co, ATT_GNORM_CALL_CAPSULE) : NULL;
    return *g && *c ? 0 : -1;
}

/* attention_gnorm_tile(group, rows): the group's next tile, its rows as attention_gtol_tile's */
static PyObject *py_attention_gnorm_tile(PyObject *self, PyObject *args) {
    PyObject *go, *rows_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &go, &rows_obj)) return NULL;
    gnorm_group_box *b = PyCapsule_GetPointer(go, ATT_GNORM_GROUP_CAPSULE);
    const unsigned char *rows;
    Py_ssize_t len;
    if (!b || data_load(rows_obj, &rows, &len)) return NULL;
    size_t T = (size_t)len / (8 * ATT_GR_INFO);
    if (T > b->g.cap) {
        PyErr_SetString(PyExc_ValueError, "attention_gnorm_tile: more rows than the group's tiles hold");
        return NULL;
    }
    memcpy(b->g.rinfo, rows, T * 8 * ATT_GR_INFO);
    b->g.T = T;
    return Py_NewRef(Py_None);
}

static PyObject *gnorm_phase(PyObject *args, int keys) {
    PyObject *go, *co;
    Py_ssize_t x0, x1;
    if (!PyArg_ParseTuple(args, "OOnn", &go, &co, &x0, &x1)) return NULL;
    gnorm_group_box *g;
    gnorm_call_box *c;
    if (gnorm_args(go, co, &g, &c)) return NULL;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = keys ? att_gnorm_tile_keys(&g->g, &c->c, (size_t)x0, (size_t)x1) : att_gnorm_tile_rows(&g->g, &c->c, (size_t)x0, (size_t)x1);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_gnorm_tile_rows(PyObject *self, PyObject *args) {
    (void)self;
    return gnorm_phase(args, 0);
}

static PyObject *py_attention_gnorm_tile_keys(PyObject *self, PyObject *args) {
    (void)self;
    return gnorm_phase(args, 1);
}

/* attention_gnorm_tile_queries(group, call, r0, r1): rows r0 to r1's grad_query (E per row): (encodings, statuses) */
static PyObject *py_attention_gnorm_tile_queries(PyObject *self, PyObject *args) {
    PyObject *go, *co;
    Py_ssize_t r0, r1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOnn", &go, &co, &r0, &r1)) return NULL;
    gnorm_group_box *g;
    gnorm_call_box *c;
    if (gnorm_args(go, co, &g, &c)) return NULL;
    size_t n = (size_t)(r1 - r0) * (size_t)c->c.a.E, size = c->c.out_size;
    PyObject *e = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(n * size)), *s = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n), *out = NULL;
    if (e && s) {
        int rc;
        unsigned char *ed = (unsigned char *)PyBytes_AsString(e), *sd = (unsigned char *)PyBytes_AsString(s);
        Py_BEGIN_ALLOW_THREADS
        rc = att_gnorm_tile_queries(&g->g, &c->c, (size_t)r0, (size_t)r1, ed, sd);
        Py_END_ALLOW_THREADS
        out = rc ? error(rc) : PyTuple_Pack(2, e, s);
    }
    Py_XDECREF(e);
    Py_XDECREF(s);
    return out;
}

/* attention_gnorm_slots(call, which, index, rows): an element whose index order overflowed, from its rows (ATT_GR_INFO
   values, key row, value row each, as native int64), by Lemma O's slots: its encoding */
static PyObject *py_attention_gnorm_slots(PyObject *self, PyObject *args) {
    PyObject *co, *rows_obj;
    int which;
    Py_ssize_t index;
    (void)self;
    if (!PyArg_ParseTuple(args, "OinO", &co, &which, &index, &rows_obj)) return NULL;
    gnorm_call_box *c = PyCapsule_GetPointer(co, ATT_GNORM_CALL_CAPSULE);
    const unsigned char *rows;
    Py_ssize_t len;
    if (!c || data_load(rows_obj, &rows, &len)) return NULL;
    PyObject *e = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)c->c.out_size);
    if (!e) return NULL;
    int rc = att_gnorm_slots((unsigned char *)PyBytes_AsString(e), &c->c, which, (size_t)index, (const int64_t *)rows, (size_t)len / (8 * (ATT_GR_INFO + 2)));
    if (rc) {
        Py_DECREF(e);
        return error(rc);
    }
    return e;
}

static PyObject *py_attention_gtol_call(PyObject *self, PyObject *args) {
    PyObject *gro, *qo, *ko, *gdo, *vdo, *gso, *qso, *kso, *odo, *ldo, *to, *sig, *mask_obj, *mask_layout, *layout, *f64_layout, *refs[3], *radii;
    PyObject *ro[5] = {Py_None, Py_None, Py_None, Py_None, Py_None}, *lrad = Py_None, *mrad = Py_None; /* the radii: Q's, K's, V's, grad's, out's */
    Py_ssize_t E, u, S, Ev;
    long long pmin = 0, dmin = 0;
    int causal, rnd, ovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOnnnnpOOOiiOOOOO|LL", &gro, &qo, &ko, &gdo, &vdo, &gso, &qso, &kso, &odo, &ldo, &to, &sig, &E, &u, &S, &Ev,
                          &causal, &mask_obj, &mask_layout, &layout, &rnd, &ovf, &f64_layout, &refs[0], &refs[1], &refs[2], &radii, &pmin, &dmin) ||
        (radii != Py_None && !PyArg_ParseTuple(radii, "OOOOOOO", &ro[0], &ro[1], &ro[2], &ro[3], &ro[4], &lrad, &mrad)))
        return NULL;
    grad_call_box *b = calloc(1, sizeof *b);
    if (!b) return PyErr_NoMemory();
    att_gtol_call *c = &b->c;
    att_gtol_call_init(c);
    PyObject *out = NULL;
    partfmt pf = {0}, f64 = {0};
    c->gr = PyCapsule_GetPointer(gro, ATT_GTOL_CAPSULE);
    c->a.q = operand_get(qo);
    c->a.k = operand_get(ko);
    c->gd = operand_get(gdo);
    c->vd = operand_get(vdo);
    c->gs = operand_get(gso);
    c->qs = operand_get(qso);
    c->ks = operand_get(kso);
    c->od = odo == Py_None ? NULL : operand_get(odo);
    c->ld = ldo == Py_None ? NULL : operand_get(ldo);
    c->a.tables = to == Py_None ? NULL : PyCapsule_GetPointer(to, ATT_TABLES_CAPSULE);
    /* inputs that are earlier results: their radii as operands, the given logsumexp's and the float mask's as float64 */
    const operand *rops[5] = {NULL, NULL, NULL, NULL, NULL};
    for (int z = 0; z < 5; z++)
        if (ro[z] != Py_None && !(rops[z] = operand_get(ro[z]))) goto done;
    c->a.rq = rops[0];
    c->a.rk = rops[1];
    c->rv = rops[2];
    c->rg = rops[3];
    c->ro = rops[4];
    const unsigned char *mask_data = NULL;
    Py_ssize_t mask_len, len;
    if ((lrad != Py_None && data_load(lrad, &c->lrad, &len)) || (mrad != Py_None && data_load(mrad, &c->a.mrad, &len))) goto done;
    c->a.uncertain = c->a.rq || c->a.rk || c->a.mrad;
    if (!c->gr || !c->a.q || !c->a.k || !c->gd || !c->vd || !c->gs || !c->qs || !c->ks || (odo != Py_None && !c->od) || (ldo != Py_None && !c->ld) ||
        (to != Py_None && !c->a.tables) || sigma_load(sig, &c->a.num, &c->a.den) ||
        (mask_obj != Py_None && data_load(mask_obj, &mask_data, &mask_len)) || partfmt_load(layout, &pf, c->out_nan) || partfmt_load(f64_layout, &f64, c->f64_nan))
        goto done;
    for (int z = 0; z < 3; z++)
        if (data_load(refs[z], &c->ref[z], &len)) goto done;
    if (mask_obj != Py_None) c->a.mask = mask_data;
    if (mask_load(mask_layout, &c->a)) goto done;
    c->a.mtables = c->a.tables ? c->a.tables + 1 : NULL;
    c->a.S = (size_t)S;
    c->a.Ev = (size_t)Ev;
    c->a.causal = causal;
    c->a.sign = !c->a.den.n ? 1 : !c->a.num.n ? 0 : c->a.num.neg ? -1 : 1;
    c->a.E = E;
    c->a.u = u;
    c->a.p = c->gr->w;
    c->out = pf.f;
    c->f64 = f64.f;
    c->out_size = part_size(&pf);
    c->rnd = rnd;
    c->ovf = ovf;
    c->pmin = pmin;
    c->dmin = dmin;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = att_gtol_call_prepare(c);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    if (!(b->keep = PyTuple_Pack(16, gro, qo, ko, gdo, vdo, gso, qso, kso, odo, ldo, to, mask_obj, refs[0], refs[1], refs[2], radii))) goto done;
    out = PyCapsule_New(b, ATT_GTOL_CALL_CAPSULE, grad_call_destroy);
done:
    if (!out) {
        att_gtol_call_free(c);
        Py_XDECREF(b->keep);
        free(b);
    }
    return out;
}

#define ATT_GTOL_BLOCK_CAPSULE "exactref._c.att_gtol_block"

static void grad_block_destroy(PyObject *capsule) {
    att_gtol_block *b = PyCapsule_GetPointer(capsule, ATT_GTOL_BLOCK_CAPSULE);
    if (!b) return;
    att_gtol_block_free(b);
    free(b);
}

/* attention_gtol_block(call, key, r0): a key block's grad_key sums (key, K rows r0..) or a value block's grad_value sums
   (V rows r0..), as a capsule */
static PyObject *py_attention_gtol_block(PyObject *self, PyObject *args) {
    PyObject *co;
    int key;
    Py_ssize_t r0;
    (void)self;
    if (!PyArg_ParseTuple(args, "Opn", &co, &key, &r0)) return NULL;
    grad_call_box *cb = PyCapsule_GetPointer(co, ATT_GTOL_CALL_CAPSULE);
    if (!cb) return NULL;
    att_gtol_block *b = malloc(sizeof *b);
    if (!b) return PyErr_NoMemory();
    int rc = att_gtol_block_start(b, &cb->c, key, (size_t)r0);
    PyObject *out = rc ? error(rc) : PyCapsule_New(b, ATT_GTOL_BLOCK_CAPSULE, grad_block_destroy);
    if (!out) {
        att_gtol_block_free(b);
        free(b);
    }
    return out;
}

/* attention_gtol_group(call, kr0, vr0, kblock, vblock, cap): a key and value unit's tile, adding to the two blocks */
static PyObject *py_attention_gtol_group(PyObject *self, PyObject *args) {
    PyObject *co, *ko, *vo;
    Py_ssize_t kr0, vr0, cap;
    (void)self;
    if (!PyArg_ParseTuple(args, "OnnOOn", &co, &kr0, &vr0, &ko, &vo, &cap)) return NULL;
    grad_call_box *cb = PyCapsule_GetPointer(co, ATT_GTOL_CALL_CAPSULE);
    att_gtol_block *kb = cb ? PyCapsule_GetPointer(ko, ATT_GTOL_BLOCK_CAPSULE) : NULL, *vb = kb ? PyCapsule_GetPointer(vo, ATT_GTOL_BLOCK_CAPSULE) : NULL;
    if (!vb) return NULL;
    grad_group_box *b = calloc(1, sizeof *b);
    if (!b) return PyErr_NoMemory();
    att_gtol_group_init(&b->g);
    int rc = att_gtol_group_start(&b->g, &cb->c, (size_t)kr0, (size_t)vr0, kb, vb, (size_t)cap);
    PyObject *out = rc ? error(rc) : PyCapsule_New(b, ATT_GTOL_GROUP_CAPSULE, grad_group_destroy);
    if (!out) {
        att_gtol_group_free(&b->g);
        free(b);
        return NULL;
    }
    b->call = Py_NewRef(co);
    b->kb = Py_NewRef(ko);
    b->vb = Py_NewRef(vo);
    return out;
}

static int grad_args(PyObject *go, PyObject *co, grad_group_box **g, grad_call_box **c) {
    *g = PyCapsule_GetPointer(go, ATT_GTOL_GROUP_CAPSULE);
    *c = *g ? PyCapsule_GetPointer(co, ATT_GTOL_CALL_CAPSULE) : NULL;
    return *g && *c ? 0 : -1;
}

/* attention_gtol_tile(group, rows): the group's next tile, its rows as (query row, query index, mask offset, mask step,
   output-gradient row, broadcast slot or -1, copy, copies) in native int64 */
static PyObject *py_attention_gtol_tile(PyObject *self, PyObject *args) {
    PyObject *go, *rows_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OO", &go, &rows_obj)) return NULL;
    grad_group_box *b = PyCapsule_GetPointer(go, ATT_GTOL_GROUP_CAPSULE);
    const unsigned char *rows;
    Py_ssize_t len;
    if (!b || data_load(rows_obj, &rows, &len)) return NULL;
    size_t T = (size_t)len / (8 * ATT_GR_INFO);
    if (T > b->g.cap) {
        PyErr_SetString(PyExc_ValueError, "attention_gtol_tile: more rows than the group's tiles hold");
        return NULL;
    }
    memcpy(b->g.rinfo, rows, T * 8 * ATT_GR_INFO);
    b->g.T = T;
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_gtol_tile_rows(PyObject *self, PyObject *args) {
    PyObject *go, *co;
    Py_ssize_t r0, r1;
    (void)self;
    grad_group_box *g;
    grad_call_box *c;
    if (!PyArg_ParseTuple(args, "OOnn", &go, &co, &r0, &r1) || grad_args(go, co, &g, &c)) return NULL;
    int rc;
    size_t closed;
    Py_BEGIN_ALLOW_THREADS
    rc = att_gtol_tile_rows(&closed, &g->g, &c->c, (size_t)r0, (size_t)r1);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return PyLong_FromSize_t(closed);
}

/* attention_gtol_tile_need(group): None where every P' and dS' end of the tile's rows fit the bits the call's sums are
   sized for, else (P' bits, dS' bits), the most its rows need (0 where they fit), for the call made again */
static PyObject *py_attention_gtol_tile_need(PyObject *self, PyObject *args) {
    PyObject *go;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &go)) return NULL;
    grad_group_box *b = PyCapsule_GetPointer(go, ATT_GTOL_GROUP_CAPSULE);
    if (!b) return NULL;
    long long need[2] = {0, 0};
    for (size_t r = 0; r < b->g.T; r++)
        for (int z = 0; z < 2; z++)
            if (b->g.need[2 * r + z] > need[z]) need[z] = b->g.need[2 * r + z];
    if (!need[0] && !need[1]) return Py_NewRef(Py_None);
    return Py_BuildValue("(LL)", need[0], need[1]);
}

static PyObject *py_attention_gtol_tile_keys(PyObject *self, PyObject *args) {
    PyObject *go, *co;
    Py_ssize_t j0, j1;
    (void)self;
    grad_group_box *g;
    grad_call_box *c;
    if (!PyArg_ParseTuple(args, "OOnn", &go, &co, &j0, &j1) || grad_args(go, co, &g, &c)) return NULL;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = att_gtol_tile_keys(&g->g, &c->c, (size_t)j0, (size_t)j1);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

/* the four parts of count elements' bounds (tolerance, low, high, flags), as new bytes */
static int parts_new(PyObject **res, unsigned char **o, size_t count, size_t size) {
    Py_ssize_t sizes[4] = {(Py_ssize_t)(count * 8), (Py_ssize_t)(count * size), (Py_ssize_t)(count * size), (Py_ssize_t)count};
    for (int z = 0; z < 4; z++) {
        if (!(res[z] = PyBytes_FromStringAndSize(NULL, sizes[z]))) return -1;
        o[z] = (unsigned char *)PyBytes_AsString(res[z]);
        memset(o[z], 0, (size_t)sizes[z]);
    }
    return 0;
}

static PyObject *py_attention_gtol_tile_queries(PyObject *self, PyObject *args) {
    PyObject *go, *co, *res[4] = {NULL}, *out = NULL;
    Py_ssize_t r0, r1;
    (void)self;
    grad_group_box *g;
    grad_call_box *c;
    if (!PyArg_ParseTuple(args, "OOnn", &go, &co, &r0, &r1) || grad_args(go, co, &g, &c)) return NULL;
    unsigned char *o[4];
    if (!parts_new(res, o, (size_t)(r1 - r0) * (size_t)c->c.a.E, c->c.out_size)) {
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = att_gtol_tile_queries(&g->g, &c->c, (size_t)r0, (size_t)r1, o[0], o[1], o[2], o[3]);
        Py_END_ALLOW_THREADS
        out = rc ? error(rc) : PyTuple_Pack(4, res[0], res[1], res[2], res[3]);
    }
    for (int z = 0; z < 4; z++) Py_XDECREF(res[z]);
    return out;
}

static PyObject *py_attention_gtol_query_slots(PyObject *self, PyObject *args) {
    PyObject *co;
    Py_ssize_t count;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &co, &count)) return NULL;
    grad_call_box *c = PyCapsule_GetPointer(co, ATT_GTOL_CALL_CAPSULE);
    if (!c) return NULL;
    int rc = att_gtol_query_slots(&c->c, (size_t)count);
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_gtol_tile_done(PyObject *self, PyObject *args) {
    PyObject *go, *co;
    (void)self;
    grad_group_box *g;
    grad_call_box *c;
    if (!PyArg_ParseTuple(args, "OO", &go, &co) || grad_args(go, co, &g, &c)) return NULL;
    int rc = att_gtol_tile_done(&g->g, &c->c);
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_gtol_group_carry(PyObject *self, PyObject *args) {
    PyObject *go, *co;
    Py_ssize_t j0, j1;
    (void)self;
    grad_group_box *g;
    grad_call_box *c;
    if (!PyArg_ParseTuple(args, "OOnn", &go, &co, &j0, &j1) || grad_args(go, co, &g, &c)) return NULL;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = att_gtol_group_carry(&g->g, &c->c, (size_t)j0, (size_t)j1);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_gtol_group_carried(PyObject *self, PyObject *args) {
    PyObject *go;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &go)) return NULL;
    grad_group_box *b = PyCapsule_GetPointer(go, ATT_GTOL_GROUP_CAPSULE);
    if (!b) return NULL;
    int rc = att_gtol_group_carried(&b->g);
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_gtol_group_fold(PyObject *self, PyObject *args) {
    PyObject *go, *co;
    Py_ssize_t j0, j1;
    (void)self;
    grad_group_box *g;
    grad_call_box *c;
    if (!PyArg_ParseTuple(args, "OOnn", &go, &co, &j0, &j1) || grad_args(go, co, &g, &c)) return NULL;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = att_gtol_group_fold(&g->g, &c->c, (size_t)j0, (size_t)j1);
    Py_END_ALLOW_THREADS
    if (rc) return error(rc);
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_gtol_group_folded(PyObject *self, PyObject *args) {
    PyObject *go;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &go)) return NULL;
    grad_group_box *b = PyCapsule_GetPointer(go, ATT_GTOL_GROUP_CAPSULE);
    if (!b) return NULL;
    att_gtol_group_folded(&b->g);
    return Py_NewRef(Py_None);
}

/* attention_gtol_block_finish(block, call, key, j0, j1): keys j0 to j1's elements after the block's last unit: (tolerances,
   lows, highs, flags) */
static PyObject *py_attention_gtol_block_finish(PyObject *self, PyObject *args) {
    PyObject *bo, *co, *res[4] = {NULL}, *out = NULL;
    int key;
    Py_ssize_t j0, j1;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOpnn", &bo, &co, &key, &j0, &j1)) return NULL;
    att_gtol_block *b = PyCapsule_GetPointer(bo, ATT_GTOL_BLOCK_CAPSULE);
    grad_call_box *c = b ? PyCapsule_GetPointer(co, ATT_GTOL_CALL_CAPSULE) : NULL;
    if (!c) return NULL;
    unsigned char *o[4];
    if (!parts_new(res, o, (size_t)(j1 - j0) * b->cols, c->c.out_size)) {
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = att_gtol_block_finish(b, &c->c, key, (size_t)j0, (size_t)j1, o[0], o[1], o[2], o[3]);
        Py_END_ALLOW_THREADS
        out = rc ? error(rc) : Py_BuildValue("(OOOO)", res[0], res[1], res[2], res[3]);
    }
    for (int z = 0; z < 4; z++) Py_XDECREF(res[z]);
    return out;
}

static PyObject *py_attention_program_build(PyObject *self, PyObject *args) {
    PyObject *so, *f64_layout;
    int sign;
    (void)self;
    if (!PyArg_ParseTuple(args, "OiO", &so, &sign, &f64_layout)) return NULL;
    const att_settings *s = PyCapsule_GetPointer(so, ATT_SETTINGS_CAPSULE);
    if (!s) return NULL;
    att_prog *g = malloc(sizeof *g);
    if (!g) return PyErr_NoMemory();
    att_prog_init(g);
    int applicable = 0, bad = -1, rc = fmt_load(f64_layout, &g->f64) ? -1 : 0;
    if (!rc) {
        Py_BEGIN_ALLOW_THREADS
        rc = att_prog_build(g, &applicable, &bad, s, sign);
        if (!rc && applicable) rc = att_prog_prepare(g, &s->a[ATT_SC_SCORES].f, s->E);
        Py_END_ALLOW_THREADS
    }
    PyObject *out = NULL;
    if (!rc && applicable && (out = PyCapsule_New(g, ATT_PROG_CAPSULE, att_prog_destroy))) return out;
    att_prog_free(g);
    free(g);
    if (rc > 0) return settings_error(rc, bad);
    if (rc || PyErr_Occurred()) return NULL; /* PyCapsule_New's failure set its exception */
    return Py_NewRef(Py_None);
}

static PyObject *py_attention_program(PyObject *self, PyObject *args) {
    PyObject *qo, *ko, *vo, *go, *rows_obj, *mask_obj, *mask_layout, *layout, *lse_layout, *refs, *lse_refs, *rqo, *rko, *vvo, *vro, *vunbo, *mrado, *to,
        *sig;
    Py_ssize_t E, kr0, vr0, S, Ev;
    int causal, rnd, ovf, lrnd, lovf;
    long long ve, u;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOnOnnnnpOOOiiOiiOOOOOOLOOOLO", &qo, &ko, &vo, &go, &E, &rows_obj, &kr0, &vr0, &S, &Ev, &causal, &mask_obj,
                          &mask_layout, &layout, &rnd, &ovf, &lse_layout, &lrnd, &lovf, &refs, &lse_refs, &rqo, &rko, &vvo, &vro, &ve, &vunbo, &mrado, &to,
                          &u, &sig))
        return NULL;
    att_call a;
    memset(&a, 0, sizeof a);
    a.q = operand_get(qo);
    a.k = operand_get(ko);
    a.v = operand_get(vo);
    const att_prog *g = PyCapsule_GetPointer(go, ATT_PROG_CAPSULE);
    if (!a.q || !a.k || !a.v || !g) return NULL;
    /* inputs that are earlier results: their radii */
    if ((rqo != Py_None && !(a.rq = operand_get(rqo))) || (rko != Py_None && !(a.rk = operand_get(rko)))) return NULL;
    Py_ssize_t radii_len;
    if ((vvo != Py_None && (data_load(vvo, &a.vv, &radii_len) || data_load(vro, &a.vr, &radii_len) || data_load(vunbo, &a.vunb, &radii_len))) ||
        (mrado != Py_None && data_load(mrado, &a.mrad, &radii_len)))
        return NULL;
    a.ve = ve;
    a.uncertain = rqo != Py_None || rko != Py_None || vvo != Py_None || mrado != Py_None;
    partfmt pf = {0}, lf = {0};
    bigint nan[2], lnan[2];
    for (int z = 0; z < 2; z++) {
        big_init(&nan[z]);
        big_init(&lnan[z]);
    }
    big_init(&a.num);
    big_init(&a.den);
    const unsigned char *rows, *rf, *lrf;
    Py_ssize_t len, n1, n2;
    PyObject *out = NULL, *res[9] = {NULL};
    const unsigned char *mask_data = NULL;
    Py_ssize_t mask_len;
    if (partfmt_load(layout, &pf, nan) || partfmt_load(lse_layout, &lf, lnan) || data_load(rows_obj, &rows, &len) || data_load(refs, &rf, &n1) ||
        data_load(lse_refs, &lrf, &n2) || (mask_obj != Py_None && data_load(mask_obj, &mask_data, &mask_len)))
        goto done;
    if (mask_obj != Py_None) a.mask = mask_data;
    if (mask_load(mask_layout, &a)) goto done;
    a.S = (size_t)S;
    a.Ev = (size_t)Ev;
    a.causal = causal;
    a.sign = g->sign;
    a.E = E;
    a.u = u;
    a.p = g->w;
    /* Lemma Dt's tables for the program's weights (None: Lemma X per weight) */
    a.tables = to == Py_None ? NULL : PyCapsule_GetPointer(to, ATT_TABLES_CAPSULE);
    if ((to != Py_None && !a.tables) || sigma_load(sig, &a.num, &a.den)) goto done;
    a.out = pf.f;
    a.lse = lf.f;
    a.out_size = part_size(&pf);
    a.lse_size = part_size(&lf);
    a.rnd = rnd;
    a.ovf = ovf;
    a.lrnd = lrnd;
    a.lovf = lovf;
    size_t count = (size_t)len / 32, cells = count * a.Ev;
    Py_ssize_t sizes[9] = {(Py_ssize_t)count, (Py_ssize_t)(cells * 8), (Py_ssize_t)(cells * a.out_size), (Py_ssize_t)(cells * a.out_size),
                           (Py_ssize_t)cells, (Py_ssize_t)(count * 8), (Py_ssize_t)(count * a.lse_size), (Py_ssize_t)(count * a.lse_size),
                           (Py_ssize_t)count};
    for (int z = 0; z < 9; z++)
        if (!(res[z] = PyBytes_FromStringAndSize(NULL, sizes[z]))) goto done;
    unsigned char *o[9];
    for (int z = 0; z < 9; z++) o[z] = (unsigned char *)PyBytes_AsString(res[z]);
    for (int z = 1; z < 9; z++) memset(o[z], 0, (size_t)sizes[z]);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    att_row w;
    att_row_init(&w);
    for (size_t r = 0; !rc && r < count; r++) {
        int64_t qr, i, moff, mstep;
        memcpy(&qr, rows + 32 * r, 8);
        memcpy(&i, rows + 32 * r + 8, 8);
        memcpy(&moff, rows + 32 * r + 16, 8);
        memcpy(&mstep, rows + 32 * r + 24, 8);
        rc = att_program_row(&w, &a, g, (size_t)qr, (size_t)i, (size_t)moff, (size_t)mstep, (size_t)kr0, (size_t)vr0, rf + r * a.Ev * a.out_size,
                             lrf + r * a.lse_size, o[1] + r * a.Ev * 8, o[2] + r * a.Ev * a.out_size, o[3] + r * a.Ev * a.out_size, o[4] + r * a.Ev,
                             o[5] + r * 8, o[6] + r * a.lse_size, o[7] + r * a.lse_size, o[8] + r, o[0] + r);
    }
    att_row_free(&w);
    Py_END_ALLOW_THREADS
    (void)n1;
    (void)n2;
    (void)mask_len;
    if (rc)
        error(rc);
    else
        out = Py_BuildValue("(OOOOOOOOO)", res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[8]);
done:
    for (int z = 0; z < 9; z++) Py_XDECREF(res[z]);
    for (int z = 0; z < 2; z++) {
        big_free(&nan[z]);
        big_free(&lnan[z]);
    }
    big_free(&a.num);
    big_free(&a.den);
    return out;
}

/* The attention forward's normal answer (attention_normal.c) */
static PyObject *py_attention_normal(PyObject *self, PyObject *args) {
    PyObject *qo, *ko, *vo, *compute_layout, *sig, *rows_obj, *mask_obj, *mask_layout, *layout, *lse_layout;
    Py_ssize_t E, kr0, vr0, S, Ev;
    int flush, causal, rnd, ovf, lrnd, lovf;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOpOnOnnnnpOOOiiOii", &qo, &ko, &vo, &compute_layout, &flush, &sig, &E, &rows_obj, &kr0, &vr0, &S, &Ev, &causal,
                          &mask_obj, &mask_layout, &layout, &rnd, &ovf, &lse_layout, &lrnd, &lovf))
        return NULL;
    att_call a;
    memset(&a, 0, sizeof a);
    a.q = operand_get(qo);
    a.k = operand_get(ko);
    a.v = operand_get(vo);
    if (!a.q || !a.k || !a.v) return NULL;
    att_normal nm;
    partfmt cf = {0}, pf = {0}, lf = {0};
    bigint cnan[2], nan[2], lnan[2], sm;
    for (int z = 0; z < 2; z++) {
        big_init(&cnan[z]);
        big_init(&nan[z]);
        big_init(&lnan[z]);
    }
    big_init(&sm);
    big_init(&a.num);
    big_init(&a.den);
    PyObject *out = NULL, *res[2] = {NULL, NULL};
    int64_t se = 0;
    int skind = VALUE_FINITE, sneg = 0;
    const unsigned char *rows, *mask_data = NULL;
    Py_ssize_t len, mask_len;
    if (partfmt_load(compute_layout, &cf, cnan) || partfmt_load(layout, &pf, nan) || partfmt_load(lse_layout, &lf, lnan) ||
        data_load(rows_obj, &rows, &len) || (mask_obj != Py_None && data_load(mask_obj, &mask_data, &mask_len)) ||
        sigma_load(sig, &a.num, &a.den))
        goto done;
    nm.f = cf.f;
    {
        /* the scale held in the compute format (normal_scale), read as the emulation reads a value; its sign for
           infinite scores */
        int rc = femu_set(&nm.x, &nm.f, ROUND_NEAREST_EVEN, flush);
        if (!rc) rc = normal_scale(&skind, &sneg, &sm, &se, &cf.f, &a.num, &a.den, E);
        if (!rc && sm.n > 1) rc = EXACTREF_INTERNAL;
        if (rc) {
            error(rc);
            goto done;
        }
    }
    femu_read(&nm.sigma, &nm.x, skind, sneg, sm.n ? sm.w[0] : 0, se, nm.x.emin);
    a.sign = nm.sigma.kind == VALUE_FINITE && !nm.sigma.sig ? 0 : nm.sigma.neg ? -1 : 1;
    if (mask_obj != Py_None) a.mask = mask_data;
    if (mask_load(mask_layout, &a)) goto done;
    a.S = (size_t)S;
    a.Ev = (size_t)Ev;
    a.causal = causal;
    a.E = E;
    a.out = pf.f;
    a.lse = lf.f;
    a.out_size = part_size(&pf);
    a.lse_size = part_size(&lf);
    a.rnd = rnd;
    a.ovf = ovf;
    a.lrnd = lrnd;
    a.lovf = lovf;
    size_t count = (size_t)len / 32;
    if (!(res[0] = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * a.Ev * a.out_size))) ||
        !(res[1] = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(count * a.lse_size))))
        goto done;
    unsigned char *enc = (unsigned char *)PyBytes_AsString(res[0]), *lenc = (unsigned char *)PyBytes_AsString(res[1]);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    for (size_t r = 0; !rc && r < count; r++) {
        int64_t qr, i, moff, mstep;
        memcpy(&qr, rows + 32 * r, 8);
        memcpy(&i, rows + 32 * r + 8, 8);
        memcpy(&moff, rows + 32 * r + 16, 8);
        memcpy(&mstep, rows + 32 * r + 24, 8);
        rc = att_normal_row(&a, &nm, (size_t)qr, (size_t)i, (size_t)moff, (size_t)mstep, (size_t)kr0, (size_t)vr0, enc + r * a.Ev * a.out_size,
                            lenc + r * a.lse_size);
    }
    Py_END_ALLOW_THREADS
    (void)mask_len;
    if (rc)
        error(rc);
    else
        out = Py_BuildValue("(OO)", res[0], res[1]);
done:
    Py_XDECREF(res[0]);
    Py_XDECREF(res[1]);
    for (int z = 0; z < 2; z++) {
        big_free(&cnan[z]);
        big_free(&nan[z]);
        big_free(&lnan[z]);
    }
    big_free(&sm);
    big_free(&a.num);
    big_free(&a.den);
    return out;
}

/* The exact-value operations' kernels (image.c), as ops/_image.py passes their arguments: an operand is None (an
   absent one) or (data, layout, big_endian, count, low, high, bounds_big_endian, flags, conv_layout, through, emin), its
   bounds None for exact values, conv_layout None but for integers read in a float format, emin None but for a flush
   threshold; the output is (layout, is_bool, rounding, overflow, flush, emin, compute_layout). */
typedef struct {
    im_operand ops[3], g;
    im_out out;
    floatfmt f64;
    bigint nan[24];
} im_call;

static void im_call_init(im_call *c) {
    for (int k = 0; k < 24; k++) big_init(&c->nan[k]);
}

static void im_call_free(im_call *c) {
    for (int k = 0; k < 24; k++) big_free(&c->nan[k]);
}

/* One operand into o (its NaN encodings in nan[0 .. 3]), its data holding at least `need` elements or one. -1 with a
   Python error on failure. */
static int im_operand_load(PyObject *t, im_operand *o, bigint *nan, size_t need) {
    o->data = o->low = o->high = o->flags = NULL;
    o->conv = o->through = o->has_emin = 0;
    o->count = 0;
    if (t == Py_None) return 0;
    PyObject *data, *layout, *low, *high, *flags, *conv, *emin;
    Py_ssize_t count, len;
    if (!PyArg_ParseTuple(t, "OOpnOOpOOpO", &data, &layout, &o->big, &count, &low, &high, &o->low_big, &flags, &conv, &o->through, &emin)) return -1;
    o->high_big = o->low_big;
    if (partfmt_load(layout, &o->p, nan)) return -1;
    if (data == Py_None) return 0;
    size_t size = part_size(&o->p);
    if (count < 1 || (count != 1 && (size_t)count < need)) {
        PyErr_SetString(PyExc_ValueError, "image: an operand's count");
        return -1;
    }
    o->count = (size_t)count;
    if (data_load(data, &o->data, &len)) return -1;
    if ((size_t)len < o->count * size) {
        PyErr_SetString(PyExc_ValueError, "image: an operand's data");
        return -1;
    }
    if (low != Py_None) {
        if (optional_data(low, &o->low, o->count * size, "image: an operand's low") || optional_data(high, &o->high, o->count * size, "image: an operand's high") ||
            optional_data(flags, &o->flags, o->count, "image: an operand's flags"))
            return -1;
    }
    if (conv != Py_None) {
        if (layout_load(conv, &o->cf, nan + 2)) return -1;
        o->conv = 1;
    }
    if (emin != Py_None) {
        long long e = PyLong_AsLongLong(emin);
        if (e == -1 && PyErr_Occurred()) return -1;
        o->has_emin = 1;
        o->emin = e;
    }
    return 0;
}

/* The output into c->out. */
static int im_out_load(PyObject *t, im_call *c) {
    PyObject *layout, *compute;
    long long emin;
    if (!PyArg_ParseTuple(t, "OpiipLO", &layout, &c->out.is_bool, &c->out.rnd, &c->out.ovf, &c->out.flush, &emin, &compute)) return -1;
    c->out.emin = emin;
    if (partfmt_load(layout, &c->out.p, c->nan + 16) || layout_load(compute, &c->out.compute, c->nan + 18)) return -1;
    if (c->out.is_bool && !(c->out.p.is_int && c->out.p.itemsize == 1 && !c->out.p.is_signed)) {
        PyErr_SetString(PyExc_ValueError, "image: a bool output is an unsigned byte");
        return -1;
    }
    return 0;
}

/* The operands of a list into c->ops; *nops their number. */
static int im_operands_load(PyObject *list, im_call *c, int *nops, size_t need) {
    if (!PyList_Check(list) || PyList_Size(list) < 1 || PyList_Size(list) > 3) {
        PyErr_SetString(PyExc_ValueError, "image: one to three operands");
        return -1;
    }
    *nops = (int)PyList_Size(list);
    for (int s = 0; s < *nops; s++)
        if (im_operand_load(PyList_GetItem(list, s), &c->ops[s], c->nan + 4 * s, need)) return -1;
    return 0;
}

/* The output's buffers: n encodings, n exact entries when mids, n bounds. */
static int im_check_range(Py_ssize_t i0, Py_ssize_t i1) {
    if (i0 < 0 || i1 < i0) {
        PyErr_SetString(PyExc_ValueError, "image: the range");
        return -1;
    }
    return 0;
}

/* image_reference(code, operands, out, i0, i1, readings): (encodings, entry flags, entry midpoints) of elements i0 ..
   i1 - 1, or with readings the normal answer's encodings */
static PyObject *py_image_reference(PyObject *self, PyObject *args) {
    PyObject *list, *out_obj;
    int code, readings, nops;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOnnp", &code, &list, &out_obj, &i0, &i1, &readings)) return NULL;
    im_call c;
    im_call_init(&c);
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || im_operands_load(list, &c, &nops, (size_t)i1) || im_out_load(out_obj, &c)) goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&c.out.p);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_reference(enc, flags, readings ? NULL : mids, code, nops, c.ops, (size_t)i0, (size_t)i1, &c.out, readings);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = readings ? PyBytes_FromStringAndSize((const char *)enc, (Py_ssize_t)(n * size)) : bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    im_call_free(&c);
    return result;
}

/* image_bounds(code, operands, out, f64_layout, refs, w, i0, i1): (tolerances, lows, highs, flags) of elements i0 .. i1 - 1 */
static PyObject *py_image_bounds(PyObject *self, PyObject *args) {
    PyObject *list, *out_obj, *f64_layout, *refs;
    int code, nops;
    long long w;
    Py_ssize_t i0, i1, rn;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOOSLnn", &code, &list, &out_obj, &f64_layout, &refs, &w, &i0, &i1)) return NULL;
    im_call c;
    im_call_init(&c);
    unsigned char *tols = NULL, *lows = NULL, *highs = NULL, *flags = NULL;
    const unsigned char *rs;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || im_operands_load(list, &c, &nops, (size_t)i1) || im_out_load(out_obj, &c) || layout_load(f64_layout, &c.f64, c.nan + 20) ||
        data_load(refs, &rs, &rn))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&c.out.p);
    if ((size_t)rn < (size_t)i1 * size) {
        PyErr_SetString(PyExc_ValueError, "image_bounds: the reference");
        goto done;
    }
    tols = malloc(n * 8 + 1);
    lows = malloc(n * size + 1);
    highs = malloc(n * size + 1);
    flags = malloc(n + 1);
    if (!tols || !lows || !highs || !flags) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_bounds(tols, lows, highs, flags, code, nops, c.ops, (size_t)i0, (size_t)i1, &c.out, &c.f64, rs, w);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {tols, lows, highs, flags};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    free(tols);
    free(lows);
    free(highs);
    free(flags);
    im_call_free(&c);
    return result;
}

/* image_round_decimals(mode, x, decimals, constants, out, f64_layout, refs, i0, i1): round with decimals over elements
   i0 .. i1 - 1 of the operand x (image.c's RD_* modes): (encodings, entry flags, entry midpoints) for RD_REFERENCE, the
   normal answer's encodings for RD_CHAIN and RD_FORMULA, and (tolerances, lows, highs, flags) for RD_BOUNDS and
   RD_FORMULA_BOUNDS, measured from refs (None for the other modes); constants the kernel's constants as little-endian
   encodings of the output's compute format */
static PyObject *py_image_round_decimals(PyObject *self, PyObject *args) {
    PyObject *x_obj, *out_obj, *f64_layout, *refs, *consts;
    int mode;
    long long decimals;
    Py_ssize_t i0, i1, rn = 0, cn;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOLSOOOnn", &mode, &x_obj, &decimals, &consts, &out_obj, &f64_layout, &refs, &i0, &i1)) return NULL;
    im_call c;
    im_call_init(&c);
    unsigned char *bufs[4] = {NULL, NULL, NULL, NULL};
    const unsigned char *rs = NULL, *cs;
    PyObject *result = NULL;
    int bounds = mode == RD_BOUNDS || mode == RD_FORMULA_BOUNDS;
    if (mode < RD_REFERENCE || mode > RD_FORMULA_BOUNDS || decimals == 0) {
        PyErr_SetString(PyExc_ValueError, "image_round_decimals: the mode or the decimals");
        goto done;
    }
    if (im_check_range(i0, i1) || im_operand_load(x_obj, &c.ops[0], c.nan, (size_t)i1) || im_out_load(out_obj, &c) ||
        layout_load(f64_layout, &c.f64, c.nan + 20) || data_load(consts, &cs, &cn) || (bounds && data_load(refs, &rs, &rn)))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&c.out.p), csize = (size_t)(1 + c.out.compute.exp_bits + c.out.compute.man_bits + 7) / 8;
    if (!c.ops[0].data || (bounds && (size_t)rn < (size_t)i1 * size)) {
        PyErr_SetString(PyExc_ValueError, "image_round_decimals: the operand or the reference");
        goto done;
    }
    size_t lengths[4];
    if (bounds) {
        lengths[0] = n * 8, lengths[1] = lengths[2] = n * size, lengths[3] = n;
    } else {
        lengths[0] = n * size, lengths[1] = n, lengths[2] = n * ENTRY_WIDTH, lengths[3] = 0;
    }
    for (int k = 0; k < 4; k++)
        if (!(bufs[k] = malloc(lengths[k] + 1))) {
            PyErr_NoMemory();
            goto done;
        }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_round_decimals(bufs[0], bufs[1], bufs[2], bufs[3], mode, &c.ops[0], decimals, cs, (size_t)cn / csize, (size_t)i0, (size_t)i1, &c.out,
                              &c.f64, rs);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {bufs[0], bufs[1], bufs[2], bufs[3]};
    if (mode == RD_CHAIN || mode == RD_FORMULA) result = PyBytes_FromStringAndSize((const char *)bufs[0], (Py_ssize_t)lengths[0]);
    else result = bytes_tuple(bounds ? 4 : 3, parts_out, lengths, -1);
done:
    for (int k = 0; k < 4; k++) free(bufs[k]);
    im_call_free(&c);
    return result;
}

/* image_grad_reference(code, which, operands, grad, out, i0, i1, readings): a gradient's reference (or normal answer)
   of elements i0 .. i1 - 1, as image_reference gives it */
static PyObject *py_image_grad_reference(PyObject *self, PyObject *args) {
    PyObject *list, *g_obj, *out_obj;
    int code, which, readings, nops;
    Py_ssize_t i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiOOOnnp", &code, &which, &list, &g_obj, &out_obj, &i0, &i1, &readings)) return NULL;
    im_call c;
    im_call_init(&c);
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || im_operands_load(list, &c, &nops, (size_t)i1) || im_operand_load(g_obj, &c.g, c.nan + 12, (size_t)i1) ||
        im_out_load(out_obj, &c))
        goto done;
    if (!c.g.data) {
        PyErr_SetString(PyExc_ValueError, "image_grad_reference: grad");
        goto done;
    }
    size_t n = (size_t)(i1 - i0), size = part_size(&c.out.p);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_grad_reference(enc, flags, readings ? NULL : mids, code, which, nops, c.ops, &c.g, (size_t)i0, (size_t)i1, &c.out, readings);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = readings ? PyBytes_FromStringAndSize((const char *)enc, (Py_ssize_t)(n * size)) : bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    im_call_free(&c);
    return result;
}

/* image_grad_bounds(code, which, operands, grad, out, f64_layout, refs, i0, i1): (tolerances, lows, highs, flags,
   masks) of a gradient's elements i0 .. i1 - 1, masks each element's possible mask kinds (IM_MASK_*) */
static PyObject *py_image_grad_bounds(PyObject *self, PyObject *args) {
    PyObject *list, *g_obj, *out_obj, *f64_layout, *refs;
    int code, which, nops;
    Py_ssize_t i0, i1, rn;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiOOOOSnn", &code, &which, &list, &g_obj, &out_obj, &f64_layout, &refs, &i0, &i1)) return NULL;
    im_call c;
    im_call_init(&c);
    unsigned char *tols = NULL, *lows = NULL, *highs = NULL, *flags = NULL, *masks = NULL;
    const unsigned char *rs;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || im_operands_load(list, &c, &nops, (size_t)i1) || im_operand_load(g_obj, &c.g, c.nan + 12, (size_t)i1) ||
        im_out_load(out_obj, &c) || layout_load(f64_layout, &c.f64, c.nan + 20) || data_load(refs, &rs, &rn))
        goto done;
    size_t n = (size_t)(i1 - i0), size = part_size(&c.out.p);
    if (!c.g.data || (size_t)rn < (size_t)i1 * size) {
        PyErr_SetString(PyExc_ValueError, "image_grad_bounds: grad or the reference");
        goto done;
    }
    tols = malloc(n * 8 + 1);
    lows = malloc(n * size + 1);
    highs = malloc(n * size + 1);
    flags = malloc(n + 1);
    masks = malloc(n + 1);
    if (!tols || !lows || !highs || !flags || !masks) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_grad_bounds(tols, lows, highs, flags, masks, code, which, nops, c.ops, &c.g, (size_t)i0, (size_t)i1, &c.out, &c.f64, rs);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[5] = {tols, lows, highs, flags, masks};
    const size_t lengths[5] = {n * 8, n * size, n * size, n, n};
    result = bytes_tuple(5, parts_out, lengths, -1);
done:
    free(tols);
    free(lows);
    free(highs);
    free(flags);
    free(masks);
    im_call_free(&c);
    return result;
}

/* positions (int64, native order) for outputs i0 .. i1 - 1 of `width` each, and that no position is past the operand */
static int im_positions(PyObject *obj, const int64_t **positions, size_t width, Py_ssize_t i1, const im_operand *x) {
    const unsigned char *data;
    Py_ssize_t len;
    if (data_load(obj, &data, &len)) return -1;
    if ((size_t)len < (size_t)i1 * width * sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "image: the positions");
        return -1;
    }
    *positions = (const int64_t *)(const void *)data;
    for (size_t k = 0; k < (size_t)i1 * width; k++) {
        if ((*positions)[k] >= (int64_t)x->count || (*positions)[k] < -1) {
            PyErr_SetString(PyExc_ValueError, "image: a position past the operand");
            return -1;
        }
    }
    return 0;
}

/* image_quotient_grad_sum(code, operands, grad, positions, width, out, i0, i1): (encodings, entry flags, entry
   midpoints) of the remainders' gradient in b summed over its copies, outputs i0 .. i1 - 1 */
static PyObject *py_image_quotient_grad_sum(PyObject *self, PyObject *args) {
    PyObject *list, *g_obj, *pos_obj, *out_obj;
    int code, nops;
    Py_ssize_t width, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iOOOnOnn", &code, &list, &g_obj, &pos_obj, &width, &out_obj, &i0, &i1)) return NULL;
    im_call c;
    im_call_init(&c);
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    const int64_t *positions;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || width < 0 || im_operands_load(list, &c, &nops, 0) || im_operand_load(g_obj, &c.g, c.nan + 12, 0) ||
        im_out_load(out_obj, &c))
        goto done;
    if (nops != 2 || !c.g.data) {
        PyErr_SetString(PyExc_ValueError, "image_quotient_grad_sum: two operands and grad");
        goto done;
    }
    if (im_positions(pos_obj, &positions, (size_t)width, i1, &c.g)) goto done;
    for (int s = 0; s < 2; s++) {
        if (c.ops[s].count != 1 && c.ops[s].count != c.g.count) {
            PyErr_SetString(PyExc_ValueError, "image_quotient_grad_sum: an operand's elements");
            goto done;
        }
    }
    size_t n = (size_t)(i1 - i0), size = part_size(&c.out.p);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_quotient_grad_sum(enc, flags, mids, code, c.ops, &c.g, positions, (size_t)width, (size_t)i0, (size_t)i1, &c.out);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    im_call_free(&c);
    return result;
}

/* image_reduce_reference(code, scan, x, positions, width, out, i0, i1, readings): a reduction's reference (or normal
   answer) of outputs i0 .. i1 - 1 (rows with scan, each width outputs) */
static PyObject *py_image_reduce_reference(PyObject *self, PyObject *args) {
    PyObject *x_obj, *pos_obj, *out_obj;
    int code, scan, readings;
    Py_ssize_t width, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "ipOSnOnnp", &code, &scan, &x_obj, &pos_obj, &width, &out_obj, &i0, &i1, &readings)) return NULL;
    im_call c;
    im_call_init(&c);
    const int64_t *positions;
    unsigned char *enc = NULL, *flags = NULL, *mids = NULL;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || width < 0 || im_operand_load(x_obj, &c.ops[0], c.nan, 1) || im_out_load(out_obj, &c) ||
        im_positions(pos_obj, &positions, (size_t)width, i1, &c.ops[0]))
        goto done;
    size_t n = (size_t)(i1 - i0) * (scan ? (size_t)width : 1), size = part_size(&c.out.p);
    enc = malloc(n * size + 1);
    flags = malloc(n + 1);
    mids = malloc(n * ENTRY_WIDTH + 1);
    if (!enc || !flags || !mids) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_reduce_reference(enc, flags, readings ? NULL : mids, code, scan, &c.ops[0], positions, (size_t)width, (size_t)i0, (size_t)i1, &c.out, readings);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {enc, flags, mids};
    const size_t lengths[3] = {n * size, n, n * ENTRY_WIDTH};
    result = readings ? PyBytes_FromStringAndSize((const char *)enc, (Py_ssize_t)(n * size)) : bytes_tuple(3, parts_out, lengths, -1);
done:
    free(enc);
    free(flags);
    free(mids);
    im_call_free(&c);
    return result;
}

/* image_reduce_bounds(code, scan, x, positions, width, out, f64_layout, refs, i0, i1): (tolerances, lows, highs, flags) */
static PyObject *py_image_reduce_bounds(PyObject *self, PyObject *args) {
    PyObject *x_obj, *pos_obj, *out_obj, *f64_layout, *refs;
    int code, scan;
    Py_ssize_t width, i0, i1, rn;
    (void)self;
    if (!PyArg_ParseTuple(args, "ipOSnOOSnn", &code, &scan, &x_obj, &pos_obj, &width, &out_obj, &f64_layout, &refs, &i0, &i1)) return NULL;
    im_call c;
    im_call_init(&c);
    const int64_t *positions;
    const unsigned char *rs;
    unsigned char *tols = NULL, *lows = NULL, *highs = NULL, *flags = NULL;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || width < 0 || im_operand_load(x_obj, &c.ops[0], c.nan, 1) || im_out_load(out_obj, &c) ||
        layout_load(f64_layout, &c.f64, c.nan + 20) || im_positions(pos_obj, &positions, (size_t)width, i1, &c.ops[0]) || data_load(refs, &rs, &rn))
        goto done;
    size_t per = scan ? (size_t)width : 1, n = (size_t)(i1 - i0) * per, size = part_size(&c.out.p);
    if ((size_t)rn < (size_t)i1 * per * size) {
        PyErr_SetString(PyExc_ValueError, "image_reduce_bounds: the reference");
        goto done;
    }
    tols = malloc(n * 8 + 1);
    lows = malloc(n * size + 1);
    highs = malloc(n * size + 1);
    flags = malloc(n + 1);
    if (!tols || !lows || !highs || !flags) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_reduce_bounds(tols, lows, highs, flags, code, scan, &c.ops[0], positions, (size_t)width, (size_t)i0, (size_t)i1, &c.out, &c.f64, rs);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[4] = {tols, lows, highs, flags};
    const size_t lengths[4] = {n * 8, n * size, n * size, n};
    result = bytes_tuple(4, parts_out, lengths, -1);
done:
    free(tols);
    free(lows);
    free(highs);
    free(flags);
    im_call_free(&c);
    return result;
}

/* image_receivers(code, rule, x, positions, width, i0, i1, readings, flush): (ref, may, ties) of a reduction's gradient,
   per output and slot (image.c's image_receivers), ties an int64 per output */
static PyObject *py_image_receivers(PyObject *self, PyObject *args) {
    PyObject *x_obj, *pos_obj;
    int code, rule, readings, flush;
    Py_ssize_t width, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iiOSnnnpp", &code, &rule, &x_obj, &pos_obj, &width, &i0, &i1, &readings, &flush)) return NULL;
    im_call c;
    im_call_init(&c);
    const int64_t *positions;
    unsigned char *ref = NULL, *may = NULL;
    int64_t *ties = NULL;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || width < 1 || im_operand_load(x_obj, &c.ops[0], c.nan, 1) || im_positions(pos_obj, &positions, (size_t)width, i1, &c.ops[0]))
        goto done;
    size_t n = (size_t)(i1 - i0);
    ref = malloc(n * (size_t)width + 1);
    may = malloc(n * (size_t)width + 1);
    ties = malloc(n * sizeof *ties + 1);
    if (!ref || !may || !ties) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_receivers(ref, may, ties, code, rule, &c.ops[0], positions, (size_t)width, (size_t)i0, (size_t)i1, readings, flush);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[3] = {ref, may, ties};
    const size_t lengths[3] = {n * (size_t)width, n * (size_t)width, n * sizeof *ties};
    result = bytes_tuple(3, parts_out, lengths, -1);
done:
    free(ref);
    free(may);
    free(ties);
    im_call_free(&c);
    return result;
}

/* image_receiver_pairs(code, rule, scan, x, positions, width, i0, i1, readings, flush): (outs, ats, kinds, mays, ties) of
   a reduction's or scan's gradient receivers as pairs (image.c's image_receiver_pairs), outs and ats int64 per pair,
   ties an int64 per output (per row, with scan) */
static PyObject *py_image_receiver_pairs(PyObject *self, PyObject *args) {
    PyObject *x_obj, *pos_obj;
    int code, rule, scan, readings, flush;
    Py_ssize_t width, i0, i1;
    (void)self;
    if (!PyArg_ParseTuple(args, "iipOSnnnpp", &code, &rule, &scan, &x_obj, &pos_obj, &width, &i0, &i1, &readings, &flush)) return NULL;
    im_call c;
    im_call_init(&c);
    im_pairs p;
    im_pairs_init(&p);
    const int64_t *positions;
    int64_t *ties = NULL;
    PyObject *result = NULL;
    if (im_check_range(i0, i1) || width < 1 || im_operand_load(x_obj, &c.ops[0], c.nan, 1) || im_positions(pos_obj, &positions, (size_t)width, i1, &c.ops[0]))
        goto done;
    size_t n = (size_t)(i1 - i0);
    ties = malloc(n * sizeof *ties + 1);
    if (!ties) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_receiver_pairs(&p, ties, code, rule, scan, &c.ops[0], positions, (size_t)width, (size_t)i0, (size_t)i1, readings, flush);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    const void *parts_out[5] = {p.out, p.at, p.kind, p.may, ties};
    const size_t lengths[5] = {p.n * sizeof *p.out, p.n * sizeof *p.at, p.n, p.n, n * sizeof *ties};
    result = bytes_tuple(5, parts_out, lengths, -1);
done:
    free(ties);
    im_pairs_free(&p);
    im_call_free(&c);
    return result;
}

/* image_pair_groups(ats, size): (order, places, hist) of the receivers' pairs grouped by element (image.c's
   image_pair_groups), order and places int64, hist a list of the number of elements with each count */
static PyObject *py_image_pair_groups(PyObject *self, PyObject *args) {
    PyObject *at_obj;
    Py_ssize_t size, an;
    (void)self;
    if (!PyArg_ParseTuple(args, "Sn", &at_obj, &size)) return NULL;
    const unsigned char *data;
    if (size < 0 || data_load(at_obj, &data, &an)) return NULL;
    size_t npairs = (size_t)an / sizeof(int64_t);
    int64_t *order = malloc(npairs * sizeof *order + 1), *places = malloc((size_t)size * sizeof *places + 1), *hist = NULL;
    size_t top = 0;
    PyObject *result = NULL, *counts = NULL, *parts = NULL;
    if (!order || !places) {
        PyErr_NoMemory();
        goto done;
    }
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_pair_groups(order, places, &hist, &top, (const int64_t *)(const void *)data, npairs, (size_t)size);
    Py_END_ALLOW_THREADS
    if (rc) {
        error(rc);
        goto done;
    }
    counts = PyList_New((Py_ssize_t)top + 1);
    if (!counts) goto done;
    for (size_t k = 0; k <= top; k++) {
        PyObject *v = PyLong_FromLongLong((long long)hist[k]);
        if (!v || PyList_SetItem(counts, (Py_ssize_t)k, v)) goto done;
    }
    const void *parts_out[2] = {order, places};
    const size_t lengths[2] = {npairs * sizeof *order, (size_t)size * sizeof *places};
    parts = bytes_tuple(2, parts_out, lengths, -1);
    if (parts) result = Py_BuildValue("(OOO)", PyTuple_GetItem(parts, 0), PyTuple_GetItem(parts, 1), counts);
done:
    Py_XDECREF(parts);
    Py_XDECREF(counts);
    free(order);
    free(places);
    free(hist);
    return result;
}

/* image_windows(i0, i1, plane, outs, widths, coords, offsets, strides): the positions (int64) of a pool's windows for
   outputs i0 .. i1 - 1 (image.c's image_windows); outs, widths, offsets, and strides int64 per dimension, coords the
   dimensions' coordinate tables end to end */
static PyObject *py_image_windows(PyObject *self, PyObject *args) {
    PyObject *outs_obj, *widths_obj, *coords_obj, *offsets_obj, *strides_obj;
    Py_ssize_t i0, i1;
    long long plane;
    (void)self;
    if (!PyArg_ParseTuple(args, "nnLSSSSS", &i0, &i1, &plane, &outs_obj, &widths_obj, &coords_obj, &offsets_obj, &strides_obj)) return NULL;
    const unsigned char *outs, *widths, *coords, *offsets, *strides;
    Py_ssize_t on, wn, cn, fn, sn;
    if (im_check_range(i0, i1) || data_load(outs_obj, &outs, &on) || data_load(widths_obj, &widths, &wn) || data_load(coords_obj, &coords, &cn) ||
        data_load(offsets_obj, &offsets, &fn) || data_load(strides_obj, &strides, &sn))
        return NULL;
    int ndim = (int)(on / (Py_ssize_t)sizeof(int64_t));
    if (wn != on || fn != on || sn != on || ndim < 1 || ndim > IM_WINDOW_DIMS) {
        PyErr_SetString(PyExc_ValueError, "image_windows: the dimensions");
        return NULL;
    }
    const int64_t *o = (const int64_t *)(const void *)outs, *w = (const int64_t *)(const void *)widths, *f = (const int64_t *)(const void *)offsets;
    size_t width = 1;
    for (int d = 0; d < ndim; d++) {
        if (o[d] < 1 || w[d] < 1 || f[d] < 0 || (size_t)(f[d] + o[d] * w[d]) * sizeof(int64_t) > (size_t)cn) {
            PyErr_SetString(PyExc_ValueError, "image_windows: the coordinate tables");
            return NULL;
        }
        width *= (size_t)w[d];
    }
    size_t n = (size_t)(i1 - i0) * width;
    int64_t *dst = malloc(n * sizeof *dst + 1);
    if (!dst) return PyErr_NoMemory();
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = image_windows(dst, (size_t)i0, (size_t)i1, (int64_t)plane, ndim, o, w, (const int64_t *)(const void *)coords, f, (const int64_t *)(const void *)strides);
    Py_END_ALLOW_THREADS
    PyObject *result = rc ? (error(rc), NULL) : PyBytes_FromStringAndSize((const char *)dst, (Py_ssize_t)(n * sizeof *dst));
    free(dst);
    return result;
}

static PyMethodDef methods[] = {
    {"physical_cores", py_physical_cores, METH_NOARGS, "The default number of worker threads."},
    {"attention_tolerance", py_attention_tolerance, METH_VARARGS,
     "attention_tolerance(q, k, v, vt, tables, config, sigma, E, u, rows, kr0, vr0, S, Ev, causal, mask, mask_layout, layout, rnd, ovf, lse_layout, lrnd, lovf, "
     "refs, lse_refs, entry_flags, entry_mids, lse_flags, lse_mids, rq, rk, vv, vr, ve, vunb, mrad): for rows as attention_reference's (the radii as "
     "attention_program takes them), per row its status (0 bounded, 1 left to the caller), and the outputs' and "
     "logsumexp's final bounds: (status, tol, low, high, flags, lse_tol, lse_low, lse_high, lse_flags)."},
    {"attention_settings", py_attention_settings, METH_VARARGS,
     "attention_settings(rounds, accumulations, flush, emin, w, S, E, scale, methods, backward): the forward's or the backward's "
     "settings, its boundaries' and accumulations' (in attention_tol.c's ATT_SR_ and ATT_SC_ order), as a capsule with the factor the "
     "scores are multiplied by and the scale."},
    {"attention_gtol_build", py_attention_gtol_build, METH_VARARGS,
     "attention_gtol_build(settings, normal, closed, sign, f64 layout, Ev, nq, nkv, heads): the backward's constants (attention_grad_tol.c), "
     "as a capsule; without closed every row takes the step-by-step program."},
    {"attention_gtol_call", py_attention_gtol_call, METH_VARARGS,
     "attention_gtol_call(grad, q, k, gd, vd, gs, qs, ks, out, lse, tables, scale, E, u, S, Ev, causal, mask, mask layout, out layout, rounding, "
     "overflow, f64 layout, grad_value refs, grad_key refs, grad_query refs, radii[, pmin, dmin]): a call of the backward's tolerance "
     "(attention_grad_tol.c), as a capsule; out and lse the forward's given output and logsumexp, or None; radii None, or for inputs that are "
     "earlier results (Q's, K's, V's, grad's and out's radii as operands, lse's and the float mask's as float64 bytes), each None where exact; "
     "pmin and dmin the bits the P' and dS' ends are sized for (0 by default; raised to what attention_gtol_tile_need reports on a retry)."},
    {"attention_gnorm_call", py_attention_gnorm_call, METH_VARARGS,
     "attention_gnorm_call(q, k, gd, vd, compute layout, flush, sigma, E, S, Ev, causal, mask, mask layout, out layout, rounding, overflow, query "
     "slots): a call of the backward's normal answer (attention_normal.c), as a capsule."},
    {"attention_gnorm_group", py_attention_gnorm_group, METH_VARARGS,
     "attention_gnorm_group(call, kr0, vr0, kblock, vblock, cap): a key and value unit's tile, adding to the two blocks, as a capsule."},
    {"attention_gnorm_tile", py_attention_gnorm_tile, METH_VARARGS, "attention_gnorm_tile(group, rows): the group's next tile's rows."},
    {"attention_gnorm_tile_rows", py_attention_gnorm_tile_rows, METH_VARARGS, "attention_gnorm_tile_rows(group, call, r0, r1): the tile's rows r0 to r1."},
    {"attention_gnorm_tile_keys", py_attention_gnorm_tile_keys, METH_VARARGS, "attention_gnorm_tile_keys(group, call, j0, j1): the tile's terms of keys j0 to j1."},
    {"attention_gnorm_tile_queries", py_attention_gnorm_tile_queries, METH_VARARGS,
     "attention_gnorm_tile_queries(group, call, r0, r1): rows r0 to r1's grad_query: (encodings, statuses)."},
    {"attention_gnorm_block", py_attention_gnorm_block, METH_VARARGS,
     "attention_gnorm_block(call, cols): a key block's grad_key sums or a value block's grad_value sums, as a capsule."},
    {"attention_gnorm_block_finish", py_attention_gnorm_block_finish, METH_VARARGS,
     "attention_gnorm_block_finish(block, call, scaled, j0, j1): keys j0 to j1's elements after the block's last unit: (encodings, statuses)."},
    {"attention_gnorm_slots", py_attention_gnorm_slots, METH_VARARGS, "attention_gnorm_slots(call, which, index, rows): an overflowed element by Lemma O's slots."},
    {"attention_gref_refine", py_attention_gref_refine, METH_VARARGS,
     "attention_gref_refine(call, rows, elems, rowlist, p0, cap): the backward's refinement of its undecided elements as a run, in waves of "
     "tiles (attention_gref_refine_next, attention_gref_refine_tile, attention_gref_refine_result)."},
    {"attention_gref_refine_next", py_attention_gref_refine_next, METH_VARARGS, "attention_gref_refine_next(run): the tiles of the next wave, 0 when done."},
    {"attention_gref_refine_tile", py_attention_gref_refine_tile, METH_VARARGS, "attention_gref_refine_tile(run, t): runs tile t of the current wave."},
    {"attention_gref_refine_waves", py_attention_gref_refine_waves, METH_VARARGS,
     "attention_gref_refine_waves(run): (its waves so far, those that ran split), for tests."},
    {"attention_gref_refine_result", py_attention_gref_refine_result, METH_VARARGS,
     "attention_gref_refine_result(run): per element its encoding, entry flag, entry midpoint and status (1: undecided at the cap)."},
    {"attention_gref_call", py_attention_gref_call, METH_VARARGS,
     "attention_gref_call(q, k, gd, vd, gs, qs, ks, tables, scale, E, u, S, Ev, causal, mask, mask layout, out layout, rounding, overflow, p, nq, "
     "nkv, query slots): a call of the backward's reference (attention_gref.c), as a capsule."},
    {"attention_gref_group", py_attention_gref_group, METH_VARARGS,
     "attention_gref_group(call, kr0, vr0, kblock, vblock, cap): a key and value unit's tile, adding to the two blocks, as a capsule."},
    {"attention_gref_tile", py_attention_gref_tile, METH_VARARGS, "attention_gref_tile(group, rows): the group's next tile's rows."},
    {"attention_gref_tile_rows", py_attention_gref_tile_rows, METH_VARARGS, "attention_gref_tile_rows(group, call, r0, r1): the tile's rows r0 to r1."},
    {"attention_gref_tile_prep", py_attention_gref_tile_prep, METH_VARARGS, "attention_gref_tile_prep(group, call): the tile's common denominators."},
    {"attention_gref_tile_keys", py_attention_gref_tile_keys, METH_VARARGS, "attention_gref_tile_keys(group, call, j0, j1): the tile's terms of keys j0 to j1."},
    {"attention_gref_tile_queries", py_attention_gref_tile_queries, METH_VARARGS,
     "attention_gref_tile_queries(group, call, r0, r1): rows r0 to r1's grad_query: (encodings, entry flags, entry midpoints, statuses)."},
    {"attention_gref_tile_done", py_attention_gref_tile_done, METH_VARARGS, "attention_gref_tile_done(group): the tile's end."},
    {"attention_gref_block", py_attention_gref_block, METH_VARARGS,
     "attention_gref_block(call, key): a key block's grad_key elements or a value block's grad_value elements, as a capsule."},
    {"attention_gref_block_finish", py_attention_gref_block_finish, METH_VARARGS,
     "attention_gref_block_finish(block, call, key, j0, j1): keys j0 to j1's elements after the block's last unit: (encodings, entry flags, entry "
     "midpoints, statuses)."},
    {"attention_gtol_group", py_attention_gtol_group, METH_VARARGS,
     "attention_gtol_group(call, kr0, vr0, kblock, vblock, cap): a key and value unit's tile, adding to the two blocks, as a capsule."},
    {"attention_gtol_tile", py_attention_gtol_tile, METH_VARARGS, "attention_gtol_tile(group, rows): the group's next tile's rows."},
    {"attention_gtol_tile_rows", py_attention_gtol_tile_rows, METH_VARARGS,
     "attention_gtol_tile_rows(group, call, r0, r1): the tile's rows' P' and dS'; how many of them took P' from the closed form."},
    {"attention_gtol_tile_keys", py_attention_gtol_tile_keys, METH_VARARGS,
     "attention_gtol_tile_keys(group, call, j0, j1): the tile's terms into keys j0 to j1's grad_key and grad_value sums."},
    {"attention_gtol_tile_queries", py_attention_gtol_tile_queries, METH_VARARGS,
     "attention_gtol_tile_queries(group, call, r0, r1): grad_query of the tile's rows r0 to r1, finished: (tolerance, low, high, flags) bytes."},
    {"attention_gtol_tile_done", py_attention_gtol_tile_done, METH_VARARGS, "attention_gtol_tile_done(group, call): the tile's rows join the group."},
    {"attention_gtol_tile_need", py_attention_gtol_tile_need, METH_VARARGS,
     "attention_gtol_tile_need(group): None, or the bits the tile's P' and dS' ends need past those the call's sums are sized for."},
    {"attention_gtol_query_slots", py_attention_gtol_query_slots, METH_VARARGS,
     "attention_gtol_query_slots(call, count): slots for count query rows broadcast over several key and value blocks."},
    {"attention_gtol_group_carry", py_attention_gtol_group_carry, METH_VARARGS,
     "attention_gtol_group_carry(group, call, j0, j1): backward_blocks: the block's sums of keys j0 to j1 added to their carried values."},
    {"attention_gtol_group_carried", py_attention_gtol_group_carried, METH_VARARGS, "attention_gtol_group_carried(group): a block carried."},
    {"attention_gtol_group_fold", py_attention_gtol_group_fold, METH_VARARGS,
     "attention_gtol_group_fold(group, call, j0, j1): grouped_heads: the head's sums of keys j0 to j1 rounded and added to the heads' sums."},
    {"attention_gtol_group_folded", py_attention_gtol_group_folded, METH_VARARGS, "attention_gtol_group_folded(group): one more head folded."},
    {"attention_gtol_block_finish", py_attention_gtol_block_finish, METH_VARARGS,
     "attention_gtol_block_finish(block, call, key, j0, j1): keys j0 to j1's elements after the block's last unit: (tolerances, lows, highs, flags)."},
    {"attention_gtol_block", py_attention_gtol_block, METH_VARARGS,
     "attention_gtol_block(call, key, r0): a key block's grad_key sums or a value block's grad_value sums, as a capsule."},
    {"attention_tolerance_build", py_attention_tolerance_build, METH_VARARGS,
     "attention_tolerance_build(settings, normal, f64_layout): the closed form's configuration from the settings, or None where it does not cover them."},
    {"attention_program_build", py_attention_program_build, METH_VARARGS,
     "attention_program_build(settings, sign, f64_layout): the step-by-step program's configuration from the settings."},
    {"attention_program", py_attention_program, METH_VARARGS,
     "attention_program(q, k, v, config, E, rows, kr0, vr0, S, Ev, causal, mask, mask_layout, layout, rnd, ovf, lse_layout, lrnd, lovf, refs, "
     "lse_refs, rq, rk, vv, vr, ve, vunb, mrad, tables, u, sigma): the step-by-step program's bounds for rows as attention_tolerance's, the same "
     "tuple. With inputs that are earlier results: Q's and K's radii as operands, V's values and radii as 128-bit integers at 2**ve with their "
     "no-bound flags, the float mask's radii as float64 (each None where exact). tables and u: Lemma Dt's tables and their unit (None and 0 "
     "without them); sigma: the scale as (numerator, denominator), or None for 1/sqrt(E)."},
    {"attention_normal", py_attention_normal, METH_VARARGS,
     "attention_normal(q, k, v, compute_layout, flush, sigma, E, rows, kr0, vr0, S, Ev, causal, mask, mask_layout, layout, rnd, ovf, lse_layout, lrnd, "
     "lovf): the normal answer for rows as attention_reference's: (the outputs' encodings, logsumexp's); sigma (num, den), or None for 1/sqrt(E)."},
    {"attention_tables", py_attention_tables, METH_VARARGS,
     "attention_tables(q, k, v, sigma, E, mask, mask_layout): Lemma Dt's weight tables for the call's operands and float mask (mask_layout "
     "None for none or a bool mask; v None where the caller reads V otherwise), as (capsule, u, digits), or None when the kernel does not "
     "take them (a flagged value, or distances wider than its words)."},
    {"attention_reference", py_attention_reference, METH_VARARGS,
     "attention_reference(q, k, v, tables, sigma, E, u, rows, kr0, vr0, S, Ev, causal, mask, mask_layout, layout, rnd, ovf, lse_layout, lrnd, lovf, p, cap): "
     "for rows of (query row, query index, mask offset, mask step), their outputs and logsumexp, refined from p bits up to cap; status 1 for a part "
     "still undecided at the cap."},
    {"rnd", py_rnd, METH_VARARGS, "rnd(x, p, up): the dyadic x rounded to at most p bits."},
    {"expm1_end", py_expm1_end, METH_VARARGS, "expm1_end(x, p, up): e**x - 1 for the dyadic x >= 0, rounded down or up at p bits (attention_tol.c)."},
    {"add", py_add, METH_VARARGS, "add(x, y, p, up): x + y, rounded."},
    {"mul", py_mul, METH_VARARGS, "mul(x, y, p, up): x * y, rounded."},
    {"div", py_div, METH_VARARGS, "div(x, y, p, up): x / y, rounded."},
    {"sqrt", py_sqrt, METH_VARARGS, "sqrt(x, p, up): the square root of x, rounded."},
    {"ln2", py_ln2, METH_VARARGS, "ln2(p): (lo, hi) enclosing log(2), at most p bits each."},
    {"exp", py_exp, METH_VARARGS, "exp(x, p): (lo, hi, n) with exp(x) in [lo * 2**n, hi * 2**n]."},
    {"operand_scan", py_operand_scan, METH_VARARGS, "operand_scan(data, big_endian, layout, start, rows, cols, row_step, col_step, inner, outer_step, terms, wide): (top, low, any, nonfinite, main_bits) over an operand's values, without reading it."},
    {"exp_near_one", py_exp_near_one, METH_VARARGS, "exp_near_one(x, p): (lo, hi), exp(x) rounded down and up to p bits for |x| < 2**-4 (Lemma W at three words), or None."},
    {"expm1_bounds", py_expm1_bounds, METH_VARARGS, "expm1_bounds(x, p): (lo, hi) enclosing exp(x) - 1 for a dyadic x != 0 (Lemma J)."},
    {"log", py_log, METH_VARARGS, "log(m, e, p): (lo, hi) enclosing log(m * 2**e), for m > 0."},
    {"pi", py_pi, METH_VARARGS, "pi(p): (lo, hi) enclosing pi, at most p bits each."},
    {"cos_sin", py_cos_sin, METH_VARARGS, "cos_sin(x, p): ((lo, hi), (lo, hi)) enclosing cos(x) and sin(x), at most p bits each."},
    {"atan2", py_atan2, METH_VARARGS, "atan2(b, a, p), or atan2(a_lo, a_hi, b_lo, b_hi, p) over a box: (lo, hi), at most p bits each."},
    {"cos_sin_range", py_cos_sin_range, METH_VARARGS,
     "cos_sin_range(lo, hi, p): ((lo, hi), (lo, hi)) enclosing cos and sin over [lo, hi], at most p bits each."},
    {"float_layout", py_float_layout, METH_VARARGS,
     "float_layout(exp_bits, man_bits, special, bias): (bias, itemsize, emin, emax, sign_bit), or 'bits', 'bytes', 'size' or 'range' for an "
     "invalid definition."},
    {"float_decode", py_float_decode, METH_VARARGS, "float_decode(layout, bits): (kind, negative, significand, exponent)."},
    {"float_encode", py_float_encode, METH_VARARGS,
     "float_encode(layout, kind, negative, m, e, rounding, overflow): the encoding of a value, finite ones (-1)**negative * m * 2**e."},
    {"float_encode_ratio", py_float_encode_ratio, METH_VARARGS,
     "float_encode_ratio(layout, negative, a, b, rounding, overflow): the encoding of (-1)**negative * a / b."},
    {"float_special", py_float_special, METH_VARARGS, "float_special(layout, which, negative): a zero, infinity, NaN or largest finite encoding."},
    {"float_narrow", py_float_narrow, METH_VARARGS,
     "float_narrow(data, big_endian, wide, narrow, rounding, overflow): wide-format elements rounded to the narrow format, little-endian."},
    {"int_range", py_int_range, METH_VARARGS, "int_range(itemsize, signed): (min, max), or 'size' for an itemsize over 8."},
    {"int_decode", py_int_decode, METH_VARARGS, "int_decode(bits, itemsize, signed): the integer of an encoding."},
    {"int_encode", py_int_encode, METH_VARARGS, "int_encode(n, itemsize, signed, overflow): the encoding of n, or None when out of range with 'error'."},
    {"growth_terms", py_growth_terms, METH_VARARGS,
     "growth_terms(layout, rounding, depth, roundings, w, flush): Lemma 2's (gamma, constant, largest), or None when D u >= 1."},
    {"radius_packed", py_radius_packed, METH_VARARGS,
     "radius_packed(layout, values, big, f64_layout, radii, big, count, emin, e0, lo, hi): a call packing an earlier result's values and radii "
     "lo to hi - 1 as 128-bit integers at the exponent of all count of them (e0, or None for its first pass) for the attention kernels, in tiles "
     "(radius_packed_next, radius_packed_tile, radius_packed_result)."},
    {"radius_packed_next", py_radius_packed_next, METH_VARARGS, "radius_packed_next(call): the tiles of the next pass, 0 when done."},
    {"radius_packed_tile", py_radius_packed_tile, METH_VARARGS, "radius_packed_tile(call, t): runs tile t of the current pass."},
    {"radius_packed_result", py_radius_packed_result, METH_VARARGS, "radius_packed_result(call): (values, radii, e0, unbounded)."},
    {"radius_parts", py_radius_parts, METH_VARARGS,
     "radius_parts(layout, values, big, f64_layout, radii, big, start, count, emin, exact_emin=None): earlier results' radii as float64 bytes, "
     "rounded up, widened for a flush below the values' read threshold under a compute format with that emin; with exact_emin an exact part "
     "from 2**exact_emin up to that threshold gets its magnitude."},
    {"conversion_gaps", py_conversion_gaps, METH_VARARGS,
     "conversion_gaps(data, big_endian, int_layout, layout, through_layout, f64_layout): integers' gaps to their conversions to layout's float "
     "format, directly and through through_layout's (None: directly only), as (radii, flags): the larger gap as a float64 rounded up, and the "
     "infinity flags of conversions past the format's range; None when every gap and flag is 0."},
    {"flush_emin", py_flush_emin, METH_VARARGS, "flush_emin(layout, compute_emin): the exponent of a format's flush threshold."},
    {"flush_parts", py_flush_parts, METH_VARARGS, "flush_parts(data, big_endian, layout, emin): parts below 2**emin as zeros of their sign."},
    {"marks", py_marks, METH_VARARGS, "marks(layout, f64_layout, values, big, low, big, tolerance, big, flags, components, k0=0, k1=all): Bounds.marks of parts [k0, k1), "
     "a byte each."},
    {"covers", py_covers, METH_VARARGS, "covers(layout, f64_layout, output, big, low, big, high, big, flags, components, k0=0, k1=all): Bounds.covers of parts [k0, k1), "
     "a byte each."},
    {"recode", py_recode, METH_VARARGS,
     "recode(data, big_endian, from_layout, to_layout): each part re-encoded in to_layout's format, little-endian: rounded to nearest even "
     "with IEEE overflow for a float format, wrapped for an integer one (exact where the format holds the value)."},
    {"scalars", py_scalars, METH_VARARGS,
     "scalars(data, big_endian, layout, components): the elements as a list of Python scalars, bools for layout None and complex numbers for "
     "components 2, as each format's to_scalar gives them (NaN the quiet NaN with its sign); NotImplemented for a float format where a C "
     "double is not binary64."},
    {"nonzero", py_nonzero, METH_VARARGS,
     "nonzero(data, big_endian, layout, components, every): whether every element (every) or some element is nonzero by its encoding, NaN "
     "included; a complex element where either part is."},
    {"holds", py_holds, METH_VARARGS, "holds(f_layout, g_layout): whether format f represents every value of format g, both integer or both float."},
    {"binary_holding", py_binary_holding, METH_VARARGS, "binary_holding(bits, low, high): (exponent_bits, mantissa_bits) of a format for exact scalars."},
    {"widest", py_widest, METH_VARARGS,
     "widest(layout, center, big_endian, f64_layout, found, components, k0=0, k1=all, hold=False, meet=False): any_of's (tolerance, low, high, "
     "flags) bytes for parts [k0, k1) from each result's (tolerance, big, low, big, high, big, flags); with hold each range also holds a finite "
     "center; with meet, the results' meet in place of their join."},
    {"final_bounds", py_final_bounds, METH_VARARGS,
     "final_bounds(layout, f64_layout, rounding, overflow, flush, compute_emin, lo, hi, reference, w, possible): Lemma 3's (tolerance, low, high, "
     "flags), with flush a zero where a value is below the output's flush threshold."},
    {"int_bounds", py_int_bounds, METH_VARARGS,
     "int_bounds(itemsize, signed, overflow, f64_layout, lo, hi, reference): an integer output's (tolerance, low, high) for exact values in [lo, hi]."},
    {"lemma1_ends", py_lemma1_ends, METH_VARARGS, "lemma1_ends(round item, flush, lo, hi, w): Lemma 1 on [lo, hi], or None (for the tests)."},
    {"accumulation_error", py_accumulation_error, METH_VARARGS,
     "accumulation_error(accumulation item, n, mass, w, flush): an accumulation's error bound, or None (for the tests)."},
    {"ivl_op", py_ivl_op, METH_VARARGS, "ivl_op(op, a, b, p): an interval operation's result (for the tests)."},
    {"attention_carry", py_attention_carry, METH_VARARGS,
     "attention_carry(round, accumulation, scale, flush, w, blocks): Lemma C's enclosure of carried blocks, or None (for the tests)."},
    {"matrix_exp_new", py_matrix_exp_new, METH_VARARGS,
     "matrix_exp_new(data, layout, big_endian, count, n, parts, L, box): a batch of interval matrix exponentials, each nonzero "
     "entry part widened by box (or None) (for the tests)."},
    {"matrix_exp_rational", py_matrix_exp_rational, METH_VARARGS,
     "matrix_exp_rational(data, layout, big_endian, n, parts, wanted): each wanted entry's exact value (num, den), or None."},
    {"quotient_reference", py_quotient_reference, METH_VARARGS, "elements of a quotient's reference: (encodings, entry flags, entry midpoints)"},
    {"quotient_bounds", py_quotient_bounds, METH_VARARGS, "elements of a quotient's bounds: (tolerances, lows, highs, flags)"},
    {"image_reference", py_image_reference, METH_VARARGS, "an exact-value operation's reference (or normal answer) over a range of elements"},
    {"image_bounds", py_image_bounds, METH_VARARGS, "an exact-value operation's bounds over a range of elements: (tolerances, lows, highs, flags)"},
    {"image_grad_reference", py_image_grad_reference, METH_VARARGS, "an exact-value operation's gradient reference (or normal answer)"},
    {"image_grad_bounds", py_image_grad_bounds, METH_VARARGS, "an exact-value operation's gradient bounds: (tolerances, lows, highs, flags, masks)"},
    {"image_quotient_grad_sum", py_image_quotient_grad_sum, METH_VARARGS, "the remainders' gradient in b summed over its copies"},
    {"image_reduce_reference", py_image_reduce_reference, METH_VARARGS, "a reduction's or scan's reference (or normal answer)"},
    {"image_reduce_bounds", py_image_reduce_bounds, METH_VARARGS, "a reduction's or scan's bounds: (tolerances, lows, highs, flags)"},
    {"image_receivers", py_image_receivers, METH_VARARGS, "a reduction's gradient receivers: (ref, may, ties)"},
    {"image_round_decimals", py_image_round_decimals, METH_VARARGS, "round with decimals: its reference, normal answers, or bounds"},
    {"image_receiver_pairs", py_image_receiver_pairs, METH_VARARGS, "a reduction's or scan's gradient receivers as pairs: (outs, ats, kinds, mays, ties)"},
    {"image_pair_groups", py_image_pair_groups, METH_VARARGS, "the receivers' pairs grouped by element: (order, places, hist)"},
    {"image_windows", py_image_windows, METH_VARARGS, "the positions of a pool's windows"},
    {"quotient_normal", py_quotient_normal, METH_VARARGS, "elements of a quotient's normal answer, as bytes"},
    {"running_reference", py_running_reference, METH_VARARGS, "every prefix sum of a range of rows, exact and rounded once"},
    {"running_bounds", py_running_bounds, METH_VARARGS, "the bounds of every prefix sum of a range of rows"},
    {"running_normal", py_running_normal, METH_VARARGS, "the normal answer of every prefix sum of a range of rows"},
    {"var_reference", py_var_reference, METH_VARARGS, "the exact variance of a range of outputs, rounded once"},
    {"welford_normal", py_welford_normal, METH_VARARGS, "layer_norm's normal answer for the mean or the variance of a range of rows"},
    {"welford_variants", py_welford_variants, METH_VARARGS, "PyTorch's CPU moments kernel's means and variances of a range of rows, per build variant"},
    {"var_welford", py_var_welford, METH_VARARGS, "var_welford's bounds of a range of outputs"},
    {"var_backward_reference", py_var_backward_reference, METH_VARARGS, "the reference of var's gradient for a range of outputs' rows"},
    {"complex_root_reference", py_complex_root_reference, METH_VARARGS, "root_reference for complex arrays: two parts per element."},
    {"complex_root_bounds", py_complex_root_bounds, METH_VARARGS, "the bounds of a complex square root or reciprocal square root"},
    {"complex_root_normal", py_complex_root_normal, METH_VARARGS, "the normal answer of a complex square root or reciprocal square root"},
    {"complex_function_bounds", py_complex_function_bounds, METH_VARARGS, "elements of a complex elementary function's bounds"},
    {"complex_pow_zero_bounds", py_complex_pow_zero_bounds, METH_VARARGS, "complex pow's bounds at base boxes that hold 0"},
    {"complex_function_gradient_reference", py_complex_function_gradient_reference, METH_VARARGS,
     "elements of a complex elementary function's gradient's reference"},
    {"complex_function_reference", py_complex_function_reference, METH_VARARGS, "elements of a complex elementary function's reference"},
    {"complex_pow_reference", py_complex_pow_reference, METH_VARARGS, "elements of complex pow's reference"},
    {"pow_mask", py_pow_mask, METH_VARARGS, "pow's special points, a byte per element"},
    {"select_elements", py_select_elements, METH_VARARGS, "elements of one array or another, by a mask"},
    {"above_mask", py_above_mask, METH_VARARGS, "softplus's threshold branch per element, from z's bounds"},
    {"infinite_split", py_infinite_split, METH_VARARGS, "how an intermediate may be infinite per element, from its bounds"},
    {"ranges_meet", py_ranges_meet, METH_VARARGS, "per element the range and flags two bounds both allow"},
    {"box_ends", py_box_ends, METH_VARARGS, "per element the least and greatest value of a format within a radius of a value"},
    {"held_centers", py_held_centers, METH_VARARGS, "per element a range's stored midpoint, rounded toward its end of larger magnitude"},
    {"product_ends", py_product_ends, METH_VARARGS, "per element the outputs' ends and flags of an exact product rounded to nearest"},
    {"fma_ends", py_fma_ends, METH_VARARGS, "per element the outputs' ends and flags of a b + c (or c - a b) of exact operands"},
    {"onednn_gelu", py_onednn_gelu, METH_VARARGS, "oneDNN's gelu kernels per element in float32: the ends of their results"},
    {"complex_function_normal", py_complex_function_normal, METH_VARARGS, "elements of a complex elementary function's normal answer"},
    {"function_reference", py_function_reference, METH_VARARGS, "elements of an elementary function's reference, or of its gradient's"},
    {"function_bounds", py_function_bounds, METH_VARARGS, "elements of an elementary function's bounds"},
    {"function_gradient_bounds", py_function_gradient_bounds, METH_VARARGS, "the bounds of erf's or erfc's default gradient"},
    {"erf_polynomial_bounds", py_erf_polynomial_bounds, METH_VARARGS, "the bounds of erf's polynomial method"},
    {"erfcx_squared_bounds", py_erfcx_squared_bounds, METH_VARARGS, "the bounds of erfcx's squared method"},
    {"function_gradient_normal", py_function_gradient_normal, METH_VARARGS, "the normal answer of erf's or erfc's default gradient"},
    {"activation_bounds", py_activation_bounds, METH_VARARGS, "the bounds of a composition's default model or its default gradient"},
    {"activation_normal", py_activation_normal, METH_VARARGS, "the normal answer of a composition's default model or its default gradient"},
    {"function_normal", py_function_normal, METH_VARARGS, "elements of an elementary function's normal answer"},
    {"binary_reference", py_binary_reference, METH_VARARGS, "elements of a two-operand function's reference, or of its gradient's"},
    {"binary_bounds", py_binary_bounds, METH_VARARGS, "elements of a two-operand function's bounds"},
    {"binary_normal", py_binary_normal, METH_VARARGS, "elements of a two-operand function's normal answer"},
    {"xlogy_bounds", py_xlogy_bounds, METH_VARARGS, "elements of xlogy's or xlog1py's bounds, or of a gradient's"},
    {"xlogy_normal", py_xlogy_normal, METH_VARARGS, "elements of xlogy's or xlog1py's normal answer, or of a gradient's"},
    {"binary_gradient_bounds", py_binary_gradient_bounds, METH_VARARGS, "the bounds of a two-operand function's default gradient"},
    {"binary_gradient_normal", py_binary_gradient_normal, METH_VARARGS, "the normal answer of a two-operand function's default gradient"},
    {"complex_logsumexp_reference", py_complex_logsumexp_reference, METH_VARARGS, "rows of a complex logsumexp's reference"},
    {"complex_logsumexp_normal", py_complex_logsumexp_normal, METH_VARARGS, "rows of a complex logsumexp's normal answer"},
    {"complex_logsumexp_gradient_reference", py_complex_logsumexp_gradient_reference, METH_VARARGS, "rows of a complex logsumexp's gradient's reference"},
    {"complex_logsumexp_bounds", py_complex_logsumexp_bounds, METH_VARARGS, "rows of a complex logsumexp's bounds"},
    {"norm_reference", py_norm_reference, METH_VARARGS, "rows of a normalization's reference"},
    {"norm_running_reference", py_norm_running_reference, METH_VARARGS, "batch_norm's new running statistics' reference"},
    {"norm_gradient_reference", py_norm_gradient_reference, METH_VARARGS, "a normalization's gradients' reference"},
    {"norm_rows", py_norm_rows, METH_VARARGS, "the rows' sums a normalization's per-column weight gradients share, as a capsule"},
    {"norm_rows_fill", py_norm_rows_fill, METH_VARARGS, "rows of a norm_rows capsule"},
    {"softmax_backward_normal", py_softmax_backward_normal, METH_VARARGS, "rows of the normal answer of logsumexp's, softmax's or log_softmax's backward"},
    {"softmax_backward_bounds", py_softmax_backward_bounds, METH_VARARGS, "rows of the bounds of logsumexp's, softmax's or log_softmax's backward"},
    {"softmax_reference", py_softmax_reference, METH_VARARGS, "rows of softmax's or log_softmax's reference, or of a gradient's"},
    {"loss_weight_sum", py_loss_weight_sum, METH_VARARGS, "the weights' exact sum (the losses)"},
    {"loss_quotient", py_loss_quotient, METH_VARARGS, "quotients of two exact sums, rounded once (the losses)"},
    {"ce_partial", py_ce_partial, METH_VARARGS, "cross_entropy's partial sums of rows at a precision"},
    {"ce_finish", py_ce_finish, METH_VARARGS, "cross_entropy's sum or mean from its parts' sums"},
    {"ce_rows_reference", py_ce_rows_reference, METH_VARARGS, "rows of cross_entropy's reference under reduction none"},
    {"ce_grad_reference", py_ce_grad_reference, METH_VARARGS, "rows of cross_entropy's gradient's reference"},
    {"loss_scaled_reference", py_loss_scaled_reference, METH_VARARGS, "cross_entropy's scalar step's reference"},
    {"loss_scaled_normal", py_loss_scaled_normal, METH_VARARGS, "cross_entropy's scalar step's normal answer"},
    {"bag_mean_reference", py_bag_mean_reference, METH_VARARGS, "embedding_bag's mean backward reference past int64"},
    {"loss_scaled_bounds", py_loss_scaled_bounds, METH_VARARGS, "cross_entropy's scalar step's bounds"},
    {"softmax_bounds", py_softmax_bounds, METH_VARARGS, "rows of the bounds of logsumexp, softmax or log_softmax"},
    {"softmax_normal", py_softmax_normal, METH_VARARGS, "rows of the normal answer of logsumexp, softmax or log_softmax"},
    {"root_reference", py_root_reference, METH_VARARGS, "elements of a square root's reference, or of its backward's"},
    {"root_bounds", py_root_bounds, METH_VARARGS, "elements of a square root's bounds, or of its backward's"},
    {"estimate_bounds", py_estimate_bounds, METH_VARARGS, "elements of the bounds of the vector path of Linux ARM's bfloat16 reciprocal or rsqrt"},
    {"estimate_values", py_estimate_values, METH_VARARGS, "elements of the values of the vector path of Linux ARM's bfloat16 reciprocal or rsqrt"},
    {"root_normal", py_root_normal, METH_VARARGS, "elements of a square root's normal answer, or of its backward's"},
    {"quotient_backward_reference", py_quotient_backward_reference, METH_VARARGS,
     "elements of a quotient's gradient reference: (encodings, entry flags, entry midpoints)"},
    {"logaddexp_backward_reference", py_logaddexp_backward_reference, METH_VARARGS,
     "elements of logaddexp's or logaddexp2's gradient's reference, each the exact sum over its broadcast copies"},
    {"hypot_backward_reference", py_hypot_backward_reference, METH_VARARGS,
     "elements of hypot's gradient reference: (encodings, entry flags, entry midpoints)"},
    {"xlogy_backward_reference", py_xlogy_backward_reference, METH_VARARGS,
     "elements of xlogy's or xlog1py's grad_x reference: (encodings, entry flags, entry midpoints)"},
    {"fft_reference", py_fft_reference, METH_VARARGS, "blocks of a transform's reference: (encodings, entry flags, entry midpoints, status)"},
    {"fft_tolerance", py_fft_tolerance, METH_VARARGS, "blocks of a transform's tolerance: (tolerances, lows, highs, flags)"},
    {"fft_tolerance_sums", py_fft_tolerance_sums, METH_VARARGS, "a block's input sums for its tolerance, over a share of its ranges"},
    {"fft_error_model", py_fft_error_model, METH_VARARGS, "a named algorithm's error model: (relative, absolute)"},
    {"cos_sin_turn", py_cos_sin_turn, METH_VARARGS, "enclosures of cos and sin of 2 pi k / N (for the tests)"},
    {"fft_layout", py_fft_layout, METH_VARARGS, "block-by-block transform outputs into the output array's layout"},
    {"fft_staged", py_fft_staged, METH_VARARGS, "one large block's reference, read and started, as stages run in tiles"},
    {"fft_staged_next", py_fft_staged_next, METH_VARARGS, "the next stage's tile count, 0 when done, -1 for too few primes"},
    {"fft_staged_tile", py_fft_staged_tile, METH_VARARGS, "runs one tile of the current stage"},
    {"fft_staged_result", py_fft_staged_result, METH_VARARGS, "the block's kept outputs: (encodings, entry flags, entry midpoints)"},
    {"fft_radix_defaults", py_fft_radix_defaults, METH_VARARGS, "a butterflies table's (D, C, mass) for one radix"},
    {"triangular_check", py_triangular_check, METH_VARARGS, "solve_triangular's residual check: a capsule of column tiles"},
    {"triangular_check_tile", py_triangular_check_tile, METH_VARARGS, "runs one column of the triangular check"},
    {"triangular_check_result", py_triangular_check_result, METH_VARARGS, "the triangular check's statuses"},
    {"triangular_bounds", py_triangular_bounds, METH_VARARGS, "solve_triangular's forward bound: a capsule of column tiles"},
    {"triangular_bounds_tile", py_triangular_bounds_tile, METH_VARARGS, "runs one column of the triangular forward bound"},
    {"triangular_bounds_result", py_triangular_bounds_result, METH_VARARGS, "the triangular forward bound's tolerance, range and flags"},
    {"triangular_emulate", py_triangular_emulate, METH_VARARGS, "one substitution sequence emulated: a capsule of column tiles"},
    {"triangular_emulate_tile", py_triangular_emulate_tile, METH_VARARGS, "runs one column of the emulated substitution"},
    {"triangular_emulate_result", py_triangular_emulate_result, METH_VARARGS, "the emulated substitution's encodings"},
    {"triangular_backward_reference", py_triangular_backward_reference, METH_VARARGS, "solve_triangular's backward reference: batch tiles"},
    {"triangular_backward_reference_tile", py_triangular_backward_reference_tile, METH_VARARGS, "runs one batch of the backward reference"},
    {"triangular_backward_reference_result", py_triangular_backward_reference_result, METH_VARARGS, "the backward reference's encodings and entries"},
    {"triangular_grad_a_check", py_triangular_grad_a_check, METH_VARARGS, "grad_A's product check: a capsule of row tiles"},
    {"triangular_grad_a_check_tile", py_triangular_grad_a_check_tile, METH_VARARGS, "runs one row of grad_A's check"},
    {"triangular_grad_a_check_result", py_triangular_grad_a_check_result, METH_VARARGS, "grad_A's check statuses"},
    {"triangular_grad_a_bounds", py_triangular_grad_a_bounds, METH_VARARGS, "grad_A's forward bound"},
    {"cholesky_reference", py_cholesky_reference, METH_VARARGS, "cholesky's reference: a capsule of batch tiles"},
    {"cholesky_reference_tile", py_cholesky_reference_tile, METH_VARARGS, "runs one batch of the cholesky reference"},
    {"cholesky_backward_reference", py_cholesky_backward_reference, METH_VARARGS, "cholesky's backward reference, a capsule of batch tiles"},
    {"cholesky_backward_reference_tile", py_cholesky_backward_reference_tile, METH_VARARGS, "one batch of the backward reference"},
    {"cholesky_backward_reference_result", py_cholesky_backward_reference_result, METH_VARARGS, "the backward reference's encodings, entries and statuses"},
    {"cholesky_grad_check", py_cholesky_grad_check, METH_VARARGS, "cholesky's backward check, a capsule of batch tiles"},
    {"cholesky_grad_check_tile", py_cholesky_grad_check_tile, METH_VARARGS, "one batch of the backward check"},
    {"cholesky_grad_check_result", py_cholesky_grad_check_result, METH_VARARGS, "the backward check's statuses"},
    {"cholesky_grad_bounds", py_cholesky_grad_bounds, METH_VARARGS, "cholesky's backward forward bound, a capsule of batch tiles"},
    {"cholesky_grad_bounds_tile", py_cholesky_grad_bounds_tile, METH_VARARGS, "one batch of the backward's bound"},
    {"cholesky_grad_bounds_result", py_cholesky_grad_bounds_result, METH_VARARGS, "the backward bound's arrays"},
    {"cholesky_reference_result", py_cholesky_reference_result, METH_VARARGS, "the cholesky reference's encodings, entries and statuses"},
    {"exact_conjugated", py_exact_conjugated, METH_VARARGS, "complex exact entries conjugated"},
    {"cholesky_check", py_cholesky_check, METH_VARARGS, "cholesky's residual check"},
    {"cholesky_check_tile", py_cholesky_check_tile, METH_VARARGS, "one row of the check"},
    {"cholesky_check_result", py_cholesky_check_result, METH_VARARGS, "the check's statuses"},
    {"cholesky_bounds", py_cholesky_bounds, METH_VARARGS, "cholesky's forward bound"},
    {"cholesky_bounds_tile", py_cholesky_bounds_tile, METH_VARARGS, "one batch of the bound"},
    {"cholesky_bounds_result", py_cholesky_bounds_result, METH_VARARGS, "the bound's arrays"},
    {"cholesky_emulate", py_cholesky_emulate, METH_VARARGS, "one Cholesky sequence emulated"},
    {"cholesky_emulate_tile", py_cholesky_emulate_tile, METH_VARARGS, "one batch of the emulation"},
    {"cholesky_emulate_result", py_cholesky_emulate_result, METH_VARARGS, "the emulation's encodings"},
    {"triangular_bounds_z", py_triangular_bounds_z, METH_VARARGS, "a matrix's Z as the forward bound computed it"},
    {"triangular_bounds_sources", py_triangular_bounds_sources, METH_VARARGS, "each copy's holder of its A's Z"},
    {"triangular_reference_sources", py_triangular_reference_sources, METH_VARARGS, "each copy's holder of its A's Z"},
    {"triangular_bounds_matrix", py_triangular_bounds_matrix, METH_VARARGS, "a matrix's Z for the triangular forward bound"},
    {"triangular_bounds_set_z", py_triangular_bounds_set_z, METH_VARARGS, "a matrix's Z given by the reference"},
    {"triangular_reference_z", py_triangular_reference_z, METH_VARARGS, "the reference's Z for a matrix, or None"},
    {"block_positions", py_block_positions, METH_VARARGS, "start + e for each start and e below span"},
    {"grouped_columns", py_grouped_columns, METH_VARARGS, "the copies' slots of their columns side by side"},
    {"padic_solve", py_padic_solve, METH_VARARGS, "the exact solution of an int64 system, verified (Dixon)"},
    {"triangular_backward_sum", py_triangular_backward_sum, METH_VARARGS, "grad_B summed over B's copies from the kept solves"},
    {"triangular_backward_sum_tile", py_triangular_backward_sum_tile, METH_VARARGS, "one (B index, column) of the sum"},
    {"triangular_backward_sum_result", py_triangular_backward_sum_result, METH_VARARGS, "the sum's encodings, entry flags and midpoints"},
    {"triangular_sum_bounds", py_triangular_sum_bounds, METH_VARARGS, "the forward bound of grad_B summed over copies, a range of elements"},
    {"triangular_reference", py_triangular_reference, METH_VARARGS, "solve_triangular's reference: a capsule of phases of tiles"},
    {"triangular_reference_next", py_triangular_reference_next, METH_VARARGS, "the reference's next phase: its tile count"},
    {"triangular_reference_tile", py_triangular_reference_tile, METH_VARARGS, "runs one tile of the triangular reference's current phase"},
    {"triangular_reference_result", py_triangular_reference_result, METH_VARARGS, "the triangular reference's encodings, flags and midpoints"},
    {"matrix_exp_reference", py_matrix_exp_reference, METH_VARARGS,
     "matrix_exp_reference(a, layout, big_endian, count, n, parts, e, e_big_endian, out_layout, rounding, overflow, start, cap): matrix_exp's "
     "reference."},
    {"matrix_exp_reference_next", py_matrix_exp_reference_next, METH_VARARGS, "matrix_exp_reference_next(reference): the next phase's tiles, 0 when done."},
    {"matrix_exp_reference_tile", py_matrix_exp_reference_tile, METH_VARARGS, "matrix_exp_reference_tile(reference, t): runs tile t."},
    {"matrix_exp_reference_result", py_matrix_exp_reference_result, METH_VARARGS,
     "matrix_exp_reference_result(reference): (encodings, entry flags, entry midpoints, statuses) as bytes."},
    {"matrix_exp_tolerance", py_matrix_exp_tolerance, METH_VARARGS,
     "matrix_exp_tolerance(a, layout, big_endian, count, n, parts, e, e_big_endian, ra, ra_big, re, re_big, f64_layout, compute_layout, flush, "
     "allowance, out_layout, rounding, overflow, refs): matrix_exp's tolerance."},
    {"matrix_exp_tolerance_next", py_matrix_exp_tolerance_next, METH_VARARGS, "matrix_exp_tolerance_next(tolerance): the next phase's tiles, 0 when done."},
    {"matrix_exp_tolerance_tile", py_matrix_exp_tolerance_tile, METH_VARARGS, "matrix_exp_tolerance_tile(tolerance, t): runs tile t."},
    {"matrix_exp_tolerance_result", py_matrix_exp_tolerance_result, METH_VARARGS,
     "matrix_exp_tolerance_result(tolerance): (tolerances, lows, highs, flags) as bytes."},
    {"matrix_exp_next", py_matrix_exp_next, METH_VARARGS, "matrix_exp_next(batch): the tiles of the next phase, 0 when done."},
    {"matrix_exp_tile", py_matrix_exp_tile, METH_VARARGS, "matrix_exp_tile(batch, t): runs tile t of the current phase."},
    {"matrix_exp_ends", py_matrix_exp_ends, METH_VARARGS, "matrix_exp_ends(batch, m, part, i, j): an entry's ends, or None."},
    {"operand", py_operand, METH_VARARGS,
     "operand(data, big_endian, layout, start, rows, cols, row_step, col_step, inner, outer_step, terms, wide[, given]): the read kernel's "
     "operand for products of terms terms, rows in groups of inner each outer_step elements on, with the wide main range (two-word slots), "
     "as a capsule; given, a larger operand's (top, flagged) from operand_scan, reads this part as in the whole."},
    {"operand_rows_top", py_operand_rows_top, METH_VARARGS, "operand_rows_top(data, big_endian, layout, start, cols, row_step, col_step, inner, outer_step, r0, r1): rows r0..r1's (any, top bit)."},
    {"operand_new", py_operand_new, METH_VARARGS, "operand_new(layout, rows, cols, terms, wide, any, top): an operand to fill (operand_fill)."},
    {"operand_fill", py_operand_fill, METH_VARARGS, "operand_fill(x, data, big_endian, layout, start, row_step, col_step, inner, outer_step, r0, r1): rows r0..r1 read into x; (width, flagged)."},
    {"operand_done", py_operand_done, METH_VARARGS, "operand_done(x, width, flagged, given_flags): the filled operand's totals."},
    {"mma_terms", py_mma_terms, METH_VARARGS,
     "mma_terms(products, fraction_bits, exponent_floor, split, reduction_layout, slack, K, extra, steps, w, alpha=None): Lemma T's (G, H); steps "
     "-1 for the method's count; with alpha, H times max(1, |alpha|) (gemm's alpha P)."},
    {"order_depth", py_order_depth, METH_VARARGS, "order_depth(kind, k, b): the most additions on a term's path in a named order (1 sequential, 2 pairwise, 3 blocked)."},
    {"scan_flagged", py_scan_flagged, METH_VARARGS, "scan_flagged(top, low, any, nonfinite, main_bits): whether a read at main_bits flags a slot."},
    {"operand_parts", py_operand_parts, METH_VARARGS,
     "operand_parts(b, coefficients): a complex B's transposed operand (rows 2 j and 2 j + 1 the parts of column j) as the real operands "
     "of its output's real and imaginary parts."},
    {"interleave", py_interleave, METH_VARARGS, "interleave(x, y, width): the width-byte elements of x and y in turn."},
    {"pair_flags", py_pair_flags, METH_VARARGS, "pair_flags(real, imaginary): a complex output's flags from its parts'."},
    {"take_records", py_take_records, METH_VARARGS,
     "take_records(data, width, positions, start, step, count): the width-byte records of data at positions (int64 bytes), "
     "or with positions None at the range start + step * i, i < count."},
    {"take_tiled", py_take_tiled, METH_VARARGS,
     "take_tiled(data, width, positions, stride, repeats): the width-byte records of data at positions[j] + stride * r (int64 "
     "bytes), r < repeats, r-major."},
    {"inverse_positions", py_inverse_positions, METH_VARARGS, "the inverse of a permutation of int64 positions"},
    {"is_permutation", py_is_permutation, METH_VARARGS, "is_permutation(positions): whether the int64 values are 0 .. n - 1, each once."},
    {"strided_positions", py_strided_positions, METH_VARARGS,
     "strided_positions(sizes, strides, start=0): start + sum(i[a] * strides[a]) for each index i of sizes (tuples), row-major, "
     "as int64 bytes."},
    {"gather", py_gather, METH_VARARGS,
     "gather(address, shape, strides, itemsize): the itemsize-byte elements at address, of these sizes and element strides, in row-major order."},
    {"dlpack_open", py_dlpack_open, METH_VARARGS,
     "dlpack_open(capsule): an unused DLPack capsule's tensor, taken: (owner, (major or None, code, bits, lanes, shape, strides or None, "
     "address)); the owner holds it until dlpack_close."},
    {"dlpack_close", py_dlpack_close, METH_VARARGS, "dlpack_close(owner): hand a dlpack_open tensor back to its producer."},
    {"fenv_save", py_fenv_save, METH_NOARGS, "fenv_save(): the calling thread's floating-point environment as bytes, or None."},
    {"fenv_reset", py_fenv_reset, METH_NOARGS, "fenv_reset(): reset the calling thread's floating-point environment to the default; whether it worked."},
    {"fenv_restore", py_fenv_restore, METH_VARARGS, "fenv_restore(saved): set the calling thread's floating-point environment back to fenv_save's."},
    {"product_reference", py_product_reference, METH_VARARGS,
     "product_reference(a, b, a_bases, b_bases, m, n, o0, o1, layout, rounding, overflow, elementwise, epilogue): (encodings, entry flags, "
     "entry midpoints) of output elements o0 to o1, or (None, position, value) for an integer output outside its format with overflow "
     "'error'; epilogue (alpha, beta, c, big_endian, c_layout, c_terms, c_radius, c_marks, f64_layout, part) for gemm, else None."},
    {"product_int_bounds", py_product_int_bounds, METH_VARARGS,
     "product_int_bounds(a, b, a_bases, b_bases, m, n, o0, o1, layout, f64_layout, overflow, references, radii, epilogue): an integer "
     "product's (tolerances, lows, highs, flags) of output elements o0 to o1; epilogue gemm's, as product_reference's, else None."},
    {"product_normal", py_product_normal, METH_VARARGS,
     "product_normal(a, b, a_bases, b_bases, m, n, o0, o1, compute_layout, flush, layout, rounding, overflow, epilogue, exact_terms): the "
     "normal answer's encodings of output elements o0 to o1, with gemm's epilogue (product_reference's) or None; exact_terms as "
     "product_bounds takes it."},
    {"product_run", py_product_run, METH_VARARGS,
     "product_run(a, b, a_bases, b_bases, m, n, o0, o1, acc_layout, acc_rounding, method, block, fma, layout, rounding, overflow): a named "
     "algorithm's output encodings of elements o0 to o1."},
    {"product_bounds", py_product_bounds, METH_VARARGS,
     "product_bounds(a, b, a_bases, b_bases, m, n, o0, o1, compute_layout, flush, normal, exact_terms, layout, f64_layout, rounding, overflow, "
     "references, row_marks, column_marks, w, epilogue, order, mma, few, radii, reach): (tolerances, lows, highs, flags) of output elements o0 "
     "to o1; exact_terms 0 (terms rounded), 1 (values of the compute format) or 2 (exact values it need not hold); order (kind, "
     "block) for a named algorithm (kind 1 sequential, 2 pairwise, 3 blocked, 4 exact accumulation, 5 the 16-slot "
     "algorithm), mma (G, H, reduction_layout[, G', H']) for Lemma T, else None; few for the few-term rule; radii (ra, rb), the operands' "
     "radii read as operands (None where exact), or None; reach, a coefficient product's A marks per slot, or None."},
    {"mma_extent", py_mma_extent, METH_VARARGS,
     "mma_extent(data, big_endian, layout, f64_layout, radii, radii_big_endian): an operand's extent for Lemma T's slack, (may be subnormal, "
     "largest (m, e))."},
    {"mma_slack", py_mma_slack, METH_VARARGS, "mma_slack(emin, sub_x, max_x, sub_y, max_y): Lemma T's sigma (m, e) from two extents."},
    {"read_operand", py_read_operand, METH_VARARGS,
     "read_operand(data, big_endian, layout, rows, cols, row_step, col_step, main_bits): (exponent, width, slots, flagged, summary, "
     "special_rows, flagged_count), the read kernel's operand; above 62 main bits each slot is two little-endian words, low first."},
    {"exact_entry", py_exact_entry, METH_VARARGS, "exact_entry(kind, negative, m, e): (flag, midpoint) of a value."},
    {"ratio_entry", py_ratio_entry, METH_VARARGS, "ratio_entry(negative, num, den): (flag, midpoint) of (-1)**negative * num / den."},
    {"interval_entry", py_interval_entry, METH_VARARGS, "interval_entry(lo, hi): (flag, midpoint) of a value in [lo, hi], or None if too wide."},
    {"entry_read", py_entry_read, METH_VARARGS, "entry_read(flag, midpoint): (kind, negative, m, e, radius_m, radius_e, out_of_range)."},
    {"entry_bounds", py_entry_bounds, METH_VARARGS, "entry_bounds(flag, midpoint): (lo, hi), or None for NaN and infinities."},
    {"round_integer", py_round_integer, METH_VARARGS, "round_integer(num, den, rounding): num / den rounded to an integer, den > 0."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "exactref._c", NULL, -1, methods, NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__c(void) {
    little_obj = PyUnicode_FromString("little");
    word_bits_obj = PyLong_FromLong(64);
    from_bytes_obj = PyObject_GetAttrString((PyObject *)&PyLong_Type, "from_bytes");
    if (!little_obj || !word_bits_obj || !from_bytes_obj) return NULL;
    PyObject *m = PyModule_Create(&module);
    if (!m) return NULL;
    /* the stored range of exact values, an entry's midpoint width and significand bits, the flags of an output's
       non-finite values, and the codes of the functions (FN_*), of the complex models' library functions (L_*), and of the
       exact-value operations and their gradient masks (IM_*, image.c, read by ops/_image.py) */
#define CODE(name) {#name, name}
    static const struct {
        const char *name;
        long long value;
    } constants[] = {
        {"LIMIT", EXACT_LIMIT}, CODE(ENTRY_WIDTH), CODE(ENTRY_BITS), CODE(FLAG_PLUS_INF), CODE(FLAG_MINUS_INF), CODE(FLAG_NAN), CODE(FLAG_ANY),
        CODE(FN_EXP), CODE(FN_LOG), CODE(FN_EXPM1), CODE(FN_LOG1P), CODE(FN_TANH), CODE(FN_SIGMOID), CODE(FN_ERF), CODE(FN_ERFC), CODE(FN_ERFCX),
        CODE(FN_LGAMMA), CODE(FN_DIGAMMA), CODE(FN_SIN), CODE(FN_COS), CODE(FN_COUNT), CODE(FN_PSI_BASE), CODE(FN_PSI_MAX), CODE(FN_EXACT),
        CODE(FN_DTANH), CODE(FN_DSIGMOID), CODE(FN_DERF), CODE(FN_DERFC), CODE(FN_DERFCX), CODE(FN_NSIN), CODE(FN_IGP), CODE(FN_IGQ), CODE(FN_DIGP),
        CODE(FN_DIGQ), CODE(FN_POW), CODE(FN_DPOWX), CODE(FN_DPOWY), CODE(FN_ATAN2), CODE(FN_HYPOT), CODE(FN_LOGADDEXP), CODE(FN_LOGADDEXP2), CODE(FN_DLOGADDEXP), CODE(FN_DLOGADDEXP2), CODE(FN_RATIO), CODE(FN_FAR), CODE(FN_POWER), CODE(FN_GELU), CODE(FN_GELUT),
        CODE(FN_XLOGY), CODE(FN_XLOG1PY),
        CODE(FN_SILU), CODE(FN_SOFTPLUS), CODE(FN_DGELU), CODE(FN_DGELUT), CODE(FN_DSILU), CODE(FN_DSOFTPLUS), CODE(FN_GELUC), CODE(FN_GELUTC),
        CODE(FN_LOG1PE), CODE(FN_LOGSIGMOID), CODE(FN_SOFTSIGN), CODE(FN_HARDSIGMOID), CODE(FN_HARDSWISH), CODE(FN_TANHSHRINK), CODE(FN_ELU), CODE(FN_MISH), CODE(FN_SINC), CODE(FN_COSH), CODE(FN_SINH), CODE(FN_TAN), CODE(FN_ATAN), CODE(FN_EXP2), CODE(FN_EXP10), CODE(FN_LOG2), CODE(FN_LOG10),
        CODE(FN_ASIN), CODE(FN_ACOS), CODE(FN_ASINH), CODE(FN_ACOSH), CODE(FN_ATANH), CODE(FN_SEC), CODE(FN_CSC), CODE(FN_COT), CODE(FN_SECH),
        CODE(FN_CSCH), CODE(FN_COTH), CODE(FN_DEG2RAD), CODE(FN_RAD2DEG), CODE(FN_LN2X), CODE(FN_LN10X), CODE(FN_DTAN), CODE(FN_DEXP2),
        CODE(FN_DEXP10), CODE(FN_DLOG2), CODE(FN_DLOG10), CODE(FN_DSECH), CODE(FN_DCSCH), CODE(FN_DCOTH), CODE(FN_DSEC), CODE(FN_DCSC),
        CODE(FN_DCOT), CODE(FN_PI), CODE(FN_SINPI), CODE(FN_COSPI), CODE(FN_TANPI), CODE(FN_DSINPI), CODE(FN_DCOSPI), CODE(FN_DTANPI),
        CODE(FN_PIRATIO), CODE(FN_LOGIT), CODE(FN_LOGITC), CODE(L_EXP), CODE(L_EXPM1), CODE(L_LOG), CODE(L_LOG1P), CODE(L_COS), CODE(L_SIN), CODE(L_TAN), CODE(L_SINH),
        CODE(L_COSH), CODE(L_TANH), CODE(L_HYPOT), CODE(L_ATAN2), CODE(L_SQRT), CODE(L_COUNT),
        CODE(IM_CODES), CODE(IM_MASK_ZERO), CODE(IM_MASK_GRAD), CODE(IM_MASK_NEG), CODE(IM_MASK_HALF), CODE(IM_MASK_PLUS),
        CODE(IM_MASK_MINUS), CODE(IM_MASK_TIMES_ZERO), CODE(IM_MASK_NAN), CODE(IM_NEGATIVE), CODE(IM_ABS), CODE(IM_SIGN), CODE(IM_FLOOR),
        CODE(IM_CEIL), CODE(IM_TRUNC), CODE(IM_ROUND), CODE(IM_ROUND_AWAY), CODE(IM_FRAC), CODE(IM_MODF_FRAC), CODE(IM_RELU), CODE(IM_SIGNBIT),
        CODE(IM_ISNAN), CODE(IM_ISINF), CODE(IM_ISFINITE), CODE(IM_ISPOSINF), CODE(IM_ISNEGINF), CODE(IM_ISNORMAL), CODE(IM_ISSUBNORMAL),
        CODE(IM_ISINTEGER), CODE(IM_TRUTH), CODE(IM_NOT), CODE(IM_IDENTITY), CODE(IM_POPCOUNT), CODE(IM_BITNOT), CODE(IM_CLIP),
        CODE(IM_CLIP_TENSOR), CODE(IM_THRESHOLD), CODE(IM_HARDSHRINK), CODE(IM_MAXIMUM), CODE(IM_MINIMUM), CODE(IM_FMAX), CODE(IM_FMIN),
        CODE(IM_COPYSIGN), CODE(IM_HEAVISIDE), CODE(IM_EQ), CODE(IM_NE), CODE(IM_LT), CODE(IM_LE), CODE(IM_GT), CODE(IM_GE), CODE(IM_UNORDERED),
        CODE(IM_AND), CODE(IM_OR), CODE(IM_XOR), CODE(IM_BITAND), CODE(IM_BITOR), CODE(IM_BITXOR), CODE(IM_FMOD), CODE(IM_REMAINDER),
        CODE(IM_IEEE_REMAINDER), CODE(IM_WHERE), CODE(IM_MAX), CODE(IM_MIN), CODE(IM_ALL), CODE(IM_ANY), CODE(IM_COUNT), CODE(IM_FDIM),
    };
#undef CODE
    for (size_t i = 0; i < sizeof constants / sizeof *constants; i++) {
        const char *name = constants[i].name;
        long long value = constants[i].value;
        PyObject *v = PyLong_FromLongLong(value);
        if (!v || PyModule_AddObject(m, name, v)) {
            Py_XDECREF(v);
            Py_DECREF(m);
            return NULL;
        }
    }
    return m;
}
