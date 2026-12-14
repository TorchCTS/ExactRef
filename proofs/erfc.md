# erfc: proof

`exactref.erfc(x)` is the elementwise complementary error function,
erfc(x) = 1 - erf(x). This file proves that its reference output is the
exact erfc(x) rounded once, and that `tolerance()` bounds every
implementation of its model, for real, integer, and bool inputs. It follows
`erf.md`; only the differences are stated.

## The reference output

**The value.** erfc decreases from 2 to 0 and is positive everywhere. For a
finite x, Lemma D (`foundations.md`) encloses it: 1 - erf(x) by the series
for 0 < x < 7, Laplace's continued fraction for x >= 7, and
2 - erfc(|x|) = 1 + erf(|x|) for x < 0. erfc(+-0) is 1, erfc(+inf) is +0,
erfc(-inf) is 2, and erfc(NaN) is NaN. The value is rounded once as erf's
is (`erf.md`, Rounding it once).

**Past the format.** For x**2 >= 2**21 and x > 0, erfc(x) is below 2**-LIMIT:
the kernel takes one point beyond every format there, which stands for the
value in every rounding (`foundations.md`, Elementwise library functions, Far
outside the format); for x < 0 there it is within 2**-LIMIT of 2 and below it,
and the kernel takes [2 - 2**(1 - p), 2] for it, as erf takes [1 - 2**-p, 1].

## The model, uncertain inputs, and the normal answer

As erf's: one library function within c ulps in C, then the rounding to O.
erfc decreases, so an earlier result's box [x - r, x + r] maps to
[erfc(x + r), erfc(x - r)]. A library value within c ulps of a value next
to 0 or to 2 may be 0 or 2 itself, and is kept. A stored value that may be
+inf may give 0, and one that may be -inf may give 2; the range holds them.

There is no `polynomial` method: every device's erfc is a library
function (SLEEF's `erfcf_u15` and `erfc_u15` on the Arm CPUs, 1.448 ulps
over every float32 measured; MKL's on x86; CUDA's, 4.487 measured).

## The backward

    grad_x = g D,    D = -(2 / sqrt(pi)) e**(-x x),

erf's derivative negated: the reference, special values (with D's sign
taken in the products: a zero of -g's sign at x = +-inf), the default model,
and `formula` (fl(fl(-k fl(exp(-fl(x x)))) g)) are erf's with that sign.
