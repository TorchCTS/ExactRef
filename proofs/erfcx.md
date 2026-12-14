# erfcx: proof

`exactref.erfcx(x)` is the elementwise scaled complementary error function,
erfcx(x) = e**(x x) erfc(x). This file proves that its reference output is
the exact erfcx(x) rounded once, and that `tolerance()` bounds every
implementation of its model, for real, integer, and bool inputs. It follows
`erf.md`; the differences are stated.

## The reference output

**The value.** erfcx is positive and decreasing (and convex) on the whole
line, from +inf at -inf to 0 at +inf: erfcx(0) = 1 exactly, erfcx(+inf) =
+0, erfcx(-inf) = +inf, erfcx(NaN) = NaN. For a finite dyadic x != 0 it is
enclosed from Lemma D's steps (`foundations.md`), every enclosure strict:

1. **x >= 7.** erfcx(x) = K / sqrt(pi), with K Laplace's continued fraction
   (Lemma D, 3) and no exponential: K's two last convergents, divided by
   sqrt(pi)'s ends (Lemma D, 1), each rounded outward. For x**2 >= 2**21 the
   same: the fraction converges in a few terms there and erfcx(x) is about
   1 / (x sqrt(pi)).
2. **0 < x < 7.** erfcx(x) = e**(x x) - (2 / sqrt(pi)) S, with S the series
   of Lemma D, 2 (erf(x) = (2 / sqrt(pi)) e**(-x x) S, so e**(x x) erf(x) =
   (2 / sqrt(pi)) S). e**(x x) < e**49 < 2**71 and erfcx(x) > erfcx(7) >
   2**-4, so the difference loses at most 75 bits: e**(x x) and S are asked
   for 80 bits more.
3. **x < 0.** erfcx(x) = 2 e**(x x) - erfcx(-x), with erfcx(-x) from 1 or 2;
   erfcx(-x) <= 1 < e**(x x), so the difference is at least e**(x x), and its
   relative width is within a factor 2 of its terms'. For x**2 >= 2**21, e**(x
   x) is above 2**LIMIT: the kernel takes one point beyond every format above,
   (`foundations.md`, Elementwise library functions, Far outside the format).

The value is rounded once from strict enclosures as erf's is (`erf.md`,
Rounding it once): no transcendence is assumed, and an undecided element
raises `ReferenceUnavailableError` at the cap.

**Overflow.** For x below about -9.38 in float32 (-26.6 in float64) the
exact value is finite and past the format: the reference is its rounding,
an infinity to nearest. PyTorch's kernels return inf from about there.

## The model, uncertain inputs, and the normal answer

As erf's: one library function within c ulps in C, then the rounding to O.
erfcx decreases, so an earlier result's box [x - r, x + r] maps to [erfcx(x +
r), erfcx(x - r)], each end enclosed and widened by c ulps. Where a library
value of the upper end may pass the format's largest value (`foundations.md`,
Elementwise library functions, Uncertain inputs), +inf is a possible output. A
stored value that may be +inf may give 0, and one that may be -inf may give
+inf: the range holds 0, and the infinity is a possible output.

## `squared`

PyTorch's erfcx (`Math.h` `calc_erfcx`, its CPU and CUDA kernels alike) is
Johnson's rational fits of erfcx(|x|) on 50 intervals (`erfcx_y100`), and for
x < 0

    2 E - F,    E = exp(fl(x x)),    F = erfcx(-x) by the fits,

with x x rounded first, or 2 E alone below -6.1 where the kernel drops the fit
(erfcx(-x) is below 2**-23 of 2 E there), and inf below -26.7 (both thresholds
double literals compared with x). The method models it: for x >= 0, erfcx
within `fit_ulps` (default 8 in float32, where the fits are within 7.86 ulps
over every float32, and 9 in float64, where they reach 8.25 ulps over 2.6
million samples and 8.5 on the GB10 fixture's 2**20 inputs); for x < 0, fl(fl(2
E) - F) (or fl(2 E) below -6.1) with E = exp(fl(x x)) within c ulps and F =
erfcx(-x) within `fit_ulps`. fl(fl(2 E) - F) rises with E and falls with F, so
the bounds are the sequence at their ends. Where a library value of E, or 2 E,
may pass the format, inf is a possible output and the finite ones are bounded
with the largest finite value in that end's place. An earlier result's box
takes the union of the sequence's bounds at every value of C in it, up to 2**16
values, rounded to O at each end's own binade (`foundations.md`, Lemma 3).

## The backward

    grad_x = g D,    D = 2 x erfcx(x) - 2 / sqrt(pi),

erfcx's derivative, negative everywhere, increasing (erfcx is convex), from
-inf at -inf to 0 at +inf.

**The reference.** For x >= 0, D cancels as x grows: 2 x erfcx(x) tends to 2 /
sqrt(pi), and D is about -1 / (sqrt(pi) x**2). erfcx(x) is asked for 2 top(x) +
8 bits more than the value needs (2 / sqrt(pi) is at most about 2 x**2 + 3
times |D|, which loses at most 2 top(x) + 2 bits), which keeps D's relative
width (the fraction converges in few terms for large x). For x < 0 there is no
cancellation: both terms are negative. At x = 0, D = -2 / sqrt(pi). For x**2 >=
2**21 and x < 0, |D| is past every format above, and the kernel takes one point
beyond every format there. For x > 0, |D| is about 1 / (sqrt(pi) x**2), above
2**-(2 emax + 3) for any x of a format with largest exponent emax, so it is
always enclosed itself (for a format of very wide range that takes about 2 emax
extra bits). D is rounded once from strict enclosures, and g D likewise.

**Special values.** At a point that is not finite there is no derivative,
and the reference is PyTorch's formula, (2 x r - 2 / sqrt(pi)) g with r the
forward's result, by IEEE rules on exact values (`foundations.md`'s
convention for the cases mathematics leaves open): at x = +inf, r = 0 and
2 x r is inf times 0, NaN; at x = -inf, r = +inf and D = -inf, so the
gradient is an infinity of -g's sign (NaN for g = 0). A NaN x or g gives
NaN.

**The default model** is fl(g D) with D one library function within c ulps
in C and no exponent limit, joined with the reference, as erf's
(`erf.md`, The default model). D increases, so an earlier result's box maps
to its ends.

**`formula`** is PyTorch's formula as written (`derivatives.yaml`):
fl(fl(fl(fl(2 x) r) - k) g), k = fl(2 / sqrt(pi)) in the default compute
format, each operation rounded to the dtype, on r as `squared` gives it.
It loses the value for large x, where 2 x r - k cancels (6,740 ulps at x =
100 in float32, 7.95e6 at 3000). Its forward is `squared`'s, so the r its
gradient reads is its own forward's model.
