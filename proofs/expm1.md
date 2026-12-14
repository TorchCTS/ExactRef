# expm1: proof

`exactref.expm1(x)` is e**x - 1, elementwise. This file proves that its
reference output is the exact value rounded once, and that `tolerance()`
bounds every correct implementation, for real, integer, bool, and complex inputs.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place; its default is 1 (`foundations.md`, Elementwise library functions).

## The reference output

For a finite x != 0 of a binary format, exp(x) is transcendental, and so is
exp(x) - 1, which is exp(x) plus a rational (`foundations.md`, Transcendental
values). So it is never where a rounding changes, and the reference is its
one rounding to O from one unit interval at P + 2 bits,
P = max(precision of O, 128), found by refining Lemma J's enclosure, whose
width is relative to the value itself: next to x = 0, where exp(x) - 1
computed in two steps loses the value, the enclosure does not. `rounded`
holds that rounding and `exact` the interval. expm1 of a zero is that zero,
with its sign.

**Special values.** expm1(+inf) = +inf, expm1(-inf) = -1 exactly, and
expm1(NaN) = NaN.

**Integer and bool inputs.** As exp's: float32 unless `dtype` says
otherwise, and the reference is the function of the integer itself.

**Just above -1.** For a large negative x the value is -1 + e**x, closer to
-1 than any enclosure at the cap can resolve. The unit interval needs no
such resolution. The value is transcendental, so it lies strictly inside
every enclosure of it, the ends being dyadic: an enclosure [1 - d, 1] of its
magnitude, d one unit of the working precision, puts the magnitude strictly
below 1, in the unit interval that ends at 1 (`fn_floor` takes the largest r
with r 2**-u below the upper end). Lemma J's ends less 1, rounded outward,
are such an enclosure for every x below about -90 at the first precision
tried. For x <= -2**21, where the kernel does not enclose exp(x)
(`exp.md`, Far outside the format), the magnitude is within 2**-LIMIT of 1
and below it, and the kernel takes [1 - 2**-p, 1] itself. The same
strictness decides a comparison of the value with a rational that equals an
end of the enclosure (`fn_cmp`).

**Far above.** For x >= 2**21 the value is beyond every format, as exp's is,
and the kernel puts the same point in its place.

## The model, uncertain inputs, and the normal answer

expm1 increases, and the sections of `foundations.md`, Elementwise library
functions (The model, Uncertain inputs, and The normal answer), hold for it as
written, with Lemma J in Lemma X's place. Three points are expm1's own.

- expm1 takes both signs, so no value of S(v) is left out.
- An uncertain input's range maps end to end; an end that is 0 gives 0, an
  x_hi at or past 2**21 gives a point beyond every format, and an x_lo at
  or below -2**21 gives the lower end -1 and the upper end -1 + 2**-w. The
  library values of the v below 0 lie above -1 - u ulp_C(1/2): a v in
  (-1, -1/2] has ulp_C(v) = ulp_C(1/2), and one above -1/2 a smaller unit.
  So for f(x_lo) < 0 their lowest, f(x_lo) - u ulp_C(|f(x_lo)|), is held at
  -1 - u ulp_C(1/2), where -1 itself would take the unit of 1's binade.
- A stored value that may be +inf may give +inf, and one that may be NaN
  may give NaN. A stored -inf gives -1, so the lower end is at most -1
  there.

## The backward

With the output gradient g, grad_x = g exp(x), exp's gradient: the same
reference, special values included (`exp.md`, The backward).

**The model.** PyTorch computes grad * (result + 1) on the forward's stored
result. The model is that sum and that product, by `add` and `multiply`, on
the forward's result read by its finite range: the library function within
u units, the sum rounded in C, the product rounded in C, then the rounding
to O, each step taken at the corners of its inputs' ranges (`foundations.md`,
A step at the corners of its inputs' ranges). Its range is measured from
this gradient's own reference (Lemma 3) and holds it, and over earlier
results' boxes the exact gradient rounded once at each of their values
(`foundations.md`, A chain's range holds the reference). The normal answer
is the chain's.

## Complex inputs

`foundations.md`, Elementwise library functions, Complex inputs, states the
forms, the bounds, uncertain inputs, and the normal answer for all six
functions. This section gives expm1's parts and sequences.

**The two parts.** expm1(z) = (e**x cos y - 1) + i e**x sin y. The
imaginary part is exp's. The real part is the sum
(e**(x + i y) + e**(x - i y)) / 2 - e**0, irrational for y != 0 or x != 0
(`foundations.md`, Sums of exponentials), and the reference takes it as
expm1(x) cos y - 2 sin(y / 2)**2, which does not cancel next to zero: both
terms are small there. For x below -64 it is -1 plus the offset e**x cos y,
and for |x| >= 2**21 a point beyond every format (x > 0) or -1 plus an
offset of cos y's sign below 2**-LIMIT (x < 0). On the real axis the real
part is the real function and the imaginary part a zero of y's sign; at a
zero z both parts are z's zeros.

**Special values.** PyTorch's formula on the real functions' special values:
a NaN part, or an infinite y, gives NaN + i NaN; expm1(+inf + i y) is
(+inf cos y, +inf sin y) for a finite y != 0 and +inf + i NaN for y = 0
(an infinity times a zero); expm1(-inf + i y) is -1 exactly with a zero of
sin y's sign, or of y's sign for y = 0. The standard sequence takes that -1
through its steps (C's Annex F gives expm1(-inf) = -1 and exp(-inf) = +0):
the real part is <-1 cos y - fl(fl(2 h) h)>, which for a finite y != 0 may
round away from -1 (PyTorch's CPU gives -0.99999988 at y = 2 in complex64).
There the bounds of the real part are the standard model's range of that
expression and the normal answer runs the sequence; the imaginary part,
+0 times sin y, is the reference's zero. `difference` gives
fl(fl(+0 cos y) - 1) = -1 exactly there, its special value.

**The standard model** is PyTorch's formula as its Linux CPU computes it: h =
sin(y / 2); the real part <expm1(x) cos y - fl(fl(2 h) h)>, a two-term sum
whose first product may be fused; the imaginary part fl(exp(x) sin y). The
normal answer (`foundations.md`, Elementwise library functions, Complex inputs,
The normal answer) is this formula with h = sin(fl(y / 2)) and both products
rounded: (fl(fl(expm1(x) cos y) - fl(fl(2 h) h)), fl(exp(x) sin y)).

**`difference`** is Metal's kernel. With an imaginary part of 0 it is the real
kernel: the library function below 0.1 in magnitude and fl(exp(x) - 1) from
there (the same for a real input; an input whose range holds the threshold
takes both). Below 1e-2 in magnitude it is (expm1(fl(x + log(cos y))),
fl(exp(x) sin y)), and elsewhere exp's model less 1. The comparisons with 1e-2
and 0.1 are taken both ways within a few percent of the threshold. Its special
values are Metal's (`foundations.md`, Elementwise library functions, Complex
inputs, Metal's special values). MPS's own kernel computes otherwise on the
real axis of a complex input: there it gives values up to thousands of units
off (0.6487236 for 0.5 + 0j in complex64, where the reference is 0.6487213, and
about 1,475 units at 88 + 0j), though its source names a routine within one
unit and its real kernel gives 0.6487212. That is a defect in the kernel, which
this model does not follow.

**The backward.** grad_z = grad (conj(expm1(z)) + 1) = grad conj(exp(z)):
exp's reference. On the real axis the multiplier's imaginary part is
-(+-0) + 0 = +0. The model is `add` and `multiply` on the conjugate of the
forward's result.
