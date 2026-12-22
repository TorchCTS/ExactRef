# hard_sigmoid: proof

`exactref.hard_sigmoid(x)` is the elementwise piecewise-linear sigmoid, PyTorch's:

    hard_sigmoid(x) = max(0, min(1, x / 6 + 1 / 2)) = clamp(x + 3, 0, 6) / 6.

This file proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every
implementation of the default model and of the method `sixth="float32"`, forward and backward, for real
floating-point, integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The compute format is C (precision p_C) and
the output format is O; D_C is the default compute format, the tensor's format in float32 and float64 and float32
for inputs of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at
least float32's precision is its own). No step is a library function, so `ulps` has no part here.

## The reference output

**The value.** 0 for x <= -3, 1 for x >= 3, and (x + 3) / 6 between; it never falls as x rises.
hard_sigmoid(+-0) = 1/2. hard_sigmoid(+inf) = 1 and hard_sigmoid(-inf) = +0. The zero for x <= -3 is +0, the
clamp's own 0 divided by 6. NaN gives NaN.

**Rational everywhere.** A finite x of a binary format is n 2**e for integers n and e, so (x + 3) / 6 is a quotient
of two integers, and the rounding to O is decided exactly in every rounding mode, ties included, by the sign of an
integer, as `divide` decides a quotient (`divide.md`, The reference output). `rounded` holds that one rounding and
`exact` the quotient (`foundations.md`, The exact output). Nothing is enclosed or refined.

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

The formula's own chain, which is PyTorch's (`Activation.cpp`, `clamp(x + 3, 0, 6) / 6`):

    s = fl(x + 3),    t = min(max(s, 0), 6),    y = fl(t / 6),

the two roundings in C, then the rounding to O. Each rounding in C is to nearest with either tie and may be left
out (`foundations.md`, Notation and Lemma V). The clamp selects s, 0, or 6 and rounds nothing: 0, 3, and 6 are
values of every named format (a user-built format whose largest value is below 6 is not covered by this
paragraph's claims).

**It keeps the value.** For x in [-6, -3/2], 3 / 2 <= |x| <= 6 and the sum x + 3 is exact (the difference of two
values of C within a factor 2 of each other is a value of C), so next to the kink at -3 nothing is lost. Elsewhere
either s < 0, which the clamp takes to an exact 0, or s >= 3 / 2, which carries one rounding of relative size
2**-p_C, and the division adds one. |x + 3| is below C's overflow threshold for every finite x, so nothing
overflows. The CPUs' and MPS's sequence therefore leaves the model at no input (CUDA's forward is `sixth="float32"`,
below).

**Metal's order.** MPS computes r = fl(fl(x + 3) / 6) and then clamps r to [0, 1] (`ActivationKernel.metal`). That
is the same value: fl(s / 6) never falls as s rises, fl(0 / 6) = 0, and fl(6 / 6) = 1, so for s in [0, 6] the
quotient lies in [0, 1] and is kept; for s > 6 both give 1; and for s < 0 the quotient is negative (s is a nonzero
multiple of a unit of C near 3, so s / 6 does not underflow) and both give +0.

**The bounds.** Let x lie in [x_lo, x_hi] (a value x is the box [x, x]; an earlier result's box is `foundations.md`'s
Results as inputs). Every step never falls as its input rises, and each rounding is monotone, so each step's
range is taken at its input's two ends:

- s lies between fl(x_lo + 3) and fl(x_hi + 3), each end widened by Lemma 1 at its own binade (Lemma 1, One
  rounding at each end), or left as it is where the rounding is left out;
- t is the clamp of s's two ends;
- t / 6 at t's two ends, widened by Lemma 1 for the rounding in C, each end at its own binade;
- Lemma 3 gives the final rounding to O and the tolerance from the reference.

The chain with both roundings in C left out is the exact value, so the range holds the reference. For a value
x <= -3 every implementation's s is at most 0 and the output is +0: the tolerance is 0 there, and likewise at 1
for x >= 3. A stored non-finite x gives the reference's special value. A stored x that the flags allow to be +inf
gives 1, one that may be -inf gives +0, and one that may be NaN gives NaN, each joined with the bounds (for
`sixth="float32"` the value at +inf is its chain's, fl_O(fl_C(6 k))).

**The normal answer.** fl_O(fl_C(clamp(fl_C(x + 3), 0, 6) / 6)), each rounding to nearest even.

## `sixth="float32"`

Over a box that spans a branch point this method's bounds follow `foundations.md`, Branches over a box.

`hard_sigmoid_algorithm(sixth="float32")` is CUDA's forward (`ActivationHardsigmoidKernel.cu`), in D_C:

    s = fl(x + 3),    t = min(max(s, 0), 6),    y = fl(t k),    k = f(1 / 6),

where k is the float32 value nearest 1 / 6, in every tensor format: the source's `one_sixth` is the float quotient
`1.0f / 6.0f`, widened to the format the kernel computes in. A float64 holds k exactly, and for float16 and
bfloat16 inputs the chain runs in float32 and is rounded once. It is a chain of this library's operations (`add`,
the clamp, and `multiply` by the held scalar k, `multiply.md`, Held scalars), measured from the reference and not
joined with it.

**The constant.** k = 11184811 * 2**-26, and 3 * 11184811 = 2**25 + 1, so

    k = (1 / 6) (1 + 2**-25)    exactly.

So t k is the default chain's quotient t / 6 raised by 2**-25 of itself before the last rounding. One unit in the
last place of a value is between 2**-p and 2**(1 - p) of it, so in float32 (p = 24) the product lies between a
quarter and a half of a unit above t / 6, and y is the default's fl(t / 6) or the value of float32 next to it. In
float64 (p = 53) it lies between 2**27 and 2**28 units above, up to about 2.7e8 units from the exact value, which
the method's tolerance shows and which the default reports as off.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g / 6    for -3 < x < 3,        grad_x = 0    for x < -3 and for x > 3.

**The kinks.** At x = -3 and x = 3 the derivative does not exist. PyTorch's kernels select the gradient (g k,
`sixth="float32"` below) where x > -3 and x < 3 and 0 elsewhere, on every device, and the reference follows them: 0
at both kinks. A NaN x fails both comparisons, so PyTorch's formula gives 0 there too, and the reference follows it.

**The reference.** Inside (-3, 3) the exact g / 6, a quotient of two integers, rounded exactly as `divide` rounds
one. Elsewhere 0: the reference is +0 for every g, an infinite or NaN one included, the kernels' selected value, and
a -0 there (a mask times a negative g) is the other zero, which `covers()` accepts as at a tie of zeros
(`foundations.md`, Zeros of opposite sign at a tie).

**The default model** is that one division rounded: fl(g / 6) in C, to nearest with either tie, made or left out,
then the rounding to O; and +0 outside (-3, 3). It is `divide`'s model with the exact divisor 6 (`divide.md`). Over
g's box the quotient is taken at its two ends, widened by Lemma 1, and Lemma 3 gives the bounds. Where x's box holds
a kink, the bounds are the hull of the two sides' values, 0 and the quotient's range (`foundations.md`, Lemma Im,
for the piecewise constant derivative). The normal answer is fl_O(fl_C(g / 6)) inside (-3, 3) and +0 elsewhere. A
stored x that the flags allow to be +inf, -inf, or NaN gives the kernels' selected +0, joined with the bounds; x
itself adds no flag. This holds for `sixth="float32"` too.

**`sixth="float32"`.** Every device's kernel multiplies instead (`Activation.cpp`,
`ActivationHardsigmoidKernel.cu`, `ActivationKernel.metal`: each `one_sixth` is the float literal quotient):

    grad_x = fl(g k)    for -3 < x < 3,    k = (1 / 6) (1 + 2**-25),

in D_C, with the same k in every tensor format, and 0 elsewhere. It is `multiply` by the held scalar k, measured
from the reference and not joined with it. By The constant above, g k is g / 6 raised by 2**-25 of itself before
the rounding: in float32 the result is fl(g / 6) or the value of float32 next to it, and the default reports it as
off at the g where the two roundings differ; in float64, where g / 6 is in float64's normal range, it is between
2**27 and 2**28 units from g / 6, and the default reports it as off at every such g.
