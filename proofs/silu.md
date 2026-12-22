# silu: proof

`exactref.silu(x)` is the elementwise sigmoid linear unit (swish),

    silu(x) = x / (1 + e**-x) = x sigmoid(x).

This file proves that the reference output is the exact value rounded
once, and that `tolerance()` bounds every implementation of the default
model and of the methods `formula` and `expanded`, forward and backward, for real
floating-point, integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The
compute format is C (precision p_C) and the output format is O. `ulps` is c,
in units of C's last place, default 1 (exp's).

## The reference output

**The value.** sigmoid lies in (0, 1), so silu(x) has x's sign and is 0
only at 0: silu(+-0) is +-0, silu(+inf) is +inf, silu(-inf) is -0, the limit
from below (PyTorch gives NaN, -inf times 0, and is reported as off), and NaN
gives NaN. For a dyadic x != 0 the value is transcendental (Lindemann:
e**-x is), never a grid point (`foundations.md`, Transcendental values).

**The enclosure.** sigmoid(x) = 1 / (1 + e**-x) at Lemma X's ends of e**-x,
each step rounded outward (`sigmoid.md`), then times x. For |x| >= 2**21: x < 0
gives a value below every format's smallest step, one point beyond every
format, negative (`foundations.md`, Elementwise library functions, Far outside
the format); x > 0 gives a value within less than any precision of x below it,
enclosed by [x - 2**(top(x) - p), x] (`tanh.md`, Just inside 1). The value is
rounded once from one unit interval as `foundations.md`, Transcendental values,
rounded from one unit interval, describes.

**Integer and bool inputs.** The output is float32 unless `dtype` says
otherwise (PyTorch rejects them). The reference is the function of the integer
itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s
Integers read in a floating-point format says. Integers have no gradient.

## The default model

The formula's own chain:

    E~ = exp(-x) within c ulps of its exact value,  D = fl(1 + E~),  y = fl(x / D),

E~ and D with no exponent limit (E~ within c 2**(1 - p_C) of e**-x at any
exponent; D within 2**-p_C of 1 + E~), the quotient rounded in C, then the
rounding to O. Joined with the reference. PyTorch's chain is the same
wherever e**-x lies in C's range; below x = -88.72 in float32 its exp
overflows to inf and it returns -0 though the value is not 0 down to about
-108: there `formula` holds PyTorch (its bounds there are IEEE's x / inf,
below) and the default reports it as off.

**The bounds.** E's range over [x_lo, x_hi] is [e**-x_hi, e**-x_lo] (each
end by Lemma X, or for |x| >= 2**21 the valid ends 0 and 2**-(2**21) below,
2**(2**21) and no upper end above), widened for c units of C's last place at
each end's own binade; D's range is 1 plus it, widened for its rounding to
nearest by half a unit of each end's own binade (`foundations.md`, A library
value over a positive range), each narrowed to the values of C's precision
in it (a library value and a value rounded with no exponent limit are such
values), and D's lower end at least 1 (D = fl(1 + E~) >= 1, as E~ >= 0); y =
x / D over the corners (D >= 1; an infinite upper end of D gives the quotient
0 there); then Lemma 1 for the
rounding in C and Lemma 3 for the rounding to O. A value x is the box [x, x].

**The normal answer.** E rounded once to nearest even at C's precision with
a 20-bit exponent field, D = 1 + E rounded there, then fl(x / D) in C (x /
inf = -0 where E passes even that field).

## `formula`

PyTorch's silu (`Activation.cpp`, `ActivationSiluKernel.cu`), in the default
compute format D_C: fl(x / fl(1 + exp(fl(-x)))), exp within c ulps in D_C's
range (inf past it), as a chain of this library's operations, its range
measured from the reference and not joined with it. Where exp(-x) or fl(1 +
exp(-x)) may overflow, the range is taken past it by IEEE rules
(`foundations.md`, A chain past an infinite intermediate): 1 + inf = inf, and x
/ inf is a zero of x's sign. Elsewhere fl(1 + E) rises with E = exp(-x), and
fl(x / D) moves one way with D for each x, so each is bounded at the ends of
its input's finite range (`foundations.md`, A step at the corners of its
inputs' ranges): E's range comes from exp's bounds over fl(-x), itself bounded
at the ends of x's box, each end at its own binade (`foundations.md`,
Elementwise library functions, Uncertain inputs). E taken as an earlier result,
its reference plus or minus its tolerance, would reach below -1 over a box
across which e**-x varies more than about twofold, and D would hold 0.

## The backward

With the output gradient g,

    grad_x = g D,    D = s (1 + x (1 - s)) = s + x s (1 - s),    s = sigmoid(x).

**The reference.** s by Lemma X's e**-x as above, and s (1 - s) = e / (1 +
e)**2 with e = e**-|x| (it falls as |x| grows), each step rounded outward;
D = s + x s (1 - s). D changes sign once, near x = -1.2785 (D(x) = 0 means
e**-x = -1 / (x + 1), algebraic for a rational x, so never at a dyadic x by
Lindemann); its sign is decided by refining the enclosure from 64 bits.
D(0) = 1/2. For x >= 2, D - 1 = (1 - s)(x s - 1) lies in (0, x e**-x):
where that is below 2**-(p + 2) the kernel takes [1, 1 + 2**-p]. For x <=
-2**21 D is negative and below every format: the far point.

**Special values.** At x = +-inf PyTorch's formula, s (1 + x (1 - s)),
is NaN by IEEE rules (inf times 0), and the reference follows it.

**The default model** is fl(g D~), D~ the derivative as one library function
within c ulps with no exponent limit, joined with the reference: PyTorch's 1
+ x (1 - s) reaches the values near the root from terms of size 1. Bounds,
uncertain inputs (s rising, s (1 - s) falling with |x|, interval products and
sums), and the normal answer as gelu's (`gelu.md`, The backward).

**`formula`**: PyTorch's backward as written, in D_C:

    s = fl(1 / fl(1 + exp(fl(-x)))),    grad_x = fl(fl(g s) <x fl(1 - s) + 1>),

`<a b + c>` fused (the Linux CPU and CUDA) or rounded first (the source), as
gemm's one-term product; a chain measured from the reference and not joined
with it. Where exp(-x) or fl(1 + exp(-x)) may overflow, s = 1 / inf = +0 and
the gradient is fl(g 0) <x 1 + 1>: a zero for a finite g, NaN for an infinite
or NaN g (`foundations.md`, A chain past an infinite intermediate). Elsewhere
fl(1 + E) and s, which fall or rise with their one input, are bounded at the
ends of its range as in the forward; s, in [0, 1], then enters the rest as an
earlier result.

## `expanded`

MPS's kernels (`ActivationKernel.metal`, `silu_functor` and
`silu_backward_functor`), every format computed in float32 (D_C): the forward
is `formula`'s, and the backward is

    s = fl(1 / fl(1 + exp(fl(-x)))),    grad_x = fl(fl(g s) <fl(1 + x) - x s>),

the kernel's `1.0f + sf - sf * sig` contracted to one fma (measured: Metal's
functors compiled from the source reproduce PyTorch 2.15.0's MPS outputs bit
for bit, and this order reproduces them where the float32 steps are correctly
rounded and MPS's exp values are used, flushing a subnormal fl(g s) to zero).
Exp and s as in `formula`, past an overflow too, where s = +0 and the factor
is <fl(1 + x) - x 0> = fl(1 + x).

**The factor.** t = <c - a b> with a = x, b = s, and c = fl(1 + x), the
fma fused or rounded first. Taken as three separate inputs it is monotone in
each (decreasing in a for b >= 0, monotone in b for each a, increasing in c),
so it is bounded at the corners of their ranges (`foundations.md`, A step at
the corners of its inputs' ranges), each corner an fma of exact operands
rounded to nearest with either tie. Treating a and c apart only widens the
range: the corners include every (x, fl(1 + x)) pair x can take.

**Flush leaves t as it is.** With flush_to_zero a subnormal operand reads as a
zero of its sign, and a subnormal result becomes one. Neither changes t:

- x subnormal: c = fl(1 + x) = 1 either way, and |x s| < 2**emin is far below
  half an ulp of 1, so t = 1 read flushed (1 - 0 s) or not.
- s subnormal: 1 + e**-x > 2**-emin, so x < emin ln 2 (below -87 in
  float32), |c| >= |x| - 1 is far above 1, and |x s| <= |x| 2**emin is below
  half an ulp of c: t = c flushed or not.
- fl(x s) subnormal with s normal: s >= 1/4 wherever |x| < 1 (s is sigmoid),
  so |x| < 2**(emin + 2), and t = 1 either way, as for a subnormal x.
- t itself subnormal: impossible, for C's emin is below -3p - 2 (float32 and
  float64). Where |x| < 1/4, c is in [3/4, 5/4] and |x s| <= 1/4, so
  |t| >= 1/4. Where s < 2**-(p + 2), x < -(p + 2) ln 2, |c| >= 16, and |t| is
  near |c|. Elsewhere |x| >= 1/4 and s >= 2**-(p + 2): x s is a multiple of
  ulp(x) ulp(s) >= 2**(-3p - 2), and fl(x s) and c are multiples of a larger
  power of two, so a nonzero t, fused or rounded first, is at least
  2**(-3p - 2) in magnitude, above 2**emin.

So the corners' unflushed values are t's under flush as well.

**Covered.** On MPS (PyTorch 2.15.0), with c = 2 and flush_to_zero: every
float32 gradient of the CPU test's 20,480 inputs and every finite float16 and
bfloat16 input, where `formula` leaves out 621 (float32, x in [1, 16), where
fl(1 + x) drops x's low bits that the difference exposes) and 13312 (bfloat16,
x >= 2**24, where fl(1 + x) = x and t is 0 while the exact value is about g).
