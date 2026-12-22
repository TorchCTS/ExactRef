# xlog1py: proof

`exactref.xlog1py(x, y)` is the elementwise, broadcasting

    xlog1py(x, y) = x log1p(y) = x log(1 + y),    and 0 where x = 0,

with NaN where y is NaN, whatever x is. This file proves that the reference output is the exact value rounded
once, and that `tolerance()` bounds every implementation of the default model and of the method `formula`, forward
and backward, for real floating-point, integer, and bool operands (complex operands raise `TypeError`). It follows
`xlogy.md`, with log1p in log's place, and states what differs.

Broadcast x and y to the output shape; every statement below is about one output element, whose operands are written
x and y. The compute format is C (precision p_C) and the output format is O; D_C is the default compute format, the
operands' promoted format in float32 and float64 and float32 for operands of lower precision (float16, bfloat16, and
the 8-bit formats; a user-built format of at least float32's precision is its own). `ulps` is c, in units of C's
last place, default 1.0001 (log1p's, `log1p.md`).

## The reference output

**Special values.** In this order:

- a NaN y gives NaN;
- a zero x gives 0, for every other y: one at or below -1 and an infinity included. The reference is +0 for either
  zero x, and a kernel's -0 there is the other zero, accepted as `xlogy.md` says;
- otherwise the product x log1p(y) by IEEE rules on exact values, with log1p's special values (`log1p.md`): a y
  below -1 gives NaN; y = -1 gives x times -inf, an infinity of the sign opposite to x's; y = +inf gives an
  infinity of x's sign; an infinite x gives an infinity by the signs, and NaN at a zero y (an infinity times 0); a
  NaN x gives NaN.

**Exact cases.** x = 0, and a zero y, where log1p is that zero and the value is a zero with the product of the
signs for a finite nonzero x.

**Everywhere else the value is irrational.** For a dyadic y > -1 other than 0, 1 + y is a positive dyadic number
other than 1, formed exactly, and log(1 + y) is transcendental (`log1p.md`, The reference output); so is its
product with the nonzero rational x.

**The enclosure.** Lemma Y on the exact 1 + y gives l_lo <= log1p(y) <= l_hi, of one sign and with a width
relative to |log1p(y)|, so next to y = 0 nothing is lost (`log1p.md`). The value is x times that interval, x
exact, each end rounded outward and the ends exchanged for x < 0, which holds x log1p(y) with a width relative to
the value. It is rounded once from one unit interval (`foundations.md`, Transcendental values, rounded from one
unit interval), raising `ReferenceUnavailableError` at the cap.

**Integer and bool operands.** Two integer or bool operands give float32; an integer or bool operand beside a float
one gives that array's format F, and a float scalar beside an integer or bool array gives float32; the integer is
read in F (`foundations.md`, Integers read in a floating-point format, where a float8 F raises TypeError; into a
16-bit F as `foundations.md`, How a number reaches a 16-bit type, reads it, for an integer the same value
as through float32), unless `dtype` says otherwise. A Python float scalar operand's own reading follows
`foundations.md`, rule (b). The reference is the function of the integers themselves (a bool as 0 or 1),
and the model reads them as `foundations.md`'s Integers read in a floating-point format says. Integers have no
gradient.

## The default model

The formula's own chain:

    L~ = log1p(y) within c ulps of its exact value,    out = fl(x L~),

with L~ a library value of C's precision with no exponent limit (within c 2**(1 - p_C) of log1p(y) relatively, at
any exponent), the product rounded in C, then the rounding to O; NaN for a NaN y and 0 for a zero x, before any
step. The product's rounding is to nearest with either tie and may be left out (`foundations.md`, Notation and
Lemma V).

**It keeps the value.** log1p is one library value at the exact y, relative to its own exact value at any
exponent, and the product adds one rounding; nothing is subtracted. A library value held to C's range would not
do: for a y below C's smallest normal number, log1p(y) is about y and a value in C is within c of C's smallest
steps, which a large x magnifies to many units of the product (y the smallest step of float32 and x = 2**100). At
a zero y the exact value is 0 and L~ is 0: with no exponent limit, a library value within c ulps of an exact 0 is
0, as the allowance is relative at any exponent; the output there is a zero and the tolerance is 0.

**Where PyTorch's chain differs.** PyTorch's log1p is in the compute format's range. Wherever |log1p(y)| is at
least the format's smallest normal number the two chains are the same, in float32 and float64 and in CUDA's and
MPS's 16-bit kernels, which compute in float32; the CPUs' 16-bit kernels round the logarithm to the format first
(below). Below it PyTorch's library value is within
c of the format's smallest steps, and its product may leave the bounds: there `formula` holds PyTorch and the
default reports it as off.

**MPS and flush to zero.** MPS always flushes, and Metal's kernel tests `x == 0` and then returns x itself. In
float32 a subnormal x reads as zero in the test and the kernel returns the stored x: (1.4e-45, 1.4e-45) gives
1.4e-45 where the value is about 2e-90 (PyTorch 2.15.0, also for y = 0, -1, 1, 2, and 0.5). That is a move of
the stored operand behind a comparison that saw a zero, as `foundations.md`, Flush to zero, (c) treats a
selection: with `flush_to_zero=True`, where x (for grad_x, which is this operation at g, the operand g) may read as
zero and y is not NaN, the bounds also hold that stored operand, and for an uncertain operand the hull of its box's
part below the read threshold. Metal tests NaN y first and returns NaN, and grad_x's masked elements (x = 0 with y
<= -1) stay +0. In bfloat16 the kernel returns a zero of x's sign (measured), the zero reading of rule (a),
with either zero accepted; float16 has no value below float32's read threshold. Without the option these MPS outputs
(float32's stored x, bfloat16's zero) are off. The sentences above that MPS's kernel is this chain hold for x at or
above the read threshold.

**The bounds** are `xlogy.md`'s, with Lemma Y on the exact 1 + y in its place (`log1p.md`) and the domain's edge at
-1 in place of 0: a y box that holds -1 or a value below it has no bound, and every flag is set. log1p's range
crosses 0 where y's box holds 0; each end is widened at its own binade, with the power-of-two case of
`foundations.md`, A library value over a positive range, and the range keeps 0. The chain with L~ = log1p(y) and the
rounding left out is the exact value, so the range holds the reference.

**The normal answer.** fl_O(fl_C(x fl_C(log1p(y)))), each rounding to nearest even, with the special values above.

## `formula`

`xlog1py_algorithm(formula=True)` is PyTorch's kernel as written, in the compute format: out = fl(x log1p(y)), log1p
within c ulps in the format's range, NaN for a NaN y and 0 for a zero x, as the chain of this library's operations
`log1p` and `multiply`, its range measured from the reference and not joined with it. Its steps are the default
model's with the library value held to the format's range. For float16 and bfloat16 operands CUDA's and Metal's
kernels compute in float32 and round once, the default compute format; the CPUs' kernels compute in the tensor's
format, the logarithm rounded to it before the product, which is the method with `compute=` the tensor's format.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g log1p(y),    grad_y = g x / (1 + y),

each summed over the copies that broadcasting made of the operand, in the operand's shape, as `divide.md`, The
backward, sums them. The CPUs' 16-bit setting below, `compute=<the tensor's format>`, is per copy: one C also sets the
format of the sum over the copies, which PyTorch accumulates in float32 for 16-bit tensors, so there it holds the
per-copy terms only and the sum is `sum.md`'s, in float32. The rest of this section is about one term.

**The reference.**

- grad_x is PyTorch's formula, xlog1py(g, y), with +0 where x = 0 and y <= -1 (a -0 there is the other zero, accepted
  as at a tie): the forward's reference with g in x's place. At x = 0 with y <= -1 the derivative does not exist, and
  the reference follows PyTorch's 0.
- grad_y is the quotient of the exact product g x and the exact sum 1 + y, a rational number, rounded exactly,
  ties included, as `divide` rounds a quotient (`divide.md`, The reference output), with `divide`'s special values
  at y = -1, where the divisor is +0.

**The default model.**

- For grad_x, D = log1p(y) is one library value: the model is fl(g D~), D~ within c ulps of log1p(y) with no
  exponent limit, the product rounded in C and then to O. That is the forward's model with g in x's place, with the
  forward's bounds, and PyTorch's xlog1py(g, y) is that chain wherever |log1p(y)| is at least the format's smallest
  normal number, in float32 and float64 and in CUDA's and Metal's 16-bit kernels; the CPUs' 16-bit grad_x rounds
  log1p(y) to the format first, which is `formula` with `compute=<the tensor's format>`. The mask is the
  reference's: where x is 0 and y <= -1 the model is +0 (either zero accepted), and for an x box that holds 0 beside
  such a y the bounds are the hull of that 0 and the model's values at the box's nonzero part (NaN for y < -1 and an
  infinity at y = -1, as flags).
- For grad_y the derivative x / (1 + y) is rational, so no library value stands for it: the model is a chain
  that keeps the value,

      s = fl(1 + y),    q = fl(x / s),    grad_y = fl(g q),

  s rounded in C, q rounded to C's precision with no exponent limit, and the product rounded in C, each to
  nearest with either tie, made or left out, then the rounding to O. No step cancels: 1 + y is exact for y in
  [-2, -1/2], next to the pole at -1, and carries one rounding elsewhere. With every rounding left out it is the
  exact value, so its range holds the reference. s is taken at the ends of y's box, widened by Lemma 1, and the
  rest is bounded as `xlogy.md`'s chain is; a y box that holds -1 has no bound.

The normal answer is the chain with each rounding to nearest even, q with a 20-bit exponent field.

**`formula`** is PyTorch's backward as written (`derivatives.yaml`), tensor operations with their outputs in the
tensor's format: grad_x = xlog1py(g, y) with 0 where x = 0 and y <= -1, the forward's `formula` with g in x's
place, and

    grad_y = fl(fl(g x) / fl(y + 1)),

the chain of `multiply`, `add`, and `divide`, measured from the reference and not joined with it. The product is
formed first, in the format's range, so it may overflow or fall below the format's smallest normal number where g (x
/ (1 + y)) does neither. There the default reports PyTorch as off and this method holds it, as `xlogy.md`'s. With a
Python float scalar operand (the Scalar overloads) PyTorch's backward runs formulas that `held=` does not fully
describe, and they are not covered, as `xlogy.md` states: grad_y multiplies g by the scalar x through `mul`'s Scalar
path (differing from `held=` in float16 and bfloat16 only), and grad_x's mask tests the scalar y as a double,
`other.toDouble() > -1.`, differing from `held=` only in float32 and narrower (float32 x = 0, y = -1 + 1e-10: y
reads as -1 and PyTorch applies no mask) and where y is NaN (every format: the test is false, so PyTorch gives 0
at x = 0, where `held=` gives NaN). Read from `derivatives.yaml`, not measured.

## Held scalars

`xlog1py_algorithm(held=H)` is the held pair of `foundations.md` (A scalar parameter, Held pairs): its scalar operand
s, a Python float or a floating-point array of shape () beside a floating-point array with dimensions, is read as s' =
fl_H(s), and the model above, or `formula` with it, runs on x and s'. Its bounds are measured from the reference at s
by Lemma 3, so the tolerance holds the scalar's rounding. An array s's gradient is the backward at (x, s'), in s's
format, with its copy sums. PyTorch's readings are `xlogy.md`'s, covered alike.
