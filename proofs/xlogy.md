# xlogy: proof

`exactref.xlogy(x, y)` is the elementwise, broadcasting

    xlogy(x, y) = x log(y),    and 0 where x = 0,

with NaN where y is NaN, whatever x is. This file proves that the reference output is the exact value rounded
once, and that `tolerance()` bounds every implementation of the default model and of the method `formula`, forward
and backward, for real floating-point, integer, and bool operands (complex operands raise `TypeError`).
`xlog1py.md` states xlog1py's differences.

Broadcast x and y to the output shape; every statement below is about one output element, whose operands are written
x and y. The compute format is C (precision p_C) and the output format is O; D_C is the default compute format, the
operands' promoted format in float32 and float64 and float32 for operands of lower precision (float16, bfloat16, and
the 8-bit formats; a user-built format of at least float32's precision is its own). `ulps` is c, in units of C's
last place, default 1 (log's).

## The reference output

**Special values.** In this order:

- a NaN y gives NaN;
- a zero x gives 0, for every other y: a negative one, a zero, and an infinity included. The reference is +0 for
  either zero x, PyTorch's CPU value; the mathematics gives the number 0, and a kernel's -0 there is the other zero,
  which `covers()` accepts as at a tie of zeros (`foundations.md`, Zeros of opposite sign at a tie);
- otherwise the product x log(y) by IEEE rules on exact values, with log's special values (`log.md`): a negative
  y gives NaN; a zero y gives x times -inf, an infinity of the sign opposite to x's; y = +inf gives an infinity of
  x's sign; an infinite x gives an infinity by the signs, and NaN at y = 1 (an infinity times 0); a NaN x gives
  NaN.

**Exact cases.** x = 0, and y = 1, where log(1) = +0 and the value is a zero of x's sign for a finite nonzero x.

**Everywhere else the value is irrational.** For a dyadic y > 0 other than 1, log(y) is transcendental
(`foundations.md`, Transcendental values), and so is its product with the nonzero rational x. So the value is
never where a rounding changes.

**The enclosure.** Lemma Y at y gives l_lo <= log(y) <= l_hi, of one sign and with a width relative to |log y|.
The value is x times that interval, x exact, each end rounded outward and the ends exchanged for x < 0: the
product of an exact x and an interval that holds log(y) holds x log(y), and its width is relative to the value.
It is rounded once from one unit interval (`foundations.md`, Transcendental values, rounded from one unit
interval), raising `ReferenceUnavailableError` at the cap.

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

    L~ = log(y) within c ulps of its exact value,    out = fl(x L~),

with L~ a library value of C's precision with no exponent limit (within c 2**(1 - p_C) of log(y) relatively), the
product rounded in C, then the rounding to O; NaN for a NaN y and 0 for a zero x, before any step. The product's
rounding is to nearest with either tie and may be left out (`foundations.md`, Notation and Lemma V).

**It keeps the value.** The logarithm is one library value relative to its own exact value, and the product adds one
rounding; nothing is subtracted. |log y| is never below C's smallest normal number but at y = 1, for a C that holds
the operands' format, other than float8_e3m4 (`log.md`, Range), so away from y = 1 the library values with no
exponent limit are those in C's range. At y = 1 the exact value is 0 and L~ is 0: with no exponent limit, a library
value within c ulps of an exact 0 is 0, as the allowance is relative at any exponent. So the output there is a zero
and the tolerance is 0. PyTorch's forward in float32 and float64, and CUDA's and MPS's 16-bit kernels, which compute
in float32, are this chain, so they leave the model at no input; the CPUs' 16-bit kernels are not (below).

**MPS and flush to zero.** MPS always flushes, and Metal's kernel tests `x == 0` and then returns x itself. In
float32 a subnormal x reads as zero in the test and the kernel returns the stored x: (1.4e-45, 0.0) gives 1.4e-45
where the value is -inf (PyTorch 2.15.0, also for y = 0, -1, 1, 2, and 0.5). That is a move of the stored
operand behind a comparison that saw a zero, as `foundations.md`, Flush to zero, (c) treats a selection:
with `flush_to_zero=True`, where x (for grad_x, which is this operation at g, the operand g) may read as zero and y
is not NaN, the bounds also hold that stored operand, and for an uncertain operand the hull of its box's part below
the read threshold. Metal tests NaN y first and returns NaN, and grad_x's masked elements (x = 0 with y at or below
the mask's bound) stay +0. In bfloat16 the kernel returns a zero of x's sign (measured), the zero reading of
rule (a), with either zero accepted; float16 has no value below float32's read threshold. Without the option these
MPS outputs (float32's stored x, bfloat16's zero) are off. The sentences above that MPS's kernel is this chain hold
for x at or above the read threshold.

**The bounds.**

- For values x and y: L~ lies in Lemma Y's enclosure of log(y) with each end moved outward by c units of its own
  binade and narrowed to the values of C's precision (`foundations.md`, A library value over a positive range,
  including its power-of-two case; a negative range is
its mirror), and is 0 at y = 1. x L~ moves one way with L~, so it is taken at those two
  ends; Lemma 1 widens it for the rounding in C (made, or left out), and Lemma 3 gives the final rounding to O
  and the tolerance from the reference. The chain with L~ = log(y) and the rounding left out is the exact value,
  so the range holds the reference.
- For boxes (`foundations.md`, Results as inputs): log rises, so log(y) lies between the enclosure's lower end at
  y's lower end and its upper end at y's upper end, and L~ in that range widened the same way, each end at its
own binade and with the power-of-two case; a range that holds 0 (the box holds 1) keeps 0. x L~ over the box of x
and L~'s range is taken at
  its four corners (`foundations.md`, A step at the corners of its inputs' ranges), which holds the 0 of a zero x
  where x's box holds it. Then Lemma 1 and Lemma 3 as above.
- A y box that holds 0 or a negative value has no bound, as log's has none (`log.md`), and every flag is set. A
  stored non-finite operand gives the reference's special value.

**The normal answer.** fl_O(fl_C(x fl_C(log(y)))), each rounding to nearest even, with the special values above.

## `formula`

`xlogy_algorithm(formula=True)` is PyTorch's kernel as written, in the compute format: out = fl(x log(y)), log
within c ulps in the format's range, NaN for a NaN y and 0 for a zero x, as the chain of this library's operations
`log` and `multiply`, its range measured from the reference and not joined with it. Its steps are the default
model's. For float16 and bfloat16 operands CUDA's and Metal's kernels compute in float32 and round once, the
default compute format; the CPUs' kernels compute in the tensor's format, the logarithm rounded to it before the
product, which is the method with `compute=` the tensor's format.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g log(y),    grad_y = g x / y,

each summed over the copies that broadcasting made of the operand, in the operand's shape, as `divide.md`, The
backward, sums them. The CPUs' 16-bit setting below, `compute=<the tensor's format>`, is per copy: one C also sets the
format of the sum over the copies, which PyTorch accumulates in float32 for 16-bit tensors, so there it holds the
per-copy terms only and the sum is `sum.md`'s, in float32. The rest of this section is about one term.

**The reference.**

- grad_x is PyTorch's formula, xlogy(g, y), with +0 where x = 0 and y <= 0 (a -0 there is the other zero, accepted as
  at a tie): the forward's reference with g in x's place, so a zero g gives 0 at every y that is not NaN. At x = 0
  with y > 0 the function is linear in x and the derivative is log(y); at x = 0 with y <= 0 the derivative does not
  exist, and the reference follows PyTorch's 0.
- grad_y is the quotient of the exact product g x and y, a rational number, rounded exactly, ties included, as
  `divide` rounds a quotient (`divide.md`, The reference output), with `divide`'s special values: a zero y gives
  an infinity by the signs, and NaN where g x is a zero too.

**The default model.**

- For grad_x, D = log(y) is one library value: the model is fl(g D~), D~ within c ulps of log(y) with no exponent
  limit, the product rounded in C and then to O. That is the forward's model with g in x's place, with the forward's
  bounds. PyTorch's xlogy(g, y) is that chain in float32 and float64 and in CUDA's and Metal's 16-bit kernels; the
  CPUs' 16-bit grad_x rounds log(y) to the format first, which is `formula` with `compute=<the tensor's format>`
  (float16 g = -0.74560546875, y = 8.4453125: the CPU gives -1.58984375, one unit outside the default's
  -1.5908203125). The mask is the reference's: where x is 0 and y <= 0 the
  model is +0 (either zero accepted), and for an x box that holds 0 beside such a y the bounds are the hull of
  that 0 and the model's values at the box's nonzero part (NaN for y < 0 and an infinity for a zero y, as flags).
- For grad_y the derivative x / y is rational, so no library value stands for it: the model is a chain that
  keeps the value,

      q = fl(x / y),    grad_y = fl(g q),

  q rounded to C's precision with no exponent limit and the product rounded in C, each to nearest with either
  tie, made or left out, then the rounding to O. With both roundings left out it is the exact value, so its
  range holds the reference. Over boxes of x and of a y of one sign, x / y is taken at the corners, each end
  moved outward by half a unit of its own binade (`foundations.md`, A library value over a positive range; a
  negative range is its mirror); g q is taken at its four corners (`foundations.md`, A step at the corners of
  its inputs' ranges); Lemma 1 widens it for the rounding in C, and Lemma 3 gives the bounds. A y box that holds
  0 has no bound.

The normal answer is the chain with each rounding to nearest even, q with a 20-bit exponent field.

**`formula`** is PyTorch's backward as written (`derivatives.yaml`), tensor operations with their outputs in the
tensor's format: grad_x = xlogy(g, y) with 0 where x = 0 and y <= 0, the forward's `formula` with g in x's place,
and

    grad_y = fl(fl(g x) / y),

the chain of `multiply` and `divide`, measured from the reference and not joined with it. The product is formed
first, in the format's range: where g x overflows the quotient is an infinity (NaN at an infinite y), and where it
falls below the format's smallest normal number it loses bits, though g (x / y) may be a value the format holds
well. There the default reports PyTorch as off and this method holds it, with the infinity's flag where the product
may overflow (`foundations.md`, A chain past an infinite intermediate). With a Python float scalar operand (the
Scalar overloads) PyTorch's backward runs formulas that `held=` does not fully describe, and they are not covered:
grad_y multiplies g by the scalar x through `mul`'s Scalar path, which in float32 and float64 is `held=F`'s product
but in float16 and bfloat16 reads the scalar in float32 and rounds a float32 product once into F on the CPUs
(`BinaryOpsKernel.cpp`; CUDA inferred, MPS not read) (fl16(5
fl32(1/3)) = 1.6669921875 where held= gives 1.666015625); and grad_x's mask tests the scalar y as a double,
`other.toDouble() > 0.`, in every format, which differs from `held=` only where the cast moves y onto the bound
(float32 and narrower) or where y is NaN (every format: the test is false, so PyTorch gives 0 at x = 0, where
`held=` gives NaN) (float32 x = 0, y = 1e-50, g = 1: y reads as 0 and PyTorch, testing the
double, applies no mask and gives -inf). Read from `derivatives.yaml`, not measured.

## Held scalars

`xlogy_algorithm(held=H)` is the held pair of `foundations.md` (A scalar parameter, Held pairs): its scalar operand s,
a Python float or a floating-point array of shape () beside a floating-point array with dimensions, is read as s' =
fl_H(s), and the model above, or `formula` with it, runs on x and s'. Its bounds are measured from the reference at s
by Lemma 3, so the tolerance holds the scalar's rounding. An array s's gradient is the backward at (x, s'), in s's
format, with its copy sums. PyTorch 2.15.0's CPU beside a float16 or bfloat16 array is `formula` with compute the
array's format: a y of shape () cast to the array's format, H = the operands' format, forward and gradients; an x of
shape () cast so in the forward, and passed to `mul` as the second argument in the gradients, read in float32 (path
(1)), H = float32; each covering its outputs at 4096 elements and 0.3 as a float64 or float32 operand. Where H is the operands' format, a float64 operand reaches a bfloat16 array's format through float32 on every
platform (How a number reaches a 16-bit type, path (2)), H = (float32, the operands' format), and reaches float16 so on
Linux and Windows; at s = 1 + 2**-8 + 2**-30, where the two readings differ, that reading covers the same outputs
over 5 seeds.
