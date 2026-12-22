# negative, abs, sign, copysign, heaviside, signbit: proof

These six operations read or change the sign of each element. This file proves that the reference output of each
is the value itself, with nothing rounded, and that its bounds hold every correct implementation: with exact
inputs, with an earlier result as input, and under flush to zero. Every statement is about one output element,
whose operands are written x and y. F is the format of x, and an earlier result's element is a box [a, b]
(`foundations.md`, Results as inputs). The shared rules are in `foundations.md`, Exact-value operations.

## The reference output

- `negative(x)` is -x: x with its sign bit flipped, for a zero and an infinity too, and NaN for NaN. A complex x
  is negated part by part, each part a sign flip, so -(1 + 0i) is -1 - 0i. For a real x it is the proxy
  `multiply(x, -1)`, whose product is -x exactly, and `multiply.md` gives its tolerance, its normal answer, and its
  backward. An integer x follows `multiply.md`'s overflow rules, which act only at the least value of a signed
  format and at the nonzero values of an unsigned one.
- `abs(x)` is |x|: x with its sign bit cleared. abs(-0) is +0, abs(+-inf) is +inf, and abs(NaN) is NaN.
- `sign(x)` is -1 for x < 0, 0 for x = 0, and 1 for x > 0, in x's format. sign(+0) and sign(-0) are +0,
  sign(+-inf) is +-1, and sign(NaN) is 0 (`foundations.md`, NaN operands).
- `copysign(x, y)` is |x| with the sign bit of y. The sign is read from y's encoding, so y = -0 counts as
  negative, and a NaN y gives its own sign bit (`foundations.md`, NaN operands). A NaN x gives NaN.
- `heaviside(x, y)` is 0 for x < 0, y for x = 0 (either zero), and 1 for x > 0. heaviside(NaN, y) is 0
  (`foundations.md`, NaN operands), and a NaN y is returned only where x = 0: for x != 0 the result is 0 or 1.
- `signbit(x)` is the bool that is true where the sign bit of x's encoding is set: true for -0, for a negative
  infinity, and for a NaN whose sign bit is set.

**No rounding.** Flipping, clearing, or copying a sign bit gives a value of F whenever x is one, in a format with both
zeros and both signs of each value; in a format with no -0, a result of -0 (`negative(+0)`, `copysign(+0, -1)`) is
stored as its one zero (`foundations.md`, Exact-value operations, A result the output format does not hold). -1, 0,
and 1 are values of every float format here; heaviside returns 0, 1, or its operand y. So each reference is exact and
is stored as it is. The sign of a negated zero is defined by IEEE 754, the flipped sign, and is not a tie: the
reference for a +0 part is -0.

**Integer inputs.**

- `abs` and `sign` take integers, with the value above. |x| leaves a signed format only at its least value, where
  the existing wrap, error, and saturate rules apply (wrap returns the least value itself).
- `signbit` of an integer is x < 0.
- `heaviside` takes two operands of one integer format, as PyTorch requires, and returns 0, 1, or y in that
  format, exactly. It does not promote.
- Two operands of different formats: `copysign` promotes them as `multiply.md` promotes where one is floating
  point, as PyTorch does, and integer or bool operands give float32 (next bullet);
  `heaviside` needs one format, as PyTorch does, and raises TypeError otherwise (PyTorch 2.15.0 promotes only for `copysign`).
- `copysign` promotes integer operands to a float format, as PyTorch does (two integer operands give
  float32): each integer is read as
  `foundations.md`, Integers read in a floating-point format, reads it: an input with the value n and that
  section's radius, and the bounds are those of An earlier result as input below. They are valid and can be wider
  than any stored value gives.

**Complex inputs.** `negative` takes them. Complex `abs` and `sign` are not in this file.

## The tolerance

**Exact inputs.** No step rounds and there is no scalar parameter, so the bounds are the reference alone and the
tolerance is 0.

**An earlier result as input.** The stored value x' lies in [a, b], so the output is f(x') for some point of the
box, and the bounds are the image of the box (`foundations.md`, Lemma Im), measured from the reference by
Lemma 3:

- `negative`: [-b, -a], for each part of a complex x.
- `abs`: |x| is continuous, non-increasing below 0, and non-decreasing above it. With J = {0}, S([a, b]) is
  {|a|, |b|}, and 0 as well where a <= 0 <= b. The bounds are [min(|a|, |b|), max(|a|, |b|)] where the box does
  not hold 0, and [0, max(|a|, |b|)] where it does.
- `sign`: constant on each side of 0, with J = {0}, sign(0) = 0, sign(0-) = -1, and sign(0+) = 1. S([a, b]) is
  {sign(a), sign(b)}, with 0 where a <= 0 <= b, -1 where a < 0, and 1 where b > 0. The bounds are the least and
  the greatest of those, a range of integers that is one value unless the box holds 0.
- `copysign`, first operand: for a known sign s of y the function is s |x|, so its image in x is that of `abs`
  times s, with the jump set {0}. It is not monotone in x across 0, so the two ends alone do not bound it: for the
  box [-1, 2] and a positive y the ends give 1 and 2, and the value at 0 is 0.
- `copysign`, second operand: only y's sign bit is read. Where y is exact it is that bit. Where y is an earlier
  result whose box holds 0 (a <= 0 <= b), the stored value may be a zero of either sign or a value on either
  side, so both signs are possible and the bounds are [-m, m] with m the upper bound of `abs` on x's box. Where
  y's box lies on one side of 0 the sign is that side's.
- `heaviside`: in x it is constant on each side of 0 with J = {0}, so S holds 0 where a < 0, 1 where b > 0, and
  y where a <= 0 <= b. Where y is itself a box [c, d], its two ends stand for y. The bounds are the least and the
  greatest of the values held.
- `signbit`: false where a > 0, true where b < 0, and either where a <= 0 <= b, because a stored zero may have
  either sign. For an exact x it is the bit itself. The bounds are bool bounds (`foundations.md`, Bool results).

A stored value that the earlier result's flags allow (an infinity or a NaN) is one more value of the operand: its
image by the special values above joins the bounds or the flags. A NaN that may be stored leaves `signbit`, and
`copysign`'s sign, either.

**Flush to zero.** With `flush_to_zero`, an operand below R1's read threshold (`foundations.md`, Flush to zero between
formats) may be read as a zero of its sign, and a result below R2's threshold may be a zero (`foundations.md`,
Exact-value operations, Flush to zero, (a) and (b)). The operand has two readings, x and that zero, and the bounds are
the hull of the operation's values at them: `abs` and `copysign` hold 0 beside |x|, `sign` holds 0 beside +-1, and
`heaviside` holds y beside 0 or 1, and holds 0 beside such a y where x = 0. A flushed value keeps its sign bit, so
`signbit` and `copysign`'s second operand do not change. No float16 value is below the read threshold under the
default compute format, so nothing flushes there. Without the option none of this is in the bounds.

**What is not covered.**

- CUDA's float16 `signbit` of a NaN whose sign bit is set is false. The reference is the encoding's sign bit,
  true, and that output is not covered.
- `copysign`'s gradient in x at x = +-inf: PyTorch's formula gives NaN (result / x is inf / inf), where the
  reference is the limit of the derivative, +-grad (Backward below); that output is reported as off.
- A complex `negative` that returns +0 for a +0 part, as Windows's kernel does: IEEE 754 defines the negated
  zero's sign, so the reference carries it; `covers()` judges values, and +0 and -0 are both 0, so that output is
  covered, and the kernel's sign is a deviation the support row states.

## The normal answer

`normal()` is the reference: the default model has no rounding and no scalar parameter. With flush to zero it is
the operation at the operands as R3 reads them (`foundations.md`, Flush to zero between formats).

## Backward

A broadcast operand's gradient is summed over its copies (`foundations.md`, Gradients of exact-value
operations), with `sum.md`'s model; each statement below is per copy.

The rules are those of `foundations.md`, Gradients of exact-value operations.

- `negative`: `multiply.md`'s backward, -grad; for a complex x, each part negated.
- `abs`: the derivative is sign(x) for x != 0 and does not exist at 0. PyTorch's formula multiplies: the gradient
  is the product grad * sign(x), exact, with IEEE 754's values. At x = +-0, and at a NaN x, where sign is 0, it is
  grad * 0: a zero with `grad`'s sign for a finite `grad`, and NaN for an infinite one.
- `sign`: the derivative is 0 for x != 0 and does not exist at 0. The gradient is +0 everywhere, selected, not
  multiplied.
- `copysign`: in x the derivative of s |x| is 1 where the sign bits of x and y agree and -1 where they differ, for
  x != 0, and the gradient is the product of `grad` with that factor. At x = +-inf it is the same factor, the
  limit of the derivative; PyTorch's formula gives NaN there (result / x is inf / inf), which is reported as off,
  as `silu.md` treats a limit. At x = 0 the derivative does not exist and the factor is 0, PyTorch's value, so
  the gradient is grad * 0. At a NaN x it is NaN. In y the gradient is +0.
- `heaviside` and `signbit` have no backward.

**An uncertain input.** Where x's box holds 0, the bounds of the gradient of `abs` and of `copysign` are the hull
of -grad, grad * 0, and grad, the derivative's values on the pieces the box meets and at 0 itself. Where
`copysign`'s sign may be either, they are the hull of -grad and grad, with grad * 0 where x's box holds 0. A
stored value that the operand's flags allow (a NaN, an infinity) is one more value of the operand, and the
exact-input rule for it joins the bounds and the flags: a possible NaN x adds grad * 0 for `abs` and NaN for
`copysign`.
