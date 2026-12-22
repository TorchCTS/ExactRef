# maximum, minimum, fmax, fmin, clip, fdim: proof

These operations return one of their operands, chosen by a comparison (`fdim` returns a difference or zero). This
file proves that each reference is exact, and that the bounds hold every correct implementation: with exact
inputs, with a scalar operand or bound, with an earlier result as input, and under flush to zero. Every statement
is about one output element after broadcasting, with operands x and y (for `clip`: x, lo, and hi). Operands of
different formats are promoted to one that holds both values exactly, as in `multiply.md`. An earlier result's
element is a box [a, b] (`foundations.md`, Results as inputs). The shared rules are in `foundations.md`,
Exact-value operations.

## The reference output

- `maximum(x, y)` is the larger of x and y, and `minimum(x, y)` the smaller. A NaN operand gives NaN.
- `fmax(x, y)` and `fmin(x, y)` are the same on two numbers. With one NaN operand they return the other operand,
  and NaN only when both are NaN (`foundations.md`, NaN operands). For a signaling NaN operand the reference is
  the same and `may_be("nan")` is set.
- `clip(x, lo, hi)` is min(max(x, lo), hi); either bound may be absent, which leaves `maximum(x, lo)` or
  `minimum(x, hi)`. Where lo > hi the result is hi. A NaN x or a NaN bound gives NaN.
- `fdim(x, y)` is x - y where x > y, +0 where x <= y, and NaN where an operand is NaN.

**No rounding.** `maximum`, `minimum`, `fmax`, `fmin`, and `clip` return one of their operands, a value of the
promoted format, so the reference is that value as it is. Infinities are ordered as the real line extended by them
orders them. A scalar operand or bound that is the result is `convert_float_format` of the given number into the
output format, with that operation's reference, model, and settings (`foundations.md`, A scalar parameter, A
scalar that is the result).

**Zeros of opposite sign.** Where the operands the result is chosen from are +0 and -0, the reference is IEEE
754-2019's value (+0 for a maximum, -0 for a minimum) and the bounds hold both zeros (`foundations.md`, Zeros of
opposite sign at a tie). For `clip` that is a zero x beside a zero bound of the other sign.

**`fdim`** is C99's function: where x > y, the exact difference x - y rounded once, with `subtract.md`'s
reference; where x <= y, +0. The comparison is of the operands themselves, so two equal infinities give +0, not
the NaN of inf - inf, and +inf beside a finite or negative infinite y gives +inf. Where x > y the exact difference
is positive, and its rounding is positive or, past the format's largest value, follows the overflow rule.

**Integer inputs.** `maximum`, `minimum`, `fmax`, `fmin`, and `clip` take integers and return the chosen integer.
A scalar lower bound of an integer `clip` below the format's range, or an upper bound above it, changes no element and
is first saturated to the range: `clip(x, -3, 7)` on uint8 is min(max(x, 0), 7), PyTorch 2.15.0's measured value. A
lower bound above the range or an upper bound below it would give values the format does not hold, and raises
ValueError, as PyTorch 2.15.0 raises RuntimeError (`clip(x, 300, 400)` on uint8). An integer bound or operand of
shape () of another integer format is read in the array's format with wrap, as PyTorch converts a 0-d tensor; it is
then an operand of that format. `fdim` takes integers: the
exact x - y where x > y and 0 elsewhere, in the integer format with the existing wrap, error, and saturate rules.
A float scalar beside a bool or integer tensor gives float32, and the integers are read as Mixed operands says; the
scalar then has the gap of A scalar operand or bound with F = float32. An integer or bool scalar operand of
`maximum` or `minimum` beside an integer array is that integer exactly, and must be a value the format holds: one
that does not fit raises ValueError. An integer scalar beside a bool array gives int64, the array read as 0 and 1,
as `logical.md` has it for `where`; a bool scalar beside a bool array gives bool. Only `clip`'s bound is saturated.

**Mixed operands.** An integer operand beside a floating-point one is read as `foundations.md`, Integers read in
a floating-point format, reads it: an input with the value n and that section's radius. Where the integer is the
result and the float format does not hold it, the reference is the integer rounded once: `maximum` of the int64
16777217 and the float32 0.0 is 16777216. Those bounds are valid and can be wider than any stored value gives.

## The tolerance

**Exact inputs.** For the five selections on array operands of one format nothing rounds, so the tolerance is 0
(mixed integer and float operands are read as Mixed operands says; a result that is a scalar bound the format
does not hold has `convert_float_format.md`'s tolerance), and `covers()` also accepts the
other zero at a tie of zeros and, for `fmax` and `fmin` with a signaling NaN operand, NaN. `fdim` has the tolerance
of `subtract.md` where x > y, its one rounding, and 0 where x <= y.

**A scalar operand or bound** of `maximum`, `minimum`, or `clip` only selects (`foundations.md`, A scalar parameter,
(a)). The reference uses the scalar s as given. The default model reads s' = fl_F(s), with F the tensor's format
whatever the compute format is, and the operation's `held=H` (`maximum(x, s, held=H)`) names another reading,
s' = fl_H(s). `maximum`, `minimum`,
and `clip` are continuous and non-decreasing in every operand, so by Lemma Im in the parameter over the interval
between s and s', the bounds run from the operation at the smaller of s and s' to the operation at the larger. For
an element whose value is x under both readings the bounds are the reference. An element whose result is the scalar
has `convert_float_format.md`'s bounds for it, joined with the held reading, and an x between s and s' (ends
included) holds x and the scalar's two readings. Where x is an earlier result, the scalar is an operand with the box
[min(s, s'), max(s, s')] beside x's box (`foundations.md`, A scalar parameter, An uncertain x), and the bounds are
those of An earlier result as input with that box. Where the result may be the scalar, `convert_float_format.md`'s
bounds of it join too, as for an exact x (float16 `maximum(x, s)` with s = 1 + 2**-11 + 2**-30 and x's box [0, 0.5]
holds 1.0, s through float32). H is a format or a sequence of formats; a device that converts the scalar to a 16-bit
format through float32 is held=("float32", F).

**An earlier result as input.** max and min are non-decreasing in each operand, and so is min(max(x, lo), hi) in
x, lo, and hi. A function that is non-decreasing in each operand takes its least value over a product of boxes at
the lower ends and its greatest at the upper ends (`foundations.md`, Lemma Im, Several operands, with no jump).
So the bounds are:

- `maximum` and `fmax`: [max(a_x, a_y), max(b_x, b_y)];
- `minimum` and `fmin`: [min(a_x, a_y), min(b_x, b_y)];
- `clip`: [min(max(a_x, a_lo), a_hi), min(max(b_x, b_lo), b_hi)];
- `fdim`: the exact value max(x - y, 0) is continuous, non-decreasing in x, and non-increasing in y, so over the
  boxes it lies in [max(a_x - b_y, 0), max(b_x - a_y, 0)]. The output at a stored pair is `subtract.md`'s model at
  that pair where the difference is positive (in a format narrower than float32, the difference rounded in float32
  and then to the format, or rounded once), and each case is monotone in the exact difference and keeps 0. So the
  bounds run from the lowest of the model's cases at the lower end to the highest of them at the upper end, and a
  box's bounds are never narrower than a point's.

For the five selections both ends are attained, at the stored values equal to those ends. A stored value that an
earlier result's flags allow (an infinity or a NaN) is one more value of that operand: for `maximum`, `minimum`,
`clip`, and `fdim` a possible NaN sets the NaN flag; for `fmax` and `fmin` it adds the other operand's box to the
bounds, and NaN only where both may be NaN.

**Flush to zero.** With `flush_to_zero` (`foundations.md`, Exact-value operations, Flush to zero):

- (a) an operand below R1's read threshold (`foundations.md`, Flush to zero between formats) has two readings,
  itself and a zero of its sign, and the bounds are the hull of the operation's values at those readings;
- (b) a result below R2's threshold may be a zero;
- (c) where the largest reading among the operands of a selection step is a zero (the smallest, for a minimum),
  the stored value of any operand that reads as a zero may be returned, so the bounds hold the least to the
  greatest of those operands; tensor-bound `clip` takes its max step and then its min step, so
  `clip(-2**-140, 2**-140, 1)` in float32 may return -2**-140. This covers `maximum`, `minimum`, `fmax`,
  `fmin`, and `clip` with tensor bounds, and a selection against a scalar bound (`clip` with scalar bounds:
  `clip(-2**-140, min=2**-141)` may return -2**-140; `piecewise.md` for `relu`, `relu6`, and `hardtanh`). That
  case is derived from the kernels' selection code (`std::max` on the CPUs, `c10::metal::max` on MPS), not
  measured on x86.

No float16 value is below the read threshold under the default compute format, so nothing flushes there. Without
the option none of these is in the bounds.

**What is not covered.**

- PyTorch 2.14.1's integer `clip` converts a scalar bound with a checked conversion (`Scalar.to`, CPU
  TensorCompareKernel.cpp): a negative bound into an unsigned format wraps where its magnitude is within the
  format's largest value (on uint8, -3 becomes 253, and -255 to -1 wrap), and every other bound outside the format
  raises (on uint8, -256 and 300; on int8, 200). The reference saturates a bound that changes nothing, as PyTorch
  2.15.0 does; 2.14.1's wrapped bound is not covered.
- PyTorch 2.14.1's gradient of `fmax` and `fmin` at a NaN operand (Backward).

## The normal answer

`normal()` is the default model with every step rounded to nearest. Without a scalar it is the reference. With a
scalar it is the operation at s' (`foundations.md`, A scalar parameter). `fdim`'s is `subtract.md`'s normal
answer where x > y, and +0 elsewhere.

## Backward

Each gradient but `fdim`'s selects `grad`, `grad / 2`, or +0 by a mask (`foundations.md`, Gradients of exact-value
operations): a masked element is +0 whatever `grad` is. It is summed over the copies that broadcasting made of the
operand (`foundations.md`, Gradients of exact-value operations, the broadcast sum). The masks, with
PyTorch's values where the derivative does not exist:

- `maximum`: x receives `grad` where x > y, `grad / 2` where x = y, and 0 where x < y; y the mirror. `minimum`
  is the same with the order reversed. Where an operand is NaN neither comparison of PyTorch's formula holds, and
  both operands receive `grad`.
- `fmax`: x receives `grad` where x > y or y is NaN, and `grad / 2` where x = y; y receives `grad` where x < y, or
  where x is NaN and y is not, and `grad / 2` where x = y. So `grad` goes to the operand the forward returns, and
  to x where both are NaN. `fmin` is the same with the order reversed. That is PyTorch 2.15.0's formula. PyTorch
  2.14.1's gives `grad` to both operands when either is NaN, and that output is not covered.
- `clip` with scalar bounds: x receives `grad` where lo < x < hi and 0 elsewhere. At a bound the derivative does
  not exist; the reference is 0, and the bounds hold 0 and `grad` where the other bound does not already exclude x
  (the masks are x > lo and x < hi, in that order): with lo < hi at either bound, and with lo = hi at the bound.
  With lo > hi no x passes both masks, so a finite x receives exactly 0. With one bound it is `grad` where x > lo,
  or where x < hi. A NaN x receives 0, and its bounds hold 0 and `grad`.
- `clip` with tensor bounds: x receives 0 where x < lo or x > hi, `grad / 2` where lo < hi and x equals a bound,
  and `grad` elsewhere. Where lo < hi, lo receives `grad` where x < lo and `grad / 2` where x = lo, and hi
  receives `grad` where x > hi and `grad / 2` where x = hi. Where lo > hi the result is hi at every x but a NaN,
  where it is NaN: hi receives `grad` and lo nothing, at a NaN x too, and x receives 0, but `grad` at a NaN x, whose
  comparisons fail. Where lo = hi, lo receives `grad` only where x < lo, and hi only where x > hi. Where a
  bound is NaN that bound's comparisons fail (`FunctionsManual.cpp`, `clamp_backward`, inactive = x < lo or x > hi):
  x receives 0 where it is beyond the other, non-NaN bound and `grad` elsewhere (both bounds NaN: `grad`), and both
  bounds 0. `clip(2, NaN, 1)` gives x the gradient 0. With one tensor bound
  `clip` is `maximum` or `minimum`, NaN operands included.
- `fdim` is not a pure selection, and is stated on its own: the derivative is 1 in x and -1 in y where x > y, and
  0 in both where x < y. So x receives `grad` and y
  receives -`grad` where x > y, and both receive 0 where x <= y. At x = y the derivative does not exist; the
  reference is 0, the value of the definition's branch for x <= y, and the bounds hold 0 and the value for x > y.
  Where an operand is NaN the value is NaN, and both operands receive NaN.

`grad / 2` is one division by 2 rounded once, exact unless `grad` is an odd multiple of the format's
smallest subnormal value, so with exact inputs every
gradient above has the tolerance 0 away from that rounding tie and from the kinks whose bounds hold 0 and `grad`
(a scalar bound of `clip`, `fdim` at x = y, an x between s and s'), or `sum.md`'s where copies are summed.

**An uncertain input.** A tie of two operands is possible where their boxes meet, and a scalar bound's kink where
x's box holds the bound, or where x lies between the bound's two readings s and s' (ends included). There the
gradient's bounds are the hull of the mask's values on both sides and at the point itself: 0, `grad / 2` where a tie
splits, and `grad` (for `fdim`'s y, 0 and -`grad`). A stored value that an operand's flags allow (a NaN, an
infinity) is one more value of that operand, and the exact-input rule for it joins the bounds: a possible NaN
operand of `maximum` adds `grad` for both operands.
