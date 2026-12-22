# comparisons and classifications: proof

This file covers the comparisons `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`, and
`isunordered`, and the classifications `isnan`, `isinf`, `isfinite`, `isposinf`, `isneginf`, `isnormal`,
`issubnormal`, and `isinteger`. Each returns a bool. It proves that the reference is the truth value at the
operands themselves, and that the bool bounds hold every correct implementation: with exact inputs, with a scalar
operand, with an earlier result as input, and under flush to zero. Every statement is about one output element
after broadcasting, with operands x and y. An earlier result's element is a box [a, b] (`foundations.md`, Results
as inputs). The shared rules are in `foundations.md`, Exact-value operations and Bool results.

## The reference output

**Comparisons.** Two values that are not NaN are compared as real numbers extended by the infinities: +0 and -0
are equal, -inf is below every finite value, and +inf above. The values are compared as they are, so the
reference rounds nothing. With a NaN operand every comparison is false, but `not_equal`, which is true
(`foundations.md`, NaN operands). `isunordered(x, y)` is true exactly where x or y is NaN.

**Classifications**, for a value x of a float format with smallest normal exponent emin:

- `isnan`: x is NaN;
- `isinf`: x is +inf or -inf; `isposinf`: x is +inf; `isneginf`: x is -inf;
- `isfinite`: x is neither an infinity nor NaN;
- `isnormal`: x is finite and |x| >= 2**emin;
- `issubnormal`: 0 < |x| < 2**emin;
- `isinteger`: x is finite and x = trunc(x).

Each is a property of the value, read with no arithmetic.

**Integer inputs.** Integers are compared as integers. An integer is finite, so `isnan`, `isinf`, `isposinf`,
`isneginf`, and `issubnormal` are false, `isfinite` and `isinteger` are true, and `isnormal` is x != 0.

**Complex inputs.** `equal` is true where both parts are equal, and `not_equal` is its negation. `isnan` is true
where either part is NaN, `isinf` where either part is an infinity, and `isfinite` where both parts are finite.

## The tolerance

A bool result's bounds are `low` and `high`, its tolerance is `high - low`, 0 or 1, and `covers()` accepts an
output between them (`foundations.md`, Bool results).

**Exact inputs.** The truth value is decided by the values, so `low` = `high` = the reference and the tolerance
is 0.

**A scalar operand of a comparison** only selects (`foundations.md`, A scalar parameter, (a)). The reference compares
with the scalar s as given. The default model reads s' = fl_F(s), with F the tensor's format whatever the compute
format is. The comparison's `held=H` (`less(x, s, held=H)`) names another reading, s' = fl_H(s), with H a format or
a sequence of formats: a device
that converts the scalar to a 16-bit format through float32 is held=("float32", F); how each device reads a comparison's scalar was
measured on PyTorch 2.15.0 on the macOS arm64 CPU and MPS and the Linux arm64 CPU and CUDA, and 2.14.1 on the Windows x86 CPU. A comparison of x with a
threshold changes its value only as the threshold passes x, so the comparison with s and the one with s' agree for
every x that does not lie between s and s' (ends included), and the bounds are the reference there. For an x between
them the result may be either. At x = float32(0.1), which is above 0.1, `greater(x, 0.1)` is true by the reference and
false with s', and the bounds hold both. Where x is an earlier result, the scalar is an operand with the box [min(s,
s'), max(s, s')], and the bounds are those of two boxes below (`foundations.md`, A scalar parameter, An uncertain x).

An integer scalar beside an integer tensor is not rounded and has no gap: the comparison is decided exactly, so x <
300 on uint8 is true everywhere. PyTorch 2.15.0's CPU wraps such a scalar into the format first (x < 300 on uint8
compares with 44, so [1, 255] gives [True, False]); that output is not covered. A float scalar beside a bool or
integer tensor follows `foundations.md`, Integers read in a floating-point format, with F = float32: the integers
are read with that section's radius, and the scalar has rule (a)'s gap in float32. `equal(x, 16777216.0)` at the
int64 x = 16777217 is "either".

**An array of shape () beside one with dimensions** is converted into the promoted format, as PyTorch converts a
0-d tensor (measured on PyTorch 2.15.0's macOS CPU and MPS). An integer one of
another integer format is converted with wrap, its value the format's value congruent to it modulo 2**w (an earlier
result's box with it, `conversion_integer.md`), and the comparison is that value's: `equal` of int8 44 and int16 300
of shape () is true. A floating-point one of a format F does not hold is a scalar operand above, which only selects:
its value is the reference's, and the bounds also hold the comparison with its reading in F. An earlier result
there is the box [a, b] joined with [fl_F(a), fl_F(b)] (through `held`), a reading past the overflow threshold
adding its infinity: rounding to nearest is monotone, so every reading of a value of [a, b] lies between fl_F(a)
and fl_F(b). Beside a complex operand of `equal` or `not_equal` each part is so read, F the parts'
format: `equal` of complex64 1e-8 + 0i and complex128 1e-8 of shape () holds true, as PyTorch reads the latter as
complex64.

**An earlier result as input.** The stored values lie in the boxes [a_x, b_x] and [a_y, b_y], and the bounds hold
the truth value at every pair of points (`foundations.md`, Lemma Im, A discrete output):

- `less`: true where b_x < a_y, false where a_x >= b_y, and either elsewhere. `greater` is `less` with the
  operands exchanged.
- `less_equal`: true where b_x <= a_y, false where a_x > b_y, and either elsewhere. `greater_equal` is
  `less_equal` with the operands exchanged.
- `equal`: true where both boxes are the same single point, false where the boxes do not meet, and either
  elsewhere. `not_equal` is its negation.

*Proof.* If b_x < a_y, every pair has x' <= b_x < a_y <= y'. If a_x >= b_y, every pair has x' >= y'. Otherwise
the pair (a_x, b_y) has x' < y' and the pair (b_x, a_y) has x' >= y', so both values occur. `less_equal` is the
same with the strict and weak orders exchanged. Two boxes that are one common point hold only equal pairs; two
that do not meet hold only unequal pairs; otherwise they share a point, which gives an equal pair, and one of them
holds a second point, which gives an unequal one. []

A stored value that the earlier result's flags allow is one more value of the operand: an infinity is compared as
an end beyond every finite value, and a possible NaN adds the NaN operand's value (false, or true for `not_equal`
and `isunordered`). `isunordered` is false where neither operand may be NaN.

For a classification, let V be the values the stored element may take: the finite values of its box, and each
infinity and NaN its flags allow. `low` is true where the property holds for every member of V, and `high` where
it holds for some member. On the finite values of a box [a, b]:

- `isnan`, `isinf`, `isposinf`, and `isneginf` are false, and `isfinite` is true;
- `isnormal` is true on all of them where a >= 2**emin or b <= -2**emin, false on all of them where
  -2**emin < a and b < 2**emin, and either elsewhere;
- `issubnormal` is true on all of them where the box lies inside (0, 2**emin) or inside (-2**emin, 0), false on
  all of them where a >= 2**emin, b <= -2**emin, or a = b = 0, and either elsewhere;
- `isinteger` is true where a = b is an integer, false where the box holds no integer, and either elsewhere.

Each follows from the definition, with the boundaries 0 and +-2**emin as the set J of Lemma Im. The bullets take
the box's real values, so they may be wider than the rule above where every value of the format in the box has the
property, or none has (`isinteger` on a float32 box inside [2**24, M]): "either" there is valid and not tight.

**Flush to zero.** With `flush_to_zero`, an operand below R1's read threshold (`foundations.md`, Flush to zero
between formats) may be read as a zero of its sign (`foundations.md`, Exact-value operations, Flush to zero, (a)).
The bounds hold the truth value at both readings: a comparison of such an x with 0 may be either, and `issubnormal`
of it may be either. A scalar operand whose reading is below the read threshold has the zero reading too
(`foundations.md`, A scalar parameter): float32 `greater(0.0, -1e-40)` may be false. No float16 tensor
value is below the read threshold under the default compute format, so no tensor value flushes there; a scalar read
in float32 (held="float32") still may. Without the option the bounds hold the stored value's reading only.

**Integer operands beside floating-point ones.** The reference compares the integer and the float as the values
they are. An implementation first converts the integer to the float format, rounding it where the format does not
hold it. The integer is then an input with the value n and the radius of `foundations.md`, Integers read in a
floating-point format, and the bounds are those of two boxes above. They are valid and can be wider than any
stored value gives.

## The normal answer

`normal()` is the reference. With a scalar operand it is the comparison with s' (`foundations.md`, A scalar
parameter), so `normal()` of `greater(x, 0.1)` at x = float32(0.1) is false where the reference is true.

## Backward

A comparison and a classification return a bool and have no backward (`foundations.md`, Gradients of exact-value
operations).
