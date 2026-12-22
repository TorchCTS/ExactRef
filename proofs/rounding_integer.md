# floor, ceil, trunc, round, round_half_away_from_zero, frac, modf: proof

These operations round each element to an integer, or return what the rounding leaves. This file proves that each
reference is exact, and that the bounds hold every correct implementation: with exact inputs, with an earlier
result as input, and under flush to zero. `round` with `decimals` rounds to a multiple of a power of ten; its
reference, its default model, and its named method are in the section `round` with `decimals`. Every statement is
about one element x of a float format F with precision p. An earlier result's element is a box [a, b]
(`foundations.md`, Results as inputs). The shared rules are in `foundations.md`, Exact-value operations.

## The reference output

- `floor(x)` is the largest integer at most x, and `ceil(x)` the smallest integer at least x.
- `trunc(x)` is the integer part of x: floor(x) for x >= 0 and ceil(x) for x < 0.
- `round(x)` is the integer nearest x, and the even one where x is halfway between two (IEEE 754's
  roundToIntegralTiesToEven).
- `round_half_away_from_zero(x)` is the integer nearest x, and the one further from zero where x is halfway (C's
  `round`; IEEE 754's roundToIntegralTiesToAway).
- `frac(x)` is x - trunc(x).
- `modf(x)` is the pair (x - trunc(x), trunc(x)), both with x's sign.

**Lemma Ri (the rounded integer is a value of F).** Let g be any of the five roundings to an integer, and let
F's largest finite value be at least 2**(p - 1). For a finite x of F, g(x) is a value of F, but for the sign of a
zero in a format with no -0.

*Proof.* If |x| >= 2**(p - 1), x is a multiple of its unit in the last place, which is at least 1, so x is an
integer and g(x) = x. Otherwise |x| < 2**(p - 1), and g(x) is an integer of magnitude at most 2**(p - 1), since
that bound is itself an integer and each g moves x no further than the next integer. Every integer of magnitude
at most 2**(p - 1) has at most p bits and is within F's range by the condition, so it is a value of F. []

Where F's largest value is below 2**(p - 1) (float8_e3m4: ceil(15.5) = 16 is past 15.5), or F has no -0
(ceil(-0.5)), the result is stored by the format's rules (`foundations.md`, Exact-value operations, A result the
output format does not hold).

**Lemma Rf (the fraction is a value of F).** For a finite x of F, x - trunc(x) is a value of F.

*Proof.* Let u be x's unit in the last place. If u >= 1, x is an integer and the difference is 0. Otherwise x and
trunc(x) are multiples of u (trunc(x) is an integer and u is a power of two below 1), so the difference d is a
multiple of u. It has x's sign or is 0, and |d| <= |x|. A multiple of u of magnitude at most |x| has at most p
significant bits at x's exponent or below, so it is a value of F. []

So every reference is exact and is stored with nothing rounded.

**Special values.**

- An infinity is returned by the five roundings, and a NaN gives NaN.
- A zero result takes x's sign, as IEEE 754's roundToIntegral operations give: ceil(-0.5), trunc(-0.5), and
  round(-0.4) are -0, and floor, ceil, trunc, and round of +-0 are +-0.
- `frac` follows IEEE 754's subtraction: frac(-2.0) and frac(-0) are +0 (-0 when rounding toward -inf), the
  difference of two equal values, and frac(+-inf) is inf - inf, NaN.
- `modf` follows C: both outputs carry x's sign, so its fractional part of -1.0 is -0.0, and modf(+-inf) is
  (+-0, +-inf). Its fractional part differs from `frac` only in the sign of a zero, and at an infinity.

**Integer inputs** are returned unchanged by `floor`, `ceil`, `trunc`, and `round`. `round` with `decimals` d on
integers is the identity for d >= 0. For d < 0 it is the multiple of 10**-d nearest x, the even multiple at a
tie, an exact integer, in the integer format with the existing wrap, error, and saturate rules where it leaves
the format. On integers `round_half_away_from_zero` is the identity, `frac` is 0, and `modf` is (0, x).

## The tolerance

**Exact inputs.** Nothing rounds and there is no scalar parameter, so the tolerance is 0.

**An earlier result as input.** The stored value lies in the box [a, b], and the bounds are the image of the box
(`foundations.md`, Lemma Im), measured from the reference by Lemma 3.

- The five roundings are non-decreasing step functions, so f(a) <= f(y) <= f(b) for every y in the box: the
  bounds are the images of the two ends. They are equal unless the box holds a point where the rounding steps.
- `frac` is continuous with slope 1 between consecutive integers and at 0, and jumps at every other integer j:
  frac(j) = 0; for j > 0, frac(j-) = 1 and frac(j+) = 0; for j < 0, frac(j-) = 0 and frac(j+) = -1. The bounds
  are the least and greatest of S([a, b]) with J the nonzero integers in the box. Where the box holds more than
  three of them, the whole range stands in: [0, 1) on the positive side, (-1, 0] on the negative, and (-1, 1)
  across 0 (`foundations.md`, Lemma Im, Many jumps); that form is valid and can be wider than the image. `frac`'s
  value is a value of F with no rounding (Lemma Rf), so a limit of 1 or -1 that is not attained, and that no
  attained member of S equals, is moved to the value of F next to it inside the range.
- `modf`: its fractional part has `frac`'s bounds and its integer part `trunc`'s.

A stored value that the earlier result's flags allow maps by the special values: an infinity stays one through
the roundings and gives NaN through `frac`, and a NaN gives NaN. For `modf` a stored infinity gives the integer
part that infinity and the fractional part a zero of its sign, not `frac`'s NaN.

**Flush to zero.** With `flush_to_zero`, an x below R1's read threshold (`foundations.md`, Flush to zero between
formats) may be read as a zero of its sign, and a result below R2's threshold may be a zero (`foundations.md`,
Exact-value operations, Flush to zero, (a) and (b)). x has two readings, itself and that zero, and the bounds are the
hull of the operation's values at them: `floor` of such a negative x holds -1 and 0, `ceil` of a positive one holds 1
and 0, and `frac` holds x and 0. No float16 value is below the read threshold under the default compute format, so
nothing flushes there. Without the option none of this is in the bounds.

## The normal answer

`normal()` is the reference. With flush to zero it is the operation at x as R3 reads it (`foundations.md`, Flush
to zero between formats).

## Backward

The five roundings have the derivative 0 away from the points where they step and none at those points. Their
gradient is +0 everywhere, selected and not multiplied (`foundations.md`, Gradients of exact-value operations),
also on a box and for a stored infinity or NaN.

`frac` has the derivative 1 away from the nonzero integers and none at them. Its gradient is `grad` itself
everywhere, PyTorch's value, also on a box and for a stored value that the operand's flags allow. `modf`'s
fractional part gives `grad` and its integer part +0.

## `round` with `decimals`

For an integer d != 0 write D = 10**|d|, an exact integer, and rne for rounding to the nearest integer with ties
to even.

**The reference** is the multiple of 10**-d nearest x, the even multiple at a tie, rounded once to the output
format O:

    d > 0:  q = rne(x D) / D,        d < 0:  q = rne(x / D) D.

x is an integer N times a power of two, so x D and x / D are fractions of integers, and rne of a fraction n / m
(m > 0) is decided by integers alone: k = floor(n / m) and the sign of 2 (n - k m) - m, with k's parity at a tie.
For d < 0, q is an integer. For d > 0, q is a fraction of integers, and its rounding to O is decided by the sign
of an integer, ties included, as `divide.md` decides a quotient. Where |q| is past O's largest value the rounding
follows O's overflow rule (`foundations.md`, Lemma 3). A zero result takes x's sign, as the rounding to an integer
does. An infinity is returned, and a NaN gives NaN.

**Far values of d.** Past the thresholds below D is not formed; below them the default is the chain, whether or not
the answer is known element by element. Write x = N 2**e with N an integer. For d > 0 with d + e >= 0, x D is an
integer, so q = x; that holds for every x of C once d >= 149 in float32 and every narrower named format, and d >=
1074 in float64. For d < 0 with 10**|d| > 2 |x|, q is the zero of x's sign; that holds for every finite x once |d|
>= 39 in float32 and every narrower named format, and |d| >= 309 in float64. Past those thresholds the default model
is the reference itself, with tolerance 0.

**The default model** is the chain that keeps the value, with the exact power D, which is finite for every d
below those thresholds. C is
the compute format (the tensor's format in float32 and float64, and float32 in every format narrower than float32):

    d > 0:  t = fl*(x D),  n = nearbyint(t),  w = n / D;
    d < 0:  t = fl*(x / D),  n = nearbyint(t),  w = n D.

fl* rounds to C's precision to nearest even with no exponent limit, nearbyint is `round` above, exact by Lemma Ri,
and w is rounded by fl* and then into O (one rounding where C is O, but for a w subnormal in O). For an exact x
every step has one value, so the chain gives one value v. The bounds are that value joined with the reference, as
`silu.md`'s default chain is, and the tolerance is |v - ref| (`foundations.md`, Lemma 3).

**`round_algorithm(formula=True)`** is PyTorch's sequence as written, measured from the reference and not joined
with the default: the same steps with every rounding in C's own range, and with the constant c the kernel holds
in place of D. The kernel casts the double `pow(10, |d|)` to C:

- for |d| <= 22, 10**|d| is a double, and c = fl_C(D), correctly rounded (on CUDA with `compute=` a 16-bit format
  the host cast goes through float32, How a number reaches a 16-bit type, which equals fl_C(D) for every such d);
- for |d| >= 23 the kernel's `pow` is a library value, and the method takes c as the cast of a value within
  `pow`'s `ulps` of D;
- where D is past C's largest value (|d| >= 39 in float32 and with the compute format bfloat16, |d| >= 309 in
  float64, and |d| >= 5 with the
compute format float16), c is an
  infinity, and IEEE 754 gives the rest: for d > 0, x c is an infinity, or NaN at x = 0, and inf / inf is NaN;
  for d < 0, x / c is a zero and 0 * inf is NaN. An infinite x gives inf / inf, NaN as well. So the
  method's value is NaN for every x there.

For a finite c:

- For d > 0, x c overflows to an infinity where |x c| is past C's largest value, and inf / c is an infinity: the
  method's bounds there are that infinity, IEEE 754's value, where the reference is finite. In float32 with d = 2
  that is above 3.4e36. The default has no exponent limit, so it gives a value at or next to x there and reports
  the infinity as off.
- For d < 0 and c = D (C holds 10**|d|), the method and the default give the same values. *Proof.* c is at
  least 10, so x / c does not overflow, and fl*(x / c) differs from the rounding of x / c in C's range only where
  |x / c| is below C's smallest normal number. Both values are then below 1 / 2 in magnitude with x's sign, so
  nearbyint gives the zero of that sign for both. In the last step n c is 0 or at least 1 in magnitude, so no
  rounding of it is subnormal, and where it is past C's largest value the method gives an infinity and the
  default's rounding into O overflows as well. []
- Where c is not D, the two differ wherever the constant's rounding moves a step, and only the method holds the
  kernel's value.
- CUDA's kernel computes the 16-bit formats in the tensor's format, not in float32: `tolerance(compute=<the tensor's
  format>)` with this method. The default does not hold it: float16, d = 2, x = 0.005001068115234375 gives 0.0
  there, where the reference is 0.01000213623046875 (at d = 2, 1,297 positive float16
values with a finite output, and the 6,881 from 655.5 up, where x * 100 overflows float16 and the kernel gives
inf while the default gives x).

**An earlier result as input.** Multiplying or dividing by a positive constant and rounding, nearbyint, and the
final rounding are each non-decreasing, so each chain is, and so is the reference function. For a box [a, b] the
bounds run from the least to the greatest of the model and the reference at a and at b, for the default; the
method's run from its value at a to its value at b. A stored infinity or NaN that the flags allow maps by the
special values.

**Flush to zero** adds the readings of (a) and (b) above. **`normal()`** is the default chain with every step
rounded to nearest. **The gradient** is +0 everywhere, as `round`'s.

**What is not covered.** MPS computes rint(exp10(d) x) * exp10(-d) for every d (`UnaryKernel.metal`). For d > 0 it
multiplies the rounded integer by a rounded 10**-d instead of dividing it by 10**d: for d = 2, `rint(x * 100) * k`.
For d < 0 it multiplies x by a rounded 10**d before the rint, instead of dividing x by 10**-d: for d = -2,
`rint(x * k) * 100`. Here k is one step above float32(0.01), measured. Its outputs are not covered where k changes
them: every float32 d measured, and float16 with d = -2; in float16 with d = 2 the last rounding to float16 hides
k, and all 65,536 recorded outputs are covered.
