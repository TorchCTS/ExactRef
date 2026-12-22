# inverse_trig: proof

`exactref.atan(x)`, `exactref.atan2(y, x)`, `exactref.asin(x)`, and `exactref.acos(x)` are the elementwise
arctangent, the angle of the point (x, y), the arcsine, and the arccosine. This file proves that each one's
reference output is the exact value rounded once, and that `tolerance()` bounds every implementation of its model,
for real, integer, and bool inputs.

Every statement below is about one element. The input is written x, and for atan2 the two operands are y and x, in
that order: atan2(y, x) is the angle of x + i y, in [-pi, pi], with -pi only at y = -0 beside x < 0 (-inf included)
or x = -0, and at a finite y < 0 beside x = -inf. The compute format is C and the output format is O. `ulps` is u,
in units of C's last place (`foundations.md`, Elementwise library functions); its default is 1.

## The reference output

**Lemma At (an angle with algebraic cosine and sine).** Let t be real with cos t and sin t both algebraic. Then
t = 0 or t is transcendental.

*Proof.* e**(i t) = cos t + i sin t is algebraic. Were t algebraic and not 0, i t would be a nonzero algebraic
number and e**(i t) transcendental (Lindemann's theorem; `foundations.md`, Transcendental values). []

**Every angle here is of that kind.** For dyadic operands:

- t = atan2(y, x) with x and y not both zero has cos t = x / sqrt(x**2 + y**2) and sin t = y / sqrt(x**2 + y**2);
- t = atan(x) is atan2(x, 1);
- t = asin(x), |x| <= 1, has sin t = x and cos t = sqrt(1 - x**2);
- t = acos(x), |x| <= 1, has cos t = x and sin t = sqrt(1 - x**2).

Each cosine and sine is algebraic, so by Lemma At each value is 0 or transcendental.

**The exact cases** are therefore the zeros, and they are all of them:

- atan(x) = 0 only at x = 0 (atan increases);
- at finite operands, atan2(y, x) = 0 only where y is a zero and x > 0 or x = +0 (the angle of a point is 0 only on
  the positive real axis);
- asin(x) = 0 only at x = 0;
- acos(x) = 0 only at x = 1.

Every other value at finite operands is transcendental: no grid point of any format, and never 0. That includes the
values on the axes and at the domain's edges, which are nonzero rational multiples of pi (atan2(y, +-0) = pi / 2
with y's sign, for y != 0, atan2(+-0, x) = +-pi for x < 0, asin(+-1) = +-pi / 2, acos(0) = pi / 2, acos(-1) = pi).
The reference is the value's one rounding to O from one unit interval at P + 2 bits, P = max(precision of O, 128),
found by refining the enclosure below (`foundations.md`, Transcendental values). `rounded` holds the rounding and
`exact` the interval.

### atan and atan2

Lemma K (`foundations.md`) encloses atan2(b, a) for dyadics a and b, not both zero, in an interval whose width is
at most 2**(4 - p) times the angle's magnitude. atan2(y, x) is the lemma at b = y and a = x, and atan(x) is the
lemma at b = x and a = 1. The width is relative to the value, so next to zero the enclosure keeps it, and it goes
to 0 as p doubles.

**Next to zero.** For a small x, atan(x) is x - x**3 / 3 and more, and x itself is a value of the input's format,
where a rounding can change: an enclosure that is only relative to the value would need about 2 |log2 x| bits to
tell the side. For t > 0, atan t < t (with phi = atan t in (0, pi / 2), t = tan phi > phi, since tan 0 = 0 and the
derivative of tan phi - phi is tan(phi)**2 > 0). So:

- atan: the magnitude's upper end is taken no higher than |x|. The value is transcendental and so strictly below
  |x| in magnitude, and the enclosure puts it in the unit interval that ends at |x| (`expm1.md`, Just above -1;
  |x| has at most P + 2 bits for an input format of at most that precision, and a longer one is left to the
  refinement).
- atan2 with x > 0: |atan2(y, x)| = atan(|y| / x) < |y| / x, so the magnitude's upper end is taken no higher than
  the quotient |y| / x rounded up. Where that quotient is a value a rounding can change at (x a power of two, for
  one), the value is strictly below it and is decided the same way.

**Special values of atan.**

- atan(+-0) is that zero, with its sign.
- atan(+inf) = pi / 2 and atan(-inf) = -pi / 2: transcendental, enclosed by Lemma M's pi halved, which is exact,
  and rounded once.
- atan(NaN) = NaN.

**Special values of atan2**, IEEE 754's. A zero y gives the result y's sign, as Lemma K's caller does for b = -0.

| y | x | atan2(y, x) |
|---|---|---|
| +-0 | +0, or x > 0, or +inf | +-0 |
| +-0 | -0, or x < 0, or -inf | +-pi |
| y > 0 | +-0 | pi / 2 |
| y < 0 | +-0 | -pi / 2 |
| finite, y > 0 or y < 0 | +inf | a zero of y's sign |
| finite, y > 0 or y < 0 | -inf | pi of y's sign |
| +-inf | finite | +-pi / 2 |
| +-inf | +inf | +-pi / 4 |
| +-inf | -inf | +-3 pi / 4 |
| NaN, or any | any, or NaN | NaN |

Each multiple of pi is enclosed from Lemma M, the product with 1/4, 1/2, or 3/4 exact or rounded outward, and
rounded once.

### asin and acos

Outside [-1, 1] there is no real value: asin(x) and acos(x) are NaN for |x| > 1, for an infinite x, and for NaN.

**The root.** For |x| < 1 let s = sqrt((1 - x)(1 + x)) > 0. The two sums, their product, and the root are rounded
down for s_lo and up for s_hi, at a working precision w; each factor is positive and a factor rounded down stays
positive, so 0 < s_lo <= s <= s_hi. Taking 1 - x**2 as the product of the two sums keeps s's relative width next
to x = +-1, where 1 - x is exact and small.

**asin.** asin(x) = atan2(x, s): the point (s, x) is on the unit circle at the angle whose sine is x, in the right
half plane. For x > 0, atan2(x, a) falls as a > 0 grows (its derivative in a is -x / (a**2 + x**2)), so

    Lemma K's lower end at (b, a) = (x, s_hi)  <=  asin(x)  <=  Lemma K's upper end at (x, s_lo).

For x < 0 the two ends are those of -x, negated and exchanged (asin is odd). s_lo and s_hi are dyadics, as Lemma K
needs.

**asin next to zero.** For a small x, asin(x) is x + x**3 / 6 and more, next to the value x of the input's format.
For 0 < x <= 1, asin x > x: with t = asin x in (0, pi / 2], x = sin t < t (sin 0 = 0, and the derivative of
t - sin t is 1 - cos t > 0 on that interval). So the magnitude's lower end is taken no lower than |x|, and the
value, strictly above |x| in magnitude, is in the unit interval that starts at |x|, as atan's is in the one that
ends there.

**acos.** acos(x) = atan2(s, x): the point (x, s) is on the unit circle at the angle whose cosine is x, in the
upper half plane. atan2(b, x) has the derivative x / (x**2 + b**2) in b, so for x > 0 it grows with b and

    Lemma K's lower end at (b, a) = (s_lo, x)  <=  acos(x)  <=  Lemma K's upper end at (s_hi, x);

for x < 0 it falls and the two corners are exchanged; and at x = 0, s is 1 exactly and the value is
atan2(1, 0) = pi / 2.

**The widths are relative to the value.** Each of Lemma K's enclosures is. Between the two corners the angle moves
by at most |x| (s_hi - s_lo) / m, m the least of a**2 + b**2 over the corners, which is 1 up to s's relative
width. s_hi - s_lo is s times a relative width that goes to 0 with w, and |x| s <= |asin x| (|x| alone is at most
|asin x|, and s <= 1), while for x > 0, s = sin(acos x) <= acos x, and for x <= 0, acos x >= pi / 2. So next to
x = 0 for asin, and next to x = 1 for acos, where the value is small, the enclosure keeps it.

**Special values.**

- asin(+-0) is that zero, with its sign; acos(+-0) = pi / 2.
- asin(+-1) = +-pi / 2, acos(-1) = pi: from Lemma M, rounded once. These are s = 0 above: atan2(+-1, 0) and
  atan2(+0, -1).
- acos(1) = +0 exactly: atan2(+0, 1).

**Two operands (atan2).** Broadcast y and x to the output shape. Two float operands of different formats are
promoted as `multiply.md` promotes them, an array of shape () beside one with dimensions taken by its value (PyTorch
casts it to the other array's format first, which the default does not model); C, the compute format, is the
promoted format in float32 and float64, and float32 below float32's precision.

**Integer and bool inputs.** As exp's (`exp.md`) for one operand: the output is float32 unless `dtype` says
otherwise. For atan2: Two integer or bool operands give float32; an integer or bool operand beside a float one gives
that array's format F, and a float scalar beside an integer or bool array gives float32; the integer is read in F
(`foundations.md`, Integers read in a floating-point format, where a float8 F raises TypeError; into a 16-bit F as
`foundations.md`, How a number reaches a 16-bit type, reads it, for an integer the same value as through
float32), unless `dtype` says otherwise. A Python float scalar operand's own reading follows
`foundations.md`, rule (b). In both the reference is the function of the integers themselves, rounded
once.

## The tolerance

**The model** of each function is one library function in C, within u units in the last place of the exact value,
then the rounding to O: `foundations.md`, Elementwise library functions, The model, holds for each as written,
with the enclosure above in Lemma X's place and, for atan2, v = atan2(y, x) a function of two inputs. Each
function's own points:

- atan, atan2, and asin take both signs, so no value of S(v) is left out. acos is never negative, so where
  u ulp_C(v) reaches below zero the values of S(v) below zero are left out and zero is the lowest.
- A library value within u units of a value next to an end of the range (pi / 2 for atan and asin, pi for atan2
  and acos) may pass the end, and is kept.
- No value overflows a named format: every magnitude is at most pi. A value is subnormal only where the input is
  (atan and asin next to zero, atan2 of a small quotient), for atan at the smallest normal input of a named format
  (atan x < x lies just below 2**emin: float8_e3m4 atan(0.25) = 0.24498, below 0.25), or in an O narrower than the
  input's format.
- An integer input is read as the integer paragraph above gives: for atan, asin, and acos through float32, the
  conversion made or left out; for atan2 in F with the radius of `foundations.md`, Integers read in a floating-point
  format (float32 for two integers).

**Uncertain inputs.** An input that is an earlier result is any value of its box (`foundations.md`, Results as
inputs).

- atan increases: the exact value lies in [atan(x_lo), atan(x_hi)], each end by Lemma K, rounded outward. An end
  that the box's flags allow to be an infinity gives +-pi / 2.
- atan2: a box whose x and y ranges both hold 0, or whose y range holds 0 (y not an exact operand) beside an x range
  that reaches below 0, has the range [-pi, pi]: a stored zero there may carry either sign, and atan2(+-0, -0) and
  atan2(+-0, x < 0) are +-pi, as the complex functions' `f_atan2` takes the whole circle. Any other box is split at
  x = 0 and at y = 0, and each piece's range is Lemma K's over a box (`atan2_range`): the hull of the enclosures at
  its four corners. The range is the hull of the pieces'.
- asin increases on [-1, 1]: a box inside it maps to [asin(x_lo), asin(x_hi)]. acos falls: a box inside maps to
  [acos(x_hi), acos(x_lo)].
- A box of asin or acos that reaches outside [-1, 1] may give NaN: the flag is set, and the finite range is that
  of the part of the box inside [-1, 1], whose end there is the value at +-1. A box wholly outside gives NaN
  alone. A stored value that may be an infinity may give NaN for asin and acos: the flag is set.

Lemma 1 with u widens each range for the library function, and Lemma 3 gives the bounds. A stored value that may
be NaN may give NaN. For atan2, a stored operand that the flags allow to be an infinity joins the special values'
angle for it (+-pi / 2, +-pi / 4, +-3 pi / 4, a zero, or +-pi) to the range: a float32 y whose box ends at the
largest value with the +inf flag, beside x = 1e38, has box ends near atan2(3.4e38, 1e38) = 1.285, while the stored
+inf gives pi / 2.

## The normal answer

Each function is one library call, so its normal answer is the model with every rounding made, each to nearest
with ties to even, on the inputs' normal values (`foundations.md`, Elementwise library functions, The normal
answer):

    fl_O(fl_C(f(x)))    and    fl_O(fl_C(atan2(y, x))),

with an integer input converted as PyTorch converts it (float32, or F for atan2's mixed pair), and with flush an
input whose magnitude is below R1's read threshold (`foundations.md`, Flush to zero between formats) read as a zero
of its sign. It is one of the model's implementations, so it lies within the tolerance.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g. Integer inputs have no gradient. In each model below every step is one of this
library's operations, its result rounded to the dtype before the next step, as PyTorch's formula, a composite of
tensor operations, computes it. Each model's range is measured from the gradient's own reference (Lemma 3) and
holds it (`foundations.md`, A chain's range holds the reference), and its normal answer is the chain's.

### atan

    grad_x = g / (1 + x**2).

**The reference.** 1 + x**2 is a dyadic number, formed exactly, so the gradient is a rational number: it is
rounded exactly, ties included, as `divide` rounds a quotient (`divide.md`, The reference output), from the
integers of g and of 1 + x**2.

**Special values.** PyTorch's formula, grad / (self * self + 1), by IEEE rules on exact values: at x = +-inf the
divisor is +inf and the gradient a zero of g's sign (NaN for an infinite g); a NaN x or g gives NaN.

**The model** is that formula: `multiply` (x by itself), `add`, and `divide`.

### atan2

    grad_y = g x / (x**2 + y**2),        grad_x = -g y / (x**2 + y**2).

**The reference.** Both are rational numbers, the sum of squares formed exactly, and are rounded exactly, ties
included, as `divide` rounds a quotient. Where broadcasting made copies of an operand, its gradient is the sum of
its copies' terms, in the operand's shape, as `divide.md`, The backward, sums them; the reference is the exact sum
of the per-copy values rounded once.

**Special values.** PyTorch's formula takes recip = 1 / (y**2 + x**2), and 0 in its place where that sum is 0, and
returns grad * x * recip and grad * -y * recip. By IEEE rules on exact values:

- at y = x = 0 both gradients are zeros for a finite g, grad_y of the sign of g x and grad_x of the sign of -g y
  (g times a zero times recip = 0), where the derivative does not exist: PyTorch's choice is followed (the scope's
  Conventions);
- with an infinite operand the sum is +inf and recip is +0: for a finite g, a gradient whose formula multiplies g by
  a finite operand is a zero (grad_y of the sign of g x, grad_x of the sign of -g y), and one that multiplies g by
  the infinite operand is NaN (an infinity times a zero);
- an infinite g beside a recip of 0, or beside a zero operand in its product, gives NaN;
- a NaN operand or a NaN g gives NaN.

**The model** is that formula: two products and their `add` for the sum, `reciprocal` (with 0 where the sum is 0),
then two products by `multiply` for each gradient, in the formula's order, (grad * x) * recip and (grad * -y) *
recip. The mask applies to the stored, rounded sum (`FunctionsManual.cpp`, `denom == 0`): at nonzero operands whose
squares underflow (float32 y = x = 2**-80) the sum is 0, recip is 0, and PyTorch's gradient is 0 while the reference
is g 2**79. So where the sum's range holds 0 and s_hi, the sum's upper end, is above 0, recip's range is {0} joined
with [1 / s_hi, +inf], and where the sum's range is {0} (y = x = 0) it is {0} alone, which gives the zeros of the
special values. Where a nonzero sum is below 1 / M, M the largest value of the format the reciprocal is stored in (the
tensor's format, as each step of this composite is: 65504 in float16), the mask does not apply and 1 / s
overflows: recip's range reaches +inf, and a product that may be a zero beside it gives NaN (float32 y = 0
and x = 1.5 * 2**-75 with g = 1: the stored sum is 2**-149, grad_y is +inf against a finite reference, and
grad_x is NaN against -0; float16 y = 0 and x = 2**-8 stores the sum 2**-16, below 1 / 65504, so recip is +inf
and grad_y +inf against 256). The model's range is taken over all of these and joined with the reference.

### asin and acos

    asin:  grad_x = g / sqrt(1 - x**2),        acos:  grad_x = -g / sqrt(1 - x**2).

**The reference.** For |x| < 1 and a finite g != 0, with 1 - x**2 formed exactly,

    |grad_x| = sqrt(g**2 / (1 - x**2)),

Lemma R's form (`foundations.md`), with n and d the integers of g**2 and of 1 - x**2: it is rounded exactly, ties
included, with g's sign for asin and the opposite sign for acos. At x = 0 it is g, or -g, exactly.

**Special values.** PyTorch's formulas, grad * rsqrt(-x * x + 1) and grad * -rsqrt(-x * x + 1), by IEEE rules on
exact values:

- at x = +-1 the sum is +0 and its rsqrt +inf: the gradient is an infinity of g's sign for asin and of the
  opposite sign for acos, and NaN for a zero g;
- for |x| > 1, and for an infinite x, the sum is negative and its rsqrt NaN: the gradient is NaN;
- a NaN x or g gives NaN.

**The model** is that formula: `multiply` (-x by x, the negation exact), `add`, `rsqrt`, and `multiply` by g; for
acos the rsqrt is negated first, exactly.

## Held scalars

`atan2_algorithm(held=H)` is the held pair of `foundations.md` (A scalar parameter, Held pairs) on atan2: its scalar
operand s, a Python float or a floating-point array of shape () beside a floating-point array with dimensions, is read
as s' = fl_H(s), and the model of atan2 above runs on x and s'. Its bounds are measured from the reference at s by
Lemma 3, so the tolerance holds the scalar's rounding. An array s's gradient is the backward at (x, s'), in s's
format, with its copy sums. PyTorch 2.15.0's CPU beside a float16 or bfloat16 array casts an operand of shape () to
the array's format in the forward, H = the operands' format, and its gradients' formulas pass it to `mul` as the
second argument, read in float32 (path (1)), H = float32: two methods, each covering its outputs at 4096 elements and
0.3 as a float64 or float32 operand, in either place. Where H is the operands' format, a float64 operand reaches a bfloat16 array's format through float32 on every
platform (How a number reaches a 16-bit type, path (2)), H = (float32, the operands' format), and reaches float16 so on
Linux and Windows; at s = 1 + 2**-8 + 2**-30, where the two readings differ, that reading covers the same outputs
over 5 seeds.
