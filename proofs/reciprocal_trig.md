# reciprocal_trig: proof

`exactref.tan(x)`, `exactref.sec(x)`, `exactref.csc(x)`, and `exactref.cot(x)` are the elementwise tangent
sin(x) / cos(x), the reciprocals 1 / cos(x) and 1 / sin(x), and the cotangent cos(x) / sin(x).
`exactref.hypot(x, y)` is sqrt(x**2 + y**2), elementwise. This file proves that each one's reference output is the
exact value rounded once, and that `tolerance()` bounds every implementation of its model, for real, integer, and
bool inputs. `sin.md` and `cos.md` prove the sine and cosine.

Every statement below is about one element, whose input is written x (x and y for hypot). The compute format is C
and the output format is O. `ulps` is u, in units of C's last place (`foundations.md`, Elementwise library
functions); its default is 1.

## The reference output

### tan, sec, csc, and cot

**Never where a rounding changes.** For a finite x != 0 of a binary format, a dyadic number, write

    cos x = (e**(i x) + e**(-i x)) / 2,    sin x = (e**(i x) - e**(-i x)) / (2 i),

sums of exponentials with the distinct nonzero algebraic exponents i x and -i x (`foundations.md`, Sums of
exponentials, by the Lindemann-Weierstrass theorem). So:

- cos x and sin x are irrational, and neither is 0;
- sec x = 1 / cos x and csc x = 1 / sin x are irrational, the reciprocals of irrational numbers;
- tan x is irrational: tan x = q for a rational q would make sin x - q cos x vanish, a sum whose coefficient on
  e**(i x) is 1 / (2 i) - q / 2, which is not 0 for a real q;
- cot x = 1 / tan x is irrational.

So none of the four values is a grid point of a format. The reference is the value's one rounding to O from one
unit interval at P + 2 bits, P = max(precision of O, 128), found by refining the enclosure below
(`foundations.md`, Transcendental values).

**No float is a pole.** tan and sec have their poles where cos x = 0, and csc and cot where sin x = 0. For a
finite x != 0 neither is 0, so every value at a finite nonzero x is finite. The only pole at a value of a format is
that of csc and cot at zero.

**The exact cases** are therefore at x = 0 alone: tan(+-0) is that zero, sec(+-0) = 1, and csc and cot have their
pole there.

**The enclosure.** Lemma Z (`foundations.md`) gives c_lo <= cos x <= c_hi and s_lo <= sin x <= s_hi at a dyadic x,
from one reduction of x by Lemma M's pi; c_hi is taken no higher than 1, which still bounds cos x. With the
quotients taken by interval division, each end rounded outward:

- tan x is in [s_lo, s_hi] / [c_lo, c_hi], and sec x in 1 / [c_lo, c_hi], once cos's enclosure excludes 0;
- cot x is in [c_lo, c_hi] / [s_lo, s_hi], and csc x in 1 / [s_lo, s_hi], once sin's enclosure excludes 0.

Each quotient holds every quotient of a value of its numerator's interval by a value of its divisor's (the
inclusion property; `foundations.md`, Directed dyadic arithmetic), so it holds the value. cos x and sin x are not
0, and Lemma Z's widths go to 0 as the precision doubles, so each divisor's enclosure excludes 0 from some
precision on, and from there the quotient's width goes to 0 too: the refinement ends. `rounded` holds the rounding
and `exact` the interval.

**The widths.** Lemma Z's enclosure of sin is at most 2**(4 - p) min(1, |x|) wide, so next to zero, where tan x
is about x and csc x and cot x about 1 / x, the enclosures are relative to the value. Next to a multiple of
pi / 2, where a divisor is small, the enclosure loses the bits of that divisor's size, and the doubling takes them
up.

**Next to zero.** For a small x, tan x is x + x**3 / 3 and more, and x itself is a value of the input's format,
where a rounding can change: an enclosure that is only relative to the value would need about 2 |log2 x| bits to
tell the side. For 0 < a < 1, with a = |x|:

- tan a > a, since tan 0 = 0 and the derivative of tan a - a is tan(a)**2 > 0. So tan's magnitude's lower end is
  taken no lower than a. The value is irrational and so strictly above a in magnitude, and the enclosure puts it in
  the unit interval that starts at a (a has at most P + 2 bits for an input format of at most that precision; a
  longer a is left to the refinement).
- csc a > 1 / a, since sin a < a (sin 0 = 0, and the derivative of a - sin a is 1 - cos a > 0). So csc's
  magnitude's lower end is taken no lower than 1 / a rounded down.
- cot a < 1 / a, since tan a > a > 0. So cot's magnitude's upper end is taken no higher than 1 / a rounded up.

Where 1 / a is a value a rounding can change at (a is a power of two), csc's value is strictly above it and cot's
strictly below it, and the clipped enclosure puts each in the unit interval that starts or ends there.

**Next to 1.** For a small x, sec x is 1 + x**2 / 2 and more. cos's enclosure has the upper end 1 there, so sec's
has the lower end 1; the value is irrational and so strictly above 1, and the enclosure puts it in the unit
interval that starts at 1 (`expm1.md`, Just above -1).

**Special values.**

- tan(+-0) is that zero, with its sign. sec(+-0) = 1 exactly.
- csc(+0) = +inf and csc(-0) = -inf; cot(+0) = +inf and cot(-0) = -inf: the pole at zero, 1 / sin(x) and
  cos(x) / sin(x) by IEEE 754's division by a zero.
- Each of the four at an infinite x is NaN, and at NaN, NaN.

**Range.** |tan x|, |sec x|, |csc x|, and |cot x| are finite at every finite x != 0, and wherever one passes O's
largest value it is rounded as any such value is (`foundations.md`, Lemma 3). That happens with O the input's own
format too: float16 tan(177.5) = -66347.4 and sec(177.5) likewise, float8_e3m4 tan(11) = -225.95 and
csc(3.125) = 60.27, and csc and cot of a subnormal x below 1 / M, which
the smallest subnormals of every named format are (float16 2**-24 gives 2**24).

### hypot

**The value.** For finite x and y, write x = X 2**i and y = Y 2**j with integers X, Y, i, and j, i <= j. Then

    hypot(x, y) = sqrt(n) 2**i,    n = X**2 + Y**2 2**(2 (j - i)),

with n an integer formed exactly: Lemma R's form (`foundations.md`), v = sqrt(n / d) 2**k with d = 1 and k = i.

**The exact cases.** By Lemma R, 1, with r = isqrt(n 2**(2 h)) for a shift h, the value is r 2**(i - h) exactly where
r**2 = n 2**(2 h), that is where the sum of squares x**2 + y**2 is the square of a dyadic number, and it is
rounded exactly, ties included: an exact hypot may have more bits than its operands and be a midpoint of O
(Lemma R, 2 and 3). Among the exact cases: hypot(x, +-0) = |x|, and the pairs of a Pythagorean triple, as
hypot(3, 4) = 5.

**These are all of them.** Where n is not a square of a dyadic number, sqrt(n) is irrational: a rational root of
an integer is an integer. Lemma R decides that case too, with no refinement: the value lies strictly inside
(r, r + 1) 2**(i - h), and rounds as the middle of that interval does to every format whose precision plus 2 is at
most r's bit length. `rounded` holds the rounding and `exact` the value or the interval (Lemma R, The exact
entry).

**Special values**, IEEE 754's:

- hypot(+-0, +-0) = +0. The result is never negative, and a zero result is +0.
- hypot with an infinite operand is +inf, whatever the other operand, a NaN included.
- hypot with a NaN operand and no infinite one is NaN.

**Range.** The value is at least the larger of |x| and |y| and at most sqrt(2) times it, so it is subnormal only
where both operands are subnormal or zero, or in an O narrower than the operands' format, and it may pass O's
largest value where an operand is at least that value over sqrt(2): it is then rounded as any such value is
(`foundations.md`, Lemma 3, with O's overflow rule).

### Integer and bool inputs

**Two operands (hypot).** Broadcast y and x to the output shape. Two float operands of different formats are
promoted as `multiply.md` promotes them, an array of shape () beside one with dimensions taken by its value (PyTorch
casts it to the other array's format first, which the default does not model); C, the compute format, is the
promoted format in float32 and float64, and float32 below float32's precision.

For the four one-operand functions, as exp's (`exp.md`): the output is float32 unless `dtype` says otherwise. For
hypot: Two integer or bool operands give float32 (exactref's choice: PyTorch raises for them); an integer or bool
operand beside a float one gives that array's format F, and a float scalar beside an integer or bool array gives
float32; the integer is read in F (`foundations.md`, Integers read in a floating-point format, where a float8 F
raises TypeError; into a 16-bit F as `foundations.md`, How a number reaches a 16-bit type, reads it, for
an integer the same value as through float32), unless `dtype` says otherwise. A Python float scalar operand's own
reading follows `foundations.md`, rule (b). In all five the reference is the function of the integers
themselves, rounded once.

## The tolerance

**The model** of each function is one library function in C, within u units in the last place of the exact value,
then the rounding to O: `foundations.md`, Elementwise library functions, The model, holds for each as written,
with the enclosure above in Lemma X's place, and for hypot with v a function of two inputs and with Lemma R's
exact comparison in place of the enclosure's, as `sqrt.md`, The model, takes it. Each function's own points:

- tan, csc, and cot take both signs, and so does sec, so no value of S(v) is left out. A library value within u
  units of a sec or csc value next to +-1 may lie inside (-1, 1), and is kept.
- hypot is never negative, so where u ulp_C(v) reaches below zero the values of S(v) below zero are left out and
  zero is the lowest.
- An integer input is read as the integer paragraph above gives: for tan, sec, csc, and cot through float32, the
  conversion made or left out; for hypot in F with the radius of `foundations.md`, Integers read in a
  floating-point format (float32 for two integers).
- At the pole of csc and cot the output is the infinity, and the tolerance is as `foundations.md`, Lemma 3, gives
  it for such a reference.

**Uncertain inputs.** An input that is an earlier result is any value of its box [x_lo, x_hi] (`foundations.md`,
Results as inputs).

- tan: a box that holds an odd multiple of pi / 2 holds a pole. The kernel finds one as Lemma Z over an interval
  finds its critical points: an odd integer j between 2 x_lo / pi and 2 x_hi / pi, those quotients rounded down and
  up. Such a box has no bound, and every flag is set. On any other box tan increases, and the range is
  [tan(x_lo), tan(x_hi)], each end by the enclosure above, rounded outward.
- cot: a box that holds a multiple of pi, zero included (an even j), has no bound, and every flag is set. On any
  other box cot falls, and the range is [cot(x_hi), cot(x_lo)].
- sec and csc: the range of cos, or of sin, over the box is Lemma Z's over an interval (`cos_sin_range`). Where it
  holds 0 the box may hold a pole: there is no bound, and every flag is set. Where it does not, the range is its
  reciprocal, the ends exchanged and rounded outward.
- hypot increases with |x| and with |y|: the range is from hypot at the least magnitudes of the two boxes (0 for a
  box that holds 0) to hypot at the greatest, each by directed dyadic arithmetic, the sum of squares exact and the
  root rounded outward.
- Lemma 1 with u widens the range for the library function, each end at its own binade where the range spans
binades, with the power-of-two case (`foundations.md`, Elementwise library functions, Uncertain inputs; A library
value over a positive range), and Lemma 3 gives the bounds.
- A stored value that may be an infinity or NaN may give NaN for the four trigonometric functions. For hypot a
  stored value that may be an infinity may give +inf, and one that may be NaN may give NaN.

## The normal answer

Each function is one library call, so its normal answer is the model with every rounding made, each to nearest
with ties to even, on the inputs' normal values (`foundations.md`, Elementwise library functions, The normal
answer):

    fl_O(fl_C(f(x)))    and    fl_O(fl_C(hypot(x, y))),

with an integer input converted as PyTorch converts it (float32, or F for hypot's mixed pair), and with flush an
input whose magnitude is below R1's read threshold (`foundations.md`, Flush to zero between formats) read as a zero
of its sign. fl_C of hypot is Lemma R's rounding at C's precision. Each is one of the model's implementations, so it
lies within the tolerance.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g. Integer inputs have no gradient.

### tan

    grad_x = g (1 + tan(x)**2).

**The reference.** For finite g != 0 and x != 0, 1 + tan(x)**2 = 1 / cos(x)**2 = 2 / (1 + cos(2 x)), and
cos(2 x) is irrational (2 x is a nonzero dyadic number), so the gradient is irrational and is rounded once from one
unit interval. Its enclosure is |g| over the square of cos's enclosure, the square and the quotient rounded
outward, once cos's enclosure excludes 0, with g's sign. At x = 0 the gradient is g exactly.

**Special values.** PyTorch's formula, grad * (1 + result**2), by IEEE rules on exact values, with result =
tan(x): finite at every finite x, so the gradient there is the value above; at an infinite x, and for a NaN x or
g, it is NaN; an infinite g at a finite x gives that infinity.

**The model** is that formula on the forward's stored result, read by its finite range: `multiply` (the result by
itself; `result.pow(2)` in PyTorch, a library `pow` on the CPU in float16, taken as exact on exact squares, not
measured), `add` of 1, and `multiply` by g, each step one of this library's operations, its result rounded to the
dtype before the next step, as PyTorch's formula, a composite of tensor operations, computes it. Its range is
measured from this gradient's own reference (Lemma 3) and holds it (`foundations.md`, A chain's range holds the
reference). The normal answer is the chain's.

### sec, csc, and cot

    sec:  grad_x = g sec(x) tan(x),
    csc:  grad_x = -g csc(x) cot(x),
    cot:  grad_x = -g (1 + cot(x)**2).

**The reference.** In terms of the sine and cosine the derivatives are sin x / cos(x)**2, -cos x / sin(x)**2, and
-1 / sin(x)**2. For finite g != 0 and x != 0 each gradient is irrational:

- cot's is -2 g / (1 - cos(2 x)), with cos(2 x) irrational;
- sec's equals a rational q only if sin x - q cos(x)**2 vanishes, that is
  (e**(i x) - e**(-i x)) / (2 i) - q (e**(2 i x) + 2 + e**(-2 i x)) / 4 = 0, a sum over the distinct exponents
  +-i x, +-2 i x, and 0 whose coefficient on e**(i x) is 1 / (2 i), not 0, which the Lindemann-Weierstrass theorem
  excludes (`foundations.md`, Sums of exponentials);
- csc's likewise, with cos x + q sin(x)**2 and the coefficient 1/2 on e**(i x).

Each is rounded once from one unit interval of |g| times the quotient of Lemma Z's enclosures, the squares, the
products, and the quotient rounded outward, once the divisor's enclosure excludes 0.

**Special values.** The formulas above by IEEE rules on exact values:

- sec at x = +-0: sec is 1 and tan the zero, so the gradient is a zero of the sign of g times x's zero, and NaN
  for an infinite g (an infinity times a zero);
- csc and cot at x = +-0, the pole: csc's factors are infinities of x's sign and cot's square is +inf, so each
  gradient is an infinity of -g's sign, and NaN for a zero g;
- at an infinite x, and for a NaN x or g, the gradient is NaN.

**The model.** PyTorch has none of the three functions, so there is no formula of its own to follow. The model is
the one a derivative takes where no kernel's formula is the default (`silu.md`): fl(g D~), with D~ the derivative as
one library value within u units of its exact value, with no exponent limit, the product rounded in C and then to O.
Its range is measured from the gradient's reference and joined with it. The normal answer is that product with D~
the derivative rounded to nearest. For an earlier result as x, D's range over x's box is taken by interval
arithmetic from the forward's ranges over the box (Uncertain inputs above), as `gelu.md`'s backward takes it, and
widened by the u units as D's enclosure at a value is: at each end's own binade, then narrowed to the values of C's
precision (`foundations.md`, A library value over a positive range); a box that holds a pole has no bound and every flag is set; a stored x that the flags allow
to be infinite or NaN gives the special-value gradient above, joined with the bounds.

### hypot

    grad_x = g x / hypot(x, y),        grad_y = g y / hypot(x, y).

Where broadcasting made copies of an operand, its gradient is the sum of its copies' terms, in the operand's
shape, as `divide.md`, The backward, sums them; the reference is the exact sum of the per-copy values rounded
once (`foundations.md`, Sums of square roots, for these irrational terms).

**The reference.** For finite operands, not both zero, and a finite g, with the sum of squares formed exactly,

    |grad_x| = sqrt(g**2 x**2 / (x**2 + y**2)),

Lemma R's form with n and d the integers of g**2 x**2 and of x**2 + y**2: it is rounded exactly, ties included, with
the sign of g x. grad_y is the same with y in x's place. Where the operand or g is a zero and the other operand is
not, the gradient is a zero of the product's sign.

**Special values.** PyTorch's formulas, grad * x / result and grad * y / result, by IEEE rules on exact values,
with result = hypot(x, y):

- at x = y = 0 the result is +0 and each gradient is a zero over a zero: NaN, where the derivative does not exist
  (the scope's Conventions: PyTorch's choice is followed);
- with an infinite operand the result is +inf: the gradient of the infinite operand is NaN (an infinity over an
  infinity), and that of a finite operand is a zero of the product's sign (NaN for an infinite g);
- with finite operands, not both zero, an infinite g gives an infinity of the sign of g times the operand, and NaN
  where that operand is a zero (an infinity times a zero);
- a NaN g gives NaN, and a NaN operand gives NaN for both gradients.

**The model** is that formula on the forward's stored result, read by its finite range: `multiply` of g and the
operand, then `divide` by the result, each step's result rounded to the dtype before the next. The product is
rounded before the division, so where g x is past the format the model's value is an infinity though the exact
gradient, at most |g| in magnitude, is finite: its flag is set. The range is measured from this gradient's own
reference (Lemma 3) and holds it (`foundations.md`, A chain's range holds the reference). The normal answer is the
chain's.

## Held scalars

`hypot_algorithm(held=H)` is the held pair of `foundations.md` (A scalar parameter, Held pairs) on hypot: its scalar
operand s, a Python float or a floating-point array of shape () beside a floating-point array with dimensions, is read
as s' = fl_H(s), and the model of hypot above runs on x and s'. Its bounds are measured from the reference at s by
Lemma 3, so the tolerance holds the scalar's rounding. An array s's gradient is the backward at (x, s'), in s's
format, with its copy sums. PyTorch 2.15.0's CPU casts an operand of shape () to a float16 or bfloat16 array's format
first, in either place: H = the operands' format covers its forward and the array's gradient at 4096 elements and
0.3 as a float64 or float32 operand. Where H is the operands' format, a float64 operand reaches a bfloat16 array's format through float32 on every
platform (How a number reaches a 16-bit type, path (2)), H = (float32, the operands' format), and reaches float16 so on
Linux and Windows; at s = 1 + 2**-8 + 2**-30, where the two readings differ, that reading covers the same outputs
over 5 seeds. The gradient of the operand of shape () is not PyTorch's: `grad * other /
result` reads it in float32 in the product (path (1)) and divides by the forward's rounded output, which no one held
reading describes. At 0.3 and 4096 elements it missed on 8 of 20 seeds with H = the operands' format (float16 beside
float64), and on 2 of 20 with H = float32 (bfloat16 beside float32).
