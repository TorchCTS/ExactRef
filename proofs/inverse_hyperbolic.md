# inverse_hyperbolic: proof

`exactref.asinh(x)`, `exactref.acosh(x)`, and `exactref.atanh(x)` are the elementwise inverse hyperbolic sine,
cosine, and tangent. This file proves that each one's reference output is the exact value rounded once, and that
`tolerance()` bounds every implementation of its model, for real, integer, and bool inputs.

Every statement below is about one element, whose input is written x. The compute format is C and the output format
is O. `ulps` is u, in units of C's last place (`foundations.md`, Elementwise library functions). Its default is 1
for asinh and acosh, and 1.0001 for atanh, as tanh's and log1p's are (`tanh.md`, `log1p.md`): SLEEF, which
PyTorch's CPU kernels call for atanh, documents 1.0001 for it, and next to zero it returns the neighbour of x on the
side away from the exact value, 1.00000002 units from it in float32.

## The reference output

**Lemma Ah (a logarithm of an algebraic number).** Let t be real and c = 1 or c = 2, with e**(c t) algebraic. Then
t = 0 or t is transcendental.

*Proof.* Were t algebraic and not 0, c t would be a nonzero algebraic number and e**(c t) transcendental
(Lindemann's theorem; `foundations.md`, Transcendental values). []

**Every value here is of that kind.** For a dyadic x in the function's domain:

- t = asinh(x) has e**t = x + sqrt(x**2 + 1);
- t = acosh(x), x >= 1, has e**t = x + sqrt(x**2 - 1);
- t = atanh(x), |x| < 1, has e**(2 t) = (1 + x) / (1 - x).

Each right side is algebraic, so by Lemma Ah each value is 0 or transcendental.

**The exact cases** are the zeros, and they are all of them: asinh(x) = 0 only at x = 0, acosh(x) = 0 only at
x = 1, and atanh(x) = 0 only at x = 0 (each function is strictly monotone on its domain). Every other value at a
finite x of the domain is transcendental: no grid point of any format, and never 0. The reference is its one
rounding to O from one unit interval at P + 2 bits, P = max(precision of O, 128), found by refining the enclosure
below (`foundations.md`, Transcendental values). `rounded` holds the rounding and `exact` the interval.

Each enclosure is built by the inclusion property of directed dyadic arithmetic (`foundations.md`, Directed dyadic
arithmetic): every operation is rounded down for a lower end and up for an upper one, at a working precision w, on
operands that bound their values from the same sides. Each but atanh's form past 1/4 (below) ends in a logarithm of
1 + y for a y enclosed in [y_lo, y_hi] with 1 + y_lo > 0. log increases, so

    Lemma Y's lower end at 1 + y_lo  <=  log(1 + y)  <=  Lemma Y's upper end at 1 + y_hi,

with the two sums 1 + y_lo and 1 + y_hi formed exactly, as log1p forms 1 + x (`log1p.md`), so that Lemma Y, whose
width is relative to the logarithm, keeps the value where y is small.

**The widths are relative to the value.** For y > 0, log(1 + y) >= y / (1 + y), and the logarithm moves by at most
(y_hi - y_lo) / (1 + y_lo) between the two ends. So where y's enclosure is a relative d wide, the logarithm's is
about d wide relative to itself (d (1 + y) / (1 + y_lo) exactly), plus Lemma Y's own relative width. For -2/5 <= y <
0, the least y taken below, |log(1 + y)| >= |y| and 1 + y_lo is about 3/5 or more, so it is at most about 5 d / 3.
Each y below is enclosed with a relative width that goes to 0 as w doubles, so the refinement ends, for every x of
the domain, however small the value.

### asinh

asinh is odd, and for a = |x| > 0,

    asinh a = log(a + sqrt(a**2 + 1)) = log(1 + y),    y = a + a**2 / (1 + sqrt(1 + a**2)),

since a**2 / (1 + sqrt(1 + a**2)) = sqrt(1 + a**2) - 1. Every quantity is positive and no difference is taken: the
square, the sum under the root, the root, the sum 1 + root, the quotient, and the last sum are each rounded down
for y_lo and up for y_hi, the quotient's divisor taken from the other side. So y's relative width is a few
roundings', next to zero as well, where y is a and a square's worth more. For x < 0 the ends are negated and
exchanged.

- asinh(+-0) is that zero, with its sign.
- **Next to zero.** For a small a the value is a - a**3 / 6 and more, and a itself is a value of the input's
  format, where a rounding can change: an enclosure that is only relative to the value would need about
  2 |log2 a| bits to tell the side. asinh a < a for a > 0: with t = asinh a > 0, a = sinh t > t (sinh 0 = 0, and
  the derivative of sinh t - t is cosh t - 1 > 0). So the magnitude's upper end is taken no higher than a. The
  value is transcendental and so strictly below a, and the enclosure puts it in the unit interval that ends at a
  (`expm1.md`, Just above -1; a has at most P + 2 bits for an input format of at most that precision, and a longer
  one is left to the refinement).
- asinh(+-inf) is that infinity. asinh(NaN) = NaN.
- asinh a < log(2 a + 1), so the value overflows no named format as wide as the input's, and next to zero it is next
  to x. In a narrower O (an 8-bit format: asinh of float64's largest value is 710.5, above float8_e4m3fn's 448) it
  is rounded as any such value is (`foundations.md`, Lemma 3).

### acosh

For x < 1, and for -inf, there is no real value: acosh(x) is NaN. For x > 1,

    acosh x = log(x + sqrt(x**2 - 1)) = log(1 + y),    y = (x - 1) + sqrt((x - 1)(x + 1)).

x - 1 and x + 1 are dyadics, and each is exact at w bits or rounded outward; both are positive. The product, the
root, and the sum are rounded down for y_lo and up for y_hi. Every quantity is positive and x**2 - 1 is taken as
the product of the two factors, so y's relative width is a few roundings' next to x = 1 as well, where the value
is about sqrt(2 (x - 1)).

- acosh(1) = +0 exactly.
- acosh(+inf) = +inf. acosh(NaN) = NaN.
- acosh x < log(2 x), so the value overflows no named format as wide as the input's; in a narrower O it is rounded
  as any such value is (`foundations.md`, Lemma 3): acosh of float64's largest value, about 710.5, is above
  float8_e4m3fn's 448.

### atanh

For |x| > 1, and for an infinite x, there is no real value: atanh(x) is NaN. For 0 < |x| < 1 the value is
log((1 + x) / (1 - x)) / 2, and it is enclosed in one of two forms, by |x|. The halving is exact in both.

**Past 1/4** (|x| > 1/4):

    atanh x = log(q) / 2,    q = (1 + x) / (1 - x).

1 + x and 1 - x are positive dyadics, formed exactly (x's exponent is at least -2, so each has at most two bits more
than x), and q_lo <= q <= q_hi are the quotient rounded down and up. log increases, so the value lies between half of
Lemma Y's lower end at q_lo and half of its upper end at q_hi. Here q >= 5/3 or q <= 3/5, so |log q| > 1/2, and q's
relative width, one rounding's, is small against it.

**Inside** (|x| <= 1/4):

    atanh x = log(1 + z) / 2,    z = 2 x / (1 - x),

since 1 + 2 x / (1 - x) = (1 + x) / (1 - x). 2 x is exact, 1 - x is in [3/4, 5/4] and is exact or rounded outward,
and z_lo <= z <= z_hi are the quotient rounded down and up, of x's sign, with |z| <= 2/3, so 1 + z_lo > 0. The
value lies between the halves of Lemma Y's ends at the exact 1 + z_lo and 1 + z_hi. z's relative width is two
roundings', so the enclosure keeps the value next to zero. The first form does not: there q is within 3 |x| of 1,
and its rounding at w bits loses an x below 2**-w.

- atanh(+-0) is that zero, with its sign.
- **Next to zero.** For a small x the value is x + x**3 / 3 and more, next to the value x of the input's format.
  atanh a > a for 0 < a < 1: with t = atanh a > 0, a = tanh t < t (tanh 0 = 0, and the derivative of t - tanh t is
  tanh(t)**2 > 0). So the magnitude's lower end is taken no lower than |x|, and the value, strictly above |x| in
  magnitude, is in the unit interval that starts at |x|, as asinh's is in the one that ends there.
- atanh(+1) = +inf and atanh(-1) = -inf: the poles at the domain's edges.
- atanh(NaN) = NaN.
- For |x| < 1 of a format with precision p, 1 - |x| is at least 2**-p, so |atanh x| is at most about (p + 1) ln(2) /
  2: it overflows no named format as wide as the input's, and in a narrower O it is rounded as any such value is
  (float64's bound, 18.7, is above float8_e3m4's 15.5).

**Integer and bool inputs.** As exp's (`exp.md`): the output is float32 unless `dtype` says otherwise, and the
reference is the function of the integer itself, rounded once.

## The tolerance

**The model** of each function is one library function in C, within u units in the last place of the exact value,
then the rounding to O: `foundations.md`, Elementwise library functions, The model, holds for each as written,
with the enclosure above in Lemma X's place. Each function increases on its domain, so that section's Uncertain
inputs holds for its finite ranges, with these points:

- asinh and atanh take both signs, so no value of S(v) is left out. acosh is never negative, so where u ulp_C(v)
  reaches below zero the values of S(v) below zero are left out and zero is the lowest.
- asinh: an uncertain input's range maps end to end, and an end that the box's flags allow to be an infinity
  gives that infinity.
- acosh: an uncertain input whose range is below 1 throughout gives NaN alone. One whose range holds 1 and values
  below it may give NaN: the flag is set, and the finite range is that of the part of the box from 1 up, whose
  lower end is acosh(1) = 0.
- atanh: an uncertain input whose range is outside [-1, 1] throughout gives NaN alone. One whose range holds +1
  or -1, or a value past them, may give an infinity or NaN, and no bound holds on that side: there is no bound,
  and every flag is set, as for log1p at -1 (`log1p.md`).
- A stored value that may be +inf may give +inf for asinh and acosh and NaN for atanh; one that may be -inf may
  give -inf for asinh and NaN for acosh and atanh; one that may be NaN may give NaN.

With flush, an x whose magnitude is below R1's read threshold (`foundations.md`, Flush to zero between formats) may be
read as a zero, whose asinh or atanh is that zero; the case is added.

## The normal answer

Each function is one library call, so its normal answer is the model with every rounding made, each to nearest
with ties to even, on the input's normal value (`foundations.md`, Elementwise library functions, The normal
answer):

    fl_O(fl_C(f(x))),

with an integer x converted to float32 first, and with flush an x whose magnitude is below R1's read threshold
(`foundations.md`, Flush to zero between formats) read as a zero of its sign. It is one of the model's
implementations, so it lies within the tolerance.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g. Integer inputs have no gradient. In each model below every step is one of this
library's operations, its result rounded to the dtype before the next step, as PyTorch's formula, a composite of
tensor operations, computes it. Each model's range is measured from the gradient's own reference (Lemma 3) and
holds it (`foundations.md`, A chain's range holds the reference), and its normal answer is the chain's.

### asinh

    grad_x = g / sqrt(x**2 + 1).

**The reference.** For a finite g != 0, with x**2 + 1 formed exactly, |grad_x| = sqrt(g**2 / (x**2 + 1)), Lemma
R's form (`foundations.md`) with n and d the integers of g**2 and of x**2 + 1: it is rounded exactly, ties
included, with g's sign. At x = 0 it is g exactly.

**Special values.** PyTorch's formula, grad * rsqrt(x**2 + 1), by IEEE rules on exact values: at x = +-inf the
rsqrt is +0 and the gradient a zero of g's sign (NaN for an infinite g); a NaN x or g gives NaN.

**The model** is that formula: `multiply` (x by itself), `add`, `rsqrt`, and `multiply` by g. PyTorch writes the
square as `self.pow(2)`, which the CPU computes as x * x in float32, float64, and bfloat16 and as a library `pow` in
float16; the model takes it as the exact square rounded once, which assumes that `pow` is exact on exact squares
(not measured).

### acosh

    grad_x = g / sqrt(x**2 - 1).

**The reference.** For x > 1 and a finite g != 0, with x**2 - 1 formed exactly, |grad_x| =
sqrt(g**2 / (x**2 - 1)), Lemma R's form, rounded exactly, ties included, with g's sign.

**Special values.** The derivative does not exist for x <= 1, and there PyTorch's choice is followed (the scope's
Conventions): its formula, grad * rsqrt(x * x - 1), by IEEE rules on exact values.

- At x = 1 and at x = -1 the difference is +0 and its rsqrt +inf: the gradient is an infinity of g's sign, and NaN
  for a zero g.
- For |x| < 1 the difference is negative and its rsqrt NaN: the gradient is NaN.
- For x < -1, where acosh itself is NaN, the formula gives g / sqrt(x**2 - 1), finite for a finite g, Lemma R's form
  as above, and the reference follows it, as log's gradient does at a negative x (`log.md`).
- At x = +-inf the rsqrt is +0 and the gradient a zero of g's sign (NaN for an infinite g).
- A NaN x or g gives NaN.
- At every other finite x (x > 1, x < -1), a zero g gives a zero of g's sign and an infinite g an infinity of
  it.

**The model** is that formula: `multiply` (x by itself), `subtract`, `rsqrt`, and `multiply` by g.

### atanh

    grad_x = g / (1 - x**2).

**The reference.** 1 - x**2 is a dyadic number, formed exactly, so the gradient is a rational number: it is
rounded exactly, ties included, as `divide` rounds a quotient (`divide.md`, The reference output), from the
integers of g and of 1 - x**2.

**Special values.** The derivative does not exist for |x| >= 1, and there PyTorch's choice is followed: its
formula, grad * 1 / (1 - x**2), by IEEE rules on exact values, which is `divide`'s value as well.

- At x = +-1 the divisor is +0: the gradient is an infinity of g's sign, and NaN for a zero g.
- For |x| > 1 the divisor is negative and the gradient the quotient, of the sign opposite to g's, finite for a
  finite g.
- At x = +-inf the divisor is -inf and the gradient a zero of the sign opposite to g's (NaN for an infinite g).
- A NaN x or g gives NaN.
- At |x| < 1 a zero g gives a zero of the quotient's sign and an infinite g an infinity of it.

**The model** is that formula: `multiply` (x by itself; `self.pow(2)` in PyTorch, with the same float16
assumption as asinh's), `subtract` from 1, and `divide`; the product grad * 1 is
exact.
