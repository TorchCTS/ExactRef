# hyperbolic: proof

`exactref.cosh(x)`, `exactref.sinh(x)`, `exactref.sech(x)`, `exactref.csch(x)`, and `exactref.coth(x)` are the
elementwise hyperbolic cosine and sine, and the reciprocals 1 / cosh(x) and 1 / sinh(x) and the quotient
cosh(x) / sinh(x). This file proves that each one's reference output is the exact value rounded once, and that
`tolerance()` bounds every implementation of its model, for real, integer, and bool inputs. `tanh.md` proves the
hyperbolic tangent.

Every statement below is about one element, whose input is written x, and a = |x|. The compute format is C and the
output format is O. `ulps` is u, in units of C's last place (`foundations.md`, Elementwise library functions); its
default is 1.

## The reference output

**Never where a rounding changes.** For a finite x != 0 of a binary format, x is a dyadic number and E = e**x is
transcendental (`foundations.md`, Transcendental values). Each of the five functions is a nonconstant rational
function of E with rational coefficients:

    cosh x = (E + 1 / E) / 2,          sinh x = (E - 1 / E) / 2,
    sech x = 2 E / (E**2 + 1),         csch x = 2 E / (E**2 - 1),         coth x = (E**2 + 1) / (E**2 - 1).

So each value is transcendental (the same section), and is no grid point of any format. The reference is its one
rounding to O from one unit interval at P + 2 bits, P = max(precision of O, 128), found by refining the
function's enclosure below. Each enclosure is built by the inclusion property of directed dyadic arithmetic
(`foundations.md`, Directed dyadic arithmetic): every operation is rounded down for a lower end and up for an
upper one, at a working precision w, on operands that bound their values from the same sides. Its width goes to 0
as w doubles, so the refinement ends. `rounded` holds the rounding and `exact` the interval.

**The exact cases** are the arguments 0 and the infinities, where the value is rational or an infinity: they are
listed with each function. By the paragraph above there are no others.

### cosh

cosh is even, and for a > 0, cosh a = h(E) with E = exp(a) > 1 and h(t) = (t + 1 / t) / 2, which increases for
t >= 1 (h'(t) = (1 - 1 / t**2) / 2). Lemma X gives E_lo <= E <= E_hi, and E_lo is taken no lower than 1, which
still bounds E from below. So

    h(E_lo) <= cosh a <= h(E_hi),

the quotient and the sum of the lower end rounded down and those of the upper end rounded up. Both terms are
positive, so the relative width is that of Lemma X plus the roundings'. The enclosure's own lower end is then taken
no lower than 1: for a > 0, E > 1 and h increases, so cosh a > h(1) = 1, and 1 still bounds the value from below.

- cosh(+-0) = 1 exactly.
- cosh(+-inf) = +inf. cosh(NaN) = NaN.
- **Next to 1.** For a small a the value is 1 + a**2 / 2 and more, closer to 1 than a first enclosure resolves.
  Wherever the computed lower end is at or below 1 the clip above makes it 1, whatever the precisions of the
  exponential and of the sum. The value is transcendental and so strictly above 1, and the enclosure
  [1, h(E_hi)] puts it in the unit interval that starts at 1, as `expm1.md`, Just above -1, decides a value next
  to -1.
- **Far outside the format.** For a >= 2**21 the value is above e**a / 2 and is past every format with any factor
  a format holds, as exp's is, and the kernel puts the same point in its place (`exp.md`, Far outside the format).

### sinh

sinh is odd, and for a > 0,

    sinh a = (A + A / (1 + A)) / 2,    A = exp(a) - 1,

since A / (1 + A) = 1 - e**-a. Both terms are positive and grow with A, so Lemma J's ends A_lo <= A <= A_hi give
the ends (A_lo + A_lo / (1 + A_lo)) / 2 and (A_hi + A_hi / (1 + A_hi)) / 2, each sum and quotient rounded outward.
For x < 0 the ends are negated and exchanged. Lemma J's width is relative to A, so this enclosure's is relative to
the value: next to zero, where (exp(a) - exp(-a)) / 2 from two exponentials loses the value, it does not.

- sinh(+-0) is that zero, with its sign.
- **Next to zero.** For a small a the value is a + a**3 / 6 and more, and a itself is a value of the input's
  format, where a rounding can change: an enclosure that is only relative to the value would need about
  2 |log2 a| bits to tell the side. sinh a > a for a > 0 (sinh 0 = 0, and the derivative of sinh a - a is
  cosh a - 1 > 0), so the magnitude's lower end is taken no lower than a. The value is transcendental and so
  strictly above a in magnitude, and the enclosure [a, upper end] puts it in the unit interval that starts at a
  (a has at most P + 2 bits for an input format of at most that precision; a longer a is left to the refinement).
- sinh(+-inf) is that infinity. sinh(NaN) = NaN.
- **Far outside the format.** For a >= 2**21, where the kernel does not call Lemma J, the magnitude is above
  e**a / 4 and is past every format, and the kernel puts a point there with x's sign (`exp.md`, Far outside the
  format).

### sech

sech is even, and for a > 0, sech a = s(e) with e = exp(-a) in (0, 1) and s(t) = 2 t / (1 + t**2), which increases
on (0, 1] (s'(t) = 2 (1 - t**2) / (1 + t**2)**2). Lemma X gives e_lo <= e <= e_hi, with e_lo > 0, and e_hi is
taken no higher than 1, which still bounds e from above. So

    s(e_lo) <= sech a <= s(e_hi),

the square, the sum, and the quotient rounded outward. The width is relative to the value: every quantity is
positive, and Lemma X's width is relative to e. The enclosure's own upper end is then taken no higher than 1: for
a > 0, e < 1 and s increases, so sech a < s(1) = 1, and 1 still bounds the value from above.

- sech(+-0) = 1 exactly.
- sech(+-inf) = +0. sech(NaN) = NaN.
- **Next to 1.** For a small a the value is 1 - a**2 / 2 and more. Wherever the computed upper end is at or above
  1 the clip above makes it 1, the value is strictly below 1, and the enclosure [s(e_lo), 1] puts it in the unit
  interval that ends at 1 (`expm1.md`, Just above -1; `tanh.md`, Just inside 1).
- **Far outside the format.** For a >= 2**21 the value is positive and below 2 e**-a, below every format's
  smallest step with any factor a format holds, and the kernel puts a point there in its place.

### csch

csch is odd, and for a > 0,

    csch a = 2 (1 + A) / (A (2 + A)) = 1 / A + 1 / (A + 2),    A = exp(a) - 1,

since sinh a = A (2 + A) / (2 (1 + A)). The enclosure takes the second form, whose two terms are positive and fall
as A grows. With Lemma J's ends 0 < A_lo <= A <= A_hi:

- the lower end is 1 / A_hi, rounded down, plus 1 / (A_hi + 2), the sum A_hi + 2 rounded up and the quotient
  rounded down, the two terms' sum rounded down;
- the upper end is 1 / A_lo, rounded up, plus 1 / (A_lo + 2), the sum A_lo + 2 rounded down and the quotient
  rounded up, the two terms' sum rounded up.

Each term of the lower end is at most its exact term at A, and each term of the upper end at least it, so the
interval holds the value. For x < 0 the ends are negated and exchanged. The width is relative to the value, as
sinh's is.

- csch(+0) = +inf and csch(-0) = -inf: the pole at zero, 1 / sinh(x) by IEEE 754's division by a zero.
- **Next to zero.** csch a < 1 / a for a > 0, since sinh a > a (sinh, Next to zero). So the magnitude's upper end
  is taken no higher than 1 / a rounded up. Where 1 / a is a value a rounding can change at (a is a power of two),
  the value is strictly below it, and the enclosure puts it in the unit interval that ends there.
- csch(+-inf) is a zero of x's sign. csch(NaN) = NaN.
- **Far outside the format.** For a >= 2**21 the magnitude is below 4 e**-a, below every format's smallest step,
  and the kernel puts a point there with x's sign.

### coth

coth is odd, and for a > 0,

    coth a = 1 + 2 / B,    B = exp(2 a) - 1,

since cosh a / sinh a = (e**(2 a) + 1) / (e**(2 a) - 1). The doubling 2 a is exact. The value falls as B grows, so
Lemma J's ends B_lo <= B <= B_hi at 2 a give

    1 + 2 / B_hi <= coth a <= 1 + 2 / B_lo,

each quotient and sum rounded outward; a lower end rounded down is still at least 1, which has one bit. For x < 0
the ends are negated and exchanged. Next to zero the value is about 1 / a, and the width is relative to it.

- coth(+0) = +inf and coth(-0) = -inf: the pole at zero, cosh(x) / sinh(x) by IEEE 754's division by a zero.
- **Next to zero.** coth a > 1 / a for a > 0: tanh a < a, since tanh 0 = 0 and the derivative of a - tanh a is
  tanh(a)**2 > 0. So the magnitude's lower end is taken no lower than 1 / a rounded down. Where 1 / a is a value a
  rounding can change at (a is a power of two), the value is strictly above it, and the enclosure puts it in the
  unit interval that starts there.
- coth(+inf) = 1 and coth(-inf) = -1, exactly. coth(NaN) = NaN.
- **Just outside 1.** For a >= p, p the enclosure's precision, the exponential is not taken, which keeps Lemma J
  inside its range for every x: e**(2 a) >= e**(2 p) > 2**(2 p + 1) + 1 for p >= 2, so
  0 < 2 / B < 2**-(2 p), and the magnitude lies in [1, 1 + 2**-(2 p)]. The kernel takes that interval. The value is
  transcendental, so it is strictly above 1 in magnitude, and the interval puts it in the unit interval that starts
  at 1, whatever a is: coth(1e30) in float32 is 1 to nearest and toward zero, and the value above 1 toward +inf.
  Below a = p, where 2 / B is under one unit of the working precision, the quotients above give an enclosure
  [1, 1 + d] of the same kind.

**Integer and bool inputs.** As exp's (`exp.md`): the output is float32 unless `dtype` says otherwise, and the
reference is the function of the integer itself, rounded once.

## The tolerance

**The model** of each function is one library function in C, within u units in the last place of the exact value,
then the rounding to O: `foundations.md`, Elementwise library functions, The model, holds for each as written,
with the function's enclosure above in Lemma X's place. The values of C within u units of v, S(v), the bounds from
their lowest and highest, the overflow of C, the values far outside both formats, integer inputs, and flush to
zero are that section's. Each function's own points:

- cosh and sech are never negative, so where u ulp_C(v) reaches below zero (a sech value within u of C's smallest
  steps) the values of S(v) below zero are left out and zero is the lowest. A library value within u units of a
  value next to 1 may be 1 or lie on its other side, and is kept.
- sinh, csch, and coth take both signs, so no value of S(v) is left out.
- At a pole (csch and coth of a zero) and at an infinite input the output is the special value, an infinity, a
  zero, or +-1, and the tolerance is as `foundations.md`, Lemma 3, gives it for such a reference.

**Uncertain inputs.** An input that is an earlier result is any value in [x_lo, x_hi] (`foundations.md`, Results
as inputs). Each range below is the exact image of the box, its ends taken by the function's enclosure and rounded
outward; a library value is then within u units of a value of that range, each end widened at its own binade
(`foundations.md`, Elementwise library functions, Uncertain inputs; A library value over a positive range, In a
format's range, with its power-of-two case), and Lemma 3 rounds each end to O at its own binade.

- sinh increases: [sinh(x_lo), sinh(x_hi)]. The range may cross 0 and span binades, as tanh's does (`tanh.md`).
- cosh is even and increases with |x|: [cosh(m), cosh(M)], with M the larger of |x_lo| and |x_hi| and m the
  smaller, or 0 where the box holds 0, which gives the lower end 1.
- sech is even and falls as |x| grows: [sech(M), sech(m)], with the upper end 1 where the box holds 0.
- csch and coth fall on each side of zero. A box on one side of zero maps to [f(x_hi), f(x_lo)]. A box that holds
  zero holds the pole: the output may be an infinity of either sign, no finite bound holds, and every flag is set.
- An end at or past 2**21 in magnitude gives the point beyond every format for cosh and sinh, the point below
  every format for sech and csch, and coth's interval next to 1.
- A stored value that may be an infinity may give the function's value there (an infinity for cosh and sinh, a
  zero for sech and csch, +-1 for coth), and the range is widened to hold a finite one. A stored value that may be
  NaN may give NaN.

## The normal answer

Each function is one library call, so its normal answer is the model with every rounding made, each to nearest
with ties to even, on the input's normal value (`foundations.md`, Elementwise library functions, The normal
answer):

    fl_O(fl_C(f(x))),

with an integer x converted to float32 first, and with flush an x whose magnitude is below R1's read threshold
(`foundations.md`, Flush to zero between formats) read as a zero of its sign. fl_C(f(x)) is the rounding of v's unit
interval at C's precision plus 2 bits, or of the exact value at an exact case. It is one of the model's
implementations, so it lies within the tolerance.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g, the gradient is g f'(x). Integer inputs have no gradient.

### cosh and sinh

    cosh:  grad_x = g sinh(x),        sinh:  grad_x = g cosh(x).

**The reference.** For finite g != 0 and x != 0 each is a nonzero rational times a transcendental number, so
transcendental, and the reference is its one rounding from one unit interval of |g| times the other function's
enclosure (the product of two dyadics is exact), with the product's sign. At x = 0, sinh's gradient is g exactly,
and cosh's is a zero of the sign of g times x's zero.

**Special values.** PyTorch's formulas, grad * sinh(x) and grad * cosh(x), by IEEE rules on exact values:

- at x = +-inf the gradient is an infinity of the product's sign, and NaN for a zero g;
- an infinite g gives an infinity of the product's sign, and NaN beside sinh(+-0) for cosh's gradient;
- a NaN x or g gives NaN.

**The model** is the formula as written: the other function as its forward's model gives it (a library function
within u units in C, rounded to the dtype), then the product by `multiply`, on that result as an earlier result
(`multiply.md`; `foundations.md`, Results as inputs). Its range is measured from this gradient's reference
(Lemma 3) and holds it (`foundations.md`, A chain's range holds the reference). The derivative is one library
function, so the formula keeps the value. The normal answer is the chain's.

### sech, csch, and coth

    sech:  grad_x = -g sech(x) tanh(x),
    csch:  grad_x = -g csch(x) coth(x),
    coth:  grad_x = -g csch(x)**2.

**The reference.** Each derivative is a nonconstant rational function of E = e**x with rational coefficients
(-2 E (E**2 - 1) / (E**2 + 1)**2, -2 E (E**2 + 1) / (E**2 - 1)**2, and -4 E**2 / (E**2 - 1)**2), so for finite
g != 0 and x != 0 the gradient is transcendental and is rounded once from one unit interval. Its enclosure is |g|
times the product of the two functions' enclosures (for coth, the square of csch's), every factor's magnitude
bounded from both sides and the product rounded outward, with the sign above.

**Special values.** The formulas above by IEEE rules on exact values:

- sech at x = +-0: sech is 1 and tanh the zero, so the gradient is a zero of the sign of -g times x's zero, and
  NaN for an infinite g (an infinity times a zero);
- sech and csch at x = +-inf: a zero times +-1, a zero of the product's sign (NaN for an infinite g);
- coth at x = +-inf: csch is a zero, and the gradient is a zero of -g's sign (NaN for an infinite g);
- csch and coth at x = +-0, the pole: the factors are infinities, and the gradient is an infinity of -g's sign
  (NaN for a zero g);
- a NaN x or g gives NaN.

**The model.** PyTorch has none of the three functions, so there is no formula of its own to follow. The model is
the one a derivative takes where no kernel's formula is the default (`silu.md`): fl_C(g D~), with D~ the derivative
as one library value within u units of the exact derivative, with no exponent limit, the product rounded in C and
then to O. Its range is measured from the gradient's reference and joined with it. The normal answer is that product
with D~ the derivative rounded to nearest. For an earlier result as x, D's range over x's box is taken by interval
arithmetic from the forward's ranges over the box (Uncertain inputs above, and tanh's by `tanh.md`, The model,
uncertain inputs, and the normal answer), as `gelu.md`'s backward takes it, and widened by the u units as D's
enclosure at a value is: at each end's own binade, then narrowed to the values of C's precision (`foundations.md`, A library value over a positive range); a box that
holds a pole has no bound and every flag is set; a stored x that the flags allow to be infinite or NaN gives the
special-value gradient above, joined with the bounds.
