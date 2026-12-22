# exp2_log2: proof

`exactref.exp2(x)` is 2**x, `exactref.exp10(x)` is 10**x, `exactref.log2(x)` is the logarithm to base 2, and
`exactref.log10(x)` the logarithm to base 10, elementwise. This file proves that each one's reference output is the
exact value rounded once, and that `tolerance()` bounds every implementation of its model, for real, integer, and
bool inputs.

Every statement below is about one element, whose input is written x. The compute format is C and the output format
is O. `ulps` is u, in units of C's last place (`foundations.md`, Elementwise library functions); its default is 1.
b is the function's base, 2 or 10.

## The reference output

### exp2 and exp10: the exact cases

**At an integer x** the value is rational: 2**x is a power of two, and 10**x is the integer 10**x for x >= 0 and
the fraction 1 / 10**-x for x < 0. It is returned as that rational and rounded exactly, ties included, as `divide`
rounds a quotient (`divide.md`, The reference output). Ties occur: 10**23 = 2**23 5**23, and 5**23 is odd and has
54 bits, so 10**23 is the midpoint of two neighbouring float64 values; and 2**x is half of O's smallest step for
one x. exp2(+-0) = exp10(+-0) = 1.

**An integer x of large magnitude.** Every x of a format with precision p and |x| >= 2**(p - 1) is an integer, so
exact cases reach every exponent the format has, and the power cannot be formed there: 10**x at x = 1e10 has
about 3.3e10 bits. So the power is formed only where 2**-LIMIT <= b**x < 2**LIMIT. That is a test on x alone:

- for b = 2, -LIMIT <= x < LIMIT, and the power is kept as its exponent;
- for b = 10, |x| < ceil(LIMIT / log2(10)): LIMIT / log2(10) is irrational, so an integer is past it exactly where
  it is at or past that ceiling, and 10**x is never on a bound.

Outside that range the value is at or past 2**LIMIT for x > 0 and below 2**-LIMIT for x < 0, and it is not
formed: `exact` stores the infinity or the zero with its out-of-range mark, set from x's sign, which states that
the value is finite, positive, and beyond that bound, and it rounds to every accepted format by the rounding
direction alone (`foundations.md`, The exact output). Where a factor multiplies the power, as in the backward, the
kernel takes exp's far point by a test on x likewise, at the threshold `exp.md`, Far outside the format, gives for
the exponent |x| ln b.

**Lemma Pw (powers).** Let x be a dyadic number that is not an integer. Then 2**x and 10**x are irrational.

*Proof.* Write x = m + j / n with m = floor(x), n = 2**k for a k >= 1, and j odd, 0 < j < n.

For base 2: X**n - 2 is irreducible over the rationals, by Eisenstein's criterion at the prime 2 (2 divides every
coefficient but the leading one, and 4 does not divide the constant term). So alpha = 2**(1 / n) has degree n, and
the powers 1, alpha, ..., alpha**(n - 1) are linearly independent over the rationals. alpha**j with 0 < j < n is
then no rational multiple of alpha**0 = 1, and 2**x = 2**m alpha**j is irrational.

For base 10: suppose 10**(j / n) = c / d with positive integers c and d that share no factor. Then
c**n = 10**j d**n. A prime that divides d divides c**n and so c; so d = 1 and c**n = 2**j 5**j. The exponent of 2
in c**n is a multiple of n, so n divides j, which 0 < j < n excludes. So 10**(j / n) is irrational, and so is
10**x = 10**m 10**(j / n). []

So the integers are all the exact cases, and at every other finite x the value is irrational: no grid point of any
format. The reference there is its one rounding to O from one unit interval at P + 2 bits, P = max(precision of
O, 128), found by refining the enclosure below (`foundations.md`, Transcendental values, whose One unit interval,
Finding r, and Comparing with a rational use only that the value is irrational).

### exp2 and exp10: the enclosure

b**x = exp(x ln b). ln b is enclosed in dyadics l_lo <= ln b <= l_hi, both positive: by Lemma Q for b = 2, and by
Lemma Y at the dyadic 10 for b = 10 (`foundations.md`). The argument t = x ln b lies in [t_lo, t_hi], the products
x l_lo and x l_hi ordered by x's sign, which are products of two dyadics and so exact. exp increases, so

    Lemma X's lower end at t_lo  <=  b**x  <=  Lemma X's upper end at t_hi.

The two ends differ by the factor exp(t_hi - t_lo), with t_hi - t_lo = |x| (l_hi - l_lo), beside Lemma X's own
relative width. So the enclosure's relative width is that of ln b's enclosure times |x|, plus Lemma X's: with ln b
at the same precision as the exponential it is wider than Lemma X's alone by about x's exponent in bits. It goes
to 0 as the precision doubles, so the refinement ends.

**Special values.** exp2(+inf) = exp10(+inf) = +inf; exp2(-inf) = exp10(-inf) = +0; NaN gives NaN.

**Far outside the format.** b**x is finite and positive for every finite x, so the reference is never an infinity
or a zero by the value: past O's largest value, or below its smallest step, it is rounded as any such value is.
Where t's enclosure lies at or past 2**21 in magnitude, the value is e**t with |t| >= 2**21, and the kernel puts
exp's point in its place (`exp.md`, Far outside the format, whose argument uses only the size of the exponent).

### log2 and log10

For x < 0, and for -inf, there is no real value: the result is NaN.

**Lemma Lg (logarithms).** Let x > 0 be a dyadic number. Then log2(x) is rational only where x = 2**k for an
integer k, and log10(x) is rational only where x = 10**k for an integer k >= 0. The value there is k.

*Proof.* Write x = m 2**e with m a positive odd integer, and suppose log_b(x) = c / d with integers c and d > 0.
Then x**d = b**c.

For b = 2: m**d = 2**(c - e d). The left side is an odd positive integer, so both sides are 1 and m = 1:
x = 2**e.

For b = 10: m**d 2**(e d) = 2**c 5**c. If c < 0, then m**d 5**-c = 2**(c - e d), an odd integer of at least 5
equal to a power of two, which cannot be. So c >= 0, and m**d 2**(e d - c) = 5**c. Both m**d and 5**c are odd, so
e d = c, and then e >= 0 and m**d = 5**(e d) = (5**e)**d, which gives m = 5**e and x = 10**e.

Conversely log_b(b**k) = k. []

**The exact cases** are therefore x = 2**k for log2 and x = 10**k, k >= 0, for log10, among them log2(1) =
log10(1) = +0. The value is the integer k, returned as such and rounded exactly, ties included (an O narrower than
the input's format may not hold k). The kernel finds k from x's integers: x is a power of two where its
significand is; and x is 10**k where its exponent e is at least 0 and its odd part is 5**e.

**The enclosure.** At every other finite x > 0 the value is irrational by Lemma Lg, and it is log(x) / ln b.
Lemma Y gives L_lo <= log x <= L_hi, both of log x's sign and not 0 (x != 1), and l_lo <= ln b <= l_hi are as
above. So

    L_lo / l_hi <= log_b(x) <= L_hi / l_lo    for x > 1,
    L_lo / l_lo <= log_b(x) <= L_hi / l_hi    for x < 1,

each quotient rounded outward. Lemma Y's width is relative to |log x| and ln b's to ln b, so the enclosure's is
relative to the value and stays tight next to x = 1. It goes to 0 as the precision doubles.

**Special values.** log2 and log10 of +0 and of -0 are -inf; of +inf, +inf; of NaN, NaN.

**Range.** |log_b(x)| is at most about 1.45 times |log x| and is far above the smallest normal number of every
named format of at least 16 bits as wide as the input's next to x = 1 (in float8_e3m4, whose smallest normal is 0.25,
log2(1.0625) = 0.0875 is subnormal), as log's is (`log.md`, Range): the value overflows no such format. In
a narrower O it is rounded as any such value is (`foundations.md`, Lemma 3): log2 of float64's largest value is
just below 1024, above float8_e4m3fn's 448, and log2(65504) is 15.9993, above float8_e3m4's 15.5.

**Integer and bool inputs.** As exp's and log's (`exp.md`, `log.md`): the output is float32 unless `dtype` says
otherwise, and the reference is the function of the integer itself, rounded once. Every integer input of exp2 and
exp10 is an exact case.

## The tolerance

**The model** of each function is one library function in C, within u units in the last place of the exact value,
then the rounding to O: `foundations.md`, Elementwise library functions, The model, holds for each as written,
with the enclosure above in Lemma X's place, and with exact arithmetic on the rational value at an exact case
(the comparisons of v with the values of C less or plus u ulp_C(v) are then comparisons of two rationals). Each
function increases, so that section's Uncertain inputs holds as written too.

- exp2 and exp10 are never negative, and their points are exp's (`exp.md`, The model and Uncertain inputs): each
  end of an uncertain input's range is widened at its own binade, with its power-of-two case (`foundations.md`, A
library value over a positive range, In a format's range); an x_hi whose t is at or past 2**21 gives the
  upper end as the point beyond every format; a stored -inf gives +0, so the lower end is 0 there.
- log2 and log10 take both signs, and their points are log's (`log.md`): an uncertain input whose range is below zero
  throughout gives NaN alone; one whose range holds zero or a negative value may give -inf or NaN, and there is no
  bound, with every flag set; a stored value that may be +inf may give +inf, and one that may be -inf or NaN may give
  NaN. With flush, an x whose magnitude is below R1's read threshold (`foundations.md`, Flush to zero between formats)
  may be read as a zero, whose logarithm is -inf: the flag is set.
- An uncertain input's ends are taken by the enclosure above, or by the exact value where an end is an exact
  case.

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

With the output gradient g. Integer inputs have no gradient.

**The constant in a model.** ln b enters the value by arithmetic, so it follows rule (b) of
`foundations.md`, A scalar parameter: a default model multiplies by the exact ln b, as `multiply` takes an
exact scalar, and PyTorch's rounded constant is the named method `formula` on `exp2_algorithm`, `log2_algorithm`,
and `log10_algorithm`. That constant is l_C = fl_C(ln b), ln b rounded to nearest into the compute format: the
tensor's format for float32 and float64, and float32 for the formats narrower than float32, where a product with a
scalar is computed in float32 and rounded to the format. ln b is irrational, so l_C is one value. PyTorch holds ln 2
and ln 10 as double literals, and each rounded to float32 is fl_32(ln b) itself. The reference uses the true ln b.
Every step of a model is one of this library's operations, its result rounded to the dtype before the next step, as
PyTorch's formula, a composite of tensor operations, computes it. Each model's range is measured from the gradient's
own reference (Lemma 3); a default's holds it (`foundations.md`, A chain's range holds the reference) and
`formula`'s is not joined with it. Each normal answer is its chain's.

### exp2

    grad_x = g 2**x ln 2.

**The reference.** 2**x is algebraic and not 0 (a power of it is a power of two), and ln 2 is transcendental
(`foundations.md`, Transcendental values), so for a finite g != 0 the gradient is transcendental: were it an
algebraic number A, ln 2 = A / (g 2**x) would be algebraic. It is rounded once from one unit interval of |g| times
the forward's enclosure, or its exact value at an integer x, times ln 2's enclosure, the products rounded outward,
with g's sign.

**An integer x outside the formed range.** At an integer x where the forward does not form the power (The exact
cases, An integer x of large magnitude) and |x| ln b is still below exp's far threshold, the forward stores only
its mark. The backward takes the forward's enclosure there, Lemma X's of exp(x ln b), which holds at an integer x
as at any other. That is valid and it ends: the gradient is transcendental at every x, an integer included, so it
is no grid point and the refinement decides it. The same holds for exp10's backward.

**Special values.** PyTorch's formula, grad * result * M_LN2, by IEEE rules on exact values, with result =
exp2(x), positive and finite for a finite x however far outside the format: at x = +inf the gradient is an
infinity of g's sign (NaN for a zero g); at x = -inf a zero of g's sign (NaN for an infinite g); a NaN x or g
gives NaN.

**The default model** is that formula on the forward's stored result, read by its finite range: `multiply` of g and
the result, then `multiply` by the exact ln 2 (`multiply`'s model: one rounding in C, then the rounding to O).
**`formula`** is the same chain with the scalar l_C (`multiply.md`, Held scalars). At x = 0 the default's gradient
is fl(g ln 2) and `formula`'s fl(g l_C), the split `deg2rad.md` counts for its constant.

### log2 and log10

    grad_x = g / (x ln b).

**The reference.** For finite g != 0 and x != 0 the gradient is a nonzero rational over the transcendental ln b,
so transcendental. It is rounded once from one unit interval of the exact quotient |g / x|, a rational, over ln b's
enclosure, each end rounded outward, with the quotient's sign.

**Special values.** The derivative does not exist for x <= 0, and there PyTorch's choice is followed (the scope's
Conventions): its formula, grad / (x * M_LN2) or grad / (x * M_LN10), by IEEE rules on exact values.

- At a negative x it is g / (x ln b), enclosed and rounded as above for a finite g.
- At a zero x the divisor is that zero, and the gradient an infinity of the quotient's sign (NaN for a zero g).
- At an infinite x it is a zero of the quotient's sign (NaN for an infinite g).
- A NaN x or g gives NaN.
- At every other finite x != 0, a zero g gives a zero of the quotient's sign, and an infinite g an infinity of
  it, by IEEE rules on exact values.

**The default model** is that formula: `multiply` of x by the exact ln b (`multiply`'s model), then `divide`.
**`formula`** is the same chain with the scalar l_C (`multiply.md`, Held scalars).

### exp10

    grad_x = g 10**x ln 10.

**The reference.** As exp2's: 10**x is algebraic and not 0, ln 10 is transcendental, and for a finite g != 0 the
gradient is transcendental, rounded once from |g| times the forward's enclosure (or its exact value) times ln 10's.
The special values are exp2's, with result = exp10(x).

**The model.** PyTorch has no exp10, so there is no formula of its own to follow. The model is the one a derivative
takes where no kernel's formula is the default (`silu.md`): fl(g D~), with D~ the derivative 10**x ln 10 as one
library value within u units of its exact value, with no exponent limit, the product rounded in C and then to O. Its
range is measured from the gradient's reference and joined with it. The normal answer is that product with D~ the
derivative rounded to nearest. For an earlier result as x, D's range over x's box is taken by interval arithmetic
from the forward's ranges over the box (the tolerance's bullets above, `exp.md`, Uncertain inputs), as `gelu.md`'s
backward takes it, and widened by the u units as D's enclosure at a value is: at each end's own binade, then
narrowed to the values of C's precision (`foundations.md`, A library value over a positive range); a stored x that the flags allow to be infinite or NaN gives the
special-value gradient above, joined with the bounds.
