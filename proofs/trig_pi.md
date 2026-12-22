# trig_pi: proof

`exactref.sinpi(x, u=2)`, `exactref.cospi(x, u=2)`, and `exactref.tanpi(x, u=2)` are sin(2 pi x / u),
cos(2 pi x / u), and tan(2 pi x / u), elementwise, with the true pi. u is the period of a full turn in the
argument's units: the default u = 2 gives sin(pi x), cos(pi x), and tan(pi x), and u = 360 the functions of an
angle in degrees. This file proves that each one's reference output is the exact value rounded once, and that
`tolerance()` bounds every implementation of its model, for real, integer, and bool inputs.

Every statement below is about one element, whose input is written x. u is a finite rational number other than 0:
an integer, a fraction, or a float, taken by its value. The compute format is C and the output format is O. `ulps`
is u_l, in units of C's last place (`foundations.md`, Elementwise library functions); its default is 1.

## The reference output

### The reduction

For a finite x of a binary format, a dyadic number, the quotient x / u is a rational number, formed exactly. Let k
be the integer nearest x / u (either one at a tie) and

    s = x / u - k,    -1/2 <= s <= 1/2,

an exact rational: the fraction of a turn left after k whole turns. sin and cos have period 2 pi, and tan has
period pi, so

    sin(2 pi x / u) = sin(2 pi s),    cos(2 pi x / u) = cos(2 pi s),    tan(2 pi x / u) = tan(2 pi s).

Where |x / u| <= 1/2, k = 0 and s = x / u: an x next to zero is left as it is. For u = 2, k whole turns are the
even integer 2 k nearest x, and s = (x - 2 k) / 2 is a dyadic number; every x of a format with precision p and
|x| >= 2**p is then an even integer, with s = 0.

### The exact cases

**Niven's theorem.** If q is rational and cos(pi q) is rational, then cos(pi q) is 0, +-1/2, or +-1. Since
sin(pi q) = cos(pi (1/2 - q)), the same holds for sin(pi q).

**Corollary (the tangent).** If q is rational, tan(pi q) is defined, and tan(pi q) is rational, then tan(pi q) is
0 or +-1.

*Proof.* With T = tan(pi q), cos(2 pi q) = (1 - T**2) / (1 + T**2) is rational, so by Niven's theorem it is 0,
+-1/2, or 1 (it is -1 only where T is not defined). Those give T**2 = 1, T**2 = 1/3 or 3, and T = 0. A rational T
has no square equal to 1/3 or to 3, so T is 0 or +-1. []

**sin and cos.** With q = 2 s the theorem gives: sin(2 pi s) and cos(2 pi s) are rational only where they are 0,
+-1/2, or +-1. On [-1/2, 1/2] the sine and cosine take those values exactly at the multiples of 1/12 below, so
the exact cases are, with m = 12 s an integer:

| m = 12 s | angle | sin | cos |
|---|---|---|---|
| 0 | 0 | a zero | 1 |
| +-1 | +-pi / 6 | +-1/2 | irrational |
| +-2 | +-pi / 3 | irrational | 1/2 |
| +-3 | +-pi / 2 | +-1 | +0 |
| +-4 | +-2 pi / 3 | irrational | -1/2 |
| +-5 | +-5 pi / 6 | +-1/2 | irrational |
| +-6 | +-pi | a zero | -1 |

*Proof that these are all.* sin(2 pi s) = 0 only where 2 s is an integer (m = 0, +-6); it is +-1 only where 2 s is
an integer plus 1/2 (m = +-3); and it is +-1/2 only where 2 s is an integer plus or minus 1/6 (m = +-1, +-5).
cos(2 pi s) = 0 only where 2 s is an integer plus 1/2 (m = +-3); it is +-1 only where 2 s is an integer (m = 0,
+-6); and it is +-1/2 only where 2 s is an integer plus or minus 1/3 (m = +-2, +-4). At every other rational s the
value is none of 0, +-1/2, and +-1, so by Niven's theorem it is irrational. The entries marked irrational are
sqrt(3) / 2 with a sign. []

**tan.** With q = 2 s the corollary gives: tan(2 pi s) is rational only where it is 0 or +-1, and it is not
defined where cos(2 pi s) = 0. So the exact cases are, with j = 8 s an integer:

| j = 8 s | angle | tan |
|---|---|---|
| 0 | 0 | a zero |
| 1 or -3 | pi / 4 or -3 pi / 4 | 1 |
| -1 or 3 | -pi / 4 or 3 pi / 4 | -1 |
| 2 | pi / 2 | +inf |
| -2 | -pi / 2 | -inf |
| +-4 | +-pi | a zero |

*Proof that these are all.* tan(2 pi s) = 0 only where 2 s is an integer (j = 0, +-4); it is +-1 only where 2 s is
an integer plus or minus 1/4 (j odd); and it is not defined only where 2 s is an integer plus 1/2 (j = +-2). At
every other rational s it is defined and none of 0 and +-1, so by the corollary it is irrational. []

**Which cases an x reaches** depends on u. For u = 2 and a dyadic x, s is a dyadic number, and 12 s is an integer
only where s is a multiple of 1/4: the sine and cosine are exact at the multiples of 1/2 in x, with the values 0 and
+-1 alone, and the tangent at the multiples of 1/4 in x. For u = 360 the turns are x / 360, and every row is
reached: sinpi(30, u=360) = 1/2 and cospi(60, u=360) = 1/2. The kernel finds a case from s, which is exact: it tests
whether 12 s, or 8 s, is an integer, and reads the row. A value +-1/2 is returned as that rational and rounded
exactly.

**The signs of the zeros and of the poles** are IEEE 754-2019's (9.2) and C's (Annex F.10.1) for u = 2, and for
another u the same rules on the turns x / u, whose sign is that of x times that of u:

- sin's zero has the sign of x / u, at s = 0 and at s = +-1/2 alike. So sinpi(+-0) = +-0, and sinpi(n) is +0 for
  a positive integer n and -0 for a negative one.
- cos's zero is +0: cospi(n + 1/2) = +0.
- tan is sin / cos by IEEE 754's division at these points. Its zero at s = 0, where cos is 1, has the sign of
  x / u; its zero at s = +-1/2, where cos is -1, has the opposite sign. So tanpi(+-0) = +-0, and tanpi(n) is +0 for
  a positive even or negative odd integer n and -0 for a positive odd or negative even one.
- tan's pole is +inf at s = 1/4, where sin is 1 over cos's +0, and -inf at s = -1/4. So tanpi(n + 1/2) is +inf for
  an even n and -inf for an odd n.

### The enclosure

At every other x the value is irrational (it is algebraic, not transcendental): no grid point of any format, and
never 0. The reference is its one rounding to O from one unit interval at P + 2 bits, P = max(precision of
O, 128), found by refining the enclosure below (`foundations.md`, Transcendental values, whose One unit interval,
Finding r, and Comparing with a rational use only that the value is irrational).

Lemma M (`foundations.md`) gives dyadics pi_lo <= pi <= pi_hi, both positive. Write s = a / b with integers a and
b > 0. The angle t = 2 pi s lies in [t_lo, t_hi], the quotients 2 a pi_lo / b and 2 a pi_hi / b ordered by a's
sign: each product is exact and each quotient is rounded outward to a dyadic. Lemma Z over an interval
(`cos_sin_range`) encloses sin and cos over [t_lo, t_hi], which holds t:

- the sine is in sin's enclosure, and the cosine in cos's;
- the tangent is in the quotient of the two, sin's enclosure over cos's, taken by interval division with each end
  rounded outward, once cos's enclosure excludes 0. It does from some precision on: cos(2 pi s) is not 0 away from
  s = +-1/4.

**The widths.** [t_lo, t_hi] is |t| times a relative width that goes to 0 with the precision, and Lemma Z's
enclosure of sin is at most 2**(4 - p) min(1, |t|) wide at each end. So next to s = 0 sin's enclosure, and tan's,
is relative to the value: the reduction leaves a small x / u as it is, and its sine keeps its bits. Next to
another zero of the function (s = +-1/2 for sin, s = +-1/4 for cos) the value is small and the enclosure's width
is absolute; the value is not 0 there, and the refinement's doubling resolves it. The widths go to 0 as the
precision doubles, and the value is no grid point, so the refinement ends. `rounded` holds the rounding and
`exact` the interval.

**Next to 1.** For a small s, the cosine is 1 - (2 pi s)**2 / 2 and more, closer to 1 than a first enclosure
resolves. The upper end of cos's enclosure is taken no higher than 1, which still bounds the value, and Lemma Z
gives it as 1 at a small argument. The value is irrational and so strictly below 1, and the enclosure puts it in
the unit interval that ends at 1 (`expm1.md`, Just above -1).

**Special values.** Each function of an infinite x is NaN; of NaN, NaN. At x = +-0 the sine and the tangent are a
zero of the sign of x / u, and the cosine is 1.

**Range.** sinpi and cospi are at most 1 in magnitude. tanpi is finite away from its poles, and where it passes
O's largest value it is rounded as any such value is (`foundations.md`, Lemma 3): float8_e3m4
tanpi(0.484375) = cot(pi / 64) = 20.36, above 15.5.

**Integer and bool inputs.** As exp's (`exp.md`): the output is float32 unless `dtype` says otherwise, and the
reference is the function of the integer itself. For u = 2 every integer input is an exact case.

## The tolerance

**The model** of each function is one library function in C, within u_l units in the last place of the exact
value, then the rounding to O: `foundations.md`, Elementwise library functions, The model, holds for each as
written, with the enclosure above in Lemma X's place, and with exact arithmetic on the rational value at an exact
case. u is the same exact number in the model as in the reference. Each function takes both signs, so no value of
S(v) is left out; a library value within u_l units of a value next to 1 or -1 may pass it, and is kept. At a pole
of the tangent the output is the infinity, and the tolerance is as `foundations.md`, Lemma 3, gives it for such a
reference.

**Integer inputs.** The conversion of an integer to float32 is a model rounding, made or left out (`foundations.md`,
Elementwise library functions, The model): the outputs are those of each reading, their ranges joined. For u = 2
both readings are exact cases, and for cospi and tanpi they differ where one is odd and the other even; sinpi gives
a zero of the integer's sign at both.

**Uncertain inputs.** An input that is an earlier result is any value in [x_lo, x_hi] (`foundations.md`, Results
as inputs). Its turns y / u run over the interval between x_lo / u and x_hi / u, exact rationals, ordered by u's
sign.

- sin and cos: where that interval is 1 or more long, a whole period, the range is [-1, 1]. Otherwise one integer
  k, the nearest to its lower end, is subtracted from both ends, exactly, and the range is Lemma Z's over the
  interval from 2 pi times the lower difference to 2 pi times the upper one, each rounded outward with the end of
  pi's enclosure its sign calls for. That interval holds 2 pi (y / u - k) for every y of the box.
- tan: the poles are where four times the turns is an odd integer. A box whose interval of turns, times four,
  holds an odd integer, which an exact comparison of its ends tells, holds a pole: the output may be an infinity
  of either sign, no finite bound holds, and every flag is set. On any other box the
  tangent is monotone, increasing for u > 0 and decreasing for u < 0, and the range is between the values at x_lo
  and at x_hi, each by the enclosure above or its exact case, rounded outward.
- Lemma 1 with u_l widens the range for the library function, and Lemma 3 gives the bounds. A stored value that
  may be an infinity or NaN may give NaN.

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

With the output gradient g, and S, K, and T the function's sine, cosine, and tangent of 2 pi x / u,

    sine:     grad_x = g (2 pi / u) K,
    cosine:   grad_x = -g (2 pi / u) S,
    tangent:  grad_x = g (2 pi / u) (1 + T**2).

For u = 2 the factor 2 pi / u is pi. u has no gradient. Integer inputs have no gradient.

**The reference.** K, S, and 1 + T**2 are algebraic at a dyadic x and a rational u (cos and sin of a rational
multiple of pi are), 2 / u is a nonzero rational, and pi is transcendental (were it algebraic, e**(i pi) = -1
would be transcendental by Lindemann's theorem). So for a finite g != 0 the gradient is transcendental wherever
that factor is not 0, and is rounded once from one unit interval of |g| times 2 / |u| times pi's enclosure times
the factor's enclosure, or its exact value at an exact case, the products rounded outward, with the product's
sign. The factor is 0 only for the sine's gradient where the cosine is 0 (s = +-1/4) and for the cosine's where
the sine is 0 (s = 0 or +-1/2); 1 + T**2 is at least 1.

**Special values.** The formulas above by IEEE rules on exact values:

- the sine's gradient where the cosine is +0 is a zero of the sign of g / u, and the cosine's where the sine is a
  zero is a zero of the sign of -g / u times that zero's; an infinite g gives NaN there;
- the tangent's gradient at a pole is an infinity of the sign of g / u, and NaN for a zero g;
- at an infinite x, and for a NaN x or g, the gradient is NaN.

**The model.** PyTorch has none of the three functions, so there is no formula of its own to follow. The model is
the one a derivative takes where no kernel's formula is the default (`silu.md`): fl(g D~), with D~ the derivative
((2 pi / u) K, -(2 pi / u) S, or (2 pi / u) (1 + T**2)) as one library value within u_l units of its exact value,
with no exponent limit, the product rounded in C and then to O. Its range is measured from the gradient's reference
and joined with it. The normal answer is that product with D~ the derivative rounded to nearest. For an earlier
result as x, D's range over x's box is taken by interval arithmetic from the forward's ranges over the box
(Uncertain inputs above), as `gelu.md`'s backward takes it, and widened by the u_l units as D's enclosure at a value
is: at each end's own binade, then narrowed to the values of C's precision (`foundations.md`, A library value over a positive range); a box that holds a pole has
no bound and every flag is set; a stored x that the flags allow to be infinite or NaN gives the special-value
gradient above, joined with the bounds.
