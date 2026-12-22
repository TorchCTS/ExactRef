# sinc: proof

`exactref.sinc(x)` is the elementwise normalized sinc,

    sinc(x) = sin(pi x) / (pi x),    sinc(0) = 1,

with the true pi. This file proves that the reference output is the exact value rounded once, and that
`tolerance()` bounds every implementation of the default model and of the method `formula`, forward and backward,
for real floating-point, integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The compute format is C (precision p_C) and
the output format is O; D_C is the default compute format, the tensor's format in float32 and float64 and float32
for inputs of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at
least float32's precision is its own). c(pi) is pi rounded to nearest in D_C. `ulps` is c, in units of C's last place,
default 1 (sin's).

## The reference output

**The value.** sinc is even, |sinc(x)| <= 1, and sinc(x) = integral over s in [0, 1] of cos(pi x s). sinc(+-0) = 1.
At a nonzero integer x, sin(pi x) = 0 and the value is +0. sinc(+-inf) is +0, the limit (PyTorch gives NaN there,
the sine of an infinity). NaN gives NaN.

**Exact cases.** 1 at a zero and 0 at every nonzero integer. Every finite value of a format at or above 2**p in
magnitude, p its precision, is an integer, so a non-integer x is below that.

**Everywhere else the value is irrational.** For a rational x that is no integer, sin(pi x) is a nonzero
algebraic number (e**(i pi x) is a root of unity). Were sinc(x) an algebraic number b, b would be nonzero and
pi = sin(pi x) / (x b) would be algebraic, which Lindemann's theorem excludes (e**(i pi) = -1). So the value is
transcendental and never where a rounding changes (`foundations.md`, Transcendental values).

**The reduction.** As `trig_pi.md`, The reduction: for a non-integer x, r = x - N with N the even integer nearest
x, an exact difference with |r| <= 1, and r = x for |x| <= 1, so a tiny x is left as it is. sin has period 2 pi,
so sin(pi x) = sin(pi r) and cos(pi x) = cos(pi r).

**The enclosure**, at a working precision W:

- sin(pi x) by `trig_pi.md`, The enclosure: Lemma M's pi_lo <= pi <= pi_hi, the argument pi r between r pi_lo and
  r pi_hi, and Lemma Z over that interval. Next to x = 0 its width is relative to the value; next to an odd
  integer, where |r| is near 1 and the sine near 0, it is absolute, and the enclosure is refined (below);
- pi x lies between x pi_lo and x pi_hi, exact products of one sign;
- where the sine's enclosure excludes 0, the quotient of the two intervals is taken at its corners (it moves one
  way with each of the numerator and the denominator), each rounded outward. Where it holds 0, W doubles and the
  step repeats: sin(pi x) is not 0 at a non-integer x and both widths go to 0, so it ends.

Every interval above holds its value, so the quotient holds sinc(x).

**Next to 1.** |sinc(x)| < 1 for x != 0 (|sin(v)| < |v|), so the enclosure's upper end is taken no higher than 1,
which still bounds the value. For a small x the value is 1 - (pi x)**2 / 6 and more, closer to 1 than an enclosure at
the cap resolves; it is irrational and so strictly below 1, and the clipped enclosure puts it in the unit interval
that ends at 1, as `trig_pi.md`, Next to 1, does for cospi (`expm1.md`, Just above -1). The value is rounded once from
one unit interval (`foundations.md`, Transcendental values, rounded from one unit interval), raising
`ReferenceUnavailableError` at the cap.

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. An integer is an exact case. Integers have no gradient.

## The default model

The formula's own chain, at the exact argument:

    S~ = sin(pi x) within c ulps of its exact value,    P = fl(pi x),    y = fl(S~ / P),

with the true pi: S~ a value of C's precision within c units in the last place of sin(pi x), with no exponent
limit; P the exact product pi x rounded once to C's precision, with no exponent limit; the quotient rounded in C;
then the rounding to O. At a zero x the model's value is 1. It is joined with the reference.

**At an integer.** sin(pi x) is exactly 0 at a nonzero integer x, and a library value within c units in the last
place of 0, with no exponent limit, is 0. So the model's output is a zero, +0 or (for a negative x, S~ / P with P <
0) -0; the reference is +0, and both are the real number 0, which `covers()` accepts (`foundations.md`,
Zeros of opposite sign at a tie). The tolerance is 0: PyTorch's nonzero output at a nonzero integer is off by
default, not only next to one.

**It keeps the value.** For a non-integer x write S = sin(pi x). One unit in the last place of a value v with no
exponent limit is at most 2**(1 - p_C) |v|, so

    S~ = S (1 + d1),    P = pi x (1 + d2),    |d1| <= c 2**(1 - p_C),    |d2| <= 2**-p_C,

and the value before the quotient's rounding is

    S~ / P = sinc(x) (1 + d1) / (1 + d2):    sinc(x) times a factor in F = [(1 - c u) / (1 + h), (1 + c u) / (1 - h)],

with u = 2**(1 - p_C) and h = 2**-p_C. So before the last rounding the value is within about (2 c + 1) 2**-p_C of
sinc(x), relatively, at every x: next to an integer too, where sinc(x) is near 0.

**Where PyTorch's chain differs.** PyTorch computes p = fl(x c(pi)) and then sin(p) / p in D_C's range.

- sin(p) is the sine of the rounded argument. p differs from pi x by the product's rounding and by c(pi)'s error, an
  absolute error that grows with |x|, and sin(p) differs from sin(pi x) by about cos(pi x) times that. It is large
  against sin(pi x) next to an integer and at every large |x|: at float32 x = -2077370.875, 0.125 from an integer, p
  is 0.42 from pi x and PyTorch returns -4.23e-9 against the value 5.86e-8, the wrong sign and 17,696,069 ulps off,
  on all five devices (PyTorch 2.15.0 and 2.14.1). In float32 on the CPUs and CUDA, at every nonzero integer but
  +-0x1.e35476p+125 the output is nonzero, where the value is 0 (there sin(p) / p is 1.83e-46 and underflows to a
  zero); MPS flushes the subnormal quotients, so it gives a zero, the value, at every integer where
  |sin(p) / p| < 2**-126, which includes every finite |p| >= 2**126 (inferred from its flush, not measured). In
  float16 on the CPUs and CUDA about half the integers give a zero (3,836 of the 7,167 positive ones; sinc(1) is
  sin(c(pi)) / c(pi) = -2.78e-8, which rounds to -0), and MPS gives a zero at every float16 integer
  (every float16 value, PyTorch 2.15.0).
- Where p overflows, sin(inf) is NaN: 28,970,234 float32 inputs, 14,485,117 of each sign, every one an integer,
  where the value is 0.

There `formula` holds PyTorch and the default reports it as off.

**The bounds.**

- For a value x that is no integer, S~ ranges over sin(pi x)'s enclosure, refined until it excludes 0, widened by
  the c units at each end's own binade and narrowed to the values of C's precision (`foundations.md`, A library
  value over a positive range, and its signed case); P is pi x rounded to nearest at C's precision with no exponent
  limit, from pi x's enclosure at 2 p_C + 64 bits (should its ends round apart, both values are kept); and the
  value before the quotient's rounding is S~ / P at the four corners, each rounded outward. At an integer it is 0.
- For an earlier result's box [x_lo, x_hi] (`foundations.md`, Results as inputs) with midpoint x and half-width
  w, sinc's range is its enclosure at x widened by (pi / 2) w on each side, pi / 2 rounded up, and cut to
  [-1, 1]: by the integral above, |sinc(a) - sinc(b)| <= integral of pi s |a - b| over [0, 1] = (pi / 2) |a - b|.
  The model's
  values are that range times F, at the four corners. This holds the values at the box's integers (0, which the
  range holds and F keeps) and at a zero (1, which the range holds and 1 is in F).
- Lemma 1 widens the interval for the quotient's rounding in C (made, or left out), and Lemma 3 gives the final
  rounding to O and the tolerance from the reference.

1 is in F, so a box's range holds the reference; at a value the range is joined with it (The default model). A
box that may hold a non-finite value has no bound; a stored non-finite x gives the reference's special value.

**The normal answer.** S = sin(pi x) rounded once to nearest even at C's precision with a 20-bit exponent field, P =
pi x rounded there, then fl(S / P) in C and the rounding to O; 1 at a zero and 0 at a nonzero integer. S is exactly
+-1 at a half-integer and irrational at every other non-integer dyadic x (Niven's theorem: the rational values of
sin(pi x) at a rational x are 0, +-1/2, and +-1, and a dyadic x reaches only 0 and +-1), and P is transcendental, so
each rounding is decided. These hold for a finite x; at x = +-inf the answer is the reference's special value.

## `formula`

PyTorch's sinc (`UnaryOpsKernel.cpp`, `Math.cuh`, `special_math.h`), in D_C:

    y = 1    (x = 0),        p = fl(x c(pi)),    y = fl(sin(p) / p)    (otherwise),

sin within c ulps of sin(p) in D_C's range, as a chain of this library's operations (`multiply` with the held
scalar c(pi), `multiply.md`, Held scalars; `sin`; and `divide`), its range measured from the reference and not
joined with it. For float16 and bfloat16 inputs the chain runs in float32, with c(pi) the float32 value, and is
rounded once. p is not 0 for a nonzero x: the smallest step of D_C times c(pi) rounds to three steps.

**Overflow.** Where p may overflow, the range is taken past it by IEEE rules (`foundations.md`, A chain past an
infinite intermediate): sin of an infinity is NaN, and NaN / inf is NaN. So there the method's bounds are IEEE's
value and `may_be()` names NaN, while the reference stays the exact 0.

**Elsewhere** sin takes its bounds on an earlier result holding p's finite range (`foundations.md`, A step on a
value's finite range; `sin.md`, Uncertain inputs), and the quotient is `divide`'s on sin's and p's ranges. For a box
that holds 0 the bounds are the hull of 1, the x = 0 branch, and that quotient over the box's nonzero part, taken on
each side of 0 separately, since p is nonzero for every nonzero x. With `flush_to_zero` each step takes its flushing
case (`foundations.md`, Flush to zero between formats).

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g D,    D = (cos(pi x) - sinc(x)) / x = (pi x cos(pi x) - sin(pi x)) / (pi x**2),    D(0) = 0.

**Exact cases.** D(0) = 0, and PyTorch's `where` selects +0 at a zero x: the reference there is +0 for every g, an
infinite or NaN one included (`foundations.md`, The g cases of a function's gradient, a stated selection),
and a -0 there (g times 0 for a negative g) is the other zero, which `covers()` accepts as at a tie of zeros
(`foundations.md`, Zeros of opposite sign at a tie). At a
nonzero integer x, sinc(x) = 0 and cos(pi x) = (-1)**x, so D = (-1)**x / x and the gradient is the quotient g
(-1)**x / x of integers, rounded exactly as `divide` rounds one (`divide.md`, The reference output).

**Everywhere else D is irrational and not 0.** For a rational x that is no integer, D = A - B / pi with A = cos(pi x)
/ x and B = sin(pi x) / x**2 algebraic and B != 0. Were D an algebraic number q, B / pi = A - q would be algebraic,
and nonzero as B is, so pi = B / (A - q) would be algebraic. So D is transcendental, and its sign is decided by
refining its enclosure until it excludes 0.

**The enclosure.**

- For |x| >= 1/4: cos(pi x) by `trig_pi.md`, The enclosure, sinc(x) by the forward's enclosure, and
  D = (cos(pi x) - sinc(x)) / x by the interval difference and the exact division by x, each end rounded
  outward. The widths go to 0 as W grows.
- For |x| < 1/4, where that difference cancels: with v = pi x,

      D = pi (v cos v - sin v) / v**2 = pi * sum over k >= 1 of (-1)**k a_k,    a_k = 2 k v**(2 k - 1) / (2 k + 1)!,

  from the two Taylor series (the coefficient of v**(2 k + 1) in v cos v - sin v is
  (-1)**k (1 / (2 k)! - 1 / (2 k + 1)!)). For 0 < v < 1, a_(k + 1) / a_k = v**2 / (2 k (2 k + 3)) < 1, so the terms
  alternate in sign and decrease, and consecutive partial sums enclose the value; D is odd, so a negative x takes
  the mirror. Each term is taken at Lemma M's ends of pi on the side its sign needs, rounded outward, through as
  many terms as the precision asked for needs. The first term gives D = -(pi**2 x / 3)(1 - ...): next to 0 the
  enclosure is relative to the value.

g D is rounded once from one unit interval (`foundations.md`, Transcendental values, rounded from one unit
interval). At a finite nonzero x a zero g gives a zero of the product's sign, an infinite g an infinity
of it, and a NaN g NaN; at a zero x the reference is the selected +0 for every g (Exact cases above), and the
default's fl(g D~) with D~ = 0 is replaced there by that selection.

**Special values.** At x = +-inf PyTorch's formula is NaN by IEEE rules (the cosine of an infinity), and the
reference follows it. At an infinite x the derivative is no number of the domain, and the reference follows
PyTorch's formula there, as `silu.md`'s backward does (the scope's Conventions), while the forward takes the limit.
NaN gives NaN.

**The default model** is fl(g D~), with D~ the derivative as one library value within c ulps of its exact value
with no exponent limit; the product is rounded in C, then to O. It is joined with the reference (`foundations.md`,
A chain's range holds the reference).

- For a value x, D's enclosure, refined until it excludes 0, is widened by c units of its larger end's binade at
  C's precision and narrowed to the values of that precision. At an exact case D is a rational, such as 1/3,
  that need not be a value of C: D~ is then a value of C's precision within c ulps of it, found by exact
  arithmetic, and it is 0 at D = 0.
- For a box with midpoint x and half-width w, D's range is its enclosure at x widened by (pi**2 / 3) w on each
  side, the constant rounded up: sinc''(x) = -integral over s in [0, 1] of (pi s)**2 cos(pi x s), at most
  pi**2 / 3 in magnitude. The range is widened by c units of its larger end's binade.
- g D~ over the box of g and D~'s range is taken at its four corners; Lemma 1 widens it for the rounding in C,
  and Lemma 3 gives the bounds.
- A box that may hold a non-finite value has no bound; a stored non-finite x gives the reference's special value
  (NaN).

The normal answer is D rounded once to nearest even at C's precision with a 20-bit exponent field, then fl(g D)
in C and the rounding to O.

**`formula`** is PyTorch's backward as written (`FunctionsManual.cpp`, `sinc_backward`), a sequence of tensor
operations, each with its output in the tensor's format:

    p = fl(x c(pi)),    q = fl(fl(x x) c(pi)),
    grad_x = fl(g fl(fl(fl(p cos(p)) - sin(p)) / q)),    and 0 where q = 0,

cos and sin within c ulps. It is the chain of this library's operations (`multiply`, `cos`, `sin`, `subtract`, and
`divide`), each with its own model, so for float16 and bfloat16 inputs each step is computed as that operation is (a
product with the scalar in float32, with c(pi) read as float32) and rounded to the tensor's format before the next
step starts. It is measured from the reference and not joined with it. Where q's range may be 0 (a box holding 0, or
reaching values where x x underflows), the bounds are the hull of +0, the `where` branch for every g, and the chain
over the part of the box where q is nonzero, taken on each side of 0 separately (`foundations.md`,
Branches over a box).

- The difference p cos(p) - sin(p) cancels for a small x (it is about p**3 / 3 from terms of size p), and next to
  a zero of D.
- q is 0 where x x underflows to 0, and the result is 0 there, though D is about -pi**2 x / 3.
- Where p, fl(x x), or q may overflow, the range is taken past it by IEEE rules (`foundations.md`, A chain past
  an infinite intermediate): cos and sin of an infinite p are NaN, and `may_be()` names NaN; q overflows first
  (float32 |x| from about 1.04e19, float64 from about 7.6e153) while p is finite, and there the quotient by q is a
  zero, though D is about (-1)**x / x, a normal value. In float16, where each step is stored in the format, q
  overflows from |x| about 144.5 and p from about 20,860: between them the gradient is 0 at every x, an integer or
  not, though D is about cos(pi x) / x (0.00615 at x = 150.125), and past 20,860 it is NaN.

There the default reports PyTorch as off and this method holds it.
