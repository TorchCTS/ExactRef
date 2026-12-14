# tanh: proof

`exactref.tanh(x)` is the elementwise hyperbolic tangent. This file proves
that its reference output is the exact tanh(x) rounded once, and that
`tolerance()` bounds every correct implementation, for real, integer,
bool, and complex inputs.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place (`foundations.md`, Elementwise library functions). Its default is
1.0001: SLEEF, which PyTorch's CPU kernels call, documents 1.0001 for its
float32 tanh, and on the 2,097,152 float32 inputs with |x| in [2**-24, 1.25 *
2**-24) it returns the value one step from x on the far side of the exact
value, 1.00000002 units from it. No other float32 input is past 1 unit.

## The reference output

For a finite x != 0 of a binary format,

    tanh(x) = (E - 1) / (E + 1),    E = exp(2 x),

a nonconstant rational function, with rational coefficients, of the
transcendental E, so it is transcendental (`foundations.md`, Transcendental
values). So it is never where a rounding changes, and the reference is its
one rounding to O from one unit interval at P + 2 bits,
P = max(precision of O, 128). tanh is odd, and for a = |x| the magnitude is

    tanh(a) = A / (A + 2),    A = exp(2 a) - 1,

which grows with A. Lemma J's ends A_lo <= A <= A_hi at p + 3 bits give
A_lo / (A_lo + 2) and A_hi / (A_hi + 2), each sum and quotient rounded
outward at p + 8 bits (`logistic_ends`). Next to zero the enclosure's width
is relative to the value, as Lemma J's is. `rounded` holds the rounding and
`exact` the interval. tanh of a zero is that zero, with its sign.

**Special values.** tanh(+inf) = 1 and tanh(-inf) = -1, exactly;
tanh(NaN) = NaN.

**Integer and bool inputs.** As exp's: float32 unless `dtype` says
otherwise, and the reference is the function of the integer itself.

**Just inside 1.** Far from zero the magnitude is 1 - 2 / (E + 1), closer
to 1 than an enclosure at the cap can resolve. As for expm1 just above -1
(`expm1.md`), the value is transcendental and lies strictly inside every
enclosure of it, so an enclosure [1 - d, 1] of the magnitude puts it in the
unit interval that ends at 1. The quotients above give such an enclosure;
for 2 a >= 2**21, where the kernel does not enclose the exponential, the
magnitude is within 2**-LIMIT of 1 and below it, and the kernel takes
[1 - 2**-p, 1] itself. So tanh(1e30) in float32 is 1 to nearest and the
value below 1 toward zero.

## The model, uncertain inputs, and the normal answer

tanh increases, and the sections of `foundations.md`, Elementwise library
functions (The model, Uncertain inputs, and The normal answer), hold for it as
written, with the enclosure above in Lemma X's place. Its own points:

- tanh takes both signs, so no value of S(v) is left out.
- Over a box, tanh's interval may cross 0 and span binades, so each end is
  widened at its own binade, as the exponentials' are (`foundations.md`,
  Elementwise library functions, Uncertain inputs; `foundations.md`, A library
  value over a positive range, In a format's range): the lower end to the
  lowest of v - u ulp_C(|v|) over the interval, the upper end to the highest of
  v + u ulp_C(|v|); and Lemma 3 rounds each end to O at its own binade. Every
  exact value v lies in (-1, 1), where ulp_C(v) <= ulp_C(1/2), so a library
  value Q, a value of C, has |Q| <= |v| + u ulp_C(v) < 1 + u ulp_C(1/2): both
  ends are held inside [-B, B], B the largest value of C below 1 + u
  ulp_C(1/2), which is 1 for u <= 2 (the value of C after 1 is 1 + 2
  ulp_C(1/2)). v itself, the rounding left out, is inside (-1, 1).
- An enclosure of tanh's value at an end of the box may reach 1 in
  magnitude, where the value is closer to 1 than its precision resolves
  (Just inside 1). The values stay below 1 in magnitude, so that end of the
  range is +-B (the lowest of v - u ulp_C(v) as v nears -1 from above is
  -1 - u ulp_C(1/2), and the value of C above that is -B), and the other
  end's widening counts the powers of two the values pass, which are those
  up to 1/2 (`elementary.c`'s `bounded_values`).
- A stored value that may be +inf may give 1, and one that may be -inf may
  give -1: the range is widened to hold them, and no infinity flag is set.
  A stored NaN may give NaN.

## The backward

With the output gradient g,

    grad_x = g (1 - tanh(x)**2) = g * 4 e / (1 + e)**2,    e = exp(-2 |x|).

For finite g != 0 and x != 0 it is a nonzero rational times a nonconstant
rational function of the transcendental e, so it is transcendental, and the
reference is its one rounding from one unit interval. e / (1 + e)**2 grows with
e on (0, 1), so Lemma X's ends of e give its ends, each operation rounded
outward. At x = 0 the factor is 1 and the gradient is g exactly. For 2 |x| >=
2**21 the factor is positive and below every format's smallest step with any g
of a format, and the kernel puts a point there in its place (`foundations.md`,
Elementwise library functions, Far outside the format). Integer inputs have no
gradient.

**Special values.** PyTorch's formula, grad * (1 - result * result), by
IEEE rules on exact values, with result = tanh(x): the factor is positive
for a finite x and +0 at an infinite one (1 - 1).

| | x finite | x = +-inf | x NaN |
|---|---|---|---|
| g finite, nonzero | the value, rounded once | zero of g's sign | NaN |
| g = +-0 | +-0 | +-0 | NaN |
| g = +-inf | +-inf | NaN | NaN |
| g NaN | NaN | NaN | NaN |

**The model.** PyTorch computes grad * (1 - result * result) on the
forward's stored result. Its builds differ in one step: the Linux CPU build
and CUDA fuse result * result into the subtraction, and the macOS build
rounds it first. The model takes 1 - result * result as a two-term sum of
the product kernel (`gemm.md`, on 1 x 1 matrices), whose bounds hold both
forms, and then the product with g by `multiply`, on the forward's result
read by its finite range: the factor, a function of result alone that falls
as |result| rises and is 1 at 0, at the range's ends and at 0 inside it, and
the product at the corners of its inputs' ranges (`foundations.md`, A step
at the corners of its inputs' ranges). The factor is kept in the default
compute format, so that only a model rounding rounds it: PyTorch's kernels
for the 16-bit formats run the formula in float32 and round once, or round
each step to the format, which `compute=` the format describes. The range is
measured from this gradient's own reference (Lemma 3) and holds it, and over
earlier results' boxes the exact gradient rounded once at each of their
values (`foundations.md`, A chain's range holds the reference). The normal
answer is the chain's.

## Complex inputs

`foundations.md`, Elementwise library functions, Complex inputs, states what
the six functions share.

**The two parts.**

    tanh(z) = (sinh 2x + i sin 2y) / (cosh 2x + cos 2y).

For x != 0 and y != 0 both parts are irrational, quotients of sums of
exponentials with the exponents +-2x, +-2 i y, and 0 (`foundations.md`,
Sums of exponentials). On the imaginary axis the real part is a zero of x's
sign and the imaginary part tan y; on the real axis the real part is the
real function and the imaginary part a zero of y's sign. sinh 2|x| is taken
as (A + A / (A + 1)) / 2 with A = exp(2 |x|) - 1 (Lemma J), which keeps the
value next to zero. For 2 |x| >= 64 the real part is +-1 less the offset
(exp(-2 |x|) + cos 2y) / (cosh 2x + cos 2y), which is negative where
cos 2y is below -exp(-2 |x|): the real part then lies outside [-1, 1], and
the reference follows it. For 2 |x| >= 2**21 the offset is below 2**-LIMIT
with the sign cos 2y gives it, and the imaginary part is below every format
with sin 2y's sign.

**Special values.** C's Annex G with glibc's choices:
tanh(+-inf + i y) = +-1 with a zero of sin 2y's sign (of y's sign for a
zero or infinite y, +0 for NaN); tanh(+-0 + i y) for an infinite or NaN y is
+-0 + i NaN; tanh(NaN +- i 0) = NaN +- i 0; every other point with a part
that is not finite gives NaN + i NaN.

**The standard model** is glibc's (`s_ctanh_template.c`): with
t = (int) (emax fl(ln 2) / 2) (44 for float32, 354 for float64), for
|x| <= t, with s = sinh x, c = cosh x, and the cosine and sine of y,
den = <s s + cos(y) cos(y)>, or cos(y)**2 alone where |s| is at most 2**-22
of |cos y|, and the parts fl(fl(s c) / den) and fl(fl(sin y cos y) / den);
for |x| > t the real part is 1 with x's sign and the imaginary part
fl(fl(4 sin y) cos y) divided by fl(exp(2 t)), then again by it where
fl(|x| - t) passes t, or else by fl(exp(2 fl(|x| - t))). A box that reaches
both sides of t, or both cases of fl(|x| - t), takes the hull of each case's
parts. The normal answer (`foundations.md`, Elementwise library functions, Complex inputs, The normal answer) follows the source with
both products in den rounded: where |y| is at most C's smallest normal
value, sin y is y and cos y is 1; where |x| is, s is x and c is 1.

**`double_angle`** is libc++'s, the macOS CPU's: with x' = fl(2 x) and
y' = fl(2 y), d = fl(cosh(x') + cos(y')) and h = sinh(x'), and the parts
fl(h / d) and fl(sin(y') / d), but (+-1, +-0) with h's sign where h and d
are both infinite, and (+-0, +-0) where d alone is. d is infinite exactly
where cosh(x') is (cos(y') cannot carry a finite sum past the format). A
library value is certainly infinite where the exact value passes the largest
finite value by more than the function's ulps there, and certainly finite
where Lemma 1 does not reach past it; a box where either of sinh(x') and
cosh(x') may be both has no bound. An x' past the largest finite value
(2 x rounded to infinity) is taken as that value: both functions overflow
at either. **`kahan`** is thrust's, CUDA's (FreeBSD's `s_ctanh.c`): for |x|
below 22 (11 in float32), t = tan y, s = sinh x, beta = <t t + 1>,
rho = sqrt(<s s + 1>), den = <fl(beta s) s + 1>, and the parts
fl(fl(fl(beta rho) s) / den) and fl(t / den); from there the real part is 1
with x's sign and the imaginary part fl(fl(fl(fl(4 sin y) cos y) e) e) with
e = exp(-|x|). A box across the edge takes the hull of both cases'
parts. It has no bound across a pole of tan y below the edge.
**`quotient`** is Metal's: (tanh x, tan y) divided by
(1, fl(tanh x tan y)) by Smith's method with a division. At x = +-inf and a
finite y != 0 it takes tanh x = +-1 exactly (C's Annex F) through the same
steps, which may leave both parts off the special value (MPS gives
1 - 1.8e-8 i at inf + i in complex64): its bounds there are the model's.
Its other special values are Metal's (`foundations.md`, Elementwise library functions, Complex inputs, Metal's special values). **`sinh_beta`** is
MSVC's, the Windows CPU's, Kahan's form in another order: t = tan y, s = S(x),
b = fl(s <t t + 1>), d = <b s + 1>, and the parts
fl(fl(sqrt(<s s + 1>) b) / d), the root correctly rounded, and fl(t / d).
S is MSVC's `_FSinh` or `_Sinh` (a polynomial below 1, and built on `exp.md`'s
E above), taken as one library value of sinh. Where s or fl(b s) passes the
format, d is infinite and the parts are 1 with x's sign and t 0: the model
takes that branch where it is certain over the whole box (the least |s| a
library value of sinh may take there, squared and less a relative
2**(1 - p) for b >= s and fl(b s)'s rounding, past the overflow threshold, or
|b s| past it), and has no bound where the box reaches both sides of the edge.

**The backward.** grad_z = grad conj(1 - t t) with t = tanh(z). The factor
is four times sigmoid's at 2 z (`sigmoid.md`, Complex inputs), and the
gradient is the complex product of grad and its conjugate, by the same
rules, for |x| >= 2**20 (2 |x| >= 2**21) with sigmoid's far multipliers at
2 z. The model is `multiply` and `subtract` on the forward's result, then
the conjugate, in the formula's order (PyTorch's `tanh_backward`).
