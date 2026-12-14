# log_gamma: proof

`exactref.log_gamma(x)` is the elementwise logarithm of the gamma function's
magnitude, log |Gamma(x)| (`torch.lgamma`). This file proves that its
reference output is the exact value rounded once, and that `tolerance()`
bounds every implementation of its model, for real, integer, and bool
inputs.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is c, in units of C's
last place (`foundations.md`, Elementwise library functions), default 1.

## The reference output

**The value.** For a finite dyadic x that is not a pole (0 or a negative
integer), Lemma G (`foundations.md`) encloses log |Gamma(x)| at any
precision: for x > 0 the shift to y = x + m, Stirling's series, and the
logarithm of the shift's exact product; for x < 0 the reflection
log pi - log |sin(pi f)| - log Gamma(1 - x), f = x - round(x). Every
enclosure is strict. log Gamma(1) = log Gamma(2) = 0 exactly, and those two
inputs give +0 without an enclosure.

**Its sign.** log |Gamma| changes sign at 1 and 2, and twice between each
pair of negative integers below -2 (-2.457... and -2.747... first), where
|Gamma| falls below 1 between two poles; |Gamma| stays above 2 on (-2, 0).
The kernel finds the sign from the signed enclosure, refined
from 64 bits and doubled up to the cap until it excludes 0, and encloses the
magnitude from then on.

**Rounding it once.** As erf's (`erf.md`, Rounding it once): the value is
rounded from one unit interval, from strict enclosures refined until both
ends floor to one point of the grid, with no appeal to transcendence (no
theorem says log |Gamma(x)| avoids the dyadics at every dyadic x). An
element whose value is itself a grid point (or 0, other than at 1 and 2),
or that the cap leaves undecided, raises `ReferenceUnavailableError`. The
prototype's inputs (every float16 but the poles, and samples of float32 and
float64 against Arb) needed at most 138 bits, for seven float64 inputs
within 2**-50 of a zero.

**Special values.** The limit where it exists; at -inf, where it does not,
the accepted convention:

| x | log_gamma(x) |
|---|---|
| +-0, a negative integer | +inf (both sides go to +inf) |
| +inf | +inf |
| -inf | +inf (no limit: the C standard's lgamma(-inf), Annex F, as PyTorch's) |
| NaN | NaN |

**Overflow.** For x above about 4.1e36 in float32 (2.6e305 in float64) the
exact value is finite and past the format: the reference is its rounding,
an infinity to nearest.

**Integer and bool inputs.** As exp's: float32 unless `dtype` says
otherwise, and the reference is the function of the integer itself.

## The model, uncertain inputs, and the normal answer

The model is one library function, log_gamma within c ulps of its exact value
in C, then the rounding to O: the sections of `foundations.md`, Elementwise
library functions (The model and The normal answer), hold for it as written,
with Lemma G's enclosure in Lemma X's place. The function takes both signs, so
no library value is clipped at zero. Each comparison of the value with a
rational is decided from strict enclosures; a value equal to one would leave it
undecided at the cap, and raise.

**Uncertain inputs.** An earlier result's box [a, b] = [x - r, x + r] (an
integer input's box first widened by its conversion to float32, as exp's
integer inputs are) has no bound when it holds a pole, an integer <= 0.
Between poles log |Gamma| is convex: its second derivative is
psi_1(x) = sum over k >= 0 of 1 / (x + k)**2 > 0. So its derivative psi(x)
rises, and

- where psi has one sign at a and at b (each found as the value's sign
  above), log |Gamma| is monotone on [a, b], and the range is the ends'
  enclosures in that order;
- where psi(a) < 0 < psi(b), the box holds the one minimum. Each end's
  tangent lies below a convex function, so for t in [a, b]

      f(t) >= f(a) + psi(a) (b - a)    and    f(t) >= f(b) - psi(b) (b - a),

  each with psi at the side that lowers it; the larger of the two is the
  lower end, and the larger end value the upper end (a convex function's
  maximum on an interval is at an end). The loss is at most
  psi_1 (b - a)**2 for psi_1's largest value on the box, tiny beside the
  value for the boxes earlier results give.
- psi(a) > 0 > psi(b) cannot occur (psi rises).

Lemma 1 with c widens the range for the library function, and Lemma 3
gives the bounds. A stored value that may be an infinity gives no bound
(either may give +inf); one that may be NaN may give NaN.

## The backward

With the output gradient g,

    grad_x = g psi(x),

psi the digamma function, log Gamma's derivative (and log |Gamma|'s, for
x < 0 too).

**The reference.** g psi(x), rounded once from |g| times Lemma H's
enclosure of psi (n = 0), as digamma's reference (`digamma.md`). Integer
inputs have no gradient.

**Special values.** PyTorch's formula, grad * digamma(x), by IEEE rules on
exact values, with digamma's special values (`digamma.md`): -inf at +0,
+inf at -0, NaN at the negative integers and -inf, +inf at +inf. So g psi
is an infinity of g psi's sign at +-0 and +inf (NaN for g = 0), and NaN at
the negative integers and -inf.

**The model** is PyTorch's formula as written: psi as digamma's forward
model gives it (within c ulps in C, then rounded to the dtype), then the
product by `multiply`, on that result as an earlier result
(`multiply.md`; `foundations.md`, Results as inputs). Its range is
measured from this gradient's own reference (Lemma 3) and holds it
(`foundations.md`, A chain's range holds the reference). The normal answer
is the chain's. The derivative is one library function, so this model also
keeps the value: no default model of its own is needed.
