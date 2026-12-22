# erf: proof

`exactref.erf(x)` is the elementwise error function,
erf(x) = (2 / sqrt(pi)) times the integral of e**(-t t) from 0 to x. This
file proves that its reference output is the exact erf(x) rounded once, and
that `tolerance()` bounds every implementation of its model, for real,
integer, and bool inputs.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is c, in units of C's
last place (`foundations.md`, Elementwise library functions), default 1.

## The reference output

**The value.** erf is odd and increasing. For a finite x != 0, Lemma D
(`foundations.md`) encloses |erf(x)| at any precision: the series below 7
and 1 - erfc(|x|) by Laplace's continued fraction from 7. erf(+-0) is +-0,
erf(+-inf) is +-1, and erf(NaN) is NaN.

**Rounding it once.** No theorem says erf(x) is transcendental at every
dyadic x != 0 (`foundations.md`, Transcendental values, covers values built
from e**a alone), so nothing here relies on it. The value is rounded from
one unit interval at P + 2 bits, P = max(precision of O, 128), with the
enclosure refined from P + 18 bits and doubled up to the cap (2**14 bits).
Lemma D's enclosures are strict (the value lies strictly inside each), so
an enclosure whose two ends floor to the same r on that grid puts the value
strictly inside (r, r + 1) 2**-u, and the rounding of the interval's
midpoint is the value's (`foundations.md`, Transcendental values, One unit
interval: that argument uses only the strict inclusion). The enclosures
shrink to the value, so the refinement ends unless the value is itself a
point r 2**-u of that grid; then, or if the cap comes first, the operation
raises `ReferenceUnavailableError` and returns nothing. No input of the
prototype (every float16, and samples of float32 and float64, against Arb)
needed more than the first precision.

**Just inside 1.** For |x| >= 7, erf's magnitude is 1 - erfc(|x|), and for
x**2 >= 2**21 that is within 2**-LIMIT of 1 and below it (Lemma D, 5): the
kernel takes [1 - 2**-p, 1] for the magnitude, which puts it in the unit
interval that ends at 1, as tanh does (`tanh.md`, Just inside 1).

**Integer and bool inputs.** As exp's: float32 unless `dtype` says
otherwise, and the reference is the function of the integer itself.

## The model, uncertain inputs, and the normal answer

The model is one library function, erf within c ulps of its exact value in C,
then the rounding to O. erf increases, and the sections of `foundations.md`,
Elementwise library functions (The model, Uncertain inputs, and The normal
answer), hold for it as written, with Lemma D's enclosure in Lemma X's place:
an earlier result's box [x - r, x + r] maps to [erf(x - r), erf(x + r)], each
end enclosed. Its own points:

- erf takes both signs and is bounded by 1 in magnitude: a library value
  within c ulps of a value next to 1 may be 1 itself, and is kept.
- Over a box, erf's interval is widened as tanh's is (`tanh.md`, The model,
  uncertain inputs, and the normal answer): each end at its own binade, both
  held inside [-B, B], B the largest value of C below 1 + c ulp_C(1/2) (1
  for c <= 2), an enclosure end at +-1 giving +-B, and Lemma 3 rounding each
  end to O at its own binade. Every exact value lies in (-1, 1), so the
  argument is tanh's word for word.
- A stored value that may be +inf may give 1, and one that may be -inf
  may give -1: the range is widened to hold them, and no infinity flag is
  set. A stored NaN may give NaN.

## `polynomial`

PyTorch's CPU erf on Arm and x86 in float32 (`Vectorized<float>::erf`, the
NEON, SVE, AVX2, and AVX-512 headers alike) is Abramowitz and Stegun's
7.1.26 in float32, with p = 0.3275911 and a_1 to a_5 = 0.254829592,
-0.284496736, 1.421413741, -1.453152027, 1.061405429 rounded to float32:

    t = 1 / fma(p, |x|, 1),
    r = fma(fma(fma(fma(a_5, t, a_4), t, a_3), t, a_2), t, a_1),
    E = exp(-fl(x x)),
    y = sign(x) fma(fl(t (-E)), r, 1),

every step rounded to float32, and exp within `exp_ulps` (default 2.5).
Over every float32 input each output on the Arm CPUs is exactly this
sequence with E at most two steps from the float32 nearest the exact
exponential: Arm's `expf` (`vexpq_f32_u20`), or SLEEF's for a group of four
lanes with an |x x| above 87.3, so one element can give different outputs in
different tensors, all inside the sequence with E within 2.5 ulps. Its
absolute error is about 1.5e-7, so no number of ulps holds it at the
standard: near 0 it returns 0. For a value x, t and r are one
point each, and y decreases in E (t > 0, and r > 0: its float32
minimum over t in [0, 1] is 0.239; so fl(t (-E)) does not rise as E grows,
and neither does the fma with r > 0): the
bounds are the sequence at E's two ends, with the sign of x. 16-bit inputs
are computed in float32 and rounded once (PyTorch's 16-bit erf on these
CPUs converts to float32 and back). Float64 has no polynomial on any
device: the method takes float32 and the 16-bit formats only, and raises
`ValueError` otherwise. An earlier result's box takes the union of the
sequence's bounds at every value of C in it, up to 2**16 values, rounded to
O at each end's own binade (`foundations.md`, Lemma 3); a wider box has no
bound under this method.

## The backward

With the output gradient g,

    grad_x = g D,    D = (2 / sqrt(pi)) e**(-x x).

**The reference.** D is enclosed by Lemma X's e**(-x x) and Lemma D's sqrt(pi),
each end rounded outward, and g D by the product with g: rounded once from
strict enclosures, as the forward (above). At x = 0, D = 2 / sqrt(pi). For x**2
>= 2**21, D is positive and below every format's smallest step with any g of a
format, and the kernel puts a point there in its place (`foundations.md`,
Elementwise library functions, Far outside the format). Integer inputs have no
gradient.

**Special values.** PyTorch's formula, 2 / sqrt(pi) * exp(-(x * x)) * grad,
by IEEE rules on exact values: D is positive for a finite x and +0 at an
infinite one.

| | x finite | x = +-inf | x NaN |
|---|---|---|---|
| g finite, nonzero | the value, rounded once | zero of g's sign | NaN |
| g = +-0 | +-0 | +-0 | NaN |
| g = +-inf | +-inf | NaN | NaN |
| g NaN | NaN | NaN | NaN |

**The default model** is fl(g D) with D the derivative as one library
function within c ulps in C and no exponent limit (D is never formed with
x x rounded first), joined with the reference (`foundations.md`, A chain's
range holds the reference). D's range, at a value x or over a box, is
widened by the c ulps at each end's own binade and narrowed to the values of
C's precision (`foundations.md`, A library value over a positive range).
It holds the value wherever PyTorch's formula does not lose it. Over an earlier result's box the product's rounding in C
and the final rounding are monotone, so each end is rounded at its own
binade (`foundations.md`, Lemma 1, One rounding at each end), and a box
where D falls far keeps its lower end near D's least value.

**`formula`** is PyTorch's formula as written (`derivatives.yaml`):
fl(fl(k fl(exp(-fl(x x)))) g), each tensor operation rounded to the dtype,
with k = fl(2 / sqrt(pi)) (float32 for the 16-bit dtypes, as PyTorch's
opmath scalar) and exp within c ulps in the dtype's range. It loses the
value where exp(-fl(x x)) goes subnormal while the gradient is normal, and
where x x is rounded before the exponential (65 ulps near |x| = 10 in
float32). It is a gradient method: the forward is checked under its own
model or `polynomial`.
