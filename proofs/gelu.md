# gelu: proof

`exactref.gelu(x, approximate)` is the elementwise Gaussian error linear
unit: with `approximate="none"`

    gelu(x) = x Phi(x) = (x / 2) C(x),    C(x) = erfc(-x / sqrt 2),

and with `approximate="tanh"` its tanh form, another function:

    gelu_t(x) = (x / 2) C_t(x),    C_t(x) = 1 + tanh(w),
    w = sqrt(2 / pi)(x + k x**3),    k = 0.044715 (the exact decimal).

This file proves that the reference output is the exact value rounded
once, and that `tolerance()` bounds every implementation of the default
model and of the methods `formula` and `polynomial`, forward and backward,
for real floating-point, integer, and bool inputs (complex inputs raise
`TypeError`).

Every statement below is about one element, whose input is written x. The
compute format is C (precision p_C) and the output format is O. `ulps` is c, in
units of C's last place (`foundations.md`, Elementwise library functions),
default 1 for gelu and 1.0001 for the tanh form (tanh's, `tanh.md`).

## The reference output

**The value.** C rises from 0 to 2 and C_t rises from 0 to 2 (w rises with
x: w' = sqrt(2 / pi)(1 + 3 k x x) > 0, and 1 + tanh rises with w), so both
gelus have x's sign and are 0 only at 0. gelu(+-0) and gelu_t(+-0) are +-0,
the zero times a positive factor; at +inf both are +inf, and at -inf both
are -0, the limit from below (PyTorch gives NaN there, -inf times 0, and is
reported as off); NaN gives NaN.

**The enclosure.** For x != 0 (`activation.c`):

- C(x) = erfc(-u) with u = x sqrt(1/2). sqrt(1/2) is enclosed by two
  directed square roots, u by a directed product on each side, and erfc at
  the two dyadic ends -u_lo and -u_hi by Lemma D (`foundations.md`); C rises
  with u, so [erfc(-u_lo)_lo, erfc(-u_hi)_hi] holds C(x). erfc magnifies a
  relative change of u about 2 u**2 times, so u is taken 2 top(x) + 16 bits
  finer than the precision asked for (top(x) capped at 64, beyond which
  Lemma D's far case decides).
- w is enclosed with k = 44715 / 10**6 by a directed rational, sqrt(2 /
  pi) by Lemma M's pi and directed roots, x**3 exactly, each end's factors
  taken on the side that moves w toward that end (x**3 and v = x + k x**3
  have x's sign, so no step cancels); 3 top(x) + 16 more bits cover
  C_t's magnification of w's error (|d log C_t / dw| <= 2, |w| about
  0.036 |x|**3). C_t = 2 / (1 + e**(-2 w)) at w's ends by Lemma X, each
  step rounded outward.
- The value is (x / 2) times C's (C_t's) interval, each end rounded
  outward.

**Far values.** Where Lemma D's argument has u**2 >= 2**21 (x < 0) C is below
2**-LIMIT, and where |2 w| >= 2**21 (x < 0) so is C_t: the value is below every
format's smallest step, and the kernel takes one point beyond every format in
its place, with x's sign (`foundations.md`, Elementwise library functions, Far
outside the format). For x > 0 there, C and C_t are within less than any
precision of 2 below it, so the value is within less than any precision of x
below it: the kernel takes [x - 2**(top(x) - p), x] at p bits, which holds the
value and lies in the unit interval that ends at x at every precision asked for
(`tanh.md`, Just inside 1).

**Rounding it once.** As erf's (`erf.md`, Rounding it once): no theorem
excludes a grid point at a dyadic x, so the value is rounded from one unit
interval at P + 2 bits, P = max(precision of O, 128), refined from P + 18
bits and doubled up to the cap, and `ReferenceUnavailableError` is raised
if the cap comes first. Every enclosure above is strict, so the midpoint
argument holds. The references equal Arb's values rounded once on 630
inputs of float32 and float64, tails, roots of the derivative, and 0
included.

**Integer and bool inputs.** The output is float32 unless `dtype` says
otherwise (PyTorch rejects them). The reference is the function of the integer
itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s
Integers read in a floating-point format says. Integers have no gradient.

## The default model

The mathematics' chain, written so that no step cancels or overflows:

    h = fl(x / 2),    y = fl(h C~),

with C~ the library value of C(x) (of C_t(x)) within c ulps of its exact
value with no exponent limit, |C~ - C| <= c 2**(1 - p_C) C (c units of
C's binade), a value of C's precision, and both
roundings in C, then the rounding to O. The library function takes the
exact argument x with the mathematics' constants (erfc(-x / sqrt 2), not
erfc(-fl(x alpha))); PyTorch's rounded arguments are `formula`'s.

**The bounds.** h is x / 2 widened by Lemma 1 for one rounding in C (exact
unless x / 2 is subnormal in C). C~ lies in C's enclosure widened for c units
of C's last place at each end's own binade, no exponent limit
(`foundations.md`, A library value over a positive range), narrowed to the
values of C's precision in it (a library value is one). At a value x the
enclosure is computed once and gives both ends. The product of the two
intervals is taken by its four corners, rounded outward at w bits; Lemma 1 for
the rounding in C (made, or left out) widens it; then Lemma 3 (`finish.c`)
gives the final rounding to O and the tolerance from the reference. The range
is joined with the reference (`foundations.md`, A chain's range holds the
reference). A far C is the point that stands for it (above): every rounding of
the product is the rounding of the true one, as each step is monotone and the
point lies beyond every format on the same side.

**Uncertain inputs.** For an earlier result's box [x - r, x + r] (finite):
h's interval is the box halved and widened by Lemma 1; C (C_t) rises, so
its range is [C(x - r)_lo, C(x + r)_hi]; the rest as above. A box that may
hold a non-finite value has no bound; a stored non-finite x gives the
reference's special value.

**The normal answer.** h = fl(x / 2) in C, C rounded once to nearest even
at C's precision with a 20-bit exponent field, then fl(h C) in C and the
rounding to O.

## `formula` and `polynomial`

PyTorch's forward (`Gelu.h`, `ActivationGeluKernel.cu`), constants held in
the default compute format D_C (float32 for 16-bit inputs) from C's double
literals, each step rounded to D_C:

    erf form:   h = fl(x 0.5),  E = erf(fl(x alpha)),  alpha = M_SQRT1_2;
    tanh form:  h = fl(x 0.5),  E = tanh(fl(beta <kappa fl(fl(x x) x) + x>)),
                beta = fl(M_SQRT2 M_2_SQRTPI 0.5),  kappa = fl(0.044715);
    y = fl(h fl(1 + E))  or  fma(h, E, h),

the first the source's form, the second the Linux build's (`<a b + c>` is
gemm's one-term product, fused into the sum or rounded first, `gemm.md`), each
library function within c ulps in D_C's range. Both forms are chains of this
library's operations (multiply, add, gemm, erf, tanh), so each form's bounds
are its chain's (`foundations.md`, Results as inputs), and the method's range
is the hull of the two forms' (`any_of.md`), measured from the reference and
not joined with it: a named method, as `erf.md`'s `polynomial`. Each step of a
chain bounds every value its operands may take, so the hull holds every
implementation that computes either form. The last steps take h's and E's
finite ranges and keep the one h equal in both of the fma's slots (The last
steps over a box, below), so where E is near -1 the two h never cancel as
if they were independent. Where the
tanh form's fl(x x) or cube may overflow, the range is taken past it by IEEE
rules (`foundations.md`, A chain past an infinite intermediate): v and w are
then x's infinity, and E = tanh(w) its sign, exactly. fl(x x) is bounded at
the ends of x's range and at 0 where the range holds it, and the cube
fl(fl(x x) x) at the corners of the square's and x's ranges (`foundations.md`,
A step at the corners of its inputs' ranges): over a wide box the square's
bounds as a product of two earlier results reach below 0, and the cube's then
pass the overflow on both sides, where nothing bounds the chain. The steps
after the cube take their inputs' finite ranges too: an earlier result's
radius reaches around a step's value on both sides, and over a wide box the
cube's value lies far from one end of its range (x in [-6, -4]: the cube
-125 +- 91 would put w's high end at -4.40, not -5.47). v = <kappa cube + x> is a
one-term gemm of two distinct inputs that rises with each (kappa > 0, every
rounding and flush monotone), so its range is its bounds' hull at (the
cube's low end, x's low end) and (both high ends); w = fl(beta v) is taken at
v's two ends; and tanh(w) takes tanh's bounds on an earlier result holding
w's finite range (`foundations.md`, A step on a value's finite range), which
hold tanh's library values at every w the chain may store. For an input of
values, not an earlier result, the forward's T also takes only what tanh's
bounds on w as an earlier result allow: an earlier result holding a range a
few values wide, stored at a value of its format, may reach a value past it
on one side, where w as an earlier result, measured from w's reference, may
not. Without flush, in the default
compute format and under the normal standard, v's and w's ranges are their
steps' exact outputs at the corners, which the bounds of the same steps on
their inputs as earlier results hold, and w's reference is theirs, so w as
an earlier result reaches no further than w on that chain: T is never wider
than that chain gives it. Elsewhere T also takes only what tanh's bounds on
that chain's w allow. Each later step is bounded at T's ends, so the form's
range is never wider either.

**The last steps over a box.** h and E are each a step's value, in its
finite range [h_lo, h_hi] and [E_lo, E_hi] (an earlier result's radius would
reach around its own value on both sides). In the source's form S = fl(1 + E)
and the product fl(h S), its rounding in C made or left out before the
rounding to O, are each a rounding of a value monotone in each input, so each
is bounded at the corners of its inputs' ranges (`foundations.md`, A step at
the corners of its inputs' ranges), the product at two corners where S >= 0.
The fma form is one step with h in two slots, F(h, E) = fma(h, E, h), with
its output in D_C. For each choice gemm's model leaves it (`gemm.md`: the
product fused into the sum or rounded first, each rounding to nearest with
either tie or left out, each flush; a C narrower than D_C rounds the sum's h
too) its value is, with R the rounding to C and then to D_C, before the
rounding to O,

    fused:          f = R(s + d_c),        s = h (1 + E),
    rounded first:  g = R(s + d + d_c),    d = R_C(h E) - h E,

d_c being the sum's h rounded to C less h (0 where C holds D_C's values). s
is the exact product of h and 1 + E, monotone in each, and where C holds
D_C's values f = R(s) is monotone in h for each E and in E for each h, so it
lies within the hull [L, U] of F's bounds at the box's four corners. Where
every E is at least -1, s rises with h, and moves with E in h's direction,
so it is least at (h_lo, E_lo if h_lo > 0, else E_hi) and greatest at (h_hi,
E_hi if h_hi > 0, else E_lo), the two corners evaluated. E passes -1 where
its bounds do: tanh's and erf's only for c > 2, where c units of C at a
value just inside -1 reach -1 - 2**(1 - p_C) (`tanh.md` and `erf.md`,
Uncertain inputs). Then all four are.

g is not monotone in h: |d| <= ulp_C(h E) / 2 doubles where |h E| passes a
power of two, so a larger h may give a smaller g (in a binary format of 6
bits with E = -29/32, h = 35/8 gives 7/16 and h = 9/2 gives 3/8), and nor is
f where C is narrower than D_C (d_c jumps likewise). For one h (h_lo = h_hi)
both are monotone in E, as R_C(h E), the sum, and its rounding are, d_c
being fixed, and the corners hold them. Otherwise let H and M be the largest
|h| and |E| in the box, and N the narrower of C and D_C, p its precision and
2**e its smallest normal number, so that half a unit of either format at a
value t is at most u(t) = (|t| + 2**e) 2**-p. s is least at a corner
evaluated, where the fused choice with the sum's h exact gives R(s_min),
within F's bounds there (one rounding of s in C is within gemm's error, and
Lemma 3 holds its rounding to D_C), so R(s_min) >= L. Every value is R(v) or
D_C's rounding of v, with v >= s_min - |d| - |d_c|, and |s| + |h E| <=
H (|1 + E| + |E|) <= H (1 + 2 M):

- C is D_C: R(s_min) = fl(s_min) >= L gives s_min >= L - u(s_min), so

      g >= fl(s_min - |d|) >= RD(L - W),
      W = RU((H (1 + 2 M) + 2**(e + 1)) 2**-p),

  and g <= RU(U + W) likewise.
- C is narrower: C's values are D_C's, so R = R_C, s_min >= L - u(s_min),
  and every value is at least RD_C(v) >= RD_C(L - u(s_min) - u(h E) - u(h)),
  the three at most (H (2 + 2 M) + 3 2**e) 2**-p.
- C is wider: from R(s_min) = R_D(a) >= L with a = R_C(s_min), a >= L - u(a)
  and s_min >= a - u(s_min); D_C's values are C's, so RD_D(R_C(v)) >=
  RD_D(RD_C(v)) = RD_D(v), and every value is at least RD_D(L - u(a) -
  u(s_min) - u(h E)), with |a| <= |s_min| (1 + 2**-p) + 2**(e - p): the three
  at most ((2 + 2**-p)|s| + |h E| + (3 + 2**-p) 2**e) 2**-p.

So W = RU((H (3 + 4 M) + 2**(e + 2)) 2**-p) where C is not D_C, and where
h's range is more than one value the fma's range is [RD_N(L - W),
RU_N(U + W)], each end rounded outward in N. With flush, an h below 2**e may
be read as zero in either slot (in the fused choice too) and R_C(h E) may be
a zero: each moves the value before the last rounding from the unflushed one
by less than 2**e max(1, M) (a product read as zero) plus 2**e (the added h);
and a last rounding of a value below 2**e may give 0. W then grows by
2**e (3 + M): 2**e (max(1, M) + 1) for the moves, and 2**e more, so that
wherever a value below 2**e is possible, L < W + 2**e (max(1, M) + 2) puts
the low end at or below 0 (the high end likewise). An end that passes N's
largest value stays at it, with that infinity among the flags.

Where C holds D_C's values, every E is at least -1 and h has one sign (and
with flush |h| >= 2**e throughout), the fma's value has h's sign or is 0, so
the end on the other side of 0 is held at 0. For h <= 0, s = h (1 + E) <= 0;
and h E <= -h, so R_C(h E) <= R_C(-h) = -h, as h is a value of C, and the
sum R_C(h E) + h <= 0 (h E + h, its rounding left out, too). Every rounding
of a value at most 0 is at most 0, a flush to zero included, and with flush
neither slot reads h as zero, while a product flushed to zero leaves h. h >= 0
likewise. None of this needs h's range to be more than one value, so the end
is held at a point too. A narrower C may round the sum's h and h E apart (at
E = -1 and a tie, on either side), so there the range keeps both ends. The
rounding to O then takes the fma's range at its two ends, a step of one
input.

Without flush, in the default compute format and under the normal standard,
F's bounds at a corner are its exact outputs there, fl(s) and
fl(fl(h E) + h) each with either tie (`module.c`'s `fma_ends`), where
gemm's error bound would reach about 4 |h| 2**-p around s at E near -1.

**oneDNN's order.** On Arm PyTorch sends the tanh form forward to oneDNN
(below), which halves after the sum: y = fl(fl(fma(E, x, x)) / 2) in
float32. Where D_C is float32 the method holds this order too, at every E
it admits, for c <= 2**23 (a library value within its own magnitude).
Write v = x (1 + E), s = fl(v) and h = fl(x / 2), for a value x and such
an E. While s is finite, fl(s / 2) = fl(h + h E), the fma form's value:

- |x| >= 2**-124 and |v| >= 2**-125 (or v = 0): h = x / 2 exactly, and
  halving maps float32's values from 2**-125 up onto those from 2**-126
  up, ties included, so fl(s / 2) = s / 2 = fl(v / 2) = fl(h + h E) (at
  v = 0 both are +0).
- |x| < 2**-124: fl(x x) = 0, so w = fl(beta x) and |w| <= |x|. E lies
  within c units of tanh(w)'s binade, at most |tanh(w)| when that is
  normal and at most 2**-126 when it is subnormal, so |E| <= 2 |x| +
  2**-126 and |x E| < 2**-246, below 2**-150, half the smallest step:
  s = x and fl(h + h E) = h, so both are h (a zero's sign aside, which
  the source's form, h fl(1 + E) = h, gives).
- |x| >= 2**-124 and 0 < |v| < 2**-125 does not occur: it needs
  |1 + E| < 1/2, so E in (-3/2, -1/2), where float32's values are
  multiples of 2**-24 and |v| >= |x| 2**-24; and |E| > 1/2 needs
  |tanh(w)| > 1/4 (|E| <= 2 |tanh(w)| as above), so |w| > 1/4 and
  |x| > 1/4 (|w| <= |x| for |x| <= 1, beta (1 + kappa) < 1 with every
  rounding counted), hence |v| > 2**-26.

s overflows only for x > L / 2, L float32's largest value: |E| < 2 (as
above), so |v| < 3 |x| reaches 2**128 - 2**103 only for |x| > 2**126,
past the cube's overflow, where E is x's sign exactly: v = 0 for x < 0,
and v = 2 x for x > 0, which rounds to +inf exactly for x >= 2**127, the
values above L / 2. There y = +inf. So the fma form's bounds, with +inf
rounded to O at the elements whose x (the high end of its range) passes
L / 2, hold oneDNN's order. Only there do the bounds widen; D_C float64
(no oneDNN kernel) is unchanged.

`polynomial` is `formula`'s erf form with E from erf's `polynomial` method
(`erf.md`), or the standard's erf within c ulps (the C library's, which the
Mac CPU calls on a thread's scalar tail): their `any_of`. It takes float32
and 16-bit inputs; the tanh form has no polynomial and raises `ValueError`.

## The backward

With the output gradient g,

    grad_x = g D,    D = Phi(x) + x phi(x) = C(x) / 2 + x e**(-x x / 2) / sqrt(2 pi),

and for the tanh form

    D_t = C_t / 2 + (x / 2)(1 - tanh(w)**2) sqrt(2 / pi)(1 + 3 k x x).

**The reference.** D (D_t) is enclosed term by term: C as above, phi(x) by
Lemma X's e**(-x x / 2) (x x / 2 exact) and sqrt(2 pi) by Lemma M, 1 -
tanh(w)**2 = 4 e / (1 + e)**2 with e = e**(-2 |w|) at w's ends (it falls as
|w| grows), each product and sum rounded outward. D changes sign once, near
x = -0.7518 (D_t near -0.7517): its sign is decided by refining the enclosure
from 64 bits until it excludes 0 (`ReferenceUnavailableError` at the cap),
and the value g D is rounded once from strict enclosures as the forward.

- For x >= 2, D - 1 lies in (0, x phi(x)) (D falls from its maximum at
  sqrt 2 toward 1 and Phi(x) > 1 - phi(x) / x), and D_t - 1 in (0, 2 x (1 +
  x x) e**(-2 w)): where that bound is below 2**-(p + 2) the kernel takes
  [1, 1 + 2**-p], which holds the value at every precision asked for; this
  avoids refining 1 + a vanishing term bit by bit.
- For x x / 2 >= 2**21 (|2 w| >= 2**21) with x < 0, D is negative and below
  every format's smallest step: one point beyond every format, negative.
- D(0) = D_t(0) = 1/2.

**Special values.** At x = +-inf PyTorch's formula, cdf + x pdf (the tanh
form's left + right derivatives), is NaN by IEEE rules (+-inf times 0), and
the reference follows it, as erfcx's does (`erfcx.md`); NaN gives NaN. A
zero g gives a zero of g's sign times D's.

**The default model** is fl(g D~) with D~ the derivative as one library
function within c ulps of its exact value with no exponent limit, joined
with the reference: PyTorch's cdf + x pdf reaches the values near the root
from terms of size 1, which this model never forms. For a value x the
kernel refines D's enclosure until it excludes 0 and is within 2**-(p_C + 8)
of its magnitude (or the cap), widens it by c units of the larger end's
binade at C's precision and narrows it to the values of that precision,
multiplies by g's interval (four corners), and applies Lemma 1 and Lemma 3
as the forward. For a box, D's range is taken by interval arithmetic over the
box: C (C_t) rises with x, phi falls with |x|, 1 - tanh(w)**2 falls with |w|,
and 1 + 3 k x x rises with |x|, each factor's range from its ends (and 0 for
|x| or |w| where the box holds 0), combined by interval products and sums,
which hold every value D takes on the box; past 2**21 the factors use valid
ends (0, or 2**-(2**21)) in place of the far point. The normal answer is
D rounded once at C's precision with a 20-bit exponent field, then fl(g D)
in C.

**`formula`** is PyTorch's backward as written (`Activation.cpp`,
`GeluBackwardKernelImpl`; `ActivationGeluKernel.cu`), in D_C:

    erf form:   cdf = fl(0.5 fl(1 + erf(fl(x alpha)))),
                pdf = fl(kBeta exp(fl(fl(x x) (-0.5)))),  kBeta = fl(M_2_SQRTPI M_SQRT1_2 0.5),
                grad_x = fl(g <x pdf + cdf>);
    tanh form:  T = tanh(fl(beta <kappa fl(fl(x x) x) + x>)),
                left = fl(0.5 x),  left' = fl(0.5 fl(1 + T)),  T' = <-T T + 1>,
                inner' = fl(beta <fl(3 kappa) fl(x x) + 1>),
                grad_x = fl(g <fl(left T') inner' + left'>),

each `<a b + c>` fused or rounded first (gemm), exp and tanh within c ulps
in D_C's range; with `polynomial` the erf is as in the forward. The chain's
range is measured from the reference and not joined with it. Past an overflow
it is taken by IEEE rules (`foundations.md`, A chain past an infinite
intermediate): where fl(x x) is inf, exp(-inf) = 0 makes the erf form's sum
<x 0 + cdf>, and the tanh form's inner' is inf against T' = 0, a NaN; where
only the cube is, T is x's sign and T' = <-T T + 1> exactly 0. The square and
the cube are bounded as in the forward, and q = fl(fl(x x) (-0.5)) at the ends
of the square's range. exp(q) takes the bounds both exp of q and exp of an
earlier result holding q's finite range allow (`foundations.md`, A step on a
value's finite range): q's reference and tolerance reach past its range on
one side, above 0 for a wide box, where exp may overflow.

Every later step takes its inputs' finite ranges likewise (`foundations.md`,
A step at the corners of its inputs' ranges; `activation.py`'s `_at_ends`):
fl(1 + E), fl(1 + T) and their halves; pdf = fl(kBeta exp(q)); inner', whose
sum rises with the square, then its product with beta; fl(left T'), a
product with T' at least 0 where it is (all four corners elsewhere); the sums
<x pdf + cdf> and <fl(left T') inner' + left'>; and the product with g. Each
is one rounding, or a one-term gemm with its product fused or rounded first,
of distinct inputs, monotone in each for every choice. A sum <p q + c> with
q >= 0 (pdf; inner' > 0) rises with c, with p, and with q in p's sign, so it
is least at (p_lo, q_hi if p_lo < 0 else q_lo, c_lo) and greatest at
(p_hi, q_hi if p_hi > 0 else q_lo, c_hi). T' = <-T T + 1> has T in both of
its product's slots: as a function of T alone it is fl(1 - fl(T T))
(rounded first) or fl(1 - T T) (fused), each falling as |T| grows, and 1 at
T = 0 for every choice (a flush that reads T as 0 in one slot needs
|T| < 2**e, so T T is far below 1's last place), so its range is its bounds'
hull at T's two ends and 1 where T's range holds 0. Without flush, in the
default compute format and under the normal standard, a corner's bounds of a
one-term gemm are its exact outputs (`fma_ends`) and those of a product with
a constant its exact roundings (`product_ends`). The inputs are each a
function of x, taken as independent, so the range over a box is that over the
box of their ranges: x in [-4, -2] gives [-0.446, 0.0226] for the tanh form
against gradients in [-0.086, -3e-4]. At a point the steps take the library
values' ranges: at x = -100 the tanh form gives [-0.0064, 3e-8], its values
with T = -1 + 2**-24 and -1.

## oneDNN's kernels (`onednn`)

PyTorch sends gelu on a contiguous CPU tensor to oneDNN (`Activation.cpp`,
`use_mkldnn`): the erf form forward and backward on every CPU, float32, and
bfloat16 or float16 where the CPU reports them; the tanh form forward only on
Arm. oneDNN 80afa710 (PyTorch 2.14.1) and b38f97eb (2.15.0) compute them as
follows (`jit_uni_eltwise_injector.cpp` of `src/cpu/aarch64` and `src/cpu/x64`,
`math_utils.hpp`), every operation in float32 rounded to nearest, `fma` rounded
once, c = 1/sqrt 2 and the other constants the float32 values the source gives:

- **SVE at 16 bytes, erf forward** (the lookup table): a = min(|fl(x c)|,
  3.9375), r = fl(fl(a + 2**16) - 2**16) (the nearest multiple of 1/128), i its
  index (at most 512), d = fl(a - r), t = fma(-fl(d d), fma(1/3, d, r), d), E =
  fma(S_i, t, R_i) (1 where |fl(x c)| > 3.9375) with x's sign, y = fma(h, E,
  h), h = fl(x / 2). R_i = erff(i / 128) and S_i = fl(K expf(fl(-r r))), K =
  fl(2 / sqrt pi), are the C library's, computed when the kernel loads.
- **SVE, erf backward**: R = fl(x c), Q = exp(-fl(R R)) by the kernel's exp
  (clamped to [ln FLT_MIN, ln FLT_MAX], u = fl(v log2 e), n = floor(u), f =
  fl(u - n), t0 = fl(f + 1), FEXPA's 2**(j / 64) from t0's top bits, scaled by
  2**n, times fma(fma(c2, s, c1), s, 1) for s t0's low 17 bits), T = fl(fl(R /
  sqrt pi) Q), W = fl(1 / fma(p, |R|, 1)), E = R's sign times fma(fl(-Q W),
  P(W), 1) with P Abramowitz and Stegun's polynomial by fma, grad_x = fl(fma(E,
  1/2, fl(T + 1/2)) g).
- **SVE, tanh form forward**: G = fl(fma(fl(x x), k, 1) fl(x sqrt(2/pi))),
  tanh(G) = fl(1 - fl(2 / fl(exp(fl(2 G)) + 1))) by the same exp, or
  fl(fma(fl(G G), -1/3, 1) G) where |G| < 0.05; y = fl(fma(tanh, x, x) / 2).
- **AVX-512, erf forward**: 25 minimax polynomials of degree 5 in |x|, picked
  by |x|'s encoding (the index (bits(|x|) + 0xc21fffff) >> 21, kept in [1, 24],
  23 past 0x40b15cee), evaluated by fma; y = fl(fl(x fl(1 +- P)) / 2).
- **AVX-512, erf backward**: as SVE's, with the x64 exp (clamped, u =
  floor(fl(fl(v log2 e) + 1/2)), r = fma(-u, ln 2, v), a degree-5 polynomial by
  fma, times the float32 whose exponent field is u - 1 + 127 (2**(u - 1), or 0
  where u = -126 or v is below ln FLT_MIN), times 2).
- **16 bits**: the float32 sequence on the exact conversion, the result rounded
  once to the format. On Arm the backward is the reference kernel: fl(fl(g / 2)
  fma(fl(v K), expf(fl(-v v)), fl(1 + erff(v)))), v = fl(x c), the C library's
  functions, the fma from the compiler's contraction; for bfloat16 a subnormal
  float32 result is flushed to zero first.

**Flush to zero.** Under `torch.set_flush_denormal(True)` the CPU flushes in
every float32 operation of these kernels (MXCSR's DAZ and FTZ on x86, FPCR.FZ
on Arm): an operand that is subnormal is read as a zero of its sign, and a
result that is tiny is a zero of its sign, tiny by the CPU's rule
(foundations.md, Flush to zero between formats): on Arm a result whose exact
value is below 2**-126, on x86 one that stays below 2**-126 when rounded to 24
bits with no limit on the exponent. With flush the C runs the sequence with
that arithmetic, Arm's rule for SVE and x86's for AVX-512; the reference
backward's v and fl(-v v) are flushed by Arm's rule before the library's
functions take them, and the C library's subnormal results are read as zero. A
subnormal x is read as a zero of its sign, so the forward gives a zero of x's
sign there. The conversions to the 16-bit formats do not flush (PyTorch sets no
FZ16), and float32 values that are 0 or at least 2**-126 do not round to
bfloat16 subnormals. Threads that do not flush may compute part of an array, so
the range also holds the unflushed kernel's output; the normal answer is the
flushing kernel's. Reading as zero and the flushing roundings are monotone, so
the corners still give the ends.

These sequences reproduce PyTorch's outputs bit for bit on every recording (an
ARM Linux CPU and an x86-64 CPU) and on 16.7 million crafted inputs.

**The model.** Each step is a function of its operands that rounding to nearest
makes monotone in each of them, with the sign of the others fixed (a product, a
sum, an fma, a quotient by a positive divisor, a comparison's branch on a
point). For a value x and gradient g every operand is a point but the values
from the C library: R_i, expf(fl(-r r)), and the reference backward's erff(v)
and expf(fl(-v v)), each within c ulps of its exact value (the library
functions' model, default c = 1). The kernel's result is then a function of
those few values, monotone in each of them, so over their ranges it lies
between its values at the ranges' corners: the C (`csrc/onednn.c`) runs the
kernel at each corner (four) and takes the least and the greatest. A NaN is not
ordered, so the ends are those of the corners whose result is not NaN, and NaN
is a possible output where a corner gives it. NaN can also arise between the
corners: in the reference backward fl(g / 2) is infinite where g is, and where
the inner factor fma(fl(v K), expf, fl(1 + erff)) is negative at one corner and
positive at another, it may be 0 between them, so the product may be NaN there;
NaN is then a possible output too. Where the kernel takes nothing from the
library (AVX-512's kernels, SVE's float32 backward) the range is one value, the
kernel's exact output. The 16-bit rounding and bfloat16's flush are monotone,
so they apply to the ends. The range is measured from the reference and not
joined with it. The arithmetic is emulate.c's, in integers (Lemma E). Only
arrays are taken: the kernels are not monotone in x (the index steps), so an
earlier result's range of x is not bounded by its ends.
