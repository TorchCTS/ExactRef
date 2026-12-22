# softplus: proof

`exactref.softplus(x, beta)` is the elementwise

    softplus(x) = L(beta x) / beta,    L(t) = log(1 + e**t),

at every input (PyTorch's threshold is the named method
`threshold`, not part of the reference). beta is a finite nonzero real that
float64 holds, taken exactly (0 raises `ValueError`: log(2) / beta has no
value there). This file proves that the reference output is the exact value
rounded once, and that `tolerance()` bounds every implementation of the
default model and of `threshold`, forward and backward, for real
floating-point, integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x, with
t = beta x (exact). The compute format is C (precision p_C) and the output
format is O. `ulps` is c, default 1.0001 (log1p's, the larger of the two
library functions' defaults).

## The reference output

**The value.** L(t) > 0 and rises with t, so softplus has beta's sign. At t
= +inf the value is inf with beta's sign, at t = -inf a zero with beta's
sign (+0 for beta > 0), and NaN gives NaN. softplus(0) = log(2) / beta.

**The enclosure** of L(t), each end rounded outward (`activation.c`):

- t <= 0: L = log1p(e**t), e**t by Lemma X;
- t > 0: L = t + log1p(e**-t), no cancellation;
- log1p(e) of a dyadic e in (0, 1]: below 2**-(p + 12), e - e e < log1p(e)
  < e; else Lemma Y on 1 + e (exact) with -top(e) more bits, which covers
  the relative loss of forming 1 + e. It needs at most 2 p + 28 bits. For
  e > 1 (the bounds' use): log e plus log1p(1 / e), the latter below
  2**-top(e) above 2**(p + 12).
- |t| >= 2**21: t < 0 gives L below every format (one point beyond every
  format); t > 0 gives L in (t, t + e**-t) with e**-t < 2**-(2**21), enclosed
  by [t, t + 2**(top(t) - p)] at every precision asked for.

The value is L / |beta| with beta's sign, the division rounded outward; it is
rounded once from one unit interval as `foundations.md`, Transcendental values,
rounded from one unit interval, describes, raising `ReferenceUnavailableError`
at the cap. The references equal Arb's on 630 float32 and float64 inputs at
beta 1 and 100.

**Integer and bool inputs.** The output is float32 unless `dtype` says
otherwise (PyTorch rejects them). The reference is the function of the integer
itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s
Integers read in a floating-point format says. Integers have no gradient.

## The default model

At every input,

    E~ = exp(t) within c ulps of e**t,  L~ = log1p(E~) within c ulps of log1p(E~),
    y = fl(L~ / beta),

E~ and L~ with no exponent limit (exp past C's range would make log1p
infinite where the value is about t), the quotient rounded in C, then the
rounding to O; joined with the reference. PyTorch's z = fl(x beta) is the
method's: exp magnifies its rounding |z| times.

**The bounds.** L~ rises with E~ and E~ with t, so over [t_lo, t_hi] (the
box times beta, its ends swapped for beta < 0) E~ lies between the value of
C's precision (at any exponent) next to e**t_lo - c ulp above it and the one
next to e**t_hi + c ulp below it, ulp the unit of the binade of e**t_hi,
the largest over the box (E - c ulp(E) is not monotone in t where E crosses
a power of two; a library value within c ulps is such a value), and log1p(E~) between log1p at those
two values (Lemma X's and Lemma Y's enclosures, `activation.c`; past 2**21
the valid ends 0 and 2**-(2**21); for t >= 2**21, L(t) + d above and L(t) -
d (1 + d) below with d = c 2**(1 - p_C), as log1p(E (1 + d')) lies within
log(1 + d') of log1p(E) for E~ = E (1 + d'), |d'| <= d). L~ is that range
widened for c units of C's last place at each end's own binade, the lower
end to P (1 - c 2**(1 - p_C)) instead where that is lower and the range
reaches the power of two P above it (log1p's error, no exponent limit;
`foundations.md`, A library value over a positive range, with its
power-of-two case) and narrowed to the values of C's precision in it; y is L~ / beta at
the ends; then Lemma 1 for the rounding in C and Lemma 3 for the rounding to
O.

**The normal answer.** E rounded once to nearest even at C's precision with
a 20-bit exponent field, L = log1p(E) rounded there (from the enclosure of
log1p at the dyadic E), then fl(L / beta) in C. Where e**t passes even that
field, L is log1p(e**t) itself rounded: E's rounding moves it by less than
2**-p_C, below a unit of t there.

## `threshold`

PyTorch's kernel (`Activation.cpp`, `ActivationSoftplusKernel.cu`), with
beta and the threshold held in the default compute format D_C (its
`to<opmath_t>()`), z = fl(x beta):

    y = x                                if z > threshold,
    y = fl(fl(log1p(fl(exp(z)))) / beta) otherwise,

exp and log1p within c ulps in D_C's range (exp(z) underflowing to
subnormals and 0 as the kernel's does). Both branches are chains of this
library's operations (multiply, exp, log1p, divide; x as multiply(x, 1)).
Per element, z's bounds (its chain's finite range and flags) decide the
branch: every value above the threshold gives the x branch, none gives the
other, and a range on both sides gives the hull of both (`above_mask`); a NaN
never passes, and +inf passes a finite threshold or -inf, not +inf or NaN
(z > threshold is false there, as in the kernel). The range is measured from the reference and not joined with
it (a named method). Above the threshold x differs from the value by log(1 +
e**-(beta x)) / beta: at beta 1 and threshold 20 up to 580,163 ulp just above
20 in float64, which the method's tolerance shows; in float32 x is the
correctly rounded value.

## The backward

With the output gradient g,

    grad_x = g sigmoid(t).

**The reference.** sigmoid(t) by Lemma X (`sigmoid.md`), times g, rounded
once; positive, so no sign to decide; past |t| >= 2**21 the far point (t <
0) or [1 - 2**-p, 1] (t > 0). At t = +inf PyTorch's formula z / (z + 1)
gives NaN by IEEE rules (inf / inf), and the reference follows it; at t =
-inf it gives +0, so the gradient is a zero of g's sign.

**The default model** is fl(fl(g E~) / fl(E~ + 1)), E~ = exp(t) within c ulps
and the two inner roundings with no exponent limit; joined with the
reference. It never cancels: with r = 2**-p_C,

    fl(g E~) / fl(E~ + 1) = g (E~ / (E~ + 1)) (1 + d1) / (1 + d2),  |d1|, |d2| <= r,

and E~ / (E~ + 1) is within u of sigmoid(t) relatively (its derivative in
log E is 1 / (E + 1) <= 1). So the quotient lies in g sigmoid(t) times [1 -
f, 1 + f] with 1 + f = (1 + u)(1 + r) / (1 - r): above, the factor is at most
1 + f; below, it is at least (1 - u)(1 - r) / (1 + r) = (1 - u**2) / (1 + f),
and 1 - f is no larger, as 2 - a <= (1 - u**2) / a for a = 1 + f is
(a - 1)**2 >= u**2, which holds as a - 1 >= u. That factor is the bound where
g's box holds 0 or |t| reaches 2**20. Elsewhere the bounds are
tighter, from the same expression:

- E~ ranges over exp's range at t's ends widened by the c ulps at each end's
  own binade and narrowed to C's values (`foundations.md`, A library value
  over a positive range): every E~ the model allows lies there.
- At a value x and a value g, each of E~'s values there (at most 64; more
  takes the box rule) gives fl(g E~) and fl(E~ + 1), each to nearest with
  both neighbours at a tie (Lemma 1), and the quotients at their four
  corners, each rounded outward, are joined: the model's values themselves.
- Over a box, E~ / (E~ + 1) rises with E~, so it lies between its values at
  E~'s ends, and |d1| <= uG, |d2| <= uS with uG half a unit of the binade of
  the largest |g| E~ over the least, and uS that of E~ + 1: a rounding moves
  a value by at most half a unit of its own binade, which is at most the
  largest's. The quotient divided by g then lies in [s_lo (1 - uG) / (1 + uS),
  s_hi (1 + uG) / (1 - uS)], and g's box times that range holds it.

Then Lemma 1 for the quotient's rounding in C and Lemma 3. The normal answer is E rounded with a 20-bit
exponent field, fl(g E) and fl(E + 1) rounded there, then the quotient in C
(g where E passes even that field: the quotient rounds to g there).

**`threshold`**: PyTorch's kernel, g where z passes the threshold, else
fl(fl(g Z) / fl(Z + 1)) with Z = fl(exp(z)) within c ulps in D_C's range,
the branch decided per element from z's bounds as the forward's.
