# mish: proof

`exactref.mish(x)` is the elementwise

    mish(x) = x tanh(softplus(x)) = x T(x),    T(x) = tanh(L(x)),    L(x) = log(1 + e**x).

This file proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every
implementation of the default model and of the method `formula`, forward and backward, for real floating-point,
integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The compute format is C (precision p_C) and
the output format is O; D_C is the default compute format, the tensor's format in float32 and float64 and float32
for inputs of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at least float32's
precision is its own). `ulps` is c, in units of C's last place, default 1.0001 (log1p's and tanh's, the largest of
the three library functions' defaults).

## The reference output

**The value.** L is positive and rises, so T lies in (0, 1) and rises with x, and mish(x) has x's sign and is 0
only at 0. mish(+-0) is +-0. mish(+inf) is +inf, and mish(-inf) is -0, the limit from below (PyTorch gives NaN
there, -inf times 0, and is reported as off). NaN gives NaN.

**A closed form.** With u = 1 + E and E = e**x, tanh(log u) = (u - 1 / u) / (u + 1 / u), so

    T = (u**2 - 1) / (u**2 + 1) = (E**2 + 2 E) / (E**2 + 2 E + 2),    1 - T = 2 / (u**2 + 1).

**Never a grid point.** For a dyadic x != 0, E is transcendental (Lindemann), T is a nonconstant rational function
of E with rational coefficients, and x is a nonzero rational, so mish(x) is transcendental (`foundations.md`,
Transcendental values). There is no exact case but mish(0) = 0.

**The enclosure.** For x != 0, each end rounded outward:

- L(x) as `softplus.md`, The enclosure, gives it: log1p(e**x) for x <= 0, and x + log1p(e**-x) for x > 0, e**-|x|
  by Lemma X;
- T = tanh at L's two ends, by `tanh.md`'s enclosure (The reference output): tanh rises, so the lower end of
  tanh at L's lower end and the upper end of tanh at L's upper end hold T. tanh's enclosure is relative to its
  value, and tanh magnifies a relative change of its argument at most once (d log tanh(a) / d log a =
  2 a / sinh(2 a) <= 1), so T is as tight, relatively, as L is, at every x: for a very negative x, where T is
  about e**x, nothing is lost;
- the value is x times T's interval, the ends exchanged for x < 0.

**Far values.** For x <= -2**21, T < L < e**x < 2**-(2**21), so |x T| is below every format's smallest step: one
point beyond every format stands for the value, negative (`foundations.md`, Elementwise library functions, Far
outside the format). For x >= 2**21, 1 - T < 2 e**(-2 x), so the value is within less than any precision of x
below it, enclosed by [x - 2**(top(x) - p), x] at every precision p asked for (`tanh.md`, Just inside 1).

**Rounding it once.** The value is rounded once from one unit interval (`foundations.md`, Transcendental values,
rounded from one unit interval), raising `ReferenceUnavailableError` at the cap.

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

The formula's own chain:

    E~ = exp(x) within c ulps of its exact value,    L~ = log1p(E~) within c ulps of log1p(E~),
    T~ = tanh(L~) within c ulps of tanh(L~),          y = fl(x T~),

each library value with no exponent limit (within c 2**(1 - p_C) of its exact value relatively, at any exponent),
the product rounded in C, then the rounding to O. It is joined with the reference.

**It keeps the value.** No step subtracts: each library value is relative to its own exact value, log1p magnifies
a relative change of E~ at most once, and tanh at most once.

**Where PyTorch's chain differs.** PyTorch's chain is the same with every library value in D_C's range.

- Where exp(x) overflows (x above 88.72 in float32), IEEE rules carry it on: log1p(+inf) = +inf, tanh(+inf) = 1,
  and the product is x, which the default holds: the value there is within its last place of x, and T~ = 1 is a
  library value of it.
- Where exp(x) is subnormal, each of PyTorch's library values is within c of D_C's smallest steps, not of the
  value's own unit, and log1p or tanh of 2**-149 may return 0: the CPUs return -0 at x = -102.875, 154 ulps from the
  value (at this x exp alone, within c, would leave about 52; CUDA's exhaustive maximum is 52.0). There `formula`
  holds PyTorch and the default reports it as off.

**The bounds.** Let x lie in [x_lo, x_hi] (a value x is the box [x, x]; an earlier result's box is `foundations.md`'s
Results as inputs).

- e**x lies in [e**x_lo, e**x_hi], each end by Lemma X (past 2**21 the valid ends 0 and 2**-(2**21) below, and
  2**(2**21) with no upper end above). E~ lies in that range widened by c units of each end's own binade
  (`foundations.md`, A library value over a positive range, including its power-of-two case) and narrowed to the
  values of C's precision (`foundations.md`, A library value over a positive range).
- log1p rises, so log1p(E~) lies between log1p at E~'s two ends (`softplus.md`'s enclosures; log e plus
  log1p(1 / e) for e > 1), and L~ lies in that range widened and narrowed the same way.
- tanh rises, so tanh(L~) lies between tanh at L~'s two ends, and T~ lies in that range widened and narrowed the
  same way; its lower end is at least 0. An upper end of L~ with no bound gives tanh's upper end 1.
- x T~, with T~ >= 0, is taken at two corners per end (`foundations.md`, A step at the corners of its inputs'
  ranges). x and T~ are taken as independent; every pair an implementation forms lies in the box of the two
  ranges, so the hull holds it. mish is not monotone (its minimum is near x = -1.19), and this needs no
  monotonicity.
- Lemma 1 widens that for the rounding in C, and Lemma 3 gives the final rounding to O and the tolerance from the
  reference.

The range is joined with the reference (`foundations.md`, A chain's range holds the reference). A box that may
hold a non-finite value has no bound; a stored non-finite x gives the reference's special value.

**The normal answer.** E rounded once to nearest even at C's precision with a 20-bit exponent field, L = log1p(E)
rounded there, T = tanh(L) rounded there, then fl(x T) in C and the rounding to O. Where e**x is below even that
field the answer is -0, and where it is above it T is 1 and the answer is x. These hold for a finite x; at x = +-inf
the answer is the reference's special value.

## `formula`

PyTorch's mish (`Activation.cpp`, `ActivationMishKernel.cu`, `ActivationKernel.metal`), in D_C:

    y = fl(x tanh(log1p(exp(x)))),

each library function within c ulps in D_C's range (exp giving inf past it, and subnormal values and 0 below it),
as a chain of this library's operations (`exp`, `log1p`, `tanh`, and `multiply`), its range measured from the
reference and not joined with it. For float16 and bfloat16 inputs the chain runs in float32 and is rounded once.
Where exp(x) may overflow, the range is taken past it by IEEE rules (`foundations.md`, A chain past an infinite
intermediate): log1p(+inf) = +inf, tanh(+inf) = 1 exactly, and the product is x. Elsewhere exp's range comes from
exp's bounds over x; log1p and tanh each take their bounds on an earlier result holding their input's finite range
(`foundations.md`, A step on a value's finite range); and the product is bounded at the corners of x's and tanh's
ranges (`foundations.md`, A step at the corners of its inputs' ranges). At x = -inf the chain is -inf times 0, NaN,
and `may_be()` names NaN. With `flush_to_zero` each step takes its flushing case (`foundations.md`, Flush to zero
between formats): MPS's -0 near x = -89, 16,777,178 ulps from the exact value in float32, is held only so.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g, and s = sigmoid(x) = L'(x),

    grad_x = g D,    D = T + x s (1 - T**2),    1 - T**2 = 4 u**2 / (u**2 + 1)**2.

**The reference.** D is enclosed term by term: T as above, s by `sigmoid.md`'s enclosure, and 1 - T**2 from Lemma
X's ends of E (4 v / (v + 1)**2 falls as v = u**2 rises past 1), each product and sum rounded outward. D is a
rational function of E with rational coefficients that goes to 0 as E goes to 0 and to 1 as E grows, so it is not
constant: for a dyadic x != 0, D is transcendental, never 0 and never a grid point. D changes sign once, near x =
-1.19, mish's minimum; its sign is decided by refining the enclosure from 64 bits until it excludes 0
(`ReferenceUnavailableError` at the cap), and g D is rounded once from one unit interval. A zero g gives a zero of
the product's sign, an infinite g an infinity of it, and a NaN g NaN.

- D(0) = T(0) = 3/5 exactly (E = 1), so the gradient at a zero x is the exact 3 g / 5, a quotient of integers
  rounded as `divide` rounds one. 3/5 is no value of C, so the default model's D~ there is a value of C's
  precision within c ulps of 3/5, found by exact arithmetic.
- For x >= 2, D - 1 = (1 - T)(x s (1 + T) - 1) lies in (0, 4 x e**(-2 x)): x s (1 + T) > 3 there, and
  (1 - T) x s (1 + T) < 2 x (1 - T) = 4 x / (u**2 + 1). Where that bound is below 2**-(p + 2) the enclosure is
  [1, 1 + 2**-p], which holds the value at every precision asked for.
- For x <= -2**21, D < E (1 + x / 4) < 0 (T < E, s >= E / 2, and 1 - T**2 >= 1 / 2), and |D| is below every
  format's smallest step: one point beyond every format, negative.

**Special values.** At x = +-inf PyTorch's formula, t + x s (1 - t t), is NaN by IEEE rules (inf times 0), and the
reference follows it. At an infinite x the derivative is no number of the domain, and the reference follows
PyTorch's formula there, as `silu.md`'s backward does (the scope's Conventions), while the forward takes the limit.
NaN gives NaN.

**The default model** is fl(g D~), with D~ the derivative as one library value within c ulps of its exact value
with no exponent limit; the product is rounded in C, then to O. It is joined with the reference (`foundations.md`,
A chain's range holds the reference): PyTorch's t + x s (1 - t t) reaches the values near D's root from terms of
size 1, which this model never forms.

- For a value x, D's enclosure, refined until it excludes 0, is widened by c units of its larger end's binade at
  C's precision and narrowed to the values of that precision.
- For a box, D's range is taken by interval arithmetic over the box: T rises with x, s rises with x, and
  1 - T**2 falls as x rises, each factor's range from its ends, combined with x's box by interval products and
  sums, which hold every value D takes on the box; past 2**21 the factors use valid ends (0, 2**-(2**21), and 1)
  in place of the far point. The range is widened by c units of its larger end's binade.
- g D~ over the box of g and D~'s range is taken at its four corners; Lemma 1 widens it for the rounding in C,
  and Lemma 3 gives the bounds.
- A box that may hold a non-finite value has no bound; a stored non-finite x gives the reference's special value
  (NaN).

The normal answer is D rounded once to nearest even at C's precision with a 20-bit exponent field, then fl(g D)
in C and the rounding to O.

**`formula`** is the kernel's backward as written (`Activation.cpp`, `ActivationMishKernel.cu`,
`ActivationKernel.metal`), in D_C:

    s = fl(1 / fl(1 + exp(fl(-x)))),    t = tanh(log1p(exp(x))),
    grad_x = fl(g <fl(x s) <-t t + 1> + t>),

`<a b + c>` fused or rounded first, as gemm's one-term product (`gemm.md`), and each library function within c ulps
in D_C's range. The kernel computes its sigmoid itself, 1 / (1 + exp(-x)), and does not call PyTorch's `sigmoid`, so
the method is these steps and not the chain through `sigmoid`. It is measured from the reference and not joined with
it. With `create_graph`, PyTorch runs `infinitely_differentiable_mish_backward` instead (`derivatives.yaml`,
`FunctionsManual.cpp`), a chain through PyTorch's `sigmoid` with each step stored in the tensor's format; that path
is not modeled. Where exp(-x) or exp(x) may overflow, the range is taken past it by IEEE rules (`foundations.md`, A
chain past an infinite intermediate): exp(-x) = +inf gives s = 1 / inf = +0, and exp(x) = +inf gives t = 1 and <-t t
+ 1> = 0 exactly. Elsewhere fl(1 + e) and s, which rise or fall with their one input, are bounded at the ends of its
finite range; t as in the forward; <-t t + 1> has t in both of its product's slots and, as a function of t alone,
falls as |t| grows, so its range is its bounds' hull at t's two ends (`gelu.md`, The backward, proves this for the
same step); and fl(x s), the sum, and the product with g are bounded at the corners of their inputs' ranges
(`foundations.md`, A step at the corners of its inputs' ranges).
