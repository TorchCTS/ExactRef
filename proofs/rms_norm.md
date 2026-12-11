# rms_norm: proof

`exactref.rms_norm(x, normalized_shape, weight, eps)` is
weight * x / sqrt(mean(x**2) + eps) over the last dimensions. This file
proves that its reference output is the exact value rounded once, and that
`tolerance()` bounds every implementation of its model.

A row is one slice of the normalized shape, with elements x_1 .. x_n and
weights w_1 .. w_n (1 where none is given). eps is taken by its exact
value, a dyadic. The compute format is C and the output format is O.

## The reference output

With S2 = sum x_i**2, formed exactly,

    y_i = w_i x_i / sqrt(S2 / n + eps) = sign(w_i x_i) sqrt(w_i**2 x_i**2 n / (S2 + n eps)),

a signed square root of a fraction of exact dyadics, which
`foundations.md`'s Lemma R rounds by one integer square root: exactly where
the root is rational, ties included, and otherwise from the unit interval
that holds it (`normalize.c`'s `norm_reference`, through `root.c`'s
`root_offset_store`). `exact` holds the root or that interval. No precision
cap is involved.

**Special values**, by IEEE rules on PyTorch's formula
(x * rsqrt(mean(x * x) + eps)) * weight with exact values: a NaN element
makes its row NaN. An infinite element makes the mean an infinity and its
reciprocal root +0, so the row's finite elements give zeros (of the sign of
x_i w_i) and its infinite ones NaN. S2 + n eps = 0 (a row of zeros with
eps = 0) gives NaN, 0 times an infinity. A zero element gives a zero of the
product's sign. A weight that is not finite follows the product's rules: NaN
gives NaN, and an infinity gives an infinity, or NaN at a zero.

## The model

PyTorch's CPU kernel is the composite, in C:

    s_i = fl(x_i x_i);    q = the mean of the s_i;    t = fl(q + eps');
    r = fl(1 / SQRT(t));    u_i = fl(x_i r);    y_i = fl(u_i w_i),

then the rounding to O, with eps' the scalar rounded to C. Each step is an
operation of this library, and the bounds are their chain's: `multiply`,
`mean` (its sum under either standard, then one division), `add`, `rsqrt`
(a correctly rounded square root and a rounded division: `rsqrt.md`), and
two `multiply`s, each taking the one before as an earlier result. They are
measured from rms_norm's own reference (Lemma 3), which the range holds
(`foundations.md`, A chain's range holds the reference). For float16 and bfloat16
inputs C is float32 by default, as the kernel computes there and rounds
once.

`rms_norm_algorithm(rsqrt_ulps=c)` replaces the root and the division by
one library function within c ulps of 1 / sqrt(t) in C (`rsqrt.md`,
rsqrt_direct): CUDA's and MPS's kernels (MPS's `precise::rsqrt` is correctly
rounded by the Metal Shading Language Specification 4.1, so c = 1/2 there).

`normal()` is the chain's normal answer. A named algorithm has none.

## The backward

With gw_i = g_i w_i for the output's gradient g, V = S2 + n eps, and
A = sum gw_j x_j, all exact:

    grad_x_i = gw_i r - x_i r**3 A / n = sign(Q_i) sqrt(Q_i**2 n / V**3),    Q_i = gw_i V - x_i A,

with r = sqrt(n / V): a signed square root of a fraction, rounded by Lemma
R (`norm_gradient_reference`). Q_i = 0 gives +0.

    grad_weight_j = the sum over the rows of g_ij x_ij sqrt(n / V_i),

a sum of square roots of different fractions. Each root is enclosed at q
bits (a directed quotient and a directed root), the products and the sum
are intervals, and the sum is rounded by `interval_rounding` where its sign
is known and both ends lie in one unit interval: an interval that excludes
every rounding boundary holds only numbers that round alike. A sum whose
terms are all 0 is +0. An enclosure that is a single point (every step
exact) is the value itself, which may be a tie, and is not decided by it:
every other enclosure holds the value strictly inside, because an inexact
step moves both of its ends. Where the first enclosure does not decide, the sum
is decided by the roots' classes (`foundations.md`, Sums of square roots):
it is exactly 0 where every class's rational coefficient is 0 (+0, or -0
rounding toward negative, as a sum that cancels); it is one signed root of
a fraction where one class's is not, rounded by Lemma R (a rational value
among them, ties included); and otherwise it is irrational and its
enclosure is refined until it decides. No case raises.

A row with a value that is not finite among its elements, gradients or
weights, or with V <= 0, has NaN gradients, and so has a weight whose
column meets such a row.

**The model.** PyTorch's CPU backward differentiates the composite, so the
bounds are the chain of this library's operations in that order on the
forward's steps: gw = `multiply(grad, weight)`; the direct term
`multiply(gw, r)`; the reciprocal root's gradient, `sum` of
`multiply(gw, x)` over the row, through `rsqrt.backward`, the sum (whose
gradient is its input) and `mean.backward`; `multiply` by 2 x; and `add` of
the two terms. grad_weight is `sum` over the rows of
`multiply(grad, u)`. Each is measured from the gradient's own reference,
which its range holds (`foundations.md`, A chain's range holds the reference).
