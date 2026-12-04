# log_softmax: proof

`exactref.log_softmax(x, axis)` is x_j - log(sum(exp(x))) over each row, the
elements along `axis`. This file proves that its reference output is the
exact value rounded once, and that `tolerance()` bounds every implementation
of its model. The row program and its steps are `logsumexp.md`'s (The row
program): this file uses its notation (m, d_j, e_j, Z', L, C, O, u) and
proves what log_softmax adds.

## The reference output

**The exact value.** With the kept elements, m, and W as in `logsumexp.md`,

    log_softmax_j = (x_j - m) - log(W).

An element of -inf gives -inf. A row with a NaN or a +inf element, or with
no kept element, is NaN in every element, as PyTorch computes it.

**Exactness.** A row with one kept element has W = 1 and the value 0 there
(+0: the difference of +0 and +0). With k >= 2 kept elements,
-log_softmax_j = log(T) with T = sum_i exp(x_i - x_j). Were log(T) an
algebraic a, e**a - T would be a vanishing combination of exponentials;
grouped by exponent, T has positive integer coefficients that sum to k >= 2,
so no single unit coefficient cancels it (`foundations.md`, Sums of
exponentials). So the value is transcendental, never 0, and never where a
rounding changes. It is negative: T > 1.

**The kernel** (`softmax.c`'s `softmax_reference`). At q bits, with W's
ends as `softmax.md` forms them, Lemma Y gives log(W_lo) <= log(W) <=
log(W_hi), and the magnitude is in

    [log(W_lo) - d_j, log(W_hi) - d_j],    d_j = x_j - m <= 0 exactly,

a sum of two numbers that are not negative, so nothing cancels. It is
decided by `unit_rounding` as softmax's is, with the same refinement and
cap. For the largest element of a row whose other weights are below every
precision asked for, the lower end is 0 and the value is decided as one
below every step of O (`softmax.md`, Just below 1, and far below the
format): it rounds to -0, or to the step below zero toward negative.

## The model

After the row program's Z':

    L = LOG(Z'), a library logarithm within u ulps of log(Z') in C;
    y_j = fl(d_j - L),

then the rounding to O; d_j = fl(x_j - m) is the program's own shift. With
`dtype`, the input is first converted to it and C is its default compute
format, through float32 as `softmax.md` says.

The interval of L is `logsumexp.md`'s (The logarithm and the last sum). d_j
has its interval from the shift. y_j is their interval difference, widened
by Lemma 1 at C for the rounding, and Lemma 3 gives the tolerance. The
interval of d_j is not paired with the row's sum: the sum's error bound is
far wider than one element's rounding.

**An element of -inf** gives -inf in every implementation of the model.

## The method

`log_softmax_algorithm(stored_sum=True)` is PyTorch's CPU kernel for the
last dimension in float16 or bfloat16, the kernel's format (the output's:
`dtype`'s, as PyTorch converts the input to it first, else the input's): Z'
is rounded to that format before the logarithm, and the logarithm to it
before the subtraction. Each is Lemma 1 at that format on the interval,
joined with the interval itself.

## Uncertain inputs and the normal answer

As `logsumexp.md`'s. `normal()` is the program with the exponentials and
the logarithm correctly rounded, the sum in index order, and one
subtraction per element, every step to nearest even in C.

## The backward

`log_softmax.backward(x, grad, axis)` is

    grad_j = g_j - P_j G,    P = the row's softmax,    G = the row's sum of g.

**The reference** (`softmax.c`'s `softmax_reference`). By IEEE rules on
PyTorch's formula g_j - exp(o_j) G with o the exact forward: a row whose
forward is NaN gives NaN. G is the IEEE sum of the row's g: NaN with a NaN
term or with infinities of both signs, an infinity with infinities of one
sign, else the exact sum (a zero sum of zeros of one sign has that sign;
any other zero sum is +0, or -0 rounding toward negative). exp(o_j) is 0 at
an element of -inf and in (0, 1] at a kept one, so the product exp(o_j) G
is NaN for 0 times an infinity, an infinity of G's sign at a kept element,
and otherwise finite; the difference follows IEEE's rules for g_j and that
product. For finite values:

- an element of -inf, or G = 0: the product is a zero of G's sign, and the
  value is g_j exactly (a zero by the difference's sign rule);
- every kept element equal (k of them): P_j = 1 / k and the value is the
  fraction (k g_j - G) / k, rounded exactly, ties included; a zero of it is
  +0, or -0 rounding toward negative;
- otherwise P_j is transcendental (`softmax.md`) and G is a nonzero
  rational, so g_j - P_j G is transcendental and never 0. Its enclosure is
  g_j less G times P_j's, at q + 64 bits; once both ends have one sign the
  magnitude is decided by `unit_rounding`. The enclosure narrows as q
  doubles and the value is not 0, so the sign is found.

**The model** is PyTorch's formula on the forward's stored result o, every
step in C:

    G = the row's sum of the g_i;    E_j = EXP(o_j), within u ulps;    grad_j = <g_j - E_j G>,

the product fused into the difference or rounded first, then the rounding
to O. The bounds are one pass per row (`softmax.c`'s
`softmax_backward_bounds`). G is bounded by `sums.c` as the forward's sum
is (`logsumexp.md`, The sum), its terms the g_i with an uncertain one's
radius: values of the input's format, which the compute format holds
unless it is narrower (the leaves are then rounded), and its interval's
ends are moved inward to values of C. Each o_j's interval is the row
program's under the same tolerance arguments, rounded to the input's
format; E_j is [exp(o_lo), exp(o_hi)] from Lemma X (1 / exp(-o) for a
positive end) with Lemma 1 at C and u, and is 0 exactly at an output of
-inf. E_j G is an interval product with Lemma 1 at C joined with the
unrounded interval (fused or rounded first), g_j less it an interval
difference with Lemma 1 at C, and Lemma 3 gives the tolerance from the
gradient's own reference, which the range holds (`foundations.md`, A chain's range holds the reference). Where the compute format holds more than the
format a step's result is stored in (float32 for the 16-bit formats, else
the input's), G and E_j are rounded to that format too. A row whose
forward is NaN has NaN gradients; any other row with an input that is not
a bounded finite number has no bound.

**The normal answer** is that sequence on the forward's normal answer: the
g_i summed in index order, the exponentials correctly rounded, the product
rounded first, and every step to nearest even (`softmax_backward_normal`).
