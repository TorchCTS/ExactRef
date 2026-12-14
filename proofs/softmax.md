# softmax: proof

`exactref.softmax(x, axis)` is exp(x_j) / sum(exp(x)) over each row, the
elements along `axis`. This file proves that its reference output is the
exact value rounded once, and that `tolerance()` bounds every implementation
of its model. The row program and its steps are `logsumexp.md`'s (The row
program): this file uses its notation (m, d_j, e_j, Z', S_lo, S_hi, Z_lo,
Z_hi, E, C, O, r, u) and proves what softmax adds.

## The reference output

**The exact value.** With the kept elements, m, w_j = exp(x_j - m), and
W = sum of the w_j as in `logsumexp.md`,

    softmax_j = w_j / W.

An element of -inf gives +0. A row with a NaN or a +inf element, or with no
kept element, is NaN in every element, as PyTorch computes it (x - m is then
NaN, inf - inf, or -inf - -inf).

**Exactness.** If the k kept elements are all equal, every w_j is 1 and the
value is 1 / k, rounded exactly as a fraction (ties and directed roundings
included). Otherwise 1 / softmax_j = sum_i exp(x_i - x_j): grouping equal
exponents, a sum of exponentials with positive integer coefficients in
which some exponent is not 0. Were softmax_j an algebraic q, that sum less
the constant 1 / q would vanish, which Lindemann-Weierstrass excludes
(`foundations.md`, Sums of exponentials). So the value is transcendental and
never where a rounding changes.

**The kernel** (`softmax.c`'s `softmax_reference`). At q bits: Lemma X's
ends of each w_j on the exact difference x_j - m (1 where it is 0), their
sums W_lo and W_hi rounded outward at q + 64 bits, and

    w_lo / W_hi <= softmax_j <= w_hi / W_lo.

An element is decided where both ends lie in one unit interval at
P = max(precision of O + 3, 130) bits (`entries.c`'s `unit_rounding`;
`foundations.md`, One unit interval), and its `exact` entry is that
interval. q starts at P + 32 and doubles while an element of the row is
undecided, to the cap, where the operation raises
`ReferenceUnavailableError`. The widths go to 0 and the value is no dyadic,
so each element is decided at some q.

**Just below 1, and far below the format.** Where one element dominates,
its value is 1 / (1 + t) for a small t > 0: strictly below 1, inside the
unit interval that ends at 1, which the method takes (the upper end of the
enclosure may be 1 itself). A difference below -2**40 has its weight
enclosed from 0 to exp(-2**40), and a value enclosed from 0 is decided where
its upper end is below a quarter of O's smallest step: every such value
rounds alike in every mode, and a point there stands for it in the entry
(`foundations.md`, Elementwise library functions, Far outside the format).

## The model

After the row program's Z':

    y_j = fl(e_j / Z'),

then the rounding to O. With `dtype`, the input is first converted to it (a
rounding where it does not hold the input's values) and C is its default
compute format. A wider input than float32 into a narrower format goes through float32, as
PyTorch converts float64 to bfloat16 (and on x86 to float16): the model starts
from the float32 values, and Lemma 1 at the format around each holds the
one-step conversion too: where float32 rounds a value onto a midpoint of the
format, both of its neighbours lie in that interval.

**The quotient.** The exact sum of the terms is e_j + R_j with R_j the sum
of the others, and Z' = e_j + R_j + delta with |delta| <= E. R_j is at
most the others' upper ends' sum, S_hi - e_hi, and at least S_lo - e_lo, so
by `logsumexp.md`'s ends of the sum

    Z_lo - e_lo <= R_j + delta <= Z_hi - e_hi.

For fixed R_j + delta >= 0 the quotient e / (e + R_j + delta) grows with e.
So

    y_j >= e_lo / (e_lo + (Z_hi - e_hi)),

and where c = Z_lo - e_lo is positive

    y_j <= e_hi / (e_hi + c),

each then widened by Lemma 1 at C for the division's rounding. Where c is
not positive the upper end is 1: Z' is at least every term (`logsumexp.md`,
The sum), so no quotient passes 1, and the rounding of a number at most 1 is
at most 1. The lower end is never below 0. Taking the sum over the other
elements keeps the element's own interval out of the denominator, which is
what makes the bound of a dominant element tight.

**An element of -inf** has e_j = +0 exactly and gives +0 in every
implementation of the model.

**Lemma 3** gives the tolerance from each interval and the reference.

## The methods

`softmax_algorithm` names the measured kernels' other steps.

- `reciprocal`: R = fl(1 / Z') once per row and y_j = fl(e_j R). 1 / Z' is
  a normal number (Z' is between about 1 and n), so its rounding moves it by
  a factor within [1 - r, 1 + r]: the quotient's interval is multiplied by
  that factor, and the product's rounding is the Lemma 1 step. The upper
  end may then pass 1.
- `stored_exp`: any e_j may be rounded to the kernel's format (a 16-bit
  one: the output's, `dtype`'s or else the input's, as PyTorch converts the
  input to `dtype` first and runs that format's kernel) before it is added
  into Z' or divided, and an element's summed and divided values may
  differ. Each e_j's interval is widened by Lemma 1 at that format and
  joined with itself, and the quotient is taken without the pairing above:
  e_lo / Z_hi to e_hi / (Z' lower end).
- `products` is the backward's, below.

## Uncertain inputs and the normal answer

As `logsumexp.md`'s: the intervals of the x_j carry through the same steps,
and `normal()` is the program with correctly rounded exponentials, the sum
in index order, and one division per element, every step to nearest even
in C. A named algorithm has no normal answer.

## The backward

`softmax.backward(x, grad, axis)` is

    grad_j = P_j (g_j - sum_i P_i g_i),    P = the row's softmax.

**The reference** is the attention kernel's `grad_key` for one query [1],
the row as keys of one dimension, scale 1, the upstream gradient g as the
values (one dimension), and an output gradient of 1: the output is then
sum_i P_i g_i and its derivative in key j's one coordinate is the value
above. That kernel's proof (`scaled_dot_product_attention_backward.md`) is
this reference's: the exact zeros (every g of the row equal, among them)
decided by its sign test, and every other value rounded from refined
enclosures. A row with a NaN or a +inf element is NaN by that kernel's
rules; a row with no kept element has a NaN forward and is NaN here too,
set after the kernel, which has no key to weight there. An exact zero is
+0.

**The model** is PyTorch's CPU formula on the forward's stored result o,
every step in C:

    S = the row's sum of the products g_i o_i;    grad_j = fl(fl(g_j - S) o_j),

then the rounding to O. The bounds are one pass per row (`softmax.c`'s
`softmax_backward_bounds`). Each o_i's interval is the row program's
under the same tolerance arguments, rounded to the input's format (its
lowest and highest stored values). S is bounded by `sums.c` as the
forward's sum is (`logsumexp.md`, The sum), here with terms the model
rounds or fuses into the sum (Lemma S with rounded leaves covers both: a
fused product is one rounding fewer): the centre of term i is g_i times
o_i's centre, and its radius |g_i| q_i + q_g (|o_i| + q_i) for the radii
q_i of o_i and q_g of an uncertain g_i. S is a value of C, so its
interval's ends are moved inward to values of C. Then g_j - S is an
interval difference and the product with o_j an interval product, each
with Lemma 1 at C and its ends moved inward to values of C, and Lemma 3
gives the tolerance from the gradient's own reference, which the range
holds (`foundations.md`, A chain's range holds the reference). Where the compute
format holds more than the format a step's result is stored in (float32
for the 16-bit formats, else the input's), S and the difference are
rounded to that format too, by Lemma 1 there. A row whose forward is NaN
has NaN gradients; any other row with an input that is not a bounded
finite number has no bound.

With `products` the formula is CUDA's, g_j o_j - fl(o_j S): fl(o_j S) by
Lemma 1 at C, the first product fused into the difference or rounded
first (Lemma 1 at C joined with the unrounded interval), and the
difference by Lemma 1 at C.

**The normal answer** is the first sequence on the forward's normal
answer: the products rounded and summed in index order (Lemma O's slots
where a sum of finite terms overflows), and every step to nearest even
(`softmax_backward_normal`).
