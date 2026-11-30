# convolution: proof

`exactref.convolution(input, weight, bias, ...)` is the convolution of
deep-learning libraries (a cross-correlation: the kernel is not flipped),
with stride, zero padding, dilation, and groups, in any number of spatial
dimensions, and with `transposed` its transposed form. This file proves
that its reference output is the exact value rounded once, and that
`tolerance()` bounds every correct implementation.

## The relation

Let S be a tensor (batch, Cs, small grid) and L a tensor (batch, Cl, large
grid), and let the weight w have the shape (Cs, Cl / groups, kernel).
Position s of the small grid and kernel position k name the large position

    l(s, k) = s * stride - padding + k * dilation    (per dimension),

which lies inside the large grid or in the padding. Channel cs of S belongs
to group cs / (Cs / groups), and reads the Cl / groups channels of L of
that group.

- **The convolution** has L as its input and S as its output:

      S[n, cs, s] = bias[cs] + sum over cl and k of L[n, cl, l(s, k)] w[cs, cl, k],

  with L taken as 0 at a position in the padding. The small grid's size is
  floor((large + 2 padding - dilation (kernel - 1) - 1) / stride) + 1.
- **The transposed convolution** has S as its input and L as its output:

      L[n, cl, l] = bias[cl] + sum over cs, k, and the s with l(s, k) = l of S[n, cs, s] w[cs, cl, k],

  and the large grid's size is (small - 1) stride - 2 padding + dilation
  (kernel - 1) + output_padding + 1. At most one s satisfies l(s, k) = l for
  each k; where none does (the position is not a multiple of the stride
  away, or lies outside S), the term is absent.

## The reference output

Each output is a sum of Cl / groups (or Cs / groups) times |kernel|
products plus its bias: one row of a product call, whose row holds the
gathered input values in the weight's own order (channel, then kernel
position), whose column holds the weights of one output channel, and whose
added term is the bias (gemm's C with alpha = beta = 1). A term whose input
position is in the padding is a product with an exact +0, as L is taken as 0
there: an exact zero for a finite weight, and NaN for an infinite or NaN
weight, by the special values below. An absent term is not in the row: the
outputs are grouped by the terms they have, each group computed in its own
calls, and a row with no term is the empty sum, +0 plus its bias. So an
infinite or NaN weight reaches only the outputs whose sums have its term.

So every output element is the exact value of its expression, rounded once,
by `matmul.md` and `gemm.md`, with their special values and their zero rule
(an exact zero sum is +0, or -0 when rounding toward -inf). The outputs are
computed in tiles of rows, and each element comes from exactly one call.

## The model

An implementation adds an output's products one at a time in the compute
format, each product rounded on its own or fused into its addition, with
the bias as the accumulator's start or added last. That is `gemm.md`'s
model for the row.

**The two nestings.** The measured kernels add the products in one of two
orders: over the input channels and then the kernel positions, or over the
kernel positions and then the input channels. Both are sequential sums of
the same terms, so each is `gemm.md`'s normal standard for the row with its
terms in that order: the product kernel bounds a row in the order its terms
are given (`foundations.md`, Lemma S). The normal tolerance is computed for
both orders of every row, and each output takes the wider of the two finite
ranges and the union of the flags. An output inside it is no worse than a
sequential sum in one of the two nestings can be.

The padding's zero terms stay in their places in both orders. They change no
partial sum, so they move no rounding, and a sequential sum that skips them
computes the same value. The bound with them is at least Lemma S's bound of
the remaining terms in the same order: a zero repeats a running sum and
raises the count of terms, which only widens it. Absent terms are in no row,
so the bound of a row is the bound of the terms it has.

**Any order.** `standard="any_order"` is `gemm.md`'s any-order bound for
the row, which does not depend on the order of the terms. It covers blocked
kernels, grouped ones, and the transposed form's kernels, which follow
neither nesting.

**What it does not cover.** A kernel that rounds transformed values and not
the products themselves, such as Winograd's for 3 x 3 kernels (PyTorch's
depthwise 3 x 3 kernel on ARM) or an FFT convolution, computes another
expression. Its outputs can lie outside every order of the sum: on this
Mac 12 of 37,632 depthwise 3 x 3 outputs do, each by less than a quarter of
the tolerance.

**Uncertain inputs.** The input, the weight, and the bias may be earlier
results; a padded position stays an exact zero with radius 0. The bounds
follow `matmul.md` and `gemm.md` (`foundations.md`, Results as inputs).

**The normal answer** is the product kernel's for the row in the weight's
order: channel by channel, each product rounded and then added, the bias
last, every rounding to nearest even.

## The backward

With g the gradient of the output:

- grad of the tensor on the L side is the sum over cs, k, and the s with
  l(s, k) = l of g-or-S times w, and grad of the tensor on the S side is
  the sum over cl and k of g-or-L at l(s, k) times w: for a convolution,
  grad_input is the transposed relation applied to g, and for a transposed
  convolution it is the plain one. No bias enters.
- grad_weight[cs, cl, k] = sum over the batch and s of L[n, cl, l(s, k)]
  S[n, cs, s], with g in the place of the forward's output: one row per
  weight element, whose terms run over the batch and the positions.
- grad_bias is g summed over the batch and the positions (`sum.md`).

Each is a sum of exact products, rounded once, and each is a product call
(or a sum), so its tolerance, normal answer, and results-as-inputs rules
are `matmul.md`'s and `sum.md`'s. grad_input takes both nestings as the
forward does; grad_weight's terms have one order, batch then position.
