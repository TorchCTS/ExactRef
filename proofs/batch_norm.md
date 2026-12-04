# batch_norm: proof

`exactref.batch_norm(x, running_mean, running_var, weight, bias, training,
momentum, eps)` normalizes each channel (dimension 1). This file proves
that its reference outputs are the exact values rounded once, and that
`tolerance()` bounds every implementation of its model.

A row is one channel's elements x_1 .. x_n over the batch and the
dimensions after the channels, with the channel's weight w (1 where none is
given) and bias b (0). eps and momentum are taken by their exact values.
The compute format is C and the output format is O.

## The reference outputs

**The output.** With the mean m and the variance v the channel is
normalized by,

    y_i = b + w (x_i - m) / sqrt(v + eps).

In training m and v are the channel's own mean and variance (with the count
as its divisor), and the value is `layer_norm.md`'s:
b + sign(w D_i) sqrt(w**2 D_i**2 / (T + n**2 eps)). In evaluation they are
the given running statistics, and the value is
b + sign(w (x_i - m)) sqrt(w**2 (x_i - m)**2 / (v + eps)). Either is a
dyadic plus a signed square root of a fraction of exact dyadics, rounded by
`foundations.md`'s A root beside a rational (`normalize.c`'s
`norm_reference`). Special values are `layer_norm.md`'s in training: a
value that is not finite among a channel's elements makes its mean or its
variance not finite, and the whole channel NaN. In evaluation each output
takes its own element alone, so the special values are IEEE's rules on
the formula element by element: a NaN element gives NaN and an infinite
one an infinity (the weight's and the bias's rules applied), while the
channel's other elements keep their values. An infinite mean makes x - m
an infinity at a finite element and at an infinite one of the other sign,
and NaN at an infinite one of the same sign. A statistic that is NaN, or a
variance of -inf or with v + eps < 0, gives NaN; a
variance of +inf makes the root's reciprocal +0, so a finite element gives
the bias and an infinite one NaN; v + eps = 0 gives an infinity at an
element away from the mean and NaN at the mean.

Training takes more than one value per channel, as PyTorch does; the
operation raises `ValueError` otherwise.

**The running statistics.** With mu = S1 / n and the unbiased variance
T / (n (n - 1)),

    running_mean' = (1 - momentum) running_mean + momentum mu = ((1 - momentum) running_mean n + momentum S1) / n,
    running_var'  = ((1 - momentum) running_var n (n - 1) + momentum T) / (n (n - 1)),

fractions of exact dyadics, rounded once, ties included
(`norm_running_reference`). A channel with a value that is not finite among
its elements or its statistic gives NaN.

## The model

PyTorch's CPU kernel for a contiguous or a channels-last input, in C:

    training: (m, v) = the channel's mean and variance (the count as its divisor), by two passes;
    invstd = fl(1 / SQRT(fl(v + eps')));    alpha = fl(invstd w);
    beta = <-(m alpha) + b>;    y_i = <x_i alpha + beta>,

then the rounding to O; `<a b + c>` is a two-term sum of the product kernel
(fused, or the product rounded first), as builds differ in which they
fuse. The statistics are `mean`'s and `var`'s two-pass models (`mean.md`,
`var.md`), which cover the kernel's float64 sums; every other step is an
operation of this library on the one before, and the bounds are the
chain's, measured from the output's own reference (Lemma 3), which the range
holds (`foundations.md`, A chain's range holds the reference). In evaluation
m and v are the given statistics and the chain starts at invstd.

The running statistics' model is
<momentum' s + fl(fl(1 - momentum') running)>, s the channel's mean or its
unbiased variance by the same two-pass models and momentum' the scalar
rounded to C.

**The methods** (`batch_norm_algorithm`):

- `centered`: the kernels that subtract the mean first,
  <fl(fl(x_i - m) invstd) w + b> (PyTorch's CPU kernel for an input that is
  neither contiguous nor channels-last) and <fl(w fl(x_i - m)) invstd + b>
  (CUDA's). The bounds are the union of the two orders'.
- `welford`: the statistics by Welford's method over any merge tree
  (`var.md`, var_welford), CUDA's.
- `rsqrt_ulps`: the root and the division are one library function within
  that many ulps (`rsqrt.md`, rsqrt_direct).

## The backward

For the output's gradient g. In training, with V = T + n**2 eps, G = sum g_j
and C = sum g_j D_j over the channel (`layer_norm.md`'s formula with one
weight per row):

    grad_x_i = sign(w Q_i) sqrt(w**2 Q_i**2 / V**3),    Q_i = (n g_i - G) V - D_i C;
    grad_weight = sign(C) sqrt(C**2 / V);    grad_bias = G.

In evaluation, with V = v + eps: grad_x_i = sign(g_i w) sqrt(g_i**2 w**2 / V),
grad_weight = sign(A) sqrt(A**2 / V) with A = sum g_j (x_j - m), and
grad_bias = G. Each root is one signed square root of a fraction of exact
dyadics, rounded by Lemma R (`norm_gradient_reference`,
`norm_weight_gradient_reference`); grad_bias is `sum`'s reference.

Special values: in training a channel with a value that is not finite
among its elements, gradients or weight, or with V <= 0, has NaN
gradients, as every one of its gradients takes G and C. In evaluation
grad_x_i is the product g_i w (1 / sqrt(V)) and does not involve x, and A
is a sum of the products g_j (x_j - m), so they follow IEEE's rules: each
grad_x_i is NaN, an infinity, or a zero of the product's sign by its own
g_i, w, and the reciprocal root (NaN for a variance that is NaN or -inf
or V < 0, +inf for V = 0, +0 for a variance of +inf); A is NaN with a NaN
term (a NaN element or gradient, an infinity times 0, or x - m of two
infinities of one sign) or with infinities of both signs, else an infinity
with an infinite term (an infinite mean makes each x - m one), and
grad_weight is A times the reciprocal root by the same rules. A NaN mean
makes grad_weight NaN, as it makes the output.

**The model** is PyTorch's CPU backward kernel (`batch_norm_kernel.cpp`),
on the forward's m and on invstd, which that kernel forms again: in C as
the forward does, or in float64 and rounded once to C (measured on the
macOS build). The bounds take either value:

    dotp = the channel's sum of fl(x_i - m) g_i;    total = the channel's sum of g_i;
    training: k = fl(fl(fl(dotp invstd) invstd) / n);    gm = fl(total / n);
              grad_x_i = fl(fl(<-(fl(x_i - m) k) + fl(g_i - gm)> invstd) w);
    evaluation: grad_x_i = fl(fl(g_i invstd) w);
    grad_weight = fl(dotp invstd);    grad_bias = total.

dotp is a sum of products (`matmul` of a row with a column, under either
standard), and every other step is an operation of this library. Each
gradient is measured from its own reference, which its range holds
(`foundations.md`, A chain's range holds the reference).
