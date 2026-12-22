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

**An input narrower than C.** In training PyTorch stores the statistics in
the parameters' format (`Normalization.cpp`,
batch_norm_cpu_update_stats_template): C for float32 parameters (mixed
precision), the model above, and the input's format F for parameters in F or
none:

    float16:  m_F = fl_F(m),  invstd_F = fl_F(invstd);
    bfloat16: m_F = fl_F(m),  S_F = fl_F(S),  v_F = fl_F(fl(S_F / fl_F(n))),
              invstd_F = fl_F(fl(1 / SQRT(fl(v_F + eps')))),

S the channel's sum of squared deviations from m (the two-pass model with
the divisor 1, `var.md`), and alpha and beta are formed from m_F and
invstd_F. The kernel's root takes `var + eps` in float64 and rounds the
quotient to C; C's chain bounds that value, since each rounding of a value
in a range lies between the roundings of the range's ends, and those ends
are C's values. Each stored value is that chain's result rounded to F. The
parameters given name the kernel, as they do in PyTorch: in F (or none
given) the stored model, all float32 beside a float16 or bfloat16 input the
model above, with the running statistics and the parameters' gradients in
float32, as PyTorch returns them. The two are not interchangeable: a range
rounded to nearest need not contain the range itself, so neither model's
bounds hold the other's outputs. The references read float32 parameters
beside the input widened to float32 exactly, which changes no value.
bfloat16's running statistics, for parameters in bfloat16, are formed
in bfloat16 as well: with m'' = fl_F(momentum) and k'' = fl_F(1 - m''),

    running_mean = fl_F(fl(fl_F(m'' m_F) + fl_F(k'' running))),
    running_var  = fl_F(fl(fl(m'' u) + fl_F(k'' running))),  u = fl_F(fl(S_F / fl_F(n - 1))),

each step as the library's operations bound it.

**The methods** (`batch_norm_algorithm`):

- `centered`: the kernels that subtract the mean first,
  <fl(fl(x_i - m) invstd) w + b> (PyTorch's CPU kernel for an input that is
  neither contiguous nor channels-last) and <fl(w fl(x_i - m)) invstd + b>
  (CUDA's). The bounds are the union of the two orders'. For a float16 or
  bfloat16 input that CPU kernel stores the mean and invstd in the dtype and
  takes each step in it (c10's 16-bit arithmetic), with a double momentum
  for the running statistics, so `compute=` the dtype describes it; the
  contiguous kernel's bfloat16 running steps above are not its steps.
- `welford`: the statistics by Welford's method over any merge tree
  (`var.md`, var_welford), CUDA's.
- `rsqrt_ulps`: the root and the division are one library function within
  that many ulps (`rsqrt.md`, rsqrt_direct).

## CUDA's methods

For an input CUDA reads as NCHW (contiguous; every instance_norm call PyTorch
makes, and batch_norm on contiguous input), `batch_norm_algorithm` has two
methods that bound the statistics over the tree of the kernel that runs, per
level (`var.md`, The tree lemma per level, The combination lemma); each
excludes `welford`, and neither combines with `centered`, since each fixes its
kernel's output form. `rsqrt_ulps` combines with both.

Each method takes only the inputs whose kernels it models, and raises
elsewhere:

- `cuda_tree` in training with one position per image (an (N, C) input, or
  sizes of 1 after the channels): PyTorch's `batch_norm_choose_impl` takes a
  contiguous input whose channels' stride is 1 to its channels-last kernels
  (`batch_norm_collect_statistics_channels_last_kernel` and the unfused
  backward), another tree and other steps. In evaluation no statistics are
  formed and both kernels compute the output as w (x - m) invstd + b, so the
  method holds there.
- `cudnn` for an input of fewer than 3 dimensions, which PyTorch never hands
  to cuDNN; in training for a batch (N) of more than 880,801, which PyTorch
  hands to its own kernels instead (`_select_batch_norm_backend` takes cuDNN
  only for N <= 880801 in training), whose statistics `cuda_tree` models; and
  in evaluation: cuDNN then runs its inference kernel, which
  is not mapped.
- Both in training, forward and backward, for an input of 2**31 - 1
  elements or more: PyTorch hands cuDNN only fewer (`_select_batch_norm_backend`,
  some cuDNN kernels index in 32 bits), and `batch_norm_choose_impl` then
  takes its general kernels, as `canUse32BitIndexMath` fails: the statistics
  by `var_mean`'s reduction, another tree, and the backward's unfused
  elementwise kernel, other steps. In evaluation the output's form is the
  same in every kernel, as above.

- **`cuda_tree`**: PyTorch's `batch_norm_collect_statistics_kernel` over N
  images of H W positions: the mean and the biased variance var = fl(var_n /
  n) by the tree lemma per level, invstd = rsqrt(fl(var + eps)), the unbiased
  variance fl(var fl(n / (n - 1))), and the running statistics batch_norm's
  running model on them.
- **`cudnn`**: cuDNN's NCHW kernels as cuDNN picks them by n, N, the format,
  and H W's parity: `kernel_NCHW` (float64 always; float32 and float16 past
  12,288 elements a channel, float16 with an even H W past 45,056), P threads
  to an image group (512 at N = 1; 32, 128, or 512 by H W), its largest
  thread's count ceil(N / (512 / P)) ceil(H W / P), under the combination
  lemma; smaller channels `singleread` (`singleread_spec`). invstd =
  rsqrt(fma(M2, fl(1 / n), eps)), modelled as the variance's bounds and one
  rounded addition of eps; the unbiased variance (fl(M2 rcp(n - 1)), rcp
  within 1.65 u, in float32) within the biased variance's bounds times fl(n /
  (n - 1)) rounded, which holds both roundings. Under `singleread` the
  running variance is formed as fma(fl(a var), fl(n / (n - 1)), fl(b rv)),
  with a = fl(momentum) and b = fl(1 - a), and the model takes those steps in
  that order on the variance's bounds.

The output is CUDA's order, fma(fl(w fl(x - m)), invstd, b) (fl(x - m) invstd
without weight; fma(x - m, invstd, b) with a bias alone), except under
`singleread`, whose output is the folded y = fma(x, s, fl(b - fl(m s))), s =
fl(w invstd): the default's alpha and beta form.

The backward takes each kernel's own steps (`Normalization.cuh`, and
cuDNN's as `var.md`, The combination lemma, maps them), on the mean and invstd as the method holds them,
from SA = the channel's sum of g and SB = its sum of g fl(x - m), each over
the kernel's tree (below), d = fl(x - m), and r = fl(1 / n), each <a b + c>
fused or the product rounded first:

- PyTorch's `batch_norm_backward_kernel`: grad_x = fl(fl(<g - d
  fl(fl(fl(SB r) invstd) invstd)> - fl(SA r)) fl(invstd w));
- cuDNN's `kernel_new` (float64; float32 and float16 past the singleread
  sizes): grad_x = fl(w fl(invstd fl(<g - d c> - fl(SA r)))), c =
  fl(fl(fl(SB r) invstd) invstd);
- cuDNN's `singleread` (float32 and float16 with an odd H W up to 6,144
  elements a channel; `singleread_spec`, float16 with an even H W up to
  26,624, by the same form): grad_x = <-d fl(k1 c') + <k1 g - fl(k1 fl(SA
  r))>>, k1 = fl(w invstd), c' = fl(fl(fl(SB invstd) invstd) r);

and grad_weight = fl(SB invstd) in each. `singleread_spec` departs from
singleread's form by one float16 step on 0.02% of elements where the terms
cancel; those are inside the form's bounds as measured, not by this
argument. 16-bit inputs: the float32 model of the converted values, each
output rounded once.

In evaluation (`cuda_tree` only) grad_x is g invstd w in one of two forms,
by which kernel runs: the fused `batch_norm_backward_kernel` (where grad_x
and grad_weight or grad_bias are asked for, on NCHW input of fewer than
2**31 - 1 elements) computes fl(g fl(invstd w)), and
`batch_norm_elementwise_backward_eval` (`Normalization.cu`, everywhere else)
computes fl(fl(g w) invstd). Which one runs is the caller's choice and the
input's layout, so grad_x's bounds are the union of the two forms'. Without
weight both are fl(g invstd).

**The sums.** SA and SB are bounded by Lemma S over the tree of additions
the kernel makes, every node taken exactly, under either standard, and SA,
a sum of g alone, with no rounding of its terms (Lemma U), as `layer_norm.md`
(The kernels' sums) argues; the normal standard's index order and lanes are
not these trees. A channel's n elements are taken image by image:

- PyTorch's `reduce` with a block of bx by by threads: thread (x, y) adds the
  images y, y + by, ..., in each the positions x, x + bx, ..., in turn, then
  `BlockReduce` by the thread index x + bx y (each warp's lane 0 after
  shuffles down at offsets 16 to 1, then warp 0 over the warps' results).
  The fused `batch_norm_backward_kernel`, which runs where grad_x is asked
  for, takes bx = `getNumThreads(H W)` (32, 64, 128, 256, or 512) and by =
  512 / bx. Where it is not, `batch_norm_backward_reduce_kernel` runs, with
  by = min(lastPow2(N), 16) and bx = min(max(`getNumThreads(H W)`, 32),
  512 / by). grad_x reads the fused kernel's sums; grad_weight and grad_bias
  are the union of the two trees' bounds, since whether grad_x is asked for
  is the caller's choice. In evaluation with one position per image and
  fewer than 2**31 - 1 elements PyTorch takes
  `batch_norm_backward_reduce_channels_last_kernel` instead
  (`flexible_launch_configs`): by = min(lastPow2(ceil(N / 16)), 512 /
  min(lastPow2(C), 32)) threads to a channel in each of g = min(ceil(N /
  (16 by)), 128) blocks (g = 1 below 8); thread y of block b keeps four
  chains, chain j the rows b by + y + (4 i + j) by g, adds them in turn into
  chain 0, and the block's threads are added by the XOR butterfly from by /
  2 down (`merge_block_vertical_backward`); with g > 1 the last block's
  thread y adds the blocks' results y, y + by, ... in turn, and the same
  butterfly adds those.
- cuDNN: 512 threads, each a chain over the element order of the backward
  kernel that runs (`kernel_new`, with kernel_NCHW's P: thread t, in group
  t // P of 512 / P, the images t // P, t // P + 512 / P, ..., in each the
  positions t % P, t % P + P, ...; `singleread`: the elements t, t + 512,
  ...; `singleread_spec`: the pairs t, t + 512, ..., each pair's two
  elements in turn), then the XOR butterfly at offsets 1, 2,
  4, 8, and 16 in each warp and 1, 2, 4, and 8 over the 16 warps: the
  balanced tree that halves the threads, whose value every lane holds.

grad_bias is SA rounded to the parameters' format.

PyTorch's kernel forms the merge's factor 1 / max(1, n_a + n_b) through
`fmaxf`, in float32 whatever the format, so that count is exact only up to
2**24; the counts n and n_a, converted to C at each use, up to 2**p. Past
those, each use of a count is one more rounding, which the per-level bounds
count (`var.md`, Counts past the format's exact integers), as they count
cuDNN's n_t and n past 2**p.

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

In training on an input narrower than C with parameters in its format F
(or none), the kernel reads the statistics the forward stored, m_F and
invstd_F (An input narrower than C, above), and takes its steps in C
(`batch_norm_kernel.cpp`, batch_norm_cpu_backward_contiguous_internal,
which converts each element to float32): the model takes m_F for m and
invstd_F for invstd, and forms no other root. grad_weight and grad_bias
are rounded to the parameters' format (float32 for float32 parameters),
or to `dtype` where it is given.
