# layer_norm: proof

`exactref.layer_norm(x, normalized_shape, weight, bias, eps)` is
bias + weight * (x - mean) / sqrt(var + eps) over the last dimensions. This
file proves that its reference output is the exact value rounded once, and
that `tolerance()` bounds every implementation of its model.

A row is one slice of the normalized shape, with elements x_1 .. x_n,
weights w_i (1 where none is given) and biases b_i (0). eps is taken by its
exact value. The compute format is C, with u = 2**-p, and the output format
is O.

## The reference output

With S1 = sum x_i and S2 = sum x_i**2 formed exactly, write

    D_i = n x_i - S1    and    T = n S2 - S1**2,

so that x_i - mu = D_i / n and var = T / n**2 (the variance with the count
as its divisor). Then

    y_i = b_i + w_i (D_i / n) / sqrt(T / n**2 + eps) = b_i + sign(w_i D_i) sqrt(w_i**2 D_i**2 / (T + n**2 eps)),

a dyadic plus a signed square root of a fraction of exact dyadics. It is
rounded by `foundations.md`'s A root beside a rational (`normalize.c`'s
`norm_reference`, through `root.c`'s `root_offset_store`): with no bias by
Lemma R; with a rational root as a fraction, ties included; and otherwise,
the value being irrational, from the root's unit interval at a precision
that doubles until the value's own unit interval is known, which always
ends. `exact` holds the value or that interval.

**Special values**, by IEEE rules on the kernel's formula with exact
values: a row with an element that is not finite has a mean or a variance
that is not finite, and is NaN. T + n**2 eps = 0 (equal elements with
eps = 0) gives NaN, 0 times an infinity. D_i = 0 gives the bias (a zero sum
of zeros has their common sign, else +0, or -0 rounding toward negative).
A weight or a bias that is not finite follows the product's and the sum's
rules.

## The model

PyTorch's CPU kernel for float32 and float64, in C:

    (m, v) = the row's mean and variance by Welford's method over the kernel's merge tree;
    t = fl(v + eps');    r = fl(1 / SQRT(t));
    u_i = fl(fl(x_i - m) r);    y_i = <u_i w_i + b_i>,

then the rounding to O. `<a b + c>` is a two-term sum of the product
kernel: a b + c rounded once (fused), or with a b rounded first. Without a
weight or a bias the last step is the one that remains, and with neither it
is u_i. With a bias and no weight the kernel's scalar loop computes
(x_i - m) r 1 + b_i, which GCC compiles as one fused (x_i - m) r + b_i
(it drops the product by 1 and contracts): the model's last step is then
y_i = <fl(x_i - m) r + b_i>, which also holds u_i + b_i rounded.

**The moments.** For exact inputs in the default compute format under the
normal standard, the mean and the variance are PyTorch's CPU kernel's own,
for each build PyTorch ships: their bounds are the hull of the builds'
values (`var.md`, PyTorch's CPU kernel, replayed). Elsewhere, Welford's
method under a merge tree of height H and sum S2 is `var.md`'s lemma
(var_welford, the tree form): the mean is within H g of the exact one (part
1), and the variance within B (part 2 and The bounds, with n - c = n), over
the CPU tree below. Both are results of this library with those bounds
(`ops/moments.py`'s `_var_core` with `of_mean` and `tree`), measured from
`mean`'s and `var`'s references.

**The CPU tree** (the lemma's, where the replay does not apply). `RowwiseMoments` (`moments_utils.h`) runs W lanes, the
vector's width: 4 to 16 for float32 and 2 to 8 for float64. Each lane adds
its elements one at a time into a block of at most 16, and a finished block
is merged into a binary cascade (a counter's carries, as in pairwise
summation); the cascade's levels, then the scalar tail and the lanes, are
merged in turn. Its element update and its two merges are instances of the
lemma's steps: the update rounds 1 / k and fuses the rest (two roundings
where the lemma allows three in the mean and two in the sum of squares),
the vector merge rounds c, c delta, and delta m0 and fuses the last product
into the sum (three), and the scalar merge rounds c, delta delta, times c,
and times m0 (four), each inside the lemma's allowances (a mean's three
roundings, a product's four and two additions). `_pytorch_tree(n, half)`
walks that tree for 2, 4, 8, and 16 lanes and takes the largest H and the
largest S2 of the four, so the bound holds for every build: at 768
elements H = 32 and S2 = 757,376, where any tree has 767 and 4.5e8.

A float16 or bfloat16 input takes the kernel's 16-bit form: a vector holds
2W elements for W float lanes (4 on NEON, 8 on AVX2, 16 on AVX-512), and
converting it gives two float vectors, the first W elements and the next W.
In a block each lane runs two sequential passes, over its elements of the
first halves and of the second halves, and merges them into its stack's
lowest level in turn, two vector merges per block; the final merge adds
each lane with a count of 2 floor(n / 2W). These are the same steps on
other leaves, so the lemma's tree form applies with this tree's H and S2.
For a 16-bit input `_pytorch_tree` takes the largest H and S2 over these
three trees and the four above, which keeps the normal answer's tree among
them: at 768 elements H = 33 (16 lanes: a lane's 24 vectors make two blocks
of two passes, height 18, and merging the 16 lanes in turn adds 15), at
1,000 H = 34, at 4,096 H = 35, and at 12,288 H = 37, each one above the
32-bit trees' largest.

**The rest** is a chain of this library's operations, each taking the one
before as an earlier result: `add`, `rsqrt`, `subtract`, `multiply`, and
`gemm` on 1 x 1 matrices for the two-term sum. The bounds are measured
from layer_norm's own reference (Lemma 3), which the range holds
(`foundations.md`, A chain's range holds the reference).

**The methods** (`layer_norm_algorithm`):

- `folded`: v_i = <x_i r + fl(-r m)> and y_i = <v_i w_i + b_i>, PyTorch's
  CPU kernel for float16 and bfloat16 (in float32, rounded once).
- `welford`: the moments under any merge tree (H = n - 1,
  S2 = n (n - 1)**2).
- `cuda_tree`: PyTorch's CUDA kernels, below: the moments over their merge
  trees, their output, and their backward. It excludes `folded` and
  `welford`.
- `rsqrt_ulps`: the root and the division are one library function within
  that many ulps (`rsqrt.md`, rsqrt_direct): CUDA's and MPS's.

## CUDA's kernels

`cuda_tree` models PyTorch 2.15's `layer_norm_kernel.cu` (`block_reduce.cuh`,
`thread_constants.h`). C is float32 for float32, float16, and bfloat16 inputs
(the kernels' `T_ACC`, the default compute format) and float64 for float64.

**Which kernel runs.** `LayerNormKernelImplInternal` takes
`vectorized_layer_norm_kernel` for float32, float16, and bfloat16 inputs with
n a multiple of 4, n <= 2**24, and the input, the output, the weight, and the
bias each aligned to 4 elements; otherwise (float64, another n, or data that
is not aligned) `RowwiseMomentsCUDAKernel` and then
`LayerNormForwardCUDAKernel`. The bounds see values, not addresses, and every
tensor PyTorch allocates is aligned, but a contiguous view at an odd element
offset is not: where the vectorized kernel may run, each statistic's bounds
are the hull of the two trees' (`any_of.md`), and elsewhere the second
tree's (`normalization.py`'s `_ln_cuda_kernels`).

**The vectorized tree** (`compute_stats`). A block of 32 x 4 threads
(`num_threads()`, 128): thread t = threadIdx.x + 32 threadIdx.y adds the
elements of the 4-element vectors t, t + 128, ... one at a time by
`cuWelfordOnlineSum`,

    delta = fl(x - m),    m' = <delta fl(1 / k) + m>,    s' = <delta fl(x - m') + s>,

with the count k a float32 value, exact as k <= n <= 2**24. Each warp then
reduces its lanes by shuffles down: lane i merges lane i + 16, 8, 4, 2, and 1
(only lanes below the offset reach lane 0's result) by `cuWelfordCombine`,

    c = fl(1 / (n_a + n_b)),    n_a' = fl(n_a c),    n_b' = fl(n_b c),    delta = fl(m_b - m_a),
    m = <n_a' m_a + fl(n_b' m_b)>,    s = <fl(fl(delta delta) n_a) n_b' + fl(s_a + s_b)>,

which merges empty blocks too: an empty b gives n_b' = 0, so m =
fl(n_a' m_a) and s = s_a, and two empty blocks give an empty one. The 4
warps' results are halved through shared memory by the same merge (warps 2
and 3 into 0 and 1, then 1 into 0), and the variance is fl(s / n). These are
the steps of `var.md`'s tree lemma per level (CUDA layer_norm's vectorized
kernel there), so the bounds are that lemma's over this tree
(`moments.py`'s `_ln_vectorized_levels`): at 4,096 elements a thread adds
32 and the tree's height is 38 (31, then 5 warp levels and 2 across the
warps), at 768 it is 14, and at 8,192 70.

**The rows tree** (`RowwiseMomentsCUDAKernel`). 512 threads
(`kCUDABlockReduceNumThreads`), thread t a Welford pass (`WelfordOps`) over
the elements t, t + 512, ..., then `BlockReduce`: each warp's `WarpReduce`
and the 16 warps' results by a second; the variance is m2 / n
(`WelfordOps::project`, correction 0). It is group_norm's
`RowwiseMomentsCUDAKernel` on single elements with 512 threads at every n,
so `group_norm.md`'s argument (CUDA's tree) applies as it stands, counts
past 2**p included: the lemma's tree form with this tree's H and S2
(`moments.py`'s `_rows_tree`): at 768 elements H = 10 and S2 = 136,960, at
4,098 17 and 2,978,521, and at 8,192 24 and 1.56e7 (any tree: 8,191 and
5.5e11).

**The rest of the forward.** r = rsqrt(fl(v + eps')), eps' the kernel's
`T_ACC` eps (eps rounded to C), the reciprocal root one library function
(`rsqrt_ulps`; without it the default's square root and division). The
vectorized kernel's output is <w fl(r fl(x - m)) + b> (with a bias alone
<r fl(x - m) + b>, with a weight alone fl(w fl(r fl(x - m))), with neither
fl(r fl(x - m))), and `LayerNormForwardCUDAKernel`'s fl(fl(x - m) r) w + b
with a missing weight or bias the run-time values 1 and 0 (a product by 1
and a sum with 0 are exact): the model's steps above, each an operation of
this library. The kernels compute it in C and store it to the input's
format, so an output narrower than C is the value in C rounded to it, a
second rounding (`multiply` by 1).

**The backward** (`layer_norm_grad_input_kernel` and its vectorized twin,
128 threads a row, and `GammaBetaBackwardCUDAKernelTemplate`) reads the mean
m and r the forward saved in C, which the method's bounds hold. With d =
fl(x - m) and, for a missing weight, w = 1 at run time:

    x1 = the row's sum of dy w;    x2 = the row's sum of fl(fl(dy w) d) r;
    term1 = fl(fl(1 / n) r);
    grad_x = fl(fl(<fl(fl(n w) dy) - fl(d r) x2> - x1) term1);
    grad_weight_j = the rows' sum of fl(dy d) r;    grad_bias_j = the rows' sum of dy,

each product in a sum fused into it or rounded first. The sums are bounded
over the kernels' own trees, below. Every other step is `multiply`,
`subtract`, `divide`, or a two-term sum, and an output narrower than C is
rounded twice, as in the forward. Each gradient is measured from its own
reference.

**The kernels' sums.** A CUDA kernel's thread adds its terms in turn to an
accumulator that starts at 0 (a chain), and the threads' values are then
added by shuffles and shared memory: a binary tree whose leaves are the
terms. A thread with no terms adds 0, which is exact, so it is left out of
the tree (`foundations.md`, Lemma L's terms that are exactly 0, with
flushing as there). So Lemma S holds over the kernel's tree, with D its
depth, the most additions on a term's path. The normal standard does not
cover these trees: its bound is Lemma S over index order and 2 or 4 lanes
(`foundations.md`, The normal bound), and a thread's chain over every
128th chunk is neither. Placed side by side, each chain's terms in turn and
the chains in the order the tree adds them, every node of the tree covers
adjacent terms, so the product kernel takes it exactly as the difference of
two running sums, as it takes a named order's nodes (`matmul.md`,
Algorithms; `product.c`'s given order, `normalization.py`'s `_tree_order`).
The bound holds under either standard. A sum of g alone takes each term as
it is, with no rounding of its own (Lemma U). The trees:

- x1 and x2: `compute_gI` and its vectorized twin add in one order. 128
  threads (`num_threads()`); thread t the 4-element chunks from 4 t + 512 j
  while a whole chunk fits, each chunk's elements in turn, then (the one
  thread whose next chunk passes n) the rest of the row one by one; then
  `BlockReduceSum`: in each warp lane 0 after shuffles down at offsets 16,
  8, 4, 2, and 1 (lane i adds lane i + o, so lane 0 holds the lanes it
  reaches), and warp 0 the same over the 4 warps' results. At n = 4,096 a
  thread adds 32 terms and D = 31 + 5 + 2 = 38.
- grad_weight_j and grad_bias_j: `GammaBetaBackwardCUDAKernelTemplate`
  (`LaunchGammaBetaBackwardCUDAKernel`) puts b = 1, 8, 16, or 32 threads on
  a column for M < 64, < 128, < 256, and from 256 rows; thread y adds the
  rows 8 y + i, i < 8, of each tile of 8 b rows in turn, and the b threads'
  values are added by the XOR butterfly from b / 2 down, whose lane 0 holds
  the tree of shuffles down. At M = 1,024 D = 31 + 5 = 36. That is the
  one-pass path. Past 65,536 rows the launcher takes a two-pass path
  instead where N / 32 < s / 2 for the GPU's s SMs
  (`ShouldUseHugeMGammaBetaBackwardKernel`), and the inputs do not give s,
  so the bounds there are the hull of the two paths' (`any_of.md`): every
  output of either lies in its own path's range, so in their union. The
  two-pass path (`LaunchGammaBetaBackwardCUDAKernel`) has ceil(N / 32)
  blocks across and g = min(floor(32,768 / ceil(N / 32)), ceil(M / 32))
  down, one thread to a column; block y's thread adds the rows of the
  32-row tiles y, y + g, y + 2 g, ... in turn in C, a chain (Lemma S with D
  its rows less 1), and stores its value in the input's format, rounded to
  nearest. The stored values are results whose bounds hold them
  (`foundations.md`, Results as inputs). Then `.sum(0)` over each column's g
  stored values (`ReduceSumProdKernel.cu`'s `sum_functor` on `Reduce.cuh`)
  accumulates in float32 for float16, bfloat16, and float32 inputs and in
  float64 for float64 ones, and rounds once to the input's format. Its tree
  depends on the GPU's SM count too (`Reduce.cuh`'s `setReduceConfig`
  splits an output over blocks by it), so its bound is Lemma A, which holds
  for every tree that does not overflow, each term a value of the
  accumulator's format (Lemma U). Both paths, and so their hull, are
  proved for every input format at every size.

**Measured** (not part of the proof). On the GB10's recorded outputs
(`tests/fixtures/nn/gb10/layer_norm.pt`: 2 x 197 x 768 in float32,
float16, bfloat16, and float64, 1,024 x 4,096 and 64 x 16 in float32) the
method holds every forward and backward output, with and without the
weight and the bias. At 1,024 x 4,096 the variance's bound is at most 0.086%
of the variance (welford: 11.9%) and the output's tolerance at most 0.0070
(welford: 1.08). Outputs recorded live at 256 x 8,192 (float32 normal and
uniform data of spread 2 about 4, bfloat16) and on `RowwiseMomentsCUDAKernel`
(float32 256 x 4,098, and 256 x 4,096 at an odd offset) are all held too,
with the saved mean and rstd inside the method's bounds: the variance's
bound at 8,192 is at most 0.19% of the variance (welford: 27%).

## The normal answer

Welford's rounding sequence depends on how the blocks are merged, so the
normal answer fixes one: PyTorch's CPU kernel `RowwiseMoments`
(`moments_utils.h`) as the ARM builds compute it (`var.md`'s variant A),
which is 4 lanes where C's precision is at most float32's and 2 above. Lane
i takes the elements i, i + L, i + 2L, ... of the leading L floor(n / L)
(for a 16-bit input in float32, the kernel's 16-bit pass: elements i and
L + i of each vector of 2 L, in two block states merged in turn):

- an element x updates a block's state (k, m1, m2) by delta = fl(x - m1),
  m1 = fl(m1 + fl(1 / k) delta) and m2 = fl(m2 + delta fl(x - m1)), each a
  fused multiply-add, for k = 1 to 16;
- a block is merged into the lane's stack by c = fl(n' / (n + n')),
  delta = fl(m1' - m1), m1 = fl(m1 + fl(c delta)) and
  m2 = fl(fl(m2 + m2') + fl(delta n) fl(c delta)), the last product fused,
  the stack combined as a binary counter and then from its lowest level;
- the remaining n - L floor(n / L) elements update a scalar state by
  m1 = fl(m1 + fl(delta / k)) and m2 = fl(m2 + delta fl(x - m1)), fused;
- the lanes are merged into that state in order by m1 = fl(m1 + c delta)
  and m2 = fl(m2 + fl(fl(fl(delta delta) c) n + m2')), each fused, as the
  ARM compilers contract the source;
- the variance is fl(m2 / n), and the mean is m1.

Every step is rounded to nearest even in C (`product.c`'s
`welford_normal_run`, in the emulated arithmetic of `foundations.md`, Lemma
E, with its flush rules). The rest is the sequence of The model with each
step rounded once: eps (rounded to C) added, a square root and a division,
each element less the mean, times the reciprocal root, and with a weight
and a bias the product rounded and then the sum.

A row of no elements takes no step: the moments' normal answer is their
reference, and an empty normalized shape gives empty outputs.

**It is an instance of the model.** Its moments are variant A's, which the
replayed bounds hold, and where the lemma applies instead its merge tree is
one of the trees whose largest H and S2 the bound takes (`var.md`, the tree
form: 2, 4, 8, and 16 lanes) and each fused step makes fewer roundings than
the lemma counts for it; the later steps are the model's own, so the
tolerance holds it.

**Measured** (not part of the proof): without a weight and a bias, the
macOS arm64 and the Linux aarch64 CPU's `layer_norm` equal this answer bit
for bit in float32 and float64 on every element tried (2 x 197 x 768
among them). With a weight and a bias the macOS build still equals it; the
Linux aarch64 build fuses the last product into the sum, which the model's
last step allows, and equals it on about three elements in four. For
float16 and bfloat16 inputs PyTorch's CPU kernel computes
the `folded` order in float32, so it differs from this answer on a few
elements in ten thousand; `layer_norm_algorithm(folded=True)` holds it.
The x86 builds use 8 lanes (`var.md`'s variants C to E), which the
tolerance holds and this answer does not reproduce. A named algorithm has no normal answer.

## The backward

With gw_i = g_i w_i for the output's gradient g, V = T + n**2 eps,
B = sum gw_j, and C = sum gw_j D_j, all exact:

    grad_x_i = sign(Q_i) sqrt(Q_i**2 / V**3),    Q_i = (n gw_i - B) V - D_i C.

*Derivation.* With r = n / sqrt(V), dr / dx_k = -D_k n / V**(3/2), and
d(x_i - mu) / dx_k = [i = k] - 1 / n, so
grad_x_k = r (gw_k - B / n) - (D_k n / V**(3/2)) (C / n). []

It is a signed square root of a fraction, rounded by Lemma R
(`norm_gradient_reference`); Q_i = 0 gives +0, or -0 rounding toward
negative.

    grad_weight_j = the sum over the rows of g_ij D_ij / sqrt(V_i),

a sum of square roots of different fractions, rounded as `rms_norm.md`'s
grad_weight is: from one enclosure, or by the roots' classes where that
does not decide. grad_bias_j is the rows' exact sum of g_ij: `sum`'s reference.

A row with a value that is not finite among its elements, gradients or
weights, or with V <= 0, has NaN gradients.

**The model** is PyTorch's CPU backward kernel
(`layer_norm_kernel.cpp`), on the forward's m and r (written a) and
scale = fl(1 / n):

    ds = the row's sum of g_i w_i x_i;    db = the row's sum of g_i w_i;
    b = fl(fl(fl(fl(<db m - ds> a) a) a) scale);
    c = <-(b m) - fl(fl(db a) scale)>;
    grad_x_i = fl(<fl(fl(a g_i) w_i) + b x_i> + c);
    grad_weight_j = the rows' sum of g_ij <a x_ij + fl(-a m)>;    grad_bias_j = the rows' sum of g_ij.

The row sums are sums of products (`matmul` of a row with a column, under
either standard, each product fused or rounded first), and every other step
is `multiply`, `add`, `divide`, or a two-term sum. Each gradient is
measured from its own reference, which its range holds (`foundations.md`, A chain's range holds the reference).
