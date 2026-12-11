# group_norm: proof

`exactref.group_norm(x, num_groups, weight, bias, eps)` splits the channels
(dimension 1) of each sample into `num_groups` groups of D channels and
normalizes each sample's group by its own mean and variance. This file
proves that its reference output is the exact value rounded once, and that
`tolerance()` bounds every implementation of its model and of the methods
`sum_of_squares`, `welford`, `cuda_tree`, and `rsqrt_ulps`, forward and
backward, for floating-point inputs.

A group is one sample's D channels' H W elements each, n = D H W of them,
x_1 .. x_n in row-major order (the input's own order), with each element's
channel's weight w (1 where none is given) and bias b (0). eps is taken by
its exact value. The compute format is C (unit roundoff u) and the output
format is O.

## The reference output

The group's mean m and variance v (the count as its divisor) give

    y_i = b_i + w_i (x_i - m) / sqrt(v + eps),

which is `layer_norm.md`'s value over the group with a weight and a bias per
element (each element's channel's): b + sign(w D_i) sqrt(w**2 D_i**2 / (T +
n**2 eps)) with D_i = n x_i - S1 and T = n S2 - S1**2 from the group's exact
sums, rounded by `foundations.md`'s A root beside a rational. The kernel is
`normalize.c`'s `norm_reference`, called per group on its N rows with the
group's channels' weights and biases spread over their H W positions, the
groups' outputs then placed back in the input's order. Special values are
`layer_norm.md`'s: a value that is not finite in a group makes the group NaN.

## The model

PyTorch's CPU kernel (`group_norm_kernel.cpp`) for a contiguous input,
step by step in C:

- the mean m^ and the variance v^ (correction 0) by `RowwiseMoments` over
  the group: for exact inputs in the default compute format under the normal
  standard, the hull of every build's values (`var.md`, PyTorch's CPU kernel,
  replayed; for a 16-bit input the kernel's 16-bit pass); elsewhere
  Welford's method in that kernel's merge tree (`layer_norm.md`, The CPU
  tree), whose both statistics `var.md`'s lemma in its tree form bounds:
  |m^ - m| <= H g and |n v^ - M| <= F.
- r = 1 / sqrt(v^ + eps) computed in float64 (eps a double: `std::sqrt(var
  + eps)` with the sum, the root, and the division each rounded in float64),
  then rounded once to C: `rsqrt`'s model on the float64 sum
  (`rsqrt.md`), whose input is v^ converted exactly.
- scale = fl(r w) per (sample, channel); bias' = <-(scale m^) + b>;
  y = <scale x + bias'>, each `<a b + c>` gemm's one-term product fused into
  its sum or rounded first (`gemm.md`). Without weight and bias, fl(fl(x -
  m^) r).

Each step is an operation of this library on the previous steps' results, so
the chain's bounds hold every implementation that computes it
(`foundations.md`, Results as inputs), and the range is joined with the
reference (A chain's range holds the reference). For a float16 or bfloat16 input the
kernel converts to float32, computes this model there, and rounds each
output once to the format.

**The normal answer** is the chain's: Welford's method in PyTorch's CPU
merge order at its narrowest vector (`layer_norm.md`, The normal answer),
then every step rounded to nearest.

## The methods

- **`sum_of_squares`**: the variance from the group's sums S = sum x and S2
  = sum x x, each a sum of products in any order (matmul of the row with ones
  and with itself). The CPU's channels-last form (`group_norm_kernel.cpp`):
  s = fl(1 / n), m^ = fl(S s), v^ = max(0, <S2 s - m^ m^>), either product
  fused into the difference or both rounded first (the hull of the two fused
  forms, each of which also covers the unfused one), the clamp applied to the
  bounds' ends, and the default's root and output; and MPS's: m^ = fl(S / n),
  v^ = fl(fl(fl(S2 - fl(fl(2 m^) S)) / n) + fl(m^ m^)), with MPS's output
  fl(fl(fl(x - m^) r) w) + b, the last sum fused or not. The method's range is
  the hull of the two (`any_of.md`), and so is its backward's: the backward
  model below on each form's mean and r.
- **`welford`**: the lemma's any-tree form (H = n - 1, S2 = n (n - 1)**2).
- **`cuda_tree`**: the lemma's tree form with H and S2 the largest over the
  trees CUDA's kernels take for the group (`moments.py`'s `_cuda_tree`;
  below). CUDA's update and merge (`WelfordOps`) are Welford's and Chan's
  formulas as written, each operation rounded in C (contraction only removes
  roundings), and a merge with an empty state is a no-op, so the lemma
  applies in its tree form. The counts are values of the compute format,
  or of the accumulation format (float32, or float64 for a float64 input)
  where that is narrower, exact up to 2**p elements (2**24 in float32, 2**53
  in float64). Past that, a thread's count is converted from an integer and
  each merge adds two counts, one rounding each, so a count formed through j
  of those is within gamma_j of itself; `_cuda_tree` counts the largest j
  over the trees, and the lemma takes u* for u (`var.md`, Counts past the
  format's exact integers). A group whose count that format rounds to
  infinity, or whose S2 passes 2**63 - 1 (about 80M elements in float32),
  has no bound. The kernel takes eps as the input's format
  holds it (`static_cast<scalar_t>(eps)`: float16's 1e-6 is 1.0133e-6), which
  the method's root takes in place of eps, forward and backward. A group of
  H W = 1 (`GroupNorm1dForward`) takes the output fl(fl(x - m^) r) w + b, the
  last sum fused or not, MPS's form.
- **`rsqrt_ulps`**: r = rsqrt(fl(v^ + eps)) with eps held in C and the
  reciprocal root one library function within that many ulps (CUDA's rsqrt,
  MPS's `precise::rsqrt`, which the Metal Shading Language Specification
  4.1 documents as correctly rounded in single and half precision, so 1/2).

**CUDA's tree** (`group_norm_kernel.cu`, `block_reduce.cuh`, PyTorch 2.15).
A contiguous group goes to `RowwiseMomentsCUDAKernel`: 512 threads (32 below
512 elements), thread t a sequential Welford pass over the 16-byte vectors t,
t + 512, ... (4 float32, 2 float64, or 8 16-bit elements; single elements
where the group's size is not a multiple of the vector or the data is not
aligned), then each warp's `WarpReduce` (lane i merges lane i + 16, 8, 4, 2,
and 1; only lane i < offset reaches lane 0's result) and the 16 warps'
results by a second `WarpReduce`. A channels-last group takes the same tree
on single elements, or for D of 1 or 2 with G >= 4
`RowwiseMomentsChannelsLastSmallDCUDAKernel`: 256 / (4 D) threads to a
channel, each a sequential pass over every (256 / (4 D))th position, merged
in turn by one thread. A sequential pass of c elements contributes the sum
of h**2 for h = 1 .. c - 1 to S2 and has height c - 1; a merge of blocks of
na and nb elements at height h contributes min(na, nb) h**2. The largest H
and S2 over these trees hold for whichever ran: at 40,960 elements H = 88
and S2 = 1.39e9, at 10,240 28 and 2.81e7 (32 and 3.34e7 for 16-bit inputs),
at 2,560 16 and 1.37e6, and the small-D kernel at 1,568 elements 87 and
5.62e6 (any tree: 40,959 and 6.9e13 at 40,960).

## The backward

With the output gradient g, the reference gradients are the exact values
rounded once:

- **grad_x** is `layer_norm.md`'s over the group with each element's
  channel's weight: a signed square root of a fraction of the group's exact
  sums, by `norm_gradient_reference` per group.
- **grad_weight** for a channel is the sum over the samples of A_n sqrt(1 /
  V_n), A_n the exact sum over the channel's H W positions of g (n x - S1)
  and V_n the sample's group's T + n**2 eps: a sum of square roots of
  different fractions, decided as `layer_norm.md`'s weight gradient decides
  its columns (`foundations.md`, Sums of square roots): the weight-gradient
  kernel with a column of H W elements per channel (`span`), one enclosure
  first, then the roots' classes where it does not decide.
- **grad_bias** is the exact sum of g over the samples and the channel's
  positions (`sum`'s reference).

**The model** is PyTorch's CPU backward kernel (`group_norm_kernel.cpp`;
CUDA's `ComputeBackwardFusedParamsCUDAKernel` and its elementwise kernels,
the H W = 1 ones included, take the same steps) on
the mean and r as the forward's model (or method) holds them, for a 16-bit
input as the kernel stores them, rounded to the format: ds = sum of g x and
db = sum of g over each (sample, channel)'s positions, sums of products in
any order; their gamma-weighted sums over the group's channels, again sums
of products; s = fl(1 / n);

    c2 = fl(fl(fl(fl(<db m - ds> r) r) r) s),
    c3 = <-c2 m + -fl(fl(db r) s)>,
    grad_x = <c1 g + c2 x> + c3,    c1 = fl(r w),

the first sum of two products in any fusing (a matmul of two terms), then
the sum rounded; grad_weight = the sum over the samples of <ds - db m> r, a
sum of products in any order; grad_bias the sum's model. A group with a
value that is not finite has NaN gradients.

Under `cuda_tree` each sum is bounded by Lemma S over the tree of additions
CUDA's kernels make (`group_norm_kernel.cu`), every node taken exactly, under
either standard, and a sum of g alone with no rounding of its terms (Lemma
U), as `layer_norm.md` (The kernels' sums) argues:

- ds and db over a (sample, channel)'s H W positions: the union of the
  trees the kernels may take, as the forward's statistics take theirs.
  `ComputeInternalGradientsContiguousCUDAKernel` has 32 threads below 512
  positions, else 512; thread t adds the positions t, t + threads, ..., or
  where H W is a multiple of the 16-byte vector (4 float32, 2 float64, or 8
  16-bit elements) and the data is aligned the vectors t, t + threads, ...,
  each vector's elements in turn; then `BlockReduceSum`. The channels-last
  fallback takes the first of these trees; for C >= 16 and H W >= 512 the
  channels-last kernel puts 16 threads on a channel, thread l adding the
  positions l, l + 16, ..., and their values are then added in turn. With H W
  = 1 each is one term.
- ds_g and db_g over a group's D channels
  (`ComputeBackwardFusedParamsCUDAKernel`, and the H W = 1 kernel's): 32
  threads below 512 channels, else 512, thread t the channels t, t +
  threads, ...; then `BlockReduceSum`.
- grad_weight and grad_bias over the N samples (`GammaBetaBackwardCUDAKernel1`
  and `2`, and the H W = 1 kernels): in index order up to 128 samples, else
  32 chains, chain c the samples c, c + 32, ..., added by `ReduceSum32`
  (shuffles down at offsets 16 to 1). grad_bias adds the samples' db, each
  over its own tree, so it is that two-level sum of g, measured from `sum`'s
  reference.
