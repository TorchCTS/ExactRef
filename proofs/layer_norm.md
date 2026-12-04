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
is u_i.

**The moments.** Welford's method under a merge tree of height H and sum
S2 is `var.md`'s lemma (var_welford, the tree form): the mean is within
H g of the exact one (part 1), and the variance within B (part 2 and The
bounds, with n - c = n). Both are results of this library with those
bounds (`ops/moments.py`'s `_var_core` with `of_mean` and `tree`), measured
from `mean`'s and `var`'s references.

**The CPU tree.** `RowwiseMoments` (`moments_utils.h`) runs W lanes, the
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
  S2 = n (n - 1)**2), as CUDA's kernel merges its threads' blocks.
- `rsqrt_ulps`: the root and the division are one library function within
  that many ulps (`rsqrt.md`, rsqrt_direct): CUDA's and MPS's.

## The normal answer

Welford's rounding sequence depends on how the blocks are merged, so the
normal answer fixes one: PyTorch's CPU kernel `RowwiseMoments`
(`moments_utils.h`) at the narrowest vector, the ARM builds', which is 4
lanes where C's precision is at most float32's and 2 above. Lane i takes
the elements i, i + L, i + 2L, ... of the leading L floor(n / L):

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

**It is an instance of the model.** Its merge tree is one of the trees
whose largest H and S2 the bound takes (`var.md`, the tree form: 2, 4, 8,
and 16 lanes), each fused step makes fewer roundings than the lemma counts
for it, and the later steps are the model's own, so the tolerance holds it.

**Measured** (not part of the proof): without a weight and a bias, the
macOS arm64 and the Linux aarch64 CPU's `layer_norm` equal this answer bit
for bit in float32 and float64 on every element tried (2 x 197 x 768
among them). With a weight and a bias the macOS build still equals it; the
Linux aarch64 build fuses the last product into the sum, which the model's
last step allows, and equals it on about three elements in four. For
float16 and bfloat16 inputs PyTorch's CPU kernel computes
the `folded` order in float32, so it differs from this answer on a few
elements in ten thousand; `layer_norm_algorithm(folded=True)` holds it.
The x86 builds use 8 or 16 lanes, which the tolerance holds and this
answer does not reproduce. A named algorithm has no normal answer.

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
