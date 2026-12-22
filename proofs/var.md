# var: proof

`exactref.var(x, axis, correction=...)` is the variance of the reduced
elements of each output, with the outputs `var` and `mean`. This file proves
that `var`'s reference is the exact variance rounded once, that
`tolerance()` bounds the two-pass method, and that the named algorithm
`var_welford` bounds Welford's running method. The `mean` output is
`mean.md`'s.

Every statement below is about one output element, whose reduced elements
are x_1 .. x_n, values of a binary format. The correction is c, a rational
number, the compute format is C with precision p and u = 2**-p, and the
output format is O.

## The reference output

With mu = (x_1 + ... + x_n) / n,

    var = M / (n - c),    M = sum (x_i - mu)**2 = (n S2 - S1**2) / n,

where S1 = sum x_i and S2 = sum x_i**2. So for n - c > 0

    var = (n S2 - S1**2) / (n (n - c)).

S1 and S2 are sums of exact terms, formed exactly by the product kernel
(S1 as the elements times 1, S2 as the elements times themselves), and kept
at their full width: n S2 - S1**2 cancels as many bits as the mean is large
beside the spread, and no enclosure of fixed width would survive it. The
fraction is then rounded once to O in every rounding mode, and `exact` holds
it (`foundations.md`, The exact output).

- n S2 - S1**2 >= 0 (Cauchy and Schwarz), and it is 0 exactly when every
  element is the same. An exact zero variance is +0.
- **A divisor of 0 or less.** The mathematics gives no value. PyTorch
  divides by max(0, n - c), and that is followed: +inf where M > 0, and NaN
  where M = 0 (0 / 0). An empty input is NaN.
- **Non-finite elements.** A deviation from a mean that is not finite is not
  finite, and its square is NaN or meets one: the variance is NaN.
- **Complex inputs.** The variance is real: the real parts' variance plus
  the imaginary parts', one fraction with the two numerators added.
- **Integer and bool inputs** raise, as in PyTorch.

## The model: two passes

The standard algorithm is the two-pass method, which PyTorch's CPU uses for
a reduction to a single output:

    m   = the mean (`mean.md`'s model), held in C or in the input's format,
    d_i = fl_C(x_i - m),
    q_i = fl_C(d_i d_i),
    Q   = the sum of the q_i, in any order, each addition rounded in C,
    v   = fl_C(Q / max(0, n - c)),

then the final rounding to O. Any of these roundings may be left out.

**Lemma (two passes).** Let p >= 8 and 2 n u <= 1, let no step overflow, let eta bound
the error of a product or quotient that underflows, and let the mean an
implementation holds be within E of the exact mean mu. Write
gamma = (n - 1) u / (1 - (n - 1) u), at most 1. Then its value before
the final rounding is within

    B = [ n E**2 + (5.3 u + 1.02 gamma) (M + n E**2) + 1.01 (1 + gamma) n eta ] / (n - c) + eta

of the exact variance.

*Proof.* Write eps = m - mu, at most E in magnitude. Every deviation is
taken from the same m, so the squares' exact sum is

    sum (x_i - m)**2 = M + n eps**2 =: A,

the cross term 2 eps sum (x_i - mu) being zero. This is why a mean that is
off moves the variance only by its square. The subtraction rounds once and
the square once (a square of a rounded value has three factors 1 + theta),
so each computed square is its exact value times three factors 1 + theta,
|theta| <= u, plus eta where it underflows. The squares are not negative, so
a sum of them in any order, each addition rounded, is within gamma of
their exact sum, relatively (`foundations.md`, Lemma 2, which needs
(n - 1) u < 1). So with a_i the exact squares, whose sum is A, the computed
sum Q^ has

    |Q^ - A| <= A ((1 + u)**3 (1 + gamma) - 1) + (1 + gamma) n eta.

The divisor's rounding and the division's are two more factors, together
within kappa = (1 + u) / (1 - u) - 1 of 1, and the division adds eta:

    |v - A / (n - c)| <= [(1 + kappa) |Q^ - A| + kappa A] / (n - c) + eta
                      <= [A ((1 + u)**4 (1 + gamma) / (1 - u) - 1) + (1 + kappa)(1 + gamma) n eta] / (n - c) + eta.

For u <= 2**-8, (1 + u)**4 / (1 - u) <= 1 + 5.05 u <= 1.02 and
1 + kappa <= 1.01, so the factor of A is at most
5.05 u + 1.02 gamma <= 5.3 u + 1.02 gamma, and the factor of n eta at most
1.01 (1 + gamma). A / (n - c) is the exact variance plus
n eps**2 / (n - c). []

For 16 n u <= 1, gamma is at most 1.07 (n - 1) u. As the count nears
1 / (2 u), 8,388,608 in float32, gamma nears 1: a sum of that many squares,
each addition rounded in float32, can be that far off.

**The bounds.** E comes from `mean`'s own bounds: the largest distance from
the exact mean S1 / n to the lowest and highest mean an implementation may
hold, under the standard the tolerance is asked for. So the interval is
[max(0, var - B), var + B] (a sum of squares is never negative), and
`foundations.md`, Lemma 3, gives the finite range, the tolerance, and the
flags. It is a proven upper bound, not the exact worst case.

- The mean is held in C where C is wider than the input's format, and in
  the input's format otherwise, which for float32 and float64 are the same.
- **A step in a wider format.** PyTorch's single-output path computes the
  deviations, their squares, and their sum in float64 for a float32 input.
  Each of those roundings is then smaller than the lemma allows, so the
  bound holds for it.
- **Where it does not apply.** p < 8, 2 n u > 1,
  1.02 (1 + gamma) n ((D + E)**2 + eta) at or past C's largest value (D the
  largest element less the smallest: every deviation is at most D + E, each
  computed square at most (1 + u)**3 of its square plus eta, and their
  computed sum at most 1 + gamma times their sum), or a mean with no finite
  bound: no bound.
- **A divisor of 0 or less.** An infinity or NaN, by whether the computed
  sum is zero: both flags are set.
- **Uncertain inputs.** As for `var_welford` below: E gains the largest
  radius, M becomes (sqrt(M) + rho)**2, and the exact variance's own
  movement is added.
- **Flush to zero.** eta is C's smallest normal value, and an element below
  its read threshold (`foundations.md`, Flush to zero between formats, R1)
  may be read as zero.
- **A complex input** is two such computations, one per part, each
  variance rounded to the output format, and one addition there, as PyTorch
  adds the two real variances: each part's B gains 2**-p_O of its variance
  and half of O's smallest step.
- **The normal answer** is the method with every rounding made, each to
  nearest even, as a chain of this library's operations: `mean`, `add` with
  alpha = -1, `multiply`, `sum`, and `divide`, each one's normal answer on
  the one before.

**Checks.** The method run with MPFR in float16, float32, and float64, its
sum in index order and in pairs, stays inside the any-order tolerance on
900 inputs. A sequential Welford pass in float64 on 16 values with mean
1e8 and spread 1 is more than 1,000 units in the last place from the exact
variance, outside this tolerance and inside `var_welford`'s.

## var_welford

Welford's method keeps, for the elements seen so far, a count, a running
mean m, and a running sum of squared deviations s. It adds one element x by

    delta = x - m,    m' = m + delta / n',    s' = s + delta (x - m'),

with n' the new count, and blocks computed apart (by threads, or by a
parallel reduction) are merged by Chan's formula: for blocks a and b with
counts na and nb and N = na + nb,

    delta = m_b - m_a,    m' = m_a + delta (nb / N),
    s' = s_a + s_b + delta**2 na (nb / N).

Every operation is rounded in C, the accumulators' format. The variance is
s / max(0, n - c), then rounded to O. The named algorithm `var_welford` is
this method under any order of elements within blocks and any merging of
blocks: a binary tree whose leaves are the elements, a sequential pass
being the tree that adds one leaf at a time.

**Exact identities.** For a block B write mu_B for its exact mean and M_B
for its exact sum of squared deviations from mu_B. For blocks a and b merged
into B, with delta = mu_b - mu_a,

    mu_B = mu_a + delta nb / N,    M_B = M_a + M_b + delta**2 na nb / N,

and adding one element is the case nb = 1, M_b = 0, where
delta (x - mu_B) = delta**2 na / N.

**The data's sizes.** Let R be the largest |x_i|, and D the largest x_i
less the smallest. Every block's exact mean lies between the smallest and
the largest element, so |mu_B| <= R and |delta| <= D at every merge. For
disjoint blocks, the sum of their M_B is at most M, the whole input's:
each block's own mean minimizes its sum of squares.

**Lemma (Welford's error).** Let p >= 8, let no step overflow, and let eta
bound the error of a product or quotient that underflows (C's smallest
subnormal; with flush, its smallest normal value). Write m^_B and s^_B for
the values an implementation holds for a block B of height h in its merge
tree (a single element has height 0). For that tree write H for its height
and

    S2 = the sum over its merges of min(na, nb) h**2,

h the height of the block a merge makes, and let 16 H u <= 1. With

    g = 2 u (3 D + R) + 5.4 eta,    G = 4.4 u (3 D + R) + 11.1 eta,

1. |m^_B - mu_B| <= h g, and so the computed difference of two blocks' means
   of height at most h - 1 is within h G of the exact one;
2. for the whole input, |s^ - M| <= F with

       F = 1.2 [ 2 G sqrt(2 M S2) + (1 + 8.2 u) G**2 S2 + 16.4 u M
                 + (n + 2) (n - 1) eta + 2.01 u H M ].

Every tree has H <= n - 1 and S2 <= n (n - 1)**2 (a merge has
min(na, nb) h <= min(na, nb) (N - 1) < 2 na nb, the sum of na nb over the
merges is n (n - 1) / 2, and h <= n - 1), which gives the bound for any
tree; a kernel whose tree is known has its own H and S2.

*Proof.* (1) By induction on h. Write e_a and e_b for the two blocks'
errors, at most E, and theta_k for the relative errors of the roundings,
each at most u in magnitude. The computed difference is
delta^ = (delta + e_b - e_a)(1 + theta_1). The merge computes
m^_a + delta^ (nb / N) with a rounded ratio, product, and sum (adding one
element divides delta^ by N, one rounding fewer). So

    m^_B - mu_B = (na / N) e_a + (nb / N) e_b + rounding terms.

The first two terms are a weighted mean of the two errors, at most E. The
rounding terms are at most u (D + 2 E) for theta_1, (2 u + u**2)(1 + u)
(D + 2 E) for the ratio and the product, and u times the sum's value for the
sum, which is within E and those terms of mu_B, at most
R + E + 3.03 u (D + 2 E): together at most 1.01 u (3 D + R + 7 E) for
u <= 2**-8. A product that underflows adds eta, and with flush the
difference and the sum may each be flushed too: 3 eta in all. So with
E_h the bound at height h, and E_h <= E_H throughout,

    E_h <= E_(h-1) + 1.01 u (3 D + R) + 3 eta + 7.07 u E_H,

which gives E_H (1 - 7.07 H u) <= H (1.01 u (3 D + R) + 3 eta) and, put
back, E_h <= h (1.01 u (3 D + R) + 3 eta) / (1 - 7.07 H u). With
16 H u <= 1 the divisor is at least 0.558, so E_h <= h g. The computed
difference of two means of height at most h - 1 is then off by at most
2 E_(h-1) + u (D + 2 E_(h-1)) <= 2.02 E_(h-1) + u D, which is at most
h (4.04 u (3 D + R) + 10.91 eta) + (1/3) u (3 D + R) <= h G.

(2) Take one merge of blocks a and b into a block of height h, with
delta = mu_b - mu_a exact and Delta = h G the bound on |delta^ - delta|.
Write q = na nb / N.

- A merge of two blocks computes delta^**2 q with at most four roundings.
  Its error is at most q (2 |delta| Delta + Delta**2 + 4.1 u (|delta| +
  Delta)**2), plus (n + 2) eta where a product underflows (an underflow in
  delta^**2 is multiplied by at most q <= n).
- Adding one element (nb = 1) computes delta^ (x - m^') with a rounded
  subtraction and a rounded product; its exact value is delta (x - mu') =
  delta**2 q, and |x - mu'| = |delta| na / N <= |delta|. Its error is at
  most 2 |delta| Delta + Delta**2 + 2.01 u (|delta| + Delta)**2.

Set omega = q for a merge of two blocks and omega = 1 for an added element.
Then every merge's own error is at most

    X = omega (2 |delta| Delta + Delta**2 + 4.1 u (|delta| + Delta)**2) + (n + 2) eta,

and omega <= min(na, nb) in both cases.

Two facts about the exact values. First, M_B = M_a + M_b + delta**2 q at
every merge and a single element has M = 0, so over the whole tree the sum
of delta**2 q is M. Second, where an element is added, q = na / N >= 1/2, so
delta**2 omega <= 2 delta**2 q there, and delta**2 omega = delta**2 q
elsewhere. So the sum of omega delta**2 is at most 2 M.

Now sum X over the merges, with Delta = h G.

- By the Cauchy-Schwarz inequality, the sum of omega |delta| h is at most
  sqrt(sum of omega delta**2) sqrt(sum of omega h**2) <= sqrt(2 M)
  sqrt(S2), so the first terms sum to at most 2 G sqrt(2 M S2).
- The second terms sum to G**2 times the sum of omega h**2, at most
  G**2 S2.
- (|delta| + Delta)**2 <= 2 delta**2 + 2 Delta**2, so the third terms sum
  to at most 4.1 u (4 M + 2 G**2 S2) = 16.4 u M + 8.2 u G**2 S2.
- There are n - 1 merges, so the underflow terms sum to (n + 2)(n - 1) eta.

The two additions into s add at most 2.01 u times the new sum: with F_B the
bound for a block, F_B <= (1 + 2.01 u)(F_a + F_b + X) + 2.01 u M_B.
Unrolled over a tree of height H,

    F <= (1 + 2.01 u)**H (sum of X + 2.01 u sum of M_B).

The blocks made at one height are disjoint, so their M_B sum to at most M,
and over all heights to at most H M. (1 + 2.01 u)**H <= e**(2.01 / 16)
< 1.2. []

**The mean.** By (1), the mean an implementation holds for the whole input
is within H g of the exact mean. `layer_norm`'s model takes it from there
(`layer_norm.md`).

**The bounds.** The division by n - c, exact or rounded, and its own
rounding add at most 2.1 u (M + F) / (n - c) + eta. So every
implementation's value before its final rounding is within

    B = (F + 2.1 u (M + F)) / (n - c) + eta

of the exact variance. It is never negative, because no term added into s^
is: a merge adds delta^**2 times the positive na nb / N, and adding one
element adds delta^ (x - m^'), whose factors share a sign, as the new mean
m^' lies between the old one and x (rounding is monotonic). So the interval
is [max(0, var - B), var + B].
Lemma 3 gives the finite range, the tolerance, and the flags.

- **A 16-bit output from a wider C.** PyTorch converts a float64 value to
  float16 or bfloat16 through float32. So where O has fewer than 24 bits
  and C more, the value reaches its final rounding as it is or rounded to
  float32 first, which moves it by at most 2**-24 of itself or half of
  float32's smallest step (Lemma 1): the interval is widened by that.

- B is a worst-case bound. For any tree its leading term is
  2 G (n - 1) sqrt(2 M n) / (n - c), about 12 u (3 D + R) sqrt(n M): it
  grows with the count and with the mean beside the spread, as Welford's
  error does in the worst case. Typical runs are far inside it.
- **Where it does not apply.** p < 8, 16 H u > 1 (for any tree,
  16 (n - 1) u > 1), or 5 n R**2 or M + F at
  or past C's largest value (a step may overflow: the sum an implementation
  holds is at most M + F, and each new term at most 4 n R**2 before its
  roundings): no bound.
- **A divisor of 0 or less.** The output is an infinity or NaN by whether
  the computed s is zero: both flags are set, and no finite value.
- **Non-finite elements** give NaN, the reference's value.
- **Uncertain inputs.** For elements within radii r_i of their midpoints,
  with rmax the largest radius and rho**2 the sum of their squares: the
  lemma holds for every such input with R + rmax, D + 2 rmax, and
  (sqrt(M) + rho)**2 in place of R, D, and M (removing the mean is a
  projection, which lengthens no vector), and the exact variance itself
  moves by at most (2 sqrt(M) rho + rho**2) / (n - c). B takes both. A
  stored value that may be non-finite leaves no bound.
- **Flush to zero.** eta is C's smallest normal value, and an element below
  its read threshold (R1) may be read as zero, which is a radius of the
  threshold's size on every element.
- **Complex inputs.** Each part has its own B. PyTorch rounds each part's
  variance to the output format and adds the two there, so each part's B
  gains 2**-p_O of its variance and half of O's smallest step, and the
  addition is the final rounding.

**Checks.** Welford's method run in float32 over 7,270 inputs (5 to 4,096
elements; normal, offset, wide-range, sorted, and two-valued data; a
sequential pass, random trees, and PyTorch's CPU tree with 4, 8, and 16
lanes) stays inside both parts: the largest |m^ - mu| is 0.25 of H g and
the largest |s^ - M| is 0.042 of F.

It has no `run()`, no normal answer, and no error model: the rounding
sequence depends on the merging, and the error on the data.

## PyTorch's CPU kernel, replayed

layer_norm's and group_norm's default statistics are not bounded by the lemma
above where PyTorch's CPU kernel `RowwiseMoments` (`moments_utils.h`,
PyTorch 2.15) is the implementation: they are that kernel's own values, for
every build of it.

**The kernel.** For a row of n elements and W lanes of the accumulation
format C (float32 for float32 and 16-bit inputs, float64 for float64), with
V = W elements a vector (2 W for a 16-bit input) and L = floor(n / V)
vectors, lane l runs over blocks of at most 16 vectors:

- each element x of its (elements l of each vector, and for a 16-bit input
  also l + W, in a second block state) updates the block state (k, m1, m2):
  delta = fl(x - m1), m1 = fmadd(fl(1 / k), delta, m1), and
  m2 = fmadd(delta, fl(x - m1), m2), for k = 1 to 16;
- a block (both, for a 16-bit input, in turn) is merged into the lowest level
  of a stack by c = fl(k' / (k + k')), delta = fl(m1' - m1),
  m1 = fl(m1 + fl(c delta)), m2 = fmadd(fl(delta k), fl(c delta),
  fl(m2 + m2')); the stack is combined as a binary counter of the blocks,
  then from its lowest level up;
- the n - V L remaining elements update a scalar state by
  m1 = fl(m1 + fl(delta / k)) and m2 = m2 + delta fl(x - m1);
- the lanes are merged into that state in order by m1 = m1 + c delta and
  m2 = m2 + (fl(fl(delta delta) c) k + m2');
- the mean is m1 and the variance fl(m2 / n).

Every step is an IEEE operation of C rounded to nearest even; fmadd is one
rounding where the build's vector fmadd is fused and two otherwise, and each
`a + b c` of the scalar steps is one rounding where the compiler contracts
it and two otherwise. Nothing else varies: the blocks, the stack, and the
order of the merges depend only on n and W, not on the threads, which split
rows, not a row.

**The builds.** PyTorch's CPU wheels (2.15.0, PyPI and
download.pytorch.org) are these five, with W for float32 (half that for
float64), the vector fmadd, and the scalar contraction:

| | W | fmadd | contracted | builds |
|---|---|---|---|---|
| A | 4 | fused | yes | macOS arm64 (clang), Linux aarch64 (GCC; NEON, SVE128) |
| B | 4 | fused | no | Windows arm64 (MSVC) |
| C | 8 | fused | no | Windows x86_64 (MSVC; AVX-512 CPUs run the AVX2 kernel, as the kernels are registered without AVX-512) |
| D | 8 | fused | yes | Linux x86_64 (GCC, AVX2 built with FMA), Linux s390x (GCC), Arm SVE256 |
| E | 8 | unfused | no | x86_64 CPUs without AVX2 (no FMA instruction) |

**The bound.** `product.c`'s `welford_variants_run` runs each variant in
the emulated arithmetic of `foundations.md` (Lemma E: each step the IEEE
operation's result, with its flush rules), so each variant's value is the
value its build computes. The statistic's bounds are their hull, around the
reference rounded to C as an operand's are (Lemma 3's form, with the
reference held): every build's value lies inside. With flush to zero each
variant runs flushed and not, and the hull takes both, since PyTorch's
flush reaches the kernel's reads and steps (R1, R3); flushed, it runs by
its CPUs' rule (`foundations.md`, Flush to zero between formats): ARM's
for A and B, x86's for C and E, and both for D (x86_64 and Arm SVE256).
ARM's rule makes a zero of a result whose exact value is below 2**emin;
x86's rounds that value to p bits with no limit on the exponent first and
keeps the result where it reaches 2**emin, which is then the result
(`emulate.c`'s FEMU_FLUSH_X86, in every rounded step and in the
divisions). A row whose reference
or any variant's value is not finite takes this section's lemma instead.

**Where it applies.** The default statistics of layer_norm and group_norm
(their `folded` and `rsqrt_ulps` methods included): Welford's method over
PyTorch's CPU tree, the correction 0, a real input of exact values (not an
earlier result's), C the default compute format, and the normal standard.
Elsewhere (another compute format, the any-order standard, an earlier
result, `welford`'s any tree, the CUDA and cuDNN trees) the lemma's bounds
stand.

**Checks.** On PyTorch's own mean and rstd, recorded at layer_norm rows of
768 to 8192 elements and group_norm shapes from (2, 320, 64, 64) to
(2, 96, 7, 7), normal and mean-100 data, in float32, float64, and both
16-bit formats (their statistics kept in float32 by float32 weight and bias):
variant A equals the macOS arm64 and Linux aarch64 CPUs' on every row, and
variant C the Windows x86_64 CPU's; each other variant misses some rows.
A later PyTorch that changes `RowwiseMoments` changes these variants, as a
release that changes its CUDA kernels changes `cuda_tree`'s trees.

## The tree lemma per level

The lemma above takes one kind of step. CUDA's batch_norm kernels take three,
and their trees are known, so the bound is taken step by step over the tree
(`moments.py`'s `_bn_native_levels` and `_cudnn_thread_levels`, evaluated
per channel by `product.c`'s `levels_bound`). Let 2**-8 >= u, and let every
count be exact in C (at most 2**p) until Counts past the format's exact
integers below, which adds each count's rounding.

- **An added element** (Welford's update, its division IEEE's or by a
  reciprocal within 1.65 u, rcp.approx's on the GB10, which the lemma's 2 u
  + u**2 for the ratio and the product holds): the mean's bound grows as in
  the lemma's proof, E' <= E + 1.01 u (3 D + R) + 3 eta + 7.07 u E', so
  E' <= (E + 1.01 u (3 D + R) + 3 eta) / (1 - 7.07 u).
- **A weighted merge** (PyTorch's `batch_norm_collect_statistics_kernel`):
  m' = fl(fl(fl(n_a m_a) + fl(n_b m_b)) f) with f = fl(1 / N) (float32: the
  double 1 / N rounded to float, within u (1 + 2**-29)). With the blocks'
  values x = mu + e, |e| <= E, the computed value is (n_a x_a (1 + t1) + n_b
  x_b (1 + t2))(1 + t3)(1 + tf)(1 + t4) / N, |t| <= u. Its distance from
  (n_a x_a + n_b x_b) / N, a weighted mean of the blocks' values (within E of
  mu'), is at most (R + E)(u (1 + u)**3 + (1 + u)**3 - 1) <= 4.03 u (R + E)
  for u <= 2**-8, and each of the five products may underflow (5 eta). So
  E' <= (E + 4.03 u R + 5 eta) / (1 - 4.1 u), with E the larger of the two
  blocks' bounds.
- **A merge with an empty block**: m' = fl(fl(n m) f), two roundings and f's:
  E' <= (E + 3.03 u R + 2 eta) / (1 - 3.1 u). The sum of squares is unchanged
  (the term has the factor 0).

For the sum of squares, a weighted merge computes var_a + var_b +
fl(fl(fl(fl(d d) n_a) n_b) f) with d the computed difference of the means,
within Delta = 2.02 E + u D of the exact one (part 1 of the lemma); its
term's own error is at most q (2 |delta| Delta + Delta**2 + 5.1 u (|delta| +
Delta)**2) with five roundings in place of four. An added element is the
lemma's: its term delta^ fl(x - m') has a factor whose error is the new
mean's, so its Delta is 2.02 E' + u D with E' the block's bound after the
add (at a thread's first add E = 0 but E' is not). With

    W = the sum over the merges and adds of min(na, nb) Delta**2,

Delta a merge's from its blocks' E and an add's from E', the lemma's proof
goes through with W in place of G**2 S2 and 5.1 u in place of 4.1 u:

    F = 1.2 [ 2 sqrt(2 M W) + (1 + 10.2 u) W + 20.4 u M
              + (n + 2) (n - 1) eta + 2.01 u H M ].

E at every block is linear in u (3 D + R), u R, and eta, with coefficients
fixed by the tree and u, so W is a quadratic form in u (3 D + R), u R, u D,
and eta. Its ten coefficients, and E's three, are computed once per tree
(each step rounded up), and evaluated on a channel's R and D (and, for
uncertain inputs, R', D', and M' as above). The mean's bound is E plus rmax;
the variance's division and its rounding are the lemma's.

**PyTorch's tree** (`Normalization.cuh`, PyTorch 2.15): blocks of (tf, 512 /
tf) threads, tf the first of 32, 64, 128, 256 at least H W (else 512);
thread (x, y) a Welford pass over the images y, y + 512 / tf, ... and in each
the positions x, x + tf, ...; an XOR butterfly over each warp's lanes (as
lane 0 sees it, offset 2**i merges adjacent blocks of 2**i lanes) and another
over the 16 warps' results in warp 0, lanes past them empty.

**CUDA layer_norm's vectorized kernel** (`cuWelfordOnlineSum` and
`cuWelfordCombine`, `layer_norm_kernel.cu`, PyTorch 2.15; its tree is
`layer_norm.md`'s) takes the same three kinds of step, in float32, with
counts that are float32 values exact below 2**24 (the kernel runs only for
n <= 2**24). Its reciprocals 1.0f / k are IEEE's, correctly rounded (no fast
math), and nvcc may fuse any product into the sum that follows; fusing only
removes roundings.

- Its add, m' = m + delta fl(1 / k) and s' = s + delta fl(x - m'), is the
  lemma's: the ratio by a rounded reciprocal and its product are the two
  roundings the lemma's 2 u + u**2 holds, then the sum.
- Its merge forms c = fl(1 / N), n_a' = fl(n_a c), n_b' = fl(n_b c), and m' =
  fl(fl(n_a' m_a) + fl(n_b' m_b)): each term n_x x_x / N carries four
  factors (1 + t), c's, its scaled count's, its product's, and the sum's, as
  each of the weighted merge's terms does, so the computed mean is within (R + E)((1 +
  u)**4 - 1) <= 4.03 u (R + E) of the weighted mean, and only the two
  products can underflow (at most the merge's 5 eta). Its sum of squares
  fl(s_a + s_b) + fl(fl(fl(d d) n_a) n_b') has five roundings in the term
  (the square, the product by n_a, the two in n_b', and the product by n_b')
  and two additions, as the weighted merge's.
- A merge with an empty block (count 0) is not skipped: n_b' = 0 and its
  product is 0, so m' = fl(fl(n_a fl(1 / n_a)) m_a), three roundings as the
  empty merge's, and s' = s_a exactly. Two empty blocks give a count of 0,
  and the kernel's m = s = 0: an empty block again.

So the per-level bounds hold over its tree, walked by `_ln_vectorized_levels`
with u = 2**-24 and no count roundings.

## The combination lemma (cuDNN's kernel_NCHW)

cuDNN's `kernel_NCHW`: T = 512 threads, each a
Welford pass over its positions (with rcp.approx), then m = fl(S fl(1 / n)),
S the depth-9 tree sum of fl(n_t m_t), and M2 the depth-9 tree sum of
fma(n_t, fl(d_t d_t), M2_t) with d_t = fl(m_t - m). With E_t, W_t, and H_t the
largest thread's (k elements) per-level bounds,

- |m^ - mu| <= e_m = E_t + (gamma_9 (1 + u) + 3.03 u)(R + E_t) + 2 eta:
  S's n_t m_t are within n_t (E_t + u (R + E_t)) of n_t mu_t (exact
  weights), the depth-9 tree adds gamma_9 of their magnitudes, at most n (R
  + E_t), and fl(1 / n) and the product add 2.03 u of the result;
- with Delta = (E_t + e_m)(1 + u) the bound on |d_t - (mu_t - mu)|, the
  exact M = the sum of M_t + n_t (mu_t - mu)**2, and the threads' own
  errors summed by Cauchy-Schwarz over the T threads (the sum of M_t is at
  most M, so the sum of sqrt(2 M_t W_t) is at most sqrt(2 M T W_t)),

      sum F_t <= 1.2 [ 2 sqrt(2 M T W_t) + (1 + 8.2 u) T W_t + 16.4 u M
                       + 2.01 u H_t M + T (k + 2)(k - 1) eta ],
      tau = sum F_t + 2 Delta sqrt(n M) + n Delta**2 + 6.2 u (M + n Delta**2) + 2 n eta,
      |M2^ - M| <= (1 + gamma_10) tau + gamma_10 M,

  the second term of tau from the sum of n_t |mu_t - mu| <= sqrt(n M) by
  Cauchy-Schwarz, the third from n_t Delta**2 summed, 6.2 u for the fma and
  the square's roundings, and gamma_10 for the depth-9 tree with the fma.

The variance cuDNN uses, fma(M2, fl(1 / n), eps), is M2 / n within the
lemma's division terms, and eps added with one rounding. **singleread**
(and `singleread_spec`) take two passes, each sum a thread's sequential sum
and then the depth-9 tree, depth L = k - 1 + 9 for k elements a thread: |m^ -
mu| <= gamma_L R + 2.03 u (R + gamma_L R) + eta, and M2 within n e_m**2 (1 +
gamma_(L+3)) + gamma_(L+3) M of M: a thread's first term fma(d, d, 0) carries
d = fl(x - m^) twice (two factors), its own fma, the k - 1 further fmas, and
the 9 levels, k + 11 = L + 3 roundings.

On a 65,536-element float32 channel these constants give the mean's bound
4.687e-4 and the variance's 0.01386 for PyTorch's kernel, and 4.542e-4 and
0.007255 for cuDNN's.

## Counts past the format's exact integers

A format of precision p holds every integer up to 2**p exactly. The CUDA
kernels hold their counts as integers converted to C at each use, or as
values of C summed (group_norm's `WelfordOps`), so past 2**p a count is not
exact, and each use of it adds roundings that the lemmas above leave out.
They are counted as follows; within 2**p nothing changes.

- **An added element.** The new count k is converted from an integer, one
  rounding, before the division: with that division's own rounding the add
  has the two roundings the lemma budgets for a merge's ratio and product
  ((2 u + u**2)(1 + u), of which the add's single division used one), so its
  step stands. cuDNN's add divides by rcp.approx(fl(k)), within (1 + u)(1 +
  1.65 u) of 1 / k: 0.66 u beyond that budget for u <= 2**-8, times (1 +
  u)(D + 2 E), so with u D <= u (3 D + R) / 3 the step becomes
  E' <= (E + 1.235 u (3 D + R) + 3 eta) / (1 - 8.42 u).
- **PyTorch's batch_norm merge.** n_a and n_b, converted to C, are each
  within c_n of themselves (c_n = u past 2**p, else 0), and N = n_a + n_b,
  converted to float32 by `fmaxf`, within c_N = 2**-24 past 2**24 (else 0),
  so f is within (1 + tf)(1 + c_N / (1 - c_N)) of 1 / N. The computed mean
  is then within (R + E)((1 + 4.03 u)(1 + c_n)(1 + c_N') - 1) of the
  weighted mean, c_N' = c_N / (1 - c_N), which replaces 4.03 u R in the
  step, and the divisor's 4.1 u grows by the same excess; the empty merge's
  3.03 u alike with c_n and c_N of its one count. The sum of squares' term
  carries n_a, n_b, and f: its 5.1 u becomes (1 + 5.1 u)(1 + c_n)**2 (1 +
  c_N') - 1, the largest over the merges, in F's 10.2 u and 20.4 u (twice
  and four times it). In float64 c_N is float32's 2**-24, as `fmaxf` gives
  it, so a channel past 2**24 elements carries a float32 rounding there.
- **cuDNN's kernel_NCHW.** fl(n_t m_t) and fma(n_t, fl(d_t d_t), M2_t) take
  the thread's count n_t, and fl(1 / n) the channel's n. Each count past
  2**p adds 1.05 u to e_m's 3.03 u (its own rounding, with the depth-9
  tree's gamma_9 on the term's larger magnitude), n_t adds 2.1 u to tau's
  6.2 u (twice its rounding, for (|a| + |b|)**2 <= 2 a**2 + 2 b**2), and n
  adds 1.05 u to the division's 2.1 u, as fl(1 / n) carries n's rounding.
  singleread's mean takes n alike: 1.05 u more beside its 2.03 u, and its
  division the same 1.05 u.
- **group_norm's `WelfordOps`.** A thread's count is converted from an
  integer (one rounding past 2**p) and each merge's count is fl(n_a^ +
  n_b^), one more rounding past 2**p; a count formed through j of these is
  within kappa = gamma_j of the exact count, and `_cuda_tree` gives the
  largest j over the trees the kernels take. A merge's ratio fl(n_b^ /
  fl(n_a^ + n_b^)) is then within c = (1 + kappa) / ((1 - kappa)(1 - u)) - 1
  of n_b / N before its own rounding, its sum-of-squares term's n_a^ times
  that ratio within c_s = (1 + kappa)(1 + c) - 1 of q, and the variance
  divides by the total's n^, within kappa. Every one of these is a factor
  (1 + t) with |t| <= u* - u beside a rounding of u, so (1 + u)(1 + t) <=
  1 + u* with

      u* = u + 1.01 c_s,

  and the lemma's proof goes through with u* for u in every step: the ratio
  and product (2 u* + u*^2), the term's four roundings (4.1 u*), and the
  division's 2.1 u*. The conditions become u* <= 2**-8 and 16 H u* <= 1;
  where they fail there is no bound.
- **A count past the largest value.** Where n rounds to infinity in C
  (65,520 in float16), fl(1 / n) is 0 and the kernel's statistics are no
  longer near the exact ones: there is no bound, for each of these
  kernels.

## The backward

With g the gradient of the `var` output,

    grad_x_i = 2 g (x_i - mu) / (n - c) = 2 g (n x_i - S1) / (n (n - c)),

a fraction in the exact S1, rounded once to the input's format. For a
complex input g is real and each part of grad_x is this on that part.
Integer inputs have no gradient.

- **Special values.** Where an element, the mean, or g is not finite, or
  n - c = 0, the value is PyTorch's formula
  (2 / (n - c)) g (x_i - mean) by IEEE rules on exact values: a deviation
  from an infinite mean is an infinity or NaN, 2 / 0 is +inf, and an
  infinity times a zero is NaN.

**The model** is PyTorch's formula, step by step in C, each step's result
rounded to the dtype O:

    k   = fl(2 / (n - c)), computed in float64 and rounded to float32 for a
          16-bit O, to O otherwise,
    t   = fl_O(fl_C(k g)),
    d_i = fl_O(fl_C(x_i - m)), with m the mean rounded to O,
    out = fl_O(fl_C(t d_i)),

each step an operation of this library on the result of the step before:
`multiply`, `mean`, `add`, and `multiply`. The scalar's format is the
kernels': PyTorch's multiply reads a Python scalar operand of a 16-bit tensor
in its float32 opmath type (`original_scalar_value<opmath_t>` on the CPU),
and CPU, CUDA, and MPS (PyTorch 2.15.0) all reproduce this sequence bit for
bit on float16 and bfloat16 inputs, where k rounded to the dtype does not
(PyTorch 2.15.0 on the Linux arm64 CPU and CUDA: 1024 of 1024 against
735 in float16). With C = O (`compute=` the dtype) each step rounds in O alone. Where n - c < 0, PyTorch's
reduction to a single output divides by max(0, n - c) = 0, so its gradient
is an infinity or NaN: the three flags are set beside the formula's range. By Lemma 3 the tolerance is
measured from this backward's reference to the last product's interval.
The reference comes from the exact mean and the exact scalar, so it need
not lie in that interval itself; the range holds it (`foundations.md`, A
chain's range holds the reference).
