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

**The model** is PyTorch's formula, step by step in C:

    k   = fl(2 / (n - c)), computed in float64 and rounded to the dtype,
    t   = fl_C(k g),
    d_i = fl_C(x_i - m), with m the mean rounded to x's format,
    out = fl_C(t d_i),

each step an operation of this library on the result of the step before:
`multiply`, `mean`, `add`, and `multiply`. Where n - c < 0, PyTorch's
reduction to a single output divides by max(0, n - c) = 0, so its gradient
is an infinity or NaN: the three flags are set beside the formula's range. By Lemma 3 the tolerance is
measured from this backward's reference to the last product's interval.
The reference comes from the exact mean and the exact scalar, so it need
not lie in that interval itself; the range holds it (`foundations.md`, A
chain's range holds the reference).
