# Shared definitions and lemmas

The definitions and lemmas every operation's proof builds on: the notation,
one rounding of an interval (Lemma 1), a sum in any order (Lemma 2), block
sums carried in a second format (Lemma C), sums by tensor-core steps (Lemma
T), transforms by passes of butterflies (Lemma N), the final rounding and the
tolerance (Lemma 3), how `exact` stores
enclosures and decides a rounding by a sign, directed dyadic arithmetic and
the enclosures of ln 2, exp, log, pi, cos, sin, and the arctangent (Lemmas
Q, X, W, W3, Y, M, Z, and K), the normal standard (Lemmas S, B, L, O and A, exact terms in Lemma U,
few terms in Lemma F, and one rounded value in Lemma V), the normal answer
(Lemma E), a sum divided by a count (Lemma P), results as inputs and results
moved by position (Lemma Vw), the square root of a fraction rounded by
integers (Lemma R), the model, uncertain inputs, normal answer, and gradient
cases the elementwise library functions share, and the exact-value
operations: the image of an interval (Lemma Im), zeros at a tie, NaN
operands, scalar parameters, flush to zero, their gradients, and bool
results.

## Notation

A floating-point format F has precision p (significand bits, including the
implicit bit) and smallest normal exponent emin. For a real y != 0 let
e(y) = floor(log2 |y|), and let

    ulp(y) = 2**(max(e(y), emin) - p + 1),

the spacing of F's values near y (subnormal spacing below 2**emin). Rounding y
to F with an error of at most c units in the last place means

    |fl(y) - y| <= c * ulp(y).

Correct rounding to nearest has c = 1/2 and directed rounding has c = 1. A
library function that is accurate to c ulps, such as `exp` within 2 ulps,
satisfies the same inequality with that c. In an operation's tolerance model,
every rounding in the compute format is to nearest, whatever `rounding` the
operation is given; `rounding` sets the reference's rounding and the model's
final rounding to the output format (Lemma 3). A named algorithm sets its own
roundings. The flush-to-zero option changes
only one thing: a value that moves into a float format (an input read, a
result rounded, the output rounded) may be replaced by zero where it is below
that format's threshold (Flush to zero between formats).

## Lemma 1: one rounding of an interval

Let X = [lo, hi], M = max(|lo|, |hi|), and L be F's largest finite value. The
overflow threshold T is L plus half an ulp of L for correct rounding to
nearest (c = 1/2), and L itself in the directed modes and for library
functions within c > 1/2 ulps. If M < T (M <= L in the directed modes and for
library functions), then every fl(y) with y in X is finite and lies in
(X + [-r, r]) intersected with [-L, L], where

    r = c * ulp(M)                       (no flushing)
    r = c * ulp(M) + 2**emin             (flushing, if X reaches below 2**emin in magnitude, or,
                                          for c > 1/2, if its end nearest 0 less c * ulp(M) reaches
                                          the largest subnormal value 2**emin - 2**(emin - p + 1))

*Proof.* ulp is nondecreasing in |y|, so for y in X,
|fl(y) - y| <= c * ulp(y) <= c * ulp(M). With flushing, a flushed result is 0
and comes from a y whose value before the flush is subnormal. For c = 1/2
(one rounding) that needs |y| < 2**emin, since 2**emin is a value of F and a
rounding is monotone; so X reaches below 2**emin, and the error is
|y| < 2**emin. For c > 1/2 the value before the flush is a subnormal value
within c * ulp(M) of y, at most 2**emin - 2**(emin - p + 1) in magnitude, so
X's end nearest 0 less c * ulp(M) reaches that value, and the error is
|y| <= that value + c * ulp(M) < 2**emin + c * ulp(M). A result that is not
flushed obeys the first bound.
Rounding to nearest gives a value of magnitude at most L for every |y| < T: a
y between L and T rounds to L. A directed rounding of |y| <= L gives a value
between y and the next value of F toward its direction, so at most L; a
library function within c ulps returns a value of F, and F has no finite
value beyond L. So every fl(y) is finite, of magnitude at most L, and within
r of y. []

A boundary may take the flushing case on its own, without the flush-to-zero
option (its setting's `flush`): a library function that, for a result below
2**emin, returns 0 or another value of F within 2**emin of it. The proof's
flushing case covers it unchanged, since that error is below 2**emin.
Every reader of a setting takes the flushing case under the flush-to-zero
option or where its setting's `flush` allows it.

Every fl(y) is also a value of F (0 included, with flushing), so the
enclosure is snapped inward to F's values: its lower end rounded up and its
upper end rounded down to F's grid (the multiples of ulp at each end's
magnitude, the subnormal spacing below 2**emin; a format without subnormals
holds a subset of these, so the snapped ends still enclose its values). This
matters where r spans less than one spacing of F, as near a huge mask value:
a logit within half an ulp of -L has the single value -L, where r alone
would leave an enclosure about one ulp wide. Should the snapped ends cross
(no value of F in the enclosure), the unsnapped enclosure is kept.

The snapped enclosure bounds the rounded values, not the rounding's error:
its ends can lie closer to X than r (an end of X on F's grid stays where it
is). A bound that needs the error itself, |fl(y) - y| <= r, takes r (the
`lean_error`, `errors.c`).

This is `lean_ends` (`errors.c`). Where M
reaches the threshold it reports no bound, and the tolerance is infinite. Below it, clipping to [-L, L] changes nothing when M + r <= L;
when M + r > L it keeps a bound that is still finite.

### One rounding at each end

A correct rounding (c = 1/2, to nearest with either tie, or a directed
rounding) is monotone: for y < y', fl(y) <= fl(y'). To nearest, a = fl(y')
below b = fl(y) would put y at or above the midpoint of a and b (b is at
least as near to y) and y' at or below it (a is at least as near to y'), so
y' <= y; a directed rounding is the largest (smallest) value of F at most
(at least) its argument, which rises with it. With flushing a result
below 2**emin becomes 0, which lies between the results of its own sign and
those of the other, so the flushed rounding is monotone too. So every fl(y)
with y in X lies between fl(lo) and fl(hi), and each end needs Lemma 1 at
its own magnitude only: where an interval spans many binades, as a
gradient's over a box does, its lower end is no longer moved by an ulp of
its upper end's binade.

Each end moves by Lemma 1's error at its own magnitude: lo to lo - r(lo)
and hi to hi + r(hi), where r(y) = c ulp(y) in y's own binade, except that
a |y| exactly a power of two P above 2**emin takes the ulp of the binade
below it, r(P) = c ulp(P) / 2. That is sound: P is a value of F and fl(P)
= P. It also keeps a wider interval's range around every narrower one's,
as an earlier result's box needs (Results as inputs: a box's bounds hold
the bounds at each of its points). Let a(y) be y - r(y) rounded up to F's
grid. fl(y) is a value of F at or above y - r(y), so a(y) is at most
fl(y), and for every y' in X, fl(y') is at least fl(lo) and so at least
a(lo). And a rises with y. Within a binade y - r(y) rises, and by the rule
at P it is continuous from below at each P > 0: just below P it is y - c
ulp(P) / 2. Just above P it drops to y - c ulp(P), but rounded up to the
grid that drop vanishes. The values of F just below P are P - ulp(P) / 2
and P - ulp(P). For c = 1/2, both P - ulp(P) / 2 + e (small e > 0) and P -
ulp(P) / 4 round up to P. For c = 1, both P - ulp(P) + e and P - ulp(P) /
2 round up to P - ulp(P) / 2. Below 0, y - r(y) only rises at each power
of two's negation -P, from -P - c ulp(P) to -P - c ulp(P) / 2. So an
interval X' inside X has a(lo) at most a(lo'). The upper end is the
mirror: y + r(y) rounded down to the grid is -a(-y). At 2**emin and below,
ulp is the same in both binades, and the rule changes nothing. Without the
rule, y - r(y) would drop at each P to P - c ulp(P), below fl(y) = P for y
just under P, and a narrower interval whose lower end is P would take a
bound below its wider one's. With flushing, where X reaches below 2**emin
in magnitude, each end moves a further 2**emin, as in Lemma 1. Each end is
then clipped to [-L, L] and snapped inward to F's values, and where M
reaches the threshold there is no bound, as above. This is
`elementary.c`'s `lean_or_left_each`; Lemma 3's `final_bounds_each` takes
the final rounding the same way.

## Flush to zero between formats

With the flush-to-zero option an implementation flushes wherever a value
moves into a float format: where an input is read, where an operation's
result is rounded to the compute format C, and where the value is rounded to
the output format O. The model is PyTorch's CPU arithmetic under
`torch.set_flush_denormal(True)`, on x86 and on ARM.

Write wide(F) for float32 where the float format F has less precision than
float32, and for F otherwise: implementations hold narrower floats in float32
(`boundaries.default_compute`). Write t(F) for the smallest normal number of
wide(F).

**What the implementations compute.** On both CPUs:

- A subnormal float32 or bfloat16 value converted to float32 or float64 is a
  zero of its sign, and a float64 value below 2**-126 converted to float32 or
  bfloat16 is a zero of its sign. bfloat16 passes through float32.
- float16 and the 8-bit float formats are converted by steps that do not
  flush, in both directions. No nonzero value of theirs is below 2**-126, and
  a value below 2**-126 rounds to zero in them anyway.
- An operand that type promotion converts to a wider format is converted
  first, and flushed there: float32 data added to, multiplied by, or divided
  with float64 data has its subnormal values read as zero, also where it has
  shape (). A Python scalar has no format of its own.
- A complex value is two parts, each as its real format.

The CPUs differ in where a rounding tests for the flush. ARM tests the exact
value before the rounding: every value below the smallest normal number 2**e
is zero. x86 tests the value rounded to p bits with no limit on the exponent:
a value that rounds up to 2**e stays 2**e. A build may also run part of an
array on threads that do not flush. So where a value may be flushed, both
the zero and the unflushed value are outputs of correct implementations.

**R1, reading.** With flush, an input element held in the format A whose
magnitude is below max(t(A), 2**emin of C) may be read as a zero of its
sign. A flushed read moves the input by its magnitude, which is below that
threshold: Lemma 2's moved terms, Lemma N's r_j, and Results as inputs take
it with this threshold.

**R2, the last rounding.** With flush, a value y before the final rounding
to O with |y| < t(O) may give a zero of its sign. Where t(O) is at most C's
smallest normal number this adds nothing: y is a value of C or its flushed
zero already (Lemma 1's flushing case), unless the bound on y leaves out the
root's rounding, whose flush R2 then takes (Lemma 3, The root's rounding).

**R3, the normal answer.** It reads by R1, always as zero; it flushes a
result in C where the exact value before the rounding is below C's smallest
normal number; and it flushes the last rounding by R2 where the value before
it is below t(O). That is ARM's rule.

**Promoted operands.** Let an operand held in A be converted to a wider
format before the operation, and let x be one of its parts.

- If x is exact and 2**emin of C <= |x| < t(A), an implementation read x or
  a zero of its sign. Both lie within |x| of x, so x is an input with the
  radius |x| (Results as inputs), and the bound for that radius holds.
- If x is an earlier result's value with radius r > 0, its stored value x'
  lies within r of x. Where |x| - r < t(A) the stored value may be below
  t(A) and read as zero, so the radius also covers |x| there (`operands.c`'s
  `part_radius`, with t(A) in place of C's smallest normal number).
- A part below 2**emin of C is read as R1 says by the operation itself.

An integer or bool operand has no threshold: its nonzero values are at least
1 in magnitude.

An operation whose kernel takes each operand on its own can read an exact
promoted operand by R1 directly, with t(A) as its threshold, and keep the
radius for earlier results: `divide` does (`divide.md`), so its readings of
an exact operand stay the two values, x and the zero of its sign.

## Integers read in a floating-point format

An integer array beside a floating-point operand (`multiply`, `add`,
`subtract`, `divide`, and the exact-value operations `copysign`, the
comparisons, `maximum`, `minimum`, `fmax`, `fmin`, `fdim`, `clip`, the
remainders, `fma`, and `where`: Exact-value operations, Mixed integer and
float operands) gives a floating-point format, as PyTorch gives: the
format of the floating-point arrays of shape () beside it (promoted as
PyTorch promotes them), else, beside a floating-point scalar, float32. An
integer input to gelu, silu, and softplus gives float32. Call that format F.
PyTorch promotes no integer to a float8 format, so a float8 F raises
TypeError. The reference is the operation at the integers themselves.
PyTorch's kernels convert each integer n to F first, rounding to nearest
even, to float16 and bfloat16 through float32, and compute on n'. An
integer scalar in [-2**63, 2**64 - 1] beside floating-point operands of
`multiply`, `add`, `subtract`, and `divide` that no binary format of at most
64 bits holds exactly is read the same way, held exactly in int64 or uint64:
PyTorch converts it to F, or to float32 beside float16 and bfloat16, before
it computes. Beside complex operands it is the real part of a complex
value, read the same way with F the parts' format, and so is an integer
array of shape () where every operand of `multiply`, `add`, `subtract`, or
`divide` has shape () and some are complex, and an integer array beside a
complex operand of shape () or a complex scalar, which gives that operand's
complex format, else complex64, as PyTorch gives (`multiply.md`, Wide
integer scalars beside complex operands; `add.md`; `divide.md`, Integer
operands).

The model takes the operand as an input with the value n and the radius
r = max |n' - n| over the direct conversion fl_F(n) and the one through
float32, fl_F(fl_32(n)), and 0 where F holds n (every n of at most 2**p in
magnitude, p F's precision; every n of int8, uint8, int16 and bool for
float32). For |n| < 2**64, r is an integer of at most 2**(63 - p) + 2**39
(half an ulp of F and half one of float32 below 2**64; 2**(63 - p) without
the conversion through float32): below 2**56 for bfloat16 (p = 8), more bits
than float64 holds exactly. The model holds r as a float64 rounded up (exact
below 2**53), so the radius is never below r. So n' lies within the radius
of n, and by Results as inputs the bound for that radius holds every output
an implementation computes from n'. A nonzero integer never rounds to zero, and
|n| < 2**64 is below the largest value of float32, float64 and bfloat16, so
for those the conversion adds no flag. float16's largest value is 65504: an
integer that converts past it becomes an infinity of its sign, and the model
takes that infinity as a value the input may have been stored as (its flag),
with the radius of the integers it holds. The normal answer computes on n',
converted as PyTorch converts it. An integer earlier result may have been
stored as any integer m in its bounds [l, h] (its value comes from uncertain
inputs, as `count_nonzero` and `any_of` make). A correctly rounding conversion
is monotone, so fl(m) lies in [fl(l), fl(h)], each within its end's radius
r_l or r_h, and |fl(m) - n| <= R + max(r_l, r_h) with R the result's own
radius, which bounds |m - n|. The model takes that sum, rounded up in
float64, as the radius, with the result's flags and the ends' (an end past
float16's range flags that infinity), and the result's normal values
converted. An integer earlier result of shape () beside operands with
dimensions of a floating-point or complex kind is read the same way, F their
format (their parts' format for complex ones), its value n held exactly in
float64 (TypeError past 2**53 in magnitude), and it gets no gradient. The radius holds
every value between n and n', which a correctly rounding conversion does not
make; the bound is wider than n' alone gives by at most that step, and only
where F does not hold n. Where `add` cannot fold a floating-point scalar into
its coefficient (the coefficient would not fit a format of at most 64 bits,
or the scalar is an earlier result), integers of at most 2**53 in magnitude
are held exactly in float64 with the same radius, values, and flags; this
changes no value the model reads. The activations' methods, PyTorch's
formulas, run on n' itself, their range measured from the reference.

## Lemma 2: a sum in any order

Let t_1 .. t_n be exact real terms and s = sum t_i. An implementation computes
s by any sequence of rounded operations to F: additions of two values, fused
multiply-adds that merge a term into a value, and roundings of a single term
(for example `fma(a, b, 0)`). Each rounding obeys

    fl(x) = x * (1 + d) + h,   |d| <= u,   |h| <= eta,

with u = 2c * 2**-p, and eta = 2c * 2**(emin - p) (the absolute error of a
subnormal result), or eta = 2**emin with flushing (a flushed result has
d = 0 and h = -x). Let D be the most roundings on any term's path to the result
and R the number of roundings whose h can be nonzero. If D * u < 1, the computed
sum s' obeys

    |s' - s| <= gamma(D) * sum |t_i| + R * eta * (1 + gamma(D)),
    gamma(D) = D * u / (1 - D * u).

For any order, D <= n, and R <= n without flushing (R <= 2n - 1 with flushing).

*Proof.* Unrolling the operations,

    s' = sum_i t_i * prod_{j in path(i)} (1 + d_j) + sum_k h_k * prod_{j in after(k)} (1 + d_j),

where path(i) are the roundings on term i's way to the result and after(k) are
the roundings after rounding k on its way to the result; |path(i)| <= D and
|after(k)| <= D - 1. By Higham (Accuracy and Stability of Numerical Algorithms,
2nd ed., Lemma 3.1), |prod_{j=1..m} (1 + d_j) - 1| <= gamma(m) and
prod_{j=1..m} (1 + |d_j|) <= 1 + gamma(m) for m * u < 1, and gamma is increasing.
Subtracting s gives the bound.

For the counts: the operations form a tree whose leaves are the n terms. A tree
with n leaves has height at most n - 1, and a term may also be rounded once on
its own before it enters the tree, so D <= n.

Without flushing, an addition of two numbers of F has h = 0. Every number of F
is an integer multiple of 2**(emin - p + 1), so their sum is one too. If the
sum's magnitude is below 2**emin, it is a subnormal number of F and the
addition is exact; otherwise the result is normal and only d applies. So h can
be nonzero only at a rounding that involves an exact term: a fused multiply-add
that merges it, or the rounding of a term on its own. Each term passes exactly
one such rounding, so R <= n. With flushing, an addition whose result would be
subnormal is flushed, so every rounding counts. Every addition or fused
multiply-add merges two values into one, so exactly n - 1 of them reduce n
values to one, and at most n roundings act on single terms, so R <= 2n - 1. []

Any order uses D = n with R = n, or R = 2n - 1 with flushing (`errors.c`'s
`any_order_counts`, which `sums.c` and the attention programs share). So the bound holds for every order, with or
without fused multiply-add, and also when each product is rounded first. The
code evaluates it with outward-rounded dyadic arithmetic
(`attention_tol.c`'s `acc_of` and `acc_apply`, which the step-by-step
programs use; the tolerances' any-order level uses it through Lemma A below).
If D * u >= 1, or if mass + error could exceed F's largest finite value (so a
partial sum could overflow), they report no bound. The partial sums are
bounded by mass + error by the same unrolling.

**Exact zero terms.** An implementation may also add terms that are exactly
0 in every implementation (the keys an attention row does not keep). Such a
term's own rounding is exact, and so is an operation that adds one, or a sum
of them, to a value x (x + 0 = x, fma(0, b, x) = x), except that with
flushing it may give 0 for a subnormal x. That x is the result of a rounding
of the sum without the zeros: a merge of two of its values, or the operation
where a term enters it (its own rounding, or a fused multiply-add taking it
into a sum of zeros, which rounds that term alone). Its result x being
subnormal, that rounding may flush it itself, and from there to the zero's
addition x passes only additions of zeros, which leave it. So every
computation with the zeros is one of the sum without them, and the bound for
n, the terms that can be nonzero, holds: R counts a rounding of its own for
every term, where each such flush is charged. Without that count (exact
terms, Lemma U), a subnormal term could reach a zero's addition with no
rounding before it, and each term's flush there would be one more.

## Lemma C: block sums carried in a second format

Some kernels add a sum block by block into a value held in a second format C,
rounding it to C after every block: a matrix product with beta = 1 into an
output of a narrower format, called once per block of the sum.

**Model.** The terms t_1 .. t_n are split into blocks 1 .. m in order; block j
has exact sum B_j, mass M_j (the sum of its |t_i|) and n_j terms that can be
nonzero. Each term is a product t_i = x_i y_i of two exact factors, and alpha
is a real scale in a known interval. Starting from c_0 = 0, the implementation
computes, for each block,

    c_j = fl_C(v_j),

where v_j is computed in the accumulator format A (units u, eta and gamma as
in Lemma 2) from c_(j-1), taken as one more exact term, and the block's terms
scaled by alpha, using Lemma 2's operations, with the scale applied in one of
these ways:

1. to the block's sum: the block's terms are summed in A, the result is
   multiplied by alpha and rounded, and c_(j-1) is added (or both in one fused
   multiply-add);
2. to a factor of each term: x_i (or y_i) is multiplied by alpha and rounded
   to A before the product;
3. not at all, when alpha = 1 exactly.

The value wanted is s = alpha (B_1 + ... + B_m). Every rounding to C before
the last is to nearest.

**Statement.** Let D = n_j + 2, R be Lemma 2's count for n_j + 1 terms plus 1,
and F_j = sum of |x_i| + |y_i| over the block's terms in way 2 (F_j = 0 in
ways 1 and 3). If D u < 1, then

    |v_j - c_(j-1) - alpha B_j| <= gamma(D) (|alpha| M_j + |c_(j-1)|) + (R max(1, |alpha|) + F_j) eta (1 + gamma(D)),

provided this error plus |alpha| M_j + |c_(j-1)| is at most A's largest finite
value, and in way 2 |alpha| F_j is too (so no partial sum and no scaled
factor overflows). So if c_(j-1) lies in an interval X, then v_j lies in
X + alpha B_j widened by this error with |c_(j-1)| <= max |X|, and c_j lies in
Lemma 1's enclosure (format C) of that interval. By induction on j, every c_j
has such an enclosure; the interval of the last block not skipped (below),
before its rounding, goes to Lemma 3 as the value before the final rounding.

*Proof.* Way 2: a scaled factor is fl(alpha x_i) = alpha x_i (1 + d) + h with
|d| <= u and |h| <= eta, so the term the implementation forms is
alpha t_i (1 + d) + h y_i (or h x_i). Lemma 2 for the n_j + 1 terms (these and
c_(j-1)) unrolls v_j as in its proof: each term's path has at most n_j + 1
roundings, so alpha t_i has at most n_j + 2 factors (1 + d) and
|alpha t_i (prod (1 + d) - 1)| <= gamma(D) |alpha t_i|; c_(j-1) has at most
n_j + 1 <= D; the h y_i are multiplied by at most n_j + 1 factors, so they add
at most eta (|x_i| + |y_i|) (1 + gamma(D)) each, F_j eta (1 + gamma(D)) in all;
and Lemma 2's own absolute parts add at most its count times
eta (1 + gamma(D)).

Way 1: the block's sum w is Lemma 2's computation of its n_j terms, so
w = sum_i t_i prod_path(i) (1 + d) + sum_k h_k prod_after(k) (1 + d), with at
most n_j roundings on each path and at most Lemma 2's count for n_j terms of
absolute parts. Then fl(alpha w) multiplies everything by alpha (1 + d) and
adds an h; c_(j-1) may be rounded to A on its own (one more h, where it is not
a value of A); and the addition multiplies by one more (1 + d) and adds an h
that is zero without flushing (an addition of two numbers of A). So
alpha t_i's path has at most n_j + 2 roundings and c_(j-1)'s at most 2, and
the absolute parts are those of w, multiplied by |alpha|, plus at most three
more (two without flushing). Lemma 2's count is n for n terms (2n - 1 with
flushing), so that is at most n_j + 2 (2 n_j + 2 with flushing) = R, each part
at most max(1, |alpha|) eta (1 + gamma(D)). (With n_j = 0, w = 0 and its
scaling is exact, so at most two, and R = 2.) A fused multiply-add rounds once
instead of twice, which these counts cover.

Way 3 is way 2 with exact scaled factors (h = 0, d = 0), so F_j = 0.

Each case gives the bound by the triangle inequality, as in Lemma 2. The
partial sums are bounded by |alpha| M_j + |c_(j-1)| plus the error, by the same
unrolling, and in way 2 each scaled factor by |alpha| F_j, so the proviso
rules out overflow. Then c_j = fl_C(v_j) lies in Lemma 1's enclosure of the
interval containing v_j, which gives no bound where C could overflow. []

**Empty blocks.** A block with no term that can be nonzero (n_j = 0) leaves
c unchanged when every value of C is a value of A: every product is an exact
zero, every addition to c_(j-1) is then exact, and c_(j-1) is already a value
of C. Such a block is skipped, as is a block the kernel does not compute at
all; after the last block not skipped, the output is that block's rounding. Where C is not contained in A, the block is taken like any other: its
enclosure contains c_(j-1) as well.

The backward kernel applies it (`csrc/attention_grad_tol.c`, `carry_add`). It
evaluates the error with Lemma 2's terms of the any-order method at n_j + 2
terms, whose depth n_j + 2 and count (n_j + 2, or 2 n_j + 3 with flushing) are
at least D and R, and the rounding to C with Lemma 1.

## Lemma T: sums by tensor-core steps

A tensor core (a matrix unit that adds a block of products in one operation)
does not round each addition to nearest. It adds the block and the
accumulator at once, after aligning them to the largest exponent and
truncating the bits that fall off. This lemma bounds sums computed that way.

**The step.** A step has parameters N (products per step), f (fraction bits
kept in the alignment) and e_f (the floor of the alignment exponent). Its
inputs are values of a format I (float16, bfloat16, or float32 values that
are tf32 values), with smallest normal exponent emin_I, and its accumulator
is float32 (p = 24, emin = -126). For a value x of a format, e(x) is the
exponent of its encoding: floor(log2 |x|) for a normal value, the format's
emin for a subnormal one. So 2**e(x) <= max(|x|, 2**emin).

A step takes the accumulator c, a float32 value, and m <= N products
t_i = x_i y_i of inputs:

1. E is the largest of e_f, e(c) (if c != 0) and e(x_i) + e(y_i) (for each
   t_i != 0).
2. c and each t_i are truncated to a multiple of 2**(E - f).
3. The truncated values are added exactly.
4. The sum is truncated to float32, to infinity from 2**128 on.

This is the model of Khattak and Mikaitis ("Accurate Models of NVIDIA Tensor
Cores", arXiv 2512.07004), whose parameters are measured per GPU and input
format. The bound uses only that the truncations in steps 2 and 4 err by less
than one unit of their grids, in either direction, and that step 3 is exact.

**One step.** Let v = c + sum t_i, mu = |c| + sum |t_i|, and sigma >= 0 with

    2**(e(x_i) + e(y_i)) <= |t_i| + sigma

for every t_i of the step. sigma = 0 suffices when no input is subnormal.
Otherwise 2**e(x) <= |x| + 2**emin_I gives sigma = 2**emin_I Y + 2**emin_I X
+ 2**(2 emin_I), where:
- the term 2**emin_I Y counts only where some x may be subnormal, with Y at
  least every |y|;
- the term 2**emin_I X likewise for y, with X at least every |x|;
- the term 2**(2 emin_I) counts only where both may be.

With rho = 2**-f (1 + 2**-23) and tau = 2**-23, if the step's output s is
finite, then

    |s - v| <= ((m + 1) rho + tau) mu + h,
    h = (N + 1) rho (sigma + 2**e_f + 2**-126) + 2**-149.

If f >= 23 and e_f - f <= -149, a step whose products are all zero leaves c
unchanged.

*Proof.* 2**e(c) <= |c| + 2**-126 for c != 0, so the largest of the step's
2**e values is at most mu + sigma + 2**-126, and 2**E <= mu + sigma + 2**-126
+ 2**e_f. At most m + 1 values are nonzero, and each truncation in step 2
moves its value by less than 2**(E - f). So the exact sum S of step 3 has

    |S - v| < A = (m + 1) 2**(E - f) <= (m + 1) 2**-f (mu + sigma + 2**e_f + 2**-126).

Step 4 moves S by less than one float32 ulp of S, which is at most
2**-23 |S| + 2**-149, and |S| <= mu + A. Adding the two:

    |s - v| <= A (1 + 2**-23) + 2**-23 mu + 2**-149,

which is the bound, since m + 1 <= N + 1 in its absolute part.

With all products zero, E = max(e_f, e(c)). For E = e(c), c is a multiple of
2**(e(c) - 23), so of 2**(E - f) when f >= 23. For E = e_f > e(c), c is a
multiple of 2**-149, so of 2**(E - f) when e_f - f <= -149. Either way steps
2 and 4 leave c unchanged. []

**Tensor-core kernels.** An implementation computes each output's sum of K
products as follows, with g the caller's `split`:
- The products are split into s >= 1 pieces of at least one product each,
  and every piece but one holds a multiple of g products. CUTLASS, for
  example, splits K on multiples of 128 / (element bits): 8 for 16-bit
  inputs (`params_universal_base.h`).
- Each piece of K_p products is summed by ceil(K_p / N) steps, each step's
  output the next one's c: every step but the piece's last takes N
  products, as a tensor-core instruction takes a fixed number of them (a
  kernel's zero padding counts among them; a zero product changes no step).
  The first c is 0, or the float32 result of another piece (a continuation,
  as a kernel that reloads a partial sum into its accumulator does). A
  kernel whose steps take fewer products is outside this model: 64 products
  in 64 steps of one can exceed the bound below for N = 16.
- A piece result that is not continued is optionally rounded to nearest in a
  format R, the reduction format, as split-K reductions in a lower precision
  do.
- These results are added in float32, each addition rounded to nearest, in
  any order. These are split-K and stream-K reductions, and atomic
  additions.

Let r = ceil(K / N) where g is a multiple of N, else ceil(K / N) +
ceil(K / g) - 1. Let r_all = ceil(K / N) + ceil(K / g) - 1, and M = sum |t_i|,
with sigma for all the products. If the computed sum s' is finite,

    |s' - s| <= G M + H,
    G = (1 + rho)**(K + r) (1 + tau)**r (1 + u_R) - 1,
    H = (G + 1) (r_all h + s eta_R),

where u_R = 2**-p_R and eta_R = 2**(emin_R - p_R) for R (both 0 without a
reduction format).

*Proof.* The operations form a tree. Its leaves are the products; its nodes
are the steps (a step's children are its products and its c), the
roundings to R, and the float32 additions. Write E_node for a node's
computed value minus the exact sum of its leaves, and mass_node for the sum
of |t| over its leaves. Each node's error is at most u_node times its
computed inputs' magnitudes plus h_node, where:
- a step of m products has u_node = (m + 1) rho + tau and h_node = h;
- a rounding to R has u_R and eta_R (Lemma 1);
- a float32 addition has 2**-24 <= tau and no absolute part, since a sum
  of two float32 values below 2**-126 is exact.

The computed inputs' magnitudes are at most mass_node + sum E_child, so

    E_node <= (1 + u_node) sum E_child + u_node mass_node + h_node.

Unrolled to the leaves, which are exact, each leaf's |t| is multiplied by
prod (1 + u_node) - 1 over the nodes on its path, and each h_node by
prod (1 + u) over the nodes above it. For a step,
1 + (m + 1) rho + tau <= (1 + rho)**(m + 1) (1 + tau).

A leaf's path holds at most one rounding to R, some a additions, and the
steps of the pieces continued into one another that hold the leaf, from
the leaf's own step on.
- Their products are distinct, so the steps' m add up to at most K, and
  their (m + 1) to at most K plus the number of steps.
- Each addition's 1 + 2**-24 is at most 1 + tau.

So the factor is at most (1 + rho)**(K + q) (1 + tau)**q (1 + u_R), where
q is the path's steps plus its additions. It remains to show q <= r.
- The path's steps are at most the sum of ceil(K_p / N) over the c pieces
  it runs through (each piece's steps are full but its last). Its additions
  are at most s - c, one per other piece.
- Where g is a multiple of N, every piece but one holds a multiple of N
  products. So the ceil(K_p / N) of all s pieces add up to ceil(K / N).
  Each other piece holds at least one step, so q <= ceil(K / N) - (s - c)
  + (s - c) = ceil(K / N) = r.
- Otherwise each piece adds at most one partial step: the steps over the
  path's pieces are at most ceil(K / N) + c - 1. Since s <= ceil(K / g),
  q <= ceil(K / N) + s - 1 <= r.

There are at most r_all steps (ceil(K / N) + s - 1 by the same count) and s
roundings to R in all, each multiplied by at most G + 1. That gives H.

In addition, multiplication and rounding, inf and NaN never become finite
again, and a step with an infinite c or product gives inf or NaN. So when s'
is finite, no operation overflowed, and every operation obeyed its bound.
[]

**Overflow.** Each computed intermediate value lies within G M + H of the
exact sum of its leaves. That sum lies in [-Neg, Pos], where Pos and Neg are
the totals of the positive and the negative terms. A rounding can overflow
to +inf only where Pos + G M + H reaches its threshold: 2**128 for a step,
and Lemma 1's threshold to nearest for a float32 addition (below 2**128) or
a rounding to R. The same holds for -inf with Neg. A NaN can come from
adding infinities of both signs, so only where both can occur. These are
the flags. In a format without infinity, each is NaN.

**gemm.** For D = alpha (A @ B) + beta C, add these to the model:
- alpha, a float32 value, is applied once on every product's path, by a
  multiplication rounded to nearest in float32: to a piece's result, a
  partial sum, or the sum.
- beta c, rounded to nearest in float32, is added by a float32 addition
  rounded to nearest, after alpha's multiplication on that path (or fused
  with it, one rounding fewer).

Measure every value in output units: an error below alpha's multiplication
is multiplied by |alpha|. The tree gains a leaf beta c, whose path has two
nodes (its rounding and its join). Each product's path gains at most two
float32 roundings: alpha's multiplication and beta c's join. With
M' = |alpha| M + |beta c|,

    |d' - d| <= G' M' + H',
    G' = (1 + rho)**(K + r) (1 + tau)**r (1 + 2**-24)**2 (1 + u_R) - 1,
    H' = (G' + 1) (max(1, |alpha|) (r_all h + s eta_R) + 2 * 2**-150),

where 2 * 2**-150 bounds the absolute parts of alpha's multiplication and
beta c's rounding. Each multiplication by alpha and each rounding of beta c
that is exact (alpha = 1 or -1; beta c a float32 value) only loosens this
bound.

The overflow flags come from two stages, each in its own units. The
products' stage (steps, float32 additions, roundings to R) is the sum above
before alpha: its flags are as above, with G M + H of that sum (without
max(1, |alpha|)) and Pos and Neg of the terms t_i. alpha's multiplication
keeps an infinity, with its sign flipped when alpha < 0, and adding the
finite beta c keeps it too, so those flags pass to the output. The
epilogue's float32 roundings (alpha's multiplication, beta c's rounding and
its join) can overflow only where the totals Pos and Neg of the terms
alpha t_i and beta c, plus G' M' + H', reach float32's threshold to nearest.
NaN where both infinities can occur; in a format without infinity, each is
NaN. (Checking the products' stage in output units would miss an overflow
that a small |alpha| scales back into range.)

This is `ops/_mma.py`'s `mma_terms` and `MMAStep` in `accumulation.py`, used by
`matmul_mma`, `gemm_mma` and the attention method `mma`.

## Lemma N: transforms by passes of butterflies

A fast Fourier transform computes y_k = sum_j omega_jk x_j (|omega_jk| = 1,
x_0 .. x_(n-1) complex) in m passes, for n = f_1 f_2 ... f_m. Before each
pass the data are values z_v, each an exact partial transform
z_v = sum over j in C_v of c_vj x_j over a class C_v of the inputs, with
|c_vj| = 1. A pass of radix f takes groups of f values z_0 .. z_(f-1) whose
classes are disjoint, multiplies each by a twiddle tau_q (|tau_q| = 1), and
applies the f-point butterfly Y_l = sum_q b_lq tau_q z_q (|b_lq| = 1), which
is again an exact partial transform, over the union of the classes. Every
Cooley-Tukey ordering has this form, with twiddles in at most m - 1 passes;
after the last pass each value is an output, over all n inputs, and it is
multiplied by a scale fct (1, 1/n or 1/sqrt(n)). Write m_v for the sum of
|x_j| over C_v, so |z_v| <= m_v, and M = sum_j |x_j|.

**The model.** Each rounding to the compute format F rounds both parts of a
complex value v, which gives fl(v) = v (1 + d) + h with complex |d| <= u and
|h| <= sqrt(2) eta (Lemma 2's u and eta; with flushing eta = 2**emin):

- **Butterflies.** A radix-f butterfly computes each output Y_l from its
  inputs t_q by additions, subtractions, exact rotations by +-1 and +-i, and
  products by real constants held within u of their values. Unrolled as in
  Lemma 2, Y'_l = sum_q sum over paths P from q to l of
  w_P t'_q prod over P of (1 + d_i), plus the h terms, where sum_P w_P = b_lq.
  Its rounding error is at most the largest, over (q, l), of
  sum_P |w_P| ((1 + u)**r(P) (1 + u)**c(P) - 1) times |t'_q|, r(P) and c(P)
  the roundings and constants on P, and that sum is at most

      phi_f = mass_f ((1 + u)**(D_f + C_f) - 1),

  with mass_f the largest sum of |w_P| for one (q, l) (at least 1) and D_f
  and C_f the most roundings and constants on a path. The h terms of at most
  4f roundings reach each output, each through constants of modulus at most
  1 and at most D_f later roundings, so they add at most
  4 sqrt(2) f (1 + u)**D_f eta <= 4 sqrt(2) f (1 + phi_f) eta.
- **Twiddles.** A twiddle is held as tau' with |tau' - tau| <= eta_tw, and its
  product with a value is fl(tau' t) = tau' t (1 + d) + h with |d| <= mu and
  |h| <= 3 sqrt(2) eta: each part is at most two products and a sum,
  fused or not, so mu = (1 + u)**3 - 1 covers it (Higham, Accuracy and
  Stability of Numerical Algorithms, 2nd ed., Lemma 3.5, gives
  sqrt(2) gamma_2).
- **Scale.** fct is held as fct' with |fct' - fct| <= e_fct |fct|, and its
  product is rounded once: S = (1 + u)(1 + e_fct), or S = 1 when fct = 1.

**Claim.** The computed outputs obey

    |y'_k - y_k| <= |fct| ((K S - 1) M + 23 n K S eta),
    K = prod_s (1 + phi_(f_s)) ((1 + mu)(1 + eta_tw))**(m - 1),

and every value the computation holds is at most K M + 23 n K eta in
modulus (before the scale).

*Proof.* By induction over the passes, every computed value z'_v obeys
|z'_v - z_v| <= g m_v + A, with g and A the same for all values of a pass:
g = A = 0 for the inputs. Let T = (1 + mu)(1 + eta_tw), or T = 1 in a pass
without twiddles. A twiddled value t'_q = fl(tau' z'_q) obeys

    |t'_q - tau z_q| <= |fl(tau' z'_q) - tau' z'_q| + |tau' - tau| |z'_q| + |z'_q - z_q|
                     <= (T - 1) |z'_q| + g m_q + A + 3 sqrt(2) eta
                     <= (T (1 + g) - 1) m_q + T A + 3 sqrt(2) eta,

since |tau'| <= 1 + eta_tw and |z'_q| <= (1 + g) m_q + A. Let B be the exact
butterfly. Its entries have modulus 1, so
|B(t')_l - B(tau z)_l| <= sum_q |t'_q - tau z_q|, and B(tau z)_l = Y_l. The
butterfly's roundings add at most phi_f sum_q |t'_q| + 4 sqrt(2) f (1 + phi_f) eta.
With |t'_q| <= T (1 + g) m_q + T A + 3 sqrt(2) eta and sum_q m_q = m_l (the
classes are disjoint):

    |Y'_l - Y_l| <= ((1 + phi_f) T (1 + g) - 1) m_l + (1 + phi_f) f (T A + 3 sqrt(2) eta) + 4 sqrt(2) f (1 + phi_f) eta.

So 1 + g grows by (1 + phi_f) T per pass and ends at most K, and A grows by
(1 + phi_f) T f plus at most 7 sqrt(2) (1 + phi_f) f eta. Summing the latter
over the passes, a pass s term is multiplied by the later passes'
(1 + phi) T f, so A <= 7 sqrt(2) K eta sum_s f_s ... f_m, and
sum_s f_s ... f_m = n (1 + 1/f_1 + 1/(f_1 f_2) + ...) <= 2n. So every value
is within (K - 1) m_v + 14 sqrt(2) n K eta of its exact value, and at most
K m_v + 14 sqrt(2) n K eta in modulus. The scale: with Y' the last pass's
value, |fl(fct' Y') - fct Y| <= |fct| ((S - 1) |Y'| + |Y' - Y|) + sqrt(2) eta,
and |Y'| <= K M + 14 sqrt(2) n K eta. Since |fct| n >= 1 for the three scales,
sqrt(2) eta <= 2 sqrt(2) n |fct| eta, and 14 sqrt(2) + 2 sqrt(2) < 23. []

The order of the passes does not change the bound: K is a product. Where
the scale comes changes only the absolute part: the claim's |fct| 23 n K S eta
takes the scale after the last pass, as the model does; a scale anywhere else
is bounded under Several axes, below. A pass whose twiddles are all 1 takes
T = 1, which only lowers K.

**Inputs not exactly known.** If each input may lie anywhere within r_j of
x_j (a radius per part, so at most r_j = r_re + r_im in modulus), the
computed outputs from the stored inputs are within the claim's bound for
M' = M + R of the exact transform of the stored inputs, which lies within
|fct| R of y_k, R = sum_j r_j: so |y'_k - y_k| <= |fct| (K S (M + R) - M +
23 n K S eta). With flushing, an input below its read threshold (Flush to
zero between formats, R1) may be read as zero: such an input part counts its
magnitude in r_j.

**Packed real forms.** For even n = 2N and a real input x, an implementation
may pack z_j = x_(2j) + i x_(2j+1) (exactly), transform z at length N in the
form above without a scale, and recombine. With Z the exact transform of z
and w = e(sigma / n) the transform's root of unity (sigma = -1 forward, +1
inverse), the outputs k = 0 .. N are

    X_k = alpha_k Z_k + beta_k conj(Z_(N-k)),   alpha_k = (1 - i w**k) / 2,   beta_k = (1 + i w**k) / 2

(indices mod N), since Z_k = E_k + i O_k with E and O the transforms of the
even and the odd inputs, real sequences, so conj(Z_(N-k)) = E_k - i O_k, and
X_k = E_k + w**k O_k. The other outputs are their conjugates, exactly.
|alpha_k| and |beta_k| are |cos| and |sin| of one angle, so
|alpha_k| + |beta_k| <= sqrt(2). Let r = (1 + u)**2 T - 1, T = (1 + mu)(1 +
eta_tw). The recombination's model is

    X'_k = c_1 Z'_k + c_2 conj(Z'_(N-k)) + h,   |c_1 - alpha_k| + |c_2 - beta_k| <= sqrt(2) r,   |h| <= 10 eta,

which covers both ways to compute it:

- the sum A and the difference B of Z'_k and conj(Z'_(N-k)) (one rounding
  each), B's product by the twiddle -i w**k / 2 (mu, and eta_tw on the
  twiddle), A halved (exact but for subnormal results), and their sum (one
  rounding). Writing each rounded value as the exact value times a complex
  factor, c_1 - alpha_k = (rho_A - 1)/2 + tau (rho_B - 1) and c_2 - beta_k =
  (rho_A - 1)/2 - tau (rho_B - 1), with |tau| = 1/2, |rho_A - 1| <=
  (1 + u)**2 - 1, and |rho_B - 1| <= r. So |c_1 - alpha_k| + |c_2 - beta_k|
  <= (1 + u)**2 - 1 + r <= sqrt(2) r, since r >= 5u gives (1 + u)**2 - 1 <=
  (sqrt(2) - 1) r. The h terms (Lemma N's model: sqrt(2) eta per rounding,
  3 sqrt(2) eta per twiddle product, through factors at most 1 + u) add at
  most (1/2 + 1 + 1/2 (1 + mu)(1 + eta_tw) + 3)(1 + u) sqrt(2) eta +
  sqrt(2) eta <= 8.5 eta;
- the products of Z'_k and conj(Z'_(N-k)) by alpha_k and beta_k, each held
  within eta_tw (mu each), and their sum: c_1 - alpha_k = alpha_k ((1 +
  eps)(1 + d)(1 + d') - 1) with |eps| <= eta_tw, |d| <= mu, and |d'| <= u, and
  the same for c_2, so the sum is at most sqrt(2) (T (1 + u) - 1) <=
  sqrt(2) r; h <= (6 (1 + u) + 1) sqrt(2) eta <= 10 eta.

*Claim.* The packed form obeys Lemma N's claim with

    K_pack = 1 + sqrt(2) ((1 + r) K(N) - 1)

in place of K, K(N) the length-N transform's K, and every value it holds is
at most K_h M + 23 n K_h eta in modulus (before the scale), K_h =
2 (1 + u) K(N).

*Proof.* |Z_k| <= sum_j |z_j| <= M, and by Lemma N's proof |Z'_k - Z_k| <=
(K(N) - 1) M + a with a = 14 sqrt(2) N K(N) eta. Then

    X'_k - X_k = (c_1 - alpha_k) Z_k + (c_2 - beta_k) conj(Z_(N-k)) + c_1 (Z'_k - Z_k) + c_2 conj(Z'_(N-k) - Z_(N-k)) + h,

and |c_1| + |c_2| <= sqrt(2) (1 + r), so

    |X'_k - X_k| <= sqrt(2) r M + sqrt(2) (1 + r) ((K(N) - 1) M + a) + 10 eta = (K_pack - 1) M + b,

b = sqrt(2) (1 + r) a + 10 eta = 14 n (1 + r) K(N) eta + 10 eta. The scale,
as in Lemma N's proof: |fl(fct' X') - fct X| <= |fct| ((K_pack S - 1) M +
S b) + sqrt(2) eta. With K_pack >= sqrt(2) (1 + r) K(N) - (sqrt(2) - 1),
S >= 1, (1 + r) K(N) >= 1, and |fct| n >= 1,

    23 n K_pack S eta - S b - sqrt(2) eta / |fct| >= ((23 sqrt(2) - 14) n - 23 (sqrt(2) - 1) n - 10 - sqrt(2) n) eta >= (7.5 n - 10) eta > 0

for n >= 2, so the claim's absolute term covers b and the scale's rounding.
The values held: A' and B' are at most (1 + u) (|Z'_k| + |Z'_(N-k)|) +
sqrt(2) eta <= 2 (1 + u) (K(N) M + a) + sqrt(2) eta, and the twiddle's product
and X' are smaller; 2 (1 + u) a + sqrt(2) eta <= 23 n K_h eta. []

An input radius enters as in Lemma N (M + R for M).

*The real-output form.* For y_j = Re(sum_k W_k e(sigma j k / n)) with W the
weighted half spectrum X_0 .. X_N (irfft and hfft), an implementation may
pre-process

    Z_k = a_k X_k + b_k conj(X_(N-k)),   a_k = 1 + i e(sigma k / n),   b_k = 1 - i e(sigma k / n),   k < N,

with X_0 and X_N taken by their real parts (a Hermitian input has them so;
using their imaginary parts this way would compute another function), transform
Z at length N in Lemma N's form without a scale, and unpack y_(2j) +
i y_(2j+1) = z_j exactly: y_(2j) + i y_(2j+1) = sum_(k<N) Z_k e(sigma j k / N),
since y_(2j) and y_(2j+1) take W's Hermitian completion at k and k + N, whose
sum and difference (times e(sigma k / n)) give Z_k. With M_W = |X_0| + |X_N| +
2 sum_(0<k<N) |X_k| (at most the sum over W's parts' moduli), the claim's form
holds against M_W with

    K_pack_c2r = 1 + sqrt(2) (K(N) - 1) + 2 r K(N),

and every value held is at most K_h M_W + 23 n K_h eta, K_h = 2 (1 + u) K(N).

*Proof.* |a_k| + |b_(N-k)| = |1 + i v| + |1 - i v| <= 2 sqrt(2) for v =
e(sigma k / n) (b_(N-k) = 1 + i conj(v)), and X_0 and X_N enter Z_0 with
moduli |1 + i| = |1 - i| = sqrt(2), so sum_k |Z_k| <= sqrt(2) M_W. The
pre-processing, as for the real input (sum A and difference B of X_k and
conj(X_(N-k)), B's product by i e(sigma k / n), their sum; or the two
products and a sum), gives |Z'_k - Z_k| <= r (|A_k| + |B_k|) + h_k with
|h_k| <= (5 (1 + u) + 1) sqrt(2) eta <= 10 eta (the twiddle has modulus 1,
and nothing is halved), and sum_k (|A_k| + |B_k|) <= 2 M_W, each X_m (0 < m < N)
entering A_m, B_m, A_(N-m), and B_(N-m) once and X_0 and X_N entering A_0 and
B_0. So the transform's inputs lie within radii summing to 2 r M_W + 10 N eta
of Z, whose mass is at most sqrt(2) M_W, and Lemma N (inputs not exactly
known) gives |z'_j - z_j| <= (K(N) - 1) sqrt(2) M_W + K(N) (2 r M_W +
10 N eta) + 14 sqrt(2) N K(N) eta. Each y'_m is a part of z'_j, so
|y'_m - y_m| <= (K_pack_c2r - 1) M_W + 15 n K(N) eta. The scale and the
absolute term as for the real input: K_pack_c2r >= sqrt(2) K(N) - (sqrt(2) -
1), so 23 n K_pack_c2r S eta exceeds S 15 n K(N) eta + sqrt(2) n eta for
n >= 2 (by at least 6.6 n eta). The held values: the transform's are at most K(N) (sqrt(2) + 2 r)
M_W plus its absolute part, within K_h M_W + 23 n K_h eta; A, B, and Z' are
smaller. []

**Several axes.** An N-D transform y_k = s sum_j x_j e(sigma sum_a j_a k_a /
n_a) over axes a = 1 .. d of sizes n_a (V = n_1 ... n_d) is computed axis by
axis: each axis's transform runs on its lines, every line by one of the
one-axis forms above (passes; and for a real input or real outputs, the real
passes or the packed forms) without a scale, and the scale fct, the product
of at most d stage factors fct_t, each |fct_t| <= 1, is applied in at most d
stages, each between two axes or after the last. Each stage holds its factor
within e_fct and rounds its product once: S_t = (1 + u)(1 + e_fct), and S =
S_1 ... S_t.

*Claim.* With K_a the one-axis factor of axis a's form and K = K_1 ... K_d,

    |y'_k - y_k| <= |s| (K S - 1) M + (46 + 2d) V K S eta,

and every value held is at most K_h M + (46 + 2d) V K_h eta in modulus, K_h
the product of the axes' factors with a packed axis's K_h in place of its
K_a. With inputs within radii summing to R, M + R takes M's place in K's
terms, as in Lemma N.

*Proof.* Each one-axis form obeys Lemma N's claim with fct = 1 and its own
factor: with exact inputs, |Y' - Y| <= (K_a - 1) m + 23 n_a K_a eta for each
line of mass m, and with inputs within radii summing to r, (K_a (m + r) - m) +
23 n_a K_a eta (inputs not exactly known). Every value after the axes done so
far is an exact partial transform over a class of the inputs (the lines
through it), with unit-modulus coefficients, and an axis's lines combine
disjoint classes. So if every value before axis a is within g m_v + A of its
exact value, every value after it is within (K_a (1 + g) - 1) m_v + K_a n_a A
+ 23 n_a K_a eta: 1 + g grows by K_a, and A by K_a n_a plus 23 n_a K_a eta. A
stage multiplies by fct_t' within (S_t - 1) of fct_t and adds at most
sqrt(2) eta: in units of the scaled values, 1 + g grows by S_t and A by
|fct_t| S_t <= S_t, plus sqrt(2) eta. Summing, a term added before axis a is
multiplied by at most K_a n_a ... K_d n_d S, so A ends at most

    23 K S eta sum_a n_a ... n_d + sqrt(2) eta d K V S <= (46 + 1.5 d) V K S eta,

as an axis of length 1 has no passes and leaves its values exact, so it adds
no term, and over the other axes sum_a n_a ... n_d <= 2V: in the order they
run, the t-th of them has n_a ... n_d <= V / 2**(t - 1). 1 + g ends at most
K S against the scaled mass |s| M. The values held are those of the one-axis
forms, at most K_a times their inputs' bound, so at most K M plus the
absolute part before the stages' scaling (|fct_t| <= 1). []

With one axis and the scale after it this is looser than the claim above
(no |s| on the absolute part), which is why one axis keeps the claim's form.

**Other passes.** The proof uses two facts about a pass of radix f: the
exact pass applies the butterfly (entries of modulus 1) to the twiddled
values, and the pass's own roundings move each output from the butterfly of
its computed inputs t' by at most phi_f sum_q |t'_q| plus an absolute part.
So the claim holds for a pass computed any other way (a Bluestein pass,
`fft.md`, Algorithms) whose own roundings move each output by at most
phi_s sum_q |t'_q| + a_s: K takes phi_s in its product, and the absolute
part 14 sqrt(2) n K eta becomes

    A_end = K eta sum_s c_s f_s f_(s+1) ... f_m,   c_s = 3 sqrt(2) + a_s / ((1 + phi_s) f_s eta),

the passes s = 1 .. m in the order they run (`fft.md`, Algorithms, The bound,
takes the order that makes the sum largest), so |y'_k - y_k| <= |fct|
((K S - 1) M + S A_end) + sqrt(2) eta. A
butterfly's c_s is 7 sqrt(2) (a_s = 4 sqrt(2) f (1 + phi_f) eta), and
sum_s f_s ... f_m <= 2n gives Lemma N's term back.

*Proof.* In the induction, pass s adds (1 + phi_s) f_s 3 sqrt(2) eta (the
twiddles' h through the butterfly and the pass's own roundings) and a_s to
A, and the later passes multiply it by prod_(r > s) (1 + phi_r) T f_r, at
most K / (1 + phi_s) times f_(s+1) ... f_m: K holds every (1 + phi_r) and
m - 1 >= m - s factors T. []

A pass may also fold its outputs' twiddles into its last product: a value v
times one constant fl(c' tau') formed from c' and tau', each held within
eta_tw of c and tau (|c| = |tau| = 1), and rounded once. That product is
v c tau times at most (1 + eta_tw)**2 (1 + mu)**2 = T**2 in factors, with
two h terms at most, as the two products v c' and then tau' would give, so
the pass's bound with its last product followed by the next pass's twiddle
product covers it.

**Masses in the 2-norm.** Let nu_v = (|C_v| sum over j in C_v of
|x_j|**2)**(1/2), so |z_v| <= m_v <= nu_v (Cauchy-Schwarz), and nu = nu of
all n inputs = sqrt(n) ||x||_2. In every Cooley-Tukey ordering the classes a
pass combines have equal sizes, so for a group z_0 .. z_(f-1) giving Y_l,
sum_q nu_q <= nu_l (Cauchy-Schwarz) and (f sum_q nu_q**2)**(1/2) = nu_l.

*Claim.* If each pass s moves each output from the butterfly of its computed
inputs by at most phi_s sum_q |t'_q| + a_s, or by at most
phi_s sqrt(f_s) (sum_q |t'_q|**2)**(1/2) + a_s (the 2-norm form), then

    |y'_k - y_k| <= |fct| ((K S - 1) nu + S A_end) + sqrt(2) eta,

K = prod_s (1 + phi_s) T**(m - 1) and A_end as in Other passes.

*Proof.* Lemma N's induction with nu_v for m_v: let |z'_v - z_v| <= g nu_v +
A. The twiddled values obey |t'_q - tau z_q| <= (T (1 + g) - 1) nu_q + T A +
3 sqrt(2) eta as before, since |z'_q| <= (1 + g) nu_q + A. The exact
butterfly moves these errors by at most their sum, at most (T (1 + g) - 1)
nu_l + f (T A + 3 sqrt(2) eta). The pass's own roundings: sum_q |t'_q| <=
T (1 + g) sum_q nu_q + f (T A + 3 sqrt(2) eta), and sqrt(f) (sum_q
|t'_q|**2)**(1/2) <= T (1 + g) (f sum_q nu_q**2)**(1/2) + f (T A +
3 sqrt(2) eta) (Minkowski), each at most T (1 + g) nu_l + f (T A +
3 sqrt(2) eta). So |Y'_l - Y_l| <= ((1 + phi_s) T (1 + g) - 1) nu_l +
(1 + phi_s) f (T A + 3 sqrt(2) eta) + a_s: Lemma N's step with nu for m.
The scale as in Lemma N's proof, with |Y_k| <= M <= nu. []

A butterfly's phi_f serves in both forms. The first form holds in both
claims (against M, and against nu); the 2-norm form only against nu. As M <=
nu, a plan of butterflies alone is bounded better by Lemma N's claim.

*Inputs not exactly known.* The stored inputs x~ have nu~ <= nu + sqrt(n)
R_2, R_2 = (sum_j r_j**2)**(1/2), and their transform is within |fct| R of y,
so |y'_k - y_k| <= |fct| ((K S - 1) (nu + sqrt(n) R_2) + R + S A_end) +
sqrt(2) eta.

*Packed real forms.* The real-input form's proof holds with
nu_z = sqrt(N) ||z||_2 = nu / sqrt(2) for M: |Z_k| <= nu_z, and the length-N
transform is within (K(N) - 1) nu_z + a of Z by this claim, so the form obeys
its claim with nu / sqrt(2) for M, K(N) this claim's. The real-output form:
with omega the 2-norm of W's Hermitian completion and nu_W = sqrt(n) omega,
|a_k|**2 + |b_k|**2 = 4 gives ||Z||_2 <= 2 omega (Cauchy-Schwarz, and
sum_(k<N) (|X_k|**2 + |X_(N-k)|**2) = omega**2), so nu_Z <= sqrt(2) nu_W. The
pre-processing's radii r (|A_k| + |B_k|) + h_k have 2-norm at most
2 sqrt(2) r omega + 10 sqrt(N) eta (|A_k| + |B_k| <= 2 (|X_k| + |X_(N-k)|))
and sum at most sqrt(N) times that. So, as inputs not exactly known,
|z'_j - z_j| <= (K(N) - 1) (sqrt(2) + 2 r) nu_W + 2 r nu_W + absolute part =
(K_pack_c2r - 1) nu_W + absolute part, the absolute part as in its proof.

*Several axes.* The induction of Several axes holds with nu for M: a line's
inputs are values over classes of equal size, and their sum of moduli and
sqrt(n_a) times their 2-norm are both at most (1 + g) nu_out + n_a A, nu_out
the nu of the line's outputs' class. So each axis may take its one-axis
factor in either form (against M, or against nu), the smaller. In both
claims an axis whose plan has other passes adds its own absolute part A_a
in place of 23 n_a K_a eta, so the absolute part becomes
S sum_a A_a K_(a+1) n_(a+1) ... K_d n_d + 1.5 d V K S eta (a term added at
axis a is multiplied by at most K_b n_b for each axis b after it, and S),
the axes in the order they run (`fft.md`, Algorithms, The bound, takes the
order that makes the sum largest).

**The error's 2-norm.** For a plan of butterflies, the computed outputs
before the scale are Y' = Y + e + b with

    ||e||_2 <= (K^(2) - 1) ||Y||_2,   |b_k| <= 14 sqrt(2) n K eta,   K^(2) = prod_s (1 + sqrt(f_s) phi_(f_s)) T**(m - 1),

and ||Y||_2 = sqrt(n) ||x||_2.

*Proof.* By induction over the passes, with the computed values z' = z + e +
b, ||e||_2 <= g ||z||_2 over all n values and |b_v| <= A each; each pass
multiplies the exact values' 2-norm by sqrt(f) (a butterfly is sqrt(f)
times a unitary map; the twiddles have modulus 1). The twiddled values:
t' - tau z = tau e + ((tau' - tau) + tau' d) (z + e) + [tau b + ((tau' - tau)
+ tau' d) b + h], with |tau' (1 + d) - tau| <= T - 1: the first part has
2-norm at most (T (1 + g) - 1) ||z||_2, the bracket is at most T A +
3 sqrt(2) eta each. The exact butterfly maps the first part to 2-norm
sqrt(f) times as much, at most (T (1 + g) - 1) ||Y||_2, and the bracket to
at most f (T A + 3 sqrt(2) eta) each. A butterfly's own roundings: its part
from the values tau z + (the first part), phi_f times their sum over the
group, at most phi_f sqrt(f) times their 2-norm over the group, is for the f
outputs of the group at most f phi_f times that 2-norm, so over all groups
at most f phi_f T (1 + g) ||z||_2 = sqrt(f) phi_f T (1 + g) ||Y||_2; its
part from the brackets, and its h terms, are Lemma N's (each output's
rounding error splits into two parts in proportion to its bound's two
parts, the first joining e and the second b). So 1 + g grows by
(1 + sqrt(f) phi_f) T per pass (by 1 + sqrt(f) phi_f where it has no
twiddles), and A as in Lemma N. []

## Lemma 3: the final rounding and the bounds

Let X be an interval that contains the implementation's value just before its
final rounding to the output format O, and let ref be the reference output.
Every output the implementation can produce is the rounding of a value y of
X. Below O's overflow threshold (Lemma 1), fl(y) is finite and lies in X' = X
widened by Lemma 1 for O; past it, fl(y) is what O encodes beyond its largest
finite value M (below), which is M itself when finite. Either way a finite
output is a value of O in [lo', hi'], where lo' is the smallest value of O at
or above X'.lo and hi' the largest at or below X'.hi, each clamped to
[-M, M]. [lo', hi'] is the finite range (`finite_range()`), and for a finite
output

    |output - ref| <= max(hi' - ref, ref - lo'),

which `finish.c`'s `final_bounds` rounds up to float64, from the exact
differences: the tolerance. This is why it is snapped to representable
outputs. The rounding to O is monotone, so every output also lies between
the roundings of X's ends, and each end may instead be widened by Lemma 1's
error at its own binade, taking the lowest (highest) over X as Lemma 1's One
rounding at each end says (`final_bounds_each`): an X that spans many
binades, as an exponential's range or a gradient's over a box, keeps its
lower end so. Where X reaches past the value that rounds to M, an output may be
what O encodes beyond M (`FloatFormat.encode` with the operation's
`overflow`):

- in a format with infinity, an infinity where IEEE 754 overflows (to
  nearest, or rounding outward), and M toward zero or inward;
- in a format without infinity, by default the value of O the rounding
  reaches: M to nearest, toward zero or inward, and NaN rounding outward,
  where O has no value. `overflow="nan"` gives NaN to nearest too (the IEEE
  rule with NaN for the missing infinity), and `"saturate"` gives M always.

With flush to zero, a value y of X with |y| < t(O) may also give a zero of
its sign (Flush to zero between formats, R2): where t(O) is above C's
smallest normal number and X holds such a y, X' is widened to hold 0
(`final_bounds`, from the operation's compute format and its flush), and at
C's own threshold where the final rounding is also a sum's root rounding (The
root's rounding below).

An infinity or NaN sets its flag (`may_be()`), and M joins the range.
Infinities and NaN that reach the final rounding from earlier steps (Lemmas O
and A, Results as inputs, attention's masked keys) map through O the same
way: an infinity gives NaN in a format without one (M with `"saturate"`). The compute format's roundings
(Lemmas O and A, Lemma F's cases, the normal answer, algorithms) keep the IEEE rule with NaN
for the missing infinity, so a finite output still means nothing overflowed
on the way.

Complex outputs get one bound per part: the real and the imaginary part each
have their own X, range and flags, and the tolerance is complex128, its parts
the two bounds.

If the reference is NaN or infinite, there is no distance to bound: the
tolerance is NaN and the reference's own value is a possible output. Where
its exact value is finite (it rounded past M), [lo', hi'] still gives the
finite outputs that can occur, and is empty when every value of X rounds past
M. If no finite enclosure exists, the tolerance is infinite, the range holds
every finite value and every flag is set.

### The root's rounding

A sum's bound (Lemma S, Lemma A, the running sums of `cumulative_sum.md`)
holds the computed sum s', its last rounding included: the root's, the
rounding of the value y that the last addition forms (or, for one term, of
that term). Lemma 3 then rounds s' to O. Where that rounding and the root's
are one, the bound counts it twice.

**Statement.** Let the root round y to the compute format C, let the output
be the rounded root rounded to O with no step between, and let O be C and
`rounding` be to nearest (ties to even or away). Then the outputs are
exactly the values fl_O(y), to nearest with either tie, over the values y
can take, and with flush also a zero of y's sign where |y| < 2**emin of C.
So Lemma 3 applied to an interval Y that holds every y, with its final
rounding taking either tie and R2 at C's smallest normal number, bounds
every output; Y is the sum's bound without the root's rounding (below).

**Proof.** The root rounds y to C to nearest with either tie (The normal
standard, Units: every accumulator rounding may take either). C is O, so
fl_C(y) is a value of O, which a rounding to O to nearest leaves as it is:
the output is fl_O(y) with the root's tie. An implementation that leaves the
root's rounding out rounds y to O directly, with `rounding`'s tie: fl_O(y)
again. With flush, the root may also give a zero of y's sign: where y is
below 2**emin of C (ARM's test of the exact value), or where y rounded to C's
precision is (x86's test), which by monotonicity holds only where |y| <
2**emin as well. And where the root does not flush, the output's R2 acts on
the rounded root, a value of C, at t(O), which is 2**emin of C or below it
(Flush to zero between formats): a zero of its sign again, for a y below
2**emin. So the outputs are the values fl_O(y), either tie, and with flush a
zero of y's sign where |y| < 2**emin of C, every one of them an output of
some correct implementation. Rounding to nearest with a given tie rule is
monotone, so for Y = [lo, hi] every output lies between the lowest of lo's
roundings by the two tie rules and the highest of hi's, and each of these is
an output where y can take Y's end: Lemma 3 takes them as the finite range's
ends, in place of Y widened by Lemma 1, with R2 at 2**emin of C (an end
below it moving to 0), and at an end that reaches O's overflow threshold
either tie's encoding sets its flag (`finish.c`'s `final_bounds_root`). []

**The bounds without the root.** Let D be the most roundings on a term's
path (Lemma S's additions; Lemma 2's D).

- *Lemma S.* With n >= 2 terms the root is an internal node whose exact
  value is s, and y = L' + R' adds its children's computed values. In Lemma
  S's unrolling the root contributes its own r |v_root| + a' and one factor
  (1 + r) to every path; y has neither, and below it every path has at most
  D - 1 additions:

      |y - s| <= Growth(D - 1) ( r (mass + sum over the other internal nodes |v_node|) + n a + moved + (n - 2) a' ).

  The code takes N - 2 |s| in place of N (N = 2 (mass + sum |v_node|), The
  normal bound; the root's |v_node| is |s|), Growth(D - 1), and n - 2
  absolute parts a' (a for exact terms that A need not hold, Lemma U), and
  with exact terms N less 2 mass as there (`sums.c`'s `lemma_s`). With one
  term the only rounding is the term's own, the root: y is the term as it is
  read, and |y - s| <= moved.
- *Lemma A.* With n >= 2 the root is the last merge, and every term's path
  passes through it, so below it each path has at most D - 1 roundings.
  Lemma 2's unrolling over the root's two subtrees gives

      |y - s| <= gamma(D - 1) mass + R eta (1 + gamma(D - 1)) + moved,

  R as Lemma 2 counts it less the root, where it counts the root: with flush,
  where every rounding counts (2n - 2 in place of 2n - 1, so that
  (2 (D - 1) + 1) 2**emin (1 + gamma(D - 1)) holds for D = n, and n - 2 for
  exact terms), and for exact terms that A need not hold, where every merge
  does; without flush R counts only the roundings that take an exact term,
  which the root need not be, and stays. The capped form has Growth(n - 1)
  and n - 2 additions, each moving its value by at most r Theta_A + a'. Lemma O's overflow check and Lemma A's
  sides are unchanged: they bound the rounded root, which is the output.
- *The running sum* (`cumulative_sum.md`, index order). The j-th prefix's
  last addition forms y_j = acc_(j-1) + x'_j, with x'_j the j-th element as C
  reads it, so

      |y_j - S_j| <= E_(j-1) + (half a unit at |x_j| where C does not hold the inputs) + (|x_j| for an element read as zero under flush, R1).

  Its any-order bound is gamma(j - 2) mass_j: D = j - 1 before, now j - 2;
  where C does not hold the inputs D = j before and j - 1 now, as each
  element's own rounding stays. With flush it adds 2**emin (1 + gamma(D))
  for each of the 2 D + 1 roundings it counted at the old D but the root,
  and without it, where C does not hold the inputs, the elements' own
  roundings to a subnormal value as before. The
  running state E_j keeps the root's rounding: the next prefix adds to the
  rounded value.

**Where it applies.** The root's format must be O, the output must round to
nearest, and no step may follow the root. In the product kernel
(`product.c`'s `product_bounds_run`): the default model, normal and any
order, and the named orders and given trees, where the accumulator format is
O and there is no epilogue (gemm's alpha and beta c follow the product's
root), no divisor (a mean's division follows it), and no tensor cores (their
last steps have their own formats). Exact accumulation counts no root
rounding, and the 16-slot algorithm's trees keep theirs. In the running sums (`running.c`), every prefix where
C is O and `rounding` is to nearest. Softmax's and attention's sums are
followed by an exponential or a division, so their bounds keep the root's
rounding.

### A chain's range holds the reference

An operation whose bounds are those of a chain of this library's operations on
a stored intermediate (a backward on the forward's stored result, std's square
root of a variance held in C, a normalization's steps) measures the chain's
range from its own reference, by Lemma 3, and widens that range to hold the
reference: a finite one joins the range, and an infinite or NaN one sets its
flag (`any_of.py`'s `_widest` with `hold`). The
reference is an output a correct implementation gives, one that computes the
exact value and rounds it once, though the chain's formula on a rounded
intermediate need not reach it: for float16 exp(0.021453857421875) with the
gradient 2180, the forward's range is the one value 1.021484375 while the
exact forward value is about 1.0216853, and the chain gives only 2226 where the
reference is 2228. The widening leaves the tolerance as it is, the
reference's distance from itself being 0, and adds no flag but a non-finite
reference's own. A named algorithm's bounds are its own computations' and are
not widened.

The reference is the exact value at the inputs' stored values. Where an
input is an earlier result, a correct implementation's output is the exact
value rounded once at whichever value of its box was stored, and a chain
whose formula reads a stored rounded intermediate (the forward's result)
need not reach those either. A backward g f'(x) whose f' is positive and
monotone (exp, expm1), or even and largest at 0 (tanh, sigmoid), joins them
too: it is linear in g and monotone in x on each side of 0, so over the
boxes of g and x its least and greatest values are at their ends, and at
x = 0 where x's box holds it inside. The rounding is monotone, so each
output lies between the references at those corners, each the exact value
rounded once; where one corner's overflows beside a finite one, the finite
values between reach the format's largest value (A step at the corners of
its inputs' ranges, Past an overflow). An input whose flags name
infinities also takes each of them as a corner, the exact value there
by IEEE 754's rules (with 0 for the other input where its box holds 0
inside), and no reach past the overflow from it, as no value lies between;
one whose flags name NaN gives NaN there, which the chain's bounds flag, and
its finite range the corners above. An input with the flag ANY, or with NaN
as its only value, adds its centre's reference, the operation's own
(`functions.py`'s `_exact_over_boxes`).

### A finite part next to a non-finite input

Any term with a non-finite factor is non-finite (inf * 0 = NaN, inf * x = inf
for x != 0), and a sum with a non-finite term is non-finite. So every term of
a part whose exact value is finite is finite, apart from the terms the
coefficient rule leaves out (`matmul.md`, The reference output). The bounds'
integer quantities read non-finite entries as 0, so a left-out term counts as
an exact 0, and an extra exact 0 only loosens Lemma S's bound. Such a part
gets the interval its quantities give, as an element with finite inputs does.

### Finite outputs and overflow

In addition and multiplication, inf and NaN never become finite again. So an
implementation whose output is finite had no rounding that overflowed, and a
bound that assumes no overflow holds for that output even where another
implementation, or another order, would overflow. The tolerance therefore
bounds the finite outputs, and the flags hold the overflows the standard's own
implementations can produce (Lemmas O and A).

The flags can be wider than needed, never narrower. Where an overflow check
fails, the flags of the sides it fails on come from the error bound, which does
not know which orders the standard allows. For example, the float32 sum of
[M, M, -M] (M the largest finite value) gets the +inf flag, although every
allowed order gives M: the only order that overflows adds M + M first, which
both standards exclude.

### A library value over a positive range

A library value within c units in the last place at precision p (no exponent
limit) of an exact value v that lies in [lo, hi], 0 <= lo, lies in [lo', hi']
with, ulp taken in each end's own binade,

    hi' = hi + c ulp(hi),
    lo' = lo - c ulp(lo), or P (1 - c 2**(1 - p)) if lower, where hi reaches the
          power of two P above lo.

*Proof.* v + c ulp(v) rises with v (ulp is nondecreasing), so its largest
value is at hi. Within a binade, v - c ulp(v) rises with v; at a power of two P
it drops to P - c ulp(P) = P (1 - c 2**(1 - p)), which rises with P while
c <= 2**(p - 1). So over [lo, hi] its lowest value is at lo or at the power of
two above lo, where hi reaches it. []

For c > 2**(p - 1) the drop goes below 0, and c units of the larger end's
binade bound both ends instead. A value rounded to nearest with no exponent
limit from one in [lo, hi], 0 < lo, lies within half a unit of lo's binade below
lo and half a unit of hi's above hi: the rounding is monotone, and moves each
end by at most half a unit of its own binade. Either way the ends are then
narrowed to the values of precision p (Lemma 1). This is `widen_positive_ulps`
and `widen_rounded` (`elementary.c`); a range that holds a power of two keeps
each end's own unit, so a wide range stays as tight as its ends.

A range below 0 is the mirror of one above. A range that holds 0, lo < 0 <
hi, widens each end by c units of its own binade: below 0, v - c ulp(|v|)
falls as v falls, so its lowest value is lo - c ulp(|lo|), and from 0 up it is
at least v (1 - c 2**(1 - p)) >= 0 for c <= 2**(p - 1); the highest value is
the mirror, hi + c ulp(hi). For c > 2**(p - 1) a value above 0 drops below 0 and past lo - c ulp(|lo|) where
hi is in a higher binade (and the mirror), and c units of the larger end's binade bound both ends instead: every
value v of [lo, hi] has ulp(|v|) at most that unit. This is `widen_signed_ulps` (`elementary.c`).

**In a format's range** (`elementary.c`'s `library_end`), ulp_C(v) =
2**(max(top(v), emin) - (p - 1)) is constant below 2**emin, so v - c ulp_C(v)
drops only at the powers of two above 2**emin, and the same argument holds
for every c: the drops P (1 - c 2**(1 - p)) rise with P for c <= 2**(p - 1)
and fall for a larger c, so the lowest value over [lo, hi] is lo's, the
first drop's (the power of two above lo), or the last one's (the largest
power of two at most hi), whichever of those [lo, hi] holds. Below 0, v -
c ulp_C(|v|) rises with v, so for lo <= 0 the negative values' lowest is
lo's, and the values from 0 up are at least -c ulp_C(0) >= lo - c ulp_C(|lo|)
and their drops; the highest of v + c ulp_C(|v|) is the same rule on -hi and
-lo, negated. Each candidate is the value at a point of [lo, hi], so their
least is the lowest itself. With flush, a lowest value that is positive and
below 2**emin is 0: a value or a library value there may be a zero.

### A step at the corners of its inputs' ranges

Let a chain's step take values u_1, ..., u_k, each in a finite range
[a_i, b_i]: an earlier step's value in its finite range (each value stored
is an output of that step), or the method's input, an earlier result, from
the least to the greatest value of its format within its radius of its
midpoint. Let the step be, for every choice the model allows it (each
rounding with either tie, made or left out where the model leaves it out,
each flush) and with its other operands fixed, a monotone function of each
u_i: fl(1 + e), x / s and 1 / s for s > 0, fl(-x), fl(-q / 2), and a
product u_1 u_2 are, each one rounding (a library function's values are not:
their lowest drops at each power of two). Then over the box it takes only
values between its values at the box's corners, each u_i at a_i or b_i,
since moving one input at a time to the end its direction favours never
decreases (or never increases) the value. So the step's range is the hull
of its bounds at the corners, each corner's values exact inputs
(`activation.py`'s `_at_ends`).
Each corner's rounding is then at its own binade, where an interval of the
inputs would take Lemma 1 at its largest magnitude for both ends, and no
value outside the ranges enters, where an input's radius around its midpoint
would add one. The square u u of one input is monotone on each side of 0 and
takes 0 as a further corner where [a, b] holds it. A stored input that a
flush reads as zero (R1) is covered: the function at 0 lies between its
values at the ends where [a, b] holds 0, and otherwise the end nearest 0 is
below the flush threshold too, and its corner is read as zero as well.

An input whose flags name infinities or NaN, and not ANY (a forward that
may overflow, a grad that may be infinite, a square root over a box reaching
below 0), takes its finite range and those special values, and nothing
else: each infinity is one more corner, an exact input, where the
step's value follows IEEE 754 (an infinity times a value above 0, or plus
a finite value, is that infinity). An infinity times 0 is NaN, so
where another input's range holds 0 inside, 0 is a further coordinate of the
corners with that infinity. No value lies between the infinity and the
finite range, so those corners add their outputs and flags and no reach past
the overflow (below). NaN is no corner: every step here gives NaN where an
input is NaN, so a NaN an input's flags name adds NaN to the output's flags,
and the finite range gives the finite corners as before. Where an input has
no finite range its infinities are its only values, and with none of those
either it is NaN alone, and so is the output. With an input that may be
anything (its bounds' flag ANY) the step's own bounds apply instead.

**Past an overflow.** An output between two corners' lies between them in
value, but a corner whose value overflows has no finite output, so the hull
of the corners' finite ranges does not hold the finite values next to it.
Where +inf is among the corners' outputs beside a finite output or -inf,
some point of the box has a value from that finite one up to the format's
largest value L, which rounds to L or below: the finite range reaches L, and
+inf stays among the flags. Likewise -inf beside a finite output or +inf
takes the range down to -L. In a format without infinity an overflow gives
NaN, of either sign, and the range then reaches both -L and L
(`activation.py`'s `_past_overflow`).

Only the corners that can hold an end are evaluated. The square's corner at
0 gives exactly 0. A product q x with q at least 0 is least at (a_q, a_x)
for a_x > 0 and at (b_q, a_x) otherwise, and greatest at (b_q, b_x) for
b_x > 0 and at (a_q, b_x) otherwise. The rounding is monotone, so the other
corners' outputs lie between those two corners' outputs, and an overflow at
another corner overflows at one of the two as well; with the range taken
past an overflow as above, the two give the same bounds as all four. At
exact operands, the compute format the output's and no flush, a product's
outputs are its roundings to nearest with either tie (Lemma F, one term),
found directly (`module.c`'s `product_ends`).

### A step on a value's finite range

A step that takes a chain's value I as an earlier result reads any value
within I's tolerance of its reference, which may reach far past I's finite
range on one side where the reference lies near one end. Every value the
step may read is also within the range, so the step's outputs lie in the
bounds the step gives on an earlier result holding that range (stored near
the range's midpoint, rounded toward the end of larger magnitude, with a
radius reaching both ends, rounded up, so that the end nearer 0 stays where
it is), and in the step's bounds on I itself: in both, so the range is the
larger low end to the smaller high end, and the flags those both give
(`activation.py`'s `_ranged`). Where I has a flag, the step's bounds on I
apply. The step's bounds on the held range are measured from the step's own
reference where their ends and flags do not depend on which reference
measures them: for exp of a value at most 0 both references are finite, and
a finite reference sets only the tolerance (Lemma 3).

### A chain past an infinite intermediate

An earlier result that may be infinite bounds nothing in the operations that
take it (its stored value has no radius), though IEEE rules define a chain past
an infinity: x / inf = 0, exp(-inf) = 0, tanh(inf) = 1. A named method whose
chain passes an intermediate I that can overflow takes its bounds per element by
how I may be infinite, read from I's bounds (`infinite_split`): where I cannot
be infinite, or may be NaN or either infinity, the chain's own (with no bound
in the second case); where it can only be +inf (or only -inf), the chain
written from that infinity by IEEE rules up to its first value that is finite
or NaN (the tanh form's gradient past its square's overflow: 0 times inf),
whose bounds are an operation's on such operands; where it may be finite or
infinite, the hull of those and of the chain on an earlier result holding I's
finite range (the value nearest its midpoint, with a radius reaching both ends,
rounded up). Every
value I may take falls in one of these cases, so the range holds every output
the chain can give (`activation.py`, `_overflowed`).

## The exact output

`exact` stores each element as a midpoint m with a 128-bit significand and a
radius r, and the true value lies in [m - r, m + r] (`exact.py`). Write unit(m)
for one unit in the 128th bit of m.

- An exactly known value that fits in 128 bits is stored with r = 0. A longer one
  is rounded to nearest, so |m - value| <= unit(m) / 2, and r = unit(m) / 2.
- A value known only to lie in a dyadic interval [lo, hi] is stored with m the
  center rounded to 128 bits and r the smallest power-of-two multiple of
  unit(m), from 2**-62 to 1 unit, that is at least max(hi - m, m - lo). So
  [m - r, m + r] contains [lo, hi]. If no allowed radius is large enough, the
  operation refines further.
- An interval that contains zero is stored as "near zero" with
  r = max(|lo|, |hi|) rounded up: the value lies in [-r, r]. A radius below
  2**-LIMIT is raised to 2**-LIMIT, which still contains [lo, hi].
- Stored magnitudes lie between 2**-LIMIT and 2**LIMIT (LIMIT = 2**20). A
  nonzero value, or an interval of one sign, wholly at or above 2**LIMIT in
  magnitude is stored as an infinity with its sign, marked out of range; one
  wholly below 2**-LIMIT as a zero with its sign, marked out of range. Either
  mark states that the value is finite, nonzero, of that sign and beyond that
  bound. An interval that crosses one of these bounds is refined further.
  `FloatFormat` accepts only formats with emax + 1 <= LIMIT and smallest
  subnormal at least 2**(1 - LIMIT), so a value beyond either bound rounds to
  every accepted format by its sign and the rounding direction alone.

The operations' proofs show that the values or intervals they store this way
contain the true value.

### Deciding a rounding by a sign

Some values lie closer to a point where rounding to F changes than an
enclosure at the precision cap can resolve, for example 1 + e**-30000. Their
rounding follows from the sign of their distance to that point
(`entries.c`'s `offset_rounding`).

**Grid points.** Call b a grid point of F if b = 0 or b is a multiple of
ulp(b) / 2. Every point where rounding to F changes, in any rounding mode, is
a grid point: zero (where the sign of a zero result changes), F's values, the
midpoints of neighbouring values, and the overflow threshold (the midpoint of
L and the next multiple of ulp(L)). Near a grid point b, the other grid points
are multiples of ulp(b) / 2, or of ulp(b) / 4 just below a power of two, so
none lies within eps = ulp(b) / 8 of b (eps = 2**(emin - p - 2) for b = 0).

**Claim.** Let x = c + f, with c exact and f in a dyadic interval
[f_lo, f_hi].

1. If lo <= c + f_lo and hi >= c + f_hi (the ends rounded outward) round to
   the same encoding, x rounds to it.
2. If c is a grid point, f_lo > 0, hi >= c + f_hi, and c + eps rounds to the
   same encoding as hi, x rounds to it. Likewise if f_hi < 0, lo <= c + f_lo,
   and c - eps rounds as lo does.

*Proof.* Rounding is monotone and keeps the sign of a nonzero value. (1) Every
value in [lo, hi] rounds between the equal roundings of its ends. (2) On
[c + eps, hi] the same holds. On (c, c + eps) no grid point lies, so rounding
is constant there and equal to that of c + eps. So every value in (c, hi],
x included, rounds to that encoding. []

The entry stores [lo, hi] in case 1. In case 2 it stores [f_lo, f_hi] when
c = 0, and [c, hi] or [lo, c] otherwise. Each contains x.

**Tiny offsets.** Every grid point of a format `FloatFormat` accepts is a
multiple of 2**-LIMIT (The exact output): its values are multiples of its
smallest subnormal, at least 2**(1 - LIMIT), so their midpoints and the
overflow threshold are multiples of half that. So for a grid point c and
0 < f < d = 2**-(LIMIT + 1), no grid point lies in (c, c + d], and c + f
rounds as c + d in every accepted format and rounding mode; likewise below c.
Where an operation knows the sign of f and |f| < d, but not f itself (its
exponent past what it holds), case 2 decides x with f taken as the point d of
f's sign: hi >= c + d >= c + f, and the entry stores [c, hi] or [lo, c], or,
for c = 0, d of f's sign, wholly below 2**-LIMIT and so stored as a zero of
that sign marked out of range, which holds for x as well.

### Transcendental values, rounded from one unit interval

**Never a grid point.** For an algebraic x != 0, e**x is transcendental
(Lindemann's theorem). So for a dyadic x:

- exp(x) is transcendental for x != 0;
- log(x) is transcendental for x > 0, x != 1: were it an algebraic a, a would
  be nonzero and e**a = x algebraic;
- c t is transcendental for a rational c != 0 and a transcendental t, and so
  is every value obtained from one transcendental t by a nonconstant rational
  function with rational coefficients (t would otherwise be a root of a
  polynomial).

**Sums of exponentials.** By the Lindemann-Weierstrass theorem, for distinct
algebraic numbers a_1, ..., a_n the numbers e**a_1, ..., e**a_n are linearly
independent over the algebraic numbers. So a sum c_1 e**a_1 + ... + c_n e**a_n
with algebraic coefficients, not all zero, and distinct algebraic exponents
is not zero, and it is irrational whenever some a_k != 0 has c_k != 0 (the
constant e**0 would otherwise join a vanishing sum). The parts of the
elementary functions of a complex dyadic z = x + i y are of this kind or
quotients of two such sums: e**x cos y = (e**(x + i y) + e**(x - i y)) / 2,
and so on. A quotient N / D of two such sums equals a rational q only if
N - q D vanishes, which the theorem excludes whenever N - q D keeps a
nonzero coefficient on some exponent; each function's proof names the
exponents.

Every grid point of every format is rational (Deciding a rounding by a sign).
So such a value v is no grid point, no value of a format, and equal to no
rational a / b.

**One unit interval.** Let v be such a value, P >= 1, and u the integer for
which r = floor(|v| 2**u) has exactly P + 2 bits. Then |v| lies strictly
inside (r, r + 1) 2**-u, and the midpoint (2 r + 1) 2**-(u + 1), with v's
sign, rounds as v does to every format of precision at most P, in every
rounding mode: 2**-u divides every grid point of such a format at |v|'s
magnitude and above (Lemma R, 2, whose argument uses only that the value lies
strictly inside the interval), so no grid point lies strictly between the
interval's ends, and rounding is constant there.

**Finding r** (`elementary.c`'s `fn_floor`). Take an enclosure
lo <= |v| <= hi from the function's lemma at a precision q, and the u that
gives floor(lo 2**u) exactly P + 2 bits. If floor(hi 2**u) is the same
integer r, then |v| is in [r, r + 1) 2**-u and is not r 2**-u. Otherwise q
doubles and the step repeats, from q = P + 18. The enclosures' widths go to
0 and |v| is no multiple of 2**-u, so the step ends; if q passes the cap
first (2**14 bits; `ops/_rounding.py`), the operation raises
`ReferenceUnavailableError` and returns nothing.

**Comparing with a rational** (`fn_cmp`). The sign of |v| - a / b, for
integers a >= 0 and b > 0, is +1 once lo b > a and -1 once hi b < a, with
the enclosure refined the same way; the two are never equal.

**The exact entry.** `exact` stores the interval [r, r + 1] 2**-u at
P + 2 >= 130 bits, with v's sign: one unit in the 130th bit, which an entry
holds (The exact output).

### Lemma R: the square root of a fraction, rounded by integers

The square-root operations' values are all of one form,

    v = s * sqrt(n / d) * 2**k,

with a sign s, integers n >= 0 and d > 0, and an integer k: sqrt(x) has
n / d = x, 1 / sqrt(x) has n / d = 1 / x, and their gradients have
n / d = g**2 / (4 x) and g**2 / (4 x**3) with s from g's sign (`sqrt.md`,
`rsqrt.md`). The binary exponents of x and g go into k (an odd one leaves a
factor of 2 in n or d), so n and d are products of significands.

**Comparing.** For a rational c = a / b >= 0 (a >= 0 and b > 0 integers) and
n > 0,

    sign(sqrt(n / d) * 2**k - c) = sign(n * b**2 * 2**(2k) - a**2 * d),

the power of two moved to the other side when k < 0. Both sides of the
difference are integers, so the comparison is exact. *Proof.* Both
sqrt(n / d) 2**k and c are nonnegative, and squaring keeps the order of
nonnegative numbers. []

**Statement.** Let n > 0, let F be a format of precision p, and let u be an
integer for which

    r = isqrt(floor(n * 2**(2u) / d))        (the integer square root)

has at least p + 2 bits. Then:

1. r <= sqrt(n / d) 2**u < r + 1, with equality on the left exactly when
   r**2 d = n 2**(2u). Call v exact in that case: |v| = r 2**(k - u).
2. In every rounding mode, fl_F(v) is fl_F(s r 2**(k - u)) when v is exact,
   and fl_F(s (2 r + 1) 2**(k - u - 1)) otherwise: the rounding of the point
   halfway between r and r + 1.
3. v is the midpoint of two neighbouring values of F, or F's overflow
   threshold, only when it is exact; then the dyadic r 2**(k - u) shows it.

*Proof.* (1) For a real y >= 0, floor(sqrt(y)) = isqrt(floor(y)): an integer
t has t <= sqrt(y) exactly when t**2 <= y, that is when t**2 <= floor(y).
With y = n 2**(2u) / d this gives r = floor(sqrt(n / d) 2**u), and
r = sqrt(n / d) 2**u exactly when r**2 = y. (2) Scale by 2**(k - u): |v| lies
in [R, R + U) with R = r 2**(k - u) and U = 2**(k - u). r has at least p + 2
bits, so U is at most a quarter of ulp(|v|), and every grid point of F near
|v| (Deciding a rounding by a sign: F's values, the midpoints, the overflow
threshold, and in the subnormal range multiples of a coarser unit) is a
multiple of U. So no grid point lies strictly between R and R + U, rounding
is constant on that open interval, and a v inside it rounds as its middle
does. (3) A midpoint and the threshold are grid points, so an inexact v,
strictly inside (R, R + U), is neither. []

Such a u exists and is found from the bit lengths of n and d; taking a larger
u changes nothing. Zero (n = 0) is s times a zero, and is not rounded.

**Ties.** The square root of a value x of F is never a midpoint of F itself:
a midpoint is M 2**j with M odd and of p + 1 bits, whose square has an odd
part of at least 2 p + 1 bits, more than x has. It can be a midpoint of a
narrower format (x = m**2 for a midpoint m of that format), and the root of a
fraction can be one in any format (a gradient), so the cases of (2) and (3)
are all needed.

**The exact entry.** Taking u so that r has at least 128 bits, an exact v is
stored as the value r 2**(k - u) itself (its odd part has at most 128 bits
when v fits an entry; a longer one is rounded as The exact output says), and
an inexact one as the interval [r, r + 1] 2**(k - u), which contains |v| by
(1).

## Directed dyadic arithmetic

A dyadic is m * 2**e with integers m and e; top(x) is the integer with
2**(top - 1) <= |x| < 2**top. The rounding operations of `csrc/bigfloat.c`
(`dyad_rnd`, `dyad_add`, `dyad_mul`, `dyad_div`, `dyad_sqrt`, `dyad_power`,
`dyad_to_fixed`) each round an exact result once, to at most p significant
bits, toward -inf for a lower end and toward +inf for an upper end:
`dyad_rnd` shifts the exact integer; `dyad_add` aligns its operands exactly
unless the smaller lies below 2**unit, unit = min(e_x, top(x) - p - 2), where
it rounds x + sign(y) 2**(unit - 1) instead, which rounds the same way (every
p-bit value near x is a multiple of 2**unit); `dyad_div` and `dyad_sqrt`
compute p + 2 quotient or root bits and whether a remainder is left. A
directed rounding of y to p bits moves it by less than one unit of its p-th
bit, so by less than 2**(1 - p) |y|.

Taken as given, and checked by the tests against MPFR's correctly rounded
results in both directions: these operations round their exact results so,
on the exact integer arithmetic of `csrc/natural.c` (adapted from LibBF:
sums, products, quotients with remainder, and square roots with remainder,
of natural numbers). The interval operations built on them
(`bigfloat.c`'s `ivl_add`, `ivl_sub`, `ivl_mul`, `ivl_div`, `ivl_max`)
round each end outward, so an interval contains every value of its formula
over its operands' intervals (the inclusion property).

### A root beside a rational

The normalizations' values have the form

    v = q + s * sqrt(n / d) * 2**k,

Lemma R's root with a rational offset q, which here is always a dyadic (a
bias, a value of a format).

**Statement.** (1) If n d is a perfect square, sqrt(n / d) = sqrt(n d) / d
is rational, v is the fraction (q d + s sqrt(n d) 2**k) / d, and it is
rounded exactly as any fraction is, ties included. (2) Otherwise
sqrt(n / d) is irrational, so v is irrational: it is no grid point of any
format and lies strictly inside every interval with dyadic ends that holds
it. With r = floor(sqrt(n / d) 2**u) from Lemma R, 1,

    q + s r 2**(k - u)  and  q + s (r + 1) 2**(k - u)

enclose v, exactly computed. Once both ends have one sign and their
magnitudes lie in one unit interval at P + 2 bits, v rounds as that
interval's middle does to every format of precision at most P, in every
rounding mode (Transcendental values, One unit interval, whose argument
uses only that the value is strictly inside).

**Proof.** (1) n / d = n d / d**2. (2) A rational root would make n d a
square of a rational, so of an integer. The enclosure's width is 2**(k - u),
which halves as u grows by one, and v is at a positive distance from 0 and
from every multiple of the unit, so both conditions hold from some u on. []

So no precision cap is involved: `root.c`'s `root_offset_store` takes the
root at 32 bits more than the unit interval's width (130 bits, or the
format's precision plus 3 if that is more) and doubles them until the value
is decided. q = 0 is Lemma R itself,
which the kernel then takes. Where the root is 0 the value is q.

### Sums of square roots

A normalization's weight gradient is a sum over slices

    v = sum over i of c_i sqrt(a_i),

with rational c_i and positive rational a_i (the slices' K / V_i).

**Classes.** Put i and j in one class where a_i a_j is the square of a
rational. This is an equivalence: (a_i a_j)(a_j a_k) = a_i a_k a_j**2. For
dyadics it is decided by integers: the product m 2**e with m odd is a
rational square exactly where e is even and m is the square of an integer,
which one integer square root tells. Within a class with first member 0,

    sqrt(a_i) = sqrt(a_0) sqrt(a_0 a_i) / a_0,

a rational multiple of sqrt(a_0). So each class contributes
C sqrt(a_0) with one rational C, computed exactly.

**Statement.** (1) v = 0 exactly where every class has C = 0. (2) Where
exactly one class has C != 0, v = C sqrt(a_0) = sign(C) sqrt(C**2 a_0): a
signed root of a fraction, rounded by Lemma R, ties included where the
root is rational. (3) Where two classes or more have C != 0, v is
irrational: it is not 0 and no dyadic, it lies strictly inside every
enclosure with dyadic ends that holds it, and the enclosure's widths go
to 0 as the precision doubles, so it is decided at some precision.

**Proof.** Write each class's sqrt(a_0) as a rational times sqrt(s) with s
a square-free positive integer; classes differ exactly where their s do.
Square roots of distinct square-free positive integers are linearly
independent over the rationals (Besicovitch, 1940; among them sqrt(1) = 1).
So a combination of the classes' roots with rational coefficients is 0
only where every coefficient is 0, which is (1); and it is rational only
where every class other than that of s = 1 has coefficient 0, so with two
classes that have C != 0 the sum is irrational, which is (3). (2) is the
identity. []

`normalize.c`'s `norm_weight_gradient_reference` takes one enclosure of the
sum, which decides nearly every element; `norm_weight_gradient_exact`
forms the classes once (the rows with equal a_i joined by comparison
first) and decides the rest by (1) to (3). No precision cap is involved.

### Lemma Q: ln 2

For p >= 2, `ln2(p)` (`ln2_bounds`) returns dyadics lo <= ln 2 <= hi of at
most p bits with hi - lo <= 2**(2 - p) ln 2.

*Proof.* ln 2 = 2 atanh(1/3) = sum over j >= 0 of 2 / ((2j + 1) 3**(2j + 1)).
For a precision W >= 17 let c = ceil(W / 1.5849) and N = floor(c / 2) + 1, so
2N + 1 > c and (2N + 1) log2 3 > W, that is 3**(2N + 1) > 2**W; also
2N + 1 <= c + 3 <= W. With a_j = floor(2**(W + 1) / 3**(2j + 1)) and
b_j = ceil(2**(W + 1) / 3**(2j + 1)) (obtained from a_0 and b_0 by floor and
ceiling division by 9, since floor(floor(u) / 9) = floor(u / 9) and likewise
for the ceiling), the sums L = sum over j < N of floor(a_j / (2j + 1)) and
U = sum over j < N of ceil(b_j / (2j + 1)) satisfy L <= 2**W S_N <= U, S_N the
sum of the first N terms. The terms are positive, so ln 2 >= S_N >= L 2**-W.
The rest is at most (2 / (2N + 1)) 3**-(2N + 1) times the sum of 9**-i, that
is 9 / (4 (2N + 1)) 3**-(2N + 1) <= 3**-(2N + 1) < 2**-W, so
ln 2 <= (U + 1) 2**-W. Since b_j <= a_j + 1, each ceiling exceeds its floor by
at most 2, so U + 1 - L <= 2N + 1 <= W, and [L, U + 1] 2**-W is less than
W 2**-W wide.

For p <= 4096, the enclosure is this one at W = 4160, less than 2**-4147
wide, computed once with exact integers and stored
(`LN2_LO`, `LN2_HI` in `functions.c`); the tests check it against MPFR's ln 2
rounded down and up. For larger p, the code sums the series at
W = p + 8 + b, b the bit length of p + 72; then W < 2**b and the enclosure is
less than 2**-(p + 8) wide. Rounding lo down and hi up to p bits moves each by
less than 2**-p (ln 2 lies in [1/2, 1)), so hi - lo < 2**-(p + 8) + 2**(1 - p)
<= 2**(2 - p) ln 2. []

### Lemma X: exp

For a dyadic x and p >= 2, `exp_bounds(x, p)` returns dyadics
lo <= exp(x) <= hi; for p >= 3, hi - lo <= 2**(3 - p) lo. The C
(`exp_bounds`) returns (lo', hi', n) with lo = lo' 2**n, hi = hi' 2**n and n
an integer of any size, lo' and hi' of at most p bits.

1. If x = 0, lo = hi = 1. If top(x) <= -(p + 4), so |x| < 2**-(p + 4): for
   x > 0, 1 < exp(x) <= 1 + x + x**2 < 1 + 2**-(p + 2), and lo = 1, hi the
   last bound rounded up to p bits (1 + 2**(1 - p)); for x < 0,
   1 > exp(x) >= 1 + x > 1 - 2**-(p + 3), and hi = 1, lo the last bound
   rounded down to p bits (1 - 2**-p). Both widths are within 2**(1 - p).
2. Otherwise let T = max(0, top(x)), K = floor(sqrt(p)) + 1 (at least 2) and
   F = p + K + 26. Lemma Q at W = F + T + 8 bits gives l_lo <= ln 2 <= l_hi
   with l_hi - l_lo < 2**(2 - W). Let q be x / l_lo rounded down to T + 16
   bits and n = floor(q + 1/2); |q - x / l_lo| < 2**-14, since |q| < 2**(T + 1),
   so n is within 1/2 + 2**-14 of x / l_lo.
3. t = x - n ln 2 lies in [t_lo, t_hi], the exact values x - n l_hi and
   x - n l_lo, ordered by the sign of n. Then |t| <= l_lo (1/2 + 2**-14) +
   |n| (l_hi - l_lo) < 0.35 + 2**-(F + 2), and t_hi - t_lo =
   |n| (l_hi - l_lo) < 2**(T + 2) 2**(2 - W) = 2**-(F + 2). (The C checks
   |t_lo|, |t_hi| < 1 and reports an internal failure otherwise.)
4. For each end, s = t_end / 2**K, so a = |s| < 2**-K <= 1/4. By Taylor's
   theorem exp(a) = sum over j < N of a**j / j! + R with
   0 <= R <= a**N e**a / N! <= 2**(1 - K N) / N!. N is the least integer with
   K N + sum over 2 <= j <= N of floor(log2 j) >= F + 2, and
   N! >= 2**(that sum), so R <= 2**-(F + 1). The sum is taken in fixed point
   with F fractional bits, on one side: for a lower bound, A = floor(a 2**F),
   u_0 = 2**F and u_j = floor(u_(j - 1) A / (j 2**F)); for an upper bound the
   same with ceilings, plus one unit for R. All terms are positive, so by
   induction u_j <= 2**F a**j / j! on the lower side (and >= on the upper),
   and the sum bounds 2**F exp(a) from that side. For s >= 0 that is the
   side wanted; for s < 0, exp(s) = 1 / exp(a), and the bound wanted is
   floor(2**(2F) / U) from the upper sum U, or ceil(2**(2F) / L) from the
   lower sum L.
5. Squaring K times, E to floor(E**2 / 2**F) for a lower bound and to
   ceil(E**2 / 2**F) for an upper one (E > 0), gives a bound of
   2**F exp(s)**(2**K) = 2**F exp(t_end) from the same side.
6. exp is increasing and exp(x) = 2**n exp(t) with t in [t_lo, t_hi], so
   exp(x) lies between 2**n times the lower bound computed at t_lo and 2**n
   times the upper bound computed at t_hi (each times 2**-F); these are
   rounded outward to p bits.

*Proof.* Each step bounds its value from its side: step 1 by the stated
inequalities, and steps 2 to 6 by Lemma Q, the exactness of t's ends,
Taylor's bound, induction on the positive terms (a floor of a product of
lower bounds of positive numbers is a lower bound, and likewise for
ceilings), and the monotonicity of 1/y, of squaring on positive numbers and
of exp.

For the width, values are counted in units of 2**-F. Each term of step 4 lies
within at most 4 units of 2**F a**j / j! (its distance shrinks by a / j <= 1/4
per term, and each term adds at most one unit for its floor or ceiling and
one for A's), so each sum lies within 4N + 1 units of 2**F exp(a), and the
reciprocal adds one unit; with exp(s) > 0.7, the logarithm of each end's
ratio to its exact value is at most rho_0 <= (4N + 3) 2**(1 - F). A squaring
doubles rho and its floor or ceiling adds at most 2**(1 - F) (the squares stay
above 0.7 2**F), so after K squarings rho_K <= 2**K (rho_0 + 2**(1 - F)) <=
2**(K + bits(N) + 4 - F) <= 2**-(p + 6), since bits(N) <= 16 for the
precisions used (N < 2**16). With t_hi - t_lo < 2**-(F + 2), hi / lo before the
last rounding is at most exp(2**-(F + 2) + 2**-(p + 5)) <= 1 + 2**-(p + 4). The
last rounding moves each end by less than 2**(1 - p) of itself, so for p >= 3,
hi / lo <= (1 + 2**-(p + 4)) (1 + 2**(1 - p)) / (1 - 2**(1 - p))
<= 1 + 2**(3 - p). []

### Lemma W: exp of small arguments on words

For R = r 2**-s with 2**63 <= r < 2**64 and s >= 68 (so 0 < R < 2**-4),
`exp_small` (`functions.c`) returns m < 2**64 and e with
exp(R) - 1 <= m 2**-e <= (exp(R) - 1)(1 + 2**-56), on 64-bit words:

1. rho = ceil(r 2**(64 - s)), so rho >= R 2**64 and rho < 2**60 + 1.
2. t_0 = 2**62 and, for k >= 1, t_k = ceil(ceil(t_(k - 1) rho / 2**64) / (k + 1)),
   up to the first K with t_K <= 1; S = t_0 + ... + t_K + 1.
3. r S, rounded up to 64 bits, is m 2**(e - s - 62).

*Proof.* exp(R) - 1 = R sum over k >= 0 of x_k 2**-62, with
x_k = 2**62 R**k / (k + 1)!. By induction t_k >= x_k: x_k = x_(k - 1) R / (k + 1),
t_(k - 1) rho / 2**64 >= x_(k - 1) R, and a ceiling of a product of upper
bounds of nonnegative numbers is an upper bound. The terms
after K satisfy x_(K + i) <= x_K R**i <= t_K R**i, so they sum to at most
t_K R / (1 - R) <= 1/15 < 1, the unit added to S. So S >= sum over all k of
x_k, and exp(R) - 1 <= R S 2**-62 <= r S 2**-(s + 62).

The loop ends: while t_(k - 1) >= 2, t_(k - 1) rho / 2**64 < t_(k - 1) / 16 + 1,
so t_k < t_(k - 1); and t_(k - 1) <= 3 gives t_k = 1.

Width: t_(k - 1) < 2**63 and rho <= R 2**64 + 1 give
t_(k - 1) rho / 2**64 <= t_(k - 1) R + 1, so
t_k <= (t_(k - 1) R + 2) / (k + 1) + 1, and d_k = t_k - x_k satisfies
d_k <= d_(k - 1) / 32 + 2, d_0 = 0, so d_k < 2.07. x_k < 1 for k >= 11 (since
4k + log2((k + 1)!) > 62), and then t_(k + 1) = 1, so K <= 13 and
S - sum x_k < 2.07 (K + 1) + 1 < 31 <= 2**-57 2**62. S < 2**63, so r S < 2**127
fits two words, and its rounding up to 64 bits adds less than 2**-63 of it.
With sum x_k >= 2**62, m 2**-e <= (exp(R) - 1)(1 + 2**-57)(1 + 2**-63).

A lower bound takes floors throughout: rho = floor(r 2**(64 - s)), each t_k
the floor of the floor, the loop stopped at the first t_K = 0, no unit for
the rest, and r S rounded down. By the same induction with floors of products
of lower bounds of nonnegative numbers, t_k <= x_k, and every term left out
is nonnegative, so r S 2**-(s + 62) <= exp(R) - 1. []

### Lemma W3: exp of small arguments on three words

For R = r 2**-s with 2**191 <= r < 2**192 and s >= 196 (so 0 < R < 2**-4),
`exp_small3` (`functions.c`) returns m < 2**192 and e with
exp(R) - 1 <= m 2**-e <= (exp(R) - 1)(1 + 2**-183), and with floors
throughout (as in Lemma W's lower bound) (exp(R) - 1)(1 - 2**-183) <= m 2**-e
<= exp(R) - 1. Its steps are Lemma W's with 64 replaced by 192: rho =
ceil(r 2**(192 - s)) < 2**188 + 1, t_0 = 2**190, t_k = ceil(ceil(t_(k - 1) rho /
2**192) / (k + 1)) until t_K <= 1, S = t_0 + ... + t_K + 1, and r S rounded
up to 192 bits.

*Proof.* As for Lemma W, with x_k = 2**190 R**k / (k + 1)!: t_k >= x_k by
induction, the terms after K sum to at most t_K R / (1 - R) < 1, and the loop
ends. Width: d_k = t_k - x_k <= d_(k - 1) / 16 + 2, so d_k < 2.14; x_k < 1 for
k >= 26 (4k + log2((k + 1)!) > 190), so K <= 28, and S - sum x_k <
2.14 (K + 1) + 1 < 64 = 2**-184 2**190 <= 2**-184 sum x_k. S < 2**191, so r S
< 2**383 fits six words, and its rounding to 192 bits adds less than 2**-191
of it: (1 + 2**-184)(1 + 2**-191) < 1 + 2**-183. The floors give t_k <= x_k
and the same distance, as in Lemma W. []

`exp_near_one` gives exp(x) for |x| < 2**-4 rounded down or up to p bits: |x|
rounded to 192 bits toward the side wanted (exp(|x|) - 1 is increasing), Lemma
W3 on it, then 1 plus that, exactly, rounded to p bits for x > 0, or 1 over it,
rounded (`dyad_div`) to the other side's end for x < 0, since exp(x) =
1 / exp(|x|). An |x| that rounds to 2**-4 is left to Lemma X.

### Lemma M: pi

For p >= 2, `pi_bounds(p)` (`functions.c`) returns dyadics lo <= pi <= hi of
at most p bits with hi - lo <= 2**(4 - p).

*Proof.* By Machin's formula pi = 16 atan(1/5) - 4 atan(1/239), with
atan(1/k) = sum over j >= 0 of (-1)**j / ((2j + 1) k**(2j + 1)), a series
whose terms alternate in sign and decrease, so the rest after any number of
terms is at most the first term left out.

Let b be the bit length of p and W = p + 16 + b. For k = 5 and k = 239, with
d_5 = 23219 and d_239 = 79009 (each below 10000 log2 k),
c_k = ceil((W + 2) 10000 / d_k) and N_k = floor(c_k / 2) + 1: then
2 N_k + 1 > c_k, so k**(2 N_k + 1) > 2**(W + 2), and the rest after N_k terms
is below 2**-(W + 2). With a_j = floor(2**W / k**(2j + 1)) and
b_j = ceil(2**W / k**(2j + 1)) (from a_0 and b_0 by floor and ceiling division
by k**2, as in Lemma Q), let L_k be the sum over even j < N_k of
floor(a_j / (2j + 1)) less the sum over odd j < N_k of ceil(b_j / (2j + 1)),
and U_k the same with the ceilings and floors exchanged. Each term is bounded
from its side, so L_k <= 2**W S_k <= U_k for the sum S_k of the first N_k
terms, and 2**W atan(1/k) lies in [L_k - 1, U_k + 1]. So pi lies in

    [16 (L_5 - 1) - 4 (U_239 + 1), 16 (U_5 + 1) - 4 (L_239 - 1)] 2**-W,

and lo and hi are its ends rounded down and up to p bits.

For the width: b_j <= a_j + 1, so each ceiling exceeds its floor by at most
2, U_k - L_k <= 2 N_k, and the enclosure is at most 32 N_5 + 8 N_239 + 40
units of 2**-W wide. N_k <= c_k / 2 + 1 <= (W + 2) 5000 / d_k + 3/2, so
N_5 <= W / 4.64 + 2 and N_239 <= W / 15.8 + 2, and the enclosure is less than
(7.5 W + 120) 2**-W < 2**-(p + 2) wide (2**b > p). pi < 4, so each rounding to
p bits moves an end by less than 2**(2 - p), and
hi - lo < 2**-(p + 2) + 2**(3 - p) <= 2**(4 - p). []

### Lemma Z: cos and sin

For a dyadic x and p >= 2, `cos_sin_bounds(x, p)` (`functions.c`) returns
dyadics c_lo <= cos x <= c_hi and s_lo <= sin x <= s_hi of at most p bits,
with c_hi - c_lo <= 2**(3 - p) and s_hi - s_lo <= 2**(4 - p) min(1, |x|).

1. If x = 0, cos x = 1 and sin x = 0 exactly. If top(x) <= -(p + 4), so
   |x| < 2**-(p + 4): 1 >= cos x >= 1 - x**2 / 2 > 1 - 2**-(2p + 9), and
   sin x lies between x and x - x**3 / 6, so between x and
   x (1 - 2**-(2p + 8)); these bounds are rounded outward to p bits.
2. Otherwise let b be the bit length of p, T = max(0, top(x)) and
   G = p + 16 + b + max(0, -top(x)). If top(x) <= -1, so |x| < 1/2, then n = 0
   and t_lo = t_hi = x. Otherwise Lemma M at W = G + T + 8 bits gives
   pi_lo <= pi <= pi_hi with pi_hi - pi_lo <= 2**(4 - W). Let q be 2x / pi_lo
   rounded down to T + 16 bits and n = floor(q + 1/2); |q - 2x / pi_lo| < 2**-14,
   since |q| < 2**(T + 1), so n is within 1/2 + 2**-14 of 2x / pi_lo, and
   |n| <= 2**(T + 1).
3. t = x - n pi / 2 lies in [t_lo, t_hi], the exact values x - n pi_hi / 2 and
   x - n pi_lo / 2, ordered by the sign of n. Then
   |t| <= (pi_lo / 2)(1/2 + 2**-14) + |n| (pi_hi - pi_lo) / 2 < 0.8, and
   t_hi - t_lo = |n| (pi_hi - pi_lo) / 2 <= 2**(T + 4 - W) = 2**-(G + 4). (The C
   checks |t_lo|, |t_hi| < 1 and reports an internal failure otherwise.)
4. cos and sin of t0 = t_lo by their Taylor series, in fixed point with G
   fractional bits: with A_lo = floor(|t0| 2**G) and A_hi = ceil(|t0| 2**G),
   l_0 = h_0 = 2**G, l_k = floor(l_(k - 1) A_lo / (k 2**G)) and
   h_k = ceil(h_(k - 1) A_hi / (k 2**G)) bound u_k = 2**G |t0|**k / k! from
   below and above. |t0| < 1, so the u_k decrease, and
   cos t0 = (u_0 - u_2 + u_4 - ...) 2**-G and
   sin t0 = sign(t0) (u_1 - u_3 + u_5 - ...) 2**-G are series whose terms
   alternate in sign and decrease: each partial sum is within its first term
   left out of the value. The terms run through k = K, the first with
   h_K <= 1, so every term left out is below one unit. Each series' lower
   bound adds l_k for its terms of sign + and subtracts h_k for those of
   sign -, then subtracts one unit; its upper bound the reverse, then adds one
   unit. For t0 < 0, sin's bounds are those of the series negated and
   exchanged.
5. By the quadrant n mod 4, (cos x, sin x) is (cos t, sin t), (-sin t, cos t),
   (-cos t, -sin t) or (sin t, -cos t) for n = 0, 1, 2 or 3 modulo 4.
6. Every t in [t_lo, t_hi] is within t_hi - t_lo of t0, and cos and sin have
   derivatives of magnitude at most 1, so each enclosure moves t_hi - t_lo
   outward; then its ends are rounded outward to p bits.

*Proof.* Step 1 is Taylor's theorem with |x| < 2**-(p + 4). Steps 2 and 3
enclose t exactly at pi's ends; step 4 bounds each term from its side by
induction (a floor of a product of lower bounds of nonnegative numbers is a
lower bound, and a ceiling of upper bounds an upper bound) and the rest by
the alternating series' bound; steps 5 and 6 are the identities for
cos(t + n pi / 2) and sin(t + n pi / 2) and the mean value theorem.

For the width, in units of 2**-G, let e_k = u_k - l_k and d_k = h_k - u_k.
e_0 = d_0 = 0 and e_1, d_1 < 1 (l_1 = A_lo, h_1 = A_hi). For k >= 2,
|t0| / k < 0.4 and u_(k - 1) <= u_1 < 0.8 2**G, so A_lo >= |t0| 2**G - 1 gives
e_k < 0.4 e_(k - 1) + 0.4 + 1, and A_hi <= |t0| 2**G + 1 gives
d_k < 0.4 d_(k - 1) + (0.8 2**G + d_(k - 1)) / (2 2**G) + 1; by induction both
stay below 3. The terms number at most G: u_k < 2**G 0.4**k for k >= 4
(k! >= 2**k), so u_k < 1 for some k0 <= G / 1.32 + 1; then h_k0 <= 3 and
h_(k0 + 1) <= 1, so K + 1 <= G / 1.32 + 3 <= G. Each bound is then within
3 G + 2 units of 2**G times its value, and with step 6's 2**-(G + 4) each
enclosure is less than (6 G + 5) 2**-G wide before the last rounding. For
top(x) >= 0, G = p + 16 + b and 6 G + 5 < 2**(16 + b), so that is below
2**-p. For -(p + 3) <= top(x) <= -1, G <= 2 p + 19 + b and
2**-G <= 2 |x| 2**-(p + 16 + b), and 2 (6 G + 5) < 2**(16 + b), so it is below
|x| 2**-p.

Each value lies in [-1, 1] and each end within less than 2 in magnitude, so
a rounding to p bits moves an end by less than 2**(1 - p): each enclosure is
less than 2**-p + 2**(2 - p) <= 2**(3 - p) wide. For sin with |x| < 1/2, its
ends are within |x| (1 + 2**-p) in magnitude, so the roundings move them by
less than 2**(1 - p) |x| (1 + 2**-p) each, and the enclosure is less than
2**(3 - p) |x| wide; in step 1 likewise, x 2**-(2p + 8) plus the roundings
is less than 2**(3 - p) |x|, and cos's enclosure is [1 - 2**-p, 1]. For
|x| >= 1/2, 2**(3 - p) <= 2**(4 - p) min(1, |x|). []

Over an interval: for dyadics lo <= hi, `cos_sin_range(lo, hi, p)`
(`functions.c`) returns enclosures of cos and sin over [lo, hi]. If
hi - lo >= 7 (more than 2 pi, a whole period), both are [-1, 1]. Otherwise
each is the hull of Lemma Z's enclosures at lo and at hi, with 1 or -1 added
for each integer j with u_lo <= j <= u_hi, where u_lo and u_hi are 2 lo / pi
and 2 hi / pi rounded down and up to p + 8 + max(0, top(lo), top(hi)) bits
(with Lemma M's enclosure of pi at as many bits, its end chosen by the sign
of lo and of hi): cos's gets 1 for j = 0 and -1
for j = 2 modulo 4, sin's 1 for j = 1 and -1 for j = 3. *Proof.* sin' = cos
vanishes exactly at the odd multiples j pi / 2, where sin is 1 or -1 by
j modulo 4, and cos' = -sin at the even ones, where cos is 1 or -1. Between
consecutive critical points each is monotone, so on [lo, hi] its extremes
lie at lo, at hi or at a critical point inside, and every critical point
x = j pi / 2 inside has j = 2x / pi in [u_lo, u_hi]. []

A fraction of a turn: for integers N >= 1 and 0 <= k < N, `cos_sin_turn(k, N,
p)` (`fft.c`) encloses cos(2 pi k / N) and sin(2 pi k / N). With k' = N - k
where 2k > N, cos is unchanged and sin changes sign, both exactly, so the
angle t = 2 pi k' / N lies in [0, pi]. Where 12 k' is a multiple of N (t a
multiple of pi / 6), each part that is rational (Niven: 0, +-1/2 or +-1, as
cos and sin take at those angles) is set exactly, by the angle's table.
Every other part is `cos_sin_range` over [2 k' pi_lo / N, 2 k' pi_hi / N],
the products and the division rounded outward, with Lemma M's pi_lo <= pi <=
pi_hi at p + 8 bits, so the interval contains t and the enclosure contains the
part. []

### Lemma K: atan2

atan2(b, a) is the angle of a + b i, in (-pi, pi]; atan(x) is atan2(x, 1).
For dyadics a and b, not both zero, and p >= 2, `atan2_bounds(b, a, p)`
(`functions.c`) returns dyadics lo <= atan2(b, a) <= hi of at most p bits
with hi - lo <= 2**(4 - p) |atan2(b, a)|.

The routine works on |b|, and for a negative b negates the two ends and
exchanges them (atan2 is odd in b). A caller that holds b = -0 does the
same, which gives IEEE 754's atan2(-0, a). Let w = p + 16 + n, with n the
bit length of p.

1. The core: for a dyadic 0 <= c <= 1 of at most w bits, dyadics
   A_lo(c) <= atan c <= A_hi(c).
   - c = 0: both are 0.
   - top(c) <= -(p + 4), so c < 2**-(p + 4): A_hi = c, and A_lo is
     c - c 2**-(2p + 8) rounded down to w bits.
   - Otherwise t = c and k = 0 where c < 1/8. Where c >= 1/8, k = 3 and
     three times t becomes t / (1 + sqrt(1 + t**2)), each operation rounded
     to w bits: for A_lo the square, the two sums, and the square root
     upward and the quotient downward, and for A_hi the reverse. (The C
     checks t < 1/8 afterwards and reports an internal failure otherwise.)
   - The series atan t = sum over j >= 0 of (-1)**j t**(2j + 1) / (2j + 1)
     is taken in fixed point with G = w + 8 - top(t) fractional bits. With
     l_0 = floor(t 2**G), h_0 = ceil(t 2**G), Q_lo = floor(l_0**2 / 2**G),
     and Q_hi = ceil(h_0**2 / 2**G), the values
     l_j = floor(l_(j - 1) Q_lo / 2**G) and h_j = ceil(h_(j - 1) Q_hi / 2**G)
     bound u_j = 2**G t**(2j + 1) from below and above. The terms run
     through j = J - 1, where J is the first j >= 1 with h_j <= 2j + 1. The
     lower bound adds floor(l_j / (2j + 1)) for even j, subtracts
     ceil(h_j / (2j + 1)) for odd j, and subtracts one unit; the upper bound
     exchanges floors and ceilings, l and h, and adds one unit.
   - A_lo and A_hi are 2**k times those bounds, in units of 2**-G: exact
     shifts.
2. With x = min(|a|, |b|) and y = max(|a|, |b|), q = x / y lies in [0, 1],
   and q_lo <= q <= q_hi are the quotient rounded down and up to w bits
   (q_hi <= 1, since 1 has one bit).
3. t0 = atan2(|b|, |a|), in [0, pi / 2], lies in [A_lo(q_lo), A_hi(q_hi)]
   where |b| <= |a|, and otherwise in
   [pi_lo / 2 - A_hi(q_hi), pi_hi / 2 - A_lo(q_lo)], with Lemma M's
   pi_lo <= pi <= pi_hi at w bits.
4. atan2(|b|, a) is t0 for a >= 0, and pi - t0 for a < 0, which lies in
   [pi_lo - t0_hi, pi_hi - t0_lo]. The two ends are rounded outward to p
   bits.

*Proof.* The enclosure. For c < 2**-(p + 4), atan c lies between
c - c**3 / 3 and c, and c**2 / 3 < 2**-(2p + 8). For t >= 0 let
phi = atan t, in [0, pi / 2). Then
tan(phi / 2) = sin phi / (1 + cos phi) = t / (1 + sqrt(1 + t**2)), so

    atan t = 2 atan(t / (1 + sqrt(1 + t**2))),

and the map f(t) = t / (1 + sqrt(1 + t**2)) is increasing. So f applied to a
lower bound of t, with its denominator rounded up and its quotient down, is
a lower bound of f(t), and the reverse an upper bound; three steps divide the
angle by 8, and the shift by k restores it. f(1) = tan(pi / 8) < 0.4143,
f(0.4143) < 0.199, and f(0.199) < 0.0986, so with the roundings (w >= 20)
the third t is below 1/8. For 0 < t < 1 the series' terms alternate in sign
and decrease, so each partial sum is within its first term left out of the
value; l_j and h_j bound u_j by induction (a floor of a product of lower
bounds of nonnegative numbers is a lower bound, a ceiling of upper bounds an
upper bound), and the first term left out, u_J / (2J + 1) <= h_J / (2J + 1),
is at most one unit. atan is increasing, so atan q lies in
[A_lo(q_lo), A_hi(q_hi)]. For |a| > 0, atan2(|b|, |a|) = atan(|b| / |a|),
and for |b| > 0 it is pi / 2 - atan(|a| / |b|) (atan x + atan(1 / x) = pi / 2
for x > 0, and atan 0 = 0 for a = 0). For a < 0 and b >= 0 the angle is
pi - atan2(b, |a|).

The width. Write eps = 2**(1 - w); a directed rounding to w bits moves a
value by less than eps of it.

- One halving step on a t that is within a relative d of its exact value
  returns a value within d + 6 eps of f of the exact one: f(t) / t decreases
  in t, so f(t (1 - d)) >= (1 - d) f(t) and f(t (1 + d)) <= (1 + d) f(t), and
  the four roundings of the denominator and the one of the quotient change
  the result by a factor between (1 - eps) / (1 + eps)**3 and
  (1 + eps) / (1 - eps)**3. So after three steps t is within 18 eps of its
  exact value, less than 2**-(p + 11) of it.
- In the series, t 2**G >= 2**(w + 7) and t < 1/8. With e_j = u_j - l_j and
  d_j = h_j - u_j: e_0, d_0 < 1; Q_lo and Q_hi are within 2 t + 1 + 2**-G,
  less than 1.26, of t**2 2**G; so e_j < e_(j - 1) / 64 + 1.25 t + 1 and
  d_j < d_(j - 1) / 60 + 1.26 t + 1, and both stay below 5/4. Each term's
  floor or ceiling is then within 3/2 of u_j / (2j + 1), and
  u_j < 2**(w + 8 - 6j), so J <= w / 6 + 3. Each bound is within
  3 J / 2 + 1 <= w / 4 + 6 units of 2**G atan t, and
  atan t >= t (1 - t**2 / 3) > 0.99 t, so within
  (w / 4 + 6) / (0.99 2**(w + 7)) of it relatively. w < 2**n + 16 + n, so
  that is less than 2**(n + 5) 2**-(w + 7) = 2**-(p + 18).
- atan(t) / t decreases in t, so a t within a relative d of its exact value
  gives an atan t within d of the exact one. So A_lo(c) and A_hi(c) are
  within 2**-(p + 9) of atan c, relatively; in the case c < 2**-(p + 4)
  too, where the distance is at most 2**-(2p + 8) + eps.
- q_lo and q_hi are within eps of q, so the ends of [A_lo(q_lo), A_hi(q_hi)]
  are within 2**-(p + 8) of atan q, relatively. For |b| <= |a| and a >= 0 the
  rounding to p bits moves each end by less than 2**(1 - p) of itself, and
  the enclosure is less than 2**(3 - p) t0 wide.
- Otherwise the enclosure's ends before the last rounding are within
  2**-(p + 7) of the angle: atan q < 1, pi's enclosure is at most
  2**(4 - w) <= 2**-(p + 14) wide, and one or two of them enter. The angle
  is at least pi / 4 and at most pi, so the ends are below 4, and the
  rounding to p bits moves each by less than 2**(2 - p). So the width is
  less than 2**(3 - p) + 2**-(p + 6), which is at most 2**(4 - p) times an
  angle of at least pi / 4. []

Over a box: for dyadics a_lo <= a_hi and b_lo <= b_hi in which a keeps one
sign and b keeps one sign (zero counted with either), `atan2_range`
encloses atan2 over the box. A box that holds the origin gets its
quadrant's whole range, from Lemma M: [0, pi / 2] for a >= 0 and b >= 0,
and the others likewise. Any other box gets the hull of this lemma's
enclosures at its four corners. *Proof.* The partial derivatives of
atan2(b, a) are -b / (a**2 + b**2) in a and a / (a**2 + b**2) in b. Inside
the box neither changes sign, so along every line parallel to an axis atan2
is monotone, and its extremes over the box are at corners: the largest
value over a for a fixed b is at an end of a's range, and for that a the
largest over b is at an end of b's. A caller splits a box at a = 0 and at
b = 0, and gives a piece with b <= 0 the sign that a zero b has there. []

### Lemma Y: log

For a dyadic x > 0 and p >= 2, `log_bounds(x, p)` returns dyadics
lo <= log x <= hi of at most p bits; for p >= 3 and x != 1, hi - lo <=
2**(3 - p) |log x| (lo = hi = 0 for x = 1).

1. Write x = m 2**e with integers m > 0 and e, and b for m's bit length. If
   m's two top bits are set, y = m 2**-b, in [3/4, 1), and k = e + b;
   otherwise y = m 2**-(b - 1), in [1, 3/2), and k = e + b - 1. So
   x = y 2**k exactly, and log x = log y + k ln 2.
2. d = y - 1 and y + 1 are exact. If d = 0, log y = 0. Otherwise
   z = d / (y + 1) lies in [-1/7, 1/5), log y = 2 atanh z, and z_lo <= z <= z_hi
   are the quotient rounded down and up to w = p + 16 bits.
3. atanh is increasing and odd, so log y lies in [2 atanh(z_lo),
   2 atanh(z_hi)], and atanh(zeta) = -atanh(|zeta|) for zeta < 0. For a
   dyadic a = |zeta| < 1/4 (both ends are below it), atanh a = sum over
   j >= 0 of a**(2j + 1) / (2j + 1), positive terms; with N = floor((G + 3) / 4)
   + 1 terms, G = w - top(a) + 8, the rest is at most
   a**(2N + 1) / ((2N + 1)(1 - a**2)) <= a 16**-N <= 2**-(G + 6). The sum is
   taken in fixed point with G fractional bits on one side, as in Lemma X:
   A = floor(a 2**G), A2 = floor(A**2 / 2**G), P_0 = A,
   P_j = floor(P_(j - 1) A2 / 2**G) and the terms floor(P_j / (2j + 1)) for a
   lower bound; ceilings and one unit for the rest for an upper bound. A
   lower bound of atanh(zeta) for zeta < 0 is minus an upper bound of
   atanh a, and conversely; doubling is exact.
4. If k != 0, Lemma Q at W = w + bits(k) + 8 gives l_lo <= ln 2 <= l_hi;
   k ln 2 lies in [k l_lo, k l_hi] for k > 0 and [k l_hi, k l_lo] for k < 0,
   the products exact, and the sums with log y's ends are rounded outward to
   w + bits(k) bits.
5. Both ends are rounded outward to p bits.

*Proof.* Each step bounds its value from its side by exactness, the
monotonicity and oddness of atanh, induction on the positive terms, the bound
on the rest of the series, and Lemma Q.

For the width with x != 1: the ends of z lie within 2**(1 - w) |z| of z. In
step 3, a 2**G >= 2**(w + 7), each term lies within 4 units of its exact
value (the distance shrinks by a**2 < 1/16 per term), so each sum lies within
4N + 2 units, less than 2**(bits(N) + 3 - w - 7) |atanh a| relatively. So
each end of log y lies within 2**(3 - w) |log y| of it (atanh(z_end) differs
from atanh(z) by less than 2**(2 - w) of it). For k = 0, log x = log y. For
k != 0, |log x| >= ln 2 - ln(3/2) > 0.28 and |log y| < 0.41, k ln 2's
enclosure is narrower than 2**bits(k) 2**(2 - W) = 2**-(w + 6), and the
sum's rounding adds less than 2**(1 - w) |log x|; so the ends lie within
2**(6 - w) |log x| of log x. The last rounding moves each end by less than
2**(1 - p) of itself, so for p >= 3 the width is at most 2**(3 - p) |log x|.
[]

### Lemma J: exp(x) - 1

For a dyadic x != 0 with |x| < 2**62 and p >= 3, `expm1_bounds(x, p)` returns
dyadics lo <= exp(x) - 1 <= hi of the value's sign, with
hi - lo <= 2**(6 - p) |exp(x) - 1|. Write a = |x| and w = p + 16 for the
working precision; every operation below is rounded down for a lower bound
and up for an upper one, to w bits.

1. **0 < a < 1/2.** exp(a) - 1 is the sum of the positive terms
   t_k = a**k / k!, with t_1 = a and t_k = t_(k - 1) a / k. The lower sum
   adds the terms rounded down and the upper sum the terms rounded up, both
   through the first term t_n below 2**-(p + 2) a. The terms after t_n fall
   by a factor a / (k + 1) < 1/4 each, so their sum is below t_n / 3, and
   the upper sum adds t_n once more. So A_lo <= exp(a) - 1 <= A_hi. The
   lower sum leaves out less than t_n / 3, the upper one adds t_n more than
   the terms it bounds, and n <= p + 4 terms each carry a relative rounding
   error below 2**(3 - w): the width is below 2**(1 - p) a, and a is at
   most the value.
2. **x in (0, 1/2):** lo = A_lo and hi = A_hi.
3. **x in (-1/2, 0):** exp(x) - 1 = -A / (1 + A) with A = exp(a) - 1, and
   A / (1 + A) increases with A. So the value's magnitude lies between
   A_lo / (1 + A_lo) and A_hi / (1 + A_hi), the first quotient and its sum
   rounded down and up for a lower bound, and the second the other way.
   1 + A is in (1, 2), so the quotient's relative width is that of A plus
   the two roundings.
4. **a >= 1/2.** With Lemma X's ends E_lo <= exp(x) <= E_hi at p + 3 bits,
   lo = E_lo - 1 and hi = E_hi - 1, each rounded outward. For x >= 1/2 the
   value is at least 0.64 and exp(x) at most 2.6 times it; for x <= -1/2 the
   value is in (-1, -0.39) and exp(x) below 1.6 times its magnitude. So
   Lemma X's width 2**(-p) exp(x) is at most 2**(2 - p) of the value's
   magnitude, and the subtraction's rounding adds 2**(1 - w).

Past the saturation point, a = 2**21 and beyond, the kernel does not call
this lemma (`exp.md`, Far outside the format; `expm1.md`).

### Lemma D: erf and erfc

For p >= 3, `sqrt_pi_bounds(p)` (`special.c`) returns dyadics
lo <= sqrt(pi) <= hi with hi - lo <= 2**(4 - p) lo, and for a dyadic x > 0,
`erf_series(x, p)` (x < 7) and `erfc_fraction(x, p)` (7 <= x, x**2 < 2**21)
return lo < erf(x) < hi and lo < erfc(x) < hi with
hi - lo <= 2**(8 - p) lo. Every operation below is rounded down for a lower
bound and up for an upper one; w = p + 16 is the working precision.

**Every enclosure here is strict**: the value lies strictly inside it, so
the kernel's one unit interval (Transcendental values, Finding r) holds the
value strictly inside without any appeal to transcendence. sqrt(pi) and
e**(-x x) (x != 0) are irrational, so no dyadic end equals them; the
series' lower sum leaves out a positive tail and its upper sum adds more
than the tail (below); the continued fraction's value lies strictly between
two consecutive convergents; and products, quotients, and sums of strict
positive bounds, rounded outward, stay strict.

1. **sqrt(pi).** Lemma M at p + 4 bits gives P_lo <= pi <= P_hi, and lo and
   hi are the square roots of P_lo and P_hi rounded down and up to p + 4
   bits (`dyad_sqrt`, by the integer square root, as in Lemma R). Each
   rounding moves an end by at most 2**(-p - 3) of it, and
   sqrt(P_hi) / sqrt(P_lo) <= 1 + 2**(3 - p), so hi - lo <= 2**(4 - p) lo.
2. **The series, 0 < x < 7.** erf(x) = (2 / sqrt(pi)) e**(-x x) S with
   S = sum over k >= 0 of t_k, t_0 = x and t_k = t_(k - 1) 2 x**2 / (2k + 1):
   the product of erf's Maclaurin series with e**(x x), whose terms are all
   positive. The ratio 2 x**2 / (2k + 1) falls with k and is at most 1/2 from
   2k + 1 >= 4 x**2. In fixed point with F = w + 32 + max(0, -top(x))
   fractional bits (so that x 2**F >= 2**(w + 31)),
   L_0 = floor(x 2**F), U_0 = ceil(x 2**F), and L_k = floor(L_(k - 1) R_k),
   U_k = ceil(U_(k - 1) R_k) with R_k = 2 x**2 / (2k + 1) exact: by
   induction L_k <= 2**F t_k <= U_k (the terms are positive). Let n be the
   first index with 2n + 3 >= 4 x**2 and U_n <= 2**-(p + 6) of the lower
   sum so far, sum over k <= n of L_k (at most 2**F S). Every term
   after t_n is at most half the one before, so their sum is below t_n
   (a convergent series of positive terms, each at most half the one before
   and not every one equal to half), and

       sum over k <= n of L_k <= 2**F S <= sum over k <= n of U_k + U_n.

   With E_lo <= e**(-x x) <= E_hi from Lemma X at w bits and step 1's
   sqrt(pi) at w bits, lo = 2 S_lo E_lo / sqrt(pi)_hi and
   hi = 2 S_hi E_hi / sqrt(pi)_lo, S's ends times 2**-F.
3. **The continued fraction, x >= 7.** Laplace's continued fraction

       sqrt(pi) e**(x x) erfc(x) = K = 1 / (x + (1/2) / (x + 1 / (x + (3/2) / (x + 2 / (x + ...)))))

   has partial numerators a_1 = 1, a_k = (k - 1) / 2 for k >= 2, and
   partial denominators x; it converges for x > 0, and as every partial
   numerator and denominator is positive, its value lies between any two
   consecutive convergents (the even ones increase to it and the odd ones
   decrease to it; Cuyt et al., Handbook of Continued Fractions for Special
   Functions, 13.2.20 and Theorem 3.12). The convergents K_n = A_n / B_n,
   from A_(-1) = 1, A_0 = 0, B_(-1) = 0, B_0 = 1 and
   A_k = x A_(k - 1) + a_k A_(k - 2) (and B alike), are exact rationals.
   With n the first index from 2 with |K_n - K_(n - 1)| <= 2**-(p + 6) K_n,
   K lies between K_(n - 1) and K_n, and lo = E_lo K_lo / sqrt(pi)_hi,
   hi = E_hi K_hi / sqrt(pi)_lo, K's ends rounded outward to w bits.
4. **erf and erfc of any x.** erf(0) = 0 and erfc(0) = 1 exactly; erf is
   odd and erfc(-x) = 2 - erfc(x). For 0 < x < 7, erfc(x) = 1 - erf(x) with
   step 2 at w + 80 bits (its width 2**(4 - w - 80)): erfc(x) > erfc(7) >
   2**-75, so the subtraction keeps the relative width within 2**(8 - p).
   For x >= 7, erf(x) = 1 - erfc(x) with step 3: erfc(x) < 2**-74, so
   erf(x) > 1/2 and the difference's ends keep their width. For x < 0, erfc(x) = 1 + erf(|x|),
   in (1, 2).
5. **Past the format.** For x**2 >= 2**21, e**(-x x) is below
   2**-EXACT_LIMIT (Lemma X's saturation point, `exp.md`), so erfc(x) is
   below every format and every factor a format holds, and erf(x) is within
   that of 1: the kernel takes one point beyond every format for erfc's
   magnitude, and for erf the two numbers next to 1 at the precision asked
   for, as it does for tanh (`elementary.c`, `logistic_ends`).

*Proof.* Each step bounds its value from its side: step 1 by Lemma R's
argument; step 2 by the positivity of the terms, the induction on floors and
ceilings, and the geometric bound on the tail; step 3 by the bracketing of
the convergents; and every product and quotient of positive bounds, rounded
outward, by monotonicity.

For the width of step 2, in units of 2**-F: with e_k the distance of L_k
(or U_k) from 2**F t_k, e_0 <= 1 and e_k <= e_(k - 1) R_k + 1, so
e_k <= sum over j <= k of t_k / t_j <= (k + 1) max(1, t_k / t_0): the
terms rise from t_0 while R_k > 1 and then fall, so t_j >= t_0 for every j
up to the largest term, and t_k <= t_j for j past it. The two sums differ
by at most 2 (n + 1)**2 max(1, S / t_0) units plus U_n, which is at most
2 (n + 1)**2 2**-(w + 31) S 2**F, as L_0 = floor(t_0 2**F) >= 2**(w + 31).
The number of terms is bounded: as x < 7, 4 x**2 < 196, so from k = 98 on
each term is at most half the one before, U_(98 + j) <= 2**-j U_98 + 2
with U_98 at most about S 2**F, and the stopping test holds by
j = p + 8: n <= p + 106. With the tail and U_n each at most
2**-(p + 6) S 2**F,
S_hi - S_lo <= (2 (p + 107)**2 2**-(w + 31) + 2**-(p + 5)) S
<= 2**-(p + 4) S for every p up to the cap ((p + 107)**2 < 2**29 there). E and sqrt(pi) contribute Lemma X's 2**(3 - w)
and step 1's 2**(4 - w), and the four outward roundings at w bits
2**(3 - w): hi - lo <= 2**(4 - p) lo. For step 3, K's two convergents are
within 2**-(p + 6) K of each other and the roundings add 2**(1 - w), and
the same factors give hi - lo <= 2**(4 - p) lo. Step 4's subtraction for
0 < x < 7 scales step 2's relative width 2**(4 - w - 80) by at most 2**75,
within 2**(4 - p). []

The continued fraction needs about (p ln 2 / (2 x))**2 / 2 terms, and its
exact convergents grow with each one, so its cost rises fast as x falls;
from 7 it takes about 26 terms at the first precision (p about 146), where
the series below 7 takes at most p + 106. The cap (2**14 bits) bounds both.

### Lemma G: log Gamma

For a dyadic x > 0 and p >= 3, `lgamma_bounds(x, p)` (`special.c`) returns
dyadics lo < log Gamma(x) < hi with hi - lo <= 2**(6 - p) (1 + |y log y|),
y as below: an absolute width, which the kernel's refinement turns into the
relative precision it needs (`Transcendental values`, Finding r; near
log Gamma's zeros it doubles p until the enclosure has a sign).

1. **The shift.** With q = p + 16 and m the least integer >= 0 with
   y = x + m >= max(10, floor(q / 3)), log Gamma(x) = log Gamma(y) - log P with
   P = x (x + 1) ... (x + m - 1), an exact dyadic (P = 1 for m = 0), since
   Gamma(t + 1) = t Gamma(t).
2. **Stirling's series.** For real y > 0 and N >= 1,

       log Gamma(y) = (y - 1/2) log y - y + (1/2) log(2 pi)
                      + sum over k = 1 .. N of B_2k / (2k (2k - 1) y**(2k - 1)) + R_N,

   and R_N has the sign of the next term T_(N+1) = B_(2N+2) /
   ((2N + 2)(2N + 1) y**(2N + 1)) and |R_N| < |T_(N+1)| (the series envelops
   log Gamma on y > 0; Whittaker and Watson, 12.33, Olver, Asymptotics and
   Special Functions, 8.4). The Bernoulli numbers come from the tangent
   numbers T_k, integers (Brent and Harvey's recurrence, 2011):
   B_2k = (-1)**(k - 1) 2k T_k / (2**2k (2**2k - 1)), so each term is an
   integer over an integer times a power of y, enclosed by outward-rounded
   products and quotients at p + 32 bits, and the sum S through N by
   outward-rounded additions. N is the first whose next term's enclosure
   is at most 2**-(p + 8) in magnitude (the least N with
   |T_(N+1)| <= 2**-(p + 8), or one more):
   as |B_2k| < 4 (2k)! / (2 pi)**(2k), the terms fall while 2k < 2 pi y, so
   with y >= q / 3 the bound is reached before they rise again. The value
   lies strictly between S and S + T_(N+1); with S in [s_0, s_1] and
   T_(N+1) in its interval, the bracket is [s_0, s_1] widened on the next
   term's side by that term's interval, and it holds the value strictly
   (each end is at or beyond S or S + T_(N+1), which the value is strictly
   inside).
3. **The logarithms.** log y and log P by Lemma Y, log(2 pi) as ln 2 (Lemma
   Q) plus log pi (Lemma Y at pi's two ends, Lemma M), each at q bits and
   rounded outward; products and sums of the pieces rounded outward. All are
   strict (logarithms of dyadics other than 1 and of pi are irrational; the
   series' bracket is strict).
4. **Width.** Each logarithm is within 2**(2 - q) of itself relative, times
   at most y + 1 or m + 1 for its factor; the series' bracket is 2**-(p + 8)
   wide; so hi - lo <= 2**(6 - p) (1 + |y log y|) for the q chosen.

5. **log Gamma*.** `lgamma_star_bounds(x, p)` returns
   lo < log Gamma*(x) < hi, Gamma*(x) = Gamma(x) e**x x**(1/2 - x) /
   sqrt(2 pi), for a dyadic x > 0: where step 1 needs no shift (m = 0),
   log Gamma*(x) is step 2's sum and remainder alone, without the terms
   (x - 1/2) log x - x + (1/2) log(2 pi), so its bracket, 2**-(p + 8) wide,
   is computed with no large terms to cancel; elsewhere it is
   log Gamma(x) less those terms, each at p + 24 + 2 max(0, top(x)) bits.

For x < 0 not an integer, Gamma's reflection gives
log |Gamma(x)| = log pi - log |sin(pi f)| - log Gamma(1 - x) with f = x -
round(x) (exact, |f| <= 1/2, f != 0). The box pi f, from pi's enclosure
(Lemma M) times f at q bits plus f's leading zeros plus 8, goes to
`cos_sin_range` (Lemma Z over an interval); |pi f| <= pi / 2 and f != 0,
so sin keeps f's sign, and the extra bits keep the box's sin from 0 (a box
that still reached it would report the element undecided). log |sin| at the box's ends, log pi at pi's, and
log Gamma(1 - x) by steps 1 to 3.

### Lemma H: psi and its derivatives

For an integer n >= 0, a dyadic x > 0, and p >= 3, `psi_bounds(n, x, p)`
returns lo < psi_n(x) < hi, psi_0 = digamma and psi_n its n-th derivative
(polygamma(n, x)), with hi - lo <= 2**(6 - p) (1 + |psi_n(y)| + R),
R = n! sum over the shift of 1 / |x + k|**(n + 1) (the shift's own size;
in step 5, n! times the kept terms' magnitudes).

1. **The shift.** psi_n(t + 1) = psi_n(t) + (-1)**n n! / t**(n + 1), so
   with y = x + m, m the least integer >= 0 with
   y >= max(10, floor(q / 3), n + 10) (Lemma G's target, and n + 10 so that the
   series' terms fall from the first for any n), psi_n(x) = psi_n(y) -
   (-1)**n n! sum over k = 0 .. m - 1 of 1 / (x + k)**(n + 1), enclosed
   as in step 2. The recurrence holds off the poles, so for n >= 16 and
   x < 0 not an integer, where step 5 is not taken, the shift is taken from
   x itself in place of step 3's reflection (whose polynomial costs about
   n**2 steps on numbers of about n log n bits) where it is cheaper: for an odd n with
   -x <= n**2 / 4, whose terms are all positive, and for an even n with
   K = floor(-x) <= n / 4 and (n + 1) bits(2K + 3) <= 8192, whose terms on
   the two sides of 0 cancel to about (n + 1) log2(2K + 3) bits at a
   half-integer x. For -1 < x < 0, outside step 4 and where step 5 is not
   taken, the shift is taken from x itself too: its first step,
   psi_n(x) = psi_n(1 + x) + (-1)**(n + 1) n! / x**(n + 1), carries the
   term that dominates near 0, and at x = -2**-k that term is an exact
   dyadic, a point of every coarser rounding grid, which the shift's sum
   keeps exactly where step 3's cot(pi f) would lose it. A term with
   x + k < 0 is 1 / |x + k|**(n + 1) with the sign (-1)**(n + 1).
2. **The asymptotic series.** For real y > 0,

       psi_0(y) = log y - 1 / (2 y) - sum over k = 1 .. N of B_2k / (2k y**(2k)) + R_N,
       psi_n(y) = (-1)**(n + 1) [ (n - 1)! / y**n + n! / (2 y**(n + 1))
                  + sum over k = 1 .. N of B_2k (2k + n - 1)! / ((2k)! y**(2k + n)) ] + R_N   (n >= 1),

   Euler and Maclaurin's formula for (-1)**(n + 1) n! zeta(n + 1, y) and for
   psi_0, whose remainder after N terms has the sign of the next term and
   is smaller in magnitude (the series envelops psi_n on y > 0, as
   Stirling's does: Olver, 8.4; DLMF 5.15.8 and 5.15.9). N is the least
   with |T_(N+1)| <= 2**-(p + 8) s, s = 1 for n = 0 and (n - 1)! / y**n,
   psi_n(y)'s leading term, for n >= 1; the terms, the sum, and the bracket
   are enclosed as in Lemma G (the coefficient B_2k (2k + n - 1)! / (2k)!
   is (-1)**(k - 1) T_k Q_k / (2**2k (2**2k - 1)), with
   Q_k = 2k (2k + 1) ... (2k + n - 1) an integer), and the shift's sum by
   outward-rounded reciprocals of (x + k)**(n + 1) times n!; log y
   (n = 0) by Lemma Y. The terms' ratio is about (2k + n)**2 / (2 pi y)**2,
   so with y >= n + 10 they fall while 2k + n < 2 pi y, and with
   y >= q / 3 they reach the bound before they rise (the kernel stops with
   an internal error if they rose first).
3. **The reflection**, for x < 0 not an integer: psi_n(1 - x) +
   (-1)**(n+1) psi_n(x) = (-1)**n pi d**n/dx**n cot(pi x), that is

       psi_n(x) = (-1)**n psi_n(1 - x) - pi**(n + 1) P_n(cot(pi f)),

   with f = x - round(x) as in Lemma G (cot has period 1) and P_n the
   polynomial with d**n/dz**n cot z = P_n(cot z): P_0(c) = c and
   P_(n+1)(c) = -(1 + c**2) P_n'(c), integer coefficients. cot(pi f) =
   cos / sin over the box of Lemma G's reflection (the hull of the four
   quotients of the cos and sin boxes), at w = p + 16 + 8 n bits; the
   polynomial is evaluated by Horner's rule in interval arithmetic over
   cot's box, times pi**(n+1)'s box, each operation rounded outward.
4. **Half-integers, an even n.** At x = -K - 1/2 (K >= 0 an integer),
   psi_n(x) = psi_n(1 - x) = psi_n(K + 3/2), enclosed by steps 1 and 2:
   with x = h + s, h a half-integer, cot(pi x) = -tan(pi s) is odd in s, so
   its derivatives of even order vanish at s = 0, and step 3's identity
   leaves psi_n(1 - x) - psi_n(x) = 0. (In step 5's sum the terms at
   -(j + 1/2) and j + 1/2, j = 0 .. K, cancel exactly, n + 1 being odd.)
   This comes before step 5, whose sum cancels there to about
   (n + 1) log2(2K + 3) bits.
5. **The partial fractions, n >= 16, x < 0 not an integer.**
   psi_n(x) = (-1)**(n + 1) n! sum over k >= 0 of 1 / (x + k)**(n + 1)
   (DLMF 5.15.1; it converges for n >= 1 off the poles). With K = floor(-x),
   u = x + K + 1 and v = 1 - u in (0, 1), the terms are 1 / (u + j)**(n + 1)
   for j >= 0 and (-1)**(n + 1) / (v + j)**(n + 1) for j = 0 .. K. With
   t = max(1, ceil((p + 8) / n)) and T = 2**t, where t <= 10 (at most about
   2**11 terms; otherwise steps 1 and 3), the terms of base at most T are
   summed, each by outward-rounded reciprocals of the base's power, its
   products rounded outward, into [A_lo, A_hi]. Each side's rest, terms
   of bases b_0 + i (i >= 0) with b_0 > T, lies strictly between 0 and
   b_0**-(n + 1) + the integral of s**-(n + 1) over s >= b_0, below
   B = T**-(n + 1) + T**-n / n, as the terms fall strictly. So the sum lies
   strictly in (A_lo, A_hi + 2B) for an odd n, both rests positive, and in
   (A_lo - B, A_hi + B) for an even n, the v side's rest negative; then
   times n!, exact, with the sign (-1)**(n + 1). The leading term is at
   least 2**(n + 1), as min(u, v) <= 1/2, and n t >= p + 8 puts 2B below
   2**-(p + 8 + n) times it, so the width is as stated.
6. **Poles and limits** are the operations' special values, not this
   lemma's.

*Proof of Lemmas G and H.* The identities are Gamma's recurrence and
reflection, their logarithmic derivatives, and the enveloping property of
Stirling's series and of psi_n's asymptotic series for real positive
arguments (each remainder is a positive multiple, at most 1, of the first
omitted term; Olver, Asymptotics and Special Functions, chapter 8, 4).
The tangent numbers are made afresh in each call (an integer recurrence,
cheap beside the series, and no table shared between worker threads).
Every bound is taken from its side: the series' bracket, Lemmas Y, Q, M,
and Z's enclosures, and outward rounding; every enclosure is strict:
each total adds closed enclosures to at least one strict piece (the series'
bracket for x > 0, and log Gamma(1 - x) or psi_n(1 - x), so bracketed, in
a reflection, and the rests' strict bounds in the partial fractions), and a
sum with one strictly enclosed term is strictly enclosed. The
widths add as stated: each piece is computed at q = p + 16 bits and the
pieces' magnitudes are those in the bounds. []

### Lemma I: the regularized incomplete gamma functions

For finite dyadic a and x with x != 0, a not an integer <= 0, and a an
integer >= 1 where x < 0, and p >= 3, `igamma_bounds(q, a, x, p)`
(`igamma.c`) returns lo < v < hi for v = P(a, x) (q = 0) or
Q(a, x) = 1 - P(a, x) (q = 1), or reports |v| beyond 2**LIMIT or below
2**-LIMIT with v's sign. P(a, x) = x**a e**(-x) sum over k >= 0 of
x**k / Gamma(a + k + 1) (DLMF 8.7.1; x**-a P is entire in a and x, so P is
real for every a when x > 0 and for an integer a when x < 0). Intervals are
rounded outward at w = p + 72 + 2 top(|a|) + top(|x|) bits (room for the
logarithms' magnitudes and up to 2**22 terms); log Gamma by Lemma G, logs by
Lemma Y, exponentials by Lemma X. Every step counts terms, head terms, and
recurrence steps against the work cap of 2**22, and no finite element
reaches it: steps 1 and 2 (a > 0) hand an element to step 6 where Temme's expansion costs less than their own work, estimated
before any (`temme_cost`), and wherever they would pass the cap; steps 3
and 4 decide by their far bounds every element that would pass it (shown
in each). The count stays as a guard: past it an element would raise
`ReferenceUnavailableError`.

1. **Q by the continued fraction, x >= max(49, a + 1).** Legendre's
   fraction (DLMF 8.9.2) gives, for 0 < b < 1 and x > 0,
   Gamma(b, x) = e**(-x) x**b K with
   K = 1 / (x + (1 - b) / (1 + 1 / (x + (2 - b) / (1 + 2 / (x + ...))))):
   partial numerators 1, 1 - b, 1, 2 - b, 2, ..., denominators x, 1, x, 1,
   ..., all positive, so K lies strictly between consecutive convergents,
   which are exact (as Laplace's in Lemma D, 3), and the fraction is
   stopped once |K_n - K_(n-1)| <= 2**-(p + 6) K_n. With
   Gamma(c, x) = e**(-x) x**c R(c): b = a for a < 1 (any negative
   non-integer a too, whose numerators k - a are positive), R(b) = K; for
   a >= 1, b = a - ceil(a) + 1 in (0, 1], R(1) = 1 / x (Gamma(1, x) =
   e**(-x)), and R(c + 1) = (c R(c) + 1) / x from Gamma(c + 1, x) =
   c Gamma(c, x) + x**c e**(-x): positive terms, so the relative width grows
   only by the roundings, a - b steps. For every a > 1 the bounds
   x**(a - 1) e**(-x) <= Gamma(a, x) <= x**a e**(-x) / (x - a + 1)
   (DLMF 8.10.1, x > a - 1; strict for a > 1) come first, and decide Q
   below 2**-LIMIT (P within it of 1). Otherwise, from a = 2**22 the steps
   pass the work cap, and step 6 takes the element at once; from a = 2**16
   they are weighed before any work against step 6's cost T in series
   terms, IG_TEMME_BASE + IG_TEMME_SQUARE N**2 for its N terms (step 6), a
   step counting as half a term, and step 6 takes the element where
   a > 2 T; and where the steps and the fraction's terms together pass the
   cap (counted before the recurrence runs), step 6 takes the element.
   For a < 0 the fraction converges in few terms however large |a| is: its
   even part has partial numerators k (k - a) over denominators
   x + 2k + 1 - a, ratios about k / |a|.
   Then
   Q = sign(Gamma(a)) exp(a log x - x - log |Gamma(a)|) R(a), at any
   magnitude (no 1 - P; step 5 decides the far ones), and P = 1 - Q. Q's size is what needs this: Q far
   below the output's range (Q(1, 20000) is about 2**-28,800) is stored to
   full relative precision, which 1 - P cannot reach within the cap. The
   fraction converges quickly from 49 (tens of terms at the first
   precision).
2. **P by the series, a > 0, x > 0, elsewhere.** P = e**L S,
   L = a log x - x - log Gamma(a + 1), S = sum t_k, t_0 = 1,
   t_k = t_(k-1) x / (a + k): positive terms, which fall once a + k > x.
   Summed through the first k with a + k + 1 > x and
   t_k r / (1 - r) <= 2**-(p + 6) S_k, r = x / (a + k + 1); every later
   ratio is smaller, so the tail lies strictly between 0 and t_k r / (1 - r),
   and S strictly in [S_k, S_k + t_k r / (1 - r)]. Q = 1 - P.
   For x < a + 1 and a >= 2**16, before any term, the series' terms are
   estimated as k = sqrt(d**2 + 2 x (p + 6) log 2) - d, d = a - x (t_k is
   about e**(-(k d + k**2 / 2) / x)), and step 6 takes the element where
   k exceeds its cost T, compared exactly as x (p + 6) 45/32 > T (T + 2 d)
   (45/64 > log 2). For x < a + 1 every ratio is at most x / (a + 1), so
   1 < S < (a + 1) / (a + 1 - x), and log P lies strictly in
   [L, L + log((a + 1) / (a + 1 - x))]: where that lies below -IG_FAR, P is
   decided below 2**-LIMIT (step 5) before any term. The cap is then
   checked before the first term, for the series at any c > -1 with
   x < c + 1 (step 3's tail too): every ratio x / (c + k) is below 1, so the
   largest term is t_0 = 1 and S_k <= k + 1. With N the terms the cap
   leaves, for k <= N, t_k >= t_N >= e**(-(N (c - x) + N (N + 1) / 2) / x)
   (log u <= u - 1 at u = (c + j) / x) and r / (1 - r) =
   x / (c + k + 1 - x) >= x / (c + N + 1 - x), so the test, which needs the
   exact t_k r / (1 - r) <= 2**-(p + 6) S_k (its interval form is stricter),
   fails at every k <= N when
   N (c - x + (N + 1) / 2) / x < log(x / (c + N + 1 - x)) + (p + 6) log 2 -
   log(N + 1). The kernel checks this with 11/16 < log 2 and
   log(N + 1) < 16, its roundings directed so that any precision is safe,
   and where it holds, for c = a, step 6 takes the element before any term.
   Ahead of the series it is made from x = 2**29 on, as below that its left
   side exceeds 16383 and its right side stays below 11300 up to the
   precision cap; the series makes it again at every x. Where the series
   reaches the cap anyway, step 6 takes the element during it; in step 3's
   tail the element raises. As the check only gets stricter as p grows, no
   refinement would have passed. For x >= c + 1 the series runs only for
   x < 49 (step 1 takes the rest), where it takes few terms. Q's
   cancellation is absolute: Q is small here only for tiny a (Q is about
   a E_1(x)), and the kernel's refinement doubles p until Q's rounding is
   decided.
3. **a < 0 not an integer, x > 0, x < 49.** First the bounds: for a < 1,
   t**(a - 1) falls and is at least x**(a - 1) e**((a - 1)(t - x) / x) on
   t >= x, so x**a e**(-x) / (x + 1 - a) <= Gamma(a, x) <= x**(a - 1)
   e**(-x), and Q = Gamma(a, x) / Gamma(a) has Gamma(a)'s sign,
   (-1)**ceil(-a). Where they put |Q| beyond 2**LIMIT (P = 1 - Q with the
   other sign) or below 2**-LIMIT (P within it of 1, enclosed as
   [1 - 2**-(p + 8), 1] or [1, 1 + 2**-(p + 8)] on Q's other side), the
   value is decided (a = -2**51 + 0.5 without its head). Otherwise
   P = x**a e**(-x) (head + h_K S'): h_0 = 1 / Gamma(a + 1) with its sign,
   h_k = h_(k-1) x / (a + k), the head the K = floor(-a) terms
   h_0 .. h_(K-1), and S' step 2's positive series at a + K in (-1, 0)
   (its terms x**j / ((a + K + 1) ... (a + K + j))). Q = 1 - P. The head
   and the tail pass the work cap only for K > 2**22 - 2**14 (the tail's
   ratios x / (a + K + j) are below 1/2 from j = 98, and its test then
   needs at most p + 8 more terms), that is |a| > 4.17e6; for a of any
   format, whose fractional part is at least its last place, the bounds'
   lower end of log |Q| there is at least
   |a| (log |a| - 1 - log 49) - log(x + 1 - a) - 75 > 4e7 > IG_FAR
   (-log |Gamma(a)| = log Gamma(1 - a) + log |sin(pi a)| - log pi), so |Q|
   has been decided beyond 2**LIMIT before the head.
4. **x = -t < 0, an integer a >= 1.** P = (-t)**a / Gamma(a) S with
   S = sum t**k / (k! (a + k)), the integral of s**(a - 1) e**(t s) over
   [0, 1], all terms positive. First the bounds
   e**(t a / (a + 1)) / a <= S <= e**t / a (Jensen's inequality on the
   Beta(a, 1) weight a s**(a - 1), whose mean is a / (a + 1), and e**(t s) <= e**t) decide |P| beyond 2**LIMIT or
   below 2**-LIMIT as in step 3; otherwise the series, summed through a k
   with r = t / (k + 1) <= 1/2 and tail u_k r / (1 - r) <= 2**-(p + 6) S_k
   (each later ratio u_(j+1) / u_j = t / (j + 1) (a + j) / (a + j + 1) is
   below r), and P = (-1)**a exp(a log t - log Gamma(a)) S. Q = 1 - P.
   Where t <= (a + 1) / 2 and 2 t > p + 8 (the series takes more than 2 t
   terms, the form here at most p + 7), S = e**t M / a with
   M = M(1, a + 1, -t) = sum over k of (-1)**k u_k,
   u_k = t**k / ((a + 1) (a + 2) ... (a + k)): S = M(a, a + 1, t) / a, as
   (a)_k / (a + 1)_k = a / (a + k), and Kummer's transformation (DLMF
   13.2.39) gives M(a, a + 1, t) = e**t M(1, a + 1, -t). The terms fall
   strictly, by t / (a + k + 1) <= 1/2, so M lies strictly between
   consecutive partial sums (Leibniz) and M > 1 - t / (a + 1) >= 1/2; it is
   summed until a term is at most 2**-(p + 6) of the lower sum, and
   P = (-1)**a exp(a log t - log Gamma(a) + t - log a) M. Where t >= 2 a,
   the finite form takes a terms in place of more than 2 t:
   Q(a, -t) = e**t E with E = e_(a-1)(-t) = sum over k < a of (-t)**k / k!
   (`regularized_gamma.md`, The value). Its terms T_k grow by t / k >= 2
   from k = 1 to a - 1, so the alternating sum has the last term's sign,
   (-1)**(a - 1), with |E| >= |T_(a-1)| - |T_(a-2)| >= |T_(a-1)| / 2, while
   the terms' magnitudes sum to at most 2 |T_(a-1)|: the outward roundings of
   E's sum lose at most 2 bits against |E|, and E is summed 8 bits wider.
   |T_(a-1)| = t**(a - 1) / (a - 1)! >= 1, so |Q| >= e**2 / 2 > 3, and
   P = 1 - Q has Q's other sign with |Q| / 2 < |P| < 3 |Q| / 2: no
   cancellation, and P is beyond 2**LIMIT where Q is, which step 5 decides
   from log |Q| = t + log |E| (Q's logarithm past IG_FAR puts |Q| above
   1.68 2**LIMIT, so |P| > |Q| - 1 is past 2**LIMIT too). The enclosure is
   strict: e**t's is (Lemma X), times E's closed one, which lies apart from
   0. It takes a - 1 terms, and a <= t / 2 < 2**20 there, as the bounds
   below decide every t >= 2**21. The series of the
   other case takes at most 2 t + p + 8 terms (from k = 2 t each is at most
   half the one before, and u_(2t) <= S), so it passes the work cap only
   for t > 2**21 - 2**14, and only where t > (a + 1) / 2; there the bounds'
   lower end of log |P|, a log t - log Gamma(a) + t a / (a + 1) - log a, is
   at least t a / (a + 1) + a (1 - log 2) - 1 - log a >= t / 2 - 2 > IG_FAR
   (log Gamma(a) <= a log a - a + 1 for a >= 1, and log(t / a) >= -log 2
   for t > a / 2), so |P| has been decided beyond 2**LIMIT.
5. **The magnitude.** Q of step 1, P of step 2, step 4's finite form, and the
   derivative below are e**L times a positive factor R, S, |E|, or 1 (with a
   sign); where L plus the factor's
   logarithm lies wholly beyond IG_FAR = 726818 > LIMIT log 2 (or below its
   negative), the value is beyond 2**LIMIT (below 2**-LIMIT), decided without
   forming e**L, whose exponent may pass every dyad's; P = 1 - Q (Q = 1 - P)
   is then far with the other sign, or within 2**-(p + 8) of 1 on the far
   value's other side. A value whose interval lies wholly beyond 2**LIMIT or
   below 2**-LIMIT is reported so, with its sign; one that crosses either
   bound is refined.
6. **Temme's expansion, a > 0, x > 0, where steps 1 and 2 hand the
   element over.** The smaller side V, Q for x >= a and P for x < a, is
   e**(-z**2) m with z = |eta| sqrt(a / 2) and m the factor of
   `regularized_gamma.md` (Temme's expansion), whose theorem, remainder
   bound, and enclosures are proved there; step 5's test on -z**2 + log m
   decides V below 2**-LIMIT, and the other function is 1 - V (within
   2**-LIMIT of 1, below, where V is far). Its terms are capped at 1024,
   which reach 8800 bits at a = 2**22 and the precision cap from a = 2**30;
   past them `temme_cost` finds no N, and below a = 2**22 steps 1 and 2 keep
   the element; from 2**22 it raises, as at the precision cap.

For P's derivative in x, D = x**(a - 1) e**(-x) / Gamma(a) (x > 0, with
Gamma(a)'s sign) or (-t)**(a - 1) e**t / Gamma(a) (x = -t < 0, an integer
a >= 1, with the sign (-1)**(a - 1)), `igamma_derivative_bounds` encloses
exp((a - 1) log t - x - log |Gamma(a)|) with step 5's magnitudes.

*Proof.* The identities are DLMF 8.7.1, 8.8.1 (the recurrence), and 8.9.2,
and for step 4 the substitution s = u / x in the integral of u**(a - 1)
e**(-u), with Kummer's transformation and Leibniz's bound for its
alternating form; Legendre's fraction has positive elements for b < 1, so its
convergents bracket it (Cuyt et al., Handbook of Continued Fractions for
Special Functions, Theorem 3.12, as in Lemma D); the series' tails are
geometric bounds of positive terms with falling ratios; the bounds of step
1 integrate x**(a - 1) < t**(a - 1) < x**(a - 1) e**((a - 1)(t - x) / x)
over t > x, for a > 1 (log u < u - 1 for u > 1), times e**(-t); those of
steps 3 and 4 are monotonicity and Jensen's inequality. Every enclosure is strict:
each value is a sum or product with one strictly enclosed factor (the
fraction's bracket, a series' tail, or a transcendental exponential or
logarithm of a dyadic other than 0 or 1), and outward rounding keeps it so.
Step 6 rests on the theorem of `regularized_gamma.md` (Temme's expansion).
The widths shrink to 0 as p grows, for a fixed element (step 6's as its
terms rise with p), so the refinement ends unless the value is itself a
grid point or the cap comes first. []

### Lemma P2: powers

**Real powers.** For finite dyadic x != 0 with |x| != 1, finite dyadic
y != 0, `pow_classify` (`power.c`) puts |x|**y in one of four classes, with
|x| = m 2**e (m odd) and y = k / 2**j in lowest terms (j >= 0):

1. **Past every format.** |x|**y beyond 2**(2 LIMIT) or below 2**-(2 LIMIT).
   For m = 1 this is decided exactly from e y; otherwise from y log |x|
   (Lemma Y) refined from 64 bits until it is on one side of
   +-2 LIMIT log 2 (Lemma Q). It never equals either: that would make |x|**y
   a power of two with m >= 3. The value then stands as a point beyond
   every format on its side (Elementwise library functions, Far outside
   the format); twice LIMIT keeps it there after any factor a format holds
   (the derivatives' y and log |x|).
2. **An exact dyadic.** For m = 1, 2**(e y) where e y is an integer. For
   m >= 3 and j = 0, k > 0, m**k 2**(e k) when m's bit length times k is at
   most 12288. For j >= 1, where m is a perfect 2**j-th power r**(2**j) (j
   successive exact integer square roots, possible only while 2**j is below
   m's bit length) and 2**j divides e: r**k 2**(e k / 2**j), within the same
   bound for r.
3. **An exact rational with an odd denominator > 1.** The same with k < 0:
   2**(e k) / m**|k| or 2**(e k / 2**j) / r**|k|. It is not a dyadic, so it
   is neither a grid point nor a midpoint of any binary format; it is
   rounded, compared, and entered exactly (exact division, cross
   multiplication), with no precision cap.
4. **Enclosed.** Every other value: exp(y log |x|) (Lemmas Y and X), with
   log |x| at p + 32 bits (|y log |x|| < 2**21 here, so the exponent's
   absolute error is below 2**-(p + 10)).

*Proof of the classes.* x**y is rational only as stated: for m = 1 it is
2**(e y), irrational unless e y is an integer; for m >= 3, (m 2**e)**(k / 2**j)
is rational exactly when m and 2**e are perfect 2**j-th powers up to the
power k (m odd and 2**e a power of two, so separately), by unique
factorization. The class-4 values are irrational, or rational past the
bound; those last are m**k 2**(e k) or 2**s / m**|k| with m**k odd and
above 2**6144 (m's bit length b >= 2 and b |k| > 12288 give
(b - 1) |k| >= b |k| / 2 > 6144), and the same with r. A format's element
has at most 64 bits, so its grid points and midpoints have at most 64
significant bits. Times the factors a derivative or a complex part adds (y
and g, or |x|, at most 64 bits each), m**k keeps an odd part above 2**6144,
neither a grid point nor a midpoint; 2**s / m**|k| times them, a numerator
with an odd part of at most 2**128, keeps an odd denominator above 1, not a
dyadic. None is a rounding boundary, so the refinement decides it unless the
precision cap comes first. []

**Gaussian powers.** For z = a + b i with dyadic parts, z != 0, and an
integer n:

- z real, imaginary, or with |a| = |b| are the only Gaussian dyadics with a
  power that has a part exactly 0 (z**n real means (z / conj z)**n = 1, so
  z / conj z is 1, -1, i, or -i). There z**n is decided at any n through
  real powers: (x)**n, (i y)**n = y**n i**n, and for z = x (1 + s i),
  s = +-1, (1 + s i)**2 = 2 s i gives z**(2m) = (2 x x)**m (s i)**m and
  z**(2m + 1) = x (2 x x)**m (1 + s i) (s i)**m: each part 0 or
  +-c (2 x x)**m with c = 1 or |x|, classified as above (2 x x is never 1).
- Otherwise z**n is the Gaussian rational (A + B i)**n 2**(e n), with
  conj(z)**|n| / |z|**(2 |n|) for n < 0 (A and B integers of at most b
  bits), formed exactly while |n| (b + 1), or 2 |n| (b + 1) for n < 0, is
  at most 12288: for n > 0 each part is an exact dyadic, and for n < 0 an
  odd denominator stays (below), so the part is enclosed by division at any
  precision. Past the bound each part is enclosed as a complex power
  (Complex powers); for n > 0 a part the first precision leaves undecided
  is then formed exactly while n (b + 1) is at most 2**16.
- For a real dyadic w = k / 2**j, j >= 1, z**w = exp(w Log z) = r**k with r
  the j-th successive principal square root of z: Log(sqrt z) = (Log z) / 2
  because arg z / 2 lies in (-pi / 2, pi / 2], the principal range, and
  exp(k L) = exp(L)**k. z**w is a Gaussian rational exactly when r is
  (k is odd: r = r**(u k + v 2**j) = (z**w)**u z**v by Bezout), and r is a
  Gaussian dyadic exactly when each root is: sqrt(a + b i) =
  sqrt((|z| + a) / 2) + i sign(b) sqrt((|z| - a) / 2), each an exact
  dyadic square root of an exact dyadic. A zero b takes its sign bit as
  the branch's (the root of -t - 0 i is -i sqrt t).

*The integer powers' parts*, off the axes and diagonals (v2(x) is the
power of 2 in an integer x). Write A + B i = g (1 + i)**h u with
g = gcd(A, B), h = 0 or 1 (2 = -i (1 + i)**2 does not divide
A / g + B i / g), and u of odd norm, so u = i**t (c + d i) with c odd and d
even; d != 0 and N(u) = c**2 + d**2 > 1, as z is on no axis or diagonal.

- *n = -m < 0: no part is a dyadic.* z**n = 2**(-e m) W / (g**m 2**(h m)
  N(u)**m) with W = conj((1 + i)**h u)**m. u's parts are coprime, so a prime
  q = 1 (mod 4) divides N(u) and is pi conj(pi), pi dividing u and conj(pi)
  not (else q would divide u). Then pi divides conj(W) but not W (pi divides
  neither conj(1 + i) nor conj(u)). A part X of W has 2 X = W + conj(W) or
  2 i X = W - conj(W), so q dividing X would make pi divide W: q does not
  divide X, and the part's reduced denominator keeps q. It is neither a grid
  point nor a midpoint of any binary format.
- *n > 0: a part is a boundary only through a deep cancellation.* A part is
  P 2**(e n) with P a nonzero integer. A grid point or midpoint of a format
  of at most 64 bits has at most 65 significant bits, so the part is one
  only where |P| < 2**(v2(P) + 65). In (c + d i)**n the part with c**n is
  odd, and the other is d (n c**(n - 1) - C(n, 3) c**(n - 3) d**2 + ...),
  whose later terms each hold at least two more factors 2 than the first
  (C(n, j) = (n / j) C(n - 1, j - 1) with j odd holds at least v2(n) of
  them): its v2 is v2(d) + v2(n). (1 + i) times a Gaussian integer with one
  odd part has two odd parts, and (1 + i)**2 = 2 i, so
  v2(P) <= n v2(g) + floor(h n / 2) + v2(d) + v2(n). With
  |P| = |A + B i|**n |T|, T = cos(n arg z) or sin(n arg z), and
  |A + B i|**2 = g**2 2**h N(u) >= 5 g**2 2**h, a boundary part has
  |T| < 2**(v2(d) + v2(n) + 65) / 5**(n / 2): far below |z**n|. Past the
  bound the first precision decides every part outside its error of a
  boundary; the parts it leaves undecided are formed exactly while
  n (b + 1) is at most 2**16, and refined to the cap past that (the cap's
  `ReferenceUnavailableError` only for a part that is a boundary there).

**Complex powers.** z**w = exp(w Log z) = exp(R) (cos F, sin F) with
R = c log|z| - d arg z and F = d log|z| + c arg z for w = c + d i. A part is
exactly 0 only where F is an exact multiple of pi / 2: with d = 0, on the
positive real axis (F = 0), and for a negative real z and a half-integer w
(cos F = 0, the other part +-|z|**w); with d != 0, at z = -1 or +-i (log|z| =
0) where c arg z is a multiple of pi / 2 (the other part +-exp(-d arg z),
transcendental, Gelfond); and at the integer and dyadic exponents above.
Every other part is enclosed: log|z| (half Lemma Y's log of the exact
a**2 + b**2) and arg z (Lemma K) at p + 48 + top(|c|, |d|) bits, then each
part as sign(T) exp(R + log |T|) for its factor T = cos F or sin F (Lemma Z
over F's narrow interval: the hull of its ends' enclosures widened by half
its width squared) once T excludes 0, so a huge |z**w| is decided past
every format (|R + log|T|| > 2**21) without a huge exponential.

*Proof.* The identities are the principal branch's. For d = 0, F = c arg z:
off the axes and the diagonals tan(arg z) = b / a is rational and not 0 or
+-1, so arg z / pi is irrational (Niven's theorem: tan(q pi) is rational for
rational q only at 0 and +-1) and F is no multiple of pi / 2; on them arg z is
a multiple of pi / 4, and F one of pi / 2 only in the cases named. For
d != 0 a zero part is known only on the unit circle, where F = c arg z. The
enclosures are strict and shrink as p grows. A part the cases above do not
decide is refined to the cap and raises `ReferenceUnavailableError` if
undecided there; no prototype or test input was. []

## The normal standard

Normal accumulation is how ordinary kernels add up a sum. It adds the terms
in index order, or in 2 or 4 SIMD-style lanes (lane i adds the terms
i, i + L, i + 2L, ... in order, then the lanes are combined; softmax's
sums also in 8, 16, or 32, as x86 and 16-bit kernels keep them), in the
accumulator format A, rounding each product and then adding it. Where adding
the next value would overflow, it starts a new partial sum (Lemma O). Its
index-order output is the normal answer.

**Units.** A has precision p, smallest normal value 2**emin and largest
finite value max_A. Every accumulator here rounds to nearest (ties to even
or away): the tolerance model's compute roundings, and every named
algorithm's. A directed rounding is not modeled: past max_A it saturates on
its inward side and toward zero, with an error up to |y| - max_A that no
bound r |y| + a covers, and a saturated partial sum can move the result by
up to the size of the terms. A rounding to nearest moves y by at most
r |y| + a, by Lemma 1: r = 2**-p, and a = 2**(emin - p) (a subnormal result),
or a = 2**emin with flush to zero (a subnormal result may become 0). An
addition of two numbers of A has no absolute part without flush (a subnormal
sum is exact); write a' for its absolute part: 0 without flush, 2**emin with
flush. The overflow threshold Theta_A is the smallest magnitude that can
round to infinity (or NaN, in a format without infinity): max_A plus half an
ulp of max_A (`formats.c`'s `floatfmt_threshold`). The growth factor is
Growth(D) = (1 + r)**D, evaluated rounded up (`errors.c`'s `growth_up`): it
is valid for every D, unlike gamma(D), which needs D r < 1. Units per setting
are computed in `sums.c`'s `sum_bounds_init` and by `attention_tol.c`'s
`acc_units`.

**Notation.** One sum has terms t_1 .. t_n in index order, running sums
s_k = t_1 + ... + t_k, the exact sum s = s_n and mass = sum_k |t_k|. With flush,
moved is the sum of |t_k| over the terms with a factor subnormal in the
compute format (it may be read as zero).

### Lemma S: summation trees

**Statement.** An implementation computes s by a binary tree. Each leaf is a
term: rounded to A, or exact where a fused multiply-add takes it, or 0 where a
flush reads one of its factors as zero. Each internal node adds the computed
values of its two children and rounds once. Each node covers a set of terms;
v_node is the exact sum of those terms. D is the most additions on any path
from a leaf to the root (at most n - 1). If no rounding overflows, the
computed sum s' satisfies

    |s' - s| <= Growth(D) * ( r * (mass + sum over internal nodes |v_node|) + n a + moved + (n - 1) a' ).

**Proof.** A rounded leaf's error is at most r |t_k| + a; a fused leaf has
none; a flushed leaf's error is |t_k|, which moved counts. For an internal
node whose children have errors E_L and E_R (computed value minus exact
value), the node computes fl(L' + R') = L' + R' + d with

    |d| <= r |L' + R'| + a' <= r (|v_node| + E_L + E_R) + a',

so E_node <= (1 + r)(E_L + E_R) + r |v_node| + a'. (A node that merges an
exact term by a fused multiply-add has absolute part a instead of a'; the
term's a is then counted at that node instead of at its leaf, so n a still
covers it.) Unrolled down to the leaves, every leaf's error and every node's
r |v_node| + a' is multiplied by (1 + r) once per addition above it, at most D
times. []

If every term is exactly 0 (mass = 0), every leaf and every addition is exact
and s' = s = 0. A term that differs from a reference term by at most rad
(interval terms, as in the attention backward) has leaf error at most
r |t_k| + a + rad: the same proof holds with v_node the sums of the reference
terms, mass the sum of the actual terms' magnitudes, and the radii added to
moved.

Where the root's rounding is the output's own, the bound is taken before it,
without the root's node and with one addition less on every path (Lemma 3,
The root's rounding).

**Never worse than Lemma 2.** Each |v_node| is at most the mass, so the sum
over the n - 1 internal nodes is at most (n - 1) mass, and the first-order part
is at most Growth(n - 1) n r mass <= gamma(n) mass when n r < 1.

### Lemma B: running sums from block products

Index order's internal nodes are the running sums s_2 .. s_n. Split the terms
after the first into blocks of consecutive terms. For a block j0 < k <= j1
with mass M (the sum of |t_i| for j0 < i <= j1), each running sum inside it
satisfies |s_k| <= |s_j0| + (sum of |t_i| for j0 < i <= k) and
|s_k| <= |s_j1| + (sum of |t_i| for k < i <= j1); the smaller of two numbers is
at most their average, so |s_k| <= (|s_j0| + |s_j1| + M) / 2 and

    sum over j0 < k <= j1 of |s_k| <= (j1 - j0 - 1)(|s_j0| + |s_j1| + M) / 2 + |s_j1|.

For a matrix product, the running sums at block ends are exact integer matrix
products of column blocks of A with row blocks of B, added up block by block.

### Lemma L: lanes

With L lanes, lane i adds the terms i, i + L, i + 2L, ... in order, then the L
lane sums are combined: in order, pairwise (the first ceil(L/2), then the
rest), by folding the upper half onto the lower until one total is left
(lane i joins lane i + h for h = L/2, L/4, ..., 1; with 4 lanes
(T_0 + T_2), (T_1 + T_3), then their sum), or by folding once (h = L/2)
and then joining the L/2 results in order. With a tail, the lanes take
only the whole blocks, the first m = n - (n mod L) terms, and the other
terms are then added to the combined total one at a time, in index order.
This is a summation tree, so Lemma S applies: its internal
nodes are each lane's running sums from its second term on, the
combination's nodes, and with a tail the running sums of index order from
term m + 1 on (each tail addition gives the sum of every term up to it). Each lane is a chain, so Lemma B bounds its running sums
from its sums at block ends, or they are taken exactly (blocks of one term).
The lane totals are exact, so the combination's nodes are exact. A tree with n leaves has at most n - 1 additions on any path,
so Growth(n - 1) serves every order.

A term that is exactly 0 in every implementation (a masked key's, in
attention) adds exactly, x + 0 = x, so the tree with it left out, its parent
replaced by its other child, computes the same value: the bound may take that
tree over the other terms, each keeping its position's lane. With flushing,
x + 0 may give 0 for a subnormal x; x is then the value of a leaf or node of
that tree, whose rounding may flush it itself (Lemma 2, Exact zero terms), so
the tree computes the same value with that flush, which its n a and
(n - 1) a' count. Its internal
nodes are each lane's running sums from its first remaining term's successor
on, and the combination's nodes where both sides hold a remaining term (an
empty lane joins none).

### The normal bound

The normal tolerance bounds index order and lanes 2 and 4 (with every
combination above), and for softmax's sums lanes 8 and 16 as well (combined in
order and folded) and the trees of the kernels in a narrower format
(`logsumexp.md`, The sum), at once: it is Lemma S with Growth(n - 1) and the largest of
their node sums. Per output element it takes, for each order, an integer
N >= 2 (mass + sum of |node|):

- The product kernel (`csrc/product.c`: matmul, gemm and the operations on
  matmul's product) and the attention kernels take every node exactly, so
  N = 2 (mass + sum of |node|). Index order's nodes are its running sums
  s_2 .. s_n; lanes L's are each lane's running sums from its second term on,
  and the combination's nodes, from the exact lane totals (the largest of the
  three combinations). This is Lemma B with blocks of one term.

The bound is then

    B = Growth(n - 1) ( r N / 2 + n a + moved + (n - 1) a' ),

computed exactly as one integer at a unit fine enough to hold the constant
part exactly (`csrc/sums.c`; the growth factor's multiple of moved and the
threshold are rounded up and down respectively).

### Lemma O: overflow-safe slots

**The algorithm.** Pass 1 goes through the rounded terms in index order with
one current partial sum: if adding the next value gives a finite rounded
result, keep it; otherwise close the current partial sum and start a new one
with the next value. Each later pass does the same with the previous pass's
partial sums, in order, until one value remains. A pass that merges nothing
ends with +inf or -inf (the sign of its values).

**(a) No inf or NaN from finite terms,** except that stopping result: a sum is
kept only when its rounded value is finite. If a rounded term itself
overflows, every implementation that rounds it overflows.

**(b) It ends.** Two values of opposite sign, or a zero, have a sum no larger
in magnitude than the larger of the two, so its rounding cannot overflow and
they merge. So a pass merges at least once, or all its values have one sign
and every neighbouring sum reaches Theta_A; then it stops. Each merge lowers
the count by one.

**(c) Finite whenever the exact sum leaves room.** Let B_any be Lemma S's
bound with every |v_node| replaced by the mass and D = n - 1 (it holds for any
tree, so for whatever the passes have merged so far). A pass that stops has
values of one sign whose total reaches Theta_A in magnitude, and that total is
within B_any of s, so |s| >= Theta_A - B_any. So if |s| + B_any < Theta_A, the
result is finite.

**(d) Its bound.** Every addition merges two values covering adjacent ranges
of terms, so the computation is a summation tree with depth at most n - 1, and
Lemma S applies.

**(e) When no slot can open.** If mass + B < Theta_A, with B the normal bound
above, no rounding of index order or of the lanes can overflow: each value
such an order rounds has magnitude at most |v_node| + E_L + E_R (or a term's
|t_k|), and |v_node| <= mass while E_L + E_R <= B (they are disjoint parts of
the unrolled sum). So index order never opens a slot, and the normal bound
holds. No normal order overflows then, so Lemma A's bound, which holds for
every order that does not overflow, holds for them too: the normal tolerance
may take the smaller of B and Lemma A's bound, the intersection of two
intervals centered on s (matmul and gemm do).

**(f) Otherwise**, the normal tolerance is Lemma A's bound, which covers
every tree that does not overflow (the slots' tree and every lane order among
them), so every finite output. By (a), normal accumulation gives inf or NaN
only where a rounded term overflows, with that term's sign (NaN where terms
of both signs can), or where its last pass stops because the final value
reaches Theta_A, on the side where s + B_any or -s + B_any does. These are
its flags. A term's values are bounded by its factors' products at their
ends, each factor anywhere within its radius where the input is an earlier
result (Results as inputs; `product_terms`).

**(g) A side's reach.** Rounding and addition are monotone, so in any tree of
roundings over the terms, replacing each negative term by 0 can only raise a
node: a positive node value is at most that node's value over the positive
terms alone. There every value is at least 0, a rounded term at most
(1 + r) t + a and an addition at most (1 + r)(x + y) + a', so every node is
at most Growth(n - 1)((1 + r) side + n a + (n - 1) a'), side the sum of the
positive terms' largest values (each factor anywhere within its radius); and
at most side + B_any, every node being within B_any of its exact partial
sum. The same holds for the negative terms. A node over one nonzero term is
that term's rounded value (adding 0 is exact), below Theta_A unless the term
itself reaches Theta_A. So one sign's finite terms reach Theta_A together only
where at least two are nonzero and both bounds reach it (`side_reaches`). This
holds for every tree, so for index order, the lanes and the slots' passes as
for any order. For a fixed order, a subtree is a range of terms, and the bound
over that range alone holds for its nodes (`order_sides`).

### Lemma A: any order without overflow

Lemma 2 requires that no partial sum can overflow. For an implementation
that does not overflow, its proof holds without that requirement, and more:
each value an addition rounds has magnitude below Theta_A, so each addition
moves it by at most r Theta_A + a'. So

    |s' - s| <= min( gamma(n) mass + n a (1 + gamma(n)) + moved,
                     Growth(n) (r mass + n a + moved + (n - 1)(r Theta_A + a')) ),

the first form Lemma 2's (with R = 2n - 1 and eta = 2**emin with flush, as
there; it needs n r < 1), the second finite even when the mass exceeds max_A
(it needs Theta_A). Such an implementation exists when |s| + B_any < Theta_A
(Lemma O (c)). The bound holds for every order that does not overflow, so it
is the any-order tolerance in every case. Where s + B_any (or -s + B_any)
reaches Theta_A, the final value may overflow on that side, which sets that
side's flag (example: float32 terms [max_f32, 2**103, -2**78], exact sum
max_f32: every order gives inf, so no finite output occurs, and the +inf flag
is set). A term that rounds past Theta_A on its own gives every
implementation that rounds it an infinity (Lemma O (a)), so its side is a flag
too. An order whose partial sums overflow while the exact value is finite and
no term overflows on its own is outside the standard and sets no flag; where
an infinity occurs anyway, the infinities rule (Results as inputs) covers what
the partial sums meet. `csrc/sums.c` computes it (`sum_bounds_any_order`).
If every term is exactly 0 (mass = 0) and a flush moves nothing, every
addition in every order is exact and s' = s = 0, as in Lemma S. Where the
root's rounding is the output's own, the bound is taken before it, with
D - 1 roundings below the root (Lemma 3, The root's rounding).

### Lemma U: exact terms

**Statement.** Let every term t_k enter the sum exactly, never rounded on its
own: a value of the accumulator's format A, as x_k * 1 is in a sum when A
holds the input format, or an exact value that the model does not round,
which A need not hold (`add`'s terms with a = 1 or -1, `add.md`). Then Lemma S
holds without its leaf errors:

    |s' - s| <= Growth(D) * ( r * sum over internal nodes |v_node| + moved + (n - 1) a'' ),

with a'' = a' where every term is a value of A, and a'' = a otherwise; and
Lemma 2 holds with D <= n - 1 and R = 0 when every term is a value of A
without flushing, R <= n - 1 otherwise.

**Proof.** Lemma S's proof bounds a rounded leaf's error by r |t_k| + a. No
term is rounded on its own here (a value of A rounds to itself in any case),
so that error is 0; a fused multiply-add that takes x_k * 1 adds x_k exactly,
which is an addition node. The rest of the proof is unchanged, except for the
absolute part of an addition: of two values of A it is a' (a subnormal sum is
exact without flushing), but an addition that takes a term that is not a
value of A rounds an exact value that need not be a multiple of A's subnormal
spacing, so its absolute part is a (Lemma 1), at most one per addition. In
Lemma 2, no term is rounded on its own, so D <= n - 1, the height of a tree
with n leaves. Every rounding is one of the n - 1 additions; its h is 0
when it adds two values of A without flushing (Lemma 2's argument), and
otherwise it counts. []

The code takes N >= 2 (mass + sum |v_node|) from the running sums and uses
N - 2 mass, which is at least 2 sum |v_node| (`csrc/sums.c`, `sum_bounds`'s
exact terms; `TERMS_EXACT` where A need not hold the terms, with a'' = a and
R = n - 1). Sums whose terms are input values use it: `sum`, and `add`
with a = 1 or -1 (`sum.md`, `add.md`).

### Lemma F: few terms

**Statement.** Let an element have exact inputs, no flushing (With flushing
below says where a flush leaves it unchanged), and at most two
nonzero exact terms t_1, t_2 in each part (a term with an exact zero factor is
exactly 0). An implementation that performs only some of the model's
roundings to the compute format C, computing the others exactly, is correct:
the reference itself performs none of them. Write r_k for fl(t_k). Every
such implementation, the model's own included, computes one of

    fl(t_1), t_1                                                (one term),
    fl(r_1 + r_2), fl(t_1 + r_2), fl(r_1 + t_2), fl(t_1 + t_2),
    r_1 + r_2, t_1 + r_2, r_1 + t_2, t_1 + t_2                  (two terms),

each fl rounding to nearest in C with ties to even or away (Units; each
rounding may take either), and then rounds it to the output format O. So the
largest distance from the reference output among these values rounded to O
is the exact worst case, and the reference, t_1 or t_1 + t_2 rounded to O, is
among them.

**Proof.** In the model, a product is rounded to C on its own or merged by a
fused multiply-add, and each addition of two values is rounded to C; an
implementation may leave out any of these roundings. A term that is exactly 0
is 0 in every implementation, and adding 0 to a value is exact. With one
nonzero term there is no addition: the only rounding is the product's,
fl(t_1), since a fused multiply-add with a zero addend rounds the same
product, or none, which leaves t_1. With two, each product enters the one
addition rounded (r_k) or exact (merged by a fused multiply-add, or its
rounding left out), and the addition is rounded or exact; addition is
commutative, so these are all the cases. Rounding to nearest with a given tie
rule is a function, so each case and choice of tie rules gives one value, and
the output is that value rounded to O. []

Where the model rounds no term on its own (Lemma U's exact terms), the
implementations' cases are those with r_k = t_k: fl(t_1 + t_2) and t_1 + t_2
for two terms, and for one, fl(t_1), the addition of t_1 and an exact 0
rounded in C, and t_1. `multiply.md` says how `multiply` and `add` apply it.

**With flushing.** The statement holds with flush to zero too, for an
element where no flush can act: every nonzero factor is at least its R1
threshold (Flush to zero between formats), every nonzero t_k is at least
C's smallest normal number 2**e, and every nonzero value in the list above
is at least max(2**e, t(O)). Proof: a flush changes a computation only by
reading an input below its R1 threshold as zero, by flushing a rounding to
C whose result is tiny (Lemma 1's flushing case: the exact value below 2**e
on ARM, its rounding to C's precision with no exponent limit below 2**e on
x86), or by R2, a value below t(O) before the rounding to O. No factor is
below its threshold, so every implementation reads the inputs as they are
and forms the same t_k. The values a rounding to C takes are the t_k and the
unrounded sums of the list, and 2**e is a value of C, so a rounding of a
value at least 2**e in magnitude gives at least 2**e in magnitude (rounding
is monotone), whether its precision has an exponent limit or not: neither
test marks it tiny, and a zero is not flushed. The values the rounding to O
takes are the list's, none nonzero below t(O), so R2 does not act. So every
implementation computes as it does without flushing, and the list holds its
value. Where a factor, a term, or a value of the list is below its
threshold, the flush's radius stays: the general bound with flushing
applies (Lemma 2's moved terms, Lemma 1's flushing case, R2).

### Lemma V: one rounded value

**Statement.** Let an operation's model, on exact inputs and without
flushing, be one value v rounded to the compute format C and then to the
output format O (a quotient, a square root, a sum divided by a count), where
v is known exactly or decided exactly against every value and midpoint of C
and O. An implementation either makes the rounding to C or leaves it out, so
its output is

    fl_O(fl_C(v))    or    fl_O(v),

the rounding to C to nearest with ties to even or away (Units), and the
rounding to O as the operation's `rounding` says. The largest distance from
the reference, fl_O(v), to these values is the exact worst case. Where C is
O and `rounding` is to nearest, the cases equal the reference, and the
tolerance is 0, at every v that is not a midpoint of two values of O.

**Proof.** The model has one rounding before the output's, and rounding to
nearest with a given tie rule is a function, so there is one value for each
choice: rounded with either tie rule, or not rounded. Each is then rounded to
O. With C equal to O, fl_C(v) is a value of O, so rounding it again changes
nothing, and a v that is no midpoint has one nearest value whatever the tie
rule: both cases are that value, which is the reference. []

A step that rounds an input before it is used (an integer converted to a
float format) doubles the cases: the input as given, or rounded. Where v can
overflow C's threshold the case is an infinity (NaN in a C without infinity,
Lemma 3), whose flag is set. With flushing, Lemma 1's flushing case adds a
zero of the value's sign where the value is below C's smallest normal number,
tested before the rounding or after it, and R2 adds one where the value
before the rounding to O is below t(O) (Flush to zero between formats).

### Lemma E: the normal answer

`normal(compute=None, flush_to_zero=False)` emulates the normal standard in
index order, with the overflow-safe slots, in exactref's emulation of the
accumulator format A (`emulate.c`), for every accepted float format (at most
64 bits wide, so at most 62 bits of precision): a finite value is a sign and
sig 2**e with sig below 2**p, and each operation rounds its exact result once
to A as IEEE 754 defines it, to nearest (ties to even or away), an overflow
giving an infinity (NaN in a format without one):

- A product of two values: the significands' product is exact in two words
  (below 2**124), then rounded.
- A sum of two values, each significand moved up to p bits: when their units
  are at most p + 3 apart, the larger's significand moved up by the gap
  (below 2**(2p + 3) <= 2**127) and the smaller's added or subtracted are
  exact in two words, then rounded. Otherwise the smaller lies below an
  eighth of the larger's unit (it is below 2**p times its own unit, more than
  p + 3 bits lower): the larger with three guard bits (p + 3 <= 65 bits, in
  two words), less one guard unit when the signs differ, and a sticky bit
  standing for a fraction of a guard unit, round as the exact sum does, since
  no rounding boundary of A lies strictly between them.
- A sum of a value and an exact product of two values, rounded once (a fused
  multiply-add, as the named algorithms' `run` with exact products adds each
  term; `fused_add`): the product's significand has at most 128 bits, and the
  value's fits one word (a value of A, or an exact term below). Let big
  be the operand with the higher top and G = min(big's unit, big's top - p -
  3). If the other operand lies wholly below 2**G, it is replaced by its sign
  times 2**(G - 1): big is a multiple of 2**G; the sum's top is at least big's
  top - 1, so its unit, the subnormal spacing included, is at least
  2**(big's top - p - 1), and every value of A it may round to and every
  midpoint between two of them is a multiple of 2**(G + 1); so no rounding
  boundary lies strictly between big and big +- 2**G, and the rounding is the
  same for every operand of that sign below 2**G. The exact sum then spans
  fewer than max(w, p + 3) + w' <= 65 + 128 bits, w the width of big's
  significand and w' the other's (big's top lies max(w, p + 3) bits above
  2**G, and the other reaches below 2**G by less than w'), exact in four words
  (in two when it spans at most 127), and its two words from the highest
  nonzero one, with a sticky bit for the words below, round as the exact sum
  does.
- With exact terms the model does not round on their own and A need not hold
  (Lemma U: `add`'s terms with a = 1 or -1, `add.md`; gemm's beta c with beta
  1 or -1, `gemm.md`), no term is rounded on its own: the first two terms'
  exact sum is rounded once and each later term is added to the sum and
  rounded once, both by the fused sum above (`femu_add_exact`, every such
  term a one-word value: a value times a factor of 1); a term alone stays
  exact until the rounding to the output.
- A rounding takes the bits below the result's unit (p bits below its top, no
  finer than the subnormal spacing) and the sticky bit against half a unit.
- With flush to zero, the answer follows R3 (Flush to zero between formats):
  an input below its read threshold is read as zero, a result whose exact
  value before its rounding is below 2**emin becomes a zero of its sign, and
  so does the output where the value before its rounding is below t(O).
- Elements are summed in index order; a sum that overflows while every term
  is finite starts a new partial sum (Lemma O's slots, `femu_slot_sum`).

ExactRef's test suite, developed separately, compares it with MPFR's
term-by-term rounding, for formats up to 62 bits of precision, and with
PyTorch's scalar arithmetic for flush to zero.

### Lemma P: a sum divided by a count

Some operations divide a sum by the number n >= 1 of its terms: a mean, and
later an average pool and the norms' statistics. Their exact value is S / n
for the exact sum S, a fraction, rounded once (The exact output): the
kernel that forms S exactly rounds S / n in its place (`product.c`'s
reference, with a divisor).

Their model is the sum's with one more step in the compute format C:

    s = the sum as its standard accumulates it, in C,
    q = fl_C(s / n')  with n' = n or n' = fl_C(n),

then the final rounding to the output format. The division is an IEEE
operation, so it is rounded to nearest, and like every model rounding an
implementation may leave it out. An implementation that divides in C holds
the count as fl_C(n), the count rounded to nearest even, which is n itself
up to 2**p; one that divides by the integer divides by n.

**Statement.** Let n >= 2, let X = [lo, hi] contain every value s that the
standard's implementations hold for the sum before their final rounding (the
sum's own bound: Lemma S, B or L for the normal standard, Lemma A for any
order, each with Results as inputs), and let X' be the part of X inside
[-L, L], with L the largest value of C. If fl_C(n) is finite and X' is not
empty, every implementation's finite value before its final rounding lies in

    Y = Q  joined with  Lemma 1's enclosure of fl_C(Q),
    Q = X' / n  joined with  X' / fl_C(n),

each quotient interval with its ends rounded outward. Lemma 3 gives the
finite range, the tolerance, and the flags from Y, with the flags the sum's
bound raised. If X' is empty, no implementation holds a finite sum: the
sum's interval and flags pass on unchanged, and there is no finite range.
If fl_C(n) is not finite (n at or past C's overflow threshold), there is no
bound.

*Proof.* A sum an implementation holds as a finite value of C is at most L
in magnitude, so it lies in X'; a sum that is not finite is an infinity or
NaN, which the sum's flags cover and the division keeps (or turns into NaN
or a zero over an infinite count, which the missing bound covers). Division
by a positive count is increasing, so s / n' lies in Q for either count. A
rounding that is made gives a value of Lemma 1's enclosure of Q, and one
that is left out gives s / n' itself. Both counts are at least 2 (fl_C(2) =
2, and rounding is monotonic), so |s / n'| <= L / 2, below C's overflow
threshold: Lemma 1 applies, and the division raises no flag of its own. []

n = 1 divides by 1, which changes nothing, and the result is the sum's. With
flush, Lemma 1 takes its flushing case for the quotient. The normal answer
is the sum's normal answer divided by fl_C(n) and rounded to C to nearest
even, then to the output; where fl_C(n) is not finite it is a zero of the
sum's sign.

The division is by the count. An implementation that multiplies by a
rounded reciprocal of n computes another value, which this lemma does not
cover: it is a chain of a sum and a product (`mean.md`).

## Recurrences checked by their steps

A triangular solve and a Cholesky factorization compute their outputs one
after another, each from values computed before it. Write every output
element as one **step**:

    y = last( s0 - sum_{k=1..m} f_k g_k ),

with a start value s0 (an input), m products of values the implementation
holds (inputs, or outputs of earlier steps), and a last operation:

- *quotient*: y = s' / d, by a division or by a product with a rounded
  reciprocal fl(1 / d), d an input (a triangular solve's diagonal) or an
  earlier output (a Cholesky diagonal);
- *root*: y = sqrt(s') (a Cholesky diagonal);
- *unit*: y = s' (a unit diagonal).

Here s' is the implementation's computed value of the sum. Its **residual**
compares the step's output with the exact equation the step solves, on the
implementation's own values:

    quotient:  rho = d y - (s0 - sum f_k g_k)
    root:      rho = y^2 - (s0 - sum f_k g_k)
    unit:      rho = y - (s0 - sum f_k g_k)

with f_k, g_k, d, and y the values the implementation stored. Every one of
them is an output or an input, so the residual is computed exactly from the
inputs and the outputs alone (`product.c`'s exact sums).

The rounding model is Lemma 2's: each rounding in the compute format C is
fl(x) = x (1 + delta) + h, |delta| <= u, |h| <= eta (u = 2**-p, eta =
2**(emin - p), or eta = 2**emin with flush). gamma(k) = k u / (1 - k u).

### Lemma Rc: a step's residual

**Statement.** Let E bound |s' - s| for the sum s = s0 - sum f_k g_k with its
m + 1 terms t_0 = s0, t_k = -f_k g_k: Lemma S with Lemma L (normal standard)
or Lemma A (any order), each with its eta terms. Then:

- quotient by division: |rho| <= E + (u |d y| + (1 + u) |d| eta) / (1 - u);
- quotient by a rounded reciprocal, where |1 / d| >= 2**emin (the reciprocal
  is normal): |rho| <= E + (gamma(2) |d y| + (1 + gamma(2)) |d| eta) / (1 - gamma(2));
- quotient by a reciprocal root (Cholesky), where d = fl(sqrt(p)) is the
  correctly rounded root of a pivot sum p and y = fl(s' w) with a normal w,
  |w sqrt(p) - 1| <= 2 c u (within c ulps of 1 / sqrt(p)): with
  k = (1 + 2 c u)(1 + u)^2 - 1 < 1, |rho| <= E + (k |d y| + (1 + k) |d| eta) / (1 - k);
- any of these quotients: the largest of the bounds;
- root: |rho| <= E + (2u + u^2) / (1 - u)^2 y^2 (no eta: a root of a
  subnormal or normal value is not subnormal unless it is 0; with flush, a
  subnormal s' read as 0 gives y = 0 and |rho| = |s| <= E + 2**emin, which
  the bound takes as its flush term);
- unit: |rho| <= E.

**Proof.** Quotient by division: y = (s' / d)(1 + delta) + h, so
d y = s' (1 + delta) + d h and rho = (s' - s) + s' delta + d h. From
s' (1 + delta) = d y - d h, |s'| <= (|d y| + |d| eta) / (1 - u). So
|s' delta| <= u (|d y| + |d| eta) / (1 - u), and with |d h| <= |d| eta the
bound follows. By a reciprocal: w = fl(1 / d) = (1 / d)(1 + delta_1) (no h:
the reciprocal is normal), y = s' w (1 + delta_2) + h_2, so
d y = s' (1 + theta) + d h_2 with |theta| <= gamma(2) (Higham, Lemma 3.1),
and the same steps give the bound with gamma(2) for u. By a reciprocal root:
d = sqrt(p)(1 + delta_1), so w = (1 + epsilon)(1 + delta_1) / d with
|epsilon| <= 2 c u, and y = s' w (1 + delta_2) + h_2 gives
d y = s' (1 + theta) + d h_2 with |theta| <= (1 + 2 c u)(1 + u)^2 - 1 = k;
the same steps give the bound with k for u. Root:
y = sqrt(s') (1 + delta) (a correctly rounded root has no absolute part away
from 0), so y^2 = s' (1 + delta)^2 and rho = (s' - s) + s' ((1 + delta)^2 - 1),
with |s'| = y^2 / (1 + delta)^2 <= y^2 / (1 - u)^2 and
|(1 + delta)^2 - 1| <= 2u + u^2. Unit: rho = s' - s. []

A reciprocal below 2**emin (|d| > 2**-emin) gives the step no finite bound
by this lemma; the check then judges the element by its flags alone (it is
covered when `may_be()` allows its value). A fused multiply-add is a term of
the sum's tree with no product rounding, which Lemma S and Lemma A already
cover.

**Complex values.** A complex step's real and imaginary parts are real sums:
each product f g contributes the two real products of its part (Re: fr gr and
-fi gi; Im: fr gi and fi gr), so a part's sum has 2m + 1 terms in index order
(the start part, then each product's two terms), as matmul's normal standard
takes complex products. Lemma S, L, or A bounds each part's sum. An
implementation that rounds a complex product before adding it rounds a tree
of these same terms, so the bounds hold for it too; one that computes a
complex product from three real products (Gauss's form) adds other terms and
is outside the model. A real diagonal (Cholesky's) scales each part as a
real quotient. A complex quotient is bounded normwise:

### Lemma Rq: a complex quotient, normwise

**Statement.** Let q = x / t for complex x and t != 0, and let q' be its
value computed in C by Smith's method (divide.md, A complex quotient), by
the textbook formula x conj(t) / |t|^2, or as the product of x with a
reciprocal fl(1 / t) computed by either. Away from underflow and overflow
(each step's magnitude between 2**emin and C's largest finite value),

    |q' - q| <= kappa u |q|,   kappa u = gamma(7) + gamma(2) (1 + gamma(7)) / sqrt(2)  (Smith's),
                               kappa u = sqrt(2) gamma(4)                           (the textbook formula),
                               kappa u = kappa_1 u + sqrt(2) gamma(2) (1 + kappa_1 u) (a reciprocal by either, kappa_1 its own)

and the step's residual |t y - s| has the quotient part kappa u (|t y|) / (1 - kappa u)
in place of Lemma Rc's, by the same argument with |s'| <= |t y| / (1 - kappa u).

**Proof.** Smith's method, |c| >= |d| (the other branch exchanges c and d), with
r = d / c (|r| <= 1) and |t|^2 = c^2 (1 + r^2): its steps (divide.md) are
R = r (1 + e1); D = (c + d R (1 + e2))(1 + e3); S = (1 / D)(1 + e4);
N = (a + b R (1 + e5))(1 + e6); Re = N S (1 + e7), and M, Im likewise; a fused
product has its e2 or e5 equal to 0. Then d R (1 + e2) = (d^2 / c)(1 + t2) with
|t2| <= gamma(2), so c + d R (1 + e2) = (|t|^2 / c)(1 + t2 r^2 / (1 + r^2)), and
S = (c / |t|^2)(1 + f_S) with |f_S| <= gamma(4) (the factors e3, e4, and the
inverse of 1 + t2 r^2 / (1 + r^2), whose size is at most gamma(2) / 2 <= gamma(2)).
N = (a + b r + b r t5)(1 + e6) with |t5| <= gamma(2). So, with the exact real
part re = (a + b r) c / |t|^2,

    |Re - re| <= (|c| / |t|^2) ( |a + b r| gamma(6) + |b| |r| gamma(2) (1 + gamma(6)) ),

and the imaginary part the same with |b - a r| and |a| |r|. Since
(a + b r)^2 + (b - a r)^2 = |x|^2 (1 + r^2) and (|b| |r|)^2 + (|a| |r|)^2 = |x|^2 r^2,
the triangle inequality on the vector of the two parts' errors gives

    |q' - q| <= (|c| / |t|^2) ( gamma(6) |x| sqrt(1 + r^2) + gamma(2) (1 + gamma(6)) |x| |r| )
             =  (|x| / |t|) ( gamma(6) + gamma(2) (1 + gamma(6)) |r| / sqrt(1 + r^2) ),

which is at most the stated bound (|r| / sqrt(1 + r^2) <= 1 / sqrt(2), and
gamma(6) <= gamma(7) leaves room for a division in place of S's reciprocal
and product). The textbook formula's bound is Higham's (Accuracy and
Stability of Numerical Algorithms, 2nd ed., Lemma 3.5). A reciprocal and a
product: fl(1 / t) = (1 / t)(1 + z1) with |z1| <= kappa_1 u, and a complex
product's normwise error is at most sqrt(2) gamma(2) (Higham, Lemma 3.5), so
the errors compose. The residual: t q' = x (1 + z) with |z| <= kappa u, so
t y - s = (s' - s) + s' z, and |s'| = |t y| / |1 + z| <= |t y| / (1 - kappa u). []

**Below the normal range.** The bound above is relative; each rounding also loses up to eta absolutely
(fl(x) = x (1 + delta) + h, |h| <= eta), which matters where the parts reach the subnormals. With
|.| = |re| + |im| throughout, s' the step's computed sum, d the divisor and y the stored quotient, write
y = (s' / d)(1 + theta) + H; the step's residual then takes |d| |H| more:

- Smith's method (either branch: |c| >= |d_im|, or the parts swapped), its roundings r = fl(d_im / c) (h1),
  den = fl(c + fl(d_im r)) (h2, h3), the numerators fl(a + fl(b r)) and fl(b - fl(a r)) (h4 to h7), and the two
  quotients by den (h8, h9). With |d| <= sqrt 2 |den| and |den| >= max(|c|, |d_im|): h1 changes the numerators by at
  most eta |s'| / |c| and so the quotient by sqrt 2 eta |s'| / |d| times |d|; h2 and h3 change den by 2 eta, the
  quotient by 2 eta |y| / |den|, so |d| times that is at most 2 sqrt 2 eta |y|; h4 to h7, four absolute losses in
  the numerators, divided by den, give 4 sqrt 2 eta; h8 and h9 give 2 |d| eta. So
  |d| |H| <= eta (4 sqrt 2 + 2 |d| + sqrt 2 |s'| + 2 sqrt 2 |y|)(1 + gamma(4)), the products of the h with the
  relative errors bounded by the factor.
- The rounded reciprocal's product: w = fl(1 / d) by Smith's method on (1, 0) has, by the line above with s' = 1
  and y = w, |d| |H_w| <= eta (5 sqrt 2 + 2 |d| + 2 sqrt 2 |w|), and |w| <= 2 (1 + gamma(4)) / |d| + |H_w|
  (|w| |d| reaches 2 at d = a (1 + i) under this norm); then y = fl(s' w) by two products and a sum per part, six
  roundings in all (fewer fused), so |H| <= |s'| |H_w| (1 + gamma(2)) + 6 eta and
  |d| |H| <= eta (6 |d| + |s'| (5 sqrt 2 + 2 |d| + 4 sqrt 2 / |d| + 2 sqrt 2 |H_w|))(1 + gamma(10)).
- The textbook formula y = (a c + b d_im, b c - a d_im) / (c**2 + d_im**2): the denominator's three roundings
  lose at most 3 eta, relative 6 eta / |d|**2 at most (|t|**2 >= |d|**2 / 2), giving 6 eta |y| / |d|; the
  numerators' six roundings lose at most 6 eta, divided by |t|**2: 12 eta / |d|; the two divisions 2 |d| eta. So
  |d| |H| <= eta (2 |d| + 12 / |d| + 6 |y| / |d|)(1 + gamma(6)). A divisor with |d|**2 / 2 below 2**(emin + p)
  may make the denominator itself subnormal or zero, with no relative bound: no step bound there.

The check takes the largest of the three (an implementation may use any), with |s'| <= |s| + E + X (s the exact sum
from the outputs and the inputs' centers, E the step's sum bound, X the inputs' radii's and a wider format's shift of
the step). A divisor given with a radius rho_d is read anywhere in |d| -+ rho_d: the terms that grow with |d| (2 |d|,
6 |d|, and the relative part's kq |d| |y|) take |d| + rho_d, the terms in 1 / |d| and the cutoff take |d| - rho_d,
and where that is not positive there is no step bound. []

### The step's terms for inputs given as results, and for a wider compute format

**Inputs given as results.** Where an input is an earlier result, its
values c are that result's rounded and its radius rho_c its tolerance, and the
implementation read values within rho_c of c (Results as inputs). The
residual is computed from c. For the implementation's own values, it differs
by at most the sum of the start value's radius, |g_k| rho_f + |f_k| rho_g +
rho_f rho_g over the products whose factors are inputs with radii, and
|y| rho_d where d is an input with a radius; these are added to the bound.
Lemma S's and Lemma A's masses take |c| + rho_c for such terms (their radii
join moved, as Lemma S's interval terms do). A radius that is not finite
leaves the step no finite bound.

**A wider compute format.** Where C is wider than the output format O, each
stored output y' is the rounding to O of the value y the implementation held
in C: |y - y'| <= delta(y') = u_O |y'| / (1 - u_O) + eta_O (Lemma 1, with
eta_O = 2**emin_O with flush), and a later step may read y or y'. The
residual from the stored values then differs from the one from the held
values by at most:

- a quotient's or a unit's own output: |d| delta(y') (1 for a unit diagonal);
- a root's own output: 2 |y'| delta(y') + delta(y')^2;
- each product f g with outputs among its factors: |g| delta(f) + |f| delta(g)
  + delta(f) delta(g), with delta = 0 for an input;
- an earlier output used as d: |y| delta(d).

These are added to the bound only where C differs from O; where they are
equal, y' = y.

### Lemma Fb: the forward bound from the steps' residuals

**Triangular systems.** Let T be lower triangular with a nonzero diagonal
(unit, or with every t_ii != 0), x = T^-1 b exact, and x' an output whose
every step satisfies Lemma Rc: |T x' - b| <= R(|x'|), where R is the vector
of the steps' bounds. R is affine and nondecreasing in |x'|: R(v) = r0 + G v
with r0 >= 0 and G >= 0 (the terms in |b|, eta, and the radii, and the
coefficients of the |x'_j|). Let Z >= |T^-1| entrywise and M = Z G. If the
spectral radius of M is below 1,

    |x' - x| <= e = (I - M)^-1 Z (r0 + G |x|).

*Proof.* x' - x = T^-1 (T x' - b), so |x' - x| <= Z R(|x'|) <= Z (r0 + G |x|
+ G |x' - x|) = c + M |x' - x| with c = Z (r0 + G |x|). With rho(M) < 1,
(I - M)^-1 = sum_k M^k >= 0, and (I - M) |x' - x| <= c gives the bound. []

The code takes Z from an enclosure of T^-1, tests rho(M) < 1 by a vector
v > 0 with M v < v (computed, then checked with upward rounding), and solves
for e by upward-rounded iteration from that test; where no such v is found,
the bound is infinite.

**Cholesky.** Let A be Hermitian positive definite with exact factor L, and
L' an output with a positive diagonal whose every step satisfies Lemma Rc:
L' L'^H = A + R with |R| <= B(|L'|), B nondecreasing in |L'|. Let Z >= |L^-1|
and Phi(K) keep the strictly lower part of K and half its diagonal. First,
an a priori bound: the diagonal steps give
sum_k |l'_ik|^2 <= (a_ii + B_ii) and B_ii is at most gamma(i + 2) times that
sum plus its eta terms, so sum_k |l'_ik|^2 <= w_i with
w_i = (a_ii + eta terms) / (1 - gamma(i + 2) - (2u + u^2) / (1 - u)^2); every
|l'_ik| <= sqrt(w_i), and so |R| <= B0, B0 = B evaluated at |l'_ik| = sqrt(w_i).
Let h(W) = Phi(Z B0 Z^H + W W^H). If W* = h(W*) is found by iteration from 0
and h((1 + e) W*) < (1 + e) W* entrywise for some e > 0, then

    |L' - L| <= (1 + e) |L| W*.

*Proof.* For t in [0, 1], A + t R = (1 - t) A + t L' L'^H is positive
definite (both are: L' has a positive diagonal), so L_t = chol(A + t R) exists
and is continuous in t, with L_0 = L and L_1 = L' (the factor with a positive
diagonal is unique). X_t = L^-1 (L_t - L) is lower triangular and
(L + L X_t)(L + L X_t)^H = A + t R gives X_t + X_t^H + X_t X_t^H = t L^-1 R L^-H,
so X_t = Phi(t L^-1 R L^-H - X_t X_t^H) and
|X_t| <= Phi(Z B0 Z^H + |X_t| |X_t|^H) = h(|X_t|), since |Phi(K)| <= Phi(|K|).
Let W+ = (1 + e) W*. The set of t in [0, 1] with |X_s| <= W+ for every
s <= t contains 0 and is closed (continuity). If it holds at t < 1, then
|X_t| <= h(|X_t|) <= h(W+) < W+ entrywise, so it holds a little beyond t:
the set is open in [0, 1], hence all of it, and |X_1| <= W+. Then
|L' - L| = |L X_1| <= |L| W+. []

The a priori bound is coarse where rows of L have large entries next to small
ones; a second pass with B evaluated at |L| + |L| W+ (a bound already proven)
in place of B0 gives a tighter W and is again a proof, as is every further
pass. The code makes two passes. With the inputs given as results or a wider
compute format, B carries the terms above, and the bound holds unchanged.

### Exact zeros by structure

In exact arithmetic, an element of L (Cholesky) or of x (a triangular solve)
is exactly zero where the symbolic elimination finds no path to it: for a
triangular solve, x_ij = 0 for every j whose column of B has a zero in row i
and in every row k < i from which T reaches row i (t_ik != 0 links k to i);
for Cholesky, l_ij = 0 where no fill path joins i and j through earlier
columns (the elimination graph of A's nonzero pattern), which includes every
l_ij left of row i's first nonzero a_ik. The same holds for a product of
matrices with such patterns (an element is zero where every product term has
a structural zero factor) and for L^-1 (lower, (L^-1)_ic reached from c
through L's pattern), so Cholesky's gradient L^-H M2 L^-1 is zero outside
the pattern of those products; and a function of real values only, stored as
complex, has exactly zero imaginary parts. *Proof:* by induction over the
steps, each such element's step sums only products that are exactly zero
(a factor is a structural zero) and a start value that is zero. [] The
exact references mark these zeros without arithmetic; zeros by cancellation,
beyond the pattern, are decided exactly by the exact paths.

## Results as inputs

An operand may be an earlier result. Its values x are that result's
`rounded`, and its radius r per element and part is that result's tolerance,
taken with the same arguments (for an algorithm: its `standard` and
`flush_to_zero`, with the default compute format and ulps; for an attention
algorithm, its compute format and ulps too, as the fused backward's given
output and logsumexp come from the same kernels' forward). The
implementation under test stored the earlier output, so by the earlier
operation's Lemma 3 each stored value x' is a value of the earlier output
format with each part within r of its midpoint part, or an infinity or NaN
that the earlier result's flags allow, or, where the earlier reference is an
infinity whose exact value was finite, a value of its finite range.

Each part of the later result reads the stored parts its terms use. A radius
that is not finite on a part whose reference is finite leaves no bound in the
parts that read it; a part whose reference is not finite has no finite
midpoint, so its stored values are those its flags give (any finite value
among them where it has a finite range). A flagged stored part
passes on as flags: through an exact nonzero coefficient part (the coefficient
rule's terms), an infinity keeps its sign or flips it with a negative
coefficient part, and NaN stays NaN; through a coefficient that is exactly 0,
an infinity gives NaN; through a data factor, which may be of either sign or
0, NaN stays NaN and an infinity sets all three; infinities of both signs
give NaN. Under either standard,
so do two infinities of opposite signs that an implementation's sum can meet
(the infinities rule): a passed one, the exact value's own (an infinite input,
or C's in gemm), a term rounded on its own past the threshold (Lemma O (a),
each factor anywhere within its radius; both standards' models round each
product), and, where one of those occurs, the finite terms of the other sign
reaching the threshold together (Lemma O (g)). Each side, and each finite term,
is at most the finite terms' mass with the radii's deviation, so where that mass
through Lemma O (g)'s reach stays below the threshold none reaches it, and the
terms need no walk. A term's own infinity is also a
flag, unless the exact value is infinite: every implementation's value is
then that infinity or NaN. An infinite factor times a value an
implementation may read as 0 (a stored value whose radius reaches 0, or with
flush a value below its read threshold, R1) gives NaN, in every
implementation that read 0, on every path. Where the exact value is not
finite and a term's finite factor has a radius, each term with an infinite
factor allows the infinity of the sign of each value it can take (across the
other factor's radius, or at its stored value, none where that is 0 or NaN),
and the element may be an infinity of a sign only where every such term
allows it, since +inf + -inf is NaN; gemm takes each channel with its
coefficient's sign and c's stored infinities among the terms. So an exact 0
times an infinity is NaN, yet a stored value near it gives an infinity.
With the products exact (tensor-core steps, exact
accumulation) no term rounds past the threshold on its own, so the events are
the passed infinities and the exact value's own. Exact accumulation sums the
finite terms exactly, so they reach no threshold. Tensor-core steps can (Lemma
T, Overflow): with an event of one sign, NaN where the other sign's total of
the finite terms (Neg for +inf, Pos for -inf, each factor anywhere within its
radius) plus G M + H reaches a step's threshold or a rounding to R's, in gemm
through alpha's sign, or where the epilogue's total of that sign with beta c,
plus G' M' + H', reaches float32's; where R has no infinity, an event is NaN
itself, since a piece that holds it may be rounded to R. Each total is at most
the finite terms' mass with the radii's deviation, M_f, so where M_f (1 + G) + H
stays below the least of those thresholds, and with the epilogue
|alpha| (M_f (1 + G) + H) + |beta c| + its radius, plus
G' (|alpha| M_f + |beta c| + its radius) + H', below float32's, no side reaches
one and the terms need no walk. In a
compute format without infinities each of these events is NaN itself. The finite tolerance does
not change: a stored infinity or NaN makes the part it reaches non-finite, or
is left out by the coefficient rule. A stored finite value where the reference
used an infinity, and a stored part with no bound (an infinite radius: it may
be any finite value or any of the flags), give the parts they reach every
finite value and every flag, whatever those parts' references are: an
implementation's finite stored value can give a finite output even where the
later reference is not finite. Operations whose exp or division can turn a
non-finite value back into a finite one (attention, matrix_exp, solve_triangular) give no bound
where a stored value may be non-finite, and so also every finite value and
every flag there. The recurrence checks use an infinite radius on a part
that may be non-finite, for the residual and the forward bound alike
(`solve_triangular.md` and `cholesky.md`, The check). An operation that
encloses the full finite input range directly can still restrict the finite
outputs (`fma.md`, Earlier results as inputs).

## Results moved by position

A view maps each output position to one source position (or, for a join, to one position of one source, or to an
exact constant). The implementation under test moves stored values and computes nothing, so the output at a
position is the stored value at its source position.

**Lemma Vw.** Let a result's element at source position q have rounded value v_q, exact enclosure E_q, bounds
[l_q, h_q], flags g_q, and normal answer n_q. For a view with position map m, the result with v_m(i), E_m(i),
[l_m(i), h_m(i)], g_m(i), and n_m(i) at each output position i is a valid result of the moved array: every stored
array the source's bounds allow, moved by m, lies within the moved bounds, and the moved exact enclosure holds the
moved exact value.

*Proof.* A stored source array x' is allowed when l_q <= x'_q <= h_q, or x'_q is a flag in g_q, for every q
(Lemma 3 of the source's operation). The moved array has x'_m(i) at i, which satisfies the same statement with
m(i) in place of q. The exact value of the moved element is the source's exact value at m(i), held by E_m(i). []

**Positions that repeat or drop.** The lemma does not need m to be one to one or onto. A repeated source position
gives equal bounds at each copy, and it loses the fact that the copies are equal: the bounds stay valid and are as
wide as the source's.

**A source judged as a whole.** A source whose `covers()` is not elementwise (a residual test over the whole
output) cannot be asked about part of its output, or about an output with repeated elements. A view that is a
permutation moves the output back through the inverse permutation and asks the source. Any other view judges by
the moved elementwise bounds, which Lemma Vw proves valid.

**A join.** `Result._joined` builds the result of a join, and `Bounds.joined` its bounds: each source's bounds at
the positions the join assigns, and for a constant c, a value of the output format, the bounds [c, c] with no flags.
Lemma Vw applies to each source with its own map, and a constant's stored value is c itself. A pad value that is
given as a number is, in a floating-point or complex output, not a constant in this sense: it is the result of
`convert_float_format` of that number into the output format, with that operation's reference, bounds, and flags,
joined as one more source (`views.md`, The pad value).

## Elementwise library functions

The model, uncertain inputs, and normal answer of an elementwise function
whose implementation calls one library function f, written for an f that
increases; each function's proof cites them and states what is its own. They
take the enclosure of v = f(x) from the function's lemma, which for exp is
Lemma X; a function's proof names its own lemma in Lemma X's place. The
compute format is C and the output format is O. `ulps` is u, the library
function's accuracy in units of C's last place (Notation); its default is 1
unless the function's proof says otherwise. That default is the scope's
standing assumption about library functions, not a measurement: the values
measured per device are the site's target data.

### The model

The model has one step before the output's rounding: a library function f
in C, within u units in the last place of the exact value,

    Q in C,    |Q - v| <= u ulp_C(v),    v = f(x).

With u = 1/2 the step is a correct rounding, as `sqrt.md`, The model, takes
it. An implementation may also leave the rounding to C out, as with every
model rounding (Notation and Lemma V). So its value before
the final rounding is v itself or a value of the set

    S(v) = { c in C : |c - v| <= u ulp_C(v) },

and its output is fl_O of that value.

**The bounds.** S(v) is a run of neighbouring values of C, from a lowest
c_lo to a highest c_hi. Rounding to O is monotone, so the outputs run from
fl_O(min(v, c_lo)) to fl_O(max(v, c_hi)), both attained, and the reference
fl_O(v) is among them. The finite range is those two ends, and the tolerance
is the larger distance from the reference to them: differences of values of
O, so exact. This is the exact worst case over the model's implementations.

*Finding c_lo and c_hi* (`errors.c`'s `library_values`). A value c of C is
in S(v) exactly when |v| <= |c| + u ulp_C(v) and |v| >= |c| - u ulp_C(v).
ulp_C(v) is a power of two fixed by v's binade, which v's unit interval
gives, and each side is a comparison of |v| with a rational: exact by
Transcendental values (Comparing with a rational), and by
exact arithmetic at the function's exact cases. The search starts from the
unit interval's ends shifted by u ulp_C(v), rounded toward the value: where
both ends give one value of C it is the answer. Otherwise, going from the
outer value toward the inner one, the values of C are out of reach up to a
point and in reach from there on, so halving that run with the comparison
finds the first in reach, a value on C's grid at its own binade. Where
u ulp_C(v) reaches a binade or more below v, C's grid there is finer than
the unit interval, and the run may be many values long.

**A function that is never negative.** Where f is never negative, as an
exponential is, and u ulp_C(v) reaches below zero (a v within u of C's
smallest steps), the values of S(v) below zero are left out and zero is the
lowest: an implementation whose value is negative is not within the model.

**Overflow of C.** Where v is past C's overflow threshold, or a value past
C's largest one is within u units of v, the case is an infinity (NaN in a C
without one), and its flag is set (Lemma 3).

**Values far outside both formats.** A v more than 256 binary places beyond
the larger of C's and O's largest values, or below the smaller of their
smallest steps, is replaced by the point 256 places beyond (`stand_in`).
u is a ratio of two integers below 2**63, so every rational the bounds
compare v with (a value of C or O, plus or minus u ulp_C, and the thresholds
between them) lies within 2**64 of the formats' ranges: v and the point are
on the same side of each. The point is the middle of a unit interval that
lies wholly beyond as well: above, 3 2**(H - 1), the middle of
[2**H, 2**(H + 1)] for H the larger largest exponent plus 256; below, 2**L,
the middle of [0, 2**(L + 1)] for L the smaller smallest step's exponent
less 256. Shifted by u ulp_C, 2**(H - (p - 1)) u for C's precision p, the
interval's ends stay at least 2**(H - (p - 1)), beyond every format, for
u <= 2**(p - 1) - 1, as v's own do at v's binade, so each end rounds to the one value v's own ends give, and
the search finds c_lo and c_hi at once. A larger u, a library error of the
value's own size, is measured at the point's binade.

**Integer inputs.** PyTorch first converts an integer input to float32, to
nearest even. That conversion is a model rounding, made or left out: x is x
itself or fl_32(x), and the outputs are those above for each of the two,
their ranges joined (`quotient_operand_readings`).

**Flush to zero.** With `flush_to_zero`, an x that is subnormal in C may be
read as a zero of its sign, and a value below C's smallest normal number, or
a library value that is, may be produced as zero. Each adds its case.

### Far outside the format

A function of a finite input can have a value far past every format: e**x
for |x| >= 2**21 (`exp.md`, Far outside the format), and the functions built
on it. A value beyond 2**LIMIT, or below 2**-LIMIT (LIMIT = 2**20), rounds
to every accepted format by its sign and the rounding direction alone, and
is stored in `exact` with its out-of-range mark (The exact output). Where
the value is known to lie far enough beyond that bound that every factor a
format holds keeps it there, the kernel puts a point beyond the bound in the
value's place (`enclose`): it rounds as the value does, compares as the
value does with every rational below 2**LIMIT and above 2**-LIMIT in
magnitude, and gets the same entry.

### Uncertain inputs

An input that is an earlier result is any value within its radius of its
midpoint: x in [x_lo, x_hi] (Results as inputs).

- f is increasing, so the exact value lies in [f(x_lo), f(x_hi)], each end
  taken by the function's lemma, rounded outward. Lemma 1 with u widens that
  interval for the library function, and Lemma 3 gives the bounds. Where f
  is never negative, a lower end that the widening puts below 0 is 0.
- An exponential's interval may span many binades, so for exp and expm1
  each end is widened at its own binade instead (A library
  value over a positive range, In a format's range): a library
  value of a v there lies within u ulp_C(v) of v, so the upper end becomes
  f(x_hi) + u ulp_C(f(x_hi)), clipped to C's largest value L, and the lower
  end the lowest of v - u ulp_C(|v|) over the interval, f(x_lo)'s or that at
  a power of two the interval holds (the one above f(x_lo), or the largest
  at most f(x_hi)). With flush, a lower end that is positive and below C's
  smallest normal number is 0. Where that lowest value is above C's largest
  value L, every v of the interval is more than u ulp_C(v) past L, so no
  library value of it is finite: the finite values are the v themselves
  (the rounding left out), and the lower end stays f(x_lo). Each end is
  narrowed to C's grid and joined with the interval, which holds the values
  with the rounding left out.
  Lemma 3 then widens each end by the final rounding's error at that end's
  own binade (Lemma 3).
- v + u ulp_C(v) rises with v, so where f(x_hi) + u ulp_C(f(x_hi)) reaches
  L + ulp_C(L), the value past L, a library value may be +inf (The model,
  Overflow of C), and +inf is among the flags (NaN in a C without
  infinities); where it does not, no v of the interval reaches it.
- Where f(x_hi) is past what Lemma 1 bounds (L, or C's threshold for
  u = 1/2), exp and expm1 overflow only to +inf: f(x) is finite and above
  -1 for every finite x. Each v in [f(x_lo), f(x_hi)] gives +inf, v itself
  (the rounding left out), or a value c of C with
  v - u ulp_C(v) <= c <= L. So every value before the final rounding lies
  in [lower end, f(x_hi)], the lower end as above, or is +inf. Lemma 3
  gives the bounds, with +inf among the flags and no finite range where the
  lower end rounds past O's largest value.
- An upper end past 2**(e_O + 1), O's largest value in
  [2**e_O, 2**(e_O + 1)), is held there: every value from there up rounds
  to O alike, so the outputs are unchanged and Lemma 3's error is taken
  within O's range.
- A stored value that its flags allow to be +inf may give +inf, and one
  that may be NaN may give NaN.
- Where the reference is not finite but a finite value may have been
  stored, there is no bound (Results as inputs).

The reference uses the midpoint, as every operation does.

### Branches over a box

A named method or a default whose steps branch on x (a comparison, or a mask such as PyTorch's `where`) takes, over a
box of x that spans a branch point, the hull of each branch's bounds over the part of the box it covers, with the
branch point's own value where the source names one. Each file's branches follow this rule where they do not state
another.

### The normal answer

The function is not a sum, so its normal answer is the model with every
rounding made, each to nearest with ties to even, on the input's normal
value (the scope's term, Normal answer):

    fl_O(fl_C(f(x))),

with an integer x converted to float32 first, and with flush a subnormal x
read as zero. fl_C(f(x)) is the rounding of v's unit interval at C's
precision plus 2 bits, or of the exact value at an exact case. It is one of
the model's implementations, so it lies within the tolerance.

### The g cases of a function's gradient

The backward of an elementwise function in this batch (the files of group C) states its reference for a finite g !=
0. Where a file states nothing else for the other values of g, they follow IEEE rules on the exact values of g and
the factor D(x) that multiplies it (for a divisor E that divides g, read the cases with D = 1 / E): a zero g gives a
zero with the product's sign where D is finite, and NaN where D is infinite; an infinite g gives an infinity of the
product's sign where D is finite and nonzero or infinite, and NaN where D is 0; a NaN g gives NaN. Each is an exact
value, so the reference needs no refinement there. The model's range is its own steps' on the stored values and
their flags, which may differ: where a stored factor or divisor overflows or underflows while the exact D is finite
and nonzero, 0 times a stored infinity, an infinity times a stored 0, and inf / inf give NaN (float32 sinh's
gradient at x = 89.5 with g = 0, where cosh rounds to +inf; atan's at x = 1e20 with an infinite g, where x x
overflows). Each file's chain model holds those values through its flags and is joined with the reference. Only a
model fl(g D~), with D~ of no exponent limit, or with a constant D, gives the reference's value there. At a zero,
infinite, or NaN g the normal answer of a default model whose range holds the reference (joined with it, or holding
it by construction) is the reference's value (a named method not joined with it, such as a `formula`, keeps its own
chain's value at every g), not the chain at a rounded factor (a derivative below the 20-bit exponent field rounds to
0, which an infinite g would turn into NaN). A file's statements override this where they state PyTorch's choice at
a point where D does not exist, or where they state that the kernels select the gradient's value (a mask or `where`
on the result), which then holds for every g. A mask on an intermediate (atan2's recip on the stored sum) does not
set the reference.

### Complex inputs

What the complex functions share; each function's proof states its parts,
its sequence, and its special values.

**Forms.** Each part of a value is held in one of four forms
(`elementary_complex.c`): a special value or a zero with its sign; an
exactly known dyadic; a value inside a dyadic interval; or an exactly known
dyadic plus an offset inside an interval. A part in the third form is
rounded once its interval's two ends round alike and the interval is on one
side of zero; one in the fourth form by the sign of its offset
(Deciding a rounding by a sign), which holds a value closer
to -1 or 1 than any precision resolves. Until then the precision doubles,
from 144 bits to the cap. Every part that is not exactly known is irrational
(each function's proof shows it), so no part sits where a rounding changes and the refinement ends
unless the cap comes first, where the operation raises
`ReferenceUnavailableError`. The enclosures come from Lemma X (exp), Lemma J
(exp - 1), Lemma Z (cos and sin), Lemma Y (log), and Lemma K (atan2), joined
by interval arithmetic rounded outward.

**Infinities.** A rounding or a library value whose every point is past the
largest finite value by more than Lemma 1's error there is certainly an
infinity of its sign; one that may reach past it and may not has no bound.
An infinity times a factor of one sign that is never zero is an infinity of
the product's sign (a zero factor would give NaN: no bound). A part that is
certainly an infinity has that infinity as its only output, where the
reference is one too (a finite reference there gives no bound); an infinity
beside a finite value, from two branches, gives no bound.

**Bounds.** The sequence is evaluated on intervals (`program`). A library
function's value over an interval of arguments lies within Lemma 1, at that
function's `ulps`, of the function's exact range there (exp, exp - 1, log,
sinh, tanh, and tan between two poles grow, so their ranges come from the
ends; cos, sin, and atan2 over a box by Lemma Z and Lemma K; cosh from the
least and greatest |x|; hypot from the parts' magnitudes). An operation's
value lies within Lemma 1 of a correct rounding, or is left unrounded, which
also holds a product fused into the sum that follows it. Lemma 1's interval
is cut to C's grid, so with `ulps` 1 a function of an exact argument is one
of the two values of C next to its exact value.

**The library rule.** A library function receives a value of C: where its
argument is an operation's result (which the model holds rounded or left
unrounded) or another library value, the argument's interval is cut to C's
grid first, which keeps every rounded value in it and drops the unrounded
ones between grid values. The inputs are read as given. Where an argument is
exactly 0, C's Annex F fixes the value: exp, cos, and cosh give 1, hypot the
other part's magnitude, and sin, tan, sinh, tanh, log1p, expm1, and atan2 at
a positive x give 0, which is their exact value there and so has no
library error. Without the rule a library within `ulps` of a value far below
C's smallest subnormal step may be a full step from it, and a formula that
multiplies that value by a large factor (log1p's quotient by y next to the
axis) carries the step into the result. The final rounding and the
tolerance are Lemma 3's, per part. The bounds are upper bounds on the
model's outputs: interval arithmetic does not track that two uses of one
value agree.

**No bound.** Where a step may overflow C, divide by an interval that holds
zero, or leave a function's domain, the element has no bound: an infinite
tolerance and every flag.

**Special values.** At a point with a part that is not finite, the bounds are
the special value itself; an angle among them (log's) is a library value of
atan2. A sequence that takes a special value through rounded steps has the
model's range there instead: the standard expm1 at -inf + i y (`expm1.md`)
and `tanh_algorithm(quotient=True)` at +-inf + i y (`tanh.md`).

**Uncertain inputs.** An input that is an earlier result is a box: each part within its radius of
its midpoint. The same program runs on the box. Where the sequence branches
on its input, every branch a point of the box selects is evaluated and their
hull taken. A stored part that may be an infinity or NaN gives no bound.

**The normal answer.** The standard sequence run once at the input's normal value, read as the real
functions read theirs, with every real library function (exp, expm1, log,
log1p, cos, sin, sinh, cosh, atan2, and hypot) correctly rounded to C and
every operation rounded to nearest with ties to even in C; then each part
rounded to O as the real normal answer rounds its last step, with the
result's rounding and overflow and O's flush threshold. This holds for all
six functions; each one's section names its sequence. Where the model holds a
choice the normal answer takes one:

- a product inside a two-term sum is rounded, not fused;
- log1p's u = fl(z + 1) is the rounded sum;
- glibc's branches are the ones the point selects, and glibc's x2y2m1 is the
  exact a**2 + b**2 - 1 rounded once.

Every step follows IEEE 754 in C, also where the model has no bound: a result
past C's largest value is the infinity of its sign, with flush a result below
C's smallest normal value is a zero of its sign, a division by zero gives the
IEEE quotient (an infinity, or NaN for 0 / 0), log of 0 is -inf, and later
steps take those values by IEEE rules. A library function is rounded from the
enclosure the reference uses, refined until both ends round alike; past the
precision cap the operation raises `ReferenceUnavailableError`. At an input
with a part that is not finite the normal answer is the reference's special
value, but where the standard sequence takes it through rounded steps
(expm1's at -inf + i y, `expm1.md`), which the normal answer runs. The named algorithms have no normal answer: `normal()` raises
`NotImplementedError`.

It lies within the tolerance: each library value is within half a unit of its
exact value, inside its `ulps`, each operation is a correct rounding, and each
branch is the point's, so it is one of the model's executions.

**Metal's special values.** Metal's kernels (PyTorch's `UnaryKernel.metal`:
exp's `products`, expm1's `difference`, log's `sqrt_sum`, sigmoid's
`divided`, and tanh's `quotient`) take no special case but y = 0, so at an
input with an infinite or NaN part each part is what IEEE 754 makes of the
formula. A part the formula takes through a NaN may be NaN: both parts of
exp, sigmoid (through exp(-z)), and tanh (through tan y) where y is infinite
or NaN, and of tanh where x is NaN; both parts of log where a part is NaN,
whose magnitude sqrt(x x + y y) is then NaN; and expm1's imaginary part at
y = 0 is 0, from its short cut. Elsewhere at such inputs the formula gives
C's special value. Each such part's bounds are NaN beside the reference,
which is always among the outputs (Lemma 3). Measured on
MPS (PyTorch 2.15, complex64) at every input with parts from +-0, +-1, 0.5,
-3, +-1e30, +-inf, and NaN and one of them infinite or NaN: these are the
only parts that differ from the reference, and each is covered. Metal runs a
complex32 kernel in float16 (its exp, products, and division), so for complex32
C is float16 (`compute="float16"`): at float32, the default, MPS's complex32
expm1, log, log1p, sigmoid, and tanh fall outside on many inputs.

## Exact-value operations

Notation as above: F is a float format, fl rounds to nearest even, an operand that is an earlier result is a value x
with a radius r (Results as inputs), and a box is the interval [x - r, x + r] clipped to the values the earlier result
allows.

An exact-value operation returns, for each element, a value that needs no rounding: a float the output format
holds, an integer, or a bool. Its reference is that value. Nothing in this section applies to an operation whose
value must be rounded; those are proven in their own files.

**A result the output format does not hold.** In a format with few bits the exact value need not be a value of the
format: float8_e3m4 has p = 5 and the largest value 15.5, so ceil(15.5) = 16 is past it, and the formats with one zero
and no infinity hold neither -0 nor an infinity. Such a result is stored by the format's existing rules, and the
reference is what they give: a value past the largest finite value M follows the overflow rule of Lemma 3 (an
infinity where the format has one and IEEE 754 overflows, else M or NaN by the operation's `overflow`, and M with
"saturate" in every format), an exact infinity in a format without one gives NaN, or M with "saturate" (Lemma 3), and
a -0 in a format with no negative zero is stored as its one zero (`FloatFormat.encode`), so `copysign(+0, -1)` and
`ceil(-0.5)` are that zero there. The statements of this section that a result is a value of the format are for a format that holds it, and each
operation's file names its condition.

### Lemma Im: the image of an interval

Let f be a real function on an interval D, and let J = {j_1 < ... < j_m} be a finite set of points of D such that f
is monotone (non-decreasing or non-increasing) and continuous on each piece of D \ J, the open intervals between
consecutive points of J and the two outer ones. Write f(j-) and f(j+) for the one-sided limits at a point j of J;
they exist because f is monotone on each side. For a closed interval X = [a, b] in D, let

    S(X) = { f(a), f(b) }
           union { f(j) : j in J, a <= j <= b }
           union { f(j-) : j in J, a < j <= b }
           union { f(j+) : j in J, a <= j < b }.

Then for every y in X, min S(X) <= f(y) <= max S(X).

*Proof.* If y is in J, f(y) is in S(X). Otherwise y lies in one piece P of D \ J, and Q = P intersected with X is
an interval that holds y. f is monotone on Q, so f(y) lies between the infimum and the supremum of f on Q, which
are its limits at Q's two ends. An end of Q is a or b, where the limit along Q is f(a) or f(b) by continuity on the
piece (when the end is not in J), or it is a point j of J, where the limit along Q is f(j+) for a left end and
f(j-) for a right end. Each of those values is in S(X): a left end j of Q satisfies a <= j < b, and a right end j
satisfies a < j <= b. []

**The bounds are attained or approached.** Every element of S(X) is a value of f on X or a limit of such values, so
no enclosure of f(X) that is an interval can be narrower than [min S(X), max S(X)] by more than its ends being open.
An end may be moved inward, to the nearest value of the output set inside, only where all three hold:

- the extreme is a one-sided limit that f does not attain on X;
- no attained member of S(X) equals it (`threshold(x, 0, 0)` on [-1, 1] has the limit 0 from above and the
  attained value 0, and keeps 0);
- the output is f's value itself, a member of a discrete set (a float format, the integers), with no rounding
  after f.

Where the output is f's value rounded once (`remainder`'s addition: the stored a = -1e-30 and b = 1 give
fl(1 - 1e-30) = 1.0, the limit itself), or f's value is not a value of the format (a scalar the format does not
hold), the limit stays as the real end and the one rounding is applied to it.

**Where the bounds are wider than the image.** [min S(X), max S(X)] is the smallest interval that holds f(X). The
forms below are valid and wider, and are not called exact: the whole range of Many jumps; the hull over the two
readings of an operand that may be either; the radius of an integer read in a floating-point format; and a
format's full range for a bitwise operation on an uncertain integer.

**Several operands.** For a function of two operands that is monotone in each on every piece (`maximum`,
`minimum`, `fmod` and `remainder` between their jumps), the lemma is applied in one operand at each end of the
other: the extremes of a function monotone in each operand over a box are at the box's corners, and the jump set
of one operand is taken at each corner of the other. For a function with jumps in both operands (the remainders)
this is proven in `remainder.md`, Lemma Rm3. `copysign` in its first operand is s |x|, with the jump set {0}
(`sign.md`).

**Mixed integer and float operands.** `copysign`, the comparisons, `maximum`, `minimum`, `fmax`, `fmin`, `fdim`,
`clip`, the remainders, `fma`, and `where` read an integer operand beside a floating-point one as Integers read in a floating-point format reads it (the value n
with that section's radius), which lists them. Where such an operation returns the integer and the float format does not
hold it, the reference is the integer rounded once into that format (`maximum` of the int64 16777217 and the float32
0.0). A float scalar beside a bool or integer tensor follows the same section: F is float32, the integers are read
with that section's radius, and a selecting scalar has rule (a)'s gap in float32, so `equal(x, 16777216.0)` at the
int64 x = 16777217 is "either". Only an integer scalar beside an integer tensor, or beside a bool tensor (int64), is
exact with no gap (x < 300 on uint8 is true everywhere).

**Many jumps.** `frac`, `fmod`, and `remainder` jump at every integer or every multiple of the divisor, and
`ieee_remainder` at every odd multiple of b / 2. Where X holds more than three such points, S(X) is replaced by
the function's whole range on those pieces ([0, 1), (-1, 0], or (-1, 1) for `frac`; [0, |b|), (-|b|, 0], or
(-|b|, |b|) for `fmod` and `remainder` by their signs; the closed [-|b| / 2, |b| / 2] for `ieee_remainder`, whose
ends are attained), which holds every f(y) by the definition of the range. With three or fewer, S(X) is
evaluated. An open end of a whole range follows the rule above: it moves inward for `frac` and `fmod` on values of
F, and stays the real end, closed by the one rounding, for `remainder`.

**A discrete output.** For a function with values in the integers or in {false, true} (`sign`, the
comparisons, the classifications, logic), [min S(X), max S(X)] is a range of integers, kept as integer-valued
bounds (`result.py`'s `integer_bounds` for an integer or bool output; `sign` of a float tensor keeps them in its
float format), and it is one value unless X holds a point of J.

### Zeros of opposite sign at a tie

The value of an exact-value operation is a real number or an infinity, and a real zero has no sign. Where the
operation's rule leaves the sign of a zero result to a choice between operands that are both zeros (`maximum` and
`minimum` of +0 and -0, `relu(-0)`, `max` and `min` over elements that hold both zeros, a pool's window, and
`softshrink` inside its band), the reference takes IEEE 754-2019's value (`maximum(+0, -0)` is +0, `minimum` is -0,
`relu(-0)` is +0), and the bounds hold both zeros at that element. Both are the real number 0, so the tolerance is
0 there and `covers()` accepts either encoding. The same holds wherever two correct formulas for a zero result
give it opposite signs: a kernel's branch at x = 0 (`elu`), the sign of a divisor (`sinc` at a negative integer),
or a mask times a negative gradient (`sinc`, `hard_sigmoid`, and `hard_swish` backward). The reference takes the
zero its file states, and the bounds hold both. C's `fmax` and `std::max` leave the same choice open, and the
kernels measured make it differently.

### NaN operands

An exact-value operation whose value is a float returns NaN where an operand that its value depends on is NaN,
with the exceptions below, each a rule of IEEE 754 or of PyTorch where the mathematics defines no value (G3). An
operand the value does not depend on does not make it NaN: `heaviside(x, NaN)` is 0 or 1 for x != 0, and `where`
ignores a NaN in the operand it does not choose. An operation that returns a bool returns a bool for a NaN
operand, by its own rule.

- `fmax` and `fmin` return the other operand (IEEE 754-2019's maximumNumber and minimumNumber), and NaN only when
  both are NaN. For a signaling NaN operand the reference is the same, and `may_be("nan")` is set: IEEE 754-2008's
  maxNum returns NaN there, and some kernels do. A signaling NaN is one whose quiet bit, the significand's top
  bit, is clear; a format with one NaN encoding has none.
- A comparison with a NaN operand is false, but `not_equal`, which is true. `isunordered` is true.
- `sign(NaN)` and `heaviside(NaN, b)` are 0, PyTorch's value on every device.
- `copysign(x, NaN)` takes the NaN's sign bit, as IEEE 754's copySign does.
- The truth value of a NaN is true (it is not equal to zero), and so are the logical operations' readings of it.
- A classification reads a NaN by its definition: `isnan` is true, and the others are false.

### A scalar parameter

A scalar parameter s is a real number given as a Python number, and the reference uses s itself. Where the
reference's value with s is not a value of the output format, it is rounded once. An implementation holds the
tensor in a format F and rounds s into a format before it uses it. There are two kinds of parameter, with one rule
each.

**(a) A parameter that only selects**: `threshold`'s threshold, `hardshrink`'s lambda, a scalar in a comparison,
`hardtanh`'s and scalar `clip`'s bounds, a scalar operand of `maximum` and `minimum`, and `logit`'s eps, a clamp
bound. The operation compares x with the parameter and returns x, the parameter, or another given value, or, for
`logit`, a function taken at x clamped by the parameter. The default bounds hold the reading s' = fl_F(s), rounded
to the tensor's format whatever the default compute format is. Another reading is named by the
operation's own argument `held=H` (`threshold(x, t, v, held=H)`), which sets s' = fl_H(s). H is a format or a sequence of formats, each
rounding in turn, as `multiply.md`'s Held scalars takes them. A device that converts a selecting scalar to a 16-bit
format through float32 is held=("float32", F), and the CPUs' 16-bit `threshold`, which compares in float32, is
held="float32"; how `hardshrink`'s lambda, `threshold`'s threshold, and a comparison's scalar are read was
measured per device on PyTorch 2.15.0 on the macOS arm64 CPU and MPS and the Linux arm64 CPU and CUDA, and 2.14.1 on the Windows x86 CPU. For an integer tensor with a float scalar, in the operations of Mixed
integer and float operands, F is float32. In a format with no infinity, a finite selecting scalar past the largest
value M is read as M and an infinite one as itself: the reading never becomes NaN, so `clip(x, max=inf)` there
returns x. In a format with an infinity, a scalar at or past the overflow threshold (M plus half a unit of M's last
place) has s' = fl_F(s) that infinity by the overflow rule, and one between M and that threshold reads as M; so
float32 `greater(x, 1e39)` at x = +inf holds both outcomes.

*The model.* The implementation computes the operation with s' in place of s. As a function of the parameter the
operation is piecewise monotone with a jump only where the parameter crosses x, so by Lemma Im in the parameter over
the interval between s and s', the bounds hold f(x; s) and f(x; s'). For an x that does not lie between s and s'
(ends included) and whose result is neither the parameter nor a function of it (`logit` at a clamped x), the two are
equal and the bounds are the reference. Where the result is a function of the parameter, the bounds hold the
function at both readings. The normal answer uses s'. With `flush_to_zero`, a selecting scalar whose reading s' is
below the read threshold also has the zero reading of its sign, joined as an end of the parameter's gap: float32
`greater(0.0, -1e-40)` may be false, and `threshold(-0.0, -1e-40, 5)` may return 5.

*An uncertain x.* Where x is an earlier result, the scalar is an operand with the box [min(s, s'), max(s, s')]
beside x's box, and the jump set J holds both s and s'. The bounds are the image over both boxes, joined, where the
result may be the scalar itself, with `convert_float_format.md`'s bounds of it, as for an exact x; not the image of
x's box at s joined with the gap's values at x's midpoint: `threshold(x, 0.1, 10)` with x's box [float32(0.1), 0.2]
holds 10, because the stored x may be float32(0.1), which the reading s' does not exceed.

*A scalar that is the result* (`threshold`'s fill value, a bound that `hardtanh` or scalar `clip` returns, a scalar
operand that `maximum` or `minimum` returns, and a scalar branch of `where`) is `convert_float_format` of the
given number into the output format, with that operation's reference, model, and settings
(`convert_float_format.md`), as `views.md` treats `pad`'s value. It is not a value with the tolerance 0 by rule: a
compute format narrower than the number's allows the passage through it. Only scalars that are the result were
measured.

*How a number reaches a 16-bit type.* A kernel that casts a double or an integer to its 16-bit scalar type uses the
type's constructor, which the compiler of that code chooses: bfloat16 is built only from a float, so the number
passes through float32 first, fl_bf16(fl_32(s)), everywhere; float16 is built from the native half type in code
compiled for ARM outside CUDA (the Mac's and the Spark's CPU kernels, and MPS's host code), one rounding fl_16(s),
and from a float on x86 (Windows) and in every CUDA kernel, host side included, even on the ARM Spark,
fl_16(fl_32(s)). The measurement agrees (PyTorch 2.15.0 on the macOS arm64 CPU and MPS and the Linux arm64 CPU and CUDA, and 2.14.1 on the Windows x86 CPU): the Mac's CPU and MPS read `hardshrink`'s float16 lambda directly, and the
Spark's CUDA and Windows through float32. The rule covers constructor casts only (`Scalar::to`, `(scalar_t)x`,
`static_cast`). Two other paths are not constructor casts. (1) The CPUs' 16-bit arithmetic kernels
(`mul`, true `div`, and the reduced-float scalar branch of `div_trunc_kernel` and `div_floor_kernel`) read a Python
scalar, or a CPU tensor of shape () in their second place, as fl_32(s),
`original_scalar_value<opmath_t>`, and compute in float32, with no rounding into F. CUDA's opmath kernels are taken
to read it alike (inferred), and MPS's arithmetic with a Python scalar was not read. The formulas that pass an
operand of shape () to `mul` or true `div` as the second argument are:

- `divide`'s divisor;
- `hypot`'s grad_y, `grad * y / result`;
- `atan2`'s two gradients;
- `xlogy`'s and `xlog1py`'s grad_y, `grad * x / y` (or `/ (1 + y)`), with a 0-d y (true `div`'s second argument)
  or a 0-d x (`mul`'s).
- `fmod`'s and `remainder`'s grad_y with a 0-d y, `-grad * x.div(y, rounding_mode=...)`, whose quotient's
  reduced-float scalar branch (BinaryOpsKernel.cpp:215-219 and 312-316) reads y as fl_32(s) and computes in float32;
  with a 0-d x the quotient is the generic kernel in the array's format, path (2) (`remainder.md`, Backward).

With a 0-d x, their grad_x is `xlogy(grad, y)` masked where x == 0 (derivatives.yaml), so x enters it only through
that comparison. Measured on PyTorch 2.15.0 on the macOS arm64 CPU, at 4096 elements and a float64 or float32 0.3
beside a float16 or bfloat16 array: the divisor's quotient and atan2's gradients, and xlogy's and xlog1py's with a
0-d x, are covered at fl_32(s) and not at fl_F(s); with a 0-d y, xlogy's and xlog1py's gradients are covered at
either reading, on 20 of 20 seeds each. hypot's grad_y also divides by the forward's output, which read s at fl_F(s),
so no one reading describes it: it missed on 8 of 20 seeds at fl_F(s) and on 2 of 20 at fl_32(s). (2) A value that reaches a kernel as an operand of the tensor's own type, through a
tensor copy (`.to()`) or TensorIterator's cast of a wrapped Python scalar (a comparison's scalar on the CPUs, a
scalar divisor of `fmod` and `remainder`), is read per device as the comparisons and conversions measured on those
versions read it: in float16 the Mac's CPU directly, and the Spark's CPU, Windows, CUDA, and MPS through float32,
("float32", F); in bfloat16 through float32 everywhere. MPS's entry is measured for comparisons only; its scalar-divisor route was not read (`remainder.md`). On
CUDA the scalar is read by `iter.scalar_value<scalar_t>`, a constructor cast compiled by nvcc, which gives the same
("float32", F) value. Every file that names a constructor cast of a scalar or a count into a 16-bit type
reads it by this rule; a count reaches float32 and float64 directly, fl_F(n). For an integer count n,
fl_16(fl_32(n)) = fl_16(n) always, and fl_bf16(fl_32(n)) = fl_bf16(n) up to 2**24.

**(b) A parameter or constant that enters the value by arithmetic**: `leaky_relu`'s slope (`prelu`'s weight is an
array of the tensor's format, which no device rounds), `softshrink`'s lambda, a scalar divisor of `fmod` and
`remainder`, `elu`'s alpha, scale, and input_scale, `deg2rad`'s pi / 180 and `rad2deg`'s 180 / pi, ln 2 and ln 10 in
the gradients of `exp2`, `log2`, and `log10`, `sinc`'s pi, `logaddexp2`'s 1 / ln 2, `cross_entropy`'s
label-smoothing constants, and `mse_loss`'s 2 / n. The default model takes s exactly, as `multiply.md` and `add.md`
take a scalar, so the default holds no rounded reading. A kernel that rounds s to a format H first is a named
algorithm, its bounds measured from the reference by Lemma 3 (`multiply.md`, Held scalars):

- `multiply_held_scalar(H)` for `leaky_relu`;
- `add_held_scalar(H)` for `softshrink`, which is `subtract` and `add`;
- `fmod_algorithm(held=H)` and `remainder_algorithm(held=H)` for a scalar divisor, with a 16-bit divisor's H read by
  How a number reaches a 16-bit type, and `formula=True` with `held=H` on both for a floating-point operand of shape
  () of either place beside an array with dimensions (Held pairs, below), whose readings their docstrings name
  (`remainder.md`, Backward);
- `cross_entropy_algorithm(held=H)` and `mse_loss_algorithm(held=H)` for the losses' constants (`losses.md`);
- `formula` and `exp_minus_one` on `elu_algorithm`, and `formula` on `deg2rad_algorithm`, `rad2deg_algorithm`,
  `exp2_algorithm`, `log2_algorithm`, `log10_algorithm`, `sinc_algorithm`, and `logaddexp2_algorithm`, whose
  kernels round the constants to the compute format (`elu.md`, `deg2rad.md`, `exp2_log2.md`, `sinc.md`,
  `logaddexp2.md`);
- `sixth="float32"` on `hard_sigmoid_algorithm` and `hard_swish_algorithm`, whose kernels take 1 / 6 as a float32
  value (`hard_sigmoid.md`).
- a scalar operand of `divide`, `squared_difference`, `hypot`, `atan2`, `logaddexp`, `logaddexp2`, `xlogy`, and
  `xlog1py`: a Python float, or a floating-point array of shape () beside an array with dimensions, which the default
  takes by its value. Their held methods are `divide_held_scalar(H)`, `squared_difference_held_scalar(H)`, and
  `held=H` on `hypot_algorithm`, `atan2_algorithm`, `logaddexp_algorithm`, `logaddexp2_algorithm`, `xlogy_algorithm`,
  and `xlog1py_algorithm`, alone or with their `formula` (Held pairs, below). PyTorch's CPU casts a tensor of shape ()
  to the array's format first (path (2)), except where it reaches `mul` or true `div` as the second argument (path
  (1)), as its list names. Each method's docstring names PyTorch's reading per output; hypot's gradient of an
  operand of shape () reads it both ways and is a stated limitation. Of Python numbers, `xlogy` and `xlog1py` wrap the scalar
  and cast it to the result's format (the tensor operand's floating format, or float32 beside an integer or bool
  tensor) (path (2); float32 `xlogy(1.0, 1 + 1e-8)` reads y as 1.0 and gives 0.0, where the reference is about
  1.0e-8), and `divide` reads it by path (1); `logaddexp`, `logaddexp2`, `atan2`, and `hypot` raise TypeError for a
  Python number (their `other` is a Tensor only).

Such a parameter moves every element it reaches: x - s against x - fl_H(s), and R(a, s) against R(a, fl_H(s))
(`remainder.md`, A scalar divisor). The normal answer of the default uses s, and that of a held algorithm fl_H(s).

*Held pairs.* A held method of a two-operand operation f (`HeldPairAlgorithm`) rounds its one scalar operand s, a
Python float or a floating-point array of shape () beside a floating-point array with dimensions, through the formats
of H in turn, as `multiply.md`'s Held scalars does: s' = fl_H(s). A Python float becomes that value. An array keeps its
own format G, which must hold s'; the method raises ValueError where it does not (float16 65504 read in bfloat16 is
65536). An earlier result of shape () has no one value to round, and raises ValueError. The implementation is then f's
model, or its named method (a `formula`), on the operands x and s', so its interval and its finite range come from
them alone, as the model's theorem gives them for those inputs. Lemma 3 holds for any reference, so the bounds are
measured from f's reference at s as given: |output - ref| <= max(hi' - ref, ref - lo') for every finite output, and the
range need not hold the reference. The gradient of an array s is f's gradient in s at the pair (x, s'), in G: its copies
summed as f's backward sums them, the narrow form included (Gradients of exact-value operations), measured from the
reference gradient at s. A gradient of x is likewise f's at (x, s'). Each output is measured for the compute format a
query names, and `"compute"` in H is that format, so an implementation that reads s in float32 whatever it computes in
is H = float32.

### Flush to zero

Under the flush-to-zero option (Flush to zero between formats), an input element may be read as a zero of its
sign where its magnitude is below R1's read threshold t, and a result may be a zero of its sign where it is below
R2's threshold. Under the default compute format no float16 value is below the read threshold (float16 is held
in float32, whose smallest normal number is below every nonzero float16 value), so nothing flushes there. For an
exact-value operation f and an operand x with 0 < |x| < t:

**(a) The operand has two readings**, itself and a zero of its sign. The bounds are the hull of the operation's
values at those two readings, f(x) and f(0), and not Lemma Im's image of the interval between them: no value
between x and 0 is read. For a divisor of a remainder the zero reading adds the NaN that IEEE 754 gives a zero
divisor, and nothing else.

**(b) The result may be a zero.** Where f(x) != 0 is below R2's threshold in magnitude, the bounds also hold 0.

**(c) A selection may return a stored operand.** `maximum`, `minimum`, `fmax`, `fmin`, tensor-bound `clip`, `max`,
`min`, the pools, `cumulative_max` and `cumulative_min`, and a selection against a scalar bound (scalar-bound
`clip`, `relu`, `relu6`, and `hardtanh`, by the same selection code) compare operands and return one of them. An
implementation that compares the flushed readings and returns the stored value returns, where the largest reading
among the operands of a selection step is a zero (the smallest, for a minimum), any one of the operands that read as
a zero, and carries it past the rest (float32 `max` of 2**-140, -2**-140, and -1 may return -2**-140; `clip` takes
its max step and then its min step, so `clip(-2**-140, 2**-140, 1)` may return -2**-140). The bounds there hold
every one of those operands (their least to their greatest), in addition to (a). The same holds for a kernel that
tests an operand against zero and returns that operand (MPS's float32 `xlogy` and `xlog1py` at a subnormal x, where
y is not NaN: `xlogy.md` and `xlog1py.md` apply the same treatment to those rounded operations).

*Why this is the option's meaning and not a kernel's deviation.* Reading values below the threshold as zero in a
comparison (denormals-are-zero) changes what the comparison sees and not what a move instruction copies; (c) is a
tie under that reading, treated as Zeros of opposite sign at a tie treats a tie of zeros. Measured on Apple's MPS,
which always flushes (PyTorch 2.15.0), in float32 only: on every subnormal
float32 value and 33,554,432 pairs, every output that differs from the exact operation is one of (a), (b), and
(c), and no output differs where no operand or result is subnormal.

Without the option none of (a), (b), or (c) is in the bounds.

### Gradients of exact-value operations

An operation that returns a bool or an integer (the comparisons, the classifications, `signbit`, the logical
and bitwise operations, the conversions, `all`, `any`, and `count_nonzero`) has no backward.

Where an operand was broadcast, its gradient is the sum over the copies broadcasting made of it. The reference is
the exact sum over the copies of the exact per-copy values, rounded once (`multiply.md`, The backward). The default
model is the per-copy model summed by `sum.md`'s model with the copies as results as inputs, a chain widened to hold
that reference (A chain's range holds the reference), as `squared_difference.md` does; it holds
PyTorch's kernels, which store each per-copy value in the tensor's format and add them by `sum_to`, under
`any_order`, and under the normal standard only where `sum_to` adds in index order or in lanes of 2 or 4 (bfloat16
`prelu` with one shared weight, x = (-(1 + 2**-7), -3 * 2**-8), grad = (-(1 + 2**-7), 1): the exact sum 1 + 2**-8 +
2**-14 rounds once to 1.0078125, while PyTorch stores 1 + 2**-6 and gives 1.0). Where the gradient's format does
not hold the operand's (a float64 array of shape () beside float16 arrays, or a float16 one beside bfloat16),
PyTorch stores each per-copy value and sums the copies in the gradient's format, and only then converts the sum to
the operand's: the bounds also hold that form, the same model in the gradient's format converted (exactly where the
operand's format holds it, else rounded once), and the reference is unchanged. A file's
one-rounding or tolerance-0
statement for a gradient holds per copy, before that sum. A named method's stored products are summed the same way.

Where f is differentiable at x, the gradient is `grad` times f'(x), and f'(x) is 0 or +-1 for every operation of
this section except `fmod`, `remainder`, and `ieee_remainder` in their second operand (minus the truncated, floored,
or nearest-integer quotient) and the products `leaky_relu`, `prelu`, and `square` proven in their own files. The
factor reaches `grad` in one of two ways, following PyTorch's formulas:

- it multiplies `grad` (`abs`, `copysign`, the slope products, the remainders' divisor): a factor 0 times an
  infinite `grad` is NaN, and a factor 0 times a negative `grad` is -0;
- it selects `grad` or +0 (`maximum`, `minimum`, `fmax`, `fmin`, `clip`, `relu`, `hardtanh`, `threshold`,
  `hardshrink`, `softshrink`, and `where`): a masked element is +0 whatever `grad` is. `sign` and the roundings to
  an integer give +0 everywhere, and `frac` gives `grad` itself;
- `fdim` is neither alone: x receives `grad` and y receives -`grad` where x > y, both receive +0 where x <= y,
  and both receive NaN at a NaN operand (`minmax.md`).

At a point where f is not differentiable the mathematics defines no value, and the reference follows PyTorch's
CPU kernel (G3):

- at a kink (`relu` at 0, `hardtanh` and scalar `clip` at a bound, `threshold` at its threshold, `hardshrink` and
  `softshrink` at +-lambda), 0; the bounds hold 0 and `grad`, since PyTorch's devices disagree there;
- at a tie of two operands (`maximum`, `minimum`, `fmax`, `fmin`, and tensor-bound `clip` where lo < hi),
  `grad / 2` to each; where x = lo = hi, x receives `grad` and both bounds 0 (`minmax.md`);
- at a NaN input of `relu` and `threshold`, `grad`, and of `hardtanh`, `hardshrink`, and `softshrink`, 0, the CPU
  kernel's vector body; the bounds hold 0 and `grad`, which PyTorch's other paths give.

**An uncertain input.** Where the operand's box holds a kink, a tie, or a jump, the gradient's bounds are the hull
of `grad` times the derivative's values on the pieces the box meets (Lemma Im applied to the piecewise constant
derivative), together with the value at the point itself. A stored value that the operand's flags allow (a NaN,
an infinity) is one more value of the operand: the exact-input rule for it joins the bounds and the flags.

**Flush to zero.** Under the option an operand below R1's read threshold has its zero reading too, and the
gradient's bounds hold the mask or factor at both readings: `relu`'s mask at x = 2**-140 may read false and give +0,
`abs`'s factor sign(x) may be 0, a tie of two operands that read as zero gives `grad / 2`, and where the largest
reading of a `max` (the smallest, of a `min`) is a zero its tie set holds the elements that read as zero. A gradient
that is an arithmetic result (`grad` times a factor, `grad / 2`) may itself be a zero where it is below R2's
threshold. Measured on MPS (PyTorch 2.15.0) in float32 only: `leaky_relu`'s gradient at 1.4e-45 gives the
slope, and the gradients of `abs`, `copysign`, and `square` show the zero readings.

## Bool results

A bool result's `rounded` is a bool array. Its bounds `low` and `high` are bool arrays with low <= high (false <
true), built as integer bounds limited to 0 and 1; `tolerance()` is `high - low` as a float64, 0 or 1; `covers()`
accepts an output b with low <= b <= high. A bool has no radius between its values, so a later operation reads a
bool result's element as "false" (high is false), "true" (low is true), or "either", and takes, where it is
"either", the hull of its outputs over both readings: for `where`, the hull of both branches; for a logical
operation, the range of its truth table over the readings; for `all`, `any`, and `count_nonzero`, the count of
elements that must be true to the count that may be.
