# losses: proof

`exactref.l1_loss`, `mse_loss`, `nll_loss`, and `cross_entropy` each return one formula's value. This file proves
that the reference output of each is the exact value of its whole formula rounded once, and that `tolerance()`
bounds every implementation of its model, a fixed chain of operations this library has.

**Inputs.** The four take real floating-point inputs only. A complex, an integer, or a bool input raises
TypeError, under every reduction. `l1_loss` and `mse_loss` take a reduction and no weights, and
their x and y of two float formats are promoted as `subtract` promotes them (PyTorch's binary op), the output
format the promoted one; `nll_loss` and
`cross_entropy` take class weights. Class weights and probability
targets are in the input's format, and raise TypeError otherwise. `cross_entropy`'s label smoothing e is a
number in [0, 1], and raises ValueError otherwise; e = 0 is the loss without it.

## The reference and the model

**The reference** is the exact value of the loss at the given inputs, rounded once to the output format in the
rounding direction asked for. Nothing is rounded between the formula's steps. `exact` holds that value
(`foundations.md`, The exact output).

**The model** is a fixed chain of calls in which each call takes the earlier call's result as an operand, with
its bounds (`foundations.md`, Results as inputs). Each step is rounded as its own model says and stored in its
own output format.

**Claim.** `tolerance()` is at least |output - ref| for every implementation that computes the chain's steps,
each as an implementation of that step's model.

**Proof.** By induction on the steps, each step's bounds hold its stored output. The first step's do by its own
proof. If every stored operand of a step lies within its radius of the value that step's reference used, or is a
value its flags allow, the step's proof for results as inputs gives bounds that hold its stored output, which is
what the next step needs. So the last step's range holds the output. Lemma 3 measures that range from the
loss's reference, which it does for any reference (`foundations.md`, Lemma 3; `multiply.md`, Held scalars,
states it so). The range is then widened to hold the reference (`foundations.md`, A chain's range holds the
reference): the reference is the output of a correct implementation, one that computes the formula exactly and
rounds it once, though the chain on rounded intermediates need not reach it. []

**The normal answer** is the chain with every step's roundings made, each to nearest even: the last step's
normal answer on the earlier steps'.

**A weighted sum is one product.** Wherever a chain sums terms times weights, that step is one `matmul` call,
the row of the terms times the column of the weights, and not `multiply` followed by `sum`. matmul's model rounds
each product to the compute format or fuses it into its addition (`matmul.md`, The tolerance, Model), so it
holds a kernel that adds term times weight into a running sum either way, in the orders its standard holds
(The three reductions, Which standard holds a kernel). `multiply` then `sum` would hold only a kernel that
stores the rounded products.

**16-bit tensors.** In float16 and bfloat16 the default runs each step in float32 and rounds it into the tensor's
format F: one rounding to F per step, not one for the chain. PyTorch's kernels do not, by their sources: the
composites store each product and each partial result in F before the next step (the probability form's -(x * q [*
w]).sum(), label smoothing's weighted per-sample sum -(x * w).sum(class_dim), the mean by N, and the label
smoothing's mean), and the CPU `nll_loss` kernel holds its products and
partial sums in the tensor's own type. So the default does not hold them. With float16 probability targets, none, x =
(0, 0, 0), and q = (0.02545166015625, 0.52783203125, 0.447021484375), the composite gives 1.099609375 and the
reference is 1.0986328125. The setting that describes them is `tolerance(compute=<the tensor's format>)`:

- a kernel that rounds every product to F and every partial sum to F is, by its definition, an implementation of
  matmul's model with the compute format F (`matmul.md`, The tolerance, Model: each product rounded to the compute
  format, and the products accumulated in it), and of `sum`'s, `mean`'s, and `divide`'s with it. That setting's range
  holds it under `any_order`, and under the normal standard only where the kernel adds in index order or in lanes of 2
  or 4. The CPU `nll_loss` kernel's cascade is neither, so it is held under `any_order`; its mean divides by the
  count read as fl_F(fl_32(n)), which that setting holds in float16 and in bfloat16 up to 2**24; past 2**24 the
  CPU bfloat16 forward is not covered (`count="format"` changes the backward's divisor only);
- a kernel that stores the products in F and then adds them in another format is not that: its steps there are
  `multiply` into F and then `sum`, a chain, and the one product call does not hold it under either setting.
  CUDA's weighted 2-D `nll_loss` forward in 16 bits is one (`Loss.cu`: each input times its weight is a 16-bit
  product, then summed and divided in float32); The
  format the 16-bit `sum` kernels accumulate in was not read for these forms;
- the mean by N and the label smoothing's mean are, on a 16-bit tensor, a sum stored in F and then a division
  in F: the chain `divide(sum, n)`, two roundings to F, which no setting of the loss names;
- MPS's `nll_loss` forward stores `at::sum` of the per-sample losses in F and divides by a total weight also
  stored in F (`LossOps.mm`): a chain, two roundings to F, outside the default (bfloat16 unweighted mean over the
  picked -1, -(1 + 2**-6), and -(1 + 3 * 2**-7): the sum 3.0390625 is stored as 3.03125 and the result is
  1.0078125, where the reference is 1.015625); CUDA's `nll_loss2d` forward adds per-block sums by atomics in F,
  in any order, also outside it;
- for `cross_entropy` the setting describes the steps after Z only. `log_softmax`'s own 16-bit kernel is its
  named method (`log_softmax.md`, The method), not this setting.

The losses were recorded on the devices in float32 only. Every statement here about 16-bit tensors comes from
the sources, not from a measurement.

**An earlier result as an input** enters the chain's first step with its radius. The reference uses its rounded
values.

## The references' kernel

Some of these references are one existing call, and this file says so where they are. The others are formed by
the losses' own routine, `csrc/losses.c`, which computes three things.

**(a) An exact sum of products.** Every finite input is a dyadic rational m 2**e. The routine reads the operands
as integers and forms a sum of their products as one integer at the exponent of its finest term, as the product
kernel does (`matmul.md`, The reference output). Integer arithmetic is exact, so the integer is the sum.

**(b) The exact quotient of two such sums, rounded once.** With S = s 2**a and W = w 2**b, w not 0, the quotient
S / W is a fraction of integers. A value v of the output format, or the midpoint of two neighbours, is compared
with it by the sign of an integer, so its rounding in any rounding mode is decided without approximation, ties
included: the quotient rounding `divide.md` proves (The reference output). `exact` holds the fraction's value
itself where it fits 128 bits, else its 128-bit rounding with a radius of half a unit (`foundations.md`, The
exact output). Where W is exactly 0 the quotient is IEEE 754's on the exact numerator: NaN for 0 / 0, and for a
numerator that is not 0 an infinity of its sign, W's zero being +0 (`divide.md`, The reference output, Special
values). The forward and the backward take this one rule. Where the numerator is not exactly known (a sum over
log_softmax's enclosures, (c) below), its sign is decided from its enclosure, and the cap is reached where the
enclosure never excludes 0. A class weight that is not finite follows IEEE rules on the terms it multiplies and
on W, which is then the IEEE sum of the weights.

**Zero coefficients.** A term whose coefficient is exactly 0 (a class weight of 0, a target probability of 0, a mixing
scalar of 0) and whose other factor is finite is dropped: it is an exact zero, and it is not a term of the sum. Where
every term is dropped the value is a zero, with the product call's sign: +0, or -0 when rounding toward -inf, and for
one product that is not a reduction the sign of its factors (`matmul.md`, The reference output). So is `nll_loss`'s
element under none whose weight is 0 and whose picked element is finite. A zero coefficient against a factor that is
not finite is not dropped: 0 times an infinity has no mathematical value, so it follows IEEE 754's rule and is NaN, as
PyTorch gives.

**(c) A directed sum over log_softmax's enclosures.** `softmax.c` encloses each exact log-probability at q bits
(`log_softmax.md`, The reference output, The kernel). The routine multiplies each enclosure by its coefficient, a
fraction from (a) and (b) enclosed at q + 64 bits, adds the products, and divides by the divisor, every
operation with each end rounded outward. By the inclusion property (`foundations.md`, Directed dyadic
arithmetic) the interval it ends with contains the loss. It is decided where both ends lie in one unit interval
(`foundations.md`, One unit interval), and `exact` holds that interval. q doubles while it is undecided, to the
cap, where the operation raises `ReferenceUnavailableError`, as `softmax.md` (The reference output, The kernel)
has it.

*Far below the format.* `softmax.c` encloses the weight of an element more than 2**40 below its row's largest
from 0 to exp(-2**40) at every q, so an enclosure that rests on such a weight has a width that does not go to 0.
The routine takes the rule `softmax.md` and `log_softmax.md` take there (`softmax.md`, The reference output,
Just below 1, and far below the format): a value enclosed from 0 is decided where its upper end is below a
quarter of the output format's smallest step. Every such value rounds alike in every rounding mode, to a zero
or to the smallest step on its side, and a point there stands for it in the entry (`foundations.md`,
Elementwise library functions, Far outside the format). For x = (2**41, 0) with target 0 the loss is
log(1 + exp(-2**41)), enclosed from 0 to at most exp(-2**40): it is decided by this rule, at the first q.

*Next to a grid point.* An enclosure that rests on such a weight can also end exactly on a grid point of the
rounding that the value does not attain: a softmax weight enclosed up to 1, or down from 0, is strictly between
the two, so a value 1 - P or -1 + P lies strictly on one side of 1 in magnitude. The routine then takes the unit
interval that ends at that grid point, as `softmax.md` does just below 1 (The reference output, Just below 1,
and far below the format): the value is strictly inside it, which is all the unit interval's argument uses
(`foundations.md`, One unit interval). In the backward, x = (2**41, 0) with target 1 and g = 1 has the
gradients P_0 and -1 + P_1, with P_0 enclosed in [1 - exp(-2**40), 1] and P_1 in [0, exp(-2**40)]: both have a
magnitude strictly below 1 and are decided by this rule.

## The three reductions

Let the loss's elements before the reduction be v_1 .. v_m, and S their exact sum.

- **none**: the elements themselves, each its exact value rounded once.
- **sum**: the reference is S rounded once. The model's last step is `sum` (`sum.md`), or the `matmul` call
  above where the terms carry weights.
- **mean**: the reference is S divided exactly by a divisor and rounded once. The divisor is one of three:
  - *the count n of the elements summed*. The reference is S / n, which the product kernel's reference with a
    divisor forms: an existing call (`mean.md`, The reference output; `foundations.md`, Lemma P). The model's
    last step is `mean`: the sum accumulated in the compute format and one true division by the count, held as
    n or as n rounded to the compute format (`mean.md`, The model; Lemma P). A kernel that multiplies the sum by
    a rounded reciprocal of the count is not in that model. PyTorch's CUDA mean does so, and `mean.md` gives it
    no named method: it is the chain `multiply(sum(v), r)` with r that reciprocal (`mean.md`, The model, A
    rounded reciprocal). The CUDA outputs of `l1_loss` and `mse_loss` under mean that were measured lie inside
    the default's bounds because the sum's bound is far wider than the two quotients' difference at those
    sizes. That is a numerical cover, not one this model proves;
  - *the summed weights W*, the exact sum of the weights of the elements summed. The reference is S / W by (b)
    above. The model's last step is `divide` of two results, the weighted sum and `sum` of the weights: where
    the divisor's interval does not hold 0, the quotient's range is spanned by the four quotients of the ends,
    widened for the division's rounding, and where it holds 0 there is no bound (`divide.md`, Uncertain
    operands);
  - *the number of samples N*, an exact integer that is not the number of terms summed. The reference is S / N,
    the product kernel's reference with the divisor N. The model's last step is Lemma P's division with N in
    place of the count: the sum's value in the compute format C divided by N or by fl_C(N), rounded to C, then
    the output's rounding (`foundations.md`, Lemma P, whose statement uses only that the divisor is an integer of
    at least 2; N = 1 changes nothing). PyTorch's CUDA kernel divides by a Python scalar as a product with its
    rounded reciprocal, which is not this model: its measured outputs are covered numerically, by the sum's
    slack, as for the count.

The standard (`normal` or `any_order`) is the sums'; a division accumulates nothing (`divide.md`, The model).

**Which standard holds a kernel.** The normal standard's bound is proven for index order and for lanes of 2 and 4
(`matmul.md`, The tolerance), and for no other order. `any_order` is proven for every order that does not overflow. So
a kernel's summation is held under `any_order`, and under the normal standard only where the kernel adds in index
order or in lanes of 2 or 4. PyTorch's `nll_loss` kernels add in neither named order: the CPU kernel adds through an
8-level cascade of partial sums, CUDA's adds in one stripe per thread and then folds the stripes, and the `nll_loss2d`
CUDA kernel adds as its blocks finish. Each is `any_order`'s. Under the normal standard such a kernel is covered only
numerically, where its output happens to lie inside the bound, and not always. In float32 under the default, take
`nll_loss` under sum, without weights, on 69,907 samples with -p = 2**-24 at samples 0, 65536, 69632, 69888, 69904,
and 69905, -p = 1 at sample 69906, and every other sample 0. The cascade gives 1.0 and the reference is
1 + 3 * 2**-23. The normal range is [1 + 2**-22, 1 + 2**-21], which does not hold 1.0, and `any_order`'s does.

## l1_loss

The elements are v_i = |x_i - y_i|, with x and y broadcast together.

**The reference.** Let s_i be -1 where x_i < y_i and +1 otherwise, decided by comparing the two values. Then
|x_i - y_i| = s_i x_i + (-s_i) y_i exactly, so

    S = sum over i of s_i x_i + (-s_i) y_i.

It is one call of matmul's product, an existing call: the row holds the x_i and the y_i, and the column their
coefficients, +1 and -1. `matmul.md`, The reference output, gives the exact S, and the reduction rounds once.
Under none each element is its own two-term product call.

- **Zero.** An exact zero is +0 in every rounding mode, for an element and for the sum: an absolute value is not
  negative, and IEEE 754 gives |+-0| = +0 and a sum of such zeros +0. The product call's rule for an exact zero
  would give -0 when rounding toward -inf, so the zero's sign is set after the call.
- **Non-finite values.** A NaN element, or x_i and y_i the same infinity, gives NaN, and any other infinite
  element +inf, by IEEE rules on the terms.

**The model.**

    d = subtract(x, y),    a = abs(d),    then the reduction's last step.

- `subtract` rounds each difference once (`subtract.md`).
- `abs` rounds nothing: its value is |d|, which d's format holds. Where d's tolerance is 0, so is a's. Where d
  has a radius, a's bounds are the image of d's interval under the absolute value, 0 to the larger end where the
  interval holds 0 (`foundations.md`, Lemma Im: the image of an interval; `sign.md`, The tolerance).
- none is a; sum is `sum(a)`; mean is `mean(a)`, the divisor the count.

**The roundings.** The reference has one. The model has the differences', then for sum the accumulation's, and
for mean the accumulation's and one division's.

## mse_loss

The elements are v_i = (x_i - y_i)**2.

**The reference.** Each square is the four exact terms of `squared_difference.md` (The reference output), so S
is one call of matmul's product with four terms per element, an existing call, and the reduction rounds once. An
exact zero is +0 in every rounding mode, set after the call, as there. An element with an operand that is not
finite takes its value by IEEE rules on the formula, d_i = x_i - y_i and then d_i d_i, and S is then the IEEE
sum of the elements.

**The model.**

    d = subtract(x, y),    q = multiply(d, d),    then the reduction's last step.

- The first two steps are `squared_difference`'s model (`squared_difference.md`, The model): two roundings per
  element, and bounds that hold one stored d in both places (`square.md`, An earlier result as x).
- none is q; sum is `sum(q)`; mean is `mean(q)`, the divisor the count.

**The roundings.** The reference has one. The model has the differences' and the squares', then the reduction's
as for `l1_loss`.

## nll_loss

The input holds one row of values per sample along the class axis (log-probabilities, in use), and the target
one class index t_i per sample i. The kept samples are those whose target is not `ignore_index`. With

    p_i = the input's element at class t_i, for each kept sample i    (a `gather` view),
    w_i = the class weights' element at t_i                           (an `index_select` view), or 1,

the elements are v_i = -w_i p_i over the kept samples. The views move elements and compute nothing (`views.md`,
The position maps). The elements that are not picked are not terms of the loss: their values, bounds, and flags
do not reach it, whatever they are.

**The reference.**

- **none**: one element per sample: -w_i p_i rounded once at a kept sample, one product (an existing call),
  which without weights is -p_i with nothing rounded, and an exact +0 at an ignored one.
- **sum**: S = the sum over the kept samples of (-w_i) p_i, one call of matmul's product with the row of the
  p_i and the column of the -w_i, or of -1: an existing call. It is rounded once.
- **mean** without weights: S / n, n the count of the targets not ignored: the product kernel's reference with
  a divisor.
- **mean** with weights: S / W, W the exact sum of the w_i of the targets not ignored. No existing call forms
  it: it is the routine's (a) for S and for W and (b) for the quotient (The references' kernel).

**`ignore_index`.** An ignored sample is left out of p, so it is in no sum and in no divisor.

**One sample, weights, and mean.** For an input with no batch axis, S = -w p and W = w, so the exact value is -p for
any finite p and any finite w that is not 0: the weight cancels. The reference is -p, with nothing rounded where the
output's format is the input's. At p = +-0 either zero is accepted.

**The model.**

- none: `negative(p)`, and with weights `multiply(negative(p), w)`. `negative` is `multiply(p, -1)`, which
  changes a sign bit and rounds nothing (`sign.md`, The reference output); an earlier result keeps its radius
  (`matmul.md`, Results as inputs: the deviation is r times |-1|).
- sum: without weights `sum(negative(p))`; with weights the `matmul` call of p and -w.
- mean without weights: `mean(negative(p))` over the kept samples.
- mean with weights: `divide` of the `matmul` call of p and -w by `sum(w)`, w the kept samples' weights.

For an input that is an earlier result, p carries its bounds at the picked positions (`views.md`, A view of a
result).

**The roundings.** The reference has one, and none under none without weights. The model has: under none with
weights one product's per element; under sum the products' (with weights) and the accumulation's; under mean
without weights the accumulation's and the division's; under mean with weights the products', the two
accumulations', and the division's.

**One sample in the model.** For an input with no batch axis, with one kept sample the weighted mean's chain is
fl(fl(-(p w)) / w): one product, a sum of one term, and one division. PyTorch's CPU and MPS kernels compute exactly
that, and its CUDA kernel returns -p (PyTorch 2.15.0+cu132 on the GB10). The chain's range holds the first,
and it is widened to hold the reference, which is the second for a finite nonzero weight. Two CUDA 1-D results are
not covered: with an infinite or NaN weight it still returns -p, where the reference and the chain are NaN; and with
its one target ignored it returns 0 under mean, where the reference is NaN.

**Special cases.**

- No kept sample: the sum is the empty sum, +0 (`matmul.md`, The reference output), and the mean is NaN, with or
  without weights: 0 / 0, and `mean.md`'s rule for no elements (The reference output).
- S = 0 with a W that is not 0: the mean is exactly 0, +0 (-0 when rounding toward -inf) for any sign of W, and
  either zero is accepted, as for a zero loss in `cross_entropy` (The reference output, A zero loss): a kernel's
  IEEE quotient has the exclusive or of S's zero's sign and W's.
- A target index outside [0, C) that is not `ignore_index` raises IndexError.
- Kept samples whose weights sum to exactly 0: the mean is S / 0 by IEEE's quotient on the exact S, NaN where S
  is 0 and an infinity of S's sign otherwise (The references' kernel, (b)). With the weights (1, -1) and the
  picked elements p_1 and p_2, S is p_2 - p_1.
- A picked element that is an infinity or NaN: IEEE rules on the exact terms and their sum. A weight of 0 times
  an infinite picked element is NaN; a weight of 0 times a finite one is dropped (The references' kernel, Zero
  coefficients).

## cross_entropy

Write L_ic for the exact log-probability of class c in sample i, log_softmax of the input x along the class
axis (`log_softmax.md`, The reference output), C for the number of classes, and D for the reduction's divisor
(1 for none and sum). The loss has one of three forms, and each form's sums run over the terms that form has and
over no others.

**Class-index targets.** The loss is `nll_loss` of L:

    A = (the sum over the kept samples i of (-w_i) L_(i, t_i)) / D,

one term per kept sample, the picked one. D is `nll_loss`'s: the count, or the summed weights, of the targets not
ignored. The other classes' log-probabilities are not terms.

**Class-index targets with label smoothing** e, 0 < e <= 1 (e = 0 is the form above). Two parts are mixed:

    loss = (1 - e) A + (e / C) B,    B = (the sum over the kept samples i and every class c of (-w_c) L_ic) / D,

with A and D as above and every w 1 without class weights. Under none, A and B are per sample, and an ignored
sample's element is an exact +0. e is the double given, and 1 - e and e / C are those exact rationals.

**Probability targets.** The target q has the input's shape, one row of class probabilities per sample:

    loss = (the sum over the samples i and every class c of (-w_c q_ic) L_ic) / D,

with w_c = 1 without class weights. none sums over c for each sample, sum over everything, and mean divides the
whole sum by N, the number of samples, whatever the weights are; an empty batch, N = 0, gives 0 / 0, NaN.
`ignore_index` is not used. With label
smoothing q_ic is replaced by (1 - e) q_ic + e / C, exactly.

### Special values

L_ic is -inf at an element of -inf, and a sample with a NaN or a +inf element, or with no kept element, has NaN
in every class (`log_softmax.md`, The reference output). The loss follows IEEE 754's rules on exact values, on
each part separately:

- **A term** with a coefficient of exactly 0 and a finite L is dropped (The references' kernel, Zero
  coefficients). Any other term is its coefficient times its L: exact where L is finite; for L = -inf, +inf
  under a negative coefficient, -inf under a positive one, and NaN under a coefficient of 0; NaN for a NaN L.
- **A part** (A, B, or the probability form's sum) is the IEEE sum of its own terms, divided by D: NaN with a
  NaN term or with infinities of both signs, an infinity with infinities of one sign. D = 0 follows the quotient
  rule of (b).
- **The mix** is (1 - e) times A's value plus (e / C) times B's value, as IEEE 754 has those two products and
  their sum: a finite part under a scalar of exactly 0 is dropped (a finite A at e = 1), and an infinite part
  under it is 0 times an infinity, NaN. The two parts' terms at one element are never joined into one
  coefficient first.
- **A target probability** that is an infinity or NaN is a coefficient like any other, by IEEE rules: NaN gives
  a NaN term, and an infinity gives an infinite term, or NaN against an L of exactly 0. In the backward a NaN g
  gives NaN wherever a coefficient reaches it, and an infinite g follows the same rules.

**Claim.** With class-index targets and no label smoothing, a -inf element at a class that is not the target does
not make the loss infinite or NaN. For x = (2, -inf, 1) with target 0 the loss is finite.

**Proof.** The sample has no NaN and no +inf element and two kept elements, so its row is not NaN, and
L at the target is (2 - 2) - log(1 + e**-1), finite. That is the form's only term for the sample. L at class 1
is -inf, and it is not a term. []

With label smoothing the same input has that -inf as a term of B: (-w_1) times -inf is +inf for a positive
w_1, so B is +inf and the loss is 0 or more times a finite A plus +inf, which is +inf; for w_1 = 0 the term, B,
and the loss are NaN. With e = 1 and an infinite A, (1 - e) A is 0 times an infinity, NaN. With probability
targets, a class with q_ic = 0 and L_ic = -inf gives 0 times -inf, NaN, and with q_ic > 0 it gives +inf.

### The reference

Where every term is finite, each part is a finite sum, and the loss is one sum of exact log-probabilities times
exact rational coefficients over D: the routine's (c), with each coefficient and D from (a) and (b) (The
references' kernel). No existing call forms it.

- **Exact log-probabilities.** A sample with one kept element has L = 0 there, exactly (`log_softmax.md`, The
  reference output). Where every term's L is exactly known, the loss is a fraction, rounded by (b).
- **A zero loss.** A loss that is exactly 0, or that the rule for values far below the format rounds to zero,
  is +0 (-0 when rounding toward -inf, as for every term dropped), for any sign of the weights, and either zero is
accepted: `nll_loss` under none gives the product's
  sign, and the probability form's kernel negates its sum, which gives -0.

**Claim (the refinement ends).** Let every weight and every target probability be at least 0, and let the loss
be finite and have a term with a nonzero coefficient whose L is not 0. Then the loss is transcendental, so it is
on no rounding boundary, and the refinement decides it at some q or reaches the cap.

**Proof.** Every term is finite, so the parts combine into one sum of terms a_ic L_ic over D, with rational
coefficients a_ic <= 0. -L_ic = log(T_ic) with T_ic the sum over the sample's kept elements j of
exp(x_ij - x_ic), a sum of exponentials of rational exponents with positive integer coefficients that sum to
k_i, the number of kept elements (`log_softmax.md`, The reference output, Exactness). So for a rational M > 0 the
loss is (1 / M) times the sum of n_ic log(T_ic) with integers n_ic >= 0. Were the loss an algebraic number, the
product of the T_ic**n_ic would be e**b for an algebraic b. That product is again a sum of exponentials of
rational exponents with positive integer coefficients, and its coefficients sum to the product of the
k_i**n_ic. A term with n_ic > 0 and L_ic not 0 has k_i >= 2, so that sum is at least 2: grouped by exponent,
the product is not a single exponential with the coefficient 1, and e**b less it does not vanish, by the
Lindemann-Weierstrass theorem (`foundations.md`, Sums of exponentials). So the loss is not algebraic. Where no
term's sample has an element more than 2**40 below its largest, every enclosure's width goes to 0 as q grows,
and the loss is no grid point, so both ends reach one unit interval. Where a sample has such an element, the
width stops at that weight's enclosure, and the loss is decided by the rule for values far below the format
where it is enclosed from 0, by the rule for a value next to a grid point where that applies, and otherwise
where the interval it stops at lies in one unit interval; if none holds, the cap is reached. []

With a negative weight or target probability the terms can cancel to a rational, even to a rounding boundary,
which no enclosure decides: that is the case that reaches the cap.

### The model

    Z = log_softmax(x, class axis),

a result with `log_softmax.md`'s bounds (The model), its method (The method), and its normal answer. Every later
step takes Z as an earlier result.

- **Class-index targets**: `nll_loss`'s model on Z.
- **With label smoothing**: A is `nll_loss`'s model on Z. b is, per kept sample, `sum(Z, class axis)` negated,
  or with class weights the `matmul` call of the sample's row of Z and -w; an ignored sample's b is an exact
  +0 under none. B is b under none, `sum(b)` under sum, and under mean `mean(b)` over the kept samples or, with
  class weights, `divide(sum(b), sum(w_i))`. Then the two scalar steps and one `add`:

      P_A = fl(A (1 - e)),    P_B = fl(B (e / C)),    add(P_A, P_B).

- **Probability targets**: the `matmul` call of Z's elements and the q_ic, over the class axis for none and over
  everything for sum and mean, negated, which is exact, and for mean the division by N (The three reductions).
  With class weights the elements are first `multiply(Z, q)`, and the `matmul` call is of those and the w_c, as
  PyTorch associates them. With label smoothing q is first q' = fl(fl(q (1 - e)) + e / C), two scalar steps.
- **No classes**, C = 0: every class-index target is ignored and every row of q is empty, so B and q' have no
  terms, and the model is the one without label smoothing. e / C is not formed; the backward's model is the same.
  PyTorch 2.15.0 forms it (on the CPUs, CUDA, and MPS): smoothed class-index targets give NaN under "none" and
  "sum", where every sample is ignored and the loss is 0, and a probability-target mean divides by the input's
  element count over C, 0 / 0, giving NaN, where the mean of N empty sums is 0. Those outputs are not covered.

**A scalar step.** 1 - e and e / C are exact rationals, which no binary format need hold, so the step is not a
`multiply` call. It is one exact value rounded as an element of `multiply` is: in the compute format, then into
the tensor's format, where it is stored. The next step takes the stored value as an earlier result, with these
bounds. For A = 1.0 in float16 and e = 0.1, the step stores 0.89990234375, the float16 value nearest 0.9, and
the `add` reads that.

- **The bounds.** For an operand in [lo, hi] and a scalar s > 0, the exact product lies in [s lo, s hi], since
  it grows with the operand. The ends are formed with each rounded outward, Lemma 1 widens the interval for the
  rounding to the compute format, and the rounding into the tensor's format follows (`foundations.md`, Lemma 1:
  one rounding of an interval, and Lemma 3).
- **s = 0** (1 - e at e = 1). The product is a zero for every finite operand. An operand that may be an
  infinity gives 0 times an infinity, NaN, as the reference has it (The references' kernel, Zero
  coefficients), so the step sets the NaN flag there, and an operand that may be NaN
  passes NaN on.
- **In q'**, fl(q (1 - e)) is such a step, stored in the tensor's format, and the sum with e / C is one more:
  the exact value of the stored product plus the exact e / C, rounded the same way and stored.
- **In the backward**, fl(g (1 - e)) and fl(g (e / C)) are such steps on the gradient.

**The roundings.** The reference has one. The model has `log_softmax`'s, then those of the steps above: with
class-index targets `nll_loss`'s; with label smoothing also b's sums', B's reduction's, the two scalar steps',
and the last sum's; with probability targets the products' and the accumulation's of one `matmul` call, one
more product per element with class weights, two more roundings per element with label smoothing, and for mean
the division's.

### Held scalars

`cross_entropy_algorithm(held=...)` describes a kernel that first computes the two scalars in float64 and then
rounds them to a format, or to each format of a sequence in turn, as `multiply.md`'s Held scalars takes them:

    h_1 = fl_H(fl_64(1 - e)),    h_2 = fl_H(fl_64(e / C)),    fl_H(s) = fl_Hm(... fl_H1(s)),

each rounding to nearest even. Both are known exactly: they are computed, once, by the formats' codecs. A sequence
matters: a float64 value rounded to float32 and then to float16 need not be the value rounded to float16 directly.
The method is the model above with h_1 in place of 1 - e and h_2 in place of e / C, in every scalar step. Its
interval before the final rounding comes from those held values alone, by the same steps, and its bounds are
measured from `cross_entropy`'s reference, with e as given, by Lemma 3, which holds for any reference: the tolerance
holds the scalars' roundings, and the range need not hold the reference, as in `multiply.md` (Held scalars). A named
method's range is its own computations' and is not widened (`foundations.md`, A chain's range holds the reference).
Its normal answer is the chain at the held values. Without label smoothing the method is the default. The CPUs'
class-index form computes `(1 - label_smoothing) * nllloss + ret * (label_smoothing / n_classes)` (`LossNLL.cpp`):
each scalar product is `mul`, which in the 16-bit formats reads the double scalar in float32 and multiplies in
float32 (`BinaryOpsKernel.cpp`, `original_scalar_value<opmath_t>`), so that form is `held="float32"` there; in
float32 and float64 tensors TensorIterator casts the scalar to the tensor's format, `held="float32"` and
`held="float64"`; CUDA's scalar `mul` is taken to read it as the CPUs do (inferred, not read), and MPS's route is
not modeled. The probability form's `+ e / C` goes through `add`, which on the CPUs reads a Python scalar in the
tensor's format (measured, PyTorch 2.15.0: in bfloat16 and float16 every `q + s` equals fl_F(q + fl_F(s)), while
every `q * s` equals the float32 reading), so under the method that scalar is the held value rounded on to the
tensor's format; with 16-bit tensors the CPU's steps are in the dtype (`compute=` the dtype).

## The backward

With g the gradient of the loss, each backward returns the gradient of the input, and for `l1_loss` and
`mse_loss` of the target too, its negation. Weights and class indexes have no gradient.

**Operands of two formats** (`l1_loss` and `mse_loss`). Each gradient's reference is rounded once into its own
operand's format. The model runs in the promoted format, each gradient as its own chain (grad_y by the steps below
with the target's sign, not as the negation of a stored grad_x), and then `convert_float_format` into its operand's
format, per copy where the operand was broadcast, the copies then summed in the operand's format by
`foundations.md`, Gradients of exact-value operations, the broadcast sum (its tensor's format read as the
operand's), as PyTorch's composition orders it (`broadcast_tensors`, then the engine's per-copy cast and `sum_to`):
PyTorch computes `mse_loss_backward(grad, target, self)` in the common format and casts it to the output's
(`Loss.cpp`), and `l1_loss`'s composition casts each gradient to its operand's dtype. With one format the conversion
is the identity and grad_y is grad_x's negation, as below. The same holds for `mse_loss_algorithm(held=...)`.

**The reference** is the exact derivative times g, rounded once. D is the forward's exact divisor: 1, the count
n, the exact W, or N.

- `l1_loss`: s_i g / D at element i, with s_i the sign of x_i - y_i and 0 where they are equal: PyTorch's value
  where the derivative does not exist, by its formula sign(d) times g (`sign.md`, Backward). For an operand
  that was broadcast, an element's gradient is the sum over its copies of s_i g_i, over D: one product call
  whose row is the copies' g_i and whose column is their signs, and under mean the product kernel's reference
  with the divisor n, as `mse_loss`'s is. Where one finite g is spread over the copies, that is (the sum of the
  signs) times g over D, rounded once, and a zero sum of the signs gives the product call's zero (+0, or -0 when
  rounding toward -inf). A sign of 0 is a coefficient that multiplies by IEEE rules, as the formula
  does: it gives NaN for an infinite g, and for a finite g a zero, with the product call's sign: +0, or -0 for
  a negative g in a one-copy product and when rounding toward -inf.
- `mse_loss`: 2 (x_i - y_i) g / D at element i: `squared_difference`'s backward reference
  (`squared_difference.md`, The backward), and under mean that exact sum divided by n, the product kernel's
  reference with a divisor.
- `nll_loss`: -w_i g / D at the picked position of each kept sample, and an exact zero at every other position,
  the ignored samples' rows included: an element that is not picked is not a term of the loss. Without weights
  it is -g, or one `divide` by n. With weights and mean, -w_i g / W is a fraction with a rational coefficient,
  which no existing call forms: the routine's (a) for w_i g and for W, and (b) for the quotient. Where W is
  exactly 0 it is (b)'s quotient on the exact numerator -w_i g, as in the forward: NaN where that is 0, and an
  infinity of its sign otherwise. With the weights (1, -1) and g > 0 the two picked positions get -inf and
  +inf.
- `cross_entropy`: let G_ic be the exact gradient of L_ic, a fraction: each part's coefficient times g over D,
  added where an element is a term of both A and B, and 0 where it is a term of neither, or its coefficient is 0
  and g is finite; a zero coefficient against an infinite g is NaN (The references' kernel, Zero coefficients).
  With the probability targets q = (1, 0), x = (0, 0), none, and g = +inf, G is (-inf, NaN), its sum is NaN,
  and the gradient is (NaN, NaN).
  With class-index targets and no label smoothing G is `nll_loss`'s backward reference above, W = 0 included:
  the weights (1, -1) give the same -inf and +inf here, which case 2 then takes. The gradient of x_ic is
  G_ic - P_ic (the sum over c of G_ic), P the sample's exact softmax: `log_softmax`'s backward formula with
  exact fractions for its gradient. No existing call forms it. The routine forms each G by (a) and (b), and
  then takes the cases in the order `log_softmax.md` has them (The backward, The reference):
  1. a sample whose forward row is NaN gives NaN at every class, whatever G is. An ignored sample with a NaN
     row has G = 0 and still gives NaN;
  2. a non-finite G, or a non-finite sum of G, follows IEEE rules on the formula, as that section states them;
  3. at an element of -inf, P_ic is 0 and the product is a zero, so the value is G_ic exactly; and where the sum
     of G is 0 the product is a zero at every class, so the value is G_ic. Each is a fraction, rounded by (b);
  4. where the sample's kept elements are all equal, k of them, P_ic is 1 / k and the value is a fraction,
     rounded by (b);
  5. otherwise P_ic is transcendental (`softmax.md`, The reference output, Exactness) and the sum of G is a
     nonzero rational, so the value is transcendental and never 0. It is enclosed as G_ic less the sum times
     `softmax.c`'s enclosure of P_ic, in directed arithmetic, and decided by one unit interval, as (c) is. Where
     no element of the sample is more than 2**40 below its largest, the enclosure narrows as q doubles and the
     value is no grid point, so it is decided. Where one is, the rule for values far below the format decides a
     value enclosed from 0, the rule for a value next to a grid point decides one whose enclosure ends on a grid
     point it does not attain (The references' kernel, (c)), and any other is decided where the interval the
     enclosure stops at lies in one unit interval, or reaches the cap.

  For x = (2, -inf, 1) with target 0 and no label smoothing, class 1 is an element of -inf and is not picked, so
  G there is 0 and by case 3 the gradient is exactly 0.

Each is summed over the copies broadcasting made of its operand.

**The model** is one step of an existing kind per stage, in the chain's reverse order, each taking the stage
before as an earlier result with its bounds:

- **The divisor.** none and sum pass g on. The count gives g / n by `mean`'s backward (`mean.md`, The
  backward), with n or fl_C(n) as the divisor, as Lemma P has it in the forward. N gives one `divide` by N or
  fl_C(N). The summed weights give one `divide` of g by the forward's stored
  `sum(w)`, that result with its bounds, not by the exact W: the quotient's range is over the divisor's
  interval (`divide.md`, Uncertain operands; `foundations.md`, Results as inputs). The reference uses the exact
  W. `mse_loss` does not take this stage: its divisor is in its scalar step, below.
- **`l1_loss`**: `abs`'s backward, the gradient times the sign of the stored d, which changes a sign or gives an
  exact zero. Where d's interval holds 0 the bounds are the hull of the values on both sides and at 0
  (`foundations.md`, Gradients of exact-value operations). Then `subtract`'s: that gradient to x and its negation to
  y (`subtract.md`). This is PyTorch's own composition: its `l1_loss` has no backward kernel, and the mean's
  backward divides g by the count, a Python scalar (`FunctionsManual.cpp`, `mean_backward`): on the CPUs one true
  division by the scalar as the kernel reads it (`foundations.md`, How a number reaches a 16-bit type,
  path (1)): fl_32(n) in the 16-bit formats (n itself up to 2**24) and fl_C(n) in float32 and float64, each fl_C(n)
  under the default compute format, which the divisor stage holds (float32 n = 2**24 + 1, g = 1: the kernel gives
  2**-24, and fl(1 / n) is 0x1.fffffep-25). CUDA divides by a Python scalar as a product with its rounded
  reciprocal, fl(g fl(1 / n)), as in the forward (The model, the number of samples N), which is not this model: in
  float32 with n = 3 and g = 5 it gives 1.6666667461 where fl(5 / 3) is 1.6666666269. The same holds for the
  probability form's division by N under mean. MPS's reading of either divisor in the 16-bit formats was not read
  and is not modeled. `nll_loss`'s backward kernels divide on the CPUs and CUDA (`Loss.cu`, `LossNLL.cpp`) and on
  MPS from PyTorch 2.15.0 (`LossOps.metal`, `nllnd_loss_backward`: -g over the total weight, then times w, the
  divisor stage's order), and under unweighted mean they divide by the count stored in the tensor's format,
  `static_cast<scalar_t>` of it: in bfloat16 n = 257 is read as 256 (g = 1 gives -2**-8 where the reference is
  -0x1.fep-9), and in float16 n = 2049 as 2048. That is outside the default. The CPUs cast the count into F
  (`foundations.md`, How a number reaches a 16-bit type: through float32 for bfloat16 and x86 float16,
  directly for ARM float16, the same value for an integer), so they read fl_F(fl_32(n)) in the 16-bit formats
  (fl_F(n) in float32 and float64), which equals fl_F(n) in float16 always and in bfloat16 up to 2**24 (bfloat16 n =
  2**24 + 2**16 + 1: fl_32(n) is a bfloat16 midpoint and rounds to 2**24, where fl_F(n) is 2**24 + 2**17).
  `nll_loss_algorithm(count="format")` and `cross_entropy_algorithm(count="format")` change only that divisor to
  fl_F(fl_32(n)) in the 16-bit formats and fl_F(n) otherwise, as `max_algorithm(tie_count="format")` reads a count;
  `compute=F`, whose divisor stage reads fl_F(n), holds it in float16 and in bfloat16 up to 2**24. This holds for
  the CPU kernels and CUDA's 1-D and 2-D kernels. 2.15.0's MPS count is a float32 sum (`at::sum`) stored in F,
  which equals that reading up to 2**24 and past it is not modeled. With label smoothing, `count="format"` rounds
  the nll part's divisor only: B's divisor, `true_mask.sum()`, the CPUs read as fl_32(n) in the 16-bit formats and
  float32 (n itself up to 2**24) and as n in float64, and CUDA's and MPS's readings of it are not modeled. Not
  modeled either: CUDA's count is a float32 sum of ones, which past 2**24 need not be fl_32(n); and CUDA's
  `nll_loss2d` (every input with spatial axes, `NLLLoss2d.cu`) sums per-block counts into F by atomics, in any
  order (bfloat16, 3 samples of 257 pixels: the count is 768 where fl_F(771) is 772), which its forward divides by
  too.

  PyTorch 2.14.1's MPS backward is a graph instead (its `LossOps.mm`, `nllnd_loss_backward_impl`): a one-hot
  tensor of -1 at each kept sample's target class and 0 elsewhere, times w with class weights, under mean divided
  by the forward's total weight W (`divisionNoNaN`), and then multiplied by g. Under mean with W not 0 that is
  fl(fl(-w_t / W) g), w_t 1 without weights: the division comes before the product with g, which is not the
  divisor stage's order and is outside the default. In float32 with W = n = 3 and g = 5 it gives
  -1.6666667461395264 where fl(-5 / 3) is -1.6666666269302368 (the arithmetic simulated from the source, not run
  on a GPU).

  Results at a total weight of 0 under mean differ from the reference in both versions and are not covered.
  2.15.0's kernel zeroes the gradient first and returns early where the total weight is 0, leaving +0 where the
  reference is an infinity or NaN (weights (1, -1): (+0, +0) against -inf and +inf; weights (0, 0): +0 against
  NaN). 2.14.1's graph puts +0 in place of every element of the divided one-hot where W is 0 and still multiplies
  by g: +0 times g at every element, a zero for a finite g and NaN for an infinite or NaN g. Its other zeros are
  products with g too, at any W and under every reduction: the other classes and the ignored samples' rows are 0
  times g, NaN where g is not finite, where the reference has +0. Both versions' forms are read from the source,
  not measured.
- **`mse_loss`**: on the forward's stored difference d, a result with its bounds,

      t = fl(d (2 / D)),    grad_x = multiply(t, g),    grad_y = its negation,

  with D = 1 for none and sum and D = n for mean. The first is a scalar step (`cross_entropy`, The model, A
  scalar step) with the exact rational 2 / D: one exact value rounded in the compute format and stored in the
  tensor's format. With D = 1 it is the exact doubling of `squared_difference.md`'s backward, and the model is
  that file's. The second is `multiply` with t as an earlier result (`multiply.md`). At x = y the reference of
  grad_x and of grad_y is a zero, with the product call's sign; the kernel gives both g's sign (grad_y is
  `mse_loss_backward(grad, target, self)`, (+0) g), and either zero is accepted. For an operand that was
  broadcast, `sum` over its copies follows, taking the products as earlier results, as
  `squared_difference.md` states it (The backward, The model).
- **`nll_loss`**: one `multiply` by -w_i, then one `scatter_add` call on a base of exact +0 in the input's
  shape, which sends each kept sample's gradient to its picked position (`scatter_add.md`). Each position
  receives at most one contribution, so the call adds a value to an exact zero, which rounds nothing, and a
  position that receives none keeps the base's +0.
- **`cross_entropy`**: the gradient of Z by the stages after it, then `log_softmax`'s backward with that
  gradient as its grad (`log_softmax.md`, The backward, The model). The gradient of Z is:
  - class-index targets: `nll_loss`'s stages above;
  - with label smoothing: the two scalar steps on g first, fl(g (1 - e)) for A and fl(g (e / C)) for B. A's
    goes through `nll_loss`'s stages. B's goes through the divisor, and then to every class of each kept
    sample: unchanged but for its sign without class weights, and with them `matmul`'s backward for the row,
    the gradient times -w_c (`matmul.md`, Backward). One `add` joins the two parts at each element of Z;
  - probability targets: the divisor, then `matmul`'s backward for the row. With class weights that is the
    gradient times w_c first, the gradient of `multiply(Z, q)`, and then `multiply`'s backward, times q_ic
    (`multiply.md`, The backward): w first, then q. Without them it is the gradient times q_ic. With label
    smoothing q is the forward's stored q', with its bounds.

Its range is measured from the reference and widened to hold it, as the forward's is (The reference and the
model). It bounds the implementations that compute those stages. A backward kernel that fuses them in another
order is not shown to be one of them. Under `cross_entropy_algorithm(held=F)` the scalar steps use h_1 and h_2,
and the range is that method's own.

### mse_loss_algorithm(held=...)

PyTorch's CPU and CUDA `mse_loss` backward kernels under mean compute fl(fl(h d) g) with h the norm 2 / n computed
in float64 and then cast to the tensor's (with two formats, the promoted) format. The default's scalar step uses the
exact 2 / n, so a kernel that first rounds it is not one of the default's implementations and is not shown to lie in
its range.

`mse_loss_algorithm(held=...)` describes it. `held` is a format, or a sequence of formats applied in turn after
the float64 quotient, as `multiply.md`'s Held scalars takes them:

    h = fl_H(fl_64(2 / D)),    t = multiply(d, h),    grad_x = multiply(t, g),    grad_y = its negation,

each rounding of h to nearest even, with `sum` over an operand's copies as in the default. A sequence matters: in
float16 under mean with n = 8283, fl_16(fl_32(fl_64(2 / n))) differs from fl_16(fl_64(2 / n)). h is known exactly, a
value of the last format, so both steps are `multiply` calls on the forward's stored d, the second with t as an
earlier result (`multiply.md`; `foundations.md`, Results as inputs). The interval before the final rounding comes
from those steps alone, and the bounds are measured from `mse_loss`'s backward reference, with the exact 2 / D, by
Lemma 3, which holds for any reference: the tolerance holds h's rounding, and the range need not hold the reference.
A named method's range is not widened (`foundations.md`, A chain's range holds the reference). With D = 1, h is 2
and the method is the default. The kernel's cast of h (`value.to<scalar_t>()`, into the promoted format with
operands of two formats) follows `foundations.md`, How a number reaches a 16-bit type: `held="float16"`
for float16 on the ARM CPUs, `held=("float32", F)` for float16 on x86 and on CUDA and for every bfloat16. MPS
computes fl(fl(d g) h) in every format (`LossOps.mm`: the difference times `grad`, then the norm), an order neither
the default nor this method holds; it is not covered.
