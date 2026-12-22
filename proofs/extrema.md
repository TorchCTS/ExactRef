# max, min, peak_to_peak, cumulative_max, cumulative_min, max_pool, adaptive_max_pool: proof

Each output element of these operations is the largest or the smallest of a set of input elements. This file
proves that the reference is that element, exactly, and that the bounds hold every correct implementation: with
exact inputs, with an earlier result as input, and under flush to zero. It also proves the gradient's choice among
ties and the named methods `tie_count="format"` and `ties="split"` of `max_algorithm` and `min_algorithm`. The
shared rules are in `foundations.md`, Exact-value operations.

**The sets.** Write I for the set of input positions one output element reads:

- `max` and `min`: the whole array, or one slice along the reduced axis;
- `cumulative_max` and `cumulative_min`: the positions up to and including the output's own along the axis;
- `max_pool` and `adaptive_max_pool`: the input positions of one window, as PyTorch's kernel size, stride,
  padding, dilation, and ceil mode address them in 1, 2, and 3 dimensions. A position in the padding is not an
  element, and a window of no element raises ValueError (PyTorch returns -inf there, with an index outside the
  input). Both return values only.

Nothing below depends on the shape of I, but that it is not empty: `max` and `min` over an empty set raise
ValueError; PyTorch also raises. The statements are written for a maximum; a minimum is the mirror, with
the order reversed.

## The reference output

The reference is max of x_i over i in I: the element that no other exceeds, compared as real numbers extended by
the infinities. It is one of the inputs, a value of their format, so nothing is rounded.

- **NaN.** Where any element of I is NaN the result is NaN (`foundations.md`, NaN operands). A cumulative
  maximum is NaN from the first NaN on.
- **Zeros.** Where the largest elements are zeros of both signs, the reference is +0 for a maximum and -0 for a
  minimum, IEEE 754-2019's values, and the bounds hold both zeros (`foundations.md`, Zeros of opposite sign at a
  tie).
- **Integers** are compared as integers.

`peak_to_peak` is `subtract(max, min)` over the same set: the exact difference of two input elements, rounded
once, with `subtract.md`'s special values.

## The tolerance

**Exact inputs.** A selection rounds nothing: the tolerance is 0, and `covers()` accepts either zero at a tie of
zeros. `peak_to_peak` has `subtract.md`'s tolerance for its one difference.

**An earlier result as input.** Let element i have the box [a_i, b_i]. The bounds of the maximum are

    [max of a_i over I, max of b_i over I],

and those of the minimum are [min of a_i, min of b_i]; the cumulative operations take the same as running values,
and each window its own.

*Proof.* The maximum is non-decreasing in every element. With every stored x'_i in its box, max x'_i >= max a_i
and max x'_i <= max b_i, and both ends are attained, at x'_i = a_i for all i and at x'_i = b_i for all i. []

A stored value that an earlier result's flags allow is one more value of that element: a possible NaN sets the NaN
flag, and a possible infinity joins by its order. `peak_to_peak`'s bounds are `subtract.md`'s on the two results
as inputs.

**Flush to zero.** With `flush_to_zero` (`foundations.md`, Exact-value operations, Flush to zero):

- (a) an element below R1's read threshold (`foundations.md`, Flush to zero between formats) has two readings,
  itself and a zero of its sign, and the bounds are the hull of the operation's values at those readings;
- (b) a result below R2's threshold may be a zero;
- (c) where the largest reading over I is a zero (the smallest, for a minimum), the stored value of any element
  of I that reads as a zero may be returned, and the bounds hold the least to the greatest of those elements: a
  kernel that compares flushed readings may keep either of two elements that both read as zero and carry it past
  the rest (float32 `max` of 2**-140, -2**-140, and -1 may return -2**-140). The same holds for each window of a
  pool and each prefix of a cumulative operation.

No float16 value is below the read threshold under the default compute format, so nothing flushes there. Without
the option none of these is in the bounds.

**What is not covered.**

- MPS's max pooling drops a NaN that is not first in its window. The reference is NaN wherever the window holds
  one, and those outputs are not covered.
- The backward of a full `max` or `min` on PyTorch's CUDA and subclass path, mask * (grad / mask.sum()), with an
  infinite or NaN `grad`: it gives NaN at every untied element, where the reference is +0 (Backward).
- The backward of `amax` and `amin` over an axis at a slice whose result is NaN: NaN at every element of the slice
  (Backward, `ties="split"`).

## The normal answer

`normal()` is the reference, and for `peak_to_peak` it is `subtract.md`'s normal answer of the two.

## Backward

The maximum's derivative in x_i is 1 where x_i alone is the largest and 0 where it is not the largest. Where
several elements tie, no derivative exists, and the gradient follows PyTorch's choice (`foundations.md`, Gradients
of exact-value operations). +0 and -0 are equal, so they tie.

- **Full `max` and `min`** (no axis): `grad` is split evenly over all k tied elements. Each receives `grad / k`,
  with k the exact integer count, the quotient rounded once (`divide.md`), and every other element +0. Where the
  result is NaN, the split is over all NaN elements. A kernel casts the count to a float format before it divides;
  the cast is exact up to 2**24 in float32, so the default holds it there. Past that, and in bfloat16 on CUDA as
  measured, the kernel is `tie_count="format"` below; the CPU reads the count of a 16-bit tensor in float32 (a
  scalar divisor read at float32), which is exact up to 2**24 and is not modeled past it; MPS's reading of the count
  in 16 bits was not read and is not covered. CUDA's float16 kernel takes the same path, so it rounds every count
  past 2048 that float16 does not hold (2049 to 2048), and a count of 65520 or more becomes an infinity and the
  gradient a zero of `grad`'s sign (NaN for an infinite `grad`); this is inferred from the source path and
  bfloat16's measurement, not measured.
- **`max` and `min` over an axis:** the whole `grad` goes to the first largest element along the axis, the one
  with the lowest index, and to the first NaN where the slice holds one, as `torch.max(x, dim)` gives it. PyTorch's
  `amax` and `amin` split it instead: `ties="split"` below.
- **`max_pool` and `adaptive_max_pool`:** the whole `grad` of each window goes to its first largest element in the
  window's scan order. Where the window holds NaN, PyTorch's CPU and CUDA kernels give it to the last NaN, and the
  reference follows them. MPS's Metal pools give it to the first NaN if it is first in the window and otherwise to
  the largest number (`Pooling.metal`); that is not covered.
- **`cumulative_max` and `cumulative_min`:** each output's `grad` goes to the latest element so far that attains
  its running value, and from the first NaN on to the latest NaN so far.
- **`peak_to_peak`:** `subtract.md`'s backward, then the maximum's and the minimum's above.

An element chosen by several outputs (overlapping windows, or several positions of a cumulative maximum) receives
the sum of their gradients: the reference is one exact sum rounded once, and the default model is `sum.md`'s. The
kernels do not all form it so.

- `cummaxmin_backward` is `scatter_add_` into zeros (`ReduceOps.cpp`). On the CPUs `scatter_add` accumulates a
  16-bit tensor in float32 (`scatter_add.md`, 16-bit dtypes), which is the default. In-format accumulation is
  wrong there: one winner receiving grad = (1, h, h), with h = 2**-11 in float16 and 2**-8 in bfloat16, gives the
  CPU's 1.0009765625 and 1.0078125 (PyTorch 2.14.1 on macOS, both scans). The default holds those and rejects 1,
  the value adding in the format gives, which `compute=<the tensor's format>` accepts though no CPU gives it.
- The CPU `max_pool` and `adaptive_max_pool` backwards add into the gradient in the tensor's type
  (`MaxPoolKernel.cpp`, `AdaptiveMaxPoolKernel.cpp`), so in a 16-bit tensor every partial sum is stored in the
  format: `tolerance(compute=<the tensor's format>)`, outside the default.
- CUDA's atomic accumulation (`max_pool3d`, the adaptive pools, and `scatter_add_` for the cumulative operations)
  adds in any order, in the tensor's type: it is held under `standard="any_order"`, with `compute=<the tensor's
  format>` in the 16-bit formats. Float16 `cumulative_max` over 4,096 elements whose first is the largest, with
  grad 1, shows the difference: the first element's reference is 4096, and accumulation in float16 sticks at 2048. MPS's `max_pool3d` and `adaptive_max_pool2d` backwards (Metal's `max_pool_backward`,
`atomic_add` into a gradient of the tensor's type, `Pooling.metal`) are the same: `any_order`, with `compute=<the
tensor's format>` in 16 bits. MPS's `max_pool2d` backward (MPSGraph) and its `scatter_add_` for the cumulative
operations were not read, and are not covered. CUDA's `max_pool2d` backward gathers in float32
(`DilatedMaxPool2d.cu`) and is not atomic. A gradient that is one `grad` moved to its element is exact, and with
exact inputs its tolerance is 0. Every rule above selects: the chosen element receives `grad` (or the quotient) and
every other element +0, whatever `grad` is. For a full `max` or `min`, PyTorch's CUDA and subclass path multiplies
instead, mask * (grad / mask.sum()): with a negative `grad` that gives -0 at an untied element, so both zeros stand
in the bounds there; with an infinite or NaN `grad` it gives NaN there, which is not covered.

**`max_algorithm(tie_count="format")` and `min_algorithm(tie_count="format")`** describe the backward of a full
`max` or `min` whose kernel first rounds the count of ties to the tensor's format F, through float32 as CUDA's
int64-to-16-bit conversion goes (bfloat16 is built only from a float): with k' = fl_F(k) in float32 and float64 and
fl_F(fl_32(k)) in the 16-bit formats, the two agreeing in float16 always and in bfloat16 for k <= 2**24 (bfloat16 k
= 2**24 + 2**16 + 1 reads 2**24, not fl_F(k) = 16,908,288), each tied element receives `grad / k'`, the quotient
rounded once. The value k' is known exactly, so the method is `divide.md`'s model on `grad` and k', and its bounds
are measured from the reference, `grad / k` rounded once, by Lemma 3, as `multiply.md`'s Held scalars measure
theirs: the range need not hold the reference. Where F holds k the method is the default. In bfloat16, whose
precision is 8 bits, 2,759 lies between 2**11 and 2**12, where the spacing is 16, and rounds to 2,752: the method
gives `grad / 2752` where the default gives `grad / 2759`. CUDA's bfloat16 kernel computes that.

**`max_algorithm(ties="split")` and `min_algorithm(ties="split")`** describe the backward of `max` or `min` over an
axis as PyTorch's `amax` and `amin` compute it: `grad` times the mask x == result, divided by the mask's count along
the axis. Each slice's `grad` is split evenly over its k tied largest elements, each receiving `grad / k` rounded
once, and every other element +0. That is the rule of a full `max` above applied to each slice as its own set I, and
the proofs of that rule hold for it as written, since none of them uses more of I than that it is one output's set:
the exact value, the model (`divide.md`'s quotient by the exact count, each element in one slice and so receiving
one term), and An uncertain input below, whose hull of 0 and `grad` holds `grad / k` for every count and every
choice among ties. The method's bounds are measured from the default's reference, the whole `grad` at the first
largest element, by Lemma 3, as `tie_count="format"`'s are: the range need not hold the reference. Over every
dimension the method is the default. A slice whose result is NaN is not covered: x == result is false at every
element there (NaN equals nothing), so PyTorch's count is 0 and 0 / 0 gives NaN at every element of the slice, where
the method splits `grad` over the slice's NaN elements as a full `max` does. Every CPU, CUDA, and MPS recording of
`amax`'s backward (PyTorch 2.15.0 and 2.14.1) is NaN there, and is the method's elsewhere.

**An uncertain input.** Let A be the largest lower end, max of a_j over I. Element i can be a largest element
exactly where b_i >= A.

*Proof.* If b_i < A, some j has x'_j >= a_j = A > b_i >= x'_i, so i is never the largest. If b_i >= A, the
stored values x'_i = b_i and x'_j = a_j for j != i are allowed and make i a largest element. []

The gradient's bounds for element i are:

- 0 where b_i < A;
- the exact-input rule's value where every box of I is one point;
- `grad` where i is the only element with b_i >= A and no element of I may be NaN or read as a zero: by the claim
  every other element is below x'_i for every stored value, so i is the only largest element;
- the hull of 0 and `grad` elsewhere, which holds `grad / k` for every count k of ties and every choice among
  them.

A cumulative operation applies the same rule to each prefix 0 .. k.

Sums over several outputs take these bounds as their terms' (`sum.md`, results as inputs).

A stored value that an element's flags allow (a NaN, an infinity) is one more value of that element, and the
exact-input rule for it joins the bounds. A possible NaN at element i makes i a possible receiver, alone or among
the NaN elements, so its bounds are the hull of 0 and `grad`; and every other element may then receive nothing,
so its bounds hold 0 as well. A possible +inf does the same for a maximum, by its order.
