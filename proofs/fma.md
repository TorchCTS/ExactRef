# fma: proof

`exactref.fma(a, b, c)` is a * b + c elementwise with broadcasting, computed exactly and rounded once: IEEE
754's fused multiply-add. This file proves that its reference output is that value, that its tolerance is 0 for
exact inputs, and that for inputs that are earlier results its bounds are the image of their intervals.

The operands are real floating-point values or integers. A complex operand raises TypeError: IEEE 754 defines
the fused operation on real values only. Operands of different formats are promoted as `multiply.md` promotes them,
and an integer operand beside a floating-point one is read by `foundations.md`, Integers read in a floating-point
format, an input with that section's radius whose bounds are those of an earlier result (int64 a = 2**24 + 1,
float32 b = 1, c = 0.5: the reference is 16777218, and a kernel that converts a first gives 16777216).

## The reference output

Broadcast a, b, and c to the output shape. Each output element is the dot product of the row [a, c] with the
column [b, 1]: the terms are a * b and c * 1. `fma` makes all of them in one call of matmul's product, so
`matmul.md`, The reference output, applies: the exact sum a b + c is formed as one integer at the finest of its
terms' exponents and rounded once, in the rounding direction asked for.

- **Zero.** An element is not a reduction, so an exact zero takes the sign IEEE 754 gives the expression
  (`matmul.md`, The reference output): a zero product has the exclusive or of its factors' signs, two zeros of
  one sign keep it, and any other zero sum is +0 (-0 when rounding toward -inf).
- **Non-finite values.** IEEE rules on the exact values, as `matmul.md` has them for two terms: an infinity times
  a zero is NaN, an infinite product and a c of the other infinity is NaN, and a NaN operand gives NaN.
- **Overflow.** A sum whose rounding is past the output format's largest value follows the overflow rule of
  `foundations.md`, Lemma 3 (an infinity, M, or NaN, as the rounding direction and the format say).
- **Integers.** With integer operands a b + c is an exact integer, and it wraps, raises, or saturates once where
  it leaves the output format, as `overflow` says (`matmul.md`, The reference output). Nothing is rounded, and
  the tolerance is 0.

## The model

The model is the operation itself: an implementation computes a b + c exactly and rounds it once, into the
output format, as IEEE 754's fusedMultiplyAdd is defined. It has no rounding of the product and none in a compute
format, so `tolerance(compute=...)` has no part in it: one exact value is rounded once.

**Claim.** With exact inputs and no flushing, a finite reference has tolerance 0.
For a non-finite reference the only allowed output is that value, with NaN tolerance.

**Proof.** The model's one rounding is the reference's: both round the same exact value into the same format in
the rounding direction given, and a rounding in one direction is a function, at a tie as elsewhere (to nearest
even, a tie goes to the even neighbour). So the model has one output, the reference. []

Other operations allow a tie to round either way (`foundations.md`, Lemma V: one rounded value), because their
kernels differ there. IEEE 754 defines fusedMultiplyAdd's result in each rounding direction, so an output that
differs at a tie is not this operation's.

This is not `add`'s or `multiply`'s tolerance for the same terms. Those models round the product on its own, or
round in a compute format first (`matmul.md`, The tolerance), and their bounds hold those outputs. An
implementation that rounds a * b and then adds c is the chain `add(multiply(a, b), c)`, with two roundings, and
is not an implementation of `fma`.

## Earlier results as inputs

Let a, b, and c lie in the intervals [a_lo, a_hi], [b_lo, b_hi], and [c_lo, c_hi] (`foundations.md`, Results as
inputs).

**Claim.** For finite choices with finite rounded endpoints, every implementation's output lies between
fl(P_lo + c_lo) and fl(P_hi + c_hi), where P_lo and P_hi
are the least and the greatest of the four products of an end of a's interval with an end of b's, and fl is the
output's rounding.

**Proof.** For a fixed b, a b + c is linear in a, so over a's interval its extremes are at a's ends. For a fixed
a it is linear in b, so its extremes are at b's ends. So over both intervals the product's extremes are among the
four products of the ends. c adds to it and moves on its own, so the sum's extremes are P_lo + c_lo and
P_hi + c_hi. An implementation stores a', b', and c' in those intervals and returns fl(a' b' + c'). Rounding is
monotone, so that output lies between the roundings of the two extremes. []

For integer operands under wrap the last step is not monotone: with int8 a in [10, 13], b = 10, and c = 0 the exact
ends 100 and 130 wrap to 100 and -126. There the bounds follow `conversion_integer.md`'s rule for a box under wrap:
the wrapped images where both exact ends lie in one run of 2**w, and the format's whole range otherwise. Saturate is
monotone and the claim holds for it. Under error the raise is decided at the reference, and the bounds are the
corner image clipped to the format's range.

- The four products and the two sums are exact, and each end is rounded once, so the bounds are the exact image
  of the inputs' intervals, rounded: each is the output for inputs at a corner of the intervals.
- `foundations.md`, Lemma 3, gives the tolerance from the bounds and the reference, which uses the midpoints and
  lies inside them. An end that rounds past the largest value sets that infinity's flag, and the finite range
  ends at the largest value.
- A NaN operand gives NaN. Evaluate each permitted infinity as another corner, separately from the finite
  intervals (`foundations.md`, A step at the corners of its inputs' ranges). The finite factor's signs at
  the ends cover both possible product signs. Also take zero where the factor's interval contains it, since
  zero times infinity is NaN. An infinite addend opposite to the product gives NaN too. These cases exhaust
  the special choices. Apply the same final conversion to each. For instance, an infinite result can become
  the signed largest finite value in a format without infinity under saturation.
- With an infinite input radius, every finite value of the operand's format is possible. Use its least and
  greatest finite values as the ends in the same corner proof. The same enclosure applies when the midpoint
  is non-finite but a stored value can be finite. An operand with no finite choice contributes no finite
  corner. Non-finite choices are considered separately. In particular an unbounded factor times an exact
  zero contributes zero at both finite ends, while an infinite factor times that zero gives NaN.
- **Flush to zero.** An operand below its read threshold may be read as a zero of its sign, so its interval is
  widened to hold 0 (`foundations.md`, Flush to zero between formats, R1), and a value below the output's
  threshold before the rounding may be returned as zero, so the bounds then hold 0 too (R2).

## The normal answer

The model has one implementation for given stored inputs: `normal()` is the exact a b + c at the inputs' normal
values, rounded once. For exact inputs it is the reference.

## The backward

`fma` is `multiply` in a and b and `add` in c, so its gradients are theirs:

- grad_a = grad conj(b) and grad_b = grad conj(a), each summed over its operand's broadcast copies
  (`multiply.md`, The backward);
- grad_c = grad, summed over c's broadcast copies (`add.md`, The backward).

Where an operand was broadcast, each gradient element is a sum over its copies by `foundations.md`,
Gradients of exact-value operations, the broadcast sum: the reference is the exact sum rounded once, and the default
is the per-copy model summed by `sum.md`'s model, widened to hold it. That holds PyTorch's `addcmul` backward, which
stores each per-copy product in the tensor's format (in float16 and bfloat16 too; in float16, grad a over the copies
of b = (1 + 2**-10, 1) with grad = (1 + 3 * 2**-10, -1) gives 2**-8, where the exact sum rounds to 0x1.004p-8) and
adds them by `sum_to`, under `any_order`. The forward kernels: CUDA's `addcmul` at value 1 is an explicit `std::fma`
(`DeviceAddCmulCdiv.cuh`), the fused operation in float32 and float64 and two roundings in 16 bits; the CPU's and
MPS's are three steps in source, computed in float32 for 16-bit tensors and so two roundings there, which in float32
and float64 GCC's NEON code on the Spark and Metal may contract into the fused operation at value 1, as
`logaddexp2.md` measures for the same pattern (not probed for `addcmul`). Integer inputs have no gradient.
