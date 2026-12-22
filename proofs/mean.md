# mean: proof

`exactref.mean(x, axis)` is the mean of the reduced elements of each output.
This file proves that its reference output is the exact mean rounded once,
and that `tolerance()` bounds every correct implementation.

Every statement below is about one output element, whose reduced elements
are x_1 .. x_n. The compute format is C and the output format is O.

## The reference output

The exact value is S / n with S = x_1 + ... + x_n. The inputs are values of
binary formats, so S is formed exactly, as `sum.md` has it (one call of
matmul's product, each reduced element times 1), and S / n is a fraction.
The kernel rounds that fraction once to O in every rounding mode, and
`exact` holds it (`foundations.md`, Lemma P and The exact output).

- **Zero.** An exact zero mean is +0 (-0 when rounding toward -inf), the
  sum's rule (`sum.md`).
- **Non-finite values.** They are the sum's (`sum.md`): any NaN gives NaN,
  infinities of both signs give NaN, and otherwise an infinity stays. A
  finite count does not change them.
- **No elements.** n = 0 gives 0 / 0, which is NaN, as PyTorch returns.
- **Complex inputs.** The real and imaginary parts are two means.
- **Integer and bool inputs** raise, as in PyTorch.

## The model

The model is PyTorch's CPU method: the sum accumulated in C, then one true
division by the count, then the final rounding. PyTorch divides by the
count as C holds it, which is the count itself up to 2**p (2**24 elements in
float32); Lemma P covers both. For float16 and bfloat16
the sum is accumulated in float32, the default compute format, and divided
there.

By `foundations.md`, Lemma P, with X the sum's interval under the standard
asked for (`sum.md`: normal accumulation or any order, with exact terms),
every implementation's value before its final rounding lies in X / n joined
with Lemma 1's enclosure of its rounding to C, and Lemma 3 gives the bounds.

- **The reference lies inside** wherever a finite sum is possible: X
  contains the exact S (the sum with no rounding made), so X / n contains
  S / n.
- **Uncertain inputs** enter through the sum's interval (`foundations.md`,
  Results as inputs), which the division then scales.
- **Flush to zero.** The sum's rule, Lemma 1's flushing case for the
  quotient, and R2 for the final rounding (`foundations.md`, Flush to zero
  between formats).
- **Overflow.** The sum's flags. A finite sum is at most C's largest
  value, and its quotient by a count of 2 or more is at most half of that,
  so the division adds none. A sum whose whole interval lies past the
  largest value has no finite quotient: there is no finite range, the
  flag of C's infinity of that sign is set (NaN's in a format without
  one), and the reference, which no implementation in C returns, is
  outside.

**A rounded factor.** PyTorch's CUDA kernels multiply the sum by
r = fl_C(fl_C(o) / fl_C(N)), with o the number of outputs and N the number of
input elements, each converted to C first (`ReduceMomentKernel.cu`, the
factor `static_cast<factor_t>(iter.num_output_elements()) / iter.numel()`).
Where C holds o and N exactly (both below 2**24 in float32), r is fl_C(1 / n),
the rounded reciprocal of the count n = N / o; past that the two conversions
can move it further. Either way it differs from the true division on about a
fifth of float32 outputs and half of float64 ones, and it is not this model.
It is the chain `multiply(sum(x, dtype=C), r, dtype=O)` with r that rounded
factor: two operations of this library, each with its own proof.

## The normal answer

The sum's normal answer (`sum.md`: index order in C, each addition rounded
to nearest even), divided by the count as C holds it and rounded to C to
nearest even, then rounded to O. It is one of the model's implementations.

## The backward

With the output gradient g, grad_x at each reduced element is g / n: the
exact quotient rounded once to the input's format. It is one division per
element, so it is `divide.md`'s real or complex quotient with the exact
divisor n, and its special values and normal answer are that proof's.
PyTorch divides by the count read in the compute format C, as the forward
does (Lemma P), so the bounds are the join of `divide.md`'s bounds for the
divisors n and fl_C(n); they differ only where C does not hold n (float32
past 2**24, or a 16-bit compute format). Integer inputs have no gradient.
