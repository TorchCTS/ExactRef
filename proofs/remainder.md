# fmod, remainder, ieee_remainder: proof

The three remainders of a division a / b differ in the integer they subtract:

- `fmod(a, b)` = a - b trunc(a / b): the sign of a, and |r| < |b|;
- `remainder(a, b)` = a - b floor(a / b): the sign of b, and |r| < |b|;
- `ieee_remainder(a, b)` = a - b n, with n the integer nearest a / b and the even one at a tie: |r| <= |b| / 2.

This file proves that `fmod` and `ieee_remainder` are values of the format, that all three are computed exactly
with work that does not grow with the quotient, and that the bounds hold every correct implementation. Every
statement is about one output element after broadcasting. Operands of different formats are promoted to one that
holds both values exactly, as in `multiply.md`; F is that format and p its precision. A finite nonzero operand is
written with integers: a = s_a A 2**i and b = s_b B 2**j, with signs s_a and s_b, 0 < A < 2**p, 0 < B < 2**p,
and 2**i and 2**j the operands' units in the last place. The shared rules are in `foundations.md`, Exact-value
operations.

## The reference output

**Lemma Rm1 (the remainder is a value of F).** For finite a and b != 0, `fmod(a, b)` and `ieee_remainder(a, b)`
are values of F.

*Proof.* Let r be either remainder. r = a - b k for an integer k, so r is a multiple of 2**min(i, j).

- If i >= j, r is a multiple of 2**j with |r| < |b| = B 2**j (at most |b| / 2 for `ieee_remainder`), so r / 2**j
  is an integer below 2**p in magnitude.
- If i < j, r is a multiple of 2**i. Where |a| < |b| for `fmod`, or |a| <= |b| / 2 for `ieee_remainder`, the
  integer subtracted is 0 (at |a| = |b| / 2 the quotient is halfway between 0 and +-1, and 0 is even) and r = a.
  Otherwise |r| < |b| <= |a|, or |r| <= |b| / 2 < |a|, so r / 2**i is an integer below A < 2**p in magnitude.

In each case r is an integer of fewer than p + 1 bits times a unit that F has, so it is a value of F. []

**Lemma Rm2 (bounded work).** m = |a| mod |b|, and the parity of trunc(|a| / |b|), are computed with integers
of at most 2 p + 2 bits and a number of multiplications that grows with the logarithm of i - j.

*Proof.* If i >= j, |a| / 2**j = A 2**(i - j) and |b| / 2**j = B are integers, and

    A 2**(i - j) mod 2 B = ((A mod 2 B) (2**(i - j) mod 2 B)) mod 2 B.

The power 2**(i - j) mod 2 B is computed by squaring and multiplying modulo 2 B, in at most 2 log2(i - j + 1)
+ 2 products of integers below 2 B < 2**(p + 1). Call the result m'. Then m = (m' mod B) 2**j, and the quotient
is odd exactly where m' >= B. If i < j, |b| / 2**i = B 2**(j - i). Where j - i is at least the number of bits of
A, that exceeds A, so m = |a| and the quotient is 0. Otherwise B 2**(j - i) has fewer than 2 p bits, and one
integer division of A by it gives the quotient and m. i - j is bounded by F's exponent range, so the work is
bounded whatever the exponents. []

A prototype of this reduction equals Python's Fractions on 20,005 pairs with quotients up to 2**2097.

**`fmod`.** The reference is s_a m, a value of F by Lemma Rm1, with nothing rounded.

**`ieee_remainder`.** With k = trunc(|a| / |b|), the integer nearest |a| / |b| is k where 2 m < |b|, k + 1 where
2 m > |b|, and at the tie 2 m = |b| the even one of the two. The reference is s_a m where k is kept and
s_a (m - |b|) where k + 1 is taken. The comparison of 2 m with |b| is a comparison of integers, and k's parity
comes from Lemma Rm2, so the tie is decided exactly. The result is a value of F by Lemma Rm1.

**`remainder`** is `fmod` and one rounded addition. Let m_s = `fmod(a, b)`. If m_s = 0 the quotient is an integer, and
if m_s has b's sign then a / b > 0; in both cases floor(a / b) = trunc(a / b) and a - b floor(a / b) = m_s.
Otherwise a and b have
opposite signs and a / b is not an integer, so floor(a / b) = trunc(a / b) - 1 and a - b floor(a / b) = m_s + b.
That sum need not be a value of F (for a = -1e-30 and b = 1 it is 1 - 1e-30), so the reference is `add(m_s, b)`:
the exact sum rounded once. A rounded result can equal b.

**The sign of a zero remainder.** A zero `fmod` and a zero `ieee_remainder` take a's sign. A zero `remainder`
takes `fmod`'s sign, the dividend's: no addition happens where m_s = 0, so `remainder(0.0, -1.0)` is +0.0. Where
the addition happens the sum is not zero, since 0 < |m_s| < |b|. A format with no -0 stores its one zero for
each of these (`foundations.md`, Exact-value operations, A result the output format does not hold).

**Zero divisors and infinities** follow IEEE 754:

- a zero b gives NaN, and so does an infinite a;
- an infinite b with a finite a gives a for `fmod` and `ieee_remainder`. For `remainder`, m_s = a, and the
  addition gives a where a is zero or has b's sign, and the infinity b where a is nonzero with the other sign;
- a zero a with a nonzero b gives that zero;
- a NaN operand gives NaN.

**Integer inputs.** `fmod` and `remainder` take integers with the same definitions (the dividend's sign and the
divisor's sign). The result is below the divisor in magnitude, so it is a value of the format. `ieee_remainder` on
integers is the exact integer remainder with its tie rule (the even quotient), in the integer format; a negative
one in an unsigned format follows the existing wrap, error, and saturate rules. An integer scalar divisor beside an
integer tensor must be a value the format holds, and raises ValueError otherwise (`minmax.md`'s rule); an integer
divisor or dividend of shape () of another integer format is read in the tensor's format with wrap, as PyTorch converts
a 0-d tensor, and is then an operand of that format. Bools beside integers are 0 and 1. An integer zero
divisor has no value and raises ZeroDivisionError; PyTorch's CPU kernel also raises. An integer operand beside a
floating-point one is read as `foundations.md`, Integers read in a floating-point format, reads it. A float scalar
beside a bool or integer tensor gives float32, with the integers read the same way.

## The tolerance

**Exact inputs.** `fmod` and `ieee_remainder` round nothing: the tolerance is 0. `remainder`'s is that of its one
addition (`add.md`), which is 0 where the compute format is the output's and the sum is rounded once, away from a
tie (Lemma V lets a tie go either way: float32 a = -3 * 2**-25, b = 1).

**An earlier result as input.** Write R(a, b) for any of the three exact remainders before `remainder`'s
rounding. On each region between two consecutive lines a = k b (for `ieee_remainder`, a = (k + 1 / 2) b) and on
one side of b = 0, the subtracted integer is constant, so R(a, b) = a - k b is linear in a and b there.

**Lemma Rm3 (two uncertain operands).** Let the boxes of a and b be [a_1, a_2] and [b_1, b_2] with 0 not in
[b_1, b_2]. Every value of R on the product of the boxes lies between the least and the greatest of the sets S of
Lemma Im taken on the four edges of the product: in a at b = b_1 and at b = b_2, and in b at a = a_1 and at
a = a_2.

*Proof.* Take a point of the product; it lies in one region, on which R is the linear function a - k b. The part
of the product in the closure of that region is a convex polygon, and a linear function on a polygon lies between
its values at the polygon's vertices. A vertex is a corner of the product, or a point where one of the region's
two lines meets an edge of the product (the two lines meet each other only at b = 0, outside the product). Each
vertex lies on an edge that has points of the region next to it: if no edge at the vertex did, the product would
meet the region's closure only on the line the region leaves out, and would hold no point of the region. The
value of a - k b at the vertex is the value of R on that edge at the point, or its one-sided limit along the edge
from the region's side. Both are in S for that edge, with the points where the edge meets the lines taken as J. []

So the bounds are those of `foundations.md`, Lemma Im, Several operands:

- **Many jumps.** Where an edge holds more than three jump points, S on it is replaced by the function's whole
  range: [0, |b|), (-|b|, 0], or (-|b|, |b|) by the signs (a's for `fmod`, b's for `remainder`), with |b| the
  largest of the box, and half of it on both sides for `ieee_remainder`; `fmod` and `ieee_remainder` are also no
  larger than the largest |a|. With three or fewer, S is evaluated. The whole range is valid and can be wider
  than the image.
- **An end that is a limit not attained.** `fmod` and `ieee_remainder` of operands in F are values of F with no
  rounding (Lemma Rm1), so such an end, where no attained member of S equals it, is moved to the value of F next
  to it inside. `remainder` is R rounded once, so its limit stays as the real end and the one rounding is applied
  to it: the stored a = -1e-30 and b = 1 give fl(1 - 1e-30) = 1.0, the limit |b| itself. The same holds for its
  whole range, which is closed at |b| after the rounding.
- A box of b that holds 0 gives the NaN flag and the whole range.
- `remainder`'s bounds are the image of R widened by its one rounding (`foundations.md`, Lemmas 1 and 3), with
  `add.md`'s cases at each end, so a box's bounds are never narrower than a point's.
- A stored infinity or NaN that an earlier result's flags allow maps by the special values above.
- Integer boxes take the image over the boxes as real intervals, its ends moved inward to integers (an unattained
  limit to the next integer inside), and no rounding: sound, and wider than the image over the boxes' integers where
  a divisor box holds non-integer points that the real image reaches (a = 10 over b in [3, 4] gives fmod in [0, 3],
  where the integers give {1, 2}).

**A scalar divisor** enters the value by arithmetic (`foundations.md`, A scalar parameter, (b)). The reference
uses the scalar s as given: the exact remainder R(a, s), rounded once to the output where the format does not hold
it. The default model takes s exactly, so it is that one rounding, as `multiply.md` takes a scalar. A kernel that
first rounds the divisor to a format H is `fmod_algorithm(held=H)` or `remainder_algorithm(held=H)`: with
s' = fl_H(s) it computes R(a, s'), a value known exactly and, with H wider than F, rounded once into F, and
`remainder`'s addition after it. For an exact a the
image is the two values R(a, s) and R(a, s'), and the method's bounds are its own value, measured from the
reference by Lemma 3 (`multiply.md`, Held scalars); it is not the whole range. The two differ by k (s' - s) for
every a whose quotient k is the same and not 0, and by a jump where a / s and a / s' round to different integers.
For a box of a the method's bounds are Lemma Im's in a at the divisor s'. The divisor s is a Python scalar or, in the
forward, an exact floating-point array of shape () beside a floating-point a with dimensions, which the kernel takes
as a scalar and which leaves the promoted format a's; any other divisor raises TypeError, as an earlier result's box
and a divisor that sets the promoted format are not modeled. H is a format or a sequence of formats
(`multiply.md`, Held scalars); a 16-bit divisor is a wrapped scalar, cast by TensorIterator on the CPUs and CUDA
(`foundations.md`, How a number reaches a 16-bit type, the tensor-copy path): ("float32", "bfloat16") on
those devices, ("float32", "float16") on the Spark's CPU, Windows, and CUDA, and "float16" on the Mac's CPU,
inferred from the comparisons' measured readings, which take the same path, and not measured for `fmod` or
`remainder`. MPS loads the scalar in its kernel and its route was not read; MPS's `fmod` with a 16-bit scalar
divisor is not modeled. For bfloat16 a = 3 and s = 1 + 2**-7 + 2**-8 - 2**-30, held="bfloat16" reads 1 + 2**-7 and
gives 0.984375, while the CPU and CUDA kernels read 1 + 2**-6 and give 0.96875.

**Flush to zero.** With `flush_to_zero` (`foundations.md`, Exact-value operations, Flush to zero), an operand below
R1's read threshold (`foundations.md`, Flush to zero between formats) may be read as a zero of its sign, and a result
below R2's threshold may be a zero. The operand has two readings, itself and that zero, and the bounds are the hull of
the operation's values at them: such an a adds the zero of its sign, and such a b adds the NaN that IEEE 754 gives a
zero divisor, and nothing else. No float16 value is below the read threshold under the default compute format, so
nothing flushes there.

**What is not covered.**

- The CPU kernels' `fmod` and `remainder` where a / b overflows the format the kernel computes in (float32 for
  bfloat16): they return NaN or a wrong value there. The reference is the exact value, and those outputs are not
  covered. In float16 no quotient overflows.
- MPS's `remainder`, which is `x - y * floor(x / y)` with a rounded division.

## The normal answer

`normal()` is the reference for `fmod` and `ieee_remainder`, and `add.md`'s normal answer of m_s + b for
`remainder`. With a scalar divisor the default's uses s, and a held method's uses s'.

## Backward

A broadcast operand's gradient is summed over its copies (`foundations.md`, Gradients of exact-value
operations), with `sum.md`'s model; each statement below is per copy. One compute format C sets both the
per-copy steps and the sum's. PyTorch sums 16-bit copies in float32, so a named method describes a kernel in one
call only where both match it: where the per-copy steps run in float32 too (the scalar-operand paths below), or
where the operand has the output's shape and nothing is summed. A tensor-format quotient summed in float32 is two
checks: the per-copy gradient with C = F, on an operand of the output's shape, and the sum of those copies with
`sum.md`'s bounds. This holds for both operands' gradients.

Away from the jumps, R(a, b) = a - k b with k constant, so the derivative in a is 1 and the derivative in b is
-k: minus the truncated quotient for `fmod`, minus the floored quotient for `remainder`, and minus the nearest
integer for `ieee_remainder`. At a jump the derivative does not exist, and the reference takes the same formulas
there, PyTorch's values for `fmod` and `remainder`.

- **grad_a** is `grad` itself.
- **grad_b, the reference:** -`grad` k with k the exact integer quotient (truncated for `fmod`, floored for
  `remainder`), the exact product rounded once. k is an integer division of the operands' integers, exact at any
  size.
- **grad_b, the default model:** fl(-`grad` fl*(k)): the exact k rounded to the compute format's precision with no
  exponent limit, then the product rounded, joined with the reference. With no limit a quotient past the format's
  range stays finite: a = 1e30, b = 1e-10, and `grad` = 1e-35 give a gradient near -1e5, not an infinity times
  `grad`. The factor multiplies `grad`, so k = 0 with an infinite `grad` gives NaN, and k = 0 with a finite `grad`
  gives a zero whose sign the product sets: both zeros stand in the bounds there.
- **`fmod_algorithm(formula=True)`** is PyTorch's sequence, grad_b = -grad * a.div(b, rounding_mode="trunc"): q =
  trunc(fl_C(a / b)), the quotient rounded in the compute format C and truncated; q' = fl_F(q), the truncated
  division's output stored in the tensor's format F; and grad_b = (-grad) q', the product rounded once into F. The
  truncated rounded quotient can be one above the exact quotient: a = 1 and b = fl(0.1) in float32 give 10 where the
  quotient is 9. It is measured from the reference and is not part of the default.
  - In a 16-bit format, C = F (`tolerance(compute=<the tensor's format>)`) is CUDA's and MPS's sequence for any
    divisor, and the CPUs' but where the divisor is the kernel's scalar operand; C = float32, the default, is the
    CPUs' there, whose kernel branch computes in float32 and casts (PyTorch 2.15.0 on the macOS arm64 CPU). The
    branch's test is `iter.is_scalar(2)` (BinaryOpsKernel.cpp, PyTorch 2.14.1): every dimension of the iterator
    has stride 0 or size 1 for the divisor. That holds for one element (0-dim or shape (1,)), for one element
    broadcast to the output's shape or an expanded view of it, and for a Python scalar, whatever the number of
    logical elements.
  - In bfloat16, a = 1000, b = 3, and `grad` = 3: with C = F, q = q' = 334 and grad_b = -1000; with C = float32, q =
    333, q' = 332, and grad_b = -996. In float16, a = 6148, b = 3, and `grad` = 3: with C = F, q = q' = 2050 and
    grad_b = -6152; with C = float32, q = 2049, q' = 2048, and grad_b = -6144. The exact quotients are 333 and 2049.
  - Special values, by IEEE 754 on the steps: b = 0 gives q an infinity (NaN for a = 0), so grad_b is an infinity
    times -`grad`, where the reference is NaN; an infinite a with a finite b != 0 gives an infinite q; an infinite
    b with a finite a gives q a zero; two infinite operands, or a NaN operand, give NaN.
  - On boxes it is the chain `divide`, the truncation of `rounding_integer.md`, the conversion into F, and `multiply`,
    each step's bounds carried through Results as inputs.
  - Which CPU path runs can depend on the build, so both settings exist, and the target data names the reading. A
    build whose vector body runs in float32 beside a scalar tail in the format gives one tensor both readings:
    neither setting holds it, and it is not covered. None of the five devices measured is such a build.
- **`remainder_algorithm(formula=True)`** is PyTorch's sequence, spelled out below. It is measured from the
  reference and is not part of the default.
- **`formula=True` with `held=H`**, on `fmod_algorithm` and `remainder_algorithm`, is the held pair of
  `foundations.md` (Held pairs) over the formula method: an exact floating-point operand s of shape () of either
  place, beside an array with dimensions, is rounded to s' = fl_H(s), the formula method runs at s', and the bounds
  are measured from the reference at s. PyTorch 2.15.0 reads such an operand two ways
  (`aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`, `tools/autograd/derivatives.yaml`):
  - The forward kernels, `fmod_kernel` and `remainder_kernel`, have no scalar branch, and read the operand cast to
    the array's format (`foundations.md`, How a number reaches a 16-bit type, path (2)).
  - The gradient's quotient `a.div(b, rounding_mode="trunc")` or `"floor"` with a 0-d b takes the reduced-float
    scalar branch of `div_trunc_kernel` or `div_floor_kernel` (BinaryOpsKernel.cpp:215-219 and 312-316), which reads
    b as fl_32(s) (path (1)) and computes in float32. With a 0-d a the quotient takes the generic kernel in the
    array's format, with a cast to it (path (2)).

  So PyTorch's CPU beside a float16 or bfloat16 array, with a float64 or float32 operand of shape (), is:
  - for a 0-d b, `held="operand"` for the forward, and `formula=True, held="float32"` with C = float32 for the
    gradients;
  - for a 0-d a, `formula=True, held="operand"` for the forward and the gradients, grad_b with C = F, and a's
    gradient, its copies summed in float32, with C = float32. With C = F that sum would run in F: at 4096 copies its
    range is 786 wide in float16 and 7.3e9 in bfloat16, against at most 0.10 with C = float32.

  Beside a float32 array the forward and the quotient's generic kernel cast a float64 operand of shape () to float32
  (path (2)): `formula=True, held="operand"` for the forward and the gradients. For `"operand"`, a float64 value
  reaches bfloat16 through float32, as the rule of path (2) gives. Measured on the macOS arm64 CPU, 4096 elements, 5
  seeds:
  - both operations, float16 and bfloat16 arrays, float64 and float32 operands 0.3, 0.75, 1 + 2**-8 + 2**-30, and 2.7,
    each times 5 as a dividend, in both places: all 64 cases are covered in the forward and both gradients;
  - the other reading misses: a float64 divisor 0.3 at `"operand"` misses grad_b on 4 or 5 of 5 seeds, and a float64
    dividend 6.7 at `"float32"` misses grad_b on 5 of 5 beside bfloat16 (beside float16 the two readings give the
    same quotients at 6.7);
  - beside float32, a float64 divisor 0.3 and a float64 dividend 6.7 are covered with `held="operand"`, and the
    formula alone misses the forward on 5 of 5;
  - at (4, 1024, 256) in bfloat16, wrapped by a 0-d float32 period 6.2831855, the forward and both gradients are
    covered for both operations.
- `ieee_remainder`, which PyTorch does not have, has the default model only.

**Special values of the reference and of the default grad_b:**

- b = 0 gives NaN, and so does an infinite a: the forward is NaN there.
- An infinite b with a finite a: where the forward returns a (k = 0) the gradient is a zero, either zero by the
  product's sign; where the forward's reference is the infinity (a nonzero with the other sign, k = -1), it is
  `grad`, as PyTorch returns.
- A NaN operand gives NaN.
- A box of b that holds 0 gives the NaN flag and no bound.

### `remainder_algorithm(formula=True)`: the backward as the source computes it

PyTorch's formula for a tensor divisor is grad_b = -grad * a.div(b, rounding_mode="floor")
(`tools/autograd/derivatives.yaml`, remainder.Tensor), and the floored division of floats is `div_floor_floating`
(`c10/util/generic_math.h`). With fl the rounding to nearest even in the compute format C and F the tensor's format,
the steps are below. For a 16-bit tensor the default C, float32, is CUDA's and MPS's sequence for any divisor, and the
CPUs' where the divisor is the kernel's scalar operand (`iter.is_scalar(2)`, as for `fmod` above);
`tolerance(compute=<the tensor's format>)` is the CPUs' otherwise, whose kernel branch runs every step in the
tensor's own type (PyTorch 2.15.0 on the macOS arm64 CPU).
Which CPU path runs can depend on the build, so both settings exist, and the target data names the reading. A build
whose vector body runs in float32 beside a scalar tail in the format gives one tensor both readings: neither setting
holds it, and it is not covered. None of the five devices measured is such a build.

1. If b = 0, q = fl(a / b), IEEE 754's quotient by zero, and the steps 2 to 5 are skipped.
2. m = fmod(a, b), exact (Lemma Rm1).
3. u = fl(a - m), one rounded subtraction, and v = fl(u / b), one rounded division. a - m is b times the truncated
   quotient, which is a value of C where a's unit in the last place is no larger than b's, and is rounded
   otherwise.
4. If m != 0 and exactly one of b and m is negative, v is replaced by fl(v - 1).
5. If v != 0: q = floor(v), and where fl(v - q) > 0.5, q is replaced by fl(q + 1). An infinite v gives q = v (inf -
   inf is NaN, and the comparison fails). For a finite v both are exact. At this step v is 0 or at least 1 in
   magnitude: before step 4, a - m = b k with k the truncated quotient, so v is 0 where k = 0, and otherwise |u| >=
   |b| and |v| >= 1, the roundings being monotone and |b| and 1 values of C; step 4 acts only where a and b have
   opposite signs, where v <= 0, and moves it down. So v - floor(v) lies in [0, 1), is a multiple of v's unit in the
   last place, and is below |v|: a value of C. It is 0 where |v| is at least 2**(p_C - 1), so q + 1 is formed only
   for an integer q below 2**p_C in magnitude, p_C being C's precision. If v = 0: q is a zero with the sign of fl(a
   / b).
6. q' = fl_F(q): the floored division is its own kernel, whose output is a stored tensor, so q is rounded into the
   tensor's format.
7. grad_b = (-grad) q', the negation exact and the product rounded in C and then to F, one rounding where C is F.

Two examples, each computed with exact fractions, by setting:

- bfloat16, a = 1000, b = 3, `grad` = 3:
  - C = float32 (the default): u = 999, v = q = 333, q' = 332, and grad_b = -996;
  - C = F (every step in the tensor's format): u = 1000, v = q = q' = 334, and grad_b = -1000.
- float16, a = 6148, b = 3, `grad` = 3:
  - C = float32 (the default): u = 6147, v = q = 2049, q' = 2048, and grad_b = -6144;
  - C = F (every step in the tensor's format): u = 6148, v = q = q' = 2050, and grad_b = -6152.

In both, m = 1; with C = F the subtraction a - 1 rounds back to a, and the products -1002 and -6150 are ties
that round to the even value.

For exact a, b, and `grad` every step has one value, so the method gives one value, and its bounds are that value
measured from the reference, -`grad` times the exact floored quotient rounded once, by Lemma 3. They are not
joined with the default and need not hold the reference: the rounded steps 3 and 4 can leave v an integer away
from the exact quotient, step 5's correction moves q up by one where v - floor(v) is above 0.5, and step 6 rounds
q where F does not hold it.

**Special values**, each by IEEE 754 on the steps:

- b = 0: q is an infinity with the sign of a times the sign of the zero for a != 0, and NaN for a = 0 or a NaN a.
  grad_b is then an infinity, or NaN where `grad` is 0 or q is NaN.
- An infinite a with b != 0: m is NaN, so u, v, and q are NaN (the comparisons of steps 4 and 5 with NaN take
  the branches that keep it), and grad_b is NaN.
- An infinite b with a finite a: m = a, u = +0, and v is a zero. Where a != 0 and a and b have opposite signs,
  step 4 gives v = -1 and step 5 gives q = -1, so grad_b = `grad`. Otherwise v = 0 and q is a zero with the sign
  of fl(a / b), so grad_b is a zero, or NaN for an infinite `grad`.
- A NaN operand gives NaN.

**Step 5 on boxes.** With T = 2**(p_C - 1), step 5 for v != 0 is g(v) = ceil(v - 1/2) for |v| < T and g(v) = v
for |v| >= T, and the method builds it from images of v alone:

- above = ceil(fdim(v, 1/2)), the difference rounded toward +inf;
- below = -floor(fdim(1/2, max(v, -(T - 1/2)))), the difference rounded toward -inf;
- q = above where v > -1/2, below elsewhere, and v where |v| >= T.

For exact inputs v is 0 or at least 1 in magnitude (step 5 above), but the ends lo and hi of a box of v can be any
values of C, so the cases below cover every v.

1. *g is the kernel's step.* For 0 < |v| < T, v's unit in the last place u is at most 1/2. floor(v) + [v - floor(v)
   > 1/2] is then ceil(v - 1/2), a +0 for -1/2 < v <= 1/2 (floor(v) + 1 = +0 for -1/2 < v < 0, since -1 + 1 is +0
   under rounding to nearest). For |v| >= T, v is an integer and q = v. g is nondecreasing, so on a box [lo, hi] of
   v the kernel's q lies in [g(lo), g(hi)], and both ends are attained.
2. *The images.* Each image's bounds are its values at its operand's ends, rounded outward into C (Lemma Im). On
   the branch each is taken on:
   - above, for 1/2 < v < T: v - 1/2 is a multiple of u smaller than v, so a value of C and exact, and above =
     g(v). For v <= 1/2 fdim gives +0, and above is +0.
   - below, for -T < v <= -1/2: s = 1/2 + |v| is a multiple of u. Where C holds s it is exact, and below = g(v).
     Otherwise s has crossed into the next binade, s in [2**e, 2**e + 1/2) with 2**e >= 1 (|v| < 2**e, and s >= 1),
     whose unit is 2u; then u <= 1/4, since for u = 1/2 s is 2**e itself. s's outward ends are the multiples of 2u
     around it, at least 2**e and below 2**e + 1/2 + 2u <= 2**e + 1, and both floor to 2**e = floor(s).
   - below, for v > -1/2, which enters only a hull across -1/2: s = fdim(1/2, v) lies in [0, 1), its outward ends
     in [0, 1], so below lies in [-1, -0].
   - The clamp: for v <= -(T - 1/2), below is -T.
3. *The branches.* Where a comparison may go either way the bounds are the hull of the branches:
   - across -1/2, the hull is [g(lo), g(hi)]: below gives g(lo) at lo and lies in [-1, -0] above -1/2, inside the
     ends since g(lo) <= -1 and g(hi) >= 0; above gives g(hi) at hi and +0 at or below 1/2;
   - across T, the v branch gives hi = g(hi), and above's outward end at hi is at most hi. The lower end is
     min(lo, g(lo)), below g(lo) by less than 1/2 where lo's fraction is above 1/2 (float16 lo = 300.75, g(lo) =
     301);
   - across -T, the v branch gives lo = g(lo), and below is at least -T >= lo. The upper end is max(hi, g(hi)),
     above g(hi) by at most 1/2 where hi is not an integer (bfloat16 hi = -126.5, g(hi) = -127).

So the bounds hold the kernel's q everywhere, and they are [g(lo), g(hi)] except where v's box crosses T or -T, where
the v branch adds v's own inner end, at most 1/2 beyond. An infinite v takes the v branch, q = v, as in the kernel. A
NaN v gives NaN through below's fdim and the failed comparisons. v = 0 is step 5's zero branch, unchanged.

**On boxes** the method is the chain of these steps as this library's operations (`fmod`, `subtract`, `divide`,
the adjustment as a `subtract` of 1, step 5 as Step 5 on boxes builds it, the conversion into F, and `multiply`), each step's bounds carried through Results as inputs, with the hull over both branches where
a comparison of step 1, 4, or 5 may go either way.

**An uncertain input.** Where the operands' boxes hold a jump, k takes more than one value on the box, and the
bounds of grad_b are the hull of the model over those values (`foundations.md`, Gradients of exact-value
operations). A stored value that an operand's flags allow (a NaN, an infinity) is one more value of that operand,
and the exact-input rule for it joins the bounds and the flags: a possible NaN operand gives grad_b the NaN flag.
