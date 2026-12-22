# trace: proof

`exactref.trace(x)` of a matrix is the sum of its diagonal elements x_ii. It is one call of `exactref.sum` on the
`diagonal` view of x. It adds no rounding and no format of its own.

- **The view** picks each diagonal element once and drops the rest (`views.md`, The position maps). For an x that
  is an earlier result it carries the diagonal's bounds (`views.md`, A view of a result).
- **`sum`** proves the reference output (the exact sum rounded once; an exact zero sum is +0, or -0 when rounding
  toward -inf, and an empty one is +0), the tolerance under both standards, earlier results as inputs, and the normal
  answer (`sum.md`, sum is one matmul call).

**The roundings.** One call: the diagonal elements enter the sum exactly, never rounded on their own, and are
accumulated in the compute format (`foundations.md`, Lemma U: exact terms), then the output's rounding. The
reference has one rounding.

**The compute format.** `sum`'s model accumulates in the compute format, the output's by default for float32 and
float64. PyTorch's CPU kernel accumulates a float32 trace in float64, and a complex64 trace in complex128, and
rounds the total once. That is the same model with that compute format, `tolerance(compute="float64")`. It is not an
implementation of the default's model, which accumulates in float32, so the default is not proven to hold it.

- **Why the two differ.** A total rounded to float64 and then to float32 is rounded twice. The example below shows
  that double rounding; the default's own float32 accumulation in index order gives 1 there too. With the three
  diagonal elements 1, 2**-24, and 2**-60, the exact sum lies just above the midpoint of 1 and 1 + 2**-23 and
  rounds once to 1 + 2**-23. In float64, 1 + 2**-24 is exact, adding 2**-60 rounds back to it, and that value is
  the midpoint itself, which rounds to float32 as 1.
- **Three terms are needed.** For two float32 values a and b with |a| >= |b|, the float64 sum rounded to float32
  is the exact sum rounded once. Where a + b is exact in float64 there is one rounding. It is exact where b's
  exponent is at most 28 below a's: the sum then spans at most 53 bits, a carry included. Otherwise |b| is
  below 2**-28 |a|, so a + b is within that of a, and so is its float64 rounding, since rounding is monotone
  and a is a value of float64. The nearest float32 midpoint is at least 2**-26 |a| from a,
  so both round to a.

**Special cases.** `sum`'s: integer and bool elements are summed in int64, where the order does not matter and
the tolerance is 0; a complex trace is two real sums; NaN, or infinities of both signs, on the diagonal give NaN.
An off-diagonal element takes no part, whatever it is.

**A source with its own `covers()`.** `diagonal` is not a permutation, so the diagonal of such a result is
judged by its forward bound (`views.md`, A source with its own covers()), and the sum takes those bounds as its
terms' radii.

## The backward

The trace's derivative in x is the identity matrix, so the gradient of x is grad times the identity: grad at
each diagonal position and zero at every other one. It is one call: `sum`'s backward gives grad times 1 at each
diagonal element (`sum.md`, The backward), rounded once where grad's format is not x's, and no diagonal position
is picked twice, so nothing is added. An off-diagonal element does not enter the trace, and its gradient is an
exact +0. The whole is a join of that result and an exact constant (`views.md`, Joins and exact constants),
with no rounding of its own.
