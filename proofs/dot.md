# dot: proof

`exactref.dot(x, y)` is the sum of the products x_k y_k of two vectors of one length. It is
`exactref.matmul(x, y)` with two 1-D operands: one call, which promotes x to a row and y to a column and returns
the one element (`matmul.md`). Neither operand is conjugated. It adds no rounding and no format of its own.
`matmul.md` proves:

- its reference output: the exact sum of the n products rounded once (The reference output), with an exact zero
  sum +0, or -0 when rounding toward -inf, an empty sum +0, and non-finite terms by IEEE rules on exact values;
- its tolerance under both standards (The tolerance): normal accumulation of the products, each rounded to the
  compute format or fused, in index order or in lanes, and under `any_order` every order that does not overflow;
- its named algorithms (Algorithms), each of which fixes one accumulation;
- earlier results as inputs (Results as inputs);
- its normal answer (`foundations.md`, Lemma E).

**The roundings.** One call: matmul's model of n products and their accumulation in the compute format, then the
output's rounding. The reference has one rounding.

**A library's order.** An implementation that hands the vectors to a BLAS computes the same products and adds
them in that library's order. Under `any_order` the tolerance holds every such order that does not overflow, and
under the normal standard the orders `matmul.md` names.

## The backward

`matmul`'s (`matmul.md`, Backward): grad_x = grad conj(y) and grad_y = conj(x) grad. With 1-D operands each is a
matmul with contraction length 1, so each element is one product rounded once.
