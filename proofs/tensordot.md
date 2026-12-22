# tensordot: proof

`exactref.tensordot(a, b)` contracts chosen axes of a with chosen axes of b, pair by pair of equal lengths (an
unequal pair raises ValueError, as numpy's does; PyTorch accepts a length-1 axis beside one of any length, summing
the other in the tensor's format first, a chain outside the default): each output element is the sum, over every
index of the contracted axes, of the product of a's element and b's element at that index. It is one call of
`exactref.matmul` on views:

- a with its contracted axes moved last, reshaped to M x K: M the number of elements along its other axes and K
  the number along the contracted ones;
- b with its contracted axes moved first, in the order that pairs them with a's, reshaped to K x N;
- the M x N product, reshaped to a's other axes followed by b's.

It adds no rounding and no format of its own.

**The views are exact.** A permutation of the axes and a reshape keep every element once (`views.md`,
Permutations, and views that drop or repeat; the reshape is `Result.reshape`). Both operands list the contracted
indexes in the same row-major order, so term k of row i and column j is a's element times the b element it is
paired with.

**The call.** `matmul.md` proves the reference output (each element the exact sum of K products rounded once; an exact
zero sum is +0, or -0 when rounding toward -inf), the tolerance under both standards, the named algorithms, earlier
results as inputs, and the normal answer (index order over k, which is row-major order over the contracted axes).

**The roundings.** One call: matmul's model of K products and their accumulation, then the output's rounding.

**Other routes to the same sum.** An implementation may sum a contracted axis whose two lengths are both 1 first (a
sum of one term, which is that term), call a dot product where M and N are 1, or multiply elementwise and then sum.
Each computes the same K products, rounded to the compute format or fused, and adds them in some order, which is
matmul's model (`matmul.md`, The tolerance, Model): the normal standard holds the orders it names, and `any_order`
every order that does not overflow. A product stored in the tensor's format F is rounded to the compute format only
in float32 and float64: PyTorch's full contraction of non-contiguous operands, `(t1.squeeze() * t2.squeeze()).sum()`
(`Linear.cpp`), stores the products in F, and in float16 and bfloat16 it is a chain, `multiply` into F and then
`sum`, outside the default (`vecdot.md` gives an example).

**Special cases.** No contracted axis gives K = 1 and one product per element, the outer product of the two operands
(`outer.md`), up to the sign of a zero: a sum of one term that is an exact zero is +0, or -0 when rounding toward
-inf, by matmul's rule for a sum, where `outer`'s product has the sign of its factors. Contracting every axis of both
gives one element, the dot product of the two operands' elements (`dot.md`).

## The backward

`matmul`'s for the two views (`matmul.md`, Backward), with grad reshaped to M x N: grad for a's view is grad @ B^H
and for b's view A^H @ grad. Each is moved back through the inverse reshape and permutation, which keep every
element once (`views.md`, A view of a result).
