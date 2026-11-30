# scatter_add: proof

`exactref.scatter_add(base, index, src, axis=..., alpha=...)` adds alpha
times each source element to the output position its index names. This file
proves that its reference output is the exact value rounded once, and that
`tolerance()` bounds every correct implementation.

Every statement below is about one output element: its base value b, and
the source values s_1 .. s_c sent to it, in source order (row-major over
src). c differs from output to output, and can be 0.

## The contribution sum

The exact value is

    b + alpha s_1 + ... + alpha s_c,

a sum of c + 1 exact terms: b times 1, and each s_j times alpha, with alpha
an exact scalar (`add.md`). The outputs are grouped by c, and each group is
one call of matmul's product whose rows are (b, s_1, .., s_c) and whose
column is the coefficients (1, alpha, .., alpha). Every output element comes
from exactly one such call. So:

- the reference output is the exact sum rounded once (`matmul.md`, The
  reference output), in every rounding mode, with integers wrapping unless
  `overflow` says otherwise;
- an output with c = 0 is b rounded to the output format, which is b itself
  where that format holds it;
- a zero part of a nonzero complex alpha adds no term, by the coefficient
  rule (`matmul.md`), as in `add.md`.

**Zero.** No output is a reduction of like terms: each is the expression
b + alpha s_1 + ... . So an exact zero takes the sign IEEE arithmetic gives
that sum taken from b onward (`matmul.md`, the elementwise rule, as
`add.md` uses it): -0 only while b and every term is -0, and a cancellation
is +0 (-0 when rounding toward -inf).

## The model

PyTorch's `scatter_add` reads the base value and adds the contributions one
at a time in source order, in the compute format C:

    t_j = fl_C(alpha s_j)    (exact where alpha is 1 or -1),
    acc = b,    acc = fl_C(acc + t_j) for j = 1 .. c,

then the final rounding. This is matmul's model for the row above: each
product rounded on its own or fused into its addition, the first product
b times 1 exact, and the terms added in index order, which is source order.
So `foundations.md`'s Lemma S gives the normal bound (index order, or lanes
2 and 4, which the normal standard also allows), Lemma A the any-order
bound, and Lemma 3 the tolerance, as `add.md` has them for two terms. With
c + 1 <= 2 nonzero terms and exact inputs the few-terms rule gives the exact
set of outputs (Lemma F).

- **Any order** covers a kernel that adds contributions as they arrive, as
  atomic adds on a GPU do.
- **16-bit dtypes.** `scatter_add` accumulates in float32, the default
  compute format. `index_add` and `index_put(accumulate=True)` round each
  addition to the dtype: `tolerance(compute=dtype)`.
- **Uncertain inputs.** base and src may be earlier results; each term then
  lies within its radius, by `foundations.md`, Results as inputs, as in the
  product.

**The normal answer** is the model with every rounding made, to nearest
even, in source order starting from b: the product kernel's normal answer
for the row.

## The backward

With the output gradient g: grad_base = g, and grad_src at source element i
is conj(alpha) g at i's output position. Each is one product per element
(g times 1, and g times conj(alpha)), so each is `multiply.md`'s, rounded
once to its operand's format.
