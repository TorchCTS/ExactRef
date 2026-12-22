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
  compute format. `index_put(accumulate=True)` rounds each addition to the
  dtype: `tolerance(compute=dtype)`. So does `index_add`, but for the CPU's
  `index_add` on a base of two or more dimensions along its first or last
  axis, with alpha 1, int64 indices, and a source of the base's shape apart
  from that axis, which runs `scatter_add` (PyTorch 2.14.1,
  TensorAdvancedIndexing.cpp) and accumulates in float32.
- **Uncertain inputs.** base and src may be earlier results; each term then
  lies within its radius, by `foundations.md`, Results as inputs, as in the
  product.
- **Bool operands** raise TypeError, as in `add`.

**A held alpha.** With `held=H` the implementation first rounds alpha to
nearest even to H (to each format of a sequence in turn), as `multiply.md`'s
Held scalars does a scalar: alpha' = fl_H(alpha), a value known exactly. The
model above then runs with alpha' in place of alpha, and its interval before
the final rounding comes from the operands and alpha' alone, so Lemma 3
(which holds for any reference) gives the bounds measured from the reference
with alpha as given, which they need not hold. PyTorch's `index_add` reads
alpha so: its CPU loop for a base of at most one dimension and CUDA's kernel
in the dtype (`alpha.to<scalar_t>()`), its CPU loop for more dimensions in
`add_stub`, as `add` reads its alpha (`add.md`, Held scalars). On the macOS arm64
CPU and MPS (PyTorch 2.15.0, alpha 0.1 and 1/3, float32, float16, and
bfloat16) H the dtype covers every path, with C the dtype for 16-bit ones.

**The normal answer** is the model with every rounding made, to nearest
even, in source order starting from b: the product kernel's normal answer
for the row.

## The backward

With the output gradient g: grad_base = g, and grad_src at source element i
is conj(alpha) g at i's output position. grad_base, and grad_src with alpha
1, are g itself, converted to the operand's format part by part
(`convert_float_format.md`): a complex product by 1 + 0i would make the
other part of an infinite one NaN, where the gradient keeps it. With another
alpha, grad_src is one product per element (g times conj(alpha)), so it is
`multiply.md`'s, rounded once to src's format, by IEEE 754's rules, as
PyTorch multiplies by alpha; with `held=H`, `multiply.md`'s Held scalars with
alpha as the scalar. PyTorch's backward is `grad * alpha`, a `mul` by a
scalar, which reads it in float32 for float16 and bfloat16 on the CPU and
MPS, and in the dtype for float32 (`multiply_held_scalar`'s docstring; the
probe above). For a complex alpha with a nonzero imaginary part PyTorch's
derivative of `index_add` is `maybe_multiply(..., alpha)`, where `add`'s is
`maybe_multiply(grad, alpha.conj())` (`derivatives.yaml`): it gives g alpha,
the conjugate of the gradient under PyTorch's own convention, so it is not
covered (on the Mac CPU, the Spark's CPU, and CUDA it is exactly g alpha at
every element, PyTorch 2.15.0). A real alpha on complex64 and
complex128 is covered with H the dtype in both directions. Bool operands
raise TypeError, as in `add`.
