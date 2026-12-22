# vecdot: proof

`exactref.vecdot(x, y)` along an axis is the sum of the products conj(x_k) y_k over that axis, for each position
of the other axes, which broadcast. Both operands have the axis, with one length along it: an operand without it,
or of length 1 along it, raises ValueError, where `torch.linalg.vecdot` broadcasts it. It is one call of
`exactref.matmul` on views:

- x with the axis moved last and a new axis of length 1 before it, so each vector is a 1 x n row, conjugated;
- y with the axis moved last and a new axis of length 1 after it, so each vector is an n x 1 column;
- the product's 1 x 1 matrices, with those two axes of length 1 left out.

It adds no rounding and no format of its own.

**The views are exact.** Moving an axis is a permutation, and adding or leaving out an axis of length 1 is a
reshape (`Result.reshape` for an earlier result). Each keeps every element once (`views.md`, Permutations, and
views that drop or repeat). Conjugating flips the sign bit of each imaginary part
and changes nothing for a real x. For an x that is an earlier result, each part keeps its radius, and the imaginary
part's normal value, range, and infinities take the other sign (`matmul.md`, Results as inputs, last
paragraph).

**The call.** `matmul.md` proves the reference output (each element the exact sum of n products rounded once; an exact
zero sum is +0, or -0 when rounding toward -inf), the tolerance under both standards, the named algorithms, earlier
results as inputs, and the normal answer. matmul batches over the other axes, so every output element is one entry of
that one call.

**The roundings.** One call: matmul's model of n products and their accumulation, then the output's rounding. An
implementation that rounds each product conj(x_k) y_k to the compute format and then sums them is in that model
(`matmul.md`, The tolerance, Model). PyTorch's composite for operands that are not 1-D, `x.conj().mul(y).sum(dim)`
(`BatchLinearAlgebra.cpp`), stores each product in the tensor's format F; in float16 and bfloat16 that is not the
compute format, so the composite is a chain, `multiply` into F and then `sum`, outside the default (as `losses.md`
says of the same form). In float16 with the rows x = (1 + 3 * 2**-10, -1) and y = (1 + 3 * 2**-10, 1) of 2-D
operands (PyTorch sends 1-D operands to `vdot`), it gives 1536 * 2**-18 where the reference is 1538 * 2**-18, 2 ulps
away, with a tolerance of 0.

**Special cases.** matmul's. With two 1-D operands `vecdot` is `dot` with x conjugated (`dot.md`).

## The backward

`matmul`'s for the two views (`matmul.md`, Backward), moved back to its operand's shape, which keeps every
element once (`views.md`, A view of a result). Where no axis broadcasts, each element is one product, a matmul
with contraction length 1. Where an operand was broadcast along other axes, its element's gradient is the sum
over the copies broadcasting made of it, which `matmul`'s backward folds into the contraction: one exact sum
rounded once, with that call's tolerance. In float16 and bfloat16 PyTorch's `mul` backward stores g times the
other operand in the tensor's format before summing the copies, the same chain as the forward's 16-bit composite,
outside the default. x's gradient is the row's, conjugated,
which is exact.
