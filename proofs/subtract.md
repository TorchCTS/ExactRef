# subtract: proof

`exactref.subtract(x, y, alpha=1)` is the elementwise x - alpha y. It is
`add(x, y, alpha=-alpha)` under its own name: a proxy.

Negating alpha is exact: alpha is taken as an exact scalar (`add.md`), and
its negation changes a sign bit, or for a complex alpha the sign bits of
both parts. An integer alpha of 0 among floating-point operands is negated
as IEEE 754 negates a zero, to -0, so the zero signs are those of
x - 0 y; among integer operands it stays 0. (PyTorch negates an integer 0
to 0 in its forward, which differs in the sign of a zero result only.) So x - alpha y and x + (-alpha) y are the same exact value, and
they are the same computation in every implementation that `add.md` models:
a subtraction is an addition of the negated operand, and IEEE 754 rounds
both alike in every rounding mode.

Everything therefore carries over from `add.md` with -alpha in place of
alpha:

- the reference output, each element the exact value rounded once, with
  the zero signs IEEE arithmetic gives x + (-alpha) y (so 0 - 0 = +0 and
  (-0) - 0 = -0), and integers that wrap unless `overflow` says otherwise;
- the tolerance under either standard, with only the difference rounded
  where alpha is 1 or -1;
- the normal answer;
- results as inputs;
- the backward: grad_x = grad and grad_y = -conj(alpha) grad, each summed
  over its operand's broadcast copies.

PyTorch's `rsub(x, y, alpha)` is y - alpha x: the same call with the
operands swapped.
