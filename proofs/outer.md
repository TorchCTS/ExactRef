# outer: proof

`exactref.outer(x, y)` of a vector x of length n and a vector y of length m is the n x m matrix of the products
x_i y_j. It is one call of matmul's product with one term for each output element: `exactref.multiply` of x as an
n x 1 column and y as a 1 x m row, which broadcast to n x m (`multiply.md`, multiply is one matmul call). It adds
no rounding and no format of its own.

- **The views** add an axis of length 1, which is a reshape (`Result.reshape` for an earlier result), and keep
  every element once (`views.md`, A view of an array and A view of a result).
- **`multiply`** proves the reference output (each element the exact product rounded once; integer products wrap
  once), the tolerance, the named algorithms, earlier results as inputs, and the normal answer (`multiply.md`).

**The roundings.** One call, and each element is one product: one rounding in the compute format before the
output's. Where the compute format is the output's and the rounding is to nearest, that rounding is the output's
own, and for exact real operands the tolerance is 0 away from a tie (`foundations.md`, Lemma F: few terms, one
term).

**Special cases.** `multiply`'s: an element is not a reduction, so an exact zero product has the exclusive or of
its factors' signs, and an infinity times a zero is NaN.

**An earlier result as x or y.** Each output element reads one element of x and one of y. An element of x is read
by the m outputs of its row, each of which holds it within its bounds, by `multiply`'s rule for results as
inputs (`matmul.md`, Results as inputs).

## The backward

`multiply`'s (`multiply.md`, The backward): grad_x at i is the sum over j of grad_ij conj(y_j), and grad_y at j
is the sum over i of grad_ij conj(x_i), the sums over the copies that broadcasting made of each operand. Each is
one matmul call, so each element is one exact sum rounded once.
