# kron: proof

`exactref.kron(A, B)` is the Kronecker product. For an m x n matrix A and a p x q matrix B it is the m p x n q
matrix with

    kron(A, B)[i p + k, j q + l] = A[i, j] B[k, l],

and for operands of more dimensions the same rule holds along each axis. Operands with different numbers of
dimensions are first brought to one number: the shorter shape is padded with leading axes of length 1, a
reshape, as `numpy.kron` and `torch.kron` do. It is one call of matmul's product with one term for each output
element: `exactref.multiply` of two views, then a view of the result.

- A with a new axis of length 1 after each of its axes (m x 1 x n x 1), and B with one before each of its axes
  (1 x p x 1 x q). They broadcast to m x p x n x q, whose element (i, k, j, l) is A[i, j] B[k, l].
- The result reshaped to m p x n q in row-major order, which puts element (i, k, j, l) at row i p + k and column
  j q + l.

It adds no rounding and no format of its own.

**The views are exact.** Each keeps every element once (`views.md`, A view of an array and A view of a result;
the reshape is `Result.reshape`).

**The call.** `multiply.md` proves the reference output (each element the exact product rounded once; integer
products wrap once), the tolerance, the named algorithms, earlier results as inputs, and the normal answer.

**The roundings.** One call, and each element is one product: one rounding in the compute format before the
output's. Where the compute format is the output's and the rounding is to nearest, that rounding is the output's
own, and for exact real operands the tolerance is 0 away from a tie (`foundations.md`, Lemma F: few terms, one
term). No sum is made.

**Special cases.** `multiply`'s, as in `outer.md`. For two vectors `kron` is `outer` with its rows laid end to
end.

## The backward

`multiply`'s for the two views (`multiply.md`, The backward), with grad reshaped to m x p x n x q first: grad_A
at (i, j) is the sum over (k, l) of grad's element times conj(B[k, l]), and grad_B at (k, l) the sum over (i, j)
of grad's element times conj(A[i, j]). Each is one matmul call, so each element is one exact sum rounded once.
The reshapes keep every element once (`views.md`, A view of a result).
