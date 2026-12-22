# diff: proof

`exactref.diff(x)` of order n along an axis of length m is the n-th difference of neighbouring elements: order 1
is x_(i+1) - x_i, and order n is order 1 applied n times, which leaves m - n elements. This file proves that its
reference output is the exact n-th difference rounded once, and that `tolerance()` bounds every implementation
of its model, n rounded subtractions.

## The reference output

**The exact value.** Write E for the shift (E x)_i = x_(i+1). One difference is E - 1, and E commutes with 1, so
by the binomial theorem the n-th difference is

    (E - 1)**n = sum over k = 0 .. n of c_k E**k,    c_k = (-1)**(n - k) binomial(n, k),

    diff_i = c_0 x_i + c_1 x_(i+1) + ... + c_n x_(i+n).

**One product call.** Each output element is the dot product of the row (x_i, .., x_(i+n)), n + 1 `slice` views
of x, with the column of the exact integers (c_0, .., c_n). `diff` makes all of them in one call of matmul's
product. So `matmul.md`, The reference output, applies: the exact sum is formed in integers and rounded once, in
the rounding direction asked for, and no difference is rounded on the way. `matmul.md` reads operands of at most
64 bits, and every c_k is an int64 for n <= 66 (binomial(67, 33) is about 1.4e19). For n >= 67 the reference of a
real or integer x is the same exact sum c_0 x_i + .. + c_n x_(i+n), formed in exact rational arithmetic with no term
or partial sum rounded, then rounded once by the same rules (the zeros and non-finite values below); the backward's
reference likewise (The backward). A complex x past order 66 raises ValueError, in the forward and in the backward.
The views move elements and compute nothing (`views.md`, A view of an array).

- **Order 1** has the row (x_i, x_(i+1)) and the column (-1, 1): it is `subtract` of two views
  (`subtract.md`), the same call.
- **Zero.** For order 1 an exact zero has the sign IEEE 754 gives x_(i+1) - x_i, the product call's own rule for an
  element that is not a reduction (`matmul.md`, The reference output). For order n >= 2 an exact zero has the sign
  the n nested subtractions give, each by IEEE 754's rule for a difference, since that is the expression the
  operation is defined by. The product call's rule is for the expanded sum, which can give the other zero, so for n
  >= 2 the zero's sign is set after the call: from the n + 1 elements the zero reads, n rounds of differences of
  neighbours, each exact and each zero difference signed by IEEE 754's rule in the rounding direction asked for. For
  a complex x the parts' zeros keep the product call's sign for every order; `covers()` accepts either zero, as at
  any tie of zeros (`foundations.md`, Zeros of opposite sign at a tie).
- **Non-finite values.** IEEE rules on the exact terms: the column holds exact nonzero coefficients, so an
  infinite element keeps its sign or flips it with c_k's, infinities of both signs give NaN, and a NaN element
  gives NaN in every difference that reads it.
- **Integers.** The reference is the exact integer sum with the overflow rule applied once: it wraps, raises,
  or saturates where it leaves the output format, as `overflow` says (`matmul.md`, The reference output). Under
  wrap, and under wrap only, this is also what n wrapped subtractions give: wrapping is arithmetic modulo a power
  of two, which sums and differences respect.
- **Bool inputs.** The difference of two bools is their exclusive or, `logical_xor` of the two views
  (`logical.md`, The reference output), and order n applies it n times. Nothing is rounded.
- **`prepend` and `append`** are joined to x along the axis first, by `concat` (`views.md`, Joins and exact
  constants; the three have one format). The difference is then taken of the joined array.
- An axis of length m <= n gives no element.

## The model

The model is what PyTorch composes: n steps, each `subtract` of the two `slice` views of the step before, the one
that leaves out the first element less the one that leaves out the last. Each step rounds its difference once,
to nearest, in the compute format, and stores it in the output's format.

- **Order 1** is one step, and the model is `subtract`'s (`subtract.md`; `add.md`, add is one matmul call: with
  alpha 1 or -1 only the sum is rounded). Its reference is this file's, and where the compute format is the
  output's and the rounding is to nearest its one rounding is the output's own.
- **Order n >= 2** is a chain. Step j takes step j - 1's result as both of its operands' source, with its bounds
  (`foundations.md`, Results as inputs; `views.md`, A view of a result). An output element of a step reads two
  different elements of the step before, whose stored values are not tied to each other, so `subtract`'s rule
  for two operands that are earlier results is the right one: the deviation is the sum of their radii.

**Claim.** `tolerance()` is at least |output - ref| for every implementation that computes the n differences,
each as an implementation of `subtract`'s model. For integer inputs the claim is for wrap, with each step wrapped in
the output's format: wrapping is arithmetic modulo a power of two, so the chain's output on any values is their
exact n-th difference wrapped once, the reference's value on them. Under saturate or error the integer result is the
reference itself, the exact value with the rule applied once, and no chain is its model.

**Proof.** By induction on the steps, each step's bounds hold its stored output: the first by `subtract.md`, and
each later one by `subtract`'s proof for operands within their radii. So the last step's range holds the
output. Lemma 3 measures that range from this file's reference, which it does for any reference
(`foundations.md`, Lemma 3; `multiply.md`, Held scalars, states it so), and the range is widened to hold the
reference (`foundations.md`, A chain's range holds the reference): the reference is the output of a correct
implementation, one that forms the n-th difference exactly and rounds it once. []

**The roundings.** The reference has one. The model has n, one per step.

**An earlier result as x** enters the first step through its views, with its bounds at the elements read. The
reference uses its rounded values.

**Exact outputs.** Integer and bool outputs are exact. Where x, `prepend`, and `append` are arrays, the bounds are
the reference's one value and the normal answer is the reference. Where one is an earlier result, a bool output
and an integer output under wrap take their bounds and normal answer from the chain (the Claim and its proof):
`subtract` steps, each wrapped in the output's format, for integers, and for bools `logical_xor` of the two views,
whose bounds are the truth table over the earlier result's readings (`logical.md`). Under saturate or error the
integer output keeps the reference's bounds: for n <= 66 the product call's, which take the earlier result's radii
(`matmul.md`), and past order 66 the exact signed binomial sum taken over the earlier result's ranges, its least and
greatest values with the overflow rule applied once to each (monotone), which hold every output the stored values
give.

**The normal answer** is the chain with every step rounded to nearest even.

## The backward

Output i reads x_(i+k) with the coefficient c_k, so the gradient of x at position j is

    sum over the outputs i with 0 <= j - i <= n of c_(j-i) grad_i:

the same coefficients, with the pattern transposed. A position at least n from both ends of the axis has n + 1
terms, and one nearer an end has fewer. The reference is that exact sum rounded once.

**The model.** For order 1 the gradient is grad_(j-1) - grad_j, one difference, and at the two ends one term:
`subtract`'s model. PyTorch's `diff` is a composite of `narrow` and `subtract`, so for order n >= 2 autograd forms n
nested first-order backwards, each one difference of two padded gradients of the step after it. The model is that
chain of n `subtract` steps, each taking the step before as an earlier result with its bounds, measured from the
reference and joined with it, with the forward's claim and proof (Order n >= 2 above). Each step forms the
gradient at the length its forward step read: a forward step from length L leaves max(L - 1, 0), so a step whose
forward read an empty axis gives an empty gradient, and the chain ends at the joined array's length, also where n
exceeds it. Past order 66 the reference is the exact sum formed as the forward's is (The reference output), and a
complex x raises ValueError. A single matmul call over the coefficients would not do: its normal bound is not shown
to hold the nested order. With `prepend` or `append` this is the gradient of the joined array, and x's is the
`slice` of it at x's positions (`views.md`, A view of a result).
Bool and integer inputs have no gradient.
