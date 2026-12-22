# all, any, count_nonzero: proof

These reductions read only the truth value of each element. This file proves that the reference is an exact bool
or integer, and that the bounds hold every correct implementation: with exact inputs, with an earlier result as
input, and under flush to zero. Write I for the set of input positions one output element reads: the whole array,
or one slice along the reduced axes. The shared rules are in `foundations.md`, Exact-value operations and Bool
results.

## The reference output

The truth value of an element x is x != 0: false for +0, -0, and the integer 0, and true for every other value,
an infinity and a NaN included (`foundations.md`, NaN operands; `logical.md`). A bool is its own truth value.

- `all` is true where every element of I is true. Over an empty I it is true.
- `any` is true where at least one element of I is true. Over an empty I it is false.
- `count_nonzero` is the number of true elements of I, an integer.

Each is decided by the elements' values with no arithmetic but counting, and a count does not depend on the order
in which it is taken. So the reference is exact.

## The tolerance

**Exact inputs.** The bounds are the reference and the tolerance is 0.

**An earlier result as input.** Each element is read as "true", "false", or "either": a float result as
`logical.md` reads it (true where its box does not hold 0, false where its box is the one point 0 with no infinity
or NaN flag, and either elsewhere), an integer result with bounds [l, h] likewise (true where 0 is not in
[l, h], false where l = h = 0, and either elsewhere), and a bool result by its bounds (`foundations.md`, Bool
results). Let m be the
number of elements of I that must be true and M the number that may be true (the true ones and the either ones).

- `count_nonzero`: the bounds are [m, M], as integer bounds.
- `all`: `low` is true where m is the size of I, and `high` is true where M is the size of I.
- `any`: `low` is true where m >= 1, and `high` is true where M >= 1.

*Proof.* Each stored array gives each element one truth value: true for the m elements that must be, false for
those that cannot be, and one of the two for the others. The count of true elements is therefore between m and M,
and every count between is reached by choosing that many of the either elements true. `all` is true exactly where
the count is the size of I, and `any` exactly where it is at least 1; both are non-decreasing in the count, so
their least and greatest values are at m and at M. []

The tolerance of `count_nonzero` is the larger of M - ref and ref - m (`foundations.md`, Lemma 3), and that of
`all` and `any` is `high - low`.

**Flush to zero.** With `flush_to_zero`, an element below R1's read threshold (`foundations.md`, Flush to zero
between formats) may be read as a zero (`foundations.md`, Exact-value operations, Flush to zero, (a)), so it is
"either". No float16 value is below that threshold under the default compute format. Without the option it is
true.

## The normal answer

`normal()` is the reference.

## Backward

Bool and integer results have no backward.
