# views: proof

`exactref.slice`, `permute_dims`, `flip`, `roll`, `diagonal`, `index_select`, `gather`, `broadcast_to`, `repeat`,
`tile`, `concat`, `stack`, `pad`, `tril`, and `triu` move the elements of arrays and of earlier results. None of
them computes anything. This file proves that a view of a result is a valid result, whose rounded values, exact
values, bounds, flags, and normal answer are its source's, moved by position, and it says what the view's
`covers()` judges by. The shared lemma is Lemma Vw (`foundations.md`, Results moved by position).

## The position maps

A view has a position map m. It sends each output position to one position of its source, or, for a join, to one
position of one of its sources or to an exact constant. The map comes from the shapes and the index arguments
alone, never from a value.

- `slice`: along each axis, output coordinate i reads start + i * step. One to one; it drops the rest.
- `permute_dims`: the output's coordinates are the source's in another order of the axes. One to one and onto.
- `flip`: along each flipped axis of length n, coordinate i reads n - 1 - i. One to one and onto.
- `roll`: along each rolled axis of length n, coordinate i reads (i - shift) mod n. One to one and onto.
- `diagonal`: output coordinate i along the new last axis reads the two chosen axes at (i, i + offset), or at
  (i - offset, i) for a negative offset. One to one; it drops the rest.
- `index_select`: along the axis, coordinate i reads index[i]. It may repeat and drop.
- `gather`: an output position reads the source position that has index's value there as its coordinate along
  the axis, and the output's own coordinates along the others. It may repeat and drop.
- `broadcast_to`: a coordinate along an axis of source length 1 reads 0, and a new leading axis is left out of the
  source position. It repeats.
- `repeat`: along the axis, each source element is followed by its own copies, so with r copies of each,
  coordinate i reads floor(i / r), and with a count per element, the element whose run of copies holds i. It
  repeats, and a count of 0 drops.
- `tile`: the whole array is laid end to end along each axis, so along an axis of source length n, coordinate i
  reads i mod n, and a new leading axis is left out of the source position. It repeats.
- `pad` with `reflect`, `replicate`, or `circular`: a position outside the source reads the source position
  mirrored at the edge without repeating it, the nearest edge position, or the position wrapped around. A position
  inside reads itself. They repeat.
- `pad` with `constant`: a position inside reads the source, and a position outside is the pad value, as The
  pad value below gives it.
- `tril` and `triu`: over the last two axes, at row i and column j, `tril` with diagonal k reads the source where
  j - i <= k and is the constant 0 elsewhere; `triu` reads it where j - i >= k and is 0 elsewhere.
- `concat`: along the axis, the sources' positions follow each other in the order given.
- `stack`: coordinate s along the new axis reads source s at the other coordinates.

`concat` and `stack` take sources of one format and raise TypeError otherwise. Bringing a source into another
format is a conversion, which can round, and not a move: a caller converts first, and the conversion's result
joins with its own bounds.

Whether an index, a shape, or an axis is legal is the caller's concern: a view carries a result's values and
tolerance through a move and checks nothing else about the move.

## A view of an array

An array's elements are exact values of its format. A move changes no value and no format, so each output element
is the source element's value, held exactly, with guarantee `exact`. Each finite part x has range [x, x] and
tolerance 0. An infinity or NaN has no finite output, so both ends and the tolerance are NaN and the only flag
is that value's own, including the sign of an infinity. These are the bounds of a single possible output
(`any_of.md` with no alternatives), independently for each part. An exact constant (the 0 of `tril`, `triu`, and of a default `pad`) is a value of
the output's format, and its element is that value. A `pad` value that is given is treated under The pad value, below.

## A view of a result

**Claim.** Let the source be an earlier result. The view's result has, at each output position i that reads
source position m(i), the source's rounded value, exact enclosure, bounds, flags, and normal answer at m(i). It
is a valid result of the moved array: every output that an implementation can produce by moving a stored source
array the source's bounds allow lies within the view's bounds, and the view's exact entry holds the moved exact
value.

**Proof.** This is Lemma Vw with the map m. The implementation under test moves stored values and computes
nothing, so its output at i is its stored source value at m(i), which the source's bounds and flags at m(i)
allow. []

What follows from the claim, element by element:

- **The reference.** `rounded` at i is the source's `rounded` at m(i), and `exact` at i is the source's entry at
  m(i). No rounding is added, so the view has as many roundings as its source.
- **The tolerance.** The source's tolerance at an element is the largest distance from its reference to its bounds
  there (`foundations.md`, Lemma 3). The view has the same reference and the same bounds at i, so `tolerance()`
  at i is the source's at m(i), under the same arguments (compute format, ulps, flush, and standard).
  `finite_range()` and `may_be()` move the same way.
- **The normal answer.** A normal implementation stores the source's normal answer and moves it: `normal()` at i
  is the source's at m(i). A source without a normal answer gives a view without one.
- **Formats.** A float, an integer, a bool (`foundations.md`, Bool results), or a complex source moves alike; a
  complex element moves with both of its parts.
- **A chain of views.** A view of a view is a view by the composed map, so the claim holds for any chain of them.

## Permutations, and views that drop or repeat

`permute_dims`, `flip`, `roll`, and `reshape` (the existing operation, `Result.reshape`, in row-major order) are one
to one and onto: every source element appears exactly once, and a source's covers() is moved back as a permutation's
is. `concat` and `stack` keep each source element once but are permutations of no one source, so they are joins
(below). Every other view may drop source elements, repeat them, add constants (`pad`), or a mix, and Lemma Vw does
not need the map to be one to one or onto (`foundations.md`, Results moved by position, Positions that repeat or
drop).

- **A dropped element** takes no part in the output. Nothing about it is carried.
- **A repeated element** gives each copy the source's bounds at that element. The bounds do not record that the
  copies hold one stored value. They stay valid, since each copy is that stored value and lies within them, and
  a later operation that reads two copies treats them as two operands within the same bounds: its bounds hold
  what an implementation gives, and can be wider than they would be with the equality kept.

## A source with its own covers()

Most results judge an output element by element, from the bounds. `solve_triangular` and `cholesky` judge by the
residual of each step, computed from the whole output (`solve_triangular.md` and `cholesky.md`, The check:
`covers()`), so their `covers()` needs every element of an output, each once.

**A permutation.** Let m be one to one and onto, with inverse m'. An output y of the view is the move of a stored
source array x' exactly when x' at q is y at m'(q). So the view's `covers()` moves y back by m', asks the
source's `covers()` about that array, and moves the verdicts by m. The answer at i is the source's own answer
about the stored element at m(i), so nothing is gained or lost.

**Any other view.** A view that drops elements cannot rebuild the stored source array: the dropped elements are
not in its output. A view that repeats elements gives more elements than the source's check takes. So its
`covers()` judges by the moved elementwise bounds: an output element is covered where it lies within the bounds
at its position or is a value the flags there allow.

*This is rigorous.* The source's elementwise bounds are its forward bound: an output of the source every element
of which its check accepts lies inside them (`solve_triangular.md` and `cholesky.md`, The tolerance;
`foundations.md`, Lemma Fb). A correct implementation's stored source array is such an output, so by Lemma Vw its
move lies within the moved bounds.

*It is wider than the source's own check.* The forward bound holds every accepted output, and also outputs the
residual check would refuse. A view that is not a permutation is as wide as the forward bound, which is the width
those two operations' docstrings give for it.

## Joins and exact constants

`concat`, `stack`, constant `pad`, `tril`, and `triu` build an output from several sources, or from one source and
an exact constant. Each output position reads one position of one source, or is the constant. An exact constant is a
value of the output's format: the 0 of `tril`, `triu`, and of a default `pad`. A pad value that is given is, in a
floating-point or complex output, not one. It is a source of its own, a conversion's result (The pad value, below),
and its positions are positions that read a source.

**Claim.** The joined result has, at each position that reads a source, that source's rounded value, exact
enclosure, bounds, flags, and normal answer at the position read, and at each constant position the constant c as
its rounded value, its exact value, and its normal answer, with the bounds [c, c] and no flags. It is a valid
result of the joined array.

**Proof.** Lemma Vw applies to each source with its own map (`foundations.md`, Results moved by position, A
join): the stored value at a position that reads a source lies within that source's bounds there. At a constant
position the implementation stores c itself, which the format holds, so [c, c] holds it and no rounding is made.
The positions of the sources and of the constants do not overlap, so each output position has exactly one of
these statements. []

- **A constant has zero tolerance.** Its bounds are one value, so its distance from its reference is 0.
- **An array among the sources** has the same single-value bounds and flags as a view of an array.
- **The constant is a value of the output's format.** The 0 of `tril`, `triu`, and of a default `pad` is one in
  every format (+0, false for a bool, and +0 in both parts of a complex value). Nothing here gives the bounds
  [c, c] to a pad value that needs rounding.
- **A source without a normal answer.** The join's normal answer is then not defined, and `normal()` raises as
  that source's does.
- **`covers()` judges by the joined bounds**, element by element. A join is not a permutation of any one source,
  so a source with its own `covers()` is judged by its forward bound here, by the argument of the section
  above.
- **One rule for joining bounds.** `Bounds.joined` places the sources' bounds and the constants' by position;
  the claim is the statement it implements.

## The pad value

`pad` with `constant` is given a number p. Into a floating-point output format O, the value at every padded
position is `convert_float_format` of p into O, and the padded positions are that operation's result, joined as
a source, not as an exact constant. `convert_float_format.md` proves all of it, with p itself, a Python number,
as the source:

- **The reference** is p rounded once into O, in the rounding mode asked for, with O's overflow rule. `exact`
  holds p itself.
- **The tolerance.** That operation's model is the value rounded in the compute format and then into O. Where
the compute format holds p, the only rounding is the final one, the reference's own, and the
  tolerance is 0. With a compute format that does not hold p the model lets the value pass through it first,
  and the bounds hold both outputs, the one rounded directly and the one rounded twice. The settings
  (`compute`, `flush_to_zero`, and the rounding mode) are that operation's.
- **The normal answer** is p rounded to nearest even in the default compute format and then into O (once, where
  that format holds p; through float32 into bfloat16, as every device measured converts).
- Where O and the compute format hold p, every one of these is p, and the tolerance is 0, unless a flush can act.
- **Flush to zero.** With `flush_to_zero`, a p below the output's threshold may be stored as a zero of its sign,
  and the bounds allow it, as `convert_float_format.md` has it (`foundations.md`, Flush to zero between formats,
  R1 and R2).
- **The kind of p.** A Python int is taken by its value, exactly, and then converted as above. PyTorch's `pad`
  reads its value as a double (`float? value`, `native_functions.yaml`), so an int p that float64 does not hold
  reaches every device as fl_64(p) (for |p| at or above 2**1024 - 2**970 Python's conversion to a double raises
  OverflowError, and PyTorch's `pad` with it). By output format:
  - float64: fl_64(p) is the reference rounded to nearest.
  - float32: the output can be outside the default and not covered (p = 2**60 + 2**36 + 1: the reference is
    2**60 + 2**37, PyTorch stores 2**60); `tolerance(compute="float64")` holds it.
  - bfloat16: the double passes through float32 too, a third rounding that no setting holds
    (p = 2**60 + 2**52 + 2**36 + 1: two ties to even give 2**60, where the reference is 2**60 + 2**53).
  - float16 and the 8-bit formats: every such p overflows, as the reference does (|p| > 2**53).
  - An integer output: nothing holds it (int64, p = 2**53 + 1: PyTorch stores 2**53).
  - A complex output: its parts as the real formats above.

  Into a complex output a real or a complex p is converted part by part, a real p with an imaginary part of +0.
- **One `compute` argument.** The view's `tolerance(compute=...)` is passed to the source's operation and to
  the pad value's conversion alike.

*Proof.* An implementation writes the pad value into an array of format O. That is a conversion of the given value
into O (a double in PyTorch's `pad`, above), directly or through a format of its own, which is
`convert_float_format`'s model, so its stored value lies within that operation's bounds. Lemma Vw then places those
bounds at every padded position, as for any source of a join. []

**What the kernels do** (PyTorch 2.15.0 on the macOS arm64 CPU and MPS and the Linux arm64 CPU and CUDA, and 2.14.1 on the Windows x86 CPU). Into bfloat16 every device measured goes through
float32. Into float16 the Mac converts directly, Windows's CPU and the Spark's CUDA go through float32, and the
Spark's CPU converts directly in `pad`. The direct conversion is the model with a compute format that holds float64;
the conversion through float32 is the model with `compute="float32"`, whose bounds hold the direct one too.

**An integer or bool output.** p must be an integer the format holds, and any other p raises ValueError, as an
operation's Python values that do not fit raise. The value is then an exact constant of the claim above.

## What a view does not have

A view has no backward of its own. A backward is called on the operation that made the source, with the gradient
moved back by the caller.
