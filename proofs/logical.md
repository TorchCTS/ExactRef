# logical_and, logical_or, logical_not, logical_xor, where: proof

The four logical operations combine the truth values of their operands, and `where` selects between two operands
by a bool. This file proves that each reference is exact, and that the bounds hold every correct implementation:
with exact inputs, with an earlier result as input, and under flush to zero. Every statement is about one output
element after broadcasting. An earlier result's element is a box [a, b] (`foundations.md`, Results as inputs).
The shared rules are in `foundations.md`, Exact-value operations and Bool results.

## The reference output

**The truth value** of an element x is x != 0: false for +0 and -0, and true for every other value, an infinity
and a NaN included (`foundations.md`, NaN operands). A bool is its own truth value, and an integer is true where
it is not 0.

- `logical_and(x, y)` is true where both truth values are;
- `logical_or(x, y)` is true where at least one is;
- `logical_xor(x, y)` is true where exactly one is;
- `logical_not(x)` is true where x's truth value is false.

Each returns a bool, decided by the operands' values with no arithmetic.

**`where(c, x, y)`** is x where the bool c is true and y where it is false. Operands x and y of different formats
are promoted to one that holds both values exactly, as in `multiply.md`, and an integer operand beside a
floating-point one is read as `foundations.md`, Integers read in a floating-point format, reads it; where that
integer is chosen and the float format does not hold it, the reference is the integer rounded once. A scalar branch
is `convert_float_format` of the given number into the output format, with that operation's reference, model, and
settings (`foundations.md`, A scalar parameter, A scalar that is the result). An integer or bool scalar branch
beside an integer array is that integer exactly, in the array's format, and must be a value that format holds: one
that does not fit raises ValueError. PyTorch 2.15.0's CPU wraps -1 beside a uint8 array to 255 and raises for 300;
the wrapped output is not covered. An integer scalar branch beside a bool array gives int64, with the bool array
read as 0 and 1, as two scalar branches of an integer and a bool do. A bool scalar branch beside a bool array gives
bool. A float scalar branch beside a bool or integer array gives float32, the array read as its values, and a scalar
branch beside a float array takes that array's format. With two scalar branches the output is int64 for two integers
and for one bool beside one integer, bool for two bools, and float32 only when one of them is a float. The chosen
element is copied: a zero keeps its sign, an infinity stays one, and a NaN stays NaN, in the chosen operand only. A
NaN in the operand that is not chosen does not reach the output. A complex operand is copied part by part. For array
operands of one format the reference is the chosen value as it is, with nothing rounded.

## The tolerance

**Exact inputs.** For array operands of one format nothing rounds, so the tolerance is 0 (mixed integer and float
operands are read as above). A scalar branch of `where` has
`convert_float_format.md`'s tolerance for its value.

**An array of shape () beside one with dimensions** is converted into the promoted format, as PyTorch converts a
0-d tensor, by `comparison.md`'s rule: an integer one of another integer format with wrap (int16 256 beside int8
arrays is 0, false), and a floating-point one of a format F does not hold only selects, the reference taking its value
and the bounds also its reading in F (float32 1e-8 beside float16 arrays is true by the reference and 0, false, as
read), an earlier result there its box joined with its ends' readings. The truth table's range below then holds
both.

**An earlier result as input.** A float operand of a logical operation that is an earlier result has the truth
value:

- "true" where its box does not hold 0;
- "false" where its box is the one point 0 and its flags allow no infinity and no NaN;
- "either" elsewhere.

*Proof.* A stored value is a point of the box or a value the flags allow. Every nonzero point, every infinity,
and every NaN is true, and 0 is false. []

A bool result is read as "false", "true", or "either" by its bounds (`foundations.md`, Bool results). An integer
result with the bounds [l, h] is "true" where 0 is not in [l, h], "false" where l = h = 0, and "either" elsewhere,
by the same argument. The output's
bounds are the range of the operation's truth table over the operands' readings:

- `logical_and`: `low` is the and of the operands' `low`, and `high` the and of their `high`;
- `logical_or`: `low` is the or of the operands' `low`, and `high` the or of their `high`;
- `logical_not`: `low` is the negation of the operand's `high`, and `high` the negation of its `low`;
- `logical_xor`: the xor of the two readings where both are definite, and either where one of them is either.

*Proof.* and and or are non-decreasing in each truth value (false < true), so their least and greatest values are
at the operands' least and greatest readings. not reverses the order. Changing one operand of xor changes its
value, so an operand that may be either makes both outputs possible. []

**`where` on results.** Where c is definite, the output is the stored value of the chosen operand, so its bounds,
flags, and tolerance are that operand's at the element (the argument of `foundations.md`, Lemma Vw, for one
position). Where c may be either, the output is the stored value of one of the two operands, so the bounds run
from the smaller of the two lower bounds to the larger of the two upper bounds, and the flags are both operands'.
The reference is the chosen value at the condition's reference, and the tolerance is measured from it by Lemma 3.

**Flush to zero.** With `flush_to_zero`, an operand of a logical operation below R1's read threshold
(`foundations.md`, Flush to zero between formats) may be read as a zero (`foundations.md`, Exact-value operations,
Flush to zero, (a)), so its truth value is "either". A value below R2's threshold that `where` copies may be
stored as a zero of its sign ((b)), and the bounds hold it. No float16 value is below the read threshold under the
default compute format, so nothing flushes there. Without the option neither is in the bounds.

## The normal answer

`normal()` is the reference. For `where` on results it is the chosen operand's normal answer at the element.

## Backward

A broadcast operand's gradient is summed over its copies (`foundations.md`, Gradients of exact-value
operations), with `sum.md`'s model; each statement below is per copy.

The logical operations return bools and have no backward. `where` selects: x receives `grad` where c is true and
+0 where it is false, y the reverse, and c receives none. A masked element is +0 whatever `grad` is. Where c may
be either, each operand's gradient has the bounds that hold 0 and `grad` (`foundations.md`, Gradients of
exact-value operations, An uncertain input). The gradient does not read x or y, so a stored infinity or NaN that
their flags allow changes nothing.
