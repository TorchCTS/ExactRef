# bitwise_and, bitwise_or, bitwise_xor, bitwise_invert, population_count: proof

These operations act on the bits of integers. This file proves that each reference is an exact integer of the
output format, so that the tolerance is 0. Every statement is about one output element after broadcasting. An
integer format has w bits; a signed one holds [-2**(w - 1), 2**(w - 1) - 1] in two's complement, and an unsigned
one holds [0, 2**w - 1]. Operands of different integer formats are promoted to one that holds both values, which
changes no value.

## The reference output

Write an integer n in two's complement with its sign extended without end: bit t of n is floor(n / 2**t) mod 2,
so every bit from position w - 1 up equals the sign bit for a value of a signed w-bit format, and every bit from
position w up is 0 for a value of an unsigned one.

- `bitwise_and`, `bitwise_or`, and `bitwise_xor` apply the and, the or, and the exclusive or to each pair of bits.
- `bitwise_invert(x)` flips every bit of x's w bits: -x - 1 for a signed format, and 2**w - 1 - x for an unsigned
  one.
- `population_count(x)` is the number of 1 bits among the w bits of x's two's-complement encoding.
- For bool operands the three binary operations are `logical_and`, `logical_or`, and `logical_xor`, and
  `bitwise_invert` is `logical_not` (`logical.md`).

**Lemma Bw (the result stays in the format).** For x and y of one integer format, each of the four bitwise
operations gives a value of that format.

*Proof.* Signed: every bit of x from position w - 1 up equals x's sign bit, and the same for y. The operation
acts on each position alone, so every bit of the result from position w - 1 up equals the operation on the two
sign bits: the result is a sign-extended w-bit value. Unsigned: every bit of x and y from position w up is 0, and
the and, the or, and the exclusive or of two 0 bits is 0, so the result is in [0, 2**w - 1]. The inversion is
defined on the w bits, and -x - 1 maps [-2**(w - 1), 2**(w - 1) - 1] onto itself, as 2**w - 1 - x maps
[0, 2**w - 1] onto itself. []

So no result leaves the format, and the wrap, error, and saturate rules never act on these four operations.
`population_count` is an integer from 0 to w.

## The tolerance

Integer arithmetic is exact and the operands are exact integers, so the bounds are the reference alone, the
tolerance is 0, and `covers()` accepts only the reference. A bool operand that is an earlier result and may be
either is read as `logical.md` reads it, and the bounds are the range of the truth table over its readings. An
integer operand that is an earlier result whose bounds differ gives the output format's full range (0 to w for
`population_count`), which holds every output by Lemma Bw; that bound is valid and wider than the image. Flush
to zero does not apply: an integer has no subnormal value (`foundations.md`, Flush to zero between formats).

## The normal answer

`normal()` is the reference.

## Backward

Integer and bool results have no backward.
