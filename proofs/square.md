# square: proof

`exactref.square(x)` is `exactref.multiply(x, x)`: one call, with x as both operands. It adds no rounding and no
format of its own. `multiply.md` proves:

- its reference output: the exact x * x rounded once; for a complex x = a + b i the two parts a a - b b and
  a b + b a, each a two-term sum rounded once; an integer product wrapped once;
- its tolerance: `multiply.md`, multiply is one matmul call, with one term for a real x;
- its named algorithms and its normal answer.

**The roundings.** One call, so one rounding before the output's: the product's, in the compute format. Where the
compute format is the output's and the rounding is to nearest, that rounding is the output's own, and for an exact
real x the tolerance is 0 away from a tie (`foundations.md`, Lemma F: few terms, one term).

**Special cases**, each `multiply`'s with equal operands:

- an infinity of either sign gives +inf, and NaN gives NaN;
- a zero of either sign gives +0: the product's sign is the exclusive or of two equal signs;
- a real x whose square is below the output format's smallest value is rounded once, to 0 or to that value;
- with `flush_to_zero`, an x below R1's read threshold (`foundations.md`, Flush to zero between formats) may be
  read as zero, and a square below the output's threshold may be zero, as `multiply`
  has it.

## An earlier result as x

Both operands are one stored value x' within r of x. `multiply` bounds the product of two operands that each lie
within r of x, which holds every pair (x', x'), so its bounds are valid here (`matmul.md`, Results as inputs). Its
deviation for these operands, |x| r + r |x| + r r, is no larger than needed for the square alone:

    |x' x' - x x| = |2 x (x' - x) + (x' - x)**2| <= 2 |x| r + r**2,

with equality at x' = x + r for x >= 0 and at x' = x - r for x <= 0. Where the box of x holds 0, the bounds also
hold the negative products of two values of opposite signs, which no square is: they are valid and wider than the
squares need.

## The backward

The derivative of x x is 2 x, so the gradient is 2 grad conj(x). x is both operands of the product, and this is
the sum of `multiply`'s two operand gradients, grad conj(x) twice (`multiply.md`, The backward). It is one
product call whose row is [grad, grad] and whose column is [conj(x), conj(x)]: the two copies of one operand,
summed as that backward sums an operand's copies.

- **The reference** is the exact 2 grad conj(x) rounded once (`matmul.md`, The reference output). An element is
  not a reduction, so an exact zero has the sign of grad conj(x).
- **The tolerance** is that call's: two equal terms, so for an exact real x and grad the cases of
  `foundations.md`, Lemma F: few terms.
- **PyTorch's formula** is fl(grad fl(2 x)). Doubling is exact wherever 2 x does not overflow, so there
  grad (2 x) is the exact sum t_1 + t_2 and its one rounding is the lemma's case fl(t_1 + t_2): it is covered.
- **Where 2 x overflows** the tensor's format, in which PyTorch stores fl(2 x) (float16 x = 40000 gives an
  infinity, though 80000 fits float32), fl(2 x) is an infinity and the formula returns
  an infinity or NaN, while 2 grad conj(x) is finite for a small enough grad. That output is not one of the
  call's cases and is not covered: the exact value fits the format.
