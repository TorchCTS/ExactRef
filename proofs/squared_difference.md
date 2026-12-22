# squared_difference: proof

`exactref.squared_difference(x, y)` is (x - y)**2 elementwise with broadcasting. This file proves that its
reference output is that exact value rounded once, and that `tolerance()` bounds every implementation of its
model, a rounded difference and then a rounded product.

The operands are real. A complex operand raises TypeError: frameworks disagree there between the plain square
and the squared modulus.

## The reference output

For finite x and y,

    (x - y)**2 = x x + (-x) y + (-y) x + y y.

Each output element is the dot product of the row (x, -x, -y, y) with the column (x, y, x, y). Negating changes
a sign bit and no value, so the row and the column hold the operands' values exactly, and `squared_difference`
makes every element in one call of matmul's product. `matmul.md`, The reference output, applies: the exact sum is
formed in integers and rounded once, in the rounding direction asked for. The difference is not rounded on the
way.

- **Zero.** x = y gives +0 in every rounding mode: a square is not negative, and IEEE 754 gives d d, a product
  of two equal signs, the sign +. The product call's rule for an exact zero would give -0 when rounding toward
  -inf, so the zero's sign is set after the call.
- **Non-finite values.** The four terms are not the formula's where an operand is not finite (for x = inf and
  y = 0 the term (-x) y is NaN and the square is +inf). There the reference is the formula by IEEE rules on
  exact values: d = x - y, then d d. So an infinite difference gives +inf, and inf - inf or a NaN operand gives
  NaN.
- **Integers.** The reference is the exact integer (x - y)**2 with the overflow rule applied once: it wraps,
  raises, or saturates where it leaves the output format, as `overflow` says (`matmul.md`, The reference
  output). The difference is not wrapped first; under wrap, and under wrap only, wrapping it first in the output
  format gives the same value ((d mod 2**w)**2 = d**2 mod 2**w for the output's w bits; wrapping it in a narrower
  operand format does not).

## The model

    d = subtract(x, y),    multiply(d, d).

Each step is an operation of this library with its own proof (`subtract.md`, `multiply.md`), and the second
takes the first's result as both of its operands, with its bounds (`foundations.md`, Results as inputs).

**The roundings.** The reference has one. The model has two:

- the difference, rounded once (`subtract.md`: only the difference is rounded);
- the product of the stored difference with itself, rounded once (`square.md`).

**Claim.** `tolerance()` is at least |output - ref| for every implementation that computes the two steps, each
as an implementation of its step's model. For integer inputs the claim is for wrap, the integer chain taking the
difference in the output format: there both steps are exact and the chain's output is the reference. Under
saturate or error no chain is the model: integer inputs that are not earlier results have the reference as their
bounds, and with an earlier result the bounds are taken over the operands' ranges, d = x - y over the box, its
square's range (the least |d| squared to the largest), and the overflow rule applied once to each end, which holds
every output the stored values give (the rule is monotone). Under wrap an integer earlier result's stored values
lie in its bounds, which the chain carries (`foundations.md`, Results as inputs), so the chain's bounds, widened
to hold the reference, hold every output the stored values give.

**Proof.** With r the tolerance of the difference, every implementation of `subtract`'s model stores a
difference within r of the chain's d, and every implementation of `multiply`'s model on such a value lies within
`multiply`'s bounds for it (`matmul.md`, Results as inputs; `square.md`, An earlier result as x, for one stored
value in both places). So the second step's range holds the output. Lemma 3 measures that range from this
file's reference, which it does for any reference (`foundations.md`, Lemma 3), and the range is widened to hold
the reference (`foundations.md`, A chain's range holds the reference): it is the output of a correct
implementation, one that forms the square exactly and rounds it once. []

**An earlier result as x or y** enters `subtract` with its radius, and the chain carries it. The reference uses
the rounded values.

**The normal answer** is the chain with every step rounded to nearest even: `multiply`'s normal answer on the
difference's.

## The backward

The derivative in x is 2 (x - y) and in y its negation, so with the output gradient g

    grad_x = 2 g (x - y),    grad_y = -grad_x,

each summed over the copies broadcasting made of its operand.

**The reference** is that exact value rounded once. For finite operands and a finite g it is one product call, with
the row (g, g, -g, -g) and the column (x, x, y, y) for each copy, and the row negated for grad_y, as `square.md`'s
backward doubles by two equal terms (`matmul.md`, The reference output). With an operand or a g that is not finite
it is the formula g (2 d), d = x - y, by IEEE rules on exact values, as the forward's is: g = inf with x = 3 and y =
1 is +inf. An exact zero gradient is +0, and the other zero is accepted where the chain gives it, for grad_x and for
grad_y alike (x = y: the chain gives grad_x g's sign and grad_y the other one).

**The model** is the chain on the forward's stored difference d, the result of `subtract(x, y)` with its bounds:

    t = multiply(d, 2),    grad_x = multiply(g, t),    grad_y = its negation,

and where copies were made, `sum` over them. It is fl(g fl(2 d)).

- Doubling is exact: 2 d is a value of d's format unless it is past the largest value, so the first product's
  rounding changes nothing and adds no tolerance of its own. With r the radius of d, t has the radius 2 r
  (`matmul.md`, Results as inputs: the deviation is r times 2). Past the largest value it follows the overflow rule
  (an infinity, M, or NaN), which `multiply`'s bounds hold.
- The second product is rounded once (`multiply.md`), with t as an earlier result.
- So where 2 d overflows, this backward's bounds flag the infinity or NaN the formula then returns, or, where t is
  M, hold fl(g M) in the chain's finite range.
  `square.md`'s backward does not cover that output. The two differ in their models: `square`'s is the one
  product call of two equal terms, which never forms 2 x, and this one is the chain that forms 2 d as a step
  of its own.
- The negation changes a sign bit, and `sum` takes the products as earlier results (`sum.md`).

**Claim.** The backward's tolerance is at least |output - ref| for every implementation that computes these
steps on a stored difference of an implementation of `subtract`'s model, each step within its own model.

**Proof.** The stored difference d' lies within r of d (`subtract.md`). Its double lies within 2 r of 2 d and is
computed exactly below the overflow threshold (past it, by the overflow rule), so it is a value `multiply`'s bounds
for t allow. Every implementation of `multiply`'s model on g and such a value lies within `multiply`'s bounds for
the second product (`matmul.md`, Results as inputs), and the sum over copies within `sum`'s. So the chain's range
holds the output. Lemma 3 measures it from the backward's reference (`foundations.md`, Lemma 3), and the range is
widened to hold that reference (`foundations.md`, A chain's range holds the reference). []

## Held scalars

`squared_difference_held_scalar(H)` is the held pair of `foundations.md` (A scalar parameter, Held pairs): its scalar
operand s, a Python float or a floating-point array of shape () beside a floating-point array with dimensions, is read
as s' = fl_H(s), and the model above runs on x and s'. Its bounds are measured from the reference at s by Lemma 3, so
the tolerance holds the scalar's rounding. An array s's gradient is the backward at (x, s'), in s's format, with its
copy sums. PyTorch 2.15.0's CPU casts an operand of shape () to a float16 or bfloat16 array's format first, in either
place: H = the operands' format covers its forward and gradients at 4096 elements and 0.3 as a float64 or float32
operand. Where H is the operands' format, a float64 operand reaches a bfloat16 array's format through float32 on every
platform (How a number reaches a 16-bit type, path (2)), H = (float32, the operands' format), and reaches float16 so on
Linux and Windows; at s = 1 + 2**-8 + 2**-30, where the two readings differ, that reading covers the same outputs
over 5 seeds.
