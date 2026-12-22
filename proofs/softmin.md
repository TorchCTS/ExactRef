# softmin: proof

`exactref.softmin(x, axis)` is exp(-x_j) / sum(exp(-x)) over each row, the elements along `axis`. It is one
call, `softmax` of the exact negation of x, as PyTorch composes it:

    softmax(-x, axis).

It adds no rounding and no format of its own.

**The negation is exact.** -x is x with each element's sign bit changed: a value of x's format, with nothing
rounded. So the operand `softmax` takes is exact wherever x is. For an x that is an earlier result with radius
r, a stored x' lies within r of x exactly when -x' lies within r of -x, so the operand is -x with the radius r;
its normal value is the negated normal value, and a flag of one infinity becomes the other's.

**Everything is `softmax.md`'s, at -x:**

- the reference output: the exact value rounded once, in the rounding direction asked for (`softmax.md`, The
  reference output);
- the tolerance of the row program's model (`softmax.md`, The model), and the methods of `softmax_algorithm`
  (The methods);
- uncertain inputs and the normal answer (`softmax.md`, Uncertain inputs and the normal answer).

**The roundings.** `softmax`'s, and no other: the reference has one.

**Special cases**, `softmax`'s with the signs of x turned:

- an element of +inf gives +0;
- a row with a NaN or a -inf element, or whose every element is +inf, is NaN in every element;
- a row of k equal finite elements is 1 / k in every element, rounded as that fraction.

## The backward

With u = -x and P the row's softmin, the gradient of u is P_j (g_j - sum of P_i g_i), and the gradient of x is
its negation. That expression is linear in g, so

    grad_x = P_j ((-g_j) - sum of P_i (-g_i)):

`softmax`'s backward at -x with the gradient -g, one call (`softmax.md`, The backward). Negating g is exact, as
negating x is.

- **The reference** is that call's: the exact gradient of x rounded once, in the rounding direction asked for.
  No negation follows the rounding.
- **The model** is that call's, and it is the model of PyTorch's own composition, `softmax`'s backward with g
  and then a negation. Rounding to nearest is symmetric about zero, so each step of `softmax`'s model on -g is
  the negation of the same step on g: the products (-g_i) o_i, their sum in the same order, the difference, and
  the last product. The two give the same output, up to the sign of a zero (where g_j equals the row's dot product
  PyTorch gives -0 and the model on -g +0), and either zero is accepted.
- **The tolerance and the normal answer** are that call's.
