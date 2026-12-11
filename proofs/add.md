# add: proof

`exactref.add(x, y, alpha=a)` computes x + a * y elementwise with
broadcasting. This file proves that its reference output is the exact value
rounded once and that `tolerance()` bounds every correct implementation.

## add is one matmul call

Broadcast x and y to the output shape. Each output element is the dot product
of the row [x, y] with the column [1, a] (k = 2): the terms are x * 1 and
y * a. `add` makes all of them in one call of matmul's product. So
`matmul.md`, with the shared lemmas of `foundations.md`, applies: the exact
output and the reference output (x + a y, exactly, rounded once; its
elements are not reductions, so an exact zero takes the sign IEEE arithmetic
gives x + a y), the normal
answer (Lemma E: fl(fl(x * 1) + fl(a * y)) in the compute format, then
rounded to the output, x * 1 exact where the compute format holds x's
format; with a = 1 or -1, fl(x + a y), no term rounded on its own), results
as inputs (the deviation r_x + |a| r_y) and the tolerance:

- the model rounds a * y to the compute format, or merges it with a fused
  multiply-add, and rounds the sum once: Lemmas S and A with two terms (x * 1
  is rounded too where the compute format does not hold x's format, as
  matmul's model rounds every product);
- with a = 1 or -1 and a compute format that holds the array operands'
  format (the default compute format always does), neither term is rounded
  on its own: x and a y are exact values and only their sum is rounded, so
  the tighter bound of Lemma U (`foundations.md`) applies, its additions
  with the absolute part a where the compute format does not hold the format
  x and y are read in (a scalar operand or an earlier result of shape ()
  wider than it, taken by value); a compute format narrower than the arrays'
  rounds both terms, as matmul's model rounds every product it does not
  hold;
- where the compute format is the output's and `rounding` is to nearest, the
  sum's rounding is the output's own, and both bounds are taken before it
  (`matmul.md`, The tolerance; `foundations.md`, Lemma 3, The root's
  rounding);
- an element with exact inputs where no flush can act (`foundations.md`,
  Lemma F, With flushing) has at most two nonzero terms per part when a is
  real, so Lemma F (`foundations.md`) gives each part's
  exact worst case (with a complex a, each part that has at most two); with a = 1
  or -1 the cases are x + a y rounded once to the compute format or not at
  all, then rounded to the output.

An implementation that rounds a scalar operand to the compute format first
is `add_held_scalar("compute")` (Held scalars below).

`a` is held exactly in a format that represents it, and operands of
different formats are promoted to one that holds both values exactly, so
neither changes the exact value. With flush to zero, an implementation may
read a promoted operand's value as zero where it is below its own format's
threshold (`foundations.md`, Flush to zero between formats, Promoted
operands): the model takes it as an input with that radius. A scalar operand (as in `multiply.md`: a
Python scalar, or an array of shape () of any format beside an operand with
dimensions) is taken by its value and held exactly in the narrowest format
that represents it; where the arrays' format does not, x and y are read in
one that holds both, and an integer scalar that no standard format holds with
them joins its coefficient (the term 1 times a s, exactly). Beside a
floating-point operand s (a scalar, or an array of shape ()) an integer array
gives a floating-point format, as PyTorch gives (`multiply.md`): s joins its
coefficient the same way, so the terms stay the integers, read as
`foundations.md`'s Integers read in a floating-point format says. The fold
changes no term's value and so no bound: a s times 1 is the term a s. It
keeps s's read: with flush, an s with 0 < |s| < max(t(A), 2**emin of C), A
its format (a Python scalar has none, so only C's), may be read as a zero
of its sign (R1), which moves the term a s by its magnitude, so the folded
coefficient takes the radius |a s| there (Results as inputs), and the
normal answer reads it as a zero of its sign. Where
the coefficients would not fit one format of at most 64 bits, or s is an
earlier result, integers of at most 2**53 in magnitude are held in float64
instead, exactly and with the same radius, and s stays a term; int64 and
uint64 arrays then raise TypeError. An integer scalar s that no binary format
of at most 64 bits holds (`multiply.md`) is read as an integer array is; no
format of at most 64 bits holds it with the array's values v, so each product
pairs an integer factor with a floating-point one: the integers s and c (c
the array's coefficient: 1 for x, a for y, which must then be an integer,
TypeError otherwise) against the scalar's coefficient and v. Where int64
does not hold s and c together, each negative one's sign moves to its
floating-point factor (s's onto its coefficient, c's onto v), exactly, so
uint64 holds them; a c of magnitude past 2**64 - 1 raises OverflowError.
The products are the terms themselves, so no bound changes.

Beside complex operands such an s, and an integer array of shape () beside
complex ones of shape () (its value s), is s + 0i (`multiply.md`, Wide
integer scalars beside complex operands), and each output part is a real product of
the same kind, integers against floating-point values, whose terms are the
part's terms by the coefficient rule (below). As x, with an integer a and
the array y: the real part is s 1 + y_re a, and the imaginary part is
s z + y_im a with z a zero of s's sign, so that s z is x_im 1 = +0 (with
a = 0, whose zero parts add terms too, y_im (-0) joins the real part and
y_re (+0) the imaginary one; where int64 does not hold s and a together,
a negative a's sign moves onto y and a negative s's onto its constants, as
above: -s times -1 in the real part and times +0 in the imaginary one, still
+0). An integer array of shape () as x with any other a is
read as beside a floating-point operand: where y is not an earlier result
and a's products with y's parts (a_re y_re and (-a_im) y_im in the real
part, a_re y_im and a_im y_re in the imaginary one, each present unless that
part of the nonzero a is zero) fit one format of at most 64 bits with 1, they
join the column, exactly, each beside 1 in the row: the real part is s 1
plus its products times 1, the imaginary part s z plus its products times 1.
Each product times 1 is that term of a y, so the terms and the bounds are
those of the complex sum's part; each product keeps the read of y's part in
it as the fold above keeps s's, with that part's threshold. Else integers of at most 2**53 in magnitude
are held in float64, exactly and with the same radius, as the real part of a
complex value whose imaginary part is +0, and x + a y is the complex sum of
two complex terms; int64 and uint64 arrays then raise TypeError. As y,
with any a and the array x: the part's terms of a y are s a_re and
(+0)(-a_im) in the real part and s a_im and (+0) a_re in the imaginary
one, each present unless that part of a nonzero a is zero. They
add exactly to a value S, in the rounding mode's rule for the sign of a
zero sum: s times a part of a (the other term a zero), or a zero, an
infinity, or NaN. The column holds t = S / s, so the one term s t is S
exactly. Zeros add the same in any grouping, in a fixed rounding mode, so
x_p 1 + s t has the part's value, sign of zero, and special values, and in
the model the term s t is the value the part's a y terms round to (the
zero terms round to themselves), so the bounds are those of the complex
sum's part.

An integer array beside a complex scalar c (a Python scalar, or an array of
shape ()) gives c's complex format, else complex64, as PyTorch gives, and
each element n is n + 0i, read as `foundations.md`'s Integers read in a
floating-point format says with F the parts' format. Each output part is
again a real product of integers (the row, per element) and floating-point
values (the column), with the part's terms by the coefficient rule. As y:
c_p 1, then n a_re and 0 (-a_im) in the real part and 0 a_re and n a_im in
the imaginary one, each present unless that part of a nonzero a is zero; 0
times a value is a zero of that value's sign, or NaN where it is not finite,
as (+0) times it is, so every term has its value, sign of zero, and special
value, and zeros add the same in any grouping. As x: n 1 in the real part
and 0 1 = x_im 1 = +0 in the imaginary one, then a y's terms, each a part of
a times a part of c. A part of a that is an integer one integer format holds
with the array's values joins the row, its magnitude beside the part of c,
negated where that part of a is negative (-0 included), so the product is
the term exactly; any other joins the column folded with c's part, exactly,
beside 1, where c is not an earlier result and the folds fit one format of
at most 64 bits with 1, keeping c's part's read threshold as the fold
above does. Else integers of at most 2**53 in magnitude are held in
float64, exactly and with the same radius, as above, and int64 and uint64
arrays raise TypeError. The backward gives integer arrays no gradient, and
raises (TypeError) as it does beside floating-point operands. Integer sums
wrap once. A complex a makes
each part a sum of up to three nonzero terms, bounded by Lemmas S and A. The
column [1, a] holds exact
coefficients, so for complex values a zero part of a nonzero coefficient
adds no term to the special values (`matmul.md`, The reference output): each
part of x + a y follows IEEE rules on its own, as PyTorch's add does, and
a = 0 multiplies an infinity into NaN, as PyTorch's does.

An implementation that stores a * y in a narrower format before the addition
(PyTorch's CPU kernel does in bfloat16, and in float16 for the elements its
vectorized loop leaves over: the last n mod 2V of each contiguous run of n
elements, V the vector's lanes (8 on Arm, 16 with AVX2, 32 with AVX-512), in
each thread's share, and every element where an operand is
strided along the loop's inner dimension) makes a rounding the model does
not have; it is the chain add(x, multiply(y, a,
dtype=...)), whose bound comes from results as inputs.

## Held scalars

`add_held_scalar(held)` describes an implementation that first rounds each
scalar operand and a to nearest even to a format H, or to each format of a
sequence in turn, as `multiply.md` (Held scalars) describes, then computes
x + fl_H(a) y as the model above does, with each scalar's held value in its
place: Lemma U where fl_H(a) is 1 or -1, Lemma F's cases, or Lemmas S and
A. The held values are known exactly, so the interval before the final
rounding comes from them, and the bounds are measured from add's reference
with the scalars and a as given, by Lemma 3, as in `multiply.md`; `normal()`
is the normal answer at the held values. An implementation that also stores
fl_H(a) y in a narrower format first (as PyTorch's bfloat16 kernel does) is
the chain above with a so rounded.

## The backward

grad_x is grad summed over x's broadcast copies, and grad_y is conj(a) * grad
summed over y's. Each is one matmul call whose rows are the copies and whose
column holds 1 or conj(a), so each element is one exact sum rounded once and
its tolerance is matmul's (`foundations.md`'s Lemma U with a column of ones or
of -1). An element
with one copy, of an operand with the output's number of dimensions, is a
single product, not a reduction, so an exact zero takes that product's IEEE
sign. Any other element keeps the sum rule (`matmul.md`, The reference output):
PyTorch sums it, including over the dimensions broadcasting adds in front,
even of size 1.
