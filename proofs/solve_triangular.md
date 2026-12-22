# solve_triangular: proof

`exactref.solve_triangular(A, B, *, upper, left=True, unitriangular=False)`
solves `A X = B` (left) or `X A = B` (right) for triangular A. This file
proves that its reference output is the exact solution rounded once, that
`covers()` accepts every correct implementation's output, that `tolerance()`
bounds every such output, and the same for the backward and for the named
algorithm `substitution`.

A is read only in its triangle (upper or lower), and with `unitriangular` its
diagonal is taken as ones; the other entries are not read, as PyTorch reads
none of them. The right form is the left form of the transposes
(`X A = B` is `A^T X^T = B^T`, with `upper` exchanged), and an upper system
is a lower one with rows and columns reversed. Everything below is written for
a lower, left system `T x = b`, one column of B at a time; T is n x n and C
and O are the compute and output formats.

## The reference output

**Finite inputs, nonzero diagonal.** Every entry of T and b is a dyadic
rational, so x = T^-1 b is rational, and each x_i is

    x_i = (b_i - sum_{j<i} t_ij x_j) / t_ii.

Its rounding to O is decided in three stages, each a proof on its own:

1. An approximate solution x~ (substitution at 212 bits), its exact
   residual r = b - T x~, and the comparison
   bound: |x - x~| = |T^-1 r| <= <T>^-1 |r|, where <T> keeps T's diagonal
   magnitudes and negates the magnitudes below it, since |T^-1| <= <T>^-1 for
   a triangular T (Higham, Accuracy and Stability of Numerical Algorithms,
   2nd ed., Theorem 8.12). One
   upward-rounded substitution (n^2 per column) gives the bound; an element
   whose interval x~_i +- bound_i lies in one rounding cell of O, and holds
   no value of 128 bits or fewer, is decided (a value of 128 bits could be the
   exact one, which the entry's midpoint must then hold exactly; so x~ carries
   more than 128 bits). For complex values |x| = |re| + |im|, the diagonal's
   magnitude is bounded below by max(|re|, |im|), and each step's bound takes
   a factor 1.41504 >= sqrt 2.
2. For a matrix with two or more columns still open: an enclosed inverse
   Z >= |T^-1| (an approximate inverse W on `matrices.c`'s interval matrices
   and Z = |W| + v / (1 - q) from the enclosed E = I - T W, n^3 once) gives
   |x - x~| <= Z |r| per column, decided as in stage 1.
3. Exact rational substitution (`rational.c`): x_i as a fraction, rounded
   by integers. This always ends: the result is rational (G1).

**Signed zeros.** An exact zero takes the sign IEEE 754 arithmetic gives
its step on exact values, in index order of the substitution and the
reference's rounding mode: x_i = (b_i - t_i0 x_0 - ... - t_i,i-1 x_i-1) / t_ii
with every product a term, zero products included. A complex step's terms
per part are its four real products in the normal answer's order
(Re -= t_re x_re, Re += t_im x_im, Im -= t_re x_im, Im -= t_im x_re), and a
complex quotient's signs are those of divide's Smith's method on exact values
(`divide.md`, A complex quotient). A zero over a finite or infinite t_ii, and
a finite value over an infinite one, is a zero of the quotient's sign.
Structural zeros (`foundations.md`, Exact zeros by structure) are exact
zeros by the same rule.

*Lemma Zs (an exact zero sum's sign).* Let s = u_0 + u_1 + ... + u_m be
summed in IEEE 754 arithmetic on exact values, in any order, with exact value
0. If some u_k is nonzero, s is +0 (-0 rounding toward -inf). Otherwise s is
-0 exactly when every u_k is -0 (toward -inf: when some u_k is). *Proof:*
by induction over the summation's tree (a sum in index order is one). IEEE
754 (6.3) gives an exact sum of two nonzero values that cancel as +0 (-0
toward -inf), and a sum of two zeros as -0 exactly when both are -0 (toward
-inf: when either is). The last addition joins x and y with x + y = 0, and a
zero plus a nonzero value is not zero, so either both are nonzero, and the
sum cancels to the rounding's sign, or both are zeros, each the sum of its
own terms. By induction, a part with a nonzero term is then the rounding's
zero, which the sum of two zeros keeps (+0 joined to either zero is +0
except toward -inf, where -0 joined to either is -0); with zero terms only
in both parts, the rule over all terms follows from the rule over each
part's. [] So the sign depends only on which terms are zero and on the
zero terms' signs; the reference keeps both per part as the exact
substitution adds each term.

**Non-finite inputs and a zero diagonal.** IEEE 754 rules on exact values,
in index order of the substitution, as PyTorch's math does: an infinity or a
NaN in b or in a read entry of T passes through the products and the
quotients as IEEE arithmetic would (inf - inf and 0 * inf are NaN). A zero
on a diagonal that is not unit has no solution: that row and every later row
of the column are NaN in `rounded`, and their exact entries are NaN.

## The check: `covers()`

Each element x'_i of an implementation's output is one step of the
recurrence (`foundations.md`, Recurrences checked by their steps): start
value b_i, products t_ij x'_j for j < i, and a quotient by t_ii (a unit step
with `unitriangular`). Its residual is t_ii x'_i - (b_i - sum t_ij x'_j),
computed exactly from the inputs and the output. `covers()` is true for a
finite element whose residual is within Lemma Rc's bound under the standard
(Lemma S with Lemma L for `"normal"`, Lemma A for `"any_order"`), with the
quotient's part for a division or a rounded reciprocal, complex quotients by
Lemma Rq with its part below the normal range (the largest of Smith's
method, the rounded reciprocal's product, and the textbook formula; a divisor
below the textbook formula's cutoff leaves the element to the forward bound),
the flush terms with `flush_to_zero`, and the terms for inputs
given as results and for a wider compute format. A non-finite element, or
one whose step reads a non-finite element or input, is judged by the forward
bound's range and flags.

An earlier result can allow an infinity or NaN even with a finite midpoint
and radius zero. The finite residual estimate does not apply to that choice.
For example, 1 divided by an infinite diagonal is zero. In both the residual
check and the forward bound the input part then carries infinite radius.
The step falls back to the forward bound, which allows every value from that
row on in substitution order for the affected right-hand side. A coefficient
is common to all right-hand sides. Unread entries, including a unit diagonal,
contribute nothing. This also applies to the adjoint solve in the backward.

**Every correct implementation is covered.** An implementation computes
each x'_i by summing b_i and the products of its own earlier outputs in some
order (blocked, with partial sums stored in C, with or without fused
multiply-adds) and then dividing or multiplying by a rounded reciprocal.
That is a step in Lemma Rc's sense for every i, so its residual obeys the
lemma's bound under any order, and under the normal standard where its sums
are normal. []

## The tolerance

`tolerance()`, `finite_range()`, and `may_be()` come from Lemma Fb: with
R the vector of the steps' bounds (complex rows with Lemma Rq's part below the
normal range, |s'| <= 2 (|b_i| + sum |t_ij| (|x_j| + e_j)) and
|y| <= |x_i| + e_i; a row whose divisor is below the textbook formula's cutoff,
or whose divisor's range |t_ii| -+ rho_ii holds 0, and every row after it,
unbounded; with T an earlier result, G takes its radii's terms of the residual,
rho_ij |x'_j| for each product and rho_ii |x'_i| for the divisor, besides the
radii in the masses), Z >= |T^-1| (from an approximate inverse at
one limb on interval matrices, or two, else <T>^-1 by Higham's Theorem 8.12;
the reference's stage-2 Z where it computed one), only its lower triangle used, and
e = (I - M)^-1 Z (r0 + G |x|), an output every element of which is covered
lies within e of x, and the tolerance is e widened by the final rounding to O
(Lemma 3). Where no v > 0 with M v < v is found, the bound is infinite. So an
output every element of which `covers()` accepts lies inside `finite_range()`;
a single accepted element need not, as an element computed correctly from a
wrong earlier element is accepted.

## The normal answer

Index order from b_i, each product rounded to C and then added, the sum
divided by t_ii (complex: divide's Smith's method), each step rounded to
nearest even in C, then the output rounded to O. A complex step takes the
four real products in turn, each rounded and then added: Re -= t_re x_re,
Re += t_im x_im, Im -= t_re x_im, Im -= t_im x_re.

## The backward

With the output gradient G (X's shape), PyTorch computes
grad_B = A^-H G by a triangular solve, then grad_A = -(grad_B X^H) (left) or
-(X^H grad_B) (right), projected on A's triangle (strictly below or above the
diagonal with `unitriangular`), from the forward output X it saved.

**Reference.** grad_B is the exact solution of A^H grad_B = G (rational, by the
forward's exact substitution on A^H, its rows reversed), and grad_A =
-tril(grad_B X^H) with the exact X: both rational, rounded once each.
Non-finite inputs, a zero diagonal and the signs of exact zeros follow the
forward's per-element rule: on A and B for X and on A^H and G for grad_B,
which never reads B (conjugation flips the sign of every imaginary part,
zeros included). grad_A's elements, and grad_B summed over a broadcast B's
copies, are sums of products and sums: an exact zero there is +0 (-0 toward
-inf), as every contraction's and reduction's. An element
of grad_A is NaN where a product it sums reads an element of grad_B or X that
is not finite. Each column is solved over its own denominator (the product of
the diagonal entries its substitution reached), so an exact sum over columns
that read different special inputs is a sum of fractions.

**The check.** grad_B is a triangular solve on A^H, judged by the forward's
check. grad_A is judged by its product with the implementation's own grad_B
and the X it saved (`X=`): each element of grad_A + tril(grad_B X^H) is a sum of k
products (k the right-hand sides), computed exactly, within its sum's bound
(Lemma S or A, from 0, plus the wider-format terms delta(grad_A) and
|X| delta(grad_B)). The check needs that X: a gradient computed from the
implementation's X differs from one computed from the reference's X by
grad_B times X's own error, which can exceed this bound, so `covers()`
raises `TypeError` without `X=`. A `grad` given as an earlier result enters
grad_B's check as B does.

**The tolerance** of grad_B is the forward's on A^H with G; of grad_A, the
product's bound over grad_B and X anywhere within their tolerances (wide).

**Broadcast batch dimensions.** PyTorch expands A and B to the broadcast
batch, computes each copy m's gradients y_m = A_m^-H G_m and
-tril(y_m X_m^H), and sums each over its input's copies.

- Reference: the copies of one A share it, so their columns side by side
  give one solve, A^-H [G_1 ... G_R], and one product, whose sum over the
  R k columns is grad_A exactly. The copies of one B solve with different
  matrices: from each copy's own solve, its element's 192-bit enclosure and
  state are kept. Where every copy's element is a point (its exact value),
  the exact sum is rounded once. Otherwise the enclosures' sum decides the
  rounding where it lies in one cell of the output and holds no value of 128
  bits or fewer. States combine as IEEE addition. An element still open
  takes each copy's column solved again the way it was first solved, and
  the fractions summed. Each sum is rounded once.
- grad_B of a B that is not broadcast is each copy's y_m, judged as above.
  A broadcast B's grad_B is a sum of other solves, with no step of its own,
  so it is judged by its forward bound: each copy's y_m within its tolerance
  of its reference r_m (the forward's on A_m^H), so the copies' sum lies in
  sum_m [r_m - t_m, r_m + t_m]. Adding the M values in any order adds at most
  gamma(M - 1) sum_m (|r_m| + t_m), plus eta for each of the M - 1
  additions. Then comes the final rounding.
- grad_A where every y_m is an output (B not broadcast) is judged by its
  product over the R k columns: each copy's product, then their sum, is one
  order of the R k products, so the any-order bound (Lemma A) holds under
  either standard. With a compute format wider than the output, each copy's
  product is rounded to the output format, and each of the R - 1 additions of
  the copies is made in it. Each adds delta of a bound on its value: the
  copy's mass, or the whole mass, each times 1 + gamma, plus the sum's
  constant.
- grad_A where B is broadcast (the y_m not outputs) is judged by its forward
  bound: the product's bound over the R k columns, with each y_m's reference
  and tolerance and the forward's X, plus the same per-copy terms.

**Normal answer.** PyTorch's formula stage by stage, each stage the normal
answer of the operation PyTorch calls, computed in the compute format C and
its output rounded to the output format O by the call's rounding and
overflow, each stage reading the one before. X is the
forward's normal answer on the inputs' normal values (the X that `X=` gives
is not read, so the answer emulates the whole chain). grad_B = A^-H G is the
forward's normal answer on A^H: its system's lower, left-sided form in index
order, so an upper system runs from its last row, each row's products from
the far end. grad_A = -(grad_B X^H) (left) or -(X^H grad_B) is matmul's
normal answer (Lemma E), negated exactly, on A's triangle (strictly with
`unitriangular`), +0 elsewhere. Where A or B is broadcast, each gradient is
summed over its input's copies, in increasing position, by sum's normal
answer. With no elements every gradient is +0.

## substitution

`substitution(*, fma=True, reciprocal=True)` names one sequence: index order
from b_i, fused (or rounded) products, the sum multiplied by fl(1 / t_ii)
(or divided by t_ii). `run()` evaluates it exactly in C with those roundings
(to nearest even). `covers()` uses Lemma Rc with that sequence's own bound:
Lemma S for its one tree (index order), without the product terms when
fused, and the quotient's part for its last step; `tolerance()` is Lemma Fb
with that bound.
