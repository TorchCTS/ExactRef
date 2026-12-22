# divide: proof

`exactref.divide(x, y)` divides elementwise with broadcasting. This file
proves that its reference output is the exact quotient rounded once, and that
`tolerance()` bounds every correct implementation, for real, integer, and
complex operands. `reciprocal(x)` is `divide(1, x)` (`reciprocal.md`).

Broadcast x and y to the output shape; every statement below is about one
output element, whose operands are written x and y (a + b i and c + d i when
complex). Operands of different formats are promoted, and a scalar operand is
taken by its value, as in `multiply.md`. The compute format is C and the
output format is O.

## The reference output

**Real operands.** x and y are values of binary formats, so the quotient
q = x / y is an exact fraction n / m of integers. A value v of O (or the
midpoint of two neighbouring values) is compared with q by the sign of
v m - n, an integer, so the rounding of q to O in any rounding mode is decided
without any approximation, ties included (a quotient such as 3 / 2 can be a
midpoint of O). `rounded` holds that one rounding. `exact` holds q
(`foundations.md`, The exact output: the value itself where it fits 128 bits,
else its 128-bit rounding with a radius of half a unit).

**Special values.** They follow IEEE 754 on the exact values:

- x / (+-0) is an infinity for x != 0, with the sign of x times the sign of
  the zero; 0 / 0 is NaN;
- inf / inf is NaN, inf / y is an infinity, and x / inf is a zero, each with
  the product of the signs;
- a NaN operand gives NaN;
- a quotient that is exactly zero (x = +-0, y finite and nonzero) takes the
  product of the signs: divide is not a reduction (the scope's Conventions).

**Integer and bool operands.** The output is float32 unless `dtype` says
otherwise, as PyTorch gives. The reference is the quotient of the integers
themselves, a fraction as above, rounded once. A zero integer divisor is +0.

**Complex operands.** For finite operands with c + d i != 0,

    x / y = (a c + b d) / (c^2 + d^2)  +  i (b c - a d) / (c^2 + d^2),

and each part is an exact fraction, rounded once as a real quotient is.

Where an operand part is not finite, or y is zero, the mathematics defines no
value, and the reference follows PyTorch's own division (the scope's
Conventions): Smith's formulas, below, evaluated by IEEE 754 rules on exact
values. That is, finite intermediate values are exact, and an infinity, a
NaN, or a signed zero behaves as IEEE arithmetic says.

- y = 0 (both parts zero): the result is (a / |c|) + i (b / |d|), with
  |+-0| = +0. So (1 + i) / 0 = inf + i inf, 0 / 0 = NaN + i NaN, and
  1 / 0 = inf + i NaN.
- Otherwise, with |c| >= |d| (false when either is NaN):
  R = d / c, S = 1 / (c + d R), and the result is
  (a + b R) S + i (b - a R) S;
  else R = c / d, S = 1 / (d + c R), and the result is
  (a R + b) S + i (b R - a) S.

For finite operands and y != 0 these formulas give the quotient above
exactly, so the rule is one rule. Examples: (1 + i) / (inf + 0 i) = 0,
(1 + i) / (inf + i inf) = NaN + i NaN, (inf + 0 i) / (1 + i) = inf - i inf,
and (inf + i inf) / (1 + i) = inf + i NaN.

**A negative-zero divisor part.** PyTorch's builds disagree about |-0| in the
zero-divisor rule: some keep the zero's sign, and return the infinity of the
other sign. The reference takes |-0| = +0. Where c or d is -0 in that rule,
`may_be()` also allows the infinity of the opposite sign in that part
(the +inf flag beside a -inf reference, or the reverse), and nowhere else.

## The model

In the tolerance model every rounding in C is to nearest, and an
implementation may make any of the model's roundings or leave it out
(computing that step exactly), with a tie broken to even or away
(`foundations.md`, Notation and Lemma V).

A division accumulates nothing, so the normal and the any-order tolerance are
the same bound here, as for the matrix functions. The backward's sum over
broadcast copies is the one place the two standards differ (The backward).

### A real quotient

The model has one rounding before the output's: Q = fl_C(x / y). So an
implementation's value before its final rounding is fl_C(q) or q, and its
output is

    fl_O(fl_C(q))    or    fl_O(q),

each rounding to nearest in C with either tie rule (`foundations.md`,
Lemma V, with the quotient as its value). The second is the reference. The
tolerance is the larger distance from the reference to these values, the
finite range is their span, and a case whose rounding to C overflows gives an
infinity, whose flag is set (NaN in a C without infinity, `foundations.md`,
Lemma 3). This is the exact worst case: the cases are all there are.

Where O is C and the rounding is to nearest, the cases equal the reference
and the tolerance is 0 unless q is a midpoint of two values of O (Lemma V):
a correctly rounding division has no freedom. For operands of that same
format q is a midpoint only in the subnormal range: a midpoint m 2^e has an
odd m one bit longer than the format's precision, and x = q y would then need
more bits than the format has.

**Integer operands.** PyTorch first converts each integer operand to
float32, rounding to nearest even, which changes integers above 2^24. That
conversion is a model rounding of each operand, made or left out like any
other. So x is x itself or fl_32(x), and y is y itself or fl_32(y), and the
cases are the outputs above for each of the four pairs: at most eight values.
The reference, which uses x and y themselves, is among them. A nonzero
integer never rounds to zero and no int64 or uint64 value overflows float32,
so the conversion adds no special value. Beside a floating-point operand the
integers are read as `foundations.md`'s Integers read in a floating-point
format says: x within its radius of itself, which holds its conversion to
the promoted format (or that conversion's infinity, its flag, past float16's
range). So is an integer scalar beside floating-point operands that no
binary format of at most 64 bits holds (`multiply.md`). Beside complex
operands such an n, an integer array of shape () beside complex ones of
shape (), and each element n of an integer array beside a complex scalar
(which gives the scalar's complex format, else complex64: `multiply.md`), is
n + 0i, as PyTorch converts it: the kernels read its
parts as those of any complex operand, n read in the parts' format within its
radius and an exact +0, so the reference is Smith's formulas on the exact
values and the bounds Lemma Sq's with that radius on the real part. The
backward's chain divides by conj(n + 0i) = n - 0i, which has n's value: the
sign of a zero part changes no bound, so the chain takes n, while the
reference takes n - 0i exactly.

**Flush to zero.** With `flush_to_zero`, an operand below its read threshold
(`foundations.md`, Flush to zero between formats, R1; for an exact operand
promoted from a narrower format, that format's threshold)
may be read as a zero of its sign, and a quotient below C's smallest normal
number may be produced as a zero of its sign: a flush tested before the
rounding makes zero of a quotient that rounds up to the smallest normal
number, and one tested after it does not, and both are implementations.
Each adds its cases:
x read as zero gives a zero; y read as zero gives the infinity or NaN that
x / 0 is, whose flag is set; a flushed quotient gives zero.

### Uncertain operands

An operand that is an earlier result is any value within its radius of its
midpoint: x in [x_lo, x_hi] and y in [y_lo, y_hi] (`foundations.md`, Results
as inputs).

- If y's interval contains 0 (and x is not exactly 0, an infinity, or NaN:
  below), the quotient is unbounded and may be an
  infinity or, where x's interval contains 0 too, NaN: the tolerance is
  infinite, the range holds every finite value, and the flags are set.
- Otherwise the exact quotient's range is the interval spanned by the four
  quotients of the ends. *Proof.* For a fixed y != 0, x / y is linear in x,
  so its extremes are at x's ends. For a fixed x, x / y is monotone in y on
  an interval that excludes 0, so its extremes are at y's ends. []
  Lemma 1 widens that interval for the rounding to C, and Lemma 3 gives the
  bounds. With flush, an end of y that is subnormal in C counts as a y
  interval that contains 0.
- Where one real operand is exactly 0, an infinity, or NaN (no radius) and
  the other is finite within a radius that is not 0, every quotient is a
  zero, an infinity, or NaN, by IEEE 754's rules: a finite value over an
  infinity is a zero of the signs' product, an infinity over a finite value
  an infinity of the signs' product, a nonzero value over a zero an infinity
  of the signs' product, 0 / 0 is NaN, and a NaN operand gives NaN. These
  depend on the uncertain operand only through its sign and whether it is
  0, so one value stands for each class its box holds: one above 0, one
  below 0, and zeros of both signs where the box holds 0 (its radius covers
  a read flushed to zero). An integer converted to float32 first adds the
  infinity of each sign whose values the conversion may overflow, and an
  operand's flags of infinities only add those infinities. The quotients of
  these values are the outputs, their special values' flags set; the only
  finite one is 0. *Proof.* Each class the box holds is taken, and the
  rules above give every member of a class the same quotient. []
- A real operand stored as NaN whose flags hold NaN and no infinity can
  only be NaN, and gives NaN alone: IEEE division of NaN by anything, or of
  anything by NaN, is NaN. Flags of NaN on a finite stored value (a square
  root over a box reaching below 0) leave its finite values, so that
  operand keeps the rule below. A complex operand keeps no bound, since a NaN
  part can still give an infinite quotient.
- A real operand with a finite value and a finite radius whose flags hold
  infinities only (an integer whose conversion overflows the promoted
  format, as past float16's range) is its finite values or those
  infinities. Its finite values give the bounds above, and the infinities
  add the quotient's own special values: an infinity over a finite y (or a
  zero of y's sign) is an infinity of the signs' product, an infinity over
  an infinity or NaN and an infinity or NaN over an infinity are NaN, with
  their flags set, and a finite x over an infinity is a zero, which joins
  the finite range. *Proof.* These are IEEE 754's
  quotients of the operands' possible values, each pair taken; y's finite
  values have one sign where the bounds above are finite. []
- Any other stored operand that its flags allow to be an infinity or NaN
  leaves no bound: a division can turn a non-finite value into a finite one
  (x / inf = 0), so the element gets every finite value and every flag
  (`foundations.md`, Results as inputs, last sentence).

The reference uses the midpoints, as every operation does.

### A complex quotient: Smith's method

PyTorch divides complex numbers by Smith's method, in its own code (its CPU
and CUDA kernels compute exactly these steps), so that is the standard
algorithm. Take |c| >= |d|; the other branch
exchanges the roles of c and d and is treated at the end. The steps are

    R  = fl(d / c)
    D  = fl(c + d R)
    S  = fl(1 / D)
    N  = fl(a + b R)        Re = fl(N S)
    M  = fl(b - a R)        Im = fl(M S)

Each product d R, b R, and a R is either rounded on its own before its
addition or merged into it by a fused multiply-add; builds of PyTorch do
either. So the real part passes through up to seven roundings in C and the
imaginary part likewise, four of them shared.

Write the real part's value before its final rounding to O as a function of
its rounding errors:

    G = (a + b R + eN) (1 / (c + d R + eD) + eS) + eP,

where R = d / c + eR; eD is the error of D's product and sum together, eN
that of N's; eS is the error of 1 / D and eP that of the last product. A
rounding that is left out, or a fused product, has error 0. With every error
0, G is

    (a + b d / c) (c / (c^2 + d^2)) = (a c + b d) / (c^2 + d^2),

the exact real part, re.

**The errors' sizes.** By Lemma 1 each error is at most half a unit in the
last place of C at the largest magnitude its value can take. With
rad(m) = ulp_C(m) / 2 and R0 = d / c, D0 = c + d R0, N0 = a + b R0:

    rR   = rad(|R0|),                         Rmax = |R0| + rR
    rhoD = rad(|d| Rmax) + rad(|D0| + |d| rR + rad(|d| Rmax))
    Dmin = |D0| - |d| rR - rhoD,              Dmax = |D0| + |d| rR + rhoD
    rS   = rad(1 / Dmin),                     Smax = 1 / Dmin + rS
    rhoN = rad(|b| Rmax) + rad(|N0| + |b| rR + rad(|b| Rmax))
    Nmax = |N0| + |b| rR + rhoN
    rP   = rad(Nmax Smax)

so |eR| <= rR, |eD| <= rhoD, |eS| <= rS, |eN| <= rhoN, and |eP| <= rP for
every implementation, and |c + d R + eD| >= Dmin, |1 / (c + d R + eD) + eS|
<= Smax, and |a + b R + eN| <= Nmax. The bound below needs Dmin > 0. That
holds away from underflow: d R0 = d^2 / c has the sign of c, so
|D0| >= |c|, and the subtracted terms are a few units in the last place of
|c|. Where Dmin <= 0, or a magnitude above reaches C's overflow threshold,
the part has no bound (an infinite tolerance, every flag).

Where d = 0 exactly, R is exactly 0, every product with it is an exact zero,
and D, N, and M are c, a, and b themselves: rR, rhoD, rhoN, and rhoM are 0
there, and only S and the two last products are rounded.

**Lemma Sq (Smith's quotient).** With Dmin > 0,

    |G - re| <= B_re = K rR + (Nmax / Dmin^2) rhoD + Nmax rS + Smax rhoN + rP,

    K = (|b c - a d| + |b| rhoD + |d| rhoN) / Dmin^2 + |b| rS.

*Proof.* G is a smooth function of (eR, eD, eS, eN, eP) on the box of their
bounds, since its denominator stays at least Dmin > 0 there. By the mean value
theorem, |G - re| is at most the sum over the five errors of the largest
size of G's partial derivative on the box times that error's bound. Write
D~ = c + d R + eD, S~ = 1 / D~ + eS, and N~ = a + b R + eN. Then

    dG/deD = -N~ / D~^2,     dG/deS = N~,     dG/deN = S~,     dG/deP = 1,

of sizes at most Nmax / Dmin^2, Nmax, Smax, and 1. For R, which enters both
N~ and D~,

    dG/deR = b S~ - N~ d / D~^2 = (b D~ - d N~) / D~^2 + b eS,

and the numerator is

    b (c + d R + eD) - d (a + b R + eN) = (b c - a d) + b eD - d eN:

the two terms in R cancel exactly. So |dG/deR| <= K. []

The cancellation is the point of the lemma. The ratio R enters the numerator
and the denominator, and its error largely cancels between them: what remains
is proportional to b c - a d, the numerator of the *other* part. An interval
evaluation that widened N and D separately would charge |b| |S| + |N| |d| S^2
for it, which is far too much where the imaginary part is small. It also
shows where the method is weak, and the bound says so: when the real part
nearly cancels (a c + b d small) while the imaginary part does not, K rR is
of the size of an error in the imaginary part, which is large next to the
real part. A correct implementation of Smith's method can be that far off
there.

**The imaginary part** is the same with N replaced by M = b - a R:
M0 = b - a R0, rhoM and Mmax as rhoN and Nmax with |a| for |b|, and

    B_im = K' rR + (Mmax / Dmin^2) rhoD + Mmax rS + Smax rhoM + rP',

    K' = (|a c + b d| + |a| rhoD + |d| rhoM) / Dmin^2 + |a| rS,

because a D~ + d M~ = (a c + b d) + a eD + d eM. Its exact value is
(b c - a d) / (c^2 + d^2).

**The other branch** (|d| > |c|): R = fl(c / d), D = fl(d + c R),
S = fl(1 / D), Re = fl(fl(a R + b) S), and Im = fl(fl(b R - a) S). The lemma
holds with c and d exchanged in every size, with N0 = a R0 + b and
M0 = b R0 - a, and with |a| and |b| exchanged in K and K' and in rhoN and
rhoM, since now a D~ - c N~ = (a d - b c) + a eD - c eN and
b D~ - c M~ = (a c + b d) + b eD - c eM. So again each part's sensitivity to
R is the other part's numerator.

**The bounds.** Each part's value before the final rounding lies in
X = [part - B, part + B], and Lemma 3 gives the finite range, the tolerance,
and the flags from X. B is evaluated in directed dyadic arithmetic, every
quantity rounded so that B is not understated; the fractions R0, D0, N0, M0
and the parts are enclosed at a working precision, with their own radii
added.

Unlike a real quotient's, this bound is not the exact worst case: it is a
proven upper bound on it (Checks).

**Flush.** Lemma 1's flushing radius, 2^emin, joins each rad, and an
operand part below its read threshold (R1) may be read as zero: it is taken as an
uncertain part (below) whose radius is its own magnitude. Where that lets the
divisor be zero, the element has no bound.

**Uncertain operands.** x lies within r_x of its midpoint x0 and y within
r_y of y0, in modulus (r_x the length of the two parts' radii taken as a
vector, rounded up; r_y likewise). If |y0| <= r_y the divisor may be 0 and
there is no bound. Otherwise

    |x / y - x0 / y0| <= dev = (r_x + |x0 / y0| r_y) / (|y0| - r_y).

*Proof.* x / y - x0 / y0 = (x - x0) / y - x0 (y - y0) / (y y0), and
|y| >= |y0| - r_y. []

Each part of the exact quotient is then within dev of the midpoint's part,
and B_re and B_im are taken with every size at its largest and Dmin at its
smallest over the operands' ranges, each part of an operand within its own
radius. With |p| in [pl, ph] for the divisor part the ratio divides by and
|q| in [ql, qh] for the other, where |q| <= |p| holds in the branch (so pl is
at least ql, and qh at most ph):

    |R0| <= min(qh / pl, 1),
    (pl^2 + ql^2) / ph <= |D0| <= (ph^2 + qh^2) / pl,
    |N0| <= max |a c + b d| / pl,        |M0| <= max |b c - a d| / pl,

since D0 = (p^2 + q^2) / p, N0 = (a c + b d) / p, and M0 = (b c - a d) / p,
and the two numerators move from their values at the midpoints by at most
the radii times the other factors' largest sizes. The branch can differ
across the range; then both branches' bounds are taken and the larger kept,
and a branch whose pl is not positive leaves no bound. So each part's value
before the final rounding lies within dev + B of the reference's exact part.

**Special values in the model.** Where an operand part is not finite, or y
is zero, and the operands are exact, every implementation of the model gives
the reference's special value: an infinity, NaN, or a zero stays what it is
through a rounding, so the tolerance is NaN beside a non-finite part (0
beside a zero), and the part's own flag is set. Three roundings could change
such a value, and only where x has a part that is not finite and y is finite
and nonzero: the ratio R rounding to zero (inf times it is then NaN, not an
infinity), the sum D overflowing, and S rounding to zero. Where the sizes of
R, D, and S allow one of them, the element has no bound. An uncertain operand
with a non-finite part, or a zero y, leaves no bound either.

**Checks.** With C at each precision the model is used at (float64,
float32, float16, and bfloat16 operands in their own format, and float16 and
bfloat16 operands computed in float32), in both branches, on random and
nearly cancelling operands, the worst of all implementations of the model
(every rounding made or left out, each to nearest with MPFR) never exceeds B
on 76,000 elements; it reaches up to 0.998 of B and typically a third of it.
PyTorch's own division lies inside B on every one of 80,000 complex64 and
80,000 complex128 quotients, reaching up to 0.95 of it. These checks are in
the normal range: no subnormal value, overflow, or flush.

## The normal answer

divide is not a sum, so its normal answer is the model with every rounding
made, each to nearest with ties to even, on the operands' normal values,
then the final rounding (the scope's term, Normal answer):

- real: fl_O(fl_C(x / y)), with integer operands converted first to the
  format F they promote to (`foundations.md`, Integers read in a
  floating-point format), float32 where every operand is an integer;
- complex: the steps of Smith's method above with each product rounded on
  its own, as normal accumulation rounds each product and then adds it.

It is one of the model's implementations, so it lies within the tolerance.

## The backward

With the output gradient g:

    grad_x = g / conj(y),        grad_y = -g conj(x / y^2),

each summed over the copies that broadcasting made of the operand, in the
operand's shape (the conjugates drop out for real operands). Each element of
the reference is that sum of exact fractions, rounded once. Integer operands
have no gradient.

**Summing the copies** (`quotient.c`, `sum_copies`). Where the copies' y
differ, the sum's exact fraction grows with every copy (its denominator is
about the product of theirs), so the reference forms it only where bounds
cannot decide the rounding. Each copy's term n / d (g / y, or each part of
g y / |y|^2 for complex values) is rounded down and up at a precision p, and
the ends are added exactly: lo <= v <= hi for the element's exact value v.
Equal ends are v. Ends of one sign whose encodings agree give v's encoding
(`foundations.md`, Deciding a rounding by a sign, claim 1). The exact entry
is v rounded to nearest at 128 bits, with a radius of half a unit unless v
is such a value (`entries.c`). Where lo and hi lie strictly inside one
interval between neighbouring values of 129 bits, which include every
128-bit value and every midpoint of two, that rounding is constant on
[lo, hi] and v is none of those values, so v's entry is lo's. Else p grows
fourfold, up to 2**14 bits. The ends approach v, so only a v that is itself
such a value or a rounding boundary stays undecided; past the cap the exact
fractions are added. Each term n / d, d > 0, is N / K with K the odd part
of d and N = n / 2**t the dyadic for d = K 2**t; the terms that share K are
added first, their N exactly as dyadics, so that copies with one |y| (one
|y|^2 for complex values) cancel there, whatever their signs: a sum that
cancels to 0 over +-y pairs never forms the product of the copies'
denominators. The groups' fractions, in the order of K, are then added in a
balanced tree (pairs, then pairs of pairs), so that they grow evenly. A part with a non-finite term is the IEEE sum of
those terms alone: a finite term does not change it. Each way rounds the
same exact sum, so the reference is the one the sum in order gives.

**The model** is PyTorch's formulas, step by step in C:

    grad_x:   g / conj(y)
    grad_y:   -g conj((x / y) / y)

so grad_x is one division per copy, and grad_y is two divisions and one
product per copy; the copies are then added. Each step is an operation of
this library on the result of the step before: a division by this file's
model, a product by `multiply.md`'s, and the sum over copies by `sum.md`'s,
each taking the earlier result with its bounds (`foundations.md`, Results as
inputs). So the interval X that the model's value lies in is the chain's,
and by Lemma 3, which holds for any reference, the tolerance is measured
from the backward's own reference to X, and the range holds that reference
(`foundations.md`, A chain's range holds the reference). The sum over copies takes the
standard the tolerance is asked for (`sum.md`: normal accumulation, or any
order); where one copy is summed there is no accumulation and the two
standards agree.

The chain is evaluated on blocks of the gradient's elements, each block with
all of its elements' copies. Every step bounds an element from that
element's own inputs and their bounds alone (a division and a product
element by element, the sum over one element's copies), so a block gives
each of its elements the same interval as the chain over every element. An
element with more copies than a block takes its division and products on
blocks of copies, by the same argument per copy, and its sum over the
blocks' results joined in the copies' order: the same terms with the same
bounds, so the same interval.

**Special values.** The derivative does not exist where y = 0, and there
PyTorch's choice is followed (the scope's Conventions): its formulas by IEEE
rules on exact values. For real operands that gives, at y = +0, -0, and inf:

- grad_x = g / y: an infinity of g's sign at +0 and of the other sign at -0,
  NaN where g = 0, and a zero of g's sign at inf;
- grad_y = -g ((x / y) / y): at either zero, an infinity of the sign of
  -g x, and NaN where x = 0 or g = 0; at inf, a zero of the sign of -g x.

The reference at those points is these values, not the rounding of a
fraction. An element with one copy, of an operand with the output's number
of dimensions, is its one term and keeps that term's zero sign; any other
element is a sum, whose exact zero is +0 (-0 when rounding toward -inf), as
`sum.md` has it. For complex operands the same holds with the complex rules: the
divisions by this file's formulas and the products by `multiply.md`'s, each
by IEEE rules on exact values.

## Held scalars

`divide_held_scalar(H)` is the held pair of `foundations.md` (A scalar parameter, Held pairs): its scalar operand s, a
Python float or a floating-point array of shape () beside a floating-point array with dimensions, is read as s' =
fl_H(s), and the model above runs on x and s'. Its bounds are measured from the reference at s by Lemma 3, so the
tolerance holds the scalar's rounding. An array s's gradient is the backward at (x, s'), in s's format, with its copy
sums. PyTorch 2.15.0's CPU beside a float16 or bfloat16 array reads a divisor of shape () or a Python scalar divisor
in float32 (`div_true_kernel`'s scalar path, How a number reaches a 16-bit type, path (1)), H = float32, and a
dividend of shape () in the array's format, H = the operands' format; at 4096 elements and 0.3 as a float64 or float32
operand these cover its forward and gradients, a bfloat16 array's gradient of a divisor of shape () with compute
bfloat16. Where H is the operands' format, a float64 operand reaches a bfloat16 array's format through float32 on every
platform (How a number reaches a 16-bit type, path (2)), H = (float32, the operands' format), and reaches float16 so on
Linux and Windows; at s = 1 + 2**-8 + 2**-30, where the two readings differ, that reading covers the same outputs
over 5 seeds.

## reciprocal

`reciprocal(x)` is `divide(1, x)`, with 1 taken by its value. Its backward
follows PyTorch's formula -g conj(result^2) the same way: one division and
two products per element in the model, and the reference -g / conj(x)^2
rounded once; at x = +0 and -0 an infinity of the sign opposite to g's, NaN
where g = 0, and at inf a zero of that opposite sign.
