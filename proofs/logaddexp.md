# logaddexp: proof

`exactref.logaddexp(a, b)` is the elementwise, broadcasting

    logaddexp(a, b) = log(e**a + e**b) = max(a, b) + log1p(e**-|a - b|).

This file proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every
implementation of the default model and of the method `formula`, forward and backward, for real floating-point,
integer, and bool operands (complex operands raise `TypeError`). `logaddexp2.md` states the base-2 function's
differences.

Broadcast a and b to the output shape; every statement below is about one output element, whose operands are written
a and b, with m = max(a, b) and d = -|a - b|, the exact difference. The compute format is C (precision p_C) and the
output format is O; D_C is the default compute format, the operands' promoted format in float32 and float64 and
float32 for operands of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at least
float32's precision is its own). `ulps` is c, in units of C's last place, default 1.0001 (log1p's, the larger of the
two library functions' defaults).

## The reference output

**The value.** e**a + e**b = e**m (1 + e**d), so the two forms are one value. It rises with each operand and lies
in (m, m + log 2].

**Special values**, the function's limits, in this order: a NaN operand gives NaN; with one operand -inf, e**-inf =
0 and the value is the other operand, exactly (-inf where both are): logaddexp(-inf, b) is the identity in b, so
logaddexp(-inf, -0) is -0. With an operand +inf the value is +inf. PyTorch's sequence returns a where a is an
infinity equal to b, and elsewhere its max plus its log1p(exp(-inf)) = +0, which is the same value but for one sign:
-0 + 0 is +0, the other zero, which `covers()` accepts as at a tie of zeros (`foundations.md`, Zeros of opposite
sign at a tie). So (+inf, NaN) is NaN, as every kernel gives.

**Never rational.** For finite dyadic a and b, suppose log(e**a + e**b) were a rational q, so that
e**a + e**b - e**q = 0. If a, b, and q are distinct, the Lindemann-Weierstrass theorem excludes it
(`foundations.md`, Transcendental values, Sums of exponentials). If a = b, it reads e**(q - a) = 2, and q - a is a
nonzero rational, which Lindemann's theorem excludes. If q equals a or b, the other exponential would be 0. So the
value is irrational at all finite operands: it is never 0, never where a rounding changes, and its only exact
cases are the special values above.

**The enclosure**, with the difference taken exactly, not rounded:

- d = -|a - b| is an exact dyadic number, of as many bits as the two exponents need;
- e**d by Lemma X, in (0, 1];
- log1p rises, so log1p at Lemma X's two ends holds log1p(e**d), each as `softplus.md`, The enclosure, gives
  log1p of a dyadic number in (0, 1];
- the value is m plus that interval, m exact, each end rounded outward.

Each step holds its value, so the sum holds logaddexp(a, b). Where m < 0 the sum may cancel (the value is near 0
where e**a + e**b is near 1); the value is not 0, so refining the enclosure ends. For |d| >= 2**21 the term is
positive and below 2**-(2**21): the value is enclosed by [m, m + 2**(top(m) - p)] at every precision p asked for,
and for m = 0 it is positive and below every format's smallest step, one point beyond every format
(`foundations.md`, Elementwise library functions, Far outside the format).

The value is rounded once from one unit interval (`foundations.md`, Transcendental values, rounded from one unit
interval, whose argument needs only that the value equals no rational), raising `ReferenceUnavailableError` at the
cap.

**Integer and bool operands.** Two integer or bool operands give float32 (exactref's choice: PyTorch raises for
them); an integer or bool operand beside a float one gives that array's format F, and a float scalar beside an
integer or bool array gives float32; the integer is read in F (`foundations.md`, Integers read in a floating-point
format, where a float8 F raises TypeError; into a 16-bit F as `foundations.md`, How a number reaches a
16-bit type, reads it, for an integer the same value as through float32), unless `dtype` says otherwise. A Python
float scalar operand's own reading follows `foundations.md`, rule (b). The reference is the function of
the integers themselves (a bool as 0 or 1), and the model reads them as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

One library value:

    Q of C's precision,    |Q - v| <= c ulp(v),    v = logaddexp(a, b),

with no exponent limit, rounded into C and then to O. So a value next to 0 keeps its own unit, and no library
value has the other sign. The natural chain's last sum cancels where the value is near 0, so the model that keeps
the value is the function as one library value, as `tanh`'s is.

**The model's sections.** logaddexp rises with each operand, and the sections of `foundations.md`, Elementwise
library functions (The model, Uncertain inputs, and The normal answer), hold for it as written, with the
enclosure above in Lemma X's place and two operands in place of one. Its own points:

- logaddexp takes both signs, so no value of S(v) is left out;
- v <= m + log 2, so, for a C at least as wide as the operands' format, a library value passes C's largest value
  only for an m within c units of it, where the
  model's overflow case sets the infinity's flag (`foundations.md`, Elementwise library functions, The model,
  Overflow of C);
- over the operands' boxes the value lies in [v(a_lo, b_lo), v(a_hi, b_hi)], the enclosure's lower end at the
  two lower ends and its upper end at the two upper ends; Lemma 1 widens that by c units and Lemma 3 gives the
  bounds;
- a stored operand that may be +inf may give +inf, one that may be -inf gives the value at -inf (the other
  operand), and one that may be NaN may give NaN.

**Where PyTorch's chain differs.** PyTorch computes max(a, b) + log1p(exp(-|a - b|)) in steps. Where the value is
near 0, the last sum cancels, and the rounded difference a - b and the two library values each leave an error of the
size of a unit of m: up to 41,617 ulps on the pairs measured. Where nothing cancels but the result is small against
|a - b|, the rounding of a - b, about |a - b| u relative to the term, is several units of the result: at float32
(0.0015451525, -6.0692329) the sequence with correctly rounded exp and log1p is 3.2 ulps from the value
0.0038518656. There `formula` holds PyTorch and the default reports it as off. The recordings show the default left
also where the chain's ordinary roundings (the library exp and log1p and the sum, about 2 to 3 units) pass one
library value, and on MPS with flush where exp is subnormal; `formula` holds those too.

**The normal answer.** fl_O(fl_C(logaddexp(a, b))), each rounding to nearest even.

## `formula`

PyTorch's logaddexp (`BinaryOpsKernel.cpp`, `LogAddExpKernel.cu`, `special_math.h`), in D_C:

    y = a                                      where a is an infinity and a = b,
    s = fl(a - b),    y = fl(max(a, b) + log1p(exp(-|s|)))    otherwise,

exp and log1p within c ulps in D_C's range (exp falling into the subnormal values and to 0 as the kernel's does),
as a chain of this library's operations (`subtract`, `exp`, `log1p`, and `add`), its range measured from the
reference and not joined with it. For float16 and bfloat16 operands the chain runs in float32 and is rounded
once. Where s may overflow, the range is taken past it by IEEE rules (`foundations.md`, A chain past an infinite
intermediate): exp(-inf) = 0, log1p(0) = 0, and the sum is max(a, b). exp's range comes from exp's bounds over
-|s|, bounded at the ends of |s|'s range; log1p takes its bounds on an earlier result holding that finite range
(`foundations.md`, A step on a value's finite range); and the sum is bounded at the corners of max(a, b)'s and
log1p's ranges (`foundations.md`, A step at the corners of its inputs' ranges).

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_a = g sigmoid(a - b) = g / (1 + e**(b - a)),    grad_b = g sigmoid(b - a) = g / (1 + e**(a - b)),

the two factors summing to 1. Where broadcasting made copies of an operand, its gradient is the sum of its copies'
terms, in the operand's shape, as `divide.md`, The backward, sums them. The rest of this section is about one
term, for a; b's is the same with the operands exchanged.

**The reference.** `sigmoid.md`'s enclosure at the exact difference a - b, times g, rounded once; a zero g gives a
zero of g's sign. For a != b the
factor is transcendental (`sigmoid.md`, The reference output) and positive, so there is no sign to decide. For
a = b it is 1/2 exactly, and the term is the exact g / 2. For |a - b| >= 2**21 the factor is below every format's
smallest step with any g of a format (a < b), or within less than any precision of 1 below it (a > b), as
`sigmoid.md`, Just inside 1, and far below, gives them.

**Special values.** PyTorch's formula, grad / (1 + exp(other - self)), on exact values by IEEE rules: where b - a is
-inf the factor is 1; where it is +inf the factor is +0 and the term a zero of g's sign (NaN for an infinite g); where
a and b are the same infinity, b - a is NaN and so is the term. NaN gives NaN.

**The default model** is fl(g D~), with D~ the factor as one library value within c ulps of its exact value with
no exponent limit; the product is rounded in C, then to O. It is joined with the reference (`foundations.md`, A
chain's range holds the reference).

- sigmoid rises, so over the operands' boxes the factor lies in [sigmoid(a_lo - b_hi), sigmoid(a_hi - b_lo)],
  the differences exact and each end from sigmoid's enclosure (past 2**21 the valid ends 0 and 2**-(2**21) below,
  and 1 above).
- D~ lies in that range widened by c units of each end's own binade (`foundations.md`, A library value over a
  positive range, including its power-of-two case) and narrowed to the values of C's precision (`foundations.md`, A
  library value over a positive range).
- g D~ over the box of g and D~'s range is taken at two corners per end, as D~ >= 0 (`foundations.md`, A step at
  the corners of its inputs' ranges); Lemma 1 widens it for the rounding in C, and Lemma 3 gives the bounds.

A box that may hold a non-finite value has no bound; a stored non-finite operand gives the reference's special
value.

**Where PyTorch's backward leaves it.** PyTorch computes fl(g / fl(1 + exp(fl(b - a)))): the rounded b - a moves
the factor by about |b - a| u relative to it, so at large |b - a| the gradient is several units off (g = 1: 6.1 ulps
at (0.1, 30), 4.5 at (1e-5, 20), with correctly rounded exp), and where exp overflows the format PyTorch gives
g / inf = 0 where the exact gradient is subnormal. There `formula` holds PyTorch and the default reports it as off.

The normal answer is the factor rounded once to nearest even at C's precision with a 20-bit exponent field, then
fl(g D) in C and the rounding to O.

**`formula`** is PyTorch's backward as written (`derivatives.yaml`), a sequence of tensor operations:

    grad_a = fl(g / fl(1 + exp(fl(b - a)))),

exp within c ulps in the compute format's range, as the chain of this library's operations `subtract`, `exp`, `add`,
and `divide`, measured from the reference and not joined with it. Where exp may overflow, the range is taken past it
by IEEE rules (`foundations.md`, A chain past an infinite intermediate): 1 + inf = inf, and g / inf is a zero of g's
sign (NaN for an infinite g). fl(1 + e) rises with e and the quotient moves one way with it, so each is bounded at
the ends of its input's finite range (`foundations.md`, A step at the corners of its inputs' ranges). For float16
and bfloat16 operands each tensor operation is computed as that operation is (in float32, a scalar read as float32)
and rounded to the tensor's format before the next one starts, a chain taken step by step.

## Held scalars

`logaddexp_algorithm(held=H)` is the held pair of `foundations.md` (A scalar parameter, Held pairs): its scalar
operand s, a Python float or a floating-point array of shape () beside a floating-point array with dimensions, is read
as s' = fl_H(s), and the model above, or `formula` with it, runs on x and s'. Its bounds are measured from the
reference at s by Lemma 3, so the tolerance holds the scalar's rounding. An array s's gradient is the backward at (x,
s'), in s's format, with its copy sums. PyTorch 2.15.0's CPU casts an operand of shape () to a float16 or bfloat16
array's format first, in either place: `formula` with H = the operands' format covers its forward and gradients at
4096 elements and 0.3 as a float64 or float32 operand. The formula's backward sums a broadcast operand's copies also
in the gradient's format (the narrow form), each gradient in its own operand's format. Where H is the operands' format, a float64 operand reaches a bfloat16 array's format through float32 on every
platform (How a number reaches a 16-bit type, path (2)), H = (float32, the operands' format), and reaches float16 so on
Linux and Windows; at s = 1 + 2**-8 + 2**-30, where the two readings differ, that reading covers the same outputs
over 5 seeds.
