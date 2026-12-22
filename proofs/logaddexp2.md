# logaddexp2: proof

`exactref.logaddexp2(a, b)` is the elementwise, broadcasting

    logaddexp2(a, b) = log2(2**a + 2**b) = max(a, b) + log1p(2**-|a - b|) / ln 2,

with the true ln 2. This file proves that the reference output is the exact value rounded once, and that
`tolerance()` bounds every implementation of the default model and of the method `formula`, forward and backward,
for real floating-point, integer, and bool operands (complex operands raise `TypeError`). It follows
`logaddexp.md` and states what differs.

Broadcast a and b to the output shape; every statement below is about one output element, whose operands are written
a and b, with m = max(a, b) and d = -|a - b|, the exact difference. The compute format is C (precision p_C) and the
output format is O; D_C is the default compute format, the operands' promoted format in float32 and float64 and
float32 for operands of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at least
float32's precision is its own). c(1 / ln 2) is 1 / ln 2 rounded to nearest in D_C. `ulps` is c, in units of C's
last place, default 1.0001 (log1p's, the larger of the two library functions' defaults).

## The reference output

**The value.** 2**a + 2**b = 2**m (1 + 2**d), so the two forms are one value. It rises with each operand and lies
in (m, m + 1].

**Special values** are `logaddexp.md`'s, in its order: a NaN operand gives NaN; with one operand -inf the value is
the other operand, exactly; with an operand +inf it is +inf. logaddexp2(-inf, -0) is -0, and PyTorch's +0 there is
the other zero, accepted as `logaddexp.md` says.

**The exact case.** logaddexp2(a, a) = a + 1, a dyadic number, rounded once exactly, ties included.
logaddexp2(-1, -1) = +0, and the default's library value at an exact 0 is 0.

**Everywhere else the value is irrational.** Let a != b be finite dyadic numbers and suppose the value were a
rational q, so that 2**a + 2**b = 2**q. Write the three exponents over a common denominator n and let
t = 2**(1 / n). Dividing by the smaller power on the left gives

    1 + t**k = t**j,    k = n |a - b| > 0 and j integers.

Write k = k1 n + k0 and j = j1 n + j0 with 0 <= k0, j0 < n, so that 1 + 2**k1 t**k0 = 2**j1 t**j0. The powers
1, t, ..., t**(n - 1) are linearly independent over the rationals, as X**n - 2 is irreducible (Eisenstein's
criterion at 2). If k0 != 0, the left side has nonzero coefficients on two of them and the right side on one. If
k0 = 0, then j0 = 0 and 1 + 2**k1 = 2**j1, which holds only for k1 = 0, that is k = 0. Both contradict a != b. So
the value is irrational, never where a rounding changes.

**The enclosure**, with the difference taken exactly, not rounded:

- d is an exact dyadic number. For |d| >= 2**21, an integer d included, 2**d is below 2**-(2**21) and the far
  case takes its place. Below that, an integer d gives 2**d exactly, and otherwise 2**d = e**(d ln 2): Lemma Q's ends
  of ln 2 times d are two dyadic numbers that hold d ln 2, exp rises, and Lemma X at each of them gives an end of
  2**d, in (0, 1];
- log1p at those two ends, as `softplus.md`, The enclosure, gives log1p of a dyadic number in (0, 1];
- the quotient by ln 2, a positive interval over Lemma Q's positive interval, taken at its corners;
- the value is m plus that interval, m exact, each end rounded outward.

Each step holds its value, so the sum holds logaddexp2(a, b). Cancellation where m < 0, the far case
|d| >= 2**21, and the one rounding from one unit interval are `logaddexp.md`'s.

**Integer and bool operands.** Two integer or bool operands give float32 (exactref's choice: PyTorch raises for
them); an integer or bool operand beside a float one gives that array's format F, and a float scalar beside an
integer or bool array gives float32; the integer is read in F (`foundations.md`, Integers read in a floating-point
format, where a float8 F raises TypeError; into a 16-bit F as `foundations.md`, How a number reaches a
16-bit type, reads it, for an integer the same value as through float32), unless `dtype` says otherwise. A Python
float scalar operand's own reading follows `foundations.md`, rule (b). The reference is the function of
the integers themselves (a bool as 0 or 1), and the model reads them as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

One library value, as `logaddexp.md`'s:

    Q of C's precision,    |Q - v| <= c ulp(v),    v = logaddexp2(a, b),

with no exponent limit, rounded into C and then to O, with the same sections of `foundations.md` and the same points,
and with v <= m + 1. At the exact case the model's set S(v) is taken by exact arithmetic on a + 1.

**Where PyTorch's chain differs.** As logaddexp's: where the value is near 0 the last sum cancels, up to 514,470
ulps on the pairs measured; and where the result is small against |a - b| the rounded a - b leaves several units
(float32 (0.00088368403, -9.4435444): 3.2 ulps, with the last step fused or rounded). There `formula` holds
PyTorch and the default reports it as off.

**The normal answer.** fl_O(fl_C(logaddexp2(a, b))), each rounding to nearest even.

## `formula`

PyTorch's logaddexp2 (`BinaryOpsKernel.cpp`, `LogAddExpKernel.cu`), in D_C:

    y = a                                      where a is an infinity and a = b,
    s = fl(a - b),    y = <log1p(exp2(-|s|)) c(1 / ln 2) + max(a, b)>    otherwise,

exp2 and log1p within c ulps in D_C's range, and the last step `<a b + c>` fused or rounded first, as `tanh.md`,
The backward, models it: GCC's NEON code on the Spark's CPU, nvcc, and Metal contract it into one multiply-add,
and clang on the Mac and MSVC do not (on the Spark's CPU, (a, b) = (fl(1e-5), fl(-1.5707964)) gives
0.41859954595565796, the fused value; the rounded product gives 0.41859957575798035). It is a chain of this
library's operations (`subtract`, `exp2`, `log1p`,
`multiply` with the held scalar c(1 / ln 2), `multiply.md`, Held scalars, and `add`), its range measured from the
reference and not joined with it. For float16 and bfloat16 operands the chain runs in float32, with the constant
the float32 value, and is rounded once. Past an overflow of s and at each step it is bounded as `logaddexp.md`'s
`formula` is, with the product by the positive constant bounded at the ends of log1p's range. A kernel whose
power of two is another library call (a `pow`, or an in-kernel exp2) is within the method through `ulps`: its
value is a library value of 2**-|s|.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_a = g / (1 + 2**(b - a)),    grad_b = g / (1 + 2**(a - b)),

summed over the copies that broadcasting made of an operand, as `logaddexp.md`'s. The rest is about one term, for
a.

**The reference.** With k = b - a exact, and a zero g giving a zero of g's sign. First the far case: for |k| >=
2**21, an integer k included, the factor is below every format's smallest step (k > 0) or within less than any
precision of 1 below it (k < 0), as sigmoid's is (`sigmoid.md`, Just inside 1, and far below), and no power is
formed. Below that: for an integer k the factor 1 / (1 + 2**k) is rational, and the term is a quotient of integers,
rounded exactly as `divide` rounds one (`divide.md`, The reference output); k = 0 gives g / 2. For any other k, 2**k
is irrational (a rational 2**(j / n) with n not dividing j would make t**j0, 0 < j0 < n, rational, against the
independence above), and so is the factor: it is enclosed by 2**k's ends as in the forward, 1 / (1 + e) falling as e
rises, each step rounded outward, and rounded once from one unit interval.

**Special values.** PyTorch's formula, grad / (1 + pow(2, other - self)), on exact values by IEEE rules, as
`logaddexp.md`'s: the factor is 1 where b - a is -inf and +0 where it is +inf, and the term is NaN where a and b
are the same infinity.

**The default model** is fl(g D~), with D~ the factor as one library value within c ulps of its exact value with
no exponent limit, joined with the reference; its bounds and its normal answer are `logaddexp.md`'s, with the
factor's range over the boxes [1 / (1 + 2**(b_hi - a_lo)), 1 / (1 + 2**(b_lo - a_hi))]. A box that may hold a
non-finite value has no bound; a stored non-finite operand gives the reference's special value.

**Where PyTorch's backward leaves it.** As logaddexp's: the rounded b - a moves the factor by about |b - a| u
relative to it (g = 1: 2.6 ulps at (0.1, 30)), with the same added cases as logaddexp's. There `formula` holds
PyTorch and the default reports it as off.

**A sum over copies can be rational.** Where an operand was broadcast, the gradient's reference is the exact sum of
the copies' terms g / (1 + 2**k), rounded once. Unlike logaddexp's, such a sum at non-integer differences can be
rational (x = [0], y = [0.5, 1.5], g = [1, -3.5] gives 1 / (1 + 2**(1/2)) - 3.5 / (1 + 2**(3/2)) = -1/2), so its
refinement need not end; a sum that sits on a rounding boundary at the precision cap raises ReferenceUnavailableError.

**`formula`** is PyTorch's backward as written (`derivatives.yaml`), a sequence of tensor operations:

    grad_a = fl(g / fl(1 + pow(2, fl(b - a)))),

the power within c ulps, as the chain of this library's operations `subtract`, `pow` with the scalar base 2
(`pow.md`), `add`, and `divide`, measured from the reference and not joined with it, and bounded as `logaddexp.md`'s
is, past the power's overflow by IEEE rules. For float16 and bfloat16 operands each tensor operation is computed as
that operation is (in float32, a scalar read as float32) and rounded to the tensor's format before the next one
starts, a chain taken step by step.

## Held scalars

`logaddexp2_algorithm(held=H)` is the held pair of `foundations.md` (A scalar parameter, Held pairs): its scalar
operand s, a Python float or a floating-point array of shape () beside a floating-point array with dimensions, is read
as s' = fl_H(s), and the model above, or `formula` with it, runs on x and s'. Its bounds are measured from the
reference at s by Lemma 3, so the tolerance holds the scalar's rounding. An array s's gradient is the backward at (x,
s'), in s's format, with its copy sums. PyTorch's reading is `logaddexp.md`'s: `formula` with H = the operands'
format, covered at 4096 elements and 0.3 as a float64 or float32 operand, in either place.
