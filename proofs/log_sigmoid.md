# log_sigmoid: proof

`exactref.log_sigmoid(x)` is the elementwise

    log_sigmoid(x) = log(1 / (1 + e**-x)) = -log(1 + e**-x) = min(x, 0) - log1p(e**-|x|).

This file proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every
implementation of the default model and of the method `formula`, forward and backward, for real floating-point,
integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The compute format is C (precision p_C) and
the output format is O; D_C is the default compute format, the tensor's format in float32 and float64 and float32
for inputs of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at
least float32's precision is its own). `ulps` is c, in units of C's last place, default 1.0001 (log1p's, the larger of
the two library functions' defaults).

## The reference output

**The value.** log_sigmoid(x) = -L(-x) with L(t) = log(1 + e**t), softplus's function (`softplus.md`). L is
positive and rises, so log_sigmoid is negative and rises with x. log_sigmoid(+-0) = -log 2. At x = -inf the value
is -inf, and at x = +inf it is -0, the limit from below, as softplus(-inf) is +0 (PyTorch's 0 - log1p(0) is +0
there, the other zero). NaN gives NaN.

**The two forms are one value.** 1 + e**-x = e**-x (1 + e**x), so -log(1 + e**-x) = x - log(1 + e**x). For
x >= 0 the first is 0 - log1p(e**-|x|), and for x < 0 the second is x - log1p(e**-|x|).

**The enclosure** is `softplus.md`'s enclosure of L at t = -x, negated, each end rounded outward:

- x >= 0: the value is -log1p(e**-x), e**-x by Lemma X;
- x < 0: the value is x - log1p(e**x), a negative x less a positive term, so nothing cancels;
- log1p(e) of a dyadic e in (0, 1] as `softplus.md`, The enclosure, gives it;
- |x| >= 2**21: for x > 0 the value is negative and above -e**-x, below every format in magnitude, and one point
  beyond every format stands for it, negative (`foundations.md`, Elementwise library functions, Far outside the
  format); for x < 0 it lies in (x - e**x, x) with e**x < 2**-(2**21), enclosed by [x - 2**(top(x) - p), x] at
  every precision p asked for.

Each of these holds the value: Lemma X's ends hold e**-|x|, log1p rises, so its enclosures at those ends hold
log1p(e**-|x|), and the difference of an exact x and an interval holds the difference.

**Never a grid point.** Suppose log(1 + e**-x) were an algebraic number a for a dyadic x. a is not 0, as
1 + e**-x > 1. Then e**a - e**-x - e**0 = 0. For x != 0 the exponents a, -x, and 0 are distinct algebraic numbers
(a = -x would give 1 = 0), which the Lindemann-Weierstrass theorem excludes (`foundations.md`, Transcendental
values, Sums of exponentials). For x = 0 it reads e**a = 2 with a != 0 algebraic, which Lindemann's theorem
excludes. So the value is transcendental at every finite x, there is no exact case, and the value is rounded once
from one unit interval (`foundations.md`, Transcendental values, rounded from one unit interval), raising
`ReferenceUnavailableError` at the cap.

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

log_sigmoid(x) = -softplus(-x) with beta = 1: one function, so one default. The model is softplus's default model
at -x (`softplus.md`, The default model), negated:

    E~ = exp(-x) within c ulps of e**-x,    L~ = log1p(E~) within c ulps of log1p(E~),    y = -fl(L~),

E~ and L~ with no exponent limit, the rounding in C (softplus's fl(L~ / beta) at beta = 1), the negation exact,
then the rounding to O. It is joined with the reference. An implementation built on softplus's default is one of
its implementations.

**It keeps the value.** No step subtracts. For x > 0, E~ is small and log1p(E~) is about E~, relative to it: both
library values are relative to their own exact values at any exponent, so the value, about -e**-x, is kept to its own
unit. For x <= 0, e**-x >= 1 and a relative change d of E~ moves log1p(E~) by at most d E / (1 + E), about c units of
L at x = 0 and less below it, as `softplus.md`, The bounds, shows; L~ adds c units of L.

**The bounds** are `softplus.md`'s at t = -x and beta = 1, negated, with the ends exchanged: L~'s range over the
box [-x_hi, -x_lo], Lemma 1 for the rounding in C, and Lemma 3 for the rounding to O. The range is joined with the
reference (`foundations.md`, A chain's range holds the reference). A box that may hold a non-finite value has no
bound; a stored non-finite x gives the reference's special value.

**Where PyTorch's kernel leaves it.** PyTorch computes min(x, 0) - log1p(exp(-|x|)) in D_C's range.

- For x < 0 it computes fl(x - log1p(exp(x))): another pair of library calls, at x and not at -x, and one more
  rounding, the difference's. That is not the default's chain, and it can leave the default for a small negative
  x: in float32 at x = -0x1.664f3ap-2, with both calls correctly rounded, it gives -14819822 units of 2**-24,
  where the default reaches only -14819823 and -14819824. It is about 2.1 ulps from the exact value in the worst
  case for -0.43 < x < 0.
- For x > 0 its value is -log1p(E'), E' its exp(-x). While E' is a normal number of D_C that is the default's
  chain. Past x = 87.34 in float32 E' is subnormal, within c of D_C's smallest steps, not of the value's own
  unit, and the output is up to 1.5 ulps from the exact value, more than the default's bounds allow. That
  figure is measured, not derived: the maximum of the exhaustive float32 run, 1.5000 ulps at x = 101.4071 on
  every CPU (PyTorch 2.15.0 on the macOS and Linux arm64 CPUs, 2.14.1 on the Windows x86 CPU).

There `formula` holds PyTorch and the default reports it as off.

**The normal answer** is softplus's at -x and beta = 1, negated: E rounded once to nearest even at C's precision
with a 20-bit exponent field, L = log1p(E) rounded there, then -fl(L) in C and the rounding to O (where e**-x passes
even that field, L is log1p(e**-x) itself rounded, as `softplus.md` says).

## `formula`

PyTorch's log_sigmoid (`Activation.cpp`, `ActivationLogSigmoidKernel.cu`, `ActivationKernel.metal`), in D_C:

    y = fl(min(x, 0) - log1p(exp(-|x|))),

exp and log1p within c ulps in D_C's range (exp(-|x|) falling into the subnormal values and to 0 as the kernel's
does), as a chain of this library's operations (`exp`, `log1p`, and `subtract`), its range measured from the
reference and not joined with it. For float16 and bfloat16 inputs the chain runs in float32 and is rounded once.
No step overflows: exp(-|x|) lies in [0, 1] and log1p of it in [0, log 2]. exp's range comes from exp's bounds
over -|x|, bounded at the ends of |x|'s range; log1p takes its bounds on an earlier result holding that finite
range (`foundations.md`, A step on a value's finite range); and the difference is bounded at the corners of
min(x, 0)'s and log1p's ranges (`foundations.md`, A step at the corners of its inputs' ranges). At x = +inf the
chain is 0 - log1p(0) = +0, and at x = -inf it is -inf.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g D,    D = 1 - sigmoid(x) = sigmoid(-x) = 1 / (1 + e**x).

**The reference.** sigmoid's enclosure at the exact -x (`sigmoid.md`, The reference output), times g, rounded once;
a zero g gives a zero of g's sign. D is positive, so there is no sign to decide, and it is transcendental for a
dyadic x != 0 (`sigmoid.md`); D(0) = 1/2 exactly, so the gradient at a zero x is the exact g / 2. For x >= 2**21, D
is below every format's smallest step with any g of a format, and a point there stands for it; for x <= -2**21, D is
within less than any precision of 1 below it, enclosed by [1 - 2**-p, 1] (`sigmoid.md`, Just inside 1, and far
below).

**Special values.** PyTorch's formula on exact values by IEEE rules: at x = +inf its factor is +0, so the gradient
is a zero of g's sign (NaN for an infinite g); at x = -inf the factor is 1 and the gradient is g. NaN gives NaN.

**The default model** is softplus's backward default at -x (`softplus.md`, The backward), so that one function
has one default in the backward too:

    grad_x = fl(fl(g E~) / fl(E~ + 1)),    E~ = exp(-x) within c ulps of e**-x,

E~ and the two inner roundings with no exponent limit, the quotient rounded in C, then the rounding to O. It is
joined with the reference. It never cancels, and its bounds and its normal answer are `softplus.md`'s at t = -x,
over the box [-x_hi, -x_lo]: at a value the sequence's own values, over a box sigmoid at E~'s ends with each inner
rounding's relative error, and g sigmoid(-x) times [1 - f, 1 + f] where g's box holds 0. A stored non-finite x gives this file's special values (g at x = -inf, where
softplus's own formula at t = +inf is NaN), and a box that may hold a non-finite value has no bound.

**Where PyTorch's backward kernel leaves it.** The kernel is another sequence (below): it takes b = exp(-|x|),
forms q = b / (1 + b), and for x < 0 subtracts, 1 - q. For x >= 0 it rounds q before the product with g, fl(g q),
where the default rounds g b first and divides after, and the default's bounds at a value are its own sequence's
values exactly, so the kernel's output lies a step outside wherever the two orders round apart: 31,122 of 262,144
float32 gradients on the macOS CPU in `logit.md`'s example (PyTorch 2.15.0), all at x > 0 (at x = 9.743248 with g
= 1.6585226 the kernel gives 9.733232582e-05 and the reference is 9.733231855e-05). For a small negative x the
subtraction adds a rounding and q's own errors are of the result's size, and past |x| = 87.34 in float32 b is
subnormal, within c of D_C's smallest steps. `formula` holds the kernel everywhere.

**`formula`** is PyTorch's backward as written (`Activation.cpp`, `ActivationLogSigmoidKernel.cu`), in D_C:

    b = exp(-|x|),    q = fl(b / fl(1 + b)),
    grad_x = fl(g fl(1 - q))    (x < 0),        grad_x = fl(g q)    (x >= 0),

with exp within c ulps in D_C's range, as a chain of this library's operations (`exp`, `add`, `divide`,
`subtract`, and `multiply`), measured from the reference and not joined with it. The source writes the factor as
max_deriv - sign q with max_deriv = 1 and sign = 1 for x < 0, and max_deriv = 0 and sign = -1 otherwise; 0 + q is q
exactly. S = fl(1 + b) rises with b and is bounded at the ends of b's finite range. q = fl(b / S) has b in both of
its slots and is not monotone in b: where fl(1 + b) steps up between two neighbouring values of b, the larger b
gives the smaller q. So q is bounded with b and S taken as independent, each in its range, at the corners
(`foundations.md`, A step at the corners of its inputs' ranges): least at (b_lo, S_hi) and greatest at
(b_hi, S_lo), as b >= 0 and S >= 1; every pair an implementation forms lies in that box. fl(1 - q) falls as q
rises and is taken at q's two ends, and the products with g at the corners. Metal's kernel computes the same
steps. The branch is taken per element from x's range, and a box of x that holds 0 takes the hull of both
branches, as `softplus.md`'s `threshold` does for its two.

For float16 and bfloat16 inputs the steps run in float32 and are rounded once. CUDA's and Metal's kernels compute b
there; the CPUs' kernels read the b their forward stored, which is rounded to the tensor's format. Here, by
exception, only that stored exp(-|x|) is rounded to the tensor's format and the later steps stay in float32:
`log_sigmoid_algorithm(formula=True, stored="format")` names it. It is not `compute=`, which elsewhere means every
step in the format. `stored="format"` needs `formula=True` and raises `ValueError` without it or together with
`compute=`, affects the backward only, applies wherever the default compute format is not the tensor's format (the
16-bit and 8-bit formats), and changes nothing where it is.
