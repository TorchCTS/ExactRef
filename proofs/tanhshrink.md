# tanhshrink: proof

`exactref.tanhshrink(x)` is the elementwise

    tanhshrink(x) = x - tanh(x).

This file proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every
implementation of the default model and of the method `formula`, forward and backward, for real floating-point,
integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The compute format is C (precision p_C) and
the output format is O; D_C is the default compute format, the tensor's format in float32 and float64 and float32
for inputs of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at
least float32's precision is its own). `ulps` is c, in units of C's last place, default 1.0001 (tanh's, `tanh.md`).

## The reference output

**The value.** The derivative is tanh(x)**2 >= 0, so tanhshrink rises with x; it is odd, has x's sign, and is 0
only at 0, with |tanhshrink(x)| < |x|. tanhshrink(+-0) is +-0, tanhshrink(+-inf) is +-inf (an infinity less 1), and
NaN gives NaN.

**Never a grid point.** For a dyadic x != 0, tanh(x) is transcendental (`tanh.md`, The reference output), and so is
its difference from the rational x (`foundations.md`, Transcendental values). There is no exact case but 0.

**The enclosure for |x| >= 2**-64.** x is exact and `tanh.md`'s enclosure gives t_lo <= tanh(x) <= t_hi, so

    x - t_hi <= tanhshrink(x) <= x - t_lo,

each end rounded outward. The difference cancels for a small x: tanh's enclosure is relative to tanh(x), about
|x|, and the value is about |x|**3 / 3. So the working precision is
raised by twice the argument's exponent, 2 max(0, -top(x)) bits, at most 128 here, and the enclosure is then
relative to the value: for 0 < x <= 1 the value is at least x**3 / 3 - 2 x**5 / 15 >= x**3 / 5, by the series
below. For |x| >= 1, tanh(x) / x <= tanh(1) < 0.77 and under three bits are lost. Where 2 |x| is
2**21 or more, tanh's enclosure is [1 - 2**-p, 1] in magnitude (`tanh.md`, Just inside 1) and the value's is
[|x| - 1, |x| - 1 + 2**-p], with x's sign.

**The enclosure for |x| < 2**-64** is the series, taken to as many terms as the precision asked for needs. For
|x| < pi / 2,

    tanh(x) = sum over n >= 1 of (-1)**(n - 1) c_n x**(2 n - 1),    c_n = 2 (4**n - 1) zeta(2 n) / pi**(2 n),

the Maclaurin series with its coefficients written through the Bernoulli numbers' zeta form
(|B_2n| = 2 (2 n)! zeta(2 n) / (2 pi)**(2 n)). The c_n are positive rationals, 1, 1/3, 2/15, 17/315, ..., formed
exactly from tanh' = 1 - tanh**2. So

    x - tanh(x) = sum over n >= 2 of (-1)**n c_n x**(2 n - 1) = x**3 / 3 - 2 x**5 / 15 + 17 x**7 / 315 - ...

*The partial sums enclose the value.* zeta falls toward 1, so

    c_(n + 1) / c_n = ((4**(n + 1) - 1) / (4**n - 1)) (zeta(2 n + 2) / zeta(2 n)) / pi**2
                    < (4 + 3 / (4**n - 1)) / pi**2 <= 5 / pi**2 < 0.51.

For 0 < x <= 1 the terms c_n x**(2 n - 1) are positive, each less than 0.51 x**2 times the one before, and go to
0, and their signs alternate. So the value lies between any two consecutive partial sums (Leibniz), and the mirror
holds for x < 0. []

Each partial sum is an exact rational, rounded outward. The enclosure's width is the first term left out, less
than 0.51 x**2 of the last term taken: for |x| < 2**-64 each further term adds more than 128 accurate bits, so
every precision asked for is reached, and the enclosure is refined by taking one more term.

**Rounding it once.** The value is rounded once from one unit interval (`foundations.md`, Transcendental values,
rounded from one unit interval), found by refining either enclosure, whose width goes to 0, and raising
`ReferenceUnavailableError` at the cap.

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

One library value:

    Q of C's precision,    |Q - v| <= c ulp(v),    v = tanhshrink(x),

with no exponent limit, rounded into C and then to O. So a value below C's smallest steps keeps its sign: the model
admits no output of the other sign, where c of C's smallest steps around it would. Every natural chain of tanhshrink
cancels for a small x, so the model that keeps the value is the function as one library value, as `tanh`'s is.

**The model's sections.** tanhshrink rises, and the sections of `foundations.md`, Elementwise library functions
(The model, Uncertain inputs, and The normal answer), hold for it as written, with the enclosure above in Lemma
X's place. Its own points:

- tanhshrink takes both signs, so no value of S(v) is left out;
- |v| < |x|, so, for a C at least as wide as the input's format, a library value passes C's largest value only
  for an |x| within c units of it, where the model's
  overflow case sets the infinity's flag (`foundations.md`, Elementwise library functions, The model, Overflow
  of C);
- over a box the value's interval may cross 0 and span many binades (the value is cubic in a small x), so each
  end is widened at its own binade, as tanh's is (`foundations.md`, Elementwise library functions, Uncertain
  inputs; A library value over a positive range, In a format's range), and Lemma 3 rounds each end to O at its
  own binade;
- a stored value that may be an infinity may give that infinity, and one that may be NaN may give NaN.

**Where PyTorch's chain differs.** PyTorch rounds tanh(x) and then subtracts. For a small x, tanh(x) is x to
within a few units of its last place, so the difference is 0 or a few units of x, where the value is about
x**3 / 3. There `formula` holds PyTorch and the default reports it as off.

**The normal answer.** fl_O(fl_C(tanhshrink(x))), each rounding to nearest even.

## `formula`

PyTorch's tanhshrink (`torch/nn/functional.py`, `input - input.tanh()`), in D_C:

    T = tanh(x) within c ulps of its exact value,    y = fl(x - T),

as the chain of this library's operations `tanh` and `subtract`, its range measured from the reference and not
joined with it. tanh's range is its bounds over x (`tanh.md`), and the difference is `subtract`'s on x and that
range. At x = +-inf it is an infinity less +-1, that infinity. PyTorch's composite is two tensor operations, each
with its output in the tensor's format, so for float16 and bfloat16 inputs T is rounded to the tensor's format
before the subtraction, `formula`'s 16-bit rule.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g D,    D = tanh(x)**2.

**The reference.** `tanh.md`'s enclosure of tanh(x), squared, each end rounded outward (the square of a positive
interval, relative to the value), times g, rounded once from one unit interval (a zero g gives a zero of g's sign at
x != 0): for a dyadic x != 0, D is the square of a transcendental number and so transcendental. D(0) = 0, so the
gradient at a zero x is 0 for a finite g != 0 (NaN for an infinite g, as PyTorch's g - g gives; a zero g gives a
zero of g's sign by the shared rule, either zero accepted): the reference is +0,
PyTorch's g - g, and a -0 there (g times 0 for a negative g) is the other zero, which `covers()` accepts as at a tie
of zeros (`foundations.md`, Zeros of opposite sign at a
tie). Where 2 |x| is 2**21 or more, D is within less than any precision of 1 below it, enclosed by [1 - 2**(1 - p),
1].

**Special values.** At x = +-inf, D = 1 and the gradient is g. NaN gives NaN. A box that may hold a non-finite
value has no bound; a stored non-finite x gives the reference's special value.

**The default model** is fl(g D~), with D~ the derivative as one library value within c ulps of its exact value
with no exponent limit; the product is rounded in C, then to O. It is joined with the reference (`foundations.md`,
A chain's range holds the reference).

- D is even and rises with |x|, so over x's box it lies in [D(a_lo), D(a_hi)], with [a_lo, a_hi] the range of
  |x| (a_lo = 0, where D = 0, for a box that holds 0).
- D~ lies in that range widened by c units of each end's own binade (`foundations.md`, A library value over a
  positive range, including its power-of-two case) and narrowed to the values of C's precision (`foundations.md`, A
  library value over a positive range); a lower end 0 stays 0.
- g D~ over the box of g and D~'s range is taken at two corners per end, as D~ >= 0 (`foundations.md`, A step at
  the corners of its inputs' ranges); Lemma 1 widens it for the rounding in C, and Lemma 3 gives the bounds.

The normal answer is D rounded once to nearest even at C's precision with a 20-bit exponent field, then fl(g D)
in C and the rounding to O.

**`formula`** is PyTorch's backward of its composite: the subtraction passes g to x and -g to tanh's output, and
tanh's backward runs on the forward's stored T,

    B = fl(-g <-T T + 1>),    grad_x = fl(g + B),

`<a b + c>` fused or rounded first, as `tanh.md`, The backward, models it. It is the chain of this library's
operations, tanh's backward with the gradient -g and then `add`, measured from the reference and not joined with
it. For a small x, T T is at most half the unit just below 1 (2**-(p_C + 1), with p_C the precision the factor is
rounded in), the
factor rounds to 1, and g + B is exactly 0 where the value
is about g x**2: there, where g x**2 does not round to zero in O, the default reports PyTorch as off and this method
holds it. For float16 and bfloat16
inputs, on the forward's T as stored in that format, `formula`'s 16-bit rule takes tanh's backward as one kernel:
the factor and the product B computed in float32 (the factor fused or rounded) and B stored in the format, then
the add in the format. That is the CPU's and MPS's kernel (`BinaryOpsKernel.cpp`, `ActivationKernel.metal`).
CUDA's `tanh_backward` rounds each of its own steps to the format instead, which is the method with `compute=` the
tensor's format; the two differ (by the source, not measured: float16 x = 0.1444091796875, stored T = 1175/8192,
g = 1.875 gives 0.0390625 on the CPU, where `compute=`'s chain gives only 0.0380859375 for both values of T within
`ulps`, and the reference is 0.0385640137).
