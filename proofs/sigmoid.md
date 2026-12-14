# sigmoid: proof

`exactref.sigmoid(x)` is the logistic function 1 / (1 + e**-x), elementwise.
This file proves that its reference output is the exact value rounded once,
and that `tolerance()` bounds every implementation of its model, for real,
integer, bool, and complex inputs.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place, for the model's exponential; its default is exp's, 1
(`exp.md`).

## The reference output

For a finite x != 0 of a binary format,

    sigmoid(x) = 1 / (1 + e),    e = exp(-x),

a nonconstant rational function of the transcendental e, so it is
transcendental (`foundations.md`, Transcendental values). So it is never
where a rounding changes, and the reference is its one rounding to O from
one unit interval at P + 2 bits, P = max(precision of O, 128). 1 / (1 + e)
falls as e grows, so Lemma X's ends e_lo <= e <= e_hi at p + 3 bits give
1 / (1 + e_hi) and 1 / (1 + e_lo), each sum and quotient rounded outward at
p + 8 bits (`logistic_ends`). `rounded` holds the rounding and `exact` the
interval. sigmoid(0) = 1/2 exactly, for a zero of either sign.

**Special values.** sigmoid(+inf) = 1 exactly, sigmoid(-inf) = +0, and
sigmoid(NaN) = NaN.

**Integer and bool inputs.** As exp's: float32 unless `dtype` says
otherwise, and the reference is the function of the integer itself.

**Just inside 1, and far below.** For a large x the value is within less than
any precision of 1 and below it, and is rounded from the unit interval that
ends at 1, as tanh's is (`tanh.md`, Just inside 1); for x >= 2**21 the kernel
takes [1 - 2**-p, 1] itself. For x <= -2**21 the value is below exp(x) and
below every format's smallest step, and the kernel puts a point there in its
place (`foundations.md`, Elementwise library functions, Far outside the
format).

## The model

Every implementation measured computes three steps, each in C (PyTorch's
CPU and CUDA kernels reproduce them bit for bit on every float32 value):

    t = a library exponential of -x,    |t - exp(-x)| <= u ulp_C(exp(-x)),
    s = fl_C(1 + t),
    y = fl_C(1 / s),

and the output is fl_O(y). Each rounding may be left out, as every model
rounding (`foundations.md`, Notation and Lemma V), and each rounding to
nearest takes either tie rule. Where t passes C's largest value it is an
infinity, s is an infinity, and y is +0: for x below about -88.7 in float32
the model's output is 0, though the exact value is a positive subnormal
number, and PyTorch returns that 0.

**The bounds.** y falls as s grows, s grows with t, and every rounding is
monotone. So over the values t may take, a run of neighbouring values of C from
t_lo to t_hi together with exp(-x) itself (`foundations.md`, Elementwise
library functions, The model), the greatest output comes from the least t, the
least of 1 + t and its rounding, and the greatest of the reciprocal and its
rounding; the least output from the greatest of each. The kernel forms those
two sums (`sum_end`) and gives each reciprocal, as it is and as C rounds it
with either tie rule, to the final rounding (`add_reciprocals`). Where t is
exp(-x) itself and its sum is left unrounded, that reciprocal is sigmoid(x)
itself, given as the dyadic that rounds as sigmoid(x) does in C and in O
(`add_sigmoid`): the kernel holds exp(-x) only as such a dyadic for exp's
roundings, and 1 over one plus it need not round as sigmoid(x) does, so the
range would miss the reference where u < 1 puts every library value on one side
of exp(-x). The finite range is the hull of their roundings to O, and the
tolerance the larger distance from the reference to its ends, both exact. It is
the exact worst case over the model's implementations. No exponential is below
zero, so a t_lo that u ulp_C puts at or below zero gives t = 0 and y = 1.

**Overflow and flush.** Where t_hi, or a value past C's largest one within
u units of exp(-x), is not finite, y = +0 is added (NaN in a C without an
infinity). With `flush_to_zero`, a t below C's smallest normal number may be
zero, which gives y = 1, and a reciprocal below it may be zero.

**Integer inputs.** As exp's: the conversion to float32 is made or left
out.

## Uncertain inputs

An input that is an earlier result is any value in [x_lo, x_hi]. exp(-x) then
lies in [exp(-x_hi), exp(-x_lo)], each end by Lemma X rounded outward, and the
library function's values within u units of it, each end widened at its own
binade (`foundations.md`, Elementwise library functions, Uncertain inputs), cut
at zero. Where a library value may pass C's largest value it is an infinity,
whose reciprocal is +0: the lower end of the output is 0, and the finite values
of t end at C's largest value. The sum 1 + t and the reciprocal are taken on
intervals, each end widened by Lemma 1 for a correct rounding at its own
binade, the rounding being monotone (`foundations.md`, Lemma 1, One rounding at
each end), and Lemma 3 gives the bounds. Each end is widened at its own binade
because the interval of t may span many: at the larger end's binade alone, the
overflow of the upper end would leave the lower end without its widening, and
sigmoid over [-140, -60] in float32 would miss the value one step above
sigmoid(-60) that an exponential one step below exp(60) gives.

Every value the model gives lies in [0, 1], and the range is held there:
t >= 0, so 1 + t >= 1, and its rounding to C is at least 1, 1 being a value
of C and the rounding monotone; so 1 / s <= 1, and its rounding, and the
output's, is at most 1 and at least 0, whether each is made or left out.
The widenings alone would pass 1 where the box reaches the values next to
it (sigmoid over [20, 100] in float32 would reach 1 + 2**-23), and Lemma
3's widening for the final rounding would take a lower end at 0 below it:
where it does, the lowest output is 0, and the tolerance is measured again
to it, as for exp. A stored -inf gives +0 and a
stored +inf gives 1: the range is widened to hold them. A stored NaN may
give NaN.

## The normal answer

The model with every rounding made, each to nearest with ties to even, on
the input's normal value:

    fl_O(fl_C(1 / fl_C(1 + fl_C(exp(-x))))),

with fl_C(exp(-x)) the exponential correctly rounded, an infinity where it
overflows (the answer is then +0). It is one of the model's
implementations, so it lies within the tolerance.

## The backward

With the output gradient g and s = sigmoid(x),

    grad_x = g s (1 - s) = g e / (1 + e)**2,    e = exp(-|x|).

For finite g != 0 and x != 0 it is transcendental, as tanh's gradient is
(`tanh.md`, The backward), and the reference is its one rounding from one
unit interval of the same enclosure, with e = exp(-|x|) and without the
factor 4. At x = 0 the factor is 1/4 and the gradient is g / 4 exactly. For
|x| >= 2**21 the kernel puts a point below every format's smallest step in
the value's place. Integer inputs have no gradient.

**Special values.** PyTorch's formula, (grad * (1 - result)) * result, by
IEEE rules on exact values, with result = sigmoid(x): at x = +inf the
result is 1 and 1 - result is +0; at x = -inf the result is +0. Either way
the factor is +0, and the table is tanh's (`tanh.md`, The backward).

**The model.** PyTorch computes (grad * (1 - result)) * result on the
forward's stored result, each of the three operations rounded. The model is
those operations, by `subtract` and `multiply`, on the forward's result read
by its finite range, each at the corners of its inputs' ranges (result and
1 - result are at least 0; `foundations.md`, A step at the corners of its
inputs' ranges), the two before the last kept in the default compute format
(`tanh.md`, The backward: the 16-bit formats). The range is measured from
this gradient's own reference (Lemma 3) and holds it, and over earlier
results' boxes the exact gradient rounded once at each of their values
(`foundations.md`, A chain's range holds the reference). The normal answer
is the chain's.

## Complex inputs

`foundations.md`, Elementwise library functions, Complex inputs, states what
the six functions share.

**The two parts.** With e = exp(-z) = E (cos y - i sin y), E = e**-x,
X = 1 + E cos y, and D = X**2 + (E sin y)**2 = 1 + 2 E cos y + E**2,

    sigmoid(z) = X / D + i E sin y / D.

For x != 0 and y != 0 both parts are irrational: a rational real part q
would make (1 - q) e**0 + (1/2 - q)(e**(-x + i y) + e**(-x - i y))
- q e**(-2 x) vanish, with four distinct exponents and coefficients that are
not all zero (`foundations.md`, Sums of exponentials), and likewise the
imaginary part. On the imaginary axis the real part is 1/2 exactly
((1 + cos y) / (2 + 2 cos y)) and the imaginary part tan(y / 2) / 2. On the
real axis the real part is the real function and the imaginary part +0 for
either sign of y, as PyTorch's division gives it. For x above 64 the real
part is 1 less the offset E (cos y + E) / D; for x >= 2**21 it is 1 plus an
offset below 2**-LIMIT on the side away from cos y's sign, and for
x <= -2**21 both parts are below every format, with cos y's and sin y's
signs.

**Special values.** PyTorch's division on exp's special values:
sigmoid(+inf + i y) = 1 + i 0 for every y; sigmoid(-inf +- i 0) = +0 + i 0;
every other point with a part that is not finite gives NaN + i NaN.

**The standard model**: w = exp's model at -z; s = (fl(1 + w_re), w_im); 1 / s
by c10's division, Smith's method: with P the larger and q the smaller part of
s, rat = fl(q / P), den = <q rat + P>, and the parts 1 / den and -rat / den,
the second as a product with the rounded reciprocal. Where either part may be
the larger, both branches are taken. The normal answer (`foundations.md`,
Elementwise library functions, Complex inputs, The normal answer) is exp's
normal sequence at -z, s = (fl(1 + w_re), fl(0 + w_im)), and c10's division of
1 + 0i by s with every step rounded, as `log1p.md` writes it.

**`scaled`** has (c, -d) / <c c + d d> for s = (c, d), CUDA's (libc++'s
division scaled by a power of two, which is exact). **`divided`** is Smith's
method with the second part by a division, MPS's, over Metal's exp (`exp.md`,
products) and with Metal's special values (`foundations.md`, Elementwise
library functions, Complex inputs, Metal's special values). **`fused`** is the
standard sequence over `exp.md`'s `fused` exponential, the Windows CPU's.

**Past exp's overflow.** Where a part of w is certainly an infinity
(`foundations.md`, Elementwise library functions, Complex inputs, Infinities),
so is that part of s, and 1 + inf stays one. c10's division and Smith's method
then give (0, 0) where the other part is finite (the ratio is a zero, the
denominator an infinity), and NaN where both parts are infinite: no bound
there. `scaled` gives NaN for an infinite part (an infinity over an infinity):
no bound; for finite parts where c c, d d, or their sum is certainly past the
format the denominator is an infinity and the parts are (0, 0). Smith's method
likewise gives (0, 0) where its denominator <q rat + P> is certainly past the
format with both parts of s finite (x near -88.5 in float32, -709 in float64,
with both parts of w large); where a step may pass the format and may not,
there is no bound.

**The backward.** grad_z = grad conj((1 - s) s) with s = sigmoid(z). The
factor (1 - s) s is e / (1 + e)**2 with e = exp(-z), even in z, and is
enclosed with |x| (`factor_parts`); off both axes its parts are irrational
(quotients of sums of exponentials), and on an axis it is real, with an
imaginary part that is +0 by the formula, whose conjugate is -0. The
gradient is the complex product of grad and that multiplier, as exp's
(`exp.md`, Complex inputs, The backward), and at a point that is not finite
the formula on the forward's special value. For |x| >= 2**21 the multiplier
is held as exp's far multipliers are, with the scale E = e**-|x| and the
ratio parts (cos y', sin y') of e's conjugate, y' = y for x > 0 and -y for
x < 0 (`factor_parts` takes e at |x|): e / (1 + e)**2 is e (1 + r) with
|r| <= (2 E + E**2) / (1 - E)**2 < 3 E, so each part of the gradient is E times
that part of grad (cos y' + i sin y'), plus at most 3 E |g| < 2**-LIMIT, and
has its sign once that part's enclosure is at least 2**-LIMIT in magnitude; it
is below every step. The model is `subtract` and
`multiply` on the forward's result, then the conjugate, in the formula's
order (PyTorch's `sigmoid_backward`).
