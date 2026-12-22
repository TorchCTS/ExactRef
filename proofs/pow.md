# pow: proof

`exactref.pow(x, y)` is the elementwise power x**y (`torch.pow`), with
broadcasting, for real, integer, and complex operands; either may be a
scalar. This file proves that its reference outputs are the exact values
rounded once, and that `tolerance()` bounds every implementation of its
model.

Every statement below is about one element, whose inputs are written x and y (z
and w for complex ones). The compute format is C and the output format is O.
`ulps` is c, in units of C's last place (`foundations.md`, Elementwise library
functions), default 1.

## The reference output

**The value.** For finite x != 0 and y, x**y is real for x > 0, and for
x < 0 only at an integer y, where it is (-1)**y |x|**y. Lemma P2
(`foundations.md`) classifies |x|**y: past every format (stored with its
out-of-range mark, and rounding by its sign and the direction alone), an
exact dyadic (rounded as any exact value), an exact rational with an odd
denominator (rounded exactly, as divide rounds its quotients: neither a
grid point nor a midpoint, so no tie), or an irrational value, rounded once
from strict enclosures refined until both ends round alike, as erf's is
(`erf.md`, Rounding it once). pow(4097, 2) is a float32 tie, rounded to
even; pow(66049, 1.5) = 257**3 exactly.

**Special values**: the mathematics where it decides,
and C's pow (Annex F) where it does not.

| x | y | x**y |
|---|---|---|
| any, NaN included | +-0 | 1 |
| 1 | any, NaN included | 1 |
| NaN, or y NaN | | NaN |
| x < 0, -inf included | a finite non-integer | NaN (no real power; Annex F: +inf and +0 at -inf) |
| \|x\| < 1, +-0 included | +inf | +0 |
| \|x\| > 1, +-inf included | -inf | +0 |
| 0 <= x < 1 | -inf | +inf |
| x > 1, +inf included | +inf | +inf |
| -1 | +-inf | NaN (Annex F: 1) |
| x < -1, -inf included | +inf | NaN (Annex F: +inf) |
| -1 < x < 0 | -inf | NaN (Annex F: +inf) |
| +-0 | y > 0 | +-0 for an odd integer y, else +0 |
| +-0 | y < 0 | +-inf for an odd integer y, else +inf |
| +inf | finite y != 0 | +inf for y > 0, +0 for y < 0 |
| -inf | a finite integer y != 0 | -inf or -0 for an odd y, +inf or +0 for an even one |

At an infinite y the limit exists where |x**y| tends to 0 or to +inf with a
settled sign; where the sign of x**y alternates along the integers it does
not, and the value is NaN. x**0 = 1 and 1**y = 1 hold for every value of the
other operand; 0**0 = 1 is the algebraic definition the binomial theorem and
power series use. The signs of zeros and infinities, where the mathematics
gives only the magnitude, are Annex F's. PyTorch's Annex F values where this
table says NaN are reported as off.

**Integer operands** give the integer power, as PyTorch's `powi`: the exact
power, then the integer convention's wrapping (`overflow=` wraps by
default, saturates, or raises). A negative exponent's value 1 / x**n is not
an integer, so an integer output holds it truncated toward zero: 1 for
x = 1, +-1 for x = -1, and 0 otherwise. 0 ** (negative integer), where 1 / 0
has no value, is 0, PyTorch's convention. A negative integer scalar exponent
with an integer tensor raises, as in PyTorch. A power whose |x| has b bits
with n b above 256 is above 2**128, past every integer format, and is not
formed: its wrapped value is pow(x, n, 2**bits), and its exact entry comes
from an enclosure of |x|**n kept to 256 bits by squaring, each product
rounded down for the lower end and up for the upper (a power of two
exactly), entered by its out-of-range mark past 2**(2**20). With
|x| = c 2**t (c odd), c**n is odd and longer than 129 bits, neither a
128-bit value nor a midpoint between two, so where the ends round to
nearest to one 128-bit value it does too; where they round apart, the
squaring is redone at 512 and then 1024 bits, and pow raises
`ReferenceUnavailableError` if they still do.

**Mixed operands.** An integer array beside a floating-point operand is
converted to the floating-point arrays' promoted format (float32 beside
scalars only), as PyTorch promotes; the reference is the power of the
integers themselves. A scalar is taken by its value: an int in
[-2**63, 2**64 - 1] beside a real array (held in a 64-bit integer format
where no binary format of at most 64 bits holds it, such as 2**62 + 1), and
otherwise one that a binary format of at most 64 bits holds exactly. Any
other scalar raises OverflowError: beside a real array an int past that
range that no such format holds (2**100 + 1), and beside a complex array an
int that none holds (2**62 + 1). PyTorch takes every int in
[-2**63, 2**64 - 1] and raises past it.

## The model, uncertain inputs, and the normal answer

The model is one library function of the pair: x**y within c ulps of its exact
value in C, then the rounding to O. The sections of `foundations.md`,
Elementwise library functions (The model and The normal answer), hold for it as
written, with Lemma P2's classes in Lemma X's place (an exact value is its own
point; a class-1 value a point past every format), and each operand's readings
(an integer operand converted to the floating-point format first or not, as
Mixed operands says, with flush a subnormal one read as zero) taken in every
combination. SLEEF's and the C libraries' powf are within c = 1.

**An exponent +-0.** x**+-0 = 1 is a special value (the table's first row),
and C's pow returns it exactly for every x, the infinities and NaN
included (C99 F.9.4.4): the library's power there is 1 itself, not a value
within c ulps of it. A reading of y that is +-0 (with flush, a subnormal y
read as zero included) gives 1 alone, which every format holds exactly, at
every reading of x. A fixed y = 0 over a box gives the same 1 (Uncertain
inputs), so a box's bounds and those at its stored point agree. The same
holds for every use of this model, among them `formula`'s inner
pow(x, y - 1) at y = 1.

**A scalar exponent of 0.5 or -0.5.** PyTorch's scalar path takes sqrt and
rsqrt there, which give -0 and -inf at x = -0, where the reference gives +0
and +inf. These are signs of a zero and an infinity, as divide's bounds
allow the other infinity's sign at a negative-zero divisor, so the bounds
take both. With a tensor exponent PyTorch follows C's pow, and they do not.

**Uncertain inputs.** Earlier results' boxes [x] and [y] (an integer operand's
box first widened by its conversion, below) are bounded where [x] lies in x >
0. There x**y is monotone in x for each y (rising for y > 0) and in y for each
x (rising for x > 1), so its least and greatest values over the boxes lie at
their four corners: each corner is enclosed (a corner past every format above
gives no bound; one below is (0, 2**-(2 LIMIT))), and the hull is widened by c
ulps, each end at its own binade: the library's values over the hull lie
between the lowest of v - c ulp_C(|v|) there and the highest of v + c
ulp_C(|v|) (`foundations.md`, A library value over a positive range, In a
format's range), each snapped inward to C's grid (Lemma 1). Every range below
is widened the same way, so a box's lower end is not moved by an ulp of its
upper end's binade.

A fixed y = 0 (a point: no radius and no mark) gives 1 alone at every
base, with no widening: x**0 = 1 is a special value for every x, NaN and the
infinities included (An exponent +-0), so the library's power is 1 there,
and the bound holds whatever [x] is, even where it has no bound or its
stored value may not be finite.

**An integer operand's conversion.** An integer operand's box [l, h] (a
point l = h where it has no radius) is read as each of its values v, and as
v converted to the floating-point format F to nearest even, RN(v) (Mixed
operands). Let RD and RU round down and up to F. RD(v) <= v <= RU(v), and
RN(v) is RD(v) or RU(v); all three are monotone in v. So for v in [l, h],
RD(l) <= RD(v) <= min(v, RN(v)) and max(v, RN(v)) <= RU(v) <= RU(h): the
readings lie in [RD(l), RU(h)], a point where F holds l = h. Past F's
largest value M, below the threshold where RN overflows, RN(v) is M, so an
RU(h) that is not finite is replaced by h itself (RN(v) <= M < h), and
likewise an RD(l) by l. Where some |v| reaches that threshold, RN(v) may be
an infinity, and there is no bound. So an integer exponent array that F
holds exactly, such as int32 2, 4, or -1, is the fixed exponent a float
array of the same values is, and takes the bounds below.

At a fixed y != 0, a box [x] = [l, h] below 0 (h < 0) is the mirror of
[|h|, |l|], which lies in x > 0. For an integer y, x**y = (-1)**y |x|**y,
and |x|**y is monotone in |x| (rising for y > 0, falling for y < 0), so
|x|**y over the box lies between its values at |h| and |l|, each enclosed
as a corner above (one past every format above gives no bound) and the
range widened by c ulps: [|h|**y, |l|**y] for an even y > 0 and
[|l|**y, |h|**y] for an even y < 0, and for an odd y those ranges negated,
[-|l|**y, -|h|**y] and [-|h|**y, -|l|**y]. The library's power is within c
ulps of (-1)**y |x|**y, and ulp_C(-v) = ulp_C(v), so for an odd y its values
are the negations of those around |x|**y, and the widened range is the
mirrored one's, negated. Any other y has no real power at any x < 0: every
value of the box gives NaN, and the bound is NaN alone.

A box reaching 0 (l <= 0 <= h) at a fixed y > 0 is bounded too, as |x|**y
rises from 0 on each side of 0: an even integer y gives
[0, max(|l|, h)**y], an odd one [-|l|**y, h**y], and any other y [0, h**y]
with NaN where l < 0 (no real power), each end enclosed and the range
widened by c ulps. A range that starts at 0 (an even or non-integer y, or
l = 0) holds no exact value below 0, but the library's power is a value
within c ulps of its exact value with no rule on its sign, so at a tiny
|x|**y it may lie below 0, as it may at a point: at c = 4, the float64
5e-324**2 may give -1.5e-323. The lower end is therefore the library's
lowest value over the box, not 0. x = 0 gives 0 itself (a special value),
and every other x the box holds is a value of x's format (Results as
inputs), so |x| is at least that format's least positive value q (1 for an
integer x) and |x|**y lies in [q**y, H], H the range's upper end. Over
[q**y, H] the lowest of v - c ulp_C(v) is at q**y or at a power of two
above it (`foundations.md`, A library value over a positive range, In a
format's range); where that is above 0 the lower end is 0. Below 2**emin,
v - c ulp_C(v) = v - c ulp_C(0) rises with v and the drops above are at
least 0 for c <= 2**(p - 1), so every value is above -c ulp_C(0) itself:
where q**y is too small to move the snapped end off -c ulp_C(0), it is one
step of C's grid above it. The upper end is widened by c ulps as above, and
each end is then rounded to O at its own binade (Lemma 3,
`final_bounds_each`). So the box's bounds hold the bounds at each of its
points, the lower end at most the lowest of theirs. At a fixed y < 0,
|x|**y has no bound near 0, and such a box none. Elsewhere, and where a
stored value may not be finite, there is no bound.

**The normal answer** is x**y correctly rounded to C, to nearest even, then
rounded to O, on the operands' normal readings.

## `scalar_exponents`

PyTorch dispatches six real scalar exponents to sequences of its own
(`PowKernel.cpp`, `PowKernel.cu`): 2 as x x, 3 as fl(fl(x x) x), -2 as
fl(1 / fl(x x)), 0.5 as sqrt, -0.5 as rsqrt (fl(1 / fl(sqrt x)) on the CPUs),
and -1 as reciprocal. The method's bounds are each sequence's own, each step
by its operation's model (multiply's, divide's, sqrt's, and rsqrt's), a step
before the last kept in the default compute format so that only a model
rounding (`compute=`) rounds it: PyTorch's CPU kernels run a float16 power
in float32 and round once, but round every bfloat16 step to bfloat16, and
CUDA rounds every 16-bit step to the format; `compute=` the format describes
those. The sequence's range is joined with the reference (`foundations.md`,
A chain's range holds the reference). An integer array beside a real scalar
exponent is converted to float32 first, as PyTorch converts it, and the
sequence runs on the converted values; the reference stays the integers'
power. A complex scalar exponent on the real axis (2 + 0i) is compared by
its real part, as `Scalar::equal` compares it. Any other exponent, and a
tensor exponent, takes the standard model; so does an exponent of shape (),
which CUDA's kernel dispatches to the sequences for 2, 3, and -2 where it
lies on the CPU, and which the method does not model. 3, -2, and -0.5 are
within 1.29, 1.47, and 1.47 ulp in float32, so the default reports some of
their outputs as off; 2, 0.5, and -1 are correctly rounded and inside it.

For complex operands the CPUs dispatch the same exponents (2, 3, and -2 by
complex products and divide's quotient, 0.5 and -0.5 by complex sqrt's and
rsqrt's models, -1 by reciprocal's); CUDA and MPS dispatch 2, 0.5, -0.5, and
-1 only, and take 3 and -2 by the general path, which the default models.

## Complex operands

**The reference.** z**w = exp(w Log z) on the principal branch, each part
rounded once. Lemma P2 (`foundations.md`, Gaussian powers and Complex powers)
decides the exact cases: an integer w gives the Gaussian rational z**n, formed
exactly within 12288 bits (past them a part is enclosed: for n < 0 it is never
a dyadic, and for n > 0 one the first precision leaves undecided is formed
exactly within 2**16 bits), and at any size the parts of a z on an axis or a
diagonal through real powers; a real dyadic w = k / 2**j gives r**k for the
j-th successive principal square root r of z where each root is exact; a part
is exactly 0 where w Log z's angle is an exact multiple of pi / 2. Every other
part is enclosed strictly and refined, through exp(R + log |cos F|) (or sin),
so that a power past every format is decided without a huge exponential.

**Special values.** In order:

| z | w | z**w |
|---|---|---|
| any, NaN included | 0 | 1 + 0i |
| 1 | any, NaN included | 1 + 0i |
| a NaN part elsewhere | | NaN + NaN i |
| 0 | Re w and Im w both infinite | 0 + 0i for Re w = +inf, NaN + NaN i for Re w = -inf |
| 0 | Re w > 0, Im w finite | 0 + 0i |
| 0 | Re w < 0, Im w finite | an infinity: +inf + NaN i, and any value with an infinite real part |
| 0 | the rest (Re w = 0, or Im w infinite) | the composition exp(w log z) |
| a part infinite, or w with one | | the composition exp(w log z) |

PyTorch gives NaN for 0**0 and 1**inf; those are reported as off.

At z = 0 with Re w < 0 and Im w finite, |z**w| = |z|**Re w e**(-Im w arg z)
>= |z|**Re w e**(-pi |Im w|), which tends to +inf as z tends to 0 from every
direction (for Re w = -inf, |z|**Re w is +inf at every |z| < 1). So z**w is
an infinity, which Annex G encodes as any value with an infinite part; the
reference stores the composition's encoding, +inf + NaN i, and a correct
implementation may store any value whose real part is infinite (glibc's,
libc++'s, and CUDA's +inf + NaN i, MSVC's +inf + 0i for a real w, and -inf
from the special-cased scalar exponents). With Re w = 0 the modulus
e**(-Im w arg z) stays bounded while the angle Im w log |z| turns without
end, and an infinite Im w is no exponent, so the mathematics gives no value
there and the reference is the composition, which glibc, libc++, CUDA,
and MSVC all compute. Where both parts of w are infinite the reference is 0
for Re w = +inf, the limit of |z|**Re w, and NaN for Re w = -inf.

**Two complex products.** Where both parts of w are infinite and one part of
log z is 0 (z = 0 with arg z = +-0, z on the positive real axis or infinite
with angle 0, and z = -1 or +-i, where log |z| = 0), w log z by IEEE's rules
is NaN + NaN i. C's Annex G multiplication (G.5.1, glibc's and libc++'s)
recovers an infinity there: each factor with an infinite part is boxed (an
infinite part to 1, a finite one to 0, signs kept), and each part of the
product is INFINITY times the boxed product's part. Each of those parts is a
sum of two terms, one of which is 0 (the boxed or unboxed zero part of
log z), so its sign is the other term's. CUDA's and MSVC's products do not
recover. At z = 0 the libraries compose as well. So at these elements a
correct implementation stores the composition by either product, and the
bounds hold both besides the reference. The bounds are per part, so they
also hold a value whose parts come from two of the three; no product gives
one, and `covers()` takes each element where the three differ as a whole:
an output passes there only if both its parts are one of them. Measured on the Mac CPU (libc++):
(inf+0i)**(inf+inf i) and 2**(inf+inf i) give inf + NaN i,
(inf+0i)**(-inf+inf i) gives 0, and 0**(inf+inf i) gives 0, where Windows (PyTorch 2.14.1)
and CUDA (2.15.0+cu132) give NaN + NaN i.

The last row composes Annex G's log and exp with IEEE's rules for the
product's terms: each part of the product has a term that is not finite (an infinite part
times a nonzero or zero factor), so the product is decided by signs and
zeros alone, and exp's Annex G values follow. At z = 0 (the zero rows
above that take the composition) log 0 is -inf + i arg z, with arg(+0 +- 0i)
= +-0 and arg(-0 +- 0i) = +-pi. A zero part of a finite power
is +0, but on the positive real axis with a real w, whose imaginary part is
the composition's zero: the sum of c arg z (b's sign) and d log|z|, negative
only where both terms are.

**The model** is glibc's `cpow` (`s_cpow_template.c`): exp(w log z), with
log by its standard model (glibc's `clog`, `log.md`, Complex inputs), the
complex product by multiply's model (either form), and exp by its own, each
library function within c ulps, every step through the earlier one's result
as an earlier result. The range is joined with the reference, and at the
special values' elements (a part not finite, z = 0 or 1, w = 0) it is the
reference's own value and the composition by each complex product (Two
complex products; with z = 0, Re w < 0 and Im w finite, any value with an
infinite real part); where an operand there is an earlier result whose
stored value may differ from it (a nonzero radius or a mark), the stored
value may not be special, and the chain's range is joined with that value.
Methods: `hypot` (log by log(hypot), the macOS CPU's, the Windows CPU's
(MSVC's, measured at 2 ulps), and CUDA's) and
`sqrt_sum` (MPS's), as log's. No normal answer for a method.

**A base box reaching 0.** Where z's box [a] x [b] holds 0 and w is a real
point c > 0 (not an earlier result, its imaginary part 0), log z has no lower
end over the box, and the chain no bound. The sequence is bounded over the
box itself. At z = 0, log gives -inf + i arg z, the product's parts are
c (-inf) = -inf and c arg z + 0 (-inf) = NaN, and exp(-inf + i NaN) is a
zero in each part (Annex G), as the reference 0 is. At any other z, log's
real part is the log of its argument, hypot(a, b) (or sqrt(<a a + b b>) for
`sqrt_sum`; glibc's branches next to the unit circle take log1p of a
difference instead, which is bounded there), and that argument is a library
value, a value of C: 0, whose log -inf gives 0 as at z = 0, or at least C's
least positive value. So log's model over the box, with such an argument's
ends raised to at least C's least positive value, holds log z's parts
wherever they are finite. Each part rounded to the format, times c by multiply's
model (each part's one term that is not 0, c log|z| or c arg z, rounded in C,
then to the format; the other, 0 times a finite value, is 0), then exp by
its model, joined with 0 in each part, bounds the outputs. On the principal
branch |z**c| = e**(c log|z|) = |z|**c, and c log|z| is at most c log of
the box's largest |z|, the corner farthest from 0 (the box's shape matters
only there): the parts lie within +-(max |z|)**c, widened by the steps'
roundings, which c and exp carry as a relative error growing with
c |log max |z||. Every step that does not overflow is finite at each
z != 0, so no NaN or infinity arises, and a step that may overflow (c times
a part of log z, as c arg z can at a huge c in complex64, or the
exponential) gives no bound. Log's model bounds the box where its parts are
below 1/2 in magnitude, where glibc takes log(hypot) alone; a box reaching
across glibc's branches next to the unit circle may have no bound, as a box
away from 0 there may. With flush, a step that may read a value below its
threshold as 0 takes 0 in.

## Held scalars

`held_scalar` (H: the array operands' promoted format, a format given, or
a sequence of these rounded to in turn) describes an implementation that
first rounds each scalar operand s to nearest even to H, as
`multiply_held_scalar` does (`multiply.md`, Held scalars): a complex s part
by part, a value past H's range an infinity (NaN in a format without one).
PyTorch's CPU and CUDA kernels hold a scalar exponent so, and a scalar base
through its conversion to the tensors' format (the algorithm's docstring
gives their H). The value fl_H(s) is known exactly: Python rounds it once
per format, by the C codec. So the implementation is this file's model on
the operands x and fl_H(s) (for complex operands, the sequence exp(w log z)
on them), and the range its outputs lie in comes from them alone.

As in `multiply.md`, Lemma 3 (`foundations.md`) holds for any reference: the
finite range [lo', hi'] comes from the held operands, and |output - ref| <=
max(hi' - ref, ref - lo') for every finite output, whether or not ref lies in
the range. The bounds are measured from pow's reference with s as given, so the
tolerance holds the scalar's rounding, and the range is not joined with that
reference, which the implementation need not reach: the bounds kernel takes it
in place of the held operands' own, and its cases (Lemma P2's classes, the
special values, the 0.5 and -0.5 signs at x = -0 where s itself is 0.5 or -0.5)
are the held operands'. A held value that changes the class (an integer
exponent held to an even one, a tiny exponent held to 0, a non-integer exponent
held to an integer beside a negative base) gives the held operands' value,
which the bounds hold. For real operands, where the reference is not finite it
joins the flags as Lemma 3 adds it (the bounds kernel's rule, as in
`multiply.md`), which can make them wider than needed, never narrower; for
complex operands the flags are the held sequence's alone. For complex operands
the special values' elements are those of the held operands, where the only
output is the held operands' reference (a part that is not finite by its flag),
computed at those elements alone. The normal answer is the model's on x and
fl_H(s).

With `scalar_exponents`, PyTorch decides 0.5, -0.5, and -1 on s as given
(`Scalar::equal`), and 2, 3, and -2 on the held value in CUDA's kernel and
the CPU's bfloat16 one, but on s itself (a float64) in the CPU's float32,
float64, and complex ones. So the method takes the sequence where s is one
of the six; where s is not but its held value is 2, 3, or -2, both the
sequence (on the held value) and the held function, whose ranges are joined
(`any_of.md`). A sequence on s itself joins the reference as before; one on
another value does not.

An earlier result of shape () as s may be stored anywhere its bounds allow,
so it has no one value to round: the algorithm raises ValueError, as
`multiply_held_scalar` does. Integer operands are not held: PyTorch's
integer power takes the scalar as an integer.

## The backward

    grad_x = g D_x,    D_x = y x**(y - 1)  (+0 where y = 0)
    grad_y = g D_y,    D_y = x**y log x    (+0 where x = 0 and y >= 0)

An operand gets a gradient where it is an array of the output's shape: a
scalar gets none, and a broadcast array operand raises ValueError: its sum
over its copies is a sum of transcendental terms this operation does not
take. Integer and complex
operands have no gradient.

**The reference.** g D rounded once from |g| times D's enclosure: D_x is y
times Lemma P2's class of |x|**(y - 1) (an exact value times y, or y times its
enclosure; an exact rational times y and g is rounded exactly, a dyadic where
they cancel its denominator); D_y is Lemma P2's class of |x|**y times |log x|,
a nonzero algebraic number times a transcendental one (Lindemann), so never a
grid point. A power past every format stays past it after either factor.

**Special values.** The derivative where it exists, at every finite point:
D_x = 0 at y = 0 (PyTorch's `where`), D_y = 0 at x = 0 with y > 0 (the
derivative of 0**y) and PyTorch's 0 at y = 0. Where the derivative does not
exist (x < 0 for D_y, x = 0 with y < 0, the infinities), PyTorch's formula
by IEEE rules on exact values, with pow's own special values: D_x is
y pow(x, y - 1) and D_y is pow(x, y) log(x). g D then follows IEEE rules.

**The default model** is fl(g D) with D one library function within c ulps
in C and no exponent limit, joined with the reference (`foundations.md`, A
chain's range holds the reference). D's range, at a point or over a box, is
widened by the c ulps at each end's own binade and narrowed to the values of
C's precision (`foundations.md`, A library value over a positive range). Over earlier results' boxes with [x] in
x > 0, D's range is the product of [y] and the corners' range of
x**(y - 1), or of the corners' range of x**y and [log x_lo, log x_hi].
With [x] = [l, h] not in x > 0 (l <= 0) and a fixed y, D_x is +0 at y = 0
(its definition, at every x), and elsewhere y times the range of x**(y - 1)
that Uncertain inputs gives at the fixed exponent y - 1: 1 at y = 1, the
mirrored corners or NaN alone over a box below 0, and over a box reaching 0
the range for y > 1 and no bound for y < 1, where x**(y - 1) has none near
0. y times NaN alone is NaN alone. Over a box below 0, D_y is NaN alone at
every y (a point or a box): log x has no value at x < 0, and PyTorch's
formula pow(x, y) log(x) is NaN there whatever pow(x, y) is. Over a box
reaching 0 at a fixed y > 0, D_y, x**y log x, is 0 at x = 0, and its
derivative x**(y - 1) (y log x + 1) is negative below x = e**(-1/y) and
positive above it: where y log h <= -1, D_y falls on (0, h] and lies in
[h**y log h, 0]; elsewhere it falls to its least value -1/(e y) at
e**(-1/y) and rises after it, above 0 from x = 1, so it lies in
[-1/(e y), max(0, h**y log h)] (0 alone for h = 0). Either is NaN where
l < 0 and it has no value there. g times NaN alone is NaN alone; any
other range of D is widened by c ulps without crossing 0, multiplied by
[g], and rounded in C. That rounding and the final one are monotone, so each
end is rounded at its own binade (`foundations.md`, Lemma 1, One rounding at
each end): over a box D's least value may lie far below its largest, and the
lower end then stays near the least. Elsewhere boxes have no bound. The normal
answer is D rounded once at C's precision in a format of 20 exponent bits,
then g D rounded in C.

**`formula`** is PyTorch's formulas as written (`derivatives.yaml`,
`FunctionsManual.cpp`): grad_x = where(y == 0, 0, fl(g fl(y pow(x,
fl(y - 1))))) (a scalar y's y - 1 computed in float64, and the inner pow on
it the held-scalar model of Held scalars, with the operands' format as H or
`held_scalar`'s, its special-cased sequences decided as that section says on
y - 1 itself; y held in the default compute format, float32 for the 16-bit
formats, as mul takes a second scalar operand,
`multiply_held_scalar("compute")`) and grad_y = fl(g where(x == 0 and
y >= 0, 0, fl(r log x))), with r the forward's result as its model gives it,
each tensor operation rounded to the operands' format F but the last, g
times the rest, which is rounded to the dtype, and each library function
within c ulps; with `scalar_exponents` the inner pow takes its special-cased
sequences. The `where` takes its value (0, or g times 0) at the elements
whose stored y, or x and y, meet its condition; where an operand it reads (y
for grad_x; x, y, and g for grad_y) is an earlier result whose stored value
there may differ, the chain's range is joined with that value, as for
complex operands. For a scalar base x (PyTorch's `pow_backward_exponent`
with a `Scalar`), r is the held-scalar model's at x held the same way, and
log x is computed in float64 (`Scalar::log`), within c ulps there, then held
as mul takes a second scalar operand: the chain multiply(log x, 1, dtype=C)
in the default compute format C. It loses the value where y - 1 is rounded
(84 ulps) or pow(x, y - 1) overflows while the gradient is finite.

**`formula` at a base box reaching 0.** grad_y's chain has no bound where
[x] = [l, h] reaches 0 (l <= 0 <= h) at a fixed y > 0: log x has no lower
end over the box. y is then an array (a scalar gets no gradient), so the
inner pow takes no scalar sequence, and its bounds come from D_y's range
(The default model) instead. Each x > 0 the box holds is a value of x's
format, at least its least positive value q, and x = 0 takes the where's
value. At such an x, r is x**y's library value in C rounded to the operands'
format F, within e_r of x**y, and log x's library value in C rounded to F is
within e_l of log x, each by Lemma 1 at the largest magnitude H >= x**y and
L >= |log x| there, so

    |r log x - x**y log x| <= e_r |log x| + e_l x**y + e_r e_l
                           <= E = e_r L + e_l H + e_r e_l,

taken on q <= x <= min(h, 1) (H = min(h, 1)**y, L = |log q|, or |log h|
where that is larger) and, for h > 1, on 1 <= x <= h (H = h**y, L = log h),
the larger E of the two. So fl(r log x) lies in D_y's range widened by E,
then rounded in C and in F (Lemma 1, the rounding made or not), and grad_y
in that times [g], rounded in C, then rounded to the dtype by the final
rounding, each of these roundings monotone and taken at each end's own
binade (`foundations.md`, Lemma 1, One rounding at each end). The range
holds 0, so it holds the where's g times 0 too. NaN where l < 0 (log x of a
negative x), and with flush, where a subnormal x read as 0 gives 0 times
log 0.

**`formula` at a point.** The chain stores each intermediate as a box
symmetric about its reference (Results as inputs), so at a point x > 0 its
range may lie wider than a box's above: a reading's error on the side the
reference already bounds tightly is counted on the other side too. So at a
point x > 0 of a float format with y > 0, x an array, the same steps give a
second range: D_y's enclosure at the point widened by E with H and L the
upper ends of x**y and |log x| there, then the same roundings, times g.
With flush, x below its format's flush threshold may be read as 0, which
gives NaN as above; there y and g must be read as themselves, else the
chain alone bounds the point. Both ranges hold every output, so the bounds
are their meet: the range common to both, and the flags both have
(`any_of.py`'s `_widest` with `meet`). Each step is monotone in its inputs'
ranges: D_y's enclosure at a point x of a box lies in the box's range, and
the point's H and L are at most the box's (x >= q, x**y <= min(h, 1)**y for
x <= 1 and <= h**y above, |log x| at most |log q| or log h). So a point's
range lies in that of every box reaching 0 that holds it, and in the
chain's at the point, which every box above 0 that holds it widens.
