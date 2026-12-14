# sqrt: proof

`exactref.sqrt(x)` is the elementwise square root. This file proves that its
reference output is the exact square root rounded once, and that
`tolerance()` bounds every correct implementation, for real, integer, bool,
and complex inputs, and that the named algorithm `sqrt_polar` bounds the
polar method for a complex square root.

Every statement below is about one element, whose input is written x (a
complex one is z = a + b i, from Complex inputs on). The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place (`foundations.md`, Notation); its default is 1/2, a correctly
rounded square root, as IEEE 754 requires of one.

## The reference output

A finite x > 0 of a binary format is M 2**e with an integer M. Write
x = n 2**(2k) with n = M or 2 M, by e's parity. Then

    sqrt(x) = sqrt(n) 2**k,

the form of `foundations.md`, Lemma R, with d = 1. By that lemma its rounding
to O is decided by integers in every rounding mode, ties and the overflow
threshold included, and it is exact exactly when n is a perfect square.
`rounded` holds that one rounding and `exact` the lemma's entry: the root
itself when it is rational, else an interval of one unit in the 128th bit
that contains it.

**Special values.** IEEE 754's: sqrt(+0) = +0 and sqrt(-0) = -0;
sqrt(+inf) = +inf; the square root of a negative value, of -inf, or of NaN
is NaN.

**Integer and bool inputs.** The output is float32 unless `dtype` says
otherwise, as PyTorch gives. The reference is the square root of the integer
itself (M the integer, e = 0), rounded once; a negative integer gives NaN.

**Underflow and overflow.** The root of a value of O never leaves O's normal
range: sqrt is at least 2**((emin - p + 1) / 2), far above 2**emin, and at
most the square root of the largest value. With an O narrower than the
input's format the root can be subnormal in O or past its largest value;
Lemma R's rounding covers both, since the subnormal range's values and the
overflow threshold are grid points.

## The model

The model has one step before the output's rounding: a library square root
in C, within u units in the last place of the exact root,

    Q in C,    |Q - v| <= u ulp_C(v),    v = sqrt(x).

With u = 1/2 the step is a correct rounding: Q is the value of C nearest v,
or either neighbour at a tie. (Read literally, the inequality would also
admit the value just below an exact power of two v, where C's spacing
halves; a correct rounding never returns it, so u = 1/2 is taken as correct
rounding.)
An implementation may also leave the rounding to C out, as with every model
rounding (`foundations.md`, Notation and Lemma V). So its value before the
final rounding is v itself or a value of the set

    S(v) = { c in C : |c - v| <= u ulp_C(v) },

and its output is fl_O of that value. For u = 1/2, S(v) is the nearest
value of C, or both neighbours at a tie.

**The bounds.** S(v) is a run of neighbouring values of C, from a lowest
c_lo to a highest c_hi (u is at least 1/2, so the value of C nearest v is
always in S). Rounding to O is monotone, so the outputs run from
fl_O(min(v, c_lo)) to fl_O(max(v, c_hi)), both attained, and the reference
fl_O(v) is among them. The finite range is those two ends, and the tolerance
is the larger distance from the reference to them: differences of values of
O, so exact. This is the exact worst case over the model's implementations.

*Finding c_lo and c_hi.* A value c of C is in S(v) exactly when
v <= c + u ulp_C(v) and v >= c - u ulp_C(v). Each is a comparison of v with a
rational, exact by Lemma R's comparison (u is a rational, and ulp_C(v) is a
power of two fixed by v's binade, itself read from r). Start from the two
values of C next to v (Lemma R's r at C's precision gives them); step
outward while the comparison holds. With u = 1/2 no step is taken: S(v) is
the nearest value of C, or both neighbours at a tie.

Where C is O and the rounding is to nearest, S(v) with u = 1/2 is the
reference alone unless v is a midpoint of O, so the tolerance is 0
(Lemma V). For an x of O's own format v is never such a midpoint (Lemma R,
Ties): a correctly rounding square root has no freedom.

**Overflow of C.** v exceeds C's overflow threshold only when C is narrower
than the input's format. Then S(v) holds no finite value above the largest
one, the case is an infinity (NaN in a C without one), and its flag is set
(`foundations.md`, Lemma 3).

**Integer inputs.** PyTorch first converts an integer input to float32, to
nearest even, which changes integers above 2**24. That conversion is a model
rounding, made or left out: x is x itself or fl_32(x), and the outputs are
those above for each of the two, their ranges joined. The reference, on x
itself, is among them. The conversion never changes a sign or makes a zero.

**Flush to zero.** With `flush_to_zero`, an x that is subnormal in C may be
read as a zero of its sign, whose root is that zero, and a root below C's
smallest normal number (possible only for a C narrower than the input's
format) may be produced as zero: a flush tested before the rounding makes
zero of a root that rounds up to the smallest normal number, and one tested
after it does not, and both are implementations. Each adds its case.

## Uncertain inputs

An input that is an earlier result is any value within its radius of its
midpoint: x in [x_lo, x_hi] (`foundations.md`, Results as inputs).

- sqrt is increasing on [0, inf), so for x_lo >= 0 the exact root lies in
  [sqrt(x_lo), sqrt(x_hi)], each end taken by directed dyadic arithmetic,
  rounded outward. Lemma 1 with u widens that interval for the library
  square root, and Lemma 3 gives the bounds. No square root is below zero,
  so a lower end that Lemma 3's widening puts below 0 is 0.
- Where x_lo < 0, the input may be negative and the output NaN: the NaN flag
  is set, and the finite range is that of [0, x_hi], or empty when
  x_hi < 0.
- A stored value that its flags allow to be +inf may give +inf; one that may
  be -inf or NaN may give NaN. The square root turns no non-finite value
  into a finite one, so the finite range is not widened by them. Where the
  reference is not finite but a finite value may have been stored, there is
  no bound (`foundations.md`, Results as inputs).

The reference uses the midpoint, as every operation does.

## The normal answer

sqrt is not a sum, so its normal answer is the model with every rounding
made, each to nearest with ties to even, on the input's normal value (the
scope's term, Normal answer):

    fl_O(fl_C(sqrt(x))),

with an integer x converted to float32 first, and with flush a subnormal x
read as zero. fl_C(sqrt(x)) is Lemma R's rounding to C. It is one of the
model's implementations, so it lies within the tolerance.

## The backward

With the output gradient g, grad_x = g / (2 sqrt(x)). For finite g != 0 and
x > 0, with g = G 2**a and x = M 2**e,

    grad_x = sign(g) sqrt(g**2 / (4 x)) = sign(g) sqrt(G**2 / M) 2**(a - 1 - e / 2),

Lemma R's form with n = G**2 and d = M (and a factor of 2 moved into n or d
when e is odd). The reference is its one rounding to O, in every rounding
mode; it can be a midpoint of O (g = 3, x = 1, and a format in which 3 / 2 is
one), which Lemma R decides. Integer inputs have no gradient.

**Special values.** The derivative does not exist at x = 0, and there
PyTorch's choice is followed (the scope's Conventions): its formula
g / (2 * result) by IEEE rules on exact values, with result = sqrt(x) and
sqrt(-0) = -0.

| | x = +0 | x = -0 | x = +inf | x < 0, -inf, or NaN |
|---|---|---|---|---|
| g > 0 | +inf | -inf | +0 | NaN |
| g < 0 | -inf | +inf | -0 | NaN |
| g = +-0 | NaN | NaN | +-0 | NaN |

A NaN g gives NaN; an infinite g gives an infinity of its sign over a finite
positive root, with the signs above at a zero, and NaN at x = +inf.

**The model** is PyTorch's formula, step by step in C:

    R = the library square root of x in C (within u),
    T = 2 R (exact),
    D = fl_C(g / T).

So an implementation's value before the final rounding is

    g / (2 R')    or    fl_C(g / (2 R')),

for R' = v or a value of S(v), the rounding to nearest with either tie rule.
g / (2 R') is decreasing in R' for g > 0 and increasing for g < 0, and
rounding is monotone, so over R' in [c_lo, c_hi] the values lie between
those at the two ends, which are attained. The cases are therefore: R' = c_lo
and R' = c_hi, each quotient left exact or rounded to C with either tie
rule (exact fractions, as in `divide.md`); and R' = v, whose quotient is the
reference's value, exact or rounded to C by Lemma R. The finite range is the
span of their roundings to O and the tolerance the larger distance from the
reference: the exact worst case. A case whose rounding to C overflows gives
an infinity, whose flag is set; with flush, an x or g below its read threshold
(`foundations.md`, Flush to zero between formats, R1) read as zero
and a D below C's smallest normal number given as zero add their cases, and
an x read as zero gives the special value of the table.

For g a zero or an infinity over a finite x > 0 the value is the table's, a
zero or an infinity, with two exceptions. With flush, an R that may be
flushed to zero under a zero g gives 0 / 0: NaN's flag is set. An R that
may be zero, negative, or past C's largest value leaves no bound, as for
any other g.

PyTorch divides by the forward's stored output, which is rounded to the
dtype. For a dtype narrower than C that is a rounding in the dtype, which
the model's roundings in C do not include: `tolerance(compute=dtype)` is that
model.

**Uncertain inputs.** For g in [g_lo, g_hi] and x in [x_lo, x_hi] with
x_lo > 0: R lies in the forward's widened interval, g / (2 R) in the
interval spanned by the four quotients of the ends (a quotient is monotone in
each operand when the divisor's interval excludes 0), Lemma 1 widens it for
the rounding to C, and Lemma 3 gives the bounds. Where x_lo <= 0 the divisor
may be 0 or the root NaN: there is no bound, and every flag is set. A stored
g or x that may be non-finite leaves no bound either, since a division can
turn an infinity into a zero.

**The normal answer** is fl_O(fl_C(g / (2 fl_C(sqrt(x))))), each rounding to
nearest even, on the inputs' normal values.

## Complex inputs

For a complex z = a + b i the output is the principal square root: the root
with a nonnegative real part, and on the negative real axis the one on the
side of b's sign. Each part is rounded on its own. Write sgn(b) for +1 or -1
by b's sign bit, so that a zero b has a side too.

### The two parts

For finite a and b write |a| = A 2**e and |b| = B 2**e with integers
A, B >= 0 and one exponent e, N = A**2 + B**2, and h = |z| = sqrt(N) 2**e.
Let

    L = sqrt((h + |a|) / 2),        S = sqrt((h - |a|) / 2).

Then L >= S >= 0, L S = |b| / 2, and

    sqrt(z) = L + i sgn(b) S    for a >= 0,
    sqrt(z) = S + i sgn(b) L    for a < 0.

*Proof.* L**2 - S**2 = |a| and 2 L S = sqrt(h**2 - a**2) = |b|, so
(L + i S)**2 = |a| + i |b| and (S + i L)**2 = -|a| + i |b|; conjugating gives
the roots for a negative b. Each has a real part of at least 0, and for a
zero b with a < 0 it is +0 + i sgn(b) L, the limit from b's side. []

**A nested root.** Let N >= 1, V >= 0, U, and D >= 1 be integers with
V sqrt(N) + U >= 0, m >= 0 and k integers, and

    v = sqrt(Y) 2**k,        Y = (V sqrt(N) + U) 2**m / D.

Let

    H = isqrt(V**2 N 4**m),    P = H + U 2**m,    F = floor(P / D),    r = isqrt(F).

1. r <= sqrt(Y) < r + 1, with equality on the left exactly when
   H**2 = V**2 N 4**m and r**2 D = P.
2. Where r has at least p + 2 bits, statements (2) and (3) of
   `foundations.md`, Lemma R, hold for v with this r, and with this k for
   that lemma's k - u: its
   rounding to a format of precision p, in every rounding mode, is that of
   r 2**k when v is exact and of (2 r + 1) 2**(k - 1) otherwise, and it is a
   midpoint or the overflow threshold only when it is exact.

*Proof.* (1) H = floor(V sqrt(N) 2**m) (Lemma R, the proof of (1), on the
integer V**2 N 4**m), and U 2**m is an integer, so
P = floor((V sqrt(N) + U) 2**m), which is at least 0. For a real y >= 0 and
an integer D >= 1, floor(y / D) = floor(floor(y) / D), so floor(Y) = F, and
floor(sqrt(Y)) = isqrt(F) = r. r = sqrt(Y) exactly when
r**2 D = (V sqrt(N) + U) 2**m. Then V sqrt(N) 2**m is an integer, which is H
with H**2 = V**2 N 4**m, and r**2 D = P. (2) Lemma R's proofs of (2) and (3)
use only r <= |v| 2**-k < r + 1, when the two are equal, and r's length. []

A larger m makes r longer, and taking a larger m changes nothing, so m is
raised until r has the bits it needs, unless Y = 0, which shows as P = 0
with H**2 = V**2 N 4**m: a zero, not rounded.

The two parts are of this form with V = 1 and D = 1:

    L, S = sqrt((sqrt(N) + s A) 2**m) 2**k,    s = +1 for L, -1 for S,

with m of the parity of e - 1 and k = (e - 1 - m) / 2. For L, Y >= 2**m; for
S with B > 0, Y = B**2 2**m / (sqrt(N) + A), at least
B**2 2**m / (2 (A + B)): so m is found from the bit lengths of A and B. For
B = 0, S is zero.

So `rounded` holds each part's one rounding to O, in every rounding mode,
and `exact` holds its entry as Lemma R gives it (m taken so that r has at
least 128 bits): the value itself when the part is exact, else an interval
of one unit of r that contains it.

**Exact values.** A part is rational only when N is a perfect square (if
not, sqrt(N) is irrational, and so is v**2). Then it can be exact, as in
sqrt(3 + 4 i) = 2 + i, and it can be a midpoint of a format narrower than the
input's, so the cases of Lemma R's (2) and (3) are all needed.

**Special values.** C99's (Annex G), as PyTorch's CPU gives them (the
scope's Conventions). With y a finite value and the upper sign for a b whose
sign bit is clear:

| z | sqrt(z) |
|---|---|
| +-0 +- 0 i | +0 +- 0 i |
| a + i (+-inf), any a, NaN included | +inf +- i inf |
| +inf +- i y | +inf +- 0 i |
| -inf +- i y | +0 +- i inf |
| +inf + i NaN | +inf + i NaN |
| -inf + i NaN | NaN + i inf |
| any other z with a NaN part | NaN + i NaN |

**Range.** The root of a z whose parts are values of O never overflows O:
L <= sqrt(2 max(|a|, |b|)). With an O narrower than the input's format a
part can pass O's largest value, and the smaller part can lie below O's
smallest subnormal for any O; the rounding above covers both, since the
overflow threshold and the subnormal range's values are grid points.

### The model

The standard algorithm is the one the C libraries share (Algorithm 312,
CACM 1967: glibc, FreeBSD, musl, Microsoft's library, and PyTorch's own code
on macOS). For a finite z != 0, in C:

    h = the library hypot of a and b (within u_h units in the last place),
    s = fl_C(|a| + h),
    t = the library square root of s / 2 (within u),
    o = fl_C(|b| / (2 t)),

and the result is t + i sgn(b) o for a >= 0 and o + i sgn(b) t for a < 0.
u_h defaults to 3/2 and u to 1/2; `tolerance(ulps=...)` sets both. Halving s
and doubling t are exact, except that half of a subnormal s can round (a
rounding like the others). A zero z gives the special value with no
rounding.

- **A zero part.** The hypot of a zero and x is |x| exactly (C, Annex F), so
  for a = 0 or b = 0 the model's h is exact. For b = 0 that leaves one
  rounded step, t = the square root of |a|, and o = 0.
- **A pure imaginary z** (a = 0, b != 0). PyTorch's own code and glibc
  return the one square root v = t = sqrt(|b| / 2) for both parts;
  Microsoft's takes the steps above, whose imaginary part is o. Both forms
  are the model's: the real part is t, and the imaginary part is t or o.

An implementation may leave any of these roundings out, as with every model
rounding. Its values are enclosed step by step, from the exact inputs:

    h in [h]:  an enclosure of sqrt(a**2 + b**2), widened by Lemma 1 with u_h,
    s in [s]:  |a| + [h], widened by Lemma 1,
    t in [t]:  sqrt([s] / 2), widened by Lemma 1 with u,
    o in [o]:  |b| / (2 [t]), widened by Lemma 1,

each enclosure in directed dyadic arithmetic with its ends rounded outward
(`foundations.md`, Directed dyadic arithmetic). Lemma 1's enclosure holds
the rounded values, snapped to C's values; the interval before the rounding
is joined to it, so a rounding that is left out is covered. A step whose
value is one value of C keeps it: a correct rounding returns that value. The
exact L and S are the steps with no rounding made, so [t] contains L and
[o] contains S. `foundations.md`, Lemma 3, then gives each part's finite
range, tolerance, and flags from its interval, with the reference above.

Each step is monotone in the step before, and each value enters once, so
the intervals overstate what the model's implementations reach only by
Lemma 1's widening at each step. The bound is still a proven upper bound,
not the exact worst case. No step subtracts, so the smaller part is bounded
in units of its own last place, however small it is beside the larger.

**Checks.** On 2,095 parts in float32 and 2,056 in float64, every
implementation of the model built with MPFR (each rounding made or left out,
every hypot within 3/2 units) lies inside the finite range, and the worst of
them reaches the bound's end on most parts: the tolerance is a few values of
the format, and the model uses them. PyTorch's CPU square root lies inside
on 20,000 values in each precision, with no part's tolerance above 2.5 units
of that part's own last place.

**Where the quotient is subnormal.** glibc computes the smaller part as
half of fl_C(|b| / t). Where that quotient is subnormal in C the halving
rounds a second time, from a value on the grid of half of C's smallest
subnormal, which can fall on the other side of a tie from |b| / (2 t).
Either order is the model's. So where [o] reaches below twice C's smallest
normal value, that order is enclosed on its own, [b] / [t] with Lemma 1,
halved, with Lemma 1 again, and [o] is joined with it.

**Where the square root step may be zero.** For parts within a few of C's
smallest subnormals the halved sum can round to zero: PyTorch's own code
returns sqrt(0 + i eta) = 0 for C's smallest subnormal eta, since eta / 2
rounds to zero. Then [t] reaches zero and the quotient's interval has no
upper end. An implementation that divides by a zero t returns an infinity,
whose flag is set for the smaller part (NaN's too with flush, where the sum
of a nonzero a can be flushed). Its finite values are still bounded. Let
eps = 2**(1 - p) for C's precision p, let the parts of z be values of C's
grid (C at least as wide as the input's format), and let u_h eps <= 1/2.
Every implementation of the model with t > 0 has, before o's own rounding,

    |b| / (2 t) <= G = max( sqrt(|b| / 2) / ((1 - u_h eps) (1 - eps / 2) (1 - u eps)),
                            2**(emin + 1) / (sqrt(eta / 2) (1 - u eps)) ).

*Proof.* The exact modulus is at least |b|, and for a = 0 the model's h is
|b| itself. Lemma 1's radius c ulp(y) is at most c eps y for y >= 2**emin.

- |b| >= 2**(emin + 2). Then h >= |b| (1 - u_h eps) >= 2**(emin + 1), and
  s >= h (1 - eps / 2), since s is |a| + h or its rounding and rounding is
  monotone; s is at least 2**(emin + 1), so halving it is exact; and
  t >= sqrt(s / 2) (1 - u eps). So
  t >= sqrt(|b| / 2) (1 - u_h eps) (1 - eps / 2) (1 - u eps), the square
  root of a number below 1 being at least the number, and
  |b| / (2 t) is at most G's first term.
- |b| < 2**(emin + 2). A nonzero s is at least eta: it is a value of C, or
  the sum |a| + h, in which h is a value of C or at least |b| >= eta, and
  where h is zero a is not. The halved s is a nonzero value of C or s / 2
  itself, so at least eta / 2, and t >= sqrt(eta / 2) (1 - u eps). So
  |b| / (2 t) is below G's second term.

With flush a step given as zero makes t zero, the excluded case, or reads z
as zero, whose output is zero. []

G's first term grows with |b|, so G at the largest |b| bounds the quotient
for every smaller |b| too. Where [t] reaches zero, [o] is [0, G] with G
rounded upward, widened by Lemma 1 as [o] is otherwise. Where C is narrower
than the input's format, or u_h eps > 1/2, the smaller part has no bound
there. The second term is far below any value that matters: about 2**-50
for float32 and 2**-484 for float64.

**Overflow of the sum.** s = |a| + h can pass C's overflow threshold while
the root is far below it. glibc and Microsoft's library rescale by a power
of two first, which changes no rounding, so their values are those of the
steps with no overflow: the intervals above, with no limit on [h] and [s].
PyTorch's own code does not rescale: its s is an infinity, t with it, and
o = |b| / inf is a zero. So where [s] reaches C's threshold (Lemma 1's), the
larger part may also be the infinity of its sign, whose flag is set, and the
smaller part's range also holds zero. Where C is narrower than the input's
format and t itself may pass C's largest value, there is no bound.

**Flush to zero.** With `flush_to_zero`, a part of z that is subnormal in C
may be read as a zero of its sign: it is taken as an uncertain part (below)
whose interval runs from zero to itself. Each step takes Lemma 1's flushing
case.

**Non-finite parts and zero.** Where z = 0 or a part is not finite, and the
input is exact, every implementation of the model gives the reference's
special value; the tolerance is NaN beside a part that is not finite, and
that part's flag is set. One case is left open by C99: sqrt(-inf + i NaN)
has an imaginary part that is an infinity of either sign (the libraries
copy the NaN's sign bit), so both infinities' flags are set there.

### Uncertain inputs

An input that is an earlier result has a in [a_lo, a_hi] and b in
[b_lo, b_hi] (`foundations.md`, Results as inputs).

- The box is cut at a = 0 and at b = 0 into at most four pieces, in each of
  which a keeps one sign and b one sign. A piece with a zero b takes the
  sign its side has. An earlier result's tolerance bounds its values, not
  the sign bit of a zero, so a b stored as an exact zero may carry either
  sign bit: both of its pieces are evaluated. Each piece is evaluated on its own, and the element's
  intervals are the hulls over its pieces, its flags theirs joined.
- On a piece, |a| lies in [a1, a2] and |b| in [b1, b2], and the model's
  steps are taken on those intervals: [h] encloses
  [sqrt(a1**2 + b1**2), sqrt(a2**2 + b2**2)] and the rest follows as above,
  by the inclusion property of the interval operations. The parts are
  placed by the piece's signs.
- A piece that reaches a = 0 adds [t] to the imaginary part's interval (the
  pure imaginary form).
- A piece that holds the origin has a [t] that reaches zero; the smaller
  part's bound there is the one of Where the square root step may be zero,
  above, with |b| at most b2.
- Where b's interval holds zero and a_lo < 0, the pieces on the two sides of
  the negative real axis have imaginary parts of opposite signs, and the
  hull spans both: the square root is not continuous there.
- A stored part that may be non-finite leaves no bound, and every flag is
  set.

The reference uses the midpoint, as every operation does.

### The normal answer

The model with every rounding made, each to nearest with ties to even, on
the input's normal value:

    h = fl_C(sqrt(a**2 + b**2)),    s = fl_C(|a| + h),
    t = fl_C(sqrt(s / 2)),          o = fl_C(|b| / (2 t)),

then each part rounded to O. h and t are Lemma R's roundings (a**2 + b**2
and s / 2 are exact fractions). A pure imaginary z takes t for both parts,
as PyTorch's own code and glibc do. The sum is carried with no overflow, as
glibc and Microsoft's library carry it: where fl_C(|a| + h) would pass C's
largest value, s is the sum rounded to C's precision with no limit on its
exponent. It is one of the model's implementations, so it lies within the
tolerance.

### The backward

With the output gradient g = g1 + i g2 and w = sqrt(z) = w1 + i w2,

    grad_z = g / (2 conj(w)) = g w / (2 h),

since w conj(w) = |z| = h. Its parts are

    (g1 w1 - g2 w2) / (2 h)        and        (g1 w2 + g2 w1) / (2 h),

and w1 and w2 are L and S with their signs, so each part is

    T = (x L + y S) / (2 h**j),        j = 1,

with x and y plus or minus g's parts (`rsqrt.md` uses the same form with
j = 3). The reference is each part's one rounding to O.

**Rounding T.** Let z != 0. Squaring, with L**2 = (h + |a|) / 2,
S**2 = (h - |a|) / 2, and L S = |b| / 2,

    (x L + y S)**2 = V h + U,    V = (x**2 + y**2) / 2,
                                 U = (x**2 - y**2) |a| / 2 + x y |b|.

Write x = X 2**f and y = Y 2**f with integers X and Y and one exponent f.
Then

    T**2 = ((X**2 + Y**2) sqrt(N) + (X**2 - Y**2) A + 2 X Y B) / N**j
           * 2**(2 f + e - 3 - 2 e j),

so |T| is a nested root (above) with V = X**2 + Y**2,
U = (X**2 - Y**2) A + 2 X Y B, and D = N**j, and with m and k from the power
of two. Its statement rounds |T| in every rounding mode, shows when it is
exact (only when N is a perfect square) or zero, and gives its entry. No
precision is guessed: the work is bounded by the lengths of the integers.

T's sign is that of x L + y S, which is exact too. For b = 0, S is zero and
the sign is x's. Otherwise

    sign(x L + y S) = the sign x and y share (or the nonzero one's), else
                      sign(x) sign((x**2 - y**2) sqrt(N) + (x**2 + y**2) A),
    sign(P + Q sqrt(N)) = the sign P and Q share (or the nonzero one's), else
                          sign(Q) sign(Q**2 N - P**2),

for integers P and Q: the first by comparing x**2 L**2 with y**2 S**2, the
second by comparing Q**2 N with P**2, since squaring keeps the order of
nonnegative numbers. A part that is exactly zero takes the sign that the
formula's steps give it by IEEE rules on exact values, as a complex
quotient's zero part does (`divide.md`).

Real inputs have their own backward, above.

**Special values.** The derivative does not exist at z = 0. There, and
where a part of z or g is not finite, the reference is PyTorch's formula
g / (2 conj(w)) by IEEE rules on exact values, on the reference's w:
`divide.md`'s rules for a complex quotient, its zero-divisor rule included
(conj(+0 + 0 i) has the imaginary part -0, where that rule's flag for the
other infinity applies).

**The model** is PyTorch's formula, a complex division of g by
2 conj(result), on the forward's result. Conjugating is exact, and the
doubling is PyTorch's complex product by 2 + 0 i: exact for finite parts,
and NaN where 0 meets an infinity, which is how the special values above
come out. It is `divide.md`'s model for a complex quotient whose divisor is
an earlier result (`foundations.md`, Results as inputs): the forward's
result with its bounds, from the model above or from `sqrt_polar`. By
Lemma 3, which holds for any reference, the tolerance is measured from this
backward's reference to the division's interval. That interval holds what
implementations compute from a forward output they stored, which is a value
of the output format; the reference comes from the exact square root, so it
need not lie in the interval itself, and the range is widened to hold it
(`foundations.md`, A chain's range holds the reference).

**Uncertain inputs** go through the same division, the forward's bounds
taken on the uncertain z. **The normal answer** is `divide.md`'s normal
answer for g and 2 conj(the forward's normal answer).

## sqrt_polar

PyTorch's CUDA kernels compute a complex square root by the polar method:

    h = hypot(a, b),            r = sqrt(h),
    th = atan2(b, a) / 2,
    re = fl_C(r cos(th)),       im = fl_C(r sin(th)).

The named algorithm `sqrt_polar(ulps)` is that model: each library function
within its own number of units in the last place of its exact value on the
argument it is given. The defaults are NVIDIA's documented accuracies, each
plus the half unit between a correctly rounded value and the exact one:

| Function | float32 and narrower C | float64 |
|---|---|---|
| hypot | 7/2 | 5/2 |
| atan2 | 7/2 | 5/2 |
| cos and sin | 5/2 | 5/2 |
| sqrt | 1/2 | 1/2 |

A given `ulps` replaces all of them. Halving the angle is exact, except
that half of a subnormal angle can round.

The steps are enclosed in order, from the exact inputs:

    [h]:   an enclosure of sqrt(a**2 + b**2), widened by Lemma 1 with hypot's units,
    [r]:   sqrt([h]), widened with sqrt's,
    [th]:  Lemma K's enclosure of atan2(b, a), widened with atan2's, then halved,
    [c], [s]:  Lemma Z's enclosures of cos and sin over [th], each widened with its units,
    re in [r] [c] and im in [r] [s], each widened by Lemma 1,

each enclosure with its ends rounded outward, and a rounding left out is
covered as before. With no rounding made the steps give
sqrt(|z|) cos(arg(z) / 2) and sqrt(|z|) sin(arg(z) / 2), the parts of the
principal root (arg(z) / 2 lies in (-pi / 2, pi / 2], where the cosine is
not negative), so the reference's exact parts lie in the two intervals, and
Lemma 3 gives each part's bounds. For a zero b, atan2 takes b's sign as
IEEE 754 has it: an angle of +-0 for a > 0 and +-pi for a < 0. The angle of
a zero b with a > 0 is that zero exactly, as the hypot of a zero part is
exact, and its cosine is 1 and its sine the zero: for a positive real z the
method is one rounded square root.

The smaller part is here only as accurate as the larger: beside a negative
real axis the real part is r times the cosine of an angle near pi / 2,
whose error is a few units of the angle's last place, not of the cosine's.
That is the method's own error, and the reason it is a named algorithm and
not part of the default.

- **Uncertain inputs.** The box is cut at a = 0 and b = 0 as above; on each
  piece [h] is taken from the pieces' intervals and [th] from Lemma K's
  enclosure over the box.
- **Non-finite parts.** CUDA's kernel returns C99's values for a z with a
  part that is not finite, before any polar step: on the GB10 all 33
  pairings of an infinity or NaN with 0, -0, 3, -3, inf, -inf, and NaN give
  the reference's special value, in complex64 and in complex128. So there
  `sqrt_polar` is the default model: the reference's value, with both
  infinities allowed for sqrt(-inf + i NaN).
- **Zero.** A zero z is not set apart: h = 0 and r = 0, and each part is
  r times a finite cosine or sine, a zero. Its sign is the factor's, and
  the cosine of half of the rounded pi is negative in float32, where
  CUDA returns sqrt(-0 + 0 i) = -0 + 0 i. A zero of either sign is within
  the bounds.
- **A negative real part.** For the same reason the real part beside the
  negative real axis can be negative (CUDA's float32 sqrt(-3 - 0 i) is
  -7.6e-8 - 1.73 i). The interval [c] holds such values, so they are
  covered and need no rule.
- **Overflow.** Where [h] reaches C's threshold (for a library function
  that is C's largest value, Lemma 1), h may be an infinity, r with it, and
  each part an infinity or NaN: the flags are set. CUDA's float64
  sqrt(-M + i) is inf + i inf for the largest value M, since its hypot
  returns an infinity there.
- It has no `run()` and no error model: no rounding sequence is fixed, and
  its error depends on the angle.
- **Checks.** PyTorch's CUDA outputs on the GB10 lie inside on 100,000
  values in each precision (random ones, and ones with a tiny real or
  imaginary part) and on the 67 special, zero, subnormal, and near-largest
  inputs. CUDA's largest error is 2.00 units of the larger part's last
  place in float32 and 2.12 in float64, where the bound's largest is 6.25
  and 4.99. The default model rejects 43,709 and 46,510 of those outputs,
  whose smaller part is off.
- **The backward** is the division above on `sqrt_polar`'s forward bounds.
