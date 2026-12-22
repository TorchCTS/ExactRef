# log: proof

`exactref.log(x)` is the elementwise natural logarithm. This file proves
that its reference output is the exact log(x) rounded once, and that
`tolerance()` bounds every correct implementation, for real, integer,
bool, and complex inputs.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place; its default is 1 (`foundations.md`, Elementwise library functions).

## The reference output

For a finite x > 0, x != 1, of a binary format, x is a dyadic number and
log(x) is transcendental (`foundations.md`, Transcendental values). So it is
never where a rounding changes, and the reference is its one rounding to O
from one unit interval at P + 2 bits, P = max(precision of O, 128),
found by refining Lemma Y's enclosure, whose width is relative to |log x|
and so stays tight next to x = 1. `rounded` holds that rounding and `exact`
the interval. log(1) = +0 exactly.

**Special values.** log(+0) = log(-0) = -inf; the logarithm of a negative
value or of -inf is NaN; log(+inf) = +inf; log(NaN) = NaN.

**Integer and bool inputs.** The output is float32 unless `dtype` says
otherwise, as PyTorch gives. The reference is the logarithm of the integer
itself, rounded once.

**Range.** |log x| is at most 745 for every x a format holds, and next to 1
it is at least half of |x - 1|, far above every format's smallest normal
number but float8_e3m4's (0.25): log(1.0625) = 0.0606 is below it. So the
value overflows no format, and is subnormal only in an O narrower than the
input's format or a compute format of float8_e3m4. The bounds are unaffected:
the model has no exponent limit.

## The model, uncertain inputs, and the normal answer

log increases on (0, inf), and the sections of `foundations.md`, Elementwise
library functions (The model, Uncertain inputs, and The normal answer), hold
for it as written, with Lemma Y in Lemma X's place. Three points are log's own.

- log takes both signs, so no value of S(v) is left out: where u ulp_C(v)
  reaches past zero, the values of the other sign are in S(v).
- An uncertain input whose range is below zero throughout gives NaN alone.
  One whose range holds zero or a negative value may give -inf or NaN, and
  no lower bound holds: there is no bound, and every flag is set.
- A stored value that may be +inf may give +inf, and one that may be -inf
  or NaN may give NaN.

With flush, an x that is subnormal in C may be read as a zero, whose
logarithm is -inf: the flag is set.

## The backward

With the output gradient g, grad_x = g / x, a quotient of two values of the
format: it is `divide`'s reference, rounded exactly, ties included, and its
tolerance and normal answer are `divide`'s (`divide.md`), one rounded
division in C. The derivative does not exist for x <= 0, and there PyTorch's
choice is followed (the scope's Conventions): its formula g / x by IEEE rules
on exact values, which is `divide`'s value as well: the finite g / x at a
negative x, an infinity at a zero (NaN for a zero g), and a zero of the
quotient's sign at an infinite x. Integer inputs have no gradient.

## Complex inputs

`foundations.md`, Elementwise library functions, Complex inputs, states what
the six functions share. For z = x + i y not zero, log(z) = log|z| + i atan2(y,
x).

**The two parts.** The real part is log(x**2 + y**2) / 2, with the sum of
squares formed exactly (a dyadic), by Lemma Y: transcendental unless
x**2 + y**2 = 1, where it is +0 exactly (for dyadic parts only the four
points +-1 and +-i). Its enclosure is relative to the value, so it is tight
next to the unit circle. The imaginary part is the principal angle by
Lemma K, with y's sign bit: a zero of y's sign on the positive real axis,
+-pi on the negative one, and otherwise a transcendental number (a rational
multiple of pi on the axes and diagonals, or the arctangent of a rational
that is not 0 or +-1). At z = 0 the real part is -inf and the angle that of
the zeros' signs.

**Special values.** C's Annex G: a NaN part gives NaN + i NaN, but
+inf + i NaN where the other part is infinite; otherwise an infinite part
gives +inf with the angle of the direction, a multiple of pi / 4.

**The standard model** is glibc's sequence (`s_clog_template.c:40-100`),
rebuilt bit for bit on 1,572,864 inputs. With a the larger and b the smaller
of |x| and |y|, the real part is fl(log1p(d) / 2), where

- d = fl(b b) if a is 1;
- d = <fl(fl(a - 1) fl(a + 1)) + b b> if 1 < a < 2 and b < 1, the product
  alone where b is below C's epsilon, or where a is in [1/2, 1) and b is
  below half of it;
- d = a**2 + b**2 - 1 rounded once if a is in [1/2, 1) and <a a + b b> is at
  least 1/2;

and elsewhere log(hypot(a, b)); where glibc scales the parts first, by 2**-1
past half of C's largest value (b to 0 below twice the smallest normal number)
or by 2**p (p the precision) with both parts below the smallest normal number,
fl(log(hypot(a', b')) - fl(scale ln 2)) of the scaled parts, with ln 2 as C
holds it (M_LN2), the logarithm within its `ulps` of log(hypot(a', b')). The
branches are decided on the exact a a + b b, which the comparison's 2**-20
margin covers, so a sum past C's range only selects a branch. The imaginary
part is atan2(y, x). Over a box, the real part's bound is the hull of every
branch some point of the box selects (`clog_branches`), each over the box; d
grows with a and with b, so each branch's range comes from the box's ends, and
the comparison with 1/2 is taken both ways within 2**-20 of it. Next to the
unit circle this model is a few units wide. The normal answer
(`foundations.md`, Elementwise library functions, Complex inputs, The normal
answer) is glibc's branch at the point, with <a a + b b> compared with 1/2 as
fl(fl(a a) + fl(b b)), and with the scaled step as glibc computes it,
fl(log(hypot(a, b)) - fl(scale fl(ln 2))) for the power of two 2**-scale; at a
zero z it is -inf with an imaginary part of pi or 0 by x's sign bit, taking y's
sign.

**`hypot`** is (log(hypot(x, y)), atan2(y, x)) everywhere, the macOS CPU's and
CUDA's sequence. Next to the unit circle hypot's one rounding is a large part
of |z| - 1, so the real part loses its value there (errors past ten million
units were measured), and this model's bound is that wide. **`sqrt_sum`** has
log(sqrt(<x x + y y>)) for the real part, MPS's, with Metal's special values
(`foundations.md`, Elementwise library functions, Complex inputs, Metal's
special values).

**`norm_log1p`** is MSVC's sequence, the Windows CPU's: the imaginary part
atan2(y, x), and the real part `_Log_hypot` of a >= b, the parts'
magnitudes. Where b = 0 it is log(a). Where a lies strictly between tiny and
huge (2**-51 and the float32 value below 2**63 for float32;
1.4156865331029228e-146 and 6.703903964971298e+153 for float64), with
n = <fl(a a) + fl(b b)>: 0.5 P(fl(b b)) where a = 1 (which returns there),
else 0.5 P(v) where 0.5 < n < 3 with v = a a + b b - 1, and else
0.5 log(n), each halving rounded. Elsewhere a and b are scaled by 2**-e, e = ilogb(a) (b' rounded
where it falls below the smallest normal value), and the real part is
fl(fl(r + fl(e c_l)) + fl(e c_m)) with r = fl(0.5 log(<a' a' + fl(b' b')>))
and ln 2 = c_m + c_l (c_m = 22713 / 32768 exactly, c_l the float64 constant
as C holds it). v comes from exact squares: for float32 in float64, where
a a - 1 is exact and the sum is rounded once, so within 2**-53 |v| of the
exact value, then rounded to float32; for float64 as a double-word sum
(`_Norm_minus_one`), where the low part of fl(a a) and the roundings of low
parts in `_Add_small_x2` and `_Add_x1` are each within 2**-106 of a a,
|a a - 1|, b b, or |v|, in all below 2**-106 (a a + 3 |a a - 1| + 2 b b + |v|),
then rounded once. The model widens the exact v by that much (twice it for
float64) and rounds it once.

P is MSVC's `_Logp1`: fl(log(fl(1 + v))) for v <= -0.5 or v >= 2;
fl(v - fl(fl(0.5 v) v)) where |v| is below C's epsilon 2**(1 - p) (p the
precision); else fl(log(s0) + fl(s1 / s0)) with s0 = fl(1 + v) and
s0 + s1 = 1 + v exactly. There |s1 / s0| <= 2**-p, so log(s0) + s1 / s0
differs from log(1 + v) by s1 / s0 - log(1 + s1 / s0), below
2**(-2p - 1) (1 + 2**-p), and fl(s1 / s0) from s1 / s0 by at most 2**-2p:
the model takes log of the exact 1 + v, widens it by 2**(1 - 2p), then by
log's error at the largest magnitude log(s0) may have (log(s0) lies within
2**(1 - p) of log(1 + v), and the error's unit doubles past a power of two),
and rounds the sum once. Every branch a point of the box may
take is in the hull.

**The backward.** grad_z = grad / conj(z): `divide`'s exact complex
quotient, with its bounds (Smith's method) and normal answer
(`divide.md`).
