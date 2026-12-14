# log1p: proof

`exactref.log1p(x)` is log(1 + x), elementwise. This file proves that its
reference output is the exact value rounded once, and that `tolerance()`
bounds every correct implementation, for real, integer, bool, and complex inputs.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place (`foundations.md`, Elementwise library functions). Its default is
1.0001. For |x| below 2**-125 the exact value is x less about x**2 / 2, within
2**-100 of a unit of x itself, and the function PyTorch's CPU kernels call
returns x or a value one step from it on either side there: on the far side
that is 1 unit and less than 2**-100 of a unit more (measured on every float32
input: 8,388,608 of them, and no other input is past 1 unit). The default
admits a full step from an exact value that lies beside a value of the format,
and no second step.

## The reference output

For a finite x > -1, x != 0, of a binary format, y = 1 + x is a positive
dyadic number other than 1, formed exactly (`dyad_add_exact`: an x of
exponent e gives a y of at most max(1, -e) + p bits), and log(y) is
transcendental (`foundations.md`, Transcendental values). So it is never
where a rounding changes, and the reference is its one rounding to O from
one unit interval at P + 2 bits, P = max(precision of O, 128), found by
refining Lemma Y's enclosure of log(y). That enclosure's width is relative
to |log y|, so next to x = 0, where log(fl(1 + x)) loses the value, it does
not. `rounded` holds that rounding and `exact` the interval. log1p of a zero
is that zero, with its sign.

**Special values.** log1p(-1) = -inf; log1p of a value below -1, or of
-inf, is NaN; log1p(+inf) = +inf; log1p(NaN) = NaN.

**Integer and bool inputs.** As log's: float32 unless `dtype` says
otherwise, and the reference is the function of the integer itself.

## The model, uncertain inputs, and the normal answer

log1p increases on (-1, inf), and the sections of `foundations.md`, Elementwise
library functions (The model, Uncertain inputs, and The normal answer), hold
for it as written, with Lemma Y on the exact 1 + x in Lemma X's place, and with
`log.md`'s three points, the domain's edge at -1 in place of 0: an uncertain
input below -1 throughout gives NaN alone, and one whose range holds -1 or a
value below it has no bound.

## The backward

With the output gradient g, grad_x = g / (1 + x), a quotient of g and the
exact 1 + x: a rational number, rounded exactly, ties included, as `divide`
rounds a quotient (`divide.md`, The reference output), from the integers of
g and of 1 + x.

**Special values.** PyTorch's formula, grad / (x + 1), by IEEE rules on
exact values, with x + 1 the exact sum: an infinite x stays that infinity,
-1 + 1 is +0, and the quotient then follows `divide`'s rules. So the
gradient at x = -1 is an infinity of g's sign (NaN for a zero g), below -1
it is the finite quotient, and at an infinite x it is a zero of the
quotient's sign.

**The model.** PyTorch computes grad / (x + 1). The model is that sum and
that quotient, by `add` and `divide`: the sum rounded in C, the division
rounded in C, then the rounding to O. Its range is measured from this
gradient's own reference (Lemma 3) and holds it (`foundations.md`, A chain's
range holds the reference). The normal answer is the chain's.

## Complex inputs

`foundations.md`, Elementwise library functions, Complex inputs, states what
the six functions share.

**The two parts.** log1p(z) = log(u) with u = (1 + x) + i y, the sum 1 + x
exact: `log.md`'s two parts at u. At a zero z PyTorch returns z, both zeros
with their signs; at z = -1 the real part is -inf.

**Special values.** A NaN part gives NaN + i NaN (PyTorch's correction
multiplies by a NaN); otherwise log's, an infinite part giving +inf with the
angle of the direction.

**The standard model** is PyTorch's corrected form as its Linux CPU computes
it: u = fl(z + 1); L = log's model at u; q = z / fl(u - 1) by c10's
division, Smith's method on z itself (a reciprocal and then a product would
round differently); the complex product L q; and
z itself where u is 1, L where fl(u - 1) is x. For an exact input the two
tests are decided from the rounding of 1 + x in C, and the model also holds
the sum left unrounded where it is a value of C (log takes a value of C:
`foundations.md`, Elementwise library functions, Complex inputs, The library rule); for a box every outcome is taken, u a value of
C. For an exact input each rounding of 1 + x (ties to even or away: one value
unless 1 + x is a midpoint of C) is its own branch at its own u, with log and
atan2 there: z where u is 1 and y is 0; log(u) where fl(u - 1), with either
tie rule, is x; else log(u) times the quotient by fl(u - 1) + i y, a point.
A sum left unrounded gives u - 1 = x and takes no quotient. So where
fl(1 + x) is 1 the divisor is 0 + i y, not an interval that holds 0. The normal answer (`foundations.md`, Elementwise library functions, Complex inputs, The normal answer) takes u = fl(z + 1) and its two tests, log's normal
sequence at u, and c10's quotient and product with every step rounded: for
|c| >= |d|, rat = fl(d / c), scl = fl(1 / fl(c + fl(d rat))), and the parts
fl(fl(a + fl(b rat)) scl) and fl(fl(b - fl(a rat)) scl), the parts' roles
swapped otherwise, and a / |c| and b / |d| where both are zero.

**`squares`** is PyTorch's other form, the macOS CPU's and CUDA's: below 1/2
in magnitude, by a hypot within its `ulps`, fl(0.5 log1p(<x fl(2 + x) + y y>))
(x where that sum is 0); else log(hypot(fl(x + 1), y)); the imaginary part
atan2(y, fl(x + 1)). **`direct`** is
(log(sqrt(<x1 x1 + y y>)), atan2(y, x1)) with x1 = fl(1 + x), MPS's.
**`norm_log1p`** is the standard form over `log.md`'s `norm_log1p`
logarithm, the Windows CPU's: c10's formula there calls MSVC's complex log.

**The backward.** grad_z = grad / conj(z + 1), the sum exact: `divide`'s
exact complex quotient of grad by (1 + x, -y) (`complex_quotient_store`).
The model is `add` and `divide` on the conjugate of z.
