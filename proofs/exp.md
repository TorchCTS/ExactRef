# exp: proof

`exactref.exp(x)` is the elementwise exponential. This file proves that its
reference output is the exact e**x rounded once, and that `tolerance()`
bounds every correct implementation, for real, integer, bool, and complex
inputs. Its model, uncertain inputs, and normal answer are those of
`foundations.md`, Elementwise library functions, with f = exp; this file
states what is exp's own.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place (`foundations.md`, Elementwise library functions); its default is
1.

## The reference output

For a finite x != 0 of a binary format, x is a dyadic number and exp(x) is
transcendental (`foundations.md`, Transcendental values). So it is never
where a rounding changes, and the reference is its one rounding to O from
one unit interval at P + 2 bits, P = max(precision of O, 128), found by
refining Lemma X's enclosure. `rounded` holds that rounding and `exact` the
interval. exp(0) = 1 exactly, for a zero of either sign, and `exact` stores
1.

**Special values.** exp(+inf) = +inf, exp(-inf) = +0, and exp(NaN) = NaN.

**Integer and bool inputs.** The output is float32 unless `dtype` says
otherwise, as PyTorch gives. The reference is the exponential of the integer
itself, rounded once.

**Far outside the format.** exp(x) is finite and positive for every finite x,
so the reference is never an infinity or a zero by the value: where exp(x)
is past O's largest value it is rounded as any such value is (to nearest: an
infinity; toward zero: the largest value), and where it is below O's
smallest step likewise (to nearest: +0; toward +inf: the smallest step). For
|x| >= 2**21 the kernel does not enclose the value. There
e**|x| > 2**(1.44 * 2**21), and with any factor c of a format,
2**-LIMIT <= |c| <= 2**LIMIT (LIMIT = 2**20), the value c e**x is past
2**(1.9 * LIMIT) in magnitude, or below 2**(-1.9 * LIMIT). So the kernel
puts a point beyond 2**LIMIT, or below 2**-LIMIT, in the value's place
(`foundations.md`, Elementwise library functions, Far outside the format).

## The model

`foundations.md`, Elementwise library functions, The model, with f = exp,
which is never negative: a library exponential in C within u units in the
last place of the exact value, then the output's rounding.

## Uncertain inputs

`foundations.md`, Elementwise library functions, Uncertain inputs, with
f = exp, each end widened at its own binade, the lower end to
P (1 - c 2**(1 - p)) instead where that is lower and the range reaches the
power of two P above it (`foundations.md`, A library value over a positive
range, with its power-of-two case), and:

- An x_hi at or past 2**21 gives the upper end as a point beyond every
  format (Far outside the format); an x_lo below -2**40 gives the lower end
  0.
- A stored -inf gives exp's +0, so the lower end is 0 there.

## The normal answer

`foundations.md`, Elementwise library functions, The normal answer:
fl_O(fl_C(exp(x))).

## The backward

With the output gradient g, grad_x = g exp(x). For finite g != 0 and
x != 0 it is a nonzero rational times a transcendental number, so it is
transcendental, and the reference is its one rounding from one unit
interval of |g| times Lemma X's enclosure (the product of two dyadics is
exact). At x = 0 it is g exactly. Integer inputs have no gradient.

**Special values.** PyTorch's formula, grad * result, by IEEE rules on exact
values, with result = exp(x): for a finite x it is positive and finite,
however far outside the format, so g exp(x) keeps g's sign and is never a
zero or an infinity by the value.

| | x finite | x = +inf | x = -inf | x NaN |
|---|---|---|---|---|
| g finite, nonzero | g exp(x), rounded once | inf of g's sign | zero of g's sign | NaN |
| g = +-0 | +-0 | NaN | +-0 | NaN |
| g = +-inf | +-inf | +-inf | NaN | NaN |
| g NaN | NaN | NaN | NaN | NaN |

**The model.** PyTorch computes grad * result on the forward's stored
result. The model is that product, by `multiply`, on the forward's result
read by its finite range: the library exponential within u units, then the
product rounded in C, then the rounding to O, the product taken at the
corners of its inputs' ranges (`multiply.md`; `foundations.md`, A step at
the corners of its inputs' ranges). Its range is measured from this
gradient's own reference (Lemma 3) and holds it, and over earlier results'
boxes the exact gradient rounded once at each of their values
(`foundations.md`, A chain's range holds the reference). The normal answer
is the chain's.

## Complex inputs

For z = x + i y, exp(z) = e**x cos y + i e**x sin y. What the complex
functions share (the forms of a part, the bounds, the library rule, special
values, uncertain inputs, the normal answer, and Metal's special values) is
in `foundations.md`, Elementwise library functions, Complex inputs.

### The two parts

**exp.** For y != 0 both parts are irrational: 2 e**x cos y and
2 i e**x sin y are e**(x + i y) +- e**(x - i y), sums of exponentials with
the distinct nonzero exponents x +- i y (`foundations.md`, Sums of
exponentials; for x = 0 the exponents are +- i y). cos y and sin y are not
zero for a dyadic y != 0, so each part has the sign of its factor. For y = 0
the imaginary part is a zero of y's sign and the real part is the real
function. The reference is e**x cos y and e**x sin y by interval products.

**Far outside the format.** For |x| >= 2**21 the parts are beyond every
format (Far outside the format, above) once cos y and sin y are known not
to be zero, which their enclosures show at some precision below the cap: a
part is then at least 2**(1.44 * 2**21 - 2**14) in magnitude, or below
2**(-1.44 * 2**21). The kernel puts a point there with the factor's sign.

**Special values.** The Linux CPU's, which are C's Annex G with glibc's
choice where C leaves a zero's sign open: exp(x +- i 0) = exp(x) +- i 0 for
every x, NaN included; a finite x with an infinite or NaN y gives
NaN + i NaN; exp(+inf + i y) is (+inf cos y, +inf sin y) for a finite
y != 0 and +inf + i NaN for an infinite or NaN y; exp(-inf + i y) is a zero
in both parts, with cos y's and sin y's signs for a finite y != 0, and
+0 with y's sign otherwise (+0 for a NaN y); a NaN x with y != 0 gives
NaN + i NaN.


### The model

The standard model is the sequence PyTorch's Linux CPU kernel computes,
glibc's: E = exp(x), c = cos(y), and s = sin(y) by real library functions,
each within its `ulps` of the exact value in C (default 1), and the two
products rounded, (fl(E c), fl(E s)). Where x passes glibc's
t = (int) (emax fl(ln 2)) (88 for float32, 709 for float64), c and s are
each first multiplied by fl(exp(t)), rounded, and x' = fl(x - t); where x'
passes t again, c and s are multiplied by it once more and x'' = fl(x' - t);
E is then exp of the last of x, x', and x'', or, where x'' still passes t,
the largest finite value. A box on both sides of a comparison takes both
branches, their parts joined.

**`fused`** (`exp_algorithm(fused=True)`) is MSVC's sequence, the Windows
CPU's: (E(x, c), E(x, s)) with c and s library values of cos y and sin y,
where E(x, c) = c e**x is one routine (MSVC's `_FExp` for float32 and `_Exp`
for float64: a rational approximation of e**g, for x less a multiple k of
ln 2, times c, then scaled by 2**k). No rounding separates e**x from the
product, so the model takes E as one library value of exp: within exp's
`ulps` of the exact c e**x over the box's x and c. The routine rounds
2 q c (2 q, q near e**g, lies in (1.41, 2.83)) before the scaling; where c is
below the smallest normal number that rounding is to the subnormal grid,
within half its spacing of 2 q c, as if c were within that much of itself, so
the model widens c by it there; a zero c the routine returns as it is. Where
c e**x passes the format by more than exp's `ulps`, E is an infinity of c's
sign (`foundations.md`, Elementwise library functions, Complex inputs,
Infinities); where it may pass it and may not, the element has no bound.

**`products`** (`exp_algorithm(products=True)`) is Metal's kernel, MPS's:
E = fl(e**x), one library value of exp with no scaling, then (fl(E cos y),
fl(E sin y)), or (E, 0) where y = 0. Unlike glibc's sequence it does not
scale past t: where e**x passes the format, E is an infinity and each
product an infinity of its factor's sign, though the exact parts may be
finite (MPS gives inf + inf i at 89 + i in complex64); where E may pass it
and may not, the element has no bound. sigmoid's `divided` takes exp(-z)
the same way.


### The normal answer

`foundations.md`, Elementwise library functions, Complex inputs, The normal
answer, with exp's sequence, glibc's (`s_cexp_template.c`): where |y| is at most
C's smallest normal value, sin y is y and cos y is 1; where x passes t, cos y
and sin y are each multiplied by fl(exp(t)) and x is reduced by t, at most
twice, and where x still passes t the parts are C's largest value times them;
otherwise the parts are fl(fl(exp(x)) c) and fl(fl(exp(x)) s).

### The backward

grad_z = grad conj(exp(z)), PyTorch's formula. For a finite z and grad each
part is a sum of two products of a part of grad and a part of exp(z). The
reference rounds it once from interval sums of those products, a term with a
zero factor left out. With both parts of grad not zero, a part of the
gradient is zero only if tan y is rational, which it is not for a dyadic
y != 0 (it would make e**(2 i y) algebraic); so no nonzero sum is zero, and
the refinement ends. Where a part of z or grad is not finite, or a factor is
a zero, the value is the formula's by IEEE rules on exact values, as
PyTorch's complex product computes it, (a c - b d) + (a d + b c) i: a
product of an infinity and a zero is NaN, and a sum of two zeros of opposite
signs takes the rounding mode's zero (`term_mul`, `term_add`). The model is
`multiply` on the conjugate of the forward's result as an earlier result,
measured from this reference (Lemma 3); the normal answer is the chain's.

**Far multipliers.** For |x| >= 2**21 the kernel does not enclose e**x (Far
outside the format), and a stand-in for each part of the multiplier
M = e**x (cos y - i sin y) would keep only the parts' signs: a part of g M,
a sum of two products, could then take the wrong sign or a false zero. So the
kernel holds M as the positive scale e**x times its ratio parts
(cos y, -sin y) (`multiplier_parts`) and forms R = g (cos y - i sin y) from
their enclosures by the rules above. A part of R that is a zero, an infinity,
or NaN is that part of the gradient (e**x times a zero is that zero, times an
infinity that infinity). A finite one is refined until its enclosure has one
sign and is at least 2**-LIMIT in magnitude; it is not zero (the argument
above), so that ends below the cap unless |R| is below 2**-LIMIT, where the
operation raises. The gradient's part is then e**x R with R's sign: at least
2**(1.44 * 2**21 - LIMIT) > 2**LIMIT in magnitude for x > 0, and for x < 0 at
most 2**(-1.44 * 2**21) 2 |g| < 2**-LIMIT (|g| < 2**(2**14 + 1)), so beyond
every format either way, and the kernel puts a point there with that sign
(Far outside the format).
