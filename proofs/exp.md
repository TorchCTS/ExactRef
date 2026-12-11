# exp: proof

`exactref.exp(x)` is the elementwise exponential. This file proves that its
reference output is the exact e**x rounded once, and that `tolerance()`
bounds every correct implementation, for real, integer, bool, and complex inputs. Its
sections The model, Uncertain inputs, and The normal answer are written for
any library function f that increases, and the other functions' proofs cite
them.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place (`foundations.md`, Notation); its default is 1: the functions that
PyTorch's CPU kernels call are within 1 unit in the last place of the exact
value.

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
2**(1.9 * LIMIT) in magnitude, or below 2**(-1.9 * LIMIT). A value beyond
2**LIMIT, or below 2**-LIMIT, rounds to every accepted format by its sign
and the rounding direction alone, and is stored in `exact` with its
out-of-range mark (`foundations.md`, The exact output). So the kernel puts a
point beyond that bound in the value's place (`enclose`): it rounds as the
value does, compares as the value does with every rational below 2**LIMIT
and above 2**-LIMIT in magnitude, and gets the same entry.

## The model

The model has one step before the output's rounding: a library function f
in C, within u units in the last place of the exact value,

    Q in C,    |Q - v| <= u ulp_C(v),    v = f(x).

With u = 1/2 the step is a correct rounding, as `sqrt.md`, The model, takes
it. An implementation may also leave the rounding to C out, as with every
model rounding (`foundations.md`, Notation and Lemma V). So its value before
the final rounding is v itself or a value of the set

    S(v) = { c in C : |c - v| <= u ulp_C(v) },

and its output is fl_O of that value.

**The bounds.** S(v) is a run of neighbouring values of C, from a lowest
c_lo to a highest c_hi. Rounding to O is monotone, so the outputs run from
fl_O(min(v, c_lo)) to fl_O(max(v, c_hi)), both attained, and the reference
fl_O(v) is among them. The finite range is those two ends, and the tolerance
is the larger distance from the reference to them: differences of values of
O, so exact. This is the exact worst case over the model's implementations.

*Finding c_lo and c_hi* (`errors.c`'s `library_values`). A value c of C is
in S(v) exactly when |v| <= |c| + u ulp_C(v) and |v| >= |c| - u ulp_C(v).
ulp_C(v) is a power of two fixed by v's binade, which v's unit interval
gives, and each side is a comparison of |v| with a rational: exact by
`foundations.md`, Transcendental values (Comparing with a rational), and by
exact arithmetic at the function's exact cases. The search starts from the
unit interval's ends shifted by u ulp_C(v), rounded toward the value: where
both ends give one value of C it is the answer. Otherwise, going from the
outer value toward the inner one, the values of C are out of reach up to a
point and in reach from there on, so halving that run with the comparison
finds the first in reach, a value on C's grid at its own binade. Where
u ulp_C(v) reaches a binade or more below v, C's grid there is finer than
the unit interval, and the run may be many values long.

**A function that is never negative.** No exponential is below zero. Where
u ulp_C(v) reaches below zero (a v within u of C's smallest steps), the
values of S(v) below zero are left out and zero is the lowest: an
implementation whose exponential is negative is not within the model.

**Overflow of C.** Where v is past C's overflow threshold, or a value past
C's largest one is within u units of v, the case is an infinity (NaN in a C
without one), and its flag is set (`foundations.md`, Lemma 3).

**Values far outside both formats.** A v more than 256 binary places beyond
the larger of C's and O's largest values, or below the smaller of their
smallest steps, is replaced by the point 256 places beyond (`stand_in`).
u is a ratio of two integers below 2**63, so every rational the bounds
compare v with (a value of C or O, plus or minus u ulp_C, and the thresholds
between them) lies within 2**64 of the formats' ranges: v and the point are
on the same side of each. The point is the middle of a unit interval that
lies wholly beyond as well: above, 3 2**(H - 1), the middle of
[2**H, 2**(H + 1)] for H the larger largest exponent plus 256; below, 2**L,
the middle of [0, 2**(L + 1)] for L the smaller smallest step's exponent
less 256. Shifted by u ulp_C, 2**(H - (p - 1)) u for C's precision p, the
interval's ends stay at least 2**(H - (p - 1)), beyond every format, for
u <= 2**(p - 1) - 1, as v's own do at v's binade, so each end rounds to the one value v's own ends give, and
the search finds c_lo and c_hi at once. A larger u, a library error of the
value's own size, is measured at the point's binade.

**Integer inputs.** PyTorch first converts an integer input to float32, to
nearest even. That conversion is a model rounding, made or left out: x is x
itself or fl_32(x), and the outputs are those above for each of the two,
their ranges joined (`quotient_operand_readings`).

**Flush to zero.** With `flush_to_zero`, an x that is subnormal in C may be
read as a zero of its sign, and a value below C's smallest normal number, or
a library value that is, may be produced as zero. Each adds its case.

## Uncertain inputs

An input that is an earlier result is any value within its radius of its
midpoint: x in [x_lo, x_hi] (`foundations.md`, Results as inputs).

- f is increasing, so the exact value lies in [f(x_lo), f(x_hi)], each end
  taken by the function's lemma, rounded outward. Lemma 1 with u widens that
  interval for the library function, and Lemma 3 gives the bounds. No
  exponential is below zero, so a lower end that the widening puts below 0
  is 0.
- An exponential's interval may span many binades, so for exp and expm1
  each end is widened at its own binade instead (`foundations.md`, A
  library value over a positive range, In a format's range): a library
  value of a v there lies within u ulp_C(v) of v, so the upper end becomes
  f(x_hi) + u ulp_C(f(x_hi)), clipped to C's largest value L, and the lower
  end the lowest of v - u ulp_C(|v|) over the interval, f(x_lo)'s or that at
  a power of two the interval holds (the one above f(x_lo), or the largest
  at most f(x_hi)). With flush, a lower end that is positive and below C's
  smallest normal number is 0. Where that lowest value is above C's largest
  value L, every v of the interval is more than u ulp_C(v) past L, so no
  library value of it is finite: the finite values are the v themselves
  (the rounding left out), and the lower end stays f(x_lo). Each end is
  narrowed to C's grid and joined with the interval, which holds the values
  with the rounding left out.
  Lemma 3 then widens each end by the final rounding's error at that end's
  own binade (`foundations.md`, Lemma 3).
- An x_hi at or past 2**21 gives exp's upper end as a point beyond every
  format (Far outside the format); an x_lo below -2**40 gives the lower end
  0.
- v + u ulp_C(v) rises with v, so where f(x_hi) + u ulp_C(f(x_hi)) reaches
  L + ulp_C(L), the value past L, a library value may be +inf (The model,
  Overflow of C), and +inf is among the flags (NaN in a C without
  infinities); where it does not, no v of the interval reaches it.
- Where f(x_hi) is past what Lemma 1 bounds (L, or C's threshold for
  u = 1/2), exp and expm1 overflow only to +inf: f(x) is finite and above
  -1 for every finite x. Each v in [f(x_lo), f(x_hi)] gives +inf, v itself
  (the rounding left out), or a value c of C with
  v - u ulp_C(v) <= c <= L. So every value before the final rounding lies
  in [lower end, f(x_hi)], the lower end as above, or is +inf. Lemma 3
  gives the bounds, with +inf among the flags and no finite range where the
  lower end rounds past O's largest value.
- An upper end past 2**(e_O + 1), O's largest value in
  [2**e_O, 2**(e_O + 1)), is held there: every value from there up rounds
  to O alike, so the outputs are unchanged and Lemma 3's error is taken
  within O's range.
- A stored value that its flags allow to be +inf may give +inf, and one
  that may be NaN may give NaN. A stored -inf gives exp's +0, so the lower
  end is 0 there.
- Where the reference is not finite but a finite value may have been
  stored, there is no bound (`foundations.md`, Results as inputs).

The reference uses the midpoint, as every operation does.

## The normal answer

The function is not a sum, so its normal answer is the model with every
rounding made, each to nearest with ties to even, on the input's normal
value (the scope's term, Normal answer):

    fl_O(fl_C(f(x))),

with an integer x converted to float32 first, and with flush a subnormal x
read as zero. fl_C(f(x)) is the rounding of v's unit interval at C's
precision plus 2 bits, or of the exact value at an exact case. It is one of
the model's implementations, so it lies within the tolerance.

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

For z = x + i y, exp(z) = e**x cos y + i e**x sin y. This section also
states what the other functions' Complex inputs sections share.

### The two parts

**Forms.** Each part of a value is held in one of four forms
(`elementary_complex.c`): a special value or a zero with its sign; an
exactly known dyadic; a value inside a dyadic interval; or an exactly known
dyadic plus an offset inside an interval. A part in the third form is
rounded once its interval's two ends round alike and the interval is on one
side of zero; one in the fourth form by the sign of its offset
(`foundations.md`, Deciding a rounding by a sign), which holds a value closer
to -1 or 1 than any precision resolves. Until then the precision doubles,
from 144 bits to the cap. Every part that is not exactly known is irrational
(below), so no part sits where a rounding changes and the refinement ends
unless the cap comes first, where the operation raises
`ReferenceUnavailableError`. The enclosures come from Lemma X (exp), Lemma J
(exp - 1), Lemma Z (cos and sin), Lemma Y (log), and Lemma K (atan2), joined
by interval arithmetic rounded outward.

**exp.** For y != 0 both parts are irrational: 2 e**x cos y and
2 i e**x sin y are e**(x + i y) +- e**(x - i y), sums of exponentials with
the distinct nonzero exponents x +- i y (`foundations.md`, Sums of
exponentials; for x = 0 the exponents are +- i y). cos y and sin y are not
zero for a dyadic y != 0, so each part has the sign of its factor. For y = 0
the imaginary part is a zero of y's sign and the real part is the real
function. The reference is e**x cos y and e**x sin y by interval products.

**Far outside the format.** For |x| >= 2**21 the parts are beyond every
format (`exp.md`, Far outside the format) once cos y and sin y are known not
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

**Infinities.** A rounding or a library value whose every point is past the
largest finite value by more than Lemma 1's error there is certainly an
infinity of its sign; one that may reach past it and may not has no bound.
An infinity times a factor of one sign that is never zero is an infinity of
the product's sign (a zero factor would give NaN: no bound). A part that is
certainly an infinity has that infinity as its only output, where the
reference is one too (a finite reference there gives no bound); an infinity
beside a finite value, from two branches, gives no bound.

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
sign (Infinities); where it may pass it and may not, the element has no
bound.

**`products`** (`exp_algorithm(products=True)`) is Metal's kernel, MPS's:
E = fl(e**x), one library value of exp with no scaling, then (fl(E cos y),
fl(E sin y)), or (E, 0) where y = 0. Unlike glibc's sequence it does not
scale past t: where e**x passes the format, E is an infinity and each
product an infinity of its factor's sign, though the exact parts may be
finite (MPS gives inf + inf i at 89 + i in complex64); where E may pass it
and may not, the element has no bound. sigmoid's `divided` takes exp(-z)
the same way.

**Metal's special values.** Metal's kernels (PyTorch's `UnaryKernel.metal`:
exp's `products`, expm1's `difference`, log's `sqrt_sum`, sigmoid's
`divided`, and tanh's `quotient`) take no special case but y = 0, so at an
input with an infinite or NaN part each part is what IEEE 754 makes of the
formula. A part the formula takes through a NaN may be NaN: both parts of
exp, sigmoid (through exp(-z)), and tanh (through tan y) where y is infinite
or NaN, and of tanh where x is NaN; both parts of log where a part is NaN,
whose magnitude sqrt(x x + y y) is then NaN; and expm1's imaginary part at
y = 0 is 0, from its short cut. Elsewhere at such inputs the formula gives
C's special value. Each such part's bounds are NaN beside the reference,
which is always among the outputs (`foundations.md`, Lemma 3). Measured on
MPS (PyTorch 2.15, complex64) at every input with parts from +-0, +-1, 0.5,
-3, +-1e30, +-inf, and NaN and one of them infinite or NaN: these are the
only parts that differ from the reference, and each is covered. Metal runs a
complex32 kernel in float16 (its exp, products, and division), so for complex32
C is float16 (`compute="float16"`): at float32, the default, MPS's complex32
expm1, log, log1p, sigmoid, and tanh fall outside on many inputs.

**Bounds.** The sequence is evaluated on intervals (`program`). A library
function's value over an interval of arguments lies within Lemma 1, at that
function's `ulps`, of the function's exact range there (exp, exp - 1, log,
sinh, tanh, and tan between two poles grow, so their ranges come from the
ends; cos, sin, and atan2 over a box by Lemma Z and Lemma K; cosh from the
least and greatest |x|; hypot from the parts' magnitudes). An operation's
value lies within Lemma 1 of a correct rounding, or is left unrounded, which
also holds a product fused into the sum that follows it. Lemma 1's interval
is cut to C's grid, so with `ulps` 1 a function of an exact argument is one
of the two values of C next to its exact value.

**The library rule.** A library function receives a value of C: where its
argument is an operation's result (which the model holds rounded or left
unrounded) or another library value, the argument's interval is cut to C's
grid first, which keeps every rounded value in it and drops the unrounded
ones between grid values. The inputs are read as given. Where an argument is
exactly 0, C's Annex F fixes the value: exp, cos, and cosh give 1, hypot the
other part's magnitude, and sin, tan, sinh, tanh, log1p, expm1, and atan2 at
a positive x give 0, which is their exact value there and so has no
library error. Without the rule a library within `ulps` of a value far below
C's smallest subnormal step may be a full step from it, and a formula that
multiplies that value by a large factor (log1p's quotient by y next to the
axis) carries the step into the result. The final rounding and the
tolerance are Lemma 3's, per part. The bounds are upper bounds on the
model's outputs: interval arithmetic does not track that two uses of one
value agree.

**No bound.** Where a step may overflow C, divide by an interval that holds
zero, or leave a function's domain, the element has no bound: an infinite
tolerance and every flag.

**Special values.** At a point with a part that is not finite, the bounds are
the special value itself; an angle among them (log's) is a library value of
atan2. A sequence that takes a special value through rounded steps has the
model's range there instead: the standard expm1 at -inf + i y (`expm1.md`)
and `tanh_algorithm(quotient=True)` at +-inf + i y (`tanh.md`).

### Uncertain inputs

An input that is an earlier result is a box: each part within its radius of
its midpoint. The same program runs on the box. Where the sequence branches
on its input, every branch a point of the box selects is evaluated and their
hull taken. A stored part that may be an infinity or NaN gives no bound.

### The normal answer

The standard sequence run once at the input's normal value, read as the real
functions read theirs, with every real library function (exp, expm1, log,
log1p, cos, sin, sinh, cosh, atan2, and hypot) correctly rounded to C and
every operation rounded to nearest with ties to even in C; then each part
rounded to O as the real normal answer rounds its last step, with the
result's rounding and overflow and O's flush threshold. This holds for all
six functions; each one's section names its sequence. Where the model holds a
choice the normal answer takes one:

- a product inside a two-term sum is rounded, not fused;
- log1p's u = fl(z + 1) is the rounded sum;
- glibc's branches are the ones the point selects, and glibc's x2y2m1 is the
  exact a**2 + b**2 - 1 rounded once.

Every step follows IEEE 754 in C, also where the model has no bound: a result
past C's largest value is the infinity of its sign, with flush a result below
C's smallest normal value is a zero of its sign, a division by zero gives the
IEEE quotient (an infinity, or NaN for 0 / 0), log of 0 is -inf, and later
steps take those values by IEEE rules. A library function is rounded from the
enclosure the reference uses, refined until both ends round alike; past the
precision cap the operation raises `ReferenceUnavailableError`. At an input
with a part that is not finite the normal answer is the reference's special
value, but where the standard sequence takes it through rounded steps
(expm1's at -inf + i y, `expm1.md`), which the normal answer runs. The named algorithms have no normal answer: `normal()` raises
`NotImplementedError`.

It lies within the tolerance: each library value is within half a unit of its
exact value, inside its `ulps`, each operation is a correct rounding, and each
branch is the point's, so it is one of the model's executions.

For exp the sequence is glibc's (`s_cexp_template.c`): where |y| is at most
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
