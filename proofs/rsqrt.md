# rsqrt: proof

`exactref.rsqrt(x)` is the elementwise reciprocal square root, 1 / sqrt(x).
This file proves that its reference output is the exact value rounded once,
and that `tolerance()` bounds every correct implementation, for real,
integer, bool, and complex inputs, and that the named algorithm
`rsqrt_direct` bounds a one-step reciprocal square root of a real input.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is u, in units of C's
last place (`foundations.md`, Notation).

## The reference output

A finite x > 0 of a binary format is M 2**e with an integer M. Then

    1 / sqrt(x) = sqrt(1 / x) = sqrt(n / M) 2**k,

with n = 1 and k = -e / 2 for an even e, and n = 2 and k = -(e + 1) / 2 for
an odd one: the form of `foundations.md`, Lemma R. By that lemma its rounding
to O is decided by integers in every rounding mode, and `exact` holds the
lemma's entry.

**Exact values and ties.** The value is rational exactly when n / M is the
square of a rational, that is when x is a power of 4; it is then a power of
two. A power of two is no midpoint of a format and not its overflow
threshold, so by Lemma R (3) 1 / sqrt(x) is never a tie, in any format and
for any input format.

**Special values.** IEEE 754's for 1 / sqrt(x), with sqrt(-0) = -0:
rsqrt(+0) = +inf, rsqrt(-0) = -inf, rsqrt(+inf) = +0, and the value at a
negative x, at -inf, or at NaN is NaN.

**Integer and bool inputs.** The output is float32 unless `dtype` says
otherwise, as PyTorch gives. The reference is the value at the integer
itself, rounded once; an integer 0 gives +inf.

## Square roots of fractions under products

Every value of the model below is s sqrt(q) for a sign s and a rational
q >= 0: the input x is sqrt(x**2), a value c of C is sqrt(c**2), and

    sqrt(q1) sqrt(q2) = sqrt(q1 q2),        1 / sqrt(q) = sqrt(1 / q).

So products and reciprocals of the model's values stay in Lemma R's form, and
each is rounded to C, and compared with any value of C, exactly.

For a value t >= 0 of this form write

    lo(t) = min(t, fl_C(t)),        hi(t) = max(t, fl_C(t)),

over the rounding to nearest with either tie rule: the least and the
greatest of what a step gives when its rounding is made or left out. Both are
of the same form (t itself or a value of C), both are attained, and both are
nondecreasing in t, since rounding is monotone.

## The model

rsqrt's standard algorithm is PyTorch's own on the CPU, 1 / sqrt(x), in two
steps before the output's rounding:

    R = the library square root of x in C (within u; default 1/2, correctly rounded),
    Q = fl_C(1 / R).

An implementation may leave either rounding out. Write v1 = sqrt(x), and let
c_lo and c_hi be the lowest and highest values of C that the library square
root may return (`sqrt.md`, The model). The R an implementation holds is one
of those values or, with the rounding left out, v1 itself, so it lies in
[r_lo, r_hi] with

    r_lo = min(v1, c_lo),        r_hi = max(v1, c_hi),

both of which an implementation can hold. Its value before the final
rounding is 1 / R with the second rounding made or not. The reciprocal is
decreasing, and lo and hi are nondecreasing, so that value lies between

    Q_lo = lo(1 / r_hi)        and        Q_hi = hi(1 / r_lo),

and both are attained (by R = r_hi with the rounding that gives the lesser
value, and by R = r_lo with the one that gives the greater). The reference's
value, 1 / v1 unrounded, lies between them.

**The bounds.** Rounding to O is monotone, so the outputs run from
fl_O(Q_lo) to fl_O(Q_hi), both attained, with the reference among them. The
finite range is those two ends and the tolerance the larger distance from the
reference to them: differences of values of O, so exact, and the exact worst
case over the model's implementations.

The correctly rounded 1 / sqrt(x) is always within the bounds: it is
fl_O(1 / v1), between the two ends.

**Overflow and underflow of C.** 1 / c for a value c of C can exceed C's
overflow threshold only when c is subnormal, and then the case is an
infinity (NaN in a C without one), whose flag is set (`foundations.md`,
Lemma 3). A C narrower than the input's format adds the same cases through
r_lo and r_hi.

**Integer inputs.** As in `sqrt.md`: x is x itself or fl_32(x), and the
ranges of the two are joined.

**Flush to zero.** With `flush_to_zero`, an x that is subnormal in C may be
read as a zero of its sign, which gives the infinity of that sign, whose
flag is set; and an R or a Q whose value before its rounding is below C's
smallest normal number may be produced as zero (a flush tested before the
rounding or after it), which gives an infinity (from R) or a zero (from Q).
Each adds its case.

## rsqrt_direct

Some implementations compute 1 / sqrt(x) with one function (CUDA's `rsqrtf`
and `rsqrt`). The named algorithm `rsqrt_direct(ulps)` is that model: one
library function in C within u units in the last place of the exact value,

    Q in C,    |Q - v| <= u ulp_C(v),    v = 1 / sqrt(x),

then the final rounding. This is `sqrt.md`'s model with v in place of the
square root, and its bounds are found the same way: the lowest and highest
values of C within u ulp_C(v) of v, by Lemma R's exact comparisons, then
their roundings to O. Its special values are rsqrt's.

The default u is 5/2 for a C of float32's precision or less and 3/2 for
float64: NVIDIA documents `rsqrtf` within 2 units and `rsqrt` within 1 unit
of the correctly rounded result, which is at most half a unit from the exact
value. It has no `run()`: a one-step function fixes no rounding sequence.

## rsqrt_estimate

`rsqrt_estimate()` describes PyTorch's bfloat16 `rsqrt` (and `x.pow(-0.5)`) on
a Linux ARM CPU: the kernel of `reciprocal.md`, Arm's reciprocal estimate,
with the same two paths. The scalar path is 1 / sqrt(x) with the square root
taken in float32 and rounded to bfloat16 (equal to the correctly rounded
square root on every bfloat16 input, checked in MPFR), then its reciprocal
rounded to bfloat16: this section's model with C bfloat16. The vector path is
`sqrt().reciprocal()`: the square root in float32 rounded to bfloat16 (two
roundings, as the hardware makes them; `csrc/estimate.c` computes the float32
root with an integer square root and its remainder), then the estimate
E of `reciprocal.md`. With FPCR.FZ set the square root reads a subnormal x as
a zero of its sign, whose estimate is an infinity of that sign.

The square root is non-decreasing and the estimate non-increasing in its
input's magnitude (`reciprocal.md`, Lemma E1), so the vector path is
non-increasing in x, and its bounds for an earlier result are found as in
`reciprocal.md`, from the bfloat16 values in reach nearest to zero and
furthest from it; a negative input gives NaN. Over every positive finite
bfloat16 input the vector path and the two roundings are equal on 23,972 and
one step apart on 8,667 (checked exhaustively). The model's range for an
exact input holds the two roundings' value and the correctly rounded
1 / sqrt(x) (The model, the bounds), which differ on some inputs: on 381
positive inputs the range holding both paths spans three values, of which the
middle one is a path's.

The answers are `reciprocal.md`'s: `covers` and `may_be` hold where either
path's do, `tolerance` and `finite_range` are those of the range holding both.
The backward takes PyTorch's formula `(-0.5 * grad) * result**3`, the cube as
two products, each step rounded to bfloat16: on the scalar path `multiply`
three times on the scalar path's forward result, as this section's backward
with C bfloat16 but with the range not widened to hold the reference, on the
vector path `multiply` three times
on an operand holding the estimates, as in `reciprocal.md`. Between the two
paths' gradients up to 5 bfloat16 values lie that neither path gives (MPFR,
the inputs where the paths differ, the gradients 1, 0.7109375, and
1.3671875), so the backward's answers too hold where either path's do. It has
no `run()` and no normal answer.

## Uncertain inputs

An input that is an earlier result is any value in [x_lo, x_hi]
(`foundations.md`, Results as inputs).

- For x_lo > 0: sqrt(x) lies in [sqrt(x_lo), sqrt(x_hi)] by directed dyadic
  arithmetic; Lemma 1 with u widens it for the library square root; the
  reciprocal of that interval, which excludes 0, is taken with its ends
  rounded outward; Lemma 1 widens it for the second rounding; and Lemma 3
  gives the bounds. `rsqrt_direct` takes the reciprocal square root's
  interval and widens it once, with its u.
- Where x_lo <= 0 the input may be zero or negative, and the output an
  infinity of either sign or NaN, with no largest finite value: there is no
  bound, and every flag is set.
- A stored value that may be +inf could be a finite value's place taken by
  an infinity, whose rsqrt is a zero, and a stored value that may be anything
  bounds nothing: there is no bound in either case.

## The normal answer

    fl_O(fl_C(1 / fl_C(sqrt(x)))),

each rounding to nearest with ties to even, on the input's normal value, an
integer converted to float32 first, and with flush an x below its read threshold
(`foundations.md`, Flush to zero between formats, R1) read as zero
and a subnormal step given as zero. It is one of the model's implementations.
`rsqrt_direct` has none.

## The backward

With the output gradient g, grad_x = -g / (2 x sqrt(x)). For finite g != 0
and x > 0, with g = G 2**a and x = M 2**e,

    grad_x = -sign(g) sqrt(g**2 / (4 x**3)) = -sign(g) sqrt(G**2 / M**3) 2**(a - 1 - 3 e / 2),

Lemma R's form with n = G**2 and d = M**3 (and a factor of 2 moved into n
when e is odd). The reference is its one rounding to O. Integer inputs have
no gradient.

**Special values.** The derivative does not exist at x = 0, and there
PyTorch's choice is followed (the scope's Conventions): its formula
(-0.5 * g) * result**3 by IEEE rules on exact values, with result = rsqrt(x)
and rsqrt(-0) = -inf.

| | x = +0 | x = -0 | x = +inf | x < 0, -inf, or NaN |
|---|---|---|---|---|
| g > 0 | -inf | +inf | -0 | NaN |
| g < 0 | +inf | -inf | +0 | NaN |
| g = +0 | NaN | NaN | -0 | NaN |
| g = -0 | NaN | NaN | +0 | NaN |

A NaN g gives NaN; an infinite g gives an infinity of the sign opposite to
its own over a finite positive x, the signs above at a zero, and NaN at
x = +inf. These are the reference's values. The model below reaches NaN in
more cases, which its bounds allow.

**The model** is PyTorch's formula, step by step in C:

    R  = the forward's result (the model above, or rsqrt_direct's),
    P1 = fl_C(R R),
    P2 = fl_C(P1 R),
    H  = fl_C(-0.5 g) (exact unless g is subnormal in C, or longer than C holds),
    D  = fl_C(H P2).

Every R an implementation holds lies in [Q_lo, Q_hi], the forward's two
ends before its final rounding, and R > 0. g is any value that is not NaN:
a zero and an infinity too, with |H| a zero or an infinity. Each product of
nonnegative factors, where it is not a zero times an infinity, is
nondecreasing in each factor, and lo and hi are nondecreasing, so
|D| is NaN or lies between the two chains

    low:   P1 = lo(Q_lo Q_lo),  P2 = lo(P1 Q_lo),  |D| = lo(lo(|g| / 2) P2),
    high:  P1 = hi(Q_hi Q_hi),  P2 = hi(P1 Q_hi),  |D| = hi(hi(|g| / 2) P2),

and each is attained (every step taking the rounding choice that gives its
lo or its hi). Every value in them is a square root of a fraction (Square
roots of fractions under products), so each chain is evaluated exactly. D
has the sign of H. The outputs run between the roundings to O of the two
chains' ends, with the reference among them (it is the chain with no
rounding made, on R = 1 / v1), and the tolerance is the larger distance from
the reference to them: the exact worst case.

A chain whose step overflows C gives an infinity, whose flag is set.

**A zero times an infinity.** The last product is NaN where H is a zero and
P2 an infinity, or H an infinity and P2 a zero. |H| runs from lo(|g| / 2)
to hi(|g| / 2) and P2 from the low chain's to the high chain's, and each end
is attained on its own, so NaN is an output exactly where the least |H| is a
zero and the greatest P2 an infinity, or the greatest |H| an infinity and
the least P2 a zero, and its flag is set there. This happens for g = +-0
where the cube overflows C (in float32, any x below about 2e-26), for an
infinite g where the cube rounds to zero, and for a g so small that -0.5 g
rounds or is flushed to zero where the cube overflows. A chain's own end is
NaN where both of its factors are such a pair. At x = +-0, where R is an
infinity, the table's infinity is joined by NaN where lo(|g| / 2) is a zero.

With flush, an x or g below its read threshold (R1) read as zero adds its case: a zero, or the
special value of the table. A step whose exact value is below C's smallest
normal number may be given as zero, which is lo's value there: a flush
tested before the rounding makes zero of a value that rounds up to the
smallest normal number, and one tested after it does not, and both are
implementations. Where the square root itself may be flushed to zero, R and
its cube are an infinity: an output unless H is a zero, and NaN where the
least |H| is one.

PyTorch cubes the forward's stored output, which is rounded to the dtype.
For a dtype narrower than C that is a rounding in the dtype, which the
model's roundings in C do not include: `tolerance(compute=dtype)` is that
model. (PyTorch's CPU float16 cube is computed in float32 from the float16
result, a mix of the two; it is checked as a chain of products.)

**Uncertain inputs.** For g and x in intervals with x_lo > 0: R lies in the
forward's widened interval; the two products are interval products, each
widened by Lemma 1; H's interval is widened by Lemma 1; the last product is
widened by Lemma 1; and Lemma 3 gives the bounds. Where x_lo <= 0, or a stored g or x
may be non-finite, there is no bound.

**The normal answer** is the model with every rounding made, each to nearest
even, on the inputs' normal values:
fl_O(fl_C(H fl_C(fl_C(R R) R))) with H = fl_C(-0.5 g) and
R = fl_C(1 / fl_C(sqrt(x))).

## Complex inputs

For a complex z = a + b i the output is 1 / sqrt(z), with the principal
square root of `sqrt.md` (Complex inputs), whose notation this section
keeps: |a| = A 2**e, |b| = B 2**e, N = A**2 + B**2, h = |z|, the two parts L
and S of the square root, and sgn(b).

### The reference output

With w = sqrt(z), 1 / w = conj(w) / (w conj(w)) = conj(w) / h. So for a
finite z != 0

    1 / sqrt(z) = (L - i sgn(b) S) / h    for a >= 0,
    1 / sqrt(z) = (S - i sgn(b) L) / h    for a < 0.

Each part's magnitude is a nested root (`sqrt.md`, A nested root) with
V = 1 and D = N:

    L / h, S / h = sqrt((sqrt(N) + s A) 2**m / N) 2**k,    s = +1 for L, -1 for S,

with m of the parity of e + 1 and k = -(e + 1 + m) / 2, since
(h + s |a|) / (2 h**2) = (sqrt(N) + s A) / N * 2**(-e - 1). Its statement
gives each part's one rounding to O in every rounding mode, when the part is
exact, and its entry. For b = 0 the part with S is a zero, and its sign is
the one Smith's formulas give by IEEE rules on exact values (`divide.md`):
+0 as the imaginary part for a > 0, and a zero of b's sign as the real part
for a < 0. So rsqrt(4 - 0 i) = 0.5 + 0 i and rsqrt(-4 - 0 i) = -0 + 0.5 i.

**Special values.** Where z = 0 or a part of z is not finite, the reference
is the complex reciprocal's rule applied to the square root's value
(`divide.md`, Complex operands, with x = 1; `sqrt.md`, Special values), as
PyTorch's CPU computes it (the scope's Conventions). So
rsqrt(+-0 + 0 i) = 1 / (+0 + 0 i) = +inf + i NaN,
rsqrt(a + i inf) = 1 / (inf + i inf) = NaN + i NaN, and
rsqrt(+inf + 0 i) = 1 / (inf + 0 i) = +0 + 0 i. The square root's zero has
the real part +0, so the zero-divisor rule's other infinity never applies
to the real part.

### The model

The standard algorithm is PyTorch's own on the CPU: the complex square root
by `sqrt.md`'s model, then the complex reciprocal by Smith's method
(`divide.md`, A complex quotient, with x = 1). For the square root
w = c + d i that an implementation holds (c >= 0), in C:

    |c| >= |d|:    R = fl_C(d / c),    D = fl_C(c + d R),    Q = fl_C(1 / D),
                   the result is Q + i fl_C((0 - R) Q);
    otherwise:     R = fl_C(c / d),    D = fl_C(d + c R),    Q = fl_C(1 / D),
                   the result is fl_C((R + 0) Q) - i Q.

These are Smith's steps with the numerator 1 + 0 i: the sums 1 + 0 R,
0 - R, and R + 0, and the product 1 Q, are exact (a zero R leaves +0). The product d R (or c R) is rounded
on its own or fused into its sum, and any rounding may be left out.

The steps are enclosed in order, on magnitudes. Let [P] be the interval of
the larger of |c| and |d| and [q] that of the smaller: the square root's
intervals [t] and [o] before its final rounding. Then

    [R] = [q] / [P], widened by Lemma 1,
    [D] = [P] + [q] [R], the product widened and the sum widened,
    [Q] = 1 / [D], widened,
    the part from the larger: [Q];    the part from the smaller: [R] [Q], widened,

each with its ends rounded outward, and the signs are those of the
reference's parts. As in `sqrt.md`, each widening joins the interval before
the rounding, so a fused product, or a rounding left out, lies inside. With no rounding made the steps give the exact parts
(R = q / P, D = (P**2 + q**2) / P, Q = P / h**2), so the reference's exact
parts lie in the intervals, and `foundations.md`, Lemma 3, gives each part's
bounds.

No step subtracts, so here too the smaller part is bounded in units of its
own last place. R enters both [D] and the smaller part, and c enters both
[R] and [D], so the intervals overstate what the implementations reach a
little more than Lemma 1's widening: the bound is a proven upper bound, not
the exact worst case.

**Checks.** PyTorch's CPU rsqrt lies inside on 20,000 values in each
precision, with no part's tolerance above 6 units of that part's own last
place, and it reaches the bound's end on some.

- **Which branch.** The branch is chosen by the w an implementation holds.
  Where the intervals of |c| and |d| overlap both branches are evaluated,
  and each part's interval is the hull.
- **A zero part.** For b = 0 the smaller part of w is an exact zero: R is a
  zero, D is the larger part, and the result is fl_C(1 / D) beside a zero.
- **Overflow and underflow.** For a z of C's format, |w| lies between the
  square root of C's smallest subnormal and that of twice its largest value,
  so D and Q stay in C's normal range; R and R Q can be subnormal, which
  Lemma 1's unit covers. The square root's own overflow case (`sqrt.md`,
  Overflow of the sum) gives w an infinite part beside a zero, whose
  reciprocal is a zero in both parts: zero joins both parts' ranges there.
- **Flush to zero.** As in `sqrt.md`, with Lemma 1's flushing case at each
  step.
- **Non-finite parts and zero.** With an exact input every implementation
  gives the reference's special value, as in `sqrt.md`; the square root's
  one open case, sqrt(-inf + i NaN), gives NaN in both parts either way.

**Uncertain inputs.** The box of z is cut into pieces and the square root's
intervals taken on each piece (`sqrt.md`, Uncertain inputs); the reciprocal's
steps above follow on each piece. A piece that holds the origin has no
bound, and every flag is set: the reciprocal may be of any size there. A
stored part that may be non-finite leaves no bound either.

**The normal answer** is the model with every rounding made, each to
nearest with ties to even: `sqrt.md`'s normal answer held in C, then the
steps above with the product rounded on its own, then each part rounded to
O.

### The backward

With the output gradient g and w = sqrt(z),

    grad_x = -g / (2 conj(z) conj(w)) = -(g z) w / (2 h**3),

since 1 / conj(w) = w / h and 1 / conj(z) = z / h**2. g z is an exact
complex value with binary parts, so each part of grad_x is

    T = (x L + y S) / (2 h**3)

with x and y plus or minus the parts of g z: `sqrt.md`'s form with j = 3
(The backward, Rounding T), which rounds it once in every rounding mode,
gives its sign, and gives its entry.

**Special values.** Where z = 0, or a part of z or g is not finite, the
reference is PyTorch's formula (-0.5 g) conj((r r) r), with r the
reference's rsqrt(z), by IEEE rules on exact values: `multiply.md`'s rules
for a complex product.

**The model** is PyTorch's formula on the forward's result r, step by step
in C:

    P1 = r r,    P2 = P1 r,    H = -0.5 g,    grad_x = H conj(P2),

each product a complex product by `multiply.md`'s model on the result of the
step before (`foundations.md`, Results as inputs), starting from the
forward's result with its bounds. PyTorch computes the cube as (r r) r, and
the halving as its complex product by -0.5 + 0 i: exact for finite parts,
unless a part of g is subnormal in C or longer than C holds, where it is a
rounding. Conjugating is exact. By Lemma 3 the tolerance is measured from
this backward's reference to the last product's interval. That interval
holds what implementations compute from a forward output they stored; the
reference comes from the exact value, so it need not lie in the interval
itself, and the range is widened to hold it (`foundations.md`, A chain's
range holds the reference).

**Uncertain inputs** go through the same products. **The normal answer** is
the chain's: `multiply.md`'s normal answer at each step, on the forward's
normal answer.
