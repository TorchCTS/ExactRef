# elu: proof

`exactref.elu(x, alpha=1, scale=1, input_scale=1)` is the elementwise exponential linear unit in its general form:

    elu(x) = scale x                                 for x > 0,
    elu(x) = scale alpha expm1(input_scale x)        otherwise.

alpha, scale, and input_scale are finite reals of any sign that float64 holds, taken exactly. PyTorch's `selu` and
`celu` are parameter sets of it and have no function of their own:

- `selu`: alpha = 1.6732632423543772848170429916717, scale = 1.0507009873554804934193349852946, input_scale = 1,
  each constant as the double nearest it;
- `celu(alpha)`: scale = 1 and input_scale = 1 / alpha, the quotient in double. (PyTorch's celu backward passes
  input_scale = 1.0 / f(alpha), the double nearest 1 / f(alpha), with f(alpha) the float32 nearest alpha
  (`derivatives.yaml`): another parameter value, which the caller passes to the backward.)

This file proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every
implementation of the default model and of the methods `formula` and `exp_minus_one`, with and without
`parameters="format"`, forward and backward, for real floating-point, integer, and bool inputs (complex inputs
raise `TypeError`).

Every statement below is about one element, whose input is written x, with

    t = input_scale x    and    K = alpha scale,

both exact (products of dyadic numbers). The compute format is C (precision p_C) and the output format is O; D_C is
the default compute format, the tensor's format in float32 and float64 and float32 for inputs of lower precision
(float16, bfloat16, and the 8-bit formats; a user-built format of at least float32's precision is its own). c(s) is
a parameter s rounded to nearest in the compute format (for an integer or bool tensor that is float32 unless `dtype`
says otherwise); only the named methods round a parameter. `ulps` is u, in units of C's last place, default 1
(expm1's and exp's).

**Which rule the parameters follow.** scale, alpha, and input_scale enter the value by arithmetic, so they are
parameters of rule (b) of `foundations.md`, A scalar
parameter. The default takes them exactly in every branch, forward and backward, and a kernel's rounded reading
is a named method's (`formula` and `exp_minus_one`).

**A parameter outside the compute format's range.** The reference and the default use each parameter as given. A
named method's c(s) is its rounding, which may be a zero for a nonzero s or an infinity for a finite one (NaN or the
largest value in a format with no infinity, by Lemma 3), and the model's steps then give what IEEE rules give on
that value (a zero product, an infinity, or NaN from a zero times an infinity), with the flags those set.

## The reference output

**The value.** For x > 0 it is the exact product scale x. Otherwise it is K expm1(t).

**Special values**, by IEEE rules on exact values:

- a zero x takes the second branch: t is a zero, expm1 of it is that zero, and the value is a zero with the product
  of the signs of x, input_scale, and K (x's own zero for positive parameters; +0 where K = 0 or input_scale = 0, a
  real zero that leaves no sign). PyTorch's CPU kernel takes a zero x on the first branch, a zero with the product
  of the signs of x and scale, and CUDA's takes it on the second; where the two signs differ both are the number 0,
  and `covers()` accepts either (`foundations.md`, Zeros of opposite sign at a tie);
- x = +inf gives scale times +inf: an infinity of scale's sign, and NaN for scale = 0;
- x = -inf gives K expm1(t) at an infinite t: -K exactly for input_scale > 0 (expm1(-inf) = -1), K times +inf for
  input_scale < 0, and NaN for input_scale = 0;
- NaN gives NaN.

**Exact cases.** x > 0 (a dyadic product, rounded once, ties included, as `multiply` rounds one); t = 0; K = 0 for
a finite x <= 0 (a zero); and x = -inf with input_scale > 0.

**Everywhere else the value is irrational.** For a dyadic t != 0, e**t is transcendental (Lindemann), so is
e**t - 1, and so is its product with the nonzero rational K (`foundations.md`, Transcendental values). So the value
is never where a rounding changes.

**The enclosure.** expm1(t) at the exact dyadic t, by Lemma J, whose width is relative to the value, and beyond
Lemma J's range as `expm1.md` gives it (Just above -1 for t <= -2**21, Far above for t >= 2**21). The value is K
times that interval, each end rounded outward and the ends exchanged for K < 0: K is exact, so the product of K
and an interval that holds expm1(t) holds the value. Next to x = 0 the enclosure stays relative to the value. It
is rounded once from one unit interval (`foundations.md`, Transcendental values, rounded from one unit interval),
raising `ReferenceUnavailableError` at the cap. Where expm1(t) is closer to -1 than the cap resolves, the value is
strictly inside its enclosure, which ends at -K, and is rounded from the unit interval between -K and 0 that ends at
-K (just above -K for K > 0, just below it for K < 0) where -K is a multiple of the unit, and from the one holding
-K otherwise; `expm1.md`, Just above -1, shows this for K = 1.

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

The formula's own chain:

    x > 0:       y = fl(x scale),
    otherwise:   E~ = expm1(t) within u ulps of its exact value,    y = fl(E~ K),

with E~ a library value at the exact argument t, of C's precision with no exponent limit (within u 2**(1 - p_C)
of expm1(t) relatively, at any exponent), scale and K = alpha scale exact, each product
rounded in C, and then the rounding to O. Each rounding in C is to nearest with either tie and may be left out
(`foundations.md`, Notation and Lemma V). The first line is `multiply`'s model with an exact scalar
(`multiply.md`). It is joined with the reference.

**It keeps the value.** expm1 is one library value relative to its own exact value, at the exact argument and at
any exponent, and the product adds one rounding. A library value held to C's range would not do: below C's
smallest normal number it is within u of C's smallest steps, and a large K magnifies that to many units of the
product.

**Where PyTorch's chain differs.**

- PyTorch rounds each parameter to D_C first. Where a parameter is not a value of D_C (`selu`'s two constants
  in float32 and the 16-bit formats), fl(x c(scale)) differs from fl(x scale) at part of the inputs.
- PyTorch rounds the argument too, z = fl(x c(input_scale)). The rounded input_scale and the product's rounding each
  pass through expm1 to the output, beside expm1's own u ulps and the last product's rounding: with `celu`'s
  parameters the output is up to 2.62 ulps from the exact value on Windows and 2.69 on CUDA (alpha = 1.3). With
  input_scale = 1 (`elu` and `selu`) z is x and the two arguments are the same.
- PyTorch's expm1 is in D_C's range: where expm1(t) is below D_C's smallest normal number its library value is
  within u of the smallest steps, and where it passes the largest value (input_scale < 0) it is an infinity.
- PyTorch forms N = fl(c(alpha) c(scale)) where the default has the exact K = alpha scale: with
  alpha = scale = 0.1 in float32, N is 0x1.47ae16p-7, while K rounded once is 0x1.47ae14p-7. N equals K
  wherever alpha and scale are values of D_C and their product is one too (`elu`'s own alpha = scale = 1).

There `formula` holds PyTorch and the default reports it as off.

**The bounds.** Let x lie in [x_lo, x_hi] (a value x is the box [x, x]; an earlier result's box is `foundations.md`'s
Results as inputs). The branch is chosen by x alone, with no parameter in the comparison.

- The part of the box above 0: the exact x scale at its two ends, widened by Lemma 1 for the rounding in C.
- The part at or below 0: t lies between input_scale times its two ends, exact. expm1 rises, so expm1(t) lies
  between the enclosure's lower end at t's lower end and its upper end at t's upper end (Lemma J, and `expm1.md`
  past its range). E~ lies in that range with each end moved outward by u units of its own binade (`foundations.md`,
  A library value over a positive range, including its power-of-two case) and narrowed to the values of C's
  precision (`foundations.md`, A library value over a positive range; a negative range is its mirror, and a range
  that holds 0 keeps 0, whose library value is 0: with no exponent limit the allowance is relative at any exponent).
  E~ K moves one way with E~, so it is taken at E~'s two ends, and Lemma 1 widens it for the rounding in C.
- A box that holds both parts takes the hull of the two.
- Lemma 3 gives the final rounding to O and the tolerance from the reference, with the infinity's flag where the
  product may pass C's or O's largest value.

A box that may hold a non-finite value has no bound; a stored non-finite x gives the reference's special value,
except where that value is finite and the chain reaches it through a rounding in C: at x = -inf with input_scale > 0
the range is fl_O(-K) with the rounding in C made or left out (`foundations.md`, a sequence that takes a special
value through rounded steps has the model's range there). In float16 with alpha = 1 + 2**-11 + 2**-30 the reference
is -1.0009765625 and fl16(fl32(-K)) is -1.0, the normal answer. The range is joined with the reference
(`foundations.md`, A chain's range holds the reference). For a finite x > 0 the range is the reference's own value
with the rounding in C made or left out.

**The normal answer.** fl_O(fl_C(x scale)) for x > 0. Otherwise E = expm1(t) rounded once to nearest even at
C's precision with a 20-bit exponent field, then fl_C(E K) and the rounding to O: an E below C's smallest
normal number keeps its own unit, so `celu` with alpha = 2 at x = -3 * 2**-149 in float32 gives -3 * 2**-149.
Where expm1(t) passes even that field (input_scale < 0 and a large t), the product is beyond every format for
any nonzero K, and the answer is what the format encodes past its largest value, with the product's sign; for
K = 0 it is a zero (alpha = 0, input_scale = -1, x = -1e6). These hold for a finite x; at x = +-inf the answer is
the chain's on the special value: fl_O(fl_C(-K)) at x = -inf with input_scale > 0, as the bounds paragraph states,
and the reference's special value elsewhere.

## `formula`

Over a box that spans a branch point this method's bounds follow `foundations.md`, Branches over a box.

PyTorch's elu on its CPUs and on CUDA (`Elu.h`, `Activation.cpp`, `ActivationEluKernel.cu`), in D_C:

    x > 0:       y = fl(x c(scale)),
    otherwise:   z = fl(x c(input_scale)),    y = fl(expm1(z) N),    N = fl(c(alpha) c(scale)),

expm1 within u ulps in D_C's range, and N the kernel's `negcoef`: each parameter rounded to D_C, then their product
rounded there (N is c(alpha) or c(scale) wherever the other is 1). The CPU kernel takes a zero x on the first line
and CUDA's on the second; both give a zero where N is finite, and where it is not the CPU gives x c(scale) and CUDA
NaN, so the model takes the hull of both lines at a zero x. It is a chain of this library's operations (`multiply` with held
scalars, `multiply.md`, Held scalars, and `expm1`), its range measured from the reference and not joined with it.
For float16 and bfloat16 inputs the parameters are rounded to float32, the chain runs in float32, and it is rounded
once. expm1 takes its bounds on an earlier result holding z's finite range (`foundations.md`, A step on a value's
finite range), and the last product is bounded at the ends of expm1's range. Where z or expm1(z) may overflow, the
range is taken past it by IEEE rules (`foundations.md`, A chain past an infinite intermediate): an infinity times
N, and NaN where N is a zero. z overflows for either sign of input_scale where |c(input_scale)| > 1 (celu with
alpha = 0.5 at float32 x = -3e38): z = -inf gives expm1 = -1 and y = -N, and z = +inf an infinity.

## `exp_minus_one`

`elu_algorithm(exp_minus_one=True)` is Metal's kernel (`ActivationKernel.metal`), in D_C:

    x >= 0:      y = fl(c(scale) x),
    otherwise:   z = fl(x c(input_scale)),    d = fl(exp(z) - 1),    y = fl(c(scale) fl(c(alpha) d)),

exp within u ulps in D_C's range, alpha and scale multiplied in turn and not as one product. It is a chain of this
library's operations (`multiply`, `exp`, `subtract`), measured from the reference and not joined with it. The
subtraction cancels next to x = 0, where exp(z) rounds to 1 or its neighbours while the value is about K t: the
MPS's output is up to 16,777,216 ulps from the exact value in float32 there (every float32 value, PyTorch 2.15.0); the
method's tolerance is wider, since exp may return a neighbour of 1. Where z
or exp(z) may overflow, z for either sign of input_scale as in `formula`, the range is taken past it by IEEE rules
(`foundations.md`, A chain past an infinite intermediate): exp(-inf) = +0 gives d = -1, and an infinite exp(z) an
infinity times c(alpha) and c(scale), NaN where either is a zero.

## `parameters="format"`

`parameters="format"` applies to the named methods only, never to the default, and raises `ValueError` without one.
For integer and bool inputs "format" is the output format.
With it, each c(s) in a method's chain is the parameter s rounded to the tensor's format, not to D_C: for float16
and bfloat16 inputs, Metal's host code reads alpha, scale, and input_scale into the tensor's type
(`alpha.to<scalar_t>()`, `ActivationKernel.mm`) and the kernel then computes in float32, which holds those values
exactly. In float32 and float64 the tensor's format is D_C and the setting changes nothing. The rounded parameters
are known exactly, so the chain is the method's own on them (`multiply.md`, Held scalars). `parameters` also takes a
sequence of formats, applied in turn, as `held=` and `multiply.md`, Held scalars, take one: ("float32", "format")
rounds the parameter to float32 and then to the tensor's format. A Python scalar reaches a 16-bit kernel's own type
through float32 where that type is built from a float, so the two readings can differ: in bfloat16 with input_scale
= 409/4096 + 1e-12, one rounding to the format gives 0.10009765625, while its float32 rounding is the midpoint and
rounds on to 0.099609375. The route is the type's constructor: bfloat16 is built only from a float, so a double
reaches it through float32, `parameters=("float32", "format")`; on aarch64 float16 is built from the native half
type, a direct rounding, `parameters="format"`. That is read from the source, and agrees with the routes
measured for other scalars (`hardshrink`'s lambda and `threshold`'s threshold); it was not measured for elu's parameters.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g D,    D = scale (x > 0),    D = K input_scale e**t (otherwise).

**At x = 0** the one-sided derivatives are scale and K input_scale, equal only where alpha input_scale = 1 or scale
= 0. PyTorch's kernels take a zero x on the exponential side on every device, and the reference follows them: g K
input_scale.

**The reference.** For x > 0, the exact product g scale, rounded once. Otherwise g K input_scale e**t, with e**t by
Lemma X at the exact t and the rational g K input_scale exact, each end rounded outward; it is exact at t = 0, where
K input_scale = 0, and where g = 0 (three separate cases; NaN for an infinite g where the factor is 0), and
transcendental elsewhere (Lindemann), rounded once from one unit interval. For a finite g != 0 and t <= -2**21 it is
below every format's smallest step, and for t >= 2**21 beyond every format: a point there stands for it (`exp.md`,
Far outside the format).

**Special values**, by IEEE rules on exact values: at x = +inf, g scale. At x = -inf: with input_scale > 0, e**t
is +0 and the gradient is a zero with the product of the signs, +0 where K = 0 leaves none (NaN for an infinite
g); with input_scale < 0, e**t
is +inf and the gradient is an infinity with the product of the signs of g, K, and input_scale (NaN where g K is a
zero); with input_scale = 0, t is NaN and so is the gradient. A NaN x gives NaN.

**NaN.** At a NaN x PyTorch's CPU vector path gives NaN, and its scalar path and CUDA's kernel give g c(scale), the
value of their branch for x > 0; the reference is the CPU's NaN, and the default's bounds there also hold the value
of its model for x > 0, which CUDA's kernel and the CPU's scalar path give.

**The in-place kernels.** PyTorch's backward of its in-place `elu_` reads the forward's result in place of x
(`is_result`). Those kernels are not modeled: a consumer passes the forward's input.

**The default model** for x <= 0 is a chain, in the forward's form:

    E~ = exp(t) within u ulps of its exact value,    A = fl(K input_scale E~),    grad_x = fl(g A),

E~ a library value of C's precision with no exponent limit, K input_scale exact, A rounded to C's precision with no
exponent limit, and the last product rounded in C, then to O; each rounding to nearest with either tie, made or left
out. So an implementation that forms the constant times the exponential and then multiplies by g is one of its
implementations. No step subtracts. It is joined with the reference (`foundations.md`, A chain's range holds the
reference).

- For the part of x's box at or below 0, e**t rises with t, so it lies between Lemma X's ends at t's two ends (past
  2**21 the valid ends 0 and 2**-(2**21) below, and 2**(2**21) with no upper end above). E~ lies in that range with
  each end moved outward by u units of its own binade (`foundations.md`, A library value over a positive range,
  including its power-of-two case) and narrowed to the values of C's precision (`foundations.md`, A library value
  over a positive range).
- A is the exact constant K input_scale times E~'s two ends, the
  ends exchanged where the constant is negative, each moved outward by half a unit of its own binade. g A over
  the box of g and A's range is taken at its corners (`foundations.md`, A step at the corners of its inputs'
  ranges).
- For the part above 0 there is no library value: the model is fl(g scale), `multiply`'s model with an exact
  scalar, taken at g's two ends.
- A box of x that holds both parts takes the hull of the two; Lemma 1 widens it for the rounding in C, and Lemma 3
  gives the bounds.
- A box that may hold an infinity has no bound; a stored non-finite x gives the reference's special value,
  except at x = +inf, where the range is fl_O(g scale) with the rounding in C made or left out, as for x > 0, and at
  NaN.
- At a stored NaN x, for a finite g, the bounds hold NaN and fl_O(g scale) with the rounding in C made or left out,
  as for x > 0; a box that may be NaN but no infinity takes the hull of its finite part's range and g scale over g's
  box, the rounding in C made or left out, and holds NaN too.

The normal answer is the chain with each rounding to nearest even: E and A each rounded at C's precision with a
20-bit exponent field, then fl(g A) in C and the rounding to O; fl(g scale) for x > 0. For a finite g and a finite x,
where e**t is below even that field the answer is a zero with the product of the signs, and where e**t or
K input_scale e**t is above it, what the format
encodes past its largest value, with the product's sign, for a nonzero constant and g; for a zero constant or a zero
g it is a zero there too (alpha = 0, input_scale = -1, x = -1e6). At an infinite or NaN g the normal answer is the
reference's value (`foundations.md`, The g cases of a function's gradient).

**`formula`** is PyTorch's backward as written (`Activation.cpp`, `ActivationEluKernel.cu`), in D_C:

    x <= 0:      grad_x = fl(fl(fl(g c(input_scale)) N) exp(fl(x c(input_scale)))),
    otherwise:   grad_x = fl(g c(scale)),

the branches as the source writes them, exp within u ulps in D_C's range and N as in the forward; a chain of
`multiply` and `exp`, measured from the reference and not joined with it. At a NaN x its bounds hold both NaN and
fl(g c(scale)), as the default's hold NaN and fl(g scale). Where z
or exp may overflow (z for either sign of input_scale, as in the forward; z = -inf gives exp = +0), the range is
taken past it by IEEE rules (`foundations.md`, A chain
past an infinite intermediate). exp takes its bounds on an earlier result
holding its argument's finite range, and each product is bounded at the corners of its inputs' ranges
(`foundations.md`, A step at the corners of its inputs' ranges).

**`exp_minus_one`**'s backward is Metal's (`ActivationKernel.metal`), in D_C:

    x <= 0:      grad_x = fl(g fl(fl(fl(c(input_scale) c(alpha)) c(scale)) exp(fl(x c(input_scale))))),
    otherwise:   grad_x = fl(g c(scale)),

the three parameters multiplied first, then the exponential, then g; bounded as `formula`'s. At a NaN x
Metal's kernel returns g c(scale), and this method's bounds there hold only fl(g c(scale)). With
`parameters="format"` each c(s) is the parameter rounded to the tensor's format, as in the forward.
