# logit: proof

`exactref.logit(x, eps=None)` is the elementwise

    logit(x) = log(z / (1 - z)),

with z = x when `eps` is None, and otherwise x clamped as PyTorch clamps it: z = eps where x < eps, else 1 - eps where
x > 1 - eps, else x. `eps` is None or a real in [0, 1/2] that float64 holds, taken exactly, and 1 - eps is the exact
difference; any other `eps` raises `ValueError`. So eps <= 1 - eps and the clamp never falls as x rises. This file
proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every implementation
of the default model and of the method `formula`, with and without `parameters="format"`, forward and backward, for
real floating-point, integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The compute format is C (precision p_C) and
the output format is O; D_C is the default compute format, the tensor's format in float32 and float64 and float32
for inputs of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at least float32's
precision is its own). c(s) is a real s rounded to nearest in the tensor's format, and for an integer or bool tensor
in the output format (float32 unless `dtype` says otherwise). `ulps` is u, in units of C's last place, default 1
(log's).

## The reference output

**The value.** logit rises on (0, 1) from -inf to +inf, is odd about 1/2, and is 0 at 1/2.

**Special values.** Without `eps`: logit(+-0) = -inf and logit(1) = +inf; an x below 0 or above 1, an infinity
included, gives NaN. With `eps`, an x outside [eps, 1 - eps] is clamped first, an infinity included, so the value
is logit(eps) or logit(1 - eps). NaN gives NaN in both: no comparison holds, and z is NaN.

**The exact case.** logit(1/2) = +0.

**Everywhere else the value is irrational.** For a dyadic z in (0, 1) other than 1/2, z / (1 - z) is a positive
rational other than 1. Were its logarithm an algebraic number a, a would be nonzero and e**a rational, which
Lindemann's theorem excludes (`foundations.md`, Transcendental values). So the value is transcendental and never
where a rounding changes.

**The enclosure** has two forms, each end rounded outward:

- within 1/4 of 1/2: log1p(q) with q = (2 z - 1) / (1 - z). 2 z - 1 and 1 - z are exact dyadic numbers, and z / (1 -
  z) = 1 + q, so log1p(q) is the value. q lies in the quotient rounded down and up, q_lo <= q <= q_hi, both above -1
  (q >= -2/3, with equality at z = 1/4); log1p rises, so the lower end of log(1 + q_lo) and the upper end of log(1 +
  q_hi) hold the value, each by Lemma Y on the exact sum, as `log1p.md` encloses log1p. The quotient's ends are
  relative to q and Lemma Y's width is relative to the logarithm, so next to 1/2, where log(z / (1 - z)) formed in two
  steps loses the value, the enclosure does not;
- elsewhere: log(z) - log(1 - z), each logarithm by Lemma Y at an exact dyadic number, the lower end of one less
  the upper end of the other. For z <= 1/4, log z <= -1.38 and log(1 - z) lies in (-0.29, 0), so the difference
  is at least 1.09 in magnitude against terms of at most its size plus 0.29: under one bit is lost. z >= 3/4 is
  the mirror.

The value is rounded once from one unit interval (`foundations.md`, Transcendental values, rounded from one unit
interval), raising `ReferenceUnavailableError` at the cap.

**Range.** |logit(z)| is at most 745 for every z of a format up to float64, and next to 1/2 it is at least |z -
1/2|, far above the smallest normal number of float16, bfloat16, and every wider format. So the value never
overflows float16, bfloat16, or any wider format, and at a z that is a value of the input's format, of at least
bfloat16's precision, it is subnormal only in an O narrower than the input's format. Two cases are outside that: the
clamp takes eps as given, so logit(eps) and logit(1 - eps) may be subnormal in float16 and narrower formats (a
float16 tensor with eps = 0.4999999 clamps to logit(eps) = -4.0e-7, which float16 rounds to -7 * 2**-24); and in an
8-bit format the value may be subnormal with O the input's format (float8_e3m4: logit(0.5 - 2**-6) rounds to
-0.0625, below its smallest normal 0.25) or pass the largest value (float8_e3m4 holds at most 15.5). Lemma 3's rules
for underflow and overflow apply there.

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

One library value at the model's clamped argument:

    Q of C's precision,    |Q - v| <= u ulp(v),    v = logit(z'),

with no exponent limit, then the rounding to O. Without `eps`, z' = x. With `eps`, z' is x clamped to c(eps) below
and to c(1 - eps) above, each the given bound rounded once to the tensor's format. Every natural chain of logit
cancels next to 1/2, so the model that keeps the value is the function as one library value, as `tanh`'s is. PyTorch's
float32 and float64 outputs leave it for 0.2 < x < 0.8 (measured from 0.2328 to 0.7134), where its quotient's rounding
is several units of the result; `formula` holds them.

**How `eps` is read.** `eps` is a clamp bound: the operation compares x with it and returns the function at x or at
the bound, so it is a parameter that only selects, rule (a) of `foundations.md`, A scalar parameter. The reference
clamps to `eps` and 1 - eps as given. The default's bounds hold the reading rounded to the tensor's format, whatever
the compute format is, and by that rule they hold both logit at the given bound and logit at its rounding for an x
at or outside a bound, and both sides for an x between a bound and its rounding. Another reading is named by
`logit(x, eps, held=H)`, which rounds the bounds to H; in the 16-bit formats that is how a kernel that holds them in
float32 is described. No default holds two readings. `held=H` applies to the default only, to its forward
clamp and its backward mask, and raises `ValueError` together with `formula=True`. `parameters="format"` applies to
`formula` only, never to the default, and raises `ValueError` without `formula=True`.

**The model's sections.** logit rises on (0, 1), and the sections of `foundations.md`, Elementwise library
functions (The model, Uncertain inputs, and The normal answer), hold for it as written, with the enclosure above
in Lemma X's place. Its own points:

- logit takes both signs, so no value of S(v) is left out;
- by Range above, no library value overflows C, and for a C that holds the tensor's format, other than float8_e3m4,
  none is below its smallest normal number, so there the library values with no exponent limit are those in C, but
  at the exact case;
- at the exact case v = 0 the library value is 0: with no exponent limit, a library value within u ulps of an
  exact 0 is 0, as the allowance is relative at any exponent;
- an uncertain input maps end to end through the clamp, which never falls as x rises. Without `eps`, an
  uncertain input whose box is below 0 or above 1 throughout gives NaN alone, and one whose box holds 0, 1, or a
  value outside [0, 1] may give an infinity or NaN: there is no bound and every flag is set, as for `log`
  (`log.md`). An exact x = 0 or x = 1 keeps its special value;
- with `eps`, a bound whose rounding is 0 or 1 (float32, eps = 1e-8, where c(1 - eps) = 1) makes the model's value
  at that clamp an infinity, with its flag, where the reference is finite. With eps = 0 the clamp's bounds are 0 and
  1, and a box that reaches x <= 0 gives -inf there (+inf for one that reaches x >= 1), with its flag. With `eps`, a
  stored value flagged -inf or +inf adds the model's value at its lower or upper clamp
bound, and one flagged NaN adds NaN.
  Without `eps`, a stored value flagged -inf or +inf adds NaN.

**Where PyTorch's chain differs.** PyTorch computes log(z / (1 - z)) in three steps. For z below 1/2 the sum
1 - z is rounded, and next to 1/2 that rounding is of the size of z / (1 - z) - 1 itself: 4,194,304 ulps at
x = 0.49999997 in float32. There `formula` holds PyTorch and the default reports it as off.

**The normal answer.** fl_O(fl_C(logit(z'))), each rounding to nearest even.

## `formula`

PyTorch's logit (`UnaryOpsKernel.cpp`, `UnarySpecialOpsKernel.cu`), in the compute format C, which defaults to
D_C and which `compute=` moves, the steps and the reading of `eps` with it:

    lo = fl(eps),    hi = fl(1 - lo),    z' = lo where x < lo, else hi where x > hi, else x,
    d = fl(1 - z'),    q = fl(z' / d),    y = log(q),

with z' = x where `eps` is None, and lo the given `eps` rounded to C. The upper bound is the subtraction made in
C from the rounded `eps`, as every device's source forms it (`hi = scalar_t(1) - eps`, `hi = T_ACC(1) - eps`),
where the default takes c(1 - eps), the given difference rounded once. The two differ: in float32, for 325 of the
1,999 values eps = i / 4000, and at eps = 0.02425 by 10.6 ulps of the result. There the default reports PyTorch as
off and `formula` holds it.

log within u ulps in C's range, as a chain of this library's operations (`subtract`, `divide`, and `log`), its range
measured from the reference and not joined with it. The special values come out of the chain by IEEE rules: z' = 1
gives d = 0, q = +inf, and +inf; a zero z' gives a zero q and -inf; and z' below 0 or above 1 gives a negative or
NaN q and NaN. log takes its bounds on an earlier result holding q's finite range (`foundations.md`, A step on a
value's finite range), and q is bounded at the corners of z' and d's ranges (`foundations.md`, A step at the corners
of its inputs' ranges), but where d's range holds 0 (no `eps`, a box across 1), where the corners do not hold across
the pole, `divide.md`'s bounds for a divisor whose range holds 0 replace them.

**The 16-bit formats.** CUDA's kernel computes the chain in float32 and rounds once, the default compute format, and
so does MPS's MPSGraph forward, with its bounds read as `parameters="format"` gives them in float16 (below; its
route for `eps` is not measured in either 16-bit format). MPS caches that forward graph under `eps` printed to six
decimals (`UnaryOps.mm`, `std::to_string(eps)`), with `eps` built into the graph, so a call reuses the clamp of an
earlier call in the process on a tensor of the same dtype and shape whose `eps` prints alike (the key also holds the
tensors' dtypes and shapes, by upstream `getTensorsStringKey`, not in the local sources): float32 `logit(0,
eps=1e-7)` after `logit(0, eps=0)` gives -inf where the reference is about -16.12
(PyTorch 2.15.0 on the macOS arm64 CPU). Those outputs are not covered. The CPUs' kernels
compute every step in the tensor's format, with `eps` rounded to it and hi formed in it. `tolerance(compute=<the
tensor's format>)` together with `parameters=` naming the scalar's route describes them. The CPU kernels'
`eps_scalar.to<scalar_t>()` builds the 16-bit type: bfloat16 only from a float, so ("float32", "format") everywhere;
float16 from the native half type on ARM (the Mac's and the Spark's CPUs), one rounding, which `compute=` alone
reads as lo = fl_C(eps), and from a float on x86 (Windows), ("float32", "format"). The two differ: eps = 1638.5 *
2**-14 + 1e-12 rounds to 0.10003662109375 directly and to 0.0999755859375 through float32. That route is read from
the source and from the measured reading of `hardshrink`'s lambda, which it takes by the
same call; it was not measured for logit's `eps`.

**`parameters="format"`.** With it, `eps` is rounded to the tensor's format, not to the compute format, and hi is
formed from it in the tensor's format; the chain then runs in the compute format, which holds those bounds exactly.
For float16 inputs that is MPS's reading, with the compute format float32 (`compute=` names it; it is
the default one). In float32 and float64, with the compute format the tensor's own,
the setting changes nothing. `parameters` also takes a sequence of formats,
applied in turn, as `held=` and `multiply.md`, Held scalars, take one: ("float32", "format") rounds the parameter to
float32 and then to the tensor's format. A Python scalar reaches a 16-bit kernel's own type through float32 where that
type is built from a float, so the two readings can differ: in bfloat16 with eps = 409/4096 + 1e-12, `eps` rounded
once to the format is 0.10009765625, while its float32 rounding is the midpoint and rounds on to 0.099609375. Which
route a device takes was measured for clamp bounds and not for logit's
`eps`. With that eps and grad 1, the backward at x = 0.099609375 is masked under "format" and keeps its quotient,
11.1875, under
("float32", "format") with compute="bfloat16".

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g D,    D = 1 / (x (1 - x))    where z = x,        D = 0    where x is clamped.

Where x is clamped the gradient is +0 for every g, an infinite or NaN one included: every kernel selects 0 there
(`BinaryOpsKernel.cpp`, `BinaryMiscBackwardOpsKernels.cu`, `ActivationKernel.metal`); a -0 there is the other zero,
which `covers()` accepts as at a tie of zeros (`foundations.md`, Zeros of opposite sign at a tie).

**The reference.** For x in (0, 1), g / (x (1 - x)) is a quotient of integers, as x (1 - x) is an exact dyadic
number: it is rounded exactly, ties included, as `divide` rounds a quotient (`divide.md`, The reference output).
D is at least 4.

**Special values.**

- Without `eps`: NaN outside [0, 1]. At x = 0, a zero of either sign, and at x = 1 the gradient is the limit
  within the domain, an infinity of g's sign (NaN for a zero g).
- With `eps`: the quotient for eps <= x <= 1 - eps, the two bounds included, and +0 outside. The derivative does
  not exist at a clamp bound, and the reference follows PyTorch's kernels there. With eps = 0 the bounds are 0 and
  1, with the infinities above.
- A NaN x gives NaN, with and without `eps`: the value there is NaN.

**The default model.** The derivative is rational, so no library value stands for it: the model is a chain that
keeps the value,

    w = fl(1 - x),    m = fl(x w),    grad_x = fl(g / m),

each rounding in C, to nearest with either tie, made or left out, then the rounding to O. No step cancels: 1 - x
is exact for x >= 1/2 and carries one rounding of relative size 2**-p_C below it. With every rounding in C left
out the chain is the exact value, so its range holds the reference. At a zero x of either sign the divisor is
taken as +0, so the model's value there is the reference's, and at a NaN x it is NaN.

- w falls as x rises and is taken at the box's two ends, widened by Lemma 1 at each end's own binade.
- m = x w over the box of x and w's range, both positive, is taken at two corners per end, and Lemma 1 widens it.
  x and w are taken as independent; every pair an implementation forms lies in the box.
- g / m over the box of g and m's range is taken at its corners (`foundations.md`, A step at the corners of its
  inputs' ranges); Lemma 1 widens it for the rounding in C, and Lemma 3 gives the bounds, with the infinity's
  flag where the quotient may pass C's or O's largest value, and the NaN flag where g's box holds 0 and m's range
  reaches 0 (a 0 / 0 no corner pair shows).
- Without `eps` the model's mask is 0 <= x <= 1, with NaN outside it. An uncertain input whose box holds 0 or 1
  has no bound, and every flag is set, as the forward's.
- With `eps`, the model's mask compares x with c(eps) and c(1 - eps), the forward's rounded bounds, where the
  reference compares with the bounds as given. An x between a bound and its rounding (ends included) that the two
  comparisons place on different sides takes the hull of both sides, +0 and the quotient's range
  (`foundations.md`, A scalar parameter, rule (a)); every
  other x takes its own side. A box that holds a clamp bound takes the hull likewise. A bound whose rounding is 0 or
  1 (float32, eps = 1e-8, x = 1.0) puts a zero divisor inside the mask: the infinity's flag is set there. With
  `eps`, a stored x flagged -inf or +inf adds +0, and one flagged NaN adds NaN.

The normal answer is the chain with each rounding to nearest even.

**`formula`** is PyTorch's `logit_backward` kernel as the sources have it (`BinaryOpsKernel.cpp`,
`BinaryMiscBackwardOpsKernels.cu`, `ActivationKernel.metal`), which an ordinary backward runs, in the compute
format C:

    lo = fl(eps),    hi = fl(1 - lo),
    grad_x = +0                         where x < lo or x > hi,
    grad_x = fl(g / fl(x fl(1 - x)))    otherwise,

and without `eps`, NaN where x < 0 or x > 1 and the same quotient otherwise. It is a chain of this library's
operations (`subtract`, `multiply`, and `divide`), measured from the reference and not joined with it. Three
points are read from the sources and measured on PyTorch 2.15.0 (macOS arm64 CPU and MPS), each path's output among them:

- the mask's bounds are the forward's, lo and hi = fl(1 - lo): the kernels agree with that reading at all 325 of
  the 1,999 float32 values eps = i / 4000 where it differs from fl64(1 - eps) rounded to the format;
- at a NaN x with `eps`, a path written as the two comparisons above lets the NaN through to the quotient and
  returns NaN, and a path that selects the quotient where lo <= x <= hi returns +0. The method's bounds there
  hold both NaN and +0;
- at x = -0, without `eps`, or where lo = 0 (eps = 0, or an `eps` that rounds to 0 in C), a path that tests x == 0
  returns g times an infinity, the infinity of g's sign, and a path that forms the quotient returns IEEE's g / (-0),
  the opposite one. The method's bounds there hold an infinity of either sign; the default holds only the reference's.

**The 16-bit formats.** As the forward: the default compute format, float32 with one rounding at the end, is CUDA's
gradient, and `compute=` the tensor's format, each step's output in that format, is the CPUs', together with
`parameters=` naming the scalar's route as in the forward (alone on ARM in float16; ("float32", "format") on x86 in
float16 and everywhere in bfloat16) (read from the source and from the readings measured for
other operations, not measured for logit's `eps`). Under `parameters="format"` the backward's lo is `eps` rounded to
the tensor's format and hi = fl_C(1 - lo), formed in the compute format and not rounded to the tensor's. Metal's
float16 backward is that setting with the default compute format, inferred from `hardshrink`'s measured MPS
reading (the measured eps values round alike by both routes, PyTorch 2.15.0): its kernel takes `eps` in the tensor's format
and then compares in float. In bfloat16 it takes `eps` through the same Scalar API as `hardshrink`'s lambda, which,
as measured for other operations, goes through float32 in bfloat16: `parameters=("float32", "format")`, read from the source
and not measured for `eps`. Measured (PyTorch 2.15.0 on the macOS arm64 CPU and MPS), in float16: with eps = 0.1,
x = 0.0999755859375 keeps the quotient, 11.1171875, on both; with eps = 0.3, x = 0.7001953125 gives 4.76171875 on
the CPU, which forms hi in float16 and keeps the quotient, and 0 on MPS, which compares with a float32 hi. The exhaustive
recordings separate the two at 4,456 float16 and 435 bfloat16 values.

**With `create_graph`** PyTorch runs another formula, a `where` over tensor operations
(`FunctionsManual.cpp`, `infinitely_differentiable_logit_backward`); it is not modeled.
