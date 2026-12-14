# logsumexp: proof

`exactref.logsumexp(x, axis)` is log(sum(exp(x))) over the reduced elements.
This file proves that its reference output is the exact value rounded once,
and that `tolerance()` bounds every implementation of its model, for real,
integer, bool, and complex inputs. It also states the row program that
softmax and log_softmax share (`softmax.md`, `log_softmax.md`).

A row is the elements x_1, ..., x_n that one output is reduced from. The
compute format is C, with precision p and r = 2**-p, and the output format
is O. `ulps` is u, in units of C's last place, for the model's exponential
and logarithm; the default of each is its operation's, 1 (`exp.md`,
`log.md`).

## The reference output

**The exact value.** An element of -inf has the exponential 0 and takes no
part; the others are kept. With m the largest kept element,

    w_j = exp(x_j - m),    W = sum of the kept w_j,    logsumexp = m + log(W).

Every w_j is in (0, 1] and the largest element's is 1, so 1 <= W <= n and no
exponential overflows. The other non-finite rows follow IEEE arithmetic on
exact values, as `torch.logsumexp` computes them: a NaN element gives NaN;
else a +inf element gives +inf; a row with no kept element (every element
-inf, or no elements) gives log(0) = -inf.

**Exactness.** A row with one kept element has W = 1 and the value m + 0:
the element itself (a -0 gives +0, the sum of -0 and +0). With more kept
elements the value is transcendental (`scaled_dot_product_attention.md`,
logsumexp, The reference output: were log of the sum of exponentials an
algebraic a, e**a less that sum would be a vanishing combination of
exponentials, which Lindemann-Weierstrass allows for one element only). So
it is never where a rounding changes.

**The kernel.** A floating-point input takes the attention kernel's
logsumexp for one query [1], the row as keys of one dimension, scale 1, and
no mask: the logits are then the row's elements exactly, and that kernel's
proof (`scaled_dot_product_attention.md`, logsumexp) is this reference's,
with its output format set to O (`ops/attention/_forward.py`'s `_reference`
takes the format). `rounded` holds the rounding and `exact` the kernel's
entry.

**Integer and bool inputs.** The output is float32 unless `dtype` says
otherwise, as PyTorch gives. The reference is that of the integers
themselves, of any size: the attention kernel reads floats, so these inputs
take the row kernel (`softmax.c`'s `softmax_reference`), which reads the
elements exactly. At q bits it forms W's ends as `softmax.md` does (Lemma
X's ends of each w_j on the exact difference x_j - m, summed outward at
q + 64 bits), Lemma Y gives log(W_lo) <= log(W) <= log(W_hi), and the value
is in

    [m + log(W_lo), m + log(W_hi)],

each sum rounded outward at q + 64 bits. With two kept elements or more the
value is transcendental (Exactness), so it is decided by
`interval_rounding` as softmax's elements are, with the same refinement and
cap; one kept element gives the element exactly. The two kernels compute
the same value, each rounded once; the float kernel is kept for floats
because it is the faster one on them.

## The row program

The model is PyTorch's method, which is the same on every device measured:

    m   = the largest element (a selection: exact);
    d_j = fl(x_j - m);
    e_j = EXP(d_j), a library exponential within u ulps of exp(d_j) in C;
    Z   = the sum of the e_j, each addition rounded;
    L   = LOG(Z), a library logarithm within u ulps of log(Z) in C;
    y   = fl(L + m),

then the rounding of y to O. Where the largest element is infinite, m is 0
in the last step, and the result is the special value above. An integer
input is first converted to float32 (a rounding for integers past 2**24).

The bounds are intervals of dyadics at w = `bound_precision` bits, each end
rounded outward (`softmax.c`'s `row_bounds`). Each step maps an interval to
an interval:

**The shift.** d_j is in [x_j - m] widened by Lemma 1 at C and joined with
the unrounded difference (`lean_or_left`), and is never above 0: a rounding
to nearest of a number that is not positive is not positive.

**The exponential.** exp grows, so exp(d_j) is in [exp(d_lo), exp(d_hi)], each
end from Lemma X rounded outward. The library's value is within u ulps of a
point of that interval: Lemma 1 at C with u in place of 1/2, as
`foundations.md`, Elementwise library functions, The model, has it. No
exponential is below 0.

**The sum.** Every e_j is a value of C in its interval [e_lo, e_hi], and
none is below 0. Write c_j and q_j for the interval's centre and radius,
S_lo and S_hi for the sums of the lower and upper ends, and Z' for the
computed sum. The bounds are `sums.c`'s, which every sum of this library
takes (`foundations.md`, The normal standard): with the centres as the
terms and the radii as their moved magnitudes (Results as inputs),

    |Z' - sum of c_j| <= B,

where under the normal standard B is Lemma S's bound for terms the format
holds (no leaf is rounded on its own),

    B = Growth(n - 1) * (r * sum over internal nodes |v_node| + (n - 1) a' + sum of q_j),

a' = 0, or 2**emin with flush, the node sums over index order and 2, 4, 8, and
16 lanes (Lemma L; 8 and 16 combined in order and folded), and the trees of a
kernel in a narrower format (below), the largest of them; and under any order B
is Lemma A's bound. Here a node's sum is taken of its terms' upper ends c_j +
q_j, not of their centres: the terms are not negative, so it is at least the
node's exact sum for every values the terms take, and the part of B without the
radii,

    E = Growth(n - 1) * (r * sum over internal nodes v_node + (n - 1) a'),

then bounds |Z' - Z| for each of those sums Z on its own (Lemma S on the
terms as they are; under any order Lemma A's part without the radii does,
its mass the upper ends'). Lemma O's check says where a sum can
pass C's overflow threshold, and the row then has no bound. A term that is
exactly 0 (an element of -inf) is left out and keeps its position's lane.

**Kernels in a narrower format.** Where the kernel's format (the output's:
dtype's, else the input's; for a backward the input's, which the stored
output and PyTorch's gradient have) is bfloat16 or float16 and C has more
precision, as float32 does, PyTorch's reduced-precision kernels convert to
C and sum in other shapes, and the normal bound takes their trees as well
(Lemma L):

- softmax's sum: L = 4, 8, or 16 lanes (one vector of C) over the whole
  blocks of L terms, combined in order or folded, with a tail;
- log_softmax's sum, and the backwards' sums of softmax and log_softmax:
  two vectors of C side by side, so 2L = 8, 16, or 32 lanes, combined by
  folding once and then in order (the generic combination, and every row
  of fewer than 2L terms) or folded throughout (the shuffles).

A row of fewer terms than lanes is added in index order, which the bound
always takes.

`sums.c` takes exact integers at one exponent. The kernel
(`softmax.c`'s `terms_bounds`) cuts each centre down to a multiple of
2**e, with e = t - (2p + 128) for the top bit t of the row's largest term
and C's precision p, and adds what the cut drops (below 2**e) to the
term's radius, rounded up. So the integers have at most 2p + 129 bits and
a few for the count, whatever the terms' own exponents are: a weight of
exp(-1,000,000) costs what any other does. With Z_lo and Z_hi the ends
`sums.c` returns,

    Z_lo <= S_lo - E  and  S_hi + E <= Z_hi:

B is E and the radii's part, which is at least their sum (Growth is at
least 1), and the centres less the radii are the lower ends.

Two more facts hold of Z'. An addition of two numbers that are not
negative, rounded to nearest, gives at least the larger of them (rounding
is monotone and the larger is a value of C), so Z' is at least every e_j.
And the largest element has d = 0 exactly, so one term is the library's
EXP(0), within u ulps of 1. The lower end of Z' is the largest of Z_lo,
the largest lower end of a term, and the least library value at 1.

**The logarithm and the last sum.** log grows, so log(Z') is in
[log(Z_lo), log(Z_hi)] by Lemma Y, widened by Lemma 1 at C with u for the
library's value. Then L + m is an interval sum, widened by Lemma 1 at C for
its rounding. Lemma 3 gives the tolerance from that interval and the
reference.

**Special rows.** A row whose value is special has that value in every
implementation of the model, by the same IEEE rules: the bounds hold it
alone.

## Uncertain inputs

For an earlier result as input, each x_j is in [x_j - rad_j, x_j + rad_j].
m is then in [largest lower end, largest upper end], and d_j in
[lo_j - m_hi, min(hi_j - m_lo, 0)]: some element is the largest and has
d = 0, which is why the least library value at 1 still bounds Z' from
below. The steps above are monotone in each interval. An element that may
be non-finite, or has no radius, leaves the row without a bound.

## The normal answer

`normal()` is the row program with every rounding to nearest even in C,
the exponential and the logarithm correctly rounded (the unit-interval
method of `foundations.md`, by `elementary.c`'s `function_correct`), the
sum in index order, and the result rounded to O (`softmax.c`'s
`softmax_normal`). It is one implementation of the model, so the tolerance
covers it.

## The backward

`logsumexp.backward(x, grad, axis)` is grad_j = g P_j with P_j = w_j / W,
the row's softmax, and g the output's gradient.

**The reference.** By IEEE rules on PyTorch's formula g exp(x_j - y) with
y the exact value: a NaN anywhere in the row or in g gives NaN; a row with
a +inf element has y = +inf, so the +inf elements give NaN (inf - inf) and
the others g times 0; a row with no kept element gives NaN; an element of
-inf gives g times 0; a zero is of g's sign and inf times 0 is NaN; an
infinite g gives that infinity at a kept element. For a finite nonzero g
and a kept element:

- every kept element equal (k of them): P_j = 1 / k, and the value is the
  fraction g / k, rounded exactly as divide's is, ties included;
- otherwise P_j = 1 / sum_i exp(x_i - x_j) is transcendental: grouping equal
  exponents, 1 / P_j is a sum of exponentials with positive integer
  coefficients and some exponent other than 0, which is irrational
  (`foundations.md`, Sums of exponentials), and more: were P_j algebraic,
  that sum less the constant 1 / P_j would vanish. g P_j is then
  transcendental too.

A transcendental value is rounded from the row's enclosures
(`softmax.c`'s `softmax_reference`): Lemma X's ends of every w_j at q bits,
their sums W_lo and W_hi rounded outward, P_j in [w_lo / W_hi, w_hi / W_lo],
and the product with |g|. It is decided where both ends lie in one unit
interval at max(precision of O + 3, 130) bits (`entries.c`'s
`unit_rounding`; `foundations.md`, One unit interval); otherwise q doubles,
from that width plus 32 to the cap. A weight below 2**-(2**40) is enclosed
from 0, and a value enclosed from 0 is decided where its upper end is below
a quarter of O's smallest step: every such value rounds alike.

**The model.** PyTorch's formula on the forward's stored result y, every
step in C:

    t_j = fl(x_j - y);    F_j = EXP(t_j), within u ulps;    grad_j = fl(g F_j),

then the rounding to O. The bounds are one pass per row (`softmax.c`'s
`softmax_backward_bounds`). y's interval is the row program's under the same
tolerance arguments, rounded to the input's format (its lowest and highest
stored values). t_j is the interval difference with Lemma 1 at C; F_j is
[exp(t_lo), exp(t_hi)] from Lemma X (1 / exp(-t) for a positive end) with Lemma
1 at C and u; grad_j is the interval product with g's interval and Lemma 1 at
C; Lemma 3 gives the tolerance from the gradient's own reference, which the
range holds (`foundations.md`, A chain's range holds the reference). Each of
these steps always rounds, so its interval's ends are moved inward to values of
C. Where the compute format holds more than the format a step's result is
stored in (float32 for the 16-bit formats, else the input's), the result is
rounded to that format too, by Lemma 1 there. An element of -inf has F_j = 0
exactly. A row whose forward is NaN or -inf has NaN gradients; one whose
forward is +inf has NaN at its +inf elements and 0 elsewhere; any other row
with an input that is not a bounded finite number has no bound. In float16 and
bfloat16 PyTorch's composite rounds each step to the dtype, which `compute=`
the dtype describes.

**The normal answer** is that sequence on the forward's normal answer, the
exponential correctly rounded and every step to nearest even
(`softmax_backward_normal`).

## Complex inputs

For z_j = x_j + i y_j the value is log(S) with S = sum_j exp(z_j), the
principal logarithm: Re = log|S| and Im = arg S in (-pi, pi]. An element
with x_j = -inf and a finite y_j has the exponential 0 and is not kept.
With m the largest kept real part,

    S e**-m = sum of exp(x_j - m) (cos y_j + i sin y_j),    log(S) = m + log(S e**-m).

A row with any other non-finite part, or with no kept element, has no
reference here: the operation raises `ValueError`. (PyTorch's values for
such rows follow from IEEE rules through its composite, which this library
does not tabulate.)

### The two parts

S is not 0: it is a sum of exponentials with positive coefficients
(`foundations.md`, Sums of exponentials).

**The real part** is m + log(|S|**2 e**(-2m)) / 2. |S|**2 is the sum over
all pairs (j, k) of exp(z_j + conj(z_k)). Were the real part a rational a,
that sum less exp(2 a) would vanish, which needs the n**2 unit coefficients
to cancel against one: n = 1. So with one kept element the real part is
x_1 exactly, and with more it is irrational and rounded from its enclosure.

**The imaginary part.** arg S = theta for a rational theta means that
S e**(-i theta) is real and positive. Its imaginary part is the sum of
(exp(z_j - i theta) - exp(conj(z_j) + i theta)) / (2 i), which vanishes only
if the exponents cancel as multisets: the row is its own mirror image about
theta, that is, for each real part the imaginary parts pair up to 2 theta.
The kernel tests that exactly (`elementary_complex.c`'s `row_shape`): sorted
by real part and then by imaginary part, the i-th and the i-th from last
imaginary parts of a group of equal real parts must sum to one number,
2 theta. The top group H, the elements of the largest real part m, fixes
theta where it is its own mirror image (always for one element, theta its
y); the row is its own mirror image where every group is, about that theta.

**Turned sums.** With theta from H (0 where H is not its own mirror image),

    S e**(-m - i theta) = X + i Y = (T_r + D_r) + i (T_i + D_i),

T the sum over H of exp(i (y_j - theta)), real and not 0 where H is its own
mirror image (T_i = 0; T_r, a sum of the exponentials of +-i (y_j - theta) with
positive coefficients, does not vanish), and D the sum over the other elements
L of exp(x_j - m + i (y_j - theta)). The sines of a group of L that is its own
mirror image about theta cancel exactly, so D_i is taken over the other groups
alone: zero where every group is its own mirror image, and otherwise not 0, by
the argument above. A part of a row whose other elements lie 11,000 or more
below m may lie closer to an exactly known value than any precision at the cap
resolves (e**-11000 is near 2**-15870), and one past 2**21 below m has a weight
the kernel does not enclose. So D_r and D_i are each held as an exactly known
scale times an enclosure (`sval`): exp(m2 - m) times the sum with the weights
exp(x_j - m2), m2 the largest real part in L, and exp(xg - m) times its own sum
from its largest real part xg. A weight exp(d) with d <= -2**21 is below
2**(-1.44 * 2**21) < 2**(-2 LIMIT), and is enclosed by [0, 2**(-2 LIMIT)]
(`weight`): the sum keeps its leading group, which is not 0, and the far ones
widen it. A sum of such quantities is held at the larger scale, the other's
enclosure times the weight of the scales' difference. The sign of a quantity is
that of its enclosure; where its scale is far the quantity is below 2**(-2
LIMIT) times its enclosure's bound (a few n**2 at most, with n < 2**64, times
g's magnitude in the backward), so below 2**-LIMIT, and an offset of that size
is decided by its sign (`foundations.md`, Deciding a rounding by a sign, Tiny
offsets).

**One element of the largest real part.** Then T = 1, theta = y_t, and the real
part is m plus the offset log(1 + u) / 2 with u = 2 D_r + D_r**2 + D_i**2 = |1
+ D|**2 - 1, which is not 0 (the real part is irrational) and is held at D_r's
scale (a far scale leaves 2 D_r's enclosure deciding u's sign: the squares are
at most exp(m2 - m) n**2 times the scale, below 2**-LIMIT). The offset is
enclosed by log(1 + u) between u / (1 + u) and u where |u| is below 2**-q, else
by Lemma Y on the exact 1 + u, and decided in the offset form
(`foundations.md`, Elementwise library functions, Complex inputs, Forms) at m,
an exact grid point of every format that holds it.

**The angle**, by cases on the turned sums, X's sign read from its enclosure:

- The row its own mirror image (D_i = 0): X is real and not 0. If X > 0 and
  |theta| < pi (a dyadic is never pi, so an enclosure of pi decides it), the
  imaginary part is theta exactly. A theta of 0 is a zero whose sign is that
  of the IEEE sum of the terms' imaginary zeros: of their common sign where
  every y_j is a zero of one sign (an element that is not kept counts with
  the sign of sin y_j), else +0, or -0 rounding toward negative. If X < 0 and
  theta = 0, S is on the negative real axis and the imaginary part is pi.
- H its own mirror image but not the row, X > 0, and |theta| < pi: the angle
  is theta plus the offset atan(D_i / X), of D_i's sign, in the offset form
  at theta, where |theta| plus the offset's largest magnitude stays below
  pi's enclosure (a far offset is below 2**-LIMIT, and pi - |theta| exceeds
  pi_lo - |theta|, a positive dyadic of at most 2**15 + q fractional bits).
- Otherwise the angle is irrational, off the cut, and next to no exactly
  known value: theta plus a nonzero multiple of pi plus an offset, or, where
  H is not its own mirror image, the angle of a sum that is on neither axis
  as in a row with no mirror (Re S != 0 always, and Im S = 0 would make the
  row its own mirror image about 0). It is rounded from the enclosure of the
  angle over S's box (Lemma K's `atan2_range`),
  (S_r, S_i) = exp(i theta) (X, Y), taken once each part of the box keeps one
  sign; with theta = 0 the box's imaginary part is Y itself, of D_i's sign
  where its scale is far.

The enclosures: the weights by Lemma X, cos and sin by Lemma Z (of y_j - theta,
or of y_j with L's sums turned by -theta once), the products and sums as
intervals at q + 64 bits, the logarithm by Lemma Y, and each part decided by
`unit_rounding`, or in the offset form, once its sign is known. q doubles to
the cap.

### The model

    X_j = fl(x_j - m), m the largest real part;
    (r_j, i_j) = exp's model at (X_j, y_j)    (`exp.md`, Complex inputs);
    (S_r, S_i) = the sums of the r_j and of the i_j, each in any order;
    (L_r, L_i) = log's model on (S_r, S_i)    (`log.md`, Complex inputs);
    y = (fl(L_r + m), L_i).

The sums have terms of both signs, so each is bounded by Lemma A with terms
the format holds: |S' - S| <= (Growth(n - 1) - 1) mass, mass the sum of the
terms' largest magnitudes, plus (n - 1) 2**emin Growth(n - 1) with flush.
Both standards take any order here: the measured kernels sum complex
numbers by `torch.sum`, whose order the normal standard does not hold. The
logarithm's model takes the box [S_r] x [S_i] as its input, an earlier
result's box (`log.md`, Complex inputs, Uncertain inputs): the hull of
every branch a point of the box selects. `logsumexp_algorithm(hypot=True)`
and `(sqrt_sum=True)` take log's methods of those names.

**The normal answer** (`foundations.md`, Elementwise library functions, Complex
inputs, The normal answer) is PyTorch's sequence on the rows' normal values: m
the largest real part, NaN where one is (amax) and 0 where it is infinite;
exp's normal sequence at (fl(x_j - m), fl(y_j - 0)), as PyTorch subtracts m +
0i; the parts summed from +0 in index order, every addition rounded; log's
normal sequence at the sum; and (fl(L_r + m), fl(L_i + 0)), each part then
rounded to O. Index order is one of the orders both standards take, so it lies
within the tolerance. The named algorithms have no normal answer.

### The backward

grad_j = g conj(exp(z_j) / S), g finite. An element that is not kept gives
0. With the turned sums above (each element's cos and sin of y_j - theta),

    grad_j = exp(x_j - m) g exp(-i phi_j) (X + i Y) / N,    phi_j = y_j - theta,  N = X**2 + Y**2.

**Exact parts.** As a sum of exponentials, Re(grad_j) N e**(2m) is
Re(g sum_k exp(z_k + conj(z_j))): on the exponent x_k + x_j + i psi its
coefficient is (g n+ + conj(g) n-) / 2, n+ and n- the counts of elements of
that real part with y_k - y_j = psi and = -psi (g_r n for psi = 0). It
vanishes only where g_r = 0 and every group pairs up about y_j, that is, the
row is its own mirror image about theta = y_j; likewise the imaginary part
with g_i = 0. A rational part a != 0 makes Re(grad_j) N e**(2m) less a |S|**2
vanish; |S|**2 holds the exponent 2 x_k for every k, which the first sum, of
exponents x_k + x_j, holds only for a single real part, and there the
differences y_k - y_l must be +-(y_k' - y_j): with the counts compared, the
row is theta - a' and theta + a' alone, as many of each (one value, k equal
elements, for a' = 0), and then exp(i phi_j) / T has the real part 1 / k, so
the part is g_r / k where g_i = 0 or a' = 0 (likewise g_i / k). So:

- every kept element equal (k of them): g / k exactly, both parts, a zero
  of g's sign where g's part is a zero;
- y_j = theta in a row that is its own mirror image: exp(-i phi_j) is 1 and
  Y = 0 exactly, and a part of g that is 0 gives +0, except at an element of
  the top group H, which the next case gives as g's part over k (a zero of
  g's sign);
- H of theta - a' and theta + a' alone (one element included), j in H: the
  part is g's part over k plus an offset, (g_r Q_r + g_i k Q_i) / (k N) for
  the real part and (g_i Q_r - g_r k Q_i) / (k N) for the imaginary part,
  with Q_r = -(T D_r + D_r**2 + Y**2) + k sin(phi_j) Y and
  Q_i = sin(phi_j) X - cos(phi_j) Y (from Re P_j - 1/k and Im P_j for
  P_j = exp(i phi_j) / (X + i Y)). The offset is exactly 0 where it has no
  term (no other element, and g's other part 0 or a' = 0): the part is g's
  part over k, exactly. Otherwise it is not 0 (the cases above), and is
  decided in the offset form at g's part over k (where k is not a power of
  two, an enclosure of it, which is a point where it is dyadic), by its sign
  where it lies closer than any precision resolves.

Every other part is irrational and rounded from its enclosure once its
sign is known; the terms of a product whose factor is exactly 0 drop out
(`sval`), so a part that rests on far terms alone keeps their sign. A part
whose scale exp(x_j - m) or Y's is far is below every step, with that sign.
The model is the chain `multiply(grad, conj(exp(subtract(z, result))))` on
the forward's result, as the real backward's is; its range holds the
reference (`foundations.md`, A chain's range holds the reference).
