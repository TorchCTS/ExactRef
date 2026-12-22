# deg2rad: proof

`exactref.deg2rad(x)` is x pi / 180 and `exactref.rad2deg(x)` is 180 x / pi, elementwise. This file proves that
each one's reference output is the exact value, with the true pi, rounded once, and that `tolerance()` bounds every
implementation of its default model and of the method `formula`, for real, integer, and bool inputs.

Every statement below is about one element, whose input is written x. The compute format is C and the output format
is O. k is the function's constant: pi / 180 for deg2rad and 180 / pi for rad2deg.

## The reference output

**The value.** v = k x. pi is transcendental: were it algebraic, i pi would be a nonzero algebraic number, and
e**(i pi) = -1 would be transcendental (Lindemann's theorem; `foundations.md`, Transcendental values). So k is
transcendental for both functions, and for a finite x != 0 of a binary format, a dyadic number, v is a nonzero
rational times a transcendental number: transcendental. So v is never where a rounding changes, and the reference
is its one rounding to O from one unit interval at P + 2 bits, P = max(precision of O, 128)
(`foundations.md`, Transcendental values).

**The enclosure.** Lemma M (`foundations.md`) gives dyadics pi_lo <= pi <= pi_hi at a working precision w, with
pi_hi - pi_lo <= 2**(4 - w), so pi_lo > 3 for w >= 8. For a = |x|:

- deg2rad: a pi_lo / 180 <= |v| <= a pi_hi / 180. The products a pi_lo and a pi_hi are products of two dyadics, so
  exact, and the quotient by 180 is rounded down for the lower end and up for the upper one, at w bits.
- rad2deg: 180 a / pi_hi <= |v| <= 180 a / pi_lo. The product 180 a is exact, and the quotient is rounded down for
  the lower end and up for the upper one, at w bits.

For x < 0 the two ends are negated and exchanged. Each end is one directed rounding of a quantity that bounds |v|
from its side (pi_lo and pi_hi are positive, and a quotient falls as its positive divisor rises), so the interval
holds v. Its width is relative to the value: pi's enclosure is less than 2**(4 - w) / 3 of pi wide, and each end's
rounding moves it by less than 2**(1 - w) of itself, so the interval is less than 2**(4 - w) |v| wide for every x,
however small. The widths go to 0 as w doubles, and v is no grid point, so the refinement ends
(`foundations.md`, Transcendental values, Finding r). `rounded` holds the rounding and `exact` the interval.

**Special values.**

- deg2rad(+-0) and rad2deg(+-0) are that zero, with its sign: k is positive.
- deg2rad(+-inf) and rad2deg(+-inf) are that infinity.
- NaN gives NaN.

**Range.** |v| is below |x| for deg2rad and less than 58 |x| for rad2deg, so v is finite for every finite x. Where
it is past O's largest value (rad2deg of an x within a factor 58 of it, or an O narrower than x's format) it is
rounded as any such value is (`foundations.md`, Lemma 3, with O's overflow rule). Where it is below O's smallest
step it is rounded likewise. `exact` stores a value past 2**LIMIT or below 2**-LIMIT with its
out-of-range mark (`foundations.md`, The exact output).

**Integer and bool inputs.** As exp's (`exp.md`): the output is float32 unless `dtype` says otherwise, and the
reference is the function of the integer itself, rounded once.

## The default model

The constant enters the value by arithmetic, so it follows rule (b) of `foundations.md`, A scalar
parameter: the default takes k exactly, with the true pi, and a
kernel's rounded constant is the named method `formula`'s.

**The model** is one product with the exact constant:

    Q = fl_C(x k),    output = fl_O(Q),

C the tensor's format for float32 and float64, and float32 for the formats narrower than float32 and for integer and
bool inputs. The rounding in C
is to nearest and is made or left out (`foundations.md`, Notation and Lemma V), then comes the rounding to O. For a
finite x != 0, x k = v is transcendental, so it is no midpoint of C and fl_C(v) is one value.

**It keeps the value.** With `rounding` to nearest, and with the rounding in C left out or with C = O, the output is
fl_O(v), the reference itself: for float32 and float64 inputs with O the input's format and without flush the
default's bounds are the reference alone (integer inputs: below) (with flush, a subnormal x may read as zero and a
subnormal result may be zero: MPS returns 0.0 for deg2rad(2**-127) and deg2rad(2**-126), PyTorch 2.15.0). Wherever C !=
O (a tensor format narrower than float32 with O other than float32, or a float32 or float64 input with a `dtype`
other than its own, or an integer or bool input with a `dtype` other than float32) fl_O(fl_C(v)) is in the bounds
too: for an O narrower than C it is the reference or its
neighbour on the side fl_C(v) moved to, where fl_C(v) lands on a midpoint of O (float32 x = 64.23394012451172 with
dtype=bfloat16: fl_32(v) = 1.12109375 is a midpoint, so 1.125 is held beside the reference 1.1171875), and for a
wider O it is fl_C(v) itself (float32 deg2rad(45) with dtype=float64 holds 0.7853981852531433). Under a directed
`rounding` the rounding in C is still to nearest (`foundations.md`, Notation), so the bounds hold Lemma V's two
cases: float32 deg2rad(45) toward -inf has the reference 0.7853981256484985 and also holds fl(v) =
0.7853981852531433, and for an O narrower than C the result may move only where fl_C(v) lands on a value of O.

**The bounds.** The enclosure of v above, each end widened by Lemma 1 for the rounding in C, and Lemma 3 for the
rounding to O and the tolerance from the reference, with the infinity's flag where the range may pass C's or O's
largest value. The reference is in the range: it is the model with the rounding in C left out.

**Integer inputs.** PyTorch first converts an integer input to float32, to nearest even. That conversion is a
model rounding, made or left out: x is x itself or fl_32(x), and the outputs are those above for each of the two,
their ranges joined (`foundations.md`, Elementwise library functions, The model, Integer inputs).

**Uncertain inputs.** An input that is an earlier result is any value of its box (`foundations.md`, Results as
inputs). v = k x increases with x, so its values over the box lie between the enclosure's lower end at the box's
lower end and its upper end at the box's upper end; Lemma 1 and Lemma 3 then apply as above. A stored value that
may be an infinity may give that infinity, and one that may be NaN may give NaN.

**The normal answer** is the model with every rounding made, each to nearest with ties to even, on the input's
normal value:

    fl_O(fl_C(x k)),

found from the enclosure of v by one unit interval in C, with an integer x converted to float32 first, and with
flush an x whose magnitude is below R1's read threshold (`foundations.md`, Flush to zero between formats) read as a
zero of its sign. It is one of the model's implementations, so it lies within the tolerance.

## `formula`

`deg2rad_algorithm(formula=True)` and `rad2deg_algorithm(formula=True)` are PyTorch's kernels: one product with
the rounded constant. Let k_C = fl_C(k), k rounded to nearest into C. k is irrational, so it is no midpoint of C
and k_C is one value, found from Lemma M's enclosure of k by one unit interval. The method computes

    Q = fl_C(x k_C),    output = fl_O(Q),

which is `multiply`'s model on the operands x and the scalar k_C, held exactly (`multiply.md`, Held scalars): one
rounding in C, made or left out, then the rounding to O. Its interval before the final rounding, its overflow
rules, its flush-to-zero cases, and its bounds for an x that is an earlier result are `multiply`'s on those
operands. For the formats narrower than float32 the product is computed in float32 and rounded once to the format.

PyTorch holds k as a double literal and multiplies by it as a scalar, which the kernel rounds to the compute format
C (float32 for the formats narrower than float32). For float64 that is k_C. For float32 the double literal rounded
to float32 is fl_32(k) itself, for both constants, so it is k_C as well.

**Measured from the reference and not joined with it.** Lemma 3 (`foundations.md`) holds for any reference, so the
finite range comes from the method's interval and the tolerance is the larger distance from fl_O(v), this file's
reference, to its ends. The method's value is not v rounded once:

    |x k_C - v| = |x| |k_C - k| <= |x| ulp_C(k) / 2 <= 2**-p |v|,

for C's precision p (k is a normal number of float32 and float64, so ulp_C(k) <= 2**(1 - p) k), and 2**-p |v| is
less than ulp_C(v) where v is normal in C. So the product before its rounding lies less than one unit of C's last
place from v, and Q half a unit of its own binade further.

**Where it leaves the default.** In float32, over the 8,388,608 values of one binade of x, fl(x k_C) differs from
the reference at 792,445 of them for deg2rad and at 1,194,116 for rad2deg, each time by one unit of the last place
(counted with exact integer arithmetic at every value within 2**-40 of a midpoint). With `rounding` to nearest the
default reports those outputs as off, and this method holds them.

**Integer inputs** are converted as in the default, the conversion made or left out. **The normal answer** is
fl_O(fl_C(x k_C)) with every rounding to nearest even, and with flush as the default's.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g, grad_x = g k: the function itself at g. Its reference is the forward's at g in x's
place: for a finite g != 0 a transcendental number, rounded once from the enclosure above; a zero g gives that
zero, an infinite g that infinity, and a NaN g NaN. The gradient does not depend on x, so it is the same at every
x, a NaN or an infinite x included. Integer inputs have no gradient.

**The default model** is the forward's on g: fl_O(fl_C(g k)), with the exact k. Its normal answer is the forward's
at g.

**`formula`.** PyTorch computes grad * M_PI_180 and grad * M_180_PI, the product of grad and the same double
literal as a scalar. The method is the forward's `formula` on g: fl_O(fl_C(g k_C)), by `multiply`, measured from
this gradient's reference and not joined with it.
