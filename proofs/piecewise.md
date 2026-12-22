# relu, hardtanh, threshold, hardshrink, softshrink, leaky_relu, prelu: proof

Each of these activations is x on part of the line and another simple value on the rest. This file proves the
reference of each, and that the bounds hold every correct implementation: with exact inputs, with a scalar
parameter, with an earlier result as input, and under flush to zero, forward and backward. Every statement is
about one element x of a float format F. An earlier result's element is a box [a, b] (`foundations.md`, Results
as inputs). The shared rules are in `foundations.md`, Exact-value operations.

## The reference output

- `relu(x)` is max(x, 0).
- `hardtanh(x, lo, hi)` is min(max(x, lo), hi), and `relu6` is `hardtanh` with the bounds 0 and 6. `hardtanh`
  with lo > hi raises ValueError; PyTorch also raises.
- `threshold(x, t, v)` is x where x > t, and v elsewhere.
- `hardshrink(x, lambda)` is 0 where -lambda <= x <= lambda, and x elsewhere.
- `softshrink(x, lambda)` is x - lambda where x > lambda, x + lambda where x < -lambda, and 0 elsewhere.
- `leaky_relu(x, s)` is x where x > 0, and s x elsewhere.
- `prelu(x, w)` is x where x > 0, and w x elsewhere, with the weight w broadcast along dimension 1 of x.

A NaN x gives NaN in every one (`foundations.md`, NaN operands). An infinite x is ordered as the extended real line
orders it, and takes its branch's value by IEEE 754. `hardshrink` with lambda < 0 is the identity, as its definition
gives (the band is empty). `softshrink` with lambda < 0 raises ValueError; PyTorch also raises, and also for a
lambda above the format's largest value. A NaN lambda or threshold raises ValueError in all three operations: no
element's branch is defined by a comparison with NaN (PyTorch raises for `softshrink`'s and not for the others). On
a float tensor a NaN bound of `hardtanh` does not raise: its forward is NaN everywhere, by `clip`'s rule
(`minmax.md`), and its gradient's reference is 0, `clamp_backward`'s and the CPU vector body's value, with the
bounds holding 0 and `grad`, since the CPU scalar tail, CUDA, and MPS give `grad` where x is on the other bound's
inner side.

**Four selections.** `relu` and `hardtanh` are `clip` with scalar bounds, and `minmax.md` proves their reference:
x or a bound, with nothing rounded. `threshold` returns x or v, and `hardshrink` returns x or 0. Where the result
is a scalar parameter (a bound, or v), it is `convert_float_format` of the given number into the output format,
with that operation's reference, model, and settings (`foundations.md`, A scalar parameter, A scalar that is the
result).

**Three rounded values.** `softshrink`, `leaky_relu`, and `prelu` are one exact value rounded once:

- `softshrink` outside its band is `subtract(x, lambda)` or `add(x, lambda)`, with lambda as given;
- `leaky_relu` for x <= 0 is `multiply(x, s)`, with s as given;
- `prelu` for x <= 0 is `multiply(w, x)`.

Their special values and the sign of a zero product are those operations' (`subtract.md`, `add.md`, `multiply.md`).
At x = 0 both branches of `leaky_relu` and `prelu` give a zero for a finite s or w, so the test x > 0, PyTorch's,
decides only the sign of that zero and the gradient.

**Zeros.** `relu(-0)` is +0 by IEEE 754-2019's maximum, and `softshrink` inside its band is +0; the bounds hold
both zeros at those elements (`foundations.md`, Zeros of opposite sign at a tie). `hardshrink` inside its band is
+0.

**Integer inputs.** `relu`, `hardtanh`, `relu6`, and `threshold` take integer tensors, exactly, with integer
parameters. A parameter that is not an integer the format holds raises ValueError. PyTorch truncates `hardtanh`'s
bounds to integers; that is not followed, since it changes the clamp. `hardtanh` on integers raises for a bound
the format does not hold, where `clip` saturates it (`minmax.md`). The difference is intended: `hardtanh`'s bounds
are values of the tensor, and `clip`'s are limits. `hardshrink`, `softshrink`, `leaky_relu`, and `prelu` on an
integer tensor raise TypeError.

## The tolerance

**Exact inputs.** `relu` rounds nothing and has no parameter: its tolerance is 0, and `covers()` accepts either zero
at x = -0. `hardtanh`, `threshold`, and `hardshrink` have the tolerance 0 outside their parameters' gaps (next),
except where the result is a bound or fill value the format does not hold, which has `convert_float_format.md`'s
tolerance. `softshrink`, `leaky_relu`, and `prelu` have that of their one rounded operation.

**A parameter that only selects** (`foundations.md`, A scalar parameter, (a)): `hardtanh`'s bounds, `threshold`'s
threshold, and `hardshrink`'s lambda. The reference uses the parameter s as given. The default model reads
s' = fl_F(s), with F the tensor's format whatever the compute format is, and the operation's `held=H`
(`hardtanh(x, lo, hi, held=H)`) names another
reading, s' = fl_H(s), with H a format or a sequence of formats. For an exact x the bounds are the image over the
interval between s and s' (Lemma Im in the parameter):

- `hardtanh`: `minmax.md`, A scalar operand or bound.
- `threshold`: for an x that does not lie between t and t' (ends included) the bounds are the reference; for an x
  between them they hold x and v. At x = float32(0.1), which is above 0.1, `threshold(x, 0.1, v)` is x by the
  reference and v with t', and the bounds hold both. Where the result is v it has `convert_float_format.md`'s
  bounds for v.
- `hardshrink`: for an |x| that does not lie between lambda and lambda' (ends included) the bounds are the
  reference; for one between them they hold 0 and x.

The reading by device: in float32 and float64 every device reads these parameters in the tensor's format, the
default. In the 16-bit formats a device may convert the scalar through float32: that reading is
held=("float32", F). The CPUs' 16-bit `threshold` compares in float32, which held="float32" covers.
How each device reads `hardshrink`'s lambda and `threshold`'s threshold was measured on PyTorch 2.15.0 on the macOS arm64 CPU and MPS and the Linux arm64 CPU and CUDA, and 2.14.1 on the Windows x86 CPU; only scalars that are
the result were measured for conversions. No default holds two readings.

**A parameter that enters the value** (`foundations.md`, A scalar parameter, (b)): `softshrink`'s lambda and
`leaky_relu`'s slope. The default model takes the scalar exactly, in the comparison and in the arithmetic, as
`add.md` and `multiply.md` take a scalar: its one rounding before the output's is the operation's own, and with
exact inputs its cases are the exact value rounded in the compute format C and then to the output, and the exact
value rounded once (`foundations.md`, Lemma F). A kernel that rounds the scalar to a format H first is a named
algorithm, with its bounds measured from the reference by Lemma 3 (`multiply.md`, Held scalars):

- `softshrink` is `subtract` and `add`, and the algorithm is `add_held_scalar(H)`, with H a format or a sequence
  of formats: `softshrink` at
  lambda' = fl_H(lambda), in its comparison and in its sum. Such a parameter moves every element outside the band:
  the method's value is fl(x - lambda') where the reference is fl(x - lambda). In float32 and float64 every device
  measured reads lambda in the tensor's format; in the 16-bit formats a device that converts it through float32
  is H = ("float32", F), as for a selecting parameter.
- `leaky_relu` accepts `multiply_held_scalar(H)` as `multiply` does (`prelu`'s weight is an array in F, below). H is
  the tensor's format in float32 and float64 on every device; on MPS, which then computes in float32, it is the
  format in float16 and ("float32", F) in bfloat16, read from the Scalar path `hardshrink` and `softshrink`
  share (`ActivationKernel.mm`, and measured); the float16 reading is measured (MPS matches it on all 65,536
  float16 values, PyTorch 2.15.0), and in bfloat16 the two readings agree at the recorded slope 0.01, so the
  route there is inferred; it is float32 in the 16-bit formats on the
  CPUs and CUDA.

None of these readings is part of the default. `prelu`'s weight is an array, so its product has `multiply.md`'s
model with no scalar. For x > 0 `leaky_relu` and `prelu` return x itself, with the tolerance 0.

**An earlier result as input.** The stored value lies in [a, b], and the bounds are the image of the box
(`foundations.md`, Lemma Im), measured from the reference by Lemma 3:

- `relu` and `hardtanh` are non-decreasing: the images of the two ends (`minmax.md`).
- `threshold` and `hardshrink` with their parameter's gap: the scalar is an operand with the box between its two
  readings beside x's box, and J holds both readings (`foundations.md`, A scalar parameter, An uncertain x). The
  two items below are stated for one reading t or lambda; the bounds are the hull of them over both readings and
  the values between, joined with `convert_float_format.md`'s bounds of v or of the scalar where the result may
  be it. `threshold(x, 0.1, 10)` with x's box [float32(0.1), 0.2] holds 10.
- `threshold`: J = {t}, with the value v at t and below, and the limit t from above. S([a, b]) holds f(a) and
  f(b), v where a <= t <= b, and t where a <= t < b. The limit t is not attained. Where it is the lower bound and
  no attained member of S equals it, the bound moves to the least value of F above t, since the output there is
  x itself, a value of F; where an attained member equals it, it stays (`threshold(x, 0, 0)` on [-1, 1] keeps 0).
- `hardshrink`: J = {-lambda, lambda}, with the value 0 at both, the limit lambda from above lambda, and the limit
  -lambda from below -lambda. S([a, b]) holds f(a), f(b), 0 where the box meets the band, lambda where
  a <= lambda < b, and -lambda where a < -lambda <= b. A box that reaches a limit also holds the band's 0, so no
  limit is an extreme alone, and no bound moves.
- `softshrink`: the exact value is continuous and non-decreasing in x. The output at a stored value is the model's
  cases at it (in a format narrower than float32, the sum rounded in float32 and then to the format, or rounded
  once), and each case is non-decreasing. So the bounds run from the lowest case at a to the highest case at b, and
  a box's bounds are never narrower than a point's.
- `leaky_relu` and `prelu` are continuous, x on the positive side and a product on the other, with J = {0}. The
  bounds hold the part of the box above 0 as it is, 0 where the box holds it, and `multiply.md`'s bounds for the
  product on the part of the box at or below 0 (Results as inputs).

A stored infinity or NaN that the earlier result's flags allow maps by the special values.

**Flush to zero.** With `flush_to_zero`, an x below R1's read threshold (`foundations.md`, Flush to zero between
formats) may be read as a zero of its sign, and a result below R2's threshold may be a zero (`foundations.md`,
Exact-value operations, Flush to zero, (a) and (b)): x has two readings, itself and that zero, and the bounds are
the hull of the operation's values at them. A threshold or lambda whose reading is below the read threshold has the
zero reading too (`foundations.md`, A scalar parameter): float32 `threshold(-0.0, -1e-40, 5)` may return
5. The three rounded values take the flush as `subtract.md`, `add.md`, and `multiply.md` have it. `relu`, `relu6`,
and `hardtanh` select between x and a scalar bound with the same code as `maximum` and `minimum`, so
`foundations.md`, Flush to zero, (c) applies: float32 `relu(-2**-140)` may return -2**-140. No float16
tensor value is below the read threshold under the default compute format, so no tensor value flushes there; a
scalar read in float32 (held="float32") still may. Without the option none of this is in the bounds.

**What is not covered.** MPS's `threshold` of a NaN x returns the fill value v, not NaN. The reference is NaN, and
that output is not covered. Read from the source and not measured: MPS's `hardtanh` backward (and `relu6`'s)
multiplies 0/1 masks by `grad` (`Activation.mm`), so a masked element with an infinite or NaN `grad` is NaN where
the reference is +0; and MPS's `prelu` forward is relu(x) + w * select(x < 0, x, 0), so at x > 0 an infinite or
NaN weight gives NaN where the reference is x. Neither is covered.

## The normal answer

`normal()` is the default model with every step rounded to nearest. For `relu` that is the reference. With a
parameter that only selects it is the operation at s', so `normal()` of `threshold(x, 0.1, v)` at x = float32(0.1)
is v where the reference is x. `softshrink`'s, `leaky_relu`'s, and `prelu`'s are `subtract.md`'s, `add.md`'s, and
`multiply.md`'s, with the scalar taken exactly; under a held-scalar algorithm it is the normal answer at the held
value.

## Backward

The five gradients in the table select `grad` or +0 by a mask: a masked element is +0 whatever `grad` is
(`foundations.md`, Gradients of exact-value operations). Away from the kinks the mask is the derivative. At a kink
the derivative does not exist, the reference is PyTorch's CPU value, and the bounds hold 0 and `grad`, since
PyTorch's devices disagree there. At a NaN x no derivative exists either; the reference is again the CPU kernel's
value, and the bounds hold 0 and `grad`.

| Operation | `grad` where | 0 where | At the kink | At a NaN x |
|---|---|---|---|---|
| `relu` | x > 0 | x <= 0 | 0 at x = 0 | `grad` |
| `hardtanh` | lo < x < hi | x <= lo or x >= hi | 0 at lo and at hi | 0 |
| `threshold` | x > t | x <= t | 0 at x = t | `grad` |
| `hardshrink` | x < -lambda or x > lambda | -lambda <= x <= lambda | 0 at +-lambda | 0 |
| `softshrink` | x < -lambda or x > lambda | -lambda <= x <= lambda | 0 at +-lambda | 0 |

- `hardtanh` (so `relu6`), `hardshrink`, and `softshrink` at a NaN x: the CPU kernel returns 0 in its vector body
  and `grad` in its scalar tail, and CUDA returns `grad`. The reference is 0, the vector body's value, and the
  bounds hold 0 and `grad`.
- MPS returns `grad` at `hardtanh`'s bounds, so at `relu6`'s 0 and 6; the bounds hold it.
- `leaky_relu` multiplies: `grad` where x > 0, and the product of `grad` and s elsewhere, at x = 0 and at a NaN x
  too, as PyTorch tests x > 0. The product is `multiply(grad, s)`, with the slope taken exactly by default and
  held under `multiply_held_scalar`, as in the forward.
- `prelu` multiplies: x receives `grad` where x > 0 and w times `grad` elsewhere; w receives +0 where x > 0 and x
  times `grad` elsewhere, summed over the elements that share the weight
  by `foundations.md`, Gradients of exact-value operations (the broadcast sum). Each per-element value is
  `multiply.md`'s backward.

**A scalar parameter.** For a parameter that only selects, the model's kink is at s' and the reference's at s. For
an x between them (ends included) the mask may be either value, and the bounds hold 0 and `grad`. `softshrink`'s
kink is at lambda by default and at the held lambda' under `add_held_scalar`.

**An uncertain input.** Where x's box holds a kink, the bounds are the hull of the gradients on both sides and at
the kink itself: 0 and `grad`, and for `leaky_relu` and `prelu` the hull of `grad` and the product's bounds. A
stored value that the operand's flags allow (a NaN, an infinity) is one more value of the operand, and the
exact-input rule for it joins the bounds: a possible NaN x adds the table's last column, with its 0 and `grad`,
and an infinity takes its side's mask.
