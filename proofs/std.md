# std: proof

`exactref.std(x, axis, correction=...)` is the standard deviation of the
reduced elements of each output. This file proves that its reference is the
square root of the exact variance rounded once, and that `tolerance()`
bounds its models. The variance, its notation (x_1 .. x_n, c, S1, S2, C, O),
and its two models are `var.md`'s.

## The reference output

For n - c > 0,

    std = sqrt(var) = sqrt((n S2 - S1**2) / (n (n - c))),

the square root of `var.md`'s exact fraction. With T = n S2 - S1**2 formed
exactly from the product kernel's sums, as var forms it, the value is
sqrt(num / den) for integers num and den (c is a fraction), which
`foundations.md`'s Lemma R rounds by one integer square root: exactly where
the root is rational, ties included, and otherwise from the unit interval
that holds it. `exact` holds the root or that interval. No rounded variance
is formed on the way, so std is not always the square root of `var`'s
output: the two differ wherever the variance's own rounding moves the root
across a rounding boundary.

A complex input's variance is its parts' variances added (`var.md`), and its
std the root of that sum. T = 0 gives 0. Where n - c <= 0 the variance is
an infinity, or NaN where T = 0, and std is the same; a non-finite element
gives NaN.

## The models

**Two passes** (`std`). The variance by `var.md`'s two-pass model with its
result held in C, then

    y = SQRT(var), a square root in C,

then the rounding to O. A square root is correctly rounded on every
platform measured (`sqrt.md`), and `ulps` widens it as it does sqrt's. The
bounds are the chain's: `var`'s own bounds as an earlier result into `sqrt`
(`sqrt.md`, Uncertain inputs), measured from std's reference (Lemma 3),
which the range holds (`foundations.md`, A chain's range holds the
reference).
PyTorch's reduction to a single output on a CPU (`std_var_all_cpu`) takes
the mean as the input's own mean, rounded to the input's format, and the
other steps in float64. For float64 inputs these are the model's own
steps. For float32 inputs the default compute format bounds it too. Its
mean is one the model's mean step allows. Each deviation and square of
float32 values is exact in float64, so it is one of the values the model's
steps at float32 allow. Its sum's error in float64 in any order is at most
Growth(n - 1) (n - 1) 2**-53 times the mass, below the float32 bound's
leading part r N/2 with r = 2**-24 and N at least twice the mass. And the
division and the root in float64, then one rounding to float32, are within
the model's two roundings at float32. With
`compute="float64"` the model holds the mean in float64, which PyTorch
does not, and rejects its output where the mean is large beside the
spread.

**Welford** (`std_welford`). The same root on `var_welford`'s bounds
(`var.md`, var_welford): PyTorch wherever a reduction leaves more than one
output, with float64 accumulators on a CPU and the compute format's on CUDA.

`normal()` is the two-pass chain's normal answer. `std_welford` has none.

## The backward

`std.backward(x, grad, axis)` has, for the output's gradient g,

    grad_i = g (x_i - mu) / ((n - c) std).

**The reference.** With D_i = n x_i - S1 (exact) and var = T / (n (n - c)),

    grad_i = sign(g D_i) sqrt(g**2 D_i**2 / (n (n - c) T)),

a signed square root of a fraction of exact integers, rounded by Lemma R.
The other cases follow PyTorch's formula, `grad / (2 result)` set to 0 where
the result is 0 and then var's gradient formula on that quotient, by IEEE
rules on exact values: T = 0 with n - c > 0 gives +0 (the quotient is set
to 0, and the deviation is +0); a non-finite element or n - c <= 0 gives
NaN (the result is not finite, or the formula's scalar 2 / (n - c) is an
infinity beside a zero quotient); a NaN g gives NaN, an infinite g an
infinity of the product's sign, or NaN at a zero deviation; a zero g or a
zero deviation gives a zero of the product's sign.

**The model.** The same formula, each step an operation of this library on
the forward's result r under the same tolerance arguments:
q = `divide(grad, multiply(r, 2))`, then `var.backward(x, q)` (`var.md`, The
backward). The bounds are that chain's, measured from the gradient's own
reference, which the range holds (`foundations.md`, A chain's range holds
the reference). Where every implementation of the forward's model gives r = 0
(its bounds are the point 0), the quotient is set to 0 and the gradient's
bounds are the point 0; where r may be 0 or not, the chain's quotient has no
bound, and neither has the gradient.
