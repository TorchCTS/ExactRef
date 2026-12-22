# hard_swish: proof

`exactref.hard_swish(x)` is the elementwise

    hard_swish(x) = x clamp(x + 3, 0, 6) / 6 = x hard_sigmoid(x).

This file proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every
implementation of the default model and of the methods `formula` and `sixth="float32"`, forward and backward, for
real floating-point, integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The compute format is C (precision p_C) and
the output format is O; D_C is the default compute format, the tensor's format in float32 and float64 and float32
for inputs of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at
least float32's precision is its own). No step is a library function, so `ulps` has no part here.

## The reference output

**The value.** 0 for x <= -3, x for x >= 3, and x (x + 3) / 6 between, with its minimum -3/8 at x = -3/2.
hard_swish(+-0) is +-0 (x times 1/2). For x <= -3 the zero is -0, a negative x times the clamp's +0, as every
kernel's product gives. hard_swish(+inf) is +inf, and hard_swish(-inf) is -0, its value at every x <= -3 (PyTorch
gives NaN there, -inf times 0, and is reported as off). NaN gives NaN.

**Rational everywhere.** A finite x of a binary format is n 2**e for integers n and e, so x (x + 3) / 6 is a
quotient of two integers, and the rounding to O is decided exactly in every rounding mode, ties included, by the
sign of an integer, as `divide` decides a quotient (`divide.md`, The reference output). `rounded` holds that one
rounding and `exact` the quotient (`foundations.md`, The exact output). Nothing is enclosed or refined.

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient.

## The default model

The formula's own chain:

    s = fl(x + 3),    t = min(max(s, 0), 6),    P = fl(x t),    y = fl(P / 6),

s and the quotient rounded in C, and the product P rounded to C's precision with no exponent limit; then the
rounding to O. Each rounding is to nearest with either tie and may be left out (`foundations.md`, Notation and
Lemma V). The clamp selects s, 0, or 6 and rounds nothing. It is joined with the reference.

**It keeps the value.** For x in [-6, -3/2] the sum x + 3 is exact (the difference of two values of C within a
factor 2 of each other is a value of C), so next to -3 nothing is lost; elsewhere either s < 0, which the clamp
takes to an exact 0, or s >= 3 / 2, which carries one rounding of relative size 2**-p_C. The product and the
quotient add one rounding each, and no step subtracts. This holds where C holds 6 and its overflow threshold is
above 6, as the compute format of every named format does.

**Where PyTorch's chain is the same.** PyTorch's chain has the product in C's range. The two agree wherever x t is
at most C's largest value L:

- a nonzero product below C's smallest normal number 2**emin is exact in C. It needs |x| < 2**emin: for
  |x| >= 2**emin it would need 0 < t < 1, so x in (-3, -2), where s = x + 3 is exact and a multiple of 2**(2 - p_C),
  C's unit there, and |x t| >= 2**(3 - p_C), above 2**emin in float16, bfloat16, float32, and float64. And for
  |x| < 2**emin, s is 3 exactly and the product 3 x is a multiple of C's smallest step below 2**emin, a value of
  C;
- from 2**emin up to L, rounding in C and rounding to C's precision are the same rounding.

Past L, which needs t = 6 and x above about L / 6, PyTorch's product is +inf and its output +inf where the value
is x: 22,369,621 float32 inputs. There `formula` holds PyTorch (below) and the default reports it as off.

**The bounds.** Let x lie in [x_lo, x_hi] (a value x is the box [x, x]; an earlier result's box is `foundations.md`'s
Results as inputs).

- s lies between fl(x_lo + 3) and fl(x_hi + 3), each end widened by Lemma 1 at its own binade (Lemma 1, One
  rounding at each end); t is the clamp of those two ends, in [0, 6].
- x t, with t >= 0, is least at (x_lo, t_lo) for x_lo > 0 and at (x_lo, t_hi) otherwise, and greatest at
  (x_hi, t_hi) for x_hi > 0 and at (x_hi, t_lo) otherwise (`foundations.md`, A step at the corners of its inputs'
  ranges). x and t are taken as independent; every pair an implementation forms lies in the box of the two
  ranges, so the hull holds it.
- P is that interval with each end moved outward by half a unit of its own binade at C's precision, no exponent
  limit: a rounding to nearest is monotone and moves a value by at most half a unit of that value's binade
  (`foundations.md`, A library value over a positive range, for a positive range; a negative one is its mirror).
- P / 6 at P's two ends; Lemma 1 widens it for the rounding in C, and Lemma 3 gives the final rounding to O and
  the tolerance from the reference.

The range is joined with the reference (`foundations.md`, A chain's range holds the reference). A box that may
hold a non-finite value has no bound; a stored non-finite x gives the reference's special value.

**The normal answer.** s = fl(x + 3) and the clamp in C, P = x t rounded once to nearest even at C's precision with
a 20-bit exponent field, then fl(P / 6) in C and the rounding to O. These hold for a finite x; at x = +-inf the
answer is the reference's special value.

## `formula`

PyTorch's hard_swish (`Activation.cpp`, `ActivationKernel.metal`), in D_C:

    y = fl(fl(x min(max(fl(x + 3), 0), 6)) / 6),

every step in D_C's range, as a chain of this library's operations (`add`, the clamp, `multiply`, and `divide`),
its range measured from the reference and not joined with it. Where the product may overflow, the range is taken
past it by IEEE rules (`foundations.md`, A chain past an infinite intermediate): the product is +inf, since t >= 0
and an overflow needs x > 0, and +inf / 6 is +inf. So there the method's bounds are IEEE's value, `may_be()` names
+inf, and the finite range reaches D_C's largest value where a finite product lies beside the overflow
(`foundations.md`, A step at the corners of its inputs' ranges, Past an overflow). At x = -inf the chain is
-inf times 0, NaN, and `may_be()` names NaN.

## `sixth="float32"`

`hard_swish_algorithm(sixth="float32")` sits on `formula`'s chain: it is CUDA's forward
(`ActivationHardswishKernel.cu`), in D_C:

    y = fl(fl(x min(max(fl(x + 3), 0), 6)) k),    k = f(1 / 6) = (1 / 6) (1 + 2**-25),

with k the float32 value nearest 1 / 6 in every tensor format (`hard_sigmoid.md`, The constant, proves the
identity). It is `formula`'s chain with the last division replaced by `multiply` with the held scalar k
(`multiply.md`, Held scalars), in D_C's range, so its product overflows as `formula`'s does and its bounds there are
IEEE's +inf. It is measured from the reference and not joined with it. Before its last rounding the value is
`formula`'s quotient made larger in magnitude by 2**-25 of itself: in float32 the result is `formula`'s or the value
of float32 next to it, and in float64, where the quotient is in float64's normal range, it is between 2**27 and
2**28 units farther from 0, up to about 2.7e8 units from the exact value.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g D,    D = 0 (x < -3),    D = (2 x + 3) / 6 = x / 3 + 1 / 2 (-3 < x < 3),    D = 1 (x > 3).

**The kinks and NaN.** The derivative does not exist at x = -3 (0 on the left, -1/2 on the right) and at x = 3 (3/2
on the left, 1 on the right). PyTorch's kernels give 0 for x <= -3 and g for x >= 3, and the reference follows them.
At a NaN x PyTorch's CPU vector path and MPS give NaN, and its scalar path and CUDA's kernel give g; the reference
is the CPU's NaN, and the bounds there also hold g.

**The reference.** Inside (-3, 3), g (2 x + 3) / 6 is a quotient of two integers, rounded exactly as `divide` rounds
one. It is 0 at x = -3/2, the function's minimum, a zero of g's sign (NaN for an infinite g). Elsewhere it is g (x
>= 3) or 0 (x <= -3): for x <= -3 the reference is +0 for every g, an infinite or NaN one included, the kernels'
selected value, and a -0 is the other zero, which `covers()` accepts as at a tie of zeros
(`foundations.md`, Zeros of opposite sign at a tie).

**The default model.** The derivative is rational, so no library value stands for it: inside (-3, 3) the model is
a chain that keeps the value,

    n = fl(2 x + 3),    d = fl(n / 6),    grad_x = fl(g d),

each rounding in C, to nearest with either tie, made or left out, then the rounding to O; outside it is the
reference's 0 or g. 2 x is exact, and for x in [-3, -3/4] the sum 2 x + 3 is exact too (the difference of two
values of C within a factor 2 of each other is a value of C), so next to D's zero at -3/2 nothing is lost;
elsewhere n >= 3/2 in magnitude carries one rounding. With every rounding in C left out the chain is the exact
value, so its range holds the reference.

- Each of n and d never falls as its input rises, so over x's box each is taken at the box's two ends, widened by
  Lemma 1 at each end's own binade; over a box that holds a kink the range of d is the hull of the pieces' ranges
  and the kink's value (`foundations.md`, Lemma Im).
- g d over the box of g and d's range is taken at its four corners (`foundations.md`, A step at the corners of
  its inputs' ranges); Lemma 1 widens it for the rounding in C, and Lemma 3 gives the bounds.

The normal answer is the chain with each rounding to nearest even. A stored x that the flags allow to be +inf gives
g, one that may be -inf gives +0, and one that may be NaN gives NaN and g, each joined with the bounds; this holds
for `formula` and `sixth` too.

**`formula`** is PyTorch's backward as written (`Activation.cpp`, `ActivationHardswishKernel.cu`), in D_C:

    grad_x = 0 (x <= -3),    grad_x = fl(g fl(fl(x / 3) + 1 / 2)) (-3 < x < 3),    grad_x = g (x >= 3),

with NaN and g both held at a NaN x, as above; a chain of `divide`, `add`, and `multiply`, measured from the
reference and not joined with it, with the branch taken per element from x's range and the hull of the branches
where the range holds a kink. fl(x / 3) is within half a unit of 1/2's binade of x / 3 next to x = -3/2, and the sum
then cancels: its error stays that size while D goes to 0, where the default's exact sum 2 x + 3 keeps it. So there
the default reports PyTorch as off and this method holds it.

**`sixth="float32"`** changes the forward only: the kernel's backward has no sixth, and the method's backward is
`formula`'s.
