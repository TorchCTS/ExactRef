# softsign: proof

`exactref.softsign(x)` is the elementwise

    softsign(x) = x / (1 + |x|).

This file proves that the reference output is the exact value rounded once, and that `tolerance()` bounds every
implementation of the default model and of the method `formula`, forward and backward, for real floating-point,
integer, and bool inputs (complex inputs raise `TypeError`).

Every statement below is about one element, whose input is written x. The compute format is C (precision p_C) and
the output format is O; D_C is the default compute format, the tensor's format in float32 and float64 and float32
for inputs of lower precision (float16, bfloat16, and the 8-bit formats; a user-built format of at
least float32's precision is its own). No step is a library function, so `ulps` has no part here.

## The reference output

**The value.** 1 + |x| is at least 1, so softsign(x) has x's sign, is 0 only at 0, and lies strictly inside (-1, 1)
for a finite x. It rises with x: its derivative is 1 / (1 + |x|)**2 > 0. softsign(+-0) is +-0. softsign(+inf) is 1
and softsign(-inf) is -1, the limits (PyTorch gives NaN there, inf / inf, and is reported as off). NaN gives NaN.

**Rational everywhere.** A finite x of a binary format is n 2**e for integers n and e, so

    softsign(x) = n 2**e / (1 + |n| 2**e)    (e >= 0),        n / (2**-e + |n|)    (e < 0),

a quotient N / M of two integers with M > 0. No enclosure is needed and nothing is refined: a value v of O, or the
midpoint of two neighbouring values, is compared with the quotient by the sign of the integer v M - N, so the
rounding to O is decided exactly in every rounding mode, ties included, as `divide` decides a quotient
(`divide.md`, The reference output). `rounded` holds that one rounding and `exact` holds the quotient
(`foundations.md`, The exact output).

**Integer and bool inputs.** The output is float32 unless `dtype` says otherwise. The reference is the function of
the integer itself (a bool as 0 or 1), and the model reads it as `foundations.md`'s Integers read in a
floating-point format says. Integers have no gradient. PyTorch's composite forms |x| + 1 in the integer format,
which wraps at its largest value, and abs at a signed format's smallest (int8 127 gives 127 / -128 = -0.9921875,
and int8 -128 gives -128 / -127 = 1.0078740; read from the source, not measured);
that output is off by default and outside `formula`, which runs on the integer read as above.

## The default model

The formula's own chain, which is PyTorch's (`torch/nn/functional.py`, `input / (input.abs() + 1)`):

    D = fl(|x| + 1),    y = fl(x / D),

both roundings in C, then the rounding to O. Each rounding in C is to nearest with either tie and may be left out
(`foundations.md`, Notation and Lemma V). |x| is exact.

**It keeps the value.** D is within 2**-p_C of 1 + |x| relatively, and the quotient adds one rounding, so nothing
cancels at any x. Nothing overflows either: |x| + 1 is below C's overflow threshold for every finite x of a format
whose largest value L has a unit above 2 (L + 1 < L + ulp(L) / 2; float16, bfloat16, float32, and float64 are
such formats), and D >= 1 gives |x / D| <= |x|. In float32 and float64 PyTorch's sequence is this chain at every
finite input.

**The bounds.** Let x lie in [x_lo, x_hi] (a value x is the box [x, x]; an earlier result's box is `foundations.md`'s
Results as inputs). a = |x| lies in [a_lo, a_hi], with a_lo = 0 where the box holds 0 and the smaller end's
magnitude otherwise.

- D lies in [1 + a_lo, 1 + a_hi] widened by Lemma 1 for one rounding in C, each end at its own binade (Lemma 1,
  One rounding at each end), and its lower end is at least 1: the rounding is monotone and fl(1) = 1.
- x / D rises with x for every D > 0, and moves one way with D for every x, so over the box of x and D's range
  it lies between its values at the corners (`foundations.md`, A step at the corners of its inputs' ranges): the
  least is at (x_lo, D_lo) for x_lo < 0 and at (x_lo, D_hi) otherwise, and the greatest at (x_hi, D_lo) for
  x_hi > 0 and at (x_hi, D_hi) otherwise. x and D are taken as independent; every pair an implementation forms
  lies in the box of the two ranges, so the hull holds it.
- Lemma 1 widens that interval for the quotient's rounding in C (made, or left out), and Lemma 3 gives the final
  rounding to O and the tolerance from the reference.

The chain with both roundings in C left out is the exact value, so the range holds the reference. A box that may
hold a non-finite value has no bound; a stored non-finite x gives the reference's special value.

**The normal answer.** fl_O(fl_C(x / fl_C(|x| + 1))), each rounding to nearest even.

## `formula`

`softsign_algorithm(formula=True)` is PyTorch's composite as written, three tensor operations, each with its
output in the tensor's format:

    D = fl(|x| + 1),    y = fl(x / D),

as the chain of this library's operations `add` and `divide`, its range measured from the reference and not
joined with it. In float32 and float64 its steps are the default model's. For float16 and bfloat16 inputs each
tensor operation rounds its output to the tensor's format, so D is rounded there before the division: that is
`formula`'s 16-bit rule (each tensor operation in float32, rounded to the format), where the default computes in
float32 and rounds once. D is
bounded at the ends of |x|'s range and the quotient at the corners of x's and D's ranges, D >= 1
(`foundations.md`, A step at the corners of its inputs' ranges). At x = +-inf the chain is inf / inf, NaN, and
`may_be()` names NaN.

## The backward

For a zero, infinite, or NaN g, `foundations.md`, The g cases of a function's gradient, gives the
reference and the normal answer, except where this section states a selection that sets the reference or PyTorch's
choice at a point where the derivative does not exist; the normal-answer sentences below are for a finite g.

With the output gradient g,

    grad_x = g D,    D = 1 / (1 + |x|)**2.

softsign is differentiable at 0: both one-sided derivatives are 1.

**The reference.** For finite g and x, g D is the quotient of g and the exact (1 + |x|)**2, a rational number,
rounded exactly, ties included, as `divide` rounds a quotient (`divide.md`, The reference output). D(0) = 1, so
the gradient at a zero x is g. An infinite g at a finite x gives an infinity of g's sign; PyTorch's composite gives
NaN there (two infinities of opposite sign, and NaN times sgn(0) at x = 0), held by `formula` only.

**Special values.** At x = +-inf PyTorch's backward of its composite is NaN by IEEE rules (inf / inf), and the
reference follows it. NaN gives NaN.

**The default model.** The derivative is rational, so no library value stands for it: the model is a chain that
keeps the value,

    S = fl(|x| + 1),    q = fl(g / S),    grad_x = fl(q / S),

each rounding in C, to nearest with either tie, made or left out, then the rounding to O. No step subtracts, and
each of the three roundings is of relative size 2**-p_C (a q below C's smallest normal number takes Lemma 1's
subnormal unit). With every rounding in C left out the chain is the exact value, so its range holds the
reference.

- S lies in [1 + a_lo, 1 + a_hi] widened by Lemma 1, each end at its own binade, and is at least 1, as in the
  forward.
- g / S over the box of g and S's range is taken at its corners, and Lemma 1 widens it; q / S over the box of
  q's and S's ranges likewise (`foundations.md`, A step at the corners of its inputs' ranges). The two uses of S
  are taken as independent; every pair an implementation forms lies in the box.
- Lemma 3 gives the final rounding to O and the tolerance from the reference.

A box that may hold a non-finite value has no bound; a stored non-finite x gives the reference's special value, as
in the forward. The normal answer is the chain with each rounding to nearest even.

**`formula`** is PyTorch's backward of its composite, the sum of the quotient's two partial gradients, each a
tensor operation with its output in the tensor's format (in float16 and bfloat16 each computed in float32 and
rounded to the format, `formula`'s 16-bit rule):

    D = fl(|x| + 1),    grad_x = fl(fl(g / D) + sgn(x) fl(-g fl(fl(x / D) / D))),

as the chain of this library's operations `divide`, `multiply`, and `add`, measured from the reference and not joined
with it. The two terms are of size g / |x| and their sum is of size g / x**2, so they cancel as |x| grows, and where
fl(|x| + 1) = |x| the sum is 0 or a unit of g / |x| of either sign, as the two rounded terms fall. There the default
reports PyTorch as off and this method holds it.