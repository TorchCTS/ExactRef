# reciprocal: proof

`exactref.reciprocal(x)` is `exactref.divide(1, x)`, with the 1 taken by its
value, so it adds no rounding and no format of its own. `divide.md` proves
its reference output (the exact fraction 1 / x rounded once, or for a complex
x the two parts of 1 / x; the special values of a division by zero or by an
infinity), its tolerance (one rounding in the compute format for a real x;
Smith's method with a = 1 and b = 0 for a complex one), its normal answer,
and its backward (`divide.md`, reciprocal).

## Arm's reciprocal estimate

`reciprocal_estimate()` describes PyTorch's bfloat16 `reciprocal` on a Linux
ARM CPU (the wheel's NEON bfloat16 vectors, built with `__ARM_FEATURE_BF16`).
Its kernel takes each element by one of two paths: the vector path, on runs of
16 contiguous elements, and the scalar path, on the rest of a run and on
strided inputs. Which one depends on the element's position, the strides and
how the threads cut the work, so the algorithm holds an output that either
path gives.

**The scalar path** is `1 / x` in float32 rounded to bfloat16. For a bfloat16
x the float32 quotient rounded to bfloat16 equals the correctly rounded 1 / x
on every input (checked in MPFR), so this path is `reciprocal`'s own model.

**The vector path** is E(x) = bf(F(x)): F is FPRecipEstimate, the Arm
Architecture Reference Manual's reciprocal estimate (FRECPE), of x widened to
float32, and bf rounds a float32 to bfloat16 to nearest even (BFCVT). For a
finite nonzero x = 1.f 2**(e - 127) (FPCR.FZ clear), F takes the top 8
fraction bits as a = 256 + f_8 (for a subnormal x, after the pseudocode's
normalizing shift), r = ((2**19 div (2a + 1)) + 1) div 2, in [256, 512), and
returns (r / 256) 2**(126 - e), denormalized where that is below 2**-126. An
x below 2**-128 in magnitude gives an infinity (the overflow to nearest), a
zero an infinity, an infinity a zero, and a NaN a quiet NaN, each of x's sign.
With FPCR.FZ set (`flush_to_zero`), a subnormal x reads as a zero and gives an
infinity, and an x of at least 2**126 in magnitude, whose estimate would be
subnormal, gives a zero. `csrc/estimate.c` computes F with integer division;
it equals the hardware's estimate on every bfloat16 input, FZ clear and set
(`tests/fixtures/elementary/frecpe_bf16.bin` and `frecpe_bf16_fz.bin`).

**Lemma E1 (monotone).** E is non-increasing in |x| on each sign. r is
non-increasing in a; within a binade a grows with |x|, and from the top of one
binade to the bottom of the next, r goes from 256 at exponent e to 511 at
e + 1, (511 / 256) 2**(125 - e) < 2**(126 - e). The subnormal results keep the
order, the infinities sit below the smallest finite inputs and the zeros
above the largest, and bf is monotone. Over every bfloat16 input, F and E are
non-increasing in |x| (checked exhaustively).

**Lemma E2 (one step).** For every finite bfloat16 x, E(x) and the correctly
rounded 1 / x are equal or neighbours in bfloat16: equal on 24,013 of the
32,639 positive finite inputs and one step apart on 8,626, and the same for
the negatives by symmetry (checked exhaustively). So for an exact input the
smallest range holding both values holds nothing else.

**The bounds.** For an exact input the vector path's range is the point E(x),
its flags E(x)'s kind; for an earlier result in [x_lo, x_hi], PyTorch's input
is a bfloat16 value in that interval. Where it holds zero, or both signs, the
estimate may be an infinity of either sign or any finite value: there is no
bound. Otherwise let s and t be the bfloat16 values in reach nearest to zero
and furthest from it (|x_lo| or |x_hi| rounded up to bfloat16 in magnitude,
the other rounded down). By E1 the estimates of the values in reach lie
between E(t) and E(s), both attained. Where E(s) is an infinity, the largest
finite estimate in reach is E(m), m the first value from s up whose estimate
is finite (only values near the bottom of the range give infinities), and it
joins the range. A stored value that may not be finite bounds nothing. The
range is measured from `reciprocal`'s reference (`foundations.md`, Lemma 3).

**Answers.** `covers` and `may_be` hold where either path's do: the vector
path's range above, or `reciprocal`'s bounds with the compute format
bfloat16. `tolerance` and `finite_range` are those of the range holding both
(`any_of.md`): the largest distance and the lowest and highest values either
path may give. For an exact input that range holds nothing else (E2).

**The backward.** PyTorch's formula is `-grad * (result * result)` with
`result` the stored output, from either path, each product a bfloat16
operation. On the scalar path it is this library's `multiply` twice on the
scalar path's forward result, as `reciprocal.backward`'s model with the
compute format bfloat16 (`divide.md`, reciprocal), its range not widened to
hold the reference (`foundations.md`, A chain's range holds the reference:
an algorithm's paths are its own computations). On the vector path it is
this library's `multiply` twice on an operand holding E: the estimates
themselves for an exact x, or for an earlier result E at its rounded value
with a radius reaching both ends of the vector path's range; the negation is
exact and commutes with rounding to nearest. That chain's range is measured
from the backward's reference. The two gradients are not one step apart: on
the inputs where the paths differ, with the gradients 1, 0.7109375, and
1.3671875, up to 3 bfloat16 values lie strictly between them (MPFR), so a
range joining them would hold values neither path gives. `backward_covers`
and `backward_may_be` therefore hold where either path's do, as the forward's
do; `backward_tolerance` and `backward_finite_range` are the joined range's.

It has no `run()` and no normal answer: which path an element takes depends
on positions and threads.
