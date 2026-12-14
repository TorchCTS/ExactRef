# sin: proof

`exactref.sin(x)` is the elementwise sine. This file proves that its
reference output is the exact sin(x) rounded once, and that `tolerance()`
bounds every implementation of its model, for real, integer, bool, and
complex inputs. `cos.md` states cos's differences.

Every statement below is about one element, whose input is written x. The
compute format is C and the output format is O. `ulps` is c, in units of C's
last place (`foundations.md`, Elementwise library functions), default 1.

## The reference output

**The value.** For a finite dyadic x != 0, Lemma Z (`foundations.md`)
encloses sin x at any precision, the argument reduced by Lemma M's pi to
the precision x's size needs (any float64, 1.8e308 included). sin x is
transcendental for an algebraic x != 0 (Lindemann and Weierstrass), so it
is never a dyadic and never 0: the kernel finds its sign from the enclosure,
refined from 64 bits, and rounds it once from one unit interval
(`foundations.md`, Transcendental values).

**Special values.** sin(+-0) = +-0; sin(+-inf) and sin(NaN) are NaN.

**Integer and bool inputs.** As exp's: float32 unless `dtype` says
otherwise, and the reference is the sine of the integer itself.

## The model, uncertain inputs, and the normal answer

The model is one library function, sin within c ulps of its exact value in C,
then the rounding to O: the sections of `foundations.md`, Elementwise library
functions (The model and The normal answer), hold for it as written, with Lemma
Z's enclosure in Lemma X's place. sin takes both signs, so no library value is
clipped at zero; a library value within c ulps of a value next to 1 may pass 1
and is kept.

**Uncertain inputs.** An earlier result's box [x - r, x + r] (an integer
input's box first widened by its conversion) maps to sin's range over it:
`cos_sin_range` (Lemma Z over an interval) takes the hull of the ends'
enclosures and +-1 where a multiple of pi / 2 inside makes an extreme, and
the whole [-1, 1] for a box wider than 7. Lemma 1 widens that by c ulps. A
stored value that may be an infinity or NaN may give NaN.

## The backward

    grad_x = g cos x.

**The reference.** g cos x rounded once, from |g| times cos's enclosure
(`cos.md`); an exact g = 0 gives a zero of the product's sign. Integer
inputs have no gradient.

**Special values.** PyTorch's formula, grad * cos(x), by IEEE rules on exact
values: NaN at an infinite or NaN x.

**The model** is that formula as written: cos as its forward's model gives
it (a library function within c ulps in C, rounded to the dtype), then the
product by `multiply`, on that result as an earlier result (`multiply.md`;
`foundations.md`, Results as inputs), its range measured from this
gradient's reference (Lemma 3), which it holds (`foundations.md`, A chain's
range holds the reference). The derivative is one library function, so the
formula keeps the value: no other default model is needed.

## Complex inputs

`foundations.md`, Elementwise library functions, Complex inputs, states what
the complex functions share.

**The two parts.**

    sin(x + i y) = sin x cosh y + i cos x sinh y.

For x != 0 and y != 0 each part is a product of transcendental factors,
enclosed from Lemma Z's cos and sin of x and from cosh |y| = (E + 1 / E) / 2
and sinh |y| = (A + A / (A + 1)) / 2 with E = exp(|y|) and A = exp(|y|) - 1
(Lemmas X and J; the second keeps sinh's value next to zero), each enclosure
strict, the product's sign y's for sinh. Each part's sign is found from the
enclosures, refined until they exclude 0. On the real axis (y = +-0) the
real part is sin x and the imaginary part a zero of the sign of y times
cos x; on the imaginary axis (x = +-0) the real part is a zero of x's sign
and the imaginary part sinh y. For |y| >= 2**21, cosh and sinh are past
2**LIMIT, and each part is a point beyond every format with its sign
(`foundations.md`, Elementwise library functions, Far outside the format).

**Special values.** C's Annex G (csin z = -i csinh(i z)) with glibc's
choices for the signs it leaves open (`s_csin_template.c`):

| x | y | sin z |
|---|---|---|
| inf or NaN | +-0 | NaN +- i 0 |
| inf or NaN | finite != 0 | NaN + i NaN |
| +-0 | +-inf | +-0 +- i inf (y's sign) |
| finite != 0 | +-inf | inf of sin x's sign, + i inf of the sign of cos x times y |
| inf or NaN | +-inf | NaN + i inf |
| +-0 | NaN | +-0 + i NaN |
| anything else | NaN | NaN + i NaN |

**The standard model** is glibc's csin (`s_csin_template.c`), PyTorch's
Linux CPU kernel: with t = (int) (emax fl(ln 2)) (88 for float32, 709 for
float64), and sin and cos of x by the library (glibc's sincos of |x|, the
sine negated for x < 0), or x and 1 where |x| is at most C's smallest
normal value, the parts for |y| <= t are fl(cosh(y) sin x) and
fl(sinh(y) cos x), cosh and sinh library values. For |y| > t, cos x is
negated where y < 0, both factors are multiplied by fl(fl(exp(t)) / 2),
|y| less t is rounded, and while that passes t the factors are multiplied
by fl(exp(t)) once more and t taken off again; past t a third time each
part is the largest finite value times its factor, else fl(exp(rest))
times it. A box that reaches both sides of a threshold takes the hull of
each case's parts, and a factor that may pass the format gives an infinity
or no bound, as cexp's (`exp.md`, Complex inputs). The normal answer
follows the source with every step correctly rounded.

**`products`** is the macOS CPU's (libc++), CUDA's (thrust), and MPS's
kernel: (fl(cosh(y) sin x), fl(sinh(y) cos x)) everywhere, with no scaling,
so past about |y| = 89 in float32 cosh and sinh are infinities and the parts
infinities of their factors' signs (or no bound where the other factor may
be 0). Its special values are the reference's.

**The backward** of a complex x is grad * conj(cos(z)) (PyTorch's
formula), each part the exact value rounded once; its model is that
formula on cos's forward as glibc's sequence gives it (or `products`'),
then c10's complex product, as exp's (`exp.md`, Complex inputs, The
backward).
