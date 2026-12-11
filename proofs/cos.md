# cos: proof

`exactref.cos(x)` is the elementwise cosine. This file proves that its
reference output is the exact cos(x) rounded once, and that `tolerance()`
bounds every implementation of its model, for real, integer, bool, and
complex inputs. It follows `sin.md`; the differences are stated.

## The reference output

**The value.** Lemma Z encloses cos x, as sin's. cos(0) = 1 exactly; for a
dyadic x != 0, cos x is transcendental (Lindemann and Weierstrass), never a
dyadic and never 0.

**Special values.** cos(+-0) = 1; cos(+-inf) and cos(NaN) are NaN.

## The model, uncertain inputs, and the normal answer

As sin's, with cos's range over a box from `cos_sin_range`.

## The backward

    grad_x = g (-sin x).

The reference is g times sin's enclosure, negated, rounded once; the model
is PyTorch's formula, grad * -sin(x): sin as its forward's model gives it,
its negation exact, then the product by `multiply`, as sin's (`sin.md`, The
backward).

## Complex inputs

**The two parts.**

    cos(x + i y) = cos x cosh y - i sin x sinh y,

enclosed as sin's. cos(0) = 1 + i 0 exactly with the zero's sign below. On
the real axis the real part is cos x and the imaginary part a zero of the
sign of -(sin x times y) (of the product of the zeros' signs, negated, at
x = +-0); on the imaginary axis the real part is cosh y and the imaginary
part a zero of the sign of -(x times sinh y).

**Special values.** glibc's ccos is ccosh(i z), at (-y, x)
(`s_ccosh_template.c`); with a' = -y:

| x | y | cos z |
|---|---|---|
| inf or NaN | +-0 | NaN + i 0 |
| inf or NaN | finite != 0 | NaN + i NaN |
| finite != 0 | +-inf | inf of cos x's sign, + i inf of the sign of sin x times a' |
| +-0 | +-inf | inf + i a zero of the sign of x times a' |
| inf or NaN | +-inf | inf + i NaN |
| +-0 | NaN | NaN + i x (a zero of x's sign) |
| anything else | NaN | NaN + i NaN |

**The standard model** is glibc's ccosh at (-y, x): with H = -y, the parts
for |H| <= t are fl(cosh(H) cos x) and fl(sinh(H) sin x); past t the sine
is negated where H < 0 and the parts scaled as sin's (`sin.md`). The normal
answer follows the source.

**`products`** takes (fl(cosh(y) cos x), fl(sinh(-y) sin x)) everywhere,
as sin's.

**The backward** of a complex x is grad * conj(-sin(z)), on sin's forward as
its model gives it.
