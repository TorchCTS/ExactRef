# polygamma: proof

`exactref.polygamma(n, x)` is the elementwise polygamma function psi_n(x),
the n-th derivative of digamma, for an int n >= 0 (`torch.polygamma`). This
file proves that its reference output is the exact value rounded once, and
that `tolerance()` bounds every implementation of its model, for real,
integer, and bool inputs. It follows `log_gamma.md`; the differences are
stated. `polygamma(0, x)` is `digamma(x)` (`digamma.md`).

## The order

n is a Python int (an `operator.index`), at least 0 and at most 99,999: the
C takes psi_n as a function code with the order in it, up to 100,000, and
the gradient of order n reads order n + 1. Another n raises `ValueError`,
and a value that is not an int `TypeError`.

## The reference output

**The value.** For n >= 1 and a finite dyadic x that is not a pole, Lemma H
(`foundations.md`) encloses psi_n(x): for x > 0,
(-1)**(n+1) n! zeta(n + 1, x) by the shift's exact rational sum and the
asymptotic series (Euler and Maclaurin's), every term rational, with its
enveloping remainder; for x < 0 the reflection
psi_n(x) = (-1)**n psi_n(1 - x) - pi**(n+1) P_n(cot(pi f)), P_n the
polynomial with integer coefficients that gives cot's n-th derivative. For
an even n at a half-integer x it is psi_n(1 - x) (cot's even derivatives
vanish there; Lemma H, 4), and for n >= 16 below 0 it is the partial
fractions (-1)**(n+1) n! sum over k of 1 / (x + k)**(n+1), the terms with
|x + k| up to T = 2**max(1, ceil((p + 8) / n)) summed and the rest bounded
on each side by T**-(n+1) + T**-n / n (Lemma H, 5), a few terms for large n;
where T would pass 2**10, at high precision for small n, the shift up from
x itself where that is cheaper than the reflection's polynomial (Lemma H,
1). For -1 < x < 0 otherwise it is the shift up from x itself too, whose
first step is psi_n(x) = psi_n(1 + x) + (-1)**(n+1) n! / x**(n+1): at
x = -2**-k that term is an exact dyadic that dwarfs the rest (n! 2**(k (n+1))
beside about n!), a point of the rounding grid that the shift keeps as an
end of the enclosure, where the reflection's cot(pi f) would lose it and
raise at the cap. Every enclosure is strict.

**Its sign.** For x > 0, psi_n has the sign (-1)**(n+1) and no root. For
x < 0, an even n gives a function that rises from -inf to +inf between two
poles (one root each), and an odd n one that is positive (its terms
n! / (x + k)**(n+1) are; the reflection's form shows it). The sign is found
from the signed enclosure, as log_gamma's is.

**Rounding it once.** As log_gamma's. The value is never a zero: for x > 0
its sign is fixed, and a root below 0 is not known to be dyadic (an input
that were one would raise at the cap).

**Special values.** The limit where it exists, NaN where it does not, with
a zero's sign naming the side at 0:

| x | psi_n(x), n >= 1 |
|---|---|
| +0 | (-1)**(n+1) inf: +inf for odd n, -inf for even n |
| -0 | +inf: the limit from below of (-1)**(n+1) n! / x**(n+1) |
| a negative integer | +inf for odd n (both sides go to +inf); NaN for even n (opposite infinities) |
| +inf | 0 with the sign of (-1)**(n+1) |
| -inf | NaN (no limit) |
| NaN | NaN |

PyTorch differs and is reported as off there: -inf for even n at every pole
(its zeta's +inf times the sign), a finite trigamma at the negative
integers, NaN at +inf for n >= 2, and +-inf at -inf for n >= 2.

**Far from 0.** psi_n(x) is about (n - 1)! / x**n for large x: below every
format's smallest step for large n and x, it is enclosed at its own
magnitude (dyadic exponents are unbounded in practice) and rounded as
itself.

**Integer and bool inputs.** As exp's.

## The model, uncertain inputs, and the normal answer

As log_gamma's: psi_n within c ulps in C, then the rounding to O. An
earlier result's box [a, b] that holds a pole, or a stored value that may
be an infinity, has no bound. Between poles:

- for even n, psi_n rises (its derivative psi_(n+1), of odd order, is a sum
  of positive terms n'! / (x + k)**(n'+1) with n' + 1 even), and the box
  maps to [psi_n(a), psi_n(b)];
- for odd n, psi_n is convex (its second derivative psi_(n+2) is positive
  for the same reason), so its derivative rises: where psi_(n+1) has one
  sign at both ends the box maps to the ends in that order, and where it
  goes from negative to positive the box holds the one minimum, bounded by
  the ends' tangents and the larger end, as log_gamma's (`log_gamma.md`,
  Uncertain inputs).

## The backward

    grad_x = g psi_(n+1)(x),

the next order's forward: its reference is g times Lemma H's enclosure at
n + 1, rounded once, and its special values are PyTorch's formula,
grad * polygamma(n + 1, x), by IEEE rules on exact values with psi_(n+1)'s
special values above. The model is that formula as written: psi_(n+1) as
its forward's model gives it, then the product by `multiply`, its range
measured from this gradient's reference (`log_gamma.md`, The backward).
`polygamma.backward(n, x, grad)` takes the order first, as the forward
does. Integer inputs have no gradient.
