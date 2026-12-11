# digamma: proof

`exactref.digamma(x)` is the elementwise digamma function psi(x), the
derivative of log Gamma. This file proves that its reference output is the
exact value rounded once, and that `tolerance()` bounds every
implementation of its model, for real, integer, and bool inputs. It follows
`log_gamma.md`; the differences are stated.

## The reference output

**The value.** For a finite dyadic x that is not a pole, Lemma H
(`foundations.md`) with n = 0 encloses psi(x): for x > 0 the shift's exact
sum of 1 / (x + k), the asymptotic series log y - 1 / (2 y) - sum
B_2k / (2k y**2k) with its enveloping remainder, and log y by Lemma Y; for
x < 0 the reflection psi(1 - x) - pi cot(pi f), psi(1 - x) alone at a
half-integer, where cot is 0, and for -1 < x < 0 otherwise the shift from x
itself, whose first step is psi(x) = psi(1 + x) - 1 / x (Lemma H, 1). Every
enclosure is strict.

**Its sign.** psi has one root on x > 0 (1.4616...) and one between each
pair of negative integers. The sign is found from the signed enclosure, as
log_gamma's is. No root is known to be dyadic; an input that were one would
raise at the cap. The prototype needed at most 138 bits, for seven float64
inputs within 2**-50 of a root.

**Rounding it once.** As log_gamma's.

**Special values.**

| x | digamma(x) |
|---|---|
| +0 | -inf (the limit from above) |
| -0 | +inf (the limit from below, as PyTorch takes the zero's sign) |
| a negative integer | NaN (the sides go to opposite infinities) |
| +inf | +inf |
| -inf | NaN (no limit) |
| NaN | NaN |

**Integer and bool inputs.** As exp's.

## The model, uncertain inputs, and the normal answer

As log_gamma's: one library function within c ulps in C, then the rounding
to O. psi rises between poles (psi_1 > 0), so an earlier result's box
[a, b] that holds no pole maps to [psi(a), psi(b)], each end enclosed and
widened by c ulps (Lemma 1); a box that holds a pole, or a stored value
that may be an infinity, has no bound.

## The backward

    grad_x = g psi_1(x),

psi_1 the trigamma function, `polygamma(1, x)`.

**The reference.** g psi_1(x), rounded once from |g| times Lemma H's
enclosure with n = 1 (`polygamma.md`). Integer inputs have no gradient.

**Special values.** PyTorch's formula, grad * polygamma(1, x), by IEEE
rules on exact values, with psi_1's special values (`polygamma.md`): +inf at
+-0 and at the negative integers, +0 at +inf, NaN at -inf. So g psi_1 is an
infinity of g's sign at the poles (NaN for g = 0), a zero of g's sign at
+inf (NaN for an infinite g), and NaN at -inf.

**The model** is PyTorch's formula as written, as log_gamma's: psi_1 as
polygamma's forward model gives it, then the product by `multiply`; the
range is measured from this gradient's reference and holds it.
