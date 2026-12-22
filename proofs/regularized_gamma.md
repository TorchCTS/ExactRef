# regularized_gamma_p and regularized_gamma_q: proof

`exactref.regularized_gamma_p(a, x)` and `regularized_gamma_q(a, x)` are the
elementwise regularized incomplete gamma functions P(a, x) and
Q(a, x) = 1 - P(a, x) (`torch.igamma` and `torch.igammac`), with
broadcasting. This file proves that their reference outputs are the exact
values rounded once, and that `tolerance()` bounds every implementation of
their model, for real, integer, and bool inputs.

Every statement below is about one element, whose inputs are written a and
x. The compute format is C and the output format is O. `ulps` is c, in units
of C's last place (`foundations.md`, Elementwise library functions), default 1.

## The reference output

**The domain.** P(a, x) = x**a e**(-x) sum over k of x**k / Gamma(a + k + 1)
is real for every real a when x > 0, and for an integer a when x < 0
(x**-a P is entire in both). PyTorch and SciPy give NaN for a < 0 and for
x < 0; those outputs are reported as off where the value is real.

**The value.** For finite a and x off the special cases below, Lemma I
(`foundations.md`) encloses P or Q strictly: Q by Legendre's continued fraction
and the upward recurrence for x >= max(49, a + 1), P by its series elsewhere,
the other as 1 minus it, and where either would cost more than Temme's
expansion or pass the work cap (large a with x near or above a), the smaller of
them by Temme's expansion (below); for a negative non-integer a with x < 49,
the head and tail of the series after the far bounds; for x < 0 and an integer
a >= 1, the positive series of the integral form after its far bounds, or for t
= -x >= 2 a the finite form Q(a, -t) = e**t e_(a-1)(-t) below. Q by the
fraction, P by the series, Temme's expansion, the finite form, and P's
derivative are decided far from their logarithm where it lies beyond +-IG_FAR
(Lemma I, 5), so no exponential of a huge argument is formed. A value beyond
2**LIMIT or below 2**-LIMIT in magnitude is stored with its out-of-range mark
(`foundations.md`, The exact output), and rounds by its sign and the rounding
direction alone. Every other value is rounded once from strict enclosures, as
erf's is (`erf.md`, Rounding it once): no appeal to transcendence, and an
element left undecided at the precision cap raises `ReferenceUnavailableError`.
Q(2, -1) = 0 (Q(2, x) = e**(-x) (1 + x)), so P(2, -1) = 1: it is returned as
such (below, Special values). For an integer a >= 1 it is the one exact value
off the special cases: Q(a, x) = e**(-x) e_(a-1)(x) with e_n(x) = sum over k <=
n of x**k / k!, and at a dyadic x != 0, e**(-x) is transcendental (Lindemann),
so Q is not a dyadic unless e_(a-1)(x) = 0; e_0 = 1, e_1 has the one root -1,
and e_n for n >= 2 is irreducible over the rationals (Schur), so it has no
rational root. For a non-integer a no such statement is proved; an exact value
there is never misrounded, as the enclosures are strict, but would raise at the
precision cap.

**Its sign.** For a > 0 and x > 0, 0 < P, Q < 1. Elsewhere the kernel finds
the sign from the signed enclosure, refined from 64 bits until it excludes
0.

**The work cap.** Each element may take at most 2**22 series terms, head
terms, fraction terms, and recurrence steps together, and no finite
element reaches it (Lemma I). For a > 0 and x > 0, from a = 2**16, P's
series and Q's recurrence are weighed before any work against Temme's
expansion (below), and the cheaper one takes the element: Temme's expansion
takes large a with x near a (P's series costs about sqrt(2 a p log 2)
terms there), Q's whole side x >= a + 1 (its recurrence costs about a steps
whatever x is) except where the far bound of DLMF 8.10.1, tested first, has
already put Q below 2**-LIMIT, and every element whose series or recurrence
would pass the cap. Both enclose the value strictly, so the
choice changes the cost and not the result. For a < 0 with x >= 49,
Legendre's fraction converges in few terms however large |a| is; with
x < 49, and for x < 0, the elements that would pass the cap lie beyond
2**LIMIT by the far bounds, and for x < 0 with t = -x <= (a + 1) / 2
Kummer's alternating series takes about p terms in place of more than 2 t,
and with t >= 2 a the finite form takes a terms (Lemma I, 3 and 4).

**Special values.** The limit where it exists, NaN where it does not
(Q = 1 - P at each):

| a | x | P |
|---|---|---|
| an integer <= 0 | any, infinities included | 1 |
| finite | +inf | 1 |
| > 0 | +-0 | +0 |
| a negative non-integer | +-0 | an infinity of 1 / Gamma(a + 1)'s sign |
| an integer >= 1 | -inf | (-1)**a inf |
| 2 | -1 | 1 exactly (Q(2, -1) = 0) |
| a non-integer | x < 0 | NaN (no real value) |
| +inf | finite x >= 0 | +0 |
| +inf | +inf, or x < 0 | NaN |
| -inf | any | NaN |
| NaN, or x NaN | | NaN |

Q's zeros are +0 (1 - 1).

**Integer and bool inputs.** As divide's: the operands are promoted
together, integer and bool ones give float32 unless `dtype` says otherwise,
and the reference is the function of the integers themselves.

## Temme's expansion

For a > 0 and x > 0, write lambda = x / a, mu = lambda - 1 > -1,
f = mu - log(1 + mu) >= 0, eta = sign(mu) sqrt(2 f) (so
eta**2 / 2 = lambda - 1 - log(lambda)), z = |eta| sqrt(a / 2),
erfcx(t) = e**(t t) erfc(t), and Gamma*(a) = Gamma(a) e**a a**(1/2 - a) /
sqrt(2 pi). Temme's uniform expansion (Temme, "The asymptotic expansion of
the incomplete gamma functions", SIAM J. Math. Anal. 10, 1979; DLMF 8.12.4
and 8.12.7; G. Nemes and A. B. Olde Daalhuis, "Asymptotic expansions for the
incomplete gamma function in the transition regions", Math. Comp. 88, 2019,
arXiv 1803.07841, equations (2.6) and (2.8)) is

    Q(a, x) ~ (1/2) erfc(eta sqrt(a / 2)) + e**(-a eta**2 / 2) / sqrt(2 pi a) sum over k of c_k(eta) a**-k.

Nemes and Olde Daalhuis give the coefficients' recurrence (their (2.8)) and
recurrences for their Taylor coefficients (their Appendix B, (B.3)), and
state the error only as O(a**-N); Temme (1979, Theorem 2 and Table 2)
writes the remainder as an integral and bounds it with constants found
numerically. The bound used here is proved below from Temme's form of the
remainder, with a maximum-modulus bound on the last coefficient in place of
the numerical constants. V denotes the smaller side: Q for x >= a, P for
x < a. The theorem: for every N >= 1, with g_N(a) = sum over k <= N of
gamma_k a**-k and S_N = sum over k < N of c_k(eta) a**-k,

    Gamma*(a) g_N(a) V = e**(-z**2) (erfcx(z) / 2 +- (S_N + theta B_N a**-N) / sqrt(2 pi a)),   |theta| <= 1,

with + for V = Q and - for V = P, and the constants B_N of step 2.

1. **The coefficients.** c_0 = 1 / mu - 1 / eta, and for k >= 1
   c_k = gamma_k / mu + (1 / eta) dc_(k-1) / d eta (DLMF 8.12.9 and
   8.12.10; Nemes and Olde Daalhuis, (2.8)). From eta d eta = mu / (1 + mu) d mu,
   (1 / eta) d / d eta = ((1 + mu) / mu) d / d mu, so by induction
   c_k = U_k(mu) - (-1)**k (2k - 1)!! / eta**(2k + 1) with
   U_k = sum over m = 1 .. 2k + 1 of u_(k,m) mu**-m: u_(0,1) = 1,
   u_(k,1) = gamma_k, and u_(k,m) = -(m - 1) u_(k-1,m-1) -
   (m - 2) u_(k-1,m-2) ((-1)!! = 1, and (1 / eta) d / d eta takes
   eta**-(2k - 1) to -(2k - 1) eta**-(2k + 1)). The gamma_k are fixed by
   asking that c_k have no pole at mu = 0. With
   h(mu) = 2 f / mu**2 = sum over i >= 0 of 2 (-1)**i mu**i / (i + 2)
   (|mu| < 1), 1 / eta = h**(-1/2) / mu, so c_0 = (1 - g) / mu with
   g = h**(-1/2) = sum g_m mu**m: g_0 = 1 and, from h g' = -(1/2) h' g,
   g_m = -(1/m) sum over i = 1 .. m of (-1)**i (2m - i) / (i + 2) g_(m-i).
   So c_0 = sum over j of e_(j,0) mu**j, e_(j,0) = -g_(j+1). If
   c_(k-1) = sum e_(j,k-1) mu**j, then ((1 + mu) / mu) c_(k-1)' is
   e_(1,k-1) / mu plus the series of coefficients
   (j + 1) e_(j+1,k-1) + (j + 2) e_(j+2,k-1); so gamma_k = -e_(1,k-1)
   removes the pole, and e_(j,k) = (j + 1) e_(j+1,k-1) + (j + 2) e_(j+2,k-1)
   (Nemes and Olde Daalhuis's (B.3)). These gamma_k are the coefficients of
   1 / Gamma*(a)'s asymptotic series (gamma_1 = -1/12, gamma_2 = 1/288), so
   Gamma*(a) g_N(a) is near 1, but nothing below rests on that.
2. **The bound on c_k.** On the circle |w| = 1/2,
   |h(w) - 1| <= (2 / 3)(1/2) + sum over i >= 2 of (2 / 4)(1/2)**i = 7/12,
   so h has an analytic square root on the closed disk |w| <= 1/2,
   eta(w) = w sqrt(h(w)) is analytic there and vanishes only at 0, and
   |eta(w)|**2 >= (1/4)(5/12) = 5/48 on the circle. c_k is analytic in the
   punctured disk (step 1's form) and at 0 (step 1's series), so by the
   maximum modulus principle, for real |mu| <= 1/2,

       |c_k(mu)| <= B_k = sum over m of |u_(k,m)| 2**m + (2k - 1)!! (48/5)**(k + 1/2).

   For real |mu| >= 1/2 the same B_k bounds each part directly:
   |mu|**-m <= 2**m, and eta**2 = 2 f rises with |mu| on each side of 0, to
   at least 2 (1/2 - log(3/2)) > 0.18 > 5/48. So |c_k| <= B_k on the whole
   real line, and Cauchy's estimate on the circle gives |e_(j,k)| <= B_k 2**j.
3. **The remainder.** dQ / dx = -x**(a - 1) e**(-x) / Gamma(a) (DLMF
   8.8.13), and with x = a lambda, x**(a - 1) e**(-x) = a**(a - 1) e**(-a)
   e**(-a eta**2 / 2) / lambda and d lambda / d eta = lambda eta / mu, so
   dQ / d eta = -sqrt(a / (2 pi)) (eta / mu) e**(-a eta**2 / 2) / Gamma*(a).
   R = Q - (1/2) erfc(eta sqrt(a / 2)) tends to 0 as eta goes to +inf
   (x to +inf) and to -inf (x to 0). With
   T = e**(-a eta**2 / 2) S_N / sqrt(2 pi a) and step 1's
   c_k' = eta (c_(k+1) - gamma_(k+1) / mu),
   S_N' - a eta S_N = eta c_N a**(1 - N) - a eta c_0 - (eta / mu) sum over
   j = 1 .. N of gamma_j a**(1 - j), and a eta c_0 = a (eta / mu - 1), so

       T' - R' = e**(-a eta**2 / 2) a**-N (a eta c_N + (eta / mu) H) / sqrt(2 pi a),   H = a**(N + 1) (1 / Gamma*(a) - g_N(a)).

   T also tends to 0 at both ends (c_k is bounded, step 2). Integrated over
   (eta, +inf) for x >= a, and over (-inf, eta) for x < a, the term with H
   is (1 - Gamma*(a) g_N(a)) times Q, or times P, as the integral of
   e**(-a u**2 / 2) u / mu over (eta, +inf) is Gamma*(a) sqrt(2 pi / a) Q
   (dQ / d eta above), and over (-inf, eta) it is Gamma*(a)
   sqrt(2 pi / a) P. In the other term u keeps its sign over the range, so
   a times the integral of |u c_N(u)| e**(-a u**2 / 2) is at most
   B_N e**(-a eta**2 / 2). With Q = (1/2) erfc(z) + R for x >= a, and
   P = 1 - Q = (1/2) erfc(z) - R for x < a (erfc(-t) = 2 - erfc(t)),
   collecting the V terms gives the theorem.
4. **The terms.** N is the least N >= 1 whose estimate of log2(B_N a**-N)
   from above, the sum over i <= N of bits(2i - 1) plus (27/8)(N + 1) + 4
   - N top(a) (log2(48/5) < 27/8), is at most -(p + 16), up to 1024 terms
   (`temme_terms`); the remainder taken is the computed B_N a**-N whatever N
   is, so the choice moves only the width. 1024 terms reach 8800 bits at
   a = 2**22 and the precision cap (16384 bits) from a = 2**30; an element
   whose rounding needs more bits than that raises, as at the precision
   cap.
5. **The enclosures** (`temme_small`), in dyadic intervals rounded outward.
   mu = (x - a) / a, and f = mu - log(1 + mu) from Lemma Y's logarithm at
   top(a) - top(x - a) more bits (f is about mu**2 / 2; f >= 0 trims its
   lower end); z**2 = a f and z = sqrt(z**2). The u_(k,m), the gamma_k, the
   e_(j,k), and B_k (its two parts rounded up) by step 1's recurrences, the
   gamma_k from the e_(j,k) at 2 N bits(M) + 32 more bits than the sum's.
   c_k(mu) by its Taylor series where |mu| < 2**-11 (and at mu = 0, where it
   is e_(0,k)): J terms with rho = 2**(2 - L) > 2 |mu|,
   L = top(a) - top(x - a), plus the tail, at most 2 B_k rho**J by step 2's
   Cauchy bound; elsewhere by step 1's closed form, at as many more bits as
   its terms, below B_k 2**((2k + 1)(top(1 / |mu|) + 1)) at weight a**-k,
   need. erfcx(z) by the special functions' enclosure (`special_ends`,
   `erfcx.md`) at one point zm, z's lower end rounded down to
   (p + 24) / 2 + top(z) + 8 bits for z < 2**24 and p + 40 bits beyond:
   erfcx(z) = (2 / sqrt(pi)) times the integral over t > 0 of
   e**(-t**2 - 2 z t), so on z >= 0 each (-1)**n erfcx^(n) is positive and
   falls, |erfcx'| <= M1 = min(2, 1 / z**2) / sqrt(pi), and
   0 < erfcx'' <= 2 M2, M2 = min(1, 1 / (sqrt(pi) z**3)) (e**(-t**2) <= 1 in
   the integrals). With d = z - zm in [d_lo, d_hi], erfcx lies above its
   tangent at zm and falls, so erfcx(z) lies in
   [E_m.lo + max(D1.lo, -M1(zm)) d_hi, E_m.hi], and where D1.hi < 0 below
   E_m.hi + D1.hi d_lo + M2(zm) d_hi**2 (Taylor's theorem), with E_m the
   enclosure at zm and D1 = 2 zm erfcx(zm) - 2 / sqrt(pi) from it.
   Gamma*(a) from `lgamma_star_bounds` (Lemma G) and Lemma X, sqrt(2 pi a)
   from Lemma M, the factor m = (erfcx(z) / 2 +- (S_N + [-1, 1] B_N a**-N)
   / sqrt(2 pi a)) / (Gamma*(a) g_N(a)) (an enclosure of Gamma*(a) g_N(a)
   that is not positive gives V in (0, 1), refined), and V = e**(-z**2) m
   with Lemma I, 5's test on -z**2 + log m: V below 2**-LIMIT is decided
   far without forming e**(-z**2). The other function is 1 - V (within
   2**-LIMIT of 1, below, where V is far). The enclosure is strict:
   erfcx(zm)'s is (for z > 0), and at z = 0, where erfcx is 1 exactly,
   1 / sqrt(2 pi a)'s is; the rest adds closed bounds to a strict sum and
   multiplies by strict positive factors. It narrows as p grows (N rises
   with p), so the refinement ends as Lemma I's does.

## The model, uncertain inputs, and the normal answer

The model is one library function of the pair, P (or Q) within c ulps of its
exact value in C, then the rounding to O: the sections of `foundations.md`,
Elementwise library functions (The model and The normal answer), hold for it as
written, with Lemma I's enclosure in Lemma X's place, and each operand's
readings (an integer operand converted to the promoted format F first or not,
`foundations.md`, Integers read in a floating-point format, with flush a
subnormal one read as zero) taken in every combination. The functions take both
signs in the extended domain, so no library value is clipped at zero.

**Uncertain inputs.** Earlier results' boxes [a] and [x] (an integer operand's
box first widened by its conversion) are bounded where both lie in a > 0, x >
0. There P rises in x (its derivative x**(a - 1) e**(-x) / Gamma(a) is
positive) and falls in a (a Gamma(a + d) variable is a Gamma(a) variable plus
an independent Gamma(d) one, so it is stochastically larger), so P over the
boxes lies in [P(a_hi, x_lo), P(a_lo, x_hi)] and Q in [Q(a_lo, x_hi), Q(a_hi,
x_lo)], each end enclosed and widened by c ulps at its own binade, as
`pow.md`'s Uncertain inputs widens its hull. Elsewhere, and where a stored
value may not be finite, there is no bound.

## The backward

The gradient is in x only, as PyTorch's (none in a):

    grad_x = g D,    D = x**(a - 1) e**(-x) / Gamma(a)

for P, with Gamma(a)'s sign (and (-1)**(a - 1)'s for x < 0 and an integer
a), and -g D for Q. x must have the output's shape: PyTorch sums the
gradient over x's broadcast copies, a sum of transcendental terms this
operation does not take.

**The reference.** g D rounded once from |g| times Lemma I's enclosure of
|D| (`igamma_derivative_bounds`), at any magnitude. Integer inputs have no
gradient.

**Special values.** The derivative where it exists; where it does not,
PyTorch's formula grad * exp((a - 1) log(x) - x - lgamma(a)) by IEEE rules,
with Gamma's sign: D = 0 at an integer a <= 0 (P is 1 throughout), at
x = +inf (of Gamma(a)'s sign) and at a = +inf; at x = 0, D = 1 for a = 1,
0 for a > 1, and an infinity of Gamma(a)'s sign for a < 1; at x = -inf an
infinity of (-1)**(a - 1)'s sign for an integer a >= 1; NaN off the domain.
g D then follows IEEE rules on exact values.

**The default model** is fl(g D) with D one library function within c ulps
in C and no exponent limit, joined with the reference (`foundations.md`, A
chain's range holds the reference), as erf's (`erf.md`, The default model):
D's range below is widened by the c ulps at each end's own binade and
narrowed to the values of C's precision (`foundations.md`, A library value
over a positive range).
At a point in a > 0, x > 0, and over earlier results' boxes
[a0, a1] x [x0, x1] there, D's range is exp of an enclosure of the range of
L = (a - 1) log x - x - log Gamma(a); elsewhere boxes have no bound. At a
point the enclosure is L's terms' enclosures joined, each rounded outward.
Over a box L is enclosed twice, and each end is the tighter of the two
(both hold every value of L over the box, so their intersection does):

- Term by term: the product's interval, x's, and log Gamma's over [a]
  (convex for a > 0: its largest value at an end, its least at an end or,
  where psi changes sign inside, above each end's tangent), each rounded
  outward. This loses L's dependency on a and x: off the line x = a - 1,
  where D peaks in x, its upper end may lie far above L's (it puts D below
  7.7e-23 where D is 2.4e-30, at a in [1e15 - 0.25, 1e15 + 0.25] and
  x = 1e15 + 10 sqrt(1e15)).
- From L's shape, with L_x = (a - 1) / x - 1 and L_a = log x - psi(a).
  The lower end is the least of L's four corner values, each enclosed as
  at a point: L_aa = -psi_1(a) < 0, so at every fixed x L is concave in a
  and its least value over [a0, a1] is at a0 or a1, and the least value
  over the box is on a side a = a0 or a = a1. Along such a side, at a
  fixed a, L_xx = -(a - 1) / x**2 <= 0 for a >= 1, so L is concave in x,
  and L_x < 0 for a < 1, so L falls in x; either way its least value over
  [x0, x1] is at x0 or x1. A box reaching across a = 1 is no exception:
  each side is one of the two cases. The upper end is from L's partials.
  Over the box L_x >= 0 where x1 <= a0 - 1 (then x <= a - 1 at every
  point) and L_x <= 0 where x0 >= a1 - 1; L_a >= 0 where log x0 >= psi(a1)
  and L_a <= 0 where log x1 <= psi(a0), as log rises and psi rises for
  a > 0 (psi_1 > 0), each test made on the enclosures' far ends (the
  logarithm's lower end against psi's upper end, and the other way round).
  Where both keep a sign, L is monotone along every segment of the box
  parallel to an axis, so with (a*, x*) the corner they point to (a1 where
  L_a >= 0, else a0; x1 where L_x >= 0, else x0),
  L(a, x) <= L(a*, x) <= L(a*, x*): the upper end is that corner's value,
  enclosed as at a point. Elsewhere the mean-value form: L is continuously
  differentiable on a > 0, x > 0 and the box is convex, so
  L(p) - L(c) = L_a(q) (p_a - c_a) + L_x(q) (p_x - c_x) for a q on the
  segment from the box's center c to p, and L is at most L(c) plus
  (max |L_a| (a1 - a0) + max |L_x| (x1 - x0)) / 2, with L_a over the box
  in [log x0 - psi(a1), log x1 - psi(a0)] and L_x in
  [a0 - 1, a1 - 1] / [x0, x1] - 1 (a quotient of independent intervals),
  each rounded outward; the center and half-widths are exact. Near that
  line both partials are small over a narrow box, so the form's upper end
  is close to L's largest value there.

L's terms are below 2**(t + b + 1) in magnitude, t = max(0, top(a), top(x))
for the box's upper ends and b the bit length of t (a and x below
2**(t + 1), their logarithms below (t + 1) log 2 < 2**b), so at a point
(the box's corners and center included), where they cancel to D's
logarithm, the bound's precision w plus
max(0, t + b + 8 - w / 2) bits leaves that logarithm about w / 2 bits
after the point, 32 past the formats' precision (w is twice the widest
one's plus 64). The range's upper end is cut to what D reaches. For a >= 1,
D <= 1: D is the Gamma(a) density in x, which for a = 1 is e**(-x) < 1 and
for a > 1 is largest at x = a - 1, where with z = a - 1 it is
z**z e**(-z) / Gamma(z + 1). For z >= 1 / (2 pi) that is below
1 / sqrt(2 pi z) <= 1, as Gamma(z + 1) > sqrt(2 pi z) (z / e)**z for z > 0
(DLMF 5.6.1); for z < 1 / (2 pi) its logarithm is at most
z (log z - 1 + gamma) < 0, as log Gamma(1 + z) is convex and so at least its
tangent -gamma z at 0. So where [a] reaches above 1, the upper end is at
most the larger of 0 and the upper end of the same interval over the part
of [a] in a <= 1, which is bounded: there (a - 1) log x is at most
|log x0| and log Gamma(a) >= 0. Where the lower end a0 of [a] has
2 pi (a0 - 1) > 1, every a in [a] has z = a - 1 >= 1 / (2 pi), and
1 / sqrt(2 pi z) falls in z, so D < 1 / sqrt(2 pi (a0 - 1)) over the box:
the upper end of a box's interval (a point's is that close already) is cut
to -log(2 pi (a0 - 1)) / 2, from pi's and the logarithm's lower ends (so
rounded up). This keeps D's upper end within
range for every box (boxes near a = x = 1e26 put the term-by-term
interval's end past every exponent), and near D's largest value over it
(4e-14 there, 0.08 for a in [26, 74]). The product's rounding in C and the
final rounding are monotone, so each end is rounded at its own binade
(`foundations.md`, Lemma 1, One rounding at each end): over float32 boxes
a in [26, 74], x in [25, 73], D's least value is about 3.5e-15 and its
largest 0.08, and the lower end stays just below the least, where one
output step at the largest's binade would put it at -7.45e-9. The normal
answer is D rounded once at C's precision in a format of 20 exponent bits,
then g D rounded in C.

**`formula`** is PyTorch's formula as written (`derivatives.yaml`):
fl(g fl(exp(fl(fl(fl(fl(a - 1) log(x)) - x) - lgamma(a))))), negated g for
Q, each tensor operation rounded to the dtype and each library function
(log, lgamma, exp) within c ulps. It loses the value where the exponent's
terms cancel (7.79e5 ulps at a = x = 1e5 in float32), and drops Gamma's sign.
Its forward is the operation's own.
