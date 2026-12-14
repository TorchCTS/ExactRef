# fft, ifft, rfft, irfft, hfft, and ihfft: proofs

This file proves what `exactref.fft.fft`, `ifft`, `rfft`, `irfft`, `hfft`,
and `ihfft` claim: each part of the reference output is the exact value
correctly rounded, and
`tolerance()` bounds every implementation that satisfies the model of
Lemma N with the defaults below, and each named algorithm's bounds cover
the implementations with its plan (Algorithms). Lemmas 1, 2, 3, M, N, and Z
are in `foundations.md`.

## The definition

For a transformed axis of length n (the input trimmed, or padded with zeros
at the end, to `n`), with e(t) = exp(2 pi i t),

    fft:  y_k = s sum_{j<n} x_j e(-j k / n),    ifft: y_k = s sum_{j<n} x_j e(+j k / n),

for k < n, every other axis a batch. The scale s is 1 for fft and 1/n for
ifft with `norm="backward"` (or None), 1/sqrt(n) for both with "ortho", and
1/n for fft and 1 for ifft with "forward". A real input is the complex input
with imaginary parts 0; integers and bools are their exact values.

Write the sign sigma = -1 for fft and +1 for ifft, theta = 2 pi j k / n, and
x_j = a_j + i b_j. Then

    Re(x_j e(sigma j k / n)) = a_j cos(theta) - sigma b_j sin(theta),
    Im(x_j e(sigma j k / n)) = sigma a_j sin(theta) + b_j cos(theta),

so each output part is a sum of terms, each an input part times a
coefficient part: cos(theta), or +-sin(theta). With r = j k mod n, cos(theta)
is exactly 0 when 4r = n or 4r = 3n, and sin(theta) when 2r = 0 or 2r = n;
the signs follow from r too (cos > 0 for 4r < n or 4r > 3n, sin > 0 for
0 < 2r < n). The coefficient rule (project-scope.html, Conventions) leaves
out a term whose coefficient part is exactly 0, and the other terms follow
IEEE rules on the exact sum: NaN where a term is NaN or infinities of both
signs meet, an infinity of the sign of the infinite terms otherwise, and the
exact finite sum where no term is infinite or NaN. An exact zero is +0 (-0
only when rounding toward -inf), as for every contraction.

**The real and Hermitian forms.** With h = n//2 + 1:

- rfft is fft of a real input, and ihfft is ifft of a real input, kept for
  k < h;
- irfft and hfft take the input resized to h entries X_0 .. X_(h-1)
  (trimmed, or padded with zeros at the end; n defaults to 2 (m - 1) for an
  input of length m) and give n real outputs

      y_j = s Re(sum_{k<h} c_k X_k e(sigma j k / n)),   c_0 = 1, c_(n/2) = 1 for even n, c_k = 2 otherwise,

  with fft's sign and scale for hfft and ifft's for irfft. A real input is the
  complex input with imaginary parts 0.

Let W be the weighted input padded to n entries: W_k = c_k X_k for k < h and
W_k = 0 for h <= k < n. Then y_j = s Re(sum_{k<n} W_k e(sigma j k / n)), term
by term, so irfft and hfft are the real parts of ifft and fft of W. Their
terms are those of W's transform: the input part c_k a_k times cos(theta), and
c_k b_k times -sigma sin(theta). At k = 0 and, for even n, k = n/2, sin(theta)
is exactly 0 (r = j k mod n is 0 or n/2), so the coefficient rule leaves out
the imaginary parts of X_0 and X_(n/2), whatever they are, NaN and infinities
included.

## The reference output

Each transform (one batch row along the axis) is computed on its own
(`csrc/fft.c`). rfft and ihfft are fft and ifft of their real input, and only
the parts k < h are decided; irfft and hfft are ifft and fft of W (the
weights are exact: a doubling is an exponent step), and only the real parts
are decided. A part that is not decided is not output, so the steps below
apply to the parts that are, unchanged.

**Special values first.** If an input part is NaN or infinite, each output
part's kind follows from the terms the coefficient rule keeps (the signs and
zeros above): a NaN term, or two infinite terms of opposite signs, give NaN;
infinite terms of one sign that infinity; no non-finite term a finite part.
The scan over a part's non-finite terms stops once it is NaN, and a NaN input
part makes NaN every output part whose coefficient part from it is not 0. A
finite part's value is the exact sum of its finite terms, which is the
transform of the row with every non-finite input part replaced by 0, at that
part: the steps below compute it from that row.

**The enclosure.** The inputs enter as exact dyadics (zero-padded entries as
exact zeros), and an interval transform computes, at a working precision p,
an exact algorithm for the transform with every operation an `ivl` operation
of `bigfloat.c`, each rounded outward to p bits:

- for n whose prime factors are small, mixed-radix decimation in time: the
  transform of each residue class, twiddles e(sigma q k / n), and the
  f-point transform of the twiddled values;
- for n with a large prime factor (where the direct f-point transforms would
  cost more), Bluestein's identity j k = (j**2 + k**2 - (k - j)**2) / 2:
  y_k = psi_k sum_j (x_j psi_j) conj(psi_(k-j)), psi_m = e(sigma m**2 / (2n)),
  a cyclic convolution of a power-of-two length L2 >= 2n - 1 computed by two
  transforms of length L2 and one inverse, divided by L2.

Every twiddle and chirp value is a fraction of a turn, enclosed by
`cos_sin_turn` (Lemma Z's addendum), or for a table of N values by the
product of two such enclosures (e(k/N) = e(a/N) e(b/N) for k = a + b), an
`ivl` product. Multiplications by twiddles that are exactly 0, +-1/2, or +-1
are exact in `ivl_mul` (the other factor's ends have at most p bits), so a
part that is exactly zero in every step of the algorithm stays the point
[0, 0]. By the inclusion property of `ivl` (`foundations.md`, Directed
dyadic arithmetic) and induction over the operations, each computed interval
contains the exact algorithm's value, and the exact algorithm computes the
transform exactly. The scale multiplies each enclosure by an enclosure of s:
1, 1/n (`dyad_div` down and up), or 1/sqrt(n) (from `dyad_sqrt` down and up).

**Deciding a part.** A point enclosure [v, v] is the exact value: it is
rounded once and stored exactly (an exact zero as above). Otherwise
`decide_rounding` (`entries.c`) decides a part whose ends round to one
encoding and whose interval excludes 0 and is narrow enough for an entry
(The exact output). Parts left undecided go to the exact pass, after which
each is rounded exactly, or is proven irrational and refined.

### The exact pass

Let e0 be the least exponent of the row's finite nonzero input parts, so
X_j = A_j + i B_j = x_j 2**-e0 are Gaussian integers, and
Y_k = sum_j X_j zeta_n**(sigma j k), zeta_n = e(1/n). Let L = lcm(n, 4) and
zeta = zeta_L, so i = zeta**(L/4) and zeta_n = zeta**(L/n). Then

    alpha_k = Y_k + conj(Y_k) = 2 Re(Y_k),   beta_k = (Y_k - conj(Y_k)) / i = 2 Im(Y_k)

lie in Z[zeta], and Re(y_k) = s 2**(e0 - 1) alpha_k, Im(y_k) =
s 2**(e0 - 1) beta_k. Each conjugate of alpha_k or beta_k (below) is alpha_m
or beta_m for some m, so at most

    B = 2 sum_j (|A_j| + |B_j|)

in absolute value.

**Galois action.** The automorphisms of Q(zeta) are sigma_c: zeta ->
zeta**c for the units c mod L, and complex conjugation is sigma_(-1); they
commute. sigma_c sends i to i**c, which is i for c = 1 mod 4 and -i for
c = 3 mod 4. For c = 1 mod 4, sigma_c(Y_k) = Y_(ck), so sigma_c(alpha_k) =
alpha_(ck) and sigma_c(beta_k) = beta_(ck). For c = 3 mod 4,
sigma_c(Y_k) = sum_j (A_j - i B_j) zeta_n**(sigma j k c) = conj(Y_(-ck)), so
sigma_c(alpha_k) = alpha_(-ck) and sigma_c(beta_k) =
(conj(Y_(-ck)) - Y_(-ck)) / (-i) = beta_(-ck). So the conjugates of alpha_k
are the alpha_m with m in the orbit O(k) = {h k mod n : h in H}, H the units
h mod L with h = 1 mod 4, and likewise for beta_k.

**Orbits.** Let d = gcd(k, n) and n' = n / d (O(0) = {0}). Then
O(k) = d {v : v a unit mod n', v = k/d mod 4 if 4 divides n'}. *Proof.*
O(k) = d ((k/d) H') with H' the image of H in the units mod n', which the
reduction from the units mod L onto those mod n' (n' divides L) gives. If
4 divides n', a unit mod n' fixes its residue mod 4, so H' is the units that
are 1 mod 4. Otherwise any unit u mod n' has a preimage h = 1 mod 4: n' is
odd, or 2 times an odd number with u odd, so u mod n' and 1 mod 4 agree mod
gcd(n', 4) and the Chinese remainder theorem gives h mod lcm(n', 4), which
lifts to a unit mod L. []

**Residues.** Let p be a prime with p = 1 mod L, and g of order L in F_p.
The ring map rho: Z[zeta] -> F_p, zeta -> g, has a prime ideal P above p as
kernel; p splits completely (p = 1 mod L), so pZ[zeta] is the product of the
phi(L) distinct primes sigma_c(P), and gamma in Z[zeta] lies in pZ[zeta]
exactly when rho(sigma_c(gamma)) = 0 for every unit c. With I = g**(L/4) and
omega = g**(L/n),

    rho(Y_k) = F_k = sum_j (A_j + I B_j) omega**(sigma j k),
    rho(conj(Y_k)) = G_k = sum_j (A_j - I B_j) omega**(-sigma j k),

so rho(alpha_k) = F_k + G_k and rho(beta_k) = (F_k - G_k) / I: two number
theoretic transforms of length n mod p (one for a real row, since then
G_k = F_(-k)). With the Galois action, rho(sigma_c(alpha_k)) =
rho(alpha_(hk)) for the h in H with h = +-c. So for primes p_1 .. p_t and
their product Q:

- **Zero.** If Q > B and rho(alpha_m) = 0 mod every p_i for every m in O(k),
  then alpha_k = 0. *Proof.* alpha_k lies in p_i Z[zeta] for each i, so in
  Q Z[zeta]. A nonzero element of Q Z[zeta] has norm prod_c sigma_c(alpha_k),
  a nonzero integer divisible by Q**phi(L), so some conjugate is at least Q in
  absolute value; all are at most B < Q. []
- **Rational.** If Q > 2B and rho(alpha_m) is the same for every m in O(k),
  mod every p_i, then alpha_k is the integer congruent to that value mod Q in
  (-Q/2, Q/2). *Proof.* For each unit c, alpha_k - sigma_c(alpha_k) has
  residue 0 at every conjugate (its conjugates' residues are differences of
  residues on O(k)), and its conjugates are at most 2B < Q in absolute value,
  so it is 0 by the zero case. So alpha_k is fixed by every automorphism, so
  rational, and an algebraic integer, so an integer; |alpha_k| <= B < Q/2.
  Conversely a rational alpha_k has equal conjugates, so equal residues. []
- **Not rational.** If the residues differ on O(k) mod some prime, alpha_k is
  not rational (rational alpha_k has equal residues).

The same holds for beta_k. The pass uses primes of at most 62 bits with
p = 1 mod L (and, where its transform uses Bluestein's identity, p = 1 mod
lcm(2n, 4, L2), so the chirp's root of order 2n and the convolution's of
order L2 exist), as many as Q > 2B needs (Q > 2 B**2 for the squares below).

**The scale.** With s = 1, 1/n, or 1/isqrt(n) for a square n, a rational
alpha_k gives Re(y_k) = s 2**(e0 - 1) alpha_k exactly. With 1/sqrt(n) for n
not a square: if alpha_k = 0 the part is 0; if alpha_k is a nonzero integer,
Re(y_k) = alpha_k 2**(e0 - 1) / sqrt(n) is irrational. Otherwise Re(y_k) is
rational exactly when alpha_k**2 is an integer N2 with N2 n a perfect square:
then Re(y_k) = sign(alpha_k) sqrt(N2 n) 2**(e0 - 1) / n. *Proof.* If
Re(y_k) = q is rational, alpha_k = q sqrt(n) 2**(1 - e0) and alpha_k**2 =
q**2 n 4**(1 - e0) is rational, so an integer N2, and N2 n = (q n
2**(1 - e0))**2 is the square of a rational, so of an integer. Conversely
alpha_k is real, so alpha_k = sign(alpha_k) sqrt(N2) and Re(y_k) =
sign(alpha_k) sqrt(N2 n) 2**(e0 - 1) / n. [] alpha_k**2's residues are the
squares of alpha_k's, and its conjugates are at most B**2, so the rational
test applies with Q > 2 B**2. Its sign is that of the enclosure, refined
until it excludes 0 (alpha_k is not 0).

**Rounding.** A rational part is rounded exactly (`floatfmt_encode_ratio`)
and stored exactly (`entry_ratio`), so ties and values exactly on a
rounding boundary are decided in every rounding mode; a zero takes the sign
of the definition.

**Refinement terminates.** Every other undecided part is irrational. The
points where rounding changes, and 0, are dyadic (The exact output, grid
points), so an irrational value lies at a positive distance from all of
them. Each `ivl` operation at precision p widens its result by less than
2**(1 - p) times its magnitude beyond its operands' widths, so every
enclosure's width is at most a constant (for the row) times 2**-p. The pass
doubles p and recomputes the enclosure until every irrational part is
decided: its enclosure then excludes the grid points and 0, and is narrow
enough for an entry. No precision cap applies.

## The tolerance

**The model.** The definition's tolerance covers every implementation of
Lemma N's form for some factorization of n into the radices 2, 3, 4, 5, 7, 8,
and 11, and primes of 13 or more, with these defaults for its butterflies
(`csrc/fft.c`, from an analysis of pocketfft's butterflies, whose paths
these counts bound):

| radix f | D_f | C_f | mass_f (rounded up) |
|---|---|---|---|
| 2 | 1 | 0 | 1 |
| 3 | 4 | 1 | 1.367 |
| 4 | 2 | 0 | 1 |
| 5 | 5 | 1 | 1.398 |
| 7 | 6 | 1 | 1.406 |
| 8 | 5 | 1 | 1 |
| 11 | 8 | 1 | 1.412 |
| prime p >= 13 | (p + 1)/2 | 1 | 1.4143 |

and phi_f = mass_f ((1 + u)**(D_f + C_f) - 1), plus 2 eta_tw (1 + u)**D_f for
a prime p >= 13, whose constants are twiddles; twiddles within eta_tw = ulps u of
their values (`ulps` defaults to 2 for float32 and narrower compute formats,
10 for float64); mu = (1 + u)**3 - 1; and the scale's e_fct = (1 + u)**3 - 1:
the factor within three roundings, since an implementation may round the
size itself before its square root and reciprocal (1 / sqrt(fl(n)) where n's
odd part does not fit F's significand), so S = (1 + u)**4.
u = 2**-p_F and eta = 2**(emin_F - p_F) for the compute format F (eta =
2**emin_F with `flush_to_zero`). The bound is the same under both standards
(project-scope.html, G4).

**The bound.** For a transform with inputs x, K(n) is the largest, over the
factorizations of n into those radices, of
prod_s (1 + phi_(f_s)) ((1 + mu)(1 + eta_tw))**(m - 1): a dynamic program over
n's divisors, W(1) = 1 and W(d) = max over radices f dividing d of
(1 + phi_f) T W(d / f), K = W(n) / T, with T = (1 + mu)(1 + eta_tw), and
K = 1 for n = 1 (no pass: the output is the input times the scale); every
factor is rounded up. By Lemma N, each output part of every such
implementation is within

    E = |s| (K S (M + R) - M + 23 n K S eta)

of the exact value, M = sum_j (|a_j| + |b_j|) (at least sum |x_j|) and R the
inputs' radii (below; 0 for exact inputs). For a real input E is the larger
of this bound and the real-input bound (below), since an implementation may
take either path.

Each part's enclosure [lo, hi] (the `exact` entry's) widened by E contains
the implementation's value before the final rounding, a value of F, so it is
held in F (Lemma 1, `lean_ends`), and Lemma 3 (`final_bounds`) gives the
tolerance, the finite range, and the flags. Where K_h (M + R) + 23 n K_h eta
reaches F's overflow threshold (K_h = K, but for a real input at even n, Real
inputs), a value the implementation holds may overflow, so the
part's flags admit +inf, -inf, and NaN; the bound still holds for every finite
output (Lemma 3, Finite outputs and overflow).

**Special values.** In a row with an input part that is NaN or infinite,
every part's flags admit +inf, -inf, and NaN: the infinity reaches every part
through the passes, and an implementation's twiddle that is not exactly 0
where the exact coefficient part is (pocketfft's table, MPS) carries it
into a part the coefficient rule leaves alone. A part whose reference is
finite still has a finite bound: the operations of IEEE arithmetic never turn
an infinity or NaN back into a finite value, so an implementation's finite
output at that part was computed by operations none of which received a
non-finite operand. It is then the implementation's output on the row with
every non-finite input part replaced by 0, and the exact transform of that
row at the part is the reference (the coefficient rule left those inputs'
terms out). So E with M taken over the finite input parts bounds it. A part
whose reference is not finite has no finite bound to give (Lemma 3).

### Real inputs

An implementation may transform a real input by real passes (pocketfft's r2c),
which hold the data in halfcomplex form:
pairs of reals that are the real and imaginary parts of the partial
transforms. Taking each pair as one complex value, the real passes have Lemma
N's form, so its proof holds with these changes:

- a pass's first column (twiddle 1) and, for radices 2 and 4, its even column
  take real inputs and compute each output's parts in separate sums, so their
  mass is 1 (the hypot of |cos| and |sin|); the other columns are complex
  arithmetic part by part, with mass |cos| + |sin|, as in the complex passes;
- only the complex columns are multiplied by a table twiddle (mu and eta_tw as
  above), and the pass run first has none.

So a later pass of radix f multiplies 1 + g by
F_f = max(1 + phi_f^(0), 1 + phi_f^(even), (1 + phi_f^(c)) T), and the first by
1 + phi_f^(0). For every radix the complex column dominates: its D_f, C_f and
mass_f are at least the first column's and the even column's, and
T >= (1 + u)**3, which covers radix 4's even column ((1 + u)**4 - 1 against
(1 + u)**(2 + 3)). With the complex columns' defaults

| real radix f | D_f | C_f | mass_f (rounded up) |
|---|---|---|---|
| 2 | 1 | 0 | 1 |
| 3 | 3 | 1 | 1.367 |
| 4 | 2 | 0 | 1 |
| 5 | 5 | 1 | 1.398 |
| prime p >= 7 | (p + 1)/2 + 2 | 0 | 1.4143 |

(the generic pass plus 2 eta_tw (1 + u)**D_f for its constants, which are
twiddles), the same dynamic program over the real radices 2, 3, 4, 5 and
primes of 7 or more gives K_real >= the bound of every order of every
factorization. Each output of a real pass is computed with at most 4f
roundings of pairs, so the absolute part is Lemma N's.

An implementation may also take the packed form at even n (Lemma N, Packed
real forms): the n real inputs packed into n/2 complex ones, one transform of
n/2 in Lemma N's form, and a recombination. It obeys Lemma N's claim with
K_pack = 1 + sqrt(2) ((1 + u)**5 (1 + eta_tw) K(n/2) - 1), sqrt(2) taken as
1.4143, and holds values up to K_h = 2 (1 + u) K(n/2) times M. So for a real
input E takes K = max(K, K_real), and at even n also K_pack, and the
overflow flags of The bound take K_h for K where it is larger.

### The real and Hermitian forms

**rfft and ihfft** output the parts k < n//2 + 1 of fft and ifft of their real
input, so their tolerance is that of the real input (above), at those parts.

**irfft and hfft** output the real parts of the transform of W. An
implementation may compute them

- by complex passes on W, or on its Hermitian completion (W's entries k and
  n - k as X_k and conj(X_k), DC and Nyquist by their real parts);
- by the backward real passes on the half spectrum (pocketfft's c2r);
- or at even n by the packed real-output form (Lemma N, Packed real forms).

Each is bounded against W's mass M_W = sum_k c_k (|Re X_k| + |Im X_k|) over
the resized input (the finite parts, as above), which is at least the
completion's: the complex passes by Lemma N on W or on the completion; the
packed form by its claim, whose M_W is at most this one.

*The backward real passes.* They hold the data in halfcomplex form and run
in factor order, each twiddle after its butterfly, on the complex columns
only; the pass run last has no twiddle. Taken as complex values, they have
Lemma N's per-butterfly form (a trace of pocketfft's radb2, radb3, radb4,
radb5, and radbg, statement by statement, checked against the maps they
compute and the whole inverse real transforms for n = 2 to 210):

- the complex columns (i >= 1) are complex operations done part by part,
  with mass |cos| + |sin|, as in the complex passes;
- column 0 and the even-ido column take complex inputs and give real
  outputs, each output a sum over the inputs and their conjugates: they
  compose with the masses by Cauchy-Schwarz, at most the complex column's
  factor;
- the exact doublings of the Hermitian sum (`2*CC(...)`) add no rounding
  (they round only on overflow, which the flags cover), and the products by
  -1/2 count as roundings (exact but for subnormal results).

So the same dynamic program over the backward real radices 2, 3, 4, 5 and
primes of 7 or more, with the complex columns' defaults

| backward real radix f | D_f | C_f | mass_f (rounded up) |
|---|---|---|---|
| 2 | 1 | 0 | 1 |
| 3 | 4 | 1 | 1.367 |
| 4 | 2 | 0 | 1 |
| 5 | 5 | 1 | 1.397 |
| prime p >= 7 | (p + 1)/2 + 2 | 0 | 1.4143 |

(the generic pass plus 2 eta_tw (1 + u)**D_f for its constants), gives K_c2r
at least the bound of every order of every factorization, the pass without
a twiddle included. Each output is computed with at most 4f roundings of
pairs, so the absolute part is Lemma N's.

So for irfft and hfft E takes M_W for M, the radii weighted by c_k for R,
and K = max(K, K_c2r), and at even n also K_pack_c2r; the flags take K_h =
max(K, 2 (1 + u) K(n/2)) at even n. An imaginary part of X_0 or X_(n/2) that
is NaN or infinite makes its row admit every flag (as any non-finite input
does), though the reference leaves it out.

## Several axes

**The definition.** With `axis` a tuple of distinct axes a_1 .. a_d (the
last, a_d, the Hermitian axis of the real and Hermitian forms) and sizes n_a
(each input axis trimmed, or padded with zeros at the end, to n_a; for irfft
and hfft the Hermitian axis to n_d//2 + 1, with n_d its output length), and
V = n_1 ... n_d,

    y_k = s sum_j x_j e(sigma (j_1 k_1 / n_1 + ... + j_d k_d / n_d)),

every other axis a batch, with s the scale for V: 1, 1/V, or 1/sqrt(V) as
for one axis. rfft and ihfft keep k_d < n_d//2 + 1; irfft and hfft are the
real parts of the transform of W, the input times c_(k_d) on the Hermitian
axis (c as for one axis) and padded to n_d there. With no axes (`axis=()`),
fft and ifft are the input itself (V = 1), rounded to the output format.

**The reference.** A block, the transform of one batch index, is computed on
its own. Its enclosure runs axis by axis, each line by the one-axis interval
transform, and for a real input the first axis run, or for irfft and hfft
the Hermitian axis run last, by the packed forms (even sizes): an exact
algorithm for the transform on `ivl`, so the inclusion property gives the
enclosure, as for one axis. The scale's enclosure is that of 1, 1/V, or
1/sqrt(V).

**The exact pass.** Let L = lcm(n_1, ..., n_d, 4), zeta = zeta_L, and X_j =
x_j 2**-e0 Gaussian integers over the block. Then Y_k = sum_j X_j
zeta**(sigma sum_a j_a k_a L / n_a), and the one-axis argument holds with
multi-indices: for a unit c = 1 mod 4, sigma_c(Y_k) = Y_(ck), with ck =
(c k_1 mod n_1, ..., c k_d mod n_d), and for c = 3 mod 4 sigma_c(Y_k) =
conj(Y_(-ck)). So the conjugates of alpha_k (and of beta_k) are the alpha_m
for m in the orbit O(k) = {h k : h in H}, H the units h = 1 mod 4 mod L, each
at most B = 2 sum_j (|A_j| + |B_j|) in modulus. The residues rho(Y_k) and
rho(conj(Y_k)) are N-D number theoretic transforms, axis by axis, mod primes
p = 1 mod L (and mod each Bluestein axis's 2 n_a and convolution length), and
the zero, rational, and not-rational tests and the CRT lift are the one-axis
ones; the squares test uses V for n. A real input needs one transform per
prime (rho(conj(Y_k)) = F_(-k), -k negated on every axis).

*The orbits.* H is the product of the unit groups mod each odd prime power
q**e dividing L, each cyclic, and of the units = 1 mod 4 mod 2**e (2**e
dividing L, e >= 2), which 5 generates for e >= 3 and which is 1 for e = 2.
So H is generated by one element per odd prime power, a primitive root mod
q**e that is 1 mod L / q**e, and for e >= 3 one that is 5 mod 2**e and 1 mod
L / 2**e. The pass finds the orbit of each multi-index it needs by a search
from that index over the generators, every index reached once; in one axis
this gives the orbits of The exact pass above.

*irfft and hfft.* The pass runs on D_k = W_k + conj(W_(-k)) (-k negated on
every axis; W is 0 outside its entries), twice W's Hermitian part: the
transform of D is 2 Re of W's, a real value, so rho(conj(Y_k)) = rho(Y_k)
and one transform per prime suffices, D's mass is at most twice W's, and
D's alpha is twice W's (both values halved, and the squares' quartered,
exactly).

**Special values.** With r = sum_a j_a k_a (L / n_a) mod L for input j and
output k, cos(theta) is exactly 0 when 4r = L or 4r = 3L, and sin(theta) when
2r = 0 or 2r = L, with the signs as for one axis (n replaced by L); the
coefficient rule and the scan are the one-axis ones.

**The tolerance.** By Lemma N, Several axes, every implementation that runs
the axes one after another, each by one of the one-axis forms, with the
scale in at most d stages between or after the axes (pocketfft scales inside
the first axis; MPS per axis for "ortho"; PyTorch's hfftn and ihfftn in two
calls), is within

    E = |s| (K S (M + R) - M) + (46 + 2d) V K S eta

of the exact value, S = ((1 + u)**4)**d when the scale is not 1 (each stage's
factor within three roundings and its product one), M and R over the block,
and K the product over the axes of:

- K(n_a) for complex inputs (fft, ifft);
- max(K(n_a), K_real(n_a), and at even n_a K_pack(n_a)) on every axis for a
  real input (fft, ifft, rfft, ihfft): the real transform may run on any one
  axis;
- for irfft and hfft, K(n_a) on the other axes, and max(K(n_d),
  K_c2r(n_d), and at even n_d K_pack_c2r(n_d)) on the Hermitian axis, which
  the real outputs come from last; M and R are W's (the weights c_k on the
  Hermitian axis).

The flags take K_h, with each packed axis's K_h, for K. With one axis, d = 1,
the bound is the one-axis E above, whose model has the scale after the
passes.

## Results as inputs

An input that is an earlier result reads its `rounded` values, and its radius
per part is the earlier tolerance with the same arguments (`foundations.md`,
Results as inputs). The reference is the transform of the rounded values. By
Lemma N's addendum, an implementation that stored values within those radii
is within E with R = sum_j (r_re + r_im) of the reference (for irfft and hfft
each times its weight c_j, as W's entries are). A radius that is
not finite, or a stored value that may be non-finite, reaches every part of
its row through the passes, so those parts get no bound: every finite value
and every flag.

## Backward

`fft.backward(x, grad, n, axis, norm)` and the same for the other five (whose
input ifft and irfft name X) return the gradient of the forward at x for the
output gradient g = `grad`, with x's shape. x serves for its shape and format
only: each forward is linear, so its gradient does not depend on x's values.

**The gradient.** For a real-valued loss L of the forward's output y, take
PyTorch's convention: an element's gradient is dL/dRe + i dL/dIm for a complex
element, dL/dv for a real one, and g holds y's gradients so. Each forward is a
linear map A over the reals (from the input's real and imaginary parts to the
output's), so the chain rule gives grad_x = A* g, A*'s adjoint for the inner
product <u, v> = Re(sum_j conj(u_j) v_j) on both sides (on a real space the
ordinary one). A map that is linear over the complex numbers has
A* = A^H, its conjugate transpose; the inclusion of the reals into the complex
numbers has the real part as adjoint, and the real part the inclusion; and
the adjoint of a composition is the composition of the adjoints in reverse.
Let F_t be the transform over the transformed axes with sign t (F_t symmetric,
conj(F_t) = F_(-t)), s the forward's scale value, and sigma its sign (-1 for
fft, rfft, and hfft, +1 for ifft, irfft, and ihfft). Then:

- **fft and ifft:** y = s F_sigma P x, P the resize of every transformed axis
  to n_a (a trim, or a pad with zeros). A trim's adjoint fills with zeros, and
  a pad's trims, so P* resizes back to x's lengths. For complex x, grad_x =
  P* s F_(-sigma) g; for real x the real part of that.
- **rfft and ihfft:** y = K s F_sigma P x for real x, K keeping k_d < h =
  n_d//2 + 1 on the Hermitian axis. K*'s fills with zeros from h to n_d (Z), so
  grad_x = P* Re(s F_(-sigma) Z g).
- **irfft and hfft:** y = Re(s F_sigma C Q X), Q the resize (the Hermitian axis
  to h entries) and C the weights c_k on the Hermitian axis, padding it to n_d.
  C* keeps k_d < h and multiplies by c_k, and Re's adjoint takes the real g as
  complex, so grad_X = Q* (c_k (s F_(-sigma) g)_k for k_d < h); for real X its
  real part. c_k = 2 exactly for 1 <= k_d <= n_d - h (`doubled()`), else 1.
  Along one axis, the imaginary parts at k_d = 0 and, for even n_d,
  k_d = n_d/2 have coefficient parts sin(theta) exactly 0, so by the
  coefficient rule they are exact zeros, whatever g holds, as the forward
  ignores those parts. Over several axes theta also holds the other axes'
  phases, so that holds only where each other index k_a is 0 or n_a/2;
  elsewhere those parts enter the forward and have gradients.

So every backward is one transform of g by The definition's rules, sign
-sigma and scale s, with up to three changes to its output: only the real
parts; the weights c_k on the Hermitian axis (irfft and hfft); and the output
lengths x's, with the transform's outputs where they exist and +0 elsewhere
(the gradient of an entry the forward did not read is an empty sum, +0 in
every rounding mode, as an empty `sum` is). Integer and bool inputs have no
gradient: the backward refuses them (NO_INTEGER_GRADIENT).

**PyTorch computes the same gradients** (`tools/autograd/derivatives.yaml`,
`FunctionsManual.cpp`, `SpectralOps.cpp`). `_fft_c2c`'s backward is
`_fft_c2c(grad, dim, normalization, !forward)`: the same scale value and the
opposite sign. `_fft_r2c`'s fills the half spectrum with zeros (onesided),
runs `_fft_c2c(..., forward=false)` with the same normalization, and takes
the real part; `_fft_r2c` always has the sign -1 and ihfft conjugates its
output, whose backward conjugates g, and Re(F_(+1) conj(v)) = Re(F_(-1) v),
so both are Re(s F_(-sigma) Z g). `_fft_c2r` (sign +1) has as backward
`_fft_r2c(grad, onesided=true)` (sign -1) and then a doubling of the entries
1 to n - h of the last axis; hfft conjugates its input before `_fft_c2r`, so
its backward conjugates that, and conj(F_(-1) g) = F_(+1) g for real g. The
resize is a pad or a slice, whose backwards trim and fill with zeros. hfftn
and ihfftn run two calls (the Hermitian axis's and the others'), and their
backwards run the two calls' backwards in reverse: compositions, so the same
adjoints.

**JAX's convention.** JAX's `vjp` transposes each linear map without
conjugating: the same-type transform for FFT and IFFT, and a conj in IRFFT's
transpose "to use JAX's convention for complex gradients"
(`jax/_src/lax/fft.py`). So for a map linear over the complex numbers its vjp
at t is A^T t = conj(A^H conj(t)), and in general conj(A* conj(t)): PyTorch's
gradient for g is conj(JAX's vjp at conj(g)).

**The reference.** Each backward is one transform with geometry, sign, and
scale as a forward's, and The reference output's steps apply to its parts,
with these three changes:

- **Real parts only.** Only the real parts are decided. Where g is complex,
  the exact pass runs on D_k = g_k + conj(g_(-k)) (-k negated on every axis),
  as for irfft and hfft (Several axes, The exact pass) with unit weights: D's
  transform is Y + conj(Y) = 2 Re(Y), real, so one transform per prime, D's
  mass is at most twice g's, and its alpha is twice Y's (halved exactly). A
  real g takes the real input's pass.
- **Weights.** A weighted part is the exact value times 2: its enclosure's
  ends, a point's value, and a rational value (e0 + 1 for e0) are doubled
  exactly before the one rounding, so a weighted subnormal is rounded from
  its doubled exact value, not doubled after its rounding (which differs in
  the subnormal range). A special value keeps its kind and sign (twice an
  infinity is that infinity), and an exact zero stays the zero above.
- **Lengths.** The parts with an index past the transform's outputs on some
  axis (n_a on the others, h on the Hermitian axis of irfft's and hfft's) are
  +0, exactly, and the transform's outputs past x's lengths are not kept.

**The tolerance.** An implementation that computes the backward's transform
of g by one of the forward's forms, then takes real parts or doubles (both
exact, but for a doubling's overflow), obeys The tolerance's bound for g's
transform, with M and R g's and K the transform's own: for fft and ifft K(n_a)
on every axis (g is complex); for rfft and ihfft the same (a complex
transform of the zero-filled g); for irfft and hfft a real-input transform,
rfft's K, with max(K, K_real) and at even n_a K_pack (PyTorch's `_fft_r2c`
of the real g). Then:

- a real part's tolerance is the part's E (|Re e| <= |e|);
- a weighted part's is 2 E: an implementation that doubles after the
  transform's rounding is within |2 y' - 2 y| = 2 |y' - y| <= 2 E. One that
  folds the doubling into the scale's factor (JAX's irfft gradient multiplies
  by c_k fct' in one rounding) holds 2 fct' within e_fct of 2 s and rounds its
  product once, so each term of the scale's step at most doubles: within 2 E
  too. One that
  doubles some lines between axes (PyTorch's hfftn backward doubles after the
  Hermitian axis's r2c, before the other axes' c2c) runs those lines from
  there on values exactly twice the undoubled ones', within twice their
  errors (doubling is exact), so by Several axes' induction each later term,
  the mass's and the absolute ones, is at most doubled: within 2 E too. The
  values it holds are at most 2 K_h (M + R + u), u Several axes' absolute
  part, so a weighted part's flags admit infinities and NaN where that reaches
  F's overflow threshold;
- the parts that are +0 have tolerance 0: every implementation fills them
  with zeros.

An input g that is an earlier result has its radii as for any input (Results
as inputs); x's values are not read, so an x that is an earlier result
gives only its shape and format.

### JAX's forms

jnp.fft's functions and their gradients (JAX 0.12.1: `jax/_src/numpy/fft.py`,
`jax/_src/lax/fft.py`, and XLA's CPU FFT, `fft_thunk.cc`, which calls DUCC)
round as follows. Where the sources leave a sequence open, it was confirmed
bit for bit against JAX on inputs where the candidates round differently:
impulses, whose unscaled transforms are exact, at sizes that are not powers
of two, with values whose scaled products round differently under each
candidate.

- lax's FFT and RFFT do not scale. IFFT and IRFFT multiply by 1/N, computed in
  double and rounded to the format, once (not a division by N, not per
  axis), in the pass of the last axis, which runs first: after the passes for
  one axis, a stage between axes for several.
- jnp multiplies lax's output by its norm factor c where `norm` is given
  (1/sqrt(N), 1/N, sqrt(N), or N, computed in the output format): within
  1.5 u of the exact factor for every N up to 2**20, and within 2 u for
  10000 random N up to 2**26 (past 2**24, N itself rounds in float32), so
  within the model's three roundings. Over several axes jnp multiplies the
  lengths in the format, exactly while each partial product's odd part stays
  below 2**24 (float32) or 2**53; beyond that each further product is one
  more rounding, and a factor of more than three roundings is outside the
  model. hfft is IRFFT of conj(x) times n, and ihfft the conj of RFFT times
  1/n.
- A gradient runs the transposes in reverse: jnp's multiplies come before
  the transform. RFFT's transpose is N IRFFT(conj(t) / mask), mask 1 at 0
  and, for even n, n/2 and 2 elsewhere, XLA's complex division by 2 + 0i
  halving each part (no overflow near the largest value); IRFFT's is the RFFT
  of t times c_k fl(1/N), one rounding, then a conj.
- JAX's CPU kernels flush subnormal results to zero and read subnormal inputs
  as zero, so JAX's outputs are bounded with `flush_to_zero=True`.

A form is inside the definition where its roundings are the model's: the
passes, then at most one scale stage per axis, each factor at most 1 in
magnitude and its product rounded once, after the passes or between axes.
These are not:

- a multiply before the transform (the gradient's form of jnp's factor): its
  roundings of the inputs add up to eta per input, which the scale does not
  shrink, beyond the model's |s| 23 n K S eta;
- a stage whose factor exceeds 1 (jnp's sqrt(N) and N, hfft's n), or two
  stages on one axis;
- RFFT's transpose: the halving rounds subnormal values, and N is a stage
  above 1.

So, with None and "backward" alike (jnp multiplies by 1 for "backward"):

| form | forward | gradient |
|---|---|---|
| fft, fftn | inside (but past the lengths' products above) | inside at None and "backward" |
| ifft, ifftn | inside at None and "backward" | inside at None and "backward" |
| rfft, rfftn | inside (but past the lengths' products above) | a chain at every norm |
| irfft, irfftn | inside at None and "backward" | inside at None and "backward" |
| hfft | a chain at every norm | a chain at every norm |
| ihfft | inside at None and "backward" | a chain at every norm |

Elsewhere each form has a chain of calls that rounds where JAX does, each
result the next call's input with its tolerance carried as that input's box
(Results as inputs), its multiplies by JAX's own factors: 9 forwards and 15
gradients in one axis, and the N-D forms of the same rows. Where jnp's factor c
takes more than three roundings (the lengths' products above), fft's and
rfft's forwards at "ortho" and "forward" are JAX's own sequence as the chain
multiply(fft(x, n, axis, "backward"), c) (rfft likewise), at every size. The operations'
docstrings give each chain; the tests run them as written. irfft's gradient
at None and "backward" is inside by the weighted part's 2 E above.

## Algorithms

`FFTAlgorithm`, `IFFTAlgorithm`, `RFFTAlgorithm`, `IRFFTAlgorithm`,
`HFFTAlgorithm`, and `IHFFTAlgorithm` each bound one implementation of their
operation, known by its plan. The reference is the definition's (The
reference output); an algorithm changes only the bounds, proven here. Lemma
N's parts (Other passes, Masses in the 2-norm, The error's 2-norm, Packed real
forms, Several axes) are in `foundations.md`.

**Plans.** An axis's plan lists the passes that compute its transform of
length n, their lengths multiplying to n (none for n = 1). Each pass is

- a radix f of the definition's tables, with their defaults: for complex
  passes 2, 3, 4, 5, 7, 8, 11, and primes of 13 or more (The model); for the
  real passes and the backward real passes 2, 3, 4, 5, and primes of 7 or
  more (Real inputs, The real and Hermitian forms);
- or a Bluestein pass of a length p >= 2, with its padded length n2 >= 2p - 1
  and a plan of complex radices for n2 (below).

For a real input or real outputs the plan also names its path: complex passes
(on the real input, or on W or its Hermitian completion), the real passes, or
the packed form at even n, whose plan (complex radices and Bluestein passes)
is for n/2. The passes, and the axes, may run in any order: the bound below
takes the order that makes its absolute part largest.

**Radix plans.** A plan of radices is one of Lemma N's factorizations, so its
factor is the product

    K_P = prod_s (1 + phi_(f_s)) T**(m - 1),

with the table's phi_f, in place of the dynamic program's largest over all
factorizations (The bound). The real tables give K_real and K_c2r the same
way, and the plan for n/2 gives K(n/2) in K_pack and K_pack_c2r. Every claim
of The tolerance holds with this K, for the path the plan names.

### Bluestein passes

A Bluestein pass (pocketfft's `fftblue`, DUCC's `cfftpblue`) computes the
p-point transform Y_k = sum_q e(sigma q k / p) t'_q of its computed inputs t'
by a cyclic convolution of length n2. With the chirp psi_m = e(sigma m**2 /
(2p)), held as psi'_m within eta_tw (a table of roots of unity of order 2p,
like the twiddles), and every complex product in the twiddles' model (mu,
3 sqrt(2) eta):

1. a'_m = fl(t'_m psi'_m) for m < p, and 0 for p <= m < n2;
2. A' = the unscaled transform of a' with sign sigma, by the n2 plan;
3. the kernel: tb'_m = fl(conj(psi'_|m|) x') for |m| < p (indices mod n2)
   and 0 elsewhere, x' = fl(1 / n2) within (1 + u)**2 of 1 / n2 (n2 itself
   may round); B'' = its unscaled transform with sign sigma, by the n2 plan;
   B'_l = B''_l or B''_(n2 - l) (an implementation may keep half);
4. C'_l = fl(A'_l B'_l);
5. c' = the unscaled transform of C' with sign -sigma, by the n2 plan, k < p;
6. Y'_k = fl(c'_k psi'_k).

As psi_k psi_j conj(psi_(k - j)) = e(sigma j k / p), Y_k = psi_k (a * b)_k,
with a_j = t'_j psi_j, b_m = conj(psi_m) on |m| < p and 0 elsewhere (mod n2),
and (a * b)_k = sum_j a_j b_((k - j) mod n2) the cyclic convolution: for j,
k < p, k - j lies in (-p, p), where b is the conjugate chirp, so n2 >= 2p - 1
lets no other term in.

Let L and L_2 be the n2 plan's factor (Lemma N's K) and its 2-norm factor
(The error's 2-norm), the largest of the three transforms' if their plans
differ, and

    e_b  = (1 + eta_tw)(1 + u)**3 - 1,
    beta = sqrt(2) ((L_2 - 1)(1 + e_b) + e_b) + n2 eta (2 L_2 + 28 n2 L / sqrt(2p - 1)),
    Pi   = T (1 + beta)(1 + mu) L L_2.

*Claim.* For every p values t',

    |Y'_k - Y_k| <= T sqrt(2p - 1) (Pi - 1) ||t'||_2 + (T - 1) |Y_k| + a_B,   a_B = 25 n2 Pi (sqrt(2p - 1) + 1) eta.

So the pass has the form of Lemma N, Other passes, with

    phi_B = T sqrt(2p - 1) (Pi - 1) + T - 1          (||t'||_2 and |Y_k| are at most sum_q |t'_q|),

and the 2-norm form of Masses in the 2-norm with

    phi_B2 = T sqrt((2p - 1) / p) (Pi - 1) + T - 1   (|Y_k| <= sqrt(p) ||t'||_2).

*Proof.* Write F and G for the unscaled transforms of length n2 with signs
sigma and -sigma. Then G(F(v) F(w)) = n2 (v * w) (products pointwise),
||F(v)||_2 = sqrt(n2) ||v||_2, and D = F(G(D) / n2) for every D. Let
A = F(a') and B = F(b) / n2, so G(A B) = a' * b, ||b||_2 = sqrt(2p - 1), and
||B||_2 = sqrt(2p - 1) / sqrt(n2). Then

    c'_k - (a * b)_k = (c'_k - G(C')_k) + G(C' - A B)_k + ((a' - a) * b)_k,
    C' - A B = (A' - A) B' + A (B' - B) + d A' B' + h,   |d_l| <= mu, |h_l| <= 3 sqrt(2) eta,

and the terms are bounded as follows, with E_A = 14 sqrt(2) n2 L eta (Lemma
N's absolute part for one value) and Q = (1 + beta) sqrt(2p - 1).

- Step 1: |a'_m - a_m| <= (T - 1) |t'_m| + 3 sqrt(2) eta, so
  |((a' - a) * b)_k| <= ||a' - a||_2 sqrt(2p - 1) <= sqrt(2p - 1) ((T - 1)
  ||t'||_2 + 3 sqrt(2) sqrt(p) eta) (Cauchy-Schwarz), and ||a'||_2 <= alpha
  = T ||t'||_2 + 3 sqrt(2) sqrt(p) eta.
- Step 2 (The error's 2-norm, its absolute part summed over n2 values):
  ||A' - A||_2 <= sqrt(n2) ((L_2 - 1) alpha + E_A), and ||A'||_2 <=
  sqrt(n2) (L_2 alpha + E_A).
- Step 3: tb'_m = (b_m / n2)(1 + eps_m) + h_m with |eps_m| <= e_b and
  |h_m| <= sqrt(2) eta, so ||tb' - b / n2||_2 <= sqrt(2p - 1) (e_b / n2 +
  sqrt(2) eta) and ||tb'||_2 <= sqrt(2p - 1) ((1 + e_b) / n2 + sqrt(2) eta).
  By The error's 2-norm, ||B'' - F(tb')||_2 <= (L_2 - 1) sqrt(n2) ||tb'||_2 +
  sqrt(n2) E_A, and ||F(tb') - B||_2 = sqrt(n2) ||tb' - b / n2||_2. B is
  symmetric (B_l = B_(n2 - l), as b_m = b_(-m)), so the values used, B''_l
  or B''_(n2 - l), differ from B by at most sqrt(2) ||B'' - B||_2 in the
  2-norm. Together ||B' - B||_2 <= beta sqrt(2p - 1) / sqrt(n2), and
  ||B'||_2 <= Q / sqrt(n2).
- (A' - A) B': G((A' - A) B) = (G(A' - A) / n2) * b, whose entries are at
  most ||A' - A||_2 sqrt(2p - 1) / sqrt(n2) (Cauchy-Schwarz), and
  |G((A' - A)(B' - B))_k| <= ||A' - A||_2 ||B' - B||_2. Together at most
  Q ((L_2 - 1) alpha + E_A).
- A (B' - B): G(A (B' - B)) = a' * G(B' - B), and ||G(B' - B)||_2 =
  sqrt(n2) ||B' - B||_2 <= beta sqrt(2p - 1), so at most alpha beta
  sqrt(2p - 1).
- d A' B' and h: at most mu ||A'||_2 ||B'||_2 + 3 sqrt(2) n2 eta <=
  mu Q (L_2 alpha + E_A) + 3 sqrt(2) n2 eta.
- Step 5 (Lemma N on the stored C'): |c'_k - G(C')_k| <= (L - 1) sum_l
  |C'_l| + E_A, with sum_l |C'_l| <= (1 + mu) ||A'||_2 ||B'||_2 +
  3 sqrt(2) n2 eta <= (1 + mu) Q (L_2 alpha + E_A) + 3 sqrt(2) n2 eta.

The terms in alpha add up to alpha sqrt(2p - 1) times (1 + beta) L_2 ((L - 1)
(1 + mu) + mu) + (1 + beta)(L_2 - 1) + beta = Pi / T - 1. With alpha's and
step 1's bounds, the terms in ||t'||_2 are at most sqrt(2p - 1) (T (Pi / T -
1) + T - 1) ||t'||_2 = sqrt(2p - 1) (Pi - 1) ||t'||_2. The other terms:
3 sqrt(2) sqrt(p (2p - 1)) (Pi / T) eta from alpha and step 1; E_A Q L
(1 + mu) <= 14 sqrt(2) n2 sqrt(2p - 1) (Pi / T) eta, as L <= L_2; and
3 sqrt(2) n2 eta + (L - 1) 3 sqrt(2) n2 eta + E_A = 17 sqrt(2) n2 L eta.
With sqrt(p) <= n2 they add up to at most 24.05 n2 (Pi / T) (sqrt(2p - 1) +
1) eta. Step 6: |Y'_k - Y_k| <= T |c'_k - (a * b)_k| + (T - 1) |(a * b)_k| +
3 sqrt(2) eta, with |(a * b)_k| = |Y_k|, and 24.05 n2 Pi (sqrt(2p - 1) + 1)
eta + 3 sqrt(2) eta <= a_B as n2 >= 3. []

*Values held.* a' is at most T |t'| + 3 sqrt(2) eta, the transforms' values
at most L times their inputs' sum plus 23 n2 L eta (Lemma N), the kernel's
values at most L (1 + e_b) plus that, C' at most Pi sum_q |t'_q| plus an
absolute part, and the inverse transform's values at most L sum_l |C'_l| +
23 n2 L eta <= Pi sqrt(2p - 1) ||t'||_2 plus an absolute part. So every value
the pass holds is at most Pi_h sum_q |t'_q| + 2 a_B, Pi_h = T Pi (sqrt(2p - 1)
+ 1).

*Twiddles folded in.* DUCC's pass inside a factorization multiplies its
outputs by their twiddles in its last product, by one constant fl(psi' tau')
(Other passes: covered, as the last product followed by the twiddle's).

### The bound

For an axis with plan P (on its path), let

- K_P = prod_s (1 + phi_s) T**(m - 1), phi_s = phi_f for a radix and phi_B
  for a Bluestein pass;
- K_P2 the same with phi_B2 for each Bluestein pass;
- A_P = K_P eta sum_s c_s f_s ... f_m (Other passes): c_s = 7 sqrt(2) for a
  radix and 3 sqrt(2) + a_B / ((1 + phi_B) p eta) for a Bluestein pass, the
  passes s = 1 .. m in the order that makes the sum largest: c_s f_s /
  (f_s - 1) decreasing. Swapping two adjacent passes s and t, s first,
  changes the sum by c_s f_s (f_t - 1) - c_t f_t (f_s - 1) times the sizes
  after them, the other terms unchanged, so no order gives more, and the
  sum bounds the order the passes run in (pocketfft's r2c, for one, runs its
  factors last first). It bounds the 2-norm form's absolute part too, as
  K_P2 <= K_P and K_P2 / (1 + phi_B2) <= K_P / (1 + phi_B).

By Lemma N's claim with Other passes, and by Masses in the 2-norm (inputs not
exactly known), an implementation with this plan is within

    E = |s| (min(K_P S (M + R) - M, (K_P2 S - 1) (nu + sqrt(n) R_2) + R) + S A_P + 2 sqrt(2) n eta)

of the exact value, with nu = sqrt(n) ||x||_2 over the finite parts and R_2
the radii's 2-norm (sqrt(2) eta <= 2 sqrt(2) n |s| eta, as |s| n >= 1). E
takes the smaller form on every path below. With radices only K_P2 = K_P, so
either form may be the smaller (M, a sum over parts, is at most sqrt(2) nu,
and Masses in the 2-norm bounds the error in moduli), and with the first form
A_P <= 14 sqrt(2) n K_P eta gives the definition's E with K_P for K. The
paths:

- complex passes on a real input: the same (a real input is a complex one);
- the real passes, forward (rfft's r2c) and backward (irfft's and hfft's c2r,
  against M_W): the real tables' phi_f and a Bluestein pass's phi_B, and the
  second form with K_P2 = K_P. The second bounds these passes too: the parts
  they read are n real values (a real input's, or c2r's Re X_0, the doubled
  Re X_k and Im X_k, and Re X_(n/2), leaving out Im X_0 and Im X_(n/2)), whose
  sum is at most sqrt(n) times their 2-norm, so at most nu (nu_W for c2r) by
  Cauchy-Schwarz, and the first form on that sum is at most the second. Such
  a pass (DUCC's `rfftpblue`) computes each
  column's p-point transform by a complex Bluestein pass, column 0 on its
  real values (forward) or on their Hermitian completion formed exactly
  (backward), the other columns twiddled as the real passes' complex columns
  are, so each output is within phi_B times its inputs' sum, as a complex
  column of Real inputs is within phi_f;
- the packed forms: K_pack and K_pack_c2r with the n/2 plan's K_P in the first
  form, or its K_P2 in the second, against (nu + sqrt(n) R_2) / sqrt(2) for a
  real input and nu_W for real outputs (Masses in the 2-norm, Packed real
  forms). Their proofs take the n/2 plan's A_P for Lemma N's absolute part
  14 sqrt(2) N K(N) eta, so their absolute parts are sqrt(2) (1 + r) A_P +
  10 eta (a real input) and 10 N K_P eta + A_P (real outputs), before the
  scale's;
- irfft and hfft by complex passes on W or its Hermitian completion: against
  M_W, and nu_W = sqrt(n) (sum_k c_k**2 (Re X_k**2 + Im X_k**2))**(1/2), W's
  2-norm, at least the completion's; R_2 weights each radius by c_k.

Over several axes (Masses in the 2-norm, Several axes), with K the product of
the axes' factors in the first form and K' that of their min(K_P, K_P2),
nu = sqrt(V) ||x||_2 over the block, and the stages' S as in the definition,

    E = |s| min(K S (M + R) - M, (K' S - 1) (nu + sqrt(V) R_2) + R) + S sum_a A_a K_(a+1) n_(a+1) ... K_d n_d + 1.5 d V K S eta,

A_a the axis's absolute part (its A_P, or a packed form's above) and K_a its
factor in the first form, the axes a = 1 .. d in the order that makes the sum
largest: A_a / (K_a n_a - 1) decreasing, an axis of length 1 (A_a = 0,
K_a n_a = 1) anywhere. As for the passes, swapping two adjacent axes a and b,
a first, changes the sum by A_a (K_b n_b - 1) - A_b (K_a n_a - 1) times the
factors after them, so the sum bounds the order the axes run in (a library's
rfftn runs its real axis first, NumPy's fftn its axes last first).

**Special values, flags, and results as inputs** are the definition's. The
argument for a finite part next to a non-finite input holds for every
implementation in IEEE arithmetic, so for Bluestein's too. The values held are
at most K_h (M + R) + 2 A_P, K_h = K_P times the largest Pi_h of the plan's
Bluestein passes (K_P alone without one), and with packed forms their K_h's
rule; where that reaches F's overflow threshold the flags admit infinities
and NaN. An earlier result's radii give R and R_2.

**Backward.** A backward is one transform of g (Backward, The tolerance), run
by the same library. Its bound is this section's with the backward
transform's plan: for fft and ifft a complex plan of length n_a; for rfft and
ihfft a complex plan of length n_a (the zero-filled g); for irfft and hfft a
real-input plan of length n_a (PyTorch's `_fft_r2c` of the real g). Real
parts take E, weighted parts 2 E, and the +0 parts 0, as there.

### The error model

`error_model(compute, norm)` states the first form for exact inputs: by The
bound, each part of an implementation with the plan is, before its final
rounding, within relative M + absolute of the exact value, with M the inputs'
mass (W's for irfft and hfft),

    relative = |s| (K S - 1),
    absolute = |s| (S A_P + 2 sqrt(2) n eta) under one axis, S sum_a A_a K_(a+1) n_(a+1) ... K_d n_d + 1.5 d V K S eta under several,

K the first form's factor and A_P and A_a as in The bound (a packed form's
absolute part for A_P on its axis). It depends only on the plan's lengths, the
compute format, and the norm. On exact inputs `tolerance()` is never wider
before the final rounding: it takes the smaller of the two forms.

### The libraries

pocketfft (NumPy, and PyTorch's CPU where PyTorch is built without MKL) and
DUCC (SciPy, and JAX's CPU through XLA) have plans. Their tables (twiddles,
chirps) are within the definition's eta_tw (pocketfft: S2, section 3.3; DUCC:
float32 tables computed in double and rounded once, float64 tables from a
two-level table whose product in double adds a few ulps). PyTorch's builds
with MKL, its x86-64 builds, run MKL's FFT, whose plans are not public, so
none is given here.

- pocketfft: complex passes in `cfftp`'s factor order (8s, 4s, one 2 moved
  first, odd primes), or, where its cost model picks it, one Bluestein pass
  of n with n2 = `good_size_cmplx(2n - 1)` and n2's `cfftp` factors (S2,
  section 4; from n = 89). A real input takes the real passes in `rfftp`'s
  order (4s, one 2 moved first, odd primes) or, by the same cost model with
  half the factorized cost, the complex Bluestein of the real input; real
  outputs take the backward real passes or the complex Bluestein of the
  Hermitian completion, keeping real parts.
- DUCC (`fft1d_impl.h`): complex passes in its factor order (8s, 4s, one 2
  moved first, odd primes), with a Bluestein pass for each prime factor of
  110 or more, the whole length or one factor of it (n2 =
  `good_size_cmplx(2p - 1)`); the generic pass takes the primes 13 to 109.
  Real transforms take the real passes (4s, one 2 first, odd primes; generic
  real passes for primes below 135, `rfftpblue` from 135), or the packed form
  when n > 1000 is even and n > 10000 or n has a prime factor above 5.

These plans are for one transform at a time. Over several rows a library may
run another plan: SciPy's DUCC transforms rows together, and its rfft of 2 or
3 identical rows differs bit for bit from one row's at n = 1024, 2048, and
10000; no plan is given here for its batches.
