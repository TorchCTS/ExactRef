# cholesky: proof

`exactref.cholesky(A, *, upper=False)` factors a Hermitian positive definite
A as `L L^H` (lower L) or `U^H U` (upper U = L^H). This file proves that its
reference output is the exact factor rounded once, that `covers()` accepts
every correct implementation's output, that `tolerance()` bounds every such
output, and the same for the backward and for the named algorithm
`cholesky_unblocked`.

A is read only in its lower triangle (the upper one with `upper=True`), and
the imaginary parts of its diagonal are not read, as PyTorch reads it on
every device measured (ARM and x86-64 CPUs, MPS, and CUDA).
The upper form is the lower form of A's conjugate transpose, but for the
signs of exact zeros (Signed zeros, below). Everything below is written for
the lower form; C and O are the compute and output formats.

## The reference output

**The exact factor.** For a Hermitian positive definite A with leading
principal minors D_0 = 1, D_1, ..., D_n > 0, A = L' diag(d) L'^H with L' unit
lower triangular and d_j = D_j / D_{j-1}, all rational (Gaussian elimination
without pivoting, which a positive definite matrix allows). Then

    l_ij = l'_ij sqrt(d_j),

a rational times the square root of a positive rational. Its rounding to O is
decided by integers in every rounding mode (`foundations.md`, Lemma R): it is
the signed root of the fraction |l'_ij|^2 d_j (each part of a complex l'_ij
separately: Re l_ij = Re(l'_ij) sqrt(d_j), and the same for Im), a midpoint
of O exactly when that fraction's root is one.

**The enclosure.** The exact LDL^T is far too dear at real sizes (flint's
fraction-free LU: 670 s at n = 512), so it is not computed unless needed:

1. A midpoint factor L~ and an approximate inverse W at four limbs of 53
   bits (212 bits; on `matrices.c`'s interval matrices, by recursion on
   halves: L21 = A21 W11^H, S = A22 - L21 L21^H, W21 = -W22 L21 W11, blocks of
   32 on dyads), the enclosed residual R = A - L~ L~^H, and Z >= |L~^-1| from
   the enclosed E = I - L~ W give |L - L~| <= (1 + e) |L~| W* by
   `foundations.md`'s Lemma Fb argument with L~ as the base: chol(L~ L~^H + R)
   = L, the path from L~ L~^H to A is positive definite where the bound's
   test passes (||Z |R| Z^H||_inf < 1 proves A positive definite), and the
   same continuity argument holds. Each element whose interval lies in one
   rounding cell of O, and holds no value of 128 bits or fewer, is decided
   (L~'s entries carry more than 128 bits so that they do not hold
   themselves). The limbs double while elements stay open, to 32 limbs.
   Where the first enclosure fails before the matrix is known to be
   positive definite, the definiteness procedure below decides it first.
2. Structural zeros are exact zeros (Exact zeros by structure).
3. Elements still undecided are decided exactly, column by column. Column
   0 needs no solve: l_00 = sqrt(a_00) and l_i0 = a_i0 / sqrt(a_00). For
   column j > 0, with A_j the leading block, v its column j above the
   diagonal, and a_i row i's first j entries, the p-adic solve gives
   A_j y = v exactly (below); then d_j = a_jj - v^H y > 0 (the pivot lemma),
   l_jj = sqrt(d_j), and l_ij = (a_ij - a_i y) / sqrt(d_j) (from
   L_j L_j^H = A_j: l_ij sqrt(d_j) is the Schur complement's entry). Each
   part is the signed root of a fraction rounded by Lemma R. After each
   rung, column 0's open elements are taken this way, and the other open
   columns too where their solves are priced below the next rung (the
   price only chooses the route; either decides the same values). Past the
   last rung every open column is solved, so this always ends (G1). The
   backward's exact path uses one fraction-free elimination (Bareiss) of
   the whole matrix.

**Signed zeros.** An exact zero below the diagonal takes the sign IEEE 754
arithmetic gives its step on exact values in the reference's rounding mode:
l_ij = (a_ij - sum_(k<j) l_ik conj(l_jk)) / l_jj with every product a term,
zero products included, each part's terms the normal answer's real products
(below): Re(a_ij), -Re(l_ik) Re(l_jk) and -Im(l_ik) Im(l_jk) for the real
part, Im(a_ij), -Im(l_ik) Re(l_jk) and +Re(l_ik) Im(l_jk) for the imaginary
part, and the division by l_jj > 0 keeping the sign. By `solve_triangular.md`'s Lemma Zs the sign is the rounding's
where a term is nonzero, else -0 where every term is -0 (toward -inf: where
any is). It needs only which entries of rows i and j left of column j are
zero and their signs; a nonzero entry's sign is its rounded value's (a
correct rounding keeps it), so the reference sets these signs once the factor
is decided, column by column. With `upper`, U is U's own recurrence on A's
upper triangle, u_ij = (a_ij - sum_(k<i) conj(u_ki) u_kj) / u_ii, the
imaginary part's terms Im(a_ij), -Re(u_ki) Im(u_kj) and +Im(u_ki) Re(u_kj).
The kernel holds L = U^H and reads A's upper triangle conjugated, so these
are the lower step's imaginary terms negated, and Im(u_ij) = -Im(l_ji): by
Lemma Zs, l_ji's imaginary zero takes the rule with the rounding's sign
reversed and the two zero-term rules exchanged. Real parts take the lower
rule, as transposition alone relates them. L's upper triangle and U's
lower one are +0 in both parts, as PyTorch's factors; a diagonal's
imaginary part, the zero of a real root, is +0 in every rounding mode, as
LAPACK stores the real root. With `upper` the kernel holds these
imaginary zeros as -0, U^H's, so that U's are +0.

**Short exact values.** An interval holding a value of 128 bits or fewer
is never decided by a rung, so where the exact value is short no rung
decides it:

- Exact by structure: a row j whose pattern has no entry left of the
  diagonal has l_jk = 0 for k < j, so its pivot is a_jj exactly and
  l_jj = sqrt(a_jj), rounded by Lemma R before any enclosure, where every
  such pivot is positive (else the definiteness procedure names the minor).
  With the structural zeros this decides every diagonal matrix without
  arithmetic.
- The whole check: after a rung, an element whose interval holds exactly one
  value of 128 bits or fewer and not 0 (lo rounded up to 128 bits equals hi
  rounded down) has that value as its candidate, and one whose interval
  holds 0 has 0. Where every element has a candidate, the candidate C is
  checked exactly: C C^H = A on the lower triangle, with C lower and its
  diagonal real and positive. A has one such factor (uniqueness of the
  Cholesky factor), so C = L, and every open element is its candidate,
  rounded once.
- Otherwise candidates take no route of their own (a near-short value can
  stay one for several rungs): every open column is priced as above, and the
  candidates serve only the whole check.

 Write the leading block of order k + 1 as
A_(k+1) = [[A_k, v], [v^H, a]] with A_k positive definite. Then

    A_(k+1) = [[I, 0], [v^H A_k^-1, 1]] [[A_k, 0], [0, p]] [[I, A_k^-1 v], [0, 1]],
    p = a - v^H A_k^-1 v,

a congruence, so A_(k+1) is positive definite exactly when p > 0, and
D_(k+1) = D_k p: the first leading minor that is not positive is the first
k + 1 whose pivot p is not positive. With L the exact factor of A_k,
v^H A_k^-1 v = |L^-1 v|**2 (the 2-norm).

**The pivot's enclosure.** Let the block A_k be enclosed: L~ and W from step
1 and rad with |L - L~| <= rad. Take x~ ~ W v. With x = L^-1 v,

    x - x~ = L^-1 (v - L~ x~ - (L - L~) x~),
    |x - x~| <= Zb (|v - L~ x~| + rad |x~|),

for Zb >= |L'^-1| over every L' with |L' - L~| <= rad (`matrices.c`'s
inverse bound with the box, as the backward's gradient enclosure takes it),
the magnitudes |re| + |im| (submultiplicative: |a b| <= |a| |b|). So each part
of each x_i lies within e_i of x~_i's, and |x|**2 lies in the sum of those
intervals' squares: p's interval is a minus it.

**The p-adic solve.** Where p's interval holds 0, A_k y = v is solved
exactly. Scaled by 2**-E to integers (the block, v, and a together, so y is
unchanged and p's sign kept), a complex block in its real form
[[Re, -Im], [Im, Re]] (order 2k, with v's parts), M y = b is solved by Dixon's
lifting:

- an LU of M modulo a prime P just below 2**62, the next prime down replacing
  one that divides det M;
- digits x_s = M^-1 r_s mod P and exact integer residuals
  r_(s+1) = (r_s - M x_s) / P from r_0 = b, so that M (sum x_s P**s) = b
  mod P**t after t digits;
- y_i = num_i / den is a ratio with |num_i| <= N and den <= D for the
  Hadamard bounds D = prod_j ||M_j|| >= |det M| and
  N = prod_j max(||M_j||, ||b||) >= every Cramer numerator. Once
  P**t > 2 N D such a ratio is the only one congruent to the lifted value
  (Wang), and extended Euclid finds it. One denominator serves the whole
  vector, extended only where a component needs it.
- The result is checked exactly, M num = den b on integers. A check that
  fails lifts further, and an error is reported rather than an unchecked
  value used.

Then den p = a den - Re(v^H num) decides p's sign exactly.

**The definiteness procedure.** Where the first enclosure of the whole
matrix fails before A is known to be positive definite, a procedure with
state (q, L) decides it: q the order of the leading block proven positive
definite (0 at first), L the limbs (four at first).

1. The approximate factor of the Schur complement past q (A11's approximate
   inverse at L limbs) gives the first doubtful pivot k: not positive, or
   below 2**-150 of its a_kk. Pivots past an exact zero are noise, so they
   are always recomputed from the Schur complement at the current q. With
   none, the whole matrix's enclosure runs at 2 L limbs; where it holds, A is
   positive definite and its elements are decided at that L.
2. The leading block of order k is enclosed at L limbs, or failing that the
   largest order m between q and k whose block encloses (bisection). Its
   enclosure proves it positive definite, so q becomes m. Where nothing
   above q encloses, L doubles and step 1 repeats from q.
3. The pivot after the block of order m is decided by its enclosure. Where
   that holds 0, the p-adic solve decides it. A pivot that is not positive
   names the minor m + 1; a positive one sets q to m + 1, and step 1 repeats.
4. At the cap of 32 limbs, each remaining pivot is decided in turn, by its
   enclosure where its block encloses, else exactly.

Each verdict is proven (an enclosure or exact integers), and q or the
answer advances at each step past the cap, so the procedure ends. The
scan only chooses where to look: a wrong guess costs time, never a wrong
verdict.

**Non-finite inputs and other matrices.** A non-finite entry in the read
triangle makes the whole factor NaN, as for matrix_exp. A finite matrix that
is not positive definite has no factor: `cholesky` raises ValueError naming
the first leading minor that is not positive, found by the definiteness
procedure. The backward decides definiteness by the same procedure.

## The check: `covers()`

Each element l'_ij (i >= j) of an implementation's output is one step
(`foundations.md`, Recurrences checked by their steps): start value a_ij,
products l'_ik conj(l'_jk) for k < j, and a quotient by l'_jj (i > j) or a
root (i = j). Its residual is computed exactly from A and the output. The
quotient's bound is the largest of Lemma Rc's three: a division, the rounded
reciprocal of l'_jj, and a reciprocal root of the pivot sum within c = `ulps`
ulps, default 1 (MKL multiplies by such a root, up to 0.87 ulps from
1 / sqrt(a_jj) in float32, rather than by fl(1 / l'_jj)).
`covers()` is true for a finite element within Lemma Rc's bound under the
standard, with the terms for flush, for inputs given as results, and for a
wider compute format. A non-finite element, or one whose step reads one, is
judged by the forward bound's range and flags. A complex step's parts are real
sums of 2j + 1 terms, and the diagonal is real.

A part of an earlier result that may be infinite or NaN carries infinite
radius in both checks. The finite residual estimate cannot constrain a step
that reads it. The forward bound then allows every value in the computed
parts of that matrix. An actual or possible non-finite input in the read
triangle also allows the whole factor to be NaN, so even the unused triangle
and the imaginary parts of the diagonal admit NaN alongside their ordinary
zero. These positions never need any other value. Failure of the finite
forward estimate alone does not admit NaN there. The input scan excludes
both the unread triangle and the imaginary parts of the diagonal.

**Every correct implementation is covered.** Left-looking, right-looking,
blocked (partial sums of the updates stored in C), and recursive Cholesky all
compute each l'_ij from a_ij and the products of their own earlier outputs, by
some order of additions, then a quotient or a root: a step in Lemma Rc's sense
for every element. []

## The tolerance

Lemma Fb (Cholesky) with B the steps' bounds (the quotient's as in the check), Z >= |L^-1| from the reference's
enclosure, and two passes; the tolerance is (1 + e) |L| W* widened by the final
rounding to O. Where the test h((1 + e) W*) < (1 + e) W* fails for every e
tried, the bound is infinite. An output every element of which is covered lies inside it; a single covered
element need not.

## The normal answer

Column by column, index order from a_ij, each product rounded to C and then
added, the diagonal's root correctly rounded in C, the others divided by it,
each rounding to nearest even in C, then each element rounded to O. For
complex values the diagonal is a_jj's real part less l_re**2 and then
l_im**2 for each k; below it, with a = l_ik and b = l_jk, Re -= a_re b_re,
Re -= a_im b_im, Im -= a_im b_re, Im += a_re b_im, each product rounded and
then added, and each part is divided by the (real) diagonal. With `upper`,
U's own step: Im(u_ij) from Im(a_ij), then Im -= Re(u_ki) Im(u_kj) and
Im += Im(u_ki) Re(u_kj) for each k. On the conjugated triangle these are
the lower step's imaginary terms negated, so the kernel computes the lower
step from -a_im with the terms negated and negates its quotient: negation is
exact and rounding to nearest is symmetric, so this rounds U's step
exactly.

## The backward

With the output gradient gL (only its lower triangle counts), PyTorch
computes from its saved factor L

    M = tril(L^H gL),   M2 = Phi*(M) = (M + tril(M, -1)^H) / 2,   grad_A = L^-H M2 L^-1,

by a matmul, the half-sum, and two triangular solves. For real values M2 and
grad_A are symmetric. For complex ones M2's diagonal is M's halved, which
need not be real, so grad_A is not Hermitian in general and each of its
elements is its own value. With `upper`, the lower forms are L = U^H and
gL = gU^H, and grad_A is returned as computed.

**Reference.** With the exact factor written as L = U S, U from the
fraction-free elimination of A 2**-E (Bareiss: U lower, U_mm = D_m the
leading minors, D_0 = 1) and S = diag(s_m), s_m = sqrt(2**E / (D_m D_(m-1))),
put v_m = 2**E D_m D_(m-1) (a positive dyadic) and T = tril(U^H gL) (dyadic).
Then M's (k, l) entry is s_k T_kl, M2's is s_max(k,l) T'_kl / 2 with
T'_kl = T_kl (k >= l) or conj(T_lk) (k < l), and, with V = U^-1 (rational),

    grad_A = V^H S^-1 M2 S^-1 V,   (S^-1 M2 S^-1)_kl = T'_kl / (2 s_min(k,l)).

Since 1 / s_m = sqrt(v_m) 2**-E,

    grad_A[i, j] = sum_m a_m sqrt(v_m),
    a_m = 2**(-E-1) sum_(min(k,l) = m) conj(V_ki) T'_kl V_lj,

a rational multiple of square roots of positive dyadics per part, which
`foundations.md`'s Sums of square roots decides with no cap (`rootsum.c`):
by the classes of the v_m, the value is 0, a single root rounded by Lemma R,
or irrational and decided by its enclosure at growing precision.

**Short exact gradients.** The backward's elements of 128 bits or fewer
are found the same way:

- A block of its own: where row and column k of A are zero off the diagonal,
  L and L^-1 are block diagonal with l_kk = sqrt(a_kk), M2_kk = l_kk gL_kk / 2,
  and grad_kk = M2_kk / a_kk = gL_kk / (2 sqrt(a_kk)): each part the signed
  root of gL**2 / (4 a_kk), rounded by Lemma R before any rung.
- The whole check: with the factor's candidate C (as above) and the
  gradient's G (each element's unique short value, or 0), where both are
  complete, C C^H = A (so C = L) and C^H G C = Phi*(tril(C^H gL)) exactly
  give G = L^-H M2 L^-1 (C is invertible), so G is the gradient.
- Otherwise an element is a confirmed candidate where every part was a short
  candidate (or held 0, the candidate 0) with the same value at the
  previous rung too. The confirmed candidates take the exact path where the
  summed price of their groups (from grad_exact's measured cost, by the
  group's order and the width of its integers) lies below the next rung;
  else they climb. Past the last rung everything open goes exact. The path
  runs per block of A's pattern: L and L^-1 are block diagonal over the connected
  components of A's nonzero graph, so G_ij involves only the blocks of i and
  j, and the exact path below runs on the submatrix of those two blocks.

Before that, an enclosure decides nearly every element: from the forward's
L~ and radius (|L - L~| <= rad), an approximate inverse W of L~ with
Z >= |L'^-1| for every L' in that box (Z = |W| + v / (1 - q) with |E| taking
rad |W| more), G~ = W^H M2(L~) W, and the exact R0 = M2(L~) - L~^H G~ L~.
For the exact L, grad_A - G~ = L^-H (M2(L) - L^H G~ L) L^-1, and

    |M2(L) - L^H G~ L| <= |R0| + Phi|(tril(rad^T |gL|)) + rad^T |G~| |L~|
                          + |L~|^T |G~| rad + rad^T |G~| rad = Rg

(Phi| is Phi* on magnitudes), so |grad_A - G~| <= Z^T Rg Z. An element whose
interval decides its rounding, and holds no value of 128 bits, is rounded;
the precision grows to a cap, and the exact path takes the rest.

**Exact zeros by structure.** A part outside the pattern of
Li^H M2 Li is an exact zero, with Li the pattern of L^-1 (L's elimination
pattern, closed under substitution) and M2's that of Phi*(tril(L^H gL)); and
for complex values whose inputs' imaginary parts are all zero the gradient
is real (`foundations.md`, Exact zeros by structure). These are written
first: no enclosure can decide a zero.

**The check.** On the implementation's own factor (`L=`; `covers()` raises
`TypeError` without it), Q = L^H grad_A L - M2, M2 from L and gL, is
enclosed by interval products of 106-bit midpoints; an element whose
enclosure is not decided against the bound gets its exact Q. With magnitudes
|x| = |re| + |im|, u and eta the compute format's (eta = 2**(emin - p), or
2**emin with flush), g = gamma(kk) (kk = n + 6 real, 2 n + 12 complex: a
solve step's sums, and its quotient by the diagonal by any of division, a
reciprocal, or a complex quotient by a value with zero imaginary part), and
g <= 1/2:

    E1 = gamma(k1) tril(|L|^T |gL|) + k1 eta     (k1 = n real, 2 n complex)
    dM = Phi|(E1) + u (|M2| + Phi|(E1)) + eta
    Zb = ((1 + g) |grad_A| |L| + e4) / (1 - g)
    |Q| <= |L|^T (g (Zb + |grad_A| |L|) + e4) + g (|M2| + dM + |L|^T Zb) + e3 + dM,

e3 and e4 the solves' absolute parts, (kk + 2 max |L|) eta, plus with flush
2**emin times grad_A's row sums (e4) and Zb's column sums (e3) for values
below 2**emin read as zero. With flush E1 also takes
n (max |gL| + max |L|) 2**emin. *Proof:* the matmul's sums of k1 real
terms give |M^ - M| <= E1 in any order (Lemma A with its eta terms), and the
half-sum is one rounding of a halving, so |M2^ - M2| <= dM. Z^ =
solve(L^H, M2^) and grad_A = solve-right(Z^, L) are triangular solves whose
residuals Lemma Rc bounds in any order by magnitudes:
|L^H Z^ - M2^| <= g (|M2^| + |L^H| |Z^|) + e3 and
|grad_A L - Z^| <= g (|Z^| + |grad_A| |L|) + e4, which gives |Z^| <= Zb
(1 / (1 - g) <= 1 + 2 g). Then
L^H grad_A L - M2 = L^H (grad_A L - Z^) + (L^H Z^ - M2^) + (M2^ - M2). []
The intermediate values are not outputs, so the bound takes them by
magnitude, the same under both standards. It is loose: PyTorch's gradients
use 1% of it (n = 64 and 256, every device), and one element 0.4% off is
not detected at n = 64, while a wrong formula (M2's diagonal not halved)
is. A diagonal entry whose reciprocal is below 2**emin, or a non-finite
value, leaves the element to the tolerance's flags. A `grad` given as an
earlier result adds Phi|(tril(|L|^T rho_g)). If a read part of the gradient
may be non-finite, its infinite radius leaves the matrix to the unbounded
forward estimate, which includes the all-NaN gradient. A wider compute format adds
|L|^T delta(grad_A) |L|, delta(v) = u_O |v| / (1 - u_O) + eta_O.

**The tolerance.** An implementation's factor L' lies within the forward's
tolerance of the reference's Lr, a box |L' - Lr| <= rad, and its gradient G'
passes the check: |L'^H G' L' - M2(L')| <= B(|L'|, |G'|), B the check's
bound. The enclosure above with Lr and this rad (and gL's radii, if any)
gives G~ and E with |G(L') - G~| <= E over the box, and Z. Then
G' - G(L') = L'^-H Q L'^-1 gives |G' - G(L')| <= delta with

    delta <= Z^T B(|Lr| + rad, |G~| + E + delta) Z = c + K delta,

affine with nonnegative K and a positive c. A vector e with
c + K e <= e has K e < e, so the spectral radius of K is below 1 and
delta <= (I - K)^-1 c <= e. Rounds from 0 and a test at (1 + 2**-8) e
find such an e; each part's interval G~ +- (E + e) then goes through the
final rounding. An output every element of which is covered lies inside it;
a single covered element need not. It is wide: a median of
4e5 ulps for float32 at n = 64, 4e7 for complex64; where no such e is found
(or the forward's bound is unbounded) the range is unbounded.

**Normal answer.** PyTorch's formula stage by stage, each stage the normal
answer of the operation PyTorch calls, computed in the compute format C and
its output rounded to the output format O by the call's rounding and
overflow, each stage reading the one before, on the lower
forms (U^H and gU^H with `upper`): L is the forward's normal answer on A's
normal values (the L that `L=` gives is not read, so the answer emulates the
whole chain); M = tril(L^H gL) is matmul's normal answer (Lemma E), gL read
in its lower triangle only, +0 above the diagonal; S = M + tril(M, -1)^H is
add's, each part's two terms summed exactly and rounded once to C; H = S / 2
is multiply's, each part times 1/2 rounded to C (PyTorch's complex 0.5
product differs from it only in the signs of zeros and where a part is not
finite); then Y = L^-H H and grad_A = Y L^-1 are solve_triangular's normal
answers (an upper system from its last row, each row's products from the
far end), grad_A in A's layout as PyTorch returns it. With no elements
grad_A is +0.

## cholesky_unblocked

`cholesky_unblocked(*, fma=True, reciprocal=True)` names one sequence:
column by column, index order from a_ij, fused (or rounded) products, the
diagonal's correctly rounded root, the others multiplied by fl(1 / l_jj) (or
divided by l_jj). It is what Accelerate, NVPL, and cuSOLVER compute for small
matrices (bit for bit at n = 4 and 16, float32 and float64). `run()`
evaluates it exactly; `covers()` uses Lemma Rc with its own index-order bound;
`tolerance()` is Lemma Fb with that bound.
