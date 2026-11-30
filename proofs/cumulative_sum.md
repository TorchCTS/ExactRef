# cumulative_sum: proof

`exactref.cumulative_sum(x, axis)` is the running sum along an axis. This
file proves that every prefix's reference output is its exact sum rounded
once, and that `tolerance()` bounds every correct implementation.

Every statement below is about one line along the axis, x_1 .. x_n, and
its prefixes S_j = x_1 + ... + x_j. The compute format is C with precision
p, and the output format is O.

## The reference output

The inputs are values of a binary format, so each S_j is an exact binary
value, formed in one pass by exact additions (`csrc/running.c`). Each is
rounded once to O, in every rounding mode, and `exact` holds it
(`foundations.md`, The exact output).

- **Zero.** A prefix is a reduction, so an exact zero is +0 (-0 when
  rounding toward -inf), as `sum.md` has it; PyTorch starts from +0.
- **Non-finite values** follow IEEE arithmetic along the line: from a NaN
  on, NaN; from an infinity on, that infinity, until one of the other sign
  makes NaN.
- **Integer and bool inputs** are summed in int64, as PyTorch sums them.
  The prefix is exact, and it wraps unless `overflow` says otherwise.
- **Complex inputs.** The real and the imaginary parts are two running
  sums.

## The model

One running sum in C, rounded after each addition, in index order:

    acc_1 = x_1,    acc_j = fl_C(acc_(j-1) + x_j),

and each output is acc_j rounded to O. Any rounding may be left out. A
running sum's normal standard is index order only (the scope's Normal
accumulation): the prefixes share their partial sums, so lanes would change
which sums exist.

**The bound.** Let E_j bound |acc_j - S_j|. E_1 = 0: the first addition is
to zero, which is exact. For j > 1 the value before the rounding,
acc_(j-1) + x_j, lies within E_(j-1) of S_j, so by `foundations.md`,
Lemma 1,

    E_j = E_(j-1) + half a unit in the last place of C at |S_j| + E_(j-1),

each E rounded upward. So every implementation's value before its final
rounding lies in [S_j - E_j, S_j + E_j], which contains S_j, and Lemma 3
gives each prefix's finite range, tolerance, and flags. The bound uses the
line's own partial sums, so it is as tight as one rounding per addition
allows; later prefixes have larger tolerances.

- **A compute format that does not hold the inputs** rounds each element
  first: E_j gains half a unit at |x_j|, and the first addition rounds too.
- **Overflow.** Where |S_j| + E_j reaches C's overflow threshold the
  running sum may be an infinity, and every later prefix depends on it:
  from there on the line has no bound, and every flag is set. The same
  holds from an element that C does not hold and whose magnitude reaches
  the threshold: its own rounding may be an infinity.
- **Flush to zero.** A running sum below C's smallest normal value may be
  given as zero: E_j gains that value there. An element below its read
  threshold (`foundations.md`, Flush to zero between formats, R1)
  may be read as zero, or rounded to one where C does not hold it: E_j
  gains |x_j| for it.
- **A wider accumulator.** PyTorch's CPU kernel keeps a float32 running sum
  in float64 and rounds each prefix to float32. That is this model with
  C = float64, `tolerance(compute="float64")`.

**Any order.** With `standard="any_order"` each prefix is its own sum of j
terms added in any order, as a parallel scan computes it. By
`foundations.md`, Lemma 2, with D = j - 1 roundings on a term's path,

    |acc_j - S_j| <= gamma(D) (|x_1| + ... + |x_j|),    gamma(D) = D u / (1 - D u),

u = 2**-p, plus (2 D + 1) 2**emin (1 + gamma(D)) with flush. Where C does
not hold the inputs, each element is rounded first, so D = j, and without
flush the bound gains D 2**(emin - p) (1 + gamma(D)) for elements rounded to
a subnormal value. The bound used is the larger of this and E_j, since index
order is one of the orders. Where D u >= 1 there is no bound. Where the
prefix's interval under this bound reaches C's overflow threshold on a side,
some order's last addition may overflow there, and that side's infinity is
flagged for the prefix (`foundations.md`, Lemma A); the later prefixes are
their own sums and keep their bounds.

**Uncertain inputs.** For elements within radii r_i of their midpoints, the
exact prefix moves by at most R_j = r_1 + ... + r_j, and the values that
enter each rounding by as much: R_j joins the magnitude in each half unit
and the interval's two ends, and the radii join the any-order mass
(`foundations.md`, Results as inputs). From an element whose stored value
may be non-finite, or has no bound, the line has no bound.

## The normal answer

The model with every rounding made, to nearest even, starting from +0:
acc_j = fl_C(acc_(j-1) + x_j), each rounded to O, with each element rounded
to C first where C does not hold it. It is one of the model's
implementations. With C = float64 for float32 inputs it is PyTorch's CPU
output bit for bit.

## The backward

With the output gradient g, grad_x_i = g_i + ... + g_n: the running sum of
g taken from the far end of the line. So it is this operation on the
reversed line, and its reference, tolerance, and normal answer are the
proofs above with the order reversed. PyTorch computes it as a flip, a
cumsum, and a flip.
