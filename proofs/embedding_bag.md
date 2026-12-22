# embedding_bag: proof

`exactref.embedding_bag` takes a table of rows, the row indexes of each bag, and a mode, and returns one row per
bag: the sum, the mean, or the maximum of the bag's rows, element by element. Each mode is one call of an
operation this library has, over the rows a view picks. This file proves that the reference is the exact value
rounded once, and that the tolerance is the called operation's.

## The bags

- The table is float16, bfloat16, float32, or float64, as PyTorch's; any other format raises TypeError.
- The indexes are a 2-D array, each row of which is one bag, or a flat array with offsets: bag b holds the
  indexes from offset b up to offset b + 1, and the last bag those up to the end. With `include_last_offset`
  the last offset is the end of the last bag and starts no bag, and it must equal the number of indexes, as
  PyTorch's documentation requires (ValueError otherwise; PyTorch's CPU sums to the end where it is less).
- Offsets start at 0, do not decrease, and do not pass the number of indexes, they are not given with 2-D indexes,
  and weights are given with the sum mode only. Otherwise each raises ValueError. PyTorch's CPU checks only that the
  first offset is 0 and the last at most the number of indexes; CUDA's and MPS's kernels check each bag's end
  against its start and against the number of indexes (CUDA as a device-side assert), and neither reads the first
  offset; the 2-D case and the weights' mode PyTorch rejects too. Two equal offsets give an empty bag.
- An index outside the table raises IndexError. The range check comes before `padding_idx` is applied, so a
  `padding_idx` outside the table is an error like any other index.
- An index equal to `padding_idx` is left out of its bag: it is in no sum, no count, and no maximum.
- A bag with no index left is empty.

`index_select` picks the table's rows that the bags name. It moves elements and computes nothing (`views.md`,
The position maps). A row that several bags name, or one bag names twice, is repeated, and a row no bag names is
dropped.

For a table that is an earlier result, each copy carries the table's bounds at the element it reads (`views.md`,
A view of a result). Two copies of one element are then two terms within the same bounds: the bounds of a bag
that names a row twice are valid, and do not use the fact that the two stored values are equal (`views.md`,
Permutations, and views that drop or repeat).

## The modes

Every statement is about one output element: one bag and one position along the row, with the bag's picked
elements x_1 .. x_n in the order the bag names them. Bags of one size are the batches of one call, so the bags
are grouped by n and each group is one call, as `scatter_add.md` groups its outputs (The contribution sum).

- **sum**: `sum` over the bag. The reference is the exact x_1 + ... + x_n rounded once, the terms enter exactly,
  and the tolerance under both standards is `sum.md`'s (sum is one matmul call; `foundations.md`, Lemma U: exact
  terms). The normal answer adds the rows in the order the bag names them.
- **sum with weights**: with a weight w_j for each index of the bag, one call of `matmul`: the row (x_1, .., x_n)
  times the column (w_1, .., w_n). The reference is the exact w_1 x_1 + ... + w_n x_n rounded once (`matmul.md`, The
  reference output), with no product rounded on the way. The model is matmul's: each product rounded to the compute
  format or fused into its addition, and the products accumulated (`matmul.md`, The tolerance, Model). So it holds a
  kernel that adds w_j x_j into a running sum either way: under `any_order`, and under the normal standard only
  where the kernel adds in index order or in lanes of 2 or 4. Weights are taken with sum only (ValueError otherwise,
  above) and must be in the table's format (TypeError otherwise, PyTorch's `checkSameType`).
- **mean**: `mean` over the bag. The reference is the exact sum divided by n, the number of indexes left in the
  bag, rounded once, and the model is the sum accumulated in the compute format and one true division by n
  (`mean.md`, The reference output and The model).
- **max**: `max` over the bag. The reference is the largest of x_1 .. x_n, a value of the table's format, with
  nothing rounded (`extrema.md`, The reference output). With exact inputs its tolerance is 0, and where the
  largest elements are zeros of both signs either zero is accepted. For a table that is an earlier result the
  bounds are `extrema.md`'s (The tolerance).

**An empty bag** gives an exact +0 at every element, in every mode, PyTorch's value. No operation is called for
it: its elements are exact constants joined with the other bags' results (`views.md`, Joins and exact
constants), with tolerance 0. `mean.md`'s rule for no elements (NaN) is that of `mean` called on nothing, which
does not happen here.

**The roundings.**

- sum, with or without weights: one call. The model's products (with weights), its accumulation in the compute
  format, then the output's rounding. The reference has one.
- mean: one call. The accumulation's, one division's, then the output's. The reference has one.
- max: none.

**Special cases.** They are the called operation's: a NaN or infinities of both signs among a bag's elements
give a NaN sum and a NaN mean (`sum.md`, `mean.md`).

**A NaN in a bag's maximum.** The reference is NaN wherever any of x_1 .. x_n is NaN, as `max` has it
(`extrema.md`, The reference output). The kernels measured do not test for NaN: PyTorch's CPU, CUDA, and MPS
kernels each return NaN only where the NaN is the bag's first element, and a number where it comes later
(PyTorch 2.15.0, CPU and CUDA). The definition's value there is NaN, so that number is a kernel's
deviation and is not covered.

**The mean's divisor in a narrow format.** PyTorch's CPU forward divides the bag's sum by the bag size cast to the
output's format (`EmbeddingBag.cpp`); CUDA's divides by the count in its accumulate type, float32 for 16-bit and
float32 tables (`EmbeddingBag.cu`), which `mean`'s model holds. `mean`'s model divides by the count, or by the count
as the compute format holds it (`mean.md`, The model), and the compute format of a 16-bit output is float32, which
holds every bag size up to 2**24. So where a 16-bit output's format does not hold the bag size, the CPU's divisor is
another number: in bfloat16 a bag of 257 rows is divided by 256. That is outside `mean`'s model. The definition's
value is the sum over 257, so that output is a kernel's deviation and is not covered.

On a 16-bit table the CPU kernel is outside the default even where F, the table's format, holds the bag size.
It accumulates the bag's sum in float32, stores that sum in F, and then divides in F: two roundings to F, where
`mean`'s model divides the float32 sum and rounds to F once. In float16, one bag of 1, 1 + 2 * 2**-10, and
1 + 3 * 2**-10 gives 1.0009765625 in the kernel, and the reference is 1.001953125. The default does not cover
it. What describes it is the chain `divide(sum(x), n)`, a `sum` stored in F and then a `divide`, each with its
own proof, the second taking the first as an earlier result (`foundations.md`, Results as inputs).

## The backward

The gradient of the table is one call of `scatter_add` (`scatter_add.md`) on a base of exact +0 in the table's
shape: each picked row's gradient is sent to the table row it was picked from. A table row picked c times
receives c contributions, and its element is their exact sum rounded once (`scatter_add.md`, The contribution
sum), with that call's tolerance: source order under the normal standard, and any order, which holds a kernel
that adds contributions as they arrive (`scatter_add.md`, The model). A kernel whose order is not source order
or lanes of 2 or 4, as PyTorch's CPU kernel's is after it sorts the indexes, is held under `any_order` only. A
CPU kernel on a 16-bit table adds each
contribution into the table row itself, so every partial sum is stored in the tensor's format F: that is the
call with `tolerance(compute=F)`, as `scatter_add.md` says for `index_add` (The model, 16-bit dtypes), and not
the default, which accumulates in float32. A row that is not picked, and an index left out as `padding_idx`,
receive nothing and keep the base's +0.

What is sent for a pick, with g the gradient of its bag's output:

- **sum**: g itself, a move.
- **max**: `max`'s gradient along the bag (`extrema.md`, Backward): g at the first largest element and 0 at the
  others, a move of g or an exact zero. For a table that is an earlier result it has that file's bounds, and
  `scatter_add` takes it with them (`scatter_add.md`, The model, Uncertain inputs).
- **sum with weights**: the table element's exact gradient is the sum over its picks of conj(w) g, a
  contribution sum with one coefficient per term where `scatter_add` has the one alpha: one product call whose
  row is the gradients sent to the element and whose column is their conjugated weights. The reference and the
  model are that call's (`matmul.md`, The reference output and The tolerance); on a 16-bit table a kernel that
  adds into the table row takes it with the compute format F, as the `scatter_add` call above does. The CPU kernel
  adds w g through the same axpy as the mean's backward below, which is that model's step (below). The
  gradient of a weight is the
  sum along the row of g times the conjugated picked element, one `matmul` call (`matmul.md`, Backward). The
  weight at an index left out as `padding_idx` does not enter the output, and its gradient is an exact 0.
- **mean**: g / n, with n the bag's count. The table element's exact gradient is the sum over its picks of the
  fractions g / n, rounded once; it is decided as `divide.md` decides a sum of fractions (The backward, Summing
  the copies). An exact zero sum is +0, and -0 when rounding toward -inf, as IEEE 754 signs an exact zero sum. The default model is one true division per pick (`mean.md`, The backward) and then the
  `scatter_add` call, which takes the quotients as earlier results with their bounds (`foundations.md`, Results
  as inputs). Its range is measured from the reference and widened to hold it (`foundations.md`, A chain's
  range holds the reference). Where no table row is picked twice, the model is the one division.

### embedding_bag_algorithm(reciprocal=True)

PyTorch's CPU backward for the mean does not divide: it multiplies g by a rounded reciprocal of the bag size
(`aten/src/ATen/native/EmbeddingBag.cpp`). A product with a rounded reciprocal is not a division, so it is not
in the default. The source has two readings of that reciprocal, and the method takes each as the kernel's own
sequence. F is the tensor's format and n the bag's count.

- **`path="dense"`** (`_embedding_bag_dense_backward_cpu_sum_mean`), PyTorch's `sparse=False`. The scale is 1 / n
  computed in float64, then cast into F, and the kernel adds scale times g into the table row. The cast goes through
  `held`, a format or a sequence of formats, as `multiply.md`'s Held scalars takes them. On a 16-bit table its
  default is the ARM CPUs' cast (`(scalar_t)scale`, `foundations.md`, How a number reaches a 16-bit
  type): ("float32", F) for bfloat16 and F alone for float16, and otherwise F. The x86 CPU's float16 cast is
  `held=("float32", "float16")` (n = 8283: r is 0x1.fa4p-14 directly and 0x1.fa8p-14 through float32):

      r = fl_F(fl_Hm(... fl_H1(fl_64(1 / n)))),

  each rounding to nearest even. Where float16 and bfloat16 values are built from a float, the sequence is float32
  and then F: in float16, n = 8283 gives 0.0001207590103 that way. A table element's gradient is the sum over its
  picks of r g: one product call whose row is the gradients sent to the element and whose column is their r, with
  matmul's model (each product rounded to the compute format or fused into its addition, and the products
  accumulated: `matmul.md`, The tolerance). The kernel's loop is y[i] += a x[i] with y the table row, in F, so for a
  16-bit table each partial sum is stored in F and the call is taken with the compute format F, as `scatter_add.md`
  says for `index_add` (The model, 16-bit dtypes). The step is that model's: cpublas's axpy runs `y[i] += a * x[i]`
  with y of the 16-bit type F and a x a float32 product, and the only `+=` with F on its left takes an F, so the
  product is first rounded to F and then F + F is formed in float32 and rounded to F (`BlasKernel.cpp`; `Half.h`,
  `BFloat16.h`). A product of two values of F (the scale a is already a value of F, `(scalar_t)scale`), rounded
  through float32 to F, is fl_F(a x), and the sum of two values of F rounded through float32 to F is fl_F(y + fl_F(a
  x)) (24 >= 2 p_F + 2): matmul's model's second option with the compute format F, proven. The kernel's order after
  its sort is not a named order, so the call holds it under `any_order`, and under the normal standard only where
  that order is index order or lanes of 2 or 4. In float16, three bags of size 2 that each pick one row, with g = 2,
  2**-10, and 2**-10, send 1, 2**-11, and 2**-11: the exact sum is 1 + 2**-10, a value of float16, and added in that
  order the kernel gives 1.0, since each addition of 2**-11 to 1 is a tie that rounds to 1. The order is the
  kernel's: it sorts the indexes first, and not stably, so the picks of one row need not be added in the order the
  bags name them.
- **`path="sparse"`** (`apply_bag_size_backward`), PyTorch's `sparse=True`. The count is first cast to F, through
  float32 as `foundations.md`, How a number reaches a 16-bit type, has it for an integer, and the
  reciprocal is computed in F:

      r = fl_F(1 / fl_F(fl_32(n))) in the 16-bit formats, fl_F(1 / fl_F(n)) in float32 and float64,

  so in bfloat16, n = 257 is read as 256 and r is 0.00390625. Each pick's gradient is `multiply(g, r)`, stored
  in F, and the `scatter_add` call takes those products as earlier results with their bounds (`foundations.md`,
  Results as inputs). PyTorch returns a sparse tensor of those products here; the `scatter_add` step stands for
  the later coalesce, which adds the entries of one row. The coalesce's source was not read. If it adds the
  values in the tensor's format, the dense bullet's sentence on the compute format F applies to it. Until it is
  read, a 16-bit table's coalesced gradient is not shown to be held.

In both, each r is known exactly: it is computed once per bag, by the formats' codecs. So the interval before
the final rounding comes from the method's own steps, and the bounds are measured from the default's reference,
the exact sum of the g / n, by Lemma 3, which holds for any reference: the tolerance holds the reciprocal's
rounding, and the range need not hold the reference. A named method's range is not widened (`foundations.md`, A
chain's range holds the reference). The CUDA and MPS backward kernels were not read, and are not shown to be in
either model.

*Where the two paths hold one r.* Let the dense cast be direct (no format between float64 and F), let F have at
most 24 bits of precision, and let F hold n. Then fl_F(n) = n, so the sparse r is fl_F(1 / n), and the dense r,
fl_F(fl_64(1 / n)), equals it. *Proof.* The two can differ only where fl_64(1 / n) is a midpoint M of two
values of F that 1 / n is not. Write n = a 2**k with a odd, a < 2**24 since F holds n, and M = j 2**-t with j
odd, j < 2**25. Then n M = a j 2**-u for an integer u. If a j = 1, n is a power of two and 1 / n is a value of
F, rounded by nothing. Otherwise a j is odd and above 1, so it is no power of two, and 1 - n M is a nonzero
integer over 2**u: |1 - n M| >= 2**-u. The rounding to float64 moves 1 / n by at most 2**-53 of itself, so
n M >= 1 / 2, and 2**u = a j / (n M) <= 2 a j < 2**50. That gives |1 - n M| > 2**-50, more than that rounding
can move it. []

An empty bag's output is a constant, so its gradient reaches nothing.
