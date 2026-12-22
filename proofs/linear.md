# linear: proof

`exactref.linear(x, weight, bias)` is x @ weight^T + bias: for a weight of shape (out, in), each output element
is the sum over k of x_k weight_jk, plus bias_j. It is one call of `exactref.gemm`:

    gemm(A = x, B = weight^T, C = bias, alpha = 1, beta = 1),

and without a bias the same call with beta = 0. weight^T is the transpose view of the weight. It adds no rounding
and no format of its own.

- **The view** swaps the weight's two axes and keeps every element once (`views.md`, Permutations, and views that
  drop or repeat). For a weight that is an earlier result it carries the weight's bounds.
- **`gemm`** proves the reference output (the exact bias_j + sum of products, rounded once: `gemm.md`, The exact
  and the reference output), the tolerance under both standards (The tolerance, Lemma Gm), the named algorithm
  (Tensor cores), earlier results as inputs (Results as inputs), and the normal answer (The normal answer). x
  with more than two dimensions is batched, and a 1-D x is promoted, as `gemm.md`, What gemm returns, says.

**The roundings.** One call: gemm's model with alpha = 1 and beta = 1, so neither scaling rounds (`gemm.md`, The
model, steps 2 and 3). The roundings are the products' (each rounded to the compute format or fused), the
additions of one tree that holds the products and the bias, and the output's. The reference has one rounding.

**Where the bias joins.** The model lets beta c join the sum at any node (`gemm.md`, The model, step 4). So it
holds both ways an implementation composes this operation:

- the bias as the accumulator's start, with the products added to it (a matrix product with an addend);
- the matrix product first, its sum rounded to the compute format, and the bias added after: the bias joined at
  the root.

PyTorch's fallback path (`Linear.cpp`) is `matmul` and then `add_`. It runs with a bias and an input that is not 2-D
(1-D included) where the bias is not fusable (neither 1-D nor squeezing to 1-D, or not contiguous) or the input is
not contiguous (with the flattening setting off). Its matmul stores the product in the output's format. That is the
second way only where the output's format is the compute format (float32 and float64). In float16 and bfloat16 it is
a chain of two calls, outside the default: with P = 1 * 1 + 1 * (2**-11 + 2**-20) and a bias of -1 in float16 it
gives 2**-10, where the reference 2**-11 + 2**-20 is a float16 value and the default's tolerance is 1 ulp (2**-21):
the kernel is 1,022 ulps from the reference, 1,021 past the bound.

**Without a bias** the element has alpha = 1 and no beta c, so it has matmul's bounds, the root's rounding
included (`gemm.md`, An identity epilogue). A bias is not read then (`gemm.md`, What gemm returns, Unused
inputs).

**Special cases.** gemm's (`gemm.md`, The exact and the reference output, Special values): the products and
their sum by matmul's rule, then the IEEE sum with the bias.

## The backward

`gemm`'s (`gemm.md`, Backward) with alpha = 1 and beta = 1:

- grad_x = grad @ conj(weight), which is grad @ B^H for B = weight^T;
- the gradient of weight^T is x^H @ grad, and the weight's is its transpose, which keeps every element once
  (`views.md`, A view of a result);
- grad_bias = grad, summed over the copies broadcasting made of the bias.

Each element is one exact value rounded once, with gemm's tolerance for it.
