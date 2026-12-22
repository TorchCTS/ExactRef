# ExactRef

[![PyPI](https://img.shields.io/pypi/v/exactref)](https://pypi.org/project/exactref/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/exactref/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/TorchCTS/ExactRef/blob/main/LICENSE)

Exact reference answers, with proven error bounds, for testing numerical code.

When a kernel's output differs from a reference computed in float64, is that a bug, or ordinary rounding? ExactRef
answers per element. For an operation and its inputs, it computes the exact answer, rounds it once to the output format,
and gives a tolerance: how far the output of a correct finite-precision implementation can be from that answer, on
those inputs. An output beyond the tolerance cannot come from a correct implementation. When you know how your kernel
adds, ExactRef can also emulate that exact sequence of roundings, so you can check its output bit for bit.

- Documentation: https://exactref.ai
- Source and bug reports: https://github.com/TorchCTS/ExactRef
- Proofs of every guarantee: https://github.com/TorchCTS/ExactRef/tree/main/proofs

## Install

```bash
pip install exactref
```

ExactRef needs CPython 3.10 or newer with the GIL (free-threaded builds are not supported) and has no dependencies:
its arithmetic is its own C extension. NumPy and PyTorch are not needed, but ExactRef reads their arrays and tensors
directly when you have them, as well as Python lists and any object with the buffer protocol.

## Quick start

A sum where the order of additions matters:

```python
>>> import exactref as er
>>> r = er.sum(er.asarray([1e16, 1.0, -1e16], "float64"))
>>> r.rounded.tolist()      # the exact sum, rounded once to float64
1.0
>>> r.normal().tolist()     # what adding in index order in float64 gives
0.0
>>> r.tolerance().tolist()  # how far a correct float64 implementation can be from 1.0
1.110223024625157
```

The exact sum is 1.0. Adding left to right in float64 loses the 1.0 and gives 0.0, which is still correct: a correct
implementation can be up to 1.11 away. An implementation that returned 8.0 would not be.

Checking PyTorch's matrix product:

```python
import torch
import exactref as er

A, B = torch.randn(64, 256), torch.randn(256, 32)
r = er.matmul(A, B)
assert r.covers(A @ B).all()  # every element lies within the bounds every correct implementation meets
```

## What a check tells you

The tolerance describes an implementation that rounds only where the operation requires, such as each partial sum of
a matrix product and the final rounding to the output format, and that adds in an ordinary order: index order, or the
lanes of a SIMD loop. ExactRef calls this normal accumulation. Each output then falls into one of three cases:

- **Within `tolerance()`**: no worse than normal accumulation can be.
- **Beyond it, but within `tolerance(standard="any_order")`**: still correct, but worse than normal accumulation can
  be, for example from a poor order of additions.
- **Beyond the any-order tolerance**: no implementation that rounds only where the operation requires, without
  overflowing, could produce it.

`r.covers(output)` makes that judgment for every element at once, including infinities and NaN. A kernel that rounds
more than the operation requires, such as FlashAttention when it casts the attention weights to bfloat16, can fall
outside `tolerance()` without a bug. Describe such a kernel with a named algorithm (below), whose tolerance includes
its extra roundings.

Because the tolerance has to cover every correct implementation, it allows for all of a sum's roundings going the
same way. For a float32 dot product of 1024 random terms that is typically several hundred ulps of the result, while a
real library lands within a few percent of it. So `covers()` never rejects a correct implementation, and catches
gross and structural bugs, but a bug that adds a few dozen ulps can pass it. When you know the order your kernel adds
in, check it exactly instead.

## Checking exactly, when you know the order

ExactRef can emulate a specific sequence of roundings exactly. If your kernel adds the products of a matrix product
left to right in float32, its output must equal ExactRef's emulation bit for bit:

```python
import numpy as np
import exactref as er

rng = np.random.default_rng(0)
A = rng.standard_normal((8, 1024)).astype(np.float32)
B = rng.standard_normal((1024, 8)).astype(np.float32)


# Your kernel: each product rounded to float32, then added left to right in float32
def my_matmul(A, B):
    out = np.zeros((A.shape[0], B.shape[1]), np.float32)
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            acc = np.float32(0)
            for a, b in zip(A[i], B[:, j]):
                acc = acc + a * b
            out[i, j] = acc
    return out


C = my_matmul(A, B)

# ExactRef emulates that exact sequence of roundings
expected = er.linalg.products.matmul_sequential("float32", fma=False).run(A, B)
assert expected.tolist() == C.tolist()

# A one-ulp error passes the worst-case check, and the exact check catches it
C[3, 5] = np.nextafter(C[3, 5], np.float32(np.inf))
print(er.matmul(A, B).covers(C).all())   # True
print(expected.tolist() == C.tolist())   # False
```

The emulations available:

- `r.normal()` on any result that has a normal answer (see the table below): the operation in index order, with each
  product and each partial sum rounded to the compute format.
- The matmul named algorithms' `run()`, for example `matmul_sequential` (left to right), `matmul_pairwise` (a balanced
  tree), and `matmul_blocked` (left to right within blocks of a given size, then the block sums), each in an
  accumulator format you choose, with or without fused multiply-add (`fma`); and `matmul_exact_accumulation` (the
  exact sum, rounded once).

Use the exact check when you control or know the order of additions. Use `tolerance()` and `covers()` when you do not,
as with BLAS libraries, multithreaded kernels, and GPUs, whose orders vary.

## Reading a result

Every operation returns a `Result`:

```python
r = er.matmul(A, B)
r.rounded                 # the exact answer, correctly rounded once to the output format
r.exact                   # certified enclosures of the exact answer (an ExactArray)
r.exact.value((0, 1))     # Enclosure(midpoint, radius): the true value lies within radius of midpoint
r.guarantee               # "correctly_rounded"
r.tolerance()             # per element: max |implementation - r.rounded| over finite outputs, for normal accumulation
r.tolerance(standard="any_order")  # the same for any order of additions that does not overflow
r.tolerance("bfloat16")   # if implementations compute in bfloat16
r.tolerance(flush_to_zero=True)  # if they flush subnormals to zero
r.finite_range()          # (low, high): a range holding every finite output of a correct implementation
r.may_be("+inf")          # where the bounds allow +inf (or "-inf", "nan")
r.covers(output)          # where output lies within the bounds; a correct implementation always does
r.normal()                # the output of normal accumulation in index order (computed when asked for)
r.boundaries              # the operation's rounding boundaries
```

Where an overflow is possible, `may_be()` tells you which infinities or NaN a correct implementation may produce, and
it errs on the side of yes. An infinite tolerance marks an element with no bound at all, and a NaN tolerance an element
whose exact answer is not finite. For complex outputs, `tolerance()` is complex128 with one bound per part, and
`may_be()` and `covers()` have a last axis of 2: the real part and the imaginary part.

## Operations

| Operation | Shortcut | Inputs | Backward | `normal()` |
|---|---|---|---|---|
| `linalg.products.matmul` | `er.matmul` | real, complex, integer | yes | yes |
| `linalg.products.gemm` (`beta C + alpha A @ B`) | `er.gemm` | real, complex, integer | yes | yes |
| `linalg.products.dot`, `vecdot`, `tensordot` | `er.dot`, `er.vecdot`, `er.tensordot` | real, complex, integer | yes | yes |
| `linalg.products.outer`, `kron` | `er.outer`, `er.kron` | real, complex, integer | yes | yes |
| `linalg.products.trace` | `er.trace` | real, complex, integer, bool | yes | yes |
| `arithmetic.basic.add`, `arithmetic.basic.multiply` | `er.add`, `er.multiply` | real, complex, integer | yes | yes |
| `arithmetic.basic.subtract` | `er.subtract` | real, complex, integer | yes | yes |
| `arithmetic.basic.square` | `er.square` | real, complex, integer | yes | yes |
| `arithmetic.basic.negative` | `er.negative` | real, complex, integer | yes | yes |
| `arithmetic.sign.abs`, `sign` | `er.abs`, `er.sign` | real, integer | yes | yes |
| `arithmetic.sign.copysign` | `er.copysign` | real, integer, bool | yes | yes |
| `arithmetic.sign.heaviside` | `er.heaviside` | real, integer | no | yes |
| `arithmetic.sign.fdim` | `er.fdim` | real, integer | yes | yes |
| `arithmetic.minmax.maximum`, `minimum`, `fmax`, `fmin`, `clip` | `er.maximum`, `er.minimum`, `er.fmax`, `er.fmin`, `er.clip` | real, integer, bool | yes | yes |
| `comparison.classification.signbit` | `er.signbit` | real, integer | no | yes |
| `rounding.integer.floor`, `ceil`, `trunc`, `round` (and `decimals`), `round_half_away_from_zero` | `er.floor`, `er.ceil`, `er.trunc`, `er.round`, `er.round_half_away_from_zero` | real, integer | yes | yes |
| `rounding.integer.frac`, `modf` (outputs `fractional`, `integral`) | `er.frac`, `er.modf` | real, integer | yes | yes |
| `arithmetic.fused.squared_difference`, `fma` | `er.squared_difference`, `er.fma` | real, integer | yes | yes |
| `foundations.conversion.convert_float_format` | `er.convert_float_format` | real, complex | yes | yes |
| `foundations.conversion.int_to_float`, `int_to_int` | `er.int_to_float`, `er.int_to_int` | integer, bool | no | yes |
| `foundations.conversion.bool_conversion` | `er.bool_conversion` | real, complex, integer, bool | no | yes |
| `comparison.order.equal`, `not_equal` | `er.equal`, `er.not_equal` | real, complex, integer, bool | no | yes |
| `comparison.order.less`, `less_equal`, `greater`, `greater_equal`, `isunordered` | `er.less`, `er.less_equal`, `er.greater`, `er.greater_equal`, `er.isunordered` | real, integer, bool | no | yes |
| `comparison.classification.isnan`, `isinf`, `isfinite` | `er.isnan`, `er.isinf`, `er.isfinite` | real, complex, integer, bool | no | yes |
| `comparison.classification.isposinf`, `isneginf`, `isnormal`, `issubnormal`, `isinteger` | `er.isposinf`, `er.isneginf`, `er.isnormal`, `er.issubnormal`, `er.isinteger` | real, integer, bool | no | yes |
| `logical.boolean.logical_and`, `logical_or`, `logical_xor`, `logical_not` | `er.logical_and`, `er.logical_or`, `er.logical_xor`, `er.logical_not` | real, integer, bool | no | yes |
| `logical.selection.where` | `er.where` | real, complex, integer, bool | yes | yes |
| `bitwise.boolean.bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_invert` | `er.bitwise_and`, `er.bitwise_or`, `er.bitwise_xor`, `er.bitwise_invert` | integer, bool | no | yes |
| `bitwise.count.population_count` | `er.population_count` | integer | no | yes |
| `arithmetic.basic.divide`, `arithmetic.basic.reciprocal` | `er.divide`, `er.reciprocal` | real, complex, integer, bool | yes | yes |
| `arithmetic.division.fmod`, `remainder`, `ieee_remainder` (exact for every quotient; PyTorch's CPU results where `x / y` overflows its compute format are wrong values, not covered) | `er.fmod`, `er.remainder`, `er.ieee_remainder` | real, integer | yes | yes |
| `elementary.power.sqrt`, `elementary.power.rsqrt` | `er.sqrt`, `er.rsqrt` | real, complex, integer, bool | yes | yes |
| `elementary.power.pow` | `er.pow` | real, complex, integer | real inputs | yes |
| `elementary.power.hypot` | `er.hypot` | real, integer, bool | real inputs | yes |
| `elementary.exp_log.exp`, `expm1`, `log`, `log1p` | `er.exp`, `er.expm1`, `er.log`, `er.log1p` | real, complex, integer, bool | yes | yes |
| `elementary.exp_log.exp2`, `exp10`, `log2`, `log10` | `er.exp2`, `er.exp10`, `er.log2`, `er.log10` | real, integer, bool | yes | yes |
| `elementary.exp_log.xlogy`, `xlog1py` (0 where x is 0) | `er.xlogy`, `er.xlog1py` | real, integer, bool | real inputs | yes |
| `elementary.exp_log.logaddexp`, `logaddexp2` | `er.logaddexp`, `er.logaddexp2` | real, integer, bool | real inputs | yes |
| `elementary.hyperbolic.tanh` | `er.tanh` | real, complex, integer, bool | yes | yes |
| `elementary.hyperbolic.cosh`, `sinh`, `sech`, `csch`, `coth`, `asinh`, `acosh`, `atanh` | `er.cosh`, `er.sinh`, `er.sech`, `er.csch`, `er.coth`, `er.asinh`, `er.acosh`, `er.atanh` | real, integer, bool | yes | yes |
| `elementary.logistic.sigmoid` | `er.sigmoid` | real, complex, integer, bool | yes | yes |
| `elementary.logistic.log_sigmoid` | `er.log_sigmoid` | real, integer, bool | yes | yes |
| `elementary.logistic.logit` (with or without `eps`) | `er.logit` | real, integer, bool | yes | yes |
| `elementary.sinc.sinc` | `er.sinc` | real, integer, bool | yes | yes |
| `elementary.trig.sin`, `cos` | `er.sin`, `er.cos` | real, complex, integer, bool | yes | yes |
| `elementary.trig.tan`, `atan`, `asin`, `acos`, `sec`, `csc`, `cot` | `er.tan`, `er.atan`, `er.asin`, `er.acos`, `er.sec`, `er.csc`, `er.cot` | real, integer, bool | yes | yes |
| `elementary.trig.atan2` | `er.atan2` | real, integer, bool | real inputs | yes |
| `elementary.trig.sinpi`, `cospi`, `tanpi` (period `u`, default 2) | `er.sinpi`, `er.cospi`, `er.tanpi` | real, integer, bool | in x | yes |
| `elementary.angle.deg2rad`, `rad2deg` | `er.deg2rad`, `er.rad2deg` | real, integer, bool | yes | yes |
| `special.error_function.erf`, `erfc`, `erfcx` | `er.erf`, `er.erfc`, `er.erfcx` | real, integer, bool | yes | yes |
| `special.gamma.log_gamma`, `digamma`, `polygamma` | `er.log_gamma`, `er.digamma`, `er.polygamma` | real, integer, bool | yes | yes |
| `special.incomplete_gamma.regularized_gamma_p`, `regularized_gamma_q` | `er.regularized_gamma_p`, `er.regularized_gamma_q` | real, integer, bool | in x | yes |
| `array.indexing.scatter.scatter_add` | `er.scatter_add` | real, complex, integer | yes | yes |
| `array.indexing.gather.slice`, `index_select`, `gather` | `er.slice`, `er.index_select`, `er.gather` | real, complex, integer, bool | no | yes |
| `array.manipulation.reorder.permute_dims`, `flip`, `roll` | `er.permute_dims`, `er.flip`, `er.roll` | real, complex, integer, bool | no | yes |
| `array.diagonal.diagonal` | `er.diagonal` | real, complex, integer, bool | no | yes |
| `array.manipulation.replicate.broadcast_to`, `repeat`, `tile` | `er.broadcast_to`, `er.repeat`, `er.tile` | real, complex, integer, bool | no | yes |
| `array.manipulation.join.concat`, `stack` | `er.concat`, `er.stack` | real, complex, integer, bool | no | yes |
| `array.padding.pad` (constant, reflect, replicate, and circular) | `er.pad` | real, complex, integer, bool | no | yes |
| `array.triangular.tril`, `triu` | `er.tril`, `er.triu` | real, complex, integer, bool | no | yes |
| `reduction.arithmetic.sum` | `er.sum` | real, complex, integer, bool | yes | yes |
| `reduction.arithmetic.logsumexp` | `er.logsumexp` | real, complex, integer, bool | yes | yes |
| `reduction.arithmetic.count_nonzero` | `er.count_nonzero` | real, integer, bool | no | yes |
| `reduction.extrema.max`, `min` | `er.max`, `er.min` | real, integer, bool | yes | yes |
| `reduction.extrema.peak_to_peak` | `er.peak_to_peak` | real, integer | yes | yes |
| `reduction.logical.all`, `any` | `er.all`, `er.any` | real, integer, bool | no | yes |
| `scan.cumulative.cumulative_sum` | `er.cumulative_sum` | real, complex, integer, bool | yes | yes |
| `scan.cumulative.cumulative_max`, `cumulative_min` | `er.cumulative_max`, `er.cumulative_min` | real, integer, bool | yes | yes |
| `scan.difference.diff` | `er.diff` | real, complex, integer, bool | yes | yes |
| `statistics.descriptive.location.mean` | `er.mean` | real, complex | yes | yes |
| `statistics.descriptive.dispersion.var` (outputs `var`, `mean`) | `er.var` | real, complex | yes | yes |
| `statistics.descriptive.dispersion.std` (outputs `std`, `mean`) | `er.std` | real, complex | yes | yes |
| `linalg.solve.solve_triangular` | `er.solve_triangular` | real, complex | yes | yes |
| `linalg.factorization.cholesky.cholesky` | `er.cholesky` | real, complex | yes | yes |
| `linalg.matrix_function.matrix_exp` | `er.matrix_exp` | real, complex | yes | no |
| `linalg.matrix_function.matrix_exp_frechet` | `er.matrix_exp_frechet` | real, complex | no | no |
| `nn.activation.gelu`, `silu`, `softplus` | `er.gelu`, `er.silu`, `er.softplus` | real, integer, bool | yes | yes |
| `nn.activation.relu`, `hardtanh` (and `relu6`), `threshold` | `er.relu`, `er.hardtanh`, `er.relu6`, `er.threshold` | real, integer | yes | yes |
| `nn.activation.hardshrink`, `softshrink`, `leaky_relu`, `prelu` | `er.hardshrink`, `er.softshrink`, `er.leaky_relu`, `er.prelu` | real | yes | yes |
| `nn.activation.elu` (with `selu` and `celu` as its parameters), `mish`, `softsign`, `tanhshrink`, `hard_sigmoid`, `hard_swish` | `er.elu`, `er.mish`, `er.softsign`, `er.tanhshrink`, `er.hard_sigmoid`, `er.hard_swish` | real, integer, bool | yes | yes |
| `nn.attention.scaled_dot_product_attention` | `er.scaled_dot_product_attention` | real | yes | yes |
| `nn.conv.convolution` (and its transposed form) | `er.convolution` | real | yes | yes |
| `nn.conv.linear` | `er.linear` | real, complex, integer | yes | yes |
| `nn.embedding.embedding_bag` (modes `sum`, `mean`, and `max`) | `er.embedding_bag` | real | yes | yes |
| `nn.loss.l1_loss`, `mse_loss`, `nll_loss` (and `nll_loss2d`'s shapes), `cross_entropy` (class indexes or probabilities, weights, `ignore_index`, label smoothing) | `er.l1_loss`, `er.mse_loss`, `er.nll_loss`, `er.cross_entropy` | real | yes | yes |
| `nn.pooling.max_pool`, `adaptive_max_pool` (values only) | `er.max_pool`, `er.adaptive_max_pool` | real, integer, bool | yes | yes |
| `nn.softmax.softmax`, `nn.softmax.softmin`, `nn.softmax.log_softmax` | `er.softmax`, `er.softmin`, `er.log_softmax` | real | yes | yes |
| `nn.normalization.rms_norm`, `nn.normalization.layer_norm`, `nn.normalization.batch_norm` | `er.rms_norm`, `er.layer_norm`, `er.batch_norm` | real | yes | yes |
| `nn.normalization.group_norm`, `nn.normalization.instance_norm` | `er.group_norm`, `er.instance_norm` | real | yes | yes |
| `fft.dft.fft`, `fft.dft.ifft` | none: `er.fft.fft`, `er.fft.ifft` | real (not float8), complex, integer, bool | yes | no |
| `fft.dft.rfft`, `fft.dft.ihfft` | none: `er.fft.rfft`, `er.fft.ihfft` | real (not float8), integer, bool | yes | no |
| `fft.dft.irfft`, `fft.dft.hfft` | none: `er.fft.irfft`, `er.fft.hfft` | real (not float8), complex, integer, bool | yes | no |

Backward operations take floating-point and complex inputs. Formats run from the float8 variants through float16,
bfloat16, float32, and float64 to complex and integer formats, and the reference can round in any of the five IEEE
rounding modes.

## Beyond one operation

- **Chains.** Pass a result where an array goes. The next operation's tolerance then carries the uncertainty of the
  stored intermediate, so a computation with several steps, such as a transformer layer, is checked step by step.
- **Views.** The `array` operations in the table above, from `slice` to `triu`, move the elements of an array or of a
  result and compute nothing, so a chain passes through them: each element keeps its source's reference, tolerance,
  and normal answer, and joins such as `concat` and `tril` add exact constants. They judge values only, not the move
  itself (shapes, strides, aliasing, and index legality). `pad`'s value is the number converted to the output's
  format, with `convert_float_format`'s bounds. A view has no backward of its own: call the source's, with the
  gradient moved back.
- **Named algorithms.** These give tolerances for specific implementations: fixed orders of additions (whose `run()`
  also emulates them exactly, as above), NVIDIA tensor cores (with your GPU's measured parameters), fused attention
  kernels and PyTorch's attention math path, Fourier transforms by the passes a library runs (tighter bounds for a
  known factorization, and a proven bound for Bluestein's algorithm, which libraries use for lengths with a large prime
  factor), an `add` or a `multiply` that rounds a scalar operand to a format first, as PyTorch's CPU kernels do when
  you write `x * 0.1` (and as PyTorch's kernels round `softshrink`'s lambda and `leaky_relu`'s slope, passed as their
  `algorithm`), `divide`, `squared_difference`, `hypot` (its forward and the array's gradient), `atan2`, `logaddexp`, `logaddexp2`, `xlogy`, and `xlog1py`
  with a scalar operand, or one of shape () beside an array, rounded to a format first, as PyTorch's CPU reads it
  beside a 16-bit array (`divide_held_scalar`, `squared_difference_held_scalar`, and `held=` on the others'
  algorithms), a full `max` or `min` whose gradient divides by the number of ties rounded to the tensor's
  format, as PyTorch's CUDA kernel does (`max_algorithm(tie_count="format")`), `max` and `min` over an axis whose
  gradient is split evenly over the ties, as PyTorch's `amax` and `amin` give it (`max_algorithm(ties="split")`),
  `embedding_bag`'s mean gradient times a rounded reciprocal of the bag's size, as PyTorch's CPU kernels compute it
  (`embedding_bag_algorithm(reciprocal=True)`), elementwise functions computed step by
  step as libraries write them (PyTorch's CPU and CUDA
  formulas for `gelu`, `silu`, `pow`, `erf`, `erfc`, and the incomplete gamma functions, MPS's `silu` gradient
  `grad s (1 + x - x s)` (`silu_algorithm(expanded=True)`), PyTorch's `softplus` kernel
  with its threshold and its `erfcx` kernel and gradient, PyTorch's sequences for `log_sigmoid`, `softsign`,
  `tanhshrink`, `elu` (MPS's `exp(x) - 1` form among them, with the parameters read in the tensor's format), `mish`,
  `sinc`, `hard_swish`, `logit` (with eps read in the compute format, or in the tensor's format as MPS reads it),
  `logaddexp`, and `logaddexp2` (the last step fused into one multiply-add or rounded first), `xlogy`, and `xlog1py`
  (their CPUs' 16-bit kernels with the logarithm rounded to the tensor's format), and CUDA's `hard_sigmoid` and `hard_swish` with the float32 constant 1 / 6, and the
  products by which the macOS CPU, CUDA, and MPS
  compute a complex `sin` and `cos`, with each library call within a number of ulps you give, and oneDNN's `gelu`
  kernels exactly), PyTorch's constants rounded to the compute format (`deg2rad` and `rad2deg`, and the gradients of
  `exp2`, `log2`, and `log10`), the gradients of `fmod` and `remainder` in the divisor with PyTorch's rounded quotient,
  and their scalar operand rounded to a format first, alone or with that quotient, `round` with `decimals` as PyTorch's kernels compute it
  (`round_algorithm`: a rounded constant for the power of ten, and each step in the compute format's range, so an
  overflow to infinity), normalizations whose statistics follow the
  reduction trees of PyTorch's CPU and CUDA kernels and of cuDNN (`layer_norm`, `batch_norm`, `group_norm`, and
  `instance_norm`), losses as PyTorch's kernels compute them (`mse_loss`'s backward with the norm 2 / n rounded first,
  `nll_loss` and `cross_entropy` whose backward divides by the count stored in the tensor's format, and `cross_entropy`
  with the label smoothing's scalars rounded first: `mse_loss_algorithm`, `nll_loss_algorithm`, and
  `cross_entropy_algorithm`), and the triangular solve and the Cholesky factorization computed column by column in index order
  (`substitution` and `cholesky_unblocked`, with fused or rounded products and a division or a rounded reciprocal):
  MKL's float32 triangular solves, Accelerate's, NVPL's, and cuSOLVER's Cholesky factors of small matrices, and
  Accelerate's unit triangular solves match them bit for bit.

## Guarantees and limits

- **The reference is exact or the call raises.** Every element of `rounded` is the exact answer rounded once, or the
  call raises `ReferenceUnavailableError`. ExactRef raises its working precision until it knows which way each exact
  value rounds, up to a cap. These calls can reach the cap:
  - attention's backward, where `grad_key`, `grad_value`, and `grad_query` summed over broadcast copies of a query row
    add terms from rows with different softmax denominators. Unless every term is rational, such a sum that lands
    exactly on a rounding boundary, or cancels to exactly zero, reaches the cap, and so can an element very close to a
    rounding boundary where the effect of a heavily masked key cancels exactly;
  - the matrix exponential, its Frechet derivative, and its backward, for an entry that needs more than 8192 bits, a
    very large matrix (from about 6600 x 6600 real or 3300 x 3300 complex), or a matrix that is not diagonal with
    `||A||_inf` of 2**60 or more;
  - `regularized_gamma_p` and `regularized_gamma_q` for `a` from 2**22 to about 2**30 with `x` near `a`, where Temme's
    uniform expansion is the only method and reaches about 8800 to 16000 bits, for an element that needs more (none is
    known).
  - `cross_entropy` with negative class weights or target probabilities, whose terms can cancel to a rational value
    on a rounding boundary.
  - `logaddexp2`'s backward summed over broadcast copies at several non-integer differences, whose terms can sum to a
    rational value on a rounding boundary (`1 / (1 + 2**(1/2)) - 3.5 / (1 + 2**(3/2))` is -1/2).

  Their docstrings give the limits exactly.
- **What the tolerance covers.** Every implementation that loses precision only at the operation's rounding boundaries
  and rounds to nearest there. The `rounding` argument sets the rounding of the reference and of the final rounding to
  the output format.
- **Solves and factorizations are judged step by step.** For `solve_triangular` and `cholesky`, `covers()` checks each
  output element as one step of its recurrence on the implementation's own earlier outputs: the exact residual of that
  step against the rounding error the step can make. Every correct implementation passes, whatever its order of
  additions or blocking, and `tolerance()` is a proven forward bound, much wider. Their backwards' checks need the
  forward output the implementation saved: pass it as `X=` (`solve_triangular.backward`) or `L=` (`cholesky.backward`).
  Their backwards' `normal()` runs PyTorch's formula stage by stage, each stage the normal answer of the operation it
  calls, from the forward's normal answer.
  A matrix that is not positive definite makes `cholesky` raise `ValueError`, naming its first leading minor that is
  not positive. Where A or B is broadcast, `solve_triangular.backward` sums each gradient over its input's copies; a
  broadcast B's `grad_B` (a sum of other solves), and then `grad_A`, are judged by their forward bounds. A complex
  divisor so small that the textbook quotient's denominator may underflow has no step bound: its element is judged by
  the forward bound, and its row and the rows after it have no finite tolerance.
- **The matrix exponential is different.** No rounding step is shared by every algorithm (Taylor or Pade, any number of
  squarings), so its tolerance bounds a backward error: the output is `exp(A + dA)` with
  `||dA||_inf <= ulps * (n + 16) * u * max(||A||_inf, 1)` (`2n + 16` for `matrix_exp_frechet` and `matrix_exp`'s
  backward, on their 2n x 2n block matrix), where `u` is the compute format's unit roundoff. That allowance is an
  assumption, measured on random matrices up to 64 x 64, where Higham's scaling and squaring and PyTorch's
  `matrix_exp` mostly stay within half of it. The guide lists the cases measured outside it (matrices near a multiple
  of the identity, and PyTorch's results at small norms), and `ulps` raises the allowance.
- **Formats without infinity** (`float8_e4m3fn` and the `fnuz` formats). A finite result too large for the format
  rounds to its largest value, or to NaN where a directed rounding points away from zero. PyTorch's conversions turn
  infinities into the largest value for `float8_e4m3fn` (`overflow="saturate"` reproduces this) and give NaN for the
  `fnuz` formats (`overflow="nan"`).
- **Flushing subnormals.** Some code sets the CPU to flush subnormal numbers, the tiny values below the normal range,
  to zero, for example `torch.set_flush_denormal(True)`. ExactRef turns that off during each call and restores it
  afterwards. Where the platform offers no way to do that, the call raises `ReferenceUnavailableError`.
- **Threads.** Operations, and the methods that compute bounds, take `workers`, the number of threads to use, by
  default as many as PyTorch uses: the physical cores, or the performance cores on Apple Silicon. No result depends on
  it.

## Documentation

The guide at https://exactref.ai/guide/ covers how tolerances work and how to read complicated ones, results, data in
and out, backward operations, chains and `any_of`, named algorithms, and the guarantees and limits. Each operation's
reference page gives its rules (shapes, promotion, special values, and the roundings its tolerance allows for), and the
reference maps PyTorch's calls onto ExactRef's.

## How ExactRef is tested

The tests are developed separately. They check ExactRef's answers against independent references: MPFR and MPC
(through gmpy2), FLINT and its Arb ball arithmetic (through python-flint), mpmath, SymPy, NumPy (for integer
wraparound), and the Python standard library.
PyTorch is never a reference there: it is an implementation whose outputs the tests check against ExactRef's bounds.
Each operation's guarantees and tolerances are proven in [`proofs/`](https://github.com/TorchCTS/ExactRef/tree/main/proofs).

## License

ExactRef is released under the [MIT License](https://github.com/TorchCTS/ExactRef/blob/main/LICENSE).
