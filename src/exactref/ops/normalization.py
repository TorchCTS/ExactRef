"""``rms_norm``, ``layer_norm``, ``batch_norm``, ``group_norm``, and ``instance_norm`` (category ``nn.normalization``).

Each output element is a bias plus a weight times an element (less its row's mean) over the
square root of a mean of squares plus ``eps``. A row is the elements that share those
statistics: a normalized slice, a channel, a sample's group of channels, or a sample's channel.
The exact sums of the row's elements and of their squares give every value as a dyadic plus a
signed square root of a fraction, which is rounded once by integers (``proofs/rms_norm.md``,
``proofs/layer_norm.md``, ``proofs/batch_norm.md``, ``proofs/group_norm.md``,
``proofs/instance_norm.md``; ``proofs/foundations.md``, Lemma R and A root beside a rational).
The tolerance is that of PyTorch's kernels' sequences, each step an operation of this library.
"""

from __future__ import annotations

import functools
import math
import sys
from array import array
from fractions import Fraction

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..algorithm import Algorithm
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, Uses, default_compute, register
from ..convert import asarray
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, float64, get_format
from ..result import Bounds, Result, check_standard, check_ulps
from ._operands import Operand, broadcast_to, concatenated, grad_operand, operand, repeated_operand
from ._product_core import combined, product, reshaped
from ._rounding import compute_format, encode_options, output_format
from .any_of import _widest
from .divide import _quotient
from .elementwise import add, multiply, subtract
from .gemm import gemm
from .matmul import matmul
from .moments import _cudnn_kernel, _var_core, mean
from .reduction import sum as _sum
from .roots import _RSQRT, _RSQRT_DIRECT, _rsqrt_forward, _rsqrt_gradient
from .softmax import _Rows

_RMS, _CENTERED, _GIVEN = range(3)  # the reference's form, as the C numbers it
_TILE = 1 << 13  # elements per call into the C, each on a worker
# INT32_MAX: PyTorch's CUDA batch_norm runs its NCHW and cuDNN kernels for inputs of fewer elements than this
_INT32_MAX = (1 << 31) - 1
# PyTorch hands cuDNN a training batch_norm only for a batch (size(0)) of at most this many
_CUDNN_TRAINING_BATCH = 880801

register(
    OpSpec(
        "rms_norm",
        boundaries={
            "squares": Uses("multiply", "each element squared"),
            "mean": Uses("mean", "the mean of the squares over the normalized shape"),
            "shift": Uses("add", "the mean plus eps"),
            "root": Uses("rsqrt", "1 / sqrt of that sum: a square root and a division"),
            "scale": Uses("multiply", "each element times that reciprocal root"),
            "weight": Uses("multiply", "times the weight"),
        },
        guarantee="correctly_rounded",
        limitations=("integer, bool and complex inputs raise",),
    )
)
register(
    OpSpec(
        "rms_norm.backward",
        boundaries={
            "grad_x": {
                "scale": Uses("multiply", "grad * weight * reciprocal root"),
                "root": Uses("rsqrt", "the reciprocal root's gradient from the row's sum of grad * weight * x"),
                "mean": Uses("mean", "the mean's gradient"),
                "squares": Uses("multiply", "times 2 x"),
                "sum": Uses("add", "the two paths added"),
            },
            "grad_weight": {"sum": Uses("sum", "grad * (x * reciprocal root), summed over the rows")},
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _data(array: Array) -> tuple:
    """An array's bytes, its layout and whether they are big-endian, as the C reads them."""
    return bytes(array.buffer), array.dtype._layout, array.byteorder == "big"


def _eps_pair(eps: float) -> tuple:
    """A float's exact value as the dyadic ``m * 2**e``."""
    if not math.isfinite(eps) or eps < 0:
        raise ValueError(f"eps must be a finite number that is not negative, got {eps!r}")
    n, d = float(eps).as_integer_ratio()
    return n, -(d.bit_length() - 1)


def _float_input(op: str, x) -> Operand:
    X = operand(x)
    if X.array.dtype.kind != "float":
        raise TypeError(f"{op} takes floating-point inputs, not {X.array.dtype.name}")
    return X


def _parameter(op: str, name: str, value, shape: tuple, fmt: Format) -> Operand | None:
    """A weight, a bias or a statistic as an operand of ``shape`` in the input's format, or None."""
    if value is None:
        return None
    P = operand(value)
    if P.array.shape != tuple(shape):
        raise ValueError(f"{op}'s {name} must have the shape {tuple(shape)}, got {P.array.shape}")
    if P.array.dtype != fmt:
        raise TypeError(f"{op}'s {name} must have the input's dtype {fmt.name}, got {P.array.dtype.name}")
    return P


def _parameter_format(op: str, values: dict, fmt: Format) -> Format:
    """The format of the parameters given (weight, bias, running statistics): the input's, or for a float16 or bfloat16
    input float32 as well, as PyTorch's mixed-precision kernels take them; every given one in the same format, as
    PyTorch requires. The input's format where none is given."""
    given = {name: operand(v).array.dtype for name, v in values.items() if v is not None}
    formats = set(given.values())
    if not formats:
        return fmt
    if len(formats) == 1:
        (found,) = formats
        if found == fmt or (fmt.name in ("float16", "bfloat16") and found.name == "float32"):
            return found
    allowed = f"the input's dtype {fmt.name}" + (" or all float32" if fmt.name in ("float16", "bfloat16") else "")
    raise TypeError(f"{op}'s parameters must all have {allowed}, got " + ", ".join(f"{name} {f.name}" for name, f in given.items()))


def _little(P: Operand | None) -> bytes | None:
    """A parameter's values as little-endian bytes in row-major order, or None."""
    if P is None:
        return None
    return bytes(take_elements(P.array, range(P.array.size), (P.array.size,)).buffer) if P.array.byteorder == "big" else bytes(P.array.buffer)


def _normalized_axes(op: str, X: Operand, normalized_shape) -> tuple:
    shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    ndim = X.array.ndim
    if not shape or len(shape) > ndim or X.array.shape[ndim - len(shape):] != shape:
        raise ValueError(f"{op}'s normalized_shape {shape} must be the input's last dimensions, of shape {X.array.shape}")
    return shape, tuple(range(ndim - len(shape), ndim))


def _reference(mode: int, R: _Rows, W, B, per_row: bool, stats, eps: float, out: Format, rounding, overflow, workers) -> tuple:
    """The rounded outputs and their exact entries by the normalization kernel."""
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    m, e = _eps_pair(eps)
    given = (None, None) if stats is None else (_little(stats[0]), _little(stats[1]))
    calls = [functools.partial(_native.norm_reference, mode, *_data(R.rows.array), R.k, _little(W), _little(B), False, per_row, *given, m, e, out._layout,
                               *codes, r0, r1) for r0, r1 in R.tiles]
    encodings, flags, midpoints = _native.joined(_native.run(calls, workers), 3)
    return R.elements(encodings, out), R.entries(flags, midpoints)


def _input_gradient(mode: int, R: _Rows, G: Operand, W, per_row: bool, var, eps: float, out: Format, rounding, overflow, workers) -> tuple:
    """The input's gradient's rounded array and exact entries by the kernel."""
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    m, e = _eps_pair(eps)
    g = R.of(G).array
    calls = [functools.partial(_native.norm_gradient_reference, mode, 0, *_data(R.rows.array), bytes(g.buffer), g.byteorder == "big", R.outer, R.k,
                               _little(W), False, per_row, None, _little(var), m, e, out._layout, *codes, None, r0, r1, None) for r0, r1 in R.tiles]
    encodings, flags, midpoints = _native.joined(_native.run(calls, workers), 3)
    return R.elements(encodings, out), R.entries(flags, midpoints)


def _weight_gradient(mode: int, R: _Rows, G: Operand, per_row: bool, stats, eps: float, shape: tuple, out: Format, rounding, overflow,
                     workers) -> tuple:
    """The weight's gradient's rounded array and exact entries: one root per row for a weight per
    row, else per element of the row a sum of roots over the rows, decided exactly by classes of
    roots where one enclosure does not decide it. The sums share the rows' denominators and sums,
    made once."""
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    m, e = _eps_pair(eps)
    g = R.of(G).array
    x = _data(R.rows.array)
    count = R.outer if per_row else R.k
    given = (None, None) if stats is None else (_little(stats[0]), _little(stats[1]))
    step = max(1, (_TILE // max(R.k, 1)) if per_row else max(1, _TILE // max(R.outer, 1)))
    shared = None
    if not per_row:
        shared = _native.norm_rows(R.outer)
        _native.run([functools.partial(_native.norm_rows_fill, shared, mode, *x, R.k, m, e, r0, r1) for r0, r1 in R.tiles], workers)
    calls = [functools.partial(_native.norm_gradient_reference, mode, 1, *x, bytes(g.buffer), g.byteorder == "big", R.outer, R.k, None, False, per_row,
                               *given, m, e, out._layout, *codes, None, i0, i1, shared) for i0, i1 in _native.tiles(count, step)]
    found = _native.run(calls, workers)
    if per_row:
        encodings, flags, midpoints = _native.joined(found, 3)
    else:
        encodings, flags, midpoints, undecided = _native.joined(found, 4)
        if any(undecided):
            # the sums one enclosure left undecided (an exact zero, a rational value, or a near tie): decided by the roots' classes
            parts = _native.norm_gradient_reference(mode, 2, *x, bytes(g.buffer), g.byteorder == "big", R.outer, R.k, None, False, False,
                                                    *given, m, e, out._layout, *codes, bytes(undecided), 0, R.k, shared)
            size, where = out.itemsize, [j for j, flag in enumerate(undecided) if flag]
            encodings, flags, midpoints = bytearray(encodings), bytearray(flags), bytearray(midpoints)
            for i, j in enumerate(where):
                encodings[j * size : (j + 1) * size] = parts[0][i * size : (i + 1) * size]
                flags[j] = parts[1][i]
                midpoints[j * 24 : (j + 1) * 24] = parts[2][i * 24 : (i + 1) * 24]
            encodings, flags, midpoints = bytes(encodings), bytes(flags), bytes(midpoints)
    return Array(out, shape, encodings), ExactArray._from_storage(shape, 1, flags, midpoints)


def _chained(op: str, name: str, rounded: Array, exact: ExactArray, base: Format, chain, backward=None, hold: bool = True) -> Result:
    """One output's result: its own reference, with the bounds and the normal answer of the
    sequence ``chain(C)`` builds for the compute format ``C``, each step an operation of this
    library. With ``hold`` (the operation's own sequence, not a named algorithm's) the range
    also holds the reference (``foundations.md``, A chain's range holds the reference)."""
    steps = {}

    def built(compute) -> Result:
        C = compute_format(compute, base)
        if C not in steps:
            steps[C] = chain(C)
        return steps[C]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        # the sequence's range, measured from this output's own reference (Lemma 3)
        return {name: _widest(rounded, [built(compute)._bounds_of(compute, ulps, flush, standard, workers)], workers, hold=hold)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {name: built(compute).normal(compute, flush_to_zero=flush, workers=workers)}

    return Result(op, "correctly_rounded", {name: rounded}, {name: exact}, tolerance, backward, normal)


def _scalar(value: float, C: Format) -> Array:
    """A Python scalar as the kernels hold it: rounded to the compute format."""
    return asarray([value], C).reshape(())


def _reciprocal_root(t, C: Format, rsqrt_ulps, workers) -> Result:
    """``1 / sqrt(t)`` in the compute format: a square root and a division, or with
    ``rsqrt_ulps`` one library function within that many ulps."""
    if rsqrt_ulps is None:
        return _rsqrt_forward(t, C, Rounding.NEAREST_EVEN, None, workers, _RSQRT)
    return _rsqrt_forward(t, C, Rounding.NEAREST_EVEN, None, workers, _RSQRT_DIRECT, lambda compute: Fraction(rsqrt_ulps))


def _default_eps(fmt: Format) -> float:
    """PyTorch's default: the machine epsilon of the format the kernel computes in."""
    return 2.0 ** (1 - default_compute(fmt).precision)


def _rms_norm(x, normalized_shape, weight, eps, dtype, rounding, overflow, workers, backward, rsqrt_ulps=None) -> Result:
    X = _float_input("rms_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"rms_norm's output dtype must be a floating-point format, got {out.name}")
    shape, axes = _normalized_axes("rms_norm", X, normalized_shape)
    W = _parameter("rms_norm", "weight", weight, shape, fmt)
    eps = _default_eps(fmt) if eps is None else float(eps)
    R = _Rows(X, axes)
    rounded, exact = _reference(_RMS, R, W, None, False, None, eps, out, rounding, overflow, workers)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    def chain(C) -> Result:
        squares = multiply(X, X, dtype=C, workers=workers)
        shifted = add(mean(squares, axis=axes, keepdims=True, dtype=C, workers=workers), _scalar(eps, C), dtype=C, workers=workers)
        root = _reciprocal_root(shifted, C, rsqrt_ulps, workers)
        if W is None:
            return multiply(X, root, **last)
        return multiply(multiply(X, root, dtype=C, workers=workers), W, **last)

    return _chained("rms_norm", "rms_norm", rounded, exact, fmt, chain, backward, rsqrt_ulps is None)


@ieee
def rms_norm(x, normalized_shape, weight=None, eps=None, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
             overflow: str | None = None, workers: int | None = None) -> Result:
    """Root-mean-square normalization over the last dimensions, which must have the shape
    ``normalized_shape`` (an int or a tuple of ints), as ``torch.nn.functional.rms_norm``.

    Each output element is the exact ``weight * x / sqrt(mean(x**2) + eps)``, the mean over
    its slice of the normalized shape, rounded once to ``dtype`` (default: the input's
    format), a floating-point format. ``weight`` has the normalized shape and the input's
    dtype (None: 1). ``eps`` is taken by its exact value; None is PyTorch's default, the
    machine epsilon of the format the kernel computes in (float32's for float16 and
    bfloat16). The value is a signed square root of a fraction of exact sums and is rounded
    by integers, exactly where it is rational. Floating-point inputs.

    ``tolerance()`` bounds PyTorch's CPU sequence in the compute format: the squares, their
    mean as ``mean`` bounds it under either standard, ``eps`` (rounded to the compute
    format) added, a square root and a division, each element times that reciprocal root,
    and the product with the weight, each rounded. A kernel whose reciprocal square root is
    one library function is ``rms_norm_algorithm(rsqrt_ulps=...)``. ``x`` and ``weight`` may
    also be earlier results. Proof: ``proofs/rms_norm.md``.
    """
    source, weights = operand(x), None if weight is None else operand(weight)

    def backward(grad, **options):
        return _rms_norm_backward(source, grad, normalized_shape, weights, eps, **options)

    return _rms_norm(x, normalized_shape, weight, eps, dtype, rounding, overflow, workers, backward)


def _leading_axes(X: Operand, axes: tuple) -> tuple:
    return tuple(range(X.array.ndim - len(axes)))


def _rms_norm_gradients(x, grad, normalized_shape, weight, eps, dtype, rounding, overflow, workers, rsqrt_ulps=None) -> Result:
    X = _float_input("rms_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"rms_norm backward's output dtype must be a floating-point format, got {out.name}")
    shape, axes = _normalized_axes("rms_norm", X, normalized_shape)
    W = _parameter("rms_norm", "weight", weight, shape, fmt)
    eps = _default_eps(fmt) if eps is None else float(eps)
    G = grad_operand("rms_norm", grad, X.array.shape, fmt)
    R = _Rows(X, axes)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    built = {}

    def pieces(C) -> dict:
        """The forward's steps and the gradients of PyTorch's composite, in the compute format."""
        if C in built:
            return built[C]
        steps = dict(workers=workers, dtype=C)
        squares = multiply(X, X, **steps)
        shifted = add(mean(squares, axis=axes, keepdims=True, **steps), _scalar(eps, C), **steps)
        root = _reciprocal_root(shifted, C, rsqrt_ulps, workers)
        scaled = multiply(X, root, **steps)
        upstream = G if W is None else multiply(G, W, **steps)
        direct = multiply(upstream, root, **steps)
        # the reciprocal root's own gradient: the row's sum of upstream * x, through rsqrt, the sum and the mean
        to_root = _sum(multiply(upstream, X, **steps), axis=axes, keepdims=True, **steps)
        model = _RSQRT if rsqrt_ulps is None else _RSQRT_DIRECT
        default = None if rsqrt_ulps is None else (lambda compute: Fraction(rsqrt_ulps))
        to_sum = _rsqrt_gradient(shifted, to_root, C, Rounding.NEAREST_EVEN, None, workers, model, default)["grad_x"]
        to_squares = mean.backward(squares, to_sum, axis=axes, keepdims=True, **steps)["grad_x"]
        through = multiply(to_squares, multiply(X, 2.0, **steps), **steps)
        found = {"grad_x": add(direct, through, **last)}
        if W is not None:
            lead = _leading_axes(X, axes)
            found["grad_weight"] = _sum(multiply(G, scaled, **steps), axis=lead, **last) if lead else multiply(G, scaled, **last)
        built[C] = found
        return found

    rounded, exact = _input_gradient(_RMS, R, G, W, False, None, eps, out, rounding, overflow, workers)
    own = rsqrt_ulps is None
    gradients = {"grad_x": _chained("rms_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_x"], hold=own)}
    if W is not None:
        rounded, exact = _weight_gradient(_RMS, R, G, False, None, eps, shape, out, rounding, overflow, workers)
        gradients["grad_weight"] = _chained("rms_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_weight"], hold=own)
    return combined("rms_norm.backward", gradients)


@ieee
def _rms_norm_backward(x, grad, normalized_shape, weight=None, eps=None, *, dtype: Format | str | None = None,
                       rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``rms_norm(x, normalized_shape, weight, eps)`` for the output gradient
    ``grad``: ``grad_x``, and ``grad_weight`` where a weight is given.

    Each element is the exact value rounded once. ``grad_x`` is a signed square root of a
    fraction of the slice's exact sums, rounded by integers. ``grad_weight`` adds one such
    root per slice, with different fractions; a sum that is exactly 0 or exactly rational is
    found by the roots' classes and rounded as a fraction, and any other is irrational and is
    rounded from enclosures refined until the rounding is certain. ``tolerance()``
    bounds PyTorch's CPU backward, which differentiates the composite: the gradients of the
    two products, of the reciprocal square root, of the mean, and of the squares, each an
    operation of this library in the compute format. A slice with a value that is not finite
    among its elements, gradients or weights has NaN gradients. ``grad`` must have ``x``'s
    shape. ``x``, ``weight`` and ``grad`` may also be earlier results.
    """
    return _rms_norm_gradients(x, grad, normalized_shape, weight, eps, dtype, rounding, overflow, workers)


rms_norm.backward = _rms_norm_backward

register(
    OpSpec(
        "layer_norm",
        boundaries={
            "moments": Uses("var", "the mean and the variance of each slice, by Welford's method as PyTorch's CPU kernel computes it on each build"),
            "shift": Uses("add", "the variance plus eps"),
            "root": Uses("rsqrt", "1 / sqrt of that sum: a square root and a division"),
            "center": Uses("subtract", "each element less the mean"),
            "scale": Uses("multiply", "times the reciprocal root"),
            "affine": Boundary("round", "times the weight plus the bias: the product fused into the sum, or rounded first"),
        },
        guarantee="correctly_rounded",
        limitations=("integer, bool and complex inputs raise",),
    )
)
register(
    OpSpec(
        "layer_norm.backward",
        boundaries={
            "grad_x": {"kernel": Boundary("round", "PyTorch's CPU backward kernel's steps, each rounded")},
            "grad_weight": {"sum": Uses("sum", "grad * (reciprocal root * x - reciprocal root * mean), summed over the slices")},
            "grad_bias": {"sum": Uses("sum", "grad summed over the slices")},
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _cells(X: Operand) -> Operand:
    """Each element a 1 x 1 matrix, as a two-term sum of the product kernel reads it."""
    return X.take(range(X.array.size), X.array.shape + (1, 1))


def _fused(a, b, c, shape: tuple, *, alpha=1, beta=1, **options) -> Result:
    """``beta * c + alpha * a * b`` per element of ``shape``, the product fused into the sum or
    rounded first: a two-term sum of the product kernel (``gemm`` on 1 x 1 matrices)."""
    cells = [_cells(broadcast_to(operand(v), shape)) for v in (a, b, c)]
    return reshaped(gemm(*cells, alpha=alpha, beta=beta, **options), shape, None)


def _welford_pair(X: Operand, axes: tuple, C: Format, workers, tree: bool) -> tuple:
    """Welford's running mean and variance (correction 0) of each slice in the compute format, as
    results: over PyTorch's CPU merge tree with ``tree``, else over any tree."""
    common = (X, axes, 0, True, C, Rounding.NEAREST_EVEN, None, workers, True)
    return _var_core("var", *common, tree=tree, of_mean=True)[0], _var_core("var", *common, tree=tree)[0]


def _affine(u, W, B, shape: tuple, last: dict) -> Result:
    """``u * weight + bias`` with whichever is given, to the output."""
    if W is not None and B is not None:
        return _fused(u, W, B, shape, **last)
    if W is not None:
        return multiply(u, W, **last)
    return add(u, B, **last)


# ---- the CUDA backward kernels' reduction trees (proofs/layer_norm.md, The kernels' sums; batch_norm.md; group_norm.md)
# A tree is a thread's chain (a list of term indices, added in turn to an accumulator that starts at 0), a pair
# (left, right) of trees added, or None for a thread with no terms (adding its 0 is exact, so it is left out).

# PyTorch's CUDA kernels' column sums may take a two-pass path past this many rows, by the GPU's SM count, which the
# inputs do not give (layer_norm_kernel.cu, ShouldUseHugeMGammaBetaBackwardKernel); that path's rows to a tile, and its
# most blocks (across times down)
_LN_HUGE_M = 64 * 1024
_LN_TILE = 32
_LN_GRID = 64 * 1024 // 2


def _joined(a, b):
    """The tree that adds b to a, either of which may be empty."""
    return b if a is None else a if b is None else (a, b)


def _warp_tree(lanes: list, width: int = 32):
    """Lane 0's sum after shuffles down at offsets width / 2, ..., 1 (``WarpReduceSum``, ``ReduceSum32``, and the XOR
    butterfly from width / 2 down): at offset o lane i adds lane i + o, so lane 0 ends with every lane's subtree, lane i's
    for i < len(lanes) and none past them."""

    def node(i: int, o: int):
        if o >= width:
            return lanes[i] if i < len(lanes) else None
        return _joined(node(i, 2 * o), node(i + o, 2 * o))

    return node(0, 1)


def _block_tree(chains: list):
    """``BlockReduceSum`` and ``BlockReduce`` (block_reduce.cuh) over the threads' chains by thread index: each warp of 32
    consecutive threads by ``_warp_tree``, then warp 0 over the warps' results (its other lanes 0)."""
    return _warp_tree([_warp_tree(chains[w : w + 32]) for w in range(0, len(chains), 32)])


def _halves_tree(lanes: list):
    """The XOR butterfly at offsets 1, 2, 4, ...: each level adds adjacent blocks, so the tree halves the lanes, whose count is a
    power of two."""
    if len(lanes) == 1:
        return lanes[0]
    half = len(lanes) // 2
    return _joined(_halves_tree(lanes[:half]), _halves_tree(lanes[half:]))


def _run(start: int, count: int, outer: int, inner: int = 1, step: int = 1) -> array:
    """The terms start + o outer + i step for o < count and i < inner, o-major: a chain as int64s."""
    found = array("q", bytes(8 * count * inner))
    if inner <= count:
        for i in range(inner):
            found[i::inner] = array("q", range(start + i * step, start + i * step + count * outer, outer))
    else:
        for o in range(count):
            found[o * inner : (o + 1) * inner] = array("q", range(start + o * outer, start + o * outer + inner * step, step))
    return found


def _tiled(base, stride: int, repeats: int) -> _native.Tiled:
    """The positions base[j] + stride r for r < repeats and each j, r-major, as a ``_native.Tiled`` (``base``: ints, or an
    ``array("q")``): no list of every position."""
    return _native.Tiled((base if isinstance(base, array) else array("q", base)).tobytes(), stride, repeats)


def _tree_order(tree, k: int) -> tuple:
    """A tree over terms 0 .. k - 1 (leaves: chains, each a ``range`` or an ``array("q")`` of terms added in turn; nodes:
    pairs) as the product kernel's given order (kind 6): the permutation that puts each chain's terms side by side in
    the order the tree adds them, so that every node covers adjacent terms, as int64 bytes, and (6, depth, nodes), the
    nodes' term ranges in that order and the most additions on a term's path (Lemma S's D)."""
    perm, nodes = array("q"), array("q")

    def walk(t):
        if not isinstance(t, tuple):
            lo = len(perm)
            perm.extend(t)
            if len(t) > 1:
                # the chain's nodes (lo, lo + 2), ..., (lo, lo + len(t)) as (lo, hi) pairs
                pairs = array("q", bytes(16 * (len(t) - 1)))
                pairs[0::2] = array("q", [lo]) * (len(t) - 1)
                pairs[1::2] = array("q", range(lo + 2, len(perm) + 1))
                nodes.extend(pairs)
            return lo, len(perm), len(t) - 1
        (lo, _, da), (_, hi, db) = walk(t[0]), walk(t[1])
        nodes.extend((lo, hi))
        return lo, hi, max(da, db) + 1

    depth = 0 if tree is None else walk(tree)[2]
    order = perm.tobytes()
    if len(perm) != k or not _native.is_permutation(order):
        raise AssertionError("a reduction tree must take every term once")
    if sys.byteorder == "big":
        nodes.byteswap()  # the product kernel reads them little-endian
    return order, (6, depth, nodes.tobytes())


def _tree_sum(A: Operand, B: Operand, tree, *, exact_terms: bool = False, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow=None,
              workers=None) -> Result:
    """The sums A @ B of a batch of rows by columns (A (..., k), B (..., k, 1), each row's k terms side by side) bounded
    over a kernel's tree under either standard: ``tree`` is ``_tree_order``'s (permutation, order), Lemma S over that
    tree, or "any_order", Lemma A, where the inputs do not determine the tree. ``exact_terms``: each term a value of the
    sum's format, as ``sum``'s (Lemma U)."""
    order = tree
    if tree != "any_order":
        perm, order = tree
        k = len(perm) // 8
        A, B = (X.take(_native.Tiled(perm, k, X.array.size // max(k, 1)), X.array.shape) for X in (A, B))
    fmt = A.array.dtype
    return product("matmul", A, B, output_format(dtype, fmt), rounding, overflow, fmt, workers=workers, exact_terms=exact_terms, order=order)


def _ones(k: int, fmt: Format) -> Operand:
    """A column of k ones in ``fmt``: a plain sum's terms as products."""
    return repeated_operand(1, "float", k, fmt)


def _cuda_threads(n: int) -> int:
    """``getNumThreads`` (Normalization.cuh): the first of 32, 64, 128, 256, and 512 threads that covers n elements, else 512."""
    return next((t for t in (32, 64, 128, 256) if n <= t), 512)


def _last_pow2(n: int) -> int:
    """``lastPow2`` (LaunchUtils.h): the largest power of two at most n, at least 1."""
    return 1 << max(n, 1).bit_length() - 1


@functools.lru_cache(maxsize=8)
def _ln_row_tree(n: int) -> tuple:
    """``compute_gI``'s and its vectorized twin's sums over a row of n (layer_norm_kernel.cu): 128 threads (``num_threads()``),
    thread t the 4-element chunks from 4 t + 512 j while whole, each in turn, then the thread whose next chunk passes n the
    rest one by one; then ``BlockReduceSum``."""
    chains = []
    for t in range(128):
        whole = len(range(4 * t, n - 3, 512))
        chain = _run(4 * t, whole, 512, 4)
        chain.extend(range(4 * t + 512 * whole, n))
        chains.append(chain or None)
    return _tree_order(_block_tree(chains), n)


@functools.lru_cache(maxsize=8)
def _ln_column_tree(m: int):
    """``GammaBetaBackwardCUDAKernelTemplate``'s sums over m rows (layer_norm_kernel.cu, ``LaunchGammaBetaBackwardCUDAKernel``):
    block_dim_y threads to a column (1, 8, 16, or 32 from 64, 128, and 256 rows), thread y the rows 8 y + i, i < 8, of
    each tile of 8 block_dim_y rows in turn, then the XOR butterfly over the block_dim_y threads from block_dim_y / 2
    down. Past 65,536 rows the launcher may take the two-pass path instead (``_ln_blocks``)."""
    threads = 1 if m < 64 else 8 if m < 128 else 16 if m < 256 else 32
    tile = 8 * threads
    chains = []
    for y in range(threads):
        # the whole runs of 8 rows, then a part of one where the rows end
        whole = len(range(8 * y, m - 7, tile))
        chain = _run(8 * y, whole, tile, 8)
        chain.extend(range(8 * y + tile * whole, m))
        chains.append(chain or None)
    return _tree_order(_warp_tree(chains, threads), m)


@functools.lru_cache(maxsize=8)
def _ln_blocks(m: int, n: int) -> tuple:
    """The two-pass path's blocks over m rows of n columns (``LaunchGammaBetaBackwardCUDAKernel`` past 65,536 rows): ceil(n
    / 32) blocks across and g = min(32768 // ceil(n / 32), ceil(m / 32)) down, one thread to a column, block y's thread
    adding the rows of the 32-row tiles y, y + g, y + 2 g, ... in turn. Each block's rows, by y, as int64 bytes."""
    tiles = -(-m // _LN_TILE)
    g = min(_LN_GRID // -(-n // _LN_TILE), tiles)
    blocks = []
    for y in range(g):
        # the whole tiles, then a part of one where the rows end
        whole = len(range(_LN_TILE * y, m - _LN_TILE + 1, _LN_TILE * g))
        rows = _run(_LN_TILE * y, whole, _LN_TILE * g, _LN_TILE)
        rows.extend(range(_LN_TILE * (y + g * whole), m))
        blocks.append(rows.tobytes())
    return tuple(blocks)


def _ln_column_sums(A: Operand, B, k: int, m: int, store: Format, last: dict, exact_terms: bool = False) -> Result:
    """``GammaBetaBackwardCUDAKernelTemplate``'s k column sums over m rows: column j's sum of A's terms i k + j (A: the
    rows, m by k, row-major), each times row i's element of B (None: a plain sum). The one-pass tree
    (``_ln_column_tree``); past 65,536 rows the hull with the two-pass path the launcher may take instead: each block's
    sum of a column (``_ln_blocks``), a chain in the compute format stored in ``store``, the input's format, then
    ``.sum(0)`` over the blocks' sums in an order the GPU's SM count sets (Lemma A), accumulated in the compute format
    (float32 for float16 and bfloat16) and rounded once to the output."""

    def sums(rows: array, chains: int, tree, **options) -> Result:
        # each column's sums over chains lists of rows of one count L (``rows``, the lists in turn), column by column: a
        # batch of k chains sums
        L, count = len(rows) // chains, k * chains
        terms = A.take(_tiled(array("q", map(k.__mul__, rows)), 1, k), (count, 1, L))
        factors = _ones(L, A.array.dtype) if B is None else B.take(_native.Tiled(rows.tobytes(), 0, k), (count, L, 1))
        return _tree_sum(terms, factors, tree, exact_terms=exact_terms, **options)

    one = sums(array("q", range(m)), 1, _ln_column_tree(m), **last)
    blocks = _ln_blocks(m, k) if m > _LN_HUGE_M else ()
    if not blocks:
        return one
    by_count = {}
    for y, rows in enumerate(blocks):
        by_count.setdefault(len(rows) // 8, []).append(y)
    # the blocks' sums, a group of blocks of one row count after another: block y's sum of column j at start[y] + j size[y]
    partial, start, size = None, {}, {}
    for L, group in by_count.items():
        joined = array("q")
        joined.frombytes(b"".join(blocks[y] for y in group))
        found = operand(sums(joined, len(group), _tree_order(range(L), L), dtype=store, workers=last["workers"]))
        at = 0 if partial is None else partial.array.size
        for c, y in enumerate(group):
            start[y], size[y] = at + c, len(group)
        partial = found if partial is None else concatenated(partial, found)
    g = len(blocks)
    # column j's sum of block y at j g + y
    at = array("q", bytes(8 * k * g))
    for y in range(g):
        at[y::g] = array("q", range(start[y], start[y] + k * size[y], size[y]))
    stored = partial.take(at, (k, g))
    two = _tree_sum(stored, _ones(g, store), "any_order", exact_terms=True, **last)
    return _hull([reshaped(one, (k,), None), two])


@functools.lru_cache(maxsize=8)
def _bn_reduce_tree(N: int, HW: int, bx: int, by: int) -> tuple:
    """Normalization.cuh's ``reduce`` over a channel's N HW elements (image-major) with a block of bx by by threads: thread
    (x, y) the images y, y + by, ..., in each the positions x, x + bx, ...; then ``BlockReduce`` over the threads by
    index x + bx y."""
    chains = [_run(y * HW + x, len(range(y, N, by)), by * HW, len(range(x, HW, bx)), bx) or None for y in range(by) for x in range(bx)]
    return _tree_order(_block_tree(chains), N * HW)


@functools.lru_cache(maxsize=8)
def _bn_channels_last_tree(N: int, C: int) -> tuple:
    """``batch_norm_backward_reduce_channels_last_kernel``'s sums over a channel's N rows (Normalization.cuh, with
    ``flexible_launch_configs``' cooperative grid): by = min(lastPow2(ceil(N / 16)), 512 / min(lastPow2(C), 32)) threads to a
    channel in each of g = min(ceil(N / (16 by)), 128) blocks (1 below 8); thread y of block b four chains, chain j the
    rows b by + y + (4 i + j) by g, added in turn into chain 0; then ``merge_block_vertical_backward``, the XOR butterfly
    from by / 2 down; with g > 1 thread y of the last block the blocks' results y, y + by, ... in turn, and that merge
    again."""
    by = min(_last_pow2(-(-N // 16)), 512 // min(_last_pow2(C), 32))
    grid = min(-(-N // (16 * by)), 128)
    grid = 1 if grid < 8 else grid
    step = by * grid

    def thread(b: int, y: int):
        tree = None
        for j in range(4):
            tree = _joined(tree, range(b * by + y + j * step, N, 4 * step) or None)
        return tree

    blocks = [_warp_tree([thread(b, y) for y in range(by)], by) for b in range(grid)]
    if grid == 1:
        return _tree_order(blocks[0], N)
    chains = []
    for y in range(by):
        tree = None
        for b in range(y, grid, by):
            tree = _joined(tree, blocks[b])
        chains.append(tree)
    return _tree_order(_warp_tree(chains, by), N)


@functools.lru_cache(maxsize=8)
def _cudnn_backward_tree(N: int, HW: int, fmt_name: str) -> tuple:
    """cuDNN's NCHW training backward's sums over a channel (cudnn-batchnorm-model.md, Backward): 512 threads, each a plain
    chain over the element order of the kernel that runs (``_cudnn_backward_kernel``): kernel_new's (thread t, in group
    t // P of 512 / P, the images t // P, t // P + 512 / P, ..., in each the positions t % P, t % P + P, ...),
    singleread's (the elements t, t + 512, ...), or singleread_spec's for float16 with an even H W (the pairs t, t + 512,
    ..., each pair's two elements in turn); then the XOR butterfly at offsets 1, 2, 4, 8, 16 in each warp and 1, 2, 4, 8
    over the warps, which halves the threads."""
    n, even = N * HW, HW % 2 == 0
    form = _cudnn_backward_kernel(n, fmt_name, even)
    if form == "singleread" and fmt_name == "float16" and even:
        chains = [_run(2 * t, len(range(t, n // 2, 512)), 1024, 2) or None for t in range(512)]
    elif form == "singleread":
        chains = [range(t, n, 512) or None for t in range(512)]
    else:
        P = 512 if N == 1 else 32 if HW < 1024 else 128 if HW < 4096 else 512
        chains = [_run(t // P * HW + t % P, len(range(t // P, N, 512 // P)), 512 // P * HW, len(range(t % P, HW, P)), P) or None for t in range(512)]
    return _tree_order(_halves_tree(chains), n)


def _bn_sum_trees(kernel: tuple, shape: tuple, fmt_name: str, training: bool) -> tuple:
    """The trees of a CUDA backward's channel sums (sum of dy, sum of dy fl(x - m)): the one grad_x reads, and those
    grad_weight's and grad_bias's may take. cuDNN's one tree; PyTorch's fused ``batch_norm_backward_kernel`` (tf =
    ``getNumThreads(H W)`` by 512 / tf) where grad_x is asked for, else ``batch_norm_backward_reduce_kernel`` (by =
    min(lastPow2(N), 16), bx = min(max(getNumThreads(H W), 32), 512 / by)), which also takes inputs of 2**31 - 1
    elements or more; in evaluation with one position per image, below that size, the channels-last kernel."""
    N, HW = shape[0], math.prod(shape[2:])
    if kernel[0] == "cudnn":
        tree = _cudnn_backward_tree(N, HW, fmt_name)
        return tree, (tree,)
    tf = _cuda_threads(HW)
    by = min(_last_pow2(N), 16)
    alone = _bn_reduce_tree(N, HW, min(max(tf, 32), 512 // by), by)
    if not training and HW == 1:
        tree = alone if math.prod(shape) >= _INT32_MAX else _bn_channels_last_tree(N, shape[1])
        return tree, (tree,)
    fused = _bn_reduce_tree(N, HW, tf, max(1, 512 // tf))
    return fused, (fused,) if alone == fused else (fused, alone)


@functools.lru_cache(maxsize=8)
def _gn_spatial_trees(HW: int, C: int, vec: int) -> tuple:
    """The trees ds and db per (sample, channel) may take over its H W elements (group_norm_kernel.cu): the contiguous kernel
    (``ComputeInternalGradientsContiguousCUDAKernel``; 32 threads below 512 elements, else 512) on single elements, which the
    channels-last fallback shares, and on vectors of vec (16 bytes) where H W is a multiple of vec, thread t the vectors
    t, t + threads, ..., each in turn, then ``BlockReduceSum``; and for C >= 16 and H W >= 512 the channels-last kernel,
    16 threads to a channel, thread l the positions l, l + 16, ..., their sums then added in turn."""
    threads = 32 if HW < 512 else 512
    trees = [_tree_order(_block_tree([range(t, HW, threads) or None for t in range(threads)]), HW)]
    if vec > 1 and HW % vec == 0:
        chains = [_run(t * vec, len(range(t, HW // vec, threads)), threads * vec, vec) or None for t in range(threads)]
        trees.append(_tree_order(_block_tree(chains), HW))
    if C >= 16 and HW >= 512:
        tree = None
        for lane in range(16):
            tree = _joined(tree, range(lane, HW, 16))
        trees.append(_tree_order(tree, HW))
    return tuple(trees)


@functools.lru_cache(maxsize=64)
def _gn_channel_tree(D: int) -> tuple:
    """``ComputeBackwardFusedParamsCUDAKernel``'s (and the 1d kernel's) sums over a group's D channels: 32 threads below 512
    channels, else 512, thread t the channels t, t + threads, ...; then ``BlockReduceSum``."""
    threads = 32 if D < 512 else 512
    return _tree_order(_block_tree([range(t, D, threads) or None for t in range(threads)]), D)


@functools.lru_cache(maxsize=64)
def _gn_batch_tree(N: int) -> tuple:
    """``GammaBetaBackwardCUDAKernel1`` and ``2`` (and the 1d kernels') sums over the N samples: in index order up to 128,
    else 32 chains, chain c the samples c, c + 32, ..., then ``ReduceSum32``."""
    if N <= 128:
        return _tree_order(range(N) or None, N)
    return _tree_order(_warp_tree([range(c, N, 32) for c in range(32)]), N)


# PyTorch's CUDA layer_norm takes its vectorized kernel for these input formats with a row of a multiple of this many
# elements, at most 2**24 (layer_norm_kernel.cu, LayerNormKernelImplInternal)
_LN_VECTOR = 4
_LN_VECTOR_FORMATS = ("float32", "float16", "bfloat16")


def _ln_cuda_kernels(fmt: Format, n: int) -> tuple:
    """The statistics trees of the CUDA layer_norm kernels that may run on rows of ``n`` elements in the format ``fmt``:
    for float32, float16, and bfloat16 rows of a multiple of 4 elements up to 2**24, ``vectorized_layer_norm_kernel``'s
    (per level) on aligned data, as every tensor PyTorch allocates is, and ``RowwiseMomentsCUDAKernel``'s on data that is
    not (a contiguous view at an odd offset); elsewhere ``RowwiseMomentsCUDAKernel``'s alone."""
    if fmt.name in _LN_VECTOR_FORMATS and n % _LN_VECTOR == 0 and n <= 1 << 24:
        return ("ln_vectorized",), ("ln_rows",)
    return (("ln_rows",),)


def _layer_norm_statistics(X: Operand, axes: tuple, C: Format, workers, any_tree: bool, cuda_tree: bool) -> tuple:
    """layer_norm's mean and variance as results: by Welford's method over PyTorch's CPU tree, any tree, or with
    ``cuda_tree`` the CUDA kernels' trees (the hull of each statistic's bounds over the kernels that may run)."""
    if not cuda_tree:
        return _welford_pair(X, axes, C, workers, not any_tree)
    pairs = [_welford_pair(X, axes, C, workers, tree) for tree in _ln_cuda_kernels(X.array.dtype, math.prod(X.array.shape[a] for a in axes))]
    if len(pairs) == 1:
        return pairs[0]
    return _either([p[0] for p in pairs]), _either([p[1] for p in pairs])


def _layer_norm(x, normalized_shape, weight, bias, eps, dtype, rounding, overflow, workers, backward, folded=False, any_tree=False,
                rsqrt_ulps=None, cuda_tree=False) -> Result:
    X = _float_input("layer_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"layer_norm's output dtype must be a floating-point format, got {out.name}")
    shape, axes = _normalized_axes("layer_norm", X, normalized_shape)
    W, B = _parameter("layer_norm", "weight", weight, shape, fmt), _parameter("layer_norm", "bias", bias, shape, fmt)
    eps = float(eps)
    R = _Rows(X, axes)
    rounded, exact = _reference(_CENTERED, R, W, B, False, None, eps, out, rounding, overflow, workers)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    full = X.array.shape

    def chain(C) -> Result:
        steps = dict(workers=workers, dtype=C)
        centre, variance = _layer_norm_statistics(X, axes, C, workers, any_tree, cuda_tree)
        root = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
        plain = W is None and B is None
        # CUDA's kernels compute in C and store to the output's format: a narrower output is rounded twice
        twice = cuda_tree and out.precision < C.precision
        final = steps if twice else last
        if folded:
            # x * r + (-r * mean), then the weight and the bias
            offset = multiply(multiply(root, -1.0, **steps), centre, **steps)
            u = _fused(X, root, offset, full, **(last if plain else steps))
        elif W is None and B is not None:
            # the kernel's scalar loop, (x - mean) r * 1 + b: GCC drops the 1 and fuses the rest, so the scaled
            # deviation's product is fused into the bias's sum or rounded first (CUDA's kernels alike)
            y = _fused(subtract(X, centre, **steps), root, B, full, **final)
            return multiply(y, 1.0, **last) if twice else y
        else:
            u = multiply(subtract(X, centre, **steps), root, **(final if plain else steps))
        y = u if plain else _affine(u, W, B, full, final)
        return multiply(y, 1.0, **last) if twice else y

    own = not (folded or any_tree or cuda_tree or rsqrt_ulps is not None)
    return _chained("layer_norm", "layer_norm", rounded, exact, fmt, chain, backward, own)


@ieee
def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, dtype: Format | str | None = None,
               rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Layer normalization over the last dimensions, which must have the shape
    ``normalized_shape`` (an int or a tuple of ints), as ``torch.nn.functional.layer_norm``.

    Each output element is the exact ``bias + weight * (x - mean) / sqrt(var + eps)``, the mean
    and the variance (with the count as its divisor) over its slice of the normalized shape,
    rounded once to ``dtype`` (default: the input's format), a floating-point format.
    ``weight`` and ``bias`` have the normalized shape and the input's dtype (None: 1 and 0).
    ``eps`` is taken by its exact value. The value is a dyadic plus a signed square root of a
    fraction of exact sums, rounded by integers: exactly where the root is rational, and
    otherwise from an enclosure that always decides it. Floating-point inputs.

    ``tolerance()`` bounds PyTorch's CPU sequence for float32 and float64 in the compute
    format: the mean and the variance as that kernel's ``RowwiseMoments`` computes them on
    every build PyTorch ships (the hull of their values; over its merge tree by Welford's
    lemma for an earlier result, another compute format, or ``standard="any_order"``),
    ``eps`` (rounded to the compute format) added, a square root and a division, each
    element less the mean, times that reciprocal root, and times the weight plus the bias,
    that last product fused into the sum or rounded first (with a bias and no weight, the
    product by the reciprocal root, as GCC compiles it). The other kernels are
    ``layer_norm_algorithm``'s methods, PyTorch's CUDA kernels its ``cuda_tree``. ``normal()`` is that sequence with every step rounded
    once and Welford's blocks merged as PyTorch's CPU kernel merges them at its narrowest
    vector (4 lanes up to float32's precision, 2 above), the ARM builds', for a 16-bit input by
    the kernel's 16-bit pass. ``x``, ``weight``
    and ``bias`` may also be earlier results.
    Proof: ``proofs/layer_norm.md``.
    """
    source = operand(x)
    weights, biases = (None if v is None else operand(v) for v in (weight, bias))

    def backward(grad, **options):
        return _layer_norm_backward(source, grad, normalized_shape, weights, biases, eps, **options)

    return _layer_norm(x, normalized_shape, weight, bias, eps, dtype, rounding, overflow, workers, backward)


def _layer_norm_gradients(x, grad, normalized_shape, weight, bias, eps, dtype, rounding, overflow, workers, any_tree=False, rsqrt_ulps=None,
                          cuda_tree=False) -> Result:
    X = _float_input("layer_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"layer_norm backward's output dtype must be a floating-point format, got {out.name}")
    shape, axes = _normalized_axes("layer_norm", X, normalized_shape)
    W, B = _parameter("layer_norm", "weight", weight, shape, fmt), _parameter("layer_norm", "bias", bias, shape, fmt)
    eps = float(eps)
    G = grad_operand("layer_norm", grad, X.array.shape, fmt)
    R = _Rows(X, axes)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    full, lead = X.array.shape, _leading_axes(X, axes)
    kept = full[: len(lead)] + (1,) * len(axes)  # a value per slice
    built = {}

    def per_slice(values: Result) -> Operand:
        return operand(values).take(range(R.outer), kept)

    def pieces(C) -> dict:
        """PyTorch's CPU backward kernel, step by step in the compute format."""
        if C in built:
            return built[C]
        steps = dict(workers=workers, dtype=C)
        centre, variance = _layer_norm_statistics(X, axes, C, workers, any_tree, cuda_tree)
        a = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
        if cuda_tree:
            built[C] = _cuda_layer_norm_backward(X, G, W, R, axes, shape, C, centre, a, last, per_slice)
            return built[C]
        scale = _quotient("divide", 1.0, _scalar(float(R.k), C), **steps)
        upstream = G.converted(C) if W is None else multiply(G, W, **steps)  # in C, as matmul's operands share a format
        # ds = sum(dy * w * x) and db = sum(dy * w) over each slice: sums of products
        row = (R.outer, 1, R.k)
        held = X if fmt == C else X.converted(C)  # matmul's operands share a format
        ds = per_slice(matmul(R.of(operand(upstream)).take(range(R.size), row), R.of(held).take(range(R.size), (R.outer, R.k, 1)), **steps))
        if W is None:
            db = _sum(G, axis=axes, keepdims=True, **steps)
        else:
            column = broadcast_to(W, full)
            db = per_slice(matmul(R.of(G).take(range(R.size), row), R.of(column).take(range(R.size), (R.outer, R.k, 1)), **steps))
        # b = (db * mean - ds) * a * a * a * scale; c = -b * mean - db * a * scale
        b = _fused(db, centre, ds, kept, beta=-1.0, **steps)
        for factor in (a, a, a, scale):
            b = multiply(b, factor, **steps)
        c = _fused(b, centre, multiply(multiply(db, a, **steps), scale, **steps), kept, alpha=-1.0, beta=-1.0, **steps)
        # dx = (a * dy * w + b * x) + c
        first = multiply(a, G, **steps)
        if W is not None:
            first = multiply(first, W, **steps)
        found = {"grad_x": add(_fused(b, X, first, full, **steps), c, **last)}
        if W is not None:
            # dw = sum over the slices of dy * (a * x + (-a * mean))
            normalized = _fused(a, X, multiply(multiply(a, -1.0, **steps), centre, **steps), full, **steps)
            products = multiply(G, normalized, **(steps if lead else last))
            found["grad_weight"] = _sum(products, axis=lead, **last) if lead else products
        built[C] = found
        return found

    rounded, exact = _input_gradient(_CENTERED, R, G, W, False, None, eps, out, rounding, overflow, workers)
    own = not (any_tree or cuda_tree or rsqrt_ulps is not None)
    gradients = {"grad_x": _chained("layer_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_x"], hold=own)}
    if W is not None:
        rounded, exact = _weight_gradient(_CENTERED, R, G, False, None, eps, shape, out, rounding, overflow, workers)
        gradients["grad_weight"] = _chained("layer_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_weight"], hold=own)
    if B is not None:
        # the bias's gradient is the slices' sum of grad: sum's own reference and bounds, or over CUDA's tree
        if cuda_tree and lead:
            gradients["grad_bias"] = _cuda_layer_norm_bias(G, R, shape, last)
        else:
            gradients["grad_bias"] = _sum(G, axis=lead, **last) if lead else add(G, 0.0, **last)
    return combined("layer_norm.backward", gradients)


def _cuda_layer_norm_backward(X: Operand, G: Operand, W, R: _Rows, axes: tuple, shape: tuple, C: Format, centre, a, last: dict, per_slice) -> dict:
    """grad_x and grad_weight of PyTorch's CUDA layer_norm backward kernels (``layer_norm_kernel.cu``: ``compute_gI`` and
    its vectorized twin, ``GammaBetaBackwardCUDAKernelTemplate``), step by step in C on the mean m and the reciprocal root
    a as the forward's model holds them, with d = fl(x - m): x1 = the row's sum of dy w and x2 = its sum of fl(fl(dy w) d)
    a, sums of products over ``compute_gI``'s tree (``_ln_row_tree``); term1 = fl(fl(1 / n) a); grad_x = fl(fl(<fl(fl(n w)
    dy) - fl(d a) x2> - x1) term1); grad_weight = the rows' sum of fl(dy d) a over the column sums' paths
    (``_ln_column_sums``). Each <a b + c> and each product in a sum fused or rounded first; a narrower output is the value
    in C rounded to it."""
    workers, out = last["workers"], last["dtype"]
    steps = dict(workers=workers, dtype=C)
    fmt = X.array.dtype
    full = X.array.shape
    twice = out.precision < C.precision
    final = steps if twice else last
    row, column = (R.outer, 1, R.k), (R.outer, R.k, 1)
    held_g = G if fmt == C else G.converted(C)  # matmul's operands share a format
    deviation = operand(subtract(X, centre, **steps))
    roots = R.of(broadcast_to(operand(a), full)).take(range(R.size), column)
    # the row sums over compute_gI's tree
    tree = _ln_row_tree(R.k)
    if W is None:
        x1 = per_slice(_tree_sum(R.of(G).take(range(R.size), (R.outer, R.k)), _ones(R.k, fmt), tree, exact_terms=True, **steps))
        weighted = held_g
    else:
        held_w = W if fmt == C else W.converted(C)
        x1 = per_slice(_tree_sum(R.of(held_g).take(range(R.size), row), R.of(broadcast_to(held_w, full)).take(range(R.size), column), tree, **steps))
        weighted = operand(multiply(G, W, **steps))
    terms = operand(multiply(weighted, deviation, **steps))
    x2 = per_slice(_tree_sum(R.of(terms).take(range(R.size), row), roots, tree, **steps))
    n = _scalar(float(R.k), C)
    term1 = multiply(_quotient("divide", 1.0, n, **steps), a, **steps)
    first = multiply(n, G, **steps) if W is None else multiply(multiply(n, W, **steps), G, **steps)
    inner = subtract(_fused(multiply(deviation, a, **steps), x2, first, full, alpha=-1.0, **steps), x1, **steps)
    grad_x = multiply(inner, term1, **final)
    found = {"grad_x": multiply(grad_x, 1.0, **last) if twice else grad_x}
    if W is not None:
        # each column's sum over the rows of fl(dy d) a: the rows as a batch of columns
        products = R.of(operand(multiply(G, deviation, **steps)))
        found["grad_weight"] = reshaped(_ln_column_sums(products, operand(a), R.k, R.outer, fmt, last), shape, None)
    return found


def _cuda_layer_norm_bias(G: Operand, R: _Rows, shape: tuple, last: dict) -> Result:
    """grad_bias by ``GammaBetaBackwardCUDAKernelTemplate``: each column's sum of dy over the rows (``_ln_column_sums``)."""
    return reshaped(_ln_column_sums(R.of(G), None, R.k, R.outer, G.array.dtype, last, exact_terms=True), shape, None)


@ieee
def _layer_norm_backward(x, grad, normalized_shape, weight=None, bias=None, eps=1e-5, *, dtype: Format | str | None = None,
                         rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``layer_norm(x, normalized_shape, weight, bias, eps)`` for the output
    gradient ``grad``: ``grad_x``, and ``grad_weight`` and ``grad_bias`` where they are given.

    Each element is the exact value rounded once. ``grad_x`` is a signed square root of a
    fraction of the slice's exact sums, rounded by integers. ``grad_weight`` adds one such
    root per slice, with different fractions; a sum that is exactly 0 or exactly rational is
    found by the roots' classes and rounded as a fraction, and any other is irrational and is
    rounded from enclosures refined until the rounding is certain. ``grad_bias`` is
    the exact sum of ``grad`` over the slices. ``tolerance()`` bounds PyTorch's CPU backward
    kernel, each of its steps in the compute format on Welford's mean and the reciprocal
    root as the forward's model holds them; for a float16 or bfloat16 ``x`` that kernel takes
    its steps in the dtype, which ``compute=`` the dtype describes. A slice with a value that is not finite among
    its elements, gradients or weights has NaN gradients. ``grad`` must have ``x``'s shape.
    ``x``, ``weight``, ``bias`` and ``grad`` may also be earlier results.
    """
    return _layer_norm_gradients(x, grad, normalized_shape, weight, bias, eps, dtype, rounding, overflow, workers)


layer_norm.backward = _layer_norm_backward

register(
    OpSpec(
        "batch_norm",
        boundaries={
            "moments": Uses("var", "in training, the mean and the variance of each channel, by two passes"),
            "shift": Uses("add", "the variance plus eps"),
            "root": Uses("rsqrt", "1 / sqrt of that sum: a square root and a division"),
            "alpha": Uses("multiply", "the reciprocal root times the weight"),
            "beta": Boundary("round", "the bias less mean * alpha: the product fused into the difference, or rounded first"),
            "affine": Boundary("round", "x * alpha + beta: the product fused into the sum, or rounded first"),
            "running": Boundary("round", "in training, momentum * statistic + (1 - momentum) * running statistic"),
        },
        guarantee="correctly_rounded",
        limitations=("integer, bool and complex inputs raise", "training takes more than one value per channel, as PyTorch does",
                     "momentum is a number: a cumulative average's 1 / count is the caller's"),
    )
)
register(
    OpSpec(
        "batch_norm.backward",
        boundaries={
            "grad_x": {"kernel": Boundary("round", "PyTorch's CPU backward kernel's steps, each rounded")},
            "grad_weight": {"product": Uses("multiply", "the channel's sum of (x - mean) * grad, times the reciprocal root")},
            "grad_bias": {"sum": Uses("sum", "grad summed over the channel")},
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


class _Channels:
    """A batch_norm input's layout: dimension 1 holds the channels, and a row is a channel's
    elements over the batch and the other dimensions."""

    def __init__(self, op: str, X: Operand) -> None:
        shape = X.array.shape
        if len(shape) < 2:
            raise ValueError(f"{op} takes an input of at least 2 dimensions (batch, channels, ...), got the shape {shape}")
        self.axes = (0,) + tuple(range(2, len(shape)))
        self.count = shape[1]
        self.kept = (1, self.count) + (1,) * (len(shape) - 2)  # a value per channel, as it broadcasts
        self.R = _Rows(X, self.axes)

    def each(self, values) -> Operand:
        """A value per channel, at every element of the input."""
        v = operand(values)
        return self.R.spread(v.take(range(self.count), (self.count,)))

    def one(self, values) -> Operand:
        """A value per channel in the shape that broadcasts against the input."""
        v = operand(values)
        return v.take(range(self.count), self.kept)


def _fused_same(a: Operand, b: Operand, c: Operand, *, alpha=1, beta=1, **options) -> Result:
    """``_fused`` for operands already of one shape."""
    shape = a.array.shape
    return reshaped(gemm(_cells(a), _cells(b), _cells(c), alpha=alpha, beta=beta, **options), shape, None)


def _batch_statistics(X: Operand, ch: _Channels, C: Format, workers, welford: bool, tree=None) -> tuple:
    """The channels' mean and biased variance in the compute format, as results in the shape that
    broadcasts: by two passes, with ``welford`` by Welford's method over any tree, or over a CUDA kernel's tree per
    level (``tree``: ("bn", N, HW) PyTorch's, ("cudnn", N, even) cuDNN's)."""
    if tree is not None:
        return _welford_pair(X, ch.axes, C, workers, tree)
    if welford:
        return _welford_pair(X, ch.axes, C, workers, False)
    centre = mean(X, axis=ch.axes, keepdims=True, dtype=C, workers=workers)
    return centre, _var_core("var", X, ch.axes, 0, True, C, Rounding.NEAREST_EVEN, None, workers, False)[0]


def _stored_statistics(X: Operand, ch: _Channels, C: Format, centre, variance, eps: float, rsqrt_ulps, workers) -> tuple:
    """The mean and 1 / sqrt(var + eps) as PyTorch's CPU kernel keeps them for an input narrower than the compute format
    with parameters of its own format (or none): each rounded to the input's format, and for bfloat16 the sum of the
    squared deviations and the variance, its quotient by the count as bfloat16 holds it, rounded there too."""
    fmt = X.array.dtype
    steps = dict(workers=workers, dtype=C)
    if fmt.name == "bfloat16":
        variance = _stored(_quotient("divide", _stored(_squares(X, ch, C, workers), fmt, C, workers), _held(ch.R.k, fmt), **steps), fmt, C, workers)
    invstd = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
    return _stored(centre, fmt, C, workers), _stored(invstd, fmt, C, workers)


def _stored(v, fmt: Format, C: Format, workers) -> Operand:
    """A value rounded to the format a kernel stores it in, held again in the compute format."""
    return operand(multiply(v, 1.0, dtype=fmt, workers=workers)).converted(C)


def _held(value: float, fmt: Format) -> float:
    """A number as a format holds it: rounded to its nearest value."""
    return float(asarray([float(value)], fmt).tolist()[0])


def _squares(X: Operand, ch: _Channels, C: Format, workers) -> Result:
    """Each channel's sum of squared deviations from its mean, by two passes in the compute format (var's model, divided
    by 1)."""
    return _var_core("var", X, ch.axes, ch.R.k - 1, True, C, Rounding.NEAREST_EVEN, None, workers, False)[0]


def _bfloat16_running(X: Operand, ch: _Channels, C: Format, given: Operand, variance: bool, momentum: float, workers, last: dict) -> Result:
    """A bfloat16 input's new running statistic as PyTorch's CPU kernel forms it with bfloat16 parameters: the momentum,
    1 - momentum, the mean, the sum of squared deviations and its quotient by the count less 1 (as bfloat16 holds that
    count) each in bfloat16, and m * mean + (1 - m) * running from bfloat16 products and sums (the variance's: m times
    the quotient, and the sum, in the compute format), rounded to the output."""
    fmt = X.array.dtype
    steps = dict(workers=workers, dtype=C)
    m = _held(momentum, fmt)
    kept = _stored(multiply(_scalar(_held(1 - m, fmt), C), given, **steps), fmt, C, workers)
    per = (ch.count,)
    if variance:
        unbiased = _stored(_quotient("divide", _stored(_squares(X, ch, C, workers), fmt, C, workers), _held(ch.R.k - 1, fmt), **steps), fmt, C, workers)
        total = add(multiply(unbiased.take(range(ch.count), per), _scalar(m, C), **steps), kept, **steps)
    else:
        centre = _stored(mean(X, axis=ch.axes, keepdims=True, dtype=C, workers=workers), fmt, C, workers).take(range(ch.count), per)
        total = add(_stored(multiply(centre, _scalar(m, C), **steps), fmt, C, workers), kept, **steps)
    return multiply(total, 1.0, **last)


def _cudnn_singleread(X: Operand, n: int, tree: tuple) -> bool:
    """Whether cuDNN's forward runs singleread (or singleread_spec), whose output is the folded y = fma(x, s, fl(b - fl(m
    s))), s = fl(w invstd), the form the CPU kernel's model takes."""
    return tree[0] == "cudnn" and _cudnn_kernel(n, tree[1], X.array.dtype.name, tree[2])[0] == "singleread"


def _cuda_kernel_tree(X: Operand, cuda_tree: bool, cudnn: bool, training: bool):
    """The per-level tree of batch_norm's CUDA statistics kernel the method names, or None. Each method models the NCHW
    kernels that run: ``cuda_tree`` raises in training for H W = 1, where PyTorch takes its channels-last kernels (a
    contiguous input whose stride of the channels is 1: a statistics tree and a backward of their own), and ``cudnn``
    raises for an input of fewer than 3 dimensions, which PyTorch never hands to cuDNN, for a batch of more than 880,801
    in training, which PyTorch hands to its own kernels (``cuda_tree``) instead, and in evaluation, where cuDNN runs an
    inference kernel no measurement has mapped. Both raise in training for 2**31 - 1 elements or more, where
    PyTorch hands nothing to cuDNN and its ``batch_norm_choose_impl`` takes its general kernels (``canUse32BitIndexMath``
    fails): var_mean's reduction and the unfused backward (``proofs/batch_norm.md``, CUDA's methods)."""
    if not (cuda_tree or cudnn):
        return None
    shape = X.array.shape
    N, HW = shape[0], math.prod(shape[2:])
    if training and math.prod(shape) >= _INT32_MAX:
        raise ValueError(f"cuda_tree and cudnn model the kernels PyTorch runs in training for fewer than 2**31 - 1 elements; for the shape {shape} "
                         "CUDA runs its general kernels, which no method models")
    if cudnn and len(shape) < 3:
        raise ValueError(f"cudnn models cuDNN's NCHW kernels, which PyTorch uses for inputs of at least 3 dimensions, got the shape {shape}")
    if cudnn and not training:
        raise ValueError("cudnn models cuDNN's training kernels; its inference kernel is not measured, so evaluation has no cudnn bound")
    if cudnn and N > _CUDNN_TRAINING_BATCH:
        raise ValueError(f"cudnn models cuDNN's kernels, which PyTorch uses in training for a batch of at most 880,801; for the batch {N} it "
                         "runs its own kernels, which cuda_tree models")
    if cuda_tree and training and HW == 1:
        raise ValueError(f"cuda_tree models PyTorch's NCHW statistics kernel; for one position per image (the shape {shape}) CUDA runs its "
                         "channels-last kernels, which no method models")
    return ("bn", N, HW) if cuda_tree else ("cudnn", N, HW % 2 == 0)


def _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps, dtype, rounding, overflow, workers, backward, centered=False,
                welford=False, rsqrt_ulps=None, cuda_tree=False, cudnn=False) -> Result:
    X = _float_input("batch_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"batch_norm's output dtype must be a floating-point format, got {out.name}")
    ch = _Channels("batch_norm", X)
    R, per = ch.R, (ch.count,)
    pfmt = _parameter_format("batch_norm", {"weight": weight, "bias": bias, "running_mean": running_mean, "running_var": running_var}, fmt)
    mixed = pfmt != fmt  # float32 parameters beside a 16-bit input: PyTorch's mixed-precision kernel
    W, B = _parameter("batch_norm", "weight", weight, per, pfmt), _parameter("batch_norm", "bias", bias, per, pfmt)
    M, V = _parameter("batch_norm", "running_mean", running_mean, per, pfmt), _parameter("batch_norm", "running_var", running_var, per, pfmt)
    # the references read the parameters in the input's layout: a mixed input widened to float32, exactly
    Rr = _Channels("batch_norm", X.converted(pfmt)).R if mixed else R
    eps = float(eps)
    if (M is None) != (V is None):
        raise ValueError("batch_norm takes running_mean and running_var together")
    if not training and M is None:
        raise ValueError("batch_norm in evaluation takes running_mean and running_var")
    if training and R.k < 2:
        raise ValueError(f"batch_norm in training takes more than one value per channel, got the shape {X.array.shape}")
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    full = X.array.shape
    mode = _CENTERED if training else _GIVEN
    kernel_tree = _cuda_kernel_tree(X, cuda_tree, cudnn, training)
    rounded, exact = _reference(mode, Rr, W, B, True, None if training else (M, V), eps, out, rounding, overflow, workers)

    own = not (centered or welford or cuda_tree or cudnn or rsqrt_ulps is not None)  # the operation's own model, not a named algorithm's

    def statistics(C) -> tuple:
        if training:
            return _batch_statistics(X, ch, C, workers, welford, kernel_tree)
        return ch.one(M), ch.one(V)

    def chain(C) -> Result:
        steps = dict(workers=workers, dtype=C)
        centre, variance = statistics(C)
        invstd = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
        if training and not (centered or welford or kernel_tree or mixed) and C.precision > fmt.precision:
            # the kernel keeps the statistics in its parameters' format: the input's here (or none given); float32
            # parameters (mixed) keep them in float32, which the compute format holds
            return folded(*_stored_statistics(X, ch, C, centre, variance, eps, rsqrt_ulps, workers), steps)
        if kernel_tree is not None and not _cudnn_singleread(X, R.k, kernel_tree):
            # CUDA's order: fma(fl(w fl(x - mean)), invstd, b)
            deviation = subtract(X, centre, **steps)
            weighted = deviation if W is None else multiply(deviation, ch.one(W), **steps)
            if B is None:
                return multiply(weighted, invstd, **last)
            return _fused_same(operand(weighted), ch.each(invstd), ch.each(B), **last)
        if centered:
            # the kernels that subtract the mean first, in either order of the two products; the wider of the two
            deviation = subtract(X, centre, **steps)
            first = multiply(deviation, invstd, **steps)
            second = multiply(deviation, ch.one(W), **steps) if W is not None else None
            orders = [_affine_channels(first, W, B, ch, full, last)]
            if second is not None:
                bias_term = ch.each(B) if B is not None else None
                orders.append(_fused_same(operand(second), ch.each(invstd), bias_term, **last) if bias_term is not None
                              else multiply(second, invstd, **last))
            return orders[0] if len(orders) == 1 else _either(orders)
        return folded(centre, invstd, steps)

    def folded(centre, invstd, steps) -> Result:
        alpha = invstd if W is None else multiply(invstd, ch.one(W), **steps)
        # beta = bias - mean * alpha, and y = x * alpha + beta
        if B is None:
            beta = multiply(multiply(centre, -1.0, **steps), alpha, **steps)
        else:
            beta = _fused_same(operand(centre), operand(alpha), ch.one(B), alpha=-1.0, **steps)
        return _fused_same(X, ch.each(alpha), ch.each(beta), **last)

    if not training or M is None:
        return _chained("batch_norm", "output", rounded, exact, fmt, chain, backward, own)
    result = _chained("batch_norm", "output", rounded, exact, fmt, chain, None, own)
    # the new running statistics: fractions of the channels' exact sums
    momentum = float(momentum)
    if not math.isfinite(momentum):
        raise ValueError(f"momentum must be a finite number, got {momentum!r}")
    mn, md = momentum.as_integer_ratio()
    # the running statistics stay in their own format: float32 for mixed parameters
    rout = pfmt if mixed and dtype is None else out
    options = encode_options(rout, rounding, overflow)
    codes = _float_codes(rout, options["rounding"], options["overflow"])
    kept_last = dict(last, dtype=rout)
    outputs = {"output": result}
    for name, given, variance in (("running_mean", M, False), ("running_var", V, True)):
        calls = [functools.partial(_native.norm_running_reference, variance, *_data(Rr.rows.array), Rr.k, _little(given), False, mn, -(md.bit_length() - 1),
                                   rout._layout, *codes, r0, r1) for r0, r1 in Rr.tiles]
        encodings, flags, midpoints = _native.joined(_native.run(calls, workers), 3)

        def running(C, given=given, variance=variance) -> Result:
            steps = dict(workers=workers, dtype=C)
            if fmt.name == "bfloat16" and not (welford or kernel_tree or mixed or centered) and C.precision > fmt.precision:
                # bfloat16 parameters: the contiguous kernel's steps in bfloat16 (the non-contiguous one's, centered's,
                # take a double momentum: compute= the dtype bounds them)
                return _bfloat16_running(X, ch, C, given, variance, momentum, workers, last)
            if variance and kernel_tree is not None and _cudnn_singleread(X, R.k, kernel_tree):
                # cuDNN's singleread: fma(fl(momentum var), fl(n / (n - 1)), fl((1 - momentum) running))
                scaled = operand(multiply(statistics(C)[1], _scalar(momentum, C), **steps)).take(range(ch.count), per)
                kept = multiply(subtract(_scalar(1.0, C), _scalar(momentum, C), **steps), given, **steps)
                factor = broadcast_to(operand(_scalar(R.k / (R.k - 1), C)), per)
                return _fused_same(scaled, factor, operand(kept), **kept_last)
            if variance and kernel_tree is not None:
                # the CUDA kernels' unbiased variance: the biased one times fl(n / (n - 1)), each rounded
                biased = statistics(C)[1]
                statistic = operand(multiply(biased, _scalar(R.k / (R.k - 1), C), **steps)).take(range(ch.count), per)
            elif variance:
                # the unbiased variance, as the kernel divides its sum of squares by n - 1
                statistic = _var_core("var", X, ch.axes, 1, False, C, Rounding.NEAREST_EVEN, None, workers, welford)[0]
            elif kernel_tree is not None:
                statistic = operand(statistics(C)[0]).take(range(ch.count), per)
            else:
                statistic = mean(X, axis=ch.axes, dtype=C, workers=workers) if not welford else operand(
                    _welford_pair(X, ch.axes, C, workers, False)[0]).take(range(ch.count), per)
            kept = multiply(subtract(_scalar(1.0, C), _scalar(momentum, C), **steps), given, **steps)
            return _fused_same(broadcast_to(operand(_scalar(momentum, C)), per), operand(statistic), operand(kept), **kept_last)

        outputs[name] = _chained("batch_norm", name, Array(rout, per, encodings), ExactArray._from_storage(per, 1, flags, midpoints), fmt, running, None, own)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {name: r._bounds_of(compute, ulps, flush, standard, workers) for name, r in outputs.items()}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {name: r.normal(compute, flush_to_zero=flush, workers=workers) for name, r in outputs.items()}

    return Result("batch_norm", "correctly_rounded", {name: r._single() for name, r in outputs.items()}, {name: r.exact for name, r in outputs.items()},
                  tolerance, backward, normal, named=True)


def _affine_channels(u, W, B, ch: _Channels, full: tuple, last: dict) -> Result:
    """``u * weight + bias`` with a weight and a bias per channel, to the output."""
    if W is not None and B is not None:
        return _fused_same(operand(u), ch.each(W), ch.each(B), **last)
    if W is not None:
        return multiply(u, ch.one(W), **last)
    if B is not None:
        return add(u, ch.one(B), **last)
    return add(u, 0.0, **last)


def _hull(results: list) -> Result:
    """One result, or ``_either``'s union of their bounds."""
    return results[0] if len(results) == 1 else _either(results)


def _either(results: list) -> Result:
    """A result that any of ``results`` may be: the bounds are their union."""
    first = results[0]

    def tolerance(compute, ulps, flush, standard, workers=None):
        found = [r._bounds_of(compute, ulps, flush, standard, workers) for r in results]
        return {"y": _widest(first._single(), found, workers)}

    def normal(compute, flush, workers=None):
        return {"y": first.normal(compute, flush_to_zero=flush, workers=workers)}

    return Result("batch_norm", "correctly_rounded", {"y": first._single()}, {"y": first.exact}, tolerance, None, normal)


@ieee
def batch_norm(x, running_mean=None, running_var=None, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5, *,
               dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               workers: int | None = None) -> Result:
    """Batch normalization over each channel (dimension 1), as
    ``torch.nn.functional.batch_norm``.

    ``output`` is the exact ``bias + weight * (x - mean) / sqrt(var + eps)`` per element,
    rounded once to ``dtype`` (default: the input's format), a floating-point format. In
    training the mean and the variance (with the count as its divisor) are the channel's own,
    over the batch and the dimensions after the channels, and with running statistics given
    the result also has ``running_mean`` and ``running_var``, each
    ``(1 - momentum) * running + momentum * statistic`` with the channel's mean and its
    unbiased variance, exact fractions rounded once. In evaluation the mean and the variance
    are ``running_mean`` and ``running_var``. ``weight``, ``bias`` and the running statistics
    have one element per channel and the input's dtype, or for a float16 or bfloat16 input all
    float32, as PyTorch's mixed-precision kernel takes them (the running statistics and the
    parameters' gradients are then float32). ``dtype``, where given, is the format of every
    output, the running statistics included. ``eps`` and ``momentum`` are taken by
    their exact values. Floating-point inputs; training takes more than one value per channel.

    ``tolerance()`` bounds PyTorch's CPU sequence for a contiguous or channels-last input in
    the compute format: the statistics as ``mean`` and ``var`` bound the two-pass method,
    ``eps`` added, a square root and a division, ``alpha`` the reciprocal root times the
    weight, ``beta`` the bias less ``mean * alpha``, and ``x * alpha + beta``, each product
    before a sum fused into it or rounded first. In training on an input narrower than the
    compute format (float16, bfloat16), the kernel keeps the mean and the reciprocal root in
    its parameters' format: the input's (and for bfloat16 also the sum of squared deviations,
    the variance, and the running statistics' steps), or float32 for float32 parameters (mixed
    precision), each as the parameters given say. The other kernels are
    ``batch_norm_algorithm``'s methods. ``x`` and the parameters may also be earlier results.
    Proof: ``proofs/batch_norm.md``.
    """
    source = operand(x)
    held = tuple(None if v is None else operand(v) for v in (running_mean, running_var, weight, bias))

    def backward(grad, **options):
        return _batch_norm_backward(source, grad, *held, training, eps, **options)

    return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps, dtype, rounding, overflow, workers, backward)


def _batch_norm_gradients(x, grad, running_mean, running_var, weight, bias, training, eps, dtype, rounding, overflow, workers, welford=False,
                          rsqrt_ulps=None, cuda_tree=False, cudnn=False) -> Result:
    X = _float_input("batch_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"batch_norm backward's output dtype must be a floating-point format, got {out.name}")
    ch = _Channels("batch_norm", X)
    R, per = ch.R, (ch.count,)
    pfmt = _parameter_format("batch_norm", {"weight": weight, "bias": bias, "running_mean": running_mean, "running_var": running_var}, fmt)
    mixed = pfmt != fmt
    W, B = _parameter("batch_norm", "weight", weight, per, pfmt), _parameter("batch_norm", "bias", bias, per, pfmt)
    M, V = _parameter("batch_norm", "running_mean", running_mean, per, pfmt), _parameter("batch_norm", "running_var", running_var, per, pfmt)
    eps = float(eps)
    if not training and (M is None or V is None):
        raise ValueError("batch_norm in evaluation takes running_mean and running_var")
    G = grad_operand("batch_norm", grad, X.array.shape, fmt)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    # the parameters' gradients in their own format (float32 for mixed parameters, as PyTorch gives them); the
    # references read a mixed input and gradient widened to float32, exactly
    plast = dict(last, dtype=pfmt if mixed and dtype is None else out)
    Rr, Gr_ = (_Channels("batch_norm", X.converted(pfmt)).R, G.converted(pfmt)) if mixed else (R, G)
    mode = _CENTERED if training else _GIVEN
    built = {}

    def pieces(C) -> dict:
        """PyTorch's CPU backward kernel, step by step in the compute format."""
        if C in built:
            return built[C]
        steps = dict(workers=workers, dtype=C)
        centre, variance = (_batch_statistics(X, ch, C, workers, welford, _cuda_kernel_tree(X, cuda_tree, cudnn, training)) if training
                            else (ch.one(M), ch.one(V)))
        # the forward stored the mean and the reciprocal root in the parameters' format, the input's here (or none
        # given), and the backward reads them back
        stored = training and not (welford or kernel or mixed) and C.precision > fmt.precision
        if stored:
            centre, invstd = _stored_statistics(X, ch, C, centre, variance, eps, rsqrt_ulps, workers)
        else:
            invstd = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
        if rsqrt_ulps is None and C.precision < float64.precision and not stored:
            # the backward kernel forms 1 / sqrt(var + eps) in float64 and rounds it once: either value
            wide_sum = add(variance, _scalar(eps, float64), dtype=float64, workers=workers)
            invstd = _either([invstd, _rsqrt_forward(wide_sum, C, Rounding.NEAREST_EVEN, None, workers, _RSQRT)])
        deviation = subtract(X, centre, **steps)
        # dotp = the channel's sum of (x - mean) * dy: a sum of products
        row, column = (R.outer, 1, R.k), (R.outer, R.k, 1)
        upstream = G if fmt == C else G.converted(C)  # matmul's operands share a format
        dot_rows = (R.of(operand(deviation)).take(range(R.size), row), R.of(upstream).take(range(R.size), column))
        count = _scalar(float(R.k), C)
        if kernel is not None:
            # the CUDA kernels' sums over their own trees: grad_x's, and the hull of those grad_weight's may take
            x_tree, w_trees = _bn_sum_trees(kernel, X.array.shape, fmt.name, training)
            dots = {tree: _tree_sum(*dot_rows, tree, **steps) for tree in {x_tree, *w_trees}}
            dotp = operand(dots[x_tree]).take(range(ch.count), ch.kept)
            dotp_w = operand(_hull([dots[tree] for tree in w_trees])).take(range(ch.count), ch.kept)
        else:
            dotp = dotp_w = operand(matmul(*dot_rows, **steps)).take(range(ch.count), ch.kept)
        if training and kernel is not None:
            total = _tree_sum(R.of(G).take(range(R.size), (R.outer, R.k)), _ones(R.k, fmt), x_tree, exact_terms=True, **steps)
            built[C] = _cuda_backward(kernel, R, ch, fmt, C, upstream, operand(deviation), dotp, operand(total).take(range(ch.count), ch.kept), invstd, W,
                                      last, plast, dotp_w)
            return built[C]
        if not training and kernel is not None and W is not None:
            # CUDA's fused backward kernel computes fl(dy fl(invstd w)), its elementwise evaluation kernel fl(fl(dy w)
            # invstd): either one
            fused = multiply(G, multiply(invstd, ch.one(W), **steps), **last)
            found = {"grad_x": _either([fused, multiply(multiply(G, ch.one(W), **steps), invstd, **last)])}
        else:
            if training:
                # k = dotp * invstd * invstd / N; gm = sum(dy) / N; dx = ((dy - gm) - (x - mean) * k) * invstd * w
                k = _quotient("divide", multiply(multiply(dotp, invstd, **steps), invstd, **steps), count, **steps)
                total = _sum(G, axis=ch.axes, keepdims=True, **steps)
                gm = _quotient("divide", total, count, **steps)
                inner = _fused_same(operand(deviation), ch.each(k), operand(subtract(G, gm, **steps)), alpha=-1.0, **steps)
                scaled = multiply(inner, invstd, **(steps if W is not None else last))
            else:
                scaled = multiply(G, invstd, **(steps if W is not None else last))
            found = {"grad_x": scaled if W is None else multiply(scaled, ch.one(W), **last)}
        if W is not None:
            found["grad_weight"] = multiply(operand(dotp_w).take(range(ch.count), per), operand(invstd).take(range(ch.count), per), **plast)
        built[C] = found
        return found

    stats_var = None if training else V
    kernel = _cuda_kernel_tree(X, cuda_tree, cudnn, training)
    rounded, exact = _input_gradient(mode, Rr, Gr_, W, True, stats_var, eps, out, rounding, overflow, workers)
    own = not (welford or cuda_tree or cudnn or rsqrt_ulps is not None)
    gradients = {"grad_x": _chained("batch_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_x"], hold=own)}
    if W is not None:
        rounded, exact = _weight_gradient(mode, Rr, Gr_, True, None if training else (M, V), eps, per, plast["dtype"], rounding, overflow, workers)
        gradients["grad_weight"] = _chained("batch_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_weight"], hold=own)
    if B is not None:
        if kernel is None:
            gradients["grad_bias"] = _sum(G, axis=ch.axes, **plast)
        else:
            # the channels' sums of dy over the trees the CUDA kernels may take
            rows = R.of(G).take(range(R.size), (R.outer, R.k))
            trees = _bn_sum_trees(kernel, X.array.shape, fmt.name, training)[1]
            gradients["grad_bias"] = reshaped(_hull([_tree_sum(rows, _ones(R.k, fmt), tree, exact_terms=True, **plast) for tree in trees]), per, None)
    return combined("batch_norm.backward", gradients)


def _cudnn_backward_kernel(n: int, fmt_name: str, even: bool) -> str:
    """cuDNN's NCHW training backward kernel (cudnn-batchnorm-model.md, Backward): float64 kernel_new; float32 and float16
    with an odd H W singleread up to 6,144 elements a channel; float16 with an even H W singleread_spec up to 26,624
    (bounded by singleread's form); kernel_new past them."""
    if fmt_name == "float16" and even:
        return "singleread" if n <= 26624 else "kernel_new"
    return "singleread" if fmt_name in ("float32", "float16") and n <= 6144 else "kernel_new"


def _cuda_backward(kernel: tuple, R, ch: _Channels, fmt: Format, C: Format, upstream: Operand, deviation: Operand, dotp, total, invstd, W, last: dict,
                   plast: dict, dotp_w) -> dict:
    """grad_x and grad_weight of CUDA's training backward kernels, step by step in the compute format, from SA = the
    channel's sum of dy (``total``), SB = its sum of dy fl(x - m) (``dotp``), d = fl(x - m) (``deviation``), and r = fl(1 /
    n). PyTorch's (Normalization.cuh, batch_norm_backward_kernel): fl(fl(<dy - d fl(fl(fl(SB r) invstd) invstd)> - fl(SA
    r)) fl(invstd w)). cuDNN's kernel_new: fl(w fl(invstd fl(<dy - d c> - fl(SA r)))), c = fl(fl(fl(SB r) invstd) invstd);
    its singleread: <-d fl(k1 c') + <k1 dy - fl(k1 fl(SA r))>>, k1 = fl(w invstd), c' = fl(fl(fl(SB invstd) invstd) r).
    grad_weight fl(SB invstd) in each, SB there ``dotp_w`` (the sums over the trees grad_weight's kernels may take), to the
    parameters' format (``plast``). Each <a b + c> fused or the product rounded first."""
    steps = dict(workers=last["workers"], dtype=C)
    per = (ch.count,)
    r = _quotient("divide", 1.0, _scalar(float(R.k), C), **steps)
    mdy = multiply(total, r, **steps)
    weighted = invstd if W is None else multiply(invstd, ch.one(W), **steps)
    form = "native" if kernel[0] == "bn" else _cudnn_backward_kernel(R.k, fmt.name, kernel[2])
    if form == "singleread":
        c = multiply(multiply(multiply(dotp, invstd, **steps), invstd, **steps), r, **steps)
        partial = _fused_same(ch.each(weighted), upstream, ch.each(multiply(multiply(weighted, mdy, **steps), -1.0, **steps)), **steps)
        grad_x = _fused_same(deviation, ch.each(multiply(weighted, c, **steps)), operand(partial), alpha=-1.0, **last)
    else:
        c = multiply(multiply(multiply(dotp, r, **steps), invstd, **steps), invstd, **steps)
        inner = subtract(_fused_same(deviation, ch.each(c), upstream, alpha=-1.0, **steps), mdy, **steps)
        if form == "native":
            grad_x = multiply(inner, weighted, **last)
        else:
            scaled = multiply(inner, invstd, **steps)
            grad_x = multiply(scaled, ch.one(W), **last) if W is not None else multiply(scaled, 1.0, **last)
    found = {"grad_x": grad_x}
    if W is not None:
        found["grad_weight"] = multiply(operand(dotp_w).take(range(ch.count), per), operand(invstd).take(range(ch.count), per), **plast)
    return found


@ieee
def _batch_norm_backward(x, grad, running_mean=None, running_var=None, weight=None, bias=None, training=False, eps=1e-5, *,
                         dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                         workers: int | None = None) -> Result:
    """Gradients of ``batch_norm``'s ``output`` for its gradient ``grad``: ``grad_x``, and
    ``grad_weight`` and ``grad_bias`` where they are given.

    Each element is the exact value rounded once: ``grad_x`` and ``grad_weight`` are signed
    square roots of fractions of the channel's exact sums, rounded by integers, and
    ``grad_bias`` is the channel's exact sum of ``grad``. ``tolerance()`` bounds PyTorch's CPU
    backward kernel, each of its steps in the compute format on the statistics and the
    reciprocal root as the forward's model holds them: in training, for a float16 or bfloat16
    ``x`` with parameters in its dtype (or none), the mean and the reciprocal root the forward
    stored in that dtype. ``grad_weight`` and ``grad_bias`` are in the parameters' format, float32
    for float32 parameters beside a 16-bit ``x``, unless ``dtype`` is given, which sets the
    format of every gradient.
    In training a channel with a value that
    is not finite among its elements, gradients or weight has NaN gradients; in evaluation
    ``grad_x`` and ``grad_weight`` follow IEEE's rules element by element. ``grad`` must have
    ``x``'s shape. ``x``, the parameters and ``grad`` may also be earlier results.
    """
    return _batch_norm_gradients(x, grad, running_mean, running_var, weight, bias, training, eps, dtype, rounding, overflow, workers)


batch_norm.backward = _batch_norm_backward


# ---- group_norm (proofs/group_norm.md)

register(
    OpSpec(
        "group_norm",
        boundaries={
            "moments": Uses("var", "the mean and the variance of each group, by Welford's method as PyTorch's CPU kernel computes it on each build"),
            "root": Boundary("round", "1 / sqrt(var + eps) in float64 (the sum, the square root and the division each rounded), then rounded once"),
            "scale": Uses("multiply", "the root times the channel's weight"),
            "bias": Boundary("round", "the bias less scale * mean: the product fused into the difference, or rounded first"),
            "affine": Boundary("round", "x * scale + bias: the product fused into the sum, or rounded first"),
        },
        guarantee="correctly_rounded",
        limitations=("integer, bool and complex inputs raise",),
    )
)
register(
    OpSpec(
        "group_norm.backward",
        boundaries={
            "grad_x": {"kernel": Boundary("round", "PyTorch's CPU backward kernel's steps, each rounded; its sums of products in any order")},
            "grad_weight": {"sum": Boundary("accumulate", "the channel's sum over the batch of (ds - db * mean) * r, in any order", "dot")},
            "grad_bias": {"sum": Uses("sum", "grad summed over the batch and the channel's positions")},
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


class _Groups:
    """A group_norm input's layout: (N, C, ...) with its C channels in G groups of D; a group's row is its D channels'
    H W elements each, D H W in all, in row-major order (so the rows are the input's own order, N G of them)."""

    def __init__(self, op: str, X: Operand, num_groups) -> None:
        shape = X.array.shape
        if len(shape) < 2:
            raise ValueError(f"{op} takes an input of at least 2 dimensions (batch, channels, ...), got the shape {shape}")
        if isinstance(num_groups, bool) or not isinstance(num_groups, int) or num_groups < 1 or shape[1] % num_groups:
            raise ValueError(f"{op}'s num_groups must be a positive divisor of the channels, {shape[1]}, got {num_groups!r}")
        self.X, self.shape = X, shape
        self.N, self.C, self.G = shape[0], shape[1], num_groups
        self.D, self.HW = self.C // self.G, math.prod(shape[2:])
        self.k = self.D * self.HW
        self.kept = (self.N, self.C) + (1,) * (len(shape) - 2)  # a value per (sample, channel), as it broadcasts

    def rows(self, A: Operand, g: int) -> Operand:
        """Group g's rows, one per sample, of an operand of the input's shape."""
        N, G, k = self.N, self.G, self.k
        return A.take(_tiled(range(g * k, (g + 1) * k), G * k, N), (N, k))

    def expanded(self, P: Operand | None, g: int) -> Operand | None:
        """A per-channel parameter at each element of group g's row, or None."""
        if P is None:
            return None
        return P.take(_tiled(array("q", [g * self.D]) * self.HW, 1, self.D), (self.k,))

    def view(self, A) -> Operand:
        """An operand of the input's shape as (N, G, D H W)."""
        A = operand(A)
        return A.take(range(A.array.size), (self.N, self.G, self.k))

    def per_channel(self, per_group) -> Operand:
        """A value per (sample, group), of shape (N, G, 1), at each (sample, channel), as it broadcasts."""
        return operand(per_group).take(_tiled(_native.strided_positions((self.G, self.D), (1, 0)), self.G, self.N), self.kept)

    def channels(self, P: Operand) -> Operand:
        """A per-channel parameter in the shape that broadcasts against the input."""
        return P.take(range(self.C), (1, self.C) + (1,) * (len(self.shape) - 2))

    def assembled(self, parts: list, out: Format) -> tuple:
        """The rounded array and exact entries of the input's shape from each group's (rows, entries), in group order."""
        N, G, k = self.N, self.G, self.k
        total = N * G * k
        encodings = b"".join(bytes(take_elements(r, range(r.size), (r.size,)).buffer) for r, _ in parts)
        flags = b"".join(e._storage()[0] for _, e in parts)
        midpoints = b"".join(e._storage()[1] for _, e in parts)
        order = _tiled(_native.strided_positions((G, k), (N * k, 1)), k, N)  # input element (n, g, j): part g's row n, element j
        return take_elements(Array(out, (total,), encodings), order, self.shape), ExactArray._from_storage((total,), 1, flags, midpoints).take(order, self.shape)


def _group_root(variance, eps: float, C: Format, rsqrt_ulps, workers) -> Result:
    """r = 1 / sqrt(var + eps): PyTorch's CPU kernel's in float64 (eps a double; the sum, the square root and the division
    each rounded) rounded once to C; with ``rsqrt_ulps`` the sum in C and one library function within that many ulps."""
    if rsqrt_ulps is not None:
        return _reciprocal_root(add(variance, _scalar(eps, C), dtype=C, workers=workers), C, rsqrt_ulps, workers)
    return _rsqrt_forward(add(variance, _scalar(eps, float64), dtype=float64, workers=workers), C, Rounding.NEAREST_EVEN, None, workers, _RSQRT)


def _clamped(r: Result) -> Result:
    """A result whose values below 0 become 0 (``std::max(var, 0)``): its bounds' ends raised to 0, element by element."""

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        b = r._bounds_of(compute, ulps, flush, standard, workers)
        flat = (b.low.size,)

        def raised(a: Array) -> Array:
            values = take_elements(a, range(a.size), flat).tolist()
            return Array.from_values(a.dtype, flat, [max(v, 0.0) for v in values]).reshape(a.shape)

        return Bounds(b.tolerance, raised(b.low), raised(b.high), b.flags)

    return r._with_bounds(bounds)


def _group_sums(view: Operand, k: int, C: Format, workers) -> tuple:
    """Each group's S = sum of x and S2 = sum of x x, as sums of products in any order (matmul of the row with ones and
    with itself), shape (N, G, 1)."""
    N, G = view.array.shape[:2]
    held = view if view.array.dtype == C else view.converted(C)
    across, down = held.take(range(N * G * k), (N, G, 1, k)), held.take(range(N * G * k), (N, G, k, 1))
    ones = operand(_filled_like(1.0, C, (N, G, k, 1)))
    S = operand(matmul(across, ones, dtype=C, workers=workers)).take(range(N * G), (N, G, 1))
    S2 = operand(matmul(across, down, dtype=C, workers=workers)).take(range(N * G), (N, G, 1))
    return S, S2


def _sum_forms(view: Operand, k: int, C: Format, workers) -> list:
    """The (mean, variance) pairs of the kernels that take the statistics from S and S2: PyTorch's CPU channels-last
    kernel, m = fl(S s) and max(0, <S2 s - m m>) with s = fl(1 / n) (either product fused into the difference, or both
    rounded first), and MPS's, m = fl(S / n) and fl(fl(fl(S2 - fl(fl(2 m) S)) / n) + fl(m m))."""
    steps = dict(workers=workers, dtype=C)
    S, S2 = _group_sums(view, k, C, workers)
    s = _quotient("divide", 1.0, _scalar(float(k), C), **steps)
    centre = multiply(S, s, **steps)
    squares, scaled = multiply(centre, centre, **steps), multiply(S2, s, **steps)
    cpu = _clamped(_either([_fused(S2, s, multiply(squares, -1.0, **steps), (*S2.array.shape,), **steps),
                            _fused(centre, centre, scaled, (*S2.array.shape,), alpha=-1.0, **steps)]))
    n = _scalar(float(k), C)
    middle = _quotient("divide", S, n, **steps)
    twice = multiply(multiply(middle, 2.0, **steps), S, **steps)
    mps = add(_quotient("divide", subtract(S2, twice, **steps), n, **steps), multiply(middle, middle, **steps), **steps)
    return [(centre, cpu), (middle, mps)]


def _filled_like(value: float, C: Format, shape: tuple) -> Array:
    one = asarray([value], C)
    return Array(C, shape, bytes(one.buffer) * math.prod(shape))


def _group_norm(x, num_groups, weight, bias, eps, dtype, rounding, overflow, workers, backward, any_tree=False, sum_of_squares=False,
                rsqrt_ulps=None, cuda_tree=False) -> Result:
    X = _float_input("group_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"group_norm's output dtype must be a floating-point format, got {out.name}")
    Gr = _Groups("group_norm", X, num_groups)
    W, B = _parameter("group_norm", "weight", weight, (Gr.C,), fmt), _parameter("group_norm", "bias", bias, (Gr.C,), fmt)
    eps = float(eps)
    parts = [_reference(_CENTERED, _Rows(Gr.rows(X, g), (1,)), Gr.expanded(W, g), Gr.expanded(B, g), False, None, eps, out, rounding, overflow, workers)
             for g in range(Gr.G)]
    rounded, exact = Gr.assembled(parts, out)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    full = X.array.shape

    def output(centre, root, steps, mps: bool = False) -> Result:
        mc, rc = Gr.per_channel(centre), Gr.per_channel(root)
        if mps:
            # MPS, and CUDA's kernel for H W = 1: ((x - mean) r) w + b, the last sum fused or not
            u = multiply(subtract(X, mc, **steps), rc, **(steps if (W is not None or B is not None) else last))
            if W is not None and B is not None:
                return _fused(u, Gr.channels(W), Gr.channels(B), full, **last)
            if W is not None:
                return multiply(u, Gr.channels(W), **last)
            return add(u, Gr.channels(B), **last) if B is not None else u
        if W is None and B is None:
            return multiply(subtract(X, mc, **steps), rc, **last)
        # the CPU kernel's folded form: scale = r w, bias = -scale mean + b, y = x scale + bias, each multiply-add fused or not
        scale = rc if W is None else multiply(rc, Gr.channels(W), **steps)
        if B is None:
            offset = multiply(multiply(scale, -1.0, **steps), mc, **steps)
        else:
            offset = _fused(scale, mc, Gr.channels(B), Gr.kept, alpha=-1.0, **steps)
        return _fused(X, scale, offset, full, **last)

    held_eps = _held(eps, fmt) if cuda_tree else eps  # CUDA's kernel takes eps in the input's format

    def chain(C) -> Result:
        steps = dict(workers=workers, dtype=C)
        view = Gr.view(X)
        if not sum_of_squares:
            centre, variance = _welford_pair(view, (2,), C, workers, _group_tree(Gr, any_tree, cuda_tree))
            return output(centre, _group_root(variance, held_eps, C, rsqrt_ulps, workers), steps, mps=cuda_tree and Gr.HW == 1)
        # the variance from sums: the CPU's channels-last form and MPS's, each with its own output
        (cm, cpu), (mm, mps) = _sum_forms(view, Gr.k, C, workers)
        return _either([output(cm, _group_root(cpu, eps, C, rsqrt_ulps, workers), steps),
                        output(mm, _group_root(mps, eps, C, rsqrt_ulps, workers), steps, mps=True)])

    own = not (any_tree or sum_of_squares or cuda_tree or rsqrt_ulps is not None)
    return _chained("group_norm", "group_norm", rounded, exact, fmt, chain, backward, own)


def _group_tree(Gr: _Groups, any_tree: bool, cuda_tree: bool):
    """The merge tree _var_core bounds Welford's method over: CUDA's group trees, any tree, or PyTorch's CPU tree."""
    if cuda_tree:
        return ("cuda", Gr.D, Gr.G)
    return not any_tree


@ieee
def group_norm(x, num_groups, weight=None, bias=None, eps=1e-5, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, workers: int | None = None) -> Result:
    """Group normalization, as ``torch.nn.functional.group_norm``: the channels (dimension 1) split into ``num_groups``
    groups of equal size, each sample's group normalized by its own mean and variance.

    Each output element is the exact ``bias + weight * (x - mean) / sqrt(var + eps)``, the mean and the variance (with
    the count as its divisor) over the sample's group (its channels' elements), rounded once to ``dtype`` (default:
    the input's format), a floating-point format. ``weight`` and ``bias`` have one element per channel and the input's
    dtype (None: 1 and 0). ``eps`` is taken by its exact value. Returns the output (PyTorch's ``native_group_norm``
    also returns the mean and rstd). Floating-point inputs.

    ``tolerance()`` bounds PyTorch's CPU kernel for a contiguous input in the compute format: the mean and the
    variance as its ``RowwiseMoments`` computes them on every build (layer_norm's), ``r = 1 / sqrt(var + eps)`` computed in float64
    and rounded once, ``scale = r * weight``, ``bias - scale * mean`` and ``x * scale + that``, each product fused into
    its sum or rounded first; for float16 and bfloat16 inputs that model in float32 on the 16-bit values, with the
    16-bit kernel's statistics, rounded once. The other kernels are ``group_norm_algorithm``'s methods. ``x``, ``weight``
    and ``bias`` may also be earlier results. Proof: ``proofs/group_norm.md``.
    """
    source = operand(x)
    weights, biases = (None if v is None else operand(v) for v in (weight, bias))

    def backward(grad, **options):
        return _group_norm_backward(source, grad, num_groups, weights, biases, eps, **options)

    return _group_norm(x, num_groups, weight, bias, eps, dtype, rounding, overflow, workers, backward)


def _group_weight_gradient(Gr: _Groups, X: Operand, G: Operand, eps: float, out: Format, rounding, overflow, workers) -> tuple:
    """The weight's gradient's rounded array and exact entries: per channel the sum over the samples of a rational times
    the group's reciprocal root, by the weight-gradient kernel with each output summing a channel's H W elements."""
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    m, e = _eps_pair(eps)
    encodings, flags, midpoints = [], [], []
    for g in range(Gr.G):
        R = _Rows(Gr.rows(X, g), (1,))
        gr = R.of(Gr.rows(G, g)).array
        x = _data(R.rows.array)
        shared = _native.norm_rows(R.outer)
        _native.run([functools.partial(_native.norm_rows_fill, shared, _CENTERED, *x, R.k, m, e, r0, r1) for r0, r1 in R.tiles], workers)
        found = _native.norm_gradient_reference(_CENTERED, 1, *x, bytes(gr.buffer), gr.byteorder == "big", R.outer, R.k, None, False, False, None, None, m,
                                                e, out._layout, *codes, None, 0, Gr.D, shared, Gr.HW)
        enc, fl, mid, undecided = found
        if any(undecided):
            parts = _native.norm_gradient_reference(_CENTERED, 2, *x, bytes(gr.buffer), gr.byteorder == "big", R.outer, R.k, None, False, False, None,
                                                    None, m, e, out._layout, *codes, bytes(undecided), 0, Gr.D, shared, Gr.HW)
            size, where = out.itemsize, [j for j, flag in enumerate(undecided) if flag]
            enc, fl, mid = bytearray(enc), bytearray(fl), bytearray(mid)
            for i, j in enumerate(where):
                enc[j * size : (j + 1) * size] = parts[0][i * size : (i + 1) * size]
                fl[j] = parts[1][i]
                mid[j * 24 : (j + 1) * 24] = parts[2][i * 24 : (i + 1) * 24]
            enc, fl, mid = bytes(enc), bytes(fl), bytes(mid)
        encodings.append(enc)
        flags.append(fl)
        midpoints.append(mid)
    per = (Gr.C,)
    return Array(out, per, b"".join(encodings)), ExactArray._from_storage(per, 1, b"".join(flags), b"".join(midpoints))


def _group_norm_gradients(x, grad, num_groups, weight, bias, eps, dtype, rounding, overflow, workers, any_tree=False, sum_of_squares=False,
                          rsqrt_ulps=None, cuda_tree=False) -> Result:
    X = _float_input("group_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"group_norm backward's output dtype must be a floating-point format, got {out.name}")
    Gr = _Groups("group_norm", X, num_groups)
    W, B = _parameter("group_norm", "weight", weight, (Gr.C,), fmt), _parameter("group_norm", "bias", bias, (Gr.C,), fmt)
    eps = float(eps)
    G = grad_operand("group_norm", grad, X.array.shape, fmt)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    full, N, Cn, D, HW = X.array.shape, Gr.N, Gr.C, Gr.D, Gr.HW
    spatial = tuple(range(2, len(full)))
    built = {}

    held_eps = _held(eps, fmt) if cuda_tree else eps  # CUDA's kernel takes eps in the input's format

    def pieces(C) -> dict:
        """PyTorch's CPU backward kernel (group_norm_kernel.cpp; CUDA's takes the same steps), step by step in the compute
        format, on the mean and r as the forward's model holds them (under ``sum_of_squares`` either kernel's: the
        bounds are both's union); for a 16-bit input on them as stored, rounded to the format. Under ``cuda_tree`` the
        sums over CUDA's kernels' trees, and grad_bias the samples' sum of db."""
        if C in built:
            return built[C]
        view = Gr.view(X)
        if sum_of_squares:
            forms = [from_statistics(C, centre, _group_root(variance, eps, C, rsqrt_ulps, workers)) for centre, variance in _sum_forms(view, Gr.k, C, workers)]
            built[C] = {name: _either([form[name] for form in forms]) for name in forms[0]}
            return built[C]
        centre, variance = _welford_pair(view, (2,), C, workers, _group_tree(Gr, any_tree, cuda_tree))
        built[C] = from_statistics(C, centre, _group_root(variance, held_eps, C, rsqrt_ulps, workers))
        return built[C]

    def from_statistics(C, centre, root) -> dict:
        steps = dict(workers=workers, dtype=C)
        if fmt.precision < C.precision:
            # the kernel stores the mean and rstd in the input's format and computes from those values in C
            centre, root = (operand(multiply(v, 1.0, dtype=fmt, workers=workers)).converted(C) for v in (centre, root))
        held_x = X if fmt == C else X.converted(C)
        held_g = G if fmt == C else G.converted(C)
        # ds and db per (sample, channel): sums of products over the channel's H W positions
        count = N * Cn
        rows_x = held_x.take(range(count * HW), (count, HW, 1))
        rows_g = held_g.take(range(count * HW), (count, 1, HW))
        if cuda_tree:
            # over the trees CUDA's kernels may take (db's terms dy exact)
            trees = _gn_spatial_trees(HW, Cn, 16 // fmt.itemsize)
            ds = _hull([_tree_sum(rows_g, rows_x, tree, **steps) for tree in trees])
            db = _hull([_tree_sum(G.take(range(count * HW), (count, HW)), _ones(HW, fmt), tree, exact_terms=True, **steps) for tree in trees])
            ds, db = (operand(v).take(range(count), (N, Cn)) for v in (ds, db))
        else:
            ds = operand(matmul(rows_g, rows_x, **steps)).take(range(count), (N, Cn))
            db = operand(matmul(rows_g, operand(_filled_like(1.0, C, (count, HW, 1))), **steps)).take(range(count), (N, Cn))
        # their gamma-weighted sums over each group's channels
        gamma = operand(_filled_like(1.0, C, (Cn,))) if W is None else (W if fmt == C else W.converted(C))
        gammas = gamma.take(_tiled(range(Cn), 0, N), (N * Gr.G, D, 1))
        weighted = (ds.take(range(count), (N * Gr.G, 1, D)), db.take(range(count), (N * Gr.G, 1, D)))
        if cuda_tree:
            ds_g, db_g = (operand(_tree_sum(v, gammas, _gn_channel_tree(D), **steps)) for v in weighted)
        else:
            ds_g, db_g = (operand(matmul(v, gammas, **steps)) for v in weighted)
        ds_g, db_g = ds_g.take(range(N * Gr.G), (N, Gr.G, 1)), db_g.take(range(N * Gr.G), (N, Gr.G, 1))
        s = _quotient("divide", 1.0, _scalar(float(Gr.k), C), **steps)
        # c2 = (db mean - ds) r r r s; c3 = -c2 mean - db r s
        c2 = _fused(db_g, centre, ds_g, (N, Gr.G, 1), beta=-1.0, **steps)
        for factor in (root, root, root, s):
            c2 = multiply(c2, factor, **steps)
        c3 = _fused(c2, centre, multiply(multiply(db_g, root, **steps), s, **steps), (N, Gr.G, 1), alpha=-1.0, beta=-1.0, **steps)
        c1 = Gr.per_channel(root) if W is None else multiply(Gr.per_channel(root), Gr.channels(W), **steps)
        # dx = <c1 dy + c2 x> + c3: a two-term sum of products in any fusing, then the sum
        size = math.prod(full)
        pair_a = _paired(operand(broadcast_to(operand(c1), full)), operand(broadcast_to(Gr.per_channel(c2), full)), size)
        pair_b = _paired(held_g, held_x, size, column=True)
        first = operand(matmul(pair_a, pair_b, **steps)).take(range(size), full)
        found = {"grad_x": add(first, Gr.per_channel(c3), **last)}
        by_channel = _tiled(range(0, count, Cn), 1, Cn)
        if W is not None:
            # dgamma = sum over the samples of (ds - db mean) r
            a = _fused(db, Gr.per_channel(centre).take(range(count), (N, Cn)), ds, (N, Cn), alpha=-1.0, **steps)
            r_nc = Gr.per_channel(root).take(range(count), (N, Cn))
            across, down = operand(a).take(by_channel, (Cn, 1, N)), operand(r_nc).take(by_channel, (Cn, N, 1))
            products = _tree_sum(across, down, _gn_batch_tree(N), **last) if cuda_tree else matmul(across, down, **last)
            found["grad_weight"] = reshaped(products, (Cn,), None)
        if cuda_tree and B is not None:
            # dbeta = sum over the samples of db, each over the trees above
            found["grad_bias"] = reshaped(_tree_sum(db.take(by_channel, (Cn, N)), _ones(N, C), _gn_batch_tree(N), exact_terms=True, **last), (Cn,), None)
        return found

    parts = []
    for g in range(Gr.G):
        Rg = _Rows(Gr.rows(X, g), (1,))
        parts.append(_input_gradient(_CENTERED, Rg, Gr.rows(G, g), Gr.expanded(W, g), False, None, eps, out, rounding, overflow, workers))
    rounded, exact = Gr.assembled(parts, out)
    own = not (any_tree or sum_of_squares or cuda_tree or rsqrt_ulps is not None)
    gradients = {"grad_x": _chained("group_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_x"], hold=own)}
    if W is not None:
        rounded, exact = _group_weight_gradient(Gr, X, G, eps, out, rounding, overflow, workers)
        gradients["grad_weight"] = _chained("group_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_weight"], hold=own)
    if B is not None:
        total = _sum(G, axis=(0,) + spatial, **last)
        # CUDA's: the samples' sums of the per-channel sums, measured from sum's reference
        gradients["grad_bias"] = _chained("group_norm.backward", "g", total._single(), total.exact, fmt, lambda C: pieces(C)["grad_bias"],
                                          hold=False) if cuda_tree else total
    return combined("group_norm.backward", gradients)


def _paired(a: Operand, b: Operand, size: int, column: bool = False) -> Operand:
    """Two operands of one shape as a batch of 1 x 2 rows (or 2 x 1 columns): element i's pair (a_i, b_i)."""
    both = _stack(a, b, size)
    return both.take(_tiled((0, size), 1, size), (size, 2, 1) if column else (size, 1, 2))


def _stack(a: Operand, b: Operand, size: int) -> Operand:
    from ._operands import concatenated

    return concatenated(a.take(range(size), (size,)), b.take(range(size), (size,)))


@ieee
def _group_norm_backward(x, grad, num_groups, weight=None, bias=None, eps=1e-5, *, dtype: Format | str | None = None,
                         rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``group_norm(x, num_groups, weight, bias, eps)`` for the output gradient ``grad``: ``grad_x``, and
    ``grad_weight`` and ``grad_bias`` where they are given.

    Each element is the exact value rounded once: ``grad_x`` a signed square root of a fraction of its group's exact
    sums (layer_norm's over the group, with each channel's weight), ``grad_weight`` the channel's sum over the samples of
    such roots, decided exactly where one enclosure does not decide it, and ``grad_bias`` the exact sum of ``grad``.
    ``tolerance()`` bounds PyTorch's CPU backward kernel: ds and db per channel and their weighted sums per group,
    ``c2 = (db mean - ds) r r r / (D H W)``, ``c3 = -c2 mean - db r / (D H W)``, ``dx = (r w dy + c2 x) + c3``, and the
    weight's gradient as a sum over the samples of ``(ds - db mean) r``, every sum of products in any order, on the
    mean and r as the forward's model holds them (for a 16-bit input as stored, rounded to the format). A group with a
    value that is not finite has NaN gradients. ``grad`` must have ``x``'s shape. Proof: ``proofs/group_norm.md``.
    """
    return _group_norm_gradients(x, grad, num_groups, weight, bias, eps, dtype, rounding, overflow, workers)


group_norm.backward = _group_norm_backward


# ---- instance_norm (proofs/instance_norm.md): batch_norm on the (1, N C, ...) view

register(
    OpSpec(
        "instance_norm",
        boundaries={
            "normalization": Uses("batch_norm", "batch_norm on the input viewed as (1, N C, ...), the weight and bias repeated N times"),
            "running": Uses("mean", "with use_input_stats and running statistics, the mean over the samples of batch_norm's running updates"),
        },
        guarantee="correctly_rounded",
        limitations=("integer, bool and complex inputs raise",),
    )
)
register(
    OpSpec(
        "instance_norm.backward",
        boundaries={
            "grad_x": {"view": Uses("batch_norm.backward", "batch_norm's backward on the view")},
            "grad_weight": {"sum": Uses("sum", "the view's weight gradient summed over the samples")},
            "grad_bias": {"sum": Uses("sum", "the view's bias gradient summed over the samples")},
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _instance_view(op: str, X: Operand, parameters: tuple) -> tuple:
    """The input as (1, N C, ...), each per-channel parameter repeated N times (or None), and the parameters' format
    (``_parameter_format``)."""
    shape = X.array.shape
    if len(shape) < 3:
        raise ValueError(f"{op} takes an input of at least 3 dimensions (batch, channels, positions...), got the shape {shape}")
    N, C = shape[:2]
    view = X.take(range(X.array.size), (1, N * C) + shape[2:])
    names = ("running_mean", "running_var", "weight", "bias")
    pfmt = _parameter_format(op, dict(zip(names, parameters)), X.array.dtype)
    repeated = []
    for name, value in zip(names, parameters):
        P = _parameter(op, name, value, (C,), pfmt)
        repeated.append(None if P is None else P.take(_tiled(range(C), 0, N), (N * C,)))
    return view, repeated, N, C, pfmt


def _channel_major(rows: Operand, N: int, C: int, k: int) -> Operand:
    """The (n, c) rows of k elements, (N C, k), reordered so each channel's N rows are consecutive."""
    return rows.take(_tiled(_native.strided_positions((N, k), (C * k, 1)), k, C), (C * N, k))


def _instance_norm(x, running_mean, running_var, weight, bias, use_input_stats, momentum, eps, dtype, rounding, overflow, workers, backward,
                   **methods) -> Result:
    X = _float_input("instance_norm", x)
    shape = X.array.shape
    view, (M, V, W, B), N, C, pfmt = _instance_view("instance_norm", X, (running_mean, running_var, weight, bias))
    if not use_input_stats and running_mean is None:
        raise ValueError("instance_norm without use_input_stats takes running_mean and running_var")
    bn = _batch_norm(view, M, V, W, B, bool(use_input_stats), momentum, eps, dtype, rounding, overflow, workers, None, **methods)
    named = bool(use_input_stats) and running_mean is not None
    output = (bn["output"] if named else bn).reshape(shape)
    if not named:
        return Result("instance_norm", "correctly_rounded", {"output": output._single()}, {"output": output.exact},
                      lambda compute, ulps, flush, standard, workers=None: {"output": output._bounds_of(compute, ulps, flush, standard, workers)},
                      backward, lambda compute, flush, workers=None: {"output": output.normal(compute, flush_to_zero=flush, workers=workers)})
    fmt = X.array.dtype
    # the running statistics stay in their own format (float32 for mixed parameters), and the references read a mixed
    # input widened to float32, exactly
    out = get_format(dtype) if dtype is not None else pfmt
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    mn, md = float(momentum).as_integer_ratio()
    ch = _Channels("instance_norm", view if pfmt == fmt else view.converted(pfmt))
    k = ch.R.k
    rows = _channel_major(ch.R.rows, N, C, k)
    outputs = {"output": output}
    for name, given, variance in (("running_mean", running_mean, False), ("running_var", running_var, True)):
        G0 = _parameter("instance_norm", name, given, (C,), pfmt)
        calls = [functools.partial(_native.norm_running_reference, variance, *_data(rows.array), k, _little(G0), False, mn, -(md.bit_length() - 1),
                                   out._layout, *codes, c0, c1, N) for c0, c1 in _native.tiles(C, max(1, 1024 // max(N, 1)))]
        encodings, flags, midpoints = _native.joined(_native.run(calls, workers), 3)
        per_sample = bn[name]

        def running(C_, per_sample=per_sample) -> Result:
            # the mean over the samples of batch_norm's running updates on the view
            return mean(per_sample.reshape((N, C)), axis=0, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

        own = not methods or all(v in (None, False) for v in methods.values())
        outputs[name] = _chained("instance_norm", name, Array(out, (C,), encodings), ExactArray._from_storage((C,), 1, flags, midpoints), fmt, running,
                                 None, own)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {name: r._bounds_of(compute, ulps, flush, standard, workers) for name, r in outputs.items()}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {name: r.normal(compute, flush_to_zero=flush, workers=workers) for name, r in outputs.items()}

    return Result("instance_norm", "correctly_rounded", {name: r._single() for name, r in outputs.items()}, {name: r.exact for name, r in outputs.items()},
                  tolerance, backward, normal, named=True)


@ieee
def instance_norm(x, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, momentum=0.1, eps=1e-5, *,
                  dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """Instance normalization, as ``torch.nn.functional.instance_norm``: each sample's channel normalized over its own
    positions (dimensions 2 and on).

    With ``use_input_stats`` (the default) ``output`` is the exact ``bias + weight * (x - mean) / sqrt(var + eps)``, the
    mean and the variance (with the count as its divisor) over the sample's channel, rounded once to ``dtype``
    (default: the input's format); with running statistics given the result also has ``running_mean`` and
    ``running_var``, each the mean over the samples of ``(1 - momentum) * running + momentum * statistic`` (the
    channel's mean and its unbiased variance), exact fractions rounded once. Without ``use_input_stats`` the running
    statistics are the mean and the variance. ``weight``, ``bias`` and the running statistics have one element per
    channel and the input's dtype, or for a float16 or bfloat16 input all float32 (``batch_norm``'s rule), and the
    running statistics stay in their format; ``dtype``, where given, is the format of every output. Floating-point
    inputs of at least 3 dimensions.

    ``tolerance()`` bounds PyTorch's kernels: batch_norm's model on the input viewed as (1, N C, ...) with the weight and
    bias repeated N times (``batch_norm``'s, the CPU's), and the running statistics' mean over the samples by mean's
    model. Other kernels are ``instance_norm_algorithm``'s methods, batch_norm's. Proof: ``proofs/instance_norm.md``.
    """
    source = operand(x)
    held = tuple(None if v is None else operand(v) for v in (running_mean, running_var, weight, bias))

    def backward(grad, **options):
        return _instance_norm_backward(source, grad, *held, use_input_stats, eps, **options)

    return _instance_norm(x, running_mean, running_var, weight, bias, use_input_stats, momentum, eps, dtype, rounding, overflow, workers, backward)


def _instance_norm_gradients(x, grad, running_mean, running_var, weight, bias, use_input_stats, eps, dtype, rounding, overflow, workers,
                             **methods) -> Result:
    X = _float_input("instance_norm", x)
    shape = X.array.shape
    view, (M, V, W, B), N, C, pfmt = _instance_view("instance_norm", X, (running_mean, running_var, weight, bias))
    fmt = X.array.dtype
    G = grad_operand("instance_norm", grad, shape, fmt)
    gview = G.take(range(G.array.size), view.array.shape)
    bn = _batch_norm_gradients(view, gview, M, V, W, B, bool(use_input_stats), eps, dtype, rounding, overflow, workers, **methods)
    # the parameters' gradients in their own format; a mixed input and gradient widened to float32 for the references
    out = get_format(dtype) if dtype is not None else pfmt
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    if pfmt != fmt:
        X, G = X.converted(pfmt), G.converted(pfmt)
    own = not methods or all(v in (None, False) for v in methods.values())
    gradients = {"grad_x": bn["grad_x"].reshape(shape)}
    spatial = tuple(range(2, len(shape)))
    if W is not None:
        if use_input_stats:
            Gr = _Groups("instance_norm", X, C)
            rounded, exact = _group_weight_gradient(Gr, X, G, float(eps), out, rounding, overflow, workers)
        else:
            # in evaluation each channel's weight gradient is (sum over the samples of grad (x - m)) / sqrt(v + eps): batch_norm's
            # per row on the channel's rows taken together
            rounded, exact = _weight_gradient(_GIVEN, _Rows(_channel_major(X.take(range(X.array.size), (N * C, math.prod(shape[2:]))), N, C,
                                                                           math.prod(shape[2:])).take(range(X.array.size), (C, N * math.prod(shape[2:]))), (1,)),
                                              _channel_major(G.take(range(G.array.size), (N * C, math.prod(shape[2:]))), N, C,
                                                             math.prod(shape[2:])).take(range(G.array.size), (C, N * math.prod(shape[2:]))),
                                              True, (_parameter("instance_norm", "running_mean", running_mean, (C,), pfmt),
                                                     _parameter("instance_norm", "running_var", running_var, (C,), pfmt)),
                                              float(eps), (C,), out, rounding, overflow, workers)
        gradients["grad_weight"] = _chained("instance_norm.backward", "g", rounded, exact, fmt,
                                            lambda C_, part=bn["grad_weight"]: _sum(part.reshape((N, C)), axis=0, **last), hold=own)
    if B is not None:
        total = _sum(G, axis=(0,) + spatial, **last)
        gradients["grad_bias"] = _chained("instance_norm.backward", "g", total._single(), total.exact, fmt,
                                          lambda C_, part=bn["grad_bias"]: _sum(part.reshape((N, C)), axis=0, **last), hold=own)
    return combined("instance_norm.backward", gradients)


@ieee
def _instance_norm_backward(x, grad, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, eps=1e-5, *,
                            dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                            workers: int | None = None) -> Result:
    """Gradients of ``instance_norm``'s ``output`` for its gradient ``grad``: ``grad_x``, and ``grad_weight`` and
    ``grad_bias`` where they are given, each the exact value rounded once (``grad_weight`` a channel's sum over the samples
    of signed square roots, decided exactly where one enclosure does not decide it), ``grad_weight`` and ``grad_bias`` in
    the parameters' format unless ``dtype`` is given, which sets the format of every gradient. ``tolerance()`` bounds
    batch_norm's backward model on the (1, N C, ...) view, and the weight's and bias's gradients summed over the samples
    by sum's.
    Proof: ``proofs/instance_norm.md``."""
    return _instance_norm_gradients(x, grad, running_mean, running_var, weight, bias, use_input_stats, eps, dtype, rounding, overflow, workers)


instance_norm.backward = _instance_norm_backward

_FORWARD = {"rms_norm": _rms_norm, "layer_norm": _layer_norm, "batch_norm": _batch_norm, "group_norm": _group_norm,
            "instance_norm": _instance_norm}
_BACKWARD = {"rms_norm": _rms_norm_gradients, "layer_norm": _layer_norm_gradients, "batch_norm": _batch_norm_gradients,
             "group_norm": _group_norm_gradients, "instance_norm": _instance_norm_gradients}
_DEFAULTS = (None, Rounding.NEAREST_EVEN, None, None)  # dtype, rounding, overflow, workers
_NAMES = ("dtype", "rounding", "overflow", "workers")


class NormAlgorithm(Algorithm):
    """``rms_norm``, ``layer_norm``, ``batch_norm``, ``group_norm``, or ``instance_norm`` by
    another kernel's steps than the standard sequence, which is PyTorch's CPU kernel's. The
    reference is the operation's own; the algorithm has bounds (``tolerance()``,
    ``finite_range()``, ``may_be()``, and ``covers()``, and the same of the backward with
    ``backward_`` before the name). The methods: ``rsqrt_ulps`` (the square root and the
    division are one library function within that many units in the last place: CUDA's and
    MPS's ``rsqrt``); for ``layer_norm``, ``folded`` (``x * r + (-r * mean)`` before the weight
    and the bias: PyTorch's CPU kernel for float16 and bfloat16), ``welford`` (Welford's
    method over any merge tree), and ``cuda_tree`` (PyTorch's CUDA kernels: the statistics over
    their merge trees, per level for the vectorized kernel, their output form, and their
    backward); for ``batch_norm`` and ``instance_norm`` (batch_norm's on its
    (1, N C, ...) view), ``centered`` (the mean subtracted first, the two products in either
    order: PyTorch's CPU kernel for an input that is not contiguous, which for a float16 or
    bfloat16 input takes its steps in the dtype, so ``compute=`` the dtype), ``welford`` (the
    statistics by Welford's method over any merge tree), ``cuda_tree`` (PyTorch's CUDA
    statistics kernel's tree, per level, with its output order and running updates), and
    ``cudnn`` (cuDNN's NCHW training kernels as cuDNN picks them); for ``group_norm``,
    ``sum_of_squares`` (the variance from sums of x and x x: the CPU's channels-last form and
    MPS's), ``welford``, and ``cuda_tree`` (Welford's method over CUDA's group trees). A query
    takes the operation's arguments, then ``Result.tolerance``'s by keyword. No ``run()`` and
    no normal answer."""

    def __init__(self, op: str, methods: dict) -> None:
        self.op = op
        self.methods = {name: value for name, value in methods.items() if value not in (None, False)}
        if not self.methods:
            raise ValueError(f"{op}_algorithm takes at least one of {', '.join(methods)}")
        if "rsqrt_ulps" in self.methods:
            self.methods["rsqrt_ulps"] = check_ulps(self.methods["rsqrt_ulps"])
        self.name = f"{op}_{'_'.join(self.methods)}"
        self.description = f"{op} with " + ", ".join(_NORM_METHODS[m] for m in self.methods)

    def _options(self, backward: bool) -> dict:
        found = dict(self.methods)
        if "welford" in found and self.op in ("layer_norm", "group_norm"):
            found["any_tree"] = found.pop("welford")
        if backward:
            found.pop("folded", None)
            found.pop("centered", None)
        return found

    def _result(self, arguments: tuple, options: dict, backward: bool) -> Result:
        unknown = set(options) - set(_NAMES)
        if unknown:
            raise TypeError(f"{self.name} got the unexpected arguments {sorted(unknown)}")
        last = [options.get(name, default) for name, default in zip(_NAMES, _DEFAULTS)]
        if backward:
            return _BACKWARD[self.op](*_bound(self.op, True, arguments), *last, **self._options(True))
        return _FORWARD[self.op](*_bound(self.op, False, arguments), *last, None, **self._options(False))

    def _query(self, what: str, backward: bool, first: tuple, arguments: tuple, compute, ulps, flush_to_zero, standard, options: dict):
        check_standard(standard)
        check_ulps(ulps)
        result = self._result(arguments, options, backward)
        return getattr(result, what)(*first, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=options.get("workers"))

    @ieee
    def tolerance(self, *arguments, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", **options):
        """Worst-case distance from the operation's reference per element over this algorithm's finite outputs, as
        ``Result.tolerance`` describes; the positional arguments are the operation's."""
        return self._query("tolerance", False, (), arguments, compute, ulps, flush_to_zero, standard, options)

    @ieee
    def finite_range(self, *arguments, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", **options):
        """The lowest and highest finite output per element, as ``Result.finite_range`` describes."""
        return self._query("finite_range", False, (), arguments, compute, ulps, flush_to_zero, standard, options)

    @ieee
    def may_be(self, kind: str, *arguments, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", **options):
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be`` describes."""
        return self._query("may_be", False, (kind,), arguments, compute, ulps, flush_to_zero, standard, options)

    @ieee
    def covers(self, output, *arguments, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", **options):
        """Where this algorithm can produce ``output``'s value, as ``Result.covers`` describes."""
        return self._query("covers", False, (output,), arguments, compute, ulps, flush_to_zero, standard, options)

    @ieee
    def backward_tolerance(self, *arguments, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", **options):
        """The gradients' tolerances, by gradient; the positional arguments are the backward's (``x``, ``grad``, then the
        operation's)."""
        return self._query("tolerance", True, (), arguments, compute, ulps, flush_to_zero, standard, options)

    @ieee
    def backward_finite_range(self, *arguments, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", **options):
        """The gradients' lowest and highest finite values, by gradient."""
        return self._query("finite_range", True, (), arguments, compute, ulps, flush_to_zero, standard, options)

    @ieee
    def backward_may_be(self, kind: str, *arguments, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", **options):
        """Where a gradient may be ``kind``, by gradient."""
        return self._query("may_be", True, (kind,), arguments, compute, ulps, flush_to_zero, standard, options)

    @ieee
    def backward_covers(self, output, *arguments, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", **options):
        """Where the gradients can be ``output``'s values (a dict by gradient), by gradient."""
        return self._query("covers", True, (output,), arguments, compute, ulps, flush_to_zero, standard, options)


_NORM_METHODS = {
    "cuda_tree": "Welford's method over CUDA's merge trees",
    "cudnn": "cuDNN's NCHW statistics kernels",
    "sum_of_squares": "the variance from sums of x and x x (the CPU's channels-last form, clamped at 0, and MPS's)",
    "rsqrt_ulps": "the reciprocal square root as one library function",
    "folded": "x * r + (-r * mean) before the weight and the bias",
    "welford": "the statistics by Welford's method over any merge tree",
    "centered": "the mean subtracted first, the two products in either order",
}
_SIGNATURES = {
    ("rms_norm", False): (("x", "normalized_shape", "weight", "eps"), (None, None)),
    ("rms_norm", True): (("x", "grad", "normalized_shape", "weight", "eps"), (None, None)),
    ("layer_norm", False): (("x", "normalized_shape", "weight", "bias", "eps"), (None, None, 1e-5)),
    ("layer_norm", True): (("x", "grad", "normalized_shape", "weight", "bias", "eps"), (None, None, 1e-5)),
    ("batch_norm", False): (("x", "running_mean", "running_var", "weight", "bias", "training", "momentum", "eps"), (None, None, None, None, False, 0.1, 1e-5)),
    ("batch_norm", True): (("x", "grad", "running_mean", "running_var", "weight", "bias", "training", "eps"), (None, None, None, None, False, 1e-5)),
    ("group_norm", False): (("x", "num_groups", "weight", "bias", "eps"), (None, None, 1e-5)),
    ("group_norm", True): (("x", "grad", "num_groups", "weight", "bias", "eps"), (None, None, 1e-5)),
    ("instance_norm", False): (("x", "running_mean", "running_var", "weight", "bias", "use_input_stats", "momentum", "eps"),
                               (None, None, None, None, True, 0.1, 1e-5)),
    ("instance_norm", True): (("x", "grad", "running_mean", "running_var", "weight", "bias", "use_input_stats", "eps"),
                              (None, None, None, None, True, 1e-5)),
}


def _bound(op: str, backward: bool, arguments: tuple) -> tuple:
    """The operation's positional arguments with its defaults filled in."""
    names, defaults = _SIGNATURES[op, backward]
    required = len(names) - len(defaults)
    if not required <= len(arguments) <= len(names):
        raise TypeError(f"{op}{' backward' if backward else ''} takes the arguments {', '.join(names)}")
    return tuple(arguments) + tuple(defaults[len(arguments) - required:])


def rms_norm_algorithm(*, rsqrt_ulps=None) -> NormAlgorithm:
    """``rms_norm`` whose reciprocal square root is one library function within ``rsqrt_ulps``
    units in the last place (``NormAlgorithm``): CUDA's and MPS's kernels."""
    return NormAlgorithm("rms_norm", {"rsqrt_ulps": rsqrt_ulps})


def layer_norm_algorithm(*, folded: bool = False, welford: bool = False, cuda_tree: bool = False, rsqrt_ulps=None) -> NormAlgorithm:
    """``layer_norm`` by another kernel's steps (``NormAlgorithm``): any of ``folded``, ``welford`` (any merge tree), and
    ``rsqrt_ulps``, or ``cuda_tree`` (PyTorch's CUDA kernels, forward and backward) with ``rsqrt_ulps``. ``cuda_tree``
    bounds the statistics over the merge trees of the kernels PyTorch 2.15 runs: for float32, float16, and bfloat16 rows
    of a multiple of 4 elements up to 2**24 the hull of ``vectorized_layer_norm_kernel``'s (per level; aligned data, as
    every tensor PyTorch allocates) and ``RowwiseMomentsCUDAKernel``'s (data that is not aligned), else the second's;
    then CUDA's output form, each value computed in the compute format (float32 for 16-bit inputs) and rounded to the
    output's, and the backward's own steps (``compute_gI`` and the weight's and the bias's column sums) on the forward's
    mean and reciprocal root, each row and column sum bounded over the kernel's own tree of additions under either
    standard (Lemma S, which the normal standard's index order and lanes do not give for these trees); past 65,536 rows,
    where the GPU's SM count picks the column sums' path, the hull of the one-pass path and the two-pass path (each
    block's sum stored in the input's format, then ``.sum(0)`` over them in any order, Lemma A), for every input format.
    Proof: ``proofs/layer_norm.md``, CUDA's kernels."""
    if cuda_tree and (folded or welford):
        raise ValueError("cuda_tree combines with neither folded nor welford")
    return NormAlgorithm("layer_norm", {"folded": folded, "welford": welford, "cuda_tree": cuda_tree, "rsqrt_ulps": rsqrt_ulps})


def batch_norm_algorithm(*, centered: bool = False, welford: bool = False, cuda_tree: bool = False, cudnn: bool = False, rsqrt_ulps=None) -> NormAlgorithm:
    """``batch_norm`` by another kernel's steps (``NormAlgorithm``): ``centered``, and one of ``welford`` (any merge tree),
    ``cuda_tree`` (PyTorch's CUDA statistics kernel's tree, per level, its CUDA output order and running updates), and
    ``cudnn`` (cuDNN's NCHW training kernels, kernel_NCHW or singleread as cuDNN picks), with ``rsqrt_ulps``. ``centered``
    combines with neither CUDA method, each of which fixes its kernel's output form; for a float16 or bfloat16 input it
    bounds PyTorch's non-contiguous CPU kernel, which takes its steps in the dtype, with ``compute=`` the dtype. The CUDA
    methods model the kernels that run on a contiguous NCHW input: ``cuda_tree`` raises in training for one position per
    image (an (N, C) input, or sizes of 1 after the channels), where CUDA runs its channels-last kernels instead, and
    ``cudnn`` raises for fewer than 3 dimensions, which PyTorch never hands to cuDNN, for a batch of more than 880,801 in
    training, which PyTorch hands to its own kernels (``cuda_tree``), and in evaluation, whose cuDNN kernel is not
    measured. Both raise in training, forward and backward, for inputs of 2**31 - 1 elements or more,
    which PyTorch hands to its general CUDA kernels instead. Counts past the compute format's exact integers (2**24
    elements a channel in float32) add their roundings to the bounds, and a channel whose count the compute format
    rounds to infinity (65,520 elements in float16) has no bound. The CUDA methods' backward bounds each channel's sum of
    the gradient and of the gradient times x less the mean over the kernel's own tree of additions under either standard
    (Lemma S): cuDNN's, or PyTorch's fused kernel's for grad_x and, for grad_weight and grad_bias, the union with the
    reduce-only kernel's, which runs where grad_x is not asked for (the channels-last kernel's in evaluation with one
    position per image). Proof: ``proofs/batch_norm.md``, CUDA's methods."""
    if sum(map(bool, (welford, cuda_tree, cudnn))) > 1:
        raise ValueError("batch_norm_algorithm takes one of welford, cuda_tree, and cudnn")
    if centered and (cuda_tree or cudnn):
        raise ValueError("centered combines with neither cuda_tree nor cudnn")
    return NormAlgorithm("batch_norm", {"centered": centered, "welford": welford, "cuda_tree": cuda_tree, "cudnn": cudnn, "rsqrt_ulps": rsqrt_ulps})


def group_norm_algorithm(*, sum_of_squares: bool = False, welford: bool = False, cuda_tree: bool = False, rsqrt_ulps=None) -> NormAlgorithm:
    """``group_norm`` by another kernel's steps (``NormAlgorithm``): one of ``sum_of_squares`` (the variance from sums of x
    and x x: the CPU's channels-last form and MPS's, each with its output form), ``welford`` (Welford's method over any
    merge tree), and ``cuda_tree`` (Welford's method over CUDA's group trees, PyTorch 2.15's; counts past the exact
    integers of the compute format, or of the accumulation format where that is narrower, 2**24 elements a group in
    float32, add their roundings to the bounds), with ``rsqrt_ulps``
    (CUDA's rsqrt and MPS's ``precise::rsqrt``, eps added in the compute format). ``cuda_tree``'s backward bounds each sum
    (ds and db per channel, their weighted sums per group, and the weight's and the bias's sums over the samples) over the
    trees of additions CUDA's kernels make, the union where more than one may run, under either standard (Lemma S).
    Proof: ``proofs/group_norm.md``."""
    if sum(map(bool, (sum_of_squares, welford, cuda_tree))) > 1:
        raise ValueError("group_norm_algorithm takes one of sum_of_squares, welford, and cuda_tree")
    return NormAlgorithm("group_norm", {"sum_of_squares": sum_of_squares, "welford": welford, "cuda_tree": cuda_tree, "rsqrt_ulps": rsqrt_ulps})


def instance_norm_algorithm(*, centered: bool = False, welford: bool = False, cuda_tree: bool = False, cudnn: bool = False,
                            rsqrt_ulps=None) -> NormAlgorithm:
    """``instance_norm`` by another kernel's steps (``NormAlgorithm``): batch_norm's methods on the (1, N C, ...) view, PyTorch's
    CUDA kernel (``cuda_tree``) and cuDNN's (``cudnn``) included, with their limits: ``cudnn`` takes ``use_input_stats``
    only, as cuDNN's evaluation kernel is not measured, and neither takes ``use_input_stats`` for 2**31 - 1 elements or
    more."""
    if sum(map(bool, (welford, cuda_tree, cudnn))) > 1:
        raise ValueError("instance_norm_algorithm takes one of welford, cuda_tree, and cudnn")
    if centered and (cuda_tree or cudnn):
        raise ValueError("centered combines with neither cuda_tree nor cudnn")
    return NormAlgorithm("instance_norm", {"centered": centered, "welford": welford, "cuda_tree": cuda_tree, "cudnn": cudnn,
                                           "rsqrt_ulps": rsqrt_ulps})


__all__ = ["rms_norm", "layer_norm", "batch_norm", "group_norm", "instance_norm", "rms_norm_algorithm", "layer_norm_algorithm",
           "batch_norm_algorithm", "group_norm_algorithm", "instance_norm_algorithm", "NormAlgorithm"]
