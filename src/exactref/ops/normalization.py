"""``rms_norm``, ``layer_norm`` and ``batch_norm`` (category ``nn.normalization``).

Each output element is a bias plus a weight times an element (less its row's mean) over the
square root of a mean of squares plus ``eps``. A row is the elements that share those
statistics: a normalized slice, or a channel. The exact sums of the row's elements and of their
squares give every value as a dyadic plus a signed square root of a fraction, which is rounded
once by integers (``proofs/rms_norm.md``, ``proofs/layer_norm.md``, ``proofs/batch_norm.md``;
``proofs/foundations.md``, Lemma R and A root beside a rational). The tolerance is that of
PyTorch's kernels' sequences, each step an operation of this library.
"""

from __future__ import annotations

import functools
import math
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
from ._operands import Operand, broadcast_to, grad_operand, operand
from ._product_core import combined, reshaped
from ._rounding import compute_format, encode_options
from .any_of import _widest
from .divide import _quotient
from .elementwise import add, multiply, subtract
from .gemm import gemm
from .matmul import matmul
from .moments import _var_core, mean
from .reduction import sum as _sum
from .roots import _RSQRT, _RSQRT_DIRECT, _rsqrt_forward, _rsqrt_gradient
from .softmax import _Rows

_RMS, _CENTERED, _GIVEN = range(3)  # the reference's form, as the C numbers it
_TILE = 1 << 13  # elements per call into the C, each on a worker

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
            "moments": Uses("var", "the mean and the variance of each slice, by Welford's method"),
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


def _layer_norm(x, normalized_shape, weight, bias, eps, dtype, rounding, overflow, workers, backward, folded=False, any_tree=False,
                rsqrt_ulps=None) -> Result:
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
        centre, variance = _welford_pair(X, axes, C, workers, not any_tree)
        root = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
        plain = W is None and B is None
        if folded:
            # x * r + (-r * mean), then the weight and the bias
            offset = multiply(multiply(root, -1.0, **steps), centre, **steps)
            u = _fused(X, root, offset, full, **(last if plain else steps))
        else:
            u = multiply(subtract(X, centre, **steps), root, **(last if plain else steps))
        return u if plain else _affine(u, W, B, full, last)

    return _chained("layer_norm", "layer_norm", rounded, exact, fmt, chain, backward, not (folded or any_tree or rsqrt_ulps is not None))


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
    format: the mean and the variance by Welford's method over that kernel's merge tree,
    ``eps`` (rounded to the compute format) added, a square root and a division, each
    element less the mean, times that reciprocal root, and times the weight plus the bias,
    that last product fused into the sum or rounded first. The other kernels are
    ``layer_norm_algorithm``'s methods. ``normal()`` is that sequence with every step rounded
    once and Welford's blocks merged as PyTorch's CPU kernel merges them at its narrowest
    vector (4 lanes up to float32's precision, 2 above), the ARM builds' for float32 and float64
    (their 16-bit kernel merges two runs a block, which the bounds hold). ``x``, ``weight``
    and ``bias`` may also be earlier results.
    Proof: ``proofs/layer_norm.md``.
    """
    source = operand(x)
    weights, biases = (None if v is None else operand(v) for v in (weight, bias))

    def backward(grad, **options):
        return _layer_norm_backward(source, grad, normalized_shape, weights, biases, eps, **options)

    return _layer_norm(x, normalized_shape, weight, bias, eps, dtype, rounding, overflow, workers, backward)


def _layer_norm_gradients(x, grad, normalized_shape, weight, bias, eps, dtype, rounding, overflow, workers, any_tree=False, rsqrt_ulps=None) -> Result:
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
        centre, variance = _welford_pair(X, axes, C, workers, not any_tree)
        a = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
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
    own = not (any_tree or rsqrt_ulps is not None)
    gradients = {"grad_x": _chained("layer_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_x"], hold=own)}
    if W is not None:
        rounded, exact = _weight_gradient(_CENTERED, R, G, False, None, eps, shape, out, rounding, overflow, workers)
        gradients["grad_weight"] = _chained("layer_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_weight"], hold=own)
    if B is not None:
        # the bias's gradient is the slices' sum of grad: sum's own reference and bounds
        gradients["grad_bias"] = _sum(G, axis=lead, **last) if lead else add(G, 0.0, **last)
    return combined("layer_norm.backward", gradients)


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


def _batch_statistics(X: Operand, ch: _Channels, C: Format, workers, welford: bool) -> tuple:
    """The channels' mean and biased variance in the compute format, as results in the shape that
    broadcasts: by two passes, or with ``welford`` by Welford's method over any tree."""
    if welford:
        return _welford_pair(X, ch.axes, C, workers, False)
    centre = mean(X, axis=ch.axes, keepdims=True, dtype=C, workers=workers)
    return centre, _var_core("var", X, ch.axes, 0, True, C, Rounding.NEAREST_EVEN, None, workers, False)[0]


def _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps, dtype, rounding, overflow, workers, backward, centered=False,
                welford=False, rsqrt_ulps=None) -> Result:
    X = _float_input("batch_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"batch_norm's output dtype must be a floating-point format, got {out.name}")
    ch = _Channels("batch_norm", X)
    R, per = ch.R, (ch.count,)
    W, B = _parameter("batch_norm", "weight", weight, per, fmt), _parameter("batch_norm", "bias", bias, per, fmt)
    M, V = _parameter("batch_norm", "running_mean", running_mean, per, fmt), _parameter("batch_norm", "running_var", running_var, per, fmt)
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
    rounded, exact = _reference(mode, R, W, B, True, None if training else (M, V), eps, out, rounding, overflow, workers)

    own = not (centered or welford or rsqrt_ulps is not None)  # the operation's own model, not a named algorithm's
    def statistics(C) -> tuple:
        if training:
            return _batch_statistics(X, ch, C, workers, welford)
        return ch.one(M), ch.one(V)

    def chain(C) -> Result:
        steps = dict(workers=workers, dtype=C)
        centre, variance = statistics(C)
        invstd = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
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
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    outputs = {"output": result}
    for name, given, variance in (("running_mean", M, False), ("running_var", V, True)):
        calls = [functools.partial(_native.norm_running_reference, variance, *_data(R.rows.array), R.k, _little(given), False, mn, -(md.bit_length() - 1),
                                   out._layout, *codes, r0, r1) for r0, r1 in R.tiles]
        encodings, flags, midpoints = _native.joined(_native.run(calls, workers), 3)

        def running(C, given=given, variance=variance) -> Result:
            steps = dict(workers=workers, dtype=C)
            if variance:
                # the unbiased variance, as the kernel divides its sum of squares by n - 1
                statistic = _var_core("var", X, ch.axes, 1, False, C, Rounding.NEAREST_EVEN, None, workers, welford)[0]
            else:
                statistic = mean(X, axis=ch.axes, dtype=C, workers=workers) if not welford else operand(
                    _welford_pair(X, ch.axes, C, workers, False)[0]).take(range(ch.count), per)
            kept = multiply(subtract(_scalar(1.0, C), _scalar(momentum, C), **steps), given, **steps)
            return _fused_same(broadcast_to(operand(_scalar(momentum, C)), per), operand(statistic), operand(kept), **last)

        outputs[name] = _chained("batch_norm", name, Array(out, per, encodings), ExactArray._from_storage(per, 1, flags, midpoints), fmt, running, None, own)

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
    have one element per channel and the input's dtype. ``eps`` and ``momentum`` are taken by
    their exact values. Floating-point inputs; training takes more than one value per channel.

    ``tolerance()`` bounds PyTorch's CPU sequence for a contiguous or channels-last input in
    the compute format: the statistics as ``mean`` and ``var`` bound the two-pass method,
    ``eps`` added, a square root and a division, ``alpha`` the reciprocal root times the
    weight, ``beta`` the bias less ``mean * alpha``, and ``x * alpha + beta``, each product
    before a sum fused into it or rounded first. The other kernels are
    ``batch_norm_algorithm``'s methods. ``x`` and the parameters may also be earlier results.
    Proof: ``proofs/batch_norm.md``.
    """
    source = operand(x)
    held = tuple(None if v is None else operand(v) for v in (running_mean, running_var, weight, bias))

    def backward(grad, **options):
        return _batch_norm_backward(source, grad, *held, training, eps, **options)

    return _batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps, dtype, rounding, overflow, workers, backward)


def _batch_norm_gradients(x, grad, running_mean, running_var, weight, bias, training, eps, dtype, rounding, overflow, workers, welford=False,
                          rsqrt_ulps=None) -> Result:
    X = _float_input("batch_norm", x)
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"batch_norm backward's output dtype must be a floating-point format, got {out.name}")
    ch = _Channels("batch_norm", X)
    R, per = ch.R, (ch.count,)
    W, B = _parameter("batch_norm", "weight", weight, per, fmt), _parameter("batch_norm", "bias", bias, per, fmt)
    M, V = _parameter("batch_norm", "running_mean", running_mean, per, fmt), _parameter("batch_norm", "running_var", running_var, per, fmt)
    eps = float(eps)
    if not training and (M is None or V is None):
        raise ValueError("batch_norm in evaluation takes running_mean and running_var")
    G = grad_operand("batch_norm", grad, X.array.shape, fmt)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    mode = _CENTERED if training else _GIVEN
    built = {}

    def pieces(C) -> dict:
        """PyTorch's CPU backward kernel, step by step in the compute format."""
        if C in built:
            return built[C]
        steps = dict(workers=workers, dtype=C)
        centre, variance = _batch_statistics(X, ch, C, workers, welford) if training else (ch.one(M), ch.one(V))
        invstd = _reciprocal_root(add(variance, _scalar(eps, C), **steps), C, rsqrt_ulps, workers)
        if rsqrt_ulps is None and C.precision < float64.precision:
            # the backward kernel forms 1 / sqrt(var + eps) in float64 and rounds it once: either value
            wide_sum = add(variance, _scalar(eps, float64), dtype=float64, workers=workers)
            invstd = _either([invstd, _rsqrt_forward(wide_sum, C, Rounding.NEAREST_EVEN, None, workers, _RSQRT)])
        deviation = subtract(X, centre, **steps)
        # dotp = the channel's sum of (x - mean) * dy: a sum of products
        row, column = (R.outer, 1, R.k), (R.outer, R.k, 1)
        upstream = G if fmt == C else G.converted(C)  # matmul's operands share a format
        dotp = matmul(R.of(operand(deviation)).take(range(R.size), row), R.of(upstream).take(range(R.size), column), **steps)
        dotp = operand(dotp).take(range(ch.count), ch.kept)
        count = _scalar(float(R.k), C)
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
            found["grad_weight"] = multiply(operand(dotp).take(range(ch.count), per), operand(invstd).take(range(ch.count), per), **last)
        built[C] = found
        return found

    stats_var = None if training else V
    rounded, exact = _input_gradient(mode, R, G, W, True, stats_var, eps, out, rounding, overflow, workers)
    own = not (welford or rsqrt_ulps is not None)
    gradients = {"grad_x": _chained("batch_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_x"], hold=own)}
    if W is not None:
        rounded, exact = _weight_gradient(mode, R, G, True, None if training else (M, V), eps, per, out, rounding, overflow, workers)
        gradients["grad_weight"] = _chained("batch_norm.backward", "g", rounded, exact, fmt, lambda C: pieces(C)["grad_weight"], hold=own)
    if B is not None:
        gradients["grad_bias"] = _sum(G, axis=ch.axes, **last)
    return combined("batch_norm.backward", gradients)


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
    reciprocal root as the forward's model holds them; in training, for a float16 or bfloat16
    ``x``, that kernel takes its steps in the dtype, which ``compute=`` the dtype describes.
    In training a channel with a value that
    is not finite among its elements, gradients or weight has NaN gradients; in evaluation
    ``grad_x`` and ``grad_weight`` follow IEEE's rules element by element. ``grad`` must have
    ``x``'s shape. ``x``, the parameters and ``grad`` may also be earlier results.
    """
    return _batch_norm_gradients(x, grad, running_mean, running_var, weight, bias, training, eps, dtype, rounding, overflow, workers)


batch_norm.backward = _batch_norm_backward

_FORWARD = {"rms_norm": _rms_norm, "layer_norm": _layer_norm, "batch_norm": _batch_norm}
_BACKWARD = {"rms_norm": _rms_norm_gradients, "layer_norm": _layer_norm_gradients, "batch_norm": _batch_norm_gradients}
_DEFAULTS = (None, Rounding.NEAREST_EVEN, None, None)  # dtype, rounding, overflow, workers
_NAMES = ("dtype", "rounding", "overflow", "workers")


class NormAlgorithm(Algorithm):
    """``rms_norm``, ``layer_norm`` or ``batch_norm`` by another kernel's steps than the
    standard sequence, which is PyTorch's CPU kernel's. The reference is the operation's own;
    the algorithm has bounds (``tolerance()``, ``finite_range()``, ``may_be()`` and
    ``covers()``, and the same of the backward with ``backward_`` before the name). The
    methods: ``rsqrt_ulps`` (the square root and the division are one library function within
    that many units in the last place: CUDA's and MPS's ``rsqrt``); for ``layer_norm``,
    ``folded`` (``x * r + (-r * mean)`` before the weight and the bias: PyTorch's CPU kernel
    for float16 and bfloat16) and ``welford`` (Welford's method over any merge tree: CUDA's);
    for ``batch_norm``, ``centered`` (the mean subtracted first, the two products in either
    order: PyTorch's CPU kernel for an input that is not contiguous, and CUDA's) and
    ``welford`` (the statistics by Welford's method: CUDA's). A query takes the operation's
    arguments, then ``Result.tolerance``'s by keyword. No ``run()`` and no normal answer."""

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
        if "welford" in found and self.op == "layer_norm":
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


def layer_norm_algorithm(*, folded: bool = False, welford: bool = False, rsqrt_ulps=None) -> NormAlgorithm:
    """``layer_norm`` by another kernel's steps (``NormAlgorithm``): any of ``folded``,
    ``welford`` and ``rsqrt_ulps``."""
    return NormAlgorithm("layer_norm", {"folded": folded, "welford": welford, "rsqrt_ulps": rsqrt_ulps})


def batch_norm_algorithm(*, centered: bool = False, welford: bool = False, rsqrt_ulps=None) -> NormAlgorithm:
    """``batch_norm`` by another kernel's steps (``NormAlgorithm``): any of ``centered``,
    ``welford`` and ``rsqrt_ulps``."""
    return NormAlgorithm("batch_norm", {"centered": centered, "welford": welford, "rsqrt_ulps": rsqrt_ulps})


__all__ = ["rms_norm", "layer_norm", "batch_norm", "rms_norm_algorithm", "layer_norm_algorithm", "batch_norm_algorithm", "NormAlgorithm"]
