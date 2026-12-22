"""``max_pool`` and ``adaptive_max_pool`` (category ``nn.pooling``).

Each output element is the largest element of its window, nothing rounded (``proofs/extrema.md``): the windows are
those PyTorch's kernel size, stride, padding, dilation, and ceil mode address in 1, 2, and 3 dimensions, or its
adaptive windows, and a position in the padding is no element. The values come from ``_image.reduced`` over the
windows' positions (``_image.windows``), and the gradient sends each window's ``grad`` to its first largest element in
the window's scan order (its last NaN where it holds one), an element in several windows receiving their sum
(``extrema._selection_gradient``). Values only: no indices.
"""

from __future__ import annotations

import math
import operator

from .._array import row_major_strides
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..formats import Format, Rounding
from ..result import Result
from . import _image as im
from ._operands import grad_operand, operand
from ._product_core import combined
from ._rounding import encode_options, output_format
from .extrema import _real_input, _selection_gradient

for _key in ("max_pool", "adaptive_max_pool"):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=("values only: no indices",)))
    register(
        OpSpec(
            f"{_key}.backward",
            boundaries={"grad_x": Uses("sum", "each window's grad at its first largest element, summed per element over the windows")},
            guarantee="correctly_rounded",
            limitations=(NO_INTEGER_GRADIENT, "PyTorch's CPU backward adds into a 16-bit gradient in the dtype: tolerance(compute=dtype); "
                         "CUDA's atomic adds: standard=\"any_order\""),
        )
    )


def _sizes(value, d: int, name: str, least: int) -> tuple:
    """A pool's parameter as d ints, each at least ``least``: one int for every dimension, or a sequence of d."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int or a sequence of ints, got a bool")
    try:
        found = (operator.index(value),) * d
    except TypeError:
        found = tuple(operator.index(v) for v in value)
    if len(found) != d:
        raise ValueError(f"{name} needs {d} values, one per pooled dimension, got {len(found)}")
    if any(v < least for v in found):
        raise ValueError(f"{name} must be at least {least}, got {found}")
    return found


def _dims(x_ndim: int, size) -> int:
    """The number of pooled dimensions: a sequence's length, or for one int every dimension after (N, C)."""
    try:
        operator.index(size)
    except TypeError:
        d = len(tuple(size))
    else:
        d = x_ndim - 2
    if not 1 <= d <= 3:
        raise ValueError(f"a pool runs over 1, 2, or 3 dimensions, got {d}")
    if x_ndim not in (d + 1, d + 2):
        raise ValueError(f"a {d}-dimensional pool takes an input of {d + 1} or {d + 2} dimensions ((C, ...) or (N, C, ...)), got {x_ndim}")
    return d


def _output_size(length: int, kernel: int, stride: int, pad: int, dilation: int, ceil_mode: bool) -> int:
    """PyTorch's pooling_output_shape: the number of windows along one dimension."""
    span = length + 2 * pad - dilation * (kernel - 1) - 1 + (stride - 1 if ceil_mode else 0)
    out = span // stride + 1
    if ceil_mode and (out - 1) * stride >= length + pad:
        out -= 1  # the last window starts inside the input or its left padding
    return out


class _Windows:
    """A pool's windows over an input of ``shape`` whose last d dimensions are pooled: the output's shape, its
    positions as ``_image.reduced`` takes them, and their width."""

    def __init__(self, shape: tuple, d: int, outs: list, tables: list, widths: list) -> None:
        spatial = shape[len(shape) - d :]
        for table, width, length in zip(tables, widths, spatial):
            for o in range(len(table) // width):
                if all(c < 0 for c in table[o * width : (o + 1) * width]):
                    raise ValueError(f"a window of no element along a dimension of size {length}")
        planes = math.prod(shape[: len(shape) - d])
        self.shape = tuple(shape[: len(shape) - d]) + tuple(outs)
        self.width = math.prod(widths)
        self.positions = im.windows(planes, math.prod(spatial), outs, widths, tables, row_major_strides(spatial)) if math.prod(self.shape) else b""


def _fixed_windows(shape: tuple, kernel_size, stride, padding, dilation, ceil_mode: bool) -> _Windows:
    d = _dims(len(shape), kernel_size)
    kernel = _sizes(kernel_size, d, "kernel_size", 1)
    stride = kernel if stride is None or (isinstance(stride, (list, tuple)) and not stride) else _sizes(stride, d, "stride", 1)
    pad = _sizes(padding, d, "padding", 0)
    dilation = _sizes(dilation, d, "dilation", 1)
    if any(p > k // 2 for p, k in zip(pad, kernel)):
        raise ValueError(f"padding must be at most half of kernel_size, got {pad} for {kernel}")
    outs, tables = [], []
    for length, k, s, p, r in zip(shape[len(shape) - d :], kernel, stride, pad, dilation):
        out = _output_size(length, k, s, p, r, ceil_mode)
        if out < 1:
            raise ValueError(f"a pool's window of {k} (dilation {r}) does not fit a dimension of {length} with padding {p}")
        outs.append(out)
        tables.append([c if 0 <= c < length else -1 for o in range(out) for c in (o * s - p + j * r for j in range(k))])
    return _Windows(shape, d, outs, tables, list(kernel))


def _adaptive_windows(shape: tuple, output_size) -> _Windows:
    d = _dims(len(shape), output_size)
    outs = _sizes(output_size, d, "output_size", 1)
    tables, widths = [], []
    for length, out in zip(shape[len(shape) - d :], outs):
        if length < 1:
            raise ValueError("adaptive_max_pool takes pooled dimensions of at least one element")
        # PyTorch's start_index and end_index: floor(o L / out) to ceil((o + 1) L / out)
        spans = [(o * length // out, -(-(o + 1) * length // out)) for o in range(out)]
        width = max(b - a for a, b in spans)
        widths.append(width)
        tables.append([a + j if a + j < b else -1 for a, b in spans for j in range(width)])
    return _Windows(shape, d, list(outs), tables, widths)


def _pooled(op: str, x, windows: _Windows, workers, backward) -> Result:
    X = _real_input(op, x)
    return im.reduced(op, im.MAX, X, windows.positions, windows.width, windows.shape, out=X.array.dtype, workers=workers, backward=backward,
                      filled=True)


def _pool_backward(op: str, x, grad, windows: _Windows, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                   overflow: str | None = None, workers: int | None = None) -> Result:
    X = _real_input(op, x)
    fmt = X.array.dtype
    G = grad_operand(op, grad, windows.shape, fmt)
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)
    if not G.array.size:
        from .scatter import _exact_zeros

        return combined(f"{op}.backward", {"grad_x": _exact_zeros(f"{op}.backward", "output", out, X.array.shape)})
    inner = _selection_gradient(f"{op}.backward", im.MAX, im.RULE_POOL, X, G, windows.positions, windows.width, out, rounding, overflow, workers)
    return combined(f"{op}.backward", {"grad_x": inner})


@ieee
def max_pool(x, kernel_size, stride=None, padding=0, dilation=1, *, ceil_mode: bool = False, workers: int | None = None) -> Result:
    """The largest element of each window, as ``torch.nn.functional.max_pool1d``, ``max_pool2d``, and ``max_pool3d``
    take them: ``x`` is (N, C, ...) or (C, ...), pooled over its last d dimensions, d the length of ``kernel_size``
    (1 to 3; one int pools every dimension after N and C). ``stride`` (default ``kernel_size``), ``padding`` (at most
    half the kernel, a position there no element), and ``dilation`` are an int or d ints; ``ceil_mode`` rounds the
    number of windows up, with the last window starting inside the input or its left padding, as PyTorch's
    pooling_output_shape. Values only: no indices. A window wholly in the padding raises ValueError (PyTorch returns
    -inf there, with an index outside the input).

    Each output is ``max`` of its window, nothing rounded: NaN where the window holds one, +0 where the largest are
    zeros of both signs (either zero covered). ``x`` may also be an earlier result, with ``max``'s bounds per window,
    and ``flush_to_zero`` its rules. MPS's pooling drops a NaN that is not first in its window: not covered. Proof:
    ``proofs/extrema.md``.
    """
    X = operand(x)
    windows = _fixed_windows(X.array.shape, kernel_size, stride, padding, dilation, bool(ceil_mode))

    def backward(grad, **options):
        return _pool_backward("max_pool", X, grad, windows, **options)

    return _pooled("max_pool", X, windows, workers, backward)


@ieee
def _max_pool_backward(x, grad, kernel_size, stride=None, padding=0, dilation=1, *, ceil_mode: bool = False, dtype: Format | str | None = None,
                       rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``max_pool(x, ...)`` for the output gradient ``grad`` (the output's shape), in ``x``'s shape and
    dtype: each window's ``grad`` goes to its first largest element in the window's scan order (row-major over the
    kernel), or to its last NaN where it holds one, as PyTorch's CPU and CUDA kernels send it; an element in several
    windows receives their sum, the exact sum rounded once, with ``sum``'s model in output order. PyTorch's CPU backward
    adds in the dtype (``tolerance(compute=<the dtype>)`` in float16 and bfloat16), and CUDA's ``max_pool3d`` and the
    MPS kernels add atomically (``standard="any_order"``). ``x`` and ``grad`` may also be earlier results: where the
    boxes leave a window's choice open, an element whose upper end reaches the largest lower end may receive any share
    from 0 to ``grad``, and one that alone reaches it receives ``grad``, where no element of the window may be NaN or
    read as a zero. Proof: ``proofs/extrema.md``, Backward."""
    X = operand(x)
    windows = _fixed_windows(X.array.shape, kernel_size, stride, padding, dilation, bool(ceil_mode))
    return _pool_backward("max_pool", X, grad, windows, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)


@ieee
def adaptive_max_pool(x, output_size, *, workers: int | None = None) -> Result:
    """The largest element of each adaptive window, as ``torch.nn.functional.adaptive_max_pool1d``, ``2d``, and ``3d``:
    ``x`` is (N, C, ...) or (C, ...), and along each of its last d dimensions (d the length of ``output_size``, 1 to 3;
    one int for every dimension after N and C) output o reads the input from floor(o L / out) up to ceil((o + 1) L /
    out). Values only. Each output is ``max`` of its window, with ``max_pool``'s rules. Proof: ``proofs/extrema.md``."""
    X = operand(x)
    windows = _adaptive_windows(X.array.shape, output_size)

    def backward(grad, **options):
        return _pool_backward("adaptive_max_pool", X, grad, windows, **options)

    return _pooled("adaptive_max_pool", X, windows, workers, backward)


@ieee
def _adaptive_max_pool_backward(x, grad, output_size, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                                overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``adaptive_max_pool(x, output_size)``: ``max_pool.backward``'s rule over the adaptive windows
    (PyTorch's CPU backward adds in the dtype, CUDA's and MPS's atomically). Proof: ``proofs/extrema.md``, Backward."""
    X = operand(x)
    return _pool_backward("adaptive_max_pool", X, grad, _adaptive_windows(X.array.shape, output_size), dtype=dtype, rounding=rounding,
                          overflow=overflow, workers=workers)


max_pool.backward = _max_pool_backward
adaptive_max_pool.backward = _adaptive_max_pool_backward

__all__ = ["max_pool", "adaptive_max_pool"]
