"""``cumulative_sum`` along an axis (category ``scan.cumulative``).

The running sum: every prefix of each line along the axis is its exact sum rounded once. A
product call per prefix would read each line once per element, so the prefixes come from one
pass of the running-sum engine (``csrc/running.c``): the exact sums, each prefix's bound updated
from the one before, and the normal answer by a sequential emulation
(``proofs/cumulative_sum.md``). A complex running sum adds its real and imaginary parts
separately.
"""

from __future__ import annotations

import functools
import itertools
import math

from .. import _native
from .._array import Array, as_parts_layout, take_elements
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, register
from ..exact import ExactArray
from ..formats import _INT_OVERFLOW_CODES, Format, Rounding, _float_codes, float64, int64, uint8
from ..result import Bounds, Result, exact_bounds, integer_bounds
from ._operands import Operand, grad_operand, holds, operand
from ._product_core import combined
from ._rounding import bound_precision, compute_format, encode_options, output_format
from ._shapes import unravel
from .reduction import _as_int64

register(
    OpSpec(
        "cumulative_sum",
        boundaries={"accumulate": Boundary("round", "each prefix: the running sum plus the next element, in index order")},
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs are summed in int64, as PyTorch sums them",),
    )
)
register(
    OpSpec(
        "cumulative_sum.backward",
        boundaries={"grad_x": Boundary("round", "the running sum of grad from the far end of the axis")},
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)

_TILE = 1 << 16  # elements per call into the C, each on a worker


def _lines(shape: tuple, axis: int, reverse: bool = False) -> tuple:
    """The row-major positions of ``shape``'s elements line by line along ``axis`` (from the far end
    with ``reverse``) and each element's place among them, as ``_native.Tiled``s, the number of
    lines and their length; None for both where the lines are the rows already."""
    n = shape[axis]
    count = math.prod(shape) // n if n else 0
    if axis == len(shape) - 1 and not reverse:
        return None, None, count, n
    # A blocks of n B elements: the dimensions before the axis, the axis, and those after it
    A, B = math.prod(shape[:axis]), math.prod(shape[axis + 1 :])
    first, step = (n - 1, -1) if reverse else (0, 1)
    # in each block, line b's entry j is the element at b + (first + step j) B, and the element at j B + b is entry
    # b n + first + step j of the block's lines
    positions = _native.Tiled(_native.strided_positions((B, n), (1, step * B), first * B).tobytes(), n * B, A)
    back = _native.Tiled(_native.strided_positions((n, B), (step, n), first).tobytes(), n * B, A)
    return positions, back, count, n


def _running(op: str, name: str, X: Operand, axis: int, out: Format, rounding, overflow, workers, backward, reverse: bool = False) -> Result:
    """The running sums of a real or integer operand ``X`` along ``axis``, in ``X``'s shape."""
    shape = X.array.shape
    fmt = X.array.dtype
    options = encode_options(out, rounding, overflow)
    positions, back, rows, n = _lines(shape, axis, reverse)
    lined = X if positions is None else X.take(positions, (rows, n))
    data = bytes(lined.array.buffer), lined.array.dtype._layout, lined.array.byteorder == "big"
    tiles = _native.tiles(rows, max(1, _TILE // max(n, 1)))
    if out.kind == "int":
        codes = (0, _INT_OVERFLOW_CODES[options["overflow"]])
    else:
        codes = _float_codes(out, options["rounding"], options["overflow"])

    def sums(values: Array, workers) -> list:
        # each line's running sums of these values, by the C; an integer sum outside out with overflow "error" raises
        given = bytes(values.buffer), values.dtype._layout, values.byteorder == "big"
        found = _native.run([functools.partial(_native.running_reference, *given, n, out._layout, *codes, r0, r1) for r0, r1 in tiles], workers)
        for tile in found:
            if tile[0] is None:
                at = tile[1]
                if positions is not None:
                    r, j = divmod(at, len(positions.base) // 8)
                    at = memoryview(positions.base).cast("q")[j] + positions.stride * r
                index = unravel(at, shape)
                raise OverflowError(f"output element {index} is {tile[2]}, outside the {out.name} range [{out.min_value}, {out.max_value}]")
        return found

    encodings, flags, midpoints = _native.joined(sums(lined.array, workers), 3)
    total = (rows * n,)

    def placed(array: Array) -> Array:
        return array.reshape(shape) if back is None else take_elements(array, back, shape)

    rounded_lines = Array(out, total, encodings)
    rounded = placed(rounded_lines)
    exact = ExactArray._from_storage(total, 1, flags, midpoints)
    exact = exact.reshape(shape) if back is None else exact.take(back, shape)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        radius = lined.radius(compute, ulps, flush, standard, workers)
        if out.kind == "int":
            if radius is None:
                return {name: exact_bounds(rounded)}
            # every stored value within its range: the prefixes of the ranges' ends
            inner = lined.bounds(compute, ulps, flush, standard, workers)
            lows, highs = [int(v) for v in inner.low.values()], [int(v) for v in inner.high.values()]
            ranges = [pair for r in range(rows) for pair in zip(itertools.accumulate(lows[r * n : (r + 1) * n]), itertools.accumulate(highs[r * n : (r + 1) * n]))]
            found = integer_bounds(rounded_lines, options["overflow"], ranges)
            return {name: found.reshape(shape) if back is None else found.take(back, shape)}
        C = compute_format(compute, fmt)
        marks = lined.marks(compute, ulps, flush, standard, workers)
        radii = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
        w = bound_precision(C, out)
        size = out.itemsize
        calls = [functools.partial(_native.running_bounds, *data, *radii, None if marks is None else bytes(marks), n, C._layout, flush, standard == "normal",
                                   out._layout, float64._layout, *codes, encodings[r0 * n * size : r1 * n * size], w, r0, r1) for r0, r1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        flat = Bounds(Array(float64, total, tols), Array(out, total, lows), Array(out, total, highs), Array(uint8, total, set_flags))
        return {name: flat.reshape(shape) if back is None else flat.take(back, shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if out.kind == "int":
            if lined._normal is None:
                return {name: rounded}
            # integer arithmetic is exact: the running sums of the normal values, the overflow rule applied once
            return {name: placed(Array(out, total, _native.joined(sums(lined.normal(compute, flush, workers), workers), 3)[0]))}
        C = compute_format(compute, fmt)
        values = lined.normal(compute, flush, workers)
        xn = bytes(values.buffer), values.dtype._layout, values.byteorder == "big"
        calls = [functools.partial(_native.running_normal, *xn, n, C._layout, flush, out._layout, *codes, r0, r1) for r0, r1 in tiles]
        return {name: placed(Array(out, total, b"".join(_native.run(calls, workers))))}

    guarantee = "exact" if out.kind == "int" else "correctly_rounded"
    return Result(op, guarantee, {name: rounded}, {name: exact}, tolerance, backward, normal)


def _scan(op: str, name: str, x, axis: int, dtype, rounding, overflow, workers, backward, reverse: bool = False) -> Result:
    X = operand(x)
    ndim = X.array.ndim
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError(f"axis must be an int, got {type(axis).__name__}")
    if not -max(ndim, 1) <= axis < max(ndim, 1):
        raise ValueError(f"axis {axis} is out of range for {ndim} dimensions")
    fmt = int64 if X.array.dtype.kind in ("int", "bool") else X.array.dtype
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    if fmt is int64:
        X = X.converted(int64) if X.array.dtype.kind == "int" and holds(int64, X.array.dtype) else _as_int64(X)
    if ndim == 0:
        # a scalar is its own running sum, along axis 0 or -1 as in PyTorch: a line of one element, viewed back
        line = _scan(op, name, X.take(range(1), (1,)), 0, dtype, rounding, overflow, workers, None, reverse)
        return line._view(None, (), backward)
    shape = X.array.shape
    axis %= ndim
    if fmt.kind != "complex":
        return _running(op, name, X, axis, out, rounding, overflow, workers, backward, reverse)
    # a complex running sum: its real and imaginary parts are two running sums, the parts as a last axis of 2
    parts = X.as_real()
    inner = _running(op, name, parts.take(range(2 * X.array.size), shape + (2,)), axis, out.component, rounding, overflow, workers, None, reverse)
    flat = (2 * X.array.size,)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {name: inner._bounds_of(compute, ulps, flush, standard, workers).reshape(flat).paired(out, shape)}

    def normal(compute, flush, workers=None):
        return {name: as_parts_layout(inner.normal(compute, flush_to_zero=flush, workers=workers).reshape(flat), out, shape)}

    return Result(op, inner.guarantee, {name: as_parts_layout(inner._single().reshape(flat), out, shape)}, {name: inner.exact.reshape(flat).paired(shape)}, tolerance,
                  backward, normal)


@ieee
def cumulative_sum(x, axis: int, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """The running sum of ``x`` along ``axis``: element ``i`` of each line is the sum of the
    line's elements 0 to ``i``, in ``x``'s shape (``torch.cumsum``).

    Each output element is that exact sum rounded once to ``dtype`` (default: the input
    dtype; int64 for integer and bool inputs, as PyTorch sums them), which must be of that
    kind. A complex running sum adds its real and imaginary parts as two separate sums. An
    exact zero sum is +0 (-0 when rounding toward -inf). Integer results wrap on overflow
    unless ``overflow`` says otherwise.

    ``tolerance()`` bounds an implementation that keeps one running sum in the compute format
    and rounds it after each addition, in index order: a running sum's normal standard is
    index order only. With ``standard="any_order"`` each prefix may be added in any order,
    as a parallel scan on a GPU does. Later elements have larger tolerances: each has one
    more rounding behind it. PyTorch's CPU kernel keeps a float32 running sum in float64,
    which is ``tolerance(compute="float64")``; its float16 and bfloat16 sums run in float32,
    the default. ``x`` may also be an earlier result. The reversed and exclusive forms are
    flips and shifts of this one. Proof: ``proofs/cumulative_sum.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _cumulative_sum_backward(source, grad, axis, **options)

    return _scan("cumulative_sum", "y", x, axis, dtype, rounding, overflow, workers, backward)


@ieee
def _cumulative_sum_backward(x, grad, axis: int, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                             overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``cumulative_sum(x, axis)`` for the output gradient ``grad``.

    ``grad_x`` at element ``i`` of each line is the sum of ``grad`` from ``i`` to the line's
    end: the running sum of ``grad`` taken from the far end of the axis, each element exact
    and rounded once to ``x``'s dtype. ``tolerance()`` bounds that running sum as
    ``cumulative_sum`` bounds one. ``grad`` must have ``x``'s shape.
    """
    X = operand(x)
    G = grad_operand("cumulative_sum", grad, X.array.shape, X.array.dtype)
    inner = _scan("cumulative_sum.backward", "g", G, axis, output_format(dtype, X.array.dtype), rounding, overflow, workers, None, reverse=True)
    return combined("cumulative_sum.backward", {"grad_x": inner})


cumulative_sum.backward = _cumulative_sum_backward

__all__ = ["cumulative_sum"]
