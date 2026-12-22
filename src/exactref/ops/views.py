"""The views (categories ``array.indexing.gather``, ``array.manipulation``, ``array.diagonal``,
``array.padding``, and ``array.triangular``).

Each view moves the elements of an array or of an earlier result by position and computes
nothing. Its result has, at each output position, the rounded value, exact enclosure, bounds,
flags, and normal answer of the source position it reads; a join (``concat``, ``stack``, a
constant ``pad``, ``tril``, and ``triu``) reads several sources and exact constants, and
``pad``'s given value is ``convert_float_format`` of that number (``proofs/views.md``). Whether a
move is the right one for an implementation (its shapes, strides, aliasing, and index legality)
is not judged here.
"""

from __future__ import annotations

import builtins
import math
import operator
from array import array as _pyarray
from collections.abc import Sequence

from .. import _native
from .._array import Array, _normalize_shape, as_parts_layout, row_major_strides
from .._fenv import ieee
from ..boundaries import OpSpec, Uses, register
from ..convert import asarray
from ..exact import ExactArray, array_entries, exact_entry
from ..formats import Format, Rounding
from ..result import Result, _point_bounds, _view_backward
from ..values import ComplexValue, FloatValue
from ._operands import exact_scalar, storable
from ._shapes import broadcast_positions, broadcast_shapes, strided_positions, wrap_axes
from .elementwise import _inputs, _multiply_result

_NO_BACKWARD = "no backward of its own: call the backward of the operation that made the source, with the gradient moved back"
for _key in ("slice", "permute_dims", "flip", "roll", "diagonal", "index_select", "gather", "broadcast_to", "repeat", "tile", "concat", "stack",
             "tril", "triu"):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=(_NO_BACKWARD,)))
register(
    OpSpec(
        "pad",
        boundaries={"value": Uses("convert_float_format", "the given value in the output's format, at every padded position")},
        guarantee="correctly_rounded",
        limitations=(_NO_BACKWARD, "modes constant, reflect, replicate, and circular"),
    )
)

_MODES = ("constant", "reflect", "replicate", "circular")
_RUN = 64  # below this many elements per run along the inner axes, positions are listed one by one
_ODD_BITS = 55  # a wide integer pad value is rounded to odd at this many bits: two more than float64's precision


def _source(op: str, x) -> Result:
    """``x`` as a one-output result: an earlier result itself, or an array as the exact result of
    ``op`` (each part held exactly, with its own flag if non-finite)."""
    if isinstance(x, Result):
        x._single("viewed")
        return x
    values = asarray(x)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"output": _point_bounds(values, workers)}

    def normal(compute, flush, workers=None):
        return {"output": values}

    return Result(op, "exact", {"output": values}, {"output": lambda: array_entries(values)}, tolerance, _view_backward, normal)


def _axis_positions(shape: tuple, axis: int, idx: Sequence, fill: int | None = None) -> Sequence[int]:
    """For an output of ``shape`` with axis ``axis`` of length ``len(idx)``: the row-major
    position in an array of ``shape`` that each element reads, coordinate i along the axis
    reading coordinate ``idx[i]``, and an entry None reading position ``fill``."""
    outer, n, inner = math.prod(shape[:axis]), shape[axis], math.prod(shape[axis + 1 :])
    m = len(idx)
    if not outer * m * inner:
        return range(0)
    if isinstance(idx, range):
        return strided_positions((outer, m, inner), (n * inner, idx.step * inner, 1), idx.start * inner)
    if inner < _RUN:
        return _pyarray("q", (fill if j is None else (o * n + j) * inner + k for o in range(outer) for j in idx for k in range(inner)))
    # per coordinate a block of its positions (outer x inner), then the blocks' rows taken in output order
    filled = b"" if fill is None else _pyarray("q", [fill]).tobytes() * (outer * inner)
    blocks = b"".join(filled if j is None else _native.strided_positions((outer, inner), (n * inner, 1), j * inner).tobytes() for j in idx)
    found = _pyarray("q")
    found.frombytes(_native.take_records(blocks, 8 * inner, _native.strided_positions((outer, m), (1, outer))))
    return found


def _composed(first: Sequence[int], then: Sequence[int]) -> Sequence[int]:
    """``first[then[i]]`` for each i: positions ``then`` into an array whose elements are positions ``first``."""
    if isinstance(first, range):
        if first.start == 0 and first.step == 1:
            return then
        if isinstance(then, range):
            if not then:
                return range(0)
            step = first.step * then.step
            return range(first[then.start], first[then.start] + step * len(then), step)
    data = first if isinstance(first, _pyarray) else _pyarray("q", first)
    found = _pyarray("q")
    found.frombytes(_native.take_records(data.tobytes(), 8, then))
    return found


def _moves(shape: tuple, maps: list, fill: int | None = None) -> tuple:
    """The positions an output reads in a source of ``shape``, and the output's shape: along each
    axis a, coordinate i reads coordinate ``maps[a][i]`` (``maps[a]`` None: the axis as it is),
    and an entry None reads position ``fill``, the joined constant's."""
    positions, current = range(math.prod(shape)), tuple(shape)
    for a, idx in enumerate(maps):
        if idx is None:
            continue
        if fill is not None and not isinstance(idx, range) and None in idx:
            extended = _pyarray("q", positions)
            extended.append(fill)  # the constant at the one position past the current elements
            positions = _composed(extended, _axis_positions(current, a, idx, len(extended) - 1))
        else:
            positions = _composed(positions, _axis_positions(current, a, idx))
        current = current[:a] + (len(idx),) + current[a + 1 :]
    return positions, current


def _ints(value) -> tuple:
    """An int, or a sequence of them, as a tuple."""
    try:
        return (operator.index(value),)
    except TypeError:
        return tuple(operator.index(v) for v in value)


def _optional(value) -> tuple:
    """An int or None, or a sequence of them, as a tuple."""
    if value is None:
        return (None,)
    try:
        return (operator.index(value),)
    except TypeError:
        return tuple(None if v is None else operator.index(v) for v in value)


def _axes_of(axis, ndim: int) -> list:
    """The axes ``axis`` names (None: every one), wrapped, each at most once."""
    if axis is None:
        return list(range(ndim))
    found = _ints(axis)
    return wrap_axes(found, ndim, ndim, axis)


def _one_axis(axis, ndim: int) -> int:
    return wrap_axes((operator.index(axis),), ndim, ndim, axis)[0]


def _index_values(index) -> tuple:
    """An index argument as (its values in row-major order, its shape): a sequence of ints, or an integer array."""
    if isinstance(index, (list, tuple, range)) and all(isinstance(v, int) for v in index):
        return [operator.index(v) for v in index], (len(index),)
    found = asarray(index)
    if found.dtype.kind != "int":
        raise TypeError(f"index must be an integer array, got {found.dtype.name}")
    return found.reshape((found.size,)).tolist(), found.shape


def _checked(values: list, n: int, what: str) -> list:
    """Indices into an axis of length ``n``, each in [-n, n), a negative one counting from the end."""
    bad = next((v for v in values if not -n <= v < n), None)
    if bad is not None:
        raise IndexError(f"index {bad} is out of range for {what} of size {n}")
    return [v % n for v in values]


@ieee
def slice(x, start, stop, step=None) -> Result:
    """The elements of ``x`` from ``start`` to ``stop`` by ``step`` along its leading axes.

    ``start``, ``stop``, and ``step`` give one entry per axis from the first (an int for the
    first axis alone), each read as Python's ``slice`` reads it: None for the default, a negative
    value counting from the end, a value past the ends clamped, and a negative step moving
    backward (PyTorch's slicing takes positive steps only). Axes past the entries are kept whole.
    ``x`` is an array or an earlier result; the view moves its values, bounds, and normal
    answer and computes nothing (``proofs/views.md``). An array's view is exact.
    """
    S = _source("slice", x)
    shape = S._single().shape
    starts, stops = _optional(start), _optional(stop)
    steps = (None,) * len(starts) if step is None else _optional(step)
    if not len(starts) == len(stops) == len(steps):
        raise ValueError(f"start, stop, and step need one entry per axis each, got {len(starts)}, {len(stops)}, and {len(steps)}")
    if len(starts) > len(shape):
        raise ValueError(f"{len(starts)} axes sliced in an array of {len(shape)} dimensions")
    maps = [range(*builtins.slice(a, b, c).indices(shape[d])) for d, (a, b, c) in enumerate(zip(starts, stops, steps))]
    positions, out_shape = _moves(shape, maps)
    return S._view(positions, out_shape, _view_backward)


@ieee
def permute_dims(x, axes=None) -> Result:
    """``x`` with its axes in the order ``axes`` (default: reversed), as ``numpy.transpose``
    and ``torch.permute`` order them: output axis i is ``x``'s axis ``axes[i]``. The view
    moves values, bounds, and normal answer (``slice`` describes it); it is a permutation of the
    elements, so a source with its own ``covers()`` (``cholesky``, ``solve_triangular``) judges
    the output moved back."""
    S = _source("permute_dims", x)
    shape = S._single().shape
    ndim = len(shape)
    order = list(range(ndim))[::-1] if axes is None else _axes_of(axes, ndim)
    if len(order) != ndim:
        raise ValueError(f"axes must name each of the {ndim} dimensions once, got {axes}")
    strides = row_major_strides(shape)
    out_shape = tuple(shape[a] for a in order)
    return S._view(strided_positions(out_shape, [strides[a] for a in order]), out_shape, _view_backward)


@ieee
def flip(x, axis=None) -> Result:
    """``x`` with the order of its elements reversed along ``axis`` (an int or ints; None: every
    axis). A permutation, as ``permute_dims`` describes."""
    S = _source("flip", x)
    shape = S._single().shape
    axes = _axes_of(axis, len(shape))
    positions, out_shape = _moves(shape, [range(n - 1, -1, -1) if d in axes else None for d, n in enumerate(shape)])
    return S._view(positions, out_shape, _view_backward)


@ieee
def roll(x, shift, axis=None) -> Result:
    """``x`` with its elements moved ``shift`` places toward higher indices along ``axis``, those
    that pass the end coming back at the start: coordinate i reads (i - shift) mod n. ``shift``
    and ``axis`` are ints or sequences of one length (one shift for several axes applies to each;
    the shifts of a repeated axis add up); with ``axis`` None the elements are rolled in
    row-major order and keep ``x``'s shape. A permutation, as ``permute_dims`` describes."""
    S = _source("roll", x)
    shape = S._single().shape
    shifts = _ints(shift)
    if axis is None:
        if len(shifts) != 1:
            raise ValueError("roll without an axis takes one shift")
        size = math.prod(shape)
        positions, _ = _moves((size,), [[(i - shifts[0]) % size for i in range(size)]] if size else [None])
        return S._view(positions, shape, _view_backward)
    axes = _ints(axis)
    if len(shifts) == 1:
        shifts *= len(axes)
    if len(shifts) != len(axes):
        raise ValueError(f"roll takes one shift per axis, got {len(shifts)} shifts for {len(axes)} axes")
    total = [0] * len(shape)
    for a, s in zip(axes, shifts):
        total[_one_axis(a, len(shape))] += s
    maps = [[(i - s) % n for i in range(n)] if s % max(n, 1) else None for s, n in zip(total, shape)]
    positions, out_shape = _moves(shape, maps)
    return S._view(positions, out_shape, _view_backward)


@ieee
def diagonal(x, offset: int = 0, axis1: int = 0, axis2: int = 1) -> Result:
    """The diagonal of ``x`` in the plane of ``axis1`` and ``axis2``, as ``numpy.diagonal`` and
    ``torch.diagonal`` take it: the elements at (i, i + offset), or at (i - offset, i) for a
    negative ``offset``, along a new last axis, the other axes kept in order. The view moves
    values, bounds, and normal answer (``slice`` describes it)."""
    S = _source("diagonal", x)
    shape = S._single().shape
    ndim = len(shape)
    if ndim < 2:
        raise ValueError(f"diagonal needs at least 2 dimensions, got {ndim}")
    a1, a2 = wrap_axes((operator.index(axis1), operator.index(axis2)), ndim, ndim, (axis1, axis2))
    offset = operator.index(offset)
    n1, n2 = shape[a1], shape[a2]
    length = max(0, min(n1, n2 - offset) if offset >= 0 else min(n1 + offset, n2))
    strides = row_major_strides(shape)
    others = [d for d in range(ndim) if d not in (a1, a2)]
    out_shape = tuple(shape[d] for d in others) + (length,)
    start = offset * strides[a2] if offset >= 0 else -offset * strides[a1]
    positions = strided_positions(out_shape, [strides[d] for d in others] + [strides[a1] + strides[a2]], start if length else 0)
    return S._view(positions, out_shape, _view_backward)


@ieee
def index_select(x, index, axis=None) -> Result:
    """The elements of ``x`` at ``index`` along ``axis``: coordinate i reads ``index[i]``, which
    may repeat and leave out coordinates (``torch.index_select``; the Array API's ``take``).
    ``index`` is a sequence of ints or a 1-D integer array, each in [-n, n), a negative one
    counting from the end; with ``axis`` None ``x`` is read flattened. The view moves values,
    bounds, and normal answer (``slice`` describes it)."""
    S = _source("index_select", x)
    shape = S._single().shape
    values, index_shape = _index_values(index)
    if len(index_shape) > 1:
        raise ValueError(f"index must be 1-D, got shape {index_shape}")
    if axis is None:
        shape, axis = (math.prod(shape),), 0
    else:
        axis = _one_axis(axis, len(shape))
    maps = [None] * len(shape)
    maps[axis] = _checked(values, shape[axis], f"axis {axis}")
    positions, out_shape = _moves(shape, maps)
    return S._view(positions, out_shape, _view_backward)


@ieee
def gather(x, index, *, axis: int) -> Result:
    """The elements of ``x`` that ``index`` names along ``axis``, as ``torch.gather`` reads them:
    the output has ``index``'s shape, and its element at i reads ``x`` at i's coordinates with
    the one along ``axis`` replaced by ``index[i]``. ``index`` is an integer array of ``x``'s
    number of dimensions, no longer than ``x`` along the other axes, its values in [-n, n), a
    negative one counting from the end. The view moves values, bounds, and normal answer
    (``slice`` describes it)."""
    S = _source("gather", x)
    shape = S._single().shape
    values, index_shape = _index_values(index)
    if len(index_shape) != len(shape):
        raise ValueError(f"index must have x's {len(shape)} dimensions, got {len(index_shape)}")
    source_shape, read_shape = (shape, index_shape) if shape else ((1,), (1,))  # a single element is an axis of size 1
    axis = _one_axis(axis, len(source_shape))
    for d, (m, n) in enumerate(zip(read_shape, source_shape)):
        if d != axis and m > n:
            raise ValueError(f"index's dimension {d} ({m}) exceeds x's ({n})")
    strides = row_major_strides(source_shape)
    base = strided_positions(read_shape, [0 if d == axis else s for d, s in enumerate(strides)])
    step = strides[axis]
    picked = _checked(values, source_shape[axis], f"axis {axis}")
    positions = _pyarray("q", (b + v * step for b, v in zip(base, picked)))
    return S._view(positions, index_shape, _view_backward)


@ieee
def broadcast_to(x, shape) -> Result:
    """``x`` repeated to ``shape`` by NumPy's broadcasting rules: an axis of length 1 is repeated
    along that axis, and new leading axes repeat the whole. The view moves values, bounds, and
    normal answer (``slice`` describes it)."""
    S = _source("broadcast_to", x)
    own = S._single().shape
    shape = _normalize_shape(shape)
    if len(shape) < len(own) or broadcast_shapes(shape, own) != shape:
        raise ValueError(f"cannot broadcast shape {own} to {shape}")
    return S._view(broadcast_positions(shape, own), shape, _view_backward)


@ieee
def repeat(x, repeats, axis=None) -> Result:
    """``x`` with each element followed by its copies along ``axis`` (``numpy.repeat``,
    ``torch.repeat_interleave``): ``repeats`` is one count for every element or one per element
    along the axis, each at least 0; with ``axis`` None ``x`` is read flattened. The view moves
    values, bounds, and normal answer (``slice`` describes it). ``tile`` lays the whole array end
    to end (``torch.Tensor.repeat``)."""
    S = _source("repeat", x)
    shape = S._single().shape
    if axis is None:
        shape, axis = (math.prod(shape),), 0
    else:
        axis = _one_axis(axis, len(shape))
    n = shape[axis]
    counts = _ints(repeats)
    if len(counts) == 1:
        counts *= n
    if len(counts) != n:
        raise ValueError(f"repeats needs one count or {n}, got {len(counts)}")
    if any(c < 0 for c in counts):
        raise ValueError("repeats must be at least 0")
    maps = [None] * len(shape)
    maps[axis] = [j for j, c in enumerate(counts) for _ in range(c)]
    positions, out_shape = _moves(shape, maps)
    return S._view(positions, out_shape, _view_backward)


@ieee
def tile(x, reps) -> Result:
    """``x`` laid end to end ``reps`` times along each axis (``numpy.tile``; PyTorch's
    ``Tensor.repeat`` and ``torch.tile``): ``reps`` is an int or one count per axis, and the
    shorter of ``reps`` and ``x``'s shape is taken with leading 1s. The view moves values,
    bounds, and normal answer (``slice`` describes it)."""
    S = _source("tile", x)
    shape = S._single().shape
    counts = _ints(reps)
    if any(r < 0 for r in counts):
        raise ValueError("reps must be at least 0")
    ndim = max(len(counts), len(shape))
    counts = (1,) * (ndim - len(counts)) + counts
    full = (1,) * (ndim - len(shape)) + tuple(shape)
    strides = row_major_strides(full)
    # coordinate r * n + i along an axis of length n reads i: the axis split into (r, n), the first part of stride 0
    sizes = [v for r, n in zip(counts, full) for v in (r, n)]
    positions = strided_positions(sizes, [v for s in strides for v in (0, s)])
    return S._view(positions, tuple(r * n for r, n in zip(counts, full)), _view_backward)


def _sources(op: str, arrays) -> list:
    """A join's arrays and results as results, of one dtype (``proofs/views.md``: a caller converts first)."""
    sources = [_source(op, x) for x in arrays]
    if not sources:
        raise ValueError(f"{op} needs at least one array")
    dtypes = {s._single().dtype for s in sources}
    if len(dtypes) != 1:
        raise TypeError(f"{op} takes arrays of one dtype, got {', '.join(sorted(d.name for d in dtypes))}; convert them first")
    return sources


@ieee
def concat(arrays, axis=0) -> Result:
    """The arrays or earlier results ``arrays`` joined along ``axis`` in the order given (None:
    each flattened first). They must have one dtype (TypeError otherwise: a conversion rounds, so
    a caller converts first) and equal lengths along the other axes. The result is a join
    (``proofs/views.md``): each element is its source's, with its source's bounds and normal
    answer, and ``covers()`` judges by those bounds, element by element."""
    sources = _sources("concat", arrays)
    shapes = [s._single().shape for s in sources]
    if axis is None:
        shapes, axis = [(math.prod(s),) for s in shapes], 0
    else:
        ndim = len(shapes[0])
        if ndim == 0 or any(len(s) != ndim for s in shapes):
            raise ValueError(f"concat needs arrays of one number of dimensions, at least 1, got shapes {', '.join(map(str, shapes))}")
        axis = _one_axis(axis, ndim)
        if any(s[:axis] + s[axis + 1 :] != shapes[0][:axis] + shapes[0][axis + 1 :] for s in shapes):
            raise ValueError(f"concat needs equal lengths off axis {axis}, got shapes {', '.join(map(str, shapes))}")
    first = shapes[0]
    outer, inner = math.prod(first[:axis]), math.prod(first[axis + 1 :])
    out_shape = first[:axis] + (sum(s[axis] for s in shapes),) + first[axis + 1 :]
    widths = [s[axis] * inner for s in shapes]
    bases = [sum(math.prod(s) for s in shapes[:j]) for j in range(len(shapes))]
    if outer == 1:
        positions = range(sum(widths))
    else:
        positions = _pyarray("q")
        for o in range(outer):
            for base, w in zip(bases, widths):
                positions.extend(range(base + o * w, base + (o + 1) * w))
    return Result._joined("concat", sources, positions, out_shape)


@ieee
def stack(arrays, axis=0) -> Result:
    """The arrays or earlier results ``arrays``, of one shape and dtype, joined along a new axis
    at ``axis``: coordinate s along it reads ``arrays[s]``. A join, as ``concat`` describes."""
    sources = _sources("stack", arrays)
    shapes = {s._single().shape for s in sources}
    if len(shapes) != 1:
        raise ValueError(f"stack needs arrays of one shape, got {', '.join(map(str, shapes))}")
    (shape,) = shapes
    axis = _one_axis(axis, len(shape) + 1)
    size, inner, count = math.prod(shape), math.prod(shape[axis:]), len(sources)
    out_shape = shape[:axis] + (count,) + shape[axis:]
    positions = strided_positions((math.prod(shape[:axis]), count, inner), (inner, size, 1))
    return Result._joined("stack", sources, positions, out_shape)


def _odd(n: int) -> int:
    """``n`` rounded to odd at ``_ODD_BITS`` significant bits: the bits past them dropped, the last
    kept bit set where any dropped bit was. Its rounding to any precision of at most 53 bits, in
    every mode, is ``n``'s, so a model of roundings of ``n`` to those formats can hold it instead."""
    k = abs(n).bit_length() - _ODD_BITS
    if k <= 0:
        return n
    m = abs(n) >> k | (1 if abs(n) & ((1 << k) - 1) else 0)
    return (m << k) if n > 0 else -(m << k)


def _converted(value, out: Format, rounding, overflow, workers) -> Result:
    """``convert_float_format`` of the number ``value`` into the real format ``out``, as an
    element of shape (1,): ``multiply(1, value)`` in ``out`` (``proofs/convert_float_format.md``),
    whose compute format defaults as for an input in ``out``. An integer that no binary format of
    at most 64 bits holds is held as its rounding to odd, which every rounding the model makes
    takes to the same value, and its exact entry is the integer itself."""
    v = exact_scalar(value)
    wide = isinstance(v, int) and not storable([v])
    one = Array.from_values(out, (1,), [1])
    found = _multiply_result(_inputs("convert_float_format", one, _odd(v) if wide else v, dtype=out, rounding=rounding, overflow=overflow),
                             rounding, overflow, workers, op="convert_float_format")
    if not wide:
        return found

    def tolerance(compute, ulps, flush, standard, workers=None):
        return found._bounds_dict(compute, ulps, flush, standard, workers)

    def normal(compute, flush, workers=None):
        return found._normal_dict(compute, flush, workers)

    return Result(found.op, found.guarantee, found._rounded, {"output": ExactArray((1,), 1, [exact_entry(v)])}, tolerance, None, normal)


def _pad_value(value, out: Format, rounding, overflow, workers) -> Result:
    """The pad value as a one-element source of the join (``proofs/views.md``, The pad value): in
    an integer or bool output an exact constant the format holds; in a floating-point output
    ``convert_float_format`` of the number, and in a complex one of each part (a real number's
    imaginary part +0). The zero of the default is an exact constant +0."""
    if out.kind in ("int", "bool"):
        number = exact_scalar(value)
        if isinstance(number, FloatValue) and number.is_finite and number.to_fraction().denominator == 1:
            number = int(number.to_fraction())
        low, high = (0, 1) if out.kind == "bool" else (out.min_value, out.max_value)
        if not isinstance(number, int) or not low <= number <= high:
            raise ValueError(f"a pad value in {out.name} must be an integer it holds, got {value!r}")
        return _source("pad", Array.from_values(out, (1,), [bool(number) if out.kind == "bool" else number]))
    number = exact_scalar(value)
    parts = (number.real, number.imag) if isinstance(number, ComplexValue) else (number, FloatValue.zero())
    if all(isinstance(p, int) and p == 0 or isinstance(p, FloatValue) and p.is_zero and not p.negative for p in parts):
        return _source("pad", Array.zeros(out, (1,)))
    if out.kind != "complex":
        if isinstance(number, ComplexValue):
            raise TypeError(f"a complex pad value needs a complex output, got {out.name}")
        return _converted(number, out, rounding, overflow, workers)
    component = out.component
    inner = Result._joined("convert_float_format", [_converted(p, component, rounding, overflow, workers) for p in parts], range(2), (2,))

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"output": inner._bounds_of(compute, ulps, flush, standard, workers).paired(out, (1,))}

    def normal(compute, flush, workers=None):
        return {"output": as_parts_layout(inner.normal(compute, flush_to_zero=flush, workers=workers), out, (1,))}

    return Result("convert_float_format", inner.guarantee, {"output": as_parts_layout(inner._single(), out, (1,))}, {"output": inner.exact.paired((1,))},
                  tolerance, None, normal)


def _pad_map(mode: str, n: int, before: int, after: int) -> Sequence:
    """The source coordinate each coordinate of a padded axis reads (None: the pad value)."""
    coords = range(-before, n + after)
    if mode == "constant":
        return coords if before <= 0 and after <= 0 else [j if 0 <= j < n else None for j in coords]
    if n == 0:
        raise ValueError(f"cannot pad an axis of length 0 in mode {mode!r}")
    if mode == "replicate":
        return [min(max(j, 0), n - 1) for j in coords]
    if mode == "circular":
        return [j % n for j in coords]
    period = 2 * (n - 1)  # reflect: mirrored at each edge without repeating it
    return [0 if not period else (j % period if j % period < n else period - j % period) for j in coords]


@ieee
def pad(x, pad_width, mode: str = "constant", value=0, *, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """``x`` with ``pad_width[d] = (before, after)`` positions added at the ends of each axis d
    (one pair per axis, from the first; a negative width in ``"constant"`` mode cuts instead), as
    ``numpy.pad`` takes them (``torch.nn.functional.pad`` lists pairs from the last axis). The
    added positions read:

    - ``"constant"``: ``value``;
    - ``"reflect"``: the source mirrored at the edge without repeating it (past one reflection
      the mirroring continues, as NumPy's);
    - ``"replicate"``: the nearest edge element;
    - ``"circular"``: the source wrapped around.

    In a floating-point or complex output ``value`` is ``convert_float_format`` of the number
    (an int taken by its value, exactly; a complex output's parts each), with that operation's
    reference, bounds, and settings: ``rounding``, ``overflow``, and the result's
    ``tolerance(compute=..., flush_to_zero=...)``, whose compute format defaults as for an
    input in the output's format (float32 below float32). So by default the bounds hold the
    value rounded once and through float32, as every device measured converts it. In an
    integer or bool output ``value`` must be an integer the format holds (ValueError
    otherwise). The default 0 is an exact +0. Elsewhere the view moves ``x``'s values, bounds,
    and normal answer, and ``covers()`` judges by the bounds (``proofs/views.md``)."""
    S = _source("pad", x)
    array = S._single()
    shape = array.shape
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(_MODES)}, got {mode!r}")
    widths = [tuple(operator.index(w) for w in pair) for pair in pad_width]
    if len(widths) != len(shape) or any(len(w) != 2 for w in widths):
        raise ValueError(f"pad_width needs one (before, after) pair per axis ({len(shape)}), got {pad_width}")
    for d, (b, a) in enumerate(widths):
        if shape[d] + b + a < 0:
            raise ValueError(f"pad_width {widths[d]} cuts more than axis {d}'s {shape[d]} elements")
        if mode != "constant" and (b < 0 or a < 0):
            raise ValueError(f"mode {mode!r} takes widths of at least 0, got {widths[d]}")
    maps = [None if b == a == 0 else _pad_map(mode, n, b, a) for n, (b, a) in zip(shape, widths)]
    padded = any(m is not None and not isinstance(m, range) and None in m for m in maps)
    if not padded:
        positions, out_shape = _moves(shape, maps)
        return S._view(positions, out_shape, _view_backward)
    constant = _pad_value(value, array.dtype, rounding, overflow, workers)
    positions, out_shape = _moves(shape, maps, array.size)
    return Result._joined("pad", [S, constant], positions, out_shape)


def _triangle(op: str, x, k, keep) -> Result:
    """``x``'s elements at (i, j) of its last two axes where ``keep(j - i)``, and the exact
    constant 0 elsewhere (a join)."""
    S = _source(op, x)
    array = S._single()
    shape = array.shape
    if len(shape) < 2:
        raise ValueError(f"{op} needs at least 2 dimensions, got {len(shape)}")
    m, n = shape[-2:]
    pattern = [i * n + j if keep(j - i) else None for i in range(m) for j in range(n)]
    if None not in pattern:
        return S._view(range(array.size), shape, _view_backward)
    positions = _axis_positions((math.prod(shape[:-2]), m * n), 1, pattern, array.size)
    return Result._joined(op, [S, _source(op, Array.zeros(array.dtype, (1,)))], positions, shape)


@ieee
def tril(x, k: int = 0) -> Result:
    """``x`` with the elements above diagonal ``k`` of its last two axes set to 0: (i, j) keeps
    its element where j - i <= k (``numpy.tril``, ``torch.tril``'s ``diagonal``). The 0 is an
    exact constant of the format (+0, false, +0 in both parts); a NaN or infinity there is
    replaced, not multiplied. A join, as ``concat`` describes."""
    k = operator.index(k)
    return _triangle("tril", x, k, lambda d: d <= k)


@ieee
def triu(x, k: int = 0) -> Result:
    """``x`` with the elements below diagonal ``k`` of its last two axes set to 0: (i, j) keeps
    its element where j - i >= k. As ``tril`` describes."""
    k = operator.index(k)
    return _triangle("triu", x, k, lambda d: d >= k)


__all__ = ["broadcast_to", "concat", "diagonal", "flip", "gather", "index_select", "pad", "permute_dims", "repeat", "roll", "slice", "stack", "tile",
           "tril", "triu"]
