"""Shapes and indices shared by operation implementations (internal)."""

from __future__ import annotations

import math
import operator
from collections.abc import Iterator, Sequence

from .. import _native
from .._array import row_major_strides


def broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    ndim = max((len(s) for s in shapes), default=0)
    padded = [(1,) * (ndim - len(s)) + tuple(s) for s in shapes]
    out = []
    for axis in range(ndim):
        sizes = {s[axis] for s in padded} - {1}
        if len(sizes) > 1:
            raise ValueError(f"shapes {', '.join(map(str, shapes))} cannot be broadcast together")
        out.append(sizes.pop() if sizes else 1)
    return tuple(out)


def broadcast_index(index: tuple[int, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    """Map an index of a broadcast shape back to an operand of ``shape``."""
    trimmed = index[len(index) - len(shape) :] if shape else ()
    return tuple(0 if n == 1 else i for i, n in zip(trimmed, shape))


def strided_positions(sizes: Sequence[int], strides: Sequence[int], start: int = 0) -> Sequence[int]:
    """``start + sum(i[a] * strides[a])`` for each index ``i`` of ``sizes``, row-major: a
    ``range`` where the positions are one (``range(size)`` for every position in order), else an
    ``array("q")``."""
    if 0 in sizes:
        return range(0)
    # from the last axis outward, the positions so far are a range while each axis continues its even step
    unit = range(start, start + 1)
    for n, s in zip(reversed(sizes), reversed(strides)):
        if n == 1:
            continue
        if s != 0 and (len(unit) == 1 or s == unit.step * len(unit)):
            step = s if len(unit) == 1 else unit.step
            unit = range(unit.start, unit.start + step * len(unit) * n, step)
            continue
        return _native.strided_positions(sizes, strides, start)
    return unit


def broadcast_positions(shape: tuple[int, ...], operand_shape: tuple[int, ...]) -> Sequence[int]:
    """For each element of ``shape`` (row-major), the position of the element of an operand of
    ``operand_shape`` that broadcasting places there."""
    pad = len(shape) - len(operand_shape)
    strides = row_major_strides(operand_shape)
    return strided_positions(shape, (0,) * pad + tuple(0 if m == 1 else s for m, s in zip(operand_shape, strides)))


def broadcast_copies(shape: tuple[int, ...], operand_shape: tuple[int, ...]) -> tuple[Sequence[int], int]:
    """``(gather, width)``: the positions in ``shape`` of each element's broadcast copies, the
    elements of an operand of ``operand_shape`` in row-major order and each one's ``width``
    copies in increasing position (width 0 for an operand with no elements)."""
    full = (1,) * (len(shape) - len(operand_shape)) + tuple(operand_shape)
    kept = [a for a, m in enumerate(full) if m != 1]
    folded = [a for a, m in enumerate(full) if m == 1]
    width = math.prod(shape[a] for a in folded) if math.prod(operand_shape) else 0
    strides = row_major_strides(shape)
    order = kept + folded
    return strided_positions([shape[a] for a in order], [strides[a] for a in order]), width


def unravel(flat: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    """The row-major index of position ``flat`` in ``shape``."""
    index = []
    for n in reversed(shape):
        flat, i = divmod(flat, n)
        index.append(i)
    return tuple(reversed(index))


def iter_indices(shape: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    if not shape:
        yield ()
        return
    if 0 in shape:
        return
    index = [0] * len(shape)
    while True:
        yield tuple(index)
        for axis in range(len(shape) - 1, -1, -1):
            index[axis] += 1
            if index[axis] < shape[axis]:
                break
            index[axis] = 0
        else:
            return


class Grid:
    """Row-major offsets of an array's elements."""

    __slots__ = ("shape", "strides")

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape
        self.strides = row_major_strides(shape)

    def offset(self, index: tuple[int, ...]) -> int:
        return sum(i * s for i, s in zip(index, self.strides))


def wrap_axes(axes: Sequence, dims: int, ndim: int, given) -> list[int]:
    """Each of ``axes`` wrapped into ``range(dims)``, in the given order, after checking that it
    lies in that range and that none repeats (``ndim`` and ``given`` as the errors name them)."""
    out = []
    for a in axes:
        a = operator.index(a)
        if not -dims <= a < dims:
            raise ValueError(f"axis {a} is out of range for {ndim} dimensions")
        out.append(a % dims)
    if len(set(out)) != len(out):
        raise ValueError(f"axis {given} repeats a dimension")
    return out
