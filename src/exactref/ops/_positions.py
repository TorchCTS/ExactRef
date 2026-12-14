"""Positions of a kernel's elements in an output and the moves between them, as int64 arrays (``array("q")``) handled
natively: no list of every position."""

from __future__ import annotations

from array import array

from .. import _native
from .._array import Array
from ..formats import bool_

_COVERED = bytes(1 if b == 1 else 0 for b in range(256))  # a step's status: 1 covered, 2 judged by the bounds, else outside
_JUDGED = bytes(255 if b == 2 else 0 for b in range(256))  # the bytes the bounds judge


def inverse(positions) -> array:
    """The slot of each position, for a permutation."""
    return _native.inverse_positions(positions)


def placed(data: bytes, size: int, positions, parts: int) -> bytes:
    """``data``'s elements (``parts`` parts of ``size`` bytes each, in the kernel's order) moved to their ``positions``."""
    return _native.take_records(data, size * parts, inverse(positions))


def judged(status: bytes, flags: bytes | None, back, complex_output: bool, shape: tuple) -> Array:
    """Per element of the output (its row-major order), covered: the check's status (in the kernel's order; ``back``
    the slot of each output element, or None where the orders agree), or where it is 2 the forward bound's judgment
    (``flags``, in the output's order, two bytes per complex element). One native merge: the covered bytes where the
    status is not 2, the flags' bytes where it is."""
    width = 2 if complex_output else 1
    st = status if back is None else _native.take_records(status, 1, back)
    if width == 2:
        st = _native.take_records(st, 1, _native.strided_positions((len(st), 2), (1, 0)))
    base = st.translate(_COVERED)
    if flags is None or 2 not in st:
        return Array(bool_, shape + ((2,) if complex_output else ()), base)
    mask = int.from_bytes(st.translate(_JUDGED), "little")
    found = (int.from_bytes(base, "little") & ~mask) | (int.from_bytes(flags, "little") & mask)
    return Array(bool_, shape + ((2,) if complex_output else ()), found.to_bytes(len(st), "little"))


def transposed(count: int, rows: int, cols: int) -> array:
    """Per slot (m, i, j) of the transposes (count, cols, rows), the position of element (m, j, i) of a (count, rows,
    cols) array."""
    return _native.strided_positions((count, cols, rows), (rows * cols, 1, cols))


def triangle(count: int, n: int, lower: bool, offset: int) -> array:
    """Per slot (m, i, j) of (count, n, n), its own position where it lies in the kept triangle (j <= i + offset with
    ``lower``, else j >= i + offset), else ``count * n * n``: a zero placed after the array."""
    nn = n * n
    found = array("q", [count * nn]) * (count * nn)
    for m in range(count):
        for i in range(n):
            j0, j1 = (0, min(n, i + offset + 1)) if lower else (max(0, i + offset), n)
            if j1 > j0:
                start = m * nn + i * n + j0
                found[start : start + j1 - j0] = _native.strided_positions((j1 - j0,), (1,), start)
    return found
