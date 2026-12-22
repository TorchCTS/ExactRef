"""The bitwise operations (categories ``bitwise.boolean`` and ``bitwise.count``).

``bitwise_and``, ``bitwise_or``, ``bitwise_xor``, and ``bitwise_invert`` act on the bits of integers in two's
complement, and ``population_count`` counts the 1 bits of an integer's encoding. Each result is an exact integer of the
operands' format (Lemma Bw: no result leaves it), so the tolerance is 0; on bools the three binary operations are the
logical ones and the inversion is ``logical_not``. An earlier integer result whose bounds differ gives the output
format's full range (``proofs/bitwise.md``). ``csrc/image.c`` computes every element (``ops/_image.py``).
"""

from __future__ import annotations

from .._array import Array
from .._fenv import ieee
from ..boundaries import OpSpec, register
from ..formats import Format, bool_, int64
from ..result import Result
from . import _image as im
from ._operands import Operand, exact_scalar, operand, promoted_format
from ._shapes import broadcast_shapes
from .comparison import SCALARS, _appended

for _key in ("bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_invert", "population_count"):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=("integer and bool inputs", "no backward: the result is an integer or bool")))


def _in_format(X: Operand, fmt: Format) -> Operand:
    """An integer or bool operand in the integer format ``fmt``, which holds every value of it: ``int_to_int``."""
    if X.array.dtype == fmt:
        return X
    from .conversion import int_to_int

    found = int_to_int(X, fmt)
    return Operand(found.rounded) if not X.uncertain else operand(found)


def _scalar(op: str, v, fmt: Format) -> Operand:
    """An integer or bool scalar in the operands' integer format, which must hold it (ValueError otherwise)."""
    n = int(v)
    if not fmt.min_value <= n <= fmt.max_value:
        raise ValueError(f"{op}: the scalar {n} is not a value of {fmt.name}")
    return Operand(Array.from_values(fmt, (), [n]))


def _operands(op: str, xs) -> tuple[list[Operand], Format]:
    """The operands in one format: bool where every operand is a bool (``bool`` scalars included), else the integer
    format PyTorch promotes the integer arrays to (those with dimensions; all of them where none has dimensions, or
    where only bool arrays have), with bool arrays as 0 and 1 and each scalar a value of it."""
    found = [None if isinstance(x, SCALARS) else operand(x) for x in xs]
    arrays = [X for X in found if X is not None]
    if not arrays:
        raise TypeError(f"{op} needs at least one array operand")
    values = {i: exact_scalar(x) for i, x in enumerate(xs) if found[i] is None}
    for X in arrays:
        if X.array.dtype.kind not in ("int", "bool"):
            raise TypeError(f"{op} takes integer and bool operands, got {X.array.dtype.name}")
    for i, v in values.items():
        if not isinstance(v, int):
            raise TypeError(f"{op} takes integer and bool scalars, got {xs[i]!r}")
    if all(X.array.dtype.kind == "bool" for X in arrays) and all(isinstance(xs[i], bool) for i in values):
        return [Operand(Array.from_values(bool_, (), [bool(values[i])])) if X is None else X for i, X in enumerate(found)], bool_
    lead = [X.array.dtype for X in arrays if X.array.ndim and X.array.dtype.kind == "int"]
    fmt = promoted_format(lead or [X.array.dtype for X in arrays if X.array.dtype.kind == "int"] or [int64])
    return [_scalar(op, values[i], fmt) if X is None else _in_format(X, fmt) for i, X in enumerate(found)], fmt


def _bitwise(op: str, code: int, logical: int, xs, workers) -> Result:
    found, fmt = _operands(op, xs)
    shape = broadcast_shapes(*(X.array.shape for X in found))
    if fmt.kind == "bool":
        return im.apply(op, logical, found, bool_, shape, base=bool_, workers=workers)
    return im.apply(op, code, found, fmt, shape, base=fmt, workers=workers)


_BITWISE_DOC = """
    Integers are read in two's complement with their sign extended without end. The operands
    broadcast (NumPy rules); each may be an array or an earlier result of an integer or bool
    format, or a Python int or bool. Integer operands of different formats are promoted, as
    in PyTorch, to one that holds both (arrays with dimensions decide; a bool array beside
    integers is 0 and 1), and a scalar must be a value of that format (ValueError
    otherwise). The result is an exact integer of that format, so the tolerance is 0; where
    every operand is a bool the operation is the logical one and returns a bool. An earlier
    integer result whose bounds differ gives the format's full range, which holds every
    output. The result has no backward (``proofs/bitwise.md``).
    """


@ieee
def bitwise_and(x, y, *, workers: int | None = None) -> Result:
    """Elementwise ``x & y``: each bit the and of the operands' bits."""
    return _bitwise("bitwise_and", im.BITAND, im.AND, (x, y), workers)


@ieee
def bitwise_or(x, y, *, workers: int | None = None) -> Result:
    """Elementwise ``x | y``: each bit the or of the operands' bits."""
    return _bitwise("bitwise_or", im.BITOR, im.OR, (x, y), workers)


@ieee
def bitwise_xor(x, y, *, workers: int | None = None) -> Result:
    """Elementwise ``x ^ y``: each bit the exclusive or of the operands' bits."""
    return _bitwise("bitwise_xor", im.BITXOR, im.XOR, (x, y), workers)


@ieee
def bitwise_invert(x, *, workers: int | None = None) -> Result:
    """Elementwise ``~x``: every bit of x's format flipped, ``-x - 1`` for a signed format and ``2**w - 1 - x`` for an
    unsigned one of w bits; ``logical_not`` for a bool."""
    return _bitwise("bitwise_invert", im.BITNOT, im.NOT, (x,), workers)


@ieee
def population_count(x, *, workers: int | None = None) -> Result:
    """Elementwise: the number of 1 bits among the w bits of x's two's-complement encoding, from 0 to w, in x's integer
    format (-1 in int8 gives 8; NumPy's ``bitwise_count`` and Python's ``int.bit_count`` count the bits of ``|x|``
    instead). ``x`` is an array or an earlier result of an integer format. The count is exact, so the tolerance is
    0; an earlier result whose bounds differ gives 0 to w. It has no backward (``proofs/bitwise.md``)."""
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind != "int":
        raise TypeError(f"population_count takes an integer operand, got {fmt.name}")
    return im.apply("population_count", im.POPCOUNT, [X], fmt, X.array.shape, base=fmt, workers=workers)


_appended((bitwise_and, bitwise_or, bitwise_xor, bitwise_invert), _BITWISE_DOC)

__all__ = ["bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_invert", "population_count"]
