"""The comparisons and classifications (categories ``comparison.order`` and ``comparison.classification``).

Each returns a bool decided by its operands' values with no arithmetic: the reference is the truth value at the
operands themselves, nothing is rounded, and with exact operands the tolerance is 0 (``proofs/comparison.md``). An
earlier result's element is a box, and the bounds hold the truth value at every value the box and its flags allow
(``foundations.md``, Lemma Im, A discrete output), so a bool result is "false", "true", or "either" (Bool results).
A Python scalar operand only selects: the default bounds hold its reading in the tensor's format, ``held`` names
another (``foundations.md``, A scalar parameter, (a)). ``csrc/image.c`` computes every element (``ops/_image.py``).
"""

from __future__ import annotations

import textwrap
from fractions import Fraction

from .._array import Array
from .._fenv import ieee
from ..boundaries import OpSpec, register
from ..formats import Format, bool_, float32, int64
from ..result import Result
from ..values import ComplexValue, FloatValue
from . import _image as im
from ._operands import Operand, exact_scalar, integer_promotion, operand, promoted_format, scalar_operand
from ._shapes import broadcast_shapes

_NO_BACKWARD = "no backward: the result is a bool"
for _key in ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "isunordered", "isnan", "isinf", "isfinite", "isposinf",
             "isneginf", "isnormal", "issubnormal", "isinteger"):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=(_NO_BACKWARD,)))

# the scalars an exact-value operation takes beside its array operands
SCALARS = (bool, int, float, complex, Fraction, FloatValue, ComplexValue)


def exact_operands(op: str, xs, *, selecting: bool = True, held=None) -> tuple[list[Operand], Format, tuple]:
    """Real operands of an exact-value operation (arrays, earlier results, and Python scalars) as ``Operand`` s, the
    working format, and the broadcast shape.

    The working format is the promoted format of the floating-point arrays with dimensions (of all arrays where none
    has dimensions), as PyTorch promotes them; beside integer or bool arrays only, that of the floating-point arrays of
    shape (), else float32 beside a floating-point scalar (``foundations.md``, Integers read in a floating-point
    format); else the promoted format of the integer arrays with dimensions (of all where none has dimensions), else
    the first array's (bool, or where no format holds them all), and every value is compared as an integer. An array
    of shape () beside one with dimensions is read as PyTorch converts it (``_image.zero_dim_operand``: where it is
    taken by its value, a scalar that only selects). A scalar beside a floating-point format only selects
    (``selecting``): ``_image.selecting_scalar``, its reading in that format (through ``held`` first). Without
    ``selecting`` a scalar is its exact value. An integer or bool scalar beside integer and bool arrays only is exact, with no gap."""
    found = [None if isinstance(x, SCALARS) else operand(x) for x in xs]
    arrays = [X for X in found if X is not None]
    if not arrays:
        raise TypeError(f"{op} needs at least one array operand")
    values = {i: exact_scalar(x) for i, x in enumerate(xs) if found[i] is None}
    if any(isinstance(v, ComplexValue) for v in values.values()) or any(X.array.dtype.kind == "complex" for X in arrays):
        raise TypeError(f"{op} takes no complex operands")
    lead = [X.array.dtype for X in arrays if X.array.ndim] or [X.array.dtype for X in arrays]
    floats = [f for f in lead if f.kind == "float"]
    if floats:
        base = promoted_format(floats)
    else:
        zero_dim = [X.array.dtype for X in arrays if X.array.dtype.kind == "float"]
        ints = [f for f in lead if f.kind == "int"]
        if zero_dim:
            base = integer_promotion(op, zero_dim)
        elif any(isinstance(v, FloatValue) for v in values.values()):
            base = float32
        else:
            try:
                base = promoted_format(ints) if ints else lead[0]
            except TypeError:  # int64 beside uint64: no format holds both, and their values compare exactly
                base = lead[0]
    dims = any(X.array.ndim for X in arrays)
    found_ops = []
    for i, X in enumerate(found):
        if X is None:
            v = values[i]
            if base.kind != "float":
                X = scalar_operand([v], "int", (), int64)
            elif selecting:
                X = im.selecting_scalar(v, base, held)
            else:
                X = scalar_operand([v], "float", (), base)
        elif dims and not X.array.ndim:
            X = im.zero_dim_operand(op, X, base, held, "selecting")
        found_ops.append(X)
    return found_ops, base, broadcast_shapes(*(X.array.shape for X in found_ops))


def _is_complex(x) -> bool:
    if isinstance(x, SCALARS):
        return isinstance(exact_scalar(x), ComplexValue)
    return operand(x).array.dtype.kind == "complex"


def parts(X: Operand) -> tuple[Operand, Operand]:
    """A complex operand's real and imaginary parts, each a real operand of its shape."""
    shape, n = X.array.shape, X.array.size
    P = X.as_real()
    return P.take(range(0, 2 * n, 2), shape), P.take(range(1, 2 * n, 2), shape)


def combine(op: str, code: int, first: Result, second: Result, shape: tuple, workers) -> Result:
    """Two bool results of ``shape`` (a complex operation's parts) joined by ``AND`` or ``OR``."""
    return im.apply(op, code, [operand(first), operand(second)], bool_, shape, base=bool_, workers=workers)


def _complex_compare(op: str, code: int, x, y, held, workers) -> Result:
    """``equal`` and ``not_equal`` with a complex operand: each part compared as a real comparison, joined by AND for
    ``equal`` and OR for ``not_equal``. A real array's imaginary part is an exact +0, and a scalar's parts each only
    select, read in the parts' format."""
    found = [None if isinstance(v, SCALARS) else operand(v) for v in (x, y)]
    for X in found:
        if X is not None and X.array.dtype.kind not in ("float", "complex"):
            raise TypeError(f"{op} compares a complex operand with floating-point and complex ones only, got {X.array.dtype.name}")
    lead = [X.array.dtype for X in found if X is not None and X.array.ndim] or [X.array.dtype for X in found if X is not None]
    base = promoted_format([f.component if f.kind == "complex" else f for f in lead])
    dims = any(X.array.ndim for X in found if X is not None)
    sides = []
    for v, X in zip((x, y), found):
        if X is None:
            s = exact_scalar(v)
            re, imag = (s.real, s.imag) if isinstance(s, ComplexValue) else (s, 0)
            sides.append((im.selecting_scalar(re, base, held), im.selecting_scalar(imag, base, held)))
            continue
        side = parts(X) if X.array.dtype.kind == "complex" else (X, Operand(Array.zeros(X.array.dtype, X.array.shape)))
        if dims and not X.array.ndim:
            # converted part by part into the promoted complex format, as PyTorch converts a 0-d tensor
            side = tuple(im.zero_dim_operand(op, P, base, held, "selecting") for P in side)
        sides.append(side)
    shape = broadcast_shapes(*(X.array.shape for X in found if X is not None))
    found_parts = [im.apply(op, code, [sides[0][k], sides[1][k]], bool_, shape, base=base, workers=workers) for k in (0, 1)]
    return combine(op, im.AND if code == im.EQ else im.OR, found_parts[0], found_parts[1], shape, workers)


def _compare(op: str, code: int, x, y, held, workers) -> Result:
    if _is_complex(x) or _is_complex(y):
        if code not in (im.EQ, im.NE):
            raise TypeError(f"{op} takes no complex operands")
        return _complex_compare(op, code, x, y, held, workers)
    found, base, shape = exact_operands(op, (x, y), held=held)
    return im.apply(op, code, found, bool_, shape, base=base, workers=workers)


_COMPARE_DOC = """
    Both operands broadcast (NumPy rules); either may be an array, an earlier result, or a
    Python scalar. Values are compared as real numbers extended by the infinities: +0 and -0
    are equal, and a NaN operand makes every comparison false but ``not_equal``, which is
    true. Integers are compared as integers, and an integer beside a floating-point operand
    as its exact value, with the radius of its conversion to that format in the bounds
    (``proofs/foundations.md``, Integers read in a floating-point format). With exact
    operands the tolerance is 0. A Python scalar beside a floating-point tensor only
    selects: the reference compares with the scalar as given, and the bounds also hold the
    comparison with its reading in the tensor's format (float32 beside integers), so an
    element between the two may be either; ``held`` (a format or a sequence of formats)
    reads it through those first, as a kernel that converts a scalar to a 16-bit format
    through float32 does (``held=("float32", "bfloat16")``). An integer scalar beside an
    integer tensor is exact. An array of shape () beside one with dimensions is converted as
    PyTorch converts it: one of another integer format with wrap into the tensor's, and one
    of a floating-point format the tensor's does not hold only selects, as a Python scalar
    does (an earlier result there: its box joined with its ends' readings). An earlier
    result is read as its box: the bounds hold the
    truth value at every value the box and its flags allow. The result is a bool and has no
    backward (``proofs/comparison.md``).
    """


@ieee
def equal(x, y, *, held=None, workers: int | None = None) -> Result:
    """Elementwise ``x == y``, a bool; complex operands are equal where both parts are."""
    return _compare("equal", im.EQ, x, y, held, workers)


@ieee
def not_equal(x, y, *, held=None, workers: int | None = None) -> Result:
    """Elementwise ``x != y``, a bool; complex operands differ where either part does."""
    return _compare("not_equal", im.NE, x, y, held, workers)


@ieee
def less(x, y, *, held=None, workers: int | None = None) -> Result:
    """Elementwise ``x < y``, a bool."""
    return _compare("less", im.LT, x, y, held, workers)


@ieee
def less_equal(x, y, *, held=None, workers: int | None = None) -> Result:
    """Elementwise ``x <= y``, a bool."""
    return _compare("less_equal", im.LE, x, y, held, workers)


@ieee
def greater(x, y, *, held=None, workers: int | None = None) -> Result:
    """Elementwise ``x > y``, a bool."""
    return _compare("greater", im.GT, x, y, held, workers)


@ieee
def greater_equal(x, y, *, held=None, workers: int | None = None) -> Result:
    """Elementwise ``x >= y``, a bool."""
    return _compare("greater_equal", im.GE, x, y, held, workers)


@ieee
def isunordered(x, y, *, held=None, workers: int | None = None) -> Result:
    """Elementwise: whether ``x`` or ``y`` is NaN, a bool."""
    return _compare("isunordered", im.UNORDERED, x, y, held, workers)


def _classify(op: str, code: int, x, workers) -> Result:
    X = operand(x)
    fmt, shape = X.array.dtype, X.array.shape
    if fmt.kind == "complex":
        if code not in (im.ISNAN, im.ISINF, im.ISFINITE):
            raise TypeError(f"{op} takes no complex operands")
        re, imag = (im.apply(op, code, [P], bool_, shape, base=fmt.component, workers=workers) for P in parts(X))
        return combine(op, im.AND if code == im.ISFINITE else im.OR, re, imag, shape, workers)
    return im.apply(op, code, [X], bool_, shape, base=fmt, workers=workers)


_CLASSIFY_DOC = """
    ``x`` is an array or an earlier result, of a floating-point, integer, or bool format;
    an integer or bool is finite, an integer and its own integral value. The property is
    read from the value with no arithmetic, so with exact inputs the tolerance is 0. An
    earlier result is read as its box and flags: the bounds hold the property at every
    value they allow, and may say "either" where every value of the format in the box has
    the property, or none has. With ``flush_to_zero`` a value below the read threshold may
    also be read as a zero. The result is a bool and has no backward
    (``proofs/comparison.md``).
    """


@ieee
def isnan(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether ``x`` is NaN, a bool; a complex ``x`` where either part is."""
    return _classify("isnan", im.ISNAN, x, workers)


@ieee
def isinf(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether ``x`` is an infinity, a bool; a complex ``x`` where either part is."""
    return _classify("isinf", im.ISINF, x, workers)


@ieee
def isfinite(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether ``x`` is neither an infinity nor NaN, a bool; a complex ``x`` where both parts are."""
    return _classify("isfinite", im.ISFINITE, x, workers)


@ieee
def isposinf(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether ``x`` is +inf, a bool."""
    return _classify("isposinf", im.ISPOSINF, x, workers)


@ieee
def isneginf(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether ``x`` is -inf, a bool."""
    return _classify("isneginf", im.ISNEGINF, x, workers)


@ieee
def isnormal(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether ``x`` is finite with ``|x| >= 2**emin`` (its format's smallest normal number), a
    bool; an integer or bool where it is not 0."""
    return _classify("isnormal", im.ISNORMAL, x, workers)


@ieee
def issubnormal(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether ``0 < |x| < 2**emin`` (its format's smallest normal number), a bool; false for an
    integer or bool."""
    return _classify("issubnormal", im.ISSUBNORMAL, x, workers)


@ieee
def isinteger(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether ``x`` is finite and equal to ``trunc(x)``, a bool; true for an integer or bool."""
    return _classify("isinteger", im.ISINTEGER, x, workers)


def _appended(functions, text: str) -> None:
    """Each function's docstring with the shared ``text`` after it (Python 3.13 and newer dedent a compiled
    docstring: the text takes its indentation)."""
    for function in functions:
        indent = "    " if any(line.startswith("    ") for line in function.__doc__.splitlines()[1:]) else ""
        function.__doc__ = function.__doc__.rstrip() + "\n\n" + textwrap.indent(textwrap.dedent(text).strip(), indent) + "\n"


_appended((equal, not_equal, less, less_equal, greater, greater_equal, isunordered), _COMPARE_DOC)
_appended((isnan, isinf, isfinite, isposinf, isneginf, isnormal, issubnormal, isinteger), _CLASSIFY_DOC)

__all__ = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "isunordered", "isnan", "isinf", "isfinite", "isposinf",
           "isneginf", "isnormal", "issubnormal", "isinteger"]
