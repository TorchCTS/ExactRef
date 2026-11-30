"""``divide`` and ``reciprocal`` (category ``arithmetic.basic``).

Each element is the exact fraction x / y rounded once, decided by integers. A real quotient's
tolerance is the exact worst case over the two values an implementation of the model can give (the
quotient rounded to the compute format or not), or the range of the quotient where an operand is an
earlier result; a complex quotient's bounds Smith's method (``proofs/divide.md``). ``reciprocal``
is ``divide(1, x)``.
"""

from __future__ import annotations

import functools
import math

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..convert import asarray
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, Uses, register
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, _part_format, float32, float64, get_format, uint8
from ..result import IMAG, MINUS_INF, PLUS_INF, Bounds, Result
from ._operands import Operand, grad_operand, operand
from ._product_core import _folds, combined
from ._rounding import bound_precision, compute_format, encode_options, output_format
from .any_of import _widest
from .elementwise import _SCALARS, _inputs, _sources, multiply
from .reduction import sum as _sum

_LIMITATIONS = (
    "array operands must be of one kind (integer or bool, floating-point, or complex); other mixes are converted by the consumer",
)

register(
    OpSpec(
        "divide",
        boundaries={"quotient": Boundary("round", "x / y: one quotient per element; for complex values, each step of Smith's method")},
        guarantee="correctly_rounded",
        limitations=_LIMITATIONS,
    )
)
register(
    OpSpec(
        "divide.backward",
        boundaries={
            "grad_x": {
                "quotient": Uses("divide", "grad / conj(y), per copy"),
                "copies": Uses("sum", "the sum over x's broadcast copies"),
            },
            "grad_y": {
                "ratio": Uses("divide", "(x / y) / y: two quotients per copy"),
                "product": Uses("multiply", "-grad * conj(ratio), per copy"),
                "copies": Uses("sum", "the sum over y's broadcast copies"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)
register(
    OpSpec(
        "reciprocal",
        boundaries={"quotient": Uses("divide", "1 / x: one quotient per element")},
        guarantee="correctly_rounded",
        limitations=_LIMITATIONS,
    )
)
register(
    OpSpec(
        "reciprocal.backward",
        boundaries={
            "grad_x": {
                "reciprocal": Uses("reciprocal", "r = 1 / x"),
                "product": Uses("multiply", "-grad * conj(r * r): two products per element"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)

_TILE = 1 << 16  # elements per call into the C, each on a worker


def _data(array: Array) -> tuple:
    """An array's bytes, its parts' layout and whether they are big-endian, as the C reads them."""
    return bytes(array.buffer), _part_format(array.dtype)._layout, array.byteorder == "big"


def _counted(x):
    """A bool array as the integers 0 and 1, which divide as PyTorch divides bools; anything else as given."""
    if isinstance(x, _SCALARS):
        return x
    X = operand(x)
    return Operand(asarray(X.array, uint8)) if X.array.dtype.kind == "bool" else X


def _quotient(op: str, x, y, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow=None, workers=None, backward=None) -> Result:
    sources = (_counted(x), _counted(y))
    (X, Y), fmt, _, shape = _inputs(op, *sources)
    # the formats the operands were held in before a promotion: with a flush each is read by its own threshold
    own = [None if isinstance(s, _SCALARS) else _part_format(operand(s).held or operand(s).array.dtype)._layout for s in sources]
    # integer operands give float32 unless dtype says otherwise, as PyTorch gives; the model converts them to it first
    integer = fmt.kind == "int"
    out = get_format(dtype) if dtype is not None else (float32 if integer else fmt)
    if out.kind != ("complex" if fmt.kind == "complex" else "float"):
        raise TypeError(f"{op}'s output dtype must be a {'complex' if fmt.kind == 'complex' else 'floating-point'} format, got {out.name}")
    # a complex value is two parts, each rounded to the output's component
    parts = out.components
    part = _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    count = math.prod(shape)
    xd, yd = _data(X.array), _data(Y.array)
    found = _native.run([functools.partial(_native.quotient_reference, *xd, *yd, part._layout, *codes, parts, i0, i1) for i0, i1 in _native.tiles(count, _TILE)],
                        workers)
    encodings, flags, midpoints = _native.joined(found, 3)
    rounded = Array(out, shape, encodings)
    held = float32 if integer else None
    base = float32 if integer else fmt

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, base)
        # an exact operand has no radius: the kernel reads it by its own format's threshold (own), which keeps its
        # readings exact; an earlier result's radius covers its flushed read
        radii = [operand.radius(compute, ulps, flush, standard, workers) if operand.uncertain else None for operand in (X, Y)]
        marks = [operand.marks(compute, ulps, flush, standard, workers) if operand.uncertain else None for operand in (X, Y)]
        packed = []
        for radius in radii:
            packed += [None, False] if radius is None else [bytes(radius.buffer), radius.byteorder == "big"]
        packed += [None if m is None else bytes(m) for m in marks]
        w = bound_precision(C, part)
        calls = [functools.partial(_native.quotient_bounds, *xd, *yd, *packed, C._layout, None if held is None else held._layout, flush, part._layout,
                                   float64._layout, *codes, encodings, w, parts, i0, i1, *own) for i0, i1 in _native.tiles(count, _TILE)]
        found = _native.run(calls, workers)
        tols, lows, highs, set_flags = _native.joined(found, 4)
        if parts == 2:
            n = (2 * count,)
            return {"output": Bounds(Array(float64, n, tols), Array(part, n, lows), Array(part, n, highs), Array(uint8, n, set_flags)).paired(out, shape)}
        return {"output": Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, base)
        xn, yn = (_data(operand.normal(compute, flush, workers)) for operand in (X, Y))
        calls = [functools.partial(_native.quotient_normal, *xn, *yn, C._layout, None if held is None else held._layout, flush, part._layout, *codes,
                                   parts, i0, i1) for i0, i1 in _native.tiles(count, _TILE)]
        return {"output": Array(out, shape, b"".join(_native.run(calls, workers)))}

    return Result(op, "correctly_rounded", {"output": rounded}, {"output": ExactArray._from_storage(shape, parts, flags, midpoints)}, tolerance,
                  backward, normal)


_FLIPPED_SIGN = bytes(b ^ 0x80 for b in range(256))
_INFINITIES = (PLUS_INF | MINUS_INF) | (PLUS_INF | MINUS_INF) << IMAG
_NEGATED_FLAGS = bytes(f & ~_INFINITIES | (f >> 1 & (PLUS_INF | PLUS_INF << IMAG)) | (f << 1 & (MINUS_INF | MINUS_INF << IMAG)) for f in range(256))


def _negated_array(array: Array) -> Array:
    """``-array``: every part's sign bit flipped."""
    array = take_elements(array, range(array.size), array.shape)  # little-endian
    size = _part_format(array.dtype).itemsize
    data = bytearray(array.buffer)
    data[size - 1 :: size] = bytes(data[size - 1 :: size]).translate(_FLIPPED_SIGN)
    return Array(array.dtype, array.shape, bytes(data))


def _negated(X: Operand) -> Operand:
    """``-X``; an earlier result's range is mirrored and its infinities' signs swapped, and its tolerance does not change."""

    def bounds(found):
        flags = Array(uint8, found.flags.shape, bytes(found.flags.buffer).translate(_NEGATED_FLAGS))
        return Bounds(found.tolerance, _negated_array(found.high), _negated_array(found.low), flags)

    return X._mapped(_negated_array, bounds)


_GRAD_X, _GRAD_Y, _RECIPROCAL = range(3)  # the gradient's term, as the C numbers them


def _gradient(op: str, which: int, G: Operand, X: Operand | None, Y: Operand, target: Array, shape: tuple, fmt: Format, dtype, rounding, overflow,
              workers) -> Result:
    """One gradient of a quotient for ``target``, an operand of the forward: each element the
    exact sum over its broadcast copies of the term ``which`` names (``g / conj(y)``,
    ``-g conj((x / y) / y)`` or, for reciprocal, ``-g conj(r r)`` with ``r = 1 / y``), rounded
    once. Its bounds are those of PyTorch's formula computed step by step: divisions and
    products of this library, each on the result of the step before, then the sum over the
    copies (``proofs/divide.md``, The backward)."""
    copies = [[position for position, _ in group] for group in _folds(shape, target.shape)]
    width = len(copies[0]) if copies else 0
    gather = [p for group in copies for p in group]
    # one copy of an operand with the output's number of dimensions is a single term; anything else PyTorch sums
    elementwise = width == 1 and len(target.shape) == len(shape)
    out = output_format(dtype, target.dtype)
    parts, part = out.components, _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    wide = target.shape + (width,)
    g, y = (_data(take_elements(A.array, gather, wide)) for A in (G, Y))
    x = None if X is None else bytes(take_elements(X.array, gather, wide).buffer)
    tile = max(1, _TILE // max(width, 1))
    calls = [functools.partial(_native.quotient_backward_reference, which, parts, *g, x, *y, width, not elementwise, part._layout, *codes, i0,
                               min(target.size, i0 + tile)) for i0 in range(0, target.size, tile)]
    found = _native.run(calls, workers)
    encodings, flags, midpoints = _native.joined(found, 3)
    rounded = Array(out, target.shape, encodings)
    steps = []

    def model() -> Result:
        """PyTorch's formula, step by step; built when a tolerance or the normal answer is first asked for."""
        if steps:
            return steps[0]
        last = dict(dtype=out, rounding=rounding, overflow=overflow) if elementwise else {}
        size = math.prod(shape)

        def conj(r):
            return operand(r).take(range(size), shape, conjugate=True) if fmt.kind == "complex" else r

        if which == _GRAD_X:
            terms = _quotient("divide", G, conj(Y), workers=workers, **last)
        elif which == _GRAD_Y:
            ratio = _quotient("divide", _quotient("divide", X, Y, workers=workers), Y, workers=workers)
            terms = multiply(_negated(G), conj(ratio), workers=workers, **last)
        else:
            r = _quotient("reciprocal", 1, Y, workers=workers)
            terms = multiply(_negated(G), conj(multiply(r, r, workers=workers)), workers=workers, **last)
        if elementwise:
            steps.append(terms.reshape(target.shape))
        else:
            steps.append(_sum(terms._view(gather, wide, None), axis=-1, dtype=out, rounding=rounding, overflow=overflow, workers=workers))
        return steps[0]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        # the model's range, measured from this gradient's own reference (Lemma 3)
        return {"g": _widest(rounded, [model()._bounds_of(compute, ulps, flush, standard, workers)])}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"g": model().normal(compute, flush_to_zero=flush, workers=workers)}

    return Result(op, "correctly_rounded", {"g": rounded}, {"g": ExactArray._from_storage(target.shape, parts, flags, midpoints)}, tolerance, None,
                  normal)


@ieee
def _divide_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                     workers: int | None = None) -> Result:
    """Gradients of ``divide(x, y)`` for the output gradient ``grad``.

    ``grad_x = grad / conj(y)`` and ``grad_y = -grad * conj(x / y**2)``, each summed over the
    copies that broadcasting made of its operand, in that operand's shape and dtype: every
    element is one exact sum of fractions, rounded once. A scalar operand gets no gradient,
    and integer operands have none. ``tolerance()`` bounds PyTorch's formulas computed step
    by step in the compute format, ``grad / conj(y)`` and ``-grad * conj((x / y) / y)``, then
    the sum over the copies. Where ``y`` is zero the derivative does not exist, and the values
    are those of these formulas by IEEE rules on exact values, as PyTorch gives: for real
    operands ``grad_x`` is an infinity or NaN, and ``grad_y`` an infinity of the sign of
    ``-grad * x``, or NaN where ``x`` or ``grad`` is zero. An element with one copy, of an
    operand with the output's number of dimensions, is a single term, so an exact zero takes
    that term's IEEE sign. Any other element is a sum, as in PyTorch: its exact zero is +0
    (-0 when rounding toward -inf). ``grad`` must have the output's shape.
    """
    (X, Y), fmt, _, shape = _inputs("divide", _counted(x), _counted(y))
    G = grad_operand("divide", grad, shape, fmt)
    gradients = {}
    for name, original, which in (("grad_x", x, _GRAD_X), ("grad_y", y, _GRAD_Y)):
        if isinstance(original, _SCALARS):
            continue
        gradients[name] = _gradient("divide.backward", which, G, X if which == _GRAD_Y else None, Y, operand(original).array, shape, fmt, dtype,
                                    rounding, overflow, workers)
    return combined("divide.backward", gradients)


@ieee
def _reciprocal_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                         workers: int | None = None) -> Result:
    """The gradient of ``reciprocal(x)`` for the output gradient ``grad``.

    ``grad_x = -grad / conj(x)**2``, in ``x``'s shape and dtype: each element one exact
    fraction, rounded once. ``tolerance()`` bounds PyTorch's formula computed step by step in
    the compute format, ``-grad * conj(r * r)`` with ``r = 1 / x``. Where ``x`` is zero the
    value is that formula's by IEEE rules on exact values: an infinity of the sign of
    ``-grad``, or NaN where ``grad`` is zero. ``grad`` must have ``x``'s shape.
    """
    (_, X), fmt, _, shape = _inputs("reciprocal", 1, _counted(x))
    G = grad_operand("reciprocal", grad, shape, fmt)
    return combined("reciprocal.backward", {"grad_x": _gradient("reciprocal.backward", _RECIPROCAL, G, None, X, X.array, shape, fmt, dtype, rounding,
                                                               overflow, workers)})


@ieee
def divide(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
           workers: int | None = None) -> Result:
    """``x / y`` elementwise, with broadcasting (NumPy rules): the exact quotient rounded once.

    Each output element is the exact quotient rounded once to ``dtype`` (default: the
    operands' promoted format, as in ``multiply``, whose rules for scalars and for operands
    of shape () apply). Integer and bool operands give float32 unless ``dtype`` names another
    floating-point format, as PyTorch gives; the reference is the quotient of the integers
    themselves, and the tolerance covers an implementation that converts each to float32
    first.

    Special values follow IEEE 754 on the exact values: a nonzero value divided by a zero is
    an infinity, ``0 / 0`` and ``inf / inf`` are NaN, and a zero quotient has the product of
    the operands' signs. A complex quotient with a non-finite part or a zero divisor follows
    PyTorch's division (Smith's formulas by IEEE rules on exact values): ``(1 + 1j) / 0`` is
    ``inf + infj``. Where a part of a zero divisor is -0, ``may_be()`` also allows the
    infinity of the other sign, which some builds of PyTorch return.

    ``tolerance()`` bounds an implementation that rounds the quotient once in the compute
    format and then to the output: with exact operands it is the exact worst case, and 0
    where the compute format is the output format, except at a subnormal quotient exactly
    halfway between two values, which may round either way. A complex quotient's tolerance bounds
    Smith's method, with or without fused multiply-adds; it is large where one part of the
    quotient nearly cancels, where a correct implementation of that method can be that far
    off. ``x`` and ``y`` may also be earlier results, as ``Result`` describes. Proof:
    ``proofs/divide.md``.
    """
    x, y = _sources(x, y)

    def backward(grad, **options):
        return _divide_backward(x, y, grad, **options)

    return _quotient("divide", x, y, dtype, rounding, overflow, workers, backward)


@ieee
def reciprocal(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               workers: int | None = None) -> Result:
    """``1 / x`` elementwise: ``divide(1, x)``, the exact reciprocal rounded once, with divide's
    special values, tolerance and normal answer (``proofs/reciprocal.md``)."""
    (x,) = _sources(x)

    def backward(grad, **options):
        return _reciprocal_backward(x, grad, **options)

    return _quotient("reciprocal", 1, x, dtype, rounding, overflow, workers, backward)


divide.backward = _divide_backward
reciprocal.backward = _reciprocal_backward

__all__ = ["divide", "reciprocal"]
