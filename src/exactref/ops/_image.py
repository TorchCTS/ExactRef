"""The exact-value operations' machinery (internal; ``proofs/foundations.md``, Exact-value operations).

An exact-value operation returns for each element a value that needs no rounding (a float its output format holds, an
integer, or a bool), or, for ``remainder``, one exact value rounded once. ``csrc/image.c`` computes it per function
code, and with earlier results as operands the image of their boxes (Lemma Im): each stored operand lies in the finite
range of the earlier result's bounds or is a non-finite value its flags allow, and the output's bounds are the least
and greatest values the function takes there (an unattained one-sided limit at a jump moved to the next value of the
format inside), with the zero readings of a flush (rules (a) to (c)), measured from the reference by Lemma 3. With
exact operands the tolerance is 0. This module is the one caller of those routines.

The operations (steps 3 to 7 of the batch) call:

- ``apply(op, code, operands, out, shape, base=...)``: an elementwise code (``FLOOR``, ``MAXIMUM``, ``WHERE``, ...)
  over one to three ``Operand`` s, each of ``shape`` or of one element, ``None`` for an absent bound of ``CLIP``.
  ``base`` is the operands' working format: integer or bool operands are read in it when it is a floating-point
  format (``foundations.md``, Integers read in a floating-point format), and its default compute format sets the
  flush thresholds. ``out`` is a float, integer, or bool format; a bool output's bounds are bool arrays (Bool
  results). Returns a ``Result`` with ``rounded``, ``exact``, the bounds, ``normal()`` (the code at the operands'
  normal values), and ``backward`` as given.
- ``gradient(op, code, which, operands, grad, target_shape, shape, base=..., out=...)``: the gradient of operand
  ``which`` of an elementwise code: a mask times ``grad`` (``IM_MASK_*``: +0 or ``grad`` selected, ``grad / 2``, or
  ``grad`` times 1, -1, or 0), with PyTorch's values at the kinks, ties, and NaN operands and the hull over the
  boxes (Gradients of exact-value operations); for the remainders' y (``is_quotient_gradient``) instead ``-grad k``, k
  the exact integer quotient, rounded once, with the model ``fl(-grad fl*(k))`` (``remainder.md``, Backward); summed
  over the copies broadcasting made when ``target_shape`` is not ``shape``: the exact sum of the exact per-copy values
  rounded once, with ``sum``'s model on the per-copy results, joined with it.
- ``reduced(op, code, x, positions, width, shape, out=...)``: ``MAX``, ``MIN``, ``ALL``, ``ANY``, ``COUNT`` over the
  sets of elements ``positions`` names (``width`` per output, -1 for none: a window's padding), or with
  ``scan=True`` their running values along each row of ``width`` positions.
- ``receivers(code, rule, x, positions, width)``: which elements receive a reduction's gradient, in the reference
  and over the boxes (``RULE_SPLIT``, ``RULE_FIRST``, ``RULE_POOL``); ``receiver_pairs`` gives them as (output,
  element) pairs, for a scan too (the latest element attaining the running value), and ``pair_groups`` groups the
  pairs by element, for the backwards of ``extrema.py`` and ``pooling.py``.
- ``windows(planes, plane, outs, widths, coords, strides)``: the positions of a pool's windows, as ``reduced`` takes
  them.
- ``selecting_scalar(s, fmt, held=None)`` and ``result_scalar(s, fmt, held=None)``: a Python scalar parameter as an
  ``Operand`` (``foundations.md``, A scalar parameter): one that only selects has the box between s and its reading
  s' = fl_F(s) (or fl through ``held``), so the image over it holds both readings and the normal answer uses s'; one
  that may be the result also holds ``convert_float_format``'s bounds of s.
- ``inputs(op, xs, ...)``: arrays, earlier results, and Python scalars as the operands of an elementwise code, with
  their working format, the output format, and the shape, promoted as PyTorch promotes (an array of shape () beside
  one with dimensions converted as PyTorch converts it, ``zero_dim_operand``, which the comparisons and logical
  operations take too): integers and bools beside floating-point operands read in that format,
  bools beside integers as 0 and 1, a scalar as a selecting or result scalar, or an integer of the integers' format;
  ``real_scalar`` a real scalar parameter's exact value (``piecewise.py``'s parameters too);
  ``gradients(op, code, xs, names, grad, ...)`` the backward of such a code: per array operand, its ``gradient`` in
  its own format, by name.
- ``round_decimals(op, x, decimals, out, shape, base=...)`` and ``round_decimals_method(reference, x, decimals,
  constants, base=...)``: ``round`` with ``decimals`` (``proofs/rounding_integer.md``, ``round`` with ``decimals``),
  rounded once and not an elementwise code: its reference with the default chain's bounds joined, and the kernel's
  sequence with the constants ``constants(compute, ulps)`` gives, measured from the reference.

A code's operands and its rules are in ``csrc/image.c``; the codes are the ``IM_*`` constants, which ``_native``
exports from ``csrc/exactref.h``.
"""

from __future__ import annotations

import functools
import math
from array import array as _pyarray
from collections.abc import Sequence
from fractions import Fraction

from .. import _native
from .._array import Array, take_elements
from ..exact import ExactArray
from ..formats import (
    _INT_OVERFLOW_CODES,
    FloatFormat,
    Format,
    Rounding,
    _float_codes,
    _part_format,
    bool_,
    float32,
    float64,
    get_format,
    int64,
    uint8,
)
from ..result import Bounds, Result
from ..values import ComplexValue, FloatValue
from ._operands import Operand, broadcast_to, exact_scalar, holds, integer_promotion, joint_format, operand, promoted_format, scalar_operand
from ._rounding import bound_precision, compute_format, encode_options, output_format
from ._shapes import broadcast_shapes
from ._shapes import broadcast_copies

_TILE = 1 << 14  # elements per call into the C, each on a worker


def _code(name: str) -> int:
    return _native.IM[name]


# The function codes (csrc/exactref.h's IM_*), by name.
NEGATIVE, ABS, SIGN, FLOOR, CEIL, TRUNC, ROUND, ROUND_AWAY = (_code(n) for n in ("NEGATIVE", "ABS", "SIGN", "FLOOR", "CEIL", "TRUNC", "ROUND",
                                                                                   "ROUND_AWAY"))
FRAC, MODF_FRAC, RELU, SIGNBIT = (_code(n) for n in ("FRAC", "MODF_FRAC", "RELU", "SIGNBIT"))
ISNAN, ISINF, ISFINITE, ISPOSINF, ISNEGINF, ISNORMAL, ISSUBNORMAL, ISINTEGER = (_code(n) for n in ("ISNAN", "ISINF", "ISFINITE", "ISPOSINF",
                                                                                                    "ISNEGINF", "ISNORMAL", "ISSUBNORMAL",
                                                                                                    "ISINTEGER"))
TRUTH, NOT, IDENTITY, POPCOUNT, BITNOT = (_code(n) for n in ("TRUTH", "NOT", "IDENTITY", "POPCOUNT", "BITNOT"))
CLIP, CLIP_TENSOR, THRESHOLD, HARDSHRINK = (_code(n) for n in ("CLIP", "CLIP_TENSOR", "THRESHOLD", "HARDSHRINK"))
MAXIMUM, MINIMUM, FMAX, FMIN, COPYSIGN, HEAVISIDE = (_code(n) for n in ("MAXIMUM", "MINIMUM", "FMAX", "FMIN", "COPYSIGN", "HEAVISIDE"))
EQ, NE, LT, LE, GT, GE, UNORDERED = (_code(n) for n in ("EQ", "NE", "LT", "LE", "GT", "GE", "UNORDERED"))
AND, OR, XOR, BITAND, BITOR, BITXOR = (_code(n) for n in ("AND", "OR", "XOR", "BITAND", "BITOR", "BITXOR"))
FMOD, REMAINDER, IEEE_REMAINDER, WHERE, FDIM = (_code(n) for n in ("FMOD", "REMAINDER", "IEEE_REMAINDER", "WHERE", "FDIM"))
MAX, MIN, ALL, ANY, COUNT = (_code(n) for n in ("MAX", "MIN", "ALL", "ANY", "COUNT"))

# The gradients' mask kinds (Result of gradient: its masks per element, image.c's IM_MASK_*).
MASK_ZERO, MASK_GRAD, MASK_NEG, MASK_HALF = (_code(n) for n in ("MASK_ZERO", "MASK_GRAD", "MASK_NEG", "MASK_HALF"))
MASK_PLUS, MASK_MINUS, MASK_TIMES_ZERO, MASK_NAN = (_code(n) for n in ("MASK_PLUS", "MASK_MINUS", "MASK_TIMES_ZERO", "MASK_NAN"))

# receivers' rules (image.c's RULE_*)
RULE_SPLIT, RULE_FIRST, RULE_POOL = 0, 1, 2

# round with decimals' modes (image.c's RD_*)
RD_REFERENCE, RD_CHAIN, RD_BOUNDS, RD_FORMULA, RD_FORMULA_BOUNDS = 0, 1, 2, 3, 4

# the codes that return one of their operands, a bool one too
_COPYING = frozenset({WHERE, MAXIMUM, MINIMUM, FMAX, FMIN, CLIP, CLIP_TENSOR})
_BOOL_CODES = frozenset({SIGNBIT, ISNAN, ISINF, ISFINITE, ISPOSINF, ISNEGINF, ISNORMAL, ISSUBNORMAL, ISINTEGER, TRUTH, NOT,
                         EQ, NE, LT, LE, GT, GE, UNORDERED, AND, OR, XOR, ALL, ANY})
_ARITY = {CLIP: 3, CLIP_TENSOR: 3, THRESHOLD: 3, WHERE: 3}
_UNARY = frozenset(range(BITNOT + 1))


def arity(code: int) -> int:
    """The number of operands of an elementwise code."""
    return 1 if code in _UNARY else _ARITY.get(code, 2)


def is_bool_code(code: int) -> bool:
    """Whether the code returns a bool."""
    return code in _BOOL_CODES


def _little(array: Array) -> Array:
    """The array in little-endian byte order."""
    return array if array.byteorder == "little" else take_elements(array, range(array.size), array.shape)


def _compute(compute, base: Format) -> FloatFormat:
    """The compute format whose smallest normal number sets the flush thresholds: ``base``'s default for a float base,
    float32 beside integers (``foundations.md``, Integers read in a floating-point format)."""
    return compute_format(compute, base if base.kind == "float" else float32)


def _read_emin(X: Operand, C: FloatFormat):
    """An operand's flush read threshold (the exponent of R1's), or None for integers."""
    part = _part_format(X.held or X.array.dtype)
    return _native.flush_emin(part._layout, C.emin) if part.kind == "float" else None


def _conversion(X: Operand, base: Format) -> tuple:
    """(layout, through float32) of the float format an integer or bool operand is read in, or (None, False)."""
    if X.array.dtype.kind in ("int", "bool") and base.kind == "float":
        return base._layout, base != float32 and holds(float32, base)
    return None, False


def _packed(X: Operand, array: Array, bounds: Bounds | None, base: Format, emin) -> tuple:
    """An operand as the C takes it (module.c's image operands)."""
    array = _little(array)
    conv, through = _conversion(X, base)
    low = high = flags = None
    if bounds is not None:
        low, high, flags = bytes(_little(bounds.low).buffer), bytes(_little(bounds.high).buffer), bytes(bounds.flags.buffer)
    return (bytes(array.buffer), _part_format(array.dtype)._layout, False, array.size, low, high, False, flags, conv, through, emin)


def _out(out: Format, rounding: Rounding, overflow: str | None, flush: bool, C: FloatFormat) -> tuple:
    """The output as the C takes it: (layout, is_bool, rounding, overflow, flush, emin, compute layout)."""
    if out.kind == "bool":
        return (out._layout, True, 0, 0, flush, 0, C._layout)
    options = encode_options(out, rounding, overflow)
    if out.kind == "int":
        return (out._layout, False, 0, _INT_OVERFLOW_CODES[options["overflow"]], flush, 0, C._layout)
    rnd, ovf = _float_codes(out, options["rounding"], options["overflow"])
    return (out._layout, False, rnd, ovf, flush, _native.flush_emin(out._layout, C.emin), C._layout)


def _shaped(operands: Sequence, shape: tuple) -> list:
    """The operands broadcast to ``shape``, those of one element kept as one (the C reads it for every element)."""
    return [None if X is None else X if X.array.size == 1 or X.array.shape == shape else broadcast_to(X, shape) for X in operands]


def _bounds_arrays(found: list, out: Format, shape: tuple, parts: int = 4) -> Bounds:
    tols, lows, highs, flags = _native.joined(found, parts)[:4]
    return Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, flags))


def apply(op: str, code: int, operands: Sequence, out: Format, shape: tuple, *, base: Format, rounding: Rounding = Rounding.NEAREST_EVEN,
          overflow: str | None = None, workers: int | None = None, backward=None, guarantee: str = "exact") -> Result:
    """The result of the elementwise ``code`` on ``operands`` (``Operand`` s of ``shape`` or of one element; None for an
    absent bound of ``CLIP``) in the output format ``out`` (see the module's docstring)."""
    out = get_format(out)
    if len(operands) != arity(code):
        raise TypeError(f"{op}: function code {code} takes {arity(code)} operands, got {len(operands)}")
    if is_bool_code(code) != (out.kind == "bool") and code not in _COPYING:
        raise TypeError(f"{op}: function code {code} {'returns' if is_bool_code(code) else 'does not return'} a bool")
    ops = _shaped(operands, shape)
    count = math.prod(shape)
    C0 = _compute(None, base)
    reference_out = _out(out, rounding, overflow, False, C0)
    exact_ops = [None if X is None else _packed(X, X.array, None, base, None) for X in ops]
    tiles = _native.tiles(count, _TILE)
    found = _native.run([functools.partial(_native.image_reference, code, exact_ops, reference_out, i0, i1, False) for i0, i1 in tiles], workers)
    encodings, eflags, mids = _native.joined(found, 3)
    rounded = Array(out, shape, encodings)
    w = bound_precision(C0, out) if out.kind == "float" else 128

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = _compute(compute, base)
        packed = []
        for X in ops:
            if X is None:
                packed.append(None)
                continue
            bounds = X.bounds(compute, ulps, flush, standard, workers) if X.uncertain else None
            packed.append(_packed(X, X.array, bounds, base, _read_emin(X, C) if flush else None))
        spec = _out(out, rounding, overflow, flush, C)
        calls = [functools.partial(_native.image_bounds, code, packed, spec, float64._layout, encodings, w, i0, i1) for i0, i1 in tiles]
        return {"output": _bounds_arrays(_native.run(calls, workers), out, shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = _compute(compute, base)
        packed = [None if X is None else _packed(X, X.normal(compute, flush, workers), None, base, _read_emin(X, C) if flush else None)
                  for X in ops]
        spec = _out(out, rounding, overflow, flush, C)
        calls = [functools.partial(_native.image_reference, code, packed, spec, i0, i1, True) for i0, i1 in tiles]
        return {"output": Array(out, shape, b"".join(_native.run(calls, workers)))}

    return Result(op, guarantee, {"output": rounded}, {"output": ExactArray._from_storage(shape, 1, eflags, mids)}, tolerance, backward, normal)


def _wide(out: FloatFormat) -> FloatFormat:
    """A format that holds every value of ``out`` and half of each (``grad / 2`` exactly): float64 for formats it holds
    so, else ``out`` itself (whose halves are exact but for its subnormal odd multiples, rounded once there)."""
    return float64 if out.precision < float64.precision and out.emin - out.mantissa_bits > float64.emin - float64.mantissa_bits else out


def narrower(f: Format, out: Format, target_shape: tuple, shape: tuple) -> Format | None:
    """The gradient's own format ``f`` where a broadcast operand (``target_shape`` not ``shape``) is of a format ``out``
    that f does not hold (a wider one, or bfloat16 beside float16), else None: PyTorch forms the copies in the
    gradient's format, sums them there by ``sum_to``, and only then casts the sum to the operand's format
    (``foundations.md``, Gradients of exact-value operations)."""
    if tuple(target_shape) == tuple(shape) or f.kind != "float" or out.kind != "float" or f == out or holds(f, out):
        return None
    return f


def narrow_joined(found: Result, narrow: Result | None, out: Format) -> Result:
    """``found`` (a gradient summed in the operand's format ``out``) with its bounds joined with those of ``narrow``, the
    same gradient summed in the gradient's format, converted to ``out`` (exactly where ``out`` holds it, else rounded
    once, as PyTorch's cast does); the reference is found's. The one owner of that second form for every gradient
    summed over broadcast copies."""
    if narrow is None:
        return found
    from .any_of import _widest
    from .conversion import convert_float_format

    converted = convert_float_format(narrow, out)

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        arguments = (compute, ulps, flush, standard, workers)
        return _widest(found._single(), [found._bounds_of(*arguments), converted._bounds_of(*arguments)], workers, hold=True)

    return found._with_bounds(bounds)


def gradient(op: str, code: int, which: int, operands: Sequence, grad: Operand, target_shape: tuple, shape: tuple, *, base: Format, out: Format,
             rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """The gradient of operand ``which`` of the elementwise ``code`` (see the module's docstring), in ``out``: per copy
    a mask times ``grad`` (``grad`` of ``shape``), summed over the copies when ``target_shape`` is not ``shape``. Its
    bounds' masks per copy are ``masks(...)``'s. Beside a gradient in a narrower format the copies are also summed
    in that format (``narrow_joined``)."""
    out = get_format(out)
    found = _gradient_in(op, code, which, operands, grad, target_shape, shape, base=base, out=out, rounding=rounding, overflow=overflow,
                         workers=workers)
    f = narrower(grad.array.dtype, out, target_shape, shape)
    if f is None:
        return found
    narrow = _gradient_in(op, code, which, operands, grad, target_shape, shape, base=base, out=f, workers=workers)
    return narrow_joined(found, narrow, out)


def _gradient_in(op: str, code: int, which: int, operands: Sequence, grad: Operand, target_shape: tuple, shape: tuple, *, base: Format, out: Format,
                 rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """``gradient`` in the one format ``out``."""
    if out.kind != "float":
        raise TypeError(f"{op} has no gradient in {out.name}")
    ops = _shaped(operands, shape)
    G = _shaped([grad], shape)[0]
    count = math.prod(shape)
    tiles = _native.tiles(count, _TILE)
    C0 = _compute(None, base)

    def per_copy(target: Format, rnd: Rounding) -> tuple:
        spec = _out(target, rnd, overflow, False, C0)
        exact_ops = [None if X is None else _packed(X, X.array, None, base, None) for X in ops]
        g = _packed(G, G.array, None, target, None)
        found = _native.run([functools.partial(_native.image_grad_reference, code, which, exact_ops, g, spec, i0, i1, False) for i0, i1 in tiles],
                            workers)
        return _native.joined(found, 3)

    encodings, eflags, mids = per_copy(out, rounding)
    rounded = Array(out, shape, encodings)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = _compute(compute, base)
        packed = []
        for X in ops:
            bounds = None if X is None or not X.uncertain else X.bounds(compute, ulps, flush, standard, workers)
            packed.append(None if X is None else _packed(X, X.array, bounds, base, _read_emin(X, C) if flush else None))
        gb = G.bounds(compute, ulps, flush, standard, workers) if G.uncertain else None
        g = _packed(G, G.array, gb, out, _read_emin(G, C) if flush else None)
        spec = _out(out, rounding, overflow, flush, C)
        calls = [functools.partial(_native.image_grad_bounds, code, which, packed, g, spec, float64._layout, encodings, i0, i1) for i0, i1 in tiles]
        return {"g": _bounds_arrays(_native.run(calls, workers), out, shape, 5)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = _compute(compute, base)
        packed = [None if X is None else _packed(X, X.normal(compute, flush, workers), None, base, _read_emin(X, C) if flush else None) for X in ops]
        g = _packed(G, G.normal(compute, flush, workers), None, out, _read_emin(G, C) if flush else None)
        spec = _out(out, rounding, overflow, flush, C)
        calls = [functools.partial(_native.image_grad_reference, code, which, packed, g, spec, i0, i1, True) for i0, i1 in tiles]
        return {"g": Array(out, shape, b"".join(_native.run(calls, workers)))}

    quotient = is_quotient_gradient(code, which)
    guarantee = "correctly_rounded" if quotient else "exact"
    copies = Result(op, guarantee, {"g": rounded}, {"g": ExactArray._from_storage(shape, 1, eflags, mids)}, tolerance, None, normal)
    if tuple(target_shape) == tuple(shape):
        return copies
    if quotient:

        def summed(gather: bytes, width: int, size: int) -> tuple:
            exact_ops = [_packed(X, X.array, None, base, None) for X in ops]
            g = _packed(G, G.array, None, out, None)
            spec = _out(out, rounding, overflow, False, C0)
            calls = [functools.partial(_native.image_quotient_grad_sum, code, exact_ops, g, gather, width, spec, i0, i1)
                     for i0, i1 in _native.tiles(size, max(1, _TILE // max(width, 1)))]
            return _native.joined(_native.run(calls, workers), 3)

        return _summed(op, copies, per_copy, target_shape, shape, out, rounding, overflow, workers, summed)
    return _summed(op, copies, per_copy, target_shape, shape, out, rounding, overflow, workers)


def is_quotient_gradient(code: int, which: int) -> bool:
    """Whether operand ``which`` of ``code`` takes the remainders' gradient in b, ``-grad k`` with k the integer quotient
    (``proofs/remainder.md``, Backward): one exact product rounded once, not a mask."""
    return which == 1 and code in (FMOD, REMAINDER, IEEE_REMAINDER)


def _summed(op: str, copies: Result, per_copy, target_shape: tuple, shape: tuple, out: FloatFormat, rounding, overflow, workers,
            summed=None) -> Result:
    """``copies`` (a per-copy gradient of ``shape``) summed over the copies broadcasting made of an operand of
    ``target_shape``: the reference the exact sum of the exact per-copy values rounded once, the bounds ``sum``'s
    model on the per-copy result joined with it (``foundations.md``, Gradients of exact-value operations). The exact
    per-copy values are ``per_copy``'s in a format that holds them; where none does (``grad / 2`` of an odd multiple
    of ``out``'s smallest subnormal), each is the mean of its roundings toward -inf and +inf in ``out``, and the sum
    is one product of those roundings with 1/2. With ``summed(gather, width, size)`` that sum's encodings and exact
    entries are computed directly (the quotient gradient, whose products no format holds)."""
    from ._operands import repeated_operand
    from ._product_core import product
    from .any_of import _widest
    from .reduction import sum as _sum

    gather, width = broadcast_copies(shape, target_shape)
    size = math.prod(target_shape)
    if summed is None:
        wide = _wide(out)
        if wide == out:
            low, high = (per_copy(out, r)[0] for r in (Rounding.TOWARD_NEGATIVE, Rounding.TOWARD_POSITIVE))
        else:
            low = high = per_copy(wide, Rounding.NEAREST_EVEN)[0]
        if low == high:
            exact = Array(wide, shape, low)
            reference = _sum(take_elements(exact, gather, (size, width)), axis=-1, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        else:
            # every copy's two roundings, each row the copies of one element at each rounding in turn
            both, wide_width = broadcast_copies((2,) + tuple(shape), (1,) * (len(shape) - len(target_shape) + 1) + tuple(target_shape))
            terms = take_elements(Array(out, (2 * math.prod(shape),), low + high), both, (size, wide_width))
            half = repeated_operand(exact_scalar(0.5), "float", wide_width, out)
            reference = product(op, Operand(terms), half, out, rounding, overflow, out, name="g", workers=workers)
        rounded, reference_exact = reference.rounded.reshape(target_shape), reference.exact.reshape(target_shape)
    else:
        encodings, eflags, mids = summed(_positions(gather), width, size)
        rounded, reference_exact = Array(out, target_shape, encodings), ExactArray._from_storage(target_shape, 1, eflags, mids)
    chain = _sum(copies._view(gather, (size, width), None), axis=-1, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        found = chain._bounds_of(compute, ulps, flush, standard, workers).reshape(target_shape)
        return {"g": _widest(rounded, [found], workers, hold=True)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"g": chain.normal(compute, flush_to_zero=flush, workers=workers).reshape(target_shape)}

    return Result(op, "correctly_rounded", {"g": rounded}, {"g": reference_exact}, tolerance, None, normal)


def masks(code: int, which: int, operands: Sequence, grad: Operand, shape: tuple, *, base: Format, out: Format, compute=None, ulps=None,
          flush: bool = False, standard: str = "normal", workers: int | None = None) -> bytes:
    """Per copy, the mask kinds (``MASK_*`` bits) the gradient of operand ``which`` may take over the operands' boxes."""
    out = get_format(out)
    ops = _shaped(operands, shape)
    G = _shaped([grad], shape)[0]
    C = _compute(compute, base)
    packed = []
    for X in ops:
        bounds = None if X is None or not X.uncertain else X.bounds(compute, ulps, flush, standard, workers)
        packed.append(None if X is None else _packed(X, X.array, bounds, base, _read_emin(X, C) if flush else None))
    g = _packed(G, G.array, None, out, None)
    spec = _out(out, Rounding.NEAREST_EVEN, None, flush, C)
    count = math.prod(shape)
    zero = bytes(count * out.itemsize)
    found = _native.run([functools.partial(_native.image_grad_bounds, code, which, packed, g, spec, float64._layout, zero, i0, i1)
                         for i0, i1 in _native.tiles(count, _TILE)], workers)
    return _native.joined(found, 5)[4]


def _positions(positions) -> bytes:
    """Positions as the C reads them: int64 in native order (``bytes`` already so, an ``array("q")``, or ints)."""
    if isinstance(positions, bytes):
        return positions
    return positions.tobytes() if isinstance(positions, _pyarray) and positions.typecode == "q" else _pyarray("q", positions).tobytes()


def reduced(op: str, code: int, x: Operand, positions, width: int, shape: tuple, *, out: Format, base: Format | None = None, scan: bool = False,
            rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None, backward=None,
            filled: bool = False) -> Result:
    """``MAX``, ``MIN``, ``ALL``, ``ANY`` or ``COUNT`` over the sets ``positions`` names: output i reads the elements of
    ``x`` (flat, row-major) at ``positions[i * width + k]``, ``k < width``, -1 for none; with ``scan``, row i's
    ``width`` outputs each read the row's first ``k + 1``. ``shape`` is the output's. MAX and MIN over no element
    raise ValueError, as PyTorch does; ALL over none is true, ANY false, COUNT 0. ``filled`` says the caller has
    checked that no set is empty (a pool's windows), which saves the check here."""
    out = get_format(out)
    base = x.array.dtype if base is None else base
    data = _positions(positions)
    rows = len(data) // (8 * width) if width else 0
    if (rows * (width if scan else 1)) != math.prod(shape):
        raise ValueError(f"{op}: {rows} sets of {width} give {rows * (width if scan else 1)} outputs, not the shape {shape}")
    if code in (MAX, MIN) and width and not filled:
        found = _pyarray("q")
        found.frombytes(data)
        if -1 in found and any(all(p < 0 for p in found[i * width:(i + 1) * width]) for i in range(rows)):
            raise ValueError(f"{op} over no element")
    if code in (MAX, MIN) and not width and math.prod(shape):
        raise ValueError(f"{op} over no element")
    X = x
    count = math.prod(shape)
    C0 = _compute(None, base)
    tiles = _native.tiles(rows, max(1, _TILE // max(width, 1)))
    reference_out = _out(out, rounding, overflow, False, C0)
    exact_x = _packed(X, X.array, None, base, None)
    found = _native.run([functools.partial(_native.image_reduce_reference, code, scan, exact_x, data, width, reference_out, i0, i1, False)
                         for i0, i1 in tiles], workers) if count else []
    encodings, eflags, mids = _native.joined(found, 3) if found else (b"", b"", b"")
    rounded = Array(out, shape, encodings)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = _compute(compute, base)
        bounds = X.bounds(compute, ulps, flush, standard, workers) if X.uncertain else None
        packed = _packed(X, X.array, bounds, base, _read_emin(X, C) if flush else None)
        spec = _out(out, rounding, overflow, flush, C)
        calls = [functools.partial(_native.image_reduce_bounds, code, scan, packed, data, width, spec, float64._layout, encodings, i0, i1)
                 for i0, i1 in tiles]
        found = _native.run(calls, workers) if count else [(b"", b"", b"", b"")]
        return {"output": _bounds_arrays(found, out, shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = _compute(compute, base)
        packed = _packed(X, X.normal(compute, flush, workers), None, base, _read_emin(X, C) if flush else None)
        spec = _out(out, rounding, overflow, flush, C)
        calls = [functools.partial(_native.image_reduce_reference, code, scan, packed, data, width, spec, i0, i1, True) for i0, i1 in tiles]
        return {"output": Array(out, shape, b"".join(_native.run(calls, workers)) if count else b"")}

    return Result(op, "exact", {"output": rounded}, {"output": ExactArray._from_storage(shape, 1, eflags, mids)}, tolerance, backward, normal)


def receivers(code: int, rule: int, x: Operand, positions, width: int, *, base: Format | None = None, compute=None, ulps=None, flush: bool = False,
              standard: str = "normal", readings: bool = False, workers: int | None = None) -> tuple:
    """Which elements receive the gradient of ``MAX`` or ``MIN`` over the sets ``positions`` names (``reduced``'s
    layout, no scan): ``(ref, may, ties)``, per output and slot ``ref`` 1 where the reference's element receives
    ``grad`` and 2 where it receives ``grad / k`` (``ties[i]`` = k, ``RULE_SPLIT``), ``may`` 1 where it may receive its
    share over the boxes and 2 where it may receive nothing (``extrema.md``, Backward, An uncertain input). With
    ``readings`` the reference's choice is made on the normal values."""
    base = x.array.dtype if base is None else base
    data = _positions(positions)
    rows = len(data) // (8 * width)
    C = _compute(compute, base)
    bounds = x.bounds(compute, ulps, flush, standard, workers) if x.uncertain else None
    values = x.normal(compute, flush, workers) if readings else x.array
    packed = _packed(x, values, None if readings else bounds, base, _read_emin(x, C) if flush else None)
    found = _native.run([functools.partial(_native.image_receivers, code, rule, packed, data, width, i0, i1, readings, flush)
                         for i0, i1 in _native.tiles(rows, max(1, _TILE // width))], workers)
    ref, may, ties = _native.joined(found, 3)
    return ref, may, list(_pyarray("q", ties))


def round_decimals(op: str, X: Operand, decimals: int, out: Format, shape: tuple, *, base: Format, rounding: Rounding = Rounding.NEAREST_EVEN,
                   overflow: str | None = None, workers: int | None = None, backward=None) -> Result:
    """``round`` with ``decimals`` d != 0 on ``X`` (``proofs/rounding_integer.md``, ``round`` with ``decimals``): the multiple
    of 10**-d nearest x, ties to even, rounded once; the bounds the default chain's values (fl* with no exponent limit,
    in the compute format's precision) joined with the reference, over each element's box; ``normal()`` the chain at the
    normal readings. On integers the reference is exact and is its own bound."""
    out = get_format(out)
    count = math.prod(shape)
    tiles = _native.tiles(count, _TILE)
    C0 = _compute(None, base)
    exact_x = _packed(X, X.array, None, base, None)
    spec0 = _out(out, rounding, overflow, False, C0)
    found = _native.run([functools.partial(_native.image_round_decimals, RD_REFERENCE, exact_x, decimals, b"", spec0, float64._layout, None, i0, i1)
                         for i0, i1 in tiles], workers)
    encodings, eflags, mids = _native.joined(found, 3)
    rounded = Array(out, shape, encodings)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = _compute(compute, base)
        bounds = X.bounds(compute, ulps, flush, standard, workers) if X.uncertain else None
        packed = _packed(X, X.array, bounds, base, _read_emin(X, C) if flush else None)
        spec = _out(out, rounding, overflow, flush, C)
        calls = [functools.partial(_native.image_round_decimals, RD_BOUNDS, packed, decimals, b"", spec, float64._layout, encodings, i0, i1)
                 for i0, i1 in tiles]
        return {"output": _bounds_arrays(_native.run(calls, workers), out, shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = _compute(compute, base)
        packed = _packed(X, X.normal(compute, flush, workers), None, base, _read_emin(X, C) if flush else None)
        spec = _out(out, rounding, overflow, flush, C)
        calls = [functools.partial(_native.image_round_decimals, RD_CHAIN, packed, decimals, b"", spec, float64._layout, None, i0, i1) for i0, i1 in tiles]
        return {"output": Array(out, shape, b"".join(_native.run(calls, workers)))}

    guarantee = "exact" if out.kind == "int" else "correctly_rounded"
    return Result(op, guarantee, {"output": rounded}, {"output": ExactArray._from_storage(shape, 1, eflags, mids)}, tolerance, backward, normal)


def round_decimals_method(reference: Result, X: Operand, decimals: int, constants, *, base: Format, rounding: Rounding = Rounding.NEAREST_EVEN,
                          overflow: str | None = None, workers: int | None = None) -> Result:
    """The kernel's sequence of ``round`` with ``decimals`` (``round_algorithm(formula=True)``): every step rounded to nearest in
    the compute format's own range with the constant c in place of 10**|d|, over ``constants(C, ulps)``'s values of c (the
    compute format C's encodings, the first the normal answer's), measured from ``reference``'s ``rounded`` and not
    joined with it."""
    out = reference._single().dtype
    shape = reference._single().shape
    count = math.prod(shape)
    tiles = _native.tiles(count, _TILE)
    encodings = bytes(_little(reference._single()).buffer)

    def constant_bytes(C: FloatFormat, ulps) -> bytes:
        size = (C.exponent_bits + C.mantissa_bits + 8) // 8
        return b"".join(e.to_bytes(size, "little") for e in constants(C, ulps))

    def bounds(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = _compute(compute, base)
        found = X.bounds(compute, ulps, flush, standard, workers) if X.uncertain else None
        packed = _packed(X, X.array, found, base, _read_emin(X, C) if flush else None)
        spec = _out(out, rounding, overflow, flush, C)
        cs = constant_bytes(C, ulps)
        calls = [functools.partial(_native.image_round_decimals, RD_FORMULA_BOUNDS, packed, decimals, cs, spec, float64._layout, encodings, i0, i1)
                 for i0, i1 in tiles]
        return {"output": _bounds_arrays(_native.run(calls, workers), out, shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = _compute(compute, base)
        packed = _packed(X, X.normal(compute, flush, workers), None, base, _read_emin(X, C) if flush else None)
        spec = _out(out, rounding, overflow, flush, C)
        cs = constant_bytes(C, None)
        calls = [functools.partial(_native.image_round_decimals, RD_FORMULA, packed, decimals, cs, spec, float64._layout, None, i0, i1)
                 for i0, i1 in tiles]
        return {"output": Array(out, shape, b"".join(_native.run(calls, workers)))}

    return Result(reference.op, reference.guarantee, reference._rounded, reference._exact, bounds, None, normal)


_SCALARS = (bool, int, float, complex, Fraction, FloatValue, ComplexValue)


def real_scalar(op: str, s, name: str = "a scalar operand", nan: bool = True) -> int | FloatValue:
    """A real Python scalar (a bool, an int, a float, a ``Fraction`` with a power-of-two denominator, or a ``FloatValue``)
    as an exact int or ``FloatValue``, a bool as 0 or 1: TypeError for a complex one, and ValueError for a NaN unless
    ``nan`` (a parameter that selects needs a value to compare with)."""
    v = exact_scalar(s)
    if isinstance(v, ComplexValue):
        raise TypeError(f"{op}: {name} must be real, got {s!r}")
    if not nan and isinstance(v, FloatValue) and v.is_nan:
        raise ValueError(f"{op}: {name} is NaN, which defines no element's branch")
    return v


def inputs(op: str, xs: Sequence, *, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, held=None,
           scalars: str | Sequence = "result", saturate: Sequence | None = None, integers: str = "exact", bools: bool = False,
           integral: bool = False) -> tuple:
    """Operands of an elementwise code from ``xs``: arrays or earlier results, Python scalars (``real_scalar``'s), and
    None for an absent operand (kept as None). Returns ``(operands, base, out, shape)``.

    The working format ``base`` is promoted as PyTorch promotes (``multiply.md``): the arrays with dimensions decide
    within a kind, and an array of shape () beside them is taken by its value, so it changes only the kind (all arrays
    decide where none has dimensions). It is the promoted format of the floating-point arrays with dimensions; else
    that of the floating-point arrays of shape (), and float32 beside a floating-point scalar (one with an integral
    value is an integer of the integers' format instead with ``integral``, piecewise.md's parameters); else, beside
    integer and bool arrays alone, float32 with ``integers="float32"``, TypeError with ``"refuse"`` (which refuses
    integer and bool arrays everywhere), and otherwise the integer arrays' promoted format, int64 for bool arrays beside
    an integer scalar, and bool for bools alone. Bool arrays need ``bools`` (TypeError otherwise); a bool scalar is the
    integer 0 or 1 but beside bool arrays alone. Integer and bool arrays beside a floating-point base are read in it
    (``apply``), and bool arrays beside an integer base are its 0 and 1.

    A scalar, and a floating-point array of shape () that ``base`` does not hold beside one with dimensions
    (``zero_dim_operand``: an earlier result there is its box joined with its readings), is beside a floating-point
    base a ``result_scalar`` (``scalars="result"``), a ``selecting_scalar`` ("selecting"), a
    ``result_scalar`` with no held reading ("fill", a value that is only the result), or its exact value ("exact"),
    read through ``held``; ``scalars`` may name one per operand. Beside an integer base a scalar, and an integer array
    of shape () beside one with dimensions, is an integer of ``base``: an array of shape () of another integer format is
    converted into ``base`` with wrap (an earlier result's box with it), as PyTorch converts a 0-d tensor, and a scalar
    ``base`` does not hold raises ValueError, except that ``saturate`` (per operand None, ``"below"``, or ``"above"``:
    ``clip``'s bounds) saturates one below or above the range into it, as PyTorch's ``clamp`` does; beside a bool base it is a
    bool. Complex operands raise TypeError. ``out`` is ``dtype``'s format (default ``base``), checked with ``rounding``
    and ``overflow``."""
    arrays = {i: operand(x) for i, x in enumerate(xs) if x is not None and not isinstance(x, _SCALARS)}
    if not arrays:
        raise TypeError(f"{op} needs at least one array operand")
    formats = [X.array.dtype for X in arrays.values()]
    if integers == "refuse":
        kinds, named = ("float",), "floating-point"
    else:
        kinds, named = (("int", "float", "bool"), "floating-point, integer, and bool") if bools else (("int", "float"), "real floating-point and integer")
    if any(f.kind not in kinds for f in formats):
        raise TypeError(f"{op} takes {named} operands, got {', '.join(f.name for f in formats)}")
    values = {i: real_scalar(op, x) for i, x in enumerate(xs) if x is not None and i not in arrays}
    dims = any(X.array.ndim for X in arrays.values())
    lead = [X.array.dtype for X in arrays.values() if X.array.ndim] or formats
    floats = [f for f in lead if f.kind == "float"]
    every_float = [f for f in formats if f.kind == "float"]
    float_scalar = any(isinstance(v, FloatValue) for v in values.values())
    if floats:
        base = promoted_format(floats) if len(every_float) == len(formats) else integer_promotion(op, floats)
    elif every_float:
        base = integer_promotion(op, every_float)  # the floating-point arrays of shape ()
    elif (float_scalar and not integral) or integers == "float32":
        base = integer_promotion(op, [])
    else:
        ints = [f for f in lead if f.kind == "int"] or [f for f in formats if f.kind == "int"]
        base = promoted_format(ints) if ints else int64 if any(not isinstance(xs[i], bool) for i in values) else bool_
    out = output_format(dtype, base)
    if out.kind != "bool":
        encode_options(out, rounding, overflow)
    shape = broadcast_shapes(*(X.array.shape for X in arrays.values()))
    found = []
    for i, x in enumerate(xs):
        X = arrays.get(i)
        if x is None:
            found.append(None)
            continue
        mode = scalars if isinstance(scalars, str) else scalars[i]
        if X is not None:
            if dims and not X.array.ndim:
                X = zero_dim_operand(op, X, base, held, mode)
            found.append(_in_integers(X, base) if base.kind == "int" and X.array.dtype.kind == "bool" else X)
            continue
        # saturate only a Python scalar: PyTorch converts an array of shape () with wrap
        found.append(_scalar_operand(op, values[i], base, held, mode, None if saturate is None else saturate[i]))
    return found, base, out, shape


def zero_dim_operand(op: str, X: Operand, base: Format, held, mode: str) -> Operand:
    """An array of shape () beside arrays with dimensions, as PyTorch reads it: converted into ``base``. Beside a
    floating-point base, a floating-point one of a format ``base`` does not hold is taken by its value as a scalar of
    ``mode`` (``inputs``' ``scalars``), and an earlier result there is its box joined with its readings (``_read_box``;
    in mode "exact" it is as it is). Beside an integer base, an integer one of another format is converted with wrap,
    an earlier result's box with it (``_in_integers``). Any other is ``X``."""
    f = X.array.dtype
    if base.kind == "float" and f.kind == "float" and not holds(base, f):
        if not X.uncertain:
            return _scalar_operand(op, X.array.value(()), base, held, mode, None)
        if mode == "exact":
            return X
        return _read_box(X, base, {"result": (held, None), "selecting": (held,), "fill": (None,)}[mode])
    if base.kind == "int" and f.kind == "int" and f != base:
        return _in_integers(X, base)
    return X


def _read_box(X: Operand, base: FloatFormat, chains: tuple) -> Operand:
    """An earlier result of shape () read in ``base`` by each of ``chains`` (``held`` arguments, None for ``base`` alone,
    as ``_reading`` takes them): its value, with its box joined with each reading of the box's ends. Each reading
    rounds to nearest, a monotone map, so the reading of every value of the box lies between those of its ends; one
    past the overflow threshold adds its infinity's flag (NaN's in a format without one). The normal value is the
    normal value's reading by the first chain."""
    joint = joint_format([X.array.dtype, base] + [_held_formats(base, h)[-1] for h in chains])
    v = X.array.value(())
    source, own_normal = X._bounds, X._normal

    def bounds(compute, ulps, flush, standard, workers=None):
        b = source(compute, ulps, flush, standard, workers)
        if b is None:
            return None
        lo, hi, flags = b.low.value(()), b.high.value(()), b.flags.buffer[0]
        if not (lo.is_finite and hi.is_finite):
            return Bounds(b.tolerance, Array.from_values(joint, (), [lo]), Array.from_values(joint, (), [hi]), b.flags)
        ends = [lo, hi]
        for chain in chains:
            for t in (lo, hi):
                r = _reading(t, base, chain)
                if r.is_finite:
                    ends.append(r)
                elif r.is_nan:
                    flags |= _native.FLAG_NAN
                else:
                    flags |= _native.FLAG_MINUS_INF if r.negative else _native.FLAG_PLUS_INF
        low, high = min(ends, key=_order), max(ends, key=_order)
        q = v.to_fraction() if v.is_finite else None
        if q is None:
            radius = math.inf
        else:
            gap = max(q - low.to_fraction(), high.to_fraction() - q)
            radius = float(gap)
            if Fraction(radius) < gap:
                radius = math.nextafter(radius, math.inf)
        return Bounds(Array.from_values(float64, (), [FloatValue.from_float(radius)]), Array.from_values(joint, (), [low]),
                      Array.from_values(joint, (), [high]), Array.from_values(uint8, (), [flags]))

    def normal(compute, flush, workers=None):
        found = X.array if own_normal is None else own_normal(compute, flush, workers)
        return Array.from_values(joint, (), [_reading(found.value(()), base, chains[0])])

    return Operand(Array.from_values(joint, (), [v]), bounds, normal, earlier=True, held=X.held)


def _scalar_operand(op: str, v, base: Format, held, mode: str, saturate: str | None) -> Operand:
    """An exact scalar (an int or ``FloatValue``) as an operand beside arrays of ``base`` (``inputs``' rules)."""
    if base.kind == "float":
        if mode == "exact":
            return scalar_operand([v], "float", (), base)
        if mode == "fill":
            return result_scalar(v, base)
        return {"result": result_scalar, "selecting": selecting_scalar}[mode](v, base, held)
    if base.kind == "bool":
        return Operand(Array.from_values(base, (), [bool(v)]))
    if isinstance(v, FloatValue):
        q = v.to_fraction() if v.is_finite else None
        if q is None or q.denominator != 1:
            raise ValueError(f"{op}: a parameter beside a {base.name} tensor must be an integer, got {v}")
        v = int(q)
    if saturate == "below" and v < base.min_value:
        v = base.min_value
    elif saturate == "above" and v > base.max_value:
        v = base.max_value
    elif not base.min_value <= v <= base.max_value:
        raise ValueError(f"{op}: the scalar {v} is outside the {base.name} range [{base.min_value}, {base.max_value}]")
    return Operand(Array.from_values(base, (), [v]))


def _in_integers(X: Operand, fmt: Format) -> Operand:
    """A bool operand as the integers 0 and 1 of ``fmt``; an integer one converted into ``fmt`` by ``int_to_int`` (wrap)."""
    from .bitwise import _in_format

    return _in_format(X, fmt)


def gradients(op: str, code: int, xs: Sequence, names: Sequence[str], grad, *, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN,
              overflow: str | None = None, workers: int | None = None, **given) -> Result:
    """The backward of the elementwise ``code`` on ``xs`` (``inputs``' operands, with ``given`` its options) for the output
    gradient ``grad``: per array operand its ``gradient`` in its own format (``dtype`` if given), named by ``names``; a
    scalar or absent operand gets none. The operands must be floating-point (``grad_operand``)."""
    from ._operands import grad_operand
    from ._product_core import combined

    operands, base, _, shape = inputs(op, xs, rounding=rounding, overflow=overflow, **given)
    arrays = [X for x, X in zip(xs, operands) if X is not None and not isinstance(x, _SCALARS)]
    G = grad_operand(op, grad, shape, base, operands=arrays)
    found = {}
    for which, (x, X, name) in enumerate(zip(xs, operands, names)):
        if X is None or isinstance(x, _SCALARS):
            continue
        # in the array's own format: one of shape () taken by its value is held in another
        out = output_format(dtype, operand(x).array.dtype)
        found[name] = gradient(f"{op}.backward", code, which, operands, G, X.array.shape, shape, base=base, out=out, rounding=rounding,
                               overflow=overflow, workers=workers)
    return combined(f"{op}.backward", found)


def _int64s(data: bytes) -> _pyarray:
    found = _pyarray("q")
    found.frombytes(data)
    return found


def receiver_pairs(code: int, rule: int, x: Operand, positions, width: int, *, scan: bool = False, base: Format | None = None, compute=None, ulps=None,
                   flush: bool = False, standard: str = "normal", boxes: bool = True, readings: bool = False, workers: int | None = None) -> tuple:
    """``receivers`` as pairs, and for a scan too (``reduced``'s layout): ``(outs, ats, kinds, mays, ties)``, per pair
    the output's number and the position of an element that receives its gradient in the reference (kind 1: ``grad``,
    2: ``grad / k``, ``ties[i]`` = k, ``RULE_SPLIT``) or may receive a share over the boxes (kind 0), and its ``may``
    (1: its share, 2: nothing, 3: either; ``receivers``'), in output order. A scan's output k of a row goes to the
    latest element of 0 .. k that attains the running value, from the first NaN on to the latest NaN (``extrema.md``,
    Backward), and ``rule`` is not read. Without ``boxes`` the operand is taken as its values (the reference's choice);
    with ``readings`` the choice is made on the normal values and every pair is the reference's (may 1)."""
    base = x.array.dtype if base is None else base
    data = _positions(positions)
    rows = len(data) // (8 * width)
    C = _compute(compute, base)
    bounds = x.bounds(compute, ulps, flush, standard, workers) if boxes and x.uncertain and not readings else None
    values = x.normal(compute, flush, workers) if readings else x.array
    packed = _packed(x, values, bounds, base, _read_emin(x, C) if flush else None)
    found = _native.run([functools.partial(_native.image_receiver_pairs, code, rule, scan, packed, data, width, i0, i1, readings, flush)
                         for i0, i1 in _native.tiles(rows, max(1, _TILE // width))], workers)
    outs, ats, kinds, mays, ties = _native.joined(found, 5)
    return _int64s(outs), _int64s(ats), kinds, mays, list(_int64s(ties))


def pair_groups(ats: _pyarray, size: int) -> tuple:
    """``receiver_pairs``' pairs grouped by their elements, of ``size``: ``(order, places, counts)``, the pairs' numbers
    element by element (elements by increasing number of pairs, then position; each one's pairs in their order), per
    element 0 where it receives nothing and else 1 + its place among the receiving elements, and ``counts[c]``, the
    number of elements with c pairs."""
    order, places, counts = _native.image_pair_groups(ats.tobytes(), size)
    return _int64s(order), _int64s(places), counts


def windows(planes: int, plane: int, outs: Sequence[int], widths: Sequence[int], coords: Sequence[Sequence[int]], strides: Sequence[int],
            workers: int | None = None) -> bytes:
    """The positions of a pool's windows as ``reduced`` takes them (int64, native order): ``planes`` planes of ``plane``
    elements, each with outputs row-major over ``outs``; an output's slots row-major over ``widths``, slot ``s`` of
    output ``o`` reading along dimension d the coordinate ``coords[d][o_d * widths[d] + s_d]`` (-1: none, the padding
    or past a short window) at the plane's stride ``strides[d]``; a slot with no coordinate reads nothing (-1)."""
    offsets, at = [], 0
    for table in coords:
        offsets.append(at)
        at += len(table)
    packed = [_pyarray("q", v).tobytes() for v in (outs, widths, [c for table in coords for c in table], offsets, strides)]
    count = planes * math.prod(outs)
    width = math.prod(widths)
    return b"".join(_native.run([functools.partial(_native.image_windows, i0, i1, plane, *packed)
                                 for i0, i1 in _native.tiles(count, max(1, _TILE // width))], workers))


def _order(v: FloatValue):
    """A value's place on the real line extended by the infinities (no NaN)."""
    return v.to_fraction() if v.is_finite else -math.inf if v.negative else math.inf


def _held_formats(fmt: FloatFormat, held) -> list:
    """The formats a reading rounds through in turn: ``held`` (a floating-point format or a nonempty sequence of them),
    or None: ``fmt`` alone. ValueError for an empty sequence, TypeError for another kind of format."""
    if held is None:
        return [fmt]
    found = [get_format(held)] if isinstance(held, (str, Format)) else [get_format(h) for h in held]
    if not found:
        raise ValueError("held names a format or a nonempty sequence of formats, got an empty sequence")
    for f in found:
        if f.kind != "float":
            raise TypeError(f"held names floating-point formats, got {f.name}")
    return found


def _reading(s: FloatValue, fmt: FloatFormat, held) -> FloatValue:
    """s read as an implementation reads a selecting scalar: rounded through each format of ``held`` in turn (a format
    or a sequence of them), ending in the last; None: rounded to ``fmt`` (``foundations.md``, A scalar parameter, (a))."""
    v = s
    for f in _held_formats(fmt, held):
        v = f.decode(f.encode(v))
    return v


def selecting_scalar(s, fmt: FloatFormat, held=None) -> Operand:
    """A scalar parameter that only selects (``foundations.md``, A scalar parameter, (a)), beside a tensor of the float
    format ``fmt``: the value s itself (the reference's), with the box between s and its reading s' = fl_F(s) (or
    fl_H(s), H the formats of ``held`` rounded in turn: the operation's ``held=``), so that the image holds both
    readings, and the normal value s'. Flush reads s' by the threshold of its format, the last H."""
    v = scalar_operand([exact_scalar(s)], "float", (), fmt).array.value(())
    read = _reading(v, fmt, held)
    last = _held_formats(fmt, held)[-1]
    S = scalar_operand([v], "float", (), fmt)
    joint = joint_format([S.array.dtype, fmt, last])
    # the box: the finite readings' range, and a flag for each non-finite one (a scalar past the overflow threshold reads
    # as an infinity, so float32 greater(inf, 1e39) holds both outcomes)
    finite = [t for t in (v, read) if t.is_finite]
    lo, hi = (min(finite, key=_order), max(finite, key=_order)) if finite else (v, v)
    nonfinite = 0
    for t in (v, read):
        if t.is_nan:
            nonfinite |= _native.FLAG_NAN
        elif not t.is_finite:
            nonfinite |= _native.FLAG_MINUS_INF if t.negative else _native.FLAG_PLUS_INF
    array = Array.from_values(joint, (), [v])
    low, high = Array.from_values(joint, (), [lo]), Array.from_values(joint, (), [hi])
    normal_value = Array.from_values(joint, (), [read])
    flags = Array.from_values(uint8, (), [nonfinite])
    tol = Array.zeros(float64, ())

    def bounds(compute, ulps, flush, standard, workers=None):
        return Bounds(tol, low, high, flags)

    def normal(compute, flush, workers=None):
        return normal_value

    return Operand(array, bounds, normal, earlier=True, held=last)


def result_scalar(s, fmt: FloatFormat, held=None) -> Operand:
    """A scalar parameter that may be the result (``foundations.md``, A scalar parameter, A scalar that is the result)
    and may also select (a bound of ``clip`` or ``hardtanh``, a scalar operand of ``maximum``): ``selecting_scalar``'s
    box joined with ``convert_float_format``'s bounds of s into ``fmt`` for the same tolerance arguments, the
    conversion that ``pad`` and ``where`` make (``views._converted``)."""
    from .views import _converted

    S = selecting_scalar(s, fmt, held)
    joint = S.array.dtype
    converted = _converted(s, fmt, Rounding.NEAREST_EVEN, None, None)
    own = S._bounds

    def bounds(compute, ulps, flush, standard, workers=None):
        b = own(compute, ulps, flush, standard, workers)
        c = converted._bounds_of(compute, ulps, flush, standard, workers).reshape(())
        ends = [b.low.value(()), b.high.value(())]
        if c.low.value(()).is_finite:
            ends += [c.low.value(()), c.high.value(())]
        lo, hi = min(ends, key=_order), max(ends, key=_order)
        flags = Array(uint8, (), bytes([b.flags.buffer[0] | c.flags.buffer[0]]))
        return Bounds(b.tolerance, Array.from_values(joint, (), [lo]), Array.from_values(joint, (), [hi]), flags)

    return Operand(S.array, bounds, S._normal, earlier=True, held=S.held)


__all__: list = []
