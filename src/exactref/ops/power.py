"""The power x**y (internal): pow, its gradients, and its named algorithm. ``exactref.elementary`` re-exports the public
names. Proof: ``proofs/pow.md`` (``foundations.md``, Lemma P2)."""

from __future__ import annotations

import builtins
import dataclasses
import functools
import math
from fractions import Fraction

from .. import _native
from .._array import Array
from .._fenv import ieee
from ..boundaries import Boundary, OpSpec, default_compute, register
from ..convert import asarray
from ..errors import ReferenceUnavailableError
from ..exact import ExactArray, exact_entry, scaled_entry
from ..formats import (Format, Rounding, UnsupportedFormatError, _float_codes, _part_format, complex32, complex64, complex128, float64,
                       get_format, uint8)
from ..result import ALL, IMAG, MINUS_INF, PLUS_INF, Bounds, Result, check_ulps, exact_bounds
from ..values import ComplexValue
from ._operands import Operand, broadcast_to, exact_scalar, grad_operand, integer_promotion, operand, promoted_format, scalar_operand
from ._paths import BinaryAlgorithm
from ._product_core import combined
from ._rounding import MAX_PRECISION, bound_precision, compute_format, encode_options, output_format, tolerance_ulps
from ._shapes import broadcast_shapes
from .any_of import _widest
from .divide import reciprocal
from .elementwise import _SCALARS, _held_value, _inputs, check_held_sources, held_format, held_operands, held_steps, held_targets, multiply, subtract
from .functions import _LIBRARY, _METHODS, DEFAULT_ULPS, _TILE, _complex_data, _complex_result, _data, _decided
from .functions import _forward as _function_forward
from .roots import rsqrt, sqrt

DEFAULT_ULPS["pow"] = DEFAULT_ULPS["exp"]
_POW, _DPOWX, _DPOWY = 124, 125, 126  # the C codes FN_POW, FN_DPOWX, FN_DPOWY
_SCALAR_HALF = 1  # the C's BINARY_SCALAR_HALF
_LIMITATIONS = ("bool operands are not supported", "integer operands that are earlier results with uncertain values have no bounds")
_GRADIENT_LIMITATIONS = ("real floating-point operands only: integer and complex operands have no gradient",
                         "an operand gets a gradient only where it has the output's shape: a scalar gets none, and a broadcast array raises "
                         "ValueError")

register(OpSpec("pow", boundaries={"function": Boundary("function", "x**y: one library function of the pair per element")},
                guarantee="correctly_rounded", limitations=_LIMITATIONS))
register(OpSpec("pow.backward",
                boundaries={"grad_x": {"derivative": Boundary("function", "the derivative in x, y x**(y - 1), one library function per element "
                                                              "with no exponent limit"),
                                       "product": Boundary("round", "grad * derivative")},
                            "grad_y": {"derivative": Boundary("function", "the derivative in y, x**y log x, one library function per element "
                                                              "with no exponent limit"),
                                       "product": Boundary("round", "grad * derivative")}},
                guarantee="correctly_rounded", limitations=_GRADIENT_LIMITATIONS))


def _kind_of(v) -> str:
    """The kind of an operand: a scalar's ("int", "float" or "complex"), or an array's or result's dtype's."""
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, (complex, ComplexValue)):
        return "complex"
    if isinstance(v, _SCALARS):
        return "float"
    return operand(v).array.dtype.kind


def _pair(op: str, x, y) -> tuple:
    """The operands broadcast to their common shape, their promoted format, the shape, and the format an integer
    operand is converted to first (None where none is). As PyTorch promotes: integer operands give an integer power;
    with a floating-point or complex operand, an integer array is converted to the floating-point arrays' promoted
    format (float32 beside scalars only; TypeError for a float8 one), and a real array to the complex format beside a
    complex operand. A scalar is taken by its value: an int in [-2**63, 2**64 - 1] beside a real array, and otherwise
    one that a binary format of at most 64 bits holds exactly; any other (such as the int 2**100 + 1 beside a real
    array, or 2**62 + 1 beside a complex one) raises OverflowError. PyTorch takes every int in [-2**63, 2**64 - 1] and
    raises past it."""
    kinds = [_kind_of(v) for v in (x, y)]
    if "bool" in kinds:
        raise TypeError(f"{op} does not support bool operands")
    if not any(not isinstance(v, _SCALARS) for v in (x, y)):
        raise TypeError(f"{op} needs at least one array operand")
    try:
        return _promoted_pair(op, x, y, kinds)
    except UnsupportedFormatError:
        # only a scalar's own holding format can be unsupported here: every array's format exists
        wide = next((v for v in (x, y) if isinstance(v, _SCALARS)), None)
        if wide is None:
            raise
        # a long int by its size alone
        shown = f"an int of {abs(wide).bit_length()} bits" if isinstance(wide, int) and len(repr(wide)) > 40 else repr(wide)
        raise OverflowError(f"{op} takes an int scalar in [-2**63, 2**64 - 1] beside a real array, and otherwise a scalar only where a binary "
                            f"format of at most 64 bits holds it exactly; got {shown}") from None


def _promoted_pair(op: str, x, y, kinds: list) -> tuple:
    """``_pair``'s operands, of the kinds ``kinds``."""
    if "complex" in kinds:
        return _complex_pair(op, x, y)
    if "float" not in kinds:
        (X, Y), fmt, _, shape = _inputs(op, x, y)
        return X, Y, fmt, shape, None
    floats = [operand(v) for v, k in zip((x, y), kinds) if k == "float" and not isinstance(v, _SCALARS)]
    if "int" not in kinds or all(isinstance(v, _SCALARS) for v, k in zip((x, y), kinds) if k == "int"):
        try:
            (X, Y), fmt, _, shape = _inputs(op, x, y)
        except UnsupportedFormatError:
            # an int scalar that no binary format of at most 64 bits holds: exactly, in a 64-bit integer format
            at = next((i for i, (v, k) in enumerate(zip((x, y), kinds)) if k == "int" and isinstance(v, _SCALARS) and -(2**63) <= v <= 2**64 - 1), None)
            if at is None:
                raise
            found, fmt, _, shape = _inputs(op, *(0 if i == at else v for i, v in enumerate((x, y))))
            found[at] = broadcast_to(scalar_operand([(x, y)[at]], "int", (), fmt), shape)
            X, Y = found
        return X, Y, fmt, shape, None
    # an integer array beside a floating-point operand: read in the promoted floating-point format
    fmt = integer_promotion(op, [A.array.dtype for A in floats])
    found = []
    for v in (x, y):
        found.append(scalar_operand([exact_scalar(v)], "float", (), fmt) if isinstance(v, _SCALARS) else operand(v))
    shape = broadcast_shapes(*(A.array.shape for A in found))
    return broadcast_to(found[0], shape), broadcast_to(found[1], shape), fmt, shape, fmt


_COMPLEX_OF = {"float16": complex32, "float32": complex64, "float64": complex128}  # PyTorch: bfloat16 and integers give complex64


def _complex_pair(op: str, x, y) -> tuple:
    """Complex operands: real and integer arrays converted to the complex format (exact for a real format its parts hold,
    rounded to nearest for wider integers, as PyTorch converts them), scalars taken by their values."""
    formats = []
    for v in (x, y):
        if isinstance(v, _SCALARS):
            continue
        f = operand(v).array.dtype
        formats.append(f if f.kind == "complex" else _COMPLEX_OF.get(f.name, complex64))
    fmt = promoted_format(formats)
    found = []
    for v in (x, y):
        if isinstance(v, _SCALARS):
            found.append(scalar_operand([exact_scalar(v)], "complex", (), fmt))
            continue
        A = operand(v)
        if A.array.dtype.kind != "complex":
            if A.uncertain:
                raise TypeError(f"{op} takes a real earlier result beside a complex operand only once converted to a complex format")
            A = Operand(asarray(A.array, fmt))
        found.append(A)
    shape = broadcast_shapes(*(A.array.shape for A in found))
    return broadcast_to(found[0], shape), broadcast_to(found[1], shape), fmt, shape, None


def _stored(O: Operand, arguments) -> tuple:
    radius, marks = O.radius(*arguments), O.marks(*arguments)
    return ((None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")), (None if marks is None else bytes(marks))


def _scalar_half(y) -> bool:
    """y is a real scalar exponent of 0.5 or -0.5, whose sqrt and rsqrt paths give the other sign at x = -0."""
    return isinstance(y, _SCALARS) and not isinstance(y, (complex, ComplexValue)) and _exponent_value(y) in (0.5, -0.5)


def _reference(op: str, code: int, G: Operand | None, X: Operand, Y: Operand, out: Format, rounding, overflow, workers) -> tuple:
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    shape = X.array.shape
    gd = (None, None, False) if G is None else _data(G.array)
    calls = [functools.partial(_native.binary_reference, code, *gd, *_data(X.array), *_data(Y.array), out._layout, *codes, MAX_PRECISION, i0, i1)
             for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), op, shape), 3)
    return Array(out, shape, encodings), encodings, ExactArray._from_storage(shape, 1, flags, midpoints), codes


def _float_result(op: str, X: Operand, Y: Operand, fmt: Format, held, out: Format, rounding, overflow, workers, backward, half: bool,
                  given_ulps=None, reference: tuple | None = None) -> Result:
    """x**y rounded once, with the bounds of the function of the pair within ``ulps`` in the compute format. With
    ``reference`` (``_reference``'s, of other operands) the result is that reference, and the bounds of these operands
    are measured from it."""
    rounded, encodings, exact, codes = reference or _reference(op, _POW, None, X, Y, out, rounding, overflow, workers)
    shape = X.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    xd, yd = _data(X.array), _data(Y.array)
    held_layout = None if held is None else held._layout
    options = _SCALAR_HALF if half else 0

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, fmt)
        u = tolerance_ulps(given_ulps if ulps is None else ulps, DEFAULT_ULPS["pow"])
        arguments = (compute, ulps, flush, standard, workers)
        (sx, mx), (sy, my) = _stored(X, arguments), _stored(Y, arguments)
        w = bound_precision(C, out)
        calls = [functools.partial(_native.binary_bounds, _POW, options, *xd, *sx, mx, *yd, *sy, my, C._layout, held_layout, flush, u.numerator,
                                   u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), op, shape), 4)
        return {"y": Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, fmt)
        xn, yn = _data(X.normal(compute, flush, workers)), _data(Y.normal(compute, flush, workers))
        calls = [functools.partial(_native.binary_normal, _POW, *xn, *yn, C._layout, held_layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {"y": Array(out, shape, b"".join(_decided(_native.run(calls, workers), op, shape)))}

    return Result(op, "correctly_rounded", {"y": rounded}, {"y": exact}, tolerance, backward, normal)


_LONG_BITS = 256  # an integer power is formed where |a|'s bits times n are at most this


def _integer_value(a: int, n: int):
    """a**n for integers, as PyTorch's ``powi``: the exact power for n >= 0, and for n < 0 the integer part of 1 / a**|n|
    (1 for a = 1, +-1 for a = -1, else 0, 0 ** n included). Returns the value, or ``(sign, entry)`` for a long power,
    above 2**128 and so past every integer format: its sign and its exact entry, with no long power formed."""
    if n < 0:
        return 1 if a == 1 else (-1 if n % 2 else 1) if a == -1 else 0
    b = abs(a)
    if b <= 1 or n * b.bit_length() <= _LONG_BITS:
        return a**n
    sign = -1 if a < 0 and n % 2 else 1
    return sign, _power_entry(b, n, sign)


def _kept(x: tuple, y: tuple, up: bool, bits: int) -> tuple:
    """The product of the dyadics x and y, pairs (m, e) with m > 0, kept to ``bits`` bits: rounded down, or up with
    ``up``."""
    m, e = x[0] * y[0], x[1] + y[1]
    s = m.bit_length() - bits
    if s <= 0:
        return m, e
    q = m >> s
    return (q + 1 if up and q << s != m else q), e + s


def _nearest(x: tuple) -> tuple:
    """The dyadic x, a pair (m, e) with m > 0, rounded to nearest even to 128 bits, as a pair with an odd m (1 for a
    power of two)."""
    m, e = x
    s = m.bit_length() - 128
    if s > 0:
        q, rest, half = m >> s, m & ((1 << s) - 1), 1 << (s - 1)
        m, e = q + (rest > half or (rest == half and q & 1)), e + s
    t = (m & -m).bit_length() - 1
    return m >> t, e + t


def _power_entry(b: int, n: int, sign: int):
    """The entry of sign b**n for b >= 2 and n >= 1, as ``exact_entry`` gives it, with no long power formed: with
    b = c 2**t (c odd), c**n formed where c is 1 or n times c's bits is at most 256 (a power past 2**LIMIT takes the
    range mark), and otherwise enclosed, kept to 256 bits by squaring, each product rounded down for the lower end and
    up for the upper. c**n is odd and longer than 129 bits (n times c's bits above 256 gives at least 130), so neither
    a value of 128 bits nor a midpoint between two: where both ends round to nearest to one 128-bit value, c**n does
    too, and so does lo with half a unit of its last place added (no 128-bit value or midpoint lies within that half
    unit, as each is a multiple of the unit), longer than 128 bits: its entry is exact_entry's of c**n. Where
    the ends round apart, the squaring is redone at 512 and then 1024 bits; ``ReferenceUnavailableError`` if they still
    do."""
    t = (b & -b).bit_length() - 1
    c = b >> t
    if c == 1 or n * c.bit_length() <= _LONG_BITS:
        return scaled_entry(sign * c**n, t * n)
    for bits in (_LONG_BITS, 2 * _LONG_BITS, 4 * _LONG_BITS):
        lo = hi = (1, 0)
        base_lo = base_hi = (c, 0)
        k = n
        while True:
            if k & 1:
                lo, hi = _kept(lo, base_lo, False, bits), _kept(hi, base_hi, True, bits)
            k >>= 1
            if not k:
                break
            base_lo, base_hi = _kept(base_lo, base_lo, False, bits), _kept(base_hi, base_hi, True, bits)
        if _nearest(lo) == _nearest(hi):
            # lo with a half unit of its last place added: it rounds to nearest as lo, hi, and c**n do
            return scaled_entry(sign * (2 * lo[0] + 1), lo[1] - 1 + t * n)
    raise ReferenceUnavailableError(f"pow: the entry of {sign * b}**{n} could not be decided within {4 * _LONG_BITS} bits")


def _integer_result(op: str, X: Operand, Y: Operand, fmt: Format, out: Format, overflow, backward) -> Result:
    """The integer power, exact (PyTorch's ``powi``), wrapped, saturated or raising as ``overflow`` says."""
    options = encode_options(out, Rounding.NEAREST_EVEN, overflow)
    mode = options["overflow"]
    shape = X.array.shape
    modulus = 1 << (8 * out.itemsize)

    def powers(x: Array, y: Array) -> tuple[Array, list]:
        # the powers of these values with the overflow rule applied once, and their exact entries
        values, entries = [], []
        for a, n in zip(_flatten(x.tolist()), _flatten(y.tolist())):
            v = _integer_value(a, n)
            if isinstance(v, tuple):
                sign, entry = v
                entries.append(entry)
                if mode == "wrap":
                    values.append(builtins.pow(a, n, modulus))
                elif mode == "saturate":
                    values.append(out.max_value if sign > 0 else out.min_value)
                else:
                    raise OverflowError(f"{op}: {a}**{n} is outside the {out.name} range")
            else:
                entries.append(exact_entry(v))
                values.append(v)
        return Array.from_encodings(out, shape, [out.encode(v, overflow=mode) for v in values]), entries

    rounded, entries = powers(X.array, Y.array)
    exact = ExactArray(shape, 1, entries)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        arguments = (compute, ulps, flush, standard, workers)
        if X.radius(*arguments) is not None or Y.radius(*arguments) is not None:
            raise NotImplementedError(f"{op} of integer earlier results with uncertain values has no bounds")
        return {"y": exact_bounds(rounded)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if X._normal is None and Y._normal is None:
            return {"y": rounded}
        # integer arithmetic is exact: the powers of the normal values, the overflow rule applied once
        return {"y": powers(X.normal(compute, flush, workers), Y.normal(compute, flush, workers))[0]}

    return Result(op, "exact", {"y": rounded}, {"y": exact}, tolerance, backward, normal)


def _flatten(values):
    if isinstance(values, list):
        for v in values:
            yield from _flatten(v)
    else:
        yield values


def _forward(op: str, x, y, dtype, rounding, overflow, workers, backward, given_ulps=None, log_method: int = 0, hold: list | None = None) -> Result:
    """pow's result; with ``hold`` (``held_steps``'s steps) each scalar operand is first held in their formats in turn, and
    the bounds are those at the held values, measured from the reference (proofs/pow.md, Held scalars)."""
    X, Y, fmt, shape, held = _pair(op, x, y)
    found = None
    if hold is not None:
        if fmt.kind == "int":
            raise TypeError(f"{_HELD_NAME} supports floating-point and complex formats, not {fmt.name}")
        formats = [held_format(_HELD_NAME, step, fmt, None) for step in hold]
        sources = tuple(v if isinstance(v, _SCALARS) else operand(v) for v in (x, y))
        check_held_sources(_HELD_NAME, op, sources, formats)
        found = held_operands(sources, [X, Y], shape, fmt, [_part_format(f) for f in formats])[1]
    if fmt.kind == "complex":
        return _complex_forward(op, X, Y, fmt, dtype, rounding, overflow, workers, backward, given_ulps, log_method, found)
    if fmt.kind == "int":
        if isinstance(y, int) and y < 0:
            raise ValueError("Integers to negative integer powers are not allowed")
        out = output_format(dtype, fmt)
        return _integer_result(op, X, Y, fmt, out, overflow, backward)
    out = output_format(dtype, fmt)
    if found is None:
        return _float_result(op, X, Y, fmt, held, out, rounding, overflow, workers, backward, _scalar_half(y), given_ulps)
    reference = _reference(op, _POW, None, X, Y, out, rounding, overflow, workers)
    return _float_result(op, *found, fmt, held, out, rounding, overflow, workers, backward, _scalar_half(y), given_ulps, reference)


_HELD_NAME = "pow_algorithm(held_scalar=...)"


def _held_scalar_value(y, fmt: Format, hold: list):
    """A scalar's value held in the formats of ``hold``'s steps in turn, for operands of the promoted format ``fmt``."""
    return _held_value(exact_scalar(y), [_part_format(held_format(_HELD_NAME, step, fmt, None)) for step in hold])


_LOG_METHODS = {name: 1 + i for i, name in enumerate(_METHODS["log"])}  # the C numbers of log's methods


def _complex_forward(op: str, Z: Operand, W: Operand, fmt: Format, dtype, rounding, overflow, workers, backward, given_ulps=None, log_method: int = 0,
                     held: list | None = None) -> Result:
    """z**w for complex operands: each part the exact value rounded once, with the bounds of glibc's sequence
    exp(w log z): log by its model (``log_method``: 0 the standard one, glibc's clog), the complex product by multiply's,
    exp by its own, each library function within ulps (proofs/pow.md, Complex inputs), and at a base box holding 0 with
    w a real point above 0 the sequence over the box (``_complex_zero_box``). With ``held`` (the operands with their
    scalars held) the sequence runs on those, its range measured from the reference."""
    out = output_format(dtype, fmt)
    part = _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    shape = Z.array.shape
    calls = [functools.partial(_native.complex_pow_reference, *_complex_data(Z.array), *_complex_data(W.array), part._layout, *codes, MAX_PRECISION, i0, i1,
                               0) for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), op, shape), 3)
    rounded = Array(out, shape, encodings)
    HZ, HW = held or (Z, W)
    # the special values' elements (a part not finite, z = 0 or 1, w = 0): the reference's own value, not the chain's;
    # with held scalars the reference of the held operands there, from those elements alone (1**0 elsewhere)
    special = _native.pow_mask(2, *_complex_data(HZ.array), *_complex_data(HW.array), math.prod(shape))
    # z = 0 with Re w < 0 and Im w finite, special too: an infinity, any value with an infinite real part
    infinite = _native.pow_mask(3, *_complex_data(HZ.array), *_complex_data(HW.array), math.prod(shape))
    own = rounded

    def at_special(product: int) -> Array:
        # the held operands' z**w at the special elements by ``product`` (complex_pow_reference's), 1**0 elsewhere
        zs = _native.select_elements(special, bytes(_filled(HZ.array, 1).buffer), bytes(HZ.array.buffer))
        ws = _native.select_elements(special, bytes(_filled(HW.array, 0).buffer), bytes(HW.array.buffer))
        zd, wd = list(_complex_data(HZ.array)), list(_complex_data(HW.array))
        zd[0], wd[0] = zs, ws
        calls = [functools.partial(_native.complex_pow_reference, *zd, *wd, part._layout, *codes, MAX_PRECISION, i0, i1, product)
                 for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
        return Array(out, shape, _native.joined(_decided(_native.run(calls, workers), op, shape), 3)[0])

    if held and 1 in special:
        own = at_special(0)
    compositions, values = [], []

    def special_values(center: Array) -> Bounds:
        # at the special elements, the reference and the compositions by IEEE 754's and Annex G's complex products
        # (proofs/pow.md, Special values), and any value with an infinite real part where ``infinite`` is 1
        if not compositions:
            values.extend(at_special(product) for product in (1, 2))
            compositions.extend(exact_bounds(v) for v in values)
        return _any_infinity(_widest(center, compositions, workers, hold=True), infinite, out)

    steps = []

    def chain() -> Result:
        # built when a tolerance or the normal answer is first asked for
        if not steps:
            logarithm = _complex_result("log", HZ, fmt, Rounding.NEAREST_EVEN, None, workers, None, log_method, given_ulps)
            product = multiply(HW, logarithm, dtype=fmt, workers=workers)
            steps.append(_complex_result("exp", operand(product), out, rounding, overflow, workers, None, 0, given_ulps))
        return steps[0]

    zero_box = _complex_zero_box(HZ, HW, fmt, out, encodings, codes, log_method, given_ulps)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        found = chain()._bounds_of(compute, ulps, flush, standard, workers)
        kept = zero_box(compute, ulps, flush, standard, workers)
        if kept is not None:
            found = _masked(rounded, found, *kept)
        settled = _settled(special, (HZ, HW), (compute, ulps, flush, standard, workers))
        if 1 not in special:
            return {"y": _widest(rounded, [found], workers, hold=not held and not log_method)}
        fixed = special_values(own)
        if not held:
            return {"y": _widest(rounded, _masked_bounds(rounded, found, special, settled, False, fixed), workers, hold=not log_method)}
        # the held operands' values at the special elements, as outputs (their flags where a part is not finite)
        return {"y": _widest(rounded, _masked_bounds(own, found, special, settled, False, fixed), workers)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"y": chain().normal(compute, flush_to_zero=flush, workers=workers)}

    def covers(outputs, compute, ulps, flush, standard, workers=None, bounds=None) -> dict[str, Array]:
        # within the bounds part by part, and at a settled special element where the reference and the two products'
        # values differ, one of the three as a whole (proofs/pow.md, Two complex products)
        found = bounds()["y"].covers(outputs["y"])
        settled = _settled(special, (HZ, HW), (compute, ulps, flush, standard, workers))
        if 1 not in settled:
            return {"y": found}
        special_values(own)
        candidates = [own] + values
        size = 2 * part.itemsize
        data = [bytes(c.buffer) for c in candidates]
        differ = [0] * len(settled)
        for i in (i for i, b in enumerate(settled) if b and infinite[i] == 0):
            pieces = {d[i * size:(i + 1) * size] for d in data}
            differ[i] = len(pieces) > 1
        if not any(differ):
            return {"y": found}
        whole = [bytes(exact_bounds(c).covers(outputs["y"]).buffer) for c in candidates]
        accepted = bytearray(found.buffer)
        for i, d in enumerate(differ):
            if d:
                accepted[2 * i] = accepted[2 * i + 1] = any(w[2 * i] and w[2 * i + 1] for w in whole)
        return {"y": Array(found.dtype, found.shape, bytes(accepted))}

    return Result(op, "correctly_rounded", {"y": rounded}, {"y": ExactArray._from_storage(shape, 2, flags, midpoints)}, tolerance, backward, normal,
                  covers=covers)


# a bounds kernel's flags byte to 1 where it bounds the element, 0 where it marks no bound there (FLAG_ANY alone)
_BOUNDED = bytes(int(i != _native.FLAG_ANY) for i in range(256))


def _complex_zero_box(Z: Operand, W: Operand, fmt: Format, out: Format, encodings: bytes, codes: tuple, log_method: int, given_ulps):
    """The chain exp(w log z) at a base box holding 0 with w a real point above 0, which the chain's steps do not bound
    (log z has no lower end there): a callable giving the elements the kernel bounds (a byte per element) with
    ``_masked``'s other arguments, the bounds there measured from the reference, or None where it bounds none
    (proofs/pow.md, Complex operands)."""
    shape = Z.array.shape
    count = math.prod(shape)
    tiles = _native.tiles(count, _TILE)
    zd, wd = _complex_data(Z.array), _complex_data(W.array)
    part = _part_format(out)

    def bounds(compute, ulps, flush, standard, workers=None):
        arguments = (compute, ulps, flush, standard, workers)
        radius = Z.radius(*arguments)
        if radius is None:
            return None
        C = compute_format(compute, fmt)
        chosen = given_ulps if ulps is None else ulps
        units = [DEFAULT_ULPS[name] if chosen is None else check_ulps(chosen) for name in _LIBRARY]
        fractions = tuple(n for u in units for n in (u.numerator, u.denominator))
        z_marks, w_radius, w_marks = Z.marks(*arguments), W.radius(*arguments), W.marks(*arguments)
        w_radii = (None, False) if w_radius is None else (bytes(w_radius.buffer), w_radius.byteorder == "big")
        w = bound_precision(C, part)
        z_radii = (bytes(radius.buffer), radius.byteorder == "big")
        calls = [functools.partial(_native.complex_pow_zero_bounds, log_method, *zd, *z_radii, None if z_marks is None else bytes(z_marks), *wd, *w_radii,
                                   None if w_marks is None else bytes(w_marks), C._layout, flush, fractions, _part_format(fmt)._layout, part._layout,
                                   float64._layout, *codes, encodings, w, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        applied = set_flags[0::2].translate(_BOUNDED)
        if 1 not in applied:
            return None
        n = (2 * count,)
        found = Bounds(Array(float64, n, tols), Array(part, n, lows), Array(part, n, highs), Array(uint8, n, set_flags))
        return applied, False, found.paired(out, shape)

    return bounds


def _filled(array: Array, value) -> Array:
    """An array of ``array``'s format, shape and byte order with every element ``value``."""
    one = Array.from_values(array.dtype, (1,), [value], byteorder=array.byteorder)
    return Array(array.dtype, array.shape, bytes(one.buffer) * array.size, byteorder=array.byteorder)


def _gradient_operands(x, y, grad) -> tuple:
    X, Y, fmt, shape, held = _pair("pow.backward", x, y)
    if fmt.kind != "float" or held is not None:
        raise TypeError(f"pow's gradient needs floating-point operands, got {fmt.name}")
    G = grad_operand("pow.backward", grad, shape, fmt)
    return X, Y, G, fmt, shape


def _gradient_targets(x, y, shape) -> list:
    """The gradients there are: ``grad_x`` and ``grad_y``, each for an array operand of the output's shape."""
    found = []
    for name, v in (("grad_x", x), ("grad_y", y)):
        if isinstance(v, _SCALARS):
            continue
        if tuple(operand(v).array.shape) != tuple(shape):
            raise ValueError(f"pow's gradient in {name[-1]} needs {name[-1]} of the output's shape {shape}, got {tuple(operand(v).array.shape)}")
        found.append(name)
    return found


def _default_gradient(x, y, grad, dtype, rounding, overflow, workers) -> Result:
    """The gradients with the default model, fl(g D) (proofs/pow.md, The backward)."""
    X, Y, G, fmt, shape = _gradient_operands(x, y, grad)
    out = output_format(dtype, fmt)
    tiles = _native.tiles(math.prod(shape), _TILE)
    xd, yd, gd = _data(X.array), _data(Y.array), _data(G.array)
    gradients = {}
    for name in _gradient_targets(x, y, shape):
        code = _DPOWX if name == "grad_x" else _DPOWY
        rounded, encodings, exact, codes = _reference("pow.backward", code, G, X, Y, out, rounding, overflow, workers)

        def tolerance(compute, ulps, flush, standard, workers=None, code=code, rounded=rounded, encodings=encodings, codes=codes) -> dict[str, Bounds]:
            C = compute_format(compute, fmt)
            u = tolerance_ulps(ulps, DEFAULT_ULPS["pow"])
            arguments = (compute, ulps, flush, standard, workers)
            (sg, mg), (sx, mx), (sy, my) = _stored(G, arguments), _stored(X, arguments), _stored(Y, arguments)
            w = bound_precision(C, out)
            calls = [functools.partial(_native.binary_gradient_bounds, code, *gd, *sg, mg, *xd, *sx, mx, *yd, *sy, my, C._layout, flush, u.numerator,
                                       u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1) for i0, i1 in tiles]
            tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), "pow.backward", shape), 4)
            b = Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))
            return {"g": _widest(rounded, [b], workers, hold=True)}

        def normal(compute, flush, workers=None, code=code, codes=codes) -> dict[str, Array]:
            C = compute_format(compute, fmt)
            gn, xn, yn = (_data(O.normal(compute, flush, workers)) for O in (G, X, Y))
            calls = [functools.partial(_native.binary_gradient_normal, code, *gn, *xn, *yn, C._layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                     for i0, i1 in tiles]
            return {"g": Array(out, shape, b"".join(_decided(_native.run(calls, workers), "pow.backward", shape)))}

        gradients[name] = Result("pow.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined("pow.backward", gradients)


def _settled(mask: bytes, operands: tuple, arguments: tuple) -> bytes:
    """``mask`` (a byte per element) cleared where one of ``operands`` is an earlier result whose stored value may differ
    from its array's there (a nonzero radius, or a mark, in a part): the special value is then that of one of the values
    it may be, joined with the chain's bounds (``_masked_bounds``)."""
    if 1 not in mask:
        return mask
    found = bytearray(mask)
    for O in operands:
        radius, marks = O.radius(*arguments), O.marks(*arguments)
        if radius is None and marks is None:
            continue
        parts = O.array.dtype.components
        data = None if radius is None else bytes(radius.buffer)
        width = 8 * parts
        i = found.find(1)
        while i >= 0:
            # a radius part is +0 (all its bytes 0) only where the stored value is the array's
            moved = data is not None and data[width * i:width * (i + 1)].count(0) != width
            if moved or (marks is not None and marks[parts * i:parts * (i + 1)].count(0) != parts):
                found[i] = 0
            i = found.find(1, i + 1)
    return bytes(found)


def _masked_bounds(rounded: Array, found: Bounds, mask: bytes, settled: bytes, zero: bool, fixed: Bounds | None = None) -> list[Bounds]:
    """The bounds ``_widest`` joins: ``found`` with the special value in place where ``mask`` is 1, and where ``settled``
    (``_settled``'s) is 0 there, ``found`` as well."""
    first = _masked(rounded, found, mask, zero, fixed)
    return [first] if settled == mask else [first, _masked(rounded, found, settled, zero, fixed)]


def _masked(rounded: Array, found: Bounds, mask: bytes, zero: bool, fixed: Bounds | None = None) -> Bounds:
    """``found``, and where ``mask`` (a byte per element) is 1 exactly +0 (``zero``), the reference itself as an
    output (its flags where a part is not finite), or ``fixed``."""
    if 1 not in mask:
        return found
    if fixed is None:
        fixed = exact_bounds(Array.zeros(rounded.dtype, rounded.shape)) if zero else _widest(rounded, [], hold=True)
    arrays = []
    for a, b in zip(found._arrays(), fixed._arrays()):
        if a.byteorder != b.byteorder:
            raise RuntimeError("internal error: bounds of two byte orders")
        arrays.append(Array(a.dtype, a.shape, _native.select_elements(mask, bytes(a.buffer), bytes(b.buffer)), byteorder=a.byteorder))
    return Bounds(*arrays)


def _any_infinity(bounds: Bounds, mask: bytes, out: Format) -> Bounds:
    """``bounds`` of a complex output with, where ``mask`` (a byte per element) is 1, any value whose real part is
    infinite: the real part +inf or -inf, the imaginary part any value (proofs/pow.md, Complex operands, z = 0 with
    Re w < 0 and Im w finite)."""
    if 1 not in mask:
        return bounds
    part = _part_format(out)
    size = part.itemsize
    top = part.max_finite
    ends = []
    for array, value in ((bounds.low, dataclasses.replace(top, negative=True)), (bounds.high, top)):
        data, end = bytearray(array.buffer), part.encode(value).to_bytes(size, array.byteorder)
        i = mask.find(1)
        while i >= 0:
            data[(2 * i + 1) * size:(2 * i + 2) * size] = end
            i = mask.find(1, i + 1)
        ends.append(Array(array.dtype, array.shape, bytes(data), byteorder=array.byteorder))
    flags = bytearray(bounds.flags.buffer)
    i = mask.find(1)
    while i >= 0:
        flags[i] = PLUS_INF | MINUS_INF | ALL << IMAG
        i = mask.find(1, i + 1)
    return Bounds(bounds.tolerance, ends[0], ends[1], Array(bounds.flags.dtype, bounds.flags.shape, bytes(flags)))


def _formula_gradient(x, y, grad, dtype, rounding, overflow, workers, scalar_exponents: bool, given_ulps=None, hold: list | None = None) -> Result:
    """The gradients by PyTorch's formulas as written (``derivatives.yaml``, ``FunctionsManual.cpp``): in x,
    ``where(y == 0, 0, grad * (y * pow(x, y - 1)))``; in y, ``grad * where(x == 0 and y >= 0, 0, result * log(x))``, each
    tensor operation rounded to the dtype, each library function within ulps, and the forward's result as its model
    gives it, with grad_y at a base box reaching 0 from D_y's range, and at a point x > 0 the chain's range met with
    D_y's (``_formula_ranges``); the reference is the gradient's own (proofs/pow.md, `formula`)."""
    X, Y, G, fmt, shape = _gradient_operands(x, y, grad)
    out = output_format(dtype, fmt)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    count = math.prod(shape)
    gradients = {}
    for name in _gradient_targets(x, y, shape):
        code = _DPOWX if name == "grad_x" else _DPOWY
        rounded, encodings, exact, codes = _reference("pow.backward", code, G, X, Y, out, rounding, overflow, workers)
        steps = []

        def chain(name=name, steps=steps) -> Result:
            if not steps:
                if name == "grad_x":
                    # y * pow(x, y - 1): a scalar y's y - 1 in float64, then held as pow holds a scalar (in the dtype,
                    # or by ``hold``), its special-cased sequences decided as pow decides them; y held as mul holds a
                    # second scalar operand, in the compute format (multiply_held_scalar); a tensor's y - 1 rounded to
                    # the dtype
                    if isinstance(y, _SCALARS):
                        ym1, factor = float(exact_scalar(y)) - 1, _held(float(exact_scalar(y)), default_compute(fmt))
                        inner = _algorithm_forward(X, ym1, fmt, workers, scalar_exponents, given_ulps, hold=hold or ["operand"])
                    else:
                        ym1, factor = subtract(Y, 1.0, dtype=fmt, workers=workers), Y
                        inner = _algorithm_forward(X, ym1, fmt, workers, scalar_exponents, given_ulps)
                    steps.append(multiply(G, multiply(factor, inner, dtype=fmt, workers=workers), **last))
                elif isinstance(x, _SCALARS):
                    # a scalar base: result * log(base), the result the forward's at the held base, log(base) in
                    # float64 (Scalar::log) held as mul holds a second scalar operand
                    r = _algorithm_forward(x, Y, fmt, workers, scalar_exponents, given_ulps, hold=hold or ["operand"])
                    logx = _function_forward("log", operand(asarray(float(exact_scalar(x)), float64)), float64, Rounding.NEAREST_EVEN, None, workers,
                                             None, None, given_ulps)
                    if default_compute(fmt) != float64:
                        logx = multiply(logx, 1, dtype=default_compute(fmt), workers=workers)
                    steps.append(multiply(G, multiply(r, logx, dtype=fmt, workers=workers), **last))
                else:
                    r = _algorithm_forward(X, y if isinstance(y, _SCALARS) else Y, fmt, workers, scalar_exponents, given_ulps)
                    logx = _function_forward("log", X, fmt, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps)
                    steps.append(multiply(G, multiply(r, logx, dtype=fmt, workers=workers), **last))
            return steps[0]

        # PyTorch's where (y == 0; x == 0 and y >= 0): grad_x is +0 itself there; grad_y is grad * 0, the reference's own value
        mask = _native.pow_mask(0 if name == "grad_x" else 1, *_data(X.array), *_data(Y.array), count)
        ranges = None if name == "grad_x" or isinstance(x, _SCALARS) else _formula_ranges(X, Y, G, fmt, out, encodings, codes, given_ulps)
        tolerance = _lazy_tolerance(rounded, chain, mask, name == "grad_x", (Y,) if name == "grad_x" else (X, Y, G), ranges)

        def normal(compute, flush, workers=None, chain=chain):
            return {"g": chain().normal(compute, flush_to_zero=flush, workers=workers)}

        gradients[name] = Result("pow.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined("pow.backward", gradients)


def _lazy_tolerance(rounded: Array, chain, mask: bytes, zero: bool, operands: tuple, ranges=None):
    """The formula's tolerance: the chain's range (built when first asked for), met with ``ranges``' where it gives one
    (each holds every output there), masked where ``operands``, the values the mask reads, are settled (``_settled``),
    measured from the reference."""

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        found = chain()._bounds_of(compute, ulps, flush, standard, workers)
        kept = None if ranges is None else ranges(compute, ulps, flush, standard, workers)
        if kept is not None:
            applied, _, given = kept
            found = _masked(rounded, found, applied, False, _widest(rounded, [found, given], workers, meet=True))
        settled = _settled(mask, operands, (compute, ulps, flush, standard, workers))
        return {"g": _widest(rounded, _masked_bounds(rounded, found, mask, settled, zero), workers, hold=False)}

    return tolerance


def _formula_ranges(X: Operand, Y: Operand, G: Operand, fmt: Format, out: Format, encodings: bytes, codes: tuple, given_ulps):
    """The formula's grad_y (y an array, so the inner pow takes no scalar sequence; x an array) from D_y's range: at a
    base box reaching 0 with a fixed y > 0, which the chain does not bound (log x has no lower end there), and at a
    point x > 0 with y > 0, where the chain's steps store each intermediate as a box symmetric about its reference: a
    callable giving the elements the kernel bounds (a byte per element) with ``_masked``'s other arguments, the bounds
    there measured from the reference, or None where it bounds none (proofs/pow.md, `formula`)."""
    shape = X.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    xd, yd, gd = _data(X.array), _data(Y.array), _data(G.array)

    def bounds(compute, ulps, flush, standard, workers=None):
        arguments = (compute, ulps, flush, standard, workers)
        C = compute_format(compute, fmt)
        chosen = given_ulps if ulps is None else ulps
        u, lu = tolerance_ulps(chosen, DEFAULT_ULPS["pow"]), tolerance_ulps(chosen, DEFAULT_ULPS["log"])
        (sg, mg), (sx, mx), (sy, my) = _stored(G, arguments), _stored(X, arguments), _stored(Y, arguments)
        w = bound_precision(C, out)
        calls = [functools.partial(_native.binary_gradient_bounds, _DPOWY, *gd, *sg, mg, *xd, *sx, mx, *yd, *sy, my, C._layout, flush, u.numerator,
                                   u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1, 1, lu.numerator,
                                   lu.denominator, fmt._layout) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), "pow.backward", shape), 4)
        applied = set_flags.translate(_BOUNDED)
        if 1 not in applied:
            return None
        return applied, False, Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))

    return bounds


def _held(v: float, fmt: Format) -> float:
    """A float scalar as the dtype holds it (rounded to nearest)."""
    return asarray([v], fmt).tolist()[0]


# PyTorch's special-cased scalar exponents (PowKernel.cpp, PowKernel.cu): real 2, 3, -2, 0.5, -0.5, -1
_SCALAR_PATHS = (2.0, 3.0, -2.0, 0.5, -0.5, -1.0)


def _scalar_path(X: Operand, e: float, fmt: Format, out: Format, rounding, overflow, workers) -> Result:
    """A special-cased scalar exponent's sequence: x x, (x x) x, 1 / (x x), sqrt(x), 1 / sqrt(x), 1 / x; a step before
    the last kept in the default compute format, so that only a model rounding (``compute=``) rounds it."""
    wide = fmt if fmt.kind == "complex" else default_compute(fmt)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    if e == 2.0:
        return multiply(X, X, **last)
    if e == 3.0:
        return multiply(multiply(X, X, dtype=wide, workers=workers), X, **last)
    if e == -2.0:
        return reciprocal(multiply(X, X, dtype=wide, workers=workers), **last)
    if e == 0.5:
        return sqrt(X, **last)
    if e == -0.5:
        return rsqrt(X, **last)
    return reciprocal(X, **last)


def _exponent_value(v) -> int | Fraction | float | None:
    """A scalar exponent's exact value as PyTorch compares it with its special cases (``Scalar::equal``): a real
    one's, or a complex one's real part where its imaginary part is 0 (an int or a Fraction, or a float infinity or
    NaN); None for a complex value off the real axis."""
    v = exact_scalar(v)
    if isinstance(v, ComplexValue):
        if not v.imag.is_zero:
            return None
        v = v.real
    if isinstance(v, int):
        return v
    return v.to_fraction() if v.is_finite else float(v)


def _algorithm_forward(X: Operand, y, fmt: Format, workers, scalar_exponents: bool, given_ulps=None, dtype=None, rounding=Rounding.NEAREST_EVEN,
                       overflow=None, log_method: int = 0, hold: list | None = None, base: Operand | None = None) -> Result:
    """pow(X, y) as the algorithm computes it: a special-cased scalar exponent's sequence (``scalar_exponents``; a
    complex one on the real axis as its real part), on ``base`` (X as the kernel reads it, default X itself), joined
    with pow's own reference, or the function's model (complex: with log's ``log_method``); with ``hold`` a scalar
    held first. PyTorch decides 0.5, -0.5 and -1 on the scalar as given, and 2, 3 and -2 on the held value (CUDA, the
    CPU's bfloat16) or on the scalar (the CPU's other formats): a held value of 2, 3 or -2 from another scalar takes
    both the sequence and the function (proofs/pow.md, Held scalars)."""
    out = fmt if dtype is None else get_format(dtype)
    own = _forward("pow", X, y, out, rounding, overflow, workers, None, given_ulps, log_method, hold)
    if not (scalar_exponents and isinstance(y, _SCALARS)):
        return own
    e = _exponent_value(y)
    h = e if hold is None else _exponent_value(_held_scalar_value(y, fmt, hold))
    if e in (0.5, -0.5, -1.0):
        taken = e
    elif h in (2.0, 3.0, -2.0):
        taken = h
    else:
        return own
    path = _scalar_path(X if base is None else base, taken, fmt, out, rounding, overflow, workers)
    paths = [path] if taken == e else [path, own]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        found = [p._bounds_of(compute, ulps, flush, standard, workers) for p in paths]
        return {"y": _widest(own.rounded, found, workers, hold=taken == e)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"y": path.normal(compute, flush_to_zero=flush, workers=workers)}

    return Result("pow", "correctly_rounded", {"y": own.rounded}, {"y": own.exact}, tolerance, None, normal)


@ieee
def _pow_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """The gradients of ``pow(x, y)`` for the output gradient ``grad``: ``grad_x = grad * D_x`` with
    ``D_x = y x**(y - 1)`` (+0 where ``y = 0``) and ``grad_y = grad * D_y`` with ``D_y = x**y log x`` (+0 where
    ``x = 0`` and ``y >= 0``), the product by IEEE rules (``grad * +0`` is -0 for a negative ``grad`` and NaN for an
    infinite one), each element the exact value rounded once. An operand gets a gradient where it is an array of the
    output's shape; a scalar gets none, and a broadcast array raises ValueError.
    ``tolerance()`` bounds ``fl(grad * D)`` with the derivative ``D`` one library function within ``ulps`` of its exact
    value in the compute format and no exponent limit, joined with the reference; PyTorch's formulas are
    ``pow_algorithm(formula=True)``. Where the derivative does not exist the value is PyTorch's formula by IEEE rules
    on exact values, with pow's own special values. Proof: ``proofs/pow.md``."""
    return _default_gradient(x, y, grad, dtype, rounding, overflow, workers)


@ieee
def pow(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """The power ``x**y`` (``torch.pow``), elementwise with broadcasting (NumPy rules): the exact value rounded once.

    Either operand may be a scalar. Integer operands give the integer power, as PyTorch's: exact, wrapped on overflow
    unless ``overflow`` says otherwise; a negative exponent gives the integer part of ``1 / x**|y|`` (0 but for
    ``x = 1`` and ``x = -1``, and 0 at ``x = 0``), and a negative integer scalar exponent raises as in PyTorch. With
    a floating-point operand an integer array is converted to the floating-point format (float32 beside scalars
    only; a float8 format raises TypeError, as PyTorch promotes no integer to one); a scalar is taken by its value. Special values follow the mathematics where it decides and C's ``pow``
    (Annex F) where it does not: ``x**0 = 1`` and ``1**y = 1`` for every ``x`` and ``y``, NaN included; a negative
    ``x`` with a finite non-integer ``y`` has no real power and gives NaN, ``-inf`` included (Annex F gives ``+inf``
    and ``+0`` there); an infinite ``y`` gives the limit where it exists (0, 1 or ``+inf``) and NaN where the sign
    never settles (``x = -1``, ``x < -1`` with ``+inf``, ``-1 < x < 0`` with ``-inf``, and ``x = -inf`` with
    ``+inf``); an odd integer ``y`` keeps a zero's or an infinity's sign. Each output element is rounded to ``dtype``
    (default: the operands' promoted format) from the exact value where it is rational, else from strict enclosures
    refined until the rounding is certain.

    ``tolerance()`` bounds an implementation whose ``x**y`` is within ``ulps`` units in the last place of the exact
    value in the compute format (default 1), then rounded to the output; ``x**0`` is 1 exactly there too, as C's ``pow``
    returns it for every ``x``. With a scalar exponent of 0.5 or -0.5 the
    bounds also allow ``-0`` and ``-inf`` at ``x = -0``, the signs PyTorch's ``sqrt`` and ``rsqrt`` paths give.
    PyTorch's special-cased scalar exponents (2, 3, -2, 0.5, -0.5, -1) are ``pow_algorithm(scalar_exponents=True)``,
    and an implementation that rounds a scalar operand to a format first, as PyTorch's kernels do, is
    ``pow_algorithm(held_scalar=...)``.
    ``x`` and ``y`` may also be earlier results, bounded where the base's box lies above 0. For real operands at a fixed
    exponent the box may also lie below 0, or reach 0 with an exponent above 0, and an exponent 0 gives 1 at every base.
    For complex operands a box reaching 0 is bounded at a fixed real exponent above 0 where log's model bounds the box:
    always where its parts are below 1/2 in magnitude, unless the exponent times the box's argument or log magnitude
    may overflow. For complex operands, z = 0 with Re w < 0 and Im w finite is an infinity, ``+inf + NaN i``; any value
    with an infinite real part passes. Where both parts of w are infinite and a part of log z is 0, the composition
    exp(w log z) by C's Annex G complex product (glibc's and libc++'s, which recovers an infinity) passes as well as by
    IEEE 754's (CUDA's and MSVC's, NaN + NaN i), each as a whole value. Proof: ``proofs/pow.md``.
    """
    sources = (x, y)

    def backward(grad, **options):
        return _pow_backward(*sources, grad, **options)

    return _forward("pow", x, y, dtype, rounding, overflow, workers, backward)


pow.backward = _pow_backward


class PowAlgorithm(BinaryAlgorithm):
    """A named algorithm of pow: ``held_scalar`` (each scalar operand first rounded to a format), ``scalar_exponents``
    (PyTorch's sequences for its special-cased real scalar exponents), ``formula`` (the gradients by PyTorch's formulas
    as written), and for complex operands log's ``hypot`` or ``sqrt_sum`` inside exp(w log z). Its queries take the
    inputs as ``x, y``; ``ulps`` replaces the default library ulps in queries that give none."""

    def __init__(self, scalar_exponents: bool, formula: bool, hypot: bool, sqrt_sum: bool, held_scalar, ulps) -> None:
        if hypot and sqrt_sum:
            raise ValueError("pow_algorithm takes one of hypot and sqrt_sum")
        if not (scalar_exponents or formula or hypot or sqrt_sum or held_scalar is not None):
            raise ValueError("pow_algorithm takes at least one of its methods")
        self.scalar_exponents = scalar_exponents
        self.formula = formula
        self.log_method = _LOG_METHODS["hypot"] if hypot else _LOG_METHODS["sqrt_sum"] if sqrt_sum else 0
        self.held_scalar, self._steps = (None, None) if held_scalar is None else held_steps(_HELD_NAME, held_scalar, ("operand",))
        self.ulps = check_ulps(ulps)
        named = [n for n, on in (("held_scalar", held_scalar is not None), ("scalar_exponents", scalar_exponents), ("formula", formula),
                                 ("hypot", hypot), ("sqrt_sum", sqrt_sum)) if on]
        self.name = "pow_" + "_".join(named)
        words = {"scalar_exponents": "PyTorch's special-cased scalar exponents", "formula": "PyTorch's gradient formulas",
                 "hypot": "a complex log by log(hypot(x, y))", "sqrt_sum": "a complex log by log(sqrt(x x + y y))",
                 "held_scalar": f"each scalar operand rounded to nearest even to {held_targets(self._steps or [])}"}
        self.description = "pow with " + " and ".join(words[n] for n in named)

    def _forward(self, x, dtype, rounding, overflow, workers) -> Result:
        a, y = x
        _, _, fmt, _, held = _pair("pow", a, y)
        if fmt.kind == "int" or not self.scalar_exponents:
            return _forward("pow", a, y, dtype, rounding, overflow, workers, None, self.ulps, self.log_method, self._steps)
        A = operand(a)
        # the sequences read the base as PyTorch's kernel does: an integer array converted to the floating-point format
        # (held), a real array to the complex format; pow's own reference keeps the base as given
        to = held or (fmt if fmt.kind == "complex" and not isinstance(a, _SCALARS) and A.array.dtype.kind != "complex" else None)
        base = None if to is None else Operand(asarray(A.array, to))
        return _algorithm_forward(A, y, fmt, workers, True, self.ulps, dtype, rounding, overflow, self.log_method, self._steps, base)

    def _backward(self, x, grad, dtype, rounding, overflow, workers) -> Result:
        a, y = x
        if self.formula:
            return _formula_gradient(a, y, grad, dtype, rounding, overflow, workers, self.scalar_exponents, self.ulps, self._steps)
        return _default_gradient(a, y, grad, dtype, rounding, overflow, workers)


def pow_algorithm(*, scalar_exponents: bool = False, formula: bool = False, hypot: bool = False, sqrt_sum: bool = False, held_scalar=None,
                  ulps=None) -> PowAlgorithm:
    """A named algorithm of pow: ``scalar_exponents`` (PyTorch's dispatches for the scalar exponents it special-cases:
    2 as ``x x``, 3 as ``(x x) x``, -2 as ``1 / (x x)``, 0.5 as ``sqrt``, -0.5 as ``1 / sqrt``, -1 as ``reciprocal``,
    each by that operation's model, on an integer array converted to float32 as PyTorch converts it, and a complex
    scalar on the real axis (``2+0j``) as its real part; for complex operands the CPUs' dispatches, where CUDA and MPS
    take 3 and -2 by the general path; a scalar exponent is a Python scalar, ``FloatValue`` or ``ComplexValue``, so
    CUDA's sequences for an exponent of shape () on the CPU are not modeled), ``formula`` (PyTorch's gradient formulas,
    ``grad * y pow(x, y - 1)`` and ``grad * result log(x)``), for complex operands ``hypot`` (the macOS CPU's,
    the Windows CPU's, and CUDA's log) or ``sqrt_sum`` (MPS's) inside exp(w log z), and ``held_scalar``. Its queries take the inputs as ``x, y``. Proof: ``proofs/pow.md``.

    ``held_scalar`` rounds each scalar operand (a Python scalar, ``FloatValue`` or ``ComplexValue``, or an array of
    shape () beside one with dimensions) to nearest even to a format first, as ``multiply_held_scalar`` does, then
    pow's model runs on the held value: ``"operand"`` (the array operands' promoted format), a format, or a sequence of
    these rounded to in turn, such as ``("float32", "operand")``. The bounds are measured from pow's reference, with
    the scalar as given, so the tolerance holds the scalar's rounding; ``normal()`` is the normal answer at the held
    value. With ``scalar_exponents``, 0.5, -0.5 and -1 are decided on the scalar as given, and 2, 3 and -2 on the held
    value too (where only that is one, both the sequence and the function). Floating-point and complex operands; an
    earlier result of shape () as the scalar raises ValueError (the chain ``multiply(s, 1, dtype=...)`` holds it). With
    ``formula``, grad_x's inner pow holds a scalar exponent's ``y - 1``, and grad_y's forward result holds a scalar
    base, each as ``held_scalar`` says, or in the operands' format without it.

    PyTorch's kernels hold a scalar exponent, and a scalar base, in these:

    - CUDA's float32, and complex64: ``"operand"``.
    - The CPU's float32: ``"operand"`` for a scalar exponent on its vector lanes, while the last elements of each
      contiguous loop (fewer than two vectors) and every element of a non-contiguous input take the scalar as given:
      an output passes where ``pow``'s ``covers`` or this method's holds. A scalar base is held in every element.
    - bfloat16: ``("float32", "operand")``, as PyTorch converts a float64 value to bfloat16 through float32.
    - float16: ``("float32", "operand")`` on CUDA. On the CPU, a scalar exponent in one rounding where c10::Half
      converts from the platform's own half type, as on aarch64 (``"operand"``), and through float32 elsewhere, x86_64
      included; a scalar base in one rounding on macOS and through float32 on Linux (aarch64 included) and elsewhere.
    - float64 and complex128 hold every scalar already."""
    return PowAlgorithm(scalar_exponents, formula, hypot, sqrt_sum, held_scalar, ulps)
