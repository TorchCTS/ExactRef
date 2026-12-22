"""Operation inputs: arrays, or earlier results' values with their tolerances (internal)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

from .. import _native
from .._array import Array, as_parts_layout, joined_elements, take_elements
from ..convert import asarray
from ..formats import (
    ComplexFormat,
    FloatFormat,
    Format,
    Rounding,
    UnsupportedFormatError,
    _part_format,
    bfloat16,
    complex64,
    complex128,
    float16,
    float32,
    float64,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint64,
)
from ..result import Bounds, BoundsCallback, NormalCallback, Result, exact_bounds
from ..values import ComplexValue, FloatValue
from ._rounding import compute_format
from ._shapes import broadcast_positions


class Operand:
    """An operation's input: an array, or an earlier result's ``rounded`` values, which the
    implementation under test may have stored anywhere that result's bounds allow."""

    __slots__ = ("array", "_bounds", "_normal", "_earlier", "held")

    def __init__(self, array: Array, bounds: BoundsCallback[Bounds] | None = None, normal: NormalCallback[Array] | None = None,
                 earlier: bool | None = None, held=None) -> None:
        self.array = array
        self._bounds = bounds  # laid out as array's elements; may give None: every value exact
        self._normal = normal
        # whether the bounds are an earlier result's (by default: where there are bounds); an
        # array read through a conversion has bounds only for a flush (read_from)
        self._earlier = bounds is not None if earlier is None else earlier
        self.held = held  # the float format the values were held in before a conversion (read_from); None: array's own

    @property
    def uncertain(self) -> bool:
        """Whether this is an earlier result's values (stored anywhere its bounds allow)."""
        return self._earlier

    def bounds(self, compute, ulps, flush: bool, standard: str, workers=None) -> Bounds | None:
        """The earlier result's bounds, laid out as ``array``'s elements; None when every value
        is exact."""
        return None if self._bounds is None else self._bounds(compute, ulps, flush, standard, workers)

    def radius(self, compute, ulps, flush: bool, standard: str, workers=None) -> Array | None:
        """The most a stored value can differ from ``array``, per element and part: the
        earlier result's tolerance (float64, or complex128 with one radius per part; inf or
        nan where there is no bound). None when every value is exact."""
        found = self.bounds(compute, ulps, flush, standard, workers)
        if found is None:
            return None
        radius = found.tolerance
        data = radius.buffer
        return radius if data.count(0) != len(data) else None

    def marks(self, compute, ulps, flush: bool, standard: str, workers=None) -> bytes | None:
        """Per part, a byte of the non-finite values a stored value may be, and where it may be
        any finite value though the reference is not finite (``Bounds.marks``); None when
        there are none."""
        found = self.bounds(compute, ulps, flush, standard, workers)
        return None if found is None else found.marks(self.array, workers)

    def normal(self, compute, flush: bool, workers=None) -> Array:
        """The values normal accumulation stores: the earlier result's ``normal()``."""
        return self.array if self._normal is None else self._normal(compute, flush, workers)

    def settled(self, compute, ulps, flush: bool, standard: str, workers=None) -> Operand:
        """This operand with its bounds for these arguments computed once now, on ``workers``, for callers that take
        many parts of it; other arguments' bounds are this operand's own."""
        if self._bounds is None:
            return self
        key = (compute, ulps, flush, standard)
        found, own = self.bounds(*key, workers), self.bounds

        def bounds(compute, ulps, flush, standard, workers=None):
            return found if (compute, ulps, flush, standard) == key else own(compute, ulps, flush, standard, workers)

        return Operand(self.array, bounds, self._normal, self._earlier, self.held)

    def settled_normal(self, compute, flush: bool, workers=None) -> Operand:
        """This operand with its normal values for ``compute`` and ``flush`` computed once now, on ``workers``; other
        arguments' are this operand's own."""
        if self._normal is None:
            return self
        found, own = self.normal(compute, flush, workers), self.normal

        def normal(c, f, workers=None):
            return found if (c, f) == (compute, flush) else own(c, f, workers)

        return Operand(self.array, self._bounds, normal, self._earlier, self.held)

    def take(self, positions: Sequence[int], shape: tuple, conjugate: bool = False) -> Operand:
        """The elements at row-major ``positions`` (complex conjugates with ``conjugate``)
        as an operand of ``shape``."""

        def pick(array):
            return take_elements(array, positions, shape, conjugate)

        def pick_bounds(found):
            # Conjugation keeps each part's magnitude, so the radius bytes move unchanged.
            found = found.take(positions, shape)
            return found.conjugated() if conjugate else found

        return self._mapped(pick, pick_bounds)

    def converted(self, fmt) -> Operand:
        """This operand in ``fmt``, which must hold every value exactly (a widening, as
        type promotion makes); the radii and normal values carry over."""
        if self.array.dtype == fmt:
            return self
        target = _part_format(fmt)

        def convert(array):
            # each part encoded in the wider format exactly; a NaN keeps only its sign, as encode gives it
            source = _part_format(array.dtype)
            data = _native.recode(bytes(array.buffer), array.byteorder == "big", source._layout, target._layout)
            return Array(fmt, array.shape, data)

        held = self.array.dtype
        return self._mapped(convert, lambda found: Bounds(found.tolerance, convert(found.low), convert(found.high), found.flags)).read_from(held)

    def complexified(self, fmt) -> Operand:
        """A real operand in the complex format ``fmt``, whose component must hold every value exactly (as
        ``converted``): each value the real part, with the imaginary part +0, as PyTorch converts it; the radii and
        flags are the real parts', the imaginary parts exact."""
        real = self.converted(fmt.component)

        def convert(array):
            return asarray(array, fmt)

        return real._mapped(convert, lambda found: Bounds(asarray(found.tolerance, complex128), convert(found.low), convert(found.high), found.flags))

    def read_from(self, held) -> Operand:
        """This operand, whose values an implementation held in the format ``held`` and read
        through a conversion to this array's format: with flush to zero the conversion may
        give a zero for a value below ``held``'s flush threshold (``proofs/foundations.md``,
        Flush to zero between formats, Promoted operands). The bounds then give such a part a
        radius that covers the zero, and the normal values have it as a zero. Without a flush,
        and where no part is below the threshold, the bounds and normal values are the
        operand's own. An integer or bool ``held`` has no threshold."""
        part = _part_format(held)
        if not isinstance(part, FloatFormat):
            return self
        array, own_bounds, own_normal = self.array, self._bounds, self._normal
        layout = _part_format(array.dtype)._layout

        def thresholds(compute, flush):
            # (held's threshold, the compute format's), each an exponent, where the first is higher
            if not flush:
                return None
            emin = compute_format(compute, array.dtype).emin
            limit = _native.flush_emin(part._layout, emin)
            return (limit, emin) if limit > emin else None

        def bounds(compute, ulps, flush, standard, workers=None):
            found = None if own_bounds is None else own_bounds(compute, ulps, flush, standard, workers)
            limits = thresholds(compute, flush)
            if limits is None:
                return found
            base = exact_bounds(array) if found is None else found
            radii = base.tolerance
            given = bytes(radii.buffer)
            widened = _native.radius_parts(layout, bytes(array.buffer), array.byteorder == "big", float64._layout, given, radii.byteorder == "big", 0,
                                           array.size * array.dtype.components, *limits)
            if radii.byteorder == "little" and widened == given:
                return found
            return Bounds(Array(radii.dtype, radii.shape, widened), base.low, base.high, base.flags)

        def normal(compute, flush, workers=None):
            values = array if own_normal is None else own_normal(compute, flush, workers)
            limits = thresholds(compute, flush)
            if limits is None:
                return values
            return Array(values.dtype, values.shape, _native.flush_parts(bytes(values.buffer), values.byteorder == "big", layout, limits[0]))

        return Operand(array, bounds, normal, self._earlier, held)

    def as_real(self) -> Operand:
        """A complex operand's parts as a real operand of shape ``shape + (2,)``, each part
        with its own radius and flags."""
        fmt = self.array.dtype.component

        def parts(array):
            return as_parts_layout(array, fmt, array.shape + (2,))

        return self._mapped(parts, lambda found: found.parts())

    def _mapped(self, values, bounds) -> Operand:
        """This operand with ``values`` applied to its array and to its normal values, and
        ``bounds`` to its bounds."""
        source, normal = self._bounds, self._normal

        def mapped_bounds(compute, ulps, flush, standard, workers=None):
            found = source(compute, ulps, flush, standard, workers)
            return None if found is None else bounds(found)

        def mapped_normal(compute, flush, workers=None):
            return values(normal(compute, flush, workers))

        return Operand(values(self.array), None if source is None else mapped_bounds, None if normal is None else mapped_normal, self._earlier, self.held)

def grad_operand(op: str, grad, shape: tuple, fmt, kind: str | None = None, operands: Sequence[Operand] = ()) -> Operand:
    """A backward's output gradient ``grad`` as an operand, for inputs of format ``fmt``: the
    inputs must be floating-point or complex, ``operands`` included (an integer array promoted
    beside a floating-point scalar has no gradient, nor a real earlier result beside complex
    operands), and ``grad`` of the output's kind (``kind``, by default the inputs') with ``shape``."""
    integer = next((O.array.dtype for O in operands if O.array.dtype.kind in ("int", "bool")), None)
    if fmt.kind not in ("float", "complex") or integer is not None:
        raise TypeError(f"{op} backward needs floating-point or complex inputs, got {(integer or fmt).name}")
    real = next((O.array.dtype for O in operands if O.array.dtype.kind == "float"), None)
    if fmt.kind == "complex" and real is not None:
        raise TypeError(f"{op} backward gives no gradient for a {real.name} operand beside complex ones; convert it to a complex format first")
    G = operand(grad)
    if G.array.shape != shape:
        raise ValueError(f"grad must have the output's shape {shape}, got {G.array.shape}")
    if G.array.dtype.kind != (kind or fmt.kind):
        raise TypeError(f"grad must be of the output's kind, got {G.array.dtype.name}")
    return G


def broadcast_to(x: Operand, shape: tuple) -> Operand:
    """``x`` broadcast to ``shape`` (NumPy rules)."""
    if x.array.shape == shape:
        return x
    return x.take(broadcast_positions(shape, x.array.shape), shape)


def stacked(operands: list, shape: tuple) -> Operand:
    """Operands of one dtype and size, interleaved element by element (element ``i`` of each
    in turn), as one operand of ``shape``."""
    if len({(x.array.dtype, x.array.size) for x in operands}) != 1:
        raise RuntimeError(f"internal error: stacked operands of {', '.join(f'{x.array.dtype.name} {x.array.shape}' for x in operands)}")
    size, count = operands[0].array.size, len(operands)
    positions = _native.strided_positions((size, count), (1, size))  # element i of operand j at j * size + i

    def stacked_bounds(compute, ulps, flush, standard, workers=None):
        found = [None if x._bounds is None else x._bounds(compute, ulps, flush, standard, workers) for x in operands]
        if all(f is None for f in found):
            return None
        return Bounds.joined([exact_bounds(x.array) if f is None else f for x, f in zip(operands, found)], positions, shape)

    def stacked_normal(compute, flush, workers=None):
        return joined_elements([x.normal(compute, flush, workers) for x in operands], positions, shape)

    bounds = stacked_bounds if any(x._bounds is not None for x in operands) else None
    normal = stacked_normal if any(x._normal is not None for x in operands) else None
    return Operand(joined_elements([x.array for x in operands], positions, shape), bounds, normal, any(x.uncertain for x in operands))


_STANDARD = {
    "float": [float16, bfloat16, float32, float64],
    "complex": [complex64, complex128],
    "int": [int8, uint8, int16, int32, int64],
}


def concatenated(first: Operand, second: Operand) -> Operand:
    """Two operands of one dtype as one flat operand: ``first``'s elements, then ``second``'s."""
    total = (first.array.size + second.array.size,)
    positions = range(total[0])

    def both(a: Array, b: Array) -> Array:
        return joined_elements([a, b], positions, total)

    def bounds(compute, ulps, flush, standard, workers=None):
        found = [None if x._bounds is None else x._bounds(compute, ulps, flush, standard, workers) for x in (first, second)]
        if found == [None, None]:
            return None
        return Bounds.joined([exact_bounds(x.array) if f is None else f for x, f in zip((first, second), found)], positions, total)

    def normal(compute, flush, workers=None):
        return both(first.normal(compute, flush, workers), second.normal(compute, flush, workers))

    uncertain = first._bounds is not None or second._bounds is not None
    held = first._normal is not None or second._normal is not None
    return Operand(both(first.array, second.array), bounds if uncertain else None, normal if held else None, first.uncertain or second.uncertain)


def holds(f, g) -> bool:
    """Whether format ``f`` represents every value of format ``g`` (of the same kind)."""
    if f == g:
        return True
    if f.kind != g.kind:
        return False
    if f.kind == "complex":
        return holds(f.component, g.component)
    return _native.holds(f._layout, g._layout)


def promoted_format(formats: list[Format]) -> Format:
    """The format type promotion gives operands of these formats (one kind): one of them that
    holds the others, else the narrowest standard format that holds them all (as PyTorch:
    bfloat16 with float16 gives float32)."""
    kinds = {f.kind for f in formats}
    if len(kinds) != 1:
        raise TypeError(f"operands must be of one kind, got {', '.join(f.name for f in formats)}")
    found = holding_format(formats)
    if found is None:
        raise TypeError(f"no standard format holds {', '.join(f.name for f in formats)}")
    return found


def integer_promotion(op: str, floats: list[FloatFormat]) -> FloatFormat:
    """The floating-point format integer arrays promote to beside floating-point operands, as PyTorch promotes them:
    that of the floating-point arrays of shape () ``floats`` (``promoted_format``), else float32 beside a
    floating-point scalar. A float8 format raises TypeError: PyTorch promotes no integer to one."""
    fmt = promoted_format(floats) if floats else float32
    if fmt.itemsize == 1:
        raise TypeError(f"{op} promotes no integer array to {fmt.name}, as PyTorch does not; convert the integers first")
    return fmt


def integers_read_as(X: Operand, fmt: FloatFormat) -> Operand:
    """An integer array that an implementation converts to the floating-point format ``fmt`` before computing, as
    PyTorch converts an integer tensor promoted beside a floating-point operand: the exact integers, so that the
    reference is theirs, with a radius per element covering the conversion rounded to nearest, both directly and
    through float32 (as PyTorch converts to its 16-bit formats), 0 where ``fmt`` holds the integer, and an infinity's
    flag where the conversion overflows; the converted values (through float32 for a format float32 holds) are the
    normal ones. An earlier result's stored integers lie in its range [l, h], and the conversion rounds monotonically,
    so each converted value lies between the ends' conversions: the radius is the result's own plus the larger of the
    ends' conversion gaps, rounded up, with the result's flags and the ends'; its normal values are converted."""
    array = X.array
    through = fmt != float32 and holds(float32, fmt)
    limit = 2**fmt.precision
    # every integer of magnitude at most 2**precision converts exactly: only a wider dtype needs the per-element gaps
    wide = -array.dtype.min_value > limit or array.dtype.max_value > limit

    def gaps(values: Array) -> tuple | None:
        # per element the conversion's distance from the integer (float64, rounded up) and its flags; None: all exact
        if not wide:
            return None
        found = _native.conversion_gaps(bytes(values.buffer), values.byteorder == "big", values.dtype._layout, fmt._layout,
                                        float32._layout if through else None, float64._layout)
        return None if found is None else (Array(float64, values.shape, found[0]), Array(uint8, values.shape, found[1]))

    errors = gaps(array)

    def bounds(compute, ulps, flush, standard, workers=None):
        own = X.bounds(compute, ulps, flush, standard, workers) if X.uncertain else None
        if own is None:
            return None if errors is None else Bounds(errors[0], array, array, errors[1])
        ends = [found for found in (gaps(own.low), gaps(own.high)) if found is not None]
        if not ends:
            return own
        widest = [max(g) for g in zip(*(_floats(found[0]) for found in ends))]
        radius = [_sum_up(r, g) for r, g in zip(_floats(own.tolerance), widest)]
        flags = bytearray(own.flags.buffer)
        for found in ends:
            flags = bytearray(a | b for a, b in zip(flags, found[1].buffer))
        return Bounds(Array.from_values(float64, array.shape, radius), own.low, own.high, Array(uint8, array.shape, bytes(flags)))

    converted = []

    def normal(compute, flush, workers=None):
        if X.uncertain:
            found = X.normal(compute, flush, workers)
            return asarray(asarray(found, float32) if through else found, fmt)
        # converted once, on the first call
        if not converted:
            converted.append(asarray(asarray(array, float32) if through else array, fmt))
        return converted[0]

    return Operand(array, bounds, normal, earlier=X.uncertain or errors is not None)


def _floats(values: Array) -> list:
    """A float64 array's elements as Python floats, in row-major order."""
    return values.reshape((values.size,)).tolist()


def _sum_up(a: float, b: float) -> float:
    """a + b rounded up in float64 (a radius plus a gap); an infinity or NaN stays as it is."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return a + b
    found = a + b
    if Fraction(found) < Fraction(a) + Fraction(b):
        found = math.nextafter(found, math.inf)
    return found


def index_array(op: str, x, what: str) -> Array:
    """An operand that selects (indices, offsets, a class-index target) as exact data: an earlier result's stored
    integers may differ from its values, and a selection that may differ is not modeled, so it raises TypeError, as
    ``asarray`` does for ``gather`` and ``index_select``; ``result.rounded`` takes its stored values as exact."""
    X = operand(x)
    if X.uncertain:
        raise TypeError(f"{op}'s {what} must be exact data, not an earlier result; pass result.rounded to use its stored values")
    return X.array


def bools_as_integers(X: Operand) -> Operand:
    """A bool operand as the integers 0 and 1 in uint8, an earlier result's bounds carried (False 0, True 1); any other
    operand as it is."""
    if X.array.dtype.kind != "bool":
        return X

    def counted(values: Array) -> Array:
        # a bool's byte is 0 or 1, which uint8 reads as the integer
        return Array(uint8, values.shape, bytes(values.buffer))

    return X._mapped(counted, lambda found: Bounds(found.tolerance, counted(found.low), counted(found.high), found.flags))


def integers_in(X: Operand, fmt: FloatFormat) -> Operand:
    """An ``integers_read_as`` operand with its exact integers held in the floating-point format ``fmt``, which must
    hold them all: the same values, radii, flags and normal values."""

    def held(array):
        return array if array.dtype.kind == "float" else asarray(array, fmt)

    return X._mapped(held, lambda found: Bounds(found.tolerance, held(found.low), held(found.high), found.flags))


def storable(values: list) -> bool:
    """Whether ``scalar_operand`` can hold the exact real scalars ``values`` in one format (at most 64 bits wide)."""
    try:
        _holding([_as_float(v) for v in values], None)
    except UnsupportedFormatError:
        return False
    return True


def holding_format(formats: list[Format]) -> Format | None:
    """One of ``formats`` (one kind) that holds the others, else the narrowest standard format
    that holds them all; None where none does."""
    return next((f for f in list(formats) + _STANDARD.get(formats[0].kind, []) if all(holds(f, g) for g in formats)), None)


def joint_format(formats: list[Format]) -> Format:
    """A format holding every value of ``formats`` (one kind): ``promoted_format``'s, else for float formats a binary
    format with their widest exponent and significand, its exponent widened to whole bytes and until it holds them all
    (``_holding``'s formats for scalars no standard format holds)."""
    found = holding_format(formats)
    if found is not None or formats[0].kind != "float":
        return promoted_format(formats)
    e, m = max(f.exponent_bits for f in formats), max(f.mantissa_bits for f in formats)
    while True:
        e += -(1 + e + m) % 8  # whole bytes: the spare bits widen the exponent
        if 1 + e + m > 64:
            raise TypeError(f"no binary format of at most 64 bits holds {', '.join(f.name for f in formats)}")
        found = FloatFormat(f"binary_e{e}m{m}", e, m)
        if all(holds(found, f) for f in formats):
            return found
        # a format without infinities keeps finite values in the top exponent field: a wider exponent holds them
        e += 1


def exact_scalar(value) -> int | FloatValue | ComplexValue:
    """An exact scalar (alpha, beta or a scalar operand) as an int, ``FloatValue`` or
    ``ComplexValue``. Accepted: int, float, complex, a ``Fraction`` whose denominator is a
    power of two, a ``FloatValue`` or ``ComplexValue``, or an array of shape ()."""
    if isinstance(value, Array):
        if value.shape != ():
            raise ValueError(f"a scalar array has shape (), got {value.shape}")
        return value.value(())
    if isinstance(value, (FloatValue, ComplexValue)):
        return value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return FloatValue.from_float(value)
    if isinstance(value, complex):
        return ComplexValue.from_complex(value)
    if isinstance(value, Fraction):
        return _float_value(value)
    raise TypeError(f"a scalar must be an int, float, complex, Fraction, FloatValue or array of shape (), got {type(value).__name__}")


def is_unit(a) -> bool:
    """Whether ``a`` is 1 or -1, so ``a * y`` is exact."""
    if isinstance(a, ComplexValue):
        return a.imag.is_zero and is_unit(a.real)
    if isinstance(a, FloatValue):
        return a.is_finite and abs(a.to_fraction()) == 1
    return abs(a) == 1


def _float_value(q: Fraction) -> FloatValue:
    d = q.denominator
    if d & (d - 1):
        raise ValueError(f"{q} is not a binary floating-point value (its denominator is not a power of two)")
    if not q:
        return FloatValue.zero()
    m, e = abs(q.numerator), -(d.bit_length() - 1)
    shift = (m & -m).bit_length() - 1
    return FloatValue("finite", q < 0, m >> shift, e + shift)


def scalar_operand(values: list, kind: str, shape: tuple, like) -> Operand:
    """Exact scalars (``exact_scalar`` values) as an array operand of ``shape`` (row-major)
    of kind ``kind``, in the narrowest format that holds them: ``like`` (the data's format)
    when it does, else a standard format (for integers int8 to int64, then uint64), else a
    wider binary format made for them."""
    if kind == "int":
        values = [_as_int(v) for v in values]
        fmt = next((f for f in [like] + _STANDARD["int"] + [uint64] if f.kind == "int" and all(f.min_value <= v <= f.max_value for v in values)), None)
        if fmt is None:
            outside = next((v for v in values if not -(2**63) <= v <= 2**64 - 1), None)
            if outside is None:
                raise OverflowError(f"no integer format of at most 64 bits holds both {min(values)} and {max(values)}")
            raise OverflowError(f"an integer scalar must lie in [-2**63, 2**64 - 1], got {outside}")
        return Operand(Array.from_values(fmt, shape, values))
    if kind == "complex":
        values = [v if isinstance(v, ComplexValue) else ComplexValue(_as_float(v), FloatValue.zero()) for v in values]
        parts = [p for v in values for p in (v.real, v.imag)]
        component = _holding(parts, like.component if like.kind == "complex" else None)
        fmt = next((f for f in _STANDARD["complex"] if f.component == component), None) or ComplexFormat(f"complex_{component.name}", component)
        return Operand(Array.from_values(fmt, shape, values))
    values = [_as_float(v) for v in values]
    return Operand(Array.from_values(_holding(values, like if like.kind == "float" else None), shape, values))


def folded_operand(values: list, reads: list, held, shape: tuple, like, compute_base) -> Operand:
    """``scalar_operand(values, "float", shape, like)`` for exact products ``values[i] = c * reads[i]`` that fold an
    input part ``reads[i]`` (a ``FloatValue``; None where value i has no input part) into a constant ``c``. With flush,
    a part with ``0 < |reads[i]| < max(t(held), 2**emin of C)`` may be read as a zero of its sign
    (``proofs/foundations.md``, R1; ``held`` None: a Python scalar, which has no format of its own and only C's
    threshold), so value i, which then moves by its magnitude, has the radius ``|values[i]|``, and the normal answer
    reads it as a zero of its sign. C is the compute format for ``compute_base``."""
    values = [_as_float(v) for v in values]
    B = scalar_operand(values, "float", shape, like)
    at = [i for i, r in enumerate(reads) if r is not None and r.is_finite and not r.is_zero]
    if not at:
        return B
    array = B.array
    part = None if held is None else _part_format(held)

    def flushed(compute, flush) -> list:
        # the folded parts below their read threshold: each at most 2**(its top bit's exponent)
        if not flush:
            return []
        emin = compute_format(compute, compute_base).emin
        limit = emin if part is None else _native.flush_emin(part._layout, emin)
        return [i for i in at if reads[i].exponent + reads[i].significand.bit_length() - 1 < limit]

    def bounds(compute, ulps, flush, standard, workers=None):
        found = flushed(compute, flush)
        if not found:
            return None
        radii = [float64.encode(abs(values[i].to_fraction()), rounding=Rounding.TOWARD_POSITIVE) if i in found else 0 for i in range(len(values))]
        return Bounds(Array.from_encodings(float64, shape, radii), array, array, Array.zeros(uint8, shape))

    def normal(compute, flush, workers=None):
        found = flushed(compute, flush)
        if not found:
            return array
        return Array.from_values(array.dtype, shape, [FloatValue.zero(v.negative) if i in found else v for i, v in enumerate(values)])

    return Operand(array, bounds, normal, earlier=False)


def repeated_operand(value, kind: str, count: int, like) -> Operand:
    """``count`` copies of one exact scalar as a column (``count`` x 1) in the format
    ``scalar_operand`` gives it, made from one element's bytes."""
    one = scalar_operand([value], kind, (1, 1), like).array
    return Operand(Array(one.dtype, (count, 1), bytes(one.buffer) * count, byteorder=one.byteorder))


def _as_int(v) -> int:
    if isinstance(v, int):
        return v
    raise TypeError(f"integer operands take integer scalars, got {v}")


def _as_float(v) -> FloatValue:
    if isinstance(v, FloatValue):
        return v
    if isinstance(v, int):
        return _float_value(Fraction(v))
    raise TypeError(f"real operands take real scalars, got {v}")


def _holding(values: list, like) -> FloatFormat:
    """The narrowest binary format representing every value: ``like``, a standard format, or one made for them."""
    for f in ([like] if like is not None else []) + _STANDARD["float"]:
        if all(_exact_in(f, v) for v in values):
            return f
    finite = [v for v in values if v.is_finite and not v.is_zero]
    bits = max((v.significand.bit_length() for v in finite), default=1)
    low = min((v.exponent for v in finite), default=0)
    high = max((v.exponent + v.significand.bit_length() for v in finite), default=0)
    e, m = _native.binary_holding(bits, low, high)
    if 1 + e + m > 64:
        # past 64 bits with its margins: the tightest format that holds the values (an exact coefficient a s folds two
        # scalars' significands into one, as add's for an integer array beside a floating-point scalar)
        m = max(bits - 1, 1)
        need = max(high - 1, 1 - m - low)
        e = max(2, (need + 1).bit_length() + 1)
        e += -(1 + e + m) % 8  # whole bytes: the spare bits widen the exponent
        if 1 + e + m > 64:
            raise UnsupportedFormatError(f"no binary format of at most 64 bits holds a scalar of {bits} significant bits from 2**{low} "
                                         f"to 2**{high} exactly")
    return FloatFormat(f"binary_e{e}m{m}", e, m)


def _exact_in(fmt: FloatFormat, v: FloatValue) -> bool:
    if not v.is_finite:
        return v.is_nan or fmt.special == "ieee"
    return fmt.decode(fmt.encode(v)) == v  # rounds to nearest: equal only when v is representable


def operand(x) -> Operand:
    """An input as an ``Operand``: an array (any source ``asarray`` takes) or a result with one output."""
    if isinstance(x, Operand):
        return x
    if not isinstance(x, Result):
        return Operand(asarray(x))
    rounded = x._single("passed")

    def bounds(compute, ulps, flush, standard, workers=None):
        return x._bounds_of(compute, ulps, flush, standard, workers)

    def normal(compute, flush, workers=None):
        return x.normal(compute, flush_to_zero=flush, workers=workers)

    return Operand(rounded, bounds, normal)


def unflagged_radius(x: Operand, compute, ulps, flush: bool, standard: str, workers=None) -> Array | None:
    """``x.radius``, with inf where a stored part may be non-finite: for kernels that
    take radii alone and give no bound where they read such a part."""
    x = x.settled(compute, ulps, flush, standard, workers)
    radius, marks = x.radius(compute, ulps, flush, standard, workers), x.marks(compute, ulps, flush, standard, workers)
    if marks is None:
        return radius
    dtype = complex128 if x.array.dtype.kind == "complex" else float64
    found = [0] * len(marks) if radius is None else radius.encodings()
    if dtype is complex128:
        found = [part for pair in found for part in pair] if radius is not None else found
    infinity = float64.encode(math.inf)
    encodings = [infinity if mark else r for r, mark in zip(found, marks)]
    if dtype is complex128:
        encodings = list(zip(encodings[0::2], encodings[1::2]))
    return Array.from_encodings(dtype, x.array.shape, encodings)
