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
from ._estimate import EstimateAlgorithm
from ._operands import Operand, bools_as_integers, grad_operand, operand
from ._product_core import combined
from ._rounding import bound_precision, compute_format, encode_options, output_format
from ._shapes import broadcast_copies
from .any_of import _widest
from .elementwise import _SCALARS, HeldPairAlgorithm, _array_sources, _inputs, _no_gradient, _sources, multiply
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
    return bools_as_integers(X)


def _with_zero_parts(array: Array) -> Array:
    """A real array's elements as complex values' parts, v + 0i: each followed by one with every bit clear (0, or +0.0),
    as a flat array of its dtype."""
    data = bytes(take_elements(array, range(array.size), (array.size,)).buffer)  # little-endian
    size = array.dtype.itemsize
    parts = bytearray(2 * len(data))
    for b in range(size):
        parts[b :: 2 * size] = data[b::size]
    return Array(array.dtype, (2 * array.size,), bytes(parts))


def _as_complex_integers(N: Operand, fmt: Format) -> Operand:
    """An integer scalar that no binary format of at most 64 bits holds, beside complex operands (``_inputs``' wide
    integer, read as its parts' format), or an integer of shape () beside complex ones of shape () (``promoted``), as
    n + 0i for the quotient kernels, which read a complex operand's parts in turn: the integer parts
    (``_with_zero_parts``), the radius and flags of the conversion on the real parts (0 on the imaginary ones), and the
    normal values converted to ``fmt`` with a +0 imaginary part."""
    own, own_normal = N._bounds, N._normal

    def bounds(compute, ulps, flush, standard, workers=None):
        found = own(compute, ulps, flush, standard, workers)
        if found is None:
            return None
        parts = _with_zero_parts(found.low)
        return Bounds(_with_zero_parts(found.tolerance), parts, parts, _with_zero_parts(found.flags))

    def normal(compute, flush, workers=None):
        return asarray(own_normal(compute, flush, workers), fmt)

    return Operand(_with_zero_parts(N.array), None if own is None else bounds, normal, N.uncertain)


def _quotient(op: str, x, y, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow=None, workers=None, backward=None) -> Result:
    sources = (_counted(x), _counted(y))
    (X, Y), fmt, _, shape = _inputs(op, *sources, wide_integers=("float", "complex"))
    if fmt.kind == "complex":
        X, Y = (_as_complex_integers(A, fmt) if A.array.dtype.kind == "int" else A for A in (X, Y))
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
_CHAIN_TILE = 1 << 17  # copies per block of a backward's chain, each block's steps held at once


def _gradient(op: str, which: int, G: Operand, X: Operand | None, Y: Operand, target: Array, shape: tuple, fmt: Format, dtype, rounding, overflow,
              workers, term=None, native=None) -> Result:
    from . import _image

    found = _gradient_in(op, which, G, X, Y, target, shape, fmt, dtype, rounding, overflow, workers, term, native)
    f = _image.narrower(G.array.dtype, output_format(dtype, target.dtype), target.shape, shape)
    if f is None:
        return found
    narrow = _gradient_in(op, which, G, X, Y, target, shape, fmt, f, Rounding.NEAREST_EVEN, None, workers, term, native)
    return _image.narrow_joined(found, narrow, output_format(dtype, target.dtype))


def _gradient_in(op: str, which: int, G: Operand, X: Operand | None, Y: Operand, target: Array, shape: tuple, fmt: Format, dtype, rounding, overflow,
                 workers, term=None, native=None) -> Result:
    """One gradient of a quotient for ``target``, an operand of the forward: each element the
    exact sum over its broadcast copies of the term ``which`` names (``g / conj(y)``,
    ``-g conj((x / y) / y)`` or, for reciprocal, ``-g conj(r r)`` with ``r = 1 / y``), rounded
    once. Its bounds are those of PyTorch's formula computed step by step: divisions and
    products of this library, each on the result of the step before, then the sum over the
    copies (``proofs/divide.md``, The backward). Another two-operand gradient summed over the
    copies the same way gives its own ``term(g, x, y, workers, last)``, the formula's steps on
    the copies (``last`` the options of the last step), and ``native``, the C kernel of its
    reference with ``quotient_backward_reference``'s arguments (atan2's and hypot's)."""
    gather, width = broadcast_copies(shape, target.shape)
    # one copy of an operand with the output's number of dimensions is a single term; anything else PyTorch sums
    elementwise = width == 1 and len(target.shape) == len(shape)
    out = output_format(dtype, target.dtype)
    parts, part = out.components, _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    wide = target.shape + (width,)

    def gathered(A: Operand) -> Array:
        # an integer operand beside complex ones is n + 0i (_as_complex_integers)
        found = take_elements(A.array, gather, wide)
        return _with_zero_parts(found) if parts == 2 and found.dtype.kind == "int" else found

    g, y = (_data(gathered(A)) for A in (G, Y))
    x = (None, None) if X is None else _data(gathered(X))[:2]
    tile = max(1, _TILE // max(width, 1))
    kernel = _native.quotient_backward_reference if native is None else native
    calls = [functools.partial(kernel, which, parts, *g, *x, *y, width, not elementwise, part._layout, *codes, i0, min(target.size, i0 + tile))
             for i0 in range(0, target.size, tile)]
    found = _native.run(calls, workers)
    encodings, flags, midpoints = _native.joined(found, 3)
    rounded = Array(out, target.shape, encodings)
    last = dict(dtype=out, rounding=rounding, overflow=overflow) if elementwise else {}

    def terms(i0: int, i1: int, block: tuple, workers, G, X, Y) -> Result:
        """PyTorch's formula, step by step, on the operands ``G``, ``X``, and ``Y``, up to the sum: the terms of the
        copies at ``gather[i0:i1]`` (each copy one element), as a result of shape ``block``."""
        at = gather[i0:i1]
        if term is not None:
            return term(G.take(at, block), X.take(at, block), Y.take(at, block), workers, last)

        def taken(A):
            # an integer operand is an integer scalar no 64-bit binary format holds (_inputs' wide_integers): by its value,
            # which _quotient reads as the forward does
            return A.array.value((0,) * A.array.ndim) if A.array.dtype.kind == "int" else A.take(at, block)

        g, y = G.take(at, block), taken(Y)

        def conj(r):
            # an integer n beside complex operands is n + 0i: its conjugate n - 0i has the same value, and the sign of
            # its zero imaginary part changes no bound, so it is taken as n
            if fmt.kind != "complex" or isinstance(r, int):
                return r
            return operand(r).take(range(math.prod(block)), block, conjugate=True)

        if which == _GRAD_X:
            return _quotient("divide", g, conj(y), workers=workers, **last)
        if which == _GRAD_Y:
            ratio = _quotient("divide", _quotient("divide", taken(X), y, workers=workers), y, workers=workers)
            return multiply(_negated(g), conj(ratio), workers=workers, **last)
        r = _quotient("reciprocal", 1, y, workers=workers)
        return multiply(_negated(g), conj(multiply(r, r, workers=workers)), workers=workers, **last)

    def summed(terms, workers) -> Result:
        return _sum(terms, axis=-1, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    def chain(t0: int, t1: int, workers, G, X, Y) -> Result:
        """The formula for the gradient's elements t0 .. t1 - 1: their copies' terms, then their sum over the copies
        unless the gradient is elementwise."""
        n = t1 - t0
        found = terms(t0 * width, t1 * width, (n,) if elementwise else (n, width), workers, G, X, Y)
        return found if elementwise else summed(found, workers)

    def joined(arrays: list, shape: tuple) -> Array:
        return Array(arrays[0].dtype, shape, b"".join(bytes(a.buffer) for a in arrays))

    def joined_bounds(found: list, shape: tuple) -> Bounds:
        return Bounds(*(joined([b._arrays()[k] for b in found], shape) for k in range(len(found[0]._arrays()))))

    # an element whose copies fill a block: its terms on blocks of _CHAIN_TILE copies on the workers, each block's steps
    # dropped once its values are taken, and the sum over one operand of the blocks' rounded values, bounds, and normal
    # values joined
    copy_spans = [(c0, min(width, c0 + _CHAIN_TILE)) for c0 in range(0, width, _CHAIN_TILE)]

    def copies(t: int, take, operands, workers) -> tuple:
        """Element t's copy blocks, each run on one of the workers: their terms' rounded values joined, and
        ``take(terms, w)`` of each."""

        def block(c0, c1, w, *ops):
            found = terms(t * width + c0, t * width + c1, (c1 - c0,), w, *ops)
            return found.rounded, take(found, w)

        found = _native.run([functools.partial(block, c0, c1, 1, *operands) for c0, c1 in copy_spans], workers)
        return joined([v for v, _ in found], (1, width)), [f for _, f in found]

    def copy_terms(t: int, operands, workers, key=None, normal_key=None) -> Operand:
        """Element t's copy terms as one operand of shape (1, width), with its bounds for ``key`` or its normal values
        for ``normal_key`` computed now; any other arguments' are computed when asked."""
        known_bounds, known_normal = {}, {}
        if key is not None:
            values, found = copies(t, lambda r, w: r._bounds_of(*key, w), operands, workers)
            known_bounds[key] = joined_bounds(found, (1, width))
        else:
            values, found = copies(t, lambda r, w: r.normal(normal_key[0], flush_to_zero=normal_key[1], workers=w), operands, workers)
            known_normal[normal_key] = joined(found, (1, width))

        def bounds(compute, ulps, flush, standard, workers=None):
            k = (compute, ulps, flush, standard)
            if k not in known_bounds:
                known_bounds[k] = joined_bounds(copies(t, lambda r, w: r._bounds_of(*k, w), operands, workers)[1], (1, width))
            return known_bounds[k]

        def normal(compute, flush, workers=None):
            k = (compute, flush)
            if k not in known_normal:
                known_normal[k] = joined(copies(t, lambda r, w: r.normal(compute, flush_to_zero=flush, workers=w), operands, workers)[1], (1, width))
            return known_normal[k]

        return Operand(values, bounds, normal)

    # blocks of the gradient's elements of about _CHAIN_TILE copies, so that only one block's steps are held at a time
    # per worker; a gradient of one block keeps its chain, so that later calls reuse its steps
    wide = width >= _CHAIN_TILE
    per = max(1, _CHAIN_TILE // max(width, 1))
    spans = [(t0, min(target.size, t0 + per)) for t0 in range(0, target.size, per)] or [(0, 0)]
    kept = []

    def whole() -> Result:
        if not kept:
            kept.append(chain(0, target.size, workers, G, X, Y).reshape(target.shape))
        return kept[0]

    def blocks(work, workers, operands) -> list:
        """``work(t0, t1, w, *operands)`` over the blocks, each on one worker."""
        return _native.run([functools.partial(work, t0, t1, 1, *operands) for t0, t1 in spans], workers)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        # the chain's range, measured from this gradient's own reference (Lemma 3)
        if len(spans) == 1 and not wide:
            return {"g": _widest(rounded, [whole()._bounds_of(compute, ulps, flush, standard, workers)], workers, hold=True)}
        # an earlier result's bounds once, for every block
        operands = [None if A is None else A.settled(compute, ulps, flush, standard, workers) for A in (G, X, Y)]
        key = (compute, ulps, flush, standard)

        def center(t0, t1):
            return take_elements(rounded, range(t0, t1), (t1 - t0,))

        if wide:
            found = [_widest(center(t, t + 1), [summed(copy_terms(t, operands, workers, key=key), workers)._bounds_of(*key, workers)], workers, hold=True)
                     for t in range(target.size)]
        else:
            def block(t0, t1, w, *operands):
                return _widest(center(t0, t1), [chain(t0, t1, w, *operands)._bounds_of(compute, ulps, flush, standard, w)], w, hold=True)

            found = blocks(block, workers, operands)
        return {"g": joined_bounds(found, target.shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if len(spans) == 1 and not wide:
            return {"g": whole().normal(compute, flush_to_zero=flush, workers=workers)}
        # an earlier result's normal values once, for every block
        operands = [None if A is None else A.settled_normal(compute, flush, workers) for A in (G, X, Y)]
        if wide:
            found = [summed(copy_terms(t, operands, workers, normal_key=(compute, flush)), workers).normal(compute, flush_to_zero=flush, workers=workers)
                     for t in range(target.size)]
        else:
            def block(t0, t1, w, *operands):
                return chain(t0, t1, w, *operands).normal(compute, flush_to_zero=flush, workers=w)

            found = blocks(block, workers, operands)
        return {"g": joined(found, target.shape)}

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
    x, y = _sources(x, y)
    (X, Y), fmt, _, shape = _inputs("divide", _counted(x), _counted(y), wide_integers=("float", "complex"))
    G = grad_operand("divide", grad, shape, fmt, operands=_array_sources(x, y))
    gradients = {}
    for name, original, which in (("grad_x", x, _GRAD_X), ("grad_y", y, _GRAD_Y)):
        if _no_gradient(original):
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
    G = grad_operand("reciprocal", grad, shape, fmt, operands=_array_sources(x))
    return combined("reciprocal.backward", {"grad_x": _gradient("reciprocal.backward", _RECIPROCAL, G, None, X, X.array, shape, fmt, dtype, rounding,
                                                               overflow, workers)})


@ieee
def divide(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
           workers: int | None = None) -> Result:
    """``x / y`` elementwise, with broadcasting (NumPy rules): the exact quotient rounded once.

    Each output element is the exact quotient rounded once to ``dtype`` (default: the
    operands' promoted format, as in ``multiply``, whose rules for scalars and for operands
    of shape () apply). Integer and bool operands give float32 unless ``dtype`` names another
    floating-point format, as PyTorch gives (beside a floating-point or complex operand, the format
    ``multiply`` gives); the reference is the quotient of the integers themselves, and the
    tolerance covers an implementation that converts each to that format first.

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
    off. ``x`` and ``y`` may also be earlier results, as ``Result`` describes. A scalar operand, or one of shape ()
    beside an array with dimensions, is taken by its value; PyTorch's CPU reads it first, as
    ``divide_held_scalar`` describes. Proof: ``proofs/divide.md``.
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


def divide_held_scalar(held) -> HeldPairAlgorithm:
    """``divide`` with its scalar operand first rounded to nearest even to ``held``, forward and backward
    (``HeldPairAlgorithm``; ``proofs/divide.md``, Held scalars). Real floating-point operands. PyTorch's CPU (2.15.0)
    beside a float16 or bfloat16 array:

    - a divisor that is a Python float or a CPU tensor of shape (): ``"float32"``, read in float32 by its true
      division's scalar path (``div_true_kernel``) whatever the query's ``compute``, with the default ``compute``; a
      bfloat16 array's gradient of a divisor of shape () with ``compute="bfloat16"``;
    - a dividend of shape (): ``"operand"``, cast to the array's format first (a float64 value reaches bfloat16
      through float32 everywhere, and float16 through float32 on Linux and Windows: ``("float32", "operand")``), with
      any ``compute``.

    Beside a float32 or float64 array both are the array's format, ``"operand"``. ``"compute"`` follows the query's
    ``compute``, so it is float32 only with the default compute of the 16-bit formats."""
    return HeldPairAlgorithm("divide", "divide_held_scalar", held, divide, divide.backward)


class ReciprocalEstimate(EstimateAlgorithm):
    """PyTorch's bfloat16 ``reciprocal`` on a Linux ARM CPU: per element either ``reciprocal``'s
    value, correctly rounded (the kernel's scalar path), or Arm's reciprocal estimate of ``x``
    rounded to bfloat16 (its vector path, ``vrecpeq_f32``: about 8 bits, up to 1.18 steps from
    the exact value). Which path an element takes depends on its position, the input's strides
    and the threads, and the two values are at most one step apart. ``covers`` and ``may_be``
    hold where either path's do; ``tolerance`` and ``finite_range`` are for the range holding
    both. The bounds are measured from ``reciprocal``'s reference; with ``flush_to_zero`` the
    estimate is the one with flush to zero (FPCR.FZ). The backward forms bound PyTorch's formula
    ``-grad * (result * result)`` on either path's result, each product rounded to bfloat16.
    bfloat16 inputs and outputs only; ``compute`` is bfloat16 and there is no ``ulps``. No
    ``run()`` and no normal answer: the path depends on positions and threads
    (``proofs/reciprocal.md``, Arm's reciprocal estimate)."""

    op = "reciprocal"
    name = "reciprocal_estimate"
    description = "PyTorch's Linux ARM bfloat16 reciprocal: per element 1 / x correctly rounded, or Arm's reciprocal estimate rounded to bfloat16"
    _code = 0

    def _scalar(self, x, dtype, rounding, overflow, workers) -> Result:
        return reciprocal(x, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)

    def _scalar_backward(self, x, grad, dtype, rounding, overflow, workers) -> Result:
        return _reciprocal_backward(x, grad, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)["grad_x"]

    def _formula(self, r, grad) -> Result:
        # -grad * (r * r): the negation is exact, and rounding to nearest commutes with it
        return multiply(multiply(multiply(r, r), grad), -1)


def reciprocal_estimate() -> ReciprocalEstimate:
    """The algorithm ``ReciprocalEstimate``: PyTorch's bfloat16 ``reciprocal`` on a Linux ARM CPU."""
    return ReciprocalEstimate()


__all__ = ["divide", "divide_held_scalar", "reciprocal", "reciprocal_estimate", "ReciprocalEstimate"]
