"""``sqrt`` and ``rsqrt`` (category ``elementary.power``), and the algorithms ``rsqrt_direct`` and ``sqrt_polar``.

Each element is the exact value rounded once, decided by integers: one integer square root and
whether it is exact fix the rounding in every mode (``proofs/foundations.md``, Lemma R). The
tolerance is the exact worst case over the model's implementations: for ``sqrt`` the values a
library square root within ``ulps`` may return in the compute format (``proofs/sqrt.md``), and for
``rsqrt`` that square root and then a rounded reciprocal (``proofs/rsqrt.md``). A complex value's
parts are nested square roots, rounded by two integer square roots, and their bounds are proven
upper bounds from the steps of the method the C libraries share.
"""

from __future__ import annotations

import functools
import math
from fractions import Fraction

from .. import _native
from .._array import Array
from .._fenv import ieee
from ..algorithm import Algorithm, ErrorModel
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, Uses, register
from ..convert import asarray
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, _part_format, float32, float64, get_format, uint8
from ..result import Bounds, Result, check_standard, check_ulps
from ._operands import Operand, grad_operand, operand
from ._product_core import combined
from ._rounding import bound_precision, compute_format, encode_options, output_format, tolerance_ulps
from .any_of import _widest
from .divide import _quotient
from .elementwise import multiply

_ULPS = Fraction(1, 2)  # a correctly rounded square root, as IEEE 754 requires
_HYPOT_ULPS = Fraction(3, 2)  # the modulus inside a complex square root: one step from the correctly rounded value

register(
    OpSpec(
        "sqrt",
        boundaries={"root": Boundary("function", "sqrt(z): one library square root per element; for a complex z a hypot, a sum, a square root "
                                                 "and a division")},
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "sqrt.backward",
        boundaries={
            "grad_z": {
                "root": Uses("sqrt", "the forward's square root"),
                "quotient": Uses("divide", "grad / (2 * root)"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)

register(
    OpSpec(
        "rsqrt",
        boundaries={
            "root": Uses("sqrt", "sqrt(x): one library square root per element"),
            "reciprocal": Boundary("round", "1 / root; for a complex x the division of 1 by the root by Smith's method"),
        },
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "rsqrt.backward",
        boundaries={
            "grad_x": {
                "result": Uses("rsqrt", "the forward's result"),
                "cube": Boundary("round", "result * result, then times result: two products"),
                "product": Boundary("round", "(-0.5 * grad) * cube"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)

_TILE = 1 << 16  # elements per call into the C, each on a worker
_SQRT, _RSQRT, _RSQRT_DIRECT, _SQRT_POLAR = range(4)  # the model, as the C numbers them


def _data(array: Array) -> tuple:
    """An array's bytes, its layout and whether they are big-endian, as the C reads them."""
    return bytes(array.buffer), array.dtype._layout, array.byteorder == "big"


def _stored(*operands: Operand, arguments: tuple) -> list:
    """The operands' radii (bytes and byte order, or None) and then their marks, as the C takes them."""
    packed = []
    for X in operands:
        radius = X.radius(*arguments)
        packed += [None, False] if radius is None else [bytes(radius.buffer), radius.byteorder == "big"]
    for X in operands:
        marks = X.marks(*arguments)
        packed.append(None if marks is None else bytes(marks))
    return packed


def _input(op: str, z) -> tuple:
    """The input as an operand (a bool array as the integers 0 and 1), its format, and the format
    an integer input is converted to first in the model, or None."""
    Z = operand(z)
    fmt = Z.array.dtype
    if fmt.kind == "complex":
        return Z, fmt, None
    if fmt.kind == "bool":
        Z = Operand(asarray(Z.array, uint8))
    integer = fmt.kind in ("int", "bool")
    return Z, (float32 if integer else fmt), (float32 if integer else None)


def _result(op: str, name: str, G: Operand | None, Z: Operand, base: Format, held, out: Format, rounding, overflow, workers, backward,
            model: int = _SQRT, default_ulps=None) -> Result:
    """The result of sqrt, or of rsqrt (``model`` ``_RSQRT``, or ``_RSQRT_DIRECT`` for the one-step
    algorithm's bounds), for the input ``Z`` (``G`` None), or its backward's for the gradient
    ``G``. ``default_ulps`` gives the library function's default ``ulps`` for a compute format."""
    function = _SQRT if model == _SQRT else _RSQRT  # the value: the bounds' model does not change the reference
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    shape = Z.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    zd = _data(Z.array)
    gd = (None, None, False) if G is None else _data(G.array)
    held_layout = None if held is None else held._layout
    found = _native.run([functools.partial(_native.root_reference, function, *gd, *zd, out._layout, *codes, i0, i1) for i0, i1 in tiles], workers)
    encodings, flags, midpoints = _native.joined(found, 3)
    rounded = Array(out, shape, encodings)
    operands = (Z,) if G is None else (G, Z)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, base)
        u = tolerance_ulps(ulps, _ULPS if default_ulps is None else default_ulps(C))
        stored = _stored(*operands, arguments=(compute, ulps, flush, standard, workers))
        if G is None:
            stored = [None, False, *stored[:2], None, stored[2]]
        w = bound_precision(C, out)
        calls = [functools.partial(_native.root_bounds, model, *gd, *zd, *stored, C._layout, held_layout, flush, u.numerator, u.denominator, out._layout,
                                   float64._layout, *codes, encodings, w, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        return {name: Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if model == _RSQRT_DIRECT:
            raise NotImplementedError("rsqrt_direct has no normal answer: a one-step function fixes no rounding sequence")
        C = compute_format(compute, base)
        zn = _data(Z.normal(compute, flush, workers))
        gn = gd if G is None else _data(G.normal(compute, flush, workers))
        calls = [functools.partial(_native.root_normal, model, *gn, *zn, C._layout, held_layout, flush, out._layout, *codes, i0, i1) for i0, i1 in tiles]
        return {name: Array(out, shape, b"".join(_native.run(calls, workers)))}

    return Result(op, "correctly_rounded", {name: rounded}, {name: ExactArray._from_storage(shape, 1, flags, midpoints)}, tolerance, backward, normal)


def _complex_data(array: Array) -> tuple:
    """A complex array's bytes, its parts' layout and whether they are big-endian."""
    return bytes(array.buffer), _part_format(array.dtype)._layout, array.byteorder == "big"


def _complex_ulps(model: int, compute: Format) -> tuple:
    """The default ``ulps`` of a complex model's library functions in a compute format: the
    hypot, the square root, and for the polar method atan2 and then cos and sin."""
    if model != _SQRT_POLAR:
        return _HYPOT_ULPS, _ULPS, _ULPS, _ULPS
    wide = Fraction(7, 2) if compute.precision <= float32.precision else Fraction(5, 2)
    return wide, _ULPS, wide, Fraction(5, 2)


def _complex_output(op: str, dtype, fmt: Format) -> Format:
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "complex":
        raise TypeError(f"{op}'s output dtype must be a complex format for a complex input, got {out.name}")
    return out


def _complex_result(op: str, Z: Operand, out: Format, rounding, overflow, workers, backward, model: int, given_ulps=None) -> Result:
    """The result of sqrt or rsqrt for a complex input ``Z`` (``proofs/sqrt.md`` and
    ``proofs/rsqrt.md``, Complex inputs); ``model`` ``_SQRT_POLAR`` gives the polar method's
    bounds around sqrt's reference, with an algorithm's own ``given_ulps`` for every function."""
    function = _RSQRT if model == _RSQRT else _SQRT
    part = _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    shape = Z.array.shape
    count = math.prod(shape)
    tiles = _native.tiles(count, _TILE)
    zd = _complex_data(Z.array)
    found = _native.run([functools.partial(_native.complex_root_reference, function, None, None, False, *zd, part._layout, *codes, i0, i1)
                         for i0, i1 in tiles], workers)
    encodings, flags, midpoints = _native.joined(found, 3)
    rounded = Array(out, shape, encodings)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, Z.array.dtype)
        chosen = given_ulps if ulps is None else ulps
        units = _complex_ulps(model, C) if chosen is None else (check_ulps(chosen),) * 4
        radii, marks = _stored(Z, arguments=(compute, ulps, flush, standard, workers))[:2], Z.marks(compute, ulps, flush, standard, workers)
        if Z._bounds is not None and radii[0] is None:
            # an earlier result whose values are all exact: zero radii, which tell the C that a zero's sign bit is not known
            radii = [bytes(16 * count), False]
        w = bound_precision(C, part)
        fractions = tuple(n for u in units for n in (u.numerator, u.denominator))
        calls = [functools.partial(_native.complex_root_bounds, model, *zd, *radii, None if marks is None else bytes(marks), C._layout, flush, fractions,
                                   part._layout, float64._layout, *codes, encodings, w, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        n = (2 * count,)
        return {"y": Bounds(Array(float64, n, tols), Array(part, n, lows), Array(part, n, highs), Array(uint8, n, set_flags)).paired(out, shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if model == _SQRT_POLAR:
            raise NotImplementedError("sqrt_polar has no normal answer: its library functions fix no rounding sequence")
        C = compute_format(compute, Z.array.dtype)
        zn = _complex_data(Z.normal(compute, flush, workers))
        calls = [functools.partial(_native.complex_root_normal, function, *zn, C._layout, flush, part._layout, *codes, i0, i1) for i0, i1 in tiles]
        return {"y": Array(out, shape, b"".join(_native.run(calls, workers)))}

    return Result(op, "correctly_rounded", {"y": rounded}, {"y": ExactArray._from_storage(shape, 2, flags, midpoints)}, tolerance, backward, normal)


def _complex_gradient(op: str, name: str, z, grad, dtype, rounding, overflow, workers, model: int, given_ulps=None) -> Result:
    """The gradient of sqrt or rsqrt for a complex input: each part the exact value rounded once,
    with the bounds of PyTorch's formula computed step by step on the forward's result, each step
    an operation of this library (``proofs/sqrt.md`` and ``proofs/rsqrt.md``, The backward)."""
    Z = operand(z)
    fmt = Z.array.dtype
    function = _RSQRT if model == _RSQRT else _SQRT
    G = grad_operand(op, grad, Z.array.shape, fmt)
    out = output_format(dtype, fmt)
    part = _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    shape = Z.array.shape
    size = math.prod(shape)
    found = _native.run([functools.partial(_native.complex_root_reference, function, *_complex_data(G.array), *_complex_data(Z.array), part._layout,
                                           *codes, i0, i1) for i0, i1 in _native.tiles(size, _TILE)], workers)
    encodings, flags, midpoints = _native.joined(found, 3)
    rounded = Array(out, shape, encodings)
    steps = []

    def chain() -> Result:
        """PyTorch's formula, step by step; built when a tolerance or the normal answer is first asked for."""
        if steps:
            return steps[0]
        forward = _complex_result(op, Z, fmt, Rounding.NEAREST_EVEN, None, workers, None, model, given_ulps)
        last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)

        def conj(r):
            return operand(r).take(range(size), shape, conjugate=True)

        if function == _SQRT:
            # grad / (2 * conj(result))
            steps.append(_quotient("divide", G, multiply(conj(forward), 2.0, workers=workers), **last))
        else:
            # (-0.5 * grad) * conj((result * result) * result)
            cube = multiply(multiply(forward, forward, workers=workers), forward, workers=workers)
            steps.append(multiply(multiply(G, -0.5, workers=workers), conj(cube), **last))
        return steps[0]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        # the chain's range, measured from this gradient's own reference (Lemma 3)
        return {"g": _widest(rounded, [chain()._bounds_of(compute, ulps, flush, standard, workers)])}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"g": chain().normal(compute, flush_to_zero=flush, workers=workers)}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": ExactArray._from_storage(shape, 2, flags, midpoints)}, tolerance, None,
                   normal)
    return combined(f"{op}.backward", {name: inner})


def _is_complex(z) -> bool:
    return operand(z).array.dtype.kind == "complex"


@ieee
def _sqrt_backward(z, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """The gradient of ``sqrt(z)`` for the output gradient ``grad``.

    ``grad_z = grad / (2 * sqrt(z))``, in ``z``'s shape and dtype: each element is the exact
    value rounded once. ``tolerance()`` bounds PyTorch's formula computed in the compute
    format, ``grad / (2 * result)`` with ``result`` the square root as the forward's model
    gives it: the root rounded, doubled (exact), and the division rounded. PyTorch divides by
    the forward's stored output, which is rounded to the dtype: for a dtype narrower than the
    compute format, check it with ``tolerance(compute=dtype)``. Where ``z`` is zero the
    derivative does not exist, and the value is that formula's by IEEE rules on exact values,
    with ``sqrt(-0) = -0``: an infinity of ``grad``'s sign at +0 and of the other sign at -0,
    and NaN where ``grad`` is zero. Integer inputs have no gradient. ``grad`` must have
    ``z``'s shape.

    For a complex ``z`` the gradient is ``grad / (2 * conj(sqrt(z)))``, each part the exact
    value rounded once, and ``tolerance()`` bounds that division by Smith's method on the
    forward's result, as ``divide`` bounds a quotient whose divisor is an earlier result.
    Where ``z`` is zero or a part is not finite, the value is that formula's by IEEE rules on
    exact values.
    """
    if _is_complex(z):
        return _complex_gradient("sqrt", "grad_z", z, grad, dtype, rounding, overflow, workers, _SQRT)
    Z, base, _ = _input("sqrt", z)
    G = grad_operand("sqrt", grad, Z.array.shape, Z.array.dtype)
    out = output_format(dtype, Z.array.dtype)
    inner = _result("sqrt.backward", "g", G, Z, base, None, out, rounding, overflow, workers, None)
    return combined("sqrt.backward", {"grad_z": inner})


@ieee
def sqrt(z, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """The square root, elementwise: the exact root rounded once.

    Each output element is the exact square root rounded once to ``dtype`` (default: the
    input's format), a floating-point format. Integer and bool inputs give float32 unless
    ``dtype`` says otherwise, as PyTorch gives; the reference is the root of the integer
    itself, and the tolerance covers an implementation that converts it to float32 first.
    Special values follow IEEE 754: ``sqrt(-0)`` is -0, the root of a negative value is NaN,
    and ``sqrt(inf)`` is inf.

    ``tolerance()`` bounds an implementation whose square root is within ``ulps`` units in the
    last place of the exact root in the compute format (default 1/2: correctly rounded, as
    IEEE 754 requires), then rounded to the output. It is the exact worst case, and 0 where
    the compute format is the output format: a correctly rounding square root has no
    freedom. ``tolerance(ulps=1)`` accepts either value next to the exact root. ``z`` may
    also be an earlier result, as ``Result`` describes. Proof: ``proofs/sqrt.md``.

    A complex ``z`` gives the principal square root, each part the exact value rounded once:
    the real part is never negative, and on the negative real axis the imaginary part has the
    sign of ``z``'s (``sqrt(-4+0j)`` is ``2j`` and ``sqrt(-4-0j)`` is ``-2j``). Special values
    are C99's. ``tolerance()`` bounds the method the C libraries share: a hypot within 3/2
    ``ulps``, a sum, a square root and a division, each rounded in the compute format. Each
    part is bounded in units of its own last place, however small it is beside the other. An
    implementation by the polar method, as CUDA's is, is ``sqrt_polar``.
    """
    Z, base, held = _input("sqrt", z)
    source = operand(z)

    def backward(grad, **options):
        return _sqrt_backward(source, grad, **options)

    if base.kind == "complex":
        return _complex_result("sqrt", Z, _complex_output("sqrt", dtype, base), rounding, overflow, workers, backward, _SQRT)
    out = get_format(dtype) if dtype is not None else base
    if out.kind != "float":
        raise TypeError(f"sqrt's output dtype must be a floating-point format, got {out.name}")

    return _result("sqrt", "y", None, Z, base, held, out, rounding, overflow, workers, backward)


sqrt.backward = _sqrt_backward


def _rsqrt_gradient(x, grad, dtype, rounding, overflow, workers, model: int = _RSQRT, default_ulps=None) -> Result:
    if _is_complex(x):
        if model != _RSQRT:
            raise TypeError("rsqrt_direct supports real inputs, not complex ones")
        return _complex_gradient("rsqrt", "grad_x", x, grad, dtype, rounding, overflow, workers, _RSQRT)
    X, base, _ = _input("rsqrt", x)
    G = grad_operand("rsqrt", grad, X.array.shape, X.array.dtype)
    out = output_format(dtype, X.array.dtype)
    inner = _result("rsqrt.backward", "g", G, X, base, None, out, rounding, overflow, workers, None, model, default_ulps)
    return combined("rsqrt.backward", {"grad_x": inner})


def _rsqrt_forward(x, dtype, rounding, overflow, workers, model: int = _RSQRT, default_ulps=None) -> Result:
    X, base, held = _input("rsqrt", x)
    source = operand(x)

    def backward(grad, **options):
        return _rsqrt_backward(source, grad, **options)

    if base.kind == "complex":
        if model != _RSQRT:
            raise TypeError("rsqrt_direct supports real inputs, not complex ones")
        return _complex_result("rsqrt", X, _complex_output("rsqrt", dtype, base), rounding, overflow, workers, backward, _RSQRT)
    out = get_format(dtype) if dtype is not None else base
    if out.kind != "float":
        raise TypeError(f"rsqrt's output dtype must be a floating-point format, got {out.name}")

    return _result("rsqrt", "y", None, X, base, held, out, rounding, overflow, workers, backward if model == _RSQRT else None, model, default_ulps)


@ieee
def _rsqrt_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """The gradient of ``rsqrt(x)`` for the output gradient ``grad``.

    ``grad_x = -grad / (2 * x * sqrt(x))``, in ``x``'s shape and dtype: each element is the
    exact value rounded once. ``tolerance()`` bounds PyTorch's formula computed in the compute
    format, ``(-0.5 * grad) * result**3`` with ``result`` as the forward's model gives it and
    the cube as two rounded products. PyTorch cubes the forward's stored output, which is
    rounded to the dtype: for a dtype narrower than the compute format, check it with
    ``tolerance(compute=dtype)``. Where ``x`` is zero the derivative does not exist, and the
    value is that formula's by IEEE rules on exact values, with ``rsqrt(-0) = -inf``: an
    infinity of the sign opposite to ``grad``'s at +0 and of ``grad``'s sign at -0, and NaN
    where ``grad`` is zero. Integer inputs have no gradient. ``grad`` must have ``x``'s shape.

    For a complex ``x`` the gradient is ``-grad / (2 * conj(x) * conj(sqrt(x)))``, each part
    the exact value rounded once, and ``tolerance()`` bounds PyTorch's formula
    ``(-0.5 * grad) * conj((result * result) * result)`` as complex products of this library
    on the forward's result.
    """
    return _rsqrt_gradient(x, grad, dtype, rounding, overflow, workers)


@ieee
def rsqrt(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """The reciprocal square root ``1 / sqrt(x)``, elementwise: the exact value rounded once.

    Each output element is the exact value rounded once to ``dtype`` (default: the input's
    format), a floating-point format. Integer and bool inputs give float32 unless ``dtype``
    says otherwise, as PyTorch gives. Special values follow IEEE 754 for ``1 / sqrt(x)``:
    ``rsqrt(+0)`` is inf, ``rsqrt(-0)`` is -inf, ``rsqrt(inf)`` is 0, and the value at a
    negative ``x`` is NaN.

    ``tolerance()`` bounds PyTorch's CPU method, two steps in the compute format: a square
    root within ``ulps`` units in the last place (default 1/2: correctly rounded), then its
    reciprocal, rounded, then the rounding to the output. It is the exact worst case, and
    the correctly rounded ``1 / sqrt(x)`` is always inside it. An implementation that
    computes ``1 / sqrt(x)`` with one function, as CUDA does, is ``rsqrt_direct``. ``x``
    may also be an earlier result, as ``Result`` describes. Proof: ``proofs/rsqrt.md``.

    A complex ``x`` gives ``1 / sqrt(x)`` with the principal square root, each part the exact
    value rounded once. Where ``x`` is zero or a part is not finite the value is the complex
    reciprocal's of the square root's: ``rsqrt(0j)`` is ``inf+nanj``. ``tolerance()`` bounds
    PyTorch's CPU method: the complex square root as ``sqrt`` bounds it, then the division of
    1 by it by Smith's method, each step rounded in the compute format.
    """
    return _rsqrt_forward(x, dtype, rounding, overflow, workers)


rsqrt.backward = _rsqrt_backward


def _check(standard: str, ulps) -> None:
    """A query's ``standard`` and ``ulps``, checked before any work."""
    check_standard(standard)
    check_ulps(ulps)


class RsqrtDirect(Algorithm):
    """``rsqrt`` by one library function: a value of the compute format within ``ulps`` units in
    the last place of the exact ``1 / sqrt(x)``, then the rounding to the output
    (``proofs/rsqrt.md``, rsqrt_direct). ``ulps`` defaults to 5/2 for a compute format of
    float32's precision or less and to 3/2 for float64, NVIDIA's documented accuracy of CUDA's
    ``rsqrtf`` and ``rsqrt`` (2 and 1 units from the correctly rounded result); a query's own
    ``ulps`` replaces it. The bounds are measured from ``rsqrt``'s reference. The backward
    forms bound PyTorch's formula ``(-0.5 * grad) * result**3`` on this algorithm's result.
    Real, integer and bool inputs. No ``run()`` and no normal answer: a one-step function
    fixes no rounding sequence."""

    op = "rsqrt"
    name = "rsqrt_direct"

    def __init__(self, ulps=None) -> None:
        self.ulps = check_ulps(ulps)
        within = "5/2 ulps (3/2 in float64)" if self.ulps is None else f"{self.ulps} ulps"
        self.description = f"1 / sqrt(x) by one library function within {within} in the compute format, then the final rounding"

    def _default(self, compute: Format) -> Fraction:
        """The library function's ``ulps`` in the compute format."""
        if self.ulps is not None:
            return self.ulps
        return Fraction(5, 2) if compute.precision <= float32.precision else Fraction(3, 2)

    def error_model(self, compute: Format | str, dtype: Format | str | None = None) -> ErrorModel:
        """The bound for a compute format and an output format (default: the compute format):
        ``ulps`` units of the compute format and half a unit of the output format, each
        relative to ``|1 / sqrt(x)|``, with the subnormal ranges' units as the absolute term."""
        C = get_format(compute)
        O = C if dtype is None else get_format(dtype)
        u = self._default(C)
        relative = u * Fraction(2) ** (1 - C.precision) + Fraction(2) ** -O.precision
        absolute = u * Fraction(2) ** (C.emin - C.precision + 1) + Fraction(2) ** (O.emin - O.precision)
        return ErrorModel(relative, absolute, "|1 / sqrt(x)|")

    def _forward(self, x, dtype, rounding, overflow, workers) -> Result:
        return _rsqrt_forward(x, dtype, rounding, overflow, workers, _RSQRT_DIRECT, self._default)

    def _backward(self, x, grad, dtype, rounding, overflow, workers) -> Result:
        return _rsqrt_gradient(x, grad, dtype, rounding, overflow, workers, _RSQRT_DIRECT, self._default)["grad_x"]

    @ieee
    def tolerance(self, x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                  workers: int | None = None) -> Array:
        """Worst-case ``|output - rsqrt(x).rounded|`` per element over this algorithm's finite outputs, as
        ``Result.tolerance`` describes; the arguments are ``rsqrt``'s and ``Result.tolerance``'s."""
        _check(standard, ulps)
        return self._forward(x, dtype, rounding, overflow, workers).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                             workers=workers)

    @ieee
    def finite_range(self, x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                     compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                     workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output per element, as ``Result.finite_range`` describes; the arguments are
        ``tolerance``'s."""
        _check(standard, ulps)
        return self._forward(x, dtype, rounding, overflow, workers).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                                workers=workers)

    @ieee
    def may_be(self, kind: str, x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be``
        describes; the arguments after ``kind`` are ``tolerance``'s."""
        _check(standard, ulps)
        return self._forward(x, dtype, rounding, overflow, workers).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                          workers=workers)

    @ieee
    def covers(self, output, x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``'s value, as ``Result.covers`` describes; the arguments after
        ``output`` are ``tolerance``'s."""
        _check(standard, ulps)
        return self._forward(x, dtype, rounding, overflow, workers).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                          standard=standard, workers=workers)

    @ieee
    def backward_tolerance(self, x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                           overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                           standard: str = "normal", workers: int | None = None) -> Array:
        """Worst-case ``|output - rsqrt.backward(x, grad).rounded.grad_x|`` per element over the finite gradients of
        PyTorch's formula on this algorithm's result; the arguments are ``rsqrt.backward``'s and
        ``Result.tolerance``'s."""
        _check(standard, ulps)
        return self._backward(x, grad, dtype, rounding, overflow, workers).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                    standard=standard, workers=workers)

    @ieee
    def backward_finite_range(self, x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                              overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                              standard: str = "normal", workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite gradient per element; the arguments are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._backward(x, grad, dtype, rounding, overflow, workers).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                       standard=standard, workers=workers)

    @ieee
    def backward_may_be(self, kind: str, x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                        overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                        standard: str = "normal", workers: int | None = None) -> Array:
        """Where the gradient may be ``kind``; the arguments after ``kind`` are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._backward(x, grad, dtype, rounding, overflow, workers).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                 standard=standard, workers=workers)

    @ieee
    def backward_covers(self, output, x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                        overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                        standard: str = "normal", workers: int | None = None) -> Array:
        """Where the gradient can be ``output``'s value; the arguments after ``output`` are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._backward(x, grad, dtype, rounding, overflow, workers).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                 standard=standard, workers=workers)


def rsqrt_direct(ulps=None) -> RsqrtDirect:
    """The algorithm ``RsqrtDirect``: ``1 / sqrt(x)`` by one library function within ``ulps``."""
    return RsqrtDirect(ulps)


class SqrtPolar(Algorithm):
    """A complex ``sqrt`` by the polar method, as PyTorch's CUDA kernels compute it:
    ``r = sqrt(hypot(a, b))`` and ``th = atan2(b, a) / 2``, then ``r * cos(th)`` and
    ``r * sin(th)``, each library function within its ``ulps`` units in the last place in the
    compute format and each product rounded (``proofs/sqrt.md``, sqrt_polar). The defaults are
    NVIDIA's documented accuracies: hypot and atan2 within 7/2 for a compute format of
    float32's precision or less and 5/2 for float64, cos and sin within 5/2, and a correctly
    rounded square root; ``ulps``, here or in a query, replaces all of them. The bounds are
    measured from ``sqrt``'s reference. The smaller part is only as accurate as the larger:
    beside the negative real axis the real part can be off by many units of its own last
    place, and can be negative. Where a part of ``z`` is not finite the value is ``sqrt``'s
    own. The backward forms bound PyTorch's formula ``grad / (2 * conj(result))`` on this
    algorithm's result. Complex inputs only. No ``run()``, no normal answer and no error
    model: the library functions fix no rounding sequence, and the error depends on the
    angle."""

    op = "sqrt"
    name = "sqrt_polar"

    def __init__(self, ulps=None) -> None:
        self.ulps = check_ulps(ulps)
        within = "its documented ulps" if self.ulps is None else f"{self.ulps} ulps"
        self.description = f"complex sqrt as sqrt(hypot) times cos and sin of half of atan2, each function within {within} in the compute format"

    def _forward(self, z, dtype, rounding, overflow, workers) -> Result:
        Z = operand(z)
        fmt = Z.array.dtype
        if fmt.kind != "complex":
            raise TypeError(f"sqrt_polar supports complex inputs, not {fmt.name}")
        return _complex_result("sqrt", Z, _complex_output("sqrt", dtype, fmt), rounding, overflow, workers, None, _SQRT_POLAR, self.ulps)

    def _backward(self, z, grad, dtype, rounding, overflow, workers) -> Result:
        if not _is_complex(z):
            raise TypeError(f"sqrt_polar supports complex inputs, not {operand(z).array.dtype.name}")
        return _complex_gradient("sqrt", "grad_z", z, grad, dtype, rounding, overflow, workers, _SQRT_POLAR, self.ulps)["grad_z"]

    @ieee
    def tolerance(self, z, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                  workers: int | None = None) -> Array:
        """Worst-case ``|output - sqrt(z).rounded|`` per element over this algorithm's finite outputs, as
        ``Result.tolerance`` describes; the arguments are ``sqrt``'s and ``Result.tolerance``'s."""
        _check(standard, ulps)
        return self._forward(z, dtype, rounding, overflow, workers).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                             workers=workers)

    @ieee
    def finite_range(self, z, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                     compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                     workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output per element, as ``Result.finite_range`` describes; the arguments are
        ``tolerance``'s."""
        _check(standard, ulps)
        return self._forward(z, dtype, rounding, overflow, workers).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                                workers=workers)

    @ieee
    def may_be(self, kind: str, z, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be``
        describes; the arguments after ``kind`` are ``tolerance``'s."""
        _check(standard, ulps)
        return self._forward(z, dtype, rounding, overflow, workers).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                          workers=workers)

    @ieee
    def covers(self, output, z, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``'s value, as ``Result.covers`` describes; the arguments after
        ``output`` are ``tolerance``'s."""
        _check(standard, ulps)
        return self._forward(z, dtype, rounding, overflow, workers).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                          standard=standard, workers=workers)

    @ieee
    def backward_tolerance(self, z, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                           overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                           standard: str = "normal", workers: int | None = None) -> Array:
        """Worst-case ``|output - sqrt.backward(z, grad).rounded.grad_z|`` per element over the finite gradients of
        PyTorch's formula on this algorithm's result; the arguments are ``sqrt.backward``'s and
        ``Result.tolerance``'s."""
        _check(standard, ulps)
        return self._backward(z, grad, dtype, rounding, overflow, workers).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                    standard=standard, workers=workers)

    @ieee
    def backward_finite_range(self, z, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                              overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                              standard: str = "normal", workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite gradient per element; the arguments are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._backward(z, grad, dtype, rounding, overflow, workers).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                       standard=standard, workers=workers)

    @ieee
    def backward_may_be(self, kind: str, z, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                        overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                        standard: str = "normal", workers: int | None = None) -> Array:
        """Where the gradient may be ``kind``; the arguments after ``kind`` are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._backward(z, grad, dtype, rounding, overflow, workers).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                 standard=standard, workers=workers)

    @ieee
    def backward_covers(self, output, z, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                        overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                        standard: str = "normal", workers: int | None = None) -> Array:
        """Where the gradient can be ``output``'s value; the arguments after ``output`` are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._backward(z, grad, dtype, rounding, overflow, workers).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                 standard=standard, workers=workers)




def sqrt_polar(ulps=None) -> SqrtPolar:
    """The algorithm ``SqrtPolar``: a complex ``sqrt`` by the polar method, each library function within its ``ulps``."""
    return SqrtPolar(ulps)


__all__ = ["sqrt", "rsqrt", "rsqrt_direct", "RsqrtDirect", "sqrt_polar", "SqrtPolar"]
