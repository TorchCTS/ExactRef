"""``exp``, ``expm1``, ``log`` and ``log1p`` (category ``elementary.exp_log``), ``tanh``
(``elementary.hyperbolic``) and ``sigmoid`` (``elementary.logistic``).

Each element is the exact value rounded once. The values are transcendental except at the
functions' exact cases (``exp(0) = 1``, ``log(1) = 0``, ``expm1(0) = 0``, ``log1p(0) = 0``) and special values, so none lies where a
rounding changes: each is rounded from an enclosure refined until the rounding is certain
(``proofs/exp.md``, ``proofs/log.md``, ``proofs/expm1.md``, ``proofs/log1p.md``,
``proofs/tanh.md``). ``sigmoid``'s model is three steps, an exponential, a sum and a reciprocal
(``proofs/sigmoid.md``). The tolerance is the exact worst case over the model's
implementations: the values a library function within ``ulps`` units in the last place of the
exact value may return in the compute format, then rounded to the output.
"""

from __future__ import annotations

import functools
import math
import operator
from fractions import Fraction

from .. import _native
from .._array import Array
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, Uses, default_compute, register
from ..convert import asarray
from ..errors import ReferenceUnavailableError
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, _part_format, float32, float64, get_format, uint8
from ..result import Bounds, Result, check_ulps
from ._operands import Operand, grad_operand, operand
from ._paths import ElementwiseAlgorithm
from ._product_core import combined
from ._rounding import MAX_PRECISION, bound_precision, compute_format, encode_options, output_format, tolerance_ulps
from ._shapes import unravel
from .any_of import _widest
from .divide import _quotient
from .elementwise import add, multiply, subtract
from .gemm import gemm

# Each library function's default ``ulps``: what a careful library meets. The functions PyTorch's CPU kernels
# call are within 1 unit in the last place on every float32 value, but for log1p below 2**-125 in magnitude,
# where a quarter of the inputs give the value one step from x on the side away from the exact value: 1 unit
# and less than 2**-100 more. The operations that call these functions inside their models read their defaults here.
_ONE_STEP = Fraction(10001, 10000)
# tanh: SLEEF's documented bound; its results one step from x next to zero are 1.00000002 units off.
DEFAULT_ULPS = {"exp": Fraction(1), "expm1": Fraction(1), "log": Fraction(1), "log1p": _ONE_STEP, "tanh": _ONE_STEP, "erf": Fraction(1),
                "erfc": Fraction(1), "erfcx": Fraction(1), "log_gamma": Fraction(1), "digamma": Fraction(1), "polygamma": Fraction(1)}
DEFAULT_ULPS["sigmoid"] = DEFAULT_ULPS["exp"]  # its library function is the exponential
# the real functions inside the complex kernels, and a correctly rounded square root
DEFAULT_ULPS.update({name: Fraction(1) for name in ("cos", "sin", "tan", "sinh", "cosh", "hypot", "atan2")})
DEFAULT_ULPS["sqrt"] = Fraction(1, 2)
# the complex models' library functions, in the order the C numbers them
_LIBRARY = ("exp", "expm1", "log", "log1p", "cos", "sin", "tan", "sinh", "cosh", "tanh", "hypot", "atan2", "sqrt")

_CODES = {"exp": 0, "log": 1, "expm1": 2, "log1p": 3, "tanh": 4, "sigmoid": 5, "erf": 6, "erfc": 7, "erfcx": 8, "log_gamma": 9,
          "digamma": 10, "sin": 11, "cos": 12}  # the function, as the C numbers it; polygamma(n) for n >= 1 is _PSI_BASE + n
_PSI_BASE = 200
_TILE = 1 << 14  # elements per call into the C, each on a worker

register(
    OpSpec(
        "exp",
        boundaries={"function": Boundary("function", "exp(x): one library exponential per element")},
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "exp.backward",
        boundaries={
            "grad_x": {
                "result": Uses("exp", "the forward's result"),
                "product": Uses("multiply", "grad * result"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)
register(
    OpSpec(
        "log",
        boundaries={"function": Boundary("function", "log(x): one library logarithm per element")},
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "log.backward",
        boundaries={"grad_x": {"quotient": Uses("divide", "grad / x")}},
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)
register(
    OpSpec(
        "expm1",
        boundaries={"function": Boundary("function", "expm1(x): one library function per element")},
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "expm1.backward",
        boundaries={
            "grad_x": {
                "result": Uses("expm1", "the forward's result"),
                "sum": Uses("add", "result + 1"),
                "product": Uses("multiply", "grad * (result + 1)"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)
register(
    OpSpec(
        "log1p",
        boundaries={"function": Boundary("function", "log1p(x): one library function per element")},
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "log1p.backward",
        boundaries={
            "grad_x": {
                "sum": Uses("add", "x + 1"),
                "quotient": Uses("divide", "grad / (x + 1)"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)
register(
    OpSpec(
        "tanh",
        boundaries={"function": Boundary("function", "tanh(x): one library function per element")},
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "tanh.backward",
        boundaries={
            "grad_x": {
                "result": Uses("tanh", "the forward's result"),
                "factor": Boundary("round", "1 - result * result: the product fused into the difference, or rounded first"),
                "product": Uses("multiply", "grad * factor"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)
register(
    OpSpec(
        "sigmoid",
        boundaries={
            "exponential": Uses("exp", "exp(-x): one library exponential per element"),
            "sum": Boundary("round", "1 + exponential"),
            "reciprocal": Boundary("round", "1 / sum"),
        },
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "sigmoid.backward",
        boundaries={
            "grad_x": {
                "result": Uses("sigmoid", "the forward's result"),
                "difference": Uses("subtract", "1 - result"),
                "first": Uses("multiply", "grad * difference"),
                "product": Uses("multiply", "first * result"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _data(array: Array) -> tuple:
    """An array's bytes, its layout and whether they are big-endian, as the C reads them."""
    return bytes(array.buffer), array.dtype._layout, array.byteorder == "big"


def _input(op: str, x) -> tuple:
    """The input as an operand (a bool array as the integers 0 and 1), the format its model
    starts from, and the format an integer input is converted to first in the model, or None."""
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind == "complex":
        return X, fmt, None
    if fmt.kind == "bool":
        X = Operand(asarray(X.array, uint8))
    integer = fmt.kind in ("int", "bool")
    return X, (float32 if integer else fmt), (float32 if integer else None)


def _decided(found: list, op: str, shape: tuple) -> list:
    """The tiles' results, or ``ReferenceUnavailableError`` naming the first element whose
    enclosure the precision cap left on both sides of a rounding boundary."""
    for tile in found:
        if isinstance(tile, int):
            raise ReferenceUnavailableError(f"{op} element {unravel(tile, shape)} could not be rounded with certainty within {MAX_PRECISION} bits")
    return found


def _reference(op: str, function: str, G: Operand | None, X: Operand, out: Format, rounding, overflow, workers, code: int | None = None) -> tuple:
    """The rounded array, its bytes and the exact entries of ``function`` of ``X``, or with ``G``
    of the gradient ``G * function(X)``; ``code`` the function's C number where ``function`` has none of its own."""
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    shape = X.array.shape
    gd = (None, None, False) if G is None else _data(G.array)
    calls = [functools.partial(_native.function_reference, _CODES[function] if code is None else code, *gd, *_data(X.array), out._layout, *codes, MAX_PRECISION, i0, i1)
             for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), op, shape), 3)
    return Array(out, shape, encodings), encodings, ExactArray._from_storage(shape, 1, flags, midpoints), codes


def _function_bounds(op: str, code: int, X: Operand, base: Format, held_layout, out: Format, codes: tuple, encodings: bytes, arguments: tuple,
                     given_ulps=None) -> Bounds:
    """The bounds of the function ``op`` (C number ``code``) of ``X`` for one query's arguments (compute, ulps, flush,
    standard, workers), measured from the reference ``encodings`` (out's, with the rounding and overflow ``codes``)."""
    compute, ulps, flush, standard, workers = arguments
    shape = X.array.shape
    C = compute_format(compute, base)
    u = tolerance_ulps(given_ulps if ulps is None else ulps, DEFAULT_ULPS[op])
    radius, marks = X.radius(*arguments), X.marks(*arguments)
    stored = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
    w = bound_precision(C, out)
    calls = [functools.partial(_native.function_bounds, code, *_data(X.array), *stored, None if marks is None else bytes(marks), C._layout, held_layout, flush,
                               u.numerator, u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1)
             for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
    tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), op, shape), 4)
    return Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))


def _bounds_from(op: str, X: Operand, out: Format, reference: Array, arguments: tuple, given_ulps=None) -> Bounds:
    """The bounds of ``op`` (exp or tanh) of a float operand ``X`` in ``out`` (rounding to nearest even, IEEE overflow)
    for one query's arguments, measured from ``reference`` (out's values) in place of op's own reference at X. Where
    both references are finite the ends and the flags are the same either way: only the tolerance is measured from the
    reference."""
    options = encode_options(out, Rounding.NEAREST_EVEN, None)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    return _function_bounds(op, _CODES[op], X, X.array.dtype, None, out, codes, bytes(reference.buffer), arguments, given_ulps)


def _result(op: str, X: Operand, base: Format, held, out: Format, rounding, overflow, workers, backward, code: int | None = None,
            given_ulps=None) -> Result:
    """The result of the function ``op`` (C number ``code`` where ``op`` has none of its own) for the input ``X``, its library
    function within the query's ``ulps`` or, where the query gives none, an algorithm's ``given_ulps``."""
    code = _CODES[op] if code is None else code
    rounded, encodings, exact, codes = _reference(op, op, None, X, out, rounding, overflow, workers, code)
    shape = X.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    held_layout = None if held is None else held._layout

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {"y": _function_bounds(op, code, X, base, held_layout, out, codes, encodings, (compute, ulps, flush, standard, workers), given_ulps)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, base)
        xn = _data(X.normal(compute, flush, workers))
        calls = [functools.partial(_native.function_normal, code, *xn, C._layout, held_layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {"y": Array(out, shape, b"".join(_decided(_native.run(calls, workers), op, shape)))}

    return Result(op, "correctly_rounded", {"y": rounded}, {"y": exact}, tolerance, backward, normal)


def _complex_data(array: Array) -> tuple:
    """A complex array's bytes, its parts' layout and whether they are big-endian."""
    return bytes(array.buffer), _part_format(array.dtype)._layout, array.byteorder == "big"


def _complex_result(op: str, Z: Operand, out: Format, rounding, overflow, workers, backward, method: int = 0, given_ulps=None) -> Result:
    """The result of the function ``op`` for a complex input ``Z``: each part the exact value
    rounded once, with the bounds of the sequence ``method`` numbers (0: the standard one), every
    real library function in it within its own ``ulps`` (or an algorithm's ``given_ulps``)."""
    part = _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    shape = Z.array.shape
    count = math.prod(shape)
    tiles = _native.tiles(count, _TILE)
    zd = _complex_data(Z.array)
    calls = [functools.partial(_native.complex_function_reference, _CODES[op], *zd, part._layout, *codes, MAX_PRECISION, i0, i1) for i0, i1 in tiles]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), op, shape), 3)
    rounded = Array(out, shape, encodings)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, Z.array.dtype)
        chosen = given_ulps if ulps is None else ulps
        units = [DEFAULT_ULPS[name] if chosen is None else check_ulps(chosen) for name in _LIBRARY]
        arguments = (compute, ulps, flush, standard, workers)
        radius, marks = Z.radius(*arguments), Z.marks(*arguments)
        radii = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
        if Z._bounds is not None and radius is None:
            # an earlier result whose values are all exact: zero radii, which tell the C that a zero's sign bit is not known
            radii = (bytes(16 * count), False)
        w = bound_precision(C, part)
        fractions = tuple(n for u in units for n in (u.numerator, u.denominator))
        calls = [functools.partial(_native.complex_function_bounds, _CODES[op], method, *zd, *radii, None if marks is None else bytes(marks), C._layout, flush,
                                   fractions, part._layout, float64._layout, *codes, encodings, w, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        n = (2 * count,)
        return {"y": Bounds(Array(float64, n, tols), Array(part, n, lows), Array(part, n, highs), Array(uint8, n, set_flags)).paired(out, shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if method:
            raise NotImplementedError(f"a named {op} algorithm has no normal answer")
        C = compute_format(compute, Z.array.dtype)
        zn = _complex_data(Z.normal(compute, flush, workers))
        calls = [functools.partial(_native.complex_function_normal, _CODES[op], *zn, C._layout, flush, part._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {"y": Array(out, shape, b"".join(_decided(_native.run(calls, workers), op, shape)))}

    return Result(op, "correctly_rounded", {"y": rounded}, {"y": ExactArray._from_storage(shape, 2, flags, midpoints)}, tolerance, backward, normal)


def _forward(op: str, x, dtype, rounding, overflow, workers, backward, code: int | None = None, given_ulps=None) -> Result:
    X, base, held = _input(op, x)
    if base.kind == "complex":
        out = get_format(dtype) if dtype is not None else base
        if out.kind != "complex":
            raise TypeError(f"{op}'s output dtype must be a complex format for a complex input, got {out.name}")
        return _complex_result(op, X, out, rounding, overflow, workers, backward, 0, given_ulps)
    out = get_format(dtype) if dtype is not None else base
    if out.kind != "float":
        raise TypeError(f"{op}'s output dtype must be a floating-point format, got {out.name}")
    return _result(op, X, base, held, out, rounding, overflow, workers, backward, code, given_ulps)


def _gradient(op: str, x, grad, dtype, rounding, overflow, workers, formula, code: int | None = None, peak: bool | None = None) -> Result:
    """The gradient of the function ``op`` at ``x`` for the output gradient ``grad``: its own
    reference, with the bounds and the normal answer of PyTorch's formula computed step by step,
    each step an operation of this library. ``formula(G, X, fmt, wide, last)`` builds that chain, whose
    last step takes the options ``last``. A step before the last keeps its value in ``wide``, the
    default compute format, so that only a model rounding rounds it: PyTorch's kernels for the
    16-bit formats run a formula in float32 and round once, or round every step to the format,
    which ``compute=`` the format describes. With ``peak`` the formula reads the forward's stored
    result, and op's derivative is positive and monotone (``peak`` False) or even and largest at 0
    (True): the range also holds the exact gradient rounded once at every stored x and grad of
    their boxes (``_exact_over_boxes``)."""
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind == "complex":
        return _complex_gradient(op, x, grad, dtype, rounding, overflow, workers)
    G = grad_operand(op, grad, X.array.shape, fmt)
    out = output_format(dtype, fmt)
    rounded, _, exact, _ = _reference(f"{op}.backward", op, G, X, out, rounding, overflow, workers, code)
    steps = []

    def chain() -> Result:
        # built when a tolerance or the normal answer is first asked for
        if not steps:
            steps.append(formula(G, X, fmt, default_compute(fmt), dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)))
        return steps[0]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        # the chain's range, measured from this gradient's own reference (Lemma 3)
        arguments = (compute, ulps, flush, standard, workers)
        found = [chain()._bounds_of(*arguments)]
        if peak is not None:
            found += _exact_over_boxes(op, G, X, peak, rounded, out, rounding, overflow, code, arguments)
        return {"g": _widest(rounded, found, workers, hold=True)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"g": chain().normal(compute, flush_to_zero=flush, workers=workers)}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined(f"{op}.backward", {"grad_x": inner})


def _exact_over_boxes(op: str, G: Operand, X: Operand, peak: bool, rounded: Array, out: Format, rounding, overflow, code, arguments: tuple) -> list:
    """The exact gradient g f'(x) rounded once at every stored x and g of their boxes, where either is an earlier result
    and neither has the flag ANY, f' positive and monotone, or with ``peak`` even and largest at 0:
    linear in g and monotone in x on each side of 0, so its extremes lie at the boxes' ends (and at x = 0 inside x's
    box with ``peak``), and the rounding is monotone, so every such output lies in the hull of the references there,
    taken past an overflow to the format's largest value (``foundations.md``, A chain's range holds the reference). An
    infinity a flag names is one more corner, with the exact gradient there by IEEE rules (``_infinite_corners``), and
    no reach past the overflow from it; a NaN one gives NaN, which the chain's bounds flag. A list of those bounds,
    measured from ``rounded``, or none where both are exact values."""
    from .activation import _MINUS_FLAG, _PLUS_FLAG, _ends_of, _infinite_corners, _nonempty, _past_overflow, _picked, _sign_mask

    workers = arguments[-1]
    (x0, x1, _, usable_x, flags_x), (g0, g1, _, usable_g, flags_g) = _ends_of(X, arguments, infinities=True), _ends_of(G, arguments, infinities=True)
    if x0 is x1 and g0 is g1:
        return []
    n = len(usable_x)
    usable = int.from_bytes(usable_x, "little") & int.from_bytes(usable_g, "little")
    if not usable:
        return []
    plus = [int.from_bytes(f.translate(_PLUS_FLAG), "little") & usable for f in (flags_g, flags_x)]
    minus = [int.from_bytes(f.translate(_MINUS_FLAG), "little") & usable for f in (flags_g, flags_x)]
    found = []
    if any(plus) or any(minus):
        # an element with ANY, or an input with no value but NaN, takes its centre, whose reference is this gradient's own
        nonempty = _nonempty([(g0, g1), (x0, x1)], n)
        void = functools.reduce(operator.or_, (~m & ~(p | q) for m, p, q in zip(nonempty, plus, minus)))
        kept = (usable & ~void).to_bytes(n, "little")
        corners = _infinite_corners([(g0, g1), (x0, x1)], plus, minus, X.array.shape)
        found = [_reference(f"{op}.backward", op, Operand(_picked(kept, G.array, g)), Operand(_picked(kept, X.array, v)), out, rounding, overflow,
                            workers, code)[0] for g, v in corners]
        found = [_widest(c, [], workers, hold=True) for c in found]
    # 1 where both have a finite range (a NaN end: none, an exact value its own) and no flag but infinities
    finite = [bytes([1]) * n if low is high else _sign_mask(low, -math.inf) for low, high in ((x0, x1), (g0, g1))]
    clean = (usable & int.from_bytes(finite[0], "little") & int.from_bytes(finite[1], "little")).to_bytes(n, "little")
    if not clean.count(1):
        return [_widest(rounded, found, workers)] if found else []
    # an element with a flag takes its centre, whose reference is this gradient's own
    xs = [_picked(clean, X.array, e) for e in ([x0] if x0 is x1 else [x0, x1])]
    gs = [_picked(clean, G.array, e) for e in ([g0] if g0 is g1 else [g0, g1])]
    if peak:
        # 1 where x's box holds 0 strictly inside (2 from above_mask: below and above it)
        crossing = _native.above_mask(bytes(x0.buffer), bytes(x1.buffer), bytes(n), x0.dtype._layout, x0.byteorder == "big",
                                      bytes(asarray([0.0], x0.dtype).buffer), n).translate(bytes([0, 0, 1] + [0] * 253))
        inside = (int.from_bytes(crossing, "little") & int.from_bytes(clean, "little")).to_bytes(n, "little")
        if inside.count(1):
            xs.append(_picked(inside, X.array, Array.zeros(X.array.dtype, X.array.shape, byteorder=X.array.byteorder)))
    corners = [_reference(f"{op}.backward", op, Operand(g), Operand(v), out, rounding, overflow, workers, code)[0] for g in gs for v in xs]
    joined = _widest(rounded, [_widest(c, [], workers, hold=True) for c in corners], workers)
    return [_widest(rounded, [_past_overflow(rounded, joined, workers)] + found, workers)]


def _complex_gradient(op: str, x, grad, dtype, rounding, overflow, workers, method: int = 0, given_ulps=None) -> Result:
    """The gradient of the function ``op`` at a complex ``x``: each part the exact value rounded
    once, with the bounds of PyTorch's formula, grad times the conjugate of a factor, computed
    step by step on the forward's result (by ``method``), each step an operation of this library
    (the Complex inputs sections of the proofs, The backward)."""
    X = operand(x)
    fmt = X.array.dtype
    G = grad_operand(op, grad, X.array.shape, fmt)
    out = output_format(dtype, fmt)
    shape = X.array.shape
    size = math.prod(shape)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    def conj(r):
        return operand(r).take(range(size), shape, conjugate=True)

    if op == "log":
        # grad / conj(z): divide's own reference and bounds
        return combined("log.backward", {"grad_x": _quotient("divide", G, conj(X), **last)})
    part = _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    calls = [functools.partial(_native.complex_function_gradient_reference, _CODES[op], *_complex_data(G.array), *_complex_data(X.array), part._layout,
                               *codes, MAX_PRECISION, i0, i1) for i0, i1 in _native.tiles(size, _TILE)]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), f"{op}.backward", shape), 3)
    rounded = Array(out, shape, encodings)
    steps = []

    def chain() -> Result:
        # PyTorch's formula, step by step; built when a tolerance or the normal answer is first asked for
        if steps:
            return steps[0]
        if op == "log1p":
            steps.append(_quotient("divide", G, add(conj(X), 1.0, workers=workers), **last))
            return steps[0]
        # derivatives.yaml and BinaryOpsKernel.cpp: grad times conj(result), conj(result) + 1,
        # conj((1 - result) result), or conj(1 - result**2)
        result = _complex_result(op, X, fmt, Rounding.NEAREST_EVEN, None, workers, None, method, given_ulps)
        if op == "exp":
            steps.append(multiply(G, conj(result), **last))
        elif op in ("sin", "cos"):
            # grad * conj(cos(z)), grad * conj(-sin(z)): the other function's result as its forward gives it
            other = _complex_result("cos" if op == "sin" else "sin", X, fmt, Rounding.NEAREST_EVEN, None, workers, None, method, given_ulps)
            if op == "cos":
                from .divide import _negated  # -sin(z), both parts' signs flipped exactly, as PyTorch's -self.sin()

                other = _negated(operand(other))
            factor = conj(other)
            steps.append(multiply(G, factor, **last))
        elif op == "expm1":
            steps.append(multiply(G, add(conj(result), 1.0, workers=workers), **last))
        elif op == "sigmoid":
            steps.append(multiply(G, conj(multiply(subtract(1.0, result, workers=workers), result, workers=workers)), **last))
        else:
            steps.append(multiply(G, conj(subtract(1.0, multiply(result, result, workers=workers), workers=workers)), **last))
        return steps[0]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        # the chain's range, measured from this gradient's own reference (Lemma 3)
        return {"g": _widest(rounded, [chain()._bounds_of(compute, ulps, flush, standard, workers)], workers, hold=not method)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"g": chain().normal(compute, flush_to_zero=flush, workers=workers)}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": ExactArray._from_storage(shape, 2, flags, midpoints)}, tolerance, None,
                   normal)
    return combined(f"{op}.backward", {"grad_x": inner})


def _forward_result(op: str, X: Operand, fmt: Format, workers, code: int | None = None) -> Result:
    """The forward in the input's own format, as a gradient's formula reads it."""
    return _result(op, X, fmt, None, fmt, Rounding.NEAREST_EVEN, None, workers, None, code)


def _exp_formula(G: Operand, X: Operand, fmt: Format, wide: Format, last: dict) -> Result:
    """grad * result, the stored forward result read by its finite range: the product at the corners of the two
    ranges (``activation.py``'s ``_at_ends``; result is never below 0)."""
    from .activation import _at_ends

    result = _forward_result("exp", X, fmt, last["workers"])
    return _at_ends((result, G), lambda r, g: multiply(g, r, **last), product=True)


def _expm1_formula(G: Operand, X: Operand, fmt: Format, wide: Format, last: dict) -> Result:
    """grad * (result + 1), the stored forward result read by its finite range: the sum at its ends, then the product
    at the corners of the two ranges (``activation.py``'s ``_at_ends``)."""
    from .activation import _at_ends

    workers = last["workers"]
    result = _forward_result("expm1", X, fmt, workers)
    plus_one = _at_ends((result,), lambda r: add(r, 1.0, dtype=wide, workers=workers), rising=True)
    return _at_ends((plus_one, G), lambda s, g: multiply(g, s, **last), product=True)


@ieee
def _exp_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """The gradient of ``exp(x)`` for the output gradient ``grad``.

    ``grad_x = grad * exp(x)``, in ``x``'s shape and dtype: each element is the exact value
    rounded once. ``tolerance()`` bounds PyTorch's formula computed in the compute format,
    ``grad * result`` with ``result`` the exponential as the forward's model gives it: the
    library function's value, then the product rounded. For float16 and bfloat16 the default
    holds PyTorch's CPU autograd; CUDA's rounds every step to the dtype, which
    ``tolerance(compute=dtype)`` describes. Where ``x`` or ``grad`` is not finite,
    the value is that formula's by IEEE rules on exact values: an exact ``exp(x)`` is never a
    zero or an infinity for a finite ``x``, however far it lies outside the format. Integer
    inputs have no gradient. ``grad`` must have ``x``'s shape.
    """
    return _gradient("exp", x, grad, dtype, rounding, overflow, workers, _exp_formula, peak=False)


@ieee
def _expm1_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """The gradient of ``expm1(x)`` for the output gradient ``grad``.

    ``grad_x = grad * exp(x)``, in ``x``'s shape and dtype: each element is the exact value
    rounded once, as ``exp``'s gradient is. ``tolerance()`` bounds PyTorch's formula computed
    in the compute format, ``grad * (result + 1)`` with ``result`` as the forward's model gives
    it: the library function's value, the sum rounded, then the product rounded. Where ``x``
    or ``grad`` is not finite, the value is ``grad * exp(x)`` by IEEE rules on exact values.
    Integer inputs have no gradient. ``grad`` must have ``x``'s shape.
    """
    return _gradient("expm1", x, grad, dtype, rounding, overflow, workers, _expm1_formula, peak=False)


@ieee
def _log1p_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """The gradient of ``log1p(x)`` for the output gradient ``grad``.

    ``grad_x = grad / (1 + x)``, in ``x``'s shape and dtype: the exact quotient rounded once,
    ties included. ``tolerance()`` bounds PyTorch's formula computed in the compute format,
    ``grad / (x + 1)``: the sum rounded, then the division rounded. Where the derivative does
    not exist the value is that formula's by IEEE rules on exact values: the finite quotient
    for ``x`` below -1, and an infinity at -1 (NaN for a zero ``grad``). Integer inputs have
    no gradient. ``grad`` must have ``x``'s shape.
    """
    return _gradient("log1p", x, grad, dtype, rounding, overflow, workers,
                     lambda G, X, fmt, wide, last: _quotient("divide", G, add(X, 1.0, dtype=wide, workers=last["workers"]), **last))


@ieee
def exp(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """The exponential, elementwise: the exact ``e**x`` rounded once.

    Each output element is the exact exponential rounded once to ``dtype`` (default: the
    input's format), a floating-point format. Integer and bool inputs give float32 unless
    ``dtype`` says otherwise, as PyTorch gives; the reference is the exponential of the
    integer itself, and the tolerance covers an implementation that converts it to float32
    first. ``exp(0)`` is exactly 1; every other finite input gives a transcendental value,
    which is rounded from an enclosure refined until the rounding is certain
    (``ReferenceUnavailableError`` if a precision cap is reached first). ``exp(-inf)`` is +0
    and ``exp(inf)`` is inf.

    ``tolerance()`` bounds an implementation whose exponential is within ``ulps`` units in the
    last place of the exact value in the compute format (default 1), then rounded to the
    output. It is the exact worst case. ``x`` may also be an earlier result, as ``Result``
    describes. Proof: ``proofs/exp.md``.

    A complex ``x`` gives ``e**re * (cos(im) + i sin(im))``, each part the exact value rounded
    once; special values are C's (Annex G). ``tolerance()`` bounds the sequence PyTorch's Linux
    CPU kernel computes: a real ``exp``, ``cos`` and ``sin``, each within its ``ulps`` (default
    1), and two rounded products, with glibc's scaling where ``re`` passes ``t`` (88 in float32,
    709 in float64): ``cos`` and ``sin`` times ``exp(t)`` first, then ``exp(re - t)``. The
    Windows CPU kernel's, MSVC's, with ``e**re cos(im)`` and ``e**re sin(im)`` each one library
    routine, is ``exp_algorithm(fused=True)``, and MPS's ``exp_algorithm(products=True)``.
    ``normal()`` computes the standard sequence with
    each real library function correctly rounded and each step rounded to nearest, in the
    compute format.
    """
    source = operand(x)

    def backward(grad, **options):
        return _exp_backward(source, grad, **options)

    return _forward("exp", x, dtype, rounding, overflow, workers, backward)


exp.backward = _exp_backward


@ieee
def _log_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """The gradient of ``log(x)`` for the output gradient ``grad``.

    ``grad_x = grad / x``, in ``x``'s shape and dtype: the exact quotient rounded once, as
    ``divide`` gives it, ties included, with ``divide``'s tolerance (one rounded division in
    the compute format). Where the derivative does not exist the value is that formula's by
    IEEE rules on exact values, as PyTorch computes it: the finite ``grad / x`` at a negative
    ``x``, and an infinity or NaN at a zero. Integer inputs have no gradient. ``grad`` must
    have ``x``'s shape.
    """
    X = operand(x)
    if X.array.dtype.kind == "complex":
        return _complex_gradient("log", x, grad, dtype, rounding, overflow, workers)
    G = grad_operand("log", grad, X.array.shape, X.array.dtype)
    out = output_format(dtype, X.array.dtype)
    inner = _quotient("divide", G, X, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    return combined("log.backward", {"grad_x": inner})


@ieee
def log(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """The natural logarithm, elementwise: the exact ``log(x)`` rounded once.

    Each output element is the exact logarithm rounded once to ``dtype`` (default: the
    input's format), a floating-point format. Integer and bool inputs give float32 unless
    ``dtype`` says otherwise, as PyTorch gives; the reference is the logarithm of the integer
    itself, and the tolerance covers an implementation that converts it to float32 first.
    ``log(1)`` is exactly +0; every other positive finite input gives a transcendental value,
    which is rounded from an enclosure refined until the rounding is certain
    (``ReferenceUnavailableError`` if a precision cap is reached first). A zero of either
    sign gives -inf, a negative input NaN, and ``log(inf)`` is inf.

    ``tolerance()`` bounds an implementation whose logarithm is within ``ulps`` units in the
    last place of the exact value in the compute format (default 1), then rounded to the
    output. It is the exact worst case. ``x`` may also be an earlier result, as ``Result``
    describes. Proof: ``proofs/log.md``.

    A complex ``x`` gives ``log|x| + i atan2(im, re)``, each part the exact value rounded once,
    the real part exact next to the unit circle too; special values are C's (Annex G).
    ``tolerance()`` bounds the sequence PyTorch's Linux CPU kernel computes, glibc's, which
    takes ``log1p`` of ``|x|**2 - 1`` next to the unit circle. The macOS CPU's and CUDA's
    ``log(hypot(re, im))``, which loses the real part there, is ``log_algorithm(hypot=True)``,
    MPS's is ``log_algorithm(sqrt_sum=True)``, and the Windows CPU's, MSVC's, is
    ``log_algorithm(norm_log1p=True)``. ``normal()`` computes the standard sequence with each
    real library function correctly rounded and each step rounded to nearest, in the compute
    format.
    """
    source = operand(x)

    def backward(grad, **options):
        return _log_backward(source, grad, **options)

    return _forward("log", x, dtype, rounding, overflow, workers, backward)


log.backward = _log_backward


@ieee
def expm1(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """``e**x - 1``, elementwise: the exact value rounded once.

    Each output element is the exact ``e**x - 1`` rounded once to ``dtype`` (default: the
    input's format), a floating-point format: next to zero, where ``exp(x) - 1`` computed in
    two steps loses the value, this is still the value itself, rounded. Integer and bool
    inputs give float32 unless ``dtype`` says otherwise, as PyTorch gives. A zero gives that
    zero, with its sign; every other finite input gives a transcendental value, which is
    rounded from an enclosure refined until the rounding is certain
    (``ReferenceUnavailableError`` if a precision cap is reached first). ``expm1(-inf)`` is -1
    and ``expm1(inf)`` is inf.

    ``tolerance()`` bounds an implementation whose function is within ``ulps`` units in the
    last place of the exact value in the compute format (default 1), then rounded to the
    output. It is the exact worst case. ``x`` may also be an earlier result, as ``Result``
    describes. Proof: ``proofs/expm1.md``.

    A complex ``x`` gives each part of ``e**x - 1`` as the exact value rounded once.
    ``tolerance()`` bounds PyTorch's formula as its Linux CPU kernel computes it, ``expm1(re)
    cos(im) - 2 sin(im / 2)**2`` and ``exp(re) sin(im)``; the Windows CPU kernel computes it too,
    over the C runtime's ``expm1``, which is within 3 units (``ulps=3``). MPS's kernel is
    ``expm1_algorithm(difference=True)``, which also describes its real kernel, but for a complex
    ``x`` on the real axis, where MPS's kernel is up to thousands of units off (a defect in it,
    which the algorithm rejects). ``normal()``
    computes the standard sequence with each real library function correctly rounded and each step
    rounded to nearest, in the compute format.
    """
    source = operand(x)

    def backward(grad, **options):
        return _expm1_backward(source, grad, **options)

    return _forward("expm1", x, dtype, rounding, overflow, workers, backward)


expm1.backward = _expm1_backward


@ieee
def log1p(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """``log(1 + x)``, elementwise: the exact value rounded once.

    Each output element is the exact ``log(1 + x)`` rounded once to ``dtype`` (default: the
    input's format), a floating-point format: the sum ``1 + x`` is taken exactly, so the value
    next to zero is the value itself, rounded. Integer and bool inputs give float32 unless
    ``dtype`` says otherwise, as PyTorch gives. A zero gives that zero, with its sign; every
    other finite input above -1 gives a transcendental value, which is rounded from an
    enclosure refined until the rounding is certain (``ReferenceUnavailableError`` if a
    precision cap is reached first). ``log1p(-1)`` is -inf, an input below -1 gives NaN, and
    ``log1p(inf)`` is inf.

    ``tolerance()`` bounds an implementation whose function is within ``ulps`` units in the
    last place of the exact value in the compute format, then rounded to the output. The
    default is 1.0001: either value of the format next to the exact one, and the one a full
    step from an exact value that lies just beside a value of the format, as PyTorch's CPU
    function returns for inputs next to zero. It is the exact worst case. ``x`` may also be
    an earlier result, as ``Result`` describes. Proof: ``proofs/log1p.md``.

    A complex ``x`` gives each part of ``log(1 + x)`` as the exact value rounded once, the sum
    exact. ``tolerance()`` bounds PyTorch's corrected form, ``log(u) * (x / (u - 1))`` with ``u
    = x + 1``, as its Linux CPU kernel computes it. The macOS CPU's and CUDA's form is
    ``log1p_algorithm(squares=True)``, MPS's ``log1p_algorithm(direct=True)``, and the Windows
    CPU's, that form over MSVC's log, ``log1p_algorithm(norm_log1p=True)``. ``normal()``
    computes the standard sequence with each real library function correctly rounded and each step
    rounded to nearest, in the compute format.
    """
    source = operand(x)

    def backward(grad, **options):
        return _log1p_backward(source, grad, **options)

    return _forward("log1p", x, dtype, rounding, overflow, workers, backward)


log1p.backward = _log1p_backward


for _name, _other in (("sin", "cos"), ("cos", "sin")):
    register(OpSpec(_name, boundaries={"function": Boundary("function", f"{_name}(x): one library function per element; for complex values, each "
                                                                        "real function and product of glibc's sequence")},
                    guarantee="correctly_rounded"))
    register(OpSpec(f"{_name}.backward",
                    boundaries={"grad_x": {"derivative": Uses(_other, "the derivative, " + ("cos(x)" if _name == "sin" else "-sin(x)") + ", as its forward"),
                                           "product": Uses("multiply", "grad * derivative (conj(derivative) for complex values)")}},
                    guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))


def _sin_formula(G: Operand, X: Operand, fmt: Format, wide: Format, last: dict) -> Result:
    """grad * cos(x), cos as its forward's model gives it, then the product rounded."""
    return multiply(G, _forward_result("cos", X, fmt, last["workers"]), **last)


def _cos_formula(G: Operand, X: Operand, fmt: Format, wide: Format, last: dict) -> Result:
    """grad * -sin(x): sin as its forward's model gives it, its negation exact, then the product rounded."""
    return multiply(G, multiply(_forward_result("sin", X, fmt, last["workers"]), -1.0, dtype=fmt, workers=last["workers"]), **last)


@ieee
def _sin_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """The gradient of ``sin(x)`` for the output gradient ``grad``: ``grad * cos(x)`` (``grad * conj(cos(z))`` for a
    complex ``z``), in ``x``'s shape and dtype, each element (each part) the exact value rounded once. ``tolerance()``
    bounds PyTorch's formula: cos as its forward's model gives it (a library function within ``ulps``, rounded to the
    dtype; glibc's sequence for a complex ``z``), then the product rounded. Where ``x`` or ``grad`` is not finite the value
    is that formula's by IEEE rules on exact values. Integer inputs have no gradient. Proof: ``proofs/sin.md``."""
    return _gradient("sin", x, grad, dtype, rounding, overflow, workers, _sin_formula)


@ieee
def _cos_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """The gradient of ``cos(x)``: ``grad * -sin(x)`` (``grad * conj(-sin(z))`` for a complex ``z``), as ``sin.backward``
    describes. Proof: ``proofs/cos.md``."""
    return _gradient("cos", x, grad, dtype, rounding, overflow, workers, _cos_formula)


@ieee
def sin(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """The sine, elementwise: the exact ``sin(x)`` rounded once.

    Each output element is the exact value rounded once to ``dtype`` (default: the input's format); integer and bool
    inputs give float32 unless ``dtype`` says otherwise, as PyTorch gives. A zero gives that zero, with its sign; +-inf
    and NaN give NaN. Every other value is transcendental (Lindemann), rounded from Lemma Z's enclosure, at any
    magnitude of ``x`` (the argument is reduced by pi to the precision its size needs).

    ``tolerance()`` bounds an implementation whose sine is within ``ulps`` units in the last place of the exact value in
    the compute format (default 1), then rounded to the output. ``x`` may also be an earlier result. A complex ``x``
    gives each part of ``sin(x) = sin(re) cosh(im) + i cos(re) sinh(im)`` as the exact value rounded once, with
    ``tolerance()`` bounding glibc's sequence (PyTorch's Linux CPU kernel); the macOS CPU's, CUDA's, and MPS's plain
    products are ``sin_algorithm(products=True)``. Proof: ``proofs/sin.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _sin_backward(source, grad, **options)

    return _forward("sin", x, dtype, rounding, overflow, workers, backward)


@ieee
def cos(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """The cosine, elementwise: the exact ``cos(x)`` rounded once.

    As ``sin``: ``cos(+-0)`` is 1, +-inf and NaN give NaN. A complex ``x`` gives
    ``cos(re) cosh(im) - i sin(re) sinh(im)``, glibc's sequence in ``tolerance()``, the plain products
    ``cos_algorithm(products=True)``. Proof: ``proofs/cos.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _cos_backward(source, grad, **options)

    return _forward("cos", x, dtype, rounding, overflow, workers, backward)


sin.backward = _sin_backward
cos.backward = _cos_backward


def _tanh_formula(G: Operand, X: Operand, fmt: Format, wide: Format, last: dict) -> Result:
    """grad * (1 - result * result), the difference a two-term sum of the product kernel: an
    implementation may fuse the product into it or round the product first. The stored forward
    result is read by its finite range: the factor, a function of result alone that falls as
    |result| rises and is 1 at 0, at the range's ends and at 0 inside it, then the product at the
    corners of the two ranges (``activation.py``'s ``_at_ends``)."""
    from .activation import _at_ends, _cells, _exact_fma, _held

    workers = last["workers"]
    shape = X.array.shape
    size = math.prod(shape)
    result = _forward_result("tanh", X, fmt, workers)
    ones = _cells(asarray([1.0] * size, fmt).reshape(shape), size, shape)
    factor = _at_ends((result,), lambda t: operand(gemm(_cells(t, size, shape), _cells(t, size, shape), ones, alpha=-1.0, dtype=wide,
                                                         workers=workers)).take(range(size), shape),
                      zero=True, peak=1.0, fast=_exact_fma(wide, lambda corner: (corner[0], corner[0], _held(1.0, wide)), negate=True))
    return _at_ends((factor, G), lambda f, g: multiply(g, f, **last), product=True)


@ieee
def _tanh_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """The gradient of ``tanh(x)`` for the output gradient ``grad``.

    ``grad_x = grad * (1 - tanh(x)**2)``, in ``x``'s shape and dtype: each element is the
    exact value rounded once. ``tolerance()`` bounds PyTorch's formula computed in the compute
    format, ``grad * (1 - result * result)`` with ``result`` as the forward's model gives it:
    the product ``result * result`` rounded or fused into the difference (builds differ), and
    the last product rounded. Where ``x`` or ``grad`` is not finite, the value is that
    formula's by IEEE rules on exact values: the factor is +0 at an infinite ``x``. Integer
    inputs have no gradient. ``grad`` must have ``x``'s shape.
    """
    return _gradient("tanh", x, grad, dtype, rounding, overflow, workers, _tanh_formula, peak=True)


@ieee
def tanh(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """The hyperbolic tangent, elementwise: the exact ``tanh(x)`` rounded once.

    Each output element is the exact value rounded once to ``dtype`` (default: the input's
    format), a floating-point format. Integer and bool inputs give float32 unless ``dtype``
    says otherwise, as PyTorch gives. A zero gives that zero, with its sign; every other
    finite input gives a transcendental value, which is rounded from an enclosure refined
    until the rounding is certain (``ReferenceUnavailableError`` if a precision cap is reached
    first). Far from zero the value is within less than any precision of 1 or -1 and is still
    rounded as the value just inside. ``tanh(inf)`` is 1 and ``tanh(-inf)`` is -1.

    ``tolerance()`` bounds an implementation whose function is within ``ulps`` units in the
    last place of the exact value in the compute format, then rounded to the output. The
    default is 1.0001: either value of the format next to the exact one, and the one a full
    step from an exact value that lies just beside a value of the format, as PyTorch's CPU
    function returns for inputs next to zero. It is the exact worst case. ``x`` may also be
    an earlier result, as ``Result`` describes. Proof: ``proofs/tanh.md``.

    A complex ``x`` gives each part of ``tanh(x)`` as the exact value rounded once; far from the
    imaginary axis the real part is within less than any precision of 1 or -1, on either side of
    it. ``tolerance()`` bounds glibc's sequence, which PyTorch's Linux CPU kernel calls. The
    macOS CPU's is ``tanh_algorithm(double_angle=True)``, CUDA's ``tanh_algorithm(kahan=True)``,
    MPS's ``tanh_algorithm(quotient=True)``, and the Windows CPU's, MSVC's,
    ``tanh_algorithm(sinh_beta=True)``. ``normal()`` computes the standard sequence with each
    real library function correctly rounded and each step rounded to nearest, in the compute
    format.
    """
    source = operand(x)

    def backward(grad, **options):
        return _tanh_backward(source, grad, **options)

    return _forward("tanh", x, dtype, rounding, overflow, workers, backward)


tanh.backward = _tanh_backward


@ieee
def _sigmoid_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                      workers: int | None = None) -> Result:
    """The gradient of ``sigmoid(x)`` for the output gradient ``grad``.

    ``grad_x = grad * s * (1 - s)`` with ``s = sigmoid(x)``, in ``x``'s shape and dtype: each
    element is the exact value rounded once. ``tolerance()`` bounds PyTorch's formula computed
    in the compute format, ``(grad * (1 - result)) * result`` with ``result`` as the forward's
    model gives it, each of the three operations rounded. Where ``x`` or ``grad`` is not
    finite, the value is that formula's by IEEE rules on exact values: the factor is +0 at an
    infinite ``x``. Integer inputs have no gradient. ``grad`` must have ``x``'s shape.
    """

    def formula(G, X, fmt, wide, last):
        # the stored forward result read by its finite range: each step at the corners of its inputs' ranges
        # (``activation.py``'s ``_at_ends``; result and 1 - result are never below 0)
        from .activation import _at_ends, _exact_products

        workers = last["workers"]
        result = _forward_result("sigmoid", X, fmt, workers)
        rest = _at_ends((result,), lambda r: subtract(1.0, r, dtype=wide, workers=workers))
        scaled = _at_ends((rest, G), lambda d, g: multiply(g, d, dtype=wide, workers=workers), product=True, fast=_exact_products(wide))
        return _at_ends((result, scaled), lambda r, q: multiply(q, r, **last), product=True)

    return _gradient("sigmoid", x, grad, dtype, rounding, overflow, workers, formula, peak=True)


@ieee
def sigmoid(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            workers: int | None = None) -> Result:
    """The logistic function ``1 / (1 + e**-x)``, elementwise: the exact value rounded once.

    Each output element is the exact value rounded once to ``dtype`` (default: the input's
    format), a floating-point format. Integer and bool inputs give float32 unless ``dtype``
    says otherwise, as PyTorch gives. ``sigmoid(0)`` is exactly 1/2; every other finite input
    gives a transcendental value, which is rounded from an enclosure refined until the
    rounding is certain (``ReferenceUnavailableError`` if a precision cap is reached first).
    ``sigmoid(-inf)`` is +0 and ``sigmoid(inf)`` is 1.

    ``tolerance()`` bounds an implementation that takes three steps, each in the compute
    format: an exponential ``exp(-x)`` within ``ulps`` units in the last place of the
    exact value (default 1), the sum ``1 + exp(-x)`` rounded, and its reciprocal rounded;
    then the rounding to the output. Where the exponential passes the format's largest value
    the result is 0, though the exact value is not. It is the exact worst case. ``x`` may
    also be an earlier result, as ``Result`` describes. Proof: ``proofs/sigmoid.md``.

    A complex ``x`` gives each part of ``1 / (1 + e**-x)`` as the exact value rounded once.
    ``tolerance()`` bounds the sequence PyTorch's Linux and macOS CPU kernels compute: the
    complex ``exp`` of ``-x``, a sum, and a complex reciprocal by Smith's method. CUDA's reciprocal is
    ``sigmoid_algorithm(scaled=True)``, MPS's ``sigmoid_algorithm(divided=True)``, and the
    Windows CPU's, the same steps over MSVC's ``exp``, ``sigmoid_algorithm(fused=True)``.
    ``normal()`` computes the standard sequence with each real library function correctly rounded and
    each step rounded to nearest, in the compute format.
    """
    source = operand(x)

    def backward(grad, **options):
        return _sigmoid_backward(source, grad, **options)

    return _forward("sigmoid", x, dtype, rounding, overflow, workers, backward)


sigmoid.backward = _sigmoid_backward


# ---- Named algorithms: the other sequences PyTorch's kernels compute for complex inputs

# each operation's methods, in the order the C numbers them from 1, with the sequence each names
_METHODS = {
    "exp": {"fused": "(E(x, cos y), E(x, sin y)), E(x, c) = c exp(x) one library value",
            "products": "(exp(x) cos y, exp(x) sin y) with no special case but y = 0"},
    "expm1": {"difference": "Metal's branches: the real function where the imaginary part is 0, a small-argument form below 1e-2 in magnitude, "
                            "and exp(z) - 1 elsewhere"},
    "log": {"hypot": "(log(hypot(x, y)), atan2(y, x)) everywhere", "sqrt_sum": "(log(sqrt(x x + y y)), atan2(y, x))",
            "norm_log1p": "(0.5 log1p(x x + y y - 1) where 0.5 < x x + y y < 3, else 0.5 log(x x + y y), scaled at the ends of the "
                          "range; atan2(y, x))"},
    "log1p": {"squares": "0.5 log1p(x (2 + x) + y y) below 0.5 in magnitude, else log(hypot(x + 1, y)); atan2(y, x + 1)",
              "direct": "(log(sqrt((1 + x)**2 + y y)), atan2(y, 1 + x))",
              "norm_log1p": "the standard sequence over log's norm_log1p"},
    "sigmoid": {"scaled": "the reciprocal as (c, -d) / (c c + d d)", "divided": "the reciprocal by Smith's method with a division",
                "fused": "the standard sequence over exp's fused"},
    "tanh": {"double_angle": "(sinh 2x, sin 2y) / (cosh 2x + cos 2y)", "kahan": "Kahan's form with tan y and sinh x",
             "quotient": "(tanh x, tan y) / (1, tanh x tan y)",
             "sinh_beta": "Kahan's form as (sqrt(1 + s s) b / (1 + b s), t / (1 + b s)), b = s (1 + t t), t = tan y, s = sinh x"},
    "sin": {"products": "(sin x cosh y, cos x sinh y), each product of library values rounded, with no scaling past glibc's threshold"},
    "cos": {"products": "(cos x cosh y, -sin x sinh y), each product of library values rounded, with no scaling past glibc's threshold"},
}


_DIFFERENCE_FROM = Fraction(float(asarray([0.1], float32).tolist()[0]))  # Metal's threshold, 0.1 as float32 holds it


def _stitched(choice: list, options: list) -> Bounds:
    """Per element, the bounds of ``options[choice[i]]``."""
    arrays = []
    for k, first in enumerate(options[0]._arrays()):
        size = first.dtype.itemsize
        buffers = [bytes(o._arrays()[k].buffer) for o in options]
        arrays.append(Array(first.dtype, first.shape, b"".join(buffers[c][i * size:(i + 1) * size] for i, c in enumerate(choice))))
    return Bounds(*arrays)


def _difference_result(X: Operand, base: Format, held, out: Format, rounding, overflow, workers, given_ulps) -> Result:
    """A real ``expm1`` by Metal's kernel: the library function below 0.1 in magnitude, and
    ``exp(x) - 1`` from there, the exponential within its ``ulps`` and the difference rounded.
    The reference is ``expm1``'s; an input whose range holds the threshold takes both."""
    library = _result("expm1", X, base, held, out, rounding, overflow, workers, None)
    exponential = _result("exp", X, base, held, default_compute(base), Rounding.NEAREST_EVEN, None, workers, None)
    difference = subtract(exponential, 1.0, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    rounded = library.rounded
    count = math.prod(X.array.shape)
    values = [abs(Fraction(v)) if math.isfinite(v) else None for v in X.array.reshape((count,)).tolist()]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        chosen = given_ulps if ulps is None else ulps
        arguments = (compute, chosen, flush, standard, workers)
        below = library._bounds_of(*arguments)
        above = _widest(rounded, [difference._bounds_of(*arguments)], workers)
        either = _widest(rounded, [below, above], workers)
        radius = X.radius(compute, ulps, flush, standard, workers)
        radii = [Fraction(0)] * len(values) if radius is None else [Fraction(r) if math.isfinite(r) else None for r in radius.reshape((count,)).tolist()]
        choice = []
        for v, r in zip(values, radii):
            if v is None or r is None:
                choice.append(2)
            elif v - r >= _DIFFERENCE_FROM:
                choice.append(1)
            else:
                choice.append(0 if v + r < _DIFFERENCE_FROM else 2)
        return {"y": _stitched(choice, [below, above, either])}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        raise NotImplementedError("expm1_difference has no normal answer: its library functions fix no rounding sequence")

    return Result("expm1", "correctly_rounded", {"y": rounded}, {"y": library.exact}, tolerance, None, normal)


class FunctionAlgorithm(ElementwiseAlgorithm):
    """An elementary function of a complex input computed by another sequence of real library
    functions and rounded operations than the standard one, which is PyTorch's Linux CPU
    kernel's. The reference is the operation's own; the algorithm has bounds (``tolerance()``,
    ``finite_range()``, ``may_be()`` and ``covers()``): how far an implementation of this
    sequence can be from the exact value, each real library function within its ``ulps`` units
    in the last place in the compute format and each operation rounded, or fused into the sum
    that follows it. ``ulps``, here or in a query, replaces every function's default. Complex
    inputs only, but for ``expm1``'s ``difference``, which also takes real inputs: Metal's real
    kernel is the library function below 0.1 in magnitude and ``exp(x) - 1`` from there. MPS's
    methods (exp's ``products``, expm1's ``difference``, log's ``sqrt_sum``, sigmoid's
    ``divided``, and tanh's ``quotient``) take Metal's special values: a part their formula takes
    through a NaN may be NaN beside the reference. log1p's ``direct``, MPS's too, gives the
    reference's own special values. MPS runs a complex32 kernel in float16, which
    ``compute="float16"`` describes. No ``run()`` and no normal answer: the library
    functions fix no rounding sequence."""

    def __init__(self, op: str, method: str, ulps=None) -> None:
        if method not in _METHODS[op]:
            raise ValueError(f"{op} has the methods {', '.join(_METHODS[op])}, not {method!r}")
        self.op = op
        self.method = method
        self.name = f"{op}_{method}"
        self.ulps = check_ulps(ulps)
        self._code = 1 + list(_METHODS[op]).index(method)
        within = "its default ulps" if self.ulps is None else f"{self.ulps} ulps"
        self.description = f"complex {op} as {_METHODS[op][method]}, each library function within {within} in the compute format"

    def _forward(self, x, dtype, rounding, overflow, workers) -> Result:
        X = operand(x)
        fmt = X.array.dtype
        if fmt.kind != "complex" and self.name == "expm1_difference":
            X, base, held = _input("expm1", x)
            out = get_format(dtype) if dtype is not None else base
            if out.kind != "float":
                raise TypeError(f"expm1's output dtype must be a floating-point format, got {out.name}")
            return _difference_result(X, base, held, out, rounding, overflow, workers, self.ulps)
        if fmt.kind != "complex":
            raise TypeError(f"{self.name} supports complex inputs, not {fmt.name}")
        out = get_format(dtype) if dtype is not None else fmt
        if out.kind != "complex":
            raise TypeError(f"{self.op}'s output dtype must be a complex format for a complex input, got {out.name}")
        return _complex_result(self.op, X, out, rounding, overflow, workers, None, self._code, self.ulps)

    def _backward(self, x, grad, dtype, rounding, overflow, workers) -> Result:
        if operand(x).array.dtype.kind != "complex":
            raise TypeError(f"{self.name} supports complex inputs, not {operand(x).array.dtype.name}")
        return _complex_gradient(self.op, x, grad, dtype, rounding, overflow, workers, self._code, self.ulps)["grad_x"]

def _one_method(op: str, chosen: dict, ulps) -> FunctionAlgorithm:
    named = [name for name, on in chosen.items() if on]
    if len(named) != 1:
        raise ValueError(f"{op}_algorithm takes exactly one of {', '.join(chosen)}")
    return FunctionAlgorithm(op, named[0], ulps)


def exp_algorithm(*, fused: bool = False, products: bool = False, ulps=None) -> FunctionAlgorithm:
    """A complex ``exp`` by another sequence (``FunctionAlgorithm``): ``fused``, the Windows CPU's
    (MSVC's), whose ``c exp(x)`` for each part is one library routine, or ``products``, MPS's:
    ``exp(x)`` as one library value with no scaling, so an infinity past the format, times
    ``cos(y)`` and ``sin(y)``, with no special case but ``y = 0``."""
    return _one_method("exp", {"fused": fused, "products": products}, ulps)


def expm1_algorithm(*, difference: bool = False, ulps=None) -> FunctionAlgorithm:
    """A complex ``expm1`` by another sequence (``FunctionAlgorithm``): ``difference``, MPS's."""
    return _one_method("expm1", {"difference": difference}, ulps)


def log_algorithm(*, hypot: bool = False, sqrt_sum: bool = False, norm_log1p: bool = False, ulps=None) -> FunctionAlgorithm:
    """A complex ``log`` by another sequence (``FunctionAlgorithm``): ``hypot``, the macOS CPU's and
    CUDA's, which loses the real part next to the unit circle, ``sqrt_sum``, MPS's, or
    ``norm_log1p``, the Windows CPU's (MSVC's)."""
    return _one_method("log", {"hypot": hypot, "sqrt_sum": sqrt_sum, "norm_log1p": norm_log1p}, ulps)


def log1p_algorithm(*, squares: bool = False, direct: bool = False, norm_log1p: bool = False, ulps=None) -> FunctionAlgorithm:
    """A complex ``log1p`` by another sequence (``FunctionAlgorithm``): ``squares``, the macOS CPU's
    and CUDA's, ``direct``, MPS's, or ``norm_log1p``, the Windows CPU's (the standard formula over
    MSVC's log)."""
    return _one_method("log1p", {"squares": squares, "direct": direct, "norm_log1p": norm_log1p}, ulps)


def sigmoid_algorithm(*, scaled: bool = False, divided: bool = False, fused: bool = False, ulps=None) -> FunctionAlgorithm:
    """A complex ``sigmoid`` by another sequence (``FunctionAlgorithm``): ``scaled``, CUDA's,
    ``divided``, MPS's, or ``fused``, the Windows CPU's (the standard formula over MSVC's exp)."""
    return _one_method("sigmoid", {"scaled": scaled, "divided": divided, "fused": fused}, ulps)


def tanh_algorithm(*, double_angle: bool = False, kahan: bool = False, quotient: bool = False, sinh_beta: bool = False,
                   ulps=None) -> FunctionAlgorithm:
    """A complex ``tanh`` by another sequence (``FunctionAlgorithm``): ``double_angle``, the macOS
    CPU's, ``kahan``, CUDA's, ``quotient``, MPS's, or ``sinh_beta``, the Windows CPU's (MSVC's,
    Kahan's form in another order, its sinh one library routine)."""
    return _one_method("tanh", {"double_angle": double_angle, "kahan": kahan, "quotient": quotient, "sinh_beta": sinh_beta}, ulps)


def sin_algorithm(*, products: bool = False, ulps=None) -> FunctionAlgorithm:
    """A complex ``sin`` by another sequence (``FunctionAlgorithm``): ``products``, the macOS CPU's (libc++), CUDA's
    (thrust), and MPS's: ``(sin x cosh y, cos x sinh y)``, each real function a library value and each product rounded,
    with no scaling where cosh and sinh pass the format. Proof: ``proofs/sin.md``."""
    return _one_method("sin", {"products": products}, ulps)


def cos_algorithm(*, products: bool = False, ulps=None) -> FunctionAlgorithm:
    """A complex ``cos`` by another sequence: ``products``, as ``sin_algorithm``'s. Proof: ``proofs/cos.md``."""
    return _one_method("cos", {"products": products}, ulps)
