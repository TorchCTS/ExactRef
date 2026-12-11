"""The special functions (internal): erf, erfc, and erfcx, their gradients, and their named algorithms.
``exactref.special`` re-exports the public names. Proofs: ``proofs/erf.md``, ``proofs/erfc.md``, ``proofs/erfcx.md``
(``foundations.md``, Lemma D)."""

from __future__ import annotations

import functools
import math

from .. import _native
from .._array import Array
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, default_compute, register
from ..convert import asarray
from ..formats import Format, Rounding, _float_codes, float64, uint8
from ..result import Bounds, Result, check_ulps
from ._operands import grad_operand, operand
from ._paths import ElementwiseAlgorithm
from ._product_core import combined
from ._rounding import MAX_PRECISION, bound_precision, compute_format, encode_options, output_format, tolerance_ulps
from .any_of import _widest
from .elementwise import multiply, subtract
from .functions import _CODES, _TILE, DEFAULT_ULPS, _data, _decided, _forward, _input, _reference

_DERIVATIVES = {"erf": "(2 / sqrt(pi)) e**(-x x)", "erfc": "-(2 / sqrt(pi)) e**(-x x)", "erfcx": "2 x erfcx(x) - 2 / sqrt(pi)"}
for _name in ("erf", "erfc", "erfcx"):
    register(OpSpec(_name, boundaries={"function": Boundary("function", f"{_name}(x): one library function per element")},
                    guarantee="correctly_rounded"))
    register(OpSpec(f"{_name}.backward",
                    boundaries={"grad_x": {"derivative": Boundary("function", f"{_name}'s derivative, {_DERIVATIVES[_name]}, one library "
                                                                  "function per element with no exponent limit"),
                                           "product": Boundary("round", "grad * derivative")}},
                    guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))

_EXP_ULPS = 2.5  # the `polynomial` method's exponential (proofs/erf.md)
# the `squared` method's fits, Johnson's (proofs/erfcx.md): within 7.86 ulps over every float32, and in float64 up to
# 8.25 over 2.6 million samples and 8.5 on the GB10 fixture's 2**20
_FIT_ULPS = {"float32": 8, "float64": 9}
# fl(2 / sqrt(pi)) in float32 and float64: PyTorch's scalar in its formula, in the opmath format (float32 for 16-bit)
_TWO_OVER_SQRT_PI = {"float32": 1.128379225730896, "float64": 1.1283791670955126}


def _real_input(op: str, x):
    X, base, held = _input(op, x)
    if base.kind == "complex":
        raise TypeError(f"{op} takes real, integer and bool inputs, not {base.name}")
    return X, base, held


def _function(op: str, x, dtype, rounding, overflow, workers, backward, given_ulps=None) -> Result:
    _real_input(op, x)
    return _forward(op, x, dtype, rounding, overflow, workers, backward, None, given_ulps)


def _polynomial(x, dtype, rounding, overflow, workers, exp_ulps) -> Result:
    """erf by the `polynomial` method: the reference is erf's own, the bounds the sequence's (proofs/erf.md)."""
    X, base, _ = _real_input("erf", x)
    reference = _forward("erf", x, dtype, rounding, overflow, workers, None)
    out = reference.rounded.dtype
    shape = X.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    xd = _data(X.array)
    encodings = bytes(reference.rounded.buffer)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    eu = check_ulps(_EXP_ULPS if exp_ulps is None else exp_ulps)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, base)
        if C.mantissa_bits != 23 or C.exponent_bits != 8:
            raise ValueError("erf's polynomial method computes in float32 (no device has a float64 polynomial)")
        arguments = (compute, ulps, flush, standard, workers)
        radius, marks = X.radius(*arguments), X.marks(*arguments)
        stored = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
        w = bound_precision(C, out)
        calls = [functools.partial(_native.erf_polynomial_bounds, *xd, *stored, None if marks is None else bytes(marks), C._layout, flush,
                                   eu.numerator, eu.denominator, out._layout, float64._layout, *codes, encodings, w, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        return {"y": Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))}

    def normal(compute, flush, workers=None):
        raise NotImplementedError("erf's polynomial method has no normal answer: its exponential is a library function")

    return Result("erf", "correctly_rounded", {"y": reference.rounded}, {"y": reference.exact}, tolerance, None, normal)


def _squared(x, dtype, rounding, overflow, workers, fit_ulps, given_ulps=None) -> Result:
    """erfcx by the `squared` method: the reference is erfcx's own, the bounds the sequence's (proofs/erfcx.md)."""
    X, base, _ = _real_input("erfcx", x)
    reference = _forward("erfcx", x, dtype, rounding, overflow, workers, None)
    out = reference.rounded.dtype
    shape = X.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    xd = _data(X.array)
    encodings = bytes(reference.rounded.buffer)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    given = None if fit_ulps is None else check_ulps(fit_ulps)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, base)
        u = tolerance_ulps(given_ulps if ulps is None else ulps, DEFAULT_ULPS["erfcx"])
        fu = given if given is not None else check_ulps(_FIT_ULPS["float64" if C.mantissa_bits > 23 else "float32"])
        arguments = (compute, ulps, flush, standard, workers)
        radius, marks = X.radius(*arguments), X.marks(*arguments)
        stored = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
        w = bound_precision(C, out)
        calls = [functools.partial(_native.erfcx_squared_bounds, *xd, *stored, None if marks is None else bytes(marks), C._layout, flush, u.numerator,
                                   u.denominator, fu.numerator, fu.denominator, out._layout, float64._layout, *codes, encodings, w, i0, i1)
                 for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        return {"y": Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))}

    def normal(compute, flush, workers=None):
        raise NotImplementedError("erfcx's squared method has no normal answer: its fits and exponential are library functions")

    return Result("erfcx", "correctly_rounded", {"y": reference.rounded}, {"y": reference.exact}, tolerance, None, normal)


def _default_gradient(op: str, x, grad, dtype, rounding, overflow, workers, given_ulps=None) -> Result:
    """The gradient of ``op`` (erf or erfc) with its default model, fl(g D) (proofs/erf.md, The default model)."""
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind == "complex":
        raise TypeError(f"{op} takes real inputs, not {fmt.name}")
    G = grad_operand(op, grad, X.array.shape, fmt)
    out = output_format(dtype, fmt)
    rounded, encodings, exact, codes = _reference(f"{op}.backward", op, G, X, out, rounding, overflow, workers)
    shape = X.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    xd, gd = _data(X.array), _data(G.array)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, fmt)
        u = tolerance_ulps(given_ulps if ulps is None else ulps, DEFAULT_ULPS[op])
        arguments = (compute, ulps, flush, standard, workers)
        found = []
        for O in (G, X):
            radius, marks = O.radius(*arguments), O.marks(*arguments)
            found.append(((None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big"), None if marks is None else bytes(marks)))
        w = bound_precision(C, out)
        calls = [functools.partial(_native.function_gradient_bounds, _CODES[op], *gd, *found[0][0], found[0][1], *xd, *found[1][0], found[1][1], C._layout,
                                   flush, u.numerator, u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), f"{op}.backward", shape), 4)
        b = Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))
        return {"g": _widest(rounded, [b], workers, hold=True)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, fmt)
        xn, gn = _data(X.normal(compute, flush, workers)), _data(G.normal(compute, flush, workers))
        calls = [functools.partial(_native.function_gradient_normal, _CODES[op], *gn, *xn, C._layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {"g": Array(out, shape, b"".join(_decided(_native.run(calls, workers), f"{op}.backward", shape)))}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined(f"{op}.backward", {"grad_x": inner})


def _formula_gradient(op: str, x, grad, dtype, rounding, overflow, workers, fit_ulps=None, given_ulps=None) -> Result:
    """The gradient of ``op`` by PyTorch's formula as written (``derivatives.yaml``): erf's and erfc's
    fl(fl(k fl(exp(-fl(x x)))) g) with k = +-fl(2 / sqrt(pi)), erfcx's fl(fl(fl(fl(2 x) r) - k) g) on r as `squared`
    gives it, k in the default compute format and each tensor operation rounded to the dtype; the reference is the
    gradient's own (proofs/erf.md and proofs/erfcx.md, `formula`)."""
    X = operand(x)
    fmt = X.array.dtype
    G = grad_operand(op, grad, X.array.shape, fmt)
    out = output_format(dtype, fmt)
    rounded, _, exact, _ = _reference(f"{op}.backward", op, G, X, out, rounding, overflow, workers)
    wide = default_compute(fmt)
    k = _TWO_OVER_SQRT_PI[wide.name] * (-1 if op == "erfc" else 1)
    steps = []

    def chain() -> Result:
        if not steps:
            if op == "erfcx":
                r = _squared(X, fmt, rounding, overflow, workers, fit_ulps, given_ulps)
                two_x = multiply(X, 2.0, dtype=fmt, workers=workers)
                d = subtract(multiply(two_x, r, dtype=fmt, workers=workers), asarray([k], wide), dtype=fmt, workers=workers)
            else:
                square = multiply(X, X, dtype=fmt, workers=workers)
                e = _forward("exp", multiply(square, -1.0, dtype=fmt, workers=workers), fmt, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps)
                d = multiply(e, asarray([k], wide), dtype=fmt, workers=workers)
            steps.append(multiply(d, G, dtype=out, rounding=rounding, overflow=overflow, workers=workers))
        return steps[0]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {"g": _widest(rounded, [chain()._bounds_of(compute, ulps, flush, standard, workers)], workers, hold=False)}

    def normal(compute, flush, workers=None):
        return {"g": chain().normal(compute, flush_to_zero=flush, workers=workers)}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined(f"{op}.backward", {"grad_x": inner})


@ieee
def _erf_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """The gradient of ``erf(x)`` for the output gradient ``grad``: ``grad * (2 / sqrt(pi)) e**(-x x)``, in ``x``'s
    shape and dtype, each element the exact value rounded once. ``tolerance()`` bounds ``fl(grad * D)`` with the
    derivative ``D`` one library function within ``ulps`` of its exact value in the compute format and no exponent
    limit, joined with the reference; PyTorch's formula is ``erf_algorithm(formula=True)``. Where ``x`` or ``grad``
    is not finite, the value is that formula's by IEEE rules on exact values. Proof: ``proofs/erf.md``."""
    return _default_gradient("erf", x, grad, dtype, rounding, overflow, workers)


@ieee
def _erfc_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """The gradient of ``erfc(x)``: ``grad * (-2 / sqrt(pi)) e**(-x x)``, as ``erf.backward`` describes.
    Proof: ``proofs/erfc.md``."""
    return _default_gradient("erfc", x, grad, dtype, rounding, overflow, workers)


@ieee
def erf(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """The error function, elementwise: the exact ``erf(x)`` rounded once.

    Each output element is the exact value rounded once to ``dtype`` (default: the input's format), a floating-point
    format; integer and bool inputs give float32 unless ``dtype`` says otherwise, as PyTorch gives. A zero gives that
    zero, with its sign; ``erf(+-inf)`` is +-1. Every other value is rounded from strict enclosures refined until the
    rounding is certain (``ReferenceUnavailableError`` if a precision cap is reached first). Far from zero the value
    is within less than any precision of +-1 and is rounded as the value just inside.

    ``tolerance()`` bounds an implementation whose erf is within ``ulps`` units in the last place of the exact value
    in the compute format (default 1), then rounded to the output. PyTorch's CPU erf on Arm and x86 is Abramowitz and
    Stegun's polynomial, ``erf_algorithm(polynomial=True)``. ``x`` may also be an earlier result. Proof:
    ``proofs/erf.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _erf_backward(source, grad, **options)

    return _function("erf", x, dtype, rounding, overflow, workers, backward)


@ieee
def erfc(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """The complementary error function ``1 - erf(x)``, elementwise: the exact value rounded once.

    As ``erf``: ``erfc(0)`` is 1, ``erfc(inf)`` is +0 and ``erfc(-inf)`` is 2; far to the right the value is below
    every format's smallest step and is rounded as itself, and far to the left within less than any precision of 2.
    ``tolerance()`` bounds an implementation whose erfc is within ``ulps`` units in the last place of the exact value
    in the compute format (default 1), then rounded to the output. Proof: ``proofs/erfc.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _erfc_backward(source, grad, **options)

    return _function("erfc", x, dtype, rounding, overflow, workers, backward)


@ieee
def _erfcx_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """The gradient of ``erfcx(x)``: ``grad * (2 x erfcx(x) - 2 / sqrt(pi))``, as ``erf.backward`` describes; at
    ``x = inf`` PyTorch's formula gives NaN (inf times 0), and the reference follows it. PyTorch's formula is
    ``erfcx_algorithm(formula=True)``. Proof: ``proofs/erfcx.md``."""
    return _default_gradient("erfcx", x, grad, dtype, rounding, overflow, workers)


@ieee
def erfcx(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """The scaled complementary error function ``e**(x x) erfc(x)``, elementwise: the exact value rounded once.

    As ``erf``: ``erfcx(0)`` is 1, ``erfcx(inf)`` is +0 and ``erfcx(-inf)`` is inf. Below about -9.38 in float32
    (-26.6 in float64) the exact value is finite and past the format: the reference is its rounding. ``tolerance()``
    bounds an implementation whose erfcx is within ``ulps`` units in the last place of the exact value in the compute
    format (default 1), then rounded to the output. PyTorch's kernel, Johnson's fits with ``2 exp(x x) - erfcx(-x)``
    below 0, is ``erfcx_algorithm(squared=True)``. Proof: ``proofs/erfcx.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _erfcx_backward(source, grad, **options)

    return _function("erfcx", x, dtype, rounding, overflow, workers, backward)


erf.backward = _erf_backward
erfc.backward = _erfc_backward
erfcx.backward = _erfcx_backward


class SpecialAlgorithm(ElementwiseAlgorithm):
    """A named algorithm of erf, erfc, or erfcx: ``polynomial`` (erf's forward, PyTorch's CPU erf: the polynomial of
    formula 7.1.26 in Abramowitz and Stegun's Handbook of Mathematical Functions, in float32, with its exponential
    within ``exp_ulps`` units in the last place of its exact value, default 2.5), ``squared`` (erfcx's forward,
    PyTorch's kernel: Johnson's fits within ``fit_ulps``, and ``2 exp(fl(x x)) - erfcx(-x)`` below 0), and
    ``formula`` (the gradient by PyTorch's formula as written). The reference is the operation's own; a method not
    chosen leaves that direction at the operation's default model. Each library function a method calls is taken as
    any value within c units in the last place of its exact value, c the query's ``ulps``; ``ulps`` here replaces
    the default c in queries that give none."""

    def __init__(self, op: str, polynomial: bool, formula: bool, exp_ulps, ulps, squared: bool = False, fit_ulps=None) -> None:
        if not (polynomial or formula or squared):
            raise ValueError(f"{op}_algorithm takes one of its methods")
        if exp_ulps is not None and not polynomial:
            raise ValueError("exp_ulps belongs to the polynomial method")
        self.op = op
        self.polynomial, self.formula, self.squared = polynomial, formula, squared
        self.exp_ulps = None if exp_ulps is None else check_ulps(exp_ulps)
        self.fit_ulps = None if fit_ulps is None else check_ulps(fit_ulps)
        self.ulps = check_ulps(ulps)
        named = [m for m, on in (("polynomial", polynomial), ("squared", squared), ("formula", formula)) if on]
        self.name = f"{op}_{'_'.join(named)}"
        self.description = (f"{op} with " + " and ".join({"polynomial": "Abramowitz and Stegun's polynomial forward",
                                                         "squared": "PyTorch's forward: Johnson's fits, 2 exp(x x) - erfcx(-x) below 0",
                                                         "formula": "PyTorch's gradient formula"}[m] for m in named))

    def _check(self, standard: str, ulps, compute) -> None:
        super()._check(standard, ulps, compute)

    def _forward(self, x, dtype, rounding, overflow, workers) -> Result:
        if self.polynomial:
            return _polynomial(x, dtype, rounding, overflow, workers, self.exp_ulps)
        if self.squared or (self.op == "erfcx" and self.formula):
            # erfcx's formula computes its forward as `squared` does (PyTorch's forward)
            return _squared(x, dtype, rounding, overflow, workers, self.fit_ulps, self.ulps)
        return _function(self.op, x, dtype, rounding, overflow, workers, None, self.ulps)

    def _backward(self, x, grad, dtype, rounding, overflow, workers) -> Result:
        if self.formula:
            return _formula_gradient(self.op, x, grad, dtype, rounding, overflow, workers, self.fit_ulps, self.ulps)["grad_x"]
        return _default_gradient(self.op, x, grad, dtype, rounding, overflow, workers, self.ulps)["grad_x"]


def erf_algorithm(*, polynomial: bool = False, formula: bool = False, exp_ulps=None, ulps=None) -> SpecialAlgorithm:
    """A named algorithm of erf: ``polynomial`` (PyTorch's CPU erf on Arm and x86, float32 and 16-bit inputs) and
    ``formula`` (PyTorch's gradient formula). Proof: ``proofs/erf.md``."""
    return SpecialAlgorithm("erf", polynomial, formula, exp_ulps, ulps)


def erfc_algorithm(*, formula: bool = False, ulps=None) -> SpecialAlgorithm:
    """A named algorithm of erfc: ``formula`` (PyTorch's gradient formula). Proof: ``proofs/erfc.md``."""
    return SpecialAlgorithm("erfc", False, formula, None, ulps)


def erfcx_algorithm(*, squared: bool = False, formula: bool = False, fit_ulps=None, ulps=None) -> SpecialAlgorithm:
    """A named algorithm of erfcx: ``squared`` (PyTorch's kernel on every device: Johnson's fits within ``fit_ulps``,
    default 8 in float32 and 9 in float64, and ``2 exp(fl(x x)) - erfcx(-x)`` below 0 with its exponential within
    ``ulps``) and ``formula``
    (PyTorch's gradient formula, on ``squared``'s forward). Proof: ``proofs/erfcx.md``."""
    if fit_ulps is not None and not (squared or formula):
        raise ValueError("fit_ulps belongs to the squared method")
    return SpecialAlgorithm("erfcx", False, formula, None, ulps, squared, fit_ulps)
