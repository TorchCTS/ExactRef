"""``floor``, ``ceil``, ``trunc``, ``round``, ``round_half_away_from_zero``, ``frac``, and ``modf`` (category
``rounding.integer``), and ``round``'s named algorithm ``round_algorithm``.

Each rounds an element to an integer or returns what the rounding leaves; the result is a value of the format (Lemmas
Ri and Rf), so the reference is exact and, with exact inputs, the tolerance is 0 (``proofs/rounding_integer.md``).
With an earlier result as input the bounds are the exact image of each element's box (``proofs/foundations.md``,
Lemma Im): the images of its ends for the roundings, and for ``frac`` the pieces between its jumps. ``round`` with
``decimals`` d != 0 rounds to the multiple of 10**-d nearest x, ties to even, rounded once: its default model is the
chain ``nearbyint(x * 10**d) / 10**d`` (``nearbyint(x / 10**-d) * 10**-d`` for d < 0) with the exact power and no
exponent limit, joined with the reference; PyTorch's kernel sequence is ``round_algorithm(formula=True)``.
"""

from __future__ import annotations

import math
from fractions import Fraction

from .._array import Array
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, register
from ..formats import FloatFormat, Format, Rounding, float64
from ..result import Bounds, Result, check_ulps
from . import _image
from ._paths import ElementwiseAlgorithm
from ._rounding import tolerance_ulps
from .power import DEFAULT_ULPS

_ROUNDINGS = {"floor": _image.FLOOR, "ceil": _image.CEIL, "trunc": _image.TRUNC, "round_half_away_from_zero": _image.ROUND_AWAY,
              "frac": _image.FRAC}
_REAL = "real operands only: bool and complex operands raise TypeError"
for _key in ("floor", "ceil", "trunc", "round_half_away_from_zero", "frac", "modf"):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=(_REAL,)))
    register(OpSpec(f"{_key}.backward", boundaries={}, guarantee="exact", limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("round", boundaries={"decimals": Boundary("round", "with decimals d != 0: the nearest multiple of 10**-d, rounded once")},
                guarantee="correctly_rounded", limitations=(_REAL,)))
register(OpSpec("round.backward", boundaries={}, guarantee="exact", limitations=(NO_INTEGER_GRADIENT,)))


def _unary(op: str, code: int, x, dtype, rounding, overflow, workers, backward) -> Result:
    (X,), base, out, shape = _image.inputs(op, [x], dtype=dtype, rounding=rounding, overflow=overflow)
    return _image.apply(op, code, [X], out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers, backward=backward)


def _backward(op: str, code: int, x, grad, dtype, rounding, overflow, workers) -> Result:
    return _image.gradients(op, code, [x], ["grad_x"], grad, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)


_DOC = """Elementwise {what}{example}.

    An infinity is returned and NaN gives NaN; a zero result takes x's sign. Integers are returned unchanged. Exact:
    the tolerance is 0 for exact inputs, and for an earlier result each element's bounds are the {what} of its box's
    ends. ``x`` is an array or an earlier result of a real format (bool and complex raise TypeError). Proof:
    ``proofs/rounding_integer.md``.
    """
_BACKWARD_DOC = """Gradient of ``{op}(x)``: +0 everywhere, selected (not ``grad`` times 0), as PyTorch's. Proof:
    ``proofs/rounding_integer.md``, Backward."""


def _rounding_op(op: str, what: str, example: str):
    code = _ROUNDINGS[op]

    @ieee
    def forward(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                workers: int | None = None) -> Result:

        def backward(grad, **options):
            return gradient(x, grad, **options)

        return _unary(op, code, x, dtype, rounding, overflow, workers, backward)

    @ieee
    def gradient(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                 workers: int | None = None) -> Result:
        return _backward(op, code, x, grad, dtype, rounding, overflow, workers)

    forward.__name__ = forward.__qualname__ = op
    gradient.__name__ = gradient.__qualname__ = f"_{op}_backward"
    forward.__doc__ = _DOC.format(what=what, example=example)
    gradient.__doc__ = _BACKWARD_DOC.format(op=op)
    forward.backward = gradient
    return forward


floor = _rounding_op("floor", "floor, the largest integer at most x", " (``floor(-0.5)`` is -1, ``floor(-0.0)`` -0)")
ceil = _rounding_op("ceil", "ceiling, the smallest integer at least x", " (``ceil(-0.5)`` is -0)")
trunc = _rounding_op("trunc", "integer part, x rounded toward zero", " (``trunc(-0.5)`` is -0)")
round_half_away_from_zero = _rounding_op("round_half_away_from_zero", "nearest integer, ties away from zero (C's ``round``)",
                                         " (``round_half_away_from_zero(2.5)`` is 3, of -2.5 -3)")


@ieee
def frac(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """Elementwise fractional part ``x - trunc(x)``, with x's sign, by IEEE 754's subtraction: ``frac(-2.0)`` and
    ``frac(-0.0)`` are +0 (-0 when rounding toward -inf), and ``frac(+-inf)`` is NaN.

    Exact (Lemma Rf). For an earlier result each element's bounds are the hull of its box's image: ``frac`` jumps at
    every nonzero integer, so the bounds hold the one-sided limits there (a limit of 1 or -1 not attained moved to the
    next value of the format inside), and past three such integers in the box the whole range by sign ([0, 1), (-1, 0],
    or (-1, 1)) stands in. Integers give 0. Proof: ``proofs/rounding_integer.md``.
    """

    def backward(grad, **options):
        return _frac_backward(x, grad, **options)

    return _unary("frac", _image.FRAC, x, dtype, rounding, overflow, workers, backward)


@ieee
def _frac_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """Gradient of ``frac(x)``: ``grad`` itself everywhere, PyTorch's value (the derivative 1 away from the nonzero
    integers). Proof: ``proofs/rounding_integer.md``, Backward."""
    return _backward("frac", _image.FRAC, x, grad, dtype, rounding, overflow, workers)


frac.backward = _frac_backward


@ieee
def modf(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """C's ``modf``, elementwise: the outputs ``fractional`` (``x - trunc(x)``) and ``integral`` (``trunc(x)``), both with
    x's sign, so the fractional part of -1.0 is -0.0, and ``modf(+-inf)`` is ``(+-0, +-inf)``.

    Exact; for an earlier result the fractional part has ``frac``'s bounds (a stored infinity gives a zero of its
    sign) and the integral part ``trunc``'s. The result has named outputs. Proof: ``proofs/rounding_integer.md``.
    """

    def backward(grad, **options):
        return _modf_backward(x, grad, **options)

    (X,), base, out, shape = _image.inputs("modf", [x], dtype=dtype, rounding=rounding, overflow=overflow)
    parts = {"fractional": _image.apply("modf", _image.MODF_FRAC, [X], out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers),
             "integral": _image.apply("modf", _image.TRUNC, [X], out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers)}

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {name: r._bounds_of(compute, ulps, flush, standard, workers) for name, r in parts.items()}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {name: r.normal(compute, flush_to_zero=flush, workers=workers) for name, r in parts.items()}

    return Result("modf", "exact", {n: r._single() for n, r in parts.items()}, {n: r.exact for n, r in parts.items()}, tolerance, backward, normal,
                  named=True)


@ieee
def _modf_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """Gradient of ``modf(x)`` for the fractional part's output gradient ``grad``: ``grad`` itself; the integral part's
    gradient is +0 and adds nothing. Proof: ``proofs/rounding_integer.md``, Backward."""
    return _backward("modf", _image.MODF_FRAC, x, grad, dtype, rounding, overflow, workers)


modf.backward = _modf_backward


def _decimals(decimals) -> int:
    if isinstance(decimals, bool) or not isinstance(decimals, int):
        raise TypeError(f"round's decimals must be an int, got {type(decimals).__name__}")
    return decimals


def _round_result(op: str, x, decimals: int, dtype, rounding, overflow, workers, backward) -> Result:
    if not decimals:
        return _unary(op, _image.ROUND, x, dtype, rounding, overflow, workers, backward)
    (X,), base, out, shape = _image.inputs(op, [x], dtype=dtype, rounding=rounding, overflow=overflow)
    return _image.round_decimals(op, X, decimals, out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers, backward=backward)


@ieee
def round(x, decimals: int = 0, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """Elementwise rounding to the nearest integer, ties to even (IEEE 754's roundToIntegralTiesToEven), or with
    ``decimals`` d != 0 to the nearest multiple of 10**-d, ties to even.

    With d = 0 the value is exact (``round(2.5)`` is 2, ``round(-0.4)`` -0), as ``floor``'s is. With d != 0 the
    reference is that multiple as an exact rational, rounded once to ``dtype`` (``round(2.675, 2)`` is 2.67: the
    binary value is below 2.675). The default model is the chain that keeps the value: ``t = x * 10**d``,
    ``n = nearbyint(t)``, ``n / 10**d`` for d > 0 (``x / 10**-d`` and ``n * 10**-d`` for d < 0), with the exact power,
    each step rounded to the compute format's precision with no exponent limit and the last also into the output; its
    bounds are joined with the reference, and ``normal()`` is that chain. Past d = 149 (1074 in float64), and d <= -39
    (-309), the default is the reference. PyTorch's kernels compute the same steps in the compute format's range with
    a rounded constant, and so return infinity where ``x * 10**d`` overflows; that sequence is
    ``round_algorithm(formula=True)``. On integers ``round`` is the identity for d >= 0 and the exact nearest multiple
    of 10**-d for d < 0, with the format's overflow rule. For an earlier result the bounds run over each element's box.
    Proof: ``proofs/rounding_integer.md``.
    """
    decimals = _decimals(decimals)

    def backward(grad, **options):
        return _round_backward(x, grad, decimals, **options)

    return _round_result("round", x, decimals, dtype, rounding, overflow, workers, backward)


@ieee
def _round_backward(x, grad, decimals: int = 0, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                    overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``round(x, decimals)``: +0 everywhere, selected, for every ``decimals``. Proof:
    ``proofs/rounding_integer.md``, Backward."""
    _decimals(decimals)
    return _backward("round", _image.ROUND, x, grad, dtype, rounding, overflow, workers)


round.backward = _round_backward


def _constants(decimals: int, ulps):
    """The kernel's constant c in place of 10**|d|, for each compute format C (``proofs/rounding_integer.md``,
    ``round_algorithm(formula=True)``): ``fl_C(10**|d|)`` for |d| <= 22, where the double ``pow`` gives holds it; past
    that the casts to C of every double within ``ulps`` of 10**|d| (``pow``'s library value; the default is ``pow``'s),
    the nearest one first; past float64's range an infinity. Encodings of C."""
    k = decimals if decimals > 0 else -decimals
    D = 10**k

    def constants(C: FloatFormat, query_ulps) -> list[int]:
        if k > 308:
            return [C.encode(math.inf)]
        if k <= 22:
            return [C.encode(Fraction(D))]
        u = tolerance_ulps(query_ulps if query_ulps is not None else ulps, DEFAULT_ULPS["pow"])
        q = Fraction(2) ** (D.bit_length() - 1 - 52)
        nearest = float64.decode(float64.encode(Fraction(D))).to_fraction()
        doubles = [nearest] + [n * q for n in range(math.ceil((D - u * q) / q), math.floor((D + u * q) / q) + 1)]
        found = []
        for v in doubles:
            e = C.encode(v)
            if e not in found:
                found.append(e)
        return found

    return constants


class RoundAlgorithm(ElementwiseAlgorithm):
    """A named algorithm of ``round`` with ``decimals``: ``formula``, PyTorch's kernel sequence
    (``round_algorithm``). Its queries take ``x`` and ``decimals``, as ``round`` does, and the backward's ``grad``
    after them."""

    def __init__(self, ulps=None) -> None:
        self.op = "round"
        self.name = "round_formula"
        self.ulps = check_ulps(ulps)
        self.description = "round with decimals by PyTorch's kernel: nearbyint(x * c) / c in the compute format's range, c the rounded 10**d"

    def _paths(self, pair, dtype, rounding, overflow, workers) -> list[Result]:
        x, decimals = pair
        reference = _round_result("round", x, decimals, dtype, rounding, overflow, workers, None)
        if not decimals:
            return [reference]
        (X,), base, _, _ = _image.inputs("round", [x], dtype=dtype, rounding=rounding, overflow=overflow)
        if base.kind != "float":
            raise TypeError(f"round_algorithm(formula=True) takes floating-point inputs, got {base.name}")
        return [_image.round_decimals_method(reference, X, decimals, _constants(decimals, self.ulps), base=base, rounding=rounding,
                                             overflow=overflow, workers=workers)]

    def _backward_paths(self, pair, grad, dtype, rounding, overflow, workers) -> list[Result]:
        x, decimals = pair
        return [_round_backward(x, grad, decimals, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)["grad_x"]]

    def tolerance(self, x, /, *args, **options) -> Array:
        """``ElementwiseAlgorithm.tolerance`` with ``round``'s ``decimals``."""
        decimals, options = self._parameter(args, options)
        return super().tolerance((x, decimals), **options)

    def finite_range(self, x, /, *args, **options) -> tuple[Array, Array]:
        """``ElementwiseAlgorithm.finite_range`` with ``round``'s ``decimals``."""
        decimals, options = self._parameter(args, options)
        return super().finite_range((x, decimals), **options)

    def may_be(self, kind: str, x, /, *args, **options) -> Array:
        """``ElementwiseAlgorithm.may_be`` with ``round``'s ``decimals``."""
        decimals, options = self._parameter(args, options)
        return super().may_be(kind, (x, decimals), **options)

    def covers(self, output, x, /, *args, **options) -> Array:
        """``ElementwiseAlgorithm.covers`` with ``round``'s ``decimals``."""
        decimals, options = self._parameter(args, options)
        return super().covers(output, (x, decimals), **options)

    def backward_tolerance(self, x, /, grad, *args, **options) -> Array:
        """``ElementwiseAlgorithm.backward_tolerance`` with ``round``'s ``decimals`` after ``grad``."""
        decimals, options = self._parameter(args, options)
        return super().backward_tolerance((x, decimals), grad, **options)

    def backward_finite_range(self, x, /, grad, *args, **options) -> tuple[Array, Array]:
        """``ElementwiseAlgorithm.backward_finite_range`` with ``round``'s ``decimals`` after ``grad``."""
        decimals, options = self._parameter(args, options)
        return super().backward_finite_range((x, decimals), grad, **options)

    def backward_may_be(self, kind: str, x, /, grad, *args, **options) -> Array:
        """``ElementwiseAlgorithm.backward_may_be`` with ``round``'s ``decimals`` after ``grad``."""
        decimals, options = self._parameter(args, options)
        return super().backward_may_be(kind, (x, decimals), grad, **options)

    def backward_covers(self, output, x, /, grad, *args, **options) -> Array:
        """``ElementwiseAlgorithm.backward_covers`` with ``round``'s ``decimals`` after ``grad``."""
        decimals, options = self._parameter(args, options)
        return super().backward_covers(output, (x, decimals), grad, **options)

    @staticmethod
    def _parameter(args: tuple, options: dict) -> tuple:
        """``round``'s one argument, ``decimals`` (default 0), positional or named."""
        if len(args) > 1 or (args and "decimals" in options):
            raise TypeError("round's queries take one argument, decimals, after x (and grad)")
        return _decimals(args[0] if args else options.pop("decimals", 0)), options


def round_algorithm(*, formula: bool = False, ulps=None) -> RoundAlgorithm:
    """A named algorithm of ``round``: ``formula``, PyTorch's kernel sequence for ``decimals`` d != 0 (the CPUs' and CUDA's):
    ``nearbyint(x * c) / c`` for d > 0 and ``nearbyint(x / c) * c`` for d < 0, every step rounded to nearest in the
    compute format's own range (overflow to infinity, subnormal results), then into the output, with c the kernel's
    constant for 10**|d| in the compute format: ``fl_C(10**|d|)`` for |d| <= 22, the cast of a double within ``ulps``
    (``pow``'s, default 1) of it past that, and an infinity where 10**|d| is past the compute format, which makes every
    output NaN. The CPUs compute the 16-bit formats in float32, the default compute format; CUDA computes them in the
    tensor's own format, ``compute=<that format>``. Its bounds are measured from ``round``'s reference and not joined
    with it, so an infinity where ``x * c`` overflows is covered here and not by the default. With d = 0 it is ``round``
    itself. Proof: ``proofs/rounding_integer.md``, ``round`` with ``decimals``."""
    if not formula:
        raise ValueError("round_algorithm takes its method, formula")
    return RoundAlgorithm(ulps)


__all__ = ["RoundAlgorithm", "ceil", "floor", "frac", "modf", "round", "round_algorithm", "round_half_away_from_zero", "trunc"]
