"""The regularized incomplete gamma functions (internal): regularized_gamma_p and regularized_gamma_q, their gradients in
x, and their named algorithm. ``exactref.special`` re-exports the public names. Proof: ``proofs/regularized_gamma.md``
(``foundations.md``, Lemma I)."""

from __future__ import annotations

import functools
import math

from .. import _native
from .._array import Array
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, register
from ..convert import asarray
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, float32, float64, get_format, uint8
from ..result import Bounds, Result, check_ulps
from ._operands import Operand, grad_operand, operand
from ._paths import BinaryAlgorithm
from ._product_core import combined
from ._rounding import MAX_PRECISION, bound_precision, compute_format, encode_options, tolerance_ulps
from .any_of import _widest
from .elementwise import _SCALARS, _inputs, multiply, subtract
from .functions import DEFAULT_ULPS, _TILE, _data, _decided
from .functions import _forward as _function_forward

DEFAULT_ULPS["regularized_gamma_p"] = DEFAULT_ULPS["regularized_gamma_q"] = DEFAULT_ULPS["exp"]
_LIMITATIONS = ("the gradient is in x only, as PyTorch's; x must have the output's shape for it",)
for _name, _what in (("regularized_gamma_p", "P(a, x)"), ("regularized_gamma_q", "Q(a, x) = 1 - P(a, x)")):
    register(OpSpec(_name, boundaries={"function": Boundary("function", f"{_what}: one library function of the pair per element")},
                    guarantee="correctly_rounded"))
    register(OpSpec(f"{_name}.backward",
                    boundaries={"grad_x": {"derivative": Boundary("function", "the derivative in x, +-x**(a - 1) e**(-x) / Gamma(a), one library "
                                                                  "function per element with no exponent limit"),
                                           "product": Boundary("round", "grad * derivative")}},
                    guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,) + _LIMITATIONS))


_FN = {"regularized_gamma_p": (120, 122), "regularized_gamma_q": (121, 123)}  # the C codes FN_IGP, FN_IGQ and their derivatives'


def _code(op: str, gradient: bool = False) -> int:
    """The C code of P or Q (op the operation's name, or its backward's), or of its derivative in x."""
    return _FN[op.split(".")[0]][1 if gradient else 0]


def _counted(x):
    """A bool array as the integers 0 and 1; anything else as given."""
    if isinstance(x, _SCALARS):
        return x
    X = operand(x)
    return Operand(asarray(X.array, uint8)) if X.array.dtype.kind == "bool" else X


def _pair(op: str, a, x) -> tuple:
    """The operands broadcast to their common shape (NumPy rules), their promoted format, and the shape: real, integer
    or bool operands only."""
    (A, X), fmt, _, shape = _inputs(op, _counted(a), _counted(x))
    if fmt.kind == "complex":
        raise TypeError(f"{op} takes real, integer and bool inputs, not complex ones")
    return A, X, fmt, shape


def _reference(op: str, G: Operand | None, A: Operand, X: Operand, out: Format, rounding, overflow, workers) -> tuple:
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    shape = X.array.shape
    gd = (None, None, False) if G is None else _data(G.array)
    calls = [functools.partial(_native.binary_reference, _code(op, G is not None), *gd, *_data(A.array), *_data(X.array), out._layout, *codes, MAX_PRECISION, i0, i1)
             for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), op, shape), 3)
    return Array(out, shape, encodings), encodings, ExactArray._from_storage(shape, 1, flags, midpoints), codes


def _stored(O: Operand, arguments) -> tuple:
    radius, marks = O.radius(*arguments), O.marks(*arguments)
    return ((None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")), (None if marks is None else bytes(marks))


def _forward(op: str, a, x, dtype, rounding, overflow, workers, backward, given_ulps=None) -> Result:
    A, X, fmt, shape = _pair(op, a, x)
    integer = fmt.kind in ("int", "uint", "bool")
    base = float32 if integer else fmt
    held = float32 if integer else None
    out = get_format(dtype) if dtype is not None else base
    if out.kind != "float":
        raise TypeError(f"{op}'s output dtype must be a floating-point format, got {out.name}")
    rounded, encodings, exact, codes = _reference(op, None, A, X, out, rounding, overflow, workers)
    tiles = _native.tiles(math.prod(shape), _TILE)
    ad, xd = _data(A.array), _data(X.array)
    held_layout = None if held is None else held._layout

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, base)
        u = tolerance_ulps(given_ulps if ulps is None else ulps, DEFAULT_ULPS[op])
        arguments = (compute, ulps, flush, standard, workers)
        (sa, ma), (sx, mx) = _stored(A, arguments), _stored(X, arguments)
        w = bound_precision(C, out)
        calls = [functools.partial(_native.binary_bounds, _code(op), 0, *ad, *sa, ma, *xd, *sx, mx, C._layout, held_layout, flush, u.numerator, u.denominator,
                                   out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), op, shape), 4)
        return {"y": Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, base)
        an, xn = _data(A.normal(compute, flush, workers)), _data(X.normal(compute, flush, workers))
        calls = [functools.partial(_native.binary_normal, _code(op), *an, *xn, C._layout, held_layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {"y": Array(out, shape, b"".join(_decided(_native.run(calls, workers), op, shape)))}

    return Result(op, "correctly_rounded", {"y": rounded}, {"y": exact}, tolerance, backward, normal)


def _gradient_operands(op: str, a, x, grad) -> tuple:
    A, X, fmt, shape = _pair(op, a, x)
    x_shape = x.array.shape if isinstance(x, Operand) else operand(x).array.shape if not isinstance(x, _SCALARS) else ()
    if tuple(x_shape) != tuple(shape):
        raise ValueError(f"{op}'s gradient in x needs x of the output's shape {shape}, got {tuple(x_shape)}")
    if fmt.kind != "float":
        raise TypeError(f"{op}'s gradient needs floating-point inputs, got {fmt.name}")
    # the gradient is in x: an integer x has none, though it may be read as a floating-point operand
    G = grad_operand(op, grad, shape, fmt, operands=[operand(_counted(x))] if not isinstance(x, _SCALARS) else [])
    return A, X, G, fmt, shape


def _default_gradient(op: str, a, x, grad, dtype, rounding, overflow, workers) -> Result:
    """The gradient in x with the default model, fl(g D) (proofs/regularized_gamma.md, The backward)."""
    A, X, G, fmt, shape = _gradient_operands(op, a, x, grad)
    out = get_format(dtype) if dtype is not None else fmt
    rounded, encodings, exact, codes = _reference(f"{op}.backward", G, A, X, out, rounding, overflow, workers)
    tiles = _native.tiles(math.prod(shape), _TILE)
    ad, xd, gd = _data(A.array), _data(X.array), _data(G.array)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, fmt)
        u = tolerance_ulps(ulps, DEFAULT_ULPS[op])
        arguments = (compute, ulps, flush, standard, workers)
        (sg, mg), (sa, ma), (sx, mx) = _stored(G, arguments), _stored(A, arguments), _stored(X, arguments)
        w = bound_precision(C, out)
        calls = [functools.partial(_native.binary_gradient_bounds, _code(op, True), *gd, *sg, mg, *ad, *sa, ma, *xd, *sx, mx, C._layout, flush, u.numerator,
                                   u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), f"{op}.backward", shape), 4)
        b = Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))
        return {"g": _widest(rounded, [b], workers, hold=True)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, fmt)
        gn, an, xn = (_data(O.normal(compute, flush, workers)) for O in (G, A, X))
        calls = [functools.partial(_native.binary_gradient_normal, _code(op, True), *gn, *an, *xn, C._layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {"g": Array(out, shape, b"".join(_decided(_native.run(calls, workers), f"{op}.backward", shape)))}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined(f"{op}.backward", {"grad_x": inner})


def _formula_gradient(op: str, a, x, grad, dtype, rounding, overflow, workers, given_ulps=None) -> Result:
    """The gradient in x by PyTorch's formula as written (``derivatives.yaml``): grad * exp((a - 1) log(x) - x - lgamma(a)),
    negated for Q, each tensor operation rounded to the dtype and each library function within ulps; the reference is
    the gradient's own (proofs/regularized_gamma.md, `formula`)."""
    A, X, G, fmt, shape = _gradient_operands(op, a, x, grad)
    out = get_format(dtype) if dtype is not None else fmt
    rounded, _, exact, _ = _reference(f"{op}.backward", G, A, X, out, rounding, overflow, workers)
    steps = []

    def chain() -> Result:
        if not steps:
            # the library functions (log, lgamma, exp) within the algorithm's ulps where a query gives none
            def library(name, v, code=None):
                return _function_forward(name, v, fmt, Rounding.NEAREST_EVEN, None, workers, None, code, given_ulps)

            t = multiply(subtract(A, 1.0, dtype=fmt, workers=workers), library("log", X), dtype=fmt, workers=workers)
            t = subtract(subtract(t, X, dtype=fmt, workers=workers), library("log_gamma", A), dtype=fmt, workers=workers)
            g = multiply(G, -1.0, dtype=fmt, workers=workers) if op == "regularized_gamma_q" else G
            steps.append(multiply(g, library("exp", t), dtype=out, rounding=rounding, overflow=overflow, workers=workers))
        return steps[0]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {"g": _widest(rounded, [chain()._bounds_of(compute, ulps, flush, standard, workers)], workers, hold=False)}

    def normal(compute, flush, workers=None):
        return {"g": chain().normal(compute, flush_to_zero=flush, workers=workers)}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined(f"{op}.backward", {"grad_x": inner})


@ieee
def _p_backward(a, x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                workers: int | None = None) -> Result:
    """The gradient of ``regularized_gamma_p(a, x)`` in ``x`` for the output gradient ``grad``:
    ``grad * x**(a - 1) e**(-x) / Gamma(a)``, with Gamma's sign, each element the exact value rounded once; none in
    ``a``, as PyTorch. ``x`` must have the output's shape. ``tolerance()`` bounds ``fl(grad * D)`` with the derivative
    ``D`` one library function within ``ulps`` of its exact value in the compute format and no exponent limit,
    joined with the reference; PyTorch's formula is ``regularized_gamma_p_algorithm(formula=True)``. Where the
    derivative does not exist the value is PyTorch's formula by IEEE rules on exact values, with Gamma's sign.
    Proof: ``proofs/regularized_gamma.md``."""
    return _default_gradient("regularized_gamma_p", a, x, grad, dtype, rounding, overflow, workers)


@ieee
def _q_backward(a, x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                workers: int | None = None) -> Result:
    """The gradient of ``regularized_gamma_q(a, x)`` in ``x``: ``-grad * x**(a - 1) e**(-x) / Gamma(a)``, as
    ``regularized_gamma_p.backward`` describes. Proof: ``proofs/regularized_gamma.md``."""
    return _default_gradient("regularized_gamma_q", a, x, grad, dtype, rounding, overflow, workers)


@ieee
def regularized_gamma_p(a, x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                        workers: int | None = None) -> Result:
    """The regularized lower incomplete gamma function ``P(a, x)`` (``torch.igamma``), elementwise with broadcasting
    (NumPy rules): the exact value rounded once.

    ``P(a, x) = x**a e**(-x) sum_k x**k / Gamma(a + k + 1)`` on the whole real domain where it is real: every ``a`` for
    ``x > 0``, and an integer ``a`` for ``x < 0`` (PyTorch gives NaN for ``a < 0`` and for ``x < 0``). An integer
    ``a <= 0`` gives 1; at ``x = 0`` the value is 0 for ``a > 0`` and an infinity for a negative non-integer ``a``;
    ``x = inf`` gives 1 for finite ``a``, ``x = -inf`` with an integer ``a >= 1`` gives ``(-1)**a inf``, and ``a = inf``
    gives 0 for finite ``x >= 0``; NaN elsewhere off the domain. ``P(2, -1)`` is 1 exactly
    (``Q(2, x) = e**(-x) (1 + x)``). Each output element is rounded to ``dtype`` (default: the inputs' promoted format;
    integer and bool inputs give float32) from strict enclosures refined until the rounding is certain. From
    ``a = 2**16``, where P's series or Q's recurrence would cost more than Temme's uniform asymptotic expansion (large
    ``a`` with ``x`` near or above ``a``), the value comes from that expansion with its remainder bounded; for ``x < 0``
    and an integer ``a``, an alternating series of Kummer's transformation where ``-x <= (a + 1) / 2``, in few terms,
    and the finite form ``e**(-x)`` times the truncated exponential series where ``-x >= 2 a``, in ``a`` terms. No
    finite input passes the work cap. For ``a`` from 2**22 to about 2**30, where Temme's expansion is the only method,
    it reaches about 8800 bits at 2**22 and the precision cap from 2**30; an element that needs more raises
    ``ReferenceUnavailableError`` (none is known).

    ``tolerance()`` bounds an implementation whose P is within ``ulps`` units in the last place of the exact value in
    the compute format (default 1), then rounded to the output. ``a`` and ``x`` may also be earlier results, bounded
    where their boxes lie in ``a > 0``, ``x > 0``. Proof: ``proofs/regularized_gamma.md``.
    """
    sources = (a, x)

    def backward(grad, **options):
        return _p_backward(*sources, grad, **options)

    return _forward("regularized_gamma_p", a, x, dtype, rounding, overflow, workers, backward)


@ieee
def regularized_gamma_q(a, x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                        workers: int | None = None) -> Result:
    """The regularized upper incomplete gamma function ``Q(a, x) = 1 - P(a, x)`` (``torch.igammac``), elementwise with
    broadcasting: the exact value rounded once, as ``regularized_gamma_p`` describes. Far above ``a`` (``x >= a + 1``
    and ``x >= 49``) it is computed directly, however small: by Legendre's continued fraction, or from ``a = 2**16`` by
    Temme's expansion where that costs less, unless for ``a > 1`` the bounds of DLMF 8.10.1 first place it far below
    every format's range. Proof: ``proofs/regularized_gamma.md``.
    """
    sources = (a, x)

    def backward(grad, **options):
        return _q_backward(*sources, grad, **options)

    return _forward("regularized_gamma_q", a, x, dtype, rounding, overflow, workers, backward)


regularized_gamma_p.backward = _p_backward
regularized_gamma_q.backward = _q_backward


class IncompleteGammaAlgorithm(BinaryAlgorithm):
    """A named algorithm of regularized_gamma_p or _q: ``formula`` (the gradient by PyTorch's formula as written). The
    forward is the operation's own; ``ulps`` replaces the default library ulps in queries that give none."""

    def __init__(self, op: str, formula: bool, ulps) -> None:
        if not formula:
            raise ValueError(f"{op}_algorithm takes one of its methods")
        self.op = op
        self.formula = formula
        self.ulps = check_ulps(ulps)
        self.name = f"{op}_formula"
        self.description = f"{op} with PyTorch's gradient formula"

    def _forward(self, x, dtype, rounding, overflow, workers) -> Result:
        a, xx = x
        return _forward(self.op, a, xx, dtype, rounding, overflow, workers, None, self.ulps)

    def _backward(self, x, grad, dtype, rounding, overflow, workers) -> Result:
        a, xx = x
        return _formula_gradient(self.op, a, xx, grad, dtype, rounding, overflow, workers, self.ulps)["grad_x"]


def regularized_gamma_p_algorithm(*, formula: bool = False, ulps=None) -> IncompleteGammaAlgorithm:
    """A named algorithm of regularized_gamma_p: ``formula`` (PyTorch's gradient formula,
    ``grad * exp((a - 1) log(x) - x - lgamma(a))``). Its queries take the inputs as ``a, x``. Proof:
    ``proofs/regularized_gamma.md``."""
    return IncompleteGammaAlgorithm("regularized_gamma_p", formula, ulps)


def regularized_gamma_q_algorithm(*, formula: bool = False, ulps=None) -> IncompleteGammaAlgorithm:
    """A named algorithm of regularized_gamma_q: ``formula`` (PyTorch's gradient formula, the negation of P's). Proof:
    ``proofs/regularized_gamma.md``."""
    return IncompleteGammaAlgorithm("regularized_gamma_q", formula, ulps)
