"""The compositions (internal): gelu (and its tanh form), silu, and softplus, their gradients, and their named
algorithms. ``exactref.nn.activation`` re-exports the public names. Proofs: ``proofs/gelu.md``, ``proofs/silu.md``,
``proofs/softplus.md``."""

from __future__ import annotations

import functools
import itertools
import math
import operator
import struct
from array import array
from fractions import Fraction

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, default_compute, register
from ..convert import asarray
from ..formats import Format, Rounding, _float_codes, float32, float64, get_format, uint8
from ..result import Bounds, Result, check_ulps
from ._operands import Operand, grad_operand, integers_read_as, operand
from ._paths import ElementwiseAlgorithm
from ._product_core import combined
from ._rounding import MAX_PRECISION, bound_precision, compute_format, encode_options, output_format, tolerance_ulps
from .any_of import _widest, any_of
from .divide import _quotient
from .elementwise import add, multiply, subtract
from .functions import _TILE, DEFAULT_ULPS, _bounds_from, _data, _decided, _forward
from .gemm import gemm
from .special import _polynomial

_FUNCTION = "one library function per element with no exponent limit"
register(OpSpec("gelu", boundaries={"function": Boundary("function", "C = erfc(-x / sqrt 2), or 1 + tanh(w) for approximate='tanh': " + _FUNCTION),
                                    "half": Boundary("round", "x / 2"), "product": Boundary("round", "(x / 2) * C")},
                guarantee="correctly_rounded"))
register(OpSpec("silu", boundaries={"exponential": Boundary("function", "exp(-x): " + _FUNCTION),
                                    "sum": Boundary("round", "1 + exponential, with no exponent limit"), "quotient": Boundary("round", "x / sum")},
                guarantee="correctly_rounded"))
register(OpSpec("softplus", boundaries={"exponential": Boundary("function", "exp(beta x): " + _FUNCTION),
                                        "logarithm": Boundary("function", "log1p(exponential): " + _FUNCTION),
                                        "quotient": Boundary("round", "logarithm / beta")},
                guarantee="correctly_rounded"))
for _name, _derivative in (("gelu", "Phi(x) + x phi(x), or the tanh form's"), ("silu", "s (1 + x (1 - s)), s = sigmoid(x)")):
    register(OpSpec(f"{_name}.backward",
                    boundaries={"grad_x": {"derivative": Boundary("function", f"{_name}'s derivative, {_derivative}: " + _FUNCTION),
                                           "product": Boundary("round", "grad * derivative")}},
                    guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("softplus.backward",
                boundaries={"grad_x": {"exponential": Boundary("function", "E = exp(beta x): " + _FUNCTION),
                                       "product": Boundary("round", "grad * E, with no exponent limit"),
                                       "sum": Boundary("round", "E + 1, with no exponent limit"),
                                       "quotient": Boundary("round", "product / sum")}},
                guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))

# the C's codes (activation.c, elementary.c)
_CODE = {"gelu": 140, "gelu_tanh": 141, "silu": 142, "softplus": 143}
# each default model's library ulps: erfc's, tanh's, exp's, and log1p's (softplus's exp and log1p take one ulps; log1p's
# default is the larger)
_ULPS = {"gelu": DEFAULT_ULPS["erfc"], "gelu_tanh": DEFAULT_ULPS["tanh"], "silu": DEFAULT_ULPS["exp"], "softplus": DEFAULT_ULPS["log1p"]}

# PyTorch's constants, as C's double literals give them (Gelu.h, Activation.cpp), then held in the compute format
_SQRT1_2 = 0.7071067811865476  # M_SQRT1_2
_GELU_BETA = 1.4142135623730951 * 1.1283791670955126 * 0.5  # kGeluBeta = M_SQRT2 * M_2_SQRTPI * 0.5
_PDF_BETA = 1.1283791670955126 * 0.7071067811865476 * 0.5  # gelu backward's kBeta = M_2_SQRTPI * M_SQRT1_2 * 0.5
_KAPPA = 0.044715


def _float_input(op: str, x, backward: bool = False) -> Operand:
    """The input as an operand; an integer or bool array (bool as the integers 0 and 1) keeps its exact values, read as
    converted to float32 first, as erf reads one (``integers_read_as``). A ``backward`` refuses one: it has no gradient."""
    X = operand(x)
    kind = X.array.dtype.kind
    if backward and kind in ("int", "bool"):
        raise TypeError(f"{op} backward needs floating-point inputs, got {X.array.dtype.name}")
    if kind in ("int", "bool"):
        return integers_read_as(Operand(asarray(X.array, uint8)) if kind == "bool" else X, float32)
    if kind != "float":
        raise TypeError(f"{op} takes real inputs, not {X.array.dtype.name}")
    return X


def _kernel_input(X: Operand) -> Operand:
    """The values a kernel computes on: an integer input converted to float32, as given otherwise."""
    return Operand(asarray(X.array, float32)) if X.array.dtype.kind == "int" else X


def _base(X: Operand) -> Format:
    """The format the model starts from: the input's, float32 for integers."""
    return float32 if X.array.dtype.kind == "int" else X.array.dtype


def _gelu_name(approximate) -> str:
    if approximate not in ("none", "tanh"):
        raise ValueError(f"gelu's approximate is 'none' or 'tanh', not {approximate!r}")
    return "gelu" if approximate == "none" else "gelu_tanh"


def _beta(beta) -> Fraction:
    """softplus's beta as an exact value: a finite nonzero real that float64 holds."""
    if isinstance(beta, bool) or not isinstance(beta, (int, float, Fraction)):
        raise TypeError(f"softplus's beta must be a real number, not {type(beta).__name__}")
    if isinstance(beta, float) and not math.isfinite(beta):
        raise ValueError("softplus's beta must be finite")
    value = Fraction(beta)
    if value == 0:
        raise ValueError("softplus's beta must not be 0 (log(2) / beta has no value there)")
    try:
        held = float(value)
    except OverflowError:
        held = math.inf
    if not math.isfinite(held) or Fraction(held) != value:
        raise ValueError(f"softplus's beta must be a value float64 holds, not {beta!r}")
    return value


def _parts(beta: Fraction | None) -> tuple[int, int]:
    """beta as m 2**e for the C (0, 0 for none)."""
    if beta is None:
        return 0, 0
    n, d = beta.numerator, beta.denominator
    e = -(d.bit_length() - 1)
    while n % 2 == 0:
        n //= 2
        e += 1
    return n, e


def _reference(name: str, G: Operand | None, X: Operand, out: Format, rounding, overflow, workers, beta) -> tuple:
    """The rounded array, its bytes, the exact entries and the encoding codes of ``name`` at ``X``, or with ``G`` of its
    gradient ``G * derivative``."""
    from ..exact import ExactArray

    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    shape = X.array.shape
    op = name.replace("_tanh", "") + (".backward" if G is not None else "")
    gd = (None, None, False) if G is None else _data(G.array)
    calls = [functools.partial(_native.function_reference, _CODE[name], *gd, *_data(X.array), out._layout, *codes, MAX_PRECISION, i0, i1,
                               *_parts(beta)) for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), op, shape), 3)
    return Array(out, shape, encodings), encodings, ExactArray._from_storage(shape, 1, flags, midpoints), codes


def _stored(O: Operand, arguments) -> tuple:
    radius, marks = O.radius(*arguments), O.marks(*arguments)
    return ((None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")), None if marks is None else bytes(marks)


def _default(name: str, X: Operand, G: Operand | None, out: Format, rounding, overflow, workers, beta, backward=None, given_ulps=None) -> Result:
    """The default model of ``name`` (forward, or with ``G`` the gradient): the reference, the bounds of the model with
    each library function within ``ulps`` and no exponent limit, joined with the reference, and the normal answer."""
    rounded, encodings, exact, codes = _reference(name, G, X, out, rounding, overflow, workers, beta)
    fmt = _base(X)
    shape = X.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    op = name.replace("_tanh", "") + (".backward" if G is not None else "")
    key = "g" if G is not None else "y"
    xd = _data(X.array)
    gd = (None, None, False) if G is None else _data(G.array)
    pm, pe = _parts(beta)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, fmt)
        u = tolerance_ulps(given_ulps if ulps is None else ulps, _ULPS[name])
        arguments = (compute, ulps, flush, standard, workers)
        (rx, mx) = _stored(X, arguments)
        (rg, mg) = ((None, False), None) if G is None else _stored(G, arguments)
        w = bound_precision(C, out)
        calls = [functools.partial(_native.activation_bounds, _CODE[name], pm, pe, *gd, *rg, mg, *xd, *rx, mx, C._layout, flush, u.numerator, u.denominator,
                                   out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), op, shape), 4)
        b = Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))
        return {key: _widest(rounded, [b], workers, hold=True)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, fmt)
        xn = _data(X.normal(compute, flush, workers))
        gn = (None, None, False) if G is None else _data(G.normal(compute, flush, workers))
        calls = [functools.partial(_native.activation_normal, _CODE[name], pm, pe, *gn, *xn, C._layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {key: Array(out, shape, b"".join(_decided(_native.run(calls, workers), op, shape)))}

    return Result(op, "correctly_rounded", {key: rounded}, {key: exact}, tolerance, backward, normal)


def _forward_result(name: str, x, dtype, rounding, overflow, workers, beta=None, backward=None, given_ulps=None) -> Result:
    X = _float_input(name.replace("_tanh", ""), x)
    out = output_format(dtype, _base(X))
    return _default(name, X, None, out, rounding, overflow, workers, beta, backward, given_ulps)


def _gradient_result(name: str, x, grad, dtype, rounding, overflow, workers, beta=None, given_ulps=None) -> Result:
    op = name.replace("_tanh", "")
    X = _float_input(op, x, backward=True)
    fmt = _base(X)
    G = grad_operand(op, grad, X.array.shape, fmt, operands=(X,))
    out = output_format(dtype, fmt)
    return combined(f"{op}.backward", {"grad_x": _default(name, X, G, out, rounding, overflow, workers, beta, None, given_ulps)})


# ---- The operations


@ieee
def _gelu_backward(x, grad, approximate: str = "none", *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                   overflow: str | None = None, workers: int | None = None) -> Result:
    """The gradient of ``gelu(x, approximate)`` for the output gradient ``grad``: ``grad * D`` with ``D = Phi(x) + x phi(x)``
    (the tanh form's ``C(w) / 2 + (x / 2)(1 - tanh(w)**2) w'(x)``), in ``x``'s shape and dtype, each element the exact
    value rounded once. ``tolerance()`` bounds ``fl(grad * D)`` with ``D`` one library function within ``ulps`` of its
    exact value with no exponent limit, joined with the reference: the sum PyTorch's formula forms, ``cdf + x pdf``,
    reaches values near the root (x about -0.75) from terms of size 1, and ``gelu_algorithm(formula=True)`` is that
    formula. At +-inf the value is PyTorch's formula's by IEEE rules: NaN. Proof: ``proofs/gelu.md``."""
    return _gradient_result(_gelu_name(approximate), x, grad, dtype, rounding, overflow, workers)


@ieee
def gelu(x, approximate: str = "none", *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """The Gaussian error linear unit, elementwise: ``x Phi(x) = (x / 2) erfc(-x / sqrt 2)``, or with
    ``approximate="tanh"`` its tanh form ``(x / 2)(1 + tanh(sqrt(2 / pi)(x + 0.044715 x**3)))``, 0.044715 the exact
    decimal; each element the exact value rounded once to ``dtype`` (default: the input's format; float32 for integer
    and bool inputs, which PyTorch rejects).

    A zero gives that zero; ``gelu(inf)`` is inf and ``gelu(-inf)`` is -0, the limit from below (PyTorch gives NaN there,
    from -inf times 0). Every other value is rounded from strict enclosures refined until the rounding is certain
    (``ReferenceUnavailableError`` if a precision cap is reached first); far in the negative tail the value is below
    every format's smallest step and is rounded as itself.

    ``tolerance()`` bounds ``fl(h C)`` with ``h = x / 2`` rounded and ``C`` (``erfc(-x / sqrt 2)``, or ``1 + tanh(w)``)
    one library function of the exact argument within ``ulps`` of its exact value (default 1, and 1.0001 for the tanh
    form) with no exponent limit, joined with the reference. PyTorch's ``h (1 + erf(fl(x alpha)))``, which cancels for
    negative x, is ``gelu_algorithm(formula=True)``, and its CPU forms with the polynomial erf
    ``gelu_algorithm(polynomial=True)``. ``x`` may also be an earlier result. Proof: ``proofs/gelu.md``."""
    name = _gelu_name(approximate)
    source = operand(x)

    def backward(grad, **options):
        return _gelu_backward(source, grad, approximate, **options)

    return _forward_result(name, x, dtype, rounding, overflow, workers, None, backward)


@ieee
def _silu_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """The gradient of ``silu(x)``: ``grad * s (1 + x (1 - s))`` with ``s = sigmoid(x)``, as ``gelu.backward``
    describes (its root is at x about -1.28); PyTorch's formula is ``silu_algorithm(formula=True)``. At +-inf the value
    is PyTorch's formula's by IEEE rules: NaN. Proof: ``proofs/silu.md``."""
    return _gradient_result("silu", x, grad, dtype, rounding, overflow, workers)


@ieee
def silu(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """The sigmoid linear unit (swish), elementwise: ``x / (1 + e**-x)``, each element the exact value rounded once
    (to the input's format, or float32 for integer and bool inputs, which PyTorch rejects).

    A zero gives that zero; ``silu(inf)`` is inf and ``silu(-inf)`` is -0, the limit (PyTorch gives NaN there). Every
    other value is rounded from strict enclosures; below about -88.7 in float32 the value is still not 0, and it is
    rounded as itself. ``tolerance()`` bounds ``fl(x / D)`` with ``E = exp(-x)`` within ``ulps`` of its exact value
    (default 1) and ``D = 1 + E`` rounded, both with no exponent limit, joined with the reference. PyTorch's chain,
    whose ``exp(-x)`` overflows to inf (giving -0), is ``silu_algorithm(formula=True)``. Proof: ``proofs/silu.md``."""
    source = operand(x)

    def backward(grad, **options):
        return _silu_backward(source, grad, **options)

    return _forward_result("silu", x, dtype, rounding, overflow, workers, None, backward)


@ieee
def _softplus_backward(x, grad, beta=1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                       workers: int | None = None) -> Result:
    """The gradient of ``softplus(x, beta)``: ``grad * sigmoid(beta x)``, each element the exact value rounded once.
    ``tolerance()`` bounds ``fl(fl(grad E) / fl(E + 1))`` with ``E = exp(beta x)`` within ``ulps`` (default 1.0001) and
    the inner roundings with no exponent limit, joined with the reference. Where ``beta x`` is +inf the value is that
    formula's by IEEE rules, NaN, and +-0 where it is -inf. PyTorch's kernel, ``grad`` past its threshold, is
    ``softplus_algorithm(threshold=20)``. Proof: ``proofs/softplus.md``."""
    return _gradient_result("softplus", x, grad, dtype, rounding, overflow, workers, _beta(beta))


@ieee
def softplus(x, beta=1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
             workers: int | None = None) -> Result:
    """Softplus, elementwise: ``log(1 + e**(beta x)) / beta`` at every input, each element the exact value rounded once
    (to the input's format, or float32 for integer and bool inputs, which PyTorch rejects).

    ``beta`` is a finite nonzero real that float64 holds, taken exactly. ``softplus(-inf)`` is a zero with beta's sign
    and ``softplus(inf)`` an infinity with beta's sign, the other way round for beta < 0: ``softplus(inf)`` is then -0
    and ``softplus(-inf)`` -inf. ``tolerance()`` bounds ``fl(L / beta)`` with ``E = exp(beta x)`` and ``L = log1p(E)``,
    each within ``ulps`` of its exact value (default 1.0001, log1p's) with no exponent limit, joined with the
    reference. PyTorch's kernel returns ``x`` where ``fl(beta x)`` passes its threshold
    (20), which differs from the value by ``log(1 + e**-(beta x)) / beta``: up to 580,163 ulp just above 20 in float64,
    reported as off here, and ``softplus_algorithm(threshold=20)`` is that kernel. Proof: ``proofs/softplus.md``."""
    b = _beta(beta)
    source = operand(x)

    def backward(grad, **options):
        return _softplus_backward(source, grad, beta, **options)

    return _forward_result("softplus", x, dtype, rounding, overflow, workers, b, backward)


gelu.backward = _gelu_backward
silu.backward = _silu_backward
softplus.backward = _softplus_backward


# ---- The methods: PyTorch's formulas as written, each tensor operation rounded and each library function within c ulps


def _held(value: float, fmt: Format) -> Array:
    """A constant as the format holds it, as a shape-(1,) array (broadcast)."""
    return asarray([value], fmt)


def _cells(r, size: int, shape: tuple) -> Operand:
    """A result's elements as a batch of 1 x 1 matrices, for gemm's fused-or-rounded product and sum."""
    return operand(r).take(range(size), shape + (1, 1))


def _filled(value: float, fmt: Format, shape: tuple) -> Array:
    one = asarray([value], fmt)
    return Array(fmt, shape, bytes(one.buffer) * math.prod(shape))


def _fma(a, b, c, size: int, shape: tuple, fmt: Format, workers) -> Result:
    """<a b + c>: gemm of 1 x 1 matrices, its product fused into the sum or rounded first, rounded to ``fmt``."""
    return operand(gemm(_cells(a, size, shape), _cells(b, size, shape), _cells(c, size, shape), dtype=fmt, workers=workers)).take(range(size), shape)


def _either_form(h, E, size: int, shape: tuple, wide: Format, last: dict) -> list[Result]:
    """y = fl(h fl(1 + E)) (the source's form) and fma(h, E, h) (the Linux build's), each then rounded to the output.
    fl(1 + E), the product, and the rounding to the output are bounded at the ends of their inputs' ranges (``_at_ends``),
    and the fma over the box of h's and E's (``_shared_fma``), where h is one value in both of its slots."""
    workers = last["workers"]
    S = _at_ends((E,), lambda e: add(e, 1.0, dtype=wide, workers=workers))
    plain = _at_ends((S, h), lambda s, a: multiply(s, a, **last), product=True)
    fused = _at_ends((_shared_fma(h, E, size, shape, wide, workers),), lambda v: multiply(v, 1.0, **last))
    return [plain, fused]


def _shared_fma(h, E, size: int, shape: tuple, wide: Format, workers) -> _Held:
    """fma(h, E, h) with one h in both slots (gemm's one-term product, fused or rounded first, ``_fma``): its bounds,
    where neither input's bounds have a flag, over the box of their finite ranges (proofs/gelu.md, The last steps over a
    box). The fused value fl(h (1 + E)) is monotone in each input, so it lies within the hull of the step's bounds at
    the corners: (h's low end, E's low end if that h is above 0, else E's high end) and (h's high end, E's high end if
    that h is above 0, else E's low end) where every E is at least -1, all four corners elsewhere (fast: ``_exact_fma``).
    The product rounded first, fl(fl(h E) + h) = fl(h (1 + E) + d) with fl(h E)'s error d, is not monotone in h (d
    jumps at each power of two of h E), so where h's range is more than one value that hull is widened by d's and the
    corners' roundings' reach (``widened``). For one h it is monotone in E. The step's own bounds elsewhere."""
    own = _fma(h, E, h, size, shape, wide, workers)
    p = wide.precision
    fast = _exact_fma(wide, lambda corner: (corner[0], corner[1], corner[0]))

    def at(a: Array, e: Array, arguments: tuple) -> Bounds:
        found = fast((a, e), arguments)
        return _fma(a, e, a, size, shape, wide, workers).bounds(*arguments) if found is None else found

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        arguments = (compute, ulps, flush, standard, workers)
        (a0, a1, clean_a), (e0, e1, clean_e) = _ends_of(h, arguments), _ends_of(E, arguments)
        clean = (int.from_bytes(clean_a, "little") & int.from_bytes(clean_e, "little")).to_bytes(len(clean_a), "little")
        if not clean.count(1):
            return own.bounds(*arguments)
        # 1 where E's low end is at least -1 (above the value below -1): fl(h (1 + E)) rises with h there
        rising = _sign_mask(e0, -1.0 - 2.0 ** (1 - p))
        if int.from_bytes(rising.translate(bytes([1, 0] + [0] * 254)), "little") & int.from_bytes(clean, "little"):
            corners = list(itertools.product((a0, a1), (e0, e1)))
        else:
            corners = [(a0, _picked(_sign_mask(a0, 0.0), e1, e0)), (a1, _picked(_sign_mask(a1, 0.0), e0, e1))]
        center = own.array
        joined = _past_overflow(center, _widest(center, [at(a, e, arguments) for a, e in corners], workers), workers)
        # 1 where h's range is more than one value
        spread = _sign_mask(subtract(a1, a0, dtype=wide, workers=workers).rounded, 0.0)
        C = wide if compute is None else get_format(compute)
        if (int.from_bytes(spread, "little") & int.from_bytes(clean, "little")):
            joined = widened(center, joined, ((a0, a1), (e0, e1)), spread, C, flush, workers)
        if C.precision >= wide.precision:
            joined = held(center, joined, a0, a1, rising, flush, workers)
        return joined if not clean.count(0) else _stitch(clean, joined, own.bounds(*arguments), joined)

    def held(center: Array, b: Bounds, a0: Array, a1: Array, rising: bytes, flush: bool, workers) -> Bounds:
        """b with the end on the other side of 0 held at 0 where E is at least -1 (``rising``) and h has one sign, at
        least 2**e in magnitude with flush, 2**e ``wide``'s smallest normal number (C holds ``wide``'s values): the
        fma's value then has h's sign or is 0, at one h as over a range of them."""
        n = b.low.size
        tiny = 2.0 ** (wide.emin - wide.precision + 1)
        least = (2.0 ** wide.emin if flush else 0.0) - tiny
        mask = int.from_bytes(rising, "little")

        def where(m: int, a: Array, threshold: float) -> bytes:
            # 1 where m has a 1 and a is above threshold
            return (m & int.from_bytes(_sign_mask(a, threshold), "little")).to_bytes(n, "little")

        # 1 where h is at most 0 (at least 0) throughout and the high end is above 0 (the low end below it)
        minus_a1, minus_low = (multiply(t, -1.0, dtype=wide, workers=workers).rounded for t in (a1, b.low))
        negative = where(int.from_bytes(where(mask, minus_a1, least), "little"), b.high, 0.0)
        positive = where(int.from_bytes(where(mask, a0, least), "little"), minus_low, 0.0)
        if not negative.count(1) and not positive.count(1):
            return b
        low, high = b.low, b.high
        if negative.count(1):
            high = _picked(negative, high, Array.zeros(wide, high.shape))
        if positive.count(1):
            low = _picked(positive, low, Array.zeros(wide, low.shape))
        return _widest(center, [Bounds(Array.zeros(float64, low.shape), low, high, b.flags)], workers)

    def widened(center: Array, b: Bounds, ends: tuple, spread: bytes, C: Format, flush: bool, workers) -> Bounds:
        """b's range widened, where ``spread`` is 1, by W = RU((H (1 + 2 M) + 2**(e + 1)) 2**-p) where the compute
        format C is the step's ``wide``, else RU((H (3 + 4 M) + 2**(e + 2)) 2**-p), H the largest |h| and M the
        largest |E| (plus 2**e (3 + M) with flush), p and 2**e the precision and smallest normal number of the
        narrower of C and ``wide``, N, each end rounded outward in N; an end that passes N's largest value L stays at L
        with that infinity among the flags."""
        N = C if C.precision < wide.precision else wide
        p, e = N.precision, N.emin
        up = dict(dtype=wide, rounding=Rounding.TOWARD_POSITIVE, workers=workers)
        tiny = 2.0 ** (wide.emin - wide.precision + 1)

        def largest_magnitude(lo: Array, hi: Array) -> Array:
            # hi where lo + hi >= 0, else -lo
            larger = _sign_mask(add(lo, hi, dtype=wide, workers=workers).rounded, -tiny)
            return _picked(larger, multiply(lo, -1.0, dtype=wide, workers=workers).rounded, hi)

        (a0, a1), (e0, e1) = ends
        H, M = largest_magnitude(a0, a1), largest_magnitude(e0, e1)
        # W = RU((H (k + j M) + i 2**e) 2**-p), (k, j, i) = (1, 2, 2) or (3, 4, 4)
        k, j, i = (1.0, 2.0, 2.0) if C == wide else (3.0, 4.0, 4.0)
        width = multiply(H, add(multiply(M, j, **up).rounded, k, **up).rounded, **up).rounded
        width = multiply(add(width, i * 2.0 ** e, **up).rounded, 2.0 ** -p, **up).rounded
        if flush:
            width = add(width, multiply(add(M, 3.0, **up).rounded, 2.0 ** e, **up).rounded, **up).rounded
        low = subtract(b.low, width, dtype=N, rounding=Rounding.TOWARD_NEGATIVE, workers=workers).rounded
        high = add(b.high, width, dtype=N, rounding=Rounding.TOWARD_POSITIVE, workers=workers).rounded
        largest = float(N.max_finite)
        n = low.size
        flags, spreads = int.from_bytes(bytes(b.flags.buffer), "little"), int.from_bytes(spread, "little")

        def where(mask: int, a: Array, threshold: float) -> bytes:
            # 1 where mask has a 1 and a is above threshold
            return (mask & int.from_bytes(_sign_mask(a, threshold), "little")).to_bytes(n, "little")

        # 1 where an end passed L (NaN ends, no finite range, compare as neither)
        above, below = where(spreads, high, largest), where(spreads, multiply(low, -1.0, dtype=N, workers=workers).rounded, largest)
        if above.count(1):
            high = _picked(above, high, _filled(largest, N, high.shape))
            flags |= int.from_bytes(above, "little") * _native.FLAG_PLUS_INF
        if below.count(1):
            low = _picked(below, low, _filled(-largest, N, low.shape))
            flags |= int.from_bytes(below, "little") * _native.FLAG_MINUS_INF
        if N != wide:
            low, high = asarray(low, wide), asarray(high, wide)
        low, high = _picked(spread, b.low, low), _picked(spread, b.high, high)
        found = Bounds(Array.zeros(float64, low.shape), low, high, Array(uint8, low.shape, flags.to_bytes(n, "little")))
        return _widest(center, [found], workers)

    return _Held(own.array, bounds, own._normal, earlier=True)


def _erf_value(u, wide: Format, workers, polynomial: bool, exp_ulps, given_ulps) -> Result:
    """E = erf(u) within c ulps; with ``polynomial`` Abramowitz and Stegun's polynomial or that (a thread's scalar tail)."""
    library = _forward("erf", u, wide, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps)
    if not polynomial:
        return library
    return any_of(_polynomial(u, wide, Rounding.NEAREST_EVEN, None, workers, exp_ulps), library)


class _Form:
    """One form of a method's chain, as the two queries a method takes from a result: its bounds and its normal answer."""

    def __init__(self, bounds, normal) -> None:
        self._bounds, self._normal = bounds, normal

    def _bounds_of(self, compute, ulps, flush_to_zero: bool, standard: str, workers=None) -> Bounds:
        return self._bounds(compute, ulps, flush_to_zero, standard, workers)

    def normal(self, compute=None, *, flush_to_zero: bool = False, workers=None) -> Array:
        return self._normal(compute, flush_to_zero, workers)


# infinite_split's codes (1 or 2: +inf; 3 or 4: -inf; 2 or 4: also finite) as select_elements masks, and as _stitch's
_PLUS = bytes([0, 1, 1, 0, 0] + [0] * 251)
_MINUS = bytes([0, 0, 0, 1, 1] + [0] * 251)
_FINITE = bytes([0, 0, 1, 0, 1] + [0] * 251)
_SPLIT = bytes([0, 1, 2, 1, 2] + [0] * 251)
_NONZERO = bytes([0, 1, 1, 1, 1] + [0] * 251)
# flags as a mask: 1 where there is none
_CLEAN = bytes([1] + [0] * 255)
# flags as masks: 1 where they do not hold ANY; 1 where they hold +inf; -inf; NaN
_NOT_ANY = bytes(int(not k & _native.FLAG_ANY) for k in range(256))
_PLUS_FLAG = bytes(int(bool(k & _native.FLAG_PLUS_INF)) for k in range(256))
_MINUS_FLAG = bytes(int(bool(k & _native.FLAG_MINUS_INF)) for k in range(256))
_NAN_FLAG = bytes(int(bool(k & _native.FLAG_NAN)) for k in range(256))


class _Held(Operand):
    """An earlier result that holds a finite range (``_finite_part``, ``_shared_fma``, ``_at_ends``, ``_holding``): its
    bounds' ends are that range, and so are those of its elements taken."""

    __slots__ = ()

    def _mapped(self, values, bounds) -> Operand:
        found = Operand._mapped(self, values, bounds)
        return _Held(found.array, found._bounds, found._normal, found._earlier, found.held)


def _holding(r: Result) -> _Held:
    """A result as an earlier result holding its finite range (``_ends_of`` takes its ends, not its radius), also where
    a chain level takes its elements."""
    found = operand(r)
    return _Held(found.array, found._bounds, found._normal, found._earlier, found.held)


def _finite_part(b: Bounds, chosen: bytes) -> Operand:
    """An earlier result holding b's finite range [low, high] where ``chosen`` is 1 (the format's value nearest the
    range's midpoint, with a radius reaching both ends, rounded up; its bounds' ends low and high), and exactly 0
    elsewhere."""
    n, fmt, shape = b.low.size, b.low.dtype, b.low.shape
    low, high = b.low.reshape((n,)), b.high.reshape((n,))
    width = len(bytes(b.low.buffer)) // n
    data, radii = bytearray(width * n), bytearray(8 * n)
    i = chosen.find(1)
    while i >= 0:
        lo, hi = low.value((i,)).to_fraction(), high.value((i,)).to_fraction()
        held = asarray([float((lo + hi) / 2)], fmt)
        v = held.value((0,)).to_fraction()
        gap = max(v - lo, hi - v)
        r = float(gap)
        data[width * i:width * (i + 1)] = bytes(held.buffer)
        struct.pack_into("<d", radii, 8 * i, r if Fraction(r) >= gap else math.nextafter(r, math.inf))
        i = chosen.find(1, i + 1)
    values = Array(fmt, shape, bytes(data), byteorder=asarray([0.0], fmt).byteorder)
    ends = [Array(fmt, shape, _native.select_elements(chosen, bytes(values.buffer), bytes(e.buffer)), byteorder=e.byteorder) for e in (b.low, b.high)]
    found = Bounds(Array(float64, shape, bytes(radii)), *ends, Array.zeros(uint8, shape))
    return _Held(values, lambda compute, ulps, flush, standard, workers=None: found, lambda compute, flush, workers=None: values, earlier=True)


def _overflow_bounds(I: Result, center: Array, main: list, level, operands: tuple, pair: tuple, arguments: tuple) -> list[Bounds]:
    """_overflowed's bounds of each form for one query's arguments (compute, ulps, flush, standard, workers). The forms
    past I's overflow are those of level on the elements where I may be infinite (pair, level's at every element, where
    that is all of them), merged into main's."""
    workers = arguments[-1]
    found = [f._bounds_of(*arguments) for f in main]
    b = I._bounds_of(*arguments)
    n = b.low.size
    codes = _native.infinite_split(bytes(b.low.buffer), bytes(b.high.buffer), bytes(b.flags.buffer), b.low.dtype._layout, b.low.byteorder == "big", n)
    zeros = codes.count(0)
    if zeros == n:
        return found
    shape = b.low.shape
    picked = None
    if zeros:
        # only the elements where I may be infinite: the operands, I's bounds, and the center taken there
        on = codes.translate(_NONZERO)
        picked = array("q")
        i = on.find(1)
        while i >= 0:
            picked.append(i)
            i = on.find(1, i + 1)
        shape = (len(picked),)
        operands = tuple(o.take(picked, shape) for o in operands)
        b, center, codes = b.take(picked, shape), take_elements(center, picked, shape), codes.translate(None, b"\0")
    chain, infinite = pair if picked is None else level(operands, center, shape)
    fmt, k = b.low.dtype, b.low.size

    def filled(value: float) -> bytes:
        return bytes(asarray([value], fmt).buffer) * k

    plus, minus = codes.translate(_PLUS), codes.translate(_MINUS)
    infinities = Array(fmt, shape, _native.select_elements(minus, _native.select_elements(plus, filled(0.0), filled(math.inf)), filled(-math.inf)))
    signs = Array(fmt, shape, _native.select_elements(minus, filled(1.0), filled(-1.0)))
    off = [f._bounds_of(*arguments) for f in infinite(infinities, signs)]
    both = off
    chosen = codes.translate(_FINITE)
    if chosen.count(0) != k:
        part = [f._bounds_of(*arguments) for f in chain(_finite_part(b, chosen))]
        both = [_widest(center, [o, q], workers) for o, q in zip(off, part)]
    mask = codes.translate(_SPLIT)
    past = [_stitch(mask, o, o, w) for o, w in zip(off, both)]
    if picked is None:
        return past
    # each element taken back to its place, main's elsewhere
    places = array("q", bytes(8 * n))
    for j, i in enumerate(picked):
        places[i] = j
    merged = []
    for f, p in zip(found, past):
        arrays = []
        for a, c in zip(f._arrays(), p._arrays()):
            spread = _native.take_records(bytes(c.buffer), c.dtype.itemsize, places)
            arrays.append(Array(a.dtype, a.shape, _native.select_elements(on, bytes(a.buffer), spread), byteorder=a.byteorder))
        merged.append(Bounds(*arrays))
    return merged


def _overflowed(I: Result, center: Array, level, operands: tuple) -> list[_Form]:
    """The forms of a method's chain past an intermediate I that may overflow, I's value given to the chain as an
    operand. level(operands, center, shape) gives the pair (chain, infinite) for the method's ``operands`` (each an
    Operand), ``center``, and their shape: chain(I) the forms from I, and infinite(infinities, signs) those from an
    infinite I by IEEE rules (``infinities`` and ``signs`` hold it and its sign there, 0 and 1 elsewhere). An infinite
    earlier value bounds nothing, so chain(I) has no bound where I may be infinite, though PyTorch's chain is defined
    there by IEEE rules. Each form's bounds are taken per element by how I may be infinite (``infinite_split``): where it
    cannot be, chain(I)'s; where it can only be +-inf, infinite's; where it may be finite or infinite, the hull of those
    and of chain(I') for I' an earlier result holding I's finite range, measured from ``center``. The last two are
    evaluated on those elements only, level taking the operands there. The normal answers are chain(I)'s."""
    pair = level(operands, center, operands[0].array.shape)
    main = pair[0](I)
    found = {}

    def every(compute, ulps, flush, standard, workers=None) -> list[Bounds]:
        key = (compute, ulps, flush, standard)
        if key not in found:
            found[key] = _overflow_bounds(I, center, main, level, operands, pair, (compute, ulps, flush, standard, workers))
        return found[key]

    def form(k: int) -> _Form:
        def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
            return every(compute, ulps, flush, standard, workers)[k]

        def normal(compute, flush, workers=None) -> Array:
            return main[k].normal(compute, flush_to_zero=flush, workers=workers)

        return _Form(bounds, normal)

    return [form(k) for k in range(len(main))]


def _ends_of(I, arguments: tuple, infinities: bool = False) -> tuple:
    """The ends of the values I may hold for one query's arguments, and per element 1 where it has no flag: a chain's
    own value (a Result, or an earlier result holding a Result's finite range) holds an output of its step, so its finite
    range; a method's input that is an earlier result holds a value of its format within its radius of its midpoint,
    so the least and the greatest such value; an exact input its values. With ``infinities`` also per element 1 where
    I is those values (none where the ends are NaN) or the special values its flags name (no ANY), and nothing else,
    and its flags."""
    if isinstance(I, (Result, _Held)):
        b = I._bounds_of(*arguments) if isinstance(I, Result) else I.bounds(*arguments)
        low, high, known = b.low, b.high, None
    else:
        b = I.bounds(*arguments)
        if b is None:
            ones = bytes([1]) * I.array.size
            return (I.array, I.array, ones) + ((ones, bytes(I.array.size)) if infinities else ())
        x, r = I.array, b.tolerance
        n, big = x.size, (x.byteorder == "big", r.byteorder == "big")
        calls = [functools.partial(_native.box_ends, bytes(x.buffer), x.dtype._layout, big[0], bytes(r.buffer), float64._layout, big[1], n, i0, i1)
                 for i0, i1 in _native.tiles(n, _TILE)]
        found = _native.joined(_native.run(calls, arguments[-1]), 2) if calls else (b"", b"")
        low, high = Array(x.dtype, x.shape, found[0]), Array(x.dtype, x.shape, found[1])
        # the box's ends are NaN where the midpoint is not finite: they hold the values only where the finite range is empty
        known = int.from_bytes(_sign_mask(low, -math.inf), "little") | ~int.from_bytes(_sign_mask(b.low, -math.inf), "little")
    flags = bytes(b.flags.buffer)
    clean = flags.translate(_CLEAN)
    if not infinities:
        return low, high, clean
    usable = int.from_bytes(flags.translate(_NOT_ANY), "little")
    if known is not None:
        usable &= known
    return low, high, clean, usable.to_bytes(low.size, "little"), flags


def _sign_mask(a: Array, threshold: float) -> bytes:
    """Per element 1 where a's value is above ``threshold``, else 0."""
    edge = bytes(asarray([threshold], a.dtype).buffer)
    above = _native.above_mask(bytes(a.buffer), bytes(a.buffer), bytes(a.size), a.dtype._layout, a.byteorder == "big", edge, a.size)
    return above.translate(bytes([0, 1, 0] + [0] * 253))


def _picked(mask: bytes, if0: Array, if1: Array) -> Array:
    """Per element if1's where ``mask`` is 1, if0's elsewhere (one dtype and byte order)."""
    return Array(if0.dtype, if0.shape, _native.select_elements(mask, bytes(if0.buffer), bytes(if1.buffer)), byteorder=if0.byteorder)


def _exact_products(wide: Format, factor: float | None = None):
    """``_at_ends``'s fast bounds of multiply(a, b, dtype=wide) at a corner (a, b), or (a,) times ``factor``, or (a,)
    squared: exact operands' product rounded to nearest in ``wide`` with either tie (``product_ends``), as multiply's
    bounds give it where the compute format is ``wide``, nothing flushes and the standard is the normal one; None
    elsewhere."""

    def bounds(corner: tuple, arguments: tuple) -> Bounds | None:
        compute, _, flush, standard, workers = arguments
        if flush or standard != "normal" or (compute is not None and get_format(compute) != wide):
            return None
        a = corner[0]
        b = corner[1] if len(corner) > 1 else a if factor is None else asarray([factor], wide)
        n, shape = a.size, a.shape
        calls = [functools.partial(_native.product_ends, bytes(a.buffer), a.dtype._layout, a.byteorder == "big", bytes(b.buffer), b.dtype._layout,
                                   b.byteorder == "big", wide._layout, n, i0, i1) for i0, i1 in _native.tiles(n, _TILE)]
        low, high, flags = _native.joined(_native.run(calls, workers), 3) if calls else (b"", b"", b"")
        return Bounds(Array.zeros(float64, shape), Array(wide, shape, low), Array(wide, shape, high), Array(uint8, shape, flags))

    return bounds


def _exact_fma(wide: Format, arrange, negate: bool = False):
    """``_at_ends``'s fast bounds of the one-term gemm <a b + c> (with ``negate``, <c - a b>) in ``wide`` at a corner,
    (a, b, c) = arrange(corner), each an array of the corner's shape or a constant of one element: exact operands'
    fused and rounded-first values, each rounding to nearest in ``wide`` with either tie (``fma_ends``), as gemm's
    bounds give them where the compute format is ``wide``, nothing flushes and the standard is the normal one; None
    elsewhere."""

    def bounds(corner: tuple, arguments: tuple) -> Bounds | None:
        compute, _, flush, standard, workers = arguments
        if flush or standard != "normal" or (compute is not None and get_format(compute) != wide):
            return None
        operands = arrange(corner)
        n, shape = corner[0].size, corner[0].shape
        data = [x for o in operands for x in (bytes(o.buffer), o.dtype._layout, o.byteorder == "big")]
        calls = [functools.partial(_native.fma_ends, *data, wide._layout, negate, n, i0, i1) for i0, i1 in _native.tiles(n, _TILE)]
        low, high, flags = _native.joined(_native.run(calls, workers), 3) if calls else (b"", b"", b"")
        return Bounds(Array.zeros(float64, shape), Array(wide, shape, low), Array(wide, shape, high), Array(uint8, shape, flags))

    return bounds


def _past_overflow(center: Array, joined: Bounds, workers) -> Bounds:
    """The hull of a monotone step's bounds at the corners, ``joined``, with every finite value between an overflowing
    corner and another: where +inf is among the outputs beside a finite one or -inf, the finite range reaches the
    format's largest value L, and where -inf is beside a finite one or +inf, it reaches -L (a format without infinity
    overflows to NaN, of either sign: both then); the tolerance measured again from ``center``."""
    fmt, shape, n = joined.low.dtype, joined.low.shape, joined.low.size
    flags = bytes(joined.flags.buffer)
    infinities = flags.translate(bytes(1 if k & (_native.FLAG_PLUS_INF | _native.FLAG_MINUS_INF | _native.FLAG_NAN) else 0 for k in range(256)))
    if not infinities.count(1):
        return joined
    # 1 where the finite range is not empty
    finite = _sign_mask(joined.low, -math.inf)
    nan = 0 if fmt.has_infinity else _native.FLAG_NAN
    plus = flags.translate(bytes(1 if k & (_native.FLAG_PLUS_INF | nan) else 0 for k in range(256)))
    minus = flags.translate(bytes(1 if k & (_native.FLAG_MINUS_INF | nan) else 0 for k in range(256)))
    f, p, m = (int.from_bytes(b, "little") for b in (finite, plus, minus))
    up, down = ((x & (f | y)).to_bytes(n, "little") for x, y in ((p, m), (m, p)))
    if not (up.count(1) or down.count(1)):
        return joined
    largest = float(fmt.max_finite)
    high = _picked(up, joined.high, Array(fmt, shape, bytes(asarray([largest], fmt).buffer) * n))
    low = _picked(down, joined.low, Array(fmt, shape, bytes(asarray([-largest], fmt).buffer) * n))
    return _widest(center, [Bounds(Array.zeros(float64, shape), low, high, joined.flags)], workers)


def _nonempty(ends: list, n: int) -> list:
    """Per input (``ends``: its low and high ends, NaN where it has no finite range), as an int of byte masks, 1 where it
    has a finite range; an exact input (low is high) everywhere, its values its own (an infinity or NaN among them)."""
    all_ones = int.from_bytes(bytes([1]) * n, "little")
    return [all_ones if low is high else int.from_bytes(_sign_mask(low, -math.inf), "little") for low, high in ends]


def _infinite_corners(ends: list, plus: list, minus: list, shape: tuple) -> list:
    """The corners of inputs' ranges (``ends``: each input's low and high ends, NaN where it has no finite range) at which
    an infinity an input's flags name is a coordinate (``plus``, ``minus``: per input, as an int of byte masks, 1 where
    its flags hold +inf, -inf), the exact inputs there: its ends (its infinities where it has no finite range) and those
    infinities, and 0 for another input whose range holds 0 inside (an infinity times 0 is NaN, proofs/foundations.md,
    A step at the corners of its inputs' ranges). An exact input (low is high) is its values."""
    n = math.prod(shape)
    all_ones = int.from_bytes(bytes([1]) * n, "little")
    nonempty = _nonempty(ends, n)
    lists, extras = [], []
    for k, (low, high) in enumerate(ends):
        fmt = low.dtype
        if nonempty[k] != all_ones and (plus[k] | minus[k]):
            # no finite range: its infinities (NaN ends where it has none, an element with no value but NaN)
            fill = _picked(minus[k].to_bytes(n, "little"), low, _filled(-math.inf, fmt, shape))
            fill = _picked(plus[k].to_bytes(n, "little"), fill, _filled(math.inf, fmt, shape))
            inside = nonempty[k].to_bytes(n, "little")
            low, high = _picked(inside, fill, low), _picked(inside, fill, high)
        extra = [_picked(m.to_bytes(n, "little"), low, _filled(v, fmt, shape)) for m, v in ((plus[k], math.inf), (minus[k], -math.inf)) if m]
        others = functools.reduce(operator.or_, (plus[j] | minus[j] for j in range(len(ends)) if j != k), 0)
        if others and low is not high:
            # 1 where the range holds 0 (2 from above_mask: below and above it), beside another input's infinity
            crossing = _native.above_mask(bytes(low.buffer), bytes(high.buffer), bytes(n), fmt._layout, low.byteorder == "big",
                                          bytes(asarray([0.0], fmt).buffer), n).translate(bytes([0, 0, 1] + [0] * 253))
            zero = int.from_bytes(crossing, "little") & others
            if zero:
                extra.append(_picked(zero.to_bytes(n, "little"), low, Array.zeros(fmt, shape, byteorder=low.byteorder)))
        lists.append(([low] if low is high else [low, high]) + extra)
        extras.append(extra)
    return [c for c in itertools.product(*lists) if any(any(v is x for x in extra) for v, extra in zip(c, extras))]


def _at_ends(inputs: tuple, step, zero: bool = False, product: bool = False, fast=None, rising: bool = False, peak: float = 0.0):
    """step(*inputs) for a step that rounds a function of its uncertain inputs (each a Result or an Operand) that is
    monotone in each of them, as fl(1 + e), x / s, 1 / s, a product, or a one-term gemm of distinct inputs (or, with
    ``zero``, a function of one input monotone on each side of 0, as its square x x or <1 - x x>, whose every choice
    gives ``peak`` at 0): its bounds, where no input's bounds have the flag ANY, those that join step's bounds at every
    corner of the inputs' finite ranges as exact inputs (and at 0 where the input's range holds it): each corner's
    rounding at its own binade, the rounding being monotone; an infinity a flag names is one more corner, and a NaN
    one makes NaN possible (``with_specials``). step(*inputs)'s bounds elsewhere. Its value, normal
    answer, and its reach as an earlier result are step(*inputs)'s, its tolerance measured from that value: a Result
    where step gives one, else an earlier result holding the range (``_Held``). An input that is one value (an exact
    operand) gives one corner coordinate. Only the corners that hold the ends are evaluated: with ``zero`` the ends and
    0; with ``rising`` (the step rises with every input) all low ends and all high ends; with ``product``, a product
    q x (plus a rising further input c) whose q is at least 0 at (q's low end, x's low end) for x's low end above 0,
    else (q's high end, x's low end), and (q's high end, x's high end) for x's high end above 0, else (q's low end, x's
    high end), c at its low and its high end; the other corners' values lie between those, and their flags with them.
    Where a corner overflows beside one that does not, the values between reach the largest finite value on that side
    (``_past_overflow``). ``fast(corner, arguments)`` gives a corner's bounds as step's, or None where step's own are
    needed."""
    own = step(*inputs)
    result = isinstance(own, Result)
    center = own._single() if result else own.array

    def bounds_of(r, arguments: tuple) -> Bounds:
        return r._bounds_of(*arguments) if isinstance(r, Result) else r.bounds(*arguments)

    def at(corner: tuple, arguments: tuple) -> Bounds:
        found = None if fast is None else fast(corner, arguments)
        return bounds_of(step(*corner), arguments) if found is None else found

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        arguments = (compute, ulps, flush, standard, workers)
        ends = [_ends_of(I, arguments, infinities=True) for I in inputs]
        n = len(ends[0][3])
        # 1 where no input's flags hold ANY
        usable = functools.reduce(operator.and_, (int.from_bytes(e[3], "little") for e in ends))
        kept = usable.to_bytes(n, "little")
        if not kept.count(1):
            return bounds_of(own, arguments)
        plus, minus, nans = ([int.from_bytes(e[4].translate(table), "little") & usable for e in ends] for table in (_PLUS_FLAG, _MINUS_FLAG, _NAN_FLAG))
        joined = finite_part(ends, kept, arguments)
        nonempty = _nonempty([e[:2] for e in ends], n)
        if any(plus) or any(minus) or functools.reduce(operator.and_, nonempty) & usable != usable:
            joined = with_specials(joined, ends, nonempty, plus, minus, arguments)
        nan = functools.reduce(operator.or_, nans)
        if nan:
            # a NaN input gives NaN: the flag, the finite corners as they are
            flags = (int.from_bytes(bytes(joined.flags.buffer), "little") | nan * _native.FLAG_NAN).to_bytes(n, "little")
            joined = Bounds(joined.tolerance, joined.low, joined.high, Array(uint8, center.shape, flags))
        return joined if not kept.count(0) else _stitch(kept, joined, bounds_of(own, arguments), joined)

    def with_specials(joined: Bounds, ends: list, nonempty: list, plus: list, minus: list, arguments: tuple) -> Bounds:
        # an infinity an input's flags name is one more exact corner (``_infinite_corners``): no input takes the values
        # between that corner and the finite ones, so no reach past the overflow. Where an input has no finite range
        # the finite corners give nothing, and where it has no infinity either its only value is NaN: NaN alone
        shape, n = center.shape, center.size
        nan = _filled(math.nan, joined.low.dtype, shape)
        empty = Bounds(Array.zeros(float64, shape), nan, nan, Array.zeros(uint8, shape))
        everywhere = functools.reduce(operator.and_, nonempty).to_bytes(n, "little")
        if everywhere.count(0):
            joined = _stitch(everywhere, joined, empty, joined)
        found = [bounds_of(step(*corner), arguments) for corner in _infinite_corners([e[:2] for e in ends], plus, minus, shape)]
        joined = _widest(center, [joined] + found, arguments[-1])
        # 1 where some input has neither a finite range nor an infinity
        void = functools.reduce(operator.or_, (~m & ~(p | q) for m, p, q in zip(nonempty, plus, minus))) & int.from_bytes(bytes([1]) * n, "little")
        if not void:
            return joined
        alone = Bounds(empty.tolerance, nan, nan, Array(uint8, shape, bytes([_native.FLAG_NAN]) * n))
        return _stitch(void.to_bytes(n, "little"), alone, joined, alone)

    def finite_part(ends: list, kept: bytes, arguments: tuple) -> Bounds:
        workers = arguments[-1]
        points = [[low] if low is high else [low, high] for low, high, *_ in ends]
        if zero:
            low, high = ends[0][:2]
            found = [at((e,), arguments) for e in points[0]]
            # where the range holds 0 (2 from above_mask: below and above it), the bounds at 0: the value peak alone
            crossing = _native.above_mask(bytes(low.buffer), bytes(high.buffer), bytes(low.size), low.dtype._layout, low.byteorder == "big",
                                          bytes(asarray([0.0], low.dtype).buffer), low.size).translate(bytes([0, 0, 1] + [0] * 253))
            if crossing.count(1):
                at_low = found[0]
                top = _filled(peak, at_low.low.dtype, low.shape)
                found.append(Bounds(_picked(crossing, at_low.tolerance, Array.zeros(float64, low.shape)), _picked(crossing, at_low.low, top),
                                    _picked(crossing, at_low.high, top), _picked(crossing, at_low.flags, Array.zeros(uint8, low.shape))))
        elif rising:
            corners = [tuple(p[0] for p in points), tuple(p[-1] for p in points)]
            found = [at(corner, arguments) for corner in corners]
        else:
            corners = list(itertools.product(*points))
            if product:
                (q0, q1), (x0, x1) = (points[0][0], points[0][-1]), (points[1][0], points[1][-1])
                rest = points[2:]
                fmt = q0.dtype
                # q at least 0 wherever the bounds apply: above minus the smallest step, its values being the format's
                below = _sign_mask(q0, -(2.0 ** (fmt.emin - fmt.precision + 1))).translate(bytes([1, 0] + [0] * 254))
                if not (int.from_bytes(below, "little") & int.from_bytes(kept, "little")):
                    corners = [(_picked(_sign_mask(x0, 0.0), q1, q0), x0, *(c[0] for c in rest)),
                               (_picked(_sign_mask(x1, 0.0), q0, q1), x1, *(c[-1] for c in rest))]
            found = [at(corner, arguments) for corner in corners]
        return _past_overflow(center, _widest(center, found, workers), workers)

    if result:
        return own._with_bounds(bounds)
    return _Held(own.array, bounds, own._normal, earlier=True)


def _meet(center: Array, a: Bounds, b: Bounds, workers) -> Bounds:
    """The bounds both a and b allow, two valid bounds of one set of outputs: the larger low end, the smaller high end
    (no finite range where either has none), the flags both give, and the tolerance measured from ``center``."""
    shape, fmt, n = a.low.shape, a.low.dtype, a.low.size
    data = [bytes(e.buffer) for e in (a.low, a.high, a.flags, b.low, b.high, b.flags)]
    calls = [functools.partial(_native.ranges_meet, *data, fmt._layout, a.low.byteorder == "big", n, i0, i1) for i0, i1 in _native.tiles(n, _TILE)]
    low, high, flags = _native.joined(_native.run(calls, workers), 3) if calls else (b"", b"", b"")
    return _widest(center, [Bounds(Array.zeros(float64, shape), Array(fmt, shape, low), Array(fmt, shape, high), Array(uint8, shape, flags))], workers)


def _held_range(b: Bounds, workers=None) -> Operand:
    """An earlier result holding b's finite range [low, high]: its stored value fl(low / 2) + fl(high / 2) rounded
    toward the end of larger magnitude, with a radius reaching both ends, rounded up, so that the end nearer 0 stays
    where it is (a range far wider than that end's magnitude then keeps its sign there); its bounds' ends low and
    high. Where b has no finite range it holds 0."""
    fmt, shape, n = b.low.dtype, b.low.shape, b.low.size
    nought = bytes(asarray([0.0], fmt).buffer)
    calls = [functools.partial(_native.held_centers, bytes(b.low.buffer), bytes(b.high.buffer), fmt._layout, b.low.byteorder == "big", n, i0, i1)
             for i0, i1 in _native.tiles(n, _TILE)]
    center = Array(fmt, shape, b"".join(_native.run(calls, workers)))
    flags = Array.zeros(uint8, shape)
    clean = bytes(b.flags.buffer).translate(_CLEAN)
    held = Bounds(Array.zeros(float64, shape), b.low, b.high, flags)
    reach = _widest(center, [held], workers)

    def kept(a: Array, other: bytes) -> Array:
        return Array(a.dtype, shape, _native.select_elements(clean, other, bytes(a.buffer)), byteorder=a.byteorder)

    zero = nought * b.low.size
    values = kept(center, zero)
    found = Bounds(kept(reach.tolerance, bytes(8 * b.low.size)), kept(b.low, zero), kept(b.high, zero), flags)
    return _Held(values, lambda compute, ulps, flush, standard, workers=None: found, lambda compute, flush, workers=None: values, earlier=True)


def _ranged(I: Result, step, held_bounds=None, meet: bool = True) -> Result:
    """step(I) for any step of one input I: its bounds, where I's have no flag, those both step(I) and step on an
    earlier result holding I's finite range (``_held_range``) allow (without ``meet``, those of step on the held range
    alone, which hold every value step gives at a value I may take); step(I)'s elsewhere. I's own reference and
    tolerance may reach far past its range on one side (a square's over a wide box, below 0); held on its range the
    step sees only values I may take. Its value, normal answer, and reach as an earlier result are step(I)'s.
    ``held_bounds(held, own, arguments)`` gives step's ends and flags on the held range without step's own reference
    there, where those do not depend on it, measured from own's value."""
    own = step(I)

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        arguments = (compute, ulps, flush, standard, workers)
        b = I._bounds_of(*arguments)
        clean = bytes(b.flags.buffer).translate(_CLEAN)
        if not clean.count(1):
            return own._bounds_of(*arguments)
        held = _held_range(b, workers)
        on = step(held)._bounds_of(*arguments) if held_bounds is None else held_bounds(held, own, arguments)
        found = own._bounds_of(*arguments) if meet or clean.count(0) else None
        both = _meet(own._single(), on, found, workers) if meet else on
        return both if not clean.count(0) else _stitch(clean, both, found, both)

    return own._with_bounds(bounds)


def _square(X: Operand, wide: Format, workers) -> Result:
    """fl(x x) in the compute format, bounded at the ends of x's range and at 0 inside it (``_at_ends``)."""
    return _at_ends((X,), lambda x: multiply(x, x, dtype=wide, workers=workers), zero=True, fast=_exact_products(wide))


def _tanh_of(cube, X: Operand, shape: tuple, wide: Format, workers, given_ulps, points: bool = False) -> Result:
    """The tanh form's T = tanh(w), w = fl(beta v), v = <kappa cube + x>, each step on its inputs' ranges: v rises with
    the cube and with x (kappa > 0, distinct inputs), so its range is its bounds' hull at (both low ends) and (both high
    ends); w = fl(beta v) at v's ends; tanh's bounds on w's range (``_ranged``), with tanh within c ulps. With ``points``
    (an input of values, not an earlier result) T's bounds are also within tanh's bounds on w as an earlier result, and,
    where a corner's bounds are not the step's exact outputs (flush, another compute format or standard), within those
    of the three steps on their inputs as earlier results (proofs/gelu.md)."""
    size = math.prod(shape)
    kappa = _filled(_KAPPA, wide, shape)
    v = _at_ends((cube, X), lambda c, x: _fma(kappa, c, x, size, shape, wide, workers), rising=True,
                 fast=_exact_fma(wide, lambda corner: (_held(_KAPPA, wide), corner[0], corner[1])))
    w = _at_ends((v,), lambda t: multiply(t, _held(_GELU_BETA, wide), dtype=wide, workers=workers), fast=_exact_products(wide, _GELU_BETA))
    T = _ranged(w, lambda t: _forward("tanh", t, wide, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps),
                lambda held, own, arguments: _bounds_from("tanh", held, wide, own._single(), arguments, given_ulps), meet=points)
    if not points:
        return T

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        arguments = (compute, ulps, flush, standard, workers)
        found = T._bounds_of(*arguments)
        if not flush and standard == "normal" and (compute is None or get_format(compute) == wide):
            return found
        earlier = multiply(_fma(kappa, cube, X, size, shape, wide, workers), _held(_GELU_BETA, wide), dtype=wide, workers=workers)
        return _meet(T._single(), found, _bounds_from("tanh", operand(earlier), wide, T._single(), arguments, given_ulps), workers)

    return T._with_bounds(bounds)


def _gelu_formula(name: str, X: Operand, out: Format, rounding, overflow, workers, polynomial: bool, exp_ulps, given_ulps, center: Array) -> list:
    """PyTorch's gelu forward (Gelu.h): h = fl(x 0.5); erf form E = erf(fl(x alpha)); tanh form
    w = fl(beta <kappa fl(fl(x x) x) + x>), E = tanh(w); y = fl(h fl(1 + E)) or fma(h, E, h), and for the tanh form in
    float32 also oneDNN's fl(fl(fma(E, x, x)) / 2). Constants and steps in the default compute format (float32 for
    16-bit inputs). Where fl(x x) or the cube overflows, w is x's infinity and E = tanh(w) its sign."""
    fmt = _base(X)
    wide = default_compute(fmt)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    if name == "gelu":
        shape = X.array.shape
        h = multiply(X, 0.5, dtype=wide, workers=workers)
        E = _erf_value(multiply(X, _held(_SQRT1_2, wide), dtype=wide, workers=workers), wide, workers, polynomial, exp_ulps, given_ulps)
        return _either_form(h, E, math.prod(shape), shape, wide, last)

    def cube_level(operands, center, shape) -> tuple:
        (X,) = operands
        size = math.prod(shape)
        h = multiply(X, 0.5, dtype=wide, workers=workers)

        def from_cube(cube) -> list:
            return _either_form(h, _tanh_of(cube, X, shape, wide, workers, given_ulps, not X.uncertain), size, shape, wide, last)

        # a cube of +-inf: v and w are that infinity, and tanh(w) its sign
        return from_cube, lambda infinities, signs: _either_form(h, operand(signs), size, shape, wide, last)

    def square_level(operands, center, shape) -> tuple:
        (X,) = operands

        def from_square(square) -> list:
            cube = _at_ends((square, X), lambda q, x: multiply(q, x, dtype=wide, workers=workers), product=True, fast=_exact_products(wide))
            return _overflowed(cube, center, cube_level, operands)

        # a square of +inf: the cube is x's infinity
        return from_square, lambda infinities, signs: _overflowed(multiply(operand(infinities), X, dtype=wide, workers=workers), center, cube_level, operands)

    forms = _overflowed(_square(X, wide, workers), center, square_level, (X,))
    return forms if wide != float32 else [forms[0], _halved_after_sum(forms[1], X, wide, center, last)]


def _halved_after_sum(fused: _Form, X: Operand, wide: Format, center: Array, last: dict) -> _Form:
    """The tanh form's fma form ``fused``, which also holds oneDNN's order on Arm, fl(fl(fma(E, x, x)) / 2) in float32,
    wherever fma(E, x, x) is finite: that overflows only where x passes half the largest value, E being 1 there, so
    +inf rounded to the output joins those elements' bounds (proofs/gelu.md)."""
    half = float(wide.max_finite) / 2

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        arguments = (compute, ulps, flush, standard, workers)
        found = fused._bounds_of(*arguments)
        high = _ends_of(X, arguments)[1]
        above = _sign_mask(asarray(high, wide), half)
        if not above.count(1):
            return found
        infinite = multiply(operand(_filled(math.inf, wide, high.shape)), 1.0, **last)._bounds_of(*arguments)
        return _stitch(above, _widest(center, [found, infinite], workers), found, found)

    def normal(compute, flush, workers=None) -> Array:
        return fused.normal(compute, flush_to_zero=flush, workers=workers)

    return _Form(bounds, normal)


def _halved_sum(E, wide: Format, workers) -> Result:
    """fl(0.5 fl(1 + E)) (the backward's cdf and left'), each step at the ends of its input's range."""
    S = _at_ends((E,), lambda e: add(e, 1.0, dtype=wide, workers=workers))
    return _at_ends((S,), lambda s: multiply(s, 0.5, dtype=wide, workers=workers), fast=_exact_products(wide, 0.5))


def _gelu_formula_backward(name: str, X: Operand, G: Operand, out: Format, rounding, overflow, workers, polynomial, exp_ulps, given_ulps,
                           center: Array) -> list:
    """PyTorch's gelu backward (Activation.cpp, GeluBackwardKernelImpl). Erf form: cdf = fl(0.5 fl(1 + erf(fl(x alpha)))),
    pdf = fl(kBeta exp(fl(fl(x x) -0.5))), grad <x pdf + cdf>. Tanh form: T = tanh(fl(kBeta <kappa fl(fl(x x) x) + x>)),
    left = fl(0.5 x), right = fl(1 + T), left' = fl(0.5 right), T' = <1 - T T>, inner' = fl(kBeta <fl(3 kappa) fl(x x) + 1>),
    grad <fl(left T') inner' + left'>. Where fl(x x) overflows, pdf is 0 (the erf form) and the tanh form's sum NaN (0
    times inf); where only the cube does, T is x's sign and T' = 0. Each step is bounded on its inputs' finite ranges
    (``_at_ends``, ``_ranged``; T' = <1 - T T> as a function of T alone)."""
    fmt = _base(X)
    wide = default_compute(fmt)
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    square = _square(X, wide, workers)
    if name == "gelu":

        def erf_level(operands, center, shape) -> tuple:
            X, G = operands
            size = math.prod(shape)
            E = _erf_value(multiply(X, _held(_SQRT1_2, wide), dtype=wide, workers=workers), wide, workers, polynomial, exp_ulps, given_ulps)
            cdf = _halved_sum(E, wide, workers)

            def gradient(pdf) -> list:
                # <x pdf + cdf> with pdf >= 0: at (pdf's end, x's low end, cdf's low end) and the like at the high ends
                F = _at_ends((pdf, X, cdf), lambda q, x, c: _fma(x, q, c, size, shape, wide, workers), product=True,
                             fast=_exact_fma(wide, lambda corner: (corner[1], corner[0], corner[2])))
                return [_at_ends((G, F), lambda g, f: multiply(g, f, **last))]

            def from_square(sq) -> list:
                half = _at_ends((sq,), lambda q: multiply(q, -0.5, dtype=wide, workers=workers), fast=_exact_products(wide, -0.5))
                # exp of a value at most 0 is finite: its ends and flags on the held range do not depend on the reference
                e = _ranged(half, lambda t: _forward("exp", t, wide, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps),
                            lambda held, own, arguments: _bounds_from("exp", held, wide, own._single(), arguments, given_ulps))
                return gradient(_at_ends((e,), lambda t: multiply(t, _held(_PDF_BETA, wide), dtype=wide, workers=workers),
                                         fast=_exact_products(wide, _PDF_BETA)))

            # a square of +inf: exp(-inf) = 0, so pdf = 0 and the sum <x 0 + cdf>
            return from_square, lambda infinities, signs: gradient(operand(_filled(0.0, wide, shape)))

        return _overflowed(square, center, erf_level, (X, G))
    beta = _held(_GELU_BETA, wide)
    three_kappa = float(multiply(_held(3.0, wide), _held(_KAPPA, wide), dtype=wide).rounded.tolist()[0])

    def cube_level(operands, center, shape) -> tuple:
        X, G, sq = operands
        size = math.prod(shape)
        ones = _filled(1.0, wide, shape)
        left = multiply(X, 0.5, dtype=wide, workers=workers)

        def from_tanh(T, tanh_d=None) -> list:
            left_d = _halved_sum(T, wide, workers)
            if tanh_d is None:
                # <1 - T T>: T in both slots, a function of T alone, falling as |T| rises, 1 at 0
                tanh_d = _at_ends((T,), lambda t: operand(gemm(_cells(t, size, shape), _cells(t, size, shape), _cells(ones, size, shape), alpha=-1.0,
                                                               dtype=wide, workers=workers)).take(range(size), shape),
                                  zero=True, peak=1.0, fast=_exact_fma(wide, lambda corner: (corner[0], corner[0], _held(1.0, wide)), negate=True))
            inner = _at_ends((sq,), lambda q: _fma(_filled(three_kappa, wide, shape), q, ones, size, shape, wide, workers), rising=True,
                             fast=_exact_fma(wide, lambda corner: (_held(three_kappa, wide), corner[0], _held(1.0, wide))))
            inner_d = _at_ends((inner,), lambda t: multiply(t, beta, dtype=wide, workers=workers), fast=_exact_products(wide, _GELU_BETA))
            product = _at_ends((tanh_d, left), lambda d, a: multiply(d, a, dtype=wide, workers=workers), product=True, fast=_exact_products(wide))
            # <fl(left T') inner' + left'> with inner' > 0
            factor = _at_ends((inner_d, product, left_d), lambda q, p, c: _fma(p, q, c, size, shape, wide, workers), product=True,
                              fast=_exact_fma(wide, lambda corner: (corner[1], corner[0], corner[2])))
            return [_at_ends((G, factor), lambda g, f: multiply(g, f, **last))]

        def from_cube(cube) -> list:
            return from_tanh(_tanh_of(cube, X, shape, wide, workers, given_ulps))

        # a cube of +-inf: T is its sign, and T' = <-T T + 1> exactly 0
        return from_cube, lambda infinities, signs: from_tanh(operand(signs), operand(_filled(0.0, wide, shape)))

    def square_level(operands, center, shape) -> tuple:
        X, G = operands

        def from_square(sq) -> list:
            cube = _at_ends((sq, X), lambda q, x: multiply(q, x, dtype=wide, workers=workers), product=True, fast=_exact_products(wide))
            return _overflowed(cube, center, cube_level, (X, G, _holding(sq)))

        # a square of +inf: inner' = inf and T' = 0, whose product is NaN
        return from_square, lambda infinities, signs: [multiply(G, _filled(math.nan, wide, shape), **last)]

    return _overflowed(square, center, square_level, (X, G))


def _silu_formula(X: Operand, out: Format, rounding, overflow, workers, given_ulps, center: Array) -> list:
    """PyTorch's silu: fl(x / fl(1 + exp(-x))), exp within c ulps in the compute format's range (inf past it, as is
    fl(1 + exp(-x)) past the largest value, where the quotient is a zero of x's sign). The sum and the quotient rise or
    fall with exp(-x) and their sum, so each is bounded at the ends of its input's range."""
    wide = default_compute(_base(X))
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    negated = _at_ends((X,), lambda x: multiply(x, -1.0, dtype=wide, workers=workers), fast=_exact_products(wide, -1.0))
    E = _forward("exp", negated, wide, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps)

    def sum_level(operands, center, shape) -> tuple:
        (X,) = operands
        # x / inf: a zero of x's sign
        return (lambda s: [_at_ends((s,), lambda d: _quotient("divide", X, d, **last))]), lambda infinities, signs: [multiply(X, 0.0, **last)]

    def exponential_level(operands, center, shape) -> tuple:
        (X,) = operands

        def from_exponential(e) -> list:
            return _overflowed(_at_ends((e,), lambda v: add(v, 1.0, dtype=wide, workers=workers)), center, sum_level, operands)

        # 1 + inf = inf
        return from_exponential, sum_level(operands, center, shape)[1]

    return _overflowed(E, center, exponential_level, (X,))


def _silu_formula_backward(X: Operand, G: Operand, out: Format, rounding, overflow, workers, given_ulps, center: Array) -> list:
    """PyTorch's silu backward: s = fl(1 / fl(1 + exp(-x))), fl(grad s) <x fl(1 - s) + 1> (the Linux CPU and CUDA fuse it);
    where exp or fl(1 + exp(-x)) overflows, s = +0. The sum and s are bounded at the ends of their inputs' ranges."""
    wide = default_compute(_base(X))
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    negated = _at_ends((X,), lambda x: multiply(x, -1.0, dtype=wide, workers=workers), fast=_exact_products(wide, -1.0))
    E = _forward("exp", negated, wide, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps)

    def sum_level(operands, center, shape) -> tuple:
        X, G = operands
        size = math.prod(shape)
        ones = _filled(1.0, wide, shape)

        def from_sum(S) -> list:
            s = _at_ends((S,), lambda d: _quotient("divide", ones, d, dtype=wide, workers=workers))
            factor = _fma(X, subtract(1.0, s, dtype=wide, workers=workers), ones, size, shape, wide, workers)
            return [multiply(multiply(G, s, dtype=wide, workers=workers), factor, **last)]

        def past_overflow(infinities, signs) -> list:
            # s = 1 / inf = +0: fl(g 0) <x 1 + 1>
            return [multiply(multiply(G, 0.0, dtype=wide, workers=workers), _fma(X, ones, ones, size, shape, wide, workers), **last)]

        return from_sum, past_overflow

    def exponential_level(operands, center, shape) -> tuple:
        def from_exponential(e) -> list:
            return _overflowed(_at_ends((e,), lambda v: add(v, 1.0, dtype=wide, workers=workers)), center, sum_level, operands)

        # 1 + inf = inf
        return from_exponential, sum_level(operands, center, shape)[1]

    return _overflowed(E, center, exponential_level, (X, G))


def _threshold_mask(z: Result, threshold: Array, compute, ulps, flush, standard, workers) -> bytes:
    """Per element, 1 where every z the model may give passes the threshold, 0 where none does, 2 where either."""
    b = z._bounds_of(compute, ulps, flush, standard, workers)
    return _native.above_mask(bytes(b.low.buffer), bytes(b.high.buffer), bytes(b.flags.buffer), b.low.dtype._layout, b.low.byteorder == "big",
                              bytes(threshold.buffer), b.low.size)


def _stitch(mask: bytes, x_branch: Bounds, other: Bounds, both: Bounds) -> Bounds:
    """Per element: ``other`` at 0, ``x_branch`` at 1, ``both`` at 2."""
    ones = mask.translate(bytes([0, 1, 0] + [0] * 253))
    twos = mask.translate(bytes([0, 0, 1] + [0] * 253))
    arrays = []
    for a, b, c in zip(other._arrays(), x_branch._arrays(), both._arrays()):
        picked = _native.select_elements(ones, bytes(a.buffer), bytes(b.buffer))
        picked = _native.select_elements(twos, picked, bytes(c.buffer))
        arrays.append(Array(a.dtype, a.shape, picked, byteorder=a.byteorder))
    return Bounds(*arrays)


def _threshold_result(X: Operand, G: Operand | None, out: Format, rounding, overflow, workers, beta: Fraction, threshold, given_ulps) -> Result:
    """PyTorch's softplus kernel (Activation.cpp, ActivationSoftplusKernel.cu): z = fl(x beta), beta and the threshold held
    in the compute format; where z passes the threshold x (the gradient: grad); else fl(fl(log1p(fl(exp(z)))) / beta)
    (the gradient: fl(fl(grad Z) / fl(Z + 1)), Z = fl(exp(z))), each library function within c ulps in the compute
    format's range; both branches where z's rounding may change the comparison. The reference is the operation's own."""
    fmt = _base(X)
    wide = default_compute(fmt)
    shape = X.array.shape
    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    b = _held(float(beta), wide)
    t = _held(float(threshold), wide)
    reference = _default("softplus", X, G, out, rounding, overflow, workers, beta)
    X = _kernel_input(X)
    z = multiply(X, b, dtype=wide, workers=workers)
    Z = _forward("exp", z, wide, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps)
    if G is None:
        L = _forward("log1p", Z, wide, Rounding.NEAREST_EVEN, None, workers, None, None, given_ulps)
        logs = _quotient("divide", L, b, **last)
        identity = multiply(X, 1.0, **last)
    else:
        logs = _quotient("divide", multiply(G, Z, dtype=wide, workers=workers), add(Z, 1.0, dtype=wide, workers=workers), **last)
        identity = multiply(G, 1.0, **last)

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        arguments = (compute, ulps, flush, standard, workers)
        mask = _threshold_mask(z, t, *arguments)
        xb, lb = identity._bounds_of(*arguments), logs._bounds_of(*arguments)
        found = _stitch(mask, xb, lb, _widest(reference._single(), [xb, lb], workers))
        return _widest(reference._single(), [found], workers, hold=False)

    def normal(compute, flush, workers=None) -> Array:
        zn = z.normal(compute, flush_to_zero=flush, workers=workers)
        mask = _native.above_mask(bytes(zn.buffer), bytes(zn.buffer), bytes(zn.size), zn.dtype._layout, zn.byteorder == "big", bytes(t.buffer), zn.size)
        xn, ln = identity.normal(compute, flush_to_zero=flush, workers=workers), logs.normal(compute, flush_to_zero=flush, workers=workers)
        return Array(out, shape, _native.select_elements(mask, bytes(ln.buffer), bytes(xn.buffer)))

    return _method_result(reference, bounds, normal)


def _method_result(reference: Result, bounds, normal) -> Result:
    """A method's result: the reference's ``rounded`` and exact entries, the method's bounds (``bounds(compute, ulps, flush,
    standard, workers)``) and normal answer (``normal(compute, flush, workers)``)."""
    (key,) = reference._rounded

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {key: bounds(compute, ulps, flush, standard, workers)}

    def by_name(compute, flush, workers=None) -> dict[str, Array]:
        return {key: normal(compute, flush, workers)}

    return Result(reference.op, reference.guarantee, reference._rounded, {key: reference._exact[key]}, tolerance, None, by_name)


# ---- oneDNN's kernels (proofs/gelu.md, oneDNN's kernels)

_ONEDNN_FORMATS = {"sve": ("float32", "float16", "bfloat16"), "avx512": ("float32", "bfloat16")}
_ONEDNN_NARROW = {"float32": 0, "float16": 1, "bfloat16": 2}
_RSQRT2_F32 = 0.707106769084930419921875  # oneDNN's 1 / sqrt 2 in float32 (0x3f3504f3)


def _f32_little(O: Operand) -> bytes:
    """An operand's values as little-endian float32 encodings, row-major (exact: float32 or narrower)."""
    A = O.converted(float32).array
    return bytes(take_elements(A, range(A.size), (A.size,)).buffer) if A.byteorder == "big" else bytes(A.buffer)


def _library_values(op: str, values: Array, ulps, standard, workers, normal: bool) -> tuple[bytes, bytes]:
    """The C library's op at float32 values, as the kernel takes it: its low and high ends within the ulps (the
    library functions' model), or the correctly rounded value as both with ``normal``; little-endian float32."""
    r = _forward(op, operand(values), float32, Rounding.NEAREST_EVEN, None, workers, None)
    if normal:
        v = r.normal(float32, flush_to_zero=False, workers=workers)
        data = bytes(v.buffer) if v.byteorder == "little" else bytes(take_elements(v, range(v.size), (v.size,)).buffer)
        return data, data
    b = r._bounds_of(float32, ulps, False, standard, workers)
    return tuple(bytes(a.buffer) if a.byteorder == "little" else bytes(take_elements(a, range(a.size), (a.size,)).buffer) for a in (b.low, b.high))


@functools.lru_cache(maxsize=16)
def _sve_table(ulps, standard, normal: bool) -> bytes:
    """The SVE lookup table's library values, erff(i / 128) and expf(fl(-r r)) for i = 0 .. 512: their ends (or the
    correctly rounded values), erf low, erf high, exp low, exp high."""
    r = asarray([i / 128 for i in range(513)], "float32")
    w = multiply(multiply(r, r, dtype=float32), -1.0, dtype=float32).rounded
    erf_lo, erf_hi = _library_values("erf", r, ulps, standard, None, normal)
    exp_lo, exp_hi = _library_values("exp", w, ulps, standard, None, normal)
    return erf_lo + erf_hi + exp_lo + exp_hi


def _onednn_result(isa: str, name: str, X: Operand, G: Operand | None, out: Format, rounding, overflow, workers, given_ulps) -> Result:
    """oneDNN's gelu kernel as PyTorch calls it on ``isa``'s CPUs, step by step in float32 (csrc/onednn.c): the values
    the kernel takes from the C library within c ulps, everything else as the kernel computes it; a 16-bit input
    converted to float32 and the result rounded once to it. With flush the kernel flushes as ``isa``'s CPU does (rule 1,
    ARM's, or 2, x86's: csrc/onednn.c), and the bounds also hold the unflushed kernel's output. The reference is the
    operation's own."""
    fmt = X.array.dtype
    if fmt.name not in _ONEDNN_FORMATS[isa]:
        raise TypeError(f"oneDNN's {isa} gelu takes {', '.join(_ONEDNN_FORMATS[isa])} inputs (PyTorch sends no other to it), got {fmt.name}")
    if X.uncertain or (G is not None and G.uncertain):
        raise TypeError("gelu_algorithm(onednn=...) takes arrays, not earlier results: the kernels are not monotone in x")
    if out != fmt:
        raise ValueError(f"oneDNN's gelu gives the input's format, {fmt.name}, got dtype={out.name}")
    if G is not None and G.array.dtype != fmt:
        raise TypeError(f"oneDNN's gelu backward takes a gradient of the input's format, {fmt.name}, got {G.array.dtype.name}")
    if name == "gelu_tanh" and (isa != "sve" or G is not None):
        raise ValueError("PyTorch calls oneDNN's tanh form only on aarch64 and only forward: its other forms are gelu_algorithm(formula=True)'s")
    narrow = _ONEDNN_NARROW[fmt.name]
    backward = G is not None
    if isa == "sve":
        mode = (5 if narrow else 1) if backward else (2 if name == "gelu_tanh" else 0)
    else:
        mode = 4 if backward else 3
    reference = _default(name, X, G, out, rounding, overflow, workers, None)
    x32, dy32 = _f32_little(X), _f32_little(G) if backward else None
    shape, n = X.array.shape, X.array.size
    rule = 1 if isa == "sve" else 2

    def library(ulps, standard, normal: bool, ftz: int) -> bytes | None:
        if mode == 0:
            return _sve_table(ulps, standard, normal)
        if mode != 5:
            return None
        # the reference kernel: v = fl(x c), erff(v) and expf(fl(-v v)), per element; flushed by ARM's rule with ftz
        def rounded(r: Result) -> Array:
            return r.normal(float32, flush_to_zero=True) if ftz else r.rounded

        v = rounded(multiply(X.converted(float32), asarray([_RSQRT2_F32], "float32").reshape(()), dtype=float32))
        w = rounded(multiply(multiply(v, v, dtype=float32), -1.0, dtype=float32))
        v_bytes = bytes(v.buffer) if v.byteorder == "little" else bytes(take_elements(v, range(n), (n,)).buffer)
        return v_bytes + b"".join(_library_values("erf", v, ulps, standard, workers, normal) + _library_values("exp", w, ulps, standard, workers, normal))

    def run(ulps, standard, normal: bool, ftz: int) -> tuple:
        lo, hi, flags = _native.onednn_gelu(mode, x32, dy32, library(ulps, standard, normal, ftz), n, mode == 5 and narrow == 2, narrow, normal, ftz)
        ends = [Array(float32, shape, data) for data in (lo, hi)]
        if narrow:
            ends = [asarray(e, fmt) for e in ends]  # exact: the C rounded them to the format
        return ends, Array(uint8, shape, flags)

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        # with flush, the flushing kernel and the unflushed one (threads that do not flush)
        found = []
        for ftz in (0, rule) if flush else (0,):
            (low, high), flags = run(given_ulps if ulps is None else ulps, standard, False, ftz)
            found.append(Bounds(Array(float64, shape, bytes(8 * n)), low, high, flags))
        return _widest(reference._single(), found, workers, hold=False)

    def normal(compute, flush, workers=None) -> Array:
        # the kernel on the correctly rounded library values, flushing with flush
        return run(None, "normal", True, rule if flush else 0)[0][0]

    return _method_result(reference, bounds, normal)


# ---- The named algorithms


class ActivationAlgorithm(ElementwiseAlgorithm):
    """A named algorithm of gelu, silu, or softplus: ``formula`` (PyTorch's forward and gradient formulas as written,
    gelu's in both forms and silu's), ``polynomial`` (gelu's formula with PyTorch's CPU erf, the polynomial of formula
    7.1.26 in Abramowitz and Stegun's Handbook of Mathematical Functions, its exponential within ``exp_ulps`` units in
    the last place, default 2.5, or the C library's erf on a thread's scalar tail), or ``threshold`` (softplus's
    kernel, ``x`` past the threshold). Each library function a method calls (exp, erf, tanh) is taken as any value
    within c units in the last place of its exact value, c the query's ``ulps``. The reference is the operation's own; the
    bounds are the method's, not widened to it. The queries take the operation's arguments: gelu's ``approximate``,
    softplus's ``beta``. ``ulps`` replaces the default library ulps in queries that give none. No ``run()``."""

    def __init__(self, op: str, method: str, ulps=None, exp_ulps=None, threshold=None, isa=None) -> None:
        self.op = op
        self.method = method
        self.isa = isa
        self.ulps = check_ulps(ulps)
        self.exp_ulps = None if exp_ulps is None else check_ulps(exp_ulps)
        self.threshold = threshold
        self.name = f"{op}_{method}" if isa is None else f"{op}_{method}_{isa}"
        self.description = {"formula": f"{op} by PyTorch's formulas, forward and gradient",
                            "polynomial": "gelu by PyTorch's formulas with Abramowitz and Stegun's polynomial erf",
                            "threshold": f"softplus by PyTorch's kernel: x where fl(beta x) passes {threshold}",
                            "onednn": f"gelu by oneDNN's {isa} kernels, as PyTorch's CPUs call them"}[method]

    def _options(self, parameter) -> tuple:
        if self.op == "gelu":
            name = _gelu_name(parameter)
            if self.method == "polynomial" and name != "gelu":
                raise ValueError("gelu's polynomial method is the erf form's (approximate='none')")
            return name, None
        if self.op == "softplus":
            return "softplus", _beta(parameter)
        return "silu", None

    def _paths(self, pair, dtype, rounding, overflow, workers) -> list[Result]:
        x, parameter = pair
        name, beta = self._options(parameter)
        X = _float_input(self.op, x)
        out = output_format(dtype, _base(X))
        if self.method == "onednn":
            return [_onednn_result(self.isa, name, X, None, out, rounding, overflow, workers, self.ulps)]
        if self.op == "gelu":
            reference = _default(name, X, None, out, rounding, overflow, workers, None)
            forms = _gelu_formula(name, _kernel_input(X), out, rounding, overflow, workers, self.method == "polynomial", self.exp_ulps, self.ulps,
                                  reference._single())
            return [_measured(reference, forms, workers)]
        if self.op == "silu":
            reference = _default(name, X, None, out, rounding, overflow, workers, None)
            return [_measured(reference, _silu_formula(_kernel_input(X), out, rounding, overflow, workers, self.ulps, reference._single()), workers)]
        return [_threshold_result(X, None, out, rounding, overflow, workers, beta, self.threshold, self.ulps)]

    def _backward_paths(self, pair, grad, dtype, rounding, overflow, workers) -> list[Result]:
        x, parameter = pair
        name, beta = self._options(parameter)
        X = _float_input(self.op, x, backward=True)
        fmt = _base(X)
        G = grad_operand(self.op, grad, X.array.shape, fmt, operands=(X,))
        out = output_format(dtype, fmt)
        if self.op == "softplus":
            found = _threshold_result(X, G, out, rounding, overflow, workers, beta, self.threshold, self.ulps)
        elif self.method == "onednn":
            found = _onednn_result(self.isa, name, X, G, out, rounding, overflow, workers, self.ulps)
        else:
            reference = _default(name, X, G, out, rounding, overflow, workers, None)
            if self.op == "gelu":
                forms = _gelu_formula_backward(name, X, G, out, rounding, overflow, workers, self.method == "polynomial", self.exp_ulps, self.ulps,
                                               reference._single())
            else:
                forms = _silu_formula_backward(X, G, out, rounding, overflow, workers, self.ulps, reference._single())
            found = _measured(reference, forms, workers)
        return [combined(f"{self.op}.backward", {"grad_x": found})["grad_x"]]

    def tolerance(self, x, /, *args, **options) -> Array:
        """``ElementwiseAlgorithm.tolerance`` with the operation's arguments (gelu's ``approximate``, softplus's ``beta``)."""
        parameter, options = self._parameter(args, options)
        return super().tolerance((x, parameter), **options)

    def finite_range(self, x, /, *args, **options) -> tuple[Array, Array]:
        """``ElementwiseAlgorithm.finite_range`` with the operation's arguments."""
        parameter, options = self._parameter(args, options)
        return super().finite_range((x, parameter), **options)

    def may_be(self, kind: str, x, /, *args, **options) -> Array:
        """``ElementwiseAlgorithm.may_be`` with the operation's arguments."""
        parameter, options = self._parameter(args, options)
        return super().may_be(kind, (x, parameter), **options)

    def covers(self, output, x, /, *args, **options) -> Array:
        """``ElementwiseAlgorithm.covers`` with the operation's arguments."""
        parameter, options = self._parameter(args, options)
        return super().covers(output, (x, parameter), **options)

    def backward_tolerance(self, x, /, grad, *args, **options) -> Array:
        """``ElementwiseAlgorithm.backward_tolerance`` with the operation's arguments after ``grad``."""
        parameter, options = self._parameter(args, options)
        return super().backward_tolerance((x, parameter), grad, **options)

    def backward_finite_range(self, x, /, grad, *args, **options) -> tuple[Array, Array]:
        """``ElementwiseAlgorithm.backward_finite_range`` with the operation's arguments after ``grad``."""
        parameter, options = self._parameter(args, options)
        return super().backward_finite_range((x, parameter), grad, **options)

    def backward_may_be(self, kind: str, x, /, grad, *args, **options) -> Array:
        """``ElementwiseAlgorithm.backward_may_be`` with the operation's arguments after ``grad``."""
        parameter, options = self._parameter(args, options)
        return super().backward_may_be(kind, (x, parameter), grad, **options)

    def backward_covers(self, output, x, /, grad, *args, **options) -> Array:
        """``ElementwiseAlgorithm.backward_covers`` with the operation's arguments after ``grad``."""
        parameter, options = self._parameter(args, options)
        return super().backward_covers(output, (x, parameter), grad, **options)

    def _parameter(self, args: tuple, options: dict) -> tuple:
        """The operation's one argument (gelu's ``approximate``, softplus's ``beta``; silu has none), positional or named."""
        word = {"gelu": "approximate", "softplus": "beta"}.get(self.op)
        default = {"gelu": "none", "softplus": 1}.get(self.op)
        if word is None:
            if args:
                raise TypeError("silu's queries take no argument after x (and grad)")
            return None, options
        if len(args) > 1 or (args and word in options):
            raise TypeError(f"{self.op}'s queries take one argument, {word}, after x (and grad)")
        value = args[0] if args else options.pop(word, default)
        return value, options


def _measured(reference: Result, forms: list, workers) -> Result:
    """The method's result: the bounds of the forms measured from the reference and not widened to it; the normal answer
    is the first form's."""

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        return _widest(reference._single(), [f._bounds_of(compute, ulps, flush, standard, workers) for f in forms], workers, hold=False)

    def normal(compute, flush, workers=None) -> Array:
        return forms[0].normal(compute, flush_to_zero=flush, workers=workers)

    return _method_result(reference, bounds, normal)


def gelu_algorithm(*, formula: bool = False, polynomial: bool = False, onednn: str | None = None, exp_ulps=None, ulps=None) -> ActivationAlgorithm:
    """A named algorithm of gelu, exactly one method: ``formula`` (PyTorch's forward and gradient formulas, both forms:
    CUDA's and the Linux CPU's erf form, every device's tanh form), ``polynomial`` (the formulas with PyTorch's own CPU
    erf, a polynomial: its CPU kernel wherever PyTorch calls no oneDNN kernel, every format on a macOS CPU and float16
    on an x86 CPU; the erf form only), or ``onednn`` (oneDNN's kernels as PyTorch's Linux and
    Windows CPUs call them: ``"sve"`` for Arm with SVE at 16 bytes, such as the GB10's, its erf form forward and
    backward and its tanh form forward, float32 and both 16-bit formats; ``"avx512"`` for x86 with AVX-512, its erf form
    forward and backward, float32 and bfloat16). Under ``onednn`` the kernel's own sequence is followed step by step
    in float32, each rounding as it makes it; only the values it takes from the C library (the Arm lookup table's erff
    and expf, the 16-bit backward's) range over c ulps, so the x86 kernels and the Arm float32 backward give one
    value: their exact output. With ``flush_to_zero`` the kernels run as under ``torch.set_flush_denormal(True)``: each
    operation reads a subnormal operand as a zero of its sign and gives a zero of its sign for a tiny result, tiny before
    the rounding on Arm and after it on x86; threads that do not flush may compute part of an array, so the bounds also
    hold the unflushed kernel's output, and the normal answer is the flushing kernel's. It takes arrays, not earlier
    results. Proof: ``proofs/gelu.md``."""
    named = [m for m, on in (("formula", formula), ("polynomial", polynomial), ("onednn", onednn is not None)) if on]
    if len(named) != 1:
        raise ValueError("gelu_algorithm takes exactly one of formula, polynomial, onednn")
    if onednn is not None and onednn not in _ONEDNN_FORMATS:
        raise ValueError(f"gelu_algorithm's onednn names the CPU's kernels, 'sve' or 'avx512', got {onednn!r}")
    if exp_ulps is not None and not polynomial:
        raise ValueError("exp_ulps belongs to the polynomial method")
    return ActivationAlgorithm("gelu", named[0], ulps, exp_ulps, isa=onednn)


def silu_algorithm(*, formula: bool = False, ulps=None) -> ActivationAlgorithm:
    """A named algorithm of silu: ``formula`` (PyTorch's forward and gradient formulas, the exponential overflowing to
    inf). Proof: ``proofs/silu.md``."""
    if not formula:
        raise ValueError("silu_algorithm takes its method, formula")
    return ActivationAlgorithm("silu", "formula", ulps)


def softplus_algorithm(*, threshold=20, ulps=None) -> ActivationAlgorithm:
    """A named algorithm of softplus: ``threshold``, PyTorch's kernel, which returns ``x`` (the gradient ``grad``) where
    ``fl(beta x)`` passes ``threshold`` (default 20, PyTorch's), held in the compute format as beta is. Proof:
    ``proofs/softplus.md``."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("softplus_algorithm's threshold must be a real number")
    return ActivationAlgorithm("softplus", "threshold", ulps, None, threshold)
