"""``atan2`` (category ``elementary.trig``), ``hypot`` (``elementary.power``), and ``xlogy``, ``xlog1py``, ``logaddexp``,
and ``logaddexp2`` (``elementary.exp_log``): the functions of two operands (internal; the namespaces re-export them).

Each element is the exact value rounded once: ``atan2(y, x)`` from Lemma K's enclosure, transcendental but at its zeros
(``proofs/inverse_trig.md``), ``hypot(x, y)`` by Lemma R, exact where the sum of squares is a square
(``proofs/reciprocal_trig.md``), ``x log(y)`` and ``x log1p(y)`` from Lemma Y's enclosure times the exact x
(``proofs/xlogy.md``, ``proofs/xlog1py.md``), and ``logaddexp`` and ``logaddexp2`` from the enclosure at the exact
difference (``proofs/logaddexp.md``, ``proofs/logaddexp2.md``). The tolerance of atan2, hypot, logaddexp, and logaddexp2
is the exact worst case over the model's implementations: the values a library function of the pair within ``ulps``
units in the last place of the exact value may return in the compute format, then rounded to the output; that of xlogy
and xlog1py is the formula's chain, one library logarithm times x, rounded. Each gradient is summed over the copies
broadcasting made of its operand (``divide``'s backward): atan2's and hypot's bound PyTorch's formulas step by step,
logaddexp's and logaddexp2's the default model, with PyTorch's formulas as their method ``formula``."""

from __future__ import annotations

import functools
import inspect
import math

from .. import _native
from .._array import Array
from .._fenv import ieee
from ..boundaries import Boundary, OpSpec, Uses, default_compute, register
from ..convert import asarray
from ..errors import ReferenceUnavailableError
from ..exact import ExactArray, exact_entry
from ..formats import Format, Rounding, _float_codes, float32, float64, get_format, uint8
from ..result import NAN, PLUS_INF, Bounds, Result, check_ulps
from ..values import ComplexValue
from ._operands import (Operand, bools_as_integers, broadcast_to, exact_scalar, grad_operand, integer_promotion, integers_read_as, operand,
                        scalar_operand)
from ._paths import BinaryAlgorithm
from ._product_core import combined
from ._rounding import MAX_PRECISION, bound_precision, compute_format, encode_options, output_format, tolerance_ulps
from ._shapes import broadcast_copies, broadcast_shapes
from .any_of import _widest
from .divide import _gradient, _negated, _quotient, reciprocal
from .elementwise import _SCALARS, HeldPairAlgorithm, _array_sources, _inputs, _no_gradient, _sources, add, multiply, subtract
from .functions import DEFAULT_ULPS, _TILE, _data, _decided
from .functions import _forward as _function_forward
from .power import _reference, _stored
from .reduction import sum as _sum

_CODES = {"atan2": _native.FN_ATAN2, "hypot": _native.FN_HYPOT, "xlogy": _native.FN_XLOGY, "xlog1py": _native.FN_XLOG1PY,
          "logaddexp": _native.FN_LOGADDEXP, "logaddexp2": _native.FN_LOGADDEXP2}
# logaddexp's and logaddexp2's factor 1 / (1 + B**(x - a)), the gradient in a at (a, x)
_FACTORS = {"logaddexp": _native.FN_DLOGADDEXP, "logaddexp2": _native.FN_DLOGADDEXP2}
_GRADIENT_LIMITATIONS = ("real floating-point operands only: integer and bool operands have no gradient, nor does a scalar operand",)

register(OpSpec("atan2", boundaries={"function": Boundary("function", "atan2(y, x): one library function of the pair per element")},
                guarantee="correctly_rounded"))
register(OpSpec("hypot", boundaries={"function": Boundary("function", "hypot(x, y): one library function of the pair per element")},
                guarantee="correctly_rounded"))
register(OpSpec("logaddexp", boundaries={"function": Boundary("function", "logaddexp(x, y): one library function of the pair per element with no exponent "
                                                                         "limit")},
                guarantee="correctly_rounded"))
register(OpSpec("logaddexp2", boundaries={"function": Boundary("function", "logaddexp2(x, y): one library function of the pair per element with no exponent "
                                                                          "limit")},
                guarantee="correctly_rounded"))
for _op, _base in (("logaddexp", "e"), ("logaddexp2", "2")):
    register(OpSpec(f"{_op}.backward",
                    boundaries={name: {"factor": Boundary("function", f"1 / (1 + {_base}**({other} - {name[-1]})): one library function per copy with no "
                                                                      "exponent limit"),
                                       "product": Boundary("round", "grad * factor, per copy"),
                                       "copies": Uses("sum", f"the sum over {name[-1]}'s broadcast copies")}
                                for name, other in (("grad_x", "y"), ("grad_y", "x"))},
                    guarantee="correctly_rounded", limitations=_GRADIENT_LIMITATIONS))
register(OpSpec("atan2.backward",
                boundaries={name: {"sum": Uses("add", "y * y + x * x, each product rounded"),
                                   "reciprocal": Uses("reciprocal", "1 / sum, and +0 where the stored sum is 0"),
                                   "product": Uses("multiply", f"(grad * {factor}) * reciprocal, per copy"),
                                   "copies": Uses("sum", f"the sum over {name[-1]}'s broadcast copies")}
                            for name, factor in (("grad_y", "x"), ("grad_x", "-y"))},
                guarantee="correctly_rounded", limitations=_GRADIENT_LIMITATIONS))
_LOGARITHM = {"xlogy": "log", "xlog1py": "log1p"}
for _op, _log in _LOGARITHM.items():
    _edge = "0" if _op == "xlogy" else "-1"
    register(OpSpec(_op, boundaries={"logarithm": Boundary("function", f"L = {_log}(y): one library function per element with no exponent limit"),
                                     "product": Boundary("round", "x * L, and +0 where x is 0")}, guarantee="correctly_rounded"))
    _grad_y = {"quotient": Boundary("round", "q = x / " + ("y" if _op == "xlogy" else "s") + ", with no exponent limit"),
               "product": Boundary("round", "grad * q, per copy"), "copies": Uses("sum", "the sum over y's broadcast copies")}
    if _op == "xlog1py":
        _grad_y = {"sum": Boundary("round", "s = 1 + y"), **_grad_y}
    register(OpSpec(f"{_op}.backward",
                    boundaries={"grad_x": {"logarithm": Boundary("function", f"L = {_log}(y): one library function per element with no exponent limit"),
                                           "product": Boundary("round", f"grad * L, and +0 where x is 0 and y <= {_edge}, per copy"),
                                           "copies": Uses("sum", "the sum over x's broadcast copies")},
                                "grad_y": _grad_y},
                    guarantee="correctly_rounded", limitations=_GRADIENT_LIMITATIONS))
register(OpSpec("hypot.backward",
                boundaries={name: {"result": Uses("hypot", "the forward's result"), "product": Uses("multiply", f"grad * {name[-1]}"),
                                   "quotient": Uses("divide", "product / result, per copy"),
                                   "copies": Uses("sum", f"the sum over {name[-1]}'s broadcast copies")}
                            for name in ("grad_x", "grad_y")},
                guarantee="correctly_rounded", limitations=_GRADIENT_LIMITATIONS))


def _kind_of(v) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, (complex, ComplexValue)):
        return "complex"
    if isinstance(v, _SCALARS):
        return "float"
    return operand(v).array.dtype.kind


def _counted(v):
    """A bool as the integers 0 and 1: a bool scalar as an int, a bool array as uint8."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, _SCALARS):
        return v
    X = operand(v)
    return bools_as_integers(X)


def _pair(op: str, a, b) -> tuple:
    """The operands broadcast to their common shape, the format the model starts from, the shape, and the format two
    integer operands are converted to first (None otherwise), as the proofs' Two operands paragraphs give them: two
    floating-point operands promoted as ``multiply`` promotes them (an array of shape () beside one with dimensions taken
    by its value); an integer or bool array beside a floating-point operand read in that operand's format F (float32
    beside a scalar), its conversion within the radius ``integers_read_as`` gives; a scalar taken by its value; and two
    integer or bool operands read in float32, the conversion made or left out."""
    a, b = _sources(_counted(a), _counted(b))
    kinds = [_kind_of(v) for v in (a, b)]
    if "complex" in kinds:
        raise TypeError(f"{op} takes real, integer and bool operands, not complex ones")
    if all(isinstance(v, _SCALARS) for v in (a, b)):
        raise TypeError(f"{op} needs at least one array operand")
    if "float" not in kinds:
        (A, B), _, _, shape = _inputs(op, a, b)
        return A, B, float32, shape, float32
    if any(k == "int" and not isinstance(v, _SCALARS) for v, k in zip((a, b), kinds)):
        fmt = integer_promotion(op, [operand(v).array.dtype for v, k in zip((a, b), kinds) if k == "float" and not isinstance(v, _SCALARS)])
        found = []
        for v, k in zip((a, b), kinds):
            if isinstance(v, _SCALARS):
                found.append(scalar_operand([exact_scalar(v)], "float", (), fmt))
            else:
                found.append(integers_read_as(operand(v), fmt) if k == "int" else operand(v))
        shape = broadcast_shapes(*(A.array.shape for A in found))
        return broadcast_to(found[0], shape), broadcast_to(found[1], shape), fmt, shape, None
    (A, B), fmt, _, shape = _inputs(op, a, b)
    return A, B, fmt, shape, None


def _result(op: str, A: Operand, B: Operand, base: Format, held, out: Format, rounding, overflow, workers, backward) -> Result:
    """``op`` of the pair (A, B) rounded once, with the bounds of one library function of the pair within ``ulps`` in
    the compute format, then rounded to ``out``; ``held`` the format two integer operands are converted to first."""
    code = _CODES[op]
    rounded, encodings, exact, codes = _reference(op, code, None, A, B, out, rounding, overflow, workers)
    shape = A.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    ad, bd = _data(A.array), _data(B.array)
    held_layout = None if held is None else held._layout

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, base)
        u = tolerance_ulps(ulps, DEFAULT_ULPS[op])
        arguments = (compute, ulps, flush, standard, workers)
        (sa, ma), (sb, mb) = _stored(A, arguments), _stored(B, arguments)
        w = bound_precision(C, out)
        calls = [functools.partial(_native.binary_bounds, code, 0, *ad, *sa, ma, *bd, *sb, mb, C._layout, held_layout, flush, u.numerator,
                                   u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), op, shape), 4)
        return {"y": Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, base)
        an, bn = _data(A.normal(compute, flush, workers)), _data(B.normal(compute, flush, workers))
        calls = [functools.partial(_native.binary_normal, code, *an, *bn, C._layout, held_layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {"y": Array(out, shape, b"".join(_decided(_native.run(calls, workers), op, shape)))}

    return Result(op, "correctly_rounded", {"y": rounded}, {"y": exact}, tolerance, backward, normal)


def _forward(op: str, a, b, dtype, rounding, overflow, workers, backward) -> Result:
    A, B, fmt, shape, held = _pair(op, a, b)
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"{op}'s output dtype must be a floating-point format, got {out.name}")
    return _result(op, A, B, fmt, held, out, rounding, overflow, workers, backward)


def _masked_reciprocal(S: Result, fmt: Format, workers) -> Result:
    """PyTorch's ``recip`` of atan2's backward: 1 / S with +0 in its place where the stored sum S is 0 (the mask
    ``denom == 0``), S read by its finite range (``activation.py``'s ``_at_ends``). Where S's range holds 0 and reaches
    above it, recip's range is {0} joined with [1 / s_hi, +inf]: [0, the format's largest value] with +inf among the
    flags; where it is {0}, +0 alone (proofs/inverse_trig.md, The backward, The model)."""
    from .activation import _at_ends, _filled, _picked, _sign_mask

    R = _at_ends((S,), lambda s: reciprocal(s, dtype=fmt, workers=workers))
    zero = (int.from_bytes(_sign_mask(S.rounded, -1.0), "little") & ~int.from_bytes(_sign_mask(S.rounded, 0.0), "little")).to_bytes(S.rounded.size,
                                                                                                                                     "little")
    shape = S.rounded.shape
    plus_zero = _filled(0.0, fmt, shape)
    rounded = _picked(zero, R.rounded, plus_zero)
    flags, mids = R.exact._storage()
    zero_flag, zero_mid = exact_entry(0)
    n = rounded.size
    exact = ExactArray._from_storage(shape, 1, _native.select_elements(zero, flags, bytes([zero_flag]) * n),
                                     _native.select_elements(zero, mids, zero_mid * n))

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        arguments = (compute, ulps, flush, standard, workers)
        sb, rb = S._bounds_of(*arguments), R._bounds_of(*arguments)
        nonempty = int.from_bytes(_sign_mask(sb.low, -math.inf), "little")
        low_above = int.from_bytes(_sign_mask(sb.low, 0.0), "little")
        high_above = int.from_bytes(_sign_mask(sb.high, 0.0), "little")
        may_zero = nonempty & ~low_above
        reaches, only_zero = (may_zero & high_above).to_bytes(n, "little"), (may_zero & ~high_above).to_bytes(n, "little")
        nan_flags = bytes(sb.flags.buffer).translate(bytes(f & NAN for f in range(256)))
        if 1 not in reaches and 1 not in only_zero:
            found = rb
        else:
            reach_flags = bytes(f | PLUS_INF for f in nan_flags)
            reached = Bounds(Array.zeros(float64, shape), plus_zero, _filled(float(fmt.max_finite.to_fraction()), fmt, shape), Array(uint8, shape, reach_flags))
            zeros = Bounds(Array.zeros(float64, shape), plus_zero, plus_zero, Array(uint8, shape, nan_flags))
            found = Bounds(*(_picked(only_zero, _picked(reaches, a, b), c) for a, b, c in zip(rb._arrays(), reached._arrays(), zeros._arrays())))
        return {"output": _widest(rounded, [found], workers, hold=True)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        sn = S.normal(compute, flush_to_zero=flush, workers=workers)
        at_zero = (int.from_bytes(_sign_mask(sn, -1.0), "little") & ~int.from_bytes(_sign_mask(sn, 0.0), "little")).to_bytes(n, "little")
        return {"output": _picked(at_zero, R.normal(compute, flush_to_zero=flush, workers=workers), plus_zero)}

    return Result("reciprocal", "correctly_rounded", {"output": rounded}, {"output": exact}, tolerance, None, normal)


def _atan2_term(which: str, fmt: Format):
    """atan2's per-copy formula for grad_y (``which``) or grad_x: (grad * x) * recip or (grad * -y) * recip, with
    recip = 1 / (y * y + x * x) masked (``_masked_reciprocal``), each step rounded to the dtype; the last product reads
    recip by its finite range."""
    from .activation import _at_ends

    def term(g: Operand, x: Operand, y: Operand, workers, last: dict) -> Result:
        step = dict(dtype=fmt, workers=workers)
        recip = _masked_reciprocal(add(multiply(y, y, **step), multiply(x, x, **step), **step), fmt, workers)
        factor = multiply(g, x if which == "grad_y" else _negated(y), **step)
        return _at_ends((recip, factor), lambda r, p: multiply(p, r, workers=workers, **last), product=True)

    return term


def _hypot_term(which: str, fmt: Format):
    """hypot's per-copy formula for grad_x (``which``) or grad_y: (grad * x) / result or (grad * y) / result, the
    product rounded to the dtype, divided by the forward's stored result as an operand with its box (which may
    reach 0, where the quotient may be NaN)."""
    from .activation import _at_ends

    def term(g: Operand, x: Operand, y: Operand, workers, last: dict) -> Result:
        result = _result("hypot", x, y, fmt, None, fmt, Rounding.NEAREST_EVEN, None, workers, None)
        product = multiply(g, x if which == "grad_x" else y, dtype=fmt, workers=workers)
        return _at_ends((product,), lambda p: _quotient("divide", p, result, workers=workers, **last))

    return term


def _backward(op: str, a, b, grad, dtype, rounding, overflow, workers) -> Result:
    """The gradients of atan2(y, x) (a = y, b = x) or hypot(x, y) (a = x, b = y): for each array operand, its exact
    gradient summed over its broadcast copies, rounded once, with the bounds of PyTorch's formula on the copies and
    their sum (``divide``'s ``_gradient``)."""
    a, b = _sources(a, b)
    A, B, fmt, shape, held = _pair(f"{op}.backward", a, b)
    G = grad_operand(f"{op}.backward", grad, shape, fmt, operands=[*_array_sources(a, b), A, B])
    if held is not None or fmt.kind != "float":
        raise TypeError(f"{op}'s gradient needs floating-point operands, got {fmt.name}")
    X, Y = (B, A) if op == "atan2" else (A, B)  # the x and y values
    names = ("grad_y", "grad_x") if op == "atan2" else ("grad_x", "grad_y")
    gradients = {}
    for name, source in zip(names, (a, b)):
        if _no_gradient(source):
            continue
        if op == "atan2":
            which, term, native = (3 if name == "grad_y" else 4), _atan2_term(name, fmt), None
        else:
            which, term, native = (0 if name == "grad_x" else 1), _hypot_term(name, fmt), _native.hypot_backward_reference
        gradients[name] = _gradient(f"{op}.backward", which, G, X, Y, operand(source).array, shape, fmt, dtype, rounding, overflow, workers, term,
                                    native)
    return combined(f"{op}.backward", gradients)


_TWO_OPERANDS = """Broadcasting follows NumPy's rules. Two floating-point operands are promoted as ``multiply`` promotes them (an
    array of shape () beside one with dimensions is taken by its value); an integer or bool array beside a floating-point
    operand is read in that operand's format (float32 beside a scalar; a float8 format raises TypeError), and two integer
    or bool operands give float32 unless ``dtype`` says otherwise, the reference the function of the integers
    themselves; a scalar is taken by its value. An implementation that rounds a floating-point scalar operand, or one
    of shape (), to a format first, as PyTorch's CPU does beside a 16-bit array, is the operation's named algorithm
    with ``held=``, whose docstring names PyTorch's reading."""


def _filled(f, **parts) -> None:
    """f's docstring with its ``{name}`` fields filled from ``parts``, each cleaned of its indentation as the docstring
    is (``inspect.cleandoc``), so every Python version gives the result one indentation: from 3.13 the compiler strips a
    docstring literal's indentation, but not that of a string spliced into it."""
    f.__doc__ = inspect.cleandoc(f.__doc__).format(**{k: inspect.cleandoc(v) for k, v in parts.items()})


_PAIR_TOLERANCE = """``tolerance()`` bounds an implementation whose function is within ``ulps`` units in the last place of the exact value
    in the compute format (default 1), then rounded to the output: the exact worst case. The operands may also be earlier
    results, as ``Result`` describes."""


@ieee
def _atan2_backward(y, x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """The gradients of ``atan2(y, x)`` for the output gradient ``grad``: ``grad_y = grad x / (x**2 + y**2)`` and
    ``grad_x = -grad y / (x**2 + y**2)``, each summed over the copies broadcasting made of its operand, in that operand's
    shape, every element one exact sum of fractions rounded once, ties included. ``tolerance()`` bounds PyTorch's
    formula, ``(grad * x) * recip`` and ``(grad * -y) * recip`` with ``recip = 1 / (y * y + x * x)`` and +0 in its place
    where that stored sum is 0, each step one operation of this library rounded to the dtype, then the sum over the
    copies. Where the derivative does not exist (both operands zero) and at the special values the value is that formula's
    by IEEE rules on exact values: zeros at y = x = 0 for a finite ``grad``, NaN for an infinite operand's own product
    with the reciprocal's 0. A scalar operand gets no gradient, and integer operands have none. Proof:
    ``proofs/inverse_trig.md``."""
    return _backward("atan2", y, x, grad, dtype, rounding, overflow, workers)


@ieee
def atan2(y, x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """The angle of the point ``(x, y)``, elementwise: the exact ``atan2(y, x)`` in [-pi, pi], rounded once.

    Special values are C23 Annex F's: a zero ``y`` gives a zero of its sign beside ``x`` > 0, +0, or +inf, and pi of its
    sign beside ``x`` < 0, -0, or -inf; ``atan2(+-inf, +-inf)`` is +-pi / 4 or +-3 pi / 4. The only exact values are the
    zeros; every other finite pair gives a transcendental value, rounded from Lemma K's enclosure refined until the rounding
    is certain (``ReferenceUnavailableError`` if a precision cap is reached first). {_TWO_OPERANDS}

    {_PAIR_TOLERANCE} A box that holds 0 in both operands, or in ``y`` beside an ``x`` reaching below 0, has the range
    [-pi, pi]. Proof: ``proofs/inverse_trig.md``.
    """
    sources = (y, x)

    def backward(grad, **options):
        return _atan2_backward(*sources, grad, **options)

    return _forward("atan2", y, x, dtype, rounding, overflow, workers, backward)


_filled(atan2, _TWO_OPERANDS=_TWO_OPERANDS, _PAIR_TOLERANCE=_PAIR_TOLERANCE)
atan2.backward = _atan2_backward


@ieee
def _hypot_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """The gradients of ``hypot(x, y)`` for the output gradient ``grad``: ``grad_x = grad x / hypot(x, y)`` and
    ``grad_y = grad y / hypot(x, y)``, each summed over the copies broadcasting made of its operand, in that operand's
    shape: one term is ``sign(grad x) sqrt(grad**2 x**2 / (x**2 + y**2))``, rounded by Lemma R, ties included, and a sum
    of such roots is decided by their classes (``foundations.md``, Sums of square roots). ``tolerance()`` bounds
    PyTorch's formula on the forward's result, ``grad * x / result``, the product rounded to the dtype before the
    division, then the sum over the copies. At y = x = 0 and at the special values the value is that formula's by IEEE
    rules on exact values: NaN at two zeros and for an infinite operand's own gradient, a zero for the other one's. A
    scalar operand gets no gradient, and integer operands have none. Proof: ``proofs/reciprocal_trig.md``."""
    return _backward("hypot", x, y, grad, dtype, rounding, overflow, workers)


@ieee
def hypot(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """``sqrt(x**2 + y**2)``, elementwise: the exact value rounded once.

    The sum of squares is formed exactly and its root rounded by Lemma R: exact, ties included, where the sum is the square
    of a dyadic number (``hypot(3, 4)`` is 5, ``hypot(x, 0)`` is ``|x|``), and irrational everywhere else, so never where a
    rounding changes. Special values are C23 Annex F's: an infinite operand gives +inf, NaN beside it included; a NaN
    operand beside no infinity gives NaN; two zeros give +0. Past the output's largest value the result is rounded as any
    such value is. {_TWO_OPERANDS}

    {_PAIR_TOLERANCE} Proof: ``proofs/reciprocal_trig.md``.
    """
    sources = (x, y)

    def backward(grad, **options):
        return _hypot_backward(*sources, grad, **options)

    return _forward("hypot", x, y, dtype, rounding, overflow, workers, backward)


_filled(hypot, _TWO_OPERANDS=_TWO_OPERANDS, _PAIR_TOLERANCE=_PAIR_TOLERANCE)
hypot.backward = _hypot_backward


def hypot_algorithm(*, held) -> HeldPairAlgorithm:
    """A named algorithm of ``hypot``: ``held``, its scalar operand first rounded to nearest even to ``held``, forward and
    backward (``HeldPairAlgorithm``; ``proofs/reciprocal_trig.md``, Held scalars). PyTorch's CPU (2.15.0) converts a
    float64 or float32 scalar operand of shape () to a float16 or bfloat16 array's format first, in either place:
    ``"operand"`` covers its forward and the array's gradient with any ``compute``. A float64 value reaches bfloat16
    through float32 everywhere, and float16 through float32 on Linux and Windows: ``("float32", "operand")``
    (``proofs/foundations.md``, How a number reaches a 16-bit type). The gradient of the operand of shape () is not
    PyTorch's: its formula ``grad * y / result`` reads y in float32 in the product and divides by the forward's rounded
    output, which no one held reading describes."""
    return HeldPairAlgorithm("hypot", "hypot_held", held, hypot, hypot.backward)


def atan2_algorithm(*, held) -> HeldPairAlgorithm:
    """A named algorithm of ``atan2``: ``held``, its scalar operand first rounded to nearest even to ``held``, forward and
    backward (``HeldPairAlgorithm``; ``proofs/inverse_trig.md``, Held scalars). Its queries take the operands as
    ``atan2(y, x)`` does. PyTorch's CPU (2.15.0) beside a float16 or bfloat16 array, with a float64 or float32
    operand of shape () in either place, reads it two ways, so two objects describe it:

    - the forward casts it to the array's format first: ``held="operand"`` (a float64 value reaches bfloat16 through
      float32 everywhere, and float16 through float32 on Linux and Windows: ``("float32", "operand")``), with any
      ``compute``;
    - the gradients, ``(grad * x) * recip`` and ``(grad * -y) * recip``, take it through ``mul``'s and ``add``'s scalar
      paths, read in float32 whatever the query's ``compute``: ``held="float32"``, with any ``compute``."""
    return HeldPairAlgorithm("atan2", "atan2_held", held, atan2, atan2.backward)


# ---- xlogy and xlog1py (proofs/xlogy.md, proofs/xlog1py.md)

_VALUE, _GRAD_Y = 0, 1  # xlogy_bounds' chains: the value fl(a L~) (with a mask), grad_y's fl(g fl*(x / s))
_FORMULA = 1  # xlogy_bounds' option: the logarithm within ulps in the compute format's range


def _chain_reference(op: str, which: int, A: Operand, Y: Operand, M: Operand | None, out: Format, rounding, overflow, workers) -> tuple:
    """The reference of a chain's elements as ``_reference`` gives it: xlogy (xlog1py) of (A, Y); with the mask M, the
    masked xlogy(g, y) of grad_x (one copy each); grad_y's (g x) / s, M the x."""
    if which == _VALUE and M is None:
        return _reference(op, _CODES[op], None, A, Y, out, rounding, overflow, workers)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    shape = A.array.shape
    xlog1py = op == "xlog1py"
    kernel = (functools.partial(_native.xlogy_backward_reference, int(xlog1py)) if which == _VALUE
              else functools.partial(_native.quotient_backward_reference, 6 if xlog1py else 5))
    data = [_data(O.array) for O in (A, M, Y)]
    calls = [functools.partial(kernel, 1, *data[0], *data[1][:2], *data[2], 1, False, out._layout, *codes, i0, i1)
             for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
    encodings, flags, midpoints = _native.joined(_native.run(calls, workers), 3)
    return Array(out, shape, encodings), encodings, ExactArray._from_storage(shape, 1, flags, midpoints), codes


def _chain(op: str, which: int, A: Operand, Y: Operand, M: Operand | None, base: Format, held, out: Format, rounding, overflow, workers,
           formula: bool = False, given_ulps=None, backward=None, reference: tuple | None = None) -> Result:
    """One of xlogy's (xlog1py's) chains, rounded once, with its bounds (``csrc/elementary.c``'s xlogy_bounds): which _VALUE
    the default model fl(a L~), L~ the logarithm within ``ulps`` with no exponent limit (in the compute format's range with
    ``formula``), and with M (grad_x's x) PyTorch's mask; which _GRAD_Y grad_y's chain fl(g fl*(x / s)), A the g and M the
    x. ``held`` the format two integer operands are converted to first; ``reference`` one ``_chain_reference`` gave."""
    code = _CODES[op]
    rounded, encodings, exact, codes = reference or _chain_reference(op, which, A, Y, M, out, rounding, overflow, workers)
    shape = A.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    ad, yd = _data(A.array), _data(Y.array)
    md = (None, None, False) if M is None else _data(M.array)
    held_layout = None if held is None else held._layout
    options = _FORMULA if formula else 0

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, base)
        u = tolerance_ulps(given_ulps if ulps is None else ulps, DEFAULT_ULPS[_LOGARITHM[op]])
        arguments = (compute, ulps, flush, standard, workers)
        (sa, ma), (sy, my) = _stored(A, arguments), _stored(Y, arguments)
        sm, mm = ((None, False), None) if M is None else _stored(M, arguments)
        w = bound_precision(C, out)
        calls = [functools.partial(_native.xlogy_bounds, which, code, options, *ad, *sa, ma, *yd, *sy, my, *md, *sm, mm, C._layout, held_layout, flush,
                                   u.numerator, u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), op, shape), 4)
        return {"output": Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, base)
        an, yn = _data(A.normal(compute, flush, workers)), _data(Y.normal(compute, flush, workers))
        mn = (None, None, False) if M is None else _data(M.normal(compute, flush, workers))
        calls = [functools.partial(_native.xlogy_normal, which, code, *an, *yn, *mn, C._layout, held_layout, flush, out._layout, *codes, MAX_PRECISION,
                                   i0, i1) for i0, i1 in tiles]
        return {"output": Array(out, shape, b"".join(_decided(_native.run(calls, workers), op, shape)))}

    return Result(op, "correctly_rounded", {"output": rounded}, {"output": exact}, tolerance, backward, normal)


def _xlogy_forward(op: str, x, y, dtype, rounding, overflow, workers, backward, formula: bool = False, ulps=None) -> Result:
    A, B, fmt, shape, held = _pair(op, x, y)
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"{op}'s output dtype must be a floating-point format, got {out.name}")
    return _chain(op, _VALUE, A, B, None, fmt, held, out, rounding, overflow, workers, formula, ulps, backward)


def _summed(per_copy: Result, target_shape: tuple, shape: tuple, out: Format, rounding, overflow, workers) -> Result:
    """A gradient's per-copy terms (of the broadcast ``shape``) summed over each element's copies into ``target_shape``,
    as PyTorch's ``sum_to_size`` does, in ``out``; the terms themselves where there is one copy each."""
    if tuple(target_shape) == tuple(shape):
        return per_copy
    gather, width = broadcast_copies(shape, target_shape)
    size = math.prod(target_shape)
    found = _sum(per_copy._view(gather, (size, width), None), axis=-1, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    return found._view(None, tuple(target_shape), None)


def _formula_grad_y(op: str, G: Operand, X: Operand, Y: Operand, fmt: Format, out: Format, rounding, overflow, workers) -> Result:
    """PyTorch's grad_y per copy as written: fl(fl(g x) / y), or fl(fl(g x) / fl(y + 1)), each tensor operation's output
    in the tensor's format, the product taken past its overflow (``_at_ends``)."""
    from .activation import _at_ends

    last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    product = multiply(G, X, dtype=fmt, workers=workers)
    if op == "xlogy":
        return _at_ends((product,), lambda p: _quotient("divide", p, Y, **last))
    S = add(Y, 1.0, dtype=fmt, workers=workers)
    return _at_ends((product,), lambda p: _quotient("divide", p, S, **last))


def _xlogy_backward(op: str, x, y, grad, dtype, rounding, overflow, workers, formula: bool = False, ulps=None) -> Result:
    """The gradients of xlogy(x, y) or xlog1py(x, y): for each array operand, its exact gradient summed over its broadcast
    copies, rounded once, with the bounds of the default models' chains on the copies and their sum (``divide``'s
    ``_gradient``); with ``formula`` PyTorch's backward as written, measured from that reference."""
    x, y = _sources(x, y)
    X, Y, fmt, shape, held = _pair(f"{op}.backward", x, y)
    G = grad_operand(f"{op}.backward", grad, shape, fmt, operands=[*_array_sources(x, y), X, Y])
    if held is not None or fmt.kind != "float":
        raise TypeError(f"{op}'s gradient needs floating-point operands, got {fmt.name}")
    xlog1py = op == "xlog1py"
    gradients = {}
    for name, source in (("grad_x", x), ("grad_y", y)):
        if _no_gradient(source):
            continue
        target = operand(source).array
        if name == "grad_x":
            def term(g, x_, y_, workers, last):
                return _chain(op, _VALUE, g, y_, x_, fmt, None, last.get("dtype", fmt), last.get("rounding", Rounding.NEAREST_EVEN), last.get("overflow"),
                              workers, given_ulps=ulps)

            found = _gradient(f"{op}.backward", int(xlog1py), G, X, Y, target, shape, fmt, dtype, rounding, overflow, workers, term,
                              _native.xlogy_backward_reference)
        else:
            def term(g, x_, y_, workers, last):
                return _chain(op, _GRAD_Y, g, y_, x_, fmt, None, last.get("dtype", fmt), last.get("rounding", Rounding.NEAREST_EVEN), last.get("overflow"),
                              workers)

            found = _gradient(f"{op}.backward", 6 if xlog1py else 5, G, X, Y, target, shape, fmt, dtype, rounding, overflow, workers, term)
        if formula:
            from .activation import _measured

            from . import _image

            out = output_format(dtype, target.dtype)

            def per_copy(d, r, o, name=name):
                return (_chain(op, _VALUE, G, Y, X, fmt, None, d, r, o, workers, True, ulps) if name == "grad_x"
                        else _formula_grad_y(op, G, X, Y, fmt, d, r, o, workers))

            summed = _summed(per_copy(out, rounding, overflow), target.shape, shape, out, rounding, overflow, workers)
            # beside a gradient of a narrower format, the copies also summed in it (``_image.narrow_joined``)
            f = _image.narrower(G.array.dtype, out, target.shape, shape)
            if f is not None:
                narrow = _summed(per_copy(f, Rounding.NEAREST_EVEN, None), target.shape, shape, f, Rounding.NEAREST_EVEN, None, workers)
                summed = _image.narrow_joined(summed, narrow, out)
            found = _measured(found, [summed], workers)
        gradients[name] = found
    return combined(f"{op}.backward", gradients)


_XLOGY_BACKWARD_DOC = """The gradients of ``{op}(x, y)`` for the output gradient ``grad``: ``grad_x = grad {name}(y)``, PyTorch's
    ``{op}(grad, y)``, with +0 where x is 0 and ``y <= {edge}`` (PyTorch's mask), and ``grad_y = grad x / {divisor}``, each
    summed over the copies broadcasting made of its operand, in that operand's shape, every element one exact sum
    rounded once: grad_y's a sum of fractions, grad_x's of logarithms, exactly 0 where the terms' logarithms cancel over a
    coprime base of the arguments and transcendental elsewhere. Special values are the formulas' by IEEE rules on exact
    values. ``tolerance()`` bounds the default chains: grad_x ``fl(grad L~)`` as the forward with ``grad`` in x's place,
    and grad_y ``fl(grad fl*(x / {s_step}))``{s_note}, the quotient rounded to the compute format's precision with no
    exponent limit; then the sum over the copies. PyTorch's ``fl(fl(grad x) / {divisor_step})``, whose product may
    overflow or lose bits below the smallest normal number, is ``{op}_algorithm(formula=True)``. A scalar operand gets no
    gradient, and integer operands have none. Proof: ``proofs/{op}.md``, The backward."""


@ieee
def _xlogy_grad(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                workers: int | None = None) -> Result:
    return _xlogy_backward("xlogy", x, y, grad, dtype, rounding, overflow, workers)


@ieee
def _xlog1py_grad(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    return _xlogy_backward("xlog1py", x, y, grad, dtype, rounding, overflow, workers)


@ieee
def xlogy(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    sources = (x, y)

    def backward(grad, **options):
        return _xlogy_grad(*sources, grad, **options)

    return _xlogy_forward("xlogy", x, y, dtype, rounding, overflow, workers, backward)


@ieee
def xlog1py(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            workers: int | None = None) -> Result:
    sources = (x, y)

    def backward(grad, **options):
        return _xlog1py_grad(*sources, grad, **options)

    return _xlogy_forward("xlog1py", x, y, dtype, rounding, overflow, workers, backward)


xlogy.__doc__ = f"""``x log(y)``, elementwise with broadcasting: the exact value rounded once, and 0 where x is 0.

    Special values, in this order: a NaN ``y`` gives NaN; a zero ``x`` gives +0 for every other ``y``, a negative one, a
    zero, and an infinity included (PyTorch's CPU value; a -0 there is the other zero at a tie, which ``covers()``
    accepts); else the product by IEEE rules on exact values with log's special values: a negative ``y`` gives NaN, a
    zero ``y`` an infinity of the sign opposite to x's, ``y = +inf`` one of x's sign, and an infinite ``x`` an infinity
    by the signs, NaN at ``y = 1``. The exact cases are a zero ``x`` and ``y = 1``, a zero of x's sign; every other
    value is transcendental, rounded from Lemma Y's enclosure times the exact ``x``, refined until the rounding is
    certain (``ReferenceUnavailableError`` if a precision cap is reached first). {_TWO_OPERANDS}

    ``tolerance()`` bounds the formula's chain: ``L~ = log(y)`` one library value within ``ulps`` units in the last place
    of the exact value (default 1) with no exponent limit, then ``x * L~`` rounded in the compute format and to the
    output; 0 at an exact case. PyTorch's kernel with its logarithm in the format's range, and the CPUs' 16-bit kernels,
    which round the logarithm to the tensor's format first, are ``xlogy_algorithm(formula=True)`` (with ``compute=`` the
    tensor's format for the CPUs' per-copy work, as that method says). With ``flush_to_zero`` an ``x`` that may be read as zero also gives the stored ``x``
    itself (MPS's float32 kernel returns it) or a zero. The operands may also be earlier results, as ``Result``
    describes. Proof: ``proofs/xlogy.md``.
    """
xlog1py.__doc__ = f"""``x log1p(y)`` = ``x log(1 + y)``, elementwise with broadcasting: the exact value rounded once, and 0 where x is 0.

    Special values, in this order: a NaN ``y`` gives NaN; a zero ``x`` gives +0 for every other ``y``, one at or below -1
    and an infinity included (a -0 there is the other zero at a tie, which ``covers()`` accepts); else the product by IEEE
    rules on exact values with log1p's special values: a ``y`` below -1 gives NaN, ``y = -1`` an infinity of the sign
    opposite to x's, ``y = +inf`` one of x's sign, and an infinite ``x`` an infinity by the signs, NaN at a zero ``y``.
    The exact cases are a zero ``x`` and a zero ``y``, a zero with the product of the signs; every other value is
    transcendental, rounded from Lemma Y's enclosure of the exact ``1 + y`` times the exact ``x``, so nothing is lost
    next to ``y = 0`` (``ReferenceUnavailableError`` if a precision cap is reached first). {_TWO_OPERANDS}

    ``tolerance()`` bounds the formula's chain: ``L~ = log1p(y)`` one library value within ``ulps`` units in the last
    place of the exact value (default 1.0001) with no exponent limit, then ``x * L~`` rounded in the compute format and
    to the output; 0 at an exact case. PyTorch's kernel with log1p in the format's range, which leaves this where
    ``log1p(y)`` is below the smallest normal number, and the CPUs' 16-bit kernels, which round the logarithm to the
    tensor's format first, are ``xlog1py_algorithm(formula=True)`` (with ``compute=`` the tensor's format for the CPUs'
    per-copy work, as that method says).
    With ``flush_to_zero`` an ``x`` that may be read as zero also gives the stored ``x`` itself (MPS's float32 kernel
    returns it) or a zero. The operands may also be earlier results, as ``Result`` describes. Proof:
    ``proofs/xlog1py.md``.
    """
_xlogy_grad.__doc__ = _XLOGY_BACKWARD_DOC.format(op="xlogy", name="log", edge="0", divisor="y", s_step="y", s_note="", divisor_step="y")
_xlog1py_grad.__doc__ = _XLOGY_BACKWARD_DOC.format(op="xlog1py", name="log1p", edge="-1", divisor="(1 + y)", s_step="s",
                                                   s_note=" with ``s = fl(1 + y)``", divisor_step="fl(y + 1)")
xlogy.backward = _xlogy_grad
xlog1py.backward = _xlog1py_grad


class XlogyAlgorithm(BinaryAlgorithm):
    """The named algorithm ``formula`` of ``xlogy`` or ``xlog1py`` (``proofs/xlogy.md``, ``proofs/xlog1py.md``):
    PyTorch's kernels as written, ``fl(x L~)`` with the logarithm within ``ulps`` in the compute format's range (0 at a
    zero x, NaN at a NaN y), and its backward: grad_x ``xlogy(grad, y)`` (``xlog1py(grad, y)``) by that forward with
    PyTorch's mask, and grad_y ``fl(fl(grad x) / y)`` (``fl(fl(grad x) / fl(y + 1))``), each tensor operation's output in
    the tensor's format, then the sum over the copies. The CPUs' 16-bit kernels, which round the logarithm to the
    tensor's format before the product, are this method with ``compute=`` the tensor's format for the per-copy work. One
    ``compute`` also sets the format of a broadcast operand's sum over its copies, which PyTorch accumulates in float32
    for 16-bit tensors: there the method with ``compute=`` the tensor's format holds the per-copy gradient only, checked
    on an operand of the output's shape, and the sum of the copies is ``sum``'s bounds, in float32.

    The bounds are the method's, measured from the operation's reference and not widened to it. Queries take the operands
    as ``x, y`` and the backward's ``grad`` after them. No ``run()``. With ``held=`` the factories return this method
    on a held scalar operand (``HeldPairAlgorithm``)."""

    def __init__(self, op: str, ulps=None) -> None:
        self.op = op
        self.ulps = check_ulps(ulps)
        self.name = f"{op}_formula"
        self.description = f"{op} by PyTorch's kernels, forward and gradient, the logarithm in the compute format's range"

    def _forward(self, inputs, dtype, rounding, overflow, workers) -> Result:
        from .activation import _measured

        x, y = inputs
        A, B, fmt, _, held = _pair(self.op, x, y)
        out = get_format(dtype) if dtype is not None else fmt
        known = _chain_reference(self.op, _VALUE, A, B, None, out, rounding, overflow, workers)
        reference = _chain(self.op, _VALUE, A, B, None, fmt, held, out, rounding, overflow, workers, reference=known)
        return _measured(reference, [_chain(self.op, _VALUE, A, B, None, fmt, held, out, rounding, overflow, workers, True, self.ulps, reference=known)],
                         workers)

    def _backward(self, inputs, grad, dtype, rounding, overflow, workers) -> Result:
        x, y = inputs
        return _xlogy_backward(self.op, x, y, grad, dtype, rounding, overflow, workers, True, self.ulps)


def _xlogy_algorithm(op: str, formula: bool, held, ulps):
    if not formula and held is None:
        raise ValueError(f"{op}_algorithm takes formula, held, or both")
    if not formula and ulps is not None:
        raise ValueError(f"{op}_algorithm's ulps belongs to the formula method")
    method = XlogyAlgorithm(op, ulps) if formula else None
    if held is None:
        return method
    function = xlogy if op == "xlogy" else xlog1py
    return HeldPairAlgorithm(op, f"{op}_formula_held" if formula else f"{op}_held", held, function, function.backward, method)


_XLOGY_ALGORITHM_DOC = """A named algorithm of ``{op}``: ``formula`` (PyTorch's kernels, {name} in the compute format's range, and
    its backward with grad_y's ``{grad_y}``; ``XlogyAlgorithm``), ``held`` (a scalar operand first rounded to nearest even
    to ``held``: a Python float, or a floating-point array of shape () beside an array with dimensions;
    ``HeldPairAlgorithm``), or both (the formula at the held value). ``ulps`` is the formula's library ulps where a
    query gives none. Proof: ``proofs/{op}.md``.

    PyTorch's CPU (2.15.0) beside a float16 or bfloat16 array, with a float64 or float32 operand of shape (), is
    ``formula=True`` with ``compute=`` the array's format for every output, and:

    - a ``y`` of shape (): ``held="operand"``, cast to the array's format first, forward and gradients;
    - an ``x`` of shape (): ``held="operand"`` for the forward, and ``held="float32"`` for the gradients, whose
      formulas take it through ``mul``'s scalar path, read in float32 whatever the query's ``compute``.

    For ``"operand"``, a float64 value reaches bfloat16 through float32 everywhere, and float16 through float32 on
    Linux and Windows: ``("float32", "operand")`` (``proofs/foundations.md``, How a number reaches a 16-bit type).
    With a Python float scalar operand (the Scalar overloads) PyTorch's backward is not fully ``held``: it reads a
    scalar ``y`` as a double in grad_x's mask, and in float16 and bfloat16 forms grad_y's product with a scalar ``x``
    read in float32."""


def xlogy_algorithm(*, formula: bool = False, held=None, ulps=None):
    return _xlogy_algorithm("xlogy", formula, held, ulps)


def xlog1py_algorithm(*, formula: bool = False, held=None, ulps=None):
    return _xlogy_algorithm("xlog1py", formula, held, ulps)


xlogy_algorithm.__doc__ = _XLOGY_ALGORITHM_DOC.format(op="xlogy", name="the logarithm", grad_y="fl(fl(grad x) / y)")
xlog1py_algorithm.__doc__ = _XLOGY_ALGORITHM_DOC.format(op="xlog1py", name="log1p", grad_y="fl(fl(grad x) / fl(y + 1))")


# ---- logaddexp and logaddexp2 (proofs/logaddexp.md, proofs/logaddexp2.md)


def _factor_term(op: str, G: Operand, S: Operand, O: Operand, fmt: Format, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow=None,
                 workers=None) -> Result:
    """One copy's term of logaddexp's or logaddexp2's gradient in the operand S beside O by the default model: g times
    the factor 1 / (1 + B**(O - S)), the exact value rounded once; its bounds fl(g D~), D~ the factor as one library
    value within ``ulps`` of its exact value with no exponent limit, the product rounded in the compute format and then
    to ``dtype``, joined with the reference (proofs/logaddexp.md, The backward); its normal answer the factor rounded once
    at the compute format's precision with a 20-bit exponent field, then fl(g D)."""
    code = _FACTORS[op]
    out = fmt if dtype is None else get_format(dtype)
    rounded, encodings, exact, codes = _reference(f"{op}.backward", code, G, S, O, out, rounding, overflow, workers)
    shape = S.array.shape
    tiles = _native.tiles(math.prod(shape), _TILE)
    gd, sd, od = _data(G.array), _data(S.array), _data(O.array)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, fmt)
        u = tolerance_ulps(ulps, DEFAULT_ULPS[op])
        arguments = (compute, ulps, flush, standard, workers)
        (sg, mg), (ss, ms), (so, mo) = _stored(G, arguments), _stored(S, arguments), _stored(O, arguments)
        w = bound_precision(C, out)
        calls = [functools.partial(_native.binary_gradient_bounds, code, *gd, *sg, mg, *sd, *ss, ms, *od, *so, mo, C._layout, flush, u.numerator,
                                   u.denominator, out._layout, float64._layout, *codes, encodings, w, MAX_PRECISION, i0, i1) for i0, i1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_decided(_native.run(calls, workers), f"{op}.backward", shape), 4)
        found = Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, set_flags))
        return {"g": _widest(rounded, [found], workers, hold=True)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        C = compute_format(compute, fmt)
        gn, sn, on = (_data(A.normal(compute, flush, workers)) for A in (G, S, O))
        calls = [functools.partial(_native.binary_gradient_normal, code, *gn, *sn, *on, C._layout, flush, out._layout, *codes, MAX_PRECISION, i0, i1)
                 for i0, i1 in tiles]
        return {"g": Array(out, shape, b"".join(_decided(_native.run(calls, workers), f"{op}.backward", shape)))}

    return Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)


def _lae_operands(op: str, x, y, grad) -> tuple:
    """The backward's operands (x, y as sources, A, B, G, fmt, shape): floating-point operands only."""
    x, y = _sources(x, y)
    A, B, fmt, shape, held = _pair(f"{op}.backward", x, y)
    G = grad_operand(f"{op}.backward", grad, shape, fmt, operands=[*_array_sources(x, y), A, B])
    if held is not None or fmt.kind != "float":
        raise TypeError(f"{op}'s gradient needs floating-point operands, got {fmt.name}")
    return x, y, A, B, G, fmt, shape


def _lae_backward(op: str, x, y, grad, dtype, rounding, overflow, workers) -> Result:
    """The gradients of logaddexp(x, y) or logaddexp2(x, y): for each array operand, its exact gradient summed over its
    broadcast copies, rounded once (``logaddexp_backward_reference``), with the default model's bounds on the copies
    (``_factor_term``) and their sum (``divide``'s ``_gradient``)."""
    x, y, A, B, G, fmt, shape = _lae_operands(op, x, y, grad)
    base = 2 if op == "logaddexp2" else 0
    gradients = {}
    for which, (name, source) in enumerate((("grad_x", x), ("grad_y", y))):
        if _no_gradient(source):
            continue

        def term(g: Operand, a: Operand, b: Operand, workers, last: dict, first: bool = which == 0) -> Result:
            return _factor_term(op, g, a if first else b, b if first else a, fmt, workers=workers, **last)

        gradients[name] = _gradient(f"{op}.backward", base + which, G, A, B, operand(source).array, shape, fmt, dtype, rounding, overflow, workers, term,
                                    functools.partial(_lae_reference, f"{op}.backward {name}"))
    return combined(f"{op}.backward", gradients)


def _lae_reference(label: str, *arguments) -> tuple:
    """``logaddexp_backward_reference`` on a block of elements, or ``ReferenceUnavailableError`` where an element's sum
    over its copies stays on both sides of a rounding boundary up to the precision cap."""
    try:
        return _native.logaddexp_backward_reference(*arguments)
    except ArithmeticError as e:
        if type(e) is not ArithmeticError:
            raise
        raise ReferenceUnavailableError(f"{label}: an element's sum over its copies could not be rounded with certainty within {MAX_PRECISION} bits") from None


def _kernel_operand(O: Operand, fmt: Format) -> Operand:
    """The values a kernel computes on: an integer or bool operand converted to ``fmt``, as PyTorch's promotion converts
    it; as given otherwise."""
    return Operand(asarray(O.array, fmt)) if O.array.dtype.kind in ("int", "bool") else O


def _same_infinity(A: Operand, B: Operand) -> bytes:
    """Per element 1 where both operands' stored values are the same infinity."""
    from .activation import _negated_array, _sign_mask

    if A.array.dtype.kind != "float" or B.array.dtype.kind != "float":
        return bytes(A.array.size)

    def above(a: Array) -> int:
        return int.from_bytes(_sign_mask(a, float(a.dtype.max_finite.to_fraction())), "little")

    plus = above(A.array) & above(B.array)
    minus = above(_negated_array(A.array)) & above(_negated_array(B.array))
    return (plus | minus).to_bytes(A.array.size, "little")


def _lae_formula(op: str, A: Operand, B: Operand, wide: Format, last: dict, center: Array, ulps):
    """PyTorch's logaddexp (``BinaryOpsKernel.cpp``, ``LogAddExpKernel.cu``) in D_C: a where a is an infinity equal to b;
    else s = fl(a - b) and fl(max(a, b) + log1p(exp(-|s|))), or for logaddexp2 <log1p(exp2(-|s|)) c(1 / ln 2) +
    max(a, b)>, the last step fused or rounded first; each library function within c ulps in D_C's range, and past an
    infinite s by IEEE rules (exp(-inf) = 0, log1p(0) = 0: the sum is max(a, b) + 0)."""
    from .activation import _at_ends, _filled, _fma, _Form, _holding, _magnitude, _overflowed, _picked, _ranged, _stitch
    from .minmax import maximum

    workers = last["workers"]
    base2 = op == "logaddexp2"
    inverse = float(asarray([1.4426950408889634], wide).tolist()[0])  # c(1 / ln 2): 1 / ln 2 rounded to D_C (the double is its nearest)

    def library(name: str, X):
        return _function_forward(name, X, wide, Rounding.NEAREST_EVEN, None, workers, None, None, ulps)

    def level(operands, center, shape) -> tuple:
        A, B = operands
        M = maximum(A, B, dtype=wide, workers=workers)

        def chain(s) -> list:
            # each step on its inputs' ranges (``_ranged``, ``_at_ends``): s held by its range, -|s| mapped exactly
            E = _ranged(_magnitude(_holding(s), negate=True), lambda t: library("exp2" if base2 else "exp", t))
            L = _ranged(E, lambda t: library("log1p", t))
            if not base2:
                return [_at_ends((M, L), lambda m, l: add(m, l, **last))]
            size = math.prod(shape)
            c = _filled(inverse, wide, shape)
            fused = _at_ends((L, M), lambda l, m: _fma(l, c, m, size, shape, wide, workers), rising=True)
            return [_at_ends((fused,), lambda v: multiply(v, 1.0, **last))]

        return chain, (lambda infinities, signs: [add(M, 0.0, **last)])

    form = _overflowed(subtract(A, B, dtype=wide, workers=workers), center, level, (A, B))[0]
    same = _same_infinity(A, B)
    if not same.count(1):
        return form
    # a where a is an infinity equal to b
    kept = multiply(A, 1.0, **last)

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        arguments = (compute, ulps, flush, standard, workers)
        a = kept._bounds_of(*arguments)
        return _stitch(same, a, form._bounds_of(*arguments), a)

    def normal(compute, flush, workers=None) -> Array:
        return _picked(same, form.normal(compute, flush_to_zero=flush, workers=workers), kept.normal(compute, flush_to_zero=flush, workers=workers))

    return _Form(bounds, normal)


def _lae_copy_formula(op: str, G: Operand, S: Operand, O: Operand, fmt: Format, last: dict, center: Array, ulps):
    """PyTorch's backward as written (``derivatives.yaml``) on copies: fl(g / fl(1 + exp(fl(o - s)))), or
    fl(g / fl(1 + pow(2, fl(o - s)))) for logaddexp2, each tensor operation an operation of this library with its output
    in the tensor's format ``fmt`` (in the 16-bit formats computed in float32, as each kernel is) and the library
    function within c ulps; past an infinite difference or power by IEEE rules (exp(+inf) = +inf, exp(-inf) = 0, and
    g / inf a zero of g's sign)."""
    from .activation import _library_past
    from .power import _float_result

    workers = last["workers"]

    def library(t):
        if op == "logaddexp2":
            T = operand(t)
            two = Operand(asarray([2.0] * T.array.size, fmt).reshape(T.array.shape))
            return _float_result("pow", two, T, fmt, None, fmt, Rounding.NEAREST_EVEN, None, workers, None, False, ulps)
        return _function_forward("exp", t, fmt, Rounding.NEAREST_EVEN, None, workers, None, None, ulps)

    def then(operands, E, shape) -> list:
        (G,) = operands
        return [_quotient("divide", G, add(E, 1.0, dtype=fmt, workers=workers), **last)]

    return _library_past(subtract(O, S, dtype=fmt, workers=workers), library, math.inf, 0.0, then, center, (G,))[0]


def _lae_formula_backward(op: str, x, y, grad, dtype, rounding, overflow, workers, ulps) -> Result:
    """logaddexp's or logaddexp2's gradients by PyTorch's formula on each copy, summed over the copies of a broadcast
    operand (``sum``), measured from the gradients' own reference and not joined with it."""
    from . import _image
    from .activation import _Held, _measured

    reference = _lae_backward(op, x, y, grad, dtype, rounding, overflow, workers)
    x, y, A, B, G, fmt, shape = _lae_operands(op, x, y, grad)
    gradients = {}
    for name, source, S, O in (("grad_x", x, A, B), ("grad_y", y, B, A)):
        if _no_gradient(source):
            continue
        target = operand(source).array
        out = output_format(dtype, target.dtype)
        gather, width = broadcast_copies(shape, target.shape)
        elementwise = width == 1 and len(target.shape) == len(shape)
        copies = target.shape if elementwise else target.shape + (width,)
        Gc, Sc, Oc = (_kernel_operand(V, fmt).take(gather, copies) for V in (G, S, O))
        last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers) if elementwise else dict(workers=workers)
        center = reference[name]._single() if elementwise else _reference(f"{op}.backward", _FACTORS[op], Gc, Sc, Oc, fmt, Rounding.NEAREST_EVEN, None,
                                                                         workers)[0]
        form = _lae_copy_formula(op, Gc, Sc, Oc, fmt, last, center, ulps)
        if not elementwise:
            def held(compute, ulps, flush, standard, workers=None, form=form, center=center) -> Bounds:
                return _widest(center, [form._bounds_of(compute, ulps, flush, standard, workers)], workers)

            def held_normal(compute, flush, workers=None, form=form) -> Array:
                return form.normal(compute, flush_to_zero=flush, workers=workers)

            copies = _Held(center, held, held_normal, earlier=True)
            form = _sum(copies, axis=-1, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
            # beside a gradient of a narrower format, the copies also summed in it (``_image.narrow_joined``)
            f = _image.narrower(G.array.dtype, out, target.shape, shape)
            if f is not None:
                form = _image.narrow_joined(form, _sum(copies, axis=-1, dtype=f, workers=workers), out)
        gradients[name] = _measured(reference[name], [form], workers)
    return combined(f"{op}.backward", gradients)


class LogAddExpAlgorithm(BinaryAlgorithm):
    """The named algorithm ``formula`` of logaddexp or logaddexp2: PyTorch's forward and gradient formulas as written, each
    step an operation of this library and each library function within c units in the last place of its exact value, c
    the query's ``ulps`` (or the algorithm's). The reference is the operation's own; the bounds are the method's,
    measured from it and not widened to it. Its queries take the inputs as ``x, y``; the backward's give both gradients
    (``Outputs`` of ``grad_x`` and ``grad_y``, as ``logaddexp.backward`` does). No ``run()``. With ``held=`` the
    factories return this method on a held scalar operand (``HeldPairAlgorithm``)."""

    def __init__(self, op: str, ulps) -> None:
        self.op = op
        self.ulps = check_ulps(ulps)
        self.name = f"{op}_formula"
        self.description = f"{op} by PyTorch's formulas"

    def _forward(self, pair, dtype, rounding, overflow, workers) -> Result:
        from .activation import _measured

        x, y = _sources(*pair)
        reference = _forward(self.op, x, y, dtype, rounding, overflow, workers, None)
        A, B, fmt, shape, held = _pair(self.op, x, y)
        wide = default_compute(fmt)
        A, B = _kernel_operand(A, fmt), _kernel_operand(B, fmt)
        center = reference._single()
        last = dict(dtype=center.dtype, rounding=rounding, overflow=overflow, workers=workers)
        return _measured(reference, [_lae_formula(self.op, A, B, wide, last, center, self.ulps)], workers)

    def _backward(self, pair, grad, dtype, rounding, overflow, workers) -> Result:
        return _lae_formula_backward(self.op, *pair, grad, dtype, rounding, overflow, workers, self.ulps)


def _lae_algorithm(op: str, formula: bool, held, ulps):
    if not formula and held is None:
        raise ValueError(f"{op}_algorithm takes formula, held, or both")
    if not formula and ulps is not None:
        raise ValueError(f"{op}_algorithm's ulps belongs to the formula method")
    method = LogAddExpAlgorithm(op, ulps) if formula else None
    if held is None:
        return method
    function = logaddexp if op == "logaddexp" else logaddexp2
    return HeldPairAlgorithm(op, f"{op}_formula_held" if formula else f"{op}_held", held, function, function.backward, method)


_LAE_HELD = """``held`` is a scalar operand first rounded to nearest even to ``held``: a Python float, or a floating-point array of
    shape () beside an array with dimensions (``HeldPairAlgorithm``); with ``formula`` too, the formula at the held
    value. PyTorch's CPU (2.15.0) beside a float16 or bfloat16 array, with a float64 or float32 operand of shape () in
    either place, is ``formula=True, held="operand"`` (cast to the array's format first; a float64 value reaches
    bfloat16 through float32 everywhere, and float16 through float32 on Linux and Windows: ``("float32", "operand")``),
    forward and gradients, with any ``compute``."""


def logaddexp_algorithm(*, formula: bool = False, held=None, ulps=None):
    """A named algorithm of ``logaddexp``: ``formula``, PyTorch's kernel ``max(x, y) + log1p(exp(-|x - y|))`` with the
    difference rounded (``x`` itself where ``x`` is an infinity equal to ``y``), exp and log1p within ``ulps`` in the
    default compute format's range, in float32 for the 16-bit formats and rounded once; its backward
    ``grad / (1 + exp(y - x))`` and ``grad / (1 + exp(x - y))``, each tensor operation rounded to the tensor's format, summed
    over a broadcast operand's copies (``LogAddExpAlgorithm``). {held} Proof: ``proofs/logaddexp.md``."""
    return _lae_algorithm("logaddexp", formula, held, ulps)


def logaddexp2_algorithm(*, formula: bool = False, held=None, ulps=None):
    """A named algorithm of ``logaddexp2``: ``formula``, PyTorch's kernel ``log1p(exp2(-|x - y|)) * c(1 / ln 2) + max(x, y)``
    with the difference rounded and the last step fused into one multiply-add or rounded first (GCC's NEON code, nvcc,
    and Metal fuse it; clang on the Mac and MSVC do not), exp2 and log1p within ``ulps``, in float32 for the 16-bit
    formats and rounded once; its backward ``grad / (1 + pow(2, y - x))``, each tensor operation rounded to the tensor's
    format, summed over a broadcast operand's copies (``LogAddExpAlgorithm``). {held} Proof: ``proofs/logaddexp2.md``."""
    return _lae_algorithm("logaddexp2", formula, held, ulps)


_filled(logaddexp_algorithm, held=_LAE_HELD)
_filled(logaddexp2_algorithm, held=_LAE_HELD)


@ieee
def _logaddexp_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                        workers: int | None = None) -> Result:
    """The gradients of ``logaddexp(x, y)`` for the output gradient ``grad``: ``grad_x = grad sigmoid(x - y)`` and
    ``grad_y = grad sigmoid(y - x)``, each summed over the copies broadcasting made of its operand, in that operand's
    shape: every element the exact sum rounded once (a sum's exact zero +0, -0 rounding toward -inf; one term's zero
    takes grad's sign). The factor is enclosed at the exact difference, 1/2 at ``x = y``; a sum is decided by one
    enclosure, else exactly as R + sum C sigmoid(-|k|) over the distinct differences k (sigmoid(k) + sigmoid(-k) = 1),
    R where every C is 0. ``tolerance()`` bounds the default model: ``fl(grad D)``, D the factor as one library value
    within ``ulps`` (default 1.0001) of its exact value with no exponent limit, the product rounded in the compute format,
    joined with the reference, then the sum over the copies. Special values are PyTorch's formula
    ``grad / (1 + exp(y - x))`` by IEEE rules on exact values: ``grad`` where ``y - x`` is -inf, a zero of grad's sign where
    it is +inf (NaN for an infinite ``grad``), NaN at equal infinities. PyTorch's backward rounds the difference first,
    several ulps off at large ``|x - y|``: ``logaddexp_algorithm(formula=True)``. A scalar operand gets no gradient, and
    integer operands have none. Proof: ``proofs/logaddexp.md``."""
    return _lae_backward("logaddexp", x, y, grad, dtype, rounding, overflow, workers)


@ieee
def logaddexp(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
              workers: int | None = None) -> Result:
    """``log(e**x + e**y)``, elementwise: the exact value rounded once.

    The value is ``max(x, y) + log1p(e**-|x - y|)``, enclosed at the exact difference and refined until the rounding is
    certain (``ReferenceUnavailableError`` if a precision cap is reached first): it is irrational at every finite pair
    (Lindemann-Weierstrass), so never a tie, and keeps its own unit next to 0, where the sum cancels. Special values are
    the function's limits: a NaN operand gives NaN; +inf gives +inf; -inf gives the other operand exactly
    (``logaddexp(-inf, -0)`` is -0, and PyTorch's +0 there is accepted as a tie of zeros). {_TWO_OPERANDS}

    ``tolerance()`` bounds one library value of the pair within ``ulps`` (default 1.0001) units in the last place of the
    exact value in the compute format with no exponent limit, then rounded to the output: the exact worst case, with
    the infinity's flag where a value may pass the compute format's largest. PyTorch's sequence
    ``max(x, y) + log1p(exp(-|x - y|))`` cancels next to a zero result (41,617 ulps on the pairs measured) and rounds the
    difference first: ``logaddexp_algorithm(formula=True)``. The operands may also be earlier results, as ``Result``
    describes. Proof: ``proofs/logaddexp.md``.
    """
    sources = (x, y)

    def backward(grad, **options):
        return _logaddexp_backward(*sources, grad, **options)

    return _forward("logaddexp", x, y, dtype, rounding, overflow, workers, backward)


_filled(logaddexp, _TWO_OPERANDS=_TWO_OPERANDS)
logaddexp.backward = _logaddexp_backward


@ieee
def _logaddexp2_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                         workers: int | None = None) -> Result:
    """The gradients of ``logaddexp2(x, y)`` for the output gradient ``grad``: ``grad_x = grad / (1 + 2**(y - x))`` and
    ``grad_y = grad / (1 + 2**(x - y))``, each summed over the copies broadcasting made of its operand, as
    ``logaddexp.backward`` describes: the factor rational (a quotient of integers, rounded exactly) at an integer
    difference below 2**21, else irrational. A sum of terms at several non-integer differences may itself be rational
    (``1 / (1 + 2**(1/2)) - 3.5 / (1 + 2**(3/2)) = -1/2``); where such a sum is a rounding boundary the reference raises
    ``ReferenceUnavailableError``. ``tolerance()`` bounds the default model as ``logaddexp.backward``'s; PyTorch's
    ``grad / (1 + pow(2, y - x))`` rounds the difference first: ``logaddexp2_algorithm(formula=True)``. Proof:
    ``proofs/logaddexp2.md``."""
    return _lae_backward("logaddexp2", x, y, grad, dtype, rounding, overflow, workers)


@ieee
def logaddexp2(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               workers: int | None = None) -> Result:
    """``log2(2**x + 2**y)``, elementwise: the exact value rounded once.

    The value is ``max(x, y) + log1p(2**-|x - y|) / ln 2`` with the true ln 2, enclosed at the exact difference: exactly
    ``x + 1`` at ``x = y``, ties included, and irrational at every other finite pair (the powers ``2**(j / n)`` are
    linearly independent over the rationals), refined until the rounding is certain. Special values are
    ``logaddexp``'s. {_TWO_OPERANDS}

    ``tolerance()`` bounds one library value of the pair within ``ulps`` (default 1.0001) of the exact value, as
    ``logaddexp``'s. PyTorch's sequence cancels next to a zero result (514,470 ulps on the pairs measured), rounds the
    difference first, and fuses its last step on some builds: ``logaddexp2_algorithm(formula=True)``. Proof:
    ``proofs/logaddexp2.md``.
    """
    sources = (x, y)

    def backward(grad, **options):
        return _logaddexp2_backward(*sources, grad, **options)

    return _forward("logaddexp2", x, y, dtype, rounding, overflow, workers, backward)


_filled(logaddexp2, _TWO_OPERANDS=_TWO_OPERANDS)
logaddexp2.backward = _logaddexp2_backward

__all__ = ["atan2", "atan2_algorithm", "hypot", "hypot_algorithm", "xlogy", "xlog1py", "xlogy_algorithm", "xlog1py_algorithm", "XlogyAlgorithm",
           "logaddexp", "logaddexp2", "logaddexp_algorithm", "logaddexp2_algorithm", "LogAddExpAlgorithm"]
