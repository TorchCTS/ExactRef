"""The piecewise activations (category ``nn.activation``): ``relu``, ``hardtanh`` (and ``relu6``, its bounds 0 and 6),
``threshold``, ``hardshrink``, ``softshrink``, ``leaky_relu``, and ``prelu``, with their gradients. Proof:
``proofs/piecewise.md``.

Each is x on part of the line and another simple value on the rest. ``relu``, ``hardtanh``, ``threshold``, and
``hardshrink`` select (``csrc/image.c``'s codes through ``ops/_image.py``): the reference is x, a scalar parameter, or 0,
with nothing rounded. ``softshrink``, ``leaky_relu``, and ``prelu`` are one exact value rounded once outside the part
where they return x or 0: ``subtract`` and ``add`` by lambda, and ``multiply`` by the slope or the weight. Each piece is
that operation's result; the conditions select them (``where``), so an earlier result's box takes the hull of the
pieces it meets, each piece taken on the part of the box it covers.

A parameter that only selects (``hardtanh``'s bounds, ``threshold``'s threshold, ``hardshrink``'s lambda) has its
reading in the tensor's format in the default bounds and another reading by ``held`` (``foundations.md``, A scalar
parameter, (a)). One that enters the value (``softshrink``'s lambda, ``leaky_relu``'s slope) is exact in the default,
and a kernel that rounds it first is the named algorithm ``add_held_scalar`` or ``multiply_held_scalar``, passed as
``algorithm`` (A scalar parameter, (b)).
"""

from __future__ import annotations

import math
from array import array as _pyarray
from fractions import Fraction
from itertools import compress

from .._array import Array
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..exact import ExactArray
from ..formats import Format, Rounding, bool_
from ..result import Bounds, Result
from ..values import FloatValue
from . import _image as im
from ._operands import Operand, grad_operand, operand, promoted_format, scalar_operand
from ._product_core import chained, combined
from ._product_core import gradient as product_gradient
from ._rounding import encode_options, output_format
from .activation import _method_result
from .any_of import _widest
from .elementwise import AddHeldScalar, MultiplyHeldScalar, _copies_summed, _held_value, add, held_format, multiply, subtract

_SELECTION = "exact"
for _key in ("relu", "hardtanh", "threshold", "hardshrink"):
    register(OpSpec(_key, boundaries={}, guarantee=_SELECTION))
    register(OpSpec(f"{_key}.backward", boundaries={}, guarantee=_SELECTION, limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("softshrink", boundaries={"difference": Uses("subtract", "x - lambda where x > lambda"),
                                          "sum": Uses("add", "x + lambda where x < -lambda")},
                guarantee="correctly_rounded", limitations=("integer inputs are not supported",)))
register(OpSpec("softshrink.backward", boundaries={}, guarantee=_SELECTION, limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("leaky_relu", boundaries={"product": Uses("multiply", "slope * x where x <= 0")}, guarantee="correctly_rounded",
                limitations=("integer inputs are not supported",)))
register(OpSpec("leaky_relu.backward", boundaries={"grad_x": Uses("multiply", "grad * slope where x <= 0")}, guarantee="correctly_rounded",
                limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("prelu", boundaries={"product": Uses("multiply", "weight * x where x <= 0")}, guarantee="correctly_rounded",
                limitations=("integer inputs are not supported",)))
register(OpSpec("prelu.backward",
                boundaries={"grad_x": Uses("multiply", "weight * grad where x <= 0"),
                            "grad_weight": {"product": Uses("multiply", "x * grad where x <= 0, else +0"),
                                            "copies": Uses("sum", "the products summed over the weight's broadcast copies")}},
                guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))

# ---- Inputs and scalar parameters


def _input(op: str, x) -> Operand:
    """``x`` (an array or an earlier result) as a floating-point operand: an integer one raises TypeError."""
    return im.inputs(op, [x], integers="refuse")[0][0]


def _order(v) -> Fraction | float:
    """A real scalar's place on the extended real line (no NaN)."""
    if isinstance(v, int):
        return v
    return v.to_fraction() if v.is_finite else -math.inf if v.negative else math.inf


def _exact(v, fmt: Format) -> Operand:
    """An exact scalar (an int or ``FloatValue``) as an operand beside a tensor of ``fmt``, with no gap: a format holds it."""
    return scalar_operand([v], "float", (), fmt)


def _negated(v):
    return -v if isinstance(v, int) else FloatValue(v.kind, not v.negative, v.significand, v.exponent)


def _checked(dtype, fmt: Format, rounding: Rounding, overflow) -> Format:
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)
    return out


# ---- The selections: relu, hardtanh, threshold, hardshrink


def _selection_backward(op: str, code: int, operands: list, grad, dtype, rounding: Rounding, overflow, workers) -> Result:
    """The gradient of x for a selection code: a mask times ``grad`` (``foundations.md``, Gradients of exact-value
    operations), in x's shape and format (``dtype`` if given)."""
    X = operands[0]
    fmt, shape = X.array.dtype, X.array.shape
    G = grad_operand(op, grad, shape, fmt, operands=(X,))
    out = _checked(dtype, fmt, rounding, overflow)
    g = im.gradient(f"{op}.backward", code, 0, operands, G, shape, shape, base=fmt, out=out, rounding=rounding, overflow=overflow, workers=workers)
    return combined(f"{op}.backward", {"grad_x": g})


@ieee
def relu(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """``max(x, 0)`` elementwise: x where x > 0, else 0, with nothing rounded.

    ``x`` is a floating-point or integer array or an earlier result; the output has its format (``dtype`` converts it,
    each element rounded once). ``relu(-0.0)`` is +0, IEEE 754-2019's maximum, and the bounds hold both zeros there;
    a NaN gives NaN. With exact inputs the tolerance is 0. An earlier result's box gives the images of its two ends.
    With ``flush_to_zero`` a value below the read threshold may be read as a zero, and the stored negative value may be
    returned (``foundations.md``, Flush to zero, (c)). ``relu.backward(x, grad)`` gives ``grad`` where x > 0 and +0
    elsewhere: at x = 0 the reference is 0 and the bounds hold 0 and ``grad``, and at a NaN x the reference is
    ``grad`` and the bounds hold both too, as PyTorch's devices disagree there (Decisions 3 and 8). Proof:
    ``proofs/piecewise.md``.
    """
    (X,), fmt, out, shape = im.inputs("relu", [x], dtype=dtype, rounding=rounding, overflow=overflow)

    def backward(grad, **options):
        return _relu_backward(X, grad, **options)

    return im.apply("relu", im.RELU, [X], out, shape, base=fmt, rounding=rounding, overflow=overflow, workers=workers, backward=backward)


@ieee
def _relu_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """The gradient of ``relu(x)`` for the output gradient ``grad`` (``relu`` describes it); ``grad`` has x's shape."""
    return _selection_backward("relu", im.RELU, im.inputs("relu", [x])[0], grad, dtype, rounding, overflow, workers)


relu.backward = _relu_backward


def _hardtanh_operands(x, min_val, max_val, held) -> list:
    values = [im.real_scalar("hardtanh", min_val, "min_val"), im.real_scalar("hardtanh", max_val, "max_val")]
    if not any(isinstance(v, FloatValue) and v.is_nan for v in values) and _order(values[0]) > _order(values[1]):
        raise ValueError(f"hardtanh: min_val {min_val!r} is above max_val {max_val!r}")
    # the bounds by their values, as PyTorch reads them as Scalars (an array of shape () too, not wrapped): beside an
    # integer tensor integers of its format, ValueError otherwise, not saturated
    return im.inputs("hardtanh", [x, *values], held=held, integral=True)[0]


@ieee
def hardtanh(x, min_val=-1.0, max_val=1.0, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
             overflow: str | None = None, workers: int | None = None) -> Result:
    """``min(max(x, min_val), max_val)`` elementwise (``clip`` with scalar bounds), with nothing rounded; ``relu6`` is
    its bounds 0 and 6.

    ``x`` is a floating-point or integer array or an earlier result. The bounds are real numbers with ``min_val <=
    max_val`` (ValueError otherwise); a NaN bound gives NaN everywhere, as ``clip`` does. Beside an integer tensor
    they must be integers the format holds (ValueError otherwise; PyTorch truncates them). A bound only selects: the
    reference uses it as given, and the bounds also hold the operation with its reading in the tensor's format, or
    through ``held`` (a format or a sequence of formats, ``held=("float32", "bfloat16")`` for a kernel that converts it
    through float32); where the result is a bound, it is ``convert_float_format`` of the number, with that
    operation's bounds. With exact inputs and bounds the format holds the tolerance is 0. An earlier result's box gives
    the images of its two ends. ``hardtanh.backward(x, grad, min_val, max_val)`` gives ``grad`` strictly between the
    bounds and +0 elsewhere: at a bound and at a NaN x the reference is 0 and the bounds hold 0 and ``grad`` (Decisions
    3 and 8). Proof: ``proofs/piecewise.md``.
    """
    operands = _hardtanh_operands(x, min_val, max_val, held)
    X = operands[0]
    fmt = X.array.dtype
    out = _checked(dtype, fmt, rounding, overflow)

    def backward(grad, **options):
        return _hardtanh_backward(X, grad, min_val, max_val, held=held, **options)

    return im.apply("hardtanh", im.CLIP, operands, out, X.array.shape, base=fmt, rounding=rounding, overflow=overflow, workers=workers,
                    backward=backward)


@ieee
def _hardtanh_backward(x, grad, min_val=-1.0, max_val=1.0, *, held=None, dtype: Format | str | None = None,
                       rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """The gradient of ``hardtanh(x, min_val, max_val)`` for the output gradient ``grad`` (``hardtanh`` describes it)."""
    return _selection_backward("hardtanh", im.CLIP, _hardtanh_operands(x, min_val, max_val, held), grad, dtype, rounding, overflow, workers)


hardtanh.backward = _hardtanh_backward


@ieee
def relu6(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """``hardtanh(x, 0, 6)``: ``min(max(x, 0), 6)`` elementwise, under ``hardtanh``'s name (``hardtanh`` describes it).
    ``relu6.backward(x, grad)`` is ``hardtanh.backward(x, grad, 0, 6)``."""
    return hardtanh(x, 0, 6, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)


@ieee
def _relu6_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """The gradient of ``relu6(x)``: ``hardtanh.backward(x, grad, 0, 6)``."""
    return _hardtanh_backward(x, grad, 0, 6, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)


relu6.backward = _relu6_backward


def _threshold_operands(x, threshold, value, held) -> list:
    values = [im.real_scalar("threshold", threshold, "threshold", nan=False), im.real_scalar("threshold", value, "value")]
    # by their values, as PyTorch reads them as Scalars (an array of shape () too, not wrapped): the threshold selects,
    # the value is only the result; beside an integer tensor both are integers of its format, ValueError otherwise
    return im.inputs("threshold", [x, *values], held=held, scalars=(None, "selecting", "fill"), integral=True)[0]


@ieee
def threshold(x, threshold, value, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
              overflow: str | None = None, workers: int | None = None) -> Result:
    """x where x > ``threshold``, else ``value``, elementwise, with nothing rounded.

    ``x`` is a floating-point or integer array or an earlier result; a NaN x gives NaN. ``threshold`` is a real
    number (a NaN raises ValueError) and ``value`` any real number; beside an integer tensor both must be integers the
    format holds (ValueError otherwise). The threshold only selects: the reference compares with it as given, and the
    bounds also hold the comparison with its reading in the tensor's format, or through ``held`` (a format or a sequence
    of formats), so an x between the two may give either: at x = float32(0.1), which is above 0.1, ``threshold(x, 0.1,
    v)`` is x by the reference and v in every kernel, and the bounds hold both. Where the result is ``value`` it is
    ``convert_float_format`` of the number, with that operation's bounds. With ``flush_to_zero`` a threshold whose
    reading is below the read threshold also reads as a zero. An earlier result's box gives the hull of the images of
    its pieces. MPS's ``threshold`` of a NaN x returns ``value``, which is not covered. ``threshold.backward(x, grad,
    threshold, value)`` gives ``grad`` where x > ``threshold`` and +0 elsewhere: at the threshold the reference is 0,
    and at a NaN x ``grad``, and the bounds hold 0 and ``grad`` at both (Decisions 3 and 8). Proof:
    ``proofs/piecewise.md``.
    """
    operands = _threshold_operands(x, threshold, value, held)
    X = operands[0]
    fmt = X.array.dtype
    out = _checked(dtype, fmt, rounding, overflow)

    def backward(grad, **options):
        return _threshold_backward(X, grad, threshold, value, held=held, **options)

    return im.apply("threshold", im.THRESHOLD, operands, out, X.array.shape, base=fmt, rounding=rounding, overflow=overflow, workers=workers,
                    backward=backward)


@ieee
def _threshold_backward(x, grad, threshold, value, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                        overflow: str | None = None, workers: int | None = None) -> Result:
    """The gradient of ``threshold(x, threshold, value)`` for the output gradient ``grad`` (``threshold`` describes it)."""
    return _selection_backward("threshold", im.THRESHOLD, _threshold_operands(x, threshold, value, held), grad, dtype, rounding, overflow, workers)


threshold.backward = _threshold_backward


def _hardshrink_operands(x, lambd, held) -> list:
    im.real_scalar("hardshrink", lambd, "lambd", nan=False)
    return im.inputs("hardshrink", [x, lambd], held=held, scalars="selecting", integers="refuse")[0]


@ieee
def hardshrink(x, lambd=0.5, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, workers: int | None = None) -> Result:
    """0 where ``-lambd <= x <= lambd``, else x, elementwise, with nothing rounded; inside the band the result is +0.

    ``x`` is a floating-point array or an earlier result (an integer one raises TypeError); a NaN x gives NaN.
    ``lambd`` is a real number (a NaN raises ValueError); a negative one leaves an empty band, so the result is x. It
    only selects: the reference compares with it as given, and the bounds also hold the comparison with its reading in
    the tensor's format, or through ``held`` (a format or a sequence of formats), so an x whose magnitude lies between
    the two may give 0 or x. An earlier result's box gives the hull of the images of its pieces.
    ``hardshrink.backward(x, grad, lambd)`` gives ``grad`` outside the band and +0 in it: at +-lambd and at a NaN x the
    reference is 0 and the bounds hold 0 and ``grad`` (Decisions 3 and 8). Proof: ``proofs/piecewise.md``.
    """
    operands = _hardshrink_operands(x, lambd, held)
    X = operands[0]
    fmt = X.array.dtype
    out = _checked(dtype, fmt, rounding, overflow)

    def backward(grad, **options):
        return _hardshrink_backward(X, grad, lambd, held=held, **options)

    return im.apply("hardshrink", im.HARDSHRINK, operands, out, X.array.shape, base=fmt, rounding=rounding, overflow=overflow, workers=workers,
                    backward=backward)


@ieee
def _hardshrink_backward(x, grad, lambd=0.5, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                         overflow: str | None = None, workers: int | None = None) -> Result:
    """The gradient of ``hardshrink(x, lambd)`` for the output gradient ``grad`` (``hardshrink`` describes it)."""
    return _selection_backward("hardshrink", im.HARDSHRINK, _hardshrink_operands(x, lambd, held), grad, dtype, rounding, overflow, workers)


hardshrink.backward = _hardshrink_backward


# ---- The rounded pieces: where conditions select results


def _condition(op: str, code: int, X: Operand, s, workers) -> Operand:
    """The bool ``code`` (``GT`` or ``LT``) of x against the exact scalar s, as an operand."""
    fmt = X.array.dtype
    return operand(im.apply(op, code, [X, _exact(s, fmt)], bool_, X.array.shape, base=fmt, workers=workers))


def _clipped(op: str, X: Operand, lo, hi, workers) -> Operand:
    """An earlier result's values limited to [lo, hi] (exact values of its format, None for no bound), so that a piece
    reads only the part of the box it covers; an exact x as it is (its piece is chosen only where it applies)."""
    if not X.uncertain:
        return X
    fmt = X.array.dtype
    bounds = [None if b is None else Operand(Array.from_values(fmt, (), [b])) for b in (lo, hi)]
    return operand(im.apply(op, im.CLIP, [X, *bounds], fmt, X.array.shape, base=fmt, workers=workers))


def _selected(op: str, conditions: list, pieces: list, out: Format, shape: tuple, rounding: Rounding, overflow, workers) -> Operand:
    """``where(c1, p1, where(c2, p2, ... p_last))``: the first piece whose condition holds, else the last."""
    found = operand(pieces[-1])
    for C, P in zip(reversed(conditions), reversed(pieces[:-1])):
        found = operand(im.apply(op, im.WHERE, [C, operand(P), found], out, shape, base=out, rounding=rounding, overflow=overflow, workers=workers))
    return found


def _picks(conditions: list, n: int) -> _pyarray:
    """Per element the position of its value among the pieces laid end to end: piece k's element i is at k n + i, the
    first piece whose condition holds, else the last (one more than the conditions)."""
    positions = _pyarray("q", range(len(conditions) * n, (len(conditions) + 1) * n))
    for k in reversed(range(len(conditions))):
        held = bytes(conditions[k].array.buffer)
        for i in compress(range(n), held):
            positions[i] = k * n + i
    return positions


def _composed(op: str, conditions: list, selection: Operand, exact_pieces: list, backward, guarantee: str = "correctly_rounded",
              method=None) -> Result:
    """The result of a selection among rounded pieces: its ``rounded`` the selection's, its exact entries the chosen
    pieces' (made when first read), its bounds and normal answer the selection's; with ``method`` (``(bounds, normal)``
    callbacks) the named algorithm's instead, measured from that ``rounded``."""
    rounded = selection.array
    shape, n = rounded.shape, rounded.size

    def exact():
        return ExactArray.joined([_exact_of(P) for P in exact_pieces], _picks(conditions, n), shape)

    if method is None:
        def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
            return {"output": selection.bounds(compute, ulps, flush, standard, workers)}

        def normal(compute, flush, workers=None) -> dict[str, Array]:
            return {"output": selection.normal(compute, flush, workers)}
    else:
        bounds, method_normal = method

        def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
            return {"output": _widest(rounded, [bounds(compute, ulps, flush, standard, workers)], workers, hold=False)}

        def normal(compute, flush, workers=None) -> dict[str, Array]:
            return {"output": method_normal(compute, flush, workers)}

    return Result(op, guarantee, {"output": rounded}, {"output": exact}, tolerance, backward, normal)


def _exact_of(piece) -> ExactArray:
    """A piece's exact entries: a result's, or an operand's stored values (an x or a ``grad`` chosen as it is)."""
    if isinstance(piece, Result):
        return piece._exact_of(next(iter(piece._rounded)))
    X = piece
    return im.apply("copy", im.IDENTITY, [Operand(X.array)], X.array.dtype, X.array.shape, base=X.array.dtype).exact


def _check_algorithm(op: str, algorithm, kind: type, name: str) -> None:
    if algorithm is not None and not isinstance(algorithm, kind):
        raise TypeError(f"{op} takes {name}(...) as its algorithm, got {algorithm!r}")


def _held_parts(algorithm, fmt: Format, compute) -> list:
    """The formats a held-scalar algorithm rounds a scalar to in turn, for a tensor of ``fmt`` and the query's
    ``compute``."""
    from ..formats import _part_format

    return [_part_format(held_format(algorithm.name, step, fmt, compute)) for step in algorithm._steps]


# ---- softshrink


def _above(v, fmt: Format):
    """The least value of ``fmt`` above the exact v >= 0 (an int or ``FloatValue``), +inf past its largest value."""
    f = fmt
    bits = f.encode(v if isinstance(v, FloatValue) else FloatValue("finite", False, v, 0), rounding=Rounding.TOWARD_POSITIVE, overflow="ieee")
    found = f.decode(bits)
    if found.is_finite and found.to_fraction() == _order(v):
        if found.to_fraction() == f.max_finite.to_fraction():
            return FloatValue.infinity()
        found = f.decode(bits + 1)
    return FloatValue.infinity() if not found.is_finite else found


def _lambda(op: str, lambd):
    v = im.real_scalar(op, lambd, "lambd", nan=False)
    if _order(v) < 0:
        raise ValueError(f"softshrink: lambd must be at least 0, got {lambd!r}")
    return v


def _softshrink_pieces(X: Operand, lam, sub, add_, out: Format, rounding: Rounding, overflow, workers) -> tuple:
    """softshrink at the lambda ``lam`` (exact): its conditions x > lam and x < -lam, and its pieces ``sub(Xp)``,
    ``add_(Xm)`` (the box's parts above lam and below -lam), and the band's +0 (NaN at a NaN x)."""
    fmt, shape = X.array.dtype, X.array.shape
    infinite = isinstance(lam, FloatValue) and not lam.is_finite
    edge = FloatValue.infinity() if infinite else _above(lam, fmt)
    conditions = [_condition("softshrink", im.GT, X, lam, workers), _condition("softshrink", im.LT, X, _negated(lam), workers)]
    Xp, Xm = _clipped("softshrink", X, edge, None, workers), _clipped("softshrink", X, None, _negated(edge), workers)
    # the band's +0 (NaN at a NaN x): hardshrink with an infinite lambda, a selection that returns no stored operand, so
    # a flush adds no value to it
    band = im.apply("softshrink", im.HARDSHRINK, [X, _exact(FloatValue.infinity(), fmt)], out, shape, base=fmt, rounding=rounding,
                    overflow=overflow, workers=workers)
    return conditions, [sub(Xp), add_(Xm), band]


@ieee
def softshrink(x, lambd=0.5, *, algorithm=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, workers: int | None = None) -> Result:
    """x - ``lambd`` where x > ``lambd``, x + ``lambd`` where x < -``lambd``, and +0 elsewhere, elementwise.

    ``x`` is a floating-point array or an earlier result (an integer one raises TypeError); a NaN x gives NaN.
    ``lambd`` is a real number at least 0 (a negative or NaN one raises ValueError). Outside the band each element is
    ``subtract(x, lambd)`` or ``add(x, lambd)``: the exact value rounded once, with those operations' tolerance and
    normal answer, ``lambd`` taken exactly, in the comparison and in the sum. Inside it the result is +0 and the bounds
    hold both zeros. An earlier result's box takes the hull of the pieces it meets, each on its part of the box: the
    lowest output at the box's lower end to the highest at its upper end. ``algorithm=add_held_scalar(H)`` (``H`` a
    format or a sequence of formats) is a kernel that rounds ``lambd`` to H first, in the comparison and in the sum: its
    bounds are measured from this reference, so they hold the outputs that rounding moves. In float32 and float64 every
    device measured reads ``lambd`` in the tensor's format, ``add_held_scalar("operand")``; in float16 and bfloat16 the
    CPUs and CUDA read it in the format, directly or through float32 (``("float32", "operand")``).
    ``softshrink.backward(x, grad, lambd)`` gives ``grad`` outside the band and +0 in it: at +-``lambd`` and at a NaN x
    the reference is 0 and the bounds hold 0 and ``grad`` (Decisions 3 and 8); under the algorithm its kink is at the
    held lambda. Proof: ``proofs/piecewise.md``.
    """
    _check_algorithm("softshrink", algorithm, AddHeldScalar, "add_held_scalar")
    X = _input("softshrink", x)
    lam = _lambda("softshrink", lambd)
    fmt, shape = X.array.dtype, X.array.shape
    out = _checked(dtype, fmt, rounding, overflow)

    def sub(P):
        return subtract(P, lam, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    def add_(P):
        return add(P, lam, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    conditions, pieces = _softshrink_pieces(X, lam, sub, add_, out, rounding, overflow, workers)
    selection = _selected("softshrink", conditions, pieces, out, shape, rounding, overflow, workers)

    def backward(grad, **options):
        return _softshrink_backward(X, grad, lambd, algorithm=algorithm, **options)

    method = None
    if algorithm is not None:
        def held(compute, workers=None) -> Operand:
            h = _held_value(lam, _held_parts(algorithm, fmt, compute))
            if h.is_nan:
                raise ValueError(f"{algorithm.name} rounds lambd {lambd!r} to NaN")

            def held_sub(P):
                return algorithm._held(P, lam, -1, out, rounding, overflow, compute, workers)

            def held_add(P):
                return algorithm._held(P, lam, 1, out, rounding, overflow, compute, workers)

            found, parts = _softshrink_pieces(X, h, held_sub, held_add, out, rounding, overflow, workers)
            return _selected("softshrink", found, parts, out, shape, rounding, overflow, workers)

        method = (lambda compute, ulps, flush, standard, workers=None: held(compute, workers).bounds(compute, ulps, flush, standard, workers),
                  lambda compute, flush, workers=None: held(compute, workers).normal(compute, flush, workers))
    return _composed("softshrink", conditions, selection, pieces, backward, method=method)


@ieee
def _softshrink_backward(x, grad, lambd=0.5, *, algorithm=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                         overflow: str | None = None, workers: int | None = None) -> Result:
    """The gradient of ``softshrink(x, lambd)`` for the output gradient ``grad`` (``softshrink`` describes it): the
    mask of ``hardshrink``'s gradient with ``lambd`` exact, or held under ``algorithm``."""
    _check_algorithm("softshrink", algorithm, AddHeldScalar, "add_held_scalar")
    X = _input("softshrink", x)
    lam = _lambda("softshrink", lambd)
    fmt = X.array.dtype
    reference = _selection_backward("softshrink", im.HARDSHRINK, [X, _exact(lam, fmt)], grad, dtype, rounding, overflow, workers)
    if algorithm is None:
        return reference
    g = reference["grad_x"]

    def at(compute) -> Result:
        h = _held_value(lam, _held_parts(algorithm, fmt, compute))
        return _selection_backward("softshrink", im.HARDSHRINK, [X, _exact(h, fmt)], grad, dtype, rounding, overflow, workers)["grad_x"]

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        return _widest(g.rounded, [at(compute)._bounds_of(compute, ulps, flush, standard, workers)], workers, hold=False)

    def normal(compute, flush, workers=None) -> Array:
        return at(compute).normal(compute, flush_to_zero=flush, workers=workers)

    return combined("softshrink.backward", {"grad_x": _method_result(g, bounds, normal)})


softshrink.backward = _softshrink_backward


# ---- leaky_relu and prelu


def _leaky_pieces(op: str, X: Operand, product, out: Format, rounding: Rounding, overflow, workers) -> tuple:
    """x where x > 0, else ``product(Xn)`` (Xn the box's part at or below 0): the condition and the two pieces."""
    C = _condition(op, im.GT, X, 0, workers)
    if X.uncertain:
        # the box's part above 0: threshold(x, 0, 0), x where x > 0, else +0 (a selection that returns no stored operand
        # at a flushed reading, unlike clip's maximum)
        fmt = X.array.dtype
        zero = _exact(0, fmt)
        P = operand(im.apply(op, im.THRESHOLD, [X, zero, zero], fmt, X.array.shape, base=fmt, workers=workers))
    else:
        P = X
    return [C], [P, product(_clipped(op, X, None, 0, workers))]


def _weight_view(x_shape: tuple, weight):
    """prelu's weight (one element, or one per channel, dimension 1 of x) shaped to broadcast against x, as PyTorch
    reshapes it; ValueError for another size, TypeError for a weight of more than one dimension."""
    W = operand(weight)
    shape = W.array.shape
    if len(shape) > 1:
        raise TypeError(f"prelu's weight must be a scalar or 1-D, got shape {shape}")
    count = W.array.size
    channels = x_shape[1] if len(x_shape) >= 2 else 1
    if count != 1 and count != channels:
        raise ValueError(f"prelu's weight has {count} elements; it needs 1 or the {channels} channels of dimension 1 of x")
    target = (1, count) + (1,) * (len(x_shape) - 2) if len(x_shape) >= 2 else (1,) * len(x_shape)
    return weight, target


def _reshaped(source, shape: tuple):
    """An array or an earlier result in another shape."""
    if isinstance(source, Result):
        return source.reshape(shape)
    if isinstance(source, Operand):
        source = source.array
    return operand(source).array.reshape(shape)


@ieee
def leaky_relu(x, negative_slope=0.01, *, algorithm=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, workers: int | None = None) -> Result:
    """x where x > 0, else ``negative_slope * x``, elementwise.

    ``x`` is a floating-point array or an earlier result (an integer one raises TypeError). Where x <= 0 (and at a NaN
    x) each element is ``multiply(x, negative_slope)``: the exact product rounded once, with ``multiply``'s tolerance and
    normal answer, the slope taken exactly; at x = 0 that is a zero of the product's sign, so the test x > 0 decides
    only the sign of a zero. Where x > 0 it is x itself, with the tolerance 0. An earlier result's box takes x on its
    part above 0, 0 where it holds 0, and ``multiply``'s bounds on its part at or below 0.
    ``algorithm=multiply_held_scalar(H)`` (``H`` a format or a sequence of formats) is a kernel that rounds the slope to
    H first, with ``multiply``'s model at the held slope, measured from this reference: every device rounds it, to the
    tensor's format in float32 and float64, to float32 in float16 and bfloat16 on the CPUs and CUDA, and on MPS to the
    format in float16 and through float32 to it in bfloat16 (``("float32", "bfloat16")``). ``leaky_relu.backward(x,
    grad, negative_slope)`` gives ``grad`` where x > 0 and ``multiply(grad, negative_slope)`` elsewhere, at x = 0 and
    at a NaN x too, the slope held under the algorithm. Proof: ``proofs/piecewise.md``.
    """
    _check_algorithm("leaky_relu", algorithm, MultiplyHeldScalar, "multiply_held_scalar")
    X = _input("leaky_relu", x)
    s = im.real_scalar("leaky_relu", negative_slope, "negative_slope")
    fmt, shape = X.array.dtype, X.array.shape
    out = _checked(dtype, fmt, rounding, overflow)

    def product(Xn):
        return multiply(Xn, s, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    def backward(grad, **options):
        return _leaky_relu_backward(X, grad, negative_slope, algorithm=algorithm, **options)

    return _leaky("leaky_relu", X, product, algorithm, s, out, shape, rounding, overflow, workers, backward)


def _leaky(op: str, X: Operand, product, algorithm, s, out: Format, shape: tuple, rounding: Rounding, overflow, workers, backward) -> Result:
    """x (or a gradient) where the condition x > 0 holds, else ``product(Xn)``; with ``algorithm`` the held product of
    ``Xn`` and the slope s."""
    conditions, pieces = _leaky_pieces(op, X, product, out, rounding, overflow, workers)
    selection = _selected(op, conditions, pieces, out, shape, rounding, overflow, workers)
    method = None
    if algorithm is not None:
        def held(compute, workers=None) -> Operand:
            def held_product(Xn):
                return algorithm._held(Xn, s, None, out, rounding, overflow, compute, workers)

            found, parts = _leaky_pieces(op, X, held_product, out, rounding, overflow, workers)
            return _selected(op, found, parts, out, shape, rounding, overflow, workers)

        method = (lambda compute, ulps, flush, standard, workers=None: held(compute, workers).bounds(compute, ulps, flush, standard, workers),
                  lambda compute, flush, workers=None: held(compute, workers).normal(compute, flush, workers))
    return _composed(op, conditions, selection, [X, pieces[1]], backward, method=method)


def _gradient_pieces(op: str, X: Operand, G: Operand, product, out: Format, rounding: Rounding, overflow, workers) -> tuple:
    """``grad`` where x > 0, else ``product(G)``: the condition and the two pieces."""
    C = _condition(op, im.GT, X, 0, workers)
    return [C], [G, product(G)]


@ieee
def _leaky_relu_backward(x, grad, negative_slope=0.01, *, algorithm=None, dtype: Format | str | None = None,
                         rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """The gradient of ``leaky_relu(x, negative_slope)`` for the output gradient ``grad`` (``leaky_relu`` describes it);
    ``grad`` has x's shape. Where x's box holds 0 the bounds are the hull of ``grad`` and the product's bounds."""
    _check_algorithm("leaky_relu", algorithm, MultiplyHeldScalar, "multiply_held_scalar")
    X = _input("leaky_relu", x)
    s = im.real_scalar("leaky_relu", negative_slope, "negative_slope")
    fmt, shape = X.array.dtype, X.array.shape
    G = grad_operand("leaky_relu", grad, shape, fmt, operands=(X,))
    out = _checked(dtype, fmt, rounding, overflow)
    op = "leaky_relu.backward"

    def product(g):
        return multiply(g, s, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    conditions, pieces = _gradient_pieces(op, X, G, product, out, rounding, overflow, workers)
    selection = _selected(op, conditions, pieces, out, shape, rounding, overflow, workers)
    method = None
    if algorithm is not None:
        def held(compute, workers=None) -> Operand:
            def held_product(g):
                return algorithm._held(g, s, None, out, rounding, overflow, compute, workers)

            found, parts = _gradient_pieces(op, X, G, held_product, out, rounding, overflow, workers)
            return _selected(op, found, parts, out, shape, rounding, overflow, workers)

        method = (lambda compute, ulps, flush, standard, workers=None: held(compute, workers).bounds(compute, ulps, flush, standard, workers),
                  lambda compute, flush, workers=None: held(compute, workers).normal(compute, flush, workers))
    g = _composed(op, conditions, selection, [G, pieces[1]], None, method=method)
    return combined(op, {"grad_x": g})


leaky_relu.backward = _leaky_relu_backward


def _prelu_inputs(x, weight) -> tuple:
    X = _input("prelu", x)
    fmt = X.array.dtype
    if isinstance(weight, im._SCALARS):
        raise TypeError("prelu's weight is an array or an earlier result of x's format, not a Python number")
    W = _input("prelu", weight)
    if W.array.dtype != fmt:
        raise TypeError(f"prelu's weight must have x's format {fmt.name}, got {W.array.dtype.name}")
    source, target = _weight_view(X.array.shape, weight)
    return X, W, _reshaped(source, target)


@ieee
def prelu(x, weight, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """x where x > 0, else ``weight * x``, elementwise, the weight broadcast along dimension 1 of x.

    ``x`` is a floating-point array or an earlier result (an integer one raises TypeError); ``weight`` an array or an
    earlier result of x's format (TypeError otherwise), of one element or of one per channel, x's dimension 1 (or one
    element for x of fewer than two dimensions; ValueError otherwise), as PyTorch takes it. Where x <= 0 (and at a NaN
    x) each element is ``multiply(weight, x)``, the exact product rounded once, with ``multiply``'s tolerance and normal
    answer; where x > 0 it is x itself, with the tolerance 0. An earlier result's box takes x on its part above 0, 0
    where it holds 0, and ``multiply``'s bounds on its part at or below 0. MPS's forward is ``relu(x) + w * min(x, 0)``,
    so at x > 0 an infinite or NaN weight gives NaN there, where the reference is x: not covered.
    ``prelu.backward(x, weight, grad)`` gives ``grad_x``, ``grad`` where x > 0 and ``multiply(weight, grad)``
    elsewhere, and ``grad_weight``, +0 where x > 0 and x times ``grad`` elsewhere, summed over the elements that share
    each weight: the exact sum rounded once, with the products stored in the format and added by ``sum``'s model in
    the bounds. Proof: ``proofs/piecewise.md``.
    """
    X, W, Wb = _prelu_inputs(x, weight)
    fmt, shape = X.array.dtype, X.array.shape
    out = _checked(dtype, fmt, rounding, overflow)

    def product(Xn):
        return multiply(Wb, Xn, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    def backward(grad, **options):
        return _prelu_backward(X, weight, grad, **options)

    return _leaky("prelu", X, product, None, None, out, shape, rounding, overflow, workers, backward)


@ieee
def _prelu_backward(x, weight, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """The gradients of ``prelu(x, weight)`` for the output gradient ``grad`` (``prelu`` describes them): ``grad_x`` in
    x's shape and ``grad_weight`` in the weight's, each in its input's format (``dtype`` if given); ``grad`` has x's
    shape."""
    X, W, Wb = _prelu_inputs(x, weight)
    fmt, shape = X.array.dtype, X.array.shape
    G = grad_operand("prelu", grad, shape, fmt, operands=(X, W))
    out = _checked(dtype, fmt, rounding, overflow)
    op = "prelu.backward"

    def product(g):
        return multiply(Wb, g, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    conditions, pieces = _gradient_pieces(op, X, G, product, out, rounding, overflow, workers)
    selection = _selected(op, conditions, pieces, out, shape, rounding, overflow, workers)
    grad_x = _composed(op, conditions, selection, [G, pieces[1]], None)
    # grad_weight: per copy +0 where x > 0, else x * grad; the reference one product over the copies of each weight (the
    # masked x and grad, so a masked copy adds +0), the bounds the per-copy products summed by sum's model
    C = conditions[0]
    zero = Operand(Array.from_values(fmt, (), [0]))
    masked_x = operand(im.apply(op, im.WHERE, [C, zero, X], fmt, shape, base=fmt, workers=workers).rounded)
    masked_g = operand(im.apply(op, im.WHERE, [C, zero, G], G.array.dtype, shape, base=G.array.dtype, workers=workers).rounded)
    weight_shape, target = W.array.shape, operand(Wb).array

    def column(gather, width):
        return masked_x.take(gather, target.shape + (width, 1))

    reference = product_gradient(op, masked_g, column, target, shape, promoted_format([G.array.dtype, fmt]), out, rounding, overflow, workers)
    view_shape = target.shape
    Xn = _clipped(op, X, None, 0, workers)

    def per(d, r, o):
        P = multiply(Xn, G, dtype=d, rounding=r, overflow=o, workers=workers)
        return im.apply(op, im.WHERE, [C, zero, operand(P)], d, shape, base=d, rounding=r, overflow=o, workers=workers)

    def chain():
        return _copies_summed(per, view_shape, shape, out, rounding, overflow, workers, forward=G.array.dtype)

    grad_weight = chained(op, "g", reference.rounded, reference.exact, chain)
    return combined(op, {"grad_x": grad_x, "grad_weight": grad_weight._view(None, weight_shape, None)})


prelu.backward = _prelu_backward

__all__ = ["relu", "relu6", "hardtanh", "threshold", "hardshrink", "softshrink", "leaky_relu", "prelu"]
