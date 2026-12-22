"""``l1_loss``, ``mse_loss``, ``nll_loss``, and ``cross_entropy`` (category ``nn.loss``).

Each output is the exact value of the loss's whole formula at the given inputs, rounded once: nothing is rounded
between the formula's steps. Where an existing call forms that value it is the reference (one product call over
views, ``mean``'s quotient by a count); the quotient of two exact sums and ``cross_entropy``'s sums of exact
log-probabilities with rational coefficients are ``csrc/losses.c``'s. The tolerance of each is a fixed chain of this
library's operations, the steps PyTorch's kernels compute (``subtract``, ``abs``, ``multiply``, ``sum``, ``mean``,
``divide``, ``matmul``, ``log_softmax``, ``scatter_add``), each step's bounds carried to the next, measured from the
reference and widened to hold it (``proofs/losses.md``).
"""

from __future__ import annotations

import functools
import math
import operator
from array import array as _pyarray
from fractions import Fraction

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..algorithm import Algorithm
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..errors import ReferenceUnavailableError
from ..exact import ExactArray, exact_entry
from ..formats import Format, Rounding, _float_codes, float64, int64, uint8
from ..result import Bounds, Result, check_kind, check_standard, check_ulps
from ..values import FloatValue
from ._operands import Operand, broadcast_to, exact_scalar, grad_operand, index_array, joint_format, operand, repeated_operand, stacked
from ._product_core import chained, combined, patched, product, renamed
from ._rounding import MAX_PRECISION, compute_format, encode_options, output_format
from ._shapes import broadcast_copies, unravel
from .any_of import _widest
from .elementwise import (
    _copies_summed,
    _difference_gradient_reference,
    _difference_square_reference,
    _exact_sum,
    _exact_zeros_positive,
    _float_terms,
    _held_value,
    _inputs,
    _negated_scalar,
    _nonfinite_positions,
    _times,
    _zeroed,
    held_steps,
    held_targets,
    multiply,
    subtract,
)

_REDUCTIONS = ("none", "sum", "mean")
_TILE = 1 << 10  # outputs or rows per call into the C, each on a worker

register(OpSpec("l1_loss", boundaries={"difference": Uses("subtract", "d = input - target"), "magnitude": Uses("abs", "|d|"),
                                       "reduce": Uses("mean", "the reduction: sum or mean of |d|, or none")},
                guarantee="correctly_rounded", limitations=("real floating-point inputs only",)))
register(OpSpec("l1_loss.backward",
                boundaries={name: {"divisor": Uses("mean", "grad / n under mean"), "sign": Uses("abs", "the gradient times the sign of d"),
                                   "copies": Uses("sum", "the copies summed in the operand's format")}
                            for name in ("grad_input", "grad_target")},
                guarantee="correctly_rounded",
                limitations=(NO_INTEGER_GRADIENT, "CUDA's mean divides by a product with a rounded reciprocal of the count, outside the default")))
register(OpSpec("mse_loss", boundaries={"difference": Uses("subtract", "d = input - target"), "square": Uses("multiply", "d * d"),
                                        "reduce": Uses("mean", "the reduction: sum or mean of the squares, or none")},
                guarantee="correctly_rounded", limitations=("real floating-point inputs only",)))
register(OpSpec("mse_loss.backward",
                boundaries={name: {"scale": Uses("divide", "d (2 / D): the exact rational 2 / D rounded as one step"),
                                   "product": Uses("multiply", "grad times that"), "copies": Uses("sum", "the copies summed in the operand's format")}
                            for name in ("grad_input", "grad_target")},
                guarantee="correctly_rounded",
                limitations=(NO_INTEGER_GRADIENT, "PyTorch's CPU and CUDA kernels round the norm 2 / n first: mse_loss_algorithm(held=...)",
                             "MPS computes fl(fl(d g) (2 / n)), outside every method")))


def _check_reduction(op: str, reduction: str) -> str:
    if reduction not in _REDUCTIONS:
        raise ValueError(f"{op}'s reduction is 'none', 'sum', or 'mean', got {reduction!r}")
    return reduction


def _require_float(op: str, *operands: Operand) -> None:
    """The four losses take real floating-point inputs only (``proofs/losses.md``, Inputs)."""
    for X in operands:
        kind = X.array.dtype.kind
        if kind != "float":
            raise TypeError(f"{op} takes real floating-point inputs, not {X.array.dtype.name}")


def _pair(op: str, input, target, dtype, rounding, overflow) -> tuple:
    """``input`` and ``target`` as operands, promoted and broadcast as ``subtract`` takes them: the operands as given,
    the promoted ones, the promoted format, the output format and the shape."""
    x, y = operand(input), operand(target)
    _require_float(op, x, y)
    (X, Y), fmt, out, shape = _inputs(op, x, y, dtype=dtype, rounding=rounding, overflow=overflow)
    return (x, y), (X, Y), fmt, out, shape


def _divisor(n: int):
    """A mean's count for the product kernel: -1 for an empty mean, whose quotient is 0 / 0."""
    return n if n else -1


def _reduced(op: str, values: Result, reduction: str, out: Format, rounding, overflow, workers) -> Result:
    """The reduction's last step on the elements ``values``: ``sum`` or ``mean`` over every element, rounded to ``out``."""
    from .moments import mean
    from .reduction import sum as _sum

    step = _sum if reduction == "sum" else mean
    return step(values, dtype=out, rounding=rounding, overflow=overflow, workers=workers)


def _whole(op: str, terms: Operand, column: Operand, count: int, special, reduction: str, out: Format, rounding, overflow, fmt: Format,
           workers) -> tuple:
    """A sum or mean reduction's reference: one product call of the row ``terms`` and the column ``column`` (the mean
    divided by ``count``), rounded once; ``special`` the value of the sum by IEEE 754's rules where a term is not finite
    (None where every term is), which the mean divides by a positive count unchanged. An exact zero is +0."""
    options = encode_options(out, rounding, overflow)
    divisor = _divisor(count) if reduction == "mean" else None
    inner = product(op, terms, column, out, rounding, overflow, fmt, name="output", coefficients=True, workers=workers, divisor=divisor)
    rounded, exact = inner._single().reshape(()), inner.exact.reshape(())
    if special is not None:
        if reduction == "mean" and not count:
            special = FloatValue.nan()
        rounded, exact = patched(rounded, exact, {0: special}, rounding, options["overflow"])
    return _exact_zeros_positive(rounded, exact, rounding, options["overflow"])


def _nonfinite_sum(values: list) -> FloatValue | None:
    """The IEEE sum of elements that are each +inf, NaN or finite, where one is not finite: NaN with a NaN, else +inf;
    None where every element is finite."""
    if not values:
        return None
    return FloatValue.nan() if any(v.is_nan for v in values) else FloatValue.infinity()


@ieee
def l1_loss(input, target, *, reduction: str = "mean", dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
            overflow: str | None = None, workers: int | None = None) -> Result:
    """The mean absolute error: ``|input - target|`` elementwise with broadcasting, then reduced (``reduction``
    ``"none"``, ``"sum"``, or ``"mean"``), as ``torch.nn.functional.l1_loss``.

    The output (one element per broadcast element under none, else of shape ()) is the exact value rounded once to
    ``dtype`` (default: the operands' promoted format, as ``subtract`` promotes them): the sum of the exact
    ``|x - y|`` is one product call whose row holds the larger and the smaller of each pair and whose column their
    coefficients +1 and -1, and the mean that sum over the count, rounded once. An exact zero is +0 in every rounding
    direction; a NaN element, or the same infinity in both operands, gives NaN, and any other infinity +inf. The mean
    of no elements is NaN. Real floating-point inputs only: complex, integer, and bool inputs raise TypeError.

    ``tolerance()`` bounds the chain ``abs(subtract(input, target))`` and then ``sum`` or ``mean``, each step with its
    own model (the differences rounded, the sum accumulated under either standard, one division by the count),
    measured from this reference and widened to hold it; ``normal()`` is that chain's. PyTorch's CUDA mean multiplies
    by a rounded reciprocal of the count, which this model does not hold; the outputs measured lie inside it by the
    sum's slack. ``input`` and ``target`` may also be earlier results. Proof: ``proofs/losses.md``, l1_loss.
    """
    reduction = _check_reduction("l1_loss", reduction)
    (x, y), (X, Y), fmt, out, shape = _pair("l1_loss", input, target, dtype, rounding, overflow)

    def backward(grad, **options):
        return _l1_loss_backward(x, y, grad, reduction=reduction, **options)

    rounded, exact = _l1_reference(X, Y, out, rounding, overflow, shape, reduction, workers)

    def chain():
        from .sign import abs as _abs

        d = subtract(x, y, workers=workers)
        if reduction == "none":
            return _abs(d, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        return _reduced("l1_loss", _abs(d, workers=workers), reduction, out, rounding, overflow, workers)

    return chained("l1_loss", "output", rounded, exact, chain, backward)


def _l1_reference(X: Operand, Y: Operand, out: Format, rounding, overflow, shape: tuple, reduction: str, workers) -> tuple:
    """l1_loss's reference: with each pair's larger value h and smaller value l (an exact selection), ``|x - y| = h -
    l``, one product call of the terms ``h`` and ``-l`` per element under none, and over every element otherwise; where
    an operand is not finite, ``|x - y|`` by IEEE 754's rules. An exact zero is +0."""
    from .divide import _negated
    from .minmax import maximum, minimum

    common = joint_format([X.array.dtype, Y.array.dtype])
    x, y = X.converted(common).array, Y.converted(common).array
    special = sorted(set(_nonfinite_positions(x)) | set(_nonfinite_positions(y)))
    xs, ys = Operand(_zeroed(x, special)), Operand(_zeroed(y, special))
    high = Operand(maximum(xs, ys, workers=workers).rounded)
    low = _negated(Operand(minimum(xs, ys, workers=workers).rounded))
    n = math.prod(shape)
    values = {}
    for p in special:
        index = unravel(p, shape)
        d = _exact_sum([x.value(index), _negated_scalar(y.value(index))], Rounding.NEAREST_EVEN)
        values[p] = d if d.is_nan else FloatValue.infinity()
    if reduction != "none":
        terms = stacked([high, low], (1, 2 * n))
        return _whole("l1_loss", terms, repeated_operand(1, "float", 2 * n, common), n, _nonfinite_sum(list(values.values())), reduction, out,
                      rounding, overflow, common, workers)
    options = encode_options(out, rounding, overflow)
    inner = product("l1_loss", stacked([high, low], shape + (1, 2)), repeated_operand(1, "float", 2, common), out, rounding, overflow, common,
                    name="output", coefficients=True, elementwise=True, workers=workers, shape=shape)
    rounded, exact = patched(inner._single().reshape(shape), inner.exact.reshape(shape), values, rounding, options["overflow"])
    return _exact_zeros_positive(rounded, exact, rounding, options["overflow"])


def _loss_grad(op: str, grad, reduction: str, shape: tuple, fmt: Format, sources: list) -> tuple:
    """A loss's output gradient as an operand of the output's shape (``shape`` under none, else ()), and the same
    broadcast to ``shape``."""
    G = grad_operand(op, grad, shape if reduction == "none" else (), fmt, operands=sources)
    return G, G if reduction == "none" else broadcast_to(G, shape)


@ieee
def _l1_loss_backward(input, target, grad, *, reduction: str = "mean", dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                      overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``l1_loss(input, target, reduction=reduction)`` for the output gradient ``grad``.

    ``grad_input`` is ``s grad / D`` at each element, with ``s`` the sign of ``input - target`` (0 where they are
    equal, PyTorch's value where the derivative does not exist) and ``D`` 1, or the count under mean; ``grad_target``
    is its negation. Each is summed over the copies broadcasting made of its operand, in that operand's shape and
    dtype: one product call whose row holds the copies' ``grad`` and whose column their signs, over the count under
    mean, rounded once; a sign of 0 multiplies by IEEE 754's rules (NaN for an infinite ``grad``, a zero with the
    product call's sign for a finite one). ``tolerance()`` bounds PyTorch's composition: ``mean``'s backward (``grad /
    n``), ``abs``'s backward on the forward's stored difference (the gradient times its sign), each copy stored in its
    operand's format, and ``sum`` over the copies, measured from this reference and widened to hold it. ``grad`` has the
    output's shape. Proof: ``proofs/losses.md``, The backward.
    """
    from .divide import _negated
    from .moments import mean
    from .sign import abs as _abs
    from .sign import sign as _sign

    reduction = _check_reduction("l1_loss", reduction)
    (x, y), (X, Y), fmt, _, shape = _pair("l1_loss", input, target, dtype, rounding, overflow)
    G, spread = _loss_grad("l1_loss", grad, reduction, shape, fmt, [x, y])
    n = math.prod(shape)
    common = joint_format([X.array.dtype, Y.array.dtype])
    xs, ys = X.converted(common).array, Y.converted(common).array
    special = sorted(set(_nonfinite_positions(xs)) | set(_nonfinite_positions(ys)))
    signs = _sign(subtract(Operand(_zeroed(xs, special)), Operand(_zeroed(ys, special)), workers=workers), workers=workers).rounded
    gradients = {}
    for name, original, negated in (("grad_input", x, False), ("grad_target", y, True)):
        target_shape = original.array.shape
        out = output_format(dtype, original.array.dtype)
        rounded, exact = _sign_gradient_reference(spread, xs, ys, signs, special, negated, target_shape, shape, out, rounding, overflow,
                                                  n if reduction == "mean" else 1, workers)

        def per(d, r, o, negated=negated):
            diff = subtract(x, y, workers=workers)
            t = spread if reduction != "mean" else operand(mean.backward(_abs(diff, workers=workers), G, workers=workers)["grad_x"])
            return _abs.backward(diff, _negated(t) if negated else t, dtype=d, rounding=r, overflow=o, workers=workers)["grad_x"]

        def chain(per=per, target_shape=target_shape, out=out):
            return _copies_summed(per, target_shape, shape, out, rounding, overflow, workers, forward=G.array.dtype)

        gradients[name] = chained("l1_loss.backward", "g", rounded, exact, chain)
    return combined("l1_loss.backward", gradients)


l1_loss.backward = _l1_loss_backward


def _sign_gradient_reference(G: Operand, x: Array, y: Array, signs: Array, special: list, negated: bool, target_shape: tuple, shape: tuple,
                             out: Format, rounding, overflow, D: int, workers) -> tuple:
    """The exact sum over an operand's broadcast copies of ``s g / D`` (negated for the target), ``s`` the sign of the
    copy's ``x - y``, rounded once: one product call of the copies' ``g`` and their signs as coefficients, divided by
    ``D``; where a copy's ``g``, ``x``, or ``y`` is not finite, ``s g`` by IEEE 754's rules on exact values."""
    from .divide import _negated

    gather, width = broadcast_copies(shape, target_shape)
    g = G.array
    hit = sorted(set(special) | set(_nonfinite_positions(g)))
    gs = Operand(_zeroed(g, hit)).take(gather, target_shape + (1, width))
    column = Operand(_zeroed(signs, hit))
    column = (_negated(column) if negated else column).take(gather, target_shape + (width, 1))
    elementwise = width == 1 and len(target_shape) == len(shape)
    options = encode_options(out, rounding, overflow)
    inner = product("l1_loss.backward", gs, column, out, rounding, overflow, g.dtype, name="g", coefficients=True, elementwise=elementwise, workers=workers,
                    divisor=D if D > 1 else None)
    rounded, exact = inner._single().reshape(target_shape), inner.exact.reshape(target_shape)
    fixes = {}
    if hit:
        found = set(hit)
        for e in range(math.prod(target_shape)):
            copies = [gather[e * width + c] for c in range(width)]
            if not found.intersection(copies):
                continue
            terms = []
            for p in copies:
                index = unravel(p, shape)
                d = _exact_sum([x.value(index), _negated_scalar(y.value(index))], Rounding.NEAREST_EVEN)
                s = FloatValue.zero() if d.is_nan or d.is_zero else FloatValue("finite", d.negative != negated, 1, 0)  # sign(NaN) = 0
                terms.append(_times(s, g.value(index)))
            value = _exact_sum(terms, rounding)
            fixes[e] = value.to_fraction() / D if value.is_finite and not value.is_zero else value
    return patched(rounded, exact, fixes, rounding, options["overflow"])


@ieee
def mse_loss(input, target, *, reduction: str = "mean", dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
             overflow: str | None = None, workers: int | None = None) -> Result:
    """The mean squared error: ``(input - target)**2`` elementwise with broadcasting, then reduced (``reduction``
    ``"none"``, ``"sum"``, or ``"mean"``), as ``torch.nn.functional.mse_loss``.

    The output is the exact value rounded once to ``dtype`` (default: the operands' promoted format): each square is
    ``squared_difference``'s four exact terms, so the sum is one product call with four terms per element, and the
    mean that sum over the count, rounded once. An exact zero is +0 in every rounding direction; where an operand is
    not finite the element is ``d * d`` with ``d = x - y`` by IEEE 754's rules, and the sum their IEEE sum. The mean of
    no elements is NaN. Real floating-point inputs only: complex, integer, and bool inputs raise TypeError.

    ``tolerance()`` bounds the chain ``multiply(d, d)`` with ``d = subtract(input, target)`` and then ``sum`` or
    ``mean``, each step with its own model, measured from this reference and widened to hold it; ``normal()`` is that
    chain's. ``input`` and ``target`` may also be earlier results. Proof: ``proofs/losses.md``, mse_loss.
    """
    reduction = _check_reduction("mse_loss", reduction)
    (x, y), (X, Y), fmt, out, shape = _pair("mse_loss", input, target, dtype, rounding, overflow)

    def backward(grad, **options):
        return _mse_loss_backward(x, y, grad, reduction=reduction, **options)

    if reduction == "none":
        rounded, exact = _difference_square_reference(*_float_terms("mse_loss", [X, Y]), out, rounding, overflow, shape, workers)
    else:
        rounded, exact = _mse_whole(X, Y, out, rounding, overflow, shape, reduction, workers)

    def chain():
        d = subtract(x, y, workers=workers)
        if reduction == "none":
            return multiply(d, d, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        return _reduced("mse_loss", multiply(d, d, workers=workers), reduction, out, rounding, overflow, workers)

    return chained("mse_loss", "output", rounded, exact, chain, backward)


def _mse_whole(X: Operand, Y: Operand, out: Format, rounding, overflow, shape: tuple, reduction: str, workers) -> tuple:
    """mse_loss's sum or mean reference: one product call of the terms ``x x``, ``(-x) y``, ``(-y) x``, and ``y y`` of
    every element; where an operand is not finite, the elements by IEEE 754's rules and their IEEE sum."""
    from .divide import _negated

    common = joint_format([X.array.dtype, Y.array.dtype])
    x, y = X.converted(common).array, Y.converted(common).array
    special = sorted(set(_nonfinite_positions(x)) | set(_nonfinite_positions(y)))
    xs, ys = (Operand(_zeroed(a, special)) for a in (x, y))
    n = math.prod(shape)
    row = stacked([xs, _negated(xs), _negated(ys), ys], (1, 4 * n))
    column = stacked([xs, ys, xs, ys], (4 * n, 1))
    values = []
    for p in special:
        index = unravel(p, shape)
        d = _exact_sum([x.value(index), _negated_scalar(y.value(index))], Rounding.NEAREST_EVEN)
        values.append(_times(d, d))
    options = encode_options(out, rounding, overflow)
    inner = product("mse_loss", row, column, out, rounding, overflow, common, name="output", workers=workers,
                    divisor=_divisor(n) if reduction == "mean" else None)
    rounded, exact = inner._single().reshape(()), inner.exact.reshape(())
    special_sum = _nonfinite_sum(values)
    if special_sum is not None:
        rounded, exact = patched(rounded, exact, {0: special_sum if n else FloatValue.nan()}, rounding, options["overflow"])
    return _exact_zeros_positive(rounded, exact, rounding, options["overflow"])


@ieee
def _mse_loss_backward(input, target, grad, *, reduction: str = "mean", dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                       overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``mse_loss(input, target, reduction=reduction)`` for the output gradient ``grad``.

    ``grad_input = 2 (input - target) grad / D`` and ``grad_target`` its negation, ``D`` 1, or the count under mean,
    each summed over the copies broadcasting made of its operand, in that operand's shape and dtype: the exact value
    rounded once (``squared_difference``'s backward reference, over the count under mean), an exact zero +0 (PyTorch
    gives ``grad``'s sign there; either zero is accepted). ``tolerance()`` bounds the chain on the forward's stored
    difference ``d``: ``t = d (2 / D)``, the exact rational 2 / D rounded as one step (``divide(d, D / 2)``; with D = 1
    the exact doubling ``multiply(d, 2)``), then ``multiply(t, grad)`` stored in the operand's format, and ``sum`` over
    the copies, measured from this reference and widened to hold it. PyTorch's CPU and CUDA kernels under mean round
    the norm 2 / n to the dtype first: ``mse_loss_algorithm(held=...)``. ``grad`` has the output's shape. Proof:
    ``proofs/losses.md``, The backward.
    """
    return _mse_gradients(input, target, grad, reduction, dtype, rounding, overflow, workers)


def _mse_gradients(input, target, grad, reduction, dtype, rounding, overflow, workers, held: list | None = None) -> Result:
    """mse_loss's gradients; with ``held`` (formats) the norm 2 / D is computed in float64 and rounded to each in turn
    (``mse_loss_algorithm``), and the chain's range is its own, not widened."""
    from .divide import _negated, divide

    reduction = _check_reduction("mse_loss", reduction)
    (x, y), (X, Y), fmt, _, shape = _pair("mse_loss", input, target, dtype, rounding, overflow)
    G, spread = _loss_grad("mse_loss", grad, reduction, shape, fmt, [x, y])
    n = math.prod(shape)
    D = n if reduction == "mean" else 1
    # the reference's operands in one format that holds both (a 0-d target of another format is taken by its value)
    common = joint_format([X.array.dtype, Y.array.dtype])
    Xc, Yc = X.converted(common), Y.converted(common)
    gradients = {}
    for name, original, negated in (("grad_input", x, False), ("grad_target", y, True)):
        target_shape = original.array.shape
        out = output_format(dtype, original.array.dtype)
        rounded, exact = _difference_gradient_reference(spread, Xc, Yc, negated, target_shape, shape, out, rounding, overflow, workers,
                                                        divisor=D if D > 1 else None)

        def per(d, r, o, negated=negated):
            diff = subtract(x, y, workers=workers)
            if held is not None:
                t = multiply(diff, _held_value(FloatValue.from_float(float(Fraction(2, max(D, 1)))), held), workers=workers)
            else:
                t = multiply(diff, 2, workers=workers) if D == 1 else divide(diff, Fraction(D, 2), workers=workers)
            return multiply(_negated(spread) if negated else spread, t, dtype=d, rounding=r, overflow=o, workers=workers)

        def chain(per=per, target_shape=target_shape, out=out):
            return _copies_summed(per, target_shape, shape, out, rounding, overflow, workers, forward=G.array.dtype)

        gradients[name] = chained("mse_loss.backward", "g", rounded, exact, chain, hold=held is None)
    return combined("mse_loss.backward", gradients)


mse_loss.backward = _mse_loss_backward


# ---- nll_loss and cross_entropy ----

register(OpSpec("nll_loss", boundaries={"negate": Uses("multiply", "-p at each kept sample's picked element, times its class weight under none"),
                                        "sum": Uses("matmul", "the picked elements times -w (or -1), summed"),
                                        "mean": Uses("divide", "the sum over the count (mean) or over the summed weights")},
                guarantee="correctly_rounded",
                limitations=("real floating-point inputs only; class indexes are integers",
                             "CUDA's kernel for an input with no batch axis returns -p where the weight is not finite and 0 where its one target "
                             "is ignored under mean: not covered",
                             "16-bit kernels that store the products or the partial sums in the dtype: tolerance(compute=<dtype>) under "
                             "standard='any_order', where it holds them (proofs/losses.md, 16-bit tensors)")))
register(OpSpec("nll_loss.backward",
                boundaries={"grad_input": {"divisor": Uses("divide", "grad over the count or the forward's summed weights, under mean"),
                                           "weight": Uses("multiply", "times -w (or -1)"),
                                           "place": Uses("scatter_add", "each kept sample's gradient sent to its picked element")}},
                guarantee="correctly_rounded",
                limitations=(NO_INTEGER_GRADIENT, "kernels that divide by the count rounded to the dtype: nll_loss_algorithm(count='format')",
                             "PyTorch 2.14.1's MPS graph multiplies by grad last: fl(fl(-w / W) grad) under mean, W the total weight, and 0 "
                             "times grad at the other elements, and at every element where W is 0 (NaN for a grad that is not finite): not "
                             "covered",
                             "PyTorch 2.15.0's MPS kernel leaves +0 where the summed weights are 0: not covered",
                             "16-bit CPU kernels under weighted mean, which divide by the forward's sum(w) accumulated in the dtype: "
                             "tolerance(compute=<dtype>)")))
register(OpSpec("cross_entropy", boundaries={"log_softmax": Uses("log_softmax", "Z = log_softmax(input) along the class axis"),
                                             "nll": Uses("matmul", "nll_loss's steps on Z, or the probability targets' sum of Z q"),
                                             "smoothing": Uses("add", "(1 - e) A + (e / C) B, each scalar step rounded once")},
                guarantee="correctly_rounded",
                limitations=("real floating-point inputs only", "PyTorch's kernels round the smoothing scalars first: cross_entropy_algorithm(held=...)",
                             "a reference with negative class weights or target probabilities may cancel to a rounding boundary and raise "
                             "ReferenceUnavailableError")))
register(OpSpec("cross_entropy.backward",
                boundaries={"grad_input": {"nll": Uses("scatter_add", "the gradient of Z by nll_loss's stages, or times q"),
                                           "log_softmax": Uses("log_softmax", "log_softmax's backward with that gradient")}},
                guarantee="correctly_rounded",
                limitations=(NO_INTEGER_GRADIENT, "kernels that divide by the count rounded to the dtype: cross_entropy_algorithm(count='format')")))


class _Samples:
    """The samples of ``nll_loss`` and of ``cross_entropy`` with class-index targets: an input ``(C,)`` with a target of
    shape (), or ``(N, C, d1, ...)`` with a target ``(N, d1, ...)``, sample by sample in the target's row-major order.
    ``targets`` holds each sample's class or -1 where it is ignored, ``kept`` the samples that are not, and ``picked``
    the input positions of their picked elements (``proofs/losses.md``, nll_loss)."""

    def __init__(self, op: str, input_shape: tuple, target, ignore_index) -> None:
        T = index_array(op, target, "class-index target")
        if T.dtype.kind != "int":
            raise TypeError(f"{op}'s class-index target is an integer array, got {T.dtype.name}")
        if not input_shape:
            raise ValueError(f"{op}'s input has a class axis, got shape ()")
        if len(input_shape) == 1:
            self.C, N, self.S, want = input_shape[0], 1, 1, ()
        else:
            N, self.C = input_shape[:2]
            self.S, want = math.prod(input_shape[2:]), (N,) + tuple(input_shape[2:])
        if T.shape != want:
            raise ValueError(f"{op}'s target for an input of shape {input_shape} has shape {want}, got {T.shape}")
        ignore = operator.index(ignore_index)
        self.shape = want
        self.targets, self.kept, self.picked = [], [], []
        for i, t in enumerate(T.values()):
            if t == ignore:
                self.targets.append(-1)
                continue
            if not 0 <= t < self.C:
                raise IndexError(f"{op}'s target {t} at {unravel(i, want)} is outside [0, {self.C})")
            n, s = divmod(i, self.S)
            self.targets.append(t)
            self.kept.append(i)
            self.picked.append((n * self.C + t) * self.S + s)
        self.ignored = [i for i, t in enumerate(self.targets) if t < 0]

    def rows(self, which: list | None = None) -> _pyarray:
        """The input positions of the elements of the samples ``which`` (default: the kept ones), sample by sample and
        class by class, as int64 positions."""
        C, S = self.C, self.S
        which = self.kept if which is None else which
        if not which:
            # no samples, as with a spatial extent S of 0
            return _pyarray("q")
        if len(which) == len(self.targets):
            # every sample, in order
            return _native.strided_positions((len(which) // S, S, C), (C * S, 1, S))
        starts = [i // S * C * S + i % S for i in which]
        if S == 1:
            return _native.block_positions(starts, C)
        found = _pyarray("q")
        for start in starts:
            found.extend(range(start, start + C * S, S))
        return found


def _class_weights(op: str, weight, fmt: Format, classes: int) -> Operand | None:
    if weight is None:
        return None
    W = operand(weight)
    if W.array.dtype != fmt:
        raise TypeError(f"{op}'s class weights have the input's format {fmt.name}, got {W.array.dtype.name}")
    if W.array.shape != (classes,):
        raise ValueError(f"{op}'s class weights have shape ({classes},), got {W.array.shape}")
    return W


def _input(op: str, input, dtype, rounding, overflow) -> tuple:
    X = operand(input)
    _require_float(op, X)
    fmt = X.array.dtype
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    return X, fmt, out


def _data(array: Array) -> tuple:
    """An array's bytes, its layout and whether they are big-endian, as the C reads them."""
    return bytes(array.buffer), array.dtype._layout, array.byteorder == "big"


def _ratio_reference(op: str, A: Array, B: Array, starts: list, W: Array, out: Format, rounding, overflow, shape: tuple, workers) -> tuple:
    """Outputs ``-S_o / W`` of ``shape``, each ``S_o`` the exact sum of ``a_t b_t`` over the pairs ``starts[o]`` to
    ``starts[o + 1]`` and ``W`` the exact sum of ``W``'s values, by IEEE 754's rules, each rounded once (``csrc/losses.c``,
    ``loss_weight_sum`` once and ``loss_quotient`` per tile)."""
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    count = len(starts) - 1
    offsets = _pyarray("q", starts).tobytes()
    # W once, then every tile's quotients by it
    total = _native.loss_weight_sum(*_data(W), W.size)
    calls = [functools.partial(_native.loss_quotient, *_data(A), *_data(B), offsets, total, True, out._layout, *codes, o0, o1)
             for o0, o1 in _native.tiles(count, _TILE)]
    encodings, flags, midpoints = _native.joined(_native.run(calls, workers), 3) if calls else (b"", b"", b"")
    return Array(out, shape, encodings), ExactArray._from_storage(shape, 1, flags, midpoints)


def _placed(rounded: Array, exact: ExactArray, positions: list, shape: tuple) -> tuple:
    """A gradient of ``shape`` holding ``rounded`` (with its entries) at ``positions`` and an exact +0 everywhere else."""
    out = rounded.dtype
    size, item = math.prod(shape), out.itemsize
    data = bytearray(size * item)  # +0 is every bit clear
    values = bytes(take_elements(rounded, range(rounded.size), (rounded.size,)).buffer)  # little-endian
    flag, midpoint = exact_entry(0)
    flags, midpoints = bytearray(bytes([flag]) * size), bytearray(midpoint * size)
    own_flags, own_midpoints = exact._storage()
    width = len(midpoint)
    for j, p in enumerate(positions):
        data[p * item : (p + 1) * item] = values[j * item : (j + 1) * item]
        flags[p] = own_flags[j]
        midpoints[p * width : (p + 1) * width] = own_midpoints[j * width : (j + 1) * width]
    return Array(out, shape, bytes(data)), ExactArray._from_storage(shape, 1, bytes(flags), bytes(midpoints))


def _spread(t: Result | Operand, count: int) -> Operand:
    """A value of shape () as ``count`` copies."""
    return operand(t).take([0] * count, (count,))


def _nll_model(op: str, P: Operand, Wp: Operand | None, samples: _Samples, reduction: str, out: Format, rounding, overflow, workers) -> Result:
    """nll_loss's chain (``proofs/losses.md``, nll_loss, The model) on the picked elements ``P`` and their class weights
    ``Wp``: under none ``negative(p)``, with weights ``multiply(negative(p), w)``, and +0 at an ignored sample; under sum
    ``sum(negative(p))`` or the ``matmul`` call of p and -w; under mean ``mean(negative(p))`` or ``divide`` of that call
    by ``sum(w)``. The last step rounds to ``out``."""
    from .divide import _negated, divide
    from .matmul import matmul
    from .moments import mean
    from .reduction import sum as _sum
    from .scatter import _exact_zeros

    options = dict(rounding=rounding, overflow=overflow, workers=workers)
    n = len(samples.kept)
    if reduction == "none":
        kept = multiply(P, -1, dtype=out, **options) if Wp is None else multiply(_negated(P), Wp, dtype=out, **options)
        if not samples.ignored:
            return kept.reshape(samples.shape)
        at, ignored = {i: j for j, i in enumerate(samples.kept)}, {i: n + j for j, i in enumerate(samples.ignored)}
        positions = [at[i] if i in at else ignored[i] for i in range(len(samples.targets))]
        return Result._joined(op, [kept, _exact_zeros(op, "output", out, (len(samples.ignored),))], positions, samples.shape)
    if Wp is None:
        return (_sum if reduction == "sum" else mean)(_negated(P), dtype=out, **options)
    total = matmul(P, _negated(Wp), dtype=out if reduction == "sum" else None, **options)
    if reduction == "sum":
        return total
    return divide(total, _sum(Wp, workers=workers), dtype=out, **options)


def _nll_backward_model(op: str, G: Operand, Wp: Operand | None, samples: _Samples, reduction: str, shape: tuple, fmt: Format, out: Format, rounding,
                        overflow, workers, count: bool = False) -> Result:
    """nll_loss's backward chain (``proofs/losses.md``, The backward, The model): the divisor stage on ``grad`` (none and
    sum pass it on; the count's ``mean`` backward, ``grad / n``; the forward's stored ``sum(w)`` by ``divide``; with
    ``count`` the count as the tensor's format reads it), one ``multiply`` by -w (or -1), and one ``scatter_add`` call
    on a base of exact +0 in the input's ``shape``, rounded to ``out``."""
    from .divide import divide
    from .extrema import _count_divisor
    from .moments import mean
    from .reduction import sum as _sum
    from .scatter import scatter_add

    n = len(samples.kept)
    if reduction == "none":
        t = G.take(samples.kept, (n,))
    elif reduction == "sum":
        t = _spread(G, n)
    elif Wp is not None:
        t = _spread(divide(G, _sum(Wp, workers=workers), workers=workers), n)
    elif count:
        t = _spread(divide(G, _count_divisor(n, fmt), workers=workers), n)
    else:
        t = operand(mean.backward(Operand(Array.zeros(fmt, (n,))), G, workers=workers)["grad_x"])
    u = multiply(t, -1, workers=workers) if Wp is None else multiply(t, _negated_operand(Wp), workers=workers)
    index = Array(int64, (n,), _pyarray("q", samples.picked).tobytes())
    base = Operand(Array.zeros(fmt, (math.prod(shape),)))
    return scatter_add(base, index, u, axis=0, dtype=out, rounding=rounding, overflow=overflow, workers=workers).reshape(shape)


def _negated_operand(W: Operand) -> Operand:
    from .divide import _negated

    return _negated(W)


@ieee
def nll_loss(input, target, weight=None, *, ignore_index: int = -100, reduction: str = "mean", dtype: Format | str | None = None,
             rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """The negative log-likelihood loss, as ``torch.nn.functional.nll_loss`` (``nll_loss2d``'s shapes included): for
    an input ``(C,)`` with a target of shape (), or ``(N, C, d1, ...)`` with integer targets ``(N, d1, ...)``, each
    sample's element ``-w_t p`` with ``p`` the input's element at its target class ``t`` and ``w_t`` that class's
    weight (``weight``, ``(C,)`` in the input's format; 1 without), and +0 where the target is ``ignore_index``.

    The output is the exact value rounded once to ``dtype`` (default: the input's format): under ``"none"`` each
    sample's element (``-p`` exactly without weights); under ``"sum"`` their sum, one product call of the picked
    elements and -w; under ``"mean"`` that sum over the count of the targets not ignored, or with weights over the sum
    of their weights, an exact quotient of two exact sums (``csrc/losses.c``). Non-finite values follow IEEE 754's
    rules on exact values (a weight of 0 times an infinite element is NaN); no kept sample gives +0 under sum and NaN
    under mean; summed weights of exactly 0 give NaN or an infinity of the sum's sign. A target outside ``[0, C)`` that
    is not ``ignore_index`` raises IndexError.

    ``tolerance()`` bounds the chain of this library's operations (``negative``, ``multiply``, ``sum``, ``matmul``,
    ``mean``, and ``divide`` of the weighted sum by ``sum(w)``), measured from this reference and widened to hold it.
    PyTorch's ``nll_loss`` kernels add in neither index order nor lanes (a cascade on the CPU, stripes and atomics on
    CUDA): ``standard="any_order"`` is proven to hold them; the normal standard holds them numerically where they fall
    inside it. On a 16-bit input the kernels store their products and partial sums in the dtype: ``compute=<dtype>``
    with ``any_order``, where ``proofs/losses.md`` (16-bit tensors) says it holds them. ``input`` may also be an
    earlier result. Proof: ``proofs/losses.md``, nll_loss.
    """
    reduction = _check_reduction("nll_loss", reduction)
    X, fmt, out = _input("nll_loss", input, dtype, rounding, overflow)
    samples = _Samples("nll_loss", X.array.shape, target, ignore_index)
    W = _class_weights("nll_loss", weight, fmt, samples.C)
    n = len(samples.kept)
    P = X.take(samples.picked, (n,))
    Wp = None if W is None else W.take([samples.targets[i] for i in samples.kept], (n,))

    def backward(grad, **options):
        return _nll_loss_backward(X, target, grad, W, ignore_index=ignore_index, reduction=reduction, **options)

    model = _nll_model("nll_loss", P, Wp, samples, reduction, out, rounding, overflow, workers)
    if reduction != "mean" or Wp is None:
        return renamed(model, "nll_loss", backward, name="output")
    rounded, exact = _ratio_reference("nll_loss", P.array, Wp.array, [0, n], Wp.array, out, rounding, overflow, (), workers)
    return chained("nll_loss", "output", rounded, exact, lambda: model, backward)


@ieee
def _nll_loss_backward(input, target, grad, weight=None, *, ignore_index: int = -100, reduction: str = "mean", dtype: Format | str | None = None,
                       rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``nll_loss(input, target, weight, ...)`` for the output gradient ``grad``.

    ``grad_input`` holds ``-w_t grad / D`` at each kept sample's picked element, ``D`` 1, the count, or the summed
    weights under mean, and an exact +0 at every other element, the ignored samples' rows included: the exact value
    rounded once, in the input's shape and dtype (``-grad`` exactly without weights under none and sum; with weights
    under mean an exact quotient, and with summed weights of exactly 0 IEEE 754's quotient on the exact numerator).
    ``tolerance()`` bounds the chain of the divisor stage (``mean``'s backward, ``grad / n``, or ``divide`` by the
    forward's stored ``sum(w)``), one ``multiply`` by -w, and one ``scatter_add`` call on a base of +0, measured from
    this reference and widened to hold it. PyTorch's kernels divide by the count stored in the dtype under unweighted
    mean: ``nll_loss_algorithm(count="format")``. On MPS, PyTorch 2.15.0's kernel divides ``-grad`` by the total
    weight W and then multiplies by w, as the chain does, and leaves +0 where W is 0. PyTorch 2.14.1's graph instead
    divides the negated one-hot times w by W and then multiplies by ``grad``, ``fl(fl(-w_t / W) grad)`` under mean (w_t
    1 without weights); where W is 0 it gives +0 times ``grad`` at every element, and at any W the other classes and
    the ignored samples' rows are 0 times ``grad``, each NaN for a ``grad`` that is not finite. 2.14.1's order is not
    the chain's, and neither version's results at a zero total are covered. On a 16-bit input under weighted mean the
    CPU kernels divide by the forward's ``sum(w)`` accumulated in the dtype: ``compute=<dtype>``, as for the forward.
    ``grad`` has the output's shape. Proof: ``proofs/losses.md``, The backward.
    """
    return _nll_gradient(input, target, grad, weight, ignore_index, reduction, dtype, rounding, overflow, workers)


def _nll_gradient(input, target, grad, weight, ignore_index, reduction, dtype, rounding, overflow, workers, count: bool = False) -> Result:
    from .divide import _negated, _quotient

    reduction = _check_reduction("nll_loss", reduction)
    X, fmt, out = _input("nll_loss", input, dtype, rounding, overflow)
    samples = _Samples("nll_loss", X.array.shape, target, ignore_index)
    W = _class_weights("nll_loss", weight, fmt, samples.C)
    G = grad_operand("nll_loss", grad, samples.shape if reduction == "none" else (), fmt)
    n = len(samples.kept)
    Gk = G.take(samples.kept, (n,)) if reduction == "none" else _spread(G, n)
    Wp = None if W is None else W.take([samples.targets[i] for i in samples.kept], (n,))
    shape = X.array.shape
    if reduction == "mean" and Wp is not None:
        values = _ratio_reference("nll_loss.backward", Wp.array, Gk.array, list(range(n + 1)), Wp.array, out, rounding, overflow, (n,), workers)
    else:
        if reduction == "mean":
            found = _quotient("nll_loss.backward", _negated(Operand(Gk.array)), max(n, 1), dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        elif Wp is None:
            found = multiply(Operand(Gk.array), -1, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        else:
            found = multiply(_negated(Operand(Gk.array)), Operand(Wp.array), dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        values = (found._single(), found.exact)
    rounded, exact = _placed(*values, samples.picked, shape)
    named = count and reduction == "mean" and Wp is None

    def chain():
        return _nll_backward_model("nll_loss.backward", G, Wp, samples, reduction, shape, fmt, out, rounding, overflow, workers, count)

    return combined("nll_loss.backward", {"grad_input": chained("nll_loss.backward", "g", rounded, exact, chain, hold=not named)})


nll_loss.backward = _nll_loss_backward


def _smoothing(e) -> Fraction:
    """cross_entropy's label smoothing as an exact dyadic in [0, 1]: a number a binary format holds."""
    value = exact_scalar(e)
    if not isinstance(value, (int, FloatValue)) or (isinstance(value, FloatValue) and not value.is_finite):
        raise ValueError(f"cross_entropy's label_smoothing is a real number in [0, 1], got {e!r}")
    found = Fraction(value) if isinstance(value, int) else value.to_fraction()
    if not 0 <= found <= 1:
        raise ValueError(f"cross_entropy's label_smoothing is a number in [0, 1], got {e!r}")
    return found


def _dyadic_pair(q) -> tuple:
    """A dyadic (a ``Fraction`` with a power-of-two denominator, or an int) as the pair (m, e) for the C."""
    q = Fraction(q)
    e = -(q.denominator.bit_length() - 1)
    return (q.numerator, e) if e else (q.numerator, 0)


def _value_tuple(v) -> tuple:
    """A value (a ``FloatValue``, an int, or a dyadic ``Fraction``) as (kind, neg, (m, e)) for the C."""
    if isinstance(v, FloatValue):
        if not v.is_finite:
            return (1 if v.is_infinite else 2, v.negative, (0, 0))
        return (0, v.negative, (-v.significand if v.negative else v.significand, v.exponent))
    return (0, v < 0, _dyadic_pair(v))


def _add_pairs(a: tuple, b: tuple) -> tuple:
    """The exact sum of two dyadic pairs (m, e)."""
    if not a[0]:
        return b
    if not b[0]:
        return a
    e = min(a[1], b[1])
    return (a[0] << (a[1] - e)) + (b[0] << (b[1] - e)), e


class _CrossEntropy:
    """One cross_entropy problem (``proofs/losses.md``, cross_entropy): the input's rows along the class axis, the form
    of its targets (class indexes, ``samples``; or probabilities, ``Q``), the class weights ``W``, the label smoothing
    ``e``, and the output's shape under none."""

    def __init__(self, op: str, X: Operand, target, weight, ignore_index, label_smoothing) -> None:
        from .softmax import _Rows

        fmt = X.array.dtype
        if not X.array.ndim:
            raise ValueError(f"{op}'s input has a class axis, got shape ()")
        self.axis = 0 if X.array.ndim == 1 else 1
        self.R = R = _Rows(X, self.axis)
        self.e = _smoothing(label_smoothing)
        T = operand(target)
        if T.array.dtype.kind == "int":
            self.form, self.samples, self.Q = _native.CE_INDEX, _Samples(op, X.array.shape, T, ignore_index), None
        elif T.array.dtype.kind == "float":
            if T.array.dtype != fmt:
                raise TypeError(f"{op}'s probability targets have the input's format {fmt.name}, got {T.array.dtype.name}")
            if T.array.shape != X.array.shape:
                raise ValueError(f"{op}'s probability targets have the input's shape {X.array.shape}, got {T.array.shape}")
            self.form, self.samples, self.Q = _native.CE_PROBS, None, T
        else:
            raise TypeError(f"{op}'s target holds class indexes (integers) or probabilities (the input's format), got {T.array.dtype.name}")
        self.W = _class_weights(op, weight, fmt, R.k)
        self.out_shape = R.out_shape
        self.fmt = fmt
        x = R.rows.array
        q = None if self.Q is None else R.of(self.Q).array
        w = None if self.W is None else self.W.array
        targets = None if self.samples is None else _pyarray("q", self.samples.targets).tobytes()
        self.problem = (bytes(x.buffer), x.dtype._layout, x.byteorder == "big", R.k, R.outer, self.form, targets,
                        None if q is None else bytes(q.buffer), None if q is None else q.dtype._layout, q is not None and q.byteorder == "big",
                        None if w is None else bytes(w.buffer), None if w is None else w.dtype._layout, w is not None and w.byteorder == "big",
                        _dyadic_pair(self.e))

    def divisor(self, reduction: str):
        """The reduction's divisor D as a value: 1 under none and sum; under mean the count of kept samples, or their
        weights' exact sum by IEEE 754's rules, with class-index targets, and the number of samples N with
        probability targets."""
        if reduction != "mean":
            return 1
        if self.form == _native.CE_PROBS:
            return self.R.outer
        if self.W is None:
            return len(self.samples.kept)
        weights = self.W.array.values()
        return _exact_sum([weights[self.samples.targets[i]] for i in self.samples.kept] or [FloatValue.zero()], Rounding.NEAREST_EVEN)

    def parts(self) -> int:
        return 2 if self.form == _native.CE_INDEX and self.e else 1

    def picked(self) -> tuple:
        """The kept samples' picked positions and their class weights (or None)."""
        n = len(self.samples.kept)
        Wp = None if self.W is None else self.W.take([self.samples.targets[i] for i in self.samples.kept], (n,))
        return self.samples.picked, Wp

    def rows_per_call(self) -> int:
        return max(1, (1 << 13) // max(self.R.k, 1))


def _first_precision(out: Format) -> int:
    """The refinement's first precision, as ``csrc/losses.c`` and ``softmax.c`` start."""
    return max(out.mantissa_bits + 3, 130) + 32


def _ce_reference(op: str, ce: _CrossEntropy, reduction: str, out: Format, rounding, overflow, workers) -> tuple:
    """cross_entropy's reference (``csrc/losses.c``): under none each row decided in the C; under sum and mean the
    rows' partial sums at a precision, added exactly here, and the loss decided from them and the divisor, the
    precision doubling until it is or the cap is reached."""
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    tiles = _native.tiles(ce.R.outer, ce.rows_per_call())
    if reduction == "none":
        calls = [functools.partial(_native.ce_rows_reference, ce.problem, out._layout, *codes, MAX_PRECISION, r0, r1) for r0, r1 in tiles]
        found = _native.run(calls, workers)
        for tile in found:
            if isinstance(tile, int):
                raise ReferenceUnavailableError(f"{op} element {unravel(tile, ce.out_shape)} could not be rounded with certainty within {MAX_PRECISION} bits")
        encodings, flags, midpoints = _native.joined(found, 3) if found else (b"", b"", b"")
        return Array(out, ce.out_shape, encodings), ExactArray._from_storage(ce.out_shape, 1, flags, midpoints)
    D = _value_tuple(ce.divisor(reduction))
    p = _first_precision(out)
    while p <= MAX_PRECISION:
        found = _native.run([functools.partial(_native.ce_partial, ce.problem, r0, r1, p) for r0, r1 in tiles], workers)
        parts = [[0, 0, 0, 0, (0, 0), (0, 0), (0, 0)] for _ in range(ce.parts())]
        for tile in found:
            for q, (nan, pinf, ninf, inexact, E, lo, hi) in zip(parts, tile):
                q[0], q[1], q[2], q[3] = q[0] | nan, q[1] | pinf, q[2] | ninf, q[3] | inexact
                q[4], q[5], q[6] = _add_pairs(q[4], E), _add_pairs(q[5], lo), _add_pairs(q[6], hi)
        got = _native.ce_finish(ce.problem, tuple(tuple(q) for q in parts), D, p, out._layout, *codes)
        if got is not None:
            encoding, flag, midpoint = got
            return Array(out, (), encoding), ExactArray._from_storage((), 1, flag, midpoint)
        p *= 2
    raise ReferenceUnavailableError(f"{op}'s {reduction} could not be rounded with certainty within {MAX_PRECISION} bits")


def _scalars(e: Fraction, classes: int, held: list | None) -> tuple:
    """The smoothing's two scalars: 1 - e and e / C exactly, or with ``held`` (formats) each computed in float64 and
    rounded to each format in turn (``proofs/losses.md``, Held scalars)."""
    if held is None:
        return 1 - e, e / classes
    e64 = float(e)
    return tuple(_held_value(FloatValue.from_float(v), held) for v in (1.0 - e64, e64 / classes))


def _added(s, fmt: Format):
    """The probability form's held ``e / C`` as the CPU's ``add`` reads a Python scalar: rounded on to the tensor's
    format ``fmt`` (its ``mul`` reads one in float32; ``proofs/losses.md``, Held scalars)."""
    return _held_value(FloatValue.from_float(float(s)), [fmt])


def _scaled(op: str, x, s, add: bool = False, workers=None) -> Result:
    """``fl(x s)`` for an exact scalar ``s >= 0`` (a ``Fraction`` no binary format need hold), or with ``add``
    ``fl(x + s)``: per element one exact value rounded as an element of ``multiply`` is, in the compute format and then
    into ``x``'s format, where it is stored (``proofs/losses.md``, cross_entropy, A scalar step), by ``csrc/losses.c``.
    Its bounds come from ``x``'s interval: ``[s lo, s hi]`` (or ``[lo + s, hi + s]``), each end rounded outward to the
    compute format and then to ``x``'s format; at ``s = 0`` an operand that may be an infinity gives NaN. ``x`` may be
    an earlier result."""
    X = operand(x)
    fmt, shape = X.array.dtype, X.array.shape
    s = Fraction(s)
    scalar = ((s.numerator, 0), (s.denominator, 0))
    ovf = _float_codes(fmt, Rounding.NEAREST_EVEN, "ieee")[1]
    tiles = _native.tiles(X.array.size, _TILE << 3)

    def run(native, *arguments, parts: int, workers=None) -> list:
        found = _native.run([functools.partial(native, *arguments, i0, i1) for i0, i1 in tiles], workers)
        return _native.joined(found, parts) if parts > 1 else [b"".join(found)]

    encodings, flags, midpoints = run(_native.loss_scaled_reference, *_data(X.array), *scalar, add, ovf, parts=3, workers=workers) if tiles else [b""] * 3
    rounded = Array(fmt, shape, encodings)

    def tolerance(compute, ulps, flush, standard, workers=None):
        C = compute_format(compute, fmt)
        found = X.bounds(compute, ulps, flush, standard, workers)
        low, high = (X.array, X.array) if found is None else (found.low, found.high)
        marks = None if found is None else bytes(found.flags.buffer)
        lows, highs, flags = (run(_native.loss_scaled_bounds, bytes(low.buffer), low.byteorder == "big", bytes(high.buffer), high.byteorder == "big",
                                  marks, fmt._layout, *scalar, add, C._layout, flush, ovf, parts=3, workers=workers) if tiles else [b""] * 3)
        b = Bounds(Array.zeros(float64, shape), Array(fmt, shape, lows), Array(fmt, shape, highs), Array(uint8, shape, flags))
        return {"output": _widest(rounded, [b], workers)}

    def normal(compute, flush, workers=None):
        C = compute_format(compute, fmt)
        values = X.normal(compute, flush, workers)
        (found,) = run(_native.loss_scaled_normal, *_data(values), *scalar, add, C._layout, flush, ovf, parts=1, workers=workers) if tiles else [b""]
        return {"output": Array(fmt, shape, found)}

    return Result(op, "correctly_rounded", {"output": rounded}, {"output": ExactArray._from_storage(shape, 1, flags, midpoints)}, tolerance, None, normal)


def _ce_model(op: str, X: Operand, ce: _CrossEntropy, reduction: str, out: Format, rounding, overflow, workers, held: list | None = None) -> Result:
    """cross_entropy's chain (``proofs/losses.md``, cross_entropy, The model): ``Z = log_softmax(input)`` along the
    class axis, then nll_loss's steps on Z; with label smoothing ``add(fl(A (1 - e)), fl(B (e / C)))``; with probability
    targets the ``matmul`` call of Z (times q first with class weights) and q, negated, the mean dividing by N. With
    ``held`` the scalars are the held values."""
    from .divide import _negated, divide
    from .elementwise import add
    from .matmul import matmul
    from .moments import mean
    from .reduction import sum as _sum
    from .scatter import _exact_zeros
    from .softmax import log_softmax

    fmt = ce.fmt
    options = dict(rounding=rounding, overflow=overflow, workers=workers)
    Z = operand(log_softmax(X, ce.axis, workers=workers))
    if ce.form == _native.CE_INDEX:
        samples = ce.samples
        picked, Wp = ce.picked()
        n = len(samples.kept)
        P = Z.take(picked, (n,))
        if not ce.e or not ce.R.k:
            # with no classes every sample is ignored, and the second part has no terms
            return _nll_model(op, P, Wp, samples, reduction, out, rounding, overflow, workers)
        s1, s2 = _scalars(ce.e, ce.R.k, held)
        A = _nll_model(op, P, Wp, samples, reduction, fmt, Rounding.NEAREST_EVEN, None, workers)
        rows = Z.take(samples.rows(), (n, ce.R.k))
        b = multiply(_sum(rows, axis=-1, workers=workers), -1, workers=workers) if ce.W is None else matmul(rows, _negated(ce.W), workers=workers)
        if reduction == "none":
            B = b.reshape(samples.shape) if not samples.ignored else None
            if B is None:
                at, ignored = {i: j for j, i in enumerate(samples.kept)}, {i: n + j for j, i in enumerate(samples.ignored)}
                positions = [at[i] if i in at else ignored[i] for i in range(len(samples.targets))]
                B = Result._joined(op, [b, _exact_zeros(op, "output", fmt, (len(samples.ignored),))], positions, samples.shape)
        elif reduction == "sum":
            B = _sum(b, workers=workers)
        elif Wp is None:
            B = mean(b, workers=workers)
        else:
            B = divide(_sum(b, workers=workers), _sum(Wp, workers=workers), workers=workers)
        PA = multiply(A, s1, workers=workers)
        PB = multiply(B, s2, workers=workers) if held is not None else _scaled(op, B, s2, workers=workers)
        return add(PA, PB, dtype=out, **options)
    R, k, outer = ce.R, ce.R.k, ce.R.outer
    rows, q = R.of(Z), R.of(ce.Q)
    if ce.e and k:
        # with no classes there is no target to smooth
        s1, s2 = _scalars(ce.e, k, held)
        q1 = multiply(q, s1, workers=workers)
        q = operand(add(q1, _added(s2, q.array.dtype), workers=workers) if held is not None else _scaled(op, q1, s2, add=True, workers=workers))
    if ce.W is not None:
        terms = operand(multiply(rows, q, workers=workers))
        column = ce.W
    else:
        terms, column = rows, q
    if reduction == "none":
        A = terms.take(range(outer * k), (outer, 1, k))
        B = column.take(range(k), (k, 1)) if column is ce.W else column.take(range(outer * k), (outer, k, 1))
        found = product(op, A, B, out, rounding, overflow, fmt, name="output", workers=workers).reshape(ce.out_shape)
    else:
        A = terms.take(range(outer * k), (1, outer * k))
        B = (column.take([c for _ in range(outer) for c in range(k)], (outer * k, 1)) if column is ce.W
             else column.take(range(outer * k), (outer * k, 1)))
        found = product(op, A, B, out, rounding, overflow, fmt, name="output", workers=workers,
                        divisor=_divisor(outer) if reduction == "mean" else None).reshape(())
    return multiply(found, -1, dtype=out, **options)


@ieee
def cross_entropy(input, target, weight=None, *, ignore_index: int = -100, reduction: str = "mean", label_smoothing=0.0,
                  dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """The cross-entropy of logits, as ``torch.nn.functional.cross_entropy``: ``log_softmax`` of ``input`` along the
    class axis (axis 1, or 0 for an input ``(C,)``), then the negative log-likelihood of the targets.

    ``target`` holds class indexes (integers, ``nll_loss``'s shapes, ``ignore_index`` ignored) or class probabilities
    (the input's shape and format). With class indexes each sample's element is ``-w_t L_t``, L the exact
    log-probabilities; with label smoothing ``e`` (a number in [0, 1]) it is ``(1 - e)`` times that plus ``(e / C)``
    times ``-sum_c w_c L_c``; with probabilities ``-sum_c w_c q'_c L_c`` with ``q' = (1 - e) q + e / C``. ``weight``
    holds the class weights ``(C,)``, in the input's format. ``"mean"`` divides by the count, or the weights' sum, of the
    targets not ignored, and with probabilities by the number of samples.

    The output is the exact value rounded once to ``dtype`` (default: the input's format): one sum of exact
    log-probabilities with exact rational coefficients over the exact divisor, enclosed and refined until its rounding
    is certain (``csrc/losses.c``; ``ReferenceUnavailableError`` if the precision cap is reached first, which negative
    weights or probabilities can cause). A loss of exactly 0 is +0 (-0 rounding toward -inf), and either zero is
    accepted. Non-finite values follow IEEE 754's rules on exact values, each part on its own (a -inf logit at a class
    that is not a term does not reach the loss). Real floating-point inputs only.

    ``tolerance()`` bounds the chain ``Z = log_softmax(input)`` (its model, normal answer, and named method) followed
    by ``nll_loss``'s steps on Z; with label smoothing the second part's sums, the two scalar steps ``A (1 - e)`` and
    ``B (e / C)`` each rounded once, and one ``add``; with probabilities the ``matmul`` call of Z and q (Z times q first
    with class weights), negated, over N under mean. It is measured from this reference and widened to hold it. Kernels
    that round the smoothing scalars first are ``cross_entropy_algorithm(held=...)``. ``input`` may also be an earlier
    result. Proof: ``proofs/losses.md``, cross_entropy.
    """
    return _cross_entropy(input, target, weight, ignore_index, reduction, label_smoothing, dtype, rounding, overflow, workers)


def _cross_entropy(input, target, weight, ignore_index, reduction, label_smoothing, dtype, rounding, overflow, workers, held: list | None = None,
                   count: bool = False) -> Result:
    reduction = _check_reduction("cross_entropy", reduction)
    X, fmt, out = _input("cross_entropy", input, dtype, rounding, overflow)
    ce = _CrossEntropy("cross_entropy", X, target, weight, ignore_index, label_smoothing)
    rounded, exact = _ce_reference("cross_entropy", ce, reduction, out, rounding, overflow, workers)

    def backward(grad, **options):
        return _ce_gradient(X, target, grad, ce.W, ignore_index, reduction, label_smoothing, held=held, count=count, **options)

    def chain():
        return _ce_model("cross_entropy", X, ce, reduction, out, rounding, overflow, workers, held)

    return chained("cross_entropy", "output", rounded, exact, chain, backward, hold=not (held and ce.e))


@ieee
def _cross_entropy_backward(input, target, grad, weight=None, *, ignore_index: int = -100, reduction: str = "mean", label_smoothing=0.0,
                            dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                            workers: int | None = None) -> Result:
    """Gradient of ``cross_entropy(input, target, weight, ...)`` for the output gradient ``grad``.

    ``grad_input`` is ``G_c - P_c sum(G)`` along each sample's classes, with P the exact softmax and ``G_c`` the exact
    gradient of the log-probability ``L_c``: each part's coefficient times ``grad`` over the divisor, added where an
    element is a term of both parts, and 0 where it is no term. It is the exact value rounded once, in the input's
    shape and dtype, in ``log_softmax``'s backward's order of cases (a NaN row gives NaN; rational where the row's kept
    elements are equal or the sum of G is 0; else enclosed and refined). ``tolerance()`` bounds the gradient of Z by the
    forward's stages (``nll_loss``'s backward, the scalar steps on ``grad``, the second part spread to every class,
    one ``add``; times q with probabilities) and then ``log_softmax``'s backward with it as its gradient, measured from
    this reference and widened to hold it. ``grad`` has the output's shape. Proof: ``proofs/losses.md``, The backward.
    """
    return _ce_gradient(input, target, grad, weight, ignore_index, reduction, label_smoothing, dtype=dtype, rounding=rounding, overflow=overflow,
                        workers=workers)


def _ce_gradient(input, target, grad, weight, ignore_index, reduction, label_smoothing, *, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN,
                 overflow=None, workers=None, held: list | None = None, count: bool = False) -> Result:
    from .softmax import log_softmax

    reduction = _check_reduction("cross_entropy", reduction)
    X, fmt, out = _input("cross_entropy", input, dtype, rounding, overflow)
    ce = _CrossEntropy("cross_entropy", X, target, weight, ignore_index, label_smoothing)
    R = ce.R
    G = grad_operand("cross_entropy", grad, ce.out_shape if reduction == "none" else (), fmt)
    per_row = G.array.reshape((R.outer,)) if reduction == "none" else _spread(G, R.outer).array
    D = _value_tuple(ce.divisor(reduction))
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    calls = [functools.partial(_native.ce_grad_reference, ce.problem, *_data(per_row), D, out._layout, *codes, MAX_PRECISION, r0, r1)
             for r0, r1 in _native.tiles(R.outer, ce.rows_per_call())]
    found = _native.run(calls, workers)
    for tile in found:
        if isinstance(tile, int):
            where = tile if R.back is None else list(R.back).index(tile)
            raise ReferenceUnavailableError(f"cross_entropy.backward element {unravel(where, R.shape)} could not be rounded with certainty within "
                                            f"{MAX_PRECISION} bits")
    encodings, flags, midpoints = _native.joined(found, 3) if found else (b"", b"", b"")
    rounded, exact = R.elements(encodings, out), R.entries(flags, midpoints)
    named = bool((held and ce.e) or (count and reduction == "mean" and ce.form == _native.CE_INDEX and ce.W is None))

    def chain():
        GZ = _ce_backward_model("cross_entropy.backward", G, ce, reduction, fmt, rounding, overflow, workers, held, count)
        return log_softmax.backward(X, GZ, ce.axis, dtype=out, rounding=rounding, overflow=overflow, workers=workers)["grad_x"]

    return combined("cross_entropy.backward", {"grad_input": chained("cross_entropy.backward", "g", rounded, exact, chain, hold=not named)})


cross_entropy.backward = _cross_entropy_backward


def _ce_backward_model(op: str, G: Operand, ce: _CrossEntropy, reduction: str, fmt: Format, rounding, overflow, workers, held, count) -> Result:
    """The gradient of Z by the forward's stages after it (``proofs/losses.md``, The backward, The model), in the input's
    shape and format."""
    from .divide import _negated, divide
    from .elementwise import add
    from .moments import _count_quotient, mean
    from .reduction import sum as _sum
    from .scatter import _exact_zeros

    shape = ce.R.shape
    if ce.form == _native.CE_INDEX:
        samples = ce.samples
        picked, Wp = ce.picked()
        if not ce.e or not ce.R.k:
            # with no classes every sample is ignored, and the second part has no terms
            return _nll_backward_model(op, G, Wp, samples, reduction, shape, fmt, fmt, Rounding.NEAREST_EVEN, None, workers, count)
        s1, s2 = _scalars(ce.e, ce.R.k, held)
        gA = operand(multiply(G, s1, workers=workers))
        gB = operand(multiply(G, s2, workers=workers) if held is not None else _scaled(op, G, s2, workers=workers))
        first = _nll_backward_model(op, gA, Wp, samples, reduction, shape, fmt, fmt, Rounding.NEAREST_EVEN, None, workers, count)
        n, k = len(samples.kept), ce.R.k
        if reduction == "none":
            t = gB.take(samples.kept, (n,))
        elif reduction == "sum":
            t = _spread(gB, n)
        elif Wp is not None:
            t = _spread(divide(gB, _sum(Wp, workers=workers), workers=workers), n)
        else:
            t = operand(mean.backward(Operand(Array.zeros(fmt, (n,))), gB, workers=workers)["grad_x"])
        spread = t.take(_native.strided_positions((n, k), (1, 0)), (n, k))
        every = multiply(spread, -1, workers=workers) if ce.W is None else multiply(spread, broadcast_to(_negated(ce.W), (n, k)), workers=workers)
        if not samples.ignored:
            second = every._view(_native.inverse_positions(samples.rows()), shape, None)
        else:
            # the ignored samples' elements are exact zeros, after the kept samples' in the join
            order = samples.rows()
            order.extend(samples.rows(samples.ignored))
            joined = [every.reshape((n * k,)), _exact_zeros(op, "output", fmt, (len(samples.ignored) * k,))]
            second = Result._joined(op, joined, _native.inverse_positions(order), shape)
        return add(first, second, workers=workers)
    R, k, outer = ce.R, ce.R.k, ce.R.outer
    if reduction == "none":
        t = G.take(range(outer), (outer,))
    elif reduction == "sum":
        t = _spread(G, outer)
    else:
        t = _spread(_count_quotient("divide", G, outer, fmt, fmt, Rounding.NEAREST_EVEN, None, workers), outer)
    t = operand(multiply(t, -1, workers=workers)).take(_native.strided_positions((outer, k), (1, 0)), (outer, k))
    q = R.of(ce.Q)
    if ce.e and k:
        # with no classes there is no target to smooth
        s1, s2 = _scalars(ce.e, k, held)
        q1 = multiply(q, s1, workers=workers)
        q = operand(add(q1, _added(s2, q.array.dtype), workers=workers) if held is not None else _scaled(op, q1, s2, add=True, workers=workers))
    if ce.W is not None:
        t = operand(multiply(t, broadcast_to(ce.W, (outer, k)), workers=workers))
    rows = multiply(t, q, workers=workers)
    return rows.reshape(shape) if R.back is None else rows._view(R.back, shape, None)


# ---- the named methods ----


class LossAlgorithm(Algorithm):
    """A named method of a loss (``mse_loss_algorithm``, ``nll_loss_algorithm``, ``cross_entropy_algorithm``): the
    loss's reference, with the bounds of another kernel's chain measured from it and not widened to hold it. The queries
    take the loss's arguments; the ``backward_`` queries take the backward's (``grad`` after the targets, before the
    class weights). No ``run()``."""

    def __init__(self, op: str, name: str, description: str, forward, backward) -> None:
        self.op, self.name, self.description = op, name, description
        self._forward, self._backward = forward, backward

    def _check(self, standard: str, ulps) -> None:
        check_standard(standard)
        check_ulps(ulps)

    def _gradient(self, *args, **options) -> Result:
        """The backward's result: its one gradient where it has one (``grad_input``), else the named gradients."""
        found = self._backward(*args, **options)
        names = list(found._rounded)
        return found[names[0]] if len(names) == 1 else found

    @ieee
    def tolerance(self, *args, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None, **options):
        """Worst-case ``|output - reference|`` per element over this method's finite outputs, as ``Result.tolerance``
        describes; the arguments are the loss's and ``Result.tolerance``'s."""
        self._check(standard, ulps)
        return self._forward(*args, workers=workers, **options).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                         workers=workers)

    @ieee
    def finite_range(self, *args, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None,
                     **options):
        """The lowest and highest finite output per element; the arguments are ``tolerance``'s."""
        self._check(standard, ulps)
        return self._forward(*args, workers=workers, **options).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                            workers=workers)

    @ieee
    def may_be(self, kind: str, *args, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None,
               **options):
        """Where this method may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``); the other arguments are
        ``tolerance``'s."""
        check_kind(kind)
        self._check(standard, ulps)
        return self._forward(*args, workers=workers, **options).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                      workers=workers)

    @ieee
    def covers(self, output, *args, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None,
               **options):
        """Where this method can produce ``output``; the other arguments are ``tolerance``'s."""
        self._check(standard, ulps)
        return self._forward(*args, workers=workers, **options).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                      workers=workers)

    @ieee
    def backward_tolerance(self, *args, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None,
                           **options):
        """Worst-case ``|output - reference|`` per gradient element over this method's backward (per gradient, named, for
        ``mse_loss``'s two); the arguments are the backward's and ``Result.tolerance``'s."""
        self._check(standard, ulps)
        return self._gradient(*args, workers=workers, **options).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                          workers=workers)

    @ieee
    def backward_finite_range(self, *args, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                              workers: int | None = None, **options):
        """The lowest and highest finite gradient per element; the arguments are ``backward_tolerance``'s."""
        self._check(standard, ulps)
        return self._gradient(*args, workers=workers, **options).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                             workers=workers)

    @ieee
    def backward_may_be(self, kind: str, *args, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                        workers: int | None = None, **options):
        """Where the gradient may be ``kind``; the other arguments are ``backward_tolerance``'s."""
        check_kind(kind)
        self._check(standard, ulps)
        return self._gradient(*args, workers=workers, **options).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                       workers=workers)

    @ieee
    def backward_covers(self, output, *args, compute=None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                        workers: int | None = None, **options):
        """Where the gradient can be ``output``; the other arguments are ``backward_tolerance``'s."""
        self._check(standard, ulps)
        return self._gradient(*args, workers=workers, **options).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard,
                                                                       workers=workers)


def _held_formats(name: str, held) -> tuple:
    """``held`` as given and its formats, each floating-point (``held_steps``)."""
    found, steps = held_steps(name, held, ())
    if any(f.kind != "float" for f in steps):
        raise TypeError(f"{name} holds a scalar in a real floating-point format, got {held!r}")
    return found, steps


def mse_loss_algorithm(*, held) -> LossAlgorithm:
    """``mse_loss`` whose backward under mean computes the norm 2 / n in float64 and rounds it to ``held``, a format or
    a sequence of formats in turn, before ``t = multiply(d, h)`` and ``multiply(t, grad)``: PyTorch's CPU and CUDA
    kernels, ``held="float16"`` for float16 on the ARM CPUs, ``held=("float32", <dtype>)`` for float16 on x86 and CUDA
    and for every bfloat16, and the dtype for float32 and float64. Its bounds are measured from ``mse_loss``'s
    backward reference, with the exact 2 / n, and need not hold it; with D = 1 it is the default. The forward is
    ``mse_loss``'s. Proof: ``proofs/losses.md``, mse_loss_algorithm(held=...)."""
    found, steps = _held_formats("mse_loss_algorithm", held)

    def backward(input, target, grad, *, reduction="mean", dtype=None, rounding=Rounding.NEAREST_EVEN, overflow=None, workers=None):
        return _mse_gradients(input, target, grad, reduction, dtype, rounding, overflow, workers, held=steps)

    return LossAlgorithm("mse_loss", "mse_loss_held_norm", f"mse_loss's backward with the norm 2 / n rounded to {held_targets(steps)}", mse_loss,
                         backward)


def nll_loss_algorithm(*, count: str) -> LossAlgorithm:
    """``nll_loss`` whose backward under unweighted mean divides ``grad`` by the count of the targets not ignored as the
    tensor's format F reads it: ``fl_F(fl_32(n))`` in float16 and bfloat16 and ``fl_F(n)`` otherwise, as PyTorch's CPU
    and CUDA kernels store it (bfloat16 reads n = 257 as 256). ``count="format"``. Its bounds are measured from
    ``nll_loss``'s backward reference and need not hold it; elsewhere it is the default. The forward is ``nll_loss``'s.
    Proof: ``proofs/losses.md``, The backward."""
    if count != "format":
        raise ValueError(f"nll_loss_algorithm takes its method, count=\"format\", got {count!r}")

    def backward(input, target, grad, weight=None, *, ignore_index=-100, reduction="mean", dtype=None, rounding=Rounding.NEAREST_EVEN, overflow=None,
                 workers=None):
        return _nll_gradient(input, target, grad, weight, ignore_index, reduction, dtype, rounding, overflow, workers, count=True)

    return LossAlgorithm("nll_loss", "nll_loss_count_format", "nll_loss's backward dividing by the count rounded to the tensor's format", nll_loss,
                         backward)


def cross_entropy_algorithm(*, held=None, count: str | None = None) -> LossAlgorithm:
    """``cross_entropy`` by a kernel that computes the label smoothing's scalars ``1 - e`` and ``e / C`` in float64 and
    rounds them to ``held``, a format or a sequence of formats in turn, in every scalar step of the forward and the
    backward (PyTorch's CPUs: ``held="float32"`` for float16, bfloat16, and float32 tensors, ``held="float64"`` for
    float64, with ``compute=`` the dtype for the 16-bit ones; the probability form's ``+ e / C``, which the CPU's ``add``
    reads in the tensor's format, takes the held value rounded on to it), and with ``count="format"`` whose backward divides the nll part's gradient by the count as the tensor's
    format reads it, as ``nll_loss_algorithm(count="format")``. At least one of the two. Its bounds are measured from
    ``cross_entropy``'s reference, with e as given, and need not hold it; without label smoothing ``held`` changes
    nothing. Proof: ``proofs/losses.md``, cross_entropy, Held scalars."""
    if held is None and count is None:
        raise ValueError("cross_entropy_algorithm takes held, count, or both")
    if count is not None and count != "format":
        raise ValueError(f"cross_entropy_algorithm's count is \"format\", got {count!r}")
    steps = None if held is None else _held_formats("cross_entropy_algorithm", held)[1]
    counted = count is not None

    def forward(input, target, weight=None, *, ignore_index=-100, reduction="mean", label_smoothing=0.0, dtype=None, rounding=Rounding.NEAREST_EVEN,
                overflow=None, workers=None):
        return _cross_entropy(input, target, weight, ignore_index, reduction, label_smoothing, dtype, rounding, overflow, workers, held=steps,
                              count=counted)

    def backward(input, target, grad, weight=None, *, ignore_index=-100, reduction="mean", label_smoothing=0.0, dtype=None,
                 rounding=Rounding.NEAREST_EVEN, overflow=None, workers=None):
        return _ce_gradient(input, target, grad, weight, ignore_index, reduction, label_smoothing, dtype=dtype, rounding=rounding, overflow=overflow,
                            workers=workers, held=steps, count=counted)

    parts = ([f"the smoothing scalars rounded to {held_targets(steps)}"] if steps else []) + (["the count read in the tensor's format"] if counted else [])
    name = "cross_entropy" + ("_held_scalars" if steps else "") + ("_count_format" if counted else "")
    return LossAlgorithm("cross_entropy", name, f"cross_entropy with {' and '.join(parts)}", forward, backward)


__all__ = ["l1_loss", "mse_loss", "nll_loss", "cross_entropy", "mse_loss_algorithm", "nll_loss_algorithm", "cross_entropy_algorithm", "LossAlgorithm"]
