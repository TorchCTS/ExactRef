"""The selecting and counting reductions and scans (categories ``reduction.extrema``, ``reduction.logical``,
``reduction.arithmetic``, and ``scan.cumulative``): ``max``, ``min``, ``peak_to_peak``, ``cumulative_max``,
``cumulative_min``, ``all``, ``any``, and ``count_nonzero``, with ``max_algorithm`` and ``min_algorithm``.

Each output element is one of its set's elements (the largest or the smallest), a bool, or a count, so nothing is
rounded: the reference is that value, and with an earlier result as input the bounds are the image of its boxes
(``proofs/extrema.md``, ``proofs/logical_reduction.md``; ``_image.reduced``). ``peak_to_peak`` is ``subtract`` of the
maximum and the minimum. A gradient selects: each output's ``grad`` goes to the element its rule picks among ties
(split evenly for a full ``max`` or ``min``), and an element picked by several outputs receives their sum, one exact
sum rounded once with ``sum``'s model (``_selection_gradient``, which ``pooling.py`` shares).
"""

from __future__ import annotations

import builtins
import math
from array import array as _pyarray

from .. import _native
from .._array import Array
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..formats import Format, Rounding, bool_, float32, float64, int64, uint8
from ..exact import array_entries
from ..result import Bounds, Result, exact_bounds
from ..values import FloatValue
from . import _image as im
from ._operands import Operand, concatenated, grad_operand, operand
from ._product_core import combined
from ._rounding import encode_options, output_format
from .any_of import _widest
from .reduction import _axes, _reduction_groups
from .reduction import sum as _sum
from .softmax import RowAlgorithm

for _key in ("max", "min", "cumulative_max", "cumulative_min"):
    register(OpSpec(_key, boundaries={}, guarantee="exact"))
for _key in ("max", "min"):
    register(
        OpSpec(
            f"{_key}.backward",
            boundaries={"grad_x": Uses("sum", "grad at the selected element (grad / k at each of k ties for a full reduction), +0 elsewhere")},
            guarantee="correctly_rounded",
            limitations=(NO_INTEGER_GRADIENT,
                         "PyTorch's amax and amin over an axis split grad over the ties, where this rule gives it to the first: "
                         f"{_key}_algorithm(ties=\"split\")"),
        )
    )
for _key in ("cumulative_max", "cumulative_min"):
    register(
        OpSpec(
            f"{_key}.backward",
            boundaries={"grad_x": Uses("sum", "each output's grad at the latest element attaining its running value, summed per element")},
            guarantee="correctly_rounded",
            limitations=(NO_INTEGER_GRADIENT, "PyTorch's CPU scatter_add accumulates a 16-bit gradient in float32, the default; CUDA's atomic "
                         "scatter_add adds in the dtype in any order: tolerance(compute=dtype, standard=\"any_order\")"),
        )
    )
for _key in ("all", "any", "count_nonzero"):
    register(OpSpec(_key, boundaries={}, guarantee="exact"))
register(OpSpec("peak_to_peak", boundaries={"difference": Uses("subtract", "the maximum less the minimum")}, guarantee="correctly_rounded"))
register(
    OpSpec(
        "peak_to_peak.backward",
        boundaries={"grad_x": Uses("add", "max's gradient of grad plus min's of -grad")},
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _sets(shape: tuple, axis, keepdims: bool) -> tuple:
    """The sets of a reduction of ``shape`` over ``axis``: (positions as an ``array("q")``, the number of sets, their
    width, the output's shape); a set of no element is one slot of -1."""
    axes = _axes(axis, len(shape))
    positions, outer, k, out_shape = _reduction_groups(shape, axes, keepdims)
    if isinstance(positions, range):
        positions = _native.strided_positions((len(positions),), (1,))
    if k == 0:
        positions, k = _pyarray("q", [-1] * outer), 1
    return positions, outer, k, out_shape


def _real_input(op: str, x) -> Operand:
    X = operand(x)
    if X.array.dtype.kind == "complex":
        raise TypeError(f"{op} takes real, integer, or bool inputs, got {X.array.dtype.name}")
    return X


def _reduce(op: str, code: int, x, axis, keepdims: bool, out, workers, backward) -> Result:
    X = _real_input(op, x)
    positions, _, k, out_shape = _sets(X.array.shape, axis, keepdims)
    if not X.array.size:
        X = Operand(Array.zeros(X.array.dtype, (1,)))  # no set reads an element: one stands in for the C
    return im.reduced(op, code, X, positions, k, out_shape, out=X.array.dtype if out is None else out, workers=workers, backward=backward)


@ieee
def max(x, axis=None, *, keepdims: bool = False, workers: int | None = None) -> Result:
    """The largest element over ``axis`` (None: every dimension; an int or a tuple of ints), keeping the reduced
    dimensions as 1 with ``keepdims`` (``torch.amax``, ``torch.max``'s values).

    Each output is the largest element of its set, compared as real numbers extended by the infinities, with nothing
    rounded: NaN where the set holds one, and +0 where the largest are zeros of both signs, with either zero covered.
    Integers are compared as integers and bools as 0 and 1. Over no element it raises ValueError, as PyTorch does.
    ``x`` may also be an earlier result: the bounds run from the largest lower end to the largest upper end of the
    set's boxes. With ``flush_to_zero`` a value below the format's normal range may read as a zero of its sign, and
    any element that reads as zero may be returned where the largest reading is a zero. Proof: ``proofs/extrema.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _max_backward(source, grad, axis, keepdims=keepdims, **options)

    return _reduce("max", im.MAX, x, axis, keepdims, None, workers, backward)


@ieee
def min(x, axis=None, *, keepdims: bool = False, workers: int | None = None) -> Result:
    """The smallest element over ``axis`` (``torch.amin``, ``torch.min``'s values): ``max`` mirrored, -0 where the
    smallest are zeros of both signs. Proof: ``proofs/extrema.md``."""
    source = operand(x)

    def backward(grad, **options):
        return _min_backward(source, grad, axis, keepdims=keepdims, **options)

    return _reduce("min", im.MIN, x, axis, keepdims, None, workers, backward)


def _count_divisor(k: int, fmt: Format) -> FloatValue:
    """The count of ties k as ``tie_count="format"`` reads it: rounded to ``fmt``, through float32 first for a format
    narrower than float32 (CUDA's int64-to-16-bit conversion)."""
    return im._reading(FloatValue("finite", False, k, 0), fmt, (float32, fmt) if fmt.precision < float32.precision else None)


def _extreme_backward(op: str, code: int, x, grad, axis, keepdims: bool, dtype, rounding, overflow, workers, tie_count: str | None = None,
                      ties: str | None = None) -> Result:
    X = _real_input(op, x)
    fmt = X.array.dtype
    positions, _, k, out_shape = _sets(X.array.shape, axis, keepdims)
    G = grad_operand(op, grad, out_shape, fmt)
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)
    rule = im.RULE_SPLIT if axis is None else im.RULE_FIRST
    inner = _selection_gradient(f"{op}.backward", code, rule, X, G, positions, k, out, rounding, overflow, workers,
                                count_format=fmt if tie_count == "format" else None, method_rule=im.RULE_SPLIT if ties == "split" else None)
    return combined(f"{op}.backward", {"grad_x": inner})


@ieee
def _max_backward(x, grad, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                  overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``max(x, axis, keepdims=keepdims)`` for the output gradient ``grad``, in ``x``'s shape and dtype.

    With no ``axis`` (a full maximum) ``grad`` is split evenly over the k tied largest elements (the NaN ones where the
    result is NaN): each receives ``grad / k``, the exact quotient rounded once, as PyTorch's ``amax`` and full ``max``
    give it. Over an ``axis`` the whole ``grad`` of each output goes to the first largest element, the one with the
    lowest index (the first NaN where there is one), as ``torch.max(x, dim)`` gives it. Every other element is +0
    (both zeros covered where PyTorch multiplies a mask by a negative ``grad``). ``grad`` must have the output's shape.

    ``x`` and ``grad`` may also be earlier results. Where the boxes of ``x`` leave the choice open, an element whose
    upper end reaches the largest lower end of its set may receive any share from 0 to ``grad``, and the others 0; an
    element that alone reaches it receives ``grad``, where no element of the set may be NaN or read as a zero.
    ``max_algorithm(tie_count="format")`` describes CUDA's full maximum, which divides by the count rounded to the
    dtype, and ``max_algorithm(ties="split")`` PyTorch's ``amax`` over an axis, which splits ``grad`` over the ties.
    Proof: ``proofs/extrema.md``, Backward.
    """
    return _extreme_backward("max", im.MAX, x, grad, axis, keepdims, dtype, rounding, overflow, workers)


@ieee
def _min_backward(x, grad, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                  overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``min(x, axis, keepdims=keepdims)``: ``max.backward`` mirrored. Proof: ``proofs/extrema.md``."""
    return _extreme_backward("min", im.MIN, x, grad, axis, keepdims, dtype, rounding, overflow, workers)


max.backward = _max_backward
min.backward = _min_backward


def _zero(op: str, out: Format) -> Result:
    """One exact +0 of ``out``: the element that receives no gradient."""
    from .scatter import _exact_zeros

    return _exact_zeros(op, "output", out, (1,))


def _either_condition(kinds: bytes, mays: bytes) -> Operand:
    """Per pair, whether its element receives its output's gradient, as a bool operand: the reference's choice (kind
    nonzero), and "either" where the boxes leave it open (may 3)."""
    count = len(kinds)
    value = Array(bool_, (count,), bytes(kinds).translate(bytes(builtins.min(b, 1) for b in range(256))))
    low = Array(bool_, (count,), bytes(mays).translate(bytes(1 if b == 1 else 0 for b in range(256))))
    high = Array(bool_, (count,), b"\x01" * count)
    bounds = Bounds(Array.zeros(float64, (count,)), low, high, Array.zeros(uint8, (count,)))

    def found(compute, ulps, flush, standard, workers=None):
        return bounds

    def normal(compute, flush, workers=None):
        return value

    return Operand(value, found, normal, earlier=True)


def _built(op: str, pairs: tuple, G: Operand, size: int, shape: tuple, out: Format, rounding, overflow, workers, divisor=None) -> Result:
    """The gradient over ``size`` elements in ``shape`` from ``receiver_pairs``' pairs, ``G`` the output gradients in
    output order: per pair its term (``grad`` moved, or for a split ``grad / divisor(k)``, k its set's count, one
    quotient call per count, where the pair is the reference's; else ``grad`` or +0 by its condition, the hull of both
    where the boxes leave it open), and per element the sum of its terms in output order, one ``sum`` call per number of
    terms, an element with none an exact +0."""
    outs, ats, kinds, mays, ties = pairs
    count = len(outs)
    gfmt = G.array.dtype
    moved = G.take(outs, (count,))
    zero = Operand(Array.zeros(gfmt, (1,)))
    if divisor is None:
        if mays.count(1) == count:
            terms = moved
        else:
            terms = operand(im.apply(op, im.WHERE, [_either_condition(kinds, mays), moved, zero], gfmt, (count,), base=gfmt, workers=workers))
    else:
        # a split: the reference's pairs by their sets' counts, then those the boxes leave open, each part in out
        point = [i for i in range(count) if mays[i] == 1]
        counts = {}
        for i in point:
            counts.setdefault(ties[outs[i]], []).append(i)
        rest = [i for i in range(count) if mays[i] != 1]
        if len(set(ats)) == count:
            # each element takes at most one term (a split's sets do not overlap): the quotients' results themselves
            # joined, so each element's exact entry is grad / k, not its rounding
            sources, places, at_of, start = [_zero(op, out)], [0] * size, {}, 1
            for k, at in sorted(counts.items()):
                sources.append(_quotient(op, moved.take(at, (len(at),)), divisor(k), out, rounding, overflow, workers))
                at_of.update((i, j) for j, i in enumerate(at, start=start))
                start += len(at)
            if rest:
                condition = _either_condition(bytes(kinds[i] for i in rest), bytes(mays[i] for i in rest))
                sources.append(im.apply(op, im.WHERE, [condition, moved.take(rest, (len(rest),)), zero], out, (len(rest),), base=gfmt,
                                        rounding=rounding, overflow=overflow, workers=workers))
                at_of.update((i, j) for j, i in enumerate(rest, start=start))
            for i in range(count):
                places[ats[i]] = at_of[i]
            return Result._joined(op, sources, places, shape)
        parts, order = None, []
        for k, at in sorted(counts.items()):
            part = operand(_quotient(op, moved.take(at, (len(at),)), divisor(k), out, rounding, overflow, workers))
            parts, order = part if parts is None else concatenated(parts, part), order + at
        if rest:
            condition = _either_condition(bytes(kinds[i] for i in rest), bytes(mays[i] for i in rest))
            part = operand(im.apply(op, im.WHERE, [condition, moved.take(rest, (len(rest),)), zero], out, (len(rest),), base=gfmt, rounding=rounding,
                                    overflow=overflow, workers=workers))
            parts, order = part if parts is None else concatenated(parts, part), order + rest
        if order == list(range(count)):
            terms = parts
        else:
            slot = [0] * count
            for j, i in enumerate(order):
                slot[i] = j
            terms = parts.take(slot, (count,))
    order, places, counts = im.pair_groups(ats, size)
    sources, start = [_zero(op, out)], 0
    for c, n in enumerate(counts):
        if c == 0 or not n:
            continue
        part = order[start : start + n * c]
        start += n * c
        if c == 1 and terms.array.dtype == out:
            sources.append(_moved(op, terms.take(part, (n,))))  # one term: the move itself
        else:
            sources.append(_sum(terms.take(part, (n, c)), axis=-1, dtype=out, rounding=rounding, overflow=overflow, workers=workers))
    return Result._joined(op, sources, places, shape)


def _moved(op: str, T: Operand) -> Result:
    """An operand's values moved to their elements, as a result: its values exact, its bounds and normal answer its own."""
    values = T.array

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {"output": T.bounds(compute, ulps, flush, standard, workers) if T.uncertain else exact_bounds(values)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"output": T.normal(compute, flush, workers)}

    return Result(op, "exact", {"output": values}, {"output": lambda: array_entries(values)}, tolerance, None, normal)


def _quotient(op: str, moved: Operand, k, out: Format, rounding, overflow, workers) -> Result:
    from .divide import _quotient as quotient

    return quotient(op, moved, k, dtype=out, rounding=rounding, overflow=overflow, workers=workers)


def _selection_gradient(op: str, code: int, rule: int, X: Operand, G: Operand, positions, width: int, out: Format, rounding, overflow, workers, *,
                        scan: bool = False, count_format: Format | None = None, method_rule: int | None = None) -> Result:
    """The gradient of a selection (``extrema.md``, Backward): ``G`` the output gradients in output order, the sets
    ``positions`` of ``width`` (``reduced``'s layout), ``rule`` the choice among ties (``scan``: the latest). The
    reference is per element the exact sum of what its outputs send it, rounded once (``grad / k`` for a split); the
    bounds are those of the terms over the boxes of ``X`` summed with ``sum``'s model, measured from the reference. A
    named method's bounds are measured from the reference without being widened to hold it: with ``count_format``
    (``tie_count="format"``) a split divides by the count as that format reads it, and with ``method_rule``
    (``ties="split"``: ``RULE_SPLIT``) the bounds and the normal answer choose among ties by that rule."""
    shape = X.array.shape
    size = X.array.size
    own = rule if method_rule is None else method_rule  # the rule of the bounds and the normal answer
    named = count_format is not None or method_rule is not None
    exact_x = not X.uncertain

    def divisor_of(by: int, held: bool):
        if by != im.RULE_SPLIT or scan:
            return None
        return (lambda k: _count_divisor(k, count_format)) if held else (lambda k: k)

    def pairs(by: int, compute=None, ulps=None, flush=False, standard="normal", workers=None, boxes=False, readings=False):
        return im.receiver_pairs(code, by, X, positions, width, scan=scan, compute=compute, ulps=ulps, flush=flush, standard=standard, boxes=boxes,
                                 readings=readings, workers=workers)

    def built(found, by: int, held: bool) -> Result:
        return _built(op, found, G, size, shape, out, rounding, overflow, workers, divisor_of(by, held))

    chosen = pairs(rule, workers=workers)
    reference = built(chosen, rule, False)
    rounded = reference._single()
    held = count_format is not None
    method = reference if not named else built(chosen if own == rule else pairs(own, workers=workers), own, held)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        if exact_x and not flush:
            structure = method
        else:
            structure = built(pairs(own, compute, ulps, flush, standard, workers, boxes=True), own, held)
        found = structure._bounds_of(compute, ulps, flush, standard, workers)
        if structure is reference:
            return {"output": found}
        return {"output": _widest(rounded, [found], workers, hold=not named)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if exact_x and not flush:
            return {"output": method.normal(compute, flush_to_zero=flush, workers=workers)}
        found = built(pairs(own, compute, None, flush, "normal", workers, readings=True), own, held)
        return {"output": found.normal(compute, flush_to_zero=flush, workers=workers)}

    return Result(op, "correctly_rounded", {"output": rounded}, {"output": reference._exact_entry("output")}, tolerance, None, normal)


class ExtremaAlgorithm(RowAlgorithm):
    """A named algorithm of ``max`` or ``min``'s backward; its forward is the operation's. ``tie_count="format"``, for a
    full reduction (no axis): a kernel that first rounds the count k of tied elements to the tensor's format F (through
    float32 for float16 and bfloat16, as CUDA's conversion from int64 goes) and gives each tied element ``grad / k'``,
    rounded once; where F holds k it is the default. ``ties="split"``, over an axis: ``grad`` split evenly over each
    slice's k tied elements, ``grad / k`` rounded once, as PyTorch's ``amax`` and ``amin`` give it (over every dimension
    it is the default). Its bounds are measured from the operation's reference and need not hold it. The queries take
    ``x`` (and ``grad``), ``axis``, and ``keepdims`` as the operation does. No ``run()``."""

    def __init__(self, op: str, method: str) -> None:
        self.op = op
        self.method = method
        self.ulps = None
        self.name = f"{op}_{method}"
        self.description = (f"a full {op} whose backward divides grad by the count of ties rounded to the tensor's format" if method == "tie_count_format"
                            else f"{op} whose backward splits grad evenly over each slice's tied elements")

    def _forward(self, x, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        if dtype is not None:
            raise TypeError(f"{self.op} takes no dtype")
        return (max if self.op == "max" else min)(x, axis, keepdims=keepdims, workers=workers)

    def _backward(self, x, grad, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        code = im.MAX if self.op == "max" else im.MIN
        if self.method == "tie_count_format":
            if axis is not None:
                raise ValueError(f"{self.name} describes a full {self.op}: it takes no axis")
            return _extreme_backward(self.op, code, x, grad, None, keepdims, dtype, rounding, overflow, workers, tie_count="format")
        return _extreme_backward(self.op, code, x, grad, axis, keepdims, dtype, rounding, overflow, workers, ties="split")


def _algorithm(op: str, tie_count, ties) -> ExtremaAlgorithm:
    if (tie_count, ties) == ("format", None):
        return ExtremaAlgorithm(op, "tie_count_format")
    if (tie_count, ties) == (None, "split"):
        return ExtremaAlgorithm(op, "ties_split")
    raise ValueError(f"{op}_algorithm takes one method, tie_count=\"format\" or ties=\"split\", got tie_count={tie_count!r}, ties={ties!r}")


def max_algorithm(*, tie_count: str | None = None, ties: str | None = None) -> ExtremaAlgorithm:
    """A named algorithm of ``max``'s backward. ``tie_count="format"``: a full ``max`` whose backward divides ``grad`` by
    the count of tied largest elements rounded to the tensor's format, through float32 for float16 and bfloat16, as
    PyTorch's CUDA kernel does (bfloat16, 2,759 ties: ``grad / 2752``). ``ties="split"``: over an axis, ``grad`` split
    evenly over each slice's tied largest elements, as PyTorch's ``amax`` gives it (``torch.max(x, dim)`` gives it all
    to the first, the default). Proof: ``proofs/extrema.md``."""
    return _algorithm("max", tie_count, ties)


def min_algorithm(*, tie_count: str | None = None, ties: str | None = None) -> ExtremaAlgorithm:
    """A named algorithm of ``min``'s backward: ``max_algorithm``'s ``tie_count="format"`` and ``ties="split"`` for the
    smallest elements (``ties="split"`` is PyTorch's ``amin``). Proof: ``proofs/extrema.md``."""
    return _algorithm("min", tie_count, ties)


@ieee
def peak_to_peak(x, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                 overflow: str | None = None, workers: int | None = None) -> Result:
    """The maximum less the minimum over ``axis`` (``numpy.ptp``): ``subtract(max(x, axis), min(x, axis))``, the exact
    difference of two of the set's elements rounded once to ``dtype``, with ``subtract``'s tolerance, normal answer,
    special values (NaN where the set holds one; infinities of one sign give NaN), and integer overflow (wrapping, as
    NumPy's). ``x`` may also be an earlier result: the maximum's and the minimum's bounds then enter the subtraction as
    earlier results. Proof: ``proofs/extrema.md``."""
    from .elementwise import subtract

    source = operand(x)
    M = max(x, axis, keepdims=keepdims, workers=workers)
    m = min(x, axis, keepdims=keepdims, workers=workers)
    found = subtract(M, m, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)

    def backward(grad, **options):
        return _peak_to_peak_backward(source, grad, axis, keepdims=keepdims, **options)

    from ._product_core import renamed

    return renamed(found, "peak_to_peak", backward)


@ieee
def _peak_to_peak_backward(x, grad, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None,
                           rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``peak_to_peak(x, axis)``: ``subtract``'s backward (``grad`` to the maximum, ``-grad`` to the
    minimum), then ``max``'s and ``min``'s backwards, added: one ``add`` of the two gradients, each element's exact sum
    rounded once (at most one is nonzero, or they are ``grad`` and ``-grad`` at an element that is both). Proof:
    ``proofs/extrema.md``."""
    from .elementwise import _subtract_backward, add

    X = _real_input("peak_to_peak", x)
    options = dict(dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)
    M = max(X, axis, keepdims=keepdims, workers=workers)
    m = min(X, axis, keepdims=keepdims, workers=workers)
    parts = _subtract_backward(M, m, grad, workers=workers)
    upper = _max_backward(X, parts["grad_x"], axis, keepdims=keepdims, **options)["grad_x"]
    lower = _min_backward(X, parts["grad_y"], axis, keepdims=keepdims, **options)["grad_x"]
    return combined("peak_to_peak.backward", {"grad_x": add(upper, lower, **options)})


peak_to_peak.backward = _peak_to_peak_backward


def _lines(shape: tuple, axis: int) -> tuple:
    """The positions of ``shape``'s elements line by line along ``axis`` (``reduced``'s scan rows), and for each element
    its place among them."""
    n = shape[axis]
    A, B = math.prod(shape[:axis]), math.prod(shape[axis + 1 :])
    return _native.strided_positions((A, B, n), (n * B, 1, B)), _native.strided_positions((A, n, B), (B * n, 1, n))


def _scan_axis(op: str, X: Operand, axis) -> int:
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError(f"axis must be an int, got {type(axis).__name__}")
    ndim = X.array.ndim
    if not -builtins.max(ndim, 1) <= axis < builtins.max(ndim, 1):
        raise ValueError(f"axis {axis} is out of range for {ndim} dimensions")
    return axis % ndim if ndim else 0


def _cumulative(op: str, code: int, x, axis: int, workers, backward) -> Result:
    X = _real_input(op, x)
    shape = X.array.shape
    axis = _scan_axis(op, X, axis)
    lined_shape = shape if shape else (1,)
    if not X.array.size:
        return im.reduced(op, code, X, [], 1, shape, out=X.array.dtype, scan=True, workers=workers, backward=backward)
    positions, back = _lines(lined_shape, axis)
    n = lined_shape[axis]
    found = im.reduced(op, code, X, positions, n, (X.array.size,), out=X.array.dtype, scan=True, workers=workers)
    return found._view(back, shape, backward)


@ieee
def cumulative_max(x, axis: int = -1, *, workers: int | None = None) -> Result:
    """The running maximum along ``axis``: element ``i`` of each line is the largest of its elements 0 to ``i``
    (``torch.cummax``'s values), in ``x``'s shape. Each is ``max`` of that prefix, nothing rounded: NaN from the first
    NaN on, +0 where the largest are zeros of both signs (either zero covered). ``x`` may also be an earlier result,
    with ``max``'s bounds per prefix. Proof: ``proofs/extrema.md``."""
    source = operand(x)

    def backward(grad, **options):
        return _cumulative_max_backward(source, grad, axis, **options)

    return _cumulative("cumulative_max", im.MAX, x, axis, workers, backward)


@ieee
def cumulative_min(x, axis: int = -1, *, workers: int | None = None) -> Result:
    """The running minimum along ``axis`` (``torch.cummin``'s values): ``cumulative_max`` mirrored, -0 where the
    smallest are zeros of both signs. Proof: ``proofs/extrema.md``."""
    source = operand(x)

    def backward(grad, **options):
        return _cumulative_min_backward(source, grad, axis, **options)

    return _cumulative("cumulative_min", im.MIN, x, axis, workers, backward)


def _cumulative_backward(op: str, code: int, x, grad, axis, dtype, rounding, overflow, workers) -> Result:
    X = _real_input(op, x)
    fmt = X.array.dtype
    shape = X.array.shape
    G = grad_operand(op, grad, shape, fmt)
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)
    axis = _scan_axis(op, X, axis)
    lined_shape = shape if shape else (1,)
    if not X.array.size:
        from .scatter import _exact_zeros

        return combined(f"{op}.backward", {"grad_x": _exact_zeros(f"{op}.backward", "output", out, shape)})
    positions, _ = _lines(lined_shape, axis)
    n = lined_shape[axis]
    inner = _selection_gradient(f"{op}.backward", code, im.RULE_FIRST, X, G.take(positions, (X.array.size,)), positions, n, out, rounding, overflow,
                                workers, scan=True)
    return combined(f"{op}.backward", {"grad_x": inner})


@ieee
def _cumulative_max_backward(x, grad, axis: int = -1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                             overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``cumulative_max(x, axis)`` for the output gradient ``grad`` (``x``'s shape): each output's ``grad``
    goes to the latest element so far that attains its running value (from the first NaN on, to the latest NaN), as
    PyTorch's ``cummaxmin_backward`` sends it, and an element receives the sum of what its outputs send, the exact sum
    rounded once, with ``sum``'s model in output order. The CPU's ``scatter_add`` accumulates a 16-bit gradient in
    float32, which the default holds; CUDA's atomic ``scatter_add`` adds in any order in the dtype:
    ``standard="any_order"``, with ``compute=<the dtype>`` for a 16-bit gradient. ``x`` and ``grad`` may also be earlier
    results, with ``max.backward``'s rule over the boxes per prefix. Proof: ``proofs/extrema.md``, Backward."""
    return _cumulative_backward("cumulative_max", im.MAX, x, grad, axis, dtype, rounding, overflow, workers)


@ieee
def _cumulative_min_backward(x, grad, axis: int = -1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                             overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``cumulative_min(x, axis)``: ``cumulative_max.backward`` mirrored. Proof: ``proofs/extrema.md``."""
    return _cumulative_backward("cumulative_min", im.MIN, x, grad, axis, dtype, rounding, overflow, workers)


cumulative_max.backward = _cumulative_max_backward
cumulative_min.backward = _cumulative_min_backward


@ieee
def all(x, axis=None, *, keepdims: bool = False, workers: int | None = None) -> Result:
    """Whether every element over ``axis`` is true, as a bool (``torch.all``, which gives bool for every input but
    uint8): an element is true where it is nonzero, NaN and the infinities included, and false at +0, -0, and 0.
    Over no element it is true. ``x`` may also be an earlier result: an element whose box holds 0 and other values may
    be either, and the bounds run from the value with only the elements that must be true to the value with every one
    that may be. With ``flush_to_zero`` a value below the format's normal range may read as zero. No backward. Proof:
    ``proofs/logical_reduction.md``."""
    return _reduce("all", im.ALL, x, axis, keepdims, bool_, workers, None)


@ieee
def any(x, axis=None, *, keepdims: bool = False, workers: int | None = None) -> Result:
    """Whether some element over ``axis`` is true, as a bool (``torch.any``): ``all``'s truth values and bounds; over
    no element it is false. No backward. Proof: ``proofs/logical_reduction.md``."""
    return _reduce("any", im.ANY, x, axis, keepdims, bool_, workers, None)


@ieee
def count_nonzero(x, axis=None, *, keepdims: bool = False, workers: int | None = None) -> Result:
    """The number of nonzero elements over ``axis``, as int64 (``torch.count_nonzero``): ``all``'s truth values; for an
    earlier result the bounds run from the number of elements that must be nonzero to the number that may be. No
    backward. Proof: ``proofs/logical_reduction.md``."""
    return _reduce("count_nonzero", im.COUNT, x, axis, keepdims, int64, workers, None)


__all__ = ["max", "min", "peak_to_peak", "max_algorithm", "min_algorithm", "ExtremaAlgorithm", "cumulative_max", "cumulative_min", "all", "any",
           "count_nonzero"]
