"""``sum`` over chosen axes (category ``reduction.arithmetic``).

One call of matmul's product (a proxy): the reduced elements of each output are a row
and the column is ones, so every output is the exact sum rounded once, and the
tolerance, normal answer and results-as-inputs rules are matmul's with exact terms
(``proofs/sum.md``). A complex sum adds its real and imaginary parts separately.
"""

from __future__ import annotations

import math
import operator
from array import array

from .. import _native
from .._fenv import ieee
from .._array import Array, as_parts_layout, row_major_strides, take_elements
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..formats import Format, Rounding, int64, uint8
from ..exact import ExactArray, exact_entry
from ..result import Bounds, Result, exact_bounds, integer_bounds
from ._operands import Operand, grad_operand, holds, operand, repeated_operand, scalar_operand
from ._rounding import encode_options, output_format
from ._shapes import wrap_axes
from ._product_core import combined, product, renamed, reshaped

register(
    OpSpec(
        "sum",
        boundaries={"accumulate": Uses("matmul", "the reduced elements times ones: a sum of exact terms")},
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs are summed in int64, as PyTorch sums them",),
    )
)
register(
    OpSpec(
        "sum.backward",
        boundaries={"grad_x": Uses("matmul", "grad copied to every reduced element (grad * 1)")},
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)

_ONE = 1


def _axes(axis, ndim: int) -> tuple:
    """The reduced dimensions, sorted: all for None, else the given int or ints."""
    if axis is None:
        return tuple(range(ndim))
    try:
        found = (operator.index(axis),)
    except TypeError:
        found = tuple(axis)
    dims = max(ndim, 1)  # a scalar takes axis 0 or -1, as in PyTorch, and reduces nothing
    axes = wrap_axes(found, dims, ndim, axis)
    return tuple(sorted(axes)) if ndim else ()


def _reduction_groups(shape: tuple, axes: tuple, keepdims: bool) -> tuple:
    """For a reduction of ``shape`` over ``axes``: the positions of the elements grouped by
    output element (each group in row-major order; a range when the reduced dimensions are the
    last ones, so the groups are the rows, else an ``array("q")``), the number of outputs, the
    group size and the output shape."""
    kept = [d for d in range(len(shape)) if d not in axes]
    outer = [shape[d] for d in kept]
    reduced = [shape[d] for d in axes]
    out_shape = tuple(1 if d in axes else shape[d] for d in range(len(shape))) if keepdims else tuple(outer)
    if tuple(axes) == tuple(range(len(shape) - len(axes), len(shape))):
        return range(math.prod(shape)), math.prod(outer), math.prod(reduced), out_shape
    # the input's elements in the order of its kept dimensions, then its reduced ones
    strides = row_major_strides(shape)
    order = kept + list(axes)
    positions = _native.strided_positions([shape[d] for d in order], [strides[d] for d in order])
    return positions, math.prod(outer), math.prod(reduced), out_shape


def _group_places(shape: tuple, axes: tuple, groups: bool = False) -> array:
    """Each element's place among ``_reduction_groups``'s positions, in the input's row-major order, as an
    ``array("q")``: its index among them, or with ``groups`` the index of its group (output)."""
    kept = [d for d in range(len(shape)) if d not in axes]
    order = kept if groups else kept + list(axes)
    # a dimension's stride in that order (0 for a reduced one when counting groups)
    stride = dict(zip(order, row_major_strides([shape[d] for d in order])))
    return _native.strided_positions(shape, [stride.get(d, 0) for d in range(len(shape))])


def _pair_positions(shape: tuple, axes: tuple) -> array:
    """``_reduction_groups``'s groups in a complex input's parts (element p's real part at 2 p, its imaginary part at
    2 p + 1), as an ``array("q")``: each group's real parts, then its imaginary parts."""
    kept = [d for d in range(len(shape)) if d not in axes]
    strides = row_major_strides(shape)
    return _native.strided_positions([shape[d] for d in kept] + [2] + [shape[d] for d in axes],
                                     [2 * strides[d] for d in kept] + [1] + [2 * strides[d] for d in axes])


@ieee
def sum(x, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """Sum over ``axis`` (None: every dimension; an int or a tuple of ints), keeping the
    reduced dimensions as 1 with ``keepdims``.

    Each output element is the exact sum rounded once to ``dtype`` (default: the input
    dtype; int64 for integer and bool inputs, as PyTorch sums them), which must be of
    that kind. ``tolerance()``
    budgets accumulation in the compute format and the final rounding; by default normal
    accumulation (index order of the reduced elements, row-major, or 2 or 4 SIMD-style
    lanes), with ``standard="any_order"`` any order. Each term is an input value, so it
    is not rounded on its own. A complex sum adds its real and imaginary parts as two
    separate sums. An exact zero sum is +0 (-0 when rounding toward -inf); an empty sum
    is +0. Integer results wrap on overflow unless ``overflow`` says otherwise. ``x`` may
    also be an earlier result. PyTorch's ``sum(x, dtype=d)`` gives its output in ``d``:

    - a floating-point or complex ``d`` of ``x``'s kind: most kernels convert ``x`` to ``d``
      first, which is ``sum(convert_float_format(x, d), dtype=d)`` (a complex ``x`` part by
      part), accumulating in ``d``'s compute format. The CPU's kernel for a 16-bit ``d``
      instead loads ``x``'s own values into a float32 accumulator: that is ``sum(x,
      dtype=d)``, whose default compute format is float32 there;
    - an integer ``d``: ``sum(x, dtype=d)``, the exact integers (bools as 0 and 1) with
      ``d``'s overflow rule once, which equals converting first where ``d`` holds ``x``'s
      values;
    - another kind (an integer or bool ``x`` summed in a floating-point format):
      ``sum(int_to_float(x, d), dtype=d)``.
    """
    source = X = operand(x)
    fmt = int64 if X.array.dtype.kind in ("int", "bool") else X.array.dtype
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    axes = _axes(axis, X.array.ndim)
    if fmt is int64:
        X = X.converted(int64) if X.array.dtype.kind == "int" and holds(int64, X.array.dtype) else _as_int64(X)
    positions, outer, k, out_shape = _reduction_groups(X.array.shape, axes, keepdims)

    def backward(grad, **options):
        return _sum_backward(source, grad, axis=axis, keepdims=keepdims, **options)

    if fmt.kind != "complex":
        inner = product("sum", X.take(positions, (outer, k)), repeated_operand(_ONE, fmt.kind, k, fmt), out, rounding, overflow, fmt,
                        name="s", exact_terms=True, workers=workers, shape=out_shape)
        return reshaped(inner, out_shape, backward)
    # A complex sum: its parts are two real sums, side by side.
    parts = X.as_real()
    pair_positions = _pair_positions(X.array.shape, axes)
    component = fmt.component
    inner = product("sum", parts.take(pair_positions, (2 * outer, k)), repeated_operand(_ONE, "float", k, component), out.component,
                    rounding, overflow, component, name="s", exact_terms=True, workers=workers)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"s": inner._bounds_of(compute, ulps, flush, standard, workers).paired(out, out_shape)}

    def normal(compute, flush, workers=None):
        return {"s": as_parts_layout(inner.normal(compute, flush_to_zero=flush, workers=workers), out, out_shape)}

    exact = inner.exact.paired(out_shape)
    return Result("sum", inner.guarantee, {"s": as_parts_layout(inner._single(), out, out_shape)}, {"s": exact}, tolerance, backward, normal)


def _as_int64(X: Operand) -> Operand:
    """A bool or uint64 operand's values in int64, uint64 wrapping as in PyTorch's sum (the
    other integer formats widen exactly, ``Operand.converted``). An earlier result's stored values
    convert the same way: its range's ends do, and a range that wrapping splits covers every
    int64 value (``integer_bounds``)."""
    shape = X.array.shape

    def converted(array: Array) -> Array:
        # the C re-encodes every element at once, wrapping (a bool's byte read as uint8)
        source = uint8 if array.dtype.kind == "bool" else array.dtype
        return Array(int64, shape, _native.recode(bytes(array.buffer), array.byteorder == "big", source._layout, int64._layout))

    values = converted(X.array)
    if not X.uncertain:
        return Operand(values)

    def bounds(compute, ulps, flush, standard, workers=None):
        found = X.bounds(compute, ulps, flush, standard, workers)
        return integer_bounds(values, "wrap", [(int(lo), int(hi)) for lo, hi in zip(found.low.values(), found.high.values())])

    def normal(compute, flush, workers=None):
        return converted(X.normal(compute, flush, workers))

    return Operand(values, bounds, normal)


@ieee
def _sum_backward(x, grad, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                  overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``sum(x, axis, keepdims=keepdims)`` for the output gradient ``grad``.

    ``grad_x`` holds, at every element of ``x``, the gradient of the output it was summed
    into, in ``x``'s dtype (rounded once if ``grad``'s dtype is wider); an exact zero keeps
    ``grad``'s sign, as in PyTorch. ``grad`` must have the output's shape. ``x`` and
    ``grad`` may also be earlier results.
    """
    X = operand(x)
    out = output_format(dtype, X.array.dtype)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    axes = _axes(axis, X.array.ndim)
    positions, outer, k, out_shape = _reduction_groups(X.array.shape, axes, keepdims)
    G = grad_operand("sum", grad, out_shape, X.array.dtype)
    # Element p of x was summed into output source[p].
    source = _group_places(X.array.shape, axes, groups=True)
    shape = X.array.shape
    fmt = G.array.dtype
    one = scalar_operand([_ONE], fmt.kind, (1, 1), fmt)
    inner = product("sum.backward", G.take(source, shape + (1, 1)), one, out, rounding, overflow, fmt,
                    workers=workers,
                    name="grad_x", exact_terms=True, coefficients=True, few_terms=True, elementwise=True)
    return combined("sum.backward", {"grad_x": reshaped(inner, shape, None)})


sum.backward = _sum_backward


register(
    OpSpec(
        "trace",
        boundaries={"accumulate": Uses("sum", "the diagonal elements: a sum of exact terms")},
        guarantee="correctly_rounded",
        limitations=("a matrix (2-D) input", "PyTorch's CPU accumulates a float32 trace in float64: tolerance(compute=\"float64\"), not the default"),
    )
)
register(
    OpSpec(
        "trace.backward",
        boundaries={"grad_x": Uses("sum", "grad at each diagonal element, an exact +0 elsewhere")},
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _diagonal(op: str, x) -> tuple:
    """A matrix's diagonal as an operand (each element once, in order), the positions it reads, and the matrix's shape."""
    X = operand(x)
    if X.array.ndim != 2:
        raise ValueError(f"{op} takes a matrix (2-D), got shape {X.array.shape}")
    m, n = X.array.shape
    k = min(m, n)
    positions = range(0, k * (n + 1), n + 1)
    return X.take(positions, (k,)), positions, X.array.shape


@ieee
def trace(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """The sum of a matrix's diagonal elements: ``sum`` of the ``diagonal`` view (a proxy).

    The result has shape (): the exact sum rounded once to ``dtype``, with ``sum``'s tolerance under both standards,
    normal answer, special values (integer and bool matrices summed in int64; a complex trace two real sums), and rules
    for earlier results; an element off the diagonal takes no part, whatever it is. PyTorch's CPU kernel accumulates a
    float32 trace in float64 (complex64 in complex128) and rounds the total once: that is ``tolerance(compute="float64")``,
    which the default does not hold. Proof: ``proofs/trace.md``.
    """
    D, _, shape = _diagonal("trace", x)
    source = operand(x)

    def backward(grad, **options):
        return _trace_backward(source, grad, **options)

    return renamed(sum(D, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers), "trace", backward)


@ieee
def _trace_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """Gradient of ``trace(x)`` for the output gradient ``grad`` (shape ()): ``grad`` times the identity, in ``x``'s
    shape and dtype. Each diagonal element is ``sum``'s gradient, ``grad`` rounded once where its dtype is wider than
    ``x``'s; every other element is an exact +0, a constant joined to it. ``grad`` may be an earlier result."""
    D, positions, shape = _diagonal("trace", x)
    if D.array.dtype.kind not in ("float", "complex"):
        raise TypeError(f"trace backward needs floating-point or complex inputs, got {D.array.dtype.name}")
    diagonal = _sum_backward(D, grad, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)["grad_x"]
    out = diagonal._single().dtype
    k = D.array.size
    zero = Array.zeros(out, (1,))
    # each position's source: its diagonal element, or the one zero after them
    places = [k] * math.prod(shape)
    for i, p in enumerate(positions):
        places[p] = i
    rounded = Array(out, (k + 1,), bytes(_flat(diagonal._single()).buffer) + bytes(zero.buffer))
    zero_entry = ExactArray(zero.shape, out.components, [exact_entry(0)] * out.components)
    joined_exact = _joined_entries(diagonal.exact, zero_entry)

    def joined(a: Array, b: Array) -> Array:
        return Array(a.dtype, (k + 1,), bytes(_flat(a).buffer) + bytes(_flat(b).buffer))

    def tolerance(compute, ulps, flush, standard, workers=None):
        found = diagonal._bounds_of(compute, ulps, flush, standard, workers)
        constant = exact_bounds(zero)
        return {"g": Bounds(*(joined(a, b) for a, b in zip(found._arrays(), constant._arrays()))).take(places, shape)}

    def normal(compute, flush, workers=None):
        return {"g": take_elements(joined(diagonal.normal(compute, flush_to_zero=flush, workers=workers), zero), places, shape)}

    inner = Result("trace.backward", diagonal.guarantee, {"g": take_elements(rounded, places, shape)}, {"g": joined_exact.take(places, shape)}, tolerance,
                   None, normal)
    return combined("trace.backward", {"grad_x": inner})


def _flat(a: Array) -> Array:
    """``a``'s elements in row-major order, little-endian, as a 1-D array."""
    return take_elements(a, range(a.size), (a.size,))


def _joined_entries(first, second):
    """Two ``ExactArray``s' entries, the first's then the second's, as one 1-D array."""
    f1, m1 = first._storage()
    f2, m2 = second._storage()
    return ExactArray._from_storage((first.size + second.size,), 1 if first._components == 1 else 2, f1 + f2, m1 + m2)


trace.backward = _trace_backward
