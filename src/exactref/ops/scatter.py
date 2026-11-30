"""``scatter_add`` (category ``array.indexing.scatter``).

The contribution sum: each output is its base value plus ``alpha`` times the source values sent
to it, as one exact sum rounded once. Outputs receive different numbers of contributions, so
they are grouped by that number and each group is one call of matmul's product, whose rows are
the base value and then the contributions in source order (``proofs/scatter_add.md``).
"""

from __future__ import annotations

from .._array import Array, row_major_strides, take_elements
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..formats import Format, Rounding
from ..result import Result
from ..values import FloatValue
from ._operands import concatenated, exact_scalar, grad_operand, is_unit, operand, promoted_format, scalar_operand
from ._product_core import assembled, combined, conjugate_scalar, product
from ._rounding import encode_options, output_format
from .elementwise import multiply

register(
    OpSpec(
        "scatter_add",
        boundaries={"sum": Uses("matmul", "base * 1 + alpha * each contribution: one sum per output")},
        guarantee="correctly_rounded",
        limitations=("index checks beyond the range are the caller's", "integer results wrap on overflow unless overflow says otherwise"),
    )
)
register(
    OpSpec(
        "scatter_add.backward",
        boundaries={
            "grad_base": Uses("multiply", "grad * 1"),
            "grad_src": Uses("multiply", "conj(alpha) * grad at each source element's output"),
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _destinations(index: Array, src_shape: tuple, base_shape: tuple, axis: int) -> list:
    """For each source element in row-major order, the row-major position in base it is added to."""
    if index.dtype.kind != "int":
        raise TypeError(f"index must be an integer array, got {index.dtype.name}")
    if tuple(index.shape) != tuple(src_shape):
        raise ValueError(f"index must have src's shape {tuple(src_shape)}, got {tuple(index.shape)}")
    if len(src_shape) != len(base_shape):
        raise ValueError(f"src and base must have the same number of dimensions, got {len(src_shape)} and {len(base_shape)}")
    if not base_shape:
        # a single element is addressed as an axis of size 1, as PyTorch addresses it
        src_shape = base_shape = (1,)
    ndim = len(base_shape)
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis {axis} is out of range for {len(index.shape)} dimensions")
    axis %= ndim
    for d in range(ndim):
        if d != axis and src_shape[d] > base_shape[d]:
            raise ValueError(f"src's dimension {d} ({src_shape[d]}) exceeds base's ({base_shape[d]})")
    targets = take_elements(index, range(index.size), (index.size,)).tolist()
    limit = base_shape[axis]
    if any(not 0 <= t < limit for t in targets):
        bad = next(t for t in targets if not 0 <= t < limit)
        raise IndexError(f"index {bad} is out of range for base's dimension {axis} of size {limit}")
    src_strides, base_strides = row_major_strides(src_shape), row_major_strides(base_shape)
    found = [t * base_strides[axis] for t in targets]
    for d in range(ndim):
        if d == axis or src_shape[d] == 1:
            continue
        step, size, scale = src_strides[d], src_shape[d], base_strides[d]
        found = [f + (s // step) % size * scale for s, f in enumerate(found)]
    return found


def _groups(destinations: list, outputs: int) -> dict:
    """The outputs grouped by how many contributions they receive: {count: (outputs, their contributions' source
    positions, output by output and in source order)}."""
    order = sorted(range(len(destinations)), key=destinations.__getitem__)  # stable: source order within an output
    groups: dict = {}
    reached = bytearray(outputs)
    start = 0
    while start < len(order):
        target = destinations[order[start]]
        stop = start
        while stop < len(order) and destinations[order[stop]] == target:
            stop += 1
        group = groups.setdefault(stop - start, ([], []))
        group[0].append(target)
        group[1].extend(order[start:stop])
        reached[target] = 1
        start = stop
    untouched = [p for p in range(outputs) if not reached[p]]
    if untouched:
        groups[0] = (untouched, [])
    return groups


@ieee
def scatter_add(base, index, src, *, axis: int, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                overflow: str | None = None, workers: int | None = None) -> Result:
    """``base`` with ``alpha * src`` added at the positions ``index`` gives along ``axis``, as
    ``torch.scatter_add`` addresses them: source element ``i`` goes to the position whose
    coordinate along ``axis`` is ``index[i]`` and whose other coordinates are ``i``'s.

    ``index`` is an integer array of ``src``'s shape with values in ``[0, base.shape[axis])``;
    several source elements may name one position. A 0-dimensional ``base`` is one position
    on an axis of size 1. Each output element is its base value
    plus ``alpha`` times every contribution sent to it, as one exact sum rounded once to
    ``dtype`` (default: the operands' promoted format). An output that receives nothing is
    its base value. ``alpha`` is taken exactly as given.

    ``tolerance()`` bounds an implementation that adds the contributions to the base value
    in the compute format: by default one after another in source order, starting from the
    base value, as PyTorch's ``scatter_add`` does; with ``standard="any_order"`` in any
    order, as atomic adds on a GPU do. With ``alpha`` 1 or -1 no term is rounded on its own.
    An exact zero takes the sign IEEE arithmetic gives the sum that starts at the base value.
    Integer results wrap on overflow unless ``overflow`` says otherwise. ``base`` and ``src``
    may also be earlier results. PyTorch's ``index_add`` and ``index_put`` with
    ``accumulate=True`` are this operation with ``index`` written out along the axis; in
    float16 and bfloat16 they round every addition to the dtype, which is
    ``tolerance(compute=dtype)``. Proof: ``proofs/scatter_add.md``.
    """
    B, S = operand(base), operand(src)
    if B.array.dtype.kind != S.array.dtype.kind:
        raise TypeError(f"base and src must be of one kind, got {B.array.dtype.name} and {S.array.dtype.name}")
    fmt = promoted_format([B.array.dtype, S.array.dtype])
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    shape = B.array.shape
    destinations = _destinations(operand(index).array, S.array.shape, shape, axis)
    a = exact_scalar(alpha)
    one = 1 if fmt.kind == "int" else FloatValue("finite", False, 1, 0)
    outputs = B.array.size
    pool = concatenated(B.converted(fmt), S.converted(fmt))
    groups = _groups(destinations, outputs)
    results, placed = [], []
    for count in sorted(groups):
        targets, sources = groups[count]
        rows = [p for i, target in enumerate(targets) for p in (target, *(outputs + s for s in sources[i * count : (i + 1) * count]))]
        terms = pool.take(rows, (len(targets), 1, count + 1))
        column = scalar_operand([one] + [a] * count, fmt.kind, (count + 1, 1), fmt)
        results.append(product("scatter_add", terms, column, out, rounding, overflow, fmt, name="out", unrounded_terms=fmt if is_unit(a) else None,
                               coefficients=True, few_terms=True, elementwise=True, workers=workers))
        placed.extend(targets)
    source_base, source_src = B, S

    def backward(grad, **options):
        return _scatter_add_backward(source_base, index, source_src, grad, axis=axis, alpha=alpha, **options)

    guarantee = "exact" if out.kind == "int" else "correctly_rounded"
    return assembled("scatter_add", "out", results, placed, shape, out, guarantee, backward)


@ieee
def _scatter_add_backward(base, index, src, grad, *, axis: int, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                          overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``scatter_add(base, index, src, axis=axis, alpha=alpha)`` for the output
    gradient ``grad``.

    ``grad_base = grad``, in ``base``'s dtype, and ``grad_src`` is ``conj(alpha) * grad`` read
    at each source element's output position, in ``src``'s shape and dtype: one product per
    element, each rounded once. ``grad`` must have ``base``'s shape.
    """
    B, S = operand(base), operand(src)
    fmt = promoted_format([B.array.dtype, S.array.dtype])
    G = grad_operand("scatter_add", grad, B.array.shape, fmt)
    destinations = _destinations(operand(index).array, S.array.shape, B.array.shape, axis)
    options = dict(rounding=rounding, overflow=overflow, workers=workers)
    gradients = {
        "grad_base": multiply(G, 1, dtype=output_format(dtype, B.array.dtype), **options),
        "grad_src": multiply(G.take(destinations, S.array.shape), conjugate_scalar(exact_scalar(alpha)), dtype=output_format(dtype, S.array.dtype), **options),
    }
    return combined("scatter_add.backward", gradients)


scatter_add.backward = _scatter_add_backward

__all__ = ["scatter_add"]
