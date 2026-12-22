"""``scatter_add`` (category ``array.indexing.scatter``).

The contribution sum: each output is its base value plus ``alpha`` times the source values sent
to it, as one exact sum rounded once. Outputs receive different numbers of contributions, so
they are grouped by that number and each group is one call of matmul's product, whose rows are
the base value and then the contributions in source order (``proofs/scatter_add.md``). The
outputs that receive nothing are one call over every output, or for an exact base of +0 the
exact +0 that call gives (Lemma F).
"""

from __future__ import annotations

import functools
import math
import operator
from array import array as _pyarray

from .. import _native
from .._array import Array, row_major_strides, take_elements
from .._fenv import ieee
from ..algorithm import Algorithm
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..formats import Format, Rounding, _float_codes, _part_format, bfloat16, float32, float64, int64
from ..result import Result, check_standard, check_ulps
from ..values import ComplexValue, FloatValue
from ._operands import Operand, concatenated, exact_scalar, grad_operand, index_array, is_unit, operand, promoted_format, scalar_operand
from ._product_core import assembled, chained, combined, conjugate_scalar, product
from ._rounding import encode_options, output_format
from .elementwise import MultiplyHeldScalar, _held_value, held_format, held_steps, multiply

register(
    OpSpec(
        "scatter_add",
        boundaries={"sum": Uses("matmul", "base * 1 + alpha * each contribution: one sum per output")},
        guarantee="correctly_rounded",
        limitations=("index checks beyond the range are the caller's", "integer results wrap on overflow unless overflow says otherwise",
                     "bool operands raise TypeError"),
    )
)
register(
    OpSpec(
        "scatter_add.backward",
        boundaries={
            "grad_base": Uses("convert_float_format", "grad in base's format"),
            "grad_src": Uses("multiply", "conj(alpha) * grad at each source element's output (with alpha 1, grad converted)"),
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


def _groups(destinations: list) -> dict:
    """The outputs that receive contributions grouped by how many they receive: {count: (outputs, their contributions'
    source positions, output by output and in source order)}."""
    order = sorted(range(len(destinations)), key=destinations.__getitem__)  # stable: source order within an output
    groups: dict = {}
    start = 0
    while start < len(order):
        target = destinations[order[start]]
        stop = start
        while stop < len(order) and destinations[order[stop]] == target:
            stop += 1
        group = groups.setdefault(stop - start, ([], []))
        group[0].append(target)
        group[1].extend(order[start:stop])
        start = stop
    return groups


@ieee
def scatter_add(base, index, src, *, axis: int, alpha=1, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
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

    ``held`` (a floating-point or complex format, or a sequence of them) describes an
    implementation that first rounds ``alpha`` to nearest even to it, or to each format in turn
    (``multiply_held_scalar``'s rounding): the bounds are then the model's at that value,
    measured from the reference with ``alpha`` as given. PyTorch's ``index_add`` reads alpha so:
    its CPU loop for a base of at most one dimension, and CUDA's kernel, in the dtype
    (``held=dtype``; bfloat16 through float32, ``held=("float32", "bfloat16")``); its CPU loop for
    a base of more dimensions as ``add`` reads its alpha (``add_held_scalar``); and its backward,
    ``grad_src = grad * alpha``, as ``mul`` reads a scalar operand (``multiply_held_scalar``: float32
    for float16 and bfloat16 on the CPU, the dtype for float32 and float64), which
    ``result.backward(grad, held=...)`` takes. For a complex alpha with a nonzero imaginary
    part PyTorch's backward multiplies by alpha itself, where its ``add`` takes conj(alpha), the
    gradient under its own convention: that grad_src is not covered.

    ``tolerance()`` bounds an implementation that adds the contributions to the base value
    in the compute format: by default one after another in source order, starting from the
    base value, as PyTorch's ``scatter_add`` does; with ``standard="any_order"`` in any
    order, as atomic adds on a GPU do. With ``alpha`` 1 or -1 no term is rounded on its own.
    An exact zero takes the sign IEEE arithmetic gives the sum that starts at the base value.
    Integer results wrap on overflow unless ``overflow`` says otherwise; bool operands raise
    TypeError, as in ``add``. ``base`` and ``src`` may also be earlier results. PyTorch's
    ``index_add`` and ``index_put`` with ``accumulate=True`` are this operation with ``index``
    written out along the axis. In float16 and bfloat16 ``index_put`` rounds every addition to
    the dtype, which is ``tolerance(compute=dtype)``, and so does ``index_add``, but for a CPU
    ``index_add`` on a base of two or more dimensions along its first or last axis, with alpha
    1, int64 indices, and a source of the base's shape apart from that axis: that one runs
    ``scatter_add``, which accumulates in float32. Proof: ``proofs/scatter_add.md``.
    """
    B, S = operand(base), operand(src)
    if B.array.dtype.kind != S.array.dtype.kind:
        raise TypeError(f"base and src must be of one kind, got {B.array.dtype.name} and {S.array.dtype.name}")
    if B.array.dtype.kind == "bool":
        raise TypeError("scatter_add does not support bool operands")
    fmt = promoted_format([B.array.dtype, S.array.dtype])
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    shape = B.array.shape
    destinations = _destinations(index_array("scatter_add", index, "index"), S.array.shape, shape, axis)
    a = exact_scalar(alpha)
    held_alpha = _held_alpha("scatter_add", a, held, fmt)
    one = 1 if fmt.kind == "int" else FloatValue("finite", False, 1, 0)
    outputs = B.array.size
    pool = concatenated(B.converted(fmt), S.converted(fmt))
    groups = _groups(destinations)

    def summed(rows, count: int, n: int) -> Result:
        # n outputs' sums: each its base value and then its count contributions; with a held alpha the model's at that
        # value, measured from the reference with alpha as given
        terms = pool.take(rows, (n, 1, count + 1))

        def one_product(coefficient, reference=None):
            column = scalar_operand([one] + [coefficient] * count, fmt.kind, (count + 1, 1), fmt)
            return product("scatter_add", terms, column, out, rounding, overflow, fmt, name="out",
                           unrounded_terms=fmt if is_unit(coefficient) else None, coefficients=True, few_terms=True, elementwise=True,
                           workers=workers, reference=reference)

        given = one_product(a)
        if held_alpha is None or count == 0:
            return given
        return one_product(held_alpha, reference=(given.rounded, given.exact))

    results, placed = [], []
    for count in sorted(groups):
        targets, sources = groups[count]
        rows = [p for i, target in enumerate(targets) for p in (target, *(outputs + s for s in sources[i * count : (i + 1) * count]))]
        results.append(summed(rows, count, len(targets)))
        placed.extend(targets)
    source_base, source_src = B, S

    def backward(grad, **options):
        return _scatter_add_backward(source_base, index, source_src, grad, axis=axis, alpha=alpha, **options)

    guarantee = "exact" if out.kind == "int" else "correctly_rounded"
    if len(placed) == outputs:
        return assembled("scatter_add", "out", results, placed, shape, out, guarantee, backward)
    # outputs that receive nothing are their base values: one call over every output (an exact base of +0 is exact +0
    # in every format and model, a constant), its own place for each output and the groups' places after it for those
    # that receive contributions (no list as long as the outputs)
    data = B.array.buffer
    zeros = B._bounds is None and data.count(0) == len(data)
    rest = _exact_zeros("scatter_add", "out", out, shape) if zeros else summed(range(outputs), 0, outputs)
    back = _native.strided_positions((outputs,), (1,))
    for at, target in enumerate(placed):
        back[target] = outputs + at
    return assembled("scatter_add", "out", [rest] + results, None, shape, out, guarantee, backward, back=back)


@ieee
def _scatter_add_backward(base, index, src, grad, *, axis: int, alpha=1, held=None, dtype: Format | str | None = None,
                          rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``scatter_add(base, index, src, axis=axis, alpha=alpha)`` for the output
    gradient ``grad``.

    ``grad_base = grad``, in ``base``'s dtype, and ``grad_src`` is ``conj(alpha) * grad`` read
    at each source element's output position, in ``src``'s shape and dtype: each element rounded
    once. With ``alpha`` 1 both are ``grad`` itself, converted part by part (a complex infinity
    keeps its other part, as PyTorch's gradient does); another ``alpha`` is one product per
    element, by IEEE 754's rules, as PyTorch multiplies by it. With ``held`` (``scatter_add``'s) the
    product is ``multiply_held_scalar``'s: alpha rounded to it first, the bounds measured from the
    reference with alpha as given. ``grad`` must have ``base``'s shape.
    """
    from .conversion import _converted

    B, S = operand(base), operand(src)
    fmt = promoted_format([B.array.dtype, S.array.dtype])
    G = grad_operand("scatter_add", grad, B.array.shape, fmt)
    destinations = _destinations(index_array("scatter_add", index, "index"), S.array.shape, B.array.shape, axis)
    options = dict(rounding=rounding, overflow=overflow, workers=workers)
    a = exact_scalar(alpha)
    held_alpha = _held_alpha("scatter_add.backward", a, held, fmt)
    picked = G.take(destinations, S.array.shape)
    src_format = output_format(dtype, S.array.dtype)
    if _is_one(a):
        grad_src = _converted("scatter_add.backward", picked, src_format, rounding, overflow, workers)
    elif held_alpha is None:
        grad_src = multiply(picked, conjugate_scalar(a), dtype=src_format, **options)
    else:
        grad_src = MultiplyHeldScalar(held)._held(picked, conjugate_scalar(a), None, src_format, rounding, overflow, None, workers)
    gradients = {
        "grad_base": _converted("scatter_add.backward", G, output_format(dtype, B.array.dtype), rounding, overflow, workers),
        "grad_src": grad_src,
    }
    return combined("scatter_add.backward", gradients)


scatter_add.backward = _scatter_add_backward


def _held_alpha(op: str, a, held, fmt: Format):
    """``alpha`` (exact) rounded to nearest even to ``held`` (a floating-point or complex format, or a sequence of
    them, rounded to in turn), as ``multiply_held_scalar`` rounds a scalar; None where ``held`` is None or the
    operands are integers, or where the rounding leaves alpha as it is."""
    if held is None:
        return None
    _, steps = held_steps(op, held, ())
    if fmt.kind not in ("float", "complex"):
        raise TypeError(f"{op} holds alpha only beside floating-point and complex operands, got {fmt.name}")
    found = _held_value(a, [_part_format(held_format(op, step, fmt, None)) for step in steps])
    return None if found == a else found


def _is_one(a) -> bool:
    """Whether the exact scalar ``a`` is 1 (a complex one 1 + 0i)."""
    if isinstance(a, ComplexValue):
        return a.imag.is_zero and _is_one(a.real)
    return a.is_finite and a.to_fraction() == 1 if isinstance(a, FloatValue) else a == 1



register(
    OpSpec(
        "embedding_bag",
        boundaries={"sum": Uses("sum", "mode sum: the bag's rows summed"), "mean": Uses("mean", "mode mean: the bag's rows averaged"),
                    "weighted": Uses("matmul", "mode sum with per_sample_weights: the bag's rows times their weights"),
                    "max": Uses("max", "mode max: the bag's largest element at each position")},
        guarantee="correctly_rounded",
        limitations=("max_norm is not a parameter: renormalize the table first",
                     "PyTorch's mode max returns a number where a NaN is not first in its bag: not covered",
                     "PyTorch's CPU mean on a 16-bit table stores the bag's sum in the dtype before dividing, a second rounding outside "
                     "the default"),
    )
)
register(
    OpSpec(
        "embedding_bag.backward",
        boundaries={"grad_weight": Uses("scatter_add", "each picked row's gradient (grad, grad / n, grad times its weight, or max's "
                                                       "gradient along the bag) sent to its table row"),
                    "grad_per_sample_weights": Uses("matmul", "the sum along the row of grad times the picked element")},
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT, "PyTorch's CPU mean backward multiplies by a rounded reciprocal of the bag size, outside the default: "
                     "embedding_bag_algorithm(reciprocal=True)"),
    )
)

_TABLE_FORMATS = ("float16", "bfloat16", "float32", "float64")


class _Bags:
    """embedding_bag's bags: per bag the table rows it picks and the positions of their weights, ``padding_idx`` left
    out (``proofs/embedding_bag.md``, The bags)."""

    def __init__(self, indices, table: Operand, offsets, weights, mode: str, include_last_offset: bool, padding_idx) -> None:
        if mode not in ("sum", "mean", "max"):
            raise ValueError(f"embedding_bag's mode is 'sum', 'mean', or 'max', got {mode!r}")
        fmt = table.array.dtype
        if fmt.name not in _TABLE_FORMATS or table.array.ndim != 2:
            raise TypeError(f"embedding_bag takes a 2-D table of float16, bfloat16, float32, or float64, got {fmt.name} of shape {table.array.shape}")
        self.rows, self.dim = table.array.shape
        index = index_array("embedding_bag", indices, "indices")
        if index.dtype.kind != "int":
            raise TypeError(f"embedding_bag's indices must be integers, got {index.dtype.name}")
        flat = index.values()
        if index.ndim == 2:
            if offsets is not None:
                raise ValueError("embedding_bag takes offsets only with 1-D indices")
            width = index.shape[1]
            starts = [b * width for b in range(index.shape[0])] + [index.size]
        elif index.ndim == 1:
            if offsets is None:
                raise ValueError("embedding_bag takes offsets with 1-D indices")
            given = index_array("embedding_bag", offsets, "offsets")
            if given.dtype.kind != "int" or given.ndim != 1:
                raise TypeError(f"embedding_bag's offsets are a 1-D integer array, got {given.dtype.name} of shape {given.shape}")
            starts = given.values()
            if starts and starts[0] != 0:
                raise ValueError(f"embedding_bag's offsets start at 0, got {starts[0]}")
            if any(b < a for a, b in zip(starts, starts[1:])) or any(not 0 <= s <= index.size for s in starts):
                raise ValueError("embedding_bag's offsets do not decrease and do not pass the number of indices")
            if include_last_offset and starts and starts[-1] != index.size:
                raise ValueError(f"embedding_bag with include_last_offset takes a last offset equal to the number of indices {index.size}, got {starts[-1]}")
            starts = list(starts) if include_last_offset else list(starts) + [index.size]
        else:
            raise ValueError(f"embedding_bag's indices are 1-D (with offsets) or 2-D, got shape {index.shape}")
        if weights is not None:
            if mode != "sum":
                raise ValueError("embedding_bag takes per_sample_weights with mode 'sum' only")
            W = operand(weights)
            if W.array.dtype != fmt:
                raise TypeError(f"embedding_bag's per_sample_weights must have the table's format {fmt.name}, got {W.array.dtype.name}")
            if W.array.shape != index.shape:
                raise ValueError(f"embedding_bag's per_sample_weights must have the indices' shape {index.shape}, got {W.array.shape}")
        bad = next((i for i in flat if not 0 <= i < self.rows), None)
        if bad is not None:
            raise IndexError(f"index {bad} is out of range for a table of {self.rows} rows")
        if padding_idx is not None:
            padding_idx = operator.index(padding_idx)
            if not -self.rows <= padding_idx < self.rows:
                raise IndexError(f"padding_idx {padding_idx} is out of range for a table of {self.rows} rows")
            padding_idx %= self.rows
        self.mode, self.index_shape = mode, index.shape
        # per bag, its picks as (table row, position among the indices)
        self.bags = [[(flat[k], k) for k in range(a, b) if flat[k] != padding_idx] for a, b in zip(starts, starts[1:])]
        self.padding = [k for k, i in enumerate(flat) if i == padding_idx]

    def groups(self) -> dict:
        """The bags grouped by their number of picks: {n: bag numbers}."""
        found: dict = {}
        for b, picks in enumerate(self.bags):
            found.setdefault(len(picks), []).append(b)
        return found

    def picks(self) -> list:
        """Every pick, bag by bag: (bag, table row, position among the indices)."""
        return [(b, r, k) for b, picks in enumerate(self.bags) for r, k in picks]


def _exact_zeros(op: str, name: str, out: Format, shape: tuple) -> Result:
    """Exact +0 elements of ``shape``: constants, with tolerance 0."""
    from ..exact import ExactArray, exact_entry
    from ..result import exact_bounds

    zeros = Array.zeros(out, shape)

    def exact() -> ExactArray:
        # formed when first asked for
        flag, midpoint = exact_entry(0)
        count = zeros.size * out.components
        return ExactArray._from_storage(shape, out.components, bytes([flag]) * count, midpoint * count)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {name: exact_bounds(zeros)}

    def normal(compute, flush, workers=None):
        return {name: zeros}

    return Result(op, "correctly_rounded", {name: zeros}, {name: exact}, tolerance, None, normal)


@ieee
def embedding_bag(input, weight, offsets=None, *, mode: str = "mean", per_sample_weights=None, include_last_offset: bool = False, padding_idx=None,
                  dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """One row per bag of the table ``weight`` (``(num_embeddings, dim)``, float16, bfloat16, float32, or float64): the
    sum, the mean, or the maximum of the rows the bag's indices pick, element by element, as
    ``torch.nn.functional.embedding_bag``.

    The bags are the rows of a 2-D ``input``, or a 1-D ``input`` cut by ``offsets`` (bag b from ``offsets[b]`` up to the
    next offset, the last bag to the end; with ``include_last_offset`` the last offset ends the last bag). Offsets start
    at 0 and do not decrease or pass the number of indices (ValueError otherwise); an index outside the table raises
    IndexError, and one equal to ``padding_idx`` is left out of its bag. A bag with no index left gives exact +0 in every
    mode. ``per_sample_weights`` (the indices' shape, the table's format) go with mode ``"sum"`` only.

    Each mode is one call over the rows a view picks, bags of one size one call: ``"sum"`` is ``sum`` (the exact sum
    rounded once, the rows added in the order the bag names them in the normal answer), ``"sum"`` with weights one
    ``matmul`` of the rows and their weights, ``"mean"`` is ``mean`` (the exact sum over the bag's count, rounded
    once), and ``"max"`` is ``max`` along the bag (the largest element, nothing rounded; NaN where the bag holds one,
    either zero where the largest are zeros of both signs). The tolerance, normal answer, and rules for an earlier result
    as the table are the called operation's. PyTorch's CPU mean on a 16-bit table stores the bag's sum in the dtype
    before dividing: the chain ``divide(sum(rows), n)``, outside the default; and in bfloat16 it divides a bag of 257
    rows by 256, a value that is not covered. PyTorch's max kernels do not test for NaN and return a number where a
    NaN is not first in its bag: not covered. Proof: ``proofs/embedding_bag.md``.
    """
    from .elementwise import multiply
    from .extrema import max as _max
    from .matmul import matmul
    from .moments import mean
    from .reduction import sum as _sum

    T = operand(weight)
    bags = _Bags(input, T, offsets, per_sample_weights, mode, include_last_offset, padding_idx)
    fmt = T.array.dtype
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    W = None if per_sample_weights is None else operand(per_sample_weights)
    dim = bags.dim
    options = dict(dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)
    results, placed = [], []
    for n, members in sorted(bags.groups().items()):
        count = len(members)
        placed.extend(b * dim + d for b in members for d in range(dim))
        if n == 0:
            results.append(_exact_zeros("embedding_bag", "output", out, (count * dim,)))
            continue
        if W is None:
            rows = [r * dim + d for b in members for r, _ in bags.bags[b] for d in range(dim)]
            picked = T.take(rows, (count, n, dim))
            if mode == "max":
                found = _max(picked, axis=1, workers=workers)
                if out != fmt:
                    found = multiply(found, 1, **options)
            else:
                found = _sum(picked, axis=1, **options) if mode == "sum" else mean(picked, axis=1, **options)
        else:
            rows = [r * dim + d for b in members for d in range(dim) for r, _ in bags.bags[b]]
            weights = [k for b in members for _, k in bags.bags[b]]
            found = matmul(T.take(rows, (count, dim, n)), W.take(weights, (count, n, 1)), **options)
        results.append(found.reshape((count * dim,)))
    source = (input, T, offsets, W)

    def backward(grad, **options):
        return _embedding_bag_backward(source[0], source[1], grad, source[2], mode=mode, per_sample_weights=source[3],
                                       include_last_offset=include_last_offset, padding_idx=padding_idx, **options)

    return assembled("embedding_bag", "output", results, placed, (len(bags.bags), dim), out, "correctly_rounded", backward)


@ieee
def _embedding_bag_backward(input, weight, grad, offsets=None, *, mode: str = "mean", per_sample_weights=None, include_last_offset: bool = False,
                            padding_idx=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                            overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``embedding_bag`` for the output gradient ``grad`` (one row per bag).

    ``grad_weight`` is one ``scatter_add`` call on a base of exact +0 in the table's shape: each pick sends its bag's
    gradient row to the table row it was picked from, in source order (bag by bag), so a row picked c times receives c
    contributions, their exact sum rounded once, with ``scatter_add``'s tolerance (source order under the normal
    standard, any order under ``any_order``); rows no bag picks, and indices left out as ``padding_idx``, keep +0. A
    pick sends ``grad`` in mode ``"sum"``, ``conj(w) grad`` with weights (each table element one product call of its
    contributions and their weights), in mode ``"max"`` ``max``'s gradient along the bag (``grad`` at the bag's first
    largest element, its first NaN where it holds one, and +0 at the others), and ``grad / n`` in mode ``"mean"``:
    there the exact sum of the fractions is
    rounded once, and ``tolerance()`` bounds one true division per pick followed by the ``scatter_add`` call, measured
    from that reference and widened to hold it; PyTorch's CPU kernels multiply by a rounded reciprocal of n instead,
    ``embedding_bag_algorithm(reciprocal=True)``. With weights, ``grad_per_sample_weights`` is, per pick, the sum along
    the row of ``grad`` times the picked element (one ``matmul`` call), and an exact 0 at an index left out. ``grad``
    must have the output's shape.
    """
    from .matmul import matmul

    T, bags, G, out, encoded, picks, sent, index = _backward_inputs(input, weight, grad, offsets, mode, per_sample_weights, include_last_offset,
                                                                     padding_idx, dtype, rounding, overflow)
    fmt = T.array.dtype
    dim, rows = bags.dim, bags.rows
    P = len(picks)
    base = Operand(Array.zeros(fmt, (rows, dim)))
    gradients = {}
    if mode == "sum" and per_sample_weights is None:
        gradients["grad_weight"] = scatter_add(base, index, sent, axis=0, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    elif mode == "max":
        gradients["grad_weight"] = scatter_add(base, index, _max_sent(T, G, bags, workers), axis=0, dtype=out, rounding=rounding, overflow=overflow,
                                               workers=workers)
    elif mode == "sum":
        W = operand(per_sample_weights)

        def weights(members: list, shape: tuple) -> Operand:
            return W.take([picks[i][2] for found in members for i in found], shape, conjugate=True)

        gradients["grad_weight"] = _contributions_product(G, bags, picks, weights, out, rounding, overflow, workers)
        # per pick, the sum along the row of grad times the picked element; an index left out gets an exact 0
        found = [matmul(sent.take(range(P * dim), (P, 1, dim)), T.take([r * dim + d for _, r, _ in picks for d in range(dim)], (P, dim, 1)),
                        dtype=dtype, rounding=rounding, overflow=overflow, workers=workers).reshape((P,))]
        placed = [k for _, _, k in picks]
        if bags.padding:
            found.append(_exact_zeros("embedding_bag.backward", "C", out, (len(bags.padding),)))
            placed += bags.padding
        gradients["grad_per_sample_weights"] = assembled("embedding_bag.backward", "g", found, placed, bags.index_shape, out, "correctly_rounded")
    else:
        gradients["grad_weight"] = _mean_gradient(G, bags, picks, sent, index, fmt, out, rounding, overflow, encoded, workers)
    return combined("embedding_bag.backward", gradients)


embedding_bag.backward = _embedding_bag_backward


def _backward_inputs(input, weight, grad, offsets, mode: str, per_sample_weights, include_last_offset: bool, padding_idx, dtype, rounding,
                     overflow) -> tuple:
    """The backward's inputs, checked: the table, its bags, the gradient, the output format and its overflow rule, the
    picks, the gradient row each pick sends (``(picks, dim)``), and per sent element its table row."""
    T = operand(weight)
    bags = _Bags(input, T, offsets, per_sample_weights, mode, include_last_offset, padding_idx)
    fmt, dim = T.array.dtype, bags.dim
    G = grad_operand("embedding_bag", grad, (len(bags.bags), dim), fmt)
    out = output_format(dtype, fmt)
    encoded = encode_options(out, rounding, overflow)["overflow"]
    picks = bags.picks()
    P = len(picks)
    index = Array(int64, (P, dim), _pyarray("q", [r for _, r, _ in picks for _ in range(dim)]).tobytes())
    sent = G.take([b * dim + d for b, _, _ in picks for d in range(dim)], (P, dim))
    return T, bags, G, out, encoded, picks, sent, index


def _mean_gradient(G: Operand, bags: _Bags, picks: list, sent: Operand, index: Array, fmt: Format, out: Format, rounding, overflow, encoded: str,
                   workers, path: str | None = None, held: list | None = None) -> Result:
    """Mode mean's gradient of the table: per element the exact sum over its picks of ``g / n``, rounded once. The bounds
    are one true division per pick and then the ``scatter_add`` call, widened to hold that reference; with ``path``,
    ``embedding_bag_algorithm(reciprocal=True)``'s sequence with the rounded reciprocals (``held`` the dense cast's
    formats), measured from it and not widened (``proofs/embedding_bag.md``, The backward)."""
    from .divide import _quotient

    dim, rows = bags.dim, bags.rows
    P = len(picks)
    sizes = [len(bags.bags[b]) for b, _, _ in picks]
    rounded, exact = _mean_reference(G, bags, picks, sizes, out, rounding, encoded, workers)
    reciprocals = {n: _reciprocal(n, fmt, path, held) for n in set(sizes)} if path else None

    def chain():
        if not P:
            # every pick dropped (padding, or no indices): the table's gradient is exact zeros
            return _exact_zeros("embedding_bag.backward", "out", out, (rows, dim))
        if path == "dense":
            # per table element one product call: the gradients sent to it times their bags' reciprocals
            def scales(members: list, shape: tuple) -> Operand:
                return scalar_operand([reciprocals[sizes[i]] for found in members for i in found], "float", shape, fmt)

            return _contributions_product(G, bags, picks, scales, out, rounding, overflow, workers)
        # one true division (with path "sparse": one product with the reciprocal) per pick, bags of one size one call,
        # then the scatter_add call on the results in pick order
        parts, order = None, []
        for n in sorted(set(sizes)):
            at = [i for i, s in enumerate(sizes) if s == n]
            moved = sent.take([i * dim + d for i in at for d in range(dim)], (len(at), dim))
            if path is None:
                part = operand(_quotient("embedding_bag.backward", moved, n, dtype=out, workers=workers))
            else:
                part = operand(multiply(moved, reciprocals[n], dtype=out, workers=workers))
            parts = part if parts is None else concatenated(parts, part)
            order += at
        slot = [0] * P
        for j, i in enumerate(order):
            slot[i] = j
        src = parts.take([slot[i] * dim + d for i in range(P) for d in range(dim)], (P, dim))
        return scatter_add(Operand(Array.zeros(out, (rows, dim))), index, src, axis=0, dtype=out, rounding=rounding, overflow=overflow,
                           workers=workers)

    return chained("embedding_bag.backward", "out", rounded, exact, chain, hold=path is None)


def _reciprocal(n: int, fmt: Format, path: str, held: list) -> FloatValue:
    """PyTorch's CPU reciprocal of a bag of n: with ``path`` "dense", fl_F(fl_Hm(... fl_H1(fl_64(1 / n)))) for the
    formats ``held``; with "sparse", fl_F(1 / n') for the count n' as F reads it (``proofs/embedding_bag.md``)."""
    from fractions import Fraction

    from ._image import _reading
    from .extrema import _count_divisor

    if path == "dense":
        v = float64.decode(float64.encode(Fraction(1, n)))
        return _reading(v, fmt, [*held, fmt])
    count = _count_divisor(n, fmt)
    return fmt.decode(fmt.encode(1 / count.to_fraction())) if count.is_finite else FloatValue.zero()


class EmbeddingBagAlgorithm(Algorithm):
    """``embedding_bag``'s mean backward as PyTorch's CPU kernels compute it (``embedding_bag_algorithm(reciprocal=True)``):
    each pick's gradient is g times a rounded reciprocal r of its bag's count n, not g / n. ``path="dense"``
    (``sparse=False``): r = fl_F(fl_Hm(... fl_H1(fl_64(1 / n)))), the formats H ``held``, and each table element the
    sum over its picks of r g, one product call whose compute format is the table's format F unless ``compute`` names
    another (the kernel adds into the table row in F). ``path="sparse"``: r = fl_F(1 / n'), n' the count as F reads it
    (through float32 for float16 and bfloat16), each pick's product stored in F, and the ``scatter_add`` call on them.
    The bounds are measured from the operation's reference, the exact sum of the g / n rounded once, and need not hold
    it (``proofs/embedding_bag.md``). Its forward is the operation's. No ``run()`` and no normal answer of its own."""

    op = "embedding_bag"

    def __init__(self, path: str, held) -> None:
        if path not in ("dense", "sparse"):
            raise ValueError(f"embedding_bag_algorithm's path is 'dense' or 'sparse', got {path!r}")
        if held is not None and path != "dense":
            raise ValueError("embedding_bag_algorithm takes held with path='dense' only: the sparse path's reciprocal is fixed")
        self.path = path
        self.held, self._steps = (None, None) if held is None else held_steps("embedding_bag_algorithm", held, ())
        self.name = f"embedding_bag_reciprocal_{path}"
        self.description = (f"embedding_bag's mean backward with grad times a rounded reciprocal of the bag's count ({path} path"
                             f"{'' if held is None else ', 1 / n held in ' + ', then '.join(f.name for f in self._steps)})")

    def _gradient(self, input, weight, grad, offsets, include_last_offset, padding_idx, dtype, rounding, overflow, compute, workers) -> tuple:
        """The method's ``grad_weight`` result, and the compute format its queries take."""
        T, bags, G, out, encoded, picks, sent, index = _backward_inputs(input, weight, grad, offsets, "mean", None, include_last_offset,
                                                                         padding_idx, dtype, rounding, overflow)
        fmt = T.array.dtype
        # the dense cast's default: bfloat16 is built from a float, float16 directly (the ARM CPUs)
        held = self._steps if self._steps is not None else [float32] if fmt == bfloat16 else []
        found = _mean_gradient(G, bags, picks, sent, index, fmt, out, rounding, overflow, encoded, workers, self.path, held)
        return found, fmt if compute is None and self.path == "dense" else compute

    @ieee
    def backward_tolerance(self, input, weight, grad, offsets=None, *, include_last_offset: bool = False, padding_idx=None,
                           dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                           compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                           workers: int | None = None) -> Array:
        """Worst-case ``|output - embedding_bag.backward(...).rounded.grad_weight|`` per element (mode mean) over this
        method's finite outputs, as ``Result.tolerance`` describes; the arguments are the backward's and its own."""
        check_standard(standard)
        check_ulps(ulps)
        found, C = self._gradient(input, weight, grad, offsets, include_last_offset, padding_idx, dtype, rounding, overflow, compute, workers)
        return found.tolerance(C, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)

    @ieee
    def backward_finite_range(self, input, weight, grad, offsets=None, *, include_last_offset: bool = False, padding_idx=None,
                              dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                              compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                              workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite ``grad_weight`` per element; the arguments are ``backward_tolerance``'s."""
        check_standard(standard)
        check_ulps(ulps)
        found, C = self._gradient(input, weight, grad, offsets, include_last_offset, padding_idx, dtype, rounding, overflow, compute, workers)
        return found.finite_range(C, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)

    @ieee
    def backward_may_be(self, kind: str, input, weight, grad, offsets=None, *, include_last_offset: bool = False, padding_idx=None,
                        dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                        compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                        workers: int | None = None) -> Array:
        """Where ``grad_weight`` may be ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``); the arguments after ``kind`` are
        ``backward_tolerance``'s."""
        check_standard(standard)
        check_ulps(ulps)
        found, C = self._gradient(input, weight, grad, offsets, include_last_offset, padding_idx, dtype, rounding, overflow, compute, workers)
        return found.may_be(kind, C, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)

    @ieee
    def backward_covers(self, output, input, weight, grad, offsets=None, *, include_last_offset: bool = False, padding_idx=None,
                        dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                        compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                        workers: int | None = None) -> Array:
        """Where ``grad_weight`` can be ``output``'s value; the arguments after ``output`` are ``backward_tolerance``'s."""
        check_standard(standard)
        check_ulps(ulps)
        found, C = self._gradient(input, weight, grad, offsets, include_last_offset, padding_idx, dtype, rounding, overflow, compute, workers)
        return found.covers(output, C, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)


def embedding_bag_algorithm(*, reciprocal: bool = False, path: str = "dense", held=None) -> EmbeddingBagAlgorithm:
    """A named method of ``embedding_bag``'s mean backward: ``reciprocal=True``, PyTorch's CPU kernels, which multiply
    each gradient by a rounded reciprocal of its bag's count instead of dividing. ``path="dense"`` is ``sparse=False``:
    1 / n in float64, cast to the table's format F through ``held`` (a format or a sequence of formats; default F alone,
    and float32 then F for bfloat16, the ARM CPUs' casts; the x86 CPU's float16 cast is ``held=("float32", "float16")``:
    float16, n = 8283 gives 0x1.fa4p-14 directly and 0x1.fa8p-14 through float32), the products added into each table
    row in F. ``path="sparse"`` is ``sparse=True``: 1 / n' in F for the count n' as F reads it (bfloat16 reads 257 as
    256). The bounds are measured from ``embedding_bag.backward``'s reference. Proof: ``proofs/embedding_bag.md``,
    embedding_bag_algorithm(reciprocal=True)."""
    if reciprocal is not True:
        raise ValueError(f"embedding_bag_algorithm takes its method, reciprocal=True, got {reciprocal!r}")
    return EmbeddingBagAlgorithm(path, held)


def _max_sent(T: Operand, G: Operand, bags: _Bags, workers) -> Result:
    """Mode max's gradient of each pick, in pick order (``(picks, dim)``): ``max``'s backward along each bag, in
    ``grad``'s format, bags of one size one call."""
    from .extrema import _max_backward

    dim = bags.dim
    results, placed = [], []
    first, at = [], 0
    for picks in bags.bags:
        first.append(at)
        at += len(picks)
    for n, members in sorted(bags.groups().items()):
        if n == 0:
            continue
        count = len(members)
        picked = T.take([r * dim + d for b in members for r, _ in bags.bags[b] for d in range(dim)], (count, n, dim))
        grads = G.take([b * dim + d for b in members for d in range(dim)], (count, dim))
        results.append(_max_backward(picked, grads, 1, dtype=G.array.dtype, workers=workers)["grad_x"])
        placed.extend((first[b] + j) * dim + d for b in members for j in range(n) for d in range(dim))
    if not results:
        return G.take([], (0, dim))
    back = [0] * len(placed)
    for slot, target in enumerate(placed):
        back[target] = slot
    return Result._joined("embedding_bag.backward", results, back, (at, dim))


def _contributions(picks: list, rows: int, dim: int) -> dict:
    """The table's elements grouped by how many picks reach them: {count: (elements, per element its picks' numbers in
    pick order)}; untouched elements under count 0, with None for their picks."""
    per_row: dict = {}
    for i, (_, r, _) in enumerate(picks):
        per_row.setdefault(r, []).append(i)
    groups: dict = {}
    for r, found in per_row.items():
        group = groups.setdefault(len(found), ([], []))
        for d in range(dim):
            group[0].append(r * dim + d)
            group[1].append(found)
    untouched = [r * dim + d for r in range(rows) if r not in per_row for d in range(dim)]
    if untouched:
        groups[0] = (untouched, None)
    return groups


def _contributions_product(G: Operand, bags: _Bags, picks: list, column, out: Format, rounding, overflow, workers) -> Result:
    """Each table element's gradient as the sum over its picks of a coefficient times g (``conj(w) g`` with weights, ``r
    g`` in ``embedding_bag_algorithm``'s dense path): one product call of the gradients sent to it and their
    coefficients, ``column(members, shape)``, per number of picks; an element no pick reaches is an exact +0."""
    dim, rows = bags.dim, bags.rows
    results, placed = [], []
    for count, (elements, members) in sorted(_contributions(picks, rows, dim).items()):
        placed.extend(elements)
        if count == 0:
            results.append(_exact_zeros("embedding_bag.backward", "C", out, (len(elements),)))
            continue
        sent = [picks[i][0] * dim + e % dim for e, found in zip(elements, members) for i in found]
        terms = G.take(sent, (len(elements), 1, count))
        results.append(product("embedding_bag.backward", terms, column(members, (len(elements), count, 1)), out, rounding, overflow, G.array.dtype,
                               name="C", workers=workers))
    return assembled("embedding_bag.backward", "out", results, placed, (rows, dim), out, "correctly_rounded")


def _mean_reference(G: Operand, bags: _Bags, picks: list, sizes: list, out: Format, rounding, overflow: str, workers) -> tuple:
    """The mean's gradient's reference: per table element the exact sum over its picks of ``g / n`` rounded once. With
    L the least common multiple of the sizes of the bags a row's picks come from, that is the exact sum of ``(L / n) g``
    over L: one product call per number of picks and L, with L as its divisor; the rows whose L passes int64 are formed
    in the C with L as a big integer (``csrc/bags.c``)."""
    dim, rows = bags.dim, bags.rows
    results, placed = [], []
    wide_rows: list = []  # the rows past int64, each with its picks
    for count, (elements, members) in sorted(_contributions(picks, rows, dim).items()):
        if count == 0:
            placed.extend(elements)
            results.append(_exact_zeros("embedding_bag.backward", "C", out, (len(elements),)))
            continue
        by_l: dict = {}
        for e, found in zip(elements, members):
            group = by_l.setdefault(math.lcm(*{sizes[i] for i in found}), ([], []))
            group[0].append(e)
            group[1].append(found)
        for L, (els, mems) in sorted(by_l.items()):
            if L >= 2**62:
                wide_rows.extend((e // dim, found) for e, found in zip(els, mems) if e % dim == 0)
                continue
            placed.extend(els)
            coefficients = Operand(Array(int64, (len(els), 1, count), _pyarray("q", [L // sizes[i] for found in mems for i in found]).tobytes()))
            sent = [picks[i][0] * dim + e % dim for e, found in zip(els, mems) for i in found]
            results.append(product("embedding_bag.backward", coefficients, G.take(sent, (len(els), count, 1)), out, rounding, overflow, G.array.dtype,
                                   name="C", workers=workers, divisor=L))
    if wide_rows:
        results.append(_wide_rows(G, wide_rows, picks, sizes, dim, out, rounding, overflow, workers))
        placed.extend(r * dim + d for r, _ in wide_rows for d in range(dim))
    found = assembled("embedding_bag.backward", "out", results, placed, (rows, dim), out, "correctly_rounded")
    return found._single(), found.exact


def _wide_rows(G: Operand, wide_rows: list, picks: list, sizes: list, dim: int, out: Format, rounding, overflow, workers) -> Result:
    """The reference at the rows whose L passes int64, row by row, from ``_native.bag_mean_reference``."""
    from ..exact import ExactArray
    from ..result import exact_bounds

    start, bag, n = [0], [], []
    for _, found in wide_rows:
        bag += [picks[i][0] for i in found]
        n += [sizes[i] for i in found]
        start.append(len(bag))
    rnd, ovf = _float_codes(out, rounding, overflow)
    total = len(wide_rows) * dim
    tiles = _native.tiles(total, 1 << 12)
    arguments = (bytes(G.array.buffer), G.array.dtype._layout, G.array.byteorder == "big", out._layout, dim, _pyarray("q", start).tobytes(),
                 _pyarray("q", bag).tobytes(), _pyarray("q", n).tobytes(), rnd, ovf)
    found = _native.run([functools.partial(_native.bag_mean_reference, *arguments, i0, i1) for i0, i1 in tiles], workers)
    encodings, flags, midpoints = _native.joined(found, 3)
    rounded = Array(out, (total,), encodings)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"C": exact_bounds(rounded)}

    return Result("embedding_bag.backward", "correctly_rounded", {"C": rounded}, {"C": ExactArray._from_storage((total,), 1, flags, midpoints)}, tolerance,
                  None, None)


__all__ = ["embedding_bag", "embedding_bag_algorithm", "EmbeddingBagAlgorithm", "scatter_add"]
