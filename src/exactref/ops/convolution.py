"""``convolution`` (category ``nn.conv``), with its transposed form.

The contraction with padding: every output is one exact sum of products, an input window
times a weight vector, plus its bias, rounded once. The outputs are computed in tiles, each
tile one call of matmul's product (gemm with a bias), whose rows are the gathered windows and
whose columns are the weights of a group's output channels. A padded position is a term whose
factor is an exact zero. The normal tolerance covers a sequential sum in either nesting of the
loops, over the input channels and then the kernel positions or the other way round
(``proofs/convolution.md``).
"""

from __future__ import annotations

import itertools
import math

from .._array import Array, row_major_strides
from .._fenv import ieee
from ..boundaries import OpSpec, Uses, register
from ..formats import Format, Rounding
from ..result import Result
from ._operands import Operand, concatenated, grad_operand, operand, promoted_format
from ._product_core import assembled, combined, product
from ._rounding import encode_options, output_format
from .any_of import _widest
from .gemm import _gemm, _scalar
from .reduction import sum as _sum

register(
    OpSpec(
        "convolution",
        boundaries={"contraction": Uses("gemm", "each output: its input window times the weights, plus the bias")},
        guarantee="correctly_rounded",
        limitations=("real floating-point formats", "padding is with zeros: other padding modes are a pad first"),
    )
)
register(
    OpSpec(
        "convolution.backward",
        boundaries={
            "grad_input": Uses("matmul", "grad spread back through the weights: the transposed contraction"),
            "grad_weight": Uses("matmul", "the input windows times grad, summed over the batch and the positions"),
            "grad_bias": Uses("sum", "grad summed over the batch and the positions"),
        },
        guarantee="correctly_rounded",
    )
)

_TILE = 1 << 21  # gathered window elements per product call


def _ints(value, d: int, what: str, least: int) -> tuple:
    if isinstance(value, int) and not isinstance(value, bool):
        found = (value,) * d
    elif isinstance(value, (tuple, list)):
        found = tuple(value)
    else:
        raise TypeError(f"{what} must be an int or {d} ints, got {value!r}")
    if len(found) != d or any(isinstance(v, bool) or not isinstance(v, int) for v in found):
        raise TypeError(f"{what} must be an int or {d} ints, got {value!r}")
    if any(v < least for v in found):
        raise ValueError(f"{what} must be at least {least}, got {value!r}")
    return found


class _Grid:
    """The positions a convolution relates: position ``s`` of the small grid reads, through kernel
    position ``k``, position ``l = s * stride - padding + k * dilation`` of the large grid in each
    dimension. ``taps[s][k]`` is that large position (row-major), or -1 where it falls in the
    padding; ``sources[l][k]`` is the small position that reaches ``l`` through ``k``, or -1."""

    def __init__(self, small: tuple, large: tuple, kernel: tuple, stride: tuple, padding: tuple, dilation: tuple) -> None:
        self.small, self.large, self.kernel = small, large, kernel
        self.Ps, self.Pl, self.Kp = math.prod(small), math.prod(large), math.prod(kernel)
        steps = row_major_strides(large)
        forward = []  # per dimension, [s][k]: the large coordinate times its stride, or None
        for d in range(len(small)):
            table = []
            for s in range(small[d]):
                row = []
                for k in range(kernel[d]):
                    at = s * stride[d] - padding[d] + k * dilation[d]
                    row.append(at * steps[d] if 0 <= at < large[d] else None)
                table.append(row)
            forward.append(table)
        self.taps = [[self._joined(forward, s, k) for k in itertools.product(*(range(n) for n in kernel))] for s in itertools.product(*(range(n) for n in small))]
        steps = row_major_strides(small)
        backward = []  # per dimension, [l][k]: the small coordinate times its stride, or None
        for d in range(len(small)):
            table = []
            for at in range(large[d]):
                row = []
                for k in range(kernel[d]):
                    s, rest = divmod(at + padding[d] - k * dilation[d], stride[d])
                    row.append(s * steps[d] if not rest and 0 <= s < small[d] else None)
                table.append(row)
            backward.append(table)
        self.sources = [[self._joined(backward, at, k) for k in itertools.product(*(range(n) for n in kernel))] for at in itertools.product(*(range(n) for n in large))]

    @staticmethod
    def _joined(tables: list, position: tuple, k: tuple) -> int:
        total = 0
        for table, p, q in zip(tables, position, k):
            part = table[p][q]
            if part is None:
                return -1
            total += part
        return total


class _Layout:
    """One convolution's relation between a small tensor S (batch, Cs, small grid) and a large one L
    (batch, Cl, large grid) through a weight (Cs, Cl / groups, kernel): the forward's output is S
    and its input L, and for the transposed form the other way round."""

    def __init__(self, batch: int, Cs: int, Cl: int, groups: int, grid: _Grid) -> None:
        self.batch, self.Cs, self.Cl, self.groups, self.grid = batch, Cs, Cl, groups, grid
        self.Cs_g, self.Cl_g = Cs // groups, Cl // groups
        self.small_shape = (batch, Cs) + grid.small
        self.large_shape = (batch, Cl) + grid.large
        self.weight_shape = (Cs, self.Cl_g) + grid.kernel

    def _order(self, channels: int, kernel_major: bool) -> list:
        Kp = self.grid.Kp
        if kernel_major:
            return [(c, k) for k in range(Kp) for c in range(channels)]
        return [(c, k) for c in range(channels) for k in range(Kp)]

    def to_small(self, kernel_major: bool):
        """The tiles of S = sum over (cl, k) of L[cl, l(s, k)] w[cs, cl, k]: per tile the indices of the
        rows' terms in L (-1: a zero), the rows, the terms per row, the indices of the columns' weights,
        the columns, the outputs' positions in S, and their channels."""
        grid, Kp = self.grid, self.grid.Kp
        order = self._order(self.Cl_g, kernel_major)
        T = len(order)
        step = max(1, _TILE // max(T, 1))
        places = [(n, s) for n in range(self.batch) for s in range(grid.Ps)]
        for g in range(self.groups):
            b_index = [((g * self.Cs_g + j) * self.Cl_g + c) * Kp + k for c, k in order for j in range(self.Cs_g)]
            for start in range(0, len(places), step):
                tile = places[start : start + step]
                a_index = []
                for n, s in tile:
                    taps, base = grid.taps[s], (n * self.Cl + g * self.Cl_g) * grid.Pl
                    a_index.extend(-1 if taps[k] < 0 else base + c * grid.Pl + taps[k] for c, k in order)
                targets = [(n * self.Cs + g * self.Cs_g + j) * grid.Ps + s for n, s in tile for j in range(self.Cs_g)]
                channels = [g * self.Cs_g + j for _ in tile for j in range(self.Cs_g)]
                yield a_index, len(tile), T, b_index, self.Cs_g, targets, channels

    def to_large(self, kernel_major: bool):
        """The tiles of L = sum over (cs, k) of S[cs, s(l, k)] w[cs, cl, k], as ``to_small`` gives them. A position
        of L is reached through some kernel positions only, and a term it does not have is left out of its row:
        the positions are grouped by the kernel positions that reach them, in the order the groups first appear,
        and every tile holds rows of one group (no terms at all: T = 0)."""
        grid, Kp = self.grid, self.grid.Kp
        reached: dict = {}
        for at, sources in enumerate(grid.sources):
            reached.setdefault(tuple(k for k in range(Kp) if sources[k] >= 0), []).append(at)
        for g in range(self.groups):
            for kernel, positions in reached.items():
                order = [(c, k) for k in kernel for c in range(self.Cs_g)] if kernel_major else [(c, k) for c in range(self.Cs_g) for k in kernel]
                T = len(order)
                step = max(1, _TILE // max(T, 1))
                b_index = [((g * self.Cs_g + c) * self.Cl_g + j) * Kp + k for c, k in order for j in range(self.Cl_g)]
                places = [(n, at) for at in positions for n in range(self.batch)]
                for start in range(0, len(places), step):
                    tile = places[start : start + step]
                    a_index = []
                    held, offsets = -1, []
                    for n, at in tile:
                        if at != held:
                            sources, held = grid.sources[at], at
                            offsets = [c * grid.Ps + sources[k] for c, k in order]
                        base = (n * self.Cs + g * self.Cs_g) * grid.Ps
                        a_index.extend([base + o for o in offsets])
                    targets = [(n * self.Cl + g * self.Cl_g + j) * grid.Pl + at for n, at in tile for j in range(self.Cl_g)]
                    channels = [g * self.Cl_g + j for _ in tile for j in range(self.Cl_g)]
                    yield a_index, len(tile), T, b_index, self.Cl_g, targets, channels

    def to_weight(self):
        """The tiles of dw[cs, cl, k] = sum over (n, s) of L[n, cl, l(s, k)] S[n, cs, s]: per tile the
        indices of the rows' terms in L (-1: a zero), the rows, the terms per row, the indices of the
        columns' terms in S, the columns, and the outputs' positions in the weight."""
        grid, Kp = self.grid, self.grid.Kp
        T = self.batch * grid.Ps
        step = max(1, _TILE // max(T, 1))
        for g in range(self.groups):
            b_index = [(n * self.Cs + g * self.Cs_g + j) * grid.Ps + s for n in range(self.batch) for s in range(grid.Ps) for j in range(self.Cs_g)]
            rows = [(c, k) for c in range(self.Cl_g) for k in range(Kp)]
            for start in range(0, len(rows), step):
                tile = rows[start : start + step]
                a_index = []
                for c, k in tile:
                    for n in range(self.batch):
                        base = (n * self.Cl + g * self.Cl_g + c) * grid.Pl
                        a_index.extend(-1 if taps[k] < 0 else base + taps[k] for taps in grid.taps)
                targets = [((g * self.Cs_g + j) * self.Cl_g + c) * Kp + k for c, k in tile for j in range(self.Cs_g)]
                yield a_index, len(tile), T, b_index, self.Cs_g, targets, None


def _with_zero(X: Operand, fmt: Format) -> tuple:
    """``X`` in ``fmt`` as a flat operand with one exact +0 after its elements, and that zero's position."""
    flat = X.converted(fmt)
    flat = flat.take(range(flat.array.size), (flat.array.size,))
    zero = Operand(Array.from_values(fmt, (1,), [0.0]))
    return concatenated(flat, zero), flat.array.size


def _contraction(op: str, name: str, tiles, rows_from: Operand, zero_at: int, columns_from: Operand, bias: Operand | None, shape: tuple, out: Format,
                 fmt: Format, rounding, overflow, workers, backward=None, both_orders=None) -> Result:
    """The result assembled from tiles of product calls: ``tiles(kernel_major)`` yields them in one
    order of each row's terms (``both_orders`` None: one order only), ``rows_from`` holds the rows'
    terms with a zero at ``zero_at``, ``columns_from`` the columns', and ``bias`` the value added to
    each output by its channel. With both orders, the normal tolerance is the wider of the two
    orders' at each output. A term at -1 is the exact zero; a tile of rows with no terms (T = 0)
    is the empty sum (``proofs/convolution.md``)."""
    one = _scalar(1, fmt, "alpha")
    column_pool = columns_from.take(range(columns_from.array.size), (columns_from.array.size,))

    def run(kernel_major: bool) -> tuple:
        results, placed = [], []
        for a_index, rows, T, b_index, cols, targets, channels in tiles(kernel_major):
            if T:
                A = rows_from.take([zero_at if i < 0 else i for i in a_index], (rows, T))
                B = column_pool.take(b_index, (T, cols))
            else:
                # rows with no term: the empty sum, as one product of exact zeros
                A = rows_from.take([zero_at] * rows, (rows, 1))
                B = rows_from.take([zero_at] * cols, (1, cols))
            if bias is None:
                results.append(product(op, A, B, out, rounding, overflow, fmt, name=name, workers=workers))
            else:
                results.append(_gemm(op, A, B, bias.take(channels, (rows, cols)), one, one, out, rounding, overflow, fmt, name, None, workers))
            placed.extend(targets)
        return results, placed

    first, placed = run(False)
    other: list = []

    def bounds_of(compute, ulps, flush, standard, workers=None) -> list:
        found = [r._bounds_of(compute, ulps, flush, standard, workers) for r in first]
        if standard == "normal" and both_orders:
            # a sequential sum in either nesting of the loops: the wider of the two orders' bounds
            if not other:
                other.extend(run(True)[0])
            second = [r._bounds_of(compute, ulps, flush, standard, workers) for r in other]
            found = [_widest(r._single(), [a, b], workers) for r, a, b in zip(first, found, second)]
        return found

    return assembled(op, name, first, placed, shape, out, "correctly_rounded", backward, bounds_of)


def _problem(op: str, input, weight, bias, stride, padding, dilation, groups, transposed, output_padding) -> tuple:
    """The operands and the layout of a convolution, checked."""
    X, W = operand(input), operand(weight)
    B = None if bias is None else operand(bias)
    for name, Z in (("input", X), ("weight", W)) + ((("bias", B),) if B is not None else ()):
        if Z.array.dtype.kind != "float":
            raise TypeError(f"{op} takes real floating-point formats, got {Z.array.dtype.name} for {name}")
    d = W.array.ndim - 2
    if d < 1 or X.array.ndim != d + 2:
        raise ValueError(f"input must have a batch, a channel and {max(d, 1)} spatial dimensions for a weight of shape {W.array.shape}, got {X.array.shape}")
    if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
        raise ValueError(f"groups must be a positive int, got {groups!r}")
    stride, dilation = _ints(stride, d, "stride", 1), _ints(dilation, d, "dilation", 1)
    padding, output_padding = _ints(padding, d, "padding", 0), _ints(output_padding, d, "output_padding", 0)
    batch, channels = X.array.shape[:2]
    spatial, kernel = X.array.shape[2:], W.array.shape[2:]
    if not transposed:
        if any(output_padding):
            raise ValueError("output_padding applies to a transposed convolution only")
        Cs, Cl = W.array.shape[0], channels
        if Cl % groups or Cs % groups or W.array.shape[1] != Cl // groups:
            raise ValueError(f"weight of shape {W.array.shape} does not fit {channels} input channels in {groups} groups")
        small = tuple((n + 2 * p - a * (k - 1) - 1) // s + 1 for n, p, a, k, s in zip(spatial, padding, dilation, kernel, stride))
        large = spatial
    else:
        Cs, Cl = channels, W.array.shape[1] * groups
        if Cs % groups or W.array.shape[0] != Cs:
            raise ValueError(f"weight of shape {W.array.shape} does not fit {channels} input channels in {groups} groups")
        if any(o >= max(s, a) for o, s, a in zip(output_padding, stride, dilation)):
            raise ValueError(f"output_padding must be smaller than the stride or the dilation, got {output_padding}")
        small = spatial
        large = tuple((n - 1) * s - 2 * p + a * (k - 1) + o + 1 for n, s, p, a, k, o in zip(spatial, stride, padding, dilation, kernel, output_padding))
    if any(n < 1 for n in small + large):
        raise ValueError(f"the output would have no elements: input {X.array.shape}, weight {W.array.shape}")
    out_channels = Cl if transposed else Cs
    if B is not None and B.array.shape != (out_channels,):
        raise ValueError(f"bias must have shape ({out_channels},), got {B.array.shape}")
    layout = _Layout(batch, Cs, Cl, groups, _Grid(small, large, kernel, stride, padding, dilation))
    fmt = promoted_format([Z.array.dtype for Z in (X, W) + ((B,) if B is not None else ())])
    return X, W, B, layout, fmt


@ieee
def convolution(input, weight, bias=None, *, stride=1, padding=0, dilation=1, groups: int = 1, transposed: bool = False, output_padding=0,
                dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                workers: int | None = None) -> Result:
    """The convolution of ``input`` (batch, channels, then any number of spatial dimensions)
    with ``weight`` (output channels, input channels per group, then the kernel), plus ``bias``
    per output channel: ``torch.nn.functional.conv1d``, ``conv2d`` and ``conv3d``, and with
    ``transposed`` their ``conv_transpose`` forms, whose weight is (input channels, output
    channels per group, kernel).

    ``stride``, ``padding`` (with zeros, on both sides), ``dilation`` and ``output_padding``
    (the transposed form's) are an int or one int per spatial dimension. Each output element
    is the exact sum of its products plus its bias, rounded once to ``dtype`` (default: the
    operands' promoted format). Real floating-point formats. An exact zero output is +0 (-0
    when rounding toward -inf).

    ``tolerance()`` bounds an implementation that adds an output's products one at a time in
    the compute format, each rounded or fused into its addition, and the bias first or last.
    By default the products are added in either nesting of the loops, over the input
    channels and then the kernel positions or the other way round, and the tolerance is the
    wider of the two at each output; ``standard="any_order"`` allows any order, as blocked
    and transposed kernels need. ``normal()`` adds them channel by channel, in the weight's
    own layout. A padded position is a product with an exact zero. The operands may also be
    earlier results. Another padding mode, or padding that differs between the two sides, is
    a pad first. Proof: ``proofs/convolution.md``.
    """
    X, W, B, layout, fmt = _problem("convolution", input, weight, bias, stride, padding, dilation, groups, transposed, output_padding)
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    options = dict(stride=stride, padding=padding, dilation=dilation, groups=groups, transposed=transposed, output_padding=output_padding)

    def backward(grad, **more):
        return _convolution_backward(X, W, grad, B, **options, **more)

    pool, zero_at = _with_zero(X, fmt)
    tiles = layout.to_large if transposed else layout.to_small
    shape = layout.large_shape if transposed else layout.small_shape
    return _contraction("convolution", "output", tiles, pool, zero_at, W.converted(fmt), None if B is None else B.converted(fmt), shape, out, fmt, rounding,
                        overflow, workers, backward, both_orders=True)


@ieee
def _convolution_backward(input, weight, grad, bias=None, *, stride=1, padding=0, dilation=1, groups: int = 1, transposed: bool = False, output_padding=0,
                          dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                          workers: int | None = None) -> Result:
    """Gradients of ``convolution(input, weight, bias, ...)`` for the output gradient ``grad``.

    ``grad_input`` is ``grad`` spread back through the weights (the transposed contraction, or
    for a transposed convolution the plain one), ``grad_weight`` each input window times
    ``grad`` summed over the batch and the positions, and ``grad_bias`` (with a bias) ``grad``
    summed over the batch and the positions; each element is one exact sum rounded once, in
    its operand's shape and dtype. ``grad`` must have the output's shape.
    """
    X, W, B, layout, fmt = _problem("convolution", input, weight, bias, stride, padding, dilation, groups, transposed, output_padding)
    out_shape = layout.large_shape if transposed else layout.small_shape
    G = grad_operand("convolution", grad, out_shape, fmt)
    fmt = promoted_format([fmt, G.array.dtype])
    options = dict(rounding=rounding, overflow=overflow, workers=workers)
    # the gradient lies on the forward's output side, the input on the other
    small, large = (X, G) if transposed else (G, X)
    gradients = {}
    pool, zero_at = _with_zero(G, fmt)
    tiles = layout.to_small if transposed else layout.to_large
    gradients["grad_input"] = _contraction("convolution.backward", "g", tiles, pool, zero_at, W.converted(fmt), None, X.array.shape,
                                           output_format(dtype, X.array.dtype), fmt, rounding, overflow, workers, both_orders=True)
    pool, zero_at = _with_zero(large, fmt)
    gradients["grad_weight"] = _contraction("convolution.backward", "g", lambda kernel_major: layout.to_weight(), pool, zero_at, small.converted(fmt), None,
                                            W.array.shape, output_format(dtype, W.array.dtype), fmt, rounding, overflow, workers)
    if B is not None:
        axes = (0,) + tuple(range(2, G.array.ndim))
        gradients["grad_bias"] = _sum(G, axis=axes, dtype=output_format(dtype, B.array.dtype), **options)
    return combined("convolution.backward", gradients)


convolution.backward = _convolution_backward

__all__ = ["convolution"]
