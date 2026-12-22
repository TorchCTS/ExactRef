"""``mean`` and ``var`` over chosen axes (categories ``statistics.descriptive.location`` and
``statistics.descriptive.dispersion``), and the algorithm ``var_welford``.

``mean`` is one call of matmul's product with a divisor (a proxy): the reduced elements of each
output are a row and the column is ones, and the kernel divides each exact sum by the count, so
every output is the exact mean rounded once. The tolerance is the sum's with one more step, the
division, in the compute format (``proofs/mean.md``). A complex mean takes its real and
imaginary parts separately.

``var`` is its own computation: the kernel's exact sums of the elements and of their squares
give the exact variance as one fraction, rounded once. Its default tolerance is the two-pass
method's, from ``mean``'s own bounds and a bound on the steps after it, and ``var_welford``
bounds Welford's running method under any merging of blocks (``proofs/var.md``).
"""

from __future__ import annotations

import functools
import math
from fractions import Fraction

from .. import _native
from .._array import Array, as_parts_layout, take_elements
from .._fenv import ieee
from ..algorithm import Algorithm
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, Uses, default_compute, register
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, float32, float64, get_format, uint8
from ..result import ALL, IMAG, Bounds, Result, check_standard, check_ulps, exact_bounds
from ._operands import Operand, grad_operand, operand, repeated_operand
from ._product_core import MatmulShape, _kernel_operands, combined, product, reshaped
from ._rounding import bound_precision, compute_format, encode_options, output_format
from .any_of import _widest
from .divide import _quotient
from .elementwise import add, multiply
from .reduction import _axes, _group_places, _pair_positions, _reduction_groups
from .reduction import sum as _sum
from .roots import sqrt

builtins_sum = sum

register(
    OpSpec(
        "mean",
        boundaries={
            "accumulate": Uses("sum", "the reduced elements summed"),
            "divide": Boundary("round", "sum / count"),
        },
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs raise, as in PyTorch",),
    )
)
register(
    OpSpec(
        "mean.backward",
        boundaries={"grad_x": Uses("divide", "grad / count, copied to every reduced element")},
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)

_ONE = 1


def _float_input(op: str, x):
    X = operand(x)
    if X.array.dtype.kind not in ("float", "complex"):
        raise TypeError(f"{op} takes floating-point and complex inputs, not {X.array.dtype.name}")
    return X


@ieee
def mean(x, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
         overflow: str | None = None, workers: int | None = None) -> Result:
    """The mean over ``axis`` (None: every dimension; an int or a tuple of ints), keeping the
    reduced dimensions as 1 with ``keepdims``.

    Each output element is the exact sum divided by the number of reduced elements, rounded
    once to ``dtype`` (default: the input dtype), which must be of the input's kind.
    Floating-point and complex inputs; integer and bool inputs raise, as in PyTorch. A complex
    mean takes its real and imaginary parts separately. The mean of no elements is NaN.

    ``tolerance()`` bounds PyTorch's CPU method: the sum accumulated in the compute format,
    as ``sum`` bounds it under either standard, then one division by the count, rounded there,
    then the rounding to the output. An implementation that multiplies the sum by a rounded
    factor is the chain ``multiply(sum(x, dtype=compute), factor, dtype=d)`` with ``factor``
    that value: CUDA's is the number of outputs over the number of inputs, each converted to
    the compute format and the quotient rounded there, which is the rounded ``1 / count``
    where the compute format holds both. ``x`` may also be an earlier result. Proof:
    ``proofs/mean.md``.
    """
    source = X = _float_input("mean", x)
    fmt = X.array.dtype
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    axes = _axes(axis, X.array.ndim)
    positions, outer, k, out_shape = _reduction_groups(X.array.shape, axes, keepdims)
    divisor = k if k else -1

    def backward(grad, **options):
        return _mean_backward(source, grad, axis=axis, keepdims=keepdims, **options)

    if fmt.kind != "complex":
        inner = product("mean", X.take(positions, (outer, k)), repeated_operand(_ONE, fmt.kind, k, fmt), out, rounding, overflow, fmt,
                        name="mean", exact_terms=True, workers=workers, shape=out_shape, divisor=divisor)
        return reshaped(inner, out_shape, backward)
    # A complex mean: its parts are two real means, side by side.
    parts = X.as_real()
    pair_positions = _pair_positions(X.array.shape, axes)
    component = fmt.component
    inner = product("mean", parts.take(pair_positions, (2 * outer, k)), repeated_operand(_ONE, "float", k, component), out.component,
                    rounding, overflow, component, name="mean", exact_terms=True, workers=workers, divisor=divisor)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"mean": inner._bounds_of(compute, ulps, flush, standard, workers).paired(out, out_shape)}

    def normal(compute, flush, workers=None):
        return {"mean": as_parts_layout(inner.normal(compute, flush_to_zero=flush, workers=workers), out, out_shape)}

    exact = inner.exact.paired(out_shape)
    return Result("mean", inner.guarantee, {"mean": as_parts_layout(inner._single(), out, out_shape)}, {"mean": exact}, tolerance, backward, normal)


@ieee
def _mean_backward(x, grad, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                   overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``mean(x, axis, keepdims=keepdims)`` for the output gradient ``grad``.

    ``grad_x`` holds, at every element of ``x``, the gradient of the output it was averaged
    into divided by the number of reduced elements, in ``x``'s dtype: the exact quotient
    rounded once. ``tolerance()`` bounds that one division, as ``divide`` bounds it, by the
    count or by the count as the compute format holds it, as PyTorch reads it. ``grad``
    must have the output's shape. ``x`` and ``grad`` may also be earlier results.
    """
    X = _float_input("mean", x)
    out = output_format(dtype, X.array.dtype)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    axes = _axes(axis, X.array.ndim)
    positions, outer, k, out_shape = _reduction_groups(X.array.shape, axes, keepdims)
    G = grad_operand("mean", grad, out_shape, X.array.dtype)
    # Element p of x was averaged into output source[p].
    source = _group_places(X.array.shape, axes, groups=True)
    shape = X.array.shape
    inner = _count_quotient("mean.backward", G.take(source, shape), max(k, 1), X.array.dtype, out, rounding, overflow, workers)
    return combined("mean.backward", {"grad_x": inner})


def _count_quotient(op: str, G: Operand, n: int, fmt: Format, out: Format, rounding: Rounding, overflow, workers) -> Result:
    """g / n for a count n, rounded once to ``out``: ``divide``'s quotient by n, whose bounds also hold the division by
    fl_C(n), the count as the compute format C for ``fmt`` holds it (``mean.md``, The backward; Lemma P): PyTorch
    divides by the count read in the compute format."""
    exact = _quotient(op, G, n, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
    (name,) = exact._rounded
    center = exact._rounded[name]
    others: dict = {}

    def tolerance(compute, ulps, flush, standard, workers=None):
        b = exact._bounds_of(compute, ulps, flush, standard, workers)
        held = Array.from_values(compute_format(compute, fmt), (), [n]).value(())
        h = int(held.to_fraction()) if held.is_finite else math.inf
        if h == n:
            return {name: b}
        if h not in others:
            others[h] = _quotient(op, G, h, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        return {name: _widest(center, [b, others[h]._bounds_of(compute, ulps, flush, standard, workers)], workers)}

    def normal(compute, flush, workers=None):
        return exact._normal_dict(compute, flush, workers)

    return Result(op, exact.guarantee, exact._rounded, exact._exact, tolerance, None, normal)


mean.backward = _mean_backward

register(
    OpSpec(
        "var",
        boundaries={
            "mean": Uses("mean", "the mean of the reduced elements"),
            "deviations": Boundary("round", "each element less the mean"),
            "squares": Boundary("round", "each deviation squared"),
            "accumulate": Boundary("round", "the squares summed, in any order"),
            "divide": Boundary("round", "the sum over the count less the correction"),
        },
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs raise, as in PyTorch",),
    )
)
register(
    OpSpec(
        "var.backward",
        boundaries={
            "grad_x": {
                "deviations": Uses("add", "each element less the mean"),
                "scale": Uses("multiply", "(2 / (count - correction)) * grad, then times the deviation"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)

_TILE = 1 << 12  # outputs per call into the C, each on a worker


def _correction(correction) -> Fraction:
    try:
        c = Fraction(correction)
    except (TypeError, ValueError):
        raise TypeError(f"correction must be a real number, got {correction!r}") from None
    if c.denominator > 1 << 20 or abs(c.numerator) > 1 << 60:
        raise ValueError(f"correction must be a fraction with a numerator of magnitude at most 2**60 and a denominator of at most 2**20, "
                         f"got {correction!r}")
    return c


def _real_parts(X: Operand) -> list:
    """The input's real parts as flat real operands: itself, or a complex input's real and imaginary parts."""
    size = X.array.size
    if X.array.dtype.kind != "complex":
        return [X.take(range(size), (size,))]
    parts = X.as_real()
    return [parts.take(range(q, 2 * size, 2), (size,)) for q in (0, 1)]


def _var_set(rows: Operand, like: Operand, radius: Array | None = None, flush_format=None, workers=None) -> tuple:
    """One real part's operands for var's kernel: its rows (outputs x count) times ones, and each row
    times itself, as the product kernel reads them; then the rows' radii operand, or None."""
    outer, k = rows.array.shape
    ones = repeated_operand(_ONE, "float", k, rows.array.dtype)
    first = MatmulShape(rows.array, ones.array)
    a1, parts1, ab1, bb1 = _kernel_operands(first, rows.array, ones.array, (radius, None), flush_format, workers=workers)
    across, down = like.take(range(outer * k), (outer, 1, k)), like.take(range(outer * k), (outer, k, 1))
    second = MatmulShape(across.array, down.array)
    a2, parts2, ab2, bb2 = _kernel_operands(second, across.array, down.array, workers=workers)
    radii = parts1[0][1]
    return (a1, parts1[0][0], ab1, bb1, first.m, first.n, a2, parts2[0][0], ab2, bb2, second.m, second.n), (None if radii is None else radii[0])


@functools.lru_cache(maxsize=256)
def _pytorch_tree(n: int, half: bool) -> tuple:
    """The height H and the sum S2 of ``min(na, nb) * h**2`` over the merges of PyTorch's CPU
    ``RowwiseMoments`` tree for a row of ``n`` elements (``proofs/layer_norm.md``, The CPU
    tree): each lane a sequential Welford pass over blocks of 16 vectors, the blocks merged
    by a binary cascade, then the scalar tail and the lanes merged in turn. The largest of
    each over the builds' 2, 4, 8 and 16 lanes, so the bound holds for every one. With
    ``half`` (a 16-bit input) also over the 16-bit kernel's 4, 8 and 16 float lanes, where
    each vector holds two elements per lane and a block's two passes per lane are merged
    into it in turn."""
    best_h = best_s2 = 0
    for lanes, runs in [(lanes, 1) for lanes in (2, 4, 8, 16)] + ([(lanes, 2) for lanes in (4, 8, 16)] if half else []):
        s2 = 0

        def merge(a, b):
            nonlocal s2
            if a[0] == 0:
                return b
            if b[0] == 0:
                return a
            h = max(a[1], b[1]) + 1
            s2 += min(a[0], b[0]) * h * h
            return a[0] + b[0], h

        def run(count):
            # a sequential pass over count elements: element i joins a block of i at height i
            if count == 0:
                return 0, 0
            nonlocal s2
            s2 += builtins_sum(h * h for h in range(1, count))
            return count, count - 1

        width = lanes * runs  # elements per vector
        vectors = n // width
        blocks = -(-vectors // 16) if vectors else 0
        depth = max(1, math.ceil(math.log2(blocks))) if blocks > 1 else 1
        state = run(n - vectors * width)  # the scalar tail first
        for _ in range(lanes):
            stack = [(0, 0)] * (depth + 1)
            left = vectors
            for i in range(blocks):
                step = min(16, left)
                left -= step
                for _ in range(runs):
                    stack[0] = merge(stack[0], run(step))
                mask, j = i + 1, 1
                while j < depth and mask & 1 == 0:
                    stack[j] = merge(stack[j], stack[j - 1])
                    stack[j - 1] = (0, 0)
                    mask >>= 1
                    j += 1
            for j in range(1, depth):
                stack[0] = merge(stack[0], stack[j])
            state = merge(state, stack[0])
        best_h, best_s2 = max(best_h, state[1]), max(best_s2, s2)
    return max(best_h, 1), best_s2


def _tree_states(counts: list, exact: int) -> tuple:
    """Each thread's sequential Welford pass over its elements: (count, height, count roundings) per thread and the passes'
    share of S2 (element i joins a block of i at height i). A thread's count is converted from an integer, one rounding
    past ``exact``."""
    s2 = 0
    states = []
    for c in counts:
        # the sum of h**2 for h = 1 .. c - 1
        s2 += (c - 1) * c * (2 * c - 1) // 6 if c else 0
        states.append((c, c - 1, int(c > exact)) if c else (0, 0, 0))
    return states, s2


def _merged(a: tuple, b: tuple, acc: list, exact: int) -> tuple:
    """Chan's merge of two blocks (count, height, count roundings), merging an empty one a no-op; acc[0] gains min(na, nb)
    h**2. The merged count is the sum of the two counts as the format holds them: one more rounding past ``exact``."""
    if a[0] == 0:
        return b
    if b[0] == 0:
        return a
    h = max(a[1], b[1]) + 1
    acc[0] += min(a[0], b[0]) * h * h
    return a[0] + b[0], h, max(a[2], b[2]) + int(a[0] + b[0] > exact)


def _warp_reduce(lanes: list, acc: list, exact: int) -> tuple:
    """CUDA's WarpReduce over 32 lanes: lane i merges lane i + 16, 8, 4, 2, and 1; lane 0's block."""
    lanes = lanes + [(0, 0, 0)] * (32 - len(lanes))
    for offset in (16, 8, 4, 2, 1):
        # only lanes below the offset hold a block that reaches lane 0's result
        lanes = [_merged(lanes[i], lanes[i + offset], acc, exact) for i in range(offset)]
    return lanes[0]


def _block_tree(counts: list, exact: int) -> tuple:
    """H, S2, and the most count roundings of a block's threads (counts per thread, a multiple of 32 threads): each warp's
    WarpReduce, then the warps' results by a second WarpReduce in warp 0."""
    states, s2 = _tree_states(counts, exact)
    acc = [s2]
    warps = [_warp_reduce(states[w : w + 32], acc, exact) for w in range(0, len(states), 32)]
    top = _warp_reduce(warps, acc, exact) if len(warps) > 1 else warps[0]
    return top[1], acc[0], top[2]


def _strided(total: int, threads: int, unit: int) -> list:
    """Elements per thread where thread t takes the units t, t + threads, ... of `unit` elements each (the last unit may
    be short: none here, as the callers' totals are multiples)."""
    units = total // unit
    return [unit * len(range(t, units, threads)) for t in range(threads)]


@functools.lru_cache(maxsize=256)
def _cuda_tree(n: int, D: int, G: int, vec: int, p: int) -> tuple:
    """The height H, the sum S2 of ``min(na, nb) h**2`` over the merges, and the most roundings in any count, of CUDA's
    group_norm statistics trees for a group of ``n`` elements of ``D`` channels among ``G`` groups, ``vec`` elements to 16
    bytes, counts held in a format of precision ``p`` (PyTorch 2.15, ``group_norm_kernel.cu`` and ``block_reduce.cuh``;
    ``proofs/group_norm.md``, CUDA's tree): the largest of each over the trees it may take. ``RowwiseMomentsCUDAKernel``:
    512 threads (32 below 512 elements), thread t a sequential pass over the 16-byte vectors t, t + 512, ... (or single
    elements where n is not a multiple of ``vec``, or the data is not aligned), then each warp's WarpReduce and the warps'
    results by a second; the channels-last kernel takes the same tree on single elements; for D of 1 or 2 with G >= 4,
    ``RowwiseMomentsChannelsLastSmallDCUDAKernel``: 256 / (4 D) threads to a channel, each a sequential pass over every
    (256 / (4 D))th position, then one thread merging them all in turn. A count is exact up to 2**p; past that, each
    conversion of a thread's count and each sum of two counts is one rounding (``WelfordOps``' ``nf``)."""
    if n <= 1:
        return 1, 0, 0
    exact = 1 << p
    threads = 512 if n >= 512 else 32
    trees = [_block_tree(_strided(n, threads, 1), exact)]
    if n % vec == 0 and vec > 1:
        trees.append(_block_tree(_strided(n, threads, vec), exact))
    if D in (1, 2) and G >= 4 and n % D == 0:
        per = 256 // (4 * D)
        hw = n // D
        states, s2 = _tree_states([len(range(t, hw, per)) for _ in range(D) for t in range(per)], exact)
        acc = [s2]
        top = (0, 0, 0)
        for state in states:
            top = _merged(top, state, acc, exact)
        trees.append((top[1], acc[0], top[2]))
    return max(1, max(t[0] for t in trees)), max(t[1] for t in trees), max(t[2] for t in trees)


@functools.lru_cache(maxsize=256)
def _rows_tree(n: int, p: int) -> tuple:
    """H, S2, and the most count roundings of CUDA layer_norm's ``RowwiseMomentsCUDAKernel`` for a row of ``n`` elements,
    counts held in a format of precision ``p`` (PyTorch 2.15, ``layer_norm_kernel.cu`` and ``block_reduce.cuh``;
    ``proofs/layer_norm.md``, CUDA's trees): 512 threads, thread t a sequential pass over the elements t, t + 512, ...,
    then each warp's WarpReduce and the 16 warps' results by a second."""
    if n <= 1:
        return 1, 0, 0
    return _block_tree(_strided(n, 512, 1), 1 << p)


# ---- CUDA batch_norm's statistics trees, per level (proofs/var.md, The tree lemma per level; proofs/batch_norm.md)

def _up(q) -> float:
    """A rational rounded up to a float64 value (a dyadic the C reads exactly)."""
    q = Fraction(q)
    f = float(q)
    return math.nextafter(f, math.inf) if Fraction(f) < q else f


class _Level:
    """A block's mean bound E = alpha u(3 D + R) + beta u R + kappa eta (each coefficient rounded up) and the merges'
    W = the sum of min(na, nb) (2.02 E + u D)**2 as a quadratic form in (u(3D+R), u R, u D, eta), with its count and
    height."""

    __slots__ = ("n", "h", "alpha", "beta", "kappa")

    def __init__(self, n, h, alpha, beta, kappa):
        self.n, self.h, self.alpha, self.beta, self.kappa = n, h, alpha, beta, kappa


def _form_add(W: list, scale, alpha, beta, kappa) -> None:
    """W += scale (2.02 E + u D)**2 for E's coefficients: (a A + b B + C + k H)**2 with A = u(3D+R), B = u R, C = u D, H = eta."""
    a, b, k = Fraction(202, 100) * alpha, Fraction(202, 100) * beta, Fraction(202, 100) * kappa
    terms = {"AA": a * a, "AB": 2 * a * b, "AC": 2 * a, "AH": 2 * a * k, "BB": b * b, "BC": 2 * b, "BH": 2 * b * k, "CC": 1, "CH": 2 * k, "HH": k * k}
    for i, name in enumerate(_FORM):
        W[i] = _up(Fraction(W[i]) + scale * terms[name])


_FORM = ("AA", "AB", "AC", "AH", "BB", "BC", "BH", "CC", "CH", "HH")


def _run_levels(c: int, u: Fraction, W: list, exact: int | None = None) -> _Level:
    """A thread's sequential Welford pass of c elements: each added element grows E to E' = (E + 1.01 A + 3 eta) /
    (1 - 7.07 u) (var.md's per-level step; a division by a rounded reciprocal within 1.65 u is inside its budget), and W
    gains the add's (2.02 E' + u D)**2 (min(na, nb) = 1): its term's factor fl(x - m') carries the new mean's error. With
    ``exact`` (cuDNN's reciprocal of the count, rcp.approx(k)), an add whose count k is past ``exact`` takes the count's
    own rounding too, 0.66 u beyond that budget: E' = (E + 1.235 A + 3 eta) / (1 - 8.42 u) (var.md, Counts past the
    format's exact integers)."""
    alpha = beta = kappa = 0.0
    shrink = 1 - Fraction(707, 100) * u
    # the add past exact: 1.02 (0.66 u)(D + 2 E), with u D <= A / 3
    shrink_past = 1 - Fraction(842, 100) * u
    for k in range(2, c + 1):
        past = exact is not None and k > exact
        step, divisor = (Fraction(1235, 1000), shrink_past) if past else (Fraction(101, 100), shrink)
        alpha = _up((Fraction(alpha) + step) / divisor)
        beta = _up(Fraction(beta) / divisor)
        kappa = _up((Fraction(kappa) + 3) / divisor)
        _form_add(W, 1, alpha, beta, kappa)
    return _Level(c, max(c - 1, 0), alpha, beta, kappa)


class _Counts:
    """How PyTorch's batch_norm kernel holds its counts, for the merges' bounds: ``ub`` the compute format's unit roundoff
    (the unit E's coefficients count in), ``exact`` the largest count the compute format holds exactly (n and o_n are
    converted to it), and the merge's factor 1 / fmaxf(1, n + o_n), whose count is converted to float32 whatever the
    format: exact up to 2**24, else within 2**-24 of itself. ``s`` is the largest merge's sum-of-squares term's relative
    error in units of ub (5.1 with exact counts)."""

    __slots__ = ("ub", "exact", "s")

    def __init__(self, p: int) -> None:
        self.ub, self.exact, self.s = Fraction(1, 1 << p), 1 << p, Fraction(51, 10)

    def errors(self, n: int, N: int) -> tuple:
        """(c_n, c_N): the relative errors of the counts n (the larger block's) and N as the merge uses them."""
        c_n = self.ub if n > self.exact else Fraction(0)
        c_N = Fraction(1, 1 << 24) if N > (1 << 24) else Fraction(0)
        return c_n, c_N / (1 - c_N)


def _merge_levels(a: _Level, b: _Level, u: Fraction, W: list, counts: _Counts) -> _Level:
    """PyTorch's batch_norm kernel's weighted merge (five roundings: E grows to (max E + 4.03 u R + 5 eta) / (1 - 4.1 u)) and
    W gains min(na, nb) (2.02 max E + u D)**2; with an empty block two roundings of the mean, (E + 3.03 u R + 2 eta) /
    (1 - 3.1 u), and nothing in W; two empty blocks stay empty. A count past its format's exact integers adds its rounding
    (``_Counts``): the 4.03 (3.03) becomes ((1 + 4.03 ub)(1 + c_n)(1 + c_N) - 1) / ub, the divisor's term grows by the
    same excess, and the sum-of-squares term's 5.1 ub becomes (1 + 5.1 ub)(1 + c_n)**2 (1 + c_N) - 1 (var.md, Counts
    past the format's exact integers)."""
    if a.n == 0 and b.n == 0:
        return a
    ub = counts.ub
    if a.n == 0 or b.n == 0:
        s = a if a.n else b
        c_n, c_N = counts.errors(s.n, s.n)
        grow = ((1 + Fraction(303, 100) * ub) * (1 + c_n) * (1 + c_N) - 1) / ub
        shrink = 1 - Fraction(31, 10) * u - (grow - Fraction(303, 100)) * ub
        return _Level(s.n, s.h + 1, _up(Fraction(s.alpha) / shrink), _up((Fraction(s.beta) + grow) / shrink),
                      _up((Fraction(s.kappa) + 2) / shrink))
    alpha, beta, kappa = max(a.alpha, b.alpha), max(a.beta, b.beta), max(a.kappa, b.kappa)
    _form_add(W, min(a.n, b.n), alpha, beta, kappa)
    c_n, c_N = counts.errors(max(a.n, b.n), a.n + b.n)
    grow = ((1 + Fraction(403, 100) * ub) * (1 + c_n) * (1 + c_N) - 1) / ub
    counts.s = max(counts.s, ((1 + Fraction(51, 10) * ub) * (1 + c_n) ** 2 * (1 + c_N) - 1) / ub)
    shrink = 1 - Fraction(41, 10) * u - (grow - Fraction(403, 100)) * ub
    return _Level(a.n + b.n, max(a.h, b.h) + 1, _up(Fraction(alpha) / shrink), _up((Fraction(beta) + grow) / shrink),
                  _up((Fraction(kappa) + 5) / shrink))


def _butterfly(states: list, u: Fraction, W: list, counts: _Counts) -> _Level:
    """An XOR butterfly over lanes as lane 0 sees it: offset 2**i merges adjacent blocks of 2**i lanes."""
    level = list(states)
    while len(level) > 1:
        level = [_merge_levels(level[j], level[j + 1], u, W, counts) for j in range(0, len(level), 2)]
    return level[0]


@functools.lru_cache(maxsize=128)
def _bn_native_levels(N: int, HW: int, p: int) -> tuple:
    """The per-level form of PyTorch's ``batch_norm_collect_statistics_kernel`` (``Normalization.cuh``, PyTorch 2.15) for a
    channel of N images of HW positions in a compute format of precision p: blocks of (tf, 512 / tf) threads, tf the first
    of 32, 64, 128, 256 at least HW (else 512); thread (x, y) a Welford pass over images y, y + 512 / tf, ... and in each
    the positions x, x + tf, ...; each warp's XOR butterfly, then the 16 warps' results by another (lanes past them empty).
    The steps' divisors take u at most 2**-24 (the merge's factor goes through float32), E's coefficients count in the
    format's own u, and counts past the format's exact integers add their roundings (``_Counts``). (alpha, beta, kappa,
    the 10 coefficients of W, H, and the sum-of-squares term's coefficient: 0 where it is var.md's 5.1)."""
    u = Fraction(1, 1 << min(p, 24))
    counts = _Counts(p)
    tf = next((t for t in (32, 64, 128, 256) if HW <= t), 512)
    by = 512 // tf
    W = [0.0] * 10
    runs = {}
    lanes = []
    for t in range(512):
        c = len(range(t // tf, N, by)) * len(range(t % tf, HW, tf))
        if c not in runs:
            Wc = [0.0] * 10
            # a thread's count past the exact integers: converted, then an IEEE division, inside the add's budget
            runs[c] = (_run_levels(c, u, Wc) if c else _Level(0, 0, 0.0, 0.0, 0.0), Wc)
        level, Wc = runs[c]
        for i in range(10):
            W[i] = _up(Fraction(W[i]) + Fraction(Wc[i]))
        lanes.append(level)
    warps = [_butterfly(lanes[32 * w : 32 * w + 32], u, W, counts) for w in range(16)]
    top = _butterfly(warps + [_Level(0, 0, 0.0, 0.0, 0.0)] * 16, u, W, counts)
    s = 0.0 if counts.s == Fraction(51, 10) else _up(counts.s)
    return top.alpha, top.beta, top.kappa, tuple(W), top.h, s


def _shuffled_down(states: list, u: Fraction, W: list, counts: _Counts) -> _Level:
    """A shuffle-down reduction over a power of two of lanes as lane 0 sees it: lane i merges lane i + offset for the
    offsets half the lanes, a quarter, ..., 1 (only lanes below the offset reach lane 0's result)."""
    level = list(states)
    offset = len(level) // 2
    while offset:
        level = [_merge_levels(level[i], level[i + offset], u, W, counts) for i in range(offset)]
        offset //= 2
    return level[0]


@functools.lru_cache(maxsize=128)
def _ln_vectorized_levels(n: int, p: int) -> tuple:
    """The per-level form of CUDA layer_norm's ``vectorized_layer_norm_kernel`` (``layer_norm_kernel.cu``'s
    ``compute_stats``, PyTorch 2.15) for a row of n elements, n a multiple of 4 and at most 2**24, in a compute format of
    precision p: a block of (32, 4) threads, thread t a Welford pass (``cuWelfordOnlineSum``: the ratio by a rounded
    reciprocal) over the 4-element vectors t, t + 128, ...; each warp's shuffle-down reduction (``cuWelfordCombine``, a
    weighted merge whose empty blocks are merged too), then the 4 warps' results by the same halving through shared
    memory. The counts are float32 values, exact below 2**24. The tuple of ``_bn_native_levels``."""
    u = Fraction(1, 1 << min(p, 24))
    counts = _Counts(p)
    W = [0.0] * 10
    runs = {}
    lanes = []
    vectors = n // 4
    for t in range(128):
        c = 4 * len(range(t, vectors, 128))
        if c not in runs:
            Wc = [0.0] * 10
            runs[c] = (_run_levels(c, u, Wc) if c else _Level(0, 0, 0.0, 0.0, 0.0), Wc)
        level, Wc = runs[c]
        for i in range(10):
            W[i] = _up(Fraction(W[i]) + Fraction(Wc[i]))
        lanes.append(level)
    warps = [_shuffled_down(lanes[32 * w : 32 * w + 32], u, W, counts) for w in range(4)]
    top = _shuffled_down(warps, u, W, counts)
    s = 0.0 if counts.s == Fraction(51, 10) else _up(counts.s)
    return top.alpha, top.beta, top.kappa, tuple(W), max(top.h, 1), s


@functools.lru_cache(maxsize=128)
def _cudnn_thread_levels(c: int, p: int) -> tuple:
    """cuDNN ``kernel_NCHW``'s largest thread: a Welford pass of c elements with the reciprocal by rcp.approx (within
    1.65 u, inside var.md's budget for the ratio and the product; a count past 2**p adds its conversion).
    (alpha, beta, kappa, W's 10 coefficients, H)."""
    W = [0.0] * 10
    level = _run_levels(c, Fraction(1, 1 << p), W, 1 << p)
    return level.alpha, level.beta, level.kappa, tuple(W), level.h


def _cudnn_kernel(n: int, N: int, fmt_name: str, even: bool) -> tuple:
    """cuDNN's NCHW kernel choice (proofs/batch_norm.md, CUDA's methods): ("nchw", P, largest thread's count) or
    ("singleread", depth). float64 always, float32 and float16 past 12,288 elements a channel (float16 with an even H W
    past 45,056), take kernel_NCHW; smaller channels singleread (singleread_spec for float16 with an even H W)."""
    hw = n // N
    limit = 45056 if (fmt_name == "float16" and even) else 12288
    if fmt_name == "float64" or n > limit:
        P = 512 if N == 1 else 32 if hw < 1024 else 128 if hw < 4096 else 512
        return ("nchw", P, -(-N // (512 // P)) * -(-hw // P))
    k = 2 * -(-n // 1024) if (fmt_name == "float16" and even) else -(-n // 512)
    return ("singleread", k - 1 + 9)


def _pair(f: float) -> tuple:
    """A float64 value as (m, e) with m 2**e, m of at most 53 bits."""
    if f == 0:
        return 0, 0
    frac, e = math.frexp(f)
    return int(frac * (1 << 53)), e - 53


def _levels(tree: tuple, n: int, C, real) -> tuple:
    """The C's per-level descriptor (kind, H, T, L, alpha, beta, kappa, q0 .. q9, s) of a kernel's tree for a channel of n
    elements in the compute format C: ("bn", N, HW) PyTorch's batch_norm kernel; ("ln_vectorized",) its layer_norm
    vectorized kernel; ("cudnn", N, even) cuDNN's, as it picks
    its kernel by n, N, the format and whether H W is even. s is the batch_norm kernel's sum-of-squares term's
    coefficient where a count past the exact integers raises it (else 0); cuDNN's counts n and the threads' n_t past 2**p
    are counted by the C, from n and L."""
    p = C.precision
    if tree[0] in ("bn", "ln_vectorized"):
        alpha, beta, kappa, q, H, s = _bn_native_levels(tree[1], tree[2], p) if tree[0] == "bn" else _ln_vectorized_levels(n, p)
        return (0, H, 0, 0) + tuple(_pair(v) for v in (alpha, beta, kappa) + q + (s,))
    kernel = _cudnn_kernel(n, tree[1], real.name, tree[2])
    if kernel[0] == "singleread":
        return (2, 1, 0, kernel[1]) + tuple((0, 0) for _ in range(14))
    alpha, beta, kappa, q, H = _cudnn_thread_levels(kernel[2], p)
    return (1, H, 512, kernel[2]) + tuple(_pair(v) for v in (alpha, beta, kappa) + q) + ((0, 0),)


# PyTorch's CPU RowwiseMoments, one variant per build PyTorch publishes CPU wheels for (proofs/var.md, PyTorch's CPU
# kernel, replayed): (float32 lanes, fmadd fused, scalar code contracted, its CPUs' flush rules), float64 at half the
# lanes. In turn: macOS arm64 and Linux aarch64; Windows arm64; Windows x86_64; Linux x86_64 and s390x, and Arm SVE256;
# x86_64 CPUs without AVX2. The flush rules are emulate.c's: 1 ARM's (a result whose exact value is below 2**emin is
# zero), 2 x86's (one that stays below 2**emin rounded to p bits). Adjacent variants with the same lanes, fmadd, and flush
# share their lanes' pass.
_KERNEL_BUILDS = ((4, 1, 1, (1,)), (4, 1, 0, (1,)), (8, 1, 0, (2,)), (8, 1, 1, (2, 1)), (8, 0, 0, (2,)))


def _spliced(found: Bounds, other: Bounds, rows: list) -> Bounds:
    """``found`` with ``other``'s bounds at the elements ``rows``."""
    arrays = []
    for mine, theirs in zip(found._arrays(), other._arrays()):
        size = mine.dtype.itemsize
        data, source = bytearray(mine.buffer), bytes(theirs.buffer)
        for o in rows:
            data[o * size : (o + 1) * size] = source[o * size : (o + 1) * size]
        arrays.append(Array(mine.dtype, mine.shape, bytes(data), byteorder=mine.byteorder))
    return Bounds(*arrays)


def _var_core(op: str, x, axis, correction, keepdims: bool, dtype, rounding, overflow, workers, welford: bool, root: bool = False,
              tree: bool = False, of_mean: bool = False) -> tuple:
    """var's single-output result (named ``var``) with the default two-pass bounds, or with
    ``welford`` Welford's, and the pieces the public result is built from. With ``root`` the
    reference is the variance's square root, std's: only its ``rounded`` and ``exact`` are then
    meaningful. With ``tree`` Welford's bounds are those of PyTorch's CPU merge tree, and with
    ``of_mean`` the result is Welford's running mean: ``mean``'s reference with the lemma's
    bound on the mean (a real input, the correction 0)."""
    X = _float_input(op, x)
    fmt = X.array.dtype
    real = fmt.component if fmt.kind == "complex" else fmt
    out = get_format(dtype) if dtype is not None else real
    if out.kind != "float":
        raise TypeError(f"{op}'s output dtype must be a floating-point format, got {out.name}")
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    c = _correction(correction)
    axes = _axes(axis, X.array.ndim)
    positions, outer, k, out_shape = _reduction_groups(X.array.shape, axes, keepdims)
    parts = _real_parts(X)
    rows = [P.take(positions, (outer, k)) for P in parts]
    sets = tuple(_var_set(r, r, workers=workers)[0] for r in rows)
    tiles = _native.tiles(outer, _TILE)
    found = _native.run([functools.partial(_native.var_reference, sets, k, c.numerator, c.denominator, out._layout, *codes, o0, o1, root)
                         for o0, o1 in tiles], workers)
    encodings, flags, midpoints = _native.joined(found, 3)
    rounded = Array(out, out_shape, encodings)
    exact_entries = ExactArray._from_storage(out_shape, 1, flags, midpoints)
    if of_mean:
        centre = mean(X, axis=axis, keepdims=keepdims, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        rounded, exact_entries = centre._single(), centre.exact
        encodings = bytes(take_elements(rounded, range(rounded.size), (rounded.size,)).buffer)
    if isinstance(tree, tuple):
        # a known kernel's tree: CUDA's group trees ("cuda", D, G), layer_norm's ("ln_rows",), or per level batch_norm's
        # ("bn", N, HW), cuDNN's ("cudnn", N, even), or layer_norm's vectorized kernel's ("ln_vectorized",), by the compute
        # format, below
        trees = (0, 0)
    else:
        trees = _pytorch_tree(k, real.itemsize == 2) if tree and k > 1 else (0, 0)
    # the C's (means, mean_layout, H, S2, of_mean)
    shape_tree = (None, None, *trees, of_mean) if welford else ()
    steps = {}

    def held(C) -> Format:
        """The format the two-pass method holds its mean in: the compute format where that is wider than the input's."""
        return C if C.precision > real.precision else real

    def chain(C) -> Result:
        """The two-pass method with every rounding made, step by step with this library's operations, for the normal answer."""
        if C in steps:
            return steps[C]
        dof = Fraction(k) - c
        divisor = dof if dof > 0 else 0.0  # PyTorch divides by max(0, count - correction)
        shape = X.array.shape
        totals = []
        for P in parts:
            values = P.take(range(X.array.size), shape)
            centre = mean(values, axis=axis, keepdims=True, dtype=held(C), workers=workers)
            deviations = add(values, centre, alpha=-1, workers=workers)
            squares = multiply(deviations, deviations, workers=workers)
            totals.append(_sum(squares, axis=axis, keepdims=keepdims, workers=workers))
        last = dict(dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        if len(totals) == 1:
            steps[C] = _quotient("divide", totals[0], divisor, **last)
        else:
            # a complex variance: the parts' variances added
            halves = [_quotient("divide", total, divisor, workers=workers) for total in totals]
            steps[C] = add(halves[0], halves[1], **last)
        return steps[C]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        found = replayed(compute, flush, standard, workers)
        if found is None:
            return lemma(compute, ulps, flush, standard, workers)
        bounds, bad = found
        if bad:
            # rows whose replay or reference is not finite take the lemma's bounds
            bounds = _spliced(bounds, lemma(compute, ulps, flush, standard, workers)["var"], bad)
        return {"var": bounds}

    def replayed(compute, flush, standard, workers):
        """PyTorch's CPU kernel replayed (proofs/var.md, PyTorch's CPU kernel, replayed): the hull of its builds' means
        or variances, with the rows whose values are not all finite; None where the model does not apply (another tree,
        a correction, a compute format other than the kernel's, the any-order standard, an earlier result's values)."""
        if not (welford and tree is True and len(rows) == 1 and c == 0 and k) or check_standard(standard) != "normal":
            return None
        C = compute_format(compute, real)
        if C != compute_format(None, real) or rows[0].uncertain:
            return None
        values = rows[0].array
        data = bytes(values.buffer), values.dtype._layout, values.byteorder == "big"
        scale = 1 if C.precision <= float32.precision else 2
        # each build unflushed, and with flush also by its CPUs' rules
        variants = tuple((lanes // scale, fused, contracted, 0) for lanes, fused, contracted, _ in _KERNEL_BUILDS)
        if flush:
            variants += tuple((lanes // scale, fused, contracted, f) for lanes, fused, contracted, rules in _KERNEL_BUILDS for f in rules)
        half = real.precision < float32.precision
        found = _native.run([functools.partial(_native.welford_variants, *data, k, C._layout, variants, half, out._layout, *codes, o0, o1)
                             for o0, o1 in tiles], workers)
        size = out.itemsize
        per = [bytearray() for _ in variants]
        for (o0, o1), pair in zip(tiles, found):
            part = pair[0 if of_mean else 1]
            step = (o1 - o0) * size
            for v in range(len(variants)):
                per[v] += part[v * step : (v + 1) * step]
        arrays = [Array(out, out_shape, bytes(b)) for b in per]
        reference = Array(out, out_shape, encodings)
        bad = [o for o, values in enumerate(zip(reference.scalars(), *(a.scalars() for a in arrays))) if not all(math.isfinite(v) for v in values)]
        return _widest(reference, [exact_bounds(a) for a in arrays], workers, hold=True), bad

    def lemma(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, real)
        with_radii = [_var_set(r, r, r.radius(compute, ulps, flush, standard, workers), C if flush else None, workers) for r in rows]
        radii = tuple(found[1] for found in with_radii)
        marks = None
        for r in rows:
            m = r.marks(compute, ulps, flush, standard, workers)
            if m is not None:
                per_output = bytes(functools.reduce(lambda a, b: a | b, m[o * k : (o + 1) * k], 0) for o in range(outer))
                marks = per_output if marks is None else bytes(a | b for a, b in zip(marks, per_output))
        means = ()
        if not welford:
            # the two-pass method: the means its implementations may hold, from mean's own bounds
            fmt_m = held(C)
            found_means = [mean(r, axis=1, dtype=fmt_m, workers=workers)._bounds_of(compute, ulps, flush, standard, workers) if k else None for r in rows]
            if k:
                little = [tuple(bytes(take_elements(a, range(outer), (outer,)).buffer) for a in (b.low, b.high)) + (bytes(b.flags.buffer),) for b in found_means]
                means = (tuple(little), fmt_m._layout)
        w = bound_precision(C, out)
        size = out.itemsize
        levels = ()
        if isinstance(tree, tuple) and tree[0] in ("bn", "cudnn", "ln_vectorized") and welford:
            levels = (None, None, 0, 0, of_mean, _levels(tree, k, C, real))
        elif isinstance(tree, tuple) and welford:
            # CUDA's group trees, with the input's elements to 16 bytes, or layer_norm's RowwiseMomentsCUDAKernel: WelfordOps
            # holds its counts in the compute format (at most the accumulation format, float32, or float64 for a float64
            # input), exact up to 2**p and past that rounded, which the bound counts (proofs/var.md, Counts past the format's
            # exact integers)
            p = min(C.precision, 53 if real.precision > 24 else 24)
            if k <= 1:
                H, S2, count_r = 0, 0, 0
            elif tree[0] == "ln_rows":
                H, S2, count_r = _rows_tree(k, p)
            else:
                H, S2, count_r = _cuda_tree(k, tree[1], tree[2], 16 // real.itemsize, p)
            if S2 >= 1 << 63:
                # S2 past the C's 64-bit integers: no bound at any output
                marks, S2 = b"\x01" * outer, 0
            levels = (None, None, H, S2, of_mean, None, count_r)
        calls = [functools.partial(_native.var_welford, tuple(found[0] for found in with_radii), None if radii[0] is None else radii, marks, k, c.numerator,
                                   c.denominator, C._layout, flush, out._layout, float64._layout, *codes, w, encodings[o0 * size : o1 * size], o0, o1, *means,
                                   *(levels or shape_tree)) for o0, o1 in tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        return {"var": Bounds(Array(float64, out_shape, tols), Array(out, out_shape, lows), Array(out, out_shape, highs), Array(uint8, out_shape, set_flags))}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if welford and tree is True and len(rows) == 1 and c == 0 and not k:
            # layer_norm's moments of no elements: no step rounds, so the answer is the reference's
            return {"var": rounded}
        if welford and tree is True and len(rows) == 1 and c == 0:
            # layer_norm's moments: PyTorch's CPU kernel at the narrowest vector, 4 lanes up to float32's precision and 2 above
            C = compute_format(compute, real)
            values = rows[0].normal(compute, flush, workers)
            data = bytes(values.buffer), values.dtype._layout, values.byteorder == "big"
            lanes = 4 if C.precision <= float32.precision else 2
            half = real.precision < float32.precision and C == compute_format(None, real)
            calls = [functools.partial(_native.welford_normal, *data, k, C._layout, flush, lanes, of_mean, half, out._layout, *codes, o0, o1)
                     for o0, o1 in tiles]
            return {"var": Array(out, out_shape, b"".join(_native.run(calls, workers)))}
        if welford:
            raise NotImplementedError("var_welford has no normal answer: its rounding sequence depends on how the blocks are merged")
        return {"var": chain(compute_format(compute, real)).normal(compute, flush_to_zero=flush, workers=workers).reshape(out_shape)}

    inner = Result(op, "correctly_rounded", {"var": rounded}, {"var": exact_entries}, tolerance, None, normal)
    return inner, X


@ieee
def var(x, axis=None, *, correction=1, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
        overflow: str | None = None, workers: int | None = None) -> Result:
    """The variance over ``axis`` (None: every dimension; an int or a tuple of ints), with the
    outputs ``var`` and ``mean``, keeping the reduced dimensions as 1 with ``keepdims``.

    ``var`` is the sum of the squared deviations from the mean divided by the count less
    ``correction`` (1: the sample variance, as in PyTorch; 0: the population variance; any
    integer of magnitude at most 2**60, or a fraction with a numerator of magnitude at most
    2**60 and a denominator of at most 2**20, such as 0.5; ValueError otherwise). Each element
    is that exact value rounded once to ``dtype`` (default: the input's format, or its
    parts' format for a complex input), a floating-point format. It is
    formed as one fraction from the exact sums of the elements and of their squares, so no
    cancellation touches it. A complex input's variance is real: its real and imaginary
    parts' variances added. Where the count less the correction is 0 or less, the value is
    infinity, or NaN where every deviation is 0, as PyTorch gives. ``mean`` is ``mean``'s
    output. Floating-point and complex inputs; integer and bool inputs raise.

    ``tolerance()`` bounds the two-pass method in the compute format: the mean as ``mean``
    bounds it, then each deviation, its square, their sum in any order, and one division.
    That covers PyTorch's reduction to a single output on the CPU. The bound grows with
    the count, and there is none where twice the count times the unit roundoff of the
    compute format is above 1 (8,388,608 elements in float32) or the format has fewer
    than 8 bits of precision. Welford's running method, which PyTorch uses elsewhere, is
    ``var_welford``. ``x`` may also be an earlier result. Proof: ``proofs/var.md``.
    """
    inner, X = _var_core("var", x, axis, correction, keepdims, dtype, rounding, overflow, workers, False)
    centre = mean(X, axis=axis, keepdims=keepdims, rounding=rounding, overflow=overflow, workers=workers)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"var": inner._bounds_of(compute, ulps, flush, standard, workers), "mean": centre._bounds_of(compute, ulps, flush, standard, workers)}

    def normal(compute, flush, workers=None):
        return {"var": inner.normal(compute, flush_to_zero=flush, workers=workers), "mean": centre.normal(compute, flush_to_zero=flush, workers=workers)}

    def backward(grad, **options):
        return _var_backward(X, grad, axis=axis, correction=correction, keepdims=keepdims, **options)

    return Result("var", "correctly_rounded", {"var": inner._single(), "mean": centre._single()}, {"var": inner.exact, "mean": centre.exact}, tolerance,
                  backward, normal, named=True)


# a flags byte with the infinities and NaN added, in both parts
_EVERY_FLAG = bytes(f | ALL | ALL << IMAG for f in range(256))


@ieee
def _var_backward(x, grad, axis=None, *, correction=1, keepdims: bool = False, dtype: Format | str | None = None,
                  rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``var(x, axis, correction=correction, keepdims=keepdims)``'s ``var`` output
    for its gradient ``grad``.

    ``grad_x = 2 * grad * (x - mean) / (count - correction)`` at every element of ``x``, in
    ``x``'s dtype: the exact value rounded once. ``tolerance()`` bounds PyTorch's formula in
    the compute format, ``(2 / (count - correction)) * grad * (x - mean)`` as products of this
    library on the mean's result, each step's result in the dtype, with that scalar read in
    float32 for a float16 or bfloat16 ``x`` (in the dtype otherwise), as PyTorch's CPU, CUDA, and
    MPS kernels read it. ``grad`` is real and must have the output's shape. ``x`` and ``grad``
    may also be earlier results.
    """
    X = _float_input("var", x)
    fmt = X.array.dtype
    real = fmt.component if fmt.kind == "complex" else fmt
    out = output_format(dtype, fmt)
    part = out.component if out.kind == "complex" else out
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    c = _correction(correction)
    axes = _axes(axis, X.array.ndim)
    positions, outer, k, out_shape = _reduction_groups(X.array.shape, axes, keepdims)
    G = grad_operand("var", grad, out_shape, fmt, kind="float")
    shape, size = X.array.shape, X.array.size
    parts = _real_parts(X)
    g_data = bytes(G.array.buffer), G.array.dtype._layout, G.array.byteorder == "big"
    # the entries come row by row, each output's elements in turn; back[p] is where element p of x lies among them
    back = None if isinstance(positions, range) else _group_places(shape, axes)
    per_part = []
    for P in parts:
        rows = P.take(positions, (outer, k))
        found = _native.run([functools.partial(_native.var_backward_reference, (_var_set(rows, rows, workers=workers)[0],), *g_data, k, c.numerator,
                                               c.denominator, part._layout, *codes, o0, o1) for o0, o1 in _native.tiles(outer, _TILE)], workers)
        encodings, flags, midpoints = _native.joined(found, 3)
        if back is not None:
            encodings = bytes(take_elements(Array(part, (size,), encodings), back, (size,)).buffer)
            flags = _native.take_records(flags, 1, back)
            midpoints = _native.take_records(midpoints, 24, back)
        per_part.append((encodings, flags, midpoints))
    if len(per_part) == 2:
        (er_, fr, mr), (ei, fi, mi) = per_part
        encodings, flags, midpoints = _native.interleave(er_, ei, part.itemsize), _native.interleave(fr, fi, 1), _native.interleave(mr, mi, 24)
    else:
        encodings, flags, midpoints = per_part[0]
    rounded = Array(out, shape, encodings)
    steps = []

    def chain() -> list:
        """PyTorch's formula per real part, step by step; built when first asked for."""
        if steps:
            return steps
        dof = Fraction(k) - c
        # the scalar 2 / (count - correction), computed in float64 and read by the multiply in the dtype's opmath format
        # (float32 for a 16-bit dtype: original_scalar_value<opmath_t> on the CPU, the same on CUDA and MPS)
        scale = float("inf") if dof == 0 else Array.from_values(default_compute(real), (1,), [2.0 / float(dof)]).tolist()[0]
        source = _group_places(shape, axes, groups=True)
        scaled = multiply(G.take(source, shape), scale, workers=workers)
        for P in parts:
            values = P.take(range(size), shape)
            centre = mean(values, axis=axis, keepdims=True, workers=workers)
            deviations = add(values, centre, alpha=-1, workers=workers)
            steps.append(multiply(scaled, deviations, dtype=part, rounding=rounding, overflow=overflow, workers=workers))
        return steps

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        found = [r._bounds_of(compute, ulps, flush, standard, workers) for r in chain()]
        if len(found) == 2:
            pairs = [_native.interleave(bytes(a.buffer), bytes(b.buffer), a.dtype.itemsize) for a, b in zip(found[0]._arrays(), found[1]._arrays())]
            n = (2 * size,)
            both = Bounds(Array(float64, n, pairs[0]), Array(part, n, pairs[1]), Array(part, n, pairs[2]), Array(uint8, n, pairs[3])).paired(out, shape)
        else:
            both = found[0]
        # the formula's range, measured from this gradient's own reference (Lemma 3)
        widest = _widest(rounded, [both], workers, hold=True)
        if Fraction(k) - c < 0:
            # a divisor below zero: PyTorch's reduction to a single output divides by max(0, count - correction) = 0
            widest = Bounds(widest.tolerance, widest.low, widest.high, Array(uint8, widest.flags.shape, bytes(widest.flags.buffer).translate(_EVERY_FLAG)))
        return {"g": widest}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        found = [r.normal(compute, flush_to_zero=flush, workers=workers) for r in chain()]
        if len(found) == 1:
            return {"g": found[0]}
        return {"g": Array(out, shape, _native.interleave(bytes(found[0].buffer), bytes(found[1].buffer), part.itemsize))}

    inner = Result("var.backward", "correctly_rounded", {"g": rounded}, {"g": ExactArray._from_storage(shape, len(parts), flags, midpoints)}, tolerance,
                   None, normal)
    return combined("var.backward", {"grad_x": inner})


var.backward = _var_backward

register(
    OpSpec(
        "std",
        boundaries={
            "variance": Uses("var", "the variance of the reduced elements"),
            "root": Uses("sqrt", "its square root"),
        },
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs raise, as in PyTorch",),
    )
)
register(
    OpSpec(
        "std.backward",
        boundaries={
            "grad_x": {
                "result": Uses("std", "the forward's result"),
                "quotient": Uses("divide", "grad / (2 * result), 0 where the result is 0"),
                "variance": Uses("var", "var's gradient for that quotient"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _std(x, axis, correction, keepdims: bool, dtype, rounding, overflow, workers, welford: bool, backward) -> Result:
    """std's result, with the bounds of the two-pass variance and a square root, or with
    ``welford`` of Welford's variance and a square root."""
    reference, X = _var_core("std", x, axis, correction, keepdims, dtype, rounding, overflow, workers, False, root=True)
    rounded, exact = reference._single(), reference.exact
    out = rounded.dtype
    fmt = X.array.dtype
    real = fmt.component if fmt.kind == "complex" else fmt
    steps = {}

    def chain(C) -> Result:
        """The variance held in the compute format, then its square root: each an operation of this library."""
        if C not in steps:
            variance = _var_core("var", X, axis, correction, keepdims, C, Rounding.NEAREST_EVEN, None, workers, welford)[0]
            steps[C] = sqrt(variance, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        return steps[C]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        found = chain(compute_format(compute, real))._bounds_of(compute, ulps, flush, standard, workers)
        # the chain's range, measured from std's own reference (Lemma 3)
        return {"std": _widest(rounded, [found], workers, hold=not welford)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"std": chain(compute_format(compute, real)).normal(compute, flush_to_zero=flush, workers=workers)}

    return Result("std", "correctly_rounded", {"std": rounded}, {"std": exact}, tolerance, backward, normal)


@ieee
def std(x, axis=None, *, correction=1, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
        overflow: str | None = None, workers: int | None = None) -> Result:
    """The standard deviation over ``axis`` (None: every dimension; an int or a tuple of ints),
    with the outputs ``std`` and ``mean``, keeping the reduced dimensions as 1 with ``keepdims``.

    Each element of ``std`` is the square root of the exact variance (``var``'s value, with the
    same ``correction``) rounded once to ``dtype`` (default: the input's format, or its parts'
    format for a complex input), a floating-point format. The variance is one exact fraction
    and its root is rounded by integers, so no cancellation and no double rounding touch it:
    ``std`` is not always the square root of ``var``'s rounded output. Where the count less
    the correction is 0 or less, the value is infinity, or NaN where every deviation is 0.
    ``mean`` is ``mean``'s output. Floating-point and complex inputs; integer and bool inputs
    raise.

    ``tolerance()`` bounds the two-pass method in the compute format, as ``var`` bounds it,
    followed by one square root there (correctly rounded; ``ulps`` widens it) and the rounding
    to the output. PyTorch's reduction to a single output on a CPU rounds its mean to the
    input's format and takes the other steps in float64; the default compute format holds it,
    and ``compute="float64"``, which holds the mean in float64, does not where the mean is
    large beside the spread. Welford's running method, which PyTorch uses for several outputs,
    is ``std_welford``. ``x`` may also be an earlier result. Proof: ``proofs/std.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _std_backward(source, grad, axis=axis, correction=correction, keepdims=keepdims, **options)

    inner = _std(x, axis, correction, keepdims, dtype, rounding, overflow, workers, False, None)
    centre = mean(source, axis=axis, keepdims=keepdims, rounding=rounding, overflow=overflow, workers=workers)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"std": inner._bounds_of(compute, ulps, flush, standard, workers), "mean": centre._bounds_of(compute, ulps, flush, standard, workers)}

    def normal(compute, flush, workers=None):
        return {"std": inner.normal(compute, flush_to_zero=flush, workers=workers), "mean": centre.normal(compute, flush_to_zero=flush, workers=workers)}

    return Result("std", "correctly_rounded", {"std": inner._single(), "mean": centre._single()}, {"std": inner.exact, "mean": centre.exact}, tolerance,
                  backward, normal, named=True)


@ieee
def _std_backward(x, grad, axis=None, *, correction=1, keepdims: bool = False, dtype: Format | str | None = None,
                  rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``std(x, axis, correction=correction, keepdims=keepdims)``'s ``std`` output
    for its gradient ``grad``.

    ``grad_x = grad * (x - mean) / ((count - correction) * std)`` at every element of ``x``, in
    ``x``'s dtype: the exact value rounded once, a signed square root of a fraction rounded by
    integers. Where the standard deviation is 0 the gradient is 0, as PyTorch sets it.
    ``tolerance()`` bounds PyTorch's formula in the compute format: ``grad / (2 * result)`` on
    the forward's result, set to 0 where the result is 0, then ``var``'s gradient formula on
    that quotient, each step's result in the dtype, as PyTorch's kernels take them. ``grad`` is
    real and must have the output's shape. ``x`` and ``grad`` may also be earlier results.
    """
    X = _float_input("std", x)
    fmt = X.array.dtype
    out = output_format(dtype, fmt)
    part = out.component if out.kind == "complex" else out
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    c = _correction(correction)
    axes = _axes(axis, X.array.ndim)
    positions, outer, k, out_shape = _reduction_groups(X.array.shape, axes, keepdims)
    G = grad_operand("std", grad, out_shape, fmt, kind="float")
    shape, size = X.array.shape, X.array.size
    parts = _real_parts(X)
    g_data = bytes(G.array.buffer), G.array.dtype._layout, G.array.byteorder == "big"
    source = _group_places(shape, axes, groups=True)  # the output each element was reduced into
    back = None if isinstance(positions, range) else _group_places(shape, axes)
    rows = [P.take(positions, (outer, k)) for P in parts]
    sets = [_var_set(r, r, workers=workers)[0] for r in rows]
    per_part = []
    for own in range(len(parts)):
        ordered = (sets[own],) + tuple(sets[q] for q in range(len(parts)) if q != own)
        found = _native.run([functools.partial(_native.var_backward_reference, ordered, *g_data, k, c.numerator, c.denominator, part._layout, *codes, o0, o1,
                                               True) for o0, o1 in _native.tiles(outer, _TILE)], workers)
        encodings, flags, midpoints = _native.joined(found, 3)
        if back is not None:
            encodings = bytes(take_elements(Array(part, (size,), encodings), back, (size,)).buffer)
            flags = _native.take_records(flags, 1, back)
            midpoints = _native.take_records(midpoints, 24, back)
        per_part.append((encodings, flags, midpoints))
    if len(per_part) == 2:
        (er_, fr, mr), (ei, fi, mi) = per_part
        encodings, flags, midpoints = _native.interleave(er_, ei, part.itemsize), _native.interleave(fr, fi, 1), _native.interleave(mr, mi, 24)
    else:
        encodings, flags, midpoints = per_part[0]
    rounded = Array(out, shape, encodings)
    steps = []

    def chain() -> tuple:
        """The forward and PyTorch's formula on it, step by step; built when first asked for."""
        if not steps:
            forward = _std(X, axis, correction, keepdims, None, Rounding.NEAREST_EVEN, None, workers, False, None)
            quotient = _quotient("divide", G, multiply(forward, 2.0, workers=workers), workers=workers)
            steps.append((forward, _var_backward(X, quotient, axis, correction=correction, keepdims=keepdims, dtype=out, rounding=rounding,
                                                 overflow=overflow, workers=workers)))
        return steps[0]

    def spread(per_output: list) -> list:
        """A value per output, at every element reduced into it (each part of a complex element)."""
        per_element = [per_output[o] for o in source]
        return per_element if out.kind != "complex" else [v for v in per_element for _ in (0, 1)]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        forward, gradient = chain()
        found = gradient._bounds_of(compute, ulps, flush, standard, workers)
        result = forward._bounds_of(compute, ulps, flush, standard, workers)
        # where every implementation's result is 0, the quotient is set to 0 and the gradient is 0
        certain = [lo == 0 and hi == 0 and not fl for lo, hi, fl in
                   zip(result.low.reshape((outer,)).tolist(), result.high.reshape((outer,)).tolist(), result.flags.reshape((outer,)).tolist())]
        if any(certain):
            zero = spread(certain)
            pieces = [bytearray(bytes(a.buffer)) for a in found._arrays()]
            widths = (8, part.itemsize, part.itemsize, 1)
            for at, dead in enumerate(zero):
                if dead:
                    for piece, width in zip(pieces[:3], widths[:3]):
                        piece[at * width : (at + 1) * width] = bytes(width)
            flags_bytes = bytearray(pieces[3])
            per_flag = len(flags_bytes) // size
            for at in range(size):
                if certain[source[at]]:
                    flags_bytes[at * per_flag : (at + 1) * per_flag] = bytes(per_flag)
            found = Bounds(Array(found.tolerance.dtype, found.tolerance.shape, bytes(pieces[0])), Array(found.low.dtype, found.low.shape, bytes(pieces[1])),
                           Array(found.high.dtype, found.high.shape, bytes(pieces[2])), Array(uint8, found.flags.shape, bytes(flags_bytes)))
        # the formula's range, measured from this gradient's own reference (Lemma 3)
        return {"g": _widest(rounded, [found], workers, hold=True)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        forward, gradient = chain()
        found = gradient.normal(compute, flush_to_zero=flush, workers=workers)["grad_x"]
        zero = spread([v == 0 for v in forward.normal(compute, flush_to_zero=flush, workers=workers).reshape((outer,)).tolist()])
        if any(zero):
            data, width = bytearray(bytes(found.buffer)), part.itemsize
            for at, dead in enumerate(zero):
                if dead:
                    data[at * width : (at + 1) * width] = bytes(width)
            found = Array(out, shape, bytes(data))
        return {"g": found}

    inner = Result("std.backward", "correctly_rounded", {"g": rounded}, {"g": ExactArray._from_storage(shape, len(parts), flags, midpoints)}, tolerance,
                   None, normal)
    return combined("std.backward", {"grad_x": inner})


std.backward = _std_backward


class VarWelford(Algorithm):
    """``var`` by Welford's running method: each element updates a running mean and a running
    sum of squared deviations, and blocks computed apart are merged by Chan's formula, with the
    accumulators in the compute format (``proofs/var.md``, var_welford). PyTorch computes a
    variance this way wherever a reduction leaves more than one output: on the CPU with float64
    accumulators for every dtype, so ``compute="float64"`` there (a 16-bit result is then
    converted through float32, which the bounds allow), and on CUDA with float32
    accumulators for float32 and narrower dtypes, the default compute format. The bounds are
    measured from ``var``'s reference and cover the sequential method and any merging of
    blocks. Welford's error grows with the count and with the mean over the spread, so the
    bounds do too: they are worst-case bounds, and far wider than the two-pass method's on
    data with a large mean. Where the count times the unit roundoff of the compute format is
    above 1/16 there is no bound. No ``run()``, no normal answer and no error model: the
    rounding sequence depends on the merging, and the error on the data."""

    op = "var"
    name = "var_welford"
    description = "var by Welford's running mean and sum of squared deviations, blocks merged by Chan's formula, accumulators in the compute format"

    def _result(self, x, axis, correction, keepdims, dtype, rounding, overflow, workers) -> Result:
        return _var_core("var", x, axis, correction, keepdims, dtype, rounding, overflow, workers, True)[0]

    @ieee
    def tolerance(self, x, axis=None, *, correction=1, keepdims: bool = False, dtype: Format | str | None = None,
                  rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                  flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Array:
        """Worst-case ``|output - var(x, axis).rounded.var|`` per element over this algorithm's finite outputs, as
        ``Result.tolerance`` describes; the arguments are ``var``'s and ``Result.tolerance``'s."""
        check_standard(standard)
        check_ulps(ulps)
        return self._result(x, axis, correction, keepdims, dtype, rounding, overflow, workers).tolerance(
            compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)

    @ieee
    def finite_range(self, x, axis=None, *, correction=1, keepdims: bool = False, dtype: Format | str | None = None,
                     rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                     flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output per element, as ``Result.finite_range`` describes; the arguments are
        ``tolerance``'s."""
        check_standard(standard)
        check_ulps(ulps)
        return self._result(x, axis, correction, keepdims, dtype, rounding, overflow, workers).finite_range(
            compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)

    @ieee
    def may_be(self, kind: str, x, axis=None, *, correction=1, keepdims: bool = False, dtype: Format | str | None = None,
               rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
               flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be``
        describes; the arguments after ``kind`` are ``tolerance``'s."""
        check_standard(standard)
        check_ulps(ulps)
        return self._result(x, axis, correction, keepdims, dtype, rounding, overflow, workers).may_be(
            kind, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)

    @ieee
    def covers(self, output, x, axis=None, *, correction=1, keepdims: bool = False, dtype: Format | str | None = None,
               rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
               flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``'s value, as ``Result.covers`` describes; the arguments after
        ``output`` are ``tolerance``'s."""
        check_standard(standard)
        check_ulps(ulps)
        return self._result(x, axis, correction, keepdims, dtype, rounding, overflow, workers).covers(
            output, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)


def var_welford() -> VarWelford:
    """The algorithm ``VarWelford``: ``var`` by Welford's running method, under any merging of blocks."""
    return VarWelford()


class StdWelford(VarWelford):
    """``std`` as the square root of Welford's variance (``VarWelford``), the root in the compute
    format and the result rounded to the output: PyTorch's reduction wherever it leaves more
    than one output, with ``compute="float64"`` on a CPU and the default compute format on CUDA.
    The bounds are measured from ``std``'s reference. No ``run()`` and no normal answer."""

    op = "std"
    name = "std_welford"
    description = "std as the square root of Welford's variance, accumulators and the root in the compute format"

    def _result(self, x, axis, correction, keepdims, dtype, rounding, overflow, workers) -> Result:
        return _std(x, axis, correction, keepdims, dtype, rounding, overflow, workers, True, None)


def std_welford() -> StdWelford:
    """The algorithm ``StdWelford``: ``std`` as the square root of Welford's variance."""
    return StdWelford()


__all__ = ["mean", "var", "var_welford", "VarWelford", "std", "std_welford", "StdWelford"]
