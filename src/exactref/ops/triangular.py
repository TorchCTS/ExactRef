"""Triangular solves ``A X = B`` and ``X A = B`` (``proofs/solve_triangular.md``)."""

from __future__ import annotations

import functools
import math

from array import array as int_array

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..algorithm import Algorithm
from ..boundaries import Boundary, OpSpec, Uses, register
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, _part_format, float64, uint8
from ..result import Bounds, Result
from . import _positions
from ._operands import Operand, operand, unflagged_radius
from ._rounding import compute_format, encode_options, output_format
from ._shapes import broadcast_positions, broadcast_shapes

register(
    OpSpec(
        "solve_triangular",
        boundaries={
            "accumulate": Boundary(
                "round",
                "each element's step: b_i and the products of A's entries with the solution's earlier elements, summed in the compute "
                "format",
            ),
            "quotient": Boundary(
                "round",
                "the step's sum divided by A's diagonal entry, or multiplied by its rounded reciprocal (none with unitriangular)",
            ),
        },
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "solve_triangular.backward",
        boundaries={
            "grad_B": Uses("solve_triangular", "grad_B solves A^H grad_B = grad"),
            "grad_A": Uses("matmul", "grad_A = -(grad_B X^H) on A's triangle (left; -(X^H grad_B) right)"),
        },
        guarantee="correctly_rounded",
    )
)


@ieee
def solve_triangular(A, B, *, upper: bool, left: bool = True, unitriangular: bool = False, dtype: Format | str | None = None,
                     rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Solution ``X`` of ``A X = B`` (``left``) or ``X A = B`` for triangular ``A``, as
    ``torch.linalg.solve_triangular``.

    ``A`` has shape ``(..., n, n)`` and is read only in its triangle (upper with
    ``upper``, else lower), its diagonal taken as ones with ``unitriangular``; ``B``
    has shape ``(..., n, k)`` (``left``) or ``(..., k, n)``, of A's dtype, real or
    complex, and the batch dimensions broadcast. Every element is the exact solution,
    a rational number, correctly rounded once to ``dtype``. Infinities and NaN follow
    IEEE 754 on exact values in the substitution's order (a complex element that reads
    one is NaN in both parts); a zero on a diagonal that is not unit leaves that row of
    the solution, and every row the substitution reaches after it, NaN. ``A`` and ``B``
    may also be earlier results.

    ``covers()`` checks each element as one step of the substitution on the
    implementation's own solution: the exact residual of ``b_i - sum_j t_ij x_j``
    against that step's rounding error (any order of additions, or the normal
    standard), its last operation a division by the diagonal or a product with its
    rounded reciprocal. ``tolerance()`` is a proven forward bound, much wider. A
    complex divisor so small that the textbook quotient's denominator may underflow
    (``|d|**2 / 2`` below the smallest normal number times ``2**p``) has no step
    bound: its element is judged by the forward bound, which leaves that row, and
    every row after it, without a finite tolerance. ``backward`` takes the
    implementation's saved solution as ``X=``.
    """
    a_src, b_src = operand(A), operand(B)
    plan = _plan(a_src.array, b_src.array, upper, left)
    out = output_format(dtype, a_src.array.dtype)
    options = encode_options(out, rounding, overflow)
    T, b = a_src.take(plan.t_positions, (plan.count, plan.n, plan.n)), b_src.take(plan.b_positions, (plan.count, plan.n, plan.k))
    enc, flags, mids = _reference(T.array, b.array, plan, unitriangular, out, options, workers)
    X = Array(out, plan.shape, enc)
    exact = ExactArray._from_storage(plan.shape, out.components, flags, mids)

    inverse = _positions.inverse(plan.x_positions)
    reference = take_elements(X, plan.x_positions, (plan.count, plan.n, plan.k))

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"X": _bounds(T, b, reference, plan, unitriangular, out, options, compute, ulps, flush, standard, workers).take(inverse, plan.shape)}

    def covers(outputs, compute, ulps, flush, standard, workers=None, bounds=None):
        found = {}
        for name, array in outputs.items():
            status = _check(T, b, take_elements(array, plan.x_positions, (plan.count, plan.n, plan.k)), plan, unitriangular, out, compute, ulps, flush,
                            standard, 1 if standard == "any_order" else 0, workers)
            flags = None
            if 2 in status:
                flags = bytes((bounds() if bounds else tolerance(compute, ulps, flush, standard, workers))["X"].covers(array).buffer)
            found[name] = _positions.judged(status, flags, inverse, array.dtype.kind == "complex", array.shape)
        return found

    def normal(compute, flush, workers=None):
        # normal(): index order from b_i, products rounded then added, the division by the diagonal, in the compute
        # format, on earlier results' normal answers
        Tn, bn = T.normal(compute, flush, workers), b.normal(compute, flush, workers)
        return {"X": _emulate(Tn, bn, plan, unitriangular, out, options, compute_format(compute, Tn.dtype), flush, False, False, workers, normal=True)}

    def backward(grad, *, X=None, **options):
        return solve_triangular.backward(a_src, b_src, grad, upper=upper, left=left, unitriangular=unitriangular, X=X, **options)

    return Result("solve_triangular", "correctly_rounded", {"X": X}, {"X": exact}, tolerance, backward, normal, covers=covers)


class _Plan:
    """The systems in lower, left-sided order: positions of T's and b's elements in A and B, and of each solution element
    in X."""

    __slots__ = ("count", "n", "k", "shape", "t_positions", "b_positions", "x_positions", "zs", "a_batch", "b_batch")


def _plan(A: Array, B: Array, upper: bool, left: bool) -> _Plan:
    if A.dtype.kind not in ("float", "complex"):
        raise TypeError(f"solve_triangular needs floating-point or complex input, got {A.dtype.name}")
    if B.dtype != A.dtype:
        raise TypeError(f"solve_triangular: B must have A's dtype {A.dtype.name}, got {B.dtype.name}")
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"solve_triangular needs square matrices A (..., n, n), got {A.shape}")
    if B.ndim < 2:
        raise ValueError(f"solve_triangular needs B of at least two dimensions, got {B.shape}")
    n = A.shape[-1]
    if (B.shape[-2] if left else B.shape[-1]) != n:
        raise ValueError(f"solve_triangular: B {B.shape} does not match A {A.shape} ({'left' if left else 'right'})")
    k = B.shape[-1] if left else B.shape[-2]
    batch = broadcast_shapes(A.shape[:-2], B.shape[:-2])
    count = math.prod(batch)
    a_batch = broadcast_positions(batch, A.shape[:-2]) if A.shape[:-2] != batch else range(count)
    b_batch = broadcast_positions(batch, B.shape[:-2]) if B.shape[:-2] != batch else range(count)
    lower = not upper if left else upper  # the triangle of the left-sided system's matrix (A, or A^T)
    nn, nk = n * n, n * k
    # row i of the left-sided matrix M (A, or A^T) and its columns in the rows' order, then b's and x's rows: as strides
    # (rows ascending for a lower M, descending for an upper one), each batch's positions natively
    si, sj = (n, 1) if left else (1, n)  # A's strides along M's rows and columns
    sb = (k, 1) if left else (1, n)  # B's (and X's) strides along a row and a column of the system
    sign = 1 if lower else -1
    t_start = 0 if lower else (n - 1) * (si + sj)
    b_start = 0 if lower else (n - 1) * sb[0]
    t, bb, xx = int_array("q"), int_array("q"), int_array("q")
    for m in range(count):
        a0, b0 = a_batch[m] * nn, b_batch[m] * nk
        t.extend(_native.strided_positions((n, n), (sign * si, sign * sj), a0 + t_start))
        bb.extend(_native.strided_positions((n, k), (sign * sb[0], sb[1]), b0 + b_start))
        xx.extend(_native.strided_positions((n, k), (sign * sb[0], sb[1]), m * nk + b_start))
    plan = _Plan()
    plan.count, plan.n, plan.k = count, n, k
    plan.shape = batch + ((n, k) if left else (k, n))
    plan.t_positions, plan.b_positions, plan.x_positions = t, bb, xx
    plan.zs = {}
    plan.a_batch, plan.b_batch = a_batch, b_batch  # each copy's A and B batch index
    return plan


def _sources(plan) -> int_array | None:
    """Each copy's holder of its A's Z: the first copy reading the same A (None where every copy has its own)."""
    a_batch = getattr(plan, "a_batch", None)
    if a_batch is None or isinstance(a_batch, range):
        return None
    first, src = {}, int_array("q")
    for m, a in enumerate(a_batch):
        src.append(first.setdefault(a, m))
    return src


def _reference(T: Array, b: Array, plan: _Plan, unit: bool, out, options: dict, workers: int | None) -> tuple[bytes, bytes, bytes]:
    """The exact solution of each lower system rounded once (``csrc/triangular.c``), as ``X``'s encodings, entry flags,
    and entry midpoints in X's row-major order."""
    parts = 2 if T.dtype.kind == "complex" else 1
    component, fmt = _part_format(out), _part_format(T.dtype)
    x = _native.triangular_reference(bytes(T.buffer), T.byteorder == "big", bytes(b.buffer), b.byteorder == "big", fmt._layout, plan.count, plan.n,
                                     plan.k, parts, unit, component._layout, *_float_codes(component, options["rounding"], options["overflow"]))
    src = _sources(plan)
    if src is not None:
        _native.triangular_reference_sources(x, bytes(src))
    while tiles := _native.triangular_reference_next(x):
        _native.run([functools.partial(_native.triangular_reference_tile, x, t) for t in range(tiles)], workers)
    enc, flags, mids = _native.triangular_reference_result(x)
    # the matrices' Z where the reference's stage 2 computed it: the forward bound takes it instead of its own
    holders = range(plan.count) if src is None else sorted(set(src))
    plan.zs = {m: z for m in holders if (z := _native.triangular_reference_z(x, m)) is not None}
    slots = max(len(flags), 1)
    return (_positions.placed(enc, len(enc) // slots, plan.x_positions, parts), _positions.placed(flags, 1, plan.x_positions, parts),
            _positions.placed(mids, len(mids) // slots, plan.x_positions, parts))


def _bounds(T: Operand, b: Operand, reference: Array, plan: _Plan, unit: bool, out, options: dict, compute, ulps, flush: bool, standard: str,
            workers: int | None, zs_out: dict | None = None, zs_reversed: dict | None = None) -> Bounds:
    """The forward bound (Lemma Fb, ``csrc/triangular.c``) of every lower system in the kernel's order. Z is computed
    once per distinct A (its first copy holds it); ``zs_out`` receives each holder's Z, and ``zs_reversed`` gives the
    holders' Z of the systems these are the reversed adjoints of."""
    parts = 2 if T.array.dtype.kind == "complex" else 1
    component, fmt = _part_format(out), _part_format(T.array.dtype)
    cf = compute_format(compute, T.array.dtype)
    rt = unflagged_radius(T, compute, ulps, flush, standard, workers)
    rb = unflagged_radius(b, compute, ulps, flush, standard, workers)

    def radii(r):
        return (None, False) if r is None else (bytes(r.buffer), r.byteorder == "big")

    x = _native.triangular_bounds(bytes(T.array.buffer), T.array.byteorder == "big", bytes(b.array.buffer), b.array.byteorder == "big",
                                  bytes(reference.buffer), reference.byteorder == "big", *radii(rt), *radii(rb), fmt._layout, component._layout,
                                  float64._layout, cf._layout, plan.count, plan.n, plan.k, parts, unit, flush,
                                  *_float_codes(component, options["rounding"], options["overflow"]))
    src = _sources(plan)
    if src is not None:
        _native.triangular_bounds_sources(x, bytes(src))
    holders = range(plan.count) if src is None else sorted(set(src))
    for m, z in (zs_reversed or {}).items():
        _native.triangular_bounds_set_z(x, m, z, True)
    for m, z in getattr(plan, "zs", {}).items():
        _native.triangular_bounds_set_z(x, m, z)
    # each distinct matrix's Z >= |T^-1| (one limb), then each column's fixed point with it
    _native.run([functools.partial(_native.triangular_bounds_matrix, x, m) for m in holders], workers)
    if zs_out is not None:
        zs_out.update({m: z for m in holders if (z := _native.triangular_bounds_z(x, m)) is not None})
    _native.run([functools.partial(_native.triangular_bounds_tile, x, t) for t in range(plan.count * plan.k)], workers)
    tol, low, high, flags = _native.triangular_bounds_result(x)
    shape = (plan.count, plan.n, plan.k)
    if parts == 2:
        total = len(flags)
        return Bounds(Array(float64, (total,), tol), Array(component, (total,), low), Array(component, (total,), high),
                      Array(uint8, (total,), flags)).paired(out, shape)
    return Bounds(Array(float64, shape, tol), Array(out, shape, low), Array(out, shape, high), Array(uint8, shape, flags))


def _check(T: Operand, b: Operand, X: Array, plan: _Plan, unit: bool, out, compute, ulps, flush: bool, standard: str, code: int,
           workers: int | None) -> bytes:
    """The residual check's status per element (``csrc/steps.c``), in the kernel's order: 1 covered, 0 not, 2 judged by
    the forward bound's flags. Inputs given as results bring their radii (Results as inputs). code: 0 the normal
    standard, 1 any order, 2 and 3 a named algorithm's one order (index order; 3 with fused products)."""
    parts = 2 if T.array.dtype.kind == "complex" else 1
    rt = unflagged_radius(T, compute, ulps, flush, standard, workers)
    rb = unflagged_radius(b, compute, ulps, flush, standard, workers)

    def radii(r):
        return (None, False) if r is None else (bytes(r.buffer), r.byteorder == "big")

    Ta, ba = T.array, b.array
    x = _native.triangular_check(bytes(Ta.buffer), Ta.byteorder == "big", bytes(ba.buffer), ba.byteorder == "big", bytes(X.buffer), X.byteorder == "big",
                                 _part_format(Ta.dtype)._layout, _part_format(out)._layout, compute_format(compute, Ta.dtype)._layout, plan.count,
                                 plan.n, plan.k, parts, unit, flush, code, float64._layout, *radii(rt), *radii(rb))
    _native.run([functools.partial(_native.triangular_check_tile, x, t) for t in range(plan.count * plan.k)], workers)
    return _native.triangular_check_result(x)


def _emulate(T: Array, b: Array, plan: _Plan, unit: bool, out, options: dict, compute, flush: bool, fma: bool, reciprocal: bool,
             workers: int | None, normal: bool = False) -> Array:
    """One substitution sequence emulated exactly in ``compute`` (``csrc/triangular.c``), as an array of X's shape; with
    ``normal``, the normal answer's flush (R3: inputs read by R1, the last rounding flushed by R2)."""
    parts = 2 if T.dtype.kind == "complex" else 1
    component = _part_format(out)
    x = _native.triangular_emulate(bytes(T.buffer), T.byteorder == "big", bytes(b.buffer), b.byteorder == "big", _part_format(T.dtype)._layout,
                                   component._layout, compute._layout, plan.count, plan.n, plan.k, parts, unit, flush, fma, reciprocal,
                                   *_float_codes(component, options["rounding"], options["overflow"]), normal)
    _native.run([functools.partial(_native.triangular_emulate_tile, x, t) for t in range(plan.count * plan.k)], workers)
    enc = _native.triangular_emulate_result(x)
    return Array(out, plan.shape, _positions.placed(enc, len(enc) // max(plan.count * plan.n * plan.k * parts, 1), plan.x_positions, parts))


class Substitution(Algorithm):
    """One fully specified triangular solve: for each element in turn, index order from b_i, each product of A's entry
    with an earlier element fused into its addition (``fma``) or rounded on its own and then added, then the sum
    multiplied by the rounded reciprocal of the diagonal entry (``reciprocal``) or divided by it, every step rounding
    to nearest even in the inputs' compute format (float32 for narrower formats), the result rounded to the output. A
    complex quotient is divide's Smith's method; a complex reciprocal is Smith's 1 / t, then the product's real
    products per part, fused or rounded as the sums' are. With ``fma`` and ``reciprocal`` this is what Accelerate's,
    NVPL's, and cuSOLVER's Cholesky compute for small matrices, and MKL's triangular solve at n = 64 (float32)."""

    op = "solve_triangular"

    def __init__(self, *, fma: bool = True, reciprocal: bool = True) -> None:
        self.fma, self.reciprocal = bool(fma), bool(reciprocal)
        self.name = "substitution"
        self.description = (f"index-order substitution, {'fused' if self.fma else 'rounded'} products, "
                            f"{'times the rounded reciprocal of' if self.reciprocal else 'divided by'} the diagonal")

    def _setup(self, A, B, upper, left, dtype, rounding, overflow):
        a_src, b_src = operand(A), operand(B)
        plan = _plan(a_src.array, b_src.array, upper, left)
        out = output_format(dtype, a_src.array.dtype)
        options = encode_options(out, rounding, overflow)
        T, b = a_src.take(plan.t_positions, (plan.count, plan.n, plan.n)), b_src.take(plan.b_positions, (plan.count, plan.n, plan.k))
        return a_src, b_src, plan, T, b, out, options

    @ieee
    def run(self, A, B, *, upper: bool, left: bool = True, unitriangular: bool = False, dtype: Format | str | None = None,
            rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """This algorithm's output, emulated exactly (on the ``rounded`` values of inputs that are earlier results);
        with ``flush_to_zero`` its compute-format results below the smallest normal number become zeros."""
        _, _, plan, T, b, out, options = self._setup(A, B, upper, left, dtype, rounding, overflow)
        return _emulate(T.array, b.array, plan, unitriangular, out, options, compute_format(None, T.array.dtype), flush_to_zero, self.fma,
                        self.reciprocal, workers)

    def _bounds(self, A, B, upper, left, unitriangular, dtype, rounding, overflow, flush_to_zero, workers) -> Bounds:
        a_src, b_src, plan, T, b, out, options = self._setup(A, B, upper, left, dtype, rounding, overflow)
        found = solve_triangular(a_src, b_src, upper=upper, left=left, unitriangular=unitriangular, dtype=dtype, rounding=rounding, overflow=overflow,
                                 workers=workers)
        return found._bounds_of(None, None, flush_to_zero, "normal", workers)

    @ieee
    def tolerance(self, A, B, *, upper: bool, left: bool = True, unitriangular: bool = False, dtype: Format | str | None = None,
                  rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """Worst-case ``|output - solve_triangular(A, B, ...).rounded|`` per element over this algorithm's finite
        outputs, as ``Result.tolerance`` describes (Lemma Fb)."""
        return self._bounds(A, B, upper, left, unitriangular, dtype, rounding, overflow, flush_to_zero, workers).tolerance

    @ieee
    def finite_range(self, A, B, *, upper: bool, left: bool = True, unitriangular: bool = False, dtype: Format | str | None = None,
                     rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, flush_to_zero: bool = False,
                     workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output per element, as ``Result.finite_range`` describes."""
        found = self._bounds(A, B, upper, left, unitriangular, dtype, rounding, overflow, flush_to_zero, workers)
        return found.low, found.high

    @ieee
    def may_be(self, kind: str, A, B, *, upper: bool, left: bool = True, unitriangular: bool = False, dtype: Format | str | None = None,
               rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind``, as ``Result.may_be`` describes."""
        return self._bounds(A, B, upper, left, unitriangular, dtype, rounding, overflow, flush_to_zero, workers).may_be(kind)

    @ieee
    def covers(self, output, A, B, *, upper: bool, left: bool = True, unitriangular: bool = False, dtype: Format | str | None = None,
               rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``: each element's step residual within Lemma Rc's bound for this
        algorithm's own order (``proofs/solve_triangular.md``, substitution)."""
        from ..result import checked_output
        a_src, b_src, plan, T, b, out, options = self._setup(A, B, upper, left, dtype, rounding, overflow)
        array = checked_output(output, out, plan.shape)
        status = _check(T, b, take_elements(array, plan.x_positions, (plan.count, plan.n, plan.k)), plan, unitriangular, out, None, None,
                        flush_to_zero, "normal", 3 if self.fma else 2, workers)
        inverse = _positions.inverse(plan.x_positions)
        flags = None
        if 2 in status:
            bounds = self._bounds(A, B, upper, left, unitriangular, dtype, rounding, overflow, flush_to_zero, workers)
            flags = bytes(bounds.covers(array).buffer)
        return _positions.judged(status, flags, inverse, array.dtype.kind == "complex", array.shape)


def substitution(*, fma: bool = True, reciprocal: bool = True) -> Substitution:
    """The named algorithm ``substitution`` (``Substitution``): index-order substitution with fused or rounded products and
    a rounded reciprocal or a division."""
    return Substitution(fma=fma, reciprocal=reciprocal)


from .triangular_backward import solve_triangular_backward  # noqa: E402 (it builds on this module)

solve_triangular.backward = solve_triangular_backward
