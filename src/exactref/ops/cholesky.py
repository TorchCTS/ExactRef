"""Cholesky factorization ``A = L L^H`` (``proofs/cholesky.md``)."""

from __future__ import annotations

import functools
import math
from fractions import Fraction

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..algorithm import Algorithm
from ..boundaries import Boundary, OpSpec, Uses, register
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, _part_format, float64, uint8
from ..result import Bounds, Result, checked_output
from . import _positions
from ._operands import Operand, operand, unflagged_radius
from ._rounding import compute_format, encode_options, output_format, tolerance_ulps

register(
    OpSpec(
        "cholesky",
        boundaries={
            "accumulate": Boundary("round", "each entry's step: a_ij and the products of earlier entries of L, summed in the compute format"),
            "root": Boundary("round", "the diagonal entry's square root"),
            "quotient": Boundary("round", "an entry's sum divided by its column's diagonal entry, or multiplied by its rounded reciprocal"),
        },
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "cholesky.backward",
        boundaries={
            "grad_A": Uses("matmul", "tril(L^H grad) and its half-sum"),
            "solves": Uses("solve_triangular", "the two triangular solves by L^H and L"),
        },
        guarantee="correctly_rounded",
    )
)


@ieee
def cholesky(A, *, upper: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
             workers: int | None = None) -> Result:
    """Cholesky factor of each Hermitian positive definite matrix in ``A`` (shape ``(..., n, n)``), as
    ``torch.linalg.cholesky``: the lower ``L`` with ``L L^H = A``, or with ``upper`` the upper ``U = L^H``.

    ``A`` is read only in its lower triangle (the upper one with ``upper``), and the imaginary parts of its diagonal are
    not read. Every element is the exact factor's entry, a rational times the square root of a positive rational,
    correctly rounded once to ``dtype``; the other triangle is zero. A matrix that is not positive definite raises
    ValueError naming its first leading minor that is not positive (proven by enclosures of its pivots, or by an exact
    solve where they cannot decide); a non-finite entry in the read triangle makes that matrix's factor NaN. ``A`` may
    also be an earlier result.

    ``covers()`` checks each element as one step of the factorization on the implementation's own factor: the exact
    residual of ``a_ij - sum_k l_ik conj(l_jk)`` against that step's rounding error (any order of additions, or the
    normal standard), its last operation a correctly rounded root, a division, a product with the rounded reciprocal of
    the diagonal, or one with a reciprocal root of the pivot within ``ulps`` ulps (default 1). ``tolerance()`` is a
    proven forward bound, much wider. ``backward`` takes the implementation's saved factor as ``L=``.
    """
    src = operand(A)
    Aa = src.array
    _check_input(Aa)
    n = Aa.shape[-1]
    count = math.prod(Aa.shape[:-2])
    out = output_format(dtype, Aa.dtype)
    options = encode_options(out, rounding, overflow)
    # the lower form: with upper, the read triangle is A's upper one, transposed and conjugated (U = L^H)
    positions = _lower_positions(count, n, upper)
    Ak = src.take(positions, (count, n, n), conjugate=upper)
    enc, flags, mids = _reference(Ak.array, count, n, out, options, workers, upper)
    # back to A's layout: L as is, or U = L^H (conjugated)
    L = Array(out, (count, n, n), enc)
    exact = ExactArray._from_storage((count, n, n), out.components, flags, mids)
    if upper:
        L = take_elements(L, positions, (count, n, n), conjugate=True)
        exact = _exact_taken(exact, positions, (count, n, n), conjugate=True)
    L = Array(out, Aa.shape, bytes(L.buffer))
    exact = ExactArray._from_storage(Aa.shape, out.components, *exact._storage())
    Lk = Array(out, (count, n, n), enc)  # the reference in the kernel's lower order
    inverse = _positions.inverse(positions)

    def tolerance(compute, ulps, flush, standard, workers=None):
        found = _bounds(Ak, Lk, count, n, out, options, compute, ulps, flush, standard, workers).take(inverse, (count, n, n))
        found = found.conjugated() if upper else found
        return {"L": Bounds(*(Array(a.dtype, Aa.shape, bytes(a.buffer)) for a in found._arrays()))}

    def covers(outputs, compute, ulps, flush, standard, workers=None, bounds=None):
        found = {}
        for name, array in outputs.items():
            kernel = take_elements(array, positions, (count, n, n), conjugate=upper)
            status = _check(Ak, kernel, count, n, out, compute, ulps, flush, 1 if standard == "any_order" else 0, workers)
            flags = None
            if 2 in status:
                flags = bytes((bounds() if bounds else tolerance(compute, ulps, flush, standard, workers))["L"].covers(array).buffer)
            found[name] = _positions.judged(status, flags, inverse, array.dtype.kind == "complex", array.shape)
        return found

    def normal(compute, flush, workers=None):
        An = Ak.normal(compute, flush, workers)
        Ln = _emulate(An, count, n, out, options, compute_format(compute, An.dtype), flush, False, False, workers, normal=True, upper=upper)
        if upper:
            Ln = take_elements(Ln, positions, (count, n, n), conjugate=True)
        return {"L": Array(out, Aa.shape, bytes(Ln.buffer))}

    def backward(grad, *, L=None, **options):
        return cholesky.backward(src, grad, upper=upper, L=L, **options)

    return Result("cholesky", "correctly_rounded", {"L": L}, {"L": exact}, tolerance, backward, normal, covers=covers)


def _check_input(Aa: Array) -> None:
    if Aa.dtype.kind not in ("float", "complex"):
        raise TypeError(f"cholesky needs floating-point or complex input, got {Aa.dtype.name}")
    if Aa.ndim < 2 or Aa.shape[-1] != Aa.shape[-2]:
        raise ValueError(f"cholesky needs square matrices (..., n, n), got {Aa.shape}")


_ULPS = Fraction(1)  # a faithful reciprocal root: MKL's float32 one is up to 0.87 ulps from 1/sqrt(a_jj)


def _ulps(ulps) -> tuple[int, int]:
    """The accuracy in ulps of a reciprocal root of the pivot's sum, by which an implementation may multiply instead of
    dividing by l_jj (Lemma Rc's quotient for Cholesky)."""
    c = tolerance_ulps(ulps, _ULPS)
    return c.numerator, c.denominator


def _bounds(Ak: Operand, Lk: Array, count: int, n: int, out, options: dict, compute, ulps, flush: bool, standard: str, workers) -> Bounds:
    """The forward bound (Lemma Fb, ``csrc/cholesky.c``) in the kernel's lower order."""
    parts = 2 if Ak.array.dtype.kind == "complex" else 1
    component, fmt = _part_format(out), _part_format(Ak.array.dtype)
    ra = unflagged_radius(Ak, compute, ulps, flush, standard, workers)
    x = _native.cholesky_bounds(bytes(Ak.array.buffer), Ak.array.byteorder == "big", bytes(Lk.buffer), Lk.byteorder == "big",
                                None if ra is None else bytes(ra.buffer), ra is not None and ra.byteorder == "big", fmt._layout, component._layout,
                                float64._layout, compute_format(compute, Ak.array.dtype)._layout, count, n, parts, flush,
                                *_float_codes(component, options["rounding"], options["overflow"]), _ulps(ulps))
    _native.run([functools.partial(_native.cholesky_bounds_tile, x, t) for t in range(count)], workers)
    tol, low, high, flags = _native.cholesky_bounds_result(x)
    shape = (count, n, n)
    if parts == 2:
        total = len(flags)
        return Bounds(Array(float64, (total,), tol), Array(component, (total,), low), Array(component, (total,), high),
                      Array(uint8, (total,), flags)).paired(out, shape)
    return Bounds(Array(float64, shape, tol), Array(out, shape, low), Array(out, shape, high), Array(uint8, shape, flags))


def _check(Ak: Operand, Lk: Array, count: int, n: int, out, compute, ulps, flush: bool, code: int, workers, quotient_ulps=None) -> bytes:
    """The residual check's status per element (``csrc/steps.c``) in the kernel's lower order; code as
    ``triangular._check``'s."""
    parts = 2 if Ak.array.dtype.kind == "complex" else 1
    ra = unflagged_radius(Ak, compute, ulps, flush, "any_order" if code == 1 else "normal", workers)
    x = _native.cholesky_check(bytes(Ak.array.buffer), Ak.array.byteorder == "big", bytes(Lk.buffer), Lk.byteorder == "big",
                               _part_format(Ak.array.dtype)._layout, _part_format(out)._layout, compute_format(compute, Ak.array.dtype)._layout,
                               float64._layout, None if ra is None else bytes(ra.buffer), ra is not None and ra.byteorder == "big", count, n, parts, flush,
                               code, _ulps(ulps if quotient_ulps is None else quotient_ulps))
    _native.run([functools.partial(_native.cholesky_check_tile, x, t) for t in range(count * n)], workers)
    return _native.cholesky_check_result(x)


def _emulate(A: Array, count: int, n: int, out, options: dict, compute, flush: bool, fma: bool, reciprocal: bool, workers, normal: bool = False,
             upper: bool = False) -> Array:
    """One Cholesky sequence emulated exactly (``csrc/cholesky.c``), in the kernel's lower order; with ``normal``, the
    normal answer's flush (R3: inputs read by R1, the last rounding flushed by R2); with ``upper``, U's own recurrence on
    A's upper triangle, conjugated."""
    parts = 2 if A.dtype.kind == "complex" else 1
    component = _part_format(out)
    x = _native.cholesky_emulate(bytes(A.buffer), A.byteorder == "big", _part_format(A.dtype)._layout, component._layout, compute._layout, count, n, parts,
                                 flush, fma, reciprocal, *_float_codes(component, options["rounding"], options["overflow"]), normal, upper)
    _native.run([functools.partial(_native.cholesky_emulate_tile, x, t) for t in range(count)], workers)
    return Array(out, (count, n, n), _native.cholesky_emulate_result(x))


class CholeskyUnblocked(Algorithm):
    """One fully specified Cholesky factorization: column by column, each entry's sum in index order from a_ij, each
    product fused into its addition (``fma``) or rounded on its own and then added, the diagonal's root correctly
    rounded, the other entries multiplied by the rounded reciprocal of the diagonal (``reciprocal``) or divided by it,
    every step rounding to nearest even in the input's compute format, each element then rounded to the output. With
    ``fma`` and ``reciprocal`` this is what Accelerate, NVPL, and cuSOLVER compute for small matrices."""

    op = "cholesky"

    def __init__(self, *, fma: bool = True, reciprocal: bool = True) -> None:
        self.fma, self.reciprocal = bool(fma), bool(reciprocal)
        self.name = "cholesky_unblocked"
        self.description = (f"column by column, index order, {'fused' if self.fma else 'rounded'} products, "
                            f"{'times the rounded reciprocal of' if self.reciprocal else 'divided by'} the diagonal")

    def _setup(self, A, upper, dtype, rounding, overflow):
        src = operand(A)
        Aa = src.array
        _check_input(Aa)
        n = Aa.shape[-1]
        count = math.prod(Aa.shape[:-2])
        out = output_format(dtype, Aa.dtype)
        options = encode_options(out, rounding, overflow)
        positions = _lower_positions(count, n, upper)
        return src, Aa, n, count, out, options, positions, src.take(positions, (count, n, n), conjugate=upper)

    @ieee
    def run(self, A, *, upper: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """This algorithm's output, emulated exactly."""
        src, Aa, n, count, out, options, positions, Ak = self._setup(A, upper, dtype, rounding, overflow)
        Lk = _emulate(Ak.array, count, n, out, options, compute_format(None, Ak.array.dtype), flush_to_zero, self.fma, self.reciprocal, workers,
                      upper=upper)
        if upper:
            Lk = take_elements(Lk, positions, (count, n, n), conjugate=True)
        return Array(out, Aa.shape, bytes(Lk.buffer))

    def _bounds(self, A, upper, dtype, rounding, overflow, flush_to_zero, workers) -> Bounds:
        found = cholesky(A, upper=upper, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)
        return found._bounds_of(None, None, flush_to_zero, "normal", workers)

    @ieee
    def tolerance(self, A, *, upper: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                  overflow: str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """Worst-case ``|output - cholesky(A).rounded|`` over this algorithm's finite outputs (Lemma Fb)."""
        return self._bounds(A, upper, dtype, rounding, overflow, flush_to_zero, workers).tolerance

    @ieee
    def finite_range(self, A, *, upper: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                     overflow: str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> tuple[Array, Array]:
        found = self._bounds(A, upper, dtype, rounding, overflow, flush_to_zero, workers)
        return found.low, found.high

    @ieee
    def may_be(self, kind: str, A, *, upper: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        return self._bounds(A, upper, dtype, rounding, overflow, flush_to_zero, workers).may_be(kind)

    @ieee
    def covers(self, output, A, *, upper: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``: each element's step residual within Lemma Rc's bound for its own
        order (``proofs/cholesky.md``, cholesky_unblocked)."""
        src, Aa, n, count, out, options, positions, Ak = self._setup(A, upper, dtype, rounding, overflow)
        array = checked_output(output, out, Aa.shape)
        kernel = take_elements(array, positions, (count, n, n), conjugate=upper)
        # its own quotient: fl(1 / l_jj) or a division, both inside Lemma Rc's reciprocal root at 1/2 ulp; an earlier
        # result's radius at its own default ulps (foundations.md, Results as inputs)
        status = _check(Ak, kernel, count, n, out, None, None, flush_to_zero, 3 if self.fma else 2, workers, quotient_ulps=Fraction(1, 2))
        flags = None
        if 2 in status:
            flags = bytes(self._bounds(A, upper, dtype, rounding, overflow, flush_to_zero, workers).covers(array).buffer)
        return _positions.judged(status, flags, _positions.inverse(positions), array.dtype.kind == "complex", array.shape)


def cholesky_unblocked(*, fma: bool = True, reciprocal: bool = True) -> CholeskyUnblocked:
    """The named algorithm ``cholesky_unblocked`` (``CholeskyUnblocked``)."""
    return CholeskyUnblocked(fma=fma, reciprocal=reciprocal)


def _lower_positions(count: int, n: int, upper: bool):
    """Per kernel slot (m, i, j), the element of A it reads: (m, i, j) itself, or (m, j, i) for the upper form."""
    return _native.strided_positions((count, n, n), (n * n, 1, n) if upper else (n * n, n, 1))


def _exact_taken(exact: ExactArray, positions, shape: tuple, conjugate: bool) -> ExactArray:
    """``exact``'s entries at ``positions`` (conjugated: each imaginary part's sign flipped)."""
    taken = exact.take(positions, shape)
    if not conjugate or taken._components != 2:
        return taken
    flags, mids = taken._storage()
    return ExactArray._from_storage(shape, 2, flags, _native.exact_conjugated(bytes(flags), bytes(mids)))


def _reference(A: Array, count: int, n: int, out, options: dict, workers: int | None, upper: bool = False) -> tuple[bytes, bytes, bytes]:
    parts = 2 if A.dtype.kind == "complex" else 1
    component, fmt = _part_format(out), _part_format(A.dtype)
    x = _native.cholesky_reference(bytes(A.buffer), A.byteorder == "big", fmt._layout, component._layout, count, n, parts,
                                   *_float_codes(component, options["rounding"], options["overflow"]), upper)
    _native.run([functools.partial(_native.cholesky_reference_tile, x, t) for t in range(count)], workers)
    enc, flags, mids, status = _native.cholesky_reference_result(x)
    for m, minor in enumerate(status):
        if minor >= 0:
            raise ValueError(f"cholesky: the matrix at batch index {m} is not positive definite (its leading minor of order {minor} is not positive)")
    return enc, flags, mids


from .cholesky_backward import cholesky_backward  # noqa: E402 (it builds on this module)

cholesky.backward = cholesky_backward
