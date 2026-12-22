"""The backward of ``cholesky`` (``proofs/cholesky.md``, The backward)."""

from __future__ import annotations

import functools
import math

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..exact import ExactArray
from ..formats import Format, Rounding, _float_codes, _part_format, float64, uint8
from ..result import Bounds, Result, checked_output
from . import _positions
from ._operands import operand, unflagged_radius
from ._rounding import compute_format, encode_options, output_format
from .cholesky import _check_input, _emulate, _lower_positions


@ieee
def cholesky_backward(A, grad, *, upper: bool = False, L=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                      overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient ``grad_A`` of ``cholesky(A, upper=upper)`` for the output gradient ``grad``, as PyTorch defines it:
    ``grad_A = L^-H Phi(tril(L^H gL)) L^-1`` with ``Phi(M) = (M + tril(M, -1)^H) / 2``, ``gL = grad`` (``grad^H``
    with ``upper``; only the factor's triangle of it is read), on the exact factor: symmetric for real values, and for
    complex ones not Hermitian in general (``Phi`` halves ``M``'s complex diagonal). Every element is the exact value,
    a sum of rational multiples of square roots of rationals, correctly rounded once.
    ``covers()`` judges ``grad_A`` by ``L^H grad_A L - Phi(tril(L^H gL))`` on the implementation's own factor, which
    ``L=`` gives (PyTorch's saved forward output): without it ``covers()`` raises TypeError. A non-finite entry in
    the read triangles makes that matrix's gradient NaN; a matrix that is not positive definite raises ValueError.
    ``normal()`` is PyTorch's formula stage by stage, each stage the normal answer of the operation it calls (the
    product matmul's, the sum and the halving add's and multiply's, the solves solve_triangular's), rounded to
    ``dtype``, from the forward's normal answer in place of the saved L. ``A`` and ``grad`` may be earlier results."""
    a_src, g_src = operand(A), operand(grad)
    Aa = a_src.array
    _check_input(Aa)
    if g_src.array.dtype != Aa.dtype or g_src.array.shape != Aa.shape:
        raise ValueError(f"cholesky.backward: grad must have A's dtype {Aa.dtype.name} and shape {Aa.shape}")
    n = Aa.shape[-1]
    count = math.prod(Aa.shape[:-2])
    out = output_format(dtype, Aa.dtype)
    options = encode_options(out, rounding, overflow)
    # the lower forms: with upper, A's and grad's upper triangles, transposed and conjugated (L = U^H, gL = gU^H)
    positions = _lower_positions(count, n, upper)
    Ak = a_src.take(positions, (count, n, n), conjugate=upper)
    gk = g_src.take(positions, (count, n, n), conjugate=upper)
    parts = 2 if Aa.dtype.kind == "complex" else 1
    component, fmt = _part_format(out), _part_format(Aa.dtype)
    x = _native.cholesky_backward_reference(bytes(Ak.array.buffer), Ak.array.byteorder == "big", bytes(gk.array.buffer), gk.array.byteorder == "big",
                                            fmt._layout, component._layout, count, n, parts, *_float_codes(component, options["rounding"], options["overflow"]))
    _native.run([functools.partial(_native.cholesky_backward_reference_tile, x, t) for t in range(count)], workers)
    enc, flags, mids, status = _native.cholesky_backward_reference_result(x)
    for m, minor in enumerate(status):
        if minor >= 0:
            raise ValueError(f"cholesky.backward: the matrix at batch index {m} is not positive definite (its leading minor of order {minor} is not positive)")
    # grad_A is in A's layout for either form (PyTorch returns it untransposed)
    grad_A = Array(out, Aa.shape, enc)
    exact = ExactArray._from_storage(Aa.shape, out.components, flags, mids)

    forward_ref = []

    def tolerance(compute, ulps, flush, standard, workers=None):
        from .cholesky import _bounds, _reference
        from .triangular_backward import _parts
        # L's reference in the kernel's lower order, computed once; its forward bound per argument set
        if not forward_ref:
            forward_ref.append(Array(out, (count, n, n), _reference(Ak.array, count, n, out, options, workers, upper)[0]))
        lr = forward_ref[0]
        tl = _parts(_bounds(Ak, lr, count, n, out, options, compute, ulps, flush, standard, workers).tolerance)
        rg = unflagged_radius(gk, compute, ulps, flush, standard, workers)
        bx = _native.cholesky_grad_bounds(bytes(lr.buffer), lr.byteorder == "big", bytes(tl.buffer), tl.byteorder == "big", bytes(gk.array.buffer),
                                          gk.array.byteorder == "big", None if rg is None else bytes(rg.buffer), rg is not None and rg.byteorder == "big",
                                          bytes(grad_A.buffer), grad_A.byteorder == "big", fmt._layout, component._layout, float64._layout,
                                          compute_format(compute, Aa.dtype)._layout, count, n, parts, flush,
                                          *_float_codes(component, options["rounding"], options["overflow"]))
        _native.run([functools.partial(_native.cholesky_grad_bounds_tile, bx, t) for t in range(count)], workers)
        tol, low, high, flags = _native.cholesky_grad_bounds_result(bx)
        if parts == 2:
            total = len(flags)
            found = Bounds(Array(float64, (total,), tol), Array(component, (total,), low), Array(component, (total,), high),
                           Array(uint8, (total,), flags)).paired(out, Aa.shape)
        else:
            found = Bounds(Array(float64, Aa.shape, tol), Array(out, Aa.shape, low), Array(out, Aa.shape, high), Array(uint8, Aa.shape, flags))
        return {"grad_A": found}

    def covers(outputs, compute, ulps, flush, standard, workers=None, bounds=None):
        if L is None:
            raise TypeError("cholesky.backward's covers() needs L=, the factor the implementation saved")
        La = checked_output(operand(L).array, out, Aa.shape)
        Lk = take_elements(La, positions, (count, n, n), conjugate=upper)
        Ga = outputs["grad_A"]
        rg = unflagged_radius(gk, compute, ulps, flush, standard, workers)
        cx = _native.cholesky_grad_check(bytes(Lk.buffer), Lk.byteorder == "big", bytes(Ga.buffer), Ga.byteorder == "big", bytes(gk.array.buffer),
                                         gk.array.byteorder == "big", component._layout, fmt._layout, float64._layout,
                                         compute_format(compute, Aa.dtype)._layout, None if rg is None else bytes(rg.buffer),
                                         rg is not None and rg.byteorder == "big", count, n, parts, flush)
        _native.run([functools.partial(_native.cholesky_grad_check_tile, cx, t) for t in range(count)], workers)
        status = _native.cholesky_grad_check_result(cx)
        flags = None
        if 2 in status:
            flags = bytes((bounds() if bounds else tolerance(compute, ulps, flush, standard, workers))["grad_A"].covers(Ga).buffer)
        return {"grad_A": _positions.judged(status, flags, None, parts == 2, Aa.shape)}

    def normal(compute, flush, workers=None):
        # PyTorch's stages on the lower forms' normal values: L the forward's normal answer, M = tril(L^H gL),
        # S = M + tril(M, -1)^H, H = 0.5 S, then grad_A = L^-H H L^-1 by two solves
        from .triangular_backward import _conj_transposed, _part_view, _Stages, _triangle
        if count * n == 0:
            return {"grad_A": grad_A}
        st = _Stages(out, options, compute, Aa.dtype, flush, workers)
        An, gn = st.read(Ak), st.read(gk)
        Ln = _emulate(An, count, n, st.out, st.options, st.compute, st.flush, False, False, st.workers, normal=True, upper=upper)  # with upper U^H, as PyTorch's L = U.mH
        LH, gL = _conj_transposed(Ln), _triangle(gn, True, 0)
        M = _triangle(st.product(LH, gL), True, 0)
        pm, pt = _part_view(M), _part_view(_conj_transposed(_triangle(M, True, -1)))
        size = pm.size
        # each part's two terms side by side, then their sum; each part halved
        pair = take_elements(Array(pm.dtype, (2 * size,), bytes(pm.buffer) + bytes(pt.buffer)), _native.strided_positions((size, 2), (1, size)),
                             (size, 2))
        S = st.sum(pair)
        H = st.sum(Array(S.dtype, (size, 1), bytes(take_elements(S, range(size), S.shape).buffer)), half=True)
        H = Array(out, (count, n, n), bytes(take_elements(H, range(size), H.shape).buffer))
        Z = st.solve(Ln, st.solve(LH, H, True, True, False), False, False, False)
        return {"grad_A": Array(out, Aa.shape, bytes(take_elements(Z, range(Z.size), Z.shape).buffer))}

    return Result("cholesky.backward", "correctly_rounded", {"grad_A": grad_A}, {"grad_A": exact}, tolerance, normal=normal, covers=covers)

