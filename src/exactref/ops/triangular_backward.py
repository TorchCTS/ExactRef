"""The backward of ``solve_triangular`` (``proofs/solve_triangular.md``, The backward)."""

from __future__ import annotations

import functools
import math
from array import array as int_array

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..exact import ExactArray, exact_entry
from ..formats import Format, Rounding, _float_codes, _part_format, float64, uint8
from ..result import Bounds, Result, exact_bounds
from ._operands import operand
from ._product_core import MatmulShape, _terms, kernel_normal
from ._rounding import compute_format, encode_options, output_format
from ._shapes import broadcast_copies
from . import _positions
from .divide import _negated_array
from .triangular import _bounds, _check, _emulate, _plan, _reference


@ieee
def solve_triangular_backward(A, B, grad, *, upper: bool, left: bool = True, unitriangular: bool = False, X=None, dtype: Format | str | None = None,
                              rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients ``grad_A`` and ``grad_B`` of ``solve_triangular(A, B, ...)`` for the output gradient ``grad``, as
    PyTorch defines them: ``grad_B = A^-H grad`` (a triangular solve) and ``grad_A = -(grad_B X^H)`` (left;
    ``-(X^H grad_B)`` right) on A's triangle (strictly, with ``unitriangular``), ``X`` the forward's solution; where A
    or B is broadcast, each gradient is the sum over its input's copies. Every element is the exact value, rational,
    correctly rounded once. ``covers()`` judges ``grad_B`` as a triangular solve on ``A^H`` and ``grad_A`` by its
    product with the implementation's own ``grad_B`` and the ``X`` it saved, which ``X=`` gives (PyTorch's saved
    forward output): without it ``covers()`` raises TypeError, since a gradient computed from another X differs by more
    than one product's rounding. A broadcast B's ``grad_B``, a sum of other solves, and then ``grad_A`` too, are judged
    by their forward bounds. Non-finite inputs and a zero on a diagonal that is not unit follow the forward's
    per-element rule, on ``A`` and ``B`` for X and on ``A^H`` and ``grad`` for ``grad_B`` (which never reads ``B``);
    an element of ``grad_A`` is NaN where a product it sums reads a non-finite element of ``grad_B`` or X. Where X
    has no elements (an empty batch, or B with no columns) every gradient element sums no terms: +0, exactly.
    ``normal()`` is PyTorch's formula stage by stage, each stage the normal answer of the operation it calls (the
    solves solve_triangular's, the product matmul's, the sums over copies sum's), rounded to ``dtype``, from the
    forward's normal answer in place of the saved X. ``A``, ``B``, and ``grad`` may be earlier results."""
    a_src, b_src, g_src = operand(A), operand(B), operand(grad)
    plan = _plan(a_src.array, b_src.array, upper, left)
    if g_src.array.dtype != a_src.array.dtype or g_src.array.shape != plan.shape:
        raise ValueError(f"solve_triangular.backward: grad must have the solution's dtype {a_src.array.dtype.name} and shape {plan.shape}")
    out = output_format(dtype, a_src.array.dtype)
    options = encode_options(out, rounding, overflow)
    count, n, k = plan.count, plan.n, plan.k
    if count * n * k == 0:
        return _empty_sums(a_src.array.shape, b_src.array.shape, out, plan.shape, X)
    T = a_src.take(plan.t_positions, (count, n, n))
    b = b_src.take(plan.b_positions, (count, n, k))
    g = g_src.take(plan.x_positions, (count, n, k))
    parts = 2 if T.array.dtype.kind == "complex" else 1
    component, fmt = _part_format(out), _part_format(T.array.dtype)
    codes = _float_codes(component, options["rounding"], options["overflow"])
    batch = plan.shape[:-2]
    # A's copies: one reference per A, the copies' columns side by side (every copy of one A solves with it), so its
    # grad_A is one exact sum; ta the kernel positions of grad_A, cols each grouped column's slot in the copies
    ga = _Group(batch, a_src.array.shape[:-2], count, n, k, plan.t_positions, n * n)
    na, R = ga.count, ga.width
    Tg = T if R == 1 else T.take(ga.firsts, (na, n, n))
    bg = b if R == 1 else b.take(ga.cols, (na, n, k * R))
    gg = g if R == 1 else g.take(ga.cols, (na, n, k * R))
    gb = _Group(batch, b_src.array.shape[:-2], count, n, k, plan.b_positions, n * k)
    nb, S = gb.count, gb.width
    # with B broadcast, each copy's y is kept (its enclosure and state) for the sum over B's copies
    x = _native.triangular_backward_reference(bytes(Tg.array.buffer), Tg.array.byteorder == "big", bytes(bg.array.buffer), bg.array.byteorder == "big",
                                              bytes(gg.array.buffer), gg.array.byteorder == "big", fmt._layout, component._layout, na, n, k * R, parts,
                                              unitriangular, *codes, S > 1)
    _native.run([functools.partial(_native.triangular_backward_reference_tile, x, t) for t in range(na)], workers)
    enc_b, fl_b, mid_b, enc_a, fl_a, mid_a = _native.triangular_backward_reference_result(x)
    sb, sa = max(len(fl_b), 1), max(len(fl_a), 1)
    size_b, size_a = len(enc_b) // sb, len(enc_a) // sa
    # each copy's y = A^-H g, rounded, in the kernel order (count, n, k)
    y_enc, y_fl, y_mid = ga.per_copy(enc_b, size_b * parts), ga.per_copy(fl_b, parts), ga.per_copy(mid_b, (len(mid_b) // sb) * parts)
    grad_A = Array(out, a_src.array.shape, _positions.placed(enc_a, size_a, ga.positions, parts))
    exact_A = ExactArray._from_storage(a_src.array.shape, out.components, _positions.placed(fl_a, 1, ga.positions, parts),
                                       _positions.placed(mid_a, len(mid_a) // sa, ga.positions, parts))
    # The adjoint system T^H y = g is upper: reversed, its lower form T2[i][j] = conj(T[n-1-j][n-1-i]), rows reversed
    rev = _native.strided_positions((count, n, n), (n * n, -1, -n), (n - 1) * (n + 1))
    rows = _native.strided_positions((count, n, k), (n * k, -k, 1), (n - 1) * k)
    T2 = T.take(rev, (count, n, n), conjugate=True)
    g2 = g.take(rows, (count, n, k))
    if S == 1:
        grad_B = Array(out, b_src.array.shape, _positions.placed(y_enc, size_b, plan.b_positions, parts))
        exact_B = ExactArray._from_storage(b_src.array.shape, out.components, _positions.placed(y_fl, 1, plan.b_positions, parts),
                                           _positions.placed(y_mid, len(mid_b) // sb, plan.b_positions, parts))
    else:
        # B's copies solve with different matrices: their exact solutions summed per B, rounded once, from each copy's
        # kept solve (its slot in its A's tile)
        _native.triangular_backward_sum(x, nb, k, bytes(ga.tile_of), bytes(ga.col_of), bytes(int_array("q", plan.b_batch)))
        _native.run([functools.partial(_native.triangular_backward_sum_tile, x, t) for t in range(nb * k)], workers)
        enc_s, fl_s, mid_s = _native.triangular_backward_sum_result(x)
        ss = max(len(fl_s), 1)
        grad_B = Array(out, b_src.array.shape, _positions.placed(enc_s, len(enc_s) // ss, gb.positions, parts))
        exact_B = ExactArray._from_storage(b_src.array.shape, out.components, _positions.placed(fl_s, 1, gb.positions, parts),
                                           _positions.placed(mid_s, len(mid_s) // ss, gb.positions, parts))
    y_copy = Array(out, (count, n, k), y_enc)
    y_ref = take_elements(y_copy, rows, (count, n, k))
    inv_b, inv_a = _positions.inverse(gb.positions), _positions.inverse(ga.positions)
    plan2 = _Plan2(count, n, k, plan.a_batch)

    forward_ref = []

    def forward_reference(workers):
        """X's reference in the kernel order, from the reference on this plan (once), which also gives plan.zs: the
        matrices' Z where its stage 2 computed it"""
        if not forward_ref:
            enc, _, _ = _reference(T.array, b.array, plan, unitriangular, out, options, workers)
            forward_ref.append(take_elements(Array(out, plan.shape, enc), plan.x_positions, (count, n, k)))
        return forward_ref[0]

    def tolerance(compute, ulps, flush, standard, workers=None):
        # the forward's bound of X in the kernel order, its Z per distinct A kept for the adjoint system, which reads
        # it reversed (Z(T2)[i][j] = Z(T)[n-1-j][n-1-i])
        x_ref = forward_reference(workers)
        zs = {}
        bx = _bounds(T, b, x_ref, plan, unitriangular, out, options, compute, ulps, flush, standard, workers, zs_out=zs)
        # each copy's y's forward bound in the reversed kernel order
        by = _bounds(T2, g2, y_ref, plan2, unitriangular, out, options, compute, ulps, flush, standard, workers, zs_reversed=zs)
        # back to the kernel order (rows reversed again)
        bb = by.take(rows, (count, n, k))
        cf = compute_format(compute, T.array.dtype)
        if S == 1:
            bound_b = bb.take(inv_b, b_src.array.shape)
        else:
            # the copies' bounds summed, with the sum's own roundings, then the final rounding
            ref = take_elements(grad_B, gb.positions, (nb, n, k))
            arguments = (bytes(y_copy.buffer), y_copy.byteorder == "big", bytes(_parts(bb.tolerance).buffer), False, bytes((bb.parts() if parts == 2 else bb).flags.buffer),
                         bytes(ref.buffer), ref.byteorder == "big", bytes(int_array("q", plan.b_batch)), component._layout, float64._layout, cf._layout,
                         count, nb, n * k * parts, flush, *codes)
            tiles = _native.run([functools.partial(_native.triangular_sum_bounds, *arguments, e0, e1)
                                 for e0, e1 in _native.tiles(nb * n * k * parts, _GRAD_A_TILE)], workers)
            bound_b = _assembled(_native.joined(tiles, 4), out, component, parts, (nb, n, k)).take(inv_b, b_src.array.shape)
        if R > 1:
            bb, bx = bb.take(ga.cols, (na, n, k * R)), bx.take(ga.cols, (na, n, k * R))
            y_g, x_ref = take_elements(y_copy, ga.cols, (na, n, k * R)), take_elements(x_ref, ga.cols, (na, n, k * R))
        else:
            y_g = y_copy
        a_ref = take_elements(grad_A, ga.positions, (na, n, n))
        arguments = (bytes(y_g.buffer), y_g.byteorder == "big", bytes(_parts(bb.tolerance).buffer), False, bytes(x_ref.buffer),
                     x_ref.byteorder == "big", bytes(_parts(bx.tolerance).buffer), False, bytes(a_ref.buffer), a_ref.byteorder == "big",
                     component._layout, float64._layout, cf._layout, na, n, k * R, parts, unitriangular, flush, *codes)
        tiles = _native.run([functools.partial(_native.triangular_grad_a_bounds, *arguments, e0, e1, k)
                             for e0, e1 in _native.tiles(na * n * n, _GRAD_A_TILE)], workers)
        ba = _assembled(_native.joined(tiles, 4), out, component, parts, (na, n, n))
        return {"grad_A": ba.take(inv_a, a_src.array.shape), "grad_B": bound_b}

    def covers(outputs, compute, ulps, flush, standard, workers=None, bounds=None):
        Xa = _covers_arguments(outputs, X, out, plan.shape)
        code = 1 if standard == "any_order" else 0
        found, judged = {}, None

        def judge():
            nonlocal judged
            if judged is None:
                judged = bounds() if bounds else tolerance(compute, ulps, flush, standard, workers)
            return judged

        if S == 1:
            y_out = take_elements(outputs["grad_B"], plan.b_positions, (count, n, k))
            st = _check(T2, g2, take_elements(y_out, rows, (count, n, k)), plan2, unitriangular, out, compute, ulps, flush, standard, code, workers)
            st = _native.take_records(st, 1, _positions.inverse(rows))  # back to the kernel order
        else:
            st = b"\x02" * (nb * n * k)  # a sum of other solves: the forward bound alone
        flags = bytes(judge()["grad_B"].covers(outputs["grad_B"]).buffer) if 2 in st else None
        found["grad_B"] = _positions.judged(st, flags, inv_b if S == 1 else None, parts == 2, b_src.array.shape)
        if Xa is not None:
            if S == 1:
                x_k = take_elements(Xa, plan.x_positions, (count, n, k))
                if R > 1:
                    y_out, x_k = take_elements(y_out, ga.cols, (na, n, k * R)), take_elements(x_k, ga.cols, (na, n, k * R))
                a_k = take_elements(outputs["grad_A"], ga.positions, (na, n, n))
                # over copies: each copy's product, then their sum, is one order of the k R products
                cx = _native.triangular_grad_a_check(bytes(y_out.buffer), y_out.byteorder == "big", bytes(x_k.buffer), x_k.byteorder == "big",
                                                     bytes(a_k.buffer), a_k.byteorder == "big", component._layout,
                                                     compute_format(compute, T.array.dtype)._layout, na, n, k * R, parts, unitriangular, flush,
                                                     1 if R > 1 else code, k)
                _native.run([functools.partial(_native.triangular_grad_a_check_tile, cx, t) for t in range(na * n)], workers)
                sa_ = _native.triangular_grad_a_check_result(cx)
            else:
                sa_ = b"\x02" * (na * n * n)
            flags = bytes(judge()["grad_A"].covers(outputs["grad_A"]).buffer) if 2 in sa_ else None
            found["grad_A"] = _positions.judged(sa_, flags, inv_a, parts == 2, a_src.array.shape)
        return {name: found[name] for name in outputs}

    def normal(compute, flush, workers=None):
        # PyTorch's stages on the inputs' normal values: X the forward's normal answer, grad_B = A^-H grad, grad_A =
        # -(grad_B X^H) (left; -(X^H grad_B) right) on A's triangle, each summed over its input's copies
        st = _Stages(out, options, compute, a_src.array.dtype, flush, workers)
        An, Bn, Gn = st.read(a_src), st.read(b_src), st.read(g_src)
        Xn = st.solve(An, Bn, upper, left, unitriangular)
        Yn = st.solve(_conj_transposed(An), Gn, not upper, left, unitriangular)
        XH = _conj_transposed(Xn)
        GA = _triangle(_negated_array(st.product(Yn, XH) if left else st.product(XH, Yn)), not upper, (1 if upper else -1) * int(unitriangular))
        return {"grad_A": st.copies(GA, An.shape), "grad_B": st.copies(Yn, Bn.shape)}

    return Result("solve_triangular.backward", "correctly_rounded", {"grad_A": grad_A, "grad_B": grad_B}, {"grad_A": exact_A, "grad_B": exact_B},
                  tolerance, normal=normal, covers=covers)


def _covers_arguments(outputs, X, out: Format, shape: tuple):
    """The backward's covers() rules: X= needed, grad_A judged only with grad_B, X of the solution's dtype and shape.
    X's array where grad_A is judged, else None."""
    if X is None:
        raise TypeError("solve_triangular.backward's covers() needs X=, the forward output the implementation saved")
    if "grad_A" in outputs and "grad_B" not in outputs:
        raise TypeError("grad_A is judged by its product with the implementation's grad_B: pass both outputs")
    if "grad_A" not in outputs:
        return None
    Xa = operand(X).array
    if Xa.dtype != out or Xa.shape != shape:
        raise ValueError(f"X must have the solution's dtype {out.name} and shape {shape}")
    return Xa


def _empty_sums(a_shape: tuple, b_shape: tuple, out: Format, shape: tuple, X) -> Result:
    """The gradients where X has no elements: every element a sum of no terms, +0 exactly, tolerance 0."""
    flag, mid = exact_entry(0)
    rounded = {"grad_A": Array.zeros(out, a_shape), "grad_B": Array.zeros(out, b_shape)}
    exact = {}
    for name, array in rounded.items():
        entries = array.size * out.components
        exact[name] = ExactArray._from_storage(array.shape, out.components, bytes([flag]) * entries, mid * entries)
    found = {name: exact_bounds(array) for name, array in rounded.items()}

    def tolerance(compute, ulps, flush, standard, workers=None):
        return found

    def covers(outputs, compute, ulps, flush, standard, workers=None, bounds=None):
        _covers_arguments(outputs, X, out, shape)
        return {name: found[name].covers(array) for name, array in outputs.items()}

    def normal(compute, flush, workers=None):
        return rounded

    return Result("solve_triangular.backward", "correctly_rounded", rounded, exact, tolerance, normal=normal, covers=covers)


class _Stages:
    """One normal() call's arithmetic for every stage of a backward's normal answer: each stage computed in the
    compute format and rounded to the output format by the call's rounding and overflow (``options``), with the
    call's flush, on ``workers``. Every read of an input and every stage goes through it, so each option reaches every
    stage the same way."""

    __slots__ = ("out", "options", "compute", "flush", "workers", "_given")

    def __init__(self, out: Format, options: dict, compute, base: Format, flush: bool, workers) -> None:
        self.out, self.options, self.flush, self.workers, self._given = out, options, flush, workers, compute
        self.compute = compute_format(compute, base)

    def read(self, source) -> Array:
        """An input's normal values (an earlier result's normal answer, with this call's compute format and flush)."""
        return source.normal(self._given, self.flush, self.workers)

    def solve(self, T: Array, B: Array, upper: bool, left: bool, unit: bool) -> Array:
        """solve_triangular's normal answer on the arrays T and B (its normal(): the forward's emulation, products
        rounded on their own, the quotient by division), in X's shape."""
        plan = _plan(T, B, upper, left)
        t = take_elements(T, plan.t_positions, (plan.count, plan.n, plan.n))
        b = take_elements(B, plan.b_positions, (plan.count, plan.n, plan.k))
        return _emulate(t, b, plan, unit, self.out, self.options, self.compute, self.flush, False, False, self.workers, normal=True)

    def product(self, P: Array, Q: Array) -> Array:
        """matmul's normal answer."""
        return kernel_normal(MatmulShape(P, Q), P, Q, self.out, self.compute, self.options, self.flush, False, self.workers)

    def sum(self, terms: Array, half: bool = False) -> Array:
        """Each row of the real ``terms`` (rows, width) summed in index order, sum's normal answer (add's for two
        terms: their exact sum rounded once to the compute format), or with ``half`` its one term times 1/2,
        multiply's; each rounded to the output's parts."""
        width = terms.shape[-1]
        column = Array.from_values(terms.dtype, (width, 1), [0.5] if half else [1.0] * width)
        return kernel_normal(MatmulShape(terms, column), terms, column, _part_format(self.out), self.compute, self.options, self.flush, False,
                             self.workers, exact_terms=_terms(self.compute, terms.dtype, not half, None))

    def copies(self, values: Array, shape: tuple) -> Array:
        """``values`` summed over the broadcast copies of an input of ``shape`` (each element's copies in increasing
        position): sum's normal answer; ``values`` itself where nothing is broadcast."""
        if values.shape == tuple(shape):
            return values
        p = _part_view(values)
        target = tuple(shape) + p.shape[values.ndim :]
        gather, width = broadcast_copies(p.shape, target)
        found = self.sum(take_elements(p, gather, (math.prod(target), width)))
        return Array(self.out, tuple(shape), bytes(take_elements(found, range(found.size), found.shape).buffer))


def _conj_transposed(a: Array) -> Array:
    """Each matrix of ``a`` (..., r, c) transposed and conjugated (..., c, r)."""
    *batch, r, c = a.shape
    return take_elements(a, _positions.transposed(math.prod(batch), r, c), tuple(batch) + (c, r), conjugate=True)


def _triangle(a: Array, lower: bool, offset: int) -> Array:
    """``tril(a, offset)`` (``lower``) or ``triu(a, offset)``: the triangle kept, +0 elsewhere."""
    *batch, n, _ = a.shape
    a = take_elements(a, range(a.size), a.shape)  # little-endian
    joined = Array(a.dtype, (a.size + 1,), bytes(a.buffer) + bytes(Array.zeros(a.dtype, (1,)).buffer))
    return take_elements(joined, _positions.triangle(math.prod(batch), n, lower, offset), a.shape)


def _part_view(a: Array) -> Array:
    """``a`` little-endian, a complex array as its parts (real, its shape and 2)."""
    a = take_elements(a, range(a.size), a.shape)
    return a if a.dtype.kind != "complex" else Array(_part_format(a.dtype), a.shape + (2,), bytes(a.buffer))


class _Group:
    """An input's broadcast copies: ``count`` inputs of ``width`` copies each; ``positions`` the kernel positions of
    each input's matrix (its first copy's, ``span`` elements), ``firsts`` those copies' slots, ``cols`` (width > 1)
    for each slot of the inputs' columns side by side (input, row, copy, column) the copy's (copy, row, column)
    slot, and per copy its input (``tile_of``) and its first column among the input's (``col_of``)."""

    __slots__ = ("count", "width", "positions", "firsts", "cols", "tile_of", "col_of")

    def __init__(self, batch: tuple, shape: tuple, copies: int, n: int, k: int, positions, span: int) -> None:
        gather, width = broadcast_copies(batch, shape)
        self.width = max(width, 1)
        self.count = copies // self.width
        if self.width == 1:
            self.positions, self.firsts, self.cols = positions, None, None
            self.tile_of, self.col_of = int_array("q", range(copies)), int_array("q", bytes(8 * copies))
            return
        gather = int_array("q", gather)
        firsts = gather[::width]
        self.firsts = _native.block_positions(int_array("q", [m * span for m in firsts]), span)
        self.positions = int_array("q")
        self.positions.frombytes(_native.take_records(bytes(int_array("q", positions)), 8, self.firsts))
        self.cols = _native.grouped_columns(gather, self.count, width, n, k)
        # each copy's tile (its input) and first column there
        self.tile_of, self.col_of = int_array("q", bytes(8 * copies)), int_array("q", bytes(8 * copies))
        for a in range(self.count):
            for r in range(width):
                m = gather[a * width + r]
                self.tile_of[m], self.col_of[m] = a, r * k

    def per_copy(self, data: bytes, size: int) -> bytes:
        """A reference over the grouped columns (``size`` bytes an element), back in the copies' kernel order."""
        return data if self.width == 1 else _native.take_records(data, size, _positions.inverse(self.cols))


def _assembled(joined, out: Format, component: Format, parts: int, shape: tuple) -> Bounds:
    """Bounds from a native bound's (tolerance, low, high, flags) bytes, one entry a part."""
    tol, low, high, flags = joined
    if parts == 2:
        total = len(flags)
        return Bounds(Array(float64, (total,), tol), Array(component, (total,), low), Array(component, (total,), high),
                      Array(uint8, (total,), flags)).paired(out, shape)
    return Bounds(Array(float64, shape, tol), Array(out, shape, low), Array(out, shape, high), Array(uint8, shape, flags))


_GRAD_A_TILE = 4096  # grad_A's elements per call of its forward bound, each on a worker


class _Plan2:
    """A plan's sizes and A's copies alone, for the adjoint system in the kernel's order."""

    __slots__ = ("count", "n", "k", "a_batch")

    def __init__(self, count: int, n: int, k: int, a_batch) -> None:
        self.count, self.n, self.k, self.a_batch = count, n, k, a_batch


def _parts(tolerance: Array) -> Array:
    """A tolerance's float64 parts (a complex128 tolerance as its parts in turn), as the C reads them."""
    if tolerance.dtype.kind != "complex":
        return tolerance
    return Array(float64, (tolerance.size * 2,), bytes(tolerance.buffer))

