"""``logsumexp`` (category ``reduction.arithmetic``), and ``softmax`` and ``log_softmax``
(``nn.softmax``).

A row is the elements one output is reduced from (``logsumexp``) or normalized with (``softmax``,
``log_softmax``). With ``m`` its largest element, the weights are ``w_j = exp(x_j - m)`` and ``W``
is their sum: ``logsumexp`` is ``m + log(W)``, ``softmax`` is ``w_j / W`` and ``log_softmax`` is
``(x_j - m) - log(W)``. Each output is that exact value rounded once: ``logsumexp``'s by the
attention kernel (one query ``[1]``, the row as keys), the others' from the row's enclosures,
refined until the rounding is certain (``proofs/logsumexp.md``, ``proofs/softmax.md``,
``proofs/log_softmax.md``). The tolerance is the row program's: the shift, a library exponential
per element, the sum under either standard, and the last steps, each rounded in the compute
format.
"""

from __future__ import annotations

import functools
import math
import operator

from .. import _native
from .._array import Array, take_elements
from .._fenv import ieee
from ..algorithm import Algorithm
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, Uses, default_compute, register
from ..convert import asarray
from ..errors import ReferenceUnavailableError
from ..exact import ExactArray, exact_entry
from ..formats import Format, Rounding, _float_codes, _part_format, float32, float64, get_format, uint8
from ..result import Bounds, Result, check_standard, check_ulps
from ..values import FloatValue
from ._operands import Operand, bools_as_integers, grad_operand, holds, operand
from .conversion import convert_float_format
from ._product_core import combined, renamed
from ._rounding import MAX_PRECISION, bound_precision, compute_format, encode_options, output_format, tolerance_ulps
from ._shapes import unravel
from .any_of import _widest
from .elementwise import multiply, subtract
from .functions import _LIBRARY, DEFAULT_ULPS, exp
from .reduction import _axes, _group_places, _reduction_groups

builtins_sum = sum

_KINDS = {"logsumexp": 0, "softmax": 1, "log_softmax": 2}  # the row program, as the C numbers it
_GRADIENTS = {"log_softmax": 3, "logsumexp": 4}  # a gradient's reference
_PRODUCTS = 8  # softmax's backward in CUDA's form (csrc/exactref.h, SM_PRODUCTS)
_METHODS = {"reciprocal": 1, "stored_exp": 2, "stored_sum": 4}
_TILE = 1 << 13  # elements per call into the C, each on a worker

register(
    OpSpec(
        "logsumexp",
        boundaries={
            "shift": Boundary("round", "each element less the row's largest"),
            "exponential": Uses("exp", "exp of each shifted element: one library exponential"),
            "accumulate": Boundary("round", "the exponentials summed"),
            "logarithm": Uses("log", "log of the sum: one library logarithm"),
            "add": Boundary("round", "the logarithm plus the largest element"),
        },
        guarantee="correctly_rounded",
    )
)
register(
    OpSpec(
        "logsumexp.backward",
        boundaries={
            "grad_x": {
                "result": Uses("logsumexp", "the forward's result"),
                "difference": Uses("subtract", "x - result"),
                "exponential": Uses("exp", "exp(x - result)"),
                "product": Uses("multiply", "grad * exponential"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)
register(
    OpSpec(
        "softmax",
        boundaries={
            "shift": Boundary("round", "each element less the row's largest"),
            "exponential": Uses("exp", "exp of each shifted element: one library exponential"),
            "accumulate": Boundary("round", "the exponentials summed"),
            "normalize": Boundary("round", "each exponential over the sum"),
        },
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs raise, as in PyTorch", "a +inf element makes its row NaN, as in PyTorch"),
    )
)
register(
    OpSpec(
        "softmax.backward",
        boundaries={
            "grad_x": {
                "result": Uses("softmax", "the forward's result"),
                "dot": Uses("matmul", "the row's sum of grad * result"),
                "difference": Uses("subtract", "grad less that sum"),
                "product": Uses("multiply", "the difference * result"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)
register(
    OpSpec(
        "log_softmax",
        boundaries={
            "shift": Boundary("round", "each element less the row's largest"),
            "exponential": Uses("exp", "exp of each shifted element: one library exponential"),
            "accumulate": Boundary("round", "the exponentials summed"),
            "logarithm": Uses("log", "log of the sum: one library logarithm"),
            "subtract": Boundary("round", "each shifted element less the logarithm"),
        },
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs raise, as in PyTorch", "a +inf element makes its row NaN, as in PyTorch"),
    )
)
register(
    OpSpec(
        "log_softmax.backward",
        boundaries={
            "grad_x": {
                "result": Uses("log_softmax", "the forward's result"),
                "total": Uses("sum", "the row's sum of grad"),
                "exponential": Uses("exp", "exp(result)"),
                "difference": Boundary("round", "grad - exponential * total: the product fused into the difference, or rounded first"),
            },
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _data(array: Array) -> tuple:
    """An array's bytes, its layout and whether they are big-endian, as the C reads them."""
    return bytes(array.buffer), array.dtype._layout, array.byteorder == "big"


def _decided(found: list, op: str, back, shape: tuple) -> list:
    """The tiles' results, or ``ReferenceUnavailableError`` naming the first element (numbered
    among the rows, ``back`` giving its place in the input) whose enclosure the precision cap
    left on both sides of a rounding boundary."""
    for tile in found:
        if isinstance(tile, int):
            where = tile if back is None else back.index(tile)
            raise ReferenceUnavailableError(f"{op} element {unravel(where, shape)} could not be rounded with certainty within {MAX_PRECISION} bits")
    return found


class _Rows:
    """An input's elements grouped into rows: ``positions`` the elements row by row, ``outer``
    rows of ``k``, the reduction's ``out_shape``, and ``back`` the place among the rows of each
    element of the input (None where the rows are the input's own order)."""

    def __init__(self, X: Operand, axis, keepdims: bool = False) -> None:
        self.shape = X.array.shape
        self.size = X.array.size
        self._axes = axes = _axes(axis, X.array.ndim)
        self.positions, self.outer, self.k, self.out_shape = _reduction_groups(self.shape, axes, keepdims)
        self._source = None
        self.back = None if isinstance(self.positions, range) else _group_places(self.shape, axes)
        self.rows = X.take(self.positions, (self.outer, self.k))
        self.tiles = _native.tiles(self.outer, max(1, _TILE // max(self.k, 1)))

    def of(self, X: Operand) -> Operand:
        """Another operand of the input's shape, as rows."""
        return X.take(self.positions, (self.outer, self.k))

    def spread(self, per_row: Operand) -> Operand:
        """An operand with one element per row, repeated at every element of the input."""
        if self._source is None:
            self._source = _group_places(self.shape, self._axes, groups=True)
        return per_row.take(self._source, self.shape)

    def elements(self, encodings: bytes, fmt: Format) -> Array:
        """Per-element bytes in the rows' order, as an array of the input's shape."""
        found = Array(fmt, (self.size,), encodings)
        return found.reshape(self.shape) if self.back is None else take_elements(found, self.back, self.shape)

    def entries(self, flags: bytes, midpoints: bytes) -> ExactArray:
        """Per-element exact entries in the rows' order, as the input's shape's."""
        found = ExactArray._from_storage((self.size,), 1, flags, midpoints)
        return found.reshape(self.shape) if self.back is None else found.take(self.back, self.shape)

    def bounds(self, found: list, out: Format) -> Bounds:
        """Per-element bounds in the rows' order, as the input's shape's."""
        tols, lows, highs, flags = found
        n = (self.size,)
        b = Bounds(Array(float64, n, tols), Array(out, n, lows), Array(out, n, highs), Array(uint8, n, flags))
        return b.reshape(self.shape) if self.back is None else b.take(self.back, self.shape)


def _program(op: str, R: _Rows, base: Format, held, stored, methods: int, out: Format, codes: tuple, row_encodings: bytes, given_ulps=None):
    """The row program's tolerance and normal answer for ``op`` over the rows ``R``:
    ``tolerance(...)`` gives the bounds' bytes in the rows' order, and ``normal(...)`` the normal
    answer's. ``base`` is the format the model starts from, ``held`` the format the input is
    converted to first (or None), ``stored`` the format the stored methods round to (or None),
    and ``row_encodings`` the reference in the rows' order."""
    kind = _KINDS[op]
    rows, k = R.rows, R.k
    xd = _data(rows.array)
    held_layout = None if held is None else held._layout
    stored_layout = None if stored is None else stored._layout

    def tolerance(compute, ulps, flush, standard, workers=None) -> list:
        C = compute_format(compute, base)
        chosen = given_ulps if ulps is None else ulps
        ue, ul = tolerance_ulps(chosen, DEFAULT_ULPS["exp"]), tolerance_ulps(chosen, DEFAULT_ULPS["log"])
        arguments = (compute, ulps, flush, standard, workers)
        radius, marks = rows.radius(*arguments), rows.marks(*arguments)
        radii = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
        w = bound_precision(C, out)
        calls = [functools.partial(_native.softmax_bounds, kind, methods, *xd, *radii, None if marks is None else bytes(marks), k, C._layout, held_layout,
                                   stored_layout, flush, ue.numerator, ue.denominator, ul.numerator, ul.denominator, standard == "normal", out._layout,
                                   float64._layout, *codes, row_encodings, w, r0, r1) for r0, r1 in R.tiles]
        return _native.joined(_native.run(calls, workers), 4)

    def normal(compute, flush, workers=None) -> bytes:
        C = compute_format(compute, base)
        xn = _data(rows.normal(compute, flush, workers))
        calls = [functools.partial(_native.softmax_normal, kind, *xn, k, C._layout, held_layout, flush, out._layout, *codes, MAX_PRECISION, r0, r1)
                 for r0, r1 in R.tiles]
        return b"".join(_decided(_native.run(calls, workers), op, R.back, R.shape))

    return tolerance, normal


def _backward_program(op: str, R: _Rows, G: Operand, fmt: Format, out: Format, codes: tuple, row_encodings: bytes, methods: int = 0,
                      products: bool = False, given_ulps=None):
    """A backward's tolerance and normal answer by its row program (``softmax.c``): PyTorch's
    formula on the forward's stored outputs, every step in the compute format. ``G`` holds the
    upstream gradient in the rows' order (a value per row for logsumexp), ``row_encodings`` the
    gradient's reference in the rows' order, and ``methods`` the forward's methods."""
    kind = _KINDS[op]
    rows, k = R.rows, R.k
    xd = _data(rows.array)
    stored = fmt if methods & (_METHODS["stored_exp"] | _METHODS["stored_sum"]) else None
    wide = default_compute(fmt)  # the format the steps' results are stored in

    def uncertainty(operand: Operand, arguments: tuple) -> tuple:
        radius, marks = operand.radius(*arguments), operand.marks(*arguments)
        radii = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
        return (*radii, None if marks is None else bytes(marks))

    def tolerance(compute, ulps, flush, standard, workers=None) -> Bounds:
        C = compute_format(compute, fmt)
        chosen = given_ulps if ulps is None else ulps
        ue, ul = tolerance_ulps(chosen, DEFAULT_ULPS["exp"]), tolerance_ulps(chosen, DEFAULT_ULPS["log"])
        arguments = (compute, ulps, flush, standard, workers)
        w = bound_precision(C, out, fmt)
        # once for every tile: an earlier result's bounds are that result's whole computation
        xu, gd, gu = uncertainty(rows, arguments), (bytes(G.array.buffer), G.array.byteorder == "big"), uncertainty(G, arguments)
        calls = [functools.partial(_native.softmax_backward_bounds, kind, methods | (_PRODUCTS if products else 0), *xd, *xu, *gd, *gu, k, C._layout,
                                   None if stored is None else stored._layout, None if holds(wide, C) else wide._layout, flush, ue.numerator,
                                   ue.denominator, ul.numerator, ul.denominator, standard == "normal", out._layout, float64._layout, *codes,
                                   row_encodings, w, r0, r1) for r0, r1 in R.tiles]
        return R.bounds(_native.joined(_native.run(calls, workers), 4), out)

    def normal(compute, flush, workers=None) -> Array:
        if methods or products:
            raise NotImplementedError(f"a named {op} algorithm has no normal answer")
        C = compute_format(compute, fmt)
        g = G.normal(compute, flush, workers)
        xn, gn = _data(rows.normal(compute, flush, workers)), (bytes(g.buffer), g.byteorder == "big")
        calls = [functools.partial(_native.softmax_backward_normal, kind, *xn, *gn, k, C._layout, wide._layout, flush, out._layout, *codes,
                                   MAX_PRECISION, r0, r1) for r0, r1 in R.tiles]
        return R.elements(b"".join(_decided(_native.run(calls, workers), f"{op}.backward", R.back, R.shape)), out)

    return tolerance, normal


def _attention_problem(R: _Rows, keys: Array, values: Array | None):
    """The attention problem whose logsumexp is the rows', and whose ``grad_key`` is softmax's
    gradient for the upstream gradient ``values``: one query [1], the row as keys, scale 1."""
    from .attention._problem import Problem  # attention imports this package's operations

    fmt = keys.dtype
    q = asarray([1.0], fmt).reshape((1, 1))
    if values is None:
        values = Array(fmt, (R.k, 1), bytes(R.k * fmt.itemsize))  # zeros
    else:
        values = values.reshape((R.outer, R.k, 1))
    return Problem(q, keys.reshape((R.outer, R.k, 1)), values, None, False, 1.0, False)


def _real_input(op: str, x, integers: bool) -> tuple:
    """The input as an operand (a bool array as the integers 0 and 1), the format its model
    starts from, and the format an integer input is converted to first in the model, or None."""
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind == "float":
        return X, fmt, None
    if fmt.kind not in ("int", "bool") or not integers:
        raise TypeError(f"{op} takes floating-point inputs, not {fmt.name}")
    if fmt.kind == "bool":
        X = bools_as_integers(X)
    return X, float32, float32


@ieee
def logsumexp(x, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
              overflow: str | None = None, workers: int | None = None) -> Result:
    """The logarithm of the sum of the exponentials over ``axis`` (None: every dimension; an int
    or a tuple of ints), keeping the reduced dimensions as 1 with ``keepdims``.

    Each output element is the exact ``log(sum(exp(x)))`` of its reduced elements rounded once
    to ``dtype`` (default: the input's format), a floating-point format. It is formed as
    ``m + log(W)`` with ``m`` the largest element and ``W`` the sum of ``exp(x - m)``, so no
    exponential overflows. A single element gives itself; every other finite row gives a
    transcendental value, rounded from an enclosure refined until the rounding is certain
    (``ReferenceUnavailableError`` if a precision cap is reached first). An element of -inf
    adds nothing; a row of only -inf, or of no elements, gives -inf; a +inf element gives inf
    and a NaN gives NaN. Integer and bool inputs give float32 unless ``dtype`` says otherwise,
    as PyTorch gives; the reference is that of the integers themselves, and the tolerance
    covers an implementation that converts them to float32 first.

    ``tolerance()`` bounds PyTorch's method in the compute format: each element less the
    largest, rounded; a library exponential of each, within ``ulps`` units in the last place
    (default 1); their sum, by default normal accumulation (index order, or 2, 4, 8, or 16
    lanes) and with ``standard="any_order"`` any order; a library logarithm within ``ulps``;
    and the largest element added, rounded. ``x`` may also be an earlier result. Proof:
    ``proofs/logsumexp.md``.
    """
    source = operand(x)
    if source.array.dtype.kind == "complex":

        def complex_backward(grad, **options):
            return _logsumexp_backward(source, grad, axis=axis, keepdims=keepdims, **options)

        return _complex_logsumexp(source, axis, keepdims, dtype, rounding, overflow, workers, complex_backward)
    X, base, held = _real_input("logsumexp", x, True)
    out = get_format(dtype) if dtype is not None else base
    if out.kind != "float":
        raise TypeError(f"logsumexp's output dtype must be a floating-point format, got {out.name}")
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    R = _Rows(X, axis, keepdims)
    if R.k == 0 or R.outer == 0:
        # no elements: -inf
        minus = asarray([float("-inf")] * R.outer, out).reshape(R.out_shape)
        encodings = bytes(minus.buffer)
        rounded, exact = minus, ExactArray(R.out_shape, 1, [exact_entry(FloatValue.from_float(float("-inf")))] * R.outer)
    elif held is not None:
        # integers: the row kernel on their exact values
        calls = [functools.partial(_native.softmax_reference, _KINDS["logsumexp"], *_data(R.rows.array), None, None, False, R.k, out._layout, *codes,
                                   MAX_PRECISION, r0, r1) for r0, r1 in R.tiles]
        found = _native.run(calls, workers)
        for tile in found:
            if isinstance(tile, int):
                raise ReferenceUnavailableError(f"logsumexp element {unravel(tile // R.k, R.out_shape)} could not be rounded with certainty within "
                                                f"{MAX_PRECISION} bits")
        encodings, flags, midpoints = _native.joined(found, 3)
        rounded = Array(out, R.out_shape, encodings)
        exact = ExactArray._from_storage(R.out_shape, 1, flags, midpoints)
    else:
        # floats: attention's kernel, which is faster on them
        from .attention._forward import _reference  # attention imports this package's operations

        keys = R.rows.array
        problem = _attention_problem(R, keys, None)
        found, entries = _reference(problem, keys.dtype, encode_options(keys.dtype, Rounding.NEAREST_EVEN, None), out, options, workers)
        rounded = found["logsumexp"].reshape(R.out_shape)
        encodings = bytes(found["logsumexp"].buffer)
        exact = entries["logsumexp"].reshape(R.out_shape)
    bounds_of, normal_of = _program("logsumexp", R, base, held, None, 0, out, codes, encodings)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        tols, lows, highs, flags = bounds_of(compute, ulps, flush, standard, workers)
        shape = R.out_shape
        return {"logsumexp": Bounds(Array(float64, shape, tols), Array(out, shape, lows), Array(out, shape, highs), Array(uint8, shape, flags))}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"logsumexp": Array(out, R.out_shape, normal_of(compute, flush, workers))}

    def backward(grad, **options):
        return _logsumexp_backward(source, grad, axis=axis, keepdims=keepdims, **options)

    return Result("logsumexp", "correctly_rounded", {"logsumexp": rounded}, {"logsumexp": exact}, tolerance, backward, normal)


def _complex_logsumexp(X: Operand, axis, keepdims: bool, dtype, rounding, overflow, workers, backward, method: int = 0, given_ulps=None) -> Result:
    """``logsumexp`` of a complex input: each part of ``log(sum(exp(z)))`` rounded once, with the
    bounds of the sequence whose logarithm is ``method`` (0: the standard one, glibc's)."""
    fmt = X.array.dtype
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "complex":
        raise TypeError(f"logsumexp's output dtype must be a complex format for a complex input, got {out.name}")
    part = _part_format(out)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(part, options["rounding"], options["overflow"])
    R = _Rows(X, axis, keepdims)
    shape, k = R.out_shape, R.k
    zd = bytes(R.rows.array.buffer), _part_format(fmt)._layout, R.rows.array.byteorder == "big"
    if k == 0 or R.outer == 0:
        # no elements: log(0) = -inf + 0i
        rounded = asarray([complex(float("-inf"), 0.0)] * R.outer, out).reshape(shape)
        minus, zero = exact_entry(FloatValue.from_float(float("-inf"))), exact_entry(FloatValue.from_float(0.0))
        exact = ExactArray(shape, 2, [minus, zero] * R.outer)
    else:
        calls = [functools.partial(_native.complex_logsumexp_reference, *zd, k, part._layout, *codes, MAX_PRECISION, r0, r1) for r0, r1 in R.tiles]
        found = _native.run(calls, workers)
        for tile in found:
            if isinstance(tile, int) and tile < 0:
                where = unravel(R.positions[-1 - tile], R.shape)
                raise ValueError(f"logsumexp of a complex input takes finite elements, or a real part of -inf beside a finite imaginary part, with at "
                                 f"least one finite element in each row; element {where} is not")
            if isinstance(tile, int):
                where = unravel(R.positions[tile], R.shape)
                raise ReferenceUnavailableError(f"logsumexp of the row of element {where} could not be rounded with certainty within {MAX_PRECISION} bits")
        encodings, flags, midpoints = _native.joined(found, 3)
        rounded = Array(out, shape, encodings)
        exact = ExactArray._from_storage(shape, 2, flags, midpoints)
    encodings = bytes(rounded.buffer)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        C = compute_format(compute, fmt)
        chosen = given_ulps if ulps is None else ulps
        units = [DEFAULT_ULPS[name] if chosen is None else check_ulps(chosen) for name in _LIBRARY]
        arguments = (compute, ulps, flush, standard, workers)
        radius, marks = R.rows.radius(*arguments), R.rows.marks(*arguments)
        radii = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
        if R.rows._bounds is not None and radius is None:
            # an earlier result whose values are all exact: zero radii, which tell the C that a zero's sign bit is not known
            radii = (bytes(16 * R.size), False)
        w = bound_precision(C, part)
        fractions = tuple(n for u in units for n in (u.numerator, u.denominator))
        calls = [functools.partial(_native.complex_logsumexp_bounds, method, *zd, *radii, None if marks is None else bytes(marks), k, C._layout, flush,
                                   fractions, part._layout, float64._layout, *codes, encodings, w, r0, r1) for r0, r1 in R.tiles]
        tols, lows, highs, set_flags = _native.joined(_native.run(calls, workers), 4)
        n = (2 * R.outer,)
        return {"logsumexp": Bounds(Array(float64, n, tols), Array(part, n, lows), Array(part, n, highs), Array(uint8, n, set_flags)).paired(out, shape)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if method:
            raise NotImplementedError("a named logsumexp algorithm has no normal answer")
        if k == 0 or R.outer == 0:
            return {"logsumexp": rounded}
        C = compute_format(compute, fmt)
        rows = R.rows.normal(compute, flush, workers)
        zn = bytes(rows.buffer), _part_format(fmt)._layout, rows.byteorder == "big"
        calls = [functools.partial(_native.complex_logsumexp_normal, *zn, k, C._layout, flush, part._layout, *codes, MAX_PRECISION, r0, r1)
                 for r0, r1 in R.tiles]
        found = _native.run(calls, workers)
        for tile in found:
            if isinstance(tile, int):
                where = unravel(R.positions[tile], R.shape)
                raise ReferenceUnavailableError(f"logsumexp of the row of element {where} could not be rounded with certainty within {MAX_PRECISION} bits")
        return {"logsumexp": Array(out, shape, b"".join(found))}

    return Result("logsumexp", "correctly_rounded", {"logsumexp": rounded}, {"logsumexp": exact}, tolerance, backward, normal)


def _gradient_reference(op: str, R: _Rows, G: Operand, per_row: bool, out: Format, rounding, overflow, workers) -> tuple:
    """A gradient's rounded array, its exact entries, and its encodings in the rows' order, by
    the row kernel: ``G`` holds a value per row (``per_row``) or per element."""
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    g = G.array if per_row else R.of(G).array
    calls = [functools.partial(_native.softmax_reference, _GRADIENTS[op], *_data(R.rows.array), *_data(g), R.k, out._layout, *codes, MAX_PRECISION, r0, r1)
             for r0, r1 in R.tiles]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), f"{op}.backward", R.back, R.shape), 3)
    return R.elements(encodings, out), R.entries(flags, midpoints), encodings


def _row_gradient(op: str, rounded: Array, exact: ExactArray, program: tuple, hold: bool = True) -> Result:
    """A gradient's result: its own reference, with the bounds and the normal answer of its
    row program (``_backward_program``). With ``hold`` (the operation's own gradient, not a
    named algorithm's) the range also holds the reference, which the program on the forward's
    stored outputs may not reach (``foundations.md``, A chain's range holds the reference)."""
    bounds_of, normal_of = program

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        found = bounds_of(compute, ulps, flush, standard, workers)
        return {"g": _widest(rounded, [found], workers, hold=True) if hold else found}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"g": normal_of(compute, flush, workers)}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined(f"{op}.backward", {"grad_x": inner})


def _chained(op: str, rounded: Array, exact: ExactArray, chain, hold: bool = True) -> Result:
    """A gradient's result: its own reference, with the bounds and the normal answer of
    PyTorch's formula computed step by step by ``chain()``, each step an operation of this
    library. With ``hold`` (the operation's own formula, not a named algorithm's) the range also
    holds the reference (``foundations.md``, A chain's range holds the reference)."""
    steps = []

    def built() -> Result:
        # built when a tolerance or the normal answer is first asked for
        if not steps:
            steps.append(chain())
        return steps[0]

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        # the chain's range, measured from this gradient's own reference (Lemma 3)
        return {"g": _widest(rounded, [built()._bounds_of(compute, ulps, flush, standard, workers)], workers, hold=hold)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        return {"g": built().normal(compute, flush_to_zero=flush, workers=workers)}

    inner = Result(f"{op}.backward", "correctly_rounded", {"g": rounded}, {"g": exact}, tolerance, None, normal)
    return combined(f"{op}.backward", {"grad_x": inner})


@ieee
def _logsumexp_backward(x, grad, axis=None, *, keepdims: bool = False, dtype: Format | str | None = None,
                        rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``logsumexp(x, axis, keepdims=keepdims)`` for the output gradient ``grad``.

    ``grad_x = grad * softmax(x)`` over the reduced elements, in ``x``'s shape and dtype: each
    element is the exact value rounded once. ``tolerance()`` bounds PyTorch's formula computed
    in the compute format, ``grad * exp(x - result)`` with ``result`` as the forward's model
    gives it: the difference rounded, a library exponential, and the product rounded. In
    float16 and bfloat16 PyTorch rounds each of those steps to the dtype: check them with
    ``compute=`` the dtype. Where the row is not finite the value is that formula's by IEEE
    rules on exact values. Integer inputs have no gradient. ``grad`` must have the output's
    shape. ``x`` and ``grad`` may also be earlier results.
    """
    return _logsumexp_gradient(x, grad, axis, keepdims, dtype, rounding, overflow, workers)


def _logsumexp_gradient(x, grad, axis, keepdims, dtype, rounding, overflow, workers, method: int = 0, given_ulps=None) -> Result:
    """``logsumexp``'s gradient; for a complex input ``grad * conj(exp(x - result))``, with the
    forward's result by the complex logarithm ``method``."""
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind not in ("float", "complex"):
        raise TypeError(f"logsumexp backward needs floating-point or complex inputs, got {fmt.name}")
    out = output_format(dtype, fmt)
    R = _Rows(X, axis, keepdims)
    G = grad_operand("logsumexp", grad, R.out_shape, fmt)
    per_row = G.take(range(R.outer), (R.outer,))
    if fmt.kind == "float":
        rounded, exact, encodings = _gradient_reference("logsumexp", R, per_row, True, out, rounding, overflow, workers)
        options = encode_options(out, rounding, overflow)
        codes = _float_codes(out, options["rounding"], options["overflow"])
        return _row_gradient("logsumexp", rounded, exact, _backward_program("logsumexp", R, per_row, fmt, out, codes, encodings))
    else:
        part = _part_format(out)
        options = encode_options(out, rounding, overflow)
        codes = _float_codes(part, options["rounding"], options["overflow"])
        layout = _part_format(fmt)._layout
        gd = bytes(per_row.array.buffer), layout, per_row.array.byteorder == "big"
        zd = bytes(R.rows.array.buffer), layout, R.rows.array.byteorder == "big"
        calls = [functools.partial(_native.complex_logsumexp_gradient_reference, *gd, *zd, R.k, part._layout, *codes, MAX_PRECISION, r0, r1)
                 for r0, r1 in R.tiles]
        found = _native.run(calls, workers)
        for tile in found:
            if isinstance(tile, int) and tile < 0:
                raise ValueError("logsumexp backward of a complex input takes a finite grad and the rows the forward takes; the row of element "
                                 f"{unravel(R.positions[-1 - tile], R.shape)} is not one")
            if isinstance(tile, int):
                raise ReferenceUnavailableError(f"logsumexp.backward element {unravel(R.positions[tile], R.shape)} could not be rounded with certainty "
                                                f"within {MAX_PRECISION} bits")
        encodings, flags, midpoints = _native.joined(found, 3)
        both = Array(out, (R.size,), encodings)
        entries = ExactArray._from_storage((R.size,), 2, flags, midpoints)
        rounded = both.reshape(R.shape) if R.back is None else take_elements(both, R.back, R.shape)
        exact = entries.reshape(R.shape) if R.back is None else entries.take(R.back, R.shape)

    def chain() -> Result:
        # a complex gradient's steps are the complex operations' own models
        result = _complex_logsumexp(X, axis, keepdims, None, Rounding.NEAREST_EVEN, None, workers, None, method, given_ulps)
        shifted = subtract(X, R.spread(operand(result).take(range(R.outer), (R.outer,))), dtype=fmt, workers=workers)
        factor = operand(exp(shifted, dtype=fmt, workers=workers)).take(range(R.size), R.shape, conjugate=True)
        return multiply(R.spread(per_row), factor, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    return _chained("logsumexp", rounded, exact, chain, not method)


logsumexp.backward = _logsumexp_backward


def _normalized(op: str, x, axis, dtype, rounding, overflow, workers, backward, methods: int = 0, given_ulps=None) -> Result:
    """``softmax`` or ``log_softmax`` of ``x`` along ``axis``, with a named algorithm's
    ``methods`` in its bounds."""
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind != "float":
        raise TypeError(f"{op} takes floating-point inputs, not {fmt.name}")
    out = get_format(dtype) if dtype is not None else fmt
    if out.kind != "float":
        raise TypeError(f"{op}'s output dtype must be a floating-point format, got {out.name}")
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    operator.index(axis)
    R = _Rows(X, axis)
    calls = [functools.partial(_native.softmax_reference, _KINDS[op], *_data(R.rows.array), None, None, False, R.k, out._layout, *codes, MAX_PRECISION,
                               r0, r1) for r0, r1 in R.tiles]
    encodings, flags, midpoints = _native.joined(_decided(_native.run(calls, workers), op, R.back, R.shape), 3)
    rounded, exact = R.elements(encodings, out), R.entries(flags, midpoints)
    # with dtype the input is converted to it first: a rounding where it does not hold the input's values
    held = None if holds(out, fmt) else out
    model = R
    if held is not None and fmt.precision > float32.precision and out.precision < float32.precision:
        # PyTorch converts such a value through float32 (to bfloat16 always, to float16 on x86): the model starts from the
        # float32 values, whose rounding to the dtype holds the one-step conversion too
        model = _Rows(operand(convert_float_format(X, float32, workers=workers)), axis)
    # the kernel runs in the output's format: the stored methods round to it
    bounds_of, normal_of = _program(op, model, out, held, out if methods & (_METHODS["stored_exp"] | _METHODS["stored_sum"]) else None, methods, out, codes,
                                    encodings, given_ulps)

    def tolerance(compute, ulps, flush, standard, workers=None) -> dict[str, Bounds]:
        return {op: R.bounds(bounds_of(compute, ulps, flush, standard, workers), out)}

    def normal(compute, flush, workers=None) -> dict[str, Array]:
        if methods:
            raise NotImplementedError(f"a named {op} algorithm has no normal answer")
        return {op: R.elements(normal_of(compute, flush, workers), out)}

    return Result(op, "correctly_rounded", {op: rounded}, {op: exact}, tolerance, backward, normal)


@ieee
def softmax(x, axis=-1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            workers: int | None = None) -> Result:
    """The softmax along ``axis``: each element's exponential over the sum of its row's.

    Each output element is the exact ``exp(x_j) / sum(exp(x))`` over its row (the elements
    along ``axis``) rounded once to ``dtype`` (default: the input's format), a floating-point
    format. A row whose finite elements are all equal gives ``1 / count`` exactly; every other
    value is transcendental and is rounded from the row's enclosures, refined until the rounding
    is certain (``ReferenceUnavailableError`` if a precision cap is reached first). An element
    of -inf gives +0. A row with a NaN or a +inf element, or with no finite element, is NaN, as
    PyTorch gives. Integer and bool inputs raise, as in PyTorch.

    ``tolerance()`` bounds this method in the compute format (with ``dtype``, the input is
    converted to it first and the compute format is that format's): each element less the
    row's largest, rounded; a library exponential of each, within ``ulps`` units in the last
    place (default 1); their sum, by default normal accumulation (index order, or 2, 4, 8,
    or 16 lanes, and for bfloat16 and float16 the shapes PyTorch's kernels for them add in)
    and with ``standard="any_order"`` any order; and each exponential divided by the sum,
    rounded. PyTorch's CPU kernel for the last dimension multiplies by a rounded
    reciprocal instead: ``softmax_algorithm(reciprocal=True)``. ``x`` may also be an earlier
    result. Proof: ``proofs/softmax.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _softmax_backward(source, grad, axis, **options)

    return _normalized("softmax", x, axis, dtype, rounding, overflow, workers, backward)


def _softmax_gradient(x, grad, axis, dtype, rounding, overflow, workers, methods: int = 0, products: bool = False, given_ulps=None) -> Result:
    from .attention._backward import GradProblem  # attention imports this package's operations
    from .attention._backward import backward as attention_backward

    X = operand(x)
    fmt = X.array.dtype
    G = grad_operand("softmax", grad, X.array.shape, fmt)
    out = output_format(dtype, fmt)
    R = _Rows(X, axis)
    if R.size == 0:
        rounded, exact, encodings = Array(out, R.shape, b""), ExactArray._from_storage(R.shape, 1, b"", b""), b""
    else:
        # softmax's gradient is attention's grad_key for one query [1], the row as keys and the upstream gradient as values
        problem = _attention_problem(R, R.rows.array, R.of(G).array)
        ones = asarray([1.0] * R.outer, fmt).reshape((R.outer, 1, 1))
        found = attention_backward(GradProblem(problem, ones), dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        encodings = bytearray(found.rounded["grad_key"].buffer)
        flags, midpoints = (bytearray(part) for part in found.exact["grad_key"]._storage())
        # a row with no finite element has a NaN forward, and PyTorch's formula on it gives NaN: the attention kernel has
        # no kept key there and gives 0
        dead = [i for i, row in enumerate(R.rows.array.tolist()) if not any(math.isfinite(v) for v in row)]
        if dead:
            nan, (flag, midpoint) = bytes(asarray([math.nan], out).buffer), exact_entry(FloatValue.from_float(math.nan))
            size, k = out.itemsize, R.k
            for i in dead:
                encodings[i * k * size : (i + 1) * k * size] = nan * k
                flags[i * k : (i + 1) * k] = bytes([flag]) * k
                midpoints[i * k * 24 : (i + 1) * k * 24] = midpoint * k
        rounded = R.elements(bytes(encodings), out)
        exact = R.entries(bytes(flags), bytes(midpoints))

    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    program = _backward_program("softmax", R, R.of(G), fmt, out, codes, bytes(encodings), methods, products, given_ulps)
    return _row_gradient("softmax", rounded, exact, program, not (methods or products))


@ieee
def _softmax_backward(x, grad, axis=-1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                      overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``softmax(x, axis)`` for the output gradient ``grad``.

    ``grad_x = P_j * (grad_j - sum(grad * P))`` over each row, with ``P`` the row's softmax,
    in ``x``'s shape and dtype: each element is the exact value rounded once, an exact zero
    included. ``tolerance()`` bounds PyTorch's CPU formula computed in the compute format on
    the forward's result, ``(grad - S) * result`` with ``S`` the row's sum of
    ``grad * result`` (a sum of products, bounded as the forward's sum is: by default index
    order, or 2, 4, 8, or 16 lanes, and for bfloat16 and float16 the shapes PyTorch's kernels
    for them add in), the difference rounded and the product rounded. CUDA's formula,
    ``grad * result - result * S``, is ``softmax_algorithm(products=True)``. Integer inputs
    have no gradient. ``grad`` must have ``x``'s shape. ``x`` and ``grad`` may also be earlier
    results.
    """
    return _softmax_gradient(x, grad, axis, dtype, rounding, overflow, workers)


softmax.backward = _softmax_backward


@ieee
def log_softmax(x, axis=-1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                workers: int | None = None) -> Result:
    """The logarithm of the softmax along ``axis``: each element less its row's logsumexp.

    Each output element is the exact ``x_j - log(sum(exp(x)))`` over its row (the elements
    along ``axis``) rounded once to ``dtype`` (default: the input's format), a floating-point
    format. A row with one finite element gives 0 there; every other value is transcendental
    and is rounded from the row's enclosures, refined until the rounding is certain
    (``ReferenceUnavailableError`` if a precision cap is reached first). An element of -inf
    gives -inf. A row with a NaN or a +inf element, or with no finite element, is NaN, as
    PyTorch gives. Integer and bool inputs raise, as in PyTorch.

    ``tolerance()`` bounds PyTorch's method in the compute format (with ``dtype``, the input
    is converted to it first and the compute format is that format's): each element less the
    row's largest, rounded; a library exponential of each, within ``ulps`` units in the last
    place (default 1); their sum, by default normal accumulation and with
    ``standard="any_order"`` any order; a library logarithm of the sum within ``ulps``; and
    each shifted element less that logarithm, rounded. PyTorch's CPU kernel for the last
    dimension in float16 or bfloat16 (the output's format) rounds the sum and its logarithm
    to that format first: ``log_softmax_algorithm(stored_sum=True)``. ``x`` may also be an earlier result.
    Proof: ``proofs/log_softmax.md``.
    """
    source = operand(x)

    def backward(grad, **options):
        return _log_softmax_backward(source, grad, axis, **options)

    return _normalized("log_softmax", x, axis, dtype, rounding, overflow, workers, backward)


def _log_softmax_gradient(x, grad, axis, dtype, rounding, overflow, workers, methods: int = 0, given_ulps=None) -> Result:
    X = operand(x)
    fmt = X.array.dtype
    G = grad_operand("log_softmax", grad, X.array.shape, fmt)
    out = output_format(dtype, fmt)
    R = _Rows(X, axis)
    rounded, exact, encodings = _gradient_reference("log_softmax", R, G, False, out, rounding, overflow, workers)
    options = encode_options(out, rounding, overflow)
    codes = _float_codes(out, options["rounding"], options["overflow"])
    program = _backward_program("log_softmax", R, R.of(G), fmt, out, codes, encodings, methods, False, given_ulps)
    return _row_gradient("log_softmax", rounded, exact, program, not methods)


@ieee
def _log_softmax_backward(x, grad, axis=-1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                          overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``log_softmax(x, axis)`` for the output gradient ``grad``.

    ``grad_x = grad_j - P_j * sum(grad)`` over each row, with ``P`` the row's softmax, in
    ``x``'s shape and dtype: each element is the exact value rounded once; where the row's
    finite elements are all equal or the gradients sum to zero it is rational and rounded
    exactly, ties included. ``tolerance()`` bounds PyTorch's formula computed in the compute
    format on the forward's result, ``grad - exp(result) * G`` with ``G`` the row's sum of
    ``grad`` (bounded as the forward's sum is: by default index order, or 2, 4, 8, or 16
    lanes, and for bfloat16 and float16 the shapes PyTorch's kernels for them add in), a
    library exponential within ``ulps``, and the product fused into the difference or rounded first. Where the row is
    not finite the value is that formula's by IEEE rules on exact values. Integer inputs
    have no gradient. ``grad`` must have ``x``'s shape. ``x`` and ``grad`` may also be
    earlier results.
    """
    return _log_softmax_gradient(x, grad, axis, dtype, rounding, overflow, workers)


log_softmax.backward = _log_softmax_backward

register(
    OpSpec(
        "softmin",
        boundaries={"softmax": Uses("softmax", "softmax of the exact negation of x")},
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs raise, as in PyTorch",),
    )
)
register(
    OpSpec(
        "softmin.backward",
        boundaries={"grad_x": Uses("softmax", "softmax's gradient at -x with the gradient -grad")},
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


def _negated_input(op: str, x) -> Operand:
    """``-x`` for softmin: each element's sign bit changed, exactly; an earlier result's range mirrored."""
    from .divide import _negated

    X = operand(x)
    if X.array.dtype.kind != "float":
        raise TypeError(f"{op} takes floating-point inputs, not {X.array.dtype.name}")
    return _negated(X)


@ieee
def softmin(x, axis=-1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            workers: int | None = None) -> Result:
    """``exp(-x_j) / sum(exp(-x))`` along ``axis``: ``softmax`` of the exact negation of ``x`` (a proxy), as PyTorch
    composes it.

    The negation changes each element's sign bit and rounds nothing, so the reference, the tolerance of the row
    program, its named methods, the normal answer, and the rules for an earlier result are ``softmax``'s at ``-x``:
    each output element is the exact value rounded once to ``dtype`` in the rounding direction asked for. An element
    of +inf gives +0; a row with a NaN or a -inf element, or whose every element is +inf, is NaN. Integer and bool
    inputs raise. Proof: ``proofs/softmin.md``.
    """
    source = operand(x)
    negated = _negated_input("softmin", x)

    def backward(grad, **options):
        return _softmin_backward(source, grad, axis, **options)

    return renamed(_normalized("softmax", negated, axis, dtype, rounding, overflow, workers, None), "softmin", backward, name="softmin")


@ieee
def _softmin_backward(x, grad, axis=-1, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                      overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``softmin(x, axis)`` for the output gradient ``grad``.

    ``grad_x = P_j ((-grad_j) - sum(P (-grad)))`` with ``P`` the row's softmin: ``softmax``'s gradient at ``-x`` with
    the gradient ``-grad`` (negating is exact), one call, whose reference, tolerance, and normal answer it is. That is
    the model of PyTorch's composition, softmax's gradient and then a negation, up to the sign of a zero, and either
    zero is accepted. ``grad`` must have ``x``'s shape. ``x`` and ``grad`` may also be earlier results.
    """
    from .divide import _negated

    found = _softmax_gradient(_negated_input("softmin", x), _negated(operand(grad)), axis, dtype, rounding, overflow, workers)
    return combined("softmin.backward", {"grad_x": found["grad_x"]})


softmin.backward = _softmin_backward

_UNSET = object()  # a query's axis left to the operation's default


def _check(standard: str, ulps) -> None:
    """A query's ``standard`` and ``ulps``, checked before any work."""
    check_standard(standard)
    check_ulps(ulps)


class RowAlgorithm(Algorithm):
    """``logsumexp``, ``softmax`` or ``log_softmax`` by another sequence of steps than the
    standard one, which is PyTorch's Linux CPU kernel's. The reference is the operation's own;
    the algorithm has bounds (``tolerance()``, ``finite_range()``, ``may_be()`` and
    ``covers()``): how far an implementation of this sequence can be from the exact value, each
    library function within its ``ulps`` units in the last place in the compute format and each
    step rounded. ``ulps``, here or in a query, replaces every function's default. No ``run()``
    and no normal answer: the library functions fix no rounding sequence."""

    _default_axis = None

    def __init__(self, op: str, methods: dict, ulps=None) -> None:
        self.op = op
        self.methods = tuple(name for name, on in methods.items() if on)
        if not self.methods:
            raise ValueError(f"{op}_algorithm takes at least one of {', '.join(methods)}")
        self.name = f"{op}_{'_'.join(self.methods)}"
        self.ulps = check_ulps(ulps)
        within = "its default ulps" if self.ulps is None else f"{self.ulps} ulps"
        self.description = f"{op} with {', '.join(_DESCRIPTIONS[op][m] for m in self.methods)}; each library function within {within} in the compute format"

    def _forward(self, x, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        raise NotImplementedError

    def _result(self, x, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        return self._forward(x, self._default_axis if axis is _UNSET else axis, keepdims, dtype, rounding, overflow, workers)

    @ieee
    def tolerance(self, x, axis=_UNSET, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                  overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                  workers: int | None = None) -> Array:
        """Worst-case ``|output - op(x, axis).rounded|`` per element over this algorithm's finite outputs, as
        ``Result.tolerance`` describes; the arguments are the operation's and ``Result.tolerance``'s."""
        _check(standard, ulps)
        return self._result(x, axis, keepdims, dtype, rounding, overflow, workers).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                             standard=standard, workers=workers)

    @ieee
    def finite_range(self, x, axis=_UNSET, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                     overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                     standard: str = "normal", workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output per element, as ``Result.finite_range`` describes; the arguments are
        ``tolerance``'s."""
        _check(standard, ulps)
        return self._result(x, axis, keepdims, dtype, rounding, overflow, workers).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                                standard=standard, workers=workers)

    @ieee
    def may_be(self, kind: str, x, axis=_UNSET, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be``
        describes; the arguments after ``kind`` are ``tolerance``'s."""
        _check(standard, ulps)
        return self._result(x, axis, keepdims, dtype, rounding, overflow, workers).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                          standard=standard, workers=workers)

    @ieee
    def covers(self, output, x, axis=_UNSET, *, keepdims: bool = False, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``'s value, as ``Result.covers`` describes; the arguments after
        ``output`` are ``tolerance``'s."""
        _check(standard, ulps)
        return self._result(x, axis, keepdims, dtype, rounding, overflow, workers).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                          standard=standard, workers=workers)


    def _backward(self, x, grad, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        raise NotImplementedError

    def _gradient(self, x, grad, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        return self._backward(x, grad, self._default_axis if axis is _UNSET else axis, keepdims, dtype, rounding, overflow, workers)["grad_x"]

    @ieee
    def backward_tolerance(self, x, grad, axis=_UNSET, *, keepdims: bool = False, dtype: Format | str | None = None,
                           rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                           flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Array:
        """Worst-case ``|output - op.backward(x, grad, axis).rounded.grad_x|`` per element over the finite gradients of
        this algorithm's formula on its forward's result; the arguments are the backward's and ``Result.tolerance``'s."""
        _check(standard, ulps)
        return self._gradient(x, grad, axis, keepdims, dtype, rounding, overflow, workers).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                                     standard=standard, workers=workers)

    @ieee
    def backward_finite_range(self, x, grad, axis=_UNSET, *, keepdims: bool = False, dtype: Format | str | None = None,
                              rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                              flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite gradient per element; the arguments are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._gradient(x, grad, axis, keepdims, dtype, rounding, overflow, workers).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                                        standard=standard, workers=workers)

    @ieee
    def backward_may_be(self, kind: str, x, grad, axis=_UNSET, *, keepdims: bool = False, dtype: Format | str | None = None,
                        rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                        flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Array:
        """Where the gradient may be ``kind``; the arguments after ``kind`` are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._gradient(x, grad, axis, keepdims, dtype, rounding, overflow, workers).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                                  standard=standard, workers=workers)

    @ieee
    def backward_covers(self, output, x, grad, axis=_UNSET, *, keepdims: bool = False, dtype: Format | str | None = None,
                        rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                        flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Array:
        """Where the gradient can be ``output``'s value; the arguments after ``output`` are ``backward_tolerance``'s."""
        _check(standard, ulps)
        return self._gradient(x, grad, axis, keepdims, dtype, rounding, overflow, workers).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                                  standard=standard, workers=workers)


_DESCRIPTIONS = {
    "softmax": {"reciprocal": "each exponential times a rounded reciprocal of the sum", "stored_exp": "any exponential rounded to the output's format first",
                "products": "the backward as grad * result - result * S"},
    "log_softmax": {"stored_sum": "the sum and its logarithm each rounded to the output's format first"},
    "logsumexp": {"hypot": "the complex logarithm as (log(hypot(x, y)), atan2(y, x))", "sqrt_sum": "the complex logarithm as (log(sqrt(x x + y y)), atan2(y, x))"},
}


class LogsumexpAlgorithm(RowAlgorithm):
    """``logsumexp`` of a complex input with another complex logarithm than glibc's
    (``RowAlgorithm``): ``hypot`` or ``sqrt_sum``, as ``log_algorithm`` names them."""

    def _forward(self, x, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        X = operand(x)
        if X.array.dtype.kind != "complex":
            raise TypeError(f"{self.name} supports complex inputs, not {X.array.dtype.name}")
        return _complex_logsumexp(X, axis, keepdims, dtype, rounding, overflow, workers, None, 1 if self.methods[0] == "hypot" else 2, self.ulps)

    def _backward(self, x, grad, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        if operand(x).array.dtype.kind != "complex":
            raise TypeError(f"{self.name} supports complex inputs, not {operand(x).array.dtype.name}")
        return _logsumexp_gradient(x, grad, axis, keepdims, dtype, rounding, overflow, workers, 1 if self.methods[0] == "hypot" else 2, self.ulps)


class SoftmaxAlgorithm(RowAlgorithm):
    """``softmax`` or ``log_softmax`` by another kernel's steps (``RowAlgorithm``). ``softmax``:
    ``reciprocal`` (the sum's reciprocal rounded once per row, then a product per element:
    PyTorch's CPU kernel for the last dimension, and MPS), ``stored_exp`` (any exponential may
    be rounded to the output's format before it is added or divided: PyTorch's CPU kernel for
    another dimension in float16 or bfloat16) and ``products`` (the backward as
    ``grad * result - result * S``: CUDA's). ``log_softmax``: ``stored_sum`` (the sum and its
    logarithm rounded to the output's format first: PyTorch's CPU kernel for the last dimension
    in float16 or bfloat16). The kernel runs in the output's format: ``dtype``'s, else the
    input's, and for a backward the input's. The queries take no ``keepdims``."""

    _default_axis = -1

    def _code(self) -> int:
        return builtins_sum(_METHODS[m] for m in self.methods if m in _METHODS)

    def _forward(self, x, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        return _normalized(self.op, x, axis, dtype, rounding, overflow, workers, None, self._code(), self.ulps)

    def _backward(self, x, grad, axis, keepdims, dtype, rounding, overflow, workers) -> Result:
        if self.op == "softmax":
            return _softmax_gradient(x, grad, axis, dtype, rounding, overflow, workers, self._code(), "products" in self.methods, self.ulps)
        return _log_softmax_gradient(x, grad, axis, dtype, rounding, overflow, workers, self._code(), self.ulps)


def softmax_algorithm(*, reciprocal: bool = False, stored_exp: bool = False, products: bool = False, ulps=None) -> SoftmaxAlgorithm:
    """``softmax`` by another kernel's steps (``SoftmaxAlgorithm``): any of ``reciprocal``,
    ``stored_exp`` and ``products``."""
    return SoftmaxAlgorithm("softmax", {"reciprocal": reciprocal, "stored_exp": stored_exp, "products": products}, ulps)


def log_softmax_algorithm(*, stored_sum: bool = False, ulps=None) -> SoftmaxAlgorithm:
    """``log_softmax`` by another kernel's steps (``SoftmaxAlgorithm``): ``stored_sum``."""
    return SoftmaxAlgorithm("log_softmax", {"stored_sum": stored_sum}, ulps)


def logsumexp_algorithm(*, hypot: bool = False, sqrt_sum: bool = False, ulps=None) -> LogsumexpAlgorithm:
    """A complex ``logsumexp`` whose logarithm is another sequence (``LogsumexpAlgorithm``):
    ``hypot``, the macOS CPU's and CUDA's, or ``sqrt_sum``, MPS's."""
    if hypot == sqrt_sum:
        raise ValueError("logsumexp_algorithm takes exactly one of hypot, sqrt_sum")
    return LogsumexpAlgorithm("logsumexp", {"hypot": hypot, "sqrt_sum": sqrt_sum}, ulps)


__all__ = ["logsumexp", "logsumexp_algorithm", "LogsumexpAlgorithm", "RowAlgorithm", "softmax", "log_softmax", "softmax_algorithm",
           "log_softmax_algorithm", "SoftmaxAlgorithm"]
