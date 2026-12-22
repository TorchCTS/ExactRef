"""Elementwise ``multiply`` and ``add`` (category ``arithmetic.basic``).

Each is one call of matmul's product (a proxy): ``multiply`` makes every element a
one-term product, ``add`` makes every element the two-term dot ``[x, y] . [1, alpha]``,
and each backward gradient is one product summed over the broadcast copies. So every
output is the exact value rounded once, the normal answer and the results-as-inputs
rules are matmul's, and so is the tolerance, tightened for elements of few terms (Lemma
F) and for ``add`` with ``alpha`` 1 or -1 (Lemma U) (``proofs/multiply.md``,
``proofs/add.md``, ``proofs/foundations.md``). The named algorithms
``multiply_held_scalar`` and ``add_held_scalar`` describe implementations that round each
scalar operand (and ``alpha``) to a format first: the operation's model at the held
values, its bounds measured from the operation's reference (Held scalars).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from fractions import Fraction

from .._fenv import ieee
from ..algorithm import Algorithm
from .. import _native
from .._array import Array, as_parts_layout, take_elements
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..convert import asarray
from ..formats import FORMATS, ComplexFormat, FloatFormat, Format, Rounding, _part_format, bool_, complex64, float64, get_format, int64, uint8, uint64
from ..result import Result, check_kind, check_standard, check_ulps
from ..values import ComplexValue, FloatValue
from ._operands import (Operand, _float_value, broadcast_to, concatenated, exact_scalar, folded_operand, grad_operand, holding_format, holds,
                        integer_promotion, integers_in, integers_read_as, is_unit, joint_format, operand, promoted_format, repeated_operand,
                        scalar_operand, stacked, storable)
from ._rounding import compute_format, encode_options, output_format
from ._shapes import broadcast_copies, broadcast_shapes
from ._paths import BinaryAlgorithm
from ._product_core import chained, combined, conjugate_scalar, gradient, patched, product, renamed, reshaped

_LIMITATIONS = (
    "array operands must be of one kind (integer, floating-point or complex); other mixes are converted by the consumer",
    "bool operands are not supported",
)

register(
    OpSpec(
        "multiply",
        boundaries={"product": Uses("matmul", "x * y: one product per element")},
        guarantee="correctly_rounded",
        limitations=_LIMITATIONS,
    )
)
register(
    OpSpec(
        "multiply.backward",
        boundaries={
            "grad_x": Uses("matmul", "grad * conj(y), summed over x's broadcast copies"),
            "grad_y": Uses("matmul", "grad * conj(x), summed over y's broadcast copies"),
        },
        guarantee="correctly_rounded",
        limitations=(
            NO_INTEGER_GRADIENT,
            "where an operand is broadcast, PyTorch rounds each product to the dtype before summing the copies, "
            "an extra rounding the default tolerance does not budget",
        ),
    )
)
register(
    OpSpec(
        "add",
        boundaries={"sum": Uses("matmul", "x * 1 + y * alpha: two products per element")},
        guarantee="correctly_rounded",
        limitations=_LIMITATIONS,
    )
)
register(
    OpSpec(
        "add.backward",
        boundaries={
            "grad_x": Uses("matmul", "grad, summed over x's broadcast copies"),
            "grad_y": Uses("matmul", "grad * conj(alpha), summed over y's broadcast copies"),
        },
        guarantee="correctly_rounded",
        limitations=(
            NO_INTEGER_GRADIENT,
            "where an operand is broadcast, PyTorch may round each product to the dtype before summing the copies, "
            "an extra rounding the default tolerance does not budget",
        ),
    )
)

_SCALARS = (int, float, complex, Fraction, FloatValue, ComplexValue)
_WIDE = ("float", "complex")  # the kinds multiply's and add's wide integer scalars are read beside (_inputs)


def promoted(op: str, xs: list, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
             scalar_kinds: Sequence[str] | None = None) -> tuple[list[Operand], Format, Format]:
    """Array operands (arrays or earlier results) as operands in their promoted format, that
    format, and the output format ``dtype`` gives, checked with ``rounding`` and ``overflow``
    before any operand is converted. As in PyTorch, operands of shape () take part in the
    promotion only when every operand has shape (); one the promoted format does not hold
    (wider, beside an operand with dimensions) stays in its own format. With ``scalar_kinds``
    (the kinds of the scalar operands beside them, ``_inputs``'), integer arrays beside a
    floating-point operand promote as PyTorch promotes them: to the format of the
    floating-point arrays of shape () (as ``promoted_format`` promotes those), else, beside a
    floating-point scalar, to float32, PyTorch's default dtype. They keep their exact values,
    read as converted to that format first (``integers_read_as``); a float8 format raises TypeError,
    as in PyTorch. Integer arrays beside a complex operand of shape () or a complex scalar promote to that operand's
    format, else complex64, and are read as converted to its parts' format the same way, each the real part. Beside
    complex operands with dimensions a real earlier result of shape () is
    converted to a complex format whose parts hold it, exactly, with its bounds; where every
    operand has shape (), complex and real ones promote together, as PyTorch promotes them: to
    the complex format whose parts are the promoted format of the complex operands' parts and
    the real operands, each real one converted to it the same way; with ``scalar_kinds``,
    integer ones there keep that format and are read as converted to its parts' format
    (``integers_read_as``), each the real part. Without ``scalar_kinds`` every operand must be
    of one kind."""
    found = [operand(x) for x in xs]
    dtypes = [X.array.dtype for X in found]
    lead = [f for X, f in zip(found, dtypes) if X.array.ndim]
    # integers beside floating-point operands: arrays with dimensions all integer, or every operand of shape ()
    integers = {f.kind for f in lead} == {"int"} if lead else "int" in {f.kind for f in dtypes}
    lead = lead or dtypes
    floats = [f for f in dtypes if f.kind == "float"]
    kinds = {f.kind for f in dtypes}
    scalars_only = not any(X.array.ndim for X in found)
    # every operand of shape (), complex and integer ones among them (with scalar_kinds): the integers promote too
    complex_integers = scalar_kinds is not None and scalars_only and {"complex", "int"} <= kinds <= {"complex", "float", "int"}
    complexes = [f for f in dtypes if f.kind == "complex"]
    if scalar_kinds is not None and integers and not scalars_only and (complexes or "complex" in scalar_kinds):
        # integer arrays beside a complex operand of shape () or a complex scalar: its format, else complex64 (PyTorch's
        # default complex dtype), the integers read as converted to its parts' format, each the real part
        if any(f.kind not in ("int", "complex") for f in dtypes):
            raise TypeError(f"{op} operands must be of one kind, got {', '.join(f.name for f in dtypes)}")
        fmt = promoted_format(complexes) if complexes else complex64
        out_format = output_format(dtype, fmt)
        encode_options(out_format, rounding, overflow)
        return [integers_read_as(X, fmt.component) if X.array.dtype.kind == "int" else X for X in found], fmt, out_format
    if scalar_kinds is not None and integers and (floats or "float" in scalar_kinds) and not complex_integers:
        if any(f.kind not in ("int", "float") for f in dtypes):
            raise TypeError(f"{op} operands must be of one kind, got {', '.join(f.name for f in dtypes)}")
        fmt = integer_promotion(op, floats)
        out_format = output_format(dtype, fmt)
        encode_options(out_format, rounding, overflow)
        return [integers_read_as(X, fmt) if X.array.dtype.kind == "int" else X.converted(fmt) if holds(fmt, X.array.dtype) else X
                for X in found], fmt, out_format
    if scalars_only and kinds - {"int"} == {"complex", "float"} and (complex_integers or "int" not in kinds):
        fmt = _complex_of(promoted_format([_part_format(f) for f in dtypes if f.kind != "int"]))
    else:
        fmt = promoted_format([f for f in lead if f.kind != "int"] if complex_integers else lead)
    if complex_integers:
        # read as converted to the parts' format, as beside floating-point operands; each is then the real part
        found = [integers_read_as(X, fmt.component) if f.kind == "int" else X for X, f in zip(found, dtypes)]
    if fmt.kind == "complex" and any(f.kind == "float" for f in dtypes):
        # a real operand of shape () (an earlier result beside complex operands with dimensions, which _sources keeps
        # with its bounds, or any where every operand has shape ()) in a complex format whose parts hold it, as PyTorch
        # converts it: exactly, with its bounds
        def holding(f):
            return fmt if holds(fmt.component, f) else _complex_of(f)

        found = [X.complexified(holding(f)) if f.kind == "float" and not X.array.ndim else X for X, f in zip(found, dtypes)]
        dtypes = [X.array.dtype for X in found]
    if any(f.kind != fmt.kind and not (complex_integers and f.kind == "int") for f in dtypes):
        raise TypeError(f"{op} operands must be of one kind, got {', '.join(f.name for f in dtypes)}")
    if fmt.kind == "bool":
        raise TypeError(f"{op} does not support bool operands")
    out_format = output_format(dtype, fmt)
    encode_options(out_format, rounding, overflow)
    return [X if X.array.dtype.kind == "int" and complex_integers else X.converted(fmt) if holds(fmt, X.array.dtype) else X for X in found], fmt, out_format


def _times(a, b) -> FloatValue:
    """The exact product of two real scalars (ints or ``FloatValue``s), by IEEE rules where one is not finite."""
    a, b = (v if isinstance(v, FloatValue) else FloatValue("finite", v < 0, abs(v)) for v in (a, b))
    negative = a.negative != b.negative
    if a.is_nan or b.is_nan or (a.is_infinite and b.is_zero) or (a.is_zero and b.is_infinite):
        return FloatValue.nan()
    if a.is_infinite or b.is_infinite:
        return FloatValue.infinity(negative)
    if a.is_zero or b.is_zero:
        return FloatValue.zero(negative)
    return FloatValue("finite", negative, a.significand * b.significand, a.exponent + b.exponent)


def _scalar_kind(x) -> str:
    """A scalar's kind: "int", "float" or "complex"."""
    value = exact_scalar(x)
    return "int" if isinstance(value, int) else "complex" if isinstance(value, ComplexValue) else "float"


_KIND_ORDER = {"int": 0, "float": 1, "complex": 2}


def _sources(*xs) -> tuple:
    """The operands as the forward reads them: arrays and earlier results as ``Operand``s, scalars
    as given, and an array of shape () beside an array with dimensions of a wider kind (an integer
    beside a floating-point or complex one, a floating-point beside a complex one) as its value, a
    scalar, as PyTorch reads it there. An earlier result of shape () stays an operand with its
    bounds; an integer one there is read as converted to the arrays' format (their parts' for
    complex ones), as PyTorch converts a 0-d tensor (``integers_read_as``), its exact value held in
    float64 (TypeError past 2**53 in magnitude), and gets no gradient.
    The backward is computed from these, so a caller's later change to an input does not reach it."""
    found = tuple(x if isinstance(x, _SCALARS) else operand(x) for x in xs)
    lead = [X.array.dtype for X in found if not isinstance(X, _SCALARS) and X.array.ndim]
    top = max((_KIND_ORDER.get(f.kind, -1) for f in lead), default=-1)

    def lower(X) -> bool:
        return not isinstance(X, _SCALARS) and not X.array.ndim and _KIND_ORDER.get(X.array.dtype.kind, top) < top

    def read(X):
        if not lower(X):
            return X
        if not X.uncertain:
            return exact_scalar(X.array)
        if X.array.dtype.kind != "int":
            return X
        if abs(X.array.value(())) > 2**53:
            raise TypeError(f"an {X.array.dtype.name} earlier result past 2**53 in magnitude beside floating-point or complex arrays "
                            "needs converting to a floating-point format first (int_to_float)")
        part = promoted_format([_part_format(f) for f in lead if _KIND_ORDER.get(f.kind) == top])
        return _IntegerRead(integers_in(integers_read_as(X, part), float64), X)

    return tuple(read(X) for X in found)


class _IntegerRead(Operand):
    """An integer earlier result of shape () read as converted to a floating-point format (``_sources``), with
    ``origin``, the integer operand, which has no gradient."""

    __slots__ = ("origin",)

    def __init__(self, converted: Operand, origin: Operand) -> None:
        super().__init__(converted.array, converted._bounds, converted._normal, converted._earlier, converted.held)
        self.origin = origin


def _array_sources(*sources) -> list[Operand]:
    """The sources (``_sources``') that are arrays or earlier results, as operands in their own formats: a backward
    checks these, as an integer of shape () may be read as a floating-point scalar or converted."""
    return [operand(s) for s in sources if not isinstance(s, _SCALARS)]


def _no_gradient(source) -> bool:
    """Whether a source (``_sources``') gets no gradient: a scalar, or an integer earlier result read as converted."""
    return isinstance(source, (*_SCALARS, _IntegerRead))


def _inputs(op: str, *xs, dtype=None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            wide_integers: tuple = ()) -> tuple:
    """Array operands (arrays or earlier results, ``promoted``) and scalars: each as an
    operand broadcast to the common shape; then the promoted format, the output format
    (``promoted`` checks it and the modes first) and the shape. Scalars do not take part in
    the promotion (as in PyTorch), and neither does an operand of shape () beside one with
    dimensions, but for one: integer arrays beside a floating-point operand promote to a
    floating-point format (``promoted``). A scalar, and an array of shape () that the promoted
    format does not hold, is taken by its value, held exactly (``scalar_operand``); an earlier
    result of shape () stays an operand in its own format, with its bounds, but where
    ``_sources`` took it by its value (``proofs/multiply.md``). Where the promoted format's
    kind is one of ``wide_integers`` ("float", "complex"), an integer scalar that no binary
    format of at most 64 bits holds is held exactly in int64 or uint64 instead, read as
    converted to the promoted format first, as an integer array is (``integers_read_as``):
    beside complex operands to its parts' format, as the real part (``_complex_by_integer``,
    ``_complex_add_by_integer``)."""
    at = [i for i, x in enumerate(xs) if not isinstance(x, _SCALARS)]
    if not at:
        raise TypeError(f"{op} needs at least one array operand")
    scalar_kinds = [_scalar_kind(x) for i, x in enumerate(xs) if i not in at]
    arrays, fmt, out = promoted(op, [xs[i] for i in at], dtype, rounding, overflow, scalar_kinds)
    arrays = dict(zip(at, arrays))
    shape = broadcast_shapes(*(X.array.shape for X in arrays.values()))
    found = []
    for i, x in enumerate(xs):
        X = arrays.get(i)
        if X is None or (X.array.dtype != fmt and not X.uncertain and not X.array.ndim):
            value = exact_scalar(x if X is None else X.array)
            if fmt.kind in wide_integers and isinstance(value, int) and not storable([value]):
                part = _part_format(fmt)
                X = integers_read_as(scalar_operand([value], "int", (), part), part)
            else:
                X = scalar_operand([value], fmt.kind, (), fmt)
        found.append(broadcast_to(X, shape))
    return found, fmt, out, shape


@ieee
def multiply(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
             overflow: str | None = None, workers: int | None = None) -> Result:
    """Elementwise product with broadcasting (NumPy rules).

    Each output element is the exact product rounded once to ``dtype`` (default: the
    operands' promoted format: the one that holds both, else the narrowest standard format
    that does, as PyTorch promotes); ``dtype`` must be of the inputs' kind; convert across
    kinds with ``asarray(x, d)`` first. As in PyTorch, an operand of shape () takes part
    in the promotion only when both are of shape (). A scalar operand (int, float,
    complex, a ``Fraction`` with a power-of-two denominator, a ``FloatValue`` or
    ``ComplexValue``, or an array of shape () of any format beside one with dimensions)
    is taken by its value and does not change the format, but for one: beside integer
    arrays a floating-point array of shape () gives its own format (TypeError for a float8
    one), and a floating-point scalar float32, as PyTorch gives; a complex one likewise gives its own format, and a
    complex scalar complex64, each integer ``n`` read as ``n + 0i``. The reference is then the integers' own product, and
    the tolerance covers an implementation that converts them to that format first (to a
    16-bit format directly or through float32). An integer scalar beside floating-point operands that no binary
    format of at most 64 bits holds exactly is read the same way: the reference takes its exact value, and the
    tolerance its conversion; beside complex operands it is that value plus 0i, its real part read the same way, as
    PyTorch converts it. ``tolerance()`` budgets the product's
    rounding in the compute format and the final rounding; a complex product's parts are
    two-term sums, budgeted as in ``matmul``. An implementation that rounds a
    scalar operand to a format first is ``multiply_held_scalar``. Integer results wrap on
    overflow unless ``overflow`` says otherwise. A complex product with a non-finite part
    follows IEEE rules in each part, as PyTorch's does: ``(inf + 0j) * (1 + 0j)`` is
    ``inf + nanj``. An exact zero takes the sign IEEE arithmetic gives the product
    (``-0.0 * 1`` is -0), as in PyTorch. ``x`` and ``y`` may also be earlier results, as
    ``Result`` describes.
    """
    x, y = _sources(x, y)

    def backward(grad, **options):
        return _multiply_backward(x, y, grad, **options)

    inputs = _inputs("multiply", x, y, dtype=dtype, rounding=rounding, overflow=overflow, wide_integers=_WIDE)
    return _multiply_result(inputs, rounding, overflow, workers, backward)


def _multiply_result(inputs: tuple, rounding: Rounding, overflow, workers, backward=None, reference: tuple | None = None,
                     op: str = "multiply") -> Result:
    """multiply's result for ``_inputs``' operands; ``reference`` as ``product`` takes it; ``op`` names a proxy's
    result (``convert_float_format``)."""
    (X, Y), fmt, out, shape = inputs
    size = X.array.size
    if fmt.kind == "complex" and "int" in (X.array.dtype.kind, Y.array.dtype.kind):
        C, N = (Y, X) if X.array.dtype.kind == "int" else (X, Y)
        return _complex_by_integer(op, C, N, fmt, out, shape, rounding, overflow, workers, backward)
    inner = product(op, X.take(range(size), shape + (1, 1)), Y.take(range(size), shape + (1, 1)), out, rounding, overflow, fmt,
                    name="output", few_terms=True, elementwise=True, workers=workers, shape=shape, reference=reference)
    return reshaped(inner, shape, backward)


@ieee
def add(x, y, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """Elementwise ``x + alpha * y`` with broadcasting (NumPy rules).

    Each output element is the exact value rounded once to ``dtype`` (default: the operands' promoted format, with
    operands of shape () and a floating-point or complex operand beside an integer array as in ``multiply``);
    ``dtype`` must be of the inputs' kind; convert across kinds with ``asarray(x, d)`` first. An int64 or uint64 array
    takes a floating-point operand only where it is not an earlier result and the coefficients 1 and ``alpha``, with
    the operand's value folded into its own, fit one format of at most 64 bits (TypeError otherwise), and as ``x``
    beside a complex operand of shape () or a complex scalar with a non-integer ``alpha`` only where that operand is
    not an earlier result and ``alpha``'s products with its parts fit one such format (TypeError otherwise). ``alpha``
    is taken exactly as given, like a scalar operand; as in PyTorch, a complex ``alpha`` needs complex operands, and
    integer operands an integer ``alpha`` (TypeError otherwise). An integer scalar that no binary format of at most 64 bits
    holds exactly is read as in ``multiply``, beside floating-point or complex operands; as ``x`` it needs an integer
    ``alpha`` too (TypeError otherwise), where PyTorch takes any, of magnitude at most 2**64 - 1 (OverflowError
    otherwise). ``tolerance()`` budgets
    ``alpha * y`` rounded in the compute format, the sum rounded in it, and the final rounding; with ``alpha`` 1
    or -1 only the sum is rounded, its terms taken exactly, a scalar operand the compute format does not hold
    included (a compute format narrower than the array operands' rounds every term first). An implementation that stores ``alpha * y`` in a narrower format first
    is the chain ``add(x, multiply(y, alpha, dtype=...))``; ``any_of`` covers both when either may run. An
    implementation that rounds a scalar operand and ``alpha`` to a format first is ``add_held_scalar``.
    Integer results wrap on overflow unless ``overflow`` says otherwise. An exact zero takes the sign IEEE
    arithmetic gives ``x + alpha * y``, as in PyTorch: ``-0.0 + -0.0`` is -0, and a cancellation is +0 (-0 when
    rounding toward -inf). In a complex sum, a zero part of ``alpha`` (the imaginary part of 1, say) adds no term,
    by the rule below, where PyTorch multiplies ``alpha * y`` out: ``(-0+1j) + (-0-1j)`` has the real part -0,
    PyTorch's +0. A complex non-finite part reaches only the parts it is added to, as in PyTorch: ``(inf + 1j) +
    (1 + 1j)`` is ``inf + 2j``. A complex ``alpha`` follows the same rule, which is the mathematical answer:
    ``add(1+1j, inf+1j, alpha=1j)`` is ``infj``, where PyTorch, multiplying ``alpha * y`` in complex arithmetic,
    gives ``nan+infj``. ``x`` and ``y`` may also be earlier results.
    """
    x, y = _sources(x, y)

    def backward(grad, **options):
        return _add_backward(x, y, grad, alpha=alpha, **options)

    inputs = _inputs("add", x, y, dtype=dtype, rounding=rounding, overflow=overflow, wide_integers=_WIDE)
    return _add_result((x, y), inputs, exact_scalar(alpha), rounding, overflow, workers, backward)


def _check_alpha(op: str, a, fmt: Format) -> None:
    """Refuses an exact ``alpha`` ``a`` of a kind the operands' promoted format ``fmt`` does not take, as PyTorch does: a
    complex one beside real operands, a floating-point or complex one beside integers."""
    if isinstance(a, ComplexValue) and fmt.kind != "complex":
        raise TypeError(f"{op} takes a complex alpha only with complex operands, got {fmt.name} operands")
    if not isinstance(a, int) and fmt.kind == "int":
        raise TypeError(f"{op} takes an integer alpha with integer operands, got {fmt.name} operands")


def _add_result(sources: tuple, inputs: tuple, a, rounding: Rounding, overflow, workers, backward=None, reference: tuple | None = None,
                op: str = "add") -> Result:
    """add's result for ``_inputs``' operands of ``sources`` (``_sources``) and the exact ``alpha`` ``a``;
    ``reference`` as ``product`` takes it; ``op`` names a proxy's result (``subtract``)."""
    (X, Y), fmt, out, shape = inputs
    _check_alpha(op, a, fmt)
    coefficients = [1 if fmt.kind == "int" else FloatValue("finite", False, 1, 0), a]
    terms = [X, Y]
    B = None  # the coefficients' operand, where a scalar folded into them keeps its read threshold
    # the terms are read as one array: a scalar in a format the array's does not hold widens
    # both to a format holding the two (exactly); an integer scalar that no standard format
    # holds with the array (a negative one with uint64) joins its coefficient instead
    dtypes = [X.array.dtype, Y.array.dtype]
    wide = next((i for i, f in enumerate(dtypes) if f.kind == "int" and isinstance(sources[i], _SCALARS)), None)
    if fmt.kind == "complex" and "int" in (f.kind for f in dtypes):
        # an integer beside complex operands: a wide scalar, or an integer of shape () that promotes with them (promoted)
        k = next(i for i, f in enumerate(dtypes) if f.kind == "int")
        scalar = isinstance(sources[k], _SCALARS)
        if not scalar and sources[k].array.ndim:
            # an integer array beside a complex scalar operand (promoted): its value c, where it is not an earlier result
            other = sources[1 - k]
            given = isinstance(other, _SCALARS)
            c = exact_scalar(other) if given else None if other.uncertain else other.array.value(())
            found = _complex_add_integers(op, terms[k], terms[1 - k], c, None if given else other.held or other.array.dtype, k, a, fmt, out, shape,
                                          rounding, overflow, workers, backward)
            if found is not None:
                return found
            folds, alpha = None if c is None else (), "an alpha other than an integer one integer format holds with them"
        else:
            alpha = "a non-integer alpha"
            value = sources[k] if scalar else exact_scalar(sources[k].array)
            if k == 1 or scalar or _integer_part(a) is not None:
                return _complex_add_by_integer(op, value, terms[1 - k], k, a, None, fmt, out, shape, rounding, overflow, workers, backward)
            # an integer of shape () as x with a non-integer alpha, as beside a floating-point operand: alpha's products
            # with y's parts join the column, exactly, where y is not an earlier result and they fit one format of at
            # most 64 bits
            c = terms[1].array.value(())
            folds = None if terms[1].uncertain else _alpha_products(a, c)
            _, _, has_re, has_im = _alpha_parts(a)
            reads = [c.real] * has_re + [c.imag] * has_im + [c.imag] * has_re + [c.real] * has_im
            if folds is not None and storable([1, *folds[0], *folds[1]]) and all(map(_foldable, folds[0] + folds[1], reads)):
                return _complex_add_by_integer(op, value, terms[1], 0, a, folds, fmt, out, shape, rounding, overflow, workers, backward)
        # else float64 holds integers of up to 53 bits exactly, so x is read as a complex value with y
        integer = dtypes[0]
        if integer.min_value < -(2**53) or integer.max_value > 2**53:
            reason = "an earlier result of shape ()" if folds is None else "a complex value whose products with alpha need more than 64 bits"
            raise TypeError(f"{op} takes {integer.name} integers as x beside {reason} with {alpha} only once they are converted to a "
                            f"floating-point format")
        terms[0] = integers_in(terms[0], float64).complexified(_complex_of(float64))
        dtypes[0] = terms[0].array.dtype
    if fmt.kind == "float" and wide is not None:
        # an integer scalar that no binary format of at most 64 bits holds (_inputs, wide_integers), read as converted
        # to fmt: the integer factors (the scalar and the array's coefficient) are the row, the floating-point ones (the
        # array and the scalar's coefficient) the column, so each product pairs one of each
        from .divide import _negated

        k = 1 - wide
        whole = _whole(op, coefficients[k])
        array, value, coefficient = terms[k], sources[wide], coefficients[wide]
        # where no integer format holds the scalar and the array's coefficient together, a negative one's sign moves to
        # its floating-point factor (the scalar's coefficient, or the array), exactly
        flip_value, flip_whole = _signs_moved(op, value, whole)
        if flip_whole:
            whole, array = -whole, _negated(array)
        if flip_value:
            value, coefficient = -value, _negated_scalar(coefficient)
        factors = [whole, whole]
        factors[wide] = value
        row = integers_read_as(scalar_operand(factors, "int", (1, 2), fmt), fmt)
        floats = [scalar_operand([coefficient], "float", (), fmt), array]
        if k == 0:
            floats.reverse()
        common = joint_format([F.array.dtype for F in floats])
        column = stacked([broadcast_to(F.converted(common), shape) for F in floats], shape + (2, 1))
        inner = product(op, row, column, out, rounding, overflow, fmt, name="output", unrounded_terms=fmt if is_unit(a) else None, few_terms=True,
                        elementwise=True, workers=workers, shape=shape, reference=reference)
        return reshaped(inner, shape, backward)
    if fmt.kind == "float" and {f.kind for f in dtypes} == {"int", "float"}:
        # an integer array promoted beside a floating-point operand: the integers stay the terms, exact, with their
        # conversion to fmt as their radius (integers_read_as)
        k = 0 if dtypes[0].kind == "float" else 1
        source = sources[k]
        value = None if terms[k].uncertain else exact_scalar(source if isinstance(source, _SCALARS) else source.array)
        folded = None if value is None else _times(coefficients[k], value)
        if folded is not None and storable([folded, coefficients[1 - k]]) and _foldable(folded, value):
            # the scalar joins its coefficient, in a format of at most 64 bits with the other coefficient, keeping its read
            # threshold (a flush may read it as zero, R1)
            reads = [None, None]
            reads[k] = value
            held = None if isinstance(source, _SCALARS) else terms[k].held or dtypes[k]
            coefficients[k] = folded
            B = folded_operand(coefficients, reads, held, (2, 1), fmt, fmt)
            terms[k] = integers_read_as(broadcast_to(scalar_operand([1], "int", (), dtypes[1 - k]), shape), fmt)
        else:
            # else float64 holds integers of up to 53 bits exactly, so the two terms are read in one floating-point format
            integer = dtypes[1 - k]
            if integer.min_value < -(2**53) or integer.max_value > 2**53:
                reason = "an earlier result of shape ()" if folded is None else "a scalar whose product with alpha needs more than 64 bits"
                raise TypeError(f"{op} takes {integer.name} integers beside {reason} only once they are converted to a floating-point format")
            terms[1 - k] = integers_in(terms[1 - k], float64)
            common = promoted_format([float64, dtypes[k]])
            terms = [T.converted(common) for T in terms]
    elif fmt.kind == "int" and holding_format(dtypes) is None:
        k = 0 if not holds(fmt, dtypes[0]) else 1
        source = sources[k]
        coefficients[k] *= exact_scalar(source if isinstance(source, _SCALARS) else source.array)
        terms[k] = broadcast_to(scalar_operand([1], "int", (), fmt), shape)
    else:
        common = joint_format(dtypes)
        terms = [T.converted(common) for T in terms]
    if B is None:
        B = scalar_operand(coefficients, fmt.kind, (2, 1), fmt)
    inner = product(op, stacked(terms, shape + (1, 2)), B, out, rounding, overflow, fmt, name="output", unrounded_terms=fmt if is_unit(a) else None,
                    coefficients=True, few_terms=True, elementwise=True, workers=workers, shape=shape, reference=reference)
    return reshaped(inner, shape, backward)


def _integer_part(c) -> int | None:
    """The exact scalar ``c`` as an int where it is an integer (a complex one with a zero imaginary part), else None."""
    if isinstance(c, ComplexValue):
        c = c.real if c.imag.is_zero else None
    return c if isinstance(c, int) else int(c.to_fraction()) if c is not None and c.is_finite and c.to_fraction().denominator == 1 else None


def _whole(op: str, c) -> int:
    """The coefficient ``c`` of the array beside a wide integer scalar ``x`` (``_inputs``) as an int: an integer
    ``alpha`` (TypeError otherwise)."""
    whole = _integer_part(c)
    if whole is None:
        raise TypeError(f"{op} takes an integer scalar that no binary format of at most 64 bits holds as x beside floating-point or complex "
                        f"operands only with an integer alpha")
    return whole


def _foldable(folded: FloatValue, read: FloatValue) -> bool:
    """Whether the exact product ``folded`` of a constant and an input part ``read`` may join a column of constants
    (``folded_operand``): unless it is not finite where a flush may read a finite nonzero ``read`` as zero, which gives
    the constant times zero, NaN, the column's bounds do not hold."""
    return folded.is_finite or read.is_zero or not read.is_finite


def _signs_moved(op: str, value: int, whole: int) -> tuple[bool, bool]:
    """Whether the signs of an integer scalar ``value`` that no binary format of at most 64 bits holds and of the
    integer coefficient ``whole`` of the array beside it (``_whole``) move to their floating-point factors, so that
    one integer format of at most 64 bits holds the two: where int64 does not, each negative one's, so uint64 does
    (OverflowError, naming ``alpha``, where a magnitude passes 2**64 - 1: ``value`` lies in [-2**63, 2**64 - 1])."""
    if -(2**63) <= min(value, whole) and max(value, whole) <= 2**63 - 1:
        return False, False
    if abs(whole) > 2**64 - 1:
        raise OverflowError(f"{op} takes an integer scalar that no binary format of at most 64 bits holds beside floating-point or complex "
                            f"operands only with an alpha of magnitude at most 2**64 - 1, got one of magnitude {abs(whole)}")
    return value < 0, whole < 0


def _alpha_parts(a) -> tuple:
    """The exact ``alpha`` ``a``'s parts as ``FloatValue``s (a real one with +0i) and whether each adds terms: a zero
    part of a nonzero ``alpha`` adds none (``proofs/matmul.md``, The reference output)."""
    ar, ai = (a.real, a.imag) if isinstance(a, ComplexValue) else (_times(a, 1), FloatValue.zero())
    nonzero = not (ar.is_zero and ai.is_zero)
    return ar, ai, not (nonzero and ar.is_zero), not (nonzero and ai.is_zero)


def _alpha_products(a, c: ComplexValue) -> tuple[list, list]:
    """The terms of ``a * c`` for the exact ``alpha`` ``a`` and complex value ``c``, per part, each an exact product:
    ``a_re c_re`` and ``(-a_im) c_im`` in the real part, ``a_re c_im`` and ``a_im c_re`` in the imaginary one, each
    present unless that part of a nonzero ``a`` is zero."""
    ar, ai, has_re, has_im = _alpha_parts(a)
    return ([_times(ar, c.real)] * has_re + [_times(_negated_scalar(ai), c.imag)] * has_im,
            [_times(ar, c.imag)] * has_re + [_times(ai, c.real)] * has_im)


def _as_complex(op: str, inner: Result, out: Format, shape: tuple, name: str, backward=None) -> Result:
    """``inner``, a real result whose outputs are a complex result's parts in turn, as that result, of ``shape``."""

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {name: inner._bounds_of(compute, ulps, flush, standard, workers).paired(out, shape)}

    def normal(compute, flush, workers=None):
        return {name: as_parts_layout(inner.normal(compute, flush_to_zero=flush, workers=workers), out, shape)}

    return Result(op, inner.guarantee, {name: as_parts_layout(inner._single(), out, shape)}, {name: inner.exact.paired(shape)}, tolerance, backward,
                  normal)


def _complex_by_integer(op: str, C: Operand, N: Operand, fmt: Format, out: Format, shape: tuple, rounding: Rounding, overflow, workers,
                        backward) -> Result:
    """multiply's result for the complex operand ``C`` and the integer operand ``N`` (both of ``shape``): an integer
    scalar that no binary format of at most 64 bits holds, an integer of shape () beside complex ones of shape (), or
    an integer array beside a complex scalar (``promoted``), each integer ``n`` as ``n + 0i``: each output part a real
    product of two terms, those the complex product's part has (``proofs/multiply.md``, Wide integer scalars beside
    complex operands), ``c_re n + (-c_im) 0`` and ``c_re 0 + c_im n``, the integers read as converted to the parts'
    format (``integers_read_as``), that of the promoted format ``fmt``."""
    from .divide import _negated

    component, size = fmt.component, C.array.size
    parts = C.as_real()
    terms = concatenated(parts, _negated(parts))
    rows = [p for i in range(size) for p in (2 * i, 2 * size + 2 * i + 1, 2 * i, 2 * i + 1)]
    # per element n, 0, 0, n: N's integers, then a zero of their format
    integers = concatenated(Operand(N.array.reshape((size,))), Operand(Array.zeros(N.array.dtype, (1,))))
    column = integers_read_as(integers.take([p for i in range(size) for p in (i, size, size, i)], shape + (2, 2, 1)), component)
    inner = product(op, terms.take(rows, shape + (2, 1, 2)), column, out.component, rounding, overflow, component, name="output", few_terms=True,
                    elementwise=True, workers=workers)
    return _as_complex(op, inner, out, shape, "output", backward)


def _complex_gradient_by_integer(G: Operand, value: int, target: Array, base: Format, dtype, rounding: Rounding, overflow, workers) -> Result:
    """multiply's gradient for the complex operand ``target`` beside an integer scalar ``value`` that no binary format of
    at most 64 bits holds: ``grad * conj(value + 0i)``, element by element (the output has the target's shape, so each
    element has one copy), each part a real product of two terms, those the complex product's part has:
    ``g_re value + g_im 0`` and ``(-g_re) 0 + g_im value``."""
    from .divide import _negated

    out = output_format(dtype, target.dtype)
    component, size = _part_format(base), G.array.size
    parts = G.as_real()
    terms = concatenated(parts, _negated(parts))
    rows = [p for i in range(size) for p in (2 * i, 2 * i + 1, 2 * size + 2 * i, 2 * i + 1)]
    column = integers_read_as(scalar_operand([value, 0, 0, value], "int", (2, 2, 1), component), component)
    inner = product("multiply.backward", terms.take(rows, target.shape + (2, 1, 2)), column, out.component, rounding, overflow, component, name="g",
                    few_terms=True, elementwise=True, workers=workers)
    return _as_complex("multiply.backward", inner, out, target.shape, "g")


def _exact_sum(values: list, rounding: Rounding) -> FloatValue:
    """The exact sum of ``values`` (``FloatValue``s) by IEEE 754's rules: an exact zero sum of nonzero values is +0 (-0
    when rounding toward -inf), and one of zeros -0 where they all are (any is, rounding toward -inf)."""
    if any(v.is_nan for v in values) or len({v.negative for v in values if v.is_infinite}) > 1:
        return FloatValue.nan()
    infinite = next((v for v in values if v.is_infinite), None)
    if infinite is not None:
        return infinite
    total = sum((v.to_fraction() for v in values), Fraction(0))
    if total:
        return _float_value(total)
    toward_negative = rounding == Rounding.TOWARD_NEGATIVE
    if any(not v.is_zero for v in values):
        return FloatValue.zero(toward_negative)
    signs = [v.negative for v in values]
    return FloatValue.zero(any(signs) if toward_negative else all(signs))


def _complex_add_by_integer(op: str, value: int, C: Operand, wide: int, a, folds: tuple | None, fmt: Format, out: Format, shape: tuple,
                            rounding: Rounding, overflow, workers, backward) -> Result:
    """add's result for the complex operand ``C`` (of ``shape``) and an integer scalar ``value`` that no binary format
    of at most 64 bits holds, or an integer of shape () beside complex ones of shape () (``promoted``), as
    ``value + 0i`` (``x`` for ``wide`` 0, else ``y``), with the exact ``alpha`` ``a``: each output part a real product
    of integers (the row) and floating-point values (the column), with the terms the complex sum's part has by the
    coefficient rule (``proofs/add.md``, add is one matmul call). As ``x``, ``value`` is
    ``value * 1`` in the real part and ``value`` times a zero of its sign (+0) in the imaginary part, and an integer
    ``alpha`` is the row's. Else ``folds`` (an integer of shape () as ``x``, ``_add_result``) holds the part's terms of
    ``alpha * y`` (``_alpha_products``), each the column's beside 1 in the row. As ``y``, the part's terms of
    ``alpha * y`` are one term ``value * t``: their exact sum is ``value`` times ``alpha``'s part or an exact zero,
    infinity, or NaN, which ``t`` gives."""
    from .divide import _negated

    component, size = fmt.component, C.array.size
    if folds is not None:
        # per part: value times 1 or a zero of its sign, then 1 times each of alpha's products with y's part
        n = len(folds[0])
        constants = [FloatValue("finite", False, 1, 0), *folds[0], FloatValue.zero(value < 0), *folds[1]]
        # each product keeps the read threshold of y's part in it (a flush may read that part as zero, R1)
        c, (_, _, has_re, has_im) = C.array.value(()), _alpha_parts(a)
        reads = [None, *[c.real] * has_re, *[c.imag] * has_im, None, *[c.imag] * has_re, *[c.real] * has_im]
        A = integers_read_as(scalar_operand([value] + [1] * n, "int", (1, 1 + n), component), component)
        column = folded_operand(constants, reads, C.held or C.array.dtype, shape + (2, 1 + n, 1), component, component)
        inner = product(op, A, column, out.component, rounding, overflow, component,
                        name="output", few_terms=True, elementwise=True, workers=workers)
        return _as_complex(op, inner, out, shape, "output", backward)
    if wide == 0:
        whole = _whole(op, a)
        # where no integer format holds value and alpha together, a negative one's sign moves to its floating-point
        # factor (value's constants, or the array), exactly: -value times -1 in the real part, and times +0 in the
        # imaginary one, still x_im 1 = +0
        flip_value, flip_whole = _signs_moved(op, value, whole)
        if flip_whole:
            whole, C = -whole, _negated(C)
        one = FloatValue("finite", flip_value, 1, 0)
        if flip_value:
            value = -value
        row = [value, whole] if whole else [value, 0, 0]
        constants = [one, FloatValue.zero(value < 0)]
    else:
        ar, ai, has_re, has_im = _alpha_parts(a)
        sums = [_exact_sum([_times(value, ar)] * has_re + [_times(FloatValue.zero(), _negated_scalar(ai))] * has_im, rounding),
                _exact_sum([_times(value, ai)] * has_im + [_times(FloatValue.zero(), ar)] * has_re, rounding)]
        constants = []
        for t in sums:
            negative = t.negative != (value < 0)
            constants.append(t if t.is_nan else FloatValue.infinity(negative) if t.is_infinite else FloatValue.zero(negative) if t.is_zero
                             else _float_value(t.to_fraction() / value))
        row = [1, value]
    held = scalar_operand(constants, "float", (2,), component)
    common = joint_format([held.array.dtype, component])
    parts = C.as_real().converted(common)
    flat = concatenated(held.converted(common), concatenated(parts, _negated(parts)))
    k = len(row)

    def column(i: int) -> list:
        # element i's values per part, as positions in flat: the constants, then the parts, then the parts negated
        re, im = 2 + 2 * i, 2 + 2 * i + 1
        if wide:
            return [re, 0, im, 1]
        if k == 2:
            return [0, re, 1, im]
        # a zero alpha: its zero parts add terms too
        return [0, re, 2 * size + im, 1, re, im]

    positions = [p for i in range(size) for p in column(i)]
    A = integers_read_as(scalar_operand(row, "int", (1, k), component), component)
    inner = product(op, A, flat.take(positions, shape + (2, k, 1)), out.component, rounding, overflow, component, name="output",
                    unrounded_terms=component if is_unit(a) else None, few_terms=True, elementwise=True, workers=workers)
    return _as_complex(op, inner, out, shape, "output", backward)


_INTEGER_FORMATS = [FORMATS[name] for name in ("int8", "uint8", "int16", "int32", "int64", "uint64")]


def _complex_add_integers(op: str, N: Operand, C: Operand, c, held, k: int, a, fmt: Format, out: Format, shape: tuple, rounding: Rounding,
                          overflow, workers, backward) -> Result | None:
    """add's result for an integer array ``N`` beside a complex scalar operand ``C`` (both of ``shape``, ``promoted``:
    each integer ``n`` read as converted to the parts' format, as ``n + 0i``), ``N`` as ``x`` for ``k`` 0, else ``y``,
    with the exact ``alpha`` ``a``: each output part a real product of integers (the row) and floating-point values
    (the column) whose terms are the complex sum's part's by the coefficient rule (``proofs/add.md``, add is one
    matmul call). As ``y``: ``c_p 1``, then ``n a_re`` and ``0 (-a_im)`` in the real part, ``0 a_re`` and ``n a_im``
    in the imaginary one, each present unless that part of a nonzero ``a`` is zero. As ``x``: ``n 1`` in the real part
    and ``0 1`` (``x_im 1``, +0) in the imaginary one, then ``a y``'s terms: an alpha part that is an integer one
    integer format holds with ``N``'s values is the row's, beside the part of ``C`` (negated where the alpha part is
    negative, -0 included); else the term, the exact product of the alpha part and the part of ``C``'s value ``c``,
    joins the column beside 1 in the row, keeping that part's read threshold (``held``: ``C``'s format, None for a
    Python scalar; ``folded_operand``). None where such a term is needed and ``c`` is None (an earlier result) or the
    folded terms fit no format of at most 64 bits."""
    from .divide import _negated

    component, size = fmt.component, N.array.size
    ar, ai, has_re, has_im = _alpha_parts(a)
    one = FloatValue("finite", False, 1, 0)
    integer = N.array.dtype
    # per part, each term: (integer factor, floating-point factor): "n" or an int; ("c", part, negated) or a FloatValue,
    # with the part of c it folds where it does
    if k == 1:
        found = [[(1, ("c", 0, False), None)] + [("n", ar, None)] * has_re + [(0, _negated_scalar(ai), None)] * has_im,
                 [(1, ("c", 1, False), None)] + [(0, ar, None)] * has_re + [("n", ai, None)] * has_im]
    else:
        def term(coefficient, part):
            whole = _integer_part(coefficient)
            if whole is not None and any(f.min_value <= integer.min_value and max(integer.max_value, abs(whole)) <= f.max_value
                                         for f in _INTEGER_FORMATS):
                return abs(whole), ("c", part, coefficient.negative), None
            if c is None:
                return None
            read = c.real if part == 0 else c.imag
            folded = _times(coefficient, read)
            return (1, folded, read) if _foldable(folded, read) else None

        found = [[("n", one, None)] + [term(ar, 0)] * has_re + [term(_negated_scalar(ai), 1)] * has_im,
                 [(0, one, None)] + [term(ar, 1)] * has_re + [term(ai, 0)] * has_im]
        if any(t is None for part in found for t in part) or not storable([t[1] for part in found for t in part if isinstance(t[1], FloatValue)]):
            return None
    terms = [t for part in found for t in part]
    count = len(found[0])
    # the row: N's integers, then the constant ones, in one integer format holding them all
    ints = [t[0] for t in terms if t[0] != "n"]
    row_format = next(f for f in [integer] + _INTEGER_FORMATS if f.min_value <= min(integer.min_value, *ints) and
                      max(integer.max_value, *ints) <= f.max_value)
    integers = concatenated(Operand(asarray(N.array, row_format).reshape((size,))), Operand(Array.from_values(row_format, (len(ints),), ints)))
    # the column: the constant floating-point values, then C's parts, then C's parts negated
    floats = [t for t in terms if isinstance(t[1], FloatValue)]
    constants = folded_operand([t[1] for t in floats], [t[2] for t in floats], held, (len(floats),), component, component)
    common = joint_format([constants.array.dtype, _part_format(C.array.dtype)])
    parts = C.as_real().converted(common)
    flat = concatenated(constants.converted(common), concatenated(parts, _negated(parts)))
    # each term's position in element i as (step, start): step i plus start
    row_at, column_at, j, f = [], [], 0, 0
    for t in terms:
        row_at.append((1, 0) if t[0] == "n" else (0, size + j))
        j += t[0] != "n"
        if isinstance(t[1], FloatValue):
            column_at.append((0, f))
            f += 1
        else:
            _, part, negated = t[1]
            column_at.append((2, len(floats) + 2 * size * negated + part))
    rows = [step * i + start for i in range(size) for step, start in row_at]
    columns = [step * i + start for i in range(size) for step, start in column_at]
    A = integers_read_as(integers.take(rows, shape + (2, 1, count)), component)
    inner = product(op, A, flat.take(columns, shape + (2, count, 1)), out.component, rounding, overflow, component, name="output",
                    unrounded_terms=component if is_unit(a) else None, few_terms=True, elementwise=True, workers=workers)
    return _as_complex(op, inner, out, shape, "output", backward)


@ieee
def _multiply_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                       workers: int | None = None) -> Result:
    """Gradients of ``multiply(x, y)`` for the output gradient ``grad``.

    ``grad_x = grad * conj(y)`` and ``grad_y = grad * conj(x)``, each summed over the
    copies that broadcasting made of its operand, in that operand's shape and dtype. Each
    is one product (the copies are folded into its sum), so every element is one exact
    sum rounded once. A scalar operand gets no gradient. Where an operand is broadcast,
    PyTorch rounds each product to the dtype before summing the copies, an extra rounding
    the default tolerance does not budget. An element with one copy, of an operand with
    the output's number of dimensions, is a single product, so an exact zero takes that
    product's IEEE sign, as in PyTorch. Any other element is a sum, as in PyTorch, which
    also sums the dimensions broadcasting adds in front: its exact zero is +0 (-0 when
    rounding toward -inf). ``grad`` must have the output's shape.
    """
    x, y = _sources(x, y)
    (X, Y), fmt, _, shape = _inputs("multiply", x, y, dtype=dtype, rounding=rounding, overflow=overflow, wide_integers=_WIDE)
    G = grad_operand("multiply", grad, shape, fmt, operands=_array_sources(x, y))
    base = promoted_format([G.array.dtype, fmt])
    gradients = {}
    for name, original, other in (("grad_x", x, Y), ("grad_y", y, X)):
        if _no_gradient(original):
            continue
        target = operand(original).array
        if fmt.kind == "complex" and other.array.dtype.kind == "int":
            # beside an integer scalar no binary format of at most 64 bits holds
            gradients[name] = _complex_gradient_by_integer(G, y if name == "grad_x" else x, target, base, dtype, rounding, overflow, workers)
            continue

        def column(gather, width, other=other, target=target):
            return other.take(gather, target.shape + (width, 1), conjugate=True)

        gradients[name] = gradient("multiply.backward", G, column, target, shape, base, dtype, rounding, overflow, workers)
    return combined("multiply.backward", gradients)


@ieee
def _add_backward(x, y, grad, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """Gradients of ``add(x, y, alpha=alpha)`` for the output gradient ``grad``.

    ``grad_x = grad`` and ``grad_y = conj(alpha) * grad``, each summed over the copies that
    broadcasting made of its operand, in that operand's shape and dtype; each is one
    product, so every element is one exact sum rounded once. An element with one copy, of
    an operand with the output's number of dimensions, is a single product, so an exact zero
    takes that product's IEEE sign. Any other element is a sum, as in PyTorch, which also
    sums the dimensions broadcasting adds in front: its exact zero is +0 (-0 when rounding
    toward -inf). A zero part of a complex ``conj(alpha)`` adds no term, as in ``add``,
    where PyTorch multiplies ``grad`` by ``conj(alpha)`` in complex arithmetic unless
    ``alpha`` is 1: with ``alpha=2``, a gradient ``1-0j`` gives ``grad_y`` ``2-0j``, PyTorch's
    ``2+0j``. A scalar operand gets no gradient. ``grad`` must have the output's shape.
    """
    return _add_gradients("add", x, y, grad, exact_scalar(alpha), dtype, rounding, overflow, workers)


def _add_gradients(op: str, x, y, grad, a, dtype, rounding, overflow, workers) -> Result:
    """The gradients of ``x + a * y`` for the exact ``a``, as ``op``'s backward (add's, or a proxy's)."""
    x, y = _sources(x, y)
    (X, Y), fmt, _, shape = _inputs(op, x, y, dtype=dtype, rounding=rounding, overflow=overflow, wide_integers=_WIDE)
    _check_alpha(op, a, fmt)
    G = grad_operand(op, grad, shape, fmt, operands=_array_sources(x, y))
    gradients = {}
    for name, original, c in (("grad_x", x, FloatValue("finite", False, 1, 0)), ("grad_y", y, conjugate_scalar(a))):
        if _no_gradient(original):
            continue

        def column(gather, width, c=c):
            return repeated_operand(c, G.array.dtype.kind, width, G.array.dtype)

        gradients[name] = gradient(f"{op}.backward", G, column, operand(original).array, shape, G.array.dtype, dtype, rounding, overflow, workers,
                                    exact_terms=is_unit(c), coefficients=True)
    return combined(f"{op}.backward", gradients)


def _negated_scalar(a, floating: bool = True):
    """``-a`` for an exact scalar (``exact_scalar``). Among ``floating`` operands the negation of an
    integer 0 is -0, as IEEE 754 negates a zero; among integers it is 0."""
    if isinstance(a, int):
        return FloatValue("finite", True, 0, 0) if floating and a == 0 else -a
    if isinstance(a, ComplexValue):
        return ComplexValue(_negated_scalar(a.real), _negated_scalar(a.imag))
    return FloatValue(a.kind, not a.negative, a.significand, a.exponent)


register(
    OpSpec(
        "subtract",
        boundaries={"difference": Uses("add", "x - alpha * y: add with alpha negated")},
        guarantee="correctly_rounded",
        limitations=_LIMITATIONS,
    )
)
register(
    OpSpec(
        "subtract.backward",
        boundaries={
            "grad_x": Uses("add", "grad, summed over x's broadcast copies"),
            "grad_y": Uses("add", "-grad * conj(alpha), summed over y's broadcast copies"),
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT,),
    )
)


@ieee
def subtract(x, y, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
             workers: int | None = None) -> Result:
    """Elementwise ``x - alpha * y`` with broadcasting (NumPy rules).

    It is ``add(x, y, alpha=-alpha)`` under its own name (a proxy): each output element is the
    exact value rounded once, and the tolerance, the normal answer, the zero signs, the
    integer overflow, and the results-as-inputs rules are ``add``'s. With ``alpha`` 1 only
    the difference is rounded. PyTorch's ``rsub`` is this call with the operands swapped.
    """
    x, y = _sources(x, y)

    def backward(grad, **options):
        return _subtract_backward(x, y, grad, alpha=alpha, **options)

    inputs = _inputs("subtract", x, y, dtype=dtype, rounding=rounding, overflow=overflow, wide_integers=_WIDE)
    a = _negated_scalar(exact_scalar(alpha), inputs[1].kind != "int")
    return _add_result((x, y), inputs, a, rounding, overflow, workers, backward, op="subtract")


@ieee
def _subtract_backward(x, y, grad, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                       overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``subtract(x, y, alpha=alpha)`` for the output gradient ``grad``.

    ``grad_x = grad`` and ``grad_y = -conj(alpha) * grad``, each summed over the copies that
    broadcasting made of its operand, in that operand's shape and dtype: ``add``'s backward
    with ``alpha`` negated. A scalar operand gets no gradient. ``grad`` must have the output's
    shape.
    """
    floating = any(not isinstance(s, _SCALARS) and operand(s).array.dtype.kind != "int" for s in (x, y))
    return _add_gradients("subtract", x, y, grad, _negated_scalar(exact_scalar(alpha), floating), dtype, rounding, overflow, workers)


subtract.backward = _subtract_backward


multiply.backward = _multiply_backward
add.backward = _add_backward


class _HeldScalar(Algorithm):
    """An implementation of an elementwise operation that first rounds each scalar operand (and ``add``'s
    ``alpha``) to nearest even to a format, ``held``, or to each of a sequence of formats in turn
    (``MultiplyHeldScalar``, ``AddHeldScalar``)."""

    _what: str  # the values it rounds, for the description

    def __init__(self, held: Format | str | Sequence[Format | str]) -> None:
        self.held, self._steps = held_steps(self.name, held, ("operand", "compute"))
        self.description = f"{self._what} rounded to nearest even to {held_targets(self._steps)}, then {self.op}"

    def _held(self, x, y, alpha, dtype, rounding: Rounding, overflow, compute, workers: int | None = None) -> Result:
        """The operation's result on these inputs (``alpha`` None for ``multiply``): its ``rounded`` and ``exact``,
        with the bounds and the normal answer of its model at the held scalars, the bounds measured from that
        ``rounded`` (``proofs/multiply.md``, Held scalars). A scalar operand is one the operation takes by its value:
        a scalar, or an operand of shape () beside one with dimensions."""
        x, y = _sources(x, y)
        inputs = _inputs(self.op, x, y, dtype=dtype, rounding=rounding, overflow=overflow)
        fmt = inputs[1]
        if fmt.kind not in ("float", "complex"):
            raise TypeError(f"{self.name} supports floating-point and complex formats, not {fmt.name}")
        held = [held_format(self.name, step, fmt, compute) for step in self._steps]
        check_held_sources(self.name, self.op, (x, y), held)
        a = None if alpha is None else exact_scalar(alpha)
        given = self._result((x, y), inputs, a, rounding, overflow, workers)
        parts, (operands, _, _, shape) = [_part_format(f) for f in held], inputs
        sources, found = held_operands((x, y), operands, shape, fmt, parts)
        a = None if a is None else _held_value(a, parts)
        return self._result(sources, (found,) + inputs[1:], a, rounding, overflow, workers, reference=(given.rounded, given.exact))

    def _result(self, sources: tuple, inputs: tuple, a, rounding: Rounding, overflow, workers, reference: tuple | None = None) -> Result:
        raise NotImplementedError


def _check(standard: str, ulps) -> None:
    """A query's ``standard`` and ``ulps``, checked before any work."""
    check_standard(standard)
    check_ulps(ulps)


def held_steps(name: str, held, allowed: tuple) -> tuple:
    """``held`` as given (one step or a sequence) and its list of steps, each one of ``allowed`` ("operand", "compute")
    or a floating-point or complex format."""
    sequence = isinstance(held, (list, tuple))
    steps = []
    for h in (held if sequence else [held]):
        if isinstance(h, str) and h in allowed:
            steps.append(h)
            continue
        if isinstance(h, str) and h in ("operand", "compute"):
            raise ValueError(f"{name} holds scalars in {' or '.join(repr(a) for a in allowed)} or a format, got {h!r}")
        found = get_format(h)
        if found.kind not in ("float", "complex"):
            raise TypeError(f"{name} holds scalars in a floating-point or complex format, got {found.name}")
        steps.append(found)
    if not steps:
        raise ValueError(f"{name} holds scalars in at least one format, got an empty sequence")
    return (tuple(steps) if sequence else steps[0]), steps


def held_targets(steps: list) -> str:
    """The formats of ``steps`` in words, for a description."""
    return ", then to ".join("the operands' format" if h == "operand" else "the compute format" if h == "compute" else h.name for h in steps)


def held_format(name: str, step, fmt: Format, compute) -> Format:
    """The format ``step`` holds a scalar in, of the inputs' kind, for array operands of the promoted format ``fmt``:
    a complex one for complex inputs, whose parts are held in its component."""
    found = fmt if step == "operand" else compute_format(compute, fmt) if step == "compute" else step
    if fmt.kind == "float":
        if found.kind != "float":
            raise TypeError(f"{name} holds a real scalar in a floating-point format, got {found.name}")
        return found
    if found.kind == "complex":
        return found
    return _complex_of(found)


def _complex_of(component: FloatFormat) -> ComplexFormat:
    """The complex format whose parts are in ``component``: a standard one, else one made for it."""
    found = next((f for f in FORMATS.values() if f.kind == "complex" and f.component == component), None)
    return found or ComplexFormat(f"complex_{component.name}", component)


def _scalar_places(sources: tuple) -> list:
    """Which operands are scalar operands: a scalar, or an array of shape () beside one with dimensions."""
    dims = any(not isinstance(s, _SCALARS) and s.array.ndim for s in sources)
    return [isinstance(s, _SCALARS) or (dims and not s.array.ndim) for s in sources]


def check_held_sources(name: str, op: str, sources: tuple, held: list) -> None:
    """Raise ValueError for an earlier result of shape () as a scalar operand: it has no one value to hold."""
    if any(scalar and not isinstance(s, _SCALARS) and s.uncertain for s, scalar in zip(sources, _scalar_places(sources))):
        chain = "s"
        for f in held:
            chain = f"multiply({chain}, 1, dtype={f.name})"
        raise ValueError(f"{name} rounds a scalar operand to {', then '.join(f.name for f in held)}, but an earlier result of shape () may "
                         f"be stored anywhere its bounds allow; hold it with the chain {chain} and pass that to {op}")


def held_operands(sources: tuple, operands: list, shape: tuple, fmt: Format, parts: list) -> tuple:
    """The sources (``_sources``'s) with each scalar operand's value held in ``parts`` in turn (``_held_value``), and
    their operands with each scalar operand's copies replaced by the held value's. Each held value is computed once,
    by the C codec; the per-element work stays in the operation's kernels."""
    found_sources, found = [], []
    for s, scalar, X in zip(sources, _scalar_places(sources), operands):
        if scalar:
            # an array of shape () was held in its own format: with a flush its conversion may give a zero
            own = None if isinstance(s, _SCALARS) else s.array.dtype
            s = _held_value(exact_scalar(s if isinstance(s, _SCALARS) else s.array), parts)
            X = Operand(repeated_operand(s, fmt.kind, X.array.size, fmt).array.reshape(shape))
            if own is not None:
                X = X.read_from(own)
        found_sources.append(s)
        found.append(X)
    return tuple(found_sources), found


def _held_value(v, parts: list[FloatFormat]):
    """The exact scalar ``v`` (``exact_scalar``'s) rounded to nearest even to each format of ``parts`` in turn, each part
    of a complex value; a value past a format's range gives an infinity (NaN in a format without one), as a cast
    does."""

    def held(p):
        for part in parts:
            p = part.decode(part.encode(p, overflow="ieee" if part.has_infinity else "nan"))
        return p

    return ComplexValue(held(v.real), held(v.imag)) if isinstance(v, ComplexValue) else held(v)


def held_place(name: str, x, y) -> tuple:
    """Which operand of a pair a held method rounds, and the format of the other: exactly one is a scalar operand, a
    Python real non-integer scalar (a float, ``Fraction`` or ``FloatValue``) or a real floating-point array of shape ()
    beside an array with dimensions, and the other is a real floating-point array with dimensions (TypeError otherwise).
    A bool or an integer is taken by its value. An earlier result of shape () may be stored anywhere its bounds allow,
    so it has no one value to round: ValueError."""
    found = [v if isinstance(v, _SCALARS) else operand(v) for v in (x, y)]
    dims = [not isinstance(v, _SCALARS) and v.array.ndim > 0 for v in found]

    def scalar(v, beside: bool) -> bool:
        if isinstance(v, _SCALARS):
            return isinstance(v, (float, Fraction, FloatValue))
        return beside and not v.array.ndim and v.array.dtype.kind == "float"

    places = [scalar(found[0], dims[1]), scalar(found[1], dims[0])]
    if places.count(True) != 1 or not dims[1 - places.index(True)] or found[1 - places.index(True)].array.dtype.kind != "float":
        kinds = ", ".join(type(v).__name__ if isinstance(v, _SCALARS) else f"{v.array.dtype.name} of shape {v.array.shape}" for v in found)
        raise TypeError(f"{name} rounds one scalar operand, a Python float or a floating-point array of shape (), beside a floating-point "
                        f"array with dimensions; got {kinds}")
    k = places.index(True)
    if not isinstance(found[k], _SCALARS) and found[k].uncertain:
        raise ValueError(f"{name} rounds a scalar operand, but an earlier result of shape () may be stored anywhere its bounds allow; hold it "
                         "with the chain multiply(s, 1, dtype=...) and pass that")
    return k, found[1 - k].array.dtype


def held_pair(name: str, steps: list, x, y, compute) -> tuple:
    """The pair ``x, y`` with its scalar operand (``held_place``) rounded to nearest even to each format of ``steps`` in
    turn (``held_format``, the compute format ``compute``), as an implementation reads it: a Python scalar as that
    ``FloatValue``, an array of shape () in its own format, which must hold the held value (ValueError otherwise:
    float16 65504 read in bfloat16 is 65536)."""
    k, base = held_place(name, x, y)
    parts = [_part_format(held_format(name, step, base, compute)) for step in steps]
    v = (x, y)[k]
    if isinstance(v, _SCALARS):
        found = _held_value(exact_scalar(v), parts)
    else:
        own = operand(v).array.dtype
        found = _held_value(exact_scalar(operand(v).array), parts)
        if own.decode(own.encode(found, overflow="ieee" if own.has_infinity else "nan")) != found:
            raise ValueError(f"{name} reads the {own.name} scalar operand as {float(found.to_fraction()) if found.kind == 'finite' else found.kind}, "
                             f"which {own.name} does not hold")
        found = Array.from_values(own, (), [found])
    return (found, y) if k == 0 else (x, found)


class HeldPairAlgorithm(BinaryAlgorithm):
    """An implementation of an elementwise operation of two operands that first rounds its scalar operand to nearest
    even to a format, ``held``, or to each of a sequence of formats in turn, then computes the operation's model, or a
    named method's (``method``), on the held value, forward and backward (``proofs/foundations.md``, A scalar
    parameter, held pairs). The scalar operand is a Python float, or a real floating-point array of shape () beside a
    floating-point array with dimensions (``held_place``); an array keeps its own format, which must hold the held
    value. ``held`` is ``"operand"`` (the array's format), ``"compute"`` (the compute format, the queries' ``compute``),
    a floating-point format, or a sequence of these. The bounds are measured from the operation's reference with the
    scalar as given, so the tolerance holds the scalar's rounding; ``normal()`` is the normal answer at the held value.
    The gradient of an array of shape () is its gradient at the held value, summed over its copies as the operation
    sums them. Queries take the operands as the operation does, and the backward's ``grad`` after them. No ``run()``.

    The factories, whose docstrings name what each operation's held method covers:

    - ``divide_held_scalar(held)``;
    - ``squared_difference_held_scalar(held)``;
    - ``hypot_algorithm(held=...)``;
    - ``atan2_algorithm(held=...)``;
    - ``xlogy_algorithm(held=...)``;
    - ``xlog1py_algorithm(held=...)``;
    - ``logaddexp_algorithm(held=...)``;
    - ``logaddexp2_algorithm(held=...)``;
    - ``fmod_algorithm(formula=True, held=...)``;
    - ``remainder_algorithm(formula=True, held=...)``."""

    def __init__(self, op: str, name: str, held, forward, backward, method=None) -> None:
        self.op = op
        self.name = name
        self.held, self._steps = held_steps(name, held, ("operand", "compute"))
        self.method = method
        self._run_forward, self._run_backward = forward, backward
        model = method.description if method is not None else f"{op}'s model"
        self.description = f"{op} with its scalar operand rounded to nearest even to {held_targets(self._steps)}, then {model}"

    def _forward(self, pair, dtype, rounding, overflow, workers) -> Result:
        from .remainder import _per_compute

        x, y = pair
        _, base = held_place(self.name, x, y)
        options = dict(dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)

        def form(C: Format) -> Result:
            held = held_pair(self.name, self._steps, x, y, C)
            if self.method is not None:
                return self.method._forward(held, dtype, rounding, overflow, workers)
            return self._run_forward(*held, **options)

        return _per_compute(self._run_forward(x, y, **options), base, form)

    def _backward(self, pair, grad, dtype, rounding, overflow, workers) -> Result:
        from .remainder import _per_compute

        x, y = pair
        _, base = held_place(self.name, x, y)
        options = dict(dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)
        found = self._run_backward(x, y, grad, **options)
        built = {}

        def at(C: Format) -> Result:
            if C not in built:
                held = held_pair(self.name, self._steps, x, y, C)
                built[C] = (self.method._backward(held, grad, dtype, rounding, overflow, workers) if self.method is not None
                            else self._run_backward(*held, grad, **options))
            return built[C]

        return combined(f"{self.op}.backward", {name: _per_compute(found[name], base, lambda C, name=name: at(C)[name]) for name in found._rounded})


class MultiplyHeldScalar(_HeldScalar):
    """``multiply`` with each scalar operand first rounded to nearest even to ``held`` (``proofs/multiply.md``, Held
    scalars). A scalar operand is one ``multiply`` takes by its value: a Python scalar, ``FloatValue`` or
    ``ComplexValue``, or an array of shape () beside an operand with dimensions; a complex one is rounded part by part,
    and a value past ``held``'s range gives an infinity (NaN in a format without one), as a cast does. Then
    ``multiply``'s model runs on the held value. ``held`` is ``"operand"`` (the array operands' promoted format),
    ``"compute"`` (the compute format, the queries' ``compute``) or a format: for complex inputs a complex format, or
    the format of the parts. It may also be a sequence (list or tuple) of these, the scalar then rounded to each in
    turn, as an implementation that converts it through another format first does: ``("float32", "operand")``. The
    bounds are measured from ``multiply``'s reference, with the scalar as given, so the tolerance holds the scalar's
    rounding; ``normal()`` is the normal answer at the held value. Real and complex floating-point inputs; an earlier
    result of shape () as the scalar raises ValueError (the chain ``multiply(s, 1, dtype=...)`` holds it, and
    ``multiply`` takes that). No backward and no ``run()``.

    PyTorch's CPU ``mul`` rounds a scalar operand first, in a format that depends on the scalar's position:

    - float16 and bfloat16 with the scalar as mul's second argument (``x * s``, ``s * x`` with a Python scalar ``s``,
      ``torch.mul(x, s)``): ``"compute"`` (float32, which it computes in).
    - float16 and bfloat16 with the scalar first (``torch.mul(s, x)``, ``s0d * x`` with a tensor ``s0d`` of shape ()):
      the dtype, ``"operand"`` for float16 and ``("float32", "operand")`` for bfloat16, which PyTorch converts a
      float64 value to through float32.
    - float32 and complex64 in either position: ``"operand"``.
    - complex32 in either position: ``("complex64", "operand")``, as PyTorch converts a complex128 or float64 value to
      complex32 through complex64.

    ``"operand"`` for float16 holds where PyTorch converts a float64 value to float16 in one rounding, as on macOS; on
    Linux (aarch64 included) and x86_64 the scalar first reaches float16 through float32: ``("float32", "operand")``."""

    op = "multiply"
    name = "multiply_held_scalar"
    _what = "each scalar operand"

    def _result(self, sources: tuple, inputs: tuple, a, rounding: Rounding, overflow, workers, reference: tuple | None = None) -> Result:
        return _multiply_result(inputs, rounding, overflow, workers, reference=reference)

    @ieee
    def tolerance(self, x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                  workers: int | None = None) -> Array:
        """Worst-case ``|output - multiply(x, y).rounded|`` per element over this algorithm's finite outputs, as
        ``Result.tolerance`` describes; the arguments are ``multiply``'s (``overflow`` the implementation's overflow
        mode) and ``Result.tolerance``'s."""
        _check(standard, ulps)
        return self._held(x, y, None, dtype, rounding, overflow, compute, workers).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                            standard=standard, workers=workers)

    @ieee
    def finite_range(self, x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                     compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                     workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output per element, as ``Result.finite_range`` describes; the arguments are
        ``tolerance``'s."""
        _check(standard, ulps)
        return self._held(x, y, None, dtype, rounding, overflow, compute, workers).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                               standard=standard, workers=workers)

    @ieee
    def may_be(self, kind: str, x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be``
        describes; the other arguments are ``tolerance``'s."""
        check_kind(kind)
        _check(standard, ulps)
        return self._held(x, y, None, dtype, rounding, overflow, compute, workers).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                         standard=standard, workers=workers)

    @ieee
    def covers(self, output, x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``, as ``Result.covers`` describes; the other arguments are
        ``tolerance``'s."""
        _check(standard, ulps)
        return self._held(x, y, None, dtype, rounding, overflow, compute, workers).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                         standard=standard, workers=workers)

    @ieee
    def normal(self, x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               compute: Format | str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """``multiply``'s normal answer (``Result.normal``) with each scalar operand held."""
        return self._held(x, y, None, dtype, rounding, overflow, compute, workers).normal(compute, flush_to_zero=flush_to_zero, workers=workers)


class AddHeldScalar(_HeldScalar):
    """``add`` with each scalar operand and ``alpha`` first rounded to nearest even to ``held`` (``proofs/add.md``,
    Held scalars), as ``MultiplyHeldScalar`` rounds a scalar operand; then ``add``'s model runs on the held values.
    ``held`` is ``"operand"`` (the array operands' promoted format), ``"compute"`` (the compute format, the queries'
    ``compute``), a format, or a sequence of these rounded to in turn, as in ``MultiplyHeldScalar``. The bounds are
    measured from ``add``'s reference, with the scalars as given; ``normal()`` is the normal answer at the held values.
    Real and complex floating-point inputs; an earlier result of shape () as the scalar raises ValueError. No backward
    and no ``run()``.

    PyTorch's CPU ``add`` rounds a scalar operand and ``alpha`` to the dtype first: ``"operand"`` for float32 and
    complex64, ``("float32", "operand")`` for bfloat16 and ``("complex64", "operand")`` for complex32, which PyTorch
    converts a float64 or complex128 value to through float32 or complex64. For float16: ``"operand"`` on macOS; on
    Linux aarch64 ``"operand"`` for ``alpha`` and ``("float32", "operand")`` for a scalar operand; on x86_64
    ``("float32", "operand")`` for both. With ``alpha`` other than 1, its bfloat16 and complex32 kernels, and its
    float16 kernel for the elements its vectorized loop leaves over (the last n mod 2V of each contiguous run of n
    elements, V the vector's lanes: 8 on Arm, 16 with AVX2, 32 with AVX-512; in each thread's share, and every element
    where an operand is strided along the loop's inner dimension),
    also store ``alpha * y`` in the dtype before the addition, a rounding this model does not have: ``add``'s chain
    ``add(x, multiply(y, alpha, dtype=...))`` with ``alpha`` so rounded, which ``any_of`` combines with ``add``."""

    op = "add"
    name = "add_held_scalar"
    _what = "each scalar operand and alpha"

    def _result(self, sources: tuple, inputs: tuple, a, rounding: Rounding, overflow, workers, reference: tuple | None = None) -> Result:
        return _add_result(sources, inputs, a, rounding, overflow, workers, reference=reference)

    @ieee
    def tolerance(self, x, y, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                  workers: int | None = None) -> Array:
        """Worst-case ``|output - add(x, y, alpha=alpha).rounded|`` per element over this algorithm's finite outputs, as
        ``Result.tolerance`` describes; the arguments are ``add``'s (``overflow`` the implementation's overflow mode)
        and ``Result.tolerance``'s."""
        _check(standard, ulps)
        return self._held(x, y, alpha, dtype, rounding, overflow, compute, workers).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                             standard=standard, workers=workers)

    @ieee
    def finite_range(self, x, y, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                     overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                     standard: str = "normal", workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output per element, as ``Result.finite_range`` describes; the arguments are
        ``tolerance``'s."""
        _check(standard, ulps)
        return self._held(x, y, alpha, dtype, rounding, overflow, compute, workers).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                                standard=standard, workers=workers)

    @ieee
    def may_be(self, kind: str, x, y, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
               standard: str = "normal", workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be``
        describes; the other arguments are ``tolerance``'s."""
        check_kind(kind)
        _check(standard, ulps)
        return self._held(x, y, alpha, dtype, rounding, overflow, compute, workers).may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                          standard=standard, workers=workers)

    @ieee
    def covers(self, output, x, y, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
               standard: str = "normal", workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``, as ``Result.covers`` describes; the other arguments are
        ``tolerance``'s."""
        _check(standard, ulps)
        return self._held(x, y, alpha, dtype, rounding, overflow, compute, workers).covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                          standard=standard, workers=workers)

    @ieee
    def normal(self, x, y, *, alpha=1, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
               compute: Format | str | None = None, flush_to_zero: bool = False, workers: int | None = None) -> Array:
        """``add``'s normal answer (``Result.normal``) with each scalar operand and ``alpha`` held."""
        return self._held(x, y, alpha, dtype, rounding, overflow, compute, workers).normal(compute, flush_to_zero=flush_to_zero, workers=workers)


def multiply_held_scalar(held: Format | str | Sequence[Format | str]) -> MultiplyHeldScalar:
    """``multiply`` with each scalar operand first rounded to ``held``, or to each format of a sequence in turn
    (``MultiplyHeldScalar``)."""
    return MultiplyHeldScalar(held)


def add_held_scalar(held: Format | str | Sequence[Format | str]) -> AddHeldScalar:
    """``add`` with each scalar operand and ``alpha`` first rounded to ``held``, or to each format of a sequence in turn
    (``AddHeldScalar``)."""
    return AddHeldScalar(held)


# One-call proxies of multiply, subtract, and add: square, squared_difference, fma, outer, kron, and diff (proofs/square.md,
# squared_difference.md, fma.md, outer.md, kron.md, diff.md)

register(OpSpec("square", boundaries={"product": Uses("multiply", "x * x: one product per element")}, guarantee="correctly_rounded",
                limitations=("bool inputs are not supported",)))
register(OpSpec("square.backward", boundaries={"grad_x": Uses("matmul", "grad * conj(x) twice: one sum of two equal terms per element")},
                guarantee="correctly_rounded",
                limitations=(NO_INTEGER_GRADIENT, "PyTorch's fl(grad fl(2 x)) is not covered where 2 x overflows the dtype")))
register(OpSpec("squared_difference", boundaries={"difference": Uses("subtract", "d = x - y"), "square": Uses("multiply", "d * d")},
                guarantee="correctly_rounded",
                limitations=("real operands only: frameworks disagree on a complex one (the square or the squared modulus)",
                             "bool operands are not supported")))
register(OpSpec("squared_difference.backward",
                boundaries={name: {"double": Uses("multiply", "t = 2 d, exact below the overflow threshold"),
                                   "product": Uses("multiply", f"{sign}grad * t"),
                                   "copies": Uses("sum", f"the products summed over {name[5:]}'s broadcast copies")}
                            for name, sign in (("grad_x", ""), ("grad_y", "-"))},
                guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("fma", boundaries={}, guarantee="correctly_rounded",
                limitations=("real operands only: IEEE 754 defines the fused operation on real values",
                             "an implementation that rounds a * b first is the chain add(multiply(a, b), c), not fma")))
register(OpSpec("fma.backward",
                boundaries={"grad_a": Uses("multiply", "grad * b, summed over a's broadcast copies"),
                            "grad_b": Uses("multiply", "grad * a, summed over b's broadcast copies"),
                            "grad_c": Uses("sum", "grad, summed over c's broadcast copies")},
                guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("outer", boundaries={"product": Uses("multiply", "x_i * y_j: one product per element")}, guarantee="correctly_rounded",
                limitations=_LIMITATIONS))
register(OpSpec("outer.backward", boundaries={"grad_x": Uses("matmul", "the sum over j of grad_ij conj(y_j)"),
                                              "grad_y": Uses("matmul", "the sum over i of grad_ij conj(x_i)")},
                guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("kron", boundaries={"product": Uses("multiply", "A[i, j] B[k, l]: one product per element")}, guarantee="correctly_rounded",
                limitations=_LIMITATIONS))
register(OpSpec("kron.backward", boundaries={"grad_A": Uses("matmul", "the sum over (k, l) of grad times conj(B[k, l])"),
                                             "grad_B": Uses("matmul", "the sum over (i, j) of grad times conj(A[i, j])")},
                guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("diff", boundaries={"difference": Uses("subtract", "n differences of neighbouring elements, each of the step before")},
                guarantee="correctly_rounded", limitations=("bool inputs take the exclusive or",)))
register(OpSpec("diff.backward",
                boundaries={"grad_x": Uses("subtract", "n differences of the zero-padded gradient, each of the step before")},
                guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT,)))


def _neg_zero_positions(array: Array) -> list[int]:
    """The positions of a real floating-point array's elements that are -0."""
    fmt = array.dtype
    size = fmt.itemsize
    pattern = fmt.encode(FloatValue.zero(True)).to_bytes(size, "little")
    if not any(pattern):
        return []  # a format with no -0
    data = bytes(take_elements(array, range(array.size), array.shape).buffer)  # little-endian
    found, start = [], data.find(pattern)
    while start >= 0:
        if start % size == 0:
            found.append(start // size)
            start = data.find(pattern, start + size)
        else:
            start = data.find(pattern, start - start % size + size)
    return found


def _nonfinite_positions(array: Array) -> list[int]:
    """The positions of a real floating-point array's elements that are infinities or NaN."""
    if not array.dtype.has_infinity:
        return [p for p, v in enumerate(array.scalars()) if not math.isfinite(v)]
    from .activation import _sign_mask
    from .divide import _negated_array

    # 1 above -inf: finite or +inf; and finite or -inf
    up, down = _sign_mask(array, -math.inf), _sign_mask(_negated_array(array), -math.inf)
    both = bytes(map(operator.and_, up, down))
    found, start = [], both.find(0)
    while start >= 0:
        found.append(start)
        start = both.find(0, start + 1)
    return found


def _zeroed(array: Array, positions: list) -> Array:
    """``array`` with +0 at ``positions``."""
    if not positions:
        return array
    size = array.dtype.itemsize
    data = bytearray(take_elements(array, range(array.size), array.shape).buffer)  # little-endian
    for p in positions:
        data[p * size : (p + 1) * size] = bytes(size)
    return Array(array.dtype, array.shape, bytes(data))


def _exact_zeros_positive(rounded: Array, exact, rounding, overflow) -> tuple:
    """A reference whose -0 elements that are exact zeros become +0 (the rule of a square, and of an exact zero
    gradient of one): a -0 rounded from a negative value keeps its sign."""
    fixes = {}
    for p in _neg_zero_positions(rounded):
        entry = exact._element(p)
        if entry.midpoint.is_zero and entry.radius == 0 and not entry.out_of_range:
            fixes[p] = FloatValue.zero()
    return patched(rounded, exact, fixes, rounding, overflow)


def _float_terms(op: str, operands: list) -> list:
    """Operands of a floating-point promoted format with each integer one (``integers_read_as``) held exactly in float64,
    its conversion radius kept; TypeError where float64 does not hold its format's integers."""
    found = []
    for T in operands:
        f = T.array.dtype
        if f.kind == "int":
            if f.min_value < -(2**53) or f.max_value > 2**53:
                raise TypeError(f"{op} takes {f.name} integers beside floating-point operands only once they are converted to a floating-point format")
            T = integers_in(T, float64)
        found.append(T)
    return found


def _copies_summed(per, target_shape: tuple, shape: tuple, out: Format, rounding, overflow, workers, forward: Format | None = None) -> Result:
    """The default model of a gradient whose per-copy value ``per(dtype, rounding, overflow)`` (a result of ``shape``)
    is summed over the copies broadcasting made of an operand of ``target_shape``: each copy stored in ``out``, then
    ``sum`` over the copies (``foundations.md``, Gradients of exact-value operations, the broadcast sum); beside a
    gradient of a narrower ``forward`` format, also each copy stored and summed in it, then converted
    (``_image.narrow_joined``). With no copies, the per-copy value itself, rounded once to ``out``."""
    from . import _image
    from .reduction import sum as _sum

    lead = len(shape) - len(target_shape)
    axes = tuple(range(lead)) + tuple(lead + i for i, k in enumerate(target_shape) if k == 1 and shape[lead + i] != 1)
    if not axes:
        return per(out, rounding, overflow)
    copies = per(out, Rounding.NEAREST_EVEN, None)
    found = _sum(copies, axis=axes, keepdims=True, dtype=out, rounding=rounding, overflow=overflow, workers=workers).reshape(target_shape)
    f = None if forward is None else _image.narrower(forward, out, target_shape, shape)
    if f is None:
        return found
    narrow = _sum(per(f, Rounding.NEAREST_EVEN, None), axis=axes, keepdims=True, dtype=f, workers=workers).reshape(target_shape)
    return _image.narrow_joined(found, narrow, out)


def _copy_gradient(op: str, reference: Result, per, target_shape: tuple, shape: tuple, out: Format, rounding, overflow, workers,
                   forward: Format | None = None) -> Result:
    """A gradient whose reference is one product call over an operand's broadcast copies (``gradient``): with no copies
    that call's own result; else the reference with the bounds of the per-copy model summed (``_copies_summed``),
    widened to hold it."""
    _, width = broadcast_copies(shape, target_shape)
    if width == 1 and len(target_shape) == len(shape):
        return reference

    def chain():
        return _copies_summed(per, target_shape, shape, out, rounding, overflow, workers, forward)

    return chained(op, "g", reference._single(), reference.exact, chain)


@ieee
def square(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
           workers: int | None = None) -> Result:
    """``x * x`` elementwise: ``multiply(x, x)`` under its own name (a proxy).

    Each output element is the exact square rounded once to ``dtype`` (default: the input's format; an integer square
    wraps unless ``overflow`` says otherwise); a complex ``x = a + bi`` gives ``a a - b b`` and ``a b + b a``, each a
    two-term sum rounded once. The tolerance, the normal answer, and the rules for an earlier result as ``x`` are
    ``multiply``'s: with ``x`` both operands, its bounds hold every pair of stored values. Any zero squares to +0, and
    an infinity to +inf. Bool inputs raise TypeError. Proof: ``proofs/square.md``.
    """
    (x,) = _sources(x)

    def backward(grad, **options):
        return _square_backward(x, grad, **options)

    inputs = _inputs("square", x, x, dtype=dtype, rounding=rounding, overflow=overflow)
    return _multiply_result(inputs, rounding, overflow, workers, backward, op="square")


@ieee
def _square_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                     workers: int | None = None) -> Result:
    """Gradient of ``square(x)`` for the output gradient ``grad``.

    ``grad_x = 2 grad conj(x)``, in ``x``'s shape and dtype, as one product of two equal terms, ``grad conj(x)`` twice
    (``multiply``'s two operand gradients summed): each element the exact value rounded once, an exact zero with the
    sign of ``grad conj(x)``. PyTorch's ``grad * (2 x)`` is covered wherever ``2 x`` does not overflow the dtype; where
    it does (float16 ``x = 40000``), PyTorch returns an infinity or NaN for a finite exact value, which is not covered.
    Integer inputs have no gradient. ``grad`` must have ``x``'s shape. ``x`` and ``grad`` may also be earlier results.
    """
    X = operand(x)
    fmt = X.array.dtype
    G = grad_operand("square", grad, X.array.shape, fmt)
    out = output_format(dtype, fmt)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    shape, size = X.array.shape, X.array.size
    conjugated = X.take(range(size), shape, conjugate=True)
    inner = product("square.backward", stacked([G, G], shape + (1, 2)), stacked([conjugated, conjugated], shape + (2, 1)), out, rounding, overflow,
                    promoted_format([G.array.dtype, fmt]), name="g", few_terms=True, elementwise=True, workers=workers)
    return combined("square.backward", {"grad_x": reshaped(inner, shape, None)})


square.backward = _square_backward


@ieee
def squared_difference(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                       workers: int | None = None) -> Result:
    """``(x - y)**2`` elementwise with broadcasting, operands as ``multiply`` takes them (real only).

    Each output element is the exact ``(x - y)**2`` rounded once to ``dtype`` (default: the operands' promoted format):
    one product call over the terms ``x x``, ``(-x) y``, ``(-y) x``, and ``y y``, the difference not rounded on the way.
    An exact zero is +0 in every rounding direction; where an operand is not finite the value is ``d * d`` with
    ``d = x - y`` by IEEE 754's rules (``inf - 0`` squares to +inf, ``inf - inf`` is NaN). Integer results are the exact
    square with the overflow rule applied once (wrap by default). A complex operand raises TypeError: frameworks
    disagree there.

    ``tolerance()`` bounds the chain ``multiply(subtract(x, y), ...)`` with each step's model (the difference rounded,
    then its square rounded, each in the compute format), measured from this reference and widened to hold it;
    ``normal()`` is that chain's. Integer operands that are not earlier results give the reference alone (integer
    arithmetic is exact). ``x`` and ``y`` may also be earlier results. A scalar operand, or one of shape () beside an
    array with dimensions, is taken by its value; PyTorch's CPU converts it to the array's format first, which
    ``squared_difference_held_scalar("operand")`` describes. Proof: ``proofs/squared_difference.md``.
    """
    x, y = _sources(x, y)
    (X, Y), fmt, out, shape = _inputs("squared_difference", x, y, dtype=dtype, rounding=rounding, overflow=overflow)
    if fmt.kind == "complex":
        raise TypeError("squared_difference takes real operands: frameworks disagree on a complex one (the square or the squared modulus)")

    def backward(grad, **options):
        return _squared_difference_backward(x, y, grad, **options)

    def chain():
        d = subtract(x, y, workers=workers)
        return multiply(d, d, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

    if fmt.kind == "int":
        exact_result = _integer_squared_difference(X, Y, out, overflow, shape, backward, workers)
        if not (X.uncertain or Y.uncertain):
            return exact_result
        if encode_options(out, Rounding.NEAREST_EVEN, overflow)["overflow"] == "wrap":
            # an earlier result's stored integers lie in its range: the chain's bounds hold every pair of them, the
            # difference wrapped in the output format, as the reference's d**2 is wrapped once into it
            def integer_chain():
                d = subtract(x, y, dtype=out, workers=workers)
                return multiply(d, d, dtype=out, rounding=rounding, overflow=overflow, workers=workers)

            return chained("squared_difference", "output", exact_result.rounded, exact_result.exact, integer_chain, backward, guarantee="exact")
        return _integer_square_over_ranges(X, Y, exact_result, out, overflow, shape, backward)
    rounded, exact = _difference_square_reference(*_float_terms("squared_difference", [X, Y]), out, rounding, overflow, shape, workers)
    return chained("squared_difference", "output", rounded, exact, chain, backward)


def _difference_square_reference(X: Operand, Y: Operand, out: Format, rounding, overflow, shape: tuple, workers) -> tuple:
    """squared_difference's reference (rounded, exact) for real operands of ``shape``: one product call where both are
    finite, and ``d * d`` by IEEE 754's rules elsewhere."""
    from .divide import _negated

    common = joint_format([X.array.dtype, Y.array.dtype])
    x, y = X.converted(common).array, Y.converted(common).array
    special = sorted(set(_nonfinite_positions(x)) | set(_nonfinite_positions(y)))
    xs, ys = (Operand(_zeroed(a, special)) for a in (x, y))
    row = stacked([xs, _negated(xs), _negated(ys), ys], shape + (1, 4))
    column = stacked([xs, ys, xs, ys], shape + (4, 1))
    options = encode_options(out, rounding, overflow)
    inner = product("squared_difference", row, column, out, rounding, overflow, common, name="output", elementwise=True, workers=workers, shape=shape)
    rounded, exact = inner._single().reshape(shape), inner.exact.reshape(shape)
    fixes = {}
    for p in special:
        d = _exact_sum([x.value(_unravel(p, shape)), _negated_scalar(y.value(_unravel(p, shape)))], Rounding.NEAREST_EVEN)
        fixes[p] = _times(d, d)
    rounded, exact = patched(rounded, exact, fixes, rounding, options["overflow"])
    return _exact_zeros_positive(rounded, exact, rounding, options["overflow"])


def _unravel(p: int, shape: tuple) -> tuple:
    from ._shapes import unravel

    return unravel(p, shape)


def _integer_squared_difference(X: Operand, Y: Operand, out: Format, overflow, shape: tuple, backward, workers=None) -> Result:
    """squared_difference of integers: the exact square with the overflow rule applied once. Where int64 holds every
    difference (every integer format but int64 and uint64) d = x - y is formed exactly in int64 and squared by one
    elementwise product call; the 64-bit formats, whose differences no integer format holds, take each square in
    Python."""
    from ..exact import ExactArray, exact_entry
    from ..result import exact_bounds
    from ._shapes import unravel

    if all(T.array.dtype not in (int64, uint64) for T in (X, Y)):
        d = subtract(X.array, Y.array, dtype=int64, workers=workers).rounded
        D = Operand(d).take(range(d.size), shape + (1, 1))
        inner = product("squared_difference", D, D, out, Rounding.NEAREST_EVEN, overflow, int64, name="output", elementwise=True, workers=workers,
                        shape=shape)
        rounded, exact = inner._single().reshape(shape), inner.exact.reshape(shape)
    else:
        mode = encode_options(out, Rounding.NEAREST_EVEN, overflow)["overflow"]
        values = [(a - b) ** 2 for a, b in zip(X.array.values(), Y.array.values())]
        encodings = []
        for p, v in enumerate(values):
            try:
                encodings.append(out.encode(v, overflow=mode))
            except OverflowError:
                raise OverflowError(f"output element {unravel(p, shape)} is {v}, outside the {out.name} range [{out.min_value}, {out.max_value}]") from None
        rounded = Array.from_encodings(out, shape, encodings)
        exact = ExactArray(shape, 1, [exact_entry(v) for v in values])

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"output": exact_bounds(rounded)}

    def normal(compute, flush, workers=None):
        return {"output": rounded}

    return Result("squared_difference", "exact", {"output": rounded}, {"output": exact}, tolerance, backward, normal)


def _integer_square_over_ranges(X: Operand, Y: Operand, exact_result: Result, out: Format, overflow, shape: tuple, backward) -> Result:
    """Integer squared_difference of earlier results under saturate or error, where the difference is not wrapped first:
    over the stored integers' ranges d = x - y runs from x_lo - y_hi to x_hi - y_lo, so d d from 0 (where that holds 0)
    or the smaller end's square to the larger end's, then the rule applied once (an implementation that raises gives no
    value past the range); ``normal()`` is the exact square at the operands' normal values."""
    from ..result import Bounds

    rounded = exact_result.rounded

    def ends(T: Operand, arguments: tuple) -> tuple:
        found = T.bounds(*arguments)
        values = T.array.values()
        return (values, values) if found is None else (found.low.values(), found.high.values())

    def tolerance(compute, ulps, flush, standard, workers=None):
        arguments = (compute, ulps, flush, standard, workers)
        (xl, xh), (yl, yh) = ends(X, arguments), ends(Y, arguments)
        lows, highs, radii = [], [], []
        for r, a, b, c, d in zip(rounded.values(), xl, xh, yl, yh):
            low, high = a - d, b - c
            squares = (low * low, high * high)
            least = 0 if low <= 0 <= high else min(squares)
            lo, hi = min(max(least, out.min_value), out.max_value), min(max(squares), out.max_value)
            lows.append(lo)
            highs.append(hi)
            far = max(r - lo, hi - r)
            radius = float(far)
            radii.append(math.nextafter(radius, math.inf) if radius < far else radius)
        return {"output": Bounds(Array.from_values(float64, shape, radii), Array.from_values(out, shape, lows), Array.from_values(out, shape, highs),
                                 Array.zeros(uint8, shape))}

    def normal(compute, flush, workers=None):
        found = [Operand(T.normal(compute, flush, workers)) for T in (X, Y)]
        return {"output": _integer_squared_difference(*found, out, overflow, shape, None, workers).rounded}

    return Result("squared_difference", "exact", {"output": rounded}, {"output": exact_result.exact}, tolerance, backward, normal)


@ieee
def _squared_difference_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                                 overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``squared_difference(x, y)`` for the output gradient ``grad``.

    ``grad_x = 2 grad (x - y)`` and ``grad_y = -grad_x``, each summed over the copies broadcasting made of its operand,
    in that operand's shape and dtype: the exact value rounded once (one product call where everything is finite, the
    formula ``grad (2 d)`` by IEEE 754's rules elsewhere), an exact zero +0. ``tolerance()`` bounds PyTorch's chain on
    the forward's stored difference ``d = subtract(x, y)``: ``t = multiply(d, 2)`` (exact below the overflow
    threshold), ``multiply(grad, t)`` stored in the operand's dtype, and ``sum`` over the copies, measured from this
    reference and widened to hold it. A scalar operand gets no gradient. ``grad`` must have the output's shape.
    """
    x, y = _sources(x, y)
    (X, Y), fmt, _, shape = _inputs("squared_difference", x, y, dtype=dtype, rounding=rounding, overflow=overflow)
    if fmt.kind == "complex":
        raise TypeError("squared_difference takes real operands: frameworks disagree on a complex one (the square or the squared modulus)")
    G = grad_operand("squared_difference", grad, shape, fmt, operands=_array_sources(x, y))
    from .divide import _negated

    common = joint_format([X.array.dtype, Y.array.dtype])
    X, Y = X.converted(common), Y.converted(common)
    gradients = {}
    for name, original, negated in (("grad_x", x, False), ("grad_y", y, True)):
        if _no_gradient(original):
            continue
        target = operand(original).array
        out = output_format(dtype, target.dtype)
        rounded, exact = _difference_gradient_reference(G, X, Y, negated, target.shape, shape, out, rounding, overflow, workers)

        def per(d, r, o, negated=negated):
            t = multiply(subtract(x, y, workers=workers), 2, workers=workers)
            return multiply(_negated(G) if negated else G, t, dtype=d, rounding=r, overflow=o, workers=workers)

        def chain(per=per, target=target, out=out):
            return _copies_summed(per, target.shape, shape, out, rounding, overflow, workers, forward=G.array.dtype)

        gradients[name] = chained("squared_difference.backward", "g", rounded, exact, chain)
    return combined("squared_difference.backward", gradients)


def _difference_gradient_reference(G: Operand, X: Operand, Y: Operand, negated: bool, target_shape: tuple, shape: tuple, out: Format, rounding,
                                   overflow, workers, divisor: int | None = None) -> tuple:
    """The exact sum over an operand's broadcast copies of ``2 g (x - y)`` (negated for y) rounded once: one product
    call of the terms ``(g, g, -g, -g) . (x, x, y, y)`` per copy where everything is finite, the formula ``g (2 d)`` by
    IEEE 754's rules elsewhere; an exact zero is +0. With ``divisor`` (a count), that sum over the count (mse_loss's
    mean)."""
    from .divide import _negated

    gather, width = broadcast_copies(shape, target_shape)
    g, x, y = G.array, X.array, Y.array
    special = sorted(set(_nonfinite_positions(g)) | set(_nonfinite_positions(x)) | set(_nonfinite_positions(y)))
    gs, xs, ys = (Operand(_zeroed(a, special)).take(gather, target_shape + (width,)) for a in (g, x, y))
    plus, minus = (_negated(gs), gs) if negated else (gs, _negated(gs))
    row = stacked([plus, plus, minus, minus], target_shape + (1, 4 * width))
    column = stacked([xs, xs, ys, ys], target_shape + (4 * width, 1))
    elementwise = width == 1 and len(target_shape) == len(shape)
    options = encode_options(out, rounding, overflow)
    inner = product("squared_difference.backward", row, column, out, rounding, overflow, promoted_format([g.dtype, x.dtype]), name="g",
                    elementwise=elementwise, workers=workers, divisor=divisor)
    rounded, exact = inner._single().reshape(target_shape), inner.exact.reshape(target_shape)
    fixes = {}
    if special:
        hit = set(special)
        copies_of = {}
        for e in range(math.prod(target_shape)):
            copies = [gather[e * width + c] for c in range(width)]
            if hit.intersection(copies):
                copies_of[e] = copies
        for e, copies in copies_of.items():
            terms = []
            for p in copies:
                index = _unravel(p, shape)
                gv, d = g.value(index), _exact_sum([x.value(index), _negated_scalar(y.value(index))], Rounding.NEAREST_EVEN)
                terms.append(_times(_negated_scalar(gv) if negated else gv, _times(2, d)))
            value = _exact_sum(terms, rounding)
            fixes[e] = FloatValue.zero() if value.is_zero else value.to_fraction() / divisor if divisor and value.is_finite else value
    rounded, exact = patched(rounded, exact, fixes, rounding, options["overflow"])
    return _exact_zeros_positive(rounded, exact, rounding, options["overflow"])


squared_difference.backward = _squared_difference_backward


def squared_difference_held_scalar(held: Format | str | Sequence[Format | str]) -> HeldPairAlgorithm:
    """``squared_difference`` with its scalar operand first rounded to nearest even to ``held``, forward and backward
    (``HeldPairAlgorithm``; ``proofs/squared_difference.md``, Held scalars). PyTorch's CPU (2.15.0) converts a float64
    or float32 scalar operand of shape () to a float16 or bfloat16 array's format first, in either place: ``"operand"``
    covers its forward and both gradients with any ``compute``. A float64 value reaches bfloat16 through float32
    everywhere, and float16 through float32 on Linux and Windows: ``("float32", "operand")`` (``proofs/foundations.md``,
    How a number reaches a 16-bit type)."""
    return HeldPairAlgorithm("squared_difference", "squared_difference_held_scalar", held, squared_difference, squared_difference.backward)


@ieee
def fma(a, b, c, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """``a * b + c`` elementwise with broadcasting, computed exactly and rounded once: IEEE 754's fusedMultiplyAdd.

    Operands as ``multiply`` takes them, real only (a complex operand raises TypeError), promoted as ``multiply``
    promotes them; an integer operand beside a floating-point one keeps its exact value, read as converted to the
    promoted format first. Each output element is the exact ``a b + c`` rounded once to ``dtype`` in the rounding
    direction asked for: one product call of the terms ``a b`` and ``c 1``. An exact zero takes IEEE 754's sign, and
    non-finite operands follow its rules (``inf * 0`` is NaN, as is an infinite product beside the other infinity as
    ``c``). Integer results are the exact value with the overflow rule applied once (wrap by default).

    For exact inputs without flushing, the reference is the only answer and its tolerance is zero where finite.
    For earlier results (and integers read as converted), the finite intervals give the least and greatest
    ``a' b' + c'`` at their corners, rounded once. An unbounded input admits its format's entire finite range.
    Possible infinities and NaNs are considered separately, including zero times infinity.
    An implementation that rounds ``a * b`` first is the chain ``add(multiply(a, b), c)``, not this operation.
    ``normal()`` is the exact value at the inputs' normal values, rounded once. Proof: ``proofs/fma.md``.
    """
    a, b, c = _sources(a, b, c)
    (A, B, C), fmt, out, shape = _inputs("fma", a, b, c, dtype=dtype, rounding=rounding, overflow=overflow)
    if fmt.kind == "complex":
        raise TypeError("fma takes real operands: IEEE 754 defines the fused operation on real values only")

    def backward(grad, **options):
        return _fma_backward(a, b, c, grad, **options)

    if fmt.kind == "float":
        A, B, C = _float_terms("fma", [A, B, C])
    inner = product("fma", *_fma_terms(A, B, C, shape), out, rounding, overflow, fmt, name="output", elementwise=True, workers=workers, shape=shape)
    if out.kind == "int":
        return reshaped(inner, shape, backward)
    rounded, exact = inner._single().reshape(shape), inner.exact.reshape(shape)

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"output": _fma_bounds(rounded, (A, B, C), shape, out, rounding, overflow, fmt, (compute, ulps, flush, standard, workers))}

    def normal(compute, flush, workers=None):
        found = [Operand(T.normal(compute, flush, workers)) for T in (A, B, C)]
        return {"output": _fma_reference(found, shape, out, rounding, overflow, fmt, workers)}

    return Result("fma", "correctly_rounded", {"output": rounded}, {"output": exact}, tolerance, backward, normal)


def _fma_terms(A: Operand, B: Operand, C: Operand, shape: tuple) -> tuple:
    """fma's product operands: the row ``[a, c]`` and the column ``[b, 1]`` per element."""
    row = joint_format([A.array.dtype, C.array.dtype])
    one = broadcast_to(scalar_operand([1], B.array.dtype.kind, (), B.array.dtype), shape)
    column = joint_format([B.array.dtype, one.array.dtype])
    return (stacked([A.converted(row), C.converted(row)], shape + (1, 2)), stacked([B.converted(column), one.converted(column)], shape + (2, 1)))


def _fma_reference(operands: list, shape: tuple, out: Format, rounding, overflow, fmt: Format, workers) -> Array:
    """The exact ``a b + c`` of exact real operands of ``shape``, rounded once."""
    inner = product("fma", *_fma_terms(*operands, shape), out, rounding, overflow, fmt, name="output", elementwise=True, workers=workers, shape=shape)
    return inner._single().reshape(shape)


_ANY_MASK = bytes(int(bool(k & _native.FLAG_ANY)) for k in range(256))


def _fma_bounds(rounded: Array, operands: tuple, shape: tuple, out: Format, rounding, overflow, fmt: Format, arguments: tuple):
    """fma's bounds (``proofs/fma.md``): for exact inputs the reference alone; else the hull of the exact value rounded
    once at every corner of the inputs' intervals, taken past an overflow to the largest value, with every infinity
    and NaN where an input may be one. With flush to zero an input below its read threshold may be read as zero and a
    result below the output's threshold may be zero, so those zeros join the corners and the bounds."""
    from .activation import _ends_of, _finite_limits, _past_overflow, _picked, _sign_mask, _with_specials
    from ..result import ALL, NAN, _point_bounds, _widest

    compute, ulps, flush, standard, workers = arguments
    if not flush and not any(T.uncertain for T in operands):
        return _point_bounds(rounded, workers)
    C = compute_format(compute, fmt)
    ends, flags = [], []
    for T in operands:
        T = T.settled(*arguments)
        b = T.bounds(*arguments)
        if b is None:
            b = _point_bounds(T.array, workers)
            low, high = b.low, b.high
            special = bytes(b.flags.buffer)
        else:
            low, high, _ = _ends_of(T, arguments)
            special = bytes(b.flags.buffer)
            marks = b.marks(T.array, workers)
            if marks is not None:
                # box_ends has no finite endpoints for an infinite radius or a
                # non-finite midpoint. ANY admits finite values in either case.
                wide = marks.translate(_ANY_MASK)
                if 1 in wide:
                    f = T.array.dtype
                    least, largest = _finite_limits(f, shape)
                    low, high = _picked(wide, low, least), _picked(wide, high, largest)
                    # An infinite radius also admits every special of this format.
                    unbounded = _sign_mask(b.tolerance, float(float64.max_finite))
                    every = ALL if f.has_infinity else NAN
                    special = bytes(every if u else m for u, m in zip(unbounded, special))
        if flush:
            limit = _native.flush_emin(_part_format(T.held or T.array.dtype)._layout, C.emin)
            tiny = _below(low, high, limit)
            if tiny is not None:
                zero = Array.zeros(low.dtype, shape, byteorder=low.byteorder)
                positive = _sign_mask(low, 0.0)
                low = _picked(bytes(t and p for t, p in zip(tiny, positive)), low, zero)
                high = _picked(bytes(t and not p for t, p in zip(tiny, positive)), high, zero)
        ends.append((low, high))
        flags.append(special)

    def at(corner):
        value = _fma_reference([Operand(x) for x in corner], shape, out, rounding, overflow, fmt, workers)
        return _point_bounds(value, workers)

    # Only a finite interval can reach the largest value on its way to overflow.
    # Evaluate separate infinite choices with the same final conversion as the reference.
    points = [[lo] if lo is hi else [lo, hi] for lo, hi in ends]
    corners = [at((a, b, c)) for a in points[0] for b in points[1] for c in points[2]]
    joined = _past_overflow(rounded, _widest(rounded, corners, workers), workers)
    if any(m.count(0) != len(m) for m in flags):
        usable = int.from_bytes(bytes([1]) * rounded.size, "little")
        joined = _with_specials(rounded, joined, ends, flags, usable, at, workers)
    if flush:
        limit = _native.flush_emin(out._layout, C.emin)
        tiny = _below(joined.low, joined.high, limit, crossing=True)
        if tiny is not None:
            zero = _picked(tiny, rounded, Array.zeros(out, shape, byteorder=rounded.byteorder))
            joined = _widest(rounded, [joined, _point_bounds(zero, workers)], workers)
    return joined


def _below(low: Array, high: Array, limit: int, crossing: bool = False):
    """Per element 1 where the range [low, high] holds a nonzero value of magnitude below 2**limit that is not already
    held with 0 (with ``crossing``, any such value), as bytes; None where there is none."""
    edge = 2.0**limit
    found = bytearray(low.size)
    for p, (lo, hi) in enumerate(zip(low.scalars(), high.scalars())):
        if math.isnan(lo) or math.isnan(hi):
            continue
        if crossing:
            found[p] = lo < edge and hi > -edge
        else:
            found[p] = (0 < lo < edge) or (-edge < hi < 0)
    return bytes(found) if any(found) else None


@ieee
def _fma_backward(a, b, c, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """Gradients of ``fma(a, b, c)`` for the output gradient ``grad``.

    ``multiply``'s in ``a`` and ``b`` and ``add``'s in ``c``: ``grad_a = grad b``, ``grad_b = grad a``, and
    ``grad_c = grad``, each summed over the copies broadcasting made of its operand, in that operand's shape and
    dtype: the exact sum rounded once. Where an operand was broadcast, ``tolerance()`` bounds each per-copy value
    stored in the operand's dtype and then summed by ``sum`` (as PyTorch's ``addcmul`` backward does), measured from
    this reference and widened to hold it. A scalar operand gets no gradient; integer inputs have none. ``grad`` must
    have the output's shape.
    """
    a, b, c = _sources(a, b, c)
    (A, B, C), fmt, _, shape = _inputs("fma", a, b, c, dtype=dtype, rounding=rounding, overflow=overflow)
    if fmt.kind == "complex":
        raise TypeError("fma takes real operands: IEEE 754 defines the fused operation on real values only")
    G = grad_operand("fma", grad, shape, fmt, operands=_array_sources(a, b, c))
    base = promoted_format([G.array.dtype, fmt])
    one = FloatValue("finite", False, 1, 0)
    gradients = {}
    for name, original, other in (("grad_a", a, B), ("grad_b", b, A), ("grad_c", c, None)):
        if _no_gradient(original):
            continue
        target = operand(original).array
        out = output_format(dtype, target.dtype)
        if other is None:
            def column(gather, width):
                return repeated_operand(one, "float", width, G.array.dtype)

            reference = gradient("fma.backward", G, column, target, shape, G.array.dtype, dtype, rounding, overflow, workers, exact_terms=True,
                                 coefficients=True)

            def per(d, r, o):
                return multiply(G, 1, dtype=d, rounding=r, overflow=o, workers=workers)
        else:
            def column(gather, width, other=other, target=target):
                return other.take(gather, target.shape + (width, 1))

            reference = gradient("fma.backward", G, column, target, shape, base, dtype, rounding, overflow, workers)

            def per(d, r, o, other=other):
                return multiply(G, other, dtype=d, rounding=r, overflow=o, workers=workers)

        gradients[name] = _copy_gradient("fma.backward", reference, per, target.shape, shape, out, rounding, overflow, workers, G.array.dtype)
    return combined("fma.backward", gradients)


fma.backward = _fma_backward


@ieee
def outer(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
          workers: int | None = None) -> Result:
    """The outer product of two vectors: the ``n x m`` matrix of the products ``x_i y_j``.

    One call of ``multiply`` (a proxy) on ``x`` as an ``n x 1`` column and ``y`` as a ``1 x m`` row, which broadcast:
    each element is the exact product rounded once to ``dtype``, with ``multiply``'s promotion, tolerance, normal
    answer, zero signs, and rules for earlier results. Neither operand is conjugated. Both must be 1-D (ValueError
    otherwise). Proof: ``proofs/outer.md``.
    """
    X, Y = operand(x), operand(y)
    if X.array.ndim != 1 or Y.array.ndim != 1:
        raise ValueError(f"outer takes two 1-D operands, got shapes {X.array.shape} and {Y.array.shape}")
    n, m = X.array.size, Y.array.size

    def backward(grad, **options):
        return _outer_backward(X, Y, grad, **options)

    inputs = _inputs("outer", X.take(range(n), (n, 1)), Y.take(range(m), (1, m)), dtype=dtype, rounding=rounding, overflow=overflow,
                     wide_integers=_WIDE)
    return _multiply_result(inputs, rounding, overflow, workers, backward, op="outer")


@ieee
def _outer_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                    workers: int | None = None) -> Result:
    """Gradients of ``outer(x, y)`` for the output gradient ``grad``: ``multiply``'s for the two views, so ``grad_x``
    at ``i`` is the sum over ``j`` of ``grad_ij conj(y_j)`` and ``grad_y`` at ``j`` the sum over ``i`` of
    ``grad_ij conj(x_i)``, each one product call rounded once. ``grad`` must have the output's shape."""
    X, Y = operand(x), operand(y)
    if X.array.ndim != 1 or Y.array.ndim != 1:
        raise ValueError(f"outer takes two 1-D operands, got shapes {X.array.shape} and {Y.array.shape}")
    n, m = X.array.size, Y.array.size
    found = _multiply_backward(X.take(range(n), (n, 1)), Y.take(range(m), (1, m)), grad, dtype=dtype, rounding=rounding, overflow=overflow,
                               workers=workers)
    return combined("outer.backward", {"grad_x": found["grad_x"].reshape((n,)), "grad_y": found["grad_y"].reshape((m,))})


outer.backward = _outer_backward


def _kron_views(A: Operand, B: Operand) -> tuple:
    """kron's views: A with an axis of length 1 after each of its axes and B with one before each of its axes (the
    shorter shape first padded with leading axes of length 1), the shape they broadcast to, and the output's shape."""
    nd = max(A.array.ndim, B.array.ndim)
    a = (1,) * (nd - A.array.ndim) + A.array.shape
    b = (1,) * (nd - B.array.ndim) + B.array.shape
    av = tuple(k for n in a for k in (n, 1))
    bv = tuple(k for n in b for k in (1, n))
    wide = tuple(k for p, q in zip(a, b) for k in (p, q))
    return A.take(range(A.array.size), av), B.take(range(B.array.size), bv), wide, tuple(p * q for p, q in zip(a, b))


@ieee
def kron(A, B, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """The Kronecker product: for an ``m x n`` ``A`` and a ``p x q`` ``B`` the ``m p x n q`` matrix with
    ``kron(A, B)[i p + k, j q + l] = A[i, j] B[k, l]``, and the same rule along each axis for more dimensions (the
    shorter shape first padded with leading axes of length 1, as ``torch.kron`` and ``numpy.kron`` do).

    One call of ``multiply`` (a proxy) on two views, then a view of its result: each element is the exact product
    rounded once to ``dtype``, with ``multiply``'s promotion, tolerance, normal answer, zero signs, and rules for
    earlier results. Proof: ``proofs/kron.md``.
    """
    Ao, Bo = operand(A), operand(B)
    av, bv, _, shape = _kron_views(Ao, Bo)

    def backward(grad, **options):
        return _kron_backward(Ao, Bo, grad, **options)

    inputs = _inputs("kron", av, bv, dtype=dtype, rounding=rounding, overflow=overflow, wide_integers=_WIDE)
    return _multiply_result(inputs, rounding, overflow, workers, None, op="kron")._view(None, shape, backward)


@ieee
def _kron_backward(A, B, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """Gradients of ``kron(A, B)`` for the output gradient ``grad``: ``multiply``'s for the two views, with ``grad``
    seen in their broadcast shape, so ``grad_A`` at ``(i, j)`` is the sum over ``(k, l)`` of the gradient's element
    times ``conj(B[k, l])``, and ``grad_B`` likewise: each one product call rounded once. ``grad`` must have the
    output's shape."""
    Ao, Bo = operand(A), operand(B)
    av, bv, wide, shape = _kron_views(Ao, Bo)
    G = operand(grad)
    if G.array.shape != shape:
        raise ValueError(f"grad must have the output's shape {shape}, got {G.array.shape}")
    found = _multiply_backward(av, bv, G.take(range(G.array.size), wide), dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)
    return combined("kron.backward", {"grad_A": found["grad_x"].reshape(Ao.array.shape), "grad_B": found["grad_y"].reshape(Bo.array.shape)})


kron.backward = _kron_backward


_INT64_ORDER = 66  # the largest order whose binomial coefficients are all int64 values (binomial(67, 33) is about 1.4e19)


def _binomials(n: int) -> list[int]:
    """The n-th difference's coefficients c_k = (-1)**(n - k) binomial(n, k), k = 0 .. n."""
    return [(-1) ** (n - k) * math.comb(n, k) for k in range(n + 1)]


class _Axis:
    """An array's elements along ``axis``: ``pre`` rows before it, ``length`` along it, ``post`` after it."""

    def __init__(self, shape: tuple, axis: int) -> None:
        self.shape, self.axis = shape, axis
        self.pre, self.length, self.post = math.prod(shape[:axis]), shape[axis], math.prod(shape[axis + 1 :])

    def resized(self, length: int) -> tuple:
        """The shape with ``length`` along the axis."""
        return self.shape[: self.axis] + (length,) + self.shape[self.axis + 1 :]

    def window(self, start: int, length: int, terms: int = 0):
        """The positions of the elements ``start .. start + length - 1`` along the axis, row-major; with ``terms``, each
        followed along a last axis by the ``terms`` elements from it on (``diff``'s rows of n + 1 terms)."""
        sizes = [self.pre, length, self.post] + ([terms] if terms else [])
        strides = [self.length * self.post, self.post, 1] + ([self.post] if terms else [])
        return _native.strided_positions(sizes, strides, start * self.post)

    def padded(self, before: int, after: int, zero: int) -> list:
        """The positions of the array with ``before`` and ``after`` elements of the position ``zero`` along the axis
        around each run, row-major."""
        found = []
        run = self.length * self.post
        for r in range(self.pre):
            found += [zero] * (before * self.post)
            found += range(r * run, (r + 1) * run)
            found += [zero] * (after * self.post)
        return found


def _diff_joined(x, axis, prepend, append) -> tuple:
    """diff's input: ``x`` with ``prepend`` and ``append`` joined to it along ``axis`` (one format, the same shape off
    the axis), as an operand; the axis, made non-negative; and the positions of ``x``'s elements in the joined array."""
    X = operand(x)
    if X.array.ndim == 0:
        raise ValueError("diff takes an input with at least one dimension")
    nd = X.array.ndim
    axis = operator.index(axis)
    if not -nd <= axis < nd:
        raise ValueError(f"axis {axis} is out of range for {nd} dimensions")
    axis %= nd
    pieces = [operand(p) if p is not None else None for p in (prepend, None, append)]
    pieces[1] = X
    for P in pieces:
        if P is None or P is X:
            continue
        if P.array.dtype != X.array.dtype:
            raise TypeError(f"diff joins prepend and append of x's format {X.array.dtype.name}, got {P.array.dtype.name}; convert them first")
        if P.array.ndim != nd or any(P.array.shape[d] != X.array.shape[d] for d in range(nd) if d != axis):
            raise ValueError(f"diff's prepend and append must have x's shape {X.array.shape} off axis {axis}, got {P.array.shape}")
    found = [P for P in pieces if P is not None]
    if len(found) == 1:
        return X, axis, None
    lengths = [P.array.shape[axis] for P in found]
    post = math.prod(X.array.shape[axis + 1 :])
    pre = math.prod(X.array.shape[:axis])
    pool = found[0]
    for P in found[1:]:
        pool = concatenated(pool, P)
    offsets, at = [], 0
    for P in found:
        offsets.append(at)
        at += P.array.size
    total = sum(lengths)
    positions, own = [], []
    k = found.index(X)
    for r in range(pre):
        for i, (o, n) in enumerate(zip(offsets, lengths)):
            start = len(positions)
            positions += range(o + r * n * post, o + (r + 1) * n * post)
            if i == k:
                own += range(start, start + n * post)
    shape = X.array.shape[:axis] + (total,) + X.array.shape[axis + 1 :]
    return pool.take(positions, shape), axis, own


def _combination(op: str, V: Operand, positions, terms: int, coefficients: list, out: Format, rounding, overflow, compute_base: Format,
                 out_shape: tuple, elementwise: bool, workers, name: str) -> Result:
    """One product call (``proofs/diff.md``): each output element, row-major in ``out_shape``, the exact sum of
    ``coefficients[t]`` times the element of ``V`` at ``positions[o * terms + t]``, rounded once; a complex ``V`` part
    by part. The coefficients are the row, as int64 values."""
    count = math.prod(out_shape)
    row = Operand(Array.from_values(int64, (1, terms), coefficients))
    if V.array.dtype.kind != "complex":
        inner = product(op, row, V.take(positions, (count, terms, 1)), out, rounding, overflow, compute_base, name=name, elementwise=elementwise,
                        workers=workers, shape=out_shape)
        return inner._view(None, out_shape, None)
    parts = V.as_real()
    pairs = [2 * p + q for o in range(count) for q in (0, 1) for p in positions[o * terms : (o + 1) * terms]]
    inner = product(op, row, parts.take(pairs, (2 * count, terms, 1)), out.component, rounding, overflow, _part_format(compute_base), name=name,
                    elementwise=elementwise, workers=workers)
    return _as_complex(op, inner, out, out_shape, name)


def _exact_combination(op: str, V: Operand, positions, terms: int, coefficients: list, out: Format, rounding, overflow, out_shape: tuple,
                       name: str) -> Result:
    """``_combination`` for coefficients no int64 holds, real or integer ``V``: the same exact sums in Python, by IEEE
    754's rules on exact values, each rounded once. Its bounds are the stored values' (an integer result's normal
    answer is the result itself)."""
    from ..exact import ExactArray, exact_entry
    from ..result import exact_bounds

    if V.array.dtype.kind == "complex":
        raise ValueError(f"{op} of a complex input takes coefficients int64 holds (order at most {_INT64_ORDER})")
    values = V.array.values()
    mode = encode_options(out, rounding, overflow)
    count = math.prod(out_shape)
    found = []
    for o in range(count):
        picked = [values[p] for p in positions[o * terms : (o + 1) * terms]]
        if out.kind == "int":
            found.append(sum(c * v for c, v in zip(coefficients, picked)))
        else:
            found.append(_exact_sum([_times(c, v) for c, v in zip(coefficients, picked)], rounding))
    encodings = [out.encode(v, **mode) for v in found]
    rounded = Array.from_encodings(out, out_shape, encodings)
    exact = ExactArray(out_shape, 1, [exact_entry(v) for v in found])

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {name: exact_bounds(rounded)}

    def normal(compute, flush, workers=None):
        return {name: rounded}

    integer = out.kind == "int"
    return Result(op, "exact" if integer else "correctly_rounded", {name: rounded}, {name: exact}, tolerance, None, normal if integer else None)


def _nested_zero_signs(op: str, X: Operand, ax: _Axis, n: int, rounded: Array, exact, rounding, overflow) -> tuple:
    """diff's reference for order n >= 2 with each exact zero given the sign the n nested subtractions give, each by
    IEEE 754's rule for a difference (``proofs/diff.md``, Zero). Only where the input holds a -0 or the rounding is
    toward -inf can it differ from the product call's +0, so only there is it computed: per exact zero, by exact values
    over the elements it reads, n rounds of neighbour differences. Exact zeros of one row whose elements overlap share
    their rounds."""
    real = rounded.dtype.kind == "float"
    if not real or (rounding != Rounding.TOWARD_NEGATIVE and not _neg_zero_positions(X.array)):
        return rounded, exact
    from ._shapes import unravel

    out_axis = _Axis(rounded.shape, ax.axis)
    candidates = [p for p, v in enumerate(rounded.scalars()) if v == 0]
    # the exact zeros by row (the positions before and after the axis), each with its index along the axis, in order
    rows = {}
    for p in candidates:
        entry = exact._element(p)
        if not (entry.midpoint.is_zero and entry.radius == 0 and not entry.out_of_range):
            continue
        r, rest = divmod(p, out_axis.length * out_axis.post)
        i, c = divmod(rest, out_axis.post)
        rows.setdefault((r, c), []).append((i, p))
    fixes = {}
    for (r, c), zeros in rows.items():
        # runs of zeros whose elements i .. i + n overlap, each computed over the elements the run reads
        runs = [[zeros[0]]]
        for found in zeros[1:]:
            if found[0] <= runs[-1][-1][0] + n:
                runs[-1].append(found)
            else:
                runs.append([found])
        for run in runs:
            start, end = run[0][0], run[-1][0] + n
            values = [X.array.value(unravel(r * ax.length * ax.post + k * ax.post + c, ax.shape)) for k in range(start, end + 1)]
            # each round: one difference of neighbours, the element after less the element before, by IEEE 754's rule
            for _ in range(n):
                values = [_exact_sum([values[k + 1], _negated_scalar(values[k])], rounding) for k in range(len(values) - 1)]
            for i, p in run:
                fixes[p] = values[i - start]
    return patched(rounded, exact, fixes, rounding, encode_options(rounded.dtype, rounding, overflow)["overflow"])


@ieee
def diff(x, n: int = 1, axis: int = -1, *, prepend=None, append=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
         overflow: str | None = None, workers: int | None = None) -> Result:
    """The n-th difference along ``axis``: order 1 is ``x[i + 1] - x[i]``, and order n is order 1 applied n times,
    which leaves ``m - n`` elements of an axis of length ``m`` (none where ``m <= n``). ``prepend`` and ``append``
    (arrays or earlier results of ``x``'s format and of its shape off the axis) are joined to ``x`` along the axis
    first. ``n`` must be at least 1.

    Each output element is the exact n-th difference rounded once to ``dtype`` (default: the input's format): one
    product call of the elements ``x[i] .. x[i + n]`` with the integer coefficients ``(-1)**(n - k) binomial(n, k)``
    (order 1 is ``subtract`` of two views, the same call), no difference rounded on the way; past order 66, whose
    coefficients int64 does not hold, the same exact sums are formed in Python for real and integer inputs, and a
    complex input raises ValueError (as its backward does). An exact zero has the sign the n nested subtractions give
    by IEEE 754's rules. Integers take the overflow rule once (wrap by default); bool inputs take the exclusive or n
    times.

    ``tolerance()`` bounds PyTorch's composition, n steps of ``subtract`` on two views of the step before, each with
    its model, measured from this reference and widened to hold it; ``normal()`` is that chain's. ``x``,
    ``prepend``, and ``append`` may be earlier results. Integer and bool outputs are exact: their bounds and normal
    answer are the reference's, or, where the input is an earlier result's, the chain's (for integers under wrap, each
    step wrapped in the output's format; ``logical_xor`` of the two views for bools). Proof: ``proofs/diff.md``.
    """
    n = operator.index(n)
    if n < 1:
        raise ValueError(f"diff's order n must be at least 1, got {n}")
    X, axis, _ = _diff_joined(x, axis, prepend, append)
    sources = (operand(x), None if prepend is None else operand(prepend), None if append is None else operand(append))
    fmt = X.array.dtype
    ax = _Axis(X.array.shape, axis)
    length = max(ax.length - n, 0)
    out_shape = ax.resized(length)

    def backward(grad, **options):
        return _diff_backward(sources[0], grad, n, axis, prepend=sources[1], append=sources[2], **options)

    if fmt.kind == "bool":
        reference = _bool_diff(X, ax, n, out_shape, dtype, backward)
        out = bool_
    else:
        out = output_format(dtype, fmt)
        options = encode_options(out, rounding, overflow)  # the arguments, checked before any element is read

    def step(V: Operand, axis_of: _Axis, last: bool) -> Result:
        # one difference of two views of the step before: the one leaving out the first element less the one leaving out the last
        size = axis_of.length - 1
        shape = axis_of.resized(max(size, 0))
        hi, lo = (V.take(axis_of.window(start, max(size, 0)), shape) for start in (1, 0))
        if out.kind == "bool":
            from .logical import logical_xor

            return logical_xor(hi, lo, workers=workers)
        if last:
            return subtract(hi, lo, dtype=out, rounding=rounding, overflow=overflow, workers=workers)
        if out.kind == "int":
            # an integer step wraps in the output's format, so the chain's output is the reference's exact sum, wrapped
            return subtract(hi, lo, dtype=out, workers=workers)
        return subtract(hi, lo, workers=workers)

    def chain():
        V, axis_of, steps = X, ax, []
        for j in range(n):
            steps.append(step(V, axis_of, j == n - 1))
            V, axis_of = operand(steps[-1]), _Axis(steps[-1]._single().shape, axis)
        return _stepped(steps)

    if fmt.kind == "bool":
        # an earlier result's bools take their bounds and normal answer from the chain of exclusive ors
        if not X.uncertain:
            return reference
        return chained("diff", "output", reference._single(), reference.exact, chain, backward, guarantee="exact")
    if n == 1:
        return renamed(step(X, ax, True), "diff", backward)
    coefficients = _binomials(n)
    positions = ax.window(0, length, n + 1)
    if n <= _INT64_ORDER:
        reference = _combination("diff", X, positions, n + 1, coefficients, out, rounding, overflow, fmt, out_shape, True, workers, "output")
    else:
        reference = _exact_combination("diff", X, positions, n + 1, coefficients, out, rounding, overflow, out_shape, "output")
    if out.kind == "int":
        # an earlier result's integers under wrap take their bounds and normal answer from the chain of subtractions,
        # which wrapping makes the reference's model
        if X.uncertain and options["overflow"] == "wrap":
            return chained("diff", "output", reference._single(), reference.exact, chain, backward, guarantee="exact")
        if X.uncertain and n > _INT64_ORDER:
            # past order 66 under saturate or error: the exact sum over the stored integers' ranges, the rule applied once
            return _integer_combination_over_ranges(X, positions, n + 1, coefficients, reference, out, rounding, overflow, out_shape, backward)
        return renamed(reference, "diff", backward)
    rounded, exact = _nested_zero_signs("diff", X, ax, n, reference._single(), reference.exact, rounding, overflow)
    return chained("diff", "output", rounded, exact, chain, backward)


def _integer_combination_over_ranges(X: Operand, positions, terms: int, coefficients: list, reference: Result, out: Format, rounding, overflow,
                                     out_shape: tuple, backward) -> Result:
    """An integer ``_exact_combination`` of an earlier result under saturate or error: each output's exact sum
    c_0 x_0 + ... over the stored integers' ranges runs from the sum of each term's least value (c lo for c > 0, c hi
    for c < 0) to the sum of its greatest, then the rule applied once (an implementation that raises gives no value
    past the range); ``normal()`` is the combination at the input's normal values."""
    from ..result import Bounds

    rounded = reference._single()
    count = math.prod(out_shape)

    def tolerance(compute, ulps, flush, standard, workers=None):
        found = X.bounds(compute, ulps, flush, standard, workers)
        values = X.array.values()
        lo, hi = (values, values) if found is None else (found.low.values(), found.high.values())
        lows, highs, radii = [], [], []
        for o, r in zip(range(count), rounded.values()):
            picked = positions[o * terms : (o + 1) * terms]
            least = sum(c * (lo[p] if c > 0 else hi[p]) for c, p in zip(coefficients, picked))
            most = sum(c * (hi[p] if c > 0 else lo[p]) for c, p in zip(coefficients, picked))
            a, b = min(max(least, out.min_value), out.max_value), min(max(most, out.min_value), out.max_value)
            lows.append(a)
            highs.append(b)
            far = max(r - a, b - r)
            radius = float(far)
            radii.append(math.nextafter(radius, math.inf) if radius < far else radius)
        return {"output": Bounds(Array.from_values(float64, out_shape, radii), Array.from_values(out, out_shape, lows),
                                 Array.from_values(out, out_shape, highs), Array.zeros(uint8, out_shape))}

    def normal(compute, flush, workers=None):
        at = Operand(X.normal(compute, flush, workers))
        return {"output": _exact_combination("diff", at, positions, terms, coefficients, out, rounding, overflow, out_shape, "output")._single()}

    return Result("diff", "exact", {"output": rounded}, {"output": reference.exact}, tolerance, backward, normal)


def _stepped(steps: list) -> Result:
    """The last of ``steps``, results each read by the next, with its bounds and normal answer found step by step: each
    step's are computed and kept before the next step reads them, so a query's depth does not grow with the steps."""
    last = steps[-1]
    (name,) = last._rounded

    def tolerance(compute, ulps, flush, standard, workers=None):
        for s in steps:
            found = s._bounds_dict(compute, ulps, flush, standard, workers)
        return found

    def normal(compute, flush, workers=None):
        for s in steps:
            found = s._normal_dict(compute, flush, workers)
        return found

    return Result(last.op, last.guarantee, last._rounded, {name: last._exact_entry(name)}, tolerance, None, normal)


def _bool_diff(X: Operand, ax: _Axis, n: int, out_shape: tuple, dtype, backward) -> Result:
    """diff of bools: the exclusive or of neighbours, n times (``logical_xor`` of two views), exact."""
    from ..exact import ExactArray, exact_entry
    from ..result import exact_bounds

    if dtype is not None and get_format(dtype) != bool_:
        raise TypeError(f"diff of bools gives bools, not {get_format(dtype).name}")
    values = [bool(v) for v in X.array.values()]
    length = ax.length
    for _ in range(n):
        if length <= 0:
            break
        values = [values[(r * length + i + 1) * ax.post + c] != values[(r * length + i) * ax.post + c]
                  for r in range(ax.pre) for i in range(length - 1) for c in range(ax.post)]
        length -= 1
    rounded = Array.from_values(bool_, out_shape, values)
    exact = ExactArray(out_shape, 1, [exact_entry(int(v)) for v in values])

    def tolerance(compute, ulps, flush, standard, workers=None):
        return {"output": exact_bounds(rounded)}

    def normal(compute, flush, workers=None):
        return {"output": rounded}

    return Result("diff", "exact", {"output": rounded}, {"output": exact}, tolerance, backward, normal)


@ieee
def _diff_backward(x, grad, n: int = 1, axis: int = -1, *, prepend=None, append=None, dtype: Format | str | None = None,
                   rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradient of ``diff(x, n, axis, prepend=prepend, append=append)`` for the output gradient ``grad``.

    At position ``j`` of the joined array the gradient is the sum over the outputs ``i`` with ``0 <= j - i <= n`` of
    ``c_(j - i) grad_i``, the forward's coefficients with the pattern transposed; ``grad_x`` is that at ``x``'s
    positions, in its shape and dtype: each element the exact sum rounded once (past order 66 formed in Python, as the
    forward's is; a complex input raises ValueError there). ``tolerance()`` bounds PyTorch's autograd chain, n
    first-order backwards, each one ``subtract`` of two zero-padded views of the gradient of the step after it, to the
    length that step's forward read, measured from this reference and widened to hold it. Integer and bool inputs have
    no gradient. ``grad`` must have the output's shape.
    """
    n = operator.index(n)
    if n < 1:
        raise ValueError(f"diff's order n must be at least 1, got {n}")
    X, axis, own = _diff_joined(x, axis, prepend, append)
    fmt = X.array.dtype
    if fmt.kind not in ("float", "complex"):
        raise TypeError(f"diff backward needs floating-point or complex inputs, got {fmt.name}")
    ax = _Axis(X.array.shape, axis)
    length = max(ax.length - n, 0)
    G = grad_operand("diff", grad, ax.resized(length), fmt)
    out = output_format(dtype, operand(x).array.dtype)
    encode_options(out, rounding, overflow)  # the arguments, checked before any element is read
    zero = Operand(Array.zeros(G.array.dtype, (1,)))
    # the gradient padded with n zeros on each side along the axis: position j - t + n of the padded array is grad_(j - t)
    g_axis = _Axis(G.array.shape, axis)
    padded_axis = _Axis(ax.resized(length + 2 * n), axis)
    padded = concatenated(G, zero).take(g_axis.padded(n, n, G.array.size), padded_axis.shape)
    sizes = [ax.pre, ax.length, ax.post, n + 1]
    strides = [padded_axis.length * ax.post, ax.post, 1, -ax.post]
    positions = _native.strided_positions(sizes, strides, n * ax.post)
    if n <= _INT64_ORDER:
        full = _combination("diff.backward", padded, positions, n + 1, _binomials(n), out, rounding, overflow, G.array.dtype, ax.shape, False,
                            workers, "g")
    else:
        full = _exact_combination("diff.backward", padded, positions, n + 1, _binomials(n), out, rounding, overflow, ax.shape, "g")
    if own is not None:
        full = full._view(own, operand(x).array.shape, None)
    rounded, exact = full._single(), full.exact
    # the axis's length before each forward step: a step from length L leaves max(L - 1, 0)
    lengths = [ax.length]
    for _ in range(n):
        lengths.append(max(lengths[-1] - 1, 0))

    def chain():
        V, axis_of, steps = G, g_axis, []
        for j in range(n):
            # one first-order backward, to the length its forward step read: grad_(k - 1) - grad_k along the axis, each
            # missing term a zero; a forward step from an empty axis has an empty gradient
            shape = axis_of.resized(lengths[n - 1 - j])
            if lengths[n - 1 - j]:
                pool = concatenated(V, zero)
                hi = pool.take(axis_of.padded(1, 0, V.array.size), shape)
                lo = pool.take(axis_of.padded(0, 1, V.array.size), shape)
            else:
                hi = lo = V.take([], shape)
            last = j == n - 1
            steps.append(subtract(hi, lo, dtype=out if last else None, rounding=rounding if last else Rounding.NEAREST_EVEN,
                                  overflow=overflow if last else None, workers=workers))
            V, axis_of = operand(steps[-1]), _Axis(shape, axis)
        found = _stepped(steps)
        return found if own is None else found._view(own, operand(x).array.shape, None)

    return combined("diff.backward", {"grad_x": chained("diff.backward", "g", rounded, exact, chain)})


diff.backward = _diff_backward
