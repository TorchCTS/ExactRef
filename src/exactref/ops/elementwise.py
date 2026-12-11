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

from collections.abc import Sequence
from fractions import Fraction

from .._fenv import ieee
from ..algorithm import Algorithm
from .._array import Array, as_parts_layout
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..convert import asarray
from ..formats import FORMATS, ComplexFormat, FloatFormat, Format, Rounding, _part_format, complex64, float64, get_format
from ..result import Result, check_kind, check_standard, check_ulps
from ..values import ComplexValue, FloatValue
from ._operands import (Operand, _float_value, broadcast_to, concatenated, exact_scalar, folded_operand, grad_operand, holding_format, holds,
                        integer_promotion, integers_in, integers_read_as, is_unit, joint_format, operand, promoted_format, repeated_operand,
                        scalar_operand, stacked, storable)
from ._rounding import compute_format, encode_options, output_format
from ._shapes import broadcast_shapes
from ._product_core import combined, conjugate_scalar, gradient, product, reshaped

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
    bounds, but for an integer one, whose value is the one stored (integer arithmetic is exact).
    The backward is computed from these, so a caller's later change to an input does not reach it."""
    found = tuple(x if isinstance(x, _SCALARS) else operand(x) for x in xs)
    top = max((_KIND_ORDER.get(X.array.dtype.kind, -1) for X in found if not isinstance(X, _SCALARS) and X.array.ndim), default=-1)

    def by_value(X) -> bool:
        kind = X.array.dtype.kind
        return not X.array.ndim and _KIND_ORDER.get(kind, top) < top and (kind == "int" or not X.uncertain)

    return tuple(exact_scalar(X.array) if not isinstance(X, _SCALARS) and by_value(X) else X for X in found)


def _array_sources(*sources) -> list[Operand]:
    """The sources (``_sources``') that are arrays or earlier results, as operands in their own formats: a backward
    checks these, as an integer of shape () may be read as a floating-point scalar."""
    return [operand(s) for s in sources if not isinstance(s, _SCALARS)]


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
        if isinstance(original, _SCALARS):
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
        if isinstance(original, _SCALARS):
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
