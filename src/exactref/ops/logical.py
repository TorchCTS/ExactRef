"""The logical operations and ``where`` (categories ``logical.boolean`` and ``logical.selection``).

``logical_and``, ``logical_or``, ``logical_xor``, and ``logical_not`` combine their operands' truth values (x != 0:
an infinity and NaN are true, both zeros false) into a bool; ``where`` copies the chosen operand's element. Nothing is
rounded, so with exact operands of one format the tolerance is 0. An earlier result is read as "false", "true", or
"either", and the bounds are the range of the truth table, or for ``where`` the hull of both branches where the
condition may be either (``proofs/logical.md``). ``csrc/image.c`` computes every element (``ops/_image.py``).
"""

from __future__ import annotations

import math

from .. import _native
from .._array import Array
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..formats import Format, Rounding, bool_, float32, int64
from ..result import Result
from ..values import ComplexValue, FloatValue
from . import _image as im
from ._operands import Operand, broadcast_to, exact_scalar, grad_operand, holds, integer_promotion, operand, promoted_format, scalar_operand, stacked
from ._product_core import combined
from ._shapes import broadcast_shapes
from .comparison import SCALARS, _appended, exact_operands

for _key in ("logical_and", "logical_or", "logical_xor", "logical_not"):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=("no backward: the result is a bool",)))
register(
    OpSpec(
        "where",
        boundaries={"scalar": Uses("convert_float_format", "a scalar branch, or a branch the output format does not hold, in the output's format")},
        guarantee="exact",
        limitations=("the condition is a bool array or result", "an integer branch beside a floating-point one is rounded once where it is chosen",
                     "integer and complex branches together are not supported"),
    )
)
register(
    OpSpec(
        "where.backward",
        boundaries={
            "grad_x": Uses("sum", "grad where the condition is true, summed over x's broadcast copies, in x's format"),
            "grad_y": Uses("sum", "grad where the condition is false, summed over y's broadcast copies, in y's format"),
        },
        guarantee="correctly_rounded",
        limitations=(NO_INTEGER_GRADIENT, "no gradient for a scalar branch, nor for a real branch beside a complex one"),
    )
)


def _logical(op: str, code: int, xs, workers) -> Result:
    found, base, shape = exact_operands(op, xs, selecting=False)
    return im.apply(op, code, found, bool_, shape, base=base, workers=workers)


_LOGICAL_DOC = """
    The operands broadcast (NumPy rules); each may be an array or an earlier result of a
    floating-point, integer, or bool format, or a Python scalar. The truth value of an
    element is x != 0: +0 and -0 are false, and every other value, an infinity and NaN
    included, is true. Nothing is rounded, so with exact operands the tolerance is 0. An
    earlier result is "true" where its bounds exclude 0, "false" where they are the one
    point 0 with no infinity or NaN allowed, and "either" elsewhere, and the bounds are the
    range of the truth table over those readings. An array of shape () beside one with
    dimensions is converted as PyTorch converts it (``comparison.equal``'s rule): an integer
    one with wrap, and a floating-point one of a format the tensor's does not hold is true
    or false by its value and by its reading in that format. With ``flush_to_zero`` a value
    below the read threshold may be read as a zero. The result is a bool and has no backward
    (``proofs/logical.md``).
    """


@ieee
def logical_and(x, y, *, workers: int | None = None) -> Result:
    """Elementwise: whether both truth values are true, a bool."""
    return _logical("logical_and", im.AND, (x, y), workers)


@ieee
def logical_or(x, y, *, workers: int | None = None) -> Result:
    """Elementwise: whether either truth value is true, a bool."""
    return _logical("logical_or", im.OR, (x, y), workers)


@ieee
def logical_xor(x, y, *, workers: int | None = None) -> Result:
    """Elementwise: whether exactly one truth value is true, a bool."""
    return _logical("logical_xor", im.XOR, (x, y), workers)


@ieee
def logical_not(x, *, workers: int | None = None) -> Result:
    """Elementwise: whether the truth value is false, a bool."""
    return _logical("logical_not", im.NOT, (x,), workers)


def _scalar_kind(v) -> str:
    return "complex" if isinstance(v, ComplexValue) else "float" if isinstance(v, FloatValue) else "int"


def _branch_format(op: str, sources: list) -> Format:
    """The output format of ``where`` for its branches (operands, and exact scalars), as PyTorch promotes them: the
    arrays with dimensions (all arrays where none has dimensions) by ``promoted_format``, integer and bool arrays beside
    a floating-point one in that format; complex arrays with the narrowest complex format whose parts hold every
    branch's values; scalars by their kind only, a float beside bool or integer arrays giving float32, an integer
    beside bool arrays int64; two scalars int64 for two integers or a bool and an integer, bool for two bools, and
    float32 where one is a float."""
    from .elementwise import _complex_of

    arrays = [s for s in sources if isinstance(s, Operand)]
    values = [s for s in sources if not isinstance(s, Operand)]
    kinds = {_scalar_kind(v) for v in values}
    if not arrays:
        if "complex" in kinds:
            raise TypeError(f"{op}: two scalar branches give no complex format; pass an array")
        if "float" in kinds:
            return float32
        return bool_ if all(isinstance(v, bool) for v in values) else int64
    lead = [X.array.dtype for X in arrays if X.array.ndim] or [X.array.dtype for X in arrays]
    lead_kinds = {f.kind for f in lead}
    if "complex" in lead_kinds:
        if lead_kinds - {"complex", "float"}:
            raise TypeError(f"{op}: an integer or bool branch beside a complex one is not supported; convert it first")
        return _complex_of(promoted_format([f.component if f.kind == "complex" else f for f in lead]))
    if "float" in lead_kinds:
        return promoted_format([f for f in lead if f.kind == "float"])
    others = [X.array.dtype for X in arrays if X.array.dtype.kind in ("float", "complex")]
    if others or "complex" in kinds:
        if "complex" in kinds or any(f.kind == "complex" for f in others):
            raise TypeError(f"{op}: an integer or bool branch beside a complex one is not supported; convert it first")
        return integer_promotion(op, others)
    if "float" in kinds:
        return float32
    if "int" in lead_kinds:
        return promoted_format([f for f in lead if f.kind == "int"])
    ints = [X.array.dtype for X in arrays if X.array.dtype.kind == "int"]
    if ints:
        return promoted_format(ints)  # integer arrays of shape () beside bool ones with dimensions
    return bool_ if all(isinstance(v, bool) for v in values) else int64


def _scalar_branch(op: str, v, out: Format, workers) -> Operand:
    """A scalar branch in the output format: an integer or bool one beside integer or bool branches exactly, a value
    the format must hold (ValueError otherwise); else ``convert_float_format`` of the number (``foundations.md``, A
    scalar that is the result)."""
    if out.kind in ("int", "bool"):
        n = int(v)
        if not (out.min_value <= n <= out.max_value if out.kind == "int" else n in (0, 1)):
            raise ValueError(f"{op}: the scalar branch {n} is not a value of {out.name}")
        return Operand(Array.from_values(out, (), [n if out.kind == "int" else bool(n)]))
    if out.kind == "complex":
        from .conversion import convert_float_format

        value = v if isinstance(v, ComplexValue) else ComplexValue(_real_value(v), FloatValue.zero())
        return operand(convert_float_format(scalar_operand([value], "complex", (), out).array, out, workers=workers))
    from .views import _converted

    return operand(_converted(v, out, Rounding.NEAREST_EVEN, None, workers).reshape(()))


def _real_value(v) -> FloatValue:
    return v if isinstance(v, FloatValue) else scalar_operand([v], "float", (), float32).array.value(())


def _branch(op: str, X: Operand, out: Format, workers) -> Operand:
    """An array branch in the output format: as it is where the output holds it or reads it (an integer or bool
    beside a floating-point output, read as ``foundations.md``'s Integers read in a floating-point format), a real
    branch beside complex ones as its value plus 0i, and otherwise ``convert_float_format`` of it."""
    fmt = X.array.dtype
    if out.kind == "complex":
        if fmt.kind == "complex":
            return X if holds(out, fmt) else _convert(X, out, workers)
        if fmt.kind != "float":
            raise TypeError(f"{op}: an integer or bool branch beside a complex one is not supported; convert it first")
        return X if holds(out.component, fmt) else _convert(X, out.component, workers)
    if fmt.kind in ("int", "bool") or holds(out, fmt):
        return X
    return _convert(X, out, workers)


def _convert(X: Operand, out: Format, workers) -> Operand:
    from .conversion import convert_float_format

    return operand(convert_float_format(X, out, workers=workers))


def _sources(x, y) -> list:
    """``where``'s branches: arrays and earlier results as operands, scalars as exact values (a bool kept a bool)."""
    return [v if isinstance(v, bool) else exact_scalar(v) if isinstance(v, SCALARS) else operand(v) for v in (x, y)]


def _condition(op: str, c) -> Operand:
    if isinstance(c, SCALARS):
        raise TypeError(f"{op}: the condition must be a bool array or result")
    C = operand(c)
    if C.array.dtype.kind != "bool":
        raise TypeError(f"{op}: the condition must be bool, got {C.array.dtype.name}")
    return C


def _where_parts(op: str, C: Operand, branches: list, out: Format, shape: tuple) -> tuple[Operand, list[Operand]]:
    """The condition and the branches of a complex ``where`` as real operands of ``shape + (2,)``: each element's real
    and imaginary parts in turn, the condition read for both, and a real branch's imaginary part an exact +0."""
    n = math.prod(shape)
    pairs = _native.strided_positions((n, 2), (1, 0))  # element i's condition for both of its parts
    C2 = broadcast_to(C, shape).take(pairs, shape + (2,))
    found = []
    for X in branches:
        X = broadcast_to(X, shape)
        if X.array.dtype.kind == "complex":
            found.append(X.as_real())
        else:
            found.append(stacked([X, Operand(Array.zeros(X.array.dtype, shape))], shape + (2,)))
    return C2, found


@ieee
def where(condition, x, y, *, workers: int | None = None) -> Result:
    """``x`` where the bool ``condition`` is true, else ``y``, elementwise with broadcasting (NumPy rules).

    The chosen element is copied: a zero keeps its sign, an infinity stays one, a NaN stays
    NaN, and a NaN in the branch not chosen does not reach the output. A complex branch is
    copied part by part, and a real one beside it has the imaginary part +0. The branches
    promote as in PyTorch: arrays with dimensions (all arrays where none has dimensions)
    to the narrowest format that holds them all, an integer or bool array beside a
    floating-point one to that format, read as its exact value with the radius of its
    conversion in the bounds (``proofs/foundations.md``, Integers read in a floating-point
    format), and rounded once where it is chosen and the format does not hold it. A Python
    scalar branch takes part by its kind only: beside a floating-point or complex array it
    is ``convert_float_format`` of the number into that array's format, with that
    operation's tolerance, as is an array of shape () that format does not hold; a float
    scalar beside bool or integer arrays gives float32; an integer or bool scalar beside
    integer arrays is exact and must be a value of their format (ValueError otherwise);
    beside bool arrays an integer scalar gives int64 and a bool scalar bool; two scalar
    branches give int64 for integers, bool for bools, and float32 where one is a float.
    With exact operands of one format the tolerance is 0. With an earlier result as the
    condition, an element that may be either takes the hull of both branches' bounds and
    both their flags; with earlier results as branches the chosen branch's bounds carry
    over (``proofs/logical.md``).

    ``where.backward(condition, x, y, grad)`` gives ``grad_x``, ``grad`` where the condition
    is true and +0 where it is false, and ``grad_y`` the reverse, each summed over the copies
    broadcasting made of its branch and rounded once into that branch's format. A scalar
    branch gets no gradient, nor does the condition.
    """
    C = _condition("where", condition)
    sources = _sources(x, y)
    out = _branch_format("where", sources)
    found = [_scalar_branch("where", s, out, workers) if not isinstance(s, Operand) else _branch("where", s, out, workers) for s in sources]
    shape = broadcast_shapes(C.array.shape, *(X.array.shape for X in found))

    def backward(grad, **options):
        return _where_backward_of(C, sources, grad, **options)

    if out.kind != "complex":
        base = out if out.kind == "float" else found[0].array.dtype
        return im.apply("where", im.WHERE, [C, *found], out, shape, base=base, workers=workers, backward=backward)
    from .elementwise import _as_complex

    C2, branch_parts = _where_parts("where", C, found, out, shape)
    inner = im.apply("where", im.WHERE, [C2, *branch_parts], out.component, shape + (2,), base=out.component, workers=workers)
    return _as_complex("where", inner, out, shape, "output", backward)


def _where_backward_of(C: Operand, sources: list, grad, *, workers: int | None = None) -> Result:
    """``where``'s gradients for its condition ``C`` and branches ``sources`` (operands, and exact scalars)."""
    out = _branch_format("where", sources)
    arrays = [s for s in sources if isinstance(s, Operand)]
    if not arrays:
        raise TypeError("where backward: two scalar branches have no gradient")
    found = [_scalar_branch("where", s, out, workers) if not isinstance(s, Operand) else _branch("where", s, out, workers) for s in sources]
    shape = broadcast_shapes(C.array.shape, *(X.array.shape for X in found))
    G = grad_operand("where", grad, shape, out, operands=arrays)
    gradients = {}
    for which, (name, source) in enumerate((("grad_x", sources[0]), ("grad_y", sources[1])), start=1):
        if not isinstance(source, Operand):
            continue
        target = source.array
        if out.kind != "complex":
            gradients[name] = im.gradient("where.backward", im.WHERE, which, [C, *found], G, target.shape, shape, base=out, out=target.dtype,
                                          workers=workers)
            continue
        from .elementwise import _as_complex

        C2, branch_parts = _where_parts("where", C, found, out, shape)
        inner = im.gradient("where.backward", im.WHERE, which, [C2, *branch_parts], G.as_real(), target.shape + (2,), shape + (2,),
                            base=out.component, out=target.dtype.component, workers=workers)
        gradients[name] = _as_complex("where.backward", inner, target.dtype, target.shape, "g")
    return combined("where.backward", gradients)


@ieee
def _where_backward(condition, x, y, grad, *, workers: int | None = None) -> Result:
    """Gradients of ``where(condition, x, y)`` for the output gradient ``grad`` (see ``where``)."""
    C = _condition("where", condition)
    sources = _sources(x, y)
    return _where_backward_of(C, sources, grad, workers=workers)


where.backward = _where_backward


_appended((logical_and, logical_or, logical_xor, logical_not), _LOGICAL_DOC)

__all__ = ["logical_and", "logical_or", "logical_xor", "logical_not", "where"]
