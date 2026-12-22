"""The conversions between formats (category ``foundations.conversion``).

``convert_float_format`` and ``int_to_float`` are proxies of ``multiply`` by 1: each element is its own exact value
rounded once to the target format, and a correctly rounding conversion has no freedom, so the tolerance is 0 for
exact inputs (``proofs/convert_float_format.md``, ``proofs/conversion_integer.md``); a complex value converts part by
part. ``bool_conversion`` and ``int_to_int`` give exact values, computed by ``csrc/image.c`` (``ops/_image.py``).
"""

from __future__ import annotations

from .._array import Array
from .._fenv import ieee
from ..boundaries import OpSpec, Uses, register
from ..formats import Format, Rounding, bool_, get_format, uint8
from ..result import Result
from . import _image as im
from ._operands import Operand, broadcast_to, grad_operand, operand, scalar_operand, stacked
from ._product_core import combined
from .elementwise import _as_complex, _inputs, _multiply_result

register(
    OpSpec(
        "convert_float_format",
        boundaries={"round": Uses("multiply", "x * 1: one rounding to the target format")},
        guarantee="correctly_rounded",
        limitations=("floating-point to floating-point and complex to complex; integers and bools are int_to_float's, int_to_int's, and "
                     "bool_conversion's",),
    )
)
register(
    OpSpec(
        "int_to_float",
        boundaries={"round": Uses("multiply", "n * 1: one rounding to the target format")},
        guarantee="correctly_rounded",
        limitations=("integer and bool inputs to floating-point formats",),
    )
)
for _key, _limitation in (("bool_conversion", "to bool from any format, and from bool to any format"), ("int_to_int", "integer and bool inputs")):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=(_limitation, "no backward: integer and bool inputs have no gradient")))
register(
    OpSpec(
        "convert_float_format.backward",
        boundaries={"grad_x": Uses("multiply", "grad * 1: one rounding to x's format")},
        guarantee="correctly_rounded",
    )
)


def _converted(op: str, x, out: Format, rounding, overflow, workers, backward=None) -> Result:
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind not in ("float", "complex") or out.kind != fmt.kind:
        raise TypeError(f"convert_float_format converts floating-point to floating-point and complex to complex, not {fmt.name} to {out.name}")
    if fmt.kind == "complex":
        # part by part, each a real x * 1 (a complex product by 1 + 0i would give inf * 0 = NaN in the other part)
        parts = X.as_real()
        inner = _multiply_result(_inputs(op, parts, 1, dtype=out.component, rounding=rounding, overflow=overflow), rounding, overflow, workers, op=op)
        return _as_complex(op, inner, out, X.array.shape, "output", backward)
    return _multiply_result(_inputs(op, X, 1, dtype=out, rounding=rounding, overflow=overflow), rounding, overflow, workers, backward, op=op)


@ieee
def convert_float_format(x, dtype: Format | str, *, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                         workers: int | None = None) -> Result:
    """``x`` in the format ``dtype``: each element's exact value rounded once.

    Floating-point formats convert to floating-point ones and complex to complex, each part
    on its own. A real ``x`` is ``multiply(x, 1, dtype=dtype)`` under its own name (a proxy), and
    a complex one is that product of each part (a complex product by 1 + 0i would turn the
    other part of an infinite one into NaN). A
    conversion is one rounding, so for exact inputs the tolerance is 0: only ``rounded``
    itself is a correct output. ``overflow`` says what a value past the target's range
    becomes (``"saturate"`` clamps it). NaN takes the target format's NaN encoding; a NaN's
    payload is not carried. ``x`` may also be an earlier result, whose values then convert
    within their tolerance.

    A conversion through an intermediate format is two calls: PyTorch converts float64 to
    bfloat16 and to the float8 formats through float32, which is
    ``convert_float_format(convert_float_format(x, "float32"), dtype)``. Past a float8
    format's range PyTorch does not follow the format's own rule: it clamps to
    float8_e4m3fn's largest value (``overflow="saturate"``) and gives NaN in
    float8_e4m3fnuz and float8_e5m2fnuz (``overflow="nan"``).
    """
    source = operand(x)

    def backward(grad, **options):
        return _convert_backward(source, grad, **options)

    return _converted("convert_float_format", source, get_format(dtype), rounding, overflow, workers, backward)


@ieee
def _convert_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                      workers: int | None = None) -> Result:
    """Gradient of ``convert_float_format(x, ...)`` for the output gradient ``grad``.

    ``grad_x`` is ``grad`` converted to ``x``'s format (or ``dtype``): each element rounded
    once. ``grad`` must have ``x``'s shape and kind.
    """
    X = operand(x)
    fmt = X.array.dtype
    if fmt.kind not in ("float", "complex"):
        raise TypeError(f"convert_float_format backward needs floating-point or complex inputs, got {fmt.name}")
    G = grad_operand("convert_float_format", grad, X.array.shape, fmt)
    out = fmt if dtype is None else get_format(dtype)
    return combined("convert_float_format.backward", {"grad_x": _converted("convert_float_format.backward", G, out, rounding, overflow, workers)})


convert_float_format.backward = _convert_backward


def _integers(op: str, n) -> Operand:
    """An integer or bool input as integers: a bool as 0 and 1 in uint8 (``int_to_int``)."""
    N = operand(n)
    kind = N.array.dtype.kind
    if kind == "int":
        return N
    if kind != "bool":
        raise TypeError(f"{op} converts integers and bools, got {N.array.dtype.name}")
    found = int_to_int(N, uint8)
    return operand(found) if N.uncertain else Operand(found.rounded)


@ieee
def int_to_float(n, dtype: Format | str, *, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                 workers: int | None = None) -> Result:
    """The integers ``n`` in the floating-point format ``dtype``: each exact integer rounded once.

    ``n`` is an array or an earlier result of an integer format, or of bool (0 and 1). An
    integer of magnitude at most 2**p (p the format's precision) within its range converts
    with no rounding; a larger one is rounded in ``rounding`` (to nearest even by default),
    and one past the largest value follows ``overflow`` (an infinity by IEEE 754: float16
    65520 is, while 65519 rounds to 65504). It is the one-term product ``n * 1`` of
    ``multiply`` (a proxy), so ``tolerance()`` budgets the integer rounded in the compute
    format and then into ``dtype``: for an output narrower than float32 the compute format
    is float32, which covers PyTorch's conversion through float32 into bfloat16 as well as
    a direct one. An earlier integer result's bounds run from the conversions of its lower
    bound to those of its upper one. It has no backward (``proofs/conversion_integer.md``).
    """
    N = _integers("int_to_float", n)
    out = get_format(dtype)
    if out.kind != "float":
        raise TypeError(f"int_to_float converts to a floating-point format, not {out.name}")
    shape = N.array.shape
    one = broadcast_to(scalar_operand([1], "float", (), out), shape)
    return _multiply_result(((N, one), out, out, shape), rounding, overflow, workers, op="int_to_float")


@ieee
def int_to_int(n, dtype: Format | str, *, overflow: str | None = None, workers: int | None = None) -> Result:
    """The integers ``n`` in the integer format ``dtype``: each where the format holds it, and
    past its range by ``overflow``: ``"wrap"`` (the default, as PyTorch, NumPy, and C++20
    convert), the value congruent to n modulo 2**w; ``"saturate"``, the end of the range
    nearest n; ``"error"``, OverflowError.

    ``n`` is an array or an earlier result of an integer format, or of bool (0 and 1).
    Integer conversion is exact, so the tolerance is 0. An earlier result's bounds [l, h]
    give the images of l and h, saturated, or clipped to the format's range with
    ``"error"`` (an element raises where its stored value lies outside the format), and
    under wrap where l and h lie in one run of 2**w consecutive integers that maps onto the
    format in order, else the format's whole range. It has no backward
    (``proofs/conversion_integer.md``).
    """
    N = operand(n)
    fmt, out = N.array.dtype, get_format(dtype)
    if fmt.kind not in ("int", "bool") or out.kind != "int":
        raise TypeError(f"int_to_int converts integers and bools to an integer format, not {fmt.name} to {out.name}")
    return im.apply("int_to_int", im.IDENTITY, [N], out, N.array.shape, base=fmt, overflow=overflow, workers=workers)


@ieee
def bool_conversion(x, dtype: Format | str = bool_, *, workers: int | None = None) -> Result:
    """``x`` to bool, or a bool ``x`` to the format ``dtype``.

    To bool (``dtype`` bool, the default), each element is its truth value, x != 0: +0, -0,
    and the integer 0 are false, and every other value, an infinity and NaN included, is
    true; a complex x is true where either part is not 0. From bool, false is 0 and true is
    1 in ``dtype`` (+0 and 1 in a floating-point format, with an imaginary part +0 in a
    complex one). ``x`` is an array or an earlier result; nothing is rounded, so with exact
    inputs the tolerance is 0. To bool, an earlier result is "true" where its bounds exclude
    0, "false" where they are the one point 0 with no infinity or NaN allowed, and "either"
    elsewhere; from bool, a bool that may be either gives the bounds 0 to 1. With
    ``flush_to_zero`` a value below the read threshold may be read as a zero. It has no
    backward (``proofs/conversion_integer.md``).
    """
    from .comparison import combine, parts

    X = operand(x)
    fmt, out, shape = X.array.dtype, get_format(dtype), X.array.shape
    if out.kind == "bool":
        if fmt.kind != "complex":
            return im.apply("bool_conversion", im.TRUTH, [X], bool_, shape, base=fmt, workers=workers)
        re, imag = (im.apply("bool_conversion", im.TRUTH, [P], bool_, shape, base=fmt.component, workers=workers) for P in parts(X))
        return combine("bool_conversion", im.OR, re, imag, shape, workers)
    if fmt.kind != "bool":
        raise TypeError(f"bool_conversion converts to bool, or from bool; {fmt.name} to {out.name} is int_to_float, int_to_int, or "
                        "convert_float_format")
    if out.kind != "complex":
        return im.apply("bool_conversion", im.IDENTITY, [X], out, shape, base=bool_, workers=workers)
    false = Operand(Array.zeros(bool_, shape))
    inner = im.apply("bool_conversion", im.IDENTITY, [stacked([X, false], shape + (2,))], out.component, shape + (2,), base=bool_, workers=workers)
    return _as_complex("bool_conversion", inner, out, shape, "output")


__all__ = ["convert_float_format", "int_to_float", "int_to_int", "bool_conversion"]
