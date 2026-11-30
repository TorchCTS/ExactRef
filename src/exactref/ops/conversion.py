"""``convert_float_format`` (category ``foundations.conversion``).

A proxy of ``multiply`` by 1: each element is its own exact value rounded once to the target
format, and a correctly rounding conversion has no freedom, so the tolerance is 0 for exact
inputs (``proofs/convert_float_format.md``).
"""

from __future__ import annotations

from .._fenv import ieee
from ..boundaries import OpSpec, Uses, register
from ..formats import Format, Rounding, get_format
from ..result import Result
from ._operands import grad_operand, operand
from ._product_core import combined
from .elementwise import _inputs, _multiply_result

register(
    OpSpec(
        "convert_float_format",
        boundaries={"round": Uses("multiply", "x * 1: one rounding to the target format")},
        guarantee="correctly_rounded",
        limitations=("floating-point to floating-point and complex to complex; other conversions are asarray's",),
    )
)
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
    return _multiply_result(_inputs(op, X, 1, dtype=out, rounding=rounding, overflow=overflow), rounding, overflow, workers, backward, op=op)


@ieee
def convert_float_format(x, dtype: Format | str, *, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                         workers: int | None = None) -> Result:
    """``x`` in the format ``dtype``: each element's exact value rounded once.

    Floating-point formats convert to floating-point ones and complex to complex, each part
    on its own. It is ``multiply(x, 1, dtype=dtype)`` under its own name (a proxy). A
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

__all__ = ["convert_float_format"]
