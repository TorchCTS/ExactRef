"""``negative`` (category ``arithmetic.basic``), ``abs``, ``sign``, ``copysign`` and ``heaviside``
(``arithmetic.sign``), and ``signbit`` (``comparison.classification``).

Each reads or changes the sign of each element, so its reference is the value itself with nothing rounded
(``proofs/sign.md``): with exact inputs the tolerance is 0, and with an earlier result as input the bounds are the
exact image of each element's box (``proofs/foundations.md``, Lemma Im), with the zero readings of a flush. A real
``negative`` is the proxy ``multiply(x, -1)``; a complex one is negated part by part. The gradients are a mask or a
factor of 1, -1, or 0 times ``grad``, with PyTorch's values where the derivative does not exist.
"""

from __future__ import annotations

from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..formats import Format, Rounding, bool_
from ..result import Result
from . import _image
from ._operands import grad_operand, operand
from ._product_core import combined
from ._rounding import encode_options, output_format
from .elementwise import _as_complex, _inputs, _multiply_backward, _multiply_result, _sources

_NO_BACKWARD = "no backward: the value is a bool, or piecewise constant with a defined value at its step (PyTorch gives none)"

register(OpSpec("negative", boundaries={"product": Uses("multiply", "x * -1 for real x; a complex x negated part by part")}, guarantee="exact"))
register(OpSpec("negative.backward", boundaries={"grad_x": Uses("multiply", "grad * -1; a complex grad negated part by part")}, guarantee="exact",
                limitations=(NO_INTEGER_GRADIENT,)))
for _key in ("abs", "sign", "copysign"):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=("real operands only: a complex abs or sign needs hypot",)
                    if _key != "copysign" else ()))
    register(OpSpec(f"{_key}.backward", boundaries={}, guarantee="exact", limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("heaviside", boundaries={}, guarantee="exact", limitations=("operands of one format, as PyTorch requires", _NO_BACKWARD)))
register(OpSpec("signbit", boundaries={}, guarantee="exact", limitations=(_NO_BACKWARD,)))


def _unary(op: str, code: int, x, dtype, rounding, overflow, workers, backward) -> Result:
    """``code`` on one real operand (an array or an earlier result) in its own format, or ``dtype``."""
    (X,), base, out, shape = _image.inputs(op, [x], dtype=dtype, rounding=rounding, overflow=overflow)
    return _image.apply(op, code, [X], out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers, backward=backward)


@ieee
def negative(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
             workers: int | None = None) -> Result:
    """Elementwise negation: -x, the sign bit flipped (``-(+0)`` is -0, and NaN stays NaN).

    A real ``x`` is the proxy ``multiply(x, -1)``: its reference, tolerance, normal answer, and backward are
    ``multiply``'s, and an integer x follows its overflow rule (wrap by default: the least value of a signed format
    negates to itself, as in PyTorch). A complex ``x`` is negated part by part, each part a sign flip, so ``-(1+0j)`` is
    ``-1-0j``: exact, with each part's bounds the image of its box. ``dtype`` names the output format (default x's).
    Bool inputs raise TypeError. ``x`` may also be an earlier result. Proof: ``proofs/sign.md``.
    """
    (x,) = _sources(x)

    def backward(grad, **options):
        return _negative_backward(x, grad, **options)

    X = operand(x)
    if X.array.dtype.kind == "complex":
        component = X.array.dtype.component
        out = output_format(dtype, X.array.dtype)
        encode_options(out.component, rounding, overflow)
        shape = X.array.shape
        inner = _image.apply("negative", _image.NEGATIVE, [X.as_real()], out.component, shape + (2,), base=component, rounding=rounding,
                             overflow=overflow, workers=workers)
        return _as_complex("negative", inner, out, shape, "output", backward)
    inputs = _inputs("negative", x, -1, dtype=dtype, rounding=rounding, overflow=overflow)
    return _multiply_result(inputs, rounding, overflow, workers, backward, op="negative")


@ieee
def _negative_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                       workers: int | None = None) -> Result:
    """Gradient of ``negative(x)`` for the output gradient ``grad``: ``-grad``, exact (``multiply``'s backward with the
    scalar -1 for a real x; each part negated for a complex x). ``grad`` must have x's shape."""
    (x,) = _sources(x)
    X = operand(x)
    if X.array.dtype.kind != "complex":
        return combined("negative.backward", {"grad_x": _multiply_backward(x, -1, grad, dtype=dtype, rounding=rounding, overflow=overflow,
                                                                           workers=workers)["grad_x"]})
    shape = X.array.shape
    G = grad_operand("negative", grad, shape, X.array.dtype, operands=(X,))
    out = output_format(dtype, X.array.dtype)
    inner = _image.apply("negative.backward", _image.NEGATIVE, [G.as_real()], out.component, shape + (2,), base=out.component, rounding=rounding,
                         overflow=overflow, workers=workers)
    return combined("negative.backward", {"grad_x": _as_complex("negative.backward", inner, out, shape, "g")})


negative.backward = _negative_backward


@ieee
def abs(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
        workers: int | None = None) -> Result:
    """Elementwise absolute value |x|: the sign bit cleared (``abs(-0.0)`` is +0, ``abs(-inf)`` +inf, NaN stays NaN).

    Exact: the tolerance is 0 for exact inputs, and for an earlier result each element's bounds are its box's image,
    0 to the larger end where the box holds 0. An integer x takes the format's overflow rule at its least value (wrap
    by default, which returns that value, as PyTorch does). Real inputs only: complex and bool inputs raise TypeError.
    ``x`` may also be an earlier result. Proof: ``proofs/sign.md``.
    """

    def backward(grad, **options):
        return _abs_backward(x, grad, **options)

    return _unary("abs", _image.ABS, x, dtype, rounding, overflow, workers, backward)


@ieee
def _abs_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  workers: int | None = None) -> Result:
    """Gradient of ``abs(x)``: ``grad * sign(x)``, PyTorch's product, exact: ``grad * 0`` at a zero or NaN x (a zero of
    grad's sign, NaN for an infinite grad). Proof: ``proofs/sign.md``, Backward."""
    return _image.gradients("abs", _image.ABS, [x], ["grad_x"], grad, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)


abs.backward = _abs_backward


@ieee
def sign(x, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """Elementwise sign: -1, 0, or 1 in x's format; ``sign(+0)`` and ``sign(-0)`` are +0, ``sign(+-inf)`` is +-1, and
    ``sign(NaN)`` is 0, PyTorch's value on every device.

    Exact; for an earlier result the bounds run over the signs its box allows. Real inputs only: complex and bool
    inputs raise TypeError. Proof: ``proofs/sign.md``.
    """

    def backward(grad, **options):
        return _sign_backward(x, grad, **options)

    return _unary("sign", _image.SIGN, x, dtype, rounding, overflow, workers, backward)


@ieee
def _sign_backward(x, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """Gradient of ``sign(x)``: +0 everywhere, selected (not ``grad`` times 0). Proof: ``proofs/sign.md``, Backward."""
    return _image.gradients("sign", _image.SIGN, [x], ["grad_x"], grad, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)


sign.backward = _sign_backward


@ieee
def copysign(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
             workers: int | None = None) -> Result:
    """Elementwise ``|x|`` with the sign bit of ``y``, with broadcasting: y = -0 counts as negative, and a NaN y gives
    its own sign bit (IEEE 754's copySign); a NaN x gives NaN.

    Operands of different formats promote as ``multiply``'s do (an array of shape () beside one with dimensions taken
    by its value), and integer and bool operands give a floating-point result (float32 for two integer or bool
    operands), each read as converted to that format (a bool as 0 or 1). A Python scalar operand is taken by its
    value. Exact: with an earlier result as input the bounds are |x|'s image with each sign y's box
    allows. Proof: ``proofs/sign.md``.
    """

    def backward(grad, **options):
        return _copysign_backward(x, y, grad, **options)

    (X, Y), base, out, shape = _image.inputs("copysign", [x, y], dtype=dtype, rounding=rounding, overflow=overflow, scalars="exact",
                                             integers="float32", bools=True)
    return _image.apply("copysign", _image.COPYSIGN, [X, Y], out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers,
                        backward=backward)


@ieee
def _copysign_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                       workers: int | None = None) -> Result:
    """Gradients of ``copysign(x, y)``: x receives ``grad`` times 1 where the sign bits of x and y agree and -1 where
    they differ (at x = +-inf too, the derivative's limit), ``grad * 0`` at x = 0 (PyTorch's value), and NaN at a NaN x;
    y receives +0. Each is summed over its operand's broadcast copies. Proof: ``proofs/sign.md``, Backward."""
    return _image.gradients("copysign", _image.COPYSIGN, [x, y], ["grad_x", "grad_y"], grad, dtype=dtype, rounding=rounding, overflow=overflow,
                            workers=workers, scalars="exact", integers="float32", bools=True)


copysign.backward = _copysign_backward


@ieee
def heaviside(x, y, *, workers: int | None = None) -> Result:
    """The Heaviside step with broadcasting: 0 where x < 0, ``y`` where x is a zero of either sign, and 1 where x > 0;
    ``heaviside(NaN, y)`` is 0, PyTorch's value, and a NaN y is returned only where x = 0.

    ``x`` and ``y`` are arrays or earlier results of one real format, floating-point or integer, as PyTorch requires
    (TypeError otherwise); the result is in that format. Exact: for an earlier result the bounds hold each value its
    box allows. It has no backward. Proof: ``proofs/sign.md``.
    """
    X, Y = operand(x), operand(y)
    if X.array.dtype != Y.array.dtype:
        raise TypeError(f"heaviside takes operands of one format, got {X.array.dtype.name} and {Y.array.dtype.name}")
    (X, Y), base, out, shape = _image.inputs("heaviside", [X, Y])
    return _image.apply("heaviside", _image.HEAVISIDE, [X, Y], out, shape, base=base, workers=workers)


@ieee
def signbit(x, *, workers: int | None = None) -> Result:
    """Elementwise sign bit, as a bool array: true for -0, a negative infinity, and a NaN whose sign bit is set; for an
    integer x, ``x < 0``.

    For an earlier result the bounds are bool bounds: true or false where its box lies on one side of 0, either where it
    holds 0 (a stored zero may have either sign) or may be NaN. It has no backward. Proof: ``proofs/sign.md``.
    """
    (X,), base, _, shape = _image.inputs("signbit", [x])
    return _image.apply("signbit", _image.SIGNBIT, [X], bool_, shape, base=base, workers=workers)


__all__ = ["abs", "copysign", "heaviside", "negative", "sign", "signbit"]
