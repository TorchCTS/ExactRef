"""``maximum``, ``minimum``, ``fmax``, ``fmin``, and ``clip`` (category ``arithmetic.minmax``) and ``fdim``
(``arithmetic.sign``).

The first five return one of their operands, chosen by a comparison, so the reference is that operand with nothing
rounded (``proofs/minmax.md``): where the operands are zeros of opposite signs it is IEEE 754-2019's value and the
bounds hold both zeros, and ``fmax`` and ``fmin`` return the other operand of a NaN (for a signaling NaN, NaN may be
returned too). A Python scalar operand or bound only selects: the reference uses it as given and the default bounds also
hold its reading in the tensor's format (``held=`` names another reading, a format or a sequence of formats rounded in
turn); where it is the result it has ``convert_float_format``'s bounds. ``fdim`` is C99's: the exact ``x - y`` rounded
once where x > y, with ``subtract``'s model, and +0 where x <= y. With an earlier result as input the bounds are the
exact image of each element's boxes (``proofs/foundations.md``, Lemma Im), with the readings of a flush.
"""

from __future__ import annotations

from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, OpSpec, Uses, register
from ..formats import Format, Rounding
from ..result import Result
from . import _image

_HELD = "a Python scalar is read in the tensor's format by default; held= names another reading"

for _key in ("maximum", "minimum", "fmax", "fmin", "clip"):
    register(OpSpec(_key, boundaries={}, guarantee="exact", limitations=("real and bool operands only: complex operands raise TypeError", _HELD)))
    register(OpSpec(f"{_key}.backward", boundaries={}, guarantee="exact", limitations=(NO_INTEGER_GRADIENT,)))
register(OpSpec("fdim", boundaries={"difference": Uses("subtract", "x - y where x > y, rounded once")}, guarantee="correctly_rounded",
                limitations=("real operands only: bool and complex operands raise TypeError",)))
register(OpSpec("fdim.backward", boundaries={}, guarantee="exact", limitations=(NO_INTEGER_GRADIENT,)))

_CODES = {"maximum": _image.MAXIMUM, "minimum": _image.MINIMUM, "fmax": _image.FMAX, "fmin": _image.FMIN}


def _pair(op: str, x, y, dtype, rounding, overflow, held, workers, backward) -> Result:
    (X, Y), base, out, shape = _image.inputs(op, [x, y], dtype=dtype, rounding=rounding, overflow=overflow, held=held, bools=True)
    return _image.apply(op, _CODES[op], [X, Y], out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers, backward=backward)


def _pair_backward(op: str, x, y, grad, dtype, rounding, overflow, held, workers) -> Result:
    return _image.gradients(op, _CODES[op], [x, y], ["grad_x", "grad_y"], grad, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers,
                            held=held, bools=True)


_PAIR_DOC = """Elementwise {what} of ``x`` and ``y``, with broadcasting.

    {nan} Zeros of opposite signs give {zero} (IEEE 754-2019), and the bounds hold both zeros there.
    Operands are arrays or earlier results of real or bool formats, promoted as PyTorch promotes them (integers and
    bools beside a floating-point operand read in its format, bools beside integers as 0 and 1, two bools a bool; an
    array of shape () beside one with dimensions taken by its value, an integer one of another integer format read in
    that format with wrap, as PyTorch converts a 0-d tensor), or one may be a Python scalar: beside a
    floating-point tensor it only selects, so the reference uses it as given and the default bounds also hold its
    reading in the tensor's format, ``held=`` naming another (a format or a sequence, such as ``("float32",
    "float16")``, rounded in turn), and where it is the result it has ``convert_float_format``'s bounds; beside integers
    it must be an integer of their format, an integer beside bools gives int64, a bool beside bools a bool, and a float
    scalar gives float32. Exact: with exact inputs the tolerance is 0, and for an earlier result each element's bounds
    run from the {what} of the lower ends to that of the upper ends. Proof: ``proofs/minmax.md``.
    """


@ieee
def maximum(x, y, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            workers: int | None = None) -> Result:

    def backward(grad, **options):
        return _maximum_backward(x, y, grad, held=held, **options)

    return _pair("maximum", x, y, dtype, rounding, overflow, held, workers, backward)


@ieee
def minimum(x, y, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
            workers: int | None = None) -> Result:

    def backward(grad, **options):
        return _minimum_backward(x, y, grad, held=held, **options)

    return _pair("minimum", x, y, dtype, rounding, overflow, held, workers, backward)


@ieee
def fmax(x, y, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:

    def backward(grad, **options):
        return _fmax_backward(x, y, grad, held=held, **options)

    return _pair("fmax", x, y, dtype, rounding, overflow, held, workers, backward)


@ieee
def fmin(x, y, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:

    def backward(grad, **options):
        return _fmin_backward(x, y, grad, held=held, **options)

    return _pair("fmin", x, y, dtype, rounding, overflow, held, workers, backward)


maximum.__doc__ = _PAIR_DOC.format(what="maximum", nan="A NaN operand gives NaN.", zero="+0")
minimum.__doc__ = _PAIR_DOC.format(what="minimum", nan="A NaN operand gives NaN.", zero="-0")
fmax.__doc__ = _PAIR_DOC.format(what="maximum", nan="A NaN operand gives the other operand, and NaN only where both are NaN (IEEE 754-2019's "
                                "maximumNumber); beside a signaling NaN the bounds also hold NaN, as some kernels return.", zero="+0")
fmin.__doc__ = _PAIR_DOC.format(what="minimum", nan="A NaN operand gives the other operand, and NaN only where both are NaN (IEEE 754-2019's "
                                "minimumNumber); beside a signaling NaN the bounds also hold NaN, as some kernels return.", zero="-0")

_PAIR_BACKWARD_DOC = """Gradients of ``{op}(x, y)`` for the output gradient ``grad``: {rule} Each is selected, not multiplied
    (a masked element is +0), in its operand's format, and summed over its operand's broadcast copies; a scalar operand
    gets none. Proof: ``proofs/minmax.md``, Backward."""


@ieee
def _maximum_backward(x, y, grad, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                      overflow: str | None = None, workers: int | None = None) -> Result:
    return _pair_backward("maximum", x, y, grad, dtype, rounding, overflow, held, workers)


@ieee
def _minimum_backward(x, y, grad, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                      overflow: str | None = None, workers: int | None = None) -> Result:
    return _pair_backward("minimum", x, y, grad, dtype, rounding, overflow, held, workers)


@ieee
def _fmax_backward(x, y, grad, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                   overflow: str | None = None, workers: int | None = None) -> Result:
    return _pair_backward("fmax", x, y, grad, dtype, rounding, overflow, held, workers)


@ieee
def _fmin_backward(x, y, grad, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                   overflow: str | None = None, workers: int | None = None) -> Result:
    return _pair_backward("fmin", x, y, grad, dtype, rounding, overflow, held, workers)


_TIES = ("x receives ``grad`` where it is the {side} operand, ``grad / 2`` where x = y (rounded once), and +0 where it is not; y "
         "the mirror.")
_maximum_backward.__doc__ = _PAIR_BACKWARD_DOC.format(op="maximum", rule=_TIES.format(side="larger") + " Where an operand is NaN both receive "
                                                      "``grad``.")
_minimum_backward.__doc__ = _PAIR_BACKWARD_DOC.format(op="minimum", rule=_TIES.format(side="smaller") + " Where an operand is NaN both receive "
                                                      "``grad``.")
_fmax_backward.__doc__ = _PAIR_BACKWARD_DOC.format(op="fmax", rule=_TIES.format(side="larger") + " ``grad`` goes to the operand the forward "
                                                   "returns, and to x where both are NaN (PyTorch 2.15.0's formula).")
_fmin_backward.__doc__ = _PAIR_BACKWARD_DOC.format(op="fmin", rule=_TIES.format(side="smaller") + " ``grad`` goes to the operand the forward "
                                                   "returns, and to x where both are NaN (PyTorch 2.15.0's formula).")
maximum.backward = _maximum_backward
minimum.backward = _minimum_backward
fmax.backward = _fmax_backward
fmin.backward = _fmin_backward


def _clip_code(min, max) -> int:
    """CLIP where every bound given is a Python scalar (the scalar bounds' gradient), else CLIP_TENSOR."""
    if min is None and max is None:
        raise ValueError("clip needs at least one of min and max")
    return _image.CLIP if all(b is None or isinstance(b, _image._SCALARS) for b in (min, max)) else _image.CLIP_TENSOR


@ieee
def clip(x, min=None, max=None, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
         overflow: str | None = None, workers: int | None = None) -> Result:
    """``min(max(x, min), max)`` elementwise, with broadcasting; either bound may be absent (not both: ValueError).

    Where min > max the result is max, and a NaN x or bound gives NaN. The bounds are arrays, earlier results, or
    Python scalars, promoted as ``maximum``'s operands (bools included). A scalar bound only selects: the reference
    uses it as given, the default bounds also hold its reading in the tensor's format (``held=`` names another: a format
    or a sequence of formats rounded in turn), and where it is the result it has ``convert_float_format``'s bounds.
    Beside an integer tensor a scalar integer bound below the format's range (min) or above it (max) is first saturated
    into it (``clip(x, -3, 7)`` on uint8 is ``min(max(x, 0), 7)``, PyTorch 2.15.0's value), a min above the range or a
    max below it raises ValueError (as PyTorch raises), an integer array bound of shape () of another format is read in
    the tensor's with wrap, as PyTorch converts a 0-d tensor, and a float bound gives float32. Zeros of opposite signs at a bound give IEEE 754-2019's choice of
    each step, and the bounds hold both. Exact: for an earlier result each element's bounds are the clip of the lower
    ends to the clip of the upper ends. Proof: ``proofs/minmax.md``.
    """

    def backward(grad, **options):
        return _clip_backward(x, grad, min, max, held=held, **options)

    code = _clip_code(min, max)
    operands, base, out, shape = _image.inputs("clip", [x, min, max], dtype=dtype, rounding=rounding, overflow=overflow, held=held, saturate=(None, "below", "above"),
                                               bools=True)
    return _image.apply("clip", code, operands, out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers, backward=backward)


@ieee
def _clip_backward(x, grad, min=None, max=None, *, held=None, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                   overflow: str | None = None, workers: int | None = None) -> Result:
    """Gradients of ``clip(x, min, max)`` for the output gradient ``grad``, selected and summed over each operand's
    broadcast copies; a scalar bound gets none.

    With scalar bounds x receives ``grad`` strictly between them and +0 elsewhere: at a bound the other bound does not
    exclude, and at a NaN x, the reference is +0 and the bounds hold +0 and ``grad`` (PyTorch's devices disagree
    there). So with min > max every finite x receives exactly +0, and with min = max an x at the bound holds both.
    With tensor bounds (PyTorch's ``clamp_backward``) x receives +0 beyond a bound, ``grad / 2`` where min < max and x
    equals one, and ``grad`` elsewhere, a NaN x included; min receives ``grad`` where x < min and ``grad / 2`` where
    x = min < max, and max likewise; where min > max, max receives ``grad`` and min nothing, at a NaN x too, where x
    also receives ``grad`` (the forward is NaN there); a NaN bound's comparisons fail. Proof: ``proofs/minmax.md``,
    Backward.
    """
    return _image.gradients("clip", _clip_code(min, max), [x, min, max], ["grad_x", "grad_min", "grad_max"], grad, dtype=dtype, rounding=rounding,
                            overflow=overflow, workers=workers, held=held, saturate=(None, "below", "above"), bools=True)


clip.backward = _clip_backward


@ieee
def fdim(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:
    """C99's positive difference, elementwise with broadcasting: ``x - y`` where x > y, +0 where x <= y, and NaN where an
    operand is NaN. The comparison is of the operands themselves, so ``fdim(inf, inf)`` is +0.

    Where x > y the reference is the exact difference rounded once (``subtract``'s), and the tolerance is
    ``subtract``'s model of that difference (rounded in the compute format and then to the output, or rounded once);
    elsewhere it is 0. An integer result is exact, with the format's overflow rule. A Python scalar operand, and an
    array of shape () beside one with dimensions, is taken by its value; bool operands raise TypeError. For an earlier result each element's bounds run from ``max(a_x - b_y, 0)`` to ``max(b_x - a_y, 0)`` over
    the boxes, each end rounded as the model rounds it. ``normal()`` is ``subtract``'s normal answer where x > y.
    Proof: ``proofs/minmax.md``.
    """

    def backward(grad, **options):
        return _fdim_backward(x, y, grad, **options)

    (X, Y), base, out, shape = _image.inputs("fdim", [x, y], dtype=dtype, rounding=rounding, overflow=overflow, scalars="exact")
    return _image.apply("fdim", _image.FDIM, [X, Y], out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers,
                        backward=backward, guarantee="exact" if out.kind == "int" else "correctly_rounded")


@ieee
def _fdim_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    """Gradients of ``fdim(x, y)``: x receives ``grad`` and y ``-grad`` where x > y, both +0 where x <= y (at x = y the
    reference is +0 and the bounds hold the other side's value too), and both NaN at a NaN operand; each summed over its
    operand's broadcast copies. Proof: ``proofs/minmax.md``, Backward."""
    return _image.gradients("fdim", _image.FDIM, [x, y], ["grad_x", "grad_y"], grad, dtype=dtype, rounding=rounding, overflow=overflow,
                            workers=workers, scalars="exact")


fdim.backward = _fdim_backward


__all__ = ["clip", "fdim", "fmax", "fmin", "maximum", "minimum"]
