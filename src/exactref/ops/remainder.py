"""``fmod``, ``remainder``, and ``ieee_remainder`` (category ``arithmetic.division``).

Each is the remainder of a division, ``x - y k`` with the integer quotient k of x / y truncated (``fmod``), floored
(``remainder``), or rounded to nearest even (``ieee_remainder``), computed exactly whatever the exponents
(``proofs/remainder.md``, Lemma Rm2). ``fmod`` and ``ieee_remainder`` of operands in one format are values of that
format (Lemma Rm1), so nothing is rounded; ``remainder`` is ``fmod`` and one rounded addition of y where the two have
opposite signs, with ``add``'s model. A Python scalar divisor enters the value by arithmetic, so the reference and the
default bounds take it as given (``foundations.md``, A scalar parameter, (b)); a kernel that rounds it first is
``fmod_algorithm(held=...)`` or ``remainder_algorithm(held=...)``. With an earlier result as input the bounds are the
image of the operands' boxes (Lemma Rm3). ``csrc/image.c`` computes every element (``ops/_image.py``).

The gradients are ``grad`` for x and ``-grad k`` for y, k the exact integer quotient, rounded once; PyTorch's
sequences for y's gradient are ``fmod_algorithm(formula=True)`` and ``remainder_algorithm(formula=True)``.
"""

from __future__ import annotations

import math

from .._array import Array
from .._fenv import ieee
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, Uses, register
from ..formats import Format, Rounding
from ..result import Bounds, Result
from . import _image as im
from ._operands import Operand, exact_scalar, grad_operand, holds, operand
from ._paths import BinaryAlgorithm
from ._product_core import combined
from ._rounding import compute_format, output_format
from ._shapes import broadcast_copies
from .comparison import SCALARS

_REAL = "real operands only: complex operands, and bool operands alone, raise TypeError; an integer zero divisor raises ZeroDivisionError"
_GRAD_Y = "-grad * k, k the exact integer quotient, rounded once"
register(OpSpec("fmod", boundaries={}, guarantee="exact", limitations=(_REAL,)))
register(OpSpec("ieee_remainder", boundaries={}, guarantee="exact", limitations=(_REAL,)))
register(OpSpec("remainder", boundaries={"sum": Uses("add", "fmod(x, y) + y where the two have opposite signs, rounded once")},
                guarantee="correctly_rounded", limitations=(_REAL,)))
for _key in ("fmod", "remainder", "ieee_remainder"):
    register(OpSpec(f"{_key}.backward", boundaries={"grad_x": Boundary("round", "grad, selected"), "grad_y": Boundary("round", _GRAD_Y)},
                    guarantee="correctly_rounded", limitations=(NO_INTEGER_GRADIENT, "a scalar operand gets no gradient")))

_CODES = {"fmod": im.FMOD, "remainder": im.REMAINDER, "ieee_remainder": im.IEEE_REMAINDER}


def _inputs(op: str, x, y, dtype) -> tuple:
    """The operands as ``Operand`` s (a scalar taken by its value), the working format, the output format, and the
    broadcast shape, promoted by ``_image.inputs``: integers to the integers' promoted format, a float scalar beside
    integers to float32, bools beside integers as 0 and 1. Bool operands alone raise TypeError; an integer scalar
    beside integer arrays must be a value of their format (ValueError otherwise); an integer array of shape () of
    another format is read in it with wrap, as PyTorch converts a 0-d tensor."""
    (X, Y), base, _, shape = im.inputs(op, [x, y], scalars="exact", bools=True)
    if base.kind == "bool":
        raise TypeError(f"{op} takes real operands, not bool ones alone")
    return (X, Y), base, output_format(dtype, base), shape


def _guarantee(code: int, operands, out: Format) -> str:
    """``remainder``'s rounded addition, or a float operand the output does not hold, rounds once; else exact."""
    if out.kind != "float":
        return "exact"
    unheld = any(X.array.dtype.kind == "float" and not holds(out, X.array.dtype) for X in operands)
    return "correctly_rounded" if code == im.REMAINDER or unheld else "exact"


def _forward(op: str, x, y, dtype, rounding, overflow, workers, backward) -> Result:
    code = _CODES[op]
    (X, Y), base, out, shape = _inputs(op, x, y, dtype)
    return im.apply(op, code, [X, Y], out, shape, base=base, rounding=rounding, overflow=overflow, workers=workers, backward=backward,
                    guarantee=_guarantee(code, (X, Y), out))


def _gradients(op: str, x, y, grad, dtype, rounding, overflow, workers) -> dict:
    """Each array operand's gradient, by name (``grad_x``, ``grad_y``), in its own format (or ``dtype``), summed over its
    broadcast copies."""
    code = _CODES[op]
    (X, Y), base, _, shape = _inputs(op, x, y, None)
    G = grad_operand(f"{op}.backward", grad, shape, base, operands=[X, Y])
    found = {}
    for name, which, source in (("grad_x", 0, x), ("grad_y", 1, y)):
        if isinstance(source, SCALARS):
            continue
        target = operand(source).array
        found[name] = im.gradient(f"{op}.backward", code, which, [X, Y], G, target.shape, shape, base=base, out=output_format(dtype, target.dtype),
                                  rounding=rounding, overflow=overflow, workers=workers)
    return found


def _backward(op: str, x, y, grad, dtype, rounding, overflow, workers) -> Result:
    return combined(f"{op}.backward", _gradients(op, x, y, grad, dtype, rounding, overflow, workers))


_DOC = """Elementwise {what}, with broadcasting (NumPy rules).

    {definition} Both operands are arrays or earlier results of floating-point, integer, or bool formats (not both
    bool), promoted as PyTorch promotes them: integers and bools beside a floating-point operand read in its format,
    bools beside integers as 0 and 1, and an array of shape () beside one with dimensions taken by its value, an
    integer one of another integer format read in that format with wrap, as PyTorch converts a 0-d tensor. Or one may
    be a Python scalar, taken by its value: the reference uses a scalar divisor as given, and the default bounds take it
    exactly.{held} A float scalar beside integer operands gives float32; an integer scalar beside integers must be a
    value of their format (ValueError otherwise).

    The remainder is computed exactly, whatever the exponents: the quotient may be as large as 2**2098 in float64.
    Special values follow IEEE 754: a zero divisor, an infinite x, or a NaN operand gives NaN; an infinite divisor with
    a finite x gives {infinite}; a zero x with a nonzero divisor gives that zero. {zero} Integer operands give the
    integer remainder in their format; an integer zero divisor raises ZeroDivisionError.

    {tolerance} For an earlier result each element's bounds are the least and greatest values the remainder takes over
    the operands' boxes (``proofs/remainder.md``, Lemma Rm3), with the whole range by the signs where an edge of the
    boxes crosses more than three jumps, and the NaN flag where the divisor's box holds 0. ``normal()`` is
    {normal}.{kernels} Proof: ``proofs/remainder.md``.
    """
_HELD = " A kernel that rounds it to a format first is ``{op}_algorithm(held=...)``."
_KERNELS = ("\n\n    PyTorch's CPU kernels return NaN or a wrong value where ``x / y`` overflows the format they compute in (float32\n"
            "    for bfloat16); the reference is the exact value, and those outputs are not covered.{mps}")


@ieee
def fmod(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
         workers: int | None = None) -> Result:

    def backward(grad, **options):
        return _fmod_backward(x, y, grad, **options)

    return _forward("fmod", x, y, dtype, rounding, overflow, workers, backward)


@ieee
def remainder(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
              workers: int | None = None) -> Result:

    def backward(grad, **options):
        return _remainder_backward(x, y, grad, **options)

    return _forward("remainder", x, y, dtype, rounding, overflow, workers, backward)


@ieee
def ieee_remainder(x, y, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:

    def backward(grad, **options):
        return _ieee_remainder_backward(x, y, grad, **options)

    return _forward("ieee_remainder", x, y, dtype, rounding, overflow, workers, backward)


_EXACT_TOLERANCE = ("Nothing is rounded where every operand is a value of the output format, so with exact inputs the tolerance is 0; "
                    "a scalar divisor the format does not hold gives a remainder rounded once.")
fmod.__doc__ = _DOC.format(
    what="truncated remainder ``x - y trunc(x / y)`` (C's ``fmod``)", held=_HELD.format(op="fmod"),
    definition="The result has the sign of x and is smaller than y in magnitude.", infinite="x",
    zero="A zero result has the sign of x.", tolerance=_EXACT_TOLERANCE, normal="the reference at the operands' normal values",
    kernels=_KERNELS.format(mps=""))
remainder.__doc__ = _DOC.format(
    what="floored remainder ``x - y floor(x / y)`` (Python's ``%``)", held=_HELD.format(op="remainder"),
    definition=("The result has the sign of y, or is zero, and is no larger than y in magnitude. It is ``fmod(x, y)``, and where that is "
                "nonzero with the sign opposite to y's, plus y: an exact sum rounded once, which can equal y (``remainder(-1e-30, 1.0)`` is "
                "1.0)."),
    infinite="x where x is zero or has y's sign, else y", zero="A zero result has the sign of x, as fmod's: ``remainder(0.0, -1.0)`` is +0.0.",
    tolerance=("The tolerance is ``add``'s for that one addition: 0 with exact inputs where the sum is rounded once in the output's "
               "format away from a tie."),
    normal="``add``'s normal answer of that sum",
    kernels=_KERNELS.format(mps=" Nor is MPS's ``remainder``, ``x - y * floor(x / y)`` with a rounded division."))
ieee_remainder.__doc__ = _DOC.format(
    what="IEEE 754 remainder ``x - y n``, n the integer nearest ``x / y`` and the even one at a tie (C's ``remainder``)", held="",
    definition="The result is at most half of y in magnitude.", infinite="x", zero="A zero result has the sign of x.",
    tolerance=_EXACT_TOLERANCE, normal="the reference at the operands' normal values", kernels="")

_BACKWARD_DOC = """Gradients of ``{op}(x, y)`` for the output gradient ``grad``: ``grad_x`` is ``grad``, and ``grad_y`` is
    ``-grad k`` with k the exact integer quotient {k}, the exact product rounded once. Each is in its operand's format
    (or ``dtype``) and summed over its operand's broadcast copies, the exact sum rounded once; a scalar operand gets
    none. At a jump the derivative does not exist and the same formulas give PyTorch's values. Where the forward is NaN
    (a zero divisor, an infinite x, a NaN operand) ``grad_y`` is NaN; an infinite divisor with a finite x gives k = 0{inf}.

    ``tolerance()`` bounds ``grad_y`` by ``fl(-grad fl*(k))``: k rounded to the compute format's precision with no
    exponent limit, so a quotient past the format's range stays finite, then the product rounded, joined with the
    reference; over an earlier result's boxes, the hull of that model over the values k takes there, with the NaN flag
    and no bound where the divisor's box holds 0. {formula}Proof: ``proofs/remainder.md``, Backward."""


@ieee
def _fmod_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                   workers: int | None = None) -> Result:
    return _backward("fmod", x, y, grad, dtype, rounding, overflow, workers)


@ieee
def _remainder_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                        workers: int | None = None) -> Result:
    return _backward("remainder", x, y, grad, dtype, rounding, overflow, workers)


@ieee
def _ieee_remainder_backward(x, y, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                             overflow: str | None = None, workers: int | None = None) -> Result:
    return _backward("ieee_remainder", x, y, grad, dtype, rounding, overflow, workers)


_fmod_backward.__doc__ = _BACKWARD_DOC.format(op="fmod", k="``trunc(x / y)``", inf="",
                                              formula="PyTorch's ``-grad * x.div(y, rounding_mode='trunc')`` is ``fmod_algorithm(formula=True)``. ")
_remainder_backward.__doc__ = _BACKWARD_DOC.format(
    op="remainder", k="``floor(x / y)``", inf=", but -1 where the forward is the infinite y (``grad_y`` is then ``grad``)",
    formula="PyTorch's ``-grad * x.div(y, rounding_mode='floor')`` is ``remainder_algorithm(formula=True)``. ")
_ieee_remainder_backward.__doc__ = _BACKWARD_DOC.format(op="ieee_remainder", k="``n``, nearest to ``x / y``, ties to even", inf="", formula="")
fmod.backward = _fmod_backward
remainder.backward = _remainder_backward
ieee_remainder.backward = _ieee_remainder_backward


# ---- Named algorithms (proofs/remainder.md, A scalar divisor and Backward)


def _per_compute(reference: Result, fmt: Format, form) -> Result:
    """``reference``'s rounded and exact, with the bounds and the normal answer of ``form(C)``, the method's result for
    the compute format C a query names (the default for ``fmt``), measured from the reference and not widened to it."""
    from .activation import _method_result
    from .any_of import _widest

    built = {}

    def chain(compute) -> Result:
        C = compute_format(compute, fmt)
        if C not in built:
            built[C] = form(C)
        return built[C]

    def bounds(compute, ulps, flush, standard, workers=None) -> Bounds:
        return _widest(reference._single(), [chain(compute)._bounds_of(compute, ulps, flush, standard, workers)], workers, hold=False)

    def normal(compute, flush, workers=None) -> Array:
        return chain(compute).normal(compute, flush_to_zero=flush, workers=workers)

    return _method_result(reference, bounds, normal)


def _negated(G: Operand, F: Format, shape: tuple, workers) -> Result:
    """``-grad``, exactly."""
    return im.apply("negative", im.NEGATIVE, [G], F, shape, base=F, workers=workers)


def _quotient_fmod(x, y, C: Format, shape: tuple, workers) -> Result:
    """PyTorch's ``x.div(y, rounding_mode='trunc')`` in the compute format C: ``trunc(fl_C(x / y))``."""
    from .divide import divide

    q = divide(x, y, dtype=C, workers=workers)
    return im.apply("trunc", im.TRUNC, [operand(q)], C, shape, base=C, workers=workers)


def _quotient_remainder(x, y, C: Format, shape: tuple, workers) -> Result:
    """PyTorch's ``x.div(y, rounding_mode='floor')`` in the compute format C, ``div_floor_floating``'s steps as this
    library's operations (``proofs/remainder.md``, ``remainder_algorithm(formula=True)``), each branch taken where its
    comparison may hold, and step 5 as one nondecreasing function of v (``proofs/remainder.md``, Step 5 on boxes)."""
    from .comparison import equal, greater, greater_equal, less, not_equal
    from .divide import divide
    from .elementwise import subtract
    from .logical import logical_and, logical_xor, where

    m = fmod(x, y, workers=workers)
    v = divide(subtract(x, m, dtype=C, workers=workers), y, dtype=C, workers=workers)
    # step 4: where m != 0 and exactly one of y and m is negative, v - 1
    shift = logical_and(not_equal(m, 0, workers=workers), logical_xor(less(y, 0, workers=workers), less(m, 0, workers=workers), workers=workers),
                        workers=workers)
    v = where(shift, subtract(v, 1, dtype=C, workers=workers), v, workers=workers)
    # step 5: floor(v), plus 1 where v - floor(v) > 0.5, is g(v) = ceil(v - 1/2) below T = 2**(p - 1) in magnitude
    # and v itself past it, one nondecreasing function of v, built from images of v alone so that its bounds are g at
    # the ends of v's box (proofs/remainder.md, Step 5 on boxes): ceil(v - 1/2) above -1/2 (a +0 up to 1/2) and
    # -floor(1/2 - v) at or below, v clamped to -(T - 1/2) there, each difference's outward ends landing on one integer
    T = 2.0 ** (C.precision - 1)
    half, low = Operand(Array.from_values(C, (), [0.5])), Operand(Array.from_values(C, (), [-(T - 0.5)]))
    above = im.apply("fdim", im.FDIM, [operand(v), half], C, shape, base=C, rounding=Rounding.TOWARD_POSITIVE, workers=workers)
    above = im.apply("ceil", im.CEIL, [operand(above)], C, shape, base=C, workers=workers)
    clamped = im.apply("maximum", im.MAXIMUM, [operand(v), low], C, shape, base=C, workers=workers)
    below = im.apply("fdim", im.FDIM, [half, operand(clamped)], C, shape, base=C, rounding=Rounding.TOWARD_NEGATIVE, workers=workers)
    below = im.apply("floor", im.FLOOR, [operand(below)], C, shape, base=C, workers=workers)
    below = im.apply("negative", im.NEGATIVE, [operand(below)], C, shape, base=C, workers=workers)
    q = where(greater(v, -0.5, workers=workers), above, below, workers=workers)
    magnitude = im.apply("abs", im.ABS, [operand(v)], C, shape, base=C, workers=workers)
    q = where(greater_equal(magnitude, T, workers=workers), v, q, workers=workers)
    quotient = divide(x, y, dtype=C, workers=workers)
    zero = Operand(Array.zeros(C, ()))
    signed = im.apply("copysign", im.COPYSIGN, [zero, operand(quotient)], C, shape, base=C, workers=workers)
    q = where(equal(v, 0, workers=workers), signed, q, workers=workers)
    # step 1: a zero divisor gives IEEE 754's quotient
    return where(equal(y, 0, workers=workers), quotient, q, workers=workers)


def _formula_grad_y(op: str, x, y, grad, reference: Result, dtype, rounding, overflow, workers) -> Result:
    """``grad_y`` by PyTorch's sequence: the quotient in the compute format, stored in the tensor's format F, times
    ``-grad`` rounded into F, summed over y's broadcast copies; measured from ``reference``."""
    from .conversion import convert_float_format
    from .elementwise import multiply
    from .reduction import sum as _sum

    (X, Y), base, _, shape = _inputs(op, x, y, None)
    G = grad_operand(f"{op}.backward", grad, shape, base, operands=[X, Y])
    target = operand(y).array
    out = output_format(dtype, target.dtype)
    quotient = _quotient_fmod if op == "fmod" else _quotient_remainder

    narrow = im.narrower(G.array.dtype, out, target.shape, shape)

    def summed_in(q: Result, f: Format, rounding, overflow) -> Result:
        per_copy = multiply(_negated(G, base, shape, workers), q, dtype=f, rounding=rounding, overflow=overflow, workers=workers)
        if tuple(target.shape) == tuple(shape):
            return per_copy
        gather, width = broadcast_copies(shape, target.shape)
        size = math.prod(target.shape)
        found = _sum(per_copy._view(gather, (size, width), None), axis=-1, dtype=f, rounding=rounding, overflow=overflow, workers=workers)
        return found._view(None, tuple(target.shape), None)

    def form(C: Format) -> Result:
        q = convert_float_format(quotient(x, y, C, shape, workers), base, workers=workers)
        found = summed_in(q, out, rounding, overflow)
        if narrow is None:
            return found
        return im.narrow_joined(found, summed_in(q, narrow, Rounding.NEAREST_EVEN, None), out)

    return _per_compute(reference, base, form)


class RemainderAlgorithm(BinaryAlgorithm):
    """A named algorithm of ``fmod`` or ``remainder`` (``proofs/remainder.md``), exactly one method:

    - ``formula``: PyTorch's backward as written, ``grad_y = -grad * q'`` with q' the quotient ``x.div(y,
      rounding_mode=...)`` computed in the compute format C and stored in the tensor's format F: for ``fmod``
      ``trunc(fl_C(x / y))``, for ``remainder`` ``div_floor_floating``'s steps (the quotient of the rounded ``x -
      fmod(x, y)``, moved down by one where y and the remainder have opposite signs, floored, and moved up by one where
      that leaves more than 0.5). The rounded quotient can be one above the exact one (``x = 1``, ``y = fl(0.1)`` in
      float32 gives 10 where k is 9), and q' rounds it where F does not hold it. C is the queries' ``compute``: by
      default float32 for float16 and bfloat16 and the tensor's format otherwise, and ``compute=<the tensor's
      format>`` in a 16-bit format. Which one a device runs in float16 and bfloat16:
      - ``fmod``: the tensor's format on CUDA and MPS, and on the CPUs but where the divisor is the kernel's scalar
        operand (``iter.is_scalar(2)``: every dimension of the iterator has stride 0 or size 1 for it, so one element,
        broadcast or expanded, or a Python scalar), where the CPUs compute in float32;
      - ``remainder``: float32 on CUDA and MPS and on the CPUs' scalar-operand path, and the tensor's format on the
        CPUs' other path.
      A broadcast operand's gradient is its per-copy products summed over its copies, and one ``compute`` sets the
      format of both. PyTorch sums 16-bit copies in float32 whatever the quotient's path, so the one call describes a
      kernel only where both settings match it: the scalar-operand paths, or an operand of the output's shape.
      Otherwise the per-copy gradient and the sum are two checks (``proofs/remainder.md``, Backward). Examples:
      bfloat16 1000 by 3 with ``grad`` 3 gives -1000 with the quotient in the format and -996 in float32, and float16
      6148 by 3 gives -6152 and -6144. The forward and ``grad_x`` are the default's.
    - ``held``: a Python scalar divisor first rounded to nearest even to ``held`` (a format, ``"operand"`` for the
      tensor's format, ``"compute"`` for the compute format, or a sequence of these in turn, such as ``("float32",
      "bfloat16")``, as PyTorch's CPU and CUDA kernels convert a scalar to a 16-bit format through float32): the
      remainder by that value, known exactly and rounded once into the output where the output does not hold it, and
      ``remainder``'s addition after it. ``x``'s gradient is the default's. ``formula`` with ``held`` is the
      factories' ``HeldPairAlgorithm``.

    The bounds are the method's, measured from the operation's reference and not widened to it. Queries take the
    operands as ``x, y`` and the backward's ``grad`` after them. No ``run()``."""

    def __init__(self, op: str, method: str, held=None) -> None:
        from .elementwise import held_steps, held_targets

        self.op = op
        self.method = method
        if method == "held":
            self.held, self._steps = held_steps(f"{op}_algorithm", held, ("operand", "compute"))
            self.name = f"{op}_held"
            self.description = f"{op} with a scalar divisor rounded to nearest even to {held_targets(self._steps)}"
        else:
            self.name = f"{op}_formula"
            mode = "trunc" if op == "fmod" else "floor"
            self.description = f"{op} with PyTorch's gradient in y, -grad * x.div(y, rounding_mode='{mode}') in the compute format"

    def _held_divisor(self, x, y, base: Format, compute):
        from .elementwise import _held_value, held_format

        parts = [held_format(self.name, step, base, compute) for step in self._steps]
        return _held_value(self._divisor_value(x, y), parts)

    def _divisor_value(self, x, y):
        """The divisor's value: a Python scalar, or an exact floating-point array of shape () beside a floating-point x
        with dimensions, by its value, as the kernel takes such a 0-d tensor as a scalar and the promoted format is x's.
        TypeError otherwise: an earlier result's box, and a 0-d divisor that sets the promoted format, are not modeled."""
        if isinstance(y, SCALARS) and not isinstance(y, bool):
            return exact_scalar(y)
        if not isinstance(y, SCALARS) and not isinstance(x, SCALARS):
            X, Y = operand(x), operand(y)
            if (Y.array.ndim == 0 and Y.array.dtype.kind == "float" and not Y.uncertain and X.array.ndim
                    and X.array.dtype.kind == "float"):
                return Y.array.value(())
        raise TypeError(f"{self.name} rounds a scalar divisor (a Python scalar, or an exact floating-point array of shape () beside a "
                        f"floating-point x with dimensions); got {type(y).__name__}")

    def _forward(self, inputs, dtype, rounding, overflow, workers) -> Result:
        x, y = inputs
        reference = _forward(self.op, x, y, dtype, rounding, overflow, workers, None)
        if self.method == "formula":
            return reference
        (X, _), base, _, _ = _inputs(self.op, x, y, dtype)
        if base.kind != "float":
            raise TypeError(f"{self.name} holds a scalar beside floating-point operands, not {base.name}")

        def form(C: Format) -> Result:
            return _forward(self.op, x, self._held_divisor(x, y, base, C), dtype, rounding, overflow, workers, None)

        return _per_compute(reference, base, form)

    def _backward(self, inputs, grad, dtype, rounding, overflow, workers) -> Result:
        x, y = inputs
        found = _gradients(self.op, x, y, grad, dtype, rounding, overflow, workers)
        if self.method == "held" and not isinstance(y, SCALARS):
            # the default gradient at the held value is not PyTorch's gradient in a 0-d tensor divisor, which is
            # formula=True with held= (proofs/remainder.md, Backward)
            raise TypeError(
                f"{self.name}'s backward takes a Python scalar divisor; for an array of shape () use formula=True with "
                "held= (a HeldPairAlgorithm)"
            )
        if self.method == "formula" and "grad_y" in found:
            found["grad_y"] = _formula_grad_y(self.op, x, y, grad, found["grad_y"], dtype, rounding, overflow, workers)
        return combined(f"{self.op}.backward", found)


def _algorithm(op: str, formula: bool, held):
    from .elementwise import HeldPairAlgorithm

    if not formula and held is None:
        raise ValueError(f"{op}_algorithm takes formula, held, or both")
    if held is None or not formula:
        return RemainderAlgorithm(op, "formula" if formula else "held", held)
    function = fmod if op == "fmod" else remainder
    return HeldPairAlgorithm(op, f"{op}_formula_held", held, function, function.backward, RemainderAlgorithm(op, "formula"))


_ALGORITHM_DOC = """A named algorithm of ``{op}``: ``formula`` (PyTorch's gradient in y, {formula}) or ``held`` (a scalar
    divisor rounded to a format first: a Python scalar or, in the forward, an exact floating-point array of shape ()
    beside a floating-point x with dimensions), each a ``RemainderAlgorithm``, or both, a ``HeldPairAlgorithm``: the
    formula at an exact floating-point operand of shape () of either place, beside an array with dimensions, first
    rounded to ``held``.

    PyTorch's CPU (2.15.0) beside a float16 or bfloat16 array, with a float64 or float32 operand of shape ():

    - a ``y`` of shape (): ``held="operand"`` for the forward, and ``formula=True, held="float32"`` with the default
      ``compute`` for the gradients, since the quotient ``x.div(y, rounding_mode='{mode}')`` reads a scalar y in
      float32 and computes in float32;
    - an ``x`` of shape (): ``formula=True, held="operand"`` for the forward and the gradients, the array's gradient
      with ``compute=`` the array's format, and the gradient of ``x``, summed in float32, with the default.

    For ``"operand"``, a float64 value reaches bfloat16 through float32 everywhere, and float16 through float32 on
    Linux and Windows: ``("float32", "operand")`` (``proofs/foundations.md``, How a number reaches a 16-bit type).
    Beside a float32 array the forward and the quotient cast a float64 operand of shape () to float32:
    ``formula=True, held="operand"`` for the forward and the gradients, with the default ``compute``."""


def fmod_algorithm(*, formula: bool = False, held=None):
    return _algorithm("fmod", formula, held)


def remainder_algorithm(*, formula: bool = False, held=None):
    return _algorithm("remainder", formula, held)


fmod_algorithm.__doc__ = _ALGORITHM_DOC.format(op="fmod", formula="``-grad * trunc(fl(x / y))``", mode="trunc")
remainder_algorithm.__doc__ = _ALGORITHM_DOC.format(op="remainder", formula="``-grad`` times ``div_floor_floating``'s quotient",
                                                    mode="floor")


__all__ = ["fmod", "remainder", "ieee_remainder", "fmod_algorithm", "remainder_algorithm", "RemainderAlgorithm"]
