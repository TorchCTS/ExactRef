"""Discrete Fourier transforms along one axis: ``fft``, ``ifft``, ``rfft``, ``irfft``, ``hfft``, and ``ihfft`` (``proofs/fft.md``)."""

from __future__ import annotations

import dataclasses
import functools
import math
import operator
import textwrap
from fractions import Fraction

from .. import _native
from .._fenv import ieee
from ..algorithm import Algorithm, ErrorModel
from .._array import Array
from ..boundaries import NO_INTEGER_GRADIENT, Boundary, OpSpec, register
from ..exact import ExactArray, start_precision
from ..formats import Format, Rounding, _float_codes, _part_format, complex32, complex64, complex128, float64, get_format, uint8
from ..errors import ReferenceUnavailableError
from ..result import Bounds, Outputs, Result, check_kind, check_standard, check_ulps, checked_output, named_outputs
from ._operands import grad_operand, operand, unflagged_radius
from ._rounding import compute_format, encode_options, tolerance_ulps
from ._shapes import wrap_axes

_REAL_FLOATS = ("float16", "bfloat16", "float32", "float64")
_NORMS = (None, "backward", "ortho", "forward")
_ONE, _BY_N, _BY_SQRT = 0, 1, 2  # the scale codes of csrc/fft.c: 1, 1/n, 1/sqrt(n)
_C2C, _HALF, _REAL = 0, 1, 2  # the kinds of csrc/fft.c: fft and ifft, rfft and ihfft, irfft and hfft
_REAL_PARTS, _WEIGHTED = 1, 2  # a backward's options in csrc/fft.c: only the real parts, and the Hermitian axis's weights
# Each operation's kind, whether it is an inverse (sign +1), its output's name, and its gradient's (the registry's input):
# the one table the forwards and the backwards read.
_FORMS = {"fft": (_C2C, False, "X", "grad_x"), "ifft": (_C2C, True, "x", "grad_X"), "rfft": (_HALF, False, "X", "grad_x"),
          "ihfft": (_HALF, True, "X", "grad_x"), "irfft": (_REAL, True, "x", "grad_X"), "hfft": (_REAL, False, "X", "grad_x")}
_BACKWARDS = {}  # each operation's public backward (op.backward), for its results' backward
_STAGED_FROM = 4096  # a block's elements from which, with fewer blocks than workers, its stages and parts run in tiles
_COMPLEX_RADICES, _REAL_RADICES = (2, 3, 4, 5, 7, 8, 11), (2, 3, 4, 5)


def _radix_table(table: int, radices: tuple[int, ...], generic: int) -> str:
    """A butterflies table as the boundary states it, read from csrc/fft.c's defaults (their one copy): radix f
    (D_f, C_f, mass_f), and the generic pass for primes from ``generic``."""

    def entry(f: int) -> tuple[int, int, str]:
        D, C, mass = _native.fft_radix_defaults(table, f)
        return D, C, f"{mass / 10000:g}"

    items = [f"{f} ({D}, {C}, {mass})" for f in radices for D, C, mass in (entry(f),)]
    D, C, mass = entry(generic)
    extra = D - (generic + 1) // 2
    return (f"radix {', '.join(items)}, a prime p >= {generic} ((p + 1)/2{f' + {extra}' if extra else ''}, {C}, {mass}) plus 2 eta_tw "
            "(1 + u)**D_f")


_PASSES = ("each pass's radix-f butterfly outputs within mass_f ((1 + u)**(D_f + C_f) - 1) times the sum of its inputs' masses "
           "of their exact values, held in the compute format, for every factorization of n; (D_f, C_f, mass_f): ")
_PACKED = ("the n real values packed into n/2 complex ones, transformed by these passes, and each output recombined from two of "
           "them, by two products and a sum, or by a sum, a difference, one product by a twiddle, and a sum")
_TWIDDLES = Boundary(
    "function",
    "each twiddle factor exp(+-2 pi i k / n) within ulps * u of its exact value (u: the compute format's unit roundoff; "
    "ulps defaults to 2 for float32 and narrower compute formats and 10 for float64), held in the compute format, and "
    "each product of a value by a twiddle computed in the compute format, each part from at most two products and a sum "
    "(fused or not)",
)
_SCALE = Boundary("round", "the norm's factor 1/n or 1/sqrt(n), held within three roundings (the size's conversion, the square root, and the "
                           "reciprocal), and its product, one rounding in the compute format")
_BOUNDARIES = {
    "twiddles": _TWIDDLES,
    "butterflies": Boundary(
        "butterfly",
        _PASSES + _radix_table(0, _COMPLEX_RADICES, 13) + "; for a real input also the real passes: " + _radix_table(1, _REAL_RADICES, 7)
        + "; and for a real input at even n the packed form: " + _PACKED,
    ),
    "scale": _SCALE,
}
_PACKED_OUT = ("the half spectrum pre-processed into n/2 complex values, transformed by these passes, and unpacked, each "
               "pre-processed value by two products and a sum, or by a sum, a difference, one product by a twiddle, and a sum")
_REAL_OUT_BOUNDARIES = {
    "twiddles": _TWIDDLES,
    "butterflies": Boundary(
        "butterfly",
        _PASSES + _radix_table(0, _COMPLEX_RADICES, 13) + "; for the real outputs also the backward real passes: "
        + _radix_table(2, _REAL_RADICES, 7) + "; and at even n the packed form: " + _PACKED_OUT,
    ),
    "scale": _SCALE,
}
_COMPLEX_BOUNDARIES = {
    "twiddles": _TWIDDLES,
    "butterflies": Boundary("butterfly", _PASSES + _radix_table(0, _COMPLEX_RADICES, 13)),
    "scale": _SCALE,
}
_WEIGHTED_BOUNDARIES = {
    **_BOUNDARIES,
    "weights": Boundary("round", "the outputs 1 to n - (n//2 + 1) of the Hermitian axis doubled, exactly but for overflow, after the "
                                 "transform, between its axes, or with the scale's product"),
}
for _op, (_kind, *_) in _FORMS.items():
    # real outputs (irfft, hfft): the backward real passes, and the backward a real-input transform of grad, as rfft's,
    # with the weights; otherwise the backward a complex transform of grad (proofs/fft.md, Backward)
    _real = _kind == _REAL
    register(OpSpec(_op, boundaries=_REAL_OUT_BOUNDARIES if _real else _BOUNDARIES, guarantee="correctly_rounded"))
    register(OpSpec(f"{_op}.backward", boundaries=_WEIGHTED_BOUNDARIES if _real else _COMPLEX_BOUNDARIES, guarantee="correctly_rounded",
                    limitations=(NO_INTEGER_GRADIENT,)))


@ieee
def fft(x, n: int | tuple | None = None, axis: int | tuple = -1, norm: str | None = None, *, dtype: Format | str | None = None,
        rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Discrete Fourier transform along ``axis``: ``X_k = s sum_{j<n} x_j exp(-2 pi i j k / n)``.

    ``x`` is trimmed, or padded with zeros at the end, to ``n`` along ``axis`` (by default its
    length there). The scale ``s`` is 1 for ``norm="backward"`` (or None), ``1/sqrt(n)`` for
    "ortho" and ``1/n`` for "forward".

    ``axis`` may also be a tuple of distinct axes, transformed at once with the phase summed
    over them, and ``n`` then None or a tuple of the same length (an entry of -1 meaning the
    axis's length); the scale uses V, the product of the lengths. An int ``n`` needs an int
    ``axis``, and ``axis=None`` is an error: ``torch.fft.fftn(x)`` is ``fft(x, axis=tuple(range(
    x.ndim)))``, ``fftn(x, s)`` is ``fft(x, n=s, axis=...)`` over the last ``len(s)`` axes, and
    ``fft2`` takes ``axis=(-2, -1)``. With ``axis=()`` the output is the input, rounded to the
    output format. A real input transforms as the complex input with
    imaginary parts 0, and integers and bools by their exact values. The output is complex:
    complex32 for float16 and complex32 inputs, complex128 for float64 and complex128 ones,
    complex64 for bfloat16, float32, complex64, integer, and bool ones, or ``dtype``; a float8
    input is a TypeError.

    Every part of every output is the exact value correctly rounded once: each is enclosed by
    an interval transform, a part whose enclosure does not decide its rounding is proven exactly
    zero, exactly rational (and then rounded from its exact value, ties and values on a
    rounding boundary included), or irrational by number theoretic transforms of the scaled
    inputs modulo primes, and the irrational ones are refined until they round; no precision
    cap applies. An exact zero is +0, or -0 when rounding toward -inf. Inputs with infinities or
    NaN follow IEEE rules on the exact sums, where a coefficient part that is exactly 0 adds no
    term.

    ``tolerance()`` bounds every implementation that computes the transform by passes of
    butterflies for some factorization of n into the radices 2, 3, 4, 5, 7, 8, and 11, and
    primes of 13 or more (a real input also by real passes, or at even n packed into n/2
    complex values and recombined), with each radix's butterflies within its stated accuracy,
    twiddle factors within ``ulps`` units of the compute format's unit roundoff (2 by default
    for float32 and narrower compute formats, 10 for float64), each product by a twiddle
    computed in the compute format (each part from at most two products and a sum, fused or
    not), and the scale's factor held within three roundings and its product rounded once in
    the compute format (``proofs/fft.md``). Over several axes the implementation runs them one
    after another, each in one of these forms, with the scale in at most one stage per axis.
    The bound is the same under both standards: no index-order accumulation is shared by FFT
    algorithms, so there is no ``normal()``. A transform with an infinite or NaN input admits
    an infinity or NaN at every part. ``x`` may also be an earlier result, as ``Result``
    describes.

    JAX's ``jnp.fft.fft`` and ``jnp.fft.fftn`` round as this tolerance allows at every norm,
    but over three axes or more jnp's factor ``c``, computed from the lengths' product in the
    output format, may take more than three roundings (partial products whose odd parts pass
    2**24 in float32); there ``multiply(fft(x, n, axis, "backward"), c)``, JAX's own sequence at
    every size, bounds it (the names as ``ifft``'s docstring gives them). JAX's CPU kernels
    flush subnormals, so check its outputs with ``flush_to_zero=True``.
    """
    return _transform("fft", x, n, axis, norm, dtype, rounding, overflow, workers)


@ieee
def ifft(X, n: int | tuple | None = None, axis: int | tuple = -1, norm: str | None = None, *, dtype: Format | str | None = None,
         rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """Inverse discrete Fourier transform along ``axis``: ``x_k = s sum_{j<n} X_j exp(+2 pi i j k / n)``.

    As ``fft``, with the sign of the exponent reversed and the scale ``1/n`` for
    ``norm="backward"`` (or None), ``1/sqrt(n)`` for "ortho" and 1 for "forward".

    JAX's forms that round where this tolerance does not budget (its ``1/n``, then its norm
    factor), as chains of calls whose tolerances bound them:

    - ``jnp.fft.ifft``, ``jnp.fft.ifftn`` at "ortho" and "forward": ``multiply(ifft(X, n, axis, "backward"), c)``
    """
    return _transform("ifft", X, n, axis, norm, dtype, rounding, overflow, workers)


@ieee
def rfft(x, n: int | tuple | None = None, axis: int | tuple = -1, norm: str | None = None, *, dtype: Format | str | None = None,
         rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """The half spectrum of a real input along ``axis``: ``fft``'s ``X_k`` for ``k <= n//2``.

    As ``fft`` (scale, padding, axes, formats, reference, and tolerance), for a real, integer,
    or bool input; a complex input is a TypeError. The other half is the conjugate of this one.
    Over several axes the half is taken on the last entry of ``axis``. JAX's ``jnp.fft.rfft``
    and ``jnp.fft.rfftn`` round as this tolerance allows at every norm, but over three axes or
    more jnp's factor ``c`` may take more than three roundings (as ``fft``'s docstring says);
    there ``multiply(rfft(x, n, axis, "backward"), c)``, JAX's own sequence, bounds it.
    """
    return _transform("rfft", x, n, axis, norm, dtype, rounding, overflow, workers)


@ieee
def ihfft(x, n: int | tuple | None = None, axis: int | tuple = -1, norm: str | None = None, *, dtype: Format | str | None = None,
          rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """The half spectrum of a real input by the inverse transform: ``ifft``'s ``x_k`` for
    ``k <= n//2``, the conjugate of ``rfft`` with ``ifft``'s scale.

    As ``rfft``, with the sign of the exponent reversed and ``ifft``'s scale.

    JAX's form that rounds where this tolerance does not budget (its norm factor, then ``1/n``),
    as a chain of calls whose tolerances bound it:

    - ``jnp.fft.ihfft`` at "ortho" and "forward": ``multiply(multiply(ihfft(x, n, axis, "forward"), c), inv_n)``
    """
    return _transform("ihfft", x, n, axis, norm, dtype, rounding, overflow, workers)


@ieee
def irfft(X, n: int | tuple | None = None, axis: int | tuple = -1, norm: str | None = None, *, dtype: Format | str | None = None,
          rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """The n real values whose half spectrum is ``X``, along ``axis``:
    ``y_j = s Re(sum_{k <= n//2} c_k X_k exp(+2 pi i j k / n))``, with ``c_k = 1`` at ``k = 0``
    and (for even n) ``k = n/2``, and 2 otherwise.

    ``X`` is trimmed, or padded with zeros at the end, to ``n//2 + 1`` entries along ``axis``;
    ``n`` defaults to ``2 (m - 1)`` for ``m`` entries. Over several axes this holds for the
    last entry of ``axis`` (the Hermitian axis), whose weight ``c_k`` applies, and the
    others transform in full, as ``fft``'s axes do. So along one axis the imaginary parts at
    ``k = 0`` and ``k = n/2`` add nothing, whatever they are; over several axes only where each
    other index is 0 or half its axis's length. The scale is ``ifft``'s. A real input is the
    complex input with imaginary parts 0, and integers and bools are their exact values. The
    output is real: float16 for complex32 and float16 inputs, float64 for complex128 and
    float64 ones, float32 for bfloat16, float32, complex64, integer, and bool ones, or ``dtype``;
    a float8 input is a TypeError.

    The reference is that of ``ifft`` of the weighted input ``c_k X_k`` (padded to n), real
    parts only, so every output is the exact value correctly rounded once. ``tolerance()``
    bounds every implementation that computes it by complex passes, by the backward real
    passes, or at even n packed into a complex transform of n/2 (the "butterflies" boundary),
    as ``fft``'s does; the mass is the weighted input's.

    JAX's forms that round where this tolerance does not budget (its ``1/n``, then its norm
    factor), as chains of calls whose tolerances bound them:

    - ``jnp.fft.irfft``, ``jnp.fft.irfftn`` at "ortho" and "forward": ``multiply(irfft(X, n, axis, "backward"), c)``
    """
    return _transform("irfft", X, n, axis, norm, dtype, rounding, overflow, workers)


@ieee
def hfft(x, n: int | tuple | None = None, axis: int | tuple = -1, norm: str | None = None, *, dtype: Format | str | None = None,
         rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
    """The n real values of the forward transform of a Hermitian signal whose half is ``x``:
    ``y_j = s Re(sum_{k <= n//2} c_k X_k exp(-2 pi i j k / n))``.

    As ``irfft``, with the sign of the exponent reversed and ``fft``'s scale.

    JAX's form, which rounds where this tolerance does not budget (its ``1/n``, its norm factor,
    and ``n``), as a chain of calls whose tolerances bound it:

    - ``jnp.fft.hfft`` at every norm: ``multiply(multiply(hfft(x, n, axis, "forward"), c), n_r)``
    """
    return _transform("hfft", x, n, axis, norm, dtype, rounding, overflow, workers)


_BACKWARD_FIRST = {
    "fft": "Gradient of ``fft``: ``grad_x_j = s sum_k grad_k exp(+2 pi i j k / n)``, ``fft``'s scale ``s`` with the opposite sign, as\n"
           "    PyTorch's ``_fft_c2c`` backward computes it; for a real ``x`` its real part.",
    "ifft": "Gradient of ``ifft``: ``grad_X_j = s sum_k grad_k exp(-2 pi i j k / n)``, ``ifft``'s scale ``s`` with the opposite sign,\n"
            "    as PyTorch's ``_fft_c2c`` backward computes it; for a real ``X`` its real part.",
    "rfft": "Gradient of ``rfft``: the real part of ``s sum_k grad_k exp(+2 pi i j k / n)``, ``grad`` filled with zeros from\n"
            "    ``n//2 + 1`` to ``n`` on the Hermitian axis, as PyTorch's ``_fft_r2c`` backward computes it.",
    "ihfft": "Gradient of ``ihfft``: the real part of ``s sum_k grad_k exp(-2 pi i j k / n)``, ``grad`` filled with zeros from\n"
             "    ``n//2 + 1`` to ``n`` on the Hermitian axis, as PyTorch's backwards of ``_fft_r2c`` and the conjugate compute it.",
    "irfft": "Gradient of ``irfft``: ``grad_X_k = c_k s sum_j grad_j exp(-2 pi i j k / n)`` for ``k <= n//2``, with ``irfft``'s\n"
             "    weights ``c_k`` and scale ``s``, for the real ``grad``; for a real ``X`` its real part. PyTorch's ``_fft_c2r``\n"
             "    backward computes the transform (``_fft_r2c``) and then doubles the weighted entries.",
    "hfft": "Gradient of ``hfft``: ``grad_x_k = c_k s sum_j grad_j exp(+2 pi i j k / n)`` for ``k <= n//2``, with ``hfft``'s\n"
            "    weights ``c_k`` and scale ``s``, for the real ``grad``; for a real ``x`` its real part. PyTorch's backwards of\n"
            "    ``_fft_c2r`` and the conjugate compute the transform (``_fft_r2c``) and then double the weighted entries.",
}
_BACKWARD_JAX = {
    "fft": '- ``jnp.fft.fft``, ``jnp.fft.fftn`` at "ortho" and "forward": ``fft.backward(x, multiply(g, c), n, axis)``',
    "ifft": '- ``jnp.fft.ifft``, ``jnp.fft.ifftn`` at "ortho" and "forward": ``ifft.backward(X, multiply(g, c), n, axis)``',
    "rfft": '- ``jnp.fft.rfft``, ``jnp.fft.rfftn`` at every norm: ``multiply(irfft(multiply(multiply(g, c), w), n, axis), N)``; with four\n'
            '      axes or more: ``multiply(irfft(multiply(ifft(multiply(g, c), axis=outer, norm="forward"), w), n_inner, inner), N_inner)``',
    "ihfft": '- ``jnp.fft.ihfft`` at every norm: ``multiply(irfft(multiply(multiply(multiply(conj(g), inv_n), c), w), n, axis), n_r)``',
    "irfft": '- ``jnp.fft.irfft``, ``jnp.fft.irfftn`` at "ortho" and "forward": ``irfft.backward(X, multiply(g, c), n, axis)``',
    "hfft": '- ``jnp.fft.hfft`` at every norm: ``hfft.backward(x, multiply(multiply(g, n_r), c), n, axis, "forward")``',
}
_JAX_NAMES = """
    The names: the operations as ``exactref.fft`` and ``exactref.multiply`` have them; ``n``
    the lengths (a tuple over several axes); ``N`` their product and ``n_r`` the last length,
    each as the real output format holds it (JAX converts a Python int to the array's format,
    rounding it past 2**24 in float32), and ``inv_n`` the output format's ``1/n`` on the last
    axis; ``c`` jnp's norm factor, as its ``_fft_norm`` computes it in the output format (1 for
    None and "backward"); ``w`` an array of ``g``'s shape and format, 1 at 0 and, for even
    ``n``, ``n/2`` on the Hermitian axis, 1/2 elsewhere; ``conj(g)`` formed exactly; and for
    four axes or more JAX's split, ``inner`` its last two (three for five or more), ``outer``
    the others, ``n_inner`` the inner lengths and ``N_inner`` their product, as ``N`` is held.
    rfft's and ihfft's chains end in ``irfft``, whose output has the transform's lengths: the
    gradient is that, +0 where ``x`` is longer and cut where it is shorter. JAX's CPU kernels
    flush subnormals, so check its outputs with ``flush_to_zero=True`` (``proofs/fft.md``,
    Backward, JAX's forms).
    """
_BACKWARD_REST = """

    Over several axes the sums run over every transformed axis, the Hermitian axis the last.
    The gradient has the input's shape: +0 at the entries the forward trimmed (index ``n`` or
    more on an axis), and the gradients of the entries it padded are dropped. This is
    PyTorch's convention, ``dL/dRe + i dL/dIm`` for a complex input and the real part for a
    real one; JAX's ``vjp`` at a cotangent ``t`` is the conjugate of this gradient at
    ``conj(t)``.

    The result holds the gradient by name, as every backward's: ``grad_x``, or ``grad_X`` for
    ifft and irfft (``result.rounded.grad_x``; ``covers`` takes ``{"grad_x": output}``, and
    ``result["grad_x"]`` is a result of its own, which can be another operation's input).

    ``grad`` has the forward output's shape and kind, in any format of that kind. The input
    gives only its shape and format (a linear map's gradient does not depend on the input's
    values), and both may be earlier results. The output's format is ``dtype``, by default the
    input's, of the input's kind. An integer or bool input has no gradient: a TypeError.

    Every part is the exact value correctly rounded once: the forward's reference applied to
    ``grad``'s transform, a weighted part doubled exactly before its rounding. ``tolerance()``
    bounds every implementation that computes ``grad``'s transform as the forward's tolerance
    describes and then takes real parts or doubles the weighted parts, after the transform or
    between its axes; a weighted part's bound is twice its transform's (``proofs/fft.md``,
    Backward).
    """


def _backward_function(op: str):
    """``op``'s standalone backward, ``op.backward``."""

    if _FORMS[op][3] == "grad_X":  # the input named X, as the registry names ifft's and irfft's
        @ieee
        def backward(X, grad, n: int | tuple | None = None, axis: int | tuple = -1, norm: str | None = None, *, dtype: Format | str | None = None,
                     rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
            return _backward(op, X, grad, n, axis, norm, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)
    else:
        @ieee
        def backward(x, grad, n: int | tuple | None = None, axis: int | tuple = -1, norm: str | None = None, *, dtype: Format | str | None = None,
                     rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, workers: int | None = None) -> Result:
            return _backward(op, x, grad, n, axis, norm, dtype=dtype, rounding=rounding, overflow=overflow, workers=workers)

    backward.__name__ = backward.__qualname__ = f"{op}_backward"
    backward.__doc__ = (_BACKWARD_FIRST[op] + _BACKWARD_REST.rstrip() + "\n\n    JAX's gradients in this convention, conj(vjp(conj(g))), "
                        "that round where this tolerance does not\n    budget, as chains of calls whose tolerances bound them:\n\n    "
                        + _BACKWARD_JAX[op] + "\n" + _JAX_NAMES)
    return backward


for _function in (fft, ifft, rfft, ihfft, irfft, hfft):
    _function.backward = _BACKWARDS[_function.__name__] = _backward_function(_function.__name__)
for _function in (ifft, ihfft, irfft, hfft):
    # Python 3.13 and newer dedent a compiled docstring: the names take its indentation
    _indent = "    " if any(line.startswith("    ") for line in _function.__doc__.splitlines()[1:]) else ""
    _function.__doc__ = _function.__doc__.rstrip() + "\n\n" + textwrap.indent(textwrap.dedent(_JAX_NAMES).strip(), _indent) + "\n"


def _output_format(op: str, dtype, fmt: Format, kind: int) -> Format:
    """``op``'s output format: ``dtype``, or the default for the input format ``fmt``: complex, or the real format of
    that complex one for irfft and hfft."""
    if fmt.kind == "complex" and kind == _HALF:
        raise TypeError(f"{op} takes a real input, got {fmt.name}")
    if fmt.kind == "complex" or (fmt.kind == "float" and fmt.name in _REAL_FLOATS):
        default = complex32 if fmt.name in ("float16", "complex32") else complex128 if fmt.name in ("float64", "complex128") else complex64
    elif fmt.kind in ("int", "bool"):
        default = complex64
    else:
        raise TypeError(f"{op} does not take {fmt.name} input")
    if kind == _REAL:
        default = default.component
    if dtype is None:
        return default
    out = get_format(dtype)
    if kind == _REAL and (out.kind != "float" or out.name not in _REAL_FLOATS):
        raise TypeError(f"{op}'s output dtype must be one of {', '.join(_REAL_FLOATS)}, got {out.name}")
    if kind != _REAL and out.kind != "complex":
        raise TypeError(f"{op}'s output dtype must be complex, got {out.name}")
    return out


def _scale(op: str, norm, inverse: bool) -> int:
    if norm not in _NORMS:
        raise ValueError(f'{op}: norm must be "backward", "ortho", or "forward" (or None), got {norm!r}')
    if norm == "ortho":
        return _BY_SQRT
    return (_BY_N if norm == "forward" else _ONE) if not inverse else (_ONE if norm == "forward" else _BY_N)


def _chunks(items: int, workers: int | None) -> list[tuple[int, int]]:
    """Block ranges for the threads: about four per worker."""
    count = max(1, min(items, 4 * (_native.default_workers() if workers is None else max(workers, 1))))
    bounds = [items * i // count for i in range(count + 1)]
    return [(bounds[i], bounds[i + 1]) for i in range(count) if bounds[i] < bounds[i + 1]]


def _tiled(blocks: int, elements: int, workers: int | None) -> bool:
    """Whether each block's work runs in tiles on the threads: fewer blocks than workers, but at least one, each of
    _STAGED_FROM elements or more."""
    return 0 < blocks < (_native.default_workers() if workers is None else workers) and elements >= _STAGED_FROM


def _is_int(v) -> bool:
    try:
        operator.index(v)
    except TypeError:
        return False
    return True


def _axes_and_lengths(op: str, shape: tuple, axis, n, kind: int) -> tuple[list[int], list[int]]:
    """The transformed axes, in the given order (the last the Hermitian axis), and their lengths: an int ``axis`` with
    ``n`` None or an int, or a tuple of distinct axes with ``n`` None or a tuple of the same length whose entries are
    >= 1 or -1 (the default length, as PyTorch's ``s``); ``axis=()`` only for fft and ifft. A length defaults to the
    axis's size m, and on irfft's and hfft's Hermitian axis to 2 (m - 1)."""
    ndim = len(shape)
    if _is_int(axis):
        if n is not None and not _is_int(n):
            raise TypeError(f"{op}: an int axis takes an int n (or None), got {n!r}")
        if ndim == 0:
            raise ValueError(f"{op} needs at least one dimension")
        axes, given = wrap_axes((axis,), ndim, ndim, axis), [n]
    elif isinstance(axis, (tuple, list)):
        if n is not None and (_is_int(n) or not isinstance(n, (tuple, list)) or len(n) != len(axis)):
            raise TypeError(f"{op}: a tuple axis takes a tuple n of the same length (or None), got {n!r}")
        if not axis and kind != _C2C:
            raise ValueError(f"{op} must transform at least one axis")
        axes, given = wrap_axes(axis, ndim, ndim, axis), list(n) if n is not None else [None] * len(axis)
    else:
        raise TypeError(f"{op}: axis must be an int or a tuple of ints, got {axis!r}")
    lengths = []
    for a, (ax, v) in enumerate(zip(axes, given)):
        m, hermitian = shape[ax], kind == _REAL and a == len(axes) - 1
        default = 2 * (m - 1) if hermitian else m
        v = default if v is None or (not _is_int(axis) and operator.index(v) == -1) else operator.index(v)
        if v < 1:
            raise ValueError(f"{op} needs n >= 1, got {v}" + (" (the axis is empty: give n)" if not m else " (give n)" if hermitian else ""))
        lengths.append(v)
    return axes, lengths


def _forward_args(op: str, x, n, axis, norm, dtype) -> tuple:
    """``op``'s transform of x: (the operand, the geometry, the sign, the scale code, the output format)."""
    kind, inverse, _, _ = _FORMS[op]
    source = operand(x)
    X = source.array
    out = _output_format(op, dtype, X.dtype, kind)
    code = _scale(op, norm, inverse)
    axes, lengths = _axes_and_lengths(op, X.shape, axis, n, kind)
    return source, (tuple(X.shape), tuple(axes), tuple(lengths), None, 0), 1 if inverse else -1, code, out


def _transform(op: str, x, n, axis, norm, dtype, rounding: Rounding, overflow, workers: int | None) -> Result:
    kind, _, name, _ = _FORMS[op]
    source, geometry, sign, code, out = _forward_args(op, x, n, axis, norm, dtype)
    X = source.array

    def backward(grad, **options):
        # the public backward (in the default floating-point environment), on the input as the forward read it
        return _BACKWARDS[op](X, grad, n=n, axis=axis, norm=norm, **options)

    return _run(op, name, source, geometry, kind, sign, code, out, rounding, overflow, workers, backward)


def _backward(op: str, x, grad, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
              overflow: str | None = None, workers: int | None = None) -> Result:
    """``op``'s gradient at x for the output gradient grad (proofs/fft.md, Backward): one transform of grad with the
    opposite sign and the forward's scale, its real parts for a real x, the Hermitian axis's weights for irfft and hfft,
    and x's lengths, +0 past the transform's outputs."""
    G, geometry, kind, sign, code, out, name = _backward_args(op, x, grad, n, axis, norm, dtype)
    return _run(f"{op}.backward", name, G, geometry, kind, sign, code, out, rounding, overflow, workers, None, named=True)


def _backward_args(op: str, x, grad, n, axis, norm, dtype) -> tuple:
    """``op``'s backward as one transform of grad: (the operand, the geometry, the kind, the sign, the scale code, the
    output format, the gradient's name)."""
    kind, inverse, _, name = _FORMS[op]
    source = operand(x)
    X = source.array
    fmt = X.dtype
    forward_out = _output_format(op, None, fmt, kind)
    code = _scale(op, norm, inverse)
    out = fmt if dtype is None else get_format(dtype)
    if fmt.kind in ("float", "complex") and (out.kind != fmt.kind or (out.kind == "float" and out.name not in _REAL_FLOATS)):
        raise TypeError(f"{op}.backward's dtype must be {'complex' if fmt.kind == 'complex' else 'one of ' + ', '.join(_REAL_FLOATS)}, as x is, "
                        f"got {out.name}")
    axes, lengths = _axes_and_lengths(op, X.shape, axis, n, kind)
    shape = list(X.shape)
    for a, ax in enumerate(axes):
        shape[ax] = lengths[a] // 2 + 1 if kind == _HALF and a == len(axes) - 1 else lengths[a]
    G = grad_operand(op, grad, tuple(shape), fmt, forward_out.kind)
    # rfft's and ihfft's grad is zero-filled on the Hermitian axis by the complex transform's reads; irfft's and hfft's
    # real grad has a real-input transform, kept for the half spectrum
    flags = (_REAL_PARTS if fmt.kind == "float" else 0) | (_WEIGHTED if kind == _REAL else 0)
    geometry = (tuple(G.array.shape), tuple(axes), tuple(lengths), tuple(X.shape[ax] for ax in axes), flags)
    return G, geometry, _HALF if kind == _REAL else _C2C, -1 if inverse else 1, code, out, name


def _run(op: str, name: str, source, geometry: tuple, kind: int, sign: int, code: int, out: Format, rounding: Rounding, overflow,
         workers: int | None, backward, named: bool = False) -> Result:
    """One transform (csrc/fft.c) of the operand ``source`` with geometry (input shape, axes, lengths, output lengths or
    None, options), kind, sign, and scale code, rounded to ``out``: its result's output ``name``, held by name for a
    backward (``named``), as every backward's gradients are."""
    rounded, exact, tolerance = _reference(op, name, source, geometry, kind, sign, code, out, rounding, overflow, workers)
    return Result(op, "correctly_rounded", {name: rounded}, {name: exact}, tolerance, backward, named=named)


def _reference(op: str, name: str, source, geometry: tuple, kind: int, sign: int, code: int, out: Format, rounding: Rounding, overflow,
               workers: int | None, plan: tuple | None = None) -> tuple:
    """``_run``'s transform: (the rounded output, the exact output, and the bounds callback of a Result), its bounds
    the definition's, or with ``plan`` (csrc/fft.c's codes) a named algorithm's (proofs/fft.md, Algorithms)."""
    X = source.array
    options = encode_options(out, rounding, overflow)
    in_shape, axes, lengths, full, flags = geometry
    outs = [lengths[a] // 2 + 1 if kind == _HALF and a == len(axes) - 1 else lengths[a] for a in range(len(axes))]
    if full is None:
        full = outs
    shape = list(in_shape)
    for a, ax in enumerate(axes):
        shape[ax] = full[a]
    shape = tuple(shape)
    blocks = math.prod(X.shape[i] for i in range(X.ndim) if i not in axes)
    oparts = 1 if kind == _REAL or flags & _REAL_PARTS else 2
    parts = 2 if X.dtype.kind == "complex" else 1
    # a bool's byte reads as uint8
    component, fmt = _part_format(out), uint8 if X.dtype.kind == "bool" else _part_format(X.dtype)
    rnd, ovf = _float_codes(component, options["rounding"], options["overflow"])
    data, big = bytes(X.buffer), X.byteorder == "big"
    chunks = _chunks(blocks, workers)
    args = (data, fmt._layout, big, *geometry, kind, parts, sign, code, component._layout, rnd, ovf, start_precision(component))
    if _tiled(blocks, math.prod(lengths), workers):
        found = [_staged(args, b, workers) for b in range(blocks)]
    else:
        found = _native.run([functools.partial(_native.fft_reference, *args, b0, b1) for b0, b1 in chunks], workers)
    if any(f[3] for f in found):
        raise ReferenceUnavailableError(f"{op} over a transform of {math.prod(lengths)} elements: its exact pass needs more 62-bit primes "
                                        "p = 1 mod the transform's order than exist (proofs/fft.md, The exact pass)")
    enc, flg, mids = (_layout(b"".join(f[i] for f in found), geometry, kind, oparts, unit) for i, unit in enumerate((component.itemsize, 1, 24)))
    count = math.prod(shape) * oparts
    real = oparts == 1
    rounded = Array(out, shape, enc)
    exact = ExactArray._from_storage(shape, out.components, flg, mids)

    def tolerance(compute, ulps, flush, standard, workers=None):
        radius = unflagged_radius(source, compute, ulps, flush, standard, workers)
        F = compute_format(compute, out)
        allowance = tolerance_ulps(ulps, 2 if F.precision <= 24 else 10)
        radii = (None, False) if radius is None else (bytes(radius.buffer), radius.byteorder == "big")
        kept = math.prod(min(f, o) for f, o in zip(full, outs))
        tiles = [(b0, b1, 0, kept, None) for b0, b1 in chunks]
        if _tiled(blocks, math.prod(lengths), workers):
            # fewer blocks than workers: each block's input sums in about workers / blocks shares on the threads, then
            # its kept entries in as many ranges, each given the block's sums
            per = -(-(_native.default_workers() if workers is None else workers) // blocks)
            shares = _native.run([functools.partial(_native.fft_tolerance_sums, data, fmt._layout, big, *geometry, kind, parts, radii[0], float64._layout,
                                                    radii[1], F._layout, flush, component._layout, b, i, per, plan is not None)
                                  for b in range(blocks) for i in range(per)], workers)
            sums = [tuple(s for share in shares[b * per:(b + 1) * per] for s in share) for b in range(blocks)]
            tiles = [(b, b + 1, kept * i // per, kept * (i + 1) // per, sums[b]) for b in range(blocks) for i in range(per)
                     if kept * i // per < kept * (i + 1) // per]
        got = _native.run([functools.partial(_native.fft_tolerance, data, fmt._layout, big, *geometry, kind, parts, radii[0], float64._layout, radii[1],
                                             code, F._layout, flush, allowance.numerator, allowance.denominator, component._layout, float64._layout, rnd,
                                             ovf, flg, mids, enc, *tile, plan) for tile in tiles], workers)
        tol, low, high, flags_ = (_layout(b"".join(g[i] for g in got), geometry, kind, oparts, unit)
                                  for i, unit in enumerate((8, component.itemsize, component.itemsize, 1)))
        if real:
            return {name: Bounds(Array(float64, shape, tol), Array(out, shape, low), Array(out, shape, high), Array(uint8, shape, flags_))}
        bounds = Bounds(Array(float64, (count,), tol), Array(component, (count,), low), Array(component, (count,), high), Array(uint8, (count,), flags_))
        return {name: bounds.paired(out, shape)}

    return rounded, exact, tolerance


def _staged(args: tuple, b: int, workers: int | None) -> tuple:
    """Block b's reference by stages whose tiles run on the threads (csrc/fft.c, one large block): (encodings, entry
    flags, entry midpoints, status) as ``fft_reference`` gives one block's, status 1 where too few primes exist."""
    staged = _native.fft_staged(*args, b)
    while (tiles := _native.fft_staged_next(staged)) > 0:
        _native.run([functools.partial(_native.fft_staged_tile, staged, t) for t in range(tiles)], workers)
    if tiles < 0:
        return b"", b"", b"", 1
    return (*_native.fft_staged_result(staged), 0)


def _layout(data: bytes, geometry: tuple, kind: int, parts: int, unit: int) -> bytes:
    """Block-by-block outputs (``parts`` parts per output, ``unit`` bytes each) in the output array's layout, zero bytes
    past the transform's outputs: already so where the transformed axes are the last ones, in order, and every output is
    the transform's."""
    shape, axes, _, full, _ = geometry
    if full is None and axes == tuple(range(len(shape) - len(axes), len(shape))):
        return data
    return _native.fft_layout(data, *geometry, kind, parts, unit)


# ---------------------------------------------------------------- named algorithms (proofs/fft.md, Algorithms)

_PATHS = {"complex": 0, "real": 1, "packed": 2}  # csrc/fft.c's FFT_PATH_* codes
_RADIX, _BLUESTEIN = 0, 1  # csrc/fft.c's FFT_PASS_* codes


def _is_prime(f: int) -> bool:
    return f >= 2 and all(f % q for q in range(2, math.isqrt(f) + 1))


def _check_radix(f, real: bool) -> int:
    """A radix of the definition's tables: complex 2, 3, 4, 5, 7, 8, 11 and primes of 13 or more; real 2, 3, 4, 5 and
    primes of 7 or more (proofs/fft.md, The model; Real inputs)."""
    if isinstance(f, bool) or not _is_int(f):
        raise TypeError(f"a pass is a radix (int) or a Bluestein pass, got {f!r}")
    f = operator.index(f)
    if real and (f in _REAL_RADICES or (f >= 7 and _is_prime(f))):
        return f
    if not real and (f in _COMPLEX_RADICES or (f >= 13 and _is_prime(f))):
        return f
    supported = "2, 3, 4, 5, and primes of 7 or more" if real else "2, 3, 4, 5, 7, 8, 11, and primes of 13 or more"
    raise ValueError(f"radix {f} is not one of the {'real' if real else 'complex'} passes' radices: {supported}")


@dataclasses.dataclass(frozen=True)
class Bluestein:
    """A Bluestein pass in an FFT algorithm's plan (proofs/fft.md, Bluestein passes): the transform of ``length`` p
    values as a cyclic convolution of ``padded`` length n2 >= 2p - 1, the convolution's three transforms of n2 by
    passes of ``radices`` (complex radices whose product is n2). pocketfft's padded length is ``good_size_cmplx(2p -
    1)``, DUCC's too."""

    length: int
    padded: int
    radices: tuple

    def __post_init__(self) -> None:
        for name in ("length", "padded"):
            v = getattr(self, name)
            if isinstance(v, bool) or not _is_int(v):
                raise TypeError(f"a Bluestein pass's {name} must be an int, got {v!r}")
            object.__setattr__(self, name, operator.index(v))
        if not isinstance(self.radices, (tuple, list)) or not self.radices:
            raise TypeError(f"a Bluestein pass's radices must be a non-empty sequence of ints, got {self.radices!r}")
        radices = tuple(_check_radix(f, False) for f in self.radices)
        object.__setattr__(self, "radices", radices)
        if self.length < 2:
            raise ValueError(f"a Bluestein pass has length 2 or more, got {self.length}")
        if self.padded < 2 * self.length - 1:
            raise ValueError(f"a Bluestein pass of {self.length} needs a padded length of at least {2 * self.length - 1}, got {self.padded}")
        if math.prod(radices) != self.padded:
            raise ValueError(f"a Bluestein pass's radices {radices} multiply to {math.prod(radices)}, not its padded length {self.padded}")


def _axis_plans(plan) -> tuple:
    """A plan as one tuple of passes per axis: a sequence of passes (one axis), or of such sequences (several)."""
    if not isinstance(plan, (tuple, list)):
        raise TypeError(f"a plan is a sequence of passes, or one such sequence per axis, got {plan!r}")
    several = bool(plan) and all(isinstance(p, (tuple, list)) for p in plan)
    axes = plan if several else [plan]
    for passes in axes:
        if not isinstance(passes, (tuple, list)):
            raise TypeError(f"a plan for several axes has a sequence of passes for each, got {passes!r}")
    return tuple(tuple(passes) for passes in axes)


def _checked_plans(plans: tuple, path: str) -> tuple:
    """Each axis's passes checked: radices of the complex passes, or on the last axis of the real passes' table where
    its path is "real"."""
    out = []
    for a, passes in enumerate(plans):
        real = a == len(plans) - 1 and path == "real"
        out.append(tuple(p if isinstance(p, Bluestein) else _check_radix(p, real) for p in passes))
    return tuple(out)


def _plan_text(passes: tuple) -> str:
    def one(p) -> str:
        if isinstance(p, Bluestein):
            return f"a Bluestein pass of {p.length} through {p.padded} ({', '.join(map(str, p.radices))})"
        return str(p)

    return ", ".join(map(one, passes)) if passes else "no passes"


class _FFTAlgorithm(Algorithm):
    """An implementation of one transform known by its plan (proofs/fft.md, Algorithms): for each transformed axis,
    in the order of ``axis``, the passes that compute it. Shared by the six transforms' classes.

    The reference is unchanged (the operation's own); an algorithm has only bounds (``tolerance()``, ``finite_range()``,
    ``may_be()``, and ``covers()``, each with a ``backward_`` form). It has no ``run()``: no algorithm here fixes its
    twiddles' rounding."""

    op: str

    def __init__(self, plan, path: str = "complex", *, backward_plan=None, backward_path: str | None = None) -> None:
        real_out = _FORMS[self.op][0] == _REAL
        if path not in _PATHS:
            raise ValueError(f'{self.op}: path must be "complex", "real", or "packed", got {path!r}')
        self.path = path
        self.plan = _checked_plans(_axis_plans(plan), path)
        if backward_path is None:
            backward_path = path if real_out else "complex"
        if backward_path not in _PATHS:
            raise ValueError(f'{self.op}: backward_path must be "complex", "real", or "packed", got {backward_path!r}')
        if backward_path != "complex" and not real_out:
            raise ValueError(f"{self.op}'s backward is a transform of a complex gradient: its path is complex, got {backward_path!r}")
        self.backward_path = backward_path
        self.backward_plan = None if backward_plan is None else _checked_plans(_axis_plans(backward_plan), backward_path)
        if backward_plan is None and backward_path != path:
            # the backward reuses the forward's plan on its own path, so its radices are checked against that path's
            _checked_plans(self.plan, backward_path)
        bluestein = any(isinstance(p, Bluestein) for passes in self.plan for p in passes)
        self.name = f"{self.op}_{'bluestein' if bluestein else 'mixed_radix'}"
        axes = "; ".join(_plan_text(passes) for passes in self.plan)
        where = {"complex": "", "real": ", the last axis by the real passes", "packed": ", the last axis by the packed form of n/2"}[path]
        self.description = f"{self.op} by passes {axes}{where}"

    def _codes(self, plans: tuple, path: str, lengths: tuple, real: bool) -> tuple:
        """csrc/fft.c's codes of plans for a transform of these lengths; real where the last axis's path may be real."""
        if len(plans) != len(lengths):
            raise ValueError(f"{self.name} has plans for {len(plans)} axes, the call transforms {len(lengths)}")
        codes = []
        for a, (passes, n) in enumerate(zip(plans, lengths)):
            axis_path = path if a == len(lengths) - 1 else "complex"
            if axis_path != "complex" and not real:
                raise ValueError(f"{self.name}: the {axis_path!r} path needs a real input")
            if axis_path == "packed" and n % 2:
                raise ValueError(f"{self.name}: the packed form needs an even length, got {n}")
            target = n // 2 if axis_path == "packed" else n
            product = math.prod(p.length if isinstance(p, Bluestein) else p for p in passes)
            if product != target:
                raise ValueError(f"{self.name}: the passes of axis {a} multiply to {product}, its transform has length {target}")
            codes += [_PATHS[axis_path], len(passes)]
            for p in passes:
                codes += [_BLUESTEIN, p.length, p.padded, len(p.radices), *p.radices] if isinstance(p, Bluestein) else [_RADIX, p]
        return tuple(codes)

    @ieee
    def error_model(self, compute: Format | str, norm=None, *, ulps=None, flush_to_zero: bool = False) -> ErrorModel:
        """The plan's error formula for its lengths, in the compute format ``compute`` (a complex one's parts' format)
        with the operation's ``norm``: ``|error| <= relative * M + absolute`` for each part before its final rounding,
        M the inputs' mass (proofs/fft.md, Algorithms, The error model). It is the first form of the bound, for exact
        inputs; ``tolerance()`` also takes the second, against sqrt(n) times the inputs' 2-norm, where that is smaller.
        ``ulps`` and ``flush_to_zero`` are as in ``Result.tolerance``."""
        F = get_format(compute)
        F = F.component if F.kind == "complex" else F
        if F.kind != "float":
            raise TypeError(f"{self.name}'s error model takes a floating-point or complex compute format, got {F.name}")
        check_ulps(ulps)
        kind, inverse, _, _ = _FORMS[self.op]
        lengths = tuple(math.prod(p.length if isinstance(p, Bluestein) else p for p in passes) for passes in self.plan)
        if self.path == "packed":
            lengths = lengths[:-1] + (2 * lengths[-1],)
        real = kind == _HALF or (kind == _C2C and self.path != "complex")
        codes = self._codes(self.plan, self.path, lengths, kind == _REAL or real)
        allowance = tolerance_ulps(ulps, 2 if F.precision <= 24 else 10)
        (rm, re), (am, ae) = _native.fft_error_model(lengths, kind, real, _scale(self.op, norm, inverse), F._layout, flush_to_zero,
                                                     allowance.numerator, allowance.denominator, codes)
        mass = ("sum over the half spectrum of c_k (|Re X_k| + |Im X_k|)" if kind == _REAL else "sum over the inputs of |Re x_j| + |Im x_j|")
        return ErrorModel(Fraction(rm) * Fraction(2) ** re, Fraction(am) * Fraction(2) ** ae, mass)

    def _bounds(self, x, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers) -> tuple:
        """(the output's Bounds, the reference's rounded output) for the forward's arguments."""
        check_ulps(ulps)
        standard = check_standard(standard)
        kind, _, name, _ = _FORMS[self.op]
        source, geometry, sign, code, out = _forward_args(self.op, x, n, axis, norm, dtype)
        codes = self._codes(self.plan, self.path, geometry[2], kind == _REAL or source.array.dtype.kind != "complex")
        rounded, _, bounds = _reference(self.op, name, source, geometry, kind, sign, code, out, rounding, overflow, workers, codes)
        return bounds(compute, ulps, flush_to_zero, standard, workers)[name], rounded

    def _backward_bounds(self, x, grad, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers) -> tuple:
        """(the gradient's name, its Bounds, the reference's rounded gradient) for the backward's arguments, by the
        backward's plan: ``backward_plan``, or the forward's where the backward's transform is of its kind (fft and
        ifft, irfft and hfft, and the complex path of rfft and ihfft)."""
        check_ulps(ulps)
        standard = check_standard(standard)
        plans, path = self.backward_plan, self.backward_path
        if plans is None:
            if self.path != "complex" and _FORMS[self.op][0] != _REAL:
                raise ValueError(f"{self.name}: the backward's transform is complex, the forward's path {self.path!r}: give backward_plan")
            plans = self.plan
        G, geometry, kind, sign, code, out, name = _backward_args(self.op, x, grad, n, axis, norm, dtype)
        codes = self._codes(plans, path, geometry[2], G.array.dtype.kind != "complex")
        rounded, _, bounds = _reference(f"{self.op}.backward", name, G, geometry, kind, sign, code, out, rounding, overflow, workers, codes)
        return name, bounds(compute, ulps, flush_to_zero, standard, workers)[name], rounded

    @ieee
    def tolerance(self, x, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                  overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                  workers: int | None = None) -> Array:
        """Worst-case ``|output - reference|`` per part over this algorithm's finite outputs (``Result.tolerance``).

        The arguments are the operation's (``overflow`` the implementation's overflow mode); ``compute``, ``ulps``,
        ``flush_to_zero``, ``standard``, and ``workers`` are as in ``Result.tolerance``."""
        return self._bounds(x, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers)[0].tolerance

    @ieee
    def finite_range(self, x, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                     overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                     standard: str = "normal", workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output of this algorithm per element, as ``Result.finite_range`` describes; the
        arguments are ``tolerance``'s."""
        found = self._bounds(x, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers)[0]
        return found.low, found.high

    @ieee
    def may_be(self, kind: str, x, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be`` describes;
        the other arguments are ``tolerance``'s."""
        check_kind(kind)
        return self._bounds(x, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers)[0].may_be(kind)

    @ieee
    def covers(self, output, x, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
               workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``, as ``Result.covers`` describes; the other arguments are
        ``tolerance``'s."""
        found, rounded = self._bounds(x, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers)
        return found.covers(checked_output(output, rounded.dtype, rounded.shape))

    @ieee
    def backward_tolerance(self, x, grad, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None,
                           rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                           flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Outputs:
        """Worst-case ``|gradient - reference|`` per part over this algorithm's finite gradients, by name (``grad_x``,
        or ``grad_X`` for ifft and irfft), the backward's transform by ``backward_plan`` (by default the forward's
        plan where its transform is of the forward's kind). The arguments are the operation's backward's; the rest are
        ``tolerance``'s."""
        name, found, _ = self._backward_bounds(x, grad, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers)
        return Outputs({name: found.tolerance})

    @ieee
    def backward_finite_range(self, x, grad, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None,
                              rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None,
                              ulps=None, flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Outputs:
        """The lowest and highest finite gradient per element, by name; the arguments are ``backward_tolerance``'s."""
        name, found, _ = self._backward_bounds(x, grad, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers)
        return Outputs({name: (found.low, found.high)})

    @ieee
    def backward_may_be(self, kind: str, x, grad, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None,
                        rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                        flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Outputs:
        """Where this algorithm's gradient may be ``kind``, by name; the other arguments are ``backward_tolerance``'s."""
        check_kind(kind)
        name, found, _ = self._backward_bounds(x, grad, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard, workers)
        return Outputs({name: found.may_be(kind)})

    @ieee
    def backward_covers(self, gradients: dict, x, grad, n=None, axis=-1, norm=None, *, dtype: Format | str | None = None,
                        rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None, compute: Format | str | None = None, ulps=None,
                        flush_to_zero: bool = False, standard: str = "normal", workers: int | None = None) -> Outputs:
        """For the gradient named in ``gradients`` (``{"grad_x": output}``, or ``grad_X`` for ifft and irfft), where
        this algorithm can produce that value, as ``Result.covers`` describes; the other arguments are
        ``backward_tolerance``'s."""
        name, found, rounded = self._backward_bounds(x, grad, n, axis, norm, dtype, rounding, overflow, compute, ulps, flush_to_zero, standard,
                                                     workers)
        given = named_outputs(gradients, (name,))
        return Outputs({k: found.covers(checked_output(v, rounded.dtype, rounded.shape)) for k, v in given.items()})


class FFTAlgorithm(_FFTAlgorithm):
    """``fft`` by a plan (``_FFTAlgorithm``): ``plan`` the passes of each axis, each a radix or a ``Bluestein`` pass;
    ``path`` "real" or "packed" for a real input's last axis (the real passes, or the packed form, whose plan is for
    n/2), "complex" otherwise; ``backward_plan`` the backward's (a complex transform), needed unless ``path`` is
    "complex", where it defaults to ``plan``."""

    op = "fft"


class IFFTAlgorithm(_FFTAlgorithm):
    """``ifft`` by a plan, as ``FFTAlgorithm``."""

    op = "ifft"


class RFFTAlgorithm(_FFTAlgorithm):
    """``rfft`` by a plan, as ``FFTAlgorithm``: ``path`` the last axis's (its real input's); ``backward_plan`` the
    backward's complex transform, needed unless ``path`` is "complex"."""

    op = "rfft"


class IHFFTAlgorithm(_FFTAlgorithm):
    """``ihfft`` by a plan, as ``RFFTAlgorithm``."""

    op = "ihfft"


class IRFFTAlgorithm(_FFTAlgorithm):
    """``irfft`` by a plan, as ``FFTAlgorithm``: ``path`` the real outputs' ("complex" on W or its Hermitian completion,
    "real" the backward real passes, "packed" the packed real-output form); ``backward_plan`` and ``backward_path`` the
    backward's real-input transform, by default ``plan`` and ``path``."""

    op = "irfft"


class HFFTAlgorithm(_FFTAlgorithm):
    """``hfft`` by a plan, as ``IRFFTAlgorithm``."""

    op = "hfft"
