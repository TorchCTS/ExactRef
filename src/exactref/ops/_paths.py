"""The base of the named algorithms of an elementwise operation of one input, and of two: each query answered from the
results of the algorithm's paths (internal)."""

from __future__ import annotations

from .._array import Array
from .._fenv import ieee
from ..algorithm import Algorithm
from ..formats import Format, Rounding, bool_
from ..result import Result, check_standard, check_ulps
from .any_of import any_of


def _either(found: list[Array]) -> Array:
    """Where any of these bool arrays (one shape) holds: their bytes as integers, joined by OR."""
    first = found[0]
    if len(found) == 1:
        return first
    size = len(first.buffer)
    joined = 0
    for array in found:
        joined |= int.from_bytes(bytes(array.buffer), "little")
    return Array(bool_, first.shape, joined.to_bytes(size, "little"))


def _joined(paths: list[Result]) -> Result:
    """One path's result, or the result whose bounds hold every path's (``any_of``'s)."""
    return paths[0] if len(paths) == 1 else any_of(*paths)


class ElementwiseAlgorithm(Algorithm):
    """A named algorithm of an elementwise operation of one input, answered from the results of its paths: the ways
    an implementation of it may compute an element. ``_forward`` and ``_backward`` give the one path of most
    algorithms; one with more overrides ``_paths`` and ``_backward_paths``. With one path every answer is that
    result's. With more, ``covers`` and ``may_be`` hold where any path's do, so an output passes only where some path
    computes it, and ``tolerance`` and ``finite_range`` are those of the smallest range holding every path's
    (``any_of``'s): the largest distance and the lowest and highest value any path may give."""

    def _forward(self, x, dtype, rounding, overflow, workers) -> Result:
        raise NotImplementedError

    def _backward(self, x, grad, dtype, rounding, overflow, workers) -> Result:
        raise NotImplementedError

    def _paths(self, x, dtype, rounding, overflow, workers) -> list[Result]:
        return [self._forward(x, dtype, rounding, overflow, workers)]

    def _backward_paths(self, x, grad, dtype, rounding, overflow, workers) -> list[Result]:
        return [self._backward(x, grad, dtype, rounding, overflow, workers)]

    def _check(self, standard: str, ulps, compute) -> None:
        """A query's ``standard``, ``ulps`` and ``compute``, checked before any work."""
        check_standard(standard)
        check_ulps(ulps)

    @ieee
    def tolerance(self, x, /, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                  compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                  workers: int | None = None) -> Array:
        """Worst-case ``|output - reference|`` per element (each part of a complex element) over this algorithm's
        finite outputs, the reference being the operation's ``rounded``, as ``Result.tolerance`` describes; the
        arguments are the operation's and ``Result.tolerance``'s."""
        self._check(standard, ulps, compute)
        return _joined(self._paths(x, dtype, rounding, overflow, workers)).tolerance(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                     standard=standard, workers=workers)

    @ieee
    def finite_range(self, x, /, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN, overflow: str | None = None,
                     compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False, standard: str = "normal",
                     workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite output per element (each part of a complex element), as
        ``Result.finite_range`` describes; the arguments are ``tolerance``'s."""
        self._check(standard, ulps, compute)
        return _joined(self._paths(x, dtype, rounding, overflow, workers)).finite_range(compute, ulps=ulps, flush_to_zero=flush_to_zero,
                                                                                        standard=standard, workers=workers)

    @ieee
    def may_be(self, kind: str, x, /, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
               standard: str = "normal", workers: int | None = None) -> Array:
        """Where this algorithm may output ``kind`` (``"+inf"``, ``"-inf"`` or ``"nan"``), as ``Result.may_be``
        describes; the arguments after ``kind`` are ``tolerance``'s."""
        self._check(standard, ulps, compute)
        return _either([r.may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)
                        for r in self._paths(x, dtype, rounding, overflow, workers)])

    @ieee
    def covers(self, output, x, /, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
               overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
               standard: str = "normal", workers: int | None = None) -> Array:
        """Where this algorithm can produce ``output``'s value, as ``Result.covers`` describes; the arguments after
        ``output`` are ``tolerance``'s."""
        self._check(standard, ulps, compute)
        return _either([r.covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)
                        for r in self._paths(x, dtype, rounding, overflow, workers)])

    @ieee
    def backward_tolerance(self, x, /, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                           overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                           standard: str = "normal", workers: int | None = None) -> Array:
        """Worst-case ``|output - reference|`` per element (each part of a complex element) over the finite
        gradients of PyTorch's formula on this algorithm's result, the reference being the operation's backward's
        ``rounded``; the arguments are the backward's and ``Result.tolerance``'s."""
        self._check(standard, ulps, compute)
        return _joined(self._backward_paths(x, grad, dtype, rounding, overflow, workers)).tolerance(
            compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)

    @ieee
    def backward_finite_range(self, x, /, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                              overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                              standard: str = "normal", workers: int | None = None) -> tuple[Array, Array]:
        """The lowest and highest finite gradient per element (each part of a complex element); the arguments are
        ``backward_tolerance``'s."""
        self._check(standard, ulps, compute)
        return _joined(self._backward_paths(x, grad, dtype, rounding, overflow, workers)).finite_range(
            compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)

    @ieee
    def backward_may_be(self, kind: str, x, /, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                        overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                        standard: str = "normal", workers: int | None = None) -> Array:
        """Where the gradient may be ``kind``; the arguments after ``kind`` are ``backward_tolerance``'s."""
        self._check(standard, ulps, compute)
        return _either([r.may_be(kind, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)
                        for r in self._backward_paths(x, grad, dtype, rounding, overflow, workers)])

    @ieee
    def backward_covers(self, output, x, /, grad, *, dtype: Format | str | None = None, rounding: Rounding = Rounding.NEAREST_EVEN,
                        overflow: str | None = None, compute: Format | str | None = None, ulps=None, flush_to_zero: bool = False,
                        standard: str = "normal", workers: int | None = None) -> Array:
        """Where the gradient can be ``output``'s value; the arguments after ``output`` are ``backward_tolerance``'s."""
        self._check(standard, ulps, compute)
        return _either([r.covers(output, compute, ulps=ulps, flush_to_zero=flush_to_zero, standard=standard, workers=workers)
                        for r in self._backward_paths(x, grad, dtype, rounding, overflow, workers)])


class BinaryAlgorithm(ElementwiseAlgorithm):
    """A named algorithm of an elementwise operation of two inputs: its queries take them as ``a, x`` (and the backward's
    the output gradient after them); its paths receive the pair ``(a, x)``."""

    def tolerance(self, a, x, /, **options) -> Array:
        """``ElementwiseAlgorithm.tolerance`` with the inputs ``a, x``."""
        return super().tolerance((a, x), **options)

    def finite_range(self, a, x, /, **options) -> tuple[Array, Array]:
        """``ElementwiseAlgorithm.finite_range`` with the inputs ``a, x``."""
        return super().finite_range((a, x), **options)

    def may_be(self, kind: str, a, x, /, **options) -> Array:
        """``ElementwiseAlgorithm.may_be`` with the inputs ``a, x``."""
        return super().may_be(kind, (a, x), **options)

    def covers(self, output, a, x, /, **options) -> Array:
        """``ElementwiseAlgorithm.covers`` with the inputs ``a, x``."""
        return super().covers(output, (a, x), **options)

    def backward_tolerance(self, a, x, /, grad, **options) -> Array:
        """``ElementwiseAlgorithm.backward_tolerance`` with the inputs ``a, x``."""
        return super().backward_tolerance((a, x), grad, **options)

    def backward_finite_range(self, a, x, /, grad, **options) -> tuple[Array, Array]:
        """``ElementwiseAlgorithm.backward_finite_range`` with the inputs ``a, x``."""
        return super().backward_finite_range((a, x), grad, **options)

    def backward_may_be(self, kind: str, a, x, /, grad, **options) -> Array:
        """``ElementwiseAlgorithm.backward_may_be`` with the inputs ``a, x``."""
        return super().backward_may_be(kind, (a, x), grad, **options)

    def backward_covers(self, output, a, x, /, grad, **options) -> Array:
        """``ElementwiseAlgorithm.backward_covers`` with the inputs ``a, x``."""
        return super().backward_covers(output, (a, x), grad, **options)
