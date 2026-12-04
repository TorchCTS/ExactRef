"""The named algorithms of PyTorch's Linux ARM bfloat16 reciprocal and rsqrt kernels: per element the scalar path,
correctly rounded, or the vector path, Arm's reciprocal estimate (internal; proofs/reciprocal.md and proofs/rsqrt.md,
Arm's reciprocal estimate)."""

from __future__ import annotations

import functools
import math

from .. import _native
from .._array import Array
from ..formats import bfloat16, float64, get_format, uint8
from ..result import Bounds, Result, check_standard, check_ulps
from ._operands import Operand, operand
from ._paths import ElementwiseAlgorithm
from ._rounding import bound_precision
from .any_of import _widest

_TILE = 1 << 16  # elements per call into the C, each on a worker


def _bfloat16_input(name: str, x, dtype) -> Operand:
    """x as an operand, checked to be bfloat16, as is dtype (None or bfloat16): the kernel exists only there."""
    X = operand(x)
    if X.array.dtype != bfloat16:
        raise TypeError(f"{name} describes PyTorch's bfloat16 kernel: the input must be bfloat16, not {X.array.dtype.name}")
    if dtype is not None and get_format(dtype) != bfloat16:
        raise TypeError(f"{name} describes PyTorch's bfloat16 kernel: the output must be bfloat16, not {get_format(dtype).name}")
    return X


def _in_bfloat16(result: Result) -> Result:
    """The result with its bounds those of the compute format bfloat16, whatever the query's: the scalar path's
    steps round in bfloat16."""

    def bounds(compute, ulps, flush, standard, workers=None):
        return result._bounds_of(bfloat16, ulps, flush, standard, workers)

    return result._with_bounds(bounds)


def _data(array: Array) -> tuple:
    return bytes(array.buffer), array.byteorder == "big"


class EstimateAlgorithm(ElementwiseAlgorithm):
    """A kernel with two paths: the scalar one, ``_scalar`` (the operation's own result, its bounds those of the
    compute format bfloat16), and the vector one, Arm's reciprocal estimate (``_code`` as the C numbers it). Each
    path's gradient is PyTorch's formula ``_formula`` on that path's value, measured from ``_scalar_backward``'s
    reference. Subclasses give ``op``, ``name``, ``description`` and those four."""

    _code: int

    def _scalar(self, x, dtype, rounding, overflow, workers) -> Result:
        raise NotImplementedError

    def _scalar_backward(self, x, grad, dtype, rounding, overflow, workers) -> Result:
        raise NotImplementedError

    def _formula(self, r, grad) -> Result:
        """PyTorch's gradient formula on the forward's value ``r``, each step a bfloat16 operation of this library."""
        raise NotImplementedError

    def _check(self, standard: str, ulps, compute) -> None:
        check_standard(standard)
        if check_ulps(ulps) is not None:
            raise ValueError(f"{self.name} takes no ulps: the estimate is exact and the square root correctly rounded")
        if compute is not None and get_format(compute) != bfloat16:
            raise ValueError(f"{self.name} computes in bfloat16, not {get_format(compute).name}")

    def _estimate_bounds(self, X: Operand, reference: Array, compute, ulps, flush, standard, workers=None) -> Bounds:
        """The vector path's bounds of the input X, measured from the operation's reference."""
        shape = X.array.shape
        radius = X.radius(compute, ulps, flush, standard, workers)
        marks = X.marks(compute, ulps, flush, standard, workers)
        stored = [None, False] if radius is None else [bytes(radius.buffer), radius.byteorder == "big"]
        xd = _data(X.array)
        calls = [functools.partial(_native.estimate_bounds, self._code, xd[0], bfloat16._layout, xd[1], *stored, marks, flush, float64._layout, 0, 0,
                                   bytes(reference.buffer), bound_precision(bfloat16, bfloat16), i0, i1) for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
        tols, lows, highs, flags = _native.joined(_native.run(calls, workers), 4)
        return Bounds(Array(float64, shape, tols), Array(bfloat16, shape, lows), Array(bfloat16, shape, highs), Array(uint8, shape, flags))

    def _estimates(self, X: Operand, flush: bool, workers=None) -> Array:
        """The vector path's values on X's values."""
        shape = X.array.shape
        xd = _data(X.array)
        calls = [functools.partial(_native.estimate_values, self._code, xd[0], xd[1], flush, i0, i1) for i0, i1 in _native.tiles(math.prod(shape), _TILE)]
        return Array(bfloat16, shape, b"".join(_native.run(calls, workers)))

    def _paths(self, x, dtype, rounding, overflow, workers) -> list[Result]:
        X = _bfloat16_input(self.name, x, dtype)
        scalar = self._scalar(x, dtype, rounding, overflow, workers)

        def bounds(compute, ulps, flush, standard, workers=None):
            return self._estimate_bounds(X, scalar.rounded, compute, ulps, flush, standard, workers)

        return [scalar._with_bounds(bounds), _in_bfloat16(scalar)]

    def _backward_paths(self, x, grad, dtype, rounding, overflow, workers) -> list[Result]:
        X = _bfloat16_input(self.name, x, dtype)
        scalar = self._scalar_backward(x, grad, dtype, rounding, overflow, workers)
        forward = self._scalar(x, dtype, rounding, overflow, workers)
        reference = forward.rounded
        built = []

        def scalar_bounds(compute, ulps, flush, standard, workers=None):
            # the formula on the scalar path's value: the operation's backward also holds its reference, which no path
            # computes
            if not built:
                built.append(self._formula(forward, grad))
            return _widest(scalar.rounded, [built[0]._bounds_of(bfloat16, ulps, flush, standard, workers)], workers)

        def bounds(compute, ulps, flush, standard, workers=None):
            values = self._estimates(X, flush, workers)
            if X.uncertain:
                # an earlier result: the estimate at its rounded value, stored anywhere the vector path's bounds allow
                # (the earlier result read with this query's arguments)
                def reach(_compute, _ulps, _flush, _standard, workers=None):
                    return _widest(values, [self._estimate_bounds(X, reference, compute, ulps, flush, standard, workers)], workers)

                r = Operand(values, reach)
            else:
                r = Operand(values)
            chain = self._formula(r, grad)
            return _widest(scalar.rounded, [chain._bounds_of(bfloat16, ulps, flush, standard, workers)], workers)

        return [scalar._with_bounds(bounds), scalar._with_bounds(scalar_bounds)]


__all__ = ["EstimateAlgorithm"]
