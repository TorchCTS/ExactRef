"""``any_of``: the center's result, covering an implementation that computes one of several expressions."""

from __future__ import annotations

import functools

from .. import _native
from .._fenv import ieee
from .._array import Array
from ..formats import _part_format, bool_, complex128, float64, uint8
from ..result import Bounds, Result


@ieee
def any_of(center: Result, *alternatives: Result) -> Result:
    """The center's result, with its bounds widened to cover an implementation that computes
    any one of ``alternatives`` instead.

    Per element (each part of a complex element), and for every set of tolerance arguments
    (including the standard): the finite range is the smallest range holding the center's
    and every alternative's, the infinities and NaN are those any of them allows, and the
    tolerance is the largest distance from the center's ``rounded`` to an end of those
    ranges, rounded upward. A center part that is not finite has a NaN tolerance, as in
    every tolerance; a part that has no bound in the center or in an alternative has an
    infinite one. ``rounded``, ``exact``, ``guarantee``, ``normal()`` and ``backward()`` are
    the center's, so ``normal()`` is the center expression's normal answer. Every result
    must have one unnamed output (a backward's gradient as ``result[name]``), with the
    same shape and dtype (``proofs/any_of.md``).
    """
    results = (center,) + alternatives
    for r in results:
        if not isinstance(r, Result):
            raise TypeError(f"any_of takes results, got {type(r).__name__}")
        r._single("passed")
    first = center.rounded
    for r in alternatives:
        other = r.rounded
        if other.dtype != first.dtype:
            raise TypeError(f"any_of needs one dtype, got {first.dtype.name} and {other.dtype.name}")
        if other.shape != first.shape:
            raise ValueError(f"any_of needs one shape, got {first.shape} and {other.shape}")

    def bounds(compute, ulps, flush, standard, workers=None):
        return _widest(first, [r._bounds_of(compute, ulps, flush, standard, workers) for r in results], workers)

    covers = None
    if any(r._covers is not None for r in results):
        def checked(outputs, compute, ulps, flush, standard, workers=None, bounds=None):
            # an output any member's own check accepts
            (name,) = outputs
            found = None
            for r in results:
                one = bytes(r.covers(outputs[name], compute, ulps=ulps, flush_to_zero=flush, standard=standard, workers=workers).buffer)
                found = one if found is None else (int.from_bytes(found, "little") | int.from_bytes(one, "little")).to_bytes(len(one), "little")
            return {name: Array(bool_, first.shape + ((2,) if first.dtype.kind == "complex" else ()), found)}

        covers = checked

    return center._with_bounds(bounds, covers=covers)


_TILE = 1 << 16  # elements per call into the C, each on a worker


def _widest(center: Array, found: list[Bounds], workers: int | None = None, hold: bool = False, meet: bool = False) -> Bounds:
    """``any_of``'s bounds around ``center`` (the center's ``rounded``) from the center's and
    the alternatives' bounds, computed on up to ``workers`` threads. With ``hold`` the range
    also holds a finite center: an operation's own reference is always one of its outputs,
    though a formula on the forward's stored result may not reach it. With ``meet``, bounds
    that each hold every output are met instead: the range common to them, and the flags each
    has (a bound with an infinite tolerance constrains nothing)."""
    dtype = center.dtype
    component = _part_format(dtype)
    parts = dtype.components

    def data(array):
        return bytes(array.buffer), array.byteorder == "big"

    arrays = [(*data(b.tolerance), *data(b.low), *data(b.high), bytes(b.flags.buffer)) for b in found]
    centers = data(center)
    calls = [functools.partial(_native.widest, component._layout, *centers, float64._layout, arrays, parts, i0 * parts, i1 * parts, hold, meet)
             for i0, i1 in _native.tiles(center.size, _TILE)]
    tolerance, low, high, flags = _native.joined(_native.run(calls, workers), 4) if calls else (b"", b"", b"", b"")
    shape = center.shape
    return Bounds(Array(complex128 if dtype.kind == "complex" else float64, shape, tolerance), Array(dtype, shape, low), Array(dtype, shape, high),
                  Array(uint8, shape, flags))
