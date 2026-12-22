"""Fused arithmetic (category ``arithmetic.fused``)."""

from ..ops.elementwise import fma, squared_difference, squared_difference_held_scalar

__all__ = ["fma", "squared_difference", "squared_difference_held_scalar"]
