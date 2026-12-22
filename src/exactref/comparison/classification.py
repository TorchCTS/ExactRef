"""Classifications (category ``comparison.classification``)."""

from ..ops.comparison import isfinite, isinf, isinteger, isnan, isneginf, isnormal, isposinf, issubnormal
from ..ops.sign import signbit

__all__ = ["isnan", "isinf", "isfinite", "isposinf", "isneginf", "isnormal", "issubnormal", "isinteger", "signbit"]
