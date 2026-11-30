"""Measures of dispersion (category ``statistics.descriptive.dispersion``)."""

from ...ops.moments import VarWelford, var, var_welford

__all__ = ["var", "var_welford", "VarWelford"]
