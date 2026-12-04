"""Measures of dispersion (category ``statistics.descriptive.dispersion``)."""

from ...ops.moments import StdWelford, VarWelford, std, std_welford, var, var_welford

__all__ = ["var", "var_welford", "VarWelford", "std", "std_welford", "StdWelford"]
