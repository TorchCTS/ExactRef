"""Cumulative scans (category ``scan.cumulative``)."""

from ..ops.extrema import cumulative_max, cumulative_min
from ..ops.scan import cumulative_sum

__all__ = ["cumulative_sum", "cumulative_max", "cumulative_min"]
