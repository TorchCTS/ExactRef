"""Convolutions (category ``nn.conv``)."""

from ..ops.convolution import convolution
from ..ops.gemm import linear

__all__ = ["convolution", "linear"]
