"""Products (category ``linalg.products``)."""

from ..ops.elementwise import kron, outer
from ..ops.gemm import GemmMMA, gemm, gemm_mma
from ..ops.matmul import (
    MatmulAlgorithm,
    MatmulMMA,
    MatmulSlots16,
    dot,
    matmul,
    matmul_blocked,
    matmul_exact_accumulation,
    matmul_mma,
    matmul_pairwise,
    matmul_sequential,
    matmul_slots16,
    tensordot,
    vecdot,
)
from ..ops.reduction import trace

__all__ = ["dot", "gemm", "gemm_mma", "kron", "matmul", "matmul_blocked", "matmul_exact_accumulation", "matmul_mma", "matmul_pairwise", "matmul_sequential",
           "matmul_slots16", "outer", "tensordot", "trace", "vecdot", "GemmMMA", "MatmulAlgorithm", "MatmulMMA", "MatmulSlots16"]
