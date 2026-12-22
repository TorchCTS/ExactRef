"""ExactRef: exact reference answers, with proven error bounds, for testing numerical code.

Data lives in ``Array`` (immutable, for reference inputs) and
``MutableArray`` (its elements can be set): one flat byte buffer plus the
dtype, shape and byte order describing it. ``asarray`` imports data from
Python values, the buffer protocol (NumPy, ``array``) and DLPack (PyTorch,
JAX), without needing NumPy.

Operations live under their category, such as
``exactref.linalg.products.matmul``, with top-level shortcuts such as
``exactref.matmul`` (the Fourier transforms under ``exactref.fft``, such as
``exactref.fft.fft``). Each returns a ``Result``: ``rounded`` (the exact answer
rounded once to the output format), ``exact`` (certified enclosures of the
exact answer) and ``tolerance()`` (a proven bound on how far a correct
implementation's output can be from ``rounded`` on those inputs). Named
algorithms, such as ``linalg.products.matmul_pairwise``, describe concrete
implementations. A result can be passed to a later operation in place of an
array, and ``any_of`` covers an implementation that computes one of several
expressions.
"""

from . import arithmetic, array, bitwise, comparison, elementary, fft, foundations, linalg, logical, nn, reduction, rounding, scan, special, statistics
from .accumulation import MMAStep
from .algorithm import Algorithm, ErrorModel
from ._array import Array, MutableArray
from .boundaries import Boundary
from .convert import asarray, round_to_tf32
from .errors import ReferenceUnavailableError
from .exact import Enclosure, ExactArray
from .formats import (
    FORMATS,
    BoolFormat,
    ComplexFormat,
    FloatFormat,
    Format,
    IntFormat,
    Rounding,
    UnsupportedFormatError,
    bfloat16,
    bool_,
    complex32,
    complex64,
    complex128,
    float8_e3m4,
    float8_e4m3,
    float8_e4m3b11fnuz,
    float8_e4m3fn,
    float8_e4m3fnuz,
    float8_e5m2,
    float8_e5m2fnuz,
    float16,
    float32,
    float64,
    get_format,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
)
from .arithmetic.basic import add, divide, multiply, negative, reciprocal, square, subtract
from .arithmetic.minmax import clip, fmax, fmin, maximum, minimum
from .arithmetic.sign import abs, copysign, fdim, heaviside, sign
from .arithmetic.division import fmod, ieee_remainder, remainder
from .arithmetic.fused import fma, squared_difference
from .array.diagonal import diagonal
from .array.indexing.gather import gather, index_select, slice
from .array.indexing.scatter import scatter_add
from .array.manipulation.join import concat, stack
from .array.manipulation.reorder import flip, permute_dims, roll
from .array.manipulation.replicate import broadcast_to, repeat, tile
from .array.padding import pad
from .comparison.classification import signbit
from .array.triangular import tril, triu
from .bitwise.boolean import bitwise_and, bitwise_invert, bitwise_or, bitwise_xor
from .bitwise.count import population_count
from .comparison.classification import isfinite, isinf, isinteger, isnan, isneginf, isnormal, isposinf, issubnormal
from .comparison.order import equal, greater, greater_equal, isunordered, less, less_equal, not_equal
from .foundations.conversion import bool_conversion, convert_float_format, int_to_float, int_to_int
from .logical.boolean import logical_and, logical_not, logical_or, logical_xor
from .logical.selection import where
from .elementary.angle import deg2rad, rad2deg
from .elementary.exp_log import exp, exp2, exp10, expm1, log, log1p, log2, log10, logaddexp, logaddexp2, xlog1py, xlogy
from .elementary.hyperbolic import acosh, asinh, atanh, cosh, coth, csch, sech, sinh, tanh
from .elementary.logistic import log_sigmoid, logit, sigmoid
from .elementary.power import hypot, pow, rsqrt, sqrt
from .elementary.sinc import sinc
from .elementary.trig import acos, asin, atan, atan2, cos, cospi, cot, csc, sec, sin, sinpi, tan, tanpi
from .linalg.matrix_function import matrix_exp, matrix_exp_frechet
from .linalg.products import dot, gemm, kron, matmul, outer, tensordot, trace, vecdot
from .linalg.factorization.cholesky import cholesky
from .linalg.solve import solve_triangular
from .nn.activation import (elu, gelu, hard_sigmoid, hard_swish, hardshrink, hardtanh, leaky_relu, mish, prelu, relu, relu6, silu,
                            softplus, softshrink, softsign, tanhshrink, threshold)
from .nn.attention import scaled_dot_product_attention
from .nn.conv import convolution, linear
from .nn.embedding import embedding_bag
from .nn.loss import cross_entropy, l1_loss, mse_loss, nll_loss
from .nn.pooling import adaptive_max_pool, max_pool
from .nn.normalization import batch_norm, group_norm, instance_norm, layer_norm, rms_norm
from .nn.softmax import log_softmax, softmax, softmin
from .ops.any_of import any_of
from .reduction.arithmetic import count_nonzero, logsumexp, sum
from .reduction.extrema import max, min, peak_to_peak
from .reduction.logical import all, any
from .rounding.integer import ceil, floor, frac, modf, round, round_half_away_from_zero, trunc
from .scan.cumulative import cumulative_max, cumulative_min, cumulative_sum
from .scan.difference import diff
from .special.error_function import erf, erfc, erfcx
from .special.gamma import digamma, log_gamma, polygamma
from .special.incomplete_gamma import regularized_gamma_p, regularized_gamma_q
from .statistics.descriptive.dispersion import std, var
from .statistics.descriptive.location import mean
from .result import Outputs, Result
from .values import ComplexValue, FloatValue

__all__ = [
    "Array",
    "MutableArray",
    "asarray",
    "round_to_tf32",
    "FloatValue",
    "ComplexValue",
    "Format",
    "FloatFormat",
    "IntFormat",
    "BoolFormat",
    "ComplexFormat",
    "Rounding",
    "UnsupportedFormatError",
    "ReferenceUnavailableError",
    "FORMATS",
    "get_format",
    "Result",
    "Outputs",
    "ExactArray",
    "Enclosure",
    "Boundary",
    "Algorithm",
    "ErrorModel",
    "MMAStep",
    "arithmetic",
    "array",
    "bitwise",
    "comparison",
    "elementary",
    "fft",
    "foundations",
    "linalg",
    "logical",
    "nn",
    "reduction",
    "rounding",
    "scan",
    "special",
    "statistics",
    "add",
    "divide",
    "multiply",
    "reciprocal",
    "subtract",
    "square",
    "negative",
    "abs",
    "sign",
    "copysign",
    "heaviside",
    "signbit",
    "maximum",
    "minimum",
    "fmax",
    "fmin",
    "clip",
    "fdim",
    "floor",
    "ceil",
    "trunc",
    "round",
    "round_half_away_from_zero",
    "frac",
    "modf",
    "squared_difference",
    "fma",
    "fmod",
    "remainder",
    "ieee_remainder",
    "convert_float_format",
    "int_to_float",
    "int_to_int",
    "bool_conversion",
    "equal",
    "not_equal",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "isunordered",
    "isnan",
    "isinf",
    "isfinite",
    "isposinf",
    "isneginf",
    "isnormal",
    "issubnormal",
    "isinteger",
    "logical_and",
    "logical_or",
    "logical_xor",
    "logical_not",
    "where",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_invert",
    "population_count",
    "scatter_add",
    "slice",
    "index_select",
    "gather",
    "permute_dims",
    "flip",
    "roll",
    "diagonal",
    "broadcast_to",
    "repeat",
    "tile",
    "concat",
    "stack",
    "pad",
    "tril",
    "triu",
    "cumulative_sum",
    "cumulative_max",
    "cumulative_min",
    "diff",
    "convolution",
    "linear",
    "embedding_bag",
    "max_pool",
    "adaptive_max_pool",
    "exp",
    "expm1",
    "log",
    "log1p",
    "rsqrt",
    "sigmoid",
    "pow",
    "sqrt",
    "tanh",
    "sin",
    "cos",
    "cosh",
    "sinh",
    "tan",
    "atan",
    "atan2",
    "hypot",
    "exp2",
    "exp10",
    "log2",
    "log10",
    "xlogy",
    "xlog1py",
    "logaddexp",
    "logaddexp2",
    "asin",
    "acos",
    "asinh",
    "acosh",
    "atanh",
    "sec",
    "csc",
    "cot",
    "sinpi",
    "cospi",
    "tanpi",
    "sech",
    "csch",
    "coth",
    "deg2rad",
    "rad2deg",
    "erf",
    "erfc",
    "erfcx",
    "log_gamma",
    "digamma",
    "polygamma",
    "regularized_gamma_p",
    "regularized_gamma_q",
    "sum",
    "count_nonzero",
    "max",
    "min",
    "peak_to_peak",
    "all",
    "any",
    "logsumexp",
    "softmax",
    "log_softmax",
    "softmin",
    "l1_loss",
    "mse_loss",
    "nll_loss",
    "cross_entropy",
    "gelu",
    "silu",
    "softplus",
    "relu",
    "relu6",
    "hardtanh",
    "threshold",
    "hardshrink",
    "softshrink",
    "leaky_relu",
    "prelu",
    "elu",
    "mish",
    "softsign",
    "tanhshrink",
    "hard_sigmoid",
    "hard_swish",
    "log_sigmoid",
    "logit",
    "sinc",
    "rms_norm",
    "layer_norm",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "mean",
    "var",
    "std",
    "matmul",
    "gemm",
    "dot",
    "vecdot",
    "outer",
    "kron",
    "tensordot",
    "trace",
    "scaled_dot_product_attention",
    "cholesky",
    "matrix_exp",
    "matrix_exp_frechet",
    "solve_triangular",
    "any_of",
    "bool_",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "float8_e5m2",
    "float8_e4m3",
    "float8_e3m4",
    "float8_e4m3fn",
    "float8_e5m2fnuz",
    "float8_e4m3fnuz",
    "float8_e4m3b11fnuz",
    "complex32",
    "complex64",
    "complex128",
]
