"""The gateway to exactref's C (internal).

Only this module imports the extension ``exactref._c``. Arrays cross as ``bytes``: the
limited API of Python 3.10, which the extension is built for, has no buffer protocol. The last
section holds the primitives only the tests call.
"""

from __future__ import annotations

import functools
import math
from array import array as _pyarray
from collections.abc import Callable, Sequence
from typing import TypeVar

from . import _c


_T = TypeVar("_T")

@functools.lru_cache(maxsize=None)
def default_workers() -> int:
    """The default number of worker threads, as PyTorch picks its own: on Apple Silicon its
    performance cores; elsewhere the physical cores, at most the processors the process may
    run on."""
    return _c.physical_cores()


# Formats (csrc/formats.c): formats.py passes each format's layout tuple and codes in its own
# orders; exponents beyond 2**61 cross clamped, past every format's range either way.
LIMIT = _c.LIMIT
float_layout = _c.float_layout
float_decode = _c.float_decode
float_encode = _c.float_encode
float_encode_ratio = _c.float_encode_ratio
float_special = _c.float_special
float_narrow = _c.float_narrow
int_range = _c.int_range
int_decode = _c.int_decode
int_encode = _c.int_encode
round_integer = _c.round_integer

# Arrays' elements (_array.py, csrc/reading.c): as Python scalars, and whether every or some element is nonzero, read
# from their encodings.
scalars = _c.scalars
nonzero = _c.nonzero

# DLPack imports (_dlpack.py, csrc/module.c): a producer's capsule taken and handed back, its
# tensor copied in row-major order.
dlpack_open = _c.dlpack_open
dlpack_close = _c.dlpack_close
gather = _c.gather

# The calling thread's floating-point environment (_fenv.py, csrc/system.c): saved, reset to the
# default and restored.
fenv_save = _c.fenv_save
fenv_reset = _c.fenv_reset
fenv_restore = _c.fenv_restore

# Error bounds' constants (csrc/errors.c): Lemma 1's units and Lemma 2's growth terms.
growth_terms = _c.growth_terms

# The final rounding of outputs (csrc/finish.c): Lemma 3's bounds, and Bounds' flags.
FLAG_PLUS_INF, FLAG_MINUS_INF, FLAG_NAN, FLAG_ANY = _c.FLAG_PLUS_INF, _c.FLAG_MINUS_INF, _c.FLAG_NAN, _c.FLAG_ANY
int_bounds = _c.int_bounds
widest = _c.widest
marks = _c.marks
covers = _c.covers

# Earlier results as operands, and formats holding others (csrc/operands.c).
radius_parts = _c.radius_parts
flush_emin = _c.flush_emin  # a format's flush threshold under a compute format (csrc/operands.c)
flush_parts = _c.flush_parts  # parts below a threshold as zeros of their sign (csrc/emulate.c's value_flush)
radius_packed = _c.radius_packed
radius_packed_next = _c.radius_packed_next
radius_packed_tile = _c.radius_packed_tile
radius_packed_result = _c.radius_packed_result
conversion_gaps = _c.conversion_gaps  # integers' gaps to their float conversions (csrc/operands.c's conversion_gaps_run)
recode = _c.recode  # parts re-encoded in another format (csrc/reading.c's part_read and part_write)
holds = _c.holds
binary_holding = _c.binary_holding

# Exact values' entries (csrc/entries.c): ExactArray's layout, and deciding roundings.
ENTRY_WIDTH = _c.ENTRY_WIDTH
ENTRY_BITS = _c.ENTRY_BITS
exact_entry = _c.exact_entry
ratio_entry = _c.ratio_entry
interval_entry = _c.interval_entry
entry_read = _c.entry_read

# The product kernel (csrc/product.c, csrc/sums.c): operands read once (capsules), and the
# exact sums, encodings, entries and bounds of output elements.
operand_scan = _c.operand_scan
_READ_ON_WORKERS = 1 << 22  # an operand's elements from which operand reads it on the workers


def operand(data, big_endian, layout, start, rows, cols, row_step, col_step, inner, outer_step, terms, wide, given=None, workers=None) -> object:
    """_c.operand's read (rows in groups of inner each outer_step elements on; ``given`` a larger operand's (top,
    flagged)), on up to ``workers`` threads (default ``default_workers()``) for an operand of at least _READ_ON_WORKERS
    elements: its row ranges' largest top bits, unless given, then the ranges read into one operand, each range's first
    slot a multiple of 64 so that no two write one bitmap word. The same operand as one read."""
    args = (data, big_endian, layout, start, rows, cols, row_step, col_step, inner, outer_step, terms, wide)
    workers = default_workers() if workers is None else workers
    if workers <= 1 or rows * cols < _READ_ON_WORKERS or rows < 2:
        return _c.operand(*args) if given is None else _c.operand(*args, given)
    step = 64 // math.gcd(cols, 64) if cols else 1
    per = max(step, -(-rows // (4 * workers)) // step * step)
    ranges = [(r0, min(rows, r0 + per)) for r0 in range(0, rows, per)]
    strides = (row_step, col_step, inner, outer_step)
    if given is None:
        tops = run([functools.partial(_c.operand_rows_top, data, big_endian, layout, start, cols, *strides, r0, r1) for r0, r1 in ranges], workers)
        found = [top for any_, top in tops if any_]
        any_, top, flags = bool(found), max(found, default=0), False
    else:
        any_, (top, flags) = True, given
    x = _c.operand_new(layout, rows, cols, terms, wide, any_, top)
    filled = run([functools.partial(_c.operand_fill, x, data, big_endian, layout, start, *strides, r0, r1) for r0, r1 in ranges], workers)
    _c.operand_done(x, max(w for w, _ in filled), sum(f for _, f in filled), flags)
    return x
scan_flagged = _c.scan_flagged
operand_parts = _c.operand_parts
interleave = _c.interleave
pair_flags = _c.pair_flags


class Tiled:
    """The positions base[j] + stride r for r < repeats and each j, r-major (``base``: int64 values, native byte order,
    in bytes): one pattern of positions repeated at a stride, without a list of every position."""

    __slots__ = ("base", "stride", "repeats")

    def __init__(self, base: bytes, stride: int, repeats: int) -> None:
        self.base, self.stride, self.repeats = base, stride, repeats

    def __len__(self) -> int:
        return len(self.base) // 8 * self.repeats


def take_records(data: bytes, width: int, positions: Sequence[int] | Tiled) -> bytes:
    """The ``width``-byte records of ``data`` at ``positions``: a ``range``, a ``Tiled``, an ``array("q")``, or any
    sequence of ints (converted once). A position outside the records raises IndexError. No positions take no
    records, whatever the width."""
    if len(positions) == 0:
        return b""
    if isinstance(positions, Tiled):
        return _c.take_tiled(data, width, positions.base, positions.stride, positions.repeats)
    if isinstance(positions, range):
        return _c.take_records(data, width, None, positions.start, positions.step, len(positions))
    if not isinstance(positions, _pyarray) or positions.typecode != "q":
        positions = _pyarray("q", positions)
    return _c.take_records(data, width, positions.tobytes(), 0, 0, 0)


is_permutation = _c.is_permutation


def inverse_positions(positions) -> _pyarray:
    """The inverse of a permutation (an ``array("q")`` or a sequence of ints): the slot of each position."""
    if not isinstance(positions, _pyarray) or positions.typecode != "q":
        positions = _pyarray("q", positions)
    found = _pyarray("q")
    found.frombytes(_c.inverse_positions(positions.tobytes()))
    return found


def strided_positions(sizes: Sequence[int], strides: Sequence[int], start: int = 0) -> _pyarray:
    """``start + sum(i[a] * strides[a])`` for each index ``i`` of ``sizes``, row-major, as an ``array("q")``."""
    found = _pyarray("q")
    found.frombytes(_c.strided_positions(tuple(sizes), tuple(strides), start))
    return found
product_reference = _c.product_reference
product_bounds = _c.product_bounds
product_normal = _c.product_normal
product_int_bounds = _c.product_int_bounds
product_run = _c.product_run
order_depth = _c.order_depth

# The attention forward's reference (csrc/attention.c): Lemma Dt's weight tables, and per tile the
# rows' outputs and logsumexp, decided or left to refine.
attention_tables = _c.attention_tables
attention_reference = _c.attention_reference

# The attention forward's tolerance (csrc/attention_tol.c): the constants from the call's settings
# (the backward's too), the closed form and the step-by-step program.
attention_settings = _c.attention_settings
attention_tolerance_build = _c.attention_tolerance_build
attention_tolerance = _c.attention_tolerance
attention_program_build = _c.attention_program_build
attention_program = _c.attention_program

# The attention normal answers (csrc/attention_normal.c): the forward's, and the backward's by unit,
# tile and block.
attention_normal = _c.attention_normal
attention_gnorm_call = _c.attention_gnorm_call
attention_gnorm_group = _c.attention_gnorm_group
attention_gnorm_tile = _c.attention_gnorm_tile
attention_gnorm_tile_rows = _c.attention_gnorm_tile_rows
attention_gnorm_tile_keys = _c.attention_gnorm_tile_keys
attention_gnorm_tile_queries = _c.attention_gnorm_tile_queries
attention_gnorm_block = _c.attention_gnorm_block
attention_gnorm_block_finish = _c.attention_gnorm_block_finish
attention_gnorm_slots = _c.attention_gnorm_slots

# The attention backward's tolerance (csrc/attention_grad_tol.c), by unit, tile and block.
attention_gtol_build = _c.attention_gtol_build
attention_gtol_call = _c.attention_gtol_call
attention_gtol_group = _c.attention_gtol_group
attention_gtol_tile = _c.attention_gtol_tile
attention_gtol_tile_rows = _c.attention_gtol_tile_rows
attention_gtol_tile_keys = _c.attention_gtol_tile_keys
attention_gtol_tile_queries = _c.attention_gtol_tile_queries
attention_gtol_tile_done = _c.attention_gtol_tile_done
attention_gtol_tile_need = _c.attention_gtol_tile_need
attention_gtol_query_slots = _c.attention_gtol_query_slots
attention_gtol_group_carry = _c.attention_gtol_group_carry
attention_gtol_group_carried = _c.attention_gtol_group_carried
attention_gtol_group_fold = _c.attention_gtol_group_fold
attention_gtol_group_folded = _c.attention_gtol_group_folded
attention_gtol_block = _c.attention_gtol_block
attention_gtol_block_finish = _c.attention_gtol_block_finish

# The attention backward's reference (csrc/attention_gref.c) by unit, tile and block, and its
# refinement (csrc/attention_grad_refine.c).
attention_gref_call = _c.attention_gref_call
attention_gref_group = _c.attention_gref_group
attention_gref_tile = _c.attention_gref_tile
attention_gref_tile_rows = _c.attention_gref_tile_rows
attention_gref_tile_prep = _c.attention_gref_tile_prep
attention_gref_tile_keys = _c.attention_gref_tile_keys
attention_gref_tile_queries = _c.attention_gref_tile_queries
attention_gref_tile_done = _c.attention_gref_tile_done
attention_gref_block = _c.attention_gref_block
attention_gref_block_finish = _c.attention_gref_block_finish
attention_gref_refine = _c.attention_gref_refine
attention_gref_refine_next = _c.attention_gref_refine_next
attention_gref_refine_tile = _c.attention_gref_refine_tile
attention_gref_refine_result = _c.attention_gref_refine_result

# matrix_exp's reference and tolerance (csrc/matrix_exp.c): a batch built from an array's bytes, run
# phase by phase in tiles on the caller's threads (`run`).
triangular_check = _c.triangular_check
triangular_check_tile = _c.triangular_check_tile
triangular_check_result = _c.triangular_check_result
triangular_bounds = _c.triangular_bounds
triangular_bounds_tile = _c.triangular_bounds_tile
triangular_bounds_result = _c.triangular_bounds_result
triangular_emulate = _c.triangular_emulate
triangular_emulate_tile = _c.triangular_emulate_tile
triangular_emulate_result = _c.triangular_emulate_result
triangular_backward_reference = _c.triangular_backward_reference
triangular_backward_reference_tile = _c.triangular_backward_reference_tile
triangular_backward_reference_result = _c.triangular_backward_reference_result
triangular_grad_a_check = _c.triangular_grad_a_check
triangular_grad_a_check_tile = _c.triangular_grad_a_check_tile
triangular_grad_a_check_result = _c.triangular_grad_a_check_result
triangular_grad_a_bounds = _c.triangular_grad_a_bounds
exact_conjugated = _c.exact_conjugated
cholesky_check = _c.cholesky_check
cholesky_check_tile = _c.cholesky_check_tile
cholesky_check_result = _c.cholesky_check_result
cholesky_bounds = _c.cholesky_bounds
cholesky_bounds_tile = _c.cholesky_bounds_tile
cholesky_bounds_result = _c.cholesky_bounds_result
cholesky_emulate = _c.cholesky_emulate
cholesky_emulate_tile = _c.cholesky_emulate_tile
cholesky_emulate_result = _c.cholesky_emulate_result
cholesky_reference = _c.cholesky_reference
cholesky_grad_bounds = _c.cholesky_grad_bounds
cholesky_grad_bounds_tile = _c.cholesky_grad_bounds_tile
cholesky_grad_bounds_result = _c.cholesky_grad_bounds_result
cholesky_grad_check = _c.cholesky_grad_check
cholesky_grad_check_tile = _c.cholesky_grad_check_tile
cholesky_grad_check_result = _c.cholesky_grad_check_result
cholesky_backward_reference = _c.cholesky_backward_reference
cholesky_backward_reference_tile = _c.cholesky_backward_reference_tile
cholesky_backward_reference_result = _c.cholesky_backward_reference_result
cholesky_reference_tile = _c.cholesky_reference_tile
cholesky_reference_result = _c.cholesky_reference_result
triangular_reference = _c.triangular_reference
triangular_reference_next = _c.triangular_reference_next
triangular_bounds_z = _c.triangular_bounds_z
triangular_bounds_sources = _c.triangular_bounds_sources
triangular_reference_sources = _c.triangular_reference_sources
padic_solve = _c.padic_solve


def block_positions(starts, span: int) -> _pyarray:
    """start + e for each of starts and e in 0 .. span - 1, as int64 positions"""
    out = _pyarray("q")
    out.frombytes(_c.block_positions(bytes(_pyarray("q", starts)), span))
    return out


def grouped_columns(gather, count: int, width: int, n: int, k: int) -> _pyarray:
    """each slot (input, row, copy, column) of count inputs' copies' columns side by side, as the copy's
    (copy, row, column) slot: int64 positions"""
    out = _pyarray("q")
    out.frombytes(_c.grouped_columns(bytes(_pyarray("q", gather)), count, width, n, k))
    return out
triangular_backward_sum = _c.triangular_backward_sum
triangular_backward_sum_tile = _c.triangular_backward_sum_tile
triangular_backward_sum_result = _c.triangular_backward_sum_result
triangular_sum_bounds = _c.triangular_sum_bounds
triangular_reference_z = _c.triangular_reference_z
triangular_bounds_matrix = _c.triangular_bounds_matrix
triangular_bounds_set_z = _c.triangular_bounds_set_z
triangular_reference_tile = _c.triangular_reference_tile
triangular_reference_result = _c.triangular_reference_result
matrix_exp_reference = _c.matrix_exp_reference
matrix_exp_reference_next = _c.matrix_exp_reference_next
matrix_exp_reference_tile = _c.matrix_exp_reference_tile
matrix_exp_reference_result = _c.matrix_exp_reference_result
matrix_exp_tolerance = _c.matrix_exp_tolerance
matrix_exp_tolerance_next = _c.matrix_exp_tolerance_next
matrix_exp_tolerance_tile = _c.matrix_exp_tolerance_tile
matrix_exp_tolerance_result = _c.matrix_exp_tolerance_result

# Discrete Fourier transforms (csrc/fft.c): the reference and the tolerance of a range of blocks (one batch index's
# transform over the transformed axes), each call on its own tables, so calls on different blocks run on the caller's
# threads (`run`).
# The exact-value operations' kernels over a range of elements, their function codes and the gradients' mask kinds
# (csrc/image.c, ops/_image.py; IM by name without the prefix: IM["FLOOR"], IM["MASK_HALF"])
IM = {name[3:]: getattr(_c, name) for name in dir(_c) if name.startswith("IM_")}
image_reference = _c.image_reference
image_bounds = _c.image_bounds
image_grad_reference = _c.image_grad_reference
image_grad_bounds = _c.image_grad_bounds
image_quotient_grad_sum = _c.image_quotient_grad_sum
image_reduce_reference = _c.image_reduce_reference
image_reduce_bounds = _c.image_reduce_bounds
image_receivers = _c.image_receivers
image_round_decimals = _c.image_round_decimals  # round with decimals (proofs/rounding_integer.md)
image_receiver_pairs = _c.image_receiver_pairs
image_pair_groups = _c.image_pair_groups
image_windows = _c.image_windows

# divide's kernels over a range of elements (csrc/quotient.c, proofs/divide.md)
quotient_reference = _c.quotient_reference
quotient_bounds = _c.quotient_bounds
quotient_normal = _c.quotient_normal
quotient_backward_reference = _c.quotient_backward_reference
hypot_backward_reference = _c.hypot_backward_reference
xlogy_backward_reference = _c.xlogy_backward_reference
logaddexp_backward_reference = _c.logaddexp_backward_reference
complex_function_reference = _c.complex_function_reference
complex_function_bounds = _c.complex_function_bounds
complex_function_normal = _c.complex_function_normal
complex_function_gradient_reference = _c.complex_function_gradient_reference
function_reference = _c.function_reference
function_bounds = _c.function_bounds
function_normal = _c.function_normal
function_gradient_bounds = _c.function_gradient_bounds
erf_polynomial_bounds = _c.erf_polynomial_bounds
erfcx_squared_bounds = _c.erfcx_squared_bounds
function_gradient_normal = _c.function_gradient_normal
# the functions' codes as the C numbers them (csrc/exactref.h): FN_* for function_reference and its kin, L_* for the
# complex models' library functions, whose ulps cross in that order
globals().update({name: getattr(_c, name) for name in dir(_c) if name.startswith(("FN_", "L_"))})
# the regularized incomplete gamma functions (csrc/elementary.c, csrc/igamma.c)
binary_reference = _c.binary_reference
complex_pow_reference = _c.complex_pow_reference
complex_pow_zero_bounds = _c.complex_pow_zero_bounds
pow_mask = _c.pow_mask
select_elements = _c.select_elements
activation_bounds = _c.activation_bounds
activation_normal = _c.activation_normal
above_mask = _c.above_mask
infinite_split = _c.infinite_split
ranges_meet = _c.ranges_meet
box_ends = _c.box_ends
held_centers = _c.held_centers
product_ends = _c.product_ends
fma_ends = _c.fma_ends
onednn_gelu = _c.onednn_gelu
binary_bounds = _c.binary_bounds
binary_normal = _c.binary_normal
binary_gradient_bounds = _c.binary_gradient_bounds
binary_gradient_normal = _c.binary_gradient_normal
xlogy_bounds = _c.xlogy_bounds
xlogy_normal = _c.xlogy_normal
# softmax, log_softmax and logsumexp over a range of rows (csrc/softmax.c)
softmax_reference = _c.softmax_reference
softmax_backward_bounds = _c.softmax_backward_bounds
softmax_backward_normal = _c.softmax_backward_normal
softmax_bounds = _c.softmax_bounds
softmax_normal = _c.softmax_normal
# The losses' references (csrc/losses.c): quotients of two exact sums, cross_entropy's directed sums, and its scalar step
loss_quotient = _c.loss_quotient
loss_weight_sum = _c.loss_weight_sum
ce_partial = _c.ce_partial
ce_finish = _c.ce_finish
ce_rows_reference = _c.ce_rows_reference
ce_grad_reference = _c.ce_grad_reference
loss_scaled_reference = _c.loss_scaled_reference
loss_scaled_normal = _c.loss_scaled_normal
bag_mean_reference = _c.bag_mean_reference
loss_scaled_bounds = _c.loss_scaled_bounds
CE_INDEX, CE_PROBS = 0, 1  # cross_entropy's targets (csrc/exactref.h)
# rms_norm, layer_norm and batch_norm (csrc/normalize.c)
norm_reference = _c.norm_reference
norm_gradient_reference = _c.norm_gradient_reference
norm_rows = _c.norm_rows
norm_rows_fill = _c.norm_rows_fill
norm_running_reference = _c.norm_running_reference
complex_logsumexp_reference = _c.complex_logsumexp_reference
complex_logsumexp_normal = _c.complex_logsumexp_normal
complex_logsumexp_bounds = _c.complex_logsumexp_bounds
complex_logsumexp_gradient_reference = _c.complex_logsumexp_gradient_reference
root_reference = _c.root_reference
root_bounds = _c.root_bounds
root_normal = _c.root_normal
estimate_bounds = _c.estimate_bounds
estimate_values = _c.estimate_values
complex_root_reference = _c.complex_root_reference
complex_root_bounds = _c.complex_root_bounds
complex_root_normal = _c.complex_root_normal
# running sums over a range of rows (csrc/running.c, proofs/cumulative_sum.md)
running_reference = _c.running_reference
running_bounds = _c.running_bounds
running_normal = _c.running_normal
# var's kernels over a range of outputs (csrc/product.c, proofs/var.md)
var_reference = _c.var_reference
var_welford = _c.var_welford
welford_normal = _c.welford_normal
welford_variants = _c.welford_variants
var_backward_reference = _c.var_backward_reference
fft_reference = _c.fft_reference
fft_tolerance = _c.fft_tolerance
fft_tolerance_sums = _c.fft_tolerance_sums
fft_error_model = _c.fft_error_model
fft_layout = _c.fft_layout
fft_radix_defaults = _c.fft_radix_defaults
fft_staged = _c.fft_staged
fft_staged_next = _c.fft_staged_next
fft_staged_tile = _c.fft_staged_tile
fft_staged_result = _c.fft_staged_result

# Sums by tensor-core steps (csrc/mma.c): Lemma T's constants.
mma_terms = _c.mma_terms
mma_extent = _c.mma_extent
mma_slack = _c.mma_slack


def run(calls: Sequence[Callable[[], _T]], workers: int | None = None) -> list[_T]:
    """The results of ``calls``, in order: functions of no arguments, run on up to ``workers``
    threads (default ``default_workers()``), their results coming back to the calling thread.
    Each is a call into the C, which releases the GIL while it computes, or Python whose work is
    mostly such calls (a block of a backward's chain)."""
    workers = default_workers() if workers is None else workers
    if workers <= 1 or len(calls) <= 1:
        return [call() for call in calls]
    from concurrent.futures import ThreadPoolExecutor  # only when threads run: it adds about 8 ms to importing exactref

    with ThreadPoolExecutor(min(workers, len(calls))) as pool:
        return list(pool.map(lambda call: call(), calls))


# ---------------------------------------------------------------- for the tests
# C primitives that nothing in exactref calls on its own, which the tests check directly against MPFR, FLINT and
# exact arithmetic: the dyadic operations and function enclosures (csrc/bigfloat.c, csrc/functions.c) and single
# steps of the kernels.

# Dyadics cross as pairs (m, e). Their exponents are unbounded Python ints and the C's are
# 64-bit, so a call whose exponents are beyond 2**61 returns NotImplemented, and it is made
# again with them moved to a base: each operation's result moves with its operands' exponents,
# and an exponent more than _FAR below the base belongs to an operand too small to change the
# result, so it crosses as -_FAR.
_FAR = 1 << 61


def tiles(count: int, size: int) -> list:
    """``range(count)`` in runs of ``size``, each one call into the C: ``(start, stop)`` pairs."""
    return [(i, min(count, i + size)) for i in range(0, count, size)]


def joined(found: list, parts: int) -> list:
    """The tiles' tuples of bytes, each of the ``parts`` joined over the tiles."""
    return [b"".join(tile[k] for tile in found) for k in range(parts)]


def _near(e: int) -> int:
    return max(-_FAR, min(_FAR, e))


def dyadic_rnd(x: tuple[int, int], p: int, up: bool) -> tuple[int, int]:
    """``x`` rounded to at most ``p`` significant bits toward -inf or +inf."""
    r = _c.rnd(x, p, up)
    if r is NotImplemented:
        m, e = _c.rnd((x[0], 0), p, up)
        r = (m, x[1] + e) if m else (0, 0)
    return r


def dyadic_add(x: tuple[int, int], y: tuple[int, int], p: int, up: bool) -> tuple[int, int]:
    """``x + y`` rounded to ``p`` bits; operands far apart never get aligned exactly."""
    r = _c.add(x, y, p, up)
    if r is NotImplemented:
        mx, ex = x
        my, ey = y
        # the base: the exponent of the operand whose top bit is higher (of the nonzero one)
        base = ex if not my or (mx and ex + abs(mx).bit_length() >= ey + abs(my).bit_length()) else ey
        m, e = _c.add((mx, _near(ex - base)), (my, _near(ey - base)), p, up)
        r = (m, base + e) if m else (0, 0)
    return r


def dyadic_mul(x: tuple[int, int], y: tuple[int, int], p: int, up: bool) -> tuple[int, int]:
    r = _c.mul(x, y, p, up)
    if r is NotImplemented:
        m, e = _c.mul((x[0], 0), (y[0], 0), p, up)
        r = (m, x[1] + y[1] + e) if m else (0, 0)
    return r


def dyadic_div(x: tuple[int, int], y: tuple[int, int], p: int, up: bool) -> tuple[int, int]:
    r = _c.div(x, y, p, up)
    if r is NotImplemented:
        m, e = _c.div((x[0], 0), (y[0], 0), p, up)
        r = (m, x[1] - y[1] + e) if m else (0, 0)
    return r


def dyadic_sqrt(x: tuple[int, int], p: int, up: bool) -> tuple[int, int]:
    r = _c.sqrt(x, p, up)
    if r is NotImplemented:
        low = x[1] & 1
        m, e = _c.sqrt((x[0], low), p, up)
        r = (m, (x[1] - low) // 2 + e) if m else (0, 0)
    return r


def ln2_bounds(p: int):
    """``(lo, hi)``: dyadics enclosing log(2) (``proofs/foundations.md``, Lemma Q)."""
    return _c.ln2(p)


def exp_bounds(x, p: int):
    """``(lo, hi)``: dyadics enclosing exp(x) for a dyadic ``x`` (Lemma X). Below 2**-(p + 4) in
    magnitude the result depends only on the sign of ``x``, so a tinier exponent crosses as
    -_FAR."""
    m, e = x
    if m and e > _FAR:
        raise OverflowError("exp of a dyadic with an exponent beyond 2**61")
    lo, hi, n = _c.exp((m, max(e, -_FAR)), p)
    return (lo[0], lo[1] + n), (hi[0], hi[1] + n)


def expm1_end(x, p: int, up: bool):
    """e**x - 1 for a dyadic ``x >= 0`` (below 2**4), rounded down or up to ``p`` bits: the end the
    attention tolerance takes (``csrc/attention_tol.c``). OverflowError for an exponent beyond 2**61."""
    return _c.expm1_end(x, p, up)


def expm1_bounds(x, p: int):
    """``(lo, hi)``: dyadics enclosing e**x - 1 for a dyadic ``x != 0`` below 2**62 in magnitude (Lemma J)."""
    return _c.expm1_bounds(x, p)


def exp_near_one(x, p: int):
    """``(lo, hi)``: exp(x) rounded down and up to ``p`` bits for a dyadic ``x`` below 2**-4 in
    magnitude (Lemma W at three words), or None where ``x`` is not."""
    return _c.exp_near_one(x, p)


def cos_sin_turn(k: int, N: int, p: int):
    """``((lo, hi), (lo, hi))``: dyadics enclosing cos and sin of 2 pi k / N (Lemma Z, a fraction of a turn)."""
    return _c.cos_sin_turn(k, N, p)


def log_bounds(x, p: int):
    """``(lo, hi)``: dyadics enclosing log(x) for a dyadic ``x > 0`` (Lemma Y)."""
    return _c.log(x[0], x[1], p)


def pi_bounds(p: int):
    """``(lo, hi)``: dyadics enclosing pi (Lemma M)."""
    return _c.pi(p)


def cos_sin_bounds(x, p: int):
    """``((lo, hi), (lo, hi))``: dyadics enclosing cos(x) and sin(x) for a dyadic ``x`` (Lemma Z)."""
    return _c.cos_sin(x, p)


def cos_sin_range(lo, hi, p: int):
    """``((lo, hi), (lo, hi))``: dyadics enclosing cos and sin over ``[lo, hi]`` (Lemma Z over an interval)."""
    return _c.cos_sin_range(lo, hi, p)


def atan2_bounds(b, a, p: int):
    """``(lo, hi)``: dyadics enclosing atan2(b, a) for dyadics that are not both zero (Lemma K)."""
    return _c.atan2(b, a, p)


def atan2_range(a_lo, a_hi, b_lo, b_hi, p: int):
    """``(lo, hi)``: dyadics enclosing atan2 over a box in which ``a`` keeps one sign and ``b_lo >= 0`` (Lemma K over a box)."""
    return _c.atan2(a_lo, a_hi, b_lo, b_hi, p)


final_bounds = _c.final_bounds  # Lemma 3's bounds of one element (csrc/finish.c)
read_operand = _c.read_operand  # the read kernel's slots (csrc/reading.c)
entry_bounds = _c.entry_bounds  # an entry's bounds from its bytes (csrc/entries.c)
lemma1_ends = _c.lemma1_ends  # Lemma 1 at a boundary on an interval (csrc/errors.c)
accumulation_error = _c.accumulation_error  # an accumulation's error (csrc/attention_tol.c)
ivl_op = _c.ivl_op  # interval operations (csrc/bigfloat.c)
attention_carry = _c.attention_carry  # Lemma C's enclosure (csrc/attention_grad_tol.c)
attention_gref_refine_waves = _c.attention_gref_refine_waves  # (waves, split waves) of a refinement run
# interval matrix exponentials (csrc/matrices.c), phase by phase
matrix_exp_new = _c.matrix_exp_new
matrix_exp_next = _c.matrix_exp_next
matrix_exp_tile = _c.matrix_exp_tile
matrix_exp_ends = _c.matrix_exp_ends
matrix_exp_rational = _c.matrix_exp_rational
