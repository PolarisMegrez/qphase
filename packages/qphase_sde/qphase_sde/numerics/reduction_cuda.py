"""qphase_sde: Generated CuPy reduction kernels (2.0)
---------------------------------------------------------
A small template generator for the two per-trajectory reductions that dominate
the analysis cost of a time-streamed run (SDE V1.1 §4.2, §4.3). It emits one
CuPy ``RawKernel`` per *(reduction structure, dtype, device, options)* from an
immutable :class:`~qphase_sde.contracts.reduction.ReductionSpec`, and nothing
else: the generated source is assembled from the resolved structure only, never
from a string a user configured. There is no ``eval``, no project callback and
no user-provided CUDA text.

What the kernels do
-------------------

``multitime``
    Reduces the real channels of a delayed-product expression
    (:class:`~qphase_sde.numerics.multitime.CompiledMultitime`) directly from
    the complex field samples. Each thread walks its own anchors, evaluates
    every distinct ordered factor product once, applies the term projections
    and scales in their declared order and keeps the per-channel sum in a
    register; a block per trajectory reduces the registers through shared
    memory. Only the small ``(n_traj, n_channel)`` part sums leave the block —
    no ``(n_traj, anchors, n_channel)`` array is ever materialized.
``moment``
    Reduces the occupation numbers ``n_i = |alpha_i|^2`` and their symmetric
    pair products ``n_i n_j`` of the selected modes. Only one triangle of the
    pair matrix is accumulated and the full matrix is restored in the original
    mode order.
``channels``
    Reduces named real channels of an incoming sampled-observable stream: a
    plain per-trajectory sum over the selected columns.

The compensated accumulation is *not* reimplemented: the block writes its part
sum into the same ``(sum, compensation)`` pairs the generic path updates, with
the same Neumaier rule (:mod:`qphase_sde.numerics.compensation`), so both paths
share one state layout, one checkpoint format, one finalize and one merge.

Public API
----------
``TEMPLATE_VERSION``
    Version of the emitted templates; part of the cache key.
``PROTOCOL_VERSION``
    Resume-compatibility version of the state layout the kernels write.
``FusedReduction``
    The bound reduction of one node input: ``fold`` adds one sample window to a
    state's accumulators.
``prepare_fused_reduction``
    Build (and lazily compile) the reduction a description selects, or return
    the reason why the generic path stays selected.
``forced_reduction_implementation``
    Internal injection for tests: force ``cupy_fused`` or ``generic`` without
    adding a configuration switch.
``reduction_launch_counts`` / ``reset_reduction_launch_counts``
    Per-implementation kernel launch counters, so a test can prove that the
    fast path it claims really ran.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np

from ..contracts.reduction import (
    GENERIC_IMPLEMENTATION,
    ReductionSpec,
)

__all__ = [
    "CHANNEL_GROUP_LIMIT",
    "FUSED_IMPLEMENTATION",
    "MOMENT_MODE_LIMIT",
    "PROTOCOL_VERSION",
    "TEMPLATE_VERSION",
    "FusedReduction",
    "channels_code_key",
    "current_forced_implementation",
    "forced_reduction_implementation",
    "moment_code_key",
    "multitime_code_key",
    "prepare_fused_reduction",
    "reduction_kernel_cache_info",
    "reduction_launch_counts",
    "reset_reduction_kernel_cache",
    "reset_reduction_launch_counts",
]

#: Version of the emitted source templates. Every change of the emitted code
#: that can alter a result changes it, and it enters every cache key.
TEMPLATE_VERSION = "sde_reduction_templates/3"

#: Version of the state layout the kernels write. The fused path writes the
#: *same* arrays as the generic path, so this is the version of that shared
#: layout and a checkpoint taken under one implementation restores under the
#: other.
PROTOCOL_VERSION = "sde_reduction_state/1"

#: Implementation name a description selects for a generated kernel.
FUSED_IMPLEMENTATION = "cupy_fused_reduction"

#: Largest register group one block reduces per launch. Larger channel sets are
#: split into groups, so register pressure never becomes a hidden workspace.
CHANNEL_GROUP_LIMIT = 16

#: Largest number of selected modes the moment template unrolls per thread.
MOMENT_MODE_LIMIT = 8

#: Bounded number of compiled kernels a process keeps.
_KERNEL_CACHE_LIMIT = 64

#: Sample dtype the generated complex templates read. Every emitted complex
#: template indexes one sample as two adjacent ``real_t`` scalars
#: (``row_stride * 2``), so it reads nothing but ``complex128`` and nothing
#: else may reach it: a real record — a real initial condition on a complex
#: backend, or a mismatched history buffer — is a rejected configuration, never
#: a reinterpretation of the bytes.
COMPLEX_SAMPLE_DTYPE = np.dtype(np.complex128)

#: Accumulator dtype of every generated template (the compensated float64
#: layout the generic path writes as well).
ACCUMULATOR_DTYPE = np.dtype(np.float64)

_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}
_LAUNCH_COUNTS: Counter[str] = Counter()
_FORCED_IMPLEMENTATION: str | None = None
_FORCE_GUARD: list[str] = []


# ---------------------------------------------------------------------------
# test injection and counters
# ---------------------------------------------------------------------------


@contextmanager
def forced_reduction_implementation(name: str | None) -> Iterator[None]:
    """Force the implementation a reduction selects, for tests only.

    ``"cupy_fused"`` forces the generated kernel path (an unsupported structure
    then raises instead of falling back, which is what makes a test that claims
    the fast path fail loudly when it does not get it); ``"generic"`` forces the
    generic streaming path. ``None`` restores the automatic choice.
    """
    global _FORCED_IMPLEMENTATION
    previous = _FORCED_IMPLEMENTATION
    _FORCE_GUARD.append(str(previous))
    _FORCED_IMPLEMENTATION = name
    try:
        yield
    finally:
        _FORCED_IMPLEMENTATION = previous
        _FORCE_GUARD.pop()


def current_forced_implementation() -> str | None:
    """Return the implementation forced by a test, or ``None``."""
    return _FORCED_IMPLEMENTATION


def reduction_launch_counts() -> dict[str, int]:
    """Return how often each generated-kernel family has been launched."""
    return dict(sorted(_LAUNCH_COUNTS.items()))


def reset_reduction_launch_counts() -> None:
    """Clear the launch counters (test helper)."""
    _LAUNCH_COUNTS.clear()


def reduction_kernel_cache_info() -> dict[str, Any]:
    """Return the compiled-kernel cache size and its keys."""
    return {
        "entries": len(_KERNEL_CACHE),
        "limit": _KERNEL_CACHE_LIMIT,
        "keys": sorted(str(key) for key in _KERNEL_CACHE),
    }


def reset_reduction_kernel_cache() -> None:
    """Drop every compiled kernel (test helper)."""
    _KERNEL_CACHE.clear()


# ---------------------------------------------------------------------------
# emitted source
# ---------------------------------------------------------------------------

_PRELUDE = """// generated by {version} ({kind}); do not edit
typedef {real} real_t;

__device__ __forceinline__ void neumaier_add(double* total, double* error,
                                             double value) {{
    double updated = *total + value;
    double bigger = fabs(*total) >= fabs(value);
    *error += bigger ? ((*total - updated) + value) : ((value - updated) + *total);
    *total = updated;
}}

__device__ __forceinline__ void block_reduce(double* smem, const double* acc,
                                             int block_dim, int n_elem) {{
    int tid = threadIdx.x;
    for (int e = 0; e < n_elem; ++e) {{
        smem[tid * n_elem + e] = acc[e];
    }}
    __syncthreads();
    for (int off = block_dim >> 1; off > 0; off >>= 1) {{
        if (tid < off) {{
            for (int e = 0; e < n_elem; ++e) {{
                smem[tid * n_elem + e] += smem[(tid + off) * n_elem + e];
            }}
        }}
        __syncthreads();
    }}
}}
"""

_MULTITIME_SIGNATURE = """extern "C" __global__ void {name}(
    const real_t* __restrict__ samples,
    int row_stride,
    int sample_stride,
    int column_stride,
    long long chunk_start,
    const real_t* __restrict__ history,
    int history_row_stride,
    int history_sample_stride,
    int history_column_stride,
    long long history_start,
    int history_len,
    long long anchor_first,
    int n_anchors,
    double* __restrict__ sums,
    double* __restrict__ sums_error,
    double* __restrict__ block_sums,
    double* __restrict__ block_sums_error,
    int sums_stride,
    int sums_offset)
"""

_MOMENT_SIGNATURE = """extern "C" __global__ void {name}(
    const real_t* __restrict__ samples,
    int row_stride,
    int sample_stride,
    int column_stride,
    long long anchor_first,
    int n_anchors,
    double* __restrict__ sums,
    double* __restrict__ sums_error,
    double* __restrict__ products,
    double* __restrict__ products_error,
    double* __restrict__ block_sums,
    double* __restrict__ block_sums_error,
    double* __restrict__ block_products,
    double* __restrict__ block_products_error)
"""

_CHANNELS_SIGNATURE = """extern "C" __global__ void {name}(
    const real_t* __restrict__ samples,
    int row_stride,
    int sample_stride,
    int column_stride,
    long long first,
    int n_samples,
    double* __restrict__ sums,
    double* __restrict__ sums_error,
    double* __restrict__ block_sums,
    double* __restrict__ block_sums_error,
    int sums_stride,
    int sums_offset)
"""


def _float_literal(value: float) -> str:
    """Return a C double literal that round-trips ``value`` exactly."""
    return repr(float(value))


def _multitime_source(
    *,
    name: str,
    real: str,
    group_size: int,
    products: Sequence[Sequence[tuple[int, int, bool]]],
    channels: Sequence[Sequence[tuple[int, str, float]]],
    source_columns: Sequence[int] | None = None,
) -> str:
    """Emit the delayed-product reduction kernel of one channel group.

    ``products`` are the distinct ordered factor sequences the group reads,
    each factor a ``(column, lag, conjugate)`` triple in evaluation order;
    ``channels`` are the group's channels, each an ordered sequence of
    ``(product_index, part, scale)`` terms. Every product is evaluated once per
    anchor and reused by every term that names it; the terms are summed in
    their declared order and projected before the scale, exactly as
    :func:`qphase_sde.numerics.multitime.evaluate_multitime` does.

    ``source_columns`` maps the factor column (an index in the consumer's
    selected columns, and of the bounded history window) onto the column of
    the borrowed tile sample block. The history branch reads the selected
    column directly, so a batched non-identity column view never copies the
    tile while preserving exactly the sample each anchor needs. ``anchor_first``
    is an absolute anchor index and ``chunk_start`` the absolute sample index
    of ``samples[:, 0, :]``.
    """
    max_column = max(
        (column for factors in products for column, _, _ in factors), default=-1
    )
    columns = (
        tuple(range(max_column + 1))
        if source_columns is None
        else tuple(int(column) for column in source_columns)
    )
    lines = [
        _PRELUDE.format(version=TEMPLATE_VERSION, kind="multitime", real=real),
        _MULTITIME_SIGNATURE.format(name=name),
        "{",
        "    const int row = blockIdx.x;",
        "    const int tid = threadIdx.x;",
        f"    double acc[{group_size}];",
        f"    for (int g = 0; g < {group_size}; ++g) acc[g] = 0.0;",
        "    const real_t* row_base = samples + (long long)row * row_stride * 2;",
        "    const real_t* history_row =",
        "        history + (long long)row * history_row_stride * 2;",
        "    for (int i = tid; i < n_anchors; i += blockDim.x) {",
    ]
    for index, factors in enumerate(products):
        lines.append(f"        double pr{index}, pi{index};")
        lines.append("        {")
        for position, (column, lag, conjugate) in enumerate(factors):
            source = columns[int(column)]
            sign = "-" if conjugate else ""
            lines.append(
                f"            const long long abs{position} = "
                f"(long long)(anchor_first + i) + ({lag});"
            )
            lines.append(
                f"            const real_t* sample{position} = row_base;"
            )
            lines.append(f"            if (abs{position} < (long long)chunk_start) {{")
            lines.append(
                f"                const long long hi{position} = "
                f"abs{position} - (long long)history_start;"
            )
            lines.append(
                f"                if (hi{position} >= 0 && hi{position} < "
                f"(long long)history_len) {{"
            )
            lines.append(
                f"                    sample{position} = history_row"
                f" + hi{position} * history_sample_stride * 2"
                f" + ({column}) * history_column_stride * 2;"
            )
            lines.append("                }")
            lines.append("            } else {")
            lines.append(
                f"                const long long so{position} = "
                f"abs{position} - (long long)chunk_start;"
            )
            lines.append(
                f"                sample{position} = row_base"
                f" + so{position} * sample_stride * 2"
                f" + ({source}) * column_stride * 2;"
            )
            lines.append("            }")
            lines.append(
                f"            double sr{position} = (double)sample{position}[0];"
            )
            lines.append(
                f"            double si{position} = {sign}"
                f"(double)sample{position}[1];"
            )
        lines.append("            double vr = sr0;")
        lines.append("            double vi = si0;")
        for position in range(1, len(factors)):
            lines.append("            {")
            lines.append("                double ar = vr, ai = vi;")
            lines.append(
                f"                double br = sr{position}, bi = si{position};"
            )
            lines.append("                vr = ar * br - ai * bi;")
            lines.append("                vi = ar * bi + ai * br;")
            lines.append("            }")
        lines.append(f"            pr{index} = vr;")
        lines.append(f"            pi{index} = vi;")
        lines.append("        }")
    for group_index, terms in enumerate(channels):
        expression = " + ".join(
            f"{_float_literal(scale)} * "
            f"({'pr' if part == 'real' else 'pi'}{product})"
            for product, part, scale in terms
        )
        lines.append(f"        acc[{group_index}] += 0.0 + ({expression});")
    lines += [
        "    }",
        "    extern __shared__ double smem[];",
        f"    block_reduce(smem, acc, blockDim.x, {group_size});",
        "    if (tid == 0) {",
        "        const long long base = (long long)row * sums_stride + sums_offset;",
        f"        for (int g = 0; g < {group_size}; ++g) {{",
        "            neumaier_add(&sums[base + g], &sums_error[base + g], smem[g]);",
        "            neumaier_add(&block_sums[base + g], &block_sums_error[base + g],",
        "                         smem[g]);",
        "        }",
        "    }",
        "}",
        "",
    ]
    return "\n".join(lines)


def _moment_source(
    *,
    name: str,
    real: str,
    modes: int,
    columns: Sequence[int] | None = None,
) -> str:
    """Emit the occupation-moment kernel of ``modes`` selected modes.

    ``columns`` maps each selected mode onto the column of the borrowed sample
    block that carries it (identity when omitted); ``n_i = re^2 + im^2`` is
    accumulated for every mode and ``n_i n_j`` for the upper triangle
    ``i <= j`` only. The full symmetric matrix is restored when the block
    writes its part sums, so the published per-trajectory matrix keeps the
    original mode order and exact symmetry.
    """
    source = (
        tuple(range(modes))
        if columns is None
        else tuple(int(column) for column in columns)
    )
    if len(source) != modes:
        raise ValueError(
            f"moment template of {modes} mode(s) received {len(source)} column(s)"
        )
    pairs = [(i, j) for i in range(modes) for j in range(i, modes)]
    n_elem = modes + len(pairs)
    lines = [
        _PRELUDE.format(version=TEMPLATE_VERSION, kind="moment", real=real),
        _MOMENT_SIGNATURE.format(name=name),
        "{",
        "    const int row = blockIdx.x;",
        "    const int tid = threadIdx.x;",
        f"    double acc[{n_elem}];",
        f"    for (int g = 0; g < {n_elem}; ++g) acc[g] = 0.0;",
        "    const real_t* row_base = samples + (long long)row * row_stride * 2;",
        "    for (int i = tid; i < n_anchors; i += blockDim.x) {",
        "        const real_t* anchor = row_base",
        "            + (long long)(anchor_first + i) * sample_stride * 2;",
    ]
    for mode in range(modes):
        column = source[mode]
        lines.append(
            f"        double re{mode} = (double)anchor[{column} * column_stride * 2], "
            f"im{mode} = (double)anchor[{column} * column_stride * 2 + 1];"
        )
        lines.append(
            f"        double n{mode} = re{mode} * re{mode} + im{mode} * im{mode};"
        )
        lines.append(f"        acc[{mode}] += n{mode};")
    for index, (i, j) in enumerate(pairs):
        lines.append(f"        acc[{modes + index}] += n{i} * n{j};")
    lines += [
        "    }",
        "    extern __shared__ double smem[];",
        f"    block_reduce(smem, acc, blockDim.x, {n_elem});",
        "    if (tid == 0) {",
        f"        const long long sum_base = (long long)row * {modes};",
        f"        const long long pair_base = (long long)row * {modes} * {modes};",
    ]
    for mode in range(modes):
        lines.append(
            f"        neumaier_add(&sums[sum_base + {mode}], "
            f"&sums_error[sum_base + {mode}], smem[{mode}]);"
        )
        lines.append(
            f"        neumaier_add(&block_sums[sum_base + {mode}], "
            f"&block_sums_error[sum_base + {mode}], smem[{mode}]);"
        )
    for index, (i, j) in enumerate(pairs):
        slot = modes + index
        # One triangle is accumulated; the mirror entry is written only for an
        # off-diagonal pair, so a diagonal moment is never added twice.
        slots = [(i, j)] if i == j else [(i, j), (j, i)]
        for a, b in slots:
            lines.append(
                f"        neumaier_add(&products[pair_base + {a} * {modes} + {b}], "
                f"&products_error[pair_base + {a} * {modes} + {b}], smem[{slot}]);"
            )
            lines.append(
                "        neumaier_add(&block_products"
                f"[pair_base + {a} * {modes} + {b}],"
            )
            lines.append(
                "                        &block_products_error"
                f"[pair_base + {a} * {modes} + {b}],"
            )
            lines.append(f"                        smem[{slot}]);")
    lines += ["    }", "}", ""]
    return "\n".join(lines)


def _channels_source(
    *, name: str, real: str, columns: Sequence[int], group_size: int
) -> str:
    """Emit the reduction of ``group_size`` named real channels."""
    lines = [
        _PRELUDE.format(version=TEMPLATE_VERSION, kind="channels", real=real),
        _CHANNELS_SIGNATURE.format(name=name),
        "{",
        "    const int row = blockIdx.x;",
        "    const int tid = threadIdx.x;",
        f"    double acc[{group_size}];",
        f"    for (int g = 0; g < {group_size}; ++g) acc[g] = 0.0;",
        "    const real_t* row_base = samples + (long long)row * row_stride;",
        "    for (int i = tid; i < n_samples; i += blockDim.x) {",
        "        const real_t* window = row_base"
        " + (long long)(first + i) * sample_stride;",
    ]
    for index, column in enumerate(columns):
        lines.append(
            f"        acc[{index}] += (double)window[{column} * column_stride];"
        )
    lines += [
        "    }",
        "    extern __shared__ double smem[];",
        f"    block_reduce(smem, acc, blockDim.x, {group_size});",
        "    if (tid == 0) {",
        "        const long long base = (long long)row * sums_stride + sums_offset;",
        f"        for (int g = 0; g < {group_size}; ++g) {{",
        "            neumaier_add(&sums[base + g], &sums_error[base + g], smem[g]);",
        "            neumaier_add(&block_sums[base + g], &block_sums_error[base + g],",
        "                         smem[g]);",
        "        }",
        "    }",
        "}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# compilation and cache
# ---------------------------------------------------------------------------


def _device_arch() -> str:
    """Return the compute capability of the current device as ``sm_XY``."""
    import cupy as cp

    capability = int(cp.cuda.Device().compute_capability)
    return f"sm_{capability}"


def _compile(
    *,
    kind: str,
    key: tuple[Any, ...],
    source: str,
    name: str,
    options: tuple[str, ...] = (),
) -> Any:
    """Compile one generated kernel once per distinct key and cache it.

    The cache key holds the template version, the emitted source digest (which
    covers every structural fact and compile-time constant), the device
    architecture, the compile options and the exact variant key of the caller
    (channel group, mode count, layout). Nothing that a run parameter changes —
    a sample count, a window, a bias value, a session — is part of it, so a
    parameter point never compiles a kernel of its own.
    """
    import cupy as cp

    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    full_key = (
        TEMPLATE_VERSION,
        kind,
        digest,
        _device_arch(),
        options,
        key,
    )
    cached = _KERNEL_CACHE.get(full_key)
    if cached is not None:
        return cached
    kernel = cp.RawKernel(source, name, options=tuple(options))
    kernel.compile()
    if len(_KERNEL_CACHE) >= _KERNEL_CACHE_LIMIT:
        _KERNEL_CACHE.pop(next(iter(_KERNEL_CACHE)))
    _KERNEL_CACHE[full_key] = kernel
    return kernel


def _kernel_name(kind: str, key: tuple[Any, ...]) -> str:
    """Return a stable identifier for one generated entry point.

    The key holds every structural fact the emitted source depends on (channel
    group, mode columns, ordered factor sequences, projections, scales), so the
    identifier of one variant is stable across runs and distinct across
    variants.
    """
    digest = hashlib.sha256(
        (TEMPLATE_VERSION + "\0" + kind + "\0" + repr(key)).encode("utf-8")
    ).hexdigest()
    return f"sde_{kind}_{digest[:16]}"


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------


def _require_declared_complex128(spec: ReductionSpec, *, family: str) -> None:
    """Refuse to compile a complex template for another declared dtype.

    The generated complex templates read ``complex128`` only (the request is
    written as ``complex128`` in the code key and as ``double`` in the emitted
    source). A description that declares another sample dtype names a stream
    these templates cannot read, so it is refused instead of producing a kernel
    whose declared precision and actual reads disagree.
    """
    declared = str(spec.input.dtype)
    if declared != str(COMPLEX_SAMPLE_DTYPE):
        raise ValueError(
            f"the {family} template reads {COMPLEX_SAMPLE_DTYPE} samples; the "
            f"description declares {declared!r}"
        )


def _require_sample_view(
    samples: Any,
    *,
    what: str,
    dtype: np.dtype,
    columns: Sequence[int] = (),
) -> None:
    """Reject a sample view the emitted source would misinterpret.

    The generated templates address a view through ``shape`` and ``strides``
    only, so every fact they assume is checked here, before a kernel is
    launched and therefore before any element is read: the exact sample dtype
    (a complex template reads two adjacent ``real_t`` scalars per element and
    would read a real element as a complex pair), three axes, non-negative
    strides and the columns the source indexes. Nothing is converted — a view
    that does not fit the plan is refused and the caller sees why.
    """
    actual = np.dtype(getattr(samples, "dtype", None))
    if actual != dtype:
        raise TypeError(
            f"{what} carries {actual} samples but the generated kernel reads "
            f"{dtype}; the plan was sized for {dtype} samples and the fused "
            "reduction is refused rather than reinterpreting the bytes"
        )
    shape = tuple(int(size) for size in samples.shape)
    if len(shape) != 3:
        raise ValueError(
            f"{what} must be a (rows, samples, columns) view; got shape {shape}"
        )
    if shape[0] < 1:
        raise ValueError(f"{what} carries no row to reduce")
    if shape[1] < 1:
        raise ValueError(f"{what} carries no sample to reduce")
    for axis, stride in enumerate(int(step) for step in samples.strides):
        if stride < 0:
            raise ValueError(
                f"{what} has a negative stride on axis {axis}; the generated "
                "kernel walks every axis forward"
            )
    if columns:
        needed = max(int(column) for column in columns)
        if needed >= shape[2]:
            raise ValueError(
                f"{what} carries {shape[2]} column(s) but the generated kernel "
                f"reads column {needed}"
            )


def _require_accumulator(
    array: Any,
    *,
    what: str,
    rows: int,
    tail_shape: tuple[int, ...] | None = None,
    min_width: int | None = None,
) -> None:
    """Reject an accumulator the generated kernel would write out of bounds.

    The block writes its part sums with linear indexing
    (``row * stride + offset``), so the array must be the compensated float64
    layout of the generic path, carry the row count of the sample view and be
    C-contiguous over its rows. ``tail_shape`` is the exact per-row shape a
    template writes, ``min_width`` the smallest per-row element count a grouped
    template needs when the accumulator holds every group.
    """
    actual = np.dtype(getattr(array, "dtype", None))
    if actual != ACCUMULATOR_DTYPE:
        raise TypeError(
            f"{what} carries {actual} accumulators but the generated kernel "
            f"writes {ACCUMULATOR_DTYPE}"
        )
    shape = tuple(int(size) for size in array.shape)
    if not shape:
        raise ValueError(f"{what} is a scalar; a (rows, ...) accumulator is needed")
    if shape[0] != int(rows):
        raise ValueError(
            f"{what} carries {shape[0]} row(s) but the sample view carries "
            f"{int(rows)}"
        )
    if tail_shape is not None and shape[1:] != tuple(tail_shape):
        raise ValueError(
            f"{what} has shape {shape}; the generated kernel writes "
            f"({int(rows)}, {', '.join(str(dim) for dim in tail_shape)})"
        )
    if min_width is not None:
        per_row = 1
        for dim in shape[1:]:
            per_row *= dim
        if per_row < int(min_width):
            raise ValueError(
                f"{what} holds {per_row} accumulator(s) per row but the "
                f"generated kernel writes {int(min_width)}; shape {shape}"
            )
    if not bool(getattr(getattr(array, "flags", None), "c_contiguous", True)):
        raise ValueError(
            f"{what} is not C-contiguous; the generated kernel writes its "
            f"part sums with linear indexing (shape {shape})"
        )


# ---------------------------------------------------------------------------
# bound reductions
# ---------------------------------------------------------------------------


class FusedReduction:
    """The reduction kernels of one node input, bound to one description.

    A reduction object holds no per-point state: it only launches kernels that
    add one sample window into the accumulator arrays the caller passes, so one
    instance serves every scan point and every trajectory batch of a run.
    """

    #: Sample dtype every generated template of this reduction reads. A caller
    #: about to deliver a stream of another dtype refuses the run before the
    #: first sample instead of letting the kernel reinterpret the buffer.
    sample_dtype: np.dtype = COMPLEX_SAMPLE_DTYPE

    def __init__(self, *, kind: str, spec: ReductionSpec) -> None:
        self.kind = kind
        self.spec = spec
        self._kernels: list[dict[str, Any]] = []

    @property
    def template_version(self) -> str:
        """Version of the template that emitted these kernels."""
        return TEMPLATE_VERSION

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        """Return a short description of this bound reduction."""
        return f"<FusedReduction {self.kind} groups={len(self._kernels)}>"

    def _launch(self, entry: dict[str, Any], rows: int, *args: Any) -> None:
        _LAUNCH_COUNTS[f"{self.kind}:{entry['name']}"] += 1
        entry["kernel"](
            (int(rows), 1, 1),
            (int(entry["block_dim"]), 1, 1),
            args,
            shared_mem=int(entry["shared_bytes"]),
        )


def _moment_reduction(
    spec: ReductionSpec, column_map: Sequence[int] | None = None
) -> FusedReduction:
    """Build the occupation-moment kernel of one description."""
    _require_declared_complex128(spec, family="occupation-moment")
    modes = int(spec.observable.channels)
    if modes < 1:
        raise ValueError("the moment reduction needs at least one mode")
    if modes > MOMENT_MODE_LIMIT:
        raise ValueError(
            f"{modes} modes exceed the unrolled register budget of "
            f"{MOMENT_MODE_LIMIT} modes per thread"
        )
    columns = (
        tuple(int(column) for column in spec.input.columns)
        if column_map is None
        else tuple(int(column) for column in column_map)
    )
    n_elem = modes + modes * (modes + 1) // 2
    key = moment_code_key(modes, "complex128", columns=columns)
    block_dim = int(key[-1])
    name = _kernel_name("moment", key)
    source = _moment_source(
        name=name, real="double", modes=modes, columns=columns
    )
    kernel = _compile(kind="moment", key=key, source=source, name=name)
    reduction = MomentReduction(kind="moment", spec=spec)
    reduction._kernels.append(
        {
            "name": name,
            "kernel": kernel,
            "group": tuple(range(modes)),
            "columns": columns,
            "block_dim": block_dim,
            "shared_bytes": block_dim * n_elem * 8,
        }
    )
    return reduction


class MomentReduction(FusedReduction):
    """Occupation-moment reduction of one node input's selected modes."""

    def fold(
        self,
        samples: Any,
        *,
        first: int,
        last: int,
        sums: Any,
        sums_error: Any,
        products: Any,
        products_error: Any,
        block_sums: Any,
        block_sums_error: Any,
        block_products: Any,
        block_products_error: Any,
        sample_start: int = 0,
    ) -> None:
        """Add the anchors ``[first, last)`` of ``samples`` to the accumulators.

        ``samples`` may be a single-point window or the point-major tile view
        of ``P * B`` rows; the accumulators carry the matching row count, so
        the very same launch reduces every scan point at once. ``first``/``last``
        are sample offsets inside the delivered block (``sample_start`` is the
        absolute index of its first sample; the occupation kernel has lag 0 and
        needs no history branch). The moment kernel indexes its rows directly,
        so a non-identical column selection is compiled into the emitted
        source instead of copying the tile.
        """
        del sample_start
        count = int(last) - int(first)
        if count <= 0:
            return
        entry = self._kernels[0]
        rows = int(samples.shape[0]) if len(samples.shape) > 0 else 0
        _require_sample_view(
            samples,
            what="the occupation-moment sample view",
            dtype=self.sample_dtype,
            columns=tuple(entry["columns"]),
        )
        modes = len(entry["columns"])
        for name, array, tail in (
            ("sums", sums, (modes,)),
            ("sums_error", sums_error, (modes,)),
            ("products", products, (modes, modes)),
            ("products_error", products_error, (modes, modes)),
            ("block_sums", block_sums, (modes,)),
            ("block_sums_error", block_sums_error, (modes,)),
            ("block_products", block_products, (modes, modes)),
            ("block_products_error", block_products_error, (modes, modes)),
        ):
            _require_accumulator(array, what=name, rows=rows, tail_shape=tail)
        self._launch(
            entry,
            int(samples.shape[0]),
            samples,
            _row_stride(samples),
            _sample_stride(samples),
            _column_stride(samples),
            int(first),
            count,
            sums,
            sums_error,
            products,
            products_error,
            block_sums,
            block_sums_error,
            block_products,
            block_products_error,
        )


class MultitimeReduction(FusedReduction):
    """Delayed-product reduction of one node input's channel groups."""

    def fold(
        self,
        samples: Any,
        *,
        first: int,
        last: int,
        sums: Any,
        sums_error: Any,
        block_sums: Any,
        block_sums_error: Any,
        anchor_first: int,
        sample_start: int,
        history: Any | None = None,
        history_start: int = 0,
        history_len: int = 0,
    ) -> None:
        """Add the anchors ``[anchor_first + first, anchor_first + last)``.

        ``samples`` may be one point's window or the point-major tile view of
        ``P * B`` rows; ``anchor_first`` is the absolute index of the first
        anchor of the block (so ``first`` is an offset inside the launch) and
        ``sample_start`` the absolute sample index of ``samples[:, 0, :]``.
        ``history`` is the optional bounded point-major history view; a factor
        whose absolute sample precedes ``sample_start`` reads it there instead
        of copying a concatenated window.
        """
        count = int(last) - int(first)
        if count <= 0:
            return
        source_columns = tuple(
            dict.fromkeys(
                int(source)
                for entry in self._kernels
                for source in entry["source_columns"]
            )
        )
        history_columns = tuple(
            dict.fromkeys(
                int(column)
                for entry in self._kernels
                for column in entry["history_columns"]
            )
        )
        _require_sample_view(
            samples,
            what="the delayed-product sample view",
            dtype=self.sample_dtype,
            columns=source_columns,
        )
        rows = int(samples.shape[0])
        width = max(int(entry["group"][-1]) + 1 for entry in self._kernels)
        for name, array in (
            ("sums", sums),
            ("sums_error", sums_error),
            ("block_sums", block_sums),
            ("block_sums_error", block_sums_error),
        ):
            _require_accumulator(array, what=name, rows=rows, min_width=width)
        row_stride = _row_stride(samples)
        sample_stride = _sample_stride(samples)
        column_stride = _column_stride(samples)
        stride = int(sums.shape[1])
        if history is None:
            history_base = samples
            history_row_stride = row_stride
            history_sample_stride = sample_stride
            history_column_stride = column_stride
        else:
            _require_sample_view(
                history,
                what="the delayed-product history view",
                dtype=self.sample_dtype,
                columns=history_columns,
            )
            if int(history.shape[0]) != rows:
                raise ValueError(
                    f"the delayed-product history carries "
                    f"{int(history.shape[0])} row(s) but the sample view "
                    f"carries {rows}"
                )
            history_base = history
            history_row_stride = _row_stride(history)
            history_sample_stride = _sample_stride(history)
            history_column_stride = _column_stride(history)
        for entry in self._kernels:
            self._launch(
                entry,
                rows,
                samples,
                row_stride,
                sample_stride,
                column_stride,
                int(sample_start),
                history_base,
                history_row_stride,
                history_sample_stride,
                history_column_stride,
                int(history_start),
                int(history_len),
                int(anchor_first) + int(first),
                count,
                sums,
                sums_error,
                block_sums,
                block_sums_error,
                stride,
                int(entry["group"][0]),
            )


class ChannelReduction(FusedReduction):
    """Reduction of named real channels of an incoming sampled-observable stream."""

    def fold(
        self,
        samples: Any,
        *,
        first: int,
        last: int,
        sums: Any,
        sums_error: Any,
        block_sums: Any,
        block_sums_error: Any,
        anchor_first: int = 0,
        sample_start: int = 0,
        history: Any | None = None,
        history_start: int = 0,
        history_len: int = 0,
    ) -> None:
        """Add the samples ``[first, last)`` of ``samples`` to the accumulators."""
        del anchor_first, sample_start, history, history_start, history_len
        count = int(last) - int(first)
        if count <= 0:
            return
        _require_sample_view(
            samples,
            what="the real-channel sample view",
            dtype=self.sample_dtype,
            columns=tuple(
                column
                for entry in self._kernels
                for column in entry["columns"]
            ),
        )
        rows = int(samples.shape[0])
        width = max(int(entry["group"][-1]) + 1 for entry in self._kernels)
        for name, array in (
            ("sums", sums),
            ("sums_error", sums_error),
            ("block_sums", block_sums),
            ("block_sums_error", block_sums_error),
        ):
            _require_accumulator(array, what=name, rows=rows, min_width=width)
        row_stride = _row_stride(samples)
        sample_stride = _sample_stride(samples)
        column_stride = _column_stride(samples)
        stride = int(sums.shape[1])
        for entry in self._kernels:
            self._launch(
                entry,
                rows,
                samples,
                row_stride,
                sample_stride,
                column_stride,
                int(first),
                count,
                sums,
                sums_error,
                block_sums,
                block_sums_error,
                stride,
                int(entry["group"][0]),
            )


def _row_stride(samples: Any) -> int:
    """Row stride of a ``(rows, width, columns)`` view, in scalars of its dtype."""
    itemsize = int(samples.dtype.itemsize)
    stride = int(samples.strides[0]) // itemsize
    if stride * itemsize != int(samples.strides[0]):
        raise ValueError("the sample view has a row stride that is not a multiple "
                         "of its itemsize")
    return stride


def _sample_stride(samples: Any) -> int:
    """Sample-axis stride of a ``(rows, width, columns)`` view, in scalars."""
    itemsize = int(samples.dtype.itemsize)
    stride = int(samples.strides[1]) // itemsize
    if stride * itemsize != int(samples.strides[1]):
        raise ValueError("the sample view has a sample stride that is not a "
                         "multiple of its itemsize")
    return stride


def _column_stride(samples: Any) -> int:
    """Channel-axis stride of a ``(rows, width, columns)`` view, in scalars.

    A complex sample occupies two adjacent scalars (real then imaginary part),
    which is why the emitted code multiplies this stride by two. Reading the
    stride from the view instead of assuming a layout keeps a transposed or
    sliced delivery correct instead of silently wrong.
    """
    itemsize = int(samples.dtype.itemsize)
    stride = int(samples.strides[2]) // itemsize
    if stride * itemsize != int(samples.strides[2]):
        raise ValueError("the sample view has a channel stride that is not a "
                         "multiple of its dtype itemsize")
    return stride


def _block_dim(n_elem: int) -> int:
    """Return the block size that keeps the shared part sums under 16 KiB."""
    for block_dim in (256, 128, 64, 32):
        if block_dim * n_elem * 8 <= 16 * 1024:
            return block_dim
    return 32


def _channel_groups(count: int, limit: int) -> tuple[tuple[int, ...], ...]:
    """Partition ``count`` channels into register-bounded groups."""
    limit = max(1, int(limit))
    return tuple(
        tuple(range(start, min(count, start + limit)))
        for start in range(0, int(count), limit)
    )


def channel_groups(count: int, limit: int = CHANNEL_GROUP_LIMIT) -> tuple[
    tuple[int, ...], ...
]:
    """Public alias of the register-bounded channel grouping."""
    return _channel_groups(count, limit)


def moment_code_key(
    modes: int,
    dtype: str = "complex128",
    *,
    columns: Sequence[int] | None = None,
) -> tuple[Any, ...]:
    """Cache key of the occupation-moment template of one variant.

    Every fact the emitted code depends on is in it: the template family, the
    sample dtype, the mode count, the mode-to-column mapping of the delivered
    stream (a non-identity selection reads its columns in the kernel instead
    of copying the tile) and the block size the block-reduction needs for its
    shared part sums. No run parameter is.
    """
    n_elem = modes + modes * (modes + 1) // 2
    source = (
        tuple(range(int(modes)))
        if columns is None
        else tuple(int(column) for column in columns)
    )
    return ("moment", dtype, int(modes), source, _block_dim(n_elem))


def multitime_code_key(
    *,
    compiled: Any,
    group: Sequence[int],
    dtype: str = "complex128",
    column_map: Sequence[int] | None = None,
) -> tuple[Any, ...]:
    """Cache key of the delayed-product template of one channel group.

    Holds the group, the ordered factor sequences it reads (with the columns,
    lags and conjugations the expression resolved to), the projections, the
    term order and the coefficients, because all of them are emitted as
    source: a changed coefficient is a different kernel, and a coefficient is a
    compile-time constant of the *expression*, never of the parameter point.
    """
    needed: list[int] = []
    channels: list[tuple[tuple[int, str, float], ...]] = []
    for channel_index in group:
        terms: list[tuple[int, str, float]] = []
        for term in compiled.channels[int(channel_index)].terms:
            if term.product not in needed:
                needed.append(term.product)
            terms.append(
                (needed.index(term.product), str(term.part), float(term.scale))
            )
        channels.append(tuple(terms))
    source_map = (
        None
        if column_map is None
        else tuple(int(column) for column in column_map)
    )
    products = tuple(
        tuple(
            (
                int(column)
                if source_map is None
                else source_map[int(column)],
                int(lag),
                bool(conjugate),
            )
            for column, lag, conjugate in compiled.products[index].factors
        )
        for index in needed
    )
    return (
        "multitime",
        dtype,
        tuple(int(index) for index in group),
        products,
        tuple(channels),
        _block_dim(len(group)),
    )


def channels_code_key(
    *, columns: Sequence[int], group: Sequence[int], dtype: str
) -> tuple[Any, ...]:
    """Cache key of the real-channel template of one channel group."""
    selected = tuple(int(columns[int(index)]) for index in group)
    return (
        "channels",
        str(dtype),
        tuple(int(index) for index in group),
        selected,
        _block_dim(len(group)),
    )


def _multitime_reduction(
    spec: ReductionSpec, column_map: Sequence[int] | None = None
) -> FusedReduction:
    """Build the delayed-product kernels of one description."""
    _require_declared_complex128(spec, family="delayed-product")
    compiled = spec.observable.compiled
    if compiled is None:
        raise ValueError("the delayed-product description carries no compiled")
    groups = spec.execution.channel_groups or _channel_groups(
        compiled.n_channels, CHANNEL_GROUP_LIMIT
    )
    max_column = max(
        (
            int(column)
            for product in compiled.products
            for column, _lag, _conj in product.factors
        ),
        default=-1,
    )
    source_columns = (
        None
        if column_map is None
        else tuple(int(column) for column in column_map)
    )
    if source_columns is not None and max_column >= len(source_columns):
        raise ValueError(
            f"the delayed-product description reads column {max_column} but "
            f"only {len(source_columns)} delivered column(s) are mapped"
        )
    reduction = MultitimeReduction(kind="multitime", spec=spec)
    for group in groups:
        needed: list[int] = []
        channels: list[list[tuple[int, str, float]]] = []
        for channel_index in group:
            channel = compiled.channels[channel_index]
            terms: list[tuple[int, str, float]] = []
            for term in channel.terms:
                part = str(term.part)
                if part not in ("real", "imag"):
                    raise ValueError(
                        f"the delayed-product template projects onto {part!r}; "
                        "only real and imag are generated"
                    )
                if term.product not in needed:
                    needed.append(term.product)
                terms.append((needed.index(term.product), part, float(term.scale)))
            channels.append(terms)
        products = [compiled.products[index].factors for index in needed]
        key = multitime_code_key(
            compiled=compiled, group=group, column_map=source_columns
        )
        block_dim = int(key[5])
        name = _kernel_name("multitime", key)
        source = _multitime_source(
            name=name,
            real="double",
            group_size=len(group),
            products=products,
            channels=channels,
            source_columns=source_columns,
        )
        kernel = _compile(kind="multitime", key=key, source=source, name=name)
        factor_columns = [
            int(column)
            for factors in products
            for column, _lag, _conjugate in factors
        ]
        reduction._kernels.append(
            {
                "name": name,
                "kernel": kernel,
                "group": tuple(group),
                "block_dim": block_dim,
                "shared_bytes": block_dim * len(group) * 8,
                "history_columns": tuple(factor_columns),
                "source_columns": tuple(
                    column
                    if source_columns is None
                    else source_columns[column]
                    for column in factor_columns
                ),
            }
        )
    return reduction


def _channels_reduction(spec: ReductionSpec) -> FusedReduction:
    """Build the real-channel reduction kernels of one description."""
    dtype = spec.input.dtype
    if dtype not in ("float64", "float32"):
        raise ValueError(f"real channel samples of dtype {dtype!r} are not supported")
    real = "double" if dtype == "float64" else "float"
    columns = tuple(int(column) for column in spec.input.columns)
    groups = spec.execution.channel_groups or _channel_groups(
        len(columns), CHANNEL_GROUP_LIMIT
    )
    reduction = ChannelReduction(kind="channels", spec=spec)
    reduction.sample_dtype = np.dtype(dtype)
    for group in groups:
        selected = tuple(columns[index] for index in group)
        key = channels_code_key(columns=columns, group=group, dtype=dtype)
        block_dim = int(key[4])
        name = _kernel_name("channels", key)
        source = _channels_source(
            name=name, real=real, columns=selected, group_size=len(group)
        )
        kernel = _compile(kind="channels", key=key, source=source, name=name)
        reduction._kernels.append(
            {
                "name": name,
                "kernel": kernel,
                "group": tuple(group),
                "columns": selected,
                "block_dim": block_dim,
                "shared_bytes": block_dim * len(group) * 8,
            }
        )
    return reduction


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------


def prepare_fused_reduction(
    spec: ReductionSpec,
    *,
    backend: Any,
    column_map: Sequence[int] | None = None,
) -> tuple[FusedReduction | None, str]:
    """Build the reduction a description selects, or explain why it cannot.

    Returns ``(reduction, reason)``. ``reduction is None`` means the generic
    streaming path stays selected and ``reason`` says why; a non-empty reason
    with a reduction object is never returned. The function compiles the
    generated kernel on first use (the planning path never calls it), and it
    never swallows a failure of a *forced* selection: forcing the fused path in
    a test raises instead of silently degrading.

    The fallback is only ever taken at preparation time, before any sample is
    consumed: the state layout of both implementations is identical, so a
    prepared state — including a restored one — continues exactly the same
    stream.
    """
    forced = _FORCED_IMPLEMENTATION
    name = str(getattr(backend, "name", backend))
    if forced is None:
        if spec.execution.implementation == GENERIC_IMPLEMENTATION:
            return None, spec.execution.fallback_reason or "not_specialised"
        if name != "cupy":
            return None, f"backend_not_cupy:{name}"
    elif forced == "generic":
        return None, "forced_generic"
    elif forced != "cupy_fused":
        raise ValueError(f"unknown forced reduction implementation {forced!r}")
    try:
        return _build(spec, column_map), ""
    except Exception as error:  # noqa: BLE001 - reported as the fallback reason
        if forced is not None:
            raise
        return None, f"kernel_preparation_failed:{type(error).__name__}:{error}"


def _build(
    spec: ReductionSpec, column_map: Sequence[int] | None = None
) -> FusedReduction:
    """Dispatch one description onto its template family."""
    kind = spec.facts.get("template")
    if kind == "moment":
        return _moment_reduction(spec, column_map)
    if kind == "multitime":
        return _multitime_reduction(spec, column_map)
    if kind == "channels":
        if column_map is not None and tuple(int(c) for c in column_map) != tuple(
            range(len(column_map))
        ):
            raise ValueError(
                "the real-channel template requires an identity column map"
            )
        return _channels_reduction(spec)
    raise ValueError(f"no reduction template for {kind!r}")
