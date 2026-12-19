"""Memory-budget and workspace accounting for the SDE execution planner.

The numbers here decide how a scan is split into tiles and trajectory
batches; they read backend capabilities but never mutate the plan.
"""

from __future__ import annotations

import math
from typing import Any

from .plans import _AnalyserWorkspace

_MIB = 1024**2
_DEFAULT_DEVICE_FRACTION = 0.75
_MAX_RESERVE_BYTES = 256 * _MIB
#: Real itemsize of the sample dtypes the planner can propagate along edges.
_DTYPE_REAL_ITEMSIZE = {
    "float16": 2,
    "complex32": 2,
    "float32": 4,
    "complex64": 4,
    "float64": 8,
    "complex128": 8,
}


def _validate_analyser_sampling(config: Any, analysers: dict[str, Any]) -> None:
    for name, analyser in analysers.items():
        analyser_config = getattr(analyser, "config", None)
        expected = getattr(analyser_config, "expected_freq_max", None)
        if expected is None:
            continue
        override_dt = getattr(analyser_config, "dt", None)
        sample_dt = (
            float(override_dt)
            if override_dt is not None
            else float(config.dt) * int(config.analysis_stride)
        )
        convention = getattr(analyser_config, "convention", "symmetric")
        nyquist = (
            math.pi / sample_dt
            if convention in {"symmetric", "unitary"}
            else 0.5 / sample_dt
        )
        if float(expected) >= nyquist:
            factor = math.pi if convention in {"symmetric", "unitary"} else 0.5
            if override_dt is None:
                maximum_stride = max(
                    0,
                    math.ceil(factor / (float(config.dt) * float(expected))) - 1,
                )
                remedy = f"use analysis_stride <= {maximum_stride}"
            else:
                remedy = "reduce the analyser dt override"
            raise ValueError(
                f"analyser {name!r} expected_freq_max={float(expected):.6g} "
                f"reaches or exceeds the Nyquist limit {nyquist:.6g} for "
                f"sample dt={sample_dt:.6g}; {remedy}"
            )

def _memory_budget(
    backend_name: str,
    resources: Any | None,
    *,
    device_memory: tuple[int, int] | None,
) -> tuple[str, int | None, int | None, int | None, float | None]:
    if backend_name == "cupy":
        fraction = getattr(resources, "gpu_memory_fraction", None)
        fraction = _DEFAULT_DEVICE_FRACTION if fraction is None else float(fraction)
        memory = device_memory if device_memory is not None else _cupy_memory_info()
        if memory is None:
            return "gpu", None, None, None, fraction
        free, total = (int(memory[0]), int(memory[1]))
        budget = min(free, int(total * fraction))
        return "gpu", budget, free, total, fraction

    limit_mib = getattr(resources, "memory_limit_mib", None)
    hardware = getattr(resources, "hardware", None)
    available_mib = getattr(hardware, "available_memory_mib", None)
    total_mib = getattr(hardware, "total_memory_mib", None)
    available_bytes = None if available_mib is None else int(available_mib) * _MIB
    total_bytes = None if total_mib is None else int(total_mib) * _MIB
    if limit_mib is not None:
        configured = int(limit_mib) * _MIB
        budget = (
            configured
            if available_bytes is None
            else min(configured, int(available_bytes * _DEFAULT_DEVICE_FRACTION))
        )
        return "host", budget, available_bytes, total_bytes, None
    if available_bytes is None:
        return "host", None, None, total_bytes, None
    return (
        "host",
        int(available_bytes * _DEFAULT_DEVICE_FRACTION),
        available_bytes,
        total_bytes,
        None,
    )

def _host_memory_budget(
    resources: Any | None,
) -> tuple[int | None, int | None, int | None]:
    """Return the host budget even when the active backend is a GPU."""
    limit_mib = getattr(resources, "memory_limit_mib", None)
    hardware = getattr(resources, "hardware", None)
    available_mib = getattr(hardware, "available_memory_mib", None)
    total_mib = getattr(hardware, "total_memory_mib", None)
    available = None if available_mib is None else int(available_mib) * _MIB
    total = None if total_mib is None else int(total_mib) * _MIB
    if limit_mib is not None:
        configured = int(limit_mib) * _MIB
        budget = (
            configured
            if available is None
            else min(configured, int(available * _DEFAULT_DEVICE_FRACTION))
        )
        return budget, available, total
    if available is None:
        return None, None, total
    return int(available * _DEFAULT_DEVICE_FRACTION), available, total

def _cupy_memory_info() -> tuple[int, int] | None:
    try:
        import cupy as cp

        free, total = cp.cuda.runtime.memGetInfo()
        return int(free), int(total)
    except Exception:
        return None

def _real_dtype(backend: Any) -> tuple[str, int]:
    value = str(getattr(getattr(backend, "config", None), "float_dtype", "float64"))
    if value in {"float16", "half"}:
        return "float16", 2
    if value in {"float32", "single"}:
        return "float32", 4
    return "float64", 8

def _backend_name(backend: Any) -> str:
    try:
        return str(backend.backend_name()).lower()
    except Exception:
        return type(backend).__name__.lower()

def _stream_real_itemsize(dtype: str | None, fallback: int) -> int:
    """Real itemsize of a sample dtype name, or the job's own precision."""
    return _DTYPE_REAL_ITEMSIZE.get(str(dtype or "").lower(), int(fallback))


def _stream_sample_itemsize(
    dtype: str | None, complex_fallback: int, real_fallback: int
) -> int:
    """Full itemsize of one sample of a stream dtype name.

    A complex sample occupies two reals; a real channel stream occupies one.
    Unknown or missing dtype names fall back to the job's complex sample size.
    """
    name = str(dtype or "").lower()
    real = _DTYPE_REAL_ITEMSIZE.get(name)
    if real is None:
        return int(complex_fallback)
    if name.startswith("complex"):
        return int(2 * real)
    return int(real)


def _node_stream_phase(phase: Any | None) -> bool:
    """Whether a resolved node phase is a time-phase consumer of the stream."""
    if phase is None:
        return False
    from .streaming import CHUNK, TIME_REDUCTION

    return str(getattr(phase, "phase", "")) in {CHUNK, TIME_REDUCTION}


def resolved_node_reduction(
    phase: Any | None, *, time_streamed: bool
) -> Any | None:
    """Return the reduction description of a node that really streams.

    The planner resolves the node's *actual* execution implementation here, in
    one place, for both the budget decision and the reported node plan: only a
    node of a time-streamed plan whose phase is a chunk or time-reduction
    consumer runs the fused streaming reduction. A materialized plan hands the
    same node the whole record through ``execute``, which allocates the
    plugin's own temporaries — its moment ``abs``/contraction arrays, its
    ``evaluate_multitime`` window and ``core.fold`` — so the description is
    dropped. An estimator that sized itself from the fused kernel's zero
    scratch would bill nothing for a path that allocates; dropping the
    description makes it bill the materialized formula instead, and the
    reported node plan no longer claims a fused implementation that never runs.
    """
    if phase is None or not bool(time_streamed):
        return None
    if not _node_stream_phase(phase):
        return None
    return getattr(phase, "reduction", None)


def _node_workspace_request(
    *,
    trajectory_bytes: int,
    n_traj: int,
    total_n_traj: int,
    saved_samples: int,
    n_channels: int,
    real_itemsize: int,
    backend_name: str,
    phase: Any | None,
    chunk_samples: int = 0,
    time_streamed: bool = False,
):
    """Build the workspace request of one analyser node.

    ``phase`` is the node's own resolved :class:`~.streaming.NodePhase`: its
    incoming channel count, sample precision and effective sample count
    describe the stream the node really consumes, which is what an estimator
    that sizes itself from its input (``modes=None``) must be billed for. The
    job-level record facts are the fallback for a job whose graph was not
    resolved into phases. One request serves both the budget decision and the
    reported ``NodeExecutionPlan``, so a node cannot be sized from one stream
    and reported against another.

    ``saved_samples`` is the *complete* effective sample count of that stream
    and ``chunk_samples`` the largest sample count one delivery can hand the
    node (the plan's chunk capacity). ``time_streamed`` reports whether the
    node is a time-phase consumer, whose output is never materialized. The two
    counts are separate parameters on purpose: an unpublished intermediate
    transform is billed by its delivery capacity, only a product that really
    holds the whole stream by the complete length.

    The reduction description is forwarded only when the node really runs the
    fused streaming reduction (:func:`resolved_node_reduction`); a materialized
    node keeps the estimator's own formula.
    """
    from qphase_sde.contracts.analyser import AnalyserWorkspaceRequest

    channels = int(n_channels)
    samples = int(saved_samples)
    itemsize = int(real_itemsize)
    streamed = bool(time_streamed)
    if phase is not None:
        if phase.input_modes:
            channels = len(phase.input_modes)
        if int(phase.planned_samples) > 0:
            samples = int(phase.planned_samples)
        itemsize = _stream_real_itemsize(phase.input_dtype, itemsize)
        streamed = streamed and _node_stream_phase(phase)
    return AnalyserWorkspaceRequest(
        trajectory_bytes=int(trajectory_bytes),
        n_traj=int(n_traj),
        saved_samples=samples,
        n_channels=channels,
        real_itemsize=itemsize,
        backend_name=backend_name,
        total_n_traj=int(total_n_traj),
        chunk_samples=int(chunk_samples),
        time_streamed=streamed,
        reduction=resolved_node_reduction(phase, time_streamed=streamed),
    )


def _analyzer_workspace_bytes(
    trajectory_per_point: int,
    analysers: dict[str, Any],
    *,
    n_traj: int,
    total_n_traj: int,
    saved_samples: int,
    n_channels: int,
    real_itemsize: int,
    backend_name: str,
    phases: dict[str, Any] | None = None,
    chunk_samples: int = 0,
    time_streamed: bool = False,
) -> _AnalyserWorkspace:
    """Estimate per-point analyser memory by location and lifetime.

    Every node is estimated against its own resolved input stream
    (:func:`_node_workspace_request`), never against the pre-transform record
    facts: a consumer of a transformed stream is billed for the channels,
    precision and sample count it really reads.

    New analysers provide their own estimator. A capability-based fallback is
    retained for lightweight test doubles, but retained reducer state must be
    declared explicitly.
    """
    resolved = phases or {}
    device_total = 0
    host_total = 0
    retained_device_total = 0
    retained_host_total = 0
    product_device_total = 0
    product_host_total = 0
    finalize_device_total = 0
    finalize_host_total = 0
    for name, analyser in analysers.items():
        request = _node_workspace_request(
            trajectory_bytes=trajectory_per_point,
            n_traj=n_traj,
            total_n_traj=total_n_traj,
            saved_samples=saved_samples,
            n_channels=n_channels,
            real_itemsize=real_itemsize,
            backend_name=backend_name,
            phase=resolved.get(name),
            chunk_samples=chunk_samples,
            time_streamed=time_streamed,
        )
        workspace = _single_analyser_workspace(
            name,
            analyser,
            request,
            trajectory_per_point=trajectory_per_point,
            n_traj=n_traj,
            backend_name=backend_name,
        )
        device_total += workspace.device_bytes
        host_total += workspace.host_bytes
        retained_device_total += workspace.retained_device_bytes
        retained_host_total += workspace.retained_host_bytes
        product_device_total += workspace.product_device_bytes
        product_host_total += workspace.product_host_bytes
        finalize_device_total += workspace.finalize_device_bytes
        finalize_host_total += workspace.finalize_host_bytes
    return _AnalyserWorkspace(
        device_bytes=device_total,
        host_bytes=host_total,
        retained_device_bytes=retained_device_total,
        retained_host_bytes=retained_host_total,
        product_device_bytes=product_device_total,
        product_host_bytes=product_host_total,
        finalize_device_bytes=finalize_device_total,
        finalize_host_bytes=finalize_host_total,
    )


def _single_analyser_workspace(
    name: str,
    analyser: Any,
    request: Any,
    *,
    trajectory_per_point: int,
    n_traj: int,
    backend_name: str,
) -> _AnalyserWorkspace:
    """Estimate one analyser's per-point memory by location and lifetime."""
    from qphase_sde.contracts.analyser import AnalyserWorkspaceEstimate

    estimator_fn = getattr(analyser, "workspace", None)
    if callable(estimator_fn):
        estimate = estimator_fn(request)
        if not isinstance(estimate, AnalyserWorkspaceEstimate):
            raise TypeError(f"analyser {name!r} returned an invalid workspace estimate")
        retained_device = max(0, int(estimate.retained_device_bytes))
        retained_host = max(0, int(estimate.retained_host_bytes))
        product_device = max(0, int(estimate.product_device_bytes))
        product_host = max(0, int(estimate.product_host_bytes))
        # An analyser that does not split its retained state keeps the legacy
        # meaning: everything retained is the persistent per-point product.
        if not product_device:
            product_device = retained_device
        if not product_host:
            product_host = retained_host
        return _AnalyserWorkspace(
            device_bytes=max(0, int(estimate.device_bytes)),
            host_bytes=max(0, int(estimate.host_bytes)),
            retained_device_bytes=retained_device,
            retained_host_bytes=retained_host,
            product_device_bytes=product_device,
            product_host_bytes=product_host,
            finalize_device_bytes=max(0, int(estimate.finalize_device_bytes)),
            finalize_host_bytes=max(0, int(estimate.finalize_host_bytes)),
        )
    estimator = getattr(analyser, "estimator", None)
    capability_fn = getattr(estimator, "capabilities", None)
    capabilities = capability_fn() if callable(capability_fn) else None
    if (
        capabilities is not None
        and not getattr(capabilities, "backend_native", True)
        and backend_name == "cupy"
    ):
        return _AnalyserWorkspace(host_bytes=2 * trajectory_per_point)
    chunk = getattr(getattr(estimator, "config", None), "fft_chunk_trajectories", None)
    if chunk is not None and 0 < int(chunk) < n_traj:
        # Chunked trajectory FFT: workspace scales with the chunk size.
        workspace = max(1, 2 * trajectory_per_point * int(chunk) // n_traj)
        return (
            _AnalyserWorkspace(device_bytes=workspace)
            if backend_name == "cupy"
            else _AnalyserWorkspace(host_bytes=workspace)
        )
    # One complex FFT, one real power array, and a conservative cuFFT margin.
    workspace = (
        trajectory_per_point * 2
        if estimator is not None
        else trajectory_per_point // 2
    )
    return (
        _AnalyserWorkspace(device_bytes=workspace)
        if backend_name == "cupy"
        else _AnalyserWorkspace(host_bytes=workspace)
    )


def analyser_workspace(
    name: str,
    analyser: Any,
    *,
    trajectory_bytes: int,
    n_traj: int,
    total_n_traj: int,
    saved_samples: int,
    n_channels: int,
    real_itemsize: int,
    backend_name: str,
    phase: Any | None = None,
    chunk_samples: int = 0,
    time_streamed: bool = False,
) -> _AnalyserWorkspace:
    """Estimate one analyser's per-point workspace for a plan report.

    The request is the same :func:`_node_workspace_request` the budget decision
    uses for this node, so the reported ``NodeExecutionPlan`` and the tile
    decision are two views of one resolved stream.
    """
    request = _node_workspace_request(
        trajectory_bytes=trajectory_bytes,
        n_traj=n_traj,
        total_n_traj=total_n_traj,
        saved_samples=saved_samples,
        n_channels=n_channels,
        real_itemsize=real_itemsize,
        backend_name=backend_name,
        phase=phase,
        chunk_samples=chunk_samples,
        time_streamed=time_streamed,
    )
    return _single_analyser_workspace(
        name,
        analyser,
        request,
        trajectory_per_point=trajectory_bytes,
        n_traj=n_traj,
        backend_name=backend_name,
    )

def _analyzer_capabilities(analyser: Any) -> Any:
    """Return a conservative capability object for old analyser instances."""
    from qphase_sde.contracts.analyser import AnalyserExecutionCapabilities

    provider = getattr(analyser, "execution_capabilities", None)
    if callable(provider):
        capabilities = provider()
        if isinstance(capabilities, AnalyserExecutionCapabilities):
            return capabilities
        raise TypeError("analyser execution_capabilities() returned an invalid value")
    return AnalyserExecutionCapabilities(
        supports_trajectory_batching=callable(
            getattr(analyser, "create_result_accumulator", None)
        )
    )

def _reserve_bytes(budget: int | None) -> int:
    if budget is None:
        return 0
    return max(_MIB, min(_MAX_RESERVE_BYTES, budget // 16))

def _tile_capacity(budget: int | None, fixed: int, per_point: int) -> int:
    """Return the number of scan points that fit one memory location."""
    if budget is None or per_point == 0:
        return (1 << 63) - 1
    return max(0, (budget - fixed) // per_point)

def _minimum_working_set_message(budget: int, required: int, backend_name: str) -> str:
    return (
        "A single scan point does not fit the available SDE working-set budget: "
        f"{required / _MIB:.1f} MiB estimated versus {budget / _MIB:.1f} MiB "
        f"for backend {backend_name!r}. Reduce n_traj/time samples, use a smaller "
        "dtype, or add trajectory-level reduction support."
    )

def _checked_product(*values: int, label: str) -> int:
    result = 1
    for value in values:
        if int(value) < 0:
            raise ValueError(f"{label} dimensions must be non-negative")
        result *= int(value)
        if result > (1 << 63) - 1:
            raise OverflowError(f"{label} size exceeds a signed 64-bit byte count")
    return result
