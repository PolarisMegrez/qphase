"""Assemble an :class:`~..plans.SDEExecutionPlan` for one SDE run.

``build_execution_plan`` combines the resolved time grid, the time phase of the
analyser graph, the memory budget and the execution policy into the three
independent dimensions of a plan — scan tile, trajectory batch and time chunk.
The scope helpers classify a compiled product graph for the scan-tile,
trajectory-batch and time phases; no decision in this module depends on a
plugin name.
"""

from __future__ import annotations

import math
from typing import Any

from qphase.backend.rng_state import rng_capabilities, rng_handle_footprint
from qphase.data import DataKind

from qphase_sde.contracts.streaming import observer_streaming_declarations

from ..contracts.quantities import SDEQuantity
from ..numerics.noise_layout import LOGICAL_GROUP_BLOCK, fused_chunk_noise_capability
from .budget import (
    INTEGRATION,
    RNG,
    STATISTICS,
    MemoryEntry,
    build_memory_budget,
    chunk_working_entries,
)
from .memory import (
    _MIB,
    _analyzer_capabilities,
    _analyzer_workspace_bytes,
    _backend_name,
    _checked_product,
    _host_memory_budget,
    _memory_budget,
    _minimum_working_set_message,
    _real_dtype,
    _reserve_bytes,
    _stream_sample_itemsize,
    _validate_analyser_sampling,
    analyser_workspace,
    resolved_node_reduction,
)
from .plans import (
    PLANNER_VERSION,
    CheckpointRequest,
    NodeExecutionPlan,
    SDEExecutionPlan,
    SDEMemoryEstimate,
    SDEMemoryPlanningError,
    _AnalyserWorkspace,
    balanced_intervals,
    require_derivable_output_grid,
    resolve_time_grid,
)
from .streaming import (
    CHUNK,
    SCAN_FINALIZE,
    TIME_REDUCTION,
    TRAJECTORY_REDUCTION,
    NodePhase,
    typed_time_scope,
)
from .streaming import resolve_checkpoint_plan as _resolve_checkpoint_plan
from .streaming import resolve_time_plan as _resolve_time_plan
from .time_grid import (
    SamplingSchedule,
    mode_union,
    recorded_modes,
    requested_modes,
)

#: Default persistence provider whose incremental-write capability the planner
#: checks before promising a streamed product.
DEFAULT_STORAGE_PROVIDER = "npz/3"

_INPUT_LIFETIME = {
    CHUNK: "chunk",
    TIME_REDUCTION: "chunk",
    TRAJECTORY_REDUCTION: "trajectory",
    SCAN_FINALIZE: "complete_products",
}
_OUTPUT_LIFETIME = {
    CHUNK: "chunk",
    TIME_REDUCTION: "trajectory",
    TRAJECTORY_REDUCTION: "parameter_point",
    SCAN_FINALIZE: "job_product",
}


def _observer_check_interval(observers: dict[str, Any] | None) -> int | None:
    """Smallest configured observer cadence, or None without observers."""
    intervals = []
    for observer in (observers or {}).values():
        interval = getattr(observer, "check_interval_steps", None)
        if interval is None:
            interval = getattr(
                getattr(observer, "config", None), "check_interval_steps", None
            )
        if interval is not None:
            intervals.append(int(interval))
    return min(intervals) if intervals else None


def _writer_capability(storage_provider: Any) -> tuple[bool, str, str]:
    """Return ``(production_ready, provider_id, reason)`` of a writer provider."""
    from qphase.data import incremental_capabilities

    try:
        capabilities = incremental_capabilities(storage_provider)
    except Exception as exc:  # noqa: BLE001 - a missing adapter is a blocker
        return False, str(storage_provider), f"capability query failed: {exc}"
    return (
        capability_available(capabilities),
        capabilities.provider_id,
        capabilities.reason,
    )


def capability_available(capabilities: Any) -> bool:
    """Whether a writer capability record may be relied on in production."""
    return bool(capabilities.incremental_write and capabilities.production_ready)


def build_execution_plan(
    *,
    config: Any,
    grid: Any | None,
    model: Any,
    backend: Any,
    integrator: Any,
    analysers: dict[str, Any],
    observers: dict[str, Any] | None = None,
    resources: Any | None,
    device_memory: tuple[int, int] | None = None,
    product_graph: Any | None = None,
    job: str | None = None,
    storage_provider: Any = DEFAULT_STORAGE_PROVIDER,
    writer_capability: Any | None = None,
    checkpoint: CheckpointRequest | None = None,
) -> SDEExecutionPlan:
    """Validate a job and choose the three execution dimensions of its plan.

    With the compiler-frozen ``product_graph``, the planner classifies the
    nodes into the scan-tile, trajectory-batch and time phases and resolves the
    ``time_streaming`` policy into a :class:`~.plans.TimePlan`. ``required``
    raises before anything is allocated when the time plan cannot be
    satisfied; ``auto`` falls back to the materialized record and records every
    blocker.

    ``checkpoint`` resolves the resume policy of the job (§10) into a
    :class:`~.plans.CheckpointPlan`. Its capability gate is decided here, so an
    explicit ``time`` level that the backend RNG or a plugin cannot honour is
    refused at planning time instead of being discovered mid-run.
    """
    time_grid = resolve_time_grid(t0=config.t0, t1=config.t1, dt=config.dt)
    steps = time_grid.total_steps
    _validate_analyser_sampling(config, analysers)

    scan_size = int(getattr(grid, "size", 1)) if grid is not None else 1
    scan_shape = tuple(getattr(grid, "shape", ())) if grid is not None else ()
    n_traj = int(config.n_traj)
    if n_traj < 1:
        raise ValueError("n_traj must be positive")

    analysis_stride = int(config.analysis_stride)
    record_modes = config.record_modes
    analysis_modes = recorded_modes(record_modes, int(model.n_modes))
    n_record_modes = len(analysis_modes)
    output = config.trajectory_output
    trajectory_stride = None if output is None else int(output.stride)
    trajectory_samples = (
        None if trajectory_stride is None else time_grid.sample_count(trajectory_stride)
    )
    if output is None:
        output_modes: tuple[int, ...] = ()
    elif output.modes is None:
        output_modes = analysis_modes
    else:
        output_modes = requested_modes(
            output.modes, int(model.n_modes), label="trajectory_output.modes"
        )
    n_output_modes = len(output_modes)
    # One integrator call returns the union of the modes analysis and the
    # published trajectory need; each consumer maps its own columns out of it.
    saved_modes = mode_union(analysis_modes, output_modes)
    n_saved_modes = len(saved_modes)
    output_derivable = bool(
        output is not None
        and trajectory_stride is not None
        and trajectory_stride % analysis_stride == 0
        and set(output_modes) <= set(analysis_modes)
    )
    separate_output_record = bool(output is not None and not output_derivable)
    saved_samples = time_grid.sample_count(analysis_stride)
    streaming_requested = str(getattr(config, "time_streaming", "auto"))
    if streaming_requested not in {"off", "auto", "required"}:
        raise ValueError(
            f"time_streaming must be 'off', 'auto' or 'required', got "
            f"{streaming_requested!r}"
        )
    schedule = SamplingSchedule(
        grid=time_grid,
        analysis_stride=analysis_stride,
        output_stride=trajectory_stride,
    )
    real_dtype, real_itemsize = _real_dtype(backend)
    complex_itemsize = real_itemsize * 2
    chunk_steps = max(
        1, int(getattr(getattr(integrator, "config", None), "chunk_steps", 1))
    )
    observer_check_interval_steps = _observer_check_interval(observers)
    effective_chunk_steps: int | None = None
    if observer_check_interval_steps is not None and chunk_steps > 1:
        # Observers only run at chunk boundaries, so the engine clamps fused
        # chunks to the check cadence; the plan reports the fusion cost.
        effective_chunk_steps = max(1, min(chunk_steps, observer_check_interval_steps))
    time_chunk_steps = effective_chunk_steps or chunk_steps

    # The logical RNG group size is numerical provenance: per-point streams
    # are derived per (scan point, absolute group index), so it is fixed by
    # configuration and never by the memory budget. Physical batches must
    # cover whole groups to keep results independent of the batch size.
    logical_rng_group = min(int(config.rng_group_size), n_traj)
    # Adaptive stepping shares one error-controlled time grid across the
    # fused array, so any resource partitioning (trajectory batches, scan
    # tiles or time chunks) would change the numerical result; the planner
    # rejects it.
    supports_adaptive = getattr(integrator, "supports_adaptive_step", None)
    adaptive_active = bool(
        getattr(config, "adaptive", False)
        and callable(supports_adaptive)
        and supports_adaptive()
    )

    require_derivable_output_grid(
        adaptive=adaptive_active,
        analysis_stride=analysis_stride,
        output_stride=trajectory_stride,
        analysis_modes=analysis_modes,
        output_modes=output_modes,
    )

    backend_name = _backend_name(backend)
    # What one live generator handle costs is the backend's own declaration:
    # a host generator is a few hundred bytes of boxed state, a device
    # generator keeps its whole cuRAND state in device memory.
    rng_footprint = rng_handle_footprint(backend)
    # Which physical noise addressing the fused chunk entry of this
    # integrator/model/backend triple reads. A provider that declared one
    # contiguous block per logical RNG group fills the same ``B*C*Z`` buffer in
    # place, so the per-group strided-fill temporary is not billed; every other
    # combination keeps it. The runtime resolves the same declaration through
    # the same function, so the plan and the run cannot disagree.
    chunk_noise_layout, _chunk_noise_scale = fused_chunk_noise_capability(
        integrator, model, backend
    )
    chunk_noise_group_block = (
        chunk_noise_layout == LOGICAL_GROUP_BLOCK and backend_name == "cupy"
    )
    analysis_enabled = bool(analysers)
    # ``trajectory_output`` is the single switch that publishes trajectories.
    should_keep = output is not None
    if not analysis_enabled and not should_keep and not observers:
        raise ValueError(
            "the SDE job produces nothing: it configures no analyser, no "
            "observer and no trajectory output. Add an analyser or set "
            "trajectory_output: {stride: <integration steps>}."
        )

    # -- time dimension ------------------------------------------------------
    observer_declarations = observer_streaming_declarations(observers)
    scope = (
        typed_time_scope(
            product_graph,
            analysers,
            analysis_stride=analysis_stride,
            sample_dt=float(config.dt) * analysis_stride,
            observers_present=bool(observers),
            observers=observers,
            job=job,
            record_modes=analysis_modes,
            record_dtype="complex64" if real_dtype == "float32" else "complex128",
            n_traj=int(config.n_traj),
            sample_t0=float(config.t0),
            planned_samples=int(saved_samples),
        )
        if product_graph is not None
        else None
    )
    if writer_capability is not None:
        writer_available = capability_available(writer_capability)
        writer_provider = str(getattr(writer_capability, "provider_id", "custom"))
        writer_reason = str(getattr(writer_capability, "reason", ""))
    else:
        writer_available, writer_provider, writer_reason = _writer_capability(
            storage_provider
        )
    time_plan = _resolve_time_plan(
        requested=streaming_requested,
        schedule=schedule,
        chunk_steps=time_chunk_steps,
        total_steps=steps,
        scope=scope,
        analysers_present=analysis_enabled,
        adaptive=adaptive_active,
        trajectory_output_published=should_keep,
        writer_available=writer_available,
        writer_provider=writer_provider,
        writer_reason=writer_reason,
        observer_declarations=observer_declarations,
        job=job,
    )
    streamed = time_plan.streaming
    checkpoint_plan = _resolve_checkpoint_plan(
        request=CheckpointRequest() if checkpoint is None else checkpoint,
        time_plan=time_plan,
        chunk_steps=time_chunk_steps,
        total_steps=steps,
        rng_capabilities=rng_capabilities(backend),
        scope=scope,
        observer_declarations=observer_declarations,
        job=job,
    )
    # Every analyser node is sized from its own resolved input stream: the
    # channel count, sample precision and effective sample count the phase
    # carries are what the node really consumes. The budget decision and the
    # reported node plans read this one mapping.
    node_phases: dict[str, NodePhase] = (
        {phase.analyser: phase for phase in scope.phases} if scope is not None else {}
    )
    # The per-trajectory record buffer holds one chunk when the run is
    # time-streamed and the whole record on the materialized reference path.
    record_samples = time_plan.record_samples
    # The largest sample count one delivery hands a node: the planned chunk
    # capacity on a streamed plan, and the whole stream (``0``, i.e. "same as
    # the complete length") on the materialized reference path, which delivers
    # the record in one call. Every node is billed for block-local temporaries
    # by this capacity and only for a real whole-stream product by its
    # complete effective sample count.
    delivery_samples = int(time_plan.max_chunk_samples) if streamed else 0

    trajectory_per_point = _checked_product(
        n_traj,
        record_samples,
        n_record_modes,
        complex_itemsize,
        label="trajectory",
    )
    state_per_point = _checked_product(
        n_traj,
        int(model.n_modes),
        complex_itemsize,
        3,
        label="state workspace",
    )
    noise_per_point = _checked_product(
        n_traj,
        int(model.noise_dim),
        chunk_steps,
        real_itemsize,
        label="noise workspace",
    )
    materialized_per_point = _checked_product(
        n_traj,
        saved_samples,
        n_record_modes,
        complex_itemsize,
        label="materialized trajectory",
    )
    if (
        not streamed
        and trajectory_stride is not None
        and trajectory_samples is not None
        and separate_output_record
    ):
        # The published trajectory either samples a grid the analysis record
        # cannot be resampled onto or names modes outside the analysis
        # selection, so one integrator call fills a second record of its own
        # with its own column count. Both records are alive at once.
        materialized_per_point += _checked_product(
            n_traj,
            int(trajectory_samples),
            n_output_modes,
            complex_itemsize,
            label="published trajectory record",
        )
    trajectory_analysers = _trajectory_analysers(analysers)
    batch_local: frozenset[str] = frozenset()
    batch_frontier: frozenset[str] = frozenset()
    if product_graph is not None:
        batch_local, batch_frontier = typed_batch_scope(
            product_graph, analysers, validate=False
        )
    if product_graph is not None:
        if streamed:
            # A time-streaming node declares the bounded state of its chunk
            # consumer (working entries below); its analyser estimate still
            # covers what outlives the chunks - the per-trajectory payload a
            # reducer retains across batches and the finalize/jackknife
            # workspace. Excluding it would drop that retained host memory from
            # both the decision and the report.
            workspace_analysers = dict(analysers)
        elif batch_local:
            workspace_analysers = {
                node_id.removeprefix("analyser."): analysers[
                    node_id.removeprefix("analyser.")
                ]
                for node_id in batch_local
                if node_id.removeprefix("analyser.") in analysers
            }
        else:
            workspace_analysers = trajectory_analysers
    else:
        workspace_analysers = trajectory_analysers
    budget_kind, budget, available, total, fraction = _memory_budget(
        backend_name,
        resources,
        device_memory=device_memory,
    )
    host_budget, host_available, host_total = _host_memory_budget(resources)
    reserve = _reserve_bytes(budget)
    host_reserve = _reserve_bytes(host_budget)
    device_budget = budget if backend_name == "cupy" else None
    device_reserve = reserve if backend_name == "cupy" else 0

    if product_graph is not None:
        incremental = bool(batch_local and batch_frontier)
    else:
        incremental = bool(trajectory_analysers) and all(
            (
                (
                    callable(getattr(analyser, "reducer", None))
                    and analyser.reducer() is not None
                )
                or callable(getattr(analyser, "create_result_accumulator", None))
            )
            and _analyzer_capabilities(analyser).supports_trajectory_batching
            for analyser in trajectory_analysers.values()
        )
    batching_mode = str(getattr(config, "trajectory_batching", "auto"))
    requested_batch = getattr(config, "trajectory_batch_size", None)
    trajectory_batch = n_traj
    workspace_cache: dict[int, _AnalyserWorkspace] = {}
    working_cache: dict[int, tuple[MemoryEntry, ...]] = {}

    def column_map_peak() -> tuple[int, int]:
        """Columns and sample itemsize of the widest non-identity column map."""
        if not streamed:
            return 0, 0
        best_channels = 0
        best_itemsize = 0
        for phase in node_phases.values():
            if phase.phase not in {CHUNK, TIME_REDUCTION}:
                continue
            incoming = tuple(phase.input_modes)
            selected = (
                tuple(phase.selected_modes) if phase.selected_modes else incoming
            )
            if selected == incoming:
                continue
            channels = max(1, len(selected))
            itemsize = _stream_sample_itemsize(
                phase.input_dtype, complex_itemsize, real_itemsize
            )
            if channels * itemsize > best_channels * best_itemsize:
                best_channels, best_itemsize = channels, itemsize
        return best_channels, best_itemsize

    def working_entries(batch_size: int) -> tuple[MemoryEntry, ...]:
        """Simultaneously live working objects of one point at a batch size."""
        cached = working_cache.get(batch_size)
        if cached is not None:
            return cached
        column_channels, column_itemsize = column_map_peak()
        entries = chunk_working_entries(
            backend_name=backend_name,
            batch_size=batch_size,
            time_chunk_steps=(time_chunk_steps if streamed else chunk_steps),
            record_samples=record_samples,
            n_record_modes=n_record_modes,
            n_model_modes=int(model.n_modes),
            n_saved_modes=n_saved_modes,
            n_output_modes=n_output_modes,
            saved_call_samples=(
                int(time_plan.max_chunk_samples)
                + (
                    0
                    if output_derivable
                    else int(time_plan.max_chunk_output_samples or 0)
                )
                if separate_output_record
                else 0
            ),
            published_samples=(
                int(trajectory_samples)
                if (
                    not streamed
                    and trajectory_stride is not None
                    and trajectory_samples is not None
                    and separate_output_record
                )
                else 0
            ),
            noise_dim=int(model.noise_dim),
            complex_itemsize=complex_itemsize,
            real_itemsize=real_itemsize,
            group_size=logical_rng_group,
            streamed=streamed,
            history_tail_bytes=(
                batch_size * scope.history_tail_channels_per_point * complex_itemsize
                if streamed and scope is not None
                else 0
            ),
            history_lookahead_bytes=(
                batch_size
                * max(
                    0,
                    scope.history_channel_rows_per_point
                    - scope.history_tail_channels_per_point,
                )
                * complex_itemsize
                if streamed and scope is not None
                else 0
            ),
            chunk_real_channels=(
                0 if scope is None or not streamed else scope.chunk_real_channels
            ),
            statistics_channels=(
                0 if scope is None or not streamed else scope.statistics_channels
            ),
            statistical_blocks=(
                1 if scope is None or not streamed else scope.statistical_blocks
            ),
            column_map_channels=column_channels,
            column_map_itemsize=column_itemsize,
            retains_covariance=bool(
                scope is not None and streamed and scope.retains_covariance
            ),
            state_bytes_per_trajectory=(
                0 if scope is None or not streamed else scope.state_bytes_per_trajectory
            ),
            state_bytes_per_point=(
                0 if scope is None or not streamed else scope.state_bytes_per_point
            ),
            host_state_bytes_per_trajectory=(
                0
                if scope is None or not streamed
                else scope.host_state_bytes_per_trajectory
            ),
            host_state_bytes_per_point=(
                0
                if scope is None or not streamed
                else scope.host_state_bytes_per_point
            ),
            rng_handle_host_bytes=rng_footprint.host_bytes,
            rng_handle_device_bytes=rng_footprint.device_bytes,
            rng_handle_note=rng_footprint.note,
            rng_group_block_layout=chunk_noise_group_block,
        )
        working_cache[batch_size] = entries
        return entries

    def working_parts(
        batch_size: int,
    ) -> tuple[int, int, int, int]:
        """Split working bytes into per-point and once-per-tile parts."""
        entries = working_entries(batch_size)
        return (
            sum(entry.device_bytes for entry in entries if entry.per_point),
            sum(entry.host_bytes for entry in entries if entry.per_point),
            sum(entry.device_bytes for entry in entries if not entry.per_point),
            sum(entry.host_bytes for entry in entries if not entry.per_point),
        )

    def working_for(batch_size: int) -> tuple[int, int]:
        """Return the ``(device, host)`` working bytes of one scan point."""
        point_device, point_host, fixed_device, fixed_host = working_parts(
            batch_size
        )
        return point_device + fixed_device, point_host + fixed_host

    def workspace_for(batch_size: int) -> _AnalyserWorkspace:
        cached = workspace_cache.get(batch_size)
        if cached is not None:
            return cached
        estimate = _analyzer_workspace_bytes(
            max(1, trajectory_per_point * batch_size // n_traj),
            workspace_analysers,
            n_traj=batch_size,
            total_n_traj=n_traj,
            saved_samples=record_samples,
            n_channels=n_record_modes,
            real_itemsize=real_itemsize,
            backend_name=backend_name,
            phases=node_phases,
            chunk_samples=delivery_samples,
            time_streamed=streamed,
        )
        workspace_cache[batch_size] = estimate
        return estimate

    def one_point_peaks(batch_size: int) -> tuple[int, int]:
        """Device and host bytes one scan point at this batch size needs.

        Kept next to the candidate table: a candidate whose *single* point
        already exceeds a budget can never be tiled into a fit.
        """
        estimate = workspace_for(batch_size)
        device_analyser = estimate.device_bytes + estimate.retained_device_bytes
        host_analyser = estimate.host_bytes + estimate.retained_host_bytes
        work_device, work_host = working_for(batch_size)
        return (
            device_reserve + device_analyser + work_device,
            host_reserve + host_analyser + work_host,
        )

    if adaptive_active and batching_mode == "required":
        raise ValueError(
            "adaptive stepping is incompatible with "
            "trajectory_batching='required': the error-controlled time grid "
            "is shared across the fused ensemble, so trajectories cannot be "
            "split into physical batches"
        )
    explicit_trajectory_batch = (
        None if requested_batch is None else min(n_traj, int(requested_batch))
    )
    if batching_mode == "off":
        # ``off`` fixes the physical batch to the whole ensemble: it is the
        # single candidate and an explicit trajectory_batch_size never splits
        # it, so the request is dropped before any candidate is built.
        explicit_trajectory_batch = None
    if requested_batch is not None:
        requested = int(requested_batch)
        if adaptive_active and batching_mode != "off" and requested < n_traj:
            raise ValueError(
                "adaptive stepping is incompatible with trajectory_batch_size "
                f"{requested} < n_traj {n_traj}: the error-controlled time "
                "grid is shared across the fused ensemble, so trajectories "
                "cannot be split into physical batches"
            )
        if (
            batching_mode != "off"
            and requested < n_traj
            and (requested < logical_rng_group or requested % logical_rng_group)
        ):
            raise ValueError(
                f"trajectory_batch_size {requested} is not a whole multiple of "
                f"the logical RNG group size {logical_rng_group}: per-point "
                "random streams are derived per logical group, so physical "
                "batches must cover whole groups. Set trajectory_batch_size to "
                f"a multiple of {logical_rng_group} or set a smaller "
                "rng_group_size."
            )
    if batching_mode == "required":
        # Forced batching never keeps the whole ensemble in one physical batch.
        # A requested size below ``n_traj`` is honoured; a request that would
        # leave the ensemble unsplit falls back to the smallest legal split: one
        # full logical RNG group plus any tail. An ensemble covered by a single
        # group cannot be force-batched at all.
        candidate = (
            n_traj if explicit_trajectory_batch is None else explicit_trajectory_batch
        )
        if candidate == n_traj and n_traj > 1:
            if logical_rng_group >= n_traj:
                raise SDEMemoryPlanningError(
                    f"trajectory_batching='required' cannot split an ensemble of "
                    f"{n_traj} trajectories into whole logical RNG groups of "
                    f"{logical_rng_group}; set a smaller rng_group_size."
                )
            candidate = logical_rng_group
        required_batch = candidate
    elif batching_mode == "off":
        required_batch = n_traj
    elif explicit_trajectory_batch is not None:
        required_batch = explicit_trajectory_batch
    else:
        required_batch = n_traj
    # Every candidate batch size of this job has to be a legal physical split
    # before its geometry is computed: whole logical RNG groups, a typed reducer
    # for every trajectory consumer when it batches, and no adaptive grid.
    candidate_pool = sorted({n_traj, required_batch}, reverse=True)
    automatic_search = (
        batching_mode == "auto"
        and explicit_trajectory_batch is None
        and incremental
        and not should_keep
        and not adaptive_active
        and (budget is not None or host_budget is not None)
    )
    if automatic_search:
        candidate_pool = sorted(
            {
                n_traj,
                *range(
                    ((n_traj - 1) // logical_rng_group) * logical_rng_group,
                    logical_rng_group - 1,
                    -logical_rng_group,
                ),
            },
            reverse=True,
        )
    legal_candidates: list[int] = []
    for candidate in candidate_pool:
        # In automatic search an illegal split is simply not a candidate: the
        # search only adopts a batch the budget actually admits, so an illegal
        # entry must not reject the legal ones (the whole ensemble in
        # particular). A configured single candidate keeps its exact error.
        if candidate < n_traj and product_graph is not None:
            try:
                typed_batch_scope(product_graph, analysers, validate=True)
            except SDEMemoryPlanningError:
                if not automatic_search:
                    raise
                continue
        if candidate < n_traj and (not incremental or should_keep):
            if automatic_search:
                continue
            raise SDEMemoryPlanningError(
                "trajectory batching requires trajectory_output: null and every "
                "analyser that directly consumes trajectories to provide a typed "
                "reducer"
            )
        batching_probe = candidate // logical_rng_group * logical_rng_group
        if candidate < n_traj and batching_probe != candidate:
            if automatic_search:
                continue
            raise SDEMemoryPlanningError(
                "trajectory batching cannot fit one logical RNG group: the "
                f"resolved batch size {candidate} is below or not a multiple of "
                f"the group size {logical_rng_group}. Raise the memory budget "
                "or set a smaller rng_group_size."
            )
        if candidate < logical_rng_group:
            if automatic_search:
                continue
            raise SDEMemoryPlanningError(
                "trajectory batching cannot fit one logical RNG group: the "
                f"minimum candidate is {logical_rng_group} trajectories. Raise "
                "the memory budget or set a smaller rng_group_size."
            )
        legal_candidates.append(candidate)
    candidate_pool = legal_candidates
    if adaptive_active and min(candidate_pool) < n_traj:
        raise SDEMemoryPlanningError(
            "adaptive stepping shares one error-controlled time grid across "
            "the whole ensemble, so trajectory batching would change the "
            "numerical result; raise the memory budget or disable adaptive "
            "stepping"
        )

    def layout_for(batch: int) -> dict[str, Any]:
        """Return the budget geometry of one physical trajectory batch size.

        The scan is split into ``T = ceil(S / P)`` contiguous ranges whose
        lengths differ by at most one (:func:`balanced_intervals`), with ``P``
        the largest number of points one tile of this batch size may hold under
        both budgets; every stage is then checked at the *largest* range's real
        length. Nothing raises here: an infeasible candidate keeps its blocker
        so the candidate table can report why it was dropped, and the located
        error is raised only when no candidate fits.
        """
        batch_count = math.ceil(n_traj / batch)
        workspace = workspace_for(batch)
        product_device_per_point = workspace.product_device_bytes
        product_host_per_point = workspace.product_host_bytes
        finalize_device_per_point = workspace.finalize_device_bytes
        finalize_host_per_point = workspace.finalize_host_bytes
        (
            working_device_per_point,
            working_host_per_point,
            working_device_fixed,
            working_host_fixed,
        ) = working_parts(batch)
        # The analyser workspace of one tile point is transient; the persistent
        # product it leaves behind is accounted per scan point separately.
        analyzer_device_per_point = workspace.device_bytes
        analyzer_host_per_point = workspace.host_bytes
        entries_now = working_entries(batch)

        def source_parts(sources: set[str]) -> tuple[int, int, int, int]:
            selected = [entry for entry in entries_now if entry.source in sources]
            return (
                sum(e.device_bytes for e in selected if e.per_point),
                sum(e.host_bytes for e in selected if e.per_point),
                sum(e.device_bytes for e in selected if not e.per_point),
                sum(e.host_bytes for e in selected if not e.per_point),
            )

        (
            advance_working_device,
            advance_working_host,
            advance_working_fixed_device,
            advance_working_fixed_host,
        ) = source_parts({INTEGRATION, RNG})
        (
            stats_working_device,
            stats_working_host,
            stats_working_fixed_device,
            stats_working_fixed_host,
        ) = source_parts({STATISTICS})
        retained_host_trajectory = (
            materialized_per_point * scan_size
            if backend_name == "cupy" and should_keep and not streamed
            else 0
        )
        can_tile = batch_count > 1 or (analysis_enabled and not should_keep)
        scan_products_device = product_device_per_point * scan_size
        scan_products_host = product_host_per_point * scan_size

        def stage_peaks(
            tile: int,
            deferred_device: int,
            deferred_host: int,
        ) -> dict[str, tuple[int, int]]:
            """Device/host bytes of every budget stage at one tile size.

            The stages mirror :func:`build_memory_budget` exactly: the
            persistent per-point products of *every* scan point are alive next
            to the current tile, the final merge holds the tile inputs and the
            concatenated output, and the finalize/jackknife workspace is one
            batch/point — never multiplied by the whole scan.
            """
            common_device = device_reserve + deferred_device
            common_host = host_reserve + deferred_host + retained_host_trajectory
            return {
                "advance": (
                    device_reserve
                    + advance_working_device * tile
                    + advance_working_fixed_device
                    + scan_products_device,
                    host_reserve
                    + advance_working_host * tile
                    + advance_working_fixed_host
                    + scan_products_host,
                ),
                "chunk_analysis": (
                    common_device
                    + (working_device_per_point + analyzer_device_per_point) * tile
                    + working_device_fixed
                    + scan_products_device,
                    common_host
                    + (working_host_per_point + analyzer_host_per_point) * tile
                    + working_host_fixed
                    + scan_products_host,
                ),
                "batch_finalize": (
                    common_device
                    + (stats_working_device + analyzer_device_per_point) * tile
                    + stats_working_fixed_device
                    + scan_products_device
                    + finalize_device_per_point,
                    common_host
                    + (stats_working_host + analyzer_host_per_point) * tile
                    + stats_working_fixed_host
                    + scan_products_host
                    + finalize_host_per_point,
                ),
                "scan_finalize": (
                    common_device
                    + 2 * scan_products_device
                    + finalize_device_per_point,
                    common_host + 2 * scan_products_host + finalize_host_per_point,
                ),
            }

        stage_coefficients = {
            "advance": (advance_working_device, advance_working_host),
            "chunk_analysis": (
                working_device_per_point + analyzer_device_per_point,
                working_host_per_point + analyzer_host_per_point,
            ),
            "batch_finalize": (
                stats_working_device + analyzer_device_per_point,
                stats_working_host + analyzer_host_per_point,
            ),
            "scan_finalize": (0, 0),
        }

        def stage_capacity(
            budget: int | None,
            location: int,
            deferred_device: int,
            deferred_host: int,
        ) -> int:
            """Largest tile size at which every stage fits one budget."""
            if budget is None:
                return (1 << 63) - 1
            fixed = stage_peaks(0, deferred_device, deferred_host)
            limit = scan_size
            for name, (device_fixed, host_fixed) in fixed.items():
                base = device_fixed if location == 0 else host_fixed
                coefficient = stage_coefficients[name][location]
                if base > budget:
                    return 0
                if coefficient > 0:
                    limit = min(limit, (budget - base) // coefficient)
            return max(0, limit)

        def capacity_now(deferred_device: int, deferred_host: int) -> int:
            return min(
                scan_size,
                stage_capacity(device_budget, 0, deferred_device, deferred_host),
                stage_capacity(host_budget, 1, deferred_device, deferred_host),
            )

        def raise_no_fit(deferred_device: int, deferred_host: int) -> None:
            """Raise the located error of the budget that blocks one tile point."""
            fixed = stage_peaks(0, deferred_device, deferred_host)
            for location, budget, label in (
                (0, device_budget, backend_name),
                (1, host_budget, "host"),
            ):
                if budget is None:
                    continue
                for name, (device_fixed, host_fixed) in fixed.items():
                    base = device_fixed if location == 0 else host_fixed
                    coefficient = stage_coefficients[name][location]
                    required = base + coefficient
                    if base > budget or required > budget:
                        if name == "scan_finalize" and scan_products_host:
                            raise SDEMemoryPlanningError(
                                "The SDE scan products do not fit the available SDE "
                                f"working-set budget: "
                                f"{2 * scan_products_host / _MIB:.1f} "
                                f"MiB of retained/merged products for {scan_size} "
                                f"scan points are alive at the final merge versus the "
                                f"{budget / _MIB:.1f} MiB {label} budget. Persistent "
                                "tile products grow with the number of scan points "
                                "independently of the tile size. Reduce the scan "
                                "size, use a smaller ensemble or raise the resource "
                                "limit."
                            )
                        raise SDEMemoryPlanningError(
                            _minimum_working_set_message(budget, required, label)
                        )
            assert host_budget is not None
            raise SDEMemoryPlanningError(
                _minimum_working_set_message(
                    host_budget,
                    fixed["chunk_analysis"][1]
                    + stage_coefficients["chunk_analysis"][1],
                    "host",
                )
            )

        capacity = capacity_now(0, 0)
        deferred_analysers: tuple[str, ...] = ()
        deferred_device_bytes = 0
        deferred_host_bytes = 0
        can_tile_now = can_tile
        if can_tile and capacity >= 1:
            # Balanced split: the largest tile carries ceil(S / T) points for
            # T = ceil(S / capacity) contiguous ranges; the ranges differ by at
            # most one point and the extra point goes last (31 points in 3
            # tiles is 10 + 10 + 11).
            tile_count = math.ceil(scan_size / capacity)
            lengths = tuple(
                stop - start
                for start, stop in balanced_intervals(scan_size, tile_count)
            )
            tile_size = max(lengths)
            if adaptive_active and tile_count > 1:
                raise SDEMemoryPlanningError(
                    "adaptive stepping shares one error-controlled time grid "
                    "across the fused scan, so scan tiling would change the "
                    "numerical result; raise the memory budget, reduce the scan "
                    "size, or disable adaptive stepping"
                )
            if tile_size < scan_size and product_graph is not None:
                tile_scope, final_scope = typed_scan_scope(product_graph, analysers)
                trajectory_consumers = {
                    binding.consumer
                    for binding in product_graph.external_inputs
                    if binding.product == "trajectories"
                }
                blocked = sorted(trajectory_consumers & final_scope)
                if blocked:
                    raise SDEMemoryPlanningError(
                        "scan tiling is required by the resource budget, but "
                        "analysers "
                        f"{[node.removeprefix('analyser.') for node in blocked]!r} "
                        "consume trajectories without scan-tile support; "
                        "trajectories cannot be merged across scan tiles. Reduce "
                        "the scan size, raise the memory budget, or use analysers "
                        "that support scan tiling."
                    )
                published = product_graph.terminal_outputs()
                for node in product_graph.nodes:
                    published[node.node_id].update(node.publish_outputs)
                table_products = sorted(
                    output.name
                    for node in product_graph.nodes
                    for output in node.outputs
                    if output.table is not None
                    and output.name in published[node.node_id]
                )
                if table_products:
                    raise SDEMemoryPlanningError(
                        "scan tiling is required by the resource budget, but "
                        f"products {table_products!r} are ragged/table terminals; "
                        "ragged/table products require a domain-specific reducer "
                        "(future work) and cannot be merged across scan tiles. "
                        "Reduce the scan size or raise the memory budget so the "
                        "scan fits one tile."
                    )
                if final_scope:
                    deferred_analysers = tuple(
                        sorted(node.removeprefix("analyser.") for node in final_scope)
                    )
                    # Deferred execution retains the merged tile-scope products
                    # at full scan size until the final phase, whose analysers
                    # then run once on full-scan inputs. Merged product sizes
                    # are approximated by the accumulator-sized per-point
                    # products of the tile-scope trajectory analysers; each
                    # downstream tile-scope product is assumed no larger than
                    # those (it derives from them). The final-phase workspace
                    # is estimated against the merged input.
                    downstream_count = sum(
                        1
                        for node in tile_scope
                        if node.removeprefix("analyser.") not in trajectory_analysers
                    )
                    per_point_product_bytes = (
                        workspace.retained_device_bytes
                        + workspace.retained_host_bytes
                    ) * (1 + downstream_count)
                    merged_bytes = scan_size * per_point_product_bytes
                    final_workspace = _analyzer_workspace_bytes(
                        max(1, merged_bytes),
                        {name: analysers[name] for name in deferred_analysers},
                        n_traj=n_traj,
                        total_n_traj=n_traj,
                        saved_samples=record_samples,
                        n_channels=n_record_modes,
                        real_itemsize=real_itemsize,
                        backend_name=backend_name,
                        phases=node_phases,
                        chunk_samples=delivery_samples,
                        time_streamed=streamed,
                    )
                    deferred_device_bytes = final_workspace.device_bytes
                    deferred_host_bytes = merged_bytes + final_workspace.host_bytes
            if deferred_device_bytes or deferred_host_bytes:
                adjusted_capacity = capacity_now(
                    deferred_device_bytes, deferred_host_bytes
                )
                if adjusted_capacity < 1:
                    tile_count = 1
                    tile_size = 1
                elif adjusted_capacity < tile_size:
                    # The deferred post-merge work is charged against the same
                    # budget: re-split the scan with the reduced capacity.
                    tile_count = math.ceil(scan_size / adjusted_capacity)
                    lengths = tuple(
                        stop - start
                        for start, stop in balanced_intervals(scan_size, tile_count)
                    )
                    tile_size = max(lengths)
        elif not can_tile:
            # One tile of the whole scan: no split, and a scan that cannot be
            # tiled is a job whose record must fit the budget whole.
            tile_count = 1
            tile_size = scan_size
        else:
            # Not even one scan point fits: the candidate is infeasible and the
            # error of its budget is raised by ``raise_blocked``.
            tile_count = scan_size
            tile_size = 1
        peaks = stage_peaks(tile_size, deferred_device_bytes, deferred_host_bytes)
        raw_device_peak = max(device for device, _ in peaks.values())
        raw_host_peak = max(host for _, host in peaks.values())
        device_peak = raw_device_peak if backend_name == "cupy" else 0
        host_peak = raw_host_peak
        materialized_overflow = False
        if capacity < 1:
            blocker: str | None = "not even one scan point fits the budget"
        elif device_budget is not None and device_peak > device_budget:
            blocker = "device peak over budget"
            materialized_overflow = not can_tile
        elif host_budget is not None and host_peak > host_budget:
            blocker = "host peak over budget"
            materialized_overflow = not can_tile
        else:
            blocker = None

        def raise_blocked() -> None:
            """Raise the located error this candidate is blocked by."""
            if capacity < 1:
                raise_no_fit(0, 0)
            if not can_tile_now:
                peaks_all = stage_peaks(scan_size, 0, 0)
                required_device = max(device for device, _ in peaks_all.values())
                required_host = max(host for _, host in peaks_all.values())
                device_exceeded = (
                    device_budget is not None and required_device > device_budget
                )
                host_exceeded = host_budget is not None and required_host > host_budget
                if device_exceeded or host_exceeded:
                    required = required_device if device_exceeded else required_host
                    limiting_budget = (
                        device_budget if device_exceeded else host_budget
                    )
                    limiting_kind = budget_kind if device_exceeded else "host"
                    assert limiting_budget is not None
                    raise SDEMemoryPlanningError(
                        "The SDE result requires materializing the complete scan "
                        f"trajectory ({required / _MIB:.1f} MiB estimated) but the "
                        f"{limiting_kind} budget is "
                        f"{limiting_budget / _MIB:.1f} MiB. Configure an "
                        "analyser with trajectory_output: null so qphase_sde can "
                        "process scan tiles, reduce the trajectory size, or "
                        "increase the resource limit."
                    )
            if device_budget is not None and device_peak > device_budget:
                raise SDEMemoryPlanningError(
                    _minimum_working_set_message(
                        device_budget, device_peak, backend_name
                    )
                )
            if host_budget is not None and host_peak > host_budget:
                if deferred_analysers:
                    raise SDEMemoryPlanningError(
                        "scan tiling defers analysers "
                        f"{list(deferred_analysers)!r} to post-merge execution: the "
                        "merged tile products plus final-phase workspace need an "
                        f"estimated {deferred_host_bytes / _MIB:.1f} MiB of host "
                        f"memory at full scan size, pushing the host estimate to "
                        f"{host_peak / _MIB:.1f} MiB over the "
                        f"{host_budget / _MIB:.1f} MiB host budget. Reduce the scan "
                        "size, raise the memory budget, or use analysers that "
                        "support scan tiling."
                    )
                raise SDEMemoryPlanningError(
                    "The SDE analyser/retained trajectory requires "
                    f"{host_peak / _MIB:.1f} MiB of host memory but the host budget "
                    f"is {host_budget / _MIB:.1f} MiB. Reduce the saved trajectory, "
                    "set trajectory_output: null, or use analysers that support "
                    "trajectory batching."
                )
            raise_no_fit(deferred_device_bytes, deferred_host_bytes)

        return {
            "batch": int(batch),
            "batch_count": int(batch_count),
            "workspace": workspace,
            "can_tile": bool(can_tile),
            "capacity": int(capacity),
            "tile_count": int(tile_count),
            "tile_size": int(tile_size),
            "deferred_analysers": deferred_analysers,
            "deferred_device_bytes": int(deferred_device_bytes),
            "deferred_host_bytes": int(deferred_host_bytes),
            "peaks": peaks,
            "device_peak": int(device_peak),
            "host_peak": int(host_peak),
            "feasible": blocker is None,
            "blocker": blocker,
            "materialized_overflow": bool(materialized_overflow),
            "raise_blocked": raise_blocked,
            "working_device_per_point": working_device_per_point,
            "working_host_per_point": working_host_per_point,
            "working_device_fixed": working_device_fixed,
            "working_host_fixed": working_host_fixed,
            "analyzer_device_per_point": analyzer_device_per_point,
            "analyzer_host_per_point": analyzer_host_per_point,
            "product_device_per_point": product_device_per_point,
            "product_host_per_point": product_host_per_point,
            "finalize_device_per_point": finalize_device_per_point,
            "finalize_host_per_point": finalize_host_per_point,
            "retained_host_trajectory": int(retained_host_trajectory),
        }

    # -- joint selection of the physical batch and the scan split (§6.2) -----
    if batching_mode == "off":
        candidate_batches = [n_traj]
        selection = "trajectory_batching off"
    elif explicit_trajectory_batch is not None:
        candidate_batches = [required_batch]
        selection = "explicit trajectory_batch_size"
    elif batching_mode == "required":
        candidate_batches = [required_batch]
        selection = "trajectory_batching required: one logical RNG group"
    elif automatic_search:
        # Every legal whole-group batch size up to the per-point ensemble,
        # largest first; the scan split of each is derived from its own tile
        # capacity. Candidates the graph or reducers cannot batch are not in
        # ``candidate_pool`` and are never tried.
        candidate_batches = list(candidate_pool)
        selection = (
            "largest parallel trajectory count under both budgets, then "
            "fewest work units, then fewest tiles, then the largest batch"
        )
    elif adaptive_active:
        candidate_batches = [n_traj]
        selection = "adaptive stepping: the whole ensemble is the only candidate"
    else:
        candidate_batches = [n_traj]
        selection = "no trajectory batching candidate applies"
    layouts = [layout_for(candidate) for candidate in candidate_batches]
    feasible_layouts = [layout for layout in layouts if layout["feasible"]]
    if not feasible_layouts:
        if len(layouts) > 1:
            # The automatic search over whole-group batch sizes found nothing:
            # the smallest legal split already exceeds a budget, so the job
            # cannot be batched at all.
            raise SDEMemoryPlanningError(
                "trajectory batching cannot fit one logical RNG group: the "
                f"minimum candidate is {logical_rng_group} trajectories. Raise "
                "the memory budget or set a smaller rng_group_size."
            )
        # A single configured candidate: report the budget that blocks it.
        try:
            layouts[0]["raise_blocked"]()
        except SDEMemoryPlanningError as error:
            if adaptive_active:
                raise SDEMemoryPlanningError(
                    f"{error} Adaptive stepping shares one error-controlled "
                    "time grid across the fused ensemble, so trajectory "
                    "batching cannot be used to fit this budget: raise the "
                    "memory budget, reduce the scan size, or disable adaptive "
                    "stepping."
                ) from error
            raise
        raise SDEMemoryPlanningError(  # pragma: no cover - raise_blocked raises
            "no trajectory batch and scan split of this job fits the budget"
        )
    if len(feasible_layouts) == 1:
        layout = feasible_layouts[0]
    else:
        layout = min(
            feasible_layouts,
            key=lambda item: (
                -item["batch"] * item["tile_size"],
                item["tile_count"] * item["batch_count"],
                item["tile_count"],
                -item["batch"],
            ),
        )
    trajectory_batch = int(layout["batch"])
    trajectory_batch_count = int(layout["batch_count"])
    tile_size = int(layout["tile_size"])
    tile_count = int(layout["tile_count"])
    deferred_analysers = layout["deferred_analysers"]
    deferred_device_bytes = int(layout["deferred_device_bytes"])
    deferred_host_bytes = int(layout["deferred_host_bytes"])
    device_peak = int(layout["device_peak"])
    host_peak = int(layout["host_peak"])
    peak = device_peak if backend_name == "cupy" else host_peak
    product_device_per_point = int(layout["product_device_per_point"])
    product_host_per_point = int(layout["product_host_per_point"])
    finalize_device_per_point = int(layout["finalize_device_per_point"])
    finalize_host_per_point = int(layout["finalize_host_per_point"])
    analyzer_device_per_point = int(layout["analyzer_device_per_point"])
    analyzer_host_per_point = int(layout["analyzer_host_per_point"])
    retained_host_trajectory = int(layout["retained_host_trajectory"])
    # The candidate table of §6.2: every batch size considered, with the scan
    # split the budgets allow for it, the parallel trajectory count, the work
    # units (one commit and one fused pass per unit) and the worst case an
    # interruption would redo. It is what makes the choice explainable without
    # re-running the planner, and it records the alternatives a smaller batch
    # would offer.
    candidate_table: tuple[dict[str, Any], ...] = tuple(
        {
            "batch": int(item["batch"]),
            "batch_count": int(item["batch_count"]),
            "tile_capacity": int(item["capacity"]),
            "tile_count": int(item["tile_count"]),
            "max_tile_points": int(item["tile_size"]),
            "parallel_trajectories": int(item["batch"] * item["tile_size"]),
            "work_units": int(item["tile_count"] * item["batch_count"]),
            "worst_replay_trajectory_steps": int(
                item["batch"] * item["tile_size"] * steps
            ),
            "device_peak_bytes": int(item["device_peak"]),
            "host_peak_bytes": int(item["host_peak"]),
            "feasible": bool(item["feasible"]),
            "blocker": item["blocker"],
            "selected": bool(
                item["batch"] == trajectory_batch
                and item["tile_count"] == tile_count
                and item["tile_size"] == tile_size
            ),
        }
        for item in layouts
    )
    analysis_scope = (
        "per_tile"
        if analysis_enabled
        and not should_keep
        and (tile_count > 1 or trajectory_batch_count > 1)
        else "full_scan"
    )
    budget_report = build_memory_budget(
        backend_name=backend_name,
        working_entries=working_entries(trajectory_batch),
        tile_size=tile_size,
        analyser_device_bytes=analyzer_device_per_point * tile_size,
        analyser_host_bytes=analyzer_host_per_point * tile_size,
        deferred_device_bytes=deferred_device_bytes,
        deferred_host_bytes=deferred_host_bytes,
        retained_host_trajectory_bytes=retained_host_trajectory,
        retained_product_device_bytes=product_device_per_point * scan_size,
        retained_product_host_bytes=product_host_per_point * scan_size,
        merge_output_device_bytes=product_device_per_point * scan_size,
        merge_output_host_bytes=product_host_per_point * scan_size,
        finalize_device_bytes=finalize_device_per_point,
        finalize_host_bytes=finalize_host_per_point,
        device_reserve_bytes=device_reserve,
        host_reserve_bytes=host_reserve,
        device_budget_bytes=device_budget,
        host_budget_bytes=host_budget,
        materialized_record_bytes=materialized_per_point,
        materialized_scan_bytes=materialized_per_point * scan_size,
    )
    memory = SDEMemoryEstimate(
        trajectory_bytes_per_point=trajectory_per_point,
        state_bytes_per_point=state_per_point,
        noise_workspace_bytes_per_point=noise_per_point,
        analyzer_workspace_bytes=(analyzer_device_per_point + analyzer_host_per_point)
        * tile_size,
        analyzer_device_workspace_bytes=analyzer_device_per_point * tile_size,
        analyzer_host_workspace_bytes=analyzer_host_per_point * tile_size,
        reserve_bytes=reserve,
        host_reserve_bytes=host_reserve,
        full_scan_trajectory_bytes=materialized_per_point * scan_size,
        estimated_peak_bytes=peak,
        estimated_device_peak_bytes=device_peak,
        estimated_host_peak_bytes=host_peak,
    )
    node_plans = _node_plans(
        product_graph=product_graph,
        analysers=analysers,
        scope_phases=scope.phases if scope is not None else (),
        trajectory_bytes=trajectory_per_point,
        trajectory_batch=trajectory_batch,
        n_traj=n_traj,
        record_samples=record_samples,
        n_channels=n_record_modes,
        real_itemsize=real_itemsize,
        backend_name=backend_name,
        scan_size=scan_size,
        chunk_samples=delivery_samples,
        time_streamed=streamed,
    )
    return SDEExecutionPlan(
        scan_size=scan_size,
        scan_shape=scan_shape,
        n_traj_per_point=n_traj,
        trajectory_batch_size=trajectory_batch,
        trajectory_batch_count=trajectory_batch_count,
        logical_rng_group_size=logical_rng_group,
        steps=steps,
        warmup_steps=time_grid.warmup_steps,
        observation_steps=time_grid.observation_steps,
        saved_samples=saved_samples,
        analysis_stride=analysis_stride,
        scan_tile_size=tile_size,
        tile_count=tile_count,
        chunk_steps=chunk_steps,
        real_dtype=real_dtype,
        budget_kind=budget_kind,
        budget_bytes=budget,
        available_device_bytes=available,
        device_total_bytes=total,
        host_budget_bytes=host_budget,
        available_host_bytes=host_available,
        host_total_bytes=host_total,
        gpu_memory_fraction=fraction,
        analysis_scope=analysis_scope,
        time_plan=time_plan,
        budget=budget_report,
        node_plans=node_plans,
        planner_version=PLANNER_VERSION,
        # Every execution path derives per-point streams from
        # (master seed, scan point, logical group index): fused, tiled,
        # trajectory-batched and time-chunked runs of the same configuration
        # draw identical streams, including a short tail group when the group
        # size does not divide n_traj.
        rng_strategy="logical_trajectory_group_seedsequence_v1",
        memory=memory,
        observer_check_interval_steps=observer_check_interval_steps,
        effective_chunk_steps=effective_chunk_steps,
        deferred_analysers=deferred_analysers,
        trajectory_stride=trajectory_stride,
        trajectory_samples=trajectory_samples,
        time_streaming_requested=time_plan.requested,
        time_streaming_resolved=time_plan.strategy,
        streaming_blockers=tuple(blocker.describe() for blocker in time_plan.blockers),
        checkpoint_plan=checkpoint_plan,
        candidate_table=candidate_table,
        candidate_selection=selection,
    )


def _node_plans(
    *,
    product_graph: Any | None,
    analysers: dict[str, Any],
    scope_phases: tuple[NodePhase, ...],
    trajectory_bytes: int,
    trajectory_batch: int,
    n_traj: int,
    record_samples: int,
    n_channels: int,
    real_itemsize: int,
    backend_name: str,
    scan_size: int,
    chunk_samples: int = 0,
    time_streamed: bool = False,
) -> tuple[NodeExecutionPlan, ...]:
    """Describe the phase, lifetimes and bytes of every analyser node."""
    phases = {node.node_id: node for node in scope_phases}
    plans: list[NodeExecutionPlan] = []
    if product_graph is not None:
        sources: dict[str, dict[str, str]] = {}
        for binding in product_graph.external_inputs:
            sources.setdefault(binding.consumer, {})[binding.requirement] = (
                f"{binding.source}.{binding.product}"
            )
        for edge in product_graph.edges:
            sources.setdefault(edge.consumer, {})[edge.requirement] = (
                f"analyser.{edge.producer.removeprefix('analyser.')}:{edge.product}"
            )
        published: dict[str, set[str]] = {
            node.node_id: set(node.publish_outputs) for node in product_graph.nodes
        }
        for node_id, names in product_graph.terminal_outputs().items():
            published[node_id].update(names)
        nodes = list(product_graph.nodes)
    else:
        sources = {}
        published = {}
        nodes = []

    def record(
        node_id: str,
        label: str,
        phase: str,
        inputs: tuple[str, ...],
        outputs: tuple[str, ...],
        names: tuple[str, ...],
    ) -> None:
        analyser = analysers.get(label)
        workspace = (
            analyser_workspace(
                label,
                analyser,
                trajectory_bytes=max(
                    1, trajectory_bytes * trajectory_batch // max(1, n_traj)
                ),
                n_traj=trajectory_batch,
                total_n_traj=n_traj,
                saved_samples=record_samples,
                n_channels=n_channels,
                real_itemsize=real_itemsize,
                backend_name=backend_name,
                phase=phases.get(node_id),
                chunk_samples=chunk_samples,
                time_streamed=time_streamed,
            )
            if analyser is not None
            else _AnalyserWorkspace()
        )
        source = phases.get(node_id)
        # The node's resolved reduction description: only a node that really
        # runs the fused streaming reduction reports one, exactly as its
        # workspace request was built.
        resolved_reduction = resolved_node_reduction(
            source, time_streamed=time_streamed
        )
        cross_chunk = 0
        if source is not None:
            per_trajectory = (
                source.state_bytes_per_trajectory
                + source.host_state_bytes_per_trajectory
            )
            cross_chunk = (
                per_trajectory * trajectory_batch
                + source.state_bytes_per_point
                + source.host_state_bytes_per_point
            )
        retained = workspace.product_device_bytes + workspace.product_host_bytes
        plans.append(
            NodeExecutionPlan(
                node_id=node_id,
                analyser=label,
                phase=phase,
                inputs=inputs,
                outputs=outputs,
                published=names,
                input_lifetime=_INPUT_LIFETIME.get(phase, "complete_products"),
                output_lifetime=_OUTPUT_LIFETIME.get(phase, "job_product"),
                cross_chunk_state_bytes=cross_chunk,
                workspace_device_bytes=workspace.device_bytes,
                workspace_host_bytes=workspace.host_bytes,
                retained_device_bytes=workspace.retained_device_bytes,
                retained_host_bytes=workspace.retained_host_bytes,
                accumulated_bytes=retained * scan_size,
                final_product_bytes=retained,
                real_channels=0 if source is None else int(source.real_channels),
                input_channels=(0 if source is None else len(source.input_modes)),
                output_channels=(
                    0
                    if source is None
                    else len(source.output_modes)
                    if source.output_modes
                    else int(source.real_channels)
                    if phase == CHUNK
                    else 0
                ),
                input_dtype="" if source is None else source.input_dtype,
                output_dtype=None if source is None else source.output_dtype,
                planned_samples=0 if source is None else int(source.planned_samples),
                output_samples=0 if source is None else int(source.output_samples),
                anchor_lag_samples=(
                    0 if source is None else int(source.anchor_lag_samples)
                ),
                channel_names=() if source is None else source.channel_names,
                units=() if source is None else source.units,
                reduction=(
                    None
                    if resolved_reduction is None
                    else dict(resolved_reduction.get("execution", {}))
                ),
                reduction_facts=(
                    None
                    if resolved_reduction is None
                    else dict(resolved_reduction.get("facts", {}))
                ),
            )
        )

    for node in nodes:
        label = node.node_id.removeprefix("analyser.")
        source = phases.get(node.node_id)
        record(
            node.node_id,
            label,
            "scan_finalize" if source is None else source.phase,
            tuple(sorted(sources.get(node.node_id, {}).values())),
            tuple(output.name for output in node.outputs),
            tuple(sorted(published.get(node.node_id, set()))),
        )
    if not nodes:
        for label in sorted(analysers):
            record(
                f"analyser.{label}",
                label,
                SCAN_FINALIZE,
                (),
                (label,),
                (),
            )
    return tuple(plans)


def typed_scan_scope(
    graph: Any, analysers: dict[str, Any]
) -> tuple[frozenset[str], frozenset[str]]:
    """Partition graph nodes into tile-scope and final-scope node ids.

    A node is tile-scope iff its analyser instance declares scan-tiling
    support via ``execution_capabilities().supports_scan_tiling`` and every
    graph ancestor is tile-scope; any other node — and with it all its
    descendants — is final-scope and executes once on the merged full-scan
    products after the tile phase.
    """
    capable: dict[str, bool] = {}
    for node in graph.nodes:
        analyser = analysers.get(node.node_id.removeprefix("analyser."))
        capable[node.node_id] = (
            analyser is not None
            and _analyzer_capabilities(analyser).supports_scan_tiling
        )
    predecessors: dict[str, set[str]] = {node.node_id: set() for node in graph.nodes}
    for edge in graph.edges:
        predecessors[edge.consumer].add(edge.producer)
    tile_scope: set[str] = set()
    for node in graph.topological_order():
        if capable[node.node_id] and predecessors[node.node_id] <= tile_scope:
            tile_scope.add(node.node_id)
    all_nodes = {node.node_id for node in graph.nodes}
    return frozenset(tile_scope), frozenset(all_nodes - tile_scope)


def typed_batch_scope(
    graph: Any,
    analysers: dict[str, Any],
    *,
    validate: bool,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return the transient batch subgraph and its reducer frontier."""
    by_id = {node.node_id: node for node in graph.nodes}
    predecessors: dict[str, set[str]] = {node_id: set() for node_id in by_id}
    consumers: dict[tuple[str, str], set[str]] = {}
    for edge in graph.edges:
        predecessors[edge.consumer].add(edge.producer)
        consumers.setdefault((edge.producer, edge.product), set()).add(edge.consumer)
    trajectory_roots = {
        binding.consumer
        for binding in graph.external_inputs
        if binding.source == "input" and binding.product == "trajectories"
    }
    external_by_node: dict[str, set[str]] = {node_id: set() for node_id in by_id}
    for binding in graph.external_inputs:
        external_by_node[binding.consumer].add(binding.product)

    local: set[str] = set()
    frontier: set[str] = set()
    for node in graph.topological_order():
        label = node.node_id.removeprefix("analyser.")
        analyser = analysers.get(label)
        if (
            analyser is None
            or not _analyzer_capabilities(analyser).supports_trajectory_batching
        ):
            continue
        if external_by_node[node.node_id] - {"trajectories"}:
            continue
        if not predecessors[node.node_id] <= local:
            continue
        if predecessors[node.node_id] & frontier:
            continue
        if node.node_id not in trajectory_roots and not predecessors[node.node_id]:
            continue
        local.add(node.node_id)
        if analyser.reducer() is not None:
            frontier.add(node.node_id)

    if not trajectory_roots or not trajectory_roots <= local:
        return frozenset(), frozenset()

    published = graph.terminal_outputs()
    for node in graph.nodes:
        published[node.node_id].update(node.publish_outputs)
    violations: list[str] = []
    for node_id in sorted(frontier):
        if len(by_id[node_id].outputs) != 1:
            violations.append(
                f"{node_id} has {len(by_id[node_id].outputs)} outputs; "
                "the reducer contract accepts one Dataset"
            )
    for node_id in sorted(local - frontier):
        node = by_id[node_id]
        for output in node.outputs:
            output_consumers = consumers.get((node_id, output.name), set())
            if output.name in published[node_id]:
                violations.append(f"{node_id}:{output.name} is published")
            outside = output_consumers - local
            if outside:
                violations.append(
                    f"{node_id}:{output.name} crosses the batch boundary to "
                    f"{sorted(outside)}"
                )
            if not output_consumers:
                violations.append(f"{node_id}:{output.name} is terminal")
    if violations or not frontier:
        if validate:
            detail = violations or ["the batch-local graph has no reducer frontier"]
            raise SDEMemoryPlanningError(
                "trajectory batching cannot retain a non-reduced batch-local "
                f"output: {'; '.join(detail)}"
            )
        return frozenset(), frozenset()
    return frozenset(local), frozenset(frontier)


def _trajectory_analysers(analysers: dict[str, Any]) -> dict[str, Any]:
    """Select graph-frontier analysers that consume trajectory products."""
    selected: dict[str, Any] = {}
    for name, analyser in analysers.items():
        provider = getattr(analyser, "input_requirements", None)
        if not callable(provider):
            selected[name] = analyser
            continue
        if any(
            requirement.name == "trajectories"
            or (
                requirement.kind is DataKind.TIME_SERIES
                and requirement.quantity == SDEQuantity.FIELD_AMPLITUDE.value
            )
            for requirement in provider()
        ):
            selected[name] = analyser
    return selected
