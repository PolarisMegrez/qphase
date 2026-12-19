"""Plan records of the SDE execution planner.

``SDEExecutionPlan`` is the engine-owned execution plan of one logical job. It
reports the three execution dimensions separately — scan tile, trajectory batch
and time chunk — instead of collapsing them into one flag: the scan and
trajectory decisions sit on the plan itself, the time dimension sits in the
embedded :class:`TimePlan`, and neither is derived from the other.

``NodeExecutionPlan`` describes, per graph node, the time phase it runs in, the
lifetime of its inputs and outputs, its cross-chunk state and its bytes.
``MemoryBudget`` (from :mod:`.budget`) decomposes the device and host peaks of
one plan by simultaneously live objects.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

from .budget import MemoryBudget
from .time_grid import SDETimeGrid, resolve_time_grid

__all__ = [
    "PLANNER_VERSION",
    "SDEExecutionPlan",
    "SDEMemoryEstimate",
    "SDEMemoryPlanningError",
    "SDETimeGrid",
    "CheckpointPlan",
    "CheckpointRequest",
    "NodeExecutionPlan",
    "ScanInterval",
    "SnapshotGrid",
    "StreamedPlanUnavailableError",
    "TimeBlocker",
    "TimePlan",
    "_AnalyserWorkspace",
    "balanced_intervals",
    "batch_intervals",
    "require_derivable_output_grid",
    "resolve_time_grid",
]

#: Version of the planning logic recorded in every plan payload.
PLANNER_VERSION: str = "qphase_sde.planner/3"


@dataclass(frozen=True)
class ScanInterval:
    """One contiguous, half-open range of scan points of a plan."""

    index: int
    start: int
    stop: int

    @property
    def length(self) -> int:
        """Number of scan points the range covers."""
        return int(self.stop) - int(self.start)

    def to_dict(self) -> dict[str, int]:
        """Return JSON-compatible interval metadata."""
        return {
            "index": int(self.index),
            "start": int(self.start),
            "stop": int(self.stop),
            "length": self.length,
        }


def balanced_intervals(total: int, count: int) -> tuple[tuple[int, int], ...]:
    """Split ``total`` items into ``count`` contiguous ranges, balanced.

    The ranges cover ``[0, total)`` in order, are non-empty and their lengths
    differ by at most one; the extra items go to the **last** ranges
    (``31`` points in ``3`` tiles is ``10 + 10 + 11``). One description of the
    split drives the planner, the executor, the progress report, the absolute
    point labels, the product concatenation, the cursor and the resume check:
    two plans that agree on the largest tile but not on the boundaries are
    different layouts.
    """
    items = int(total)
    parts = int(count)
    if parts < 1:
        raise ValueError(f"a scan split needs at least one interval, got {parts}")
    if items < parts:
        raise ValueError(
            f"{items} scan point(s) cannot fill {parts} non-empty tile(s)"
        )
    base, extra = divmod(items, parts)
    lengths = (base,) * (parts - extra) + (base + 1,) * extra
    intervals: list[tuple[int, int]] = []
    start = 0
    for length in lengths:
        intervals.append((start, start + length))
        start += length
    return tuple(intervals)


def batch_intervals(
    n_traj: int, batch_size: int
) -> tuple[tuple[int, int], ...]:
    """Split ``n_traj`` trajectories into the physical batch ranges of a point.

    The last range carries the real tail length (never padding). This is the
    one description of the batch split the cursor, the resume check and the
    runtime iterate; nothing multiplies a batch index by a fixed size.
    """
    total = int(n_traj)
    step = int(batch_size)
    if step < 1:
        raise ValueError(f"a trajectory batch size must be positive, got {step}")
    if total < 1:
        raise ValueError(f"a scan point needs at least one trajectory, got {total}")
    return tuple(
        (start, min(start + step, total)) for start in range(0, total, step)
    )


class SDEMemoryPlanningError(RuntimeError):
    """Raised when no valid SDE execution plan fits the supplied resources."""


def require_derivable_output_grid(
    *,
    adaptive: bool,
    analysis_stride: int,
    output_stride: int | None,
    analysis_modes: Any,
    output_modes: Any,
) -> None:
    """Refuse an adaptive run whose published grid cannot be derived.

    Shared by the planner and the direct execution entry so neither can accept
    a run the other refuses: under adaptive stepping the analysis samples are
    interpolated onto the analysis grid, and a published trajectory is a view
    of that record. It is derivable only when its sampling stride is a multiple
    of the analysis stride and every published mode is part of the analysis
    selection. Anything else would need a second interpolated record, which
    this build does not produce — refuse before anything is allocated or drawn.
    """
    if not adaptive or output_stride is None:
        return
    stride = int(output_stride)
    analysis = int(analysis_stride)
    if stride % analysis:
        raise SDEMemoryPlanningError(
            f"adaptive stepping interpolates the recorded samples onto the "
            f"analysis grid (stride {analysis}); trajectory_output.stride="
            f"{stride} is not a multiple of it, so the published trajectory "
            "cannot be derived from the record. Set trajectory_output.stride to "
            "a multiple of analysis_stride, align the two grids, or disable "
            "adaptive stepping."
        )
    analysis_set = {int(mode) for mode in analysis_modes}
    missing = [int(mode) for mode in output_modes if int(mode) not in analysis_set]
    if missing:
        raise SDEMemoryPlanningError(
            "adaptive stepping publishes trajectories only as a view of the "
            f"interpolated analysis record, but trajectory_output.modes {missing} "
            f"are outside the analysis modes {sorted(analysis_set)}; such a mode "
            "needs its own interpolated record, which this build does not "
            "produce. Add the modes to record_modes (the analysis selection), or "
            "disable adaptive stepping."
        )


class StreamedPlanUnavailableError(RuntimeError):
    """Raised when a time-streamed plan reaches an execution entry point.

    The planner resolves a time-streamed strategy as soon as the analyser
    declarations allow it; a build whose runtime does not implement the
    time-chunked loop must refuse such a plan explicitly. The two layers may
    disagree only in this direction — a streamed plan never runs silently on
    the materialized path, and the materialized path is never refused.
    """


@dataclass(frozen=True)
class SDEMemoryEstimate:
    """Conservative peak-memory components for one scan tile."""

    trajectory_bytes_per_point: int
    state_bytes_per_point: int
    noise_workspace_bytes_per_point: int
    #: Field names keep the ``analyzer`` spelling: ``to_dict()`` reaches
    #: persisted execution-plan payloads, so renaming them would be a schema
    #: change rather than a spelling fix.
    analyzer_workspace_bytes: int
    analyzer_device_workspace_bytes: int
    analyzer_host_workspace_bytes: int
    reserve_bytes: int
    host_reserve_bytes: int
    full_scan_trajectory_bytes: int
    estimated_peak_bytes: int
    estimated_device_peak_bytes: int
    estimated_host_peak_bytes: int

    def to_dict(self) -> dict[str, int]:
        """Return JSON-compatible estimate metadata."""
        return asdict(self)


@dataclass(frozen=True)
class _AnalyserWorkspace:
    """Per-scan-point analyser memory split by lifetime and location."""

    device_bytes: int = 0
    host_bytes: int = 0
    retained_device_bytes: int = 0
    retained_host_bytes: int = 0
    product_device_bytes: int = 0
    product_host_bytes: int = 0
    finalize_device_bytes: int = 0
    finalize_host_bytes: int = 0


@dataclass(frozen=True)
class TimeBlocker:
    """One located reason why a job cannot run in a time-streamed plan.

    Every field the §2.2 error contract asks for is present: the job, the node
    label and its products, the blocked axis, the reason, what was required and
    what is available, and an actionable remedy. The same record feeds the
    ``streaming_blockers`` payload of a fallback and the planning error of a
    ``required`` request.
    """

    code: str
    reason: str
    job: str | None = None
    node_id: str | None = None
    label: str | None = None
    products: tuple[str, ...] = ()
    blocked_axis: str = "time"
    missing_capability: str = ""
    required: str = ""
    available: str = ""
    remedy: str = ""

    def describe(self) -> str:
        """Return a one-line, located description of the blocker."""
        parts = []
        if self.job:
            parts.append(f"job {self.job!r}")
        if self.label:
            parts.append(f"node {self.label!r} ({self.node_id})")
        if self.products:
            parts.append(f"product(s) {list(self.products)}")
        parts.append(f"blocked axis {self.blocked_axis!r}")
        parts.append(self.reason)
        if self.missing_capability:
            parts.append(f"missing capability {self.missing_capability!r}")
        if self.required:
            parts.append(f"required: {self.required}")
        if self.available:
            parts.append(f"available: {self.available}")
        if self.remedy:
            parts.append(f"remedy: {self.remedy}")
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible blocker metadata."""
        payload = asdict(self)
        payload["products"] = list(self.products)
        payload["description"] = self.describe()
        return payload


@dataclass(frozen=True)
class TimePlan:
    """The time dimension of one execution plan.

    ``strategy`` is the resolved decision — ``time_streamed`` runs each
    trajectory batch chunk by chunk under a bounded record buffer,
    ``materialized`` runs the full-record reference path. The dimension is
    decided by the analyser declarations and the resource budget, never by
    whether the job has a scan grid or more than one batch.

    ``max_chunk_samples`` is the largest number of samples *first reached* by
    one chunk, so the initial state delivered before the first step of a
    ``t0 = 0`` run is not part of it; ``record_samples`` is the buffer the plan
    sizes and equals that chunk count when streamed and ``analysis_samples``
    when materialized. A chunk buffer sized by the runtime therefore needs at
    most one extra sample slot for that delivered initial state.
    """

    requested: str
    strategy: str
    blockers: tuple[TimeBlocker, ...]
    chunk_steps: int
    time_chunk_steps: int
    time_chunk_count: int
    last_chunk_steps: int
    integration_call_limit: int
    max_chunk_samples: int
    max_chunk_samples_exact: bool
    max_chunk_output_samples: int | None
    analysis_stride: int
    analysis_samples: int
    output_stride: int | None
    output_samples: int | None
    max_lag_samples: int
    max_delay_steps: int
    max_delay_chunks: int
    statistical_blocks: int
    record_samples: int
    record_consumers: tuple[str, ...]
    chunk_nodes: tuple[str, ...]
    time_reduction_nodes: tuple[str, ...]
    trajectory_reduction_nodes: tuple[str, ...]
    scan_finalize_nodes: tuple[str, ...]

    @property
    def streaming(self) -> bool:
        """Whether the resolved strategy is the time-chunked one."""
        return self.strategy == "time_streamed"

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible time-plan metadata."""
        payload = asdict(self)
        payload["streaming"] = self.streaming
        payload["blockers"] = [blocker.to_dict() for blocker in self.blockers]
        for key in (
            "record_consumers",
            "chunk_nodes",
            "time_reduction_nodes",
            "trajectory_reduction_nodes",
            "scan_finalize_nodes",
        ):
            payload[key] = list(getattr(self, key))
        return payload


@dataclass(frozen=True)
class CheckpointRequest:
    """What a job asks of the resume machinery (§10).

    ``level`` is the resume granularity the job requests: ``off`` never
    checkpoints, ``batch`` commits after every completed work unit (one
    trajectory batch of one scan tile, merged into its reducers), ``time``
    additionally snapshots at safe integration-step boundaries inside a batch.
    ``time_interval_steps`` is the requested spacing of those boundaries in
    *integration steps* (never a progress-report interval); ``None`` means every
    safe chunk boundary.

    The *enablement and retention* policy stays in
    ``system.scan_runtime.checkpoint``: ``store_enabled`` is that shared
    setting, reported here so the planner can refuse an explicit request that
    the system configuration would silently drop.
    """

    level: str = "off"
    time_interval_steps: int | None = None
    store_enabled: bool | None = None
    job: str | None = None

    def __post_init__(self) -> None:
        """Validate the request shape."""
        if self.level not in {"off", "batch", "time"}:
            raise ValueError(
                f"checkpoint level must be 'off', 'batch' or 'time', got {self.level!r}"
            )
        if self.time_interval_steps is not None:
            if int(self.time_interval_steps) < 1:
                raise ValueError(
                    "checkpoint.time_interval_steps must be a positive number of "
                    f"integration steps, got {self.time_interval_steps!r}"
                )
            if self.level != "time":
                raise ValueError(
                    "checkpoint.time_interval_steps only applies to the 'time' "
                    f"level, not to level {self.level!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible request metadata."""
        return {
            "level": self.level,
            "time_interval_steps": self.time_interval_steps,
            "store_enabled": self.store_enabled,
            "job": self.job,
        }


@dataclass(frozen=True)
class SnapshotGrid:
    """The safe snapshot boundaries of one job as an arithmetic grid.

    The safe boundaries of a uniform chunk grid aligned upward to a requested
    interval form an arithmetic progression, so four numbers describe the whole
    grid: ``first`` is the first safe boundary, ``stride`` the distance between
    two consecutive boundaries, ``count`` how many there are and ``last`` the
    final one (``0`` when the plan has none). Planning therefore costs O(1)
    memory in the number of integration steps: a job of fifty million steps
    with one-step chunks has ~48 million safe boundaries and no plan array to
    build. :meth:`__iter__` walks them lazily when a small plan is inspected.
    """

    first: int = 0
    stride: int = 0
    count: int = 0
    last: int = 0

    def __len__(self) -> int:
        """Return the number of safe boundaries in the grid."""
        return self.count

    def __bool__(self) -> bool:
        """Return whether the grid holds any boundary."""
        return self.count > 0

    def __iter__(self) -> Iterator[int]:
        """Yield the boundaries in ascending order, one at a time."""
        first, stride, count = self.first, self.stride, self.count
        return (first + index * stride for index in range(count))

    def to_dict(self) -> dict[str, int]:
        """Return the constant-size summary of the grid."""
        return {
            "first": self.first,
            "stride": self.stride,
            "count": self.count,
            "last": self.last,
        }


@dataclass(frozen=True)
class CheckpointPlan:
    """The resolved resume plan of one job.

    ``work_unit`` names the granularity the runtime commits: one trajectory
    batch of one scan tile when the time phase is streamed. ``level`` is the
    level the runtime really implements for this job — the planner refuses an
    explicit request it cannot honour instead of downgrading it.

    For the ``time`` level ``snapshot_grid`` describes the *safe boundaries*
    the runtime may snapshot at (nominal chunk ends aligned upward to
    ``time_interval_steps`` integration steps) as an arithmetic grid instead of
    an expanded tuple, and ``max_redo_steps`` bounds the integration steps a
    restart may have to redo: ``min(N, I + C - 1)`` for a requested interval
    ``I`` and the largest chunk ``C``, ``min(N, C)`` when every safe boundary
    may snapshot. An executed chunk is never longer than ``C`` (observer checks
    and the state-norm guard only shorten it), so the bound holds for the
    executed grid, not only for the nominal one.
    """

    level: str
    requested: str
    work_unit: str
    time_interval_steps: int | None
    chunk_steps: int
    snapshot_grid: SnapshotGrid
    max_redo_steps: int
    rng_recoverability: str
    rng_algorithm: str
    restorable_nodes: tuple[str, ...]
    observer_exact_state: bool
    store_enabled: bool

    @property
    def enabled(self) -> bool:
        """Whether the job writes a checkpoint at all."""
        return self.level != "off"

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible checkpoint-plan metadata."""
        payload = asdict(self)
        payload["enabled"] = self.enabled
        payload["snapshot_grid"] = self.snapshot_grid.to_dict()
        payload["restorable_nodes"] = list(self.restorable_nodes)
        return payload


@dataclass(frozen=True)
class NodeExecutionPlan:
    """Execution phase and memory facts of one graph node."""

    node_id: str
    analyser: str
    phase: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    published: tuple[str, ...]
    input_lifetime: str
    output_lifetime: str
    cross_chunk_state_bytes: int
    workspace_device_bytes: int
    workspace_host_bytes: int
    retained_device_bytes: int
    retained_host_bytes: int
    accumulated_bytes: int
    final_product_bytes: int
    real_channels: int = 0
    input_channels: int = 0
    output_channels: int = 0
    input_dtype: str = ""
    output_dtype: str | None = None
    planned_samples: int = 0
    output_samples: int = 0
    anchor_lag_samples: int = 0
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    #: Resolved reduction description of a time-phase node: the implementation
    #: the structure selects, the reason of a fallback, the channel grouping,
    #: the state layout, the scratch and the resume protocol version. ``None``
    #: for a node whose plugin describes no reduction.
    reduction: dict[str, Any] | None = None
    #: The selected reduction's declared workspace facts (host/device items,
    #: generic and fused scratch) so the node plan, the budget and the runtime
    #: share one description instead of recomputing separate formulas.
    reduction_facts: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible node metadata."""
        payload = asdict(self)
        for key in ("inputs", "outputs", "published", "channel_names", "units"):
            payload[key] = list(getattr(self, key))
        return payload


@dataclass(frozen=True)
class SDEExecutionPlan:
    """An engine-owned plan compiled from one logical scan and resource object."""

    scan_size: int
    scan_shape: tuple[int, ...]
    n_traj_per_point: int
    trajectory_batch_size: int
    trajectory_batch_count: int
    logical_rng_group_size: int
    steps: int
    warmup_steps: int
    observation_steps: int
    saved_samples: int
    analysis_stride: int
    scan_tile_size: int
    tile_count: int
    chunk_steps: int
    real_dtype: str
    budget_kind: str
    budget_bytes: int | None
    available_device_bytes: int | None
    device_total_bytes: int | None
    host_budget_bytes: int | None
    available_host_bytes: int | None
    host_total_bytes: int | None
    gpu_memory_fraction: float | None
    rng_strategy: str
    memory: SDEMemoryEstimate
    #: Where the analysis graph runs: ``per_tile`` for an incremental
    #: tile/batch analysis, ``full_scan`` when the whole record is retained.
    analysis_scope: str = "full_scan"
    time_plan: TimePlan | None = None
    budget: MemoryBudget | None = None
    node_plans: tuple[NodeExecutionPlan, ...] = ()
    planner_version: str = PLANNER_VERSION
    observer_check_interval_steps: int | None = None
    effective_chunk_steps: int | None = None
    deferred_analysers: tuple[str, ...] = ()
    trajectory_stride: int | None = None
    trajectory_samples: int | None = None
    time_streaming_requested: str = "auto"
    time_streaming_resolved: str = "materialized"
    streaming_blockers: tuple[str, ...] = ()
    checkpoint_plan: CheckpointPlan | None = None
    #: The joint candidate table of §6.2: every physical batch size the planner
    #: considered with the scan split its own tile capacity allows, the
    #: parallel trajectory count, the work units and the worst-case replay.
    candidate_table: tuple[dict[str, Any], ...] = ()
    #: One-line rule the selected candidate won by.
    candidate_selection: str = ""

    @property
    def tile_intervals(self) -> tuple[tuple[int, int], ...]:
        """Contiguous, balanced scan ranges of this plan (one per tile)."""
        return balanced_intervals(self.scan_size, self.tile_count)

    @property
    def trajectory_batch_intervals(self) -> tuple[tuple[int, int], ...]:
        """Physical trajectory batch ranges of one scan point."""
        return batch_intervals(self.n_traj_per_point, self.trajectory_batch_size)

    def tiles(self) -> tuple[ScanInterval, ...]:
        """Return the scan ranges of this plan as indexed records."""
        return tuple(
            ScanInterval(index=index, start=start, stop=stop)
            for index, (start, stop) in enumerate(self.tile_intervals)
        )

    def batches(self) -> tuple[ScanInterval, ...]:
        """Return the trajectory batch ranges of one point as indexed records."""
        return tuple(
            ScanInterval(index=index, start=start, stop=stop)
            for index, (start, stop) in enumerate(self.trajectory_batch_intervals)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible plan metadata.

        The observer-derived fields are omitted when not applicable so plans
        without observers keep their previous shape; ``deferred_analysers``
        is likewise omitted when no analyser is deferred to post-merge
        execution. Trajectory-output fields are omitted when the job
        publishes no trajectory product, and ``streaming_blockers`` only
        appears for a streaming request that fell back.
        """
        payload = asdict(self)
        payload["scan_shape"] = list(self.scan_shape)
        payload["deferred_analysers"] = list(self.deferred_analysers)
        payload["streaming_blockers"] = list(self.streaming_blockers)
        payload["node_plans"] = [node.to_dict() for node in self.node_plans]
        payload["tile_intervals"] = [list(item) for item in self.tile_intervals]
        payload["trajectory_batch_intervals"] = [
            list(item) for item in self.trajectory_batch_intervals
        ]
        payload["candidate_table"] = [dict(item) for item in self.candidate_table]
        if not self.candidate_selection:
            payload.pop("candidate_selection")
        if self.time_plan is not None:
            payload["time_plan"] = self.time_plan.to_dict()
        if self.budget is not None:
            payload["budget"] = self.budget.to_dict()
        if self.checkpoint_plan is not None:
            payload["checkpoint_plan"] = self.checkpoint_plan.to_dict()
        if self.observer_check_interval_steps is None:
            payload.pop("observer_check_interval_steps")
        if self.effective_chunk_steps is None:
            payload.pop("effective_chunk_steps")
        if not self.deferred_analysers:
            payload.pop("deferred_analysers")
        if self.trajectory_stride is None:
            payload.pop("trajectory_stride")
            payload.pop("trajectory_samples")
        if not self.streaming_blockers:
            payload.pop("streaming_blockers")
        return payload
