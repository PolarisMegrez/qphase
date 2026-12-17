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
    "NodeExecutionPlan",
    "StreamedPlanUnavailableError",
    "TimeBlocker",
    "TimePlan",
    "_AnalyserWorkspace",
    "require_derivable_output_grid",
    "resolve_time_grid",
]

#: Version of the planning logic recorded in every plan payload.
PLANNER_VERSION: str = "qphase_sde.planner/2"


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
        if self.time_plan is not None:
            payload["time_plan"] = self.time_plan.to_dict()
        if self.budget is not None:
            payload["budget"] = self.budget.to_dict()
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
