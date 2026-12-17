"""Plan records of the SDE execution planner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .time_grid import SDETimeGrid, resolve_time_grid

__all__ = [
    "SDEExecutionPlan",
    "SDEMemoryEstimate",
    "SDEMemoryPlanningError",
    "SDETimeGrid",
    "_AnalyserWorkspace",
    "resolve_time_grid",
]


class SDEMemoryPlanningError(RuntimeError):
    """Raised when no valid SDE execution plan fits the supplied resources."""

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
    stream_analysis: bool
    rng_strategy: str
    memory: SDEMemoryEstimate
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
