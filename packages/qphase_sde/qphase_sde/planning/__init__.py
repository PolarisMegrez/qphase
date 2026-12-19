"""Resource-aware execution planning for logical SDE scans.

The plan records live in :mod:`plans`, the integer time grid and sampling
schedule in :mod:`time_grid`, the time phases of a product graph and the time
policy in :mod:`streaming`, the liveness-based memory budget in :mod:`budget`,
the memory accounting in :mod:`memory` and the assembly of one plan in
:mod:`builder`; :mod:`report` builds the plan-only JSON entry. This package is
the import surface: callers ask for a plan type, for ``build_execution_plan``
or for ``build_plan_report`` here and never need to know which module holds it.
"""

from .budget import MemoryBudget, MemoryEntry, MemoryStage
from .builder import build_execution_plan, typed_batch_scope, typed_scan_scope
from .plans import (
    PLANNER_VERSION,
    CheckpointPlan,
    CheckpointRequest,
    NodeExecutionPlan,
    ScanInterval,
    SDEExecutionPlan,
    SDEMemoryEstimate,
    SDEMemoryPlanningError,
    SDETimeGrid,
    SnapshotGrid,
    StreamedPlanUnavailableError,
    TimeBlocker,
    TimePlan,
    balanced_intervals,
    batch_intervals,
    require_derivable_output_grid,
    resolve_time_grid,
)
from .report import build_plan_report, plan_json
from .streaming import (
    CHUNK,
    SCAN_FINALIZE,
    TIME_PHASES,
    TIME_REDUCTION,
    TRAJECTORY_REDUCTION,
    NodePhase,
    TimeScope,
    resolve_checkpoint_plan,
    resolve_time_plan,
    typed_time_scope,
)
from .time_grid import (
    ChunkSampling,
    SamplingSchedule,
    mode_columns,
    mode_union,
    recorded_modes,
    requested_modes,
    schedule_chunks,
)

__all__ = [
    "CHUNK",
    "ChunkSampling",
    "CheckpointPlan",
    "CheckpointRequest",
    "PLANNER_VERSION",
    "SCAN_FINALIZE",
    "TIME_PHASES",
    "TIME_REDUCTION",
    "TRAJECTORY_REDUCTION",
    "MemoryBudget",
    "MemoryEntry",
    "MemoryStage",
    "NodeExecutionPlan",
    "NodePhase",
    "ScanInterval",
    "SDEExecutionPlan",
    "SDEMemoryEstimate",
    "SDEMemoryPlanningError",
    "SDETimeGrid",
    "SamplingSchedule",
    "SnapshotGrid",
    "StreamedPlanUnavailableError",
    "TimeBlocker",
    "TimePlan",
    "TimeScope",
    "balanced_intervals",
    "batch_intervals",
    "build_execution_plan",
    "build_plan_report",
    "mode_columns",
    "mode_union",
    "plan_json",
    "recorded_modes",
    "requested_modes",
    "require_derivable_output_grid",
    "resolve_checkpoint_plan",
    "resolve_time_grid",
    "resolve_time_plan",
    "schedule_chunks",
    "typed_batch_scope",
    "typed_scan_scope",
    "typed_time_scope",
]
