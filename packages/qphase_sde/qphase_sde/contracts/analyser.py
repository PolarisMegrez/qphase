"""qphase_sde: Analyser Declaration Contract (2.0)
---------------------------------------------------------
The planner/bundle-facing analyser declaration contract. An analyser is an
adapter between the engine and replaceable child plugins: it declares typed
input requirements and (multi-)output specs, execution capabilities,
workspace and work estimates, and optionally a reducer for batched/streaming
execution. Planners and the bundle adapter consume only these declarations —
they never branch on analyser names.

This protocol freezes the declaration surface only — what an analyser
advertises, not how it runs. ``AnalyserExecutionContract.execute`` is the
runtime boundary used by ``ProductGraphExecutor``; numerical implementation
details remain inside the resource package.

This module is the sole source of truth for those types: the legacy 1.x
duplicates in ``qphase_sde.analyser.base`` have been removed. The plugin base class
(:class:`qphase_sde.analyser.base.Analyser`) consumes these contract types
directly. Built-in numerical kernels remain private implementation details
behind the typed execution boundary.

Public API
----------
AnalyserExecutionCapabilities
    Planner-visible execution capabilities.
TimeStreamingDeclaration
    Bounded-state facts of a time-streaming consumer.
AnalyserWorkspaceRequest
    Shape/dtype facts for workspace estimation.
AnalyserWorkspaceEstimate
    Estimated peak workspace of one invocation.
WorkEstimate
    Natural work-unit estimate for structured progress.
AnalyserDeclarationContract
    The 2.0 analyser declaration protocol.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from qphase.data import Dataset, ProductDeclaration, ProductRequirement

    from .reducer import ReducerProtocol

__all__ = [
    "AnalyserDeclarationContract",
    "AnalyserExecutionCapabilities",
    "AnalyserExecutionContract",
    "AnalyserWorkspaceEstimate",
    "AnalyserWorkspaceRequest",
    "TimeStreamingDeclaration",
    "WorkEstimate",
]

#: Natural work units understood by the progress model. Stages never mix
#: heterogeneous units into one ETA.
WorkUnit = Literal[
    "trajectory-step",
    "sample",
    "segment",
    "transform",
    "byte",
    "trajectory-tau",
    "tau",
    "candidate",
    "spectrum",
    "chunk",
]


@dataclass(frozen=True)
class TimeStreamingDeclaration:
    """Bounded-state facts of one time-streaming consumer.

    The planner reads these declarations to size the time chunk, align
    multi-time anchors by global sample index and account the working set of a
    chunk. They are the *only* source of the numbers the time plan reports for
    an analyser: a consumer that advertises time streaming without a
    declaration leaves the node time-incapable.

    A declaration has two layers. The *configuration* declaration comes from
    ``execution_capabilities().time_streaming`` and may leave the channel count
    unresolved (``real_channels=0`` plus a runtime-resolution capability). Once
    the planner knows the input schema, it asks the analyser to resolve the
    *final* declaration (:meth:`resolve_time_streaming`), which fixes the
    channel count, the mode-pair matrix and the accumulator sizes actually
    billed. Both layers are checked against the implementation's capabilities.

    ``max_lookahead_samples`` is the forward delay ``L`` in sampled signal
    units (``L = 0`` for a purely causal reduction). ``real_channels`` is the
    number ``A`` of channels the node materializes at once — for a transform
    its output channels, for a reduction the channels it reads.
    ``statistical_blocks`` is the statistical segmentation ``K``;
    ``retains_covariance`` adds the ``O(A^2)`` covariance accumulator.
    ``state_bytes_per_trajectory`` and ``state_bytes_per_point`` are the
    cross-chunk accumulators the consumer keeps alive between chunks *on the
    sample backend* (the device of a CuPy job), including every Neumaier
    compensation partner and every per-segment accumulator;
    ``host_state_bytes_per_trajectory`` and ``host_state_bytes_per_point`` are
    the counters and segment boundaries it keeps on the host (``numpy`` int64
    arrays, one per trajectory and per point), which are billed to the host
    however the samples are placed. A consumer that keeps its accumulators on
    the host declares them on the host side instead, so the sum of the four
    numbers is the whole cross-chunk state and the split is where the arrays
    really live.
    ``sampling_stride`` declares the sampling grid the consumer expects;
    ``None`` means the plan's single analysis grid. ``requires_known_length``
    marks a consumer whose segmentation needs the final record length, which
    cannot be combined with a possible early stop.

    For a chunk-local transform the declaration also fixes the output stream:
    ``output_modes`` (channel labels; empty means the input modes),
    ``output_dtype`` (empty/None means the input dtype), ``channel_names`` and
    ``units`` (per output channel) and ``anchor_lag_samples`` — the number of
    trailing anchors the output cannot emit because they lack future samples
    (a pure delivery delay of ``max_lookahead_samples`` keeps every anchor, an
    aligned lag-1 observable has ``anchor_lag_samples=1``).
    """

    max_lookahead_samples: int = 0
    real_channels: int = 0
    statistical_blocks: int = 1
    retains_covariance: bool = False
    state_bytes_per_trajectory: int = 0
    state_bytes_per_point: int = 0
    host_state_bytes_per_trajectory: int = 0
    host_state_bytes_per_point: int = 0
    sampling_stride: int | None = None
    supports_early_termination: bool = False
    requires_known_length: bool = False
    anchor_lag_samples: int = 0
    output_dtype: str | None = None
    output_modes: tuple[int, ...] = ()
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the declared magnitudes."""
        if self.max_lookahead_samples < 0:
            raise ValueError(
                "max_lookahead_samples must be non-negative, got "
                f"{self.max_lookahead_samples}"
            )
        if self.real_channels < 0:
            raise ValueError(
                f"real_channels must be non-negative, got {self.real_channels}"
            )
        if self.statistical_blocks < 1:
            raise ValueError(
                f"statistical_blocks must be at least 1, got {self.statistical_blocks}"
            )
        if self.state_bytes_per_trajectory < 0 or self.state_bytes_per_point < 0:
            raise ValueError(
                "time streaming state sizes must be non-negative, got "
                f"{self.state_bytes_per_trajectory} and {self.state_bytes_per_point}"
            )
        if (
            self.host_state_bytes_per_trajectory < 0
            or self.host_state_bytes_per_point < 0
        ):
            raise ValueError(
                "time streaming host state sizes must be non-negative, got "
                f"{self.host_state_bytes_per_trajectory} and "
                f"{self.host_state_bytes_per_point}"
            )
        if self.sampling_stride is not None and self.sampling_stride < 1:
            raise ValueError(
                f"sampling_stride must be a positive integer, got "
                f"{self.sampling_stride}"
            )
        if self.anchor_lag_samples < 0:
            raise ValueError(
                "anchor_lag_samples must be non-negative, got "
                f"{self.anchor_lag_samples}"
            )
        for name in ("output_modes", "channel_names", "units"):
            values = tuple(getattr(self, name))
            if values and self.real_channels and len(values) != self.real_channels:
                raise ValueError(
                    f"{name} must name every one of the {self.real_channels} "
                    f"declared channels, got {len(values)}"
                )
            object.__setattr__(self, name, values)


@dataclass(frozen=True)
class AnalyserExecutionCapabilities:
    """Planner-visible execution capabilities of an analyser.

    ``supports_time_streaming`` and ``time_streaming`` are checked against each
    other: a consumer that advertises time streaming must state the bounded
    state it needs, and one that states a declaration must advertise the
    capability. Neither half alone enables the time phase.
    """

    preferred_location: Literal["host", "backend", "either"] = "either"
    requires_materialized_time_axis: bool = False
    supports_trajectory_batching: bool = False
    supports_time_streaming: bool = False
    supports_scan_tiling: bool = False
    supports_masked_or_ragged: bool = False
    deterministic_merge: bool = True
    time_streaming: TimeStreamingDeclaration | None = None

    def __post_init__(self) -> None:
        """Require the capability flag and its declaration to agree."""
        declared = self.time_streaming is not None
        if declared and not self.supports_time_streaming:
            raise ValueError(
                "an analyser that declares a time streaming contract must also "
                "report supports_time_streaming=True"
            )
        if self.supports_time_streaming and not declared:
            raise ValueError(
                "supports_time_streaming=True requires a TimeStreamingDeclaration: "
                "the planner sizes the time chunk and the chunk working set from "
                "the declared bounded state"
            )
        if self.supports_time_streaming and self.requires_materialized_time_axis:
            raise ValueError(
                "a time-streaming analyser cannot require the materialized time axis"
            )


@dataclass(frozen=True)
class AnalyserWorkspaceRequest:
    """Shape and dtype facts supplied to analyser workspace estimators.

    The facts describe the stream the node *really consumes*, resolved by the
    planner before any budget decision: ``n_channels`` is that stream's channel
    count (the record's column count for a node reading the record, the
    propagated channel count of a transformed stream otherwise),
    ``real_itemsize`` its real sample precision and ``saved_samples`` its
    effective sample count. They come from the same resolved
    :class:`~qphase_sde.planning.NodePhase` the execution plan reports, so an
    estimator that sizes itself from the stream (``modes=None``) can no longer
    be billed for the pre-transform record while the run consumes the
    transformed one.

    Two sample counts are kept apart because they bound different objects:

    ``saved_samples``
        the **complete** effective sample count of the node's stream (the whole
        record length, or the whole anchor grid for a node behind a transform).
        Only a product that really holds the whole stream — a published time
        series — is billed by it.
    ``chunk_samples``
        the largest sample count **one delivery** can hand the node (the chunk
        capacity, ``time_plan.max_chunk_samples`` for a time-streamed plan and
        the whole stream for the materialized reference path, which delivers
        the record in one call). Block-local temporaries of a streaming
        consumer are billed by this bound and never by the record length.

    ``time_streamed`` states that the node is planned as a time-phase consumer
    of a streamed plan, so nothing it produces is materialized: a transform's
    raw output is handed to its successors chunk by chunk. Together with
    ``chunk_samples`` it lets an estimator tell a published time series from an
    ephemeral intermediate one.
    """

    trajectory_bytes: int
    n_traj: int
    saved_samples: int
    n_channels: int
    real_itemsize: int
    backend_name: str
    total_n_traj: int | None = None
    chunk_samples: int = 0
    time_streamed: bool = False
    #: Resolved reduction description of the node
    #: (``ReductionSpec.to_dict()``), or ``None`` when the node has none. The
    #: estimator reads the selected implementation's scratch facts from it so
    #: the planner, the node plan and the runtime share one selected reduction
    #: description instead of recomputing a second generic formula.
    reduction: Mapping[str, Any] | None = None

    @property
    def delivery_samples(self) -> int:
        """Largest sample count one call may hand this node.

        ``chunk_samples`` when the planner resolved a delivery capacity (a
        time-streamed chunk size), otherwise ``saved_samples``: the
        materialized reference path hands over the whole stream in one call.
        """
        capacity = int(self.chunk_samples)
        if capacity <= 0:
            return int(self.saved_samples)
        if int(self.saved_samples) > 0:
            return min(capacity, int(self.saved_samples))
        return capacity


@dataclass(frozen=True)
class AnalyserWorkspaceEstimate:
    """Per-point invocation and output assembly/finalize retained memory.

    ``device_bytes``/``host_bytes`` are the transient workspace of one
    invocation. ``retained_*_bytes`` is the total retained estimate kept for
    the analyser's results. ``product_*_bytes`` splits out the persistent
    per-point product that survives until the final scan merge (it grows with
    the number of scan points), and ``finalize_*_bytes`` the temporary
    finalize/jackknife workspace of one point (never multiplied by the whole
    scan). An analyser that does not split the two leaves them zero and its
    ``retained_*_bytes`` is treated as the persistent product.
    """

    device_bytes: int = 0
    host_bytes: int = 0
    retained_device_bytes: int = 0
    retained_host_bytes: int = 0
    product_device_bytes: int = 0
    product_host_bytes: int = 0
    finalize_device_bytes: int = 0
    finalize_host_bytes: int = 0


@dataclass(frozen=True)
class WorkEstimate:
    """Natural work-unit estimate for one analyser invocation.

    ``total=None`` means the stage reports heartbeats and completed chunks
    only — it must not fabricate an ETA.
    """

    unit: WorkUnit
    total: int | None = None
    stage_prefix: str = "analyze"
    sub_stages: tuple[str, ...] = field(default_factory=tuple)


@runtime_checkable
class AnalyserDeclarationContract(Protocol):
    """The 2.0 analyser declaration protocol.

    Planner- and bundle-facing only: implementations declare typed
    inputs/outputs, execution capabilities, workspace and work estimates,
    and an optional reducer. Runtime execution is specified by the separate
    ``AnalyserExecutionContract``.
    """

    def input_requirements(self) -> list[ProductRequirement]:
        """Typed input products this analyser consumes."""
        ...

    def output_specs(self, *, label: str) -> tuple[ProductDeclaration, ...]:
        """Typed products emitted by this analyser."""
        ...

    def execution_capabilities(self) -> AnalyserExecutionCapabilities:
        """Planner-visible execution capabilities."""
        ...

    def workspace(self, request: AnalyserWorkspaceRequest) -> AnalyserWorkspaceEstimate:
        """Estimate temporary workspace for one invocation."""
        ...

    def work_estimate(self, request: AnalyserWorkspaceRequest) -> WorkEstimate:
        """Estimate natural work units for structured progress."""
        ...

    def reducer(self) -> ReducerProtocol | None:
        """Return the optional batch/stream reducer."""
        ...


@runtime_checkable
class AnalyserExecutionContract(AnalyserDeclarationContract, Protocol):
    """Typed execution surface used by the core ProductGraph executor.

    ``context`` is the scheduler-supplied execution context (``None`` for
    direct calls). Long-running ``execute()`` implementations MUST poll
    ``context.cancellation.raise_if_cancelled()`` inside their internal loops
    — guarded as ``getattr(context, "cancellation", None)`` so direct calls
    and attribute-poor contexts keep working — at their natural work-unit
    cadence (per scan point, per fit, per lag), and SHOULD report progress
    through ``context.progress`` at the same cadence using the unit and stage
    prefix declared by :meth:`AnalyserDeclarationContract.work_estimate`.
    When the work total is unknown the stage reports heartbeats and completed
    counts only; implementations must not fabricate a total. Behaviour must be
    identical when ``context`` is ``None``.
    """

    def execute(
        self,
        inputs: Mapping[str, Dataset],
        *,
        backend: Any,
        label: str,
        metadata: Mapping[str, Any] | None = None,
        context: Any | None = None,
    ) -> Mapping[str, Dataset]:
        """Consume named typed products and return declared typed products."""
        ...
