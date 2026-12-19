"""Time phases on a frozen product graph and the time chunk plan.

The execution of one SDE job advances three independent dimensions:

``scan tile``
    the parameter points advanced together,
``trajectory batch``
    the physical subset of independent realizations advanced together,
``time chunk``
    an ordered segment of one realization along time.

This module owns the third dimension. :func:`typed_time_scope` partitions the
nodes of a compiler-frozen :class:`~qphase.data.ProductGraph` into the four
time phases, decided by declarations and by the declared product kinds — never
by plugin names:

``chunk``
    a block-local transform: input and output are available along the time axis
    with at most a finite lookahead, its output is handed straight to its
    successors and released once they have consumed it.
``time_reduction``
    a per-trajectory reduction: it accumulates per time chunk and emits one
    bounded Dataset only once its trajectory is complete.
``trajectory_reduction``
    a reducer over complete per-trajectory statistics of one parameter point.
``scan_finalize``
    a node that needs complete results of the scan (or of a whole point) and
    runs once, after the scan is stitched back together.

:func:`resolve_time_plan` turns the scope, the sampling schedule and the
requested policy into a :class:`~.plans.TimePlan`. The policy matrix is §2.2 of
the task book: ``required`` never falls back, ``auto`` falls back to the
materialized record and records why, ``off`` never streams, and a plan that
cannot fit is rejected at planning time — before anything is allocated or any
random number is drawn.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from qphase.data import DataKind

from qphase_sde.contracts.reduction import reduction_support
from qphase_sde.contracts.streaming import (
    ObserverStreamingDeclaration,
    TimeConsumerContractError,
    TimeStreamingInputSchema,
    observer_streaming_declarations,
    time_consumer_support,
)

from .memory import _analyzer_capabilities
from .plans import (
    CheckpointPlan,
    CheckpointRequest,
    SDEMemoryPlanningError,
    SnapshotGrid,
    TimeBlocker,
    TimePlan,
)
from .time_grid import SamplingSchedule, schedule_chunks

__all__ = [
    "CHUNK",
    "SCAN_FINALIZE",
    "TIME_PHASES",
    "TIME_REDUCTION",
    "TRAJECTORY_REDUCTION",
    "NodePhase",
    "TimeScope",
    "resolve_checkpoint_plan",
    "resolve_time_plan",
    "typed_time_scope",
]

CHUNK = "chunk"
TIME_REDUCTION = "time_reduction"
TRAJECTORY_REDUCTION = "trajectory_reduction"
SCAN_FINALIZE = "scan_finalize"
TIME_PHASES = (CHUNK, TIME_REDUCTION, TRAJECTORY_REDUCTION, SCAN_FINALIZE)

#: Above this many chunks the per-chunk sample maximum is reported from the
#: closed-form bound instead of iterating (a run of 50 million 1-step chunks
#: would otherwise cost more time than the whole plan).
_MAX_EXACT_CHUNKS = 200_000


@dataclass(frozen=True)
class NodePhase:
    """Planner-visible time phase and bounded-state facts of one graph node."""

    node_id: str
    analyser: str
    phase: str
    consumes_record: bool
    time_streaming: bool
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    published: tuple[str, ...]
    max_lookahead_samples: int = 0
    real_channels: int = 0
    statistical_blocks: int = 1
    retains_covariance: bool = False
    state_bytes_per_trajectory: int = 0
    state_bytes_per_point: int = 0
    host_state_bytes_per_trajectory: int = 0
    host_state_bytes_per_point: int = 0
    sampling_stride: int | None = None
    fan_in: int = 0
    fan_out: int = 0
    input_modes: tuple[int, ...] = ()
    selected_modes: tuple[int, ...] = ()
    output_modes: tuple[int, ...] = ()
    input_dtype: str = ""
    output_dtype: str | None = None
    planned_samples: int = 0
    output_samples: int = 0
    anchor_lag_samples: int = 0
    input_channel_names: tuple[str, ...] = ()
    input_units: tuple[str, ...] = ()
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    retains_history: bool = False
    max_history_samples: int = 0
    history_samples: int = 0
    sample_dt: float | None = None
    #: Whether the consumer declares an exact, portable snapshot of its
    #: cross-chunk state (``TimeConsumerCapabilities.supports_restore``). A
    #: time-level resume needs it on every time-phase node of the job.
    supports_restore: bool = False
    #: Resolved reduction description of one time-phase node
    #: (``qphase_sde.contracts.reduction.ReductionSpec.to_dict()``), or
    #: ``None`` when the plugin provides none. Resolved from declarations and
    #: the resolved input schema only: resolving it allocates nothing and
    #: compiles nothing.
    reduction: dict[str, Any] | None = None

    @property
    def label(self) -> str:
        """Analyser instance label of this node."""
        return self.analyser

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible phase metadata."""
        return {
            "node_id": self.node_id,
            "analyser": self.analyser,
            "phase": self.phase,
            "consumes_record": self.consumes_record,
            "time_streaming": self.time_streaming,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "published": list(self.published),
            "max_lookahead_samples": self.max_lookahead_samples,
            "real_channels": self.real_channels,
            "statistical_blocks": self.statistical_blocks,
            "retains_covariance": self.retains_covariance,
            "state_bytes_per_trajectory": self.state_bytes_per_trajectory,
            "state_bytes_per_point": self.state_bytes_per_point,
            "host_state_bytes_per_trajectory": self.host_state_bytes_per_trajectory,
            "host_state_bytes_per_point": self.host_state_bytes_per_point,
            "sampling_stride": self.sampling_stride,
            "fan_in": self.fan_in,
            "fan_out": self.fan_out,
            "input_modes": list(self.input_modes),
            "selected_modes": list(self.selected_modes),
            "output_modes": list(self.output_modes),
            "input_dtype": self.input_dtype,
            "output_dtype": self.output_dtype,
            "planned_samples": self.planned_samples,
            "output_samples": self.output_samples,
            "anchor_lag_samples": self.anchor_lag_samples,
            "input_channel_names": list(self.input_channel_names),
            "input_units": list(self.input_units),
            "channel_names": list(self.channel_names),
            "units": list(self.units),
            "retains_history": self.retains_history,
            "max_history_samples": self.max_history_samples,
            "history_samples": self.history_samples,
            "sample_dt": self.sample_dt,
            "supports_restore": self.supports_restore,
            "reduction": None if self.reduction is None else dict(self.reduction),
        }


@dataclass(frozen=True)
class TimeScope:
    """Phases, blockers and bounded-state facts of one product graph."""

    phases: tuple[NodePhase, ...]
    chunk_nodes: frozenset[str]
    time_reduction_nodes: frozenset[str]
    trajectory_reduction_nodes: frozenset[str]
    scan_finalize_nodes: frozenset[str]
    record_consumers: tuple[str, ...]
    published_chunk_products: tuple[tuple[str, str], ...]
    blockers: tuple[TimeBlocker, ...]
    max_lookahead_samples: int
    statistical_blocks: int
    chunk_real_channels: int
    statistics_channels: int
    retains_covariance: bool
    state_bytes_per_trajectory: int
    state_bytes_per_point: int
    host_state_bytes_per_trajectory: int = 0
    host_state_bytes_per_point: int = 0
    retaining_nodes: tuple[str, ...] = ()
    history_rows_per_point: int = 0
    history_tail_channels_per_point: int = 0
    history_channel_rows_per_point: int = 0

    @property
    def time_nodes(self) -> frozenset[str]:
        """Nodes that consume the record or a chunk-local product."""
        return frozenset(self.chunk_nodes) | frozenset(self.time_reduction_nodes)

    def phase_of(self, node_id: str) -> str | None:
        """Return the phase assigned to one node id."""
        for node in self.phases:
            if node.node_id == node_id:
                return node.phase
        return None

    def node_phase(self, node_id: str) -> NodePhase | None:
        """Return the full resolved phase record of one node."""
        for node in self.phases:
            if node.node_id == node_id:
                return node
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible scope metadata."""
        return {
            "nodes": [node.to_dict() for node in self.phases],
            "chunk_nodes": sorted(self.chunk_nodes),
            "time_reduction_nodes": sorted(self.time_reduction_nodes),
            "trajectory_reduction_nodes": sorted(self.trajectory_reduction_nodes),
            "scan_finalize_nodes": sorted(self.scan_finalize_nodes),
            "record_consumers": list(self.record_consumers),
            "blockers": [blocker.to_dict() for blocker in self.blockers],
            "max_lookahead_samples": self.max_lookahead_samples,
            "statistical_blocks": self.statistical_blocks,
            "chunk_real_channels": self.chunk_real_channels,
            "statistics_channels": self.statistics_channels,
            "retains_covariance": self.retains_covariance,
            "state_bytes_per_trajectory": self.state_bytes_per_trajectory,
            "state_bytes_per_point": self.state_bytes_per_point,
            "host_state_bytes_per_trajectory": self.host_state_bytes_per_trajectory,
            "host_state_bytes_per_point": self.host_state_bytes_per_point,
            "retaining_nodes": list(self.retaining_nodes),
            "history_rows_per_point": self.history_rows_per_point,
        }


@dataclass(frozen=True)
class _StreamFact:
    """Channel/sample facts of the time stream one node emits."""

    modes: tuple[int, ...]
    dtype: str
    planned_samples: int
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()


def _select_modes(
    analyser: Any, incoming: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Resolve the consumer's selected modes and their columns in the stream.

    The configured ``modes`` are the analyser's channel selection. An analyser
    whose *time consumer* reads a different selection states it through
    ``time_streaming_modes()``: ``None`` there means "every incoming channel"
    (a reduction whose readout matrices contract the whole recorded mode
    vector), a sequence names the physical modes. Without the hook the
    configured ``modes`` decide, which is the common case.
    """
    provider = getattr(analyser, "time_streaming_modes", None)
    if callable(provider):
        configured = provider()
    else:
        configured = getattr(getattr(analyser, "config", None), "modes", None)
    if configured is None:
        return incoming, tuple(range(len(incoming)))
    selected = tuple(int(mode) for mode in configured)
    if not incoming:
        return selected, tuple(range(len(selected)))
    mapping = {mode: column for column, mode in enumerate(incoming)}
    missing = [mode for mode in selected if mode not in mapping]
    if missing:
        raise ValueError(
            f"reads modes {missing} that the incoming stream modes "
            f"{list(incoming)} do not cover"
        )
    return selected, tuple(mapping[mode] for mode in selected)


def typed_time_scope(
    graph: Any,
    analysers: dict[str, Any],
    *,
    analysis_stride: int,
    sample_dt: float | None = None,
    observers_present: bool = False,
    observers: Mapping[str, Any] | None = None,
    job: str | None = None,
    record_modes: tuple[int, ...] | None = None,
    record_dtype: str = "complex128",
    n_traj: int = 1,
    sample_t0: float = 0.0,
    planned_samples: int | None = None,
) -> TimeScope:
    """Assign every graph node to a time phase and report blocking facts.

    The function never raises for an unsupported graph: a node that cannot run
    in a time phase becomes a :class:`~.plans.TimeBlocker` so that ``required``
    can fail with a located chain and ``auto`` can fall back, both before any
    allocation. Capabilities and declarations decide everything; no branch of
    this analysis looks at an analyser's name.

    ``record_modes``/``record_dtype``/``planned_samples`` describe the analysis
    record the graph starts from. With them the scope resolves each node's
    *final* declaration against its actual input schema and propagates the
    channel count, dtype, anchor lag and channel metadata along transform edges,
    so the plan and the execution agree on what every node receives.
    """
    record = tuple(int(mode) for mode in (record_modes or ()))
    planned = 0 if planned_samples is None else int(planned_samples)
    by_id = {node.node_id: node for node in graph.nodes}
    predecessors: dict[str, set[str]] = {node_id: set() for node_id in by_id}
    successors: dict[str, set[str]] = {node_id: set() for node_id in by_id}
    for edge in graph.edges:
        predecessors[edge.consumer].add(edge.producer)
        successors[edge.producer].add(edge.consumer)
    record_consumers = {
        binding.consumer
        for binding in graph.external_inputs
        if binding.product == "trajectories"
    }
    sources = _requirement_sources(graph)
    published: dict[str, set[str]] = {node_id: set() for node_id in by_id}
    for node in graph.nodes:
        published[node.node_id].update(node.publish_outputs)
    for node_id, names in graph.terminal_outputs().items():
        published[node_id].update(names)

    blockers: list[TimeBlocker] = []
    phases: dict[str, str] = {}
    facts: dict[str, NodePhase] = {}

    def block(
        code: str,
        reason: str,
        *,
        node: Any | None = None,
        products: tuple[str, ...] = (),
        missing: str = "",
        required: str = "",
        available: str = "",
        remedy: str = "",
    ) -> None:
        blockers.append(
            TimeBlocker(
                code=code,
                reason=reason,
                job=job,
                node_id=None if node is None else node.node_id,
                label=(
                    None if node is None else node.node_id.removeprefix("analyser.")
                ),
                products=products,
                blocked_axis="time",
                missing_capability=missing,
                required=required,
                available=available,
                remedy=remedy,
            )
        )

    observer_declarations = observer_streaming_declarations(observers)
    # An observer that is configured but whose declaration was not handed over
    # is treated as one that may end the batch at any check: assuming less
    # would let an early stop truncate a length-dependent segmentation.
    observer_early_stop = (
        bool(observers_present)
        if observers is None
        else any(
            declaration.can_end_batch_early for _, declaration in observer_declarations
        )
    )
    for observer_name, observer_declaration in observer_declarations:
        if observer_declaration.streaming_capable:
            continue
        block(
            "unbounded_observer_state",
            (
                f"observer {observer_name!r} does not declare a bounded state, "
                "so the working set of a time-streamed run cannot be bounded"
            ),
            products=(),
            missing="bounded_observer_state",
            required=(
                "an observer that declares a state and payload bounded in the "
                "number of checks"
            ),
            available=(f"observer {observer_name!r}: {observer_declaration.to_dict()}"),
            remedy=(
                "declare Observer.streaming_declaration() with a bounded state, "
                'or set time_streaming: "off" for the materialized reference path'
            ),
        )

    streams: dict[str, _StreamFact] = {}
    for node in graph.topological_order():
        label = node.node_id.removeprefix("analyser.")
        analyser = analysers.get(label)
        capabilities = (
            _analyzer_capabilities(analyser) if analyser is not None else None
        )
        declaration = None if capabilities is None else capabilities.time_streaming
        dep_phases = {
            dep: phases[dep] for dep in predecessors[node.node_id] if dep in phases
        }
        chunk_deps = {dep for dep, phase in dep_phases.items() if phase == CHUNK}
        statistics_deps = {
            dep
            for dep, phase in dep_phases.items()
            if phase in {TIME_REDUCTION, TRAJECTORY_REDUCTION}
        }
        consumes_record = node.node_id in record_consumers or bool(chunk_deps)
        if consumes_record:
            has_series_output = any(
                output.kind is DataKind.TIME_SERIES for output in node.outputs
            )
            phases[node.node_id] = CHUNK if has_series_output else TIME_REDUCTION
        elif statistics_deps:
            phases[node.node_id] = (
                TRAJECTORY_REDUCTION
                if _has_reducer(analyser, capabilities)
                else SCAN_FINALIZE
            )
        else:
            phases[node.node_id] = SCAN_FINALIZE

        if chunk_deps:
            producer_id = sorted(chunk_deps)[0]
            incoming = streams.get(producer_id, _StreamFact((), record_dtype, planned))
        else:
            incoming = _StreamFact(record, record_dtype, planned)
        schema = TimeStreamingInputSchema(
            label=label,
            modes=incoming.modes,
            channels=len(incoming.modes),
            dtype=incoming.dtype,
            n_traj=int(n_traj),
            dt=0.0 if sample_dt is None else float(sample_dt),
            t0=float(sample_t0),
            planned_samples=int(incoming.planned_samples),
            record_modes=record,
            record_channels=len(record),
            channel_names=incoming.channel_names,
            units=incoming.units,
        )

        # Both halves of the time contract are required: the declaration alone
        # is not a capability and neither is an implementation alone. The
        # declaration is resolved against the actual input schema so a
        # schema-dependent declaration (``modes=None``) is sized from the stream
        # the node really receives, and the final layer is checked again.
        support = None
        contract_error: str | None = None
        if analyser is not None and capabilities is not None:
            try:
                support = time_consumer_support(analyser, label=label, schema=schema)
            except TimeConsumerContractError as error:
                contract_error = str(error)
        streamable = support is not None
        if support is not None:
            declaration = support.declaration
            capabilities = support.capabilities
        selected_modes: tuple[int, ...] = ()
        selected_columns: tuple[int, ...] = ()
        if consumes_record:
            try:
                selected_modes, selected_columns = _select_modes(
                    analyser, incoming.modes
                )
            except ValueError as error:
                block(
                    "channel_contract_mismatch",
                    str(error),
                    node=node,
                    products=tuple(output.name for output in node.outputs),
                    missing="declared_product_contract",
                    required="the analyser's modes within the incoming stream modes",
                    available=f"incoming modes {list(incoming.modes)}",
                    remedy=(
                        "select modes the incoming stream carries, or run the "
                        "materialized reference path"
                    ),
                )
                selected_modes = tuple(
                    int(m)
                    for m in getattr(getattr(analyser, "config", None), "modes", ())
                    or ()
                )
        del selected_columns

        output_modes: tuple[int, ...] = ()
        output_dtype: str | None = None
        output_samples = incoming.planned_samples
        anchor_lag = 0
        output_names_channels: tuple[str, ...] = ()
        output_units: tuple[str, ...] = ()
        if support is not None and phases[node.node_id] == CHUNK:
            resolved = support.declaration
            declared_channels = int(resolved.real_channels)
            if resolved.output_modes:
                output_modes = tuple(int(mode) for mode in resolved.output_modes)
                if declared_channels and len(output_modes) != declared_channels:
                    block(
                        "transform_output_channel_mismatch",
                        f"declares real_channels={declared_channels} but "
                        f"output_modes={list(output_modes)}; the channel count "
                        "and the channel labels must agree",
                        node=node,
                        products=tuple(o.name for o in node.outputs),
                        missing="declared_product_contract",
                        required="one output mode label per output channel",
                        available=(
                            f"real_channels={declared_channels}, "
                            f"{len(output_modes)} output_modes"
                        ),
                        remedy="declare one output mode label per channel",
                    )
            elif declared_channels == len(incoming.modes):
                output_modes = incoming.modes
            else:
                output_modes = tuple(range(declared_channels))
            if declared_channels and len(output_modes) != declared_channels:
                if declared_channels < len(output_modes):
                    output_modes = output_modes[:declared_channels]
                else:
                    output_modes = tuple(range(declared_channels))
            output_dtype = resolved.output_dtype or incoming.dtype
            anchor_lag = int(resolved.anchor_lag_samples)
            if incoming.planned_samples > 0:
                if anchor_lag >= incoming.planned_samples:
                    block(
                        "invalid_transform_sample_lag",
                        f"declares anchor_lag_samples={anchor_lag} against a "
                        f"stream of {incoming.planned_samples} samples; the "
                        "transform would emit no anchor at all",
                        node=node,
                        products=tuple(o.name for o in node.outputs),
                        missing="declared_product_contract",
                        required=(f"anchor_lag_samples < {incoming.planned_samples}"),
                        available=f"anchor_lag_samples={anchor_lag}",
                        remedy="reduce the anchor lag or lengthen the record",
                    )
                output_samples = max(0, incoming.planned_samples - anchor_lag)
            else:
                output_samples = 0
            if resolved.channel_names:
                output_names_channels = tuple(resolved.channel_names)
            elif len(incoming.channel_names) == len(output_modes):
                output_names_channels = incoming.channel_names
            if resolved.units:
                output_units = tuple(resolved.units)
            elif len(incoming.units) == len(output_modes):
                output_units = incoming.units
            streams[node.node_id] = _StreamFact(
                modes=output_modes,
                dtype=output_dtype or incoming.dtype,
                planned_samples=output_samples,
                channel_names=output_names_channels,
                units=output_units,
            )

        retains_history = bool(
            support is not None
            and (
                support.capabilities.retains_history
                or int(support.capabilities.max_history_samples) > 0
                or int(support.capabilities.max_lookahead_samples) > 0
            )
        )
        history_capacity = 0
        if retains_history and support is not None:
            history_capacity = 1 + max(
                int(support.capabilities.max_history_samples),
                int(support.capabilities.max_lookahead_samples),
            )

        output_names = tuple(output.name for output in node.outputs)
        facts[node.node_id] = NodePhase(
            node_id=node.node_id,
            analyser=label,
            phase=phases[node.node_id],
            consumes_record=consumes_record,
            time_streaming=streamable,
            inputs=tuple(sorted(sources.get(node.node_id, {}).values())),
            outputs=output_names,
            published=tuple(sorted(published[node.node_id])),
            max_lookahead_samples=(
                0 if declaration is None else declaration.max_lookahead_samples
            ),
            real_channels=0 if declaration is None else declaration.real_channels,
            statistical_blocks=(
                1 if declaration is None else declaration.statistical_blocks
            ),
            retains_covariance=(
                False if declaration is None else declaration.retains_covariance
            ),
            state_bytes_per_trajectory=(
                0 if declaration is None else declaration.state_bytes_per_trajectory
            ),
            state_bytes_per_point=(
                0 if declaration is None else declaration.state_bytes_per_point
            ),
            host_state_bytes_per_trajectory=(
                0
                if declaration is None
                else declaration.host_state_bytes_per_trajectory
            ),
            host_state_bytes_per_point=(
                0 if declaration is None else declaration.host_state_bytes_per_point
            ),
            sampling_stride=(
                None if declaration is None else declaration.sampling_stride
            ),
            fan_in=len(predecessors[node.node_id]),
            fan_out=len(successors[node.node_id]),
            input_modes=incoming.modes,
            selected_modes=selected_modes,
            output_modes=output_modes,
            input_dtype=incoming.dtype,
            output_dtype=output_dtype,
            planned_samples=int(incoming.planned_samples),
            output_samples=int(output_samples),
            anchor_lag_samples=anchor_lag,
            input_channel_names=incoming.channel_names,
            input_units=incoming.units,
            channel_names=output_names_channels,
            units=output_units,
            retains_history=retains_history,
            max_history_samples=(
                0 if support is None else int(support.capabilities.max_history_samples)
            ),
            history_samples=history_capacity,
            sample_dt=None if sample_dt is None else float(sample_dt),
            supports_restore=bool(
                support is not None and support.capabilities.supports_restore
            ),
            reduction=(
                _node_reduction(analyser, schema)
                if support is not None and analyser is not None
                else None
            ),
        )

        if statistics_deps and any(
            output.kind is DataKind.TIME_SERIES for output in node.outputs
        ):
            # A complete trajectory statistic is a finished result; reopening
            # it into a chunked time series would publish a partial stream as
            # if it were the whole record.
            block(
                "chunk_statistics_consumed_by_chunk",
                "consumes a complete trajectory statistic and produces a "
                "time-series product; complete statistics cannot be re-opened "
                "into a chunk stream",
                node=node,
                products=output_names,
                missing="consumer_of_complete_statistics",
                required="a trajectory or scan phase consumer",
                available="a time-series output fed by a complete statistic",
                remedy="emit a statistics product or run the materialized path",
            )
        if not consumes_record:
            continue

        # -- capability gate -------------------------------------------------
        if support is not None and bool(
            support.capabilities.channels_resolved_at_runtime
        ):
            # A declaration that states no channel count cannot size its own
            # accumulators; the bound would silently be a one-channel one.
            block(
                "undeclared_time_streaming_channels",
                "resolves the channels it materializes from the recorded "
                "signal at run time, so the declaration cannot state the size "
                "of its bounded state and the plan cannot size it",
                node=node,
                products=output_names,
                missing="declared_channel_count",
                required="a declaration whose real_channels matches the modes it reads",
                available=(
                    f"real_channels={support.declaration.real_channels}, "
                    "state_bytes_per_trajectory="
                    f"{support.declaration.state_bytes_per_trajectory}"
                ),
                remedy=(
                    "configure the analyser's modes explicitly so its bounded "
                    "state is declarable, or run the materialized reference path"
                ),
            )
            continue
        if not streamable:
            materialized_axis = bool(
                capabilities is not None
                and capabilities.requires_materialized_time_axis
            )
            block(
                (
                    "time_consumer_contract_mismatch"
                    if contract_error is not None
                    else "materialized_time_axis"
                    if materialized_axis
                    else "no_time_streaming"
                ),
                (
                    contract_error
                    if contract_error is not None
                    else "requires the whole materialized time axis, so it has no "
                    "bounded chunk path"
                    if materialized_axis
                    else "does not support incremental time-chunk consumption"
                ),
                node=node,
                products=output_names,
                missing=(
                    "time_consumer_implementation"
                    if contract_error is not None
                    else "bounded_time_axis_processing"
                    if materialized_axis
                    else "supports_time_streaming"
                ),
                required=("an analyser that declares a bounded time-chunk contract"),
                available=(
                    contract_error
                    if contract_error is not None
                    else "the analyser declares no time streaming contract"
                ),
                remedy=(
                    "implement the TimeConsumer contract the declaration "
                    "promises, or drop the declaration and run the materialized "
                    "reference path"
                    if contract_error is not None
                    else 'use time_streaming: auto or "off" to run the materialized '
                    "reference path within budget, or select an analyser with a "
                    "time-streaming implementation"
                ),
            )
            continue

        # -- topology gate ---------------------------------------------------
        if len(node.outputs) > 1:
            block(
                "multi_output_time_topology",
                f"declares {len(node.outputs)} outputs; the V1 time phase "
                "consumes one product per node",
                node=node,
                products=output_names,
                missing="single_output_time_consumer",
                required="one output product per time-phase node",
                available=f"{len(node.outputs)} declared outputs",
                remedy=(
                    "split the node into one analyser per published product or "
                    "run the materialized path"
                ),
            )
        time_inputs = len(chunk_deps) + (1 if node.node_id in record_consumers else 0)
        if time_inputs > 1:
            block(
                "multi_input_time_topology",
                f"consumes {time_inputs} time-varying inputs; the V1 time phase "
                "delivers one ordered chunk stream per node",
                node=node,
                products=output_names,
                missing="single_input_time_consumer",
                required="one time-varying input per time-phase node",
                available=f"{time_inputs} time-varying inputs",
                remedy=(
                    "fuse the branches into one transform or run the materialized path"
                ),
            )
        aligned = [
            requirement.name
            for requirement in node.requirements
            if requirement.align_with is not None
        ]
        if aligned:
            block(
                "aligned_time_inputs_unsupported",
                f"aligns sibling requirement(s) {aligned} elementwise; chunked "
                "time inputs cannot be aligned across separate producers",
                node=node,
                products=output_names,
                missing="single_input_time_consumer",
                required="time inputs that share one ordered chunk stream",
                available=f"aligned sibling inputs {aligned}",
                remedy=("bind one time input per node or run the materialized path"),
            )
        if declaration is not None:
            if declaration.sampling_stride is not None and int(
                declaration.sampling_stride
            ) != int(analysis_stride):
                block(
                    "misaligned_time_axis",
                    "declares sampling_stride "
                    f"{declaration.sampling_stride} but the job samples the root "
                    f"analysis signal every {analysis_stride} integration step",
                    node=node,
                    products=output_names,
                    missing="single_analysis_sampling_grid",
                    required=f"sampling_stride == analysis_stride ({analysis_stride})",
                    available=f"sampling_stride {declaration.sampling_stride}",
                    remedy=(
                        "set analysis_stride to the declared stride, or run the "
                        "materialized path; V1 plans one analysis sampling grid"
                    ),
                )
            override_dt = _analyser_dt_override(analyser)
            if (
                override_dt is not None
                and sample_dt is not None
                and not math.isclose(override_dt, sample_dt, rel_tol=1e-12, abs_tol=0.0)
            ):
                block(
                    "misaligned_time_axis",
                    f"declares its own sample dt={override_dt:g} against the "
                    f"shared analysis grid dt={sample_dt:g}; the two time axes "
                    "cannot be aligned chunk by chunk",
                    node=node,
                    products=output_names,
                    missing="single_analysis_sampling_grid",
                    required=f"sample dt == {sample_dt:g}",
                    available=f"sample dt {override_dt:g}",
                    remedy=(
                        "drop the analyser dt override or run the materialized path"
                    ),
                )
            if declaration.requires_known_length and observer_early_stop:
                block(
                    "unknown_length_with_early_stop",
                    "segments its statistics by the final record length, but a "
                    "configured observer may end the run early",
                    node=node,
                    products=output_names,
                    missing="length_independent_segmentation",
                    required="a segmentation that does not depend on the final length",
                    available="an observer that can stop the batch early",
                    remedy=(
                        "remove the observer, disable the early stop, or run the "
                        "materialized path"
                    ),
                )

        # -- declaration/requirement consistency (real channel contracts) -----
        for edge in graph.edges:
            if edge.consumer != node.node_id:
                continue
            producer = by_id.get(edge.producer)
            requirement = next(
                (item for item in node.requirements if item.name == edge.requirement),
                None,
            )
            if producer is None or requirement is None:
                continue
            declared = next(
                (item for item in producer.outputs if item.name == edge.product),
                None,
            )
            if declared is None:
                continue
            mismatch = _contract_mismatch(declared, requirement)
            if mismatch is None:
                continue
            product, detail = mismatch
            block(
                "channel_contract_mismatch",
                detail,
                node=node,
                products=(product,),
                missing="declared_product_contract",
                required=detail,
                available=(
                    f"{edge.producer}:{edge.product} declares "
                    f"kind={declared.kind.value}, quantity={declared.quantity!r}, "
                    f"fields={list(declared.fields)}"
                ),
                remedy=(
                    "declare the real channel names, units and valid-length field "
                    "on the producing transform, or run the materialized path"
                ),
            )

        # -- chunk-local liveness --------------------------------------------

    chunk_nodes = frozenset(
        node_id for node_id, phase in phases.items() if phase == CHUNK
    )
    time_reduction_nodes = frozenset(
        node_id for node_id, phase in phases.items() if phase == TIME_REDUCTION
    )
    trajectory_reduction_nodes = frozenset(
        node_id for node_id, phase in phases.items() if phase == TRAJECTORY_REDUCTION
    )
    scan_finalize_nodes = frozenset(
        node_id for node_id, phase in phases.items() if phase == SCAN_FINALIZE
    )
    published_chunk_products = tuple(
        (node_id, name)
        for node_id in sorted(chunk_nodes)
        for name in sorted(published[node_id])
    )
    if not (chunk_nodes or time_reduction_nodes):
        blockers.append(
            TimeBlocker(
                code="no_time_consumer",
                reason=(
                    "the plan has no analyser that consumes the trajectory "
                    "record or a chunk-local product"
                ),
                job=job,
                blocked_axis="time",
                missing_capability="time_phase_consumer",
                required="at least one analyser that consumes the record along time",
                available="analysers that only read completed products, or none",
                remedy=(
                    "time streaming needs a time-phase consumer; an observer-only "
                    "or trajectory-output job runs the materialized path"
                ),
            )
        )
    ordered = tuple(facts[node.node_id] for node in graph.nodes)
    retaining = tuple(
        node
        for node in ordered
        if node.phase in {CHUNK, TIME_REDUCTION} and node.history_samples > 0
    )

    def _history_channels(node: NodePhase) -> int:
        if node.selected_modes:
            return len(node.selected_modes)
        if node.real_channels:
            return int(node.real_channels)
        return 1

    return TimeScope(
        phases=ordered,
        chunk_nodes=chunk_nodes,
        time_reduction_nodes=time_reduction_nodes,
        trajectory_reduction_nodes=trajectory_reduction_nodes,
        scan_finalize_nodes=scan_finalize_nodes,
        record_consumers=tuple(sorted(record_consumers)),
        published_chunk_products=published_chunk_products,
        blockers=tuple(blockers),
        max_lookahead_samples=max(
            (node.max_lookahead_samples for node in ordered), default=0
        ),
        statistical_blocks=max(
            (node.statistical_blocks for node in ordered), default=1
        ),
        chunk_real_channels=sum(
            node.real_channels for node in ordered if node.phase == CHUNK
        ),
        statistics_channels=max(
            (
                node.real_channels
                for node in ordered
                if node.phase in {TIME_REDUCTION, TRAJECTORY_REDUCTION}
            ),
            default=0,
        ),
        retains_covariance=any(node.retains_covariance for node in ordered),
        state_bytes_per_trajectory=sum(
            node.state_bytes_per_trajectory
            for node in ordered
            if node.phase in {CHUNK, TIME_REDUCTION}
        ),
        state_bytes_per_point=sum(
            node.state_bytes_per_point
            for node in ordered
            if node.phase in {TIME_REDUCTION, TRAJECTORY_REDUCTION}
        ),
        host_state_bytes_per_trajectory=sum(
            node.host_state_bytes_per_trajectory
            for node in ordered
            if node.phase in {CHUNK, TIME_REDUCTION}
        ),
        host_state_bytes_per_point=sum(
            node.host_state_bytes_per_point
            for node in ordered
            if node.phase in {TIME_REDUCTION, TRAJECTORY_REDUCTION}
        ),
        retaining_nodes=tuple(sorted(node.node_id for node in retaining)),
        history_rows_per_point=sum(node.history_samples for node in retaining),
        history_tail_channels_per_point=sum(
            _history_channels(node) for node in retaining
        ),
        history_channel_rows_per_point=sum(
            node.history_samples * _history_channels(node) for node in retaining
        ),
    )


def resolve_time_plan(
    *,
    requested: str,
    schedule: SamplingSchedule,
    chunk_steps: int,
    total_steps: int,
    scope: TimeScope | None,
    analysers_present: bool,
    adaptive: bool,
    trajectory_output_published: bool,
    writer_available: bool,
    writer_provider: str,
    writer_reason: str = "",
    observer_declarations: tuple[tuple[str, ObserverStreamingDeclaration], ...] = (),
    job: str | None = None,
) -> TimePlan:
    """Resolve the time policy of one job into a :class:`~.plans.TimePlan`.

    ``required`` raises :class:`~.plans.SDEMemoryPlanningError` when the
    resolved strategy is not time-streamed — before anything is allocated.
    ``auto`` records the blockers and resolves to the materialized reference
    path; ``off`` never streams and records no blocker, because the user asked
    for the materialized path explicitly.
    """
    if requested not in {"off", "auto", "required"}:
        raise ValueError(
            f"time_streaming must be 'off', 'auto' or 'required', got {requested!r}"
        )
    blockers: list[TimeBlocker] = []
    if requested != "off":
        if scope is not None:
            blockers.extend(scope.blockers)
        elif analysers_present:
            blockers.append(
                TimeBlocker(
                    code="no_frozen_graph",
                    reason=(
                        "the analyser product graph is not compiler-frozen, so "
                        "the time phases of the analysers cannot be checked"
                    ),
                    job=job,
                    blocked_axis="time",
                    missing_capability="frozen_product_graph",
                    required="a compiler-frozen ProductGraph for the job",
                    available="no ProductGraph supplied to the planner",
                    remedy=(
                        "run the job through the qphase compiler so the analyser "
                        "graph is validated up front, or set time_streaming: "
                        '"off"'
                    ),
                )
            )
        else:
            # No analyser consumes the record along time. An observer-only job
            # can still stream when every configured observer declares a state
            # and payload bounded in the number of checks: the record is then
            # advanced chunk by chunk and discarded, and only the observer's
            # small products are kept. Without such a declaration there is
            # nothing whose boundedness can be planned.
            unbounded = [
                name
                for name, declaration in observer_declarations
                if not declaration.streaming_capable
            ]
            if unbounded:
                blockers.append(
                    TimeBlocker(
                        code="unbounded_observer_state",
                        reason=(
                            "the job configures no analyser, and observer(s) "
                            f"{sorted(unbounded)!r} do not declare a state "
                            "bounded in the number of checks"
                        ),
                        job=job,
                        blocked_axis="time",
                        missing_capability="bounded_observer_state",
                        required=(
                            "observers whose state and payload stay bounded, or "
                            "an analyser that consumes the record along time"
                        ),
                        available=(
                            f"observers {sorted(unbounded)!r} without a bounded "
                            "state declaration"
                        ),
                        remedy=(
                            "declare Observer.streaming_declaration(), or set "
                            'time_streaming: "off" for the materialized '
                            "reference path"
                        ),
                    )
                )
            elif not observer_declarations:
                blockers.append(
                    TimeBlocker(
                        code="no_time_consumer",
                        reason=(
                            "the job configures no analyser and no observer: "
                            "nothing consumes the record along time, so there is "
                            "no time-phase consumer to plan"
                        ),
                        job=job,
                        blocked_axis="time",
                        missing_capability="time_phase_consumer",
                        required=(
                            "at least one analyser that consumes the record along "
                            "time, or an observer with a bounded state declaration"
                        ),
                        available="trajectory_output only",
                        remedy=(
                            "add an analyser whose declaration supports time "
                            'streaming, or set time_streaming: "off" for the '
                            "materialized reference path"
                        ),
                    )
                )
        if adaptive:
            blockers.append(
                TimeBlocker(
                    code="adaptive_stepping",
                    reason=(
                        "adaptive stepping shares one error-controlled time grid "
                        "across the fused ensemble; its step sequence depends on "
                        "the whole record and cannot be cut into fixed chunks"
                    ),
                    job=job,
                    blocked_axis="time",
                    missing_capability="fixed_step_grid",
                    required="a fixed integration step grid for time chunking",
                    available="an adaptive integrator",
                    remedy=(
                        "disable adaptive stepping (V1 never converts an adaptive "
                        'scheme to a fixed step), or keep time_streaming: "off"'
                    ),
                )
            )
        if trajectory_output_published and not writer_available:
            blockers.append(
                TimeBlocker(
                    code="missing_incremental_writer",
                    reason=(
                        "the job publishes the trajectory record, which needs a "
                        "storage provider that accepts samples while the job runs"
                    ),
                    job=job,
                    products=("trajectories",),
                    blocked_axis="time",
                    missing_capability="incremental_write",
                    required="a production-ready incremental writer",
                    available=(
                        f"storage provider {writer_provider!r}: "
                        f"{writer_reason or 'no incremental write capability'}"
                    ),
                    remedy=(
                        "set trajectory_output: null and keep the bounded "
                        "statistics, or run time_streaming: auto on the "
                        "materialized path if the record fits the budget"
                    ),
                )
            )
        for node_id, product in () if scope is None else scope.published_chunk_products:
            if writer_available:
                continue
            blockers.append(
                TimeBlocker(
                    code="missing_incremental_writer",
                    reason=(
                        f"the transform {node_id!r} publishes its chunk-local "
                        f"product {product!r}, which needs a storage provider "
                        "that accepts samples while the job runs"
                    ),
                    job=job,
                    node_id=node_id,
                    label=node_id.removeprefix("analyser."),
                    products=(product,),
                    blocked_axis="time",
                    missing_capability="incremental_write",
                    required="a production-ready incremental writer",
                    available=(
                        f"storage provider {writer_provider!r}: "
                        f"{writer_reason or 'no incremental write capability'}"
                    ),
                    remedy=(
                        "do not publish the intermediate transform output, or "
                        "run on the materialized path within budget"
                    ),
                )
            )

    strategy = (
        "time_streamed" if requested != "off" and not blockers else "materialized"
    )
    if requested == "required" and strategy != "time_streamed":
        detail = "; ".join(blocker.describe() for blocker in blockers) or (
            "no time-phase consumer is available"
        )
        raise SDEMemoryPlanningError(
            "time_streaming='required' cannot be satisfied: " + detail
        )

    chunk_profile = _chunk_profile(schedule, total_steps, chunk_steps)
    max_chunk_samples = chunk_profile["max_analysis"]
    # The per-trajectory record buffer holds one chunk of samples when the run
    # is time-streamed and the whole record when it is materialized.
    record_samples = (
        max_chunk_samples if strategy == "time_streamed" else schedule.analysis_count
    )
    return TimePlan(
        requested=requested,
        strategy=strategy,
        blockers=tuple(blockers),
        chunk_steps=int(chunk_steps),
        time_chunk_steps=chunk_profile["chunk_steps"],
        time_chunk_count=chunk_profile["count"],
        last_chunk_steps=chunk_profile["last"],
        integration_call_limit=chunk_profile["count"],
        max_chunk_samples=max_chunk_samples,
        max_chunk_samples_exact=chunk_profile["exact"],
        max_chunk_output_samples=chunk_profile["max_output"],
        analysis_stride=int(schedule.analysis_stride),
        analysis_samples=schedule.analysis_count,
        output_stride=schedule.output_stride,
        output_samples=schedule.output_count,
        max_lag_samples=0 if scope is None else scope.max_lookahead_samples,
        max_delay_steps=(
            0
            if scope is None
            else scope.max_lookahead_samples * int(schedule.analysis_stride)
        ),
        max_delay_chunks=(
            0
            if scope is None or scope.max_lookahead_samples < 1
            else math.ceil(
                scope.max_lookahead_samples
                * int(schedule.analysis_stride)
                / max(1, chunk_profile["chunk_steps"])
            )
            + 1
        ),
        statistical_blocks=1 if scope is None else scope.statistical_blocks,
        record_samples=record_samples,
        record_consumers=() if scope is None else scope.record_consumers,
        chunk_nodes=() if scope is None else tuple(sorted(scope.chunk_nodes)),
        time_reduction_nodes=(
            () if scope is None else tuple(sorted(scope.time_reduction_nodes))
        ),
        trajectory_reduction_nodes=(
            () if scope is None else tuple(sorted(scope.trajectory_reduction_nodes))
        ),
        scan_finalize_nodes=(
            () if scope is None else tuple(sorted(scope.scan_finalize_nodes))
        ),
    )


def _chunk_profile(
    schedule: SamplingSchedule, total_steps: int, chunk_steps: int
) -> dict[str, Any]:
    """Return the chunk geometry of one run without materializing the index."""
    total = int(total_steps)
    step = max(1, int(chunk_steps))
    count = max(0, math.ceil(total / step))
    last = total - step * (count - 1) if count else 0
    exact = count <= _MAX_EXACT_CHUNKS
    max_analysis = 0
    max_output = 0 if schedule.output_stride is not None else None
    if exact:
        for k0, k1 in schedule_chunks(total, step):
            start, stop = schedule.analysis_range(k0, k1)
            max_analysis = max(max_analysis, stop - start)
            output_range = schedule.output_range(k0, k1)
            if output_range is not None:
                max_output = max(max_output or 0, output_range[1] - output_range[0])
    else:
        max_analysis = math.ceil(step / int(schedule.analysis_stride))
        if schedule.output_stride is not None:
            max_output = math.ceil(step / int(schedule.output_stride))
    return {
        "chunk_steps": step,
        "count": count,
        "last": last,
        "exact": exact,
        "max_analysis": max_analysis,
        "max_output": max_output,
    }


def _requirement_sources(graph: Any) -> dict[str, dict[str, str]]:
    """Resolve each requirement's source identity from the frozen graph."""
    sources: dict[str, dict[str, str]] = {}
    for binding in graph.external_inputs:
        sources.setdefault(binding.consumer, {})[binding.requirement] = (
            f"{binding.source}.{binding.product}"
        )
    for edge in graph.edges:
        sources.setdefault(edge.consumer, {})[edge.requirement] = (
            f"analyser.{edge.producer.removeprefix('analyser.')}:{edge.product}"
        )
    return sources


def _node_reduction(analyser: Any, schema: TimeStreamingInputSchema) -> dict[str, Any]:
    """Resolve one node's optional reduction description for the plan (§4.1).

    The description is resolved from declarations and the *resolved input
    schema* of this node, so the planner sees the same facts the runtime
    consumer will see: which implementation the structure allows, why a
    fallback applies, how the channels are grouped, which state layout the fast
    path writes and which scratch it needs. Resolving it allocates nothing,
    compiles nothing and draws no random number.

    A plugin without the optional hook, and a description that cannot be
    resolved against this node's input, both keep the generic streaming
    implementation and say so; neither can fail the plan.

    The fallback description carries the *same* nested shape as a resolved one
    (``execution.implementation``, ``execution.fallback_reason``): a reader that
    looks the implementation up under ``execution`` must never mistake a
    missing field for a selected fast path.
    """
    try:
        description = reduction_support(analyser, schema)
    except Exception as error:  # noqa: BLE001 - reported, never fatal to a plan
        return _fallback_reduction(
            f"description_unavailable:{type(error).__name__}:{error}"
        )
    if description is None:
        return _fallback_reduction("no_reduction_description")
    return description.to_dict()


def _fallback_reduction(reason: str) -> dict[str, Any]:
    """Return the generic fallback description in the resolved shape."""
    return {
        "execution": {
            "implementation": "generic_streaming",
            "fallback_reason": reason,
        },
        "facts": {},
    }


def _has_reducer(analyser: Any, capabilities: Any) -> bool:
    """Whether the analyser declares a trajectory-batch reducer instance."""
    if capabilities is None or not capabilities.supports_trajectory_batching:
        return False
    reducer = getattr(analyser, "reducer", None)
    if callable(reducer):
        return reducer() is not None
    return False


def _analyser_dt_override(analyser: Any) -> float | None:
    """Return an analyser's own sample dt override, if it declares one."""
    value = getattr(getattr(analyser, "config", None), "dt", None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _contract_mismatch(declared: Any, requirement: Any) -> tuple[str, str] | None:
    """Compare one declared output against the requirement that consumes it.

    Catches a transform that drops the real channel contract of a time series
    (channel names/units carried by the quantity and the schema, the
    valid-length field): a consumer requiring real channels or the
    ``valid_length`` field cannot read a declaration that does not carry them.
    """
    if requirement.kind is not None and requirement.kind is not declared.kind:
        return (
            declared.name,
            f"requires kind {requirement.kind.value} but the producer declares "
            f"{declared.kind.value}",
        )
    if requirement.value_domain == "real" and declared.quantity == "field_amplitude":
        return (
            declared.name,
            "requires real sampled channels but the producer declares a complex "
            "field amplitude",
        )
    missing_fields = [
        name for name in requirement.required_fields if name not in declared.fields
    ]
    if missing_fields:
        return (
            declared.name,
            f"requires field(s) {missing_fields} that the producer does not declare",
        )
    return None


def resolve_checkpoint_plan(
    *,
    request: CheckpointRequest,
    time_plan: TimePlan,
    chunk_steps: int,
    total_steps: int,
    rng_capabilities: Any,
    scope: TimeScope | None = None,
    observer_declarations: tuple[tuple[str, ObserverStreamingDeclaration], ...] = (),
    job: str | None = None,
) -> CheckpointPlan:
    """Resolve the resume policy of one job into a :class:`CheckpointPlan`.

    The level is a request, never a preference: an explicit ``batch`` or
    ``time`` request that the system configuration, the backend or a plugin
    cannot honour raises :class:`~.plans.SDEMemoryPlanningError` with the
    located reason and the batch-replay alternative, before anything is
    allocated. There is no silent downgrade to a level the runtime does not
    implement.

    The capability gate of the ``time`` level is §10 of the task book: an exact
    RNG snapshot on the backend, every time-phase consumer declaring an exact
    portable state snapshot, and every observer able to export its own state.
    A backend whose RNG state cannot be exported (CuPy, ``replay_only``) can
    only resume at the batch level, where the stream of the interrupted work
    unit is replayed from the committed batch boundary.
    """
    level = str(request.level)
    resolved_job = job if job is not None else request.job
    recoverability = getattr(rng_capabilities, "recoverability", "unsupported")
    recoverability = str(getattr(recoverability, "value", recoverability))
    algorithm = str(getattr(rng_capabilities, "algorithm", "unknown"))
    phases = () if scope is None else scope.phases
    restorable = tuple(sorted(p.label for p in phases if p.supports_restore))
    not_restorable = tuple(
        sorted(
            phase.label
            for phase in phases
            if phase.phase in {CHUNK, TIME_REDUCTION} and not phase.supports_restore
        )
    )
    observer_exact = all(
        bool(getattr(declaration, "exact_state", False))
        for _, declaration in observer_declarations
    )
    store_enabled = request.store_enabled is True
    if level == "off":
        return CheckpointPlan(
            level="off",
            requested=level,
            work_unit="none",
            time_interval_steps=None,
            chunk_steps=max(1, int(chunk_steps)),
            snapshot_grid=SnapshotGrid(),
            max_redo_steps=0,
            rng_recoverability=recoverability,
            rng_algorithm=algorithm,
            restorable_nodes=restorable,
            observer_exact_state=observer_exact,
            store_enabled=store_enabled,
        )
    prefix = f"job {resolved_job!r}: " if resolved_job else ""
    if not store_enabled:
        raise SDEMemoryPlanningError(
            f"{prefix}engine.sde.checkpoint.level={level!r} requests job "
            "checkpointing, but the shared checkpoint service is disabled "
            "(system.scan_runtime.checkpoint.enabled is false), so no "
            "generation would be committed and a restart would silently redo "
            "the whole job. Set system.scan_runtime.checkpoint.enabled: true "
            "(its retention policy, interval_chunks and keep_on_success stay "
            "the shared settings), or set engine.sde.checkpoint.level: 'off'."
        )
    if not time_plan.streaming:
        raise SDEMemoryPlanningError(
            f"{prefix}engine.sde.checkpoint.level={level!r} is only wired for "
            "the time-streamed driver, whose work unit is one trajectory batch "
            "of one scan tile with a per-chunk time boundary; this job resolved "
            f"to the {time_plan.strategy!r} strategy. Request "
            "time_streaming: required with a streamable analyser set, or set "
            "engine.sde.checkpoint.level: 'off'."
        )
    grid = SnapshotGrid()
    # A batch commit happens when a whole trajectory batch of one scan tile is
    # integrated and merged, so a restart redoes that batch: every step of it.
    max_redo = int(total_steps)
    if level == "time":
        if recoverability != "exact":
            raise SDEMemoryPlanningError(
                f"{prefix}engine.sde.checkpoint.level='time' needs an exact "
                "arbitrary-time-point RNG state snapshot, but backend RNG "
                f"algorithm {algorithm!r} reports recoverability "
                f"{recoverability!r}: it exposes no stable serializable state, "
                "so a mid-batch resume could only replay. Use checkpoint.level: "
                "'batch' (the long-job recovery this backend supports: the "
                "interrupted trajectory batch is replayed from its committed "
                "boundary with the same stream), or select a backend whose RNG "
                "state recoverability is 'exact'."
            )
        if not_restorable:
            raise SDEMemoryPlanningError(
                f"{prefix}engine.sde.checkpoint.level='time' needs every "
                "time-phase consumer to declare an exact portable state "
                f"snapshot, but analyser(s) {sorted(not_restorable)!r} report "
                "capabilities().supports_restore=False. Use checkpoint.level: "
                "'batch', or implement checkpoint/restore (portable host "
                "arrays, complete cross-chunk state) and declare "
                "supports_restore=True."
            )
        if not observer_exact:
            refusing = sorted(
                name
                for name, declaration in observer_declarations
                if not bool(getattr(declaration, "exact_state", False))
            )
            raise SDEMemoryPlanningError(
                f"{prefix}engine.sde.checkpoint.level='time' needs every "
                "observer to export its run state, but observer(s) "
                f"{refusing!r} do not declare "
                "ObserverStreamingDeclaration.exact_state=True. Use "
                "checkpoint.level: 'batch', or export the observer state."
            )
        grid = _snapshot_grid(
            total_steps=int(total_steps),
            chunk_steps=max(1, int(chunk_steps)),
            interval=request.time_interval_steps,
        )
        max_redo = _max_redo_steps(
            total_steps=int(total_steps),
            chunk_steps=max(1, int(chunk_steps)),
            interval=request.time_interval_steps,
        )
    return CheckpointPlan(
        level=level,
        requested=level,
        work_unit="trajectory_batch" if level == "batch" else "integration_boundary",
        time_interval_steps=request.time_interval_steps,
        chunk_steps=max(1, int(chunk_steps)),
        snapshot_grid=grid,
        max_redo_steps=max_redo,
        rng_recoverability=recoverability,
        rng_algorithm=algorithm,
        restorable_nodes=restorable,
        observer_exact_state=observer_exact,
        store_enabled=store_enabled,
    )


def _snapshot_grid(
    *, total_steps: int, chunk_steps: int, interval: int | None
) -> SnapshotGrid:
    """Safe integration-step boundaries the runtime may snapshot at.

    A safe boundary is the end of an integration chunk: every consumer has
    processed the chunk, every transform has delivered its views and the next
    chunk has not started. The nominal chunk ends of an observer-free run are
    the multiples ``k * C`` of the chunk size up to ``N``; the final one is not
    a snapshot point (the trajectory batch is complete there and commits at the
    batch level instead), so the stream stops one chunk end earlier.

    Those ends are then aligned *upward* to ``interval`` integration steps (the
    first chunk end at or after the previous snapshot plus the interval), which
    is what bounds the redo work. Alignment of an arithmetic progression is
    again an arithmetic progression: every boundary is a multiple of
    ``ceil(I / C) * C``. The plan therefore stores four numbers instead of
    expanding a boundary per chunk end — a fifty-million-step job with
    one-step chunks keeps its plan at a fixed size.
    """
    total = max(0, int(total_steps))
    step = max(1, int(chunk_steps))
    # Multiples of ``step`` that are chunk ends of the run; a run shorter than
    # one chunk ends at ``total`` itself, which is the batch commit, not a
    # snapshot.
    ends = total // step
    if ends <= 0:
        return SnapshotGrid()
    if total % step == 0:
        ends -= 1
    if ends <= 0:
        return SnapshotGrid()
    stride = step if interval is None else -(-int(interval) // step) * step
    count = (ends * step) // stride
    if count <= 0:
        return SnapshotGrid()
    return SnapshotGrid(
        first=stride, stride=stride, count=count, last=count * stride
    )


def _max_redo_steps(*, total_steps: int, chunk_steps: int, interval: int | None) -> int:
    """Largest number of integration steps a restart may have to redo.

    The runtime snapshots at the *first safe boundary at least* ``I`` steps
    after the previous snapshot; that boundary is at most ``I + C - 1`` steps
    away, because a safe boundary is a chunk end and consecutive chunk ends are
    never more than ``C`` apart. Observer checks and the state-norm guard only
    *shorten* a chunk, so they move a safe boundary earlier and never push the
    next snapshot further away: the bound holds for the executed grid, not only
    for the nominal one. Without a requested interval every safe boundary may
    snapshot, so ``C`` bounds the redo; either way the redo cannot exceed the
    record itself.
    """
    total = max(0, int(total_steps))
    if total == 0:
        return 0
    step = max(1, int(chunk_steps))
    if interval is None:
        return min(total, step)
    return min(total, max(1, int(interval)) + step - 1)
