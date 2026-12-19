"""Compiled time consumers and the time-streamed execution driver.

The planner decides *whether* a job streams and which nodes are time-phase
(:mod:`qphase_sde.planning.streaming`). This module is the runtime half: it
compiles the declarations into concrete consumers with their column mappings
once per job, owns the per-point, per-batch consumer states, and drives the
three dimensions of §6.3 — scan tile, trajectory batch, time chunk.

The driver is the streamed analogue of ``runtime.typed_execution``: it uses the
same scan-tile and trajectory-batch partitioning, the same RNG group seeds and
the same typed product assembly, and differs only where the trajectory record
would have been materialized. Instead of the record, each integration call hands
its samples to the compiled consumers, whose finalized products feed the
existing trajectory reducers.

The driver is also the checkpoint driver of §10 (see :mod:`qphase_sde.runtime.
resume`): its work unit is one trajectory batch of one scan tile, and with
``checkpoint.level: time`` it additionally snapshots at the safe integration
boundaries the plan lists. The committed state lives in the job's
:class:`~qphase.core.checkpoint.CheckpointStore`; a restarted job reads the
newest complete generation before it integrates anything.

Public API
----------
CompiledTimeConsumer
    One time-phase node compiled to a consumer with its column mapping.
TimeConsumerSchedule
    The per-point consumer states of one tile/batch and their lifecycle,
    including their checkpoint/restore round trip.
compile_time_consumers
    Compile every time-phase node of a frozen graph.
run_streamed_job
    Run a resolved time-streamed plan end to end, resuming from a committed
    generation when there is one, and assemble its bundle.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from qphase.backend.xputil import convert_to_numpy
from qphase.data import concat_datasets, stack_datasets

from qphase_sde.contracts.analyser import TimeStreamingDeclaration
from qphase_sde.contracts.snapshot import portable_snapshot_payload
from qphase_sde.contracts.streaming import (
    ChunkHistory,
    TileHistory,
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    TimeConsumerContext,
    TimeConsumerSchema,
    TimeStreamingInputSchema,
    TimeTileChunk,
    require_declared_padding,
    time_consumer_support,
)
from qphase_sde.planning import (
    NodePhase,
    SamplingSchedule,
    SDEExecutionPlan,
    StreamedPlanUnavailableError,
    mode_columns,
    recorded_modes,
    resolve_time_grid,
    typed_batch_scope,
)
from qphase_sde.planning.plans import balanced_intervals, batch_intervals
from qphase_sde.planning.streaming import CHUNK, TIME_REDUCTION, typed_time_scope
from qphase_sde.result import SDEDataBundle
from qphase_sde.runtime.graph_surgery import _post_batch_graph
from qphase_sde.runtime.resume import (
    KEY_CURSOR,
    KEY_META,
    KEY_REDUCERS,
    KEY_TILES,
    KEY_TIME,
    SDE_SNAPSHOT_PROTOCOL,
    TILE_KEY_PREFIX,
    SdeCheckpointCorruptError,
    SdeCheckpointError,
    SdeCheckpointIncompatibleError,
    build_snapshot_meta,
    decode_product,
    encode_product,
    scan_grid_payload,
    staged_tile_ref,
    verify_snapshot_meta,
    verify_staged_refs,
)
from qphase_sde.runtime.rng import _rng_group_seed
from qphase_sde.runtime.simulation_loop import run_sde_streamed

_BATCHED_DELIVERY: str | None = None
_TILE_DISPATCH_COUNTS: Counter[str] = Counter()
_POINT_DISPATCH_COUNTS: Counter[str] = Counter()


@contextmanager
def forced_batched_delivery(mode: str | None) -> Iterator[None]:
    """Force the delivery path of eligible root consumers, for tests only.

    ``"point"`` keeps the original per-point schedule even when a consumer
    offers the batched tile entry (used to measure the same-physical-layout
    before/after cost of the dispatch); ``"tile"`` requires the batched entry
    and raises when a node that declares it cannot take it. ``None`` restores
    the automatic selection. No configuration switch is added.
    """
    global _BATCHED_DELIVERY
    if mode not in (None, "point", "tile"):
        raise ValueError(f"unknown forced batched delivery {mode!r}")
    previous = _BATCHED_DELIVERY
    _BATCHED_DELIVERY = mode
    try:
        yield
    finally:
        _BATCHED_DELIVERY = previous


def batched_dispatch_counts() -> dict[str, int]:
    """Return how often each node received a batched tile delivery."""
    return dict(sorted(_TILE_DISPATCH_COUNTS.items()))


def point_dispatch_counts() -> dict[str, int]:
    """Return how often each node received a per-point delivery."""
    return dict(sorted(_POINT_DISPATCH_COUNTS.items()))


def reset_batched_dispatch_counts() -> None:
    """Clear the delivery counters (test helper)."""
    _TILE_DISPATCH_COUNTS.clear()
    _POINT_DISPATCH_COUNTS.clear()


@dataclass(frozen=True)
class CompiledTimeConsumer:
    """One time-phase graph node, compiled to a runnable consumer.

    ``columns`` maps the consumer's physical ``modes`` onto the recorded
    columns an integrator call returns. The recording columns and each
    consumer's own channel selection are kept apart, so two consumers of one
    chunk never have to agree on a mode order (§5.1).

    ``predecessor`` is the time-phase node whose chunk feeds this consumer
    (``None`` when it consumes the record itself) and ``successors`` are the
    time-phase nodes that read this node's output, in graph order. Both are
    resolved once per job, so the per-chunk driver never walks the graph.
    """

    node_id: str
    label: str
    output_name: str
    consumer: Any
    declaration: TimeStreamingDeclaration
    capabilities: TimeConsumerCapabilities
    columns: tuple[int, ...]
    modes: tuple[int, ...]
    recorded_channels: int
    predecessor: str | None = None
    successors: tuple[str, ...] = ()
    input_modes: tuple[int, ...] = ()
    input_dtype: str = "complex128"
    planned_samples: int = 0
    input_samples: int = 0
    history_capacity: int = 0
    anchor_lag_samples: int = 0
    output_modes: tuple[int, ...] = ()
    output_dtype: str | None = None
    output_samples: int = 0
    input_channel_names: tuple[str, ...] = ()
    input_units: tuple[str, ...] = ()
    output_channel_names: tuple[str, ...] = ()
    output_units: tuple[str, ...] = ()

    @property
    def needs_own_columns(self) -> bool:
        """Whether this consumer reads a subset of the recorded columns."""
        return self.columns != tuple(range(self.recorded_channels))

    @property
    def is_transform(self) -> bool:
        """Whether this node transforms its input chunk for its successors."""
        return self.capabilities.kind == "transform"


def _node_sample_dt(phase: NodePhase, label: str, sample_dt: float | None) -> float:
    """Sample spacing one node's declaration is resolved against.

    The plan resolves every node against the spacing of the analysis grid. The
    runtime must hand the declaration the same interval, so a schema-dependent
    declaration (physical time, frequency or integration limits) sees one input
    description in planning and in execution instead of a placeholder.
    """
    planned = None if phase.sample_dt is None else float(phase.sample_dt)
    runtime = None if sample_dt is None else float(sample_dt)
    if planned is not None and runtime is not None and planned != runtime:
        raise StreamedPlanUnavailableError(
            f"time-phase node {label!r} was planned against sample dt={planned:g} "
            f"but the runtime resolves it against dt={runtime:g}; the plan and "
            "the executed sampling grid must agree"
        )
    if planned is not None:
        return planned
    return 0.0 if runtime is None else runtime


def compile_time_consumers(
    graph: Any,
    analysers: Mapping[str, Any],
    *,
    record_modes: Sequence[int],
    scope: Any | None = None,
    analysis_stride: int = 1,
    record_dtype: str = "complex128",
    n_traj: int = 1,
    sample_t0: float = 0.0,
    planned_samples: int | None = None,
    sample_dt: float | None = None,
) -> tuple[CompiledTimeConsumer, ...]:
    """Compile every time-phase node of a frozen graph into a consumer.

    The consumer objects are created once per job, not once per chunk: the
    chunk loop only prepares state, consumes views and finalizes. A node whose
    declaration and implementation disagree is refused here with the same
    contract error the planner reports.

    The planner-resolved phase facts (selected modes, dtype, planned samples,
    history capacity, output channel contract, sample spacing) are the single
    source of truth: the runtime resolves the final declaration against exactly
    the same input schema the planner used and refuses a snapshot that
    disagrees. ``sample_dt`` is the physical spacing of the analysis grid; when
    the scope already resolved one, the two must agree and the resolved value
    is used, so a declaration that reads the time axis sees one interval in
    planning and in execution.

    The returned tuple is in topological order and carries the edges between
    the time-phase nodes, which is what turns a ``chunk -> chunk -> time
    reduction`` graph into a chain the driver can walk without touching the
    graph again.
    """
    recorded = tuple(int(mode) for mode in record_modes)
    if scope is None:
        scope = typed_time_scope(
            graph,
            dict(analysers),
            analysis_stride=analysis_stride,
            sample_dt=sample_dt,
            record_modes=recorded,
            record_dtype=record_dtype,
            n_traj=n_traj,
            sample_t0=sample_t0,
            planned_samples=planned_samples,
        )
    phases: dict[str, NodePhase] = {node.node_id: node for node in scope.phases}
    compiled: list[CompiledTimeConsumer] = []
    for node in graph.topological_order():
        phase = phases.get(node.node_id)
        if phase is None or phase.phase not in {TIME_REDUCTION, CHUNK}:
            continue
        label = node.node_id.removeprefix("analyser.")
        analyser = analysers.get(label)
        if analyser is None:
            raise StreamedPlanUnavailableError(
                f"time-phase node {node.node_id!r} has no analyser instance"
            )
        schema = TimeStreamingInputSchema(
            label=label,
            modes=phase.input_modes,
            channels=len(phase.input_modes),
            dtype=phase.input_dtype or record_dtype,
            n_traj=int(n_traj),
            dt=_node_sample_dt(phase, label, sample_dt),
            t0=float(sample_t0),
            planned_samples=int(phase.planned_samples),
            record_modes=recorded,
            record_channels=len(recorded),
            channel_names=phase.input_channel_names,
            units=phase.input_units,
        )
        support = time_consumer_support(analyser, label=label, schema=schema)
        if support is None:
            raise StreamedPlanUnavailableError(
                f"time-phase node {node.node_id!r} does not implement the time "
                "consumer contract the plan was resolved against"
            )
        if len(node.outputs) != 1:
            raise StreamedPlanUnavailableError(
                f"time-phase node {node.node_id!r} declares {len(node.outputs)} "
                "outputs; the time phase consumes and publishes one product per "
                "node"
            )
        declared_kind = support.capabilities.kind
        if (phase.phase == CHUNK) != (declared_kind == "transform"):
            raise StreamedPlanUnavailableError(
                f"analyser {label!r} is planned as a {phase.phase!r} node but "
                f"implements a {declared_kind!r} time consumer; the plan and the "
                "implementation must agree on whether the node transforms a "
                "chunk or reduces it"
            )
        if int(support.declaration.real_channels) != int(phase.real_channels):
            raise StreamedPlanUnavailableError(
                f"analyser {label!r} resolves to real_channels="
                f"{support.declaration.real_channels} at run time but the plan "
                f"sized {phase.real_channels}; the plan and the implementation "
                "must agree on the channel contract"
            )
        modes = (
            tuple(phase.selected_modes)
            if phase.selected_modes
            else tuple(phase.input_modes)
        )
        incoming = tuple(phase.input_modes)
        if incoming:
            columns = tuple(int(column) for column in mode_columns(incoming, modes))
        else:
            columns = tuple(range(len(modes)))
        names = tuple(phase.input_channel_names)
        units = tuple(phase.input_units)
        if names and len(names) == len(incoming):
            names = tuple(names[column] for column in columns)
        if units and len(units) == len(incoming):
            units = tuple(units[column] for column in columns)
        if declared_kind == "transform":
            # A reduction reads its selected modes; a transform's own input
            # selection is its consumer modes, while its output contract comes
            # from the resolved final declaration.
            declared_channels = int(support.declaration.real_channels)
            expected_modes = tuple(phase.output_modes)
            if expected_modes and len(modes) and not phase.output_modes:
                expected_modes = tuple(range(declared_channels))
            if phase.output_modes and declared_channels != len(phase.output_modes):
                raise StreamedPlanUnavailableError(
                    f"transform {label!r} resolves to {declared_channels} output "
                    f"channel(s) but the plan propagated {len(phase.output_modes)} "
                    "output mode labels"
                )
        compiled.append(
            CompiledTimeConsumer(
                node_id=node.node_id,
                label=label,
                output_name=node.outputs[0].name,
                consumer=support.consumer,
                declaration=support.declaration,
                capabilities=support.capabilities,
                columns=columns,
                modes=modes,
                recorded_channels=len(incoming) or len(recorded),
                input_modes=incoming,
                input_dtype=phase.input_dtype or record_dtype,
                planned_samples=int(phase.planned_samples),
                input_samples=int(phase.planned_samples),
                history_capacity=int(phase.history_samples),
                anchor_lag_samples=int(phase.anchor_lag_samples),
                output_modes=tuple(phase.output_modes),
                output_dtype=phase.output_dtype,
                output_samples=int(phase.output_samples),
                input_channel_names=names,
                input_units=units,
                output_channel_names=tuple(phase.channel_names),
                output_units=tuple(phase.units),
            )
        )
    return _wire_time_edges(graph, tuple(compiled))


def _wire_time_edges(
    graph: Any, compiled: tuple[CompiledTimeConsumer, ...]
) -> tuple[CompiledTimeConsumer, ...]:
    """Attach the time-phase edges between compiled consumers.

    An edge counts only when both ends are time-phase consumers: a chunk
    product that feeds a trajectory- or scan-phase node is not delivered
    chunk by chunk, and a node may have exactly one time input (the planner
    refuses more), so ``predecessor`` is a single node id.
    """
    known = {item.node_id for item in compiled}
    predecessors: dict[str, str] = {}
    successors: dict[str, list[str]] = {node_id: [] for node_id in known}
    for edge in graph.edges:
        if edge.producer not in known or edge.consumer not in known:
            continue
        if edge.producer in predecessors.get(edge.consumer, ""):
            continue
        existing = predecessors.get(edge.consumer)
        if existing is not None and existing != edge.producer:
            raise StreamedPlanUnavailableError(
                f"time-phase node {edge.consumer!r} reads two time-varying "
                f"inputs ({existing!r} and {edge.producer!r}); the V1 time "
                "phase delivers one ordered chunk stream per node"
            )
        predecessors[edge.consumer] = edge.producer
        if edge.consumer not in successors[edge.producer]:
            successors[edge.producer].append(edge.consumer)
    return tuple(
        replace(
            item,
            predecessor=predecessors.get(item.node_id),
            successors=tuple(successors[item.node_id]),
        )
        for item in compiled
    )


def _consumer_modes(
    analyser: Any, recorded: tuple[int, ...], *, label: str
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Resolve the physical modes and recorded columns one consumer reads."""
    configured = getattr(getattr(analyser, "config", None), "modes", None)
    if configured is None:
        return recorded, tuple(range(len(recorded)))
    modes = tuple(int(mode) for mode in configured)
    try:
        columns = mode_columns(recorded, modes)
    except ValueError as error:
        raise StreamedPlanUnavailableError(
            f"analyser {label!r} reads modes {list(modes)} that the recorded "
            f"modes {list(recorded)} do not cover: {error}"
        ) from error
    return modes, tuple(columns)


def _history_channels(compiled: CompiledTimeConsumer) -> int:
    """Delivered channel count of the stream one consumer actually reads."""
    return len(compiled.modes)


class _HistoryBuffer:
    """Runtime-owned bounded history window of one retaining consumer.

    The buffer holds at most ``capacity`` recent samples (the declared history
    ``L`` plus the last state) of one point's stream, in the consumer's own
    channel selection. Every chunk copies only the tail it needs into it —
    never the whole input block — so the bytes charged by the plan
    (``B * (L + 1) * D``) are the bytes really retained.
    """

    def __init__(
        self,
        *,
        backend: Any,
        n_traj: int,
        capacity: int,
        modes: tuple[int, ...],
        storage: Any | None = None,
    ) -> None:
        self.backend = backend
        self.n_traj = int(n_traj)
        self.capacity = max(1, int(capacity))
        self.modes = tuple(modes)
        self.storage: Any | None = storage
        self.count = 0
        self.start = 0
        self.stop = 0
        self.t0 = 0.0
        self.dt = 0.0

    def window_for(self, sample_start: int, dt: float) -> ChunkHistory | None:
        """Return the contiguous history preceding ``sample_start``, if any."""
        if self.count <= 0:
            return None
        if self.stop != int(sample_start) or self.dt != float(dt):
            # A non-contiguous range restarts the history instead of pairing
            # samples that were never adjacent.
            self.count = 0
            return None
        assert self.storage is not None
        return ChunkHistory(
            samples=self.storage[:, : self.count, :],
            modes=self.modes,
            sample_start=int(self.start),
            sample_stop=int(self.stop),
            t0=float(self.t0),
            dt=float(self.dt),
        )

    def append(
        self,
        samples: Any,
        *,
        modes: tuple[int, ...],
        sample_start: int,
        sample_stop: int,
        t0: float,
        dt: float,
    ) -> None:
        """Copy only the tail of this chunk into the bounded history buffer."""
        n_new = int(sample_stop) - int(sample_start)
        if n_new <= 0:
            return
        self.modes = tuple(modes)
        self.dt = float(dt)
        if self.storage is None:
            self.storage = self.backend.empty(
                (self.n_traj, self.capacity, _history_channels_for_modes(modes)),
                dtype=samples.dtype,
            )
        storage = self.storage
        if n_new >= self.capacity:
            storage[...] = samples[:, n_new - self.capacity : n_new, :]
            self.count = self.capacity
            self.start = int(sample_stop) - self.capacity
            self.stop = int(sample_stop)
            self.t0 = float(t0) - (int(sample_start) - self.start) * float(dt)
            return
        old_keep = min(self.count, self.capacity - n_new)
        if old_keep:
            tail = storage[:, self.count - old_keep : self.count, :].copy()
            storage[:, :old_keep, :] = tail
        storage[:, old_keep : old_keep + n_new, :] = samples
        self.count = old_keep + n_new
        self.start = int(sample_start) - old_keep
        self.stop = int(sample_stop)
        self.t0 = float(t0) - old_keep * float(dt)

    def checkpoint(self) -> dict[str, Any] | None:
        """Serialize the bounded window to host values, or ``None`` if empty.

        A consumer that declared history retention needs the window to continue
        a stream that was interrupted mid-batch: the first samples after the
        restore pair with samples of this window.
        """
        if self.storage is None or self.count <= 0:
            return None
        samples = np.array(
            convert_to_numpy(self.storage[:, : self.count, :]), copy=True
        )
        return {
            "modes": list(self.modes),
            "capacity": int(self.capacity),
            "samples": samples,
            "count": int(self.count),
            "start": int(self.start),
            "stop": int(self.stop),
            "t0": float(self.t0),
            "dt": float(self.dt),
        }

    def restore(self, payload: Mapping[str, Any] | None) -> None:
        """Rebuild the window from a :meth:`checkpoint` payload."""
        if payload is None:
            self.storage = None
            self.count = 0
            return
        samples = np.asarray(payload["samples"])
        self.modes = tuple(int(mode) for mode in payload["modes"])
        self.capacity = max(1, int(payload["capacity"]))
        self.dt = float(payload["dt"])
        expected = (self.n_traj, int(samples.shape[1]), len(self.modes))
        if tuple(samples.shape) != expected:
            raise StreamedPlanUnavailableError(
                f"the restored history window holds {tuple(samples.shape)} but "
                f"the restored consumer declared {expected}"
            )
        self.storage = self.backend.empty(
            (self.n_traj, self.capacity, len(self.modes)), dtype=samples.dtype
        )
        self.storage[:, : int(samples.shape[1]), :] = self.backend.asarray(samples)
        self.count = int(payload["count"])
        self.start = int(payload["start"])
        self.stop = int(payload["stop"])
        self.t0 = float(payload["t0"])


def _history_channels_for_modes(modes: tuple[int, ...]) -> int:
    return len(modes)


class TimeConsumerSchedule:
    """Independent consumer states of one tile/batch, keyed by point and node.

    One instance serves one ``(scan tile, trajectory batch)`` pair. Every
    absolute scan point gets its own state per node label, so history of two
    points, two batches or two jobs can never mix; a second instance of the same
    plugin under a different label has a different node id and therefore a
    different state. ``release`` is the explicit disposal path used on the
    normal path and when the run raises or is cancelled.
    """

    def __init__(
        self,
        consumers: Sequence[CompiledTimeConsumer],
        *,
        plan: SDEExecutionPlan,
        backend: Any,
        point_indices: Sequence[int],
        n_traj_per_point: int,
        dt: float,
        t0: float,
        planned_samples: int,
        dtype: str,
        reporter: Any | None = None,
        cancellation: Any | None = None,
        context: Any | None = None,
        trajectory_start: int | None = None,
    ) -> None:
        self.consumers = tuple(consumers)
        self.plan = plan
        #: Sample dtype the plan sized the reduction kernels for. The actual
        #: stream is checked against it before the first sample is consumed, so
        #: a record of another dtype (a real initial condition on a complex
        #: backend) is refused instead of being read as complex pairs.
        self.dtype = str(dtype)
        self.backend = backend
        # ``point_indices`` are the *absolute* scan indices of this tile; the
        # integration pass numbers its fused rows locally, so the two are kept
        # apart and a consumer never sees a tile-local point id.
        self.point_indices = tuple(int(index) for index in point_indices)
        self._local_to_global = dict(enumerate(self.point_indices))
        self.n_traj_per_point = int(n_traj_per_point)
        self.dt = float(dt)
        self.t0 = float(t0)
        self.planned_samples = int(planned_samples)
        self.trajectory_start = (
            None if trajectory_start is None else int(trajectory_start)
        )
        self.reporter = reporter
        self.cancellation = cancellation
        self.scheduler = context
        self._states: dict[tuple[str, int], Any] = {}
        self._by_id = {compiled.node_id: compiled for compiled in self.consumers}
        self._roots = tuple(
            compiled for compiled in self.consumers if compiled.predecessor is None
        )
        self._column_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], Any] = {}
        self._history: dict[tuple[str, int], _HistoryBuffer] = {}
        self._delivered_stop: dict[tuple[str, int], int] = {}
        #: Next sample index every node of every point expects to receive. It
        #: starts at 0 and advances to the delivered stop, so a gap, a repeat
        #: or an out-of-order chunk is caught at the boundary where it happens
        #: instead of inside a consumer that happens to check its own length.
        self._next_sample: dict[tuple[str, int], int] = {}
        self._last_sequence: dict[tuple[str, int], int] = {}
        self._saw_final: dict[tuple[str, int], bool] = {}
        self._tile_states: dict[str, Any] = {}
        self._tile_columns: dict[str, tuple[int, ...]] = {}
        self._tile_history_backing: dict[str, Any] = {}
        #: Per-node reason the batched tile entry was not selected (empty when
        #: the node runs its batched entry or was never eligible).
        self.batch_fallback_reasons: dict[str, str] = {}
        for compiled in self.consumers:
            if self._prepare_tile_state(compiled, dtype):
                continue
            self._prepare_point_states(compiled, dtype)

    def _node_schema(
        self, compiled: CompiledTimeConsumer, point: int, dtype: str
    ) -> TimeConsumerSchema:
        """Layout schema of one point's state for one compiled node."""
        node_dtype = compiled.input_dtype or dtype
        node_samples = (
            compiled.planned_samples
            if compiled.planned_samples
            else self.planned_samples
        )
        return TimeConsumerSchema(
            label=compiled.label,
            modes=compiled.modes,
            dtype=node_dtype,
            n_traj=self.n_traj_per_point,
            dt=self.dt,
            t0=self.t0,
            planned_samples=int(node_samples),
            point_index=int(point),
            statistical_blocks=compiled.declaration.statistical_blocks,
            channel_names=compiled.input_channel_names,
            units=compiled.input_units,
            history_samples=int(compiled.history_capacity),
        )

    def _prepare_point_states(
        self, compiled: CompiledTimeConsumer, dtype: str
    ) -> None:
        """Prepare the independent state of every point of one node."""
        for point in self.point_indices:
            schema = self._node_schema(compiled, point, dtype)
            self._states[(compiled.node_id, point)] = compiled.consumer.prepare(
                schema, self.plan, self.backend
            )
            if compiled.history_capacity > 0:
                self._history[(compiled.node_id, point)] = _HistoryBuffer(
                    backend=self.backend,
                    n_traj=self.n_traj_per_point,
                    capacity=compiled.history_capacity,
                    modes=compiled.modes,
                )

    def require_stream_dtype(self, dtype: Any) -> None:
        """Refuse a stream whose sample dtype the prepared kernels cannot read.

        Called before the first sample of a run is delivered. Only a node that
        consumes the raw record is ever handed the integration state itself, so
        only such a root is checked against the integrator dtype here: its
        prepared kernel declares the sample dtype it reads, and a record of
        another dtype — a real initial condition on a complex backend is the
        concrete case — cannot be handed to it, so the run is refused with the
        node and both dtypes named and no sample is ever consumed.

        A successor does not read the integrator state: it reads the array its
        predecessor produced, and a transform that publishes real channels
        feeding a real channel reduction is a legal chain. Those nodes are
        checked against their own resolved input dtype here and against the
        array actually delivered before every launch (``FusedReduction``), so
        a chain is refused where the array is, not where the record was made.
        States on the generic streaming fold are not affected: they reduce
        whatever dtype they are given, exactly as before.
        """
        actual = np.dtype(dtype)
        roots = {
            compiled.node_id
            for compiled in self.consumers
            if compiled.predecessor is None
        }
        for node_id, state in self._tile_states.items():
            if node_id in roots:
                self._require_state_dtype(node_id, state, actual)
            else:
                self._require_resolved_dtype(node_id, state)
        for (node_id, _point), state in self._states.items():
            if node_id in roots:
                self._require_state_dtype(node_id, state, actual)
            else:
                self._require_resolved_dtype(node_id, state)

    def _require_state_dtype(self, node_id: str, state: Any, actual: Any) -> None:
        """Check one record-reading root's fused reduction against the stream."""
        fused = getattr(state, "fused", None)
        if fused is None:
            return
        required = np.dtype(
            getattr(fused, "sample_dtype", np.complex128)
        )
        if required == actual:
            return
        raise TypeError(
            f"the time-streamed run delivers {actual} samples but the "
            f"{self._reduction_name(node_id, fused)} reads "
            f"{required} samples; the plan was sized for the declared "
            f"{self.dtype} stream, so the run is refused before the first "
            "sample instead of reinterpreting the record"
        )

    def _require_resolved_dtype(self, node_id: str, state: Any) -> None:
        """Check one successor's kernel against its own resolved input dtype.

        The dtype such a node reads is decided by the plan (the record dtype
        for a record-reading node, the predecessor's output dtype otherwise)
        and reaches the consumer through the input schema it is prepared with.
        The prepared kernel must declare exactly that dtype; the array it is
        launched on is checked against it at every call.
        """
        fused = getattr(state, "fused", None)
        if fused is None:
            return
        compiled = self._by_id.get(node_id)
        if compiled is None:
            return
        resolved = np.dtype(compiled.input_dtype or self.dtype)
        required = np.dtype(getattr(fused, "sample_dtype", np.complex128))
        if required == resolved:
            return
        raise TypeError(
            f"the {self._reduction_name(node_id, fused)} was prepared for "
            f"{resolved} samples, the dtype the plan resolved for this node, "
            f"but its kernel reads {required} samples"
        )

    def _reduction_name(self, node_id: str, fused: Any) -> str:
        """Name one prepared reduction the way a refusal message needs it."""
        compiled = self._by_id.get(node_id)
        label = "" if compiled is None else f" of analyser {compiled.label!r}"
        return f"{getattr(fused, 'kind', 'fused')} reduction{label}"

    def _prepare_tile_state(
        self, compiled: CompiledTimeConsumer, dtype: str
    ) -> bool:
        """Try the batched tile preparation of one root node (§5.1).

        Only a root reduction whose implementation declares the batched entry
        is offered the tile; a transform, an ordinary consumer, a third-party
        plugin without the optional methods, or a structure/backend the
        selected reduction does not specialise keeps the per-point schedule.
        """
        if _BATCHED_DELIVERY == "point" and bool(
            getattr(compiled.capabilities, "batched_delivery", False)
        ):
            self.batch_fallback_reasons[compiled.node_id] = "forced_point_schedule"
            return False
        if (
            compiled.predecessor is not None
            or compiled.is_transform
            or not bool(getattr(compiled.capabilities, "batched_delivery", False))
            or not callable(getattr(compiled.consumer, "prepare_tile", None))
            or not callable(getattr(compiled.consumer, "consume_tile", None))
        ):
            self.batch_fallback_reasons[compiled.node_id] = (
                "not_a_batchable_root"
            )
            if _BATCHED_DELIVERY == "tile" and bool(
                getattr(compiled.capabilities, "batched_delivery", False)
            ):
                raise StreamedPlanUnavailableError(
                    f"analyser {compiled.label!r} declares the batched tile "
                    "delivery but is not a root reduction this schedule can "
                    "batch"
                )
            return False
        incoming = tuple(compiled.input_modes)
        if incoming:
            mapped = self._columns_for(compiled, incoming)
            columns = (
                tuple(range(len(compiled.modes)))
                if mapped is None
                else tuple(int(column) for column in mapped)
            )
        else:
            columns = tuple(range(len(compiled.modes)))
        schemas = [
            self._node_schema(compiled, point, dtype) for point in self.point_indices
        ]
        tile_state = compiled.consumer.prepare_tile(
            schemas, self.plan, self.backend, columns=columns
        )
        if tile_state is None:
            reason = str(
                getattr(compiled.consumer, "last_batch_fallback_reason", "")
                or "batched_preparation_unavailable"
            )
            self.batch_fallback_reasons[compiled.node_id] = reason
            if _BATCHED_DELIVERY == "tile":
                raise StreamedPlanUnavailableError(
                    f"analyser {compiled.label!r} was forced onto the batched "
                    f"tile delivery but declared fallback {reason!r}"
                )
            return False
        states = tuple(getattr(tile_state, "states", ()))
        if len(states) != len(self.point_indices):
            raise StreamedPlanUnavailableError(
                f"batched preparation of analyser {compiled.label!r} returned "
                f"{len(states)} point state(s) for a tile of "
                f"{len(self.point_indices)} point(s)"
            )
        self._tile_states[compiled.node_id] = tile_state
        self._tile_columns[compiled.node_id] = columns
        for point, state in zip(self.point_indices, states, strict=True):
            self._states[(compiled.node_id, point)] = state
            if compiled.history_capacity > 0:
                self._history[(compiled.node_id, point)] = _HistoryBuffer(
                    backend=self.backend,
                    n_traj=self.n_traj_per_point,
                    capacity=compiled.history_capacity,
                    modes=compiled.modes,
                )
        if compiled.history_capacity > 0:
            n_rows = len(self.point_indices) * self.n_traj_per_point
            sample_dtype = np.dtype(compiled.input_dtype or dtype)
            backing = self.backend.zeros(
                (
                    n_rows,
                    int(compiled.history_capacity),
                    len(compiled.modes),
                ),
                dtype=sample_dtype,
            )
            self._tile_history_backing[compiled.node_id] = backing
            for offset, point in enumerate(self.point_indices):
                buffer = self._history[(compiled.node_id, point)]
                first = offset * self.n_traj_per_point
                buffer.storage = backing[
                    first : first + self.n_traj_per_point
                ]
        self.batch_fallback_reasons[compiled.node_id] = ""
        return True

    def _context(
        self, compiled: CompiledTimeConsumer, point: int
    ) -> TimeConsumerContext:
        return TimeConsumerContext(
            backend=self.backend,
            label=compiled.label,
            point_index=point,
            reporter=self.reporter,
            cancellation=self.cancellation,
            scheduler=self.scheduler,
        )

    def consume_tile(self, chunk: TimeTileChunk) -> None:
        """Deliver one point-major tile chunk to every root consumer once.

        ``chunk.point_indices`` are the tile-local row indices of the fused
        block (the schedule maps them to the absolute scan points of the tile
        before any plugin sees the descriptor). A root whose prepared batched
        state is active receives one :class:`TimeTileChunk` carrying its
        selected columns and bounded history; every other root, transform or
        mixing branch keeps the per-point schedule, so each node receives
        exactly one correct copy of the stream and a shared transform is
        evaluated once per chunk.
        """
        if not isinstance(chunk, TimeTileChunk):
            raise StreamedPlanUnavailableError(
                "the batched time entry needs a TimeTileChunk, got "
                f"{type(chunk).__name__}"
            )
        local = tuple(int(index) for index in chunk.point_indices)
        expected_local = tuple(range(len(self.point_indices)))
        if local != expected_local:
            raise StreamedPlanUnavailableError(
                f"the tile chunk names tile rows {list(local)} but this tile "
                f"covers {list(expected_local)}; a scan point was skipped, "
                "duplicated or crossed"
            )
        if int(chunk.n_traj) != self.n_traj_per_point:
            raise StreamedPlanUnavailableError(
                f"the tile chunk carries {int(chunk.n_traj)} trajectory row(s) "
                f"per point but this schedule prepared "
                f"{self.n_traj_per_point}"
            )
        self._check_tile_time(chunk)
        points = self.point_indices
        for compiled in self._roots:
            if compiled.node_id in self._tile_states:
                self._deliver_tile(compiled, chunk, points)
                continue
            for row, point in enumerate(points):
                first = row * self.n_traj_per_point
                view = chunk.samples[first : first + self.n_traj_per_point]
                point_chunk = TimeChunk(
                    samples=view,
                    modes=chunk.source_modes,
                    sample_start=chunk.sample_start,
                    sample_stop=chunk.sample_stop,
                    t0=chunk.t0,
                    dt=chunk.dt,
                    valid_length=chunk.valid_length,
                    end=chunk.end,
                    sequence=chunk.sequence,
                    point_index=row,
                    trajectory_start=chunk.trajectory_start,
                    step_range=chunk.step_range,
                )
                self._deliver(compiled, point, point_chunk)

    def _check_tile_time(self, chunk: TimeTileChunk) -> None:
        """Verify the tile's shared time axis and absolute point mapping."""
        if float(chunk.dt) != float(self.dt):
            raise StreamedPlanUnavailableError(
                f"the tile chunk carries sample dt={chunk.dt:g} but this "
                f"schedule was prepared for dt={self.dt:g}"
            )
        expected_t0 = float(self.t0) + int(chunk.sample_start) * float(self.dt)
        if not math.isclose(
            float(chunk.t0), expected_t0, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise StreamedPlanUnavailableError(
                f"the tile chunk declares t0={chunk.t0:g} at sample "
                f"{int(chunk.sample_start)} but this schedule's sampling grid "
                f"expects {expected_t0:g}"
            )
        if self.trajectory_start is not None and int(
            chunk.trajectory_start
        ) != int(self.trajectory_start):
            raise StreamedPlanUnavailableError(
                f"the tile chunk starts at trajectory "
                f"{int(chunk.trajectory_start)} but this schedule prepared the "
                f"batch starting at trajectory {int(self.trajectory_start)}"
            )
        if int(chunk.sample_stop) < int(chunk.sample_start):
            raise StreamedPlanUnavailableError(
                "the tile chunk declares a negative sample range "
                f"[{int(chunk.sample_start)}, {int(chunk.sample_stop)})"
            )

    def _deliver_tile(
        self,
        compiled: CompiledTimeConsumer,
        chunk: TimeTileChunk,
        points: tuple[int, ...],
    ) -> None:
        """Deliver one point-major tile chunk to one batched root node."""
        tile_state = self._tile_states[compiled.node_id]
        columns = self._tile_columns[compiled.node_id]
        if tuple(chunk.source_modes) != tuple(compiled.input_modes):
            raise StreamedPlanUnavailableError(
                f"analyser {compiled.label!r} was prepared for incoming modes "
                f"{list(compiled.input_modes)} but the tile carries "
                f"{list(chunk.source_modes)}"
            )
        start = int(chunk.sample_start)
        stop = int(chunk.sample_stop)
        sequence = int(chunk.sequence)
        for point in points:
            self._check_batched_point(
                compiled,
                point,
                start=start,
                stop=stop,
                sequence=sequence,
                final=bool(chunk.end.final),
            )
        history: TileHistory | None = None
        if compiled.history_capacity > 0:
            history = self._tile_history_window(compiled, start, chunk.dt, stop)
        node_chunk = TimeTileChunk(
            samples=chunk.samples,
            modes=compiled.modes,
            columns=columns,
            source_modes=chunk.source_modes,
            point_indices=tuple(points),
            sample_start=start,
            sample_stop=stop,
            t0=chunk.t0,
            dt=chunk.dt,
            valid_length=chunk.valid_length,
            end=chunk.end,
            sequence=sequence,
            trajectory_start=chunk.trajectory_start,
            step_range=chunk.step_range,
            channel_names=compiled.input_channel_names,
            units=compiled.input_units,
            history=history,
        )
        context = TimeConsumerContext(
            backend=self.backend,
            label=compiled.label,
            point_index=int(points[0]),
            reporter=self.reporter,
            cancellation=self.cancellation,
            scheduler=self.scheduler,
        )
        context.raise_if_cancelled()
        require_declared_padding(
            node_chunk,
            label=compiled.label,
            entry="consume_tile",
            supports_padded_window=bool(
                getattr(compiled.capabilities, "supports_padded_window", False)
            ),
        )
        _TILE_DISPATCH_COUNTS[compiled.label] += 1
        compiled.consumer.consume_tile(node_chunk, tile_state, context)
        for point in points:
            key = (compiled.node_id, point)
            self._delivered_stop[key] = stop
            self._last_sequence[key] = sequence
            if bool(chunk.end.final):
                self._saw_final[key] = True
        if compiled.history_capacity > 0 and stop > start:
            self._append_tile_history(
                compiled, chunk.samples, columns, start=start, stop=stop,
                t0=float(chunk.t0), dt=float(chunk.dt),
            )

    def _tile_history_window(
        self,
        compiled: CompiledTimeConsumer,
        start: int,
        dt: float,
        stop: int,
    ) -> TileHistory | None:
        """Build the common point-major history view preceding ``start``."""
        buffers = [
            self._history[(compiled.node_id, point)]
            for point in self.point_indices
        ]
        first = buffers[0]
        same = all(
            buffer.count == first.count
            and buffer.start == first.start
            and buffer.stop == first.stop
            and buffer.dt == first.dt
            and buffer.t0 == first.t0
            for buffer in buffers[1:]
        )
        if not same:
            raise StreamedPlanUnavailableError(
                f"the scan points of analyser {compiled.label!r} carry "
                "different bounded history windows; a tile dispatch cannot "
                "pair unrelated samples"
            )
        if first.count <= 0:
            return None
        if first.stop != int(start) or float(first.dt) != float(dt):
            for buffer in buffers:
                buffer.count = 0
                buffer.start = 0
                buffer.stop = 0
            return None
        backing = self._tile_history_backing[compiled.node_id]
        count = int(first.count)
        samples = backing[:, :count, :]
        history = TileHistory(
            samples=samples,
            modes=compiled.modes,
            sample_start=int(first.start),
            sample_stop=int(first.stop),
            t0=float(first.t0),
            dt=float(first.dt),
            n_points=len(self.point_indices),
            n_traj=self.n_traj_per_point,
        )
        del stop
        return history

    def _append_tile_history(
        self,
        compiled: CompiledTimeConsumer,
        samples: Any,
        columns: tuple[int, ...],
        *,
        start: int,
        stop: int,
        t0: float,
        dt: float,
    ) -> None:
        """Copy only the bounded tail of a chunk into the tile history buffer."""
        n_new = int(stop) - int(start)
        if n_new <= 0:
            return
        buffers = [
            self._history[(compiled.node_id, point)]
            for point in self.point_indices
        ]
        first = buffers[0]
        capacity = max(1, int(self._tile_history_backing[compiled.node_id].shape[1]))
        backing = self._tile_history_backing[compiled.node_id]
        selected = (
            samples
            if tuple(columns) == tuple(range(int(samples.shape[2])))
            else None
        )
        if n_new >= capacity:
            tail = samples[:, samples.shape[1] - capacity :, :]
            if selected is None:
                tail = tail[:, :, list(columns)]
            backing[:, :, :] = tail
            count = capacity
            new_start = int(stop) - capacity
            new_t0 = float(t0) - (int(start) - new_start) * float(dt)
        else:
            old_keep = min(int(first.count), capacity - n_new)
            if old_keep:
                tail_old = backing[:, first.count - old_keep : first.count, :].copy()
                backing[:, :old_keep, :] = tail_old
            tail = samples[:, samples.shape[1] - n_new :, :]
            if selected is None:
                tail = tail[:, :, list(columns)]
            backing[:, old_keep : old_keep + n_new, :] = tail
            count = old_keep + n_new
            new_start = int(start) - old_keep
            new_t0 = float(t0) - old_keep * float(dt)
        for buffer in buffers:
            buffer.count = int(count)
            buffer.start = int(new_start)
            buffer.stop = int(stop)
            buffer.t0 = float(new_t0)
            buffer.dt = float(dt)

    def _check_batched_point(
        self,
        compiled: CompiledTimeConsumer,
        point: int,
        *,
        start: int,
        stop: int,
        sequence: int,
        final: bool,
    ) -> None:
        """Validate one absolute point's next range, sequence and terminal state."""
        key = (compiled.node_id, point)
        if self._saw_final.get(key, False):
            raise StreamedPlanUnavailableError(
                f"the stream of analyser {compiled.label!r} at scan point "
                f"{point} already ended; another chunk cannot be delivered"
            )
        if compiled.input_samples > 0 and int(stop) > int(compiled.input_samples):
            raise StreamedPlanUnavailableError(
                f"analyser {compiled.label!r} received {int(stop)} samples but "
                f"the plan propagated {compiled.input_samples}; the sample-count "
                "propagation and the executed stream disagree"
            )
        last = self._last_sequence.get(key)
        if last is not None and int(sequence) != int(last) + 1:
            kind = "duplicate" if int(sequence) <= int(last) else "missing"
            raise StreamedPlanUnavailableError(
                f"the stream of analyser {compiled.label!r} at scan point "
                f"{point} received chunk sequence {sequence} after {last}; "
                f"the {kind} block would shift the reduction"
            )
        if stop <= start:
            self._last_sequence[key] = int(sequence)
            return
        expected = self._next_sample.get(key, 0)
        if int(start) != expected:
            kind = (
                "re-delivers samples already delivered"
                if int(start) < expected
                else "misses samples"
            )
            raise StreamedPlanUnavailableError(
                f"the stream of analyser {compiled.label!r} at scan point "
                f"{point} {kind}: the next chunk had to start at sample "
                f"{expected} but chunk {sequence} carries the range "
                f"[{int(start)}, {int(stop)}). Every sample of a node's stream "
                "is delivered exactly once, in order."
            )
        del final
        self._next_sample[key] = int(stop)
        self._last_sequence[key] = int(sequence)

    def consume(self, chunk: TimeChunk) -> None:
        """Deliver one chunk to the roots of the time graph of its scan point.

        ``chunk.point_index`` is the tile-local row of the fused array; the
        consumers see the absolute scan point of that row. The chunk view is
        borrowed: a consumer accumulates during the call and must copy anything
        it keeps beyond it. A transform is called **once** per chunk however
        many successors read its output, and its views are handed to every
        successor in topological order.
        """
        point = self._local_to_global[int(chunk.point_index)]
        for compiled in self._roots:
            self._deliver(compiled, point, chunk)

    def _deliver(
        self, compiled: CompiledTimeConsumer, point: int, chunk: TimeChunk
    ) -> None:
        """Consume one chunk and hand every returned view to the successors."""
        _POINT_DISPATCH_COUNTS[compiled.label] += 1
        result = self.consume_one(compiled, point, chunk)
        if not compiled.is_transform:
            return
        for view in _validate_views(compiled, result, "consume"):
            normalized = _normalize_transform_view(compiled, view)
            for successor in self._successors(compiled):
                self._deliver(successor, point, normalized)

    def _successors(self, compiled: CompiledTimeConsumer) -> tuple[Any, ...]:
        """Return the compiled time consumers fed by one node, in graph order."""
        return tuple(self._by_id[node_id] for node_id in compiled.successors)

    def consume_one(
        self, compiled: CompiledTimeConsumer, point: int, chunk: TimeChunk
    ) -> Any:
        """Deliver one chunk to a single compiled consumer of one point.

        The samples are a **borrowed view**: the fused integrator reuses one
        output buffer for the saved states of every chunk, so the view of chunk
        ``k`` is overwritten by the call that produces chunk ``k + 1`` (see
        ``_FixedStepAdvancer._advance_chunked``). A consumer that declared
        history retention receives an owned, bounded :class:`ChunkHistory`
        window holding at most its declared ``L`` history samples plus the last
        state; the runtime copies only that tail, never the whole input block.
        """
        key = (compiled.node_id, point)
        state = self._states[key]
        if compiled.input_samples > 0 and int(chunk.sample_stop) > int(
            compiled.input_samples
        ):
            raise StreamedPlanUnavailableError(
                f"analyser {compiled.label!r} received {int(chunk.sample_stop)} "
                f"samples but the plan propagated {compiled.input_samples}; the "
                "sample-count propagation and the executed stream disagree"
            )
        samples = chunk.samples
        columns = self._columns_for(compiled, tuple(chunk.modes))
        if columns is not None:
            samples = samples[:, :, list(columns)]
        history_buffer = self._history.get(key)
        history = (
            history_buffer.window_for(chunk.sample_start, chunk.dt)
            if history_buffer is not None
            else None
        )
        view = TimeChunk(
            samples=samples,
            modes=compiled.modes,
            sample_start=chunk.sample_start,
            sample_stop=chunk.sample_stop,
            t0=chunk.t0,
            dt=chunk.dt,
            valid_length=chunk.valid_length,
            end=chunk.end,
            sequence=chunk.sequence,
            point_index=point,
            trajectory_start=chunk.trajectory_start,
            step_range=chunk.step_range,
            channel_names=compiled.input_channel_names,
            units=compiled.input_units,
            history=history,
        )
        context = self._context(compiled, point)
        context.raise_if_cancelled()
        # Whether a padded window may reach a consumer is the consumer's own
        # declaration; a plugin that folds only its valid prefix says so, and
        # every other one — including each transform view handed downstream —
        # is refused here instead of folding padding as data.
        require_declared_padding(
            view,
            label=compiled.label,
            entry="consume",
            supports_padded_window=bool(
                getattr(compiled.capabilities, "supports_padded_window", False)
            ),
        )
        self._check_next_sample(compiled, point, chunk)
        result = compiled.consumer.consume(view, state, context)
        self._delivered_stop[key] = int(chunk.sample_stop)
        if history_buffer is not None and int(chunk.sample_stop) > int(
            chunk.sample_start
        ):
            history_buffer.append(
                samples,
                modes=compiled.modes,
                sample_start=int(chunk.sample_start),
                sample_stop=int(chunk.sample_stop),
                t0=float(chunk.t0),
                dt=float(chunk.dt),
            )
        return result

    def _columns_for(
        self, compiled: CompiledTimeConsumer, incoming: tuple[int, ...]
    ) -> tuple[int, ...] | None:
        """Columns of the incoming chunk that this consumer reads.

        ``None`` means "all columns, in order": the incoming chunk already
        carries exactly the physical modes this consumer declared. Otherwise
        the consumer's modes are mapped onto the incoming chunk's columns, so a
        transform output with its own mode order needs no re-encoding.
        """
        if incoming == compiled.modes:
            return None
        key = (incoming, compiled.modes)
        cached = self._column_cache.get(key)
        if cached is not None:
            return cached
        try:
            columns = tuple(
                int(column) for column in mode_columns(incoming, compiled.modes)
            )
        except ValueError as error:
            raise StreamedPlanUnavailableError(
                f"analyser {compiled.label!r} reads modes "
                f"{list(compiled.modes)} that the incoming chunk modes "
                f"{list(incoming)} do not cover: {error}"
            ) from error
        self._column_cache[key] = columns
        return columns

    def _check_next_sample(
        self, compiled: CompiledTimeConsumer, point: int, chunk: TimeChunk
    ) -> None:
        """Verify one chunk continues this node's stream without a gap.

        Every node of every point consumes a contiguous prefix of its own
        stream: a chunk that starts after the expected index lost samples on
        the way and a chunk that starts before it re-delivers samples that were
        already counted. Both are refused here — the scheduler owns the stream,
        so a consumer with an internal length check is not relied on.
        """
        start = int(chunk.sample_start)
        stop = int(chunk.sample_stop)
        if stop <= start:
            return
        key = (compiled.node_id, point)
        expected = self._next_sample.get(key, 0)
        if start == expected:
            self._next_sample[key] = stop
            return
        kind = (
            "re-delivers samples already delivered"
            if start < expected
            else ("misses samples")
        )
        raise StreamedPlanUnavailableError(
            f"the stream of analyser {compiled.label!r} at scan point {point} "
            f"{kind}: the next chunk had to start at sample {expected} but "
            f"chunk {int(chunk.sequence)} carries the range [{start}, {stop}). "
            "Every sample of a node's stream is delivered exactly once, in "
            "order, so a gap or a repeat cannot silently shift a reduction."
        )

    def _check_stream_complete(
        self, compiled: CompiledTimeConsumer, point: int, end: TimeChunkEnd
    ) -> None:
        """Verify a node received exactly the samples its stream carried.

        The per-chunk check already proved every delivered range continues the
        previous one, so comparing the delivered length with the real stream
        length proves every sample arrived once. A normal end must reach both
        the length the stream really produced and the length the plan
        propagates; an early stop only requires the delivered samples to be a
        real prefix of that stream — never more than the upstream produced and
        never more than the plan propagated.
        """
        delivered = int(self._delivered_stop.get((compiled.node_id, point), 0))
        planned = int(compiled.input_samples)
        if compiled.predecessor is None:
            expected = int(end.valid_samples)
        else:
            # A downstream node receives every anchor its predecessor emits, so
            # the real length of its own stream is exactly what was delivered:
            # a transform that was stopped before its first anchor delivered
            # nothing and the node's stream has length zero.
            expected = planned if planned > 0 else delivered
        if end.stopped_early:
            if compiled.predecessor is not None:
                # The prefix is real by construction: it is exactly the range
                # the predecessor delivered, so a stop can only shorten a
                # stream. What the generic layer cannot check is its
                # *completeness* — a third-party transform that emitted fewer
                # anchors than its declaration promises (or emitted them
                # elsewhere) would pass here, because only that transform knows
                # which anchors its lookahead permits. The built-in transforms
                # implement the anchor grid and are covered by
                # test_early_stop_anchors.py; all the scheduler adds is that
                # the delivered prefix never exceeds the planned length.
                if planned <= 0 or delivered <= planned:
                    return
                raise StreamedPlanUnavailableError(
                    f"analyser {compiled.label!r} at scan point {point} received "
                    f"{delivered} samples from its predecessor, more than the "
                    f"{planned} the plan propagates for this stopped stream"
                )
            if delivered <= expected:
                return
            raise StreamedPlanUnavailableError(
                f"analyser {compiled.label!r} at scan point {point} received "
                f"{delivered} samples but the stopped stream produced only "
                f"{expected}; the delivered range is not a prefix of the record"
            )
        if delivered == expected and (planned <= 0 or delivered == planned):
            return
        raise StreamedPlanUnavailableError(
            f"the stream of analyser {compiled.label!r} at scan point {point} "
            f"ended normally after {int(end.valid_samples)} valid samples at "
            f"integration step {int(end.steps_completed)}, but the node "
            f"received {delivered} of the {planned or expected} samples the "
            "plan propagates. Every sample of the record must be delivered "
            "exactly once."
        )

    def _end_for(
        self, compiled: CompiledTimeConsumer, point: int, end: TimeChunkEnd
    ) -> TimeChunkEnd:
        """Stream-end facts of one node's own stream.

        A root node's stream *is* the record, whose real length the loop
        reports in ``end``. A downstream node's stream is what its predecessor
        emitted: a transform can drop trailing anchors, so the node's valid
        length is the last anchor stop really delivered — and zero when the
        upstream stream stopped before emitting any anchor. The upstream record
        length is never inherited by a downstream node (it would tell a
        reduction that received no data at all that it saw a whole record).
        """
        delivered = self._delivered_stop.get((compiled.node_id, point))
        if compiled.predecessor is None:
            if delivered is None or int(delivered) == int(end.valid_samples):
                return end
            return replace(end, valid_samples=int(delivered))
        length = 0 if delivered is None else int(delivered)
        if length == int(end.valid_samples):
            return end
        return replace(end, valid_samples=length)

    def finalize(self, end: TimeChunkEnd) -> dict[str, list[dict[str, Any]]]:
        """Drain every transform, then finalize every reducing consumer.

        A transform's tail is delivered to its successors *before* the
        successors are finalized, in topological order, so a delayed sample is
        never lost and never arrives after the reduction it belongs to. A
        transform node emits no typed product of its own.
        """
        if end.stopped_early:
            refusing = [
                compiled.label
                for compiled in self.consumers
                if not compiled.capabilities.supports_early_termination
            ]
            if refusing:
                raise StreamedPlanUnavailableError(
                    "the streamed run stopped at integration step "
                    f"{end.steps_completed} with {end.valid_samples} valid "
                    f"samples, but time consumer(s) {refusing!r} cannot segment "
                    "a record whose final length is unknown. Remove the early "
                    "stop, or run the materialized reference path."
                )
        products: dict[str, list[dict[str, Any]]] = {}
        for point in self.point_indices:
            remaining = {
                compiled.node_id for compiled in self.consumers if compiled.is_transform
            }
            for compiled in self.consumers:
                if compiled.node_id in remaining:
                    self._drain(compiled, point, end, remaining)
            for compiled in self.consumers:
                if compiled.is_transform:
                    continue
                state = self._states[(compiled.node_id, point)]
                node_end = self._end_for(compiled, point, end)
                self._check_stream_complete(compiled, point, end)
                emitted = compiled.consumer.finalize(state, node_end)
                if not isinstance(emitted, Mapping):
                    raise TypeError(
                        f"time consumer of analyser {compiled.label!r} returned "
                        f"{type(emitted).__name__} from finalize(); expected a "
                        "mapping of typed products"
                    )
                products.setdefault(compiled.label, []).append(dict(emitted))
        return products

    def _drain(
        self,
        compiled: CompiledTimeConsumer,
        point: int,
        end: TimeChunkEnd,
        remaining: set[str],
    ) -> None:
        """Finalize one transform and deliver its tail to its successors."""
        if compiled.node_id not in remaining:
            return
        remaining.discard(compiled.node_id)
        state = self._states[(compiled.node_id, point)]
        self._check_stream_complete(compiled, point, end)
        tail = compiled.consumer.finalize(state, self._end_for(compiled, point, end))
        for view in _validate_views(compiled, tail, "finalize"):
            normalized = _normalize_transform_view(compiled, view)
            for successor in self._successors(compiled):
                self._deliver(successor, point, normalized)

    def release(self) -> None:
        """Drop every state of this schedule and release plugin resources."""
        for compiled in self.consumers:
            closer = getattr(compiled.consumer, "close", None)
            for point in self.point_indices:
                state = self._states.pop((compiled.node_id, point), None)
                if state is not None and callable(closer):
                    closer(state)
        self._history.clear()
        self._tile_states.clear()
        self._tile_columns.clear()
        self._tile_history_backing.clear()

    # -- resume -------------------------------------------------------------

    def checkpoint_states(self) -> dict[str, Any]:
        """Serialize every consumer state of this tile/batch with its cursors.

        One portable payload per (node, point): the consumer's own
        ``checkpoint`` of its cross-chunk state, the next sample index every
        node of every point expects (so a resumed stream is refused if it
        re-delivers or skips a sample) and the bounded history window a
        retaining consumer declared.

        Only consumers that declare ``supports_restore`` are serialized; the
        planner refuses a time-level resume for a job with any other consumer,
        so a payload is never written that the same build could not restore.
        """
        nodes: list[dict[str, Any]] = []
        for compiled in self.consumers:
            if not compiled.capabilities.supports_restore:
                raise StreamedPlanUnavailableError(
                    f"time consumer of analyser {compiled.label!r} does not "
                    "declare an exact state snapshot "
                    "(capabilities().supports_restore=False), so a mid-batch "
                    "checkpoint cannot be written for it. Use checkpoint.level: "
                    "'batch'."
                )
            points: dict[str, Any] = {}
            for point in self.point_indices:
                key = (compiled.node_id, point)
                history = self._history.get(key)
                points[str(point)] = {
                    "state": compiled.consumer.checkpoint(self._states[key]),
                    "next_sample": int(self._next_sample.get(key, 0)),
                    "delivered_stop": int(self._delivered_stop.get(key, 0)),
                    "history": None if history is None else history.checkpoint(),
                }
            nodes.append(
                {
                    "node_id": compiled.node_id,
                    "label": compiled.label,
                    "points": points,
                }
            )
        return {
            "nodes": nodes,
            "point_indices": [int(point) for point in self.point_indices],
            "n_traj_per_point": int(self.n_traj_per_point),
            "planned_samples": int(self.planned_samples),
            "dt": float(self.dt),
            "t0": float(self.t0),
        }

    def restore_states(self, payload: Mapping[str, Any]) -> None:
        """Rebuild every consumer state of this tile/batch from a snapshot.

        The states are restored into the schedule freshly prepared for this
        tile/batch, so a payload from another point set, another batch size or
        another node set is refused instead of being folded into the wrong
        stream.
        """
        if not isinstance(payload, Mapping):
            raise StreamedPlanUnavailableError(
                "the time snapshot carries no consumer states"
            )
        points = [int(point) for point in payload.get("point_indices", ())]
        if points != list(self.point_indices):
            raise StreamedPlanUnavailableError(
                f"the time snapshot was taken on scan point(s) {points} but this "
                f"tile/batch covers {list(self.point_indices)}"
            )
        if int(payload.get("n_traj_per_point", -1)) != self.n_traj_per_point:
            raise StreamedPlanUnavailableError(
                "the time snapshot holds "
                f"{payload.get('n_traj_per_point')} trajectories per point but "
                f"this batch advances {self.n_traj_per_point}"
            )
        if int(payload.get("planned_samples", -1)) != self.planned_samples or (
            float(payload.get("dt", 0.0)) != self.dt
        ):
            raise StreamedPlanUnavailableError(
                "the time snapshot was taken on a different sampling grid "
                f"(samples {payload.get('planned_samples')}, dt "
                f"{payload.get('dt')}) than this run "
                f"({self.planned_samples}, {self.dt})"
            )
        by_id = {item.node_id: item for item in self.consumers}
        saved_nodes = payload.get("nodes")
        if not isinstance(saved_nodes, list):
            raise StreamedPlanUnavailableError(
                "the time snapshot carries no node states"
            )
        saved = {str(node["node_id"]): node for node in saved_nodes}
        if set(saved) != set(by_id):
            raise StreamedPlanUnavailableError(
                f"the time snapshot holds state for node(s) {sorted(saved)} but "
                f"this job runs {sorted(by_id)}"
            )
        for node_id, node in saved.items():
            compiled = by_id[node_id]
            if not compiled.capabilities.supports_restore:
                raise StreamedPlanUnavailableError(
                    f"time consumer of analyser {compiled.label!r} cannot "
                    "restore a mid-batch snapshot "
                    "(capabilities().supports_restore=False)"
                )
            node_points = node["points"]
            for point in self.point_indices:
                entry = node_points.get(str(point))
                if entry is None:
                    raise StreamedPlanUnavailableError(
                        f"the time snapshot of node {node_id!r} holds no state "
                        f"for scan point {point}"
                    )
                key = (node_id, point)
                self._states[key] = compiled.consumer.restore(
                    entry["state"], self.plan, self.backend
                )
                self._next_sample[key] = int(entry["next_sample"])
                self._delivered_stop[key] = int(entry["delivered_stop"])
                history = self._history.get(key)
                if history is not None:
                    history.restore(entry.get("history"))
        # A restored stream holds standalone per-point states (whose fused
        # reduction is deliberately not prepared mid-stream); the batched tile
        # entry is disabled so the restored stream continues on the per-point
        # generic fold with the same state layout.
        if self._tile_states:
            self._tile_states.clear()
            self._tile_columns.clear()
            self._tile_history_backing.clear()
            for compiled in self.consumers:
                self.batch_fallback_reasons[compiled.node_id] = (
                    "restored_state_uses_generic_fold"
                )


class _PointReducers:
    """Per-point trajectory-batch reducers of one scan tile.

    The reducers are the ones the frozen graph already declares for trajectory
    batching: the streamed path merges the per-batch products of a point
    through them, so an analyser that reduces batches and an analyser that
    reduces time chunks share one merge semantics instead of two.
    """

    def __init__(
        self,
        node_ids: Mapping[str, str],
        analysers: Mapping[str, Any],
        graph_nodes: Mapping[str, Any],
        *,
        point_count: int,
        context: Any,
    ) -> None:
        self.node_ids = dict(node_ids)
        self.point_count = int(point_count)
        self.reducers: dict[str, Any] = {}
        for name, node_id in self.node_ids.items():
            reducer = analysers[name].reducer()
            if reducer is None:
                continue
            labels = [output.name for output in graph_nodes[node_id].outputs]
            if len(labels) != 1:
                raise StreamedPlanUnavailableError(
                    f"streamed reducer analyser {name!r} must declare exactly "
                    "one output Dataset"
                )
            if hasattr(reducer, "label"):
                reducer.label = labels[0]
            self.reducers[name] = reducer
        self.states = [
            {
                name: reducer.prepare(None, context)
                for name, reducer in self.reducers.items()
            }
            for _ in range(self.point_count)
        ]
        self.passthrough: list[dict[str, dict[str, Any]]] = [
            {} for _ in range(self.point_count)
        ]

    def consume(
        self,
        item: CompiledTimeConsumer,
        point_offset: int,
        products: Mapping[str, Any],
        reporter: Any | None,
    ) -> None:
        """Fold one batch's products of one point into that point's reducer.

        A time-phase node without a trajectory reducer keeps its products as the
        final ones of the point. That is only sound while the point has a
        single trajectory batch: a second batch's products cannot be merged, so
        they are refused instead of silently overwriting the first batch.
        """
        reducer = self.reducers.get(item.label)
        if reducer is None:
            named = _label_products(item, products)
            target = self.passthrough[point_offset]
            if set(target) & set(named):
                raise StreamedPlanUnavailableError(
                    f"analyser {item.label!r} has no typed reducer, so its "
                    f"time-phase product(s) {sorted(set(target) & set(named))!r} "
                    "cannot be merged across trajectory batches; disable "
                    "trajectory batching or provide a reducer()"
                )
            target.update(named)
            return
        for product in products.values():
            reducer.consume(product, self.states[point_offset][item.label], reporter)

    def finalize(self, point_offset: int) -> dict[str, Any]:
        """Finalize every reducer of one point into its typed products."""
        finalized: dict[str, Any] = dict(self.passthrough[point_offset])
        for name, reducer in self.reducers.items():
            finalized.update(reducer.finalize(self.states[point_offset][name]))
        return finalized

    def checkpoint(self) -> dict[str, Any]:
        """Serialize the tile's trajectory reducer state, one point at a time.

        This is the ``未完成 tile`` reducer state of §10: the batches already
        merged into this tile stay merged after a restart, so no batch is
        folded in twice and none is lost.
        """
        return {
            "labels": sorted(self.reducers),
            "point_count": int(self.point_count),
            "points": [
                {
                    "states": {
                        name: portable_snapshot_payload(
                            self.reducers[name].checkpoint(self.states[index][name])
                        )
                        for name in sorted(self.reducers)
                    },
                    "passthrough": {
                        str(product): encode_product(dataset)
                        for product, dataset in sorted(self.passthrough[index].items())
                    },
                }
                for index in range(self.point_count)
            ],
        }

    def restore(self, payload: Mapping[str, Any]) -> None:
        """Rebuild the tile's reducer state from a :meth:`checkpoint` payload."""
        if not isinstance(payload, Mapping):
            raise StreamedPlanUnavailableError(
                "the snapshot carries no trajectory reducer state"
            )
        if int(payload.get("point_count", -1)) != self.point_count:
            raise StreamedPlanUnavailableError(
                f"the snapshot holds reducer state for "
                f"{payload.get('point_count')} point(s) but this tile covers "
                f"{self.point_count}"
            )
        if sorted(payload.get("labels", ())) != sorted(self.reducers):
            raise StreamedPlanUnavailableError(
                "the snapshot holds reducer state for "
                f"{sorted(payload.get('labels', ()))} but this job reduces "
                f"{sorted(self.reducers)}"
            )
        points = payload.get("points")
        if not isinstance(points, list) or len(points) != self.point_count:
            raise StreamedPlanUnavailableError(
                "the snapshot holds no per-point reducer state"
            )
        for index, saved in enumerate(points):
            for name, reducer in self.reducers.items():
                self.states[index][name] = reducer.restore(saved["states"][name])
            self.passthrough[index] = {
                str(product): decode_product(encoded)
                for product, encoded in saved.get("passthrough", {}).items()
            }


def _retains_samples(compiled: CompiledTimeConsumer) -> bool:
    """Whether the plan gave this consumer a bounded history window."""
    return int(compiled.history_capacity) > 0


def _validate_views(
    compiled: CompiledTimeConsumer, value: Any, stage: str
) -> tuple[TimeChunk, ...]:
    """Normalize the views a transform returned from consume/finalize.

    A transform returns ``None``, one :class:`TimeChunk`, or a sequence of
    them, in delivery order. Anything else is a contract violation, not an
    empty result: silently dropping a transform output would lose a product.
    A returned view must match the resolved output contract of the transform
    (channel count, channel labels, dtype, channel metadata and sample range),
    so the planner's propagated schema and the executed stream cannot drift.
    """
    if value is None:
        return ()
    views: tuple[TimeChunk, ...]
    if isinstance(value, TimeChunk):
        views = (value,)
    elif isinstance(value, (list, tuple)):
        views = tuple(_as_view(compiled, item, stage) for item in value)
    else:
        raise StreamedPlanUnavailableError(
            f"time transform {compiled.label!r} returned a {type(value).__name__} "
            f"from {stage}(); a transform may only return TimeChunk views (or "
            "None) for its successors"
        )
    for view in views:
        _validate_transform_view(compiled, view, stage)
    return views


def _as_view(compiled: CompiledTimeConsumer, item: Any, stage: str) -> TimeChunk:
    if not isinstance(item, TimeChunk):
        raise StreamedPlanUnavailableError(
            f"time transform {compiled.label!r} returned a "
            f"{type(item).__name__} from {stage}(); a transform may only "
            "return TimeChunk views (or None) for its successors"
        )
    return item


def _validate_transform_view(
    compiled: CompiledTimeConsumer, view: TimeChunk, stage: str
) -> None:
    """Check one transform view against the resolved output contract."""
    expected_channels = len(compiled.output_modes) or int(
        compiled.declaration.real_channels
    )
    if expected_channels and int(view.n_channels) != expected_channels:
        raise StreamedPlanUnavailableError(
            f"time transform {compiled.label!r} returned {view.n_channels} "
            f"channel(s) from {stage}() but its resolved declaration fixes "
            f"{expected_channels}; the planner and the implementation disagree"
        )
    if compiled.output_modes and tuple(view.modes) != tuple(compiled.output_modes):
        raise StreamedPlanUnavailableError(
            f"time transform {compiled.label!r} returned channel labels "
            f"{list(view.modes)} from {stage}() but the plan propagated "
            f"{list(compiled.output_modes)}"
        )
    if compiled.output_dtype:
        dtype = getattr(view.samples, "dtype", None)
        if dtype is None or str(dtype) != str(compiled.output_dtype):
            raise StreamedPlanUnavailableError(
                f"time transform {compiled.label!r} returned dtype {dtype} from "
                f"{stage}() but its declaration fixes {compiled.output_dtype}"
            )
    if compiled.output_channel_names and tuple(view.channel_names) != tuple(
        compiled.output_channel_names
    ):
        raise StreamedPlanUnavailableError(
            f"time transform {compiled.label!r} returned channel names "
            f"{list(view.channel_names)} from {stage}() but the plan propagated "
            f"{list(compiled.output_channel_names)}"
        )
    if compiled.output_units and tuple(view.units) != tuple(compiled.output_units):
        raise StreamedPlanUnavailableError(
            f"time transform {compiled.label!r} returned units "
            f"{list(view.units)} from {stage}() but the plan propagated "
            f"{list(compiled.output_units)}"
        )
    if int(view.sample_start) < 0:
        raise StreamedPlanUnavailableError(
            f"time transform {compiled.label!r} returned a negative sample "
            f"start {view.sample_start} from {stage}()"
        )
    if compiled.output_samples and int(view.sample_stop) > int(compiled.output_samples):
        raise StreamedPlanUnavailableError(
            f"time transform {compiled.label!r} emitted samples up to "
            f"{view.sample_stop} from {stage}() but the plan propagated only "
            f"{compiled.output_samples} anchors"
        )


def _normalize_transform_view(
    compiled: CompiledTimeConsumer, view: TimeChunk
) -> TimeChunk:
    """Attach resolved metadata and this stream's own end facts to one view."""
    updates: dict[str, Any] = {}
    if compiled.output_channel_names and not view.channel_names:
        updates["channel_names"] = tuple(compiled.output_channel_names)
    if compiled.output_units and not view.units:
        updates["units"] = tuple(compiled.output_units)
    end = replace(view.end, valid_samples=int(view.sample_stop))
    if end != view.end:
        updates["end"] = end
    if not updates:
        return view
    return replace(view, **updates)


def _label_products(
    compiled: CompiledTimeConsumer, products: Mapping[str, Any]
) -> dict[str, Any]:
    """Key one point's consumer products by the node's output product name."""
    if compiled.output_name in products or compiled.label not in products:
        return dict(products)
    renamed = {
        name: value for name, value in products.items() if name != compiled.label
    }
    renamed[compiled.output_name] = products[compiled.label]
    return renamed


def _require_streamable_runtime(
    plan: SDEExecutionPlan,
    compiled: Sequence[CompiledTimeConsumer],
    scope: Any | None = None,
) -> None:
    """Refuse a streamed plan this runtime cannot execute without losing output.

    A chunk-local transform chain is executed by the driver now, but two
    situations still have no implementation and are refused instead of losing
    a product: a chunk-local product that is *published* (that needs an
    incremental writer, and this build has none) and a transform whose output
    no successor reads (nothing would consume it and nothing may write it).
    """
    time_plan = plan.time_plan
    if time_plan is None:  # pragma: no cover - caller only streams with a plan
        raise StreamedPlanUnavailableError("the plan carries no time plan")
    published = () if scope is None else tuple(scope.published_chunk_products)
    if published:
        names = sorted({product for _, product in published})
        raise StreamedPlanUnavailableError(
            "the time-streamed plan publishes chunk-local product(s) "
            f"{names!r}, which is only possible through an incremental writer "
            "and this build has none. Do not publish the intermediate transform "
            "output, or run the materialized reference path."
        )
    by_id = {item.node_id: item for item in compiled}
    for item in compiled:
        if not item.is_transform:
            continue
        if not item.successors:
            raise StreamedPlanUnavailableError(
                f"the chunk-local transform {item.node_id!r} produces "
                f"{item.output_name!r} but no time-phase node reads it and this "
                "build has no incremental writer to publish it: the product "
                "would be dropped silently"
            )
        for successor in item.successors:
            if successor not in by_id:  # pragma: no cover - defensive
                raise StreamedPlanUnavailableError(
                    f"the chunk-local transform {item.node_id!r} feeds "
                    f"{successor!r}, which is not a time-phase consumer"
                )


def _concat_products(
    groups: Sequence[Mapping[str, Any]], *, stack: bool
) -> dict[str, Any]:
    """Concatenate or stack per-tile product mappings along the scan axis."""
    if not groups:
        raise ValueError("cannot concatenate an empty product collection")
    if len(groups) == 1:
        if not stack:
            return dict(groups[0])
        return {
            name: stack_datasets([product], axis="scan")
            for name, product in groups[0].items()
        }
    names = set(groups[0])
    if any(set(group) != names for group in groups[1:]):
        raise ValueError("scan tiles produced different product sets")
    return {
        name: (
            stack_datasets([group[name] for group in groups], axis="scan")
            if stack
            else concat_datasets([group[name] for group in groups], axis="scan")
        )
        for name in names
    }


def _sample_dtype(backend: Any) -> str:
    """Return the complex dtype the recorded samples of this backend carry."""
    float_dtype = getattr(getattr(backend, "config", None), "float_dtype", None)
    return "complex64" if float_dtype == "float32" else "complex128"


def _graph_digest(graph: Any) -> str:
    """Return a content digest of the compiler-frozen product graph.

    The graph decides which consumer sees which stream, so its identity is part
    of the snapshot fingerprint. The digest covers the full frozen structure
    (nodes, their declaration schemas, the edges and the external bindings), not
    only the names a summary would list.
    """
    if graph is None:
        return ""
    payload = graph.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass
class _SdeResume:
    """A committed generation parsed into what the driver resumes from.

    ``level`` is the level the generation was written at, which may be higher
    than the level of this run: a ``time`` generation still carries a complete
    batch cursor, so a run that only asks for ``batch`` replay restarts the
    interrupted unit from its committed batch boundary instead of restoring an
    integration state it did not ask for (§10, CuPy recovery).
    """

    generation: int
    fallback_from: int | None
    level: str
    cursor: Mapping[str, Any]
    reducers: Mapping[str, Any] | None
    time_payload: Mapping[str, Any] | None
    snapshot: Any
    staged_refs: tuple[Mapping[str, Any], ...]

    @property
    def completed_tiles(self) -> int:
        """Number of scan tiles whose products are staged and verified."""
        return int(self.cursor["completed"]["tiles"])

    @property
    def next_tile_index(self) -> int | None:
        """Index of the tile holding the next work unit, or ``None`` when done."""
        unit = self.cursor.get("next_unit")
        return None if unit is None else int(unit["tile_index"])

    @property
    def next_batch_index(self) -> int:
        """Batch index of the next work unit inside its tile."""
        unit = self.cursor.get("next_unit")
        return 0 if unit is None else int(unit["batch_index"])


def _recovered_master_seed(store: Any) -> int | None:
    """Return the master seed a committed snapshot of this job recorded.

    A job configured with ``seed: null`` draws a fresh master seed on every
    launch and that seed enters the scientific fingerprint, so a restart used
    to generate a different one and have its own committed snapshot refused as
    a different scientific setup. The seed of the interrupted run travels
    inside its snapshot (``sde.meta`` carries it under ``rng.master_seed``), so
    it is read back from the newest complete generation of this job — the store
    is scoped to one logical job. ``None`` means there is nothing to recover
    and the launch draws a new seed. A configured seed never passes through
    here: replacing it stays a refused change of the scientific setup.
    """
    if store is None or not getattr(store, "enabled", False):
        return None
    snapshot = store.load_latest()
    if snapshot is None:
        return None
    meta = snapshot.get(KEY_META)
    if not isinstance(meta, Mapping):
        return None
    rng = meta.get("rng")
    if not isinstance(rng, Mapping):
        return None
    seed = rng.get("master_seed")
    if seed is None:
        return None
    try:
        return int(seed)
    except (TypeError, ValueError):
        return None


def _load_resume(store: Any, meta: Mapping[str, Any]) -> _SdeResume | None:
    """Load and validate the newest complete generation of this job.

    ``load_latest`` skips a damaged newest generation and restores the previous
    complete one (``fallback_from`` names the skipped generation), so a failed
    manifest switch after the data was written never loses the last valid
    snapshot. Every payload is validated against the fresh ``meta`` record, and
    the staged tile references are checked for availability, integrity and
    coverage before the driver resumes.
    """
    snapshot = store.load_latest()
    if snapshot is None:
        return None
    stored_meta = snapshot.get(KEY_META)
    if stored_meta is None:
        raise SdeCheckpointError(
            f"checkpoint generation {snapshot.generation} holds no sde.meta "
            f"record (committed keys: {sorted(snapshot.values)})"
        )
    verify_snapshot_meta(stored_meta, meta)
    cursor = snapshot.get(KEY_CURSOR)
    if not isinstance(cursor, Mapping):
        raise SdeCheckpointError(
            f"checkpoint generation {snapshot.generation} holds no sde.cursor "
            "record; the next work unit cannot be resolved"
        )
    completed = cursor.get("completed")
    if not isinstance(completed, Mapping):
        raise SdeCheckpointError(
            "checkpoint generation "
            f"{snapshot.generation} has a cursor without a completed interval"
        )
    level = str(cursor.get("level", "batch"))
    tiles_payload = snapshot.get(KEY_TILES)
    refs: tuple[Mapping[str, Any], ...] = ()
    if isinstance(tiles_payload, Mapping):
        raw = tiles_payload.get("staged", ())
        if not isinstance(raw, (list, tuple)):
            raise SdeCheckpointError("sde.tiles holds a malformed staged list")
        refs = tuple(raw)
        if len(refs) != int(completed["tiles"]):
            raise SdeCheckpointError(
                f"the cursor claims {int(completed['tiles'])} completed tile(s) "
                f"but {len(refs)} staged product record(s) are referenced"
            )
        verify_staged_refs(snapshot, refs, point_count=int(completed["points"]))
    elif int(completed["tiles"]):
        raise SdeCheckpointError(
            f"the cursor claims {int(completed['tiles'])} completed tile(s) but "
            "the generation carries no staged products"
        )
    time_payload = snapshot.get(KEY_TIME) or None
    if time_payload is not None and not isinstance(time_payload, Mapping):
        raise SdeCheckpointError("sde.time holds a malformed snapshot record")
    if level == "time" and cursor.get("time") is not None and time_payload is None:
        raise SdeCheckpointError(
            "the cursor names an integration boundary but the generation holds "
            "no sde.time record"
        )
    return _SdeResume(
        generation=int(snapshot.generation),
        fallback_from=(
            None if snapshot.fallback_from is None else int(snapshot.fallback_from)
        ),
        level=level,
        cursor=cursor,
        reducers=snapshot.get(KEY_REDUCERS) or None,
        time_payload=time_payload,
        snapshot=snapshot,
        staged_refs=refs,
    )


def _write_transaction(store: Any, payloads: Mapping[str, Any]) -> Any:
    """Publish every staged key of one consistent snapshot atomically."""
    transaction = store.transaction()
    try:
        for key, payload in payloads.items():
            transaction.put(key, payload)
        return transaction.commit()
    except Exception:
        transaction.abort()
        raise


def _decode_staged_tile(snapshot: Any, ref: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild the compact products of one completed scan tile."""
    payload = snapshot.values[str(ref["key"])]
    return {
        str(name): decode_product(product)
        for name, product in payload["products"].items()
    }


def _restore_observer_batches(
    resume: _SdeResume,
    observers: Mapping[str, Any],
    point_count: int,
) -> dict[str, list[list[Any]]]:
    """Restore the observer payloads of the trajectory batches already merged."""
    restored: dict[str, list[list[Any]]] = {
        name: [[] for _ in range(point_count)] for name in observers
    }
    if not observers:
        return restored
    tiles_payload = resume.snapshot.get(KEY_TILES)
    saved = (
        {}
        if not isinstance(tiles_payload, Mapping)
        else dict(tiles_payload.get("observers") or {})
    )
    if set(saved) != set(observers):
        raise SdeCheckpointIncompatibleError(
            f"the committed snapshot holds observer payloads for {sorted(saved)} "
            f"but this job configures {sorted(observers)}"
        )
    for name, per_point in saved.items():
        if not isinstance(per_point, list) or len(per_point) != point_count:
            raise SdeCheckpointCorruptError(
                f"the committed observer payloads of {name!r} cover "
                f"{len(per_point) if isinstance(per_point, list) else '?'} "
                f"scan point(s) but the scan has {point_count}"
            )
        restored[name] = [list(batches) for batches in per_point]
    return restored


def _check_next_unit(
    resume: _SdeResume,
    tile_ranges: Sequence[tuple[int, int]],
    batch_ranges: Sequence[tuple[int, int]],
    batches_per_tile: int,
    *,
    batch_index: int,
) -> None:
    """Verify the cursor's next work unit matches this run's plan geometry.

    Both dimensions are compared against this plan's own interval lists, never
    against a fixed stride: a committed unit that names another scan range or
    another trajectory range is refused even when the largest tile, the tile
    count and the batch count agree.
    """
    unit = resume.cursor.get("next_unit")
    if not isinstance(unit, Mapping):
        raise SdeCheckpointCorruptError(
            "the cursor names a tile to resume but carries no work-unit record"
        )
    tile_index = int(resume.next_tile_index or 0)
    if not 0 <= tile_index < len(tile_ranges):
        raise SdeCheckpointCorruptError(
            f"the committed next work unit names tile {tile_index} of a plan "
            f"that splits the scan into {len(tile_ranges)} tile(s)"
        )
    tile_start, tile_stop = tile_ranges[tile_index]
    if (int(unit["tile_start"]), int(unit["tile_stop"])) != (tile_start, tile_stop):
        raise SdeCheckpointIncompatibleError(
            f"the committed next work unit covers scan points "
            f"[{unit['tile_start']}, {unit['tile_stop']}) but tile {tile_index} "
            f"of this plan covers [{tile_start}, {tile_stop}); the scan tile "
            "geometry changed"
        )
    if not 0 <= batch_index < batches_per_tile:
        raise SdeCheckpointCorruptError(
            f"the committed next work unit names batch {batch_index} of a tile "
            f"this plan splits into {batches_per_tile} batch(es)"
        )
    expected_start, expected_stop = batch_ranges[batch_index]
    if (
        int(unit["batch_start"]),
        int(unit["batch_stop"]),
    ) != (expected_start, expected_stop):
        raise SdeCheckpointIncompatibleError(
            f"the committed next work unit covers trajectories "
            f"[{unit['batch_start']}, {unit['batch_stop']}) but batch "
            f"{batch_index} of this plan covers [{expected_start}, "
            f"{expected_stop}); the trajectory batch geometry changed"
        )


class _TimeSnapshotSink:
    """Decide when a time-level snapshot is due and hand it to the writer.

    The runtime calls :meth:`due` at every integration chunk boundary and
    :meth:`capture` with the integration state of that boundary once the chunk
    has been consumed by every consumer. The rule repeats the planner's: the
    first boundary at or after the previous snapshot plus the requested
    interval, counted in *integration steps*. Observer checks and the state-norm
    guard can only shorten a chunk, so a snapshot may move earlier but never
    later than the interval the plan declared.
    """

    def __init__(self, *, interval: int | None, total_steps: int, commit: Any) -> None:
        self.interval = None if interval is None else int(interval)
        self.total_steps = int(total_steps)
        self.commit = commit
        self.last_step = 0
        self.count = 0

    def due(self, step: int) -> bool:
        """Whether the boundary after integration step ``step`` is a snapshot."""
        step = int(step)
        if step <= self.last_step or step >= self.total_steps:
            return False
        if self.interval is None:
            return True
        return step - self.last_step >= self.interval

    def capture(self, payload: Mapping[str, Any]) -> None:
        """Commit one boundary snapshot and advance the snapshot cursor."""
        self.commit(payload)
        self.last_step = int(payload["step"])
        self.count += 1


def run_streamed_job(
    engine: Any,
    data: Any | None,
    *,
    plan: SDEExecutionPlan,
    reporter: Any | None,
    context: Any | None,
    graph: Any | None,
    observers: Mapping[str, Any],
) -> SDEDataBundle:
    """Run one resolved time-streamed SDE plan end to end.

    The three dimensions of §6.3 nest exactly as in the materialized path: scan
    tiles outer, trajectory batches inner, time chunks innermost. Each
    ``(tile, batch)`` pass prepares its own consumer states, integrates once,
    hands every chunk to the consumers, finalizes them and folds their small
    products into the per-point trajectory reducers. Nothing of the record
    survives the pass.

    With ``plan.checkpoint_plan`` enabled the driver is also the resume driver
    (§10): it reads the newest complete generation of the job's checkpoint
    store before it integrates anything, skips the work units the cursor
    already covers, restores the reducer, consumer, observer and integration
    state of the unit in progress, and commits one consistent generation after
    every completed work unit (and at every safe integration boundary when the
    level is ``time``). A finished unit is never redone and never merged twice.
    """
    from qphase_sde.runtime.scan import SDEParameterGridAdapter
    from qphase_sde.runtime.typed_execution import _run_typed_analyze

    assert engine.config is not None
    config = engine.config
    time_plan = plan.time_plan
    if time_plan is None:  # pragma: no cover - defensive
        raise StreamedPlanUnavailableError("the plan carries no time plan")
    analysers = engine._normalised_analysers()
    if graph is None and analysers:
        raise StreamedPlanUnavailableError(
            "a time-streamed job with analysers needs the compiler-frozen "
            "ProductGraph to compile its time consumers"
        )
    if config.trajectory_output is not None:
        # A streamed run keeps no record, so the published trajectory can only
        # be written while the run advances. V1 has no production-ready
        # incremental writer and the planner blocks such a job; reaching this
        # point means the plan was built by hand.
        raise StreamedPlanUnavailableError(
            "a time-streamed run publishes trajectories only through an "
            "incremental writer, and this build has none. Set "
            "trajectory_output: null for the streamed path, or use the "
            "materialized reference path."
        )
    grid = getattr(context, "parameter_grid", None)
    model = engine._required_model()
    backend = engine._required_backend()
    dt = float(config.dt)
    record_modes = recorded_modes(
        getattr(config, "record_modes", None), int(model.n_modes)
    )
    analysis_stride = int(config.analysis_stride)
    sample_dt = dt * analysis_stride
    time_grid = resolve_time_grid(t0=config.t0, t1=config.t1, dt=config.dt)
    schedule = SamplingSchedule(
        grid=time_grid, analysis_stride=analysis_stride, output_stride=None
    )
    planned_samples = int(schedule.analysis_count)

    compiled: tuple[CompiledTimeConsumer, ...] = ()
    time_scope = None
    adapter = None if grid is None else SDEParameterGridAdapter(engine, grid)
    point_count = 1 if grid is None else int(grid.size)
    point_n_traj = (
        int(adapter.base_n_traj) if adapter is not None else int(config.n_traj)
    )
    if graph is not None:
        time_scope = typed_time_scope(
            graph,
            analysers,
            analysis_stride=analysis_stride,
            sample_dt=sample_dt,
            observers=dict(observers),
            record_modes=record_modes,
            record_dtype=_sample_dtype(backend),
            n_traj=point_n_traj,
            sample_t0=float(config.t0),
            planned_samples=planned_samples,
        )
        compiled = compile_time_consumers(
            graph,
            analysers,
            record_modes=record_modes,
            scope=time_scope,
            record_dtype=_sample_dtype(backend),
            n_traj=point_n_traj,
            sample_t0=float(config.t0),
            planned_samples=planned_samples,
            sample_dt=sample_dt,
        )
        _require_streamable_runtime(plan, compiled, time_scope)

    batch_size = max(1, int(plan.trajectory_batch_size))
    group_size = max(1, int(plan.logical_rng_group_size))
    store = getattr(context, "checkpoints", None)
    master_seed = config.seed
    seed_recovered = False
    if master_seed is None:
        # A job without a configured seed draws one per launch, and that seed
        # enters the scientific fingerprint. A restart of an interrupted run
        # therefore continues with the seed the committed snapshot recorded
        # instead of drawing a new one and being refused as a different setup.
        master_seed = _recovered_master_seed(store)
        seed_recovered = master_seed is not None
    if master_seed is None:
        drawn = np.random.SeedSequence().generate_state(1, dtype=np.uint64)
        master_seed = int(drawn[0])
    master_seed = int(master_seed) % (1 << 64)
    chunk_steps = max(1, int(time_plan.time_chunk_steps))
    flat_coordinates = grid.parameter_arrays(flatten=True) if grid is not None else {}
    graph_nodes = (
        {node.node_id: node for node in graph.nodes} if graph is not None else {}
    )
    node_ids = {
        node.node_id.removeprefix("analyser."): node.node_id
        for node in (graph.nodes if graph is not None else ())
    }
    reducer_names: tuple[str, ...] = ()
    completed_ids: frozenset[str] = frozenset()
    post_graph = None
    if graph is not None and compiled:
        _local, frontier = typed_batch_scope(graph, analysers, validate=False)
        reducer_names = tuple(
            sorted(node_id.removeprefix("analyser.") for node_id in frontier)
        )
        # Every time-phase node of the frozen graph already ran inside the
        # chunk loop; what is left for the post-batch graph is everything
        # *after* them. A time node whose products are final - a reducer
        # frontier node, or a leaf without a reducer on a single batch - is
        # handed over as a completed node, so its products survive into the
        # bundle instead of being dropped.
        compiled_ids = frozenset(item.node_id for item in compiled)
        completed_ids = frozenset(frontier) | frozenset(
            item.node_id
            for item in compiled
            if not item.successors and not item.is_transform
        )
        post_graph = _post_batch_graph(
            graph, compiled_ids - completed_ids, completed_ids
        )

    observer_batches: dict[str, list[list[Any]]] = {
        name: [[] for _ in range(point_count)] for name in observers
    }
    tile_products: list[dict[str, Any]] = []
    result_meta: dict[str, Any] = {}
    # The plan's own interval description: the same balanced scan split drives
    # the planner, this loop, the progress report, the absolute point labels,
    # the product concatenation, the cursor and the resume check. A scan of
    # another size than the plan's falls back to the balanced split of the same
    # tile count, never to a fixed stride.
    tile_ranges = (
        tuple(plan.tile_intervals)
        if int(plan.scan_size) == point_count
        else balanced_intervals(
            point_count, max(1, min(int(plan.tile_count), point_count))
        )
    )
    batches_per_tile = max(1, -(-point_n_traj // batch_size))

    # -- resume state (§10) --------------------------------------------------
    checkpoint_plan = plan.checkpoint_plan
    checkpoint_level = "off" if checkpoint_plan is None else str(checkpoint_plan.level)
    store_enabled = bool(store is not None and getattr(store, "enabled", False))
    if checkpoint_level != "off" and not store_enabled:
        raise SdeCheckpointError(
            f"engine.sde.checkpoint.level={checkpoint_level!r} needs the job's "
            "checkpoint service, but this run was started without an enabled "
            "CheckpointStore. The planner refuses such a plan, so the plan was "
            "executed without the runtime service."
        )
    checkpointing = checkpoint_level != "off"
    checkpoint_meta: dict[str, Any] = {}
    staged_refs: list[Mapping[str, Any]] = []
    resume: _SdeResume | None = None
    completed_tiles = 0
    resume_tile: int | None = None
    resume_batch = 0
    resume_time: Mapping[str, Any] | None = None
    trajectory_samples = 0
    if checkpointing:
        checkpoint_meta = build_snapshot_meta(
            config=config,
            plan=plan,
            model=model,
            backend=backend,
            integrator=engine._required_integrator(),
            analysers=analysers,
            observers=dict(observers),
            record_modes=record_modes,
            group_size=group_size,
            master_seed=master_seed,
            sample_dtype=_sample_dtype(backend),
            grid_axes=scan_grid_payload(grid),
            graph_digest=_graph_digest(graph),
            level=checkpoint_level,
        )
        resume = _load_resume(store, checkpoint_meta)
    if resume is not None:
        completed_tiles = resume.completed_tiles
        resume_tile = resume.next_tile_index
        resume_batch = resume.next_batch_index
        trajectory_samples = int(
            resume.cursor["completed"].get("trajectory_samples", 0)
        )
        if completed_tiles > len(tile_ranges):
            raise SdeCheckpointIncompatibleError(
                f"the cursor claims {completed_tiles} completed tile(s) but this "
                f"scan is split into {len(tile_ranges)} tile(s)"
            )
        if resume_tile is not None:
            _check_next_unit(
                resume,
                tile_ranges,
                batch_intervals(point_n_traj, batch_size),
                batches_per_tile,
                batch_index=resume_batch,
            )
        if checkpoint_level == "time" and resume.level == "time":
            resume_time = resume.time_payload
        tile_products = [
            _decode_staged_tile(resume.snapshot, ref) for ref in resume.staged_refs
        ]
        staged_refs = list(resume.staged_refs)
        observer_batches = _restore_observer_batches(resume, observers, point_count)
        if reporter is not None:
            reporter.status(
                "SDE resume from checkpoint generation "
                f"{resume.generation}"
                + (
                    ""
                    if resume.fallback_from is None
                    else f" (generation {resume.fallback_from} was damaged)"
                )
                + f": {completed_tiles} tile(s) and {len(tile_products)} staged "
                "product set(s) restored",
                stage="sampling",
            )

    def _commit_snapshot(
        *,
        cursor: Mapping[str, Any],
        reducers_payload: Mapping[str, Any] | None,
        time_payload: Mapping[str, Any] | None = None,
        tile_index: int | None = None,
        tile_payload: Mapping[str, Any] | None = None,
    ) -> None:
        """Publish one consistent generation: cursor, reducers, staged tiles.

        The engine cursor, the trajectory reducer state of the tile in
        progress, the already staged compact products and the observer payloads
        are committed together through one transaction (§10), so a restart
        never sees a cursor whose products are missing or the other way round.
        """
        payloads: dict[str, Any] = {
            KEY_META: checkpoint_meta,
            KEY_CURSOR: cursor,
            KEY_TILES: {
                "staged": list(staged_refs),
                "observers": (
                    {}
                    if not observers
                    else {
                        str(name): [
                            list(payloads) for payloads in observer_batches[name]
                        ]
                        for name in sorted(observers)
                    }
                ),
            },
            # The store carries an unchanged key over from the base
            # generation, so an absent record is written as an empty one: a
            # batch-level commit must never keep a stale time snapshot alive.
            KEY_REDUCERS: {} if reducers_payload is None else reducers_payload,
            KEY_TIME: {} if time_payload is None else time_payload,
        }
        if tile_payload is not None:
            payloads[TILE_KEY_PREFIX + str(tile_index)] = tile_payload
        _write_transaction(store, payloads)

    def _commit_time_snapshot(
        integration: Mapping[str, Any],
        *,
        unit: Mapping[str, Any],
        completed: Mapping[str, Any],
        schedule: Any,
        reducers: Any,
    ) -> None:
        """Write one mid-batch snapshot at a safe integration boundary."""
        cursor = {
            "level": "time",
            "next_unit": dict(unit),
            "completed": dict(completed),
            "time": {
                "step": int(integration["step"]),
                "valid_samples": int(integration["valid_samples"]),
                "sequence": int(integration["sequence"]),
            },
        }
        _commit_snapshot(
            cursor=cursor,
            reducers_payload=None if reducers is None else reducers.checkpoint(),
            time_payload={
                "protocol": SDE_SNAPSHOT_PROTOCOL,
                "unit": dict(unit),
                "integration": dict(integration),
                "consumers": schedule.checkpoint_states(),
            },
        )

    for tile_index, (tile_start, tile_stop) in enumerate(tile_ranges):
        tile_points = tile_stop - tile_start
        if tile_index < completed_tiles:
            continue
        if reporter is not None:
            reporter.status(
                f"SDE time-streamed tile {tile_index + 1}/{len(tile_ranges)} "
                f"(points {tile_start + 1}-{tile_stop})",
                stage="sampling",
            )
        reducers = (
            _PointReducers(
                {name: node_ids[name] for name in reducer_names},
                analysers,
                graph_nodes,
                point_count=tile_points,
                context=context,
            )
            if compiled
            else None
        )
        if resume_tile == tile_index and resume is not None and resume_batch > 0:
            # A tile that already merged batches of this run carries their
            # reducer state; a tile that starts from its first batch restores
            # nothing, so no batch of the previous tile can be merged twice.
            if reducers is not None:
                if not isinstance(resume.reducers, Mapping) or not resume.reducers:
                    raise SdeCheckpointCorruptError(
                        f"the committed snapshot names tile {tile_index}, batch "
                        f"{resume_batch} as the next work unit but holds no "
                        "trajectory reducer state for it"
                    )
                reducers.restore(resume.reducers)
        for batch_index, batch_start in enumerate(range(0, point_n_traj, batch_size)):
            batch_stop = min(batch_start + batch_size, point_n_traj)
            batch_count = batch_stop - batch_start
            if (
                resume is not None
                and tile_index == resume_tile
                and batch_index < resume_batch
            ):
                # Already merged into the reducer state this run restored.
                continue
            cancellation = getattr(context, "cancellation", None)
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            if batch_start % group_size:
                raise StreamedPlanUnavailableError(
                    "trajectory batch boundaries must align with logical RNG groups"
                )
            first_group = batch_start // group_size
            last_group = (batch_stop - 1) // group_size
            batch_group_counts = tuple(
                min(batch_stop, (group + 1) * group_size) - group * group_size
                for group in range(first_group, last_group + 1)
            )
            seeds = tuple(
                _rng_group_seed(master_seed, point, group)
                for point in range(tile_start, tile_stop)
                for group in range(first_group, last_group + 1)
            )
            group_counts = batch_group_counts * tile_points
            if reporter is not None and int(plan.trajectory_batch_count) > 1:
                reporter.status(
                    f"SDE time-streamed trajectory batch {batch_index + 1}/"
                    f"{plan.trajectory_batch_count}",
                    stage="sampling",
                )
            if adapter is not None:
                batch_scope = adapter.trajectory_tile(
                    tile_start, tile_stop, batch_start, batch_stop
                )
            else:
                batch_scope = engine._trajectory_batch_scope(
                    batch_start, batch_stop, point_n_traj
                )
            unit_record = {
                "tile_index": int(tile_index),
                "tile_start": int(tile_start),
                "tile_stop": int(tile_stop),
                "tile_points": int(tile_points),
                "batch_index": int(batch_index),
                "batch_start": int(batch_start),
                "batch_stop": int(batch_stop),
                "batch_count": int(batch_count),
            }
            completed_before = {
                "tiles": int(tile_index),
                "points": int(tile_start),
                "units": int(tile_index * batches_per_tile + batch_index),
                "batches_in_tile": int(batch_index),
                "trajectory_samples": int(trajectory_samples),
            }
            restore_time = (
                resume_time
                if resume_time is not None
                and tile_index == resume_tile
                and batch_index == resume_batch
                else None
            )
            with batch_scope:
                state_schedule = TimeConsumerSchedule(
                    compiled,
                    plan=plan,
                    backend=backend,
                    point_indices=range(tile_start, tile_stop),
                    n_traj_per_point=batch_count,
                    dt=sample_dt,
                    t0=float(config.t0),
                    planned_samples=planned_samples,
                    dtype=_sample_dtype(backend),
                    reporter=reporter,
                    cancellation=cancellation,
                    context=context,
                    trajectory_start=batch_start,
                )
                try:
                    if restore_time is not None:
                        state_schedule.restore_states(restore_time["consumers"])
                    sink = None
                    if checkpointing and checkpoint_level == "time":
                        sink = _TimeSnapshotSink(
                            interval=(
                                None
                                if checkpoint_plan is None
                                else checkpoint_plan.time_interval_steps
                            ),
                            total_steps=int(time_grid.total_steps),
                            commit=lambda integration,
                            _unit=unit_record,
                            _done=(completed_before),
                            _schedule=state_schedule,
                            _reducers=reducers: (
                                _commit_time_snapshot(
                                    integration,
                                    unit=_unit,
                                    completed=_done,
                                    schedule=_schedule,
                                    reducers=_reducers,
                                )
                            ),
                        )
                    run = run_sde_streamed(
                        engine,
                        model,
                        config.ic if config.ic is not None else data,
                        {
                            "t0": 0.0,
                            "observation_start": float(config.t0),
                            "dt": dt,
                            "steps": int(time_grid.total_steps),
                        },
                        int(batch_count * tile_points),
                        schedule=schedule,
                        chunk_steps=chunk_steps,
                        consumers=state_schedule,
                        point_count=tile_points,
                        n_traj_per_point=batch_count,
                        trajectory_start=batch_start,
                        backend=backend,
                        seed=master_seed,
                        rng_group_seeds=seeds,
                        rng_group_size=group_size,
                        rng_group_counts=group_counts,
                        observers=dict(observers),
                        cancellation=cancellation,
                        resume=(
                            None
                            if restore_time is None
                            else restore_time["integration"]
                        ),
                        snapshot_sink=sink,
                    )
                finally:
                    # A model kernel may cache output/noise buffers across
                    # calls; drop them at the batch boundary before the next
                    # batch allocates its own, so no block of this batch is
                    # carried into the next one. Releasing them waits for the
                    # stream that produced them and therefore can fail; the
                    # consumer states are released either way, and the failure
                    # reaches the caller instead of being reported as a
                    # finished batch (an error raised while another exception
                    # is in flight keeps that exception as its ``__context__``).
                    try:
                        release_kernel_buffers = getattr(
                            model, "release_kernel_buffers", None
                        )
                        if callable(release_kernel_buffers):
                            release_kernel_buffers()
                    finally:
                        state_schedule.release()
            for name in observers:
                payload = run.observer_payloads.get(name)
                if payload is None:
                    raise RuntimeError(
                        f"observer {name!r} returned no typed batch payload"
                    )
                if tile_points > 1:
                    point_payloads = observers[name].split_payload(
                        payload, [batch_count] * tile_points
                    )
                else:
                    point_payloads = [payload]
                for point_offset, point_payload in enumerate(point_payloads):
                    observer_batches[name][tile_start + point_offset].append(
                        point_payload
                    )
            if reducers is not None:
                for item in compiled:
                    if item.is_transform:
                        # A chunk-local transform emits views for its
                        # successors, never a typed product of its own.
                        continue
                    batch_products = run.products.get(item.label, [])
                    if len(batch_products) != tile_points:
                        raise StreamedPlanUnavailableError(
                            f"time consumer {item.label!r} produced "
                            f"{len(batch_products)} point products for a tile of "
                            f"{tile_points} points"
                        )
                    for point_offset, product in enumerate(batch_products):
                        reducers.consume(item, point_offset, product, reporter)
            if not result_meta:
                result_meta.update(run.meta)
            trajectory_samples += int(run.valid_samples) * batch_count * tile_points
            last_batch = batch_index + 1 >= batches_per_tile
            del run
            engine._release_backend_pool()
            # -- the completed tile -------------------------------------------------
            tile_payload: dict[str, Any] | None = None
            if last_batch and reducers is not None:
                point_products = [
                    reducers.finalize(index) for index in range(tile_points)
                ]
                tile_result = (
                    _concat_products(point_products, stack=True)
                    if grid is not None or tile_points > 1
                    else point_products[0]
                )
                tile_products.append(tile_result)
                if checkpointing:
                    encoded = {
                        str(name): encode_product(dataset)
                        for name, dataset in sorted(tile_result.items())
                    }
                    tile_payload = {
                        "index": int(tile_index),
                        "point_range": [int(tile_start), int(tile_stop)],
                        "products": encoded,
                    }
                    staged_refs.append(
                        staged_tile_ref(
                            index=tile_index,
                            key=TILE_KEY_PREFIX + str(tile_index),
                            point_range=(tile_start, tile_stop),
                            products=encoded,
                        )
                    )
            if not checkpointing:
                continue
            # -- commit point (§10) ------------------------------------------
            if last_batch:
                completed = {
                    "tiles": int(tile_index + 1),
                    "points": int(tile_stop),
                    "units": int((tile_index + 1) * batches_per_tile),
                    "batches_in_tile": 0,
                    "trajectory_samples": int(trajectory_samples),
                }
                next_unit = (
                    {
                        "tile_index": int(tile_index + 1),
                        "tile_start": int(tile_ranges[tile_index + 1][0]),
                        "tile_stop": int(tile_ranges[tile_index + 1][1]),
                        "tile_points": int(
                            tile_ranges[tile_index + 1][1]
                            - tile_ranges[tile_index + 1][0]
                        ),
                        "batch_index": 0,
                        "batch_start": 0,
                        "batch_stop": min(batch_size, point_n_traj),
                        "batch_count": min(batch_size, point_n_traj),
                    }
                    if tile_index + 1 < len(tile_ranges)
                    else None
                )
            else:
                completed = {
                    "tiles": int(tile_index),
                    "points": int(tile_start),
                    "units": int(tile_index * batches_per_tile + batch_index + 1),
                    "batches_in_tile": int(batch_index + 1),
                    "trajectory_samples": int(trajectory_samples),
                }
                next_batch_start = batch_start + batch_count
                next_unit = {
                    "tile_index": int(tile_index),
                    "tile_start": int(tile_start),
                    "tile_stop": int(tile_stop),
                    "tile_points": int(tile_points),
                    "batch_index": int(batch_index + 1),
                    "batch_start": int(next_batch_start),
                    "batch_stop": int(min(next_batch_start + batch_size, point_n_traj)),
                    "batch_count": int(
                        min(next_batch_start + batch_size, point_n_traj)
                        - next_batch_start
                    ),
                }
            _commit_snapshot(
                cursor={
                    "level": "batch",
                    "next_unit": next_unit,
                    "completed": completed,
                    "time": None,
                },
                # A completed tile's reducers are finalized and their products
                # staged: what the next tile needs is a fresh reducer, never the
                # state of the tile that just finished.
                reducers_payload=(
                    None if reducers is None or last_batch else reducers.checkpoint()
                ),
                tile_index=tile_index,
                tile_payload=tile_payload,
            )

    if not result_meta:
        result_meta = {}
    result_meta.update(
        {
            "params": dict(getattr(model, "params", {})),
            "rng_master_seed": master_seed,
            "rng_master_seed_source": (
                "configured"
                if config.seed is not None
                else ("recovered" if seed_recovered else "drawn")
            ),
            "rng_strategy": plan.rng_strategy,
            "drop_trajectory_reason": "time_streamed_record",
            "trajectory_batch_size": batch_size,
            "trajectory_batch_count": int(plan.trajectory_batch_count),
            "execution_plan": plan.to_dict(),
        }
    )
    if observers:
        merged_payloads = {
            name: [
                observers[name].merge_payloads(observer_batches[name][point])
                for point in range(point_count)
            ]
            for name in observers
        }
        if grid is None and point_count == 1:
            merged_payloads = {
                name: payloads[0] for name, payloads in merged_payloads.items()
            }
        result_meta["observer_payloads"] = merged_payloads

    products: dict[str, Any] = {}
    if tile_products:
        products = _concat_products(tile_products, stack=False)
    scan_axes: dict[str, Any] = dict(grid.axes) if grid is not None else {}
    scan_shape = grid.shape if grid is not None else ()
    combine = grid.combine if grid is not None else None
    if post_graph is not None and products:
        from qphase_sde.products import add_scan_parameter_coordinates

        if grid is not None:
            products = {
                name: add_scan_parameter_coordinates(product, flat_coordinates)
                for name, product in products.items()
            }
        source = SDEDataBundle(
            products,
            engine._job_provenance(grid=grid),
            scan_axes=scan_axes,
            scan_shape=scan_shape,
            meta={
                **result_meta,
                **({} if combine is None else {"scan_combine": combine}),
            },
        )
        completed_nodes = {
            node_id: {
                output.name: products[output.name]
                for output in graph_nodes[node_id].outputs
                if output.name in products
            }
            for node_id in sorted(completed_ids)
        }
        analysed = _run_typed_analyze(
            engine,
            source,
            context=context,
            completed_nodes=completed_nodes,
            graph=post_graph,
        )
        return analysed
    return SDEDataBundle(
        products,
        engine._job_provenance(grid=grid),
        scan_axes=scan_axes,
        scan_shape=scan_shape,
        meta={
            **result_meta,
            "mode": "simulate_analyze" if analysers else "simulate",
            "execution": "product_graph",
            **({} if combine is None else {"scan_combine": combine}),
        },
    )
