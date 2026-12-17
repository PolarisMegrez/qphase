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

Public API
----------
CompiledTimeConsumer
    One time-phase node compiled to a consumer with its column mapping.
TimeConsumerSchedule
    The per-point consumer states of one tile/batch and their lifecycle.
compile_time_consumers
    Compile every time-phase node of a frozen graph.
run_streamed_job
    Run a resolved time-streamed plan end to end and assemble its bundle.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from qphase.data import concat_datasets, stack_datasets

from qphase_sde.contracts.analyser import TimeStreamingDeclaration
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    TimeConsumerContext,
    TimeConsumerSchema,
    owned_copy,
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
from qphase_sde.planning.streaming import CHUNK, TIME_REDUCTION, typed_time_scope
from qphase_sde.result import SDEDataBundle
from qphase_sde.runtime.graph_surgery import _post_batch_graph
from qphase_sde.runtime.rng import _rng_group_seed
from qphase_sde.runtime.simulation_loop import run_sde_streamed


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

    @property
    def needs_own_columns(self) -> bool:
        """Whether this consumer reads a subset of the recorded columns."""
        return self.columns != tuple(range(self.recorded_channels))

    @property
    def is_transform(self) -> bool:
        """Whether this node transforms its input chunk for its successors."""
        return self.capabilities.kind == "transform"


def compile_time_consumers(
    graph: Any,
    analysers: Mapping[str, Any],
    *,
    record_modes: Sequence[int],
    scope: Any | None = None,
    analysis_stride: int = 1,
) -> tuple[CompiledTimeConsumer, ...]:
    """Compile every time-phase node of a frozen graph into a consumer.

    The consumer objects are created once per job, not once per chunk: the
    chunk loop only prepares state, consumes views and finalizes. A node whose
    declaration and implementation disagree is refused here with the same
    contract error the planner reports.

    The returned tuple is in topological order and carries the edges between
    the time-phase nodes, which is what turns a ``chunk -> chunk -> time
    reduction`` graph into a chain the driver can walk without touching the
    graph again.
    """
    recorded = tuple(int(mode) for mode in record_modes)
    if scope is None:
        scope = typed_time_scope(
            graph, dict(analysers), analysis_stride=analysis_stride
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
        support = time_consumer_support(analyser, label=label)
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
        modes, columns = _consumer_modes(analyser, recorded, label=label)
        declared = int(support.declaration.real_channels)
        if declared != len(modes):
            raise StreamedPlanUnavailableError(
                f"analyser {label!r} declares real_channels={declared} but reads "
                f"{len(modes)} channel(s) {list(modes)}; the bounded state the "
                "plan sized would not match the state the consumer keeps"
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
                recorded_channels=len(recorded),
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
    ) -> None:
        self.consumers = tuple(consumers)
        self.plan = plan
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
        self.reporter = reporter
        self.cancellation = cancellation
        self.scheduler = context
        self._states: dict[tuple[str, int], Any] = {}
        self._by_id = {compiled.node_id: compiled for compiled in self.consumers}
        self._roots = tuple(
            compiled for compiled in self.consumers if compiled.predecessor is None
        )
        self._column_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], Any] = {}
        for compiled in self.consumers:
            for point in self.point_indices:
                schema = TimeConsumerSchema(
                    label=compiled.label,
                    modes=compiled.modes,
                    dtype=dtype,
                    n_traj=self.n_traj_per_point,
                    dt=self.dt,
                    t0=self.t0,
                    planned_samples=self.planned_samples,
                    point_index=point,
                    statistical_blocks=compiled.declaration.statistical_blocks,
                )
                self._states[(compiled.node_id, point)] = compiled.consumer.prepare(
                    schema, self.plan, backend
                )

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
        result = self.consume_one(compiled, point, chunk)
        if not compiled.is_transform:
            return
        for view in _validate_views(compiled, result, "consume"):
            for successor in self._successors(compiled):
                self._deliver(successor, point, view)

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
        ``_FixedStepAdvancer._advance_chunked``). A consumer that keeps samples
        beyond the call must declare it (``retains_history`` /
        ``max_history_samples``) — the runtime then hands it an owned copy, and
        the plan has already billed that copy as ``input_history.tail_protection``.
        """
        state = self._states[(compiled.node_id, point)]
        samples = chunk.samples
        columns = self._columns_for(compiled, tuple(chunk.modes))
        if columns is not None:
            samples = samples[:, :, list(columns)]
        if _retains_samples(compiled):
            samples = owned_copy(samples, self.backend)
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
        )
        context = self._context(compiled, point)
        context.raise_if_cancelled()
        return compiled.consumer.consume(view, state, context)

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
                emitted = compiled.consumer.finalize(state, end)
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
        tail = compiled.consumer.finalize(state, end)
        for view in _validate_views(compiled, tail, "finalize"):
            for successor in self._successors(compiled):
                self._deliver(successor, point, view)

    def release(self) -> None:
        """Drop every state of this schedule and release plugin resources."""
        for compiled in self.consumers:
            closer = getattr(compiled.consumer, "close", None)
            for point in self.point_indices:
                state = self._states.pop((compiled.node_id, point), None)
                if state is not None and callable(closer):
                    closer(state)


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


def _retains_samples(compiled: CompiledTimeConsumer) -> bool:
    """Whether a consumer declared that it keeps samples across chunks."""
    capabilities = compiled.capabilities
    return bool(
        capabilities.retains_history
        or int(capabilities.max_history_samples) > 0
        or int(capabilities.max_lookahead_samples) > 0
    )


def _validate_views(
    compiled: CompiledTimeConsumer, value: Any, stage: str
) -> tuple[TimeChunk, ...]:
    """Normalize the views a transform returned from consume/finalize.

    A transform returns ``None``, one :class:`TimeChunk`, or a sequence of
    them, in delivery order. Anything else is a contract violation, not an
    empty result: silently dropping a transform output would lose a product.
    """
    if value is None:
        return ()
    if isinstance(value, TimeChunk):
        return (value,)
    if isinstance(value, (list, tuple)):
        views: list[TimeChunk] = []
        for item in value:
            if not isinstance(item, TimeChunk):
                raise StreamedPlanUnavailableError(
                    f"time transform {compiled.label!r} returned a "
                    f"{type(item).__name__} from {stage}(); a transform may only "
                    "return TimeChunk views (or None) for its successors"
                )
            views.append(item)
        return tuple(views)
    raise StreamedPlanUnavailableError(
        f"time transform {compiled.label!r} returned a {type(value).__name__} "
        f"from {stage}(); a transform may only return TimeChunk views (or None) "
        "for its successors"
    )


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
    if graph is not None:
        time_scope = typed_time_scope(
            graph,
            analysers,
            analysis_stride=analysis_stride,
            sample_dt=sample_dt,
            observers=dict(observers),
        )
        compiled = compile_time_consumers(
            graph,
            analysers,
            record_modes=record_modes,
            scope=time_scope,
        )
        _require_streamable_runtime(plan, compiled, time_scope)

    adapter = None if grid is None else SDEParameterGridAdapter(engine, grid)
    point_count = 1 if grid is None else int(grid.size)
    point_n_traj = (
        int(adapter.base_n_traj) if adapter is not None else int(config.n_traj)
    )
    tile_size = max(1, int(plan.scan_tile_size))
    batch_size = max(1, int(plan.trajectory_batch_size))
    group_size = max(1, int(plan.logical_rng_group_size))
    master_seed = (
        config.seed
        if config.seed is not None
        else (int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0]))
    )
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
    tiles = list(range(0, point_count, tile_size))
    for tile_index, tile_start in enumerate(tiles):
        tile_stop = min(tile_start + tile_size, point_count)
        tile_points = tile_stop - tile_start
        if reporter is not None:
            reporter.status(
                f"SDE time-streamed tile {tile_index + 1}/{len(tiles)} "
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
        for batch_index, batch_start in enumerate(range(0, point_n_traj, batch_size)):
            batch_stop = min(batch_start + batch_size, point_n_traj)
            batch_count = batch_stop - batch_start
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
                )
                try:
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
                    )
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
            del run
            engine._release_backend_pool()
        if reducers is not None:
            point_products = [reducers.finalize(index) for index in range(tile_points)]
            tile_result = (
                _concat_products(point_products, stack=True)
                if grid is not None or tile_points > 1
                else point_products[0]
            )
            tile_products.append(tile_result)

    if not result_meta:
        result_meta = {}
    result_meta.update(
        {
            "params": dict(getattr(model, "params", {})),
            "rng_master_seed": master_seed,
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
