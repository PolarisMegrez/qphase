"""T06: time phases and the six plan-time graph checks.

Every case builds a real ``ProductGraph`` plus analyser declarations and asks
the planner. Nothing here branches on a plugin name: the phases, the sharing of
a transform instance and the blocking reasons all come from the declarations
and the declared product kinds.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from qphase.data import (
    DataKind,
    ExternalInputBinding,
    GraphEdge,
    ProductDeclaration,
    ProductGraph,
    ProductNode,
    ProductRequirement,
)
from qphase_sde.contracts.analyser import (
    AnalyserExecutionCapabilities,
    AnalyserWorkspaceEstimate,
    TimeStreamingDeclaration,
)
from qphase_sde.engine import EngineConfig
from qphase_sde.planning import (
    CHUNK,
    SCAN_FINALIZE,
    TIME_REDUCTION,
    SDEMemoryPlanningError,
    build_execution_plan,
    typed_time_scope,
)

from ..conftest import StubTimeConsumer

MIB = 1024**2


class _Backend:
    config = SimpleNamespace(float_dtype="float64")

    def backend_name(self):
        return "cupy"


class _Model:
    name = "scope_model"
    n_modes = 3
    noise_dim = 6
    params: dict = {}


class _Integrator:
    config = SimpleNamespace(chunk_steps=2048)


class _Writer:
    """A storage provider that really can append samples (test double)."""

    def __init__(self, *, production_ready=True):
        from qphase.data import IncrementalWriteCapabilities

        self.capabilities = IncrementalWriteCapabilities(
            provider_id="fake-incremental/1",
            incremental_write=True,
            production_ready=production_ready,
            resume_positions=False,
            reason="test double",
        )

    def incremental_capabilities(self):
        return self.capabilities


class _TimeAnalyser:
    """Analyser double whose whole behaviour is its declaration."""

    def __init__(
        self,
        *,
        declaration=None,
        reducer=False,
        scan_tiling=True,
        materialized_axis=False,
        config=None,
    ):
        self.declaration = declaration
        self.reducer_enabled = reducer
        self.scan_tiling = scan_tiling
        self.materialized_axis = materialized_axis
        self.config = config

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=self.scan_tiling,
            supports_time_streaming=self.declaration is not None,
            requires_materialized_time_axis=self.materialized_axis,
            time_streaming=self.declaration,
        )

    def workspace(self, request):
        del request
        return AnalyserWorkspaceEstimate()

    def time_consumer(self):
        if self.declaration is None:
            return None
        return StubTimeConsumer(self.declaration)

    def reducer(self):
        return object() if self.reducer_enabled else None


def _streaming(*, reducer=False, scan_tiling=True, **declaration):
    return _TimeAnalyser(
        declaration=TimeStreamingDeclaration(**declaration),
        reducer=reducer,
        scan_tiling=scan_tiling,
    )


def _trajectories_binding(consumer):
    return ExternalInputBinding(
        consumer=consumer,
        requirement="trajectories",
        source="input",
        product="trajectories",
    )


def _series_node(node_id, *, outputs=("signal",), quantity="sampled_observable"):
    return ProductNode(
        node_id=f"analyser.{node_id}",
        producer="analyser:transform",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[
            ProductDeclaration(
                name=name,
                kind=DataKind.TIME_SERIES,
                quantity=quantity,
                fields=["value", "valid_length"],
            )
            for name in outputs
        ],
    )


def _statistics_node(node_id, *, requirement="signal", outputs=("statistics",)):
    return ProductNode(
        node_id=f"analyser.{node_id}",
        producer="analyser:statistics",
        requirements=[
            ProductRequirement(
                name=requirement,
                kind=DataKind.TIME_SERIES,
                quantity="sampled_observable",
                value_domain="real",
                required_fields=["value", "valid_length"],
            )
        ],
        outputs=[
            ProductDeclaration(name=name, kind=DataKind.STATISTICS) for name in outputs
        ],
    )


def _parallel_graph():
    """Trajectories -> moment_statistics and trajectories -> trajectory_statistics."""
    moments = ProductNode(
        node_id="analyser.moments",
        producer="analyser:statistics",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[ProductDeclaration(name="moments", kind=DataKind.STATISTICS)],
    )
    statistics = ProductNode(
        node_id="analyser.statistics",
        producer="analyser:statistics",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[ProductDeclaration(name="statistics", kind=DataKind.STATISTICS)],
    )
    return ProductGraph(
        nodes=[moments, statistics],
        external_inputs=[
            _trajectories_binding("analyser.moments"),
            _trajectories_binding("analyser.statistics"),
        ],
    )


def _fanout_graph(reducers=("first", "second")):
    """Trajectories -> transform -> {reducers}."""
    nodes = [_series_node("transform")]
    edges = []
    bindings = [_trajectories_binding("analyser.transform")]
    for name in reducers:
        nodes.append(_statistics_node(name))
        edges.append(
            GraphEdge(
                producer="analyser.transform",
                product="signal",
                consumer=f"analyser.{name}",
                requirement="signal",
            )
        )
    return ProductGraph(nodes=nodes, edges=edges, external_inputs=bindings)


def _plan(
    *,
    graph,
    analysers,
    config=None,
    storage_provider="npz/3",
    device_memory=(80 * 1024**3, 80 * 1024**3),
    memory_limit_mib=16384,
):
    return build_execution_plan(
        config=config
        or EngineConfig(
            t0=0.0,
            t1=20.48,
            dt=0.01,
            n_traj=4,
            seed=11,
            rng_group_size=4,
            time_streaming="required",
            trajectory_output=None,
        ),
        grid=None,
        model=_Model(),
        backend=_Backend(),
        integrator=_Integrator(),
        analysers=analysers,
        resources=SimpleNamespace(
            gpu_memory_fraction=0.75, memory_limit_mib=memory_limit_mib
        ),
        device_memory=device_memory,
        product_graph=graph,
        job="scope",
        storage_provider=storage_provider,
    )


# ---------------------------------------------------------------------------
# the four phases
# ---------------------------------------------------------------------------


def test_phases_follow_declared_product_kinds_and_dependencies():
    graph = _fanout_graph(reducers=("first", "second"))
    post = ProductNode(
        node_id="analyser.report",
        producer="analyser:report",
        requirements=[ProductRequirement(name="statistics", kind=DataKind.STATISTICS)],
        outputs=[ProductDeclaration(name="report", kind=DataKind.STATISTICS)],
    )
    graph = graph.model_copy(
        update={
            "nodes": [*graph.nodes, post],
            "edges": [
                *graph.edges,
                GraphEdge(
                    producer="analyser.first",
                    product="statistics",
                    consumer="analyser.report",
                    requirement="statistics",
                ),
            ],
        }
    )
    analysers = {
        "transform": _streaming(real_channels=3),
        "first": _streaming(real_channels=3, reducer=True),
        "second": _streaming(real_channels=3),
        "report": _TimeAnalyser(),
    }

    scope = typed_time_scope(graph, analysers, analysis_stride=1)

    assert scope.phase_of("analyser.transform") == CHUNK
    assert scope.phase_of("analyser.first") == TIME_REDUCTION
    assert scope.phase_of("analyser.second") == TIME_REDUCTION
    # A node over complete per-trajectory statistics with a reducer merges per
    # parameter point; the report without one finalizes on complete products.
    assert scope.phase_of("analyser.report") == SCAN_FINALIZE
    assert not scope.blockers


# ---------------------------------------------------------------------------
# check 1: parallel consumers of the record share one chunk production
# ---------------------------------------------------------------------------


def test_parallel_moment_and_trajectory_statistics_share_one_chunk_stream():
    graph = _parallel_graph()
    analysers = {
        "moments": _streaming(statistical_blocks=2),
        "statistics": _streaming(statistical_blocks=4, retains_covariance=True),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=1)

    assert scope.time_reduction_nodes == {
        "analyser.moments",
        "analyser.statistics",
    }
    assert scope.record_consumers == ("analyser.moments", "analyser.statistics")
    assert scope.statistical_blocks == 4
    assert not scope.blockers

    plan = _plan(graph=graph, analysers=analysers)
    time_plan = plan.time_plan
    assert time_plan is not None and time_plan.streaming
    # One integration pass per chunk serves both consumers: the call limit is
    # the chunk count, never twice it.
    steps = plan.steps
    assert time_plan.time_chunk_count == math.ceil(
        steps / _Integrator.config.chunk_steps
    )
    assert time_plan.integration_call_limit == time_plan.time_chunk_count
    assert time_plan.record_consumers == (
        "analyser.moments",
        "analyser.statistics",
    )


# ---------------------------------------------------------------------------
# check 2: a transform fanned out to several reducers runs once per instance
# ---------------------------------------------------------------------------


def test_shared_transform_feeds_two_reducers_and_runs_once():
    graph = _fanout_graph()
    analysers = {
        "transform": _streaming(real_channels=12),
        "first": _streaming(real_channels=12, reducer=True),
        "second": _streaming(real_channels=12),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=1)

    assert scope.chunk_nodes == {"analyser.transform"}
    assert scope.time_reduction_nodes == {
        "analyser.first",
        "analyser.second",
    }
    transform = next(
        node for node in scope.phases if node.node_id == "analyser.transform"
    )
    assert transform.fan_out == 2
    assert len([node for node in scope.phases if node.phase == CHUNK]) == 1

    plan = _plan(graph=graph, analysers=analysers)
    assert plan.time_plan is not None
    assert plan.time_plan.chunk_nodes == ("analyser.transform",)
    # One node plan per graph node: the shared transform is not duplicated for
    # its two successors.
    assert [node.node_id for node in plan.node_plans].count("analyser.transform") == 1


def test_two_instances_of_one_plugin_stay_distinct_time_nodes():
    graph = _fanout_graph(reducers=("first",))
    second_transform = _series_node("mirror")
    graph = graph.model_copy(
        update={
            "nodes": [*graph.nodes, second_transform],
            "external_inputs": [
                *graph.external_inputs,
                _trajectories_binding("analyser.mirror"),
            ],
        }
    )
    analysers = {
        "transform": _streaming(),
        "mirror": _streaming(),
        "first": _streaming(reducer=True),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=1)
    assert scope.chunk_nodes == {"analyser.transform", "analyser.mirror"}


# ---------------------------------------------------------------------------
# check 3: the real channel contract of a transform is preserved
# ---------------------------------------------------------------------------


def test_real_channel_contract_mismatch_is_located():
    transform = ProductNode(
        node_id="analyser.transform",
        producer="analyser:transform",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[ProductDeclaration(name="signal", kind=DataKind.TIME_SERIES)],
    )
    graph = ProductGraph(
        nodes=[transform, _statistics_node("statistics")],
        edges=[
            GraphEdge(
                producer="analyser.transform",
                product="signal",
                consumer="analyser.statistics",
                requirement="signal",
            )
        ],
        external_inputs=[_trajectories_binding("analyser.transform")],
    )
    analysers = {"transform": _streaming(), "statistics": _streaming()}
    scope = typed_time_scope(graph, analysers, analysis_stride=1, job="channel")
    blocker = next(
        item for item in scope.blockers if item.code == "channel_contract_mismatch"
    )
    assert blocker.job == "channel"
    assert blocker.label == "statistics"
    assert blocker.products == ("signal",)
    assert "valid_length" in blocker.reason
    assert blocker.blocked_axis == "time"
    assert blocker.remedy

    with pytest.raises(SDEMemoryPlanningError, match="valid_length"):
        _plan(graph=graph, analysers=analysers)


def test_real_readout_plugins_satisfy_the_channel_contract():
    """The migrated readouts declare real channels and are time-streamable.

    The two plugins now come from the SDE package: the channel contract holds
    and the ``transform -> reduction`` chain has no blocker at all, so the pair
    of §7.2 is a legal streamed plan instead of a fallback.
    """
    from qphase_sde.analyser.multitime_observable import (
        MultitimeObservableAnalyser as MultitimeObservable,
    )
    from qphase_sde.analyser.trajectory_statistics import (
        TrajectoryStatisticsAnalyser as TrajectoryStatistics,
    )
    from qphase_sde.planning.streaming import typed_time_scope as scope_of

    transform = MultitimeObservable(
        observables={"lag": [{"factors": [{"mode": 0, "lag": 1}], "part": "real"}]},
        units="occupation",
    )
    reducer = TrajectoryStatistics(channels=["lag"], time_blocks=2)
    graph = ProductGraph(
        nodes=[
            ProductNode(
                node_id="analyser.lagged",
                producer="analyser:multitime_observable",
                requirements=list(transform.input_requirements()),
                outputs=list(transform.output_specs(label="lagged")),
            ),
            ProductNode(
                node_id="analyser.summary",
                producer="analyser:trajectory_statistics",
                requirements=list(reducer.input_requirements()),
                outputs=list(reducer.output_specs(label="summary")),
            ),
        ],
        edges=[
            GraphEdge(
                producer="analyser.lagged",
                product="lagged",
                consumer="analyser.summary",
                requirement="signal",
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.lagged",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )
    scope = scope_of(
        graph, {"lagged": transform, "summary": reducer}, analysis_stride=1
    )
    assert scope.blockers == ()
    assert scope.phase_of("analyser.lagged") == CHUNK
    assert scope.phase_of("analyser.summary") == TIME_REDUCTION
    lagged = scope.node_phase("analyser.lagged")
    assert lagged is not None
    assert lagged.anchor_lag_samples == 1
    assert lagged.channel_names == ("lag",)
    assert lagged.units == ("occupation",)
    summary = scope.node_phase("analyser.summary")
    assert summary is not None
    assert summary.input_channel_names == ("lag",)
    assert summary.input_units == ("occupation",)


# ---------------------------------------------------------------------------
# check 4: complete statistics for the final consumer, no chunk product as a
# Job output
# ---------------------------------------------------------------------------


def test_published_chunk_product_requires_an_incremental_writer():
    graph = _fanout_graph(reducers=("first",))
    graph = graph.model_copy(
        update={
            "nodes": [
                node.model_copy(update={"publish_outputs": ["signal"]})
                if node.node_id == "analyser.transform"
                else node
                for node in graph.nodes
            ]
        }
    )
    analysers = {"transform": _streaming(), "first": _streaming(reducer=True)}
    scope = typed_time_scope(graph, analysers, analysis_stride=1)
    assert scope.published_chunk_products == (("analyser.transform", "signal"),)

    auto = EngineConfig(
        t0=0.0,
        t1=20.48,
        dt=0.01,
        n_traj=4,
        seed=11,
        rng_group_size=4,
        time_streaming="auto",
        trajectory_output=None,
    )
    fallback = _plan(graph=graph, analysers=analysers, config=auto)
    assert fallback.time_plan is not None
    assert fallback.time_plan.strategy == "materialized"
    assert any(
        blocker.code == "missing_incremental_writer" and blocker.products == ("signal",)
        for blocker in fallback.time_plan.blockers
    )

    # A provider that really can append samples resolves the same plan.
    streamed = _plan(graph=graph, analysers=analysers, storage_provider=_Writer())
    assert streamed.time_plan is not None
    assert streamed.time_plan.strategy == "time_streamed"


def test_terminal_chunk_product_is_a_published_product():
    """An unconsumed transform output is a terminal (published) product, so it
    needs the same incremental writer as a published trajectory.
    """
    transform = _series_node("transform")
    graph = ProductGraph(
        nodes=[transform], external_inputs=[_trajectories_binding("analyser.transform")]
    )
    scope = typed_time_scope(graph, {"transform": _streaming()}, analysis_stride=1)
    assert scope.published_chunk_products == (("analyser.transform", "signal"),)
    assert not scope.blockers
    with pytest.raises(SDEMemoryPlanningError, match="signal"):
        _plan(graph=graph, analysers={"transform": _streaming()})


def test_final_consumer_sees_complete_statistics_only():
    graph = _fanout_graph(reducers=("first",))
    report = ProductNode(
        node_id="analyser.report",
        producer="analyser:report",
        requirements=[ProductRequirement(name="statistics", kind=DataKind.STATISTICS)],
        outputs=[ProductDeclaration(name="report", kind=DataKind.STATISTICS)],
        publish_outputs=["report"],
    )
    graph = graph.model_copy(
        update={
            "nodes": [*graph.nodes, report],
            "edges": [
                *graph.edges,
                GraphEdge(
                    producer="analyser.first",
                    product="statistics",
                    consumer="analyser.report",
                    requirement="statistics",
                ),
            ],
        }
    )
    analysers = {
        "transform": _streaming(),
        "first": _streaming(reducer=True),
        "report": _TimeAnalyser(),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=1)
    assert not scope.blockers
    assert scope.phase_of("analyser.report") == SCAN_FINALIZE
    report_plan = next(
        node
        for node in _plan(graph=graph, analysers=analysers).node_plans
        if node.node_id == "analyser.report"
    )
    assert report_plan.input_lifetime == "complete_products"
    assert report_plan.output_lifetime == "job_product"
    assert report_plan.published == ("report",)


def test_chunk_output_consumed_as_a_statistic_cannot_reopen_a_chunk_stream():
    """A time-series node reading a complete statistic is rejected."""
    graph = _fanout_graph(reducers=("first",))
    graph = graph.model_copy(
        update={
            "nodes": [
                *graph.nodes,
                ProductNode(
                    node_id="analyser.again",
                    producer="analyser:again",
                    requirements=[
                        ProductRequirement(name="signal", kind=DataKind.TIME_SERIES)
                    ],
                    outputs=[
                        ProductDeclaration(name="signal", kind=DataKind.TIME_SERIES)
                    ],
                ),
            ],
            "edges": [
                *graph.edges,
                GraphEdge(
                    producer="analyser.first",
                    product="statistics",
                    consumer="analyser.again",
                    requirement="signal",
                ),
            ],
        }
    )
    analysers = {
        "transform": _streaming(),
        "first": _streaming(reducer=True),
        "again": _streaming(),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=1)
    codes = {blocker.code for blocker in scope.blockers}
    assert codes == {"chunk_statistics_consumed_by_chunk"}
    blocker = scope.blockers[0]
    assert blocker.label == "again"
    assert blocker.products == ("signal",)


# ---------------------------------------------------------------------------
# check 5: a streaming branch next to a full-segment branch
# ---------------------------------------------------------------------------


def _mixed_graph():
    full_segment = ProductNode(
        node_id="analyser.psd",
        producer="analyser:psd",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[ProductDeclaration(name="psd", kind=DataKind.SPECTRAL)],
    )
    moments = ProductNode(
        node_id="analyser.moments",
        producer="analyser:statistics",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[ProductDeclaration(name="moments", kind=DataKind.STATISTICS)],
    )
    return ProductGraph(
        nodes=[full_segment, moments],
        external_inputs=[
            _trajectories_binding("analyser.psd"),
            _trajectories_binding("analyser.moments"),
        ],
    )


def test_full_segment_branch_blocks_required_and_falls_back_the_whole_graph():
    graph = _mixed_graph()
    streamable = _streaming(real_channels=4)
    full_segment = _TimeAnalyser(materialized_axis=True)
    analysers = {"psd": full_segment, "moments": streamable}

    scope = typed_time_scope(graph, analysers, analysis_stride=1, job="mixed")
    blocker = next(
        item for item in scope.blockers if item.code == "materialized_time_axis"
    )
    assert blocker.label == "psd"
    assert blocker.products == ("psd",)
    assert blocker.missing_capability == "bounded_time_axis_processing"

    with pytest.raises(
        SDEMemoryPlanningError, match="materialized_time_axis|materialized"
    ):
        _plan(graph=graph, analysers=analysers)

    auto = EngineConfig(
        t0=0.0,
        t1=20.48,
        dt=0.01,
        n_traj=4,
        seed=11,
        rng_group_size=4,
        time_streaming="auto",
        trajectory_output=None,
    )
    plan = _plan(graph=graph, analysers=analysers, config=auto)
    assert plan.time_plan is not None
    # Whole-graph fallback: the resource-bounded branch is not streamed either,
    # and V1 never mixes a RAM-cached chunk stream with a full-segment buffer.
    assert plan.time_plan.strategy == "materialized"
    assert plan.time_streaming_resolved == "materialized"
    assert len(plan.time_plan.blockers) == 1
    assert plan.streaming_blockers and "node 'psd'" in plan.streaming_blockers[0]


def test_analyser_without_time_streaming_declaration_blocks_required():
    graph = _parallel_graph()
    analysers = {"moments": _streaming(), "statistics": _TimeAnalyser()}
    with pytest.raises(SDEMemoryPlanningError, match="supports_time_streaming"):
        _plan(graph=graph, analysers=analysers)


# ---------------------------------------------------------------------------
# check 6: shared input, lookahead alignment and unsupported topologies
# ---------------------------------------------------------------------------


def test_different_lookahead_aligns_on_the_global_sample_index():
    graph = _parallel_graph()
    analysers = {
        "moments": _streaming(max_lookahead_samples=0),
        "statistics": _streaming(max_lookahead_samples=4),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=2)
    assert not scope.blockers
    assert scope.max_lookahead_samples == 4
    plan = _plan(
        graph=graph,
        analysers=analysers,
        config=EngineConfig(
            t0=0.0,
            t1=20.48,
            dt=0.01,
            n_traj=4,
            seed=11,
            rng_group_size=4,
            analysis_stride=2,
            time_streaming="required",
            trajectory_output=None,
        ),
    )
    time_plan = plan.time_plan
    assert time_plan is not None
    assert time_plan.max_lag_samples == 4
    assert time_plan.max_delay_steps == 4 * 2
    # A lag of L samples spans L*stride integration steps; the bound counts the
    # chunks that span may cover plus the chunk boundary the anchor starts
    # behind. It is a bound on *analysis* chunks, not on integration calls: an
    # observer splits chunks further, and a non-fused integrator makes one call
    # per step.
    assert time_plan.max_delay_chunks == (
        math.ceil(time_plan.max_delay_steps / time_plan.time_chunk_steps) + 1
    )


def test_delay_bound_counts_the_empty_sample_chunks():
    """C2: the audit example - chunk 4, stride 10, lookahead 1.

    An anchor sample two analysis strides away sits at integration step 10, so
    it is only reached in the third integration chunk (steps 8..12). A bound of
    ``ceil(L*stride/chunk_steps)`` would say 3 and a bound of
    ``ceil(L/max_chunk_samples)`` would say 1; the documented bound counts the
    chunks that really have to pass, including the chunks without a sample.
    """
    graph = _parallel_graph()
    analysers = {
        "moments": _streaming(max_lookahead_samples=0),
        "statistics": _streaming(max_lookahead_samples=1),
    }
    plan = build_execution_plan(
        config=EngineConfig(
            t0=0.0,
            t1=1.0,
            dt=0.01,
            n_traj=4,
            seed=11,
            rng_group_size=4,
            analysis_stride=10,
            time_streaming="required",
            trajectory_output=None,
        ),
        grid=None,
        model=_Model(),
        backend=_Backend(),
        integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=4)),
        analysers=analysers,
        resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=16384),
        device_memory=(80 * 1024**3, 80 * 1024**3),
        product_graph=graph,
        job="delay",
    )
    time_plan = plan.time_plan
    assert time_plan is not None
    assert time_plan.time_chunk_steps == 4
    assert time_plan.max_lag_samples == 1
    assert time_plan.max_delay_steps == 10
    assert time_plan.max_delay_chunks == math.ceil(10 / 4) + 1 == 4

    # The real number of chunks until the anchor arrives: sample index 1 is
    # reached at step 10, which is the third chunk of four steps.
    reached_in_chunk = math.ceil(10 / time_plan.time_chunk_steps)
    assert reached_in_chunk == 3
    assert time_plan.max_delay_chunks >= reached_in_chunk
    # And it is a bound on analysis chunks only: the observer cadence and a
    # non-fused integrator change how many calls the span costs.
    assert time_plan.integration_call_limit == time_plan.time_chunk_count


def test_sampling_stride_misalignment_is_located():
    graph = _fanout_graph(reducers=("first",))
    analysers = {
        "transform": _streaming(sampling_stride=2),
        "first": _streaming(reducer=True),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=1, job="misaligned")
    blocker = next(
        item for item in scope.blockers if item.code == "misaligned_time_axis"
    )
    assert blocker.label == "transform"
    assert blocker.required == "sampling_stride == analysis_stride (1)"
    assert blocker.available == "sampling_stride 2"
    with pytest.raises(SDEMemoryPlanningError, match="misaligned_time_axis|sampling"):
        _plan(graph=graph, analysers=analysers)


def test_analyser_sample_dt_override_is_a_misalignment():
    graph = _fanout_graph(reducers=("first",))
    analysers = {
        "transform": _streaming(),
        "first": _TimeAnalyser(
            declaration=TimeStreamingDeclaration(real_channels=2),
            reducer=True,
            config=SimpleNamespace(dt=0.02),
        ),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=1, sample_dt=0.01)
    blocker = next(
        item for item in scope.blockers if item.code == "misaligned_time_axis"
    )
    assert blocker.label == "first"
    assert "dt=0.02" in blocker.reason


def test_multi_input_time_topology_is_rejected():
    first = _series_node("first")
    second = _series_node("second")
    combine = ProductNode(
        node_id="analyser.combine",
        producer="analyser:combine",
        requirements=[
            ProductRequirement(name="left", kind=DataKind.TIME_SERIES),
            ProductRequirement(name="right", kind=DataKind.TIME_SERIES),
        ],
        outputs=[ProductDeclaration(name="combined", kind=DataKind.STATISTICS)],
    )
    graph = ProductGraph(
        nodes=[first, second, combine],
        edges=[
            GraphEdge(
                producer="analyser.first",
                product="signal",
                consumer="analyser.combine",
                requirement="left",
            ),
            GraphEdge(
                producer="analyser.second",
                product="signal",
                consumer="analyser.combine",
                requirement="right",
            ),
        ],
        external_inputs=[
            _trajectories_binding("analyser.first"),
            _trajectories_binding("analyser.second"),
        ],
    )
    analysers = {
        "first": _streaming(),
        "second": _streaming(),
        "combine": _streaming(),
    }
    scope = typed_time_scope(graph, analysers, analysis_stride=1, job="combine")
    blocker = next(
        item for item in scope.blockers if item.code == "multi_input_time_topology"
    )
    assert blocker.label == "combine"
    assert blocker.required == "one time-varying input per time-phase node"


def test_multi_output_time_topology_is_rejected():
    graph = _fanout_graph(reducers=("first",))
    graph = graph.model_copy(
        update={
            "nodes": [
                node.model_copy(
                    update={
                        "outputs": [
                            *node.outputs,
                            ProductDeclaration(
                                name="signal_2",
                                kind=DataKind.TIME_SERIES,
                                quantity="sampled_observable",
                                fields=["value", "valid_length"],
                            ),
                        ]
                    }
                )
                if node.node_id == "analyser.transform"
                else node
                for node in graph.nodes
            ]
        }
    )
    analysers = {"transform": _streaming(), "first": _streaming(reducer=True)}
    scope = typed_time_scope(graph, analysers, analysis_stride=1)
    blocker = next(
        item for item in scope.blockers if item.code == "multi_output_time_topology"
    )
    assert blocker.products == ("signal", "signal_2")
    assert blocker.required == "one output product per time-phase node"


def test_known_length_segmentation_rejects_a_possible_early_stop():
    graph = _fanout_graph(reducers=("first",))
    analysers = {
        "transform": _streaming(requires_known_length=True),
        "first": _streaming(requires_known_length=True, reducer=True),
    }
    scope = typed_time_scope(
        graph, analysers, analysis_stride=1, observers_present=True
    )
    blocker = next(
        item for item in scope.blockers if item.code == "unknown_length_with_early_stop"
    )
    assert blocker.label == "transform"
    quiet = typed_time_scope(
        graph, analysers, analysis_stride=1, observers_present=False
    )
    assert not quiet.blockers
