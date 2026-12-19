"""M10a P0-2: a materialized node is billed for the work it really does.

The fused streaming reduction runs only for a node of a *time-streamed* plan.
A materialized plan calls the plugin's ``execute`` on the whole record, which
allocates the analyser's own temporaries: the moment path materializes
``abs``, the occupation products and the ``einsum`` contraction over
``time_chunk_samples`` windows and keeps its float64 accumulators, and the
trajectory path materializes an ``evaluate_multitime`` window and folds it into
``StatisticsAccumulatorCore``. Billing those nodes from the fused kernel's
zero scratch described a path that never runs — a budget regression.

These cases fix the three configurations the audit names: an explicit
``time_streaming: "off"``, an ``auto`` plan that falls back to the materialized
path because the graph contains a plugin without a streaming declaration, and
the same configuration planned both ways. In every case the reported node plan
must agree with the implementation that really runs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from qphase.data import (
    DataKind,
    ExternalInputBinding,
    ProductDeclaration,
    ProductGraph,
    ProductNode,
    ProductRequirement,
)
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.analyser.trajectory_statistics import (
    StatisticsConfig,
    TrajectoryStatisticsAnalyser,
)
from qphase_sde.contracts.analyser import (
    AnalyserExecutionCapabilities,
    AnalyserWorkspaceEstimate,
    TimeStreamingDeclaration,
)
from qphase_sde.engine import EngineConfig
from qphase_sde.numerics.reduction_cuda import FUSED_IMPLEMENTATION
from qphase_sde.planning import build_execution_plan
from qphase_sde.planning.memory import resolved_node_reduction

from ..conftest import StubTimeConsumer

GIB = 1024**3
MIB = 1024**2
TRAJ = 52
STEPS = 400
CHUNK_SAMPLES = 128
MODES = 3
BLOCKS = 4


class _Model:
    name = "workspace_model"
    n_modes = 3
    noise_dim = 6
    params: dict = {}


class _Integrator:
    config = SimpleNamespace(chunk_steps=2048)


class _Backend:
    config = SimpleNamespace(float_dtype="float64")

    @staticmethod
    def backend_name() -> str:
        return "cupy"


def _readout(modes: int = MODES, lag: int = 1) -> dict[str, list[dict]]:
    outputs: dict[str, list[dict]] = {}
    for k in range(modes):
        for part in ("real", "imag"):
            outputs[f"left_{k}_{part}"] = [
                dict(
                    factors=[dict(mode=1, conjugate=True), dict(mode=k, lag=lag)],
                    scale=1.0,
                    part=part,
                )
            ]
    return outputs


def _moment(**overrides):
    config = dict(
        modes=list(range(MODES)),
        time_blocks=BLOCKS,
        min_block_samples=8,
        time_chunk_samples=CHUNK_SAMPLES,
    )
    config.update(overrides)
    return MomentStatisticsAnalyser(MomentStatisticsConfig(**config))


def _statistics(**overrides):
    config = dict(
        observables=_readout(),
        time_blocks=BLOCKS,
        time_chunk_samples=CHUNK_SAMPLES,
    )
    config.update(overrides)
    return TrajectoryStatisticsAnalyser(StatisticsConfig(**config))


class _PlainAnalyser:
    """A third-party analyser with no time-streaming declaration at all."""

    name = "plain_analyser"

    def __init__(self) -> None:
        self.declaration = TimeStreamingDeclaration()

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(supports_trajectory_batching=False)

    def input_requirements(self):
        return [
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ]

    def output_specs(self, *, label: str):
        return [
            ProductDeclaration(
                name=label,
                kind=DataKind.STATISTICS,
                quantity="moments",
                fields=["n"],
            )
        ]

    def workspace(self, request):
        del request
        return AnalyserWorkspaceEstimate(device_bytes=1 * MIB)

    def time_consumer(self):
        return StubTimeConsumer(self.declaration)

    def execute(self, inputs, *, backend, label, metadata=None, context=None):
        del inputs, backend, label, metadata, context
        return {}


def _graph(analysers: dict[str, object]) -> ProductGraph:
    nodes = []
    bindings = []
    for label, analyser in analysers.items():
        requirement = analyser.input_requirements()[0]
        nodes.append(
            ProductNode(
                node_id=f"analyser.{label}",
                producer=f"analyser:{analyser.name}",
                requirements=list(analyser.input_requirements()),
                outputs=list(analyser.output_specs(label=label)),
            )
        )
        bindings.append(
            ExternalInputBinding(
                consumer=f"analyser.{label}",
                requirement=requirement.name,
                source="input",
                product="trajectories",
            )
        )
    return ProductGraph(nodes=nodes, edges=[], external_inputs=bindings)


def _plan(analysers: dict[str, object], *, mode: str, budget_mib: int = 16384):
    return build_execution_plan(
        config=EngineConfig(
            t0=0.0,
            t1=STEPS * 0.01,
            dt=0.01,
            n_traj=TRAJ,
            seed=127,
            rng_group_size=TRAJ,
            analysis_stride=1,
            time_streaming=mode,
            trajectory_batching="off",
            trajectory_output=None,
        ),
        grid=None,
        model=_Model(),
        backend=_Backend(),
        integrator=_Integrator(),
        analysers=analysers,
        resources=SimpleNamespace(
            gpu_memory_fraction=0.75, memory_limit_mib=budget_mib
        ),
        device_memory=(80 * GIB, 80 * GIB),
        product_graph=_graph(analysers),
        job="m10a-workspace",
    )


def _phases(analysers: dict[str, object]):
    """Return the resolved time scope of the same graph the planner is given."""
    from qphase_sde.planning.streaming import typed_time_scope

    scope = typed_time_scope(
        _graph(analysers),
        analysers,
        analysis_stride=1,
        sample_dt=0.01,
        record_modes=tuple(range(MODES)),
        record_dtype="complex128",
        n_traj=TRAJ,
        planned_samples=STEPS + 1,
    )
    return {node.node_id: node for node in scope.phases}


def _node(plan, label: str):
    for node in plan.node_plans:
        if node.analyser == label:
            return node
    raise AssertionError(f"no node plan for {label!r}")


def _materialized_estimates(analysers, *, delivery: int):
    """Return the estimators' own materialized formula for the same stream."""
    from qphase_sde.contracts.analyser import AnalyserWorkspaceRequest

    out = {}
    for label, analyser in analysers.items():
        request = AnalyserWorkspaceRequest(
            trajectory_bytes=TRAJ * delivery * MODES * 16,
            n_traj=TRAJ,
            saved_samples=delivery,
            n_channels=MODES,
            real_itemsize=8,
            backend_name="cupy",
            total_n_traj=TRAJ,
            chunk_samples=0,
            time_streamed=False,
            reduction=None,
        )
        out[label] = analyser.workspace(request).device_bytes
    return out


# ---------------------------------------------------------------------------
# the three configurations
# ---------------------------------------------------------------------------


def test_time_streaming_off_bills_the_materialized_formula():
    analysers = {"moments": _moment(), "statistics": _statistics()}
    plan = _plan(analysers, mode="off")
    assert plan.time_streaming_resolved == "materialized"
    delivery = STEPS + 1
    expected = _materialized_estimates(analysers, delivery=delivery)
    for label in analysers:
        node = _node(plan, label)
        assert node.reduction is None, label
        assert node.workspace_device_bytes == expected[label], label
        assert node.workspace_device_bytes > 0, label


def test_a_streamed_plan_bills_the_fused_scratch_instead():
    analysers = {"moments": _moment(), "statistics": _statistics()}
    streamed = _plan(analysers, mode="required")
    materialized = _plan(analysers, mode="off")
    assert streamed.time_streaming_resolved == "time_streamed"
    for label in analysers:
        node = _node(streamed, label)
        assert node.reduction is not None, label
        assert node.reduction["implementation"] == FUSED_IMPLEMENTATION, label
        assert (
            node.workspace_device_bytes
            < _node(materialized, label).workspace_device_bytes
        ), label
    assert streamed.budget is not None
    assert streamed.memory.analyzer_device_workspace_bytes == 0


def test_auto_falling_back_to_materialized_bills_the_materialized_formula():
    """A plugin without a streaming declaration blocks the whole streamed plan."""
    analysers = {
        "moments": _moment(),
        "statistics": _statistics(),
        "plain": _PlainAnalyser(),
    }
    plan = _plan(analysers, mode="auto")
    assert plan.time_streaming_resolved == "materialized"
    assert plan.streaming_blockers
    expected = _materialized_estimates(analysers, delivery=STEPS + 1)
    node = _node(plan, "moments")
    assert node.reduction is None
    assert node.workspace_device_bytes == expected["moments"]
    assert _node(plan, "statistics").workspace_device_bytes == expected["statistics"]


def test_the_same_configuration_is_billed_differently_on_the_two_paths():
    """Streamed and materialized plans of one configuration, tight budget."""
    analysers = {"moments": _moment(), "statistics": _statistics()}
    streamed = _plan(analysers, mode="required", budget_mib=256)
    materialized = _plan(analysers, mode="off", budget_mib=256)
    assert streamed.time_streaming_resolved == "time_streamed"
    assert materialized.time_streaming_resolved == "materialized"
    assert (
        materialized.memory.analyzer_device_workspace_bytes
        > streamed.memory.analyzer_device_workspace_bytes
    )
    for label in analysers:
        assert _node(streamed, label).workspace_device_bytes == 0
        assert _node(materialized, label).workspace_device_bytes > 0
    # The planning decision follows the path it plans for: both plans fit the
    # small budget, and the materialized one pays its own workspace.
    assert streamed.budget is not None
    assert materialized.budget is not None


def test_the_reported_implementation_matches_the_planned_path_per_node():
    """One resolution, read by the estimator and by the reported node plan."""
    analysers = {"moments": _moment(), "statistics": _statistics()}
    streamed = _plan(analysers, mode="required")
    materialized = _plan(analysers, mode="off")
    phases = _phases(analysers)
    assert all(
        resolved_node_reduction(phase, time_streamed=True) is not None
        for phase in phases.values()
    )
    assert all(
        resolved_node_reduction(phase, time_streamed=False) is None
        for phase in phases.values()
    )
    for label in analysers:
        assert _node(streamed, label).reduction is not None
        assert _node(materialized, label).reduction is None
    # A node that is not a stream phase never reports a streaming reduction,
    # however the plan was requested.
    assert all(
        resolved_node_reduction(phase, time_streamed=True) is None
        for phase in phases.values()
        if phase.phase not in {"time_chunk", "time_reduction"}
    )
    assert phases


@pytest.mark.parametrize("label", ["moments", "statistics"])
def test_a_materialized_node_never_carries_zero_workspace(label):
    analysers = {"moments": _moment(), "statistics": _statistics()}
    plan = _plan(analysers, mode="off")
    node = _node(plan, label)
    assert node.workspace_device_bytes > 0
