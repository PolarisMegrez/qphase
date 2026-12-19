"""M4b/T13: the four new time consumers bill a bounded working set.

Only the planner runs here: no integrator, no random number and no array of the
time-axis size is created. A fifty-million-step job and a one-million-step job
with the same integration-call budget must bill the same block workspace for
every new consumer, and the persistent product of a reduction must grow with
the ensemble and the segments — never with the number of steps.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from qphase.data import (
    ExternalInputBinding,
    GraphEdge,
    ProductGraph,
    ProductNode,
)
from qphase_sde.analyser.coherence_carrier import CoherenceCarrierAnalyser
from qphase_sde.analyser.coherence_matrix import CoherenceMatrixAnalyser
from qphase_sde.analyser.observable_transform import ObservableTransformAnalyser
from qphase_sde.analyser.quadratic_moments import QuadraticMomentAnalyser
from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser
from qphase_sde.engine import EngineConfig
from qphase_sde.planning import build_execution_plan

STEPS = 50_000_000
TRAJ = 128
MIB = 1024**2
GIB = 1024**3


class _Model:
    name = "workspace_model"
    n_modes = 3
    noise_dim = 6
    params: dict = {}


class _Integrator:
    config = SimpleNamespace(chunk_steps=2048)


def _single_node_graph(analyser, label: str) -> ProductGraph:
    requirement = analyser.input_requirements()[0]
    node = ProductNode(
        node_id=f"analyser.{label}",
        producer=f"analyser:{analyser.name}",
        requirements=list(analyser.input_requirements()),
        outputs=list(analyser.output_specs(label=label)),
    )
    return ProductGraph(
        nodes=[node],
        edges=[],
        external_inputs=[
            ExternalInputBinding(
                consumer=node.node_id,
                requirement=requirement.name,
                source="input",
                product="trajectories",
            )
        ],
    )


def _transform_graph(transform, statistics) -> ProductGraph:
    producer = ProductNode(
        node_id="analyser.observables",
        producer="analyser:observable_transform",
        requirements=list(transform.input_requirements()),
        outputs=list(transform.output_specs(label="observables")),
    )
    consumer = ProductNode(
        node_id="analyser.statistics",
        producer="analyser:trajectory_statistics",
        requirements=list(statistics.input_requirements()),
        outputs=list(statistics.output_specs(label="statistics")),
    )
    return ProductGraph(
        nodes=[producer, consumer],
        edges=[
            GraphEdge(
                producer="analyser.observables",
                product="observables",
                consumer="analyser.statistics",
                requirement="signal",
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.observables",
                requirement="signal",
                source="input",
                product="trajectories",
            )
        ],
    )


def _plan(analysers, graph, *, steps: int, job: str = "m4b-workspace"):
    return build_execution_plan(
        config=EngineConfig(
            t0=0.0,
            t1=steps * 0.01,
            dt=0.01,
            n_traj=TRAJ,
            seed=127,
            rng_group_size=TRAJ,
            analysis_stride=1,
            time_streaming="required",
            trajectory_batching="off",
            trajectory_output=None,
        ),
        grid=None,
        model=_Model(),
        backend=SimpleNamespace(
            config=SimpleNamespace(float_dtype="float64"), backend_name=lambda: "cupy"
        ),
        integrator=_Integrator(),
        analysers=analysers,
        resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=16384),
        device_memory=(80 * GIB, 80 * GIB),
        product_graph=graph,
        job=job,
    )


def _node(plan, label: str):
    for node in plan.node_plans:
        if node.analyser == label:
            return node
    raise AssertionError(f"no node plan for {label!r}")


def _bounded_analysers():
    return {
        "coherence": CoherenceMatrixAnalyser(
            modes=[0, 1, 2], time_blocks=4, min_block_samples=32
        ),
        "quadratic": QuadraticMomentAnalyser(
            modes=[0, 1, 2],
            time_blocks=4,
            min_block_samples=32,
            max_order=4,
            observables={
                "energy": {
                    "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                }
            },
        ),
        "carrier": CoherenceCarrierAnalyser(
            modes=[0, 1],
            include_trace=True,
            polynomial_order=2,
            minimum_lag_points=4,
            maximum_lag_points=12,
        ),
    }


@pytest.mark.parametrize("label", ["coherence", "quadratic", "carrier"])
def test_the_block_workspace_is_identical_at_fifty_million_and_one_million_steps(label):
    analyser = _bounded_analysers()[label]
    graph = _single_node_graph(analyser, label)
    long_node = _node(_plan({label: analyser}, graph, steps=STEPS), label)
    short_node = _node(_plan({label: analyser}, graph, steps=STEPS // 50), label)
    assert long_node.phase == "time_reduction"
    assert long_node.planned_samples == STEPS + 1
    # The block workspace is set by the delivery capacity (2048 samples), not by
    # the record: fifty times the steps cost the same bytes.
    assert long_node.workspace_device_bytes == short_node.workspace_device_bytes
    assert long_node.workspace_host_bytes == short_node.workspace_host_bytes
    assert long_node.workspace_device_bytes > 0
    # The persistent product is the per-trajectory statistics of the ensemble
    # and the segments: independent of the record length and far below a
    # record-sized dense array.
    assert long_node.final_product_bytes == short_node.final_product_bytes
    assert long_node.final_product_bytes < 4 * MIB
    record_bytes = TRAJ * (STEPS + 1) * 3 * 16
    assert record_bytes > 280 * GIB
    assert long_node.final_product_bytes * 100_000 < record_bytes


def test_the_declared_cross_chunk_state_is_a_fixed_per_trajectory_table():
    analysers = _bounded_analysers()
    for label, analyser in analysers.items():
        graph = _single_node_graph(analyser, label)
        long_node = _node(_plan({label: analyser}, graph, steps=STEPS), label)
        short_node = _node(_plan({label: analyser}, graph, steps=2048), label)
        assert long_node.cross_chunk_state_bytes == short_node.cross_chunk_state_bytes
        assert long_node.cross_chunk_state_bytes > 0


def test_the_carrier_bills_a_lag_bounded_history_window():
    analyser = _bounded_analysers()["carrier"]
    graph = _single_node_graph(analyser, "carrier")
    long_plan = _plan({"carrier": analyser}, graph, steps=STEPS)
    long_node = _node(long_plan, "carrier")
    assert long_node.phase == "time_reduction"
    assert long_node.planned_samples == STEPS + 1
    # The lag set and the history depth are configuration constants: the plan
    # does not create a lag window proportional to the record, and an early
    # stop is allowed because every lag normalizes by its own pair count.
    declaration = analyser.execution_capabilities().time_streaming
    assert declaration is not None
    assert declaration.max_lookahead_samples == 12
    assert declaration.supports_early_termination is True
    assert declaration.requires_known_length is False
    # Same block workspace at one fiftieth of the record.
    short_node = _node(
        _plan({"carrier": analyser}, graph, steps=STEPS // 50), "carrier"
    )
    assert long_node.workspace_device_bytes == short_node.workspace_device_bytes


def test_the_transform_is_billed_by_its_delivery_capacity():
    transform = ObservableTransformAnalyser(
        units="1",
        modes=[0, 1, 2],
        observables={
            "energy": {"matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            "cross": {"matrix": [[0.0, 0.5j, 0.0], [-0.5j, 0.0, 0.0], [0.0, 0.0, 0.0]]},
        },
    )
    statistics = TrajectoryStatisticsAnalyser(
        channels=["energy", "cross"], units="1", time_blocks=4
    )
    graph = _transform_graph(transform, statistics)
    analysers = {"observables": transform, "statistics": statistics}
    long_plan = _plan(analysers, graph, steps=STEPS)
    long_node = _node(long_plan, "observables")
    short_node = _node(_plan(analysers, graph, steps=STEPS // 50), "observables")
    assert long_node.phase == "chunk"
    assert long_node.planned_samples == STEPS + 1
    assert long_node.output_samples == STEPS + 1
    assert long_node.workspace_device_bytes == short_node.workspace_device_bytes
    assert long_node.workspace_host_bytes == short_node.workspace_host_bytes
    # An unpublished streamed transform retains no product at all.
    assert long_node.final_product_bytes == 0
    assert long_node.accumulated_bytes == 0
    assert long_node.retained_device_bytes == 0
    assert long_node.retained_host_bytes == 0
    # The exact delivery-bounded magnitude of §8.1: 2048 samples x 3 complex
    # modes, 2048 x 2 complex contractions and 2048 x 2 real outputs.
    chunk, modes, observables, trajectories = 2048, 3, 2, TRAJ
    expected = trajectories * (
        chunk * modes * 16 + chunk * observables * 16 + chunk * observables * 8
    ) + observables * (modes * modes + 1) * 16
    assert long_node.workspace_device_bytes == expected
    assert expected < 32 * MIB
    # The reduction behind the transform is billed by the ensemble, not the
    # record.
    reduction = _node(long_plan, "statistics")
    assert reduction.phase == "time_reduction"
    assert reduction.planned_samples == STEPS + 1
    assert reduction.final_product_bytes < 4 * MIB


def test_the_streamed_plan_records_one_shared_analysis_grid():
    analysers = _bounded_analysers()
    plan = _plan(
        analysers, _single_node_graph(analysers["coherence"], "coherence"), steps=STEPS
    )
    assert plan.time_streaming_requested == "required"
    assert plan.time_streaming_resolved == "time_streamed"
    assert plan.time_plan is not None
    assert plan.time_plan.strategy == "time_streamed"
    assert plan.time_plan.max_chunk_samples == 2048
    assert plan.time_plan.record_samples <= 2048
    assert plan.available_device_bytes is not None
    # 2048 samples per delivery against a 50-million-sample record.
    assert plan.time_plan.analysis_samples == STEPS + 1
