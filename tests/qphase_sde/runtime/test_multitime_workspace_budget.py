"""M4a: the two sample counts of a workspace request, on the real plugins.

``AnalyserWorkspaceRequest.saved_samples`` is the *complete* effective sample
count of a node's stream and ``chunk_samples`` the largest count one delivery
hands it. The retained M3 remark: the migrated ``multitime_observable`` billed
its intermediate time series by the complete record length
(``request.saved_samples * channels``), which is exactly the unbounded term
§8.1 forbids. Here the real transform and the real statistics reduction are
planned for a 50-million-step job and for a short one:

* the *unpublished* transform is billed by its delivery capacity and its
  bounded history — its per-point bytes are identical at 200 steps and at
  50 million steps, and its persistent product is zero;
* the *statistics* product is billed by its trajectories and segments, and is
  likewise unchanged by the record length;
* a published full time series (the materialized reference path) is still
  billed by its complete effective length, so the two counts cannot be
  confused with one another.

Only the planner runs: no integrator, no random number and no array of the
time-axis size is created.
"""

from __future__ import annotations

from types import SimpleNamespace

from qphase.data import (
    DataKind,
    ExternalInputBinding,
    GraphEdge,
    ProductDeclaration,
    ProductGraph,
    ProductNode,
    ProductRequirement,
)
from qphase_sde.analyser.multitime_observable import MultitimeObservableAnalyser
from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser
from qphase_sde.contracts.analyser import AnalyserWorkspaceRequest
from qphase_sde.engine import EngineConfig
from qphase_sde.planning import build_execution_plan

STEPS = 50_000_000
TRAJ = 128
MIB = 1024**2
GIB = 1024**3

#: The twelve real channels of the path-information readout: Re/Im of the
#: left sample product and its one-step difference per mode.
OBSERVABLES = {
    f"{name}_{k}_{part}": [term]
    for k in range(3)
    for part in ("real", "imag")
    for name, term in (
        (
            "left",
            {
                "factors": [
                    {"mode": 1, "conjugate": True},
                    {"mode": k, "lag": 0},
                ],
                "part": part,
            },
        ),
        (
            "delta",
            {
                "factors": [
                    {"mode": 1, "conjugate": True},
                    {"mode": k, "lag": 1},
                ],
                "part": part,
            },
        ),
    )
}


class _Model:
    name = "workspace_model"
    n_modes = 3
    noise_dim = 6
    params: dict = {}


class _Integrator:
    config = SimpleNamespace(chunk_steps=2048)


def _graph(*, direct: bool = False, publish_transform: bool = False) -> ProductGraph:
    if direct:
        return ProductGraph(
            nodes=[
                ProductNode(
                    node_id="analyser.statistics",
                    producer="analyser:trajectory_statistics",
                    requirements=[
                        ProductRequirement(
                            name="trajectories", kind=DataKind.TIME_SERIES
                        )
                    ],
                    outputs=[
                        # The node's declared output kind; the plan read below
                        # never builds a product.
                        _statistics_declaration("statistics")
                    ],
                )
            ],
            edges=[],
            external_inputs=[
                ExternalInputBinding(
                    consumer="analyser.statistics",
                    requirement="trajectories",
                    source="input",
                    product="trajectories",
                )
            ],
        )
    return ProductGraph(
        nodes=[
            ProductNode(
                node_id="analyser.observables",
                producer="analyser:multitime_observable",
                requirements=[
                    ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
                ],
                outputs=[
                    ProductDeclaration(
                        name="observables",
                        kind=DataKind.TIME_SERIES,
                        quantity="sampled_observable",
                        fields=["value", "valid_length"],
                    )
                ],
                publish_outputs=["observables"] if publish_transform else [],
            ),
            ProductNode(
                node_id="analyser.statistics",
                producer="analyser:trajectory_statistics",
                requirements=[
                    ProductRequirement(
                        name="signal",
                        kind=DataKind.TIME_SERIES,
                        quantity="sampled_observable",
                        value_domain="real",
                        required_fields=["value", "valid_length"],
                    )
                ],
                outputs=[_statistics_declaration("statistics")],
            ),
        ],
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
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _statistics_declaration(label: str):
    return ProductDeclaration(
        name=label, kind=DataKind.STATISTICS, quantity="trajectory_statistics"
    )


def _plan(*, steps: int, direct: bool = False, publish: bool = False):
    transform = MultitimeObservableAnalyser(observables=OBSERVABLES, units="1")
    statistics = TrajectoryStatisticsAnalyser(
        channels=list(OBSERVABLES), time_blocks=4, covariance=True, units="1"
    )
    if direct:
        statistics = TrajectoryStatisticsAnalyser(
            observables=OBSERVABLES,
            time_blocks=4,
            covariance=True,
            units="1",
        )
        analysers = {"statistics": statistics}
    else:
        analysers = {"observables": transform, "statistics": statistics}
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
        product_graph=_graph(direct=direct, publish_transform=publish),
        job="m4a-workspace",
    )


def _node(plan, label: str):
    for node in plan.node_plans:
        if node.analyser == label:
            return node
    raise AssertionError(f"no node plan for {label!r}")


def test_the_intermediate_transform_is_billed_by_its_delivery_not_the_record():
    """M4a: fifty times the record length costs the transform the same bytes."""
    long_node = _node(_plan(steps=STEPS), "observables")
    # Same integration-call budget, one fiftieth of the record.
    short_node = _node(_plan(steps=STEPS // 50), "observables")
    assert long_node.phase == "chunk"
    assert long_node.planned_samples == STEPS + 1
    assert long_node.output_samples == STEPS
    # Nothing of the transform is materialized: no record-sized product is
    # billed, at any record length.
    assert long_node.final_product_bytes == 0
    assert long_node.accumulated_bytes == 0
    assert long_node.retained_device_bytes == 0
    assert long_node.retained_host_bytes == 0
    # The block workspace of the transform is identical for both records: it
    # is set by the delivery capacity, not by the number of steps.
    assert long_node.workspace_device_bytes == short_node.workspace_device_bytes
    assert long_node.workspace_host_bytes == short_node.workspace_host_bytes
    # Exactly the chunk-bounded magnitude of §8.1: one delivery of at most
    # 2048 samples x 12 real channels, the six shared delayed products and the
    # contiguous window one call builds from the borrowed history.
    chunk, channels, products, trajectories = 2048, 12, 6, TRAJ
    expected = trajectories * (
        (chunk + 1) * 3 * 16 + chunk * products * 16 + chunk * channels * 8
    )
    assert long_node.workspace_device_bytes == expected
    # Three orders of magnitude below the record-sized product it replaced
    # (128 x 50 000 001 x 12 x 8 = 572.2 GiB of real channels alone).
    assert expected < 64 * MIB
    assert TRAJ * (STEPS + 1) * channels * 8 > 500 * GIB


def test_the_statistics_product_grows_with_trajectories_not_with_steps():
    """The reduction's product is bounded by the ensemble and the segments."""
    long_node = _node(_plan(steps=STEPS), "statistics")
    short_node = _node(_plan(steps=200), "statistics")
    assert long_node.phase == "time_reduction"
    assert long_node.planned_samples == STEPS
    assert long_node.final_product_bytes == short_node.final_product_bytes
    # per_trajectory_sum, per_trajectory_mean and per_trajectory_integral
    # (three 128 x 12 arrays) + block_mean (128 x 4 x 12) + time_covariance
    # (128 x 12 x 12) + block_count, ensemble_mean/sem, ensemble_covariance and
    # the four summary scalars. The estimate is checked against the published
    # product itself in
    # tests/qphase_sde/analysers/test_product_accounting.py.
    channels, blocks, trajectories = 12, 4, TRAJ
    expected = (
        3 * trajectories * channels * 8
        + blocks * trajectories * channels * 8
        + trajectories * channels * channels * 8
        + (blocks + 4 + 2 * channels + channels * channels) * 8
    )
    assert long_node.final_product_bytes == expected
    assert expected == 234880
    assert expected < 2 * MIB


def test_the_direct_reduction_path_bills_no_intermediate_series_at_all():
    """§7.2: the direct path never creates the transform's time series."""
    plan = _plan(steps=STEPS, direct=True)
    assert [node.analyser for node in plan.node_plans] == ["statistics"]
    node = _node(plan, "statistics")
    assert node.phase == "time_reduction"
    assert node.planned_samples == STEPS + 1
    assert (
        node.final_product_bytes
        == _node(_plan(steps=STEPS), "statistics").final_product_bytes
    )
    assert plan.time_plan is not None
    assert plan.time_plan.strategy == "time_streamed"
    assert plan.time_plan.record_samples <= 2048


def test_the_whole_streamed_working_set_is_bounded_at_fifty_million_steps():
    """The planned peak of the 50-million-step job stays a small working set."""
    plan = _plan(steps=STEPS)
    assert plan.time_plan is not None
    assert plan.time_plan.strategy == "time_streamed"
    assert plan.time_plan.analysis_samples == STEPS + 1
    # The record buffer holds one chunk, never the record.
    assert plan.time_plan.record_samples <= 2048
    assert plan.memory is not None
    assert plan.memory.estimated_host_peak_bytes < 1024 * MIB
    assert plan.memory.estimated_device_peak_bytes < 8 * GIB


def test_the_delivery_capacity_and_the_complete_length_are_distinct():
    """The request carries both counts and they bound different objects."""
    request = AnalyserWorkspaceRequest(
        trajectory_bytes=1,
        n_traj=4,
        saved_samples=50_000_001,
        n_channels=3,
        real_itemsize=8,
        backend_name="numpy",
    )
    # Without a resolved delivery capacity the stream arrives in one call, so
    # the delivery bound is the complete length itself.
    assert request.chunk_samples == 0
    assert request.delivery_samples == 50_000_001
    assert request.time_streamed is False
    streamed = AnalyserWorkspaceRequest(
        trajectory_bytes=1,
        n_traj=4,
        saved_samples=50_000_001,
        n_channels=3,
        real_itemsize=8,
        backend_name="numpy",
        chunk_samples=2048,
        time_streamed=True,
    )
    assert streamed.delivery_samples == 2048
    # An explicit capacity larger than the stream cannot invent samples.
    clamped = AnalyserWorkspaceRequest(
        trajectory_bytes=1,
        n_traj=4,
        saved_samples=10,
        n_channels=3,
        real_itemsize=8,
        backend_name="numpy",
        chunk_samples=2048,
    )
    assert clamped.delivery_samples == 10

    # The published (materialized) transform is billed by the complete length.
    from qphase_sde.analyser.multitime_observable import MultitimeObservableAnalyser

    analyser = MultitimeObservableAnalyser(observables=OBSERVABLES, units="1")
    published = analyser.workspace(
        AnalyserWorkspaceRequest(
            trajectory_bytes=1,
            n_traj=8,
            saved_samples=1000,
            n_channels=3,
            real_itemsize=8,
            backend_name="numpy",
        )
    )
    streamed_estimate = analyser.workspace(
        AnalyserWorkspaceRequest(
            trajectory_bytes=1,
            n_traj=8,
            saved_samples=1000,
            n_channels=3,
            real_itemsize=8,
            backend_name="numpy",
            chunk_samples=64,
            time_streamed=True,
        )
    )
    assert published.product_host_bytes == 8 * (1000 * 12 * 8 + 8)
    assert streamed_estimate.product_host_bytes == 0
    assert published.host_bytes > streamed_estimate.host_bytes
    # Neither estimate scales with the record once the delivery is fixed.
    longer = analyser.workspace(
        AnalyserWorkspaceRequest(
            trajectory_bytes=1,
            n_traj=8,
            saved_samples=50_000_001,
            n_channels=3,
            real_itemsize=8,
            backend_name="numpy",
            chunk_samples=64,
            time_streamed=True,
        )
    )
    assert longer.host_bytes == streamed_estimate.host_bytes
    assert longer.retained_host_bytes == 0
