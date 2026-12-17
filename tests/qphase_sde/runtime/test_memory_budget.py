"""T13: the liveness-based device and host budget of a plan.

The budget counts the objects that are alive at the same time, splits device
and host, lists the memory pool separately and keeps the two orders of
magnitude apart: the bounded working set of one chunk against the whole record
the materialized reference path would need.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from qphase.backend.numpy_backend import NumpyBackend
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
from qphase_sde.planning import SDEMemoryPlanningError, build_execution_plan

from ..conftest import StubTimeConsumer

MIB = 1024**2
GIB = 1024**3


class _Backend:
    config = SimpleNamespace(float_dtype="float64")

    def backend_name(self):
        return "cupy"


class _Model:
    name = "budget_model"
    n_modes = 3
    noise_dim = 6
    params: dict = {}


class _Integrator:
    config = SimpleNamespace(chunk_steps=2048)


class _TimeAnalyser:
    def __init__(self, *, declaration=None, reducer=False):
        self.declaration = declaration
        self.reducer_enabled = reducer

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=True,
            supports_time_streaming=self.declaration is not None,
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


def _chain_graph():
    transform = ProductNode(
        node_id="analyser.transform",
        producer="analyser:transform",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[
            ProductDeclaration(
                name="signal",
                kind=DataKind.TIME_SERIES,
                quantity="sampled_observable",
                fields=["value", "valid_length"],
            )
        ],
    )
    statistics = ProductNode(
        node_id="analyser.statistics",
        producer="analyser:statistics",
        requirements=[
            ProductRequirement(
                name="signal",
                kind=DataKind.TIME_SERIES,
                quantity="sampled_observable",
                value_domain="real",
                required_fields=["value", "valid_length"],
            )
        ],
        outputs=[ProductDeclaration(name="statistics", kind=DataKind.STATISTICS)],
    )
    return ProductGraph(
        nodes=[transform, statistics],
        edges=[
            GraphEdge(
                producer="analyser.transform",
                product="signal",
                consumer="analyser.statistics",
                requirement="signal",
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.transform",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _declared(**declaration):
    return {
        "transform": _TimeAnalyser(declaration=TimeStreamingDeclaration(**declaration)),
        "statistics": _TimeAnalyser(
            declaration=TimeStreamingDeclaration(**declaration), reducer=True
        ),
    }


def _undeclared():
    return {"transform": _TimeAnalyser(), "statistics": _TimeAnalyser(reducer=True)}


def _plan(*, config, analysers, backend=None, device_memory=None, memory_mib=None):
    return build_execution_plan(
        config=config,
        grid=None,
        model=_Model(),
        backend=backend or _Backend(),
        integrator=_Integrator(),
        analysers=analysers,
        resources=(
            SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=memory_mib)
            if memory_mib is not None
            else SimpleNamespace(gpu_memory_fraction=0.75)
        ),
        device_memory=device_memory,
        product_graph=_chain_graph(),
        job="budget",
    )


# ---------------------------------------------------------------------------
# the hand-computed magnitude (§8.1)
# ---------------------------------------------------------------------------

#: B=128 trajectories, C=U=2048, D=3 complex128 amplitudes, Z=6 noise channels,
#: A=12 real observation channels, float64 reals.
HAND_B = 128
HAND_C = HAND_U = 2048
HAND_D = 3
HAND_Z = 6
HAND_A = 12
HAND_STEPS = 50_000_000


def _hand_plan():
    config = EngineConfig(
        t0=0.0,
        t1=HAND_STEPS * 0.01,
        dt=0.01,
        n_traj=HAND_B,
        seed=127,
        rng_group_size=HAND_B,
        analysis_stride=1,
        time_streaming="required",
        trajectory_batching="off",
        trajectory_output=None,
    )
    return _plan(
        config=config,
        analysers=_declared(real_channels=HAND_A, statistical_blocks=4),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )


def test_hand_computed_bounded_working_set_is_48_mib():
    plan = _hand_plan()
    budget = plan.budget
    assert budget is not None
    chunk_stage = budget.stage("chunk_analysis")
    entries = {entry.item: entry for entry in chunk_stage.entries}

    amplitude = entries["input_history.record"]
    normal = entries["rng.noise_normal"]
    real_channels = entries["chunk_analysis.real_channels"]

    # B*U*D complex128 amplitudes
    assert amplitude.device_bytes == HAND_B * HAND_U * HAND_D * 16 == 12 * MIB
    # B*C*Z float64 standard-normal deviates
    assert normal.device_bytes == HAND_B * HAND_C * HAND_Z * 8 == 12 * MIB
    # B*U*A float64 real channels
    assert real_channels.device_bytes == HAND_B * HAND_U * HAND_A * 8 == 24 * MIB
    assert (
        amplitude.device_bytes + normal.device_bytes + real_channels.device_bytes
        == (48 * MIB)
    )
    # Every object of the chunk cycle is estimated, and the three headline
    # arrays live on the device of a cupy job.
    assert amplitude.estimated is True
    assert amplitude.host_bytes == 0
    assert budget.backend == "cupy"
    assert budget.peak_stage == "chunk_analysis"


def test_the_two_magnitudes_stay_apart():
    plan = _hand_plan()
    budget = plan.budget
    assert budget is not None
    # 50 million steps of the same batch materialized: 128*50000001*3*16 bytes.
    assert budget.materialized_record_bytes == 307_200_006_144
    assert budget.materialized_record_bytes > 300 * 10**9
    assert budget.materialized_scan_bytes == budget.materialized_record_bytes
    # The bounded working set is the device peak of the plan, four orders
    # smaller than the materialized record and independent of the step count.
    assert budget.device_peak_bytes == plan.memory.estimated_device_peak_bytes
    assert budget.device_peak_bytes < budget.materialized_record_bytes // 100
    longer = _plan(
        config=EngineConfig(
            t0=0.0,
            t1=5 * HAND_STEPS * 0.01,
            dt=0.01,
            n_traj=HAND_B,
            seed=127,
            rng_group_size=HAND_B,
            analysis_stride=1,
            time_streaming="required",
            trajectory_batching="off",
            trajectory_output=None,
        ),
        analysers=_declared(real_channels=HAND_A, statistical_blocks=4),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )
    assert longer.budget is not None
    # Five times the steps leave the working set unchanged and multiply only
    # the materialized reference the plan refuses to allocate.
    assert longer.budget.device_peak_bytes == budget.device_peak_bytes
    assert longer.budget.materialized_record_bytes == (
        HAND_B * (5 * HAND_STEPS + 1) * HAND_D * 16
    )


# ---------------------------------------------------------------------------
# liveness: released objects are not counted twice, stages are not summed
# ---------------------------------------------------------------------------


def test_stages_report_simultaneous_liveness_not_a_sum():
    plan = _hand_plan()
    budget = plan.budget
    assert budget is not None
    advance = budget.stage("advance")
    chunk = budget.stage("chunk_analysis")
    batch_finalize = budget.stage("batch_finalize")
    scan_finalize = budget.stage("scan_finalize")

    # The integration and RNG objects are live from the first step, so the
    # advance stage is a strict subset of the chunk stage.
    assert advance.device_bytes < chunk.device_bytes
    assert {entry.item for entry in advance.entries} <= {
        entry.item for entry in chunk.entries
    }
    # The chunk record is released after consumption: it is not in advance.
    assert "input_history.record" not in {entry.item for entry in advance.entries}
    # After the chunk cycle only the retained state, the reserve and the
    # deferred products remain.
    assert {entry.item for entry in scan_finalize.entries} <= {
        "products.deferred",
        "products.retained_trajectory",
        "reserve",
    }
    assert batch_finalize.device_bytes < chunk.device_bytes
    # The peak is the largest stage, never the sum of all stages.
    assert budget.device_peak_bytes == chunk.device_bytes
    assert budget.device_peak_bytes < sum(stage.device_bytes for stage in budget.stages)


def test_budget_headroom_is_a_separate_column():
    plan = _hand_plan()
    budget = plan.budget
    assert budget is not None
    assert budget.device_budget_bytes == 60 * GIB
    # Planning arithmetic, not a measured allocator pool: the unassigned part
    # of the configured budget next to the peak the planner decided with.
    assert budget.device_budget_headroom_bytes == (
        budget.device_budget_bytes - budget.device_peak_bytes
    )
    assert budget.device_budget_headroom_bytes > 0
    # Headroom is not a live object: it never enters a stage.
    assert all(
        budget.device_peak_bytes
        >= sum(
            entry.device_bytes for entry in stage.entries if entry.source != "reserve"
        )
        for stage in budget.stages
    )
    reserve = budget.entry("reserve")
    assert reserve.device_bytes == 256 * MIB


def test_declared_cross_chunk_state_is_itemized_per_batch():
    config = EngineConfig(
        t0=0.0,
        t1=1.0,
        dt=0.01,
        n_traj=16,
        seed=3,
        rng_group_size=16,
        time_streaming="required",
        trajectory_batching="off",
        trajectory_output=None,
    )
    plan = _plan(
        config=config,
        analysers=_declared(
            real_channels=2,
            statistical_blocks=3,
            retains_covariance=True,
            state_bytes_per_trajectory=64,
            state_bytes_per_point=32,
        ),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )
    budget = plan.budget
    assert budget is not None
    entries = {entry.item: entry for entry in budget.stage("chunk_analysis").entries}
    assert entries["statistics.per_trajectory_state"].device_bytes == 16 * 2 * 3 * 8
    assert entries["statistics.covariance"].device_bytes == 16 * 2 * 2 * 8
    # Both declared time nodes contribute their per-trajectory state.
    assert entries["statistics.declared_trajectory_state"].device_bytes == (
        16 * (64 + 64)
    )
    # Only the reducing node keeps per-scan-point state; the chunk transform
    # keeps nothing beyond its chunk.
    assert entries["statistics.declared_point_state"].device_bytes == 32
    # history is counted separately and sized by the declared lookahead
    assert "input_history.lookahead_history" not in entries
    with_lag = _plan(
        config=config,
        analysers=_declared(real_channels=2, max_lookahead_samples=5),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )
    assert with_lag.budget is not None
    lag_entry = {
        entry.item: entry for entry in with_lag.budget.stage("chunk_analysis").entries
    }["input_history.lookahead_history"]
    assert lag_entry.device_bytes == 16 * 5 * 3 * 16


# ---------------------------------------------------------------------------
# the materialized path decomposes the peak it decided with
# ---------------------------------------------------------------------------


def test_materialized_budget_decomposes_the_decided_peak_exactly():
    config = EngineConfig(
        t0=0.0,
        t1=10.0,
        dt=0.01,
        n_traj=8,
        seed=3,
        rng_group_size=4,
        analysis_stride=10,
        trajectory_batching="off",
        trajectory_output=None,
    )
    plan = build_execution_plan(
        config=config,
        grid=None,
        model=_Model(),
        backend=NumpyBackend(),
        integrator=_Integrator(),
        analysers=_undeclared(),
        resources=SimpleNamespace(memory_limit_mib=4096),
        product_graph=_chain_graph(),
        job="budget",
    )
    budget = plan.budget
    assert budget is not None
    assert budget.backend == "numpy"
    assert budget.device_peak_bytes == 0
    assert budget.host_peak_bytes == plan.memory.estimated_host_peak_bytes
    assert plan.memory.estimated_host_peak_bytes <= plan.host_budget_bytes
    entries = {entry.item: entry for entry in budget.stage("chunk_analysis").entries}
    assert (
        entries["input_history.record"].host_bytes
        == plan.memory.trajectory_bytes_per_point
    )
    assert (
        entries["rng.noise_normal"].host_bytes
        == plan.memory.noise_workspace_bytes_per_point
    )
    assert (
        entries["integration.state_current_next"].host_bytes
        + entries["integration.step_workspace"].host_bytes
        == plan.memory.state_bytes_per_point
    )
    assert (
        entries["analysis.analyser_workspace"].host_bytes
        == plan.memory.analyzer_host_workspace_bytes
    )
    # The materialized path does not itemize chunk-analysis state: the
    # analyser workspace estimate owns those temporaries.
    assert "chunk_analysis.real_channels" not in entries
    assert budget.host_budget_headroom_bytes == (
        budget.host_budget_bytes - budget.host_peak_bytes
    )


# ---------------------------------------------------------------------------
# a tight budget: the streamed plan fits where the full record does not
# ---------------------------------------------------------------------------

STEP_COUNT = 50_000


def _tight_config(**overrides):
    base = {
        "t0": 0.0,
        "t1": STEP_COUNT * 0.01,
        "dt": 0.01,
        "n_traj": 128,
        "seed": 9,
        "rng_group_size": 128,
        "analysis_stride": 1,
        "time_streaming": "auto",
        "trajectory_batching": "off",
        "trajectory_output": None,
    }
    base.update(overrides)
    return EngineConfig(**base)


def test_tight_device_budget_fits_only_the_streamed_plan():
    # 128 trajectories of 50000 steps materialize 128*50001*3*16 = 307 MB.
    device = (128 * MIB, 128 * MIB)
    streamed = _plan(
        config=_tight_config(),
        analysers=_declared(),
        device_memory=device,
        memory_mib=4096,
    )
    assert streamed.time_plan is not None
    assert streamed.time_plan.strategy == "time_streamed"
    assert streamed.budget is not None
    assert streamed.budget.device_peak_bytes <= 96 * MIB
    assert streamed.budget.materialized_record_bytes == 128 * 50_001 * 3 * 16

    # The same job without time-capable declarations has no bounded path.
    with pytest.raises(SDEMemoryPlanningError, match="working-set budget"):
        _plan(
            config=_tight_config(),
            analysers=_undeclared(),
            device_memory=device,
            memory_mib=4096,
        )


def test_auto_falls_back_when_the_full_record_fits_and_refuses_when_it_does_not():
    device = (512 * MIB, 512 * MIB)
    fallback = _plan(
        config=_tight_config(),
        analysers=_undeclared(),
        device_memory=device,
        memory_mib=4096,
    )
    assert fallback.time_plan is not None
    assert fallback.time_plan.strategy == "materialized"
    assert fallback.streaming_blockers
    assert fallback.budget is not None
    assert fallback.budget.device_peak_bytes <= 384 * MIB
    assert fallback.budget.device_peak_bytes > 300 * 10**6
    assert fallback.budget.materialized_record_bytes == 128 * 50_001 * 3 * 16

    with pytest.raises(SDEMemoryPlanningError):
        _plan(
            config=_tight_config(),
            analysers=_undeclared(),
            device_memory=(128 * MIB, 128 * MIB),
            memory_mib=4096,
        )


def test_streaming_budget_scales_with_the_chunk_not_the_record():
    short = _plan(
        config=_tight_config(t1=STEP_COUNT * 0.01),
        analysers=_declared(),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=4096,
    )
    long = _plan(
        config=_tight_config(t1=10 * STEP_COUNT * 0.01),
        analysers=_declared(),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=4096,
    )
    assert short.budget is not None and long.budget is not None
    assert long.budget.device_peak_bytes == short.budget.device_peak_bytes
    assert long.budget.materialized_record_bytes == 128 * (10 * STEP_COUNT + 1) * 3 * 16
    assert short.budget.materialized_record_bytes == 128 * (STEP_COUNT + 1) * 3 * 16


# ---------------------------------------------------------------------------
# B2 / B3 / B4 / C1: what the budget bills and what it reports
# ---------------------------------------------------------------------------


class _WideModel:
    """A hundred-mode model."""

    name = "wide_model"
    n_modes = 100
    noise_dim = 6
    params: dict = {}


def _wide_plan(*, n_traj=8, record_modes=None, analysis_stride=1, output=None, **kw):
    config = EngineConfig(
        t0=0.0,
        t1=0.2,
        dt=0.01,
        n_traj=n_traj,
        seed=3,
        rng_group_size=n_traj,
        analysis_stride=analysis_stride,
        trajectory_output=output,
        trajectory_batching="off",
        time_streaming=kw.pop("streaming", "off"),
        record_modes=record_modes,
    )
    return build_execution_plan(
        config=config,
        grid=None,
        model=_WideModel(),
        backend=NumpyBackend(),
        integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=1)),
        analysers=_undeclared(),
        resources=SimpleNamespace(memory_limit_mib=kw.pop("memory_mib", 4096)),
        product_graph=_chain_graph(),
        job="wide",
    )


def test_a_hundred_mode_model_billed_for_the_whole_state_and_one_column():
    """B2: reading one mode of a 100-mode model still bills a 100-mode state."""
    plan = _wide_plan(record_modes=[0], n_traj=8)
    assert plan.budget is not None
    entries = {
        entry.item: entry for entry in plan.budget.stage("chunk_analysis").entries
    }
    complex_bytes = 16
    # The integrator state is the *model* dimension, not the recorded columns.
    assert (
        entries["integration.state_current_next"].host_bytes
        == 2 * 8 * 100 * complex_bytes
    )
    assert entries["integration.step_workspace"].host_bytes == 8 * 100 * complex_bytes
    # The record really does carry one column of the flow.
    assert entries["input_history.record"].host_bytes == 8 * 21 * 1 * complex_bytes
    assert plan.memory.trajectory_bytes_per_point == 8 * 21 * 1 * complex_bytes


def test_an_independent_output_grid_pays_for_its_own_record():
    """B2: analysis stride 100 with output stride 1 keeps two records."""
    plan = _wide_plan(
        record_modes=[0],
        n_traj=8,
        analysis_stride=100,
        output={"stride": 1},
        streaming="off",
    )
    assert plan.budget is not None
    entries = {
        entry.item: entry for entry in plan.budget.stage("chunk_analysis").entries
    }
    # 20 steps, stride 100: the analysis record holds floor(20/100)+1 = 1
    # sample; the published record holds every step -> 21 samples. One call
    # serves both, but the two records are alive at the same time.
    assert entries["input_history.record"].host_bytes == 8 * 1 * 1 * 16
    assert entries["input_history.published_record"].host_bytes == 8 * 21 * 1 * 16
    assert (
        entries["input_history.record"].host_bytes
        + entries["input_history.published_record"].host_bytes
        < 8 * 21 * 100 * 16  # still far below a 100-mode full record
    )


def test_a_tight_budget_refuses_the_independent_output_grid():
    """B2: the second record is charged, so a tight budget really refuses."""
    fits = _wide_plan(
        record_modes=[0],
        n_traj=8,
        analysis_stride=100,
        output={"stride": 1},
        memory_mib=2,
    )
    assert fits.budget is not None
    assert fits.budget.to_dict()["host_reserve_bytes"] > 0
    assert fits.budget.host_peak_bytes > fits.budget.to_dict()["host_reserve_bytes"]
    with pytest.raises(SDEMemoryPlanningError):
        _wide_plan(
            record_modes=[0],
            n_traj=256,
            analysis_stride=100,
            output={"stride": 1},
            memory_mib=2,
        )


class _DeviceBackend:
    """A device backend that declares where its generator state lives."""

    config = SimpleNamespace(float_dtype="float64")

    def backend_name(self):
        return "cupy"

    def rng_handle_footprint(self, rng=None):
        del rng
        from qphase.backend.rng_state import RngHandleFootprint

        return RngHandleFootprint(device_bytes=2 * MIB, note="declared device state")


class _UndeclaredDeviceBackend:
    """A device backend that declares nothing: billed at both locations."""

    config = SimpleNamespace(float_dtype="float64")

    def backend_name(self):
        return "cupy"


def test_the_rng_handle_bill_follows_the_backend_and_the_group_count():
    """B3: a device handle is not a few hundred bytes, and groups add up."""

    def rng_entry(plan):
        assert plan.budget is not None
        entries = {e.item: e for e in plan.budget.stage("chunk_analysis").entries}
        return entries["rng.generator_state"]

    def config(group_size):
        return EngineConfig(
            t0=0.0,
            t1=1.0,
            dt=0.01,
            n_traj=16,
            seed=3,
            rng_group_size=group_size,
            time_streaming="required",
            trajectory_batching="off",
            trajectory_output=None,
        )

    host_plan = _plan(
        config=config(16),
        analysers=_declared(real_channels=2),
        backend=NumpyBackend(),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )
    host_entry = rng_entry(host_plan)
    # One logical group of a NumPy job: a boxed PCG64 state on the host.
    assert host_entry.device_bytes == 0
    assert 0 < host_entry.host_bytes <= 4096

    device_plan = _plan(
        config=config(16),
        analysers=_declared(real_channels=2),
        backend=_DeviceBackend(),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )
    device_entry = rng_entry(device_plan)
    # The same ensemble on a device backend: the handle lives on the device and
    # costs the backend's own declaration, not a host-sized constant.
    assert device_entry.host_bytes == 0
    assert device_entry.device_bytes >= 2 * MIB
    assert device_entry.device_bytes > 1000 * host_entry.host_bytes

    # More logical groups -> proportionally more live handles.
    many = _plan(
        config=config(4),
        analysers=_declared(real_channels=2),
        backend=_DeviceBackend(),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )
    assert rng_entry(many).device_bytes == 4 * device_entry.device_bytes

    # A backend that declares nothing is billed conservatively at both
    # locations, so an unknown backend can never be under-counted.
    unknown = _plan(
        config=config(16),
        analysers=_declared(real_channels=2),
        backend=_UndeclaredDeviceBackend(),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )
    unknown_entry = rng_entry(unknown)
    assert unknown_entry.device_bytes >= 2 * MIB
    assert unknown_entry.host_bytes >= 2 * MIB
    assert "declares no RNG handle footprint" in unknown_entry.note


class _RetainingAnalyser(_TimeAnalyser):
    """A time-reduction analyser that declares its per-trajectory payload."""

    def workspace(self, request):
        return AnalyserWorkspaceEstimate(
            host_bytes=1024,
            retained_host_bytes=int(request.total_n_traj or request.n_traj)
            * 4
            * request.real_itemsize,
        )


def test_the_retained_per_batch_product_is_billed_and_grows():
    """B4: a fixed batch keeps more product as the ensemble grows."""

    def retained(n_traj, memory_mib=16384):
        declaration = TimeStreamingDeclaration(real_channels=2)
        analysers = {
            "transform": _RetainingAnalyser(declaration=declaration),
            "statistics": _RetainingAnalyser(declaration=declaration, reducer=True),
        }
        return _plan(
            config=EngineConfig(
                t0=0.0,
                t1=0.2,
                dt=0.01,
                n_traj=n_traj,
                seed=3,
                rng_group_size=4,
                time_streaming="required",
                trajectory_batching="required",
                trajectory_batch_size=4,
                trajectory_output=None,
            ),
            analysers=analysers,
            backend=NumpyBackend(),
            device_memory=(80 * GIB, 80 * GIB),
            memory_mib=memory_mib,
        )

    small = retained(8)
    large = retained(64)
    for plan, n_traj in ((small, 8), (large, 64)):
        assert plan.budget is not None
        # Both declared time nodes contribute their retained payload, priced by
        # the whole ensemble and not by the batch.
        retained_bytes = sum(
            entry.host_bytes
            for stage in plan.budget.stages
            for entry in stage.entries
            if entry.item == "analysis.analyser_workspace"
        )
        assert retained_bytes > 2 * n_traj * 4 * 8

    assert large.budget.host_peak_bytes > small.budget.host_peak_bytes

    # The retained amount is part of the decision, so a fixed batch with a
    # larger ensemble can exceed the host budget and be refused.
    with pytest.raises(SDEMemoryPlanningError):
        retained(4096, memory_mib=2)


def test_reserve_is_reported_once_and_matches_the_decision():
    """C1: the reserve appears in every stage but is counted once."""
    plan = _hand_plan()
    budget = plan.budget
    assert budget is not None
    report = budget.to_dict()
    reserve = budget.entry("reserve")
    in_stages = [
        stage.name
        for stage in budget.stages
        if any(entry.item == "reserve" for entry in stage.entries)
    ]
    assert len(in_stages) == len(budget.stages) >= 3
    assert report["device_reserve_bytes"] == reserve.device_bytes
    assert report["host_reserve_bytes"] == reserve.host_bytes
    # The reserve the report shows is the reserve the decision used.
    assert report["device_reserve_bytes"] == plan.memory.reserve_bytes
    assert report["host_reserve_bytes"] == plan.memory.host_reserve_bytes
    # And the JSON peak numbers are the numbers the plan decided with.
    assert report["device_peak_bytes"] == plan.memory.estimated_device_peak_bytes
    assert report["host_peak_bytes"] == plan.memory.estimated_host_peak_bytes
    assert report["device_peak_bytes"] == budget.device_peak_bytes
    assert report["host_peak_bytes"] == budget.host_peak_bytes
    # Every stage holds the reserve once, so a per-stage sum is never doubled.
    for stage in budget.stages:
        total = sum(
            entry.device_bytes for entry in stage.entries if entry.source == "reserve"
        )
        assert total == reserve.device_bytes
