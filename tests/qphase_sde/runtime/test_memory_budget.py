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
from qphase.core.scan import ScanSpec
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
    def __init__(self, *, declaration=None, reducer=False, modes=None):
        self.declaration = declaration
        self.reducer_enabled = reducer
        self.config = (
            SimpleNamespace(modes=modes) if modes is not None else SimpleNamespace()
        )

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

    amplitude = entries["integration.chunk_sample_block"]
    normal = entries["rng.noise_normal"]
    real_channels = entries["chunk_analysis.real_channels"]

    # B*U*D complex128 amplitudes returned by the fused advance kernel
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
    # The chunk sample block is produced during advance and consumed later,
    # so it is alive in both stages; the full record is not.
    assert "integration.chunk_sample_block" in {
        entry.item for entry in advance.entries
    }
    assert "input_history.record" not in {entry.item for entry in advance.entries}
    # After the chunk cycle only the retained products (one copy of every
    # point plus the concatenated output), the current-point finalize
    # workspace, the reserve and the deferred products remain.
    assert {entry.item for entry in scan_finalize.entries} <= {
        "products.tile_retained",
        "products.merge_output",
        "products.finalize_workspace",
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
    # Without declared retention there is no history window, and therefore no
    # tail-protection copy to bill.
    assert "input_history.lookahead_history" not in entries
    assert "input_history.tail_protection" not in entries
    with_lag = _plan(
        config=config,
        analysers=_declared(real_channels=2, max_lookahead_samples=5),
        device_memory=(80 * GIB, 80 * GIB),
        memory_mib=16384,
    )
    assert with_lag.budget is not None
    with_lag_entries = {
        entry.item: entry for entry in with_lag.budget.stage("chunk_analysis").entries
    }
    # Both declared time nodes retain history; each one is billed for its own
    # channel selection (the transform reads the 3 recorded modes, the reducer
    # the 2 output channels the transform declares) and its L=5 history rows.
    lag_entry = with_lag_entries["input_history.lookahead_history"]
    assert lag_entry.device_bytes == 16 * (5 * 3 + 5 * 2) * 16
    tail_entry = with_lag_entries["input_history.tail_protection"]
    assert tail_entry.device_bytes == 16 * (3 + 2) * 16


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


def test_output_modes_outside_the_analysis_selection_are_billed_separately():
    """A3/B2: the published record carries its own independent columns."""
    plan = _wide_plan(
        record_modes=[0],
        n_traj=8,
        analysis_stride=1,
        output={"stride": 1, "modes": [0, 1]},
        streaming="off",
    )
    assert plan.budget is not None
    entries = {
        entry.item: entry for entry in plan.budget.stage("chunk_analysis").entries
    }
    # Same sampling grid, but mode 1 is not in the analysis selection: the
    # output record holds two columns and is a second alive record.
    assert entries["input_history.record"].host_bytes == 8 * 21 * 1 * 16
    assert entries["input_history.published_record"].host_bytes == 8 * 21 * 2 * 16
    # The per-call saved block returns the union of analysis and output modes.
    union = entries["input_history.saved_union_temporary"]
    assert union.host_bytes == 8 * 2 * 2 * 16
    assert "mode union" in union.note
    # A second analysis mode makes the union add nothing extra: the output
    # record becomes a view of the analysis record and is not billed twice.
    derived = _wide_plan(
        record_modes=[0, 1],
        n_traj=8,
        analysis_stride=1,
        output={"stride": 1, "modes": [0, 1]},
        streaming="off",
    )
    assert derived.budget is not None
    derived_entries = {
        entry.item: entry for entry in derived.budget.stage("chunk_analysis").entries
    }
    assert "input_history.published_record" not in derived_entries
    assert "input_history.saved_union_temporary" not in derived_entries
    assert derived_entries["input_history.record"].host_bytes == 8 * 21 * 2 * 16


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
        # Both declared time nodes contribute their persistent per-point
        # product, priced by the whole ensemble and not by the batch.
        retained_bytes = sum(
            entry.host_bytes
            for stage in plan.budget.stages
            for entry in stage.entries
            if entry.item == "products.tile_retained"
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


def _moment_stream_budget_plan(*, scan_size, memory_mib):
    from qphase.core.registry import discovery, registry
    from qphase_sde.graph import compile_product_graph

    discovery.discover_plugins()
    graph = compile_product_graph(
        plugin_config={
            "analyser": {
                "moments": {
                    "plugin": "moment_statistics",
                    "config": {
                        "modes": [0, 1, 2],
                        "time_blocks": 2,
                        "min_block_samples": 2,
                    },
                }
            }
        },
        registry=registry,
    )
    analyser = registry.create_plugin_instance(
        "analyser",
        {
            "name": "moment_statistics",
            "modes": [0, 1, 2],
            "time_blocks": 2,
            "min_block_samples": 2,
        },
    )
    grid = SimpleNamespace(
        size=int(scan_size),
        shape=(int(scan_size),),
        axes={},
        combine="cartesian",
    )
    config = EngineConfig(
        t0=0.0,
        t1=0.04,
        dt=0.01,
        n_traj=1024,
        seed=3,
        rng_group_size=4,
        analysis_stride=1,
        time_streaming="required",
        trajectory_batching="required",
        trajectory_batch_size=4,
        trajectory_output=None,
    )
    return build_execution_plan(
        config=config,
        grid=grid,
        model=_Model(),
        backend=NumpyBackend(),
        integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=4)),
        analysers={"moments": analyser},
        resources=SimpleNamespace(memory_limit_mib=memory_mib),
        product_graph=graph,
        job="cross-tile",
    )


def test_cross_tile_products_enter_the_planning_decision():
    """B4: persistent tile products grow with the scan and can force refusal.

    Three modes, 1024 trajectories per point, float64 products: the persistent
    product of one point is the per-trajectory moments of the whole ensemble
    ``1024 * (3 + 3^2) * 8 = 96 KiB`` plus the statistical segments of
    ``time_blocks=2`` and the point summary arrays, so the product that grows
    with the scan is larger than the two per-trajectory arrays alone. A fixed
    batch and fixed chunk geometry do not make that go away: every point of the
    scan keeps its finalized product until the final merge, so the retained
    amount scales with scan_size and a tight budget refuses the job.
    """
    n_modes = 3
    blocks = 2
    per_point = (
        1024 * (n_modes + n_modes * n_modes) * 8  # per-trajectory moments
        + blocks * (2 * n_modes + 2 * n_modes * n_modes + 5) * 8  # segments
        # the point summary arrays and scalars (two boolean leaves included)
        + (n_modes + 5 + 4 * n_modes + 5 * n_modes * n_modes + 3) * 8
        + 2
    )
    small = _moment_stream_budget_plan(scan_size=8, memory_mib=8)
    larger = _moment_stream_budget_plan(scan_size=16, memory_mib=8)
    assert small.budget is not None and larger.budget is not None
    small_entries = {
        entry.item: entry for entry in small.budget.stage("chunk_analysis").entries
    }
    larger_entries = {
        entry.item: entry for entry in larger.budget.stage("chunk_analysis").entries
    }
    assert small_entries["products.tile_retained"].host_bytes == 8 * per_point
    assert larger_entries["products.tile_retained"].host_bytes == 16 * per_point
    assert larger_entries["products.tile_retained"].host_bytes == 2 * (
        small_entries["products.tile_retained"].host_bytes
    )
    # The node report's accumulated_bytes is the same persistent product the
    # decision used.
    for plan, scan_size in ((small, 8), (larger, 16)):
        node = next(n for n in plan.node_plans if n.analyser == "moments")
        assert node.accumulated_bytes == scan_size * per_point
    # The final merge holds the tile inputs and the concatenated product.
    scan_small = {
        entry.item: entry for entry in small.budget.stage("scan_finalize").entries
    }
    assert scan_small["products.tile_retained"].host_bytes == 8 * per_point
    assert scan_small["products.merge_output"].host_bytes == 8 * per_point
    # The jackknife/finalize workspace of the current point is not multiplied
    # by the scan size: the same point-level workspace serves 8 and 16 points.
    finalize = {}
    for scan_size, plan in ((8, small), (16, larger)):
        assert plan.budget is not None
        finalize[scan_size] = {
            entry.item: entry
            for entry in plan.budget.stage("batch_finalize").entries
        }["products.finalize_workspace"]
        assert finalize[scan_size].host_bytes > 0
    assert finalize[8].host_bytes == finalize[16].host_bytes
    assert (
        larger.budget.host_peak_bytes > small.budget.host_peak_bytes
    )
    # 256 points retain 24 MiB (and 48 MiB at the merge) against an 8 MiB
    # budget: the fixed batch/tile geometry is refused.
    with pytest.raises(SDEMemoryPlanningError):
        _moment_stream_budget_plan(scan_size=256, memory_mib=8)


def _parallel_wildcard_moment_plan(labels):
    from qphase.core.registry import discovery, registry
    from qphase_sde.graph import compile_product_graph

    discovery.discover_plugins()
    section = {
        label: {
            "plugin": "moment_statistics",
            "config": {"time_blocks": 3, "min_block_samples": 2},
        }
        for label in labels
    }
    graph = compile_product_graph(
        plugin_config={"analyser": section}, registry=registry
    )
    analysers = {
        label: registry.create_plugin_instance(
            "analyser",
            {"name": "moment_statistics", "time_blocks": 3, "min_block_samples": 2},
        )
        for label in labels
    }
    return build_execution_plan(
        config=EngineConfig(
            t0=0.0,
            t1=0.2,
            dt=0.01,
            n_traj=8,
            seed=3,
            rng_group_size=8,
            time_streaming="required",
            trajectory_batching="off",
            trajectory_output=None,
        ),
        grid=None,
        model=_Model(),
        backend=NumpyBackend(),
        integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=4)),
        analysers=analysers,
        resources=SimpleNamespace(memory_limit_mib=4096),
        product_graph=graph,
        job="parallel",
    )


def test_parallel_wildcard_instances_are_billed_by_resolved_state():
    """B5: each schema-resolved parallel instance is billed separately.

    Two ``moment_statistics`` instances with ``modes=None`` resolve against the
    three recorded modes to 3 channels each; the 3x3 joint-moment state of each
    instance is priced with its own resolved size (no one-channel placeholder,
    no sharing between instances).
    """
    single = _parallel_wildcard_moment_plan(("only",))
    pair = _parallel_wildcard_moment_plan(("first", "second"))
    assert single.budget is not None and pair.budget is not None
    per_trajectory = 2 * (1 + 3) * (3 + 3 * 3) * 8
    per_point = 3 * 8 + (3 + 1) * 8
    batch = 8

    def state_entries(plan):
        assert plan.budget is not None
        entries = {
            entry.item: entry for entry in plan.budget.stage("chunk_analysis").entries
        }
        return entries

    one = state_entries(single)
    two = state_entries(pair)
    assert one["statistics.declared_trajectory_state"].host_bytes == (
        batch * per_trajectory
    )
    assert two["statistics.declared_trajectory_state"].host_bytes == (
        batch * 2 * per_trajectory
    )
    # The per-segment counts and boundaries stay host int64 arrays.
    assert one["statistics.declared_point_counters"].host_bytes == per_point
    assert two["statistics.declared_point_counters"].host_bytes == 2 * per_point
    # The resolved channel count also feeds the shared statistics accumulators.
    assert two["statistics.per_trajectory_state"].host_bytes == batch * 3 * 3 * 8
    assert two["statistics.covariance"].host_bytes == batch * 3 * 3 * 8


def _lag_transform_scan_plan(
    *, scan_size, memory_mib, n_traj=1024, time_blocks=8, wide=True
):
    """Plan one 3-mode -> transform -> 2 wildcard moments scan.

    Three complex modes are recorded; the lag-1 transform emits twelve real
    channels with one anchor fewer than its input; two ``moment_statistics``
    instances with ``modes=None`` consume the transformed stream, so their
    channel count is only fixed by the resolved phase of each node. With
    ``wide=False`` the transform is a three-channel passthrough, which isolates
    the channel count as the only difference between the two plans.
    """
    from qphase.core.registry import discovery, registry

    from .test_time_streaming import (
        _DelayTransform,
        _RealChannelsLagTransform,
        _transform_graph,
    )

    discovery.discover_plugins()
    graph = _transform_graph(downstream=("low", "high"))

    def wildcard():
        # No ``modes`` key: every channel of the transformed stream is read.
        return registry.create_plugin_instance(
            "analyser",
            {
                "name": "moment_statistics",
                "time_blocks": int(time_blocks),
                "min_block_samples": 2,
            },
        )

    analysers = {
        "filter": (
            _RealChannelsLagTransform(channels_in=3)
            if wide
            else _DelayTransform(delay=0, channels=3)
        ),
        "low": wildcard(),
        "high": wildcard(),
    }
    grid = SimpleNamespace(
        size=int(scan_size),
        shape=(int(scan_size),),
        axes={},
        combine="cartesian",
    )
    return build_execution_plan(
        config=EngineConfig(
            t0=0.0,
            t1=0.64,
            dt=0.01,
            n_traj=int(n_traj),
            seed=3,
            rng_group_size=64,
            analysis_stride=1,
            time_streaming="required",
            trajectory_batching="off",
            trajectory_output=None,
        ),
        grid=grid,
        model=_Model(),
        backend=NumpyBackend(),
        integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=4)),
        analysers=analysers,
        resources=SimpleNamespace(memory_limit_mib=memory_mib),
        product_graph=graph,
        job="lag-transform-wildcards",
    )


def test_transformed_channels_are_billed_by_each_node_and_grow_with_the_scan():
    """M3d: a downstream wildcard consumer is billed for the transformed stream.

    Three complex modes become twelve real channels through a lag-1 transform,
    and two ``modes=None`` consumers read that stream. The transformed count
    decides the persistent product, the accumulator state, the final merge and
    the tile decision: 1024 trajectories of twelve channels are billed
    ``1024 * (12 + 12^2) * 8 = 1.2188 MiB`` of per-trajectory product per point
    per consumer, thirteen times the ``1024 * (3 + 3^2) * 8 = 96 KiB`` the
    pre-transform record would have suggested.
    """
    scan = 8
    plan = _lag_transform_scan_plan(scan_size=scan, memory_mib=150)
    assert plan.budget is not None
    assert plan.time_streaming_resolved == "time_streamed"
    # The twelve-channel chunk window is billed from the delivery capacity of
    # the node (M10a P1-1: the description carries the rule, the request the
    # batch and delivery size), 1024 * 4 * 12 * 8 * 4 = 1.5 MiB per consumer.
    # Two points fit one tile of the 150 MiB budget.
    assert plan.scan_tile_size == 2
    assert plan.tile_count == scan // 2

    n_traj = 1024
    n_modes = 12
    blocks = 8
    per_consumer_product = (
        n_traj * (n_modes + n_modes * n_modes) * 8  # per-trajectory moments
        + blocks * (2 * n_modes + 2 * n_modes * n_modes + 5) * 8  # segments
        # the point summary arrays and scalars (two boolean leaves included)
        + (n_modes + 5 + 4 * n_modes + 5 * n_modes * n_modes + 3) * 8
        + 2
    )
    per_point_product = 2 * per_consumer_product
    record_product = n_traj * (3 + 3 * 3) * 8
    assert n_traj * (n_modes + n_modes * n_modes) * 8 == 13 * record_product
    # 96 KiB per point x 1000 points against 1.2188 MiB x 1000 points.
    assert record_product * 1000 == int(93.75 * MIB)
    assert n_traj * (n_modes + n_modes * n_modes) * 8 * 1000 == int(1218.75 * MIB)

    entries = {
        entry.item: entry
        for stage in plan.budget.stages
        for entry in stage.entries
    }
    retained = entries["products.tile_retained"]
    assert retained.host_bytes == scan * per_point_product
    # The final merge holds the tile inputs next to the concatenated product.
    assert entries["products.merge_output"].host_bytes == scan * per_point_product
    scan_stage = {
        entry.item: entry for entry in plan.budget.stage("scan_finalize").entries
    }
    assert scan_stage["products.tile_retained"].host_bytes == scan * per_point_product
    assert scan_stage["products.merge_output"].host_bytes == scan * per_point_product
    # Both copies of the scan's product at the final merge, in bytes.
    assert 2 * scan * per_point_product == 41_745_472

    # Every consumer's accumulator state carries the twelve-channel, per-segment
    # compensator pair the declaration fixes.
    per_trajectory_state = 2 * (1 + blocks) * (n_modes + n_modes * n_modes) * 8
    # The chunk stage holds every point of the tile at once.
    tile = plan.scan_tile_size
    assert (
        entries["statistics.declared_trajectory_state"].host_bytes
        == tile * n_traj * 2 * per_trajectory_state
    )
    assert (
        entries["statistics.declared_point_counters"].host_bytes
        == tile * 2 * (blocks * 8 + (blocks + 1) * 8)
    )

    # The node plans report the same numbers the decision used, and they name
    # the stream the consumers really read.
    nodes = {node.analyser: node for node in plan.node_plans}
    assert nodes["filter"].output_channels == 12
    assert nodes["filter"].input_channels == 3
    assert nodes["filter"].output_samples == 64
    for label in ("low", "high"):
        node = nodes[label]
        assert node.input_channels == 12
        assert node.real_channels == 12
        assert node.input_dtype == "float64"
        assert node.planned_samples == 64
        assert node.final_product_bytes == per_consumer_product
        assert node.accumulated_bytes == scan * per_consumer_product

    # A tight budget separates the two chains: behind the three-channel
    # passthrough the same scan fits 24 MiB in several tiles, while the
    # twelve-channel chain needs more than 60 MiB for a single point and is
    # refused before anything is allocated or drawn. The three-channel budget
    # was 60 MiB before M4b billed every streaming consumer's chunk window by
    # the delivery capacity (four samples here) instead of the planned record
    # length: 1024 * 4 * 3 * 8 * 4 = 384 KiB instead of 1024 * 65 * 3 * 8 * 4 =
    # 6.1 MiB per consumer. M10a P1-1 removed the last reader of the
    # description's own reference window, so the twelve-channel chain now
    # bills 1024 * 4 * 12 * 8 * 4 = 1.5 MiB per consumer and the three-channel
    # scan with it: the passthrough scan fits 48 MiB in one tile and 24 MiB in
    # two, and the wide chain is still refused before anything is allocated.
    narrow = _lag_transform_scan_plan(scan_size=scan, memory_mib=24, wide=False)
    assert narrow.tile_count == 2
    assert narrow.memory.estimated_host_peak_bytes <= 24 * MIB
    with pytest.raises(SDEMemoryPlanningError, match="working-set budget"):
        _lag_transform_scan_plan(scan_size=scan, memory_mib=60)


# ---------------------------------------------------------------------------
# M10a P0-3 / P1-2: the column-mapping copy is billed when the mapping is not
# the identity (a column subset or reorder copies one point's chunk)
# ---------------------------------------------------------------------------


def _single_time_node_graph():
    statistics = ProductNode(
        node_id="analyser.statistics",
        producer="analyser:statistics",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[ProductDeclaration(name="statistics", kind=DataKind.STATISTICS)],
    )
    return ProductGraph(
        nodes=[statistics],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.statistics",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def test_a_non_identity_column_mapping_bills_the_whole_chunk_copy():
    graph = _single_time_node_graph()
    grid = ScanSpec.model_validate(
        {
            "axes": {
                "omega": {
                    "target": "model.budget_model.omega",
                    "values": [0, 1, 2, 3],
                }
            }
        }
    ).compile()

    def plan_for(modes):
        analysers = {
            "statistics": _TimeAnalyser(
                declaration=TimeStreamingDeclaration(
                    real_channels=2, statistical_blocks=4
                ),
                reducer=True,
                modes=modes,
            )
        }
        return build_execution_plan(
            config=EngineConfig(
                t0=0.0,
                t1=0.2,
                dt=0.01,
                n_traj=8,
                seed=3,
                rng_group_size=8,
                analysis_stride=1,
                record_modes=[0, 1, 2],
                time_streaming="required",
                trajectory_batching="off",
                trajectory_output=None,
            ),
            grid=grid,
            model=_Model(),
            backend=_Backend(),
            integrator=_Integrator(),
            analysers=analysers,
            resources=SimpleNamespace(
                gpu_memory_fraction=0.75, memory_limit_mib=16384
            ),
            device_memory=(80 * GIB, 80 * GIB),
            product_graph=graph,
            job="column-map",
        )

    def entries_of(plan):
        return {
            entry.item: entry
            for stage in plan.budget.stages
            for entry in stage.entries
        }

    identity = plan_for([0, 1, 2])
    assert "input_history.column_map_copy" not in entries_of(identity)

    mapped = plan_for([2, 0])
    assert mapped.time_plan is not None and mapped.budget is not None
    entry = entries_of(mapped)["input_history.column_map_copy"]
    batch = mapped.trajectory_batch_size
    samples = mapped.time_plan.record_samples
    # The copy is B*U*D_selected complex samples of one point, made one node
    # and one point at a time: fixed across the tile, not multiplied by it.
    assert entry.device_bytes == batch * samples * 2 * 16
    assert entry.host_bytes == 0
    assert entry.per_point is False
    assert mapped.scan_tile_size == 4
    # The sample block itself stays per point and is multiplied by the tile.
    block = entries_of(mapped)["integration.chunk_sample_block"]
    assert block.device_bytes == mapped.scan_tile_size * batch * samples * 3 * 16
    assert "input_history.column_map_copy" not in {
        entry.item for entry in mapped.budget.stage("advance").entries
    }


class _Float32Backend(_Backend):
    config = SimpleNamespace(float_dtype="float32")

    def rng_handle_footprint(self, rng=None):
        from qphase.backend.rng_state import RngHandleFootprint

        del rng
        return RngHandleFootprint(device_bytes=64 * 1024, note="planner double")


class _GroupBlockIntegrator(_Integrator):
    """A fused chunk entry that declares the logical-group block layout."""

    def supports_chunk_step(self, model, backend):
        return True

    def chunk_noise_capability(self, model, backend):
        from qphase_sde.numerics.noise_layout import LOGICAL_GROUP_BLOCK

        return LOGICAL_GROUP_BLOCK, True


def _float32_streamed_plan(mib, *, group_block):
    config = EngineConfig(
        t0=0.0,
        t1=2048 * 0.01,
        dt=0.01,
        n_traj=128,
        seed=127,
        rng_group_size=128,
        analysis_stride=2048,
        time_streaming="required",
        trajectory_batching="off",
        trajectory_output=None,
    )
    return build_execution_plan(
        config=config,
        grid=None,
        model=_Model(),
        backend=_Float32Backend(),
        integrator=_GroupBlockIntegrator() if group_block else _Integrator(),
        analysers=_declared(),
        resources=SimpleNamespace(gpu_memory_fraction=1.0),
        device_memory=(int(mib) * MIB, int(mib) * MIB),
        product_graph=_chain_graph(),
        job="noise",
    )


def test_a_float32_group_block_plan_bills_the_draw_temporary_and_rejects_tight():
    """M12a B3: a float32 target pays the float64 draw and the cast copy.

    The planner bills the same temporary in the declared logical-group block
    layout that it bills in the strided layout, so a budget below the peak is
    refused instead of being admitted on a 6 MiB noise buffer alone.
    """
    elements = 2048 * 128 * 6
    declared = _float32_streamed_plan(4096, group_block=True)
    entries = {
        entry.item: entry
        for stage in declared.budget.stages
        for entry in stage.entries
    }
    assert declared.memory.estimated_device_peak_bytes > 0
    assert entries["rng.noise_normal"].device_bytes == elements * 4
    assert entries["rng.group_block_layout"].device_bytes == elements * (8 + 4)
    strided = _float32_streamed_plan(4096, group_block=False)
    strided_entries = {
        entry.item: entry for stage in strided.budget.stages for entry in stage.entries
    }
    assert strided_entries["rng.randn_fallback_temp"].device_bytes == elements * (8 + 4)
    # The smallest budget that fits the declared plan is found, and one MiB
    # below it the job is refused: the temporary is part of the decision.
    low, high = 0, 4096
    while low < high:
        middle = (low + high) // 2
        try:
            _float32_streamed_plan(middle, group_block=True)
            high = middle
        except SDEMemoryPlanningError:
            low = middle + 1
    assert low > 0
    _float32_streamed_plan(low, group_block=True)
    with pytest.raises(SDEMemoryPlanningError, match="working-set budget"):
        _float32_streamed_plan(low - 1, group_block=True)
