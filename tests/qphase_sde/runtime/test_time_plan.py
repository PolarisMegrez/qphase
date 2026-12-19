"""T06/T13: the time plan, its policy matrix and the plan-only JSON entry.

The three execution dimensions are reported separately, the ``time_streaming``
policy resolves exactly as §2.2 of the task book prescribes, and the plan-only
entry exports the §4.2 manifest without running an integrator, drawing a random
number or building an index of the whole time axis.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase.backend.rng_state import RngCapabilities, RngRecoverability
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
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.planning import (
    PLANNER_VERSION,
    SDEMemoryPlanningError,
    StreamedPlanUnavailableError,
    build_execution_plan,
    build_plan_report,
    plan_json,
)

from ..conftest import StubTimeConsumer

MIB = 1024**2
GIB = 1024**3


class _Backend:
    config = SimpleNamespace(float_dtype="float64")

    def backend_name(self):
        return "cupy"


class _Model:
    name = "plan_model"
    n_modes = 3
    noise_dim = 6
    noise_basis = "real"
    params: dict = {}

    def drift(self, y, t, params):
        del t, params
        return np.zeros_like(y)

    def diffusion(self, y, t, params):
        del t, params
        return np.zeros(y.shape[:-1] + (self.n_modes, self.noise_dim))


class _Integrator:
    config = SimpleNamespace(chunk_steps=2048)


class _AdaptiveIntegrator(_Integrator):
    def supports_adaptive_step(self):
        return True


class _TimeAnalyser:
    def __init__(self, *, declaration=None, reducer=False, scan_tiling=True):
        self.declaration = declaration
        self.reducer_enabled = reducer
        self.scan_tiling = scan_tiling

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=self.scan_tiling,
            supports_time_streaming=self.declaration is not None,
            time_streaming=self.declaration,
        )

    def time_consumer(self):
        """Return the implementation half of a declared time-streaming contract."""
        if self.declaration is None:
            return None
        return StubTimeConsumer(self.declaration)

    def workspace(self, request):
        del request
        return AnalyserWorkspaceEstimate()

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


def _streaming_analysers(**declaration):
    return {
        "transform": _TimeAnalyser(declaration=TimeStreamingDeclaration(**declaration)),
        "statistics": _TimeAnalyser(
            declaration=TimeStreamingDeclaration(**declaration), reducer=True
        ),
    }


def _grid(size=5):
    return ScanSpec.model_validate(
        {
            "axes": {
                "omega": {
                    "target": "model.plan_model.omega",
                    "values": list(range(size)),
                }
            }
        }
    ).compile()


def _plan(**kwargs):
    kwargs.setdefault("analysers", _streaming_analysers(real_channels=12))
    kwargs.setdefault("graph", _chain_graph())
    graph = kwargs.pop("graph")
    kwargs.setdefault("grid", None)
    kwargs.setdefault("model", _Model())
    kwargs.setdefault("backend", _Backend())
    kwargs.setdefault("integrator", _Integrator())
    kwargs.setdefault(
        "resources",
        SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=16384),
    )
    kwargs.setdefault("device_memory", (80 * GIB, 80 * GIB))
    kwargs.setdefault("job", "plan")
    return build_execution_plan(product_graph=graph, **kwargs)


# ---------------------------------------------------------------------------
# the three dimensions
# ---------------------------------------------------------------------------


def test_three_dimensions_are_reported_separately():
    config = EngineConfig(
        t0=0.0,
        t1=10.24,
        dt=0.01,
        n_traj=8,
        seed=3,
        rng_group_size=4,
        analysis_stride=2,
        time_streaming="required",
        trajectory_output=None,
    )
    plan = _plan(config=config, grid=_grid(5))
    time_plan = plan.time_plan
    assert time_plan is not None

    # scan tile
    assert plan.scan_tile_size == 5
    assert plan.tile_count == 1
    # trajectory batch
    assert plan.trajectory_batch_size == 8
    assert plan.trajectory_batch_count == 1
    assert plan.logical_rng_group_size == 4
    # time chunk — decided by the declarations, not by the two above
    assert time_plan.time_chunk_steps == 2048
    assert time_plan.time_chunk_count == 1
    # 1024 observation steps at stride 2 give 513 samples; x[0] is delivered
    # before the first chunk, so the chunk itself produces 512 of them.
    assert time_plan.max_chunk_samples == 512
    assert time_plan.record_samples == 512
    assert time_plan.analysis_samples == plan.saved_samples == 513
    assert plan.analysis_scope == "full_scan"


@pytest.mark.parametrize(
    ("n_traj", "grid_size"),
    [(1, None), (4, None), (4, 5)],
    ids=["single-trajectory", "single-point", "multi-point"],
)
def test_streaming_entry_does_not_depend_on_grid_or_batch_counts(n_traj, grid_size):
    """No grid, one point and one trajectory reach the same strategy."""
    config = EngineConfig(
        t0=0.0,
        t1=4.1,
        dt=0.01,
        n_traj=n_traj,
        seed=5,
        rng_group_size=min(4, n_traj),
        time_streaming="required",
        trajectory_output=None,
    )
    plan = _plan(
        config=config,
        grid=None if grid_size is None else _grid(grid_size),
    )
    assert plan.time_plan is not None
    assert plan.time_plan.strategy == "time_streamed"
    # t1=4.1, dt=0.01: 410 observation steps, 411 samples, one chunk of 410.
    assert plan.time_plan.max_chunk_samples == 410
    assert plan.saved_samples == 411
    assert plan.scan_size == (1 if grid_size is None else grid_size)
    assert plan.trajectory_batch_count == 1


# ---------------------------------------------------------------------------
# policy matrix (§2.2)
# ---------------------------------------------------------------------------


def test_off_never_streams_and_reports_no_blocker():
    config = EngineConfig(
        t0=0.0,
        t1=4.1,
        dt=0.01,
        n_traj=4,
        seed=7,
        rng_group_size=4,
        time_streaming="off",
        trajectory_output=None,
    )
    plan = _plan(config=config)
    assert plan.time_plan is not None
    assert plan.time_plan.strategy == "materialized"
    assert not plan.time_plan.blockers
    assert plan.node_plans
    payload = plan.to_dict()
    assert payload["time_streaming_requested"] == "off"
    assert payload["time_streaming_resolved"] == "materialized"
    assert "streaming_blockers" not in payload
    # The chunk geometry is still reported: the reference path is chunked too.
    assert plan.time_plan.time_chunk_count == 1
    assert plan.time_plan.record_samples == plan.saved_samples == 411


def test_auto_falls_back_and_records_every_reason():
    analysers = {
        "transform": _TimeAnalyser(),
        "statistics": _TimeAnalyser(reducer=True),
    }
    config = EngineConfig(
        t0=0.0,
        t1=4.1,
        dt=0.01,
        n_traj=4,
        seed=7,
        rng_group_size=4,
        time_streaming="auto",
        trajectory_output={"stride": 1},
    )
    plan = _plan(config=config, analysers=analysers)
    time_plan = plan.time_plan
    assert time_plan is not None
    assert time_plan.strategy == "materialized"
    codes = [blocker.code for blocker in time_plan.blockers]
    assert codes.count("no_time_streaming") == 2
    assert "missing_incremental_writer" in codes
    assert len(plan.streaming_blockers) == len(time_plan.blockers)
    assert any("trajectories" in text for text in plan.streaming_blockers)


def test_required_lists_every_blocker_and_fails_before_allocating():
    analysers = {
        "transform": _TimeAnalyser(),
        "statistics": _TimeAnalyser(reducer=True),
    }
    config = EngineConfig(
        t0=0.0,
        t1=4.1,
        dt=0.01,
        n_traj=4,
        seed=7,
        rng_group_size=4,
        time_streaming="required",
        trajectory_output={"stride": 1},
    )
    with pytest.raises(SDEMemoryPlanningError) as excinfo:
        _plan(config=config, analysers=analysers)
    message = str(excinfo.value)
    assert "time_streaming='required'" in message
    assert "job 'plan'" in message
    assert "node 'transform'" in message
    assert "node 'statistics'" in message
    assert "trajectories" in message
    assert "blocked axis 'time'" in message
    assert "remedy" in message


def test_adaptive_stepping_forbids_time_streaming():
    config = EngineConfig(
        t0=0.0,
        t1=4.1,
        dt=0.01,
        n_traj=4,
        seed=7,
        rng_group_size=4,
        time_streaming="auto",
        trajectory_output=None,
        adaptive=True,
    )
    plan = _plan(config=config, integrator=_AdaptiveIntegrator())
    time_plan = plan.time_plan
    assert time_plan is not None
    assert time_plan.strategy == "materialized"
    assert [blocker.code for blocker in time_plan.blockers] == ["adaptive_stepping"]

    required = EngineConfig(
        t0=0.0,
        t1=4.1,
        dt=0.01,
        n_traj=4,
        seed=7,
        rng_group_size=4,
        time_streaming="required",
        trajectory_output=None,
        adaptive=True,
    )
    with pytest.raises(SDEMemoryPlanningError, match="adaptive"):
        _plan(config=required, integrator=_AdaptiveIntegrator())


def test_published_trajectory_needs_a_real_incremental_writer():
    config = EngineConfig(
        t0=0.0,
        t1=4.1,
        dt=0.01,
        n_traj=4,
        seed=7,
        rng_group_size=4,
        time_streaming="required",
        trajectory_output={"stride": 1},
    )
    with pytest.raises(SDEMemoryPlanningError, match="incremental_write"):
        _plan(config=config)

    from qphase.data import IncrementalWriteCapabilities

    class _Writer:
        def incremental_capabilities(self):
            return IncrementalWriteCapabilities(
                provider_id="fake/1",
                incremental_write=True,
                production_ready=True,
                reason="test",
            )

    plan = _plan(config=config, storage_provider=_Writer())
    assert plan.time_plan is not None
    assert plan.time_plan.strategy == "time_streamed"
    # The published trajectory keeps its own sampling grid in the plan.
    assert plan.trajectory_stride == 1
    assert plan.trajectory_samples == 411


def test_budget_failure_is_raised_before_allocation_when_no_path_fits():
    # No reducer: the record cannot be split into trajectory batches either,
    # so neither the streamed nor the batched path can fit this budget.
    analysers = {
        "transform": _TimeAnalyser(),
        "statistics": _TimeAnalyser(),
    }
    config = EngineConfig(
        t0=0.0,
        t1=50.0,
        dt=0.01,
        n_traj=64,
        seed=7,
        rng_group_size=4,
        time_streaming="auto",
        trajectory_batching="off",
        trajectory_output=None,
    )
    with pytest.raises(SDEMemoryPlanningError, match="working-set budget"):
        _plan(
            config=config,
            analysers=analysers,
            resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=8),
            device_memory=(8 * MIB, 8 * MIB),
        )


# ---------------------------------------------------------------------------
# plan-only JSON entry (§4.2)
# ---------------------------------------------------------------------------


def _report(**kwargs):
    kwargs.setdefault("analysers", _streaming_analysers(real_channels=12))
    kwargs.setdefault("graph", _chain_graph())
    graph = kwargs.pop("graph")
    kwargs.setdefault("grid", None)
    kwargs.setdefault("model", _Model())
    kwargs.setdefault("backend", _Backend())
    kwargs.setdefault("integrator", _Integrator())
    kwargs.setdefault(
        "resources",
        SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=16384),
    )
    kwargs.setdefault("device_memory", (80 * GIB, 80 * GIB))
    kwargs.setdefault("job", "report")
    return build_plan_report(product_graph=graph, **kwargs)


def test_plan_json_exports_the_section_4_2_manifest():
    config = EngineConfig(
        t0=0.0,
        t1=10.24,
        dt=0.01,
        n_traj=8,
        seed=3,
        rng_group_size=4,
        analysis_stride=2,
        time_streaming="required",
        trajectory_output=None,
    )
    report = _report(config=config, grid=_grid(5))
    text = json.dumps(report, allow_nan=False)
    assert json.loads(text) == report

    assert report["planner_version"] == PLANNER_VERSION
    assert report["job"] == "report"
    assert report["request"]["time_streaming"] == "required"
    assert report["strategy"]["time_streaming"] == "time_streamed"
    assert report["strategy"]["blockers"] == []
    assert report["strategy"]["missing_capabilities"] == []

    scan = report["dimensions"]["scan"]
    assert scan["scan_size"] == 5
    assert scan["tail_tile_size"] == 5 - scan["tile_size"] * (scan["tile_count"] - 1)
    trajectory = report["dimensions"]["trajectory"]
    assert trajectory["physical_batch_size"] == 8
    assert trajectory["logical_rng_group_size"] == 4
    assert trajectory["tail_batch_size"] == 8 - (
        trajectory["physical_batch_size"] * (trajectory["batch_count"] - 1)
    )
    time = report["dimensions"]["time"]
    assert time["steps"] == 1024
    assert time["warmup_steps"] == 0
    assert time["observation_steps"] == 1024
    assert time["analysis_stride"] == 2
    assert time["analysis_samples"] == 1024 // 2 + 1
    assert time["integration_call_limit"] == time["time_chunk_count"]
    assert time["max_chunk_samples"] == time["record_samples"] == 512
    assert time["statistical_blocks"] == 1

    capabilities = report["capabilities"]
    assert capabilities["backend"]["name"] == "cupy"
    assert capabilities["backend"]["real_dtype"] == "float64"
    assert capabilities["integrator"]["chunk_steps"] == 2048
    assert capabilities["writer"]["provider_id"] == "npz/3"
    assert capabilities["writer"]["incremental_write"] is False
    assert capabilities["analysers"]["transform"]["supports_time_streaming"] is True
    assert capabilities["analysers"]["transform"]["time_streaming"] == {
        "max_lookahead_samples": 0,
        "real_channels": 12,
        "statistical_blocks": 1,
        "retains_covariance": False,
        "state_bytes_per_trajectory": 0,
        "state_bytes_per_point": 0,
        "host_state_bytes_per_trajectory": 0,
        "host_state_bytes_per_point": 0,
        "sampling_stride": None,
        "supports_early_termination": False,
        "requires_known_length": False,
    }

    plan = report["plan"]
    assert plan["analysis_scope"] == "full_scan"
    assert plan["planner_version"] == PLANNER_VERSION
    assert {node["analyser"] for node in plan["node_plans"]} == {
        "transform",
        "statistics",
    }
    assert {node["phase"] for node in plan["node_plans"]} == {
        "chunk",
        "time_reduction",
    }
    budget = plan["budget"]
    assert budget["peak_stage"] == "chunk_analysis"
    assert [stage["name"] for stage in budget["stages"]] == [
        "advance",
        "chunk_analysis",
        "batch_finalize",
        "scan_finalize",
    ]
    assert budget["device_peak_bytes"] == plan["memory"]["estimated_device_peak_bytes"]
    assert budget["device_budget_headroom_bytes"] == (
        plan["budget_bytes"] - budget["device_peak_bytes"]
    )


def test_plan_report_records_the_m1_rng_recovery_level():
    class _ReplayOnlyBackend(_Backend):
        def rng_capabilities(self):
            return RngCapabilities(
                backend="cupy",
                algorithm="cupy.xorwow",
                recoverability=RngRecoverability.REPLAY_ONLY,
                device="cuda:0",
                device_bound=True,
                notes="no serializable state",
            )

    report = _report(
        config=EngineConfig(
            t0=0.0,
            t1=1.0,
            dt=0.01,
            n_traj=4,
            seed=1,
            rng_group_size=4,
            time_streaming="required",
            trajectory_output=None,
        ),
        backend=_ReplayOnlyBackend(),
    )
    rng = report["capabilities"]["backend"]["rng"]
    assert rng["recoverability"] == "replay_only"
    assert rng["algorithm"] == "cupy.xorwow"
    assert rng["device_bound"] is True


def test_plan_report_records_the_exact_numpy_rng_recovery_level():
    report = _report(
        config=EngineConfig(
            t0=0.0,
            t1=1.0,
            dt=0.01,
            n_traj=4,
            seed=1,
            rng_group_size=4,
            time_streaming="required",
            trajectory_output=None,
        ),
        backend=NumpyBackend(),
        device_memory=None,
        resources=SimpleNamespace(memory_limit_mib=4096),
    )
    rng = report["capabilities"]["backend"]["rng"]
    assert rng["recoverability"] == "exact"
    assert rng["algorithm"].startswith("numpy.")
    assert report["capabilities"]["backend"]["name"] == "numpy"
    assert report["plan"]["budget"]["device_peak_bytes"] == 0


def test_plan_only_entry_never_touches_the_integrator_or_the_rng():
    class _CountingIntegrator(_Integrator):
        steps = 0

        def step(self, *args, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("the planner called the integrator")

        def step_chunk(self, *args, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("the planner called the fused integrator")

    class _CountingBackend(NumpyBackend):
        rng_calls = 0

        def rng(self, seed):  # pragma: no cover - must not run
            type(self).rng_calls += 1
            raise AssertionError("the planner drew a random number")

    report = _report(
        config=EngineConfig(
            t0=0.0,
            t1=5.0,
            dt=0.01,
            n_traj=4,
            seed=1,
            rng_group_size=4,
            time_streaming="required",
            trajectory_output=None,
        ),
        backend=_CountingBackend(),
        integrator=_CountingIntegrator(),
        device_memory=None,
        resources=SimpleNamespace(memory_limit_mib=4096),
    )
    assert _CountingIntegrator.steps == 0
    assert _CountingBackend.rng_calls == 0
    assert report["plan"]["time_plan"]["streaming"] is True


# ---------------------------------------------------------------------------
# the 50-million-step plan-only smoke
# ---------------------------------------------------------------------------

SMOKE_STEPS = 50_000_000
SMOKE_DT = 0.01


def _smoke_config(**overrides):
    base = {
        "t0": 0.0,
        "t1": SMOKE_STEPS * SMOKE_DT,
        "dt": SMOKE_DT,
        "n_traj": 128,
        "seed": 127,
        "rng_group_size": 128,
        "analysis_stride": 1,
        "time_streaming": "required",
        "trajectory_batching": "auto",
        "trajectory_output": None,
    }
    base.update(overrides)
    return EngineConfig(**base)


def test_fifty_million_step_plan_only_smoke():
    config = _smoke_config()
    report = _report(
        config=config,
        analysers=_streaming_analysers(
            max_lookahead_samples=1, real_channels=12, statistical_blocks=4
        ),
        integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=2048)),
    )
    text = plan_json(
        config=config,
        model=_Model(),
        backend=_Backend(),
        integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=2048)),
        analysers=_streaming_analysers(
            max_lookahead_samples=1, real_channels=12, statistical_blocks=4
        ),
        resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=16384),
        device_memory=(80 * GIB, 80 * GIB),
        product_graph=_chain_graph(),
        job="smoke-50m",
        indent=None,
    )
    assert json.loads(text)["job"] == "smoke-50m"

    time = report["dimensions"]["time"]
    assert time["steps"] == 50_000_000
    assert time["observation_steps"] == 50_000_000
    assert time["analysis_samples"] == 50_000_001
    assert time["time_chunk_steps"] == 2048
    assert time["time_chunk_count"] == math.ceil(50_000_000 / 2048)
    assert time["tail_chunk_steps"] == 50_000_000 - 2048 * (
        time["time_chunk_count"] - 1
    )
    assert time["max_chunk_samples"] == 2048
    assert time["record_samples"] == 2048
    assert time["integration_call_limit"] == time["time_chunk_count"]
    assert time["max_delay_steps"] == 1
    assert time["statistical_blocks"] == 4
    assert time["trajectory_stride"] is None
    assert report["dimensions"]["trajectory"]["physical_batch_size"] == 128

    budget = report["plan"]["budget"]
    # Bounded working set: B*U*D complex, B*C*Z normal and B*U*A real channels.
    assert budget["stages"][1]["entries"]
    by_item = {
        entry["item"]: entry for stage in budget["stages"] for entry in stage["entries"]
    }
    assert by_item["integration.chunk_sample_block"]["device_bytes"] == (
        128 * 2048 * 3 * 16
    )
    assert by_item["rng.noise_normal"]["device_bytes"] == 128 * 2048 * 6 * 8
    assert by_item["chunk_analysis.real_channels"]["device_bytes"] == (
        128 * 2048 * 12 * 8
    )
    assert budget["device_peak_bytes"] < 1024 * MIB
    # The materialized reference of the same batch is three orders larger.
    assert budget["materialized_record_bytes"] == 128 * 50_000_001 * 3 * 16
    assert budget["materialized_record_bytes"] > 300 * 10**9
    assert budget["bounded_working_bytes"] * 100 < budget["materialized_record_bytes"]


def test_fifty_million_steps_without_time_capable_declarations_is_refused():
    """``required`` with real (non-streaming) declarations fails at planning.

    ``trajectory_diagnostics`` keeps the full-record analysis (it has no
    bounded chunk state), so it stays the real analyser whose declaration
    refuses a streamed plan; ``coherence_matrix`` — the stand-in of M3 — got
    its own time consumer in M4b and streams a 50-million-step record instead.
    """
    from qphase_sde.analyser.trajectory_diagnostic import TrajectoryDiagnostics

    analyser = TrajectoryDiagnostics(modes=[0, 1, 2])
    assert analyser.execution_capabilities().supports_time_streaming is False
    graph = ProductGraph(
        nodes=[
            ProductNode(
                node_id="analyser.moments",
                producer="analyser:trajectory_diagnostics",
                requirements=list(analyser.input_requirements()),
                outputs=list(analyser.output_specs(label="moments")),
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.moments",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )
    config = _smoke_config()
    with pytest.raises(SDEMemoryPlanningError, match="supports_time_streaming"):
        build_execution_plan(
            config=config,
            grid=None,
            model=_Model(),
            backend=_Backend(),
            integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=2048)),
            analysers={"moments": analyser},
            resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=16384),
            device_memory=(80 * GIB, 80 * GIB),
            product_graph=graph,
            job="smoke-50m-materialized",
        )


# ---------------------------------------------------------------------------
# the execution entry refuses a streamed plan
# ---------------------------------------------------------------------------


class _CountingNumpyBackend(NumpyBackend):
    def __init__(self):
        super().__init__()
        self.rng_calls = 0
        self.draws = 0

    def rng(self, seed):
        self.rng_calls += 1
        return super().rng(seed)

    def randn_into(self, rng, out):
        self.draws += 1
        return super().randn_into(rng, out)


class _CountingEuler(EulerMaruyama):
    def __init__(self):
        super().__init__()
        self.steps = 0

    def step(self, y, t, dt, model, noise, be, **kwargs):
        self.steps += 1
        return super().step(y, t, dt, model, noise, be, **kwargs)


def test_engine_refuses_a_streamed_plan_its_runtime_cannot_wire():
    """A plan whose time phase disagrees with its implementation is refused.

    The planner accepts the graph because every node declares a time contract,
    but a node planned as a chunk-local transform must implement a ``transform``
    consumer. Refusing it here keeps the runtime from executing a chunk node as
    a reducer (or the other way round) before any integration step runs.
    """
    backend = _CountingNumpyBackend()
    integrator = _CountingEuler()
    config = EngineConfig(
        t0=0.0,
        t1=0.04,
        dt=0.01,
        n_traj=4,
        seed=5,
        ic=[[0.0, 0.0, 0.0]],
        rng_group_size=4,
        time_streaming="required",
        trajectory_output=None,
    )
    engine = Engine(
        config=config,
        plugins={
            "backend": backend,
            "integrator": integrator,
            "model": _Model(),
            "analyser": _streaming_analysers(real_channels=3),
        },
        product_graph=_chain_graph(),
    )

    with pytest.raises(
        StreamedPlanUnavailableError, match="must agree on whether the node"
    ):
        engine.run()

    assert backend.rng_calls == 0
    assert backend.draws == 0
    assert integrator.steps == 0


def test_engine_runs_the_materialized_path_when_streaming_is_off():
    """``time_streaming: "off"`` keeps the whole-record reference path."""
    from qphase.core.registry import discovery, registry
    from qphase_sde.graph import compile_product_graph

    discovery.discover_plugins()
    section = {
        "moments": {"plugin": "moment_statistics", "config": {"modes": [0, 1, 2]}}
    }
    analyser = registry.create_plugin_instance(
        "analyser", {"name": "moment_statistics", "modes": [0, 1, 2]}
    )
    graph = compile_product_graph(
        plugin_config={"analyser": section}, registry=registry
    )
    assert graph is not None
    backend = _CountingNumpyBackend()
    integrator = _CountingEuler()
    config = EngineConfig(
        t0=0.0,
        t1=0.04,
        dt=0.01,
        n_traj=4,
        seed=5,
        ic=[["1.0+0.0j", "0.0+0.0j", "0.0+0.0j"]],
        rng_group_size=4,
        time_streaming="off",
        trajectory_output=None,
    )
    engine = Engine(
        config=config,
        plugins={
            "backend": backend,
            "integrator": integrator,
            "model": _Model(),
            "analyser": {"moments": analyser},
        },
        product_graph=graph,
    )
    result = engine.run()
    assert integrator.steps > 0
    assert "moments" in result.products
    resolved = result.metadata["execution_plan"]["time_streaming_resolved"]
    assert resolved == "materialized"


def test_materialized_fallback_keeps_the_full_record_budget():
    """A fallback plan reports the full record, not the chunk window."""
    analysers = {
        "transform": _TimeAnalyser(),
        "statistics": _TimeAnalyser(reducer=True),
    }
    config = EngineConfig(
        t0=0.0,
        t1=4.1,
        dt=0.01,
        n_traj=4,
        seed=7,
        rng_group_size=4,
        time_streaming="auto",
        trajectory_output=None,
    )
    plan = _plan(
        config=config,
        analysers=analysers,
        backend=NumpyBackend(),
        device_memory=None,
        resources=SimpleNamespace(memory_limit_mib=4096),
    )
    assert plan.time_plan is not None
    assert plan.time_plan.strategy == "materialized"
    assert plan.time_plan.record_samples == plan.saved_samples == 411
    assert plan.memory.trajectory_bytes_per_point == 4 * 411 * 3 * 16
    # The chunk geometry of the same run is still reported.
    assert plan.time_plan.max_chunk_samples == 410
    assert np.trunc(plan.saved_samples / 411) == 1.0
