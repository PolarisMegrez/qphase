"""T06/T10/T13: the time-streamed runtime end to end.

The streamed path is compared against the materialized reference *and* against
independent full-record expressions (§15.1). Every test that runs a job states
which execution strategy it expects, so a silent fallback of a ``required``
plan would fail here instead of passing quietly.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase.core.execution import CancellationToken
from qphase.core.registry import discovery, registry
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
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    owned_copy,
)
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.graph import compile_product_graph
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.observer import FirstPassageObserver
from qphase_sde.planning import (
    SDEMemoryPlanningError,
    StreamedPlanUnavailableError,
    build_execution_plan,
)
from qphase_sde.runtime.simulation_loop import TrajectoryDivergenceError

from .test_plan_allocation_guard import _AllocationGuard

MOMENT_CONFIG = {"modes": [0], "time_blocks": 2, "min_block_samples": 2}


class _OscillatorModel:
    """Deterministic-at-zero-noise model with complex drift and real noise."""

    name = "stream_osc"
    n_modes = 2
    noise_dim = 4
    noise_basis = "real"
    params: dict[str, object] = {"omega": 1.0}

    def drift(self, y, t, params):
        del t
        omega = np.asarray(params["omega"]).reshape(-1, 1)
        return 1j * omega * y

    def diffusion(self, y, t, params):
        del t, params
        noise = np.zeros(y.shape[:-1] + (self.n_modes, self.noise_dim), dtype=y.dtype)
        noise[..., 0, 0] = 0.4
        noise[..., 1, 1] = 0.4
        return noise


class _CountingEuler(EulerMaruyama):
    """Euler-Maruyama that counts integration calls and steps."""

    def __init__(self, chunk_steps: int | None = None):
        super().__init__()
        if chunk_steps is not None:
            self.config = SimpleNamespace(chunk_steps=int(chunk_steps))
        self.calls = 0
        self.steps = 0

    def step(self, y, t, dt, model, noise, be, **kwargs):
        self.calls += 1
        self.steps += 1
        return super().step(y, t, dt, model, noise, be, **kwargs)


def _moment_analyser(modes=None, **overrides):
    config = dict(MOMENT_CONFIG)
    config.update(overrides)
    if modes is not None:
        config["modes"] = list(modes)
    return registry.create_plugin_instance(
        "analyser", {"name": "moment_statistics", **config}
    )


def _moment_graph(section):
    """Compile the analyser graph of a ``{label: config}`` section."""
    discovery.discover_plugins()
    return compile_product_graph(plugin_config={"analyser": section}, registry=registry)


def _run(
    *,
    streaming="required",
    analysers=None,
    graph=None,
    model=None,
    integrator=None,
    observer=None,
    grid=None,
    n_traj=4,
    rng_group_size=4,
    trajectory_batching="auto",
    resources=None,
    **config,
):
    """Run one job and return its bundle plus the resolved execution plan."""
    base = dict(
        t0=0.0,
        t1=0.4,
        dt=0.01,
        n_traj=n_traj,
        seed=17,
        ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
        rng_group_size=rng_group_size,
        trajectory_output=None,
        time_streaming=streaming,
        trajectory_batching=trajectory_batching,
    )
    base.update(config)
    plugins = {
        "backend": NumpyBackend(),
        "integrator": integrator or EulerMaruyama(),
        "model": model or _OscillatorModel(),
    }
    if analysers is not None:
        plugins["analyser"] = analysers
    if observer is not None:
        plugins["observer"] = {"first_passage": observer}
    engine = Engine(config=EngineConfig(**base), plugins=plugins, product_graph=graph)
    context = SimpleNamespace(
        parameter_grid=grid,
        progress=None,
        cancellation=None,
        metadata={},
        resources=resources,
    )
    return engine.run(context=context)


def _payload(bundle, label="moments", name="occupation"):
    return np.asarray(bundle.products[label].handle(name).materialize())


def _observer(threshold=0.99, action="record", interval=3):
    return FirstPassageObserver(
        rule="state_norm",
        threshold=threshold,
        direction="above",
        check_interval_steps=interval,
        action=action,
    )


# ---------------------------------------------------------------------------
# T06: single point, single batch, parallel consumers, instance isolation
# ---------------------------------------------------------------------------


def test_single_point_single_batch_streams_and_matches_the_reference():
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    analyser = _moment_analyser(modes=[0, 1])

    streamed = _run(
        streaming="required",
        analysers={"moments": analyser},
        graph=graph,
    )
    materialized = _run(
        streaming="off",
        analysers={"moments": _moment_analyser(modes=[0, 1])},
        graph=graph,
    )

    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["time_plan"]["strategy"] == "time_streamed"
    assert plan["time_streaming_requested"] == "required"
    assert "trajectories" not in streamed.products

    for name in (
        "occupation",
        "occupation_product",
        "occupation_sem",
        "g2",
        "g2_sem",
        "per_trajectory_occupation",
        "time_blocks.occupation",
    ):
        np.testing.assert_allclose(
            _payload(streamed, "moments", name),
            _payload(materialized, "moments", name),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )
    assert int(streamed.products["moments"].handle("n_samples").materialize()) == 41
    assert int(streamed.products["moments"].handle("n_traj").materialize()) == 4


@pytest.mark.parametrize("chunk_steps", [None, 7, 16, 41])
def test_chunk_boundaries_do_not_change_the_statistics(chunk_steps):
    """The same job under every chunking keeps every statistic (§5.1)."""
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    reference = _run(
        streaming="off",
        analysers={"moments": _moment_analyser(modes=[0, 1])},
        graph=graph,
    )
    streamed = _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[0, 1])},
        graph=graph,
        integrator=_CountingEuler(chunk_steps=chunk_steps),
    )
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    expected_steps = 1 if chunk_steps is None else chunk_steps
    expected_chunks = -(-40 // expected_steps)
    assert plan["time_plan"]["time_chunk_steps"] == expected_steps
    assert plan["time_plan"]["time_chunk_count"] == expected_chunks
    for name in ("occupation", "g2", "per_trajectory_occupation", "g2_sem"):
        np.testing.assert_allclose(
            _payload(streamed, "moments", name),
            _payload(reference, "moments", name),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )


def test_parallel_statistics_integrate_once_and_keep_their_own_state():
    """Two instances of one plugin under different labels share one record."""
    section = {
        "mode_a": {
            "plugin": "moment_statistics",
            "config": {"modes": [0], "time_blocks": 2, "min_block_samples": 2},
        },
        "mode_b": {
            "plugin": "moment_statistics",
            "config": {"modes": [1], "time_blocks": 2, "min_block_samples": 2},
        },
    }
    graph = _moment_graph(section)
    analysers = {
        "mode_a": _moment_analyser(modes=[0], time_blocks=2),
        "mode_b": _moment_analyser(modes=[1], time_blocks=2),
    }
    integrator = _CountingEuler(chunk_steps=8)
    streamed = _run(
        streaming="required",
        analysers=analysers,
        graph=graph,
        integrator=integrator,
    )
    assert (
        streamed.metadata["execution_plan"]["time_streaming_resolved"]
        == "time_streamed"
    )
    # One integration pass for both consumers: 40 steps in chunks of 8.
    assert integrator.steps == 40
    assert integrator.calls == 40

    reference_integrator = _CountingEuler(chunk_steps=8)
    materialized = _run(
        streaming="off",
        analysers={
            "mode_a": _moment_analyser(modes=[0], time_blocks=2),
            "mode_b": _moment_analyser(modes=[1], time_blocks=2),
        },
        graph=graph,
        integrator=reference_integrator,
    )
    assert reference_integrator.steps == integrator.steps
    assert set(streamed.products) == {"mode_a", "mode_b"}
    for label in ("mode_a", "mode_b"):
        assert int(streamed.products[label].handle("n_samples").materialize()) == 41
        np.testing.assert_allclose(
            _payload(streamed, label, "occupation"),
            _payload(materialized, label, "occupation"),
            rtol=1e-12,
            atol=1e-14,
        )
    # The two labels observed different modes: their states are not shared.
    occupation_a = _payload(streamed, "mode_a", "occupation").reshape(-1)
    occupation_b = _payload(streamed, "mode_b", "occupation").reshape(-1)
    assert occupation_a.shape == occupation_b.shape == (1,)
    assert occupation_a[0] > 0.0
    assert occupation_a[0] != occupation_b[0]


# ---------------------------------------------------------------------------
# T10: physical evolution, observers, early stop, cancellation, guards
# ---------------------------------------------------------------------------


def test_observer_semantics_match_the_materialized_baseline():
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    reference = _run(
        streaming="off",
        analysers={"moments": _moment_analyser(modes=[0])},
        graph=graph,
        observer=_observer(threshold=1.2),
    )
    streamed = _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[0])},
        graph=graph,
        observer=_observer(threshold=1.2),
        integrator=_CountingEuler(chunk_steps=6),
    )
    assert (
        streamed.metadata["execution_plan"]["time_streaming_resolved"]
        == "time_streamed"
    )
    left = reference.metadata["observer_payloads"]["first_passage"]
    right = streamed.metadata["observer_payloads"]["first_passage"]
    for key in (
        "hit",
        "censored",
        "first_hit_step",
        "first_hit_time",
        "value_before_hit",
        "value_at_hit",
        "effective_end_time",
    ):
        np.testing.assert_array_equal(
            np.asarray(right[key]), np.asarray(left[key]), err_msg=key
        )
    assert right["check_interval_steps"] == left["check_interval_steps"] == 3
    # The final state is part of the last sample, so the per-trajectory
    # occupation pins the trajectory evolution including the last step.
    np.testing.assert_allclose(
        _payload(streamed, "moments", "per_trajectory_occupation"),
        _payload(reference, "moments", "per_trajectory_occupation"),
        rtol=1e-12,
        atol=1e-14,
    )


def test_early_stop_of_an_observer_only_stream_keeps_the_real_samples():
    """An observer-only job streams and stops early without padding."""
    streamed = _run(
        streaming="required",
        observer=_observer(threshold=1.05, action="stop_batch"),
        ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
    )
    materialized = _run(
        streaming="off",
        observer=_observer(threshold=1.05, action="stop_batch"),
        ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
        trajectory_output=None,
    )
    assert (
        streamed.metadata["execution_plan"]["time_streaming_resolved"]
        == "time_streamed"
    )
    left = materialized.metadata["observer_payloads"]["first_passage"]
    right = streamed.metadata["observer_payloads"]["first_passage"]
    np.testing.assert_array_equal(
        np.asarray(right["first_hit_step"]), np.asarray(left["first_hit_step"])
    )
    np.testing.assert_array_equal(
        np.asarray(right["effective_end_time"]), np.asarray(left["effective_end_time"])
    )
    assert right["n_hit"] == left["n_hit"] >= 1
    # trajectory_output: null publishes no trajectory, however the run went.
    assert "trajectories" not in streamed.products
    assert "trajectories" not in materialized.products
    assert streamed.metadata["observer_payloads"]["first_passage"]["n_traj"] == 4


def test_early_stop_is_refused_when_a_consumer_needs_the_record_length():
    """A length-dependent consumer cannot segment a truncated record."""
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    with pytest.raises(SDEMemoryPlanningError, match="may end the run early"):
        _run(
            streaming="required",
            analysers={"moments": _moment_analyser(modes=[0])},
            graph=graph,
            observer=_observer(threshold=1.05, action="stop_batch"),
        )
    # The same job with a recording observer stays streamed.
    plan = _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[0])},
        graph=graph,
        observer=_observer(threshold=1.05, action="record"),
    )
    assert plan.metadata["execution_plan"]["time_streaming_resolved"] == "time_streamed"


def test_cancellation_releases_the_streamed_run():
    token = CancellationToken()
    token.cancel()
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    with pytest.raises(Exception, match="cancel"):
        engine_bundle(
            analysers={"moments": _moment_analyser(modes=[0])},
            graph=graph,
            cancellation=token,
        )


def engine_bundle(*, analysers, graph, cancellation):
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=0.4,
            dt=0.01,
            n_traj=4,
            seed=17,
            ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
            rng_group_size=4,
            trajectory_output=None,
            time_streaming="required",
        ),
        plugins={
            "backend": NumpyBackend(),
            "integrator": EulerMaruyama(),
            "model": _OscillatorModel(),
            "analyser": analysers,
        },
        product_graph=graph,
    )
    return engine.run(
        context=SimpleNamespace(
            parameter_grid=None,
            progress=None,
            cancellation=cancellation,
            metadata={},
        )
    )


def test_state_norm_guard_fires_in_the_streamed_loop_too():
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    for streaming in ("off", "required"):
        with pytest.raises(TrajectoryDivergenceError, match="escaped the configured"):
            _run(
                streaming=streaming,
                analysers={"moments": _moment_analyser(modes=[0])},
                graph=graph,
                max_state_norm=0.5,
                state_check_interval_steps=5,
                ic=[[3.0 + 0.0j, 0.0 + 0.0j]],
            )


# ---------------------------------------------------------------------------
# T13: the streamed working set does not grow with the record
# ---------------------------------------------------------------------------


def test_streamed_run_allocates_no_record_sized_array():
    """A 3000-step streamed run allocates only chunk-sized arrays."""
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    steps = 3000
    chunk_steps = 100
    n_traj = 4
    n_modes = 2
    # One chunk of samples is n_traj * 100 * 2 = 800 elements; the whole
    # record would be n_traj * 3001 * 2 = 24008.
    limit = 3 * n_traj * chunk_steps * n_modes
    with _AllocationGuard(max_elements=limit) as guard:
        bundle = _run(
            streaming="required",
            analysers={"moments": _moment_analyser(modes=[0])},
            graph=graph,
            integrator=_CountingEuler(chunk_steps=chunk_steps),
            t0=0.0,
            t1=steps * 0.001,
            dt=0.001,
            n_traj=n_traj,
            seed=23,
        )
    assert not guard.violations
    assert (
        bundle.metadata["execution_plan"]["time_streaming_resolved"] == "time_streamed"
    )
    assert (
        int(bundle.products["moments"].handle("n_samples").materialize()) == steps + 1
    )
    assert guard.max_seen <= limit


def test_materialized_run_of_the_same_job_would_allocate_the_record():
    """The guard catches the violation it is supposed to catch."""
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    limit = 3 * 4 * 100 * 2
    with pytest.raises(AssertionError, match="elements"):
        with _AllocationGuard(max_elements=limit):
            _run(
                streaming="off",
                analysers={"moments": _moment_analyser(modes=[0])},
                graph=graph,
                integrator=_CountingEuler(chunk_steps=100),
                t0=0.0,
                t1=3.0,
                dt=0.001,
                n_traj=4,
                seed=23,
            )


@pytest.mark.parametrize(("t0", "chunk_steps"), [(0.15, 5), (0.15, 17), (0.0, 5)])
def test_warmup_steps_are_not_counted_as_observation_samples(t0, chunk_steps):
    """The first observation sample is reached at step W and counted once."""
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    reference = _run(
        streaming="off",
        analysers={"moments": _moment_analyser(modes=[0, 1])},
        graph=graph,
        t0=t0,
    )
    streamed = _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[0, 1])},
        graph=graph,
        t0=t0,
        integrator=_CountingEuler(chunk_steps=chunk_steps),
    )
    assert (
        streamed.metadata["execution_plan"]["time_streaming_resolved"]
        == "time_streamed"
    )
    warmup = round(t0 / 0.01)
    assert streamed.metadata["warmup_steps"] == warmup
    # 40 integration steps, warm-up included; observation samples are N+1.
    expected = (40 - warmup) + 1
    assert (
        int(streamed.products["moments"].handle("n_samples").materialize()) == expected
    )
    assert (
        int(reference.products["moments"].handle("n_samples").materialize()) == expected
    )
    for name in ("occupation", "g2", "per_trajectory_occupation"):
        np.testing.assert_allclose(
            _payload(streamed, "moments", name),
            _payload(reference, "moments", name),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )
    assert float(
        streamed.products["moments"].handle("t0").materialize()
    ) == pytest.approx(t0)


# ---------------------------------------------------------------------------
# sampling union: analysis and trajectory output on independent grids
# ---------------------------------------------------------------------------


def _deterministic_model():
    class _Growth:
        name = "growth"
        n_modes = 2
        noise_dim = 2
        noise_basis = "real"
        params: dict[str, object] = {}

        def drift(self, y, t, params):
            del t, params
            return np.ones_like(y)

        def diffusion(self, y, t, params):
            del t, params
            return np.zeros(y.shape[:-1] + (2, 2), dtype=y.dtype)

    return _Growth()


def _three_mode_growth_model():
    class _Growth:
        """Deterministic unit growth over three modes (physical mode 2 used)."""

        name = "growth3"
        n_modes = 3
        noise_dim = 3
        noise_basis = "real"
        params: dict[str, object] = {}

        def drift(self, y, t, params):
            del t, params
            return np.ones_like(y)

        def diffusion(self, y, t, params):
            del t, params
            return np.zeros(y.shape[:-1] + (3, 3), dtype=y.dtype)

    return _Growth()


def _alpha(bundle):
    data = bundle.products["trajectories"].handle("alpha").materialize()
    return np.asarray(data)


@pytest.mark.parametrize(("analysis_stride", "output_stride"), [(2, 3), (1, 4), (4, 2)])
def test_analysis_and_output_sampling_are_independent(analysis_stride, output_stride):
    """One call returns the union of both grids; each consumer keeps its own."""
    dt = 0.01
    steps = 30
    bundle = _run(
        streaming="off",
        analysis_stride=analysis_stride,
        trajectory_output={"stride": output_stride},
        model=_deterministic_model(),
        integrator=_CountingEuler(chunk_steps=7),
        t1=steps * dt,
        dt=dt,
        n_traj=2,
        ic=[[0.0 + 0.0j, 0.0 + 0.0j]],
    )
    product = bundle.products["trajectories"]
    alpha = _alpha(bundle)
    assert alpha.shape[0] == 1
    # Output grid: steps 0, output_stride, 2*output_stride, ...
    output_samples = steps // output_stride + 1
    assert alpha.shape[2] == output_samples
    expected = np.arange(output_samples) * output_stride * dt
    np.testing.assert_allclose(alpha[0, 0, :, 0], expected, rtol=1e-12, atol=1e-14)
    time_axis = product.axis("time")
    assert time_axis.step == pytest.approx(dt * output_stride)
    assert time_axis.size == output_samples
    assert product.attributes["trajectory_stride"] == output_stride
    plan = bundle.metadata["execution_plan"]
    assert plan["analysis_stride"] == analysis_stride
    assert plan["saved_samples"] == steps // analysis_stride + 1
    assert plan["trajectory_stride"] == output_stride
    assert plan["trajectory_samples"] == output_samples


def test_union_sampling_serves_two_consumers_from_one_call():
    """The analysis record and the published grid never resample each other."""
    dt = 0.02
    steps = 20
    bundle = _run(
        streaming="off",
        analysis_stride=3,
        trajectory_output={"stride": 2},
        model=_deterministic_model(),
        integrator=_CountingEuler(chunk_steps=6),
        t1=steps * dt,
        dt=dt,
        n_traj=2,
        ic=[[0.0 + 0.0j, 0.0 + 0.0j]],
    )
    alpha = _alpha(bundle)
    output_samples = steps // 2 + 1
    assert alpha.shape[2] == output_samples
    np.testing.assert_allclose(
        alpha[0, 0, :, 0],
        np.arange(output_samples) * 2 * dt,
        rtol=1e-12,
        atol=1e-14,
    )


# ---------------------------------------------------------------------------
# scan tiling and trajectory batching on the streamed path
# ---------------------------------------------------------------------------


def test_streamed_scan_and_batches_keep_point_and_batch_alignment():
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    grid = ScanSpec.model_validate(
        {
            "axes": {
                "omega": {"target": "model.stream_osc.omega", "values": [0.5, 1.0, 1.5]}
            }
        }
    ).compile()
    streamed = _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[0])},
        graph=graph,
        grid=grid,
        n_traj=6,
        rng_group_size=3,
        trajectory_batching="required",
        trajectory_batch_size=3,
    )
    materialized = _run(
        streaming="off",
        analysers={"moments": _moment_analyser(modes=[0])},
        graph=graph,
        grid=grid,
        n_traj=6,
        rng_group_size=3,
        trajectory_batching="required",
        trajectory_batch_size=3,
    )
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["trajectory_batch_count"] == 2
    occupation = _payload(streamed, "moments", "occupation")
    assert occupation.shape == (3, 1)
    np.testing.assert_allclose(
        occupation,
        _payload(materialized, "moments", "occupation"),
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        _payload(streamed, "moments", "per_trajectory_occupation"),
        _payload(materialized, "moments", "per_trajectory_occupation"),
        rtol=1e-12,
        atol=1e-14,
    )
    assert dict(streamed.axes)["omega"].tolist() == [0.5, 1.0, 1.5]


# ---------------------------------------------------------------------------
# identity, channels, grids, cancellation and the analyze policy
# ---------------------------------------------------------------------------


def test_consumer_identities_are_absolute_not_tile_local():
    """Points and trajectories carry their global identity across tiles/batches.

    A five-point scan with three trajectories per point and batches of two: the
    consumer must be told its absolute scan point and the global trajectory id
    its batch starts at, never a tile-local row.
    """
    discovery.discover_plugins()
    seen: list[tuple[int, int, int, int, int]] = []
    real = _moment_analyser(modes=[0, 1], time_blocks=2)

    class _RecordingConsumer:
        """Delegate to the real consumer and record each chunk's identity."""

        def __init__(self):
            self._inner = real.time_consumer()
            self._points: dict[int, int] = {}

        def capabilities(self):
            return self._inner.capabilities()

        def prepare(self, schema, plan, backend):
            self._points.setdefault(id(backend), schema.point_index)
            schema_point = schema.point_index
            state = self._inner.prepare(schema, plan, backend)
            return {"inner": state, "point": schema_point}

        def consume(self, chunk, state, context):
            assert state["point"] == chunk.point_index
            seen.append(
                (
                    state["point"],
                    chunk.point_index,
                    chunk.trajectory_start,
                    chunk.n_traj,
                )
            )
            return self._inner.consume(chunk, state["inner"], context)

        def finalize(self, state, end):
            return self._inner.finalize(state["inner"], end)

        def checkpoint(self, state):
            return self._inner.checkpoint(state["inner"])

        def restore(self, snapshot, plan, backend):
            return self._inner.restore(snapshot, plan, backend)

    class _RecordingAnalyser:
        """The real analyser with a recording consumer in front of its own."""

        def __init__(self):
            self.config = real.config
            self._inner = real

        def execution_capabilities(self):
            return real.execution_capabilities()

        def time_consumer(self):
            return _RecordingConsumer()

        def workspace(self, request):
            return real.workspace(request)

        def reducer(self):
            return real.reducer()

        def input_requirements(self):
            return real.input_requirements()

        def output_specs(self, *, label):
            return real.output_specs(label=label)

    section = {
        "moments": {
            "plugin": "moment_statistics",
            "config": {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2},
        }
    }
    graph = _moment_graph(section)
    grid = ScanSpec.model_validate(
        {
            "axes": {
                "omega": {
                    "target": "model.stream_osc.omega",
                    "values": [0.5, 1.0, 1.5, 2.0, 2.5],
                }
            }
        }
    ).compile()
    streamed = _run(
        streaming="required",
        analysers={"moments": _RecordingAnalyser()},
        graph=graph,
        grid=grid,
        n_traj=15,
        rng_group_size=4,
        trajectory_batching="required",
        trajectory_batch_size=8,
    )
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["trajectory_batch_count"] == 2
    # Five absolute scan points; batches of eight trajectories out of fifteen
    # start at global trajectory 0 and 8 (both aligned with the RNG groups).
    assert sorted({entry[0] for entry in seen}) == [0, 1, 2, 3, 4]
    assert sorted({entry[2] for entry in seen}) == [0, 8]
    advanced: dict[tuple[int, int], int] = {}
    for point, _chunk_point, start, n_traj in seen:
        assert n_traj == (8 if start == 0 else 7)
        advanced[(point, start)] = advanced.get((point, start), 0) + n_traj
    # One delivery per analysis sample (chunk_steps=1) carries the rows of its
    # batch for every point: no trajectory is dropped or counted twice.
    samples = np.asarray(streamed.products["moments"].handle("n_samples").materialize())
    assert set(samples.reshape(-1).tolist()) == {41}
    samples = 41
    assert advanced == {
        **{(point, 0): samples * 8 for point in range(5)},
        **{(point, 8): samples * 7 for point in range(5)},
    }
    assert _payload(streamed, "moments", "occupation").shape == (5, 2)


@pytest.mark.parametrize(
    ("record_modes", "output_modes", "expected_modes"),
    [
        ([2], None, [2]),
        ([2, 0], [0, 2], [0, 2]),
        ([2, 1], [1], [1]),
        # The original audit case: analysis mode 2, published mode 1 - the
        # output selection is not a subset of the analysis selection at all.
        ([2], [1], [1]),
    ],
)
@pytest.mark.parametrize("output_stride", [2, 3])
@pytest.mark.parametrize("t0", [0.0, 0.05])
def test_initial_state_and_columns_follow_physical_modes(
    record_modes, output_modes, expected_modes, output_stride, t0
):
    """Analysis and output selections are independent physical-mode mappings.

    The integrator saves the union of the modes both need; the analysis record
    keeps only the recorded modes and the published product only the output
    modes. With a warm-up the first published sample is the state reached at
    ``t0``, so both records are anchored by *physical* mode, never by a record
    column. ``output_stride=2`` shares the analysis grid; ``3`` is independent.
    """
    dt = 0.01
    steps = 17
    analysis_stride = 2
    ic = [[0.0 + 0.0j, 5.0 + 1.0j, 2.0 - 3.0j]]
    bundle = _run(
        streaming="off",
        analysis_stride=analysis_stride,
        trajectory_output={"stride": output_stride, "modes": output_modes},
        record_modes=record_modes,
        model=_three_mode_growth_model(),
        integrator=_CountingEuler(chunk_steps=5),
        t0=t0,
        t1=t0 + steps * dt,
        dt=dt,
        n_traj=2,
        ic=ic,
    )
    product = bundle.products["trajectories"]
    alpha = _alpha(bundle)
    recorded = product.attributes["mode_indices"]
    assert recorded == expected_modes
    warmup = round(t0 / dt)
    # The published grid is anchored at the observation start: its samples sit
    # at integration steps warmup + i * output_stride inside a steps-long window.
    output_samples = steps // output_stride + 1
    assert alpha.shape[3] == len(recorded)
    assert alpha.shape[2] == output_samples
    # Mode i grows by one unit per integration step from its own initial value,
    # including the warm-up steps that precede the first published sample.
    for column, mode in enumerate(recorded):
        initial = complex(ic[0][mode])
        expected = initial + (warmup + np.arange(output_samples) * output_stride) * dt
        np.testing.assert_allclose(
            alpha[0, 0, :, column], expected, rtol=1e-12, atol=1e-14
        )
        # The published product carries its physical mode label.
        assert product.attributes["mode_indices"][column] == expected_modes[column]


def test_adaptive_stepping_refuses_a_non_derivable_output_grid():
    """A2: an output grid the interpolated record cannot serve is refused early.

    The refusal is a planning decision: no array is allocated and no random
    number is drawn, because the job never reaches the integrator.
    """
    from qphase_sde.integrator.srk import GenericSRK, GenericSRKConfig

    calls = {"step": 0, "spawn": 0}

    class _SpyBackend(NumpyBackend):
        def __init__(self):
            super().__init__()
            self.allocations = 0

        def empty(self, shape, dtype=None):
            self.allocations += 1
            return super().empty(shape, dtype)

        def zeros(self, shape, dtype=None):
            self.allocations += 1
            return super().zeros(shape, dtype)

        def spawn_rngs(self, master_seed, n):
            calls["spawn"] += 1
            return super().spawn_rngs(master_seed, n)

    class _SpySRK(GenericSRK):
        def step(self, *args, **kwargs):
            calls["step"] += 1
            return super().step(*args, **kwargs)

        def step_adaptive(self, *args, **kwargs):
            calls["step"] += 1
            return super().step_adaptive(*args, **kwargs)

    backend = _SpyBackend()
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=0.4,
            dt=0.01,
            n_traj=4,
            seed=17,
            ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
            rng_group_size=4,
            trajectory_output={"stride": 1},
            analysis_stride=4,
            adaptive=True,
            time_streaming="off",
        ),
        plugins={
            "backend": backend,
            "integrator": _SpySRK(GenericSRKConfig(method="heun")),
            "model": _OscillatorModel(),
        },
    )
    with pytest.raises(SDEMemoryPlanningError, match="adaptive stepping"):
        engine.run(
            context=SimpleNamespace(
                parameter_grid=None,
                progress=None,
                cancellation=None,
                metadata={},
            )
        )
    # The refusal happened before the run could allocate a record or draw noise.
    assert backend.allocations == 0
    assert calls == {"step": 0, "spawn": 0}


def test_direct_run_sde_cannot_bypass_the_adaptive_output_grid_check():
    """A2: Engine.run_sde refuses exactly what the planner refuses, early.

    The shared applicability check runs in the direct execution entry too, so
    a direct caller cannot allocate a record or draw a random number for an
    adaptive run whose published grid is not derivable from the analysis
    record (neither an independent stride nor an independent mode selection).
    """
    from qphase_sde.integrator.srk import GenericSRK, GenericSRKConfig

    calls = {"step": 0, "spawn": 0, "rng": 0}

    class _SpyBackend(NumpyBackend):
        def __init__(self):
            super().__init__()
            self.allocations = 0

        def empty(self, shape, dtype=None):
            self.allocations += 1
            return super().empty(shape, dtype)

        def zeros(self, shape, dtype=None):
            self.allocations += 1
            return super().zeros(shape, dtype)

        def rng(self, seed=None):
            calls["rng"] += 1
            return super().rng(seed)

        def spawn_rngs(self, master_seed, n):
            calls["spawn"] += 1
            return super().spawn_rngs(master_seed, n)

    class _SpySRK(GenericSRK):
        def step(self, *args, **kwargs):
            calls["step"] += 1
            return super().step(*args, **kwargs)

        def step_adaptive(self, *args, **kwargs):
            calls["step"] += 1
            return super().step_adaptive(*args, **kwargs)

    timeout = {"t0": 0.0, "observation_start": 0.0, "dt": 0.01, "steps": 40}
    for config, kwargs in (
        (
            EngineConfig(
                t0=0.0,
                t1=0.4,
                dt=0.01,
                n_traj=4,
                seed=17,
                ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
                rng_group_size=4,
                trajectory_output={"stride": 1},
                analysis_stride=4,
                adaptive=True,
                time_streaming="off",
            ),
            {"return_stride": 4, "output_stride": 1, "published_out": {}},
        ),
        (
            EngineConfig(
                t0=0.0,
                t1=0.4,
                dt=0.01,
                n_traj=4,
                seed=17,
                ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
                rng_group_size=4,
                record_modes=[0],
                trajectory_output={"stride": 4, "modes": [1]},
                analysis_stride=4,
                adaptive=True,
                time_streaming="off",
            ),
            {"return_stride": 4, "output_stride": 4, "published_out": {}},
        ),
    ):
        backend = _SpyBackend()
        engine = Engine(
            config=config,
            plugins={
                "backend": backend,
                "integrator": _SpySRK(GenericSRKConfig(method="heun")),
                "model": _OscillatorModel(),
            },
        )
        with pytest.raises(SDEMemoryPlanningError, match="adaptive stepping"):
            engine.run_sde(
                model=_OscillatorModel(),
                ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
                time=timeout,
                n_traj=4,
                seed=17,
                **kwargs,
            )
        assert backend.allocations == 0
        assert calls == {"step": 0, "spawn": 0, "rng": 0}


def test_an_early_stop_publishes_only_the_real_output_prefix():
    """A2: the published record stops at its last really written sample."""
    dt = 0.01
    steps = 40
    observer = FirstPassageObserver(
        rule="state_norm",
        threshold=0.35,
        direction="above",
        check_interval_steps=3,
        action="stop_batch",
    )
    bundle = _run(
        streaming="off",
        analysis_stride=4,
        trajectory_output={"stride": 1},
        model=_deterministic_model(),
        integrator=_CountingEuler(chunk_steps=5),
        observer=observer,
        t0=0.0,
        t1=steps * dt,
        dt=dt,
        n_traj=2,
        ic=[[0.0 + 0.0j, 0.0 + 0.0j]],
    )
    alpha = _alpha(bundle)
    stop = bundle.metadata["observer_payloads"]["first_passage"]
    effective_steps = int(np.asarray(stop["first_hit_step"]).reshape(-1)[0])
    assert effective_steps < steps
    # Published prefix: x[0] .. x[effective_steps], every value the real state.
    assert alpha.shape[2] == effective_steps + 1
    np.testing.assert_allclose(
        alpha[0, 0, :, 0], np.arange(effective_steps + 1) * dt, rtol=1e-12
    )


def test_streamed_plan_keeps_the_original_scan_descriptor():
    """The streamed bundle restores axes, shape and combine of the scan."""
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    cases = (
        (
            {
                "axes": {
                    "omega": {"target": "model.stream_osc.omega", "values": [0.5, 1.0]},
                    "gain": {"target": "model.stream_osc.gain", "values": [1.0, 2.0]},
                }
            },
            (2, 2),
            "cartesian",
        ),
        (
            {
                "axes": {
                    "omega": {"target": "model.stream_osc.omega", "values": [0.5, 1.0]},
                },
                "combine": "zipped",
            },
            (2,),
            "zipped",
        ),
    )
    for spec, expected_shape, expected_combine in cases:
        grid = ScanSpec.model_validate(spec).compile()
        model = _OscillatorModel()
        model.params = {"omega": 1.0, "gain": 1.0}
        streamed = _run(
            streaming="required",
            analysers={"moments": _moment_analyser(modes=[0])},
            graph=graph,
            grid=grid,
            model=model,
            n_traj=4,
            rng_group_size=4,
        )
        plan = streamed.metadata["execution_plan"]
        assert plan["time_streaming_resolved"] == "time_streamed"
        assert streamed.shape == expected_shape
        assert set(streamed.axes) == set(grid.axes)
        assert streamed.metadata.get("scan_combine") == expected_combine
        assert np.asarray(streamed.axes["omega"]).tolist() == list(grid.axes["omega"])


def test_observer_only_stream_honours_cancellation_between_chunks():
    """An observer-only stream is cancellable at every chunk boundary."""
    from qphase.core.execution import QPhaseRuntimeError

    token = CancellationToken()

    class _CancellingObserver(FirstPassageObserver):
        def observe(self, y, t, step):
            if step >= 10:
                token.cancel()
            return super().observe(y, t, step)

    observer = _CancellingObserver(
        rule="state_norm",
        threshold=1e9,
        direction="above",
        check_interval_steps=2,
    )
    with pytest.raises(QPhaseRuntimeError, match="cancel"):
        _observer_only_bundle(observer=observer, cancellation=token)


def _observer_only_bundle(*, observer, cancellation):
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=0.4,
            dt=0.01,
            n_traj=4,
            seed=17,
            ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
            rng_group_size=4,
            trajectory_output=None,
            time_streaming="required",
        ),
        plugins={
            "backend": NumpyBackend(),
            "integrator": _CountingEuler(chunk_steps=5),
            "model": _OscillatorModel(),
            "observer": {"first_passage": observer},
        },
    )
    return engine.run(
        context=SimpleNamespace(
            parameter_grid=None,
            progress=None,
            cancellation=cancellation,
            metadata={},
        )
    )


def test_state_norm_guard_fires_inside_a_fixed_step_chunk():
    """A chunk of fixed steps must not skip the configured check steps."""
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)

    class _Overshoot:
        """Escapes in the middle of a chunk and returns before the chunk end."""

        name = "overshoot"
        n_modes = 1
        noise_dim = 1
        noise_basis = "real"
        params: dict[str, object] = {}

        def drift(self, y, t, params):
            del params
            # Up for the first 0.05 s (+2.0 after five steps), then down to 0
            # again: the escape happens inside the chunk, not at its end.
            rate = 40.0 if t < 0.05 else -40.0
            return np.full(y.shape, rate, dtype=y.dtype)

        def diffusion(self, y, t, params):
            del t, params
            return np.zeros(y.shape[:-1] + (1, 1), dtype=y.dtype)

    with pytest.raises(TrajectoryDivergenceError, match="escaped the configured"):
        _run(
            streaming="required",
            analysers={"moments": _moment_analyser(modes=[0])},
            graph=graph,
            model=_Overshoot(),
            integrator=_CountingEuler(chunk_steps=20),
            max_state_norm=5.0,
            state_check_interval_steps=3,
            t1=1.0,
            ic=[[0.0 + 0.0j]],
        )


class _FusedEuler(EulerMaruyama):
    """Euler-Maruyama exposed as a fused chunk kernel for norm-guard tests."""

    def __init__(self, chunk_steps: int):
        super().__init__()
        self.config = SimpleNamespace(chunk_steps=int(chunk_steps))
        self.call_steps: list[int] = []

    def supports_chunk_step(self, model, backend):
        del model, backend
        return True

    def step_chunk(
        self,
        y,
        t,
        dt,
        model,
        noise,
        backend,
        *,
        n_steps,
        save_offsets,
        record_modes,
    ):
        self.call_steps.append(int(n_steps))
        offsets = {int(offset): index for index, offset in enumerate(save_offsets)}
        saved = None
        if save_offsets:
            saved = backend.empty(
                (int(y.shape[0]), len(save_offsets), len(record_modes)),
                dtype=y.dtype,
            )
        state = y
        for step in range(1, int(n_steps) + 1):
            increment = super().step(
                state, t + (step - 1) * dt, dt, model, noise[step - 1], backend
            )
            state = state + increment
            if step in offsets:
                saved[:, offsets[step], :] = state[:, list(record_modes)]
        return SimpleNamespace(final_state=state, saved_states=saved)


def test_the_norm_guard_ends_a_fused_chunk_on_the_check_step():
    """C4: chunk_steps=128 with a check every 32 catches step 32, both paths.

    The model escapes to 12.8 by step 32 and returns to 0 by step 128, so a
    fused call that covers the whole chunk sees only a converged state at its
    end and misses the escape entirely. The next check step must therefore end
    the chunk exactly as observer cadence does.
    """

    class _Overshoot:
        name = "overshoot_chunk"
        n_modes = 1
        noise_dim = 1
        noise_basis = "real"
        params: dict[str, object] = {}

        def drift(self, y, t, params):
            del params
            rate = 40.0 if t < 0.32 else (-40.0 if t < 0.64 else 0.0)
            return np.full(y.shape, rate, dtype=y.dtype)

        def diffusion(self, y, t, params):
            del t, params
            return np.zeros(y.shape[:-1] + (1, 1), dtype=y.dtype)

    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)
    for fused in (True, False):
        integrator = (
            _FusedEuler(chunk_steps=128)
            if fused
            else _CountingEuler(chunk_steps=128)
        )
        with pytest.raises(TrajectoryDivergenceError, match="t=0.32"):
            _run(
                streaming="required",
                analysers={"moments": _moment_analyser(modes=[0])},
                graph=graph,
                model=_Overshoot(),
                integrator=integrator,
                max_state_norm=5.0,
                state_check_interval_steps=32,
                t1=1.28,
                dt=0.01,
                ic=[[0.0 + 0.0j]],
            )
        if fused:
            # The fused call never spans the configured check step.
            assert integrator.call_steps
            assert max(integrator.call_steps) <= 32
            assert integrator.call_steps[0] == 32

    # With the guard off no extra sync boundary is introduced: the fused
    # integrator still runs one 128-step chunk.
    unguarded = _FusedEuler(chunk_steps=128)
    _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[0])},
        graph=graph,
        model=_Overshoot(),
        integrator=unguarded,
        max_state_norm=None,
        state_check_interval_steps=32,
        t1=1.28,
        dt=0.01,
        ic=[[0.0 + 0.0j]],
    )
    assert unguarded.call_steps == [128]


def test_analyze_job_refuses_time_streaming_required():
    """A file-input analyze job has no chunk path: required is refused."""
    section = {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    graph = _moment_graph(section)

    def engine_with(policy):
        return Engine(
            config=EngineConfig(
                mode="analyze",
                t0=0.0,
                t1=0.1,
                dt=0.01,
                n_traj=2,
                seed=3,
                time_streaming=policy,
            ),
            plugins={
                "backend": NumpyBackend(),
                "analyser": {"moments": _moment_analyser(modes=[0])},
            },
            product_graph=graph,
        )

    context = SimpleNamespace(product_graph=graph, progress=None)
    with pytest.raises(SDEMemoryPlanningError, match="analyze job"):
        engine_with("required").run(SimpleNamespace(), context=context)
    # The materialized policies still reach the input validation of the job.
    for policy in ("off", "auto"):
        with pytest.raises(TypeError, match="DatasetResultProtocol"):
            engine_with(policy).run(SimpleNamespace(), context=context)


def test_modes_none_resolves_every_recorded_mode_from_the_input_schema():
    """B5: a schema-dependent declaration resolves to all recorded modes.

    ``moment_statistics`` with ``modes=None`` has no channel count in its
    configuration declaration; the final declaration resolved against the
    input schema fixes it to every recorded mode (two for this model), sizes
    the mode-pair accumulators from that and streams instead of refusing.
    """
    section = {"moments": {"plugin": "moment_statistics", "config": {"time_blocks": 2}}}
    graph = _moment_graph(section)
    analyser = registry.create_plugin_instance(
        "analyser", {"name": "moment_statistics", "time_blocks": 2}
    )
    assert analyser.config.modes is None
    bundle = _run(streaming="required", analysers={"moments": analyser}, graph=graph)
    plan = bundle.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert not plan.get("streaming_blockers")
    assert _payload(bundle, "moments", "occupation").shape == (2,)
    samples = int(bundle.products["moments"].handle("n_samples").materialize())
    assert samples == 41
    # The final declaration and implementation both resolved to two channels
    # and billed their per-trajectory state for the 2x2 mode-pair matrix.
    reference = _run(
        streaming="off",
        analysers={
            "moments": registry.create_plugin_instance(
                "analyser", {"name": "moment_statistics", "time_blocks": 2}
            )
        },
        graph=graph,
    )
    np.testing.assert_allclose(
        _payload(bundle, "moments", "occupation_product"),
        _payload(reference, "moments", "occupation_product"),
        rtol=1e-12,
        atol=1e-14,
    )


# ---------------------------------------------------------------------------
# C5: the chunk-local transform chain, wired end to end
# ---------------------------------------------------------------------------


class _DelayTransform:
    """A chunk-local transform double: passes samples through, delayed by ``L``.

    It is the smallest honest transform: it holds ``delay`` samples back, hands
    the rest to its successors as a new chunk carrying the *global* sample range
    of those samples, and drains the held samples at ``finalize``. Holding a
    sample needs an owned copy, because the incoming chunk is borrowed.
    """

    def __init__(self, *, delay: int = 0, channels: int = 2, out_modes=None):
        self.config = None
        self.delay = int(delay)
        self.channels = int(channels)
        self.out_modes = None if out_modes is None else tuple(out_modes)
        self.consume_calls = 0
        self.samples_in = 0
        self.samples_out = 0
        self.events: list[str] = []

    # -- planner / contract halves ---------------------------------------
    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=True,
            supports_time_streaming=True,
            time_streaming=TimeStreamingDeclaration(
                real_channels=self.channels,
                max_lookahead_samples=self.delay,
            ),
        )

    def time_consumer(self):
        return self

    def capabilities(self):
        from qphase_sde.contracts.streaming import TimeConsumerCapabilities

        return TimeConsumerCapabilities(
            kind="transform",
            max_lookahead_samples=self.delay,
            max_history_samples=self.delay,
            bounded_state=True,
        )

    def workspace(self, request):
        del request
        return AnalyserWorkspaceEstimate()

    def reducer(self):
        return None

    def input_requirements(self):
        return [ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)]

    def output_specs(self, *, label):
        del label
        return (
            ProductDeclaration(
                name="filtered",
                kind=DataKind.TIME_SERIES,
                quantity="sampled_observable",
                fields=["value", "valid_length"],
            ),
        )

    # -- consumer ---------------------------------------------------------
    def prepare(self, schema, plan, backend):
        del plan, backend
        return SimpleNamespace(
            pending=[],
            first=None,
            t0=0.0,
            dt=float(schema.dt),
            modes=tuple(schema.modes),
        )

    def consume(self, chunk, state, context):
        self.consume_calls += 1
        self.samples_in += chunk.n_new
        samples = owned_copy(chunk.samples, context.backend)
        if self.out_modes is not None:
            columns = [chunk.modes.index(mode) for mode in self.out_modes]
            samples = samples[:, :, columns]
        if state.first is None:
            state.first = int(chunk.sample_start)
            state.t0 = float(chunk.t0)
            state.dt = float(chunk.dt)
        state.modes = tuple(chunk.modes)
        if chunk.n_new:
            state.pending.append(samples)
        return self._emit(state, chunk, keep=self.delay, end=chunk.end)

    def finalize(self, state, end):
        self.events.append("finalize")
        return self._emit(state, None, keep=0, end=end)

    def _emit(self, state, template, *, keep: int, end):
        if not state.pending:
            return None
        total = int(sum(part.shape[1] for part in state.pending))
        emit = total - keep
        if emit <= 0:
            return None
        if len(state.pending) == 1:
            joined = state.pending[0]
        else:
            joined = np.concatenate(tuple(state.pending), axis=1)
        emitted = joined[:, :emit]
        rest = joined[:, emit:]
        state.pending = [rest] if rest.shape[1] else []
        start = int(state.first)
        state.first = start + emit
        t0 = state.t0
        state.t0 = t0 + emit * state.dt
        chunk = TimeChunk(
            samples=emitted,
            modes=self.out_modes if self.out_modes is not None else state.modes,
            sample_start=start,
            sample_stop=start + emit,
            t0=t0,
            dt=state.dt,
            valid_length=emit,
            end=end,
            sequence=0 if template is None else template.sequence,
            point_index=0 if template is None else template.point_index,
            trajectory_start=0 if template is None else template.trajectory_start,
            step_range=(0, 0) if template is None else template.step_range,
        )
        self.samples_out += emit
        return chunk

    def checkpoint(self, state):  # pragma: no cover - not exercised here
        return {}

    def restore(self, snapshot, plan, backend):  # pragma: no cover
        return None


def _transform_graph(downstream=("moments",), *, publish_transform=False):
    """Build a frozen graph ``trajectories -> filter -> (moment nodes)``."""
    transform = ProductNode(
        node_id="analyser.filter",
        producer="analyser:filter",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[
            ProductDeclaration(
                name="filtered",
                kind=DataKind.TIME_SERIES,
                quantity="sampled_observable",
                fields=["value", "valid_length"],
            )
        ],
        publish_outputs=["filtered"] if publish_transform else [],
    )
    nodes = [transform]
    edges = []
    for label in downstream:
        node_id = f"analyser.{label}"
        nodes.append(
            ProductNode(
                node_id=node_id,
                producer="analyser:moment_statistics",
                requirements=[
                    ProductRequirement(
                        name="filtered",
                        kind=DataKind.TIME_SERIES,
                        quantity="sampled_observable",
                        value_domain="real",
                        required_fields=["value", "valid_length"],
                    )
                ],
                outputs=[ProductDeclaration(name=label, kind=DataKind.STATISTICS)],
            )
        )
        edges.append(
            GraphEdge(
                producer="analyser.filter",
                product="filtered",
                consumer=node_id,
                requirement="filtered",
            )
        )
    return ProductGraph(
        nodes=nodes,
        edges=edges,
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.filter",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _moment_graph_two(specs):
    """Compile a graph of several moment_statistics instances by label."""
    discovery.discover_plugins()
    return compile_product_graph(plugin_config={"analyser": specs}, registry=registry)


def test_shared_transform_feeds_two_consumers_and_runs_once():
    """C5: one transform, two successors - the transform runs once per chunk."""
    graph = _transform_graph(downstream=("low", "high"))
    transform = _DelayTransform(delay=0, channels=2)
    streamed = _run(
        streaming="required",
        analysers={
            "filter": transform,
            "low": _moment_analyser(modes=[0], time_blocks=2),
            "high": _moment_analyser(modes=[1], time_blocks=2),
        },
        graph=graph,
        integrator=_CountingEuler(chunk_steps=7),
    )
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["time_plan"]["chunk_nodes"] == ["analyser.filter"]
    assert plan["time_plan"]["time_reduction_nodes"] == [
        "analyser.high",
        "analyser.low",
    ]
    # 40 steps in chunks of 7 plus the initial-state chunk at t0 = 0: the
    # transform sees each delivered chunk exactly once, however many
    # successors read its output (two successors would make it 14).
    delivered = int(plan["time_plan"]["time_chunk_count"])
    assert delivered == 6
    assert transform.consume_calls == delivered + 1
    assert transform.samples_in == transform.samples_out == 41
    assert set(streamed.products) == {"low", "high"}

    reference = _run(
        streaming="required",
        analysers={
            "low": _moment_analyser(modes=[0], time_blocks=2),
            "high": _moment_analyser(modes=[1], time_blocks=2),
        },
        graph=_moment_graph_two(
            {
                "low": {
                    "plugin": "moment_statistics",
                    "config": {"modes": [0], "time_blocks": 2, "min_block_samples": 2},
                },
                "high": {
                    "plugin": "moment_statistics",
                    "config": {"modes": [1], "time_blocks": 2, "min_block_samples": 2},
                },
            }
        ),
        integrator=_CountingEuler(chunk_steps=7),
    )
    for label in ("low", "high"):
        for name in ("occupation", "g2", "per_trajectory_occupation"):
            np.testing.assert_allclose(
                _payload(streamed, label, name),
                _payload(reference, label, name),
                rtol=1e-12,
                atol=1e-14,
                equal_nan=True,
            )


@pytest.mark.parametrize("delay", [1, 2, 5])
def test_the_transform_tail_is_drained_before_the_reduction_finalizes(delay):
    """C5: held-back samples reach the successor before it is finalized."""
    graph = _transform_graph()
    transform = _DelayTransform(delay=delay, channels=2)
    streamed = _run(
        streaming="required",
        analysers={
            "filter": transform,
            "moments": _moment_analyser(modes=[0, 1], time_blocks=2),
        },
        graph=graph,
        integrator=_CountingEuler(chunk_steps=6),
    )
    assert (
        streamed.metadata["execution_plan"]["time_streaming_resolved"]
        == "time_streamed"
    )
    # Every delivered sample went through the transform and came out again,
    # including the ones its lookahead held back until the stream ended.
    assert transform.samples_in == transform.samples_out == 41
    assert transform.events == ["finalize"]

    reference = _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[0, 1], time_blocks=2)},
        graph=_moment_graph(
            {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
        ),
        integrator=_CountingEuler(chunk_steps=6),
    )
    assert int(streamed.products["moments"].handle("n_samples").materialize()) == 41
    for name in ("occupation", "g2", "per_trajectory_occupation", "g2_sem"):
        np.testing.assert_allclose(
            _payload(streamed, "moments", name),
            _payload(reference, "moments", name),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )


def test_a_tail_that_never_arrives_is_refused_rather_than_dropped():
    """C5: a transform that withholds samples past the end fails loudly."""

    class _StuckTransform(_DelayTransform):
        def finalize(self, state, end):
            return None

    with pytest.raises(Exception, match="samples|length|n_samples"):
        _run(
            streaming="required",
            analysers={
                "filter": _StuckTransform(delay=3, channels=2),
                "moments": _moment_analyser(modes=[0, 1], time_blocks=2),
            },
            graph=_transform_graph(),
            integrator=_CountingEuler(chunk_steps=6),
        )


def test_a_single_batch_without_a_trajectory_reducer_still_publishes():
    """C5: the merged time product is published, not silently dropped."""
    real = _moment_analyser(modes=[0, 1], time_blocks=2)

    class _NoReducerAnalyser:
        """The same consumer, without the trajectory-batch reducer."""

        def __init__(self):
            self.config = real.config

        def execution_capabilities(self):
            return real.execution_capabilities()

        def time_consumer(self):
            return real.time_consumer()

        def workspace(self, request):
            return real.workspace(request)

        def reducer(self):
            return None

        def input_requirements(self):
            return real.input_requirements()

        def output_specs(self, *, label):
            return real.output_specs(label=label)

    streamed = _run(
        streaming="required",
        analysers={
            "filter": _DelayTransform(delay=1, channels=2),
            "moments": _NoReducerAnalyser(),
        },
        graph=_transform_graph(),
        integrator=_CountingEuler(chunk_steps=8),
        trajectory_batching="off",
    )
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["trajectory_batch_count"] == 1
    assert "moments" in streamed.products
    assert int(streamed.products["moments"].handle("n_samples").materialize()) == 41
    reference = _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[0, 1], time_blocks=2)},
        graph=_moment_graph(
            {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
        ),
        integrator=_CountingEuler(chunk_steps=8),
    )
    np.testing.assert_allclose(
        _payload(streamed, "moments", "occupation"),
        _payload(reference, "moments", "occupation"),
        rtol=1e-12,
        atol=1e-14,
    )


def test_publishing_a_chunk_product_without_a_writer_is_refused():
    """C5: a published chunk-local product needs an incremental writer."""
    graph = _transform_graph(publish_transform=True)
    with pytest.raises(SDEMemoryPlanningError, match="storage provider|incremental"):
        _run(
            streaming="required",
            analysers={
                "filter": _DelayTransform(delay=0, channels=2),
                "moments": _moment_analyser(modes=[0], time_blocks=2),
            },
            graph=graph,
        )
    # auto falls back to the materialized reference path instead of dropping it.
    plan = build_execution_plan(
        config=EngineConfig(
            t0=0.0,
            t1=0.4,
            dt=0.01,
            n_traj=4,
            seed=17,
            rng_group_size=4,
            trajectory_output=None,
            time_streaming="auto",
        ),
        grid=None,
        model=_OscillatorModel(),
        backend=NumpyBackend(),
        integrator=EulerMaruyama(),
        analysers={
            "filter": _DelayTransform(delay=0, channels=2),
            "moments": _moment_analyser(modes=[0], time_blocks=2),
        },
        resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=1024),
        product_graph=graph,
        job="chunk-product",
    )
    assert plan.time_plan is not None
    assert plan.time_plan.strategy == "materialized"
    assert plan.time_streaming_resolved == "materialized"
    assert any(
        blocker.code == "missing_incremental_writer"
        for blocker in plan.time_plan.blockers
    )


def test_streamed_trajectory_publication_without_a_writer_is_refused():
    """C5: streaming plus a published trajectory record is refused up front."""
    graph = _moment_graph(
        {"moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}}
    )
    with pytest.raises(SDEMemoryPlanningError, match="storage provider|incremental"):
        _run(
            streaming="required",
            analysers={"moments": _moment_analyser(modes=[0])},
            graph=graph,
            trajectory_output={"stride": 1},
        )
    fallback = _run(
        streaming="auto",
        analysers={"moments": _moment_analyser(modes=[0])},
        graph=graph,
        trajectory_output={"stride": 1},
    )
    plan = fallback.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "materialized"
    assert any(
        "incremental" in text or "storage provider" in text
        for text in plan["streaming_blockers"]
    )
    assert "trajectories" in fallback.products


def test_angles_are_absolute_across_a_two_point_tile():
    """B1: 5 points x 13 trajectories, tile 2, batch 8, logical group 4.

    Every consumer sees its absolute scan point (never the tile-local row) and
    the global trajectory id its batch starts at (never a fused row offset);
    the short batch tail (5 trajectories = one full group plus one) keeps its
    own identity across tiles.
    """
    discovery.discover_plugins()
    seen: list[tuple[int, int, int, int, int]] = []
    real = _moment_analyser(modes=[0, 1], time_blocks=2)

    class _RecordingConsumer:
        def __init__(self):
            self._inner = real.time_consumer()

        def capabilities(self):
            return self._inner.capabilities()

        def prepare(self, schema, plan, backend):
            state = self._inner.prepare(schema, plan, backend)
            return {"inner": state, "point": schema.point_index}

        def consume(self, chunk, state, context):
            assert state["point"] == chunk.point_index
            seen.append(
                (
                    state["point"],
                    chunk.point_index,
                    chunk.trajectory_start,
                    chunk.n_traj,
                    chunk.n_new,
                )
            )
            return self._inner.consume(chunk, state["inner"], context)

        def finalize(self, state, end):
            return self._inner.finalize(state["inner"], end)

        def checkpoint(self, state):
            return self._inner.checkpoint(state["inner"])

        def restore(self, snapshot, plan, backend):
            return self._inner.restore(snapshot, plan, backend)

    class _RecordingAnalyser:
        def __init__(self):
            self.config = real.config

        def execution_capabilities(self):
            return real.execution_capabilities()

        def time_consumer(self):
            return _RecordingConsumer()

        def workspace(self, request):
            return real.workspace(request)

        def reducer(self):
            return real.reducer()

        def input_requirements(self):
            return real.input_requirements()

        def output_specs(self, *, label):
            return real.output_specs(label=label)

    section = {
        "moments": {
            "plugin": "moment_statistics",
            "config": {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2},
        }
    }
    graph = _moment_graph(section)
    grid = ScanSpec.model_validate(
        {
            "axes": {
                "omega": {
                    "target": "model.stream_osc.omega",
                    "values": [0.5, 1.0, 1.5, 2.0, 2.5],
                }
            }
        }
    ).compile()
    # A 3 MiB host budget leaves room for exactly two scan points per tile, so
    # the five points are advanced as three tiles of 2 + 2 + 1.
    streamed = _run(
        streaming="required",
        analysers={"moments": _RecordingAnalyser()},
        graph=graph,
        grid=grid,
        n_traj=13,
        rng_group_size=4,
        trajectory_batching="required",
        trajectory_batch_size=8,
        integrator=_CountingEuler(chunk_steps=800),
        t1=8.0,
        resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=3),
    )
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["scan_tile_size"] == 2
    assert plan["tile_count"] == 3
    assert plan["trajectory_batch_count"] == 2

    # Absolute points 0..4 across the three tiles (2 + 2 + 1 points).
    assert sorted({entry[0] for entry in seen}) == [0, 1, 2, 3, 4]
    # Global batch starts 0 and 8, never a tile-local row offset; the second
    # batch is a short tail of 5 trajectories (one group plus one).
    assert sorted({entry[2] for entry in seen}) == [0, 8]
    delivered: dict[tuple[int, int], int] = {}
    for point, chunk_point, start, n_traj, n_new in seen:
        assert point == chunk_point
        assert n_traj == (8 if start == 0 else 5)
        delivered[(point, start)] = delivered.get((point, start), 0) + n_new
    samples = 801
    assert delivered == {
        **{(point, 0): samples for point in range(5)},
        **{(point, 8): samples for point in range(5)},
    }
    # Every point of every tile publishes a complete per-point statistic.
    occupation = _payload(streamed, "moments", "occupation")
    assert occupation.shape == (5, 2)
    assert np.isfinite(occupation).all()
    per_trajectory = _payload(streamed, "moments", "per_trajectory_occupation")
    assert per_trajectory.shape == (5, 13, 2)
    assert np.isfinite(per_trajectory).all()
    n_samples = np.asarray(
        streamed.products["moments"].handle("n_samples").materialize()
    )
    assert set(n_samples.reshape(-1).tolist()) == {samples}


def test_auto_falls_back_to_the_materialized_path_with_both_sampling_grids():
    """§2.2: auto falls back inside the budget and serves both sample rates.

    A job that publishes the trajectory record cannot stream (no incremental
    writer), so ``auto`` must fall back to the complete materialized reference
    path within the configured budget - and that path must still satisfy the
    independent analysis and output sampling grids of §2.1.
    """
    dt = 0.01
    steps = 30
    analysis_stride = 2
    output_stride = 3
    bundle = _run(
        streaming="auto",
        analysis_stride=analysis_stride,
        trajectory_output={"stride": output_stride},
        model=_deterministic_model(),
        integrator=_CountingEuler(chunk_steps=7),
        t1=steps * dt,
        dt=dt,
        n_traj=2,
        ic=[[0.0 + 0.0j, 0.0 + 0.0j]],
        resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=64),
    )
    plan = bundle.metadata["execution_plan"]
    assert plan["time_streaming_requested"] == "auto"
    assert plan["time_streaming_resolved"] == "materialized"
    # Every reason is on record instead of a silent fallback: this job has no
    # time-phase consumer at all, and it publishes the trajectory record, which
    # needs an incremental writer this build does not have.
    blockers = plan["streaming_blockers"]
    assert any("no analyser" in text for text in blockers)
    writer = [text for text in blockers if "trajectories" in text]
    assert len(writer) == 1
    assert "incremental" in writer[0] or "storage provider" in writer[0]

    # The published grid (stride 3) and the analysis grid (stride 2) are both
    # served from the same record, each with its own sample count and dt.
    alpha = _alpha(bundle)
    output_samples = steps // output_stride + 1
    assert alpha.shape[2] == output_samples
    np.testing.assert_allclose(
        alpha[0, 0, :, 0],
        np.arange(output_samples) * output_stride * dt,
        rtol=1e-12,
        atol=1e-14,
    )
    product = bundle.products["trajectories"]
    assert product.axis("time").step == pytest.approx(dt * output_stride)
    assert plan["saved_samples"] == steps // analysis_stride + 1
    assert plan["trajectory_samples"] == output_samples
    assert plan["analysis_stride"] == analysis_stride
    assert plan["trajectory_stride"] == output_stride
    # The fallback stayed inside the configured budget it was planned against.
    budget = plan["budget"]
    assert budget["host_peak_bytes"] <= budget["host_budget_bytes"]


class _HistoryProbeTransform(_DelayTransform):
    """Identity transform that declares history and records its windows."""

    def __init__(self, *, history_len=3, channels=2):
        super().__init__(delay=0, channels=channels)
        self.history_len = int(history_len)
        self.calls: list[tuple[int, int, int, int, object, object]] = []
        self.seen: list[np.ndarray] = []

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=True,
            supports_time_streaming=True,
            time_streaming=TimeStreamingDeclaration(
                real_channels=self.channels,
                max_lookahead_samples=self.history_len,
                output_modes=tuple(range(self.channels)),
            ),
        )

    def capabilities(self):
        from qphase_sde.contracts.streaming import TimeConsumerCapabilities

        return TimeConsumerCapabilities(
            kind="transform",
            max_lookahead_samples=self.history_len,
            max_history_samples=self.history_len,
            bounded_state=True,
            retains_history=True,
            real_channels=self.channels,
            output_modes=tuple(range(self.channels)),
        )

    def consume(self, chunk, state, context):
        history = chunk.history
        if history is None:
            history_start = history_stop = -1
            history_values = None
        else:
            history_start = int(history.sample_start)
            history_stop = int(history.sample_stop)
            history_values = np.array(history.samples, copy=True)
            assert history.modes == chunk.modes
        current = np.array(chunk.samples, copy=True)
        self.calls.append(
            (
                int(chunk.sample_start),
                int(chunk.sample_stop),
                history_start,
                history_stop,
                history_values,
                current,
            )
        )
        self.seen.append(current)
        return super().consume(chunk, state, context)


def test_a_retaining_consumer_receives_bounded_owned_history():
    """B2: only the declared tail (L history + last state) is copied and billed."""
    history_len = 3
    discovery.discover_plugins()
    graph = _transform_graph()
    transform = _HistoryProbeTransform(history_len=history_len, channels=2)
    streamed = _run(
        streaming="required",
        analysers={
            "filter": transform,
            "moments": _moment_analyser(modes=[0, 1], time_blocks=2),
        },
        graph=graph,
        integrator=_CountingEuler(chunk_steps=5),
    )
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    # Every chunk but the first arrives with a contiguous owned history window
    # holding exactly the preceding tail: values, range and length match.
    assert len(transform.calls) == 9  # initial state + 8 chunks of 5 steps
    delivered = np.zeros((transform.calls[0][5].shape[0], 0, 2), dtype=complex)
    capacity = history_len + 1
    seen_lengths: list[int] = []
    for start, _stop, h_start, h_stop, h_values, current in transform.calls:
        if delivered.shape[1] == 0:
            assert h_values is None
        else:
            expected_n = min(capacity, delivered.shape[1])
            assert h_stop == start
            assert h_start == start - expected_n
            seen_lengths.append(expected_n)
            np.testing.assert_array_equal(
                h_values, delivered[:, -expected_n:, :]
            )
        delivered = np.concatenate([delivered, current], axis=1)
    assert seen_lengths and max(seen_lengths) == capacity
    # Chunks carry 5 samples while the owned history holds only L + 1 = 4:
    # the runtime copies the declared tail, never the whole input block.
    assert max(stop - start for start, stop, *_ in transform.calls) == 5
    assert capacity == history_len + 1 == 4

    # The plan bills exactly B * (L + 1) * D bytes per point of owned history,
    # the same size as the runtime buffer, not the whole input block.
    n_traj = 4
    budget = plan["budget"]
    entries = {
        entry["item"]: entry
        for stage in budget["stages"]
        for entry in stage["entries"]
    }
    tail = entries["input_history.tail_protection"]
    lookahead = entries["input_history.lookahead_history"]
    channel_bytes = 16
    assert tail["host_bytes"] + tail["device_bytes"] == (
        n_traj * 1 * 2 * channel_bytes
    )
    assert lookahead["host_bytes"] + lookahead["device_bytes"] == (
        n_traj * history_len * 2 * channel_bytes
    )
    assert (
        tail["host_bytes"]
        + tail["device_bytes"]
        + lookahead["host_bytes"]
        + lookahead["device_bytes"]
        == n_traj * capacity * 2 * channel_bytes
    )


class _RealChannelsLagTransform(_DelayTransform):
    """Test-only transform: 3 complex modes -> 12 real channels, lag-1 anchors.

    Every anchor ``j`` is a function of the pair ``(x_j, x_{j+1})`` of complex
    mode amplitudes (four real channels per mode), so ``S`` input samples yield
    ``S - 1`` valid anchors. It changes channel count (3 -> 12), dtype
    (complex -> real float64) and effective sample count (41 -> 40), and
    declares its output channel labels and units so the planner can propagate
    them to both successors.
    """

    def __init__(self, channels_in=3):
        super().__init__(delay=0, channels=channels_in)
        self.channels_in = int(channels_in)
        self.channels = 4 * self.channels_in
        self.output_modes = tuple(range(self.channels))
        names: list[str] = []
        for mode in range(self.channels_in):
            names.extend(
                (
                    f"n2_{mode}",
                    f"n2_next_{mode}",
                    f"re_pair_{mode}",
                    f"im_pair_{mode}",
                )
            )
        self.channel_names = tuple(names)
        self.units = tuple("dimensionless" for _ in range(self.channels))
        self.calls_in = 0
        self.calls_out = 0

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=True,
            supports_time_streaming=True,
            time_streaming=TimeStreamingDeclaration(
                real_channels=self.channels,
                max_lookahead_samples=1,
                anchor_lag_samples=1,
                output_dtype="float64",
                output_modes=self.output_modes,
                channel_names=self.channel_names,
                units=self.units,
            ),
        )

    def capabilities(self):
        from qphase_sde.contracts.streaming import TimeConsumerCapabilities

        return TimeConsumerCapabilities(
            kind="transform",
            bounded_state=True,
            max_lookahead_samples=1,
            max_history_samples=1,
            real_channels=self.channels,
            anchor_lag_samples=1,
            output_dtype="float64",
            output_modes=self.output_modes,
            channel_names=self.channel_names,
            units=self.units,
        )

    def prepare(self, schema, plan, backend):
        del plan, backend
        return SimpleNamespace(
            pending=None,
            anchor_stop=0,
            input_modes=tuple(schema.modes),
        )

    def consume(self, chunk, state, context):
        del context
        self.consume_calls += 1
        self.calls_in += chunk.n_new
        samples = np.asarray(chunk.samples)
        if chunk.n_new <= 0:
            return None
        if state.pending is not None:
            sequence = np.concatenate([state.pending, samples], axis=1)
            sequence_start = int(chunk.sample_start) - state.pending.shape[1]
        else:
            sequence = samples
            sequence_start = int(chunk.sample_start)
        state.pending = np.array(samples[:, -1:, :], copy=True)
        n_anchors = int(sequence.shape[1]) - 1
        if n_anchors <= 0:
            return None
        first = sequence[:, :-1, :]
        second = sequence[:, 1:, :]
        columns = []
        for mode in range(sequence.shape[2]):
            a = first[:, :, mode]
            b = second[:, :, mode]
            columns.extend(
                (
                    np.abs(a) ** 2,
                    np.abs(b) ** 2,
                    np.real(a * np.conj(b)),
                    np.imag(a * np.conj(b)),
                )
            )
        values = np.stack(columns, axis=-1).astype(np.float64)
        start = int(sequence_start)
        stop = start + n_anchors
        state.anchor_stop = stop
        self.calls_out += n_anchors
        return TimeChunk(
            samples=values,
            modes=self.output_modes,
            sample_start=start,
            sample_stop=stop,
            t0=float(chunk.t0) - (int(chunk.sample_start) - start) * float(chunk.dt),
            dt=float(chunk.dt),
            valid_length=n_anchors,
            end=chunk.end,
            sequence=chunk.sequence,
            point_index=chunk.point_index,
            trajectory_start=chunk.trajectory_start,
            step_range=chunk.step_range,
            channel_names=self.channel_names,
            units=self.units,
        )

    def finalize(self, state, end):
        del state, end
        return None


def test_a_transform_may_change_channels_dtype_and_effective_samples():
    """B5: channels, dtype and sample count propagate through a transform.

    Raw trajectory record: 41 samples; direct statistics see 41 samples. The
    shared lag-1 transform maps the 3 complex modes to 12 real channels and
    emits 40 anchors; both downstream statistics consume 12 channels and 40
    anchors, and the shared transform runs once per delivered chunk.
    """
    discovery.discover_plugins()
    graph = _transform_graph(downstream=("low", "high"))
    transform = _RealChannelsLagTransform(channels_in=3)

    def wildcard_moment():
        # No ``modes`` key at all: the analyser resolves its channels from the
        # input schema (all 12 channels the transform emits).
        return registry.create_plugin_instance(
            "analyser",
            {
                "name": "moment_statistics",
                "time_blocks": 2,
                "min_block_samples": 2,
            },
        )

    streamed = _run(
        streaming="required",
        analysers={
            "filter": transform,
            "low": wildcard_moment(),
            "high": wildcard_moment(),
        },
        graph=graph,
        model=_three_mode_growth_model(),
        integrator=_CountingEuler(chunk_steps=7),
        t1=0.4,
        dt=0.01,
        n_traj=2,
        ic=[[0.5 + 0.2j, 1.0 - 0.3j, -0.7 + 0.4j]],
    )
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    node_plans = {node["analyser"]: node for node in plan["node_plans"]}
    filter_plan = node_plans["filter"]
    assert filter_plan["phase"] == "chunk"
    assert filter_plan["input_channels"] == 3
    assert filter_plan["output_channels"] == 12
    assert filter_plan["planned_samples"] == 41
    assert filter_plan["output_samples"] == 40
    assert filter_plan["output_dtype"] == "float64"
    assert tuple(filter_plan["channel_names"]) == transform.channel_names
    assert tuple(filter_plan["units"]) == transform.units
    for label in ("low", "high"):
        node = node_plans[label]
        assert node["phase"] == "time_reduction"
        assert node["input_channels"] == 12
        assert node["real_channels"] == 12
        assert node["planned_samples"] == 40
        assert node["input_dtype"] == "float64"
        # The per-point product the plan reports for this consumer is billed at
        # the twelve transformed channels it reads, not at the three recorded
        # modes behind the transform.
        n_traj, n_modes, blocks = 2, 12, 2
        assert node["final_product_bytes"] == (
            n_traj * (n_modes + n_modes * n_modes) * 8
            + blocks * (2 * n_modes + 2 * n_modes * n_modes + 5) * 8
            + (n_modes + 5 + 4 * n_modes + 5 * n_modes * n_modes + 3) * 8
            + 2
        )

    # One shared transform call per delivered chunk, not one per successor.
    delivered_chunks = int(plan["time_plan"]["time_chunk_count"]) + 1
    assert transform.consume_calls == delivered_chunks == 7
    assert transform.calls_in == 41
    assert transform.calls_out == 40

    statistics = {}
    for label in ("low", "high"):
        assert int(streamed.products[label].handle("n_samples").materialize()) == 40
        occupation = _payload(streamed, label, "occupation")
        assert occupation.shape == (12,)
        assert np.isfinite(occupation).all()
        statistics[label] = occupation
    np.testing.assert_allclose(statistics["low"], statistics["high"], rtol=0, atol=0)

    # Direct statistics on the untouched 41-sample record still see 41 samples.
    direct = _run(
        streaming="required",
        analysers={
            "low": _moment_analyser(modes=[0, 1, 2], time_blocks=2),
            "high": _moment_analyser(modes=[0, 1, 2], time_blocks=2),
        },
        graph=_moment_graph_two(
            {
                label: {
                    "plugin": "moment_statistics",
                    "config": {
                        "modes": [0, 1, 2],
                        "time_blocks": 2,
                        "min_block_samples": 2,
                    },
                }
                for label in ("low", "high")
            }
        ),
        model=_three_mode_growth_model(),
        integrator=_CountingEuler(chunk_steps=7),
        t1=0.4,
        dt=0.01,
 
        n_traj=2,
        ic=[[0.5 + 0.2j, 1.0 - 0.3j, -0.7 + 0.4j]],
    )
    assert int(direct.products["low"].handle("n_samples").materialize()) == 41
    assert _payload(direct, "low", "occupation").shape == (3,)


def test_streamed_initial_state_is_selected_by_physical_mode():
    """A3: a recorded-mode subset maps the physical state, streaming included."""
    discovery.discover_plugins()
    section = {
        "moments": {
            "plugin": "moment_statistics",
            "config": {"modes": [2], "time_blocks": 2, "min_block_samples": 2},
        }
    }
    graph = _moment_graph(section)
    dt = 0.01
    steps = 40
    ic = [[0.0 + 0.0j, 0.0 + 0.0j, 5.0 + 0.0j]]
    bundle = _run(
        streaming="required",
        analysers={"moments": _moment_analyser(modes=[2], time_blocks=2)},
        graph=graph,
        model=_three_mode_growth_model(),
        integrator=_CountingEuler(chunk_steps=7),
        record_modes=[2],
        t0=0.0,
        t1=steps * dt,
        dt=dt,
        n_traj=2,
        ic=ic,
        rng_group_size=2,
    )
    assert (
        bundle.metadata["execution_plan"]["time_streaming_resolved"]
        == "time_streamed"
    )
    occupation = _payload(bundle, "moments", "occupation")
    assert occupation.shape == (1,)
    samples = np.arange(steps + 1) * dt
    expected = float(np.mean((5.0 + samples) ** 2))
    np.testing.assert_allclose(occupation[0], expected, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# M3d: the runtime sees the planned sample spacing and owns sample integrity
# ---------------------------------------------------------------------------


class _SchemaRecorder(_DelayTransform):
    """A transform that records every input schema it is resolved against."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.resolutions = []
        self.prepared = []

    def resolve_time_streaming(self, schema):
        self.resolutions.append(schema)
        return self.execution_capabilities().time_streaming

    def prepare(self, schema, plan, backend):
        self.prepared.append(schema)
        return super().prepare(schema, plan, backend)


def test_the_runtime_resolves_consumers_against_the_planned_sample_dt():
    """M3d: planning and execution hand a consumer the same sample spacing.

    ``TimeStreamingInputSchema.dt`` was a placeholder zero at run time while
    the planner resolved it with the real analysis spacing. A declaration that
    reads the time axis — physical time, frequency or an integration limit —
    has to see one input description in both phases.
    """
    dt = 0.01
    stride = 2
    sample_dt = dt * stride
    discovery.discover_plugins()
    graph = _transform_graph(downstream=("moments",))
    transform = _SchemaRecorder(delay=0, channels=2)
    bundle = _run(
        streaming="required",
        analysers={
            "filter": transform,
            "moments": _moment_analyser(modes=[0], time_blocks=2),
        },
        graph=graph,
        integrator=_CountingEuler(chunk_steps=7),
        analysis_stride=stride,
        t1=0.4,
        dt=dt,
        n_traj=2,
        ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
    )
    assert (
        bundle.metadata["execution_plan"]["time_streaming_resolved"]
        == "time_streamed"
    )
    assert bundle.metadata["sample_dt"] == sample_dt
    # The planner resolved the declaration node by node and the runtime
    # resolved it again when it compiled the consumer: every resolution carries
    # the real spacing, none carries the old zero placeholder.
    assert len(transform.resolutions) >= 2
    assert {float(item.dt) for item in transform.resolutions} == {sample_dt}
    # The state of every point is prepared against the same spacing.
    assert transform.prepared
    assert {float(item.dt) for item in transform.prepared} == {sample_dt}


class _ChunkRecorder:
    """A time consumer that trusts what the scheduler hands it.

    It keeps no length check of its own on purpose: the tests below prove the
    *scheduler* catches a gap, a repeat and a truncated record, not a consumer
    that happens to validate its own input.
    """

    def __init__(self, declaration, *, kind="time_reduction"):
        self.declaration = declaration
        self.kind = kind

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_time_streaming=True, time_streaming=self.declaration
        )

    def time_consumer(self):
        return self

    def capabilities(self):
        return TimeConsumerCapabilities(
            kind=self.kind,
            bounded_state=True,
            supports_early_termination=self.declaration.supports_early_termination,
            state_bytes_per_trajectory=self.declaration.state_bytes_per_trajectory,
            state_bytes_per_point=self.declaration.state_bytes_per_point,
            host_state_bytes_per_trajectory=(
                self.declaration.host_state_bytes_per_trajectory
            ),
            host_state_bytes_per_point=self.declaration.host_state_bytes_per_point,
        )

    def prepare(self, schema, plan, backend):
        del plan, backend
        return SimpleNamespace(
            ranges=[], dt=float(schema.dt), modes=tuple(schema.modes)
        )

    def consume(self, chunk, state, context):
        del context
        state.ranges.append((int(chunk.sample_start), int(chunk.sample_stop)))

    def finalize(self, state, end):
        del end
        return {"chunks": tuple(state.ranges)}

    def checkpoint(self, state):  # pragma: no cover - not exercised here
        return {}

    def restore(self, snapshot, plan, backend):  # pragma: no cover
        return None


def _recorded_schedule(*, planned_samples, supports_early_termination=False):
    from qphase_sde.runtime.streaming import (
        CompiledTimeConsumer,
        TimeConsumerSchedule,
    )

    declaration = TimeStreamingDeclaration(
        real_channels=2,
        supports_early_termination=supports_early_termination,
    )
    consumer = _ChunkRecorder(declaration)
    compiled = CompiledTimeConsumer(
        node_id="analyser.recorder",
        label="recorder",
        output_name="recorder",
        consumer=consumer,
        declaration=declaration,
        capabilities=consumer.capabilities(),
        columns=(0, 1),
        modes=(0, 1),
        recorded_channels=2,
        input_modes=(0, 1),
        input_dtype="complex128",
        planned_samples=int(planned_samples),
        input_samples=int(planned_samples),
    )
    schedule = TimeConsumerSchedule(
        (compiled,),
        plan=None,
        backend=NumpyBackend(),
        point_indices=(0, 1),
        n_traj_per_point=2,
        dt=0.02,
        t0=0.0,
        planned_samples=int(planned_samples),
        dtype="complex128",
    )
    return schedule, consumer, compiled


def _delivered_chunk(start, stop, *, point=0):
    return TimeChunk(
        samples=np.zeros((2, int(stop) - int(start), 2), dtype=complex),
        modes=(0, 1),
        sample_start=int(start),
        sample_stop=int(stop),
        t0=int(start) * 0.02,
        dt=0.02,
        valid_length=int(stop) - int(start),
        end=TimeChunkEnd(final=False, valid_samples=int(stop)),
        sequence=0,
        point_index=int(point),
        trajectory_start=0,
        step_range=(0, int(stop)),
    )


def _stream_end(valid_samples, *, stopped_early=False):
    return TimeChunkEnd(
        final=True,
        stopped_early=bool(stopped_early),
        steps_completed=int(valid_samples),
        total_steps=4,
        valid_samples=int(valid_samples),
    )


def test_the_scheduler_refuses_a_missing_middle_chunk():
    """M3d: a gap in one node's stream is caught where it happens."""
    schedule, _, _ = _recorded_schedule(planned_samples=4)
    schedule.consume(_delivered_chunk(0, 2))
    with pytest.raises(
        StreamedPlanUnavailableError, match="misses samples"
    ) as error:
        schedule.consume(_delivered_chunk(3, 4))
    message = str(error.value)
    assert "'recorder'" in message and "scan point 0" in message
    assert "sample 2" in message and "[3, 4)" in message


def test_the_scheduler_refuses_a_repeated_chunk():
    """M3d: re-delivering a range would double-count that block."""
    schedule, _, _ = _recorded_schedule(planned_samples=4)
    schedule.consume(_delivered_chunk(0, 2))
    with pytest.raises(
        StreamedPlanUnavailableError, match="re-delivers samples already delivered"
    ) as error:
        schedule.consume(_delivered_chunk(0, 2))
    assert "'recorder'" in str(error.value) and "scan point 0" in str(error.value)


def test_the_scheduler_refuses_a_normal_end_that_stops_one_anchor_short():
    """M3d: a normal end must deliver every sample the plan propagates."""
    schedule, _, _ = _recorded_schedule(planned_samples=4)
    schedule.consume(_delivered_chunk(0, 3))
    with pytest.raises(StreamedPlanUnavailableError, match="ended normally") as error:
        schedule.finalize(_stream_end(3))
    message = str(error.value)
    assert "'recorder'" in message and "scan point 0" in message
    assert "received 3 of the 4 samples" in message


def test_the_scheduler_tracks_every_point_of_a_contiguous_stream():
    """M3d: two points of one tile are tracked independently."""
    schedule, _, _ = _recorded_schedule(planned_samples=4)
    schedule.consume(_delivered_chunk(0, 2, point=0))
    schedule.consume(_delivered_chunk(0, 2, point=1))
    schedule.consume(_delivered_chunk(2, 4, point=0))
    schedule.consume(_delivered_chunk(2, 4, point=1))
    products = schedule.finalize(_stream_end(4))
    assert len(products["recorder"]) == 2
    for point in products["recorder"]:
        assert point["chunks"] == ((0, 2), (2, 4))


def test_the_scheduler_accepts_an_early_stop_as_a_real_prefix():
    """M3d: an early stop is a shorter prefix, not a broken stream."""
    schedule, _, _ = _recorded_schedule(
        planned_samples=4, supports_early_termination=True
    )
    schedule.consume(_delivered_chunk(0, 2))
    products = schedule.finalize(_stream_end(2, stopped_early=True))
    assert products["recorder"][0]["chunks"] == ((0, 2),)

