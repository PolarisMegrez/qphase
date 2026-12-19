"""M3b: the fused GPU streaming path, borrowed-view safety and transfer evidence.

The streamed runtime runs the *same* contract and the same main loop on the CPU
and on the device: the only difference is which backend owns the arrays and
whether the integrator fuses a chunk into one kernel call. These tests fix three
facts on a real CUDA device:

* the fused chunk kernel is actually used by the streamed loop and produces the
  same statistics as the materialized path of the same backend,
* the saved states of a chunk are a borrowed view of one reused kernel buffer —
  a consumer that keeps them sees stale/overwritten data (the test detects a
  wrong history reference), while the runtime hands an owned copy to any
  consumer that declares it keeps samples,
* host transfers do not grow with the number of chunks: the accumulators stay on
  the device and only the finalize boundary copies small products to the host.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase.core.registry import discovery, registry
from qphase_sde.contracts.analyser import AnalyserExecutionCapabilities
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeConsumerCapabilities,
    owned_copy,
)
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.graph import compile_product_graph
from qphase_sde.integrator.cayley_maruyama import CayleyMaruyama, CayleyMaruyamaConfig

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

MOMENT_CONFIG = {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2}


def _kerr_model():
    from models.kerr_2mode import Kerr2ModeModel

    return Kerr2ModeModel(
        omega_a=0.0,
        omega_b=-0.01,
        chi=0.01,
        gamma_a=0.5,
        gamma_b=1.8728,
        g=0.5,
    )


class _CountingCayley(CayleyMaruyama):
    """Cayley-Maruyama that records which call boundary it ran at."""

    def __init__(self, chunk_steps: int):
        super().__init__(CayleyMaruyamaConfig(chunk_steps=int(chunk_steps)))
        self.chunk_calls = 0
        self.single_calls = 0

    def step_chunk(self, *args, **kwargs):
        self.chunk_calls += 1
        return super().step_chunk(*args, **kwargs)

    def step(self, *args, **kwargs):
        self.single_calls += 1
        return super().step(*args, **kwargs)


def _moment_analyser(modes=None, **overrides):
    discovery.discover_plugins()
    config = dict(MOMENT_CONFIG)
    config.update(overrides)
    if modes is not None:
        config["modes"] = list(modes)
    return registry.create_plugin_instance(
        "analyser", {"name": "moment_statistics", **config}
    )


def _graph():
    discovery.discover_plugins()
    return compile_product_graph(
        plugin_config={
            "analyser": {
                "moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}
            }
        },
        registry=registry,
    )


def _run(*, streaming, integrator, analyser=None, steps=8, chunk_dt=0.01):
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=steps * chunk_dt,
            dt=chunk_dt,
            n_traj=16,
            seed=91,
            ic=[["1.0+0.0j", "0.2+0.0j"]],
            rng_group_size=16,
            trajectory_output=None,
            time_streaming=streaming,
        ),
        plugins={
            "backend": CuPyBackend(),
            "model": _kerr_model(),
            "integrator": integrator,
            "analyser": {"moments": analyser or _moment_analyser()},
        },
        product_graph=_graph(),
    )
    context = SimpleNamespace(
        parameter_grid=None,
        product_graph=None,
        progress=None,
        cancellation=None,
        metadata={},
        resources=None,
    )
    return engine.run(context=context)


def _payload(bundle, name):
    return np.asarray(bundle.products["moments"].handle(name).materialize())


# ---------------------------------------------------------------------------
# the fused chunk path is the one the streamed loop runs
# ---------------------------------------------------------------------------


@requires_cuda
def test_cupy_fused_chunk_streaming_matches_the_materialized_path():
    """The GPU streamed loop uses ``step_chunk`` and keeps the statistics."""
    streamed_integrator = _CountingCayley(chunk_steps=4)
    streamed = _run(streaming="required", integrator=streamed_integrator)
    plan = streamed.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["time_plan"]["chunk_nodes"] == []
    assert plan["time_plan"]["time_chunk_steps"] == 4
    assert plan["time_plan"]["time_chunk_count"] == 2
    # One fused kernel call per chunk, and not a single single-step call: the
    # streamed loop drives the same advancer as the materialized reference.
    assert streamed_integrator.chunk_calls == 2
    assert streamed_integrator.single_calls == 0

    reference_integrator = _CountingCayley(chunk_steps=4)
    reference = _run(streaming="off", integrator=reference_integrator)
    assert reference_integrator.chunk_calls == 2
    for name in ("occupation", "g2", "per_trajectory_occupation", "g2_sem"):
        np.testing.assert_allclose(
            _payload(streamed, name),
            _payload(reference, name),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )
    assert int(streamed.products["moments"].handle("n_samples").materialize()) == 9


@requires_cuda
def test_a_unfused_device_integrator_streams_through_the_same_loop():
    """Without a fused kernel the chunk is collected step by step, same result."""
    integrator = CayleyMaruyama(CayleyMaruyamaConfig(chunk_steps=1, fused="off"))
    streamed = _run(streaming="required", integrator=integrator)
    reference = _run(
        streaming="off",
        integrator=CayleyMaruyama(CayleyMaruyamaConfig(chunk_steps=1, fused="off")),
    )
    assert (
        streamed.metadata["execution_plan"]["time_streaming_resolved"]
        == "time_streamed"
    )
    for name in ("occupation", "g2", "per_trajectory_occupation"):
        np.testing.assert_allclose(
            _payload(streamed, name),
            _payload(reference, name),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# T10 (GPU side): a kept borrowed view is a wrong history reference
# ---------------------------------------------------------------------------


class _RecordingConsumer:
    """Wrap a real consumer and record the views it was handed.

    ``copy=False`` keeps the borrowed view exactly as delivered — the mistake a
    consumer makes when it forgets ``owned_copy``. ``copy=True`` is the honest
    version. ``retains_history=True`` declares the retention so the runtime
    hands an owned copy itself.
    """

    def __init__(self, analyser, *, copy: bool, retains_history: bool = False):
        self._inner = analyser.time_consumer()
        self._analyser = analyser
        self.copy = copy
        self.retains_history = retains_history
        self.delivered: list[tuple[int, np.ndarray]] = []
        self.history_records: list[tuple[int, int, np.ndarray]] = []

    def capabilities(self):
        inner = self._inner.capabilities()
        if not self.retains_history:
            return inner
        return TimeConsumerCapabilities(
            kind=inner.kind,
            bounded_state=inner.bounded_state,
            max_lookahead_samples=inner.max_lookahead_samples,
            max_history_samples=inner.max_history_samples,
            retains_history=True,
            state_bytes_per_trajectory=inner.state_bytes_per_trajectory,
            state_bytes_per_point=inner.state_bytes_per_point,
            host_state_bytes_per_trajectory=inner.host_state_bytes_per_trajectory,
            host_state_bytes_per_point=inner.host_state_bytes_per_point,
        )

    def prepare(self, schema, plan, backend):
        return self._inner.prepare(schema, plan, backend)

    def consume(self, chunk, state, context):
        if self.copy:
            stored = owned_copy(chunk.samples, context.backend)
        else:
            stored = chunk.samples
        # A host copy for the record only - the arrays under test stay as
        # delivered so an overwritten buffer shows up as overwritten data.
        self.delivered.append((int(chunk.sample_start), stored))
        if self.retains_history and chunk.history is not None:
            self.history_records.append(
                (
                    int(chunk.history.sample_start),
                    int(chunk.history.sample_stop),
                    chunk.history.samples.copy(),
                )
            )
        return self._inner.consume(chunk, state, context)

    def finalize(self, state, end):
        return self._inner.finalize(state, end)

    def checkpoint(self, state):
        return self._inner.checkpoint(state)

    def restore(self, snapshot, plan, backend):
        return self._inner.restore(snapshot, plan, backend)


class _RecordingAnalyser:
    """The real analyser behind a recording consumer."""

    def __init__(self, real, consumer: _RecordingConsumer, declaration):
        self.config = real.config
        self._real = real
        self._consumer = consumer
        self._declaration = declaration

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=True,
            supports_time_streaming=True,
            time_streaming=self._declaration,
        )

    def time_consumer(self):
        return self._consumer

    def workspace(self, request):
        return self._real.workspace(request)

    def reducer(self):
        return self._real.reducer()

    def input_requirements(self):
        return self._real.input_requirements()

    def output_specs(self, *, label):
        return self._real.output_specs(label=label)


def _recording_run(*, copy: bool, retains_history: bool = False):
    real = _moment_analyser()
    declaration = real.execution_capabilities().time_streaming
    consumer = _RecordingConsumer(real, copy=copy, retains_history=retains_history)
    analyser = _RecordingAnalyser(real, consumer, declaration)
    bundle = _run(
        streaming="required",
        integrator=_CountingCayley(chunk_steps=4),
        analyser=analyser,
    )
    samples = []
    for _start, view in consumer.delivered:
        samples.append(np.array(_to_host(view)))
    return bundle, np.concatenate(samples, axis=1)


def _to_host(view):
    import cupy as cp

    return cp.asnumpy(view)


@requires_cuda
def test_a_kept_borrowed_view_is_detected_as_a_wrong_history():
    """T10 on GPU: the chunk buffer is reused, so keeping the view corrupts it."""
    honest_bundle, honest = _recording_run(copy=True)
    wrong_bundle, wrong = _recording_run(copy=False)

    # Both runs compute the same statistics (the consumer accumulates during
    # the call, so the reference result is unaffected).
    np.testing.assert_allclose(
        _payload(honest_bundle, "occupation"),
        _payload(wrong_bundle, "occupation"),
        rtol=1e-12,
        atol=1e-14,
    )

    # The honest copy holds every sample exactly once ...
    assert honest.shape == (16, 9, 2)
    # ... while the kept views were overwritten by the later chunk: the first
    # chunk no longer carries the sample that was delivered for it.
    assert wrong.shape == honest.shape
    assert not np.array_equal(wrong[:, :5, :], honest[:, :5, :])

    # The reference statistics are only reproducible from the honest samples.
    reference = _run(
        streaming="off",
        integrator=_CountingCayley(chunk_steps=4),
    )
    per_traj = _payload(reference, "per_trajectory_occupation")
    assert per_traj.shape == (16, 2)
    assert np.isfinite(per_traj).all()
    assert float(np.mean(np.abs(honest) ** 2)) > 0.0
    assert not np.allclose(
        np.mean(np.abs(wrong) ** 2, axis=1),
        np.mean(np.abs(honest) ** 2, axis=1),
    )


@requires_cuda
def test_a_consumer_that_declares_retention_gets_a_bounded_owned_history():
    """The runtime owns only the declared tail, never the whole input block.

    With no declared history length the bounded window is one last state: the
    consumer sees the preceding sample at the next chunk boundary, with the
    correct range and values, from a runtime-owned array that the integrator's
    buffer reuse cannot overwrite.
    """
    real = _moment_analyser()
    declaration = real.execution_capabilities().time_streaming
    assert declaration.max_lookahead_samples == 0
    consumer = _RecordingConsumer(real, copy=False, retains_history=True)
    analyser = _RecordingAnalyser(real, consumer, declaration)
    bundle = _run(
        streaming="required",
        integrator=_CountingCayley(chunk_steps=4),
        analyser=analyser,
    )
    _honest_bundle, honest = _recording_run(copy=True)
    assert honest.shape == (16, 9, 2)
    # Chunks delivered: [0,1), [1,5), [5,9). The bounded one-sample history
    # arrives before the second and third chunk and holds the real last state.
    assert consumer.history_records
    ranges = [(start, stop) for start, stop, _ in consumer.history_records]
    assert ranges == [(0, 1), (4, 5)]
    for (start, stop, values), index in zip(
        consumer.history_records, (0, 4), strict=True
    ):
        assert stop - start == 1
        np.testing.assert_array_equal(
            np.asarray(_to_host(values)), honest[:, index : index + 1, :]
        )
    assert int(bundle.products["moments"].handle("n_samples").materialize()) == 9


# ---------------------------------------------------------------------------
# B6: host transfers do not grow with the number of chunks
# ---------------------------------------------------------------------------


@requires_cuda
def test_host_transfers_do_not_grow_with_the_chunk_count(monkeypatch):
    """The epoch accumulators stay on the device; only finalize copies home.

    What is counted is the number of calls to the analyser's host-conversion
    entry point (``qphase_sde.analyser.moment_statistics_stream.convert_to_numpy``),
    not every synchronization of the whole CUDA execution: the state guard
    (``qphase_sde.runtime.simulation_loop.convert_to_numpy``, one reduction per
    chunk boundary) and the observer checks are separate documented sync
    points, and the guard's own count is asserted separately below.
    """
    import qphase_sde.analyser.moment_statistics_stream as stream_module
    import qphase_sde.runtime.simulation_loop as loop_module

    analyser = {"calls": 0}
    runtime = {"calls": 0}
    real_convert = stream_module.convert_to_numpy
    real_loop_convert = loop_module.convert_to_numpy

    def counting_convert(value):
        analyser["calls"] += 1
        return real_convert(value)

    def counting_loop_convert(value):
        runtime["calls"] += 1
        return real_loop_convert(value)

    monkeypatch.setattr(stream_module, "convert_to_numpy", counting_convert)
    monkeypatch.setattr(loop_module, "convert_to_numpy", counting_loop_convert)

    totals = {}
    guards = {}
    for chunk_steps in (1, 4, 8):
        analyser["calls"] = 0
        runtime["calls"] = 0
        bundle = _run(
            streaming="required",
            integrator=_CountingCayley(chunk_steps=chunk_steps),
        )
        totals[chunk_steps] = analyser["calls"]
        guards[chunk_steps] = runtime["calls"]
        chunks = int(bundle.metadata["execution_plan"]["time_plan"]["time_chunk_count"])
        assert chunks == {1: 8, 4: 2, 8: 1}[chunk_steps]
        assert int(bundle.products["moments"].handle("n_samples").materialize()) == 9
        # the solve state is guarded once per chunk boundary, plus the initial
        # state — never once per integration step
        assert 2 <= guards[chunk_steps] <= chunks + 1

    # Eight chunks call the analyser's conversion entry point exactly as often
    # as one chunk: that call count is a property of the finalize boundary,
    # not of the chunking (it is not a count of all CUDA synchronizations).
    assert totals[1] == totals[4] == totals[8]
    assert totals[1] <= 8


@requires_cuda
def test_the_finiteness_guard_runs_once_per_chunk_without_any_bound(monkeypatch):
    """A solve state that is not finite fails the batch with no bound set.

    The criterion is independent of ``max_state_norm``: the device reduces the
    state to its largest row norm once per chunk boundary and the runtime reads
    only that scalar, so the sync count follows the chunks and never the
    integration steps.
    """
    import qphase_sde.runtime.simulation_loop as loop_module

    checks = {"count": 0}
    real_guard = loop_module._check_state_finite

    def counting_guard(*args, **kwargs):
        checks["count"] += 1
        return real_guard(*args, **kwargs)

    monkeypatch.setattr(loop_module, "_check_state_finite", counting_guard)
    for chunk_steps, chunks in ((1, 8), (4, 2), (8, 1)):
        checks["count"] = 0
        bundle = _run(
            streaming="required",
            integrator=_CountingCayley(chunk_steps=chunk_steps),
        )
        assert (
            int(bundle.metadata["execution_plan"]["time_plan"]["time_chunk_count"])
            == chunks
        )
        # the initial state plus one reduction per chunk boundary; a
        # step-by-step run keeps to the configured cadence, never per step
        expected = 2 if chunk_steps == 1 else chunks + 1
        assert checks["count"] == expected, (chunk_steps, checks["count"])


@requires_cuda
def test_the_state_norm_guard_is_the_documented_sync_point(monkeypatch):
    """With a state-norm bound the guard syncs once per configured check."""
    import qphase_sde.runtime.simulation_loop as loop_module

    checks = {"count": 0}
    real_guard = loop_module._check_state_norm

    def counting_guard(*args, **kwargs):
        checks["count"] += 1
        return real_guard(*args, **kwargs)

    monkeypatch.setattr(loop_module, "_check_state_norm", counting_guard)
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=0.08,
            dt=0.01,
            n_traj=16,
            seed=91,
            ic=[["1.0+0.0j", "0.2+0.0j"]],
            rng_group_size=16,
            trajectory_output=None,
            time_streaming="required",
            max_state_norm=1e6,
            state_check_interval_steps=4,
        ),
        plugins={
            "backend": CuPyBackend(),
            "model": _kerr_model(),
            "integrator": _CountingCayley(chunk_steps=4),
            "analyser": {"moments": _moment_analyser()},
        },
        product_graph=_graph(),
    )
    bundle = engine.run(
        context=SimpleNamespace(
            parameter_grid=None,
            progress=None,
            cancellation=None,
            metadata={},
        )
    )
    assert (
        bundle.metadata["execution_plan"]["time_streaming_resolved"] == "time_streamed"
    )
    # One check at the initial state, then at each configured check step that
    # is not the end of the run: the guard is a sync point per check, not per
    # integration step.
    assert 1 <= checks["count"] <= 3


@requires_cuda
def test_the_chunk_contract_is_the_same_on_both_backends():
    """A device chunk carries the same geometry and timestamps as a host one."""
    seen: list[tuple[int, int, float, float]] = []
    real = _moment_analyser()

    class _Recorder:
        def __init__(self):
            self._inner = real.time_consumer()

        def capabilities(self):
            return self._inner.capabilities()

        def prepare(self, schema, plan, backend):
            return self._inner.prepare(schema, plan, backend)

        def consume(self, chunk: TimeChunk, state, context):
            seen.append(
                (
                    int(chunk.sample_start),
                    int(chunk.sample_stop),
                    round(float(chunk.t0), 9),
                    round(float(chunk.dt), 9),
                )
            )
            return self._inner.consume(chunk, state, context)

        def finalize(self, state, end):
            return self._inner.finalize(state, end)

        def checkpoint(self, state):
            return self._inner.checkpoint(state)

        def restore(self, snapshot, plan, backend):
            return self._inner.restore(snapshot, plan, backend)

    analyser = _RecordingAnalyser(
        real, _Recorder(), real.execution_capabilities().time_streaming
    )
    _run(
        streaming="required",
        integrator=_CountingCayley(chunk_steps=4),
        analyser=analyser,
    )
    assert seen == [(0, 1, 0.0, 0.01), (1, 5, 0.01, 0.01), (5, 9, 0.05, 0.01)]


@requires_cuda
def test_the_cupy_backend_declares_its_handle_footprint():
    """B3: the device backend self-reports what one live handle costs."""
    from qphase.backend.rng_state import rng_handle_footprint

    backend = CuPyBackend()
    declared = rng_handle_footprint(backend)
    # A plan runs before any generator exists, so it is billed the backend's
    # declared state size - a device figure, not a host-sized constant.
    assert declared.measured is False
    assert declared.host_bytes == 0
    assert declared.device_bytes >= 1024 * 1024
    assert "cupy" in declared.note

    handle = backend.rng(7)
    measured = rng_handle_footprint(backend, handle)
    assert measured.measured is True
    state = handle.generator().bit_generator._state
    assert measured.device_bytes == int(state.nbytes)
    assert measured.device_bytes >= 1024 * 1024

    # The RNG recovery level stays replay-only: a bigger handle is not a state.
    capabilities = backend.rng_capabilities()
    assert capabilities.recoverability.value == "replay_only"
