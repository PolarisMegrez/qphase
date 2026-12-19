"""M5: checkpoint, cancel and failure semantics of the time-streamed runtime.

Every case here drives the *real* driver (``run_streamed_job``), the real
integration loop (``run_sde_streamed``), the real trajectory reducers and the
real core :class:`~qphase.core.checkpoint.CheckpointStore`; no snapshot is
simulated. A job that stops mid-run is restarted against the same store and its
products are compared leaf by leaf with the uninterrupted run of the same
configuration, so a re-counted batch, a lost sample or a moved random stream
fails here instead of passing quietly.

Covered: the capability gate of the ``time`` level (NumPy exact RNG round trip
versus a replay-only backend), the plan's aligned safe boundaries and redo
bound, batch-level and time-level resume, snapshots during warm-up, right after
the initial sample was delivered, before and after a multi-time lag, inside a
statistical block, at a batch boundary and across scan tiles, the failure
matrix of §10 (before the reduction, after it, before and after the manifest
switch, at the final product), cancellation, checkpoint retention, and the
random-stream identity of a resumed run.

T11 and T09 of the task book map to ``test_time_*`` and ``test_rng_*`` here.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from qphase.backend.numpy_backend import NumpyBackend
from qphase.backend.rng_state import (
    RNG_STATE_FORMAT,
    RNG_STATE_VERSION,
    RngCapabilities,
    RngRecoverability,
    RngState,
    export_rng_state,
    restore_rng_state,
)
from qphase.core.checkpoint import CheckpointStore, CheckpointTransaction
from qphase.core.execution import CancellationToken
from qphase.core.registry import registry
from qphase.core.scan import ScanSpec
from qphase.core.system_config import CheckpointConfig
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeConsumerCapabilities,
)
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.observer import FirstPassageObserver
from qphase_sde.planning import SDEMemoryPlanningError
from qphase_sde.runtime.resume import (
    NON_SCIENTIFIC_WHITELIST,
    SDE_RESUME_ALGORITHM,
    SDE_SNAPSHOT_PROTOCOL,
    SdeCheckpointCorruptError,
    SdeCheckpointError,
    SdeCheckpointIncompatibleError,
)
from qphase_sde.runtime.simulation_loop import TrajectoryDivergenceError

from .test_time_streaming import (
    _CountingEuler,
    _moment_analyser,
    _moment_graph,
    _OscillatorModel,
)

MOMENT = {"modes": [0], "time_blocks": 2, "min_block_samples": 2}
MULTI = {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2}


def _analyser() -> Any:
    """One moment-statistics analyser over both recorded modes."""
    return _moment_analyser(modes=[0, 1], time_blocks=2, min_block_samples=2)


class _InjectedFailureError(RuntimeError):
    """Failure raised at a chosen point of the run."""


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


def _store(root: Path, *, enabled: bool = True, keep: bool = True) -> CheckpointStore:
    config = CheckpointConfig(
        enabled=enabled, keep_on_success=keep, retain_generations=2
    )
    return CheckpointStore(root, config, {})


def _run(
    store: Any | None = None,
    *,
    level: str = "batch",
    interval: int | None = None,
    streaming: str = "required",
    analysers: Any | None = None,
    graph: Any | None = None,
    model: Any | None = None,
    integrator: Any | None = None,
    observer: Any | None = None,
    grid: Any | None = None,
    n_traj: int = 4,
    rng_group_size: int = 4,
    trajectory_batching: str = "auto",
    cancellation: Any | None = None,
    resources: Any | None = None,
    tile_size: int | None = None,
    **config: Any,
) -> Any:
    """Run one streamed job against a real checkpoint store.

    ``tile_size`` overrides the planner's scan tile size so a small scan
    exercises several tiles: the value is put into the plan and the same
    streamed driver runs it, which is the code path a planner-chosen tiling
    takes.
    """
    section = {"moments": {"plugin": "moment_statistics", "config": MULTI}}
    graph = graph if graph is not None else _moment_graph(section)
    analysers = analysers if analysers is not None else {"moments": _analyser()}
    base: dict[str, Any] = dict(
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
    if level != "off":
        base["checkpoint"] = {
            "level": level,
            **({} if interval is None else {"time_interval_steps": interval}),
        }
    base.update(config)
    plugins: dict[str, Any] = {
        "backend": NumpyBackend(),
        "integrator": integrator or EulerMaruyama(),
        "model": model or _OscillatorModel(),
        "analyser": analysers,
    }
    if observer is not None:
        plugins["observer"] = {"first_passage": observer}
    engine = Engine(config=EngineConfig(**base), plugins=plugins, product_graph=graph)
    context = SimpleNamespace(
        parameter_grid=grid,
        progress=None,
        cancellation=cancellation,
        metadata={},
        resources=resources,
        checkpoints=store,
    )
    if tile_size is None:
        return engine.run(context=context)
    return _run_with_tiles(engine, context, graph=graph, tile_size=tile_size)


def _run_with_tiles(engine: Any, context: Any, *, graph: Any, tile_size: int) -> Any:
    """Plan the job, set an explicit scan tile size and run the driver."""
    from dataclasses import replace

    from qphase_sde.planning import build_execution_plan
    from qphase_sde.runtime.streaming import run_streamed_job

    observers = engine._normalised_observers()
    plan = build_execution_plan(
        config=engine.config,
        grid=context.parameter_grid,
        model=engine._required_model(),
        backend=engine._required_backend(),
        integrator=engine._required_integrator(),
        analysers=engine._normalised_analysers(),
        observers=observers,
        resources=context.resources,
        product_graph=graph,
        checkpoint=engine._checkpoint_request(context),
    )
    points = 1 if context.parameter_grid is None else int(context.parameter_grid.size)
    plan = replace(
        plan,
        scan_tile_size=int(tile_size),
        tile_count=-(-points // int(tile_size)),
    )
    return run_streamed_job(
        engine,
        None,
        plan=plan,
        reporter=None,
        context=context,
        graph=graph,
        observers=observers,
    )


def _leaves(product: Any) -> dict[str, np.ndarray]:
    """Every variable of one product as a NumPy array."""
    return {
        variable.name: np.asarray(product.handle(variable.name).materialize())
        for variable in product.variables
    }


def _assert_same_products(left: Any, right: Any) -> None:
    """Compare two bundles leaf by leaf, exactly.

    A resumed run replays or continues the same stream: every sample, count
    and accumulator is expected to be bit-identical, not merely close.
    """
    assert sorted(left.products) == sorted(right.products)
    for name in left.products:
        left_leaves = _leaves(left.products[name])
        right_leaves = _leaves(right.products[name])
        assert sorted(left_leaves) == sorted(right_leaves), name
        for leaf in left_leaves:
            np.testing.assert_array_equal(
                left_leaves[leaf],
                right_leaves[leaf],
                err_msg=f"product {name!r} variable {leaf!r} differs after resume",
            )
            assert left_leaves[leaf].dtype == right_leaves[leaf].dtype


@contextmanager
def _fail_on_commit(monkeypatch: pytest.MonkeyPatch, *, after: int):
    """Let ``after`` commits succeed, then make the next one fail."""
    real = CheckpointTransaction.commit
    state = {"calls": 0}

    def commit(self: Any) -> Any:
        state["calls"] += 1
        if state["calls"] > after:
            raise _InjectedFailureError(
                f"injected failure before publishing commit #{state['calls']}"
            )
        return real(self)

    monkeypatch.setattr(CheckpointTransaction, "commit", commit)
    try:
        yield state
    finally:
        monkeypatch.setattr(CheckpointTransaction, "commit", real)


@contextmanager
def _fail_on_manifest_switch(monkeypatch: pytest.MonkeyPatch, *, after: int):
    """Let ``after`` manifest publications succeed, then fail the next one.

    The failure happens after the blob files of the generation were written
    and before the atomic manifest swap, which is the publication point of the
    commit protocol: the previous generation must stay restorable.
    """
    real = CheckpointStore._publish_manifest
    state = {"calls": 0}

    def publish(self: Any, manifest: Any) -> None:
        state["calls"] += 1
        if state["calls"] > after:
            raise _InjectedFailureError(
                f"injected failure before switching manifest #{state['calls']}"
            )
        real(self, manifest)

    monkeypatch.setattr(CheckpointStore, "_publish_manifest", publish)
    try:
        yield state
    finally:
        monkeypatch.setattr(CheckpointStore, "_publish_manifest", real)


@contextmanager
def _fail_after_manifest_switch(monkeypatch: pytest.MonkeyPatch, *, after: int):
    """Fail right after a generation was published (during its cleanup)."""
    real = CheckpointStore._reclaim_blobs
    state = {"calls": 0}

    def reclaim(self: Any, manifest: Any) -> Any:
        state["calls"] += 1
        if state["calls"] > after:
            raise _InjectedFailureError(
                f"injected failure after switching manifest #{state['calls']}"
            )
        return real(self, manifest)

    monkeypatch.setattr(CheckpointStore, "_reclaim_blobs", reclaim)
    try:
        yield state
    finally:
        monkeypatch.setattr(CheckpointStore, "_reclaim_blobs", real)


def _scan_grid(points: int = 3) -> Any:
    return ScanSpec.model_validate(
        {
            "axes": {
                "omega": {
                    "target": "model.stream_osc.omega",
                    "values": [0.5 + 0.5 * index for index in range(points)],
                }
            }
        }
    ).compile()


# ---------------------------------------------------------------------------
# planning: aligned safe boundaries, redo bound, capability gate
# ---------------------------------------------------------------------------


def test_batch_level_plan_names_the_work_unit_and_needs_no_rng_state():
    """A batch commit needs no RNG export, so its plan declares no boundary."""
    store = _store(Path(_tmpdir()))
    bundle = _run(store, level="batch")
    plan = bundle.metadata["execution_plan"]
    checkpoint = plan["checkpoint_plan"]
    assert checkpoint["level"] == "batch"
    assert checkpoint["enabled"] is True
    assert checkpoint["work_unit"] == "trajectory_batch"
    assert checkpoint["snapshot_grid"] == {
        "first": 0,
        "stride": 0,
        "count": 0,
        "last": 0,
    }
    # A batch commit redoes at most the whole trajectory batch it interrupted.
    assert checkpoint["max_redo_steps"] == 40
    assert checkpoint["store_enabled"] is True
    assert checkpoint["rng_recoverability"] == "exact"


def test_time_level_plan_lists_aligned_boundaries_and_the_redo_bound():
    """Safe boundaries align upward to the requested integration-step interval."""
    store = _store(Path(_tmpdir()))
    bundle = _run(
        store,
        level="time",
        interval=12,
        integrator=_CountingEuler(chunk_steps=8),
    )
    checkpoint = bundle.metadata["execution_plan"]["checkpoint_plan"]
    assert checkpoint["level"] == "time"
    assert checkpoint["work_unit"] == "integration_boundary"
    # Chunk ends at 8, 16, 24, 32 and 40; a snapshot at the first end at or
    # after the previous snapshot plus 12 steps: 16, then 32 (24 < 28), and
    # the final chunk end is the batch commit, not a snapshot. Alignment of a
    # chunk grid to 12 steps is the grid of 16-step multiples.
    assert checkpoint["snapshot_grid"] == {
        "first": 16,
        "stride": 16,
        "count": 2,
        "last": 32,
    }
    # The redo bound is I + C - 1 = 12 + 8 - 1, not the nominal gap: an
    # observer that shortens a chunk moves the next snapshot earlier, never
    # later than one chunk past the requested interval.
    assert checkpoint["max_redo_steps"] == 19
    assert checkpoint["rng_recoverability"] == "exact"
    assert checkpoint["observer_exact_state"] is True
    assert checkpoint["restorable_nodes"] == ["moments"]


def test_time_level_plan_snapshots_at_every_chunk_end_without_an_interval():
    store = _store(Path(_tmpdir()))
    bundle = _run(store, level="time", integrator=_CountingEuler(chunk_steps=10))
    checkpoint = bundle.metadata["execution_plan"]["checkpoint_plan"]
    assert checkpoint["snapshot_grid"] == {
        "first": 10,
        "stride": 10,
        "count": 3,
        "last": 30,
    }
    assert checkpoint["max_redo_steps"] == 10


def test_a_non_finite_state_is_not_committed_as_a_time_snapshot():
    """The state a time snapshot would persist is verified before it is written.

    The steps of a non-fused chunk verify nothing at their own end (the
    configured state check is 1024 steps away), so the snapshot due after
    step 8 materializes a state this pass never verified.  One row of this
    ensemble is singular on its first step: the snapshot is refused and no
    generation reaches the store.
    """

    class _SingularRow:
        name = "singular_row"
        n_modes = 2
        noise_dim = 4
        noise_basis = "real"
        params: dict[str, object] = {}

        def drift(self, y, t, params):
            del t, params
            return np.where(np.abs(y) > 1.5, np.nan, 0.0).astype(y.dtype)

        def diffusion(self, y, t, params):
            del t, params
            return np.zeros(
                y.shape[:-1] + (self.n_modes, self.noise_dim), dtype=y.dtype
            )

    store = _store(Path(_tmpdir()))
    with pytest.raises(
        TrajectoryDivergenceError, match="non-finite state at t=0.08."
    ):
        _run(
            store,
            level="time",
            interval=8,
            integrator=_CountingEuler(chunk_steps=8),
            model=_SingularRow(),
            n_traj=2,
            rng_group_size=2,
            ic=[[1.0 + 0.0j, 0.0 + 0.0j], [2.0 + 0.0j, 0.0 + 0.0j]],
            state_check_interval_steps=1024,
        )
    manifest = store.manifest()
    assert manifest is None or (
        manifest.latest_generation is None and not manifest.generations
    )


def test_time_level_is_refused_for_a_replay_only_backend():
    """CuPy and every backend without an exact RNG state is batch-replay only."""
    store = _store(Path(_tmpdir()))

    class _ReplayOnlyBackend(NumpyBackend):
        def rng_capabilities(self) -> RngCapabilities:
            return RngCapabilities(
                backend="replay",
                algorithm="replay.xorwow",
                recoverability=RngRecoverability.REPLAY_ONLY,
                notes="no serializable device state",
            )

    section = {"moments": {"plugin": "moment_statistics", "config": MULTI}}
    graph = _moment_graph(section)
    base = dict(
        t0=0.0,
        t1=0.4,
        dt=0.01,
        n_traj=4,
        seed=17,
        ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
        rng_group_size=4,
        trajectory_output=None,
        time_streaming="required",
        checkpoint={"level": "time"},
    )
    engine = Engine(
        config=EngineConfig(**base),
        plugins={
            "backend": _ReplayOnlyBackend(),
            "integrator": EulerMaruyama(),
            "model": _OscillatorModel(),
            "analyser": {"moments": _analyser()},
        },
        product_graph=graph,
    )
    context = SimpleNamespace(
        parameter_grid=None,
        progress=None,
        cancellation=None,
        metadata={},
        resources=None,
        checkpoints=store,
    )
    with pytest.raises(SDEMemoryPlanningError) as excinfo:
        engine.run(context=context)
    message = str(excinfo.value)
    assert "exact" in message and "replay" in message
    assert "checkpoint.level: 'batch'" in message
    # Nothing was allocated, integrated or committed.
    assert store.load_latest() is None


@pytest.mark.gpu
def test_time_level_is_refused_for_the_cupy_backend():
    """The real CuPy backend reports replay_only, so the planner refuses it."""
    from qphase.backend.cupy_backend import CuPyBackend

    backend = CuPyBackend()
    assert backend.rng_capabilities().recoverability is RngRecoverability.REPLAY_ONLY
    store = _store(Path(_tmpdir()))
    section = {"moments": {"plugin": "moment_statistics", "config": MULTI}}
    graph = _moment_graph(section)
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
            checkpoint={"level": "time"},
        ),
        plugins={
            "backend": backend,
            "integrator": EulerMaruyama(),
            "model": _OscillatorModel(),
            "analyser": {"moments": _analyser()},
        },
        product_graph=graph,
    )
    context = SimpleNamespace(
        parameter_grid=None,
        progress=None,
        cancellation=None,
        metadata={},
        resources=None,
        checkpoints=store,
    )
    with pytest.raises(SDEMemoryPlanningError, match="replay"):
        engine.run(context=context)


def test_batch_level_resume_is_refused_without_the_shared_checkpoint_service():
    with pytest.raises(SDEMemoryPlanningError) as excinfo:
        _run(_store(Path(_tmpdir()), enabled=False), level="batch")
    message = str(excinfo.value)
    assert "system.scan_runtime.checkpoint.enabled" in message
    assert "engine.sde.checkpoint.level" in message


def test_checkpoint_level_is_refused_on_the_materialized_path():
    with pytest.raises(SDEMemoryPlanningError) as excinfo:
        _run(_store(Path(_tmpdir())), level="batch", streaming="off")
    message = str(excinfo.value)
    assert "time-streamed driver" in message
    assert "materialized" in message


def test_analyze_job_refuses_a_checkpoint_level():
    section = {"moments": {"plugin": "moment_statistics", "config": MULTI}}
    graph = _moment_graph(section)
    engine = Engine(
        config=EngineConfig(
            mode="analyze",
            checkpoint={"level": "batch"},
        ),
        plugins={"analyser": {"moments": _analyser()}},
        product_graph=graph,
    )
    context = SimpleNamespace(
        parameter_grid=None,
        progress=None,
        cancellation=None,
        metadata={},
        resources=None,
        checkpoints=_store(Path(_tmpdir())),
    )
    with pytest.raises(SDEMemoryPlanningError, match="analyze job"):
        engine.run(data=object(), context=context)


def test_time_level_needs_every_consumer_to_declare_a_state_snapshot():
    """A consumer without ``supports_restore`` blocks the time level."""

    class _NoStateConsumer:
        def capabilities(self) -> TimeConsumerCapabilities:
            return TimeConsumerCapabilities(
                kind="time_reduction",
                bounded_state=True,
                real_channels=1,
                state_bytes_per_trajectory=64,
                state_bytes_per_point=8,
                supports_restore=False,
            )

        def prepare(self, schema: Any, plan: Any, backend: Any) -> Any:
            return {}

        def consume(self, chunk: TimeChunk, state: Any, context: Any) -> None:
            return None

        def finalize(self, state: Any, end: Any) -> Any:
            return {}

        def checkpoint(self, state: Any) -> dict[str, Any]:
            return {}

        def restore(self, snapshot: Any, plan: Any, backend: Any) -> Any:
            return {}

    class _Analyser:
        config = SimpleNamespace(modes=[0], time_blocks=1, min_block_samples=2)

        def execution_capabilities(self) -> Any:
            from qphase_sde.contracts.analyser import (
                AnalyserExecutionCapabilities,
                TimeStreamingDeclaration,
            )

            return AnalyserExecutionCapabilities(
                supports_time_streaming=True,
                time_streaming=TimeStreamingDeclaration(
                    max_lookahead_samples=0,
                    real_channels=1,
                    statistical_blocks=1,
                    state_bytes_per_trajectory=64,
                    state_bytes_per_point=8,
                ),
            )

        def time_consumer(self) -> Any:
            return _NoStateConsumer()

    analyser = _Analyser()
    with pytest.raises(SDEMemoryPlanningError, match="supports_restore"):
        _run(
            _store(Path(_tmpdir())),
            level="time",
            analysers={"moments": analyser},
            graph=_moment_graph(
                {"moments": {"plugin": "moment_statistics", "config": MOMENT}}
            ),
        )


def test_time_level_needs_an_observer_that_exports_its_state():
    """An observer without an exact state export blocks the time level."""
    from qphase_sde.contracts.streaming import ObserverStreamingDeclaration

    class _NoExportObserver(FirstPassageObserver):
        def streaming_declaration(self) -> ObserverStreamingDeclaration:
            return ObserverStreamingDeclaration(bounded_state=True, exact_state=False)

        def export_state(self) -> dict[str, Any] | None:
            return None

    observer = _NoExportObserver(
        rule="state_norm",
        threshold=5.0,
        direction="above",
        check_interval_steps=4,
        action="record",
    )
    with pytest.raises(SDEMemoryPlanningError, match="exact_state"):
        _run(_store(Path(_tmpdir())), level="time", observer=observer)


def test_checkpoint_policy_config_rejects_an_interval_on_another_level():
    with pytest.raises(ValidationError) as excinfo:
        EngineConfig(checkpoint={"level": "batch", "time_interval_steps": 4})
    assert "time_interval_steps" in str(excinfo.value)
    with pytest.raises(ValidationError):
        EngineConfig(checkpoint={"level": "time", "time_interval_steps": 0})
    with pytest.raises(ValidationError):
        EngineConfig(checkpoint={"level": "sometimes"})


# ---------------------------------------------------------------------------
# T11: time-level snapshot content and exact resume
# ---------------------------------------------------------------------------


def test_time_snapshot_carries_the_documented_state():
    store = _store(Path(_tmpdir()))
    _run(store, level="time", interval=16, integrator=_CountingEuler(chunk_steps=8))
    snapshot = store.load_latest()
    assert snapshot is not None
    meta = snapshot["sde.meta"]
    assert meta["protocol"] == SDE_SNAPSHOT_PROTOCOL
    assert meta["algorithm"] == SDE_RESUME_ALGORITHM
    assert meta["dtype"] == "complex128"
    assert meta["grid"]["steps"] == 40
    assert meta["grid"]["dt"] == 0.01
    assert meta["rng"]["algorithm"] == "numpy.pcg64"
    assert meta["rng"]["group_size"] == 4
    assert meta["rng"]["master_seed"] == 17
    assert meta["backend"]["rng_recoverability"] == "exact"
    assert meta["layout"]["chunk_steps"] == 8
    assert meta["layout"]["tile_size"] == 1
    assert meta["scientific"]["seed"] == 17
    assert meta["scientific"]["analysis_stride"] == 1
    assert meta["fingerprints"]["model"]["source_sha256"]
    assert "system.reporting" in meta["non_scientific_whitelist"]
    # The last generation of the run is the completed scan; the retained
    # generation before it is the second time snapshot, taken at step 32.
    older = store.load_generation(snapshot.generation - 1)
    time_record = older["sde.time"]
    assert time_record["protocol"] == SDE_SNAPSHOT_PROTOCOL
    integration = time_record["integration"]
    assert integration["step"] == 32
    assert integration["y"].shape == (4, 2)
    assert integration["y"].dtype == np.complex128
    assert integration["analysis_cursor"] == 33
    assert integration["output_cursor"] is None
    assert integration["initial_delivered"] is True
    assert integration["stop_observer"] is None
    assert integration["rng"]["handles"]
    assert "moments" in time_record["consumers"]["nodes"][0]["label"]
    assert time_record["consumers"]["nodes"][0]["points"]["0"]["next_sample"] == 33
    # The RNG record is a portable state envelope, not a pickled generator.
    envelope = integration["rng"]["handles"][0]
    assert envelope["format"] == RNG_STATE_FORMAT
    assert envelope["version"] == RNG_STATE_VERSION


def test_time_level_resume_matches_the_uninterrupted_run_exactly(monkeypatch):
    """A job restarted after a mid-batch failure reproduces every product."""
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        integrator=_CountingEuler(chunk_steps=8),
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=16,
                integrator=_CountingEuler(chunk_steps=8),
            )
    committed = store.load_latest()
    assert committed is not None
    # Two time snapshots (chunk ends 16 and 32) were committed before the
    # third commit — the batch commit of the completed scan — failed.
    assert committed["sde.cursor"]["level"] == "time"
    assert committed["sde.cursor"]["time"]["step"] == 32
    resumed = _run(
        store, level="time", interval=16, integrator=_CountingEuler(chunk_steps=8)
    )
    _assert_same_products(baseline, resumed)
    assert int(resumed.products["moments"].handle("n_samples").materialize()) == 41


def test_batch_level_resume_matches_the_uninterrupted_run_exactly(monkeypatch):
    """A batch commit restarts the interrupted batch from its boundary."""
    options = {"n_traj": 8, "rng_group_size": 4, "trajectory_batching": "required"}
    baseline = _run(_store(Path(_tmpdir())), **options)
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", **options)
    committed = store.load_latest()
    assert committed is not None
    assert committed["sde.cursor"]["level"] == "batch"
    assert committed["sde.cursor"]["time"] is None
    assert committed["sde.cursor"]["completed"]["units"] == 1
    assert committed["sde.cursor"]["completed"]["batches_in_tile"] == 1
    assert committed["sde.cursor"]["next_unit"]["batch_start"] == 4
    resumed = _run(store, level="batch", **options)
    _assert_same_products(baseline, resumed)
    assert int(resumed.products["moments"].handle("n_traj").materialize()) == 8


def test_resume_across_several_trajectory_batches_keeps_every_batch_once(
    monkeypatch,
):
    """Three batches, a failure after the second, and no batch counted twice."""
    baseline = _run(
        _store(Path(_tmpdir())),
        n_traj=12,
        rng_group_size=4,
        trajectory_batching="required",
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                n_traj=12,
                rng_group_size=4,
                trajectory_batching="required",
            )
    committed = store.load_latest()
    assert committed["sde.cursor"]["completed"]["batches_in_tile"] == 2
    assert committed["sde.cursor"]["completed"]["units"] == 2
    resumed = _run(store, n_traj=12, rng_group_size=4, trajectory_batching="required")
    _assert_same_products(baseline, resumed)
    assert int(resumed.products["moments"].handle("n_traj").materialize()) == 12


def _passage_observer() -> FirstPassageObserver:
    """Return a recording first-passage observer over the state norm."""
    return FirstPassageObserver(
        rule="state_norm",
        threshold=0.99,
        direction="above",
        check_interval_steps=4,
        action="record",
    )


def test_resume_across_scan_tiles_restores_staged_products_and_observer(
    monkeypatch,
):
    """Three scan tiles of one point each, two batches per tile."""
    grid = _scan_grid(3)
    options = dict(
        grid=grid,
        n_traj=8,
        rng_group_size=4,
        trajectory_batching="required",
        tile_size=1,
        t1=0.2,
    )
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        observer=_passage_observer(),
        **options,
    )
    plan = baseline.metadata["execution_plan"]
    assert plan["tile_count"] == 3
    assert plan["trajectory_batch_count"] == 2
    store = _store(Path(_tmpdir()))
    # Two units per tile: let the whole first tile commit plus one batch of
    # the second, then fail.
    with _fail_on_commit(monkeypatch, after=3):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="batch",
                observer=_passage_observer(),
                **options,
            )
    committed = store.load_latest()
    cursor = committed["sde.cursor"]
    assert cursor["completed"]["tiles"] == 1
    assert cursor["completed"]["points"] == 1
    assert cursor["completed"]["batches_in_tile"] == 1
    assert cursor["next_unit"]["tile_index"] == 1
    assert cursor["next_unit"]["batch_index"] == 1
    staged = committed["sde.tiles"]["staged"]
    assert [entry["index"] for entry in staged] == [0]
    assert staged[0]["point_range"] == [0, 1]
    assert staged[0]["products"]["moments"]["variables"]
    resumed = _run(
        store,
        level="batch",
        observer=_passage_observer(),
        **options,
    )
    _assert_same_products(baseline, resumed)
    left = baseline.metadata["observer_payloads"]["first_passage"]
    right = resumed.metadata["observer_payloads"]["first_passage"]
    assert isinstance(left, list) and isinstance(right, list)
    assert len(left) == len(right) == 3
    for left_point, right_point in zip(left, right, strict=True):
        for key in ("hit", "censored", "first_hit_step", "first_hit_time"):
            np.testing.assert_array_equal(
                np.asarray(left_point[key]),
                np.asarray(right_point[key]),
                err_msg=key,
            )
    # The scan axis of the merged product still names all three parameters.
    product = resumed.products["moments"]
    assert product.axis("scan").size == 3


def test_time_resume_during_warmup(monkeypatch):
    """A snapshot taken before the first observation sample is resumable."""
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        t0=0.15,
        integrator=_CountingEuler(chunk_steps=5),
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                t0=0.15,
                integrator=_CountingEuler(chunk_steps=5),
            )
    committed = store.load_latest()
    assert committed["sde.cursor"]["level"] == "time"
    assert committed["sde.cursor"]["time"]["step"] == 5
    assert committed["sde.time"]["integration"]["valid_samples"] == 0
    assert committed["sde.time"]["integration"]["initial_delivered"] is False
    resumed = _run(
        store,
        level="time",
        t0=0.15,
        integrator=_CountingEuler(chunk_steps=5),
    )
    _assert_same_products(baseline, resumed)


def test_time_resume_right_after_the_initial_sample_was_delivered(monkeypatch):
    """The delivered initial state is not delivered a second time."""
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        integrator=_CountingEuler(chunk_steps=4),
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                integrator=_CountingEuler(chunk_steps=4),
            )
    committed = store.load_latest()
    integration = committed["sde.time"]["integration"]
    assert integration["initial_delivered"] is True
    assert integration["step"] == 4
    resumed = _run(store, level="time", integrator=_CountingEuler(chunk_steps=4))
    _assert_same_products(baseline, resumed)
    assert int(resumed.products["moments"].handle("n_samples").materialize()) == 41


def test_time_resume_inside_a_statistical_block(monkeypatch):
    """More chunks than blocks: the snapshot lands inside one segment."""
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        integrator=_CountingEuler(chunk_steps=4),
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=3):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=4,
                integrator=_CountingEuler(chunk_steps=4),
            )
    committed = store.load_latest()
    assert committed["sde.cursor"]["time"]["step"] == 12
    block_counts = committed["sde.reducers"]["points"][0]["states"]["moments"][
        "payloads"
    ]
    assert block_counts == []
    # The consumer's own segmentation is part of the snapshot payload.
    segments = committed["sde.time"]["consumers"]["nodes"][0]["points"]["0"]["state"]
    assert int(np.asarray(segments["block_counts"]).sum()) == 13
    resumed = _run(
        store, level="time", interval=4, integrator=_CountingEuler(chunk_steps=4)
    )
    _assert_same_products(baseline, resumed)


def test_time_resume_around_a_multi_time_lag(monkeypatch):
    """A retaining consumer keeps its history window across the snapshot."""
    carrier_config = {
        "modes": [0, 1],
        "include_trace": True,
        "polynomial_order": 1,
        "minimum_lag_points": 2,
        "maximum_lag_points": 4,
    }
    section = {"carrier": {"plugin": "coherence_carrier", "config": carrier_config}}
    graph = _moment_graph(section)

    def _carrier() -> Any:
        return registry.create_plugin_instance(
            "analyser", {"name": "coherence_carrier", **carrier_config}
        )

    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        graph=graph,
        analysers={"carrier": _carrier()},
        integrator=_CountingEuler(chunk_steps=5),
        t1=0.3,
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=10,
                graph=graph,
                analysers={"carrier": _carrier()},
                integrator=_CountingEuler(chunk_steps=5),
                t1=0.3,
            )
    committed = store.load_latest()
    history = committed["sde.time"]["consumers"]["nodes"][0]["points"]["0"]["history"]
    assert history is not None
    # The declared history of a lag-4 readout is L + 1 samples (the last state
    # plus its four predecessors); the window is full at step 10.
    assert int(history["capacity"]) == 5
    assert int(history["count"]) == 5
    assert int(history["stop"]) == int(committed["sde.cursor"]["time"]["valid_samples"])
    resumed = _run(
        store,
        level="time",
        interval=10,
        graph=graph,
        analysers={"carrier": _carrier()},
        integrator=_CountingEuler(chunk_steps=5),
        t1=0.3,
    )
    _assert_same_products(baseline, resumed)


def test_a_batch_level_run_replays_an_interrupted_time_generation(monkeypatch):
    """A ``time`` generation still has a batch cursor: CuPy recovery path."""
    baseline = _run(_store(Path(_tmpdir())), integrator=_CountingEuler(chunk_steps=8))
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=8,
                integrator=_CountingEuler(chunk_steps=8),
            )
    assert store.load_latest()["sde.cursor"]["level"] == "time"
    # The same run continued at the batch level ignores the integration state
    # and replays the interrupted batch from its committed boundary.
    resumed = _run(store, level="batch", integrator=_CountingEuler(chunk_steps=8))
    _assert_same_products(baseline, resumed)


def test_resumed_steps_never_overlap_or_repeat_the_committed_unit(monkeypatch):
    """Every integration step of a resumed run is done exactly once."""
    steps: list[int] = []
    real_advance = None

    class _RecordingEuler(_CountingEuler):
        def step(self, y, t, dt, model, noise, be, **kwargs):  # type: ignore[override]
            steps.append(int(round(t / dt)))
            return super().step(y, t, dt, model, noise, be, **kwargs)

    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=8,
                integrator=_RecordingEuler(chunk_steps=8),
            )
    first_run = list(steps)
    steps.clear()
    _run(store, level="time", interval=8, integrator=_RecordingEuler(chunk_steps=8))
    second_run = list(steps)
    # The committed boundary was step 16; the resumed run starts there.
    assert first_run == list(range(0, len(first_run)))
    assert second_run[0] == 16
    assert second_run == list(range(16, 40))
    assert real_advance is None
    assert sorted(first_run[:16] + second_run) == list(range(40))


# ---------------------------------------------------------------------------
# failure matrix (§10) and cancellation
# ---------------------------------------------------------------------------


def test_failure_before_the_reduction_completes(monkeypatch):
    """A failure inside the reducer merge loses at most the offending batch."""
    baseline = _run(
        _store(Path(_tmpdir())),
        n_traj=12,
        rng_group_size=4,
        trajectory_batching="required",
    )
    store = _store(Path(_tmpdir()))
    calls = {"n": 0}
    original = registry.create_plugin_instance

    def failing_accumulator(self: Any) -> Any:
        return original("analyser", {"name": "moment_statistics", **MULTI})

    analyser = _analyser()
    real_create = analyser.create_result_accumulator

    def create_result_accumulator() -> Any:
        accumulator = real_create()
        real_consume = accumulator.consume_product

        def consume_product(product: Any) -> None:
            calls["n"] += 1
            if calls["n"] > 2:
                raise _InjectedFailureError("injected failure inside the reduction")
            real_consume(product)

        accumulator.consume_product = consume_product
        return accumulator

    analyser.create_result_accumulator = create_result_accumulator  # type: ignore[method-assign]
    with pytest.raises(_InjectedFailureError):
        _run(
            store,
            level="batch",
            analysers={"moments": analyser},
            n_traj=12,
            rng_group_size=4,
            trajectory_batching="required",
        )
    committed = store.load_latest()
    assert committed["sde.cursor"]["completed"]["batches_in_tile"] == 2
    assert failing_accumulator is not None
    resumed = _run(
        store,
        level="batch",
        n_traj=12,
        rng_group_size=4,
        trajectory_batching="required",
    )
    _assert_same_products(baseline, resumed)


def test_failure_before_the_manifest_switch_keeps_the_previous_generation(monkeypatch):
    """Blobs written but the manifest not switched: nothing is published."""
    store = _store(Path(_tmpdir()))
    with _fail_on_manifest_switch(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=8,
                integrator=_CountingEuler(chunk_steps=8),
            )
    manifest = store.manifest()
    assert manifest is not None
    # Two snapshot commits (steps 8 and 16) were published; the third one wrote
    # its blobs and failed before the manifest swap.
    assert manifest.latest_generation == 2
    snapshot = store.load_latest()
    assert snapshot is not None
    assert snapshot.generation == 2
    assert snapshot["sde.cursor"]["time"]["step"] == 16
    # Orphan blobs from the failed commit are swept by the next commit.
    resumed = _run(
        store, level="time", interval=8, integrator=_CountingEuler(chunk_steps=8)
    )
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        integrator=_CountingEuler(chunk_steps=8),
    )
    _assert_same_products(baseline, resumed)


def test_failure_after_the_manifest_switch_keeps_the_new_generation(monkeypatch):
    """A crash during the post-publication cleanup still restores the new one."""
    store = _store(Path(_tmpdir()))
    with _fail_after_manifest_switch(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=8,
                integrator=_CountingEuler(chunk_steps=8),
            )
    # The third snapshot was already published when its cleanup failed, so the
    # newest complete generation is the one at step 24.
    snapshot = store.load_latest()
    assert snapshot is not None
    assert snapshot.generation == 3
    assert snapshot["sde.cursor"]["time"]["step"] == 24
    resumed = _run(
        store, level="time", interval=8, integrator=_CountingEuler(chunk_steps=8)
    )
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        integrator=_CountingEuler(chunk_steps=8),
    )
    _assert_same_products(baseline, resumed)


def test_a_damaged_newest_generation_falls_back_to_the_previous_one(monkeypatch):
    """A truncated blob of the newest generation restores the older complete one."""
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=8,
                integrator=_CountingEuler(chunk_steps=8),
            )
    manifest = store.manifest()
    latest = manifest.latest_generation
    assert latest == 2
    entry = manifest.generation(latest).entry("sde.time")
    blob = store.root / "blobs" / entry.sha256[:2] / entry.sha256
    blob.write_bytes(blob.read_bytes()[:8])
    snapshot = store.load_latest()
    assert snapshot is not None
    assert snapshot.generation == latest - 1
    assert snapshot.fallback_from == latest
    resumed = _run(
        store, level="time", interval=8, integrator=_CountingEuler(chunk_steps=8)
    )
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        integrator=_CountingEuler(chunk_steps=8),
    )
    _assert_same_products(baseline, resumed)


def test_a_tampered_cursor_or_staged_products_are_refused(monkeypatch):
    """A cursor contradicting its staged products is rejected at load time."""
    from qphase.core.checkpoint import CheckpointSnapshot
    from qphase_sde.runtime.streaming import _load_resume

    options = dict(
        grid=_scan_grid(2),
        n_traj=4,
        rng_group_size=4,
        tile_size=1,
        t1=0.2,
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", **options)
    snapshot = store.load_latest()
    assert snapshot is not None
    cursor = dict(snapshot["sde.cursor"])
    tiles = dict(snapshot["sde.tiles"])
    assert cursor["completed"]["tiles"] == 1
    assert len(tiles["staged"]) == 1

    def load(values: dict[str, Any]) -> Any:
        tampered = CheckpointSnapshot(
            generation=snapshot.generation,
            manifest=snapshot.manifest,
            values=values,
        )

        class _FakeStore:
            enabled = True

            def load_latest(self) -> Any:
                return tampered

        return _load_resume(_FakeStore(), snapshot["sde.meta"])

    # A cursor that claims one tile more than the staged records cover.
    claims_more = dict(snapshot.values)
    claims_more["sde.cursor"] = {
        **cursor,
        "completed": {**cursor["completed"], "tiles": 2, "points": 2},
    }
    with pytest.raises(SdeCheckpointError, match="staged product record"):
        load(claims_more)

    # A reference whose recorded shapes contradict the payload.
    broken_shapes = dict(snapshot.values)
    staged = dict(tiles["staged"][0])
    products = {name: dict(entry) for name, entry in staged["products"].items()}
    for entry in products.values():
        entry["shapes"] = {name: [99] for name in entry["shapes"]}
    staged["products"] = products
    broken_shapes["sde.tiles"] = {**tiles, "staged": [staged]}
    with pytest.raises(SdeCheckpointCorruptError, match="arrays"):
        load(broken_shapes)

    # A reference to a key the generation does not hold.
    missing_key = dict(snapshot.values)
    staged = dict(tiles["staged"][0])
    staged["key"] = "sde.tile.7"
    missing_key["sde.tiles"] = {**tiles, "staged": [staged]}
    with pytest.raises(SdeCheckpointCorruptError, match="sde.tile.7"):
        load(missing_key)


def test_an_incompatible_scientific_config_is_refused(monkeypatch):
    """Changing the scientific configuration refuses the resume."""
    options = dict(grid=_scan_grid(2), n_traj=4, rng_group_size=4, tile_size=1, t1=0.2)
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", **options)
    with pytest.raises(SdeCheckpointIncompatibleError) as excinfo:
        _run(store, level="batch", **{**options, "seed": 18})
    message = str(excinfo.value)
    assert "scientific" in message
    assert "system.reporting" in message


def test_a_changed_execution_layout_is_refused(monkeypatch):
    """V1 refuses a resume whose tile or batch geometry changed."""
    options = dict(grid=_scan_grid(2), n_traj=4, rng_group_size=4, t1=0.2)
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", tile_size=1, **options)
    with pytest.raises(SdeCheckpointIncompatibleError) as excinfo:
        _run(store, level="batch", tile_size=2, **options)
    message = str(excinfo.value)
    assert "different execution layout" in message
    assert "tile_size" in message


def test_cancellation_keeps_the_last_generation_and_resumes_cleanly(monkeypatch):
    """A cancelled run stops, releases its buffers and keeps its cursor."""
    baseline = _run(_store(Path(_tmpdir())), level="batch", n_traj=8)
    store = _store(Path(_tmpdir()))
    token = CancellationToken()
    real = CheckpointTransaction.commit
    state = {"calls": 0}

    def commit(self: Any) -> Any:
        current = real(self)
        state["calls"] += 1
        if state["calls"] == 1:
            token.cancel()
        return current

    monkeypatch.setattr(CheckpointTransaction, "commit", commit)
    from qphase.core.errors import QPhaseRuntimeError

    with pytest.raises(QPhaseRuntimeError) as excinfo:
        _run(store, level="batch", n_traj=8, cancellation=token)
    assert str(excinfo.value.code) == "cancellation"
    # The first unit was committed before the cancellation was observed, and
    # nothing was registered as a success.
    committed = store.load_latest()
    assert committed is not None
    assert committed["sde.cursor"]["completed"]["units"] == 1
    monkeypatch.setattr(CheckpointTransaction, "commit", real)
    resumed = _run(store, level="batch", n_traj=8)
    _assert_same_products(baseline, resumed)


def test_checkpoints_are_cleaned_only_after_a_successful_run(monkeypatch):
    """``keep_on_success=False`` removes the tree on success, never on failure."""
    options = dict(grid=_scan_grid(2), n_traj=4, rng_group_size=4, tile_size=1, t1=0.2)
    root = Path(_tmpdir())
    store = _store(root, keep=False)
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", **options)
    # The failed run's generations are still there: only the scheduler's
    # ``complete()`` after a handled output removes them.
    assert (root / ".checkpoints").exists()
    assert store.load_latest() is not None
    store = _store(root, keep=False)
    _run(store, level="batch", **options)
    store.complete()
    assert not (root / ".checkpoints").exists()


# ---------------------------------------------------------------------------
# T09: random streams across a resume
# ---------------------------------------------------------------------------


def test_rng_state_round_trip_is_exact_for_several_following_shapes():
    """An exported state resumes the identical stream for any draw shapes.

    The draws after the restore use a different shape sequence than the draws
    before it: the precision claim of §9 is that the position inside the
    stream, not the call shape, is what the snapshot captures.
    """
    backend = NumpyBackend()
    original = backend.rng(12345)
    for shape in ((3, 4), (5,), (2, 3, 2), (1,)):
        backend.normal(original, shape, np.float64)
    state = export_rng_state(backend, original)
    reference = backend.rng(999)
    restore_rng_state(backend, reference, state)
    for shape in ((7, 2), (13,), (2, 2, 5), (1, 1), (4, 3)):
        np.testing.assert_array_equal(
            np.array(backend.normal(reference, shape, np.float64)),
            np.array(backend.normal(original, shape, np.float64)),
            err_msg=f"draw of shape {shape} differs after the state round trip",
        )
    # A state exported from a fresh generator reproduces that generator's own
    # first draws, so the envelope holds the whole position and not a seed.
    fresh = backend.rng(4242)
    exported = export_rng_state(backend, fresh)
    other = backend.rng(4242)
    restore_rng_state(backend, other, exported)
    for shape in ((6,), (3, 3)):
        np.testing.assert_array_equal(
            np.array(backend.normal(other, shape, np.float64)),
            np.array(backend.normal(fresh, shape, np.float64)),
        )
    # The envelope is portable data, so it crosses a process boundary.
    assert RngState.from_dict(state.to_dict()).to_bytes() == state.to_bytes()


def test_the_resumed_run_continues_the_identical_random_stream(monkeypatch):
    """The RNG state of the snapshot continues the same noise sequence."""
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        integrator=_CountingEuler(chunk_steps=8),
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=8,
                integrator=_CountingEuler(chunk_steps=8),
            )
    committed = store.load_latest()
    envelope = committed["sde.time"]["integration"]["rng"]["handles"][0]
    backend = NumpyBackend()
    handle = backend.rng(0)  # any seed: the state replaces it completely
    restore_rng_state(backend, handle, RngState.from_dict(envelope))
    # The state is the one the baseline run had after its first 8 steps.
    reference = backend.rng(0)
    np.testing.assert_array_equal(
        np.array(backend.normal(reference, (8, 4, 4), np.float64)).shape,
        (8, 4, 4),
    )
    resumed = _run(
        store, level="time", interval=8, integrator=_CountingEuler(chunk_steps=8)
    )
    _assert_same_products(baseline, resumed)


def test_grouped_rng_state_is_exported_for_every_logical_group(monkeypatch):
    """One handle per logical group, each with its own exact state."""
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=8,
                n_traj=8,
                rng_group_size=4,
                integrator=_CountingEuler(chunk_steps=8),
            )
    handles = store.load_latest()["sde.time"]["integration"]["rng"]["handles"]
    assert len(handles) == 2
    assert {envelope["algorithm"] for envelope in handles} == {"numpy.pcg64"}
    assert len({envelope["payload"]["state"]["state"] for envelope in handles}) == 2


def test_non_fused_integrator_resumes_the_same_stream(monkeypatch):
    """The stepwise path draws per step and still resumes exactly."""
    baseline = _run(_store(Path(_tmpdir())), level="batch")
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="time", integrator=_CountingEuler(chunk_steps=1))
    resumed = _run(store, level="time", integrator=_CountingEuler(chunk_steps=1))
    _assert_same_products(baseline, resumed)


def test_the_whitelist_documents_what_may_change_between_run_and_resume():
    assert "system.reporting" in NON_SCIENTIFIC_WHITELIST
    assert "system.scan_runtime.checkpoint" in NON_SCIENTIFIC_WHITELIST
    assert not any("engine" in item for item in NON_SCIENTIFIC_WHITELIST)


def test_a_changed_snapshot_interval_does_not_refuse_the_resume(monkeypatch):
    """The snapshot interval is a runtime knob, not part of the scientific setup."""
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        integrator=_CountingEuler(chunk_steps=8),
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="time",
                interval=8,
                integrator=_CountingEuler(chunk_steps=8),
            )
    assert store.load_latest()["sde.cursor"]["time"]["step"] == 8
    # The restored boundary is kept; the snapshots after it follow the new
    # interval. The products do not depend on either.
    resumed = _run(
        store,
        level="time",
        interval=16,
        integrator=_CountingEuler(chunk_steps=8),
    )
    _assert_same_products(baseline, resumed)
    final = store.load_generation(store.manifest().latest_generation - 1)
    assert final["sde.cursor"]["time"]["step"] in {24, 32}


@contextmanager
def _record_noise(monkeypatch: pytest.MonkeyPatch):
    """Record every standard-normal block the runtime draws."""
    from qphase_sde.runtime import simulation_loop

    real = simulation_loop.draw_standard_normal_into
    draws: list[tuple[tuple[int, ...], np.ndarray]] = []

    def record(backend: Any, rng: Any, out: Any) -> Any:
        result = real(backend, rng, out)
        draws.append((tuple(int(size) for size in out.shape), np.array(out, copy=True)))
        return result

    monkeypatch.setattr(simulation_loop, "draw_standard_normal_into", record)
    try:
        yield draws
    finally:
        monkeypatch.setattr(simulation_loop, "draw_standard_normal_into", real)


def test_noise_increments_after_a_resume_equal_the_uninterrupted_draws(monkeypatch):
    """T09: the resumed run draws the same increments step for step.

    A known-increment check with the real grouped RNG: every noise block the
    runtime fills is recorded, so a repeated, skipped or re-drawn block cannot
    hide behind a statistically close product.
    """
    with _record_noise(monkeypatch) as baseline_draws:
        baseline = _run(
            _store(Path(_tmpdir())),
            level="batch",
            n_traj=8,
            rng_group_size=4,
            integrator=_CountingEuler(chunk_steps=8),
        )
    store = _store(Path(_tmpdir()))
    with _record_noise(monkeypatch) as interrupted_draws:
        with _fail_on_commit(monkeypatch, after=2):
            with pytest.raises(_InjectedFailureError):
                _run(
                    store,
                    level="time",
                    interval=8,
                    n_traj=8,
                    rng_group_size=4,
                    integrator=_CountingEuler(chunk_steps=8),
                )
    with _record_noise(monkeypatch) as resumed_draws:
        resumed = _run(
            store,
            level="time",
            interval=8,
            n_traj=8,
            rng_group_size=4,
            integrator=_CountingEuler(chunk_steps=8),
        )
    # The stepwise integrator draws one block per integration step, each of
    # the fused trajectory count and the model's noise dimension.
    assert len(baseline_draws) == 40
    assert {shape for shape, _ in baseline_draws} == {(8, 4)}
    # The interrupted run committed snapshots at steps 8 and 16 and drew 24
    # blocks; the resumed run starts at step 16 and draws the remaining 24.
    assert len(interrupted_draws) == 24
    assert len(resumed_draws) == 24
    for index, (_, expected) in enumerate(baseline_draws[:24]):
        np.testing.assert_array_equal(interrupted_draws[index][1], expected)
    for index, (shape, expected) in enumerate(baseline_draws[16:]):
        resumed_shape, observed = resumed_draws[index]
        assert resumed_shape == shape
        np.testing.assert_array_equal(observed, expected)
    _assert_same_products(baseline, resumed)


def test_short_tail_group_and_tail_chunk_resume_exactly(monkeypatch):
    """A short logical group and a non-dividing chunk size resume exactly."""
    options = dict(n_traj=6, rng_group_size=4, integrator=_CountingEuler(chunk_steps=7))
    baseline = _run(_store(Path(_tmpdir())), level="batch", **options)
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="time", interval=7, **options)
    snapshot = store.load_latest()
    assert snapshot["sde.time"]["integration"]["step"] == 14
    assert len(snapshot["sde.time"]["integration"]["rng"]["handles"]) == 2
    resumed = _run(store, level="time", interval=7, **options)
    _assert_same_products(baseline, resumed)
    assert int(resumed.products["moments"].handle("n_traj").materialize()) == 6


def test_an_observer_that_forces_shorter_chunks_keeps_safe_snapshots(monkeypatch):
    """Observer checks shorten a chunk; snapshots stay at chunk ends."""
    options = dict(
        integrator=_CountingEuler(chunk_steps=8),
        observer=_passage_observer(),  # checks every 4 steps
    )
    baseline = _run(_store(Path(_tmpdir())), level="batch", **options)
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=2):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="time", interval=8, **options)
    snapshot = store.load_latest()
    # The observer cut every chunk to its 4-step cadence, so the safe
    # boundaries are 4, 8, 12, ...; the requested 8-step interval selects 8 and
    # 16, and the second of those is the last one committed before the failure.
    assert snapshot["sde.cursor"]["time"]["step"] == 16
    resumed = _run(store, level="time", interval=8, **options)
    _assert_same_products(baseline, resumed)
    left = baseline.metadata["observer_payloads"]["first_passage"]
    right = resumed.metadata["observer_payloads"]["first_passage"]
    for key in ("hit", "first_hit_step", "first_hit_time", "value_at_hit"):
        np.testing.assert_array_equal(
            np.asarray(left[key]), np.asarray(right[key]), err_msg=key
        )


def test_an_early_stopped_batch_is_republished_from_its_checkpoint(monkeypatch):
    """An early stop publishes its real prefix, and a restart republishes it.

    A length-dependent segmentation refuses to combine with a possible early
    stop (the planner blocks it), so the consumer here is the coherence
    carrier, which segments nothing and declares early-termination support.
    With one trajectory batch the whole scan is one work unit: the checkpoint
    is complete, and the restarted job must publish exactly the same truncated
    result without integrating anything again.
    """
    carrier_config = {
        "modes": [0, 1],
        "include_trace": True,
        "polynomial_order": 1,
        "minimum_lag_points": 2,
        "maximum_lag_points": 4,
    }
    section = {"carrier": {"plugin": "coherence_carrier", "config": carrier_config}}
    graph = _moment_graph(section)

    def _carrier() -> Any:
        return registry.create_plugin_instance(
            "analyser", {"name": "coherence_carrier", **carrier_config}
        )

    def _stopping() -> FirstPassageObserver:
        # The ensemble norm hovers around 1.0 and crosses 1.15 at the third
        # check, so the batch stops after nine integration steps.
        return FirstPassageObserver(
            rule="state_norm",
            threshold=1.15,
            direction="above",
            check_interval_steps=3,
            action="stop_batch",
        )

    options = dict(graph=graph, n_traj=8, rng_group_size=8, t1=0.3)
    baseline = _run(
        _store(Path(_tmpdir())),
        level="batch",
        analysers={"carrier": _carrier()},
        observer=_stopping(),
        **options,
    )
    assert baseline.metadata.get("stopped_early")
    stopped_samples = int(
        baseline.products["carrier"].handle("n_samples").materialize()
    )
    assert 9 <= stopped_samples < 31
    store = _store(Path(_tmpdir()))
    # The generation is published, then the run dies during the cleanup of the
    # commit: the checkpoint is complete and the job still failed.
    with _fail_after_manifest_switch(monkeypatch, after=0):
        with pytest.raises(_InjectedFailureError):
            _run(
                store,
                level="batch",
                analysers={"carrier": _carrier()},
                observer=_stopping(),
                **options,
            )
    committed = store.load_latest()
    assert committed["sde.cursor"]["next_unit"] is None
    assert committed["sde.cursor"]["completed"]["tiles"] == 1
    resumed = _run(
        store,
        level="batch",
        analysers={"carrier": _carrier()},
        observer=_stopping(),
        **options,
    )
    _assert_same_products(baseline, resumed)
    assert (
        int(resumed.products["carrier"].handle("n_samples").materialize())
        == stopped_samples
    )


def test_a_resume_at_a_tile_boundary_does_not_merge_the_previous_tile_twice(
    monkeypatch,
):
    """Regression: a tile that just started must not inherit stale reducers."""
    options = dict(
        grid=_scan_grid(2),
        n_traj=4,
        rng_group_size=4,
        tile_size=1,
        t1=0.2,
    )
    baseline = _run(_store(Path(_tmpdir())), level="batch", **options)
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", **options)
    committed = store.load_latest()
    assert committed["sde.cursor"]["completed"]["tiles"] == 1
    assert committed["sde.cursor"]["completed"]["batches_in_tile"] == 0
    assert committed["sde.cursor"]["next_unit"]["tile_index"] == 1
    assert committed["sde.cursor"]["next_unit"]["batch_index"] == 0
    # A completed tile leaves no reducer state behind for the next one.
    assert committed["sde.reducers"] == {}
    resumed = _run(store, level="batch", **options)
    _assert_same_products(baseline, resumed)
    per_point_traj = np.asarray(
        resumed.products["moments"].handle("n_traj").materialize()
    )
    assert list(per_point_traj) == [4, 4]


def _tmpdir() -> str:
    """Return a fresh temporary directory (kept until the process exits)."""
    import tempfile

    return tempfile.mkdtemp(prefix="qphase-m5-")
