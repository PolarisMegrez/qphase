"""The delayed field-product observables: one evaluation, three references.

The ``multitime_observable`` transform and the ``trajectory_statistics``
reduction share :mod:`qphase_sde.numerics.multitime`. Every test therefore
compares them against an *independent* full-record NumPy expression of the same
request, never against each other alone (§15.1):

``_reference`` implements the anchor convention of §5.2 directly — anchor ``n``
reads the samples ``n .. n + L`` of the recorded modes, conjugates the factors
that ask for it, multiplies them, projects, scales and sums the terms.

M4 moved the two project-level readouts plugins into the SDE package. The
materialized cases of ``tests/readouts/test_multitime.py`` are kept here with
their original expectations, the delayed-anchor matrix of T04 is added on top,
and both equivalent graph paths of §7.2 are checked on the same record.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase.data import ExternalInputBinding, GraphEdge, ProductGraph, ProductNode
from qphase_sde.analyser.multitime_observable import MultitimeObservableAnalyser
from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser
from qphase_sde.contracts.streaming import (
    ChunkHistory,
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
)
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.planning.streaming import typed_time_scope
from qphase_sde.result import trajectory_product
from qphase_sde.state import TrajectorySet

BE = NumpyBackend()

#: Channel definitions of the migrated readout tests: a lag-2 correlation, an
#: instantaneous power, a one-step difference (two terms with opposite signs)
#: and a lag-2 phase. Maximum lag over all terms: 2.
OBS: dict[str, list[dict]] = {
    "correlation": [
        dict(
            factors=[dict(mode=2, conjugate=True), dict(mode=0, lag=2)],
            part="imag",
        )
    ],
    "power": [dict(factors=[dict(mode=0), dict(mode=0, conjugate=True)])],
    "gain": [
        dict(factors=[dict(mode=2, lag=1)]),
        dict(factors=[dict(mode=2)], scale=-1),
    ],
    "phase": [
        dict(
            factors=[dict(mode=2, lag=2), dict(mode=2, conjugate=True)],
            part="angle",
        )
    ],
}


def values() -> np.ndarray:
    """Return the fixed complex record of the migrated readout tests."""
    rng = np.random.default_rng(126)
    return rng.normal(size=(7, 21, 2)) + 1j * rng.normal(size=(7, 21, 2))


def product(x: np.ndarray, *, recorded=(2, 0), t0: float = 2.0, dt: float = 0.1):
    return trajectory_product(
        TrajectorySet(x, t0=t0, dt=dt, meta={"mode_indices": list(recorded)}),
        scan_size=None,
        n_traj_per_point=None,
    )


def get(product_, key: str) -> np.ndarray:
    return np.asarray(product_.handle(key).materialize())


def analyse(analyser, product_, source: str, label: str = "test"):
    """Run one analyser on one typed product."""
    return analyser.execute({source: product_}, backend=BE, label=label)[label]


def _reference(
    x: np.ndarray,
    specs: Mapping[str, Sequence[Mapping]],
    recorded: Sequence[int],
) -> np.ndarray:
    """Independent NumPy expression of every channel over the valid anchors."""
    lags = [
        int(factor.get("lag", 0))
        for terms in specs.values()
        for term in terms
        for factor in term["factors"]
    ]
    lag = max(lags) if lags else 0
    n_anchor = int(x.shape[1]) - lag
    columns = {int(mode): column for column, mode in enumerate(recorded)}
    out = np.zeros((int(x.shape[0]), n_anchor, len(specs)), dtype=np.float64)
    for index, terms in enumerate(specs.values()):
        for term in terms:
            value = None
            for factor in term["factors"]:
                offset = int(factor.get("lag", 0))
                sample = x[
                    :,
                    offset : offset + n_anchor,
                    columns[int(factor["mode"])],
                ]
                if factor.get("conjugate", False):
                    sample = sample.conj()
                value = sample if value is None else value * sample
            part = term.get("part", "real")
            projected = {
                "real": value.real,
                "imag": value.imag,
                "abs": np.abs(value),
                "angle": np.angle(value),
            }[part]
            out[..., index] += float(term.get("scale", 1.0)) * projected
    return out


class _RuntimeHistory:
    """The bounded history window the runtime would own for one consumer.

    Capacity ``H = L + 1`` (M3d): the last ``L`` samples plus the tail state.
    Rebuilt here independently of ``runtime.streaming`` so a direct consumer
    test sees the same geometry the scheduler hands it.
    """

    def __init__(self, capacity: int, modes: tuple[int, ...]) -> None:
        self.capacity = max(1, int(capacity))
        self.modes = tuple(modes)
        self.storage: np.ndarray | None = None
        self.count = 0
        self.start = 0
        self.stop = 0
        self.t0 = 0.0
        self.dt = 0.0

    def window(self, start: int, dt: float) -> ChunkHistory | None:
        if self.count <= 0 or self.stop != int(start) or self.dt != float(dt):
            return None
        assert self.storage is not None
        return ChunkHistory(
            samples=self.storage[:, : self.count, :],
            modes=self.modes,
            sample_start=self.start,
            sample_stop=self.stop,
            t0=self.t0,
            dt=self.dt,
        )

    def append(
        self,
        samples: np.ndarray,
        *,
        start: int,
        stop: int,
        t0: float,
        dt: float,
    ) -> None:
        n_new = int(stop) - int(start)
        if n_new <= 0:
            return
        self.dt = float(dt)
        if self.storage is None:
            self.storage = np.zeros(
                (samples.shape[0], self.capacity, samples.shape[2]),
                dtype=samples.dtype,
            )
        storage = self.storage
        if n_new >= self.capacity:
            storage[...] = samples[:, n_new - self.capacity : n_new, :]
            self.count = self.capacity
            self.start = int(stop) - self.capacity
            self.stop = int(stop)
            self.t0 = float(t0) - (int(start) - self.start) * float(dt)
            return
        keep = min(self.count, self.capacity - n_new)
        if keep:
            storage[:, :keep, :] = storage[:, self.count - keep : self.count, :].copy()
        storage[:, keep : keep + n_new, :] = samples
        self.count = keep + n_new
        self.start = int(start) - keep
        self.stop = int(stop)
        self.t0 = float(t0) - keep * float(dt)


def _chunking(n: int, sizes: Sequence[int]) -> list[tuple[int, int]]:
    """Cut ``[0, n)`` into the repeated chunk sizes of ``sizes``."""
    ranges: list[tuple[int, int]] = []
    start = 0
    index = 0
    while start < n:
        step = int(sizes[index % len(sizes)])
        stop = min(n, start + step)
        ranges.append((start, stop))
        start = stop
        index += 1
    return ranges


def _assert_one_anchor_grid(ranges: Sequence[tuple[int, int]], n_anchor: int) -> None:
    """Assert the delivered anchor ranges tile ``[0, n_anchor)`` exactly once."""
    covered = 0
    for start, stop in ranges:
        assert int(start) == covered, (
            f"anchor range [{start}, {stop}) does not continue at {covered}"
        )
        assert stop > start
        covered = int(stop)
    assert covered == int(n_anchor), (
        f"the stream emitted {covered} anchors where {n_anchor} are legal"
    )


def _stream_transform(
    analyser: MultitimeObservableAnalyser,
    data: np.ndarray,
    *,
    chunking: Sequence[tuple[int, int]],
    recorded: Sequence[int],
    dt: float = 0.1,
    t0: float = 2.0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Drive the transform consumer directly and collect its anchors.

    Returns the concatenated channel values in anchor order together with the
    delivered anchor ranges, so a test can prove that every legal anchor was
    emitted exactly once.
    """
    consumer = analyser.time_consumer()
    modes = tuple(int(mode) for mode in recorded)
    lag = int(consumer.capabilities().max_lookahead_samples)
    schema = TimeConsumerSchema(
        label="multitime_observable",
        modes=modes,
        dtype=str(data.dtype),
        n_traj=int(data.shape[0]),
        dt=dt,
        t0=t0,
        planned_samples=int(data.shape[1]),
        point_index=0,
        history_samples=lag + 1,
    )
    state = consumer.prepare(schema, None, BE)
    context = TimeConsumerContext(backend=BE, label="multitime_observable")
    history = _RuntimeHistory(lag + 1, modes) if lag > 0 else None
    collected: list[np.ndarray] = []
    ranges: list[tuple[int, int]] = []
    sequence = 0
    for start, stop in chunking:
        samples = data[:, start:stop, :]
        chunk = TimeChunk(
            samples=samples,
            modes=modes,
            sample_start=int(start),
            sample_stop=int(stop),
            t0=t0 + int(start) * dt,
            dt=dt,
            valid_length=int(stop) - int(start),
            end=TimeChunkEnd(
                final=stop >= data.shape[1],
                steps_completed=int(stop),
                total_steps=int(data.shape[1]),
                valid_samples=int(stop),
            ),
            sequence=sequence,
            point_index=0,
            step_range=(int(start), int(stop)),
            history=None if history is None else history.window(int(start), dt),
        )
        sequence += 1
        view = consumer.consume(chunk, state, context)
        if view is not None:
            assert isinstance(view, TimeChunk)
            assert view.sample_start == (ranges[-1][1] if ranges else 0), (
                "anchors must be emitted in one contiguous grid"
            )
            ranges.append((int(view.sample_start), int(view.sample_stop)))
            collected.append(np.asarray(view.samples))
            assert view.sample_stop <= int(view.sample_start) + int(
                view.samples.shape[1]
            )
            assert float(view.dt) == dt
            assert view.t0 == pytest.approx(t0 + int(view.sample_start) * dt)
        if history is not None:
            history.append(samples, start=start, stop=stop, t0=chunk.t0, dt=dt)
    assert consumer.finalize(state, TimeChunkEnd(final=True)) is None
    values = (
        np.concatenate(collected, axis=1)
        if collected
        else np.zeros((int(data.shape[0]), 0, len(analyser.channel_names())))
    )
    return values, ranges


# ---------------------------------------------------------------------------
# The migrated materialized readout tests
# ---------------------------------------------------------------------------


def test_multitime_matches_the_independent_record_expression():
    """The migrated readout example: channels, endpoints and both reductions."""
    x = values()
    y = analyse(
        MultitimeObservableAnalyser(observables=OBS, time_chunk_samples=3),
        product(x),
        "trajectories",
    )
    expected = _reference(x, OBS, (2, 0))
    np.testing.assert_allclose(get(y, "value"), expected)
    np.testing.assert_array_equal(get(y, "valid_length"), 19)
    assert y.attributes["channel_names"] == list(OBS)
    assert y.attributes["channel_units"] == ["1"] * len(OBS)
    for result in [
        analyse(
            TrajectoryStatisticsAnalyser(
                channels=list(OBS), time_blocks=4, covariance=True
            ),
            y,
            "signal",
        ),
        analyse(
            TrajectoryStatisticsAnalyser(
                observables=OBS,
                time_blocks=4,
                covariance=True,
                time_chunk_samples=2,
            ),
            product(x),
            "trajectories",
        ),
    ]:
        np.testing.assert_allclose(
            get(result, "per_trajectory_sum"), expected.sum(axis=1), atol=1e-12
        )
        np.testing.assert_allclose(
            get(result, "per_trajectory_integral"),
            0.1 * expected.sum(axis=1),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            get(result, "time_covariance"), [np.cov(v.T, ddof=0) for v in expected]
        )
        np.testing.assert_allclose(
            get(result, "ensemble_covariance"), np.cov(expected.mean(axis=1).T)
        )
        np.testing.assert_allclose(
            get(result, "block_mean")[:, 0], expected[:, :4].mean(axis=1)
        )


def test_batches_merge_and_recompute_the_ensemble_moments():
    """Trajectory batches are merged by trajectory order, then recomputed."""
    x = values()
    analyser = TrajectoryStatisticsAnalyser(
        observables=OBS, time_chunk_samples=5, covariance=True
    )
    reference = analyse(analyser, product(x), "trajectories")
    first = analyser.create_result_accumulator()
    first.consume_product(analyse(analyser, product(x[:2]), "trajectories"))
    resumed = analyser.create_result_accumulator()
    resumed.restore(first.checkpoint())
    last = analyser.create_result_accumulator()
    last.consume_product(analyse(analyser, product(x[2:]), "trajectories"))
    resumed.merge(last)
    merged = resumed.finalize_product("test")["test"]
    for variable in reference.variables:
        np.testing.assert_allclose(
            get(merged, variable.name), get(reference, variable.name), atol=1e-12
        )


def test_invalid_requests_and_configurations_fail():
    """T02: a bad record or a bad request fails before any evaluation."""
    with pytest.raises(ValueError, match="lag"):
        analyse(
            MultitimeObservableAnalyser(observables=OBS),
            product(values()[:, :2]),
            "trajectories",
        )
    with pytest.raises(ValueError, match="carries no column"):
        analyse(
            TrajectoryStatisticsAnalyser(
                observables={"bad": [{"factors": [{"mode": 1}]}]}
            ),
            product(values()),
            "trajectories",
        )
    with pytest.raises(ValueError):
        MultitimeObservableAnalyser(observables={})
    with pytest.raises(ValueError, match="no term"):
        MultitimeObservableAnalyser(observables={"bad": []})
    with pytest.raises(ValueError, match="must not be blank"):
        MultitimeObservableAnalyser(observables={" ": [{"factors": [{"mode": 0}]}]})
    with pytest.raises(ValueError, match="units"):
        MultitimeObservableAnalyser(
            observables={"a": [{"factors": [{"mode": 0}]}]}, units=""
        )
    with pytest.raises(ValueError):
        MultitimeObservableAnalyser(
            observables={"a": [{"factors": [{"mode": 0, "lag": -1}]}]}
        )
    with pytest.raises(ValueError):
        MultitimeObservableAnalyser(
            observables={"a": [{"factors": [{"mode": 0}], "scale": float("nan")}]}
        )
    with pytest.raises(ValueError):
        MultitimeObservableAnalyser(observables={"a": [{"factors": []}]})
    with pytest.raises(ValueError):
        MultitimeObservableAnalyser(
            observables={"a": [{"factors": [{"mode": 0}], "surprise": 1}]}
        )
    with pytest.raises(ValueError, match="not both"):
        TrajectoryStatisticsAnalyser(observables=OBS, channels=list(OBS))
    with pytest.raises(ValueError, match="not both"):
        TrajectoryStatisticsAnalyser()
    with pytest.raises(ValueError, match="duplicate"):
        TrajectoryStatisticsAnalyser(channels=["a", "a"])


def test_scan_and_grid():
    """A scan keeps one anchor grid per point and both paths agree there."""
    x = values()[:6]
    series = trajectory_product(
        TrajectorySet(x, t0=2.0, dt=0.1, meta={"mode_indices": [2, 0]}),
        scan_size=2,
        n_traj_per_point=3,
    )
    y = analyse(MultitimeObservableAnalyser(observables=OBS), series, "trajectories")
    np.testing.assert_array_equal(get(y, "valid_length"), np.full((2, 3), 19))
    result = analyse(TrajectoryStatisticsAnalyser(channels=list(OBS)), y, "signal")
    reference = analyse(
        TrajectoryStatisticsAnalyser(observables=OBS), series, "trajectories"
    )
    np.testing.assert_allclose(
        get(result, "per_trajectory_sum"), get(reference, "per_trajectory_sum")
    )
    assert get(reference, "per_trajectory_sum").shape == (2, 3, 4)


def test_checkpoint_grid_mismatch():
    """A batch row from another time grid cannot be merged."""
    analyser = TrajectoryStatisticsAnalyser(observables=OBS)
    accumulator = analyser.create_result_accumulator()
    accumulator.consume_product(analyse(analyser, product(values()), "trajectories"))
    with pytest.raises(ValueError, match="grid"):
        accumulator.consume_product(
            analyse(analyser, product(values()[:, :-1]), "trajectories")
        )


# ---------------------------------------------------------------------------
# T04: the delayed anchor grid under every chunking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sizes",
    [(1,), (2,), (7,), (3, 5, 2), (4, 1, 13), (11, 2)],
    ids=["1", "2", "prime", "mixed", "irregular", "long"],
)
def test_every_legal_anchor_is_emitted_exactly_once(sizes):
    """T04: any chunking emits the same anchor grid once, in order."""
    data = _random_record(n_traj=3, n_time=23, n_modes=3)
    analyser = MultitimeObservableAnalyser(observables=OBS)
    streamed, ranges = _stream_transform(
        analyser,
        data,
        chunking=_chunking(23, sizes),
        recorded=(0, 1, 2),
    )
    expected = _reference(data, OBS, (0, 1, 2))
    _assert_one_anchor_grid(ranges, 21)
    np.testing.assert_allclose(streamed, expected, rtol=1e-13, atol=1e-14)
    materialized = analyse(analyser, product(data, recorded=(0, 1, 2)), "trajectories")
    np.testing.assert_array_equal(get(materialized, "value"), expected)
    assert get(materialized, "value").shape == streamed.shape


def test_a_chunk_larger_than_the_record_and_an_empty_chunk_are_legal():
    """An empty chunk contributes nothing; one big chunk emits every anchor."""
    data = _random_record(n_traj=2, n_time=9, n_modes=3)
    analyser = MultitimeObservableAnalyser(observables=OBS)
    expected = _reference(data, OBS, (0, 1, 2))
    big, ranges = _stream_transform(
        analyser, data, chunking=[(0, 9)], recorded=(0, 1, 2)
    )
    assert ranges == [(0, 7)]
    np.testing.assert_allclose(big, expected, rtol=1e-13, atol=1e-14)
    with_empty, empty_ranges = _stream_transform(
        analyser,
        data,
        chunking=[(0, 0), (0, 3), (3, 3), (3, 9), (9, 9)],
        recorded=(0, 1, 2),
    )
    _assert_one_anchor_grid(empty_ranges, 7)
    np.testing.assert_allclose(with_empty, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("lag", [0, 1, 3])
@pytest.mark.parametrize("chunk", [1, 2, 5, 40])
def test_the_shared_maximum_lag_fixes_one_anchor_grid(lag, chunk):
    """T04: L = 0/1/3 with a chunk smaller, equal to or larger than L."""
    observables = {
        "left": [dict(factors=[dict(mode=0, conjugate=True), dict(mode=1)])],
        "shifted": [
            dict(factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=lag)]),
        ],
        "others": [dict(factors=[dict(mode=2, lag=max(lag, 1))])],
    }
    n_time = 12
    shared = max(lag, 1)
    data = _random_record(n_traj=2, n_time=n_time, n_modes=3)
    analyser = MultitimeObservableAnalyser(observables=observables)
    values_out, ranges = _stream_transform(
        analyser,
        data,
        chunking=_chunking(n_time, (chunk,)),
        recorded=(0, 1, 2),
    )
    expected = _reference(data, observables, (0, 1, 2))
    _assert_one_anchor_grid(ranges, n_time - shared)
    np.testing.assert_allclose(values_out, expected, rtol=1e-13, atol=1e-14)


def test_a_lag_equal_to_the_record_emits_no_anchor_and_fails_clearly():
    """A record of ``L`` samples completes no anchor: the transform refuses."""
    data = _random_record(n_traj=2, n_time=3, n_modes=3)
    analyser = MultitimeObservableAnalyser(
        observables={"lag3": [{"factors": [{"mode": 0, "lag": 3}]}]}
    )
    with pytest.raises(ValueError, match="lag 3 must be smaller"):
        analyse(analyser, product(data, recorded=(0, 1, 2)), "trajectories")
    values_out, ranges = _stream_transform(
        analyser, data, chunking=[(0, 3)], recorded=(0, 1, 2)
    )
    assert ranges == []
    assert values_out.shape[1] == 0


def test_the_planner_refuses_an_anchor_lag_that_leaves_no_anchor():
    """The same limit is a planning blocker, not a mid-run surprise."""
    analyser = MultitimeObservableAnalyser(
        observables={"lag3": [{"factors": [{"mode": 0, "lag": 3}]}]}
    )
    graph = _single_node_graph(analyser, "laggy")
    scope = typed_time_scope(
        graph,
        {"laggy": analyser},
        analysis_stride=1,
        sample_dt=0.01,
        record_modes=(0, 1, 2),
        record_dtype="complex128",
        n_traj=2,
        sample_t0=0.0,
        planned_samples=3,
    )
    codes = [blocker.code for blocker in scope.blockers]
    assert "invalid_transform_sample_lag" in codes
    phase = scope.node_phase("analyser.laggy")
    assert phase is not None and phase.phase == "chunk"
    assert phase.anchor_lag_samples == 3


# ---------------------------------------------------------------------------
# §7.2: the two equivalent paths, on one record, streamed and materialized
# ---------------------------------------------------------------------------


class _Growth:
    """Complex drift model of three coupled modes."""

    name = "multitime_growth"
    n_modes = 3
    noise_dim = 6
    noise_basis = "real"
    params: dict[str, object] = {}

    def drift(self, y, t, params):
        del t, params
        return 0.3 * y + 1j * y[:, ::-1]

    def diffusion(self, y, t, params):
        del t, params
        noise = np.zeros(y.shape[:-1] + (self.n_modes, self.noise_dim), dtype=y.dtype)
        for mode in range(self.n_modes):
            noise[..., mode, mode] = 0.2
        return noise


class _CountingEuler(EulerMaruyama):
    def __init__(self, chunk_steps: int | None = None):
        super().__init__()
        if chunk_steps is not None:
            self.config = SimpleNamespace(chunk_steps=int(chunk_steps))


def _two_node_graph(
    downstream_label: str = "stats", *, publish: Sequence[str] = ()
) -> ProductGraph:
    transform = MultitimeObservableAnalyser(observables=OBS)
    stats = TrajectoryStatisticsAnalyser(channels=list(OBS), time_blocks=4)
    nodes = [
        ProductNode(
            node_id="analyser.multitime",
            producer=f"analyser:{transform.name}",
            requirements=transform.input_requirements(),
            outputs=list(transform.output_specs(label="multitime")),
            publish_outputs=list(publish),
        ),
        ProductNode(
            node_id=f"analyser.{downstream_label}",
            producer=f"analyser:{stats.name}",
            requirements=stats.input_requirements(),
            outputs=list(stats.output_specs(label=downstream_label)),
        ),
    ]
    return ProductGraph(
        nodes=nodes,
        edges=[
            GraphEdge(
                producer="analyser.multitime",
                product="multitime",
                consumer=f"analyser.{downstream_label}",
                requirement="signal",
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.multitime",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _direct_graph(label: str = "stats") -> ProductGraph:
    stats = TrajectoryStatisticsAnalyser(observables=OBS, time_blocks=4)
    return ProductGraph(
        nodes=[
            ProductNode(
                node_id=f"analyser.{label}",
                producer=f"analyser:{stats.name}",
                requirements=stats.input_requirements(),
                outputs=list(stats.output_specs(label=label)),
            )
        ],
        edges=[],
        external_inputs=[
            ExternalInputBinding(
                consumer=f"analyser.{label}",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _single_node_graph(analyser, label: str) -> ProductGraph:
    return ProductGraph(
        nodes=[
            ProductNode(
                node_id=f"analyser.{label}",
                producer=f"analyser:{analyser.name}",
                requirements=analyser.input_requirements(),
                outputs=list(analyser.output_specs(label=label)),
            )
        ],
        edges=[],
        external_inputs=[
            ExternalInputBinding(
                consumer=f"analyser.{label}",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _run_job(
    *,
    streaming: str,
    analysers: Mapping[str, object],
    graph: ProductGraph,
    **config,
):
    base = dict(
        t0=0.0,
        t1=0.3,
        dt=0.01,
        n_traj=4,
        seed=17,
        ic=[[0.7 - 0.2j, -0.4 + 0.6j, 0.3 + 0.9j]],
        rng_group_size=4,
        trajectory_output=None,
        time_streaming=streaming,
    )
    base.update(config)
    engine = Engine(
        config=EngineConfig(**base),
        plugins={
            "backend": NumpyBackend(),
            "integrator": _CountingEuler(chunk_steps=7),
            "model": _Growth(),
            "analyser": dict(analysers),
        },
        product_graph=graph,
    )
    return engine.run(
        context=SimpleNamespace(
            parameter_grid=None,
            product_graph=graph,
            progress=None,
            cancellation=None,
            metadata={},
        )
    )


STATISTIC_VARIABLES = (
    "per_trajectory_sum",
    "per_trajectory_mean",
    "per_trajectory_integral",
    "block_mean",
    "block_count",
    "ensemble_mean",
    "ensemble_sem",
    "n_samples",
    "dt",
    "t0",
    "n_traj",
)


def test_both_equivalent_paths_agree_with_the_independent_record_expression():
    """§7.2: transform-then-reduce equals direct reduction and the record."""
    dt = 0.01
    transform_path = _run_job(
        streaming="required",
        analysers={
            "multitime": MultitimeObservableAnalyser(observables=OBS),
            "stats": TrajectoryStatisticsAnalyser(
                channels=list(OBS), time_blocks=4, covariance=True
            ),
        },
        graph=_two_node_graph(),
        dt=dt,
        t1=0.3,
    )
    direct_path = _run_job(
        streaming="required",
        analysers={
            "stats": TrajectoryStatisticsAnalyser(
                observables=OBS, time_blocks=4, covariance=True
            )
        },
        graph=_direct_graph(),
        dt=dt,
        t1=0.3,
    )
    for bundle in (transform_path, direct_path):
        plan = bundle.metadata["execution_plan"]
        assert plan["time_streaming_resolved"] == "time_streamed"
        assert "multitime" not in bundle.products
    # 31 samples, shared maximum lag 2 -> 29 anchors.
    assert int(transform_path.products["stats"].handle("n_samples").materialize()) == 29
    assert int(direct_path.products["stats"].handle("n_samples").materialize()) == 29
    for name in STATISTIC_VARIABLES + ("time_covariance", "ensemble_covariance"):
        np.testing.assert_allclose(
            get(transform_path.products["stats"], name),
            get(direct_path.products["stats"], name),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )
    # The reference record is the same integration (same seed, same calls): the
    # anchor values are recomputed from the published transform product of the
    # materialized path and from the independent NumPy expression.
    materialized = _run_job(
        streaming="off",
        analysers={
            "multitime": MultitimeObservableAnalyser(observables=OBS),
            "stats": TrajectoryStatisticsAnalyser(
                channels=list(OBS), time_blocks=4, covariance=True
            ),
        },
        graph=_two_node_graph(publish=["multitime"]),
        dt=dt,
        t1=0.3,
    )
    for name in STATISTIC_VARIABLES + ("time_covariance", "ensemble_covariance"):
        np.testing.assert_allclose(
            get(transform_path.products["stats"], name),
            get(materialized.products["stats"], name),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )
    np.testing.assert_allclose(
        get(materialized.products["stats"], "per_trajectory_sum"),
        get(direct_path.products["stats"], "per_trajectory_sum"),
        rtol=1e-12,
        atol=1e-14,
    )
    # Complex direction is not lost: the imaginary channels carry a real signal.
    values_ = np.asarray(
        materialized.products["multitime"].handle("value").materialize()
    )
    names = materialized.products["multitime"].attributes["channel_names"]
    assert names == list(OBS)
    imaginary = values_[:, :, names.index("correlation")]
    assert float(np.max(np.abs(imaginary))) > 1e-3
    total = get(materialized.products["stats"], "per_trajectory_sum")
    np.testing.assert_allclose(
        total,
        values_.sum(axis=1),
        rtol=1e-12,
        atol=1e-12,
    )


def test_a_published_transform_output_is_not_swallowed_by_the_reduction():
    """§7.2: publishing the intermediate series stays a hard requirement.

    The streamed plan has no incremental writer, so publishing the transform's
    own output is a planning blocker; ``auto`` falls back to the materialized
    path and the published series really is in the bundle next to the merged
    statistics — the direct reduction never silently replaces it.
    """
    graph = _two_node_graph(publish=["multitime"])
    from qphase_sde.planning import SDEMemoryPlanningError

    with pytest.raises(SDEMemoryPlanningError, match="incremental writer"):
        _run_job(
            streaming="required",
            analysers={
                "multitime": MultitimeObservableAnalyser(observables=OBS),
                "stats": TrajectoryStatisticsAnalyser(channels=list(OBS)),
            },
            graph=graph,
        )
    fallback = _run_job(
        streaming="auto",
        analysers={
            "multitime": MultitimeObservableAnalyser(observables=OBS),
            "stats": TrajectoryStatisticsAnalyser(channels=list(OBS)),
        },
        graph=graph,
    )
    plan = fallback.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "materialized"
    assert set(plan["streaming_blockers"]) and any(
        "incremental" in reason for reason in plan["streaming_blockers"]
    )
    assert {"multitime", "stats"} <= set(fallback.products)
    assert get(fallback.products["multitime"], "value").shape[1] == 29


# ---------------------------------------------------------------------------
# Fused GPU path of the migrated readout test
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_multitime_fused_and_graph():
    from tests.conftest import cuda_available

    if not cuda_available():
        pytest.skip("CUDA device not available")
    import cupy as cp
    from qphase.backend.cupy_backend import CuPyBackend

    analyser = MultitimeObservableAnalyser(observables=OBS, time_chunk_samples=4)
    x = values()
    device = product(cp.asarray(x))
    be = CuPyBackend()
    y = analyser.execute({"trajectories": device}, backend=be, label="test")["test"]
    np.testing.assert_allclose(
        cp.asnumpy(y.handle("value").materialize()),
        get(analyse(analyser, product(x), "trajectories"), "value"),
    )
    cfg = {"time_blocks": 3, "time_chunk_samples": 4, "covariance": True}
    reference = analyse(
        TrajectoryStatisticsAnalyser(observables=OBS, **cfg),
        product(x),
        "trajectories",
    )
    for stats_analyser, inputs in [
        (
            TrajectoryStatisticsAnalyser(channels=list(OBS), **cfg),
            {"signal": y},
        ),
        (
            TrajectoryStatisticsAnalyser(observables=OBS, **cfg),
            {"trajectories": device},
        ),
    ]:
        out = stats_analyser.execute(inputs, backend=be, label="test")["test"]
        for variable in reference.variables:
            np.testing.assert_allclose(
                get(out, variable.name), get(reference, variable.name), atol=1e-12
            )


def _random_record(*, n_traj: int, n_time: int, n_modes: int) -> np.ndarray:
    """Draw a reproducible complex record with non-zero imaginary parts."""
    rng = np.random.default_rng(20250601 + n_time * 31 + n_modes)
    return rng.normal(size=(n_traj, n_time, n_modes)) + 1j * rng.normal(
        size=(n_traj, n_time, n_modes)
    )


def test_a_checkpointed_transform_continues_exactly_where_it_stopped():
    """checkpoint/restore resumes the anchor grid without a repeat or a gap."""
    data = _random_record(n_traj=2, n_time=13, n_modes=3)
    analyser = MultitimeObservableAnalyser(observables=OBS)
    chunking = _chunking(13, (5,))
    complete, _ = _stream_transform(
        analyser, data, chunking=chunking, recorded=(0, 1, 2)
    )
    consumer = analyser.time_consumer()
    modes = (0, 1, 2)
    schema = TimeConsumerSchema(
        label="multitime_observable",
        modes=modes,
        dtype=str(data.dtype),
        n_traj=2,
        dt=0.1,
        t0=2.0,
        planned_samples=13,
        history_samples=3,
    )
    state = consumer.prepare(schema, None, BE)
    context = TimeConsumerContext(backend=BE, label="multitime_observable")
    history = _RuntimeHistory(3, modes)
    first = chunking[0]
    samples = data[:, first[0] : first[1], :]
    consumer.consume(
        TimeChunk(
            samples=samples,
            modes=modes,
            sample_start=first[0],
            sample_stop=first[1],
            t0=2.0 + first[0] * 0.1,
            dt=0.1,
            valid_length=first[1] - first[0],
            end=TimeChunkEnd(final=False, valid_samples=first[1]),
            sequence=0,
        ),
        state,
        context,
    )
    history.append(samples, start=first[0], stop=first[1], t0=2.0, dt=0.1)
    snapshot = consumer.checkpoint(state)
    resumed = consumer.restore(snapshot, None, BE)
    assert resumed.next_anchor == state.next_anchor
    collected = []
    for start, stop in chunking[1:]:
        samples = data[:, start:stop, :]
        view = consumer.consume(
            TimeChunk(
                samples=samples,
                modes=modes,
                sample_start=start,
                sample_stop=stop,
                t0=2.0 + start * 0.1,
                dt=0.1,
                valid_length=stop - start,
                end=TimeChunkEnd(final=stop >= 13, valid_samples=stop),
                sequence=1,
                history=history.window(start, 0.1),
            ),
            resumed,
            context,
        )
        if view is not None:
            collected.append(np.asarray(view.samples))
        history.append(samples, start=start, stop=stop, t0=2.0 + start * 0.1, dt=0.1)
    # The first chunk [0, 5) completed anchors 0..2 (3 anchors at lag 2); the
    # resumed stream continues at anchor 3 and ends at 11 = 13 - 2 - 2 ... in
    # total the 11 anchors of the 13-sample record, none repeated, none lost.
    assert resumed.next_anchor == 11
    assert state.next_anchor == 3
    tail = np.concatenate(collected, axis=1)
    np.testing.assert_allclose(tail, complete[:, 3:, :], rtol=1e-14, atol=1e-15)
    assert tail.shape[1] + state.next_anchor == complete.shape[1]
