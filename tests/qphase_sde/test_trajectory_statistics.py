"""Per-trajectory, per-segment and ensemble statistics: T05 and T15.

Every statistic is compared against an independent full-record NumPy
expression, and the streaming consumer is driven directly with a synthetic
record cut into several chunkings so that a boundary or segment-splitting error
cannot hide behind a differently seeded ensemble (§15.1).

``tests/readouts/test_graph.py`` is migrated here as well: its engine-level
short end-to-end reference (the closed-form decay ``0.99 ** arange(1, 21)``)
stays, now covering both graph paths of §7.2.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase.data import ExternalInputBinding, GraphEdge, ProductGraph, ProductNode
from qphase_sde.analyser.multitime_observable import MultitimeObservableAnalyser
from qphase_sde.analyser.trajectory_statistics import (
    TrajectoryStatisticsAnalyser,
    block_boundaries,
)
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
)
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama

BE = NumpyBackend()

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


def get(product, key: str) -> np.ndarray:
    return np.asarray(product.handle(key).materialize())


def analyse(analyser, product, source: str, label: str = "test"):
    return analyser.execute({source: product}, backend=BE, label=label)[label]


class _Signal:
    """Minimal sampled-observable product with named real channels."""

    def __init__(self, values: np.ndarray, *, names, t0: float = 0.0, dt: float = 0.5):
        from qphase.data import (
            AxisRole,
            AxisSchema,
            DataKind,
            ProductSchema,
            TimeSeriesDataset,
            VariableSchema,
        )
        from qphase.data.runtime import DictProductBacking, HostArrayHandle

        n_traj, n_time, n_channel = (int(extent) for extent in values.shape)
        value = VariableSchema(
            name="value",
            dtype=np.dtype(values.dtype).str,
            value_domain="real",
            dims=("trajectory", "time", "channel"),
            quantity="sampled_observable",
            units="1",
        )
        valid = VariableSchema(
            name="valid_length",
            dtype="int64",
            value_domain="real",
            dims=("trajectory",),
            quantity="valid_length",
        )
        schema = ProductSchema(
            kind=DataKind.TIME_SERIES,
            axes=[
                AxisSchema(name="trajectory", role=AxisRole.REALIZATION, size=n_traj),
                AxisSchema(
                    name="time",
                    role=AxisRole.COORDINATE,
                    size=n_time,
                    coordinate="regular",
                    start=t0,
                    step=dt,
                    units="time",
                ),
                AxisSchema(name="channel", role=AxisRole.COMPONENT, size=n_channel),
            ],
            variables=[value, valid],
            attributes={"channel_names": list(names)},
        )
        self.dataset = TimeSeriesDataset(
            schema,
            DictProductBacking(
                {
                    "value": HostArrayHandle(values, value, owner="test"),
                    "valid_length": HostArrayHandle(
                        np.full(n_traj, n_time, np.int64), valid, owner="test"
                    ),
                }
            ),
        )


def stream(
    analyser: TrajectoryStatisticsAnalyser,
    *,
    samples: np.ndarray,
    modes: tuple[int, ...],
    chunking,
    names: tuple[str, ...] = (),
    units: tuple[str, ...] = (),
    dtype: str = "float64",
    t0: float = 0.0,
    dt: float = 0.5,
    planned: int | None = None,
):
    """Drive the statistics consumer directly with ordered chunks."""
    consumer = analyser.time_consumer()
    planned_samples = int(samples.shape[1]) if planned is None else int(planned)
    schema = TimeConsumerSchema(
        label="trajectory_statistics",
        modes=tuple(int(mode) for mode in modes),
        dtype=dtype,
        n_traj=int(samples.shape[0]),
        dt=dt,
        t0=t0,
        planned_samples=planned_samples,
        point_index=0,
        statistical_blocks=int(analyser.config.time_blocks),
        channel_names=tuple(names),
        units=tuple(units),
        history_samples=int(consumer.capabilities().max_history_samples) + 1,
    )
    state = consumer.prepare(schema, None, BE)
    context = TimeConsumerContext(backend=BE, label="trajectory_statistics")
    sequence = 0
    for start, stop in chunking:
        if stop <= start:
            continue
        consumer.consume(
            TimeChunk(
                samples=samples[:, start:stop, :],
                modes=tuple(int(mode) for mode in modes),
                sample_start=int(start),
                sample_stop=int(stop),
                t0=t0 + int(start) * dt,
                dt=dt,
                valid_length=int(stop) - int(start),
                end=TimeChunkEnd(
                    final=stop >= samples.shape[1],
                    steps_completed=int(stop),
                    total_steps=int(samples.shape[1]),
                    valid_samples=int(stop),
                ),
                sequence=sequence,
                point_index=0,
                step_range=(int(start), int(stop)),
                channel_names=tuple(names),
                units=tuple(units),
            ),
            state,
            context,
        )
        sequence += 1
    end = TimeChunkEnd(
        final=True,
        steps_completed=int(samples.shape[1]),
        total_steps=int(samples.shape[1]),
        valid_samples=int(samples.shape[1]),
    )
    products = consumer.finalize(state, end)
    return products["trajectory_statistics"], state


def chunks(n: int, sizes) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    index = 0
    while start < n:
        stop = min(n, start + int(sizes[index % len(sizes)]))
        ranges.append((start, stop))
        start = stop
        index += 1
    return ranges


def reference(
    values: np.ndarray,
    *,
    blocks: int,
    t0: float = 0.0,
    dt: float = 0.5,
    covariance: bool = True,
) -> dict[str, np.ndarray]:
    """Independent full-record expression of every statistic (§7.3)."""
    x = np.asarray(values, dtype=np.float64)
    n_traj, n_samples, n_channels = x.shape
    total = x.sum(axis=1)
    mean = total / n_samples
    bounds = block_boundaries(n_samples, blocks)
    block_mean = np.empty((n_traj, blocks, n_channels))
    for block in range(blocks):
        start, stop = int(bounds[block]), int(bounds[block + 1])
        block_mean[:, block, :] = (
            x[:, start:stop, :].mean(axis=1) if stop > start else np.nan
        )
    out: dict[str, np.ndarray] = {
        "per_trajectory_sum": total,
        "per_trajectory_mean": mean,
        "per_trajectory_integral": total * dt,
        "block_mean": block_mean,
        "block_count": np.diff(bounds),
        "ensemble_mean": mean.mean(axis=0),
        "ensemble_sem": (
            mean.std(axis=0, ddof=1) / math.sqrt(n_traj)
            if n_traj > 1
            else np.full(n_channels, np.nan)
        ),
        "n_samples": n_samples,
        "dt": dt,
        "t0": t0,
        "n_traj": n_traj,
    }
    if covariance:
        centered = x - mean[:, None, :]
        out["time_covariance"] = np.einsum("rti,rtj->rij", centered, centered) / (
            n_samples
        )
        spread = mean - mean.mean(axis=0)
        out["ensemble_covariance"] = (
            spread.T @ spread / (n_traj - 1)
            if n_traj > 1
            else np.full((n_channels, n_channels), np.nan)
        )
    return out


def assert_matches(product, expected: dict[str, np.ndarray], *, atol=1e-12, rtol=1e-11):
    for name, value in expected.items():
        np.testing.assert_allclose(
            get(product, name), value, atol=atol, rtol=rtol, equal_nan=True
        )


# ---------------------------------------------------------------------------
# The migrated engine-level reference (tests/readouts/test_graph.py)
# ---------------------------------------------------------------------------


class Decay:
    """One-mode deterministic decay ``y(t) = y0 * (1 - rate * dt) ** n``."""

    name = "test_decay"
    n_modes = 1
    noise_basis = "real"
    noise_dim = 1
    params = {"rate": 1.0}

    def drift(self, y, t, params):
        return -params["rate"] * y

    def diffusion(self, y, t, params):
        return np.zeros(y.shape + (1,))


def _graph(plugins, *, direct: bool = False) -> ProductGraph:
    if direct:
        return ProductGraph(
            nodes=[
                ProductNode(
                    node_id="analyser.summary",
                    producer=f"analyser:{plugins['summary'].name}",
                    requirements=plugins["summary"].input_requirements(),
                    outputs=list(plugins["summary"].output_specs(label="summary")),
                )
            ],
            edges=[],
            external_inputs=[
                ExternalInputBinding(
                    consumer="analyser.summary",
                    requirement="trajectories",
                    source="input",
                    product="trajectories",
                )
            ],
        )
    return ProductGraph(
        nodes=[
            ProductNode(
                node_id=f"analyser.{label}",
                producer=f"analyser:{plugin.name}",
                requirements=plugin.input_requirements(),
                outputs=list(plugin.output_specs(label=label)),
            )
            for label, plugin in plugins.items()
        ],
        edges=[
            GraphEdge(
                producer="analyser.lagged",
                product="lagged",
                consumer="analyser.summary",
                requirement="signal",
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.lagged",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _run(plugins, graph, *, streaming="required", **config):
    base = dict(
        t0=0.0,
        t1=0.2,
        dt=0.01,
        n_traj=8,
        trajectory_batching="required",
        trajectory_batch_size=4,
        rng_group_size=4,
        seed=17,
        ic=[["1.0+0.0j"]],
        trajectory_output=None,
        time_streaming=streaming,
    )
    base.update(config)
    engine = Engine(
        config=EngineConfig(**base),
        plugins={
            "backend": NumpyBackend(),
            "integrator": EulerMaruyama(),
            "model": Decay(),
            "analyser": dict(plugins),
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


@pytest.mark.parametrize("streaming", ["off", "required"])
def test_the_migrated_transient_graph_node_batches_and_closed_form(streaming):
    """The migrated graph test: 2 trajectory batches, closed-form decay."""
    transform = MultitimeObservableAnalyser(
        observables={"lag": [{"factors": [{"mode": 0, "lag": 1}]}]}
    )
    stats = TrajectoryStatisticsAnalyser(channels=["lag"])
    plugins = {"lagged": transform, "summary": stats}
    result = _run(plugins, _graph(plugins), streaming=streaming)
    assert set(result.products) == {"summary"}
    means = get(result.products["summary"], "per_trajectory_mean")
    assert means.shape == (8, 1)
    # 21 samples, lag 1 -> 20 anchors of the analytic geometric sequence.
    np.testing.assert_allclose(means, (0.99 ** np.arange(1, 21)).mean())
    assert int(get(result.products["summary"], "n_samples")) == 20
    assert int(get(result.products["summary"], "n_traj")) == 8
    assert get(result.products["summary"], "block_count").tolist() == [20]


@pytest.mark.parametrize("streaming", ["off", "required"])
def test_the_direct_reduction_path_matches_the_transform_path(streaming):
    """§7.2: reducing the observables directly gives the same closed form."""
    transform = MultitimeObservableAnalyser(
        observables={"lag": [{"factors": [{"mode": 0, "lag": 1}]}]}
    )
    channel_stats = TrajectoryStatisticsAnalyser(channels=["lag"])
    direct_stats = TrajectoryStatisticsAnalyser(
        observables={"lag": [{"factors": [{"mode": 0, "lag": 1}]}]}
    )
    through_transform = _run(
        {"lagged": transform, "summary": channel_stats},
        _graph({"lagged": transform, "summary": channel_stats}),
        streaming=streaming,
    )
    direct = _run(
        {"summary": direct_stats},
        _graph({"summary": direct_stats}, direct=True),
        streaming=streaming,
    )
    for name in STATISTIC_VARIABLES:
        np.testing.assert_allclose(
            get(through_transform.products["summary"], name),
            get(direct.products["summary"], name),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )
    np.testing.assert_allclose(
        get(direct.products["summary"], "per_trajectory_mean"),
        (0.99 ** np.arange(1, 21)).mean(),
    )


# ---------------------------------------------------------------------------
# T05: segment statistics
# ---------------------------------------------------------------------------


def test_ten_anchors_in_three_segments_cross_a_multi_segment_chunk():
    """T05: exact segment boundaries and counts for 10 anchors in 3 blocks."""
    values = np.arange(1, 21, dtype=np.float64).reshape(1, 10, 2)
    values[:, :, 1] = -values[:, :, 0]
    analyser = TrajectoryStatisticsAnalyser(
        channels=["a", "b"], time_blocks=3, covariance=True
    )
    product, state = stream(
        analyser,
        samples=values,
        modes=(0, 1),
        names=("a", "b"),
        units=("1", "1"),
        chunking=chunks(10, (4, 1, 5)),
    )
    # floor(k * 10 / 3) = 0, 3, 6, 10: one chunk crosses two boundaries.
    assert state.boundaries.tolist() == [0, 3, 6, 10]
    assert get(product, "block_count").tolist() == [3, 3, 4]
    assert int(get(product, "n_samples")) == 10
    assert int(get(product, "block_count").sum()) == int(get(product, "n_samples"))
    assert_matches(product, reference(values, blocks=3, dt=0.5))


def test_the_number_of_segments_may_exceed_the_valid_sample_count():
    """T05: empty segments keep their real count (0) and report ``NaN``."""
    values = np.arange(1, 13, dtype=np.float64).reshape(2, 6, 1)
    analyser = TrajectoryStatisticsAnalyser(channels=["a"], time_blocks=9)
    product, state = stream(
        analyser,
        samples=values,
        modes=(0,),
        names=("a",),
        units=("1",),
        chunking=chunks(6, (2,)),
    )
    boundaries = state.boundaries.tolist()
    assert boundaries == [(k * 6) // 9 for k in range(10)]
    counts = get(product, "block_count")
    assert counts.tolist() == np.diff(boundaries).tolist()
    assert int(counts.sum()) == 6
    assert (counts == 0).any(), "9 segments over 6 samples must leave a gap"
    block_mean = get(product, "block_mean")
    for block, count in enumerate(counts):
        if count == 0:
            assert np.isnan(block_mean[:, block, :]).all()
        else:
            start, stop = boundaries[block], boundaries[block + 1]
            np.testing.assert_allclose(
                block_mean[:, block, :], values[:, start:stop, :].mean(axis=1)
            )
    assert_matches(
        product, reference(values, blocks=9, dt=0.5, covariance=False), atol=1e-12
    )


def test_a_single_trajectory_keeps_undefined_ensemble_errors_as_nan():
    """T05: one trajectory has no ensemble error; it is ``NaN``, not zero."""
    values = np.arange(1, 17, dtype=np.float64).reshape(1, 8, 2)
    analyser = TrajectoryStatisticsAnalyser(
        channels=["a", "b"], time_blocks=2, covariance=True
    )
    product, _ = stream(
        analyser,
        samples=values,
        modes=(0, 1),
        names=("a", "b"),
        units=("1", "1"),
        chunking=chunks(8, (3,)),
    )
    assert int(get(product, "n_traj")) == 1
    assert np.isnan(get(product, "ensemble_sem")).all()
    assert np.isnan(get(product, "ensemble_covariance")).all()
    np.testing.assert_allclose(get(product, "per_trajectory_mean"), values.mean(axis=1))
    np.testing.assert_allclose(
        get(product, "time_covariance"), [np.cov(v.T, ddof=0) for v in values]
    )


def test_a_large_offset_with_small_fluctuations_stays_stable():
    """T05: compensated sums and the pairwise covariance merge hold up."""
    rng = np.random.default_rng(7)
    n_samples = 200
    offset = 1.0e6
    fluctuation = 1.0e-2
    values = offset + fluctuation * rng.normal(size=(4, n_samples, 2))
    analyser = TrajectoryStatisticsAnalyser(
        channels=["a", "b"], time_blocks=5, covariance=True, time_chunk_samples=64
    )
    product, _ = stream(
        analyser,
        samples=values,
        modes=(0, 1),
        names=("a", "b"),
        units=("1", "1"),
        chunking=chunks(n_samples, (17, 3, 41, 5)),
    )
    # The sample sums are compensated: math.fsum is the exact reference.
    exact = np.array(
        [[math.fsum(values[t, :, c].tolist()) for c in range(2)] for t in range(4)]
    )
    np.testing.assert_allclose(
        get(product, "per_trajectory_sum"), exact, rtol=1e-14, atol=0.0
    )
    np.testing.assert_allclose(
        get(product, "per_trajectory_mean"), exact / n_samples, rtol=1e-14, atol=0.0
    )
    # The covariance subtracts the mean: with a 1e6 offset the mean is only
    # known to ~eps * 1e6 / sqrt(n) ~ 1e-10, which caps the achievable accuracy
    # of the centered sum at ~1e-8 of the fluctuation. The threshold records
    # that limit instead of relaxing the exactness of the sums above.
    reference_cov = reference(values, blocks=5, dt=0.5)["time_covariance"]
    measured = float(
        np.max(
            np.abs(get(product, "time_covariance") - reference_cov)
            / np.abs(reference_cov)
        )
    )
    assert measured < 1e-6, f"relative covariance error {measured:.3e}"
    long_double = values.astype(np.longdouble)
    exact_cov = np.einsum(
        "rti,rtj->rij",
        long_double - long_double.mean(axis=1, keepdims=True),
        long_double - long_double.mean(axis=1, keepdims=True),
    ) / np.longdouble(n_samples)
    assert float(np.max(np.abs(exact_cov.astype(np.float64) - reference_cov))) < 1e-12
    assert_matches(product, reference(values, blocks=5, dt=0.5), atol=1e-6, rtol=1e-9)


@pytest.mark.parametrize(
    "sizes",
    [(1,), (2,), (7,), (3, 5, 2), (16, 1, 13)],
    ids=["1", "2", "7", "mixed", "tail"],
)
def test_every_chunking_produces_the_same_statistics(sizes):
    """A chunk boundary never changes a statistic (§5.1)."""
    rng = np.random.default_rng(11)
    values = rng.normal(size=(5, 37, 3))
    analyser = TrajectoryStatisticsAnalyser(
        channels=["a", "b", "c"], time_blocks=4, covariance=True, time_chunk_samples=9
    )
    product, _ = stream(
        analyser,
        samples=values,
        modes=(0, 1, 2),
        names=("a", "b", "c"),
        units=("1", "1", "1"),
        chunking=chunks(37, sizes),
    )
    assert_matches(product, reference(values, blocks=4, dt=0.5))


def test_a_chunk_crossing_several_segments_splits_every_one_of_them():
    """The accumulator splits a chunk across every segment it overlaps."""
    rng = np.random.default_rng(3)
    values = rng.normal(size=(2, 24, 2))
    analyser = TrajectoryStatisticsAnalyser(
        channels=["a", "b"], time_blocks=6, covariance=True
    )
    product, state = stream(
        analyser,
        samples=values,
        modes=(0, 1),
        names=("a", "b"),
        units=("1", "1"),
        chunking=[(0, 24)],
    )
    assert state.boundaries.tolist() == [0, 4, 8, 12, 16, 20, 24]
    assert get(product, "block_count").tolist() == [4, 4, 4, 4, 4, 4]
    assert_matches(product, reference(values, blocks=6, dt=0.5))


# ---------------------------------------------------------------------------
# T15: the between-segment terms of the full variance
# ---------------------------------------------------------------------------


def _segmented_case(n_samples: int, blocks: int, scales, *, seed: int = 5):
    """Trajectories whose segments are (anti-)correlated by construction.

    Every segment of a trajectory is a signed copy of one random variable, so
    the segment means ``Y_k`` are strongly correlated across ``k``: the cross
    terms of the full variance are then comparable to its diagonal terms.
    """
    rng = np.random.default_rng(seed)
    n_traj = 64
    counts = [int(count) for count in np.diff(block_boundaries(n_samples, blocks))]
    base = rng.normal(size=(n_traj, max(counts)))
    segments = [float(scales[k]) * base[:, :count] for k, count in enumerate(counts)]
    return np.concatenate(segments, axis=1)[:, :, None], counts


@pytest.mark.parametrize(
    "n_samples,blocks,scales",
    [
        (20, 2, (1.0, 1.0)),
        (20, 2, (1.0, -1.0)),
        (23, 3, (1.0, -1.0, 1.0)),
        (23, 5, (1.0, 1.0, -1.0, -1.0, 1.0)),
    ],
    ids=["identical", "anticorrelated", "three-segments", "five-segments"],
)
def test_the_full_variance_keeps_the_between_segment_term(n_samples, blocks, scales):
    """T15: the full variance is the within-sum plus the cross terms.

    With ``Y = sum_k p_k Y_k`` the variance of a linear combination is exact:
    ``Var(Y) = sum_k p_k^2 Var(Y_k) + 2 sum_{k<l} p_k p_l Cov(Y_k, Y_l)``.
    The first term alone (the diagonal-only estimate) misses every cross term —
    by a factor of four for two identical segments, and by more when the
    segments are anti-correlated — so a test that reproduced the identity with
    the diagonal term alone would prove nothing.
    """
    values, counts = _segmented_case(n_samples, blocks, scales)
    analyser = TrajectoryStatisticsAnalyser(channels=["a"], time_blocks=blocks)
    product, _ = stream(
        analyser,
        samples=values,
        modes=(0,),
        names=("a",),
        units=("1",),
        chunking=chunks(n_samples, (5, 7)),
    )
    assert get(product, "block_count").tolist() == counts
    probability = np.asarray(counts) / float(n_samples)
    per_trajectory_mean = get(product, "per_trajectory_mean")[:, 0]
    block_mean = get(product, "block_mean")[:, :, 0]
    full = float(np.var(per_trajectory_mean, ddof=1))
    # Rebuilt from the segments: the identity is exact in any ensemble.
    assert per_trajectory_mean == pytest.approx(
        block_mean @ probability, rel=1e-12, abs=1e-14
    )
    covariance = np.cov(block_mean.T, ddof=1)
    within = float(np.sum(probability**2 * np.diag(covariance)))
    cross = 0.0
    for k in range(blocks):
        for other in range(k + 1, blocks):
            cross += 2.0 * probability[k] * probability[other] * covariance[k, other]
    assert full == pytest.approx(within + cross, rel=1e-11, abs=1e-14)
    # The diagonal-only estimate really is far off.
    assert abs(within - full) > 0.2 * abs(full)


# ---------------------------------------------------------------------------
# Labels, units and the two sources of one implementation
# ---------------------------------------------------------------------------


def test_channels_are_ordered_by_name_and_units_come_from_the_source():
    """§7.2: channel order, labels and units are resolved on both paths."""
    values = np.arange(24, dtype=np.float64).reshape(2, 6, 2)
    signal = _Signal(values, names=("b", "a")).dataset
    analyser = TrajectoryStatisticsAnalyser(channels=["a", "b"], time_blocks=2)
    product = analyse(analyser, signal, "signal")
    assert product.attributes["channel_names"] == ["a", "b"]
    assert product.attributes["units"] == "1"
    np.testing.assert_allclose(
        get(product, "per_trajectory_sum"), values[:, :, ::-1].sum(axis=1)
    )
    # The streamed path resolves the same order by channel name.
    streamed, _ = stream(
        analyser,
        samples=values,
        modes=(0, 1),
        names=("b", "a"),
        units=("1", "1"),
        chunking=chunks(6, (4,)),
    )
    np.testing.assert_allclose(
        get(streamed, "per_trajectory_sum"), get(product, "per_trajectory_sum")
    )
    with pytest.raises(ValueError, match="not recorded"):
        analyse(TrajectoryStatisticsAnalyser(channels=["missing"]), signal, "signal")
    with pytest.raises(ValueError, match="unit"):
        analyse(
            TrajectoryStatisticsAnalyser(channels=["a", "b"], units="rad"),
            signal,
            "signal",
        )
    with pytest.raises(ValueError, match="does not carry"):
        stream(
            TrajectoryStatisticsAnalyser(channels=["a", "c"]),
            samples=values,
            modes=(0, 1),
            names=("a", "b"),
            units=("1", "1"),
            chunking=chunks(6, (6,)),
        )


def test_the_observables_path_shares_the_maximum_lag_of_the_transform():
    """§7.2: one anchor grid, one tail convention, on both paths."""
    rng = np.random.default_rng(23)
    # A field record with three modes and a strongly imaginary amplitude.
    phases = rng.uniform(0, 2 * np.pi, size=(3, 15, 3))
    amplitudes = 0.5 + rng.uniform(size=(3, 15, 3))
    data = amplitudes * np.exp(1j * phases)
    observables = {
        "left": [
            {
                "factors": [
                    {"mode": 1, "conjugate": True},
                    {"mode": 2, "lag": 0},
                ],
                "part": "imag",
            }
        ],
        "delta": [
            {
                "factors": [
                    {"mode": 1, "conjugate": True},
                    {"mode": 2, "lag": 1},
                ],
                "part": "real",
            },
            {
                "factors": [
                    {"mode": 1, "conjugate": True},
                    {"mode": 2, "lag": 0},
                ],
                "scale": -1.0,
            },
        ],
    }
    from qphase_sde.result import trajectory_product
    from qphase_sde.state import TrajectorySet

    record = trajectory_product(
        TrajectorySet(data, t0=1.0, dt=0.25, meta={"mode_indices": [0, 1, 2]}),
        scan_size=None,
        n_traj_per_point=None,
    )
    transform = MultitimeObservableAnalyser(observables=observables, units="V")
    series = analyse(transform, record, "trajectories")
    through_transform = analyse(
        TrajectoryStatisticsAnalyser(
            channels=["left", "delta"], time_blocks=3, covariance=True
        ),
        series,
        "signal",
    )
    direct = analyse(
        TrajectoryStatisticsAnalyser(
            observables=observables, time_blocks=3, covariance=True, units="V"
        ),
        record,
        "trajectories",
    )
    assert int(get(through_transform, "n_samples")) == 14
    assert int(get(direct, "n_samples")) == 14
    assert through_transform.attributes["units"] == "V"
    assert direct.attributes["units"] == "V"
    for name in STATISTIC_VARIABLES + ("time_covariance", "ensemble_covariance"):
        np.testing.assert_allclose(
            get(through_transform, name),
            get(direct, name),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )
    # The delta channel really carries the forward difference of the left
    # product: same endpoints, opposite signs, no unwrapping.
    left = np.imag(data[:, :-1, 1].conj() * data[:, :-1, 2])
    delta = np.real(
        data[:, :-1, 1].conj() * data[:, 1:, 2]
        - data[:, :-1, 1].conj() * data[:, :-1, 2]
    )
    expected = np.stack([left, delta], axis=2)
    np.testing.assert_allclose(get(series, "value"), expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        get(direct, "per_trajectory_sum"), expected.sum(axis=1), rtol=1e-12, atol=1e-12
    )


def test_the_consumed_record_must_be_complete_and_aligned():
    """A truncated or unaligned record is refused, not silently segmented."""
    values = np.arange(20, dtype=np.float64).reshape(2, 10, 1)
    analyser = TrajectoryStatisticsAnalyser(channels=["a"], time_blocks=2)
    consumer = analyser.time_consumer()
    schema = TimeConsumerSchema(
        label="trajectory_statistics",
        modes=(0,),
        dtype="float64",
        n_traj=2,
        dt=0.5,
        t0=0.0,
        planned_samples=10,
        channel_names=("a",),
        units=("1",),
    )
    state = consumer.prepare(schema, None, BE)
    context = TimeConsumerContext(backend=BE, label="trajectory_statistics")
    consumer.consume(
        TimeChunk(
            samples=values[:, :6, :],
            modes=(0,),
            sample_start=0,
            sample_stop=6,
            t0=0.0,
            dt=0.5,
            valid_length=6,
            end=TimeChunkEnd(final=True, stopped_early=True, valid_samples=6),
            sequence=0,
            channel_names=("a",),
            units=("1",),
        ),
        state,
        context,
    )
    # The stream ended before the planned length: the segmentation cannot be
    # trusted, so finalize refuses instead of publishing two wrong segments.
    with pytest.raises(RuntimeError, match="segmentation needs the final record"):
        consumer.finalize(
            state,
            TimeChunkEnd(
                final=True,
                stopped_early=True,
                valid_samples=6,
                steps_completed=6,
                total_steps=10,
            ),
        )


def test_the_declared_product_template_names_the_published_variables():
    """The manifest's product template matches what the reduction publishes."""
    from qphase.data import AxisRole, DataKind
    from qphase_sde.contracts.quantities import TRAJECTORY_STATISTICS_PRODUCT

    values = np.arange(24, dtype=np.float64).reshape(2, 6, 2)
    analyser = TrajectoryStatisticsAnalyser(
        channels=["a", "b"], time_blocks=2, covariance=True
    )
    product = analyse(analyser, _Signal(values, names=("a", "b")).dataset, "signal")
    published = {variable.name: variable for variable in product.variables}
    template = {
        variable.name: variable for variable in TRAJECTORY_STATISTICS_PRODUCT.variables
    }
    assert product.schema.kind is DataKind.STATISTICS
    # Every declared statistics variable is published, with the same dims after
    # the scan axis.
    for name, declared in template.items():
        assert name in published, name
        assert published[name].dims == tuple(declared.dims)[1:], name
        assert published[name].value_domain == declared.value_domain, name
    # The scan-free product still carries the counts and the sampling metadata.
    assert {"block_count", "n_samples", "dt", "t0", "n_traj"} <= set(published)
    assert product.axis("trajectory").role is AxisRole.REALIZATION
    assert product.axis("block").role is AxisRole.COMPONENT
    assert product.axis("channel").role is AxisRole.COMPONENT
    assert product.axis("channel_2").role is AxisRole.COMPONENT
    assert product.attributes["time_ddof"] == 0
    assert product.attributes["ensemble_ddof"] == 1
    assert product.attributes["accumulation_dtype"] == "float64"
    assert product.attributes["sample_count_dtype"] == "int64"


def test_a_checkpointed_reduction_continues_and_matches_one_stream():
    """checkpoint/restore of the reduction resumes without a gap or a repeat."""
    rng = np.random.default_rng(29)
    values = rng.normal(size=(3, 14, 2))
    analyser = TrajectoryStatisticsAnalyser(
        channels=["a", "b"], time_blocks=3, covariance=True, time_chunk_samples=4
    )
    complete, _ = stream(
        analyser,
        samples=values,
        modes=(0, 1),
        names=("a", "b"),
        units=("1", "1"),
        chunking=chunks(14, (5,)),
    )
    consumer = analyser.time_consumer()
    schema = TimeConsumerSchema(
        label="trajectory_statistics",
        modes=(0, 1),
        dtype="float64",
        n_traj=3,
        dt=0.5,
        t0=0.0,
        planned_samples=14,
        channel_names=("a", "b"),
        units=("1", "1"),
    )
    state = consumer.prepare(schema, None, BE)
    context = TimeConsumerContext(backend=BE, label="trajectory_statistics")
    consumer.consume(
        TimeChunk(
            samples=values[:, :5, :],
            modes=(0, 1),
            sample_start=0,
            sample_stop=5,
            t0=0.0,
            dt=0.5,
            valid_length=5,
            end=TimeChunkEnd(final=False, valid_samples=5),
            sequence=0,
            channel_names=("a", "b"),
            units=("1", "1"),
        ),
        state,
        context,
    )
    resumed = consumer.restore(consumer.checkpoint(state), None, BE)
    assert resumed.next_anchor == 5
    for start, stop in ((5, 10), (10, 14)):
        consumer.consume(
            TimeChunk(
                samples=values[:, start:stop, :],
                modes=(0, 1),
                sample_start=start,
                sample_stop=stop,
                t0=start * 0.5,
                dt=0.5,
                valid_length=stop - start,
                end=TimeChunkEnd(final=stop >= 14, valid_samples=stop),
                sequence=1,
                channel_names=("a", "b"),
                units=("1", "1"),
            ),
            resumed,
            context,
        )
    products = consumer.finalize(
        resumed,
        TimeChunkEnd(final=True, valid_samples=14, steps_completed=14, total_steps=14),
    )
    restored = products["trajectory_statistics"]
    for name in STATISTIC_VARIABLES + ("time_covariance", "ensemble_covariance"):
        np.testing.assert_allclose(
            get(restored, name),
            get(complete, name),
            rtol=1e-13,
            atol=1e-14,
            equal_nan=True,
        )
