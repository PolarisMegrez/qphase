"""T05: time-streamed moment statistics against an independent NumPy record.

Every test here drives the *streaming* consumer directly with a synthetic
record cut into chunks and compares each statistic against a NumPy expression
evaluated on the whole record. The same record is streamed under several
chunkings, so a chunk-boundary or segment-splitting error cannot hide behind a
differently seeded ensemble (§15.1).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
)

from ..conftest import product_payload


def _stream(
    analyser: MomentStatisticsAnalyser,
    data: np.ndarray,
    *,
    chunking,
    t0: float = 0.0,
    dt: float = 1.0,
):
    """Stream ``data`` (traj, time, channel) through the time consumer."""
    config = analyser.config
    assert isinstance(config, MomentStatisticsConfig)
    modes = (
        tuple(config.modes) if config.modes is not None else tuple(range(data.shape[2]))
    )
    consumer = analyser.time_consumer()
    backend = NumpyBackend()
    schema = TimeConsumerSchema(
        label="moment_statistics",
        modes=modes,
        dtype=str(data.dtype),
        n_traj=int(data.shape[0]),
        dt=dt,
        t0=t0,
        planned_samples=int(data.shape[1]),
        point_index=0,
        statistical_blocks=int(config.time_blocks),
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label="moment_statistics")
    sequence = 0
    for start, stop in chunking:
        if stop <= start:
            continue
        chunk = TimeChunk(
            samples=data[:, start:stop, :],
            modes=modes,
            sample_start=start,
            sample_stop=stop,
            t0=t0 + start * dt,
            dt=dt,
            valid_length=stop - start,
            end=TimeChunkEnd(
                final=stop >= data.shape[1],
                steps_completed=stop,
                total_steps=int(data.shape[1]),
                valid_samples=stop,
            ),
            sequence=sequence,
            point_index=0,
            step_range=(start, stop),
        )
        sequence += 1
        consumer.consume(chunk, state, context)
    end = TimeChunkEnd(
        final=True,
        steps_completed=int(data.shape[1]),
        total_steps=int(data.shape[1]),
        valid_samples=int(data.shape[1]),
    )
    products = consumer.finalize(state, end)
    return product_payload(products["moment_statistics"]), state


def _chunks(n: int, sizes):
    """Cut ``[0, n)`` into the repeated chunk sizes of ``sizes``."""
    ranges = []
    start = 0
    index = 0
    while start < n:
        step = sizes[index % len(sizes)]
        stop = min(n, start + step)
        ranges.append((start, stop))
        start = stop
        index += 1
    return ranges


def _reference(
    data: np.ndarray,
    *,
    modes,
    time_blocks: int,
    min_block_samples: int,
    t0: float = 0.0,
    dt: float = 1.0,
    tolerance: float = 1e-14,
) -> dict:
    """Independent full-record expression of every moment-statistic field."""
    values = data[:, :, list(modes)]
    n_traj, n_samples, n_modes = values.shape
    intensity = np.abs(values) ** 2
    per_trajectory = intensity.mean(axis=1)
    per_product = np.einsum("rti,rtj->rij", intensity, intensity) / n_samples
    occupation = per_trajectory.mean(axis=0)
    product = per_product.mean(axis=0)
    product = (product + product.T) / 2.0
    covariance = product - np.outer(occupation, occupation)
    denominator = np.outer(occupation, occupation)
    g2 = np.where(denominator > tolerance, product / denominator, np.nan)
    g2 = (g2 + g2.T) / 2.0
    if n_traj > 1:
        occupation_sem = per_trajectory.std(axis=0, ddof=1) / math.sqrt(n_traj)
        product_sem = per_product.std(axis=0, ddof=1) / math.sqrt(n_traj)
        leave_occupation = (n_traj * occupation[None, :] - per_trajectory) / (
            n_traj - 1
        )
        leave_product = (n_traj * product[None, :, :] - per_product) / (n_traj - 1)
        values_lo = []
        for index in range(n_traj):
            denominator = np.outer(leave_occupation[index], leave_occupation[index])
            ratio = np.where(
                denominator > tolerance,
                leave_product[index] / denominator,
                np.nan,
            )
            values_lo.append((ratio + ratio.T) / 2.0)
        values_lo = np.asarray(values_lo)
        finite = np.isfinite(values_lo)
        counts = finite.sum(axis=0)
        mean = np.where(
            counts > 0,
            np.where(finite, values_lo, 0.0).sum(axis=0) / np.maximum(counts, 1),
            np.nan,
        )
        g2_sem = np.sqrt(
            (n_traj - 1)
            / n_traj
            * np.nansum((values_lo - mean[None, :, :]) ** 2, axis=0)
        )
        g2_sem[counts == 0] = np.nan
    else:
        occupation_sem = np.full(occupation.shape, np.nan)
        product_sem = np.full(product.shape, np.nan)
        g2_sem = np.full(product.shape, np.nan)

    maximum = max(1, n_samples // min_block_samples)
    count = min(time_blocks, maximum)
    boundaries = np.linspace(0, n_samples, count + 1, dtype=int)
    block_occupation = []
    block_product = []
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        segment = intensity[:, start:stop, :]
        block_occupation.append(segment.sum(axis=1).mean(axis=0) / float(stop - start))
        block_product.append(
            np.einsum("rti,rtj->rij", segment, segment).mean(axis=0)
            / float(stop - start)
        )
    block_occupation = np.asarray(block_occupation)
    block_product = np.asarray([(item + item.T) / 2.0 for item in block_product])
    block_g2 = []
    for index, item in enumerate(block_product):
        denominator = np.outer(block_occupation[index], block_occupation[index])
        ratio = np.where(denominator > tolerance, item / denominator, np.nan)
        block_g2.append((ratio + ratio.T) / 2.0)
    return {
        "modes": list(modes),
        "n_traj": n_traj,
        "n_samples": n_samples,
        "t0": t0,
        "dt": dt,
        "observation_duration": max(0, n_samples - 1) * dt,
        "occupation": occupation,
        "occupation_sem": occupation_sem,
        "fourth_moment": product[np.arange(n_modes), np.arange(n_modes)],
        "fourth_moment_sem": product_sem[np.arange(n_modes), np.arange(n_modes)],
        "occupation_product": product,
        "occupation_product_sem": product_sem,
        "occupation_covariance": covariance,
        "g2": g2,
        "g2_sem": g2_sem,
        "per_trajectory_occupation": per_trajectory,
        "per_trajectory_occupation_product": per_product,
        "boundaries": boundaries,
        "block_occupation": block_occupation,
        "block_product": block_product,
        "block_g2": np.asarray(block_g2),
    }


def _check_against_reference(payload: dict, expected: dict, *, rtol=1e-12, atol=1e-14):
    np.testing.assert_allclose(
        payload["occupation"], expected["occupation"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        payload["occupation_sem"],
        expected["occupation_sem"],
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        payload["fourth_moment"], expected["fourth_moment"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        payload["fourth_moment_sem"],
        expected["fourth_moment_sem"],
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        payload["occupation_product"],
        expected["occupation_product"],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        payload["occupation_product_sem"],
        expected["occupation_product_sem"],
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        payload["occupation_covariance"],
        expected["occupation_covariance"],
        rtol=1e-11,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        payload["g2"], expected["g2"], rtol=rtol, atol=atol, equal_nan=True
    )
    np.testing.assert_allclose(
        payload["g2_sem"], expected["g2_sem"], rtol=1e-11, atol=atol, equal_nan=True
    )
    np.testing.assert_allclose(
        payload["per_trajectory_occupation"],
        expected["per_trajectory_occupation"],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        payload["per_trajectory_occupation_product"],
        expected["per_trajectory_occupation_product"],
        rtol=rtol,
        atol=atol,
    )
    assert payload["n_samples"] == expected["n_samples"]
    assert payload["n_traj"] == expected["n_traj"]
    assert [int(mode) for mode in payload["modes"]] == expected["modes"]
    assert payload["dt"] == pytest.approx(expected["dt"])
    assert payload["t0"] == pytest.approx(expected["t0"])
    # Statistical segments: exact boundaries, exact counts, exact block means.
    np.testing.assert_array_equal(
        payload["time_blocks"]["start_index"], expected["boundaries"][:-1]
    )
    np.testing.assert_array_equal(
        payload["time_blocks"]["stop_index"], expected["boundaries"][1:]
    )
    assert payload["time_blocks"]["count"] == len(expected["boundaries"]) - 1
    np.testing.assert_allclose(
        payload["time_blocks"]["occupation"],
        expected["block_occupation"],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        payload["time_blocks"]["occupation_product"],
        expected["block_product"],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        payload["time_blocks"]["g2"],
        expected["block_g2"],
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )
    total = sum(
        int(stop - start)
        for start, stop in zip(
            payload["time_blocks"]["start_index"],
            payload["time_blocks"]["stop_index"],
            strict=True,
        )
    )
    assert total == payload["n_samples"]


def test_segment_counts_cover_the_valid_record():
    """Ten samples in three segments, cut into chunks that straddle them."""
    rng = np.random.default_rng(20260811)
    data = rng.normal(size=(4, 10, 2)) + 1j * rng.normal(size=(4, 10, 2))
    analyser = MomentStatisticsAnalyser(
        modes=[0, 1], time_blocks=3, min_block_samples=2
    )
    # 10 // 2 = 5 legal segments at most, so three requested segments divide
    # the record as floor(k*10/3) -> [0, 3, 6, 10].
    expected = _reference(data, modes=[0, 1], time_blocks=3, min_block_samples=2)
    assert list(expected["boundaries"]) == [0, 3, 6, 10]

    for sizes in ([10], [4, 3], [1], [2, 5, 1]):
        payload, state = _stream(analyser, data, chunking=_chunks(10, sizes))
        _check_against_reference(payload, expected)
        assert state.n_samples_seen == 10
    assert analyser.execution_capabilities().supports_time_streaming is True


def test_chunk_spanning_two_segments_splits_the_accumulators():
    """One execution chunk covers segments 1 and 2 at once."""
    rng = np.random.default_rng(77)
    data = rng.normal(size=(3, 12, 1)) + 1j * rng.normal(size=(3, 12, 1))
    analyser = MomentStatisticsAnalyser(
        modes=[0], time_blocks=3, min_block_samples=2, time_chunk_samples=64
    )
    expected = _reference(data, modes=[0], time_blocks=3, min_block_samples=2)
    assert list(expected["boundaries"]) == [0, 4, 8, 12]
    # The single chunk [0, 12) straddles all three segments, and [2, 9) two.
    payload, _ = _stream(analyser, data, chunking=[(0, 12)])
    _check_against_reference(payload, expected)
    payload, _ = _stream(analyser, data, chunking=[(0, 2), (2, 9), (9, 12)])
    _check_against_reference(payload, expected)
    # The analyser's own bounded reduction window is respected inside a chunk.
    small = MomentStatisticsAnalyser(
        modes=[0], time_blocks=3, min_block_samples=2, time_chunk_samples=3
    )
    payload, _ = _stream(small, data, chunking=[(0, 12)])
    _check_against_reference(payload, expected)


def test_requested_blocks_above_the_valid_count_report_real_counts():
    """K larger than the sample count keeps the real segment count and sizes."""
    rng = np.random.default_rng(5)
    data = rng.normal(size=(5, 8, 2)) + 1j * rng.normal(size=(5, 8, 2))
    analyser = MomentStatisticsAnalyser(
        modes=[0, 1], time_blocks=8, min_block_samples=2
    )
    expected = _reference(data, modes=[0, 1], time_blocks=8, min_block_samples=2)
    # 8 // 2 = 4 segments; the requested 8 cannot be honoured and are not padded.
    assert len(expected["boundaries"]) - 1 == 4
    payload, _ = _stream(analyser, data, chunking=_chunks(8, [3, 1]))
    _check_against_reference(payload, expected)
    assert payload["time_blocks"]["count"] == 4
    counts = np.asarray(payload["time_blocks"]["stop_index"]) - np.asarray(
        payload["time_blocks"]["start_index"]
    )
    np.testing.assert_array_equal(counts, (2, 2, 2, 2))


def test_large_offset_with_small_fluctuation_stays_stable():
    """A huge dc level with a tiny ripple keeps the relative precision."""
    rng = np.random.default_rng(101)
    ripple = 1e-3 * (rng.normal(size=(3, 200, 2)) + 1j * rng.normal(size=(3, 200, 2)))
    data = 1e6 + ripple
    analyser = MomentStatisticsAnalyser(
        modes=[0, 1], time_blocks=4, min_block_samples=4
    )
    payload, _ = _stream(analyser, data, chunking=_chunks(200, [17, 3]))

    # Independent exact-ish reference: compensated summation of the intensity
    # per trajectory, then the same closed-form moments.
    intensity = np.abs(data[:, :, [0, 1]]) ** 2
    per_trajectory = (
        np.asarray(
            [
                [math.fsum(intensity[row, :, column]) for column in range(2)]
                for row in range(3)
            ]
        )
        / data.shape[1]
    )
    per_product = (
        np.asarray(
            [
                [
                    [
                        math.fsum(
                            (intensity[row, :, i] * intensity[row, :, j]).tolist()
                        )
                        for j in range(2)
                    ]
                    for i in range(2)
                ]
                for row in range(3)
            ]
        )
        / data.shape[1]
    )
    np.testing.assert_allclose(
        payload["per_trajectory_occupation"],
        per_trajectory,
        rtol=1e-13,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        payload["per_trajectory_occupation_product"],
        per_product,
        rtol=1e-13,
        atol=1e-3,
    )
    occupation = per_trajectory.mean(axis=0)
    product = (per_product.mean(axis=0) + per_product.mean(axis=0).T) / 2.0
    np.testing.assert_allclose(
        payload["g2"],
        product / np.outer(occupation, occupation),
        rtol=1e-12,
        atol=1e-12,
    )
    # The covariance is the difference of two numbers of order n^2 ~ 1e24, so
    # its own float64 resolution is about 1e8 whatever the summation order:
    # the tolerance is the resolution of the field, not a widening of the
    # compensated accumulators tested above.
    expected_covariance = product - np.outer(occupation, occupation)
    np.testing.assert_allclose(
        payload["occupation_covariance"],
        expected_covariance,
        rtol=1e-6,
        atol=1e9,
    )


def test_single_trajectory_keeps_nan_uncertainties():
    """One trajectory has no ensemble: SEM and covariance stay undefined."""
    rng = np.random.default_rng(3)
    data = rng.normal(size=(1, 12, 1)) + 1j * rng.normal(size=(1, 12, 1))
    analyser = MomentStatisticsAnalyser(modes=[0], time_blocks=3, min_block_samples=2)
    expected = _reference(data, modes=[0], time_blocks=3, min_block_samples=2)
    payload, _ = _stream(analyser, data, chunking=_chunks(12, [5, 2, 5]))
    _check_against_reference(payload, expected)
    assert np.all(np.isnan(payload["occupation_sem"]))
    assert np.all(np.isnan(payload["fourth_moment_sem"]))
    assert np.all(np.isnan(payload["g2_sem"]))
    assert payload["uncertainty"]["available"] is False
    assert payload["uncertainty"]["n_independent"] == 1


def test_zero_occupation_ratio_is_unavailable_not_zero():
    data = np.zeros((3, 10, 2), dtype=complex)
    analyser = MomentStatisticsAnalyser(
        modes=[0, 1], time_blocks=2, min_block_samples=2
    )
    payload, _ = _stream(analyser, data, chunking=[(0, 4), (4, 10)])
    np.testing.assert_allclose(payload["occupation"], 0.0)
    assert np.all(np.isnan(payload["g2"]))
    assert np.all(np.isnan(payload["g2_sem"]))
    assert np.all(np.isnan(payload["time_blocks"]["g2"]))


def test_streamed_and_materialized_products_agree_on_the_same_record():
    """The reference implementation of the analyser reads the same record."""
    rng = np.random.default_rng(2024)
    data = rng.normal(size=(6, 33, 3)) + 1j * rng.normal(size=(6, 33, 3))
    analyser = MomentStatisticsAnalyser(
        modes=[0, 2], time_blocks=4, min_block_samples=4
    )
    materialized = analyser._compute_payload(
        data,
        modes=[0, 2],
        columns=[0, 2],
        t0=0.5,
        dt=0.25,
        backend=NumpyBackend(),
    )
    streamed, _ = _stream(
        analyser, data[:, :, [0, 2]], chunking=_chunks(33, [7, 1, 11]), t0=0.5, dt=0.25
    )
    for key in (
        "occupation",
        "occupation_sem",
        "fourth_moment",
        "fourth_moment_sem",
        "occupation_product",
        "occupation_product_sem",
        "occupation_covariance",
        "g2",
        "g2_sem",
        "per_trajectory_occupation",
        "per_trajectory_occupation_product",
    ):
        np.testing.assert_allclose(
            streamed[key], materialized[key], rtol=1e-13, atol=1e-14, equal_nan=True
        )
    np.testing.assert_array_equal(
        streamed["time_blocks"]["start_index"],
        materialized["time_blocks"]["start_index"],
    )
    np.testing.assert_allclose(
        streamed["time_blocks"]["occupation_product"],
        materialized["time_blocks"]["occupation_product"],
        rtol=1e-13,
        atol=1e-14,
    )
    assert streamed["n_samples"] == materialized["n_samples"] == 33


def test_consumer_declares_and_implements_the_same_contract():
    from qphase_sde.contracts.streaming import time_consumer_support

    analyser = MomentStatisticsAnalyser(modes=[0, 1], time_blocks=5)
    support = time_consumer_support(analyser, label="moments")
    assert support is not None
    declaration = support.declaration
    assert declaration.requires_known_length is True
    assert declaration.supports_early_termination is False
    assert declaration.statistical_blocks == 5
    assert declaration.real_channels == 2
    assert support.capabilities.kind == "time_reduction"
    assert support.capabilities.bounded_state is True
    assert support.capabilities.max_lookahead_samples == 0
    assert support.capabilities.supports_early_termination is False


def test_state_is_independent_per_point_and_restorable():
    rng = np.random.default_rng(11)
    analyser = MomentStatisticsAnalyser(modes=[0], time_blocks=2, min_block_samples=2)
    consumer = analyser.time_consumer()
    schema = TimeConsumerSchema(
        label="moment_statistics",
        modes=(0,),
        dtype="complex128",
        n_traj=2,
        dt=1.0,
        t0=0.0,
        planned_samples=6,
        point_index=3,
    )
    first = consumer.prepare(schema, None, NumpyBackend())
    second = consumer.prepare(schema, None, NumpyBackend())
    assert first is not second
    data = rng.normal(size=(2, 6, 1)) + 1j * rng.normal(size=(2, 6, 1))
    chunk = TimeChunk(
        samples=data,
        modes=(0,),
        sample_start=0,
        sample_stop=6,
        t0=0.0,
        dt=1.0,
        valid_length=6,
        end=TimeChunkEnd(final=True, valid_samples=6),
    )
    consumer.consume(chunk, first, TimeConsumerContext(NumpyBackend(), "m"))
    assert np.all(np.asarray(second.counts) == 0)
    assert np.all(np.asarray(first.counts) == 6)

    snapshot = consumer.checkpoint(first)
    restored = consumer.restore(snapshot, None, NumpyBackend())
    np.testing.assert_array_equal(restored.sums, first.sums)
    np.testing.assert_array_equal(restored.block_products, first.block_products)
    assert restored.modes == first.modes
    end = TimeChunkEnd(final=True, valid_samples=6)
    np.testing.assert_allclose(
        consumer.finalize(restored, end)["moment_statistics"]
        .handle("occupation")
        .materialize(),
        consumer.finalize(first, end)["moment_statistics"]
        .handle("occupation")
        .materialize(),
    )


def test_truncated_stream_refuses_length_dependent_segmentation():
    """A stream shorter than the planned record cannot be segmented."""
    analyser = MomentStatisticsAnalyser(modes=[0], time_blocks=2, min_block_samples=2)
    consumer = analyser.time_consumer()
    schema = TimeConsumerSchema(
        label="moment_statistics",
        modes=(0,),
        dtype="complex128",
        n_traj=2,
        dt=1.0,
        t0=0.0,
        planned_samples=8,
    )
    state = consumer.prepare(schema, None, NumpyBackend())
    data = np.ones((2, 5, 1), dtype=complex)
    chunk = TimeChunk(
        samples=data,
        modes=(0,),
        sample_start=0,
        sample_stop=5,
        t0=0.0,
        dt=1.0,
        valid_length=5,
        end=TimeChunkEnd(final=True, valid_samples=5),
    )
    consumer.consume(chunk, state, TimeConsumerContext(NumpyBackend(), "m"))
    with pytest.raises(RuntimeError, match="final record length"):
        consumer.finalize(state, TimeChunkEnd(final=True, valid_samples=5))


def test_a_float32_record_still_publishes_float64_products():
    """M3d: the streaming accumulator and its product are float64 by contract.

    A precision-limited integrator (``complex64`` records) does not shrink the
    published arrays: the state accumulates float64 and every emitted array is
    float64, which is also what the plan bills the product at.
    """
    rng = np.random.default_rng(4242)
    data = (
        rng.normal(size=(3, 12, 2)) + 1j * rng.normal(size=(3, 12, 2))
    ).astype(np.complex64)
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(time_blocks=3, min_block_samples=2)
    )
    payload, state = _stream(analyser, data, chunking=_chunks(12, [5]))
    assert state.sums.dtype == np.float64
    assert state.products.dtype == np.float64
    assert state.block_sums.dtype == np.float64
    assert state.block_products.dtype == np.float64
    for name in (
        "occupation",
        "occupation_product",
        "g2",
        "g2_sem",
        "per_trajectory_occupation",
        "per_trajectory_occupation_product",
    ):
        assert payload[name].dtype == np.float64, name
    blocks = payload["time_blocks"]
    for name in ("occupation", "occupation_product", "fourth_moment", "g2"):
        assert blocks[name].dtype == np.float64, name
